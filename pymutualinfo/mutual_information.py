"""Mutual information utilities."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Callable, Iterable

import numpy as np
import pandas as pd
from joblib import cpu_count
from tqdm import tqdm

from ._inputs import needs_encoding, to_float, to_matrix, warn_deprecated, warn_user
from ._kernel import factorize as _factorize
from ._kernel import (
    BLOCK_CODES,
    CodeTable,
    Permutations,
    code_dtype,
    dense_limit,
    joint_stats,
    xlogx_sum,
)
from ._null import ExpectedCounts, refinement_p_value, table_refinement_p_value
from .binning import NestedBins, SortedColumn
from ._polars import as_pandas
from .encoding import encode_frame
from .utils import discretize, discretize_codes

if TYPE_CHECKING:
    import polars as pl


_CONTINUOUS_TARGET_TYPES = frozenset({"continuous", "regression"})
_VALID_TARGET_TYPES = frozenset({"binary", "classification"}) | _CONTINUOUS_TARGET_TYPES

#: Defaults used when ``binning``, ``n_bins`` or ``bias_correction`` is ``None``.
DEFAULT_BINNING = "hybrid"
DEFAULT_N_BINS: int | str | None = "half_cbrt"
DEFAULT_BIAS_CORRECTION = "expected"
#: Error rate of the tests that give a column more detail than its first bins: fewer than
#: one noise column in 1000 gets a finer view, whose score is much noisier.
DEFAULT_REFINE_ALPHA = 0.001
#: Multiples of the default bin count that those tests try.
DEFAULT_REFINE_FACTORS = (2, 4, 8)


#: Names of earlier versions. Both approximated the exact expectation: ``"shuffle_mean"``
#: by 10 permutations, ``"auto"`` by a mix of those and the Miller-Madow formula.
_CORRECTION_ALIASES = {"auto": "expected", "shuffle_mean": "expected"}

#: What to use instead of the binning rules that never did better than another one.
_DEPRECATED_BINNING = {
    "rice": "binning='uniform', n_bins='2cbrt' gives the same scores",
    "sqrt": "binning='uniform', n_bins='sqrt' gives the same scores",
    "sturges": "binning='uniform', n_bins='sturges' gives the same scores",
    **dict.fromkeys(
        ("scott", "doane", "shimazaki", "knuth", "mad", "qn"),
        "The default, binning='hybrid', ranks better and is faster",
    ),
}


def _resolve_estimator_options(
    binning: str | None, n_bins: int | str | Callable[[int], int] | None, bias_correction: str | None
) -> tuple[dict, str]:
    """Validate the estimator options; return ``(discretize kwargs, correction)``."""
    from .binning import METHODS, N_BINS_METHODS, resolve_n_bins

    method = DEFAULT_BINNING if binning is None else binning
    if method not in METHODS:
        raise ValueError(f"binning must be one of {METHODS}")
    if n_bins is None:
        # Naming the default rule must not change its bin count.
        n_bins = DEFAULT_N_BINS if method == DEFAULT_BINNING else None
    else:
        resolve_n_bins(1000, n_bins)  # validates
        if method not in N_BINS_METHODS:
            warn_user(f"n_bins has no effect with binning={method!r}, which sets its own bin count")
    correction = DEFAULT_BIAS_CORRECTION if bias_correction is None else bias_correction
    correction = _CORRECTION_ALIASES.get(correction, correction)
    if correction not in BIAS_CORRECTIONS:
        raise ValueError(f"bias_correction must be one of {BIAS_CORRECTIONS}")
    if method in _DEPRECATED_BINNING:
        warn_deprecated(f"binning={method!r}", f"{_DEPRECATED_BINNING[method]}.")
    if bias_correction in _CORRECTION_ALIASES:
        warn_deprecated(
            f"bias_correction={bias_correction!r}", "It is another name for 'expected', the default."
        )
    elif bias_correction == "jackknife":
        warn_deprecated(
            "bias_correction='jackknife'",
            "Use 'grassberger' for absolute values, or 'expected' (the default) for ranking.",
        )
    kwargs = {"method": method}
    if n_bins is not None:
        kwargs["n_bins"] = n_bins
    return kwargs, correction


_CATEGORICAL = {"method": "none"}


def _column_indices(columns, n_cols: int, name: str) -> np.ndarray:
    """Sorted unique column positions from an index array or a boolean mask."""
    arr = np.asarray(columns)
    if arr.dtype == bool:
        if arr.shape != (n_cols,):
            raise ValueError(f"a boolean {name} mask needs one entry per column")
        return np.flatnonzero(arr)
    if arr.size == 0:
        return np.empty(0, dtype=np.int64)
    if arr.dtype.kind not in "iu" or arr.min() < -n_cols or arr.max() >= n_cols:
        raise ValueError(f"{name} must hold valid column indices or be a boolean mask")
    return np.unique(arr.astype(np.int64) % n_cols)


def _discrete_mask(
    features: pd.DataFrame | np.ndarray,
    discrete_features: bool | Iterable[int] | Iterable[bool] | str | None,
    encoding: str | None,
) -> np.ndarray:
    """Boolean mask of the columns to use as categories (never binned).

    ``None`` or ``"auto"`` selects the non-numeric columns that *encoding*
    turns into codes; ``True``/``False`` select all or none; otherwise an
    array of column indices or a boolean mask.
    """
    n_cols = int(np.shape(features)[1]) if np.ndim(features) == 2 else 0
    if discrete_features is None or (
        isinstance(discrete_features, str) and discrete_features == "auto"
    ):
        mask = np.zeros(n_cols, dtype=bool)
        if encoding is not None and n_cols:
            frame = features if isinstance(features, pd.DataFrame) else pd.DataFrame(features)
            mask = np.array(
                [needs_encoding(frame.iloc[:, j]) for j in range(n_cols)], dtype=bool
            )
        return mask
    if isinstance(discrete_features, (bool, np.bool_)):
        return np.full(n_cols, bool(discrete_features))
    mask = np.zeros(n_cols, dtype=bool)
    mask[_column_indices(discrete_features, n_cols, "discrete_features")] = True
    return mask


def _check_alpha(refine_alpha: float) -> float:
    if (
        isinstance(refine_alpha, (bool, str))
        or not np.isscalar(refine_alpha)
        or not 0 <= refine_alpha <= 1
    ):
        raise ValueError(f"refine_alpha must be a number from 0 to 1, got {refine_alpha!r}")
    return float(refine_alpha)


def _categories_win(
    binned: np.ndarray, raw: np.ndarray, target: np.ndarray, alpha: float
) -> bool:
    """Whether the raw values of a column say more about *target* than its bins.

    Two conditions, on codes of the column's rank bins, its values and the target:
    the values must be informative within the bins, by a test with error rate *alpha*
    that is valid for sparse tables, and their bias-corrected MI must be larger. The
    first keeps chance from choosing the larger of two noisy estimates; the second keeps
    nearly unique values binned, whose own table is too sparse to show what they know.
    """
    if refinement_p_value(binned, raw, target) > alpha:
        return False
    return _mi_discrete(raw, target, correction="expected") > _mi_discrete(
        binned, target, correction="expected"
    )


def _resolve_factors(refine_factors, bin_kwargs: dict, n_bins) -> tuple[int, ...]:
    """Validate *refine_factors*; ``None`` refines only the default bin count."""
    from .binning import EQUAL_FREQUENCY_METHODS

    ranks = bin_kwargs["method"] in EQUAL_FREQUENCY_METHODS
    if refine_factors is None:
        return DEFAULT_REFINE_FACTORS if ranks and n_bins is None else ()
    factors = np.atleast_1d(np.asarray(refine_factors))
    if factors.size == 0:
        return ()
    if factors.ndim != 1 or factors.dtype.kind not in "iu" or factors.min() < 2:
        raise ValueError("refine_factors must hold integers >= 2")
    if not ranks:
        raise ValueError("refine_factors needs binning='hybrid' or 'quantile'")
    return tuple(sorted({int(f) for f in factors}))


class _View(dict):
    """Discretize options of one column, with the codes they give (computed only once)."""

    coded: tuple[np.ndarray, int] | None = None
    #: The view of the first bins, if this one is finer.
    first: "_View | None" = None


def _refined_view(
    column: np.ndarray,
    bin_kwargs: dict,
    target: np.ndarray,
    null: ExpectedCounts,
    alpha: float,
    factors: tuple[int, ...],
) -> tuple[_View, SortedColumn]:
    """The first bins of a column, or finer ones where these say more about the target.

    One bin count misses effects that are narrower than its bins (periodic effects,
    thresholds near the end of the range), and many bins for every column drown weak
    effects in noise. Each finer resolution is nested in the first bins and must pass
    the test of :func:`table_refinement_p_value`, with the error rate shared between the
    resolutions tried. The largest bias-corrected MI among those that pass wins.
    Returns the view and the sorted column.
    """
    nested = NestedBins(column, bin_kwargs.get("n_bins"), factors, bin_kwargs["method"] == "hybrid")
    n_target = null.n_levels
    counts = np.bincount(
        nested.codes.astype(np.int64) * n_target + target, minlength=nested.n_atoms * n_target
    ).reshape(nested.n_atoms, n_target)

    def table(bins: np.ndarray) -> np.ndarray:
        return np.add.reduceat(counts, np.flatnonzero(np.diff(bins, prepend=-1)), axis=0)

    def information(t: np.ndarray) -> float:
        return xlogx_sum(t) - null.total(t.sum(axis=1))

    first = nested.bins[0]
    best, best_value = 0, information(table(first))
    for i in range(1, len(nested.refinements)):
        bins = nested.bins[i]
        fine = table(bins)
        value = information(fine)
        if value <= best_value:
            continue
        parent = first[np.flatnonzero(np.diff(bins, prepend=-1))]
        if table_refinement_p_value(fine, parent) <= alpha / (len(nested.refinements) - 1):
            best, best_value = i, value
    view = _View(bin_kwargs)
    view.coded = nested.row_codes(0)
    if best:
        finer = _View(bin_kwargs, refine=nested.refinements[best])
        finer.coded, finer.first = nested.row_codes(best), view
        return finer, nested.column
    return view, nested.column


def _column_views(
    features_array: np.ndarray,
    features: pd.DataFrame | np.ndarray,
    discrete_features,
    encoding: str | None,
    bin_kwargs: dict,
    target_codes: np.ndarray | None = None,
    alpha: float = DEFAULT_REFINE_ALPHA,
    factors: tuple[int, ...] = (),
    n_jobs: int = 1,
) -> list:
    """Per-column discretize options.

    Columns selected by *discrete_features* are categories. The others start with the
    bins of *bin_kwargs*; :func:`_refined_view` may choose one of the finer resolutions
    *factors*. With the default ``discrete_features="auto"``, a column with repeated values
    and more of them than bins may be ordinal (counts, amounts) or nominal (codes, IDs):
    binning its ranks helps the first and destroys the second. :func:`_categories_win`
    decides by the target. Without a target (pairwise MI) nothing is refined and this
    choice is made per pair. The legacy ``"fd"`` rule has its own treatment of integers.
    """
    mask = _discrete_mask(features, discrete_features, encoding)
    explicit = not (
        discrete_features is None
        or (isinstance(discrete_features, str) and discrete_features == "auto")
    )
    choose = not explicit and alpha > 0 and bin_kwargs.get("method") not in {None, "fd", "none"}
    if target_codes is not None:
        target_codes = np.asarray(target_codes).astype(np.int64)
        null = ExpectedCounts(np.bincount(target_codes), target_codes.size)

    def view_of(i: int) -> dict:
        if mask[i]:
            return _CATEGORICAL
        col = features_array[:, i]
        view, data = bin_kwargs, None
        if target_codes is not None and factors and alpha > 0:
            view, data = _refined_view(col, bin_kwargs, target_codes, null, alpha, factors)
        if not choose:
            return view
        data = data or SortedColumn(col)
        if not data.has_repeats:  # no value can be a category
            return view
        binned, n_binned = getattr(view, "coded", None) or discretize_codes(col, **view)[:2]
        raw, n_raw = data.write(None)
        if n_raw <= n_binned:
            return view
        if target_codes is None:
            return {"binned": bin_kwargs, "alpha": alpha}
        return _CATEGORICAL if _categories_win(binned, raw, target_codes, alpha) else view

    columns = range(features_array.shape[1])
    if n_jobs > 1:
        with ThreadPoolExecutor(n_jobs) as executor:
            return list(executor.map(view_of, columns))
    return [view_of(i) for i in columns]


def _binning_for(binning: dict | list | None, i: int) -> dict:
    """Options for column *i* from a shared dict or a per-column list."""
    if isinstance(binning, list):
        return binning[i] or {}
    return binning or {}


def _resolve_n_jobs(n_jobs: int | None, backend: str | None = None) -> int:
    """Validate the parallel options; ``None`` means 1 job and ``-1`` half the CPUs.

    *backend* chose between two kinds of worker processes. Parallel runs now use
    threads, so it is only checked.
    """
    if backend is not None:
        if backend not in {"multiprocessing", "joblib"}:
            raise ValueError("backend must be 'multiprocessing' or 'joblib'")
        warn_deprecated("backend", "It has no effect; set n_jobs, the number of threads.")
    if n_jobs is None:
        return 1
    if n_jobs == -1:
        return max(1, cpu_count() // 2)
    if not isinstance(n_jobs, (int, np.integer)) or isinstance(n_jobs, bool) or n_jobs < 1:
        raise ValueError(
            f"n_jobs must be -1 or a positive integer up to {cpu_count()}"
        )
    return int(n_jobs)


def _sample_indices(
    n_rows: int,
    n_samples: int,
    random_state: int | np.random.Generator | np.random.RandomState | None,
) -> np.ndarray:
    """Draw *n_samples* row indices without replacement.

    ``None`` uses the global NumPy random state (as before ``random_state``
    existed); an int seeds a fresh generator; a ``Generator`` or
    ``RandomState`` is used directly.
    """
    from sklearn.utils import check_random_state

    if isinstance(random_state, np.random.Generator):
        return random_state.choice(n_rows, size=n_samples, replace=False)
    return check_random_state(random_state).choice(n_rows, size=n_samples, replace=False)


def _prepare_inputs(
    features: pd.DataFrame | np.ndarray,
    target: pd.Series | np.ndarray | None,
    *,
    target_type: str | None,
    sample: float,
    encoding: str | None,
    random_state: int | np.random.Generator | np.random.RandomState | None = None,
    allow_missing: bool = True,
) -> tuple[np.ndarray, np.ndarray | None, str]:
    """Validate and preprocess feature and target arrays.

    With *allow_missing*, infinite feature values become NaN (with a warning) and NaN
    is left for the caller to use as a category. Without it both raise a ``ValueError``.
    """

    if not isinstance(features, (pd.DataFrame, np.ndarray)):
        raise TypeError("features must be a pandas or polars DataFrame or a numpy.ndarray")

    if np.ndim(features) != 2:
        raise ValueError("features must be 2-dimensional (n_samples, n_features)")

    type_given = target_type is not None
    target_type = target_type or "binary"
    if target_type not in _VALID_TARGET_TYPES:
        raise ValueError(f"target_type must be one of {sorted(_VALID_TARGET_TYPES)}")
    if target_type == "regression":
        warn_deprecated("target_type='regression'", "Use 'continuous', which does the same.")

    if encoding not in {None, "label", "frequency"}:
        raise ValueError("encoding must be 'label', 'frequency' or None")

    features_copy = features

    if target is not None:
        if not isinstance(target, (pd.Series, np.ndarray)):
            raise TypeError("target must be a pandas or polars Series or a numpy.ndarray")
        if len(features) != len(target):
            raise ValueError(
                "features and target must have the same number of rows"
            )
        if target_type in _CONTINUOUS_TARGET_TYPES:
            # Converted here so that every function bins the same numbers, whatever
            # dtype the target arrives in (object, datetime, nullable, ...).
            target_copy = to_float(target if isinstance(target, pd.Series) else target.ravel())
        else:
            target_copy = np.asarray(target).ravel()
        if pd.isna(target_copy).any():
            raise ValueError("target contains missing values")
        if target_type in _CONTINUOUS_TARGET_TYPES and np.isinf(target_copy).any():
            raise ValueError(
                "target contains infinite values, which cannot be binned; drop or clip those rows"
            )
    else:
        target_copy = None

    if target_copy is not None and target_type not in _CONTINUOUS_TARGET_TYPES:
        kind = target_copy.dtype.kind
        problem = None
        if kind == "f" and not np.array_equal(target_copy, np.round(target_copy)):
            problem = "non-integer float values"
        elif kind in "iufmM":
            n_values = len(_factorize(target_copy)[0])
            if n_values > max(2, len(target_copy) // 2):
                problem = f"{n_values} distinct values in {len(target_copy)} rows"
            elif n_values > 2 and not type_given:
                warn_user(
                    f"target_type was not given and the target holds {n_values} distinct "
                    "numbers; each is treated as a class. Pass target_type='classification' "
                    "to confirm that, or 'continuous' for a numeric target."
                )
        if problem:
            warn_user(
                f"target has {problem} but target_type={target_type!r}; "
                "each distinct value is treated as a class. Pass "
                "target_type='continuous' for a continuous target."
            )

    if not (0.0 < sample <= 1.0):
        raise ValueError("sample must be within (0, 1]")

    if sample < 1.0:
        n_samples = int(len(features_copy) * sample)
        idx = _sample_indices(len(features_copy), n_samples, random_state)
        if isinstance(features_copy, pd.DataFrame):
            features_copy = features_copy.iloc[idx]
        else:
            features_copy = features_copy[idx]
        if target_copy is not None:
            target_copy = target_copy[idx]

    if encoding is not None:
        features_copy, _ = encode_frame(features_copy, encoding, distinct=True)

    features_array = to_matrix(features_copy)
    if not allow_missing:
        bad = ~np.isfinite(features_array)
        if bad.any():
            cols = np.flatnonzero(bad.any(axis=0)).tolist()
            raise ValueError(
                f"features contain missing or infinite values in columns {cols}; this "
                "estimator has no category for them. Drop or impute those rows, or use "
                "select_features_by_mutual_information, which accepts them."
            )
    inf_mask = np.isinf(features_array)
    if inf_mask.any():
        cols = np.flatnonzero(inf_mask.any(axis=0)).tolist()
        warn_user(
            f"features contain +/-inf in columns {cols}; these values are treated "
            "as missing (grouped with NaN as one extra category)."
        )
        # np.where copies, so the caller's array is never modified.
        features_array = np.where(inf_mask, np.nan, features_array)
    if features_array.shape[0] == 0:
        raise ValueError(
            "no rows to compute mutual information on (empty input or sample too small)"
        )
    return features_array, target_copy, target_type


def _encode_target(
    target: np.ndarray, target_type: str, binning: dict | None = None
) -> np.ndarray:
    """Return integer category codes (as float64) for *target*.

    Discrete targets (``"binary"``/``"classification"``) are factorised as-is,
    so string and categorical labels are supported and classes are never
    binned. Continuous targets are discretised first.
    """
    if target_type in _CONTINUOUS_TARGET_TYPES:
        target = discretize(np.asarray(target, dtype=np.float64), **(binning or {}))
    _, codes = np.unique(target, return_inverse=True)
    return codes.reshape(-1).astype(np.float64)


BIAS_CORRECTIONS = (
    "expected",
    "miller_madow",
    "shuffle",
    "none",
    "grassberger",
    "chao_shen",
    "jackknife",
)

def _grassberger_g(counts: np.ndarray) -> np.ndarray:
    """Grassberger (2003) G(n) = psi(n) + (-1)^n / 2 * (psi((n+1)/2) - psi(n/2))."""
    from scipy.special import digamma

    c = counts.astype(np.float64)
    sign = np.where(counts % 2 == 0, 1.0, -1.0)
    return digamma(c) + 0.5 * sign * (digamma((c + 1.0) / 2.0) - digamma(c / 2.0))


def _entropy_grassberger(counts: np.ndarray, n: int) -> float:
    return float(np.log(n) - np.sum(counts * _grassberger_g(counts)) / n)


def _entropy_chao_shen(counts: np.ndarray, n: int) -> float:
    """Coverage-adjusted (Chao-Shen 2003) entropy estimate."""
    f1 = int(np.count_nonzero(counts == 1))
    if f1 == n:
        f1 = n - 1
    coverage = 1.0 - f1 / n
    pa = coverage * counts / n
    la = 1.0 - (1.0 - pa) ** n
    return float(-np.sum(pa * np.log(pa) / la))


def _entropy_jackknife(counts: np.ndarray, n: int) -> float:
    """Delete-one jackknife of the plug-in entropy, in closed form from counts.

    Removing one row from a cell with count ``c`` gives the entropy
    ``log(n-1) - (S - c log c + (c-1) log(c-1)) / (n-1)`` with
    ``S = sum c log c``; the jackknife averages those over all rows.
    """
    c = counts.astype(np.float64)
    c = c[c > 0]
    if n < 2:
        return 0.0
    clogc = c * np.log(c)
    s = clogc.sum()
    h = np.log(n) - s / n
    cm1 = c - 1.0
    cm1logcm1 = np.where(cm1 > 0, cm1 * np.log(np.where(cm1 > 0, cm1, 1.0)), 0.0)
    h_minus = np.log(n - 1) - (s - clogc + cm1logcm1) / (n - 1)
    h_dot = float(np.sum(c * h_minus) / n)
    return float(n * h - (n - 1) * h_dot)


def _mi_discrete(
    feature: np.ndarray,
    target: np.ndarray,
    *,
    correction: str = "shuffle",
    null: ExpectedCounts | None = None,
) -> float:
    """Return ``n`` times the bias-corrected MI (nats) of two discrete arrays.

    *correction* selects the bias correction:

    ``"shuffle"`` (default)
        Subtract the plug-in MI of one fixed-seed permutation of the target.
    ``"none"``
        Plug-in (maximum-likelihood) MI.
    ``"miller_madow"``
        Subtract ``(m_xy - m_x - m_y + 1) / (2n)``, the first-order bias with
        ``m`` the numbers of occupied cells (deterministic, no extra variance).
    ``"expected"``
        Subtract the exact expectation of the plug-in MI over all permutations of
        one variable (the "expected mutual information" of adjusted mutual information).
        Unbiased for independent variables whatever the size of the table.
    ``"grassberger"`` / ``"chao_shen"`` / ``"jackknife"``
        ``H(X) + H(Y) - H(X, Y)`` with the Grassberger (2003), Chao-Shen
        (2003) or delete-one jackknife entropy estimators.

    *null* holds the expected counts for *target*; pass it to score many features
    against the same target.
    """
    if correction not in BIAS_CORRECTIONS:
        raise ValueError(f"correction must be one of {BIAS_CORRECTIONS}")

    uniq_f, f_idx = _factorize(feature)
    uniq_t, t_idx = _factorize(target)
    f_idx = f_idx.reshape(-1)
    t_idx = t_idx.reshape(-1)
    n_t = len(uniq_t)
    n = f_idx.size

    count_f = np.bincount(f_idx)
    count_t = np.bincount(t_idx, minlength=n_t)

    f_offset = f_idx.astype(np.int64) * n_t
    dense = len(uniq_f) * n_t <= dense_limit(n)

    def joint_counts(t_codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        codes = f_offset + t_codes
        if dense:
            # O(n + k_f * k_t); exact same counts as a 2-D histogram.
            joint = np.bincount(codes, minlength=len(uniq_f) * n_t)
            cells = np.flatnonzero(joint)
            return cells, joint[cells]
        # Sparse path avoids a dense k_f x k_t table when both variables
        # have many distinct values (e.g. integer IDs).
        return np.unique(codes, return_counts=True)

    if correction in _TABLE_CORRECTIONS:
        cells, counts = joint_counts(t_idx)
        return _table_mi(correction, n, cells, counts, n_t, count_f, count_t)

    def stats(t_codes: np.ndarray) -> tuple[float, int]:
        counts = joint_counts(t_codes)[1].astype(np.float64)
        return float(counts @ np.log(counts)), counts.size

    xlogx, occupied = stats(t_idx)
    permutations = Permutations(n)
    value = _corrected_mi(
        correction,
        n,
        np.array([xlogx]),
        np.array([occupied]),
        xlogx_sum(count_f),
        int(np.count_nonzero(count_f)),
        xlogx_sum(count_t),
        int(np.count_nonzero(count_t)),
        lambda r, which: np.array([stats(permutations.apply(t_idx, r))[0]]),
        lambda: np.array([(null or ExpectedCounts(count_t, n)).total(count_f)]),
    )
    return float(value[0])


#: Corrections that need the whole joint count table. The others need only its sum of
#: ``c * log(c)`` and its number of occupied cells, which the kernel returns for many
#: columns at once.
_TABLE_CORRECTIONS = frozenset({"grassberger", "chao_shen", "jackknife"})


def _corrected_mi(
    correction: str,
    n: int,
    xlogx: np.ndarray,
    occupied: np.ndarray,
    xlogx_x: np.ndarray | float,
    levels_x: np.ndarray | int,
    xlogx_y: np.ndarray | float,
    levels_y: np.ndarray | int,
    permuted: Callable[[int, np.ndarray], np.ndarray],
    expected: Callable[[], np.ndarray],
) -> np.ndarray:
    """``n`` times the bias-corrected MI of several joint tables, from their statistics.

    This is the correction step; it does no counting. *xlogx* and *occupied* hold the
    sum of ``c * log(c)`` and the number of occupied cells of each joint table,
    ``xlogx_x``/``xlogx_y`` and ``levels_x``/``levels_y`` the same for the two margins.
    ``permuted(r, which)`` returns *xlogx* of the tables at positions *which* after the
    ``r``-th fixed permutation of one variable, and ``expected()`` the exact mean of
    *xlogx* over all permutations. *correction* is one of the corrections
    of :func:`_mi_discrete` outside :data:`_TABLE_CORRECTIONS`.
    """
    xlogx = np.asarray(xlogx, dtype=np.float64)
    everything = np.arange(xlogx.size)
    if correction == "shuffle":
        return xlogx - permuted(0, everything)
    if correction == "expected":
        return xlogx - expected()
    # sum c log c - sum c_x log c_x - sum c_y log c_y + n log n  =  n * plug-in MI
    plugin = xlogx - xlogx_x - xlogx_y + n * np.log(n)
    if correction == "none":
        return plugin
    if correction == "miller_madow":
        return plugin - 0.5 * (occupied - levels_x - levels_y + 1)
    raise ValueError(f"correction {correction!r} needs the whole count table")


def _table_mi(
    correction: str,
    n: int,
    cells: np.ndarray,
    counts: np.ndarray,
    n_t: int,
    count_f: np.ndarray,
    count_t: np.ndarray,
) -> float:
    """``n`` times the MI for the corrections that need the whole joint count table.

    *cells* are the occupied cells as ``row * n_t + column`` and *counts* their counts.
    """
    entropy = {
        "grassberger": _entropy_grassberger,
        "chao_shen": _entropy_chao_shen,
        "jackknife": _entropy_jackknife,
    }[correction]
    return n * (
        entropy(count_f, n) + entropy(count_t[count_t > 0], n) - entropy(counts, n)
    )


def _batch_mi(
    table: CodeTable,
    columns: np.ndarray,
    other: np.ndarray,
    n_other: int,
    correction: str,
    permutations: Permutations,
    *,
    permute_columns: bool = False,
    executor: ThreadPoolExecutor | None = None,
    n_jobs: int = 1,
) -> np.ndarray:
    """``n`` times the corrected MI of each of *columns* of *table* with the codes *other*.

    The values are those of ``_mi_discrete(column, other)``, whose permutation
    corrections permute *other*. With *permute_columns* they are those of
    ``_mi_discrete(other, column)``, which permutes the column; permuting one variable
    gives the same table as the inverse permutation of the other, so the columns stay
    in place either way.
    """
    columns = np.asarray(columns, dtype=np.intp)
    if correction in _TABLE_CORRECTIONS:
        return np.array(
            [
                _mi_discrete(other, table.codes[:, j], correction=correction)
                if permute_columns
                else _mi_discrete(table.codes[:, j], other, correction=correction)
                for j in columns
            ],
            dtype=np.float64,
        )
    count_other = np.bincount(other, minlength=n_other)

    def expected() -> np.ndarray:
        null = ExpectedCounts(count_other, table.n)
        return np.array([null.total(table.counts[j]) for j in columns])

    xlogx, occupied = joint_stats(table, columns, other, n_other, executor, n_jobs)

    def permuted(r: int, which: np.ndarray) -> np.ndarray:
        move = permutations.invert if permute_columns else permutations.apply
        return joint_stats(table, columns[which], move(other, r), n_other, executor, n_jobs)[0]

    return _corrected_mi(
        correction,
        table.n,
        xlogx,
        occupied,
        table.xlogx[columns],
        table.levels[columns],
        xlogx_sum(count_other),
        int(np.count_nonzero(count_other)),
        permuted,
        expected,
    )


def _column_codes(column: np.ndarray, binning: dict | None) -> tuple[np.ndarray, int] | None:
    """Codes and number of levels of a discretised column; ``None`` if it scores 0.

    A column with a single value (or only missing values) carries no information.
    Missing values are a category of their own, so a constant column with some of
    them does not count as constant.
    """
    coded = getattr(binning, "coded", None)
    if coded is not None and coded[1] > 1:
        return coded
    codes, levels, n_distinct = discretize_codes(column, **(binning or {}))
    if n_distinct == 0 or (n_distinct == 1 and not np.isnan(column).any()):
        return None
    return codes, levels


def _route_feature_selection(
    features: np.ndarray,
    target_codes: np.ndarray,
    n_jobs: int,
    verbose: bool,
    binning: dict | list | None = None,
    correction: str = "shuffle",
) -> np.ndarray:
    """MI of every column with the target codes.

    The columns are discretised and counted in blocks, so only one block of codes
    is in memory at a time. *n_jobs* threads share the work.
    """
    n, n_features = features.shape
    n_target = int(target_codes.max()) + 1
    target = target_codes.astype(code_dtype(n_target))
    permutations = Permutations(n)
    results = np.zeros(n_features)
    block = max(8 * n_jobs, BLOCK_CODES // n)
    progress = tqdm(total=n_features, position=0, leave=True) if verbose else None
    executor = ThreadPoolExecutor(n_jobs) if n_jobs > 1 else None
    try:
        for start in range(0, n_features, block):
            cols = range(start, min(start + block, n_features))
            coded = list(
                (executor.map if executor else map)(
                    lambda i: _column_codes(features[:, i], _binning_for(binning, i)), cols
                )
            )
            kept = [i for i, c in zip(cols, coded) if c is not None]
            if kept:
                table = CodeTable(*zip(*[c for c in coded if c is not None]))
                # The same labels, in the same row order, as in pairwise MI and the
                # rankers, so a permutation correction gives the same score everywhere.
                results[kept] = _batch_mi(
                    table,
                    np.arange(table.p),
                    target,
                    n_target,
                    correction,
                    permutations,
                    executor=executor,
                    n_jobs=n_jobs,
                )
            if progress is not None:
                progress.update(len(cols))
    finally:
        if executor is not None:
            executor.shutdown()
        if progress is not None:
            progress.close()
    return results / n


def _code_table(
    features: np.ndarray, binning: dict | list | None, executor: ThreadPoolExecutor | None
) -> CodeTable:
    """Discretise and factorise every column once.

    Missing values have their own code; the codes are small integers, column-major.
    """

    def encode(i: int) -> tuple[np.ndarray, int]:
        view = _binning_for(binning, i)
        return getattr(view, "coded", None) or discretize_codes(features[:, i], **view)[:2]

    coded = list((executor.map if executor else map)(encode, range(features.shape[1])))
    return CodeTable(*zip(*coded)) if coded else CodeTable([], [])


class _Ranker:
    """What the greedy rankers share: codes, relevance and pairwise MI on demand.

    Attributes
    ----------
    table : CodeTable of the discretised feature columns
    target : codes of the target, ``0..n_target-1``
    relevance : MI of every feature with the target (unclipped, nats)
    redundancy : with *keep_pairs*, pairwise MI between features, NaN for pairs not
        computed yet; otherwise ``None``, and memory does not grow with its square
    """

    def __init__(
        self,
        features: np.ndarray,
        target_codes: np.ndarray,
        binning: dict | list | None,
        correction: str,
        n_jobs: int,
        verbose: bool = False,
        k_features: int | None = None,
        keep_pairs: bool = False,
    ) -> None:
        self.n, self.n_features = features.shape
        #: Number of features to rank.
        self.n_ranked = _resolve_k(k_features, self.n_features)
        self.correction = correction
        self.n_jobs = n_jobs
        self.executor = ThreadPoolExecutor(n_jobs) if n_jobs > 1 else None
        self._progress = (
            tqdm(total=self.n_ranked, position=0, leave=True, desc="features ranked")
            if verbose
            else None
        )
        try:
            # Pairs of columns are counted in their first bins: with finer bins for both,
            # the joint tables get too sparse to measure anything.
            views = [_binning_for(binning, i) for i in range(self.n_features)]
            finer = [i for i, view in enumerate(views) if getattr(view, "first", None) is not None]
            first = [getattr(view, "first", None) or view for view in views]
            self.table = _code_table(features, first, self.executor)
            self.n_target = int(target_codes.max()) + 1
            self.target = target_codes.astype(code_dtype(self.n_target))
            self.permutations = Permutations(self.n)
            # Kept for JMI, which scores every pair against the same target.
            self.target_null = ExpectedCounts(np.bincount(self.target), self.n)
            self.relevance = self.mi_with(np.arange(self.n_features), self.target, self.n_target)
            #: Relevance in the first bins, the bins in which pairs are counted.
            self.first_relevance = self.relevance.copy()
            self._finer = {}
            if finer:
                table = CodeTable(*zip(*[views[i].coded for i in finer]))
                self._finer = {i: views[i].coded[0] for i in finer}
                self.relevance[finer] = self.mi_with(
                    np.arange(len(finer)), self.target, self.n_target, table=table
                )
        except BaseException:
            self.close()
            raise
        self.redundancy = None
        if keep_pairs:
            self.redundancy = np.full((self.n_features, self.n_features), np.nan)
            np.fill_diagonal(self.redundancy, 0.0)

    def __enter__(self) -> "_Ranker":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        if self.executor is not None:
            self.executor.shutdown()
        if self._progress is not None:
            self._progress.close()

    def step(self) -> None:
        """Report one more ranked feature on the progress bar."""
        if self._progress is not None:
            self._progress.update(1)

    def mi_with(
        self,
        columns: np.ndarray,
        other: np.ndarray,
        n_other: int,
        permute_columns: bool = False,
        table: CodeTable | None = None,
    ) -> np.ndarray:
        """MI (nats) of each of *columns* with the codes *other*; see :func:`_batch_mi`."""
        return (
            _batch_mi(
                self.table if table is None else table,
                columns,
                other,
                n_other,
                self.correction,
                self.permutations,
                permute_columns=permute_columns,
                executor=self.executor,
                n_jobs=self.n_jobs,
            )
            / self.n
        )

    def against(self, column: int, others: np.ndarray) -> np.ndarray:
        """MI of *column* with each of the feature columns *others*.

        With *keep_pairs* every pair is computed once and stored.
        """
        values = (
            np.full(len(others), np.nan)
            if self.redundancy is None
            else self.redundancy[others, column]
        )
        missing = np.isnan(values)
        codes, levels = self.table.codes[:, column], int(self.table.levels[column])
        # As _mi_discrete(column i, column j) for i < j: the later column is permuted.
        for later, side in ((True, others > column), (False, others < column)):
            part = np.flatnonzero(missing & side)
            if part.size:
                values[part] = self.mi_with(others[part], codes, levels, permute_columns=later)
        if self.redundancy is not None:
            self.redundancy[others, column] = self.redundancy[column, others] = values
        return values

    def evidence_tiers(self, alpha: float) -> np.ndarray:
        """How sure it is that each column says anything about the target.

        2: Pearson's test on the count table of its score passes at level *alpha*;
        1: it does not, but the corrected MI is above 0; 0: the corrected MI is not.
        Constant and empty columns, and categories that never repeat, are always in tier 0.
        """
        whole = np.zeros(self.n, dtype=np.int64)

        def passes(i: int) -> bool:
            codes = self._finer.get(i, self.table.codes[:, i])
            return refinement_p_value(whole, codes, self.target) <= alpha

        positive = np.flatnonzero(self.relevance > TIE_TOLERANCE)
        run = map if self.executor is None else self.executor.map
        tiers = np.zeros(self.n_features, dtype=np.int64)
        if alpha > 0:
            tiers[positive] = 1 + np.fromiter(run(passes, positive), dtype=np.int64, count=positive.size)
        else:
            tiers[positive] = 1
        return tiers

    def all_pairs(self) -> np.ndarray:
        """Complete and return the redundancy matrix (needs *keep_pairs*)."""
        for column in range(self.n_features - 1):
            self.against(column, np.arange(column + 1, self.n_features))
        return self.redundancy


def _resolve_k(k_features: int | None, n_features: int) -> int:
    """Number of features to rank: all for ``None``, never more than there are."""
    if k_features is None:
        return n_features
    if (
        isinstance(k_features, bool)
        or not isinstance(k_features, (int, np.integer))
        or k_features < 0
    ):
        raise ValueError(f"k_features must be None or an integer >= 0, got {k_features!r}")
    return min(int(k_features), n_features)


def _pairwise_codes(
    features: np.ndarray,
    n_jobs: int,
    verbose: bool,
    binning: dict | list | None = None,
    correction: str = "shuffle",
    discrete_columns: Iterable[int] = (),
) -> tuple[np.ndarray, CodeTable]:
    """Pairwise MI matrix (unclipped) and the code table of the discretised columns.

    Columns listed in *discrete_columns* (such as encoded class labels) are used
    as categories and never binned.
    """
    n, n_features = features.shape
    discrete_columns = set(discrete_columns)
    col_binning = [
        _CATEGORICAL if i in discrete_columns else _binning_for(binning, i)
        for i in range(n_features)
    ]
    # Columns with several candidate views (ambiguous integer columns without a
    # target): per pair, categories replace rank bins where they clearly win.
    alternatives, alpha = {}, 0.0
    for i, options in enumerate(col_binning):
        if "binned" in options:
            alternatives[i] = discretize_codes(features[:, i], **_CATEGORICAL)[0]
            col_binning[i], alpha = options["binned"], options["alpha"]

    executor = ThreadPoolExecutor(n_jobs) if n_jobs > 1 else None
    try:
        table = _code_table(features, col_binning, executor)
        permutations = Permutations(n)
        mi_matrix = np.zeros((n_features, n_features))
        rows: Iterable[int] = range(n_features - 1)
        if verbose:
            rows = tqdm(rows, position=0, leave=True)
        for i in rows:
            later = np.arange(i + 1, n_features)
            # As _mi_discrete(column i, column j) for i < j: column j is permuted.
            values = _batch_mi(
                table,
                later,
                table.codes[:, i],
                int(table.levels[i]),
                correction,
                permutations,
                permute_columns=True,
                executor=executor,
                n_jobs=n_jobs,
            )
            mi_matrix[i, later] = mi_matrix[later, i] = values / n
    finally:
        if executor is not None:
            executor.shutdown()

    for i, raw_i in alternatives.items():
        for j in range(n_features):
            if j == i or (j in alternatives and j < i):
                continue
            codes_i, codes_j = table.codes[:, i], table.codes[:, j]
            chosen_i, chosen_j = codes_i, codes_j
            if _categories_win(codes_i, raw_i, codes_j, alpha):
                chosen_i = raw_i
            if j in alternatives and _categories_win(codes_j, alternatives[j], chosen_i, alpha):
                chosen_j = alternatives[j]
                # Categories of j can reveal what those of i know, and only then.
                if chosen_i is codes_i and _categories_win(codes_i, raw_i, chosen_j, alpha):
                    chosen_i = raw_i
            if chosen_i is not codes_i or chosen_j is not codes_j:
                value = _mi_discrete(chosen_i, chosen_j, correction=correction) / n
                mi_matrix[i, j] = mi_matrix[j, i] = value

    return mi_matrix, table


def _route_pairwise_mi(
    features: np.ndarray,
    n_jobs: int,
    verbose: bool,
    binning: dict | list | None = None,
    correction: str = "shuffle",
    discrete_columns: Iterable[int] = (),
) -> np.ndarray:
    """Pairwise MI matrix (unclipped); see :func:`_pairwise_codes`."""
    return _pairwise_codes(features, n_jobs, verbose, binning, correction, discrete_columns)[0]


def select_features_by_mutual_information(
    features: pd.DataFrame | pl.DataFrame | np.ndarray,
    target: pd.Series | pl.Series | np.ndarray,
    *,
    target_type: str | None = None,
    n_jobs: int | None = None,
    verbose: bool | None = None,
    sample: float = 1.0,
    random_state: int | np.random.Generator | np.random.RandomState | None = None,
    encoding: str | None = None,
    binning: str | None = None,
    n_bins: int | str | Callable[[int], int] | None = None,
    bias_correction: str | None = None,
    discrete_features: bool | Iterable[int] | Iterable[bool] | str | None = None,
    refine_alpha: float = DEFAULT_REFINE_ALPHA,
    refine_factors: Iterable[int] | None = None,
    backend: str | None = None,
) -> np.ndarray:
    """Compute MI scores between each feature and *target*.

    Parameters
    ----------
    features : pandas.DataFrame, polars.DataFrame or numpy.ndarray
        Feature matrix.
    target : pandas.Series, polars.Series or numpy.ndarray
        Target vector.
    target_type : {{"binary", "classification", "continuous", "regression"}}, optional
        Type of *target*; defaults to ``"binary"``.
    n_jobs : int, optional
        Number of threads. Use ``-1`` for ``cpu_count() // 2``. The scores do not
        depend on it.
    backend : str, optional
        Deprecated and without effect; use *n_jobs*. Parallel runs use threads.
    verbose : bool, optional
        Display a progress bar.
    sample : float, optional
        Randomly sample this fraction of rows without replacement.
    random_state : int, numpy.random.Generator, numpy.random.RandomState or None
        Controls row sampling when ``sample < 1``. ``None`` uses the global
        NumPy random state.
    encoding : str, optional
        Encoding strategy for non-numeric columns.
    binning : str, optional
        Binning rule for numeric columns (see :func:`pymutualinfo.utils.discretize`);
        ``None`` uses :data:`DEFAULT_BINNING`.
    n_bins : int, str or callable, optional
        Bin count for the equal-frequency and uniform rules: an int, a rule name from
        :data:`pymutualinfo.binning.BIN_COUNT_RULES`, or a function of the number of rows.
    bias_correction : str, optional
        Bias correction of the plug-in estimate, one of
        :data:`BIAS_CORRECTIONS`; ``None`` uses :data:`DEFAULT_BIAS_CORRECTION`.
    discrete_features : "auto", bool, array of indices or boolean mask, optional
        Columns whose values are categories and must never be binned (for
        example label-encoded IDs). ``None``/``"auto"`` selects the
        non-numeric columns encoded by *encoding*.
    refine_alpha : float, optional
        Error rate of the test that turns an integer column from rank bins into
        categories (with automatic *discrete_features*): 0 always bins, larger values
        find weaker nominal columns at the price of more noise in the ranking.

    Returns
    -------
    numpy.ndarray
        Mutual information scores for each feature.
    """
    # The bias-corrected estimate can dip below zero for independent variables;
    # MI itself is non-negative, so report max(estimate, 0).
    return np.maximum(
        _unclipped_scores(
            features,
            target,
            target_type=target_type,
            n_jobs=n_jobs,
            verbose=verbose,
            sample=sample,
            random_state=random_state,
            encoding=encoding,
            binning=binning,
            n_bins=n_bins,
            bias_correction=bias_correction,
            discrete_features=discrete_features,
            refine_alpha=refine_alpha,
            refine_factors=refine_factors,
            backend=backend,
        ),
        0.0,
    )


def _unclipped_scores(
    features,
    target,
    *,
    target_type,
    n_jobs,
    verbose,
    sample,
    random_state,
    encoding,
    binning,
    n_bins,
    bias_correction,
    discrete_features,
    refine_alpha,
    refine_factors=None,
    backend=None,
) -> np.ndarray:
    """Scores before clipping at 0, which would tie most noise features."""
    features, target = as_pandas(features), as_pandas(target)
    verbose = bool(verbose)
    n_jobs = _resolve_n_jobs(n_jobs, backend)

    features_array, flat_target, target_type = _prepare_inputs(
        features,
        target,
        target_type=target_type,
        sample=sample,
        random_state=random_state,
        encoding=encoding,
    )

    bin_kwargs, correction = _resolve_estimator_options(binning, n_bins, bias_correction)
    target_codes = _encode_target(flat_target, target_type, bin_kwargs)
    views = _column_views(
        features_array, features, discrete_features, encoding, bin_kwargs, target_codes,
        _check_alpha(refine_alpha),
        _resolve_factors(refine_factors, bin_kwargs, n_bins),
        n_jobs,
    )
    return _route_feature_selection(
        features_array,
        target_codes,
        n_jobs,
        verbose,
        binning=views,
        correction=correction,
    )


def pairwise_mutual_information(
    features: pd.DataFrame | pl.DataFrame | np.ndarray,
    *,
    sample: float = 1.0,
    random_state: int | np.random.Generator | np.random.RandomState | None = None,
    encoding: str | None = None,
    n_jobs: int | None = None,
    verbose: bool | None = None,
    binning: str | None = None,
    n_bins: int | str | Callable[[int], int] | None = None,
    bias_correction: str | None = None,
    discrete_features: bool | Iterable[int] | Iterable[bool] | str | None = None,
    refine_alpha: float = DEFAULT_REFINE_ALPHA,
    backend: str | None = None,
) -> np.ndarray:
    """Return a symmetric matrix of MI scores between feature columns.

    Parameters
    ----------
    features : pandas.DataFrame, polars.DataFrame or numpy.ndarray
        Feature matrix.
    sample : float, optional
        Randomly sample this fraction of rows without replacement.
    random_state : int, numpy.random.Generator, numpy.random.RandomState or None
        Controls row sampling when ``sample < 1``. ``None`` uses the global
        NumPy random state.
    encoding : str, optional
        Encoding strategy for non-numeric columns.
    n_jobs : int, optional
        Number of threads. Use ``-1`` for ``cpu_count() // 2``. The scores do not
        depend on it.
    backend : str, optional
        Deprecated and without effect; use *n_jobs*. Parallel runs use threads.
    verbose : bool, optional
        Display a progress bar.
    binning : str, optional
        Binning rule for numeric columns (see :func:`pymutualinfo.utils.discretize`);
        ``None`` uses :data:`DEFAULT_BINNING`.
    n_bins : int, str or callable, optional
        Bin count for the equal-frequency and uniform rules: an int, a rule name from
        :data:`pymutualinfo.binning.BIN_COUNT_RULES`, or a function of the number of rows.
    bias_correction : str, optional
        Bias correction of the plug-in estimate, one of
        :data:`BIAS_CORRECTIONS`; ``None`` uses :data:`DEFAULT_BIAS_CORRECTION`.
    discrete_features : "auto", bool, array of indices or boolean mask, optional
        Columns whose values are categories and must never be binned (for
        example label-encoded IDs). ``None``/``"auto"`` selects the
        non-numeric columns encoded by *encoding*.
    refine_alpha : float, optional
        Error rate of the test that turns an integer column from rank bins into
        categories (with automatic *discrete_features*): 0 always bins, larger values
        find weaker nominal columns at the price of more noise in the ranking.
    """

    features = as_pandas(features)
    verbose = bool(verbose)
    n_jobs = _resolve_n_jobs(n_jobs, backend)
    bin_kwargs, correction = _resolve_estimator_options(binning, n_bins, bias_correction)

    features_array, _, _ = _prepare_inputs(
        features,
        None,
        target_type=None,
        sample=sample,
        random_state=random_state,
        encoding=encoding,
    )

    return np.maximum(
        _route_pairwise_mi(
            features_array,
            n_jobs,
            verbose,
            binning=_column_views(
                features_array, features, discrete_features, encoding, bin_kwargs,
                alpha=_check_alpha(refine_alpha),
            ),
            correction=correction,
        ),
        0.0,
    )


#: Scores closer than this (in nats) count as tied; the first column then wins. Sums
#: of the same numbers in another order differ by about 1e-16, which must not decide
#: a ranking.
TIE_TOLERANCE = 1e-12


def _first_best(scores: np.ndarray, ties: np.ndarray | None = None) -> int:
    """Index of the largest score; among scores tied with it, the first one.

    With *ties*, the largest of these values decides between tied scores before the
    position does.
    """
    best = np.flatnonzero(scores >= scores.max() - TIE_TOLERANCE)
    return int(best[0] if ties is None else best[_first_best(ties[best])])


def _mrmr_order(
    relevance: np.ndarray,
    redundancy,
    k_features: int | None = None,
    tiers: np.ndarray | None = None,
) -> np.ndarray:
    """Greedy mRMR ranking: relevance minus the mean redundancy with the columns chosen so far.

    The sum of the redundancies is kept per column and updated with the newest
    choice, so a round costs one pass over the columns. *redundancy* is the matrix
    of pairwise MI or a :class:`_Ranker`, which computes only the pairs that the
    first *k_features* choices need. Columns of a higher *tier* come first, whatever
    their scores; see :meth:`_Ranker.evidence_tiers`.
    """
    n_features = len(relevance)
    if tiers is None:
        tiers = np.zeros(n_features, dtype=np.int64)
    n_ranked = _resolve_k(k_features, n_features)
    if isinstance(redundancy, _Ranker):
        against, step_done = redundancy.against, redundancy.step
    else:
        def against(column: int, others: np.ndarray) -> np.ndarray:
            return redundancy[others, column]

        def step_done() -> None:
            pass

    ranking = np.empty(n_ranked, dtype=np.intp)
    total = np.zeros(n_features)
    taken = np.zeros(n_features, dtype=bool)
    for step in range(n_ranked):
        scores = relevance - total / step if step else relevance.astype(np.float64)
        scores[taken | (tiers < tiers[~taken].max())] = -np.inf
        best = _first_best(scores)
        ranking[step] = best
        taken[best] = True
        if step + 1 < n_ranked:
            rest = np.flatnonzero(~taken)
            total[rest] += against(best, rest)
        step_done()
    return ranking


def select_features_by_mrmr(
    features: pd.DataFrame | pl.DataFrame | np.ndarray,
    target: pd.Series | pl.Series | np.ndarray,
    *,
    target_type: str | None = None,
    sample: float = 1.0,
    random_state: int | np.random.Generator | np.random.RandomState | None = None,
    encoding: str | None = None,
    n_jobs: int | None = None,
    verbose: bool | None = None,
    return_scores: bool = False,
    binning: str | None = None,
    n_bins: int | str | Callable[[int], int] | None = None,
    bias_correction: str | None = None,
    discrete_features: bool | Iterable[int] | Iterable[bool] | str | None = None,
    refine_alpha: float = DEFAULT_REFINE_ALPHA,
    refine_factors: Iterable[int] | None = None,
    k_features: int | None = None,
    backend: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | np.ndarray:
    """Rank features using the mRMR criterion.

    Each step picks the column with the largest relevance minus mean redundancy with the
    columns chosen so far. Columns whose relevance passes a test at level ``refine_alpha``
    come first, then the others with a relevance above 0, then the rest; otherwise noise,
    which has no redundancy, would come before correlated real columns.

    ``binning``, ``n_bins``, ``bias_correction``, ``discrete_features`` and
    ``refine_alpha`` are as in :func:`select_features_by_mutual_information`.

    Parameters
    ----------
    k_features : int, optional
        Stop after this many features: the ranking then holds the best
        ``k_features`` columns, the same ones as the start of the full ranking.
        Only the pairs that these choices need are scored, which is much faster
        for wide tables. ``None`` ranks every column.
    return_scores : bool, optional
        Also return the relevance of every column and the redundancy matrix. With
        ``k_features`` the matrix holds NaN for the pairs that were not scored.
    """

    ranking, relevance, redundancy = _mrmr(
        features,
        target,
        target_type=target_type,
        sample=sample,
        random_state=random_state,
        encoding=encoding,
        n_jobs=n_jobs,
        verbose=verbose,
        binning=binning,
        n_bins=n_bins,
        bias_correction=bias_correction,
        discrete_features=discrete_features,
        refine_alpha=refine_alpha,
        refine_factors=refine_factors,
        k_features=k_features,
        backend=backend,
        keep_pairs=return_scores,
    )
    if return_scores:
        return ranking, np.maximum(relevance, 0.0), np.maximum(redundancy, 0.0)
    return ranking


def _mrmr(
    features,
    target,
    *,
    target_type,
    sample,
    random_state,
    encoding,
    n_jobs,
    verbose,
    binning,
    n_bins,
    bias_correction,
    discrete_features,
    refine_alpha,
    refine_factors,
    k_features,
    backend,
    keep_pairs=False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Ranking, MI of every column with the target and, with *keep_pairs*, redundancy."""
    features, target = as_pandas(features), as_pandas(target)
    verbose = bool(verbose)
    n_jobs = _resolve_n_jobs(n_jobs, backend)
    bin_kwargs, correction = _resolve_estimator_options(binning, n_bins, bias_correction)

    features_array, flat_target, target_type = _prepare_inputs(
        features,
        target,
        target_type=target_type,
        sample=sample,
        random_state=random_state,
        encoding=encoding,
    )

    _resolve_k(k_features, features_array.shape[1])  # validates
    alpha = _check_alpha(refine_alpha)
    target_codes = _encode_target(flat_target, target_type, bin_kwargs)
    views = _column_views(
        features_array, features, discrete_features, encoding, bin_kwargs, target_codes,
        alpha,
        _resolve_factors(refine_factors, bin_kwargs, n_bins),
        n_jobs,
    )
    with _Ranker(
        features_array, target_codes, views, correction, n_jobs, verbose, k_features, keep_pairs
    ) as ranker:
        tiers = ranker.evidence_tiers(alpha)
        ranking = _mrmr_order(ranker.relevance, ranker, k_features, tiers)
        if keep_pairs and k_features is None:
            ranker.all_pairs()
    return ranking, ranker.relevance, ranker.redundancy
