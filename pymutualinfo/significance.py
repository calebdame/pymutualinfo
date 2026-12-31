"""P-values for the mutual information of each feature with the target.

The null hypothesis is that a column says nothing about the target: every assignment of
the target values to the rows is equally likely. :func:`mutual_information_test` tests it
with Pearson's chi-square statistic on the count table that the score is computed from.
Pearson's statistic is used instead of the score itself because its first three
moments over all permutations are known exactly, also for very sparse tables.
"""

from __future__ import annotations

import warnings
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Callable, Iterable

import numpy as np
import pandas as pd

from ._kernel import dense_limit
from ._polars import as_pandas
from .binning import NestedBins
from .mutual_information import (
    _CATEGORICAL,
    DEFAULT_REFINE_ALPHA,
    _check_alpha,
    _column_views,
    _encode_target,
    _prepare_inputs,
    _resolve_estimator_options,
    _resolve_factors,
    _resolve_n_jobs,
    select_features_by_mutual_information,
)
from .utils import discretize_codes

if TYPE_CHECKING:
    import polars as pl

ADJUSTMENTS = ("holm", "bh")
METHODS = ("auto", "analytic", "permutation")

#: The analytic p-value is used if every cell expects this many rows (Cochran's rule for
#: the chi-square test) ...
_MIN_EXPECTED = 5.0
#: ... or if no single cell can, with a probability of ``_RARE_EVENT``, add more than
#: ``_CELL_SHARE`` of the distance from the mean of the statistic to its critical value at
#: that level. Otherwise a few rare rows that fall together make the far tail heavier than
#: the fitted distribution.
_RARE_EVENT = 1e-5
_CELL_SHARE = 0.5
#: With fewer rows than this outside the most frequent level, the statistic takes only a
#: handful of values and no continuous distribution fits it.
_MIN_MINORITY = 10
#: Permutations stop after this many results at least as extreme as the data. The
#: relative standard error of the p-value is then about ``1 / sqrt(100)``, or 10%.
_STOP_AFTER = 100
#: The formula for the third moment needs this many rows.
_MIN_ROWS = 6
#: Numbers drawn per block of permutations; affects speed and memory only.
_BLOCK = 1 << 21


# ---------------------------------------------------------------------------
# Moments of Pearson's statistic over all permutations
# ---------------------------------------------------------------------------


def _third_moment(a: tuple, b: tuple, n: float) -> float:
    """``E[(X2 / n)^3]`` over all permutations (Kazi-Aoual et al. 1995).

    Pearson's statistic is ``n * trace(P A P' B)``, with *A* and *B* the centred
    projections on the levels of the two variables and *P* a random permutation. Each
    argument holds four sums over such a projection *M*: its trace, the squares and the cubes
    of its diagonal, and the cubes of all its entries.
    """
    (t, s, d, u), (t2, s2, d2, u2) = a, b
    # The diagonal vector m of M gives m' M m = s - t^2 / n.
    q, q2 = s - t * t / n, s2 - t2 * t2 / n
    # Powers of the trace: T^3, T * trace(M^2), trace(M^3), with M^2 = M.
    c, c2 = t**3, t2**3
    e, e2 = t * t, t2 * t2
    n2, n3, n4 = n * n, n**3, n**4

    def both(x: float, y: float, x2: float, y2: float) -> float:
        return x * y2 + y * x2

    total = (
        n2 * (n + 1) * (n2 + 15 * n - 4) * d * d2
        + 4 * (n4 - 8 * n3 + 19 * n2 - 4 * n - 16) * u * u2
        + 24 * (n2 - n - 4) * both(u, q, u2, q2)
        + 6 * (n4 - 8 * n3 + 21 * n2 - 6 * n - 24) * q * q2
        + 12 * (n4 - n3 - 8 * n2 + 36 * n - 48) * s * s2
        + 12 * (n3 - 2 * n2 + 9 * n - 12) * both(t * s, s, t2 * s2, s2)
        + 3 * (n4 - 4 * n3 - 2 * n2 + 9 * n - 12) * t * s * t2 * s2
        + 24 * (n3 - 3 * n2 - 2 * n + 8) * both(s, u, s2, u2)
        + 24 * (n3 - 2 * n2 - 3 * n + 12) * both(s, q, s2, q2)
        + 12 * (n2 - n + 4) * both(t * s, u, t2 * s2, u2)
        + 6 * (2 * n3 - 7 * n2 - 3 * n + 12) * both(t * s, q, t2 * s2, q2)
        - 2 * n * (n - 1) * (n2 - n + 4) * both(2 * u + 3 * q, d, 2 * u2 + 3 * q2, d2)
        - 3 * n * (n - 1) ** 2 * (n + 4) * both(t * s + 4 * s, d, t2 * s2 + 4 * s2, d2)
        + 2 * n * (n - 1) * (n - 2) * both(c + 6 * e + 8 * t, d, c2 + 6 * e2 + 8 * t2, d2)
        + c * ((n3 - 9 * n2 + 23 * n - 14) * c2 + 6 * (n - 4) * e2 + 8 * t2)
        + 6 * e * ((n - 4) * c2 + (n3 - 9 * n2 + 24 * n - 14) * e2 + 4 * (n - 3) * t2)
        + 8 * t * (c2 + 3 * (n - 3) * e2 + (n3 - 9 * n2 + 26 * n - 22) * t2)
        - 16 * both(c, u, c2, u2)
        - 6 * (2 * n2 - 10 * n + 16) * both(e, u, e2, u2)
        - 8 * (3 * n2 - 15 * n + 16) * both(t, u, t2, u2)
        - (6 * n2 - 30 * n + 24) * both(c, q, c2, q2)
        - 6 * (4 * n2 - 20 * n + 24) * both(e, q, e2, q2)
        - 8 * (3 * n2 - 15 * n + 24) * both(t, q, t2, q2)
        - (n - 2)
        * (
            24 * both(c, s, c2, s2)
            + 6 * (2 * n2 - 10 * n + 24) * both(e, s, e2, s2)
            + 8 * (3 * n2 - 15 * n + 24) * both(t, s, t2, s2)
            + (3 * n2 - 15 * n + 6) * both(c, t * s, c2, t2 * s2)
            + 6 * (n2 - 5 * n + 6) * both(e, t * s, e2, t2 * s2)
            + 48 * both(t, t * s, t2, t2 * s2)
        )
    )
    return total / (n * (n - 1) * (n - 2) * (n - 3) * (n - 4) * (n - 5))


def _cumulants(rows: np.ndarray, cols: np.ndarray) -> tuple[float, float, float]:
    """Exact mean, variance and third central moment of Pearson's statistic.

    *rows* and *cols* are the margins of the count table, all positive.
    """
    n = float(rows.sum())

    def sums(counts: np.ndarray) -> tuple[float, float, float, float]:
        m = counts.astype(np.float64)
        diagonal = 1.0 / m - 1.0 / n
        return (
            m.size - 1.0,
            float(m @ diagonal**2),
            float(m @ diagonal**3),
            float(m**2 @ diagonal**3) - (n * n - float(m @ m)) / n**3,
        )

    r, c = rows.size, cols.size
    mean = n * (r - 1) * (c - 1) / (n - 1)
    # Variance: Haldane (1940), Dawid (1988).
    v_r, v_c = (r - 1) * (n - r) / (n - 1), (c - 1) * (n - c) / (n - 1)
    w_r = (n * float((1.0 / rows).sum()) - r * r) / (n - 2)
    w_c = (n * float((1.0 / cols).sum()) - c * c) / (n - 2)
    variance = 2 * n / (n - 3) * (v_r - w_r) * (v_c - w_c) + n * n / (n - 1) * w_r * w_c
    third = _third_moment(sums(rows), sums(cols), n) * n**3 - 3.0 * mean * variance - mean**3
    return mean, max(variance, 0.0), third


# ---------------------------------------------------------------------------
# One test: statistic, then its p-value
# ---------------------------------------------------------------------------


def _pearson(codes: np.ndarray, target: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Pearson's chi-square statistic of two code vectors, and the margins of their table."""
    x, y = codes.astype(np.int64), target.astype(np.int64)
    rows, cols = np.bincount(x), np.bincount(y)
    if rows.size * cols.size <= dense_limit(x.size):
        counts = np.bincount(x * cols.size + y, minlength=rows.size * cols.size)
        cells = np.flatnonzero(counts)
        counts = counts[cells]
    else:
        cells, counts = np.unique(x * cols.size + y, return_counts=True)
    r, c = np.divmod(cells, cols.size)
    shares = counts.astype(np.float64) ** 2 / (rows[r].astype(np.float64) * cols[c])
    return x.size * (float(shares.sum()) - 1.0), rows[rows > 0], cols[cols > 0]


def _exact_2x2(statistic: float, rows: np.ndarray, cols: np.ndarray) -> float:
    """Exact p-value for a table with two rows and two columns."""
    from scipy.special import gammaln

    n, r, c = int(rows.sum()), int(rows[0]), int(cols[0])
    k = np.arange(max(0, r + c - n), min(r, c) + 1)
    expected = r * c / n
    variance = expected * (n - r) * (n - c) / n**2
    k = k[(k - expected) ** 2 / variance >= statistic * (1 - 1e-9)]
    log_p = (
        gammaln(r + 1) - gammaln(k + 1) - gammaln(r - k + 1)
        + gammaln(n - r + 1) - gammaln(c - k + 1) - gammaln(n - r - c + k + 1)
        + gammaln(c + 1) + gammaln(n - c + 1) - gammaln(n + 1)
    )  # fmt: skip
    return float(min(1.0, np.exp(log_p).sum()))


def _gamma_tail(z: float, skewness: float) -> float:
    """Upper tail of the gamma distribution with mean 0, variance 1 and this skewness."""
    from scipy.special import gammainc, gammaincc, ndtr

    if abs(skewness) < 1e-4:
        return float(ndtr(-z))
    shape = 4.0 / skewness**2
    x = max(shape + np.sign(skewness) * z * np.sqrt(shape), 0.0)
    return float(gammaincc(shape, x) if skewness > 0 else gammainc(shape, x))


def _critical_value(skewness: float, level: float) -> float:
    """The ``z`` with ``_gamma_tail(z, skewness) == level``."""
    from scipy.special import gammainccinv, gammaincinv, ndtri

    if abs(skewness) < 1e-4:
        return float(-ndtri(level))
    shape = 4.0 / skewness**2
    if skewness > 0:
        return float((gammainccinv(shape, level) - shape) / np.sqrt(shape))
    return float((shape - gammaincinv(shape, level)) / np.sqrt(shape))


def _tail_is_smooth(
    rows: np.ndarray, cols: np.ndarray, deviation: float, skewness: float
) -> bool:
    """Whether the fitted gamma distribution describes the far tail of the statistic.

    The answer depends on the margins only, never on the observed association.
    """
    from scipy.stats import binom

    n = int(rows.sum())
    if rows.min() * cols.min() / n >= _MIN_EXPECTED:
        return True
    if n - max(rows.max(), cols.max()) < _MIN_MINORITY:
        return False
    r, c = np.meshgrid(np.unique(rows), np.unique(cols), indexing="ij")
    expected = r * c / n
    count = binom.isf(_RARE_EVENT, np.minimum(r, c), np.maximum(r, c) / n)
    largest = ((count - expected) ** 2 / expected).max()
    return bool(largest <= _CELL_SHARE * _critical_value(skewness, _RARE_EVENT) * deviation)


def _draw_statistics(
    rows: np.ndarray, cols: np.ndarray, size: int, rng: np.random.Generator
) -> np.ndarray:
    """Pearson's statistic of *size* random tables with the margins *rows* and *cols*."""
    n = int(rows.sum())
    if rows.size < cols.size:
        rows, cols = cols, rows
    # Cost of one draw: about 25 ns per row of data to shuffle, 60 ns per cell to draw.
    if 60 * rows.size * cols.size > 25 * n:
        x = np.repeat(np.arange(rows.size), rows)
        y = np.tile(np.repeat(np.arange(cols.size), cols), (size, 1))
        cells = rng.permuted(y, axis=1) + x * cols.size
        cells += np.arange(size)[:, None] * (rows.size * cols.size)
        counts = np.bincount(cells.ravel(), minlength=size * rows.size * cols.size)
        squares = counts.reshape(size, rows.size, cols.size).astype(np.float64) ** 2
        return n * (np.einsum("ijk,j,k->i", squares, 1.0 / rows, 1.0 / cols) - 1.0)
    # Fill the table cell by cell from hypergeometric distributions.
    left = np.tile(cols, (size, 1))
    total = np.zeros(size)
    for count in rows[:-1]:
        wanted = np.full(size, count)
        pool = left.sum(axis=1)
        for j in range(cols.size - 1):
            pool -= left[:, j]
            drawn = rng.hypergeometric(left[:, j], pool, wanted)
            wanted -= drawn
            left[:, j] -= drawn
            total += drawn.astype(np.float64) ** 2 / (float(count) * cols[j])
        left[:, -1] -= wanted
        total += wanted.astype(np.float64) ** 2 / (float(count) * cols[-1])
    total += (left.astype(np.float64) ** 2 / (float(rows[-1]) * cols)).sum(axis=1)
    return n * (total - 1.0)


def _permutation_p_value(
    statistic: float,
    rows: np.ndarray,
    cols: np.ndarray,
    n_permutations: int,
    rng: np.random.Generator,
) -> float:
    """Sequential permutation p-value (Besag and Clifford 1991).

    Drawing stops at the ``_STOP_AFTER``-th result at least as large as *statistic*, so
    columns without information cost few permutations. The p-value is valid either way.
    """
    threshold = statistic - 1e-9 * max(1.0, abs(statistic))
    largest = max(1, _BLOCK // (int(rows.sum()) + rows.size * cols.size))
    done = hits = 0
    size = 2 * _STOP_AFTER
    while done < n_permutations:
        size = min(size, largest, n_permutations - done)
        extreme = np.flatnonzero(_draw_statistics(rows, cols, size, rng) >= threshold)
        if hits + extreme.size >= _STOP_AFTER:
            return _STOP_AFTER / (done + int(extreme[_STOP_AFTER - hits - 1]) + 1)
        hits += extreme.size
        done += size
        size *= 4
    return (hits + 1) / (done + 1)


def _p_value(
    codes: np.ndarray,
    target: np.ndarray,
    method: str,
    n_permutations: int,
    rng: np.random.Generator,
) -> float:
    """P-value for "*codes* say nothing about *target*"."""
    statistic, rows, cols = _pearson(codes, target)
    if codes.size < _MIN_ROWS or rows.size < 2 or cols.size < 2:
        return 1.0
    mean, variance, third = _cumulants(rows, cols)
    if variance <= 1e-12 * mean:  # all levels are single rows: the statistic is constant
        return 1.0
    if method == "permutation":
        return _permutation_p_value(statistic, rows, cols, n_permutations, rng)
    if rows.size == cols.size == 2:
        return _exact_2x2(statistic, rows, cols)
    deviation = float(np.sqrt(variance))
    skewness = float(third / deviation**3)
    if method == "auto" and not _tail_is_smooth(rows, cols, deviation, skewness):
        return _permutation_p_value(statistic, rows, cols, n_permutations, rng)
    return _gamma_tail((statistic - mean) / deviation, skewness)


# ---------------------------------------------------------------------------
# Many features
# ---------------------------------------------------------------------------


def _candidate_codes(
    column: np.ndarray, view: dict, factors: tuple[int, ...]
) -> list[np.ndarray]:
    """Codes of a column in every form that the score can choose from."""
    options = view.get("binned", view)
    if factors and options.get("method") != "none":
        nested = NestedBins(column, options.get("n_bins"), factors, options["method"] == "hybrid")
        candidates = [nested.row_codes(i)[0] for i in range(len(nested.refinements))]
    else:
        candidates = [discretize_codes(column, **options)[0]]
    if "binned" in view:  # an integer column that may hold categories
        candidates.append(discretize_codes(column, **_CATEGORICAL)[0])
    return candidates


def _adjust(p_values: np.ndarray, method: str) -> np.ndarray:
    """P-values adjusted for the number of tests, by Holm or by Benjamini and Hochberg."""
    m = p_values.size
    order = np.argsort(p_values, kind="stable")
    ranked = p_values[order]
    if method == "holm":
        ranked = np.maximum.accumulate(ranked * (m - np.arange(m)))
    else:
        ranked = np.minimum.accumulate((ranked * m / np.arange(1, m + 1))[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(ranked, 1.0)
    return out


def mutual_information_test(
    features: pd.DataFrame | pl.DataFrame | np.ndarray,
    target: pd.Series | pl.Series | np.ndarray,
    *,
    target_type: str | None = None,
    adjust: str = "holm",
    method: str = "auto",
    n_permutations: int | None = None,
    random_state: int | np.random.Generator | None = 0,
    n_jobs: int | None = None,
    encoding: str | None = None,
    binning: str | None = None,
    n_bins: int | str | Callable[[int], int] | None = None,
    bias_correction: str | None = None,
    discrete_features: bool | Iterable[int] | Iterable[bool] | str | None = None,
    refine_alpha: float = DEFAULT_REFINE_ALPHA,
    refine_factors: Iterable[int] | None = None,
) -> pd.DataFrame:
    """Score each feature and test whether it says anything about *target*.

    Parameters
    ----------
    features : pandas.DataFrame, polars.DataFrame or numpy.ndarray
        Feature matrix. Missing values are a category of their own, so a column whose
        missing values depend on the target gets a small p-value too.
    target : pandas.Series, polars.Series or numpy.ndarray
        Target vector.
    target_type : {"binary", "classification", "continuous", "regression"}, optional
        Type of *target*; defaults to ``"binary"``.
    adjust : {"holm", "bh"}, default "holm"
        Correction for the number of features. ``"holm"`` limits the chance of one or
        more false discoveries; ``"bh"`` (Benjamini-Hochberg) limits the expected share of
        false discoveries among the selected features and selects more.
    method : {"auto", "analytic", "permutation"}, default "auto"
        ``"auto"`` uses a formula where it is accurate and permutations for
        tables with few rows in rare levels. ``"analytic"`` never permutes, which is
        fast but can understate small p-values of such tables. ``"permutation"`` always
        permutes.
    n_permutations : int, optional
        Largest number of permutations per test; it limits how small a permutation p-value
        can get. The default is 500 per feature, at least 9,999: a column that no
        permutation reaches then has a Holm-adjusted p-value of 0.01 or less.
    random_state : int, numpy.random.Generator or None, default 0
        Seed of the permutations. ``None`` gives different permutations in every call.
    n_jobs : int, optional
        Number of threads. The result does not depend on it.
    encoding, binning, n_bins, bias_correction, discrete_features : optional
    refine_alpha, refine_factors : optional
        Estimator options, as in
        :func:`pymutualinfo.select_features_by_mutual_information`. *bias_correction*
        changes the score only.

    Returns
    -------
    pandas.DataFrame
        One row per feature, in column order: ``feature`` (name, or position for an
        array), ``score`` (as from :func:`select_features_by_mutual_information`),
        ``p_value`` and ``p_adjusted``.

    Notes
    -----
    The score picks the number of bins of a column, and whether an integer column holds
    categories, with the help of the target. The p-value covers that choice: every form
    that the score can pick is tested, and the smallest p-value is multiplied by the number of
    forms (Bonferroni).
    """
    if adjust not in ADJUSTMENTS:
        raise ValueError(f"adjust must be one of {ADJUSTMENTS}")
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if n_permutations is not None and (
        isinstance(n_permutations, bool)
        or not isinstance(n_permutations, (int, np.integer))
        or n_permutations < 1
    ):
        raise ValueError(f"n_permutations must be a positive integer, got {n_permutations!r}")
    features, target = as_pandas(features), as_pandas(target)
    options = dict(
        encoding=encoding,
        binning=binning,
        n_bins=n_bins,
        discrete_features=discrete_features,
        refine_alpha=refine_alpha,
        refine_factors=refine_factors,
    )
    scores = select_features_by_mutual_information(
        features,
        target,
        target_type=target_type,
        n_jobs=n_jobs,
        bias_correction=bias_correction,
        **options,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the call above has already given them
        matrix, flat_target, target_type = _prepare_inputs(
            features, target, target_type=target_type, sample=1.0, encoding=encoding
        )
        bin_kwargs, _ = _resolve_estimator_options(binning, n_bins, bias_correction)
    codes = _encode_target(flat_target, target_type, bin_kwargs).astype(np.int64)
    # Without a target, an integer column that could hold categories keeps both views.
    views = _column_views(
        matrix, features, discrete_features, encoding, bin_kwargs, None, _check_alpha(refine_alpha)
    )
    factors = _resolve_factors(refine_factors, bin_kwargs, n_bins) if refine_alpha > 0 else ()
    n_features = matrix.shape[1]
    if n_permutations is None:
        # Up to 5 tries per column (4 bin counts, categories): 5 / (500 m) * m = 0.01.
        n_permutations = max(9_999, 500 * n_features)
    seeds = np.random.default_rng(random_state).integers(2**63, size=n_features)

    def test(i: int) -> float:
        rng = np.random.default_rng(int(seeds[i]))
        candidates = _candidate_codes(matrix[:, i], views[i], factors)
        smallest = min(_p_value(c, codes, method, int(n_permutations), rng) for c in candidates)
        return min(1.0, len(candidates) * smallest)  # Bonferroni: one try per form

    jobs = _resolve_n_jobs(n_jobs)
    if jobs > 1:
        with ThreadPoolExecutor(jobs) as executor:
            p_values = np.array(list(executor.map(test, range(n_features))), dtype=np.float64)
    else:
        p_values = np.array([test(i) for i in range(n_features)], dtype=np.float64)
    names = features.columns if isinstance(features, pd.DataFrame) else range(n_features)
    return pd.DataFrame(
        {
            "feature": list(names),
            "score": scores,
            "p_value": p_values,
            "p_adjusted": _adjust(p_values, adjust),
        }
    )
