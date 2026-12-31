"""Exhaustive search for feature pairs that are informative together.

The screen reduces every column to a few levels and counts the joint table of all
pairs with matrix products of one-hot blocks, so its cost is that of a few matrix
multiplications. The best pairs are then scored with the package's full estimator.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Iterable, Iterator

import numpy as np
import pandas as pd
from tqdm import tqdm

from ._polars import as_pandas
from .binning import equal_frequency_codes
from .mutual_information import (
    _CONTINUOUS_TARGET_TYPES,
    DEFAULT_CATEGORY_ALPHA,
    _check_alpha,
    _column_views,
    _discrete_mask,
    _encode_target,
    _mi_discrete,
    _prepare_inputs,
    _resolve_estimator_options,
)
from .utils import discretize_with_missing

if TYPE_CHECKING:
    import polars as pl

#: Columns with at most this many distinct values keep them as levels in the screen;
#: categorical columns with more keep the most frequent ones and pool the rest. Default of
#: the argument ``max_category_levels``.
MAX_CATEGORY_LEVELS = 8
#: One-hot columns per block and rows per chunk; they bound the memory of the screen.
_BLOCK_LEVELS = 1024
_CHUNK_ROWS = 16384
#: Count tables held at a time while permutations are screened (4 MB each).
_MAX_TABLES = 64

_RESULT_COLUMNS = [
    "feature_1", "feature_2", "index_1", "index_2",
    "synergy", "gain", "joint_mi", "mi_1", "mi_2", "p_synergy", "p_gain",
]  # fmt: skip


# ---------------------------------------------------------------------------
# Coarse levels
# ---------------------------------------------------------------------------


def _coarse_codes(
    column: np.ndarray, n_levels: int, categorical: bool = False, keep: int = MAX_CATEGORY_LEVELS
) -> np.ndarray:
    """Codes ``0..k-1`` of *column* for the screen; missing values get their own code."""
    missing = np.isnan(column)
    observed = column[~missing]
    codes = np.zeros(column.size, dtype=np.int64)
    if observed.size:
        uniq, inverse, counts = np.unique(observed, return_inverse=True, return_counts=True)
        inverse = inverse.reshape(-1)
        if len(uniq) > max(keep, n_levels):
            if categorical:
                by_frequency = np.argsort(-counts, kind="stable")
                level = np.full(len(uniq), keep - 1)
                level[by_frequency[: keep - 1]] = np.arange(keep - 1)
                inverse = level[inverse]
            else:
                inverse = equal_frequency_codes(observed, n_levels, separate_point_masses=True)
        codes[~missing] = inverse
        codes[missing] = inverse.max() + 1
    return np.unique(codes, return_inverse=True)[1].reshape(-1)


def _half_codes(column: np.ndarray) -> np.ndarray:
    """0 for the lower and 1 for the upper half of *column*, NaN where it is missing."""
    out = np.full(column.size, np.nan, dtype=np.float32)
    observed = ~np.isnan(column)
    if observed.any():
        out[observed] = equal_frequency_codes(column[observed], 2)
    return out


def _coarse_matrix(
    features: np.ndarray, categorical: np.ndarray, n_levels: int, keep: int = MAX_CATEGORY_LEVELS
) -> tuple[np.ndarray, np.ndarray]:
    """Level codes of all columns and the number of levels of each."""
    codes = np.empty(features.shape, dtype=np.int16)
    for j in range(features.shape[1]):
        codes[:, j] = _coarse_codes(features[:, j], n_levels, bool(categorical[j]), keep)
    return codes, codes.max(axis=0).astype(np.int64) + 1


# ---------------------------------------------------------------------------
# Count tables
# ---------------------------------------------------------------------------


def _blocks(levels: np.ndarray, max_levels: int) -> list[slice]:
    """Consecutive columns with at most *max_levels* one-hot columns per block."""
    blocks, start, total = [], 0, 0
    for j, k in enumerate(levels):
        if j > start and total + k > max_levels:
            blocks.append(slice(start, j))
            start, total = j, 0
        total += k
    blocks.append(slice(start, len(levels)))
    return blocks


def _one_hot(codes: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """float32 indicator matrix with one column per level of each column."""
    offsets = np.cumsum(levels) - levels
    out = np.zeros((codes.shape[0], int(levels.sum())), dtype=np.float32)
    out[np.arange(codes.shape[0])[:, None], offsets + codes] = 1.0
    return out


def _class_tables(
    codes_a: np.ndarray, levels_a: np.ndarray, codes_b: np.ndarray, levels_b: np.ndarray,
    targets: np.ndarray, n_classes: int, chunk_rows: int = _CHUNK_ROWS,
) -> np.ndarray:  # fmt: skip
    """Exact counts ``[target, class, level of a, level of b]`` for two column blocks.

    *targets* holds one vector of class codes per row. The products are exact in
    float32 because a chunk has far fewer than ``2**24`` rows; sums over chunks
    are kept in int32. The last class is left out (it follows from the total).
    """
    shape = (len(targets), n_classes - 1, int(levels_a.sum()), int(levels_b.sum()))
    tables = np.zeros(shape, dtype=np.int32)
    for start in range(0, codes_a.shape[0], chunk_rows):
        rows = slice(start, start + chunk_rows)
        a = _one_hot(codes_a[rows], levels_a)
        b = a if codes_b is codes_a else _one_hot(codes_b[rows], levels_b)
        for t, target in enumerate(targets):
            for c in range(n_classes - 1):
                members = np.flatnonzero(target[rows] == c)
                tables[t, c] += (a[members].T @ b[members]).astype(np.int32)
    return tables


# ---------------------------------------------------------------------------
# Screening statistics
# ---------------------------------------------------------------------------


def _chi2_to_z(statistic: np.ndarray, df: np.ndarray) -> np.ndarray:
    """Normal score of chi-square statistics (Wilson-Hilferty); ``-inf`` without any df."""
    safe = np.maximum(df, 1)
    spread = 2.0 / (9.0 * safe)
    z = (np.cbrt(np.maximum(statistic, 0.0) / safe) - (1.0 - spread)) / np.sqrt(spread)
    return np.where(df > 0, z, -np.inf)


class _TableScreen:
    """Scores of all pairs from the joint tables of coarse levels.

    For levels ``a``, ``b`` and class ``y`` two likelihood-ratio statistics are used:

    * synergy, ``2n (I(a,b;y) - I(a;y) - I(b;y))`` with ``(ka-1)(kb-1)(c-1)`` degrees of
      freedom,
    * gain, ``2n (I(a,b;y) - max(I(a;y), I(b;y)))``: what the weaker column adds to the
      stronger one, with ``ka (kb-1)(c-1)`` degrees of freedom.

    Only occupied cells of the ``a x b`` table count. Both become normal scores, which
    makes pairs with different numbers of levels comparable.
    """

    statistics = ("synergy", "gain")

    def __init__(self, codes, levels, target, n_classes):
        self.codes, self.levels, self.n_classes = codes, levels, n_classes
        n = codes.shape[0]
        counts = np.arange(n + 1, dtype=np.float64)
        self.xlogx = counts * np.log(np.maximum(counts, 1.0))
        self.offset = self.xlogx[n] - self.xlogx[np.bincount(target)].sum()
        self.blocks = _blocks(levels, _BLOCK_LEVELS)

    def _marginals(self, block: slice, targets: np.ndarray) -> np.ndarray:
        """``n`` times the plug-in MI of each column of *block* with each target."""
        out = np.empty((len(targets), block.stop - block.start))
        for k, j in enumerate(range(block.start, block.stop)):
            scaled = self.codes[:, j].astype(np.int64) * self.n_classes
            size = int(self.levels[j]) * self.n_classes
            total = self.xlogx[np.bincount(self.codes[:, j])].sum()
            for t, target in enumerate(targets):
                cells = self.xlogx[np.bincount(scaled + target, minlength=size)].sum()
                out[t, k] = cells - total + self.offset
        return out

    def scan(self, targets: np.ndarray, progress) -> Iterator[tuple]:
        """Yield ``(target index, rows, columns, {statistic: scores})`` per block pair."""
        batch = max(1, _MAX_TABLES // self.n_classes)
        zero = np.zeros((1, self.codes.shape[0]), dtype=np.int8)
        for first in range(0, len(targets), batch):
            part = targets[first : first + batch]
            marginals = [self._marginals(block, part) for block in self.blocks]
            for i, block_i in enumerate(self.blocks):
                for j in range(i, len(self.blocks)):
                    block_j = self.blocks[j]
                    a = self.codes[:, block_i]
                    b = a if i == j else self.codes[:, block_j]
                    ka, kb = self.levels[block_i], self.levels[block_j]
                    total = _class_tables(a, ka, b, kb, zero, 2)[0, 0]
                    tables = _class_tables(a, ka, b, kb, part, self.n_classes)
                    for t in range(len(part)):
                        scores = self._scores(
                            tables[t], total, ka, kb, marginals[i][t], marginals[j][t]
                        )
                        yield first + t, block_i.start, block_j.start, i == j, scores
                    progress(len(part) / len(targets))

    def _scores(self, tables, total, ka, kb, mi_a, mi_b) -> dict:
        starts_a, starts_b = np.cumsum(ka) - ka, np.cumsum(kb) - kb

        def per_pair(cells):
            return np.add.reduceat(np.add.reduceat(cells, starts_a, axis=0), starts_b, axis=1)

        cells = self.xlogx[total - tables.sum(axis=0)] - self.xlogx[total]
        for table in tables:
            cells += self.xlogx[table]
        joint = per_pair(cells) + self.offset
        occupied = per_pair((total > 0).astype(np.int64))
        ka, kb = ka[:, None], kb[None, :]
        mi_a, mi_b = mi_a[:, None], mi_b[None, :]
        free = self.n_classes - 1
        # Adding b to a frees occupied - ka cells, adding a to b occupied - kb.
        gain_a, gain_b = joint - mi_b, joint - mi_a
        gain = np.minimum(
            _chi2_to_z(2.0 * gain_a, (occupied - kb) * free),
            _chi2_to_z(2.0 * gain_b, (occupied - ka) * free),
        )
        synergy = _chi2_to_z(2.0 * (joint - mi_a - mi_b), (occupied - ka - kb + 1) * free)
        return {"synergy": synergy, "gain": gain}


class _SignScreen:
    """Scores of all pairs from products of two-level columns.

    Every column becomes a standardised two-level variable (missing entries 0). The
    score of a pair is the correlation of the product ``a * b`` with the target, for
    which one matrix product per target dimension is enough. It only sees patterns
    that a split of each column into a lower and an upper half shows.
    """

    statistics = ("synergy",)

    def __init__(self, features, n_classes, ordered):
        self.n_classes, self.ordered = n_classes, ordered
        self.signs = np.zeros(features.shape, dtype=np.float32)
        for j in range(features.shape[1]):
            upper = _half_codes(features[:, j])
            observed = ~np.isnan(upper)
            if observed.any() and np.ptp(upper[observed]) > 0:
                values = upper[observed]
                self.signs[observed, j] = (values - values.mean()) / values.std()
        self.blocks = _blocks(np.ones(features.shape[1], dtype=np.int64), _BLOCK_LEVELS)

    def _target_columns(self, target: np.ndarray) -> np.ndarray:
        """Orthonormal contrasts of the target, scaled to unit variance."""
        if self.ordered:
            columns = target[:, None].astype(np.float64)
        else:
            columns = (target[:, None] == np.arange(self.n_classes)).astype(np.float64)
        columns = columns - columns.mean(axis=0)
        u, s, _ = np.linalg.svd(columns, full_matrices=False)
        return (u[:, s > 1e-9 * s[0]]).astype(np.float32)

    def scan(self, targets: np.ndarray, progress) -> Iterator[tuple]:
        for t, target in enumerate(targets):
            columns = self._target_columns(target)
            for i, block_i in enumerate(self.blocks):
                for block_j in self.blocks[i:]:
                    a, b = self.signs[:, block_i], self.signs[:, block_j]
                    statistic = np.zeros((a.shape[1], b.shape[1]))
                    for weight in columns.T:
                        product = np.zeros(statistic.shape, dtype=np.float32)
                        for start in range(0, a.shape[0], _CHUNK_ROWS):
                            rows = slice(start, start + _CHUNK_ROWS)
                            product += (a[rows] * weight[rows, None]).T @ b[rows]
                        statistic += product.astype(np.float64) ** 2
                    z = _chi2_to_z(statistic, np.full(1, columns.shape[1]))
                    same = block_i is block_j
                    yield t, block_i.start, block_j.start, same, {"synergy": z}
                    progress(1.0 / len(targets))


def _log_tail(z: np.ndarray) -> np.ndarray:
    """``-log P(Z > z)`` for a standard normal ``Z``, accurate far into the tail."""
    from scipy.special import log_ndtr

    return -log_ndtr(-np.asarray(z, dtype=np.float64))


def _familywise_p(z: np.ndarray, maxima: np.ndarray, n_pairs: int) -> np.ndarray:
    """P-values that account for the search over all pairs.

    The largest of ``m`` independent ``-log(p)`` values follows a Gumbel distribution
    with location ``log(m)`` and scale 1. Location and scale are fitted to the
    *maxima* of the permuted targets; the scale is never set below 1.
    """
    location, scale = np.log(max(n_pairs, 1)), 1.0
    if len(maxima):
        largest = _log_tail(maxima)
        if len(maxima) > 1:
            scale = max(1.0, float(np.std(largest, ddof=1)) * np.sqrt(6.0) / np.pi)
        location = float(np.mean(largest)) - np.euler_gamma * scale
    with np.errstate(over="ignore"):
        return -np.expm1(-np.exp(-(_log_tail(z) - location) / scale))


def _run_screen(screen, targets, rank_by, n_pairs, verbose):
    """Best pairs for the first target and the largest scores of every other one."""
    maxima = {name: np.full(len(targets), -np.inf) for name in screen.statistics}
    best = {name: np.empty(0) for name in ("i", "j", *screen.statistics)}
    n_blocks = len(screen.blocks)
    total = n_blocks * (n_blocks + 1) // 2
    with tqdm(total=total, disable=not verbose, leave=True) as bar:
        for t, start_i, start_j, same, scores in screen.scan(targets, bar.update):
            if same:
                keep = np.triu(np.ones(scores["synergy"].shape, dtype=bool), 1)
                scores = {name: np.where(keep, s, -np.inf) for name, s in scores.items()}
            if t > 0:
                for name, s in scores.items():
                    maxima[name][t] = max(maxima[name][t], s.max())
                continue
            ranked = scores[rank_by].reshape(-1)
            top = np.arange(ranked.size)
            if ranked.size > n_pairs:
                top = np.argpartition(-ranked, n_pairs - 1)[:n_pairs]
            top = top[np.isfinite(ranked[top])]
            i, j = np.unravel_index(top, scores[rank_by].shape)
            found = {"i": i + start_i, "j": j + start_j}
            found.update({name: s.reshape(-1)[top] for name, s in scores.items()})
            merged = {name: np.concatenate([best[name], found[name]]) for name in best}
            order = np.lexsort((merged["j"], merged["i"], -merged[rank_by]))[:n_pairs]
            best = {name: values[order] for name, values in merged.items()}
    return best, {name: values[1:] for name, values in maxima.items()}


def _score_pairs(
    features: np.ndarray,
    target_codes: np.ndarray,
    pairs: list[tuple[int, int]],
    views,
    correction: str,
) -> tuple[dict[int, float], list[float]]:
    """MI with the target of every column in *pairs*, and of every pair jointly.

    *views* maps a column to its discretize options.
    """
    n_samples = features.shape[0]
    codes, n_levels, single = {}, {}, {}
    for i in sorted({i for pair in pairs for i in pair}):
        disc = discretize_with_missing(features[:, i], **views[i])
        uniq, idx = np.unique(disc, return_inverse=True)
        codes[i] = idx.reshape(-1).astype(np.int64)
        n_levels[i] = len(uniq)
        single[i] = _mi_discrete(codes[i], target_codes, correction=correction) / n_samples
    joint = [
        _mi_discrete(codes[i] * n_levels[j] + codes[j], target_codes, correction=correction)
        / n_samples
        for i, j in pairs
    ]
    return single, joint


def search_feature_pairs(
    features: pd.DataFrame | pl.DataFrame | np.ndarray,
    target: pd.Series | pl.Series | np.ndarray,
    *,
    target_type: str | None = None,
    n_pairs: int = 20,
    rank_by: str = "synergy",
    screen: str = "table",
    n_levels: int = 4,
    n_permutations: int = 20,
    max_category_levels: int = MAX_CATEGORY_LEVELS,
    sample: float = 1.0,
    random_state: int | np.random.Generator | np.random.RandomState | None = None,
    encoding: str | None = None,
    verbose: bool | None = None,
    binning: str | None = None,
    n_bins: int | str | Callable[[int], int] | None = None,
    bias_correction: str | None = None,
    discrete_features: bool | Iterable[int] | Iterable[bool] | str | None = None,
    category_alpha: float = DEFAULT_CATEGORY_ALPHA,
) -> pd.DataFrame:
    """Search all feature pairs for information that only the pair carries.

    Every pair is screened on a coarse table (*n_levels* quantile bins per column,
    missing values as a level of their own), the best *n_pairs* are scored with the
    full estimator, and permutations of the target give p-values that account for
    the number of pairs searched. Finds patterns such as XOR, in which neither
    column is informative alone, in thousands of columns.

    Parameters
    ----------
    features, target, target_type, sample, encoding : optional
        As in :func:`pymutualinfo.select_features_by_mutual_information`. A
        continuous target is binned like the features.
    n_pairs : int, optional
        Number of pairs to return.
    rank_by : {{"synergy", "gain"}}, optional
        ``"synergy"`` looks for ``I(X1, X2; Y) > I(X1; Y) + I(X2; Y)``, as in XOR.
        ``"gain"`` looks for ``I(X1, X2; Y) > max(I(X1; Y), I(X2; Y))``: both columns
        are needed, also when each is informative alone and the synergy is small,
        as in a noisy ring. It also reports pairs of independent main effects.
    screen : {{"table", "sign"}}, optional
        ``"sign"`` splits every column in two and correlates products of pairs with the
        target. It is many times faster, for tables with tens of thousands of columns,
        but only sees patterns that such a split shows, ignores missing values and
        supports only ``rank_by="synergy"``.
    n_levels : int, optional
        Quantile bins per column in the ``"table"`` screen. More bins resolve finer
        patterns but weaken the evidence for coarse ones.
    max_category_levels : int, optional
        Columns with at most this many distinct values keep them in the ``"table"``
        screen; categorical columns with more keep the most frequent ones and pool the
        rest in one level.
    n_permutations : int, optional
        Permutations of the target for the p-values. Each costs one more screen. With 0
        the p-values come from the chi-square approximation and the number of pairs.
    random_state : int, Generator, RandomState or None, optional
        Seed for ``sample`` and the permutations. With ``None`` the permutations use a
        fixed seed, like the package's bias corrections.
    verbose : bool, optional
        Display a progress bar.
    binning, n_bins, bias_correction, discrete_features, category_alpha : optional
        Options of the full estimator, as in
        :func:`pymutualinfo.select_features_by_mutual_information`. Columns in
        *discrete_features* are categories in the screen too.

    Returns
    -------
    pandas.DataFrame
        One row per pair, strongest evidence first: ``feature_1`` and ``feature_2``
        (column names, or positions for an array), their positions ``index_1`` and
        ``index_2``, then in nats ``synergy``, ``gain``, ``joint_mi``, ``mi_1`` and
        ``mi_2``, and the family-wise p-values ``p_synergy`` and ``p_gain`` of the screen
        (``p_gain`` is NaN for ``screen="sign"``).
    """
    if rank_by not in {"synergy", "gain"}:
        raise ValueError("rank_by must be 'synergy' or 'gain'")
    if screen not in {"table", "sign"}:
        raise ValueError("screen must be 'table' or 'sign'")
    if screen == "sign" and rank_by == "gain":
        raise ValueError("screen='sign' only supports rank_by='synergy'")
    for name, value, low in (
        ("n_pairs", n_pairs, 1), ("n_levels", n_levels, 2), ("n_permutations", n_permutations, 0),
        ("max_category_levels", max_category_levels, 2),
    ):  # fmt: skip
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < low:
            raise ValueError(f"{name} must be an integer >= {low}")

    features, target = as_pandas(features), as_pandas(target)
    alpha = _check_alpha(category_alpha)
    bin_kwargs, correction = _resolve_estimator_options(binning, n_bins, bias_correction)
    names = list(features.columns) if isinstance(features, pd.DataFrame) else None
    matrix, flat_target, target_type = _prepare_inputs(
        features,
        target,
        target_type=target_type,
        sample=sample,
        random_state=random_state,
        encoding=encoding,
    )
    n_features = matrix.shape[1]
    categorical = _discrete_mask(features, discrete_features, encoding)
    continuous = target_type in _CONTINUOUS_TARGET_TYPES
    if continuous:
        coarse_target = _coarse_codes(flat_target, n_levels, keep=max_category_levels)
    else:
        coarse_target = _encode_target(flat_target, target_type).astype(np.int64)
    n_classes = int(coarse_target.max()) + 1
    if n_features < 2 or n_classes < 2:
        return pd.DataFrame({name: [] for name in _RESULT_COLUMNS})

    if screen == "sign" and continuous:
        from scipy.stats import rankdata

        coarse_target = rankdata(flat_target)
    if isinstance(random_state, (np.random.Generator, np.random.RandomState)):
        permute = random_state.permutation
    else:
        permute = np.random.default_rng(0 if random_state is None else random_state).permutation
    targets = np.stack([coarse_target] + [permute(coarse_target) for _ in range(n_permutations)])
    if screen == "table":
        codes, levels = _coarse_matrix(matrix, categorical, n_levels, max_category_levels)
        scan = _TableScreen(codes, levels, coarse_target, n_classes)
    else:
        scan = _SignScreen(matrix, n_classes, ordered=continuous)
    best, maxima = _run_screen(scan, targets, rank_by, n_pairs, bool(verbose))

    pairs = [(int(i), int(j)) for i, j in zip(best["i"], best["j"])]
    target_codes = _encode_target(flat_target, target_type, bin_kwargs)
    used = sorted({k for pair in pairs for k in pair})
    subset = features.iloc[:, used] if names is not None else features[:, used]
    explicit = discrete_features is not None and not isinstance(discrete_features, str)
    views = _column_views(
        matrix[:, used], subset, categorical[used] if explicit else discrete_features,
        encoding, bin_kwargs, target_codes, alpha,
    )  # fmt: skip
    views = dict(zip(used, views))
    single, joint = _score_pairs(matrix, target_codes, pairs, views, correction)
    first, second = np.array(pairs, dtype=np.int64).reshape(-1, 2).T
    mi_1 = np.array([single[i] for i in first])
    mi_2 = np.array([single[j] for j in second])
    joint = np.array(joint)
    n_searched = n_features * (n_features - 1) // 2
    p_values = {
        name: _familywise_p(best[name], maxima[name], n_searched) for name in scan.statistics
    }
    return pd.DataFrame(
        {
            "feature_1": first if names is None else [names[i] for i in first],
            "feature_2": second if names is None else [names[j] for j in second],
            "index_1": first,
            "index_2": second,
            "synergy": joint - mi_1 - mi_2,
            "gain": joint - np.maximum(mi_1, mi_2),
            "joint_mi": joint,
            "mi_1": mi_1,
            "mi_2": mi_2,
            "p_synergy": p_values["synergy"],
            "p_gain": p_values.get("gain", np.full(len(pairs), np.nan)),
        }
    )
