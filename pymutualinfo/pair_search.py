"""Exhaustive search for feature pairs that are informative together.

The screen reduces every column to a few levels and counts the joint table of all
pairs with matrix products of one-hot blocks, so its cost is that of a few matrix
multiplications. The best pairs are then scored with the package's full estimator.
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Callable, Iterable, Iterator

import numpy as np
import pandas as pd
from tqdm import tqdm

from ._null import ExpectedCounts
from ._polars import as_pandas
from .binning import equal_frequency_codes
from .mutual_information import (
    _CONTINUOUS_TARGET_TYPES,
    DEFAULT_REFINE_ALPHA,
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
#: Default grids of the screen.
DEFAULT_LEVELS = (2, 3, 5)
#: One-hot columns per block and rows per chunk; they bound the memory of the screen.
_BLOCK_LEVELS = 1024
_CHUNK_ROWS = 16384
#: Count tables held at a time while permutations are screened (4 MB each).
_MAX_TABLES = 64
#: Largest number of classes. The screen holds one count table per class, and its time grows
#: with the number of classes too.
_MAX_CLASSES = 100

#: The two statistics of the screen, and the labels of pairs that are mostly of that kind.
KINDS = {"synergy": "only together", "gain": "better together"}
_RESULT_COLUMNS = [
    "feature_1", "feature_2", "index_1", "index_2", "kind", "p_value",
    "joint_mi", "mi_1", "mi_2", "synergy", "gain",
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


#: Largest chi-square statistic with a tabulated tail; beyond it the tail falls by
#: 1/2 per unit.
_MAX_STATISTIC = 1200.0


@lru_cache(maxsize=1024)
def _tail_table(df: int) -> tuple[np.ndarray, np.ndarray]:
    from scipy.special import gammaincc

    x = np.concatenate([np.linspace(0.0, 60.0, 1201), np.linspace(60.5, _MAX_STATISTIC, 2280)])
    return x, -np.log(np.maximum(gammaincc(df / 2.0, x / 2.0), 1e-300))


def _evidence(statistic: np.ndarray, df: np.ndarray) -> np.ndarray:
    """``-log`` of the chi-square p-value, element by element; ``-inf`` without any df.

    Read from a table per number of degrees of freedom (error below 0.001), because
    millions of values are needed. Evidence makes grids and columns with different numbers
    of levels comparable.
    """
    statistic, df = np.broadcast_arrays(statistic, df)
    out = np.full(statistic.shape, -np.inf)
    for value in np.unique(df):
        if value > 0:
            where = df == value
            x = statistic[where]
            out[where] = np.interp(x, *_tail_table(int(value)))
            out[where] += np.maximum(x - _MAX_STATISTIC, 0.0) / 2.0
    return out


class _TableScreen:
    """Scores of all pairs from the joint tables of coarse levels.

    For levels ``a``, ``b`` and class ``y`` two likelihood-ratio statistics are used:

    * synergy, ``2n (I(a,b;y) - I(a;y) - I(b;y))`` with ``(ka-1)(kb-1)(c-1)`` degrees of
      freedom,
    * gain, ``2n (I(a,b;y) - max(I(a;y), I(b;y)))``: what the weaker column adds to the
      stronger one, with ``ka (kb-1)(c-1)`` degrees of freedom.

    Only occupied cells of the ``a x b`` table count. Both are turned into evidence, see
    :func:`_evidence`.
    """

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
            _evidence(2.0 * gain_a, (occupied - kb) * free),
            _evidence(2.0 * gain_b, (occupied - ka) * free),
        )
        synergy = _evidence(2.0 * (joint - mi_a - mi_b), (occupied - ka - kb + 1) * free)
        return {"synergy": synergy, "gain": gain}


def _familywise_p(evidence: np.ndarray, maxima: np.ndarray, n_tests: int) -> np.ndarray:
    """P-values that account for all tests of the search.

    The largest of ``m`` independent ``-log(p)`` values follows a Gumbel distribution
    with location ``log(m)`` and scale 1. Location and scale are fitted to the
    *maxima* of the permuted targets; the scale is never set below 1.
    """
    location, scale = np.log(max(n_tests, 1)), 1.0
    if len(maxima):
        if len(maxima) > 1:
            scale = max(1.0, float(np.std(maxima, ddof=1)) * np.sqrt(6.0) / np.pi)
        location = float(np.mean(maxima)) - np.euler_gamma * scale
    with np.errstate(over="ignore"):
        return -np.expm1(-np.exp(-(evidence - location) / scale))


def _best_pairs(screen, targets, n_pairs, progress) -> tuple[set[tuple[int, int]], np.ndarray]:
    """Candidates for the first target and the largest score of every other one.

    The candidates are the *n_pairs* best pairs of each statistic; the largest score is
    taken over all pairs and both statistics.
    """
    maxima = np.full(len(targets), -np.inf)
    best = {name: [] for name in KINDS}
    for t, start_i, start_j, same, scores in screen.scan(targets, progress):
        for name, z in scores.items():
            if same:
                z = np.where(np.triu(np.ones(z.shape, dtype=bool), 1), z, -np.inf)
            if t > 0:
                maxima[t] = max(maxima[t], z.max())
                continue
            flat = z.reshape(-1)
            top = np.arange(flat.size)
            if flat.size > n_pairs:
                top = np.argpartition(-flat, n_pairs - 1)[:n_pairs]
            i, j = np.unravel_index(top[np.isfinite(flat[top])], z.shape)
            found = zip(z[i, j].tolist(), (i + start_i).tolist(), (j + start_j).tolist())
            best[name] = sorted([*best[name], *found], key=lambda f: (-f[0], f[1:]))[:n_pairs]
    return {(i, j) for found in best.values() for _, i, j in found}, maxima[1:]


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
    null = ExpectedCounts(np.bincount(target_codes.astype(np.int64)), n_samples)
    codes, n_levels, single = {}, {}, {}
    for i in sorted({i for pair in pairs for i in pair}):
        disc = discretize_with_missing(features[:, i], **views[i])
        uniq, idx = np.unique(disc, return_inverse=True)
        codes[i] = idx.reshape(-1).astype(np.int64)
        n_levels[i] = len(uniq)
        single[i] = _mi_discrete(codes[i], target_codes, correction=correction, null=null) / n_samples
    joint = [
        _mi_discrete(
            codes[i] * n_levels[j] + codes[j], target_codes, correction=correction, null=null
        )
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
    n_levels: int | Iterable[int] = DEFAULT_LEVELS,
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
    refine_alpha: float = DEFAULT_REFINE_ALPHA,
) -> pd.DataFrame:
    """Search all pairs of columns for pairs that say more together than alone.

    Every pair is screened on coarse grids (quantile bins per column, missing values as
    a level of their own), without assuming a shape. Two questions are asked of each
    pair and each grid:

    * Does the pair say more than both columns added up (synergy, as in XOR)?
    * Does it say more than the better column alone (gain)?

    The best pairs are then scored with the full estimator. Permutations of the target
    repeat the whole search and give p-values for all pairs, grids and questions
    together.

    Parameters
    ----------
    features, target, target_type, sample, encoding : optional
        As in :func:`pymutualinfo.select_features_by_mutual_information`. A
        continuous target is binned like the features. A class target may have up to 100
        classes; more raise a ``ValueError``.
    n_pairs : int, optional
        Largest number of pairs to return of each ``kind``.
    n_levels : int or several, optional
        Quantile bins per column of the grids. More grids and finer ones see more
        shapes, take longer, and need stronger evidence for each pair.
    n_permutations : int, optional
        Permutations of the target for the p-values. Each costs one more screen. With 0
        the p-values come from the chi-square approximation and the number of tests.
    max_category_levels : int, optional
        Columns with at most this many distinct values keep them in the screen;
        categorical columns with more keep the most frequent ones and pool the rest.
    random_state : int, Generator, RandomState or None, optional
        Seed for ``sample`` and the permutations. With ``None`` the permutations use a
        fixed seed.
    verbose : bool, optional
        Display a progress bar.
    binning, n_bins, bias_correction, discrete_features, refine_alpha : optional
        Options of the full estimator, as in
        :func:`pymutualinfo.select_features_by_mutual_information`. Columns in
        *discrete_features* are categories in the screen too.

    Returns
    -------
    pandas.DataFrame
        One row per pair, strongest evidence first:

        * ``feature_1``, ``feature_2``: column names, or positions for an array;
          ``index_1``, ``index_2``: positions.
        * ``kind``: ``"only together"`` if more than half of the joint MI is synergy, that is
          information that neither column has alone, else ``"better together"``. Two
          independent main effects are of the second kind too.
        * ``p_value``: probability of evidence this strong for any pair if the target
          were unrelated to all columns.
        * ``joint_mi``, ``mi_1``, ``mi_2``: MI of the pair and of each column with the
          target, in nats; ``synergy`` is ``joint_mi - mi_1 - mi_2`` and ``gain`` is
          ``joint_mi - max(mi_1, mi_2)``.
    """
    grids = np.atleast_1d(np.asarray(n_levels))
    if grids.ndim != 1 or grids.size == 0 or grids.dtype.kind not in "iu" or grids.min() < 2:
        raise ValueError("n_levels must be an integer >= 2 or several of them")
    grids = sorted({int(k) for k in grids})
    for name, value, low in (
        ("n_pairs", n_pairs, 1), ("n_permutations", n_permutations, 0),
        ("max_category_levels", max_category_levels, 2),
    ):  # fmt: skip
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < low:
            raise ValueError(f"{name} must be an integer >= {low}")

    features, target = as_pandas(features), as_pandas(target)
    alpha = _check_alpha(refine_alpha)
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
    n, n_features = matrix.shape
    target_codes = _encode_target(flat_target, target_type, bin_kwargs)
    n_classes = int(target_codes.max()) + 1
    if target_type not in _CONTINUOUS_TARGET_TYPES and n_classes > _MAX_CLASSES:
        raise ValueError(
            f"the target has {n_classes} classes, and the pair search takes at most "
            f"{_MAX_CLASSES}. Pass target_type='continuous' for a numeric target, or merge "
            "the rare classes into one."
        )
    if n_features < 2 or n_classes == 1:
        return pd.DataFrame({name: [] for name in _RESULT_COLUMNS})
    categorical = _discrete_mask(features, discrete_features, encoding)

    def make_screen(columns, k: int) -> tuple[_TableScreen, np.ndarray]:
        """Screen of some columns with *k* bins, and the target's codes."""
        if target_type in _CONTINUOUS_TARGET_TYPES:
            coarse = _coarse_codes(flat_target, k, keep=max_category_levels)
        else:
            coarse = target_codes.astype(np.int64)
        codes, levels = _coarse_matrix(
            matrix[:, columns], categorical[columns], k, max_category_levels
        )
        return _TableScreen(codes, levels, coarse, int(coarse.max()) + 1), coarse

    if isinstance(random_state, (np.random.Generator, np.random.RandomState)):
        permute = random_state.permutation
    else:
        permute = np.random.default_rng(0 if random_state is None else random_state).permutation
    # The same permutations for every grid: the maxima below run over the grids too.
    orders = np.stack([np.arange(n)] + [permute(n) for _ in range(n_permutations)])
    candidates: set[tuple[int, int]] = set()
    maxima = np.full(n_permutations, -np.inf)
    with tqdm(total=len(grids), disable=not verbose, leave=True) as bar:
        for k in grids:
            screen, coarse = make_screen(slice(None), k)
            share = 1.0 / (len(screen.blocks) * (len(screen.blocks) + 1) // 2)
            found, largest = _best_pairs(
                screen, coarse[orders], n_pairs, lambda part: bar.update(part * share)
            )
            candidates |= found
            maxima = np.maximum(maxima, largest)

    # Both statistics of every candidate on every grid.
    pairs = sorted(candidates)
    if not pairs:
        return pd.DataFrame({name: [] for name in _RESULT_COLUMNS})
    used = sorted({k for pair in pairs for k in pair})
    first, second = np.searchsorted(used, np.array(pairs)).T
    evidence = {name: np.full(len(pairs), -np.inf) for name in KINDS}
    for k in grids:
        screen, coarse = make_screen(used, k)
        full = {name: np.empty((len(used), len(used))) for name in KINDS}
        for _, i, j, _, scores in screen.scan(coarse[None], lambda part: None):
            for name, z in scores.items():
                full[name][i : i + z.shape[0], j : j + z.shape[1]] = z
        for name in KINDS:
            evidence[name] = np.maximum(evidence[name], full[name][first, second])
    strongest = np.maximum(evidence["synergy"], evidence["gain"])
    n_tests = len(KINDS) * len(grids) * n_features * (n_features - 1) // 2
    p_value = _familywise_p(strongest, maxima, n_tests)

    used = sorted({k for pair in pairs for k in pair})
    subset = features.iloc[:, used] if names is not None else features[:, used]
    explicit = discrete_features is not None and not isinstance(discrete_features, str)
    views = _column_views(
        matrix[:, used], subset, categorical[used] if explicit else discrete_features,
        encoding, bin_kwargs, target_codes, alpha,
    )  # fmt: skip
    single, joint = _score_pairs(matrix, target_codes, pairs, dict(zip(used, views)), correction)
    first, second = np.array(pairs, dtype=np.int64).T
    joint = np.array(joint)
    mi_1, mi_2 = (np.array([single[i] for i in side]) for side in (first, second))
    synergy = joint - mi_1 - mi_2
    # More than half of what the pair says is in neither column.
    kind = np.where(synergy > 0.5 * joint, *KINDS.values())
    found = pd.DataFrame(
        {
            "feature_1": first if names is None else [names[i] for i in first],
            "feature_2": second if names is None else [names[j] for j in second],
            "index_1": first,
            "index_2": second,
            "kind": kind,
            "p_value": p_value,
            "joint_mi": joint,
            "mi_1": mi_1,
            "mi_2": mi_2,
            "synergy": synergy,
            "gain": joint - np.maximum(mi_1, mi_2),
        }
    )
    found = found.iloc[np.lexsort((second, first, -strongest))]
    return found.groupby("kind").head(n_pairs).reset_index(drop=True)
