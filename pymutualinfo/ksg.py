"""Nearest-neighbour (KSG) mutual information with scikit-learn's numbers.

:func:`ksg_mutual_information` returns the same values as scikit-learn's
``mutual_info_regression`` and ``mutual_info_classif``, to rounding error, and is several
times faster: the neighbour search is a SciPy ``cKDTree`` and every count of points
within a radius is a binary search in a sorted column.

Equal numbers need more than the same formulas. The module repeats scikit-learn's
preprocessing step by step (scaling, the small random noise and the order of its draws),
its strict radius (``nextafter`` towards 0), its floating-point comparisons at the edge
of a radius and the less accurate distance formula that it uses for very small classes.

The estimators are those of Kraskov, Stoegbauer and Grassberger (2004) for two
continuous variables and of Ross (2014) for a continuous and a discrete one.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Iterable

import numpy as np
import pandas as pd

from ._polars import as_pandas
from .mutual_information import (
    _CONTINUOUS_TARGET_TYPES,
    _discrete_mask,
    _prepare_inputs,
    _resolve_n_jobs,
)

if TYPE_CHECKING:
    import polars as pl

#: scikit-learn releases whose results were compared with this module (first and last).
SKLEARN_CHECKED = ("1.2", "1.10")

#: Noise draws are made in blocks of about this many numbers, which bounds the extra memory.
_NOISE_BLOCK = 1 << 20


def _window_counts(sorted_values: np.ndarray, centres: np.ndarray, radius: np.ndarray) -> np.ndarray:
    """Number of *sorted_values* within *radius* of each centre, as a tree counts them.

    A tree tests ``|centre - value| <= radius`` in floating point. ``centre - radius``
    and ``centre + radius`` round differently, so a binary search for them can be off
    by the values right at the edge. The rounded difference is monotone in the value,
    so the matches still form one run; the loop moves each end of the run by whole
    groups of equal values until the test holds on the inside and fails on the outside.
    """
    s, q, r = sorted_values, centres, radius
    n = s.size
    lo = np.searchsorted(s, q - r, "left")
    hi = np.searchsorted(s, q + r, "right")
    for _ in range(64):
        grow_left = (lo > 0) & (q - s[lo - 1] <= r)
        shrink_left = ~grow_left & (lo < n) & (q - s[np.minimum(lo, n - 1)] > r)
        grow_right = (hi < n) & (s[np.minimum(hi, n - 1)] - q <= r)
        shrink_right = ~grow_right & (hi > 0) & (s[hi - 1] - q > r)
        if not (grow_left.any() or shrink_left.any() or grow_right.any() or shrink_right.any()):
            return hi - lo
        if grow_left.any():
            lo[grow_left] = np.searchsorted(s, s[lo[grow_left] - 1], "left")
        if shrink_left.any():
            lo[shrink_left] = np.searchsorted(s, s[lo[shrink_left]], "right")
        if grow_right.any():
            hi[grow_right] = np.searchsorted(s, s[hi[grow_right]], "right")
        if shrink_right.any():
            hi[shrink_right] = np.searchsorted(s, s[hi[shrink_right] - 1], "left")
    raise RuntimeError("the neighbour count did not settle")  # pragma: no cover


def _continuous_continuous(
    x: np.ndarray,
    y: np.ndarray,
    y_order: np.ndarray,
    y_sorted: np.ndarray,
    psi: np.ndarray,
    k: int,
) -> float:
    """KSG estimate for two continuous variables (before clipping at 0).

    *y_order* and *y_sorted* are the argsort of *y* and the sorted *y*; they are the
    same for every feature, so the caller computes them once.
    """
    from scipy.spatial import cKDTree

    n = x.size
    if k >= n:
        raise ValueError(
            f"n_neighbors must be smaller than the number of rows, got n_neighbors={k} "
            f"for {n} rows"
        )
    x_order = np.argsort(x)
    x_sorted = x[x_order]
    points = np.column_stack([x_sorted, y[x_order]])
    tree = cKDTree(points, leafsize=16, balanced_tree=False, compact_nodes=True)
    # Queries in the order of the tree's leaves stay in the processor cache.
    leaf_order = tree.indices
    radius = np.empty(n)
    radius[leaf_order] = tree.query(points[leaf_order], k=[k + 1], p=np.inf)[0][:, 0]
    radius = np.nextafter(radius, 0)
    radius_by_row = np.empty(n)
    radius_by_row[x_order] = radius
    n_x = _window_counts(x_sorted, x_sorted, radius)
    n_y = _window_counts(y_sorted, y_sorted, radius_by_row[y_order])
    return float(psi[n] + psi[k] - psi[n_x].mean() - psi[n_y].mean())


def _continuous_discrete(
    values_sorted: np.ndarray, labels: np.ndarray, n_labels: int, psi: np.ndarray, k: int
) -> float:
    """Ross estimate for a continuous and a discrete variable (before clipping at 0).

    *values_sorted* is the continuous variable in ascending order and *labels* holds
    the codes ``0..n_labels-1`` of the discrete one in the same row order.
    """
    n = labels.size
    # Group the rows by label; inside a group the values stay sorted (stable sort).
    order = np.argsort(labels, kind="stable")
    v = values_sorted[order]
    counts = np.bincount(labels, minlength=n_labels)
    first = np.cumsum(counts) - counts
    size = np.repeat(counts, counts)  # rows in the group of each row
    pos = np.arange(n) - np.repeat(first, counts)  # position inside the group
    k_row = np.minimum(k, size - 1)

    # Distance to the k-th neighbour with the same label. In one dimension the k
    # nearest points are a window of k + 1 sorted values that holds the point, so
    # the distance is the smallest window half-width over the k + 1 possible windows.
    radius = np.full(n, np.inf)
    for left in range(k + 1):
        fits = (left <= k_row) & (pos >= left) & (pos + k_row - left < size)
        i = np.flatnonzero(fits)
        radius[i] = np.minimum(
            radius[i], np.maximum(v[i] - v[i - left], v[i + k_row[i] - left] - v[i])
        )

    # For a label with at most 2 * k + 1 rows scikit-learn searches by brute force
    # and gets the distances from |a|^2 - 2ab + |b|^2, which rounds differently.
    for members in range(2, 2 * k + 2):
        k_group = min(k, members - 1)
        if k_group < members // 2:
            continue
        starts = first[counts == members]
        if starts.size:
            rows = starts[:, None] + np.arange(members)
            w = v[rows]
            squared = np.maximum(
                0.0,
                (w * w)[:, :, None] + -2.0 * (w[:, :, None] * w[:, None, :]) + (w * w)[:, None, :],
            )
            radius[rows] = np.sqrt(np.partition(squared, k_group, axis=2)[:, :, k_group])
    radius = np.nextafter(radius, 0)

    # Rows whose label occurs once have no neighbour; they are left out.
    keep = size > 1
    if keep.all():
        pool = values_sorted
    else:
        pool = values_sorted[counts[labels] > 1]
        v, radius, size, k_row = v[keep], radius[keep], size[keep], k_row[keep]
        if pool.size == 0:
            raise ValueError(
                "every value of the discrete variable occurs once, so no point has a "
                "neighbour with the same value"
            )
    m = _window_counts(pool, v, radius)
    return float(psi[pool.size] + psi[k_row].mean() - psi[size].mean() - psi[m].mean())


def _discrete_discrete(a: np.ndarray, n_a: int, b: np.ndarray, n_b: int) -> float:
    """Plug-in MI of two code vectors, with the operation order of ``mutual_info_score``."""
    n = a.size
    joint = a.astype(np.int64) * n_b + b
    if n_a * n_b <= max(4 * n, 1 << 16):
        table = np.bincount(joint, minlength=n_a * n_b)
        cells = np.flatnonzero(table)
        table = table[cells]
    else:
        cells, table = np.unique(joint, return_counts=True)
    count_a = np.bincount(a, minlength=n_a)[cells // n_b]
    count_b = np.bincount(b, minlength=n_b)[cells % n_b]
    share = table / n
    outer = count_a.astype(np.float64) * count_b
    return float(
        (share * (np.log(table) - np.log(n)) + share * (-np.log(outer) + 2 * np.log(n))).sum()
    )


def _codes(values: np.ndarray) -> tuple[np.ndarray, int]:
    """Codes ``0..k-1`` of the distinct *values* and their number ``k``."""
    levels, codes = np.unique(values, return_inverse=True)
    return codes.reshape(-1).astype(np.int64), len(levels)


def ksg_mutual_information(
    features: pd.DataFrame | pl.DataFrame | np.ndarray,
    target: pd.Series | pl.Series | np.ndarray,
    *,
    target_type: str | None = None,
    discrete_features: bool | Iterable[int] | Iterable[bool] | str | None = None,
    n_neighbors: int = 3,
    random_state: int | np.random.RandomState | np.random.Generator | None = None,
    n_jobs: int | None = None,
    sample: float = 1.0,
    encoding: str | None = None,
) -> np.ndarray:
    """Nearest-neighbour (KSG) MI of each feature with *target*, equal to scikit-learn's.

    With ``target_type="continuous"`` (or ``"regression"``) the scores equal
    ``sklearn.feature_selection.mutual_info_regression``; with ``"binary"`` or
    ``"classification"`` they equal ``mutual_info_classif``. "Equal" means a
    difference of about 1e-14 for the same data, ``discrete_features``,
    ``n_neighbors`` and integer ``random_state``. The function is about 3 times
    faster for a continuous target, 8 times for a class target and over 100 times
    for discrete features with many levels.

    Use it for absolute MI values, small samples and very strong dependence. The
    histogram functions (:func:`pymutualinfo.select_features_by_mutual_information`)
    are 10 to 30 times faster again, rank features better on most tabular data and
    accept missing values.

    Parameters
    ----------
    features : pandas.DataFrame, polars.DataFrame or numpy.ndarray
        Feature matrix. Numbers, booleans, dates and durations are used as numbers;
        strings and categoricals need *encoding*.
    target : pandas.Series, polars.Series or numpy.ndarray
        Target vector.
    target_type : {"binary", "classification", "continuous", "regression"}, optional
        Type of *target*; defaults to ``"binary"`` as in the other functions. Every
        distinct value of a ``"binary"`` or ``"classification"`` target is a class.
    discrete_features : "auto", bool, array of indices or boolean mask, optional
        Columns whose values are categories. ``None``/``"auto"`` selects the
        non-numeric columns encoded by *encoding*, so all numeric columns are
        continuous, as in scikit-learn for dense data.
    n_neighbors : int, default 3
        Number of neighbours. More neighbours give less variance and more bias.
    random_state : int, numpy.random.RandomState, numpy.random.Generator or None
        Seed of the small noise that is added to continuous variables to break ties
        (and of the row sampling when ``sample < 1``). ``None`` uses the global NumPy
        random state. A ``Generator`` works, but scikit-learn does not accept one, so
        there is nothing to be equal to.
    n_jobs : int, optional
        Number of threads. Use ``-1`` for ``cpu_count() // 2``.
    sample : float, optional
        Randomly sample this fraction of rows without replacement.
    encoding : str, optional
        Encoding strategy for non-numeric columns (``"label"`` or ``"frequency"``).

    Returns
    -------
    numpy.ndarray
        MI scores in nats, one per feature; negative estimates are reported as 0.

    Raises
    ------
    ValueError
        If *features* holds missing or infinite values (as in scikit-learn; the
        nearest-neighbour estimator has no category for them), if ``n_neighbors`` is
        not smaller than the number of rows, or if every class has a single member.

    Notes
    -----
    A ``float32`` or ``float16`` target is scaled in its own precision, as
    scikit-learn does. The results were compared with the scikit-learn releases in
    :data:`SKLEARN_CHECKED`; the documentation lists the two known exceptions.
    """
    from scipy.special import digamma
    from sklearn.preprocessing import scale
    from sklearn.utils import check_random_state

    features, target = as_pandas(features), as_pandas(target)
    if isinstance(n_neighbors, bool) or not isinstance(n_neighbors, (int, np.integer)):
        raise ValueError(f"n_neighbors must be a positive integer, got {n_neighbors!r}")
    if n_neighbors < 1:
        raise ValueError(f"n_neighbors must be a positive integer, got {n_neighbors!r}")
    k = int(n_neighbors)
    n_jobs = _resolve_n_jobs(n_jobs)
    rng = (
        random_state
        if isinstance(random_state, np.random.Generator)
        else check_random_state(random_state)
    )
    target_dtype = getattr(target, "dtype", None)
    narrow_target = target_dtype if target_dtype in (np.float32, np.float16) else None

    matrix, y, target_type = _prepare_inputs(
        features,
        target,
        target_type=target_type,
        sample=sample,
        random_state=rng,
        encoding=encoding,
        allow_missing=False,
    )
    n, n_features = matrix.shape
    discrete = _discrete_mask(features, discrete_features, encoding)
    continuous = ~discrete
    discrete_target = target_type not in _CONTINUOUS_TARGET_TYPES

    psi = np.empty(max(n, k) + 1)
    psi[0] = np.nan
    psi[1:] = digamma(np.arange(1, max(n, k) + 1))

    # scikit-learn scales the continuous columns as one table, selected with a mask,
    # and then draws the noise for that table in one call. Both are repeated here. The
    # memory layout of the selection decides how NumPy rounds the sums of a column, so
    # the selection must not be copied to another layout before it is scaled; the
    # order of the draws decides which number each cell gets.
    scaled = None
    if continuous.any():
        scaled = scale(matrix[:, continuous], with_mean=False, copy=False)
        amplitude = 1e-10 * np.maximum(1, np.mean(np.abs(scaled), axis=0))
        block = max(1, _NOISE_BLOCK // scaled.shape[1])
        for start in range(0, n, block):
            rows = min(block, n - start)
            scaled[start : start + block] += amplitude * rng.standard_normal(
                size=(rows, scaled.shape[1])
            )
        scaled = np.asfortranarray(scaled)  # contiguous columns
    if discrete_target:
        y_codes, n_classes = _codes(y)
    else:
        if narrow_target is not None:
            y = y.astype(narrow_target)  # scikit-learn scales such a target in its own precision
        y = scale(y, with_mean=False)
        y += 1e-10 * np.maximum(1, np.mean(np.abs(y))) * rng.standard_normal(size=n)
        y = y.astype(np.float64, copy=False)
        y_order = np.argsort(y)
        y_sorted = y[y_order]
    position = np.cumsum(continuous) - 1  # column of `scaled` for each feature

    def score(j: int) -> float:
        if continuous[j]:
            x = scaled[:, position[j]]
            if not discrete_target:
                return _continuous_continuous(x, y, y_order, y_sorted, psi, k)
            order = np.argsort(x)
            return _continuous_discrete(x[order], y_codes[order], n_classes, psi, k)
        codes, n_levels = _codes(matrix[:, j])
        if discrete_target:
            return _discrete_discrete(codes, n_levels, y_codes, n_classes)
        return _continuous_discrete(y_sorted, codes[y_order], n_levels, psi, k)

    if n_jobs > 1 and n_features > 1:
        # Sorting, the tree and the binary searches release the interpreter lock.
        with ThreadPoolExecutor(n_jobs) as executor:
            scores = list(executor.map(score, range(n_features)))
    else:
        scores = [score(j) for j in range(n_features)]
    return np.maximum(np.asarray(scores, dtype=np.float64), 0.0)
