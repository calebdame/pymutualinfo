"""Counting kernel: joint-table statistics of many code columns against one code vector.

Most bias corrections need only two numbers of a joint count table: the sum of
``c * log(c)`` over its cells and the number of occupied cells. :func:`joint_stats`
returns both for every column of a :class:`CodeTable` against one code vector. Several
columns share one ``np.bincount`` call, sized so that its input and output stay in the
processor cache.

The module only counts. The corrections that turn the counts into mutual information
are in :mod:`pymutualinfo.mutual_information`.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np

#: One ``np.bincount`` call gets at most about this many codes.
BLOCK_CODES = 1 << 16
#: One ``np.bincount`` call returns at most about this many cells.
BLOCK_CELLS = 1 << 18


def code_dtype(n_levels: int) -> type:
    """Smallest unsigned integer type that holds the codes ``0..n_levels-1``."""
    if n_levels <= 1 << 8:
        return np.uint8
    if n_levels <= 1 << 16:
        return np.uint16
    return np.uint32


def factorize(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``np.unique(values, return_inverse=True)``, in O(n) for small-range integers."""
    values = np.asarray(values)
    if values.size and values.dtype.kind in "iu":
        lo = int(values.min())
        span = int(values.max()) - lo + 1
        if span <= max(4 * values.size, 1 << 16):
            # Subtract in a type that cannot overflow: int64 holds every
            # difference of narrow integers, and unsigned values are >= lo.
            wide = np.uint64 if values.dtype.kind == "u" else np.int64
            shifted = (values.astype(wide) - wide(lo)).astype(np.int64)
            present = np.bincount(shifted, minlength=span) > 0
            uniq = np.flatnonzero(present).astype(wide) + wide(lo)
            mapping = np.cumsum(present) - 1
            return uniq.astype(values.dtype), mapping[shifted]
    uniq, inv = np.unique(values, return_inverse=True)
    return uniq, inv.reshape(-1)


def xlogx_sum(counts: np.ndarray) -> float:
    """Sum of ``c * log(c)`` over the positive *counts*."""
    c = counts[counts > 0].astype(np.float64)
    return float(c @ np.log(c))


def dense_limit(n: int) -> int:
    """Largest joint table that is counted with ``np.bincount`` instead of ``np.unique``."""
    return max(4 * n, 1 << 16)


def dense_codes(codes: np.ndarray, n_cells: int) -> tuple[np.ndarray, int]:
    """Replace codes in ``0..n_cells-1`` by dense codes ``0..k-1``; return them and ``k``."""
    if n_cells <= dense_limit(codes.size):
        occupied = np.bincount(codes, minlength=n_cells) > 0
        k = int(np.count_nonzero(occupied))
        lookup = (np.cumsum(occupied) - 1).astype(code_dtype(k))
        return lookup[codes], k
    levels, inverse = np.unique(codes, return_inverse=True)
    return inverse.reshape(-1).astype(code_dtype(len(levels))), len(levels)


class CodeTable:
    """Columns of codes ``0..levels[j]-1`` with their marginal statistics.

    Attributes
    ----------
    codes : ndarray of shape (n, p), column-major, small unsigned integers
    levels : ndarray of shape (p,)
        Number of distinct codes per column.
    xlogx : ndarray of shape (p,)
        Sum of ``c * log(c)`` over the level counts of each column.
    counts : list of ndarray
        Number of rows of each level, per column.
    """

    def __init__(self, columns: list[np.ndarray], levels: list[int]) -> None:
        n = columns[0].size if columns else 0
        self.levels = np.asarray(levels, dtype=np.int64)
        dtype = code_dtype(int(self.levels.max(initial=1)))
        self.codes = np.empty((n, len(columns)), dtype=dtype, order="F")
        self.xlogx = np.empty(len(columns))
        self.counts: list[np.ndarray] = []
        for j, column in enumerate(columns):
            self.codes[:, j] = column
            self.counts.append(np.bincount(column, minlength=int(self.levels[j])))
            self.xlogx[j] = xlogx_sum(self.counts[j])
        self.n = n
        self.p = len(columns)


def _stats_of_rows(tables: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sum of ``c * log(c)`` and number of occupied cells for each row of count tables.

    Only the occupied cells are added, in the order of their index. The result for
    a column therefore does not depend on which other columns share its block, so
    the number of threads never changes a score.
    """
    occupied = np.count_nonzero(tables, axis=1)
    c = tables.ravel()
    c = c[np.flatnonzero(c)].astype(np.float64)
    return np.add.reduceat(c * np.log(c), np.cumsum(occupied) - occupied), occupied


def _joint_stats(
    table: CodeTable, columns: np.ndarray, other: np.ndarray, n_other: int
) -> tuple[np.ndarray, np.ndarray]:
    n = other.size
    xlogx = np.empty(len(columns))
    occupied = np.empty(len(columns), dtype=np.int64)
    levels = table.levels[columns]
    is_dense = levels * n_other <= dense_limit(n)

    # A table too large to hold densely: count the distinct joint codes instead.
    for r in np.flatnonzero(~is_dense):
        joint = table.codes[:, columns[r]].astype(np.int64) * n_other + other
        counts = np.unique(joint, return_counts=True)[1].astype(np.float64)
        xlogx[r] = counts @ np.log(counts)
        occupied[r] = counts.size

    # Largest tables first, so the first column of a block bounds the table size.
    dense = np.flatnonzero(is_dense)
    dense = dense[np.argsort(-levels[dense], kind="stable")]
    other_wide = other.astype(np.int64)
    start = 0
    scaled_for, scaled = -1, None
    while start < dense.size:
        k = int(levels[dense[start]])
        cells = k * n_other
        width = max(1, min(BLOCK_CODES // max(n, 1), BLOCK_CELLS // cells))
        block = dense[start : start + width]
        start += width
        if k != scaled_for:
            scaled_for, scaled = k, other_wide * k  # joint code = other * k + column
        if len(block) == 1:
            counts = np.bincount(scaled + table.codes[:, columns[block[0]]], minlength=cells)
            xlogx[block], occupied[block] = _stats_of_rows(counts.reshape(1, cells))
            continue
        # Row r of the block counts in its own range of cells: one bincount for all.
        joint = scaled + (np.arange(len(block)) * cells)[:, None]
        joint += table.codes[:, columns[block]].T
        counts = np.bincount(joint.ravel(), minlength=len(block) * cells)
        xlogx[block], occupied[block] = _stats_of_rows(counts.reshape(len(block), cells))
    return xlogx, occupied


def joint_stats(
    table: CodeTable,
    columns: np.ndarray,
    other: np.ndarray,
    n_other: int,
    executor: ThreadPoolExecutor | None = None,
    n_jobs: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Statistics of the joint table of each of *columns* with the code vector *other*.

    Returns the sum of ``c * log(c)`` over the cells and the number of occupied
    cells, one value per column. *other* holds codes in ``0..n_other-1``. With an
    *executor* the columns are split over *n_jobs* threads.
    """
    columns = np.asarray(columns, dtype=np.intp)
    if executor is None or n_jobs < 2 or len(columns) < 2:
        return _joint_stats(table, columns, other, n_other)
    parts = list(
        executor.map(
            lambda part: _joint_stats(table, part, other, n_other),
            np.array_split(columns, min(n_jobs, len(columns))),
        )
    )
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


class Permutations:
    """The fixed sequence of row permutations that the permutation corrections use.

    ``rows(r)`` is the ``r``-th permutation drawn from ``np.random.default_rng(0)``;
    ``rng.permutation(codes)`` for the same draw equals ``codes[rows(r)]``.
    """

    def __init__(self, n: int) -> None:
        self.n = n
        self._rng = np.random.default_rng(0)
        self._rows: list[np.ndarray] = []

    def rows(self, r: int) -> np.ndarray:
        while len(self._rows) <= r:
            rows = self._rng.permutation(self.n)
            self._rows.append(rows.astype(np.int32) if self.n < 2**31 else rows)
        return self._rows[r]

    def apply(self, codes: np.ndarray, r: int) -> np.ndarray:
        """*codes* in the order of permutation *r*."""
        return codes[self.rows(r)]

    def invert(self, codes: np.ndarray, r: int) -> np.ndarray:
        """Codes ``c`` with ``c[rows(r)] == codes``: permuting the other variable instead."""
        out = np.empty_like(codes)
        out[self.rows(r)] = codes
        return out
