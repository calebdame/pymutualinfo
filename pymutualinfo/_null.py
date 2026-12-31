"""Exact behaviour of count tables when two variables are independent.

"Independent" means here: every assignment of the target values to the rows is equally
likely, with both margins of the table fixed. Under that model the count of a cell
follows a hypergeometric distribution, which gives

* the expected plug-in MI, the bias that ``bias_correction="expected"`` subtracts, and
* the mean and variance of Pearson's statistic, for a test that stays valid on very
  sparse tables.

Nothing here is random: no permutation is drawn.
"""

from __future__ import annotations

import numpy as np

from ._kernel import dense_limit

#: From this expected count on, a cell uses a Taylor expansion instead of the sum over
#: its distribution. The error per cell, in ``n * MI``, is below 2e-4 there, while the
#: estimate itself varies by about 0.7 or more; tests/test_null.py checks both.
_EXPANSION_FROM = 25.0
#: The sum stops this many standard deviations (plus as many counts) above the mean.
_REACH = 9.0


def _expansion(a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    """``E[N log N]`` for ``N ~ Hypergeometric(n, a, b)`` from its first four moments."""
    p, q = a / n, 1.0 - a / n
    mean = b * p
    var = mean * q * (n - b) / (n - 1)
    third = var * (1.0 - 2.0 * p) * (n - 2.0 * b) / (n - 2)
    free = b * a * (n - a) * (n - b)
    excess_top = (n - 1.0) * n**2 * (
        n * (n + 1.0) - 6.0 * a * (n - a) - 6.0 * b * (n - b)
    ) + 6.0 * free * (5.0 * n - 6.0)
    excess = np.divide(
        excess_top, free * (n - 2.0) * (n - 3.0), out=np.zeros_like(mean), where=free > 0
    )
    fourth = var**2 * (3.0 + excess)
    return (
        mean * np.log(mean)
        + var / (2.0 * mean)
        - third / (6.0 * mean**2)
        + fourth / (12.0 * mean**3)
    )


def _summed(a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    """``E[N log N]`` for ``N ~ Hypergeometric(n, a, b)`` by summing over ``N``."""
    from scipy.special import gammaln

    mean = a * b / n
    spread = np.sqrt(mean * (1.0 - a / n) * (n - b) / max(n - 1, 1))
    low = np.maximum(0.0, a + b - n)
    high = np.minimum(np.minimum(a, b), np.ceil(mean + _REACH * spread + _REACH))
    k = low.copy()
    log_p = (
        gammaln(a + 1) - gammaln(k + 1) - gammaln(a - k + 1)
        + gammaln(n - a + 1) - gammaln(b - k + 1) - gammaln(n - a - b + k + 1)
        - gammaln(n + 1.0) + gammaln(b + 1) + gammaln(n - b + 1)
    )  # fmt: skip
    p = np.exp(log_p)
    total = np.where(k > 0, p * k * np.log(np.maximum(k, 1.0)), 0.0)
    for _ in range(int((high - low).max(initial=0.0))):
        # P(k + 1) / P(k); 0 as soon as k reaches min(a, b).
        p = p * ((a - k) * (b - k)) / ((k + 1.0) * (n - a - b + k + 1.0))
        k += 1.0
        total += p * k * np.log(k)
    return total


def expected_xlogx(a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    """``E[N log N]`` for the count ``N`` of a cell with margins *a* and *b* (same shape)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    out = np.empty(a.shape)
    mean = a * b / n
    large = (mean >= _EXPANSION_FROM) & (n > 3)
    if large.any():
        out[large] = _expansion(a[large], b[large], n)
    small = np.flatnonzero(~large)
    # Cells of similar mean need sums of similar length.
    small = small[np.argsort(mean[small])]
    for part in np.array_split(small, max(1, small.size // 4096)):
        if part.size:
            out[part] = _summed(a[part], b[part], n)
    return out


class ExpectedCounts:
    """``E[sum c log c]`` of joint tables that share one margin.

    The expectation of a table is a sum over the levels of the other variable, and
    each term depends only on the count of that level. The terms are kept, so many
    columns against the same target cost little more than one.
    """

    def __init__(self, margin: np.ndarray, n: int) -> None:
        #: Number of codes of the shared margin, occupied or not.
        self.n_levels = len(margin)
        margin = margin[margin > 0]
        self.n = n
        self._counts, self._repeats = np.unique(margin, return_counts=True)
        self._terms = np.full(n + 1, np.nan)

    def total(self, counts: np.ndarray) -> float:
        """Expected ``sum c log c`` of a table whose other margin is *counts*."""
        counts = counts[counts > 0]
        terms = self._terms[counts]
        if np.isnan(terms).any():
            new = np.unique(counts[np.isnan(terms)])
            a = np.repeat(new, self._counts.size)
            b = np.tile(self._counts, new.size)
            cells = expected_xlogx(a, b, self.n).reshape(new.size, -1)
            self._terms[new] = cells @ self._repeats
            terms = self._terms[counts]
        return float(terms.sum())


def refinement_p_value(
    coarse: np.ndarray, fine: np.ndarray, target: np.ndarray
) -> float:
    """P-value for "within its coarse level, the fine level says nothing about the target".

    All arguments are codes ``0..k-1``; every fine level lies in one coarse level. The
    statistic is Pearson's chi-square of (fine level, target) summed over the coarse
    levels. Its mean and variance over all permutations within the coarse levels
    are exact (Haldane 1940; Dawid 1988), and a gamma distribution with these moments
    gives the p-value. Unlike the chi-square distribution this holds when most fine
    levels have only a few rows.
    """
    coarse, fine, target = (np.asarray(v).astype(np.int64) for v in (coarse, fine, target))
    n_target = int(target.max()) + 1
    parent = np.zeros(int(fine.max()) + 1, dtype=np.int64)
    parent[fine] = coarse
    joint = fine * n_target + target
    if parent.size * n_target <= dense_limit(fine.size):
        table = np.bincount(joint)
        cells = np.flatnonzero(table)
        counts = table[cells]
    else:
        cells, counts = np.unique(joint, return_counts=True)
    rows, cols = np.divmod(cells, n_target)
    return _refinement_p(rows, cols, counts, parent, n_target)


def table_refinement_p_value(table: np.ndarray, parent: np.ndarray) -> float:
    """:func:`refinement_p_value` from the count table (fine level, target).

    *parent* holds the coarse level of each row of the table.
    """
    rows, cols = np.nonzero(table)
    return _refinement_p(rows, cols, table[rows, cols], np.asarray(parent), table.shape[1])


def _refinement_p(
    rows: np.ndarray, cols: np.ndarray, counts: np.ndarray, parent: np.ndarray, n_target: int
) -> float:
    """The test, from the occupied cells of the table (fine level, target)."""
    from scipy.special import gammaincc

    n_coarse = int(parent.max()) + 1
    fine_counts = np.bincount(rows, weights=counts, minlength=parent.size)
    size = np.bincount(parent, weights=fine_counts, minlength=n_coarse)
    target_counts = np.bincount(
        parent[rows] * n_target + cols, weights=counts, minlength=n_coarse * n_target
    )
    strata = parent[rows]
    shares = counts.astype(np.float64) ** 2 / (
        fine_counts[rows] * target_counts[strata * n_target + cols]
    )
    statistic = size * (np.bincount(strata, weights=shares, minlength=n_coarse) - 1.0)

    def margin(values: np.ndarray, owner: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Occupied levels and sum of reciprocal counts per coarse level."""
        used = values > 0
        return (
            np.bincount(owner[used], minlength=n_coarse).astype(np.float64),
            np.bincount(owner[used], weights=1.0 / values[used], minlength=n_coarse),
        )

    r, r_inverse = margin(fine_counts, parent)
    c, c_inverse = margin(target_counts, np.repeat(np.arange(n_coarse), n_target))
    # With fewer than 4 rows the variance formula does not apply; such a stratum
    # carries next to no evidence.
    use = (size >= 4) & (r >= 2) & (c >= 2)
    if not use.any():
        return 1.0
    n, r, c = size[use], r[use], c[use]
    mean = n * (r - 1) * (c - 1) / (n - 1)
    v_r, v_c = (r - 1) * (n - r) / (n - 1), (c - 1) * (n - c) / (n - 1)
    w_r = (n * r_inverse[use] - r * r) / (n - 2)
    w_c = (n * c_inverse[use] - c * c) / (n - 2)
    variance = 2 * n / (n - 3) * (v_r - w_r) * (v_c - w_c) + n * n / (n - 1) * w_r * w_c
    total, spread = float(mean.sum()), float(np.maximum(variance, 0.0).sum())
    if spread <= 1e-12 * total:  # the statistic cannot vary: all fine levels single rows
        return 1.0
    observed = max(float(statistic[use].sum()), 0.0)
    return float(gammaincc(total * total / spread, observed * total / spread))
