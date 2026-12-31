"""Binning rules for turning a numeric column into discrete labels.

Every rule maps a 1-D float array without NaNs to integer labels. The rules fall
into three families:

* Equal-width rules (``"fd"``, ``"scott"``, ``"sturges"``, ``"rice"``,
  ``"doane"``, ``"sqrt"``, ``"mad"``, ``"qn"``, ``"shimazaki"``, ``"knuth"``)
  pick a bin width from the data and cut ``[min, max]`` into equal intervals.
* Equal-frequency rules (``"quantile"``, ``"hybrid"``) cut the empirical
  distribution into bins holding about the same number of rows. They depend on
  the data only through its ranks, so the labels (and therefore every MI
  estimate) are unchanged by any strictly increasing transform of the column.
  ``"hybrid"`` additionally gives every heavy point mass (a value repeated at
  least ``n / n_bins`` times, such as the zero in zero-inflated data or the cap
  of censored data) a bin of its own, and never joins values from both sides
  of it.
* ``"uniform"`` cuts ``[min, max]`` into a fixed number of equal intervals.

The number of bins for the equal-frequency and uniform rules comes from
``n_bins``: an integer or one of the rules in :data:`BIN_COUNT_RULES`.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

EQUAL_WIDTH_METHODS = (
    "fd",
    "scott",
    "sturges",
    "rice",
    "doane",
    "sqrt",
    "mad",
    "qn",
    "shimazaki",
    "knuth",
)
EQUAL_FREQUENCY_METHODS = ("quantile", "hybrid")
#: Rules that use ``n_bins``; the others choose the bin count from the data.
N_BINS_METHODS = EQUAL_FREQUENCY_METHODS + ("uniform",)
#: ``"none"`` uses the values themselves as categories (no binning).
METHODS = EQUAL_WIDTH_METHODS + EQUAL_FREQUENCY_METHODS + ("uniform", "none")


def _cbrt(n: int) -> int:
    return math.ceil(n ** (1.0 / 3.0))


BIN_COUNT_RULES: dict[str, Callable[[int], int]] = {
    # n^(1/3) and multiples of it: the growth rate of the classical rules.
    "cbrt": _cbrt,
    "2cbrt": lambda n: math.ceil(2.0 * n ** (1.0 / 3.0)),
    # At least 2 bins: one bin would score every column 0 for n <= 8.
    "half_cbrt": lambda n: max(2, math.ceil(0.5 * n ** (1.0 / 3.0))),
    "sqrt": lambda n: math.ceil(math.sqrt(n)),
    "sturges": lambda n: math.ceil(math.log2(n)) + 1,
    # For absolute MI values rather than rankings: finer bins once there is enough data.
    "accurate": lambda n: math.ceil((1.0 if n < 1000 else 2.0) * n ** (1.0 / 3.0)),
}


def resolve_n_bins(
    n: int, n_bins: int | str | Callable[[int], int] | None, default: str = "cbrt"
) -> int:
    """Return the bin count for *n* rows from an integer, a rule name or a function of n."""
    if n_bins is None:
        n_bins = default
    if callable(n_bins):
        n_bins = n_bins(n)
    if isinstance(n_bins, str):
        try:
            k = BIN_COUNT_RULES[n_bins](n)
        except KeyError:
            raise ValueError(
                f"unknown n_bins rule {n_bins!r}; use an int or one of "
                f"{sorted(BIN_COUNT_RULES)}"
            ) from None
    elif isinstance(n_bins, (int, np.integer)) and not isinstance(n_bins, bool):
        k = int(n_bins)
    else:
        raise ValueError(
            "n_bins must be a positive int, a rule name, a function that returns one, or None"
        )
    if k < 1:
        raise ValueError("n_bins must be at least 1")
    return max(1, k)


# ---------------------------------------------------------------------------
# Equal-frequency (rank-based) binning
# ---------------------------------------------------------------------------


def equal_frequency_codes(
    values: np.ndarray, n_bins: int, *, separate_point_masses: bool = False, refine: int = 1
) -> np.ndarray:
    """Equal-frequency labels; tied values always share a label.

    Each distinct value is assigned the bin that contains the midpoint of its
    run in the sorted data, so a bin holds about ``n / n_bins`` rows and ties
    are never split. With *separate_point_masses*, values that occur at least
    ``n / n_bins`` times get a label of their own and the remaining rows are
    split into equal-frequency bins of the same target size. A bin never spans
    such a value: its rows below and above the value get separate labels, which
    adds at most one bin per point mass. With *refine* > 1 every bin is split
    further where *refine* times as many bins would have a boundary.
    """
    uniq, inv, counts = np.unique(values, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    if len(uniq) <= n_bins:
        return inv.astype(np.int64)
    return run_labels(
        counts, n_bins, separate_point_masses=separate_point_masses, refine=refine
    )[inv]


def run_labels(
    counts: np.ndarray, n_bins: int, *, separate_point_masses: bool = False, refine: int = 1
) -> np.ndarray:
    """Equal-frequency label of each distinct value, from the counts in value order.

    *counts* holds the number of rows of every distinct value, smallest value first;
    there are more distinct values than *n_bins*. The labels never decrease along the
    values. See :func:`equal_frequency_codes` for the rule.
    """
    if len(counts) <= n_bins:
        return np.arange(len(counts), dtype=np.int64)
    if refine > 1:
        # Boundaries of both rules, so each finer bin lies inside one first bin.
        options = dict(separate_point_masses=separate_point_masses)
        first = run_labels(counts, n_bins, **options)
        finer = run_labels(counts, n_bins * refine, **options)
        return np.cumsum(np.diff(first, prepend=0) + np.diff(finer, prepend=0) != 0)
    n = int(counts.sum())
    labels = np.empty(len(counts), dtype=np.int64)
    if separate_point_masses:
        heavy = counts >= max(2.0, n / n_bins)
    else:
        heavy = np.zeros(len(counts), dtype=bool)
    n_heavy = int(heavy.sum())
    labels[heavy] = np.arange(n_heavy)

    light = ~heavy
    light_counts = counts[light]
    n_light = int(light_counts.sum())
    if n_light:
        k_light = max(1, round(n_bins * n_light / n))
        if light.sum() <= k_light:
            light_labels = np.arange(int(light.sum()))
        else:
            mid = np.cumsum(light_counts) - 0.5 * light_counts
            light_labels = np.minimum((mid * k_light / n_light).astype(np.int64), k_light - 1)
        labels[light] = n_heavy + light_labels
    if n_heavy:
        # The light bins ignore where the point masses lie, so one of them can hold
        # values from both sides of a mass (losses and gains around zero). Start a
        # new bin wherever the bin changes along the sorted values.
        labels = np.cumsum(np.diff(labels, prepend=labels[0]) != 0)
    return labels


class SortedColumn:
    """A float column sorted once: its runs of equal values, smallest first; NaN last."""

    def __init__(self, column: np.ndarray) -> None:
        self.order = np.argsort(column)  # NaN sorts last
        ordered = column[self.order]
        self.n_all = ordered.size
        has_nan = bool(self.n_all) and np.isnan(ordered[-1])
        #: Number of non-missing rows.
        self.n = int(np.searchsorted(ordered, np.nan)) if has_nan else self.n_all
        ordered = ordered[: self.n]
        starts = np.flatnonzero(ordered[1:] != ordered[:-1]) + 1  # first row of runs 1, 2, ...
        starts = np.concatenate([[0], starts]) if self.n else starts
        self.values = ordered[starts]
        #: Rows of each distinct value.
        self.counts = np.diff(np.append(starts, self.n))

    @property
    def has_repeats(self) -> bool:
        """Whether some value occurs more than once."""
        return len(self.counts) < self.n

    def write(self, run_codes: np.ndarray | None) -> tuple[np.ndarray, int]:
        """Codes of the rows from ascending codes of the runs (``None``: one per run).

        Missing rows get the last code. Returns the codes, as small integers, and
        their number.
        """
        from ._kernel import code_dtype

        n_codes = len(self.counts) if run_codes is None else int(run_codes[-1]) + 1
        has_missing = self.n < self.n_all
        dtype = code_dtype(n_codes + has_missing)
        out = np.empty(self.n_all, dtype=dtype)
        if run_codes is None:
            run_codes = np.arange(n_codes)
        codes = run_codes.astype(dtype)
        if len(self.counts) < self.n:  # else every run is one row
            codes = np.repeat(codes, self.counts)
        out[self.order[: self.n]] = codes
        if has_missing:
            out[self.order[self.n :]] = n_codes
        return out, n_codes + has_missing


def _bin_starts(counts: np.ndarray, n_bins: int, separate_point_masses: bool) -> np.ndarray:
    """First run of every bin that :func:`run_labels` makes from more runs than bins."""
    n = len(counts)
    if counts.max() > 1:
        labels = run_labels(counts, n_bins, separate_point_masses=separate_point_masses)
        return np.flatnonzero(np.diff(labels, prepend=-1))
    # All values distinct: run i has label floor((i + 0.5) * n_bins / n), so only the
    # bin edges are needed. The two corrections absorb rounding in the division.
    label = np.arange(1, n_bins)
    start = np.ceil(label * (n / n_bins) - 0.5).astype(np.int64)
    start -= ((start - 0.5) * n_bins / n).astype(np.int64) >= label
    start += ((start + 0.5) * n_bins / n).astype(np.int64) < label
    return np.unique(np.append(start, 0))


def _number(labels: np.ndarray) -> np.ndarray:
    """Number labels that never decrease 0, 1, 2, ..."""
    return np.cumsum(np.diff(labels, prepend=labels[0]) != 0)


def rank_bin_codes(
    column: np.ndarray,
    n_bins: int | str | None,
    *,
    separate_point_masses: bool,
    max_categories: int | None,
    refine: int = 1,
) -> tuple[np.ndarray, int, int]:
    """Equal-frequency codes of a float column with one sort; NaN is the last code.

    Returns the codes ``0..k-1`` in value order, ``k``, and the number of distinct
    non-missing values. The codes are those of
    :func:`pymutualinfo.utils.discretize_with_missing` with ``"quantile"`` or
    ``"hybrid"`` after its labels are numbered in ascending order: integer-valued
    columns with at most *max_categories* distinct values keep one code per value,
    the others get the labels of :func:`run_labels`.
    """
    data = SortedColumn(column)
    if data.n == 0:
        return np.zeros(data.n_all, dtype=np.uint8), 1, 0
    n_unique = len(data.counts)
    k = resolve_n_bins(data.n, n_bins)
    as_categories = (
        max_categories is not None
        and n_unique <= max_categories
        and np.array_equal(data.values, np.round(data.values))
    )
    run_codes = None
    if not as_categories and n_unique > k:
        labels = run_labels(
            data.counts, k, separate_point_masses=separate_point_masses, refine=refine
        )
        run_codes = _number(labels)
    return (*data.write(run_codes), n_unique)


class NestedBins:
    """Rank bins of a column at several resolutions, from one sort.

    Attributes
    ----------
    refinements : list of int
        1 for the first bins, then every factor that leaves fewer bins than values.
    codes : ndarray
        Row codes of the *atoms*, the intervals between the boundaries of all
        resolutions; missing rows have the last code.
    bins : list of ndarray
        For each refinement, the bin of every atom, numbered in ascending order.
    """

    def __init__(
        self, column: np.ndarray, n_bins, factors: tuple[int, ...], separate_point_masses: bool
    ) -> None:
        #: The sorted column.
        self.column = data = SortedColumn(column)
        k = resolve_n_bins(max(data.n, 1), n_bins)
        n_unique = len(data.counts)
        self.refinements = [1] + [f for f in factors if k * f < n_unique]
        if n_unique == 0:
            starts = [np.zeros(0, dtype=np.int64)]
        elif n_unique <= k:
            starts = [np.arange(n_unique)]
        else:
            starts = [_bin_starts(data.counts, k * f, separate_point_masses) for f in self.refinements]
            starts = [starts[0]] + [np.union1d(starts[0], finer) for finer in starts[1:]]
        first = np.unique(np.concatenate(starts))
        if n_unique:
            runs = np.zeros(n_unique, dtype=np.int64)
            runs[first[1:]] = 1
            self.codes, self.n_atoms = data.write(np.cumsum(runs))
        else:
            self.codes, self.n_atoms = np.zeros(data.n_all, dtype=np.uint8), 1
        missing = self.n_atoms - len(first)  # 0 or 1
        self.bins = [
            np.append(np.searchsorted(s, first, side="right") - 1, np.full(missing, len(s)))
            for s in starts
        ]

    def row_codes(self, i: int) -> tuple[np.ndarray, int]:
        """Row codes of the bins at ``refinements[i]`` and their number."""
        from ._kernel import code_dtype

        levels = int(self.bins[i][-1]) + 1
        return self.bins[i].astype(code_dtype(levels))[self.codes], levels


# ---------------------------------------------------------------------------
# Equal-width binning
# ---------------------------------------------------------------------------


def safe_scale(values: np.ndarray) -> np.ndarray:
    """*values*, rescaled by a power of 2 if their magnitude is extreme.

    Widths and variances overflow near 1e308 and underflow near 1e-160. Equal-width
    labels do not depend on the scale, and a power of 2 changes no digits.
    """
    peak = float(np.max(np.abs(values), initial=0.0))
    if peak == 0.0 or 1e-100 < peak < 1e100:
        return values
    return np.ldexp(values, -math.frexp(peak)[1])


def _mad_scale(values: np.ndarray) -> float:
    med = np.median(values)
    return 1.4826 * float(np.median(np.abs(values - med)))


def _qn_scale(values: np.ndarray, max_points: int = 2000) -> float:
    """Rousseeuw-Croux Qn scale (Gaussian-consistent), on a fixed subsample.

    Qn is the first quartile of the pairwise distances. The exact algorithm is
    O(n log n) but intricate; a deterministic evenly spaced subsample of the
    sorted data keeps the naive O(m^2) version cheap and close enough for a
    bin width.
    """
    s = np.sort(values)
    if s.size > max_points:
        s = s[np.linspace(0, s.size - 1, max_points).astype(np.int64)]
    m = s.size
    if m < 2:
        return 0.0
    diffs = np.abs(s[:, None] - s[None, :])[np.triu_indices(m, 1)]
    h = m // 2 + 1
    kth = h * (h - 1) // 2
    return 2.2219 * float(np.partition(diffs, kth - 1)[kth - 1])


def _equal_width_count(values: np.ndarray, method: str) -> int:
    """Number of equal-width bins over ``[min, max]`` chosen by *method*."""
    n = values.size
    lo, hi = float(values.min()), float(values.max())
    span = hi - lo
    if span <= 0:
        return 1
    if method in {"fd", "scott", "sturges", "rice", "doane", "sqrt"}:
        if method == "fd":
            q75, q25 = np.percentile(values, [75, 25])
            width = 2.0 * (q75 - q25) * n ** (-1.0 / 3.0)
        elif method == "scott":
            width = (24.0 * math.sqrt(math.pi) / n) ** (1.0 / 3.0) * float(np.std(values))
        else:
            return len(np.histogram_bin_edges(values, bins=method)) - 1
    elif method == "mad":
        # FD with IQR replaced by its Gaussian-equivalent MAD (IQR = 1.349 sigma).
        width = 2.0 * 1.349 * _mad_scale(values) * n ** (-1.0 / 3.0)
    elif method == "qn":
        width = 2.0 * 1.349 * _qn_scale(values) * n ** (-1.0 / 3.0)
    elif method in {"shimazaki", "knuth"}:
        return _optimised_count(values, method)
    else:  # pragma: no cover - guarded by the caller
        raise ValueError(method)
    if not width > 0:
        return 1
    k = span / width
    return int(min(math.ceil(k), 2**62))


def _candidate_counts(n: int, n_unique: int) -> np.ndarray:
    k_max = max(2, min(n_unique, int(4 * math.sqrt(n)), 1024))
    return np.unique(np.round(np.geomspace(1, k_max, 40)).astype(np.int64))


def _optimised_count(values: np.ndarray, method: str) -> int:
    """Bin count minimising the Shimazaki-Shinomoto cost or maximising Knuth's posterior."""
    from scipy.special import gammaln

    n = values.size
    lo, hi = float(values.min()), float(values.max())
    span = hi - lo
    scaled = (values - lo) / span
    best_k, best = 1, -np.inf
    for k in _candidate_counts(n, len(np.unique(values))):
        idx = np.minimum((scaled * k).astype(np.int64), k - 1)
        c = np.bincount(idx, minlength=k).astype(np.float64)
        if method == "shimazaki":
            width = span / k
            score = -(2.0 * c.mean() - c.var()) / width**2
        else:
            score = (
                n * math.log(k)
                + gammaln(k / 2.0)
                - k * gammaln(0.5)
                - gammaln(n + k / 2.0)
                + gammaln(c + 0.5).sum()
            )
        if score > best:
            best, best_k = score, int(k)
    return best_k


def equal_width_codes(values: np.ndarray, n_bins: int) -> np.ndarray:
    """Labels of *n_bins* equal-width bins over ``[min, max]`` (np.histogram semantics)."""
    lo, hi = float(values.min()), float(values.max())
    if n_bins <= 1 or hi <= lo:
        return np.zeros(values.size, dtype=np.int64)
    edges = np.linspace(lo, hi, n_bins + 1)
    return np.digitize(values, bins=edges[1:-1]).astype(np.int64)


def bin_codes(
    values: np.ndarray,
    method: str,
    n_bins: int | str | None = None,
    max_bins: int | str | None = None,
    refine: int = 1,
) -> np.ndarray:
    """Integer labels for a finite float column (no legacy raw-value fallback).

    For the equal-width methods *max_bins* caps the bin count (an int or a
    :data:`BIN_COUNT_RULES` name); without a cap the count is still limited to
    the number of distinct values so the rule cannot exhaust memory.
    """
    n = values.size
    if method in EQUAL_FREQUENCY_METHODS:
        k = resolve_n_bins(n, n_bins)
        return equal_frequency_codes(
            values, k, separate_point_masses=(method == "hybrid"), refine=refine
        )
    n_unique = len(np.unique(values))
    values = safe_scale(values)
    if method == "uniform":
        k = resolve_n_bins(n, n_bins)
    elif method in EQUAL_WIDTH_METHODS:
        k = _equal_width_count(values, method)
    else:
        raise ValueError(f"unknown binning method {method!r}; use one of {METHODS}")
    if max_bins is not None:
        k = min(k, resolve_n_bins(n, max_bins))
    k = max(1, min(k, n_unique))
    return equal_width_codes(values, k)
