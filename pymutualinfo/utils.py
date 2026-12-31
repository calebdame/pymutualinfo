"""Utility functions for discretization and other helpers."""

from __future__ import annotations

import numpy as np

from ._kernel import code_dtype, factorize
from .binning import EQUAL_FREQUENCY_METHODS, bin_codes, rank_bin_codes, safe_scale


def discretize(
    values: np.ndarray,
    method: str = "fd",
    n_bins: int | str | None = None,
    *,
    max_bins: int | str | None = None,
    max_categories: int | None = None,
    refine: int = 1,
) -> np.ndarray:
    """Discretize a numeric array.

    Parameters
    ----------
    values : numpy.ndarray
        Values to discretize (no NaNs; see :func:`discretize_with_missing`).
    method : str, default "fd"
        Binning rule, one of :data:`pymutualinfo.binning.METHODS`. ``"fd"`` is the
        Freedman-Diaconis rule with its legacy behaviour (see below).
        ``"quantile"`` and ``"hybrid"`` are equal-frequency (rank-based) rules;
        ``"hybrid"`` also gives each heavy point mass its own bin. ``"none"``
        returns *values* unchanged (each distinct value is a category).
    n_bins : int or str, optional
        Bin count for ``"quantile"``, ``"hybrid"`` and ``"uniform"``: an integer
        or a rule name from :data:`pymutualinfo.binning.BIN_COUNT_RULES` (default
        ``"cbrt"``, i.e. ``ceil(n ** (1/3))``).
    max_bins : int or str, optional
        Upper bound on the bin count of the equal-width rules.
    max_categories : int, optional
        Integer-valued input with at most this many distinct values is returned
        unchanged (one category per value); with more it is binned like
        continuous input. ``None`` keeps integer-valued input unchanged for the
        legacy ``"fd"`` rule and bins it for every other rule (the
        equal-frequency rules still keep columns with at most ``n_bins``
        distinct values unchanged).
    refine : int, optional
        For ``"quantile"`` and ``"hybrid"``: split every bin further where *refine*
        times as many bins would have a boundary.

    Returns
    -------
    numpy.ndarray
        Discrete representation of *values*. With the default ``"fd"`` rule,
        integer-valued input is returned unchanged, as is input for which the
        rule yields at least as many bins as unique values; otherwise integer bin
        labels in ``[0, n_bins)`` are returned. The other rules always return
        integer labels for float input that needs binning and never more labels
        than distinct values.
    """
    values = np.asarray(values)
    if method == "none" or values.size == 0 or not np.issubdtype(values.dtype, np.number):
        return values
    is_float = np.issubdtype(values.dtype, np.floating)
    # Exact check: ``np.allclose`` would treat large-magnitude (> ~1e5) or
    # tiny-scale continuous values as integers and skip binning entirely.
    integer_valued = not is_float or np.array_equal(values, np.round(values))
    # Every float of that size is a whole number; distinct ones say nothing about the kind.
    if integer_valued and is_float and np.abs(values).max() >= 2.0**53:
        integer_valued = len(np.unique(values)) < values.size
    if integer_valued:
        legacy = method == "fd" and max_bins is None
        if (max_categories is None and legacy) or (
            max_categories is not None and len(np.unique(values)) <= max_categories
        ):
            return values
        values = values.astype(np.float64)

    if method != "fd" or max_bins is not None:
        return bin_codes(values, method, n_bins=n_bins, max_bins=max_bins, refine=refine)

    scaled = safe_scale(values)
    n_unique = len(np.unique(values))
    # Decide on the Freedman-Diaconis bin count before materialising edges: a
    # tiny IQR relative to the range (zero-inflated or heavy-tailed data) can
    # otherwise request billions of bins and exhaust memory.
    q75, q25 = np.percentile(scaled, [75, 25])
    width = 2.0 * (q75 - q25) * values.size ** (-1.0 / 3.0)
    if width > 0 and scaled.max() - scaled.min() >= n_unique * width:
        return values

    edges = np.histogram_bin_edges(scaled, bins="fd")
    if len(edges) - 1 >= n_unique:
        return values

    # Interior edges give labels 0..n_bins-1 with np.histogram semantics (the
    # maximum falls in the last bin), deterministically and without jitter.
    return np.digitize(scaled, bins=edges[1:-1])


def discretize_with_missing(values: np.ndarray, **kwargs) -> np.ndarray:
    """Discretize *values*, mapping NaN entries to their own category.

    Arrays without NaNs are passed to :func:`discretize` unchanged. Otherwise the
    non-missing entries are discretized and factorised to ``0..k-1`` and NaNs
    are assigned the label ``k``. Keyword arguments are passed to
    :func:`discretize`.
    """
    values = np.asarray(values)
    if not np.issubdtype(values.dtype, np.floating):
        return discretize(values, **kwargs)
    mask = np.isnan(values)
    if not mask.any():
        return discretize(values, **kwargs)
    out = np.empty(values.shape, dtype=np.float64)
    _, codes = np.unique(discretize(values[~mask], **kwargs), return_inverse=True)
    out[~mask] = codes.reshape(-1)
    out[mask] = codes.max() + 1 if codes.size else 0
    return out


def discretize_codes(
    values: np.ndarray,
    method: str = "fd",
    n_bins: int | str | None = None,
    *,
    max_bins: int | str | None = None,
    max_categories: int | None = None,
    refine: int = 1,
) -> tuple[np.ndarray, int, int]:
    """Discretize a float column into dense codes; NaN is a category of its own.

    Returns the codes ``0..k-1`` as small integers, ``k``, and whether the column
    has no, one or more distinct non-missing values (0, 1 or 2). The codes split the
    rows exactly as :func:`discretize_with_missing` does and are numbered in ascending
    order of its labels. For the equal-frequency rules the column is sorted once; the
    other rules go through :func:`discretize_with_missing`.
    """
    values = np.asarray(values)
    if method in EQUAL_FREQUENCY_METHODS and values.dtype == np.float64 and values.ndim == 1:
        codes, levels, n_unique = rank_bin_codes(
            values,
            n_bins,
            separate_point_masses=(method == "hybrid"),
            max_categories=max_categories,
            refine=refine,
        )
        return codes, levels, min(n_unique, 2)
    observed = values[~np.isnan(values)] if np.issubdtype(values.dtype, np.floating) else values
    labels = discretize_with_missing(
        values, method=method, n_bins=n_bins, max_bins=max_bins, max_categories=max_categories,
        refine=refine,
    )
    levels, codes = factorize(labels)
    spread = 0 if observed.size == 0 else 1 if observed.min() == observed.max() else 2
    return codes.astype(code_dtype(len(levels))), len(levels), spread
