"""Conversion of user columns and targets to ``float64`` arrays with NaN as missing.

Every public function goes through this module, so a column gives the same scores
whatever container or dtype it arrives in.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def exact_float(values: np.ndarray) -> np.ndarray:
    """``float64`` version of an integer array that keeps distinct values distinct.

    ``float64`` holds integers exactly up to ``2**53``; above that neighbouring
    values (snowflake IDs, hashes, nanosecond timestamps) would merge. Such arrays
    are shifted so their minimum is 0, which keeps order and distances. If the
    range itself is too wide, the values are replaced by their dense ranks,
    which keeps the order.
    """
    if values.size == 0 or values.dtype.itemsize < 8:
        return values.astype(np.float64)
    lo, hi = int(values.min()), int(values.max())
    if max(-lo, hi) <= 2**53:
        return values.astype(np.float64)
    # Modular uint64 arithmetic: exact even when hi - lo overflows int64.
    offset = values.astype(np.uint64) - np.uint64(lo % 2**64)
    shifted = offset.astype(np.float64)
    if hi - lo < 2**63 and np.array_equal(shifted.astype(np.uint64), offset):
        return shifted
    return np.unique(values, return_inverse=True)[1].reshape(-1).astype(np.float64)


def _fill_observed(missing: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """Array with NaN where *missing* and the *observed* values elsewhere."""
    out = np.full(missing.shape, np.nan)
    out[~missing] = observed
    return out


def to_float(values: pd.Series | np.ndarray) -> np.ndarray:
    """Convert a 1-D column or target to ``float64``; missing values become NaN.

    Booleans become 0/1, dates and durations become numbers that keep their order
    and distances, and integers never lose distinctness (:func:`exact_float`).
    """
    if isinstance(values, np.ndarray) and values.dtype.kind != "O":
        kind = values.dtype.kind
        if kind in "iu":
            return exact_float(values)
        if kind in "mM":
            missing = np.isnat(values)
            return _fill_observed(missing, exact_float(values[~missing].astype(np.int64)))
        return values.astype(np.float64)

    series = pd.Series(values)
    dtype = series.dtype
    if isinstance(dtype, np.dtype) and dtype.kind != "O":
        return to_float(series.to_numpy())
    missing = series.isna().to_numpy(dtype=bool)
    observed = series[~missing]
    if dtype == object:
        # Without the missing entries pandas can infer integers, dates, ...
        observed = observed.infer_objects()
        if observed.dtype != object:
            return _fill_observed(missing, to_float(observed))
    elif pd.api.types.is_datetime64_any_dtype(dtype):
        if getattr(observed.dt, "tz", None) is not None:
            observed = observed.dt.tz_convert("UTC").dt.tz_localize(None)
        return _fill_observed(missing, to_float(observed.to_numpy(dtype="datetime64[ns]")))
    elif pd.api.types.is_integer_dtype(dtype):
        exact = "uint64" if pd.api.types.is_unsigned_integer_dtype(dtype) else "int64"
        return _fill_observed(missing, exact_float(observed.to_numpy(dtype=exact)))
    return _fill_observed(missing, np.asarray(observed, dtype=np.float64))
