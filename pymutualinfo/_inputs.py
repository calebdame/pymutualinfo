"""Conversion of user columns and targets to ``float64`` arrays with NaN as missing.

Every public function goes through this module, so a column gives the same scores
whatever container or dtype it arrives in.
"""

from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pandas as pd

_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))


def warn_user(message: str, category: type[Warning] = UserWarning) -> None:
    """Warning attributed to the first caller outside this package."""
    level, frame = 1, sys._getframe()
    while frame is not None and os.path.dirname(
        os.path.abspath(frame.f_code.co_filename)
    ) == _PACKAGE_DIR:
        level, frame = level + 1, frame.f_back
    warnings.warn(message, category, stacklevel=level)


def warn_deprecated(option: str, instead: str) -> None:
    """``FutureWarning``: *option* will go away; *instead* says what to do."""
    warn_user(f"{option} is deprecated and will be removed in a later version. {instead}", FutureWarning)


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
        if observed.dtype == object:
            content = pd.api.types.infer_dtype(observed)
            if content == "date":
                observed = pd.to_datetime(observed)
            elif content == "integer":  # beyond 64 bits: keep the order only
                observed = pd.Series(np.unique(observed, return_inverse=True)[1].reshape(-1))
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


#: Python objects that are numbers or dates although pandas has no dtype for them.
_NUMBER_OBJECTS = frozenset({"date", "decimal", "integer"})


def needs_encoding(column: pd.Series) -> bool:
    """Whether *column* holds categories rather than numbers.

    Numbers, booleans (NumPy or nullable), dates and durations are usable as they
    are, also when stored as ``object``; strings, categoricals and mixed objects
    need an encoding.
    """
    types = pd.api.types
    dtype = column.dtype
    if dtype == object:
        # Judge the observed values: with missing entries pandas would infer
        # float64 for integers, or nothing at all.
        observed = column[column.notna()].infer_objects()
        dtype = observed.dtype
        if dtype == object and pd.api.types.infer_dtype(observed) in _NUMBER_OBJECTS:
            return False
    if isinstance(dtype, pd.CategoricalDtype):
        return True
    return not (
        types.is_numeric_dtype(dtype)
        or types.is_bool_dtype(dtype)
        or types.is_datetime64_any_dtype(dtype)
        or types.is_timedelta64_dtype(dtype)
    )


def _is_plain(dtype) -> bool:
    """NumPy boolean, integer or float dtype (no nullable, date or object column)."""
    return isinstance(dtype, np.dtype) and dtype.kind in "biuf"


def to_matrix(features: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Convert a 2-D table to a C-ordered ``float64`` matrix with NaN as missing.

    A float64 array is returned as is, so callers must not write to the result.
    """
    if isinstance(features, np.ndarray):
        if features.dtype.kind in "OmM":
            return to_matrix(pd.DataFrame(features))
        dtypes = [features.dtype] * features.shape[1]
        plain = True
    else:
        dtypes = list(features.dtypes)
        plain = all(_is_plain(dtype) for dtype in dtypes)

    def column(j: int):
        return features[:, j] if isinstance(features, np.ndarray) else features.iloc[:, j]

    if plain:
        matrix = np.asarray(features, dtype=np.float64, order="C")
        # Only 64-bit integers can lose precision; redo the columns that do.
        wide = [j for j, dtype in enumerate(dtypes) if dtype.kind in "iu" and dtype.itemsize == 8]
        if wide and matrix.shape[0]:
            large = np.abs(matrix[:, wide]).max(axis=0) >= 2.0**53
            for j in np.asarray(wide)[large]:
                matrix[:, j] = to_float(np.asarray(column(j)))
        return matrix

    matrix = np.empty(features.shape, dtype=np.float64)
    failed, error = [], None
    for j in range(features.shape[1]):
        try:
            matrix[:, j] = to_float(column(j))
        except (TypeError, ValueError) as exc:
            failed.append(features.columns[j])
            error = exc
    if failed:
        kind = TypeError if isinstance(error, TypeError) else ValueError
        raise kind(
            f"columns {failed} are not numeric ({error}); pass encoding='label' or "
            "encoding='frequency' to use them as categories"
        ) from error
    return matrix
