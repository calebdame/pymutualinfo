"""Conversion of polars objects to pandas ones, without pyarrow.

polars is optional and never imported here: a polars object can only exist if the
caller has already imported it.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd


def is_polars_frame(obj) -> bool:
    """Whether *obj* is an eager ``polars.DataFrame``."""
    pl = sys.modules.get("polars")
    return pl is not None and isinstance(obj, pl.DataFrame)


def _to_pandas_series(series) -> pd.Series:
    """Column values for the shared conversion in :mod:`pymutualinfo._inputs`.

    Integers and booleans with nulls become nullable pandas columns, so no value
    passes through a float. Dates, times and durations become their integer
    representation, which keeps order and distances. Strings and categoricals
    become ``object`` columns with ``None`` for nulls.
    """
    import polars as pl

    dtype = series.dtype
    if dtype.is_nested():
        raise TypeError(f"column {series.name!r} has unsupported polars dtype {dtype}")
    if dtype == pl.Null:
        return pd.Series(np.full(len(series), np.nan))
    if dtype.is_decimal():
        series = series.cast(pl.Float64)
    elif dtype.is_temporal():
        series = series.to_physical()
    dtype = series.dtype
    if dtype.is_float():
        return pd.Series(series.fill_null(float("nan")).to_numpy())
    small_integer = dtype.is_integer() and dtype not in _wide_integers(pl)
    if small_integer or dtype == pl.Boolean:
        missing = series.is_null().to_numpy()
        if not missing.any():
            return pd.Series(series.to_numpy())
        values = series.fill_null(0 if small_integer else False).to_numpy()
        array = pd.arrays.IntegerArray if small_integer else pd.arrays.BooleanArray
        return pd.Series(array(values.copy(), missing.copy()))
    return pd.Series(series.to_list(), dtype=object)


def _wide_integers(pl) -> list:
    """128-bit integer dtypes, which newer polars versions have and NumPy lacks."""
    return [getattr(pl, name) for name in ("Int128", "UInt128") if hasattr(pl, name)]


def as_pandas(obj):
    """Convert a polars DataFrame or Series; return anything else unchanged."""
    pl = sys.modules.get("polars")
    if pl is None:
        return obj
    if isinstance(obj, pl.LazyFrame):
        raise TypeError("a polars LazyFrame holds no data yet; pass frame.collect() instead")
    if isinstance(obj, pl.Series):
        return _to_pandas_series(obj)
    if isinstance(obj, pl.DataFrame):
        frame = pd.DataFrame({j: _to_pandas_series(obj[:, j]) for j in range(obj.shape[1])},
                             index=pd.RangeIndex(obj.shape[0]))
        frame.columns = obj.columns
        return frame
    return obj


def output_frame(frame) -> pd.DataFrame:
    """pandas version of a polars DataFrame for users: dates stay dates.

    scikit-learn's own conversion for ``set_output(transform="pandas")`` turns every
    column into ``object``.
    """
    import polars as pl

    columns = {}
    for j in range(frame.shape[1]):
        series = frame[:, j]
        dtype = series.dtype
        if dtype.is_temporal():
            # From the integers: old polars versions crash in Series.to_numpy for
            # dates with recent NumPy versions.
            if dtype == pl.Time:
                column = pd.Series(series.to_list(), dtype=object)
            else:
                kind = "timedelta64" if dtype == pl.Duration else "datetime64"
                unit = getattr(dtype, "time_unit", "D")
                values = series.to_physical().fill_null(0).to_numpy().astype("int64")
                values = values.astype(f"{kind}[{unit}]")
                values[series.is_null().to_numpy()] = np.array("NaT", dtype=values.dtype)
                column = pd.Series(values)
            zone = getattr(dtype, "time_zone", None)
            if zone is not None:
                column = column.dt.tz_localize("UTC").dt.tz_convert(zone)
        else:
            column = _to_pandas_series(series)
        columns[j] = column
    out = pd.DataFrame(columns, index=pd.RangeIndex(frame.shape[0]))
    out.columns = frame.columns
    return out
