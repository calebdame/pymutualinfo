"""Columns of every dtype give the scores of the equivalent float column."""

import warnings

import numpy as np
import pandas as pd
import pytest

from pymutualinfo import (
    encode_features,
    pairwise_interaction_information,
    pairwise_mutual_information,
    select_features_by_cmim,
    select_features_by_jmi,
    select_features_by_mrmr,
    select_features_by_mutual_information,
)

FUNCTIONS = {
    "mi": select_features_by_mutual_information,
    "mrmr": lambda X, y, **kw: select_features_by_mrmr(X, y, return_scores=True, **kw)[1],
    "cmim": lambda X, y, **kw: select_features_by_cmim(X, y, return_scores=True, **kw)[2],
    "jmi": lambda X, y, **kw: select_features_by_jmi(X, y, return_scores=True, **kw)[1],
    "pairwise": lambda X, y, **kw: pairwise_mutual_information(X, **kw),
    "interactions": pairwise_interaction_information,
}


def _columns(n=600, seed=0):
    """``name -> (typed column, equivalent float column with NaN)``."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    seconds = np.sort(rng.integers(0, 10**7, n))[np.argsort(np.argsort(rng.random(n) + y))]
    missing = (y == 1) & (rng.random(n) < 0.3)
    as_float = np.where(missing, np.nan, seconds.astype(float))
    stamps = pd.Series(pd.Timestamp("2020-01-01") + pd.to_timedelta(seconds, unit="s"))
    flag = seconds > np.median(seconds)
    flag_float = np.where(missing, np.nan, flag.astype(float))
    integers = pd.Series(seconds).astype("Int64").mask(missing)
    return y, {
        "Int64": (integers, as_float),
        "Float64": (integers.astype("Float64"), as_float),
        "boolean": (pd.Series(flag).astype("boolean").mask(missing), flag_float),
        "datetime": (stamps.mask(missing), as_float),
        "datetime with timezone": (stamps.dt.tz_localize("UTC").mask(missing), as_float),
        "timedelta": ((stamps - stamps.min()).mask(missing), as_float),
        "object integers": (integers.astype(object).where(~missing, None), as_float),
    }


@pytest.mark.parametrize("encoding", [None, "label", "frequency"])
@pytest.mark.parametrize("name", list(_columns()[1]))
def test_typed_columns_score_like_floats_alone_and_mixed(name, encoding):
    y, columns = _columns()
    typed, as_float = columns[name]
    noise = np.random.default_rng(1).standard_normal(len(y))
    expected = select_features_by_mutual_information(np.column_stack([as_float, noise]), y)
    assert expected[0] > 0.05
    alone = select_features_by_mutual_information(typed.to_frame("a"), y, encoding=encoding)
    assert np.allclose(alone, expected[:1])
    mixed = pd.DataFrame({"a": typed, "b": noise})
    assert np.allclose(select_features_by_mutual_information(mixed, y, encoding=encoding), expected)


@pytest.mark.parametrize("function", list(FUNCTIONS))
def test_every_function_accepts_a_frame_of_mixed_dtypes(function):
    y, columns = _columns()
    typed = pd.DataFrame({name: column for name, (column, _) in columns.items()})
    floats = np.column_stack([as_float for _, as_float in columns.values()])
    fn = FUNCTIONS[function]
    assert np.allclose(fn(typed, y), fn(floats, y))


def test_informative_missing_dates_count_as_missing():
    y, columns = _columns()
    dates = columns["datetime"][0]
    observed_only = select_features_by_mutual_information(
        dates.fillna(dates.min()).to_frame(), y
    )
    assert select_features_by_mutual_information(dates.to_frame(), y)[0] > observed_only[0]


@pytest.mark.parametrize("dtype", ["int64", "uint64", "Int64", "UInt64"])
def test_large_integer_ids_do_not_merge(dtype):
    ids = np.tile(np.arange(20), 100)
    y = ids % 2
    expected = select_features_by_mutual_information(ids[:, None], y)
    big = pd.Series(ids.astype("uint64") + np.uint64(2**60)).astype(dtype)
    assert np.allclose(select_features_by_mutual_information(big.to_frame(), y), expected)
    if dtype in ("int64", "uint64"):
        assert np.allclose(select_features_by_mutual_information(big.to_numpy()[:, None], y), expected)
    # A range too wide for float64 as well.
    spread = big.where(pd.Series(ids) != 0, 1)
    mixed = pd.DataFrame({"id": spread, "x": np.linspace(0, 1, len(y))})
    assert np.isclose(select_features_by_mutual_information(mixed, y)[0], expected[0])


@pytest.mark.parametrize("encoding", [None, "label"])
def test_large_integers_stored_as_objects_with_missing_values(encoding):
    ids = np.tile(np.arange(20), 100)
    y = ids % 2
    big = np.array([2**60 + int(i) for i in ids], dtype=object)
    big[::50] = None
    small = np.where(np.arange(len(ids)) % 50 == 0, np.nan, ids.astype(float))
    expected = select_features_by_mutual_information(small[:, None], y)
    got = select_features_by_mutual_information(big[:, None], y, encoding=encoding)
    assert np.allclose(got, expected)


def test_exact_float_keeps_order_and_distances_of_large_integers():
    from pymutualinfo._inputs import exact_float

    values = np.array([2**60 + 5, 2**60, 2**60 + 7])
    assert exact_float(values).tolist() == [5.0, 0.0, 7.0]
    extremes = np.array([np.iinfo("int64").min, 0, 1, np.iinfo("int64").max])
    assert exact_float(extremes).tolist() == [0.0, 1.0, 2.0, 3.0]
    assert exact_float(np.array([-3, 4])).tolist() == [-3.0, 4.0]


def test_inputs_are_not_modified():
    ids = np.arange(20)[:, None] + 2**60
    before = ids.copy()
    select_features_by_mutual_information(ids, np.arange(20) % 2)
    assert np.array_equal(ids, before)


def test_string_columns_without_encoding_name_the_columns_and_the_fix():
    frame = pd.DataFrame({"size": list("abab"), "x": np.arange(4.0)})
    with pytest.raises(ValueError, match=r"\['size'\].*encoding='label'"):
        select_features_by_mutual_information(frame, np.array([0, 1, 0, 1]))


def test_encoding_with_repeated_column_names():
    frame = pd.DataFrame([["a", 1.0, "x"], ["b", 2.0, "y"], ["a", 3.0, "y"]], columns=["c", "c", "c"])
    encoded, encoders = encode_features(frame)
    assert encoded.tolist() == [[0, 1, 0], [1, 2, 1], [0, 3, 1]]
    assert list(encoders) == ["c"]
    y = np.array([0, 1, 0])
    assert select_features_by_mutual_information(frame, y, encoding="label").shape == (3,)


def test_encode_features_leaves_dates_out_of_the_encoders():
    frame = pd.DataFrame({"when": pd.to_datetime(["2020-01-02", None, "2020-01-01"]), "s": list("bab")})
    encoded, encoders = encode_features(frame)
    assert list(encoders) == ["s"]
    assert encoded[0, 0] > encoded[2, 0] and np.isnan(encoded[1, 0])
    assert encoded[:, 1].tolist() == [1, 0, 1]


def test_conversion_does_not_warn():
    y, columns = _columns()
    typed = pd.DataFrame({name: column for name, (column, _) in columns.items()})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        select_features_by_mutual_information(typed, y)
