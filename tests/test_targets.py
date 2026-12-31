"""Target handling: label types and target_type across all selectors."""

import warnings

import numpy as np
import pandas as pd
import pytest

from pymutualinfo import (
    select_features_by_cmim,
    select_features_by_jmi,
    select_features_by_mrmr,
    select_features_by_mutual_information,
)

RANKERS = [select_features_by_mrmr, select_features_by_cmim, select_features_by_jmi]


def _data():
    rng = np.random.default_rng(0)
    X = rng.integers(0, 4, size=(400, 4)).astype(float)
    y = ((X[:, 0] + X[:, 2] + rng.integers(0, 2, 400)) % 3).astype(int)
    return X, y


@pytest.mark.parametrize("ranker", RANKERS)
def test_string_labels_rank_like_integer_labels(ranker):
    X, y = _data()
    labels = np.array(["low", "mid", "high"], dtype=object)[y]
    expected = ranker(X, y, target_type="classification")
    assert ranker(X, labels, target_type="classification").tolist() == expected.tolist()
    cat = pd.Series(pd.Categorical(labels))
    assert ranker(X, cat, target_type="classification").tolist() == expected.tolist()


@pytest.mark.parametrize("ranker", [select_features_by_mrmr, select_features_by_cmim])
def test_non_integer_class_labels_are_not_binned(ranker):
    X, y = _data()
    float_labels = np.array([0.5, 1.25, 2.75])[y]
    _, rel_int, _ = ranker(X, y, target_type="classification", return_scores=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, rel_float, _ = ranker(
            X, float_labels, target_type="classification", return_scores=True
        )
    assert np.allclose(rel_int, rel_float)


@pytest.mark.parametrize("ranker", RANKERS)
def test_continuous_target_is_discretised(ranker):
    rng = np.random.default_rng(1)
    X = rng.normal(size=(500, 3))
    y = X[:, 1] * 2 + 0.1 * rng.normal(size=500)
    ranking = ranker(X, y, target_type="regression")
    assert ranking[0] == 1


def test_warns_when_discrete_target_type_gets_continuous_values():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(100, 2))
    with pytest.warns(UserWarning, match="target_type='continuous'"):
        select_features_by_mutual_information(X, rng.normal(size=100))


def test_no_warning_for_integer_valued_float_labels():
    X, y = _data()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        select_features_by_mrmr(X, y.astype(float), target_type="binary")


ALL = [select_features_by_mutual_information, *RANKERS]


def _relevance(fn, X, y, **kwargs):
    """Scores of every function in a comparable form."""
    if fn is select_features_by_mutual_information:
        return fn(X, y, **kwargs)
    return fn(X, y, return_scores=True, **kwargs)[1]


def _continuous_targets():
    rng = np.random.default_rng(3)
    base = np.sort(rng.integers(0, 10**6, 600))
    stamps = pd.Timestamp("2020-01-01") + pd.to_timedelta(base, unit="s")
    return base, {
        "object": base.astype(object),
        "int32": base.astype(np.int32),
        "uint64": base.astype(np.uint64),
        "nullable Int64": pd.Series(base, dtype="Int64"),
        "nullable Float64": pd.Series(base.astype(float), dtype="Float64"),
        "column vector": base[:, None],
        "datetime64": stamps.to_numpy(),
        "datetime Series": pd.Series(stamps),
        "timezone-aware Series": pd.Series(stamps.tz_localize("Europe/Paris", ambiguous="NaT", nonexistent="NaT")),
        "timedelta64": (stamps - stamps[0]).to_numpy(),
    }


#: The conversion is shared, so one function sees every type and the others one of them.
TARGET_CASES = [(ALL[0], name) for name in _continuous_targets()[1]]
TARGET_CASES += [(fn, "nullable Int64") for fn in RANKERS]


@pytest.mark.parametrize("fn, name", TARGET_CASES)
def test_continuous_target_scores_do_not_depend_on_its_dtype(fn, name):
    base, variants = _continuous_targets()
    rng = np.random.default_rng(4)
    X = np.column_stack([base + 1e5 * rng.standard_normal(600), rng.standard_normal(600)])
    expected = _relevance(fn, X, base.astype(float), target_type="continuous")
    assert expected[0] > 0.5
    got = _relevance(fn, X, variants[name], target_type="continuous")
    assert np.allclose(got, expected)


@pytest.mark.parametrize(
    "fn, dtype",
    [(ALL[0], dtype) for dtype in ("int8", "int64", "uint8", "uint64", "bool")]
    + [(fn, "int64") for fn in RANKERS],
)
def test_class_labels_of_any_integer_type_give_the_same_scores(fn, dtype):
    rng = np.random.default_rng(5)
    g = rng.integers(0, 2, 500)
    X = np.column_stack([g + 0.5 * rng.standard_normal(500), rng.standard_normal(500)])
    top = 1 if dtype == "bool" else min(np.iinfo(dtype).max, 2**62)
    low = 0 if dtype == "bool" or dtype.startswith("u") else -top
    labels = np.where(g == 1, top, low).astype(dtype)
    assert np.allclose(_relevance(fn, X, labels), _relevance(fn, X, g))


def test_factorize_matches_unique_at_the_integer_type_limits():
    from pymutualinfo.mutual_information import _factorize

    for dtype in ("int8", "int16", "int64", "uint8", "uint64"):
        info = np.iinfo(dtype)
        for values in ([info.min, info.max, 0, info.max], [info.max, info.max - 3]):
            values = np.array(values, dtype=dtype)
            uniq, codes = _factorize(values)
            ref_uniq, ref_codes = np.unique(values, return_inverse=True)
            assert uniq.dtype == values.dtype
            assert uniq.tolist() == ref_uniq.tolist() and codes.tolist() == ref_codes.tolist()


def test_infinite_continuous_targets_are_rejected():
    rng = np.random.default_rng(6)
    X = rng.standard_normal((100, 2))
    y = X[:, 0].copy()
    y[3] = -np.inf
    with pytest.raises(ValueError, match="infinite"):
        select_features_by_mutual_information(X, y, target_type="continuous")


def test_missing_datetime_targets_are_rejected():
    y = pd.Series(pd.date_range("2020", periods=50))
    y[3] = pd.NaT
    with pytest.raises(ValueError, match="missing"):
        select_features_by_mutual_information(np.zeros((50, 1)), y, target_type="continuous")
