"""Input validation for the public entry points."""

import warnings

import numpy as np
import pytest

import pymutualinfo.mutual_information as mi_mod
from pymutualinfo import (
    FastMISelector,
    pairwise_interaction_information,
    pairwise_mutual_information,
    select_features_by_cmim,
    select_features_by_jmi,
    select_features_by_mrmr,
    select_features_by_mutual_information,
)

SELECTORS = [
    select_features_by_mutual_information,
    select_features_by_mrmr,
    select_features_by_cmim,
    select_features_by_jmi,
]


def _data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 3))
    y = (X[:, 0] > 0).astype(int)
    return X, y


@pytest.mark.parametrize("selector", SELECTORS)
def test_invalid_target_type_is_rejected(selector):
    X, y = _data()
    with pytest.raises(ValueError, match="target_type"):
        selector(X, y, target_type="nonsense")


@pytest.mark.parametrize("selector", SELECTORS)
def test_missing_target_values_are_rejected(selector):
    X, y = _data()
    y = y.astype(float)
    y[5] = np.nan
    with pytest.raises(ValueError, match="target contains missing values"):
        selector(X, y)


@pytest.mark.parametrize("selector", SELECTORS)
def test_one_dimensional_features_are_rejected(selector):
    X, y = _data()
    with pytest.raises(ValueError, match="2-dimensional"):
        selector(X[:, 0], y)


def test_sample_fraction_yielding_no_rows_is_rejected():
    X, y = _data()
    with pytest.raises(ValueError, match="no rows"):
        select_features_by_mutual_information(X, y, sample=0.001)


def test_empty_input_is_rejected():
    X, y = _data()
    with pytest.raises(ValueError, match="no rows"):
        pairwise_mutual_information(X[:0])


@pytest.mark.parametrize("bad", [-2, 0.5, 2.0, "2", True])
def test_invalid_n_jobs_is_rejected(bad):
    X, y = _data()
    with pytest.raises(ValueError, match="n_jobs"):
        select_features_by_mutual_information(X, y, n_jobs=bad)


def test_n_jobs_minus_one_on_single_cpu_machine(monkeypatch):
    monkeypatch.setattr(mi_mod, "cpu_count", lambda: 1)
    assert mi_mod._resolve_n_jobs(-1) == 1


def test_numpy_integer_n_jobs_is_accepted():
    assert mi_mod._resolve_n_jobs(np.int64(2)) == 2


@pytest.mark.parametrize("bad", [[1, 2, 3], (1, 2)])
def test_non_array_target_is_rejected(bad):
    X, _ = _data()
    with pytest.raises(TypeError):
        select_features_by_mutual_information(X[: len(bad)], bad)


def test_length_mismatch_is_rejected():
    X, y = _data()
    with pytest.raises(ValueError, match="same number of rows"):
        select_features_by_mutual_information(X, y[:-1])


@pytest.mark.parametrize("selector", SELECTORS)
@pytest.mark.parametrize(
    "options, match",
    [
        ({"n_jobs": 0}, "n_jobs"),
        ({"refine_alpha": 1.5}, "refine_alpha"),
        ({"refine_alpha": "low"}, "refine_alpha"),
        ({"backend": "threads"}, "backend"),
        ({"encoding": "onehot"}, "encoding"),
        ({"discrete_features": [0.9]}, "discrete_features"),
        ({"discrete_features": [3]}, "discrete_features"),
        ({"discrete_features": [-4]}, "discrete_features"),
        ({"discrete_features": [True, False]}, "one entry per column"),
    ],
)
def test_bad_options_are_rejected_even_when_unused(selector, options, match):
    X, y = _data()
    with pytest.raises(ValueError, match=match):
        selector(X, y, **options)


def test_n_bins_warns_when_the_rule_ignores_it():
    X, y = _data()
    with pytest.warns(UserWarning, match="n_bins has no effect"):
        select_features_by_mutual_information(X, y, binning="scott", n_bins=5)


def test_candidates_accept_masks_and_negative_indices():
    X, y = _data()
    everything = pairwise_interaction_information(X, y)
    expected = np.zeros((3, 3))
    expected[1, 2] = expected[2, 1] = everything[1, 2]
    for candidates in ([1, 2], [-1, 1], np.array([False, True, True])):
        got = pairwise_interaction_information(X, y, candidates=candidates)
        assert np.array_equal(got, expected)
    for bad in ([3], [-4], [0.5], [True, False]):
        with pytest.raises(ValueError, match="candidates"):
            pairwise_interaction_information(X, y, candidates=bad)


@pytest.mark.parametrize("bad", [-1, 2.7, True, "2"])
def test_bad_k_features_is_rejected(bad):
    X, y = _data()
    with pytest.raises(ValueError, match="k_features"):
        FastMISelector(k_features=bad).fit(X, y)


def test_continuous_integer_target_without_target_type_warns():
    X, _ = _data()
    price = np.round(1e5 + 3e4 * X[:, 0]).astype(int)
    with pytest.warns(UserWarning, match="100 distinct values in 100 rows.*continuous"):
        select_features_by_mutual_information(X, price)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        select_features_by_mutual_information(X, price, target_type="continuous")
        select_features_by_mutual_information(X, np.arange(100) % 30, target_type="classification")


def test_numeric_target_with_more_than_two_values_needs_a_target_type():
    X, _ = _data()
    counts = np.arange(100) % 40
    with pytest.warns(UserWarning, match="target_type was not given.*40 distinct"):
        select_features_by_mutual_information(X, counts)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        select_features_by_mutual_information(X, counts, target_type="classification")
        select_features_by_mutual_information(X, np.where(counts > 20, "a", "b"))
        select_features_by_mutual_information(X, counts > 20)
