"""Missing-value handling across the MI and feature-selection entry points."""

import numpy as np
import pandas as pd
import pytest

from pymutualinfo import (
    pairwise_mutual_information,
    select_features_by_cmim,
    select_features_by_jmi,
    select_features_by_mrmr,
    select_features_by_mutual_information,
)
from pymutualinfo.utils import discretize_with_missing


def _data_with_nans():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 4))
    y = (X[:, 0] + 0.5 * X[:, 2] > 0).astype(int)
    X_nan = X.copy()
    X_nan[::7, 1] = np.nan
    X_nan[::11, 2] = np.nan
    return X, X_nan, y


def test_discretize_with_missing_assigns_nan_its_own_label():
    values = np.array([0.5, np.nan, 1.5, 0.5, np.nan])
    out = discretize_with_missing(values)
    assert not np.isnan(out).any()
    assert out[1] == out[4]
    assert out[1] not in set(out[[0, 2, 3]])


def test_discretize_with_missing_without_nans_matches_discretize():
    from pymutualinfo.utils import discretize

    values = np.random.default_rng(1).normal(size=200)
    assert np.array_equal(discretize_with_missing(values), discretize(values))


def test_mi_scores_handle_missing_features():
    _, X_nan, y = _data_with_nans()
    scores = select_features_by_mutual_information(X_nan, y)
    assert np.isfinite(scores).all()


def test_pairwise_handles_missing_features():
    X, X_nan, _ = _data_with_nans()
    full = pairwise_mutual_information(X)
    with_nan = pairwise_mutual_information(X_nan)
    assert np.isfinite(with_nan).all()
    # Columns without NaNs are unaffected.
    assert np.isclose(full[0, 3], with_nan[0, 3])


@pytest.mark.parametrize(
    "selector", [select_features_by_mrmr, select_features_by_cmim, select_features_by_jmi]
)
def test_selectors_handle_missing_features(selector):
    _, X_nan, y = _data_with_nans()
    ranking = selector(X_nan, y, target_type="binary")
    assert sorted(ranking.tolist()) == [0, 1, 2, 3]
    assert ranking[0] == 0


def test_missing_value_path_matches_string_label_reference():
    # Reference: missing entries labelled with the string "NaN", in the original
    # row order.
    from pymutualinfo.mutual_information import _mi_discrete
    from pymutualinfo.utils import discretize

    rng = np.random.default_rng(3)
    x = rng.normal(size=500)
    x[rng.random(500) < 0.2] = np.nan
    y = (rng.normal(size=500) + np.nan_to_num(x) > 0).astype(int)
    mask = np.isnan(x)
    ref_feature = np.full(500, "NaN", dtype=object)
    ref_feature[~mask] = discretize(x[~mask]).astype(str)
    expected = _mi_discrete(ref_feature.astype(str), y) / 500
    score = select_features_by_mutual_information(
        x.reshape(-1, 1), y, binning="fd", bias_correction="shuffle"
    )[0]
    assert np.isclose(score, max(expected, 0.0))


@pytest.mark.parametrize("value", [1.0, 0.0, -3.5])
def test_constant_column_with_missing_values_keeps_the_missingness_signal(value):
    y = np.tile([0, 1], 100)
    x = np.where(y == 1, value, np.nan)[:, None]
    assert np.isclose(select_features_by_mutual_information(x, y)[0], np.log(2), atol=0.01)
    assert np.isclose(
        select_features_by_mutual_information(x, y)[0],
        select_features_by_mrmr(x, y, return_scores=True)[1][0],
    )


def test_constant_and_all_missing_columns_score_zero():
    y = np.tile([0, 1], 100)
    X = np.column_stack([np.full(200, 0.1), np.full(200, np.nan)])
    assert select_features_by_mutual_information(X, y).tolist() == [0.0, 0.0]


def test_column_with_a_tiny_scale_is_not_treated_as_constant():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(1_000)
    y = (x > 0).astype(int)
    tiny = select_features_by_mutual_information((x * 1e-170)[:, None], y)
    assert np.allclose(tiny, select_features_by_mutual_information(x[:, None], y))
    assert tiny[0] > 0.5


def test_frequency_encoding_of_one_category_and_missing_values():
    # Unequal shares: equal frequencies would give both groups the same code.
    y = (np.arange(200) % 10 < 3).astype(int)
    X = pd.DataFrame({"flag": np.where(y == 1, "yes", None)})
    for encoding in ("label", "frequency"):
        assert select_features_by_mutual_information(X, y, encoding=encoding)[0] > 0.55


@pytest.mark.parametrize("correction", ["shuffle", "expected", "miller_madow"])
def test_scores_match_the_rankers_relevance(correction):
    """Every function sees the same labels in the same row order."""
    rng = np.random.default_rng(7)
    y = rng.integers(0, 2, 300)
    X = np.column_stack([rng.normal(size=300), rng.integers(0, 200, 300)]) + 0.3 * y[:, None]
    X[rng.random(X.shape) < 0.1] = np.nan
    kwargs = dict(binning="quantile", n_bins=30, bias_correction=correction)
    scores = select_features_by_mutual_information(X, y, **kwargs)
    _, relevance, _ = select_features_by_mrmr(X, y, return_scores=True, **kwargs)
    np.testing.assert_allclose(scores, relevance, atol=1e-12)
