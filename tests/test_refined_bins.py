"""Finer bins where a test finds something in them, one bin count otherwise."""

import numpy as np
import pytest

from pymutualinfo import (
    FastMISelector,
    pairwise_interaction_information,
    pairwise_mutual_information,
    select_features_by_cmim,
    select_features_by_jmi,
    select_features_by_mrmr,
    select_features_by_mutual_information,
)
from pymutualinfo.mutual_information import _column_views


def _waves(n, waves, rng):
    x = rng.random(n)
    return x, (rng.random(n) < 0.5 + 0.45 * np.sin(2 * np.pi * waves * x)).astype(int)


@pytest.mark.parametrize("waves", [1, 2, 4, 8])
def test_periodic_effects_are_found(waves):
    # True MI 0.233; one bin count gave 0.218, 0.163, 0.069 and 0.003.
    x, y = _waves(2_000, waves, np.random.default_rng(0))
    assert select_features_by_mutual_information(x[:, None], y)[0] > 0.17


def test_narrow_effect_at_the_end_of_the_range():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(5_000)
    y = x > np.quantile(x, 0.985)
    truth = -0.985 * np.log(0.985) - 0.015 * np.log(0.015)
    refined = select_features_by_mutual_information(x[:, None], y)[0]
    single = select_features_by_mutual_information(x[:, None], y, refine_factors=())[0]
    assert single < 0.6 * truth < 0.75 * truth < refined <= truth


def test_noise_keeps_the_first_bins():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((1_000, 400))
    y = rng.integers(0, 2, 1_000)
    options = {"method": "hybrid", "n_bins": "half_cbrt"}
    for alpha, most in ((0.001, 4), (0.05, 35)):
        views = _column_views(X, X, None, None, options, y, alpha, (2, 4, 8))
        assert sum("refine" in view for view in views) <= most


def test_refinement_can_be_turned_off():
    x, y = _waves(2_000, 4, np.random.default_rng(3))
    X = np.column_stack([x, np.random.default_rng(4).standard_normal(2_000)])
    single = select_features_by_mutual_information(X, y, refine_factors=())
    assert np.array_equal(single, select_features_by_mutual_information(X, y, refine_alpha=0))
    # An explicit bin count is used as it is, unless refinement is asked for.
    assert np.array_equal(single, select_features_by_mutual_information(X, y, n_bins="half_cbrt"))
    refined = select_features_by_mutual_information(X, y, n_bins="half_cbrt", refine_factors=(2, 4, 8))
    assert np.array_equal(refined, select_features_by_mutual_information(X, y))
    assert refined[0] > 2 * single[0] and refined[1] == single[1]


@pytest.mark.parametrize("bad", [[1], [2.5], [0], "two", [[2, 4]]])
def test_invalid_factors(bad):
    x, y = _waves(100, 1, np.random.default_rng(5))
    with pytest.raises(ValueError, match="refine_factors"):
        select_features_by_mutual_information(x[:, None], y, refine_factors=bad)


def test_factors_need_a_rank_rule():
    x, y = _waves(100, 1, np.random.default_rng(5))
    with pytest.raises(ValueError, match="refine_factors"):
        select_features_by_mutual_information(x[:, None], y, binning="fd", refine_factors=(2,))
    assert select_features_by_mutual_information(x[:, None], y, binning="fd").shape == (1,)


def test_rankers_use_finer_bins_for_the_relevance_only():
    rng = np.random.default_rng(6)
    x, y = _waves(3_000, 6, rng)
    X = np.column_stack([rng.standard_normal((3_000, 6)), x])
    scores = select_features_by_mutual_information(X, y)
    single = pairwise_mutual_information(X)
    for ranker in (select_features_by_mrmr, select_features_by_cmim):
        for n_jobs in (1, 3):
            ranking, relevance, redundancy = ranker(X, y, return_scores=True, n_jobs=n_jobs)
            assert ranking[0] == 6
            np.testing.assert_allclose(relevance, scores, atol=1e-12)
            np.testing.assert_allclose(redundancy, single, atol=1e-12)
    assert select_features_by_jmi(X, y)[0] == 6
    assert FastMISelector(k_features=1).fit(X, y).ranking_[0] == 6
    assert FastMISelector(k_features=1, refine_factors=()).fit(X, y).get_params()["refine_factors"] == ()


def test_pair_functions_keep_one_bin_count():
    rng = np.random.default_rng(7)
    x, y = _waves(3_000, 6, rng)
    X = np.column_stack([x, rng.standard_normal(3_000)])
    # With 8 times as many bins per axis the joint table would hide the pair.
    assert abs(pairwise_interaction_information(X, y)[0, 1]) < 0.01
