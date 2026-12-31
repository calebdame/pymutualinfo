"""Choice between the category and rank-bin views of integer columns."""

import numpy as np
import pytest

from pymutualinfo import (
    pairwise_mutual_information,
    select_features_by_cmim,
    select_features_by_mrmr,
    select_features_by_mutual_information,
)
from pymutualinfo.binning import resolve_n_bins
from pymutualinfo._null import refinement_p_value
from pymutualinfo.mutual_information import (
    _categories_win,
    _column_views,
    _resolve_estimator_options,
)


def _ordinal_and_nominal(n=3_000, seed=13):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n)
    y = (z + rng.standard_normal(n) > 0).astype(int)
    # Ordinal: nearly unique integer amounts; binning their ranks keeps the signal.
    amounts = np.round(30_000 * np.exp(0.8 * z))
    # Nominal: 200 codes in arbitrary order; each code fixes P(y2 = 1).
    codes = rng.integers(0, 200, n).astype(float)
    y2 = (rng.random(n) < np.where(codes % 2 == 0, 0.8, 0.2)).astype(int)
    return amounts, y, codes, y2, rng


def test_integer_columns_use_the_better_of_category_and_rank_views():
    amounts, y, codes, y2, rng = _ordinal_and_nominal()
    assert select_features_by_mutual_information(amounts[:, None], y)[0] > 0.15
    assert select_features_by_mutual_information(codes[:, None], y2)[0] > 0.12
    # An explicit discrete_features turns the choice off: unlisted integer
    # columns are binned, which mixes the nominal codes.
    binned = select_features_by_mutual_information(codes[:, None], y2, discrete_features=False)
    assert binned[0] < 0.05
    listed = select_features_by_mutual_information(codes[:, None], y2, discrete_features=[0])
    assert listed[0] > 0.12


def test_nearly_unique_values_stay_binned_although_they_pass_the_test():
    """Values that say more within the bins are not enough: their own MI must be larger too."""
    rng = np.random.default_rng(0)
    n = 3_000
    x = rng.integers(0, n // 2, n)
    effect = 3 * rng.normal(size=n // 2)
    y = (20 * x / x.max() - 10 + effect[x] + rng.logistic(size=n) > 0).astype(int)
    binned = np.searchsorted(np.quantile(x, np.arange(1, 8) / 8), x, side="right")
    raw = np.unique(x, return_inverse=True)[1]
    assert refinement_p_value(binned, raw, y) < 1e-6
    assert not _categories_win(binned, raw, y, 0.001)
    # With more rows per value the values win.
    y = (effect[x // 8] + rng.logistic(size=n) > 0).astype(int)
    assert _categories_win(np.zeros(n, dtype=int), x // 8, y, 0.001)


def test_views_are_chosen_per_column():
    amounts, y, codes, y2, _ = _ordinal_and_nominal()
    X = np.column_stack([amounts, codes])
    kwargs, correction = _resolve_estimator_options(None, None, None)
    views = _column_views(X, X, None, None, kwargs, target_codes=y)
    assert views[0] == kwargs  # ordinal amounts: rank bins
    views = _column_views(X, X, None, None, kwargs, target_codes=y2)
    assert views[1] == {"method": "none"}  # nominal codes: categories


NOISE = {
    "lognormal": lambda rng, size: np.round(20 * rng.lognormal(size=size)),
    "zipf": lambda rng, size: rng.zipf(1.7, size).clip(0, 10**6),
    "bell": lambda rng, size: np.round(60 * rng.standard_normal(size)),
    "geometric": lambda rng, size: rng.geometric(0.02, size),
    "uniform": lambda rng, size: rng.integers(0, 650, size),
}


@pytest.mark.parametrize("shape", list(NOISE))
def test_integer_noise_of_any_shape_ranks_below_real_signals(shape):
    rng = np.random.default_rng(0)
    n = 2_600
    y = rng.integers(0, 2, n)
    signals = rng.normal(size=(n, 5)) + 0.3 * y[:, None]
    X = np.column_stack([signals, rng.normal(size=(n, 60)), NOISE[shape](rng, (n, 60))])
    scores = select_features_by_mutual_information(X, y)
    # The weakest signal of 5 can lose to the luckiest of 120 noise columns, not to many.
    assert set(range(5)) <= set(np.argsort(-scores)[:15])
    assert scores[65:].mean() < 0.001  # 0.02 for lognormal and Zipf noise before
    # The same columns against each other: no redundancy either.
    pairs = pairwise_mutual_information(X[:, 65:85])
    assert pairs[np.triu_indices(20, 1)].mean() < 0.002


def test_integer_noise_does_not_outrank_weak_signal():
    """The category view must win by more than chance, or noise scores rise."""
    n, wins, noise = 5_000, 0, []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        y = rng.integers(0, 2, n)
        X = np.column_stack([rng.normal(size=n) + 0.12 * y, rng.integers(0, n // 4, n)])
        weak, integer = select_features_by_mutual_information(X, y)
        wins += integer > weak
        noise.append(integer)
    # Taking the larger estimate gave 16 wins in 40 runs and a mean noise score of 0.0024.
    assert wins <= 3
    assert np.mean(noise) < 0.001


def test_pairwise_mi_of_integer_noise():
    scores = []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        X = np.column_stack([rng.integers(0, 100, 2_000), rng.integers(0, 3, 2_000)])
        scores.append(pairwise_mutual_information(X)[0, 1])
    # 0.0036 with the larger estimate.
    assert np.mean(scores) < 0.002


def test_rankers_and_pairwise_mi_apply_the_same_choice():
    _, _, codes, y2, rng = _ordinal_and_nominal()
    X = np.column_stack([codes, rng.standard_normal(codes.size)])
    assert select_features_by_mrmr(X, y2)[0] == 0
    assert select_features_by_cmim(X, y2)[0] == 0
    # Without a target the view pair is chosen per pair.
    pair = pairwise_mutual_information(np.column_stack([codes, codes % 2]))
    assert pair[0, 1] > 0.6
    # Both columns nominal with many levels: two sets of codes for the same thing.
    other = rng.permutation(200)[codes.astype(int)]
    both = np.column_stack([codes, other])
    expected = pairwise_mutual_information(both, discrete_features=True)
    np.testing.assert_allclose(pairwise_mutual_information(both), expected)
    assert expected[0, 1] > 2


def test_few_levels_follow_the_same_test():
    """No threshold on the number of levels: 10 codes are tested like 500."""
    rng = np.random.default_rng(18)
    codes = rng.integers(0, 10, 200).astype(float)
    y = (rng.random(200) < np.where(codes % 2 == 0, 0.8, 0.2)).astype(int)
    assert resolve_n_bins(200, "half_cbrt") < 10
    kwargs, _ = _resolve_estimator_options(None, None, None)
    views = _column_views(codes[:, None], codes[:, None], None, None, kwargs, y)
    assert views == [{"method": "none"}]
    noise = rng.integers(0, 2, 200)
    assert _column_views(codes[:, None], codes[:, None], None, None, kwargs, noise) == [kwargs]


def test_nearly_unique_amounts_stay_binned():
    """Their table is too sparse to show what they know, even if the test lets them through."""
    rng = np.random.default_rng(19)
    z = rng.standard_normal(2_000)
    amounts = np.round(300 * np.exp(z))[:, None]
    options = dict(target_type="continuous", refine_factors=())
    y = z + 0.3 * rng.standard_normal(2_000)
    binned = select_features_by_mutual_information(amounts, y, discrete_features=False, **options)
    for alpha in (0.001, 1.0):  # at 1.0 only the comparison of the two estimates is left
        score = select_features_by_mutual_information(amounts, y, refine_alpha=alpha, **options)
        assert score[0] == binned[0] > 0.8


def test_refine_alpha_sets_the_error_rate():
    n, chosen = 2_000, {0.0: 0, 0.01: 0, 0.2: 0}
    for seed in range(100):
        rng = np.random.default_rng(seed)
        ids = rng.integers(0, 300, n).astype(float)[:, None]
        y = rng.integers(0, 2, n)
        kwargs, _ = _resolve_estimator_options(None, None, None)
        for alpha in chosen:
            chosen[alpha] += _column_views(ids, ids, None, None, kwargs, y, alpha)[0] != kwargs
    assert chosen[0.0] == 0
    assert chosen[0.01] <= 5
    assert 8 <= chosen[0.2] <= 34


def test_the_legacy_rule_never_bins_integers():
    ids = np.random.default_rng(18).permutation(2_000).astype(float)[:, None]
    y = (ids[:, 0] > 1_000).astype(int)
    kwargs, _ = _resolve_estimator_options("fd", None, "shuffle")
    assert _column_views(ids, ids, None, None, kwargs, y)[0] == kwargs


def test_unique_ids_score_low_under_every_correction():
    rng = np.random.default_rng(17)
    n = 2_000
    y = (rng.standard_normal(n) > 0).astype(int)
    noise_ids = rng.permutation(n).astype(float)[:, None]
    for correction in ("expected", "miller_madow", "none", "grassberger"):
        # As categories, unique IDs would look like ~log 2 nats without a sparse-safe correction.
        score = select_features_by_mutual_information(noise_ids, y, bias_correction=correction)
        assert score[0] < 0.05


def test_scores_do_not_depend_on_the_scale_of_repeated_values():
    rng = np.random.default_rng(20)
    codes = rng.integers(0, 20, 2_000)
    y = (rng.random(2_000) < np.where(codes % 2 == 0, 0.8, 0.2)).astype(int)
    X = np.column_stack([codes, codes * 0.5, 3 - codes / 7])
    scores = select_features_by_mutual_information(X, y)
    assert scores[0] > 0.15
    np.testing.assert_allclose(scores, scores[0], atol=1e-12)
    pairs = pairwise_mutual_information(np.column_stack([X, y]))[:3, 3]
    np.testing.assert_allclose(pairs, pairs[0], atol=1e-12)
