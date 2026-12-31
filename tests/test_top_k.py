"""``k_features`` stops the rankers early and gives the start of the full ranking."""

import tracemalloc

import numpy as np
import pandas as pd
import pytest

from pymutualinfo import (
    CMIMSelector,
    JMISelector,
    MRMRSelector,
    select_features_by_cmim,
    select_features_by_jmi,
    select_features_by_mrmr,
)

RANKERS = {
    "mrmr": select_features_by_mrmr,
    "cmim": select_features_by_cmim,
    "jmi": select_features_by_jmi,
}
SELECTORS = {"mrmr": MRMRSelector, "cmim": CMIMSelector, "jmi": JMISelector}


def _data(n=300, p=14, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    X[:, 1] = X[:, 0] + 0.3 * rng.standard_normal(n)
    X[:, 2] = rng.integers(0, 6, n)
    X[rng.random(n) < 0.1, 3] = np.nan
    X[:, 5] = X[:, 2]  # a copy: ties
    y = X[:, 0] + X[:, 2] / 3 + X[:, 7] + rng.standard_normal(n)
    return X, y


@pytest.mark.parametrize("name", RANKERS)
@pytest.mark.parametrize(
    "correction, target_type", [("expected", "continuous"), ("jackknife", "binary")]
)
def test_ranking_with_k_is_the_start_of_the_full_ranking(name, correction, target_type):
    X, y = _data()
    target = (y > 0).astype(int) if target_type == "binary" else y
    options = dict(target_type=target_type, bias_correction=correction)
    full = RANKERS[name](X, target, **options)
    assert sorted(full.tolist()) == list(range(X.shape[1]))
    for k, n_jobs in ((0, 1), (1, 1), (5, 2), (X.shape[1] + 3, 1)):
        ranking = RANKERS[name](X, target, k_features=k, n_jobs=n_jobs, **options)
        assert ranking.dtype == np.intp
        assert ranking.tolist() == full[:k].tolist()


@pytest.mark.parametrize("name", ["mrmr", "cmim"])
def test_scores_with_k_hold_the_scored_pairs_only(name):
    X, y = _data()
    p = X.shape[1]
    ranking_full, relevance_full, redundancy_full = RANKERS[name](
        X, y, target_type="continuous", return_scores=True
    )
    assert np.isfinite(redundancy_full).all()
    ranking, relevance, redundancy = RANKERS[name](
        X, y, target_type="continuous", return_scores=True, k_features=4
    )
    np.testing.assert_array_equal(relevance, relevance_full)
    scored = np.isfinite(redundancy)
    # Pairs with one of the first three choices were needed; no others were scored.
    needed = np.zeros((p, p), dtype=bool)
    needed[ranking[:3], :] = needed[:, ranking[:3]] = True
    np.fill_diagonal(needed, True)
    np.testing.assert_array_equal(scored, needed)
    np.testing.assert_allclose(redundancy[scored], redundancy_full[scored], rtol=0, atol=1e-12)


def test_jmi_scores_with_k_stop_with_the_ranking():
    X, y = _data()
    ranking_full, scores_full = select_features_by_jmi(
        X, y, target_type="continuous", return_scores=True
    )
    ranking, scores = select_features_by_jmi(
        X, y, target_type="continuous", return_scores=True, k_features=3
    )
    np.testing.assert_allclose(scores[ranking], scores_full[ranking], rtol=0, atol=1e-12)
    rest = np.setdiff1d(np.arange(X.shape[1]), ranking)
    assert (scores[rest] <= scores_full[rest] + 1e-12).all()


def test_cmim_thresholds_work_with_k():
    X, y = _data()
    options = dict(target_type="continuous", min_relevance=0.01, min_redundancy=0.001)
    full = select_features_by_cmim(X, y, **options)
    assert 3 < len(full) < X.shape[1]
    assert select_features_by_cmim(X, y, k_features=3, **options).tolist() == full[:3].tolist()
    # Exactly the columns at or above the threshold stay.
    _, relevance, _ = select_features_by_cmim(X, y, target_type="continuous", return_scores=True)
    middle = np.sort(relevance)[7]
    kept = select_features_by_cmim(X, y, target_type="continuous", min_relevance=middle)
    assert sorted(kept) == np.flatnonzero(relevance >= middle).tolist()
    # More than the thresholds leave: everything that is left.
    assert select_features_by_cmim(X, y, k_features=13, **options).tolist() == full.tolist()


@pytest.mark.parametrize("name", RANKERS)
@pytest.mark.parametrize("k", [-1, True])
def test_invalid_k_raises(name, k):
    X, y = _data(60, 9)
    with pytest.raises(ValueError, match="k_features must be"):
        RANKERS[name](X, y, target_type="continuous", k_features=k)


@pytest.mark.parametrize("name", SELECTORS)
def test_selectors_rank_only_the_columns_they_return(name):
    X, y = _data()
    frame = pd.DataFrame(X, columns=[f"c{i}" for i in range(X.shape[1])])
    full = SELECTORS[name](target_type="continuous").fit(frame, y)
    assert len(full.ranking_) == X.shape[1]
    top = SELECTORS[name](target_type="continuous", k_features=4).fit(frame, y)
    assert top.ranking_.tolist() == full.ranking_[:4].tolist()
    assert top.k_features_ == 4
    assert list(top.transform(frame).columns) == [f"c{i}" for i in full.ranking_[:4]]
    assert top.get_support().sum() == 4
    assert top.get_feature_names_out().tolist() == [f"c{i}" for i in full.ranking_[:4]]


@pytest.mark.parametrize("name", RANKERS)
def test_a_short_ranking_counts_few_tables(name, monkeypatch):
    """5 of 150 columns need about 1/15 of the joint tables of a full ranking.

    The tables are counted, not the seconds: a time limit would depend on the machine.
    """
    import pymutualinfo._kernel as kernel
    import pymutualinfo.feature_selection as feature_selection
    import pymutualinfo.mutual_information as mutual_information

    rng = np.random.default_rng(1)
    X = rng.standard_normal((400, 150))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    counted = []
    original = kernel.joint_stats

    def counting(table, columns, *args, **kwargs):
        counted.append(len(columns))
        return original(table, columns, *args, **kwargs)

    monkeypatch.setattr(mutual_information, "joint_stats", counting)
    monkeypatch.setattr(feature_selection, "joint_stats", counting)

    def tables(**options):
        counted.clear()
        RANKERS[name](X, y, target_type="binary", bias_correction="miller_madow", **options)
        return sum(counted)

    full, short = tables(), tables(k_features=5)
    assert short <= 150 * 2 * 5
    assert short < full / 7


@pytest.mark.parametrize("name", RANKERS)
def test_memory_does_not_grow_with_the_square_of_the_columns(name):
    rng = np.random.default_rng(3)
    X = rng.standard_normal((40, 4000))  # a table of all pairs would take 128 MB
    y = (X[:, 0] > 0).astype(int)
    tracemalloc.start()
    try:
        SELECTORS[name](k_features=2, target_type="binary").fit(X, y)
        RANKERS[name](X, y, target_type="binary", k_features=2)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 60e6
