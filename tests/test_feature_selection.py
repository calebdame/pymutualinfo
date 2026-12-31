import numpy as np
import pandas as pd
import pytest

from pymutualinfo import select_features_by_mrmr
from pymutualinfo.feature_selection import select_features_by_cmim, select_features_by_jmi


def _make_dataset():
    np.random.seed(0)
    n = 200
    x1 = np.random.randint(0, 5, size=n)
    x2 = x1.copy()
    x3 = np.random.randint(0, 5, size=n)
    target = ((x1 > 2) | (x3 > 2)).astype(int)
    df = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3})
    return df, target


def test_cmim_ranking():
    df, target = _make_dataset()
    ranking, relevance, redundancy = select_features_by_cmim(
        df, target, target_type="binary", n_jobs=1, return_scores=True
    )
    assert set(ranking[:2]) == {0, 2}
    assert ranking[2] == 1

    n_features = df.shape[1]
    assert ranking.shape == (n_features,)

    assert isinstance(relevance, np.ndarray)
    assert relevance.shape == (n_features,)
    assert np.issubdtype(relevance.dtype, np.floating)

    assert isinstance(redundancy, np.ndarray)
    assert redundancy.shape == (n_features, n_features)
    assert np.issubdtype(redundancy.dtype, np.floating)
    assert np.allclose(redundancy, redundancy.T)
    assert np.allclose(np.diag(redundancy), 0.0)
    # x1 and x2 are duplicates so their mutual information should exceed others
    assert redundancy[0, 1] > redundancy[0, 2]


def test_jmi_ranking():
    df, target = _make_dataset()
    ranking, scores = select_features_by_jmi(
        df, target, target_type="binary", n_jobs=1, return_scores=True
    )
    assert set(ranking[:2]) == {0, 2}
    assert ranking[2] == 1

    n_features = df.shape[1]
    assert ranking.shape == (n_features,)

    assert isinstance(scores, np.ndarray)
    assert scores.shape == (n_features,)
    assert np.issubdtype(scores.dtype, np.floating)


def test_cmim_rejects_removed_early_stopping_argument():
    df, target = _make_dataset()
    with pytest.raises(TypeError):
        select_features_by_cmim(df, target, early_stopping=True)


def test_cmim_thresholds():
    df, target = _make_dataset()
    df["x4"] = np.random.randint(0, 5, size=len(df))
    ranking = select_features_by_cmim(
        df, target, target_type="binary", n_jobs=1, min_relevance=0.05
    )
    assert ranking.shape[0] == 3
    assert set(ranking) == {0, 1, 2}
    ranking2 = select_features_by_cmim(
        df, target, target_type="binary", n_jobs=1, min_redundancy=0.1
    )
    assert ranking2.shape[0] == 2
    assert set(ranking2) == {0, 1}


def _cmim_reference(X, y):
    """Direct (non-incremental) CMIM ranking used as an oracle."""
    from pymutualinfo.mutual_information import _mi_discrete, _route_pairwise_mi
    from pymutualinfo.utils import discretize

    X = np.asarray(X, dtype=np.float64)
    # Rankings use the unclipped estimates.
    full = _route_pairwise_mi(np.column_stack([X, y]).astype(float), 1, False)
    p = X.shape[1]
    relevance, redundancy = full[:p, p], full[:p, :p]
    disc = np.column_stack([discretize(X[:, i]) for i in range(p)])
    disc_y = discretize(np.asarray(y, dtype=np.float64))
    n = len(y)

    def with_target(s):
        return np.unique(np.column_stack([disc_y, disc[:, s]]), axis=0, return_inverse=True)[1].ravel()

    selected, remaining = [], list(range(p))
    while remaining:
        scores = []
        for idx in remaining:
            if not selected:
                scores.append((relevance[idx], relevance[idx]))
                continue
            conditional = min(
                _mi_discrete(disc[:, idx], with_target(s)) / n - redundancy[idx, s]
                for s in selected
            )
            # An estimate below 0 counts as 0; the relevance decides between equal scores.
            scores.append((round(max(conditional, 0.0), 12), relevance[idx]))
        best = remaining[scores.index(max(scores))]
        selected.append(best)
        remaining.remove(best)
    return selected


@pytest.mark.parametrize("seed", range(2))
def test_cmim_matches_direct_reference(seed):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 4, size=(300, 7)).astype(float)
    X[:, 3] = X[:, 0]
    y = ((X[:, 0] + X[:, 5] + rng.integers(0, 2, 300)) > 3).astype(int)
    # The oracle uses the internal defaults (FD binning, one shuffle).
    ranking = select_features_by_cmim(X, y, binning="fd", bias_correction="shuffle")
    assert ranking.tolist() == _cmim_reference(X, y)


RANKERS = [select_features_by_mrmr, select_features_by_cmim, select_features_by_jmi]


@pytest.mark.parametrize("ranker", RANKERS)
def test_columns_without_information_come_after_correlated_real_ones(ranker):
    rng = np.random.default_rng(0)
    n = 2000
    shared = rng.normal(size=n)
    real = 0.8 * shared[:, None] + 0.6 * rng.normal(size=(n, 6))
    y = (real.sum(axis=1) + 2 * rng.logistic(size=n) > 0).astype(int)
    junk = [np.ones(n), np.full(n, np.nan), rng.permutation(n)]
    X = np.column_stack([*junk, rng.normal(size=(n, 6)), real])
    ranking = ranker(X, y, target_type="binary")
    assert sorted(ranking[:6]) == list(range(9, 15))
    assert ranker(X, y, target_type="binary", k_features=4).tolist() == ranking[:4].tolist()
    # Without the test at level refine_alpha, constant and empty columns still come last.
    ranking = ranker(X, y, target_type="binary", refine_alpha=0)
    assert max(ranking.tolist().index(j) for j in range(9, 15)) < min(
        ranking.tolist().index(j) for j in range(2)
    )


@pytest.mark.parametrize("ranker", RANKERS)
def test_a_group_column_does_not_lift_constant_columns(ranker):
    """With 2 rows per group the joint tables are too sparse to show what the others add."""
    rng = np.random.default_rng(1)
    n = 2000
    group = rng.integers(0, n // 2, n)
    real = rng.normal(size=(n, 4))
    y = (0.8 * real.sum(axis=1) + 1.5 * rng.normal(size=n)[group] + rng.logistic(size=n) > 0).astype(int)
    X = np.column_stack([np.ones(n), np.full(n, np.nan), group, real])
    ranking = ranker(X, y, target_type="binary")
    assert set(ranking[-2:]) == {0, 1}


@pytest.mark.parametrize("ranker", [select_features_by_cmim, select_features_by_jmi])
def test_a_column_that_only_changes_the_effect_of_another_is_found(ranker):
    """Its own relevance is 0, so a rule on relevance alone would rank it last."""
    rng = np.random.default_rng(2)
    n = 3000
    X = rng.normal(size=(n, 8))
    y = (X[:, 0] * (1 + 1.5 * np.sign(X[:, 5])) + 0.3 * X[:, 7] + rng.logistic(size=n) > 0).astype(int)
    assert ranker(X, y, target_type="binary", k_features=2).tolist() == [0, 5]
