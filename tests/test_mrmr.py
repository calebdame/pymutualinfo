import numpy as np
import pandas as pd
import pytest

from pymutualinfo.mutual_information import pairwise_mutual_information, select_features_by_mrmr


def test_pairwise_matrix_shape():
    df = pd.DataFrame(np.random.randint(0, 5, size=(50, 3)), columns=["a", "b", "c"])
    matrix = pairwise_mutual_information(df, n_jobs=1)
    assert matrix.shape == (3, 3)
    assert np.allclose(matrix, matrix.T)


@pytest.mark.parametrize("backend", ["multiprocessing", "joblib"])
def test_pairwise_parallel_consistency(backend):
    df = pd.DataFrame(np.random.randint(0, 5, size=(100, 4)), columns=list("abcd"))
    serial = pairwise_mutual_information(df, n_jobs=1)
    parallel = pairwise_mutual_information(df, n_jobs=2, backend=backend)
    assert serial.shape == parallel.shape == (4, 4)
    assert np.allclose(serial, serial.T)
    assert np.allclose(parallel, parallel.T)


def test_mrmr_ranking():
    np.random.seed(42)
    n = 200
    x1 = np.random.randint(0, 5, size=n)
    x2 = x1.copy()
    x3 = np.random.randint(0, 5, size=n)
    target = (x1 > 2).astype(int)
    df = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3})

    ranking = select_features_by_mrmr(df, target, target_type="binary", n_jobs=1)
    assert ranking[0] in (0, 1) and ranking[1] == 2
    ranking2, rel, red = select_features_by_mrmr(
        df, target, target_type="binary", return_scores=True, n_jobs=2
    )
    assert ranking2[0] in (0, 1) and rel.shape == (3,) and red.shape == (3, 3)


@pytest.mark.parametrize("backend", ["multiprocessing", "joblib"])
def test_mrmr_parallel_consistency(backend):
    np.random.seed(0)
    df = pd.DataFrame(np.random.randint(0, 5, size=(150, 3)), columns=list("xyz"))
    target = (df["x"] > 2).astype(int)
    serial = select_features_by_mrmr(df, target, target_type="binary", n_jobs=1)
    parallel = select_features_by_mrmr(
        df, target, target_type="binary", n_jobs=2, backend=backend
    )
    assert tuple(serial) == tuple(parallel)


def _mrmr_reference(relevance, redundancy):
    """The greedy loop written out; exact for ``fractions.Fraction`` input."""
    selected, remaining = [], list(range(len(relevance)))
    while remaining:
        scores = [
            relevance[i] - (sum(redundancy[i][s] for s in selected) / len(selected) if selected else 0)
            for i in remaining
        ]
        best = remaining[scores.index(max(scores))]  # the first of the best
        selected.append(best)
        remaining.remove(best)
    return selected


def _random_scores(rng, p):
    redundancy = rng.random((p, p))
    return rng.random(p), (redundancy + redundancy.T) / 2


@pytest.mark.parametrize("p", [1, 2, 3, 5, 12, 40, 120])
def test_mrmr_order_equals_the_written_out_loop(p):
    from pymutualinfo.mutual_information import _mrmr_order

    rng = np.random.default_rng(p)
    for _ in range(20):
        relevance, redundancy = _random_scores(rng, p)
        # Duplicated columns give exactly tied scores.
        copy = rng.integers(0, p, p)
        for rel, red in (
            (relevance, redundancy),
            (relevance[copy], redundancy[copy][:, copy]),
        ):
            assert _mrmr_order(rel, red).tolist() == _mrmr_reference(rel.tolist(), red.tolist())


@pytest.mark.parametrize("denominator", [8, 10])
def test_mrmr_ties_go_to_the_first_column(denominator):
    """Tenths are not exact in floating point: rounding must not decide between tied columns."""
    from fractions import Fraction

    from pymutualinfo.mutual_information import _mrmr_order

    rng = np.random.default_rng(denominator)
    for _ in range(300):
        p = int(rng.choice([3, 5, 12, 40]))
        relevance = rng.integers(0, 5, p)
        redundancy = rng.integers(0, 5, (p, p))
        redundancy = redundancy + redundancy.T
        exact = _mrmr_reference(
            [Fraction(int(v), denominator) for v in relevance],
            [[Fraction(int(v), 2 * denominator) for v in row] for row in redundancy],
        )
        got = _mrmr_order(relevance / denominator, redundancy / (2 * denominator))
        assert got.tolist() == exact


def test_mrmr_order_is_fast_for_many_columns():
    import time

    from pymutualinfo.mutual_information import _mrmr_order

    relevance, redundancy = _random_scores(np.random.default_rng(0), 1500)
    start = time.perf_counter()
    ranking = _mrmr_order(relevance, redundancy)
    # The loop over columns in Python took about 15 s here; this takes about 0.02 s.
    assert time.perf_counter() - start < 2.0
    assert sorted(ranking.tolist()) == list(range(1500))
