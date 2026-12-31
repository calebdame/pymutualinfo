import numpy as np
import pandas as pd

from pymutualinfo.mutual_information import (
    select_features_by_mutual_information,
)


def test_mi_feature_ranking():
    np.random.seed(0)
    n = 200
    x1 = np.random.randint(0, 5, size=n)
    x2 = np.random.randint(0, 5, size=n)
    target = (x1 > 2).astype(int)
    df = pd.DataFrame({"x1": x1, "x2": x2})

    scores = select_features_by_mutual_information(df, target, target_type="binary", n_jobs=1)
    assert scores[0] > scores[1]


def test_mi_sample():
    np.random.seed(1)
    n = 200
    x = np.random.rand(n)
    target = (x > 0.5).astype(int)
    df = pd.DataFrame({"x": x})

    kw = dict(target_type="binary", n_jobs=1, binning="fd", bias_correction="shuffle")
    full = select_features_by_mutual_information(df, target, **kw)
    sampled = select_features_by_mutual_information(df, target, sample=0.5, **kw)
    assert full.shape == sampled.shape
    assert 0 <= sampled[0] <= full[0]

import pytest


def test_mi_parallel_consistency():
    """Ensure parallel execution produces same ordering as serial execution."""
    np.random.seed(42)
    n = 300
    x1 = np.random.randint(0, 5, size=n)
    x2 = np.random.rand(n)
    x3 = np.random.rand(n)
    target = (x1 > 2).astype(int)
    df = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3})

    np.random.seed(42)
    serial = select_features_by_mutual_information(
        df, target, target_type="binary", n_jobs=1
    )
    np.random.seed(42)
    parallel = select_features_by_mutual_information(
        df, target, target_type="binary", n_jobs=2
    )

    assert serial.shape == parallel.shape == (3,)
    assert list(np.argsort(-serial)) == list(np.argsort(-parallel))



def test_mi_scores_are_reproducible_without_seeding():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(500, 3))
    y = (X[:, 0] > 0).astype(int)
    np.random.seed(1)
    first = select_features_by_mutual_information(X, y, target_type="binary")
    np.random.seed(2)
    second = select_features_by_mutual_information(X, y, target_type="binary")
    assert np.array_equal(first, second)


def test_mi_parallel_scores_equal_serial():
    rng = np.random.default_rng(8)
    X = rng.normal(size=(300, 4))
    y = (X[:, 1] > 0).astype(int)
    serial = select_features_by_mutual_information(X, y, n_jobs=1)
    parallel = select_features_by_mutual_information(
        X, y, n_jobs=2
    )
    assert np.allclose(serial, parallel)
