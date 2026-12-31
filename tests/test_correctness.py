"""Numerical correctness checks against analytic values and reference estimators."""

import numpy as np
import pytest
from sklearn.metrics import mutual_info_score

from pymutualinfo.mutual_information import (
    _mi_discrete,
    select_features_by_mutual_information,
    pairwise_mutual_information,
)


def _bsc_mi(p: float) -> float:
    """Analytic MI (nats) of a binary symmetric channel with uniform input."""
    return np.log(2) + p * np.log(p) + (1 - p) * np.log(1 - p)


def test_binary_symmetric_channel_matches_analytic_mi():
    rng = np.random.default_rng(0)
    n = 100_000
    x = rng.integers(0, 2, n)
    y = x ^ (rng.random(n) < 0.1)
    estimate = _mi_discrete(x, y) / n
    assert estimate == pytest.approx(_bsc_mi(0.1), abs=5e-3)


def test_gaussian_mi_is_in_the_right_range():
    rng = np.random.default_rng(5)
    rho = 0.8
    z = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], 20_000)
    true_mi = -0.5 * np.log(1 - rho**2)
    est = select_features_by_mutual_information(
        z[:, [0]], z[:, 1], target_type="continuous"
    )[0]
    # Histogram estimators underestimate continuous MI; it must still be close.
    assert 0.8 * true_mi < est < 1.05 * true_mi


def test_pairwise_matrix_has_zero_diagonal_and_detects_duplicates():
    rng = np.random.default_rng(6)
    a = rng.integers(0, 5, 500)
    X = np.column_stack([a, a, rng.integers(0, 5, 500)])
    m = pairwise_mutual_information(X)
    assert np.allclose(np.diag(m), 0.0)
    assert m[0, 1] > 1.0
    assert abs(m[0, 2]) < 0.05


def test_high_cardinality_uses_sparse_counts_and_matches_reference():
    # A dense 20k x 20k joint table would need ~3 GB; the sparse path must be
    # used and agree with scikit-learn's.
    rng = np.random.default_rng(7)
    x = rng.integers(0, 20_000, 20_000)
    y = rng.integers(0, 20_000, 20_000)
    expected = 20_000 * mutual_info_score(x, y)
    assert np.isclose(_mi_discrete(x, y, correction="none"), expected)


def test_large_integer_ids_are_not_merged_by_float_precision():
    # Above 2**24 float32 can only represent every 2nd/4th integer, which used
    # to merge neighbouring IDs and destroy the information in ``id % 4``.
    # The IDs are nominal, so they are declared as categories.
    ids = 2**25 + np.repeat(np.arange(400), 10)
    y = (ids % 4 == 1).astype(int)
    score = select_features_by_mutual_information(ids.reshape(-1, 1), y, discrete_features=[0])[0]
    assert score > 0.3
    m = pairwise_mutual_information(np.column_stack([ids, ids % 4]), discrete_features=True)
    assert m[0, 1] > 0.8
