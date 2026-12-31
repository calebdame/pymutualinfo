"""Exact null expectation of the MI and the refinement test."""

import numpy as np
import pytest

from pymutualinfo._null import (
    _EXPANSION_FROM,
    ExpectedCounts,
    _expansion,
    expected_xlogx,
    refinement_p_value,
)
from pymutualinfo.mutual_information import _mi_discrete


def _codes(values):
    return np.unique(values, return_inverse=True)[1].reshape(-1)


def _plugin(x, y):
    return _mi_discrete(x, y, correction="none")


def test_every_table_of_a_tiny_sample():
    """All 720 permutations of 6 rows, one by one."""
    from itertools import permutations

    x, y = np.array([0, 0, 0, 1, 1, 2]), np.array([0, 0, 1, 1, 1, 2])
    mean = np.mean([_plugin(x, y[list(order)]) for order in permutations(range(6))])
    assert _plugin(x, y) - _mi_discrete(x, y, correction="expected") == pytest.approx(mean, abs=1e-10)


@pytest.mark.parametrize("n", [2, 3, 5, 10, 60, 500, 3_000])
def test_equals_scikit_learns_expected_mutual_information(n):
    from sklearn.metrics.cluster import expected_mutual_information

    rng = np.random.default_rng(n)
    for kx, ky in ((2, 2), (5, 7), (40, 3), (max(2, n // 2), 4), (n, 2)):
        x, y = _codes(rng.integers(0, kx, n)), _codes((rng.random(n) ** 2 * ky).astype(int))
        table = np.zeros((x.max() + 1, y.max() + 1), dtype=np.int64)
        np.add.at(table, (x, y), 1)
        expected = n * expected_mutual_information(table, n)
        got = _plugin(x, y) - _mi_discrete(x, y, correction="expected")
        # In n * MI; the null standard deviation is about 0.7 or more.
        assert got == pytest.approx(expected, abs=2e-3)


def test_expansion_error_is_below_the_documented_bound():
    from scipy.stats import hypergeom

    worst = 0.0
    for n in (200, 1_000, 30_000, 1_000_000):
        for share in (0.001, 0.01, 0.05, 0.3, 0.5, 0.9, 0.99):
            for mean in (_EXPANSION_FROM, 40, 200):
                a, b = round(share * n), int(np.ceil(mean / share))
                if a >= 1 and b < n:
                    k = np.arange(1, min(a, b) + 1) if min(a, b) < 5_000 else np.arange(1, 5_000)
                    exact = np.sum(hypergeom.pmf(k, n, a, b) * k * np.log(k))
                    got = _expansion(np.array([a], float), np.array([b], float), n)[0]
                    worst = max(worst, abs(got - exact))
    assert 0 < worst < 2e-4


def test_large_tables_stay_accurate_and_finite():
    n = 2_000_000
    values = expected_xlogx(np.array([1.0, 7.0, 500.0, n / 2]), np.array([3.0, n / 2, 500.0, n / 2]), n)
    assert np.all(np.isfinite(values))
    # Count 0 or 1 only: N log N is 0. Then Poisson with mean 0.125.
    assert values[0] == pytest.approx(0.0, abs=1e-5)
    k = np.arange(1, 30)
    from scipy.stats import poisson

    assert values[2] == pytest.approx(np.sum(poisson.pmf(k, 0.125) * k * np.log(k)), rel=1e-2)


def test_terms_are_reused_across_columns():
    rng = np.random.default_rng(0)
    y = np.bincount(rng.integers(0, 5, 400))
    shared = ExpectedCounts(y, 400)
    for k in (3, 8, 60):
        counts = np.bincount(rng.integers(0, k, 400), minlength=k)
        assert shared.total(counts) == pytest.approx(ExpectedCounts(y, 400).total(counts), abs=1e-9)
        assert shared.total(counts) == pytest.approx(ExpectedCounts(counts, 400).total(y), abs=1e-9)


@pytest.mark.parametrize("n, levels", [(300, 75), (300, 300), (2_000, 40), (2_000, 500)])
@pytest.mark.parametrize("classes", [2, 6])
def test_refinement_test_keeps_its_error_rate_on_sparse_tables(n, levels, classes):
    rng = np.random.default_rng(levels + classes)
    p = []
    for _ in range(600):
        fine = _codes(rng.integers(0, levels, n))
        p.append(refinement_p_value(fine * 5 // (fine.max() + 1), fine, _codes(rng.integers(0, classes, n))))
    p = np.array(p)
    # 600 draws: the 99.9% range around 0.05 is 0.02 to 0.08.
    assert 0.02 < np.mean(p < 0.05) < 0.08
    assert np.mean(p < 0.01) < 0.03


def test_refinement_test_ignores_what_the_coarse_levels_explain():
    rng = np.random.default_rng(1)
    fine = rng.integers(0, 100, 4_000)
    coarse = fine // 25
    explained = (rng.random(4_000) < 0.2 + 0.2 * coarse).astype(int)
    assert refinement_p_value(coarse, _codes(fine), explained) > 0.01
    parity = (rng.random(4_000) < np.where(fine % 2, 0.6, 0.4)).astype(int)
    assert refinement_p_value(coarse, _codes(fine), parity) < 1e-6


def test_refinement_test_without_information():
    n = np.arange(50)
    assert refinement_p_value(n // 10, n, n % 2) == 1.0  # one row per level
    assert refinement_p_value(n // 10, n // 10, n % 2) == 1.0  # nothing finer
    assert refinement_p_value(n * 0, n // 5, n * 0) == 1.0  # constant target


def test_earlier_names_give_the_exact_expectation():
    from pymutualinfo import select_features_by_mutual_information

    rng = np.random.default_rng(2)
    X, y = rng.standard_normal((300, 4)), rng.integers(0, 2, 300)
    expected = select_features_by_mutual_information(X, y)
    for name in ("expected", "auto", "shuffle_mean"):
        got = select_features_by_mutual_information(X, y, bias_correction=name)
        assert np.array_equal(got, expected)


@pytest.mark.parametrize("classes", [2, 5])
def test_unbiased_on_long_tailed_tables(classes):
    """A few heavy levels hide many rare ones from an average of rows per cell."""
    n, scores = 5_000, []
    for seed in range(40):
        rng = np.random.default_rng(seed)
        x = _codes(rng.zipf(1.4, n).clip(0, 2_000))
        scores.append(_mi_discrete(x, _codes(rng.integers(0, classes, n)), correction="expected"))
    # In n * MI, where Miller-Madow leaves a bias of 60 or more.
    assert abs(np.mean(scores)) < 4 * np.std(scores) / np.sqrt(len(scores))
