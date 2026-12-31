"""The jackknife correction."""

import numpy as np

from pymutualinfo.mutual_information import _entropy_jackknife, _mi_discrete


def test_jackknife_matches_explicit_leave_one_out():
    def plugin(v):
        _, c = np.unique(v, return_counts=True)
        p = c / c.sum()
        return -(p * np.log(p)).sum()

    x = np.random.default_rng(12).integers(0, 6, 40)
    loo = np.mean([plugin(np.delete(x, i)) for i in range(40)])
    assert np.isclose(_entropy_jackknife(np.bincount(x), 40), 40 * plugin(x) - 39 * loo)


def test_jackknife_removes_most_of_the_null_bias():
    vals = []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        x, y = rng.integers(0, 8, 2_000), rng.integers(0, 8, 2_000)
        vals.append(_mi_discrete(x, y, correction="jackknife") / 2_000)
    assert abs(np.mean(vals)) < 0.25 * 49 / (2 * 2_000)
