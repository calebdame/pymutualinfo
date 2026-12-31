"""The jackknife correction."""

import numpy as np

from pymutualinfo.mutual_information import _entropy_jackknife


def test_jackknife_matches_explicit_leave_one_out():
    def plugin(v):
        _, c = np.unique(v, return_counts=True)
        p = c / c.sum()
        return -(p * np.log(p)).sum()

    x = np.random.default_rng(12).integers(0, 6, 40)
    loo = np.mean([plugin(np.delete(x, i)) for i in range(40)])
    assert np.isclose(_entropy_jackknife(np.bincount(x), 40), 40 * plugin(x) - 39 * loo)
