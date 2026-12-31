"""Rules of versions up to 0.3.0 that the package no longer has; the studies compare with them."""

from __future__ import annotations

import numpy as np

from pymutualinfo.binning import BIN_COUNT_RULES
from pymutualinfo.mutual_information import _mi_discrete

BIN_COUNT_RULES.setdefault("sqrt_n_over_5", lambda n: max(2, int(np.sqrt(n / 5.0))))

LEGACY_CORRECTIONS = ("shuffle_mean", "auto")


def _codes(x):
    return np.unique(x, return_inverse=True)[1].reshape(-1)


def permutation_mean(x, y, n_shuffles=10):
    """Mean of ``n`` times the plug-in MI over fixed-seed permutations of *y*."""
    rng = np.random.default_rng(0)
    return float(np.mean([_mi_discrete(x, rng.permutation(y), correction="none")
                          for _ in range(n_shuffles)]))


def legacy_mi(x, y, correction, n_shuffles=10):
    """``n`` times the corrected MI; ``"auto"`` is the default correction of 0.2.0 and 0.3.0.

    ``"auto"`` used Miller-Madow from 8 rows per occupied cell on, the mean of 10
    permutations up to 3, and a linear mix in between.
    """
    if correction not in LEGACY_CORRECTIONS:
        return _mi_discrete(x, y, correction=correction)
    x, y = _codes(x), _codes(y)
    plugin = _mi_discrete(x, y, correction="none")
    if correction == "shuffle_mean":
        return plugin - permutation_mean(x, y, n_shuffles)
    n = x.size
    occupied = len(np.unique(x * (int(y.max()) + 1) + y))
    weight = min(1.0, max(0.0, (n / occupied - 3.0) / 5.0))
    miller_madow = _mi_discrete(x, y, correction="miller_madow")
    if weight >= 1.0:
        return miller_madow
    null = permutation_mean(x, y, max(1, int(np.ceil(n_shuffles * (1.0 - weight)))))
    return weight * miller_madow + (1.0 - weight) * (plugin - null)


def null_spread(x, y):
    """Chi-square approximation of the null standard deviation, from the occupied cells."""
    x, y = _codes(x), _codes(y)
    kx, ky = int(x.max()) + 1, int(y.max()) + 1
    cells = len(np.unique(x * ky + y))
    return float(np.sqrt(max(cells - kx - ky + 1, 1) / 2.0))
