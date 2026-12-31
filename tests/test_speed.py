"""Factorising, and what importing the package loads."""

import subprocess
import sys

import numpy as np
import pytest

import pymutualinfo
from pymutualinfo.mutual_information import _factorize


def test_factorize_matches_unique():
    rng = np.random.default_rng(16)
    for values in (
        rng.integers(-5, 40, 1_000),
        rng.integers(0, 2**40, 100),  # wide range: falls back to np.unique
        rng.standard_normal(50),
        np.array([3, 3, 3]),
    ):
        uniq, inv = _factorize(values)
        ref_uniq, ref_inv = np.unique(values, return_inverse=True)
        assert np.array_equal(uniq, ref_uniq)
        assert np.array_equal(inv, ref_inv.reshape(-1))


def test_importing_fastmi_does_not_import_scikit_learn():
    code = "import sys, pymutualinfo; print('sklearn' in sys.modules, 'scipy' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["False", "False"]


def test_selectors_are_loaded_on_access():
    assert pymutualinfo.MRMRSelector.__name__ == "MRMRSelector"
    from pymutualinfo import CMIMSelector, FastMISelector, JMISelector  # noqa: F401

    with pytest.raises(AttributeError):
        pymutualinfo.NotASelector  # noqa: B018
