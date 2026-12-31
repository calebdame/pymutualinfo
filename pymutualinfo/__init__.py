"""Fast mutual information utilities."""

from importlib.metadata import PackageNotFoundError as _PackageNotFoundError
from importlib.metadata import version as _version

from .encoding import encode_features
from .utils import discretize
from .mutual_information import (
    select_features_by_mutual_information,
    pairwise_mutual_information,
    select_features_by_mrmr,
)
from .feature_selection import (
    select_features_by_cmim,
    select_features_by_jmi,
    pairwise_interaction_information,
)
from .pair_search import search_feature_pairs
from .ksg import ksg_mutual_information
from .significance import mutual_information_test

try:
    __version__ = _version("pymutualinfo")
except _PackageNotFoundError:  # running from a source checkout
    __version__ = "0.3.0"

_SELECTORS = {"FastMISelector", "MRMRSelector", "CMIMSelector", "JMISelector"}


def __getattr__(name):
    # The scikit-learn selectors are loaded on first use so that importing
    # pymutualinfo (including in every worker process of a parallel run) does not
    # import scikit-learn.
    if name in _SELECTORS:
        from . import sklearn as _sklearn

        return getattr(_sklearn, name)
    raise AttributeError(f"module 'pymutualinfo' has no attribute {name!r}")

__all__ = [
    "encode_features",
    "discretize",
    "select_features_by_mutual_information",
    "pairwise_mutual_information",
    "select_features_by_mrmr",
    "select_features_by_cmim",
    "select_features_by_jmi",
    "pairwise_interaction_information",
    "search_feature_pairs",
    "ksg_mutual_information",
    "mutual_information_test",
    "FastMISelector",
    "MRMRSelector",
    "CMIMSelector",
    "JMISelector",
]
