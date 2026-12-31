"""Options on their way out still work and name their replacement."""

import warnings

import numpy as np
import pytest

from pymutualinfo import (
    CMIMSelector,
    ksg_mutual_information,
    select_features_by_cmim,
    select_features_by_mutual_information,
)

RNG = np.random.default_rng(0)
X = RNG.standard_normal((300, 4))
Y = X[:, 0] + RNG.standard_normal(300)
REPLACED = [
    (dict(binning="rice"), dict(binning="uniform", n_bins="2cbrt")),
    (dict(binning="sqrt"), dict(binning="uniform", n_bins="sqrt")),
    (dict(binning="sturges"), dict(binning="uniform", n_bins="sturges")),
    (dict(bias_correction="auto"), dict(bias_correction="expected")),
    (dict(bias_correction="shuffle_mean"), {}),
    (dict(target_type="regression"), dict(target_type="continuous")),
    (dict(backend="joblib"), {}),
]


@pytest.mark.parametrize("old, new", REPLACED, ids=str)
def test_the_replacement_gives_the_same_scores(old, new):
    base = dict(target_type="continuous")
    with pytest.warns(FutureWarning, match="deprecated") as caught:
        scores = select_features_by_mutual_information(X, Y, **{**base, **old})
    assert caught[0].filename == __file__ and len(caught) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        expected = select_features_by_mutual_information(X, Y, **{**base, **new})
    np.testing.assert_allclose(scores, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    "options, match",
    [(dict(binning=b), "hybrid") for b in ("scott", "doane", "shimazaki", "knuth", "mad", "qn")]
    + [(dict(bias_correction="jackknife"), "grassberger")],
)
def test_other_rules_name_a_better_one(options, match):
    with pytest.warns(FutureWarning, match=match):
        select_features_by_mutual_information(X, Y, target_type="continuous", **options)


def test_thresholds_and_other_functions_warn():
    for name in ("min_relevance", "min_redundancy"):
        with pytest.warns(FutureWarning, match=name):
            select_features_by_cmim(X, Y, target_type="continuous", **{name: 0.0})
        with pytest.warns(FutureWarning, match=name):
            CMIMSelector(target_type="continuous", **{name: 0.0}).fit(X, Y)
    with pytest.warns(FutureWarning, match="continuous"):
        ksg_mutual_information(X, Y, target_type="regression", random_state=0)


def test_kept_options_do_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for options in (
            {}, dict(encoding="frequency"), dict(target_type="binary"), dict(binning="fd"),
            dict(bias_correction="miller_madow"), dict(bias_correction="chao_shen"),
        ):  # fmt: skip
            select_features_by_mutual_information(X, Y > 0, **options)
        CMIMSelector(k_features=2, target_type="binary").fit(X, Y > 0)
