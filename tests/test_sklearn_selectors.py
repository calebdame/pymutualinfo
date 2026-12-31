import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.utils.estimator_checks import parametrize_with_checks

from pymutualinfo import select_features_by_mutual_information
from pymutualinfo.sklearn import (
    FastMISelector,
    MRMRSelector,
    CMIMSelector,
    JMISelector,
)


def _make_dataset():
    rng = np.random.RandomState(0)
    n = 200
    x1 = rng.randint(0, 5, size=n)
    x2 = x1.copy()
    x3 = rng.randint(0, 5, size=n)
    target = ((x1 > 2) | (x3 > 2)).astype(int)
    df = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3})
    return df, target


@pytest.mark.parametrize(
    "selector_cls",
    [FastMISelector, MRMRSelector, CMIMSelector, JMISelector],
)
def test_pipeline_integration(selector_cls):
    X, y = _make_dataset()
    selector = selector_cls(k_features=2, target_type="binary", n_jobs=1)
    pipe = Pipeline([("sel", selector), ("clf", LogisticRegression())])
    pipe.fit(X, y)
    transformed = pipe.named_steps["sel"].transform(X)
    assert transformed.shape[1] == 2
    preds = pipe.predict(X)
    assert preds.shape == y.shape


@pytest.mark.parametrize(
    "selector_cls",
    [FastMISelector, MRMRSelector, CMIMSelector, JMISelector],
)
def test_selectors_clone_and_round_trip_params(selector_cls):
    from sklearn.base import clone

    selector = selector_cls(k_features=1, target_type="binary")
    cloned = clone(selector)
    assert cloned.get_params() == selector.get_params()


def test_transform_before_fit_raises():
    X, _ = _make_dataset()
    with pytest.raises(RuntimeError):
        FastMISelector().transform(X)


def test_transform_numpy_and_default_k():
    X, y = _make_dataset()
    selector = FastMISelector(target_type="binary").fit(X.to_numpy(), y)
    assert selector.k_features_ == 3
    out = selector.transform(X.to_numpy())
    assert out.shape == (len(X), 3)
    assert np.array_equal(out[:, 0], X.to_numpy()[:, selector.ranking_[0]])


def test_cmim_selector_warns_when_thresholds_leave_fewer_than_k():
    X, y = _make_dataset()
    selector = CMIMSelector(k_features=3, target_type="binary", min_relevance=10.0)
    with pytest.warns(UserWarning, match="k_features=3"):
        selector.fit(X, y)
    assert selector.k_features_ == len(selector.ranking_) < 3
    assert selector.transform(X).shape[1] == selector.k_features_


def test_n_features_in_and_feature_names_out_with_dataframe():
    X, y = _make_dataset()
    selector = MRMRSelector(k_features=2, target_type="binary").fit(X, y)
    assert selector.n_features_in_ == 3
    assert selector.feature_names_in_.tolist() == ["x1", "x2", "x3"]
    names = selector.get_feature_names_out()
    assert names.tolist() == X.columns[selector.ranking_[:2]].tolist()
    assert selector.transform(X).columns.tolist() == names.tolist()


def test_feature_names_out_with_numpy_and_explicit_names():
    X, y = _make_dataset()
    selector = FastMISelector(k_features=1, target_type="binary").fit(X.to_numpy(), y)
    assert not hasattr(selector, "feature_names_in_")
    assert selector.get_feature_names_out().tolist() == [f"x{selector.ranking_[0]}"]
    out = selector.get_feature_names_out(["a", "b", "c"])
    assert out.tolist() == [["a", "b", "c"][selector.ranking_[0]]]
    with pytest.raises(ValueError):
        selector.get_feature_names_out(["a"])


def test_transform_rejects_wrong_number_of_features():
    X, y = _make_dataset()
    selector = FastMISelector(target_type="binary").fit(X, y)
    with pytest.raises(ValueError, match="fitted with 3"):
        selector.transform(X.iloc[:, :2])


def test_pipeline_set_output_pandas_uses_feature_names():
    X, y = _make_dataset()
    pipe = Pipeline([("sel", JMISelector(k_features=2, target_type="binary"))])
    pipe.set_output(transform="pandas")
    out = pipe.fit_transform(X, y)
    assert list(out.columns) == list(pipe.named_steps["sel"].get_feature_names_out())


SELECTORS = [FastMISelector, MRMRSelector, CMIMSelector, JMISelector]


@parametrize_with_checks(
    [cls() for cls in SELECTORS]
    + [cls(k_features=1, encoding="label") for cls in SELECTORS]
    + [cls(target_type="continuous") for cls in SELECTORS]
)
def test_scikit_learn_compatibility(estimator, check):
    check(estimator)


@pytest.mark.parametrize("selector_cls", SELECTORS)
def test_transform_rejects_reordered_and_renamed_columns(selector_cls):
    X, y = _make_dataset()
    selector = selector_cls(k_features=1).fit(X, y)
    with pytest.raises(ValueError, match="same order"):
        selector.transform(X[["x3", "x2", "x1"]])
    with pytest.raises(ValueError, match="unseen at fit time:\n- other"):
        selector.transform(X.rename(columns={"x1": "other"}))


def test_unfitted_selector_raises_not_fitted_error():
    X, _ = _make_dataset()
    with pytest.raises(NotFittedError):
        FastMISelector().transform(X)


@pytest.mark.parametrize("as_frame", [True, False])
@pytest.mark.parametrize("threshold", ["min_relevance", "min_redundancy"])
def test_cmim_selector_with_every_feature_removed(as_frame, threshold):
    X, y = _make_dataset()
    data = X if as_frame else X.to_numpy()
    selector = CMIMSelector(**{threshold: 9.0}).fit(data, y)
    assert selector.ranking_.dtype.kind == "i"
    assert selector.transform(data).shape == (len(X), 0)
    assert selector.get_feature_names_out().tolist() == []
    assert selector.get_support().tolist() == [False] * 3


def test_fast_mi_selector_keeps_column_order_for_ties_and_ranks_unclipped_scores():
    y = np.tile([0, 1], 200)
    constant = np.column_stack([np.ones(400)] * 4)
    assert FastMISelector().fit(constant, y).ranking_.tolist() == [0, 1, 2, 3]
    # Noise features: the ranking follows the unclipped estimates, as in mRMR.
    X = np.random.default_rng(0).standard_normal((400, 8))
    ranking = FastMISelector().fit(X, y).ranking_
    assert ranking[0] == MRMRSelector().fit(X, y).ranking_[0]
    from pymutualinfo import select_features_by_mutual_information

    scores = select_features_by_mutual_information(X, y)
    zero = np.flatnonzero(scores == 0)
    assert len(zero) > 1 and set(ranking[-len(zero):]) == set(zero)


def test_get_support_marks_the_selected_columns():
    X, y = _make_dataset()
    selector = MRMRSelector(k_features=2).fit(X, y)
    assert selector.get_support(indices=True).tolist() == sorted(selector.ranking_[:2].tolist())
    assert selector.get_support().sum() == 2


def test_warnings_point_at_the_calling_line():
    X, _ = _make_dataset()
    for call in (FastMISelector().fit, MRMRSelector().fit):
        with pytest.warns(UserWarning, match="target_type='continuous'") as record:
            call(X, np.linspace(0, 1, len(X)))
        assert record[0].filename == __file__


@pytest.mark.parametrize("selector_cls", SELECTORS)
def test_scores_attribute_holds_the_mi_of_every_column(selector_cls):
    rng = np.random.default_rng(11)
    X = rng.standard_normal((400, 5))
    y = (X[:, 3] + 0.5 * X[:, 1] > 0).astype(int)
    selector = selector_cls(k_features=2, target_type="binary").fit(X, y)
    np.testing.assert_allclose(
        selector.scores_, select_features_by_mutual_information(X, y), atol=1e-12
    )


def test_pipeline_with_string_columns():
    """The README example: the selector passes strings on, the next step encodes them."""
    from sklearn.compose import make_column_selector, make_column_transformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import OneHotEncoder

    rng = np.random.default_rng(12)
    X = pd.DataFrame(rng.standard_normal((300, 3)), columns=list("abc"))
    X["town"] = rng.choice(["Ulm", "Bonn", "Kiel"], 300)
    y = ((X.town == "Bonn") ^ (rng.random(300) < 0.1)).astype(int)
    encode = make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore"), make_column_selector(dtype_exclude="number")),
        remainder="passthrough",
    )
    selector = CMIMSelector(k_features=2, target_type="binary", encoding="label")
    pipe = Pipeline([("select", selector), ("encode", encode), ("model", LogisticRegression())])
    assert pipe.fit(X, y).score(X, y) > 0.8
