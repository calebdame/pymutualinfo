"""The nearest-neighbour estimator returns scikit-learn's numbers.

``ksg_mutual_information`` is compared with ``mutual_info_regression`` and
``mutual_info_classif`` of the installed scikit-learn. The comparison was run with
scikit-learn 1.2.0, 1.3.2, 1.4.2, 1.5.2, 1.6.1, 1.7.2, 1.8.0, 1.9.1 and 1.10.0
(``pymutualinfo.ksg.SKLEARN_CHECKED`` holds the first and the last); 1.2 differs for
``float32`` and integer feature tables, which it scales in their own type. A newer release
may change its noise or preprocessing; there the comparison is reported as an expected
failure instead of breaking the suite, until someone checks that release.
"""

import datetime as dt
import warnings

import numpy as np
import pandas as pd
import pytest
import sklearn
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

from pymutualinfo import FastMISelector, ksg_mutual_information
from pymutualinfo.ksg import SKLEARN_CHECKED

#: Largest accepted difference from scikit-learn, in nats. Both sides add the same
#: terms in a different order; the largest difference seen in 15,000 comparisons is 4e-15.
TOLERANCE = 1e-12


def _release(version: str) -> tuple[int, int]:
    major, minor = version.split(".")[:2]
    return int(major), int(minor)


_INSTALLED = _release(sklearn.__version__)
equal_to_sklearn = pytest.mark.xfail(
    _INSTALLED > _release(SKLEARN_CHECKED[1]),
    reason=f"scikit-learn {sklearn.__version__} is newer than the last checked release "
    f"{SKLEARN_CHECKED[1]}",
    strict=False,
)

COLUMNS = {
    "normal": lambda r, n: r.standard_normal(n),
    "ties": lambda r, n: np.round(r.standard_normal(n), 1),
    "constant": lambda r, n: np.full(n, r.choice([0.0, 1.0, 1e6, -3.3])),
    "zero_inflated": lambda r, n: np.where(r.random(n) < 0.7, 0.0, r.standard_normal(n)),
    "cauchy": lambda r, n: r.standard_cauchy(n),
    "lognormal": lambda r, n: np.exp(5 * r.standard_normal(n)),
    "outlier": lambda r, n: np.concatenate([[1e12], np.round(r.standard_normal(n - 1), 2)]),
    "offset": lambda r, n: 1e9 + np.round(r.standard_normal(n), 3),
    "integers": lambda r, n: r.integers(0, 20, n).astype(float),
    "tiny_scale": lambda r, n: 1e-9 * r.standard_normal(n),
    "grid": lambda r, n: np.arange(n) / 8.0,
}

CLASSES = {
    "binary": lambda r, n: r.integers(0, 2, n),
    "five": lambda r, n: r.integers(0, 5, n),
    # Geometric sizes: some classes have one or two members.
    "rare": lambda r, n: np.minimum(r.geometric(0.3, n), 12),
    "many": lambda r, n: r.integers(0, max(2, n // 3), n),
}

SIZES = [4, 5, 6, 7, 8, 9, 12, 20, 50, 200, 1000]


def _table(rng, n):
    return np.column_stack([make(rng, n) for make in COLUMNS.values()])


def _both(reference, ours):
    """Results of both sides, or ``None`` for a side that raises ``ValueError``."""
    results = []
    for call in (reference, ours):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                results.append(call())
        except ValueError:
            results.append(None)
    return results


def _assert_equal(reference, ours, label):
    expected, got = _both(reference, ours)
    assert (expected is None) == (got is None), f"{label}: only one side raised"
    if expected is not None:
        np.testing.assert_allclose(got, expected, rtol=0, atol=TOLERANCE, err_msg=label)


@equal_to_sklearn
@pytest.mark.parametrize("n", SIZES)
def test_continuous_target_equals_mutual_info_regression(n):
    rng = np.random.default_rng(n)
    for k in (1, 3, 10):
        X = _table(rng, n)
        seed = int(rng.integers(1 << 30))
        for name, make in COLUMNS.items():
            y = make(rng, n)
            if rng.random() < 0.5:
                y = X[:, 0] + 0.1 * y
            _assert_equal(
                lambda: mutual_info_regression(X, y, n_neighbors=k, random_state=seed),
                lambda: ksg_mutual_information(
                    X, y, target_type="continuous", n_neighbors=k, random_state=seed
                ),
                f"n={n} k={k} target={name}",
            )


@equal_to_sklearn
@pytest.mark.parametrize("n", SIZES)
def test_class_target_equals_mutual_info_classif(n):
    rng = np.random.default_rng(100 + n)
    for k in (1, 3, 10):
        X = _table(rng, n)
        seed = int(rng.integers(1 << 30))
        for name, make in CLASSES.items():
            y = make(rng, n)
            _assert_equal(
                lambda: mutual_info_classif(X, y, n_neighbors=k, random_state=seed),
                lambda: ksg_mutual_information(X, y, n_neighbors=k, random_state=seed),
                f"n={n} k={k} classes={name}",
            )


@equal_to_sklearn
@pytest.mark.parametrize("n", SIZES)
def test_discrete_features_equal_scikit_learn(n):
    rng = np.random.default_rng(200 + n)
    for k in (1, 3, 10):
        X = np.column_stack(
            [make(rng, n) for make in CLASSES.values()]
            + [rng.standard_normal(n), np.round(rng.standard_normal(n), 1)]
        )
        seed = int(rng.integers(1 << 30))
        y = np.round(X[:, 4] + rng.standard_normal(n), int(rng.choice([1, 8])))
        classes = rng.integers(0, 3, n)
        for mask in (True, [0, 1, 2, 3], np.array([True, False, True, False, False, True])):
            _assert_equal(
                lambda: mutual_info_regression(
                    X, y, discrete_features=mask, n_neighbors=k, random_state=seed
                ),
                lambda: ksg_mutual_information(
                    X,
                    y,
                    target_type="continuous",
                    discrete_features=mask,
                    n_neighbors=k,
                    random_state=seed,
                ),
                f"n={n} k={k} continuous target",
            )
            _assert_equal(
                lambda: mutual_info_classif(
                    X, classes, discrete_features=mask, n_neighbors=k, random_state=seed
                ),
                lambda: ksg_mutual_information(
                    X, classes, discrete_features=mask, n_neighbors=k, random_state=seed
                ),
                f"n={n} k={k} class target",
            )


@equal_to_sklearn
@pytest.mark.skipif(
    _INSTALLED < (1, 3),
    reason="scikit-learn 1.2 scales float32 and integer tables in their own type",
)
@pytest.mark.parametrize("feature_dtype", [np.float32, np.int64, np.float64])
@pytest.mark.parametrize("target_dtype", [np.float32, np.int32, np.float64])
def test_other_dtypes_equal_scikit_learn(feature_dtype, target_dtype):
    rng = np.random.default_rng(7)
    X = (10 * rng.standard_normal((300, 4))).astype(feature_dtype)
    y = (X[:, 0] + 10 * rng.standard_normal(300)).astype(target_dtype)
    _assert_equal(
        lambda: mutual_info_regression(X, y, random_state=3),
        lambda: ksg_mutual_information(X, y, target_type="continuous", random_state=3),
        f"{feature_dtype.__name__} features, {target_dtype.__name__} target",
    )


@equal_to_sklearn
def test_threads_and_table_layout_do_not_change_the_scores():
    rng = np.random.default_rng(11)
    X = np.round(rng.standard_normal((500, 6)), 1)
    y = X[:, 0] + rng.standard_normal(500)
    expected = mutual_info_regression(X, y, random_state=0)
    for table in (X, np.asfortranarray(X), pd.DataFrame(X)):
        for n_jobs in (1, 3):
            got = ksg_mutual_information(
                table, y, target_type="continuous", random_state=0, n_jobs=n_jobs
            )
            np.testing.assert_allclose(got, expected, rtol=0, atol=TOLERANCE)


@equal_to_sklearn
def test_random_state_object_and_global_state_follow_scikit_learn():
    rng = np.random.default_rng(12)
    X = np.round(rng.standard_normal((200, 3)), 1)
    y = np.round(rng.standard_normal(200), 1)
    expected = mutual_info_regression(X, y, random_state=np.random.RandomState(5))
    got = ksg_mutual_information(
        X, y, target_type="continuous", random_state=np.random.RandomState(5)
    )
    np.testing.assert_allclose(got, expected, rtol=0, atol=TOLERANCE)
    np.random.seed(6)
    expected = mutual_info_regression(X, y)
    np.random.seed(6)
    got = ksg_mutual_information(X, y, target_type="continuous")
    np.testing.assert_allclose(got, expected, rtol=0, atol=TOLERANCE)


def _frame(n=300):
    rng = np.random.default_rng(21)
    signal = rng.standard_normal(n)
    frame = pd.DataFrame(
        {
            "signal": signal,
            "noise": rng.standard_normal(n),
            "day": pd.Timestamp("2026-01-01") + pd.to_timedelta((signal * 50).round(), unit="D"),
            "flag": signal > 0,
            "colour": np.where(signal > 0.5, "red", np.where(signal < -0.5, "blue", "green")),
        }
    )
    target = signal + 0.3 * rng.standard_normal(n)
    return frame, target


@equal_to_sklearn
def test_dates_booleans_and_encoded_strings_score_like_their_numbers():
    frame, target = _frame()
    got = ksg_mutual_information(
        frame, target, target_type="continuous", encoding="label", random_state=0
    )
    numbers = np.column_stack(
        [
            frame["signal"],
            frame["noise"],
            frame["day"].to_numpy().astype("datetime64[ns]").astype(np.int64),
            frame["flag"].astype(float),
            frame["colour"].map({"blue": 0, "green": 1, "red": 2}),
        ]
    ).astype(np.float64)
    expected = mutual_info_regression(numbers, target, discrete_features=[4], random_state=0)
    np.testing.assert_allclose(got, expected, rtol=0, atol=TOLERANCE)
    assert got[0] > got[1]


def test_string_columns_need_encoding():
    frame, target = _frame()
    with pytest.raises((TypeError, ValueError), match="encoding"):
        ksg_mutual_information(frame, target, target_type="continuous")


def test_polars_gives_the_pandas_scores():
    pl = pytest.importorskip("polars")
    frame, target = _frame()
    frame["day"] = [dt.date(2026, 1, 1) + dt.timedelta(days=int(d)) for d in range(len(frame))]
    options = dict(target_type="continuous", encoding="label", random_state=0)
    expected = ksg_mutual_information(frame, pd.Series(target), **options)
    got = ksg_mutual_information(pl.from_pandas(frame), pl.Series(target), **options) \
        if _has_pyarrow() else ksg_mutual_information(
            pl.DataFrame({name: frame[name].to_list() for name in frame.columns}),
            pl.Series(target),
            **options,
        )
    np.testing.assert_array_equal(got, expected)


def _has_pyarrow() -> bool:
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        return False
    return True


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_missing_and_infinite_features_raise(bad):
    X = np.random.default_rng(0).standard_normal((50, 3))
    y = X[:, 0]
    X[3, 1] = bad
    with pytest.raises(ValueError, match=r"missing or infinite values in columns \[1\]"):
        ksg_mutual_information(X, y, target_type="continuous")
    frame = pd.DataFrame(X, columns=list("abc")).astype({"b": "Float64"})
    with pytest.raises(ValueError, match="missing or infinite"):
        ksg_mutual_information(frame, y, target_type="continuous")


def test_missing_target_raises():
    X = np.random.default_rng(0).standard_normal((50, 2))
    y = X[:, 0].copy()
    y[0] = np.nan
    with pytest.raises(ValueError, match="target contains missing"):
        ksg_mutual_information(X, y, target_type="continuous")


@pytest.mark.parametrize("n_neighbors", [0, -1, 2.0, True, "3"])
def test_invalid_n_neighbors_raises(n_neighbors):
    X = np.random.default_rng(0).standard_normal((20, 2))
    with pytest.raises(ValueError, match="n_neighbors"):
        ksg_mutual_information(X, X[:, 0], target_type="continuous", n_neighbors=n_neighbors)


def test_too_many_neighbours_and_single_member_classes_raise():
    X = np.random.default_rng(0).standard_normal((5, 2))
    with pytest.raises(ValueError, match="n_neighbors must be smaller"):
        ksg_mutual_information(X, X[:, 0], target_type="continuous", n_neighbors=5)
    with pytest.raises(ValueError, match="occurs once"):  # five classes in five rows
        ksg_mutual_information(X, np.arange(5), target_type="classification")


def test_scores_are_not_negative_and_find_the_signal():
    rng = np.random.default_rng(31)
    X = rng.standard_normal((2000, 5))
    y = np.sin(3 * X[:, 2]) + 0.1 * rng.standard_normal(2000)
    scores = ksg_mutual_information(X, y, target_type="continuous", random_state=0)
    assert scores.shape == (5,) and (scores >= 0).all()
    assert scores.argmax() == 2 and scores[2] > 0.5


def test_sample_uses_a_subset_and_is_reproducible():
    rng = np.random.default_rng(32)
    X = rng.standard_normal((1000, 3))
    y = X[:, 1] + rng.standard_normal(1000)
    options = dict(target_type="continuous", sample=0.3, random_state=4)
    first = ksg_mutual_information(X, y, **options)
    assert np.array_equal(first, ksg_mutual_information(X, y, **options))
    assert not np.array_equal(first, ksg_mutual_information(X, y, **dict(options, sample=1.0)))


def test_generator_random_state_is_accepted():
    rng = np.random.default_rng(33)
    X = np.round(rng.standard_normal((100, 2)), 1)
    scores = ksg_mutual_information(
        X, X[:, 0], target_type="continuous", random_state=np.random.default_rng(0)
    )
    assert scores[0] > scores[1]


def test_selector_ranks_with_the_nearest_neighbour_estimator():
    rng = np.random.default_rng(41)
    X = pd.DataFrame(rng.standard_normal((400, 4)), columns=list("abcd"))
    y = X["c"] ** 2 + 0.1 * rng.standard_normal(400)
    selector = FastMISelector(
        k_features=1, target_type="continuous", estimator="ksg", random_state=0
    ).fit(X, y)
    scores = ksg_mutual_information(X, y, target_type="continuous", random_state=0)
    assert list(selector.ranking_) == list(np.argsort(-scores, kind="stable"))
    assert list(selector.transform(X).columns) == ["c"]


def test_selector_rejects_histogram_options_and_unknown_estimators():
    X = np.random.default_rng(0).standard_normal((50, 2))
    with pytest.raises(ValueError, match="no effect with estimator='ksg'"):
        FastMISelector(estimator="ksg", n_bins=5, target_type="continuous").fit(X, X[:, 0])
    with pytest.raises(ValueError, match="estimator must be"):
        FastMISelector(estimator="knn").fit(X, X[:, 0] > 0)
