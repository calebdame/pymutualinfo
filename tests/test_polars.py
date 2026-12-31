"""polars input gives the scores of the same data in pandas."""

import datetime as dt
import decimal
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

pl = pytest.importorskip("polars")

from pymutualinfo import (  # noqa: E402
    CMIMSelector,
    FastMISelector,
    JMISelector,
    MRMRSelector,
    encode_features,
    pairwise_interaction_information,
    pairwise_mutual_information,
    select_features_by_cmim,
    select_features_by_jmi,
    select_features_by_mrmr,
    select_features_by_mutual_information,
)

FUNCTIONS = {
    "mi": select_features_by_mutual_information,
    "mrmr": lambda X, y, **kw: select_features_by_mrmr(X, y, return_scores=True, **kw),
    "cmim": lambda X, y, **kw: select_features_by_cmim(X, y, return_scores=True, **kw),
    "jmi": lambda X, y, **kw: select_features_by_jmi(X, y, return_scores=True, **kw),
    "pairwise": lambda X, y, target_type=None, **kw: pairwise_mutual_information(X, **kw),
    "interactions": pairwise_interaction_information,
}
SELECTORS = [FastMISelector, MRMRSelector, CMIMSelector, JMISelector]


def _tables(n=400, seed=0):
    """The same table in polars and pandas (typical dtypes of each), and a target."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    k = np.clip(rng.integers(0, 40, n) + 12 * y, 0, 45)
    null = (y == 1) & (rng.random(n) < 0.2)
    start = dt.datetime(2020, 1, 1)
    words = np.array(["red", "green", "blue", "gray"])[k % 4]

    def values(convert):
        return [None if miss else convert(int(v)) for v, miss in zip(k, null)]

    day = values(lambda v: start.date() + dt.timedelta(days=v))
    stamp = values(lambda v: start + dt.timedelta(seconds=37 * v))
    span = values(lambda v: dt.timedelta(minutes=v))
    ident = values(lambda v: 2**60 + v)
    money = values(lambda v: decimal.Decimal(v) / 4)
    word = [None if miss else str(w) for w, miss in zip(words, null)]
    noise = rng.standard_normal(n)
    floats = [None if miss else v + 0.5 for v, miss in zip(k, null)]
    levels = ["red", "blue", "gray", "green"]
    polars = pl.DataFrame(
        {
            "float": pl.Series(floats, dtype=pl.Float64),
            "float32": pl.Series(floats, dtype=pl.Float32),
            "nan": pl.Series([np.nan if v is None else v for v in floats]),
            "int": pl.Series(values(int), dtype=pl.Int32),
            "id": pl.Series(ident, dtype=pl.Int64),
            "uid": pl.Series(ident, dtype=pl.UInt64),
            "bool": pl.Series(values(lambda v: v > 20)),
            "date": pl.Series(day, dtype=pl.Date),
            "datetime": pl.Series(stamp, dtype=pl.Datetime("us")),
            "zoned": pl.Series(stamp, dtype=pl.Datetime("ms")).dt.replace_time_zone("Asia/Tokyo"),
            "duration": pl.Series(span, dtype=pl.Duration("us")),
            "decimal": pl.Series(money, dtype=pl.Decimal(10, 2), strict=False),
            "noise": noise,
            "string": pl.Series(word),
            "categorical": pl.Series(word).cast(pl.Categorical),
            "enum": pl.Series(word).cast(pl.Enum(levels)),
        }
    )
    pandas = pd.DataFrame(
        {
            "float": pd.Series(floats, dtype="float64"),
            "float32": pd.Series(floats, dtype="float32"),
            "nan": pd.Series(floats, dtype="float64"),
            "int": pd.Series(values(int), dtype="Int32"),
            "id": pd.Series(ident, dtype="Int64"),
            "uid": pd.Series(ident, dtype="UInt64"),
            "bool": pd.Series(values(lambda v: v > 20), dtype="boolean"),
            "date": pd.to_datetime(pd.Series(day)),
            "datetime": pd.to_datetime(pd.Series(stamp)),
            "zoned": pd.to_datetime(pd.Series(stamp)).dt.tz_localize("Asia/Tokyo"),
            "duration": pd.to_timedelta(pd.Series(span)),
            "decimal": pd.Series(money, dtype=object),
            "noise": noise,
            "string": pd.Series(word, dtype=object),
            "categorical": pd.Series(word, dtype="category"),
            "enum": pd.Series(pd.Categorical(word, categories=levels, ordered=True)),
        }
    )
    return polars, pandas, y


NAMES = _tables()[0].columns


def _same(a, b):
    if isinstance(a, tuple):
        assert len(a) == len(b)
        for x, z in zip(a, b):
            _same(x, z)
    else:
        np.testing.assert_allclose(a, b, atol=1e-12)


@pytest.mark.parametrize("name", NAMES)
def test_each_dtype_scores_like_pandas(name):
    polars, pandas, y = _tables()
    got = select_features_by_mutual_information(polars.select(name), y, encoding="label")
    expected = select_features_by_mutual_information(pandas[[name]], y, encoding="label")
    _same(got, expected)
    assert name == "noise" or got[0] > 0.02


@pytest.mark.parametrize("target_type", ["binary", "continuous"])
@pytest.mark.parametrize("encoding", ["label", "frequency"])
@pytest.mark.parametrize("function", list(FUNCTIONS))
def test_every_function_matches_pandas(function, encoding, target_type):
    polars, pandas, y = _tables()
    if target_type == "continuous":
        y = y + np.random.default_rng(1).standard_normal(len(y))
    kwargs = dict(encoding=encoding, target_type=target_type)
    got = FUNCTIONS[function](polars, pl.Series("y", y), **kwargs)
    _same(got, FUNCTIONS[function](pandas, pd.Series(y), **kwargs))


def test_numeric_dtypes_need_no_encoding():
    polars, pandas, y = _tables()
    numeric = NAMES[:-3]
    _same(
        select_features_by_mutual_information(polars.select(numeric), y),
        select_features_by_mutual_information(pandas[numeric], y),
    )
    with pytest.raises(ValueError, match=r"\['string', 'categorical', 'enum'\].*encoding"):
        select_features_by_mutual_information(polars, y)


def test_target_dtypes():
    polars, _, y = _tables()
    X = polars.select("float", "noise")
    expected = select_features_by_mutual_information(X, y)
    labels = pl.Series(np.where(y == 1, "yes", "no"))
    for target in (pl.Series(y == 1), labels, labels.cast(pl.Categorical), labels.cast(pl.Enum(["yes", "no"]))):
        _same(select_features_by_mutual_information(X, target), expected)
    number = np.random.default_rng(2).permutation(len(y)) + 1000 * y
    expected = select_features_by_mutual_information(X, number, target_type="continuous")
    for target in (pl.Series(number), pl.Series(number).cast(pl.Date), pl.Series(number).cast(pl.Datetime("us"))):
        _same(select_features_by_mutual_information(X, target, target_type="continuous"), expected)
    with pytest.raises(ValueError, match="missing"):
        select_features_by_mutual_information(X, pl.Series([None] + y.tolist()[1:]))


def test_all_null_and_wide_integer_columns():
    y = np.tile([0, 1], 50)
    columns = {"null": pl.Series([None] * 100)}
    if hasattr(pl, "Int128"):
        columns["wide"] = pl.Series([2**100 + int(v) for v in y], dtype=pl.Int128)
    scores = select_features_by_mutual_information(pl.DataFrame(columns), y)
    assert scores[0] == 0
    assert np.all(scores[1:] > 0.6)


def test_lazy_frames_and_nested_columns_are_rejected():
    polars, _, y = _tables()
    for call in (*FUNCTIONS.values(), lambda X, y: FastMISelector().fit(X, y)):
        with pytest.raises(TypeError, match=r"collect\(\)"):
            call(polars.lazy(), y)
    nested = pl.DataFrame({"pair": [[1, 2], [3, 4]]})
    with pytest.raises(TypeError, match="'pair'.*List"):
        select_features_by_mutual_information(nested, np.array([0, 1]))


def test_encode_features():
    polars, pandas, _ = _tables()
    names = ["int", "string", "enum"]
    got, encoders = encode_features(polars.select(names))
    expected, _ = encode_features(pandas[names])
    _same(got.astype(float), expected.astype(float))
    assert list(encoders) == ["string", "enum"]


@pytest.mark.parametrize("selector_cls", SELECTORS)
def test_selectors_keep_polars(selector_cls):
    polars, pandas, y = _tables()
    selector = selector_cls(k_features=3, encoding="label").fit(polars, pl.Series(y))
    reference = selector_cls(k_features=3, encoding="label").fit(pandas, y)
    assert selector.ranking_.tolist() == reference.ranking_.tolist()
    assert selector.feature_names_in_.tolist() == polars.columns
    names = selector.get_feature_names_out().tolist()
    out = selector.transform(polars)
    assert isinstance(out, pl.DataFrame)
    assert out.equals(polars.select(names))
    with pytest.raises(ValueError, match="same order"):
        selector.transform(polars[:, ::-1])
    with pytest.raises(ValueError, match="unseen at fit time"):
        selector.transform(polars.rename({"float": "other"}))
    # A selector fitted on one library transforms the other.
    assert reference.transform(polars).columns == names
    assert list(selector.transform(pandas).columns) == names


def test_set_output():
    polars, pandas, y = _tables()
    selector = FastMISelector(encoding="label").set_output(transform="pandas")
    out = selector.fit_transform(polars, y)
    names = selector.get_feature_names_out().tolist()
    assert isinstance(out, pd.DataFrame) and list(out.columns) == names
    assert out["noise"].dtype == "float64"
    for name in ("date", "datetime", "zoned", "duration"):
        assert ((out[name] == pandas[name]) | (out[name].isna() & pandas[name].isna())).all(), name
    assert out["id"].dtype == "Int64"

    import sklearn

    if tuple(int(v) for v in sklearn.__version__.split(".")[:2]) >= (1, 4):
        selector = FastMISelector(encoding="label").set_output(transform="polars")
        out = selector.fit_transform(polars, y)
        assert isinstance(out, pl.DataFrame) and out.columns == names
        numeric = pandas[["float", "noise"]]
        selector = FastMISelector().set_output(transform="polars")
        assert isinstance(selector.fit_transform(numeric, y), pl.DataFrame)


def test_polars_is_not_imported_for_other_input():
    code = (
        "import sys, numpy as np, pandas as pd, pymutualinfo as p\n"
        "X, y = pd.DataFrame({'a': np.arange(20.0)}), np.arange(20) // 10\n"
        "p.select_features_by_mutual_information(X, y)\n"
        "p.FastMISelector().fit(X, y).transform(X)\n"
        "assert 'polars' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
