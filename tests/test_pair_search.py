"""search_feature_pairs: exact counts, planted patterns, false alarms and output."""

import numpy as np
import pandas as pd
import pytest

import pymutualinfo.pair_search as ps
from pymutualinfo import pairwise_interaction_information, search_feature_pairs
from pymutualinfo.mutual_information import _mi_discrete


def _noisy(rule, accuracy, rng):
    return (rule ^ (rng.random(len(rule)) > accuracy)).astype(int)


def _top(found):
    return int(found.index_1[0]), int(found.index_2[0])


def _codes(n=700, seed=0):
    rng = np.random.default_rng(seed)
    levels = np.array([4, 2, 5, 1, 9, 3])
    codes = np.column_stack([rng.integers(0, k, n) for k in levels]).astype(np.int16)
    codes[: levels.max()] = np.arange(levels.max())[:, None] % levels  # every level occurs
    return codes, levels, rng


def test_count_tables_match_brute_force():
    codes, levels, rng = _codes()
    targets = rng.integers(0, 3, (2, len(codes)))
    offsets = np.cumsum(levels) - levels
    a, b = slice(0, 4), slice(4, 6)
    for chunk_rows in (64, 10_000):
        tables = ps._class_tables(
            codes[:, a], levels[a], codes[:, b], levels[b], targets, 3, chunk_rows
        )
        assert tables.shape == (2, 2, 12, 12)
        for t in range(2):
            for c in range(2):
                for i in range(4):
                    for j in range(4, 6):
                        expected = np.zeros((levels[i], levels[j]), dtype=int)
                        rows = targets[t] == c
                        np.add.at(expected, (codes[rows, i], codes[rows, j]), 1)
                        oi, oj = offsets[i], offsets[j] - offsets[4]
                        got = tables[t, c, oi : oi + levels[i], oj : oj + levels[j]]
                        assert np.array_equal(got, expected)


@pytest.mark.parametrize("block_levels", [6, 1024])
def test_screening_scores_match_plug_in_mi(monkeypatch, block_levels):
    monkeypatch.setattr(ps, "_BLOCK_LEVELS", block_levels)
    codes, levels, rng = _codes()
    y = rng.integers(0, 3, len(codes))
    screen = ps._TableScreen(codes, levels, y, 3)

    def mi(x):
        return _mi_discrete(x, y, correction="none")

    p = len(levels)
    synergy, gain = np.full((p, p), np.nan), np.full((p, p), np.nan)
    for _, i, j, _, scores in screen.scan(y[None], lambda step: None):
        block = np.s_[i : i + scores["gain"].shape[0], j : j + scores["gain"].shape[1]]
        synergy[block], gain[block] = scores["synergy"], scores["gain"]
    for i in range(p):
        for j in range(i + 1, p):
            pair = codes[:, i].astype(int) * 100 + codes[:, j]
            joint, a, b, cells = mi(pair), mi(codes[:, i]), mi(codes[:, j]), len(np.unique(pair))
            df = (cells - levels[i] - levels[j] + 1) * 2
            expected = ps._evidence(2 * (joint - a - b), np.array(df))
            assert synergy[i, j] == pytest.approx(float(expected), abs=1e-6)
            expected = min(
                float(ps._evidence(2 * (joint - a), np.array((cells - levels[i]) * 2))),
                float(ps._evidence(2 * (joint - b), np.array((cells - levels[j]) * 2))),
            )
            assert gain[i, j] == pytest.approx(expected, abs=1e-6)


def test_evidence_is_the_chi_square_tail():
    from scipy.stats import chi2

    x = np.array([0.0, 0.7, 12.34, 59.99, 63.1, 400.0])
    for df in (1, 4, 16, 90):
        np.testing.assert_allclose(ps._evidence(x, np.array(df)), -chi2.logsf(x, df), atol=2e-3)
    far = ps._evidence(np.array([1100.0, 5000.0]), np.array(4))
    assert np.isfinite(far).all() and far[1] > far[0]
    assert ps._evidence(np.array([5.0]), np.array([0]))[0] == -np.inf


def test_finds_noisy_xor():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((10_000, 300))
    y = _noisy((X[:, 17] > 0) ^ (X[:, 24] > 0), 0.58, rng)
    found = search_feature_pairs(X, y, n_pairs=5, n_permutations=0)
    assert _top(found) == (17, 24)
    assert found.kind[0] == "only together"
    assert found.p_value[0] < 1e-6 < 0.01 < found.p_value[1:].min()


def _patterns():
    rng = np.random.default_rng(2)
    n, p = 6_000, 60
    X = rng.standard_normal((n, p))
    a, b = X[:, 3], X[:, 50]
    yield "off-centre", X, _noisy((a > 0.7) ^ (b > -0.5), 0.65, rng), {}
    yield "product", X, a * b + 2 * rng.standard_normal(n), dict(target_type="continuous")
    counts = rng.integers(0, 10, (n, p))
    words = pd.DataFrame(np.array(["ash", "birch", "cedar", "elm", "fir"])[counts // 2])
    rule = words[3].isin(["ash", "cedar", "fir"]) ^ words[50].isin(["birch", "cedar"])
    yield "category", words, _noisy(rule.to_numpy(), 0.65, rng), dict(encoding="label")
    gaps = np.where(rng.random((n, p)) < 0.3, np.nan, 1.0)  # nothing but missingness
    rule = np.isnan(gaps[:, 3]) ^ np.isnan(gaps[:, 50])
    yield "missingness", gaps, _noisy(rule, 0.65, rng), {}
    three = np.where(rng.random(n) < 0.3, ((a > 0) ^ (b > 0)).astype(int), rng.integers(0, 3, n))
    yield "classes", X, three, dict(target_type="classification")


@pytest.mark.parametrize(
    "name, X, y, options", list(_patterns()), ids=lambda v: v if isinstance(v, str) else ""
)
def test_finds_other_patterns(name, X, y, options):
    found = search_feature_pairs(X, y, n_pairs=3, n_permutations=5, **options)
    assert _top(found) == (3, 50)
    assert found.p_value[0] < 0.001 and found.kind[0] == "only together"
    assert found.p_value[1] > 0.01


def test_labels_and_quota_per_kind():
    """A noisy ring: each column is informative alone, and the synergy is about 0."""
    rng = np.random.default_rng(3)
    X = rng.standard_normal((10_000, 40))
    ring = _noisy(X[:, 4] ** 2 + X[:, 9] ** 2 > 2 * np.log(2), 0.65, rng)
    found = search_feature_pairs(X, ring, n_pairs=3)
    row = found.iloc[0]
    assert _top(found) == (4, 9) and row.kind == "better together" and row.p_value < 1e-4
    assert row.joint_mi > 1.5 * max(row.mi_1, row.mi_2)
    assert found.p_value[1] > 0.01  # one informative and one noise column gain nothing
    # Six main effects make 15 pairs that are better together; an XOR still gets its place.
    y = X[:, :6].sum(axis=1) + 1.5 * np.sign(X[:, 20] * X[:, 30]) + rng.standard_normal(10_000)
    found = search_feature_pairs(X, y, target_type="continuous", n_pairs=2, n_permutations=0)
    assert found.kind.value_counts().max() == 2
    xor = found[(found.index_1 == 20) & (found.index_2 == 30)]
    assert len(xor) == 1 and xor.kind.iloc[0] == "only together"


def test_label_needs_more_than_half_of_the_joint_information():
    """Two main effects and an interaction with about a third of the joint MI."""
    rng = np.random.default_rng(11)
    X = rng.standard_normal((20_000, 5))
    a, b = np.sign(X[:, 1]), np.sign(X[:, 3])
    y = (a + b + 1.0 * a * b + rng.logistic(size=len(X)) > 0).astype(int)
    row = search_feature_pairs(X, y, n_pairs=1, n_permutations=0).iloc[0]
    assert (row.index_1, row.index_2) == (1, 3)
    assert 0.27 < row.synergy / row.joint_mi < 0.47
    assert row.kind == "better together"


def test_too_many_classes_raise():
    rng = np.random.default_rng(12)
    X = rng.standard_normal((500, 3))
    y = np.arange(500) % 101
    with pytest.raises(ValueError, match="101 classes.*target_type='continuous'"):
        search_feature_pairs(X, y, target_type="classification")
    search_feature_pairs(X, y, target_type="continuous", n_permutations=0)
    search_feature_pairs(X, y % 100, target_type="classification", n_permutations=0)


def test_several_grids_find_what_one_grid_misses():
    rng = np.random.default_rng(4)
    X = rng.random((5_000, 40))
    thirds = (np.floor(3 * X[:, 0]) + np.floor(3 * X[:, 1])) % 2 > 0
    y = _noisy(thirds, 0.62, rng)
    assert search_feature_pairs(X, y, n_levels=2).p_value[0] > 0.01
    found = search_feature_pairs(X, y, n_levels=(2, 3))
    assert _top(found) == (0, 1) and found.p_value[0] < 1e-4


def test_false_alarms_on_noise():
    alarms = 0
    for seed in range(40):
        rng = np.random.default_rng(seed)
        X = rng.standard_normal((400, 30))
        X[:, :10] = np.round(20 * rng.lognormal(size=(400, 10)))
        found = search_feature_pairs(X, rng.integers(0, 2, 400), n_pairs=1, random_state=seed)
        alarms += found.p_value.min() < 0.05
    assert alarms <= 6  # expected 2; P(more than 6) < 0.5% at a true rate of 5%


def test_scores_equal_pairwise_interaction_information():
    rng = np.random.default_rng(4)
    X = rng.standard_normal((2_000, 7))
    X[:, 2] = rng.integers(0, 90, 2_000)
    X[rng.random(2_000) < 0.1, 3] = np.nan
    y = _noisy((X[:, 0] > 0) ^ (X[:, 1] > 0), 0.8, rng)
    expected = pairwise_interaction_information(X, y)
    found = search_feature_pairs(X, y, n_pairs=100, n_permutations=0)
    assert len(found) == 21 and found.p_value.is_monotonic_increasing
    for row in found.itertuples():
        assert row.synergy == pytest.approx(expected[row.index_1, row.index_2], abs=1e-12)
        assert row.gain == pytest.approx(row.joint_mi - max(row.mi_1, row.mi_2), abs=1e-12)


def test_names_blocks_and_determinism(monkeypatch):
    rng = np.random.default_rng(5)
    X = pd.DataFrame(rng.standard_normal((900, 12)), columns=[f"c{i}" for i in range(12)])
    y = pd.Series(_noisy((X.c2 > 0).to_numpy() ^ (X.c8 > 0).to_numpy(), 0.8, rng))
    found = search_feature_pairs(X, y)
    assert (found.feature_1[0], found.feature_2[0]) == ("c2", "c8")
    assert list(found.columns) == ps._RESULT_COLUMNS
    pd.testing.assert_frame_equal(found, search_feature_pairs(X, y))
    monkeypatch.setattr(ps, "_BLOCK_LEVELS", 10)
    monkeypatch.setattr(ps, "_CHUNK_ROWS", 128)
    monkeypatch.setattr(ps, "_MAX_TABLES", 6)
    pd.testing.assert_frame_equal(found, search_feature_pairs(X, y))


def test_polars_input():
    pl = pytest.importorskip("polars")
    rng = np.random.default_rng(6)
    X = pd.DataFrame({"a": rng.integers(0, 2, 800), "b": rng.standard_normal(800)})
    X["w"] = np.where(rng.random(800) < 0.5, "x", "y")
    y = _noisy((X.a == 1).to_numpy() ^ (X.w == "x").to_numpy(), 0.8, rng)
    expected = search_feature_pairs(X, y, encoding="label")
    got = search_feature_pairs(pl.DataFrame(X.to_dict("list")), pl.Series(y), encoding="label")
    pd.testing.assert_frame_equal(got, expected)
    assert (got.feature_1[0], got.feature_2[0]) == ("a", "w")


def test_degenerate_tables():
    rng = np.random.default_rng(7)
    y = rng.integers(0, 2, 100)
    X = np.column_stack([np.ones(100), np.full(100, np.nan), rng.standard_normal(100)])
    for table, target in ((X, y), (X[:, :1], y), (X, np.zeros(100))):
        found = search_feature_pairs(table, target)
        assert len(found) == 0 or found.p_value.min() > 0.05
        assert list(found.columns) == ps._RESULT_COLUMNS
    # A copy adds nothing to its original.
    twice = np.column_stack([X[:, 2], X[:, 2], rng.standard_normal(100)])
    found = search_feature_pairs(twice, (X[:, 2] > 0).astype(int))
    assert found.p_value.min() > 0.05


@pytest.mark.parametrize(
    "options, match",
    [
        ({"n_pairs": 0}, "n_pairs"),
        ({"n_levels": ()}, "n_levels"),
        ({"n_levels": (2, 3.5)}, "n_levels"),
        ({"max_category_levels": 1}, "max_category_levels"),
        ({"n_permutations": 2.5}, "n_permutations"),
        ({"discrete_features": [9]}, "discrete_features"),
    ],
)
def test_invalid_options(options, match):
    X = np.random.default_rng(8).standard_normal((50, 3))
    with pytest.raises(ValueError, match=match):
        search_feature_pairs(X, X[:, 0] > 0, **options)
