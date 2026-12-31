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
            expected = ps._chi2_to_z(2 * (joint - a - b), np.array(df))
            assert synergy[i, j] == pytest.approx(float(expected), abs=1e-6)
            expected = min(
                float(ps._chi2_to_z(2 * (joint - a), np.array((cells - levels[i]) * 2))),
                float(ps._chi2_to_z(2 * (joint - b), np.array((cells - levels[j]) * 2))),
            )
            assert gain[i, j] == pytest.approx(expected, abs=1e-6)


def test_normal_scores_follow_the_chi_square_tail():
    from scipy.stats import chi2, norm

    for df in (3, 9, 27):
        for tail in (1e-2, 1e-5, 1e-8):
            z = ps._chi2_to_z(np.array(chi2.isf(tail, df)), np.array(df))
            # Exact near 1%, conservative further out (by a factor of up to 5 at 1e-8).
            assert tail * 0.95 < norm.sf(z) < 6 * tail


@pytest.mark.parametrize("accuracy, p", [(0.75, 300), (0.60, 300), (0.55, 1_000)])
def test_finds_noisy_xor(accuracy, p):
    rng = np.random.default_rng(1)
    X = rng.standard_normal((20_000, p))
    y = _noisy((X[:, 17] > 0) ^ (X[:, 240] > 0), accuracy, rng)
    found = search_feature_pairs(X, y, n_pairs=5, n_permutations=0)
    assert _top(found) == (17, 240)
    assert found.p_synergy[0] < 1e-6
    assert found.p_synergy[1:].min() > 0.01
    fast = search_feature_pairs(X, y, n_pairs=5, screen="sign", n_permutations=0)
    assert _top(fast) == (17, 240)
    assert fast.p_synergy[0] < 1e-6


def _patterns():
    rng = np.random.default_rng(2)
    n, p = 6_000, 80
    X = rng.standard_normal((n, p))
    a, b = X[:, 3], X[:, 50]
    yield "off-centre", X, _noisy((a > 0.7) ^ (b > -0.5), 0.65, rng), {}
    yield "product", X, a * b + 2 * rng.standard_normal(n), dict(target_type="continuous")
    counts = rng.integers(0, 10, (n, p))
    yield "integer", counts, _noisy((counts[:, 3] > 4) ^ (counts[:, 50] > 4), 0.65, rng), {}
    words = pd.DataFrame(np.array(["ash", "birch", "cedar", "elm", "fir"])[counts // 2])
    rule = words[3].isin(["ash", "cedar", "fir"]) ^ words[50].isin(["birch", "cedar"])
    yield "category", words, _noisy(rule.to_numpy(), 0.65, rng), dict(encoding="label")
    gaps = np.where(rng.random((n, p)) < 0.3, np.nan, X)
    rule = np.isnan(gaps[:, 3]) ^ np.isnan(gaps[:, 50])
    yield "missingness", gaps, _noisy(rule, 0.65, rng), {}
    rule = (a > 0) ^ (b > 0)
    three = np.where(rng.random(n) < 0.3, rule.astype(int), rng.integers(0, 3, n))
    yield "classes", X, three, dict(target_type="classification")


@pytest.mark.parametrize("name, X, y, options", list(_patterns()), ids=lambda v: v if isinstance(v, str) else "")
def test_finds_other_patterns(name, X, y, options):
    found = search_feature_pairs(X, y, n_pairs=3, **options)
    assert _top(found) == (3, 50)
    assert found.p_synergy[0] < 0.001 and found.p_gain[0] < 0.001
    assert found.p_synergy[1] > 0.01


def test_ring_is_joint_information_without_synergy():
    """In a noisy ring each column is informative alone, so the synergy is about 0."""
    rng = np.random.default_rng(3)
    X = rng.standard_normal((10_000, 60))
    y = _noisy(X[:, 4] ** 2 + X[:, 9] ** 2 > 2 * np.log(2), 0.65, rng)
    found = search_feature_pairs(X, y, rank_by="gain", n_pairs=3)
    assert _top(found) == (4, 9)
    row = found.iloc[0]
    assert row.p_gain < 1e-4
    assert row.mi_1 > 0.005 and row.mi_2 > 0.005
    assert row.joint_mi > 1.5 * max(row.mi_1, row.mi_2)
    assert abs(row.synergy) < 0.3 * row.joint_mi
    # Pairs of one informative and one noise column gain nothing.
    assert found.p_gain[1] > 0.01


@pytest.mark.parametrize("screen", ["table", "sign"])
def test_false_alarms_on_noise(screen):
    alarms = 0
    for seed in range(60):
        rng = np.random.default_rng(seed)
        X = rng.standard_normal((400, 40))
        X[:, :10] = rng.integers(0, 3, (400, 10))
        y = rng.integers(0, 2, 400)
        found = search_feature_pairs(X, y, screen=screen, n_pairs=1, random_state=seed)
        alarms += found.p_synergy[0] < 0.05
    assert alarms <= 8  # expected 3; P(more than 8) < 0.5% at a true rate of 5%


def test_scores_equal_pairwise_interaction_information():
    rng = np.random.default_rng(4)
    X = rng.standard_normal((2_000, 7))
    X[:, 2] = rng.integers(0, 90, 2_000)
    X[rng.random(2_000) < 0.1, 3] = np.nan
    y = _noisy((X[:, 0] > 0) ^ (X[:, 1] > 0), 0.8, rng)
    expected = pairwise_interaction_information(X, y)
    found = search_feature_pairs(X, y, n_pairs=100, n_permutations=0)
    assert len(found) == 21
    for row in found.itertuples():
        assert row.synergy == pytest.approx(expected[row.index_1, row.index_2], abs=1e-12)
        assert row.gain == pytest.approx(row.joint_mi - max(row.mi_1, row.mi_2), abs=1e-12)
    assert found.p_synergy.is_monotonic_increasing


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
        for screen in ("table", "sign"):
            found = search_feature_pairs(table, target, screen=screen)
            assert len(found) == 0 or found.p_synergy.min() > 0.05
            assert list(found.columns) == ps._RESULT_COLUMNS
    # A copy adds nothing to its original.
    twice = np.column_stack([X[:, 2], X[:, 2], rng.standard_normal(100)])
    found = search_feature_pairs(twice, (X[:, 2] > 0).astype(int), rank_by="gain")
    assert (0, 1) not in set(zip(found.index_1, found.index_2))


@pytest.mark.parametrize(
    "options, match",
    [
        ({"rank_by": "joint"}, "rank_by"),
        ({"screen": "fast"}, "screen"),
        ({"screen": "sign", "rank_by": "gain"}, "only supports"),
        ({"n_pairs": 0}, "n_pairs"),
        ({"n_levels": 1}, "n_levels"),
        ({"n_permutations": -1}, "n_permutations"),
        ({"n_permutations": 2.5}, "n_permutations"),
        ({"discrete_features": [9]}, "discrete_features"),
    ],
)
def test_invalid_options(options, match):
    X = np.random.default_rng(8).standard_normal((50, 3))
    with pytest.raises(ValueError, match=match):
        search_feature_pairs(X, X[:, 0] > 0, **options)
