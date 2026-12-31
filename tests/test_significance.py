"""P-values per feature: exact moments, false-alarm rates, power and input handling."""

from itertools import permutations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from pymutualinfo import mutual_information_test, select_features_by_mutual_information
from pymutualinfo import significance as sig


def pearson(x, y):
    table = np.zeros((x.max() + 1, y.max() + 1))
    np.add.at(table, (x, y), 1)
    expected = table.sum(1, keepdims=True) * table.sum(0, keepdims=True) / x.size
    return float(((table - expected) ** 2 / expected).sum())


@pytest.mark.parametrize(
    "x, y",
    [
        ([0, 0, 0, 1, 1, 2, 2], [0, 0, 0, 0, 1, 1, 1]),
        ([0, 0, 0, 0, 0, 1, 2], [0, 0, 1, 1, 2, 2, 2]),
        ([0, 0, 0, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0, 1]),
    ],
)
def test_moments_match_all_permutations(x, y):
    x, y = np.array(x), np.array(y)
    values = np.array([pearson(x, y[list(p)]) for p in permutations(range(x.size))])
    mean = values.mean()
    expected = [mean, ((values - mean) ** 2).mean(), ((values - mean) ** 3).mean()]
    np.testing.assert_allclose(
        sig._cumulants(np.bincount(x), np.bincount(y)), expected, rtol=1e-9, atol=1e-9
    )


def test_two_by_two_tables_are_exact():
    for table in ([[30, 20], [10, 40]], [[3, 1], [2, 44]], [[700, 650], [655, 645]]):
        table = np.array(table)
        n, r, c = table.sum(), table[0].sum(), table[:, 0].sum()
        k = np.arange(max(0, r + c - n), min(r, c) + 1)
        far = np.abs(k - r * c / n) >= abs(table[0, 0] - r * c / n) - 1e-9
        expected = stats.hypergeom.pmf(k[far], n, r, c).sum()
        statistic = stats.chi2_contingency(table, correction=False)[0]
        got = sig._exact_2x2(statistic, table.sum(1), table.sum(0))
        assert got == pytest.approx(expected, rel=1e-8)


def test_statistic_and_margins():
    rng = np.random.default_rng(8)
    y = rng.integers(0, 3, 200)
    for x in (rng.integers(0, 7, 200), rng.integers(0, 10**5, 200)):  # dense, sparse
        x = np.unique(x, return_inverse=True)[1] * 2  # with unused levels
        statistic, rows, cols = sig._pearson(x, y)
        assert statistic == pytest.approx(pearson(x // 2, y))
        assert rows.sum() == cols.sum() == 200 and rows.min() > 0
    big = np.arange(3000)
    assert sig._pearson(big, big % 50)[0] == pytest.approx(3000 * 49)


@pytest.mark.parametrize(
    "rows, cols",
    [
        ([50, 30, 15, 5], [60, 30, 10]),  # drawn cell by cell
        ([1] * 60 + [40], [50, 30, 20]),  # drawn by shuffling
    ],
)
def test_random_tables_have_the_exact_moments(rows, cols):
    rows, cols = np.array(rows), np.array(cols)
    drawn = sig._draw_statistics(rows, cols, 40_000, np.random.default_rng(0))
    mean, variance, third = sig._cumulants(rows, cols)
    assert drawn.mean() == pytest.approx(mean, abs=5 * np.sqrt(variance / drawn.size))
    assert drawn.var() == pytest.approx(variance, rel=0.05)
    assert stats.skew(drawn) == pytest.approx(third / variance**1.5, abs=0.12)


def test_gamma_tail_and_critical_value_are_inverse():
    for skewness in (-0.4, 0.0, 0.02, 0.5, 3.0):
        z = sig._critical_value(skewness, 1e-5)
        assert sig._gamma_tail(z, skewness) == pytest.approx(1e-5, rel=1e-6)
    x = np.array([5.0, 20.0, 80.0])
    for value in x:  # chi-square with 4 degrees of freedom is a member of the family
        got = sig._gamma_tail((value - 4) / np.sqrt(8), np.sqrt(8 / 4))
        assert got == pytest.approx(stats.chi2.sf(value, 4), rel=1e-6)


def test_far_tail_matches_permutations():
    # Uneven classes and levels: chi-square p-values are off by a factor of 3 and more here.
    rng = np.random.default_rng(3)
    rows = np.bincount(np.minimum(rng.zipf(1.8, 1000), 40))[1:]
    cols = np.array([600, 250, 120, 30])
    rows = rows[rows > 0]
    mean, variance, third = sig._cumulants(rows, cols)
    drawn = np.concatenate([sig._draw_statistics(rows, cols, 20_000, rng) for _ in range(5)])
    z = (drawn - mean) / np.sqrt(variance)
    for level in (0.05, 0.01, 0.001):
        critical = sig._critical_value(third / variance**1.5, level)
        share = (z >= critical).mean()
        assert share < 1.5 * level + 4 * np.sqrt(level / drawn.size)


def test_rare_rows_use_permutations():
    cases = [
        # Three rows of one level and ten of one class: if they meet, the statistic explodes.
        ([399, 298, 300, 3], [890, 100, 10], False),
        ([400, 300, 300], [500, 300, 200], True),
        ([400, 300, 300], [996, 4], False),  # a handful of possible values
        ([2] * 250 + [500], [500, 500], True),  # sparse, but no cell decides
    ]
    for rows, cols, smooth in cases:
        rows, cols = np.array(rows), np.array(cols)
        mean, variance, third = sig._cumulants(rows, cols)
        assert sig._tail_is_smooth(rows, cols, np.sqrt(variance), third / variance**1.5) is smooth


def test_rare_rows_that_meet_by_chance_get_the_permutation_p_value():
    rng = np.random.default_rng(6)
    x = rng.normal(size=1000)
    x[:3] = np.nan
    y = (np.arange(1000) % 100 == 1).astype(int)  # ten rows, one of them among the three
    options = dict(refine_factors=(), n_permutations=20_000)
    auto, permuted, analytic = (
        mutual_information_test(x[:, None], y, method=method, **options).p_value[0]
        for method in ("auto", "permutation", "analytic")
    )
    assert auto == permuted
    assert not np.isclose(auto, analytic, rtol=0.05)


def noise_columns(kind, n, p, rng):
    if kind == "float":
        return rng.normal(size=(n, p))
    if kind == "missing":
        return np.where(rng.random((n, p)) < 0.03, np.nan, rng.normal(size=(n, p)))
    if kind == "uniform integers":
        return rng.integers(0, 200, (n, p))
    if kind == "Zipf integers":
        return np.minimum(rng.zipf(1.8, (n, p)), 10**6)
    if kind == "lognormal integers":
        return np.round(rng.lognormal(0, 1, (n, p)) * 20)
    if kind == "bell-shaped integers":
        return np.round(rng.normal(0, 30, (n, p)))
    return np.char.add("s", np.minimum(rng.zipf(1.8, (n, p)), 300).astype(str))


KINDS = (
    "float", "missing", "uniform integers", "Zipf integers", "lognormal integers",
    "bell-shaped integers", "strings",
)  # fmt: skip


@pytest.mark.parametrize("target", ["balanced", "rare", "classes", "continuous"])
def test_false_alarms_stay_at_the_level(target):
    # A quick check; research/run_significance.py uses millions of columns.
    rng = np.random.default_rng(11)
    p_values = []
    for n in (120, 600):
        y = {
            "balanced": lambda: rng.integers(0, 2, n),
            "rare": lambda: (np.arange(n) < 0.04 * n).astype(int),
            "classes": lambda: rng.choice(5, n, p=[0.6, 0.2, 0.1, 0.07, 0.03]),
            "continuous": lambda: rng.lognormal(0, 2, n),
        }[target]()
        for kind in KINDS:
            X = pd.DataFrame(noise_columns(kind, n, 20, rng))
            table = mutual_information_test(
                X,
                y,
                target_type="continuous" if target == "continuous" else "classification",
                encoding="label",
                n_permutations=500,
            )
            p_values.append(table["p_value"].to_numpy())
    p_values = np.concatenate(p_values)
    for level in (0.05, 0.01):
        # One binomial tail probability of 1e-4 per check.
        assert (p_values <= level).sum() <= stats.binom.isf(1e-4, p_values.size, level)


def test_choice_between_bins_and_categories_is_paid_for():
    rng = np.random.default_rng(5)
    n = 2000
    codes = rng.permutation(100)
    level = rng.integers(0, 100, n)
    amount = np.round(rng.lognormal(0, 1, n) * 50)
    y = rng.random(n) < 0.5 + 0.2 * np.where(level < 50, 1, -1)
    z = rng.random(n) < 0.5 + 0.2 * np.where(amount > np.median(amount), 1, -1)
    X = pd.DataFrame({"code": codes[level], "amount": amount, "noise": rng.integers(0, 100, n)})
    by_code = mutual_information_test(X, y.astype(int)).set_index("feature").p_value
    assert by_code["code"] < 1e-10 and by_code["noise"] > 0.001
    by_amount = mutual_information_test(X, z.astype(int)).set_index("feature").p_value
    assert by_amount["amount"] < 1e-10 and by_amount["noise"] > 0.001
    # Bins only: one try instead of two.
    options = dict(refine_factors=())
    both = mutual_information_test(X, z.astype(int), **options).p_value[1]
    single = mutual_information_test(X, z.astype(int), discrete_features=False, **options).p_value[1]
    assert both == pytest.approx(2 * single, rel=1e-9)


def test_narrow_effects_are_found_in_finer_bins():
    rng = np.random.default_rng(9)
    x = rng.random((3000, 2))
    y = (rng.random(3000) < 0.5 + 0.35 * np.sin(16 * np.pi * x[:, 0])).astype(int)
    assert mutual_information_test(x, y).p_value[0] < 1e-10
    assert mutual_information_test(x, y, refine_alpha=0).p_value[0] > 1e-3


def test_scores_names_and_order():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(400, 4)), columns=list("abcd"))
    X["text"] = rng.choice(["u", "v", "w"], 400)
    X["constant"] = 1.0
    y = (X["b"] + rng.normal(size=400) > 0).astype(int)
    table = mutual_information_test(X, y, encoding="label")
    assert list(table.columns) == ["feature", "score", "p_value", "p_adjusted"]
    assert list(table["feature"]) == list(X.columns)
    np.testing.assert_array_equal(
        table["score"], select_features_by_mutual_information(X, y, encoding="label")
    )
    assert table["p_value"][1] < 1e-8
    assert table["p_value"][5] == 1.0
    assert table["p_value"].between(0, 1).all()
    assert (table["p_adjusted"] >= table["p_value"]).all()
    by_position = mutual_information_test(X[list("abcd")].to_numpy(), y)
    assert list(by_position["feature"]) == [0, 1, 2, 3]


def test_adjusted_p_values():
    p = np.array([0.01, 0.04, 0.03, 0.005])
    np.testing.assert_allclose(sig._adjust(p, "holm"), [0.03, 0.06, 0.06, 0.02])
    np.testing.assert_allclose(sig._adjust(p, "bh"), [0.02, 0.04, 0.04, 0.02])
    assert sig._adjust(np.array([]), "holm").size == 0


def test_methods_agree_and_threads_change_nothing():
    rng = np.random.default_rng(1)
    X = np.column_stack([rng.normal(size=(600, 6)), rng.integers(0, 90, (600, 6))])
    y = rng.choice(3, 600, p=[0.6, 0.3, 0.1])
    X[:, 0] += 0.12 * y
    options = dict(target_type="classification", n_permutations=5_000)
    analytic = mutual_information_test(X, y, method="analytic", **options).p_value
    permuted = mutual_information_test(X, y, method="permutation", **options)
    np.testing.assert_allclose(analytic, permuted.p_value, atol=0.08)
    threaded = mutual_information_test(X, y, method="permutation", n_jobs=3, **options)
    pd.testing.assert_frame_equal(permuted, threaded)


def test_permutation_p_value_has_a_floor():
    x = np.repeat([0.0, 1.0, 2.0], 100)
    y = np.repeat([0, 1, 2], 100)
    table = mutual_information_test(
        x[:, None], y, target_type="classification", method="permutation", n_permutations=999
    )
    assert table.p_value[0] == pytest.approx(1 / 1000)


def test_missing_values_can_be_the_signal():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 800)
    x = rng.normal(size=800)
    x[rng.random(800) < 0.05 + 0.2 * y] = np.nan
    assert mutual_information_test(x[:, None], y).p_value[0] < 1e-6


def test_polars_input():
    pl = pytest.importorskip("polars")
    rng = np.random.default_rng(4)
    X = pd.DataFrame(rng.normal(size=(300, 3)), columns=list("abc"))
    y = pd.Series(rng.integers(0, 2, 300))
    pd.testing.assert_frame_equal(
        mutual_information_test(X, y),
        mutual_information_test(
            pl.DataFrame({c: X[c].to_numpy() for c in X}), pl.Series(y.to_numpy())
        ),
    )


@pytest.mark.parametrize(
    "options, message",
    [
        (dict(adjust="bonferroni"), "adjust"),
        (dict(method="exact"), "method"),
        (dict(n_permutations=0), "n_permutations"),
        (dict(n_permutations=True), "n_permutations"),
    ],
)
def test_invalid_options(options, message):
    X, y = np.random.default_rng(0).normal(size=(50, 2)), np.arange(50) % 2
    with pytest.raises(ValueError, match=message):
        mutual_information_test(X, y, **options)
