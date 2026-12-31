"""The counting kernel and the batched corrections give the scores of a plain reference.

The reference below builds each contingency table with pandas and applies the textbook
formula of each correction, one pair at a time. The package counts many columns in one
``np.bincount`` call and derives the MI from ``sum(c log c)``, so the two add the same
terms in a different order. Scores (nats) must agree within ``TOLERANCE``.
"""

import itertools
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest

import pymutualinfo.mutual_information as mi
from pymutualinfo import (
    FastMISelector,
    pairwise_mutual_information,
    select_features_by_cmim,
    select_features_by_jmi,
    select_features_by_mrmr,
    select_features_by_mutual_information,
)
from pymutualinfo.utils import discretize_with_missing
from pymutualinfo._kernel import (
    CodeTable,
    Permutations,
    code_dtype,
    dense_codes,
    joint_stats,
)

#: Largest accepted difference between a score and the reference, in nats. Observed: 2e-14.
TOLERANCE = 1e-12

FAST = ("none", "miller_madow", "shuffle", "expected")


def _table(x, y):
    return pd.crosstab(np.asarray(x), np.asarray(y)).to_numpy().astype(float)


def _plugin(x, y):
    """``n`` times the plug-in MI."""
    t = _table(x, y)
    n = t.sum()
    expected = np.outer(t.sum(1), t.sum(0)) / n
    return float((t[t > 0] * np.log(t[t > 0] / expected[t > 0])).sum())


def reference(x, y, correction):
    """``n`` times the corrected MI of two code vectors; *y* is the permuted one."""
    t = _table(x, y)
    n = len(x)
    plugin = _plugin(x, y)
    rng = np.random.default_rng(0)
    occupied = np.count_nonzero(t)
    miller_madow = plugin - 0.5 * (occupied - t.shape[0] - t.shape[1] + 1)
    if correction == "none":
        return plugin
    if correction == "miller_madow":
        return miller_madow
    if correction == "shuffle":
        return plugin - _plugin(x, rng.permutation(y))
    assert correction == "expected"
    from sklearn.metrics.cluster import expected_mutual_information

    return plugin - n * expected_mutual_information(t.astype(np.int64), n)


def _codes(rng, n, p, max_levels):
    """Random code columns with dense codes; some sparse, some with one level."""
    columns, levels = [], []
    for j in range(p):
        k = int(rng.integers(1, max_levels + 1))
        codes = np.unique(rng.integers(0, k, n), return_inverse=True)[1].reshape(-1)
        columns.append(codes.astype(code_dtype(int(codes.max()) + 1)))
        levels.append(int(codes.max()) + 1)
    return CodeTable(columns, levels)


CASES = [(6, 5, 4), (200, 4, 200), (3000, 12, 12), (70000, 3, 9)]


@pytest.mark.parametrize("n, p, max_levels", CASES)
def test_joint_stats_equals_counting_each_table(n, p, max_levels):
    rng = np.random.default_rng(n + p)
    table = _codes(rng, n, p, max_levels)
    other = rng.integers(0, 7, n).astype(np.uint8)
    xlogx, occupied = joint_stats(table, np.arange(p)[::-1], other, 7)
    for position, j in enumerate(range(p - 1, -1, -1)):
        counts = _table(table.codes[:, j], other)
        counts = counts[counts > 0]
        assert occupied[position] == counts.size
        assert xlogx[position] == pytest.approx(float(counts @ np.log(counts)), rel=1e-13, abs=1e-12)


def test_joint_stats_counts_tables_that_are_too_large_to_hold():
    rng = np.random.default_rng(0)
    n = 5000
    table = CodeTable([np.arange(n, dtype=np.uint16), (np.arange(n) // 2).astype(np.uint16)], [n, n // 2])
    other = rng.permutation(n).astype(np.uint16)
    xlogx, occupied = joint_stats(table, np.arange(2), other, n)
    assert occupied.tolist() == [n, n] and np.all(xlogx == 0.0)


def test_threads_give_the_serial_statistics():
    rng = np.random.default_rng(1)
    table = _codes(rng, 500, 40, 30)
    other = rng.integers(0, 5, 500).astype(np.uint8)
    serial = joint_stats(table, np.arange(40), other, 5)
    with ThreadPoolExecutor(3) as executor:
        threaded = joint_stats(table, np.arange(40), other, 5, executor, 3)
    np.testing.assert_array_equal(serial[0], threaded[0])
    np.testing.assert_array_equal(serial[1], threaded[1])


def test_permutations_repeat_the_generator_sequence():
    codes = np.random.default_rng(2).integers(0, 9, 101)
    permutations = Permutations(101)
    rng = np.random.default_rng(0)
    for r in range(4):
        expected = rng.permutation(codes)
        np.testing.assert_array_equal(permutations.apply(codes, r), expected)
        # Permuting the other variable instead gives the same pairs of codes.
        other = np.arange(101)
        np.testing.assert_array_equal(
            np.sort(permutations.invert(other, r) * 100 + codes),
            np.sort(other * 100 + expected),
        )


def test_dense_codes_keep_the_order_of_the_codes():
    codes = np.array([7, 3, 3, 900, 7, 0])
    dense, k = dense_codes(codes, 1000)
    assert k == 4 and dense.tolist() == [2, 1, 1, 3, 2, 0]
    dense, k = dense_codes(codes * 10**9, 10**12)  # too many cells for a lookup table
    assert k == 4 and dense.tolist() == [2, 1, 1, 3, 2, 0]


@pytest.mark.parametrize("correction", FAST)
@pytest.mark.parametrize("n, p, max_levels", CASES[:3])
def test_batched_corrections_equal_the_reference(correction, n, p, max_levels):
    rng = np.random.default_rng(n * p)
    table = _codes(rng, n, p, max_levels)
    other = np.unique(rng.integers(0, 5, n), return_inverse=True)[1].reshape(-1).astype(np.uint8)
    n_other = int(other.max()) + 1
    columns = np.arange(p)
    for permute_columns in (False, True):
        got = mi._batch_mi(
            table, columns, other, n_other, correction, Permutations(n), permute_columns=permute_columns
        )
        for j in columns:
            x, y = (other, table.codes[:, j]) if permute_columns else (table.codes[:, j], other)
            expected = reference(x, y, correction)
            single = mi._mi_discrete(x, y, correction=correction)
            assert got[j] / n == pytest.approx(single / n, abs=TOLERANCE)
            # The exact expectation uses an expansion for well-filled cells.
            tolerance = 2e-3 / n if correction == "expected" else TOLERANCE
            assert single / n == pytest.approx(expected / n, abs=tolerance)


@pytest.mark.parametrize("correction", sorted(mi._TABLE_CORRECTIONS))
def test_table_corrections_go_pair_by_pair(correction):
    rng = np.random.default_rng(5)
    table = _codes(rng, 300, 6, 8)
    other = rng.integers(0, 4, 300).astype(np.uint8)
    got = mi._batch_mi(table, np.arange(6), other, 4, correction, Permutations(300))
    expected = [mi._mi_discrete(table.codes[:, j], other, correction=correction) for j in range(6)]
    np.testing.assert_array_equal(got, expected)


def _mixed_table(n, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 9))
    X[:, 1] = np.where(rng.random(n) < 0.5, 0.0, X[:, 1])
    X[:, 2] = rng.integers(0, 9, n)
    X[rng.random(n) < 0.1, 3] = np.nan
    X[:, 4] = rng.integers(0, max(3, n // 4), n)  # integers with many levels
    X[:, 5] = X[:, 2]  # a copy: exact ties
    X[:, 6] = 3.0  # constant
    y = X[:, 0] + X[:, 1] + X[:, 2] / 4 + rng.standard_normal(n)
    return X, y


def _reference_codes(X, y_codes, bin_kwargs):
    """Codes for the relevance (finer bins where they help) and for the pair terms."""
    views = mi._column_views(
        X, X, None, None, bin_kwargs, y_codes, factors=mi._resolve_factors(None, bin_kwargs, None)
    )

    def codes(view, j):
        labels = discretize_with_missing(X[:, j], **view)
        return np.unique(labels, return_inverse=True)[1].reshape(-1)

    first = [{key: v for key, v in view.items() if key != "refine"} for view in views]
    return [codes(v, j) for j, v in enumerate(views)], [codes(v, j) for j, v in enumerate(first)]


def _pairwise_reference(X, y_codes, bin_kwargs, correction):
    """Relevance and redundancy from one `_mi_discrete` call per pair, as before the kernel."""
    n, p = X.shape
    fine, first = _reference_codes(X, y_codes, bin_kwargs)
    target = y_codes.astype(np.int64)
    relevance = np.array([mi._mi_discrete(c, target, correction=correction) / n for c in fine])
    matrix = np.zeros((p, p))
    for i, j in itertools.combinations(range(p), 2):
        matrix[i, j] = matrix[j, i] = mi._mi_discrete(first[i], first[j], correction=correction) / n
    return relevance, matrix


#: Every correction with the default bins, every kind of binning rule with the default
#: correction: the two are independent steps.
OPTIONS = [(c, None, t) for c, t in zip(mi.BIAS_CORRECTIONS, itertools.cycle(["binary", "continuous"]))]
OPTIONS += [("expected", b, "continuous") for b in (None, "quantile", "fd", "uniform", "none")]


@pytest.mark.parametrize("correction, binning, target_type", OPTIONS)
def test_functions_equal_pair_by_pair_scores(correction, binning, target_type):
    n = 150
    X, y = _mixed_table(n)
    target = (y > 1).astype(int) if target_type == "binary" else y
    options = dict(target_type=target_type, binning=binning, bias_correction=correction)
    bin_kwargs, _ = mi._resolve_estimator_options(binning, None, correction)
    y_codes = mi._encode_target(np.asarray(target), target_type, bin_kwargs)
    relevance, redundancy = _pairwise_reference(X, y_codes, bin_kwargs, correction)

    scores = select_features_by_mutual_information(X, target, **options)
    np.testing.assert_allclose(scores, np.maximum(relevance, 0), rtol=0, atol=TOLERANCE)
    for n_jobs in (1, 3):
        _, rel, red = select_features_by_mrmr(X, target, return_scores=True, n_jobs=n_jobs, **options)
        np.testing.assert_allclose(rel, np.maximum(relevance, 0), rtol=0, atol=TOLERANCE)
        np.testing.assert_allclose(red, np.maximum(redundancy, 0), rtol=0, atol=TOLERANCE)


@pytest.mark.parametrize("binning", ["hybrid", "fd"])  # one-sort codes and the general path
def test_threads_give_the_same_scores(binning):
    X, y = _mixed_table(400, seed=3)
    options = dict(target_type="continuous", binning=binning)
    serial = select_features_by_mutual_information(X, y, **options)
    threaded = select_features_by_mutual_information(X, y, n_jobs=3, **options)
    np.testing.assert_array_equal(serial, threaded)
    np.testing.assert_array_equal(
        pairwise_mutual_information(X, binning=binning),
        pairwise_mutual_information(X, binning=binning, n_jobs=3),
    )


def _cmim_reference(X, y_codes, bin_kwargs, correction):
    """CMIM ranking from single `_mi_discrete` calls."""
    n, p = X.shape
    relevance, redundancy = _pairwise_reference(X, y_codes, bin_kwargs, correction)
    disc = _reference_codes(X, y_codes, bin_kwargs)[1]
    selected, remaining, score = [], list(range(p)), relevance.copy()
    while remaining:
        if selected:
            s = selected[-1]
            joint = np.unique(np.column_stack([y_codes, disc[s]]), axis=0, return_inverse=True)[1].reshape(-1)
            for j in remaining:
                value = mi._mi_discrete(disc[j], joint, correction=correction) / n - redundancy[j, s]
                score[j] = value if len(selected) == 1 else min(score[j], value)
        # Conditional MI is never negative; the relevance decides between equal scores.
        now = np.maximum(score, 0) if selected else score
        best = remaining[mi._first_best(now[remaining], ties=relevance[remaining])]
        selected.append(best)
        remaining.remove(best)
    return selected


def _jmi_reference(X, y_codes, bin_kwargs, correction):
    """JMI ranking and scores from single `_mi_discrete` calls."""
    n, p = X.shape
    relevance, _ = _pairwise_reference(X, y_codes, bin_kwargs, correction)
    disc = _reference_codes(X, y_codes, bin_kwargs)[1]
    alone = [mi._mi_discrete(c, y_codes, correction=correction) / n for c in disc]
    selected, remaining, score = [], list(range(p)), relevance.copy()
    while remaining:
        best = remaining[mi._first_best(score[remaining])]
        selected.append(best)
        remaining.remove(best)
        for j in remaining:
            i, k = sorted((j, best))
            pair = np.unique(np.column_stack([disc[i], disc[k]]), axis=0, return_inverse=True)[1].reshape(-1)
            joint = mi._mi_discrete(pair, y_codes, correction=correction) / n
            score[j] += max(joint, alone[j], alone[best])  # a pair knows what each column knows
    return selected, score


@pytest.mark.parametrize(
    "correction, target_type, n",
    [("expected", "continuous", 300)]
    + [(c, t, 40) for c, t in zip(mi.BIAS_CORRECTIONS, itertools.cycle(["binary", "continuous"]))],
)
def test_cmim_and_jmi_equal_pair_by_pair_rankings(correction, target_type, n):
    X, y = _mixed_table(n, seed=n)
    target = (y > 1).astype(int) if target_type == "binary" else y
    options = dict(target_type=target_type, bias_correction=correction)
    bin_kwargs, _ = mi._resolve_estimator_options(None, None, correction)
    y_codes = mi._encode_target(np.asarray(target), target_type, bin_kwargs)

    expected = _cmim_reference(X, y_codes, bin_kwargs, correction)
    for n_jobs in (1, 3):
        assert select_features_by_cmim(X, target, n_jobs=n_jobs, **options).tolist() == expected

    expected, expected_scores = _jmi_reference(X, y_codes, bin_kwargs, correction)
    for n_jobs in (1, 3):
        ranking, scores = select_features_by_jmi(X, target, return_scores=True, n_jobs=n_jobs, **options)
        assert ranking.tolist() == expected
        np.testing.assert_allclose(scores, expected_scores, rtol=0, atol=10 * TOLERANCE)


def test_selector_treats_scores_within_the_tolerance_as_tied():
    rng = np.random.default_rng(9)
    a = rng.integers(0, 3, 60)
    X = np.column_stack([a, rng.integers(0, 3, 60), a, 2 - a])  # three copies up to relabelling
    y = (a > 0).astype(int)
    selector = FastMISelector(target_type="binary").fit(X, y)
    assert selector.ranking_.tolist() == [0, 2, 3, 1]
