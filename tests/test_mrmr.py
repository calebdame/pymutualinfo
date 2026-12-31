"""The greedy mRMR order and its rule for ties."""

from fractions import Fraction

import numpy as np
import pytest

from pymutualinfo.mutual_information import _mrmr_order


def _mrmr_reference(relevance, redundancy):
    """The greedy loop written out; exact for ``fractions.Fraction`` input."""
    selected, remaining = [], list(range(len(relevance)))
    while remaining:
        scores = [
            relevance[i] - (sum(redundancy[i][s] for s in selected) / len(selected) if selected else 0)
            for i in remaining
        ]
        best = remaining[scores.index(max(scores))]  # the first of the best
        selected.append(best)
        remaining.remove(best)
    return selected


def _random_scores(rng, p):
    redundancy = rng.random((p, p))
    return rng.random(p), (redundancy + redundancy.T) / 2


@pytest.mark.parametrize("p", [1, 3, 12, 60])
def test_mrmr_order_equals_the_written_out_loop(p):
    rng = np.random.default_rng(p)
    for _ in range(5):
        relevance, redundancy = _random_scores(rng, p)
        # Duplicated columns give exactly tied scores.
        copy = rng.integers(0, p, p)
        for rel, red in (
            (relevance, redundancy),
            (relevance[copy], redundancy[copy][:, copy]),
        ):
            assert _mrmr_order(rel, red).tolist() == _mrmr_reference(rel.tolist(), red.tolist())


@pytest.mark.parametrize("denominator", [8, 10])
def test_mrmr_ties_go_to_the_first_column(denominator):
    """Tenths are not exact in floating point: rounding must not decide between tied columns."""
    rng = np.random.default_rng(denominator)
    for _ in range(60):
        p = int(rng.choice([3, 5, 12]))
        relevance = rng.integers(0, 5, p)
        redundancy = rng.integers(0, 5, (p, p))
        redundancy = redundancy + redundancy.T
        exact = _mrmr_reference(
            [Fraction(int(v), denominator) for v in relevance],
            [[Fraction(int(v), 2 * denominator) for v in row] for row in redundancy],
        )
        got = _mrmr_order(relevance / denominator, redundancy / (2 * denominator))
        assert got.tolist() == exact
