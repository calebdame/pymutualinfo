"""The "accurate" bin-count rule for absolute MI values."""

from pymutualinfo.binning import resolve_n_bins


def test_accurate_rule_bin_counts():
    assert [resolve_n_bins(n, "accurate") for n in (500, 999, 1_000, 8_000)] == [8, 10, 20, 40]
