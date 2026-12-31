"""Candidate replacements for tuned constants of the estimator (see run_constants.py)."""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln
from scipy.stats import gamma

from pymutualinfo.binning import equal_frequency_codes

# ---------------------------------------------------------------------------
# Exact expectation of n * MI under permutations of one variable
# ---------------------------------------------------------------------------


def _central_moments(a, b, n):
    """Mean and central moments 2 to 4 of Hypergeometric(n, a, b)."""
    p, q = a / n, 1 - a / n
    mean = b * p
    var = mean * q * (n - b) / (n - 1)
    third = var * (1 - 2 * p) * (n - 2 * b) / (n - 2)
    # Excess kurtosis of the hypergeometric distribution.
    num = (n - 1) * n**2 * (n * (n + 1) - 6 * a * (n - a) - 6 * b * (n - b)) + 6 * b * a * (
        n - a) * (n - b) * (5 * n - 6)
    den = b * a * (n - a) * (n - b) * (n - 2) * (n - 3)
    with np.errstate(divide="ignore", invalid="ignore"):
        excess = np.where(den > 0, num / np.where(den > 0, den, 1), 0.0)
    return mean, var, third, var**2 * (3 + excess)


def expansion(a, b, n):
    """Fourth-order Taylor approximation of ``E[N log N]``."""
    mean, var, third, fourth = _central_moments(a, b, n)
    return mean * np.log(mean) + var / (2 * mean) - third / (6 * mean**2) + fourth / (12 * mean**3)


def exact(a, b, n, width=9.0):
    """``E[N log N]`` by summing the hypergeometric distribution within *width* sd."""
    mean, var, _, _ = _central_moments(a, b, n)
    reach = width * np.sqrt(var) + width
    lo = np.maximum(np.maximum(0, a + b - n), np.floor(mean - reach))
    hi = np.minimum(np.minimum(a, b), np.ceil(mean + reach))
    size = int((hi - lo).max()) + 1
    k = lo[:, None] + np.arange(size)
    valid = k <= hi[:, None]
    k = np.where(valid, k, lo[:, None])
    a_, b_ = a[:, None], b[:, None]
    log_p = (gammaln(a_ + 1) - gammaln(k + 1) - gammaln(a_ - k + 1)
             + gammaln(n - a_ + 1) - gammaln(b_ - k + 1) - gammaln(n - a_ - b_ + k + 1)
             + gammaln(b_ + 1) + gammaln(n - b_ + 1) - gammaln(n + 1))
    return np.sum(np.where(valid, np.exp(log_p) * k * np.log(np.maximum(k, 1)), 0.0), axis=1)


def expected_nmi(margin_a, margin_b, n, switch=25.0):
    """Expected ``n * MI`` (plug-in) over all permutations; only distinct margins are summed."""
    ua, ca = np.unique(margin_a, return_counts=True)
    ub, cb = np.unique(margin_b, return_counts=True)
    a, b = (m.ravel().astype(float) for m in np.meshgrid(ua, ub, indexing="ij"))
    weight = np.outer(ca, cb).ravel()
    values = np.empty(a.size)
    large = a * b / n >= switch
    if n < 8:
        large[:] = False
    if large.any():
        values[large] = expansion(a[large], b[large], n)
    small = np.flatnonzero(~large)
    # Group by the length of the sum.
    order = small[np.argsort(a[small] * b[small])]
    for part in np.array_split(order, max(1, order.size // 512)):
        if part.size:
            values[part] = exact(a[part], b[part], n)
    xlogx = lambda m: float(np.sum(m * np.log(m)))  # noqa: E731
    return float(weight @ values) - xlogx(margin_a) - xlogx(margin_b) + n * np.log(n)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def _codes(x):
    return np.unique(x, return_inverse=True)[1].reshape(-1)


def table(x, y):
    """Occupied cells: rows, columns, counts; and the two margins."""
    kx, ky = int(x.max()) + 1, int(y.max()) + 1
    cells, counts = np.unique(x.astype(np.int64) * ky + y, return_counts=True)
    return cells // ky, cells % ky, counts, np.bincount(x, minlength=kx), np.bincount(y, minlength=ky)


def plugin(x, y):
    i, j, c, a, b = table(x, y)
    return float(np.sum(c * np.log(c * x.size / (a[i].astype(float) * b[j]))))


def corrected(x, y):
    """``n * MI`` minus its exact expectation under permutation."""
    i, j, c, a, b = table(x, y)
    value = np.sum(c * np.log(c * x.size / (a[i].astype(float) * b[j])))
    return float(value) - expected_nmi(a[a > 0], b[b > 0], x.size)


# ---------------------------------------------------------------------------
# Test: do the fine levels say more about y than the coarse bins that contain them?
# ---------------------------------------------------------------------------


def _pearson_moments(margin_a, margin_b):
    """Exact mean and variance of Pearson's statistic over permutations (fixed margins)."""
    a, b = margin_a[margin_a > 0].astype(float), margin_b[margin_b > 0].astype(float)
    n, r, c = a.sum(), a.size, b.size
    if r < 2 or c < 2 or n < 4:
        # n = 2, 3: the statistic hardly varies; treat it as uninformative.
        return None
    mean = n * (r - 1) * (c - 1) / (n - 1)
    v1, v2 = (r - 1) * (n - r) / (n - 1), (c - 1) * (n - c) / (n - 1)
    w1, w2 = (n * np.sum(1 / a) - r * r) / (n - 2), (n * np.sum(1 / b) - c * c) / (n - 2)
    variance = 2 * n / (n - 3) * (v1 - w1) * (v2 - w2) + n * n / (n - 1) * w1 * w2
    return mean, max(variance, 0.0)


def refinement_p(coarse, fine, y):
    """P-value for "given the coarse bin, the fine level says nothing about y"."""
    total = mean = variance = 0.0
    order = np.argsort(coarse, kind="stable")
    bounds = np.searchsorted(coarse[order], np.arange(int(coarse.max()) + 2))
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        rows = order[lo:hi]
        if rows.size < 4:
            continue
        i, j, c, a, b = table(_codes(fine[rows]), _codes(y[rows]))
        moments = _pearson_moments(a, b)
        if moments is None:
            continue
        total += rows.size * (np.sum(c * c / (a[i].astype(float) * b[j])) - 1.0)
        mean += moments[0]
        variance += moments[1]
    if variance <= 0:
        return 1.0
    return float(gamma.sf(total, mean * mean / variance, scale=variance / mean))


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------


def quantile_codes(x, k):
    return _codes(equal_frequency_codes(x, k, separate_point_masses=True))


BIN_RULES = {
    "half_cbrt": lambda n, ky: max(2, np.ceil(0.5 * n ** (1 / 3))),
    "cbrt": lambda n, ky: np.ceil(n ** (1 / 3)),
    "k=4": lambda n, ky: 4,
    "k=8": lambda n, ky: 8,
    "k=3": lambda n, ky: 3,
    "k=5": lambda n, ky: 5,
    "2cbrt": lambda n, ky: np.ceil(2 * n ** (1 / 3)),
    "accurate": lambda n, ky: np.ceil((1 if n < 1000 else 2) * n ** (1 / 3)),
}


def _balance(reference, power):
    """k that minimises ``(reference * k**-power)**2 + null variance``."""

    def rule(n, ky):
        k = np.arange(2, 513, dtype=float)
        ky_ = k if ky is None else ky
        return k[np.argmin((reference * k**-power) ** 2 + (k - 1) * (ky_ - 1) / (2.0 * n * n))]

    return rule


for _r in (0.01, 0.03, 0.1, 0.3):
    BIN_RULES[f"balance:{_r}"] = _balance(_r, 1.2)
for _c in (0.15, 0.2, 0.3):
    BIN_RULES[f"{_c}n^2/5"] = lambda n, ky, c=_c: max(2, np.ceil(c * n**0.4))


def score(X, y, target_type, *, bins="half_cbrt", correction="auto", integers="chi2:3",
          max_categories=32, alpha=0.01, adaptive=None, start=3, target_bins=None, only_test=False,
          refine=None, factors=None):
    """Bias-corrected MI of every column under one combination of rules.

    *integers*: ``"chi2:c"`` (current rule), ``"test"`` (refinement test at *alpha*),
    ``"binned"``. *adaptive*: error rate for doubling the bins of a column while the
    finer bins are informative, starting from *start* bins. *target_bins*: rule for a
    continuous target if it differs from *bins*.
    """
    from .legacy import legacy_mi, null_spread

    n = len(y)
    if target_type == "continuous":
        ky = None
        k = int(BIN_RULES[bins](n, None))
        dy = quantile_codes(np.asarray(y, float), int(BIN_RULES[target_bins or bins](n, None)))
    else:
        dy = _codes(y)
        ky = int(dy.max()) + 1
        k = int(BIN_RULES[bins](n, ky))

    def estimate(codes):
        if correction == "exact":
            return corrected(codes, dy)
        return legacy_mi(codes, dy, correction)

    out = np.empty(X.shape[1])
    for j in range(X.shape[1]):
        x = X[:, j]
        missing = np.isnan(x)
        seen = x[~missing]
        uniq = np.unique(seen)

        def full(codes):
            if not missing.any():
                return codes
            result = np.empty(n, dtype=np.int64)
            result[~missing], result[missing] = codes, (codes.max() + 1 if codes.size else 0)
            return result

        is_integer = np.array_equal(uniq, np.round(uniq))
        if uniq.size + missing.any() < 2:
            out[j] = 0.0
            continue
        if is_integer and uniq.size <= max(max_categories, 1):
            out[j] = estimate(full(_codes(seen)))
            continue
        if adaptive is None:
            codes = quantile_codes(seen, k)
        else:
            codes, m = quantile_codes(seen, start), start
            while 2 * m <= min(uniq.size, seen.size // 2):
                finer = quantile_codes(seen, 2 * m)
                joint = _codes(codes * (int(finer.max()) + 1) + finer)
                if refinement_p(codes, joint, dy[~missing]) > adaptive:
                    break
                codes, m = joint, 2 * m
        value = estimate(full(codes))
        if refine is not None:
            # Finer bins, nested in the first ones: the strongest corrected estimate among
            # those that are informative within the first bins, with the error rate
            # shared between the levels tried.
            counts = [k * f for f in (factors or 2 ** np.arange(1, 20)) if k * f < uniq.size]
            best = codes
            for m in counts:
                finer = quantile_codes(seen, int(m))
                finer = _codes(codes * (int(finer.max()) + 1) + finer)
                if refinement_p(codes, finer, dy[~missing]) <= refine / len(counts):
                    other = estimate(full(finer))
                    if other > value:
                        value, best = other, finer
            codes = best
        if is_integer and integers != "binned" and uniq.size > codes.max() + 1:
            raw = _codes(seen)
            if integers == "test":
                if refinement_p(codes, raw, dy[~missing]) <= alpha:
                    # Real extra information can still cost more in sparseness than
                    # it adds (nearly unique amounts): both estimates are too low
                    # in expectation, so the larger one is the better one.
                    other = estimate(full(raw))
                    value = other if only_test else max(value, other)
            else:
                other = estimate(full(raw))
                margin = float(integers.split(":")[1])
                if other > value and other - value > margin * null_spread(full(raw), dy):
                    value = other
        out[j] = value
    return out / n


def self_check():
    from sklearn.metrics.cluster import expected_mutual_information

    rng = np.random.default_rng(0)
    worst = 0.0
    for n in (10, 60, 500, 3000):
        for kx, ky in ((2, 2), (5, 7), (40, 3), (n // 2, 4)):
            x, y = _codes(rng.integers(0, kx, n)), _codes((rng.random(n) ** 2 * ky).astype(int))
            c = np.zeros((x.max() + 1, y.max() + 1), dtype=np.int64)
            np.add.at(c, (x, y), 1)
            reference = n * expected_mutual_information(c, n)
            worst = max(worst, abs(expected_nmi(c.sum(1), c.sum(0), n) - reference))
    print("largest error against scikit-learn (n * MI):", worst)
    print("error of the expansion for E[N log N] by mean count:")
    for mean in (1, 2, 5, 10, 25, 50, 100):
        err = 0.0
        for n in (1_000, 100_000):
            for share in (0.01, 0.05, 0.3, 0.5, 0.9):
                a = np.array([round(share * n)], float)
                b = np.array([round(mean / share)], float)
                if 1 <= b[0] < n:
                    err = max(err, abs(expansion(a, b, n) - exact(a, b, n))[0])
        print(f"  {mean:4d}  {err:.2e}")
    for n, kx, ky in ((60, 20, 3), (400, 100, 2), (400, 5, 6)):
        x, y = _codes(rng.integers(0, kx, n)), _codes((rng.random(n) ** 2 * ky).astype(int))
        sims = []
        for _ in range(20000):
            i, j, c, a, b = table(x, rng.permutation(y))
            sims.append(n * (np.sum(c * c / (a[i].astype(float) * b[j])) - 1))
        print("Pearson moments", _pearson_moments(a, b), "simulated", np.mean(sims), np.var(sims))
    for n, levels, alpha in ((500, 125, 0.05), (2000, 500, 0.05), (2000, 100, 0.01), (5000, 1250, 0.01)):
        for ky in (2, 6):
            p = []
            for _ in range(1000):
                x = rng.integers(0, levels, n)
                p.append(refinement_p(quantile_codes(x.astype(float), 6), _codes(x), rng.integers(0, ky, n)))
            print(f"refinement test n={n} levels={levels} classes={ky}: rejects {np.mean(np.array(p) < alpha):.3f} at {alpha}")


if __name__ == "__main__":
    self_check()
