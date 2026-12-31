"""Validation data for the estimator defaults: nothing here was used to tune them.

The defaults were tuned on :mod:`research.datasets` (Gaussian copulas from an additive
model) and :mod:`research.run_discrete`. This module draws other dependence shapes,
marginals and class balances, with exact MI for every feature, and loads real datasets
for a check with held-out model performance. It was written and committed before any
candidate was scored on it; do not change it to suit an estimator.

The target is drawn first; every feature is conditionally independent given it, through
its own copula. The joint density of the uniform scores ``(u, v)`` of feature and
target is tabulated on a normal-score grid. Point masses and classes are intervals of
``u`` and ``v``, so their MI follows from sums over that table.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import stats
from scipy.special import ndtr, ndtri

GRID = 900
_EDGES = np.linspace(-7.5, 7.5, GRID + 1)
_MID = (_EDGES[1:] + _EDGES[:-1]) / 2
_U_EDGES = ndtr(_EDGES)
_WEIGHT = np.diff(_U_EDGES)


# ---------------------------------------------------------------------------
# Copulas: density on the grid and conditional sampling of u given v
# ---------------------------------------------------------------------------


def _gauss_density(z1, z2, r):
    return np.exp(-(r * r * (z1**2 + z2**2) - 2 * r * z1 * z2) / (2 * (1 - r * r))) / np.sqrt(1 - r * r)


def _clayton_density(u, v, t):
    log = np.log1p(t) - (1 + t) * (np.log(u) + np.log(v))
    return np.exp(log - (2 + 1 / t) * np.log(u**-t + v**-t - 1))


def _frank_density(u, v, t):
    e = -np.expm1(-t)
    return t * e * np.exp(-t * (u + v)) / (e - np.expm1(-t * u) * np.expm1(-t * v)) ** 2


def _t_density(u, v, r, nu=3):
    a, b = stats.t.ppf(u, nu), stats.t.ppf(v, nu)
    q = (a * a + b * b - 2 * r * a * b) / (1 - r * r)
    joint = (1 + q / nu) ** (-(nu + 2) / 2) / (2 * np.pi * np.sqrt(1 - r * r))
    return joint / (stats.t.pdf(a, nu) * stats.t.pdf(b, nu))


def _wrapped(x, sd):
    """Density of a wrapped normal on the unit circle."""
    k = np.arange(-6, 7)
    return (np.exp(-((x[..., None] + k) ** 2) / (2 * sd * sd)).sum(-1)) / (sd * np.sqrt(2 * np.pi))


def copula_density(name: str, strength: float) -> np.ndarray:
    """Copula density at the grid mid points, rows ``u``, columns ``v``."""
    z1, z2 = np.meshgrid(_MID, _MID, indexing="ij")
    u, v = ndtr(z1), ndtr(z2)
    if name == "clayton":
        return _clayton_density(u, v, strength)
    if name == "survival_clayton":
        return _clayton_density(ndtr(-z1), ndtr(-z2), strength)
    if name == "frank":
        return _frank_density(u, v, strength)
    if name == "student":
        return _t_density(u, v, strength)
    if name == "cross":  # X shape: no correlation at all
        return 0.5 * (_gauss_density(z1, z2, strength) + _gauss_density(z1, z2, -strength))
    if name.startswith("wave"):  # v moves around the unit circle as u goes from 0 to 1
        return _wrapped((v - int(name[4:]) * u) % 1.0, strength)
    if name.startswith("corner"):  # only the lowest values of u say anything about v
        q, r = int(name[6:]) / 100, strength
        low_u, low_v = u < q, v < q
        return np.where(low_u == low_v, np.where(low_u, r / q, (1 - 2 * q + q * r) / (1 - q) ** 2),
                        (1 - r) / (1 - q))
    raise ValueError(name)


def sample_given(name: str, strength: float, v: np.ndarray, rng) -> np.ndarray:
    """Draw ``u`` given ``v`` (or ``v`` given ``u``: all shapes but ``wave`` are symmetric)."""
    w = rng.random(v.size)
    if name in {"clayton", "survival_clayton"}:
        s = v if name == "clayton" else 1 - v
        t = strength
        u = ((w ** (-t / (1 + t)) - 1) * s**-t + 1) ** (-1 / t)
        return u if name == "clayton" else 1 - u
    if name == "frank":
        t = strength
        a = np.exp(-t * v)
        return -np.log1p(w * np.expm1(-t) / (w + (1 - w) * a)) / t
    if name == "student":
        nu, r = 3, strength
        b = stats.t.ppf(v, nu)
        scale = np.sqrt((nu + b * b) * (1 - r * r) / (nu + 1))
        return stats.t.cdf(r * b + scale * stats.t.ppf(w, nu + 1), nu)
    if name == "cross":
        r = np.where(rng.random(v.size) < 0.5, strength, -strength)
        return ndtr(r * ndtri(v) + np.sqrt(1 - r * r) * ndtri(w))
    if name.startswith("wave"):
        k = int(name[4:])
        shifted = (v - strength * ndtri(w)) % 1.0
        return (shifted + rng.integers(0, k, v.size)) / k
    if name.startswith("corner"):
        q, r = int(name[6:]) / 100, strength
        low = rng.random(v.size) < np.where(v < q, r, q * (1 - r) / (1 - q))
        return np.where(low, q * w, q + (1 - q) * w)
    raise ValueError(name)


STRENGTHS = {
    "clayton": (0.05, 1.5),
    "survival_clayton": (0.05, 1.5),
    "frank": (0.3, 5.0),
    "student": (0.0, 0.65),
    "cross": (0.2, 0.85),
    "wave1": (0.18, 0.5),
    "wave2": (0.18, 0.5),
}


#: Shapes that coarse bins can miss; used by ``make_validation(..., family="fine")``.
FINE_STRENGTHS = {
    **{f"wave{k}": (0.18, 0.42) for k in (2, 3, 4, 5, 7, 9, 13)},
    **{f"corner{q}": (0.12, 0.8) for q in (2, 4, 8)},
}


@lru_cache(maxsize=4)  # 6.5 MB each; strengths hardly ever repeat
def _joint(name: str, strength: float) -> np.ndarray:
    """Cumulative joint probabilities at the grid edges, ``[u edge, v edge]``."""
    p = copula_density(name, strength) * _WEIGHT[:, None] * _WEIGHT[None, :]
    p /= p.sum()
    out = np.zeros((GRID + 1, GRID + 1))
    out[1:, 1:] = p.cumsum(0).cumsum(1)
    return out.astype(np.float64)


def _at(cumulative: np.ndarray, cuts: np.ndarray | None) -> np.ndarray:
    """Interpolate axis 0 at probabilities *cuts*, or keep the grid."""
    if cuts is None:
        return cumulative
    pos = np.interp(np.r_[0.0, cuts, 1.0], _U_EDGES, np.arange(GRID + 1))
    lo = np.minimum(pos.astype(int), GRID - 1)
    frac = (pos - lo)[:, None]
    return cumulative[lo] * (1 - frac) + cumulative[lo + 1] * frac


def true_mi(name: str, strength: float, u_cuts=None, v_cuts=None) -> float:
    """MI of the feature (cut at *u_cuts*) and the target (cut at *v_cuts*), in nats."""
    table = _at(_at(_joint(name, round(float(strength), 6)), u_cuts).T, v_cuts).T
    p = np.maximum(np.diff(np.diff(table, axis=0), axis=1), 0.0)
    pu, pv = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(p > 0, p * np.log(p / (pu * pv)), 0.0)
    return float(terms.sum())


# ---------------------------------------------------------------------------
# Marginals
# ---------------------------------------------------------------------------

CONTINUOUS = {
    "gamma": lambda u: stats.gamma.ppf(u, 0.6),
    "arcsine": lambda u: np.sin(np.pi * u / 2) ** 2,
    "laplace": lambda u: stats.laplace.ppf(u),
    "loglogistic": lambda u: (u / (1 - u)) ** 1.3,
    "gumbel": lambda u: -np.log(-np.log(u)),
    "two_scales": lambda u: np.where(u < 0.7, u, 0.7 + 400 * (u - 0.7) ** 2),
}


def _feature(u: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray | None, float, bool, str]:
    """Values, latent cuts, share of rows blanked at random, nominal flag and kind."""
    n = u.size
    kind = str(rng.choice(
        ["continuous", "signed_zeros", "capped", "counts", "amounts", "ordinal", "nominal", "missing"],
        p=[0.30, 0.10, 0.08, 0.12, 0.10, 0.08, 0.17, 0.05],
    ))
    base = CONTINUOUS[str(rng.choice(list(CONTINUOUS)))]
    u = np.clip(u, 1e-12, 1 - 1e-12)
    if kind == "continuous":
        return base(u), None, 0.0, False, kind
    if kind == "signed_zeros":
        share = rng.uniform(0.3, 0.9)
        x = stats.laplace.ppf(u)
        return np.where(rng.random(n) < share, 0.0, x), None, share, False, kind
    if kind == "missing":
        share = rng.uniform(0.05, 0.6)
        return np.where(rng.random(n) < share, np.nan, base(u)), None, share, False, kind
    if kind == "capped":
        lo, hi = rng.uniform(0.02, 0.3), rng.uniform(0.7, 0.98)
        keep = np.linspace(lo, hi, 400)
        return base(np.clip(u, lo, hi)), keep, 0.0, False, kind
    if kind == "amounts":  # nearly unique integers
        return np.round(10.0 ** rng.integers(4, 7) * stats.gamma.ppf(u, 0.6)), None, 0.0, False, kind
    if kind == "counts":  # negative binomial with mean 2 to 200
        mean, size = 10 ** rng.uniform(0.3, 2.3), rng.uniform(0.5, 5)
        dist = stats.nbinom(size, size / (size + mean))
        x = dist.ppf(u)
        cuts = dist.cdf(np.arange(0, int(dist.ppf(1 - 1e-9)) + 1))
        return x, np.unique(cuts[cuts < 1 - 1e-12]), 0.0, False, kind
    if kind == "ordinal":  # a few ordered levels
        cuts = np.sort(rng.random(int(rng.integers(2, 12))))
        return np.digitize(u, cuts).astype(float), cuts, 0.0, False, kind
    levels = int(np.exp(rng.uniform(np.log(3), np.log(600))))
    weights = rng.permutation(1.0 / np.arange(1, levels + 1) ** rng.uniform(0, 1.2))
    cuts = np.cumsum(weights / weights.sum())[:-1]
    codes = rng.permutation(levels).astype(float)
    return codes[np.digitize(u, cuts)], cuts, 0.0, True, kind


# ---------------------------------------------------------------------------
# Ranking datasets
# ---------------------------------------------------------------------------

TARGETS = {
    "continuous": None,
    "rare binary": np.array([0.95]),
    "binary": np.array([0.35]),
    "3 classes": np.array([0.1, 0.4]),
}
SIZES = (200, 700, 2500, 9000, 35000)
SEEDS = range(20)


@dataclass
class ValidationSet:
    X: np.ndarray
    y: np.ndarray
    target_type: str
    truth: np.ndarray
    kind: list[str]
    nominal: np.ndarray


def make_validation(target: str, n: int, seed: int, n_signal: int = 18, n_noise: int = 18,
                    family: str = "smooth") -> ValidationSet:
    """18 informative and 18 independent columns of mixed kinds with exact MI.

    ``family="smooth"`` draws the shapes of ``STRENGTHS``, ``"fine"`` those of
    ``FINE_STRENGTHS``, ``"both"`` half of each.
    """
    shapes = {"smooth": STRENGTHS, "fine": FINE_STRENGTHS}
    rng = np.random.default_rng([20261230, seed, n, list(TARGETS).index(target)])
    v = rng.random(n)
    v_cuts = TARGETS[target]
    if v_cuts is None:
        y, target_type = np.exp(1.2 * ndtri(v)), "continuous"
    else:
        y, target_type = np.digitize(v, v_cuts), "classification"
    columns, truth, kinds, nominal = [], [], [], []
    for j in range(n_signal + n_noise):
        if j < n_signal:
            pool = shapes[("smooth", "fine")[j % 2] if family == "both" else family]
            name = str(rng.choice(list(pool)))
            strength = round(float(rng.uniform(*pool[name])), 6)
            u = sample_given(name, strength, v, rng)
        else:
            name, u = None, rng.random(n)
        x, u_cuts, blank, is_nominal, kind = _feature(u, rng)
        columns.append(x)
        truth.append((1 - blank) * true_mi(name, strength, u_cuts, v_cuts) if name else 0.0)
        kinds.append(kind)
        nominal.append(is_nominal)
    order = rng.permutation(len(columns))
    return ValidationSet(
        X=np.column_stack(columns)[:, order],
        y=y,
        target_type=target_type,
        truth=np.asarray(truth)[order],
        kind=[kinds[i] for i in order],
        nominal=np.asarray(nominal)[order],
    )


# ---------------------------------------------------------------------------
# Real datasets
# ---------------------------------------------------------------------------

#: name -> (OpenML id or scikit-learn loader, target type, scorer)
REAL = {
    "breast_cancer": ("sklearn", "classification"),
    "digits": ("sklearn", "classification"),
    "wine": ("sklearn", "classification"),
    "diabetes": ("sklearn", "continuous"),
    "credit-g": (31, "classification"),
    "adult": (1590, "classification"),
    "bank-marketing": (1461, "classification"),
    "phoneme": (1489, "classification"),
    "spambase": (44, "classification"),
    "madelon": (1485, "classification"),
    "kc1": (1067, "classification"),
    "churn": (40701, "classification"),
    "ozone-level-8hr": (1487, "classification"),
    "house_sales": (42731, "continuous"),
    "abalone": (42726, "continuous"),
    "cpu_act": (197, "continuous"),
    "madeline": (41144, "classification"),
    "pol": (201, "continuous"),
}


#: Real datasets for the published comparison. None was looked at while the package was
#: developed; the ones in ``REAL`` were, and two of them (cpu_act, madelon) shaped choices.
REAL_FINAL = {
    "nomao": (1486, "classification"),
    "jasmine": (41143, "classification"),
    "sylvine": (41146, "classification"),
    "christine": (41142, "classification"),
    "fabert": (41164, "classification"),
    "sick": (38, "classification"),
    "splice": (46, "classification"),
    "dna": (40670, "classification"),
    "segment": (40984, "classification"),
    "satimage": (182, "classification"),
    "gas-drift": (1476, "classification"),
    "mfeat-factors": (12, "classification"),
    "eeg-eye-state": (1471, "classification"),
    "steel-plates-fault": (40982, "classification"),
    "qsar-biodeg": (1494, "classification"),
    "MagicTelescope": (1120, "classification"),
    "elevators": (216, "continuous"),
    "puma32H": (308, "continuous"),
    "wind": (503, "continuous"),
    "MiamiHousing2016": (43093, "continuous"),
}


def load_real(name: str, max_rows: int = 6000):
    """``(DataFrame, target, target type)``; large tables are subsampled with a fixed seed."""
    import pandas as pd
    from sklearn import datasets

    source, target_type = {**REAL, **REAL_FINAL}[name]
    if source == "sklearn":
        data = getattr(datasets, f"load_{name}")(as_frame=True)
        X, y = data.data, data.target
    else:
        data = datasets.fetch_openml(data_id=source, as_frame=True, parser="auto")
        X, y = data.data, data.target
    rows = np.random.default_rng(0).permutation(len(X))[:max_rows]
    X, y = X.iloc[rows].reset_index(drop=True), y.iloc[rows].reset_index(drop=True)
    y = pd.to_numeric(y).to_numpy(float) if target_type == "continuous" else pd.factorize(y)[0]
    return X, y, target_type


def self_check() -> None:
    """Truths against closed forms and a plug-in estimate with 4 million rows."""
    for r in (0.2, 0.85):
        z1, z2 = np.meshgrid(_MID, _MID, indexing="ij")
        p = _gauss_density(z1, z2, r) * _WEIGHT[:, None] * _WEIGHT
        got = (p * np.log(_gauss_density(z1, z2, r))).sum()
        assert abs(got + 0.5 * np.log(1 - r * r)) < 1e-4
    rng = np.random.default_rng(0)
    n = 4_000_000
    v = rng.random(n)
    for name, (lo, hi) in {**STRENGTHS, **FINE_STRENGTHS}.items():
        for strength in (lo, (lo + hi) / 2, hi):
            u = sample_given(name, strength, v, rng)
            assert abs(np.mean(u) - 0.5) < 0.002
            cuts = np.linspace(0, 1, 33)[1:-1]
            table = np.bincount(np.digitize(u, cuts) * 32 + np.digitize(v, cuts), minlength=1024).reshape(32, 32) / n
            pu, pv = table.sum(1, keepdims=True), table.sum(0, keepdims=True)
            plugin = (table * np.log(np.where(table > 0, table / (pu * pv), 1.0))).sum() - 31**2 / (2 * n)
            truth = true_mi(name, strength, cuts, cuts)
            full = true_mi(name, strength)
            print(f"{name:17s} {strength:.3f} full {full:.5f} binned {truth:.5f} sampled {plugin:.5f}")
            assert abs(plugin - truth) < 6e-4 + 0.02 * truth


if __name__ == "__main__":
    self_check()
