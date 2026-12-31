"""P-values per feature: false alarms, far tail, power and time of ``mutual_information_test``.

Parts:

``null``
    Columns of nine kinds without information, against five kinds of target. Share of p-values
    at or below 0.05, 0.01, 0.001 and 0.0001, and share of tables of columns in which a
    Holm-adjusted p-value is at or below 0.05.
``power``
    20 informative columns among 500 and a binary target. Share of them with an adjusted
    p-value at or below 0.05 and the share of false discoveries, for this package, the
    textbook chi-square test on the same bins, the F-test, and MDFS in one dimension
    (``pip install MDFS``; left out if it is not installed).
``time``
    Seconds for the scores alone and with p-values. Keep the machine idle.

Usage::

    python -m research.run_significance --preset ci|full [--part null|power|time|all] [--jobs 6]
"""

from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from pymutualinfo import mutual_information_test, select_features_by_mutual_information

RESULTS = Path(__file__).parent / "results"
LEVELS = (0.05, 0.01, 0.001, 0.0001)
KINDS = (
    "float", "missing", "flag", "uniform integers", "Zipf integers", "lognormal integers",
    "bell-shaped integers", "even strings", "Zipf strings",
)  # fmt: skip
TARGETS = ("balanced", "rare", "six classes", "normal", "skewed with zeros")
#: rows -> (columns per table, tables per kind and target)
NULL_SIZES = {50: (250, 30), 200: (250, 30), 1000: (200, 30), 5000: (100, 30), 50000: (25, 16)}


def noise_column(kind: str, n: int, rng) -> np.ndarray:
    if kind == "float":
        return rng.normal(size=n)
    if kind == "missing":
        return np.where(rng.random(n) < rng.choice([0.01, 0.3]), np.nan, rng.normal(size=n))
    if kind == "flag":
        return (rng.random(n) < rng.choice([0.02, 0.1, 0.5])).astype(float)
    if kind == "uniform integers":
        return rng.integers(0, rng.choice([30, 300, 5000]), n)
    if kind == "Zipf integers":
        return np.minimum(rng.zipf(1.8, n), 10**6)
    if kind == "lognormal integers":
        return np.round(rng.lognormal(0, 1, n) * 20).astype(int)
    if kind == "bell-shaped integers":
        return np.round(rng.normal(0, rng.choice([5, 60]), n)).astype(int)
    if kind == "even strings":
        return np.char.add("s", rng.integers(0, rng.choice([5, 60]), n).astype(str))
    weights = 1.0 / np.arange(1, 501)
    return np.char.add("s", rng.choice(500, n, p=weights / weights.sum()).astype(str))


def noise_target(kind: str, n: int, rng) -> np.ndarray:
    if kind == "balanced":
        return (rng.random(n) < 0.5).astype(int)
    if kind == "rare":
        y = (rng.random(n) < 0.03).astype(int)
        y[:2] = 1
        return y
    if kind == "six classes":
        return rng.choice(6, n, p=[0.55, 0.2, 0.15, 0.06, 0.03, 0.01])
    if kind == "normal":
        return rng.normal(size=n)
    return np.where(rng.random(n) < 0.4, 0.0, rng.lognormal(0, 2, n))


def null_task(n: int, target: str, p: int, seed: int) -> list[dict]:
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng([seed, n, TARGETS.index(target)])
    y = noise_target(target, n, rng)
    target_type = "continuous" if target in {"normal", "skewed with zeros"} else "classification"
    rows = []
    for kind in KINDS:
        X = pd.DataFrame({j: noise_column(kind, n, rng) for j in range(p)})
        table = mutual_information_test(
            X, y, target_type=target_type, encoding="label", random_state=seed
        )
        rows.append(
            dict(n=n, target=target, kind=kind, columns=p, tables=1)
            | {f"p<={a:g}": int((table.p_value <= a).sum()) for a in LEVELS}
            | {"tables with adjusted p<=0.05": int((table.p_adjusted <= 0.05).any())}
        )
    return rows


def run_null(scale: float, jobs: int) -> None:
    tasks = [
        (n, target, p, seed)
        for n, (p, repeats) in NULL_SIZES.items()
        for seed in range(max(1, int(repeats * scale)))
        for target in TARGETS
    ]
    out = Parallel(n_jobs=jobs)(delayed(null_task)(*t) for t in tasks)
    counts = pd.DataFrame([r for rows in out for r in rows])
    counts = counts.groupby(["n", "target", "kind"], sort=False).sum().reset_index()
    counts.to_csv(RESULTS / "significance_null_full.csv", index=False)
    for by in ("n", "target", "kind"):
        g = counts.groupby(by, sort=False).sum(numeric_only=True)
        rates = g[[f"p<={a:g}" for a in LEVELS]].div(g["columns"], axis=0)
        rates["family"] = g["tables with adjusted p<=0.05"] / g["tables"]
        print(rates.assign(columns=g["columns"]).round(5).to_string(), "\n")


# ---------------------------------------------------------------------------
# Power
# ---------------------------------------------------------------------------


SIGNALS = ("shift", "spread", "wave", "counts", "codes")


def planted(n: int, seed: int, n_signal: int = 20, p: int = 500):
    """Independent columns, the first *n_signal* informative in one of five ways."""
    rng = np.random.default_rng([99, n, seed])
    y = rng.integers(0, 2, n)
    X = np.empty((n, p))
    kinds = []
    # Shifts that leave the detection uncertain at this n.
    size = 4.5 / np.sqrt(n)
    for j in range(p):
        signal = j < n_signal
        s = (2 * y - 1) * signal
        kind = SIGNALS[j % 5]
        if kind == "shift":
            x = rng.normal(size=n) + size * s
        elif kind == "spread":
            x = rng.normal(size=n) * np.exp(size * s)
        elif kind == "wave":  # the class shares go up and down six times
            x = rng.random(n)
            moved = rng.random(n) < 1.3 * size
            x = np.where(moved & (s != 0), (np.floor(6 * x) + (0.5 + 0.45 * s) * (x * 6 % 1)) / 6, x)
        elif kind == "counts":
            x = rng.poisson(8 * np.exp(0.45 * size * s)).astype(float)
        else:  # nominal codes: each has its own class shares
            codes = rng.permutation(30)
            tilt = np.where(np.arange(30) % 2 == 0, 1.0, -1.0)
            level = rng.integers(0, 30, n)
            flip = rng.random(n) < np.clip(2.5 * size * np.abs(s), 0, 1)
            level = np.where(flip & (tilt[level] != s), (level + 1) % 30, level)
            x = codes[level].astype(float)
        X[:, j] = x
        kinds.append(kind)
    return X, y, np.array(kinds), np.arange(p) < n_signal


def _holm(p: np.ndarray) -> np.ndarray:
    from pymutualinfo.significance import _adjust

    return _adjust(np.nan_to_num(np.asarray(p, dtype=float), nan=1.0), "holm")


def _textbook(X, y) -> np.ndarray:
    from scipy.stats import chi2_contingency

    from pymutualinfo.utils import discretize_codes

    out = []
    for x in X.T:
        codes, levels, _ = discretize_codes(x, method="hybrid", n_bins="half_cbrt")
        table = np.zeros((levels, 2))
        np.add.at(table, (codes, y), 1)
        out.append(chi2_contingency(table, correction=False)[1])
    return np.array(out)


def power_task(n: int, seed: int) -> list[dict]:
    from sklearn.feature_selection import f_classif

    X, y, kinds, signal = planted(n, seed)
    tests = {
        "mutual_information_test": lambda: mutual_information_test(X, y).p_value.to_numpy(),
        "mutual_information_test, first bins only": lambda: mutual_information_test(
            X, y, refine_factors=()
        ).p_value.to_numpy(),
        "chi-square, same bins": lambda: _textbook(X, y),
        "F-test": lambda: f_classif(X, y)[1],
    }
    try:
        import mdfs

        for divisions, repeats in ((1, 1), (3, 1), (3, 10)):
            tests[f"MDFS, {divisions + 1} bins x {repeats}"] = lambda d=divisions, r=repeats: (
                mdfs.run(
                    np.asfortranarray(X),
                    y.astype(np.intc),
                    dimensions=1,
                    divisions=d,
                    discretizations=r,
                    seed=seed,
                    n_contrast=X.shape[1],  # MDFS 1.5.2 fails without it for one discretisation
                )["p_value"]
            )
    except ImportError:
        pass
    rows = []
    for name, test in tests.items():
        start = time.perf_counter()
        p = np.asarray(test())
        seconds = time.perf_counter() - start
        found = _holm(p) <= 0.05
        row = dict(n=n, seed=seed, test=name, seconds=seconds)
        row |= {k: found[signal & (kinds == k)].mean() for k in SIGNALS}
        row |= dict(all=found[signal].mean(), false_any=float(found[~signal].any()))
        rows.append(row | {"noise p<=0.01": (p[~signal] <= 0.01).mean()})
    return rows


def run_power(scale: float, jobs: int) -> None:
    tasks = [(n, s) for n in (300, 2000, 10000) for s in range(max(2, int(60 * scale)))]
    out = Parallel(n_jobs=jobs)(delayed(power_task)(*t) for t in tasks)
    table = pd.DataFrame([r for rows in out for r in rows]).drop(columns="seed")
    table = table.groupby(["n", "test"], sort=False).mean()
    table.round(4).to_csv(RESULTS / "significance_power_full.csv")
    print(table.round(3).to_string(), "\n")


def run_time() -> None:
    rng = np.random.default_rng(0)
    rows = []
    for n, p in ((1000, 1000), (10_000, 1000), (100_000, 100)):
        for kind in ("float", "lognormal integers"):
            X = np.column_stack([noise_column(kind, n, rng) for _ in range(p)]).astype(float)
            for target in ("balanced", "rare"):
                y = noise_target(target, n, rng)
                start = time.perf_counter()
                select_features_by_mutual_information(X, y)
                middle = time.perf_counter()
                mutual_information_test(X, y)
                end = time.perf_counter()
                rows.append(dict(n=n, p=p, kind=kind, target=target, scores=middle - start, test=end - middle))
    table = pd.DataFrame(rows).round(2)
    table.to_csv(RESULTS / "significance_time_full.csv", index=False)
    print(table.to_string(index=False))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=("ci", "full"), default="ci")
    ap.add_argument("--part", choices=("null", "power", "time", "all"), default="all")
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args(argv)
    scale = 1.0 if args.preset == "full" else 0.05
    RESULTS.mkdir(exist_ok=True)
    pd.set_option("display.width", 200)
    if args.part in {"null", "all"}:
        run_null(scale, args.jobs)
    if args.part in {"power", "all"}:
        run_power(scale, args.jobs)
    if args.part in {"time", "all"}:
        run_time()


if __name__ == "__main__":
    main()
