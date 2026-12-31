"""One-time test of ``search_feature_pairs`` on shapes that played no part in its design.

The shapes, the sample sizes and the criteria below are committed before the test runs.
The settings of the function are fixed by then. The test runs once.

Data: 3,000 rows, 300 columns. Two random columns form the shape with random position, size and
orientation; 75% of the rows follow it and the others get the opposite class. The columns
have random marginals (normal, uniform, lognormal, rounded to integers). 40 tables per shape.

A random forest that sees only the two true columns tells whether the data hold enough
evidence: a table counts if its cross-validated ROC AUC is at least 0.60. "Found" means that
the true pair is in the result with ``p_value < 0.05``.

Criteria. The function stays in the package only if all of them hold:

1. False alarms at a stated level of 5%, 200 searches for each of 8 kinds of noise and 2 kinds
   of target: at most 9.5% in every one of the 16 cells (the 99.7% limit for a true rate of
   5%, for 16 looks), and at most 6% over all 3,200 searches.
2. Plain XOR (54%, 55% and 56% accuracy, 4,000 rows, 200 columns, 100 tables each): the share
   found is, on average over the three, at most 10 percentage points below that of the
   single 4-level grid of the first version.
3. Broad shapes (``BROAD``): over the tables that count, found in at least 80% on average, and
   in at least 50% for every shape.

Fine shapes (``FINE``) are reported, but not part of the criteria: a pattern with many small
parts needs more rows than this.

Usage::

    python -m research.run_unseen_shapes [--part shapes|noise|xor|all] [--jobs 8] [--dry-run]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from pymutualinfo import search_feature_pairs

RESULTS = Path(__file__).parent / "results"


# ---------------------------------------------------------------------------
# Shapes on the unit square; every function returns a boolean per row
# ---------------------------------------------------------------------------


def _rotate(u, v, rng):
    angle = rng.uniform(0, np.pi)
    a, b = u - 0.5, v - 0.5
    return a * np.cos(angle) + b * np.sin(angle), b * np.cos(angle) - a * np.sin(angle)


def spiral(u, v, rng, turns=1.0):
    r = np.hypot(u - 0.5, v - 0.5)
    angle = np.arctan2(v - 0.5, u - 0.5) + rng.choice([-1, 1]) * 2 * np.pi * turns * r / 0.6
    return np.sin(angle + rng.uniform(0, 2 * np.pi)) > 0


def checkerboard(u, v, rng, size=3):
    a, b = rng.random(2)
    return (np.floor(size * u + a) + np.floor(size * v + b)) % 2 > 0


def stripes(u, v, rng, count=2):
    a, _ = _rotate(u, v, rng)
    return np.sin(2 * np.pi * count * a + rng.uniform(0, 2 * np.pi)) > 0


def blobs(u, v, rng, count=4, size=0.16):
    inside = np.zeros(u.size, dtype=bool)
    for _ in range(count):
        x, y = rng.uniform(0.1, 0.9, 2)
        inside |= np.hypot(u - x, v - y) < rng.uniform(0.7, 1.3) * size
    return inside


def ring(u, v, rng):
    x, y = rng.uniform(0.35, 0.65, 2)
    r = np.hypot(u - x, v - y)
    inner = rng.uniform(0.12, 0.25)
    return (r > inner) & (r < inner + rng.uniform(0.12, 0.2))


def wedge(u, v, rng):
    angle = np.arctan2(v - 0.5, u - 0.5) - rng.uniform(0, 2 * np.pi)
    return np.mod(angle, 2 * np.pi) < rng.uniform(0.6, 1.4) * np.pi


def crescent(u, v, rng):
    a, b = _rotate(u, v, rng)
    return (np.hypot(a, b) < 0.4) & (np.hypot(a - 0.2, b) > 0.3)


def wave_band(u, v, rng):
    centre = 0.5 + 0.3 * np.sin(2 * np.pi * u + rng.uniform(0, 2 * np.pi))
    return np.abs(v - centre) < rng.uniform(0.12, 0.2)


BROAD = {
    "spiral, 1 turn": spiral,
    "checkerboard 2": lambda u, v, rng: checkerboard(u, v, rng, 2),
    "checkerboard 3": checkerboard,
    "checkerboard 4": lambda u, v, rng: checkerboard(u, v, rng, 4),
    "2 stripes": stripes,
    "3 stripes": lambda u, v, rng: stripes(u, v, rng, 3),
    "4 blobs": blobs,
    "ring": ring,
    "wedge": wedge,
    "crescent": crescent,
    "wave band": wave_band,
}
FINE = {
    "spiral, 2.5 turns": lambda u, v, rng: spiral(u, v, rng, 2.5),
    "checkerboard 6": lambda u, v, rng: checkerboard(u, v, rng, 6),
    "checkerboard 9": lambda u, v, rng: checkerboard(u, v, rng, 9),
    "6 stripes": lambda u, v, rng: stripes(u, v, rng, 6),
    "25 blobs": lambda u, v, rng: blobs(u, v, rng, 25, 0.06),
}


def shape_table(name, seed, n=3000, p=300, accuracy=0.75):
    rng = np.random.default_rng([20261231, seed, *name.encode()])
    U = rng.random((n, p))
    i, j = sorted(rng.choice(p, 2, replace=False).tolist())
    rule = {**BROAD, **FINE}[name](U[:, i], U[:, j], rng)
    y = (rule ^ (rng.random(n) > accuracy)).astype(int)
    from scipy.special import ndtri

    X = np.empty_like(U)
    for c in range(p):
        kind = int(rng.integers(4))
        z = ndtri(U[:, c])
        X[:, c] = (z, U[:, c], np.exp(z), np.round(40 * z))[kind]
    return X, y, (i, j)


def shape_task(name, seed, methods):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import cross_val_predict

    X, y, (i, j) = shape_table(name, seed)
    forest = RandomForestClassifier(300, min_samples_leaf=20, random_state=0)
    auc = roc_auc_score(y, cross_val_predict(forest, X[:, [i, j]], y, cv=5, method="predict_proba")[:, 1])
    row = dict(shape=name, seed=seed, forest_auc=auc, counts=auc >= 0.60)
    t0 = time.perf_counter()
    found = search_feature_pairs(X, y, target_type="binary", random_state=seed)
    row["seconds"] = time.perf_counter() - t0
    hit = found[(found.index_1 == i) & (found.index_2 == j)]
    row["p_value"] = float(hit.p_value.iloc[0]) if len(hit) else 1.0
    row["found"] = row["p_value"] < 0.05
    row["first"] = bool(len(hit) and hit.index[0] == 0)
    row["false_pairs"] = int(((found.p_value < 0.05).sum()) - row["found"])
    if "mdfs" in methods:
        row["mdfs"] = mdfs_finds(X, y, i, j)
    return row


def mdfs_finds(X, y, i, j):
    """MDFS in two dimensions reports both columns as relevant (Holm-corrected, 5%)."""
    import mdfs

    result = mdfs.run(np.asfortranarray(X, dtype=float), y.astype(np.int32), dimensions=2, seed=1, p_adjust_method="holm",
                      level=0.05)
    relevant = set(np.asarray(result["relevant_variables"]).tolist())
    return {i, j} <= relevant


# ---------------------------------------------------------------------------
# Noise and plain XOR
# ---------------------------------------------------------------------------

NOISE = {
    "floats": lambda rng, s: rng.standard_normal(s),
    "uniform integers": lambda rng, s: rng.integers(0, 60, s),
    "lognormal integers": lambda rng, s: np.round(20 * rng.lognormal(size=s)),
    "Zipf integers": lambda rng, s: rng.zipf(1.7, s).clip(0, 10**6),
    "bell-shaped integers": lambda rng, s: np.round(60 * rng.standard_normal(s)),
    "categories": lambda rng, s: rng.zipf(1.5, s).clip(1, 40),
}


def noise_task(kind, target, n, p, seed):
    rng = np.random.default_rng([99, seed, n, p, *kind.encode(), len(target)])
    options = {}
    if kind == "mixed":
        X = np.column_stack([f(rng, (n, p // len(NOISE) + 1)) for f in NOISE.values()])[:, :p].astype(float)
        X[:, ::7] = np.where(rng.random((n, len(range(0, p, 7)))) < 0.2, np.nan, X[:, ::7])
    elif kind == "main effects":
        X = rng.standard_normal((n, p))
    else:
        X = NOISE[kind](rng, (n, p)).astype(float)
        if kind == "categories":
            options["discrete_features"] = True
    effect = X[:, :3].sum(axis=1) if kind == "main effects" else 0.0
    if target == "continuous":
        y = effect + rng.standard_normal(n)
    else:
        y = (effect + rng.logistic(size=n) > 0).astype(int)
    found = search_feature_pairs(X, y, target_type=target, random_state=seed, **options)
    if kind == "main effects":  # pairs of two real effects are no false alarms
        found = found[found.index_2 >= 3]
    return dict(noise=kind, target=target, n=n, p=p, alarm=float((found.p_value < 0.05).any()))


def xor_task(accuracy, seed, n=4000, p=200):
    rng = np.random.default_rng([55, seed, int(1000 * accuracy)])
    X = rng.standard_normal((n, p))
    y = ((X[:, 0] > 0) ^ (X[:, 1] > 0) ^ (rng.random(n) > accuracy)).astype(int)
    row = dict(accuracy=accuracy, seed=seed)
    for name, options in {"default": {}, "one grid of 4": dict(n_levels=4)}.items():
        found = search_feature_pairs(X, y, target_type="binary", random_state=seed, **options)
        hit = (found.index_1 == 0) & (found.index_2 == 1)
        row[name] = float((found.p_value[hit] < 0.05).any())
    return row


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=["shapes", "noise", "xor", "all"])
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--mdfs", action="store_true", help="also run MDFS 1.5.2 (package mdfs)")
    ap.add_argument("--dry-run", action="store_true", help="check the code on noise-free toy sizes only")
    args = ap.parse_args(argv)
    RESULTS.mkdir(exist_ok=True)
    if args.dry_run:
        for name in {**BROAD, **FINE}:
            X, y, pair = shape_table(name, 10**6, n=200, p=5, accuracy=1.0)
            print(name, X.shape, round(y.mean(), 2), pair)
        print(noise_task("mixed", "binary", 200, 30, 0), noise_task("categories", "continuous", 200, 30, 0))
        return
    run = Parallel(n_jobs=args.jobs)
    if args.part in {"noise", "all"}:
        kinds = [*NOISE, "mixed", "main effects"]
        # Half of the searches with few rows, half with more.
        rows = pd.DataFrame(run(delayed(noise_task)(k, t, n, 100, s) for k in kinds
                                for t in ("binary", "continuous") for n in (400, 3000) for s in range(100)))
        rows.to_csv(RESULTS / "unseen_noise.csv", index=False)
        table = rows.pivot_table(index="noise", columns="target", values="alarm", sort=False)
        print(table.round(3).to_string(), f"\nall: {rows.alarm.mean():.4f}")
        print("criterion 1:", bool((table <= 0.095).all().all() and rows.alarm.mean() <= 0.06), flush=True)
    if args.part in {"xor", "all"}:
        rows = pd.DataFrame(run(delayed(xor_task)(a, s) for a in (0.54, 0.55, 0.56) for s in range(100)))
        rows.to_csv(RESULTS / "unseen_xor.csv", index=False)
        table = rows.groupby("accuracy")[["default", "one grid of 4"]].mean()
        loss = (table["one grid of 4"] - table["default"]).mean()
        print(table.round(3).to_string(), f"\nmean loss: {loss:.3f}\ncriterion 2:", bool(loss <= 0.10), flush=True)
    if args.part in {"shapes", "all"}:
        methods = ["mdfs"] if args.mdfs else []
        rows = pd.DataFrame(run(delayed(shape_task)(name, s, methods) for name in {**BROAD, **FINE} for s in range(40)))
        rows.to_csv(RESULTS / "unseen_shapes.csv", index=False)
        counted = rows[rows.counts]
        columns = ["found", "first", "false_pairs"] + methods
        table = counted.groupby("shape", sort=False)[columns].mean()
        table.insert(0, "tables", counted.groupby("shape", sort=False).size())
        table.insert(1, "forest_auc", rows.groupby("shape", sort=False).forest_auc.mean())
        print(table.round(3).to_string())
        broad = table.loc[[name for name in BROAD if name in table.index], "found"].astype(float)
        print(f"broad shapes: mean {broad.mean():.3f}, worst {broad.min():.3f}, seconds {rows.seconds.mean():.1f}")
        print("criterion 3:", bool(broad.mean() >= 0.80 and broad.min() >= 0.50 and len(broad) == len(BROAD)))


if __name__ == "__main__":
    main()
