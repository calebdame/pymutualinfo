"""Pair search: detection rate, false alarms and time of ``search_feature_pairs``.

Parts:

``power``
    One planted pair among 1000 columns and 20000 rows. Share of runs in which it comes
    first, and in which its family-wise p-value is below 0.05.
``null``
    Tables without any interaction: share of runs whose smallest p-value is below 0.05
    and 0.01. ``noise`` is Gaussian, ``mixed`` has binary, integer, categorical,
    zero-inflated and partly missing columns, ``correlated`` has blocks of correlated
    noise, ``main effects`` has five strong independent main effects (only pairs with at
    least one noise column count as false alarms).
``levels``
    Power by number of quantile levels in the screen, for patterns of different fineness
    at a strength where detection is uncertain, and for the best of several level counts
    with a Bonferroni factor for trying them.
``permutations``
    Spread of the p-value over permutation seeds, by number of permutations.
``time``
    Seconds for one screen and for the p-values, by table size. Keep the machine idle.

Usage::

    python -m research.run_pair_search --preset ci|full [--part power|null|levels|permutations|time|all]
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

#: name -> (criterion, screens, target type)
PATTERNS = {
    "XOR 75%": ("synergy", ["table", "sign"], "binary"),
    "XOR 60%": ("synergy", ["table", "sign"], "binary"),
    "XOR 55%": ("synergy", ["table", "sign"], "binary"),
    "off-centre XOR 60%": ("synergy", ["table", "sign"], "binary"),
    "ring 65%": ("gain", ["table"], "binary"),
    "ring 65%, by synergy": ("synergy", ["table"], "binary"),
    "product + noise (sd 3)": ("synergy", ["table", "sign"], "continuous"),
    "integer XOR 60%": ("synergy", ["table", "sign"], "binary"),
    "category parity 60%": ("synergy", ["table"], "binary"),
}


def planted(pattern: str, n: int, p: int, seed: int):
    """Table whose first two columns form *pattern*, the target and the category mask."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    a, b = X[:, 0], X[:, 1]
    if pattern.startswith("product"):
        return X, a * b + 3.0 * rng.standard_normal(n), None
    accuracy = float(pattern.split("%")[0].split()[-1]) / 100
    discrete = None
    if pattern.startswith("XOR"):
        rule = (a > 0) ^ (b > 0)
    elif pattern.startswith("off-centre"):
        rule = (a > 0.7) ^ (b > -0.5)
    elif pattern.startswith("ring"):
        rule = a**2 + b**2 > 2 * np.log(2)
    elif pattern.startswith("integer"):
        X[:, : p // 2] = rng.integers(0, 10, (n, p // 2))
        rule = (X[:, 0] > 4) ^ (X[:, 1] > 4)
    else:  # nominal codes; the parity of the codes matters, not their order
        X[:, : p // 2] = rng.integers(0, 6, (n, p // 2))
        rule = (X[:, 0] % 2 == 0) ^ (X[:, 1] % 2 == 0)
        discrete = np.arange(p) < p // 2
    return X, (rule ^ (rng.random(n) > accuracy)).astype(int), discrete


def power_task(pattern, screen, n, p, seed):
    criterion, _, target_type = PATTERNS[pattern]
    X, y, discrete = planted(pattern, n, p, seed)
    found = search_feature_pairs(X, y, target_type=target_type, rank_by=criterion, screen=screen,
                                 n_pairs=1, discrete_features=discrete)
    hit = found.index_1[0] == 0 and found.index_2[0] == 1
    row = found.iloc[0]
    return dict(pattern=pattern, criterion=criterion, screen=screen, n=n, p=p, seed=seed,
                first=float(hit), significant=float(hit and row[f"p_{criterion}"] < 0.05),
                false_alarm=float(not hit and row[f"p_{criterion}"] < 0.05),
                joint_mi=row.joint_mi if hit else np.nan, synergy=row.synergy if hit else np.nan)


def null_table(kind: str, n: int, p: int, target: str, rng):
    X = rng.standard_normal((n, p))
    effect = 0.0
    discrete = None
    if kind == "mixed":
        for j in range(p):
            k = j % 6
            if k == 1:
                X[:, j] = rng.random(n) < rng.uniform(0.05, 0.5)
            elif k == 2:
                X[:, j] = rng.integers(0, 60, n)
            elif k == 3:
                X[:, j] = rng.geometric(0.15, n)
            elif k == 4:
                X[rng.random(n) < 0.7, j] = 0.0
            elif k == 5:
                X[rng.random(n) < 0.1, j] = np.nan
        discrete = np.arange(p) % 6 == 3
    elif kind == "correlated":
        X = np.repeat(rng.standard_normal((n, p // 10 + 1)), 10, axis=1)[:, :p] + 0.7 * X
    elif kind == "main effects":
        effect = X[:, :5].sum(axis=1)
    if target == "continuous":
        return X, effect + rng.standard_normal(n), discrete
    latent = effect + rng.logistic(size=n)
    if target == "binary":
        return X, (latent > 0).astype(int), discrete
    return X, np.digitize(latent, [-1, 0, 1]), discrete


def null_task(kind, target, screen, n, p, n_permutations, seed):
    X, y, discrete = null_table(kind, n, p, target, np.random.default_rng([seed, n, p]))
    target_type = {"4 classes": "classification"}.get(target, target)
    rows = []
    for criterion in ["synergy"] if screen == "sign" else ["synergy", "gain"]:
        found = search_feature_pairs(X, y, target_type=target_type, rank_by=criterion,
                                     screen=screen, n_pairs=20, discrete_features=discrete,
                                     n_permutations=n_permutations, random_state=seed)
        if kind == "main effects":
            found = found[found.index_2 >= 5]
        smallest = found[f"p_{criterion}"].min() if len(found) else 1.0
        rows.append(dict(kind=kind, target=target, screen=screen, criterion=criterion, n=n, p=p,
                         permutations=n_permutations, alarm_05=smallest < 0.05,
                         alarm_01=smallest < 0.01))
    return rows


def level_patterns(n, p, rng):
    """Name, table, target and criterion; the pair is always columns 0 and 1."""
    X = rng.standard_normal((n, p))
    a, b = X[:, 0], X[:, 1]
    u, v = (np.argsort(np.argsort(c)) / n for c in (a, b))

    def noisy(rule, accuracy):
        return (rule ^ (rng.random(n) > accuracy)).astype(int)

    yield "XOR at the medians", X, noisy((a > 0) ^ (b > 0), 0.54), "binary", "synergy"
    yield "XOR off centre", X, noisy((a > 0.8) ^ (b > 0.8), 0.575), "binary", "synergy"
    yield "3 x 3 checkerboard", X, noisy((np.floor(3 * u) + np.floor(3 * v)) % 2 > 0, 0.56), "binary", "synergy"
    yield "5 x 5 checkerboard", X, noisy((np.floor(5 * u) + np.floor(5 * v)) % 2 > 0, 0.62), "binary", "synergy"
    yield "ring", X, noisy(a**2 + b**2 > 2 * np.log(2), 0.62), "binary", "gain"
    yield "same sign and size", X, noisy(np.abs(a - b) < 0.67, 0.56), "binary", "synergy"
    yield "product", X, a * b + 9.0 * rng.standard_normal(n), "continuous", "synergy"
    yield "difference", X, np.abs(a - b) + 5.0 * rng.standard_normal(n), "continuous", "synergy"


def level_task(n, p, seed, all_levels=(2, 3, 4, 5, 6, 8)):
    rows = []
    for name, X, y, target_type, criterion in level_patterns(n, p, np.random.default_rng([3, seed])):
        for k in all_levels:
            found = search_feature_pairs(X, y, target_type=target_type, rank_by=criterion,
                                         n_levels=k, n_pairs=1, random_state=seed)
            hit = found.index_1[0] == 0 and found.index_2[0] == 1
            rows.append(dict(pattern=name, n=n, seed=seed, levels=k,
                             p=found[f"p_{criterion}"][0] if hit else 1.0))
    return rows


def levels_part(full, jobs):
    runs = 100 if full else 4
    out = Parallel(n_jobs=jobs)(delayed(level_task)(n, 100, s) for n in ((4000,) if full else (2000,)) for s in range(runs))
    wide = pd.DataFrame([r for rs in out for r in rs]).pivot(index=["pattern", "seed"], columns="levels", values="p")
    power = pd.DataFrame({str(k): wide[k] < 0.05 for k in wide})
    for combo in [(2, 4), (3, 4), (2, 3, 4), (3, 6), (2, 3, 5), (2, 4, 8), (3, 4, 6)]:
        power["+".join(map(str, combo))] = wide[list(combo)].min(axis=1) * len(combo) < 0.05
    table = power.groupby("pattern", sort=False).mean()
    table.loc["mean"], table.loc["worst"] = table.mean(), table.min()
    return table


def permutation_task(n_permutations, table_seed, seed):
    rng = np.random.default_rng([5, table_seed])
    X = rng.standard_normal((1000, 60))
    y = ((X[:, 0] > 0) ^ (X[:, 1] > 0) ^ (rng.random(1000) > 0.57)).astype(int)
    found = search_feature_pairs(X, y, n_pairs=1, n_permutations=n_permutations, random_state=seed)
    return dict(permutations=n_permutations, table=table_seed, p=found.p_synergy[0])


def permutations_part(full, jobs):
    tables, seeds = (20, 40) if full else (3, 4)
    rows = pd.DataFrame(Parallel(n_jobs=jobs)(
        delayed(permutation_task)(b, t, s) for b in (5, 10, 20, 50, 100) for t in range(tables) for s in range(seeds)))
    spread = rows.assign(log_p=np.log(rows.p)).groupby(["permutations", "table"]).log_p.agg(["mean", "std"])
    out = spread.groupby("permutations").mean()
    # Location of a unit Gumbel fitted by the mean of B maxima: sd pi / sqrt(6 B).
    out["theory"] = np.pi / np.sqrt(6 * out.index.to_numpy(float))
    return out


def timing(full):
    rows = []
    rng = np.random.default_rng(0)
    sizes = [(20000, 1000), (20000, 3000), (100000, 1000), (20000, 10000)] if full else [(5000, 300)]
    for n, p in sizes:
        X = rng.standard_normal((n, p), dtype=np.float32)
        y = ((X[:, 0] > 0) ^ (X[:, 1] > 0) ^ (rng.random(n) > 0.6)).astype(int)
        for screen in ("table", "sign"):
            if screen == "table" and p > 3000:
                continue
            for n_permutations in (0, 20) if p <= 3000 else (0,):
                t0 = time.perf_counter()
                search_feature_pairs(X, y, screen=screen, n_permutations=n_permutations)
                rows.append(dict(n=n, p=p, pairs=p * (p - 1) // 2, screen=screen,
                                 permutations=n_permutations, seconds=time.perf_counter() - t0))
                print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="ci", choices=["ci", "full"])
    ap.add_argument("--part", default="all", choices=["power", "null", "levels", "permutations", "time", "all"])
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args(argv)
    full = args.preset == "full"
    RESULTS.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    if args.part in {"null", "all"}:
        sizes = [(300, 200), (2000, 200), (20000, 100)] if full else [(300, 60)]
        runs = 200 if full else 4
        tasks = [delayed(null_task)(kind, target, "table", n, p, b, seed)
                 for n, p in sizes for kind in ("noise", "mixed", "correlated", "main effects")
                 for target in ("binary", "4 classes", "continuous") for b in (0, 20)
                 for seed in range(runs if n < 20000 else runs // 4)]
        tasks += [delayed(null_task)(kind, target, "sign", n, p, b, seed)
                  for n, p in sizes for kind in ("noise", "mixed") for target in ("binary", "continuous")
                  for b in (0, 20) for seed in range(runs if n < 20000 else runs // 4)]
        out = pd.DataFrame([r for rs in Parallel(n_jobs=args.jobs, batch_size=8)(tasks) for r in rs])
        keys = ["screen", "criterion", "kind", "target", "n", "p", "permutations"]
        summary = out.groupby(keys)[["alarm_05", "alarm_01"]].mean()
        summary["runs"] = out.groupby(keys).size()
        summary.reset_index().to_csv(RESULTS / f"pair_search_null_{args.preset}.csv", index=False)
        print(summary.alarm_05.unstack(["permutations", "n"]).round(3).to_string())
        print(summary.groupby(["screen", "criterion", "permutations"])[["alarm_05", "alarm_01"]].mean())
    if args.part in {"power", "all"}:
        n, p, runs = (20000, 1000, 10) if full else (4000, 100, 2)
        rows = []  # one after the other: the matrix products use all cores
        for pattern, (_, screens, _) in PATTERNS.items():
            for screen in screens:
                rows += [power_task(pattern, screen, n, p, 100 + s) for s in range(runs)]
                last = pd.DataFrame(rows[-runs:])
                print(pattern, screen, last[["first", "significant", "false_alarm"]].mean().to_dict(),
                      f"{time.perf_counter() - t0:.0f}s", flush=True)
        keys = ["pattern", "criterion", "screen", "n", "p"]
        cols = ["first", "significant", "false_alarm", "joint_mi", "synergy"]
        summary = pd.DataFrame(rows).groupby(keys, sort=False)[cols].mean()
        summary.round(5).reset_index().to_csv(RESULTS / f"pair_search_power_{args.preset}.csv", index=False)
        print(summary.round(4).to_string())
    for part, run in (("levels", levels_part), ("permutations", permutations_part)):
        if args.part in {part, "all"}:
            table = run(full, args.jobs)
            table.round(4).to_csv(RESULTS / f"pair_search_{part}_{args.preset}.csv")
            print(table.round(3).to_string())
    if args.part in {"time", "all"}:
        timing(full).round(2).to_csv(RESULTS / f"pair_search_time_{args.preset}.csv", index=False)
    print(f"done in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
