"""Design studies for ``search_feature_pairs``. The one-time test on unseen shapes is in
:mod:`research.run_unseen_shapes`.

``levels``
    Power by the grids of the screen, on the patterns that were used to choose them.
``permutations``
    Spread of the p-value over permutation seeds, by number of permutations.
``time``
    Seconds and memory by table size. Keep the machine idle.

Usage::

    python -m research.run_pair_search --part levels|permutations|time [--preset ci|full]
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


GRIDS = [(4,), (2, 4), (3, 4), (2, 3, 4), (2, 3, 5), (2, 4, 8), (2, 3, 5, 8), (2, 4, 6)]


def level_task(n, p, seed):
    rows = []
    for name, X, y, target_type, _ in level_patterns(n, p, np.random.default_rng([3, seed])):
        for grid in GRIDS:
            t0 = time.perf_counter()
            found = search_feature_pairs(X, y, target_type=target_type, n_levels=grid, random_state=seed)
            seconds = time.perf_counter() - t0
            hit = (found.index_1 == 0) & (found.index_2 == 1)
            rows.append(dict(pattern=name, seed=seed, grid="+".join(map(str, grid)), seconds=seconds,
                             power=float((found.p_value[hit] < 0.05).any())))
    return rows


def levels_part(full, jobs):
    """Power of the search by grids; these patterns are the tuning data of the default."""
    runs = 100 if full else 3
    out = Parallel(n_jobs=jobs)(delayed(level_task)(4000, 100, s) for s in range(runs))
    rows = pd.DataFrame([r for rs in out for r in rs])
    table = rows.pivot_table(index="pattern", columns="grid", values="power", sort=False)
    table.loc["mean"], table.loc["worst"] = table.mean(), table.min()
    table.loc["seconds"] = rows.groupby("grid").seconds.mean()
    return table


def permutation_task(n_permutations, table_seed, seed):
    rng = np.random.default_rng([5, table_seed])
    X = rng.standard_normal((1000, 60))
    y = ((X[:, 0] > 0) ^ (X[:, 1] > 0) ^ (rng.random(1000) > 0.57)).astype(int)
    found = search_feature_pairs(X, y, n_pairs=1, n_permutations=n_permutations, random_state=seed)
    return dict(permutations=n_permutations, table=table_seed, p=found.p_value[0])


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
    """Seconds and extra memory by table size, for one grid and for the default grids."""
    import resource

    rows = []
    rng = np.random.default_rng(0)
    sizes = [(20000, 300), (20000, 1000), (20000, 3000), (100000, 1000)] if full else [(5000, 300)]
    for n, p in sizes:
        X = rng.standard_normal((n, p))
        y = ((X[:, 0] > 0) ^ (X[:, 1] > 0) ^ (rng.random(n) > 0.6)).astype(int)
        for grid in (4, (2, 3, 5)):
            for n_permutations in (0, 20):
                t0 = time.perf_counter()
                search_feature_pairs(X, y, n_levels=grid, n_permutations=n_permutations)
                rows.append(dict(n=n, p=p, pairs=p * (p - 1) // 2, grids=str(grid),
                                 permutations=n_permutations, seconds=time.perf_counter() - t0,
                                 table_mb=X.nbytes / 1e6,
                                 peak_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e3))
                print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="ci", choices=["ci", "full"])
    ap.add_argument("--part", default="levels", choices=["levels", "permutations", "time"])
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args(argv)
    full = args.preset == "full"
    RESULTS.mkdir(exist_ok=True)
    table = {"levels": levels_part, "permutations": permutations_part}.get(args.part)
    table = table(full, args.jobs) if table else timing(full)
    table.round(4).to_csv(RESULTS / f"pair_search_{args.part}_{args.preset}.csv")
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
