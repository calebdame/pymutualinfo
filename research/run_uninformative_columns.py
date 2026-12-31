"""Do the selectors keep columns without information behind the real ones?

Four kinds of table, each with 3 columns that hold nothing (constant, empty, row number) and
15 noise columns, in random order:

* ``shared factor``: 8 weak real columns that are correlated with each other;
* ``strong and weak``: 5 real columns that share a factor and 4 independent weaker ones;
* ``modifier``: 5 real columns, one of which only changes the effect of another;
* ``groups``: 5 real columns and a group number with about 2 rows per group.

The result is the share of the real columns among the first ``k``, with ``k`` the number of
real columns, and the number of the 3 empty-handed columns there, averaged over the tables.

Usage::

    python -m research.run_uninformative_columns [--tables 40] [--jobs 8]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import pymutualinfo as pm

RESULTS = Path(__file__).parent / "results"
KINDS = ("shared factor", "strong and weak", "modifier", "groups")
RANKERS = {
    "mrmr": pm.select_features_by_mrmr,
    "cmim": pm.select_features_by_cmim,
    "jmi": pm.select_features_by_jmi,
}


def table(kind: str, n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Features, class target and the original position of each column (real ones first)."""
    rng = np.random.default_rng([n, seed, *kind.encode()])
    shared = rng.normal(size=n)[:, None]
    if kind == "shared factor":
        real = 0.8 * shared + 0.6 * rng.normal(size=(n, 8))
        signal = real @ rng.uniform(0.1, 0.3, 8)
    elif kind == "strong and weak":
        real = np.column_stack([0.9 * shared + 0.44 * rng.normal(size=(n, 5)), rng.normal(size=(n, 4))])
        signal = real @ np.array([0.4] * 5 + [0.5, 0.4, 0.3, 0.25])
    elif kind == "modifier":
        real = rng.normal(size=(n, 5))
        signal = real[:, 0] * (1 + 1.5 * np.sign(real[:, 1])) + real[:, 2:] @ np.array([0.5, 0.4, 0.3])
    else:
        group = rng.integers(0, n // 2, n)
        real = np.column_stack([group, rng.normal(size=(n, 5))])
        signal = 0.8 * real[:, 1:].sum(axis=1) + 1.5 * rng.normal(size=n)[group]
    y = (signal + rng.logistic(size=n) > 0).astype(int)
    nothing = np.column_stack([np.ones(n), np.full(n, np.nan), rng.permutation(n)])
    X = np.column_stack([real, nothing, rng.normal(size=(n, 15))])
    order = rng.permutation(X.shape[1])
    return X[:, order], y, order


def task(kind: str, n: int, seed: int) -> list[dict]:
    X, y, order = table(kind, n, seed)
    k = X.shape[1] - 18
    rankings = {name: ranker(X, y, target_type="binary", k_features=k) for name, ranker in RANKERS.items()}
    scores = pm.select_features_by_mutual_information(X, y, target_type="binary")
    rankings["mi"] = np.argsort(-scores, kind="stable")[:k]
    rows = []
    for name, ranking in rankings.items():
        first = order[ranking]
        rows.append(dict(kind=kind, n=n, seed=seed, ranker=name, real=float((first < k).mean()),
                         nothing=int(((first >= k) & (first < k + 3)).sum())))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", type=int, default=40)
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args(argv)
    done = Parallel(n_jobs=args.jobs)(
        delayed(task)(kind, n, seed) for kind in KINDS for n in (500, 2000, 8000) for seed in range(args.tables)
    )
    rows = pd.DataFrame([row for part in done for row in part])
    RESULTS.mkdir(exist_ok=True)
    rows.to_csv(RESULTS / "uninformative_columns.csv", index=False)
    print(rows.pivot_table(index=["kind", "n"], columns="ranker", values=["real", "nothing"], sort=False).round(2).to_string())


if __name__ == "__main__":
    main()
