"""When should an integer column with many levels count as categories?

``discrete_features="auto"`` compares two views of such a column: its values as
categories, or rank bins. This script compares rules for the choice:

``max``
    The view with the larger estimate (the rule up to version 0.3).
``chi2:c``
    Categories only if they win by more than ``c`` null standard deviations,
    ``sqrt(df / 2) / n`` with the degrees of freedom of the occupied table.
``perm:c``
    The same margin with the standard deviation of 10 permutations.
``significant:c``
    The larger view, but categories only if their own estimate is more than ``c``
    permutation standard deviations above the permutation mean.
``binned`` / ``categories``
    Always one view.

Parts:

``noise``
    How often an integer noise column with ``max(40, n / 4)`` levels outranks a
    weak real float column (true MI 0.0018 nats, binary target).
``power``
    Share of the true MI kept for nominal codes with 100 levels, by signal
    strength.
``mixed``
    Mixed-cardinality ranking benchmark of :mod:`research.run_discrete`.
``main``
    Mixed scenarios of :mod:`research.run_ranking` (ordinal integers).

Usage::

    python -m research.run_integer_views --preset ci|full
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import pymutualinfo.mutual_information as mi

from .datasets import make_dataset
from .run_discrete import make_nb_dataset, nb_categorical, nb_truth_categorical
from .run_ranking import ranking_metrics

RESULTS = Path(__file__).parent / "results"
RULES = ["max", "chi2:1", "chi2:2", "chi2:3", "chi2:4", "perm:2", "perm:3", "significant:2",
         "significant:3", "binned", "categories"]
_CHI2_SPREAD = mi._null_spread


def _permutation_null(feature, target, n_shuffles=10):
    rng = np.random.default_rng(1)
    null = [mi._mi_discrete(feature, rng.permutation(target), correction="none")
            for _ in range(n_shuffles)]
    return float(np.mean(null)), max(float(np.std(null, ddof=1)), 1e-9)


def _not_significant(feature, target, z):
    mean, sd = _permutation_null(feature, target)
    plugin = mi._mi_discrete(feature, target, correction="none")
    return 0.0 if plugin - mean > z * sd else np.inf


def scores(X, y, target_type, rule):
    """Unclipped public scores under *rule*."""
    kind, _, margin = rule.partition(":")
    discrete = {"binned": False, "categories": True}.get(kind)
    if kind == "categories":  # integer columns only
        discrete = np.array([np.array_equal(c, np.round(c)) for c in X.T])
    mi.CATEGORY_VIEW_MARGIN = float(margin or 0)
    if kind == "perm":
        mi._null_spread = lambda f, t: _permutation_null(f, t)[1]
    elif kind == "significant":
        mi.CATEGORY_VIEW_MARGIN = 1.0
        mi._null_spread = lambda f, t: _not_significant(f, t, float(margin))
    else:
        mi._null_spread = _CHI2_SPREAD
    return mi._unclipped_scores(
        X, y, target_type=target_type, n_jobs=None, verbose=None, sample=1.0, random_state=None,
        encoding=None, backend="joblib", binning=None, n_bins=None, bias_correction=None,
        discrete_features=discrete,
    )


def noise_task(n, seed):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = np.column_stack([rng.normal(size=n) + 0.12 * y, rng.integers(0, max(40, n // 4), n),
                         rng.normal(size=n)])
    rows = []
    for rule in RULES:
        weak, integer, noise = scores(X, y, "binary", rule)
        rows.append(dict(part="noise", n=n, case="", rule=rule, noise_wins=float(integer > weak),
                         integer_noise=integer, float_noise=noise))
    return rows


def power_task(n, strength, seed):
    rng = np.random.default_rng(seed)
    pis = nb_categorical(100, 2, strength, rng)
    y = rng.integers(0, 2, n)
    x = (rng.random(n)[:, None] > np.cumsum(pis, axis=1)[y]).sum(axis=1).astype(float)
    truth = nb_truth_categorical(pis, np.array([0.5, 0.5]))
    return [dict(part="power", n=n, case=f"strength {strength}", rule=rule, truth=truth,
                 estimate=scores(x[:, None], y, "binary", rule)[0]) for rule in RULES]


def mixed_task(n, n_classes, seed):
    X, y, truth, _ = make_nb_dataset(n, seed, n_classes)
    return [dict(part="mixed", n=n, case=f"{n_classes} classes", rule=rule,
                 **ranking_metrics(scores(X, y, "classification", rule), truth)) for rule in RULES]


def main_task(n, scenario, target, seed):
    ds = make_dataset(scenario, n, seed, target=target)
    return [dict(part="main", n=n, case=f"{scenario}, {target}", rule=rule,
                 **ranking_metrics(scores(ds.X, ds.y, ds.target_type, rule), ds.truth))
            for rule in RULES]


PRESETS = {
    "ci": dict(noise_ns=[500, 2000], noise_seeds=range(20), ns=[300, 3000], seeds=range(3)),
    "full": dict(noise_ns=[500, 2000, 5000, 20000], noise_seeds=range(300),
                 ns=[300, 1000, 3000, 10000], seeds=range(12)),
}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="ci", choices=sorted(PRESETS))
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args(argv)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    cfg = PRESETS[args.preset]
    t0 = time.perf_counter()
    tasks = [delayed(noise_task)(n, s) for n in cfg["noise_ns"] for s in cfg["noise_seeds"]]
    tasks += [delayed(power_task)(n, st, s) for n in cfg["ns"] for st in (0.1, 0.2, 0.4, 0.8)
              for s in range(4 * len(cfg["seeds"]))]
    tasks += [delayed(mixed_task)(n, c, s) for n in cfg["ns"] for c in (2, 5) for s in cfg["seeds"]]
    tasks += [delayed(main_task)(n, sc, t, s) for n in cfg["ns"]
              for sc in ("mixed_linear", "mixed_nonlinear")
              for t in ("continuous", "binary", "skewed", "multiclass") for s in cfg["seeds"]]
    rows = pd.DataFrame([r for rs in Parallel(n_jobs=args.jobs)(tasks) for r in rs])
    keys = ["part", "case", "n", "rule"]
    summary = rows.groupby(keys).mean(numeric_only=True).reset_index()
    RESULTS.mkdir(exist_ok=True)
    summary.round(6).to_csv(RESULTS / f"integer_views_{args.preset}.csv", index=False)

    def show(part, column, by="n"):
        table = summary[summary.part == part].pivot_table(index="rule", columns=by, values=column)
        table = pd.concat([table, table.mean(axis=1).rename("mean")], axis=1).reindex(RULES)
        print(f"\n{part}: {column}\n{table.round(4).to_string()}")

    for column in ("noise_wins", "integer_noise"):
        show("noise", column)
    summary["share"] = summary.estimate / summary.truth
    show("power", "share", ["case", "n"])
    for part in ("mixed", "main"):
        for column in ("spearman", "precision_at_k"):
            show(part, column)
    print(f"done in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
