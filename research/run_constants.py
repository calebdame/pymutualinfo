"""Compare candidate rules for the estimator's constants on tuning or validation data.

``--data tuning`` uses the generators the present defaults were chosen on: the ranking
benchmark (``main``) and the mixed-cardinality benchmark (``mixed``). ``--data
validation`` uses :mod:`research.validation`.

Decision rule, written down before the validation data was scored: the tuning data
favours error rate 0.01 and 3 starting bins. ``adaptive 0.01, from 3`` replaces the
fixed bin count if it beats ``test 0.01`` in Spearman on the validation data with a 95%
interval above 0; otherwise ``test 0.01`` is the new default. A derived rule replaces a
tuned one unless its interval lies below 0.

Outcome of the first validation run (seeds 0-19): the adaptive rule lost to the fixed
count, so the fixed count stays. The run also exposed a flaw in ``first test 0.01``: it
switched nearly unique amounts to categories whenever the test was significant, although
the estimate got worse. ``test`` now also needs the larger estimate. Because that change
was made after looking at the validation data, the final comparison uses fresh draws
(``--confirm``, seeds 20-59).

Bin count, decided on the tuning data (``main``, ``mixed`` and the new ``fine`` scenario)
before the held-back data was scored: ``refine x2, x4, x8``. It keeps the count
``half_cbrt`` unless 2, 4 or 8 times as many bins are informative within the first bins
(error rate 0.01, shared) and have the larger corrected MI. It becomes the default if, on
the held-back data (``--data holdout``, run once), its 95% interval against ``test 0.01``
stays above -0.005 in Spearman for the smooth shapes and lies above 0 for the fine ones,
and if real datasets do not get significantly worse. Otherwise the single count stays.

Outcome on the held-back data: +0.003 +- 0.002 (smooth) and +0.085 +- 0.009 (fine), so the
rule became the default. ``run_table_alpha`` then showed that an error rate of 0.01 per
column lets noise take the first place in tables with hundreds of integer columns; the
default is 0.001, fewer than one false refinement in 1000 columns. ``--data holdout
--confirm`` (seeds 300-339) is the check of that final rule on fresh draws, run once.

Usage::

    python -m research.run_constants --data tuning|validation [--preset ci|full]
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .candidates import score
from .run_ranking import ranking_metrics

RESULTS = Path(__file__).parent / "results"

NEW = dict(correction="exact", integers="test", max_categories=0)
CONFIGS = {
    "first test 0.01": dict(NEW, alpha=0.01, only_test=True),
    "current": dict(),
    "exact expectation": dict(correction="exact"),
    "shuffle_mean": dict(correction="shuffle_mean"),
    "test 0.05, 32": dict(correction="exact", integers="test", alpha=0.05),
    "test 0.01, 32": dict(correction="exact", integers="test", alpha=0.01),
    "test 0.05": dict(NEW, alpha=0.05),
    "test 0.01": dict(NEW, alpha=0.01),
    "test 0.001": dict(NEW, alpha=0.001),
    **{f"bins {b}": dict(NEW, bins=b) for b in (
        "k=4", "k=8", "cbrt", "2cbrt", "accurate", "balance:0.01", "balance:0.03", "balance:0.1", "balance:0.3",
        "0.15n^2/5", "0.2n^2/5", "0.3n^2/5")},
    **{f"adaptive {a}, from {s}": dict(NEW, adaptive=a, start=s)
       for a in (0.05, 0.01, 0.001) for s in (3, 4)},
    **{f"adaptive {a}, from {s}": dict(NEW, adaptive=a, alpha=a, start=s)
       for a in (0.05, 0.01) for s in (2, 3)},
    **{f"adaptive 0.01, from 3, target {b}": dict(NEW, adaptive=0.01, start=3, target_bins=b)
       for b in ("k=3", "k=5", "k=8", "cbrt", "balance:0.03")},
}


#: The study of the bin count: one count for all columns, or finer bins where a test
#: finds something in them.
CONFIGS.update({
    "refine": dict(NEW, refine=0.01),
    "refine 0.001": dict(NEW, refine=0.001),
    "refine 0.05": dict(NEW, refine=0.05),
    "refine x4": dict(NEW, refine=0.01, factors=(4,)),
    "refine x2, x4": dict(NEW, refine=0.01, factors=(2, 4)),
    "refine x4, x16": dict(NEW, refine=0.01, factors=(4, 16)),
    "refine x2, x4, x8": dict(NEW, refine=0.01, factors=(2, 4, 8)),
    "refine x2, x4, x8 at 0.001": dict(NEW, refine=0.001, alpha=0.001, factors=(2, 4, 8)),
    "refine, target cbrt": dict(NEW, refine=0.01, target_bins="cbrt"),
    "refine, target 2cbrt": dict(NEW, refine=0.01, target_bins="2cbrt"),
    "refine from k=4": dict(NEW, refine=0.01, bins="k=4"),
    "refine from cbrt": dict(NEW, refine=0.01, bins="cbrt"),
})
BIN_STUDY = ["test 0.01", "bins k=8", "bins cbrt", "bins 2cbrt", "bins accurate", "refine", "refine 0.001",
             "refine 0.05", "refine x4", "refine x2, x4", "refine x4, x16", "refine x2, x4, x8",
             "refine, target cbrt", "refine, target 2cbrt", "refine from k=4", "refine from cbrt",
             "adaptive 0.01, from 4"]


def noise_task(n, seed, names):
    """Does an integer noise column with many levels outrank a weak real feature?"""
    rng = np.random.default_rng([7, n, seed])
    y = rng.integers(0, 2, n)
    X = np.column_stack([rng.normal(size=n) + 0.12 * y, rng.integers(0, max(40, n // 4), n)]).astype(float)
    out = []
    for name in names:
        weak, noise = score(X, y, "classification", **CONFIGS[name])
        out.append(dict(n=n, config=name, wins=float(noise > weak)))
    return out


def load(data, source, n, seed):
    if data in {"validation", "holdout"}:
        from .validation import make_validation

        family, _, target = source.rpartition("/")
        d = make_validation(target, n, seed, family=family or "smooth")
        return d.X, d.y, d.target_type, d.truth
    if source.startswith("mixed "):
        from .run_discrete import make_nb_dataset

        X, y, truth, _ = make_nb_dataset(n, seed, int(source.split()[1]))
        return X, y, "classification", truth
    from .datasets import make_dataset

    scenario, target = source.split("/")
    d = make_dataset(scenario, n, seed, target=target)
    return d.X, d.y, d.target_type, d.truth


def task(data, source, n, seed, names):
    X, y, target_type, truth = load(data, source, n, seed)
    rows = []
    for name in names:
        t0 = time.perf_counter()
        s = score(X, y, target_type, **CONFIGS[name])
        m = ranking_metrics(s, truth)
        rows.append(dict(source=source, n=n, seed=seed, config=name, spearman=m["spearman"],
                         precision=m["precision_at_k"], ndcg=m["ndcg10"],
                         rmse=float(np.sqrt(np.mean((np.maximum(s, 0) - truth) ** 2))),
                         log_rmse=float(np.sqrt(np.mean((np.log(np.maximum(s, 0) + 1 / n) - np.log(truth + 1 / n)) ** 2))),
                         seconds=time.perf_counter() - t0))
    return rows


def sources(data, full, confirm=False):
    if data == "fine":
        sizes, seeds = ((300, 1000, 3000, 10000), range(10)) if full else ((1000,), range(2))
        return [(f"fine/{t}", n, s) for n in sizes for t in ("continuous", "binary", "multiclass") for s in seeds]
    if data == "holdout":
        from .validation import TARGETS

        sizes, seeds = ((250, 800, 3000, 12000), range(300, 340) if confirm else range(200, 225)) if full else ((800,), range(200, 202))
        return [(f"{f}/{t}", n, s) for n in sizes for f in ("smooth", "fine") for t in TARGETS for s in seeds]
    if data == "validation":
        from .validation import SEEDS, SIZES, TARGETS

        sizes, seeds = (SIZES, range(20, 60) if confirm else SEEDS) if full else (SIZES[1:3], range(2))
        return [(t, n, s) for n in sizes for t in TARGETS for s in seeds]
    sizes, seeds = ((300, 1000, 3000, 10000), range(6)) if full else ((1000,), range(2))
    names = [f"{a}/{b}" for a in ("gauss_linear", "mixed_linear", "mixed_nonlinear", "heavy_tails")
             for b in ("continuous", "binary", "multiclass")] + ["mixed 2", "mixed 5"] * 1
    return [(t, n, s) for n in sizes for t in names for s in (range(4 * len(seeds)) if t.startswith("mixed ") else seeds)]


def paired(rows, metric, reference, by=None):
    """Mean difference to *reference* over datasets, with a 95% interval."""
    wide = rows.pivot_table(index=["source", "n", "seed"], columns="config", values=metric)
    diff = wide.sub(wide[reference], axis=0)
    out = pd.DataFrame({"mean": wide.mean(), "difference": diff.mean(),
                        "+-": 1.96 * diff.std() / np.sqrt(len(diff))})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["tuning", "validation", "fine", "holdout"], default="tuning")
    ap.add_argument("--preset", choices=["ci", "full"], default="ci")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--confirm", action="store_true", help="fresh validation draws (seeds 20-59)")
    ap.add_argument("--configs", help="subset, separated by semicolons")
    args = ap.parse_args(argv)
    os.environ["OMP_NUM_THREADS"] = "1"
    names = args.configs.split(";") if args.configs else list(CONFIGS)
    if names == ["bins"]:
        names = BIN_STUDY
    t0 = time.perf_counter()
    tasks = sorted(sources(args.data, args.preset == "full", args.confirm), key=lambda t: -t[1])
    out = Parallel(n_jobs=args.jobs)(delayed(task)(args.data, *t, names) for t in tasks)
    rows = pd.DataFrame([r for rs in out for r in rs])
    RESULTS.mkdir(exist_ok=True)
    tag = args.data + "_confirm" * args.confirm
    if names == BIN_STUDY:
        tag += "_bins"
    rows.round(6).to_csv(RESULTS / f"constants_{tag}_{args.preset}.csv.gz", index=False)
    pd.set_option("display.width", 220)
    groups = {"all": rows}
    if args.data == "tuning":
        mixed = rows.source.str.startswith("mixed ")
        groups = {"main": rows[~mixed], "mixed-cardinality": rows[mixed]}
    if args.data == "holdout":
        groups = {f: rows[rows.source.str.startswith(f)] for f in ("smooth", "fine")}
    for label, part in groups.items():
        for metric in ("spearman", "precision", "rmse"):
            table = paired(part, metric, names[0]).reindex(names)
            table = table.join(part.pivot_table(index="config", columns="n", values=metric))
            print(f"\n{label}: {metric}\n{table.round(4).to_string()}")
    if args.data == "tuning":
        sizes = (500, 2000, 5000, 20000) if args.preset == "full" else (500,)
        out = Parallel(n_jobs=args.jobs)(delayed(noise_task)(n, s, names) for n in sizes for s in range(400))
        wins = pd.DataFrame([r for rs in out for r in rs]).pivot_table(index="config", columns="n", values="wins")
        print(f"\ninteger noise beats a weak feature\n{wins.reindex(names).round(3).to_string()}")
    print(rows.groupby("config").seconds.mean().reindex(names).round(3).to_string())
    print(f"{len(tasks)} datasets in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
