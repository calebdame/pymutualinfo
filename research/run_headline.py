"""The published comparison with scikit-learn's estimator, on data used for nothing else.

Fresh draws (seeds 500-539) of the synthetic validation data in :mod:`research.validation`:
18 informative and 18 noise columns of mixed kinds with exact MI, four kinds of target,
250 to 12,000 rows. ``smooth`` has monotone, U-, X- and slowly periodic shapes, ``fine``
2 to 13 waves and effects at the end of the range.

scikit-learn's estimator (KSG, 3 neighbours) runs through ``ksg_mutual_information``, which
returns the same numbers faster. The nominal columns are declared discrete for it. A second
setting also declares counts and columns with a few ordered levels discrete. Missing values,
which it rejects, are replaced by the column median.

Usage::

    python -m research.run_headline [--tag NAME] [--jobs 8] [--no-ksg]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .run_ranking import ranking_metrics
from .validation import TARGETS, make_validation

RESULTS = Path(__file__).parent / "results"
SIZES = (250, 800, 3000, 12000)


def task(family, target, n, seed, with_ksg):
    from scipy.stats import rankdata

    import pymutualinfo as pmi

    d = make_validation(target, n, seed, family=family)
    methods = {"pymutualinfo": lambda: pmi.select_features_by_mutual_information(d.X, d.y, target_type=d.target_type)}
    if with_ksg:
        filled = np.where(np.isnan(d.X), np.nanmedian(d.X, axis=0), d.X)
        ranks = np.apply_along_axis(rankdata, 0, filled)
        y_ranks = rankdata(d.y) if d.target_type == "continuous" else d.y
        options = dict(target_type=d.target_type, discrete_features=d.nominal, random_state=0)
        methods["scikit-learn KSG"] = lambda: pmi.ksg_mutual_information(filled, d.y, **options)
        few = d.nominal | np.isin(d.kind, ["counts", "ordinal"])
        more = dict(options, discrete_features=few)
        methods["scikit-learn KSG, counts discrete"] = lambda: pmi.ksg_mutual_information(filled, d.y, **more)
        methods["scikit-learn KSG on ranks"] = lambda: pmi.ksg_mutual_information(ranks, y_ranks, **options)
    rows = []
    for name, score in methods.items():
        s = score()
        m = ranking_metrics(s, d.truth)
        rows.append(dict(family=family, target=target, n=n, seed=seed, method=name, spearman=m["spearman"],
                         precision=m["precision_at_k"], rmse=float(np.sqrt(np.mean((s - d.truth) ** 2)))))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="headline")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--no-ksg", action="store_true")
    args = ap.parse_args(argv)
    out = Parallel(n_jobs=args.jobs)(delayed(task)(f, t, n, s, not args.no_ksg) for f in ("smooth", "fine")
                                     for t in TARGETS for n in SIZES for s in range(500, 540))
    rows = pd.DataFrame([r for rs in out for r in rs])
    RESULTS.mkdir(exist_ok=True)
    rows.round(5).to_csv(RESULTS / f"{args.tag}.csv.gz", index=False)
    pd.set_option("display.width", 200)
    print(rows.groupby(["family", "method"])[["spearman", "precision", "rmse"]].mean().round(4).to_string())
    print(rows.pivot_table(index=["family", "method"], columns="n", values="spearman").round(3).to_string())
    print(rows.pivot_table(index=["family", "method"], columns="target", values="spearman").round(3).to_string())
    if not args.no_ksg:
        wide = rows.pivot_table(index=["family", "target", "n", "seed"], columns="method", values="spearman")
        diff = wide.sub(wide["scikit-learn KSG"], axis=0)
        print((diff.groupby("family").agg(["mean", lambda d: 1.96 * d.std() / np.sqrt(len(d))])).round(4).to_string())


if __name__ == "__main__":
    main()
