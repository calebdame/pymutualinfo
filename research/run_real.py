"""Real datasets: held-out performance of a model on the top k columns of each ranking.

5-fold cross-validation; the ranking sees only the training rows. The model is
scikit-learn's histogram gradient boosting, the score ROC AUC (one against the rest for
several classes) or R2.

Usage::

    python -m research.run_real --tag NAME [--configs "a;b"] [--data "x;y"|final] [--jobs 6]
"""

from __future__ import annotations

import argparse
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

RESULTS = Path(__file__).parent / "results"

CONFIGS = {
    "default": {},
    "one bin count": dict(refine_factors=()),
    "one bin count, cbrt": dict(n_bins="cbrt"),
    "one bin count, 2cbrt": dict(n_bins="2cbrt"),
    "integers binned": dict(discrete_features="binned"),
    "alpha 0.001": dict(refine_alpha=0.001),
    "alpha 0.05": dict(refine_alpha=0.05),
}
KS = (5, 10)


def rankings(X, y, target_type, names, only):
    """Yield ``(config, ranker, ranking)`` for one training set."""
    import pymutualinfo as pmi

    rankers = {
        "mi": lambda **kw: np.argsort(-pmi.select_features_by_mutual_information(X, y, **kw), kind="stable"),
        "mrmr": lambda **kw: pmi.select_features_by_mrmr(X, y, k_features=max(KS), **kw),
        "cmim": lambda **kw: pmi.select_features_by_cmim(X, y, k_features=max(KS), **kw),
        "jmi": lambda **kw: pmi.select_features_by_jmi(X, y, k_features=max(KS), **kw),
    }
    text = [not pd.api.types.is_numeric_dtype(t) for t in X.dtypes]
    for name in names:
        kw = dict(CONFIGS[name], target_type=target_type, encoding="label")
        if kw.get("discrete_features") == "binned":
            kw["discrete_features"] = np.array(text)
        for ranker in only:
            yield name, ranker, rankers[ranker](**kw)


def references(X, y, target_type, seed):
    import pymutualinfo as pmi

    coded = X.copy()
    text = [not pd.api.types.is_numeric_dtype(t) for t in X.dtypes]
    for column in X.columns[text]:
        coded[column] = pd.factorize(X[column])[0]
    coded = coded.astype(float)
    coded = coded.fillna(coded.median()).fillna(0.0)  # 0 for a column without any value
    yield "sklearn KSG", "mi", np.argsort(-pmi.ksg_mutual_information(
        coded, y, target_type=target_type, discrete_features=np.array(text), random_state=0), kind="stable")
    yield "random", "mi", np.random.default_rng(seed).permutation(X.shape[1])


def fold_task(dataset, fold, names, with_references, only):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.metrics import r2_score, roc_auc_score
    from sklearn.model_selection import KFold, StratifiedKFold

    from .validation import load_real

    warnings.filterwarnings("ignore")
    X, y, target_type = load_real(dataset)
    regression = target_type == "continuous"
    splitter = (KFold if regression else StratifiedKFold)(5, shuffle=True, random_state=0)
    train, test = list(splitter.split(X, y))[fold]
    X_train, X_test = X.iloc[train], X.iloc[test]
    ranked = list(rankings(X_train, y[train], target_type, names, only))
    if with_references:
        ranked += list(references(X_train, y[train], target_type, fold))
    coded = X.copy()
    for column in X.columns:
        if not pd.api.types.is_numeric_dtype(X[column].dtype):
            coded[column] = pd.factorize(X[column])[0]
    values = coded.to_numpy(float)
    rows, cache = [], {}
    for name, ranker, ranking in ranked:
        for k in KS:
            cols = tuple(sorted(int(c) for c in ranking[:k]))
            if cols not in cache:
                if regression:
                    model = HistGradientBoostingRegressor(random_state=0).fit(values[train][:, cols], y[train])
                    cache[cols] = r2_score(y[test], model.predict(values[test][:, cols]))
                else:
                    model = HistGradientBoostingClassifier(random_state=0).fit(values[train][:, cols], y[train])
                    p = model.predict_proba(values[test][:, cols])
                    cache[cols] = roc_auc_score(y[test], p[:, 1] if p.shape[1] == 2 else p, multi_class="ovr")
            rows.append(dict(dataset=dataset, fold=fold, config=name, ranker=ranker, k=k, score=cache[cols]))
    return rows


def summarise(rows: pd.DataFrame, reference: str) -> pd.DataFrame:
    """Mean score per configuration and ranker, and the difference over datasets."""
    cells = rows.groupby(["config", "ranker", "k", "dataset"]).score.mean().unstack("config")
    diff = cells.sub(cells[reference], axis=0)
    by_data = diff.groupby(["ranker", "dataset"]).mean()
    out = by_data.groupby("ranker").agg(["mean", lambda d: 1.96 * d.std() / np.sqrt(d.count())])
    return out.rename(columns={"<lambda_0>": "+-"}).T


def main(argv=None):
    from .validation import REAL, REAL_FINAL

    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--configs", default="default")
    ap.add_argument("--data", default=";".join(REAL))
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--rankers", default="mi,mrmr,cmim,jmi")
    ap.add_argument("--references", action="store_true")
    args = ap.parse_args(argv)
    os.environ["OMP_NUM_THREADS"] = "1"
    t0 = time.perf_counter()
    names = args.configs.split(";")
    data = list(REAL_FINAL) if args.data == "final" else args.data.split(";")
    tasks = [(d, f, names, args.references, args.rankers.split(",")) for d in data for f in range(5)]
    out = Parallel(n_jobs=args.jobs)(delayed(fold_task)(*t) for t in tasks)
    rows = pd.DataFrame([r for rs in out for r in rs])
    RESULTS.mkdir(exist_ok=True)
    rows.round(5).to_csv(RESULTS / f"real_{args.tag}.csv", index=False)
    pd.set_option("display.width", 200)
    print(rows.pivot_table(index=["dataset", "ranker"], columns=["k", "config"], values="score").round(3).to_string())
    if len(names) > 1:
        print(summarise(rows, names[0]).round(4).to_string())
    if args.references:
        # Rankings by MI only: the package against the references.
        cells = rows[rows.ranker == "mi"].groupby(["config", "k", "dataset"]).score.mean().unstack("config")
        print("\nmean rank (1 is best):\n", cells.rank(axis=1, ascending=False).mean().round(2).to_string())
        difference = cells.sub(cells["sklearn KSG"], axis=0).groupby("dataset").mean()
        half = 1.96 * difference.std() / np.sqrt(len(difference))
        print("\nagainst scikit-learn KSG:\n", pd.DataFrame({"mean": difference.mean(), "+-": half,
              "better": (difference > 0.005).sum(), "worse": (difference < -0.005).sum()}).round(4).to_string())
    print(f"done in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
