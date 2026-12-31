"""Should the error rate of the refinement tests be divided by the number of columns?

Tables with 5 real float columns, 5 nominal code columns with 100 levels and a weak or medium effect and *m* integer
noise columns (a quarter each lognormal, Zipf, bell-shaped, uniform). Compares
``refine_alpha=0.01`` per column with 0.01 divided by the number of integer columns.

Usage::

    python -m research.run_table_alpha
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from pymutualinfo import select_features_by_mutual_information

RESULTS = Path(__file__).parent / "results"


def task(n, m, seed, strength):
    rng = np.random.default_rng([n, m, seed])
    y = rng.integers(0, 2, n)
    real = rng.normal(size=(n, 5)) + 0.3 * y[:, None]
    shift = rng.permutation(np.repeat([strength, -strength], 50))
    codes = np.column_stack([
        np.where(rng.random(n) < 0.5 + shift[c] * (2 * y - 1), c, rng.integers(0, 100, n))
        for c in rng.integers(0, 100, (5, n))])
    q = m // 4
    noise = np.column_stack([np.round(20 * rng.lognormal(size=(n, q))), rng.zipf(1.7, (n, q)).clip(0, 10**6),
                             np.round(60 * rng.normal(size=(n, q))), rng.integers(0, 650, (n, m - 3 * q))])
    X = np.column_stack([real, codes, noise])
    rows = []
    for name, alpha in {"per column": 0.01, "per table": 0.01 / (m + 5), "binned": 0.0, "0.001": 0.001}.items():
        s = select_features_by_mutual_information(X, y, refine_alpha=alpha)
        top = np.argsort(-s, kind="stable")[:10]
        rows.append(dict(codes=strength, n=n, noise_columns=m, rule=name, noise_first=float(top[0] >= 10),
                         real_in_top10=float((top < 5).sum()), codes_in_top10=float(((top >= 5) & (top < 10)).sum())))
    return rows


def main():
    out = Parallel(n_jobs=8)(delayed(task)(n, m, s, c) for c in (0.12, 0.2) for n in (1000, 3000, 10000) for m in (12, 100, 500) for s in range(60))
    table = pd.DataFrame([r for rs in out for r in rs]).groupby(["codes", "n", "noise_columns", "rule"]).mean()
    table.round(3).reset_index().to_csv(RESULTS / "table_alpha.csv", index=False)
    print(table.round(2).unstack("rule").to_string())


if __name__ == "__main__":
    main()
