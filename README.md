# pymutualinfo

[![License: BSD-3-Clause](https://img.shields.io/badge/license-BSD--3--Clause-blue.svg)](https://github.com/calebdame/pymutualinfo/blob/main/LICENSE)

Fast, accurate mutual information for ranking and selecting features in tabular data,
with redundancy-aware selectors (mRMR, CMIM, JMI) and native support for NaN and
string columns.

## Install

```bash
pip install pymutualinfo
```

Requires Python 3.10 or newer. Dependencies: NumPy, SciPy, pandas, scikit-learn,
joblib and tqdm. polars is optional (`pip install "pymutualinfo[polars]"`) and is only
used when you pass polars objects.

## Quick start

```python
from pymutualinfo import select_features_by_mutual_information, select_features_by_mrmr

scores = select_features_by_mutual_information(X, y, target_type="binary")  # MI per column, in nats
order = select_features_by_mrmr(X, y, target_type="binary")                  # column indices, best first
```

`X` is a pandas or polars DataFrame or a 2-D NumPy array and `y` the target. Use
`target_type="classification"` for multiclass labels and `"continuous"` for regression
targets.

## Why pymutualinfo

**Orders features by their information.** 640 synthetic datasets with known MI, drawn for this
comparison and used for nothing else: heavy tails, point masses, counts, codes, missing values,
rare classes, 250 to 12,000 rows, half of the columns noise.

| | Spearman with the true order | Precision@k |
|---|---|---|
| **pymutualinfo (default)** | **0.78** | **0.80** |
| pymutualinfo 0.3.0 | 0.74 | 0.78 |
| scikit-learn `mutual_info_*` | 0.63 | 0.72 |
| scikit-learn on rank-transformed columns | 0.64 | 0.72 |

On another 640 datasets with periodic effects and effects in a narrow range, all of them do worse: 0.51,
0.39, 0.43 and 0.44. The default sees about 8 to 16 periods across the range of a column (at 1,000 to
10,000 rows). A finer pattern, such as the day of the week in a column of dates, can score 0; use
`ksg_mutual_information` for those.

On 20 real datasets, a model trained on the best 5 or 10 columns does as well with either
ranking (difference in AUC or R2 0.001 ± 0.002). Choosing the columns with `CMIMSelector` instead
of a plain ranking improves it by 0.020 ± 0.017, `JMISelector` by 0.013 ± 0.016 and `MRMRSelector` by
0.011 ± 0.013.

**Fast.** Against `mutual_info_classif` and `mutual_info_regression`, on an 8-core desktop CPU:

| Case | Time | Speed-up over scikit-learn |
|---|---|---|
| 1e4 rows, 100 columns, class target, one core | 0.04 s | 28x |
| 1e5 rows, 100 columns, class target, one core | 0.21 s | 71x |
| 1e5 rows, 10 columns, continuous target, one core | 0.026 s | 112x |
| 1e6 rows, 100 columns, 8 threads against 8 processes | 0.93 s | 32x |
| Discrete columns and a discrete target | | 1x to 4x |

If you need scikit-learn's own numbers, `ksg_mutual_information` returns them 3 to 9 times faster.

**Takes real-world data as is.** pandas and polars tables work directly, including
nullable, date and duration columns. Missing values form their own category, string and
categorical columns are encoded when you pass `encoding="label"` or `"frequency"`, and
integer columns are treated as ordinal values, or as categories where that clearly
carries more information.
scikit-learn's estimators accept neither NaN nor strings.

**Selects features, not just scores them.** mRMR, CMIM and JMI weigh what a column adds to
the ones already chosen, so near-duplicate columns do not crowd out independent signals. Prefer CMIM or
JMI: mRMR does not see that a column matters only together with another one.
`search_feature_pairs` searches all column pairs, also in tables with thousands of
columns, for patterns such as XOR in which neither column is informative alone, and gives
p-values that account for the search.

**Says which columns matter at all.** `mutual_information_test` adds a p-value to every score:

```python
from pymutualinfo import mutual_information_test

table = mutual_information_test(X, y, target_type="binary")  # feature, score, p_value, p_adjusted
informative = table.loc[table["p_adjusted"] <= 0.05, "feature"]
```

`p_adjusted` accounts for the number of columns: with the default (Holm), the chance of one or more
false columns in the list is at most 5%. See
[P-values for features](https://github.com/calebdame/pymutualinfo/blob/main/docs/significance.md).

The full results, their limits and the commands that reproduce them are in
[benchmarks/RESULTS.md](https://github.com/calebdame/pymutualinfo/blob/main/benchmarks/RESULTS.md)
(speed and accuracy against scikit-learn) and
[research/BINNING.md](https://github.com/calebdame/pymutualinfo/blob/main/research/BINNING.md)
(how the default estimator was chosen, ranking quality, real data).

## scikit-learn pipelines

`FastMISelector`, `MRMRSelector`, `CMIMSelector` and `JMISelector` are scikit-learn
transformers:

```python
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from pymutualinfo import CMIMSelector

pipe = Pipeline([
    ("select", CMIMSelector(k_features=20, target_type="binary")),
    ("model", HistGradientBoostingClassifier()),
])
pipe.fit(X, y)
```

A selector returns the chosen columns as they are, missing values included. This model accepts them;
for one that does not, such as `LogisticRegression`, put an imputer after the selector.

They support `get_support`, `get_feature_names_out` and `set_output(transform="pandas")`;
`scores_` holds the MI of every column. Given a polars DataFrame, `transform` returns one.

`encoding` only affects the scores, so string columns still need encoding for a model that takes numbers:

```python
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.preprocessing import OrdinalEncoder

pipe = Pipeline([
    ("select", CMIMSelector(k_features=20, target_type="binary", encoding="label")),
    ("encode", make_column_transformer(
        (
            OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
            make_column_selector(dtype_exclude="number"),
        ),
        remainder="passthrough",
    )),
    ("model", HistGradientBoostingClassifier()),
])
```

## Choosing settings

The defaults are tuned for ranking and selecting features. For accurate absolute MI
values at n >= 5000, use `n_bins="accurate"`. For small samples with very strong
dependence, the nearest-neighbour estimator `ksg_mutual_information` is more accurate; it
returns the numbers of scikit-learn's `mutual_info_regression` and `mutual_info_classif`,
several times faster. The
[settings-by-goal table](https://github.com/calebdame/pymutualinfo/blob/main/docs/mutual_information.md#which-settings-for-which-goal)
covers these cases and the binning, bias-correction and integer-column options.

**Wide tables.** For more than about 1,000 columns, divide `refine_alpha` by their number:

```python
scores = select_features_by_mutual_information(X, y, refine_alpha=0.01 / X.shape[1])
```

The default lets about 1 noise column in 1,000 use finer bins, and those few can score high. In
tables with 10 real columns, that many of the first 10 columns are real:

| Rows | Columns | Default | `refine_alpha=0.01 / columns` |
|---|---|---|---|
| 300 | 1,000 | 5.3 | 5.5 |
| 300 | 10,000 | 2.5 | 3.8 |
| 2,000 | 1,000 | 9.5 | 9.7 |
| 2,000 | 10,000 | 8.0 | 9.2 |

The price is that narrow effects and weak category codes need more rows to be seen.

## Documentation

- [Mutual information](https://github.com/calebdame/pymutualinfo/blob/main/docs/mutual_information.md):
  `select_features_by_mutual_information`, `pairwise_mutual_information`,
  `select_features_by_mrmr`, `ksg_mutual_information` and the estimator options.
- [Feature selection](https://github.com/calebdame/pymutualinfo/blob/main/docs/feature_selection.md):
  CMIM, JMI, interaction information, the pair search and the scikit-learn selectors.
- [P-values for features](https://github.com/calebdame/pymutualinfo/blob/main/docs/significance.md):
  `mutual_information_test`.
- [Encoding](https://github.com/calebdame/pymutualinfo/blob/main/docs/encoding.md) and
  [utilities](https://github.com/calebdame/pymutualinfo/blob/main/docs/utils.md).
- [Changelog](https://github.com/calebdame/pymutualinfo/blob/main/CHANGELOG.md).

## Leak-free modeling

Selecting features on the full dataset and then evaluating on the same rows overstates
performance. The companion package
[outofsample](https://github.com/calebdame/outofsample) (`pip install outofsample`)
wraps scikit-learn estimators and pipelines, including a pymutualinfo selector step, so that
every row is predicted by a model that never saw it.

## Upgrading from older versions

**From 0.3.0.** Scores change, and no option gives the 0.3.0 scores back exactly. Fit selectors again and
set thresholds on scores, such as `min_relevance`, again. The
[upgrade notes](https://github.com/calebdame/pymutualinfo/blob/main/CHANGELOG.md#upgrading-from-030)
list what to check.

**From 0.2.0 and 0.1.x.** Earlier versions were imported as `fast_mi` (0.1.x) and `fastmi` (0.2.0). Since
0.3.0 the only import name is `pymutualinfo`. `binning="fd", bias_correction="shuffle"` gives the
scores of 0.1.x, except for columns with missing values.

## License

BSD 3-Clause. See [LICENSE](https://github.com/calebdame/pymutualinfo/blob/main/LICENSE).
