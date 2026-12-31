# Feature Selection Algorithms

The `pymutualinfo.feature_selection` module implements wrappers around the
mutual‑information routines to perform greedy feature ranking.  The following
methods are provided:

* `select_features_by_mrmr`
* `select_features_by_cmim`
* `select_features_by_jmi`

In addition to the function APIs, scikit‑learn compatible transformers are
available in `pymutualinfo.sklearn`:

* `FastMISelector`
* `MRMRSelector`
* `CMIMSelector`
* `JMISelector`

Each function or class returns a ranking of feature indices from most to least
important, and the classes follow the `BaseEstimator`/`TransformerMixin` API so
they can be dropped into an `sklearn.pipeline.Pipeline`.

## Examples

```python
import pandas as pd
from pymutualinfo.feature_selection import (
    select_features_by_cmim,
    select_features_by_jmi,
)
from pymutualinfo.mutual_information import select_features_by_mrmr

X = pd.DataFrame({
    "x1": [0, 1, 1, 0],
    "x2": [1, 2, 1, 0],
    "x3": [0, 0, 1, 1],
})
y = pd.Series([0, 1, 1, 0])

print(select_features_by_mrmr(X, y, target_type="binary"))
print(select_features_by_cmim(X, y, target_type="binary"))
print(select_features_by_jmi(X, y, target_type="binary"))
```

All three functions return a ranking of columns from the most to the least
useful feature.  While the chosen order may differ slightly depending on the
criterion, relevant features tend to appear before redundant ones.

## Pipeline Example

The selectors can also be used as transformers inside a scikit‑learn pipeline:

```python
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import pandas as pd
from pymutualinfo.sklearn import CMIMSelector

X = pd.DataFrame({
    "x1": [0, 1, 1, 0],
    "x2": [1, 2, 1, 0],
    "x3": [0, 0, 1, 1],
})
y = pd.Series([0, 1, 1, 0])

pipe = Pipeline([
    ("select", CMIMSelector(k_features=2, target_type="binary")),
    ("model", LogisticRegression()),
])
pipe.fit(X, y)
```

Here `CMIMSelector` performs feature ranking before passing the selected
columns to the classifier.

`transform` returns the selected columns best first. `ranking_` holds the full ranking
as column indices, and `get_support()` gives the usual mask in column order. After
fitting on a DataFrame, `transform` checks that the column names and their order match
and raises an error otherwise. A polars DataFrame comes back as a polars DataFrame;
`set_output(transform="pandas")` or, from scikit-learn 1.4 on, `"polars"` overrides that.

`FastMISelector(estimator="ksg", n_neighbors=3)` ranks with the nearest-neighbour
estimator [`ksg_mutual_information`](mutual_information.md#ksg_mutual_information)
instead of the histogram estimator. It is slower and rejects missing values; `binning`,
`n_bins` and `bias_correction` must stay unset. The other three selectors need pairwise
and conditional MI and always use the histogram estimator.

## Ranking only the best features

`select_features_by_mrmr`, `select_features_by_cmim` and `select_features_by_jmi` accept
`k_features`. The ranking then stops after that many features. It is the start of the
full ranking, but only the pairs that these choices need are scored: about
`k_features * p` pairs instead of `p * p / 2`. For the best 20 of 2000 columns this is
about 50 times less work.

```python
top20 = select_features_by_mrmr(X, y, target_type="binary", k_features=20)
```

- `None` (default) ranks every column.
- With `return_scores=True`, mRMR and CMIM return `NaN` in the redundancy matrix for the
  pairs that were not scored, and JMI returns for a feature outside the ranking the
  score it had when the ranking stopped.
- `min_redundancy` in CMIM needs every pair, so `k_features` saves less there.
- The selectors pass their `k_features` on, so `MRMRSelector(k_features=20)` is fast for
  wide tables. Their `ranking_` then holds `k_features` entries, not all columns.
  `FastMISelector` always ranks all columns.

## Relevance and Redundancy Thresholds

`select_features_by_cmim` can prune the search space by specifying
`min_relevance` and `min_redundancy`. Features whose mutual information with
the target falls below `min_relevance`, or whose maximum pairwise mutual
information with any other feature is below `min_redundancy`, are removed before
the greedy ranking begins. Tightening these thresholds reduces the number of
features that need to be scored and can accelerate execution. However, overly
aggressive filtering may discard weak yet useful predictors and lead to lower
model accuracy, so the values should be chosen with care.

## Target handling

All rankers honour `target_type`. Targets with `"binary"` or `"classification"`
(the default is `"binary"`) are used as class labels as-is: string, categorical
and non-integer labels are supported and classes are never binned. Targets with
`"continuous"` or `"regression"` are discretised with the same binning rule as the
features (by default equal-frequency bins on ranks).
A `UserWarning` is raised when a discrete `target_type` receives non-integer
float values, which usually means `target_type="continuous"` was intended.

## How the criteria compare with the reference definitions

All three rankers are greedy. They pick the feature with the highest score, add it to
the selected set `S`, and repeat. Every MI term uses the bias-corrected discrete
estimator, in nats.

| Method | Reference score for candidate `X` | `pymutualinfo` score |
|---|---|---|
| mRMR (Peng et al., 2005, MID form) | `I(X;Y) - mean_{s in S} I(X;s)` | Same. |
| CMIM (Fleuret, 2004) | `min( I(X;Y), min_{s in S} I(X;Y given s) )` | `I(X;Y)` while `S` is empty, then `min_{s in S} I(X;Y given s)`. The `I(X;Y)` term is not part of the minimum after the first pick. |
| JMI (Yang & Moody, 1999; Brown et al., 2012) | `sum_{s in S} I(X,s;Y)` | `I(X;Y) + sum_{s in S} I(X,s;Y)`. The relevance term stays in the sum. |

Further details:

- **CMIM:** the conditional MI is computed with the chain rule, as
  `I(X;Y given s) = I(X;(Y,s)) - I(X;s)`. Each term is bias-corrected on its own, so
  the difference can be slightly negative.
- **CMIM speed:** scores are updated incrementally against the most recently selected
  feature only. This gives the same result as recomputing the minimum each round.
- **JMI:** the extra relevance term adds a constant per candidate on top of the
  reference sum. It matters most in the first few rounds, while `S` is small. It can
  change the order of features whose joint terms are close. `return_scores=True`
  returns these cumulative scores.

None of these differences are bugs. They are documented here so that results can be
compared with other implementations.

## Interactions

Greedy MI criteria start from `I(X; Y)`, so a pair that is only informative jointly
(XOR) is never picked. `pairwise_interaction_information(X, y)` returns
`S[i, j] = I(X_i, X_j; Y) - I(X_i; Y) - I(X_j; Y)` in nats, with a zero diagonal. It is
positive for synergy and negative for redundancy. It uses the same binning, bias
correction and `discrete_features` options as the other functions. It costs
`p (p - 1) / 2` joint MI evaluations: for p=30, about 0.03 s at n=2e3 and 0.3 s at
n=2e4. `candidates=` restricts the screen to pairs within the given columns.

```python
import numpy as np
from pymutualinfo import pairwise_interaction_information, select_features_by_mutual_information

relevance = select_features_by_mutual_information(X, y)
synergy = pairwise_interaction_information(X, y)
ranking = np.argsort(-np.maximum(relevance, synergy.max(axis=1)))
```

This function scores every pair with the full estimator, which takes minutes for a
thousand columns. For more than about 100 columns, or for p-values, use the search below.

## Searching all pairs

`search_feature_pairs` looks through every pair of columns for information that only the
pair carries. It handles thousands of columns:

```python
from pymutualinfo import search_feature_pairs

pairs = search_feature_pairs(X, y, target_type="binary", n_pairs=20)
```

The result is a pandas DataFrame with one row per pair, strongest evidence first:

| Column | Meaning |
|---|---|
| `feature_1`, `feature_2` | Column names, or positions for an array. |
| `index_1`, `index_2` | Column positions. |
| `synergy` | `I(X1, X2; Y) - I(X1; Y) - I(X2; Y)`, in nats, as in `pairwise_interaction_information`. |
| `gain` | `I(X1, X2; Y) - max(I(X1; Y), I(X2; Y))`: what the pair adds to its better column. |
| `joint_mi`, `mi_1`, `mi_2` | MI of the pair and of each column with the target. |
| `p_synergy`, `p_gain` | P-values that account for the number of pairs searched. 0.05 means: if no pair were informative in this way, one search in 20 would show a pair this strong. |

How it works:

1. **Screen.** Each column is reduced to `n_levels=4` quantile bins. Missing values get a
   level of their own, and a value that fills a bin alone (the zero of zero-inflated data)
   does too. Columns with at most `max_category_levels=8` distinct values keep them. Categorical columns
   (encoded, or listed in `discrete_features`) with more keep the 7 most frequent
   categories and pool the rest. A continuous target is binned the same way. The joint
   counts of all pairs come from matrix products of one-hot columns, one per class, as
   exact integers. Columns are processed in blocks, so the memory for the tables stays
   within about 300 MB for targets with up to 64 classes.
2. **Score.** The `n_pairs` pairs with the strongest statistic get the package's full
   estimator: its bins, integer-column rule and bias correction.
3. **P-values.** The search is repeated for `n_permutations=20` permutations of the target.
   The largest statistic of each search, over all pairs, sets the reference (a Gumbel
   distribution fitted to those maxima). `n_permutations=0` saves that time and uses the
   chi-square approximation with the number of pairs instead; it gives too many false
   alarms at a few hundred rows.

**Synergy or gain?** `rank_by="synergy"` (default) finds XOR-like pairs, in which the whole
is more than the sum of its parts. Some patterns need both columns although each is
informative alone, and their synergy is about 0. A noisy ring (`X1**2 + X2**2` above a
threshold) is one. `rank_by="gain"` finds those too, but it also reports every pair of
independent main effects, because each column of such a pair adds to the other.

**Very wide tables.** `screen="sign"` splits each column at its median and needs a single
matrix product per search and class contrast, for tables with tens of thousands of columns.
It sees only patterns that remain visible after that split, so off-centre
patterns lose most of their strength, and it does not see patterns in missing values or in unordered categories.

Limits:

- Pairs only. A three-way pattern of which no pair shows a trace stays invisible.
- The screen resolves `n_levels` bins per column. A finer pattern, such as a parity over
  many narrow stripes, needs more levels and more rows.
- P-values are for the search as a whole, not for each pair in isolation. They come from
  the coarse table, so they can be small where the full estimate is noisy.
- Synergy is measured in nats. Two strong additive effects on the log-odds of a class can
  produce a small, real synergy without any interaction term in the logistic model.

The approach follows work on gene-gene interactions: BOOST (Wan et al., 2010,
[arXiv:1001.5130](https://arxiv.org/abs/1001.5130)) screens all pairs with fast contingency
tables before a full test, and MDFS (Piliszek et al., *The R Journal* 11(1), 2019) ranks
variables by the information of low-dimensional discretised tuples. The xyz algorithm
(Thanei, Meinshausen and Shah, *JMLR* 19, 2018) avoids looking at all pairs by hashing; it
is the direction to take when even one matrix product over all pairs is too expensive.
The p-values use the maximum statistic of Westfall and Young (*Resampling-Based Multiple
Testing*, 1993).
