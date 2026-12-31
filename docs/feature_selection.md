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
from sklearn.ensemble import HistGradientBoostingClassifier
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
    ("model", HistGradientBoostingClassifier()),
])
pipe.fit(X, y)
```

Here `CMIMSelector` performs feature ranking before passing the selected
columns to the classifier. Missing values stay in them, so the model must accept those, as this
one does, or needs an imputer before it.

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
`k_features * p` pairs instead of `p * p / 2`. The best 20 of 1,000 columns with 10,000 rows
take 0.7 s (mRMR), 1.0 s (CMIM) and 1.2 s (JMI) on one core; ranking all of them takes 8, 16
and 21 s.

```python
top20 = select_features_by_mrmr(X, y, target_type="binary", k_features=20)
```

- `None` (default) ranks every column.
- With `return_scores=True`, mRMR and CMIM return `NaN` in the redundancy matrix for the
  pairs that were not scored, and JMI returns for a feature outside the ranking the
  score it had when the ranking stopped.
- `min_redundancy` in CMIM needs every pair, so `k_features` saves less there.
- Memory: without `return_scores` no table of all pairs is kept. The best 5 of 30,000 columns with 300
  rows need less than 0.1 GB besides the data.
- The selectors pass their `k_features` on, so `MRMRSelector(k_features=20)` is fast for
  wide tables. Their `ranking_` then holds `k_features` entries, not all columns.
  `FastMISelector` always ranks all columns.

## Relevance and Redundancy Thresholds

`min_relevance` and `min_redundancy` of `select_features_by_cmim` are deprecated.
`min_relevance` removes columns with a lower MI before the ranking starts; removing them yourself gives the
same ranking, and a p-value is a better rule than a fixed number of nats:

```python
table = mutual_information_test(X, y, target_type="binary")
kept = X.loc[:, (table["p_adjusted"] <= 0.05).to_numpy()]
ranking = select_features_by_cmim(kept, y, target_type="binary")  # positions in kept
```

`min_redundancy` removes columns that are independent of all others. Those are often good ones: on 22 real
datasets it made the models worse. Leave it out.

## Target handling

All rankers honour `target_type`. Targets with `"binary"` or `"classification"`
(the default is `"binary"`) are used as class labels as-is: string, categorical
and non-integer labels are supported and classes are never binned. Targets with
`"continuous"` are discretised with the same binning rule as the
features (by default equal-frequency bins on ranks).
A `UserWarning` is raised when a discrete `target_type` receives non-integer
float values, which usually means `target_type="continuous"` was intended.

## How the criteria compare with the reference definitions

All three rankers are greedy. They pick the feature with the highest score, add it to
the selected set `S`, and repeat. Every MI term uses the bias-corrected discrete
estimator, in nats.

| Method | Reference score for candidate `X` | `pymutualinfo` score |
|---|---|---|
| mRMR (Peng et al., 2005, MID form) | `I(X;Y) - mean_{s in S} I(X;s)` | Same, in three groups; see below. |
| CMIM (Fleuret, 2004) | `min( I(X;Y), min_{s in S} I(X;Y given s) )` | `I(X;Y)` while `S` is empty, then `min_{s in S} I(X;Y given s)`. The `I(X;Y)` term is not part of the minimum after the first pick. |
| JMI (Yang & Moody, 1999; Brown et al., 2012) | `sum_{s in S} I(X,s;Y)` | `I(X;Y) + sum_{s in S} I(X,s;Y)`. The relevance term stays in the sum. |

Columns without information need care. A constant or empty column has relevance 0 and redundancy 0, so
its mRMR score of 0 beats every real column that repeats a little of the ones already chosen. Noise does
nearly the same. In tables with 8 correlated real columns, the plain criteria put a column without
information in place 2 every time (mRMR) or late in the ranking (CMIM). So:

- **mRMR** ranks three groups one after the other, each by its scores: columns whose relevance passes a
  test at level `refine_alpha`, the other columns with a relevance above 0, and the rest. With
  `refine_alpha=0` there is no test and the first two groups are one. The test is Pearson's
  chi-square on the count table of the score, with the exact mean and variance over all
  permutations.
- **CMIM and JMI** use that information is never negative and never lost by adding a column. In CMIM a
  conditional MI estimated below 0 counts as 0, and columns with equal scores go by relevance. In JMI
  the joint MI of a pair counts at least as much as the MI of either column. They have no groups,
  because a column without relevance can still matter: one that only changes the
  effect of another column has `I(X;Y)` near 0 and is found by both.

**Which one to use:** CMIM or JMI. In a test with such a column, CMIM and JMI found 97% and 98% of the
real columns and mRMR 79%, no more than a plain ranking by MI (2,000 rows,
`python -m research.run_uninformative_columns`). On 20 real datasets CMIM helped a model most, by
0.020 ± 0.017 in AUC or R2 against a ranking by MI; JMI by 0.013 ± 0.016 and mRMR by 0.011 ± 0.013.

**CMIM and group numbers:** after a column with about 2 rows per level (families, sessions), all
conditional estimates are close to 0 and noise mixes with real columns. With 5 real columns and such a
group, CMIM had 4.6 of them in the first 6 places, JMI, mRMR and a plain ranking all 5. From about 20
rows per level on there is no difference. Leave such columns out, or use JMI.

Further details:

- **CMIM:** the conditional MI is computed with the chain rule, as
  `I(X;Y given s) = I(X;(Y,s)) - I(X;s)`. Each term is bias-corrected on its own, so
  the difference can be slightly negative; it then counts as 0.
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
`p (p - 1) / 2` joint MI evaluations: for p=30, about 0.03 s at n=2e3 and 0.2 s at
n=2e4. `candidates=` restricts the screen to pairs within the given columns.

```python
import numpy as np
from pymutualinfo import pairwise_interaction_information, select_features_by_mutual_information

relevance = select_features_by_mutual_information(X, y)
synergy = pairwise_interaction_information(X, y)
ranking = np.argsort(-np.maximum(relevance, synergy.max(axis=1)))
```

This function scores every pair with the full estimator: about 1 s for 100 columns with
20,000 rows, and 100 times that for 1,000 columns. For many columns, or for p-values, use the
search below.

## Searching all pairs

`search_feature_pairs` looks through every pair of columns for pairs that say more together
than alone. It assumes no shape: XOR, rings, stripes, spirals and separate blobs are all
found the same way, in tables with thousands of columns.

```python
from pymutualinfo import search_feature_pairs

pairs = search_feature_pairs(X, y, target_type="binary")
pairs[pairs.p_value < 0.05]
```

The result is a pandas DataFrame with one row per pair, strongest evidence first:

| Column | Meaning |
|---|---|
| `feature_1`, `feature_2` | Column names, or positions for an array. |
| `index_1`, `index_2` | Column positions. |
| `kind` | `"only together"`: more than half of what the pair says is in neither column alone, as in XOR. `"better together"`: the pair says more than its better column. |
| `p_value` | Accounts for the whole search. 0.05 means: with a target unrelated to all columns, one search in 20 shows a pair this strong. |
| `joint_mi`, `mi_1`, `mi_2` | MI of the pair and of each column with the target, in nats. |
| `synergy`, `gain` | `joint_mi - mi_1 - mi_2` and `joint_mi - max(mi_1, mi_2)`. |

How it works:

1. **Screen.** Each column is cut into `n_levels=(2, 3, 5)` quantile bins, once per grid.
   Missing values get a level of their own, and so does a value that fills a bin alone.
   Columns with at most `max_category_levels=8` distinct values keep them; categorical
   columns with more keep the most frequent ones and pool the rest. Matrix products give the
   exact joint counts of all pairs. Two questions are asked per pair and grid: does the pair say
   more than both columns added up, and more than the better one? The strongest answer
   counts.
2. **P-values.** The whole search, over all pairs, grids and questions, is repeated for
   `n_permutations=20` permutations of the target. The largest result of each repetition
   sets the reference, through a fitted Gumbel distribution. The p-value then varies by about
   20% to 30% between seeds; more permutations reduce that with the square root of their
   number. `n_permutations=0` saves the time and uses the chi-square approximation, which gives too
   many false alarms in tables with a few hundred rows.
3. **Score.** Up to `n_pairs=20` pairs of each kind get the package's full estimator.

What it finds: the settings were fixed, and the pass criteria written down, before a test on
shapes with random position, size and orientation (3,000 rows, 300 columns, a quarter of the
rows contradicting the shape). Spirals with one turn, checkerboards up to 4 x 4, four blobs, rings,
crescents and wave bands were found in all 40 tables each, stripes and wedges in 78% to 90%. The
misses there had a shape along one axis, which a single column shows. Searches without
any pair raised a false alarm in 5.0% of 3,200 cases, skewed integers and category
columns included. Details are in `research/BINNING.md`.

Time and memory, with 8 cores and the default settings (20 permutations): 20,000 rows and 300, 1,000
and 3,000 columns take 4 s, 24 s and 164 s; 100,000 rows and 1,000 columns take 82 s. Without
permutations it is 3 to 5 times faster. Besides the table itself it needs up to about 1 GB. Time and
memory grow with the number of classes: 5,000 rows, 1,000 columns and 2 permutations take 14 s and 0.2 GB
with 2 classes, 63 s and 0.9 GB with 100. More than 100 classes raise an error; a numeric target
needs `target_type="continuous"`, which screens it in a few bins.

Limits:

- **Fine patterns need more rows.** With 3,000 rows, spirals with 2.5 turns were found in 25% of
  the tables, 6 x 6 checkerboards in 13% and 6 stripes in none. Finer grids such as
  `n_levels=(2, 3, 5, 8)` help if there are enough rows.
- **A column and its noisy copy can be "better together".** The screen has at most 5 levels per column,
  and a noisy copy tells a little more about where a value lies within its level. If only the original
  drives the target, that is a false finding: with 5,000 rows and 10% noise such a pair is reported
  every time, with a gain of about 0.6% of its joint MI; with 500 rows it is not. So check pairs of
  strongly related columns (`pairwise_mutual_information`) whose `gain` is a small share of `joint_mi`.
- **Pairs only.** A pattern of three columns stays invisible if no pair shows a trace of it.
- **Main effects are "better together" too.** Two columns that each help on their own say
  more together than the better one. The function does not separate that from an interaction. A
  comparison with an additive model would not settle it: a ring is additive in the squares
  of its columns.
- Synergy is measured in nats. Additive effects on the log-odds of a class can have a
  small, real synergy without an interaction term in a logistic model.

The approach follows work on gene-gene interactions: BOOST (Wan et al., 2010,
[arXiv:1001.5130](https://arxiv.org/abs/1001.5130)) screens all pairs with fast contingency
tables before a full test, and MDFS (Piliszek et al., *The R Journal* 11(1), 2019) ranks
variables by the information of low-dimensional discretised tuples. The xyz algorithm
(Thanei, Meinshausen and Shah, *JMLR* 19, 2018) avoids looking at all pairs by hashing; it
is the direction to take when even matrix products over all pairs are too expensive.
The p-values use the maximum statistic of Westfall and Young (*Resampling-Based Multiple
Testing*, 1993).
