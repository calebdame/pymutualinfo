# Mutual Information Functions

The `pymutualinfo.mutual_information` module implements fast helpers for computing mutual information (MI) between features. The implementation is designed to work efficiently on large data sets by using a bias‑corrected discrete estimator and optionally running computations in parallel.

## Input types

Every function and selector accepts a pandas DataFrame, a polars DataFrame or a 2-D NumPy
array as `features`, and a pandas or polars Series or a NumPy array as `target`. The same
data gives the same scores in each of them. Rows are matched by position; a pandas index is
ignored.

| Column | Used as |
|---|---|
| Integers, floats, booleans (also nullable ones) | Numbers. Integers above 2**53 stay distinct. |
| Dates, timestamps, durations | Numbers that keep their order and distances. |
| Decimals | Numbers. |
| Strings, categoricals, enums | Categories. They need `encoding="label"` or `"frequency"`; without it a `ValueError` names the columns. |
| Missing entries (`NaN`, `None`, `NaT`, `pd.NA`, polars null) | A category of their own. Missing targets raise an error. |

polars is an optional dependency (`pip install "pymutualinfo[polars]"`, version 1.0 or
newer), and pyarrow is not needed. A `LazyFrame` raises an error; pass `frame.collect()`.

## `select_features_by_mutual_information`

```python
select_features_by_mutual_information(
    features: pd.DataFrame | pl.DataFrame | np.ndarray,
    target: pd.Series | pl.Series | np.ndarray,
    *,
    target_type: str | None = None,
    n_jobs: int | None = None,
    verbose: bool | None = None,
    sample: float = 1.0,
    encoding: str | None = None,
    random_state: int | np.random.Generator | np.random.RandomState | None = None,
    binning: str | None = None,
    n_bins: int | str | None = None,
    bias_correction: str | None = None,
    discrete_features: bool | Iterable[int] | Iterable[bool] | str | None = None,
    refine_alpha: float = 0.001,
    refine_factors: Iterable[int] | None = None,
) -> np.ndarray
```

Scores each feature column against a target vector and returns the MI values. String and categorical columns need `encoding`. The result is normalized by the number of samples.

### Parameters

| Name | Type | Description |
|------|------|-------------|
| `features` | `pandas.DataFrame`, `polars.DataFrame` or `numpy.ndarray` | Input feature matrix. |
| `target` | `pandas.Series`, `polars.Series` or `numpy.ndarray` | Target values corresponding to each row of `features`. |
| `target_type` | `"binary"`, `"classification"` or `"continuous"` | Whether the target holds class labels (the first two) or a numeric quantity. `"regression"` is a deprecated name for `"continuous"`. Defaults to `"binary"`; a numeric target with more than two values then raises a warning, because the scores of a regression target are wrong without it. |
| `n_jobs` | `int` | Number of threads. Use `-1` for half of available CPUs. The scores do not depend on it. |
| `verbose` | `bool` | Display a progress bar when `True`. |
| `sample` | `float` | Randomly sample this fraction of rows before computing MI. Must lie in `(0, 1]`. |
| `random_state` | `int`, `Generator`, `RandomState` or `None` | Seed for the row sampling used when `sample < 1`. `None` uses the global NumPy random state. All functions and selectors accept it. |
| `encoding` | `str` | Optional encoding strategy for non‑numeric columns (`"label"` or `"frequency"`). |
| `backend` | | Deprecated and without effect; use `n_jobs`. Parallel runs use threads. |
| `binning` | `str` | Binning rule for numeric columns; see [Estimator options](#estimator-options). |
| `n_bins` | `int` or `str` | Bin count for the equal-frequency and uniform rules. |
| `bias_correction` | `str` | Bias correction of the plug-in estimate; see [Estimator options](#estimator-options). |
| `discrete_features` | `"auto"`, `bool`, indices or mask | Columns whose values are categories and are never binned; see [Estimator options](#estimator-options). |
| `refine_alpha` | `float` | Error rate per column of the tests that give a column more detail; see [Finer bins](#finer-bins-where-they-help) and [Integer columns](#integer-columns). |
| `refine_factors` | integers | Multiples of the first bin count that these tests try. Default `(2, 4, 8)`; `()` keeps one bin count. |

### Returns

A NumPy array of MI scores (in nats), one for each feature column.

Scores are bias-corrected plug-in estimates (see [Estimator options](#estimator-options)).
For independent variables the corrected estimate can dip slightly below zero, so
reported scores are clipped at 0. The same applies to `pairwise_mutual_information` and to the
`relevance`/`redundancy` values returned by the rankers. Rankings are computed from the
unclipped estimates.

Missing values (`NaN`) in a feature form their own category. `+inf` and `-inf` are
treated as missing, grouped with `NaN`, and a `UserWarning` names the affected columns.

### Example

```python
import pandas as pd
from pymutualinfo.mutual_information import select_features_by_mutual_information

X = pd.DataFrame({
    "a": [0, 1, 1, 0],
    "b": [1, 2, 1, 0],
})
y = pd.Series([0, 1, 1, 0])

scores = select_features_by_mutual_information(X, y, target_type="binary")
```

## `pairwise_mutual_information`

```python
pairwise_mutual_information(
    features: pd.DataFrame | pl.DataFrame | np.ndarray,
    *,
    sample: float = 1.0,
    random_state: int | np.random.Generator | np.random.RandomState | None = None,
    encoding: str | None = None,
    n_jobs: int | None = None,
    verbose: bool | None = None,
    binning: str | None = None,
    n_bins: int | str | None = None,
    bias_correction: str | None = None,
    discrete_features: bool | Iterable[int] | Iterable[bool] | str | None = None,
    refine_alpha: float = 0.001,
) -> np.ndarray
```

Computes a symmetric matrix of MI scores between all pairs of feature columns. The
parameters are those of `select_features_by_mutual_information`.

### Returns

A square matrix where `matrix[i, j]` is the MI between column `i` and column `j`.

## `select_features_by_mrmr`

```python
select_features_by_mrmr(
    features: pd.DataFrame | pl.DataFrame | np.ndarray,
    target: pd.Series | pl.Series | np.ndarray,
    *,
    target_type: str | None = None,
    sample: float = 1.0,
    random_state: int | np.random.Generator | np.random.RandomState | None = None,
    encoding: str | None = None,
    n_jobs: int | None = None,
    verbose: bool | None = None,
    return_scores: bool = False,
    binning: str | None = None,
    n_bins: int | str | None = None,
    bias_correction: str | None = None,
    discrete_features: bool | Iterable[int] | Iterable[bool] | str | None = None,
    refine_alpha: float = 0.001,
    refine_factors: Iterable[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | np.ndarray
```

Ranks features using the minimal‑Redundancy‑Maximal‑Relevance (mRMR) criterion. When `return_scores` is `True`, the function also returns the relevance scores and redundancy matrix used in the ranking.

### Example

```python
from pymutualinfo.mutual_information import select_features_by_mrmr

ranking = select_features_by_mrmr(X, y, target_type="binary")
```

This returns an array of feature indices in the order they should be selected.

## `ksg_mutual_information`

```python
ksg_mutual_information(
    features: pd.DataFrame | pl.DataFrame | np.ndarray,
    target: pd.Series | pl.Series | np.ndarray,
    *,
    target_type: str | None = None,
    discrete_features: bool | Iterable[int] | Iterable[bool] | str | None = None,
    refine_alpha: float = 0.001,
    refine_factors: Iterable[int] | None = None,
    n_neighbors: int = 3,
    random_state: int | np.random.RandomState | np.random.Generator | None = None,
    n_jobs: int | None = None,
    sample: float = 1.0,
    encoding: str | None = None,
) -> np.ndarray
```

The nearest-neighbour (KSG) estimator, with the numbers of scikit-learn. With
`target_type="continuous"` it returns what `sklearn.feature_selection.mutual_info_regression`
returns, and with `"binary"` or `"classification"` what `mutual_info_classif` returns, for
the same data, `discrete_features`, `n_neighbors` and `random_state`. The difference is
about 1e-14 nats; the tests allow 1e-12. It is not a wrapper: the neighbour search and the
counts are reimplemented with SciPy and NumPy, which makes it faster:

| Case (one core, scikit-learn 1.10) | scikit-learn | `ksg_mutual_information` |
|---|---|---|
| Continuous features and target, 10,000 x 100 | 2.85 s | 0.91 s |
| Continuous features and target, 100,000 x 100 | 30.7 s | 10.3 s |
| Continuous features, class target, 100,000 x 100 | 15.7 s | 1.70 s |
| Integer features with 1000 levels (`discrete_features=True`), continuous target, 10,000 x 100 | 28.3 s | 0.23 s |

```python
from sklearn.feature_selection import mutual_info_regression
from pymutualinfo import ksg_mutual_information

ours = ksg_mutual_information(X, y, target_type="continuous", random_state=0)
theirs = mutual_info_regression(X, y, random_state=0)   # same numbers, slower
```

### Histogram or nearest neighbours?

| | Histogram functions (default) | `ksg_mutual_information` |
|---|---|---|
| Use for | Ranking and selecting features; large tables | Absolute MI values; small samples; very strong dependence; results that must match scikit-learn |
| Speed | Fastest | 7 (class target) to 40 (continuous target) times slower at n = 1e5 |
| Ranking quality on mixed tabular data | Better (see the README table) | Worse on heavy tails, point masses and integer columns |
| Absolute values | Biased low for strong smooth dependence (`n_bins="accurate"` helps from n = 5000) | Close to the true value for smooth continuous data |
| Missing values | A category of their own | `ValueError` |
| Invariant to monotone transforms | Yes (rank bins) | No: scale by the standard deviation only. Pass ranks for heavy tails. |
| Deterministic | Yes | Only with an integer `random_state` (tie-breaking noise) |
| mRMR, CMIM, JMI, pairwise MI | Yes | No |

### Parameters

| Name | Type | Description |
|------|------|-------------|
| `features`, `target` | as in the other functions | The same input types and conversions; see [Input types](#input-types). |
| `target_type` | `str` | `"continuous"` or `"binary"`/`"classification"`. Defaults to `"binary"`, as everywhere in this package. Each distinct value of a class target is a class. |
| `discrete_features` | `"auto"`, `bool`, indices or mask | Columns whose values are categories. `"auto"` (default) selects the columns encoded by `encoding`; all numeric columns are continuous, as in scikit-learn. There is no automatic integer rule here: list integer codes yourself. |
| `n_neighbors` | `int` | Number of neighbours, default 3. More neighbours: less variance, more bias. |
| `random_state` | `int`, `RandomState`, `Generator` or `None` | Seed of the tie-breaking noise and of the row sample. `None` uses the global NumPy state. scikit-learn accepts no `Generator`, so with one there is nothing to be equal to. |
| `n_jobs` | `int` | Number of threads (not processes). `-1` uses half the CPUs. |
| `sample` | `float` | Fraction of rows to use. |
| `encoding` | `str` | `"label"` or `"frequency"` for string and categorical columns. |

Returns the scores in nats, one per column, clipped at 0.

### What "equal to scikit-learn" covers

- Checked against scikit-learn 1.2.0, 1.3.2, 1.4.2, 1.5.2, 1.6.1, 1.7.2, 1.8.0, 1.9.1 and
  1.10.0 on ties, constant columns, zero-inflated and heavy-tailed data, outliers, large
  offsets, integers, rare and single-member classes, and 4 to 60,000 rows. The test suite
  repeats the comparison with the installed scikit-learn. A later scikit-learn release may
  change its preprocessing; this function then keeps its numbers.
- scikit-learn adds noise of relative size 1e-10 to continuous variables. This function
  draws the same noise in the same order, so tied data gives the same numbers for the same
  integer seed.
- Missing and infinite feature values raise a `ValueError`, as in scikit-learn.
- Differences in behaviour: a class target with non-integer values gives a warning here and
  an error in scikit-learn; strings, dates, nullable columns and polars input work here.
- One known exception: a `float32` target with *discrete* features that have classes of at
  most `2 * n_neighbors + 1` rows. scikit-learn computes those distances in single
  precision, and the scores can differ. Cast the target to `float64` on both sides.
- scikit-learn 1.2 scales `float32` and integer feature tables in their own type; from
  1.3 on it converts them to `float64` first. This function gives the numbers of 1.3 and
  later for such tables, and of every checked release for `float64` tables.

`FastMISelector(estimator="ksg", n_neighbors=3)` ranks with this estimator.

## Parallel runs

`n_jobs` sets the number of threads for binning and counting; the scores are the same for
every value. Threads share the data, so a parallel run needs almost no extra memory and
has no start-up cost, and a script needs no `if __name__ == "__main__":` guard. NumPy
releases the interpreter lock only in part. With 1,000,000 rows and 40 columns
`select_features_by_mutual_information` is 2.5 times as fast with 4 threads and gains little
beyond that. The rankers are up to 1.6 times as fast with 100,000 rows and gain nothing with
10,000 rows or fewer.

Up to version 0.3, `n_jobs` started worker processes and `backend` chose between
`multiprocessing` and `joblib`. `backend` is deprecated and has no effect.

Scores closer than 1e-12 nats count as tied in every ranking (mRMR, CMIM, JMI and
`FastMISelector`); the first column then comes first.

## Estimator options

Every function and selector accepts `binning`, `n_bins`, `bias_correction` and
`discrete_features`. `None` uses the module defaults: `binning="hybrid"`,
`n_bins="half_cbrt"` and `bias_correction="expected"`. They were chosen for ranking
quality; see `research/BINNING.md`. `binning="fd", bias_correction="shuffle"`
reproduces the scores of version 0.1, except for columns with missing values. For more
accurate absolute MI values (at the cost of slightly noisier rankings), use
`n_bins="accurate"`.

### Which settings for which goal

| Goal | Settings |
|------|----------|
| Rank or select features | defaults (`binning="hybrid"`, `n_bins="half_cbrt"`, `bias_correction="expected"`) |
| Absolute MI values, n >= 5000 | `n_bins="accurate"`: RMSE 3 to 4 times lower, about 1.5 times the run time |
| Absolute MI values, small n or very strong dependence | [`ksg_mutual_information`](#ksg_mutual_information), the nearest-neighbour estimator, 7 to 40 times slower than the default at n = 1e5 |
| The numbers of scikit-learn's `mutual_info_regression` / `mutual_info_classif`, faster | [`ksg_mutual_information`](#ksg_mutual_information) |
| More than about 1,000 columns | `refine_alpha=0.01 / X.shape[1]`, see [Integer columns](#integer-columns) |
| Effects with more than about 8 to 16 periods across the range of a column | [`ksg_mutual_information`](#ksg_mutual_information); the default can score them 0 |
| Scores of version 0.1 (FD rule), except for columns with missing values | `binning="fd", bias_correction="shuffle"` |

The default's coarse bins rank features well, but they underestimate strong smooth
dependence: at a Gaussian correlation of 0.9 the bias is about -0.09 nats. `n_bins="accurate"` uses
`ceil(n^(1/3))` bins below 1000 rows and `ceil(2 n^(1/3))` from there on; its bias at
a correlation of 0.9 is about -0.04.

For absolute values at small n, use the nearest-neighbour estimator. On heavy-tailed
columns it is more accurate on ranks:

```python
import numpy as np
from scipy.stats import rankdata
from pymutualinfo import ksg_mutual_information

mi = ksg_mutual_information(
    np.apply_along_axis(rankdata, 0, X), rankdata(y), target_type="continuous", random_state=0
)
```

`discrete_features` lists columns whose values are categories, never binned:
`"auto"` (default; the non-numeric columns encoded by `encoding`, plus the
test described under [Integer columns](#integer-columns)),
`True`/`False`, column indices or a boolean mask. With an explicit value, integer
columns that are not listed are binned.

`binning` (see `pymutualinfo.binning.METHODS`):

| Value | Rule |
|-------|------|
| `"fd"` | Freedman-Diaconis equal-width bins. Integer-valued columns, and columns for which the rule asks for at least as many bins as distinct values, are used unbinned (legacy behaviour). |
| `"rice"`, `"sqrt"`, `"sturges"` | Deprecated. Same scores as `"uniform"` with `n_bins="2cbrt"`, `"sqrt"` or `"sturges"`. |
| `"scott"`, `"doane"` | Deprecated; use `"hybrid"`. NumPy's equal-width rules. |
| `"mad"`, `"qn"` | Deprecated; use `"hybrid"`. FD with the IQR replaced by a MAD- or Qn-based scale. |
| `"shimazaki"`, `"knuth"` | Deprecated; use `"hybrid"`. Equal-width bin count chosen by the Shimazaki-Shinomoto cost or Knuth's posterior. |
| `"uniform"` | `n_bins` equal-width bins. |
| `"quantile"` | `n_bins` equal-frequency bins (rank-based, so invariant to monotone transforms). Ties are never split. |
| `"hybrid"` | Like `"quantile"`, but every value repeated at least `n / n_bins` times (the zero of zero-inflated data, a censoring cap) gets a bin of its own, and no bin joins values from both sides of it. |

`n_bins` is an integer, a function of the number of rows, or a rule from
`pymutualinfo.binning.BIN_COUNT_RULES`, such as
`"cbrt"` (`ceil(n ** (1/3))`) or `"half_cbrt"` (`ceil(n ** (1/3) / 2)`, at least 2). Only
`"uniform"`, `"quantile"` and `"hybrid"` use it. Left out, `"hybrid"` takes `"half_cbrt"`
and the other two take `"cbrt"`. Columns with no more distinct values than `n_bins` are
never merged. Class labels of a discrete target are never binned.

### Finer bins where they help

Every column starts with the same number of bins, `ceil(n^(1/3) / 2)`. That ranks effects
well that are spread over the range, but it hides effects that are narrower than a bin:
periodic ones, or a threshold near the end of the range. So the package also looks at 2, 4
and 8 times as many bins, each nested in the first ones. A finer resolution is used if

1. it says more about the target than the first bins, by a chi-square test with the
   error rate `refine_alpha=0.001` shared between the resolutions. The null distribution has
   the exact mean and variance over all permutations, so it also holds for bins with few
   rows; and
2. its bias-corrected MI is larger.

The costs are small: scoring takes about 1.2 times as long, and about one noise column in
1,000 gets finer bins. `refine_factors=()` or an explicit `n_bins` keeps one bin count.

The finest resolution has 8 times the first number of bins: 40 bins at 1,000 rows, 88 at 10,000. That
limits how narrow an effect can be. For a square wave with 10% flipped labels (true MI 0.37):

| Rows | 4 periods | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|
| 1,000 | 0.29 | 0.26 | 0.17 | 0.00 | 0.00 |
| 2,000 | 0.31 | 0.31 | 0.23 | 0.09 | 0.00 |
| 10,000 | 0.35 | 0.33 | 0.28 | 0.18 | 0.03 |

`ksg_mutual_information` gives 0.33 to 0.39 in all of these cells. The usual sources of such effects are
dates and times: columns for the weekday or the hour are better features than a finer estimate.

Finer bins need a target and are used for the MI of a single column with it. The pair terms
of mRMR, CMIM and JMI, `pairwise_mutual_information` and
`pairwise_interaction_information` use the first bins, because a joint table of two
finely binned columns is too sparse to measure anything. A continuous target always gets
the first bin count. If only a small group of target values matters, such as the zeros of a
zero-inflated target, score that question separately with a class target.

### Integer columns

An integer column may be ordinal (counts, amounts: rank bins keep the signal) or nominal
(codes, IDs: rank bins mix unrelated codes). With `discrete_features="auto"`, a column with
more distinct values than bins is used as categories if its values
pass the same two conditions: more information than its bins at error rate `refine_alpha`,
and a larger bias-corrected MI. Nearly unique amounts can pass the test, but their table is
too sparse to show what they know, so they stay binned. The rule looks at repeated values, not
at the data type: codes stored as floats, or scaled by any factor, get the same score.

- The error rate is per column, so the score of a column never depends on the other columns.
  In a wide table a few noise columns pass by chance, and those few can score high. In a
  test with 1,000 rows and 500 integer noise columns, noise took the first place in 40% of
  the runs. Dividing the rate by the number of columns brought that down to 2%, at the price
  of missing weak category codes:

  ```python
  scores = select_features_by_mutual_information(X, y, refine_alpha=0.01 / X.shape[1])
  ```

  Finer bins of float columns have the same effect, and the same remedy: with 2,000 rows, 10,000
  columns and 10 of them real, 8.0 of the first 10 are real by default and 9.2 with this rate.

  To ask which columns are informative at all, use `mutual_information_test`, which adjusts its
  p-values for the number of columns.
- A weak nominal column at small n is binned and scores low. List it in
  `discrete_features` if you know it is nominal, or raise `refine_alpha`.
- `pairwise_mutual_information` has no target, so it tests each pair.
- `binning="fd"` never bins integers and has no such test.

`bias_correction` (see `pymutualinfo.mutual_information.BIAS_CORRECTIONS`):

| Value | Correction |
|-------|------------|
| `"expected"` | Default. Subtract the exact mean of the plug-in MI over all permutations of one variable. Unbiased for independent variables in tables of any shape. `"auto"` and `"shuffle_mean"`, which approximated it in earlier versions, are deprecated names for it. |
| `"miller_madow"` | Subtract `(m_xy - m_x - m_y + 1) / (2n)` (occupied cells). Close to `"expected"` when every cell has 5 or more expected rows; leaves much of the bias in sparse tables. |
| `"shuffle"` | Subtract the plug-in MI of one fixed-seed permutation of the target: the same mean as `"expected"`, with extra noise. The correction of version 0.1. |
| `"grassberger"`, `"chao_shen"` | Entropy-estimator based MI. |
| `"jackknife"` | Deprecated; use `"grassberger"`, or `"expected"` for ranking. Delete-one jackknife of the plug-in entropies (closed form, no resampling). |
| `"none"` | Plug-in estimate. |

`research/BINNING.md` compares these options.

### Where the defaults come from

| Argument | Default | Meaning | Source | When to change it |
|---|---|---|---|---|
| `n_bins` | `"half_cbrt"` | `ceil(n^(1/3) / 2)` bins per column to start with. | The growth rate is the classical one; the factor 1/2 is tuned for ranking on synthetic data. The optimum is flat: with factors from 0.35 to 0.7 the rankings are equally good, and with 1 (`"cbrt"`) absolute values are better and rankings about the same. | `"cbrt"` or `"accurate"` for absolute values. Any function of the number of rows works. |
| `refine_factors` | `(2, 4, 8)` | Finer resolutions that a test may choose. | Convention: doubling, three times. More doublings changed nothing in the study except the run time. | Larger factors for very narrow effects in large tables. |
| `refine_alpha` | `0.001` | Error rate per column of those tests and of the test for integer columns. | A choice of error rate: fewer than one false refinement in 1,000 columns. | Smaller for thousands of columns, 0.01 for a few columns with weak category codes. |
| `bias_correction` | `"expected"` | Exact mean of the MI under independence. | Theory. | See the table above. |
| Point masses | `n / n_bins` rows | A value with at least this many rows gets its own bin. | Follows from the definition: such a value fills a bin alone. | |
| `n_neighbors` (KSG) | `3` | Neighbours of the nearest-neighbour estimator. | Convention, as in scikit-learn. | Larger for less variance and more bias. |

The other binning rules have two numerical shortcuts: `"qn"` estimates its scale from at most
2,000 evenly spaced order statistics, and `"shimazaki"` and `"knuth"` compare 40 bin counts
between 1 and `min(4 sqrt(n), 1024)`.

