# P-values for features

`mutual_information_test` scores every feature like `select_features_by_mutual_information`
and adds a p-value: the chance of a link at least this strong if the feature says nothing
about the target.

```python
import numpy as np
import pandas as pd
from pymutualinfo import mutual_information_test

rng = np.random.default_rng(0)
X = pd.DataFrame(rng.normal(size=(1000, 50))).add_prefix("x")
y = (X["x3"] + rng.normal(size=1000) > 0).astype(int)

table = mutual_information_test(X, y)
selected = table.loc[table["p_adjusted"] <= 0.05, "feature"]
```

The result has one row per feature, in column order: `feature`, `score`, `p_value` and
`p_adjusted`.

## Which p-value to use

Use `p_adjusted` to select features. In a table of 1000 columns without information, about 50
have `p_value <= 0.05`.

| `adjust` | Promise at `p_adjusted <= 0.05` | Use it when |
|---|---|---|
| `"holm"` (default) | At most a 5% chance of one or more false features | every selected feature must stand on its own |
| `"bh"` (Benjamini-Hochberg) | On average at most 5% of the selected features are false | you want more features and accept a few false ones |

`"holm"` holds for any dependence between the features. `"bh"` needs independent or
positively related tests, which is the usual assumption.

A p-value is not a measure of strength. With many rows, a useless but real link gets a tiny
p-value. Rank with `score`; use the p-value to cut the list. The test looks at one
feature at a time: a feature that matters only together with another one (XOR) gets a
large p-value. Use `search_feature_pairs` for those.

The rows must be independent. Repeated rows of one person or neighbouring points of a time
series give p-values that are too small.

## How it works

- The statistic is Pearson's chi-square on the count table that a score is computed from: the bins
  or categories of the feature against the classes or bins of the target. Missing values are a
  category, so missing values that depend on the target count as information.
- The null distribution is that of all permutations of the target. The mean, variance and
  skewness of the statistic over all permutations are known exactly (Haldane 1940;
  Kazi-Aoual et al. 1995). A gamma distribution with these three moments gives the
  p-value. For tables with two rows and two columns the p-value is exact.
- The textbook chi-square distribution is not used. It assumes about 5 expected rows in every
  cell, and columns with many rare levels are far from that.
- **Permutations** are used where the gamma distribution is not good enough in the far tail:
  if a cell expects fewer than 5 rows and a few rare rows that fall together could decide the
  result, or if fewer than 10 rows lie outside the most frequent level. This depends on
  the level counts only, never on the result. Permutations stop early for features
  without information.
- The score picks the number of bins of a column (the first count, or 2, 4 or 8 times as many)
  and whether repeated values are categories, both with the help of the target. Taking the
  p-value of the winner would raise false alarms. The test therefore covers every form that the
  score can pick, five at most, and multiplies the smallest p-value by their number
  (Bonferroni). `refine_factors=()` leaves one bin count, and so fewer tries.

## Options

| Argument | Default | Meaning |
|---|---|---|
| `adjust` | `"holm"` | Correction for the number of features, see above. |
| `method` | `"auto"` | `"analytic"` never permutes: faster, but p-values below 0.001 can be several times too small for features with rare levels and a target with rare classes. `"permutation"` always permutes. |
| `n_permutations` | 500 per feature, at least 9,999 | Largest number of permutations per test; it limits how small a permutation p-value can get. With the default, a feature that no permutation reaches has a Holm-adjusted p-value of 0.01 or less. |
| `random_state` | `0` | Seed of the permutations. |
| `n_jobs` | 1 | Threads; the result does not depend on it. |

The estimator options (`encoding`, `binning`, `n_bins`, `bias_correction`,
`discrete_features`, `refine_alpha`, `refine_factors`) work as in
[`select_features_by_mutual_information`](mutual_information.md). `bias_correction` changes the
score only.

## Accuracy

Share of columns without information that get a small p-value (`python -m
research.run_significance`; 1.1 million columns of nine kinds: numbers, missing values, flags,
integers of four shapes, strings; five kinds of target; default settings):

| Rows | `p <= 0.05` | `p <= 0.01` | `p <= 0.001` | `p <= 0.0001` | Tables with a false `p_adjusted <= 0.05` |
|---|---|---|---|---|---|
| 50 | 3.0% | 0.56% | 0.05% | 0.005% | 2.7% |
| 200 | 3.9% | 0.79% | 0.08% | 0.009% | 3.6% |
| 1,000 | 4.1% | 0.83% | 0.09% | 0.006% | 4.0% |
| 5,000 | 4.2% | 0.85% | 0.09% | 0.011% | 4.0% |
| 50,000 | 4.0% | 0.74% | 0.06% | 0.006% | 2.8% |

No kind of column or target exceeds the stated level by more than chance. With few rows and few distinct values the
test is more cautious than stated, because the statistic takes only a few values. A flag set in
8% of 50 rows, for example, gets `p <= 0.05` in 0.4% of cases against a balanced target.

Trying up to five forms costs power for effects that the first bins show anyway: up to 14
percentage points fewer detections in a simulation, at the strictness of 500 columns. In return it finds
periodic effects and nominal codes that the first bins miss completely. If you expect smooth
effects only, `refine_factors=()` gives that power back.

Share of 20 informative columns among 500 with `p_adjusted <= 0.05` (binary target, 60 tables per
row, effects near the limit of detection):

| Test | 300 rows | 2,000 rows | 10,000 rows |
|---|---|---|---|
| `mutual_information_test` | 0.52 | 0.62 | 0.60 |
| `mutual_information_test(refine_factors=())` | 0.47 | 0.54 | 0.50 |
| textbook chi-square on the same bins | 0.33 | 0.45 | 0.47 |
| F-test | 0.35 | 0.35 | 0.36 |
| MDFS 1.5.2, 4 bins, 10 discretisations | 0.49 | 0.52 | 0.52 |

The average hides differences. The F-test is best for shifted means (0.72 against 0.22 at 2,000
rows) and blind to everything else here. MDFS is better for shifts and changes of spread;
`mutual_information_test` is better for periodic effects and nominal codes.

**Time.** 1,000 columns with 10,000 rows take 3 to 5 seconds on one core, 1 to 2 of them for the
scores. A target with a rare class (3%) can need permutations for many columns: 48 seconds for
1,000 integer columns with many rare values. `n_jobs` spreads the work, and
`method="analytic"` avoids it at the price above.

## References

- Besag, J., & Clifford, P. (1991). Sequential Monte Carlo p-values. *Biometrika*, 78(2), 301-304.
- Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate. *JRSS B*, 57(1), 289-300.
- Haldane, J. B. S. (1940). The mean and variance of chi-squared, when used as a test of
  homogeneity, when expectations are small. *Biometrika*, 31(3/4), 346-355.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of
  Statistics*, 6(2), 65-70.
- Kazi-Aoual, F., Hitier, S., Sabatier, R., & Lebreton, J.-D. (1995). Refined approximations to
  permutation tests for multivariate inference. *Computational Statistics & Data Analysis*, 20(6), 643-656.
