# Binning and bias correction for histogram MI

How the default estimator of the package was chosen, and what it is worth. The study started
from the Freedman-Diaconis (FD) rule of version 0.1, looks at where it fails for mutual
information, and compares alternatives. The main criterion is ranking quality: ordering
features by MI correctly, precision@k of the informative features and Spearman correlation with
the true MI order. Absolute error is a secondary criterion. Every number is reproducible
with the commands in [Reproducing](#reproducing). Full tables are in
`research/results/tables_full.md`.

"Default" in the tables is the current default through the public code path. `fd/shuffle (0.1)` is
the estimator of version 0.1.

## Summary

- **FD has three failure modes, all large:**
  - It falls back to raw values. When FD asks for at least as many bins as there are
    distinct values, `discretize` returns the raw values, so every row becomes its own
    category and the score is about 0. This happens with heavy tails, with a large point mass
    and with high-cardinality integer columns.
  - It uses equal-width bins over the range. Skewed columns put almost all rows in a few
    bins.
  - Its bin count depends on the shape of each feature, so scores depend on the marginal
    shape as well as on the dependence.
- **The default:**
  - rank-based ("hybrid") bins, so scores do not change under monotone transforms, and a
    bin of its own for each heavy point mass;
  - `ceil(n^(1/3) / 2)` bins for every column to start with, and 2, 4 or 8 times as many where a
    test finds something in them;
  - the exact mean of the MI under independence as bias correction.
- **Ranking on 800 synthetic datasets with exact ground truth** (tuning data): Spearman with the
  true MI rises from 0.58 (version 0.1) to 0.85, and precision@k from 0.69 to 0.90.
- **Against scikit-learn on data used for nothing else** ([below](#against-scikit-learn-on-fresh-data)):
  Spearman 0.78 against 0.63 for smooth shapes and 0.51 against 0.43 for fine ones. On 20 real
  datasets the ranking by MI helps a model as much as scikit-learn's, not more; CMIM helps more.
- **Speed:** scores for 50 columns with 1e5 rows take 0.10 s on one core, against 0.34 s with the
  rule of version 0.1.
- **Absolute MI:** the RMSE is 2 to 10 times lower than with FD. The default still underestimates
  strong smooth dependence (rho=0.9: bias -0.09). For absolute values use `n_bins="cbrt"` or
  `"accurate"`, or the nearest-neighbour estimator on ranks, which is the most accurate one
  below a few thousand rows.

## Setup

### Ground truth

`research/truth.py` computes exact MI for an additive model. The sources
`Z_1..Z_S ~ N(0,1)` are independent and the target is
`Y = sum_s a_s g_s(Z_s) + eps`. Here `g` is linear, square, abs, sin(2z), tanh(2z), a
step, or a scaled cube.

- For a feature that is a function of one source, `I(Z_s; Y) = h(Y) - h(Y - a_s g_s(Z_s))`.
  All densities are tabulated on a 65,536-point grid and convolved with FFTs.
- Point masses are handled exactly. Latent intervals that collapse to one value, as in
  censoring or rounding, enter through the mixture entropy of `Y` given the cell. Zero
  inflation that does not depend on the other variables multiplies the MI by
  `1 - pi`.
- Noisy redundant copies `Z_s + 0.6 eta` of linear sources are covered.
- Binary targets (above the 70% quantile) and quartile classes are covered.
- `validate()` checks the result against the Gaussian closed form (within 2e-4 nats),
  the redundant-copy closed form, and Monte Carlo for a binary target and for a censored
  feature.

### Feature marginals (`research/datasets.py`)

Twenty maps from a latent variable to a feature. Strictly monotone maps leave the MI
unchanged. The others create point masses with exact truth.

| Family | Marginals |
|---|---|
| Continuous | gauss, uniform, exp, lognormal (sigma=2), x^3, t3, Cauchy, Pareto(1.2), bimodal mixture, `1e7 + 1e3 z` |
| Point mass | zero-inflated 30% and 70% (lognormal), zero-inflated 50% (Gaussian), capped at the 80% quantile, floored at the 40% quantile (detection limit) |
| Discrete | rounded to about 9 levels, binary, integer counts `round(30000 e^(0.8 z))`, integer rank IDs, `round(e^z, 1)` |

### Benchmarks

| Benchmark | What it measures | Size |
|---|---|---|
| Ranking (`run_ranking`) | 12 sources, each with one feature and half of the linear ones with a redundant copy, plus 16 noise features (about 31 features). Four scenarios (all-Gaussian/linear control, mixed/linear, mixed/nonlinear, heavy tails), four targets (continuous, skewed continuous, binary, 4 classes), n from 300 to 30,000, 10 seeds. | 800 datasets, 44 estimators |
| Absolute (`run_absolute`) | One feature per marginal at rho in {0, 0.3, 0.6, 0.9}, continuous, skewed or binary target, n from 200 to 100,000, 12 seeds. Plus k-ary symmetric channels. | 720 tasks |
| Selection (`run_selection`) | Every linear source has a redundant copy. Weighted source coverage of the first 10 picks for MI ranking, mRMR, CMIM and JMI. | 192 datasets |
| Bin count (`run_kbias`, `--suite ksweep`) | Null calibration, an ordering test at equal true MI, exact discretisation loss and a sweep of `k = ceil(c n^(1/3))`. | |
| Speed (`run_speed`) | `discretize` and end-to-end scoring, single process, idle machine. | |

Estimator names read `method[n_bins]/correction`. `+ints` means that integer columns with
more than 64 values are binned. The legacy rule never bins integer columns.

## 1. Failure modes of the FD rule

![estimate / truth by marginal](fig_marginals.png)

Mean estimate divided by the true MI at rho=0.6, n=5000, continuous target (12 seeds):

| Marginal | FD (0.1) | Scott | Knuth | Default | hybrid[cbrt] MM | sklearn KSG | KSG on ranks |
|---|---|---|---|---|---|---|---|
| gauss | 0.87 | 0.92 | 0.94 | 0.93 | 0.96 | 1.00 | 1.01 |
| uniform | 0.90 | 0.92 | **0.00** | 0.93 | 0.96 | 1.00 | 1.01 |
| exp | 0.85 | 0.86 | 0.77 | 0.93 | 0.96 | 1.00 | 1.01 |
| lognormal2 | **0.54** | **0.38** | **0.45** | 0.93 | 0.96 | 0.93 | 1.01 |
| cube | 0.67 | 0.82 | 0.84 | 0.93 | 0.96 | 0.99 | 1.01 |
| Cauchy | **0.06** | **0.34** | **0.27** | 0.93 | 0.96 | 0.87 | 1.01 |
| Pareto | **0.26** | **0.28** | **0.33** | 0.93 | 0.96 | 0.88 | 1.01 |
| zero-inflated 50% Gaussian | **0.06** | 0.82 | 0.58 | 0.94 | 0.93 | 1.03 | 1.03 |
| zero-inflated 70% lognormal | **0.40** | 0.56 | 0.66 | 0.93 | 0.86 | 0.95 | 1.06 |
| floored at 40% | 0.81 | 0.79 | 0.83 | 0.93 | 0.97 | 1.00 | 1.02 |
| integer counts | **0.01** | 0.91 | 0.89 | 0.93 | 0.96 | 1.01 | 1.01 |
| integer IDs | **0.00** | 0.91 | **0.00** | 0.93 | 0.96 | 1.00 | 1.01 |
| rounded (9 levels) | 0.96 | 0.97 | 0.97 | 0.92 | 0.99 | 0.99 | 0.99 |

Every strictly monotone marginal gets the identical ratio under the rank-based rules.
That is the invariance that makes rankings robust to marginal shape.

### Mechanisms

1. **Raw-value fallback (the out-of-memory guard).** The guard added in the audit keeps
   the raw values when `range / FD_width >= n_unique`. That is safe for memory but
   catastrophic for MI: every row becomes its own category, the plug-in MI equals
   `H(Y)` for both the real and the shuffled target, and the corrected score is 0.

   FD labels per marginal (n_unique when the fallback is hit):

   | n | gauss | uniform | lognormal2 | cube | Cauchy | Pareto | ZI 50% Gaussian | int counts |
   |---|---|---|---|---|---|---|---|---|
   | 300 | 13 | 7 | 32 | 60 | **300** | 28 | 75 | **299** |
   | 3,000 | 37 | 15 | 153 | 279 | **3,000** | **3,000** | 1,484 | **2,942** |
   | 30,000 | 93 | 32 | 640 | 1,019 | **30,000** | **30,000** | 5,677 | **24,751** |

   - Heavy tails make the range grow like n, not like `sqrt(log n)`. So a Cauchy column
     hits the fallback at every n, and a Pareto column from about n=3000 on. Rankings
     therefore get *worse* with more data for those columns.
   - With exactly 50% point mass, the IQR is 0 or tiny. At small n the rule gives one
     bin (score 0); at large n it gives thousands of mostly-empty bins.
   - Integer-valued columns are never binned. Counts, prices in cents and ordinal IDs
     lose all their signal once they have more than a few hundred values.
2. **Equal width under skew.** For the lognormal, 95% of the rows fall in the first few
   of 153 bins, so the dependence in the bulk is barely resolved (ratio 0.54). Robust
   widths (MAD, Qn) do not help, because the problem is the range. Scott's wider bins
   are even worse on skew (0.38).
3. **Bin count depends on shape.** Even without the fallback, the effective resolution
   differs between features, as the table above shows (15 to 279 bins for the same
   latent variable). Section 3 shows why that alone reorders features.
4. **Strong smooth dependence.** At rho=0.9, FD's bias is -0.27 nats over all marginals
   and -0.07 for a clean Gaussian at n=1e4, which is
   discretisation loss. The default cuts it to a third, and `n_bins="cbrt"` or
   `"2cbrt"` reduce it further (section 5).

### Other failure modes checked

| Case | Effect |
|---|---|
| Censoring/caps | The FD ratio drops to 0.81-0.89. Hybrid gives the cap its own bin: 0.92-0.97. |
| Multimodal | FD is fine (0.91). Equal-width rules work on bimodal data. |
| Low-cardinality integers | Unaffected under every rule (they stay categories). |
| Very small n (200-300) | FD's Spearman is 0.36. The default gets 0.67. FD's per-feature bin counts (13-60 at n=300) are far too many. |
| Very large n | FD bin counts grow like `n^(1/3) * range / IQR`, so the bins for heavy tails grow faster than n_unique and hit the fallback. Rank bins grow like `n^(1/3)` whatever the shape. |

## 2. Ranking

![ranking quality vs n](fig_ranking.png)

Mean over the 800 datasets (scenarios × targets × n × seeds):

| Estimator | Spearman | Kendall | Precision@k | Top-10 overlap | NDCG@10 |
|---|---|---|---|---|---|
| fd/shuffle (0.1) | 0.579 | 0.484 | 0.686 | 0.666 | 0.754 |
| fd, integer columns binned | 0.616 | 0.516 | 0.706 | 0.697 | 0.793 |
| scott | 0.713 | 0.594 | 0.791 | 0.787 | 0.882 |
| MAD width | 0.707 | 0.591 | 0.786 | 0.795 | 0.886 |
| Qn width | 0.708 | 0.592 | 0.785 | 0.792 | 0.886 |
| doane | 0.664 | 0.546 | 0.766 | 0.738 | 0.833 |
| knuth | 0.687 | 0.570 | 0.780 | 0.765 | 0.843 |
| shimazaki | 0.676 | 0.559 | 0.771 | 0.759 | 0.837 |
| fd capped at `2 n^(1/3)` | 0.658 | 0.541 | 0.759 | 0.741 | 0.837 |
| uniform width, `k = n^(1/3)` | 0.651 | 0.534 | 0.758 | 0.725 | 0.825 |
| quantile `k = n^(1/3)` / shuffle | 0.811 | 0.702 | 0.861 | 0.880 | 0.954 |
| hybrid `k = n^(1/3)` / shuffle | 0.811 | 0.702 | 0.860 | 0.879 | 0.953 |
| hybrid `k = n^(1/3)` / Miller-Madow | 0.835 | 0.727 | 0.877 | 0.893 | 0.961 |
| hybrid `k = 2 n^(1/3)` / shuffle | 0.751 | 0.642 | 0.817 | 0.827 | 0.913 |
| hybrid `k = n^(1/3)/2` / Miller-Madow | 0.851 | 0.745 | 0.899 | 0.908 | 0.967 |
| **default** | **0.853** | **0.748** | **0.900** | **0.910** | **0.969** |
| Darbellay-Vajda (continuous targets only) | 0.847 | 0.744 | 0.901 | 0.894 | 0.962 |
| sklearn KSG | 0.666 | 0.565 | 0.737 | 0.755 | 0.877 |
| sklearn KSG on ranks | 0.677 | 0.575 | 0.749 | 0.757 | 0.884 |

On continuous targets only, where Darbellay-Vajda (DV) applies, the default (0.852) and DV
(0.847) are tied.

### Spearman by scenario and target

| Estimator | Gaussian/linear | Heavy tails | Mixed/linear | Mixed/nonlinear | Binary | Continuous | Multiclass | Skewed |
|---|---|---|---|---|---|---|---|---|
| fd/shuffle (0.1) | 0.781 | 0.444 | 0.552 | 0.530 | 0.623 | 0.537 | 0.608 | 0.541 |
| default | **0.889** | **0.867** | **0.875** | **0.779** | **0.852** | **0.852** | **0.854** | **0.852** |
| sklearn KSG | 0.701 | 0.687 | 0.682 | 0.596 | 0.661 | 0.672 | 0.674 | 0.658 |
| sklearn KSG on ranks | 0.706 | 0.697 | 0.680 | 0.626 | 0.671 | 0.682 | 0.674 | 0.682 |

The default wins even in the all-Gaussian control (0.89 vs 0.78). The cause
there is not shape but bin count: FD uses about `2.9 n^(1/3)` bins on a Gaussian, which
is too noisy for ranking (section 3). Precision@k at n=10,000 is 0.98 for the
default, 0.74 for FD and 0.80 for KSG. Noise features score 0.0000 ± 0.0005 under the
default, -0.0001 ± 0.0024 under FD and +0.0026 ± 0.0036 under KSG. That lower
spread is why precision@k is higher.

The bin rule was tuned on these datasets, so the comparison with scikit-learn is repeated on other
data.

### Against scikit-learn on fresh data

`python -m research.run_headline`: 1,280 synthetic datasets drawn for this comparison only, with 250 to
12,000 rows, 18 informative and 18 noise columns of mixed kinds (continuous, capped, signed with
many zeros, counts, amounts, codes, missing values) and four kinds of target. "Smooth" shapes are
Clayton, Frank, Student, X-shaped and one- or two-period dependence, "fine" ones 2 to 13 periods
and effects at the end of the range.

| Method | Smooth: Spearman | precision@k | RMSE | Fine: Spearman | precision@k | RMSE |
|---|---|---|---|---|---|---|
| **pymutualinfo (default)** | **0.781** | **0.800** | **0.010** | **0.508** | **0.673** | **0.009** |
| pymutualinfo 0.3.0 | 0.737 | 0.777 | 0.013 | 0.385 | 0.631 | 0.019 |
| scikit-learn KSG | 0.631 | 0.719 | 0.032 | 0.430 | 0.634 | 0.032 |
| scikit-learn KSG on ranks | 0.641 | 0.725 | 0.031 | 0.436 | 0.637 | 0.031 |
| scikit-learn KSG, counts discrete | 0.596 | 0.712 | 0.043 | 0.409 | 0.631 | 0.042 |

The difference in Spearman between the default and scikit-learn's estimator is 0.150 ± 0.010 (smooth) and
0.078 ± 0.015 (fine), 95% intervals over datasets.

scikit-learn's estimator gets the nominal columns declared discrete, and the missing values that it
rejects are replaced by the median. Declaring counts and columns with few levels discrete as well
("counts discrete") makes it worse.

Spearman correlation by number of rows:

| Method | Smooth: n=250 | 800 | 3,000 | 12,000 | Fine: n=250 | 800 | 3,000 | 12,000 |
|---|---|---|---|---|---|---|---|---|
| default | 0.619 | 0.758 | 0.849 | 0.897 | 0.191 | 0.410 | 0.628 | 0.804 |
| scikit-learn KSG | 0.453 | 0.578 | 0.707 | 0.784 | 0.234 | 0.352 | 0.503 | 0.632 |
| scikit-learn KSG on ranks | 0.480 | 0.584 | 0.710 | 0.791 | 0.235 | 0.365 | 0.504 | 0.638 |

At 250 rows and fine shapes KSG is better: the tests for finer bins need evidence that such small
tables do not hold.

**Real data used for nothing else** (`python -m research.run_real --tag final --data final --references`): 20
OpenML datasets, gradient boosting on the top 5 and 10 columns, 5-fold cross-validation, mean difference
in AUC or R2 to the ranking by scikit-learn's estimator:

| Ranking | Mean difference | Better by > 0.005 | Worse by > 0.005 |
|---|---|---|---|
| MI (default) | +0.001 ± 0.002 | 5 | 3 |
| mRMR | +0.011 ± 0.013 | 11 | 3 |
| CMIM | +0.020 ± 0.017 | 12 | 0 |
| JMI | +0.013 ± 0.016 | 9 | 0 |
| random order | -0.127 ± 0.099 | 1 | 16 |

So on real tables the ranking by MI is as good as scikit-learn's, not better: strong columns are found by
both, and copies of them fill the top places of both. What helps the model is the choice of columns that
complement each other. Eighteen other datasets were used during the work (`REAL` in
`research/validation.py`), and two of them shaped the estimator: cpu_act (finer bins, and the first
bins for pair terms) and madelon (the test for integer columns).

## 3. How the bin count biases rankings

![bin count](fig_bin_count.png)

1. **Plug-in bias grows like `(kx-1)(ky-1)/2n`.** At n=1000 a 32x32 table has a null
   bias of 0.48 nats (measured 0.56), more than twice the true MI of a rho=0.6 pair.
   Without correction, rankings follow the bin count: FD with no correction gets
   Spearman 0.34. With equal truths and bins of 4 vs 32, the 32-bin feature wins 100%
   of the time at every n.
2. **The corrections remove the mean but not the noise.** The standard deviation of a
   null estimate is about `sqrt(2 df) / 2n`. With the shuffle correction it is larger,
   because it adds a second noisy plug-in estimate.

   | n=1000 | 2x8 sd | 8x8 sd | 32x32 mean | 32x32 sd |
   |---|---|---|---|---|
   | theory `sqrt(2df)/2n` | 0.0019 | 0.0049 | 0 | 0.022 |
   | one shuffle (0.1) | 0.0027 | 0.0075 | -0.003 | 0.026 |
   | mean of 10 shuffles | 0.0021 | 0.0053 | -0.001 | 0.018 |
   | Miller-Madow | 0.0020 | 0.0050 | **+0.268** | 0.023 |

   - Miller-Madow is the cheapest, adds no noise and is deterministic, but it
     under-corrects sparse tables (fewer than about 5 rows per cell): the 32x32
     null above keeps +0.27 of the +0.48 bias.
   - The permutation mean stays unbiased in sparse tables.
   - The exact mean over all permutations (`"expected"`, the default now) has no noise of
     its own and no approximation. On well-filled tables it equals Miller-Madow
     ([Bias correction on small discrete tables](#bias-correction-on-small-discrete-tables)).
3. **Discretisation loss depends on k, and with FD k depends on shape.** Exact loss for
   a bivariate Gaussian with equal-frequency bins (fraction of the MI retained):

   | k | 2 | 4 | 8 | 16 | 32 | 64 |
   |---|---|---|---|---|---|---|
   | rho=0.3 | 0.40 | 0.74 | 0.89 | 0.95 | 0.98 | 0.99 |
   | rho=0.9 | 0.34 | 0.65 | 0.84 | 0.93 | 0.97 | 0.99 |

   With FD, a uniform column gets about 15 bins and a cube of the same variable about
   280. Even after bias correction, the many-bin feature wins whenever the truths are
   equal: with bins of 4 vs 32, P(32-bin feature scores higher) is 0.84-1.00 at
   n >= 3000 for every correction. With a common k, every continuous feature loses the
   same fraction for a given copula. That fraction decreases monotonically with the
   dependence, so **the order of the true MI is preserved even though the absolute
   values are low.**
4. **Choice of k.** For `k = ceil(c n^(1/3))` with Miller-Madow, mean Spearman is:

   | c | 0.35 | 0.5 | 0.7 | 1.0 | 1.4 |
   |---|---|---|---|---|---|
   | Spearman | 0.859 | 0.849 | 0.852 | 0.834 | 0.813 |
   | Precision@k | 0.906 | 0.898 | 0.895 | 0.876 | 0.862 |

   There is a plateau for c in [0.35, 0.7]. c=0.5 (`"half_cbrt"`) sits in the middle and
   has clearly lower absolute error than 0.35. A fixed k is worse at the ends: `k=4`
   falls behind at large n, and `k=12` or Sturges fall behind at small n.
5. **Null-normalised scores** (chi-square z-score 0.834, 10-shuffle z-score 0.824) give
   no gain over Miller-Madow MI (0.834) with the same binning. Once every feature has
   the same k, MI and significance order are nearly the same. The z-scores are not in
   nats and cost more, so they are not recommended.

## One bin count, or finer bins where they help

The sweep above tuned the factor 1/2 on smooth, mostly monotone effects. A single coarse count
hides effects that are narrower than a bin. With 2,000 rows and `P(y=1|x)` a sine with 1, 2, 4
and 8 periods (true MI 0.233 nats), it scored 0.218, 0.163, 0.069 and 0.003.

**Candidates** (`python -m research.run_constants --data tuning|fine --configs bins`): other single
counts; doubling the bins while a test finds something; and testing 2, 4, 8, ... times as many
bins, each nested in the first ones, against the first bins. The test is the one for
integer columns, with its exact null, and the finer estimate must also be the larger one.
Mean Spearman with the true MI on the tuning data (480 datasets of the ranking and mixed-cardinality
benchmarks, and 120 with periodic effects, bumps and rare thresholds):

| Rule | Ranking benchmark | Mixed cardinality | Fine effects | RMSE, fine effects |
|---|---|---|---|---|
| one count, `n^(1/3) / 2` | 0.827 | 0.935 | 0.686 | 0.0160 |
| one count, `n^(1/3)` | 0.820 | 0.934 | 0.708 | 0.0122 |
| one count, `2 n^(1/3)` | 0.778 | 0.933 | 0.709 | 0.0097 |
| finer bins x2, x4, x8, rate 0.01 | 0.828 | 0.936 | **0.733** | **0.0079** |
| **finer bins x2, x4, x8, rate 0.001 (default)** | **0.831** | 0.931 | 0.722 | 0.0085 |
| finer bins, all doublings, rate 0.01 | 0.826 | 0.935 | 0.726 | 0.0084 |

**Held-back data.** The rule was fixed before these data were scored. Shapes, marginals and
class balances differ from the tuning data (`research/validation.py`): Clayton, Frank, Student
and X-shaped copulas for "smooth", 2 to 13 waves and effects confined to the lowest 2-8% of the
values for "fine". 640 datasets each, 250 to 12,000 rows:

| Rule | Smooth: Spearman | precision@k | RMSE | Fine: Spearman | precision@k | RMSE |
|---|---|---|---|---|---|---|
| correction and count before this study | 0.742 | 0.787 | 0.0120 | 0.402 | 0.645 | 0.0178 |
| one count, `n^(1/3) / 2` | 0.766 | 0.801 | 0.0110 | 0.434 | 0.649 | 0.0165 |
| one count, `n^(1/3)` | 0.765 | 0.796 | 0.0092 | 0.498 | 0.674 | 0.0130 |
| one count, `"accurate"` | 0.762 | 0.791 | 0.0092 | **0.512** | **0.676** | 0.0111 |
| **finer bins where they help** | 0.766 | **0.801** | 0.0101 | 0.492 | 0.667 | **0.0088** |

- Finer bins cost nothing on smooth effects and recover most of the fine ones. The 95%
  intervals of the Spearman differences to the first row are about 0.005 (smooth) and 0.01 (fine).
- `n^(1/3)` for all columns ranks almost as well here. It was worse on the tuning data, and it
  still misses effects narrower than its bins: 8 periods at 2,000 rows score 0.05 instead of
  0.20.
- A continuous target keeps the first count. Finer target bins lowered the Spearman
  correlation on the ranking benchmark by 0.005 to 0.013.

**Real data** (`python -m research.run_real`, 18 datasets, gradient boosting on the top 5 and 10
columns, 5-fold). Finer bins against one count, mean difference in AUC or R2: MI +0.019 ± 0.041, mRMR
+0.023 ± 0.042, CMIM 0.000 ± 0.002, JMI -0.001 ± 0.002. One dataset makes the difference: on
cpu_act the top 10 by MI reach R2 0.98 instead of 0.24, because `freeswap` matters only in a narrow range.
Without it the means are between -0.002 and +0.002.

**In the rankers**, finer bins are used for the relevance of a column only. In a first version the
joint tables used them too; JMI lost up to 0.7 in R2 on cpu_act, because tables of two finely
binned columns are too sparse. The real datasets showed this, so they are no longer
independent evidence for the rankers. Source coverage of the first 10 picks
(`python -m research.run_selection --preset full`) with finer bins and with one count: 0.93 and 0.84 (CMIM),
0.92 and 0.84 (JMI), 0.93 and 0.84 (mRMR) for fine effects; within 0.004 of each other, or
better by up to 0.01, in the other scenarios.

**Error rate.** The rate is per column, so that a score does not depend on the other columns of the
table. `python -m research.run_table_alpha` has tables with 5 real float columns, 5 weak nominal ones
and up to 500 integer noise columns. At 1,000 rows and 500 noise columns, noise takes the first place in 98% of
the runs with a rate of 0.01, in 40% with 0.001, and in 2% if 0.01 is divided by the number of
columns. The division costs weak category codes (0.1 instead of 0.5 of 5 in the top 10). The default
0.001 is the compromise that keeps scores independent; the documentation tells users of very
wide tables to divide it.

## Integer columns: ordinal or nominal?

Integer-valued columns with more distinct values than bins are ambiguous. They may be
ordinal (counts, amounts), where rank bins keep the signal, or nominal (codes, IDs), where
rank bins mix unrelated codes. With `discrete_features="auto"` the package decides per
column. An explicit `discrete_features` turns the choice off.

Three rules were used so far:

1. **The larger estimate** (0.2.0 and 0.3.0). Taking the larger of two noisy estimates
   lifts noise columns, and the category view of a column with many levels is the noisier one.
2. **A margin of 3 null standard deviations** from the chi-square approximation (never
   released). It worked for the uniformly distributed integers it was tested on. It failed
   for skewed ones: the old bias correction left up to 0.02 nats of bias in tables with a
   long tail of rare levels, several times the margin.
3. **A test with an exact null, now.** Within the rank bins, do the values say more about
   the target? The statistic is Pearson's chi-square of (value, target) summed over the
   bins. Its mean and variance over all permutations within the bins are known exactly
   (Haldane 1940; Dawid 1988); a gamma distribution with these moments gives the p-value.
   Rejection rates on noise are 0.8% to 1.7% at a nominal 1%, for 100 to 1,250 levels, 500 to
   5,000 rows and 2 or 6 classes. The values must also have the larger corrected MI, because
   nearly unique amounts can pass the test and still be better off in bins.

The third rule needs no threshold on the number of levels. Its one constant,
`refine_alpha=0.001`, is an error rate that users can set.

**Real signals against integer noise.** 2,600 rows, binary target, 5 real float columns, 100
float noise and 100 integer noise columns. Real columns among the top 15 (three seeds):

| Integer noise | 0.3.0 rule and correction | Now |
|---|---|---|
| lognormal | 0, 0, 0 | 5, 5, 5 |
| Zipf | 0, 0, 0 | 5, 5, 5 |
| geometric | 0, 0, 0 | 5, 5, 5 |
| bell-shaped | 2, 0, 3 | 5, 5, 5 |
| uniform | 5, 5, 5 | 5, 5, 5 |

(The first column is the margin rule, which was on the main branch only; the released
rule was no better.)

**Held-out models on real tables with many integer columns** (`python -m research.run_real`,
gradient boosting on the top 10 columns by MI, 5-fold cross-validation):

| Dataset | Before | Now | All integers binned |
|---|---|---|---|
| madelon (AUC) | 0.781 | 0.863 | 0.895 |
| madeline (AUC) | 0.822 | 0.905 | 0.907 |
| pol (R2) | 0.862 | 0.953 | 0.938 |

Madelon has 500 integer columns, all ordinal, 480 of them noise; about 1% of the noise columns
passed the test at the rate of 0.01 used for this table. The default is 0.001 now, which gives 0.893.

**Mixed-cardinality benchmark** (`python -m research.run_discrete --preset full`): 24 nominal columns with
2 to 200 levels, given as plain integers, and 12 continuous ones; Spearman with the true MI:

| Estimator | n=100 | 300 | 1,000 | 3,000 | 10,000 |
|---|---|---|---|---|---|
| fd/shuffle (0.1) | 0.669 | 0.826 | 0.931 | 0.954 | 0.979 |
| integer columns always binned | 0.570 | 0.811 | 0.927 | 0.960 | 0.976 |
| **default** | 0.620 | 0.835 | 0.950 | 0.964 | 0.982 |
| default, codes listed in `discrete_features` | **0.767** | **0.867** | **0.952** | 0.961 | **0.983** |
| sklearn, codes declared discrete | 0.473 | 0.614 | 0.756 | 0.860 | |

This is the price of protection against integer noise: with a few hundred rows, the test cannot tell
weak codes from noise and bins them. Version 0.3.0 took the larger estimate and reached 0.774 at
n=100. Listing the codes gets that back.

## 4. Selection (mRMR, CMIM, JMI)

Weighted source coverage of the first 10 picks (true MI of the distinct sources covered,
relative to the best possible), 192 datasets, a quarter of them with periodic and other fine effects:

| Config | MI | mRMR | CMIM | JMI |
|---|---|---|---|---|
| fd/shuffle (0.1) | 0.799 | 0.823 | 0.802 | 0.792 |
| hybrid `n^(1/3)` / shuffle | 0.888 | 0.931 | 0.914 | 0.885 |
| hybrid `n^(1/3)` / Miller-Madow | 0.888 | 0.936 | 0.913 | 0.885 |
| hybrid `n^(1/3)/2` / Miller-Madow | 0.873 | 0.922 | 0.921 | 0.874 |
| hybrid `n^(1/3)/2` / exact mean | 0.873 | 0.923 | 0.934 | 0.879 |
| **default** (finer bins where they help) | **0.898** | **0.948** | **0.956** | **0.900** |

- CMIM's conditional terms use sparse tables of `k x (k * classes)` cells, where the exact mean is
  better than Miller-Madow.
- **Columns without information.** The plain criteria let empty and noise columns pass correlated real
  ones, so mRMR ranks columns that pass a test first, and CMIM and JMI use bounds that hold for the true
  MI (`docs/feature_selection.md`). `python -m research.run_uninformative_columns` checks this: share of
  the real columns among the first `k`, 2,000 rows, 40 tables per row; k is the number of real columns:

  | Table | MI | mRMR | CMIM | JMI |
  |---|---|---|---|---|
  | 8 weak columns with a shared factor | 1.00 | 0.99 | 1.00 | 1.00 |
  | 5 strong correlated columns, 4 weak ones | 0.94 | 0.92 | 0.94 | 0.95 |
  | one column only changes the effect of another | 0.80 | 0.79 | 0.97 | 0.98 |
  | group number with 2 rows per group | 1.00 | 1.00 | 0.85 | 1.00 |

  With the plain criteria, similar tables gave mRMR 0.41 in the first row and 0.73 in the second, and JMI
  0.80 in the last. Moving only the columns with a relevance of 0 or less to the end changed little for mRMR
  (0.43 and 0.74): most of the noise scores slightly above 0. The test does the work. Its price shows in
  the table above: 0.948 instead of 0.964, because a weak source that fails the test now comes after the
  copies of strong ones. On the real datasets the change is a gain: +0.011 instead of +0.005.
- Encoded class labels are never binned in the rankers, so classification targets with
  many classes are safe under every rule.

## Bias correction on small discrete tables

If a feature says nothing about the target, every assignment of the target values to the
rows is equally likely. The mean of the plug-in MI over all these permutations is the bias
to subtract. `"expected"` computes it exactly: each cell count follows a hypergeometric
distribution, and the mean of `c log c` is a sum over that distribution, or a Taylor
expansion with four moments where the expected count is 25 or more (error below 2e-4 in
`n * MI`, where the estimate itself varies by about 0.7 or more). It is the "expected mutual
information" of adjusted mutual information (Vinh, Epps and Bailey 2010).

Versions 0.2.0 and 0.3.0 used `"auto"`: the Miller-Madow formula for tables with 8 or more rows
per occupied cell on average, the mean of 10 random permutations below 3, and a mix in
between. The average hides the problem. With Zipf-distributed levels, a few frequent
levels fill the average while most cells hold one or two rows, for which Miller-Madow
removes too little. All three constants (3, 8, 10) are gone, and so is the random seed.

Mean Spearman correlation with the true MI, on data that played no part in choosing the
rule (`python -m research.run_constants --data validation --confirm`, 800 datasets with
Clayton, Frank, Student, X-shaped and periodic dependence, rare classes, counts, amounts,
codes and missing values):

| n | 200 | 700 | 2,500 | 9,000 | 35,000 | Mean |
|---|---|---|---|---|---|---|
| `auto` and margin rule | 0.546 | 0.708 | 0.786 | 0.848 | 0.888 | 0.755 |
| exact expectation, margin rule | 0.567 | 0.725 | 0.820 | 0.878 | 0.903 | 0.779 |
| **exact expectation, exact test** | 0.560 | 0.725 | 0.822 | 0.879 | 0.903 | 0.778 |

The gain of the last row over the first is 0.023 ± 0.003 in Spearman and 0.016 ± 0.003 in
precision@k (95% intervals over datasets).

**Absolute error on small tables** (`python -m research.run_discrete --preset full`, 40 seeds, n=50-3,000).
`channel` covers k-ary symmetric channels (k=2-32), `zipf` 5-100-level Zipf categories against a
binary class. RMSE against exact MI:

| Correction | Channel, all n | Channel, n <= 300 | Zipf, all n | Zipf, n <= 300 |
|---|---|---|---|---|
| **expected (default)** | 0.507 | 0.650 | **0.039** | **0.049** |
| shuffle (0.1) | 0.507 | 0.651 | 0.047 | 0.060 |
| auto (0.2.0 and 0.3.0) | 0.476 | 0.614 | 0.041 | 0.052 |
| miller_madow | 0.423 | 0.541 | 0.133 | 0.171 |
| none | 0.453 | 0.573 | 0.161 | 0.206 |
| grassberger | 0.312 | 0.401 | 0.100 | 0.128 |
| chao_shen | **0.229** | **0.292** | 0.075 | 0.096 |
| jackknife | 0.356 | 0.458 | 0.104 | 0.134 |

No correction wins everywhere. The mean under independence overestimates the bias when the
dependence is strong and the table very sparse (32 symbols, a few hundred rows); Chao-Shen is the best
there. For weak categories, the usual case in feature selection, the exact mean is the best.

## 5. Absolute error

![absolute RMSE](fig_absolute.png)

RMSE against exact MI over all marginals and targets, n <= 20,000:

| Estimator | n=200 | 1,000 | 5,000 | 20,000 | Bias, rho=0.9 |
|---|---|---|---|---|---|
| fd/shuffle (0.1) | 0.241 | 0.216 | 0.185 | 0.184 | -0.273 |
| default | 0.122 | 0.065 | 0.032 | 0.019 | -0.092 |
| hybrid `n^(1/3)`, Miller-Madow | 0.070 | 0.038 | 0.019 | 0.011 | -0.052 |
| hybrid `2 n^(1/3)`, Miller-Madow | 0.095 | 0.031 | 0.011 | **0.004** | -0.004 |
| sklearn KSG | 0.086 | 0.036 | 0.030 | 0.022 | -0.036 |
| sklearn KSG on ranks | **0.042** | **0.023** | **0.010** | 0.006 | **+0.001** |
| Darbellay-Vajda | 0.084 | 0.029 | 0.010 | 0.005 | -0.042 |

- For absolute values, the best histogram setting is `n_bins="cbrt"` up to a few
  thousand rows and `"2cbrt"` beyond that. `"2cbrt"` under-corrects at small n: +0.12 on
  independent pairs at n=200, because Miller-Madow breaks down in sparse tables.
- sklearn's KSG improves a lot when it is given ranks (`scipy.stats.rankdata` per
  column), because ranks remove its sensitivity to heavy tails.

## Accurate mode for absolute values

The default underestimates strong smooth dependence (bias -0.092
at rho=0.9). `n_bins="accurate"` uses `ceil(n^(1/3))` bins below 1000 rows and
`ceil(2 n^(1/3))` from there on: finer bins once there is enough data for the bias
correction to stay reliable. It is still rank-based, so it is still invariant to
monotone transforms.

RMSE against exact MI over all marginals and targets of the absolute-error suite
(`python -m research.run_absolute --preset full --suite accurate`, 12 seeds, exact mean as correction):

| Estimator | n=200 | 1,000 | 5,000 | 20,000 | Bias at rho=0.9 |
|---|---|---|---|---|---|
| default | 0.122 | 0.065 | 0.032 | 0.019 | -0.092 |
| `n_bins="cbrt"` | 0.070 | 0.038 | 0.019 | 0.011 | -0.052 |
| `n_bins="2cbrt"` | 0.098 | 0.032 | 0.010 | **0.004** | -0.048 |
| **`n_bins="accurate"`** | 0.070 | 0.032 | **0.010** | **0.004** | -0.039 |
| sklearn KSG | 0.086 | 0.036 | 0.030 | 0.022 | -0.036 |
| sklearn KSG on ranks | **0.042** | **0.023** | **0.010** | 0.006 | **+0.001** |

- **How much the two constants matter.** On the held-back data `"cbrt"` and `"accurate"` had the same RMSE
  (0.0092 on smooth shapes); from 5,000 rows on this suite prefers the finer bins.
- **Where KSG is better.** Below a few thousand rows, and at very strong dependence,
  KSG on rank-transformed columns stays the most accurate. `ksg_mutual_information` has that
  estimator, 3 to 9 times faster than scikit-learn; the recipe is in `docs/mutual_information.md`.
- **Rankings.** For rankings, the bin-count sweep above shows that `c >= 1` in
  `k = c n^(1/3)` is noisier (Spearman 0.834 at c=1 vs 0.849 at c=0.5). The accurate
  mode is therefore not the default.

## 6. Speed

Single process, idle machine, p=50, best of 3 (`python -m research.run_speed --preset full`):

| | n=2e4 binary | n=2e4 continuous | n=1e5 binary | n=1e5 continuous |
|---|---|---|---|---|
| fd/shuffle (0.1) | 0.071 s | 0.077 s | 0.335 s | 0.387 s |
| **default** | **0.029 s** | **0.032 s** | **0.104 s** | **0.109 s** |
| one bin count (`refine_factors=()`) | 0.031 s | 0.031 s | 0.156 s | 0.158 s |
| sklearn KSG | 1.26 s | 2.75 s | | |

- One bin count is not faster, because the default sorts each column once for all resolutions and
  the other path has not been optimised the same way.
- **Threads** (`python research/run_speed.py --preset full --scaling`): scores for 40 columns with 1e6
  rows take 1.03 s with 1 thread, 0.60 s with 2, 0.41 s with 4 and 0.38 s with 8. mRMR on 30 columns
  with 1e5 rows takes 0.126, 0.089, 0.078 and 0.081 s. With 1e4 rows threads do not help the
  rankers.
- `import pymutualinfo` takes 0.15 s; scikit-learn and SciPy are loaded only when needed.
- Timings of the rankers and of the nearest-neighbour estimator are in
  [benchmarks/RESULTS.md](../benchmarks/RESULTS.md).

## Candidates that did not make it

| Candidate | Spearman | Why not |
|---|---|---|
| Scott | 0.71 | Better than FD but still equal width, so skew and heavy tails remain (lognormal 0.38, Cauchy 0.34). |
| MAD or Qn width | 0.71 | Same as Scott. A robust scale does not fix a range dominated by tails, and both scales are 0 with more than 50% point mass. Qn is also slow. |
| Knuth, Shimazaki-Shinomoto | 0.68-0.69 | Fit density, not dependence. Both pick 1 bin for uniform columns and integer IDs (ratio 0.00). They are also 2-3x slower. |
| Sturges, Rice, Doane | 0.62-0.66 | Equal width. Doane underestimates skewed features badly. |
| FD capped at `2 n^(1/3)` | 0.66 | Removes the blow-up but keeps equal width and a shape-dependent k. |
| Plain quantile | 0.81 | Same as hybrid on ranking. On point masses it merges the mass with neighbouring values, which loses MI. Hybrid avoids that, at no extra cost. |
| Darbellay-Vajda | 0.85 | As good for ranking, and good in absolute terms. But it needs a continuous target, is several times slower, and is pairwise only (no rankers). Worth adding later as an absolute-MI option for continuous-continuous pairs. |
| Grassberger, Chao-Shen | 0.81 | No better than Miller-Madow on continuous data. Better only on very undersampled discrete tables. |
| NSB, Bayesian blocks | not run | No cheap vectorised implementation. Bayesian blocks is O(n^2) per column. |

## Interactions

Pure interactions (XOR) have no marginal MI, so MI ranking, mRMR, CMIM and JMI never
pick them: all of them start from `I(X_i; Y)`. The new
`pairwise_interaction_information(X, y)` returns
`S[i, j] = I(X_i, X_j; Y) - I(X_i; Y) - I(X_j; Y)` for every pair. The
interaction-aware relevance `max(I(X_i; Y), max_j S[i, j])` is a cheap screen.

Recall@k (`python -m research.run_interactions --preset full`, p=30, 10 seeds; k = number
of signals):

| Dataset | n | MI ranking | Interaction-aware |
|---|---|---|---|
| discrete-xor (from `benchmarks/compare_sklearn.py`) | 2,000 | 0.33 | **1.00** |
| discrete-xor | 20,000 | 0.33 | **1.00** |
| continuous XOR + 2 main effects | 2,000 | 0.48 | 0.73 |
| continuous XOR + 2 main effects | 20,000 | 0.53 | **1.00** |
| product interaction, regression | 2,000 | 1.00 | 1.00 |
| product interaction, regression | 20,000 | 1.00 | 1.00 |

- **Cost.** `p (p - 1) / 2` joint MI evaluations (single process):

  | p | n=2,000 | n=20,000 |
  |---|---|---|
  | 10 | 0.005 s | 0.02 s |
  | 30 | 0.03 s | 0.23 s |
  | 100 | 0.24 s | 1.0 s |

  `candidates=` restricts the screen to pairs within a subset of columns.
- **Opt-in.** At small n, a noise pair can show a positive synergy by chance and
  would then outrank weak real features. The cost is also quadratic in p.
- **Signs.** Redundant copies get negative values: a perfect copy of a feature that
  carries the whole target has `S = -I(X; Y)`.

### Pair search

`search_feature_pairs` screens all pairs on coarse grids that come from matrix products,
takes p-values from the largest result of permuted targets, and scores the best pairs with
the full estimator. Method, references and limits:
[docs/feature_selection.md](../docs/feature_selection.md#searching-all-pairs).

**Grids** (`python -m research.run_pair_search --part levels --preset full`, tuning data). Share of 100
tables with 4,000 rows and 100 columns in which the planted pair has p < 0.05:

| Pattern | 4 | 2+4 | 2+3+4 | **2+3+5** | 2+4+8 | 2+3+5+8 |
|---|---|---|---|---|---|---|
| XOR at the medians | 0.23 | 0.59 | 0.55 | 0.57 | 0.56 | 0.54 |
| XOR off centre | 0.49 | 0.46 | 0.42 | 0.62 | 0.41 | 0.57 |
| 3 x 3 checkerboard | 0.03 | 0.03 | 0.92 | 0.92 | 0.04 | 0.88 |
| 5 x 5 checkerboard | 0.00 | 0.00 | 0.00 | 1.00 | 0.79 | 1.00 |
| Ring | 0.76 | 0.74 | 0.73 | 0.94 | 0.98 | 0.99 |
| Same sign and size | 0.20 | 0.20 | 0.29 | 0.32 | 0.18 | 0.30 |
| Product | 0.16 | 0.23 | 0.34 | 0.28 | 0.14 | 0.17 |
| Difference | 0.48 | 0.56 | 0.78 | 0.77 | 0.45 | 0.65 |
| Mean | 0.29 | 0.35 | 0.50 | **0.68** | 0.44 | 0.64 |
| Relative time | 1 | 1.5 | 2.2 | 2.8 | 5.7 | 7.1 |

The cuts of 2, 3 and 5 bins never coincide, so together they see more positions than 2, 4 and 8,
which share theirs. Plain XOR gains as well: a grid of 2 has one degree of
freedom instead of nine. Two of the checkerboards match the grid sizes, so
the table flatters 2+3+5 there; the test below uses random positions.

**One-time test on unseen shapes** (`python -m research.run_unseen_shapes`). Shapes, sample size and
pass criteria were committed before the run, and nothing was changed afterwards. 3,000 rows, 300 columns with
mixed marginals, random position, size and orientation, 25% of the rows contradict the shape, 40
tables per shape. A random forest that sees only the two true columns checks that the data hold
enough evidence (cross-validated AUC of at least 0.60); tables below that are left out.

| Shape | Tables left out | Forest AUC | Found (p < 0.05) | MDFS 1.5.2, 2D |
|---|---|---|---|---|
| spiral, 1 turn | 0 | 0.73 | 100% | 38% |
| checkerboard 2 | 0 | 0.75 | 100% | 40% |
| checkerboard 3 | 0 | 0.74 | 100% | 2% |
| checkerboard 4 | 0 | 0.71 | 100% | 0% |
| 2 stripes | 0 | 0.73 | 90% | 15% |
| 3 stripes | 0 | 0.72 | 85% | 8% |
| 4 blobs | 0 | 0.70 | 100% | 45% |
| ring | 0 | 0.70 | 100% | 10% |
| wedge | 0 | 0.74 | 78% | 58% |
| crescent | 0 | 0.70 | 100% | 48% |
| wave band | 0 | 0.72 | 100% | 58% |
| spiral, 2.5 turns (fine) | 0 | 0.69 | 25% | 0% |
| checkerboard 6 (fine) | 2 | 0.63 | 13% | 0% |
| checkerboard 9 (fine) | 40 | 0.54 | - | - |
| 6 stripes (fine) | 19 | 0.61 | 0% | 0% |
| 25 blobs (fine) | 0 | 0.67 | 95% | 2% |

- Broad shapes (all rows not marked as fine): 95.7% on average, 94.7% without the ring and the 3 x 3
  checkerboard, which resemble tuning patterns. The criteria asked for 80%, and 50% for every
  shape.
- All 19 misses are stripes and wedges whose random angle put the shape along one axis: one column
  has an MI of about 0.1 and the other of 0.002 or less, so there is next to nothing for a pair to add.
- MDFS answers a different question (which columns are relevant, not which pairs). It ran with
  one discretisation into two classes per column; more of them would raise its share.

False alarms, 200 searches per cell without any pair (400 and 3,000 rows, 100 columns):

| Noise | Binary target | Continuous target |
|---|---|---|
| floats | 5.0% | 6.0% |
| uniform integers | 5.5% | 4.5% |
| lognormal integers | 8.0% | 5.5% |
| Zipf integers | 3.5% | 5.0% |
| bell-shaped integers | 4.5% | 4.0% |
| categories | 6.0% | 4.0% |
| mixed | 5.0% | 3.5% |
| main effects | 5.5% | 4.5% |

All 3,200 searches together: 5.0%. Plain XOR with 54%, 55% and 56% accuracy (4,000 rows, 200 columns) was found in
41%, 90% and 99% of 100 tables, and in 15%, 63% and 96% with the single grid of 4.

**Left out.** A nearest-neighbour recheck of the best pairs and a comparison with an additive model were
considered. The first is not needed for the shapes above. The second does not answer the question: a
ring is additive in the squares of its columns, so it would be labelled as two main effects.

## The default, setting by setting

| Setting | Version 0.1 | Now |
|---|---|---|
| `binning` | `"fd"` | `"hybrid"` |
| `n_bins` | none | `"half_cbrt"` (`ceil(n^(1/3) / 2)`: 5 bins at n=1e3, 11 at 1e4, 24 at 1e5, 50 at 1e6) |
| `refine_factors`, `refine_alpha` | none | 2, 4 or 8 times as many bins where a test at rate 0.001 finds something |
| `bias_correction` | `"shuffle"` (one fixed-seed permutation) | `"expected"`, the exact mean over all permutations |
| Integer columns | never binned | rank-binned, or categories where the same test says so |
| Encoded string columns | binned like integers | always categories (`discrete_features="auto"`) |

Stored scores are not comparable across versions.

| To get | Use |
|---|---|
| The scores of version 0.1 (exactly, for columns without missing values) | `binning="fd", bias_correction="shuffle"` |
| More accurate absolute MI | `n_bins="accurate"` (see [Accurate mode](#accurate-mode-for-absolute-values)) |
| Nominal integer columns (IDs, codes) kept as categories | `discrete_features=[...]` |

### Not covered

- Effects narrower than about `1 / (4 n^(1/3))` of the rows, eight times the first bins.
- Pure interactions, where univariate MI is 0 by construction (see
  [Interactions](#interactions) for two ways to find them).
- Data with more than about 30 informative features.
- Rankers on targets with many classes; these are tested for correctness only.

## Reproducing

```bash
python -m research.truth                                   # ground-truth self-check
python -m research.run_ranking --preset full               # ~4 min on 14 workers
python -m research.run_ranking --preset full --suite ksweep
python -m research.run_absolute --preset full              # ~2 min
python -m research.run_selection --preset full             # ~1 min
python -m research.run_kbias --preset full
python -m research.run_constants --data tuning --preset full
python -m research.run_constants --data validation --confirm --preset full
python -m research.run_headline                            # comparison with scikit-learn, fresh data
python -m research.run_real --tag final --data final --references
python -m research.run_table_alpha
python -m research.run_pair_search --preset full --part levels
python -m research.run_unseen_shapes                      # one-time test, see its docstring
python -m research.run_speed --preset full                 # single process; keep the machine idle
python -m research.report                                  # tables_full.md and fig_*.png
```

Most runners also have a `--preset ci` that finishes in about a minute. All data is
seeded, except that OpenML serves the real datasets.

Environment of the timings: Ryzen 7 9800X3D, Python 3.15, NumPy 2.6.0, scikit-learn 1.10.0. The quality
benchmarks ran on another machine with Python 3.14 and the same library versions.
