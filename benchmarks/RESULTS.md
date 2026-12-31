# pymutualinfo vs scikit-learn

This document compares `pymutualinfo` with scikit-learn's `mutual_info_classif`,
`mutual_info_regression` and `mutual_info_score`. The tables come from:

```bash
python benchmarks/compare_sklearn.py --preset medium --sk-cap 60 --json results.json --markdown tables.md
```

The script uses fixed seeds and offers `small`, `medium` and `large` presets.
`--from-json` re-renders the tables from a saved JSON file. The larger comparisons of
ranking quality are in [research/BINNING.md](../research/BINNING.md#against-scikit-learn-on-fresh-data).

**Setup**
- Hardware: AMD Ryzen 7 9800X3D (8 cores, 16 threads), no other heavy load during the timed runs.
- Software: Python 3.15, NumPy 2.6.0, scikit-learn 1.10.0, `pymutualinfo` main branch of
  2026-12-31 with default settings.

**How scikit-learn is configured**
- It uses the KSG k-nearest-neighbour estimator with `n_neighbors=3` and a fixed
  `random_state`.
- Integer and categorical columns are passed with `discrete_features` set, which is
  sklearn's best mode for them. For a discrete feature and discrete target this is
  the plug-in estimator, identical to `mutual_info_score`.
- sklearn cannot take NaN or string columns. NaN cases run for `pymutualinfo` only. Mixed
  data is ordinal-encoded for sklearn outside the timed region. `pymutualinfo` gets the
  raw DataFrame with `encoding="label"`.

**How timings are taken**
- Timings are the best of two runs. `n_jobs=8` means 8 processes for scikit-learn and 8 threads
  for `pymutualinfo`.
- sklearn runs projected (from a two-column probe) to exceed 60 s are not executed.
  They are reported as `>60s (~projected)`.
- "KSG in pymutualinfo" is `ksg_mutual_information`, which returns scikit-learn's numbers. It got the same
  data, options and `random_state`.

## Verdict

### Speed

- **Continuous features, one core:** 25 to 28 times faster than sklearn at n=1e4, 62 to 71 times at n=1e5 and
  1e6 for a class target, and 44 to 112 times for a continuous one. At n=1e3 it is 5 to 6 times.
- **Eight jobs on both sides:** 26 to 34 times at n >= 1e5, 4 to 6 times at n=1e4, and no gain at n=1e3, where both
  take a few hundredths of a second.
- **Discrete features and a discrete target:** 1 to 4 times. Both use the plug-in estimator there.
- **Discrete features and a continuous target:** 50 to 103 times with few levels. With thousands of
  levels sklearn needs 6 s for 10 columns and 1e4 rows, and `pymutualinfo` 0.01 s; that case says more about
  sklearn's algorithm for such columns than about typical data.
- **float32 columns** take about 3 times as long as float64 ones at n=1e5. Rounding makes some values equal, so the
  package tests whether they are categories.
- **NaN** is supported at 2 to 3 times the cost of complete columns.
- **The same estimator as sklearn's** (`ksg_mutual_information`): 7 to 9 times faster for a class target, 3 times for a
  continuous one, 3 to 9 times for discrete features, and over 100 times for discrete features with many levels and a
  continuous target.
- **Rankers:** the best 20 of 1,000 columns with 1e4 rows take 0.7 to 1.2 s, all of them 8 to 21 s. Eight
  threads save at most 15%.

### Absolute accuracy: mixed, as expected for a histogram estimator

- **Weak dependence and independence: `pymutualinfo` is better.** For independent Gaussians its RMSE is 4 to 6 times
  lower, and at rho=0.3 about half.
- **Strong smooth dependence: sklearn's KSG is clearly more accurate.** For a Gaussian with
  rho=0.9 (true MI 0.83 nats) the default is off by -0.37 at n=100, -0.17 at n=1,000 and -0.07 at n=10,000,
  against +0.01 or -0.02 for KSG. `n_bins="accurate"` reduces this, and
  `ksg_mutual_information` avoids it.
- **Discrete data:** equal at large n. On an 8-symbol channel with n=100 the RMSE is 0.11, against 0.28 for sklearn, which
  does not correct the bias.

### Feature selection on small synthetic problems

Metric: recall@k of the k informative signals. A signal counts as found when any of
its redundant copies is in the top k.

- **Ranking by MI alone is a wash.** `pymutualinfo` is better on `linear-classif` (1.00 vs 0.90), sklearn on
  `redundant-multiclass` (0.75 to 0.83 vs 0.58 to 0.75), and the others are equal. Both pick redundant copies.
- **CMIM and mRMR find every signal** on `nonlinear-reg`, `skewed-classif` and `redundant-multiclass`, where
  a ranking by MI finds 0.58 to 0.83. CMIM is as good as or better than sklearn's ranking on 9 of 10
  combinations; the exception is `discrete-xor` at n=2e4 (0.33 vs 0.44).
- **mRMR scores low on `linear-classif`** (0.43 to 0.50). That is an artefact of the metric: five
  redundant columns are linear combinations of the informative ones and count as relevant, while mRMR avoids them.
- **No ranking finds a pure XOR interaction** (`discrete-xor`). `search_feature_pairs` does.
- **Rank agreement** with sklearn on the relevant features is 0.83 to 1.00 on four datasets, and 0.10 to 0.45 on
  `redundant-multiclass`, where near-duplicate features tie.

### Recommendations

- Use `pymutualinfo` for speed, for NaN or categorical data, and for redundancy-aware selection. Prefer CMIM or
  mRMR when features may be redundant.
- When the absolute MI value matters on smooth data with strong dependence at small n, use
  `ksg_mutual_information`.
- Use one thread for small inputs (n < 1e5).

---

## Tables (medium preset)

#### Speed: Gaussian features, binary target

| n | p | n_jobs | pymutualinfo (s) | sklearn (s) | speed-up | KSG in pymutualinfo (s) |
|---|---|---|---|---|---|---|
| 1,000 | 10 | 1 | 0.003 | 0.015 | 5x | 0.002 |
| 1,000 | 10 | 8 | 0.006 | 0.022 | 4x | 0.004 |
| 1,000 | 100 | 1 | 0.024 | 0.142 | 6x | 0.021 |
| 1,000 | 100 | 8 | 0.036 | 0.033 | 1x | 0.027 |
| 10,000 | 10 | 1 | 0.005 | 0.120 | 26x | 0.016 |
| 10,000 | 10 | 8 | 0.006 | 0.033 | 6x | 0.007 |
| 10,000 | 100 | 1 | 0.043 | 1.201 | 28x | 0.158 |
| 10,000 | 100 | 8 | 0.044 | 0.180 | 4x | 0.050 |
| 100,000 | 10 | 1 | 0.022 | 1.479 | 67x | 0.164 |
| 100,000 | 10 | 8 | 0.013 | 0.332 | 26x | 0.048 |
| 100,000 | 100 | 1 | 0.209 | 15.0 | 71x | 1.620 |
| 100,000 | 100 | 8 | 0.079 | 2.269 | 29x | 0.358 |
| 1,000,000 | 10 | 1 | 0.280 | 17.5 | 62x | 1.823 |
| 1,000,000 | 10 | 8 | 0.123 | 4.123 | 34x | 0.794 |
| 1,000,000 | 100 | 1 | 2.677 | >60s (~173s) |  | 18.4 |
| 1,000,000 | 100 | 8 | 0.927 | 29.3 | 32x | 7.226 |
| 10,000 | 1000 | 8 | 0.404 | 1.751 | 4x | 0.491 |

`>cap` = sklearn projected beyond the 60s cap from a 2-column probe and not run.

#### Speed: data and target variants (p=10, n_jobs=1)

| data | target | n | pymutualinfo (s) | sklearn (s) | speed-up | KSG in pymutualinfo (s) |
|---|---|---|---|---|---|---|
| gaussian | binary | 10,000 | 0.005 | 0.120 | 26x | 0.016 |
| gaussian | multiclass | 10,000 | 0.005 | 0.129 | 27x | 0.018 |
| gaussian | continuous | 10,000 | 0.006 | 0.270 | 46x | 0.087 |
| t3 | binary | 10,000 | 0.005 | 0.120 | 25x | 0.016 |
| t3 | multiclass | 10,000 | 0.005 | 0.130 | 24x | 0.018 |
| t3 | continuous | 10,000 | 0.006 | 0.269 | 44x | 0.093 |
| lognormal | binary | 10,000 | 0.005 | 0.120 | 27x | 0.016 |
| lognormal | multiclass | 10,000 | 0.005 | 0.130 | 27x | 0.018 |
| lognormal | continuous | 10,000 | 0.006 | 0.267 | 46x | 0.092 |
| lowcard | binary | 10,000 | 0.002 | 0.008 | 3x | 0.001 |
| lowcard | multiclass | 10,000 | 0.002 | 0.009 | 4x | 0.001 |
| lowcard | continuous | 10,000 | 0.003 | 0.127 | 50x | 0.016 |
| ids | binary | 10,000 | 0.010 | 0.012 | 1x | 0.003 |
| ids | multiclass | 10,000 | 0.012 | 0.014 | 1x | 0.003 |
| ids | continuous | 10,000 | 0.013 | 6.030 | 452x | 0.022 |
| float32 | binary | 10,000 | 0.007 | 0.121 | 18x | 0.016 |
| float32 | multiclass | 10,000 | 0.007 | 0.129 | 20x | 0.018 |
| float32 | continuous | 10,000 | 0.008 | 0.270 | 36x | 0.087 |
| mixed | binary | 10,000 | 0.008 | 0.065 | 8x | 0.009 |
| mixed | multiclass | 10,000 | 0.008 | 0.069 | 9x | 0.010 |
| mixed | continuous | 10,000 | 0.009 | 0.206 | 24x | 0.053 |
| nan | binary | 10,000 | 0.009 | unsupported (NaN) |  |  |
| nan | multiclass | 10,000 | 0.010 | unsupported (NaN) |  |  |
| nan | continuous | 10,000 | 0.011 | unsupported (NaN) |  |  |
| gaussian | binary | 100,000 | 0.022 | 1.479 | 67x | 0.164 |
| gaussian | multiclass | 100,000 | 0.023 | 1.485 | 65x | 0.180 |
| gaussian | continuous | 100,000 | 0.026 | 2.911 | 112x | 0.992 |
| t3 | binary | 100,000 | 0.023 | 1.479 | 65x | 0.161 |
| t3 | multiclass | 100,000 | 0.023 | 1.481 | 65x | 0.179 |
| t3 | continuous | 100,000 | 0.026 | 2.912 | 111x | 1.080 |
| lognormal | binary | 100,000 | 0.022 | 1.474 | 66x | 0.160 |
| lognormal | multiclass | 100,000 | 0.023 | 1.483 | 66x | 0.179 |
| lognormal | continuous | 100,000 | 0.026 | 2.901 | 112x | 1.042 |
| lowcard | binary | 100,000 | 0.015 | 0.054 | 4x | 0.012 |
| lowcard | multiclass | 100,000 | 0.013 | 0.041 | 3x | 0.010 |
| lowcard | continuous | 100,000 | 0.014 | 1.450 | 103x | 0.164 |
| ids | binary | 100,000 | 0.071 | 0.075 | 1x | 0.025 |
| ids | multiclass | 100,000 | 0.080 | 0.091 | 1x | 0.030 |
| ids | continuous | 100,000 | 0.079 | >60s (~109s) |  | 0.247 |
| float32 | binary | 100,000 | 0.073 | 1.495 | 20x | 0.161 |
| float32 | multiclass | 100,000 | 0.071 | 1.484 | 21x | 0.180 |
| float32 | continuous | 100,000 | 0.073 | 2.922 | 40x | 0.977 |
| mixed | binary | 100,000 | 0.046 | 0.753 | 17x | 0.086 |
| mixed | multiclass | 100,000 | 0.046 | 0.764 | 17x | 0.094 |
| mixed | continuous | 100,000 | 0.048 | 2.239 | 47x | 0.575 |
| nan | binary | 100,000 | 0.071 | unsupported (NaN) |  |  |
| nan | multiclass | 100,000 | 0.071 | unsupported (NaN) |  |  |
| nan | continuous | 100,000 | 0.074 | unsupported (NaN) |  |  |

#### Speed: rankers, n=10,000, binary target

| method | p | n_jobs | all columns (s) | best 20 (s) |
|---|---|---|---|---|
| mRMR | 200 | 1 | 0.410 | 0.136 |
| mRMR | 200 | 8 | 0.439 | 0.136 |
| CMIM | 200 | 1 | 0.732 | 0.195 |
| CMIM | 200 | 8 | 0.764 | 0.191 |
| JMI | 200 | 1 | 0.920 | 0.232 |
| JMI | 200 | 8 | 0.914 | 0.225 |
| mRMR | 1,000 | 1 | 7.932 | 0.675 |
| mRMR | 1,000 | 8 | 7.102 | 0.636 |
| CMIM | 1,000 | 1 | 15.6 | 0.960 |
| CMIM | 1,000 | 8 | 13.5 | 0.880 |
| JMI | 1,000 | 1 | 20.9 | 1.175 |
| JMI | 1,000 | 8 | 18.9 | 1.089 |

#### Accuracy against analytic MI (nats)

| case | setting | n | true MI | pymutualinfo bias | pymutualinfo sd | pymutualinfo RMSE | sklearn bias | sklearn sd | sklearn RMSE | plug-in RMSE |
|---|---|---|---|---|---|---|---|---|---|---|
| gaussian | rho=0.0 | 100 | -0.000 | +0.006 | 0.010 | 0.012 | +0.025 | 0.043 | 0.050 |  |
| gaussian | rho=0.3 | 100 | 0.047 | -0.024 | 0.020 | 0.032 | +0.014 | 0.064 | 0.066 |  |
| gaussian | rho=0.6 | 100 | 0.223 | -0.095 | 0.031 | 0.100 | -0.014 | 0.086 | 0.087 |  |
| gaussian | rho=0.9 | 100 | 0.830 | -0.373 | 0.068 | 0.380 | -0.023 | 0.092 | 0.095 |  |
| channel | k=2,eps=0.1 | 100 | 0.368 | -0.001 | 0.079 | 0.079 | +0.004 | 0.079 | 0.079 | 0.079 |
| channel | k=2,eps=0.4 | 100 | 0.020 | -0.007 | 0.015 | 0.016 | -0.003 | 0.016 | 0.016 | 0.016 |
| channel | k=8,eps=0.2 | 100 | 1.190 | -0.037 | 0.101 | 0.108 | +0.259 | 0.099 | 0.277 | 0.277 |
| threshold | eps=0.05 | 100 | 0.495 | -0.020 | 0.051 | 0.055 | +0.037 | 0.057 | 0.068 |  |
| threshold | eps=0.25 | 100 | 0.131 | -0.025 | 0.036 | 0.044 | +0.019 | 0.062 | 0.065 |  |
| gaussian | rho=0.0 | 1,000 | -0.000 | +0.002 | 0.003 | 0.003 | +0.010 | 0.013 | 0.016 |  |
| gaussian | rho=0.3 | 1,000 | 0.047 | -0.008 | 0.006 | 0.010 | -0.001 | 0.021 | 0.021 |  |
| gaussian | rho=0.6 | 1,000 | 0.223 | -0.040 | 0.012 | 0.042 | -0.001 | 0.022 | 0.022 |  |
| gaussian | rho=0.9 | 1,000 | 0.830 | -0.172 | 0.022 | 0.173 | +0.007 | 0.029 | 0.030 |  |
| channel | k=2,eps=0.1 | 1,000 | 0.368 | +0.002 | 0.020 | 0.020 | +0.002 | 0.020 | 0.020 | 0.020 |
| channel | k=2,eps=0.4 | 1,000 | 0.020 | +0.001 | 0.006 | 0.006 | +0.002 | 0.006 | 0.006 | 0.006 |
| channel | k=8,eps=0.2 | 1,000 | 1.190 | +0.016 | 0.041 | 0.044 | +0.041 | 0.041 | 0.058 | 0.058 |
| threshold | eps=0.05 | 1,000 | 0.495 | -0.005 | 0.017 | 0.018 | +0.002 | 0.015 | 0.015 |  |
| threshold | eps=0.25 | 1,000 | 0.131 | +0.001 | 0.015 | 0.015 | +0.000 | 0.019 | 0.019 |  |
| gaussian | rho=0.0 | 10,000 | -0.000 | +0.000 | 0.000 | 0.001 | +0.004 | 0.004 | 0.006 |  |
| gaussian | rho=0.3 | 10,000 | 0.047 | -0.003 | 0.003 | 0.004 | +0.002 | 0.008 | 0.008 |  |
| gaussian | rho=0.6 | 10,000 | 0.223 | -0.009 | 0.006 | 0.010 | +0.002 | 0.010 | 0.010 |  |
| gaussian | rho=0.9 | 10,000 | 0.830 | -0.065 | 0.008 | 0.066 | +0.006 | 0.012 | 0.013 |  |
| channel | k=2,eps=0.1 | 10,000 | 0.368 | +0.001 | 0.006 | 0.006 | +0.001 | 0.006 | 0.006 | 0.006 |
| channel | k=2,eps=0.4 | 10,000 | 0.020 | -0.000 | 0.002 | 0.002 | -0.000 | 0.002 | 0.002 | 0.002 |
| channel | k=8,eps=0.2 | 10,000 | 1.190 | -0.002 | 0.012 | 0.012 | +0.001 | 0.012 | 0.012 | 0.012 |
| threshold | eps=0.05 | 10,000 | 0.495 | -0.005 | 0.005 | 0.007 | -0.002 | 0.005 | 0.006 |  |
| threshold | eps=0.25 | 10,000 | 0.131 | +0.000 | 0.005 | 0.005 | +0.002 | 0.005 | 0.005 |  |

#### Feature selection: informative-signal recall@k (mean over seeds)

| dataset | n | pymutualinfo MI | pymutualinfo mRMR | pymutualinfo CMIM | pymutualinfo JMI | sklearn MI |
|---|---|---|---|---|---|---|
| discrete-xor | 2,000 | 0.33 | 0.33 | 0.33 | 0.33 | 0.33 |
| discrete-xor | 20,000 | 0.44 | 0.44 | 0.33 | 0.33 | 0.44 |
| linear-classif | 2,000 | 1.00 | 0.50 | 1.00 | 1.00 | 0.90 |
| linear-classif | 20,000 | 1.00 | 0.43 | 1.00 | 1.00 | 0.90 |
| nonlinear-reg | 2,000 | 0.80 | 1.00 | 1.00 | 0.80 | 0.80 |
| nonlinear-reg | 20,000 | 0.80 | 1.00 | 1.00 | 0.80 | 0.80 |
| redundant-multiclass | 2,000 | 0.58 | 1.00 | 1.00 | 1.00 | 0.75 |
| redundant-multiclass | 20,000 | 0.75 | 1.00 | 1.00 | 1.00 | 0.83 |
| skewed-classif | 2,000 | 0.75 | 1.00 | 1.00 | 0.75 | 0.75 |
| skewed-classif | 20,000 | 0.75 | 1.00 | 1.00 | 0.75 | 0.75 |

#### Feature selection: mean time per ranking (s)

| dataset | n | pymutualinfo MI | pymutualinfo mRMR | pymutualinfo CMIM | pymutualinfo JMI | sklearn MI |
|---|---|---|---|---|---|---|
| discrete-xor | 2,000 | 0.007 | 0.138 | 0.285 | 0.017 | 0.016 |
| discrete-xor | 20,000 | 0.010 | 0.039 | 0.069 | 0.049 | 0.033 |
| linear-classif | 2,000 | 0.014 | 0.027 | 0.050 | 0.033 | 0.120 |
| linear-classif | 20,000 | 0.031 | 0.074 | 0.117 | 0.137 | 1.237 |
| nonlinear-reg | 2,000 | 0.010 | 0.015 | 0.025 | 0.020 | 0.138 |
| nonlinear-reg | 20,000 | 0.021 | 0.038 | 0.064 | 0.068 | 1.684 |
| redundant-multiclass | 2,000 | 0.012 | 0.021 | 0.036 | 0.028 | 0.132 |
| redundant-multiclass | 20,000 | 0.025 | 0.053 | 0.096 | 0.101 | 1.089 |
| skewed-classif | 2,000 | 0.009 | 0.014 | 0.027 | 0.017 | 0.073 |
| skewed-classif | 20,000 | 0.019 | 0.035 | 0.053 | 0.057 | 0.757 |

#### Rank agreement between pymutualinfo MI and sklearn MI scores

| dataset | n | Spearman (all features) | Spearman (relevant features) | top-k overlap |
|---|---|---|---|---|
| discrete-xor | 2,000 | 0.84 | 0.96 | 0.78 |
| discrete-xor | 20,000 | 0.94 | 1.00 | 1.00 |
| linear-classif | 2,000 | 0.52 | 0.95 | 0.90 |
| linear-classif | 20,000 | 0.47 | 0.98 | 0.90 |
| nonlinear-reg | 2,000 | 0.61 | 0.94 | 0.87 |
| nonlinear-reg | 20,000 | 0.51 | 0.98 | 1.00 |
| redundant-multiclass | 2,000 | 0.45 | 0.45 | 0.75 |
| redundant-multiclass | 20,000 | 0.39 | 0.10 | 0.58 |
| skewed-classif | 2,000 | 0.41 | 0.83 | 1.00 |
| skewed-classif | 20,000 | 0.44 | 0.97 | 1.00 |
