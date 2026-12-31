# Changelog

## 0.4.0 (2026-12-31)

### Upgrading from 0.3.0

- **Scores change, and no option gives the 0.3.0 scores back exactly.** Do not compare new scores
  with stored ones. Fit selectors again, and set every threshold on a score again (`min_relevance`,
  `min_redundancy`, your own cut-offs).
- **mRMR rankings change most**: columns without information no longer come before correlated real ones.
- `bias_correction="auto"` and `"shuffle_mean"` still work, now mean `"expected"` and are deprecated.
- The `n_bins` rules `"mincount20"` and `"sqrt_n_over_5"` are gone. Use a function instead, for example
  `n_bins=lambda n: max(2, int((n / 5) ** 0.5))` for the second.
- The constants `AUTO_RULE` and `DEFAULT_MAX_CATEGORIES` of `pymutualinfo.mutual_information` are gone,
  because the rules they described are.
- `binning="fd", bias_correction="shuffle"` still gives the scores of 0.1.x, except for columns with
  missing values.
- Tables with more than about 1,000 columns: set `refine_alpha=0.01 / X.shape[1]`.
- Changes marked **Behaviour change** below can affect code that calls the package.

### Scores change

Stored scores are not comparable with those of earlier versions. On fresh synthetic data the
Spearman correlation with the true order rises from 0.74 to 0.78, and from 0.39 to 0.51 for
periodic and narrow effects.

- The default bias correction, `"expected"`, subtracts the exact mean
  of the plug-in MI over all permutations of the target. The old default (`"auto"`: a mix
  of the Miller-Madow formula and 10 random permutations) left much of the bias in
  tables with a few frequent and many rare levels. A category column with a long tail
  and no information scored 0.02 nats, and noise integers with a lognormal, Zipf or
  geometric distribution outranked real features. `"expected"` holds in such tables
  (it agrees with scikit-learn's expected mutual information to about 3e-6 nats),
  uses no random numbers and no private scikit-learn function, and costs no extra
  passes over the data. `"auto"` and `"shuffle_mean"` are accepted as other names for it.
- One test decides whether an integer column is used as categories
  or in rank bins. Its values must say more about the target than the bins that contain
  them, with a null distribution that is exact on sparse tables, and must have the larger
  bias-corrected MI. This replaces the rule of 0.3.0 (the larger estimate won) and its
  threshold of 32 distinct values: a column with few levels goes through the same test as
  soon as it has more levels than bins. Weak nominal columns (codes, IDs) at small n
  score lower than before; list them in `discrete_features` to keep them as categories.
- A column gets 2, 4 or 8 times as many bins where the same test finds
  something within the first bins. One bin count for all columns missed effects that are
  narrower than a bin: a sine with 8 periods scored 0.003 instead of 0.23 nats at 2,000
  rows (now 0.20), and thresholds near the end of the range got lost. Columns without
  such effects, noise included, score as before. mRMR, CMIM and JMI use the finer bins for the
  relevance of a column and the first bins for its redundancy and joint terms.
  `refine_factors=()` restores one bin count; so does an explicit `n_bins`.
- A `"hybrid"` bin (the default rule) no longer joins values
  from both sides of a point mass. In signed data with many zeros (profit and loss,
  differences, returns), small negative and small positive values could share a bin,
  which lost up to 40% of the MI. Such columns now get up to one more bin per point
  mass; columns without point masses, or with point masses only at the ends of
  their range, score as before.
- The score of a column with repeated values does not depend on its
  scale. Only integer-valued columns could be used as categories before, so the same
  codes times 0.5 got another score.
- `encoding="frequency"` no longer merges categories of equal size when
  columns are scored. A category that determines the target scored 0 if all its levels
  were equally frequent.
- `select_features_by_mutual_information` and `FastMISelector`
  keep the row order of columns with missing values, as the rankers do. Before, they
  moved the missing rows to the end, so a permutation correction gave the two a
  different score (usually by less than 0.01). The scores of 0.1.x are therefore no
  longer reproduced exactly for such columns.
- `binning="hybrid"` without `n_bins` uses `"half_cbrt"`, the same
  as leaving `binning` out. Before, naming the default rule doubled its bin count.
  Pass `n_bins="cbrt"` for the old scores.
- The `"half_cbrt"` rule gives at least 2 bins. With 8 rows or
  fewer it gave 1, so every continuous column scored 0.
- mRMR, CMIM and JMI no longer rank columns without information before real ones. A constant or empty
  column, and most noise, came in second place in mRMR if the real columns were correlated with each other, and
  late in the ranking in CMIM. mRMR now ranks the columns whose relevance passes a test at level
  `refine_alpha` first, then those with a relevance above 0, then the rest. In CMIM a conditional MI
  estimated below 0 counts as 0 and the relevance decides between equal scores. In JMI a pair of columns
  counts at least as much as either column. On 20 real datasets the gain of mRMR over a ranking by
  MI rises from 0.005 to 0.011 in AUC or R2; CMIM and JMI stay the same.
- Ties: in every ranking, scores closer than 1e-12 nats are tied and the first column wins, at
  every step. Before, rounding errors of about 1e-16 could decide between copies of a column.

### Added

- `search_feature_pairs` searches all column pairs for pairs that say more together than
  alone, such as XOR, rings or stripes, in tables with thousands of columns. It assumes no
  shape. Each pair comes with a label (`"only together"` or `"better together"`), its joint
  and single MI, and a p-value that accounts for the whole search. A class target may have up
  to 100 classes.
- `mutual_information_test` returns the score, a p-value and a p-value adjusted for the number of
  features (Holm or Benjamini-Hochberg) for every feature, as a DataFrame. The p-values refer to
  all permutations of the target and stay valid for columns with many rare levels, rare
  classes, missing values and small tables, and cover the choice of the score between
  several bin counts and categories. See `docs/significance.md`.
- `ksg_mutual_information`: the nearest-neighbour (KSG) estimator with the numbers of
  scikit-learn's `mutual_info_regression` and `mutual_info_classif` (difference about
  1e-14 nats for the same data, options and seed; checked against scikit-learn 1.2 to
  1.10). It is about 3 times faster for a continuous target, 8 times for a class target
  and over 100 times for discrete features with many levels, accepts pandas, polars,
  dates and encoded string columns, and raises an error for missing values.
  `FastMISelector(estimator="ksg")` ranks with it. The documentation says when to use
  which estimator.
- `select_features_by_mrmr`, `select_features_by_cmim` and `select_features_by_jmi`
  accept `k_features`: the ranking stops after that many features and only the pairs
  that these choices need are scored. The result is the start of the full ranking. The
  best 20 of 2000 columns (10,000 rows) take 1 to 1.6 s instead of 27 s or more. The selectors,
  and the functions without `return_scores`, no longer hold a table of all pairs in memory.
- polars DataFrames and Series are accepted wherever pandas ones are, and give the
  same scores. The selectors read polars column names, and `transform` returns a
  polars DataFrame for polars input. polars is optional (`pymutualinfo[polars]`,
  version 1.0 or newer) and is never imported unless you pass a polars object;
  pyarrow is not needed.
- `refine_alpha` (default 0.001) sets the error rate per column of the tests that give a
  column finer bins or, for integers, its own values as categories; 0 turns both off.
  `refine_factors` (default 2, 4, 8) sets the finer resolutions.
- The selectors have `scores_`, the MI of every column with the target.
- `n_bins` accepts a function of the number of rows, for example `lambda n: n // 200`.
- The package ships its type hints (`py.typed`).

### Changed

- Everything is faster on one core: pairwise MI and the full rankings 4 to 7 times, scores of single
  columns 1.5 to 3 times. Columns become small integer codes once, and many are counted in one pass.
- **Behaviour change:** `n_jobs` now sets the number of threads. No worker processes
  start, so a parallel run needs almost no extra memory, has no start-up cost and needs
  no `if __name__ == "__main__":` guard. The scores are the same for every `n_jobs`.
  `backend` is deprecated and has no effect.
- `select_features_by_jmi` computes the joint MI only for the pairs that the ranking
  needs, and uses `n_jobs`; before, it scored all pairs in one process.
- **Behaviour change:** `MRMRSelector`, `CMIMSelector` and `JMISelector` with
  `k_features` rank only that many columns, so `ranking_` holds `k_features` entries
  instead of all columns. `transform`, `get_support` and `get_feature_names_out` return
  the same columns as before. Without `k_features` nothing changes.
- The rankers score pairs on demand. `return_scores=True` without `k_features` still
  returns the full redundancy matrix. The progress bar of `verbose=True` now counts
  ranked features.
- scikit-learn 1.2 or newer is required (1.1 lacks `set_output`), and SciPy is now a
  declared dependency (1.8 or newer); it used to arrive only through scikit-learn.
- The tests also run on Python 3.14 and 3.15, on Windows and macOS, and with the oldest
  supported versions of every dependency.

### Deprecated

These still work and give a `FutureWarning` that names the replacement. Each one was never better than it in a
comparison on 320 synthetic and 22 real datasets.

| Option | Use instead |
|---|---|
| `binning="rice"`, `"sqrt"`, `"sturges"` | `binning="uniform"` with `n_bins="2cbrt"`, `"sqrt"`, `"sturges"` (same scores) |
| `binning="scott"`, `"doane"`, `"shimazaki"`, `"knuth"`, `"mad"`, `"qn"` | the default, `"hybrid"` |
| `bias_correction="jackknife"` | `"grassberger"` for absolute values, `"expected"` for ranking |
| `bias_correction="auto"`, `"shuffle_mean"` | `"expected"` (same scores) |
| `target_type="regression"` | `"continuous"` (same scores) |
| `backend` | `n_jobs`; `backend` has no effect |
| `min_relevance` | remove columns by score, or by `p_adjusted` of `mutual_information_test` |
| `min_redundancy` | nothing; it removes good columns too |

### Fixed

- `select_features_by_mutual_information` and `FastMISelector` scored 0 for a
  column with one distinct value plus missing values, even when missingness
  predicts the target. Such columns now get the score of a two-category column,
  as mRMR, CMIM, JMI and pairwise MI already gave them. Columns with a tiny scale
  (about 1e-170) no longer score 0 either.
- `select_features_by_mutual_information` never binned a continuous target with
  `object`, datetime or (on older pandas) nullable dtype, and scored it as 0.
  Continuous targets are now converted to numbers in one place for every function.
- Class labels stored as `int8` or `int16` no longer crash when their range
  overflows the type, and `uint64` labels work on NumPy 1.22.
- Columns with nullable pandas dtypes (`Int64`, `Float64`, `boolean`) and missing
  values no longer crash, alone or next to other columns.
- Dates, timestamps with or without a time zone, and durations are treated as
  ordered numbers in every function, with or without `encoding`. Before, they
  crashed next to a numeric column, and `encoding="label"` turned every timestamp
  into its own category, which scored about 0. `encode_features` no longer
  returns encoders for them.
- Columns of Python `Decimal`, `date` and very large integer objects count as
  numbers, not as categories.
- A missing date (`NaT`) is a missing value. Before, it counted as the earliest date.
- Integer columns above 2**53 (snowflake IDs, hashes) keep distinct values
  distinct; before, conversion to float merged neighbouring values.
- With pandas 1.5 and 2, encoding treated a missing string as the text `"nan"` or
  `"None"`; `encoding="frequency"` could merge it with a category of the same
  frequency. Missing entries now stay separate, as with pandas 3.
- Encoding a table with repeated column names no longer crashes.
- A string column without `encoding` raises an error that names the column and the
  option to use.
- `CMIMSelector` works when `min_relevance` or `min_redundancy` removes every
  feature: `transform` returns 0 columns. The rankers always return integer arrays.
- `FastMISelector` ranks by the unclipped scores, as documented, and keeps the
  column order for ties. Before, all columns with a clipped score of 0 were
  ranked last column first.
- **Behaviour change:** the selectors follow scikit-learn's conventions and pass
  `check_estimator`:
  - `transform` raises an error for a DataFrame whose column names differ from the
    ones seen in `fit`, in name or order. Before, it silently returned other columns.
  - They accept lists and other array-likes, and reject sparse, complex, empty and
    1-D input with scikit-learn's messages.
  - Using an unfitted selector raises scikit-learn's `NotFittedError` (still a
    `RuntimeError` too).
  - New method `get_support`.
- The equal-width rules work for values near 1e308 and below about 1e-150, where
  widths and variances overflowed or underflowed. `"fd"` also bins float columns whose values are all
  above 2**53 in size; it took them for integers and scored them 0.
- Options are checked even when the call does not use them. These now raise a
  `ValueError`: `n_jobs=0`, an unknown `backend` or `encoding`, `k_features` that is
  negative or not an integer, and `discrete_features` or `candidates` that are not
  valid indices (`[0.9]` used to mean column 0).
- `pairwise_interaction_information(candidates=...)` accepts a boolean mask and negative
  indices; it used to read a mask as the indices 0 and 1.
- A numeric target with more than two values raises a warning if `target_type` is left out.
  A regression target with integer values used to be treated as classes without one.
- A warning says when `n_bins` has no effect because the binning rule sets its own count.
- A class target (`target_type` left out, `"binary"` or `"classification"`) with fewer than
  2 rows per distinct number raises the warning that suggests
  `target_type="continuous"`. Before, only non-integer targets did.
- Warnings point at the line that called the package.
- **Behaviour change:** a continuous target with infinite values raises a
  `ValueError`. Before, one infinite value could silently turn every score into 0
  with the equal-width rules.

## 0.3.0 (2026-12-04)

- **The import package is now `pymutualinfo`**, matching the PyPI name: `pip install pymutualinfo`, then `import pymutualinfo`. Submodules move the same way (`pymutualinfo.mutual_information`, `pymutualinfo.sklearn`, ...).
- **Breaking:** the old import names `fastmi` (0.2.0) and `fast_mi` (0.1.x) are removed. Replace them with `pymutualinfo` in your imports.
- No changes to scores, rankings or defaults.

## 0.2.0 (2026-12-04)

First public release, published on PyPI as `pymutualinfo` (imported as `fastmi`). Highlights since 0.1.0:

- **Renamed to `fastmi`.** The distribution and the import package are now
  `fastmi`, and the repository moved to `github.com/calebdame/pymutualinfo` (the old
  URL redirects). `import fast_mi` and `from fast_mi.<module> import ...` keep
  working through a deprecated alias that emits a `DeprecationWarning`; it will
  be removed in a future release.
- **Licensed under the BSD 3-Clause license.**
- **New default estimator** (equal-frequency bins on ranks with a common bin
  count, plus an automatic bias correction). Spearman correlation with the true
  MI order rises from 0.58 to 0.85 and precision@k from 0.69 to 0.90 on 800
  benchmark datasets, and scoring is about 2x faster. Scores differ from 0.1.0;
  `binning="fd", bias_correction="shuffle"` reproduces them.
- **Audit fixes**: NaN and inf handling, `target_type` in the rankers, string
  class labels, large integer IDs, CMIM/JMI joint variables, input validation.
- **New features**: estimator options (`binning`, `n_bins`, `bias_correction`,
  `discrete_features`), `n_bins="accurate"` for absolute MI values, automatic
  categorical/ordinal views of integer columns, `random_state`,
  `pairwise_interaction_information`, scikit-learn feature-name support.
- **Performance**: shared code matrices for pairwise MI, incremental CMIM,
  lazy imports, faster counting and factorisation.
- **Packaging**: project metadata and URLs, a tag-triggered release workflow
  with PyPI trusted publishing, and a lean distribution (the research and
  benchmark code is not included).

The details follow.

### Renamed

- The package is now `fastmi` (`pip install fastmi`, `import fastmi`).
  `fast_mi` remains as a deprecated alias: it re-exports the public API, maps
  every submodule (`fast_mi.mutual_information`, `fast_mi.sklearn`, ...) to
  its `fastmi` module and emits a `DeprecationWarning` on import.
- `fastmi.__version__` reports the installed version.

### License

- Released under the BSD 3-Clause license (`LICENSE`).

### Added

- `n_bins="accurate"`: finer bins (`ceil(n^(1/3))` below 1000 rows,
  `ceil(2 n^(1/3))` above) for absolute MI values rather than rankings. At
  n=5000 the RMSE against exact MI is 0.009, versus 0.044 for the ranking
  default, at the same speed.
- The sklearn selectors set `n_features_in_` and `feature_names_in_` and provide
  `get_feature_names_out`, so `set_output(transform="pandas")` works. `transform`
  checks the number of features. When CMIM thresholds leave fewer features than
  `k_features`, `fit` now warns and caps `k_features_`.
- A `random_state` argument on every public function and selector, for
  reproducible row sampling with `sample < 1`.
- `pairwise_interaction_information` returns the interaction information
  `I(X_i, X_j; Y) - I(X_i; Y) - I(X_j; Y)` of every feature pair, so pure
  interactions such as XOR, which have no marginal MI, can be screened.

- Estimator options on every function and selector: `binning` (Freedman-Diaconis,
  NumPy's equal-width rules, MAD/Qn widths, Knuth, Shimazaki-Shinomoto, uniform,
  `quantile`, `hybrid`, `none`), `n_bins` and `bias_correction` (`shuffle`,
  `shuffle_mean`, `miller_madow`, `auto`, `expected`, `grassberger`, `chao_shen`,
  `jackknife`, `none`). `discrete_features` marks columns whose values are
  categories and must never be binned. See `research/BINNING.md`.

### Breaking changes

- New default estimator: equal-frequency ("hybrid") bins on ranks with
  `ceil(n ** (1/3) / 2)` bins per column, where values repeated at least
  `n / n_bins` times get a bin of their own, plus the `auto` bias correction:
  Miller-Madow on well-filled tables, the mean of 10 permutations on sparse
  ones, and a linear blend between 3 and 8 rows per occupied cell. A hard switch
  flipped between two estimates with opposite biases near its threshold. The old
  Freedman-Diaconis rule returned raw values whenever it asked for at least as
  many bins as distinct values, which scored heavy-tailed, zero-inflated and
  high-cardinality integer features as about 0. Its bin counts also depended on
  each column's shape. On the benchmark in `research/`, Spearman correlation with
  the true MI order rises from 0.58 to 0.85, precision@k from 0.69 to 0.90, and
  scoring is about 2x faster. Scores change for all continuous features and are
  lower for strong dependence, because the bins are coarser. Rankings change
  wherever features differ in shape. `binning="fd", bias_correction="shuffle"`
  restores the previous behaviour exactly.
- Integer-valued columns with at most 32 distinct values are used as
  categories. A column with more may be ordinal (counts, amounts) or nominal
  (codes, IDs). With the default `discrete_features="auto"`, each such column
  uses whichever view has the larger bias-corrected MI with the target: its
  values as categories, or rank bins. Pairwise MI chooses per pair. Non-numeric
  columns encoded with `encoding=` are always used as categories. An explicit
  `discrete_features` turns the choice off; integer columns it does not list
  are then binned. The choice is only made with corrections that handle sparse
  tables (`auto` and the permutation corrections).

- `select_features_by_cmim` and `CMIMSelector` no longer accept `early_stopping`.
  Scores are now updated incrementally, which already skips the work early stopping
  used to avoid.
- Removed `fast_mi.feature_selection_legacy`. Nothing in the package used it.
- MI scores change slightly, and are more accurate, because `discretize` changed:
  - Binning is deterministic. Results used to depend on the global NumPy random
    state.
  - Bins follow `np.histogram` exactly.
  - Continuous columns with a large magnitude (above about 1e5) or a tiny scale are
    now binned. Before, every distinct value became its own category, which inflated
    their scores.
  - Rankings on typical data are stable, but stored scores from earlier versions are
    not directly comparable.

- mRMR, CMIM and JMI now honour `target_type`. With the default
  (`"binary"`) or `"classification"`, the target is used as class labels
  as-is. Previously it was always discretised as if it were continuous.
  Continuous targets therefore need `target_type="continuous"` or
  `"regression"`. A `UserWarning` flags non-integer float targets that are
  given a discrete `target_type`.

- MI scores from `select_features_by_mutual_information` and
  `pairwise_mutual_information`, and the `relevance`/`redundancy` returned by the
  rankers, are now clipped at 0. Rankings still use the unclipped estimates.
- `+inf` and `-inf` in features are now treated as missing, grouped with NaN,
  and a `UserWarning` names the affected columns. Before, any column containing an
  inf silently scored 0.

### Fixed

- mRMR, CMIM and JMI accept string and categorical class labels.

- Features are now converted to `float64` instead of `float32`. Integer columns
  above 2**24, such as large IDs, are no longer merged by rounding. Internal
  feature arrays use twice the memory.
- Any NaN in a feature crashed `pairwise_mutual_information`, mRMR, CMIM and JMI.
  NaN is now treated as its own category.
- CMIM and JMI joint variables were corrupted for negative or non-integer labels
  (`_encode_pair` collisions).
- `discretize` failed or ran out of memory on columns whose IQR is tiny relative to
  their range.
- Counting a joint table of two high-cardinality columns could allocate a huge dense
  table.
- `encode_features` no longer mutates its input. It also no longer label-encodes
  numeric columns stored as `object`.
- Invalid `target_type`, missing target values, 1-D features, empty input and invalid
  `n_jobs` now raise clear `ValueError`s. `n_jobs=-1` uses at least one worker.

### Performance

- Small-range integer labels are factorised with `bincount` instead of
  `np.unique` (3x faster for that step); scores are 10-15% faster.
- `pairwise_mutual_information`, mRMR, CMIM and JMI compute pairwise MI from one
  shared int32 code matrix instead of sending four float columns per pair to
  the workers. mRMR at n=1e5, p=30 takes 0.50 s serially (was 1.02 s) and
  0.22 s with 8 processes (was 0.66 s).
- scikit-learn and SciPy are imported lazily, and the selectors are loaded on
  first access. `import fastmi` takes 0.19 s instead of 0.40 s.
- Joint counts use `np.bincount` instead of `np.histogram2d`, about 4.5x faster.
- CMIM updates its scores incrementally, about 20x faster at p=30.
- Pairwise MI reuses discretised columns, about 2x faster.
- Removed the redundant `Counter`-based log-probability dictionaries, which were
  built with a Python loop over every row. JMI factorises each column once instead
  of once per pair. At n=1e5, p=10: JMI is 27% faster, CMIM 23% and pairwise MI 17%.
  Output is identical.
- Missing values use integer codes instead of a `"NaN"` string label, about 3x
  faster on columns with NaNs. Scores are identical.

## 0.1.0

- Initial version: histogram mutual information with a shuffle bias
  correction, pairwise MI, mRMR, CMIM and JMI rankers, label and frequency
  encoding, and scikit-learn selectors. Not published on PyPI.
