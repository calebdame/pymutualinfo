"""Feature selection algorithms using mutual information."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Tuple

import numpy as np
import pandas as pd

from ._kernel import CodeTable, dense_codes, dense_limit, joint_stats, xlogx_sum
from ._inputs import warn_deprecated
from ._null import ExpectedCounts
from ._polars import as_pandas
from .mutual_information import (
    DEFAULT_REFINE_ALPHA,
    _TABLE_CORRECTIONS,
    _Ranker,
    _corrected_mi,
    _encode_target,
    _first_best,
    _mi_discrete,
    _prepare_inputs,
    _resolve_k,
    _binning_for,
    _check_alpha,
    _column_indices,
    _column_views,
    _resolve_estimator_options,
    _resolve_factors,
    _resolve_n_jobs,
)
from .utils import discretize_with_missing

if TYPE_CHECKING:
    import polars as pl


def _target_with_column(table: CodeTable, target: np.ndarray, column: int) -> tuple[np.ndarray, int]:
    """Dense codes of the joint variable (Y, X_column) and their number.

    CMIM conditions on this variable and JMI counts against it. *target* holds the
    codes of Y, permuted or not.
    """
    levels = int(table.levels[column])
    joint = target.astype(np.int64) * levels + table.codes[:, column]
    return dense_codes(joint, (int(target.max()) + 1) * levels)


def select_features_by_cmim(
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
    min_relevance: float | None = None,
    min_redundancy: float | None = None,
    binning: str | None = None,
    n_bins: int | str | Callable[[int], int] | None = None,
    bias_correction: str | None = None,
    discrete_features=None,
    refine_alpha: float = DEFAULT_REFINE_ALPHA,
    refine_factors=None,
    k_features: int | None = None,
    backend: str | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray] | np.ndarray:
    """Rank features using the Conditional Mutual Information Maximisation (CMIM) criterion.

    Parameters
    ----------
    features : pandas.DataFrame, polars.DataFrame or numpy.ndarray
        Feature matrix of shape ``(n_samples, n_features)``.
    target : pandas.Series, polars.Series or numpy.ndarray
        Target vector of shape ``(n_samples,)``.
    return_scores : bool, optional
        If ``True``, also return intermediate MI quantities used during ranking.
    min_relevance : float, optional
        Minimum mutual information with the target required for a feature to be
        considered.  Features below this threshold are removed before ranking.
    min_redundancy : float, optional
        Minimum maximum pairwise mutual information with other features required
        for a feature to remain.  Features that are largely independent from all
        others can be pruned by setting this threshold.
    binning, n_bins, bias_correction, discrete_features, refine_alpha, refine_factors : optional
        Estimator options, as in
        :func:`pymutualinfo.select_features_by_mutual_information`.
    k_features : int, optional
        Stop after this many features: the ranking then holds the best
        ``k_features`` columns, the same ones as the start of the full ranking,
        and only the pairs that these choices need are scored. ``None`` ranks
        every column. With ``min_redundancy`` all pairs are scored anyway.

    Returns
    -------
    ranking : numpy.ndarray
        Indices of features ordered from most to least informative.  Features
        removed by ``min_relevance`` or ``min_redundancy`` thresholds do not
        appear in this array.
    relevance : numpy.ndarray, optional
        Only returned when ``return_scores=True``. Mutual information between
        each feature and the target ``(n_features,)``.
    redundancy : numpy.ndarray, optional
        Only returned when ``return_scores=True``. Symmetric matrix of pairwise
        mutual information between features ``(n_features, n_features)``. With
        ``k_features`` it holds NaN for the pairs that were not scored.
    """

    ranking, relevance, redundancy = _cmim(
        features,
        target,
        target_type=target_type,
        sample=sample,
        random_state=random_state,
        encoding=encoding,
        n_jobs=n_jobs,
        verbose=verbose,
        min_relevance=min_relevance,
        min_redundancy=min_redundancy,
        binning=binning,
        n_bins=n_bins,
        bias_correction=bias_correction,
        discrete_features=discrete_features,
        refine_alpha=refine_alpha,
        refine_factors=refine_factors,
        k_features=k_features,
        backend=backend,
        keep_pairs=return_scores,
    )
    if return_scores:
        return ranking, np.maximum(relevance, 0.0), np.maximum(redundancy, 0.0)
    return ranking


def _cmim(
    features,
    target,
    *,
    target_type,
    sample,
    random_state,
    encoding,
    n_jobs,
    verbose,
    min_relevance,
    min_redundancy,
    binning,
    n_bins,
    bias_correction,
    discrete_features,
    refine_alpha,
    refine_factors,
    k_features,
    backend,
    keep_pairs=False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Ranking, MI of every column with the target and, with *keep_pairs*, redundancy."""
    if min_relevance is not None:
        warn_deprecated(
            "min_relevance",
            "Remove columns before the ranking by their score or by p_adjusted of "
            "mutual_information_test.",
        )
    if min_redundancy is not None:
        warn_deprecated("min_redundancy", "Leave it out: it removes good columns too.")
    features, target = as_pandas(features), as_pandas(target)
    verbose = bool(verbose)
    n_jobs = _resolve_n_jobs(n_jobs, backend)
    bin_kwargs, correction = _resolve_estimator_options(binning, n_bins, bias_correction)

    features_array, flat_target, target_type = _prepare_inputs(
        features,
        target,
        target_type=target_type,
        sample=sample,
        random_state=random_state,
        encoding=encoding,
    )

    n_features = features_array.shape[1]
    _resolve_k(k_features, n_features)  # validates before the work starts
    target_codes = _encode_target(flat_target, target_type, bin_kwargs)
    col_binning = _column_views(
        features_array, features, discrete_features, encoding, bin_kwargs, target_codes,
        _check_alpha(refine_alpha),
        _resolve_factors(refine_factors, bin_kwargs, n_bins),
        n_jobs,
    )
    with _Ranker(
        features_array, target_codes, col_binning, correction, n_jobs, verbose, k_features,
        keep_pairs=keep_pairs or min_redundancy is not None,
    ) as ranker:  # fmt: skip
        relevance = ranker.relevance
        keep_mask = np.ones(n_features, dtype=bool)
        if min_relevance is not None:
            keep_mask &= relevance >= min_relevance
        if min_redundancy is not None:
            keep_mask &= ranker.all_pairs().max(axis=1) >= min_redundancy

        # CMIM score: I(X;Y) before anything is selected, then
        # min_{s in selected} I(X;Y|X_s) with I(X;Y|X_s) = I(X;(Y,X_s)) - I(X;X_s).
        # Each round only the conditional MI against the newest selected feature
        # is new, so the running minimum is updated incrementally (O(p*k) MI
        # evaluations instead of O(p*k^2)). Conditional MI is never negative, so an
        # estimate below 0 counts as 0, and the relevance decides between equal scores.
        # A column that says nothing at all thus never comes before one that does.
        selected: list[int] = []
        remaining = keep_mask.copy()
        cmim = relevance.astype(np.float64).copy()
        while remaining.any() and len(selected) < ranker.n_ranked:
            candidates = np.flatnonzero(remaining)
            if selected:
                last = selected[-1]
                joint, n_joint = _target_with_column(ranker.table, ranker.target, last)
                value = ranker.mi_with(candidates, joint, n_joint) - ranker.against(last, candidates)
                cmim[candidates] = (
                    value if len(selected) == 1 else np.minimum(cmim[candidates], value)
                )
            scores = np.maximum(cmim[candidates], 0.0) if selected else relevance[candidates]
            best_idx = int(candidates[_first_best(scores, ties=relevance[candidates])])
            selected.append(best_idx)
            remaining[best_idx] = False
            ranker.step()
        if keep_pairs and k_features is None:
            ranker.all_pairs()
    return np.array(selected, dtype=np.intp), relevance, ranker.redundancy


def _joint_mi_with_target(ranker: _Ranker, columns: np.ndarray, partner: int) -> np.ndarray:
    """``I((X_j, X_partner); Y)`` in nats for each ``j`` in *columns*.

    The table of ``(X_j, X_partner, Y)`` is the table of ``X_j`` against the joint
    variable ``(Y, X_partner)``, the one CMIM conditions on. The margin of the pair
    is the table of ``X_j`` against ``X_partner``. The permutation corrections permute Y.
    """
    table, target, correction = ranker.table, ranker.target, ranker.correction
    if correction in _TABLE_CORRECTIONS:
        values = []
        for j in columns:
            i, k = sorted((int(j), partner))
            pair = table.codes[:, i].astype(np.int64) * int(table.levels[k]) + table.codes[:, k]
            values.append(_mi_discrete(pair, target, correction=correction))
        return np.array(values, dtype=np.float64) / ranker.n

    def stats(other: np.ndarray, n_other: int, which: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return joint_stats(table, columns[which], other, n_other, ranker.executor, ranker.n_jobs)

    everything = np.arange(len(columns))
    xlogx, occupied = stats(*_target_with_column(table, target, partner), everything)
    pair_xlogx, pair_levels = stats(
        table.codes[:, partner], int(table.levels[partner]), everything
    )
    count_target = np.bincount(target, minlength=ranker.n_target)

    def expected() -> np.ndarray:
        partner_codes = table.codes[:, partner].astype(np.int64)
        totals = []
        for j in columns:
            levels = int(table.levels[j])
            cells = int(table.levels[partner]) * levels
            pair = partner_codes * levels + table.codes[:, j]
            counts = (
                np.bincount(pair, minlength=cells)
                if cells <= dense_limit(ranker.n)
                else np.unique(pair, return_counts=True)[1]
            )
            totals.append(ranker.target_null.total(counts))
        return np.array(totals)

    def permuted(r: int, which: np.ndarray) -> np.ndarray:
        shuffled = ranker.permutations.apply(target, r)
        return stats(*_target_with_column(table, shuffled, partner), which)[0]

    return (
        _corrected_mi(
            correction,
            ranker.n,
            xlogx,
            occupied,
            pair_xlogx,
            pair_levels,
            xlogx_sum(count_target),
            int(np.count_nonzero(count_target)),
            permuted,
            expected,
        )
        / ranker.n
    )


def select_features_by_jmi(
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
    n_bins: int | str | Callable[[int], int] | None = None,
    bias_correction: str | None = None,
    discrete_features=None,
    refine_alpha: float = DEFAULT_REFINE_ALPHA,
    refine_factors=None,
    k_features: int | None = None,
    backend: str | None = None,
) -> Tuple[np.ndarray, np.ndarray] | np.ndarray:
    """Rank features using the Joint Mutual Information (JMI) criterion.

    Parameters
    ----------
    features : pandas.DataFrame, polars.DataFrame or numpy.ndarray
        Feature matrix of shape ``(n_samples, n_features)``.
    target : pandas.Series, polars.Series or numpy.ndarray
        Target vector of shape ``(n_samples,)``.
    return_scores : bool, optional
        If ``True``, also return the cumulative JMI score for each feature.
    binning, n_bins, bias_correction, discrete_features, refine_alpha, refine_factors : optional
        Estimator options, as in
        :func:`pymutualinfo.select_features_by_mutual_information`.
    k_features : int, optional
        Stop after this many features: the ranking then holds the best
        ``k_features`` columns, the same ones as the start of the full ranking,
        and only the pairs that these choices need are scored. ``None`` ranks
        every column.

    Returns
    -------
    ranking : numpy.ndarray
        Indices of features ordered from most to least informative
        ``(n_features,)``, or the best ``k_features`` of them.
    scores : numpy.ndarray, optional
        Only returned when ``return_scores=True``. JMI score of each feature
        ``(n_features,)``: its relevance plus its joint MI with every feature ranked
        before it. With ``k_features``, a feature outside the ranking has the score
        it reached when the ranking stopped.
    """

    ranking, scores, _ = _jmi(
        features,
        target,
        target_type=target_type,
        sample=sample,
        random_state=random_state,
        encoding=encoding,
        n_jobs=n_jobs,
        verbose=verbose,
        binning=binning,
        n_bins=n_bins,
        bias_correction=bias_correction,
        discrete_features=discrete_features,
        refine_alpha=refine_alpha,
        refine_factors=refine_factors,
        k_features=k_features,
        backend=backend,
    )
    return (ranking, scores) if return_scores else ranking


def _jmi(
    features,
    target,
    *,
    target_type,
    sample,
    random_state,
    encoding,
    n_jobs,
    verbose,
    binning,
    n_bins,
    bias_correction,
    discrete_features,
    refine_alpha,
    refine_factors,
    k_features,
    backend,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ranking, JMI scores and the MI of every column with the target."""
    features, target = as_pandas(features), as_pandas(target)
    verbose = bool(verbose)
    n_jobs = _resolve_n_jobs(n_jobs, backend)
    bin_kwargs, correction = _resolve_estimator_options(binning, n_bins, bias_correction)

    features_array, flat_target, target_type = _prepare_inputs(
        features,
        target,
        target_type=target_type,
        sample=sample,
        random_state=random_state,
        encoding=encoding,
    )

    n_features = features_array.shape[1]
    _resolve_k(k_features, n_features)  # validates before the work starts
    target_codes = _encode_target(flat_target, target_type, bin_kwargs)
    col_binning = _column_views(
        features_array, features, discrete_features, encoding, bin_kwargs, target_codes,
        _check_alpha(refine_alpha),
        _resolve_factors(refine_factors, bin_kwargs, n_bins),
        n_jobs,
    )
    # JMI score of a column: its relevance plus I((X, X_s); Y) for every selected
    # X_s. Each round adds the term of the newest selected column. The pair knows at least
    # as much as either column, but the estimate of a sparse pair can fall below that, which
    # would put a constant column (whose pair is as dense as X_s alone) before real ones.
    selected: list[int] = []
    remaining = np.ones(n_features, dtype=bool)
    with _Ranker(
        features_array, target_codes, col_binning, correction, n_jobs, verbose, k_features
    ) as ranker:
        scores = ranker.relevance.copy()
        while len(selected) < ranker.n_ranked:
            candidates = np.flatnonzero(remaining)
            best_idx = int(candidates[_first_best(scores[candidates])])  # ties: first column
            selected.append(best_idx)
            remaining[best_idx] = False
            ranker.step()
            rest = np.flatnonzero(remaining)
            if rest.size and len(selected) < ranker.n_ranked:
                least = np.maximum(ranker.first_relevance[rest], ranker.first_relevance[best_idx])
                scores[rest] += np.maximum(_joint_mi_with_target(ranker, rest, best_idx), least)

    ranking = np.array(selected, dtype=np.intp)
    return ranking, scores, ranker.relevance


def pairwise_interaction_information(
    features: pd.DataFrame | pl.DataFrame | np.ndarray,
    target: pd.Series | pl.Series | np.ndarray,
    *,
    target_type: str | None = None,
    sample: float = 1.0,
    random_state: int | np.random.Generator | np.random.RandomState | None = None,
    encoding: str | None = None,
    candidates: np.ndarray | list[int] | None = None,
    binning: str | None = None,
    n_bins: int | str | Callable[[int], int] | None = None,
    bias_correction: str | None = None,
    discrete_features=None,
    refine_alpha: float = DEFAULT_REFINE_ALPHA,
) -> np.ndarray:
    """Interaction information of every feature pair with the target.

    ``S[i, j] = I(X_i, X_j; Y) - I(X_i; Y) - I(X_j; Y)``, in nats. Positive values
    mean the pair carries information that neither feature carries alone
    (synergy, as in XOR); negative values mean the pair is redundant. Pure
    interactions are invisible to MI ranking, mRMR, CMIM and JMI, which all start
    from ``I(X_i; Y)``; ``np.maximum(relevance, S.max(axis=1))`` is a simple
    interaction-aware relevance.

    Parameters
    ----------
    candidates : array of column indices or boolean mask, optional
        Only pairs within these columns are scored (others are 0). All pairs
        cost ``p * (p - 1) / 2`` joint MI evaluations.
    Other parameters are as in
    :func:`pymutualinfo.select_features_by_mutual_information`.

    Returns
    -------
    numpy.ndarray
        Symmetric ``(n_features, n_features)`` matrix with a zero diagonal.
    """
    features, target = as_pandas(features), as_pandas(target)
    bin_kwargs, correction = _resolve_estimator_options(binning, n_bins, bias_correction)
    features_array, flat_target, target_type = _prepare_inputs(
        features,
        target,
        target_type=target_type,
        sample=sample,
        random_state=random_state,
        encoding=encoding,
    )
    target_codes = _encode_target(flat_target, target_type, bin_kwargs)
    views = _column_views(
        features_array, features, discrete_features, encoding, bin_kwargs, target_codes,
        _check_alpha(refine_alpha),
    )
    n_samples, n_features = features_array.shape
    cols = (
        np.arange(n_features)
        if candidates is None
        else _column_indices(candidates, n_features, "candidates")
    )
    null = ExpectedCounts(np.bincount(target_codes.astype(np.int64)), n_samples)
    codes, n_levels, relevance = {}, {}, {}
    for i in cols:
        disc = discretize_with_missing(features_array[:, i], **_binning_for(views, int(i)))
        uniq, idx = np.unique(disc, return_inverse=True)
        codes[i] = idx.reshape(-1).astype(np.int64)
        n_levels[i] = len(uniq)
        relevance[i] = _mi_discrete(codes[i], target_codes, correction=correction, null=null) / n_samples
    out = np.zeros((n_features, n_features))
    for a, i in enumerate(cols):
        for j in cols[a + 1 :]:
            pair = codes[i] * n_levels[j] + codes[j]
            joint = _mi_discrete(pair, target_codes, correction=correction, null=null) / n_samples
            out[i, j] = out[j, i] = joint - relevance[i] - relevance[j]
    return out
