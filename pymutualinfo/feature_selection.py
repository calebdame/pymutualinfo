"""Feature selection algorithms using mutual information."""

from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from ._kernel import CodeTable, Permutations, dense_codes, joint_stats, xlogx_sum
from ._polars import as_pandas
from .mutual_information import (
    _TABLE_CORRECTIONS,
    _batch_mi,
    _corrected_mi,
    _encode_target,
    _first_best,
    _mi_discrete,
    _pairwise_codes,
    _prepare_inputs,
    _binning_for,
    _column_indices,
    _column_views,
    _resolve_estimator_options,
    _resolve_n_jobs,
)
from .utils import discretize_with_missing

if TYPE_CHECKING:
    import polars as pl


def _encode_pair(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Encode two discrete arrays into a single joint variable.

    Values are factorised first so the encoding is injective for any labels,
    including negative integers and non-integer floats.
    """
    _, a_idx = np.unique(a, return_inverse=True)
    uniq_b, b_idx = np.unique(b, return_inverse=True)
    return a_idx.reshape(-1).astype(np.int64) * len(uniq_b) + b_idx.reshape(-1)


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
    backend: str = "multiprocessing",
    return_scores: bool = False,
    min_relevance: float | None = None,
    min_redundancy: float | None = None,
    binning: str | None = None,
    n_bins: int | str | None = None,
    bias_correction: str | None = None,
    discrete_features=None,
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
    binning, n_bins, bias_correction, discrete_features : optional
        Estimator options, as in
        :func:`pymutualinfo.select_features_by_mutual_information`.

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
        mutual information between features ``(n_features, n_features)``.
    """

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

    if verbose:
        print("Calculating MI matrix with target included:")

    target_codes = _encode_target(flat_target, target_type, bin_kwargs)
    combined = np.column_stack([features_array, target_codes])
    col_binning = _column_views(
        features_array, features, discrete_features, encoding, bin_kwargs, correction, target_codes
    )
    full_matrix, table = _pairwise_codes(
        combined,
        n_jobs,
        verbose,
        binning=col_binning,
        correction=correction,
        discrete_columns=[features_array.shape[1]],
    )

    n_features = features_array.shape[1]
    relevance = full_matrix[:n_features, n_features]
    redundancy = full_matrix[:n_features, :n_features]

    keep_mask = np.ones(n_features, dtype=bool)
    if min_relevance is not None:
        keep_mask &= relevance >= min_relevance
    if min_redundancy is not None:
        keep_mask &= redundancy.max(axis=1) >= min_redundancy

    n_samples = features_array.shape[0]
    target = table.codes[:, n_features]
    permutations = Permutations(n_samples)

    # CMIM score: I(X;Y) before anything is selected, then
    # min_{s in selected} I(X;Y|X_s) with I(X;Y|X_s) = I(X;(Y,X_s)) - I(X;X_s).
    # Each round only the conditional MI against the newest selected feature
    # is new, so the running minimum is updated incrementally (O(p*k) MI
    # evaluations instead of O(p*k^2)).
    selected: list[int] = []
    remaining = keep_mask.copy()
    cmim = relevance.astype(np.float64).copy()

    executor = ThreadPoolExecutor(n_jobs) if n_jobs > 1 else None
    try:
        while remaining.any():
            candidates = np.flatnonzero(remaining)
            if selected:
                last = selected[-1]
                joint, n_joint = _target_with_column(table, target, last)
                raw = _batch_mi(
                    table,
                    candidates,
                    joint,
                    n_joint,
                    correction,
                    permutations,
                    executor=executor,
                    n_jobs=n_jobs,
                )
                value = raw / n_samples - redundancy[candidates, last]
                cmim[candidates] = (
                    value if len(selected) == 1 else np.minimum(cmim[candidates], value)
                )
            best_idx = int(candidates[_first_best(cmim[candidates])])  # ties: first column
            selected.append(best_idx)
            remaining[best_idx] = False
    finally:
        if executor is not None:
            executor.shutdown()

    ranking = np.array(selected, dtype=np.intp)
    if return_scores:
        return ranking, np.maximum(relevance, 0.0), np.maximum(redundancy, 0.0)
    return ranking


def _joint_mi_with_target(
    table: CodeTable,
    columns: np.ndarray,
    partner: int,
    target_column: int,
    correction: str,
    permutations: Permutations,
    executor: ThreadPoolExecutor | None,
    n_jobs: int,
) -> np.ndarray:
    """``n`` times ``I((X_j, X_partner); Y)`` for each ``j`` in *columns*.

    The table of ``(X_j, X_partner, Y)`` is the table of ``X_j`` against the joint
    variable ``(Y, X_partner)``, the one CMIM conditions on. The margin of the pair
    is the table of ``X_j`` against ``X_partner``. The permutation corrections permute Y.
    """
    target = table.codes[:, target_column]
    if correction in _TABLE_CORRECTIONS:
        values = []
        for j in columns:
            i, k = sorted((int(j), partner))
            pair = table.codes[:, i].astype(np.int64) * int(table.levels[k]) + table.codes[:, k]
            values.append(_mi_discrete(pair, target, correction=correction))
        return np.array(values, dtype=np.float64)

    partner_codes = table.codes[:, partner]
    joint, n_joint = _target_with_column(table, target, partner)
    xlogx, occupied = joint_stats(table, columns, joint, n_joint, executor, n_jobs)
    pair_xlogx, pair_levels = joint_stats(
        table, columns, partner_codes, int(table.levels[partner]), executor, n_jobs
    )

    def permuted(r: int, which: np.ndarray) -> np.ndarray:
        shuffled, n_shuffled = _target_with_column(table, permutations.apply(target, r), partner)
        return joint_stats(table, columns[which], shuffled, n_shuffled, executor, n_jobs)[0]

    return _corrected_mi(
        correction,
        table.n,
        xlogx,
        occupied,
        pair_xlogx,
        pair_levels,
        table.xlogx[target_column],
        int(table.levels[target_column]),
        permuted,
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
    backend: str = "multiprocessing",
    return_scores: bool = False,
    binning: str | None = None,
    n_bins: int | str | None = None,
    bias_correction: str | None = None,
    discrete_features=None,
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
    binning, n_bins, bias_correction, discrete_features : optional
        Estimator options, as in
        :func:`pymutualinfo.select_features_by_mutual_information`.

    Returns
    -------
    ranking : numpy.ndarray
        Indices of features ordered from most to least informative
        ``(n_features,)``.
    scores : numpy.ndarray, optional
        Only returned when ``return_scores=True``. Final JMI score assigned to
        each feature ``(n_features,)``.
    """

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

    if verbose:
        print("Calculating MI matrix with target included:")

    target_codes = _encode_target(flat_target, target_type, bin_kwargs)
    combined = np.column_stack([features_array, target_codes])
    col_binning = _column_views(
        features_array, features, discrete_features, encoding, bin_kwargs, correction, target_codes
    )
    full_matrix, table = _pairwise_codes(
        combined,
        n_jobs,
        verbose,
        binning=col_binning,
        correction=correction,
        discrete_columns=[features_array.shape[1]],
    )

    n_features = features_array.shape[1]
    relevance = full_matrix[:n_features, n_features]
    n_samples = features_array.shape[0]
    permutations = Permutations(n_samples)

    # JMI score of a column: its relevance plus I((X, X_s); Y) for every selected
    # X_s. Each round adds the term of the newest selected column.
    scores = relevance.copy()
    selected: list[int] = []
    remaining = np.ones(n_features, dtype=bool)
    executor = ThreadPoolExecutor(n_jobs) if n_jobs > 1 else None
    try:
        while remaining.any():
            candidates = np.flatnonzero(remaining)
            best_idx = int(candidates[_first_best(scores[candidates])])  # ties: first column
            selected.append(best_idx)
            remaining[best_idx] = False
            rest = np.flatnonzero(remaining)
            if rest.size:
                scores[rest] += (
                    _joint_mi_with_target(
                        table, rest, best_idx, n_features, correction, permutations, executor, n_jobs
                    )
                    / n_samples
                )
    finally:
        if executor is not None:
            executor.shutdown()

    ranking = np.array(selected, dtype=np.intp)
    if return_scores:
        return ranking, scores
    return ranking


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
    n_bins: int | str | None = None,
    bias_correction: str | None = None,
    discrete_features=None,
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
        features_array, features, discrete_features, encoding, bin_kwargs, correction, target_codes
    )
    n_samples, n_features = features_array.shape
    cols = (
        np.arange(n_features)
        if candidates is None
        else _column_indices(candidates, n_features, "candidates")
    )
    codes, n_levels, relevance = {}, {}, {}
    for i in cols:
        disc = discretize_with_missing(features_array[:, i], **_binning_for(views, int(i)))
        uniq, idx = np.unique(disc, return_inverse=True)
        codes[i] = idx.reshape(-1).astype(np.int64)
        n_levels[i] = len(uniq)
        relevance[i] = _mi_discrete(codes[i], target_codes, correction=correction) / n_samples
    out = np.zeros((n_features, n_features))
    for a, i in enumerate(cols):
        for j in cols[a + 1 :]:
            pair = codes[i] * n_levels[j] + codes[j]
            joint = _mi_discrete(pair, target_codes, correction=correction) / n_samples
            out[i, j] = out[j, i] = joint - relevance[i] - relevance[j]
    return out
