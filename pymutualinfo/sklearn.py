"""Scikit-learn compatible feature selectors using fast mutual information routines."""

from __future__ import annotations

import inspect
import warnings
from numbers import Integral
from typing import Callable, Optional

import numpy as np
import pandas as pd
from sklearn import get_config
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.exceptions import NotFittedError
from sklearn.utils import check_array, check_consistent_length, column_or_1d

from ._inputs import warn_user
from ._polars import as_pandas, is_polars_frame, output_frame
from .ksg import ksg_mutual_information
from .mutual_information import (
    DEFAULT_REFINE_ALPHA,
    TIE_TOLERANCE,
    _unclipped_scores,
    select_features_by_mrmr,
)
from .feature_selection import _jmi, select_features_by_cmim

# scikit-learn 1.6 renamed the argument.
_ALLOW_NAN = (
    {"ensure_all_finite": False}
    if "ensure_all_finite" in inspect.signature(check_array).parameters
    else {"force_all_finite": False}
)


class _SelectorNotFittedError(NotFittedError, RuntimeError):
    """scikit-learn's error, and the ``RuntimeError`` raised up to 0.3.0."""


def _check_table(X, estimator_name: str):
    """Return *X* as a DataFrame or 2-D array; raise scikit-learn's usual errors.

    A DataFrame stays one, so string, date and nullable columns keep their types.
    """
    if not (isinstance(X, pd.DataFrame) or is_polars_frame(X)):
        as_pandas(X)  # a LazyFrame gets its own error
        return check_array(X, dtype=None, estimator=estimator_name, **_ALLOW_NAN)
    for axis, unit in enumerate(["sample", "feature"]):
        if X.shape[axis] == 0:
            raise ValueError(
                f"Found array with 0 {unit}(s) (shape={X.shape}) while a minimum of 1 "
                f"is required by {estimator_name}."
            )
    if any(getattr(dtype, "kind", "") == "c" for dtype in X.dtypes):
        raise ValueError("Complex data not supported")
    return X


def _column_names(X) -> np.ndarray | None:
    """Column names of a table when all of them are strings, else ``None``."""
    names = list(getattr(X, "columns", []))
    if names and all(isinstance(name, str) for name in names):
        return np.asarray(names, dtype=object)
    return None


class _BaseSelector(TransformerMixin, BaseEstimator):
    """Base class for MI-based feature selectors.

    Attributes
    ----------
    ranking_ : ndarray
        Column indices, best first. With ``k_features``, the mRMR, CMIM and JMI
        selectors rank only that many columns.
    scores_ : ndarray
        MI of every column with the target in nats, in column order. The rankers also
        weigh redundancy, so their ranking does not follow these scores alone.
    k_features_ : int
        Number of columns that ``transform`` returns.
    n_features_in_ : int
        Number of features seen during ``fit``.
    feature_names_in_ : ndarray of str
        Column names seen during ``fit``; only set when all of them are strings.
    """

    def __init__(
        self,
        *,
        k_features: Optional[int] = None,
        target_type: str | None = None,
        sample: float = 1.0,
        random_state: int | np.random.Generator | np.random.RandomState | None = None,
        encoding: str | None = None,
        n_jobs: int | None = None,
        verbose: bool | None = None,
        backend: str = "multiprocessing",
        binning: str | None = None,
        n_bins: int | str | Callable[[int], int] | None = None,
        bias_correction: str | None = None,
        discrete_features=None,
        refine_alpha: float = DEFAULT_REFINE_ALPHA,
        refine_factors=None,
    ) -> None:
        self.k_features = k_features
        self.target_type = target_type
        self.sample = sample
        self.random_state = random_state
        self.encoding = encoding
        self.n_jobs = n_jobs
        self.verbose = verbose
        self.backend = backend
        self.binning = binning
        self.n_bins = n_bins
        self.bias_correction = bias_correction
        self.discrete_features = discrete_features
        self.refine_alpha = refine_alpha
        self.refine_factors = refine_factors

    def _select(self, X, y) -> tuple[np.ndarray, np.ndarray]:
        """Ranking, best first, and the MI of every column with the target."""
        raise NotImplementedError

    def __sklearn_tags__(self):  # scikit-learn >= 1.6
        tags = super().__sklearn_tags__()
        tags.target_tags.required = True
        tags.input_tags.allow_nan = True
        tags.input_tags.string = self.encoding is not None
        tags.input_tags.categorical = self.encoding is not None
        return tags

    def _more_tags(self):  # scikit-learn < 1.6
        types = ["2darray"] if self.encoding is None else ["2darray", "string"]
        return {"requires_y": True, "allow_nan": True, "X_types": types}

    def fit(self, X, y):  # type: ignore[override]
        """Rank the columns of *X* by their information about *y*."""
        name = type(self).__name__
        if y is None:
            raise ValueError(
                f"This {name} estimator requires y to be passed, but the target y is None."
            )
        if self.k_features is not None and (
            isinstance(self.k_features, bool)
            or not isinstance(self.k_features, Integral)
            or self.k_features < 0
        ):
            raise ValueError(f"k_features must be None or an integer >= 0, got {self.k_features!r}")
        X = _check_table(X, name)
        y = as_pandas(y)
        if not isinstance(y, pd.Series):
            y = column_or_1d(y, warn=True)
        check_consistent_length(X, y)
        self.n_features_in_ = int(X.shape[1])
        names = _column_names(X)
        if names is not None:
            self.feature_names_in_ = names
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        ranking, scores = self._select(X, y)
        self.ranking_ = np.asarray(ranking)
        self.scores_ = np.maximum(scores, 0.0)
        n_ranked = int(self.ranking_.shape[0])
        if self.k_features is None:
            self.k_features_ = n_ranked
        else:
            self.k_features_ = min(int(self.k_features), n_ranked)
            if self.k_features_ < int(self.k_features):
                warn_user(
                    f"k_features={self.k_features} but only {n_ranked} features "
                    "were ranked (e.g. removed by min_relevance/min_redundancy); "
                    f"transform will return {n_ranked} columns."
                )
        return self

    def _check_fitted(self) -> None:
        if not hasattr(self, "ranking_"):
            raise _SelectorNotFittedError(
                f"This {type(self).__name__} instance is not fitted yet. Call 'fit' "
                "with appropriate arguments before using this estimator."
            )

    def _check_names(self, X) -> None:
        """Compare the column names of *X* with those seen in ``fit``."""
        fitted = getattr(self, "feature_names_in_", None)
        names = _column_names(X)
        name = type(self).__name__
        if fitted is None and names is None:
            return
        if fitted is None:
            warnings.warn(f"X has feature names, but {name} was fitted without feature names")
        elif names is None:
            warnings.warn(
                f"X does not have valid feature names, but {name} was fitted with feature names"
            )
        elif not np.array_equal(names, fitted):
            message = "The feature names should match those that were passed during fit.\n"
            unseen = sorted(set(names) - set(fitted))
            missing = sorted(set(fitted) - set(names))
            for title, group in [
                ("Feature names unseen at fit time", unseen),
                ("Feature names seen at fit time, yet now missing", missing),
            ]:
                if group:
                    lines = [f"- {n}\n" for n in group[:5]] + ["- ...\n"] * (len(group) > 5)
                    message += f"{title}:\n" + "".join(lines)
            if not unseen and not missing:
                message += "Feature names must be in the same order as they were in fit.\n"
            raise ValueError(message)

    def _pandas_output(self) -> bool:
        """Whether ``set_output`` or the global configuration asks for pandas."""
        default = get_config().get("transform_output")
        return getattr(self, "_sklearn_output_config", {}).get("transform", default) == "pandas"

    def transform(self, X):  # type: ignore[override]
        """Return the selected columns of *X*, best first."""
        self._check_fitted()
        name = type(self).__name__
        X = _check_table(X, name)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, but {name} is expecting "
                f"{self.n_features_in_} features as input (it was fitted with "
                f"{self.n_features_in_})."
            )
        self._check_names(X)
        cols = self.ranking_[: self.k_features_]
        if is_polars_frame(X):
            selected = X[:, cols.tolist()]
            return output_frame(selected) if self._pandas_output() else selected
        return X.iloc[:, cols] if isinstance(X, pd.DataFrame) else X[:, cols]

    def get_support(self, indices: bool = False) -> np.ndarray:
        """Mask of the selected columns, or their sorted indices.

        ``transform`` orders the columns by rank; use ``ranking_`` for that order.
        """
        self._check_fitted()
        mask = np.zeros(self.n_features_in_, dtype=bool)
        mask[self.ranking_[: self.k_features_]] = True
        return np.flatnonzero(mask) if indices else mask

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        """Return the names of the selected features, in ranking order."""
        self._check_fitted()
        if input_features is None:
            if hasattr(self, "feature_names_in_"):
                names = self.feature_names_in_
            else:
                names = np.array([f"x{i}" for i in range(self.n_features_in_)], dtype=object)
        else:
            names = np.asarray(input_features, dtype=object)
            if len(names) != self.n_features_in_:
                raise ValueError(
                    f"input_features has {len(names)} names, expected {self.n_features_in_}."
                )
            if hasattr(self, "feature_names_in_") and not np.array_equal(
                names, self.feature_names_in_
            ):
                raise ValueError("input_features does not match feature_names_in_.")
        return np.asarray(names[self.ranking_[: self.k_features_]], dtype=object)


class FastMISelector(_BaseSelector):
    """Select features by ranking mutual information with the target.

    Parameters
    ----------
    estimator : {"histogram", "ksg"}, default "histogram"
        ``"histogram"`` ranks by :func:`pymutualinfo.select_features_by_mutual_information`.
        ``"ksg"`` ranks by :func:`pymutualinfo.ksg_mutual_information`, the
        nearest-neighbour estimator with scikit-learn's numbers. It is slower, rejects
        missing values and does not use ``binning``, ``n_bins``, ``bias_correction``,
        ``refine_alpha``,
        ``backend`` or ``verbose``.
    n_neighbors : int, default 3
        Number of neighbours for ``estimator="ksg"``.

    The other parameters are those of the functions.
    """

    def __init__(
        self,
        *,
        k_features: Optional[int] = None,
        target_type: str | None = None,
        sample: float = 1.0,
        random_state: int | np.random.Generator | np.random.RandomState | None = None,
        encoding: str | None = None,
        n_jobs: int | None = None,
        verbose: bool | None = None,
        backend: str = "multiprocessing",
        binning: str | None = None,
        n_bins: int | str | Callable[[int], int] | None = None,
        bias_correction: str | None = None,
        discrete_features=None,
        refine_alpha: float = DEFAULT_REFINE_ALPHA,
        refine_factors=None,
        estimator: str = "histogram",
        n_neighbors: int = 3,
    ) -> None:
        super().__init__(
            k_features=k_features,
            target_type=target_type,
            sample=sample,
            random_state=random_state,
            encoding=encoding,
            n_jobs=n_jobs,
            verbose=verbose,
            backend=backend,
            binning=binning,
            n_bins=n_bins,
            bias_correction=bias_correction,
            discrete_features=discrete_features,
            refine_alpha=refine_alpha,
            refine_factors=refine_factors,
        )
        self.estimator = estimator
        self.n_neighbors = n_neighbors

    def __sklearn_tags__(self):  # scikit-learn >= 1.6
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = self.estimator != "ksg"
        return tags

    def _more_tags(self):  # scikit-learn < 1.6
        return {"allow_nan": self.estimator != "ksg"}

    def _select(self, X, y):
        if self.estimator not in {"histogram", "ksg"}:
            raise ValueError(f"estimator must be 'histogram' or 'ksg', got {self.estimator!r}")
        if self.estimator == "ksg":
            unused = [
                name
                for name in ("binning", "n_bins", "bias_correction")
                if getattr(self, name) is not None
            ]
            if unused:
                raise ValueError(f"{unused} have no effect with estimator='ksg'; leave them unset")
            scores = ksg_mutual_information(
                X,
                y,
                target_type=self.target_type,
                discrete_features=self.discrete_features,
                n_neighbors=self.n_neighbors,
                random_state=self.random_state,
                n_jobs=self.n_jobs,
                sample=self.sample,
                encoding=self.encoding,
            )
        else:
            scores = _unclipped_scores(
                X,
                y,
                target_type=self.target_type,
                n_jobs=self.n_jobs,
                verbose=self.verbose,
                backend=self.backend,
                sample=self.sample,
                random_state=self.random_state,
                encoding=self.encoding,
                binning=self.binning,
                n_bins=self.n_bins,
                bias_correction=self.bias_correction,
                discrete_features=self.discrete_features,
                refine_alpha=self.refine_alpha,
                refine_factors=self.refine_factors,
            )
        # Stable, so tied columns keep their order as in the other rankers; scores
        # closer than the tolerance are tied.
        return np.argsort(-np.round(scores / TIE_TOLERANCE), kind="stable"), scores


class MRMRSelector(_BaseSelector):
    """Select features using the mRMR criterion."""

    def _select(self, X, y):
        ranking, scores, _ = select_features_by_mrmr(
            X,
            y,
            target_type=self.target_type,
            sample=self.sample,
            random_state=self.random_state,
            encoding=self.encoding,
            n_jobs=self.n_jobs,
            verbose=self.verbose,
            backend=self.backend,
            binning=self.binning,
            n_bins=self.n_bins,
            bias_correction=self.bias_correction,
            discrete_features=self.discrete_features,
            refine_alpha=self.refine_alpha,
            refine_factors=self.refine_factors,
            k_features=self.k_features,
            return_scores=True,
        )
        return ranking, scores


class CMIMSelector(_BaseSelector):
    """Select features using the CMIM criterion."""

    def __init__(
        self,
        *,
        k_features: Optional[int] = None,
        target_type: str | None = None,
        sample: float = 1.0,
        random_state: int | np.random.Generator | np.random.RandomState | None = None,
        encoding: str | None = None,
        n_jobs: int | None = None,
        verbose: bool | None = None,
        backend: str = "multiprocessing",
        binning: str | None = None,
        n_bins: int | str | Callable[[int], int] | None = None,
        bias_correction: str | None = None,
        discrete_features=None,
        refine_alpha: float = DEFAULT_REFINE_ALPHA,
        refine_factors=None,
        min_relevance: float | None = None,
        min_redundancy: float | None = None,
    ) -> None:
        super().__init__(
            k_features=k_features,
            target_type=target_type,
            sample=sample,
            random_state=random_state,
            encoding=encoding,
            n_jobs=n_jobs,
            verbose=verbose,
            backend=backend,
            binning=binning,
            n_bins=n_bins,
            bias_correction=bias_correction,
            discrete_features=discrete_features,
            refine_alpha=refine_alpha,
            refine_factors=refine_factors,
        )
        self.min_relevance = min_relevance
        self.min_redundancy = min_redundancy

    def _select(self, X, y):
        ranking, scores, _ = select_features_by_cmim(
            X,
            y,
            target_type=self.target_type,
            sample=self.sample,
            random_state=self.random_state,
            encoding=self.encoding,
            n_jobs=self.n_jobs,
            verbose=self.verbose,
            backend=self.backend,
            binning=self.binning,
            n_bins=self.n_bins,
            bias_correction=self.bias_correction,
            discrete_features=self.discrete_features,
            refine_alpha=self.refine_alpha,
            refine_factors=self.refine_factors,
            min_relevance=self.min_relevance,
            min_redundancy=self.min_redundancy,
            k_features=self.k_features,
            return_scores=True,
        )
        return ranking, scores


class JMISelector(_BaseSelector):
    """Select features using the JMI criterion."""

    def _select(self, X, y):
        ranking, _, scores = _jmi(
            X,
            y,
            target_type=self.target_type,
            sample=self.sample,
            random_state=self.random_state,
            encoding=self.encoding,
            n_jobs=self.n_jobs,
            verbose=self.verbose,
            backend=self.backend,
            binning=self.binning,
            n_bins=self.n_bins,
            bias_correction=self.bias_correction,
            discrete_features=self.discrete_features,
            refine_alpha=self.refine_alpha,
            refine_factors=self.refine_factors,
            k_features=self.k_features,
        )
        return ranking, scores
