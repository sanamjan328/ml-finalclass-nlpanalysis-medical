"""Top-k chi-squared filter. Labels are read in ``fit`` and nowhere else."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.utils.validation import check_is_fitted


class ChiSquaredFilter(TransformerMixin, BaseEstimator):
    """Keep the k columns with the highest chi-squared scores.

    TF-IDF inputs are non-negative, which is what ``chi2`` requires. When the
    matrix has fewer than k columns, every column is kept and ``capped_`` is
    true. ``transform`` reuses the support learned in ``fit``.
    """

    def __init__(self, k: int = 2000):
        self.k = k

    def fit(self, X, y):
        features = _as_features(X)
        labels = _as_labels(y, features.shape[0])
        n_features = features.shape[1]
        if n_features < 1:
            raise ValueError("Chi-squared filtering needs at least one column")
        requested = int(self.k)
        if requested < 1:
            raise ValueError("k must be at least 1")
        classes = np.unique(labels)
        if classes.size < 2:
            raise ValueError("Chi-squared filtering needs at least two classes")

        self.k_requested_ = requested
        self.k_ = min(requested, n_features)
        self.capped_ = self.k_ < requested
        self.n_features_in_ = n_features
        self.selector_ = SelectKBest(score_func=chi2, k=self.k_)
        self.selector_.fit(features, labels)
        self.support_ = np.asarray(self.selector_.get_support(), dtype=bool)
        self.scores_ = np.asarray(self.selector_.scores_, dtype=np.float64).copy()
        return self

    def transform(self, X):
        check_is_fitted(self, "selector_")
        return self.selector_.transform(_as_features(X))

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "selector_")
        return self.selector_.get_feature_names_out(input_features)


def _as_features(X):
    if sparse.issparse(X):
        return X.tocsr()
    array = np.asarray(X)
    if array.ndim != 2:
        raise ValueError("Chi-squared filtering expects a 2-dimensional feature matrix")
    return array


def _as_labels(y, n_rows: int) -> np.ndarray:
    if y is None:
        raise ValueError("Chi-squared filtering needs training labels")
    labels = np.asarray(y)
    if labels.ndim != 1:
        raise ValueError("y must be a one-dimensional vector of class labels")
    if len(labels) != n_rows:
        raise ValueError("X and y must have the same number of rows")
    return labels
