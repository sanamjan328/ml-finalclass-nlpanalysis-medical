"""TreeSHAP values for a fitted LightGBM classifier.

Values are on the raw margin, not probabilities. For a binary model, LightGBM
explains the positive class only. For a multiclass model, there is one margin
per class. In both cases the feature values for a row, plus that class's base
value, add up to the model's raw score.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import shap
from scipy import sparse
from sklearn.utils.validation import check_is_fitted


@dataclass(frozen=True)
class TreeShapResult:
    """SHAP values with shape ``(rows, features, classes)``."""

    labels: tuple
    base_value: tuple[float, ...]
    values: np.ndarray
    feature_names: tuple[str, ...]

    def margin(self) -> np.ndarray:
        """Raw margin reconstructed as SHAP sum plus the base value."""
        base = np.asarray(self.base_value, dtype=float)
        return self.values.sum(axis=1) + base


def tree_shap(estimator, rows, feature_names) -> TreeShapResult:
    """Explain ``rows`` with TreeSHAP. ``estimator`` must already be fit."""
    check_is_fitted(estimator, "booster_")
    names = tuple(str(name) for name in feature_names)
    matrix = _matrix(rows, len(names))
    explainer = shap.TreeExplainer(estimator)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="LightGBM binary classifier with TreeExplainer shap values output has changed to a list of ndarray",
            category=UserWarning,
        )
        raw_values = np.asarray(explainer.shap_values(matrix), dtype=float)
    labels, values = _align(raw_values, np.asarray(estimator.classes_))
    base = np.atleast_1d(np.asarray(explainer.expected_value, dtype=float)).ravel()
    if len(base) != len(labels):
        raise ValueError("TreeSHAP base values do not match the explained classes")
    values = np.array(values, dtype=float, copy=True)
    values.setflags(write=False)
    return TreeShapResult(
        labels=labels,
        base_value=tuple(float(item) for item in base),
        values=values,
        feature_names=names,
    )


def _matrix(rows, n_features: int) -> np.ndarray:
    if sparse.issparse(rows):
        matrix = np.asarray(rows.toarray(), dtype=float)
    else:
        matrix = np.asarray(rows, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("pass a matrix of sentences")
    if matrix.shape[1] != n_features:
        raise ValueError("feature names and columns must have the same length")
    if matrix.shape[0] == 0:
        raise ValueError("TreeSHAP needs at least one sentence")
    return matrix


def _align(raw_values: np.ndarray, classes: np.ndarray) -> tuple[tuple, np.ndarray]:
    if raw_values.ndim == 2:
        if len(classes) != 2:
            raise ValueError("a single TreeSHAP output requires a binary classifier")
        label = classes[1].item() if hasattr(classes[1], "item") else classes[1]
        return (label,), raw_values[:, :, None]
    if raw_values.ndim == 3 and raw_values.shape[2] == len(classes):
        labels = tuple(item.item() if hasattr(item, "item") else item for item in classes)
        return labels, raw_values
    raise ValueError("TreeSHAP output does not match the fitted classes")
