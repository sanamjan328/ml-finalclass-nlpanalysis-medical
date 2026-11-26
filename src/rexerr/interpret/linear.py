"""Largest linear weights, mapped back to feature names.

A binary model stores one coefficient row, for the second class. The first
class is that row with the sign flipped. A multiclass model already stores
one row per class. A sentence contribution is that weight times the
sentence's feature value.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from sklearn.utils.validation import check_is_fitted


@dataclass(frozen=True)
class Coefficient:
    """One weight in the top-positive or top-negative list of a class."""

    label: object
    feature: str
    coefficient: float
    rank: int
    side: str


def class_coefficients(estimator) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(classes, weights)`` with one weight row per class."""
    check_is_fitted(estimator, "coef_")
    classes = np.asarray(estimator.classes_)
    coef = np.asarray(estimator.coef_, dtype=float)
    if coef.ndim == 1:
        coef = coef.reshape(1, -1)
    if coef.ndim != 2:
        raise ValueError("coef_ must be a 1-d or 2-d array")
    if coef.shape[0] == 1 and len(classes) == 2:
        weights = np.vstack([-coef[0], coef[0]])
    elif coef.shape[0] == len(classes):
        weights = coef
    else:
        raise ValueError("coef_ rows do not match the fitted classes")
    return classes, weights


def top_coefficients(estimator, feature_names, n: int = 10) -> list[Coefficient]:
    """The ``n`` largest positive and ``n`` largest negative weights per class.

    Ties keep the earlier feature name. Zero weights are left out.
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    names = [str(name) for name in feature_names]
    classes, weights = class_coefficients(estimator)
    if len(names) != weights.shape[1]:
        raise ValueError("feature names and coefficients must have the same length")
    rows: list[Coefficient] = []
    for label, row in zip(classes, weights):
        rows.extend(_side(label, names, row, n, "positive"))
        rows.extend(_side(label, names, row, n, "negative"))
    return rows


def _side(label, names: list[str], row: np.ndarray, n: int, side: str) -> list[Coefficient]:
    order = np.argsort(-row if side == "positive" else row, kind="stable")
    kept: list[Coefficient] = []
    for index in order:
        value = float(row[index])
        if side == "positive" and value <= 0:
            break
        if side == "negative" and value >= 0:
            break
        kept.append(
            Coefficient(
                label=label.item() if hasattr(label, "item") else label,
                feature=names[int(index)],
                coefficient=value,
                rank=len(kept) + 1,
                side=side,
            )
        )
        if len(kept) == n:
            break
    return kept


@dataclass(frozen=True)
class Contribution:
    """One coef × feature-value term for a single sentence."""

    label: object
    feature: str
    coefficient: float
    value: float
    contribution: float
    rank: int
    side: str


def sentence_contributions(estimator, feature_names, row, n: int = 10) -> list[Contribution]:
    """Largest positive and negative coef × value terms for one sentence.

    A feature whose value is zero is omitted, even when its coefficient is large.
    Ties in the product keep the earlier feature name.
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    names = [str(name) for name in feature_names]
    classes, weights = class_coefficients(estimator)
    values = _one_row(row, weights.shape[1])
    if len(names) != len(values):
        raise ValueError("feature names and the sentence row must have the same length")
    rows: list[Contribution] = []
    for label, coef_row in zip(classes, weights):
        product = coef_row * values
        rows.extend(_contribution_side(label, names, coef_row, values, product, n, "positive"))
        rows.extend(_contribution_side(label, names, coef_row, values, product, n, "negative"))
    return rows


def _one_row(row, n_features: int) -> np.ndarray:
    if sparse.issparse(row):
        if row.shape[0] != 1:
            raise ValueError("pass one sentence")
        values = np.asarray(row.toarray(), dtype=float).ravel()
    else:
        values = np.asarray(row, dtype=float)
        if values.ndim == 2:
            if values.shape[0] != 1:
                raise ValueError("pass one sentence")
            values = values.ravel()
        elif values.ndim != 1:
            raise ValueError("pass one sentence")
    if values.shape != (n_features,):
        raise ValueError("feature names and the sentence row must have the same length")
    return values


def _contribution_side(label, names, coef_row, values, product, n: int, side: str) -> list[Contribution]:
    order = np.argsort(-product if side == "positive" else product, kind="stable")
    kept: list[Contribution] = []
    for index in order:
        amount = float(product[index])
        if side == "positive" and amount <= 0:
            break
        if side == "negative" and amount >= 0:
            break
        kept.append(
            Contribution(
                label=label.item() if hasattr(label, "item") else label,
                feature=names[int(index)],
                coefficient=float(coef_row[index]),
                value=float(values[index]),
                contribution=amount,
                rank=len(kept) + 1,
                side=side,
            )
        )
        if len(kept) == n:
            break
    return kept
