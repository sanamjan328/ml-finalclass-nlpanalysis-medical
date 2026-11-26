"""Majority-class baseline and a surface-cue rule baseline.

The cue model sees four flags only: negation, laterality, a digit, and a unit.
A depth-limited tree turns those flags into rules, fit on the training labels.
"""

from __future__ import annotations

import re

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.utils.validation import check_is_fitted

from rexerr.features.text import normalize_text, raw_texts

CUE_NAMES = ("negation", "laterality", "digit", "unit")

_NEGATION = re.compile(
    r"\b(?:no|not|without|none|absent|negative|neither|nor|cannot|free of)\b|n['’]t\b"
)
_LATERALITY = re.compile(r"\b(?:left|right|bilateral|unilateral)\b")
_DIGIT = re.compile(r"\d")
_UNIT = re.compile(r"(?<![a-z])(?:mm|cm|ml|cc|mg|kg|mgy|%)(?![a-z])")
_PATTERNS = (_NEGATION, _LATERALITY, _DIGIT, _UNIT)


def cue_flags(text: object) -> list[int]:
    """Binary flags in the order ``CUE_NAMES``."""
    normalized = normalize_text(text)
    return [int(pattern.search(normalized) is not None) for pattern in _PATTERNS]


def mask_cues(text: object, families: str | tuple[str, ...]) -> str:
    """Replace one or more cue families with spaces. Other families stay."""
    chosen = (families,) if isinstance(families, str) else tuple(families)
    unknown = [name for name in chosen if name not in CUE_NAMES]
    if not chosen or unknown:
        known = ", ".join(CUE_NAMES)
        raise ValueError(f"Cue family must be one of: {known}")
    masked = normalize_text(text)
    for name in chosen:
        masked = _PATTERNS[CUE_NAMES.index(name)].sub(" ", masked)
    return masked


def cue_matrix(documents: object) -> np.ndarray:
    """One row of flags per document."""
    rows = [cue_flags(text) for text in raw_texts(documents)]
    if not rows:
        return np.empty((0, len(CUE_NAMES)), dtype=np.int8)
    return np.asarray(rows, dtype=np.int8)


def _aligned(documents: object, y: np.ndarray) -> list[str]:
    texts = raw_texts(documents)
    if len(texts) != len(y):
        raise ValueError("X and y must have the same length")
    if len(y) == 0:
        raise ValueError("y is empty")
    return texts


class MajorityBaseline(ClassifierMixin, BaseEstimator):
    """Predict the most common training label. Ties go to the smaller label."""

    def fit(self, X, y):
        labels = np.asarray(y)
        _aligned(X, labels)
        classes, counts = np.unique(labels, return_counts=True)
        self.classes_ = classes
        self.class_count_ = counts
        self.majority_ = classes[int(np.argmax(counts))]
        return self

    def predict(self, X):
        check_is_fitted(self, "majority_")
        texts = raw_texts(X)
        return np.full(len(texts), self.majority_)

    def predict_proba(self, X):
        check_is_fitted(self, "class_count_")
        texts = raw_texts(X)
        prior = self.class_count_ / self.class_count_.sum()
        return np.tile(prior, (len(texts), 1))


class SurfaceCueBaseline(ClassifierMixin, BaseEstimator):
    """Decision rules over negation, laterality, digit, and unit flags."""

    def __init__(self, max_depth: int = 4, min_samples_leaf: int = 1, random_state: int = 0):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state

    def fit(self, X, y):
        labels = np.asarray(y)
        _aligned(X, labels)
        self.tree_ = DecisionTreeClassifier(
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            class_weight="balanced",
            random_state=self.random_state,
        )
        self.tree_.fit(cue_matrix(X), labels)
        self.classes_ = self.tree_.classes_
        return self

    def predict(self, X):
        check_is_fitted(self, "tree_")
        return self.tree_.predict(cue_matrix(X))

    def predict_proba(self, X):
        check_is_fitted(self, "tree_")
        return self.tree_.predict_proba(cue_matrix(X))

    def rules(self) -> str:
        """Plain-text copy of the fitted tree."""
        check_is_fitted(self, "tree_")
        return export_text(self.tree_, feature_names=list(CUE_NAMES))
