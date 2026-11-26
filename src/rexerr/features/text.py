"""Lowercase and Unicode NFKC. Negations, laterality, digits, and units stay."""

from __future__ import annotations

import math
import unicodedata

from sklearn.base import BaseEstimator, TransformerMixin


def normalize_text(text: object) -> str:
    """NFKC, then lowercase. The result still contains stop words."""
    if text is None:
        return ""
    if isinstance(text, float) and math.isnan(text):
        return ""
    return unicodedata.normalize("NFKC", str(text)).lower()


def raw_texts(documents: object) -> list[str]:
    """Copy a collection of documents into a list of strings."""
    if isinstance(documents, str):
        raise TypeError("Pass a collection of documents, not one string")
    values = documents.tolist() if hasattr(documents, "tolist") else list(documents)
    return ["" if value is None else str(value) for value in values]


class TextNormalizer(TransformerMixin, BaseEstimator):
    """Sklearn step for the same normalization the views apply internally."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return [normalize_text(text) for text in raw_texts(X)]
