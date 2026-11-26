"""View A: character n-grams inside word boundaries."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.utils.validation import check_is_fitted

from rexerr.features.text import normalize_text, raw_texts


class CharNgramView(TransformerMixin, BaseEstimator):
    """TF-IDF over ``char_wb`` n-grams. The vocabulary is fit in ``fit`` only.

    ``dtype=np.float32`` halves the matrix memory on the full training split.
    """

    def __init__(
        self,
        ngram_range: tuple[int, int] = (2, 5),
        min_df: int | float = 5,
        sublinear_tf: bool = True,
        dtype: type = np.float64,
    ):
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.sublinear_tf = sublinear_tf
        self.dtype = dtype

    def fit(self, X, y=None):
        self.vectorizer_ = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=tuple(self.ngram_range),
            min_df=self.min_df,
            sublinear_tf=self.sublinear_tf,
            lowercase=False,
            preprocessor=normalize_text,
            dtype=self.dtype,
        )
        self.vectorizer_.fit(raw_texts(X))
        return self

    def transform(self, X):
        check_is_fitted(self, "vectorizer_")
        return self.vectorizer_.transform(raw_texts(X))

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "vectorizer_")
        return self.vectorizer_.get_feature_names_out(input_features)
