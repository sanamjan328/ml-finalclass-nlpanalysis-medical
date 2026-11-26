"""View B: BPE subword n-grams. Merges are learned in ``fit`` only."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.utils.validation import check_is_fitted
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import BpeTrainer

from rexerr.features.text import normalize_text, raw_texts

UNK_TOKEN = "[UNK]"


class BpeTokenizer:
    """Callable tokenizer. sklearn stores this object inside the vectorizer."""

    def __init__(self, model: Tokenizer):
        self.model = model

    def __call__(self, text: str) -> list[str]:
        return self.model.encode(text).tokens


def train_bpe(texts: list[str], *, vocab_size: int, min_frequency: int) -> Tokenizer:
    """Train whitespace-pretokenized BPE. ``vocab_size`` includes the alphabet."""
    model = Tokenizer(BPE(unk_token=UNK_TOKEN))
    model.pre_tokenizer = Whitespace()
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=[UNK_TOKEN],
        show_progress=False,
    )
    model.train_from_iterator(texts, trainer=trainer)
    return model


def merge_count(model: Tokenizer) -> int:
    """Multi-character tokens, which are the merge results, excluding ``[UNK]``."""
    vocab = model.get_vocab()
    return sum(1 for token in vocab if len(token) > 1 and token != UNK_TOKEN)


class BpeNgramView(TransformerMixin, BaseEstimator):
    """TF-IDF over BPE tokens and their 1–3 grams.

    ``merges`` is the trainer vocabulary budget. The character alphabet and
    ``[UNK]`` use part of that budget, so ``n_merges_`` is the number of
    multi-character tokens actually learned.
    """

    def __init__(
        self,
        merges: int = 8000,
        ngram_range: tuple[int, int] = (1, 3),
        min_df: int | float = 5,
        sublinear_tf: bool = True,
        min_frequency: int = 2,
        dtype: type = np.float64,
    ):
        self.merges = merges
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.sublinear_tf = sublinear_tf
        self.min_frequency = min_frequency
        self.dtype = dtype

    def fit(self, X, y=None):
        normalized = [normalize_text(text) for text in raw_texts(X)]
        self.bpe_ = train_bpe(
            normalized,
            vocab_size=int(self.merges),
            min_frequency=int(self.min_frequency),
        )
        self.n_merges_ = merge_count(self.bpe_)
        self.vectorizer_ = TfidfVectorizer(
            analyzer="word",
            tokenizer=BpeTokenizer(self.bpe_),
            token_pattern=None,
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
