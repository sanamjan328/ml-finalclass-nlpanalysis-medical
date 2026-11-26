"""Build view A, view B, or view C = A concatenated with B."""

from __future__ import annotations

from sklearn.base import BaseEstimator
from sklearn.pipeline import FeatureUnion

from rexerr.config import RQ1Config, load_rq1
from rexerr.features.bpe_view import BpeNgramView
from rexerr.features.char_view import CharNgramView

VIEW_NAMES = ("A", "B", "C")


def build_char_view(config: RQ1Config) -> CharNgramView:
    view = config.views["A"]
    return CharNgramView(
        ngram_range=tuple(view["ngram_range"]),
        min_df=config.min_df,
        sublinear_tf=config.sublinear_tf,
    )


def build_bpe_view(config: RQ1Config) -> BpeNgramView:
    view = config.views["B"]
    return BpeNgramView(
        merges=int(view["merges"]),
        ngram_range=tuple(view["ngram_range"]),
        min_df=config.min_df,
        sublinear_tf=config.sublinear_tf,
    )


def build_combined_view(config: RQ1Config, *, n_jobs: int = 1) -> FeatureUnion:
    """View C. Each branch fits its own vocabulary on the rows it is given."""
    return FeatureUnion(
        [
            ("char", build_char_view(config)),
            ("bpe", build_bpe_view(config)),
        ],
        n_jobs=n_jobs,
    )


def build_view(name: str, config: RQ1Config | None = None, *, n_jobs: int = 1) -> BaseEstimator:
    """``A`` character, ``B`` BPE, or ``C`` both concatenated."""
    chosen = name.upper()
    if chosen not in VIEW_NAMES:
        raise ValueError(f"View must be one of {VIEW_NAMES}")
    config = config or load_rq1()
    if chosen == "A":
        return build_char_view(config)
    if chosen == "B":
        return build_bpe_view(config)
    return build_combined_view(config, n_jobs=n_jobs)
