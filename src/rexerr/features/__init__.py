"""Text views: character n-grams, BPE subwords, and their concatenation."""

from rexerr.features.text import TextNormalizer, normalize_text
from rexerr.features.views import build_view

__all__ = ["TextNormalizer", "build_view", "normalize_text"]
