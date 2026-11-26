"""Step 6: lexicon features for surface errors (typos, homophones).

A *lexicon* is the set of words, and of adjacent word pairs, that occur at
least ``min_count`` times in the **original sentences of the training split**.
It stands in for a corpus of clean reports. Validation and test text never
contribute to it, and a row's own ``original_sentence`` is never a feature:
the lexicon is built once from all training originals and then frozen.
``min_count = 2`` drops one-off words, so MIMIC's own natural typos do not
enter the vocabulary.

Features per sentence (all 0-1)
--------------------------------
``oov_any``             a word is not in the lexicon
``oov_count``           number of such words (capped at 3, scaled)
``oov_near1``           an unknown word is one edit (Damerau-Levenshtein) from a known word: the typical typo
``oov_near2``           the closest known word is two edits away
``unseen_bigram_any``   two adjacent known words never appear together in the lexicon
``unseen_bigram_share`` share of the sentence's known-word pairs that are unseen

Chest X-ray reports use a small, templated vocabulary (about 7,400 words
occur twice or more), so a homophone swap such as *pleural* -> *plural*
usually produces a word the lexicon has never seen.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from rexerr.stage2.ceiling import sentence_key

LEXICON_FEATURES = (
    "oov_any",
    "oov_count",
    "oov_near1",
    "oov_near2",
    "unseen_bigram_any",
    "unseen_bigram_share",
)
WORD = re.compile(r"[a-z]{2,}")


def words(key: str) -> list[str]:
    """Alphabetic tokens of two or more letters. Digits and ``___`` (de-identified spans) are skipped."""
    return WORD.findall(key)


@dataclass
class Lexicon:
    """Known words and word pairs, plus a cache of nearest-word distances."""

    vocabulary: frozenset[str]
    bigrams: frozenset[tuple[str, str]]
    min_count: int
    _by_length: dict[int, list[str]] = field(default_factory=dict, repr=False)
    _distance: dict[str, int | None] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        for word in self.vocabulary:
            self._by_length.setdefault(len(word), []).append(word)

    def nearest_distance(self, word: str, max_distance: int = 2) -> int | None:
        """Edit distance to the closest known word, or ``None`` beyond ``max_distance``."""
        if word in self._distance:
            return self._distance[word]
        from rapidfuzz import process
        from rapidfuzz.distance import DamerauLevenshtein

        best = None
        for length in range(len(word) - max_distance, len(word) + max_distance + 1):
            candidates = self._by_length.get(length)
            if not candidates:
                continue
            match = process.extractOne(
                word, candidates, scorer=DamerauLevenshtein.distance, score_cutoff=max_distance
            )
            if match is not None and (best is None or match[1] < best):
                best = int(match[1])
        self._distance[word] = best
        return best


def build_lexicon(originals: pd.Series, min_count: int = 2) -> Lexicon:
    """Count words and adjacent pairs over distinct training original sentences."""
    keys = sentence_key(pd.Series(originals.astype(str).unique()))
    keys = keys[keys.ne("")]
    word_counts: Counter[str] = Counter()
    pair_counts: Counter[tuple[str, str]] = Counter()
    for key in keys:
        tokens = words(key)
        word_counts.update(tokens)
        pair_counts.update(zip(tokens, tokens[1:]))
    return Lexicon(
        vocabulary=frozenset(w for w, n in word_counts.items() if n >= min_count),
        bigrams=frozenset(p for p, n in pair_counts.items() if n >= min_count),
        min_count=min_count,
    )


def _sentence_features(key: str, lexicon: Lexicon) -> tuple[float, ...]:
    tokens = words(key)
    unknown = [token for token in tokens if token not in lexicon.vocabulary]
    distances = [lexicon.nearest_distance(token) for token in set(unknown)]
    pairs = [
        (a, b)
        for a, b in zip(tokens, tokens[1:])
        if a in lexicon.vocabulary and b in lexicon.vocabulary
    ]
    unseen = sum(pair not in lexicon.bigrams for pair in pairs)
    return (
        float(bool(unknown)),
        min(len(unknown), 3) / 3.0,
        float(any(d == 1 for d in distances)),
        float(any(d == 2 for d in distances)),
        float(unseen > 0),
        round(unseen / len(pairs), 2) if pairs else 0.0,
    )


def lexicon_features(frame: pd.DataFrame, lexicon: Lexicon, text: str = "text") -> pd.DataFrame:
    """Lexicon features for each row, computed once per distinct sentence."""
    keys = sentence_key(frame[text])
    codes, uniques = pd.factorize(keys, sort=False)
    table = np.array([_sentence_features(key, lexicon) for key in uniques], dtype=np.float32)
    if len(table) == 0:
        table = np.zeros((0, len(LEXICON_FEATURES)), dtype=np.float32)
    return pd.DataFrame(table[codes], columns=list(LEXICON_FEATURES), index=frame.index)


def unknown_word_examples(frame: pd.DataFrame, lexicon: Lexicon, error_type: str, n: int = 8) -> pd.DataFrame:
    """A few sentences of one error type with their unknown words and nearest distances."""
    rows = frame.loc[frame["error_type"].eq(error_type)].head(200)
    records = []
    for sentence in rows["text"]:
        unknown = [w for w in words(sentence_key(pd.Series([sentence])).iloc[0]) if w not in lexicon.vocabulary]
        if unknown:
            records.append(
                {
                    "sentence": sentence,
                    "unknown_words": ", ".join(unknown),
                    "nearest_distance": ", ".join(str(lexicon.nearest_distance(w)) for w in unknown),
                }
            )
        if len(records) >= n:
            break
    return pd.DataFrame(records)
