"""Step 6: lexicon features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from rexerr.stage2.lexicon import LEXICON_FEATURES, build_lexicon, lexicon_features, words
from rexerr.stage2.per_type import recall_by_set

# Counts are over distinct sentences, so every word to be "known" appears in two different ones.
ORIGINALS = pd.Series(
    ["The heart size is normal.", "The heart size is normal again.",
     "There is no right pleural effusion.", "There is no right pleural effusion now.",
     "The heart size is normal.", "Rare word once."]
)


def test_words_skip_digits_and_deid():
    assert words("___ 2 cm right effusion, a") == ["cm", "right", "effusion"]


def test_lexicon_keeps_words_seen_in_two_sentences():
    lexicon = build_lexicon(ORIGINALS, min_count=2)
    assert "heart" in lexicon.vocabulary and "rare" not in lexicon.vocabulary
    assert ("heart", "size") in lexicon.bigrams


def test_features_flag_typos_homophones_and_unseen_pairs():
    lexicon = build_lexicon(ORIGINALS, min_count=2)
    frame = pd.DataFrame({"text": ["The heart size is nromal.", "The heart sighs is normal.",
                                   "The heart size is normal.", "There is no right heart."]})
    features = lexicon_features(frame, lexicon)
    assert list(features.columns) == list(LEXICON_FEATURES)
    typo, homophone, clean, odd_pair = features.to_dict("records")
    assert typo["oov_any"] == 1.0 and typo["oov_near1"] == 1.0  # nromal -> normal (one transposition)
    assert homophone["oov_any"] == 1.0  # "sighs" never occurs in the originals
    assert clean == dict.fromkeys(LEXICON_FEATURES, 0.0)
    assert odd_pair["oov_any"] == 0.0 and odd_pair["unseen_bigram_any"] == 1.0  # "right heart"


def test_lexicon_never_sees_evaluation_text():
    lexicon = build_lexicon(ORIGINALS, min_count=2)
    before = set(lexicon.vocabulary)
    lexicon_features(pd.DataFrame({"text": ["Brand new words here."]}), lexicon)
    assert set(lexicon.vocabulary) == before


def test_recall_by_set_columns():
    frame = pd.DataFrame({"error_present": [1, 1, 0], "error_type": ["Add typo", "Add repetition", "Not applicable"]})
    table = recall_by_set(frame, {"a": np.array([1, 0, 0]), "b": np.array([1, 1, 1])})
    assert table.loc["Add typo", "a"] == 1.0 and table.loc["Add repetition", "b"] == 1.0
    assert list(table.columns) == ["group", "rows", "a", "b"]
