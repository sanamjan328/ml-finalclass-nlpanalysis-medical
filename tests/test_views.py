"""Views keep stop words, and a held-out sentence cannot grow the vocabulary."""

from __future__ import annotations

from sklearn.base import clone
from sklearn.pipeline import FeatureUnion

from rexerr.features.bpe_view import BpeNgramView
from rexerr.features.char_view import CharNgramView
from rexerr.features.text import normalize_text
from rexerr.features.views import build_view

TRAIN = [
    "No pleural effusion.",
    "No pleural effusion.",
    "Left lung is clear.",
    "Left lung is clear.",
    "Nodule measures 2 mm.",
    "Nodule measures 2 mm.",
]
HELD_OUT = ["Zzxq appears only here."]


def _no_z(names) -> bool:
    return all("z" not in name for name in names)


def test_normalizer_keeps_negation_laterality_digits_and_units() -> None:
    assert normalize_text("ﬁndings ２ MM") == "findings 2 mm"
    text = normalize_text("No LEFT effusion, 2 mm.")
    assert text == "no left effusion, 2 mm."
    assert "no" in text and "left" in text and "2" in text and "mm" in text


def test_char_vocabulary_is_unchanged_by_held_out_text() -> None:
    view = CharNgramView(ngram_range=(2, 5), min_df=1).fit(TRAIN)
    before = dict(view.vectorizer_.vocabulary_)
    names = view.get_feature_names_out()
    assert any("no" in name for name in names)
    assert any("left" in name for name in names)
    assert any("mm" in name for name in names)
    assert _no_z(names)
    view.transform(HELD_OUT)
    assert view.vectorizer_.vocabulary_ == before
    assert _no_z(view.get_feature_names_out())


def test_bpe_merges_come_from_the_fit_corpus_only() -> None:
    view = BpeNgramView(merges=80, ngram_range=(1, 3), min_df=1, min_frequency=1).fit(TRAIN)
    before_bpe = dict(view.bpe_.get_vocab())
    before_tfidf = dict(view.vectorizer_.vocabulary_)
    names = view.get_feature_names_out()
    assert "no" in before_bpe
    assert "left" in before_bpe
    assert any(name == "pleural effusion" or name.startswith("pleural effusion") for name in names)
    assert _no_z(before_bpe)
    assert _no_z(names)
    view.transform(HELD_OUT)
    assert view.bpe_.get_vocab() == before_bpe
    assert view.vectorizer_.vocabulary_ == before_tfidf

    contaminated = TRAIN + ["zzxq zzxq"] * 8
    other = BpeNgramView(merges=80, ngram_range=(1, 3), min_df=1, min_frequency=1).fit(contaminated)
    assert any("z" in token for token in other.bpe_.get_vocab())


def test_combined_view_does_not_fit_held_out_text() -> None:
    union = FeatureUnion(
        [
            ("char", CharNgramView(ngram_range=(2, 5), min_df=1)),
            ("bpe", BpeNgramView(merges=80, ngram_range=(1, 3), min_df=1, min_frequency=1)),
        ]
    )
    union.fit(TRAIN)
    char = union.named_transformers["char"]
    bpe = union.named_transformers["bpe"]
    char_vocab = dict(char.vectorizer_.vocabulary_)
    bpe_vocab = dict(bpe.vectorizer_.vocabulary_)
    bpe_tokens = dict(bpe.bpe_.get_vocab())
    matrix = union.transform(HELD_OUT)
    assert matrix.shape[0] == 1
    assert matrix.shape[1] == len(char_vocab) + len(bpe_vocab)
    assert char.vectorizer_.vocabulary_ == char_vocab
    assert bpe.vectorizer_.vocabulary_ == bpe_vocab
    assert bpe.bpe_.get_vocab() == bpe_tokens
    assert _no_z(union.get_feature_names_out())


def test_views_are_clonable_and_config_freezes_the_ranges() -> None:
    original = CharNgramView(ngram_range=(2, 5), min_df=1)
    cloned = clone(original)
    cloned.fit(TRAIN)
    assert not hasattr(original, "vectorizer_")
    char = build_view("A")
    bpe = build_view("B")
    combined = build_view("C")
    assert char.ngram_range == (2, 5)
    assert char.min_df == 5
    assert bpe.merges == 8000
    assert bpe.ngram_range == (1, 3)
    assert isinstance(combined, FeatureUnion)
    assert [name for name, _ in combined.transformer_list] == ["char", "bpe"]
