"""Masking a cue family removes that flag and can lower a cue-only model."""

from __future__ import annotations

import pytest

from rexerr.models.reference import SurfaceCueBaseline, cue_flags, mask_cues
from rexerr.eval.shortcuts import shortcut_drops


def test_masking_clears_only_the_requested_family() -> None:
    sentence = "No left effusion of 2 mm."
    assert cue_flags(sentence) == [1, 1, 1, 1]
    assert cue_flags(mask_cues(sentence, "negation")) == [0, 1, 1, 1]
    assert cue_flags(mask_cues(sentence, "laterality")) == [1, 0, 1, 1]
    assert cue_flags(mask_cues(sentence, "digit")) == [1, 1, 0, 1]
    assert cue_flags(mask_cues(sentence, "unit")) == [1, 1, 1, 0]
    assert cue_flags(mask_cues("Nodule 2mm.", "unit")) == [0, 0, 1, 0]
    assert cue_flags(mask_cues("Clinical note: another upright view.", "laterality")) == [0, 0, 0, 0]
    assert mask_cues(sentence, "negation") == mask_cues(mask_cues(sentence, "negation"), "negation")
    with pytest.raises(ValueError, match="Cue family"):
        mask_cues(sentence, "plural")


def test_negation_drop_and_an_unused_family() -> None:
    texts = ["no effusion"] * 6 + ["effusion"] * 6
    labels = [1] * 6 + [0] * 6
    model = SurfaceCueBaseline(max_depth=2).fit(texts, labels)
    drops = shortcut_drops(model, texts, labels, labels=(0, 1))
    negation = drops["negation"]
    assert negation.macro_f1 == pytest.approx(1.0)
    assert negation.masked_macro_f1 == pytest.approx(1 / 3)
    assert negation.drop == pytest.approx(2 / 3)
    assert negation.rows_with_cue == 6
    assert negation.rows_cleared == 6
    masked = [mask_cues(text, "negation") for text in texts]
    assert set(model.predict(masked)) == {0}
    assert drops["laterality"].drop == pytest.approx(0.0)
    assert drops["digit"].drop == pytest.approx(0.0)
    assert drops["unit"].drop == pytest.approx(0.0)
