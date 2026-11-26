"""Majority label and surface-cue flags."""

from __future__ import annotations

import numpy as np
from sklearn.base import clone

from rexerr.models.reference import (
    CUE_NAMES,
    MajorityBaseline,
    SurfaceCueBaseline,
    cue_flags,
)


def test_cue_flags_match_the_four_families() -> None:
    assert CUE_NAMES == ("negation", "laterality", "digit", "unit")
    assert cue_flags("No left effusion of 2 mm.") == [1, 1, 1, 1]
    assert cue_flags("Lungs are clear.") == [0, 0, 0, 0]
    assert cue_flags("Clinical note: another upright view.") == [0, 0, 0, 0]
    assert cue_flags("Nodule 2mm.") == [0, 0, 1, 1]
    assert cue_flags("Cannot exclude bilateral disease.") == [1, 1, 0, 0]


def test_majority_uses_the_training_label_only() -> None:
    model = MajorityBaseline().fit(["aa", "bb", "cc", "dd"], [0, 0, 0, 1])
    assert model.majority_ == 0
    assert model.predict(["zzxq new sentence"])[0] == 0
    proba = model.predict_proba(["one", "two"])
    assert proba.shape == (2, 2)
    assert np.allclose(proba.sum(axis=1), 1)
    tied = MajorityBaseline().fit(["a", "b"], [1, 0])
    assert tied.majority_ == 0


def test_surface_rules_separate_negation_and_ignore_new_wording() -> None:
    texts = ["no effusion"] * 6 + ["lungs clear"] * 6
    labels = [1] * 6 + [0] * 6
    model = SurfaceCueBaseline(max_depth=2).fit(texts, labels)
    nodes = model.tree_.tree_.node_count
    assert model.predict(["no pneumothorax"])[0] == 1
    assert model.predict(["heart size normal"])[0] == 0
    assert "negation" in model.rules()
    model.predict(["zzxq no residual finding"])
    assert model.tree_.tree_.node_count == nodes
    untouched = clone(model)
    assert not hasattr(untouched, "tree_")
