"""How much a fitted model relies on one surface-cue family.

Each probe scores the model on the original sentences and again after that
family has been blanked. The drop is the original macro-F1 minus the masked
macro-F1. A drop of zero means blanking that family left the predictions
unchanged in score.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rexerr.eval.metrics import macro_f1
from rexerr.features.text import raw_texts
from rexerr.models.reference import CUE_NAMES, cue_flags, mask_cues

DEFAULT_FAMILIES = CUE_NAMES


@dataclass(frozen=True)
class ShortcutDrop:
    """Score change after one cue family is removed from the text."""

    family: str
    macro_f1: float
    masked_macro_f1: float
    drop: float
    rows: int
    rows_with_cue: int
    rows_cleared: int


def shortcut_drops(
    model,
    documents,
    y,
    families: tuple[str, ...] = DEFAULT_FAMILIES,
    labels: tuple = (0, 1, 2),
) -> dict[str, ShortcutDrop]:
    """Macro-F1 drop for each cue family. ``model`` must already be fit."""
    texts = raw_texts(documents)
    labels_true = np.asarray(y)
    if len(texts) != len(labels_true):
        raise ValueError("documents and y must have the same length")
    if len(texts) == 0:
        raise ValueError("shortcut probes need at least one sentence")
    original_pred = model.predict(texts)
    original_score = macro_f1(labels_true, original_pred, labels)
    drops = {}
    for family in families:
        masked = [mask_cues(text, family) for text in texts]
        masked_score = macro_f1(labels_true, model.predict(masked), labels)
        had_cue = 0
        cleared = 0
        index = CUE_NAMES.index(family)
        for original, edited in zip(texts, masked):
            before = cue_flags(original)[index]
            after = cue_flags(edited)[index]
            had_cue += int(before == 1)
            cleared += int(before == 1 and after == 0)
        drops[family] = ShortcutDrop(
            family=family,
            macro_f1=original_score,
            masked_macro_f1=masked_score,
            drop=original_score - masked_score,
            rows=len(texts),
            rows_with_cue=had_cue,
            rows_cleared=cleared,
        )
    return drops
