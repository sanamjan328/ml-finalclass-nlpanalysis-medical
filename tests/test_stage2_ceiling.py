"""Step 3: cross-split ceiling, on a tiny hand-built example."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rexerr.eval.metrics import macro_f1

from rexerr.stage2.ceiling import (
    ambiguity_by_type,
    ambiguous_examples,
    attach_lookup,
    ceiling_summary,
    coverage_table,
    same_row_ceiling,
    sentence_key,
    train_label_counts,
)

TRAIN = pd.DataFrame(
    {
        "text": ["No pneumothorax."] * 3 + ["no  pneumothorax. "] + ["Heart is nromal."] * 2,
        "error_present": [0, 0, 0, 1, 1, 1],
    }
)
VALID = pd.DataFrame(
    {
        "text": ["No pneumothorax.", "No pneumothorax.", "Heart is nromal.", "A new sentence."],
        "error_present": [0, 1, 1, 0],
        "error_type": ["Not applicable", "Add repetition", "Add typo", "Not applicable"],
    }
)


def test_key_normalizes_case_and_spaces():
    assert sentence_key(pd.Series(["No  Pneumothorax. "])).iloc[0] == "no pneumothorax."


def test_counts_majority_and_purity():
    counts = train_label_counts(TRAIN)
    row = counts.loc["no pneumothorax."]
    assert (row["n_0"], row["n_1"], row["copies"], row["majority"]) == (3, 1, 4, 0)
    assert row["purity"] == pytest.approx(0.75)


def test_lookup_marks_seen_and_unseen():
    looked = attach_lookup(VALID, train_label_counts(TRAIN))
    assert looked["seen"].tolist() == [True, True, True, False]
    assert looked["train_majority"].tolist() == [0, 0, 1, -1]


def test_summary_and_type_table():
    looked = attach_lookup(VALID, train_label_counts(TRAIN))
    summary = ceiling_summary(looked, predictions=np.array([0, 0, 1, 0]))
    assert summary.loc["seen in train", "rows"] == 3
    assert summary.loc["seen in train", "lookup_accuracy"] == pytest.approx(2 / 3, abs=1e-4)
    assert summary.loc["seen in train", "bound_accuracy"] == pytest.approx((0.75 + 0.75 + 1.0) / 3, abs=1e-4)
    types = ambiguity_by_type(looked)
    # The repetition is "No pneumothorax.", which train mostly calls unchanged.
    assert types.loc["Add repetition", "seen_as_not_error_share"] == 1.0
    assert types.loc["Add typo", "seen_as_not_error_share"] == 0.0
    coverage = coverage_table(looked, min_copies=2)
    assert coverage["rows"].sum() == 4


def test_same_row_ceiling_is_optimistic():
    # Scored on its own rows, every single-label sentence is "predicted" perfectly,
    # including one the training split never contained.
    rows = VALID.iloc[[2, 3]]
    y = rows["error_present"].to_numpy()
    assert same_row_ceiling(rows) == macro_f1(y, y)


def test_examples_list_mixed_sentences():
    examples = ambiguous_examples(train_label_counts(TRAIN), n=5, min_copies=2)
    assert examples.iloc[0]["sentence"] == "no pneumothorax."
