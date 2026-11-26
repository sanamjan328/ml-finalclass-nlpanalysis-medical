"""Step 4: per-type recall, group recall and binary scores."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rexerr.stage2.per_type import (
    ERROR_GROUPS,
    TYPE_TO_GROUP,
    binary_scores,
    group_recall,
    per_type_recall,
)

FRAME = pd.DataFrame(
    {
        "subject_id": ["p1", "p1", "p2", "p2", "p3", "p3", "p4", "p4"],
        "error_present": [1, 1, 1, 1, 0, 0, 2, 1],
        "error_type": [
            "Add typo",
            "Add typo",
            "Add repetition",
            "Add repetition",
            "Not applicable",
            "Not applicable",
            "Not applicable",
            "False negation",
        ],
    }
)
PRED = np.array([1, 0, 0, 2, 0, 1, 2, 1])


def test_groups_cover_eleven_types_once():
    assert len(TYPE_TO_GROUP) == 11
    assert sum(len(types) for types in ERROR_GROUPS.values()) == 11


def test_recall_and_misses_per_type():
    table = per_type_recall(FRAME, PRED, n_resamples=50, seed=0)
    assert table.loc["Add typo", "recall"] == 0.5
    assert table.loc["Add typo", "missed_as_unchanged"] == 0.5
    assert table.loc["Add repetition", "recall"] == 0.0
    assert table.loc["Add repetition", "missed_as_neutral"] == 0.5
    assert table.loc["False negation", "group"] == "plausible content"
    assert (table["ci_low"] <= table["recall"]).all() and (table["recall"] <= table["ci_high"]).all()


def test_unseen_recall_uses_only_unseen_rows():
    seen = np.array([True, False, False, False, False, False, False, True])
    table = per_type_recall(FRAME, PRED, seen=seen, n_resamples=10, seed=0)
    assert table.loc["Add typo", "unseen_rows"] == 1
    assert table.loc["Add typo", "recall_unseen"] == 0.0
    assert np.isnan(table.loc["False negation", "recall_unseen"])


def test_group_recall_pools_by_rows():
    table = per_type_recall(FRAME, PRED, n_resamples=10, seed=0)
    groups = group_recall(table)
    assert groups.loc["surface", "pooled_recall"] == 0.5
    assert groups.loc["report-level", "pooled_recall"] == 0.0


def test_binary_scores_merge_neutral_into_negative():
    scores = binary_scores(FRAME["error_present"], PRED)
    # Errors: rows 0,1,2,3,7 -> predicted error at rows 0 and 7. Row 5 is a false positive.
    assert scores["recall"] == pytest.approx(2 / 5)
    assert scores["precision"] == pytest.approx(2 / 3)
    assert scores["false_positive_rate"] == pytest.approx(1 / 3)
