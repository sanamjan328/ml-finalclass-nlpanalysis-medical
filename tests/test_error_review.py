"""Missed errors and false alarms are grouped by type on toy sentences."""

from __future__ import annotations

import pytest

from rexerr.interpret.errors import review_errors


def test_missed_types_and_false_alarms_are_counted_apart() -> None:
    truth = [1, 1, 1, 0, 2, 0, 1]
    predicted = [0, 1, 2, 1, 1, 0, 0]
    types = [
        "typo",
        "negation",
        "typo",
        "Not applicable",
        "Not applicable",
        "Not applicable",
        "negation",
    ]
    texts = [f"sentence {index}" for index in range(7)]
    review = review_errors(truth, predicted, types, texts, example_limit=2)
    assert (review.rows, review.true_errors, review.missed, review.false_alarms) == (7, 4, 3, 2)
    missed = [group for group in review.groups if group.kind == "missed"]
    alarms = [group for group in review.groups if group.kind == "false_alarm"]
    assert [(group.error_type, group.count) for group in missed] == [("typo", 2), ("negation", 1)]
    assert missed[0].examples[0].text == "sentence 0"
    assert missed[0].examples[0].predicted_label == 0
    assert len(missed[0].examples) == 2
    assert [(group.true_label, group.count) for group in alarms] == [(0, 1), (2, 1)]
    assert all(group.error_type == "Not applicable" for group in alarms)


def test_blank_types_and_unequal_lengths_are_rejected() -> None:
    with pytest.raises(ValueError, match="error type"):
        review_errors([1, 0], [0, 0], ["typo", "  "])
    with pytest.raises(ValueError, match="same length"):
        review_errors([1, 0], [0], ["typo", "Not applicable"])
    with pytest.raises(ValueError, match="at least 1"):
        review_errors([1], [0], ["typo"], example_limit=0)
