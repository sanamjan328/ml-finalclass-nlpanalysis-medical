"""Group missed errors and false alarms by error type.

A missed error is a sentence labeled erroneous whose prediction is not
erroneous. A false alarm is a sentence predicted erroneous whose label is
unchanged or neutral. Groups keep the first few row numbers, and the sentence
text when it was provided.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ERRONEOUS_LABEL = 1


@dataclass(frozen=True)
class ErrorExample:
    """One sentence inside an error group."""

    row: int
    text: str | None
    true_label: int
    predicted_label: int


@dataclass(frozen=True)
class ErrorGroup:
    """Sentences that share a kind, an error type, and a true label."""

    kind: str
    error_type: str
    true_label: int
    count: int
    examples: tuple[ErrorExample, ...]


@dataclass(frozen=True)
class ErrorReview:
    """Missed-error groups first, then false-alarm groups."""

    rows: int
    true_errors: int
    missed: int
    false_alarms: int
    groups: tuple[ErrorGroup, ...]


def review_errors(y_true, y_pred, error_types, texts=None, example_limit: int = 3) -> ErrorReview:
    """Collect missed errors and false alarms. ``example_limit`` is at least 1."""
    truth = np.asarray(y_true)
    predicted = np.asarray(y_pred)
    types = [str(item) for item in error_types]
    if len(truth) == 0 or len(truth) != len(predicted) or len(truth) != len(types):
        raise ValueError("y_true, y_pred, and error_types must have the same length")
    if any(item.strip() == "" for item in types):
        raise ValueError("every row needs an error type")
    if example_limit < 1:
        raise ValueError("example_limit must be at least 1")
    sentences = _texts(texts, len(truth))
    missed_rows = [
        index
        for index in range(len(truth))
        if int(truth[index]) == ERRONEOUS_LABEL and int(predicted[index]) != ERRONEOUS_LABEL
    ]
    alarm_rows = [
        index
        for index in range(len(truth))
        if int(predicted[index]) == ERRONEOUS_LABEL and int(truth[index]) != ERRONEOUS_LABEL
    ]
    groups = _groups("missed", missed_rows, truth, predicted, types, sentences, example_limit)
    groups.extend(_groups("false_alarm", alarm_rows, truth, predicted, types, sentences, example_limit))
    return ErrorReview(
        rows=len(truth),
        true_errors=int(np.count_nonzero(truth == ERRONEOUS_LABEL)),
        missed=len(missed_rows),
        false_alarms=len(alarm_rows),
        groups=tuple(groups),
    )


def _texts(texts, n_rows: int) -> list[str] | None:
    if texts is None:
        return None
    sentences = [str(item) for item in texts]
    if len(sentences) != n_rows:
        raise ValueError("texts must have one sentence per row")
    return sentences


def _groups(kind, rows, truth, predicted, types, sentences, example_limit: int) -> list[ErrorGroup]:
    buckets: dict[tuple[str, int], list[int]] = {}
    for index in rows:
        key = (types[index], int(truth[index]))
        buckets.setdefault(key, []).append(index)
    ordered = sorted(buckets, key=lambda key: (-len(buckets[key]), key[0], key[1]))
    groups = []
    for error_type, true_label in ordered:
        indices = buckets[(error_type, true_label)]
        examples = tuple(
            ErrorExample(
                row=index,
                text=None if sentences is None else sentences[index],
                true_label=int(truth[index]),
                predicted_label=int(predicted[index]),
            )
            for index in indices[:example_limit]
        )
        groups.append(
            ErrorGroup(
                kind=kind,
                error_type=error_type,
                true_label=true_label,
                count=len(indices),
                examples=examples,
            )
        )
    return groups
