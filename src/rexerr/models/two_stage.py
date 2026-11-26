"""Detector, then an error-type classifier on erroneous sentences.

The type classifier is fit only on rows whose detection label is erroneous.
Two scores are reported. One is macro-F1 on the ground-truth erroneous
sentences. The other is macro-F1 on the erroneous sentences the detector
flags. False alarms and missed errors are counted beside that second score.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from rexerr.eval.metrics import macro_f1, positive_recall

ERRONEOUS_LABEL = 1
DETECTION_LABELS = (0, 1, 2)


@dataclass(frozen=True)
class TwoStageScores:
    """Detection quality and the two type-classification settings."""

    detection_macro_f1: float
    erroneous_recall: float | None
    type_on_true_errors: float | None
    type_on_flagged_errors: float | None
    true_errors: int
    flagged: int
    flagged_true_errors: int
    false_positive_flags: int
    missed_errors: int


class TwoStageModel:
    """A 3-class detector followed by a type classifier."""

    def __init__(self, detector, typer, erroneous_label: int = ERRONEOUS_LABEL):
        self.detector = detector
        self.typer = typer
        self.erroneous_label = erroneous_label

    def fit(self, X, y_detect, y_type):
        """Fit the detector on every row and the type model on erroneous rows."""
        detection = _labels(y_detect, _n_rows(X), "y_detect")
        types = _labels(y_type, _n_rows(X), "y_type")
        erroneous = detection == self.erroneous_label
        error_types = np.unique(types[erroneous])
        if error_types.size < 2:
            raise ValueError("The type classifier needs at least two error types")
        self.detector.fit(X, detection)
        self.typer.fit(_rows(X, erroneous), types[erroneous])
        self.type_labels_ = tuple(sorted(error_types.tolist(), key=str))
        return self

    def predict(self, X):
        """Detection labels for every row, and a type prediction for every row."""
        return self.detector.predict(X), self.typer.predict(X)

    def evaluate(self, X, y_detect, y_type) -> TwoStageScores:
        """Score detection, ground-truth error types, and detector-flagged errors."""
        detection_pred, type_pred = self.predict(X)
        return score_two_stage(
            y_detect,
            detection_pred,
            y_type,
            type_pred,
            erroneous_label=self.erroneous_label,
            type_labels=self.type_labels_,
        )


def score_two_stage(
    y_detect,
    detection_pred,
    y_type,
    type_pred,
    *,
    erroneous_label: int = ERRONEOUS_LABEL,
    detection_labels: tuple = DETECTION_LABELS,
    type_labels: tuple | None = None,
) -> TwoStageScores:
    """Score aligned detection and type predictions."""
    detection = _labels(y_detect, None, "y_detect")
    predicted = _labels(detection_pred, len(detection), "detection_pred")
    types = _labels(y_type, len(detection), "y_type")
    predicted_types = _labels(type_pred, len(detection), "type_pred")
    true_error = detection == erroneous_label
    flagged = predicted == erroneous_label
    hit = true_error & flagged
    labels = type_labels
    if labels is None and true_error.any():
        labels = tuple(sorted(np.unique(types[true_error]).tolist(), key=str))
    return TwoStageScores(
        detection_macro_f1=macro_f1(detection, predicted, detection_labels),
        erroneous_recall=positive_recall(detection, predicted, erroneous_label),
        type_on_true_errors=_type_score(types, predicted_types, true_error, labels),
        type_on_flagged_errors=_type_score(types, predicted_types, hit, labels),
        true_errors=int(true_error.sum()),
        flagged=int(flagged.sum()),
        flagged_true_errors=int(hit.sum()),
        false_positive_flags=int((flagged & ~true_error).sum()),
        missed_errors=int((true_error & ~flagged).sum()),
    )


def _type_score(types, predicted, mask, labels) -> float | None:
    if not mask.any():
        return None
    return macro_f1(types[mask], predicted[mask], labels)


def _n_rows(X) -> int:
    if sparse.issparse(X):
        return int(X.shape[0])
    array = np.asarray(X)
    if array.ndim != 2 or array.shape[0] < 1:
        raise ValueError("X must be a non-empty 2-dimensional matrix")
    return int(array.shape[0])


def _rows(X, mask):
    if sparse.issparse(X):
        return X[mask]
    return np.asarray(X)[mask]


def _labels(values, n_rows: int | None, name: str) -> np.ndarray:
    if values is None:
        raise ValueError(f"{name} is required")
    labels = np.asarray(values)
    if labels.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if n_rows is not None and len(labels) != n_rows:
        raise ValueError(f"{name} must have one entry per row")
    return labels
