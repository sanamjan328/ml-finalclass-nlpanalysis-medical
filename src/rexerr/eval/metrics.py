"""Detection scores. Macro-F1 is the primary metric."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

DETECTION_LABELS = (0, 1, 2)


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, labels: tuple[int, ...] = DETECTION_LABELS) -> float:
    return float(
        f1_score(y_true, y_pred, average="macro", labels=list(labels), zero_division=0)
    )


def detection_scores(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: tuple[int, ...] = DETECTION_LABELS,
) -> dict[str, float | dict]:
    """Accuracy, weighted-F1, macro-F1, and per-class precision, recall, and F1."""
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(labels),
        zero_division=0,
    )
    per_class = {
        str(label): {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
        for index, label in enumerate(labels)
    }
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": macro_f1(y_true, y_pred, labels),
        "weighted_f1": float(
            f1_score(y_true, y_pred, average="weighted", labels=list(labels), zero_division=0)
        ),
        "erroneous_recall": per_class["1"]["recall"],
        "per_class": per_class,
    }


def positive_recall(y_true: np.ndarray, y_pred: np.ndarray, positive: int = 1) -> float | None:
    """Recall of ``positive`` on the rows whose true label is ``positive``."""
    mask = np.asarray(y_true) == positive
    if not mask.any():
        return None
    return float((np.asarray(y_pred)[mask] == positive).mean())
