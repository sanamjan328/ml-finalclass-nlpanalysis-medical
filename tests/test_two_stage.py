"""The type classifier sees erroneous rows, and flagged errors are scored apart."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.svm import LinearSVC

from rexerr.eval.metrics import macro_f1
from rexerr.models.two_stage import TwoStageModel, score_two_stage


def _separable():
    detection = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2])
    types = np.array(
        ["Not applicable"] * 4
        + ["typo"] * 3
        + ["negation"] * 3
        + ["Not applicable"] * 4
    )
    features = np.zeros((14, 4))
    for label in (0, 1, 2):
        features[detection == label, label] = 1
    features[:, 3] = types == "negation"
    return features, detection, types


def test_detector_and_type_model_separate_on_toy_rows() -> None:
    features, detection, types = _separable()
    model = TwoStageModel(
        LinearSVC(dual="auto", class_weight="balanced", random_state=0),
        LinearSVC(dual="auto", class_weight="balanced", random_state=0),
    )
    model.fit(features, detection, types)
    scores = model.evaluate(features, detection, types)
    assert set(model.typer.classes_) == {"typo", "negation"}
    assert scores.detection_macro_f1 == pytest.approx(1.0)
    assert scores.erroneous_recall == pytest.approx(1.0)
    assert scores.type_on_true_errors == pytest.approx(1.0)
    assert scores.type_on_flagged_errors == pytest.approx(1.0)
    assert scores.false_positive_flags == 0
    assert scores.missed_errors == 0


def test_flagged_score_uses_only_the_errors_the_detector_caught() -> None:
    detection = np.array([1, 1, 1, 0])
    detection_pred = np.array([1, 1, 0, 1])
    types = np.array(["typo", "negation", "typo", "Not applicable"])
    type_pred = np.array(["typo", "typo", "negation", "typo"])
    scores = score_two_stage(
        detection,
        detection_pred,
        types,
        type_pred,
        type_labels=("negation", "typo"),
    )
    assert scores.true_errors == 3
    assert scores.flagged == 3
    assert scores.flagged_true_errors == 2
    assert scores.false_positive_flags == 1
    assert scores.missed_errors == 1
    assert scores.erroneous_recall == pytest.approx(2 / 3)
    assert scores.type_on_true_errors == pytest.approx(0.25)
    assert scores.type_on_flagged_errors == pytest.approx(1 / 3)
    assert scores.detection_macro_f1 == pytest.approx(macro_f1(detection, detection_pred))


def test_one_error_type_is_rejected() -> None:
    features = np.array([[1.0], [1.0], [0.0]])
    detection = np.array([1, 1, 0])
    types = np.array(["typo", "typo", "Not applicable"])
    model = TwoStageModel(
        LinearSVC(dual="auto"),
        LinearSVC(dual="auto"),
    )
    with pytest.raises(ValueError, match="two error types"):
        model.fit(features, detection, types)
