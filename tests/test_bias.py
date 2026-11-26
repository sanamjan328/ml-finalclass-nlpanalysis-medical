"""A mask's macro-F1 change is measured against all-k and against the SVM."""

from __future__ import annotations

import numpy as np
import pytest

from rexerr.selection.bias import mask_gaps, score_classifier


def test_gaps_subtract_all_k_and_the_svm_change() -> None:
    scores = {
        "all_k": {"linear_svc": 0.50, "logistic_l2": 0.40},
        "bpso": {"linear_svc": 0.53, "logistic_l2": 0.41},
    }
    gaps = mask_gaps(scores)
    assert gaps["bpso"]["linear_svc"]["gap_vs_all_k"] == pytest.approx(0.03)
    assert gaps["bpso"]["logistic_l2"]["gap_vs_all_k"] == pytest.approx(0.01)
    assert gaps["bpso"]["logistic_l2"]["gap_vs_svm"] == pytest.approx(-0.02)
    assert gaps["all_k"]["linear_svc"]["gap_vs_all_k"] == pytest.approx(0.0)
    assert gaps["all_k"]["logistic_l2"]["gap_vs_svm"] == pytest.approx(0.0)


def test_linear_svc_scores_a_separable_holdout() -> None:
    eye = np.eye(3)
    train = np.vstack([eye, eye])
    holdout = eye
    labels = np.array([0, 1, 2, 0, 1, 2])
    scored = score_classifier(
        "linear_svc",
        train,
        labels,
        holdout,
        np.array([0, 1, 2]),
        np.array([1, 1, 1]),
        seed=0,
        n_jobs=1,
    )
    assert scored["macro_f1"] == pytest.approx(1.0)
    assert scored["converged"] is True
    with pytest.raises(ValueError, match="at least one"):
        score_classifier(
            "linear_svc",
            train,
            labels,
            holdout,
            np.array([0, 1, 2]),
            np.array([0, 0, 0]),
            seed=0,
            n_jobs=1,
        )
