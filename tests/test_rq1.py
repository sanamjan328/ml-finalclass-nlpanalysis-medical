"""Macro-F1, patient bootstrap, and a tiny view comparison."""

from __future__ import annotations

import numpy as np
import pandas as pd

from rexerr.eval.bootstrap import paired_patient_bootstrap, patient_row_lists
from rexerr.eval.metrics import macro_f1
from rexerr.eval.rq1 import run_rq1


def test_macro_f1_is_one_when_every_label_is_recovered() -> None:
    labels = np.array([0, 1, 2, 0, 1, 2])
    assert macro_f1(labels, labels) == 1.0


def test_bootstrap_draws_whole_patients_and_is_zero_for_identical_predictions() -> None:
    groups = np.array(["p1", "p1", "p2", "p3"])
    rows = patient_row_lists(groups)
    assert [list(block) for block in rows] == [[0, 1], [2], [3]]
    y = np.array([0, 0, 1, 2])
    pred = y.copy()

    def difference(index: np.ndarray) -> float:
        return macro_f1(y[index], pred[index]) - macro_f1(y[index], pred[index])

    interval = paired_patient_bootstrap(groups, difference, n_resamples=25, seed=0)
    assert interval["point"] == 0.0
    assert interval["ci_low"] == 0.0
    assert interval["ci_high"] == 0.0
    assert interval["method"] == "percentile"


def test_view_comparison_on_a_toy_cohort() -> None:
    rows = []
    for patient in range(12):
        rows.append(
            {
                "subject_id": f"p{patient}",
                "text": "No pleural effusion.",
                "error_present": 0,
                "error_type": "Not applicable",
            }
        )
        rows.append(
            {
                "subject_id": f"p{patient}",
                "text": "There is a new right effusion.",
                "error_present": 1,
                "error_type": "Add typo",
            }
        )
        rows.append(
            {
                "subject_id": f"p{patient}",
                "text": "Comparison with the prior study.",
                "error_present": 2,
                "error_type": "Not applicable",
            }
        )
    result = run_rq1(
        pd.DataFrame(rows),
        classifiers=("linear_svc",),
        n_splits=3,
        seed=0,
        n_resamples=20,
        min_df=1,
        merges=40,
        min_frequency=1,
        gain_pp=1.0,
    )
    assert set(result["scores"]["linear_svc"]) == {"A", "B", "C"}
    assert 0.0 <= result["scores"]["linear_svc"]["A"]["macro_f1"] <= 1.0
    assert result["h1a"]["linear_svc"]["best_single"] in {"A", "B"}
    assert result["h1b"]["linear_svc"]["pooled"]["rows"] == 12
    assert result["sample"]["patients"] == 12
