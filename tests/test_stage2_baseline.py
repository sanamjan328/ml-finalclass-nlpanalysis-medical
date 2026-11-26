"""Step 2 helpers: duplicate collapsing, class weights, views and the SVM."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from sklearn.svm import LinearSVC

from rexerr.config import load_rq1
from rexerr.stage2.baseline import (
    ViewSet,
    balanced_class_weight,
    bootstrap_macro_f1,
    collapse_rows,
    fit_linear_svc,
    learning_curve,
    prediction_frame,
    select_view,
    tune_views_and_c,
)

SENTENCES = [
    ("No pneumothorax.", 0),
    ("No pneumothorax.", 0),
    ("No pneumothorax.", 1),
    ("Heart size is nromal.", 1),
    ("Heart size is normal.", 0),
    ("Prior study reviewed.", 2),
]


def _rq1():
    """Project view settings with ``min_df=1`` so tiny corpora keep a vocabulary."""
    return replace(load_rq1(), min_df=1)


def _frame(repeat: int = 1) -> pd.DataFrame:
    rows = []
    for copy in range(repeat):
        for index, (text, label) in enumerate(SENTENCES):
            rows.append({"text": text, "error_present": label, "subject_id": f"p{copy}-{index % 2}"})
    return pd.DataFrame(rows)


def test_collapse_keeps_each_text_label_pair_once():
    rows = collapse_rows(_frame())
    assert len(rows) == 5
    assert rows.n_original == 6
    assert rows.weights.sum() == 6
    pair = {(t, l): w for t, l, w in zip(rows.texts, rows.labels, rows.weights)}
    assert pair[("No pneumothorax.", 0)] == 2
    assert pair[("No pneumothorax.", 1)] == 1


def test_balanced_weight_uses_original_counts():
    rows = collapse_rows(_frame())
    weights = balanced_class_weight(rows.labels, rows.weights)
    # Original counts: label 0 -> 3, label 1 -> 2, label 2 -> 1, n = 6.
    assert weights == pytest.approx({0: 6 / 9, 1: 6 / 6, 2: 6 / 3})


def test_weighted_fit_matches_fit_on_repeated_rows():
    frame = _frame(repeat=8)
    rows = collapse_rows(frame)
    rq1 = _rq1()
    views = ViewSet(rq1, views=("A",)).fit(rows.texts)
    weighted, _ = fit_linear_svc(views.transform(rows.texts)["A"], rows, C=1.0, seed=0)

    full = views.transform(frame["text"].to_numpy())["A"]
    plain = LinearSVC(
        C=1.0,
        class_weight=balanced_class_weight(rows.labels, rows.weights),
        dual=False,
        max_iter=3000,
        random_state=0,
    ).fit(full, frame["error_present"].to_numpy())
    assert np.allclose(weighted.coef_, plain.coef_, atol=1e-3)


def test_view_c_is_the_stack_of_a_and_b():
    rq1 = _rq1()
    texts = collapse_rows(_frame(repeat=3)).texts
    views = ViewSet(rq1).fit(texts)
    base = views.transform(texts)
    assert set(base) == {"A", "B"}
    stacked = select_view(base, "C")
    assert stacked.shape[1] == base["A"].shape[1] + base["B"].shape[1]
    assert stacked.dtype == np.float32
    assert views.n_features()["C"] == stacked.shape[1]


def test_only_needed_base_views_are_fit():
    views = ViewSet(_rq1(), views=("B",)).fit(collapse_rows(_frame(repeat=3)).texts)
    assert set(views.fitted_) == {"B"}


def test_tuning_and_learning_curve_run_end_to_end():
    rq1 = _rq1()
    train = _frame(repeat=6)
    validation = _frame(repeat=1)
    rows = collapse_rows(train)
    views = ViewSet(rq1, views=("A", "B")).fit(rows.texts)
    result = tune_views_and_c(
        views.transform(rows.texts),
        rows,
        views.transform(validation["text"].to_numpy()),
        validation["error_present"].to_numpy(),
        views=("A", "B", "C"),
        c_grid=(0.1, 1.0),
        seed=0,
        log=lambda _: None,
    )
    assert len(result.table) == 6
    assert result.best_view in {"A", "B", "C"}
    assert len(result.best_predictions) == len(validation)

    full = {"patients": 12, "rows": len(train), "unique_rows": len(rows), "features": 1,
            "macro_f1": 0.5, "seconds": 0.0}
    curve = learning_curve(
        train, validation, rq1, view="A", C=1.0, patient_sizes=(4,), seed=0,
        full_point=full, log=lambda _: None,
    )
    assert curve["rows"].tolist()[-1] == len(train)
    assert curve["rows"].is_monotonic_increasing

    interval = bootstrap_macro_f1(
        validation["error_present"], result.best_predictions, validation["subject_id"],
        n_resamples=20, seed=0,
    )
    assert interval["ci_low"] <= interval["point"] <= interval["ci_high"]


def test_prediction_frame_aligns_rows():
    frame = _frame().assign(study_id="s", error_type="x")
    out = prediction_frame(frame, np.zeros(len(frame)))
    assert list(out.columns) == ["study_id", "subject_id", "error_present", "error_type", "prediction"]
    with pytest.raises(ValueError):
        prediction_frame(frame, np.zeros(2))
