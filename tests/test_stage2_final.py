"""Steps 8 and 9: minimal RQ2 helpers and the test-evaluation helpers."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import scipy.sparse as sp

from rexerr.config import load_rq1, load_rq2
from rexerr.stage2.baseline import ViewSet, collapse_rows, select_view
from rexerr.stage2.context import (
    CONTEXT_FEATURES,
    build_text_index,
    collapse_with_features,
    context_features,
    evaluate_feature_sets,
)
from rexerr.stage2.final import (
    build_features,
    choose_final,
    majority_predictions,
    predict,
    previous_test_runs,
    stage1_reference,
)
from rexerr.stage2.lexicon import LEXICON_FEATURES, build_lexicon, lexicon_features
from rexerr.stage2.rq2_minimal import SearchRun, method_summary, refit_masks, run_searches

SENTENCES = [
    ("No pneumothorax.", 0, "Not applicable"),
    ("Heart size is normal.", 0, "Not applicable"),
    ("Heart size is nromal.", 1, "Add typo"),
    ("No pneumothorax.", 1, "Add repetition"),
    ("Small left effusion.", 0, "Not applicable"),
    ("Comparison with prior.", 2, "Not applicable"),
]


def _frame(n_studies: int, prefix: str) -> pd.DataFrame:
    rows = []
    for study in range(n_studies):
        for text, label, kind in SENTENCES:
            rows.append({"study_id": f"{prefix}{study}", "subject_id": f"{prefix}p{study}", "text": text,
                         "original_sentence": text.replace("nromal", "normal"),
                         "error_present": label, "error_type": kind, "exact_duplicate": False})
    return pd.DataFrame(rows)


def test_choose_final_uses_validation_table():
    table = pd.DataFrame({"macro_f1": [0.58, 0.61, 0.60]}, index=["sentence only", "+ a", "+ b"])
    assert choose_final(table) == "+ a"


def test_majority_and_stage1_reference(tmp_path):
    assert majority_predictions(np.array([0, 0, 1]), 3).tolist() == [0, 0, 0]
    assert stage1_reference(tmp_path, "test") is None
    (tmp_path / "results").mkdir()
    pd.DataFrame({"Classifier": ["LinearSVC", "LinearSVC"], "Split": ["val", "test"],
                  "Macro-F1": [0.55, 0.53]}).to_csv(tmp_path / "results" / "medium_run_summary.csv", index=False)
    assert stage1_reference(tmp_path, "test") == 0.53
    assert previous_test_runs(tmp_path) == []


def test_final_model_predicts_test_rows_with_training_objects():
    rq1 = replace(load_rq1(), min_df=1)
    train, test = _frame(8, "tr"), _frame(2, "te")
    views = ViewSet(rq1, views=("A",)).fit(collapse_rows(train).texts)
    lexicon = build_lexicon(train["original_sentence"], min_count=1)
    extra = pd.concat([context_features(train), lexicon_features(train, lexicon)], axis=1)
    index = build_text_index(views, "A", train["text"])
    val_text = select_view(views.transform(test["text"].to_numpy()), "A")
    val_extra = pd.concat([context_features(test), lexicon_features(test, lexicon)], axis=1)
    _, results = evaluate_feature_sets(
        index, train, extra, val_text, val_extra, test["error_present"].to_numpy(),
        feature_sets={"sentence only": (), "+ all": CONTEXT_FEATURES + LEXICON_FEATURES},
        C=1.0, seed=0, log=lambda _: None,
    )
    text, test_extra = build_features(test, views, "A", lexicon)
    predicted = predict(results["+ all"], text, test_extra)
    assert len(predicted) == len(test)
    assert np.array_equal(predicted, results["+ all"].predictions)  # same rows as the "validation" frame


def test_rq2_search_refit_and_summary():
    rng = np.random.default_rng(0)
    n, k = 400, 60
    y = rng.integers(0, 3, size=n)
    X = sp.csr_matrix(np.abs(rng.normal(size=(n, k))) + np.eye(3)[y] @ np.ones((3, k)) * 0.0)
    X[:, :3] = sp.csr_matrix(np.eye(3)[y] * 2.0)
    groups = np.repeat(np.arange(40), 10)
    rq2 = load_rq2()
    runs = run_searches(X.tocsr(), y, groups, rq2, seeds=(1,), n_iterations=2, log=lambda _: None)
    assert [r.method for r in runs] == ["bpso", "gwo", "random_search"]
    assert all(r.selected <= 0.10 * k or not r.feasible for r in runs)

    ids = np.arange(n)
    rows, _ = collapse_with_features(ids, y, pd.DataFrame(index=range(n)), ())
    table = refit_masks(X.tocsr()[rows.texts], rows, X.tocsr(), y, runs, C=1.0, seed=0)
    assert table.iloc[0]["method"] == "all k" and table.iloc[0]["vs_all_k_pp"] == 0.0
    summary = method_summary(table, tolerance_pp=1.0)
    assert set(summary.index) == {"BPSO", "Binary GWO", "Random search"}
    assert "h2b_within_tolerance" in summary.columns


def test_search_run_is_a_plain_record():
    run = SearchRun("bpso", 1, np.ones(3, bool), 3, 1.0, 0.5, 0.5, True, (1.0, 0.5), 0.1)
    assert run.selected == 3
