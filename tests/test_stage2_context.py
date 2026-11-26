"""Step 5: report-context features."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from rexerr.config import load_rq1
from rexerr.stage2.baseline import ViewSet, collapse_rows, select_view
from rexerr.stage2.context import (
    CONTEXT_FEATURES,
    REPETITION_FEATURES,
    build_text_index,
    collapse_with_features,
    context_features,
    evaluate_feature_sets,
    parse_mentions,
    recall_change,
)
from rexerr.stage2.per_type import per_type_recall

STUDY = pd.DataFrame(
    {
        "study_id": ["s1"] * 5 + ["s2"] * 3,
        "subject_id": ["p1"] * 5 + ["p2"] * 3,
        "text": [
            "Small left pleural effusion.",
            "No pleural effusion.",
            "Heart size is normal.",
            "Heart size is normal.",
            "Large right pleural effusion.",
            "No pneumothorax.",
            "Lungs are clear.",
            "A right PICC line ends in the SVC.",
        ],
        "error_present": [0, 1, 0, 1, 1, 0, 0, 1],
        "error_type": [
            "Not applicable",
            "False negation",
            "Not applicable",
            "Add repetition",
            "Change location",
            "Not applicable",
            "Not applicable",
            "Add medical device",
        ],
    }
)


def test_negation_scope_stops_at_but():
    effusion, pneumothorax = parse_mentions("small left pleural effusion but no pneumothorax.")
    assert (effusion.finding, effusion.negated, effusion.severity) == ("effusion", False, 1)
    assert (pneumothorax.finding, pneumothorax.negated) == ("pneumothorax", True)
    (effusion,) = parse_mentions("no effusion, but mild edema is present.")[:1]
    assert effusion.negated


def test_repetition_and_conflicts():
    features = context_features(STUDY)
    assert features.loc[[2, 3], "dup_exact"].tolist() == [1.0, 1.0]
    assert features.loc[0, "dup_exact"] == 0.0
    assert features.loc[1, "neg_conflict"] == 1.0  # "No pleural effusion" vs affirmed effusions
    assert features.loc[4, "lat_conflict"] == 1.0  # right vs left effusion
    assert features.loc[4, "sev_conflict"] == 1.0  # large vs small
    assert features.loc[7, "has_finding"] == 1.0 and features.loc[7, "finding_elsewhere"] == 0.0
    assert features.loc[6, "has_finding"] == 0.0


def test_features_ignore_row_order_within_a_study():
    features = context_features(STUDY)
    shuffled = STUDY.sample(frac=1.0, random_state=3)
    reordered = context_features(shuffled).loc[STUDY.index]
    pd.testing.assert_frame_equal(features, reordered)


def test_features_do_not_read_labels():
    flipped = STUDY.assign(error_present=0, error_type="Not applicable")
    pd.testing.assert_frame_equal(context_features(STUDY), context_features(flipped))


def test_collapse_with_features_keeps_context_apart():
    ids = np.array([0, 0, 0])
    labels = np.array([0, 0, 0])
    features = pd.DataFrame({"dup_exact": [0.0, 1.0, 0.0]})
    rows, extra = collapse_with_features(ids, labels, features, ("dup_exact",))
    assert len(rows) == 2 and rows.weights.sum() == 3
    assert sorted(extra[:, 0].tolist()) == [0.0, 1.0]
    plain, none = collapse_with_features(ids, labels, features, ())
    assert len(plain) == 1 and none.shape == (1, 0)


def test_evaluate_feature_sets_end_to_end():
    rq1 = replace(load_rq1(), min_df=1)
    train = pd.concat([STUDY.assign(study_id=lambda f, i=i: f["study_id"] + f"-{i}",
                                    subject_id=lambda f, i=i: f["subject_id"] + f"-{i}")
                       for i in range(6)], ignore_index=True)
    views = ViewSet(rq1, views=("A",)).fit(collapse_rows(train).texts)
    index = build_text_index(views, "A", train["text"])
    assert index.matrix.shape[0] == train["text"].nunique()
    table, results = evaluate_feature_sets(
        index, train, context_features(train),
        select_view(views.transform(STUDY["text"].to_numpy()), "A"), context_features(STUDY),
        STUDY["error_present"].to_numpy(),
        feature_sets={"sentence only": (), "+ repetition": REPETITION_FEATURES, "+ all": CONTEXT_FEATURES},
        C=1.0, seed=0, log=lambda _: None,
    )
    assert list(table.index) == ["sentence only", "+ repetition", "+ all"]
    assert results["+ all"].coefficients.shape[0] == len(CONTEXT_FEATURES)
    before = per_type_recall(STUDY, results["sentence only"].predictions, n_resamples=5)
    after = per_type_recall(STUDY, results["+ all"].predictions, n_resamples=5)
    change = recall_change(before, after)
    assert set(change.columns) >= {"recall_before", "recall_after", "change"}
    assert change["change"].between(-1, 1).all()
