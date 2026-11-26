"""Audit counts on a hand-built study, plus the splice labels."""

from __future__ import annotations

import pandas as pd

from rexerr.data.audit import (
    audit_split,
    classify_splice,
    render_audit,
    text_ceiling,
)


def _sentences() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "split": ["train"] * 5,
            "dicom_id": ["d"] * 5,
            "study_id": ["s1"] * 5,
            "subject_id": ["p1"] * 5,
            "original_sentence": ["Alpha.", "Alpha.", "Beta.", "Gamma.", "Delta."],
            "error_sentence": ["Alpha.", "Alpha.", "", "Gamma ray.", "Delta."],
            "text": ["Alpha.", "Alpha.", "", "Gamma ray.", "Delta."],
            "error_present": [0, 0, 1, 0, 2],
            "error_type": [
                "Not applicable",
                "Not applicable",
                "False negation",
                "Not applicable",
                "Add typo",
            ],
        }
    )


def _reports() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "split": ["train"],
            "dicom_id": ["d"],
            "study_id": ["s1"],
            "subject_id": ["p1"],
            "original_report": ["Alpha. Alpha. Beta. Gamma. Delta."],
            "error_report": ["Alpha. Alpha. Gamma ray. Delta."],
            "errors_sampled": ["['False negation', 'Add typo']"],
        }
    )


def test_splice_labels() -> None:
    assert classify_splice(["Hello.", "World."], "Hello.  World.") == "match"
    assert classify_splice(["World.", "Hello."], "Hello. World.") == "out_of_order"
    assert classify_splice(["Missing."], "Hello.") == "sentence_absent"
    assert classify_splice(["Hello."], "Hello. Extra text.") == "report_text_uncovered"
    assert classify_splice(["Hello.", "World."], "Hello.World.") == "boundary_gap"


def test_audit_split_counts_conflicts_and_omissions() -> None:
    summary = audit_split(
        _sentences(),
        _reports(),
        label_names={0: "Unchanged", 1: "Erroneous", 2: "Neutral"},
        omission_label=1,
        not_applicable="Not applicable",
        known_types={"False negation", "Add typo"},
    )
    assert summary["rows"] == 5
    assert summary["modeling_rows"] == 4
    assert summary["modeling_patients"] == 1
    assert summary["sentences_per_patient"] == 4.0
    assert summary["omissions"] == 1
    assert summary["omissions_by_type"] == {"False negation": 1}
    assert summary["exact_duplicate_rows"] == 1
    assert summary["inconsistencies"]["unchanged_but_rewritten"] == 1
    assert summary["inconsistencies"]["type_on_unchanged_or_neutral"] == 1
    assert summary["inconsistencies"]["blank_error_other_label"] == 0
    assert summary["splice"]["original"] == {"match": 1}
    assert summary["splice"]["error"] == {"match": 1}
    assert summary["ceiling"]["ceiling_accuracy"] == 1.0
    assert summary["ceiling"]["majority_accuracy"] == 0.75


def test_text_ceiling_tie_keeps_the_first_winning_label() -> None:
    frame = pd.DataFrame(
        {
            "text": ["a", "a", "b"],
            "error_present": [0, 1, 2],
        }
    )
    ceiling = text_ceiling(frame)
    assert ceiling["ambiguous_sentences"] == 1
    assert ceiling["ceiling_accuracy"] == 2 / 3
    assert ceiling["majority_label"] == 0


def test_render_includes_the_ceiling_and_clinician_sections() -> None:
    summary = audit_split(
        _sentences(),
        _reports(),
        label_names={0: "Unchanged", 1: "Erroneous", 2: "Neutral"},
        omission_label=1,
        not_applicable="Not applicable",
        known_types={"False negation", "Add typo"},
    )
    report = render_audit(
        {
            "meta": {
                "generated_at": "2026-11-17T00:00:00+00:00",
                "seed": 6601,
                "n_jobs": 4,
                "fast": True,
                "config_hash": "abc123abc123",
            },
            "splits": {"train": summary},
            "overlap": {
                "subject": {"train_validation": 0},
                "study": {"train_validation": 0},
                "shared_modeling_text": {"train_validation": 2},
            },
            "clinician": {
                "rows": 1,
                "acceptable": {"Yes": 1},
                "with_comment": 0,
                "comments": [],
            },
        }
    )
    assert "## 9. Text-only ceiling" in report
    assert "## 10. Clinician review" in report
    assert "False negation" in report
