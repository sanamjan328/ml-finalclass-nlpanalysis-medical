"""Omission exclusion, train-only dedup, and test duplicate flags."""

from __future__ import annotations

import pandas as pd

from rexerr.data.clean import clean_sentences, write_interim


def _row(
    split: str,
    subject: str,
    study: str,
    original: str,
    error: str,
    label: int,
    error_type: str,
) -> dict[str, object]:
    return {
        "split": split,
        "dicom_id": "d",
        "study_id": study,
        "subject_id": subject,
        "original_sentence": original,
        "error_sentence": error,
        "text": error,
        "error_present": label,
        "error_type": error_type,
    }


def _splits() -> dict[str, pd.DataFrame]:
    train = pd.DataFrame(
        [
            _row("train", "p1", "s1", "Alpha.", "Alpha.", 0, "Not applicable"),
            _row("train", "p1", "s1", "Alpha.", "Alpha.", 0, "Not applicable"),
            _row("train", "p1", "s1", "Beta.", "", 1, "False negation"),
            _row("train", "p1", "s1", "Gamma.", "", 0, "Not applicable"),
            _row("train", "p2", "s2", "Delta.", "Delta changed.", 0, "Not applicable"),
        ]
    )
    validation = pd.DataFrame(
        [
            _row("validation", "p3", "s3", "Same.", "Same.", 0, "Not applicable"),
            _row("validation", "p3", "s3", "Same.", "Same.", 0, "Not applicable"),
            _row("validation", "p3", "s3", "Keep.", "Keep.", 1, "Add typo"),
        ]
    )
    test = pd.DataFrame(
        [
            _row("test", "p4", "s4", "One.", "One.", 0, "Not applicable"),
            _row("test", "p4", "s4", "One.", "One.", 0, "Not applicable"),
            _row("test", "p4", "s4", "Gone.", "", 1, "False negation"),
            _row("test", "p5", "s5", "Two.", "Two typo.", 1, "Add typo"),
        ]
    )
    return {"train": train, "validation": validation, "test": test}


def test_omissions_leave_every_split_and_train_drops_only_its_copies() -> None:
    cleaned = clean_sentences(_splits())
    assert cleaned.summary["omissions"] == {"train": 1, "validation": 0, "test": 1}
    assert cleaned.summary["omissions_by_type"]["train"] == {"False negation": 1}
    assert cleaned.summary["blank_other"]["train"] == 1
    assert cleaned.summary["exact_duplicates_removed"]["train"] == 1
    assert cleaned.summary["exact_duplicates_removed"]["validation"] == 0
    assert cleaned.summary["exact_duplicates_flagged"]["test"] == 1
    assert len(cleaned.detection["train"]) == 2
    assert set(cleaned.detection["train"]["text"]) == {"Alpha.", "Delta changed."}
    assert cleaned.detection["train"]["exact_duplicate"].eq(False).all()
    assert len(cleaned.detection["validation"]) == 3
    assert int(cleaned.detection["validation"]["exact_duplicate"].sum()) == 1
    assert len(cleaned.detection["test"]) == 3
    assert len(cleaned.test_deduplicated) == 2
    assert cleaned.test_deduplicated["exact_duplicate"].eq(False).all()
    assert cleaned.omissions["error_type"].tolist() == ["False negation", "False negation"]
    assert len(cleaned.blank_other) == 1
    assert cleaned.blank_other.iloc[0]["error_present"] == 0


def test_interim_parquet_roundtrip(tmp_path) -> None:
    cleaned = clean_sentences(_splits())
    paths = write_interim(cleaned, tmp_path)
    restored = pd.read_parquet(paths["train"])
    assert len(restored) == len(cleaned.detection["train"])
    assert "exact_duplicate" in restored.columns
    assert len(pd.read_parquet(paths["omissions"])) == 2
