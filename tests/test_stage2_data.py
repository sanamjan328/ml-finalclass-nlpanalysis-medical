"""Stage 2 data loading checks and run records, on small synthetic tables."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from rexerr.stage2.data import (
    Stage2Data,
    label_table,
    position_leak_table,
    sample_patients,
    split_summary,
    type_table,
    validate_stage2_data,
)
from rexerr.stage2.runlog import RunRecorder, code_fingerprint


def _frame(split: str, patients: list[str]) -> pd.DataFrame:
    rows = []
    for patient in patients:
        study = f"{split}-{patient}-s1"
        rows += [
            (split, study, patient, "No effusion.", "No effusion.", 0, "Not applicable"),
            (split, study, patient, "Heart is normal.", "Heart is nromal.", 1, "Add typo"),
            (split, study, patient, "", "A tube is present.", 1, "Add medical device"),
        ]
    frame = pd.DataFrame(
        rows,
        columns=[
            "split",
            "study_id",
            "subject_id",
            "original_sentence",
            "text",
            "error_present",
            "error_type",
        ],
    )
    frame["exact_duplicate"] = False
    return frame


@pytest.fixture()
def data() -> Stage2Data:
    test = _frame("test", ["p5", "p6"])
    return Stage2Data(
        train=_frame("train", ["p1", "p2", "p3"]),
        validation=_frame("validation", ["p4"]),
        test=test,
        test_deduplicated=test.copy(),
    )


def test_validate_passes_on_clean_tables(data):
    checks = validate_stage2_data(data)
    assert checks["train_rows"] == 9
    assert checks["patient_overlap"] == 0


def test_validate_rejects_shared_patient(data):
    data.validation.loc[:, "subject_id"] = "p1"
    with pytest.raises(AssertionError, match="share"):
        validate_stage2_data(data)


def test_validate_rejects_blank_sentence(data):
    data.train.loc[0, "text"] = "  "
    with pytest.raises(AssertionError, match="blank"):
        validate_stage2_data(data)


def test_validate_rejects_typed_unchanged_row(data):
    data.train.loc[0, "error_type"] = "Add typo"
    with pytest.raises(AssertionError, match="unchanged row"):
        validate_stage2_data(data)


def test_validate_counts_edited_neutral_rows(data):
    data.train.loc[0, ["error_present", "error_type"]] = [2, "Change location"]
    checks = validate_stage2_data(data)
    assert checks["train_neutral_edited"] == 1


def test_tables_have_expected_shape(data):
    summary = split_summary(data)
    assert summary.loc["train", "patients"] == 3
    labels = label_table(data, {0: "Unchanged", 1: "Erroneous", 2: "Neutral"})
    assert labels.loc["train"].sum() == pytest.approx(1.0)
    types = type_table(data)
    assert types.loc["Add typo", "train"] == 3


def test_position_leak_table_sees_trailing_errors(data):
    table = position_leak_table(data.train)
    assert table.loc["last sentence", "erroneous_rate"] == 1.0
    assert table.loc["first quarter", "erroneous_rate"] == 0.0


def test_sample_patients_keeps_whole_patients(data):
    sample = sample_patients(data.train, 2, seed=0)
    assert sample["subject_id"].nunique() == 2
    assert sample.groupby("subject_id").size().eq(3).all()
    assert sample_patients(data.train, None, seed=0) is data.train


def test_code_fingerprint_tracks_content(tmp_path):
    (tmp_path / "src" / "rexerr").mkdir(parents=True)
    (tmp_path / "configs").mkdir()
    module = tmp_path / "src" / "rexerr" / "m.py"
    module.write_text("x = 1\n")
    (tmp_path / "configs" / "base.yaml").write_text("a: 1\n")
    first = code_fingerprint(tmp_path)
    assert code_fingerprint(tmp_path) == first
    module.write_text("x = 2\n")
    assert code_fingerprint(tmp_path) != first


def test_run_recorder_writes_record_and_summary(tmp_path):
    (tmp_path / "src" / "rexerr").mkdir(parents=True)
    (tmp_path / "configs").mkdir()
    recorder = RunRecorder(tmp_path, "01_data", settings={"seed": 1})
    path = recorder.save({"rows": 3})
    record = json.loads(path.read_text())
    assert record["results"] == {"rows": 3}
    assert len(record["code_fingerprint"]) == 64
    assert (path.parent / "summary.json").is_file()


def test_quick_runs_use_their_own_results_folder(tmp_path):
    (tmp_path / "src" / "rexerr").mkdir(parents=True)
    (tmp_path / "configs").mkdir()
    quick = RunRecorder(tmp_path, "10_test", family="stage2_quick").save({"x": 1})
    assert quick.parent == tmp_path / "results" / "stage2_quick" / "10_test"
    from rexerr.stage2.final import previous_test_runs

    assert previous_test_runs(tmp_path) == []  # the real family is still empty
    assert len(previous_test_runs(tmp_path, "stage2_quick")) == 1
