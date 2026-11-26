"""Column mapping and a 100-row read of each sentence split."""

from __future__ import annotations

import pandas as pd
import pytest

from rexerr.config import ColumnsConfig, LabelsConfig, load_base
from rexerr.data.load import SENTENCE_FIELDS, load_sentence_split, normalize_sentences


def _labels() -> LabelsConfig:
    return LabelsConfig(
        unchanged=0,
        erroneous=1,
        neutral=2,
        names={0: "Unchanged", 1: "Erroneous", 2: "Neutral"},
        omission_label=1,
        not_applicable_type="Not applicable",
    )


def _aliased_columns() -> ColumnsConfig:
    return ColumnsConfig(
        dicom_id="Dicom",
        study_id="Study",
        subject_id="Subject",
        original_sentence="Orig",
        error_sentence="Err",
        error_present="Flag",
        error_type="Kind",
        text="Err",
        group="Subject",
    )


def test_column_mapping_on_aliased_headers() -> None:
    raw = pd.DataFrame(
        {
            "Dicom": ["aa-bb, cc-dd"],
            "Study": ["50414267.0"],
            "Subject": [10000032],
            "Orig": ["  Findings: clear.  "],
            "Err": [" Findings: clear. "],
            "Flag": ["0.0"],
            "Kind": [" Not applicable "],
        }
    )
    out = normalize_sentences(raw, _aliased_columns(), _labels(), "train")
    assert list(out.columns) == list(SENTENCE_FIELDS)
    assert out.loc[0, "study_id"] == "50414267"
    assert out.loc[0, "subject_id"] == "10000032"
    assert out.loc[0, "original_sentence"] == "Findings: clear."
    assert out.loc[0, "text"] == out.loc[0, "error_sentence"] == "Findings: clear."
    assert out.loc[0, "error_present"] == 0
    assert out.loc[0, "error_type"] == "Not applicable"
    assert out["error_present"].dtype == "int64"


def test_blank_error_sentence_is_kept() -> None:
    raw = pd.DataFrame(
        {
            "Dicom": ["aa"],
            "Study": ["1"],
            "Subject": ["2"],
            "Orig": ["There is effusion."],
            "Err": ["   "],
            "Flag": [1],
            "Kind": ["False negation"],
        }
    )
    out = normalize_sentences(raw, _aliased_columns(), _labels(), "validation")
    assert out.loc[0, "error_sentence"] == ""
    assert out.loc[0, "text"] == ""
    assert out.loc[0, "error_present"] == 1


def test_unknown_label_is_rejected() -> None:
    raw = pd.DataFrame(
        {
            "Dicom": ["aa"],
            "Study": ["1"],
            "Subject": ["2"],
            "Orig": ["x"],
            "Err": ["y"],
            "Flag": ["4.0"],
            "Kind": ["Add typo"],
        }
    )
    with pytest.raises(ValueError, match="outside the label map"):
        normalize_sentences(raw, _aliased_columns(), _labels(), "test")


def test_missing_source_column_is_rejected() -> None:
    raw = pd.DataFrame({"Dicom": ["aa"]})
    with pytest.raises(KeyError, match="Study"):
        normalize_sentences(raw, _aliased_columns(), _labels(), "train")


def test_100_row_sample_of_each_sentence_split() -> None:
    config = load_base()
    allowed = set(config.labels.names)
    for split in ("train", "validation", "test"):
        sample = load_sentence_split(config, split, nrows=100)
        assert len(sample) == 100
        assert list(sample.columns) == list(SENTENCE_FIELDS)
        assert sample["split"].eq(split).all()
        assert set(sample["error_present"].unique()).issubset(allowed)
        assert sample["text"].eq(sample["error_sentence"]).all()
        assert sample["subject_id"].str.fullmatch(r"\d+").all()
        assert sample["study_id"].str.fullmatch(r"\d+").all()
        assert sample["dicom_id"].ne("").all()
