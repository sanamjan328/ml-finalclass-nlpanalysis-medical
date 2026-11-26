"""Read ReXErr-v1 CSV files into one column schema.

Sentence modeling uses ``error_sentence`` as ``text``. Blank error sentences stay
in the table so the audit can count omissions. Cleaning happens later, and only
on the training split.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from rexerr.config import BaseConfig, ColumnsConfig, LabelsConfig

SENTENCE_FIELDS = (
    "split",
    "dicom_id",
    "study_id",
    "subject_id",
    "original_sentence",
    "error_sentence",
    "text",
    "error_present",
    "error_type",
)

REPORT_FIELDS = (
    "split",
    "dicom_id",
    "study_id",
    "subject_id",
    "original_report",
    "error_report",
    "errors_sampled",
)

CLINICIAN_FIELDS = (
    "original_report",
    "error_report",
    "errors_sampled",
    "acceptable",
    "comments",
)

SENTENCE_SPLITS = ("train", "validation", "test")


def _read_csv(path: Path, nrows: int | None) -> pd.DataFrame:
    if nrows is not None and nrows < 1:
        raise ValueError("nrows must be a positive integer")
    if not path.is_file():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path, nrows=nrows)
    frame.columns = [str(name).strip().lstrip("\ufeff") for name in frame.columns]
    return frame


def _series(frame: pd.DataFrame, source: str) -> pd.Series:
    if source not in frame.columns:
        found = ", ".join(map(str, frame.columns))
        raise KeyError(f"Missing column '{source}'. File columns: {found}")
    return frame[source]


def _text(series: pd.Series) -> pd.Series:
    return series.fillna("").astype("string").str.strip().fillna("")


def _identifier(series: pd.Series, *, numeric: bool) -> pd.Series:
    text = _text(series)
    if numeric:
        text = text.str.replace(r"\.0$", "", regex=True)
    if text.eq("").any():
        raise ValueError("An identifier column contains a blank value")
    return text


def _label(series: pd.Series, allowed: set[int]) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    missing = int(numeric.isna().sum())
    if missing:
        raise ValueError(f"error_present has {missing} value(s) that are not numeric")
    if not numeric.eq(numeric.round()).all():
        raise ValueError("error_present contains a non-integer value")
    labels = numeric.astype("int64")
    unknown = sorted(set(labels.unique()) - allowed)
    if unknown:
        raise ValueError(f"error_present values outside the label map: {unknown}")
    return labels


def normalize_sentences(
    frame: pd.DataFrame,
    columns: ColumnsConfig,
    labels: LabelsConfig,
    split: str,
) -> pd.DataFrame:
    """Map a raw sentence table onto the project schema."""
    if split not in SENTENCE_SPLITS:
        raise ValueError(f"split must be one of {SENTENCE_SPLITS}")
    allowed = set(labels.names)
    normalized = pd.DataFrame(
        {
            "split": split,
            "dicom_id": _identifier(_series(frame, columns.dicom_id), numeric=False),
            "study_id": _identifier(_series(frame, columns.study_id), numeric=True),
            "subject_id": _identifier(_series(frame, columns.subject_id), numeric=True),
            "original_sentence": _text(_series(frame, columns.original_sentence)),
            "error_sentence": _text(_series(frame, columns.error_sentence)),
            "text": _text(_series(frame, columns.text)),
            "error_present": _label(_series(frame, columns.error_present), allowed),
            "error_type": _text(_series(frame, columns.error_type)),
        }
    )
    return normalized.loc[:, SENTENCE_FIELDS].reset_index(drop=True)


def normalize_reports(frame: pd.DataFrame, split: str) -> pd.DataFrame:
    """Map a raw report table onto the project schema."""
    if split not in SENTENCE_SPLITS:
        raise ValueError(f"split must be one of {SENTENCE_SPLITS}")
    normalized = pd.DataFrame(
        {
            "split": split,
            "dicom_id": _identifier(_series(frame, "dicom_id"), numeric=False),
            "study_id": _identifier(_series(frame, "study_id"), numeric=True),
            "subject_id": _identifier(_series(frame, "subject_id"), numeric=True),
            "original_report": _text(_series(frame, "original_report")),
            "error_report": _text(_series(frame, "error_report")),
            "errors_sampled": _text(_series(frame, "errors_sampled")),
        }
    )
    return normalized.loc[:, REPORT_FIELDS].reset_index(drop=True)


def normalize_clinician_review(frame: pd.DataFrame) -> pd.DataFrame:
    """Map the clinician-review file onto the project schema."""
    normalized = pd.DataFrame(
        {
            "original_report": _text(_series(frame, "original_report")),
            "error_report": _text(_series(frame, "error_report")),
            "errors_sampled": _text(_series(frame, "errors_sampled")),
            "acceptable": _text(_series(frame, "acceptable")),
            "comments": _text(_series(frame, "comments")),
        }
    )
    return normalized.loc[:, CLINICIAN_FIELDS].reset_index(drop=True)


def load_sentence_split(
    config: BaseConfig,
    split: str,
    *,
    nrows: int | None = None,
) -> pd.DataFrame:
    """Load one official sentence split. ``nrows`` limits the file read for tests and pilots."""
    path = config.paths.sentence_file(split, config.files["sentence"])
    return normalize_sentences(_read_csv(path, nrows), config.columns, config.labels, split)


def load_sentences(
    config: BaseConfig,
    splits: tuple[str, ...] = SENTENCE_SPLITS,
    *,
    nrows: int | None = None,
) -> pd.DataFrame:
    """Load several sentence splits. ``nrows`` applies to each split separately."""
    frames = [load_sentence_split(config, split, nrows=nrows) for split in splits]
    return pd.concat(frames, ignore_index=True)


def load_report_split(
    config: BaseConfig,
    split: str,
    *,
    nrows: int | None = None,
) -> pd.DataFrame:
    """Load one official report split."""
    names = config.files["report"]
    if split not in names:
        raise KeyError(f"No report file configured for split '{split}'")
    path = config.paths.report_dir / names[split]
    return normalize_reports(_read_csv(path, nrows), split)


def load_clinician_review(config: BaseConfig) -> pd.DataFrame:
    """Load the 100-report clinician review."""
    return normalize_clinician_review(_read_csv(config.paths.clinician_review, nrows=None))
