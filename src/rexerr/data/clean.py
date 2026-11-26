"""Build the detection tables.

Every split loses omission rows: a blank error sentence with the erroneous
label. Those rows are deletions, and they are stored with their error types.
Any other blank error sentence is stored separately, because it has no text
to classify.

Train then keeps the first copy of each exact row. Validation and test keep
every remaining row. A later exact copy is marked ``exact_duplicate``. The
deduplicated test table is the test rows for which that mark is false.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from rexerr.config import BaseConfig
from rexerr.data.load import SENTENCE_SPLITS, load_sentence_split

EXACT_KEYS = (
    "subject_id",
    "study_id",
    "original_sentence",
    "error_sentence",
    "error_present",
    "error_type",
)

DETECTION_FILES = {
    "train": "sentences_train.parquet",
    "validation": "sentences_validation.parquet",
    "test": "sentences_test.parquet",
}


@dataclass(frozen=True)
class CleanedData:
    """Detection tables plus the rows held out of detection."""

    detection: dict[str, pd.DataFrame]
    test_deduplicated: pd.DataFrame
    omissions: pd.DataFrame
    blank_other: pd.DataFrame
    summary: dict[str, Any]


def _text_blank(frame: pd.DataFrame) -> pd.Series:
    return frame["text"].fillna("").astype("string").str.strip().eq("")


def _counts(values: pd.Series) -> dict[str, int]:
    if values.empty:
        return {}
    ordered = values.value_counts(dropna=False)
    return {str(key): int(count) for key, count in ordered.items()}


def clean_sentences(
    splits: dict[str, pd.DataFrame],
    *,
    omission_label: int = 1,
) -> CleanedData:
    """Return detection tables for the official splits."""
    missing = [name for name in SENTENCE_SPLITS if name not in splits]
    if missing:
        raise KeyError(f"Missing splits: {', '.join(missing)}")

    detection: dict[str, pd.DataFrame] = {}
    omission_frames: list[pd.DataFrame] = []
    blank_frames: list[pd.DataFrame] = []
    summary: dict[str, Any] = {
        "omissions": {},
        "omissions_by_type": {},
        "blank_other": {},
        "exact_duplicates_removed": {},
        "exact_duplicates_flagged": {},
        "detection_rows": {},
    }

    for split in SENTENCE_SPLITS:
        frame = splits[split].reset_index(drop=True)
        blank = _text_blank(frame)
        omission = blank & frame["error_present"].eq(omission_label)
        blank_other = blank & ~omission
        omission_rows = frame.loc[omission].copy()
        blank_rows = frame.loc[blank_other].copy()
        if not omission_rows.empty:
            omission_frames.append(omission_rows)
        if not blank_rows.empty:
            blank_frames.append(blank_rows)

        work = frame.loc[~blank].copy()
        work["exact_duplicate"] = work.duplicated(list(EXACT_KEYS), keep="first").to_numpy()
        flagged = int(work["exact_duplicate"].sum())
        removed = 0
        if split == "train":
            removed = flagged
            work = work.loc[~work["exact_duplicate"]].copy()
            flagged = 0
        detection[split] = work.reset_index(drop=True)
        summary["omissions"][split] = int(omission.sum())
        summary["omissions_by_type"][split] = _counts(omission_rows["error_type"])
        summary["blank_other"][split] = int(blank_other.sum())
        summary["exact_duplicates_removed"][split] = removed
        summary["exact_duplicates_flagged"][split] = flagged
        summary["detection_rows"][split] = int(len(work))

    test = detection["test"]
    omissions = (
        pd.concat(omission_frames, ignore_index=True)
        if omission_frames
        else splits["train"].iloc[0:0].copy()
    )
    blank_other_frame = (
        pd.concat(blank_frames, ignore_index=True)
        if blank_frames
        else splits["train"].iloc[0:0].copy()
    )
    summary["test_deduplicated_rows"] = int((~test["exact_duplicate"]).sum())
    summary["detection_rows_total"] = int(sum(summary["detection_rows"].values()))
    return CleanedData(
        detection=detection,
        test_deduplicated=test.loc[~test["exact_duplicate"]].reset_index(drop=True),
        omissions=omissions,
        blank_other=blank_other_frame,
        summary=summary,
    )


def clean_from_config(config: BaseConfig) -> CleanedData:
    """Load the three sentence files and clean them."""
    splits = {split: load_sentence_split(config, split) for split in SENTENCE_SPLITS}
    return clean_sentences(splits, omission_label=config.labels.omission_label)


def write_interim(cleaned: CleanedData, directory: Path) -> dict[str, Path]:
    """Write the detection tables and the held-out rows to parquet."""
    directory.mkdir(parents=True, exist_ok=True)
    paths = {
        split: directory / filename for split, filename in DETECTION_FILES.items()
    }
    paths["test_deduplicated"] = directory / "sentences_test_deduplicated.parquet"
    paths["omissions"] = directory / "omissions.parquet"
    paths["blank_other"] = directory / "blank_error_other.parquet"
    for split, path in paths.items():
        if split in cleaned.detection:
            frame = cleaned.detection[split]
        elif split == "test_deduplicated":
            frame = cleaned.test_deduplicated
        elif split == "omissions":
            frame = cleaned.omissions
        else:
            frame = cleaned.blank_other
        frame.to_parquet(path, index=False)
    return paths
