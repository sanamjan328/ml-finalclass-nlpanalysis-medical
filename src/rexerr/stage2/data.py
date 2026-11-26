"""Load and check the cleaned detection tables written by ``scripts/02_clean.py``.

Stage 2 starts from ``data/interim/*.parquet``, not from the raw CSV files, so
it uses exactly the rows stage 1 used: omissions removed in every split and
exact copies removed from train only.

Two rules for every later step:

* ``text`` (the error-injected sentence) is the only text a detector may see.
  ``original_sentence`` exists for analysis and for building training labels,
  never as an input feature.
* Sentence order inside a study is not a usable feature. In the cleaned files,
  inserted sentences tend to sit at the end of their study, so position leaks
  the label (see ``position_leak_table``). Context features must treat a
  study's other sentences as an unordered set.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from rexerr.config import BaseConfig

DETECTION_SPLITS = ("train", "validation", "test")

PARQUET_FILES = {
    "train": "sentences_train.parquet",
    "validation": "sentences_validation.parquet",
    "test": "sentences_test.parquet",
    "test_deduplicated": "sentences_test_deduplicated.parquet",
}

REQUIRED_COLUMNS = (
    "split",
    "study_id",
    "subject_id",
    "original_sentence",
    "text",
    "error_present",
    "error_type",
)

# Columns kept in memory. ``dicom_id`` and ``error_sentence`` (a copy of
# ``text``) are dropped to save memory on the 1.4M-row training table.
KEEP_COLUMNS = REQUIRED_COLUMNS + ("exact_duplicate",)


@dataclass
class Stage2Data:
    """The three official detection splits plus the deduplicated test table."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    test_deduplicated: pd.DataFrame

    def split(self, name: str) -> pd.DataFrame:
        if name not in PARQUET_FILES:
            raise KeyError(f"Unknown split '{name}'. Choose from {tuple(PARQUET_FILES)}")
        return getattr(self, name)

    def items(self):
        """``(name, frame)`` for the three official splits, in order."""
        return [(name, self.split(name)) for name in DETECTION_SPLITS]


def _read_split(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing. Run `python scripts/02_clean.py` first to build data/interim/."
        )
    frame = pd.read_parquet(path)
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise KeyError(f"{path.name} lacks columns: {', '.join(missing)}")
    keep = [column for column in KEEP_COLUMNS if column in frame.columns]
    frame = frame.loc[:, keep].copy()
    for column in ("study_id", "subject_id", "original_sentence", "text", "error_type"):
        frame[column] = frame[column].astype("string").fillna("")
    frame["error_present"] = frame["error_present"].astype("int64")
    if "exact_duplicate" not in frame.columns:
        frame["exact_duplicate"] = False
    frame["exact_duplicate"] = frame["exact_duplicate"].astype(bool)
    return frame.reset_index(drop=True)


def load_stage2_data(config: BaseConfig) -> Stage2Data:
    """Read the four cleaned tables from ``paths.interim_dir``."""
    directory = config.paths.interim_dir
    frames = {name: _read_split(directory / filename) for name, filename in PARQUET_FILES.items()}
    return Stage2Data(**frames)


def validate_stage2_data(
    data: Stage2Data,
    *,
    labels: tuple[int, ...] = (0, 1, 2),
    unchanged: int = 0,
    erroneous: int = 1,
    neutral: int = 2,
    not_applicable: str = "Not applicable",
) -> dict[str, int]:
    """Check the invariants every later step relies on. Raises on the first failure.

    Label rules, from the ReXErr data dictionary:

    * unchanged (0) rows have no error type;
    * erroneous (1) rows always have one;
    * neutral (2) rows "reference a prior or contain no clinically relevant
      finding". That label wins even when the sentence was edited, so a
      neutral row may carry an error type. Those rows are counted, not rejected.

    Returns the counts behind each passed check, for the run record.
    """
    checks: dict[str, int] = {}
    for name, frame in data.items():
        blank = frame["text"].str.strip().eq("")
        if blank.any():
            raise AssertionError(f"{name}: {int(blank.sum())} blank sentences (omissions not removed)")
        unknown = sorted(set(frame["error_present"].unique()) - set(labels))
        if unknown:
            raise AssertionError(f"{name}: labels outside {labels}: {unknown}")
        has_type = frame["error_type"].ne(not_applicable)
        label = frame["error_present"]
        if (label.eq(erroneous) & ~has_type).any():
            raise AssertionError(f"{name}: an erroneous row has error_type '{not_applicable}'")
        if (label.eq(unchanged) & has_type).any():
            raise AssertionError(f"{name}: an unchanged row carries an error type")
        checks[f"{name}_rows"] = int(len(frame))
        checks[f"{name}_neutral_edited"] = int((label.eq(neutral) & has_type).sum())

    patients = {name: set(frame["subject_id"]) for name, frame in data.items()}
    studies = {name: set(frame["study_id"]) for name, frame in data.items()}
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        shared_patients = patients[left] & patients[right]
        shared_studies = studies[left] & studies[right]
        if shared_patients or shared_studies:
            raise AssertionError(
                f"{left} and {right} share {len(shared_patients)} patients "
                f"and {len(shared_studies)} studies"
            )
    checks["patient_overlap"] = 0

    if data.train["exact_duplicate"].any():
        raise AssertionError("train still contains rows marked exact_duplicate")
    expected = int((~data.test["exact_duplicate"]).sum())
    if len(data.test_deduplicated) != expected:
        raise AssertionError("test_deduplicated does not match the unflagged test rows")
    checks["test_deduplicated_rows"] = expected
    return checks


def split_summary(data: Stage2Data) -> pd.DataFrame:
    """Rows, patients, studies, and sentences per patient for each split."""
    rows = []
    for name, frame in data.items():
        patients = frame["subject_id"].nunique()
        rows.append(
            {
                "split": name,
                "rows": len(frame),
                "patients": patients,
                "studies": frame["study_id"].nunique(),
                "sentences_per_patient": round(len(frame) / max(patients, 1), 2),
                "sentences_per_study": round(len(frame) / max(frame["study_id"].nunique(), 1), 2),
            }
        )
    return pd.DataFrame(rows).set_index("split")


def label_table(data: Stage2Data, names: dict[int, str]) -> pd.DataFrame:
    """Share of each detection label per split (rows sum to 1)."""
    table = pd.DataFrame(
        {name: frame["error_present"].value_counts(normalize=True) for name, frame in data.items()}
    ).T
    table = table.reindex(columns=sorted(names)).fillna(0.0)
    table.columns = [names[label] for label in table.columns]
    return table.round(4)


def type_table(data: Stage2Data, erroneous: int = 1) -> pd.DataFrame:
    """Count of each error type among erroneous rows, per split, largest first."""
    table = pd.DataFrame(
        {
            name: frame.loc[frame["error_present"].eq(erroneous), "error_type"].value_counts()
            for name, frame in data.items()
        }
    ).fillna(0).astype(int)
    return table.sort_values("train", ascending=False)


def position_leak_table(frame: pd.DataFrame, erroneous: int = 1) -> pd.DataFrame:
    """Erroneous rate by a sentence's relative position inside its study.

    A detector must not see position. This table shows why: if the rate climbs
    toward the last position, position alone predicts the label.
    """
    position = frame.groupby("study_id", sort=False).cumcount()
    size = frame.groupby("study_id", sort=False)["study_id"].transform("size")
    relative = position / (size - 1).clip(lower=1)
    bucket = pd.cut(
        relative,
        bins=[-0.001, 0.25, 0.5, 0.75, 0.999, 1.0],
        labels=["first quarter", "second quarter", "third quarter", "fourth quarter", "last sentence"],
    )
    table = (
        pd.DataFrame({"bucket": bucket, "erroneous": frame["error_present"].eq(erroneous)})
        .groupby("bucket", observed=True)["erroneous"]
        .agg(rows="size", erroneous_rate="mean")
    )
    table["erroneous_rate"] = table["erroneous_rate"].round(4)
    return table


def sample_patients(
    frame: pd.DataFrame,
    n_patients: int | None,
    seed: int,
) -> pd.DataFrame:
    """Every sentence of ``n_patients`` randomly chosen patients.

    ``None`` returns the frame unchanged (full data). Sampling whole patients
    keeps whole studies together, which the context features need.
    """
    if n_patients is None:
        return frame
    patients = frame["subject_id"].unique()
    if n_patients >= len(patients):
        return frame
    rng = np.random.default_rng(seed)
    chosen = set(rng.choice(patients, size=n_patients, replace=False))
    return frame.loc[frame["subject_id"].isin(chosen)].reset_index(drop=True)
