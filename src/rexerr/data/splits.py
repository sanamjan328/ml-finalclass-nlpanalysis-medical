"""Patient-grouped folds for detection and for the inner fitness hold-out.

Indices are positions into the frame that was split. Apply them with
``DataFrame.iloc``. A patient who appears on both sides of a fold raises
``AssertionError`` before the fold is returned.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from rexerr.config import BaseConfig

OFFICIAL_SPLITS = ("train", "validation", "test")


@dataclass(frozen=True)
class Fold:
    """One grouped split. ``test_index`` is the held-out side."""

    fold: int
    train_index: np.ndarray
    test_index: np.ndarray


def assert_no_shared_groups(
    groups: np.ndarray,
    train_index: np.ndarray,
    test_index: np.ndarray,
) -> None:
    """Raise when any group id is present in both index arrays."""
    shared = set(groups[train_index]) & set(groups[test_index])
    if shared:
        preview = ", ".join(str(group_id) for group_id in sorted(shared)[:5])
        raise AssertionError(
            f"{len(shared)} subject_id values appear on both sides of a fold: {preview}"
        )


def assert_disjoint_group_sets(group_sets: dict[str, set[str]]) -> None:
    """Raise when any two named sets of patients intersect."""
    names = list(group_sets)
    for left_at, left in enumerate(names):
        for right in names[left_at + 1 :]:
            shared = group_sets[left] & group_sets[right]
            if shared:
                preview = ", ".join(sorted(shared)[:5])
                raise AssertionError(
                    f"{len(shared)} subject_id values are in both {left} and {right}: {preview}"
                )


def _labels(y: np.ndarray) -> np.ndarray:
    labels = np.asarray(y)
    if labels.ndim != 1:
        raise ValueError("y must be a one-dimensional vector of class labels")
    if labels.dtype == object:
        return labels
    if np.issubdtype(labels.dtype, np.floating):
        if np.isnan(labels).any() or not np.all(labels == np.round(labels)):
            raise ValueError("y must be discrete class labels")
        return labels.astype(np.int64)
    return labels


def _groups(groups: np.ndarray) -> np.ndarray:
    values = np.asarray(groups)
    if values.ndim != 1:
        raise ValueError("groups must be a one-dimensional vector of subject_id values")
    text = pd.Series(values).astype("string").str.strip()
    if text.isna().any() or text.eq("").any():
        raise ValueError("groups contain a blank subject_id")
    return text.to_numpy()


def _locked(indices: np.ndarray) -> np.ndarray:
    copied = np.array(indices, dtype=np.int64, copy=True)
    copied.setflags(write=False)
    return copied


def iter_folds(
    y: np.ndarray | pd.Series,
    groups: np.ndarray | pd.Series,
    *,
    n_splits: int = 5,
    shuffle: bool = True,
    seed: int = 0,
) -> list[Fold]:
    """Build stratified folds that keep every ``subject_id`` on one side."""
    labels = _labels(np.asarray(y))
    group_ids = _groups(np.asarray(groups))
    if len(labels) != len(group_ids):
        raise ValueError("y and groups must have the same length")
    if len(labels) == 0:
        raise ValueError("Cannot split an empty table")

    class_ids, class_counts = np.unique(labels, return_counts=True)
    short = [
        (class_id.item() if hasattr(class_id, "item") else class_id, int(count))
        for class_id, count in zip(class_ids, class_counts)
        if count < n_splits
    ]
    if short:
        raise ValueError(
            f"Each class needs at least {n_splits} rows. Short classes: {short}"
        )

    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=shuffle,
        random_state=seed if shuffle else None,
    )
    folds: list[Fold] = []
    seen = np.zeros(len(labels), dtype=bool)
    test_groups: dict[str, int] = {}
    for fold_id, (train_index, test_index) in enumerate(
        splitter.split(labels, labels, group_ids)
    ):
        train_index = _locked(train_index)
        test_index = _locked(test_index)
        assert_no_shared_groups(group_ids, train_index, test_index)
        if seen[test_index].any():
            raise AssertionError("A row appears in more than one test fold")
        seen[test_index] = True
        for group_id in set(group_ids[test_index]):
            previous = test_groups.get(group_id)
            if previous is not None:
                raise AssertionError(
                    f"subject_id {group_id} is in test folds {previous} and {fold_id}"
                )
            test_groups[group_id] = fold_id
        folds.append(Fold(fold_id, train_index, test_index))

    if not seen.all():
        missing = int((~seen).sum())
        raise AssertionError(f"{missing} rows were left out of every test fold")
    return folds


def grouped_folds(
    frame: pd.DataFrame,
    config: BaseConfig,
    *,
    y_column: str | None = None,
    seed: int | None = None,
) -> list[Fold]:
    """Outer folds for a labeled frame. The default label is ``error_present``."""
    label_column = y_column or config.columns.error_present
    return iter_folds(
        frame[label_column].to_numpy(),
        frame[config.columns.group].to_numpy(),
        n_splits=config.cv.n_splits,
        shuffle=config.cv.shuffle,
        seed=config.runtime.seed if seed is None else seed,
    )


def inner_holdout(
    frame: pd.DataFrame,
    config: BaseConfig,
    *,
    y_column: str | None = None,
    seed: int | None = None,
) -> Fold:
    """Seed-fixed hold-out. ``test_index`` is scored; ``train_index`` is fit."""
    return grouped_folds(frame, config, y_column=y_column, seed=seed)[0]


def official_group_sets(config: BaseConfig) -> dict[str, set[str]]:
    """Patient ids in the official train, validation, and test sentence files."""
    column = config.columns.group
    sets: dict[str, set[str]] = {}
    for split in OFFICIAL_SPLITS:
        path = config.paths.sentence_file(split, config.files["sentence"])
        raw = pd.read_csv(path, usecols=[column])
        text = raw[column].astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
        sets[split] = set(text.tolist())
    return sets
