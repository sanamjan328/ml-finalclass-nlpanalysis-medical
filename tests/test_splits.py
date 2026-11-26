"""Grouped folds keep each subject_id on one side only."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rexerr.config import load_base
from rexerr.data.load import load_sentence_split
from rexerr.data.splits import (
    assert_disjoint_group_sets,
    assert_no_shared_groups,
    grouped_folds,
    inner_holdout,
    iter_folds,
    official_group_sets,
)


def _mixed_patients(n_patients: int = 30, sentences: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Every patient has the same label mix, so a new seed can reshuffle the folds."""
    pattern = np.array([0, 0, 0, 1, 1, 2])
    labels = np.tile(pattern[:sentences], n_patients)
    groups = np.repeat(np.arange(n_patients).astype(str), sentences)
    return labels, groups


def test_no_subject_is_shared_inside_a_fold() -> None:
    labels, groups = _mixed_patients()
    folds = iter_folds(labels, groups, n_splits=5, seed=6601)
    assert len(folds) == 5
    covered = np.zeros(len(labels), dtype=bool)
    seen_groups: set[str] = set()
    for fold in folds:
        assert_no_shared_groups(groups, fold.train_index, fold.test_index)
        test_groups = set(groups[fold.test_index])
        assert seen_groups.isdisjoint(test_groups)
        seen_groups.update(test_groups)
        covered[fold.test_index] = True
        assert set(groups[fold.train_index]).isdisjoint(test_groups)
    assert covered.all()
    assert seen_groups == set(groups)


def test_shared_subject_raises() -> None:
    groups = np.array(["p1", "p1", "p2"])
    with pytest.raises(AssertionError, match="both sides"):
        assert_no_shared_groups(groups, np.array([0, 2]), np.array([1]))


def test_same_seed_rebuilds_the_same_holdout() -> None:
    labels, groups = _mixed_patients()
    first = iter_folds(labels, groups, n_splits=5, seed=7)
    second = iter_folds(labels, groups, n_splits=5, seed=7)
    third = iter_folds(labels, groups, n_splits=5, seed=8)
    for left, right in zip(first, second):
        assert np.array_equal(left.train_index, right.train_index)
        assert np.array_equal(left.test_index, right.test_index)
    assert not np.array_equal(first[0].test_index, third[0].test_index)


def test_validation_folds_keep_patients_apart() -> None:
    config = load_base()
    validation = load_sentence_split(config, "validation")
    folds = grouped_folds(validation, config, seed=config.runtime.seed)
    assert len(folds) == config.cv.n_splits
    patients = validation["subject_id"].to_numpy()
    seen: set[str] = set()
    for fold in folds:
        test_patients = set(patients[fold.test_index])
        train_patients = set(patients[fold.train_index])
        assert train_patients.isdisjoint(test_patients)
        assert seen.isdisjoint(test_patients)
        seen.update(test_patients)
    assert seen == set(patients)


def test_inner_holdout_is_the_first_grouped_fold() -> None:
    config = load_base()
    frame = pd.DataFrame(
        {
            "subject_id": np.repeat(np.arange(30).astype(str), 6),
            "error_present": np.tile(np.array([0, 0, 0, 1, 1, 2]), 30),
        }
    )
    holdout = inner_holdout(frame, config, seed=6601)
    outer = grouped_folds(frame, config, seed=6601)
    assert np.array_equal(holdout.train_index, outer[0].train_index)
    assert np.array_equal(holdout.test_index, outer[0].test_index)
    patients = frame["subject_id"].to_numpy()
    assert set(patients[holdout.train_index]).isdisjoint(set(patients[holdout.test_index]))


def test_official_sentence_splits_share_no_patients() -> None:
    sets = official_group_sets(load_base())
    assert_disjoint_group_sets(sets)
    assert set(sets) == {"train", "validation", "test"}
    assert all(len(patients) > 0 for patients in sets.values())
