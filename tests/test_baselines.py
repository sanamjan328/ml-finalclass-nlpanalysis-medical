"""Equal-count baselines use the rows they are given and keep the requested count."""

from __future__ import annotations

import numpy as np
from scipy import sparse

from rexerr.config import load_rq2
from rexerr.selection.baselines import BASELINE_NAMES, baseline_masks
from rexerr.selection.fitness import FitnessEvaluator


def _labeled_matrix():
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])
    features = np.zeros((12, 5))
    features[:, 0] = labels
    return features, labels


def test_counts_match_the_config_names() -> None:
    rq2 = load_rq2()
    assert rq2.baselines == BASELINE_NAMES
    features, labels = _labeled_matrix()
    masks = baseline_masks(features, labels, count=2, seed=0)
    assert tuple(masks) == BASELINE_NAMES
    assert masks["all_k"].selected == 5
    assert masks["all_k"].mask.sum() == 5
    for name in ("chi2", "mutual_info", "l1_logistic"):
        assert masks[name].selected == 2
        assert int(masks[name].mask.sum()) == 2
        assert bool(masks[name].mask[0]) is True


def test_tied_scores_keep_the_earlier_column() -> None:
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])
    features = np.zeros((12, 3))
    features[:, 0] = labels
    features[:, 1] = labels
    masks = baseline_masks(features, labels, count=1, seed=0)
    assert masks["chi2"].mask.tolist() == [True, False, False]


def test_sparse_matrix_selects_the_same_column() -> None:
    features, labels = _labeled_matrix()
    dense = baseline_masks(features, labels, count=1, seed=1)
    sparse_masks = baseline_masks(sparse.csr_matrix(features), labels, count=1, seed=1)
    for name in ("chi2", "mutual_info", "l1_logistic"):
        assert sparse_masks[name].mask.tolist() == dense[name].mask.tolist()


def test_selection_follows_the_provided_rows() -> None:
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])
    by_first = np.zeros((12, 2))
    by_first[:, 0] = labels
    by_second = np.zeros((12, 2))
    by_second[:, 1] = labels
    for features, expected in ((by_first, [True, False]), (by_second, [False, True])):
        masks = baseline_masks(features, labels, count=1, seed=1)
        for name in ("chi2", "mutual_info", "l1_logistic"):
            assert masks[name].mask.tolist() == expected


def test_equal_count_mask_scores_on_the_inner_holdout() -> None:
    labels = np.array([0, 1, 2] * 6)
    groups = np.array([f"p{index}" for index in range(18)])
    features = np.zeros((18, 10))
    features[:, 0] = labels
    evaluator = FitnessEvaluator(features, labels, groups, seed=5, n_splits=2)
    train = evaluator.train_index_
    masks = baseline_masks(features[train], labels[train], count=1, seed=5)
    scored = evaluator.evaluate(masks["chi2"].mask)
    assert evaluator.train_groups_.isdisjoint(evaluator.holdout_groups_)
    assert scored.feasible is True
    assert scored.selected == 1
    assert scored.macro_f1 == 1.0


def test_count_outside_the_matrix_is_rejected() -> None:
    features, labels = _labeled_matrix()
    try:
        baseline_masks(features, labels, count=0, seed=0)
    except ValueError as error:
        assert "count" in str(error)
    else:
        raise AssertionError("count of 0 should fail")
    try:
        baseline_masks(features, labels, count=6, seed=0)
    except ValueError as error:
        assert "count" in str(error)
    else:
        raise AssertionError("count above the width should fail")
