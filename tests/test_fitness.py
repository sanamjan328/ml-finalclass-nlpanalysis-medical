"""Fitness follows the written formula, and the 10% limit never fits an SVM."""

from __future__ import annotations

import numpy as np

from rexerr.config import load_rq2
from rexerr.selection.fitness import (
    FitnessEvaluator,
    fitness_value,
    mask_hash,
    maximum_selected,
)


def test_ten_percent_boundary_and_the_formula() -> None:
    assert maximum_selected(2000, 0.10) == 200
    perfect, feasible = fitness_value(1.0, selected=200, k=2000)
    assert feasible is True
    assert perfect == 0.01 * (200 / 2000)
    over, feasible = fitness_value(1.0, selected=201, k=2000)
    assert feasible is False
    assert over == 2.0
    empty, feasible = fitness_value(0.5, selected=0, k=2000)
    assert feasible is False
    assert empty == 2.0
    mixed, feasible = fitness_value(0.25, selected=100, k=2000)
    assert feasible is True
    assert mixed == 0.99 * (1 - 0.25) + 0.01 * (100 / 2000)


def test_boolean_and_integer_masks_share_a_hash() -> None:
    assert mask_hash(np.array([True, False, True])) == mask_hash(np.array([1, 0, 1]))


def test_evaluator_fits_only_feasible_masks_and_caches_repeats() -> None:
    labels = np.array([0, 1, 2] * 6)
    groups = np.array([f"p{index}" for index in range(18)])
    features = np.zeros((18, 10))
    features[:, 0] = labels
    evaluator = FitnessEvaluator(
        features,
        labels,
        groups,
        seed=5,
        n_splits=2,
    )
    assert evaluator.train_groups_.isdisjoint(evaluator.holdout_groups_)
    assert evaluator.train_groups_ | evaluator.holdout_groups_ == set(groups.tolist())
    assert evaluator.maximum_selected_ == 1

    too_wide = np.zeros(10, dtype=bool)
    too_wide[:2] = True
    blocked = evaluator.evaluate(too_wide)
    assert blocked.feasible is False
    assert blocked.fitness == 2.0
    assert blocked.macro_f1 is None
    assert evaluator.n_fits_ == 0

    useful = np.zeros(10, dtype=bool)
    useful[0] = True
    scored = evaluator.evaluate(useful)
    assert scored.feasible is True
    assert scored.cached is False
    assert scored.macro_f1 == 1.0
    assert scored.fitness == 0.01 * (1 / 10)
    assert evaluator.n_fits_ == 1

    repeated = evaluator.evaluate(np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0]))
    assert repeated.cached is True
    assert repeated.fitness == scored.fitness
    assert repeated.mask_hash == scored.mask_hash
    assert evaluator.n_fits_ == 1

    empty = evaluator.evaluate(np.zeros(10, dtype=bool))
    assert empty.feasible is False
    assert empty.fitness == 2.0
    assert evaluator.n_fits_ == 1


def test_config_weights_and_mask_length() -> None:
    rq2 = load_rq2()
    labels = np.array([0, 1, 2] * 6)
    groups = np.array([f"p{index}" for index in range(18)])
    features = np.zeros((18, 10))
    features[:, 0] = labels
    evaluator = FitnessEvaluator.from_rq2(features, labels, groups, rq2, seed=1, n_splits=2)
    assert evaluator.macro_f1_weight_ == 0.99
    assert evaluator.sparsity_weight_ == 0.01
    assert evaluator.infeasible_value_ == 2.0
    assert evaluator.max_feature_fraction_ == 0.10
    try:
        evaluator.evaluate(np.ones(3, dtype=bool))
    except ValueError as error:
        assert "length" in str(error)
    else:
        raise AssertionError("a short mask should fail")


def test_holdout_score_ignores_the_size_limit() -> None:
    labels = np.array([0, 1, 2] * 6)
    groups = np.array([f"p{index}" for index in range(18)])
    features = np.zeros((18, 10))
    features[:, 0] = labels
    evaluator = FitnessEvaluator(features, labels, groups, seed=5, n_splits=2)
    blocked = evaluator.evaluate(np.ones(10, dtype=bool))
    assert blocked.fitness == 2.0
    assert blocked.macro_f1 is None
    assert evaluator.n_fits_ == 0
    assert evaluator.holdout_macro_f1(np.ones(10, dtype=bool)) == 1.0
    assert evaluator.n_fits_ == 0
