"""Each search spends 600 evaluations, and an oversized mask scores 2."""

from __future__ import annotations

import numpy as np

from rexerr.config import load_rq2
from rexerr.selection.bpso import run_bpso
from rexerr.selection.fitness import FitnessEvaluator, FitnessResult, mask_hash
from rexerr.selection.gwo import run_gwo
from rexerr.selection.random_search import run_random_search
from rexerr.selection.transfer import shifted_sigmoid


class CountingEvaluator:
    """Stand-in scorer. Oversized and empty masks score 2, and every call is counted."""

    def __init__(self, k: int, fraction: float = 0.10):
        self.k_ = k
        self.maximum = int(np.floor(fraction * k + 1e-9))
        self.calls = 0
        self.masks: list[np.ndarray] = []

    def evaluate(self, mask) -> FitnessResult:
        chosen = np.asarray(mask, dtype=bool)
        self.calls += 1
        self.masks.append(chosen.copy())
        selected = int(chosen.sum())
        if selected == 0 or selected > self.maximum:
            return FitnessResult(2.0, None, selected, False, False, mask_hash(chosen))
        score = 1.0 - (selected / self.k_)
        fitness = 0.99 * (1.0 - score) + 0.01 * (selected / self.k_)
        return FitnessResult(fitness, score, selected, True, False, mask_hash(chosen))


def _tiny_frame():
    labels = np.array([0, 1, 2] * 6)
    groups = np.array([f"p{index}" for index in range(18)])
    features = np.zeros((18, 10))
    features[:, 0] = labels
    return features, labels, groups


def test_zero_step_maps_to_the_five_percent_prior() -> None:
    assert np.isclose(shifted_sigmoid(0.0, prior=0.05), 0.05)
    assert np.allclose(shifted_sigmoid(np.zeros(3), prior=0.05), 0.05)
    assert shifted_sigmoid(1.0) > 0.05
    assert shifted_sigmoid(-1.0) < 0.05


def test_each_method_evaluates_600_masks() -> None:
    rq2 = load_rq2()
    assert rq2.n_agents * rq2.n_iterations == rq2.n_evaluations == 600
    k = 40
    seed = 6601
    runs = (
        (run_bpso, {"n_agents": rq2.n_agents, "n_iterations": rq2.n_iterations}),
        (run_gwo, {"n_agents": rq2.n_agents, "n_iterations": rq2.n_iterations}),
        (
            run_random_search,
            {"n_agents": rq2.n_agents, "n_evaluations": rq2.n_evaluations},
        ),
    )
    for runner, kwargs in runs:
        evaluator = CountingEvaluator(k)
        result = runner(
            evaluator,
            n_features=k,
            seed=seed,
            bit_probability=float(rq2.initialization["bit_probability"]),
            **kwargs,
        )
        assert evaluator.calls == 600
        assert result.n_evaluations == 600
        assert len(result.fitness_curve) == 30
        assert result.fitness_curve[-1] == result.best_fitness
        assert all(left >= right for left, right in zip(result.fitness_curve, result.fitness_curve[1:]))
        assert result.feasible is True
        assert result.search_failure is False
        assert result.best_fitness < 2


def test_same_seed_shares_the_initial_population() -> None:
    k = 25
    seed = 6601
    evaluators = [CountingEvaluator(k) for _ in range(3)]
    run_bpso(evaluators[0], n_features=k, seed=seed, n_agents=20, n_iterations=2)
    run_gwo(evaluators[1], n_features=k, seed=seed, n_agents=20, n_iterations=2)
    run_random_search(
        evaluators[2],
        n_features=k,
        seed=seed,
        n_agents=20,
        n_evaluations=40,
    )
    for index in range(20):
        assert np.array_equal(evaluators[0].masks[index], evaluators[1].masks[index])
        assert np.array_equal(evaluators[0].masks[index], evaluators[2].masks[index])


def test_oversized_masks_score_two_and_do_not_fit() -> None:
    features, labels, groups = _tiny_frame()
    evaluator = FitnessEvaluator(features, labels, groups, seed=3, n_splits=2)
    bpso = run_bpso(
        evaluator,
        n_features=10,
        seed=3,
        n_agents=20,
        n_iterations=1,
        bit_probability=1.0,
    )
    gwo = run_gwo(
        evaluator,
        n_features=10,
        seed=4,
        n_agents=20,
        n_iterations=1,
        bit_probability=1.0,
    )
    random_run = run_random_search(
        evaluator,
        n_features=10,
        seed=5,
        n_agents=20,
        n_evaluations=20,
        bit_probability=1.0,
    )
    assert evaluator.n_fits_ == 0
    assert evaluator.n_infeasible_ == 60
    for result in (bpso, gwo, random_run):
        assert result.n_evaluations == 20
        assert result.best_fitness == 2.0
        assert result.feasible is False
        assert result.search_failure is True
        assert result.selected == 10


def test_gwo_requires_three_wolves() -> None:
    try:
        run_gwo(CountingEvaluator(5), n_features=5, seed=0, n_agents=2, n_iterations=1)
    except ValueError as error:
        assert "3" in str(error)
    else:
        raise AssertionError("two wolves should fail")
