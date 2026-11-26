"""Binary particle swarm. The initial population is iteration 1 of the budget.

Velocity uses the standard inertia update. A bit is then set on with
probability ``T(velocity)``, the shifted sigmoid shared with binary GWO.
"""

from __future__ import annotations

import time

import numpy as np

from rexerr.selection.search import BestSoFar, finish_search
from rexerr.selection.transfer import bernoulli_mask, initial_masks

INERTIA = 0.7
COGNITIVE = 1.5
SOCIAL = 1.5
VELOCITY_LIMIT = 2.0


def run_bpso(
    evaluator,
    *,
    n_features: int,
    seed: int,
    n_agents: int = 20,
    n_iterations: int = 30,
    bit_probability: float = 0.05,
    inertia: float = INERTIA,
    cognitive: float = COGNITIVE,
    social: float = SOCIAL,
    velocity_limit: float = VELOCITY_LIMIT,
):
    """Run one seeded BPSO search. Evaluations equal ``n_agents × n_iterations``."""
    _check_budget(n_agents, n_iterations, n_features)
    rng = np.random.default_rng(seed)
    population = initial_masks(rng, n_agents, n_features, bit_probability)
    velocity = np.zeros((n_agents, n_features), dtype=float)
    personal_best = population.copy()
    personal_fitness = np.full(n_agents, np.inf)
    best = BestSoFar()
    started = time.perf_counter()
    for iteration in range(n_iterations):
        if iteration:
            velocity = _update_velocity(
                velocity,
                population,
                personal_best,
                best.mask,
                rng,
                inertia=inertia,
                cognitive=cognitive,
                social=social,
                velocity_limit=velocity_limit,
            )
            population = bernoulli_mask(velocity, rng, bit_probability)
        _evaluate_population(evaluator, population, personal_best, personal_fitness, best)
    elapsed = time.perf_counter() - started
    n_evaluations = n_agents * n_iterations
    return finish_search(
        "bpso",
        seed,
        best,
        n_evaluations=n_evaluations,
        n_iterations=n_iterations,
        elapsed_seconds=elapsed,
    )


def _evaluate_population(evaluator, population, personal_best, personal_fitness, best) -> None:
    for index in range(len(population)):
        result = evaluator.evaluate(population[index])
        if result.fitness < personal_fitness[index]:
            personal_fitness[index] = result.fitness
            personal_best[index] = population[index]
        best.consider(result, population[index])
    best.end_iteration()


def _update_velocity(
    velocity,
    population,
    personal_best,
    global_best,
    rng,
    *,
    inertia,
    cognitive,
    social,
    velocity_limit,
):
    current = population.astype(float)
    updated = (
        inertia * velocity
        + cognitive * rng.random(population.shape) * (personal_best.astype(float) - current)
        + social * rng.random(population.shape) * (np.asarray(global_best, dtype=float) - current)
    )
    return np.clip(updated, -velocity_limit, velocity_limit)


def _check_budget(n_agents: int, n_iterations: int, n_features: int) -> None:
    if n_agents < 1 or n_iterations < 1 or n_features < 1:
        raise ValueError("n_agents, n_iterations, and n_features must be at least 1")
