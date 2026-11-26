"""Binary grey wolf optimizer. The initial population is iteration 1 of the budget.

The pack step follows Mirjalili's update toward alpha, beta, and delta.
Each bit of the next mask is on with probability ``T(step)``, the same
shifted sigmoid BPSO uses for velocity.
"""

from __future__ import annotations

import time

import numpy as np

from rexerr.selection.search import BestSoFar, finish_search
from rexerr.selection.transfer import bernoulli_mask, initial_masks

A_START = 2.0


def run_gwo(
    evaluator,
    *,
    n_features: int,
    seed: int,
    n_agents: int = 20,
    n_iterations: int = 30,
    bit_probability: float = 0.05,
):
    """Run one seeded binary GWO search. Evaluations equal ``n_agents × n_iterations``."""
    if n_agents < 3:
        raise ValueError("Binary GWO needs at least 3 wolves")
    if n_iterations < 1 or n_features < 1:
        raise ValueError("n_iterations and n_features must be at least 1")
    rng = np.random.default_rng(seed)
    population = initial_masks(rng, n_agents, n_features, bit_probability)
    best = BestSoFar()
    started = time.perf_counter()
    for iteration in range(n_iterations):
        fitness = np.empty(n_agents, dtype=float)
        for index in range(n_agents):
            result = evaluator.evaluate(population[index])
            fitness[index] = result.fitness
            best.consider(result, population[index])
        best.end_iteration()
        if iteration + 1 == n_iterations:
            break
        order = np.argsort(fitness, kind="stable")
        leaders = [population[int(order[rank])].astype(float) for rank in range(3)]
        # a moves from 2 toward 0 across the movement steps.
        coefficient = A_START * (1.0 - (iteration + 1) / n_iterations)
        step = _pack_step(population.astype(float), leaders, coefficient, rng)
        population = bernoulli_mask(step, rng, bit_probability)
    elapsed = time.perf_counter() - started
    return finish_search(
        "gwo",
        seed,
        best,
        n_evaluations=n_agents * n_iterations,
        n_iterations=n_iterations,
        elapsed_seconds=elapsed,
    )


def _pack_step(position, leaders, coefficient, rng):
    """Average of the steps toward alpha, beta, and delta."""
    accumulated = np.zeros_like(position, dtype=float)
    for leader in leaders:
        control_a = 2 * coefficient * rng.random(position.shape) - coefficient
        control_c = 2 * rng.random(position.shape)
        distance = np.abs(control_c * leader - position)
        accumulated += leader - control_a * distance
    return accumulated / 3.0
