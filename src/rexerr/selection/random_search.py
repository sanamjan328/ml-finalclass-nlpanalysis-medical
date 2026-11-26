"""Equal-budget random search. Each mask draws bits with probability 0.05.

The first ``n_agents`` masks are the paired initial population of BPSO and GWO
when the seed matches. The kept mask is the one with the lowest fitness.
"""

from __future__ import annotations

import time

import numpy as np

from rexerr.selection.search import BestSoFar, finish_search
from rexerr.selection.transfer import initial_masks


def run_random_search(
    evaluator,
    *,
    n_features: int,
    seed: int,
    n_evaluations: int = 600,
    n_agents: int = 20,
    bit_probability: float = 0.05,
):
    """Score ``n_evaluations`` independent masks and keep the best one."""
    if n_evaluations < 1 or n_agents < 1 or n_features < 1:
        raise ValueError("n_evaluations, n_agents, and n_features must be at least 1")
    rng = np.random.default_rng(seed)
    best = BestSoFar()
    started = time.perf_counter()
    evaluated = 0
    while evaluated < n_evaluations:
        batch = min(n_agents, n_evaluations - evaluated)
        masks = initial_masks(rng, batch, n_features, bit_probability)
        for mask in masks:
            result = evaluator.evaluate(mask)
            best.consider(result, mask)
            evaluated += 1
        best.end_iteration()
    elapsed = time.perf_counter() - started
    return finish_search(
        "random_search",
        seed,
        best,
        n_evaluations=evaluated,
        n_iterations=len(best.curve),
        elapsed_seconds=elapsed,
    )
