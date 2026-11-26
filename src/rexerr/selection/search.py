"""Result shared by BPSO, binary GWO, and random search."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SearchResult:
    """One seeded run. ``fitness_curve`` is the best score at the end of each iteration."""

    method: str
    seed: int
    best_fitness: float
    best_macro_f1: float | None
    best_mask: np.ndarray
    selected: int
    selected_fraction: float
    feasible: bool
    search_failure: bool
    n_evaluations: int
    n_iterations: int
    fitness_curve: tuple[float, ...]
    elapsed_seconds: float


class BestSoFar:
    """Lowest fitness wins. An equal score keeps the earlier mask."""

    def __init__(self) -> None:
        self.fitness = math.inf
        self.mask: np.ndarray | None = None
        self.macro_f1: float | None = None
        self.feasible = False
        self.curve: list[float] = []

    def consider(self, result, mask) -> None:
        if result.fitness < self.fitness:
            self.fitness = float(result.fitness)
            chosen = np.array(mask, dtype=bool, copy=True)
            chosen.setflags(write=False)
            self.mask = chosen
            self.macro_f1 = result.macro_f1
            self.feasible = bool(result.feasible)

    def end_iteration(self) -> None:
        self.curve.append(self.fitness)


def finish_search(
    method: str,
    seed: int,
    best: BestSoFar,
    *,
    n_evaluations: int,
    n_iterations: int,
    elapsed_seconds: float,
) -> SearchResult:
    """Pack the best mask into the run record."""
    if best.mask is None:
        raise RuntimeError(f"{method} evaluated no masks")
    selected = int(best.mask.sum())
    width = int(best.mask.size)
    return SearchResult(
        method=method,
        seed=int(seed),
        best_fitness=float(best.fitness),
        best_macro_f1=best.macro_f1,
        best_mask=best.mask,
        selected=selected,
        selected_fraction=selected / width,
        feasible=best.feasible,
        search_failure=not best.feasible,
        n_evaluations=int(n_evaluations),
        n_iterations=int(n_iterations),
        fitness_curve=tuple(best.curve),
        elapsed_seconds=float(elapsed_seconds),
    )
