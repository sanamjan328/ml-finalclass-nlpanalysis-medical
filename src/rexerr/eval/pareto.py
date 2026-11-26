"""Pareto front of macro-F1 against inference time.

A point dominates another when its macro-F1 is at least as high and its
inference time is at most as long, with one of those comparisons strict.
The front is the set of points that no other point dominates, ordered from
the fastest to the slowest.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CostPoint:
    """One classifier's macro-F1 and inference cost."""

    name: str
    macro_f1: float
    inference_ms_per_thousand: float


def dominates(left: CostPoint, right: CostPoint) -> bool:
    """True when ``left`` is better than ``right`` on both objectives."""
    as_good_f1 = left.macro_f1 >= right.macro_f1
    as_fast = left.inference_ms_per_thousand <= right.inference_ms_per_thousand
    strictly_better = (
        left.macro_f1 > right.macro_f1
        or left.inference_ms_per_thousand < right.inference_ms_per_thousand
    )
    return as_good_f1 and as_fast and strictly_better


def pareto_front(points) -> tuple[CostPoint, ...]:
    """Non-dominated points, fastest first."""
    items = tuple(points)
    for point in items:
        _check(point)
    front = [
        candidate
        for candidate in items
        if not any(dominates(other, candidate) for other in items if other is not candidate)
    ]
    return tuple(sorted(front, key=lambda point: (point.inference_ms_per_thousand, -point.macro_f1, point.name)))


def _check(point: CostPoint) -> None:
    if not isinstance(point, CostPoint):
        raise TypeError("Pareto points must be CostPoint values")
    if not 0 <= point.macro_f1 <= 1:
        raise ValueError("macro-F1 must be between 0 and 1")
    if point.inference_ms_per_thousand < 0:
        raise ValueError("inference time cannot be negative")
