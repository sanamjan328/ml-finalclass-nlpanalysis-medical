"""Patient bootstrap. A draw keeps every sentence that belongs to a chosen patient."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def patient_row_lists(groups: np.ndarray) -> list[np.ndarray]:
    """Row positions of each patient, in first-seen order."""
    buckets: dict[str, list[int]] = {}
    for index, patient in enumerate(groups):
        buckets.setdefault(str(patient), []).append(index)
    return [np.asarray(rows, dtype=np.int64) for rows in buckets.values()]


def draw_patient_rows(patient_rows: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    """One bootstrap sample. Patients are drawn with replacement."""
    chosen = rng.integers(0, len(patient_rows), size=len(patient_rows))
    return np.concatenate([patient_rows[index] for index in chosen])


def paired_patient_bootstrap(
    groups: np.ndarray,
    statistic: Callable[[np.ndarray], float | None],
    *,
    n_resamples: int,
    seed: int,
    confidence: float = 0.95,
) -> dict[str, float | int | str | None]:
    """Percentile interval for a statistic of paired row indices.

    ``statistic`` receives positional indices into the original arrays. Return
    ``None`` to skip a draw that has no eligible rows. The point estimate uses
    each original row once.
    """
    if n_resamples < 1:
        raise ValueError("n_resamples must be at least 1")
    patient_rows = patient_row_lists(np.asarray(groups))
    point = statistic(np.arange(len(groups)))
    rng = np.random.default_rng(seed)
    draws: list[float] = []
    for _ in range(n_resamples):
        value = statistic(draw_patient_rows(patient_rows, rng))
        if value is not None:
            draws.append(float(value))
    samples = np.asarray(draws, dtype=float)
    alpha = (1.0 - confidence) / 2.0
    ci_low = None if len(samples) == 0 else float(np.quantile(samples, alpha))
    ci_high = None if len(samples) == 0 else float(np.quantile(samples, 1.0 - alpha))
    return {
        "point": None if point is None else float(point),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "n_resamples": n_resamples,
        "n_used": int(len(samples)),
        "method": "percentile",
    }
