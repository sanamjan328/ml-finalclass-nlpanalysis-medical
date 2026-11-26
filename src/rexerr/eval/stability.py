"""Nogueira stability of feature masks across seeded runs.

The index compares the column-wise selection variance with the variance of
a random mask that keeps the same average number of columns. It is 1 when
the runs select the same columns, 0 when agreement matches that chance
level, and negative when agreement is lower.
"""

from __future__ import annotations

import numpy as np


def nogueira_stability(masks) -> float:
    """Stability of a ``(n_runs, n_features)`` matrix of 0/1 masks."""
    chosen = _as_masks(masks)
    n_runs, n_features = chosen.shape
    if n_runs < 2:
        raise ValueError("Nogueira stability needs at least two masks")
    mean_selected = float(chosen.sum(axis=1).mean())
    if mean_selected <= 0 or mean_selected >= n_features:
        raise ValueError("Stability is undefined when the masks are empty or full")
    variance = float(np.var(chosen, axis=0, ddof=1).mean())
    chance = (mean_selected / n_features) * (1.0 - mean_selected / n_features)
    return float(1.0 - variance / chance)


def stability_by_method(records: list[dict], methods: tuple[str, ...]) -> dict[str, dict]:
    """One Nogueira index per method, using that method's mask from each seed."""
    scores = {}
    for name in methods:
        masks = [_mask(record, name) for record in records]
        chosen = _as_masks(masks)
        in_every = int(chosen.all(axis=0).sum())
        in_any = int(chosen.any(axis=0).sum())
        scores[name] = {
            "n_runs": int(chosen.shape[0]),
            "n_features": int(chosen.shape[1]),
            "stability": nogueira_stability(chosen),
            "in_every_run": in_every,
            "in_any_run": in_any,
            "in_some_but_not_all": in_any - in_every,
            "mean_selected": float(chosen.sum(axis=1).mean()),
        }
    return scores


def _mask(record: dict, name: str):
    try:
        return record["methods"][name]["mask"]
    except KeyError as error:
        raise KeyError(f"Missing mask for method '{name}'") from error


def _as_masks(masks) -> np.ndarray:
    chosen = np.asarray(masks)
    if chosen.ndim != 2:
        raise ValueError("masks must be a 2-dimensional matrix of runs by features")
    if chosen.dtype == bool:
        return chosen.astype(float)
    numeric = np.asarray(chosen, dtype=float)
    if not np.isin(numeric, (0.0, 1.0)).all():
        raise ValueError("mask entries must be 0 or 1")
    return numeric
