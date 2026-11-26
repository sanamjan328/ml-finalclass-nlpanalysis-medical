"""LightGBM gain importance, ranked by total split gain."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.utils.validation import check_is_fitted


@dataclass(frozen=True)
class GainImportance:
    """One feature's total split gain. Rank 1 is the largest gain."""

    feature: str
    gain: float
    rank: int
    share: float


def gain_importance(estimator, feature_names) -> list[GainImportance]:
    """Rank every feature by LightGBM gain. Ties keep the earlier name.

    Shares sum to 1 when any feature was used. A feature the trees never
    split on stays in the list with gain 0.
    """
    check_is_fitted(estimator, "booster_")
    gains = np.asarray(
        estimator.booster_.feature_importance(importance_type="gain"),
        dtype=float,
    )
    names = [str(name) for name in feature_names]
    if len(names) != len(gains):
        raise ValueError("feature names and gain values must have the same length")
    total = float(gains.sum())
    order = np.argsort(-gains, kind="stable")
    rows: list[GainImportance] = []
    for rank, index in enumerate(order, start=1):
        gain = float(gains[index])
        rows.append(
            GainImportance(
                feature=names[int(index)],
                gain=gain,
                rank=rank,
                share=0.0 if total == 0 else gain / total,
            )
        )
    return rows
