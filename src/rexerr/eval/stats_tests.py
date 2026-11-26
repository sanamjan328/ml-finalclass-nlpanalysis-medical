"""Wilcoxon signed-rank tests for paired seeds, with Holm adjustment.

The effect size is ``r = Z / sqrt(n)``. ``Z`` is the normal approximation of the
positive rank sum, without a continuity correction. ``n`` counts pairs whose
difference is not zero. A positive ``r`` means the first series is larger.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata, wilcoxon

RQ2_PAIRS = (
    ("bpso", "gwo"),
    ("bpso", "random_search"),
    ("gwo", "random_search"),
)


@dataclass(frozen=True)
class WilcoxonResult:
    """One paired comparison. ``statistic`` is the sum of the positive ranks."""

    n: int
    n_zeros: int
    statistic: float
    z: float
    effect_r: float
    p_value: float


@dataclass(frozen=True)
class PairedComparison:
    """A Wilcoxon result after Holm adjustment inside its family."""

    left: str
    right: str
    wilcoxon: WilcoxonResult
    p_holm: float
    reject: bool


def holm(p_values) -> np.ndarray:
    """Holm adjusted p-values, in the same order as ``p_values``."""
    raw = np.asarray(p_values, dtype=float)
    if raw.ndim != 1 or raw.size == 0:
        raise ValueError("Holm adjustment needs a one-dimensional list of p-values")
    if np.isnan(raw).any() or (raw < 0).any() or (raw > 1).any():
        raise ValueError("p-values must lie between 0 and 1")
    order = np.argsort(raw, kind="stable")
    adjusted = np.empty(raw.size, dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (raw.size - rank) * raw[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def wilcoxon_signed_rank(left, right=None) -> WilcoxonResult:
    """Signed-rank test of paired values. Differences are ``left - right``."""
    differences = _differences(left, right)
    statistic, n, n_zeros = _positive_rank_sum(differences)
    z = _z_statistic(differences[differences != 0], statistic, n)
    p_value = float(
        wilcoxon(
            differences,
            zero_method="wilcox",
            correction=False,
            alternative="two-sided",
            method="auto",
        ).pvalue
    )
    return WilcoxonResult(
        n=n,
        n_zeros=n_zeros,
        statistic=statistic,
        z=z,
        effect_r=z / np.sqrt(n),
        p_value=p_value,
    )


def compare_paired_seeds(
    scores: dict[str, np.ndarray],
    pairs: tuple[tuple[str, str], ...] = RQ2_PAIRS,
    alpha: float = 0.05,
) -> tuple[PairedComparison, ...]:
    """Wilcoxon tests for each pair, then one Holm correction across those tests."""
    if not 0 < alpha <= 1:
        raise ValueError("alpha must lie in (0, 1]")
    tested = [
        wilcoxon_signed_rank(scores[left], scores[right])
        for left, right in pairs
    ]
    adjusted = holm([result.p_value for result in tested])
    return tuple(
        PairedComparison(
            left=left,
            right=right,
            wilcoxon=result,
            p_holm=float(p_adj),
            reject=bool(p_adj <= alpha),
        )
        for (left, right), result, p_adj in zip(pairs, tested, adjusted)
    )


def _differences(left, right) -> np.ndarray:
    values = np.asarray(left, dtype=float)
    if right is not None:
        other = np.asarray(right, dtype=float)
        if values.shape != other.shape or values.ndim != 1:
            raise ValueError("paired series must be one-dimensional and the same length")
        values = values - other
    if values.ndim != 1 or values.size == 0:
        raise ValueError("Wilcoxon needs a one-dimensional series of differences")
    if np.isnan(values).any():
        raise ValueError("paired differences cannot contain NaN")
    return values


def _positive_rank_sum(differences: np.ndarray) -> tuple[float, int, int]:
    nonzero = differences[differences != 0]
    n_zeros = int(differences.size - nonzero.size)
    n = int(nonzero.size)
    if n == 0:
        raise ValueError("Wilcoxon needs at least one non-zero paired difference")
    ranks = rankdata(np.abs(nonzero), method="average")
    return float(ranks[nonzero > 0].sum()), n, n_zeros


def _z_statistic(nonzero: np.ndarray, statistic: float, n: int) -> float:
    mean = n * (n + 1) / 4
    variance = n * (n + 1) * (2 * n + 1) / 24
    _, counts = np.unique(np.abs(nonzero), return_counts=True)
    tie_counts = counts[counts > 1]
    if tie_counts.size:
        variance -= float(np.sum(tie_counts**3 - tie_counts) / 48)
    if variance <= 0:
        return 0.0
    return float((statistic - mean) / np.sqrt(variance))
