"""Friedman test and Nemenyi pairwise p-values.

Rows are blocks, such as folds, and columns are classifiers. A larger average
rank is a higher score. The result is descriptive: it records the statistic
and the pairwise p-values and does not mark a comparison as a confirmed win.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import friedmanchisquare, rankdata
from scikit_posthocs import posthoc_nemenyi_friedman


@dataclass(frozen=True)
class FriedmanNemenyi:
    """Average ranks, the Friedman statistic, and a symmetric Nemenyi table."""

    names: tuple[str, ...]
    n_blocks: int
    average_ranks: tuple[float, ...]
    statistic: float
    p_value: float
    nemenyi_p: np.ndarray
    descriptive: bool = True


def friedman_nemenyi(scores, names) -> FriedmanNemenyi:
    """Rank classifiers within each block, then run Friedman and Nemenyi."""
    matrix = np.asarray(scores, dtype=float)
    labels = tuple(str(name) for name in names)
    if matrix.ndim != 2:
        raise ValueError("scores must be a matrix of blocks by classifiers")
    n_blocks, n_classifiers = matrix.shape
    if n_classifiers < 3:
        raise ValueError("Friedman needs at least 3 classifiers")
    if n_blocks < 2:
        raise ValueError("Friedman needs at least 2 blocks")
    if len(labels) != n_classifiers:
        raise ValueError("names and columns must have the same length")
    if not np.isfinite(matrix).all():
        raise ValueError("scores must be finite")
    average = rankdata(matrix, axis=1, method="average").mean(axis=0)
    statistic, p_value = friedmanchisquare(*matrix.T)
    nemenyi = np.asarray(posthoc_nemenyi_friedman(matrix), dtype=float)
    nemenyi = np.array(nemenyi, dtype=float, copy=True)
    nemenyi.setflags(write=False)
    return FriedmanNemenyi(
        names=labels,
        n_blocks=n_blocks,
        average_ranks=tuple(float(rank) for rank in average),
        statistic=float(statistic),
        p_value=float(p_value),
        nemenyi_p=nemenyi,
        descriptive=True,
    )
