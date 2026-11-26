"""A fixed ranking has Friedman statistic 8 and a hand-scaled Nemenyi p-value."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import chi2, studentized_range

from rexerr.eval.nemenyi import friedman_nemenyi


def _strict_ranking() -> np.ndarray:
    return np.array(
        [
            [0.9, 0.5, 0.1],
            [0.8, 0.4, 0.1],
            [0.7, 0.3, 0.1],
            [0.6, 0.2, 0.1],
        ]
    )


def test_strict_order_matches_the_hand_friedman_statistic() -> None:
    result = friedman_nemenyi(_strict_ranking(), ("A", "B", "C"))
    assert result.descriptive is True
    assert result.n_blocks == 4
    assert result.average_ranks == pytest.approx((3.0, 2.0, 1.0))
    assert result.statistic == pytest.approx(8.0)
    assert result.p_value == pytest.approx(chi2.sf(8, 2))
    standard_error = math.sqrt(3 * 4 / (6 * 4))
    q_ac = abs(3 - 1) / standard_error
    assert result.nemenyi_p[0, 2] == pytest.approx(
        studentized_range.sf(q_ac * math.sqrt(2), 3, np.inf)
    )
    assert result.nemenyi_p[0, 2] < result.nemenyi_p[0, 1]
    assert result.nemenyi_p[0, 2] == pytest.approx(result.nemenyi_p[2, 0])
    assert result.nemenyi_p[0, 0] == pytest.approx(1.0)
    assert result.nemenyi_p.flags.writeable is False


def test_ties_use_the_midpoint_rank() -> None:
    scores = np.array(
        [
            [0.5, 0.5, 0.1],
            [0.9, 0.2, 0.1],
        ]
    )
    result = friedman_nemenyi(scores, ("A", "B", "C"))
    assert result.average_ranks == pytest.approx((2.75, 2.25, 1.0))


def test_too_few_classifiers_are_rejected() -> None:
    with pytest.raises(ValueError, match="at least 3"):
        friedman_nemenyi([[0.2, 0.1], [0.3, 0.2]], ("A", "B"))
    with pytest.raises(ValueError, match="same length"):
        friedman_nemenyi(_strict_ranking(), ("A", "B"))
