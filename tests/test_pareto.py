"""The front keeps points that are not worse in both accuracy and speed."""

from __future__ import annotations

import pytest

from rexerr.eval.pareto import CostPoint, dominates, pareto_front


def test_front_drops_points_that_lose_on_both_objectives() -> None:
    fast = CostPoint("linear_svc", 0.80, 10)
    accurate = CostPoint("lgbm", 0.90, 30)
    slower_same_score = CostPoint("logistic_l2", 0.90, 50)
    worse = CostPoint("complement_nb", 0.70, 40)
    front = pareto_front([worse, accurate, slower_same_score, fast])
    assert front == (fast, accurate)
    assert dominates(accurate, slower_same_score)
    assert dominates(fast, worse)
    assert dominates(accurate, worse)


def test_equal_points_both_remain_and_a_single_point_is_the_front() -> None:
    first = CostPoint("a", 0.5, 10)
    second = CostPoint("b", 0.5, 10)
    assert pareto_front([second, first]) == (first, second)
    assert pareto_front([first]) == (first,)
    assert pareto_front([]) == ()


def test_scores_outside_the_metric_range_are_rejected() -> None:
    with pytest.raises(ValueError, match="macro-F1"):
        pareto_front([CostPoint("a", 1.1, 10)])
    with pytest.raises(ValueError, match="negative"):
        pareto_front([CostPoint("a", 0.5, -1)])
