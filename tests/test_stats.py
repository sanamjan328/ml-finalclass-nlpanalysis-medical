"""Wilcoxon effect sizes follow Z / sqrt(n), and Holm keeps the family monotone."""

from __future__ import annotations

import numpy as np
import pytest

from rexerr.eval.stats_tests import compare_paired_seeds, holm, wilcoxon_signed_rank


def test_positive_ranks_match_the_normal_approximation() -> None:
    result = wilcoxon_signed_rank([1, 2, 3, 4], [0, 0, 0, 0])
    sigma = np.sqrt(7.5)
    z = 5 / sigma
    assert result.n == 4
    assert result.n_zeros == 0
    assert result.statistic == 10
    assert result.z == pytest.approx(z)
    assert result.effect_r == pytest.approx(z / np.sqrt(4))
    assert result.p_value == pytest.approx(0.125)


def test_mixed_signs_zero_differences_and_ties() -> None:
    mixed = wilcoxon_signed_rank([3, -1, 4, -2], [0, 0, 0, 0])
    assert mixed.statistic == 7
    assert mixed.z == pytest.approx(2 / np.sqrt(7.5))
    assert mixed.p_value == pytest.approx(0.625)

    dropped = wilcoxon_signed_rank([1, -2, 0, 3])
    assert dropped.n == 3
    assert dropped.n_zeros == 1
    assert dropped.statistic == 4
    assert dropped.z == pytest.approx(1 / np.sqrt(3.5))
    assert dropped.p_value == pytest.approx(0.75)

    tied = wilcoxon_signed_rank([5, 1, 1, -2])
    assert tied.statistic == 7
    assert tied.z == pytest.approx(2 / np.sqrt(7.375))


def test_two_pairs_have_exact_p_value_one_half() -> None:
    result = wilcoxon_signed_rank([0.9, 0.8], [0.1, 0.2])
    assert result.n == 2
    assert result.p_value == pytest.approx(0.5)


def test_holm_adjusts_the_sorted_p_values() -> None:
    adjusted = holm([0.04, 0.01, 0.03])
    assert adjusted == pytest.approx([0.06, 0.03, 0.06])
    assert holm([0.2]) == pytest.approx([0.2])


def test_three_method_family_uses_one_holm_correction() -> None:
    scores = {
        "bpso": [5, 7, 9, 11],
        "gwo": [1, 2, 3, 4],
        "random_search": [0, 0, 0, 0],
    }
    comparisons = compare_paired_seeds(scores, alpha=0.05)
    assert [item.p_holm for item in comparisons] == pytest.approx([0.375, 0.375, 0.375])
    assert all(item.reject is False for item in comparisons)
    assert all(item.wilcoxon.p_value == pytest.approx(0.125) for item in comparisons)


def test_all_zero_differences_are_rejected() -> None:
    with pytest.raises(ValueError, match="non-zero"):
        wilcoxon_signed_rank([1, 1, 1], [1, 1, 1])
