"""McNemar on a hand-counted table, then Holm across two pairs."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import binom, chi2

from rexerr.eval.mcnemar import compare_mcnemar, mcnemar_predictions


def _known_predictions():
    """12 sentences. The right model alone is correct on 8, the left alone on 2."""
    truth = np.ones(12, dtype=int)
    left = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1])
    right = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1])
    return truth, left, right


def test_continuity_corrected_statistic_matches_the_hand_count() -> None:
    truth, left, right = _known_predictions()
    result = mcnemar_predictions(truth, left, right)
    assert (result.both_correct, result.left_only, result.right_only, result.both_wrong) == (2, 2, 8, 0)
    assert result.statistic == pytest.approx((abs(2 - 8) - 1) ** 2 / 10)
    assert result.p_value == pytest.approx(chi2.sf(2.5, 1))
    uncorrected = mcnemar_predictions(truth, left, right, correction=False)
    assert uncorrected.statistic == pytest.approx((abs(2 - 8) ** 2) / 10)
    exact = mcnemar_predictions(truth, left, right, exact=True)
    assert exact.statistic == pytest.approx(2)
    assert exact.p_value == pytest.approx(min(1.0, 2 * binom.cdf(2, 10, 0.5)))


def test_identical_predictions_and_unequal_lengths_are_rejected() -> None:
    truth, left, right = _known_predictions()
    with pytest.raises(ValueError, match="disagree"):
        mcnemar_predictions(truth, left, left)
    with pytest.raises(ValueError, match="same length"):
        mcnemar_predictions(truth, left, right[:-1])


def test_holm_adjusts_two_mcnemar_pairs_together() -> None:
    truth, left, right = _known_predictions()
    other = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0])
    family = compare_mcnemar(
        truth,
        {"left": left, "right": right, "other": other},
        (("left", "right"), ("left", "other")),
    )
    assert [item.p_holm <= 0.05 for item in family] == [False, False]
    assert family[0].mcnemar.statistic == pytest.approx(2.5)
    assert family[1].mcnemar.left_only == 1
    assert family[1].mcnemar.right_only == 8
    assert family[1].p_holm >= family[1].mcnemar.p_value
