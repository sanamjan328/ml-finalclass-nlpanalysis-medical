"""McNemar's test for two classifiers on the same sentences.

The table counts whether each model is correct. Only the two discordant
cells enter the test: the left model is right and the right model is wrong,
or the reverse. The default is the chi-square statistic with a continuity
correction. The exact option doubles the lower binomial tail and caps it at 1.
Pass the returned p-values to ``holm`` when several pairs are tested together.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from statsmodels.stats.contingency_tables import mcnemar

from rexerr.eval.stats_tests import holm


@dataclass(frozen=True)
class McNemarResult:
    """Correctness counts and the McNemar statistic for one pair of models."""

    both_correct: int
    left_only: int
    right_only: int
    both_wrong: int
    statistic: float
    p_value: float
    exact: bool
    correction: bool


@dataclass(frozen=True)
class McNemarComparison:
    """One pair after Holm adjustment across the family."""

    left: str
    right: str
    mcnemar: McNemarResult
    p_holm: float
    reject: bool


def mcnemar_predictions(
    y_true,
    left,
    right,
    *,
    exact: bool = False,
    correction: bool = True,
) -> McNemarResult:
    """Test whether the two models have the same number of correct sentences."""
    truth = np.asarray(y_true)
    left_pred = np.asarray(left)
    right_pred = np.asarray(right)
    if len(truth) == 0 or len(truth) != len(left_pred) or len(truth) != len(right_pred):
        raise ValueError("y_true, left, and right must have the same length")
    left_ok = left_pred == truth
    right_ok = right_pred == truth
    both_correct = int(np.count_nonzero(left_ok & right_ok))
    left_only = int(np.count_nonzero(left_ok & ~right_ok))
    right_only = int(np.count_nonzero(~left_ok & right_ok))
    both_wrong = int(np.count_nonzero(~left_ok & ~right_ok))
    if left_only + right_only == 0:
        raise ValueError("McNemar needs at least one sentence where the models disagree")
    table = [[both_correct, left_only], [right_only, both_wrong]]
    result = mcnemar(table, exact=exact, correction=correction)
    return McNemarResult(
        both_correct=both_correct,
        left_only=left_only,
        right_only=right_only,
        both_wrong=both_wrong,
        statistic=float(result.statistic),
        p_value=float(result.pvalue),
        exact=exact,
        correction=correction,
    )


def compare_mcnemar(
    y_true,
    predictions: dict,
    pairs: tuple[tuple[str, str], ...],
    *,
    alpha: float = 0.05,
    exact: bool = False,
    correction: bool = True,
) -> list[McNemarComparison]:
    """McNemar for each named pair, then one Holm adjustment for the family."""
    if not pairs:
        raise ValueError("McNemar needs at least one pair")
    results = [
        mcnemar_predictions(
            y_true,
            predictions[left],
            predictions[right],
            exact=exact,
            correction=correction,
        )
        for left, right in pairs
    ]
    adjusted = holm([item.p_value for item in results])
    return [
        McNemarComparison(
            left=left,
            right=right,
            mcnemar=result,
            p_holm=float(adjusted[index]),
            reject=bool(adjusted[index] <= alpha),
        )
        for index, ((left, right), result) in enumerate(zip(pairs, results))
    ]
