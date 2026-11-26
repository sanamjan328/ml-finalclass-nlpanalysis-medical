"""Step 7: paired significance tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rexerr.eval.metrics import macro_f1
from rexerr.stage2.significance import (
    binary_f1,
    compare_to_reference,
    fast_macro_f1,
    per_type_significance,
)

RNG = np.random.default_rng(0)
N = 600
Y = RNG.integers(0, 3, size=N)
GROUPS = np.repeat(np.arange(60), 10).astype(str)


def _noisy(accuracy: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pred = Y.copy()
    flip = rng.random(N) > accuracy
    pred[flip] = (Y[flip] + rng.integers(1, 3, size=flip.sum())) % 3
    return pred


def test_fast_macro_f1_matches_sklearn():
    pred = _noisy(0.7, 1)
    assert fast_macro_f1(Y, pred) == pytest.approx(macro_f1(Y, pred))
    assert fast_macro_f1(np.array([0, 0]), np.array([0, 0])) == pytest.approx(1 / 3)


def test_binary_f1_counts_only_the_error_class():
    assert binary_f1(np.array([1, 1, 0]), np.array([1, 0, 1])) == pytest.approx(0.5)


def test_clear_gain_is_significant_and_identical_model_is_not():
    predictions = {"base": _noisy(0.6, 1), "better": _noisy(0.9, 2), "same": _noisy(0.6, 1)}
    table = compare_to_reference(Y, GROUPS, predictions, reference="base", n_resamples=200, seed=0)
    assert bool(table.loc["better", "significant"]) is True
    assert table.loc["better", "ci_low"] > 0
    assert table.loc["same", "delta_macro_f1"] == 0.0
    assert table.loc["same", "mcnemar_p"] == 1.0
    assert bool(table.loc["same", "significant"]) is False


def test_per_type_detects_a_gain_on_one_type_only():
    frame = pd.DataFrame(
        {
            "error_present": [1] * 80 + [0] * 20,
            "error_type": ["Add repetition"] * 40 + ["Add typo"] * 40 + ["Not applicable"] * 20,
            "subject_id": [f"p{i % 20}" for i in range(100)],
        }
    )
    reference = np.array([0] * 40 + [1] * 40 + [0] * 20)
    candidate = np.array([1] * 40 + [1] * 40 + [0] * 20)
    table = per_type_significance(frame, reference, candidate, n_resamples=100, seed=0)
    assert table.loc["Add repetition", "change"] == 1.0
    assert bool(table.loc["Add repetition", "significant"]) is True
    assert table.loc["Add typo", "change"] == 0.0
    assert bool(table.loc["Add typo", "significant"]) is False


def test_model_summary_rows_and_columns():
    from rexerr.stage2.significance import model_summary

    frame = pd.DataFrame({"error_present": [1, 1, 0, 2], "error_type": ["Add typo", "Add repetition", "Not applicable", "Not applicable"]})
    table = model_summary(frame, {"m": np.array([1, 0, 1, 2])})
    assert table.loc["m", "error_recall"] == 0.5
    assert table.loc["m", "false_positive_rate"] == 0.5
    assert table.loc["m", "recall: Add typo"] == 1.0
    assert np.isnan(table.loc["m", "recall: Change location"])
