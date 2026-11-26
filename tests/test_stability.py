"""The Nogueira index is 1 for identical masks and -1 for complementary masks."""

from __future__ import annotations

import numpy as np
import pytest

from rexerr.eval.stability import nogueira_stability, stability_by_method


def test_identical_masks_are_perfectly_stable() -> None:
    masks = np.array([[1, 1, 0, 0], [1, 1, 0, 0], [1, 1, 0, 0]])
    assert nogueira_stability(masks) == pytest.approx(1.0)


def test_complementary_pair_is_minus_one_and_half_overlap_is_zero() -> None:
    complementary = np.array([[1, 1, 0, 0], [0, 0, 1, 1]])
    partial = np.array([[1, 1, 0, 0], [1, 0, 1, 0]])
    assert nogueira_stability(complementary) == pytest.approx(-1.0)
    assert nogueira_stability(partial) == pytest.approx(0.0)


def test_two_seed_records_report_the_shared_columns() -> None:
    records = [
        {"methods": {"bpso": {"mask": [1, 1, 0, 0]}}},
        {"methods": {"bpso": {"mask": [1, 0, 1, 0]}}},
    ]
    score = stability_by_method(records, ("bpso",))["bpso"]
    assert score["n_runs"] == 2
    assert score["stability"] == pytest.approx(0.0)
    assert score["in_every_run"] == 1
    assert score["in_some_but_not_all"] == 2
    assert score["mean_selected"] == 2


def test_stability_rejects_one_mask_and_a_full_mask() -> None:
    with pytest.raises(ValueError, match="at least two"):
        nogueira_stability(np.array([[1, 0, 0]]))
    with pytest.raises(ValueError, match="empty or full"):
        nogueira_stability(np.ones((2, 3)))
