"""The timing pilot fits the filter on the inner training patients only."""

from __future__ import annotations

import numpy as np

from rexerr.selection.pilot import FAST_PILOT_FITS, FULL_PILOT_FITS, run_timing_pilot
from rexerr.utils.timing import call_timed


def _sample():
    texts = []
    labels = []
    groups = []
    rows = (
        ("No pleural effusion.", 0),
        ("Left lung is clear.", 0),
        ("Nodule measures 2 mm.", 1),
        ("Right effusion is new.", 1),
        ("Heart size is normal.", 2),
        ("No pneumothorax seen.", 2),
    )
    for patient in range(12):
        for text, label in rows:
            texts.append(f"{text} patient {patient % 3}")
            labels.append(label)
            groups.append(f"p{patient}")
    return texts, np.array(labels), np.array(groups)


def test_call_timed_records_a_nonnegative_duration() -> None:
    value, timed = call_timed(len, [1, 2, 3])
    assert value == 3
    assert timed.seconds >= 0


def test_pilot_times_filtered_fits_on_a_grouped_holdout() -> None:
    texts, labels, groups = _sample()
    result = run_timing_pilot(
        texts,
        labels,
        groups,
        k=6,
        n_fits=2,
        seed=7,
        n_splits=2,
        min_df=1,
        n_jobs=1,
        source_rows=100,
    )
    sample = result["sample"]
    settings = result["settings"]
    assert sample["patients"] == 12
    assert sample["fit_patients"] + sample["holdout_patients"] == 12
    assert sample["fit_rows"] + sample["holdout_rows"] == sample["rows"]
    assert sample["source_rows"] == 100
    assert 1 <= settings["k_used"] <= 6
    assert 0 <= result["linear_svc"]["holdout_macro_f1"] <= 1
    assert result["linear_svc"]["median_seconds"] > 0
    assert result["logistic_l2"]["converged"] is True
    assert result["lgbm"]["filtered"] is True
    assert [item["fits"] for item in result["projection"]] == [36_000, 72_000, 216_000]
    assert FULL_PILOT_FITS == 100
    assert FAST_PILOT_FITS == 10
