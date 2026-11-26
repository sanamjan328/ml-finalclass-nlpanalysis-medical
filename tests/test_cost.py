"""Inference cost uses the median of the timed runs, scaled per 1,000 rows."""

from __future__ import annotations

import numpy as np
from sklearn.svm import LinearSVC

from rexerr.eval.cost import inference_ms_per_thousand, measure_model_cost


def test_median_seconds_become_milliseconds_per_thousand_rows() -> None:
    # Median is 2; the mean would be much larger because of the 100.
    assert inference_ms_per_thousand([1, 100, 3, 2, 2], n_rows=1000) == 2000
    assert inference_ms_per_thousand([0.002], n_rows=100) == 20


def test_tiny_linear_svc_reports_time_and_size() -> None:
    features = np.array(
        [[0, 0], [1, 1], [2, 2], [0, 1], [1, 0], [2, 1]],
        dtype=float,
    )
    labels = np.array([0, 1, 1, 0, 1, 1])
    original = LinearSVC(dual="auto", random_state=0)
    fitted, cost = measure_model_cost(original, features, labels)
    assert not hasattr(original, "coef_")
    assert fitted.predict(features).shape == (6,)
    assert cost.train_seconds >= 0
    assert cost.inference_ms_per_thousand >= 0
    assert 0 < cost.size_mb < 5
    assert cost.n_train_rows == 6
    assert cost.n_inference_rows == 6
    assert cost.n_features == 2
    assert cost.n_inference_runs == 5
