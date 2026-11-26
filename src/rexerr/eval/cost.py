"""Classifier cost: fit time, inference time, and serialized size.

Inference time is the median of repeated ``predict`` calls, in milliseconds
per 1,000 rows. The caller passes rows that are already vectorized, so this
time does not include TF-IDF extraction. Size is the joblib dump of the
fitted classifier.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import joblib
import numpy as np
from scipy import sparse
from sklearn.base import clone

from rexerr.utils.timing import call_timed

DEFAULT_INFERENCE_RUNS = 5


@dataclass(frozen=True)
class ModelCost:
    """Cost of one fitted classifier."""

    train_seconds: float
    inference_ms_per_thousand: float
    size_mb: float
    n_train_rows: int
    n_inference_rows: int
    n_features: int
    n_inference_runs: int


def inference_ms_per_thousand(elapsed_seconds, n_rows: int) -> float:
    """Median elapsed seconds, expressed as milliseconds per 1,000 rows."""
    samples = np.asarray(elapsed_seconds, dtype=float)
    if samples.ndim != 1 or samples.size == 0:
        raise ValueError("inference timing needs at least one elapsed time")
    if np.isnan(samples).any() or (samples < 0).any():
        raise ValueError("elapsed times must be non-negative")
    if n_rows < 1:
        raise ValueError("inference timing needs at least one row")
    return float(np.median(samples) * 1_000_000 / n_rows)


def measure_model_cost(
    estimator,
    x_train,
    y_train,
    x_infer=None,
    *,
    n_inference_runs: int = DEFAULT_INFERENCE_RUNS,
) -> tuple[object, ModelCost]:
    """Fit a clone of ``estimator`` and return that clone with its cost."""
    if n_inference_runs < 1:
        raise ValueError("n_inference_runs must be at least 1")
    train = _as_matrix(x_train)
    labels = np.asarray(y_train)
    if labels.ndim != 1 or len(labels) != train.shape[0]:
        raise ValueError("y_train must have one label per training row")
    infer = train if x_infer is None else _as_matrix(x_infer)
    if infer.shape[1] != train.shape[1]:
        raise ValueError("inference rows must have the same number of columns as training rows")

    fitted = clone(estimator)
    _, train_timed = call_timed(fitted.fit, train, labels)
    samples = []
    for _ in range(n_inference_runs):
        _, infer_timed = call_timed(fitted.predict, infer)
        samples.append(infer_timed.seconds)
    cost = ModelCost(
        train_seconds=train_timed.seconds,
        inference_ms_per_thousand=inference_ms_per_thousand(samples, infer.shape[0]),
        size_mb=_joblib_size_mb(fitted),
        n_train_rows=int(train.shape[0]),
        n_inference_rows=int(infer.shape[0]),
        n_features=int(train.shape[1]),
        n_inference_runs=int(n_inference_runs),
    )
    return fitted, cost


def _joblib_size_mb(estimator) -> float:
    buffer = io.BytesIO()
    joblib.dump(estimator, buffer)
    return buffer.tell() / (1024 * 1024)


def _as_matrix(features):
    if sparse.issparse(features):
        matrix = features.tocsr()
    else:
        matrix = np.asarray(features)
    if matrix.ndim != 2 or matrix.shape[0] < 1 or matrix.shape[1] < 1:
        raise ValueError("features must be a non-empty 2-dimensional matrix")
    return matrix
