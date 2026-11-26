"""One separable classifier lands on the Pareto front with macro-F1 1."""

from __future__ import annotations

import numpy as np
import pytest

from rexerr.eval.rq3 import time_classifiers


def test_separable_linear_svc_is_on_the_front() -> None:
    eye = np.eye(3)
    train = np.vstack([eye, eye])
    holdout = eye
    labels = np.array([0, 1, 2])
    result = time_classifiers(
        ("linear_svc",),
        train,
        np.tile(labels, 2),
        holdout,
        labels,
        seed=0,
        n_jobs=1,
    )
    record = result["classifiers"][0]
    assert record["macro_f1"] == pytest.approx(1.0)
    assert record["on_front"] is True
    assert result["front"] == ["linear_svc"]
    assert record["train_seconds"] >= 0
    assert record["size_mb"] > 0
    with pytest.raises(ValueError, match="unique"):
        time_classifiers(("linear_svc", "linear_svc"), train, np.tile(labels, 2), holdout, labels, seed=0, n_jobs=1)
