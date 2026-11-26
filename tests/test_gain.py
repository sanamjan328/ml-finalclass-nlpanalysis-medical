"""Gain ranks the feature the tree actually splits on."""

from __future__ import annotations

import numpy as np
import pytest
from lightgbm import LGBMClassifier
from sklearn.exceptions import NotFittedError

from rexerr.interpret.gain import gain_importance


def test_signal_takes_all_the_gain_and_a_constant_stays_zero() -> None:
    labels = np.array([0, 1] * 20)
    features = np.column_stack([labels.astype(float), np.ones(len(labels))])
    model = LGBMClassifier(
        n_estimators=3,
        num_leaves=2,
        min_child_samples=1,
        random_state=0,
        verbosity=-1,
    )
    model.fit(features, labels)
    table = gain_importance(model, ("signal", "constant"))
    assert [row.feature for row in table] == ["signal", "constant"]
    assert table[0].rank == 1
    assert table[0].gain > 0
    assert table[1].gain == pytest.approx(0.0)
    assert table[0].share == pytest.approx(1.0)
    assert table[1].share == pytest.approx(0.0)
    assert sum(row.share for row in table) == pytest.approx(1.0)


def test_unfitted_model_and_a_short_name_list_are_rejected() -> None:
    model = LGBMClassifier(n_estimators=1, verbosity=-1)
    with pytest.raises(NotFittedError):
        gain_importance(model, ("signal",))
    labels = np.array([0, 1] * 10)
    features = np.column_stack([labels.astype(float), np.ones(len(labels))])
    model.fit(features, labels)
    with pytest.raises(ValueError, match="same length"):
        gain_importance(model, ("signal",))
