"""TreeSHAP credits the signal column and adds back to the raw margin."""

from __future__ import annotations

import numpy as np
import pytest
from lightgbm import LGBMClassifier
from scipy import sparse

from rexerr.interpret.tree_shap import tree_shap


def _tiny(num_leaves: int = 2) -> LGBMClassifier:
    return LGBMClassifier(
        n_estimators=3,
        num_leaves=num_leaves,
        min_child_samples=1,
        random_state=0,
        verbosity=-1,
    )


def test_binary_signal_explains_the_positive_margin() -> None:
    labels = np.array([0, 1] * 20)
    features = np.column_stack([labels.astype(float), np.ones(len(labels))])
    model = _tiny().fit(features, labels)
    explained = tree_shap(model, features[:4], ("signal", "constant"))
    assert explained.labels == (1,)
    assert explained.values.shape == (4, 2, 1)
    assert explained.values[:, 1, 0] == pytest.approx(0.0)
    raw = model.predict(features[:4], raw_score=True)
    assert explained.margin().ravel() == pytest.approx(raw)
    sparse_values = tree_shap(
        model, sparse.csr_matrix(features[:4]), ("signal", "constant")
    ).values
    assert sparse_values == pytest.approx(explained.values)


def test_multiclass_values_add_up_to_each_raw_margin() -> None:
    rows = np.eye(3)
    features = np.vstack([rows, rows, rows, rows])
    labels = np.array([0, 1, 2] * 4)
    model = _tiny(num_leaves=3).fit(features, labels)
    explained = tree_shap(model, features[:3], ("aa", "bb", "cc"))
    assert explained.labels == (0, 1, 2)
    raw = model.predict(features[:3], raw_score=True)
    assert explained.margin() == pytest.approx(raw)
    assert explained.values.flags.writeable is False


def test_a_short_name_list_is_rejected() -> None:
    labels = np.array([0, 1] * 10)
    features = np.column_stack([labels.astype(float), np.ones(len(labels))])
    model = _tiny().fit(features, labels)
    with pytest.raises(ValueError, match="same length"):
        tree_shap(model, features[:2], ("signal",))
