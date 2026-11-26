"""Top coefficients point at the feature that defines each class."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from scipy import sparse

from rexerr.interpret.linear import sentence_contributions, top_coefficients


class _Weights(BaseEstimator):
    def __init__(self, coef=None, classes=None):
        self.coef = coef
        self.classes = classes

    def fit(self, X, y=None):
        self.coef_ = np.asarray(self.coef, dtype=float)
        self.classes_ = np.asarray(self.classes)
        return self


def test_each_class_points_at_its_own_feature() -> None:
    names = ("clear", "error", "neutral")
    rows = np.eye(3)
    features = np.vstack([rows, rows, rows])
    labels = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2])
    model = LinearSVC(dual="auto", class_weight="balanced", random_state=0)
    model.fit(features, labels)
    table = top_coefficients(model, names, n=1)
    positives = {row.label: row.feature for row in table if row.side == "positive"}
    assert positives == {0: "clear", 1: "error", 2: "neutral"}
    assert all(row.coefficient > 0 for row in table if row.side == "positive")
    assert all(row.coefficient < 0 for row in table if row.side == "negative")


def test_binary_logistic_flips_the_single_coefficient_row() -> None:
    names = ("unchanged", "erroneous")
    features = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]])
    labels = np.array([0, 0, 0, 1, 1, 1])
    model = LogisticRegression(solver="saga", l1_ratio=0.0, max_iter=200, random_state=0)
    model.fit(features, labels)
    assert model.coef_.shape == (1, 2)
    table = top_coefficients(model, names, n=1)
    by_side = {(row.label, row.side): row.feature for row in table}
    assert by_side[(0, "positive")] == "unchanged"
    assert by_side[(1, "positive")] == "erroneous"
    by_value = {(row.label, row.feature): row.coefficient for row in table}
    assert by_value[(1, "erroneous")] == pytest.approx(-by_value[(0, "erroneous")])


def test_ties_keep_the_earlier_name_and_zeros_are_omitted() -> None:
    stub = _Weights([[0.5, 0.5, 0.0, -0.2]], [0, 1]).fit([[0]])
    table = top_coefficients(stub, ("aa", "bb", "cc", "dd"), n=2)
    positives = [row.feature for row in table if row.label == 1 and row.side == "positive"]
    assert positives == ["aa", "bb"]
    assert [row.feature for row in table if row.feature == "cc"] == []
    with pytest.raises(ValueError, match="same length"):
        top_coefficients(stub, ("aa",), n=1)
    with pytest.raises(ValueError, match="at least 1"):
        top_coefficients(stub, ("aa", "bb", "cc", "dd"), n=0)


def test_sentence_product_outranks_a_larger_unused_coefficient() -> None:
    stub = _Weights([[1.0, 4.0]], [0, 1]).fit([[0]])
    table = sentence_contributions(stub, ("aa", "bb"), [0.5, 0.1], n=2)
    class_one = [row for row in table if row.label == 1 and row.side == "positive"]
    assert [row.feature for row in class_one] == ["aa", "bb"]
    assert class_one[0].coefficient == pytest.approx(1.0)
    assert class_one[0].value == pytest.approx(0.5)
    assert class_one[0].contribution == pytest.approx(0.5)
    assert class_one[1].contribution == pytest.approx(0.4)


def test_zero_feature_value_is_omitted_for_dense_and_sparse_rows() -> None:
    stub = _Weights([[2.0, -3.0]], [0, 1]).fit([[0]])
    dense = sentence_contributions(stub, ("aa", "bb"), [0.5, 0.0], n=2)
    sparse_row = sparse.csr_matrix([[0.5, 0.0]])
    sparse_table = sentence_contributions(stub, ("aa", "bb"), sparse_row, n=2)
    assert [(row.label, row.feature, row.contribution) for row in dense] == [
        (0, "aa", pytest.approx(-1.0)),
        (1, "aa", pytest.approx(1.0)),
    ]
    assert [(row.label, row.feature) for row in sparse_table] == [(0, "aa"), (1, "aa")]
    with pytest.raises(ValueError, match="one sentence"):
        sentence_contributions(stub, ("aa", "bb"), [[0.5, 0.0], [0.0, 1.0]], n=1)
