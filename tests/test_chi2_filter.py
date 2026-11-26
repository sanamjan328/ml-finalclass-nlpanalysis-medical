"""The chi-squared filter is fit on the labels it is given and then stays fixed."""

from __future__ import annotations

import numpy as np
from sklearn.pipeline import Pipeline

from rexerr.features.char_view import CharNgramView
from rexerr.selection.chi2_filter import ChiSquaredFilter

TRAIN = [
    "No pleural effusion.",
    "No pleural effusion.",
    "Left lung is clear.",
    "Left lung is clear.",
    "Nodule measures 2 mm.",
    "Nodule measures 2 mm.",
    "Heart size is normal.",
    "Heart size is normal.",
]
LABELS = np.array([0, 0, 0, 0, 1, 1, 2, 2])
HELD_OUT = ["Zzxq appears only here."]


def test_selected_column_follows_the_training_labels() -> None:
    features = np.zeros((40, 4))
    labels_a = np.array([0] * 20 + [1] * 20)
    labels_b = np.array([0, 1] * 20)
    features[:, 0] = labels_a
    features[:, 1] = labels_b
    features[:, 2] = 0.01

    by_a = ChiSquaredFilter(k=1).fit(features, labels_a)
    by_b = ChiSquaredFilter(k=1).fit(features, labels_b)
    assert by_a.support_.tolist() == [True, False, False, False]
    assert by_b.support_.tolist() == [False, True, False, False]
    assert by_a.transform(features).shape == (40, 1)


def test_transform_keeps_the_support_learned_in_fit() -> None:
    features = np.zeros((40, 4))
    labels = np.array([0] * 20 + [1] * 20)
    features[:, 0] = labels
    chosen = ChiSquaredFilter(k=1).fit(features, labels)
    scores = chosen.scores_.copy()
    support = chosen.support_.copy()
    held_out = np.zeros((5, 4))
    held_out[:, 3] = 1
    transformed = chosen.transform(held_out)
    assert transformed.shape == (5, 1)
    assert np.array_equal(chosen.scores_, scores, equal_nan=True)
    assert np.array_equal(chosen.support_, support)
    assert chosen.k_ == 1
    assert chosen.capped_ is False


def test_k_larger_than_the_matrix_keeps_every_column() -> None:
    features = np.ones((10, 3))
    labels = np.array([0, 1] * 5)
    features[:, 0] = labels
    chosen = ChiSquaredFilter(k=50).fit(features, labels)
    assert chosen.k_requested_ == 50
    assert chosen.k_ == 3
    assert chosen.capped_ is True
    assert chosen.transform(features).shape == (10, 3)


def test_pipeline_does_not_select_a_held_out_token() -> None:
    pipeline = Pipeline(
        [
            ("view", CharNgramView(ngram_range=(2, 5), min_df=1)),
            ("chi2", ChiSquaredFilter(k=4)),
        ]
    )
    pipeline.fit(TRAIN, LABELS)
    names = pipeline.get_feature_names_out()
    scores = pipeline.named_steps["chi2"].scores_.copy()
    assert len(names) == 4
    assert all("zzxq" not in name for name in names)
    pipeline.transform(HELD_OUT)
    assert np.array_equal(pipeline.named_steps["chi2"].scores_, scores, equal_nan=True)
    assert all("zzxq" not in name for name in pipeline.get_feature_names_out())


def test_filter_rejects_missing_labels_and_a_nonpositive_k() -> None:
    features = np.ones((6, 2))
    try:
        ChiSquaredFilter(k=1).fit(features, None)
    except ValueError as error:
        assert "labels" in str(error)
    else:
        raise AssertionError("fit without labels should fail")
    try:
        ChiSquaredFilter(k=0).fit(features, np.array([0, 1, 0, 1, 0, 1]))
    except ValueError as error:
        assert "at least 1" in str(error)
    else:
        raise AssertionError("k of 0 should fail")
