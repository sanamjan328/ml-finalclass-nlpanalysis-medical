"""Classifier settings and a two-trial grouped search on a toy matrix."""

from __future__ import annotations

import numpy as np
import pytest

from rexerr.config import load_rq3
from rexerr.data.splits import assert_no_shared_groups
from rexerr.models.classifiers import build_classifier
from rexerr.models.tuning import calibrate_linear_svc, tune_classifier


def _toy(n_patients: int = 30):
    generator = np.random.default_rng(0)
    sentences = 6
    groups = np.repeat(np.arange(n_patients).astype(str), sentences)
    labels = np.tile(np.array([0, 0, 0, 1, 1, 2]), n_patients)
    features = generator.random((len(labels), 8))
    features[labels == 1, 0] += 1.5
    features[labels == 2, 1] += 1.5
    return features, labels, groups


def test_builders_use_the_fixed_classifier_settings() -> None:
    svc = build_classifier("linear_svc", {"C": 0.5}, seed=1)
    l1 = build_classifier("logistic_l1", {"C": 1.0}, seed=1)
    l2 = build_classifier("logistic_l2", {"C": 1.0}, seed=1)
    nb = build_classifier("complement_nb", {"alpha": 0.3}, seed=1)
    tree = build_classifier(
        "lgbm",
        {
            "num_leaves": 15,
            "min_child_samples": 50,
            "colsample_bytree": 0.5,
            "learning_rate": 0.1,
            "n_estimators": 20,
        },
        seed=1,
    )
    assert svc.class_weight == "balanced"
    assert l1.solver == "saga" and l1.l1_ratio == 1.0 and l1.class_weight == "balanced"
    assert l2.solver == "saga" and l2.l1_ratio == 0.0 and l2.class_weight == "balanced"
    assert "class_weight" not in nb.get_params()
    assert tree.class_weight == "balanced"
    assert tree.colsample_bytree < 1
    with pytest.raises(ValueError, match="colsample_bytree"):
        build_classifier(
            "lgbm",
            {
                "num_leaves": 15,
                "min_child_samples": 50,
                "colsample_bytree": 1.0,
                "learning_rate": 0.1,
                "n_estimators": 20,
            },
            seed=1,
        )


def test_lightgbm_refuses_an_unfiltered_matrix() -> None:
    features, labels, groups = _toy()
    with pytest.raises(ValueError, match="filtered"):
        tune_classifier(
            "lgbm",
            features,
            labels,
            groups,
            load_rq3(),
            n_trials=1,
            seed=0,
            filtered=False,
        )


def test_linear_svc_search_keeps_patients_apart() -> None:
    features, labels, groups = _toy()
    result = tune_classifier(
        "linear_svc",
        features,
        labels,
        groups,
        load_rq3(),
        n_trials=2,
        seed=0,
    )
    assert result.n_trials == 2
    assert 0.0 <= result.best_macro_f1 <= 1.0
    assert "C" in result.best_params
    assert_no_shared_groups(groups, result.fit_index, result.score_index)
    assert result.early_stop_index is None
    assert len(result.estimator.predict(features[result.score_index])) == len(result.score_index)


def test_lightgbm_scores_a_different_slice_than_early_stopping() -> None:
    features, labels, groups = _toy()
    result = tune_classifier(
        "lgbm",
        features,
        labels,
        groups,
        load_rq3(),
        n_trials=1,
        seed=0,
        filtered=True,
    )
    assert result.early_stop_index is not None
    assert_no_shared_groups(groups, result.fit_index, result.score_index)
    assert_no_shared_groups(groups, result.fit_index, result.early_stop_index)
    assert_no_shared_groups(groups, result.early_stop_index, result.score_index)
    assert len(result.estimator.predict(features[:2])) == 2


def test_sigmoid_calibration_does_not_refit_the_svm() -> None:
    features, labels, groups = _toy()
    from rexerr.data.splits import iter_folds

    fold = iter_folds(labels, groups, n_splits=5, shuffle=True, seed=0)[0]
    estimator = build_classifier("linear_svc", {"C": 1.0}, seed=0)
    estimator.fit(features[fold.train_index], labels[fold.train_index])
    weights = estimator.coef_.copy()
    calibrated = calibrate_linear_svc(
        estimator,
        features[fold.test_index],
        labels[fold.test_index],
    )
    assert np.allclose(estimator.coef_, weights)
    probabilities = calibrated.predict_proba(features[fold.test_index])
    assert probabilities.shape == (len(fold.test_index), 3)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
