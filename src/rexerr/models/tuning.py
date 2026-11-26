"""Optuna on a grouped inner hold-out.

Linear models are scored on the whole hold-out. LightGBM early-stops on one
slice of that hold-out and is scored on the other slice.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import optuna
from lightgbm import early_stopping
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import f1_score

from rexerr.config import RQ3Config
from rexerr.data.splits import Fold, assert_no_shared_groups, iter_folds
from rexerr.models.classifiers import build_classifier

optuna.logging.set_verbosity(optuna.logging.WARNING)

EARLY_STOPPING_ROUNDS = 20


@dataclass(frozen=True)
class TuneResult:
    name: str
    seed: int
    n_trials: int
    best_macro_f1: float
    best_params: dict[str, Any]
    estimator: Any
    fit_index: np.ndarray
    score_index: np.ndarray
    early_stop_index: np.ndarray | None


def inner_slices(
    y: np.ndarray,
    groups: np.ndarray,
    *,
    n_splits: int,
    seed: int,
    early_stopping_slice: bool,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Fit rows, optional early-stopping rows, and the rows Optuna scores."""
    holdout: Fold = iter_folds(y, groups, n_splits=n_splits, shuffle=True, seed=seed)[0]
    if not early_stopping_slice:
        assert_no_shared_groups(groups, holdout.train_index, holdout.test_index)
        return holdout.train_index, None, holdout.test_index

    local_y = np.asarray(y)[holdout.test_index]
    local_groups = np.asarray(groups)[holdout.test_index]
    local = iter_folds(local_y, local_groups, n_splits=2, shuffle=True, seed=seed)[0]
    early = holdout.test_index[local.train_index]
    score = holdout.test_index[local.test_index]
    assert_no_shared_groups(groups, holdout.train_index, score)
    assert_no_shared_groups(groups, holdout.train_index, early)
    assert_no_shared_groups(groups, early, score)
    return holdout.train_index, early, score


def _suggest(trial: optuna.Trial, name: str, spec: dict[str, Any]) -> Any:
    kind = spec["type"]
    if kind == "loguniform":
        return trial.suggest_float(name, float(spec["low"]), float(spec["high"]), log=True)
    if kind == "float":
        return trial.suggest_float(name, float(spec["low"]), float(spec["high"]))
    if kind == "int":
        return trial.suggest_int(name, int(spec["low"]), int(spec["high"]))
    raise ValueError(f"Unknown search type '{kind}' for {name}")


def _fit(name: str, estimator, X, y, fit_index, early_index) -> None:
    if name == "lgbm":
        estimator.fit(
            X[fit_index],
            y[fit_index],
            eval_X=X[early_index],
            eval_y=y[early_index],
            callbacks=[early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
        )
        return
    estimator.fit(X[fit_index], y[fit_index])


def tune_classifier(
    name: str,
    X,
    y,
    groups,
    config: RQ3Config,
    *,
    n_trials: int,
    seed: int,
    n_splits: int = 5,
    filtered: bool = False,
    n_jobs: int = 1,
) -> TuneResult:
    """Search ``config`` and refit the best trial on the fit slice."""
    if name not in config.classifiers:
        raise KeyError(f"No search space for '{name}'")
    if name == "lgbm" and not filtered:
        raise ValueError("LightGBM is fit on chi-squared-filtered features only")
    if n_trials < 1:
        raise ValueError("n_trials must be at least 1")

    labels = np.asarray(y)
    group_ids = np.asarray(groups)
    if len(labels) != len(group_ids) or X.shape[0] != len(labels):
        raise ValueError("X, y, and groups must have the same number of rows")

    fit_index, early_index, score_index = inner_slices(
        labels,
        group_ids,
        n_splits=n_splits,
        seed=seed,
        early_stopping_slice=name == "lgbm",
    )
    space = config.classifiers[name]["search"]
    label_set = np.unique(labels)

    def objective(trial: optuna.Trial) -> float:
        params = {key: _suggest(trial, key, spec) for key, spec in space.items()}
        model = build_classifier(name, params, seed=seed, n_jobs=n_jobs)
        _fit(name, model, X, labels, fit_index, early_index)
        predicted = model.predict(X[score_index])
        return float(
            f1_score(
                labels[score_index],
                predicted,
                average="macro",
                labels=label_set,
                zero_division=0,
            )
        )

    study = optuna.create_study(
        direction=config.direction,
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best_params = dict(study.best_params)
    estimator = build_classifier(name, best_params, seed=seed, n_jobs=n_jobs)
    _fit(name, estimator, X, labels, fit_index, early_index)
    return TuneResult(
        name=name,
        seed=seed,
        n_trials=n_trials,
        best_macro_f1=float(study.best_value),
        best_params=best_params,
        estimator=estimator,
        fit_index=fit_index,
        score_index=score_index,
        early_stop_index=early_index,
    )


def calibrate_linear_svc(estimator, X_cal, y_cal):
    """Sigmoid calibration of a fitted LinearSVC on held-out patients.

    ``FrozenEstimator`` keeps the SVM weights fixed. ``X_cal`` must be a
    grouped slice the SVM was not fit on.
    """
    calibrated = CalibratedClassifierCV(FrozenEstimator(estimator), method="sigmoid")
    calibrated.fit(X_cal, y_cal)
    return calibrated
