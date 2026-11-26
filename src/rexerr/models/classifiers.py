"""The five classical classifiers. LightGBM stays on filtered features."""

from __future__ import annotations

from sklearn.naive_bayes import ComplementNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from lightgbm import LGBMClassifier

CLASSIFIER_NAMES = (
    "linear_svc",
    "logistic_l1",
    "logistic_l2",
    "complement_nb",
    "lgbm",
)


def build_classifier(name: str, params: dict, *, seed: int, n_jobs: int = 1):
    """Build one estimator. ``params`` holds the tuned values, not the fixed settings."""
    if name == "linear_svc":
        return LinearSVC(
            C=float(params["C"]),
            class_weight="balanced",
            dual="auto",
            random_state=seed,
            max_iter=5000,
        )
    if name == "logistic_l1":
        return _logistic(params, l1_ratio=1.0, seed=seed, n_jobs=n_jobs)
    if name == "logistic_l2":
        return _logistic(params, l1_ratio=0.0, seed=seed, n_jobs=n_jobs)
    if name == "complement_nb":
        return ComplementNB(alpha=float(params["alpha"]))
    if name == "lgbm":
        return _lgbm(params, seed=seed, n_jobs=n_jobs)
    known = ", ".join(CLASSIFIER_NAMES)
    raise KeyError(f"Unknown classifier '{name}'. Known names: {known}")


def _logistic(params: dict, *, l1_ratio: float, seed: int, n_jobs: int) -> LogisticRegression:
    # saga ignores n_jobs in scikit-learn 1.8 and later. The argument stays in
    # the signature so every caller still passes the config value.
    del n_jobs
    return LogisticRegression(
        solver="saga",
        l1_ratio=l1_ratio,
        C=float(params["C"]),
        class_weight="balanced",
        max_iter=8000,
        random_state=seed,
    )


def _lgbm(params: dict, *, seed: int, n_jobs: int) -> LGBMClassifier:
    leaves = int(params["num_leaves"])
    colsample = float(params["colsample_bytree"])
    if not 15 <= leaves <= 63:
        raise ValueError("LightGBM num_leaves must stay between 15 and 63")
    if colsample >= 1:
        raise ValueError("LightGBM colsample_bytree must stay below 1")
    return LGBMClassifier(
        num_leaves=leaves,
        min_child_samples=int(params["min_child_samples"]),
        colsample_bytree=colsample,
        learning_rate=float(params["learning_rate"]),
        n_estimators=int(params["n_estimators"]),
        class_weight="balanced",
        random_state=seed,
        n_jobs=n_jobs,
        verbosity=-1,
    )
