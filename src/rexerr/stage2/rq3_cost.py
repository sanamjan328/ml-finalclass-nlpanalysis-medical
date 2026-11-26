"""Step 9: RQ3, classifier cost on the full training split (simplified).

Stage 1 compared classifiers on 200 patients with Optuna inside each fold.
Stage 2 keeps the question, which classifier gives the best macro-F1 for
its CPU cost, and answers it on the full training split with fixed, sensible
settings and the official validation split:

* every classifier sees the same chi-squared ``k`` columns from step 8, so
  LightGBM never sees the full vocabulary (stage-1 rule);
* rows are the collapsed, weighted training rows; class weights use the
  original counts;
* cost = fit seconds, median inference time per 1,000 validation rows
  (features already built), and model size (joblib bytes);
* the step-5/6 LinearSVC models on the full view are added as reference
  points, timed the same way on their own feature matrices.

Logistic regression uses the L2 penalty with ``lbfgs``. Stage 1's "L1"
variant set ``l1_ratio=1.0`` without ``penalty="elasticnet"``; scikit-learn
releases before 1.8 ignore ``l1_ratio`` in that case and fit L2 silently,
so that variant is left out here.
"""

from __future__ import annotations

import io
import time

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB

from rexerr.eval.metrics import detection_scores
from rexerr.eval.pareto import CostPoint, pareto_front
from rexerr.stage2.baseline import (
    GRID_COLOR,
    SERIES_COLOR,
    TEXT_SECONDARY,
    CollapsedRows,
    balanced_class_weight,
    fit_linear_svc,
)


def _size_mb(model) -> float:
    buffer = io.BytesIO()
    joblib.dump(model, buffer)
    return buffer.tell() / (1024 * 1024)


def inference_ms_per_thousand(model, X, runs: int = 3) -> float:
    """Median predict time in milliseconds per 1,000 rows."""
    samples = []
    for _ in range(runs):
        started = time.perf_counter()
        model.predict(X)
        samples.append(time.perf_counter() - started)
    return float(np.median(samples) * 1e6 / X.shape[0])


def build_models(rows: CollapsedRows, *, C: float, seed: int, quick: bool) -> dict[str, object]:
    """Unfitted classifiers with fixed settings (LinearSVC is fit by ``fit_linear_svc``)."""
    weights = balanced_class_weight(rows.labels, rows.weights)
    return {
        "Logistic regression (L2)": LogisticRegression(
            C=1.0, class_weight=weights, solver="lbfgs", max_iter=300 if quick else 1000, random_state=seed
        ),
        "Complement NB": ComplementNB(alpha=0.3),
        "LightGBM": LGBMClassifier(
            n_estimators=100 if quick else 300,
            learning_rate=0.1,
            num_leaves=31,
            min_child_samples=200,
            colsample_bytree=0.5,
            class_weight=weights,
            random_state=seed,
            verbosity=-1,
        ),
    }


def compare_classifiers(
    X_train: sp.csr_matrix,
    rows: CollapsedRows,
    X_val: sp.csr_matrix,
    y_val: np.ndarray,
    *,
    C: float,
    seed: int,
    quick: bool = False,
    log=print,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Fit each classifier on the chi-squared columns; score and time it on validation."""
    records, predictions = [], {}
    X_train = X_train.astype(np.float32)
    X_val = X_val.astype(np.float32)

    svc, svc_seconds = fit_linear_svc(X_train, rows, C, seed)
    fitted = {"LinearSVC": (svc, svc_seconds)}
    for name, model in build_models(rows, C=C, seed=seed, quick=quick).items():
        started = time.perf_counter()
        model.fit(X_train, rows.labels, sample_weight=rows.weights)
        fitted[name] = (model, time.perf_counter() - started)
        log(f"  {name:<26} fit in {fitted[name][1]:.0f}s")

    for name, (model, seconds) in fitted.items():
        pred = np.asarray(model.predict(X_val), dtype=np.int64)
        scores = detection_scores(y_val, pred)
        predictions[name] = pred
        records.append(
            {
                "classifier": name,
                "features": f"chi2 k={X_train.shape[1]:,}",
                "macro_f1": scores["macro_f1"],
                "erroneous_recall": scores["erroneous_recall"],
                "fit_seconds": seconds,
                "inference_ms_per_1k": inference_ms_per_thousand(model, X_val),
                "size_mb": _size_mb(model),
            }
        )
    return pd.DataFrame(records).set_index("classifier"), predictions


def reference_cost(name: str, model, X_val, y_val: np.ndarray, fit_seconds: float, features: str) -> dict:
    """The same cost row for a model fit earlier (a step-5/6 LinearSVC)."""
    pred = model.predict(X_val)
    scores = detection_scores(y_val, pred)
    return {
        "classifier": name,
        "features": features,
        "macro_f1": scores["macro_f1"],
        "erroneous_recall": scores["erroneous_recall"],
        "fit_seconds": fit_seconds,
        "inference_ms_per_1k": inference_ms_per_thousand(model, X_val),
        "size_mb": _size_mb(model),
    }


def mark_pareto(table: pd.DataFrame, tolerance_pp: float = 1.0) -> pd.DataFrame:
    """Add ``on_front`` (not dominated on macro-F1 vs. inference time) and the RQ3 pick.

    The pick is the cheapest model whose macro-F1 is within ``tolerance_pp``
    points of the best, among models on the front (the RQ3 decision rule).
    """
    points = [CostPoint(name, float(row.macro_f1), float(row.inference_ms_per_1k)) for name, row in table.iterrows()]
    front = {point.name for point in pareto_front(points)}
    out = table.copy()
    out["on_front"] = out.index.isin(front)
    best = out["macro_f1"].max()
    eligible = out.loc[out["on_front"] & (out["macro_f1"] >= best - tolerance_pp / 100)]
    out["rq3_pick"] = out.index == eligible["inference_ms_per_1k"].idxmin()
    return out.round(4)


def plot_cost(table: pd.DataFrame, ax=None):
    """Macro-F1 against inference time (log scale); filled points are on the Pareto front."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.5))
    front = table["on_front"].to_numpy(dtype=bool)
    ax.scatter(table["inference_ms_per_1k"][front], table["macro_f1"][front], s=72, color=SERIES_COLOR,
               edgecolor="white", linewidth=2, zorder=3, label="on the Pareto front")
    ax.scatter(table["inference_ms_per_1k"][~front], table["macro_f1"][~front], s=72, facecolor="white",
               edgecolor=SERIES_COLOR, linewidth=2, zorder=3, label="dominated")
    for name, row in table.iterrows():
        ax.annotate(name, (row["inference_ms_per_1k"], row["macro_f1"]), xytext=(7, 4),
                    textcoords="offset points", fontsize=8.5, color="#0b0b0b")
    ax.set_xscale("log")
    ax.set_xlabel("Inference time, ms per 1,000 sentences (log scale, features precomputed)", color=TEXT_SECONDARY)
    ax.set_ylabel("Validation macro-F1", color=TEXT_SECONDARY)
    ax.set_title("RQ3: macro-F1 against CPU cost", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.grid(True, color=GRID_COLOR, linewidth=1, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID_COLOR)
    ax.tick_params(colors=TEXT_SECONDARY)
    ax.margins(x=0.35, y=0.15)
    return ax
