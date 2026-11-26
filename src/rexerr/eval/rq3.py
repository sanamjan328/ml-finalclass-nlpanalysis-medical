"""Train time, inference time, size, and the macro-F1 Pareto front.

The rows are already vectorized. TF-IDF time is recorded by the caller and
is not part of these classifier times.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from sklearn.exceptions import ConvergenceWarning

from rexerr.eval.cost import measure_model_cost
from rexerr.eval.metrics import macro_f1
from rexerr.eval.pareto import CostPoint, pareto_front
from rexerr.models.classifiers import build_classifier
from rexerr.selection.bias import FIXED_PARAMS


def time_classifiers(
    names,
    x_train,
    y_train,
    x_holdout,
    y_holdout,
    *,
    seed: int,
    n_jobs: int,
) -> dict[str, Any]:
    """Fit each classifier once and mark the macro-F1 versus inference-time front."""
    chosen = tuple(names)
    if len(chosen) == 0 or len(set(chosen)) != len(chosen):
        raise ValueError("classifiers need at least one unique name")
    records = []
    points = []
    for name in chosen:
        print(f"Timing {name}", flush=True)
        model = build_classifier(name, FIXED_PARAMS[name], seed=seed, n_jobs=n_jobs)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            fitted, cost = measure_model_cost(model, x_train, y_train, x_holdout)
        score = macro_f1(y_holdout, fitted.predict(x_holdout))
        iterations = getattr(fitted, "n_iter_", None)
        if iterations is not None:
            iterations = int(np.max(np.asarray(iterations)))
        record = {
            "name": name,
            "macro_f1": score,
            "train_seconds": cost.train_seconds,
            "inference_ms_per_thousand": cost.inference_ms_per_thousand,
            "size_mb": cost.size_mb,
            "n_train_rows": cost.n_train_rows,
            "n_inference_rows": cost.n_inference_rows,
            "n_features": cost.n_features,
            "converged": not any(item.category is ConvergenceWarning for item in caught),
            "iterations": iterations,
        }
        records.append(record)
        points.append(CostPoint(name, score, cost.inference_ms_per_thousand))
    front = pareto_front(points)
    front_names = {point.name for point in front}
    for record in records:
        record["on_front"] = record["name"] in front_names
    return {
        "classifiers": records,
        "front": [point.name for point in front],
    }


def render_rq3(result: dict[str, Any]) -> str:
    """Markdown table for one filtered view and the classifiers timed on it."""
    settings = result["settings"]
    lines = [
        "# RQ3 sample: classifier time and the Pareto front",
        "",
        f"Patients {settings['patients']:,}. Sentences {settings['rows']:,}. "
        f"View A character n-grams, chi-squared k {settings['k']:,}, seed {settings['seed']}.",
        f"Character view fit {settings['view_fit_seconds']:.3f}s. "
        f"Chi-squared fit {settings['chi2_fit_seconds']:.3f}s. "
        "Those two times are separate from the classifier times below.",
        "Inference time is the median of 5 predict calls on the held-out rows, "
        "in milliseconds per 1,000 rows. The front maximizes macro-F1 and minimizes that time.",
        "",
        "| Classifier | Macro-F1 | Train s | Inference ms/1000 | Size MB | Converged | On front |",
        "| --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for record in result["classifiers"]:
        lines.append(
            f"| {record['name']} | {record['macro_f1']:.4f} | {record['train_seconds']:.3f} | "
            f"{record['inference_ms_per_thousand']:.3f} | {record['size_mb']:.3f} | "
            f"{record['converged']} | {record['on_front']} |"
        )
    lines.append("")
    lines.append("Front, fastest first: " + ", ".join(result["front"]) + ".")
    lines.append("")
    return "\n".join(lines)
