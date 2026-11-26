"""Score several classifiers on one feature mask.

The search chooses columns with a linear SVM. The gap against all-k is that
classifier's own change. The gap against the SVM is that change minus the
SVM's change, so a negative value means the mask helped the SVM more.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from sklearn.exceptions import ConvergenceWarning

from rexerr.eval.metrics import macro_f1
from rexerr.models.classifiers import CLASSIFIER_NAMES, build_classifier

FIXED_PARAMS = {
    "linear_svc": {"C": 1.0},
    "logistic_l1": {"C": 1.0},
    "logistic_l2": {"C": 1.0},
    "complement_nb": {"alpha": 1.0},
    "lgbm": {
        "num_leaves": 31,
        "min_child_samples": 50,
        "colsample_bytree": 0.8,
        "learning_rate": 0.05,
        "n_estimators": 100,
    },
}


def score_classifier(
    name: str,
    x_train,
    y_train,
    x_holdout,
    y_holdout,
    mask,
    *,
    seed: int,
    n_jobs: int,
    params: dict | None = None,
) -> dict[str, Any]:
    """Fit one classifier on the selected columns and score the hold-out."""
    if name not in CLASSIFIER_NAMES:
        known = ", ".join(CLASSIFIER_NAMES)
        raise KeyError(f"Unknown classifier '{name}'. Known names: {known}")
    chosen = np.asarray(mask, dtype=bool)
    if chosen.ndim != 1 or int(chosen.sum()) == 0:
        raise ValueError("the mask needs at least one selected column")
    model = build_classifier(
        name,
        FIXED_PARAMS[name] if params is None else params,
        seed=seed,
        n_jobs=n_jobs,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(x_train[:, chosen], y_train)
    predicted = model.predict(x_holdout[:, chosen])
    iterations = getattr(model, "n_iter_", None)
    if iterations is not None:
        iterations = int(np.max(np.asarray(iterations)))
    return {
        "macro_f1": macro_f1(y_holdout, predicted),
        "converged": not any(item.category is ConvergenceWarning for item in caught),
        "iterations": iterations,
    }


def mask_gaps(scores: dict[str, dict[str, float]]) -> dict[str, dict[str, dict[str, float]]]:
    """Per-classifier change versus all-k, and versus the linear SVM's change."""
    if "all_k" not in scores or "linear_svc" not in scores["all_k"]:
        raise ValueError("scores need all_k and linear_svc")
    reference = scores["all_k"]
    compared = {}
    for mask_name, by_model in scores.items():
        if set(by_model) != set(reference):
            raise ValueError("every mask needs the same classifiers")
        svm_gap = float(by_model["linear_svc"] - reference["linear_svc"])
        compared[mask_name] = {}
        for name, value in by_model.items():
            gap = float(value - reference[name])
            compared[mask_name][name] = {
                "macro_f1": float(value),
                "gap_vs_all_k": gap,
                "gap_vs_svm": float(gap - svm_gap),
            }
    return compared


def render_baselines(result: dict[str, Any]) -> str:
    """Markdown table of macro-F1 changes on the patient sample."""
    settings = result["settings"]
    lines = [
        "# RQ2 sample: equal-count baselines and other classifiers",
        "",
        f"Patients {settings['patients']:,}. Sentences {settings['rows']:,}. "
        f"View A, k {settings['k']:,}. Seeds {', '.join(str(seed) for seed in settings['seeds'])}.",
        "Columns come from the saved search masks. Chi-squared, mutual information, "
        "and L1 logistic keep the same number of columns as that mask and are fit "
        "on the seed's training patients. Each classifier is then scored on the held-out patients.",
        "Gap versus all-k is that classifier's own change. Gap versus the SVM is "
        "that change minus the linear SVM's change on the same mask.",
        "",
    ]
    for record in result["seeds"]:
        lines.append(f"## Seed {record['seed']}")
        lines.append("")
        lines.append(
            f"L1 ranking iterations {record['l1_iterations']}, "
            f"converged {record['l1_converged']}."
        )
        lines.append("")
        lines.append("| Mask | Columns | Classifier | Macro-F1 | Gap vs all-k | Gap vs SVM | Converged |")
        lines.append("| --- | ---: | --- | ---: | ---: | ---: | --- |")
        for mask in record["masks"]:
            for name, scores in mask["classifiers"].items():
                lines.append(
                    f"| {mask['name']} | {mask['selected']} | {name} | "
                    f"{scores['macro_f1']:.4f} | {scores['gap_vs_all_k']:.4f} | "
                    f"{scores['gap_vs_svm']:.4f} | {scores['converged']} |"
                )
        lines.append("")
    return "\n".join(lines)
