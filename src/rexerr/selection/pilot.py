"""Time view A, the chi-squared filter, and repeated linear SVM fits.

A fitness evaluation in the later search is one linear SVM fit on a mask of
the filtered columns. The median fit time is the number to multiply by the
search budgets. The measurement uses one grouped inner hold-out of the rows
it is given.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from sklearn.exceptions import ConvergenceWarning

from rexerr.data.splits import iter_folds
from rexerr.eval.metrics import macro_f1
from rexerr.features.char_view import CharNgramView
from rexerr.models.classifiers import build_classifier
from rexerr.selection.chi2_filter import ChiSquaredFilter
from rexerr.utils.timing import call_timed

FULL_PILOT_FITS = 100
FAST_PILOT_FITS = 10
SEARCH_BUDGETS = (
    ("best view, one k", 36_000),
    ("best view, both k", 72_000),
    ("all three views, both k", 216_000),
)
_LGBM_PARAMS = {
    "num_leaves": 31,
    "min_child_samples": 50,
    "colsample_bytree": 0.8,
    "learning_rate": 0.05,
    "n_estimators": 100,
}


def run_timing_pilot(
    texts,
    labels,
    groups,
    *,
    k: int,
    n_fits: int,
    seed: int,
    n_splits: int = 5,
    min_df: int = 5,
    ngram_range: tuple[int, int] = (2, 5),
    n_jobs: int = 1,
    source_rows: int | None = None,
) -> dict[str, Any]:
    """Fit view A and chi-squared on the inner training patients, then time models."""
    if n_fits < 1:
        raise ValueError("n_fits must be at least 1")
    text_array = np.asarray(texts, dtype=object)
    label_array = np.asarray(labels)
    group_array = np.asarray(groups)
    if not (len(text_array) == len(label_array) == len(group_array)):
        raise ValueError("texts, labels, and groups must have the same length")

    holdout = iter_folds(
        label_array,
        group_array,
        n_splits=n_splits,
        shuffle=True,
        seed=seed,
    )[0]
    if len(holdout.train_index) + len(holdout.test_index) != len(label_array):
        raise AssertionError("The inner hold-out must partition the sample")

    train_text = text_array[holdout.train_index]
    holdout_text = text_array[holdout.test_index]
    y_train = label_array[holdout.train_index]
    y_holdout = label_array[holdout.test_index]

    view = CharNgramView(ngram_range=ngram_range, min_df=min_df, sublinear_tf=True)
    _, view_fit = call_timed(view.fit, train_text)
    x_train, train_transform = call_timed(view.transform, train_text)
    x_holdout, holdout_transform = call_timed(view.transform, holdout_text)

    chi2_filter = ChiSquaredFilter(k=k)
    _, chi2_fit = call_timed(chi2_filter.fit, x_train, y_train)
    filtered_train = chi2_filter.transform(x_train)
    filtered_holdout = chi2_filter.transform(x_holdout)

    fit_seconds: list[float] = []
    svc_warnings = 0
    svc = None
    for _ in range(n_fits):
        svc = build_classifier("linear_svc", {"C": 1.0}, seed=seed, n_jobs=n_jobs)
        _, timed, warned = _fit_watching(svc, filtered_train, y_train)
        fit_seconds.append(timed.seconds)
        svc_warnings += int(warned)
    seconds = np.asarray(fit_seconds, dtype=np.float64)
    svc_scores = macro_f1(y_holdout, svc.predict(filtered_holdout))

    logistic = build_classifier("logistic_l2", {"C": 1.0}, seed=seed, n_jobs=n_jobs)
    _, logistic_timed, logistic_warned = _fit_watching(logistic, filtered_train, y_train)
    logistic_iters = int(np.max(np.atleast_1d(logistic.n_iter_)))

    lgbm = build_classifier("lgbm", _LGBM_PARAMS, seed=seed, n_jobs=n_jobs)
    _, lgbm_timed, _lgbm_warned = _fit_watching(lgbm, filtered_train, y_train)

    median_seconds = float(np.median(seconds))
    return {
        "sample": {
            "patients": int(len(np.unique(group_array))),
            "rows": int(len(text_array)),
            "fit_rows": int(len(holdout.train_index)),
            "holdout_rows": int(len(holdout.test_index)),
            "fit_patients": int(len(np.unique(group_array[holdout.train_index]))),
            "holdout_patients": int(len(np.unique(group_array[holdout.test_index]))),
            "source_rows": None if source_rows is None else int(source_rows),
        },
        "settings": {
            "view": "A",
            "ngram_range": list(ngram_range),
            "min_df": int(min_df),
            "k_requested": int(chi2_filter.k_requested_),
            "k_used": int(chi2_filter.k_),
            "capped": bool(chi2_filter.capped_),
            "n_features_in": int(chi2_filter.n_features_in_),
            "n_fits": int(n_fits),
            "n_splits": int(n_splits),
            "seed": int(seed),
            "n_jobs": int(n_jobs),
        },
        "features": {
            "view_fit_seconds": view_fit.seconds,
            "train_transform_seconds": train_transform.seconds,
            "holdout_transform_seconds": holdout_transform.seconds,
            "chi2_fit_seconds": chi2_fit.seconds,
            "rss_after_chi2_mb": chi2_fit.rss_after_mb,
        },
        "linear_svc": {
            "median_seconds": median_seconds,
            "mean_seconds": float(seconds.mean()),
            "min_seconds": float(seconds.min()),
            "max_seconds": float(seconds.max()),
            "convergence_warnings": svc_warnings,
            "holdout_macro_f1": svc_scores,
        },
        "logistic_l2": {
            "seconds": logistic_timed.seconds,
            "n_iter": logistic_iters,
            "max_iter": int(logistic.max_iter),
            "converged": not logistic_warned,
            "holdout_macro_f1": macro_f1(y_holdout, logistic.predict(filtered_holdout)),
        },
        "lgbm": {
            "seconds": lgbm_timed.seconds,
            "filtered": True,
            "params": dict(_LGBM_PARAMS),
            "holdout_macro_f1": macro_f1(y_holdout, lgbm.predict(filtered_holdout)),
        },
        "projection": _projection(median_seconds),
    }


def render_pilot(result: dict[str, Any]) -> str:
    """Markdown report of the sample timing pilot."""
    sample = result["sample"]
    settings = result["settings"]
    features = result["features"]
    svc = result["linear_svc"]
    logistic = result["logistic_l2"]
    lgbm = result["lgbm"]
    k_line = (
        f"Requested k {settings['k_requested']:,}. "
        f"The character view produced {settings['n_features_in']:,} columns, "
        f"and the filter kept {settings['k_used']:,}."
    )
    if settings["capped"]:
        k_line += " The vocabulary was smaller than k, so every column was kept."
    source = sample["source_rows"]
    source_line = (
        f"The sample was drawn from {source:,} training rows."
        if source is not None
        else "The times below describe this sample only."
    )
    lines = [
        "# Timing pilot: chi-squared filter and linear SVM fits",
        "",
        f"Patients {sample['patients']:,}. Sentences {sample['rows']:,}. "
        f"Inner fit {sample['fit_rows']:,} sentences from {sample['fit_patients']:,} patients. "
        f"Inner hold-out {sample['holdout_rows']:,} sentences from {sample['holdout_patients']:,} patients.",
        source_line,
        f"Seed {settings['seed']}. View A character n-grams {tuple(settings['ngram_range'])}, "
        f"min_df {settings['min_df']}. {settings['n_fits']} linear SVM fits. "
        f"Threads {settings['n_jobs']}.",
        "",
        k_line,
        "The chi-squared scores are fit on the inner training patients. "
        "The hold-out patients are transformed with that support.",
        "",
        "## Feature build",
        "",
        "| Step | Seconds |",
        "| --- | --- |",
        f"| View A fit | {_seconds(features['view_fit_seconds'])} |",
        f"| View A transform, fit rows | {_seconds(features['train_transform_seconds'])} |",
        f"| View A transform, hold-out rows | {_seconds(features['holdout_transform_seconds'])} |",
        f"| Chi-squared fit | {_seconds(features['chi2_fit_seconds'])} |",
        "",
        "## One model fit on the filtered columns",
        "",
        "| Model | Seconds | Hold-out macro-F1 | Notes |",
        "| --- | --- | --- | --- |",
        (
            f"| linear_svc (median of {settings['n_fits']}) | {_seconds(svc['median_seconds'])} | "
            f"{svc['holdout_macro_f1']:.4f} | "
            f"min {_seconds(svc['min_seconds'])}, max {_seconds(svc['max_seconds'])}, "
            f"convergence warnings {svc['convergence_warnings']} |"
        ),
        (
            f"| logistic_l2 | {_seconds(logistic['seconds'])} | {logistic['holdout_macro_f1']:.4f} | "
            f"iterations {logistic['n_iter']} of {logistic['max_iter']}, "
            f"converged {logistic['converged']} |"
        ),
        (
            f"| lgbm | {_seconds(lgbm['seconds'])} | {lgbm['holdout_macro_f1']:.4f} | "
            "fit on the chi-squared columns |"
        ),
        "",
        "## Sample-scale search projection",
        "",
        "Each projection is the median linear SVM fit time multiplied by the fit count "
        "in the compute budget. It describes this filtered sample matrix. "
        "A fit on the full training table will take longer.",
        "",
        "| Scope | Fits | Sample-scale time |",
        "| --- | --- | --- |",
    ]
    for item in result["projection"]:
        lines.append(
            f"| {item['scope']} | {item['fits']:,} | {_duration(item['hours'])} |"
        )
    lines.append("")
    return "\n".join(lines)


def _fit_watching(model, features, labels):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        _, timed = call_timed(model.fit, features, labels)
    warned = any(issubclass(item.category, ConvergenceWarning) for item in caught)
    return model, timed, warned


def _projection(median_seconds: float) -> list[dict[str, float | int | str]]:
    rows = []
    for scope, fits in SEARCH_BUDGETS:
        rows.append(
            {
                "scope": scope,
                "fits": fits,
                "hours": median_seconds * fits / 3600,
            }
        )
    return rows


def _seconds(value: float) -> str:
    return f"{value:.3f}" if value < 10 else f"{value:.2f}"


def _duration(hours: float) -> str:
    if hours < 1:
        return f"{hours * 60:.1f} min"
    return f"{hours:.2f} h"
