"""View A / B / C comparison on out-of-fold predictions.

Each fold fits its vectorizer and its classifier on that fold's training
patients. The bootstrap resamples patients from the pooled out-of-fold rows.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import FeatureUnion

from rexerr.eval.bootstrap import paired_patient_bootstrap
from rexerr.eval.metrics import detection_scores, macro_f1
from rexerr.data.splits import iter_folds
from rexerr.features.bpe_view import BpeNgramView
from rexerr.features.char_view import CharNgramView
from rexerr.models.classifiers import build_classifier

VIEW_NAMES = ("A", "B", "C")
SAMPLE_CLASSIFIERS = ("linear_svc", "logistic_l2", "complement_nb")
FIXED_PARAMS = {
    "linear_svc": {"C": 1.0},
    "logistic_l2": {"C": 1.0},
    "complement_nb": {"alpha": 1.0},
}


def sample_patients(frame: pd.DataFrame, n_patients: int, seed: int) -> pd.DataFrame:
    """Keep every sentence from ``n_patients`` randomly chosen patients."""
    patients = frame["subject_id"].drop_duplicates().to_numpy()
    if n_patients > len(patients):
        raise ValueError(f"Asked for {n_patients} patients, and the table has {len(patients)}")
    chosen = np.random.default_rng(seed).choice(patients, size=n_patients, replace=False)
    return frame.loc[frame["subject_id"].isin(set(chosen))].reset_index(drop=True)


def _make_view(
    name: str,
    *,
    min_df: int,
    merges: int,
    min_frequency: int,
    char_ngram_range: tuple[int, int],
    bpe_ngram_range: tuple[int, int],
):
    if name == "A":
        return CharNgramView(ngram_range=char_ngram_range, min_df=min_df, sublinear_tf=True)
    if name == "B":
        return BpeNgramView(
            merges=merges,
            ngram_range=bpe_ngram_range,
            min_df=min_df,
            sublinear_tf=True,
            min_frequency=min_frequency,
        )
    if name == "C":
        return FeatureUnion(
            [
                ("char", _make_view(
                    "A",
                    min_df=min_df,
                    merges=merges,
                    min_frequency=min_frequency,
                    char_ngram_range=char_ngram_range,
                    bpe_ngram_range=bpe_ngram_range,
                )),
                ("bpe", _make_view(
                    "B",
                    min_df=min_df,
                    merges=merges,
                    min_frequency=min_frequency,
                    char_ngram_range=char_ngram_range,
                    bpe_ngram_range=bpe_ngram_range,
                )),
            ]
        )
    raise ValueError(f"View must be one of {VIEW_NAMES}")


def _recall_difference(y: np.ndarray, left: np.ndarray, right: np.ndarray, rows: np.ndarray, mask: np.ndarray) -> float | None:
    chosen = rows[mask[rows]]
    if len(chosen) == 0:
        return None
    recall_left = float((left[chosen] == 1).mean())
    recall_right = float((right[chosen] == 1).mean())
    return recall_left - recall_right


def run_rq1(
    frame: pd.DataFrame,
    *,
    classifiers: tuple[str, ...] = SAMPLE_CLASSIFIERS,
    n_splits: int = 5,
    seed: int = 0,
    n_resamples: int = 200,
    confidence: float = 0.95,
    min_df: int = 5,
    merges: int = 8000,
    min_frequency: int = 2,
    char_ngram_range: tuple[int, int] = (2, 5),
    bpe_ngram_range: tuple[int, int] = (1, 3),
    h1b_types: tuple[str, ...] = ("Add typo", "Change to homophone"),
    gain_pp: float = 1.0,
    n_jobs: int = 1,
    verbose: bool = False,
) -> dict[str, Any]:
    """Fit each view inside each training fold and score the held-out patients."""
    texts = frame["text"].astype(str).tolist()
    y = frame["error_present"].to_numpy()
    groups = frame["subject_id"].to_numpy()
    error_type = frame["error_type"].astype(str).to_numpy()
    label_counts = {str(label): int((y == label).sum()) for label in (0, 1, 2)}
    for label, count in label_counts.items():
        if count < n_splits:
            raise ValueError(f"Label {label} has {count} rows, which is below {n_splits} folds")

    folds = iter_folds(y, groups, n_splits=n_splits, shuffle=True, seed=seed)
    oof = {
        (view_name, clf_name): np.empty(len(frame), dtype=int)
        for view_name in VIEW_NAMES
        for clf_name in classifiers
    }
    fold_scores: dict[tuple[str, str], list[float]] = {key: [] for key in oof}
    for fold in folds:
        train_text = [texts[index] for index in fold.train_index]
        y_train = y[fold.train_index]
        for view_name in VIEW_NAMES:
            view = _make_view(
                view_name,
                min_df=min_df,
                merges=merges,
                min_frequency=min_frequency,
                char_ngram_range=char_ngram_range,
                bpe_ngram_range=bpe_ngram_range,
            )
            view.fit(train_text)
            x_train = view.transform(train_text)
            x_test = view.transform([texts[index] for index in fold.test_index])
            for clf_name in classifiers:
                if verbose:
                    print(f"fold {fold.fold + 1}/{n_splits} view {view_name} {clf_name}", flush=True)
                model = build_classifier(
                    clf_name,
                    FIXED_PARAMS[clf_name],
                    seed=seed,
                    n_jobs=n_jobs,
                )
                model.fit(x_train, y_train)
                predicted = np.asarray(model.predict(x_test))
                oof[(view_name, clf_name)][fold.test_index] = predicted
                fold_scores[(view_name, clf_name)].append(macro_f1(y[fold.test_index], predicted))

    scores: dict[str, dict[str, Any]] = {}
    h1a: dict[str, Any] = {}
    h1b: dict[str, Any] = {}
    threshold = gain_pp / 100.0
    type_masks = {name: error_type == name for name in h1b_types}
    pooled_mask = np.zeros(len(frame), dtype=bool)
    for mask in type_masks.values():
        pooled_mask |= mask
    pooled_mask &= y == 1

    for clf_name in classifiers:
        scores[clf_name] = {}
        for view_name in VIEW_NAMES:
            predicted = oof[(view_name, clf_name)]
            block = detection_scores(y, predicted)
            block["fold_macro_f1"] = [float(value) for value in fold_scores[(view_name, clf_name)]]
            scores[clf_name][view_name] = block
        best_single = max(("A", "B"), key=lambda view_name: scores[clf_name][view_name]["macro_f1"])
        pred_c = oof[("C", clf_name)]
        pred_best = oof[(best_single, clf_name)]

        def gain(rows: np.ndarray, pred_left=pred_c, pred_right=pred_best) -> float:
            return macro_f1(y[rows], pred_left[rows]) - macro_f1(y[rows], pred_right[rows])

        gain_ci = paired_patient_bootstrap(
            groups,
            gain,
            n_resamples=n_resamples,
            seed=seed,
            confidence=confidence,
        )
        h1a[clf_name] = {
            "best_single": best_single,
            "best_single_macro_f1": scores[clf_name][best_single]["macro_f1"],
            "combined_macro_f1": scores[clf_name]["C"]["macro_f1"],
            "gain": gain_ci["point"],
            "ci_low": gain_ci["ci_low"],
            "ci_high": gain_ci["ci_high"],
            "threshold": threshold,
            "supported": bool(
                gain_ci["point"] is not None
                and gain_ci["ci_low"] is not None
                and gain_ci["point"] >= threshold
                and gain_ci["ci_low"] > 0
            ),
            "n_used": gain_ci["n_used"],
            "method": gain_ci["method"],
        }
        pred_a = oof[("A", clf_name)]
        pred_b = oof[("B", clf_name)]
        h1b[clf_name] = {
            "pooled": _h1b_block(y, pred_a, pred_b, groups, pooled_mask, n_resamples, seed, confidence),
            "by_type": {
                name: _h1b_block(
                    y,
                    pred_a,
                    pred_b,
                    groups,
                    type_masks[name] & (y == 1),
                    n_resamples,
                    seed,
                    confidence,
                )
                for name in h1b_types
            },
        }

    return {
        "sample": {
            "rows": int(len(frame)),
            "patients": int(pd.Series(groups).nunique()),
            "label_counts": label_counts,
            "h1b_rows": {name: int((type_masks[name] & (y == 1)).sum()) for name in h1b_types},
        },
        "settings": {
            "classifiers": list(classifiers),
            "fixed_params": FIXED_PARAMS,
            "n_splits": n_splits,
            "seed": seed,
            "n_resamples": n_resamples,
            "confidence": confidence,
            "min_df": min_df,
            "merges": merges,
            "min_frequency": min_frequency,
            "char_ngram_range": list(char_ngram_range),
            "bpe_ngram_range": list(bpe_ngram_range),
            "gain_pp": gain_pp,
            "n_jobs": n_jobs,
            "lightgbm": "omitted; it is fit only after the chi-squared filter",
        },
        "scores": scores,
        "h1a": h1a,
        "h1b": h1b,
    }


def _h1b_block(y, pred_a, pred_b, groups, mask, n_resamples, seed, confidence) -> dict[str, Any]:
    def difference(rows: np.ndarray) -> float | None:
        return _recall_difference(y, pred_a, pred_b, rows, mask)

    interval = paired_patient_bootstrap(
        groups,
        difference,
        n_resamples=n_resamples,
        seed=seed,
        confidence=confidence,
    )
    return {
        "rows": int(mask.sum()),
        "recall_difference": interval["point"],
        "ci_low": interval["ci_low"],
        "ci_high": interval["ci_high"],
        "supported": bool(interval["ci_low"] is not None and interval["ci_low"] > 0),
        "n_used": interval["n_used"],
        "method": interval["method"],
    }


def render_rq1(result: dict[str, Any]) -> str:
    """Markdown table of the sample comparison."""
    sample = result["sample"]
    settings = result["settings"]
    lines = [
        "# RQ1 sample: character, BPE, and concatenated views",
        "",
        f"Patients {sample['patients']:,}. Sentences {sample['rows']:,}.",
        f"Seed {settings['seed']}. {settings['n_splits']} grouped folds. "
        f"{settings['n_resamples']} patient-bootstrap resamples. "
        f"The interval is the percentile interval at confidence {settings['confidence']}.",
        "",
        "Hyperparameters are fixed at C = 1 and ComplementNB alpha = 1. "
        "LightGBM is omitted here because it is fit only on chi-squared-filtered features. "
        f"H1a requires a gain of {settings['gain_pp']:g} percentage point or more, "
        "and a percentile interval whose lower end is above zero.",
        "",
        "## Macro-F1",
        "",
        "| Classifier | A | B | C | Erroneous recall A | Erroneous recall B | Erroneous recall C |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for clf_name, views in result["scores"].items():
        lines.append(
            "| {name} | {a:.4f} | {b:.4f} | {c:.4f} | {ra:.4f} | {rb:.4f} | {rc:.4f} |".format(
                name=clf_name,
                a=views["A"]["macro_f1"],
                b=views["B"]["macro_f1"],
                c=views["C"]["macro_f1"],
                ra=views["A"]["erroneous_recall"],
                rb=views["B"]["erroneous_recall"],
                rc=views["C"]["erroneous_recall"],
            )
        )
    lines.extend(["", "## H1a: concatenated view minus the better single view", ""])
    lines.append("| Classifier | Best single | Gain | 95% CI low | 95% CI high | Supported |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for clf_name, block in result["h1a"].items():
        lines.append(
            f"| {clf_name} | {block['best_single']} | {_fmt(block['gain'])} | "
            f"{_fmt(block['ci_low'])} | {_fmt(block['ci_high'])} | {block['supported']} |"
        )
    lines.extend(
        [
            "",
            "## H1b: character recall minus BPE recall on typo and homophone sentences",
            "",
            "| Classifier | Slice | Rows | Recall difference | 95% CI low | 95% CI high | Supported |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for clf_name, block in result["h1b"].items():
        lines.append(_h1b_row(clf_name, "pooled", block["pooled"]))
        for name, type_block in block["by_type"].items():
            lines.append(_h1b_row(clf_name, name, type_block))
    lines.extend(
        [
            "",
            "Label counts in the sample: "
            + ", ".join(f"{label} = {count:,}" for label, count in sample["label_counts"].items())
            + ".",
            "",
            "H1b row counts: "
            + ", ".join(f"{name} = {count:,}" for name, count in sample["h1b_rows"].items())
            + ".",
            "",
        ]
    )
    return "\n".join(lines)


def _fmt(value: object) -> str:
    if value is None:
        return ""
    return f"{float(value):.4f}"


def _h1b_row(clf_name: str, slice_name: str, block: dict[str, Any]) -> str:
    difference_text = _fmt(block["recall_difference"])
    low_text = _fmt(block["ci_low"])
    high_text = _fmt(block["ci_high"])
    return (
        f"| {clf_name} | {slice_name} | {block['rows']} | {difference_text} | "
        f"{low_text} | {high_text} | {block['supported']} |"
    )
