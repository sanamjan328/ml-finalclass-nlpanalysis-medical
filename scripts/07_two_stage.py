"""Two-stage linear SVMs on one hold-out of the 3,000-patient sample."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rexerr.config import load_base, load_rq1, load_rq2
from rexerr.eval.rq1 import sample_patients
from rexerr.models.classifiers import build_classifier
from rexerr.models.two_stage import TwoStageModel
from rexerr.selection.prepare import character_chi2_matrix
from rexerr.utils.io import write_json

N_PATIENTS = 3000
OUT = ROOT / "results" / "patients_3000"


def _git_commit() -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return completed.stdout.strip() or None


def _per_type(y_true, y_pred, labels) -> list[dict]:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(labels),
        zero_division=0,
    )
    rows = []
    for index, label in enumerate(labels):
        rows.append(
            {
                "error_type": str(label),
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
        )
    return rows


def _render(result: dict) -> str:
    settings = result["settings"]
    scores = result["scores"]
    lines = [
        "# Two-stage sample: detector, then error type",
        "",
        f"Patients {settings['patients']:,}. Sentences {settings['rows']:,}. "
        f"View A, chi-squared k {settings['k']:,}, seed {settings['seed']}.",
        "Both stages are linear SVMs. The detector is fit on every training row. "
        "The type classifier is fit only on training rows labeled erroneous.",
        f"Training error types: {settings['n_train_types']}. "
        f"Hold-out error rows whose type was absent from training: {settings['unseen_holdout_errors']}.",
        "",
        f"Detection macro-F1 {scores['detection_macro_f1']:.4f}. "
        f"Erroneous recall {scores['erroneous_recall']:.4f}.",
        f"True errors {scores['true_errors']}. Flagged {scores['flagged']}. "
        f"Flagged true errors {scores['flagged_true_errors']}. "
        f"False alarms {scores['false_positive_flags']}. Missed errors {scores['missed_errors']}.",
        f"Type macro-F1 on true errors {scores['type_on_true_errors']:.4f}. "
        f"Type macro-F1 on flagged true errors {scores['type_on_flagged_errors']:.4f}.",
        "",
        "## Type scores on true errors",
        "",
        "| Error type | Support | Precision | Recall | F1 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in result["type_on_true_errors"]:
        lines.append(
            f"| {row['error_type']} | {row['support']} | {row['precision']:.4f} | "
            f"{row['recall']:.4f} | {row['f1']:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    config = load_base(ROOT)
    rq1 = load_rq1(ROOT)
    rq2 = load_rq2(ROOT)
    frame = pd.read_parquet(
        config.paths.interim_dir / "sentences_train.parquet",
        columns=["text", "error_present", "error_type", "subject_id"],
    )
    sample = sample_patients(frame, N_PATIENTS, config.runtime.seed)
    seed = config.runtime.seed
    k = int(rq2.chi2_k[0])
    texts = sample["text"].to_numpy()
    labels = sample["error_present"].to_numpy()
    types = sample["error_type"].to_numpy()
    groups = sample["subject_id"].to_numpy()
    print(
        f"Sampled {sample['subject_id'].nunique()} patients, {len(sample)} sentences. Seed {seed}.",
        flush=True,
    )
    prepared = character_chi2_matrix(
        texts,
        labels,
        groups,
        seed=seed,
        n_splits=config.cv.n_splits,
        k=k,
        min_df=rq1.min_df,
        ngram_range=tuple(rq1.views["A"]["ngram_range"]),
    )
    train_index = prepared.fold.train_index
    holdout_index = prepared.fold.test_index
    model = TwoStageModel(
        build_classifier("linear_svc", {"C": 1.0}, seed=seed, n_jobs=config.runtime.n_jobs),
        build_classifier("linear_svc", {"C": 1.0}, seed=seed, n_jobs=config.runtime.n_jobs),
    )
    model.fit(
        prepared.matrix[train_index],
        labels[train_index],
        types[train_index],
    )
    scores = model.evaluate(
        prepared.matrix[holdout_index],
        labels[holdout_index],
        types[holdout_index],
    )
    _, type_pred = model.predict(prepared.matrix[holdout_index])
    hold_labels = labels[holdout_index]
    hold_types = types[holdout_index]
    true_errors = hold_labels == 1
    trained = set(model.type_labels_)
    unseen = int(sum(str(label) not in trained for label in hold_types[true_errors]))
    per_type = _per_type(hold_types[true_errors], type_pred[true_errors], model.type_labels_)
    result = {
        "settings": {
            "patients": int(sample["subject_id"].nunique()),
            "rows": int(len(sample)),
            "source_rows": int(len(frame)),
            "train_rows": int(len(train_index)),
            "holdout_rows": int(len(holdout_index)),
            "seed": seed,
            "k": int(prepared.chi2.k_),
            "view": "A",
            "detector": "linear_svc",
            "typer": "linear_svc",
            "n_train_types": len(model.type_labels_),
            "train_types": list(model.type_labels_),
            "unseen_holdout_errors": unseen,
            "view_fit_seconds": prepared.view_fit_seconds,
            "chi2_fit_seconds": prepared.chi2_fit_seconds,
            "config_hash": config.config_hash,
            "git_commit": _git_commit(),
        },
        "scores": {
            "detection_macro_f1": scores.detection_macro_f1,
            "erroneous_recall": scores.erroneous_recall,
            "type_on_true_errors": scores.type_on_true_errors,
            "type_on_flagged_errors": scores.type_on_flagged_errors,
            "true_errors": scores.true_errors,
            "flagged": scores.flagged,
            "flagged_true_errors": scores.flagged_true_errors,
            "false_positive_flags": scores.false_positive_flags,
            "missed_errors": scores.missed_errors,
        },
        "type_on_true_errors": per_type,
    }
    report_path = OUT / "two_stage_sample.md"
    report_path.write_text(_render(result), encoding="utf-8")
    write_json(OUT / "07_two_stage" / "summary.json", result)
    print(f"Wrote {report_path}")
    print(
        f"Detection macro-F1 {scores.detection_macro_f1:.4f}. "
        f"Type on true errors {scores.type_on_true_errors:.4f}. "
        f"Type on flagged errors {scores.type_on_flagged_errors:.4f}."
    )


if __name__ == "__main__":
    main()
