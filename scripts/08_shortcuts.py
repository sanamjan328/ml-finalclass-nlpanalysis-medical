"""Blank one surface-cue family at a time on the 3,000-patient hold-out."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rexerr.config import load_base, load_rq1, load_rq2
from rexerr.eval.rq1 import sample_patients
from rexerr.eval.shortcuts import shortcut_drops
from rexerr.models.classifiers import build_classifier
from rexerr.selection.prepare import character_chi2_matrix
from rexerr.utils.io import write_json

N_PATIENTS = 3000
OUT = ROOT / "results" / "patients_3000"


class _FrozenViewModel:
    """Predict from text with a view, chi-squared filter, and classifier already fit."""

    def __init__(self, view, chi2_filter, classifier):
        self.view = view
        self.chi2_filter = chi2_filter
        self.classifier = classifier

    def predict(self, texts):
        matrix = self.chi2_filter.transform(self.view.transform(list(texts)))
        return self.classifier.predict(matrix)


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


def _render(result: dict) -> str:
    settings = result["settings"]
    lines = [
        "# Shortcut sample: cue families blanked at hold-out",
        "",
        f"Patients {settings['patients']:,}. Sentences {settings['rows']:,}. "
        f"Hold-out sentences {settings['holdout_rows']:,}. "
        f"View A, chi-squared k {settings['k']:,}, seed {settings['seed']}.",
        "The linear SVM is fit on the original training text. "
        "Each probe blanks one cue family in the hold-out sentences and scores that same SVM. "
        "The character view and the chi-squared filter stay as they were fit.",
        "The drop is the original hold-out macro-F1 minus the masked macro-F1.",
        "",
        "| Family | Rows with cue | Rows cleared | Macro-F1 | Masked macro-F1 | Drop |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in result["drops"]:
        lines.append(
            f"| {row['family']} | {row['rows_with_cue']} | {row['rows_cleared']} | "
            f"{row['macro_f1']:.4f} | {row['masked_macro_f1']:.4f} | {row['drop']:.4f} |"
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
        columns=["text", "error_present", "subject_id"],
    )
    sample = sample_patients(frame, N_PATIENTS, config.runtime.seed)
    seed = config.runtime.seed
    k = int(rq2.chi2_k[0])
    texts = sample["text"].to_numpy()
    labels = sample["error_present"].to_numpy()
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
    classifier = build_classifier("linear_svc", {"C": 1.0}, seed=seed, n_jobs=config.runtime.n_jobs)
    classifier.fit(prepared.matrix[train_index], labels[train_index])
    model = _FrozenViewModel(prepared.view, prepared.chi2, classifier)
    drops = shortcut_drops(model, texts[holdout_index], labels[holdout_index])
    result = {
        "settings": {
            "patients": int(sample["subject_id"].nunique()),
            "rows": int(len(sample)),
            "holdout_rows": int(len(holdout_index)),
            "source_rows": int(len(frame)),
            "seed": seed,
            "k": int(prepared.chi2.k_),
            "view": "A",
            "classifier": "linear_svc",
            "view_fit_seconds": prepared.view_fit_seconds,
            "chi2_fit_seconds": prepared.chi2_fit_seconds,
            "config_hash": config.config_hash,
            "git_commit": _git_commit(),
        },
        "drops": [
            {
                "family": item.family,
                "macro_f1": item.macro_f1,
                "masked_macro_f1": item.masked_macro_f1,
                "drop": item.drop,
                "rows": item.rows,
                "rows_with_cue": item.rows_with_cue,
                "rows_cleared": item.rows_cleared,
            }
            for item in drops.values()
        ],
    }
    report_path = OUT / "shortcuts_sample.md"
    report_path.write_text(_render(result), encoding="utf-8")
    write_json(OUT / "08_shortcuts" / "summary.json", result)
    print(f"Wrote {report_path}")
    for row in result["drops"]:
        print(f"{row['family']}: drop {row['drop']:.4f} ({row['rows_with_cue']} sentences)")


if __name__ == "__main__":
    main()
