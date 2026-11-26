"""Time the five classifiers on one chi-squared view of the patient sample."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rexerr.config import load_base, load_rq1, load_rq2
from rexerr.eval.rq1 import sample_patients
from rexerr.eval.rq3 import render_rq3, time_classifiers
from rexerr.models.classifiers import CLASSIFIER_NAMES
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
    timed = time_classifiers(
        CLASSIFIER_NAMES,
        prepared.matrix[train_index],
        labels[train_index],
        prepared.matrix[holdout_index],
        labels[holdout_index],
        seed=seed,
        n_jobs=config.runtime.n_jobs,
    )
    result = {
        "settings": {
            "patients": int(sample["subject_id"].nunique()),
            "rows": int(len(sample)),
            "source_rows": int(len(frame)),
            "train_rows": int(len(train_index)),
            "holdout_rows": int(len(holdout_index)),
            "seed": seed,
            "k": int(prepared.chi2.k_),
            "k_requested": int(prepared.chi2.k_requested_),
            "n_features_in": int(prepared.chi2.n_features_in_),
            "view": "A",
            "ngram_range": list(rq1.views["A"]["ngram_range"]),
            "min_df": rq1.min_df,
            "view_fit_seconds": prepared.view_fit_seconds,
            "chi2_fit_seconds": prepared.chi2_fit_seconds,
            "fast": config.runtime.fast,
            "n_jobs": config.runtime.n_jobs,
            "config_hash": config.config_hash,
            "git_commit": _git_commit(),
        },
        **timed,
    }
    report_path = OUT / "rq3_sample.md"
    report_path.write_text(render_rq3(result), encoding="utf-8")
    write_json(OUT / "06_rq3" / "summary.json", result)
    print(f"Wrote {report_path}")
    print("Front: " + ", ".join(result["front"]))


if __name__ == "__main__":
    main()
