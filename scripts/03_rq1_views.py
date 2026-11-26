"""Compare views A, B, and C on a patient sample of the training detection table."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rexerr.config import load_base, load_rq1
from rexerr.eval.rq1 import render_rq1, run_rq1, sample_patients
from rexerr.utils.io import write_json

N_PATIENTS = 3000
OUT = ROOT / "results" / "patients_3000"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    config = load_base(ROOT)
    rq1 = load_rq1(ROOT)
    train_path = config.paths.interim_dir / "sentences_train.parquet"
    frame = pd.read_parquet(
        train_path,
        columns=["text", "error_present", "subject_id", "error_type"],
    )
    sample = sample_patients(frame, N_PATIENTS, config.runtime.seed)
    print(
        f"Sampled {sample['subject_id'].nunique()} patients, {len(sample)} sentences",
        flush=True,
    )
    result = run_rq1(
        sample,
        n_splits=rq1.evaluation["n_splits"],
        seed=config.runtime.seed,
        n_resamples=rq1.bootstrap_resamples(config.runtime.fast),
        confidence=float(rq1.evaluation["confidence"]),
        min_df=rq1.min_df,
        merges=int(rq1.views["B"]["merges"]),
        char_ngram_range=tuple(rq1.views["A"]["ngram_range"]),
        bpe_ngram_range=tuple(rq1.views["B"]["ngram_range"]),
        h1b_types=tuple(rq1.hypotheses["h1b_types"]),
        gain_pp=float(rq1.hypotheses["h1a_gain_pp"]),
        n_jobs=config.runtime.n_jobs,
        verbose=True,
    )
    result["settings"]["config_hash"] = config.config_hash
    result["settings"]["fast"] = config.runtime.fast
    report = render_rq1(result)
    report_path = OUT / "rq1_sample.md"
    report_path.write_text(report, encoding="utf-8")
    write_json(OUT / "03_rq1" / "summary.json", result)
    print(f"Wrote {report_path}")
    for name, block in result["h1a"].items():
        print(
            f"{name}: C - {block['best_single']} = {block['gain']:.4f} "
            f"[{block['ci_low']:.4f}, {block['ci_high']:.4f}] supported={block['supported']}"
        )


if __name__ == "__main__":
    main()
