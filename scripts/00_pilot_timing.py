"""Time chi-squared filtering and linear SVM fits on a patient sample."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rexerr.config import load_base, load_rq1, load_rq2
from rexerr.eval.rq1 import sample_patients
from rexerr.selection.pilot import FAST_PILOT_FITS, FULL_PILOT_FITS, render_pilot, run_timing_pilot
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
    n_fits = FAST_PILOT_FITS if config.runtime.fast else FULL_PILOT_FITS
    print(
        f"Sampled {sample['subject_id'].nunique()} patients, {len(sample)} sentences. "
        f"Timing {n_fits} linear SVM fits at k={rq2.chi2_k[0]}.",
        flush=True,
    )
    result = run_timing_pilot(
        sample["text"],
        sample["error_present"].to_numpy(),
        sample["subject_id"].to_numpy(),
        k=rq2.chi2_k[0],
        n_fits=n_fits,
        seed=config.runtime.seed,
        n_splits=config.cv.n_splits,
        min_df=rq1.min_df,
        ngram_range=tuple(rq1.views["A"]["ngram_range"]),
        n_jobs=config.runtime.n_jobs,
        source_rows=len(frame),
    )
    result["settings"]["config_hash"] = config.config_hash
    result["settings"]["fast"] = config.runtime.fast
    result["settings"]["git_commit"] = _git_commit()
    report = render_pilot(result)
    report_path = OUT / "pilot_timing.md"
    report_path.write_text(report, encoding="utf-8")
    write_json(OUT / "00_pilot" / "summary.json", result)
    print(f"Wrote {report_path}")
    print(
        f"Median linear SVM fit {_seconds(result['linear_svc']['median_seconds'])} s "
        f"on {result['settings']['k_used']} features. "
        f"Logistic L2 converged={result['logistic_l2']['converged']} "
        f"({result['logistic_l2']['n_iter']} / {result['logistic_l2']['max_iter']})."
    )


def _seconds(value: float) -> str:
    return f"{value:.3f}" if value < 10 else f"{value:.2f}"


if __name__ == "__main__":
    main()
