"""RQ2 search on a patient sample: view A, one k, and the fast seed budget."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rexerr.config import load_base, load_rq1, load_rq2
from rexerr.eval.rq1 import sample_patients
from rexerr.eval.stability import stability_by_method
from rexerr.selection.rq2 import METHOD_NAMES, render_rq2, run_one_seed, summarize_seeds
from rexerr.utils.io import write_json
from rexerr.utils.seeds import seed_sequence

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
    n_seeds = config.runtime.active_n_seeds(rq2.fast_n_seeds)
    seeds = seed_sequence(config.runtime.seed, n_seeds)
    k = int(rq2.chi2_k[0])
    print(
        f"Sampled {sample['subject_id'].nunique()} patients, {len(sample)} sentences. "
        f"Seeds {seeds}. k={k}.",
        flush=True,
    )
    texts = sample["text"].to_numpy()
    labels = sample["error_present"].to_numpy()
    groups = sample["subject_id"].to_numpy()
    records = []
    checkpoint = OUT / "04_rq2" / "summary.json"
    for seed in seeds:
        record = run_one_seed(
            texts,
            labels,
            groups,
            rq2,
            seed=seed,
            n_splits=config.cv.n_splits,
            k=k,
            min_df=rq1.min_df,
            ngram_range=tuple(rq1.views["A"]["ngram_range"]),
            n_jobs=config.runtime.n_jobs,
            tolerance_pp=rq2.tolerance_pp,
            verbose=True,
        )
        records.append(record)
        write_json(checkpoint, {"seeds": records})
    result = {
        "settings": {
            "patients": int(sample["subject_id"].nunique()),
            "rows": int(len(sample)),
            "source_rows": int(len(frame)),
            "seeds": seeds,
            "k": k,
            "view": "A",
            "ngram_range": list(rq1.views["A"]["ngram_range"]),
            "min_df": rq1.min_df,
            "n_agents": rq2.n_agents,
            "n_iterations": rq2.n_iterations,
            "n_evaluations": rq2.n_evaluations,
            "bit_probability": float(rq2.initialization["bit_probability"]),
            "tolerance_pp": rq2.tolerance_pp,
            "fast": config.runtime.fast,
            "n_jobs": config.runtime.n_jobs,
            "config_hash": config.config_hash,
            "git_commit": _git_commit(),
        },
        "seeds": records,
        "summary": summarize_seeds(records, rq2.tolerance_pp),
        "stability": stability_by_method(records, METHOD_NAMES),
    }
    report = render_rq2(result)
    report_path = OUT / "rq2_sample.md"
    report_path.write_text(report, encoding="utf-8")
    write_json(checkpoint, result)
    print(f"Wrote {report_path}")
    for name, block in result["summary"].items():
        gap = block["median_gap_vs_all_k"]
        gap_text = "none" if gap is None else f"{gap:.4f}"
        print(
            f"{name}: median gap vs all-k {gap_text}, "
            f"within 1 pp {block['within_tolerance']}, failures {block['failures']}"
        )


if __name__ == "__main__":
    main()
