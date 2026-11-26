"""Equal-count baselines and the other classifiers on the saved RQ2 masks."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rexerr.config import load_base, load_rq1, load_rq2
from rexerr.eval.rq1 import sample_patients
from rexerr.models.classifiers import CLASSIFIER_NAMES
from rexerr.selection.baselines import baseline_rankings
from rexerr.selection.bias import mask_gaps, render_baselines, score_classifier
from rexerr.selection.fitness import FitnessEvaluator
from rexerr.selection.prepare import character_chi2_matrix
from rexerr.selection.rq2 import METHOD_NAMES
from rexerr.utils.io import write_json
from rexerr.utils.seeds import seed_sequence

N_PATIENTS = 3000
OUT = ROOT / "results" / "patients_3000"
BASELINE_SOURCES = ("chi2", "mutual_info", "l1_logistic")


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


def _saved_masks(path: Path) -> dict[int, dict[str, np.ndarray]]:
    saved = json.loads(path.read_text(encoding="utf-8"))
    masks = {}
    for record in saved["seeds"]:
        masks[int(record["seed"])] = {
            name: np.asarray(record["methods"][name]["mask"], dtype=int)
            for name in METHOD_NAMES
        }
    return masks


def _score_mask(name, mask, x_train, y_train, x_holdout, y_holdout, seed, n_jobs) -> dict:
    scored = {}
    for classifier in CLASSIFIER_NAMES:
        print(f"  {name} / {classifier}", flush=True)
        scored[classifier] = score_classifier(
            classifier,
            x_train,
            y_train,
            x_holdout,
            y_holdout,
            mask,
            seed=seed,
            n_jobs=n_jobs,
        )
    return scored


def _attach_gaps(raw_scores: dict[str, dict]) -> dict[str, dict]:
    gaps = mask_gaps(
        {name: {model: item["macro_f1"] for model, item in models.items()} for name, models in raw_scores.items()}
    )
    attached = {}
    for name, models in raw_scores.items():
        attached[name] = {}
        for model, item in models.items():
            attached[name][model] = {**gaps[name][model], "converged": item["converged"], "iterations": item["iterations"]}
    return attached


def run_seed(texts, labels, groups, masks, *, seed, n_splits, k, min_df, ngram_range, n_jobs, rq2) -> dict:
    prepared = character_chi2_matrix(
        texts,
        labels,
        groups,
        seed=seed,
        n_splits=n_splits,
        k=k,
        min_df=min_df,
        ngram_range=ngram_range,
    )
    evaluator = FitnessEvaluator.from_rq2(
        prepared.matrix,
        labels,
        groups,
        rq2,
        seed=seed,
        n_splits=n_splits,
        n_jobs=n_jobs,
    )
    width = int(prepared.matrix.shape[1])
    for name, mask in masks.items():
        if len(mask) != width:
            raise ValueError(f"Seed {seed} {name} mask has length {len(mask)}, expected {width}")
    x_train, y_train = evaluator.training_block()
    x_holdout = prepared.matrix[evaluator.holdout_index_]
    y_holdout = np.asarray(labels)[evaluator.holdout_index_]
    counts = [int(mask.sum()) for mask in masks.values()]
    print(f"Seed {seed}: ranking baselines at counts {counts}", flush=True)
    ranking = baseline_rankings(x_train, y_train, counts, seed=seed, n_jobs=n_jobs)
    named_masks = {"all_k": np.ones(width, dtype=bool)}
    selected = {"all_k": width}
    sources = {"all_k": "all_k"}
    for method, mask in masks.items():
        named_masks[method] = mask.astype(bool)
        selected[method] = int(mask.sum())
        sources[method] = "search"
        equal = ranking.masks_by_count[selected[method]]
        for source in BASELINE_SOURCES:
            key = f"{method}_{source}"
            named_masks[key] = equal[source].mask
            selected[key] = int(equal[source].selected)
            sources[key] = source
    raw_scores = {}
    for name, mask in named_masks.items():
        raw_scores[name] = _score_mask(
            name, mask, x_train, y_train, x_holdout, y_holdout, seed, n_jobs
        )
    scored = _attach_gaps(raw_scores)
    return {
        "seed": int(seed),
        "rows": int(prepared.matrix.shape[0]),
        "k_used": int(prepared.chi2.k_),
        "l1_iterations": ranking.l1_iterations,
        "l1_converged": ranking.l1_converged,
        "masks": [
            {
                "name": name,
                "source": sources[name],
                "selected": selected[name],
                "classifiers": scored[name],
            }
            for name in named_masks
        ],
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    config = load_base(ROOT)
    rq1 = load_rq1(ROOT)
    rq2 = load_rq2(ROOT)
    saved_path = OUT / "04_rq2" / "summary.json"
    saved = _saved_masks(saved_path)
    frame = pd.read_parquet(
        config.paths.interim_dir / "sentences_train.parquet",
        columns=["text", "error_present", "subject_id"],
    )
    sample = sample_patients(frame, N_PATIENTS, config.runtime.seed)
    seeds = seed_sequence(config.runtime.seed, config.runtime.active_n_seeds(rq2.fast_n_seeds))
    if list(saved) != list(seeds):
        raise ValueError(f"Saved masks cover seeds {list(saved)}, expected {list(seeds)}")
    k = int(rq2.chi2_k[0])
    print(
        f"Sampled {sample['subject_id'].nunique()} patients, {len(sample)} sentences. "
        f"Seeds {seeds}.",
        flush=True,
    )
    texts = sample["text"].to_numpy()
    labels = sample["error_present"].to_numpy()
    groups = sample["subject_id"].to_numpy()
    records = []
    checkpoint = OUT / "05_rq2_baselines" / "summary.json"
    started = time.perf_counter()
    for seed in seeds:
        records.append(
            run_seed(
                texts,
                labels,
                groups,
                saved[seed],
                seed=seed,
                n_splits=config.cv.n_splits,
                k=k,
                min_df=rq1.min_df,
                ngram_range=tuple(rq1.views["A"]["ngram_range"]),
                n_jobs=config.runtime.n_jobs,
                rq2=rq2,
            )
        )
        write_json(checkpoint, {"seeds": records})
    result = {
        "settings": {
            "patients": int(sample["subject_id"].nunique()),
            "rows": int(len(sample)),
            "source_rows": int(len(frame)),
            "seeds": seeds,
            "k": k,
            "view": "A",
            "classifiers": list(CLASSIFIER_NAMES),
            "mask_source": str(saved_path.relative_to(ROOT)),
            "fast": config.runtime.fast,
            "n_jobs": config.runtime.n_jobs,
            "config_hash": config.config_hash,
            "git_commit": _git_commit(),
            "elapsed_seconds": time.perf_counter() - started,
        },
        "seeds": records,
    }
    report_path = OUT / "rq2_baselines.md"
    report_path.write_text(render_baselines(result), encoding="utf-8")
    write_json(checkpoint, result)
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
