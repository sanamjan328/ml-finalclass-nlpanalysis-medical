"""Write cleaned detection tables to data/interim."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rexerr.config import load_base
from rexerr.data.clean import clean_from_config, write_interim
from rexerr.utils.io import write_json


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
    config = load_base(ROOT)
    cleaned = clean_from_config(config)
    paths = write_interim(cleaned, config.paths.interim_dir)
    record = {
        "step": "02_clean",
        "config_hash": config.config_hash,
        "seed": config.runtime.seed,
        "n_jobs": config.runtime.n_jobs,
        "git_commit": _git_commit(),
        "paths": {name: str(path.relative_to(config.root)) for name, path in paths.items()},
        "metrics": cleaned.summary,
    }
    results = config.paths.results_dir / "02_clean"
    write_json(results / "summary.json", record)
    train_rows = cleaned.summary["detection_rows"]["train"]
    removed = cleaned.summary["exact_duplicates_removed"]["train"]
    omissions = sum(cleaned.summary["omissions"].values())
    flagged = cleaned.summary["exact_duplicates_flagged"]["test"]
    print(f"Wrote {config.paths.interim_dir}")
    print(
        f"Train detection rows {train_rows:,}; train duplicates removed {removed:,}; "
        f"omissions held out {omissions:,}; test duplicates flagged {flagged:,}"
    )


if __name__ == "__main__":
    main()
