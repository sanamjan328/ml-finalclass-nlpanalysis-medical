"""Write reports/audit.md and a JSON record of the ReXErr-v1 audit."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rexerr.config import load_base
from rexerr.data.audit import build_audit, render_audit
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
    audit = build_audit(config)
    audit["meta"]["git_commit"] = _git_commit()
    report = render_audit(audit)
    report_path = config.paths.reports_dir / "audit.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")

    stamp = audit["meta"]["generated_at"].replace(":", "").replace("-", "")
    run_id = f"{stamp}-{audit['meta']['config_hash'][:8]}"
    record = {
        "run_id": run_id,
        "step": "01_audit",
        "config_hash": audit["meta"]["config_hash"],
        "seed": config.runtime.seed,
        "n_jobs": config.runtime.n_jobs,
        "git_commit": audit["meta"]["git_commit"],
        "metrics": audit,
    }
    results = config.paths.results_dir / "01_audit"
    write_json(results / f"{run_id}.json", record)
    write_json(results / "summary.json", record)
    train = audit["splits"]["train"]
    print(f"Wrote {report_path}")
    print(
        "Train rows {rows:,}; modeling {modeling:,}; omissions {omissions:,}; "
        "ceiling macro-F1 {ceiling:.4f}".format(
            rows=train["rows"],
            modeling=train["modeling_rows"],
            omissions=train["omissions"],
            ceiling=train["ceiling"]["ceiling_macro_f1"],
        )
    )


if __name__ == "__main__":
    main()
