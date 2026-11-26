"""Draw the sample figures from the summaries already on disk."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rexerr.config import load_base
from rexerr.eval.figures import (
    save_cue_drops,
    save_equal_count,
    save_pareto,
    save_rq1,
    save_search_gaps,
    save_type_f1,
)

OUT = ROOT / "results" / "patients_3000"
SUMMARIES = {
    "rq1": "03_rq1/summary.json",
    "rq2": "04_rq2/summary.json",
    "baselines": "05_rq2_baselines/summary.json",
    "rq3": "06_rq3/summary.json",
    "two_stage": "07_two_stage/summary.json",
    "shortcuts": "08_shortcuts/summary.json",
}


def _load(directory: Path, name: str) -> dict:
    path = directory / SUMMARIES[name]
    if not path.is_file():
        raise FileNotFoundError(f"Missing saved summary: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _index(figure_dir: Path) -> str:
    names = [
        ("rq1_macro_f1.png", "RQ1 macro-F1 for each view and classifier on the 3,000-patient sample."),
        ("rq2_search_gaps.png", "Linear SVM macro-F1 gap versus all 2,000 columns, for the two saved seeds."),
        ("rq2_equal_count.png", "The same gap for each search mask and its equal-count chi-squared, mutual-information, and L1 baselines."),
        ("rq3_pareto.png", "Macro-F1 against inference time. Circles are on the front."),
        ("two_stage_types.png", "Type F1 on the hold-out sentences that are truly erroneous."),
        ("shortcut_drops.png", "Hold-out macro-F1 drop after blanking one cue family. Drop is the original score minus the masked score."),
    ]
    lines = [
        "# Sample figures",
        "",
        "These charts read the JSON summaries already saved for the 3,000-patient sample. "
        "The signed-rank test waits for 20 seeds; these two seeds are drawn as separate bars.",
        "",
    ]
    for filename, caption in names:
        lines.append(f"![{caption}](figures/{filename})")
        lines.append("")
        lines.append(caption)
        lines.append("")
    lines.append(f"Files are in `{figure_dir}`.")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    config = load_base(ROOT)
    results = OUT
    figure_dir = OUT / "figures"
    save_rq1(_load(results, "rq1"), figure_dir / "rq1_macro_f1.png")
    save_search_gaps(_load(results, "rq2"), figure_dir / "rq2_search_gaps.png")
    save_equal_count(_load(results, "baselines"), figure_dir / "rq2_equal_count.png")
    save_pareto(_load(results, "rq3"), figure_dir / "rq3_pareto.png")
    save_type_f1(_load(results, "two_stage"), figure_dir / "two_stage_types.png")
    save_cue_drops(_load(results, "shortcuts"), figure_dir / "shortcut_drops.png")
    index = OUT / "sample_figures.md"
    index.write_text(_index(figure_dir), encoding="utf-8")
    print(f"Wrote {index}")


if __name__ == "__main__":
    main()
