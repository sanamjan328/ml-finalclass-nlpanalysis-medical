"""Charts for the sample results already written to disk.

Each extractor reads one saved summary. The plot functions write PNG files
and do not refit a model.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

METHOD_NAMES = ("bpso", "gwo", "random_search")
BASELINE_SOURCES = ("search", "chi2", "mutual_info", "l1_logistic")
COLORS = {
    "linear_svc": "#1f4e79",
    "logistic_l2": "#c47b2b",
    "logistic_l1": "#8c3a3a",
    "complement_nb": "#2f6f4e",
    "lgbm": "#6b4c7a",
    "bpso": "#1f4e79",
    "gwo": "#c47b2b",
    "random_search": "#2f6f4e",
    "A": "#1f4e79",
    "B": "#c47b2b",
    "C": "#2f6f4e",
}


def rq1_macro_f1(summary: dict) -> list[tuple[str, str, float]]:
    """``(classifier, view, macro-F1)`` in the saved order."""
    rows = []
    for classifier, views in summary["scores"].items():
        for view, block in views.items():
            rows.append((classifier, view, float(block["macro_f1"])))
    return rows


def search_gaps(summary: dict) -> list[tuple[int, str, float]]:
    """``(seed, method, gap versus all-k)`` for the linear SVM search."""
    rows = []
    for record in summary["seeds"]:
        for name in METHOD_NAMES:
            rows.append((int(record["seed"]), name, float(record["methods"][name]["gap_vs_all_k"])))
    return rows


def equal_count_gaps(summary: dict) -> list[tuple[int, str, str, float]]:
    """``(seed, method, source, linear-SVM gap versus all-k)``."""
    rows = []
    for record in summary["seeds"]:
        for mask in record["masks"]:
            source = mask["source"]
            if source == "all_k":
                continue
            method = mask["name"] if source == "search" else mask["name"][: -(len(source) + 1)]
            gap = float(mask["classifiers"]["linear_svc"]["gap_vs_all_k"])
            rows.append((int(record["seed"]), method, source, gap))
    return rows


def pareto_points(summary: dict) -> list[tuple[str, float, float, bool]]:
    """``(name, macro-F1, inference ms per 1,000, on the front)``."""
    return [
        (
            row["name"],
            float(row["macro_f1"]),
            float(row["inference_ms_per_thousand"]),
            bool(row["on_front"]),
        )
        for row in summary["classifiers"]
    ]


def type_f1_rows(summary: dict) -> list[tuple[str, float, int]]:
    """``(error type, F1, support)`` on the true errors."""
    return [
        (row["error_type"], float(row["f1"]), int(row["support"]))
        for row in summary["type_on_true_errors"]
    ]


def cue_drop_rows(summary: dict) -> list[tuple[str, float]]:
    """``(family, macro-F1 drop)`` after blanking that family."""
    return [(row["family"], float(row["drop"])) for row in summary["drops"]]


def save_rq1(summary: dict, path: Path) -> Path:
    rows = rq1_macro_f1(summary)
    classifiers = list(dict.fromkeys(classifier for classifier, _, _ in rows))
    views = list(dict.fromkeys(view for _, view, _ in rows))
    lookup = {(classifier, view): score for classifier, view, score in rows}
    _grouped_bars(
        path,
        categories=views,
        series={name: [lookup[(name, view)] for view in views] for name in classifiers},
        ylabel="Macro-F1",
        title="RQ1 sample: macro-F1 by view",
        ylim=(0, 1),
    )
    return path


def save_search_gaps(summary: dict, path: Path) -> Path:
    rows = search_gaps(summary)
    seeds = list(dict.fromkeys(seed for seed, _, _ in rows))
    lookup = {(seed, method): gap for seed, method, gap in rows}
    _grouped_bars(
        path,
        categories=list(METHOD_NAMES),
        series={str(seed): [lookup[(seed, method)] for method in METHOD_NAMES] for seed in seeds},
        ylabel="Macro-F1 gap versus all-k",
        title="RQ2 sample: linear SVM gap versus all 2,000 columns",
        zero_line=True,
    )
    return path


def save_equal_count(summary: dict, path: Path) -> Path:
    rows = equal_count_gaps(summary)
    seeds = list(dict.fromkeys(seed for seed, _, _, _ in rows))
    lookup = {(seed, method, source): gap for seed, method, source, gap in rows}
    source_labels = {
        "search": "search",
        "chi2": "chi-squared",
        "mutual_info": "mutual info",
        "l1_logistic": "L1",
    }
    method_labels = {"bpso": "BPSO", "gwo": "GWO", "random_search": "Random search"}
    figure, axes = plt.subplots(1, 3, figsize=(11.2, 4.2), sharey=True)
    positions = list(range(len(BASELINE_SOURCES)))
    width = 0.8 / max(len(seeds), 1)
    for axis, method in zip(axes, METHOD_NAMES):
        for index, seed in enumerate(seeds):
            offset = (index - (len(seeds) - 1) / 2) * width
            axis.bar(
                [position + offset for position in positions],
                [lookup[(seed, method, source)] for source in BASELINE_SOURCES],
                width=width,
                label=str(seed),
                color=COLORS.get(str(seed), f"C{index}"),
            )
        axis.axhline(0, color="#1a1a1a", linewidth=0.8)
        axis.set_xticks(positions, [source_labels[source] for source in BASELINE_SOURCES], fontsize=8)
        axis.set_title(method_labels[method])
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    axes[0].set_ylabel("Linear SVM macro-F1 gap versus all-k")
    axes[0].legend(frameon=False, title="Seed")
    figure.suptitle("Equal-count baselines on the saved search masks")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=140)
    plt.close(figure)
    return path


def save_pareto(summary: dict, path: Path) -> Path:
    points = pareto_points(summary)
    figure, axis = plt.subplots(figsize=(7.2, 4.6))
    offsets = {
        "linear_svc": (8, 6),
        "logistic_l2": (8, -14),
        "complement_nb": (8, 8),
        "logistic_l1": (8, -12),
        "lgbm": (-48, 8),
    }
    for name, macro_f1, latency, on_front in points:
        axis.scatter(
            latency,
            macro_f1,
            s=70,
            color=COLORS.get(name, "#333333"),
            zorder=3 if on_front else 2,
            edgecolor="#1a1a1a",
            linewidth=0.6,
            marker="o" if on_front else "D",
        )
        axis.annotate(
            name,
            (latency, macro_f1),
            textcoords="offset points",
            xytext=offsets.get(name, (6, 4)),
            fontsize=8,
        )
    axis.set_xlabel("Inference milliseconds per 1,000 sentences")
    axis.set_ylabel("Macro-F1")
    axis.set_title("Pareto front: circles are on the front")
    _finish(figure, axis, path)
    return path


def save_type_f1(summary: dict, path: Path) -> Path:
    rows = sorted(type_f1_rows(summary), key=lambda item: item[1])
    figure, axis = plt.subplots(figsize=(7.4, 5.2))
    axis.barh([row[0] for row in rows], [row[1] for row in rows], color="#1f4e79")
    axis.set_xlim(0, 1)
    axis.set_xlabel("F1 on true errors")
    axis.set_title("Two-stage sample: error type on true errors")
    _finish(figure, axis, path)
    return path


def save_cue_drops(summary: dict, path: Path) -> Path:
    rows = cue_drop_rows(summary)
    figure, axis = plt.subplots(figsize=(6.4, 4.2))
    axis.bar([row[0] for row in rows], [row[1] for row in rows], color="#1f4e79")
    axis.axhline(0, color="#1a1a1a", linewidth=0.8)
    axis.set_ylabel("Macro-F1 drop")
    axis.set_title("Hold-out drop after blanking one cue family")
    _finish(figure, axis, path)
    return path


def _grouped_bars(
    path: Path,
    *,
    categories: list[str],
    series: dict[str, list[float]],
    ylabel: str,
    title: str,
    ylim: tuple[float, float] | None = None,
    zero_line: bool = False,
    figsize: tuple[float, float] = (7.2, 4.6),
    tick_size: int = 10,
) -> None:
    figure, axis = plt.subplots(figsize=figsize)
    count = len(categories)
    width = 0.8 / max(len(series), 1)
    positions = list(range(count))
    for index, (name, values) in enumerate(series.items()):
        offset = (index - (len(series) - 1) / 2) * width
        axis.bar(
            [position + offset for position in positions],
            values,
            width=width,
            label=name,
            color=COLORS.get(name, f"C{index}"),
        )
    axis.set_xticks(positions, categories, fontsize=tick_size)
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    if ylim is not None:
        axis.set_ylim(*ylim)
    if zero_line:
        axis.axhline(0, color="#1a1a1a", linewidth=0.8)
    if len(series) > 1:
        axis.legend(frameon=False)
    _finish(figure, axis, path)


def _finish(figure, axis, path: Path) -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=140)
    plt.close(figure)
