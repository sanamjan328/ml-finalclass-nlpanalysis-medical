"""Step 4: what the detector catches, broken down by error type.

The detector is trained on 3 classes and never sees ``error_type``; types are
used here only to slice the erroneous validation rows. For each type:

* **recall** - share of its erroneous sentences predicted erroneous, with a
  95% patient-bootstrap interval;
* **missed as unchanged / as neutral** - where the misses go;
* **recall on unseen sentences** - recall restricted to sentences that never
  occur in the training split, so memorized GPT-4o phrasing cannot help.

Types are grouped by how much context they need (the stage-2 hypothesis):

* *surface* - the edit leaves a trace in the sentence itself;
* *plausible content* - the sentence reads as a normal finding;
* *report-level* - only wrong relative to the rest of the report.

``binary_scores`` also reports error vs. no error (unchanged and neutral
merged), so the 1.4% neutral class does not dominate the headline number.
Its false-positive rate (correct sentences flagged) is the price paid for
every recall number in the per-type table.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support

from rexerr.eval.bootstrap import draw_patient_rows, patient_row_lists

ERROR_GROUPS: dict[str, tuple[str, ...]] = {
    "surface": ("Add typo", "Change to homophone", "Change measurement"),
    "plausible content": (
        "False prediction",
        "False negation",
        "Change location",
        "Change severity",
        "Add medical device",
        "Change name of device",
        "Change position of device",
    ),
    "report-level": ("Add repetition",),
}
GROUP_ORDER = tuple(ERROR_GROUPS)
TYPE_TO_GROUP = {error: group for group, errors in ERROR_GROUPS.items() for error in errors}


def _recall_intervals(
    hit: np.ndarray,
    groups: np.ndarray,
    error_type: np.ndarray,
    types: list[str],
    *,
    n_resamples: int,
    seed: int,
) -> dict[str, tuple[float, float]]:
    """Patient-bootstrap 95% interval of recall for every type, from shared draws."""
    patient_rows = patient_row_lists(groups)
    rng = np.random.default_rng(seed)
    draws = {name: [] for name in types}
    for _ in range(n_resamples):
        index = draw_patient_rows(patient_rows, rng)
        sample_hit = hit[index]
        sample_type = error_type[index]
        for name in types:
            mask = sample_type == name
            if mask.any():
                draws[name].append(sample_hit[mask].mean())
    return {
        name: (float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975)))
        if values
        else (np.nan, np.nan)
        for name, values in draws.items()
    }


def per_type_recall(
    frame: pd.DataFrame,
    predictions: np.ndarray,
    *,
    seen: np.ndarray | None = None,
    erroneous: int = 1,
    unchanged: int = 0,
    neutral: int = 2,
    n_resamples: int = 1000,
    seed: int = 0,
) -> pd.DataFrame:
    """One row per error type: group, rows, recall with interval, and where misses go."""
    predictions = np.asarray(predictions)
    is_error = frame["error_present"].to_numpy() == erroneous
    errors = frame.loc[is_error]
    predicted = predictions[is_error]
    types = sorted(errors["error_type"].unique(), key=lambda t: (GROUP_ORDER.index(TYPE_TO_GROUP.get(t, "report-level")), t))
    hit = predicted == erroneous
    intervals = _recall_intervals(
        hit,
        errors["subject_id"].astype(str).to_numpy(),
        errors["error_type"].to_numpy(),
        types,
        n_resamples=n_resamples,
        seed=seed,
    )
    unseen = None if seen is None else ~np.asarray(seen)[is_error]
    rows = []
    for name in types:
        mask = errors["error_type"].to_numpy() == name
        record = {
            "error_type": name,
            "group": TYPE_TO_GROUP.get(name, "unknown"),
            "rows": int(mask.sum()),
            "recall": float(hit[mask].mean()),
            "ci_low": intervals[name][0],
            "ci_high": intervals[name][1],
            "missed_as_unchanged": float((predicted[mask] == unchanged).mean()),
            "missed_as_neutral": float((predicted[mask] == neutral).mean()),
        }
        if unseen is not None:
            both = mask & unseen
            record["unseen_rows"] = int(both.sum())
            record["recall_unseen"] = float(hit[both].mean()) if both.any() else np.nan
        rows.append(record)
    return pd.DataFrame(rows).set_index("error_type").round(4)


def group_recall(table: pd.DataFrame) -> pd.DataFrame:
    """Per group: pooled recall (weighted by rows) and the mean of its types' recalls."""
    rows = []
    for group in GROUP_ORDER:
        part = table.loc[table["group"].eq(group)]
        if part.empty:
            continue
        record = {
            "group": group,
            "types": len(part),
            "rows": int(part["rows"].sum()),
            "pooled_recall": float((part["recall"] * part["rows"]).sum() / part["rows"].sum()),
            "mean_type_recall": float(part["recall"].mean()),
        }
        if "recall_unseen" in part:
            weights = part["unseen_rows"]
            valid = weights > 0
            record["pooled_recall_unseen"] = (
                float((part.loc[valid, "recall_unseen"] * weights[valid]).sum() / weights[valid].sum())
                if valid.any()
                else np.nan
            )
        rows.append(record)
    return pd.DataFrame(rows).set_index("group").round(4)


def binary_scores(y_true: np.ndarray, y_pred: np.ndarray, erroneous: int = 1) -> dict[str, float]:
    """Error vs. no error: unchanged and neutral are merged into the negative class."""
    truth = np.asarray(y_true) == erroneous
    guess = np.asarray(y_pred) == erroneous
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, guess, average="binary", zero_division=0
    )
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "macro_f1_2class": float(f1_score(truth, guess, average="macro", zero_division=0)),
        "accuracy": float((truth == guess).mean()),
        "false_positive_rate": float(guess[~truth].mean()) if (~truth).any() else float("nan"),
        "error_rate": float(truth.mean()),
    }


def plot_type_recall(table: pd.DataFrame, ax=None):
    """Recall per error type with 95% intervals, grouped surface / plausible / report-level."""
    import matplotlib.pyplot as plt

    from rexerr.stage2.baseline import GRID_COLOR, SERIES_COLOR, TEXT_SECONDARY

    parts = [
        table.loc[table["group"].eq(group)].sort_values("recall", ascending=False)
        for group in GROUP_ORDER
        if table["group"].eq(group).any()
    ]
    # Lay rows out top to bottom, leaving one empty slot above each group for its label.
    positions, labels, headers, cursor = [], [], [], 0.0
    for part in parts:
        headers.append((part["group"].iloc[0], cursor))
        cursor += 0.8
        for name in part.index:
            positions.append(cursor)
            labels.append(name)
            cursor += 1.0
        cursor += 0.4
    ordered = pd.concat(parts)
    positions = -np.asarray(positions)
    if ax is None:
        _, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.barh(positions, ordered["recall"], color=SERIES_COLOR, height=0.62, zorder=2)
    ax.errorbar(
        ordered["recall"],
        positions,
        xerr=[ordered["recall"] - ordered["ci_low"], ordered["ci_high"] - ordered["recall"]],
        fmt="none",
        ecolor="#0b0b0b",
        elinewidth=1,
        capsize=3,
        zorder=3,
    )
    for position, value, high in zip(positions, ordered["recall"], ordered["ci_high"]):
        ax.annotate(f"{value:.0%}", (high, position), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=9, color="#0b0b0b")
    ax.set_yticks(positions, labels)
    for group, top in headers:
        ax.text(0.0, -top - 0.1, group.upper(), fontsize=8, color=TEXT_SECONDARY,
                fontweight="bold", va="center", ha="left")
    ax.set_xlim(0, 1.08)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("Recall on validation (95% patient bootstrap)", color=TEXT_SECONDARY)
    ax.set_title("Which error types the sentence-only detector catches", loc="left", fontsize=11, pad=16)
    ax.grid(True, axis="x", color=GRID_COLOR, linewidth=1, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID_COLOR)
    ax.tick_params(colors=TEXT_SECONDARY)
    return ax


def recall_by_set(frame: pd.DataFrame, predictions: dict[str, np.ndarray], erroneous: int = 1) -> pd.DataFrame:
    """Recall per error type (rows) for several prediction sets (columns), grouped and ordered."""
    is_error = frame["error_present"].to_numpy() == erroneous
    types = frame.loc[is_error, "error_type"].to_numpy()
    table = pd.DataFrame(
        {
            name: pd.Series(np.asarray(pred)[is_error] == erroneous).groupby(types).mean()
            for name, pred in predictions.items()
        }
    )
    table.insert(0, "rows", pd.Series(types).value_counts())
    table.insert(0, "group", [TYPE_TO_GROUP.get(name, "unknown") for name in table.index])
    order = sorted(table.index, key=lambda t: (GROUP_ORDER.index(TYPE_TO_GROUP.get(t, "report-level")), t))
    return table.loc[order].round(4)
