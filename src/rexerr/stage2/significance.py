"""Step 7: are the step-5 and step-6 gains real?

Every feature set is compared with *sentence only* on the same validation
sentences, so the comparisons are **paired**:

* **Paired patient bootstrap.** Each draw resamples patients with
  replacement and recomputes the score of *both* models on the same rows.
  The 95% interval of the difference excludes 0 when the gain is unlikely to
  be noise. All feature sets share the same draws.
* **McNemar's test** on sentence-level correctness (did each model get the
  3-class label right?), with a Holm adjustment across the family.

Per error type, the same two checks are run on recall: the bootstrap
interval of the recall change and an exact McNemar test on that type's
erroneous rows (Holm across the 11 types).

A gain is called *significant* only when the bootstrap interval excludes 0
**and** the Holm-adjusted McNemar p-value is at most ``alpha``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from rexerr.eval.bootstrap import draw_patient_rows, patient_row_lists
from rexerr.eval.mcnemar import mcnemar_predictions
from rexerr.eval.stats_tests import holm
from rexerr.stage2.per_type import GROUP_ORDER, TYPE_TO_GROUP

LABELS = (0, 1, 2)


def fast_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_labels: int = 3) -> float:
    """Macro-F1 over labels ``0..n_labels-1`` from one bincount (same result as sklearn)."""
    confusion = np.bincount(y_true * n_labels + y_pred, minlength=n_labels * n_labels).reshape(n_labels, n_labels)
    tp = np.diag(confusion).astype(float)
    predicted = confusion.sum(axis=0)
    actual = confusion.sum(axis=1)
    denominator = predicted + actual
    f1 = np.divide(2 * tp, denominator, out=np.zeros_like(tp), where=denominator > 0)
    return float(f1.mean())


def binary_f1(y_true: np.ndarray, y_pred: np.ndarray, positive: int = 1) -> float:
    """F1 of error vs. no error."""
    truth = y_true == positive
    guess = y_pred == positive
    tp = np.count_nonzero(truth & guess)
    denominator = np.count_nonzero(truth) + np.count_nonzero(guess)
    return 2 * tp / denominator if denominator else 0.0


def _mcnemar_p(y: np.ndarray, left: np.ndarray, right: np.ndarray, *, exact: bool) -> tuple[float, int, int]:
    """McNemar p-value and the two discordant counts. No disagreement -> p = 1."""
    left_only = int(np.count_nonzero((left == y) & (right != y)))
    right_only = int(np.count_nonzero((left != y) & (right == y)))
    if left_only + right_only == 0:
        return 1.0, 0, 0
    result = mcnemar_predictions(y, left, right, exact=exact)
    return result.p_value, left_only, right_only


def compare_to_reference(
    y_true: np.ndarray,
    groups: np.ndarray,
    predictions: dict[str, np.ndarray],
    *,
    reference: str,
    n_resamples: int,
    seed: int,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Macro-F1 and binary-F1 change of each set against ``reference``, with paired tests."""
    y = np.asarray(y_true, dtype=np.int64)
    base = np.asarray(predictions[reference], dtype=np.int64)
    others = {name: np.asarray(p, dtype=np.int64) for name, p in predictions.items() if name != reference}
    if not others:
        raise ValueError("Need at least one prediction set besides the reference")

    patient_rows = patient_row_lists(np.asarray(groups))
    rng = np.random.default_rng(seed)
    draws = {name: {"macro": [], "binary": []} for name in others}
    for _ in range(n_resamples):
        index = draw_patient_rows(patient_rows, rng)
        y_b = y[index]
        base_macro = fast_macro_f1(y_b, base[index])
        base_binary = binary_f1(y_b, base[index])
        for name, pred in others.items():
            draws[name]["macro"].append(fast_macro_f1(y_b, pred[index]) - base_macro)
            draws[name]["binary"].append(binary_f1(y_b, pred[index]) - base_binary)

    records = []
    for name, pred in others.items():
        p_value, base_only, set_only = _mcnemar_p(y, base, pred, exact=False)
        macro = np.asarray(draws[name]["macro"])
        binary = np.asarray(draws[name]["binary"])
        records.append(
            {
                "feature_set": name,
                "macro_f1": fast_macro_f1(y, pred),
                "delta_macro_f1": fast_macro_f1(y, pred) - fast_macro_f1(y, base),
                "ci_low": float(np.quantile(macro, 0.025)),
                "ci_high": float(np.quantile(macro, 0.975)),
                "delta_binary_f1": binary_f1(y, pred) - binary_f1(y, base),
                "binary_ci_low": float(np.quantile(binary, 0.025)),
                "binary_ci_high": float(np.quantile(binary, 0.975)),
                "only_reference_right": base_only,
                "only_this_right": set_only,
                "mcnemar_p": p_value,
            }
        )
    table = pd.DataFrame(records).set_index("feature_set")
    table["p_holm"] = holm(table["mcnemar_p"].to_numpy())
    table["significant"] = (table["ci_low"] > 0) & (table["p_holm"] <= alpha)
    return table.round(4)


def per_type_significance(
    frame: pd.DataFrame,
    reference: np.ndarray,
    candidate: np.ndarray,
    *,
    n_resamples: int,
    seed: int,
    erroneous: int = 1,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Recall change per error type (candidate minus reference) with paired tests."""
    is_error = frame["error_present"].to_numpy() == erroneous
    errors = frame.loc[is_error]
    types = errors["error_type"].to_numpy()
    hit_ref = np.asarray(reference)[is_error] == erroneous
    hit_new = np.asarray(candidate)[is_error] == erroneous
    names = sorted(set(types), key=lambda t: (GROUP_ORDER.index(TYPE_TO_GROUP.get(t, "report-level")), t))

    patient_rows = patient_row_lists(errors["subject_id"].astype(str).to_numpy())
    rng = np.random.default_rng(seed)
    draws = {name: [] for name in names}
    for _ in range(n_resamples):
        index = draw_patient_rows(patient_rows, rng)
        diff = hit_new[index].astype(float) - hit_ref[index].astype(float)
        sample_types = types[index]
        for name in names:
            mask = sample_types == name
            if mask.any():
                draws[name].append(diff[mask].mean())

    truth = np.ones(int(is_error.sum()), dtype=np.int64)
    records = []
    for name in names:
        mask = types == name
        p_value, lost, gained = _mcnemar_p(
            truth[mask], hit_ref[mask].astype(np.int64), hit_new[mask].astype(np.int64), exact=True
        )
        values = np.asarray(draws[name])
        records.append(
            {
                "error_type": name,
                "group": TYPE_TO_GROUP.get(name, "unknown"),
                "rows": int(mask.sum()),
                "recall_reference": float(hit_ref[mask].mean()),
                "recall_candidate": float(hit_new[mask].mean()),
                "change": float(hit_new[mask].mean() - hit_ref[mask].mean()),
                "ci_low": float(np.quantile(values, 0.025)) if len(values) else np.nan,
                "ci_high": float(np.quantile(values, 0.975)) if len(values) else np.nan,
                "lost": lost,
                "gained": gained,
                "mcnemar_p": p_value,
            }
        )
    table = pd.DataFrame(records).set_index("error_type")
    table["p_holm"] = holm(table["mcnemar_p"].to_numpy())
    excludes_zero = (table["ci_low"] > 0) | (table["ci_high"] < 0)
    table["significant"] = excludes_zero & (table["p_holm"] <= alpha)
    return table.round(4)


SUMMARY_TYPES = ("Add typo", "Change to homophone", "Change location", "Add repetition")


def model_summary(
    frame: pd.DataFrame,
    predictions: dict[str, np.ndarray],
    *,
    erroneous: int = 1,
    highlight_types: tuple[str, ...] = SUMMARY_TYPES,
) -> pd.DataFrame:
    """One row per model: macro-F1, error-vs-no-error scores, and recall on a few key types."""
    y = frame["error_present"].to_numpy(dtype=np.int64)
    types = frame["error_type"].to_numpy()
    truth = y == erroneous
    records = []
    for name, pred in predictions.items():
        pred = np.asarray(pred, dtype=np.int64)
        guess = pred == erroneous
        record = {
            "model": name,
            "macro_f1": fast_macro_f1(y, pred),
            "error_f1": binary_f1(y, pred, erroneous),
            "error_recall": float(guess[truth].mean()),
            "false_positive_rate": float(guess[~truth].mean()),
        }
        for error_type in highlight_types:
            mask = truth & (types == error_type)
            record[f"recall: {error_type}"] = float(guess[mask].mean()) if mask.any() else np.nan
        records.append(record)
    return pd.DataFrame(records).set_index("model").round(4)


def plot_type_significance(table: pd.DataFrame, ax=None):
    """Recall change per error type with its 95% paired interval; filled dots are significant."""
    import matplotlib.pyplot as plt

    from rexerr.stage2.baseline import GRID_COLOR, SERIES_COLOR, TEXT_SECONDARY

    ordered = table.sort_values("change")
    positions = np.arange(len(ordered))
    if ax is None:
        _, ax = plt.subplots(figsize=(7.5, 5))
    ax.axvline(0, color=TEXT_SECONDARY, linewidth=1, zorder=1)
    ax.hlines(positions, ordered["ci_low"], ordered["ci_high"], color=SERIES_COLOR, linewidth=2, zorder=2)
    significant = ordered["significant"].to_numpy(dtype=bool)
    ax.scatter(ordered["change"][significant], positions[significant], s=64, color=SERIES_COLOR,
               edgecolor="white", linewidth=2, zorder=3, label="significant (CI and Holm-McNemar)")
    ax.scatter(ordered["change"][~significant], positions[~significant], s=64, facecolor="white",
               edgecolor=SERIES_COLOR, linewidth=2, zorder=3, label="not significant")
    for position, (_, row) in zip(positions, ordered.iterrows()):
        ax.annotate(f"{row['change']:+.0%}", (row["ci_high"], position), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9, color="#0b0b0b")
    ax.set_yticks(positions, ordered.index)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: "0%" if abs(v) < 1e-9 else f"{v:+.0%}"))
    ax.set_xlabel("Change in recall vs. sentence only (95% paired patient bootstrap)", color=TEXT_SECONDARY)
    ax.set_title("Which recall changes are real", loc="left", fontsize=11)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax.grid(True, axis="x", color=GRID_COLOR, linewidth=1, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID_COLOR)
    ax.tick_params(colors=TEXT_SECONDARY)
    return ax
