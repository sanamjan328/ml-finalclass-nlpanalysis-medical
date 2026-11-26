"""Step 3: an honest text-only ceiling.

Fix for stage 1: the audit's ceiling (0.97 macro-F1) gave each sentence its
majority label *on the rows being scored* and then scored those same rows.
About 87% of test rows hold a sentence with a single label, so that number is
close to 1 by construction and says nothing about what can be learned.

The replacement looks up each evaluation sentence in the **training** split
only:

* **coverage** - share of evaluation rows whose sentence also occurs in train;
* **lookup** - predict the training majority label for a seen sentence;
* **sentence-only bound** - for a seen sentence, the best any text-only rule
  can do is predict its most common training label. Its expected accuracy is
  the training *purity* (majority share). Where purity is low, the same words
  carry different labels, and only context can separate them;
* **model on seen vs unseen** - how much of a model's score comes from
  sentences it saw verbatim during training.

Sentences are matched after the same normalization the views use (Unicode
NFKC, lowercase), with whitespace collapsed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from rexerr.eval.metrics import macro_f1
from rexerr.features.text import normalize_text

LABELS = (0, 1, 2)


def sentence_key(texts: pd.Series) -> pd.Series:
    """Normalized matching key: NFKC, lowercase, single spaces, stripped."""
    normalized = texts.astype(str).map(normalize_text)
    return normalized.str.replace(r"\s+", " ", regex=True).str.strip()


def train_label_counts(train: pd.DataFrame, label: str = "error_present") -> pd.DataFrame:
    """Per training sentence: copies with each label, total, majority label and purity.

    Ties in the majority go to the lowest label (unchanged before erroneous),
    which is the conservative choice for a lookup detector.
    """
    keyed = pd.DataFrame({"key": sentence_key(train["text"]), "label": train[label].to_numpy()})
    counts = keyed.groupby(["key", "label"], sort=False).size().unstack(fill_value=0)
    counts = counts.reindex(columns=list(LABELS), fill_value=0)
    counts.columns = [f"n_{label}" for label in LABELS]
    values = counts.to_numpy()
    counts["copies"] = values.sum(axis=1)
    counts["majority"] = np.asarray(LABELS)[values.argmax(axis=1)]
    counts["purity"] = values.max(axis=1) / counts["copies"]
    return counts


def attach_lookup(frame: pd.DataFrame, counts: pd.DataFrame) -> pd.DataFrame:
    """Add ``seen``, ``train_copies``, ``train_majority`` and ``purity`` to an evaluation frame."""
    keys = sentence_key(frame["text"])
    joined = counts.reindex(keys.to_numpy())
    out = frame.copy()
    out["seen"] = joined["copies"].notna().to_numpy()
    out["train_copies"] = joined["copies"].fillna(0).astype(int).to_numpy()
    out["train_majority"] = joined["majority"].fillna(-1).astype(int).to_numpy()
    out["purity"] = joined["purity"].to_numpy()
    return out


def same_row_ceiling(frame: pd.DataFrame, label: str = "error_present") -> float:
    """Stage 1's ceiling, kept only to show why it is not a ceiling.

    Each sentence gets its majority label computed on ``frame`` itself, and
    ``frame`` is then scored.
    """
    keys = sentence_key(frame["text"])
    majority = (
        pd.DataFrame({"key": keys, "label": frame[label].to_numpy()})
        .groupby(["key", "label"], sort=False)
        .size()
        .reset_index(name="n")
        .sort_values(["key", "n", "label"], ascending=[True, False, True])
        .drop_duplicates("key")
        .set_index("key")["label"]
    )
    return macro_f1(frame[label].to_numpy(), majority.reindex(keys.to_numpy()).to_numpy())


def coverage_table(looked_up: pd.DataFrame, min_copies: int = 5) -> pd.DataFrame:
    """Rows that are unseen, seen rarely, and seen at least ``min_copies`` times in train."""
    bucket = np.where(
        ~looked_up["seen"],
        "unseen in train",
        np.where(looked_up["train_copies"] >= min_copies, f"seen {min_copies}+ times", f"seen 1-{min_copies - 1} times"),
    )
    table = (
        looked_up.assign(bucket=bucket)
        .groupby("bucket", sort=False)
        .agg(
            rows=("text", "size"),
            erroneous_share=("error_present", lambda s: float((s == 1).mean())),
            mean_purity=("purity", "mean"),
        )
    )
    table.insert(1, "share", table["rows"] / len(looked_up))
    order = ["unseen in train", f"seen 1-{min_copies - 1} times", f"seen {min_copies}+ times"]
    return table.reindex([name for name in order if name in table.index]).round(4)


def ceiling_summary(looked_up: pd.DataFrame, predictions: np.ndarray | None = None) -> pd.DataFrame:
    """Lookup, sentence-only bound and (optionally) model scores on seen, unseen and all rows.

    ``bound_accuracy`` is the mean training purity of the seen rows: the
    expected accuracy of the best text-only rule if evaluation sentences follow
    the training label mix. It is an accuracy, not a macro-F1.
    """
    y = looked_up["error_present"].to_numpy()
    seen = looked_up["seen"].to_numpy()
    lookup = looked_up["train_majority"].to_numpy()
    rows = []
    for name, mask in (("seen in train", seen), ("unseen in train", ~seen), ("all rows", np.ones_like(seen))):
        if not mask.any():
            continue
        record = {"subset": name, "rows": int(mask.sum()), "share": float(mask.mean())}
        if name == "seen in train":
            record["lookup_macro_f1"] = macro_f1(y[mask], lookup[mask])
            record["lookup_accuracy"] = float((y[mask] == lookup[mask]).mean())
            record["bound_accuracy"] = float(looked_up.loc[mask, "purity"].mean())
        if predictions is not None:
            predictions = np.asarray(predictions)
            record["model_macro_f1"] = macro_f1(y[mask], predictions[mask])
            record["model_accuracy"] = float((y[mask] == predictions[mask]).mean())
        rows.append(record)
    return pd.DataFrame(rows).set_index("subset").round(4)


def ambiguity_by_type(looked_up: pd.DataFrame, erroneous: int = 1) -> pd.DataFrame:
    """Per error type, how often an erroneous sentence is one train already saw as *not* erroneous.

    ``seen_share``: erroneous evaluation rows whose sentence occurs in train.
    ``seen_as_error``: of those, the share whose training majority is erroneous.
    A low ``seen_as_error`` means the erroneous sentence is word-for-word a
    sentence that is usually correct, so no sentence-only model can flag it.
    """
    errors = looked_up.loc[looked_up["error_present"].eq(erroneous)].copy()
    errors["seen_error"] = errors["seen"] & errors["train_majority"].eq(erroneous)
    grouped = errors.groupby("error_type")
    seen_rows = grouped["seen"].sum()
    table = pd.DataFrame(
        {
            "rows": grouped.size(),
            "seen_share": grouped["seen"].mean(),
            "seen_as_error": (grouped["seen_error"].sum() / seen_rows.replace(0, np.nan)),
        }
    )
    table["seen_as_not_error_share"] = table["seen_share"] * (1 - table["seen_as_error"].fillna(1.0))
    return table.sort_values("seen_as_not_error_share", ascending=False).round(4)


def ambiguous_examples(counts: pd.DataFrame, n: int = 10, min_copies: int = 50) -> pd.DataFrame:
    """Frequent training sentences whose copies carry mixed labels (lowest purity first)."""
    frequent = counts.loc[counts["copies"] >= min_copies]
    return (
        frequent.sort_values(["purity", "copies"], ascending=[True, False])
        .head(n)
        .reset_index()
        .rename(columns={"key": "sentence", "n_0": "unchanged", "n_1": "erroneous", "n_2": "neutral"})
        .round(3)
    )


def plot_ambiguity(table: pd.DataFrame, ax=None):
    """Horizontal bars: share of each type's errors that train saw as a correct sentence."""
    import matplotlib.pyplot as plt

    from rexerr.stage2.baseline import GRID_COLOR, SERIES_COLOR, TEXT_SECONDARY

    ordered = table.sort_values("seen_as_not_error_share")
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(ordered.index, ordered["seen_as_not_error_share"], color=SERIES_COLOR, height=0.6)
    for position, value in enumerate(ordered["seen_as_not_error_share"]):
        ax.annotate(f"{value:.0%}", (value, position), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=9, color="#0b0b0b")
    ax.set_xlabel("Share of erroneous sentences that occur in train mostly as correct", color=TEXT_SECONDARY)
    ax.set_title("Errors a sentence-only model cannot see, by error type (validation)", loc="left", fontsize=11)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(True, axis="x", color=GRID_COLOR, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID_COLOR)
    ax.tick_params(colors=TEXT_SECONDARY)
    return ax
