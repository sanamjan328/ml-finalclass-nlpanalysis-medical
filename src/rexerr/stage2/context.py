"""Step 5: report-context features for each sentence.

Every feature compares a sentence with the **other sentences of the same
study**, treated as an unordered set. Sentence order is never used: step 1
showed that file order leaks the label (inserted sentences sit near the end).
A unit test checks that shuffling a study's rows leaves every feature
unchanged. No feature reads labels, error types or ``original_sentence``.

Feature groups
--------------
repetition
    ``dup_exact``    another sentence in the study is identical (after normalization)
    ``dup_near``     highest similarity to another sentence (rapidfuzz ratio / 100)
    ``n_near_dups``  how many other sentences are at least 90% similar (capped at 3, scaled to 0-1)
consistency
    ``has_finding``        the sentence names a finding or device from the lexicon
    ``finding_elsewhere``  share of its findings that another sentence also names
    ``neg_conflict``       a finding is negated here and affirmed elsewhere, or the reverse
    ``lat_conflict``       an affirmed finding has a different side (left / right / bilateral) elsewhere
    ``sev_conflict``       an affirmed finding has a different severity level elsewhere

Limits
------
* Without order, the two copies of a repetition look the same, so both get
  ``dup_exact = 1``. The model can learn that a duplicate is suspicious, not
  which copy was added. Precision on repeated sentences is capped by that.
* The finding lexicon and the negation rule are deliberately small
  (NegEx-style: a cue earlier in the sentence, with no "but" / "however"
  between). They are transparent and fast, not complete.
* A bag of words of the rest of the report is not included. A linear model
  would add the same report-level vector to every sentence of that report, so
  it cannot say *which* sentence is wrong, and it costs a dense row per
  sentence instead of per unique sentence.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp

from rexerr.eval.metrics import detection_scores
from rexerr.stage2.baseline import (
    GRID_COLOR,
    SERIES_COLOR,
    TEXT_SECONDARY,
    CollapsedRows,
    ViewSet,
    fit_linear_svc,
    select_view,
)
from rexerr.stage2.ceiling import sentence_key

REPETITION_FEATURES = ("dup_exact", "dup_near", "n_near_dups")
CONSISTENCY_FEATURES = ("has_finding", "finding_elsewhere", "neg_conflict", "lat_conflict", "sev_conflict")
CONTEXT_FEATURES = REPETITION_FEATURES + CONSISTENCY_FEATURES
FEATURE_GROUPS = {"repetition": REPETITION_FEATURES, "consistency": CONSISTENCY_FEATURES}

FINDINGS: dict[str, str] = {
    "effusion": r"effusions?",
    "pneumothorax": r"pneumothora(?:x|ces)",
    "consolidation": r"consolidations?|consolidative",
    "edema": r"edema|oedema",
    "atelectasis": r"atelecta(?:sis|ses|tic)",
    "cardiomegaly": r"cardiomegaly|enlarged (?:heart|cardiac silhouette)",
    "opacity": r"opacit(?:y|ies)|opacification",
    "pneumonia": r"pneumonia",
    "nodule": r"nodules?|nodular",
    "fracture": r"fractures?",
    "congestion": r"congestion",
    "emphysema": r"emphysema|hyperinflat(?:ed|ion)",
    "mass": r"mass(?:es)?",
    "granuloma": r"granulomas?",
    "tube": r"(?:endotracheal|et|ng|og|nasogastric|orogastric|enteric|feeding|chest|tracheostomy) tubes?",
    "line": r"(?:picc|pic|central venous|internal jugular|jugular|subclavian|swan[- ]ganz|dialysis) (?:lines?|catheters?)",
    "pacemaker": r"pacemakers?|pacers?|defibrillators?|icd",
    "wires": r"(?:sternotomy|sternal) wires?",
    "clips": r"(?:surgical )?clips?",
}
NEGATION = re.compile(
    r"\b(?:no|not|without|negative for|free of|absence of|absent|resolved|resolution of|clear of|"
    r"no evidence of|rather than|neither|nor)\b"
)
BREAK = re.compile(r"\b(?:but|however|although|though|except)\b")
SIDES = {"left": "left", "right": "right", "bilateral": "bilateral", "bibasilar": "bilateral", "both": "bilateral"}
SIDE = re.compile(r"\b(" + "|".join(SIDES) + r")\b")
SEVERITY_LEVEL = {
    "trace": 1, "tiny": 1, "minimal": 1, "mild": 1, "mildly": 1, "small": 1, "slight": 1,
    "moderate": 2, "moderately": 2,
    "large": 3, "severe": 3, "severely": 3, "extensive": 3, "marked": 3, "markedly": 3, "massive": 3,
}
SEVERITY = re.compile(r"\b(" + "|".join(SEVERITY_LEVEL) + r")\b")
FINDING_PATTERNS = {name: re.compile(r"\b(?:" + pattern + r")\b") for name, pattern in FINDINGS.items()}


@dataclass(frozen=True)
class Mention:
    """One finding named in one sentence."""

    finding: str
    negated: bool
    sides: frozenset[str]
    severity: int  # 0 when no severity word is present


def parse_mentions(key: str) -> tuple[Mention, ...]:
    """Findings in a normalized sentence, each with polarity, sides and severity.

    Sides and severity are taken from the whole sentence, which is coarse but
    adequate for sentences of 7-8 words (the median in ReXErr).
    """
    sides = frozenset(SIDES[match] for match in SIDE.findall(key))
    levels = [SEVERITY_LEVEL[match] for match in SEVERITY.findall(key)]
    severity = max(levels) if levels else 0
    mentions = []
    for name, pattern in FINDING_PATTERNS.items():
        match = pattern.search(key)
        if match is None:
            continue
        before = key[: match.start()]
        cue = None
        for cue in NEGATION.finditer(before):
            pass
        negated = cue is not None and BREAK.search(before[cue.end():]) is None
        mentions.append(Mention(name, negated, sides, severity))
    return tuple(mentions)


def _near_duplicate_scores(keys: list[str]) -> np.ndarray:
    """Pairwise similarity (0-1) inside one study, with the diagonal set to 0."""
    from rapidfuzz import fuzz, process

    scores = process.cdist(keys, keys, scorer=fuzz.ratio, dtype=np.float32) / 100.0
    np.fill_diagonal(scores, 0.0)
    return scores


def _consistency(mentions: list[tuple[Mention, ...]]) -> np.ndarray:
    """Five consistency features for each sentence of one study."""
    n = len(mentions)
    out = np.zeros((n, len(CONSISTENCY_FEATURES)), dtype=np.float32)
    for i, own in enumerate(mentions):
        if not own:
            continue
        others = [m for j, group in enumerate(mentions) if j != i for m in group]
        named_elsewhere = {m.finding for m in others}
        neg = lat = sev = 0.0
        for mention in own:
            same = [m for m in others if m.finding == mention.finding]
            if not same:
                continue
            if any(m.negated != mention.negated for m in same):
                neg = 1.0
            if not mention.negated:
                affirmed = [m for m in same if not m.negated]
                if mention.sides and any(m.sides and m.sides.isdisjoint(mention.sides) for m in affirmed):
                    lat = 1.0
                if mention.severity and any(m.severity and m.severity != mention.severity for m in affirmed):
                    sev = 1.0
        share = sum(m.finding in named_elsewhere for m in own) / len(own)
        out[i] = (1.0, share, neg, lat, sev)
    return out


def context_features(
    frame: pd.DataFrame,
    *,
    study: str = "study_id",
    text: str = "text",
    near_threshold: float = 0.9,
) -> pd.DataFrame:
    """Context features for every row of ``frame``, in the same row order.

    Rows are grouped by ``study``; nothing depends on their order inside it.
    """
    keys = sentence_key(frame[text]).to_numpy()
    unique_keys, inverse = np.unique(keys, return_inverse=True)
    parsed = [parse_mentions(key) for key in unique_keys]
    out = np.zeros((len(frame), len(CONTEXT_FEATURES)), dtype=np.float32)
    for rows in frame.groupby(study, sort=False).indices.values():
        study_keys = list(keys[rows])
        if len(rows) > 1:
            similarity = _near_duplicate_scores(study_keys)
            exact = pd.Series(study_keys).duplicated(keep=False).to_numpy()
            out[rows, 0] = exact
            # Rounded so that identical sentences in similar reports still collapse together.
            out[rows, 1] = np.round(similarity.max(axis=1), 2)
            out[rows, 2] = np.minimum((similarity >= near_threshold).sum(axis=1), 3) / 3.0
        out[rows, 3:] = _consistency([parsed[index] for index in inverse[rows]])
    return pd.DataFrame(out, columns=list(CONTEXT_FEATURES), index=frame.index)


def feature_summary(frame: pd.DataFrame, features: pd.DataFrame, erroneous: int = 1) -> pd.DataFrame:
    """Mean of each feature by error type (and for correct sentences). A quick sanity table."""
    label = np.where(frame["error_present"].eq(erroneous), frame["error_type"], "(not erroneous)")
    table = features.assign(group=label).groupby("group").mean()
    table.insert(0, "rows", pd.Series(label).value_counts())
    return table.sort_values("dup_exact", ascending=False).round(3)


# --------------------------------------------------------------------------
# Experiment: sentence features + context features in one LinearSVC
# --------------------------------------------------------------------------


@dataclass
class TextIndex:
    """Each distinct training sentence transformed once; rows point into it."""

    matrix: sp.csr_matrix
    ids: np.ndarray  # one entry per training row: its sentence's row in ``matrix``


def build_text_index(viewset: ViewSet, view: str, texts: pd.Series) -> TextIndex:
    """Transform the distinct sentences of ``texts`` once with an already fitted view."""
    ids, uniques = pd.factorize(texts.astype(str), sort=False)
    matrix = select_view(viewset.transform(np.asarray(uniques, dtype=object)), view)
    return TextIndex(matrix=matrix.tocsr(), ids=ids)


def collapse_with_features(
    text_ids: np.ndarray,
    labels: np.ndarray,
    features: pd.DataFrame,
    columns: tuple[str, ...],
) -> tuple[CollapsedRows, np.ndarray]:
    """Merge rows with the same sentence, label and context-feature values.

    Returns the collapsed rows (``texts`` holds sentence ids) and their
    feature matrix. With no ``columns`` this is the step-2 collapse.
    """
    table = pd.DataFrame({"_id": text_ids, "_label": labels})
    for column in columns:
        table[column] = features[column].to_numpy()
    grouped = table.groupby(["_id", "_label", *columns], sort=False).size().reset_index(name="_weight")
    rows = CollapsedRows(
        texts=grouped["_id"].to_numpy(),
        labels=grouped["_label"].to_numpy(dtype=np.int64),
        weights=grouped["_weight"].to_numpy(dtype=np.float64),
        n_original=int(len(table)),
    )
    extra = grouped.loc[:, list(columns)].to_numpy(dtype=np.float32)
    return rows, extra


def with_extra(text_matrix: sp.csr_matrix, extra: np.ndarray) -> sp.csr_matrix:
    """Text features followed by dense extra columns (public alias used by step 10)."""
    return _with_extra(text_matrix, extra)


def _with_extra(text_matrix: sp.csr_matrix, extra: np.ndarray) -> sp.csr_matrix:
    if extra.shape[1] == 0:
        return text_matrix
    return sp.hstack([text_matrix, sp.csr_matrix(extra)], format="csr", dtype=text_matrix.dtype)


@dataclass
class FeatureSetResult:
    name: str
    columns: tuple[str, ...]
    scores: dict
    predictions: np.ndarray
    unique_rows: int
    fit_seconds: float
    coefficients: pd.DataFrame | None
    model: object = None  # the fitted LinearSVC, kept for the single test evaluation in step 10


def evaluate_feature_sets(
    index: TextIndex,
    train: pd.DataFrame,
    train_features: pd.DataFrame,
    val_text_matrix: sp.csr_matrix,
    val_features: pd.DataFrame,
    y_val: np.ndarray,
    *,
    feature_sets: dict[str, tuple[str, ...]],
    C: float,
    seed: int,
    log=print,
) -> tuple[pd.DataFrame, dict[str, FeatureSetResult]]:
    """Fit one LinearSVC per feature set on train and score each on validation.

    Every set uses the same text features, view and ``C`` (chosen in step 2),
    so the only difference between rows of the result table is the context
    features added.
    """
    labels = train["error_present"].to_numpy()
    results: dict[str, FeatureSetResult] = {}
    records = []
    for name, columns in feature_sets.items():
        rows, extra = collapse_with_features(index.ids, labels, train_features, columns)
        X = _with_extra(index.matrix[rows.texts], extra)
        model, seconds = fit_linear_svc(X, rows, C, seed)
        X_val = _with_extra(val_text_matrix, val_features.loc[:, list(columns)].to_numpy(dtype=np.float32))
        predictions = model.predict(X_val)
        scores = detection_scores(y_val, predictions)
        coefficients = None
        if columns:
            # A two-class model stores one weight row, for its positive class.
            classes = model.classes_ if model.coef_.shape[0] > 1 else model.classes_[1:]
            coefficients = pd.DataFrame(
                model.coef_[:, -len(columns):].T,
                index=list(columns),
                columns=[f"class_{label}" for label in classes],
            ).round(3)
        results[name] = FeatureSetResult(
            name, columns, scores, predictions, len(rows), seconds, coefficients, model
        )
        records.append(
            {
                "feature_set": name,
                "context_features": len(columns),
                "macro_f1": round(scores["macro_f1"], 4),
                "erroneous_recall": round(scores["erroneous_recall"], 4),
                "erroneous_precision": round(scores["per_class"]["1"]["precision"], 4),
                "unchanged_f1": round(scores["per_class"]["0"]["f1"], 4),
                "neutral_f1": round(scores["per_class"]["2"]["f1"], 4),
                "unique_rows": len(rows),
                "fit_seconds": seconds,
            }
        )
        log(f"  {name:<22} macro-F1 {scores['macro_f1']:.4f}  ({seconds:.0f}s)")
        del X, X_val
    return pd.DataFrame(records).set_index("feature_set"), results


def recall_change(before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    """Per-type recall before and after, from two ``per_type_recall`` tables."""
    table = pd.DataFrame(
        {
            "group": before["group"],
            "rows": before["rows"],
            "recall_before": before["recall"],
            "recall_after": after["recall"],
        }
    )
    table["change"] = table["recall_after"] - table["recall_before"]
    return table.sort_values("change", ascending=False).round(4)


def plot_recall_change(table: pd.DataFrame, before_label: str = "sentence only",
                       after_label: str = "+ context", ax=None):
    """Dumbbell chart: recall per error type before and after adding context features."""
    import matplotlib.pyplot as plt

    ordered = table.sort_values("recall_after")
    positions = np.arange(len(ordered))
    if ax is None:
        _, ax = plt.subplots(figsize=(7.5, 5))
    ax.hlines(positions, ordered["recall_before"], ordered["recall_after"], color=GRID_COLOR,
              linewidth=2, zorder=1)
    ax.scatter(ordered["recall_before"], positions, s=64, color=TEXT_SECONDARY, zorder=2,
               edgecolor="white", linewidth=2, label=before_label)
    ax.scatter(ordered["recall_after"], positions, s=64, color=SERIES_COLOR, zorder=3,
               edgecolor="white", linewidth=2, label=after_label)
    for position, (_, row) in zip(positions, ordered.iterrows()):
        if abs(row["change"]) >= 0.02:
            right = max(row["recall_before"], row["recall_after"])
            ax.annotate(f"{row['change']:+.0%}", (right, position), xytext=(8, 0),
                        textcoords="offset points", va="center", fontsize=9, color="#0b0b0b")
    ax.set_yticks(positions, ordered.index)
    ax.set_xlim(0, 1.08)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("Recall on validation", color=TEXT_SECONDARY)
    ax.set_title("Recall by error type, before and after report context", loc="left", fontsize=11)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.grid(True, axis="x", color=GRID_COLOR, linewidth=1, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID_COLOR)
    ax.tick_params(colors=TEXT_SECONDARY)
    return ax
