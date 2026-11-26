"""Step 2: the sentence-only baseline on the full training split.

Design
------
* **Unique rows with weights.** The training split repeats many template
  sentences ("No pneumothorax."). Rows with the same ``(text, label)`` are
  collapsed into one row whose ``sample_weight`` is its count. The SVM loss is
  a sum over rows, so the weighted objective equals the objective on the
  original rows, at about half the memory and time (1,375,239 -> 740,162 rows).
  Class weights are computed from the original counts, so ``balanced``
  weighting is also unchanged.
* **Vocabulary on distinct sentences.** The TF-IDF vocabulary, ``min_df`` and
  IDF are fit on the collapsed rows, so a template sentence counts once
  toward document frequency. This is a modeling choice, applied the same way
  at every learning-curve size.
* **Views fit once.** View A (characters) and view B (BPE) are fit on the
  training rows. View C is their horizontal stack, which is what
  ``FeatureUnion`` would build, without fitting A and B a second time.
* **Validation picks, test waits.** ``C`` and the view are chosen on the
  official validation split. The test split is not touched in this step.
* **float32** matrices halve memory. No SMOTE: stage 1 densified the TF-IDF
  matrix for SMOTE, which costs memory and adds nothing over class weights.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.svm import LinearSVC

from rexerr.config import RQ1Config
from rexerr.eval.bootstrap import paired_patient_bootstrap
from rexerr.eval.metrics import detection_scores, macro_f1
from rexerr.features.views import build_bpe_view, build_char_view
from rexerr.stage2.data import sample_patients

VIEWS = ("A", "B", "C")


@dataclass(frozen=True)
class CollapsedRows:
    """Unique ``(text, label)`` rows and how many original rows each stands for."""

    texts: np.ndarray
    labels: np.ndarray
    weights: np.ndarray
    n_original: int

    def __len__(self) -> int:
        return len(self.texts)


def collapse_rows(frame: pd.DataFrame, text: str = "text", label: str = "error_present") -> CollapsedRows:
    """Collapse repeated ``(text, label)`` pairs. A sentence seen with two labels keeps both rows."""
    counts = (
        frame.groupby([text, label], sort=False, observed=True)
        .size()
        .rename("weight")
        .reset_index()
    )
    return CollapsedRows(
        texts=counts[text].astype(str).to_numpy(dtype=object),
        labels=counts[label].to_numpy(dtype=np.int64),
        weights=counts["weight"].to_numpy(dtype=np.float64),
        n_original=int(len(frame)),
    )


def balanced_class_weight(labels: np.ndarray, weights: np.ndarray) -> dict[int, float]:
    """``n / (n_classes * n_class)`` on the original (weighted) counts."""
    classes = np.unique(labels)
    totals = np.array([weights[labels == label].sum() for label in classes])
    scale = totals.sum() / (len(classes) * totals)
    return {int(label): float(value) for label, value in zip(classes, scale)}


def select_view(base: dict[str, sp.csr_matrix], view: str) -> sp.csr_matrix:
    """View A, view B, or view C = [A | B] built on demand from the base matrices.

    Building C only when it is needed keeps one copy of it in memory at a time.
    """
    if view == "C":
        return sp.hstack([base["A"], base["B"]], format="csr", dtype=base["A"].dtype)
    if view not in base:
        raise KeyError(f"View {view} was not fit. Fitted: {sorted(base)}")
    return base[view]


def base_views_for(views: tuple[str, ...]) -> tuple[str, ...]:
    """The base views (A and/or B) needed to build ``views``."""
    needed: set[str] = set()
    for name in views:
        if name not in VIEWS:
            raise ValueError(f"Unknown view '{name}'. Choose from {VIEWS}")
        needed.update(("A", "B") if name == "C" else (name,))
    return tuple(sorted(needed))


@dataclass
class ViewSet:
    """Fit the base views A (characters) and B (BPE) needed for ``views``.

    ``transform`` returns the base matrices; ``select_view`` turns them into
    A, B, or C.
    """

    rq1: RQ1Config
    views: tuple[str, ...] = VIEWS
    dtype: type = np.float32
    fitted_: dict = field(default_factory=dict, init=False, repr=False)
    fit_seconds_: dict = field(default_factory=dict, init=False, repr=False)

    def fit(self, texts: np.ndarray) -> "ViewSet":
        builders = {"A": build_char_view, "B": build_bpe_view}
        for base in base_views_for(self.views):
            view = builders[base](self.rq1).set_params(dtype=self.dtype)
            started = time.perf_counter()
            view.fit(texts)
            self.fit_seconds_[base] = round(time.perf_counter() - started, 1)
            self.fitted_[base] = view
        return self

    def transform(self, texts: np.ndarray) -> dict[str, sp.csr_matrix]:
        """Base matrices keyed ``A`` and/or ``B``."""
        if not self.fitted_:
            raise RuntimeError("Call fit before transform")
        return {name: view.transform(texts).tocsr() for name, view in self.fitted_.items()}

    def n_features(self) -> dict[str, int]:
        sizes = {name: len(view.get_feature_names_out()) for name, view in self.fitted_.items()}
        if "C" in self.views:
            sizes["C"] = sizes["A"] + sizes["B"]
        return {name: sizes[name] for name in self.views}


def fit_linear_svc(
    X: sp.csr_matrix,
    rows: CollapsedRows,
    C: float,
    seed: int,
    max_iter: int = 3000,
) -> tuple[LinearSVC, float]:
    """Weighted, class-balanced LinearSVC. Returns the model and its fit time in seconds.

    The primal solver (``dual=False``) is forced. With ``dual="auto"``,
    liblinear picks the dual solver whenever features outnumber rows (view C
    on a sample), which ran 7x slower and stopped at ``max_iter`` without
    converging, for the same validation score.
    """
    model = LinearSVC(
        C=C,
        class_weight=balanced_class_weight(rows.labels, rows.weights),
        dual=False,
        max_iter=max_iter,
        random_state=seed,
    )
    started = time.perf_counter()
    model.fit(X, rows.labels, sample_weight=rows.weights)
    return model, round(time.perf_counter() - started, 2)


@dataclass
class TuningResult:
    """Every ``(view, C)`` score on validation, plus the best model's predictions."""

    table: pd.DataFrame
    best_view: str
    best_C: float
    best_scores: dict
    best_predictions: np.ndarray
    best_features: int


def tune_views_and_c(
    train_base: dict[str, sp.csr_matrix],
    rows: CollapsedRows,
    val_base: dict[str, sp.csr_matrix],
    y_val: np.ndarray,
    *,
    views: tuple[str, ...],
    c_grid: tuple[float, ...],
    seed: int,
    log=print,
) -> TuningResult:
    """Fit every ``(view, C)`` pair on train and score it on validation.

    The best pair has the highest validation macro-F1. Only the best model's
    predictions are kept, so memory stays flat across the grid.
    """
    records = []
    best: tuple | None = None
    for view in views:
        X = select_view(train_base, view)
        X_val = select_view(val_base, view)
        for C in c_grid:
            model, seconds = fit_linear_svc(X, rows, C, seed)
            predictions = model.predict(X_val)
            scores = detection_scores(y_val, predictions)
            records.append(
                {
                    "view": view,
                    "C": C,
                    "macro_f1": round(scores["macro_f1"], 4),
                    "accuracy": round(scores["accuracy"], 4),
                    "erroneous_recall": round(scores["erroneous_recall"], 4),
                    "neutral_f1": round(scores["per_class"]["2"]["f1"], 4),
                    "features": X.shape[1],
                    "fit_seconds": seconds,
                    "iterations": int(np.max(model.n_iter_)),
                }
            )
            log(f"  view {view}  C={C:<5}  macro-F1 {scores['macro_f1']:.4f}  ({seconds:.0f}s)")
            if best is None or scores["macro_f1"] > best[0]:
                best = (scores["macro_f1"], view, C, scores, predictions, X.shape[1])
        del X, X_val
    table = pd.DataFrame(records).sort_values("macro_f1", ascending=False).reset_index(drop=True)
    _, view, C, scores, predictions, features = best
    return TuningResult(table, view, C, scores, predictions, features)


def per_class_table(scores: dict, names: dict[int, str]) -> pd.DataFrame:
    """Precision, recall, F1 and support per detection class."""
    table = pd.DataFrame(scores["per_class"]).T
    table.index = [names[int(label)] for label in table.index]
    table["support"] = table["support"].astype(int)
    return table.round(4)


def bootstrap_macro_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray,
    *,
    n_resamples: int,
    seed: int,
) -> dict:
    """95% patient-bootstrap interval for macro-F1 (patients drawn with replacement)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return paired_patient_bootstrap(
        np.asarray(groups),
        lambda index: macro_f1(y_true[index], y_pred[index]),
        n_resamples=n_resamples,
        seed=seed,
    )


def learning_curve(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    rq1: RQ1Config,
    *,
    view: str,
    C: float,
    patient_sizes: tuple[int, ...],
    seed: int,
    full_point: dict | None = None,
    log=print,
) -> pd.DataFrame:
    """Validation macro-F1 as the number of training patients grows.

    Each size samples whole patients, then refits the vocabulary and the model
    on that sample only. The full-data point was already fit during tuning, so
    pass it as ``full_point`` instead of fitting it again.
    """
    y_val = validation["error_present"].to_numpy()
    records = []
    for size in patient_sizes:
        sample = sample_patients(train, size, seed)
        rows = collapse_rows(sample)
        started = time.perf_counter()
        views = ViewSet(rq1, views=(view,)).fit(rows.texts)
        X = select_view(views.transform(rows.texts), view)
        model, _ = fit_linear_svc(X, rows, C, seed)
        X_val = select_view(views.transform(validation["text"].to_numpy()), view)
        predictions = model.predict(X_val)
        seconds = round(time.perf_counter() - started, 1)
        score = macro_f1(y_val, predictions)
        records.append(
            {
                "patients": sample["subject_id"].nunique(),
                "rows": rows.n_original,
                "unique_rows": len(rows),
                "features": X.shape[1],
                "macro_f1": round(score, 4),
                "seconds": seconds,
            }
        )
        log(f"  {records[-1]['rows']:>9,} rows  macro-F1 {score:.4f}  ({seconds:.0f}s)")
    if full_point is not None:
        records.append(full_point)
    return pd.DataFrame(records).sort_values("rows").reset_index(drop=True)


def prediction_frame(frame: pd.DataFrame, predictions: np.ndarray, name: str = "prediction") -> pd.DataFrame:
    """Row keys, gold labels and one prediction column. Steps 4 and 7 read these files."""
    if len(frame) != len(predictions):
        raise ValueError("predictions must have one entry per row")
    out = frame.loc[:, ["study_id", "subject_id", "error_present", "error_type"]].copy()
    out[name] = np.asarray(predictions, dtype=np.int64)
    return out.reset_index(drop=True)


SERIES_COLOR = "#2a78d6"
TEXT_SECONDARY = "#52514e"
GRID_COLOR = "#e6e5e1"


def plot_learning_curve(curve: pd.DataFrame, reference: float | None = None, ax=None):
    """Validation macro-F1 against training rows (log scale), one series.

    ``reference`` draws the stage-1 validation score as a muted dashed line.
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    ax.plot(
        curve["rows"],
        curve["macro_f1"],
        color=SERIES_COLOR,
        linewidth=2,
        marker="o",
        markersize=8,
        markeredgecolor="white",
        markeredgewidth=2,
        zorder=3,
    )
    last = curve.iloc[-1]
    ax.annotate(
        f"{last['macro_f1']:.3f}",
        (last["rows"], last["macro_f1"]),
        textcoords="offset points",
        xytext=(0, 10),
        ha="center",
        color="#0b0b0b",
        fontsize=10,
    )
    if reference is not None:
        ax.axhline(reference, color=TEXT_SECONDARY, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
        ax.annotate(
            f"stage 1 (30k rows): {reference:.3f}",
            (curve["rows"].min(), reference),
            textcoords="offset points",
            xytext=(0, -14),
            color=TEXT_SECONDARY,
            fontsize=9,
        )
    from matplotlib.ticker import FuncFormatter, NullFormatter

    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda v, _: f"{v / 1e6:g}M" if v >= 1e6 else f"{v / 1e3:g}k")
    )
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Training sentences (log scale)", color=TEXT_SECONDARY)
    ax.set_ylabel("Validation macro-F1", color=TEXT_SECONDARY)
    ax.set_title("Sentence-only detector: validation macro-F1 by training size", loc="left", fontsize=11)
    ax.grid(True, axis="y", color=GRID_COLOR, linewidth=1)
    ax.grid(False, axis="x")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID_COLOR)
    ax.tick_params(colors=TEXT_SECONDARY)
    return ax


def load_prediction_frame(path, frame: pd.DataFrame, name: str = "prediction") -> np.ndarray:
    """Read a saved prediction file and check it lines up with ``frame`` row for row."""
    saved = pd.read_parquet(path)
    if len(saved) != len(frame):
        raise ValueError(f"{path} has {len(saved)} rows, expected {len(frame)}")
    for column in ("study_id", "error_present"):
        if not (saved[column].astype(str).to_numpy() == frame[column].astype(str).to_numpy()).all():
            raise ValueError(f"{path} is not aligned with the frame on '{column}'")
    return saved[name].to_numpy()
