"""Step 10: the single test evaluation.

Rules (README section 4): the test split is scored **once**, for the
configuration chosen on validation, and only for reporting. Nothing here
fits on test or picks anything by test score.

* The final model is the feature set with the highest *validation*
  macro-F1 among those fit in steps 5-6 (``choose_final``).
* Test features are built with objects fit on training data only: the
  step-2 views, the step-6 lexicon, and the order-free context features
  (which read only the test sentence's own report).
* Scores are reported on the full test split and on the deduplicated test
  subset (exact copies flagged by ``scripts/02_clean.py`` removed).
* ``previous_test_runs`` lists earlier step-10 records, so a second look at
  test is visible in the results folder.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from rexerr.stage2.baseline import ViewSet, select_view
from rexerr.stage2.context import CONTEXT_FEATURES, FeatureSetResult, context_features, with_extra
from rexerr.stage2.lexicon import LEXICON_FEATURES, Lexicon, lexicon_features


def choose_final(table: pd.DataFrame, metric: str = "macro_f1") -> str:
    """Feature set with the best validation score (ties go to the simpler set listed first)."""
    return str(table[metric].idxmax())


def build_features(
    frame: pd.DataFrame,
    viewset: ViewSet,
    view: str,
    lexicon: Lexicon,
):
    """Text matrix and all extra features for an evaluation frame, from training-fit objects."""
    text = select_view(viewset.transform(frame["text"].to_numpy()), view)
    extra = pd.concat([context_features(frame), lexicon_features(frame, lexicon)], axis=1)
    missing = [c for c in CONTEXT_FEATURES + LEXICON_FEATURES if c not in extra.columns]
    if missing:
        raise KeyError(f"Missing extra features: {missing}")
    return text, extra


def predict(result: FeatureSetResult, text, extra: pd.DataFrame) -> np.ndarray:
    """Predictions of a step-5/6 model on new rows."""
    if result.model is None:
        raise ValueError(f"Feature set '{result.name}' kept no model")
    X = with_extra(text, extra.loc[:, list(result.columns)].to_numpy(dtype=np.float32))
    return result.model.predict(X)


def stage1_reference(root: Path, split: str) -> float | None:
    """Stage 1's best LinearSVC macro-F1 on ``split`` ('val' or 'test') from the 30k-row run."""
    path = root / "results" / "medium_run_summary.csv"
    if not path.is_file():
        return None
    table = pd.read_csv(path)
    match = table[(table["Classifier"] == "LinearSVC") & (table["Split"] == split)]
    return float(match["Macro-F1"].max()) if len(match) else None


def majority_predictions(train_labels: np.ndarray, n_rows: int) -> np.ndarray:
    """Predict the most common training label everywhere (reference baseline)."""
    values, counts = np.unique(train_labels, return_counts=True)
    return np.full(n_rows, values[np.argmax(counts)], dtype=np.int64)


def previous_test_runs(root: Path, family: str = "stage2") -> list[str]:
    """Earlier step-10 record files (empty on the first and only intended run)."""
    folder = root / "results" / family / "10_test"
    if not folder.is_dir():
        return []
    return sorted(p.name for p in folder.glob("*.json") if p.name != "summary.json")


def record_rows(table: pd.DataFrame) -> list[dict]:
    """JSON-safe records of a table with its index."""
    return json.loads(table.reset_index().to_json(orient="records"))
