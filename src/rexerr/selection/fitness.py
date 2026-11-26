"""Fitness of a feature mask on a chi-squared matrix of width k.

``fitness(m) = 0.99 · (1 − macroF1(m)) + 0.01 · |m| / k``

Macro-F1 is a linear SVM scored on the grouped inner hold-out. A mask with
more than 10% of the columns, and a mask with no columns, both score 2.
Repeated masks reuse the cached score instead of fitting again.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np
from scipy import sparse

from rexerr.config import RQ2Config
from rexerr.data.splits import iter_folds
from rexerr.eval.metrics import macro_f1
from rexerr.models.classifiers import build_classifier


@dataclass(frozen=True)
class FitnessResult:
    """One mask evaluation. ``cached`` is true when no new SVM was fit."""

    fitness: float
    macro_f1: float | None
    selected: int
    feasible: bool
    cached: bool
    mask_hash: str


def maximum_selected(k: int, fraction: float = 0.10) -> int:
    """Largest column count that stays within ``fraction`` of k."""
    if k < 1:
        raise ValueError("k must be at least 1")
    if not 0 < fraction <= 1:
        raise ValueError("feature fraction must be in (0, 1]")
    return int(math.floor(float(fraction) * int(k) + 1e-9))


def fitness_value(
    macro_f1_score: float,
    selected: int,
    k: int,
    *,
    macro_f1_weight: float = 0.99,
    sparsity_weight: float = 0.01,
    max_feature_fraction: float = 0.10,
    infeasible_value: float = 2.0,
) -> tuple[float, bool]:
    """Return ``(fitness, feasible)`` for a mask that already has a macro-F1."""
    _check_weights(macro_f1_weight, sparsity_weight)
    if selected < 0:
        raise ValueError("selected count cannot be negative")
    if selected == 0 or selected > maximum_selected(k, max_feature_fraction):
        return float(infeasible_value), False
    if not 0 <= macro_f1_score <= 1:
        raise ValueError("macro-F1 must be between 0 and 1")
    value = macro_f1_weight * (1.0 - macro_f1_score) + sparsity_weight * (selected / k)
    return float(value), True


def mask_hash(mask: np.ndarray) -> str:
    """SHA-256 of a 0/1 mask. Boolean and integer masks with the same bits match."""
    bits = np.ascontiguousarray(np.asarray(mask).astype(bool), dtype=np.uint8)
    return hashlib.sha256(bits.tobytes()).hexdigest()


class FitnessEvaluator:
    """Score masks of a filtered matrix. ``X`` has one column per chi-squared feature."""

    def __init__(
        self,
        X,
        y,
        groups,
        *,
        seed: int,
        n_splits: int = 5,
        n_jobs: int = 1,
        C: float = 1.0,
        macro_f1_weight: float = 0.99,
        sparsity_weight: float = 0.01,
        max_feature_fraction: float = 0.10,
        infeasible_value: float = 2.0,
    ):
        _check_weights(macro_f1_weight, sparsity_weight)
        features = _as_matrix(X)
        labels = np.asarray(y)
        group_ids = np.asarray(groups)
        if not (features.shape[0] == len(labels) == len(group_ids)):
            raise ValueError("X, y, and groups must have the same number of rows")
        if features.shape[1] < 1:
            raise ValueError("The filtered matrix needs at least one column")

        holdout = iter_folds(
            labels,
            group_ids,
            n_splits=n_splits,
            shuffle=True,
            seed=seed,
        )[0]
        self.k_ = int(features.shape[1])
        self.seed_ = int(seed)
        self.n_splits_ = int(n_splits)
        self.n_jobs_ = int(n_jobs)
        self.C_ = float(C)
        self.macro_f1_weight_ = float(macro_f1_weight)
        self.sparsity_weight_ = float(sparsity_weight)
        self.max_feature_fraction_ = float(max_feature_fraction)
        self.infeasible_value_ = float(infeasible_value)
        self.maximum_selected_ = maximum_selected(self.k_, self.max_feature_fraction_)
        self.train_index_ = holdout.train_index
        self.holdout_index_ = holdout.test_index
        self._x_train = features[holdout.train_index]
        self._x_holdout = features[holdout.test_index]
        self._y_train = labels[holdout.train_index]
        self._y_holdout = labels[holdout.test_index]
        self.train_groups_ = set(group_ids[holdout.train_index].tolist())
        self.holdout_groups_ = set(group_ids[holdout.test_index].tolist())
        self._cache: dict[str, FitnessResult] = {}
        self.n_calls_ = 0
        self.n_fits_ = 0
        self.n_cache_hits_ = 0
        self.n_infeasible_ = 0

    @classmethod
    def from_rq2(
        cls,
        X,
        y,
        groups,
        rq2: RQ2Config,
        *,
        seed: int,
        n_splits: int = 5,
        n_jobs: int = 1,
    ) -> "FitnessEvaluator":
        """Build an evaluator from ``configs/rq2_selection.yaml`` weights."""
        block = rq2.fitness
        if block["inner_model"] != "linear_svc":
            raise ValueError("Fitness is defined on a linear SVM")
        return cls(
            X,
            y,
            groups,
            seed=seed,
            n_splits=n_splits,
            n_jobs=n_jobs,
            macro_f1_weight=float(block["macro_f1_weight"]),
            sparsity_weight=float(block["sparsity_weight"]),
            max_feature_fraction=float(block["max_feature_fraction"]),
            infeasible_value=float(block["infeasible_value"]),
        )

    def evaluate(self, mask) -> FitnessResult:
        """Score one mask. Infeasible masks do not fit an SVM."""
        chosen = _as_mask(mask, self.k_)
        digest = mask_hash(chosen)
        selected = int(chosen.sum())
        self.n_calls_ += 1
        if selected == 0 or selected > self.maximum_selected_:
            self.n_infeasible_ += 1
            return FitnessResult(
                self.infeasible_value_,
                None,
                selected,
                False,
                False,
                digest,
            )
        cached = self._cache.get(digest)
        if cached is not None:
            self.n_cache_hits_ += 1
            return FitnessResult(
                cached.fitness,
                cached.macro_f1,
                cached.selected,
                True,
                True,
                digest,
            )
        model = build_classifier(
            "linear_svc",
            {"C": self.C_},
            seed=self.seed_,
            n_jobs=self.n_jobs_,
        )
        model.fit(self._x_train[:, chosen], self._y_train)
        self.n_fits_ += 1
        predicted = model.predict(self._x_holdout[:, chosen])
        score = macro_f1(self._y_holdout, predicted)
        value, feasible = fitness_value(
            score,
            selected,
            self.k_,
            macro_f1_weight=self.macro_f1_weight_,
            sparsity_weight=self.sparsity_weight_,
            max_feature_fraction=self.max_feature_fraction_,
            infeasible_value=self.infeasible_value_,
        )
        result = FitnessResult(value, score, selected, feasible, False, digest)
        self._cache[digest] = result
        return result

    def training_block(self):
        """Filtered matrix and labels for the inner training patients."""
        return self._x_train, self._y_train

    def holdout_macro_f1(self, mask) -> float:
        """Macro-F1 of a linear SVM on the hold-out. The 10% limit is not applied."""
        chosen = _as_mask(mask, self.k_)
        if int(chosen.sum()) == 0:
            raise ValueError("A linear SVM needs at least one column")
        model = build_classifier(
            "linear_svc",
            {"C": self.C_},
            seed=self.seed_,
            n_jobs=self.n_jobs_,
        )
        model.fit(self._x_train[:, chosen], self._y_train)
        predicted = model.predict(self._x_holdout[:, chosen])
        return macro_f1(self._y_holdout, predicted)


def _check_weights(macro_f1_weight: float, sparsity_weight: float) -> None:
    if abs(float(macro_f1_weight) + float(sparsity_weight) - 1.0) > 1e-9:
        raise ValueError("Fitness weights must sum to 1")


def _as_matrix(X):
    if sparse.issparse(X):
        return X.tocsr()
    array = np.asarray(X)
    if array.ndim != 2:
        raise ValueError("X must be a 2-dimensional feature matrix")
    return array


def _as_mask(mask, n_features: int) -> np.ndarray:
    array = np.asarray(mask)
    if array.ndim != 1 or len(array) != n_features:
        raise ValueError(f"mask must have length {n_features}")
    if array.dtype == bool:
        return np.ascontiguousarray(array)
    numeric = np.asarray(array)
    try:
        as_int = numeric.astype(np.int64)
    except (TypeError, ValueError) as error:
        raise ValueError("mask entries must be 0 or 1") from error
    if not np.array_equal(numeric, as_int) or not np.isin(as_int, (0, 1)).all():
        raise ValueError("mask entries must be 0 or 1")
    return np.ascontiguousarray(as_int.astype(bool))
