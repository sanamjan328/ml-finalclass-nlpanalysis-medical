"""Equal-count baselines for a chi-squared matrix of width k.

``all_k`` keeps every column. Chi-squared, mutual information, and L1
logistic each keep exactly ``count`` columns, ranked from the rows passed
to this function. Those rows are the inner training patients. The 10%
search limit does not apply here: all-k is the reference the search is
compared against.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import chi2, mutual_info_classif

from rexerr.models.classifiers import build_classifier

BASELINE_NAMES = ("all_k", "chi2", "mutual_info", "l1_logistic")


@dataclass(frozen=True)
class BaselineMask:
    """One baseline mask. ``selected`` is the number of columns kept."""

    name: str
    mask: np.ndarray
    selected: int


@dataclass(frozen=True)
class BaselineRanking:
    """Rankings fit once, then sliced to each requested feature count."""

    masks_by_count: dict[int, dict[str, BaselineMask]]
    l1_iterations: int
    l1_converged: bool


def baseline_masks(
    X,
    y,
    count: int,
    *,
    seed: int,
    C: float = 1.0,
    n_jobs: int = 1,
) -> dict[str, BaselineMask]:
    """Build the four baselines. ``count`` is the equal feature count, not k."""
    ranking = baseline_rankings(X, y, [count], seed=seed, C=C, n_jobs=n_jobs)
    return ranking.masks_by_count[count]


def baseline_rankings(
    X,
    y,
    counts,
    *,
    seed: int,
    C: float = 1.0,
    n_jobs: int = 1,
) -> BaselineRanking:
    """Fit chi-squared, mutual information, and L1 once, then cut each count."""
    features = _as_matrix(X)
    labels = _as_labels(y, features.shape[0])
    width = int(features.shape[1])
    if width < 1:
        raise ValueError("Baselines need at least one column")
    if np.unique(labels).size < 2:
        raise ValueError("Baselines need at least two classes")
    requested = [int(count) for count in counts]
    if not requested:
        raise ValueError("Baselines need at least one feature count")
    for count in requested:
        if count < 1 or count > width:
            raise ValueError(f"count must be from 1 to {width}")

    scores = {
        "chi2": _chi2_scores(features, labels),
        "mutual_info": _mi_scores(features, labels, seed, n_jobs),
    }
    l1_scores, l1_iterations, l1_converged = _l1_scores(features, labels, seed, C)
    scores["l1_logistic"] = l1_scores
    all_k = _pack("all_k", _locked(np.ones(width, dtype=bool)), width, width)
    masks_by_count: dict[int, dict[str, BaselineMask]] = {}
    for count in dict.fromkeys(requested):
        masks = {"all_k": all_k}
        for name in ("chi2", "mutual_info", "l1_logistic"):
            masks[name] = _pack(name, _from_scores(scores[name], count), width, count)
        masks_by_count[count] = {name: masks[name] for name in BASELINE_NAMES}
    return BaselineRanking(masks_by_count, l1_iterations, l1_converged)


def _pack(name: str, mask: np.ndarray, width: int, count: int) -> BaselineMask:
    selected = int(mask.sum())
    expected = width if name == "all_k" else count
    if selected != expected:
        raise RuntimeError(f"{name} kept {selected} columns; expected {expected}")
    return BaselineMask(name, mask, selected)


def _from_scores(scores: np.ndarray, count: int) -> np.ndarray:
    ranking = np.array(scores, dtype=float, copy=True)
    if ranking.ndim != 1:
        raise ValueError("feature scores must be a one-dimensional vector")
    ranking[np.isnan(ranking)] = -np.inf
    order = np.argsort(-ranking, kind="stable")
    mask = np.zeros(ranking.size, dtype=bool)
    mask[order[:count]] = True
    return _locked(mask)


def _chi2_scores(features, labels) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Features .* are constant.",
            category=UserWarning,
        )
        scores, _ = chi2(features, labels)
    return np.asarray(scores, dtype=float)


def _mi_scores(features, labels, seed: int, n_jobs: int) -> np.ndarray:
    # TF-IDF is continuous. Sparse matrices are densified because the continuous
    # estimator does not accept sparse input, and the discrete estimator would
    # treat every stored value as a category.
    dense = features.toarray() if sparse.issparse(features) else np.asarray(features)
    scores = mutual_info_classif(
        dense,
        labels,
        discrete_features=False,
        random_state=seed,
        n_jobs=n_jobs,
    )
    return np.asarray(scores, dtype=float)


def _l1_scores(features, labels, seed: int, C: float):
    model = build_classifier("logistic_l1", {"C": C}, seed=seed, n_jobs=1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(features, labels)
    converged = not any(issubclass(item.category, ConvergenceWarning) for item in caught)
    iterations = int(np.max(np.atleast_1d(model.n_iter_)))
    coefficients = np.atleast_2d(model.coef_)
    return np.abs(coefficients).sum(axis=0), iterations, converged


def _locked(mask: np.ndarray) -> np.ndarray:
    frozen = np.ascontiguousarray(mask, dtype=bool)
    frozen.setflags(write=False)
    return frozen


def _as_matrix(X):
    if sparse.issparse(X):
        return X.tocsr()
    array = np.asarray(X)
    if array.ndim != 2:
        raise ValueError("X must be a 2-dimensional feature matrix")
    return array


def _as_labels(y, n_rows: int) -> np.ndarray:
    if y is None:
        raise ValueError("Baselines need training labels")
    labels = np.asarray(y)
    if labels.ndim != 1 or len(labels) != n_rows:
        raise ValueError("y must be a one-dimensional vector with one label per row")
    return labels
