"""Fit view A and the chi-squared filter on one grouped inner training fold."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy import sparse

from rexerr.data.splits import Fold, iter_folds
from rexerr.features.char_view import CharNgramView
from rexerr.selection.chi2_filter import ChiSquaredFilter


@dataclass
class FilteredMatrix:
    """Rows stay in the original order so a later hold-out can reuse the same indices."""

    matrix: sparse.csr_matrix
    fold: Fold
    view: CharNgramView
    chi2: ChiSquaredFilter
    view_fit_seconds: float
    chi2_fit_seconds: float


def character_chi2_matrix(
    texts,
    labels,
    groups,
    *,
    seed: int,
    n_splits: int,
    k: int,
    min_df: int = 5,
    ngram_range: tuple[int, int] = (2, 5),
) -> FilteredMatrix:
    """Character n-grams and top-k chi-squared columns, both fit on the training patients."""
    text_array = np.asarray(texts, dtype=object)
    label_array = np.asarray(labels)
    group_array = np.asarray(groups)
    if not (len(text_array) == len(label_array) == len(group_array)):
        raise ValueError("texts, labels, and groups must have the same length")
    fold = iter_folds(
        label_array,
        group_array,
        n_splits=n_splits,
        shuffle=True,
        seed=seed,
    )[0]
    view = CharNgramView(ngram_range=ngram_range, min_df=min_df, sublinear_tf=True)
    started = time.perf_counter()
    view.fit(text_array[fold.train_index])
    view_seconds = time.perf_counter() - started
    train_matrix = view.transform(text_array[fold.train_index])
    holdout_matrix = view.transform(text_array[fold.test_index])
    chi2_filter = ChiSquaredFilter(k=k)
    started = time.perf_counter()
    chi2_filter.fit(train_matrix, label_array[fold.train_index])
    chi2_seconds = time.perf_counter() - started
    filtered = _restore_row_order(
        chi2_filter.transform(train_matrix),
        chi2_filter.transform(holdout_matrix),
        fold,
        n_rows=len(text_array),
    )
    return FilteredMatrix(
        matrix=filtered,
        fold=fold,
        view=view,
        chi2=chi2_filter,
        view_fit_seconds=view_seconds,
        chi2_fit_seconds=chi2_seconds,
    )


def _restore_row_order(train_matrix, holdout_matrix, fold: Fold, n_rows: int):
    stacked = sparse.vstack([train_matrix, holdout_matrix]).tocsr()
    order = np.concatenate([fold.train_index, fold.test_index])
    inverse = np.empty(n_rows, dtype=np.int64)
    inverse[order] = np.arange(n_rows)
    return stacked[inverse]
