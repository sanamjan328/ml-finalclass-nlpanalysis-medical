"""The chi-squared matrix is fit on the same patients the fitness hold-out uses."""

from __future__ import annotations

import numpy as np

from rexerr.features.char_view import CharNgramView
from rexerr.selection.fitness import FitnessEvaluator
from rexerr.selection.prepare import character_chi2_matrix
from rexerr.selection.rq2 import summarize_seeds


def test_character_filter_matches_the_training_fold() -> None:
    labels = np.array([0, 1, 2] * 6)
    groups = np.array([f"p{index}" for index in range(18)])
    texts = np.array(["No pleural effusion. Left lung is clear."] * 18, dtype=object)
    texts[17] = "zzxq zzxq only here."
    prepared = character_chi2_matrix(
        texts,
        labels,
        groups,
        seed=4,
        n_splits=2,
        k=4,
        min_df=1,
    )
    reference = CharNgramView(ngram_range=(2, 5), min_df=1).fit(texts[prepared.fold.train_index])
    assert prepared.view.vectorizer_.vocabulary_ == reference.vectorizer_.vocabulary_
    names = prepared.view.get_feature_names_out()
    train_groups = set(groups[prepared.fold.train_index])
    if "p17" not in train_groups:
        assert all("z" not in name for name in names)
    evaluator = FitnessEvaluator(prepared.matrix, labels, groups, seed=4, n_splits=2)
    assert np.array_equal(evaluator.train_index_, prepared.fold.train_index)
    assert prepared.matrix.shape == (18, prepared.chi2.k_)


def test_median_gap_is_paired_with_each_seeds_all_k() -> None:
    def method(gap, score, failed=False):
        return {"gap_vs_all_k": gap, "macro_f1": score, "search_failure": failed}

    records = [
        {
            "methods": {
                "bpso": method(-0.02, 0.50),
                "gwo": method(0.00, 0.52),
                "random_search": method(-0.04, 0.48),
            }
        },
        {
            "methods": {
                "bpso": method(0.00, 0.52),
                "gwo": method(-0.03, 0.49),
                "random_search": method(None, None, failed=True),
            }
        },
    ]
    summary = summarize_seeds(records, tolerance_pp=1.0)
    assert summary["bpso"]["median_gap_vs_all_k"] == -0.01
    assert summary["bpso"]["within_tolerance"] is True
    assert summary["gwo"]["within_tolerance"] is False
    assert summary["random_search"]["failures"] == 1
    assert summary["random_search"]["median_macro_f1"] == 0.48