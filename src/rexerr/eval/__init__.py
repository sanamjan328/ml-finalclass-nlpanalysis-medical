"""Metrics, bootstrap intervals, significance tests, and cost fronts."""

from rexerr.eval.bootstrap import paired_patient_bootstrap
from rexerr.eval.cost import measure_model_cost
from rexerr.eval.mcnemar import mcnemar_predictions
from rexerr.eval.metrics import detection_scores, macro_f1
from rexerr.eval.nemenyi import friedman_nemenyi
from rexerr.eval.pareto import pareto_front
from rexerr.eval.rq1 import run_rq1
from rexerr.eval.shortcuts import shortcut_drops
from rexerr.eval.stability import nogueira_stability
from rexerr.eval.stats_tests import holm, wilcoxon_signed_rank

__all__ = [
    "detection_scores",
    "friedman_nemenyi",
    "holm",
    "macro_f1",
    "mcnemar_predictions",
    "measure_model_cost",
    "nogueira_stability",
    "pareto_front",
    "paired_patient_bootstrap",
    "run_rq1",
    "shortcut_drops",
    "wilcoxon_signed_rank",
]
