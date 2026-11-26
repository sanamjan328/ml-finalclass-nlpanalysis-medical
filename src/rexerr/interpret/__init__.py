"""Linear contributions, tree explanations, and qualitative error groups."""

from rexerr.interpret.errors import review_errors
from rexerr.interpret.gain import GainImportance, gain_importance
from rexerr.interpret.linear import Coefficient, Contribution, sentence_contributions, top_coefficients
from rexerr.interpret.tree_shap import TreeShapResult, tree_shap

__all__ = [
    "Coefficient",
    "Contribution",
    "GainImportance",
    "TreeShapResult",
    "gain_importance",
    "review_errors",
    "sentence_contributions",
    "top_coefficients",
    "tree_shap",
]
