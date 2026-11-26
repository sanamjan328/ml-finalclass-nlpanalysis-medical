"""Classical classifiers, reference baselines, tuning, and the two-stage model."""

from rexerr.models.classifiers import build_classifier
from rexerr.models.two_stage import TwoStageModel, score_two_stage
from rexerr.models.reference import MajorityBaseline, SurfaceCueBaseline, cue_flags, mask_cues
from rexerr.models.tuning import TuneResult, calibrate_linear_svc, tune_classifier

__all__ = [
    "MajorityBaseline",
    "SurfaceCueBaseline",
    "TuneResult",
    "build_classifier",
    "TwoStageModel",
    "calibrate_linear_svc",
    "cue_flags",
    "mask_cues",
    "score_two_stage",
    "tune_classifier",
]
