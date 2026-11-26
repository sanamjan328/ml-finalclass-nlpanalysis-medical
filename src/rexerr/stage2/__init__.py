"""Stage 2: full-data baselines, per-type analysis, and report-context features.

The notebook ``notebooks/stage2_rexerr.ipynb`` drives this subpackage. Logic
lives here so it can be tested; the notebook only calls it and shows results.

Modules
-------
runlog
    Run records with a code fingerprint, so every result is traceable even
    when the project is not a git repository.
data
    Load the cleaned detection tables, check them, and sample by patient.
baseline
    Step 2: full-data sentence-only LinearSVC, view and C tuning on
    validation, and the learning curve.
ceiling
    Step 3: cross-split text ceiling, seen vs unseen sentences, and the
    error types a sentence-only model cannot see.
per_type
    Step 4: recall per error type and group, with patient-bootstrap
    intervals, and error-vs-no-error scores.
context
    Step 5: order-free report-context features (repetition and consistency)
    and the feature-set comparison.
lexicon
    Step 6: vocabulary and word-pair features from training originals, for
    typos and homophones.
significance
    Step 7: paired patient bootstrap and McNemar (Holm) against the
    sentence-only model, overall and per error type.
rq2_minimal
    Step 8: one-view, few-seed BPSO / GWO / random search with the stage-1
    selection code, refit on full data, reported as a negative result.
final
    Step 9: the single test evaluation of the model chosen on validation.
"""

from rexerr.stage2.data import (
    DETECTION_SPLITS,
    Stage2Data,
    label_table,
    load_stage2_data,
    position_leak_table,
    sample_patients,
    split_summary,
    type_table,
    validate_stage2_data,
)
from rexerr.stage2.runlog import (
    RunRecorder,
    code_fingerprint,
    environment_report,
    load_summary,
    timed,
)

__all__ = [
    "DETECTION_SPLITS",
    "RunRecorder",
    "Stage2Data",
    "code_fingerprint",
    "environment_report",
    "label_table",
    "load_stage2_data",
    "load_summary",
    "position_leak_table",
    "sample_patients",
    "split_summary",
    "timed",
    "type_table",
    "validate_stage2_data",
]
