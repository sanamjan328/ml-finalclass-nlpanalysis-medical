"""Programmatic audit of the official ReXErr-v1 sentence and report splits.

The ceiling is fit on the same split it scores. It is an upper bound on what
sentence text can predict, and it is not a test-set result.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from rexerr.config import BaseConfig
from rexerr.data.load import load_clinician_review, load_report_split, load_sentence_split

MECHANISM_ORDER = ("Omitted", "Added", "Identical text", "Rewritten")
DETECTION_LABELS = (0, 1, 2)
_WHITESPACE = re.compile(r"\s+")

INCONSISTENCY_HELP = {
    "type_on_unchanged_or_neutral": (
        "Label is unchanged or neutral, and error_type names a specific error."
    ),
    "error_without_type": (
        "Label is erroneous, and error_type is blank or Not applicable."
    ),
    "unknown_error_type": (
        "Label is erroneous, and error_type is outside the configured list."
    ),
    "unchanged_but_rewritten": (
        "Label is unchanged, both sentences have text, and the texts differ."
    ),
    "erroneous_but_identical": (
        "Label is erroneous, both sentences have text, and the texts are equal."
    ),
    "neutral_but_identical": (
        "Label is neutral, both sentences have text, and the texts are equal."
    ),
    "blank_error_other_label": (
        "The error sentence is blank and the label is not the omission label."
    ),
}


def collapse_whitespace(value: object) -> str:
    """One space between tokens, with the ends stripped."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return _WHITESPACE.sub(" ", str(value)).strip()


def mechanism(original: pd.Series, error: pd.Series) -> pd.Series:
    """How the original sentence and the error sentence relate.

    The loader has already stripped the ends. Internal spacing stays as it
    was in the file, so a double space still counts as a different string.
    """
    orig = original.fillna("").astype("string")
    err = error.fillna("").astype("string")
    labels = np.select(
        [err.eq("").to_numpy(), orig.eq("").to_numpy(), orig.eq(err).to_numpy()],
        ["Omitted", "Added", "Identical text"],
        default="Rewritten",
    )
    return pd.Series(labels, index=original.index, dtype="string")


def classify_splice(parts: list[object], report: object) -> str:
    """Compare sentences, in file order, with the report they were spliced from.

    ``match`` means the non-empty sentences reconstruct the report after
    whitespace is collapsed. The other labels say how that reconstruction failed.
    """
    pieces = [collapse_whitespace(part) for part in parts]
    pieces = [piece for piece in pieces if piece]
    document = collapse_whitespace(report)
    if " ".join(pieces) == document:
        return "match"
    position = 0
    for piece in pieces:
        found = document.find(piece, position)
        if found == -1:
            return "out_of_order" if piece in document else "sentence_absent"
        position = found + len(piece)
    if document[position:].strip():
        return "report_text_uncovered"
    return "boundary_gap"


def _counts(values: pd.Series) -> dict[str, int]:
    ordered = values.value_counts(dropna=False)
    return {str(key): int(count) for key, count in ordered.items()}


def inconsistency_counts(
    frame: pd.DataFrame,
    *,
    omission_label: int,
    not_applicable: str,
    known_types: set[str],
) -> dict[str, int]:
    """Row counts for each label/text conflict."""
    label = frame["error_present"]
    error_type = frame["error_type"].fillna("").astype("string")
    original = frame["original_sentence"].fillna("").astype("string")
    error = frame["text"].fillna("").astype("string")
    both = original.ne("") & error.ne("")
    specific_type = ~error_type.isin({"", not_applicable})
    flags = {
        "type_on_unchanged_or_neutral": label.isin([0, 2]) & specific_type,
        "error_without_type": label.eq(1) & ~specific_type,
        "unknown_error_type": label.eq(1) & specific_type & ~error_type.isin(known_types),
        "unchanged_but_rewritten": label.eq(0) & both & original.ne(error),
        "erroneous_but_identical": label.eq(1) & both & original.eq(error),
        "neutral_but_identical": label.eq(2) & both & original.eq(error),
        "blank_error_other_label": error.eq("") & label.ne(omission_label),
    }
    return {name: int(mask.sum()) for name, mask in flags.items()}


def text_ceiling(frame: pd.DataFrame) -> dict[str, Any]:
    """Majority label of each distinct error sentence, scored on that same split.

    Ties keep the label that first reaches the winning count in file order.
    Blank error sentences are omitted from this bound.
    """
    text = frame["text"].fillna("").astype("string")
    keep = text.ne("")
    if not bool(keep.any()):
        return {
            "rows": 0,
            "unique_sentences": 0,
            "ambiguous_sentences": 0,
            "row_share_single_label": None,
            "majority_label": None,
            "majority_accuracy": None,
            "majority_macro_f1": None,
            "ceiling_accuracy": None,
            "ceiling_macro_f1": None,
        }
    text = text.loc[keep]
    observed_series = frame.loc[keep, "error_present"]
    counts = (
        pd.DataFrame({"text": text.to_numpy(), "error_present": observed_series.to_numpy()})
        .groupby(["text", "error_present"], sort=False)
        .size()
        .rename("n")
        .reset_index()
    )
    winner = counts.loc[
        counts.groupby("text", sort=False)["n"].idxmax(),
        ["text", "error_present"],
    ]
    predicted = text.map(dict(zip(winner["text"], winner["error_present"]))).to_numpy()
    observed = observed_series.to_numpy()
    majority = int(pd.Series(observed).mode().iloc[0])
    baseline = np.full_like(observed, majority)
    paired = pd.DataFrame({"text": text.to_numpy(), "error_present": observed})
    labels_per_text = paired.groupby("text", sort=False)["error_present"].nunique()
    single = text.map(labels_per_text).eq(1)
    return {
        "rows": int(keep.sum()),
        "unique_sentences": int(text.nunique()),
        "ambiguous_sentences": int((labels_per_text > 1).sum()),
        "row_share_single_label": float(single.mean()),
        "majority_label": majority,
        "majority_accuracy": float(accuracy_score(observed, baseline)),
        "majority_macro_f1": float(
            f1_score(observed, baseline, average="macro", labels=list(DETECTION_LABELS), zero_division=0)
        ),
        "ceiling_accuracy": float(accuracy_score(observed, predicted)),
        "ceiling_macro_f1": float(
            f1_score(observed, predicted, average="macro", labels=list(DETECTION_LABELS), zero_division=0)
        ),
    }


def _splice_summary(sentences: pd.DataFrame, reports: pd.DataFrame) -> dict[str, Any]:
    original_report = {
        str(study): text
        for study, text in zip(reports["study_id"], reports["original_report"])
    }
    error_report = {
        str(study): text
        for study, text in zip(reports["study_id"], reports["error_report"])
    }
    original_counts: dict[str, int] = {}
    error_counts: dict[str, int] = {}
    report_missing = 0
    studies = 0
    grouped = sentences.groupby("study_id", sort=False).indices
    original_text = sentences["original_sentence"].to_numpy()
    error_text = sentences["error_sentence"].to_numpy()
    for study_id, positions in grouped.items():
        studies += 1
        key = str(study_id)
        if key not in original_report:
            report_missing += 1
            continue
        original_label = classify_splice(original_text[positions].tolist(), original_report[key])
        error_label = classify_splice(error_text[positions].tolist(), error_report[key])
        original_counts[original_label] = original_counts.get(original_label, 0) + 1
        error_counts[error_label] = error_counts.get(error_label, 0) + 1
    sentence_studies = {str(study) for study in sentences["study_id"].unique()}
    report_studies = set(original_report)
    return {
        "studies": studies,
        "report_missing": report_missing,
        "reports_without_sentences": len(report_studies - sentence_studies),
        "original": original_counts,
        "error": error_counts,
    }


def audit_split(
    sentences: pd.DataFrame,
    reports: pd.DataFrame,
    *,
    label_names: dict[int, str],
    omission_label: int,
    not_applicable: str,
    known_types: set[str],
) -> dict[str, Any]:
    """Summarize one official split. The frame uses the loader schema."""
    frame = sentences.reset_index(drop=True)
    label = frame["error_present"]
    ways = mechanism(frame["original_sentence"], frame["text"])
    modeling = frame["text"].fillna("").astype("string").ne("")
    erroneous = modeling & label.eq(1)
    type_counts = _counts(frame.loc[erroneous, "error_type"])
    omissions = frame.loc[~modeling & label.eq(omission_label), "error_type"]
    patients = int(frame["subject_id"].nunique())
    modeling_patients = int(frame.loc[modeling, "subject_id"].nunique())
    rows = int(len(frame))
    modeling_rows = int(modeling.sum())
    return {
        "rows": rows,
        "patients": patients,
        "modeling_patients": modeling_patients,
        "studies": int(frame["study_id"].nunique()),
        "sentences_per_patient": (
            round(modeling_rows / modeling_patients, 2) if modeling_patients else None
        ),
        "empty_original": int(frame["original_sentence"].fillna("").astype("string").eq("").sum()),
        "empty_error": int((~modeling).sum()),
        "empty_error_type": int(frame["error_type"].fillna("").astype("string").eq("").sum()),
        "modeling_rows": modeling_rows,
        "label_counts": {
            label_names[code]: int(label.eq(code).sum()) for code in DETECTION_LABELS
        },
        "mechanisms": {name: int(ways.eq(name).sum()) for name in MECHANISM_ORDER},
        "inconsistencies": inconsistency_counts(
            frame,
            omission_label=omission_label,
            not_applicable=not_applicable,
            known_types=known_types,
        ),
        "exact_duplicate_rows": int(
            frame.duplicated(
                [
                    "subject_id",
                    "study_id",
                    "original_sentence",
                    "error_sentence",
                    "error_present",
                    "error_type",
                ]
            ).sum()
        ),
        "repeated_error_sentence_in_study": int(
            frame.loc[modeling].duplicated(["study_id", "text"]).sum()
        ),
        "omissions": int(len(omissions)),
        "omissions_by_type": _counts(omissions),
        "error_type_counts": type_counts,
        "ceiling": text_ceiling(frame),
        "splice": _splice_summary(frame, reports.drop_duplicates("study_id")),
    }


def _pair_counts(sets: dict[str, set[str]]) -> dict[str, int]:
    names = ("train", "validation", "test")
    pairs: dict[str, int] = {}
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            pairs[f"{left}_{right}"] = len(sets[left] & sets[right])
    return pairs


def clinician_summary(review: pd.DataFrame) -> dict[str, Any]:
    """Yes/no counts and the short comments from the 100-report review."""
    acceptable = review["acceptable"].map(collapse_whitespace)
    comments = review["comments"].map(collapse_whitespace)
    noted = review.loc[comments.ne(""), ["acceptable", "comments"]]
    return {
        "rows": int(len(review)),
        "acceptable": _counts(acceptable),
        "with_comment": int(comments.ne("").sum()),
        "comments": [
            {
                "acceptable": collapse_whitespace(row.acceptable),
                "comment": collapse_whitespace(row.comments),
            }
            for row in noted.itertuples(index=False)
        ],
    }


def build_audit(config: BaseConfig) -> dict[str, Any]:
    """Read every official split and return a JSON-ready audit."""
    known = set(config.error_types)
    splits: dict[str, Any] = {}
    subjects: dict[str, set[str]] = {}
    studies: dict[str, set[str]] = {}
    texts: dict[str, set[str]] = {}
    for split in ("train", "validation", "test"):
        sentences = load_sentence_split(config, split).drop(columns=["dicom_id"])
        reports = load_report_split(config, split)
        splits[split] = audit_split(
            sentences,
            reports,
            label_names=config.labels.names,
            omission_label=config.labels.omission_label,
            not_applicable=config.labels.not_applicable_type,
            known_types=known,
        )
        subjects[split] = set(sentences["subject_id"].tolist())
        studies[split] = set(sentences["study_id"].tolist())
        texts[split] = set(sentences.loc[sentences["text"].ne(""), "text"].tolist())
        del sentences, reports
    review = clinician_summary(load_clinician_review(config))
    return {
        "meta": {
            "generated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            "seed": config.runtime.seed,
            "n_jobs": config.runtime.n_jobs,
            "fast": config.runtime.fast,
            "config_hash": config.config_hash,
            "project": config.project_name,
        },
        "splits": splits,
        "overlap": {
            "subject": _pair_counts(subjects),
            "study": _pair_counts(studies),
            "shared_modeling_text": _pair_counts(texts),
        },
        "clinician": review,
    }


def _num(value: object) -> str:
    if isinstance(value, float):
        return f"{value:,.4f}" if abs(value) <= 1 else f"{value:,.2f}"
    if isinstance(value, int):
        return f"{value:,}"
    return "" if value is None else str(value)


def _table(headers: list[str], rows: list[list[object]]) -> str:
    head = "| " + " | ".join(headers) + " |"
    rule = "| " + " | ".join("---" for _ in headers) + " |"
    body = ["| " + " | ".join(_num(cell) if not isinstance(cell, str) else cell for cell in row) + " |" for row in rows]
    return "\n".join([head, rule, *body])


def _count_table(title_left: str, mapping: dict[str, int]) -> str:
    rows = [[key, count] for key, count in mapping.items()]
    if not rows:
        rows = [["(none)", 0]]
    return _table([title_left, "Count"], rows)


def render_audit(audit: dict[str, Any]) -> str:
    """Markdown report for ``reports/audit.md``."""
    meta = audit["meta"]
    lines = [
        "# ReXErr-v1 data audit",
        "",
        f"Generated {meta['generated_at']}.",
        f"Seed {meta['seed']}, n_jobs {meta['n_jobs']}, config `{meta['config_hash'][:12]}`.",
        "",
        "Empty strings are the normalized form of missing sentence text. "
        "A blank error sentence with label 1 is an omission. Omissions stay in this audit "
        "and are excluded from detection later, in every split.",
        "",
        "## 1. Official splits",
        "",
    ]
    split_rows = []
    for name, block in audit["splits"].items():
        split_rows.append(
            [
                name,
                block["rows"],
                block["modeling_rows"],
                block["patients"],
                block["modeling_patients"],
                block["studies"],
                f"{block['sentences_per_patient']:.2f}",
            ]
        )
    lines.append(
        _table(
            [
                "Split",
                "Rows",
                "Modeling rows",
                "Patients",
                "Modeling patients",
                "Studies",
                "Sentences per modeling patient",
            ],
            split_rows,
        )
    )
    lines.extend(
        [
            "",
            "Modeling rows have a non-blank error sentence. Sentences per modeling patient "
            "uses those rows. A patient who appears only on an omission row is counted in "
            "Patients and left out of Modeling patients.",
            "",
            "## 2. Blank text",
            "",
        ]
    )
    blank_rows = [
        [name, block["empty_original"], block["empty_error"], block["empty_error_type"]]
        for name, block in audit["splits"].items()
    ]
    lines.append(_table(["Split", "Blank original", "Blank error", "Blank error type"], blank_rows))
    lines.extend(
        [
            "",
            "Blank error sentences are the omission candidates. Blank originals are added sentences, "
            "mostly insertions such as a new device or a repetition.",
            "",
            "## 3. Labels and mechanisms",
            "",
        ]
    )
    for name, block in audit["splits"].items():
        lines.append(f"### {name}")
        lines.append("")
        lines.append(_count_table("Label", block["label_counts"]))
        lines.append("")
        lines.append(_count_table("Mechanism", block["mechanisms"]))
        lines.append("")
        lines.append("Erroneous sentences that still have text:")
        lines.append("")
        lines.append(_count_table("Error type", block["error_type_counts"]))
        lines.append("")
    lines.extend(["## 4. Label inconsistencies", ""])
    for key, help_text in INCONSISTENCY_HELP.items():
        lines.append(f"- `{key}`: {help_text}")
    lines.append("")
    headers = ["Split", *INCONSISTENCY_HELP.keys()]
    incon_rows = [
        [name, *[block["inconsistencies"][key] for key in INCONSISTENCY_HELP]]
        for name, block in audit["splits"].items()
    ]
    lines.append(_table(headers, incon_rows))
    lines.extend(["", "## 5. Duplicates", ""])
    dup_rows = [
        [name, block["exact_duplicate_rows"], block["repeated_error_sentence_in_study"]]
        for name, block in audit["splits"].items()
    ]
    lines.append(
        _table(
            ["Split", "Extra exact copies", "Repeated error sentence in a study"],
            dup_rows,
        )
    )
    lines.extend(
        [
            "",
            "An exact copy repeats subject, study, both sentences, the label, and the error type. "
            "A repeated error sentence is the same study and the same non-blank error text.",
            "",
            "## 6. Splice alignment",
            "",
            "For each study, non-empty sentences are joined in file order and compared with the "
            "report after whitespace collapse. `match` reconstructs the report. "
            "`out_of_order` means a sentence occurs in the report at an earlier position. "
            "`sentence_absent` means the sentence text is missing from the report. "
            "`report_text_uncovered` means the report still has text after every sentence was placed. "
            "`boundary_gap` means the sentences were found in order and the join still differed.",
            "",
        ]
    )
    for side in ("original", "error"):
        lines.append(f"### {side.capitalize()} report")
        lines.append("")
        side_rows = []
        for name, block in audit["splits"].items():
            counts = block["splice"][side]
            side_rows.append(
                [
                    name,
                    block["splice"]["studies"],
                    counts.get("match", 0),
                    counts.get("out_of_order", 0),
                    counts.get("sentence_absent", 0),
                    counts.get("report_text_uncovered", 0),
                    counts.get("boundary_gap", 0),
                    block["splice"]["report_missing"],
                ]
            )
        lines.append(
            _table(
                [
                    "Split",
                    "Studies",
                    "Match",
                    "Out of order",
                    "Sentence absent",
                    "Report text left",
                    "Boundary gap",
                    "Report missing",
                ],
                side_rows,
            )
        )
        lines.append("")
    lines.extend(["## 7. Cross-split overlap", ""])
    overlap = audit["overlap"]
    lines.append(_table(["Pair", "Patients", "Studies", "Shared modeling sentences"], [
        [pair, overlap["subject"][pair], overlap["study"][pair], overlap["shared_modeling_text"][pair]]
        for pair in overlap["subject"]
    ]))
    lines.extend(
        [
            "",
            "Patient overlap is the leakage check. Shared modeling sentences are template wording "
            "that appears in both splits, counted on non-blank error text.",
            "",
            "## 8. Omissions",
            "",
            "An omission is a blank error sentence whose label is erroneous. "
            "These rows define a deletion and are excluded from the detection task in every split.",
            "",
        ]
    )
    for name, block in audit["splits"].items():
        lines.append(f"### {name}: {block['omissions']:,} omissions")
        lines.append("")
        lines.append(_count_table("Error type", block["omissions_by_type"]))
        lines.append("")
    lines.extend(
        [
            "## 9. Text-only ceiling",
            "",
            "On the modeling rows of one split, every copy of a sentence receives that sentence's "
            "majority label. The ceiling is scored on the same rows, so it is an upper bound.",
            "",
        ]
    )
    ceiling_rows = []
    for name, block in audit["splits"].items():
        ceiling = block["ceiling"]
        ceiling_rows.append(
            [
                name,
                ceiling["rows"],
                ceiling["unique_sentences"],
                ceiling["ambiguous_sentences"],
                f"{ceiling['row_share_single_label']:.4f}"
                if ceiling["row_share_single_label"] is not None
                else "",
                f"{ceiling['majority_macro_f1']:.4f}" if ceiling["majority_macro_f1"] is not None else "",
                f"{ceiling['ceiling_accuracy']:.4f}" if ceiling["ceiling_accuracy"] is not None else "",
                f"{ceiling['ceiling_macro_f1']:.4f}" if ceiling["ceiling_macro_f1"] is not None else "",
            ]
        )
    lines.append(
        _table(
            [
                "Split",
                "Rows",
                "Unique sentences",
                "Ambiguous sentences",
                "Single-label row share",
                "Majority macro-F1",
                "Ceiling accuracy",
                "Ceiling macro-F1",
            ],
            ceiling_rows,
        )
    )
    clinician = audit["clinician"]
    lines.extend(["", "## 10. Clinician review", ""])
    lines.append(_count_table("Acceptable", clinician["acceptable"]))
    lines.extend(
        [
            "",
            f"Reviews: {clinician['rows']:,}. Reviews with a comment: {clinician['with_comment']:,}.",
            "",
        ]
    )
    if clinician["comments"]:
        lines.append("| Acceptable | Comment |")
        lines.append("| --- | --- |")
        for item in clinician["comments"]:
            comment = item["comment"].replace("|", "/")
            lines.append(f"| {item['acceptable']} | {comment} |")
        lines.append("")
    lines.append(
        "Cleaning, which comes next, changes the training split only. "
        "Validation and test stay as they are here, with omission rows excluded from detection "
        "and duplicate test rows flagged rather than deleted."
    )
    lines.append("")
    return "\n".join(lines)
