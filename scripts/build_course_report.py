"""Write the course-report Word document from the saved sample results."""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "reports" / "figures"
OUT = ROOT / "reports" / "ReXErr_Sample_Report.docx"

NAVY = RGBColor(0x1F, 0x4E, 0x79)


def shade(cell, hex_color: str) -> None:
    element = OxmlElement("w:shd")
    element.set(qn("w:fill"), hex_color)
    element.set(qn("w:val"), "clear")
    cell._tc.get_or_add_tcPr().append(element)


def set_run_font(run, size: int, bold: bool = False, color: RGBColor | None = None) -> None:
    run.font.name = "Calibri"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    run.font.size = Pt(size)
    run.bold = bold
    if color is not None:
        run.font.color.rgb = color


def add_paragraph(document: Document, text: str, *, size: int = 12, bold: bool = False, center: bool = False, space_after: int = 8):
    paragraph = document.add_paragraph()
    paragraph.paragraph_format.space_after = Pt(space_after)
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.line_spacing = 1.12
    if center:
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run(text)
    set_run_font(run, size, bold)
    return paragraph


def add_heading_text(document: Document, text: str) -> None:
    paragraph = document.add_paragraph()
    paragraph.paragraph_format.space_before = Pt(16)
    paragraph.paragraph_format.space_after = Pt(8)
    run = paragraph.add_run(text)
    set_run_font(run, 16, True, NAVY)


def add_caption(document: Document, text: str) -> None:
    add_paragraph(document, text, size=10, bold=False, center=True, space_after=12)


def add_figure(document: Document, filename: str, caption: str, width: float = 6.3) -> None:
    path = FIGURES / filename
    if not path.is_file():
        add_paragraph(document, f"[Figure missing: {filename}]")
        return
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    run.add_picture(str(path), width=Inches(width))
    add_caption(document, caption)


def add_table(document: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = document.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    for index, header in enumerate(headers):
        cell = table.rows[0].cells[index]
        cell.text = ""
        run = cell.paragraphs[0].add_run(header)
        set_run_font(run, 10, True, RGBColor(0xFF, 0xFF, 0xFF))
        shade(cell, "1F4E79")
    for row_index, row in enumerate(rows):
        for col_index, value in enumerate(row):
            cell = table.rows[row_index + 1].cells[col_index]
            cell.text = ""
            run = cell.paragraphs[0].add_run(value)
            set_run_font(run, 10)
            if row_index % 2 == 1:
                shade(cell, "F3F6F9")
    document.add_paragraph().paragraph_format.space_after = Pt(6)


def build() -> None:
    document = Document()
    section = document.sections[0]
    section.top_margin = Inches(0.85)
    section.bottom_margin = Inches(0.85)
    section.left_margin = Inches(0.9)
    section.right_margin = Inches(0.9)
    styles = document.styles["Normal"]
    styles.font.name = "Calibri"
    styles.font.size = Pt(12)

    add_paragraph(document, "DSCI 6601 Practical Machine Learning", size=12, center=True, space_after=2)
    add_paragraph(document, "Fall 2026", size=12, center=True, space_after=10)
    add_paragraph(
        document,
        "Classical Detection of Sentence-Level Errors in Chest X-ray Reports",
        size=22,
        bold=True,
        center=True,
        space_after=6,
    )
    add_paragraph(document, "ReXErr-v1 sample study", size=14, center=True, space_after=12)
    add_paragraph(document, "Kuerban Sainaimujiang", size=12, center=True, space_after=2)
    add_paragraph(document, "Student number 202584862", size=12, center=True, space_after=14)
    add_paragraph(
        document,
        "This report uses the audited full dataset for description and a 3,000-patient training sample for the models. The official test split has not been scored.",
        size=11,
        center=True,
    )

    add_heading_text(document, "1. Research problem statement")
    add_paragraph(
        document,
        "Chest X-ray reports are read as a sequence of short sentences. A single changed word, a missing negation, or an inserted device can alter the clinical meaning of a sentence while leaving the rest of the report intact. ReXErr-v1 supplies sentence pairs in which an original MIMIC-CXR sentence has been left unchanged, rewritten into an error, or replaced by neutral prior-study wording. The modeling task is to decide, from the sentence that a reader would see, whether that sentence is unchanged, erroneous, or neutral, and then to name the error type when an error is present.",
    )
    add_paragraph(
        document,
        "The project asks three questions, all of them restricted to classical CPU models. First, which text representation is more useful: character n-grams, byte-pair-encoding subword n-grams, or the two concatenated. Second, whether a binary particle-swarm search or a binary grey-wolf search can keep about one tenth of a chi-squared feature set and still match the macro-F1 of the full filtered set. Third, which classifier offers the better macro-F1 for the CPU time it consumes. Deep learning and transformers are outside the scope of the course project.",
    )
    add_paragraph(
        document,
        "Two decision rules fix the representation question. Hypothesis H1a says the concatenated view must beat the stronger single view by at least 1 percentage point, and the lower end of a 95% patient-bootstrap interval must lie above zero. Hypothesis H1b says character n-grams must recall Add typo and Change to homophone sentences more often than the subword view, again with the interval above zero. The feature-selection question treats a mask larger than 10% of the filtered columns as a failed search, asks the median macro-F1 over 20 seeds to stay within 1 percentage point of the all-column baseline, and compares optimizers with a Wilcoxon signed-rank test on those 20 paired seeds. The cost question looks for a Pareto front of macro-F1 against inference time.",
    )

    add_heading_text(document, "2. Aim")
    add_paragraph(
        document,
        "The aim is to build a leakage-safe classical pipeline that detects sentence-level errors in ReXErr-v1 and reports both accuracy and cost. The pipeline compares three text views, searches a reduced feature mask under a fixed evaluation budget, times five classifiers, and then passes detected errors to a second model that names the error type. Every comparison is grouped by patient, so sentences from the same person never sit in both a training fold and a held-out fold.",
    )
    add_paragraph(
        document,
        "The designated training sample is 3,000 patients, seed 6601, containing 64,792 sentences. That sample is large enough to exercise the full code path and small enough to run on a laptop CPU. It is a development sample. The 20-seed search and the official test evaluation remain for a later, frozen configuration.",
    )

    add_heading_text(document, "3. Motivation")
    add_paragraph(
        document,
        "Radiology reports are a high-stakes text. An erroneous sentence can assert a device that is absent, deny a finding that is present, or move a finding to the wrong side of the chest. A detector that only memorizes frequent report templates will look strong on repeated wording and still miss a one-character typo or a rewritten negation. The dataset makes that distinction measurable: some errors are local edits of one to three characters, and others replace a large part of the sentence.",
    )
    add_paragraph(
        document,
        "A classical model is the right first instrument for this course. Character n-grams can see a typo that a word model skips. A linear support-vector machine has coefficients that map back to those n-grams. A feature search with a few hundred fits can be timed, repeated, and compared with chi-squared, mutual information, and L1 logistic rankings of the same width. The cost of each classifier can be stated in seconds and in milliseconds per thousand sentences, which is the quantity a deployment decision actually needs.",
    )
    add_paragraph(
        document,
        "The label mix also motivates the metric. Neutral sentences are about 1.4% of the data. Accuracy would be dominated by the unchanged class. Macro-F1 gives the rare class a voice, and erroneous-class recall is reported beside it because a missed error is the failure the detector is meant to reduce.",
    )

    add_heading_text(document, "4. Dataset")
    add_paragraph(
        document,
        "ReXErr-v1 is a sentence-level corpus derived from chest X-ray reports. Each modeling row carries a document identifier, a study identifier, a subject identifier, the original sentence, the sentence presented to the model, a three-way label, and an error type. The text the model sees is the error sentence. The grouping key is the subject identifier. The official training, validation, and test files share no patients.",
    )
    add_paragraph(
        document,
        "The label error_present takes three values: 0 for unchanged, 1 for erroneous, and 2 for neutral. The error type is recorded for erroneous sentences. This release contains 11 error types. The type “Add contradictions,” described in the dataset paper, does not appear in these files. When a sentence has no error, the type field is “Not applicable,” and the type classifier is never trained on that label.",
    )
    add_table(
        document,
        ["Split", "All rows", "Modeling rows", "Modeling patients", "Sentences per patient"],
        [
            ["Train", "1,412,160", "1,376,739", "62,139", "22.16"],
            ["Validation", "11,350", "11,091", "482", "23.01"],
            ["Test", "19,859", "19,383", "289", "67.07"],
        ],
    )
    add_paragraph(
        document,
        "Modeling rows are those whose error sentence is not blank. A blank error sentence with label 1 is an omission: the error is the absence of the sentence. Omissions define the task and are excluded from detection in every split. The training file has 35,421 such rows, the validation file 259, and the test file 476. Almost all of them are false negations. Four additional training rows are blank for another reason and are held aside from both detection and the omission count.",
    )
    add_paragraph(
        document,
        "The 11 erroneous types on the training rows that still have text, from most to least common, are false prediction (167,800), add typo (87,858), add medical device (67,312), change location (65,411), false negation (63,953), change severity (54,507), change position of device (24,556), change name of device (22,965), add repetition (21,338), change to homophone (7,784), and change measurement (6,632).",
    )
    add_paragraph(
        document,
        "A clinician review of 100 synthetic reports in the release marks 83 acceptable and 17 not. That review checks the synthetic errors. It is not a score for the detector.",
    )

    add_heading_text(document, "5. Data EDA")
    add_paragraph(
        document,
        "The exploratory analysis uses the modeling sentences, after omissions have been removed. The label mix is stable across the official splits: about 56% unchanged, 43% erroneous, and 1.4% neutral. Test patients contribute about 67 sentences each, against about 22 in training, so a sentence-level score gives test patients more influence. Evaluation therefore resamples patients, not sentences.",
    )
    add_figure(document, "01_split_and_labels.png", "Figure 1. Sentences per patient and the three-class mix on the official splits.")
    add_figure(document, "02_error_types.png", "Figure 2. Counts of the 11 error types. False prediction dominates; change measurement and homophone are rare.")
    add_paragraph(
        document,
        "Balanced class weights follow from those counts. For the three-class task the weights are about 0.60 for unchanged, 0.78 for erroneous, and 23.73 for neutral. Among error types, false prediction receives weight 0.32 and change measurement receives weight 8.09. Macro-F1 will move when the rare types move.",
    )
    add_paragraph(
        document,
        "The relationship between the original sentence and the error sentence is not one mechanism. Some rows insert a new sentence, so the original text is blank. Some omit the sentence. Some keep the text identical. Some rewrite it. Unchanged rows are mostly identical to the original, yet 26,137 training rows are labeled unchanged even though the wording differs. Neutral rows are reworded and are still not called errors. Add medical device and add repetition are insertions. About 36% of false-negation rows are blank and therefore leave the detection task; the false negations that remain are rewrites.",
    )
    add_figure(document, "03_error_mechanism.png", "Figure 3. How original text, error text, and the label relate.")
    add_paragraph(
        document,
        "Most unchanged and erroneous sentences are short: a median near 7 or 8 words and about 50 characters. Neutral sentences are about twice as long, with a median near 15 words and 98 characters, because they carry prior-study wording. Length alone can separate neutral from the other two labels, which is one reason a linear model can score that rare class by using a shortcut.",
    )
    add_figure(document, "04_sentence_length.png", "Figure 4. Word-length distributions. Neutral sentences are the long class.")
    add_paragraph(
        document,
        "Among sentences rewritten in place, the median character edit is 1 for add typo and change measurement, 3 for change to homophone, 4 for change location, 7 for change severity, and 23 for false negation. Character n-grams of length 2–5 are aimed at the local edits. A false negation that remains in the text replaces a large share of the sentence. Insertions have no in-place edit and are absent from that comparison.",
    )
    add_figure(document, "05_edit_distance.png", "Figure 5. Median character edits by error type for sentences rewritten in place.")
    add_paragraph(
        document,
        "Repeated templates set a high text-only ceiling. The 10,000 most common training sentences cover 41% of training rows. On the test modeling rows, assigning each exact sentence its own majority label reaches accuracy 0.969 and macro-F1 0.973. A majority-class baseline that always predicts unchanged reaches accuracy 0.557 and macro-F1 0.238. On the full training modeling rows the same ceiling is macro-F1 0.9546, and only 63% of training rows sit on a single-label string, so some repeated templates disagree with themselves. The ceiling is an upper bound for any model that sees only the sentence string. It is fit on the split it scores, and it is not a deployable system.",
    )
    add_figure(document, "06_text_ceiling.png", "Figure 6. Template concentration and the text-only ceiling.")
    add_paragraph(
        document,
        "A 40,000-sentence sample was used to freeze the text settings. Character features fall from 25,385 at min_df = 2 to 16,945 at min_df = 5, then decline more slowly, so min_df = 5 is the working setting. After that filter the vocabulary is still far larger than either candidate width, so both k = 2,000 and k = 5,000 remain in the design. The sample experiments below use k = 2,000.",
    )

    add_heading_text(document, "6. Methodology")
    add_paragraph(
        document,
        "The pipeline is classical and CPU-only. Text is normalized with Unicode NFKC and lowercased. Stop words are kept, and there is no stemming, because negation, laterality, digits, and units are part of the clinical signal. The model never sees the original sentence at prediction time. Edit distance is used only in the exploratory analysis.",
    )
    add_paragraph(
        document,
        "Three views are compared. View A is character n-grams of order 2–5 with word-boundary padding. View B is byte-pair encoding with a vocabulary on the order of 8,000 tokens, then word n-grams of order 1–3. View C concatenates A and B. Term frequency is sublinear. The vectorizer, the byte-pair model, the chi-squared filter, and any scaler are fit inside the training fold only. A grouped stratified fold assigns every sentence of a patient to one side of the split. The inner hold-out used for fitness and timing is the first fold of that split.",
    )
    add_paragraph(
        document,
        "Five classifiers are available: a linear support-vector machine, L1 and L2 logistic regression with the saga solver, complement naive Bayes, and LightGBM. Class weights are balanced. LightGBM is fit only after the chi-squared filter, with the number of leaves between 15 and 63 and column subsampling below 1. In the sample runs the linear SVM and logistic models use C = 1, and complement naive Bayes uses alpha = 1. Logistic regression is allowed 8,000 iterations. On this sample it reached that limit, so logistic coefficients are reported as unfinished.",
    )
    add_paragraph(
        document,
        "Feature selection starts from the 2,000 chi-squared columns of view A. A mask is scored by a linear SVM on the inner hold-out. The fitness is 0.99 times one minus macro-F1, plus 0.01 times the fraction of columns kept. An empty mask, or a mask wider than 10% of the 2,000 columns, is infeasible and is not given an SVM fit. Binary particle-swarm optimization and binary grey-wolf optimization share a shifted sigmoid transfer function, so a step of zero maps to a 5% bit probability rather than 50%. Random search draws the same number of masks. The budget is 20 agents and 30 iterations, 600 evaluations. Equal-count baselines keep the same number of columns using chi-squared, mutual information, or the absolute multinomial coefficients of an L1 logistic model, all fit on the training side of the fold.",
    )
    add_paragraph(
        document,
        "The primary metric is macro-F1 over the three detection labels. Erroneous-class recall is reported with it. Uncertainty for the representation comparison uses a patient bootstrap. Two seeds are available for the search, so the Wilcoxon signed-rank test is not computed; that test needs the 20 paired seeds in the design. Stability of the selected columns is summarized with the Nogueira index. Classifier cost records training seconds, the median of five predict calls in milliseconds per 1,000 sentences, and the joblib size in megabytes. The Pareto front keeps a model when no other model is at least as accurate and at least as fast, with one of those two strict.",
    )
    add_paragraph(
        document,
        "A two-stage model then separates detection from typing. The detector is trained on every row. The type classifier is trained only on rows labeled erroneous, so “Not applicable” is not one of its classes. Two type scores are kept separate: macro-F1 on all ground-truth errors, and macro-F1 on the ground-truth errors that the detector also flags. False alarms and missed errors are counted beside the second score.",
    )
    add_paragraph(
        document,
        "Shortcut probes ask whether the fitted linear SVM depends on four surface families: negation, laterality, digits, and units. The model, the character view, and the chi-squared filter stay as they were fit. One family at a time is blanked in the hold-out sentences, and the drop is the original macro-F1 minus the masked macro-F1.",
    )

    add_heading_text(document, "7. Results")
    add_paragraph(
        document,
        "The training sample is 3,000 patients, seed 6601, with 64,792 sentences: 36,141 unchanged, 27,794 erroneous, and 857 neutral. Representation scores use five grouped folds and 200 bootstrap resamples. The search uses a second seed, 6602, on the same patient sample, with a fresh inner split for that seed.",
    )
    add_paragraph(document, "Representation. Macro-F1 and erroneous recall for the three views are as follows.", bold=True, space_after=4)
    add_table(
        document,
        ["Classifier", "A", "B", "C", "Recall A", "Recall B", "Recall C"],
        [
            ["Linear SVM", "0.5034", "0.5103", "0.4951", "0.6339", "0.6853", "0.6853"],
            ["Logistic L2", "0.4250", "0.4017", "0.4567", "0.6853", "0.3621", "0.6449"],
            ["Complement NB", "0.4538", "0.4866", "0.4780", "0.6045", "0.6509", "0.6369"],
        ],
    )
    add_figure(document, "rq1_macro_f1.png", "Figure 7. Macro-F1 by view on the 3,000-patient sample.")
    add_paragraph(document, "H1a, concatenated view minus the stronger single view:", bold=True, space_after=4)
    add_table(
        document,
        ["Classifier", "Best single view", "Gain", "95% interval", "Supported"],
        [
            ["Linear SVM", "B", "−0.0152", "[−0.0328, 0.0009]", "No"],
            ["Logistic L2", "A", "+0.0317", "[0.0068, 0.0632]", "Yes"],
            ["Complement NB", "B", "−0.0087", "[−0.0259, 0.0022]", "No"],
        ],
    )
    add_paragraph(
        document,
        "For the designated linear SVM, view C is 1.52 percentage points below view B, and the interval stays at or below zero. H1a is unsupported for that model.",
    )
    add_paragraph(document, "H1b, character recall minus BPE recall on typo and homophone sentences. The sample has 316 typo sentences and 26 homophone sentences.", bold=True, space_after=4)
    add_table(
        document,
        ["Classifier", "Slice", "Rows", "Recall difference", "95% interval", "Supported"],
        [
            ["Linear SVM", "Pooled", "342", "−0.1228", "[−0.1769, −0.0659]", "No"],
            ["Linear SVM", "Add typo", "316", "−0.1456", "[−0.2000, −0.0869]", "No"],
            ["Linear SVM", "Homophone", "26", "+0.1538", "[−0.0455, 0.3572]", "No"],
            ["Complement NB", "Pooled", "342", "−0.0614", "[−0.1003, −0.0143]", "No"],
        ],
    )
    add_paragraph(
        document,
        "The linear SVM interval on the pooled slice lies entirely below zero, so BPE has the higher recall there. The homophone interval is wide. The saved table marks logistic L2 as supported. Those logistic fits use the same saga solver that later stopped at 8,000 iterations on this sample, so the logistic support flags are unfinished coefficients.",
    )
    add_paragraph(document, "Feature selection. Each row is a linear SVM on the inner hold-out after a 600-evaluation search.", bold=True, space_after=4)
    add_table(
        document,
        ["Seed", "Method", "Macro-F1", "All 2,000", "Gap", "Columns"],
        [
            ["6601", "BPSO", "0.5226", "0.5061", "+0.0165", "128"],
            ["6601", "GWO", "0.5047", "0.5061", "−0.0014", "122"],
            ["6601", "Random search", "0.5185", "0.5061", "+0.0124", "106"],
            ["6602", "BPSO", "0.5084", "0.4942", "+0.0142", "93"],
            ["6602", "GWO", "0.5051", "0.4942", "+0.0109", "105"],
            ["6602", "Random search", "0.4949", "0.4942", "+0.0007", "97"],
        ],
    )
    add_figure(document, "rq2_search_gaps.png", "Figure 8. Linear SVM gap versus all 2,000 columns, for the two saved seeds.")
    add_paragraph(
        document,
        "Median gaps are +0.0153 for BPSO, +0.0048 for GWO, and +0.0066 for random search. GWO and random search sit inside the ±1 percentage point band. BPSO’s median gain is larger than that band. All six runs were feasible. Each search took about 5 seconds. At the same column count, chi-squared, mutual information, and L1 logistic score below the search mask on every row. The strongest comparison is BPSO at seed 6601: 0.5226 against 0.4711, 0.4848, and 0.4526. Both L1 rankings stopped at 8,000 iterations.",
    )
    add_figure(document, "rq2_equal_count.png", "Figure 9. Equal-count baselines beside each search mask. Bars are the linear SVM gap versus all 2,000 columns.")
    add_paragraph(
        document,
        "Nogueira stability is −0.0202 for BPSO, −0.0415 for GWO, and −0.0431 for random search. The two seeds share 4, 2, and 1 columns. The masks have not settled on a common set.",
    )
    add_paragraph(document, "The same masks scored with the other finished classifiers, as a gap versus all 2,000 columns:", bold=True, space_after=4)
    add_table(
        document,
        ["Mask", "Linear SVM", "Complement NB", "LightGBM"],
        [
            ["BPSO, 6601", "+0.0165", "−0.0125", "+0.0272"],
            ["BPSO, 6602", "+0.0142", "+0.0117", "−0.0275"],
            ["GWO, 6601", "−0.0014", "+0.0115", "+0.0339"],
            ["GWO, 6602", "+0.0109", "+0.0096", "+0.0333"],
            ["Random, 6601", "+0.0124", "+0.0217", "−0.0168"],
            ["Random, 6602", "+0.0007", "+0.0215", "−0.0057"],
        ],
    )
    add_paragraph(document, "Cost on one hold-out, seed 6601, after the chi-squared filter. View fitting took 0.247 seconds and the filter took 0.014 seconds.", bold=True, space_after=4)
    add_table(
        document,
        ["Classifier", "Macro-F1", "Train", "ms / 1,000", "Size", "Converged", "Front"],
        [
            ["Linear SVM", "0.5061", "0.092 s", "0.513", "0.047 MB", "Yes", "Yes"],
            ["Logistic L1", "0.3088", "234 s", "0.520", "0.047 MB", "No", "No"],
            ["Logistic L2", "0.4616", "23.5 s", "0.503", "0.047 MB", "No", "No"],
            ["Complement NB", "0.4624", "0.002 s", "0.330", "0.108 MB", "Yes", "Yes"],
            ["LightGBM", "0.4673", "2.61 s", "23.1", "1.071 MB", "Yes", "No"],
        ],
    )
    add_figure(document, "rq3_pareto.png", "Figure 10. Macro-F1 against inference time. Circles are on the Pareto front.")
    add_paragraph(
        document,
        "The front, from fastest to slowest, is complement naive Bayes and the linear SVM. LightGBM has both a lower macro-F1 and a longer inference time than the linear SVM.",
    )
    add_paragraph(
        document,
        "Two-stage typing. Both stages are linear SVMs. Detection macro-F1 is 0.5061 and erroneous recall is 0.6309. Of 401 true errors on the hold-out, the detector flags 253, misses 148, and raises 130 false alarms. Type macro-F1 is 0.4276 on all 401 true errors and 0.4779 on the 253 that were flagged. The training rows contained all 11 types.",
    )
    add_table(
        document,
        ["Error type", "Support", "Precision", "Recall", "F1"],
        [
            ["Add medical device", "48", "0.7368", "0.8750", "0.8000"],
            ["Add repetition", "12", "0.0000", "0.0000", "0.0000"],
            ["Add typo", "67", "0.5306", "0.3881", "0.4483"],
            ["Change location", "40", "0.4000", "0.6000", "0.4800"],
            ["Change measurement", "1", "0.0000", "0.0000", "0.0000"],
            ["Change name of device", "23", "0.2593", "0.3043", "0.2800"],
            ["Change position of device", "27", "0.5556", "0.5556", "0.5556"],
            ["Change severity", "29", "0.5278", "0.6552", "0.5846"],
            ["Change to homophone", "5", "0.5000", "0.4000", "0.4444"],
            ["False negation", "27", "0.4474", "0.6296", "0.5231"],
            ["False prediction", "122", "0.7917", "0.4672", "0.5876"],
        ],
    )
    add_figure(document, "two_stage_types.png", "Figure 11. Type F1 on hold-out sentences that are truly erroneous.")
    add_paragraph(document, "Surface cues. The same linear SVM is scored after one family is blanked in the hold-out text.", bold=True, space_after=4)
    add_table(
        document,
        ["Family", "Hold-out sentences", "Macro-F1 drop"],
        [
            ["Negation", "238", "+0.0022"],
            ["Laterality", "329", "−0.0129"],
            ["Digit", "29", "0.0000"],
            ["Unit", "5", "0.0000"],
        ],
    )
    add_figure(document, "shortcut_drops.png", "Figure 12. Hold-out macro-F1 drop after blanking one cue family.")
    add_paragraph(
        document,
        "Removing laterality raises the hold-out score by 0.0129. Removing digits or units leaves it unchanged. Removing negation lowers it by 0.0022.",
    )

    add_heading_text(document, "8. Key findings")
    add_paragraph(
        document,
        "The sample supports five findings, each tied to the designated linear SVM unless another model is named.",
    )
    add_paragraph(
        document,
        "First, concatenating character and subword features does not improve the linear SVM. View B reaches macro-F1 0.5103 and view C reaches 0.4951. The gain is −1.52 percentage points, and the 95% interval is [−0.0328, 0.0009]. H1a is unsupported for this model.",
    )
    add_paragraph(
        document,
        "Second, character n-grams do not recall typo and homophone sentences more often than BPE. On 342 pooled sentences the recall difference is −0.1228, and the interval lies entirely below zero. The 26 homophone sentences are too few for a stable comparison. H1b is unsupported for the linear SVM.",
    )
    add_paragraph(
        document,
        "Third, a search mask of about 100 columns can beat all 2,000 chi-squared columns for the linear SVM, and it beats chi-squared, mutual information, and L1 rankings of the same width. BPSO’s median gap is +1.53 percentage points. The two seeds share only a few columns, with Nogueira indices near zero, so the selected features have not stabilized. A signed-rank comparison waits for 20 seeds.",
    )
    add_paragraph(
        document,
        "Fourth, the cost front on this hold-out contains complement naive Bayes, at 0.330 milliseconds per thousand sentences and macro-F1 0.4624, and the linear SVM, at 0.513 milliseconds and macro-F1 0.5061. LightGBM is slower and less accurate than the linear SVM on this sample. Logistic regression did not converge within 8,000 iterations.",
    )
    add_paragraph(
        document,
        "Fifth, once a sentence is known to be erroneous, naming its type is a harder and more uneven task. Type macro-F1 is 0.4276 on all true errors and 0.4779 on the errors the detector flags. Add medical device reaches F1 0.800 on 48 sentences. Add repetition and the single change-measurement sentence reach F1 0. Blanking negation, laterality, digits, or units moves detection macro-F1 by about one point or less, so this linear SVM is not relying on any one of those four families alone.",
    )
    add_paragraph(
        document,
        "These findings sit far below the text-only ceiling of macro-F1 0.95 on the full training rows. The ceiling memorizes exact strings. The sample models have to generalize, and the neutral class has only 857 sentences in the sample, which pulls macro-F1 down even when the two large classes are reasonably separated.",
    )

    add_heading_text(document, "9. Conclusion")
    add_paragraph(
        document,
        "A classical, patient-grouped pipeline can be run end to end on ReXErr-v1, from an audit of omissions and error types through representation, feature search, cost, type classification, and shortcut probes. On this sample, the linear SVM prefers the BPE view to the concatenated view, and BPE recalls local typo and homophone edits more often than character n-grams. A binary search that keeps about 5–6% of a 2,000-column chi-squared matrix improves on both the full filtered matrix and the equal-count statistical rankings, while the two seeds select different columns. Complement naive Bayes is the fast model and the linear SVM is the stronger detection model. A second linear SVM, trained only on erroneous sentences, names some error types well and misses others, especially the rare ones.",
    )
    add_paragraph(
        document,
        "The sample is a development result. It uses two seeds where the design asks for 20, one feature width where the design keeps two, and fixed hyperparameters where a later run may tune them. Logistic coefficients on this sample are unfinished. The official test split has not been used. The next completed experiment, if the configuration is frozen, is the 20-seed search on the chosen view, followed by one evaluation on the test patients.",
    )
    add_paragraph(
        document,
        "Course project, DSCI 6601, Fall 2026. Author: Kuerban Sainaimujiang (202584862).",
        size=11,
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    document.save(OUT)
    print(OUT)


if __name__ == "__main__":
    build()
