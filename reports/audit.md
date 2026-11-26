# ReXErr-v1 data audit

Generated 2026-11-17T16:15:49+00:00.
Seed 6601, n_jobs 4, config `06188c90a222`.

Empty strings are the normalized form of missing sentence text. A blank error sentence with label 1 is an omission. Omissions stay in this audit and are excluded from detection later, in every split.

## 1. Official splits

| Split | Rows | Modeling rows | Patients | Modeling patients | Studies | Sentences per modeling patient |
| --- | --- | --- | --- | --- | --- | --- |
| train | 1,412,160 | 1,376,739 | 62,141 | 62,139 | 201,378 | 22.16 |
| validation | 11,350 | 11,091 | 482 | 482 | 1,635 | 23.01 |
| test | 19,859 | 19,383 | 289 | 289 | 2,708 | 67.07 |

Modeling rows have a non-blank error sentence. Sentences per modeling patient uses those rows. A patient who appears only on an omission row is counted in Patients and left out of Modeling patients.

## 2. Blank text

| Split | Blank original | Blank error | Blank error type |
| --- | --- | --- | --- |
| train | 196,446 | 35,421 | 0 |
| validation | 1,610 | 259 | 0 |
| test | 2,523 | 476 | 0 |

Blank error sentences are the omission candidates. Blank originals are added sentences, mostly insertions such as a new device or a repetition.

## 3. Labels and mechanisms

### train

| Label | Count |
| --- | --- |
| Unchanged | 767,287 |
| Erroneous | 625,533 |
| Neutral | 19,340 |

| Mechanism | Count |
| --- | --- |
| Omitted | 35,421 |
| Added | 196,446 |
| Identical text | 741,176 |
| Rewritten | 439,117 |

Erroneous sentences that still have text:

| Error type | Count |
| --- | --- |
| False prediction | 167,800 |
| Add typo | 87,858 |
| Add medical device | 67,312 |
| Change location | 65,411 |
| False negation | 63,953 |
| Change severity | 54,507 |
| Change position of device | 24,556 |
| Change name of device | 22,965 |
| Add repetition | 21,338 |
| Change to homophone | 7,784 |
| Change measurement | 6,632 |

### validation

| Label | Count |
| --- | --- |
| Unchanged | 6,161 |
| Erroneous | 5,037 |
| Neutral | 152 |

| Mechanism | Count |
| --- | --- |
| Omitted | 259 |
| Added | 1,610 |
| Identical text | 5,948 |
| Rewritten | 3,533 |

Erroneous sentences that still have text:

| Error type | Count |
| --- | --- |
| False prediction | 1,261 |
| Add typo | 675 |
| Add medical device | 571 |
| False negation | 520 |
| Change location | 516 |
| Change severity | 445 |
| Add repetition | 260 |
| Change name of device | 202 |
| Change position of device | 201 |
| Change to homophone | 72 |
| Change measurement | 55 |

### test

| Label | Count |
| --- | --- |
| Unchanged | 10,790 |
| Erroneous | 8,723 |
| Neutral | 346 |

| Mechanism | Count |
| --- | --- |
| Omitted | 476 |
| Added | 2,523 |
| Identical text | 10,371 |
| Rewritten | 6,489 |

Erroneous sentences that still have text:

| Error type | Count |
| --- | --- |
| False prediction | 2,059 |
| Add typo | 1,131 |
| Change location | 950 |
| False negation | 922 |
| Add medical device | 910 |
| Change severity | 849 |
| Change position of device | 438 |
| Change name of device | 414 |
| Add repetition | 380 |
| Change to homophone | 127 |
| Change measurement | 67 |

## 4. Label inconsistencies

- `type_on_unchanged_or_neutral`: Label is unchanged or neutral, and error_type names a specific error.
- `error_without_type`: Label is erroneous, and error_type is blank or Not applicable.
- `unknown_error_type`: Label is erroneous, and error_type is outside the configured list.
- `unchanged_but_rewritten`: Label is unchanged, both sentences have text, and the texts differ.
- `erroneous_but_identical`: Label is erroneous, both sentences have text, and the texts are equal.
- `neutral_but_identical`: Label is neutral, both sentences have text, and the texts are equal.
- `blank_error_other_label`: The error sentence is blank and the label is not the omission label.

| Split | type_on_unchanged_or_neutral | error_without_type | unknown_error_type | unchanged_but_rewritten | erroneous_but_identical | neutral_but_identical | blank_error_other_label |
| --- | --- | --- | --- | --- | --- | --- | --- |
| train | 2,904 | 0 | 0 | 26,137 | 17 | 9 | 4 |
| validation | 25 | 0 | 0 | 213 | 0 | 0 | 0 |
| test | 67 | 0 | 0 | 419 | 0 | 0 | 0 |

## 5. Duplicates

| Split | Extra exact copies | Repeated error sentence in a study |
| --- | --- | --- |
| train | 1,560 | 33,205 |
| validation | 8 | 269 |
| test | 12 | 419 |

An exact copy repeats subject, study, both sentences, the label, and the error type. A repeated error sentence is the same study and the same non-blank error text.

## 6. Splice alignment

For each study, non-empty sentences are joined in file order and compared with the report after whitespace collapse. `match` reconstructs the report. `out_of_order` means a sentence occurs in the report at an earlier position. `sentence_absent` means the sentence text is missing from the report. `report_text_uncovered` means the report still has text after every sentence was placed. `boundary_gap` means the sentences were found in order and the join still differed.

### Original report

| Split | Studies | Match | Out of order | Sentence absent | Report text left | Boundary gap | Report missing |
| --- | --- | --- | --- | --- | --- | --- | --- |
| train | 201,378 | 192,099 | 6,115 | 0 | 1,484 | 1,680 | 0 |
| validation | 1,635 | 1,565 | 49 | 0 | 9 | 12 | 0 |
| test | 2,708 | 2,593 | 84 | 0 | 13 | 18 | 0 |

### Error report

| Split | Studies | Match | Out of order | Sentence absent | Report text left | Boundary gap | Report missing |
| --- | --- | --- | --- | --- | --- | --- | --- |
| train | 201,378 | 197,425 | 100 | 3 | 1,697 | 2,153 | 0 |
| validation | 1,635 | 1,604 | 2 | 0 | 14 | 15 | 0 |
| test | 2,708 | 2,671 | 0 | 0 | 18 | 19 | 0 |

## 7. Cross-split overlap

| Pair | Patients | Studies | Shared modeling sentences |
| --- | --- | --- | --- |
| train_validation | 0 | 0 | 2,985 |
| train_test | 0 | 0 | 4,326 |
| validation_test | 0 | 0 | 932 |

Patient overlap is the leakage check. Shared modeling sentences are template wording that appears in both splits, counted on non-blank error text.

## 8. Omissions

An omission is a blank error sentence whose label is erroneous. These rows define a deletion and are excluded from the detection task in every split.

### train: 35,417 omissions

| Error type | Count |
| --- | --- |
| False negation | 35,408 |
| Change name of device | 3 |
| Add medical device | 2 |
| Add typo | 2 |
| Change severity | 1 |
| False prediction | 1 |

### validation: 259 omissions

| Error type | Count |
| --- | --- |
| False negation | 259 |

### test: 476 omissions

| Error type | Count |
| --- | --- |
| False negation | 476 |

## 9. Text-only ceiling

On the modeling rows of one split, every copy of a sentence receives that sentence's majority label. The ceiling is scored on the same rows, so it is an upper bound.

| Split | Rows | Unique sentences | Ambiguous sentences | Single-label row share | Majority macro-F1 | Ceiling accuracy | Ceiling macro-F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| train | 1,376,739 | 715,625 | 24,171 | 0.6317 | 0.2386 | 0.9520 | 0.9546 |
| validation | 11,091 | 8,360 | 276 | 0.8450 | 0.2381 | 0.9666 | 0.9716 |
| test | 19,383 | 15,453 | 458 | 0.8740 | 0.2384 | 0.9691 | 0.9734 |

## 10. Clinician review

| Acceptable | Count |
| --- | --- |
| Yes | 83 |
| No | 17 |

Reviews: 100. Reviews with a comment: 15.

| Acceptable | Comment |
| --- | --- |
| No | Large right subpulmonic pleural effusion may still be present. |
| No | The lung volumes are elevated which causes crowding of bronchovascular structures. |
| No | Findings: Lungs are mild pulmonary edema. Cardiac silhouette is severe enlargement. |
| No | Nevertheless, there is minimal engorgement of pulmonary vessels more prominent on the left, consistent with some persistent reduced pulmonary venous pressure. |
| No | Impression: Significant cardiopulmonary abnormality noted. |
| No | Patient is following a total knee arthroplasty. |
| No | borderline |
| No | Rigth PIC line ends in the left axilla. |
| No | Impression: As compared to ___, the patient has received a new endotracheal tube. The tube is located in the lower parts of the stomach. |
| No | In the appropriate clinical setting, there is no superimposed pneumonia, especially in the absence of a lateral view. |
| No | Mild acute intrathoracic process. |
| No | There is a small amount of focal consolidation, effusion, or pneumothorax. |
| No | 2. Bilateral linear apical opacities not observed, withdrawals radiation treatment. |
| Yes | conflicting findings and impression in error report |
| No | The left lung apex now appears clear but a pleural line indicative for pneumothorax is no longer visualized. |

Cleaning, which comes next, changes the training split only. Validation and test stay as they are here, with omission rows excluded from detection and duplicate test rows flagged rather than deleted.
