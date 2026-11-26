# Classical detection of sentence-level errors in chest X-ray reports

DSCI 6601 Practical Machine Learning, Fall 2026.  
Kuerban Sainaimujiang (202584862).

This report was written by `notebooks/ReXErr_Pipeline.ipynb` from the raw ReXErr-v1 sentence CSVs.

## 1. Data

Raw files: `ReXErr-sentence-level_train.csv`, `ReXErr-sentence-level_val.csv`, `ReXErr-sentence-level_test.csv` (1,443,369 rows before cleaning).
Blank sentences were dropped from every split. Exact duplicate rows were removed from training and flagged, not removed, on validation and test.

Cleaned training split: 1,375,239 rows, 62,139 patients.  
Training sample used for the models: 30,000 rows, 18,260 patients, seed 6601.  
Label counts in the sample: Unchanged 16,717, Erroneous 12,861, Neutral 422.

Official validation: 11,091 rows, 482 patients.  
Official test: 19,383 rows, 289 patients. Test scores are reported and were not used to choose a model.

A text-only ceiling that memorizes the majority label of each exact sentence reaches macro-F1 0.9715 on validation and 0.9733 on test. The models below have to generalize past exact strings.

## 2. Method

The task is 3-class detection: unchanged, erroneous, or neutral. Groups are patient ids, so sentences from one person do not sit in both sides of a fold.

Three representations are compared with a linear SVM and `class_weight="balanced"`: view A is character n-grams, view B is BPE subword n-grams, and view C is their concatenation. The best cross-validated view is **B**. A chi-squared filter then keeps 2,000 columns. Class imbalance is handled by those class weights. SMOTE is not used, because it would densify the TF-IDF matrix.

Feature search (BPSO, binary GWO, and random search) uses 5 agents and 15 iterations, 5 seeds, and the same linear SVM as the fitness model. A mask wider than 10% of the filtered columns is infeasible.

## 3. Representation

Five grouped folds on the training sample:

| View | CV Macro-F1 | Std | Features | Time(s) |
| --- | --- | --- | --- | --- |
| A | 0.5370 | 0.0130 | 15,461 | 48.7 |
| B | 0.5618 | 0.0128 | 16,334 | 16.5 |
| C | 0.5560 | 0.0088 | 31,795 | 58.3 |

## 4. Detection results

Best validation row: LinearSVC on view B, All-k (chi2 k=2000), macro-F1 0.5673.
Best test row: LightGBM on view B, chi2 k=2000, macro-F1 0.5542.
Majority-class test macro-F1 is 0.2384. The best test score is 0.3158 above that baseline and 0.4191 below the text-only ceiling.

Validation, highest macro-F1 first:

| Classifier | View | Feature sel. | Features | Frac% | Macro-F1 | Accuracy | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LinearSVC | B | All-k (chi2 k=2000) | 2,000 | 100.0000 | 0.5673 | 0.7484 | baseline, no search |
| TwoStage(SVC->SVC) | B | chi2 k=2000 | 2,000 | 100.0000 | 0.5673 | — | type-GT=0.5973  type-flag=0.6105 |
| LinearSVC | B | chi2 k=2000 | 2,000 | 100.0000 | 0.5673 | 0.7484 | all chi2 feats |
| LightGBM | B | chi2 k=2000 | 2,000 | 100.0000 | 0.5650 | 0.7446 | all chi2 feats |
| LogisticL2 | B | chi2 k=2000 | 2,000 | 100.0000 | 0.5477 | 0.7057 | all chi2 feats |
| ComplementNB | B | chi2 k=2000 | 2,000 | 100.0000 | 0.5088 | 0.6798 | all chi2 feats |
| LinearSVC | B | GWO | 93 | 4.6000 | 0.4711 | 0.6194 | 5 seeds, best val mask |
| LinearSVC | B | BPSO | 130 | 6.5000 | 0.4670 | 0.6301 | 5 seeds, best val mask |
| LinearSVC | B | Random | 102 | 5.1000 | 0.4608 | 0.6384 | 5 seeds, best val mask |
| Majority | - | - | 0 | 0.0000 | 0.2381 | 0.5555 | reference |

Test, highest macro-F1 first:

| Classifier | View | Feature sel. | Features | Frac% | Macro-F1 | Accuracy | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LightGBM | B | chi2 k=2000 | 2,000 | 100.0000 | 0.5542 | 0.7177 | all chi2 feats |
| LinearSVC | B | All-k (chi2 k=2000) | 2,000 | 100.0000 | 0.5451 | 0.7177 | baseline, no search |
| TwoStage(SVC->SVC) | B | chi2 k=2000 | 2,000 | 100.0000 | 0.5451 | — | type-GT=0.5817  type-flag=0.5969 |
| LinearSVC | B | chi2 k=2000 | 2,000 | 100.0000 | 0.5451 | 0.7177 | all chi2 feats |
| LogisticL2 | B | chi2 k=2000 | 2,000 | 100.0000 | 0.5264 | 0.6676 | all chi2 feats |
| ComplementNB | B | chi2 k=2000 | 2,000 | 100.0000 | 0.4939 | 0.6432 | all chi2 feats |
| LinearSVC | B | BPSO | 130 | 6.5000 | 0.4664 | 0.6076 | 5 seeds, best val mask |
| LinearSVC | B | Random | 102 | 5.1000 | 0.4589 | 0.6217 | 5 seeds, best val mask |
| LinearSVC | B | GWO | 93 | 4.6000 | 0.4468 | 0.5847 | 5 seeds, best val mask |
| Majority | - | - | 0 | 0.0000 | 0.2384 | 0.5567 | reference |

## 5. Reading

The chosen representation on this run is view B. The strongest test configuration is LightGBM with chi2 k=2000. Neutral is the rare class, so macro-F1 stays well below the string-memorization ceiling even when the two large classes separate. The official test split is reported here and was not used to pick the view, the feature mask, or the classifier.
