# ReXErr Classical Error Detection

**Radiology report error detection on ReXErr-v1 with character and subword TF-IDF, BPSO/GWO feature selection, and classical classifiers. CPU only.**

Course project, DSCI 6601 Practical Machine Learning (Fall 2026)
Author: Kuerban Sainaimujiang (202584862)

---

## 1. What this project does

This project builds a fully classical, CPU-only pipeline for detecting sentence-level errors in chest X-ray reports from ReXErr-v1. It asks three questions:

| RQ | Question | Decision rule |
|----|----------|---------------|
| **RQ1: Representation** | Which view gives the best macro-F1: character n-grams (A), BPE subword n-grams (B), or both concatenated (C)? | **H1a:** C ≥ max(A, B) + 1 pp, and the lower bound of the 95% paired-bootstrap CI is > 0. **H1b:** A has higher recall than B on Add Typo / Change to Homophone sentences, and the CI lower bound is > 0. |
| **RQ2: Feature selection** | Can BPSO and binary GWO keep ≤ 10% of the k χ²-filtered features with macro-F1 within 1 pp of the all-k baseline? Does either optimizer beat the other under an equal budget of 600 evaluations? | **H2a:** the ≤ 10% limit is a design constraint; a run that exceeds it counts as a search failure. **H2b:** median macro-F1 over 20 runs is within 1 pp of the all-k baseline. **H2c:** Wilcoxon signed-rank test over 20 paired seeds, α = 0.05. |
| **RQ3: Classifier cost** | Which classifier gives the best macro-F1 for its CPU cost, on both the 3-class and 12-class tasks? | The least costly configuration within 1 pp of the best macro-F1 that is Pareto-optimal on both tasks. If none is optimal on both, report a recommendation per task. |

**Tasks**
- **Detection (3-class):** `error_present` ∈ {0 = unchanged, 1 = erroneous, 2 = neutral}
- **Error-type classification (12-class):** `error_type` for sentences where `error_present == 1`

**Out of scope:** deep learning and transformers.

---

## Quick start: the notebook

The whole pipeline (audit → EDA → RQ1 → RQ2 → RQ3 → two-stage → shortcut probes → interpretability) is in
**`ReXErr_Pipeline.ipynb`**. It saves figures to `outputs/figures/` and tables to `outputs/`.

```bash
pip install numpy pandas scipy scikit-learn lightgbm tokenizers rapidfuzz statsmodels matplotlib joblib psutil jupyter
jupyter lab ReXErr_Pipeline.ipynb
```

1. The notebook starts in `DEMO_MODE = True` and uses synthetic data, so you can check that every cell runs (about 15 min on a laptop CPU with `FAST = True`).
2. To use ReXErr-v1, set `DEMO_MODE = False` and fill in `DATA_FILES` and the `COL` column mapping in §0.
3. For the final paper runs, set `FAST = False` (20 seeds, both k values, 2,000 bootstrap resamples).

The module layout below is the target structure if you later move code out of the notebook into a package.

---

## 2. Repository layout

```
rexerr-classical/
├── README.md
├── requirements.txt
├── pyproject.toml
├── configs/
│   ├── base.yaml             # paths, column names, seeds, n_jobs
│   ├── rq1_views.yaml        # n-gram ranges, min_df, BPE merges
│   ├── rq2_selection.yaml    # k values, BPSO/GWO/random-search params
│   └── rq3_classifiers.yaml  # Optuna search spaces
├── data/                     # NOT committed (PhysioNet licence)
│   ├── raw/rexerr-v1/
│   ├── interim/              # audited/cleaned parquet
│   └── processed/            # cached feature matrices
├── src/rexerr/
│   ├── data/
│   │   ├── load.py           # read raw files, normalise column names
│   │   ├── audit.py          # programmatic audit (Section 3.2)
│   │   ├── clean.py          # cleaning rules (train split only)
│   │   └── splits.py         # StratifiedGroupKFold by subject_id
│   ├── features/
│   │   ├── text.py           # lowercase + NFKC; no stop-word removal, no stemming
│   │   ├── char_view.py      # View A: char_wb 2–5
│   │   ├── bpe_view.py       # View B: BPE (~8k merges) n-grams 1–3
│   │   └── views.py          # View C = hstack(A, B); sklearn-compatible
│   ├── selection/
│   │   ├── chi2_filter.py    # top-k χ² (k ∈ {2000, 5000})
│   │   ├── fitness.py        # 0.99·(1 − macroF1) + 0.01·|m|/k, infeasible → 2
│   │   ├── bpso.py           # binary PSO, sigmoid transfer
│   │   ├── gwo.py            # binary GWO, sigmoid transfer
│   │   ├── random_search.py  # equal-budget control
│   │   └── baselines.py      # χ², mutual information, L1-LR at equal count
│   ├── models/
│   │   ├── classifiers.py    # LightGBM, LinearSVC(+Platt), LR L1/L2, CNB
│   │   ├── reference.py      # majority class, rule-based surface-cue model
│   │   ├── tuning.py         # Optuna, 40 trials, inner grouped hold-out
│   │   └── two_stage.py      # detector → 12-class type classifier
│   ├── eval/
│   │   ├── metrics.py        # macro-F1, per-class/per-type P/R/F1, confusion matrices
│   │   ├── bootstrap.py      # study-level bootstrap CIs (paired)
│   │   ├── stats_tests.py    # McNemar+Holm, Wilcoxon (r = Z/√n), Friedman/Nemenyi
│   │   ├── ceiling.py        # text-only ceiling (majority label per unique sentence)
│   │   ├── pareto.py         # Pareto fronts, macro-F1 vs inference time
│   │   ├── shortcuts.py      # cue-only models, cue masking
│   │   └── stability.py      # Nogueira stability index
│   ├── interpret/
│   │   ├── linear.py         # top coefficients → n-grams; coef × tf-idf contributions
│   │   └── tree_shap.py      # TreeSHAP for LightGBM
│   └── utils/
│       ├── seeds.py
│       ├── timing.py         # wall-clock, peak memory (tracemalloc/psutil)
│       └── io.py
├── scripts/                  # numbered entry points (see Section 5)
├── notebooks/
│   └── 01_eda.ipynb
├── results/                  # json/csv per run (gitignored except summaries)
├── reports/                  # figures and tables for the paper
└── tests/
```

---

## 3. Setup

```bash
git clone <repo-url> rexerr-classical && cd rexerr-classical
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

**requirements.txt**
```
numpy
pandas
pyarrow
scipy
scikit-learn
lightgbm
optuna
tokenizers          # BPE training (View B)
statsmodels         # McNemar
scikit-posthocs     # Nemenyi
shap                # TreeSHAP
rapidfuzz           # Levenshtein distances for EDA
psutil
joblib
pyyaml
matplotlib
pytest
```

### Data access

ReXErr-v1 is a credentialed PhysioNet dataset: <https://physionet.org/content/rexerr-v1/1.0.0/>.
You need a PhysioNet account, CITI training, and a signed data use agreement. Download the files into `data/raw/rexerr-v1/` and set the file names and column mapping in `configs/base.yaml`.

**Never commit or redistribute the data.** `data/` is in `.gitignore`.

---

## 4. Rules that must never be broken (leakage safety)

1. **Fit everything inside the training fold.** TF-IDF vocabulary, IDF weights, BPE merges, the χ² filter, scalers and calibration are all fit on training data only. Wrap each view in an sklearn `Pipeline`.
2. **Group by patient.** All folds use `StratifiedGroupKFold(n_splits=5)` grouped by `subject_id`, and inner hold-outs are grouped the same way.
3. **One exception: the BPSO/GWO search.** For cost reasons it runs once per seed on the full training split, using a grouped inner hold-out for fitness. It never sees the validation or test splits.
4. **Clean the training split only.** Validation and test stay untouched. Affected test rows are *flagged*, and results are reported on both the full test split and the deduplicated test subset.
5. **Omission rows are excluded from detection in every split.** Rows with a blank error sentence and label 1 define the task rather than being cleaned. Report their counts per error type.
6. **Test scores are for reporting only.** The test split is evaluated once for the final configuration. The 20 seeded RQ2 masks are each scored on test for reporting, never to choose anything.
7. **Fix seeds and threads.** Every script reads `seed` and `n_jobs` from config and logs them.

---

## 5. Pipeline: run order

| Step | Script | Output |
|------|--------|--------|
| 0 | `scripts/00_pilot_timing.py` | Per-fit time for 100 fitness evaluations, which sets the final design (Section 7) |
| 1 | `scripts/01_audit.py` | `reports/audit.md`: missing values, label inconsistencies, duplicates, splice errors, cross-split overlap, blank sentences, text-only ceiling, clinician-review summary |
| 2 | `scripts/02_clean.py` | `data/interim/*.parquet` and test flags |
| 3 | `notebooks/01_eda.ipynb` | Label, type and length distributions, Levenshtein per type, OOV rates, top χ² n-grams. Fixes n-gram ranges, `min_df`, class weights and k |
| 4 | `scripts/03_rq1_views.py` | Views A/B/C × classifiers, 5-fold CV and paired bootstrap |
| 5 | `scripts/04_rq2_search.py --view best --k 2000` | BPSO / GWO / random masks, 20 seeds each |
| 6 | `scripts/05_rq2_baselines.py` | All-k, χ², MI and L1-LR baselines at equal feature count; per-classifier change in macro-F1 (to check SVM bias) |
| 7 | `scripts/06_rq3_classifiers.py` | Timing, memory, model size and Pareto fronts for both tasks |
| 8 | `scripts/07_two_stage.py` | 12-class type classifier on (a) ground-truth erroneous sentences and (b) detector-flagged sentences |
| 9 | `scripts/08_shortcuts.py` | Cue-only models, cue-family masking, top-n-gram inspection |
| 10 | `scripts/09_stats_and_figures.py` | All tests, CIs, tables and figures in `reports/` |

Each script writes a JSON record to `results/<step>/<run_id>.json` that contains the config hash, seed, git commit, metrics and timings.

---

## 6. Component specifications

### 6.1 Text representation
- Preprocess with lowercase and Unicode NFKC. **Do not** remove stop words or stem. Keep negations, laterality terms, digits and units.

| View | Unit | n-gram | Implementation |
|------|------|--------|----------------|
| A | characters within word boundaries | 2–5 | `TfidfVectorizer(analyzer="char_wb", ngram_range=(2,5), sublinear_tf=True)` |
| B | BPE subwords (~8,000 merges) | 1–3 | `tokenizers` BPE trained on the training fold → `TfidfVectorizer(tokenizer=bpe, ngram_range=(1,3), sublinear_tf=True)` |
| C | A ⊕ B | – | `FeatureUnion([A, B])` |

### 6.2 Feature selection (RQ2)
- **χ² filter:** top-k with k ∈ {2000, 5000}, fit on training data only.
- **Fitness:**
  `fitness(m) = 0.99 · (1 − macroF1(m)) + 0.01 · |m| / k`
  Macro-F1 comes from a linear SVM on the grouped inner hold-out.
  **Infeasible:** if |m| > 0.10·k, fitness = 2.
- **Initialization:** each bit is active with p = 0.05.
- **Transfer function:** the same S-shaped sigmoid for both BPSO and GWO, shifted so that a velocity or step of 0 maps to the 5% prior: `T(v) = σ(v + logit(0.05))`. With a plain sigmoid, 0 maps to 50%, so every mask becomes infeasible after the first update and the search stalls. This was found in the pilot; report it in the paper.
- **Budget:** 20 agents × 30 iterations = **600 evaluations** per run (the initial population counts as iteration 1).
- **Runs:** 20 seeds. Seed *s* fixes the inner hold-out **and** the initial population for BPSO, GWO and random search, which makes the runs paired.
- **Random-search control:** 600 masks with p = 0.05; keep the one with the best fitness.
- **Log per run:** best fitness curve, retained count and %, number of evaluations, CPU time, final mask (for the Nogueira index).
- Cache the inner-hold-out SVM fits by mask hash, because repeated masks are common.

### 6.3 Classifiers
All four classifiers are tuned with Optuna, 40 trials per classifier × view, nested inside each outer fold on the grouped inner hold-out.

| Model | Notes |
|-------|-------|
| `LinearSVC` | `class_weight="balanced"`; also the fitness model. Use `CalibratedClassifierCV(method="sigmoid")` when scores are needed, and time it with and without calibration. |
| `LogisticRegression` | L1 and L2 penalties as **two separate models**, `solver="saga"`, `class_weight="balanced"` |
| `ComplementNB` | Tune `alpha`. Has no class weights. |
| `LGBMClassifier` | **Run on the χ²-filtered k features and masked subsets only, never the full vocabulary.** Small trees (`num_leaves` 15–63), high `min_child_samples`, `colsample_bytree` < 1, `class_weight="balanced"`. Use early stopping on a **separate** slice of the inner hold-out, not the one Optuna scores on. Its role is to test whether non-linear interactions (negation × finding, number × unit) add value over linear models. |

**Reference baselines:** a majority-class predictor and a rule-based surface-cue model (negation, laterality, digit and unit flags).

---

## 7. Compute budget

For one view and one k on the 3-class task: 600 × 20 runs × 3 methods = **36,000 SVM fits**

| Scope | Fits |
|-------|------|
| Best view, one k | 36,000 |
| Best view, both k | 72,000 |
| All three views, both k | 216,000 |
| All views × 5 outer folds, one k | 540,000 |
| All views × 5 outer folds, both k | 1,080,000 |
| Hyperparameter tuning: 40 trials × 5 models × 3 views × 5 folds × 2 tasks | 6,000 |

**Run `00_pilot_timing.py` first.** Multiply the per-fit time by the fit counts above to choose the design. If compute is tight, drop LightGBM from the full-view comparisons first.

---

## 8. Evaluation

- **Primary metric:** macro-F1. Also report accuracy, weighted-F1, per-class and per-error-type P/R/F1, and confusion matrices, with emphasis on recall for the erroneous class.
- **CIs:** study-level bootstrap with ≥ 1,000 resamples (2,000 recommended). State the method (percentile or BCa).
- **Interpret every score against the text-only ceiling** from the audit.

| Comparison | Test | Pairing unit |
|------------|------|--------------|
| Two models on test | McNemar + Holm | Test sentences |
| BPSO vs GWO; each vs random | Wilcoxon signed-rank, effect size r = Z/√n | 20 paired seeds |
| Classifiers across views/tasks | Friedman + Nemenyi (descriptive only) | Fold × view × task |
| Mask vs all-k (RQ2) | Bootstrap CI of the macro-F1 difference | Study-level resamples |
| View C vs best single view (H1a) | Paired bootstrap CI of the gain | Study-level resamples |
| View A vs B recall on typo/homophone (H1b) | Paired bootstrap CI of the recall difference | Study-level resamples |

α = 0.05, with Holm correction within each family of comparisons.

**Cost measures** (log for every model):
- training time (s per fold)
- inference time (median of 5 runs, ms per 1,000 sentences)
- peak memory (MB)
- model size (joblib, MB)
- retained features
- search CPU-hours
- tuning CPU-hours

Report TF-IDF extraction time separately from classifier time.

**Interpretability:**
- top coefficients of the linear models, mapped back to n-grams
- coef × tf-idf contributions for individual sentences
- LightGBM gain importance and TreeSHAP
- Nogueira stability across the 20 seeds
- qualitative review of errors

---

## 9. Build checklist

- [ ] Repo skeleton, `requirements.txt`, configs, `.gitignore` (data/, results/raw)
- [ ] `load.py` + column mapping; unit test on a 100-row sample
- [ ] `splits.py`: assert no `subject_id` overlap between folds
- [ ] `audit.py` → `reports/audit.md`, including the text-only ceiling
- [ ] `clean.py` (train only) + test flags + omission-row exclusion
- [ ] EDA notebook → freeze n-gram ranges, `min_df`, k
- [ ] Views A/B/C as sklearn transformers; test that no vocabulary is fit on held-out data
- [ ] Reference baselines (majority, rule-based)
- [ ] Classifiers + Optuna tuning
- [ ] **RQ1** experiments + paired bootstrap
- [ ] `fitness.py` + pilot timing → final compute design
- [ ] `bpso.py`, `gwo.py`, `random_search.py`: unit-test the evaluation count (= 600) and the feasibility handling
- [ ] **RQ2** 20-seed runs + baselines + Wilcoxon + Nogueira index
- [ ] **RQ3** timing harness + Pareto fronts (both tasks)
- [ ] Two-stage 12-class pipeline
- [ ] Shortcut-learning probes
- [ ] Final test-set evaluation (once) + all statistics and figures

---

## 10. Key references

- Rao, V. M., et al. (2025a). ReXErr: Synthesizing clinically meaningful errors in diagnostic radiology reports. *PSB 2025*, 70–81.
- Rao, V. M., et al. (2025b). ReXErr-v1 (v1.0.0). *PhysioNet*. https://doi.org/10.13026/9dns-vd94
- Johnson, A. E. W., et al. (2019). MIMIC-CXR. *Scientific Data*, 6, 317.
- Kennedy & Eberhart (1997), BPSO; Mirjalili et al. (2014) and Emary et al. (2016), GWO / binary GWO.
- Rennie et al. (2003), CNB; Ke et al. (2017), LightGBM; Akiba et al. (2019), Optuna.
- Nogueira et al. (2018), stability index; Lundberg et al. (2020), TreeSHAP.

The full reference list is in `docs/Research_Proposal_v7.docx`.
