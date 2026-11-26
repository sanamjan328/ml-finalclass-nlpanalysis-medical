# Results

Kuerban Sainaimujiang, DSCI 6601 Practical Machine Learning. This section reports the 200-patient sample. The test split remains reserved for the final configuration, and the signed-rank comparison of the feature search remains reserved for the 20-seed budget. The figures below are the charts saved with that sample.

## Sample

The sample contains 200 patients and 4,615 sentences drawn from the training modeling rows with seed 6601. The label counts are 2,539 unchanged, 2,005 erroneous, and 71 neutral. On the full training modeling rows, a text-only ceiling that assigns each exact sentence its majority label reaches macro-F1 0.9546. The sample macro-F1 values reported below are near 0.50.

## Representation

View A is character n-grams, view B is BPE n-grams, and view C is the concatenation. Scores use five grouped folds and 200 patient-level bootstrap resamples, with percentile intervals at 95% confidence. The linear SVM and logistic regression use C = 1. Complement naive Bayes uses alpha = 1. LightGBM is reserved for chi-squared-filtered features.

| Classifier | A | B | C | Erroneous recall A | B | C |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear SVM | 0.5034 | 0.5103 | 0.4951 | 0.6339 | 0.6853 | 0.6853 |
| Logistic L2 | 0.4250 | 0.4017 | 0.4567 | 0.6853 | 0.3621 | 0.6449 |
| Complement NB | 0.4538 | 0.4866 | 0.4780 | 0.6045 | 0.6509 | 0.6369 |

![RQ1 macro-F1 by view](figures/rq1_macro_f1.png)

Hypothesis H1a requires the concatenated view to exceed the stronger single view by at least 1 percentage point, and requires the lower end of the interval to lie above zero.

| Classifier | Best single view | Gain | 95% CI | Supported in the table |
| --- | --- | ---: | --- | --- |
| Linear SVM | B | −0.0152 | [−0.0328, 0.0009] | No |
| Logistic L2 | A | +0.0317 | [0.0068, 0.0632] | Yes |
| Complement NB | B | −0.0087 | [−0.0259, 0.0022] | No |

For the designated linear SVM, view C falls short of view B by 0.0152, and the interval remains at or below zero. H1a is therefore unsupported for that model on this sample.

Hypothesis H1b requires character n-grams to recall Add typo and Change to homophone sentences at a higher rate than BPE. The sample contains 316 typo sentences and 26 homophone sentences, 342 in the pooled slice.

| Classifier | Slice | Recall difference (A − B) | 95% CI | Supported in the table |
| --- | --- | ---: | --- | --- |
| Linear SVM | Pooled | −0.1228 | [−0.1769, −0.0659] | No |
| Linear SVM | Add typo | −0.1456 | [−0.2000, −0.0869] | No |
| Linear SVM | Change to homophone | +0.1538 | [−0.0455, 0.3572] | No |
| Complement NB | Pooled | −0.0614 | [−0.1003, −0.0143] | No |

The linear SVM interval on the pooled slice lies entirely below zero, so BPE has the higher recall on that slice. The homophone interval is wide, as expected from 26 sentences. The saved RQ1 table marks logistic L2 as supported for both hypotheses. Subsequent logistic fits on the chi-squared matrix of this sample all stopped at 8,000 saga iterations, so those logistic coefficients remain unfinished.

## Feature selection

The search uses view A, character n-grams of order 2–5, min_df 5, and a chi-squared filter of 2,000 columns. Each seed fits the view and the filter on its own inner training patients. Fitness is the linear SVM macro-F1 on the held-out patients. The budget is 20 agents, 30 iterations, and 600 evaluations. All six runs were feasible. The selected masks retain about 5–6% of the filtered columns.

| Seed | Method | Macro-F1 | All-k | Gap | Columns |
| --- | --- | ---: | ---: | ---: | ---: |
| 6601 | BPSO | 0.5226 | 0.5061 | +0.0165 | 128 |
| 6601 | GWO | 0.5047 | 0.5061 | −0.0014 | 122 |
| 6601 | Random search | 0.5185 | 0.5061 | +0.0124 | 106 |
| 6602 | BPSO | 0.5084 | 0.4942 | +0.0142 | 93 |
| 6602 | GWO | 0.5051 | 0.4942 | +0.0109 | 105 |
| 6602 | Random search | 0.4949 | 0.4942 | +0.0007 | 97 |

![Linear SVM gap versus all 2,000 columns](figures/rq2_search_gaps.png)

The median gaps versus the full filtered matrix are +0.0153 for BPSO, +0.0048 for binary GWO, and +0.0066 for random search. GWO and random search fall inside the ±1 percentage point band. BPSO’s median gain lies above that band. Each 600-evaluation search finished in about 5 seconds on this sample.

At a matched column count, chi-squared, mutual information, and L1 logistic all score below the search mask for the linear SVM. The highest search score is BPSO at seed 6601, macro-F1 0.5226, compared with 0.4711, 0.4848, and 0.4526 for those three rankings. Both L1 rankings stopped at 8,000 iterations.

![Equal-count baselines beside each search mask](figures/rq2_equal_count.png)

Nogueira stability across the two seeds is −0.0202 for BPSO, −0.0415 for GWO, and −0.0431 for random search. The seeds share 4, 2, and 1 columns respectively. With two seeds, the masks have not settled on a common set of columns. The signed-rank test is reserved for 20 seeds.

The same masks were scored with Complement naive Bayes and LightGBM. The table gives each model’s macro-F1 gap versus all 2,000 columns.

| Mask | Linear SVM | Complement NB | LightGBM |
| --- | ---: | ---: | ---: |
| BPSO, 6601 | +0.0165 | −0.0125 | +0.0272 |
| BPSO, 6602 | +0.0142 | +0.0117 | −0.0275 |
| GWO, 6601 | −0.0014 | +0.0115 | +0.0339 |
| GWO, 6602 | +0.0109 | +0.0096 | +0.0333 |
| Random, 6601 | +0.0124 | +0.0217 | −0.0168 |
| Random, 6602 | +0.0007 | +0.0215 | −0.0057 |

BPSO improves the linear SVM on both seeds. LightGBM improves on both GWO masks and on the first BPSO mask. Complement naive Bayes improves on five of the six masks and declines on BPSO at seed 6601. Logistic L1 and L2 again stopped at 8,000 iterations, and their gaps are omitted.

## Cost

Timing uses one hold-out at seed 6601 and the same 2,000 chi-squared columns. Fitting the character view took 0.247 seconds, and fitting the filter took 0.014 seconds. Inference time is the median of five predict calls, in milliseconds per 1,000 hold-out sentences. The Pareto front maximizes macro-F1 and minimizes that time.

| Classifier | Macro-F1 | Train | Inference | Size | Converged | On the front |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Linear SVM | 0.5061 | 0.092 s | 0.513 ms | 0.047 MB | Yes | Yes |
| Logistic L1 | 0.3088 | 234 s | 0.520 ms | 0.047 MB | No | No |
| Logistic L2 | 0.4616 | 23.5 s | 0.503 ms | 0.047 MB | No | No |
| Complement NB | 0.4624 | 0.002 s | 0.330 ms | 0.108 MB | Yes | Yes |
| LightGBM | 0.4673 | 2.61 s | 23.1 ms | 1.071 MB | Yes | No |

![Macro-F1 against inference time](figures/rq3_pareto.png)

Ordered from fastest to slowest, the front contains Complement naive Bayes and the linear SVM. LightGBM records both a lower macro-F1 and a longer inference time than the linear SVM, so it falls outside the front.

## Error type after detection

Both stages are linear SVMs. The detector is trained on every training row, and the type classifier is trained only on rows labeled erroneous. Detection macro-F1 is 0.5061, matching the single linear SVM on this hold-out, and erroneous recall is 0.6309. Among 401 true errors, the detector flags 253, misses 148, and raises 130 false alarms. The training erroneous rows contain all 11 error types in this release.

Type macro-F1 is 0.4276 on all 401 true errors and 0.4779 on the 253 true errors that the detector flags. The following scores are computed on the true errors.

| Error type | Support | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Add medical device | 48 | 0.7368 | 0.8750 | 0.8000 |
| Add repetition | 12 | 0.0000 | 0.0000 | 0.0000 |
| Add typo | 67 | 0.5306 | 0.3881 | 0.4483 |
| Change location | 40 | 0.4000 | 0.6000 | 0.4800 |
| Change measurement | 1 | 0.0000 | 0.0000 | 0.0000 |
| Change name of device | 23 | 0.2593 | 0.3043 | 0.2800 |
| Change position of device | 27 | 0.5556 | 0.5556 | 0.5556 |
| Change severity | 29 | 0.5278 | 0.6552 | 0.5846 |
| Change to homophone | 5 | 0.5000 | 0.4000 | 0.4444 |
| False negation | 27 | 0.4474 | 0.6296 | 0.5231 |
| False prediction | 122 | 0.7917 | 0.4672 | 0.5876 |

![Type F1 on true errors](figures/two_stage_types.png)

Add medical device is the strongest type, with F1 0.800 on 48 sentences. Add repetition, with 12 sentences, and Change measurement, with 1 sentence, have F1 0.

## Surface cues

The linear SVM fitted above, with hold-out macro-F1 0.5061, is scored again after one cue family is removed from the hold-out text. The character view and the chi-squared filter remain those fit on the original training text. The drop is the original macro-F1 minus the masked macro-F1.

| Family | Hold-out sentences with the cue | Drop |
| --- | ---: | ---: |
| Negation | 238 | +0.0022 |
| Laterality | 329 | −0.0129 |
| Digit | 29 | 0.0000 |
| Unit | 5 | 0.0000 |

![Hold-out drop after blanking one cue family](figures/shortcut_drops.png)

Removing laterality raises the hold-out macro-F1 by 0.0129. Removing digits or units leaves the score unchanged. Removing negation lowers it by 0.0022.

## Summary

On this sample, the linear SVM reaches its highest full-view macro-F1 with BPE, and BPE also recalls the pooled typo and homophone slice more often than character n-grams. A search mask of roughly 100 columns improves on all 2,000 filtered columns for that SVM, and it improves on chi-squared, mutual information, and L1 rankings of the same width. The two seeds share only a handful of selected columns. Complement naive Bayes is the fast point on the cost front, and the linear SVM is the high macro-F1 point. After detection, type macro-F1 on the flagged errors is 0.4779. Blanking a surface-cue family moves the hold-out score by about one point or less.
