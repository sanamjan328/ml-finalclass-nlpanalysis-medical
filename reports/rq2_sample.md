# RQ2 sample: BPSO, binary GWO, and random search

Patients 200. Sentences 4,615. View A character n-grams (2, 5), min_df 5, k 2,000.
Seeds 6601, 6602. 20 agents, 30 iterations, 600 evaluations per method. Bit probability 0.05.
Each seed fits the character view and the chi-squared filter on its own inner training patients. Macro-F1 is a linear SVM on the held-out patients. The 1 percentage point band around all-k is ±1 pp.

## Search

| Seed | Method | Macro-F1 | All-k | Gap | Kept | Fraction | Feasible | SVM fits | Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 6601 | bpso | 0.5226 | 0.5061 | 0.0165 | 128 | 0.064 | True | 600 | 5.2 |
| 6601 | gwo | 0.5047 | 0.5061 | -0.0014 | 122 | 0.061 | True | 580 | 5.0 |
| 6601 | random_search | 0.5185 | 0.5061 | 0.0124 | 106 | 0.053 | True | 579 | 4.9 |
| 6602 | bpso | 0.5084 | 0.4942 | 0.0142 | 93 | 0.046 | True | 600 | 5.1 |
| 6602 | gwo | 0.5051 | 0.4942 | 0.0109 | 105 | 0.052 | True | 580 | 5.1 |
| 6602 | random_search | 0.4949 | 0.4942 | 0.0007 | 97 | 0.049 | True | 579 | 5.0 |

## Equal-count baselines

Chi-squared, mutual information, and L1 logistic keep the same number of columns as that seed's search mask. The rankings are fit on the inner training patients.

| Seed | Method | Kept | Search | Chi-squared | Mutual information | L1 logistic |
| --- | --- | --- | --- | --- | --- | --- |
| 6601 | bpso | 128 | 0.5226 | 0.4711 | 0.4848 | 0.4526 |
| 6601 | gwo | 122 | 0.5047 | 0.4707 | 0.4807 | 0.4537 |
| 6601 | random_search | 106 | 0.5185 | 0.4689 | 0.4857 | 0.4544 |
| 6602 | bpso | 93 | 0.5084 | 0.4363 | 0.4661 | 0.4659 |
| 6602 | gwo | 105 | 0.5051 | 0.4518 | 0.4650 | 0.4631 |
| 6602 | random_search | 97 | 0.4949 | 0.4380 | 0.4694 | 0.4621 |

## Median gap against all-k

| Method | Median macro-F1 | Median gap | Within 1 pp | Search failures |
| --- | --- | --- | --- | --- |
| bpso | 0.5155 | 0.0153 | False | 0 |
| gwo | 0.5049 | 0.0048 | True | 0 |
| random_search | 0.5067 | 0.0066 | True | 0 |

## Nogueira stability

Each index compares that method's masks across seeds. It is 1 when the seeds select the same columns, 0 when the overlap matches chance at the observed feature count, and negative when the overlap is below chance.

| Method | Runs | Stability | In every seed | In some but not all | Mean kept |
| --- | --- | --- | --- | --- | --- |
| bpso | 2 | -0.0202 | 4 | 213 | 110.5 |
| gwo | 2 | -0.0415 | 2 | 223 | 113.5 |
| random_search | 2 | -0.0431 | 1 | 201 | 101.5 |

L1 logistic seed 6601: 8000 iterations, converged False; seed 6602: 8000 iterations, converged False.

This is the fast seed budget on the patient sample. The Wilcoxon comparison uses the 20-seed runs.
