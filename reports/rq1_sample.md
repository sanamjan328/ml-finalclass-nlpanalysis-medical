# RQ1 sample: character, BPE, and concatenated views

Patients 200. Sentences 4,615.
Seed 6601. 5 grouped folds. 200 patient-bootstrap resamples. The interval is the percentile interval at confidence 0.95.

Hyperparameters are fixed at C = 1 and ComplementNB alpha = 1. LightGBM is omitted here because it is fit only on chi-squared-filtered features. H1a requires a gain of 1 percentage point or more, and a percentile interval whose lower end is above zero.

## Macro-F1

| Classifier | A | B | C | Erroneous recall A | Erroneous recall B | Erroneous recall C |
| --- | --- | --- | --- | --- | --- | --- |
| linear_svc | 0.5034 | 0.5103 | 0.4951 | 0.6339 | 0.6853 | 0.6853 |
| logistic_l2 | 0.4250 | 0.4017 | 0.4567 | 0.6853 | 0.3621 | 0.6449 |
| complement_nb | 0.4538 | 0.4866 | 0.4780 | 0.6045 | 0.6509 | 0.6369 |

## H1a: concatenated view minus the better single view

| Classifier | Best single | Gain | 95% CI low | 95% CI high | Supported |
| --- | --- | --- | --- | --- | --- |
| linear_svc | B | -0.0152 | -0.0328 | 0.0009 | False |
| logistic_l2 | A | 0.0317 | 0.0068 | 0.0632 | True |
| complement_nb | B | -0.0087 | -0.0259 | 0.0022 | False |

## H1b: character recall minus BPE recall on typo and homophone sentences

| Classifier | Slice | Rows | Recall difference | 95% CI low | 95% CI high | Supported |
| --- | --- | --- | --- | --- | --- | --- |
| linear_svc | pooled | 342 | -0.1228 | -0.1769 | -0.0659 | False |
| linear_svc | Add typo | 316 | -0.1456 | -0.2000 | -0.0869 | False |
| linear_svc | Change to homophone | 26 | 0.1538 | -0.0455 | 0.3572 | False |
| logistic_l2 | pooled | 342 | 0.2164 | 0.1306 | 0.3242 | True |
| logistic_l2 | Add typo | 316 | 0.2120 | 0.1184 | 0.3207 | True |
| logistic_l2 | Change to homophone | 26 | 0.2692 | 0.0584 | 0.5005 | True |
| complement_nb | pooled | 342 | -0.0614 | -0.1003 | -0.0143 | False |
| complement_nb | Add typo | 316 | -0.0601 | -0.0971 | -0.0197 | False |
| complement_nb | Change to homophone | 26 | -0.0769 | -0.2500 | 0.0716 | False |

Label counts in the sample: 0 = 2,539, 1 = 2,005, 2 = 71.

H1b row counts: Add typo = 316, Change to homophone = 26.
