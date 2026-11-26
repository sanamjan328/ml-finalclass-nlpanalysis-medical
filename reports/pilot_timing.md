# Timing pilot: chi-squared filter and linear SVM fits

Patients 200. Sentences 4,615. Inner fit 3,693 sentences from 163 patients. Inner hold-out 922 sentences from 37 patients.
The sample was drawn from 1,375,239 training rows.
Seed 6601. View A character n-grams (2, 5), min_df 5. 10 linear SVM fits. Threads 4.

Requested k 2,000. The character view produced 8,052 columns, and the filter kept 2,000.
The chi-squared scores are fit on the inner training patients. The hold-out patients are transformed with that support.

## Feature build

| Step | Seconds |
| --- | --- |
| View A fit | 0.246 |
| View A transform, fit rows | 0.231 |
| View A transform, hold-out rows | 0.059 |
| Chi-squared fit | 0.013 |

## One model fit on the filtered columns

| Model | Seconds | Hold-out macro-F1 | Notes |
| --- | --- | --- | --- |
| linear_svc (median of 10) | 0.091 | 0.5061 | min 0.090, max 0.092, convergence warnings 0 |
| logistic_l2 | 21.36 | 0.4616 | iterations 8000 of 8000, converged False |
| lgbm | 1.731 | 0.4673 | fit on the chi-squared columns |

## Sample-scale search projection

Each projection is the median linear SVM fit time multiplied by the fit count in the compute budget. It describes this filtered sample matrix. A fit on the full training table will take longer.

| Scope | Fits | Sample-scale time |
| --- | --- | --- |
| best view, one k | 36,000 | 54.6 min |
| best view, both k | 72,000 | 1.82 h |
| all three views, both k | 216,000 | 5.46 h |
