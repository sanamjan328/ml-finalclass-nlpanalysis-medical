# RQ3 sample: classifier time and the Pareto front

Patients 200. Sentences 4,615. View A character n-grams, chi-squared k 2,000, seed 6601.
Character view fit 0.247s. Chi-squared fit 0.014s. Those two times are separate from the classifier times below.
Inference time is the median of 5 predict calls on the held-out rows, in milliseconds per 1,000 rows. The front maximizes macro-F1 and minimizes that time.

| Classifier | Macro-F1 | Train s | Inference ms/1000 | Size MB | Converged | On front |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| linear_svc | 0.5061 | 0.092 | 0.513 | 0.047 | True | True |
| logistic_l1 | 0.3088 | 234.149 | 0.520 | 0.047 | False | False |
| logistic_l2 | 0.4616 | 23.471 | 0.503 | 0.047 | False | False |
| complement_nb | 0.4624 | 0.002 | 0.330 | 0.108 | True | True |
| lgbm | 0.4673 | 2.613 | 23.085 | 1.071 | True | False |

Front, fastest first: complement_nb, linear_svc.
