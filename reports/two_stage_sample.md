# Two-stage sample: detector, then error type

Patients 200. Sentences 4,615. View A, chi-squared k 2,000, seed 6601.
Both stages are linear SVMs. The detector is fit on every training row. The type classifier is fit only on training rows labeled erroneous.
Training error types: 11. Hold-out error rows whose type was absent from training: 0.

Detection macro-F1 0.5061. Erroneous recall 0.6309.
True errors 401. Flagged 383. Flagged true errors 253. False alarms 130. Missed errors 148.
Type macro-F1 on true errors 0.4276. Type macro-F1 on flagged true errors 0.4779.

## Type scores on true errors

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
