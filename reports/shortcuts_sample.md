# Shortcut sample: cue families blanked at hold-out

Patients 200. Sentences 4,615. Hold-out sentences 922. View A, chi-squared k 2,000, seed 6601.
The linear SVM is fit on the original training text. Each probe blanks one cue family in the hold-out sentences and scores that same SVM. The character view and the chi-squared filter stay as they were fit.
The drop is the original hold-out macro-F1 minus the masked macro-F1.

| Family | Rows with cue | Rows cleared | Macro-F1 | Masked macro-F1 | Drop |
| --- | ---: | ---: | ---: | ---: | ---: |
| negation | 238 | 238 | 0.5061 | 0.5039 | 0.0022 |
| laterality | 329 | 329 | 0.5061 | 0.5190 | -0.0129 |
| digit | 29 | 29 | 0.5061 | 0.5061 | 0.0000 |
| unit | 5 | 5 | 0.5061 | 0.5061 | 0.0000 |
