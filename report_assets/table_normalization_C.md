Normalization C (needs an unlabeled calibration batch from the new server), LOSO, mean ± std over 5 folds. Reported separately from A; not comparable to single-sample deployment.

| Model | LOSO macro-F1, A (none) | LOSO macro-F1, C | LOSO bal. acc., A (none) | LOSO bal. acc., C |
|---|---|---|---|---|
| Majority class | 0.248 ± 0.021 | 0.248 ± 0.021 | 0.333 ± 0.000 | 0.333 ± 0.000 |
| Logistic regression | 0.452 ± 0.233 | 0.636 ± 0.092 | 0.493 ± 0.192 | 0.658 ± 0.074 |
| Decision tree | 0.543 ± 0.201 | 0.573 ± 0.186 | 0.577 ± 0.153 | 0.593 ± 0.156 |
| Random forest | 0.570 ± 0.197 | 0.612 ± 0.241 | 0.620 ± 0.146 | 0.670 ± 0.110 |
| MLP | 0.458 ± 0.188 | 0.667 ± 0.064 | 0.526 ± 0.122 | 0.706 ± 0.079 |
