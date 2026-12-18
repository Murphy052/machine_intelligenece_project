Main results, no normalization (A). Mean ± std over 5 folds. LOSO = leave-one-server-out; LCO = leave-config-out; random split = grouped-run split, optimistic upper bound, not a result.

| Model | LOSO macro-F1 | LOSO bal. acc. | LCO macro-F1 | LCO bal. acc. | Random split macro-F1 (upper bound, not a result) | Random split bal. acc. (upper bound, not a result) |
|---|---|---|---|---|---|---|
| Majority class | 0.248 ± 0.021 | 0.333 ± 0.000 | 0.246 ± 0.008 | 0.333 ± 0.000 | 0.246 ± 0.000 | 0.333 ± 0.000 |
| Logistic regression | 0.452 ± 0.233 | 0.493 ± 0.192 | 0.692 ± 0.159 | 0.691 ± 0.133 | 0.793 ± 0.011 | 0.765 ± 0.010 |
| Decision tree | 0.543 ± 0.201 | 0.577 ± 0.153 | 0.731 ± 0.119 | 0.727 ± 0.105 | 0.975 ± 0.014 | 0.977 ± 0.010 |
| Random forest | 0.570 ± 0.197 | 0.620 ± 0.146 | 0.753 ± 0.113 | 0.745 ± 0.095 | 0.987 ± 0.020 | 0.982 ± 0.030 |
| MLP | 0.458 ± 0.188 | 0.526 ± 0.122 | 0.713 ± 0.104 | 0.715 ± 0.118 | 0.938 ± 0.022 | 0.923 ± 0.033 |
