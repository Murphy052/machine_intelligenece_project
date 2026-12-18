Normalization C vs calibration batch size k (fold-averaged)

| Model | k | macro-F1 (fold-avg) | std over 10 draws |
|---|---|---|---|
| MLP | 10 | 0.617 | 0.05 |
| MLP | 30 | 0.662 | 0.019 |
| MLP | 100 | 0.661 | 0.014 |
| MLP | all | 0.667 | 0 |
| MLP | no normalization (A) | 0.458 |  |
| Logistic regression | 10 | 0.58 | 0.031 |
| Logistic regression | 30 | 0.643 | 0.038 |
| Logistic regression | 100 | 0.64 | 0.013 |
| Logistic regression | all | 0.636 | 0 |
| Logistic regression | no normalization (A) | 0.452 |  |
| Random forest | 10 | 0.578 | 0.061 |
| Random forest | 30 | 0.632 | 0.03 |
| Random forest | 100 | 0.62 | 0.012 |
| Random forest | all | 0.612 | 0 |
| Random forest | no normalization (A) | 0.57 |  |
| Decision tree | 10 | 0.523 | 0.059 |
| Decision tree | 30 | 0.542 | 0.053 |
| Decision tree | 100 | 0.54 | 0.056 |
| Decision tree | all | 0.573 | 0 |
| Decision tree | no normalization (A) | 0.543 |  |
