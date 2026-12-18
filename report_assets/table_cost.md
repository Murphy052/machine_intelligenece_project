Cost, LOSO, no normalization, mean over 5 folds (results_v2/cost.csv). Training time = final refit; size = joblib dump of the whole pipeline; latency = mean of 1,000 single-row predict() calls.

| Model | Parameters | Tree nodes | Size on disk (KB) | Training time (s) | ms per single prediction (model) | ms per single prediction (pipeline) |
|---|---|---|---|---|---|---|
| Majority class |  |  | 0.9 | 0.003 | 0.017 | 0.64 |
| Logistic regression | 93 |  | 2.9 | 0.049 | 0.149 | 1.05 |
| Decision tree |  | 16 | 3.0 | 0.033 | 0.131 | 0.77 |
| Random forest |  | 21598 | 1937.5 | 3.137 | 13.763 | 14.76 |
| MLP | 2320 |  | 89.7 | 4.783 | 0.268 | 1.14 |
