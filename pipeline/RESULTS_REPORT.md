# Baseline results (ECE 6210, Group 8)

Builds on DATA_REPORT.md and PIPELINE_REPORT.md. `src/splits.py` and the features were not changed.

## Setup

- **Data:** all 4,759 runs and the 30 per-run features (`data/features.parquet`). Sensitivity runs exclude the 67 runs shorter than 10 s from both train and test, leaving 4,692.
- **Models** (scikit-learn 1.9.1, `random_state=0` everywhere; `src/models.py`):

  | model | fixed settings | grid |
  |---|---|---|
  | majority | `DummyClassifier(most_frequent)` | – |
  | logistic regression | StandardScaler + LR, max_iter 5000 | C ∈ {0.01, 0.1, 1, 10} |
  | decision tree | – | max_depth ∈ {3, 5, 10, None} × min_samples_leaf ∈ {1, 5} |
  | random forest | 200 trees | max_depth ∈ {None, 10} × max_features ∈ {sqrt, 0.5} |
  | MLP | StandardScaler + MLP, max_iter 2000 | hidden ∈ {(32), (64, 32)} × alpha ∈ {1e-4, 1e-2} |

  No class weighting was used.
- **Normalization:**
  - **A** = none.
  - **B** = `PerServerScaler(standard, unseen="global")`, the first step inside the pipeline. It is fit only on the rows passed to `fit`, so on the inner-train part during hyperparameter search and on the outer train part for the final model.
  - Under leave-one-server-out, the held-out server is scaled with pooled train statistics.
- **Model selection:** `GridSearchCV` with `StratifiedGroupKFold(5, groups = config)` on the outer TRAIN part, scored by macro-F1, then refit on the full outer train. Test folds were never used for selection.
- **Splits:** as in `src/splits.py`. Leave-one-server-out (LOSO, 5 folds) is primary. Leave-config-out (LCO) uses 5 folds. Grouped-run (GRS) uses 5 repeats with 20% test and is only an upper bound.
- **Raw outputs:** `results/`
  - `fold_metrics.csv`: every metric per fold, plus the fold's majority baseline.
  - `confusion_matrices.csv`: per fold, as counts.
  - `predictions.csv`: one row per test run.
  - `best_params.csv`, `cost.csv`, `feature_importance.csv`, and the summary CSVs.
  - All tables are in `reports/results_tables.md`.
- **Re-running:** `scripts/run_baselines.py` reproduces everything; `scripts/summarize_results.py` rebuilds the tables.

## 1. Summary (macro-F1, mean ± std over 5 folds; cost = LOSO, norm A, mean over folds)

| model | LOSO A | LOSO B | LCO A | LCO B | GRS A (upper bound) | GRS B (upper bound) | train s | size KB | params | nodes | ms/sample (pipeline) | ms/sample (model only) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| majority | 0.248 ± 0.021 | 0.248 ± 0.021 | 0.246 ± 0.008 | 0.246 ± 0.008 | 0.246 ± 0.000 | 0.246 ± 0.000 | 0.006 | 0.9 | – | – | 0.66 | 0.01 |
| logreg | 0.460 ± 0.237 | 0.521 ± 0.120 | 0.692 ± 0.159 | 0.713 ± 0.132 | 0.793 ± 0.011 | 0.862 ± 0.011 | 0.22 | 2.9 | 93 | – | 1.09 | 0.16 |
| tree | 0.541 ± 0.246 | 0.251 ± 0.195 | 0.731 ± 0.119 | 0.737 ± 0.145 | 0.975 ± 0.014 | 0.912 ± 0.053 | 0.06 | 10.0 | – | 97 | 0.78 | 0.13 |
| **forest** | **0.656 ± 0.117** | 0.425 ± 0.229 | 0.753 ± 0.113 | 0.758 ± 0.148 | 0.987 ± 0.020 | 0.994 ± 0.004 | 2.18 | 2,732 | – | 30,838 | 15.6 | 15.0 |
| mlp | 0.415 ± 0.219 | 0.403 ± 0.162 | 0.713 ± 0.104 | 0.748 ± 0.087 | 0.938 ± 0.022 | 0.988 ± 0.006 | 5.46 | 72 | 1,705 | – | 1.17 | 0.28 |

How the cost columns were measured:
- **Training time** is the final refit with the chosen hyperparameters. The grid search time is listed separately in `cost.csv`.
- **Size** is the whole pipeline saved with `joblib`.
- **Re-run note:** v1 model sizes differ by 16 bytes when re-run, because the normalization step gained an attribute (`exclude`) after v1 was run; all model sizes reported in the final report, slides and README come from v2.
- **Params and nodes** are means over the 5 folds; architectures vary per fold.
- **Inference** is the mean of 1,000 single-row `predict` calls. The "pipeline" column includes the DataFrame and scaler steps, which add about 0.6–1 ms of per-call overhead. The "model only" column calls the final estimator on an already-transformed numpy row.
- **Hardware:** an 8-core Windows machine; the forest predicts single-threaded.
- **Under norm B**, sizes are slightly larger because the pipeline stores per-server statistics (for example the forest is 2,814 KB), and pipeline inference is about 2 ms.

Accuracy and balanced accuracy for every cell are in `reports/results_tables.md`. With A under LOSO, forest accuracy is 0.735 and balanced accuracy 0.703; the majority baseline's accuracy is 0.595.

**Sensitivity (runs under 10 s excluded), macro-F1.** The changes stay within the fold standard deviations and point in different directions for different models, so they show no clear effect:

| model | LOSO A all → ≥10 s | LOSO B all → ≥10 s | LCO A all → ≥10 s | LCO B all → ≥10 s |
|---|---|---|---|---|
| logreg | 0.460 → 0.510 | 0.521 → 0.500 | 0.692 → 0.696 | 0.713 → 0.691 |
| tree | 0.541 → 0.506 | 0.251 → 0.244 | 0.731 → 0.663 | 0.737 → 0.672 |
| forest | 0.656 → 0.648 | 0.425 → 0.334 | 0.753 → 0.728 | 0.758 → 0.748 |
| mlp | 0.415 → 0.379 | 0.403 → 0.440 | 0.713 → 0.706 | 0.748 → 0.729 |

## 2. Leave-one-server-out per fold (macro-F1)

| held out | n test | majority acc | majority F1 | logreg A / B | tree A / B | forest A / B | mlp A / B |
|---|---|---|---|---|---|---|---|
| Infra-A | 1050 | 0.571 | 0.242 | 0.751 / 0.624 | 0.693 / 0.148 | 0.718 / 0.658 | 0.647 / 0.594 |
| Infra-B | 1039 | 0.577 | 0.244 | 0.366 / 0.608 | 0.635 / 0.276 | 0.775 / 0.292 | 0.478 / 0.521 |
| Infra-C | 1050 | 0.571 | 0.242 | 0.528 / 0.535 | 0.787 / 0.525 | 0.678 / 0.503 | 0.577 / 0.361 |
| Infra-D | 690 | **0.739** | 0.283 | 0.113 / 0.322 | 0.415 / **0.000** | 0.642 / 0.096 | 0.148 / 0.178 |
| Infra-E | 930 | 0.516 | 0.227 | 0.542 / 0.518 | 0.175 / 0.305 | 0.466 / 0.578 | 0.223 / 0.360 |

The forest without normalization has a higher macro-F1 than the tree in 4 of 5 folds, than the MLP in 5 of 5, and than logistic regression in 3 of 5. With only 5 folds and standard deviations of 0.12–0.25, these rankings are only weak evidence.

**Note on Infra-D:**
- **Most of the test set is CPU.** 510 of its 690 runs are CPU, so predicting CPU gets 0.739 accuracy. Accuracy is misleading here: the forest without normalization reaches 0.758 accuracy, only 2 points above the majority baseline, while its macro-F1 is 0.642 and balanced accuracy 0.736.
- **Only 60 disk runs from 2 configs** (disk-1, disk-5). They are long (median 1,815 s) and have almost no reads.
- **Several models collapse completely on Infra-D:**
  - Logistic regression without normalization predicts none of the 510 CPU runs as CPU (150 → memory, 360 → disk) and calls all 60 disk runs CPU (accuracy 0.080).
  - The MLP without normalization predicts no CPU at all.
  - Under normalization B, the tree sends all 510 CPU runs to disk and all 60 disk runs to memory, so macro-F1 = 0.000. The forest under B also sends all 510 CPU runs to disk.
- **Infra-D's feature values lie far outside the training range.** For example, mean memory use is 44 GB, against 2–7 GB on the other servers. Logistic regression leans most heavily on `memory_util_gb` (section 5), which is consistent with these collapses, but I have not tested that as the cause.
- **Even the forest's prediction errors are skewed.** Disk recall is 0.90, but disk precision is 54/198 = 0.27.
- Infra-E, the 4-thread machine, is the other hard fold: the forest without normalization labels 341 of 480 CPU runs as memory.

## 3. Confusion matrices, best model on the primary split: random forest, norm A (rows = true, columns = predicted)

LOSO, summed over the 5 folds:

| true \ pred | cpu | memory | disk |
|---|---|---|---|
| cpu | 2007 | 447 | 336 |
| memory | 281 | 346 | 82 |
| disk | 87 | 8 | 1165 |

LOSO per held-out server:

| held out | cpu→cpu/mem/disk | mem→cpu/mem/disk | disk→cpu/mem/disk |
|---|---|---|---|
| Infra-A | 468 / 0 / 132 | 90 / 60 / 0 | 19 / 0 / 281 |
| Infra-B | 489 / 92 / 19 | 59 / 79 / 1 | 0 / 1 / 299 |
| Infra-C | 594 / 6 / 0 | 122 / 28 / 0 | 68 / 0 / 232 |
| Infra-D | 408 / 8 / 94 | 9 / 61 / 50 | 0 / 6 / 54 |
| Infra-E | 48 / 341 / 91 | 1 / 118 / 31 | 0 / 1 / 299 |

LCO, summed: cpu 2534 / 244 / 12; memory 380 / 299 / 30; disk 88 / 3 / 1169.
GRS, summed: cpu 2786 / 2 / 2; memory 38 / 672 / 0; disk 1260 / 0 / 0 correct.

Memory is the weakest class in every split: LOSO recall 346/709 = 0.49 and LCO recall 0.42. Disk is the easiest: LOSO recall 0.92.

## 4. Suspicious or noteworthy findings

1. **Large gap between the upper bound and the realistic splits.** The forest scores 0.987 on GRS against 0.753 on LCO and 0.656 on LOSO; the tree scores 0.975 against 0.731 and 0.541. The inner CV, which is grouped by config, puts the forest at only 0.748 on GRS train data, close to LCO. So the GRS result is consistent with the model recognising configs and servers it has already seen (near-replicate runs), not with generalisation. GRS should not be reported as model performance.
2. **Normalization B behaves very differently in LOSO than in the other splits.**
   - Under LOSO it lowers mean macro-F1 for the tree (0.541 → 0.251), the forest (0.656 → 0.425) and the MLP (0.415 → 0.403); it raises logistic regression (0.460 → 0.521).
   - The cause is built into `unseen="global"`: each training server is standardized against its own statistics, but the held-out server is standardized against pooled training statistics. The two sides end up in different coordinates. After scaling, the held-out server's feature means sit 0.25–0.80 (median |mean z|) away from the training means, and up to 16.6 on Infra-D for `memory_util_gb__mean`. Its spread is also smaller: median std 0.45–0.99, against 1 on train.
   - So, as implemented, B under LOSO is not a per-server normalization of the test server, and these LOSO-B numbers should not be read as "per-server normalization does not help."
   - Under LCO and GRS, where every test server also appears in training, B is roughly neutral to slightly positive. For example, LCO MLP goes 0.713 → 0.748, and B wins in 4 of 5 folds.
3. **Fold-to-fold variance in LOSO is very large** (standard deviation 0.12–0.25 macro-F1). Model rankings rest on 5 servers and are not stable. For example, the tree is the best model on Infra-C and the worst on Infra-E.
4. **The inner CV overestimates LOSO performance.** The forest's inner-CV estimate is 0.745 against 0.656 on LOSO test; the MLP's is 0.719 against 0.415. The inner folds are grouped by config but mix servers, so they cannot predict cross-server transfer. Grouping the inner folds by server instead would match the LOSO setting, but I did not run it.
5. **Short runs:** excluding runs under 10 s shows no consistent effect (see the sensitivity table).
6. **Feature importance (LOSO, norm A, mean over folds; `results/feature_importance_summary.csv`):**
   - The tree and the forest rely mostly on the disk counters. In the forest the top three are `sda_write__mean` 0.146, `sda_write__std` 0.116 and `sda_write__max` 0.102; in the tree `sda_write__mean` alone is 0.44.
   - Logistic regression's largest standardized coefficients are on `memory_util_gb__max`/`__mean` (|coef| about 4.5–4.8) and on energy and CPU frequency. In PIPELINE_REPORT these are the most server-dependent features (η² by server 0.55–0.79).
   - Impurity-based importances are biased toward high-cardinality features and are not permutation-tested, so treat them as descriptive only.
7. **Cost:** the forest is 2.7 MB (about 270× the tree, 940× logistic regression) and takes 15 ms per single prediction, against 0.13–0.28 ms for the other models on the model alone (54–115× slower). With single-row calls, pipeline overhead dominates for everything except the forest.
8. **Not checked yet:** I don't know whether the GRS errors (38 memory → CPU) concentrate in specific configs, and there are no confidence intervals beyond the fold standard deviations.

## Not done (waiting for your decision)

No further tuning, no new features, no new splits, and no changes to the normalization. Options that follow directly from these results:
- An inner CV grouped by server for LOSO.
- Normalization variants that are well-defined for an unseen server, such as `unseen="self"` (transductive) or hardware-spec scaling.
- Class weighting for the memory class.
