# Baseline results v2 (ECE 6210, Group 8)

This builds on RESULTS_REPORT.md (v1). The v1 outputs in `results/` are untouched, and so are `src/splits.py` and the features. New outputs are in `results_v2/`. All tables are in `reports/results_v2_tables.md`.

**Code changes:**
- `src/models.py`: `ServerNorm` gained `mode="self"` (normalization C) and an `exclude` option (used only for the diagnostic in section 5). The defaults are unchanged, so v1 reproduces.
- New runner: `scripts/run_v2.py`. New summary: `scripts/summarize_v2.py`.

**What changed vs v1:**
- **LOSO inner CV is now leave-one-server-out on the 4 training servers** (`LeaveOneGroupOut`, groups = infra). The grids are the same as v1.
- **LCO keeps the v1 inner CV** (`StratifiedGroupKFold(5)` grouped by config, seed 0). **Check: LCO v2 reproduces v1 exactly**: max |Δ macro-F1| = 0.000 for every model and norm. LCO numbers below are therefore the v1 numbers.
- **LOSO norms:**
  - A = none.
  - **C = transductive per-server standardization.** Every server, including the held-out one, is standardized with its own unlabeled feature statistics. **C requires a batch of unlabeled runs from the new server before predicting.** No labels are used, but the statistics depend on the new server's class mix, which is an indirect use of its label distribution. C is reported separately from A and is not comparable to a single-sample deployment.
  - B (v1 variant, `unseen="global"`) was rerun under the new inner CV **as a reference only**. As shown in v1, it is mis-specified for an unseen server.
- **Class weighting:** for each fold I reused the hyperparameters selected for the unweighted model and refit with `class_weight="balanced"`. This was done for logistic regression, tree and forest, for every split and norm.
  - I didn't pick a "best" norm per model, because choosing by test score would use test data.
  - **MLP skipped:** `MLPClassifier` has no `class_weight` option.
  - The grouped-run split was not rerun (not requested).
- **"Within noise" rule:** a change is marked *within noise* when |Δ mean| < max(fold std of the two configurations being compared). With 5 folds and fold stds of 0.06–0.27, most changes fall inside this band. To show direction anyway, I also count paired fold wins (`results_v2/paired_fold_wins.csv`).
- There were 0 convergence warnings in refits.

## 1. Inner CV: server-grouped vs config-grouped (LOSO, macro-F1, mean over folds)

| model | v1 inner (config-grouped) | v1 test | v1 gap | v2 inner (server LOSO) | v2 test | v2 gap |
|---|---|---|---|---|---|---|
| logreg | 0.694 | 0.460 | 0.234 | 0.482 | 0.452 | **0.029** |
| tree | 0.744 | 0.541 | 0.203 | 0.641 | 0.543 | **0.099** |
| forest | 0.745 | 0.656 | 0.089 | 0.642 | 0.570 | **0.072** |
| mlp | 0.719 | 0.415 | 0.304 | 0.451 | 0.458 | **−0.007** |
| majority | 0.246 | 0.248 | −0.001 | 0.248 | 0.248 | 0.000 |

(Norm A. B shows the same pattern: for example the tree's gap goes 0.496 → 0.054. Under C the gaps are −0.044 to +0.015. Full table: `results_v2/summary_inner_vs_test.csv`.)

- **The gap between the inner estimate and the test score shrinks for every model.** It shrinks mainly because the inner estimate falls; test scores do not rise.
- **Test macro-F1 under A did not get better.** All changes are within noise: logreg −0.008, tree +0.001, forest −0.086, mlp +0.043.
- **The forest is worse or equal on every fold in v2** (equal on Infra-A, lower on B, C, D, E). It is the only model with a consistent direction. Under v2 the inner CV picks `max_depth=10` on 4 of 5 folds.
- **Reading:** the server-grouped inner CV is a more honest estimate of cross-server performance. It does not choose better hyperparameters.

## 2. Main results (5 folds, mean ± std; Δ marked "within noise" per the rule above)

**Macro-F1**

| model | LOSO A v1 | LOSO A v2 | Δ A v2−v1 | LOSO C (transductive) | Δ C−A | LOSO B (ref only) | LCO A | LCO B |
|---|---|---|---|---|---|---|---|---|
| majority | 0.248 ± 0.021 | 0.248 ± 0.021 | +0.000 within noise | 0.248 ± 0.021 | +0.000 within noise | 0.248 ± 0.021 | 0.246 ± 0.008 | 0.246 ± 0.008 |
| logreg | 0.460 ± 0.237 | 0.452 ± 0.233 | −0.008 within noise | 0.636 ± 0.092 | +0.184 within noise | 0.434 ± 0.246 | 0.692 ± 0.159 | 0.713 ± 0.132 |
| tree | 0.541 ± 0.246 | 0.543 ± 0.201 | +0.001 within noise | 0.573 ± 0.186 | +0.030 within noise | 0.317 ± 0.201 | 0.731 ± 0.119 | 0.737 ± 0.145 |
| forest | 0.656 ± 0.117 | 0.570 ± 0.197 | −0.086 within noise | 0.612 ± 0.241 | +0.043 within noise | 0.439 ± 0.268 | 0.753 ± 0.113 | 0.758 ± 0.148 |
| mlp | 0.415 ± 0.219 | 0.458 ± 0.188 | +0.043 within noise | **0.667 ± 0.064** | **+0.209** | 0.414 ± 0.158 | 0.713 ± 0.104 | 0.748 ± 0.087 |

**Balanced accuracy**

| model | LOSO A v1 | LOSO A v2 | Δ A v2−v1 | LOSO C (transductive) | Δ C−A | LOSO B (ref only) | LCO A | LCO B |
|---|---|---|---|---|---|---|---|---|
| majority | 0.333 | 0.333 | 0 | 0.333 | 0 | 0.333 | 0.333 | 0.333 |
| logreg | 0.512 ± 0.217 | 0.493 ± 0.192 | −0.019 within noise | 0.658 ± 0.074 | +0.166 within noise | 0.490 ± 0.218 | 0.691 ± 0.133 | 0.711 ± 0.119 |
| tree | 0.569 ± 0.210 | 0.577 ± 0.153 | +0.008 within noise | 0.593 ± 0.156 | +0.017 within noise | 0.411 ± 0.240 | 0.727 ± 0.105 | 0.736 ± 0.160 |
| forest | 0.703 ± 0.067 | 0.620 ± 0.146 | −0.082 within noise | 0.670 ± 0.110 | +0.050 within noise | 0.525 ± 0.168 | 0.745 ± 0.095 | 0.760 ± 0.136 |
| mlp | 0.461 ± 0.155 | 0.526 ± 0.122 | +0.066 within noise | **0.706 ± 0.079** | **+0.180** | 0.456 ± 0.091 | 0.715 ± 0.118 | 0.756 ± 0.081 |

**How often C beats A, out of 5 LOSO folds (macro-F1):** MLP 5, forest 4, logistic regression 3, tree 2.

**Only one change clears the noise rule:** the MLP under C, by +0.209 macro-F1 and +0.180 balanced accuracy, and it is the only model that improves on all 5 folds. Logistic regression under C also has a much smaller spread (std 0.092 vs 0.233) and a +0.184 mean gain, but by the rule that is still within noise.

## 3. Class weighting (`class_weight="balanced"`, same hyperparameters per fold)

Unweighted → balanced, mean over 5 folds. **Every macro-F1 and balanced-accuracy change is within noise.**

| split / norm | model | macro-F1 | balanced acc | recall cpu | recall memory | recall disk |
|---|---|---|---|---|---|---|
| LOSO A | logreg | 0.452 → 0.464 | 0.493 → 0.542 | 0.668 → 0.359 | **0.253 → 0.576 (+0.323)** | 0.557 → 0.691 |
| LOSO A | tree | 0.543 → 0.691 | 0.577 → 0.686 | 0.758 → 0.907 | 0.372 → 0.434 | 0.600 → 0.717 |
| LOSO A | forest | 0.570 → 0.647 | 0.620 → 0.659 | 0.554 → 0.669 | 0.564 → 0.492 | 0.743 → 0.817 |
| LOSO C | logreg | 0.636 → 0.614 | 0.658 → 0.654 | **0.877 → 0.642 (−0.235)** | **0.248 → 0.456 (+0.209)** | 0.851 → 0.863 |
| LOSO C | tree | 0.573 → 0.549 | 0.593 → 0.560 | 0.828 → 0.615 | **0.133 → 0.390 (+0.257)** | 0.819 → 0.674 |
| LOSO C | forest | 0.612 → 0.615 | 0.670 → 0.672 | 0.653 → 0.649 | 0.375 → 0.387 | 0.981 → 0.979 |
| LCO A | logreg | 0.692 → 0.638 | 0.691 → 0.658 | **0.911 → 0.668 (−0.243)** | 0.249 → 0.389 | 0.914 → 0.918 |
| LCO A | tree | 0.731 → 0.693 | 0.727 → 0.708 | 0.851 → 0.785 | 0.418 → 0.426 | 0.912 → 0.914 |
| LCO A | forest | 0.753 → 0.761 | 0.745 → 0.759 | 0.903 → 0.897 | 0.408 → 0.455 | 0.924 → 0.924 |
| LCO B | logreg | 0.713 → 0.649 | 0.711 → 0.666 | **0.905 → 0.671 (−0.235)** | 0.338 → 0.448 | 0.889 → 0.878 |
| LCO B | tree | 0.737 → 0.727 | 0.736 → 0.735 | 0.836 → 0.813 | 0.540 → 0.521 | 0.831 → 0.872 |
| LCO B | forest | 0.758 → 0.751 | 0.760 → 0.761 | 0.906 → 0.878 | 0.448 → 0.478 | 0.925 → 0.925 |

Bold cells are the only ones outside the noise band. LOSO B (reference only) is in `results_v2/summary_class_weight.csv`; all of its changes are within noise.

- **Logistic regression and the tree:** the changes that clear the noise band are memory recall gains of +0.21 to +0.32 in three settings (logreg LOSO A, logreg LOSO C, tree LOSO C), and CPU recall losses of about −0.24 for logistic regression in three settings (LOSO C, LCO A, LCO B). Under LOSO A, logistic regression's CPU recall also falls by 0.309, which is within noise. So weighting shifts errors between classes; macro-F1 does not improve beyond noise in any setting.
- **Forest:** under LOSO A, weighting raises macro-F1 in 5 of 5 folds (0.570 → 0.647) and memory recall in 4 of 5. On Infra-D, though, its memory recall drops from 0.933 to 0.283. Under C and under LCO, weighting has essentially no effect on the forest.
- **Tree:** under LOSO A, the +0.149 macro-F1 comes from 3 folds (B, C, E). It is identical on A and D.

## 4. Per-fold leave-one-server-out (v2)

**Macro-F1** (bal = `class_weight="balanced"`)

| held out | majority acc | logreg A | logreg A bal | logreg C | tree A | tree A bal | tree C | forest A | forest A bal | forest C | mlp A | mlp C |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Infra-A | 0.571 | 0.509 | 0.717 | 0.687 | 0.821 | 0.821 | 0.750 | 0.718 | 0.726 | 0.812 | 0.647 | 0.739 |
| Infra-B | 0.577 | 0.710 | 0.422 | 0.587 | 0.498 | 0.775 | 0.744 | 0.748 | 0.770 | 0.757 | 0.464 | 0.587 |
| Infra-C | 0.571 | 0.319 | 0.702 | 0.774 | 0.663 | 0.742 | 0.533 | 0.666 | 0.766 | 0.667 | 0.549 | 0.724 |
| Infra-D | 0.739 | 0.124 | 0.093 | 0.558 | 0.415 | 0.415 | 0.298 | 0.330 | 0.375 | 0.201 | 0.148 | 0.651 |
| Infra-E | 0.516 | 0.599 | 0.385 | 0.574 | 0.316 | 0.704 | 0.541 | 0.385 | 0.598 | 0.624 | 0.482 | 0.633 |

**Balanced accuracy**

| held out | logreg A | logreg A bal | logreg C | tree A | tree A bal | tree C | forest A | forest A bal | forest C | mlp A | mlp C |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Infra-A | 0.520 | 0.709 | 0.673 | 0.796 | 0.796 | 0.733 | 0.706 | 0.713 | 0.789 | 0.621 | 0.726 |
| Infra-B | 0.705 | 0.636 | 0.602 | 0.544 | 0.779 | 0.716 | 0.774 | 0.790 | 0.732 | 0.619 | 0.615 |
| Infra-C | 0.373 | 0.664 | 0.763 | 0.663 | 0.712 | 0.598 | 0.644 | 0.720 | 0.679 | 0.579 | 0.780 |
| Infra-D | 0.233 | 0.167 | 0.681 | 0.430 | 0.430 | 0.343 | 0.390 | 0.381 | 0.497 | 0.333 | 0.779 |
| Infra-E | 0.633 | 0.532 | 0.573 | 0.451 | 0.712 | 0.577 | 0.589 | 0.691 | 0.653 | 0.480 | 0.630 |

Columns for B and C + balanced are in `results_v2/loso_per_fold_*.csv`. Per-fold LCO tables are in `reports/results_v2_tables.md`.

**Per-class recall, mean ± std over folds (unweighted).** Memory is the weakest class in every setting:

| split / norm | logreg cpu / mem / disk | tree cpu / mem / disk | forest cpu / mem / disk | mlp cpu / mem / disk |
|---|---|---|---|---|
| LOSO A | 0.67 / 0.25 / 0.56 | 0.76 / 0.37 / 0.60 | 0.55 / 0.56 / 0.74 | 0.50 / 0.59 / 0.49 |
| LOSO C | 0.88 / 0.25 / 0.85 | 0.83 / 0.13 / 0.82 | 0.65 / 0.38 / 0.98 | 0.71 / 0.53 / 0.87 |
| LCO A | 0.91 / 0.25 / 0.91 | 0.85 / 0.42 / 0.91 | 0.90 / 0.41 / 0.92 | 0.85 / 0.43 / 0.87 |
| LCO B | 0.91 / 0.34 / 0.89 | 0.84 / 0.54 / 0.83 | 0.91 / 0.45 / 0.93 | 0.87 / 0.52 / 0.88 |

The LOSO recall stds are large, often 0.3–0.47, because whole classes collapse on single servers.

**Infra-D is still the hardest fold.**
- **Non-transductive models (A, A + balanced):** all of them score 0.09–0.42 macro-F1.
- **Under C:**
  - The MLP reaches 0.651 and logistic regression 0.558.
  - The forest drops to 0.201: it predicts no CPU at all on Infra-D (387 → disk, 123 → memory).
- **Forest A on Infra-E:** 0 of 480 CPU runs are predicted as CPU.

**Best non-transductive model by LOSO-A mean: the forest (0.570).** In v2 its lead over the tree (0.543) is within noise. Its summed confusion matrix:

| true \ pred | cpu | memory | disk |
|---|---|---|---|
| cpu | 1642 | 502 | 646 |
| memory | 276 | 389 | 44 |
| disk | 84 | 62 | 1114 |

The same model under C sums to cpu 1893 / 412 / 485, memory 296 / 263 / 150, disk 28 / 0 / 1232. Per-server matrices are in `reports/results_v2_tables.md`.

**Cost, LOSO v2 (mean over folds)**

| norm | model | train s | search s | size KB | params | nodes | ms/sample pipeline | ms/sample model |
|---|---|---|---|---|---|---|---|---|
| A | majority | 0.003 | 0.58 | 0.9 | – | – | 0.64 | 0.017 |
| A | logreg | 0.049 | 1.08 | 2.9 | 93 | – | 1.05 | 0.149 |
| A | tree | 0.033 | 0.58 | 3.0 | – | 16 | 0.77 | 0.131 |
| A | forest | 3.14 | 12.4 | 1,937 | – | 21,598 | 14.8 | 13.8 |
| A | mlp | 4.78 | 24.6 | 90 | 2,320 | – | 1.14 | 0.268 |
| C | logreg | 0.112 | 0.77 | 25.5 | 93 | – | 2.18 | 0.147 |
| C | tree | 0.053 | 0.72 | 26.2 | – | 23 | 1.93 | 0.129 |
| C | forest | 1.62 | 10.7 | 2,119 | – | 23,225 | 16.1 | 13.97 |
| C | mlp | 3.41 | 17.4 | 129 | 2,934 | – | 2.32 | 0.272 |

Training time is the final refit; search time is the inner grid search. The balanced variants cost about the same (`results_v2/summary_cost.csv`).

**About C's inference numbers:** they assume the per-server statistics were already computed from an unlabeled batch (`ServerNorm.calibrate`); computing those statistics isn't included. The extra ~1 ms per call under C is the per-server pandas transform.

**About the tree's node count:** the v2 trees are much smaller (16–23 nodes vs 97 in v1), because the server-grouped inner CV picks `max_depth=3` or 5.

## 5. Diagnostic only, not a model: logistic regression without `memory_util_gb__*` (LOSO, norm A, v2 inner CV)

| held out | macro-F1 with → without | bal. acc with → without | recall cpu / mem / disk, with | recall cpu / mem / disk, without |
|---|---|---|---|---|
| Infra-A | 0.509 → 0.764 | 0.520 → 0.756 | 1.00 / 0.00 / 0.56 | 0.90 / 0.39 / 0.98 |
| Infra-B | 0.710 → 0.709 | 0.705 → 0.704 | 0.84 / 0.37 / 0.90 | 0.84 / 0.37 / 0.90 |
| Infra-C | 0.319 → 0.354 | 0.373 → 0.394 | 1.00 / 0.00 / 0.12 | 1.00 / 0.00 / 0.18 |
| **Infra-D** | **0.124 → 0.242** | **0.233 → 0.235** | 0.00 / 0.50 / 0.20 | 0.71 / 0.00 / 0.00 |
| Infra-E | 0.599 → 0.529 | 0.633 → 0.583 | 0.50 / 0.40 / 1.00 | 0.32 / 0.43 / 1.00 |

Infra-D confusion (rows = true, columns = predicted):

| | with: cpu / mem / disk | without: cpu / mem / disk |
|---|---|---|
| cpu | 0 / 150 / 360 | 360 / 0 / 150 |
| memory | 0 / 60 / 60 | 60 / 0 / 60 |
| disk | 6 / 42 / 12 | 60 / 0 / 0 |

**Answer: no, the Infra-D collapse does not go away.**
- Without the memory features, accuracy rises from 0.104 to 0.522, but only because the model now predicts CPU more often.
- Balanced accuracy stays at 0.235, below the 0.333 chance level.
- Memory recall becomes 0, and all 60 disk runs are predicted as CPU.
- So the memory features are not the whole explanation for the Infra-D failure. Removing them does help Infra-A a lot (0.509 → 0.764), which is a single fold.

## 6. Where the evidence is weak

1. **Five folds and huge spread.** LOSO fold stds are 0.06–0.27 macro-F1. Under the noise rule, only one comparison in this report clears the bar on macro-F1: the MLP under C vs A. Every other A-vs-v1, C-vs-A and balanced-vs-unweighted change on macro-F1 or balanced accuracy is within noise. This includes logistic regression +0.184 under C and the tree +0.149 with weighting.
2. **No model ranking under LOSO A is supported.** The forest (0.570), tree (0.543), MLP (0.458) and logistic regression (0.452) are all within each other's fold std. The forest's v1 lead (0.656) partly reflected the inner-CV choice: under the honest v2 inner CV, it is lower on 4 of 5 folds.
3. **C is not comparable to A.** It uses an unlabeled batch from the test server, and those statistics reflect that server's class mix. Here each held-out server contributes all its runs to its own statistics, which is the most favourable setting for C. I did not test how C behaves with a smaller calibration batch or a different class mix.
4. **One server dominates several conclusions.** Infra-D (690 runs, 74% CPU, 60 disk runs from 2 configs) produces most of the large swings. Infra-E (4 threads) is the other outlier.
5. **Class weighting moves errors around more than it removes them.** For logistic regression, memory recall rises together with a CPU-recall loss, and macro-F1 doesn't improve.
6. **The diagnostic in section 5 is a single ablation on one model,** not evidence about what causes the failures in general.
7. **Not run:** the grouped-run split in v2, repeated seeds (all results use seed 0), confidence intervals beyond fold std, and a server-grouped inner CV for LCO.
