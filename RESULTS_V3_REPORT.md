# Results v3: robustness of normalization C, seed noise, paired comparisons (ECE 6210, Group 8)

This builds on RESULTS_REPORT.md (v1) and RESULTS_V2_REPORT.md (v2). Nothing in `src/splits.py`, the features, `results/` or `results_v2/` was changed. New outputs are in `results_v3/` and `figures/`. All tables are in `reports/results_v3_tables.md`.

**Scripts:**
- `scripts/run_v3_calibration.py`: tasks 1 and 2.
- `scripts/run_v3_seeds.py`: task 3.
- `scripts/summarize_v3.py`: task 4, the figures, and the tables.

**Reproduction checks (both exact):**
- With k = all, the calibration runner reproduces v2's C result on all 20 fold × model cells (difference 0).
- Seed 0 of the seed runner reproduces v2 (max |diff| = 0).

All results are **leave-one-server-out (LOSO)**, 5 folds = 5 held-out servers.

## 1. Normalization C with a smaller unlabeled calibration batch

**Setup:**
- Each model was fit on the 4 training servers with its v2 hyperparameters for that fold (seed 0).
- The held-out server's statistics were then computed from **k random unlabeled runs** of that server, and **all** of its runs were predicted.
- k ∈ {10, 30, 100, all}, with 10 draws each (k = all is a single deterministic draw).
- Every model sees the same subsets.

**Macro-F1, averaged over the 5 folds** (mean ± std over the 10 draws; per-fold values are in `results_v3/calibration_size_macro_f1.csv`):

| model | k = 10 | k = 30 | k = 100 | k = all | no normalization (A, v2) |
|---|---|---|---|---|---|
| MLP | 0.617 ± 0.050 | 0.662 ± 0.019 | 0.661 ± 0.014 | 0.667 | 0.458 |
| logreg | 0.580 ± 0.031 | 0.643 ± 0.038 | 0.640 ± 0.013 | 0.636 | 0.452 |
| tree | 0.523 ± 0.059 | 0.542 ± 0.053 | 0.540 ± 0.056 | 0.573 | 0.543 |
| forest | 0.578 ± 0.061 | 0.632 ± 0.030 | 0.620 ± 0.012 | 0.612 | 0.570 |

**Balanced accuracy, same layout:**

| model | k = 10 | k = 30 | k = 100 | k = all | A (v2) |
|---|---|---|---|---|---|
| MLP | 0.657 ± 0.046 | 0.700 ± 0.023 | 0.701 ± 0.014 | 0.706 | 0.526 |
| logreg | 0.613 ± 0.026 | 0.663 ± 0.030 | 0.659 ± 0.012 | 0.658 | 0.493 |
| tree | 0.556 ± 0.048 | 0.570 ± 0.035 | 0.569 ± 0.038 | 0.593 | 0.577 |
| forest | 0.637 ± 0.043 | 0.678 ± 0.024 | 0.675 ± 0.006 | 0.670 | 0.620 |

- **From k = 30 upward**, fold-averaged macro-F1 is within about 0.03 of k = all for every model. The tree is the exception: k = all is 0.031 higher than k = 30/100.
- **At k = 10**, fold-averaged scores are 0.03–0.06 below k = all and vary more between draws. Within single folds, the draw-to-draw std reaches 0.14–0.16 (forest and tree on Infra-A, forest on Infra-D).
- **The tree on Infra-A stays unstable at every k below all:** draw std 0.23 at k = 30 and 0.29 at k = 100, so its result there depends on which runs happen to be in the batch.
- **Failure mode at small k, seen only on Infra-D:** at k = 10 the subset has on average 2.4 features with zero variance (up to 3); at k = 30, 1.5. Those features get divided by about 1e-12, which produces extreme values. Infra-D has many runs where cpu_min, cpu_frequency and similar features are constant (DATA_REPORT §4).
- **The ordering is the same at every k:** for the MLP and logistic regression, C stays well above A at k ≥ 30; for the tree, C is not above A at any k.
- **Variation across servers stays much larger than across draws:** at k = 30 the fold std is 0.06–0.20, against a draw std of 0.02–0.05 on the fold average.

## 2. Class mix of the calibration batch (k = 30, a single class only)

Labels were used **only to build these deliberately biased subsets**; the model never sees them. Every server has at least 30 runs of every class, so every condition ran on all 5 folds.

**Macro-F1, mean over folds** (Δ = change vs a random k = 30 batch; "folds lower" = folds below random k = 30):

| model | random k=30 | only CPU | only memory | only disk | A (no norm.) |
|---|---|---|---|---|---|
| MLP | 0.662 | 0.597 (Δ −0.065, 5/5 folds lower) | 0.583 (Δ −0.078, 5/5) | **0.425 (Δ −0.237, 5/5)** | 0.458 |
| logreg | 0.643 | 0.535 (−0.108, 5/5) | **0.450 (−0.193, 5/5)** | **0.438 (−0.205, 5/5)** | 0.452 |
| tree | 0.542 | **0.384 (−0.158, 4/5)** | **0.269 (−0.273, 4/5)** | 0.589 (+0.047, 2/5) | 0.543 |
| forest | 0.632 | **0.395 (−0.236, 5/5)** | **0.358 (−0.274, 5/5)** | 0.594 (−0.038, 3/5) | 0.570 |

Bold = the C score falls to or below the model's own no-normalization (A) score. Balanced accuracy shows the same pattern (`results_v3/class_mix_balanced_acc.csv`).

**Which classes break C:**
- **The tree and the forest:** CPU-only and memory-only batches, both clearly below their no-normalization score.
- **The MLP:** a disk-only batch. It drops to 0.425, below its no-normalization score of 0.458, and disk recall falls from 0.86 to 0.31.
- **Logistic regression:** memory-only and disk-only batches, which bring it down to its no-normalization level. A CPU-only batch also costs it 0.108 on all 5 folds.
- **No model is robust to every single-class batch.** The direction of the error is predictable: a CPU- or memory-only batch pushes predictions toward disk (forest disk recall 0.99, CPU recall about 0.22), and a disk-only batch removes disk predictions.

**So C depends on the calibration batch having a class mix similar to the test data.** Here the held-out server's own mix is 52–74% CPU. These results do not show how C behaves in between, for example with a batch of 50% one class.

## 3. Seed noise (MLP and forest; A and C; seeds 0–4)

Each seed reran the full v2 procedure: inner leave-one-server-out grid search, refit, test. Only the model's `random_state` changes.

| norm | model | mean macro-F1 (all seeds and folds) | std across seeds, within a fold (mean over folds) | largest within-fold seed std | std across folds (mean over seeds) | std of the 5-fold mean across seeds | range of the 5-fold mean over seeds |
|---|---|---|---|---|---|---|---|
| A | forest | 0.586 | 0.059 | 0.171 (Infra-D) | 0.203 | 0.035 | 0.558–0.637 |
| A | MLP | 0.452 | 0.056 | 0.093 (Infra-E) | 0.227 | 0.010 | 0.438–0.461 |
| C | forest | 0.624 | 0.027 | 0.075 (Infra-D) | 0.218 | 0.017 | 0.610–0.644 |
| C | MLP | 0.646 | 0.034 | 0.049 (Infra-B) | 0.085 | 0.020 | 0.626–0.669 |

The same holds for balanced accuracy: within-fold seed std is 0.019–0.056, against 0.10–0.16 across folds (`results_v3/seed_noise_summary.csv`).

- **Most of the fold-to-fold variation is not seed noise.** Within-fold seed std (0.03–0.06) is roughly a quarter of the across-fold std (0.08–0.23). The servers really do differ.
- **Single folds can still be very seed-sensitive.** On Infra-D, forest A ranges 0.241–0.644 across seeds (seed 3 = 0.644; the others are 0.24–0.33), and on Infra-E it ranges 0.381–0.602. The v1 forest score on Infra-D (0.642) is within this range, so the v1 → v2 drop on that fold is not evidence of anything by itself.
- **The seed also changes which hyperparameters are selected:** 2–3 distinct settings across 5 seeds in 19 of 20 model × norm × fold cells.
- **Seed-averaged headline numbers:** MLP A 0.452 vs MLP C 0.646; forest A 0.586 vs forest C 0.624.

## 4. Paired per-fold comparisons

**Method:**
- For each fold f, d_f = score_X − score_Y.
- I report the per-fold d, the mean d, the folds won, an **exact two-sided sign-flip permutation p** over all 32 sign patterns, and a paired-t 95% CI.
- **With 5 paired folds the smallest possible sign-flip p is 0.0625, so no comparison in this project can reach p < 0.05 with this test. Nothing below is called significant.**
- The t-CI assumes normally distributed differences, which cannot be checked with n = 5. Treat "CI excludes 0" as descriptive only.
- Full tables, including balanced accuracy: `results_v3/paired_comparisons.csv`.

**A vs C, macro-F1** (seed 0 = v2 numbers for all 4 models; seed-avg = mean over seeds 0–4, MLP and forest only):

| comparison | Infra-A | Infra-B | Infra-C | Infra-D | Infra-E | mean d | folds won | sign-flip p | t 95% CI |
|---|---|---|---|---|---|---|---|---|---|
| MLP C − A (seed 0) | +0.092 | +0.123 | +0.176 | +0.503 | +0.151 | +0.209 | 5/5 | 0.062 | [+0.001, +0.417] |
| MLP C − A (seed-avg) | +0.075 | **−0.058** | +0.150 | +0.547 | +0.256 | +0.194 | 4/5 | 0.125 | [−0.089, +0.477] |
| logreg C − A (seed 0) | +0.177 | −0.123 | +0.455 | +0.434 | −0.026 | +0.184 | 3/5 | 0.250 | [−0.141, +0.509] |
| forest C − A (seed 0) | +0.093 | +0.008 | +0.001 | −0.130 | +0.240 | +0.043 | 4/5 | 0.562 | [−0.126, +0.212] |
| forest C − A (seed-avg) | +0.066 | +0.027 | −0.003 | −0.079 | +0.179 | +0.038 | 3/5 | 0.500 | [−0.080, +0.156] |
| tree C − A (seed 0) | −0.071 | +0.246 | −0.130 | −0.118 | +0.225 | +0.030 | 2/5 | 0.750 | [−0.204, +0.265] |

The v2 observation that the MLP improves with C on all 5 folds **does not survive seed averaging**: Infra-B flips to −0.058. The mean gain stays large (+0.19), but it rests largely on Infra-D (+0.55).

**Model vs model, macro-F1:**
- **No pair of trained models is separated by the sign-flip test.** Under A, 6 pairs (seed 0); under C, 6 pairs (seed 0); and MLP vs forest seed-averaged under both.
- **Pairs whose t-CI excludes 0 (descriptive only):**
  - **Forest > MLP under A, seed-averaged:** mean +0.134, forest wins 5/5, CI [+0.063, +0.205]. Balanced accuracy agrees (+0.138, 5/5). This is the most consistent model-vs-model difference in the project, and it holds only without normalization. Under C, the same pair is +0.022 for the MLP, 2/5 folds, CI [−0.274, +0.318].
  - **Under C, seed 0, balanced accuracy only:** MLP > logistic regression (5/5, mean +0.048) and forest > tree (5/5, mean +0.077). Their macro-F1 CIs include 0.
- **Trained models vs the majority baseline:** 4–5 wins out of 5 for every model under C, and for the forest and tree under A (with a positive CI). Logistic regression and the MLP under A lose to the majority baseline on Infra-D.

## 5. Figures (`figures/`)

- **(a) `a_macro_f1_per_fold_A_vs_C.png`:** macro-F1 per model under A (blue) and C (orange), one dot per held-out server, with a bar at the mean (seed 0). It shows how wide the fold spread is compared with the gap between means, and marks Infra-D for the MLP.
- **(b) `b_macro_f1_vs_cost.png`:** LOSO macro-F1 (mean ± fold std) against single-sample inference time and against model size, both on log scales. Circles are A, triangles C.
  - The forest (about 15 ms per prediction, about 2 MB) is 6–20× slower and 20–700× larger than the other models, with a macro-F1 in the same range.
  - C's inference time assumes the per-server statistics were already computed.
- **(c) `c_confusion_mlp_C_forest_A.png`:** confusion matrices summed over the 5 LOSO folds (count and row %), for MLP under C and forest under A.
  - Memory is the weakest class in both: recall 53% and 55%. 36–39% of memory runs are predicted as CPU.
  - The forest under A sends 23% of CPU runs to disk; the MLP under C sends 8%.

## 6. Where the evidence is weak

1. **Five servers is the hard limit.** No paired comparison can reach p < 0.05 with the exact sign-flip test, so every "better" in this project is descriptive. The t-intervals depend on a normality assumption that can't be checked with n = 5.
2. **The headline C gain depends heavily on one server.** For the MLP, Infra-D contributes +0.50–0.55 of macro-F1; without it, the seed-averaged mean gain over the other 4 folds is +0.106 with one negative fold.
3. **C is not a drop-in improvement.** It needs an unlabeled batch from the new server, at least about 30 runs in these experiments, and that batch must have a roughly representative class mix. Single-class batches push every model to or below its no-normalization score in at least one case.
4. **Seed sensitivity is small on average but large on specific folds** (forest on Infra-D: 0.24–0.64). The seed also changes which hyperparameters are selected. Single-seed per-fold numbers in v1 and v2 should be read with that in mind.
5. **Not tested:** calibration batches with mixed but skewed class proportions; other values of k between 10 and 30; more seeds for logistic regression and the tree (logistic regression with lbfgs is deterministic; the tree's seed only breaks ties); and leave-config-out under the v3 analyses.
6. **The most consistent model-vs-model result** (forest > MLP under A, seed-averaged, 5/5) still rests on 5 folds and is not significant under the sign-flip test.
