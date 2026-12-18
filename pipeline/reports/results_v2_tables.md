
### Check: LCO v2 reproduces v1 (same inner CV, same seeds)

| norm | model | max_abs_diff_macro_f1 |
|---|---|---|
| A | majority | 0.000 |
| A | logreg | 0.000 |
| A | tree | 0.000 |
| A | forest | 0.000 |
| A | mlp | 0.000 |
| B | majority | 0.000 |
| B | logreg | 0.000 |
| B | tree | 0.000 |
| B | forest | 0.000 |
| B | mlp | 0.000 |

### Task 1: inner-CV vs outer-test macro-F1 under LOSO (mean over 5 folds)

| norm | model | version | inner_cv | inner_macro_f1 | test_macro_f1 | gap_inner_minus_test | test_std |
|---|---|---|---|---|---|---|---|
| A | majority | v1 | config-grouped | 0.246 | 0.248 | -0.001 | 0.021 |
| A | majority | v2 | server-LOSO | 0.248 | 0.248 | 0.000 | 0.021 |
| A | logreg | v1 | config-grouped | 0.694 | 0.460 | 0.234 | 0.237 |
| A | logreg | v2 | server-LOSO | 0.482 | 0.452 | 0.029 | 0.233 |
| A | tree | v1 | config-grouped | 0.744 | 0.541 | 0.203 | 0.246 |
| A | tree | v2 | server-LOSO | 0.641 | 0.543 | 0.099 | 0.201 |
| A | forest | v1 | config-grouped | 0.745 | 0.656 | 0.089 | 0.117 |
| A | forest | v2 | server-LOSO | 0.642 | 0.570 | 0.072 | 0.197 |
| A | mlp | v1 | config-grouped | 0.719 | 0.415 | 0.304 | 0.219 |
| A | mlp | v2 | server-LOSO | 0.451 | 0.458 | -0.007 | 0.188 |
| B | majority | v1 | config-grouped | 0.246 | 0.248 | -0.001 | 0.021 |
| B | majority | v2 | server-LOSO | 0.248 | 0.248 | 0.000 | 0.021 |
| B | logreg | v1 | config-grouped | 0.731 | 0.521 | 0.209 | 0.120 |
| B | logreg | v2 | server-LOSO | 0.473 | 0.434 | 0.039 | 0.246 |
| B | tree | v1 | config-grouped | 0.747 | 0.251 | 0.496 | 0.195 |
| B | tree | v2 | server-LOSO | 0.371 | 0.317 | 0.054 | 0.201 |
| B | forest | v1 | config-grouped | 0.787 | 0.425 | 0.362 | 0.229 |
| B | forest | v2 | server-LOSO | 0.432 | 0.439 | -0.006 | 0.268 |
| B | mlp | v1 | config-grouped | 0.758 | 0.403 | 0.355 | 0.162 |
| B | mlp | v2 | server-LOSO | 0.432 | 0.414 | 0.019 | 0.158 |
| C | majority | v2 | server-LOSO | 0.248 | 0.248 | 0.000 | 0.021 |
| C | logreg | v2 | server-LOSO | 0.651 | 0.636 | 0.015 | 0.092 |
| C | tree | v2 | server-LOSO | 0.529 | 0.573 | -0.044 | 0.186 |
| C | forest | v2 | server-LOSO | 0.620 | 0.612 | 0.008 | 0.241 |
| C | mlp | v2 | server-LOSO | 0.637 | 0.667 | -0.029 | 0.064 |

### Task 1: per-fold inner vs test, LOSO norm A, v2

| held_out | diag_logreg_no_mem:inner_cv_macro_f1 | diag_logreg_no_mem:macro_f1 | forest:inner_cv_macro_f1 | forest:macro_f1 | logreg:inner_cv_macro_f1 | logreg:macro_f1 | majority:inner_cv_macro_f1 | majority:macro_f1 | mlp:inner_cv_macro_f1 | mlp:macro_f1 | tree:inner_cv_macro_f1 | tree:macro_f1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Infra-A | 0.375 | 0.764 | 0.694 | 0.718 | 0.430 | 0.509 | 0.249 | 0.242 | 0.384 | 0.647 | 0.651 | 0.821 |
| Infra-B | 0.442 | 0.709 | 0.555 | 0.748 | 0.469 | 0.710 | 0.249 | 0.244 | 0.434 | 0.464 | 0.596 | 0.498 |
| Infra-C | 0.481 | 0.354 | 0.679 | 0.666 | 0.511 | 0.319 | 0.249 | 0.242 | 0.436 | 0.549 | 0.625 | 0.663 |
| Infra-D | 0.531 | 0.242 | 0.579 | 0.330 | 0.505 | 0.124 | 0.239 | 0.283 | 0.524 | 0.148 | 0.663 | 0.415 |
| Infra-E | 0.502 | 0.529 | 0.701 | 0.385 | 0.494 | 0.599 | 0.253 | 0.227 | 0.477 | 0.482 | 0.671 | 0.316 |

### Main table: macro_f1, mean ± std over 5 folds (unweighted models)

| model | LOSO_A_v1 | LOSO_A_v2 | Δ A v2−v1 | LOSO_C_v2 (transductive) | Δ C−A (v2) | LOSO_B_v2 (ref only) | LCO_A | LCO_B |
|---|---|---|---|---|---|---|---|---|
| majority | 0.248 ± 0.021 | 0.248 ± 0.021 | +0.000 (within noise) | 0.248 ± 0.021 | +0.000 (within noise) | 0.248 ± 0.021 | 0.246 ± 0.008 | 0.246 ± 0.008 |
| logreg | 0.460 ± 0.237 | 0.452 ± 0.233 | -0.008 (within noise) | 0.636 ± 0.092 | +0.184 (within noise) | 0.434 ± 0.246 | 0.692 ± 0.159 | 0.713 ± 0.132 |
| tree | 0.541 ± 0.246 | 0.543 ± 0.201 | +0.001 (within noise) | 0.573 ± 0.186 | +0.030 (within noise) | 0.317 ± 0.201 | 0.731 ± 0.119 | 0.737 ± 0.145 |
| forest | 0.656 ± 0.117 | 0.570 ± 0.197 | -0.086 (within noise) | 0.612 ± 0.241 | +0.043 (within noise) | 0.439 ± 0.268 | 0.753 ± 0.113 | 0.758 ± 0.148 |
| mlp | 0.415 ± 0.219 | 0.458 ± 0.188 | +0.043 (within noise) | 0.667 ± 0.064 | +0.209 | 0.414 ± 0.158 | 0.713 ± 0.104 | 0.748 ± 0.087 |

### Main table: balanced_acc, mean ± std over 5 folds (unweighted models)

| model | LOSO_A_v1 | LOSO_A_v2 | Δ A v2−v1 | LOSO_C_v2 (transductive) | Δ C−A (v2) | LOSO_B_v2 (ref only) | LCO_A | LCO_B |
|---|---|---|---|---|---|---|---|---|
| majority | 0.333 ± 0.000 | 0.333 ± 0.000 | +0.000 | 0.333 ± 0.000 | +0.000 | 0.333 ± 0.000 | 0.333 ± 0.000 | 0.333 ± 0.000 |
| logreg | 0.512 ± 0.217 | 0.493 ± 0.192 | -0.019 (within noise) | 0.658 ± 0.074 | +0.166 (within noise) | 0.490 ± 0.218 | 0.691 ± 0.133 | 0.711 ± 0.119 |
| tree | 0.569 ± 0.210 | 0.577 ± 0.153 | +0.008 (within noise) | 0.593 ± 0.156 | +0.017 (within noise) | 0.411 ± 0.240 | 0.727 ± 0.105 | 0.736 ± 0.160 |
| forest | 0.703 ± 0.067 | 0.620 ± 0.146 | -0.082 (within noise) | 0.670 ± 0.110 | +0.050 (within noise) | 0.525 ± 0.168 | 0.745 ± 0.095 | 0.760 ± 0.136 |
| mlp | 0.461 ± 0.155 | 0.526 ± 0.122 | +0.066 (within noise) | 0.706 ± 0.079 | +0.180 | 0.456 ± 0.091 | 0.715 ± 0.118 | 0.756 ± 0.081 |

### Task 3: class_weight='balanced' vs unweighted (same per-fold hyperparameters)

| split | norm | model | macro_f1 unw → bal | Δ macro_f1 | bal_acc unw → bal | Δ bal_acc | rec_cpu unw → bal | Δ rec_cpu | rec_memory unw → bal | Δ rec_memory | rec_disk unw → bal | Δ rec_disk |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| loso | A | logreg | 0.452 → 0.464 | +0.011 (within noise) | 0.493 → 0.542 | +0.049 (within noise) | 0.668 → 0.359 | -0.309 (within noise) | 0.253 → 0.576 | +0.323 | 0.557 → 0.691 | +0.134 (within noise) |
| loso | A | tree | 0.543 → 0.691 | +0.149 (within noise) | 0.577 → 0.686 | +0.109 (within noise) | 0.758 → 0.907 | +0.148 (within noise) | 0.372 → 0.434 | +0.061 (within noise) | 0.600 → 0.717 | +0.117 (within noise) |
| loso | A | forest | 0.570 → 0.647 | +0.077 (within noise) | 0.620 → 0.659 | +0.039 (within noise) | 0.554 → 0.669 | +0.114 (within noise) | 0.564 → 0.492 | -0.073 (within noise) | 0.743 → 0.817 | +0.074 (within noise) |
| loso | B | logreg | 0.434 → 0.393 | -0.042 (within noise) | 0.490 → 0.487 | -0.003 (within noise) | 0.553 → 0.397 | -0.156 (within noise) | 0.525 → 0.696 | +0.171 (within noise) | 0.393 → 0.368 | -0.025 (within noise) |
| loso | B | tree | 0.317 → 0.289 | -0.027 (within noise) | 0.411 → 0.375 | -0.035 (within noise) | 0.339 → 0.400 | +0.061 (within noise) | 0.330 → 0.243 | -0.087 (within noise) | 0.563 → 0.483 | -0.080 (within noise) |
| loso | B | forest | 0.439 → 0.487 | +0.048 (within noise) | 0.525 → 0.572 | +0.047 (within noise) | 0.492 → 0.467 | -0.025 (within noise) | 0.166 → 0.345 | +0.179 (within noise) | 0.916 → 0.903 | -0.013 (within noise) |
| loso | C | logreg | 0.636 → 0.614 | -0.022 (within noise) | 0.658 → 0.654 | -0.005 (within noise) | 0.877 → 0.642 | -0.235 | 0.248 → 0.456 | +0.209 | 0.851 → 0.863 | +0.012 (within noise) |
| loso | C | tree | 0.573 → 0.549 | -0.024 (within noise) | 0.593 → 0.560 | -0.034 (within noise) | 0.828 → 0.615 | -0.213 (within noise) | 0.133 → 0.390 | +0.257 | 0.819 → 0.674 | -0.145 (within noise) |
| loso | C | forest | 0.612 → 0.615 | +0.003 (within noise) | 0.670 → 0.672 | +0.002 (within noise) | 0.653 → 0.649 | -0.004 (within noise) | 0.375 → 0.387 | +0.012 (within noise) | 0.981 → 0.979 | -0.002 (within noise) |
| lco | A | logreg | 0.692 → 0.638 | -0.053 (within noise) | 0.691 → 0.658 | -0.033 (within noise) | 0.911 → 0.668 | -0.243 | 0.249 → 0.389 | +0.141 (within noise) | 0.914 → 0.918 | +0.004 (within noise) |
| lco | A | tree | 0.731 → 0.693 | -0.038 (within noise) | 0.727 → 0.708 | -0.019 (within noise) | 0.851 → 0.785 | -0.066 (within noise) | 0.418 → 0.426 | +0.008 (within noise) | 0.912 → 0.914 | +0.002 (within noise) |
| lco | A | forest | 0.753 → 0.761 | +0.008 (within noise) | 0.745 → 0.759 | +0.014 (within noise) | 0.903 → 0.897 | -0.006 (within noise) | 0.408 → 0.455 | +0.047 (within noise) | 0.924 → 0.924 | +0.000 (within noise) |
| lco | B | logreg | 0.713 → 0.649 | -0.064 (within noise) | 0.711 → 0.666 | -0.045 (within noise) | 0.905 → 0.671 | -0.235 | 0.338 → 0.448 | +0.110 (within noise) | 0.889 → 0.878 | -0.012 (within noise) |
| lco | B | tree | 0.737 → 0.727 | -0.010 (within noise) | 0.736 → 0.735 | -0.000 (within noise) | 0.836 → 0.813 | -0.023 (within noise) | 0.540 → 0.521 | -0.019 (within noise) | 0.831 → 0.872 | +0.041 (within noise) |
| lco | B | forest | 0.758 → 0.751 | -0.007 (within noise) | 0.760 → 0.761 | +0.001 (within noise) | 0.906 → 0.878 | -0.028 (within noise) | 0.448 → 0.478 | +0.030 (within noise) | 0.925 → 0.925 | +0.000 (within noise) |

### Task 3: memory recall per fold, LOSO norm A, unweighted vs balanced

| held_out | forest:balanced | forest:none | logreg:balanced | logreg:none | tree:balanced | tree:none |
|---|---|---|---|---|---|---|
| Infra-A | 0.420 | 0.400 | 0.347 | 0.000 | 0.540 | 0.540 |
| Infra-B | 0.568 | 0.561 | 1.000 | 0.367 | 0.583 | 0.583 |
| Infra-C | 0.407 | 0.153 | 0.433 | 0.000 | 0.400 | 0.093 |
| Infra-D | 0.283 | 0.933 | 0.500 | 0.500 | 0.292 | 0.292 |
| Infra-E | 0.780 | 0.773 | 0.600 | 0.400 | 0.353 | 0.353 |

### Per-class recall, mean ± std over folds (unweighted)

| split | norm | model | rec_cpu | rec_memory | rec_disk |
|---|---|---|---|---|---|
| loso | A | majority | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| loso | A | logreg | 0.668 ± 0.426 | 0.253 ± 0.236 | 0.557 ± 0.398 |
| loso | A | tree | 0.758 ± 0.428 | 0.372 ± 0.198 | 0.600 ± 0.464 |
| loso | A | forest | 0.554 ± 0.417 | 0.564 ± 0.307 | 0.743 ± 0.424 |
| loso | A | mlp | 0.501 ± 0.431 | 0.591 ± 0.287 | 0.487 ± 0.390 |
| loso | C | majority | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| loso | C | logreg | 0.877 ± 0.089 | 0.248 ± 0.172 | 0.851 ± 0.138 |
| loso | C | tree | 0.828 ± 0.180 | 0.133 ± 0.188 | 0.819 ± 0.192 |
| loso | C | forest | 0.653 ± 0.400 | 0.375 ± 0.090 | 0.981 ± 0.042 |
| loso | C | mlp | 0.713 ± 0.189 | 0.534 ± 0.147 | 0.871 ± 0.126 |
| loso | B | majority | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| loso | B | logreg | 0.553 ± 0.424 | 0.525 ± 0.388 | 0.393 ± 0.322 |
| loso | B | tree | 0.339 ± 0.466 | 0.330 ± 0.404 | 0.563 ± 0.477 |
| loso | B | forest | 0.492 ± 0.450 | 0.166 ± 0.200 | 0.916 ± 0.120 |
| loso | B | mlp | 0.604 ± 0.378 | 0.496 ± 0.298 | 0.267 ± 0.298 |
| lco | A | majority | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| lco | A | logreg | 0.911 ± 0.138 | 0.249 ± 0.336 | 0.914 ± 0.098 |
| lco | A | tree | 0.851 ± 0.142 | 0.418 ± 0.261 | 0.912 ± 0.162 |
| lco | A | forest | 0.903 ± 0.130 | 0.408 ± 0.258 | 0.924 ± 0.167 |
| lco | A | mlp | 0.850 ± 0.094 | 0.426 ± 0.326 | 0.867 ± 0.125 |
| lco | B | majority | 1.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| lco | B | logreg | 0.905 ± 0.126 | 0.338 ± 0.388 | 0.889 ± 0.155 |
| lco | B | tree | 0.836 ± 0.157 | 0.540 ± 0.341 | 0.831 ± 0.144 |
| lco | B | forest | 0.906 ± 0.148 | 0.448 ± 0.370 | 0.925 ± 0.165 |
| lco | B | mlp | 0.872 ± 0.047 | 0.518 ± 0.312 | 0.880 ± 0.070 |

### Per-fold LOSO macro_f1 (v2; A, C, B=ref; u = unweighted, b = balanced)

| held_out | fold_majority_acc | majority_A | majority_C | majority_B | logreg_A | logreg_A_bal | logreg_C | logreg_C_bal | logreg_B | logreg_B_bal | tree_A | tree_A_bal | tree_C | tree_C_bal | tree_B | tree_B_bal | forest_A | forest_A_bal | forest_C | forest_C_bal | forest_B | forest_B_bal | mlp_A | mlp_C | mlp_B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Infra-A | 0.571 | 0.242 | 0.242 | 0.242 | 0.509 | 0.717 | 0.687 | 0.692 | 0.636 | 0.613 | 0.821 | 0.821 | 0.750 | 0.750 | 0.345 | 0.345 | 0.718 | 0.726 | 0.812 | 0.832 | 0.658 | 0.717 | 0.647 | 0.739 | 0.588 |
| Infra-B | 0.577 | 0.244 | 0.244 | 0.244 | 0.710 | 0.422 | 0.587 | 0.647 | 0.608 | 0.443 | 0.498 | 0.775 | 0.744 | 0.744 | 0.276 | 0.263 | 0.748 | 0.770 | 0.757 | 0.804 | 0.231 | 0.336 | 0.464 | 0.587 | 0.521 |
| Infra-C | 0.571 | 0.242 | 0.242 | 0.242 | 0.319 | 0.702 | 0.774 | 0.712 | 0.309 | 0.473 | 0.663 | 0.742 | 0.533 | 0.709 | 0.525 | 0.363 | 0.666 | 0.766 | 0.667 | 0.642 | 0.503 | 0.523 | 0.549 | 0.724 | 0.361 |
| Infra-D | 0.739 | 0.283 | 0.283 | 0.283 | 0.124 | 0.093 | 0.558 | 0.500 | 0.061 | 0.111 | 0.415 | 0.415 | 0.298 | 0.228 | 0.000 | 0.000 | 0.330 | 0.375 | 0.201 | 0.192 | 0.093 | 0.280 | 0.148 | 0.651 | 0.178 |
| Infra-E | 0.516 | 0.227 | 0.227 | 0.227 | 0.599 | 0.385 | 0.574 | 0.515 | 0.557 | 0.324 | 0.316 | 0.704 | 0.541 | 0.313 | 0.437 | 0.476 | 0.385 | 0.598 | 0.624 | 0.603 | 0.709 | 0.578 | 0.482 | 0.633 | 0.421 |

### Per-fold LOSO balanced_acc (v2; A, C, B=ref; u = unweighted, b = balanced)

| held_out | fold_majority_acc | majority_A | majority_C | majority_B | logreg_A | logreg_A_bal | logreg_C | logreg_C_bal | logreg_B | logreg_B_bal | tree_A | tree_A_bal | tree_C | tree_C_bal | tree_B | tree_B_bal | forest_A | forest_A_bal | forest_C | forest_C_bal | forest_B | forest_B_bal | mlp_A | mlp_C | mlp_B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Infra-A | 0.571 | 0.333 | 0.333 | 0.333 | 0.520 | 0.709 | 0.673 | 0.680 | 0.596 | 0.582 | 0.796 | 0.796 | 0.733 | 0.733 | 0.563 | 0.566 | 0.706 | 0.713 | 0.789 | 0.799 | 0.654 | 0.696 | 0.621 | 0.726 | 0.573 |
| Infra-B | 0.577 | 0.333 | 0.333 | 0.333 | 0.705 | 0.636 | 0.602 | 0.667 | 0.668 | 0.551 | 0.544 | 0.779 | 0.716 | 0.716 | 0.415 | 0.410 | 0.774 | 0.790 | 0.732 | 0.772 | 0.383 | 0.451 | 0.619 | 0.615 | 0.485 |
| Infra-C | 0.571 | 0.333 | 0.333 | 0.333 | 0.373 | 0.664 | 0.763 | 0.754 | 0.367 | 0.473 | 0.663 | 0.712 | 0.598 | 0.686 | 0.593 | 0.400 | 0.644 | 0.720 | 0.679 | 0.659 | 0.509 | 0.536 | 0.579 | 0.780 | 0.403 |
| Infra-D | 0.739 | 0.333 | 0.333 | 0.333 | 0.233 | 0.167 | 0.681 | 0.665 | 0.167 | 0.333 | 0.430 | 0.430 | 0.343 | 0.264 | 0.000 | 0.000 | 0.390 | 0.381 | 0.497 | 0.492 | 0.344 | 0.500 | 0.333 | 0.779 | 0.333 |
| Infra-E | 0.516 | 0.333 | 0.333 | 0.333 | 0.633 | 0.532 | 0.573 | 0.502 | 0.653 | 0.494 | 0.451 | 0.712 | 0.577 | 0.400 | 0.482 | 0.501 | 0.589 | 0.691 | 0.653 | 0.638 | 0.732 | 0.676 | 0.480 | 0.630 | 0.485 |

### Per-fold LCO macro_f1 (v2)

| fold | fold_majority_acc | majority_A | majority_B | logreg_A | logreg_A_bal | logreg_B | logreg_B_bal | tree_A | tree_A_bal | tree_B | tree_B_bal | forest_A | forest_A_bal | forest_B | forest_B_bal | mlp_A | mlp_B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.625 | 0.256 | 0.256 | 0.599 | 0.558 | 0.635 | 0.585 | 0.622 | 0.622 | 0.619 | 0.734 | 0.631 | 0.641 | 0.626 | 0.619 | 0.603 | 0.609 |
| 1 | 0.601 | 0.250 | 0.250 | 0.877 | 0.765 | 0.856 | 0.743 | 0.916 | 0.733 | 0.939 | 0.826 | 0.908 | 0.922 | 0.980 | 0.927 | 0.866 | 0.808 |
| 2 | 0.548 | 0.236 | 0.236 | 0.534 | 0.502 | 0.570 | 0.580 | 0.638 | 0.682 | 0.575 | 0.586 | 0.660 | 0.657 | 0.620 | 0.652 | 0.634 | 0.724 |
| 3 | 0.562 | 0.240 | 0.240 | 0.600 | 0.637 | 0.653 | 0.581 | 0.766 | 0.732 | 0.768 | 0.793 | 0.812 | 0.853 | 0.801 | 0.862 | 0.717 | 0.770 |
| 4 | 0.594 | 0.248 | 0.248 | 0.849 | 0.731 | 0.852 | 0.757 | 0.711 | 0.696 | 0.786 | 0.699 | 0.753 | 0.732 | 0.765 | 0.696 | 0.747 | 0.828 |

### Per-fold LCO balanced_acc (v2)

| fold | fold_majority_acc | majority_A | majority_B | logreg_A | logreg_A_bal | logreg_B | logreg_B_bal | tree_A | tree_A_bal | tree_B | tree_B_bal | forest_A | forest_A_bal | forest_B | forest_B_bal | mlp_A | mlp_B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.625 | 0.333 | 0.333 | 0.608 | 0.536 | 0.665 | 0.574 | 0.638 | 0.638 | 0.597 | 0.721 | 0.657 | 0.667 | 0.665 | 0.656 | 0.583 | 0.638 |
| 1 | 0.601 | 0.333 | 0.333 | 0.850 | 0.825 | 0.854 | 0.782 | 0.889 | 0.790 | 0.951 | 0.900 | 0.881 | 0.909 | 0.971 | 0.964 | 0.894 | 0.824 |
| 2 | 0.548 | 0.333 | 0.333 | 0.543 | 0.509 | 0.574 | 0.614 | 0.644 | 0.703 | 0.559 | 0.572 | 0.668 | 0.665 | 0.618 | 0.658 | 0.640 | 0.722 |
| 3 | 0.562 | 0.333 | 0.333 | 0.644 | 0.658 | 0.646 | 0.567 | 0.772 | 0.729 | 0.779 | 0.783 | 0.802 | 0.839 | 0.784 | 0.848 | 0.713 | 0.760 |
| 4 | 0.594 | 0.333 | 0.333 | 0.812 | 0.763 | 0.817 | 0.791 | 0.693 | 0.680 | 0.795 | 0.701 | 0.718 | 0.715 | 0.761 | 0.677 | 0.742 | 0.839 |

### Cost metrics, LOSO v2 (mean over 5 folds)

| norm | model | class_weight | train_time_s | search_time_s | size_kb | param_count | node_count | infer_ms_pipeline | infer_ms_model_only |
|---|---|---|---|---|---|---|---|---|---|
| A | forest | balanced | 2.199 |  | 2115.213 |  | 23318.800 | 14.696 | 13.797 |
| A | forest | none | 3.137 | 12.401 | 1937.482 |  | 21597.600 | 14.759 | 13.763 |
| A | logreg | balanced | 0.075 |  | 2.954 | 93.000 |  | 1.040 | 0.149 |
| A | logreg | none | 0.049 | 1.078 | 2.938 | 93.000 |  | 1.053 | 0.149 |
| A | majority | none | 0.003 | 0.580 | 0.906 |  |  | 0.637 | 0.017 |
| A | mlp | none | 4.783 | 24.594 | 89.679 | 2319.800 |  | 1.140 | 0.268 |
| A | tree | balanced | 0.056 |  | 3.046 |  | 16.600 | 0.772 | 0.129 |
| A | tree | none | 0.033 | 0.581 | 2.996 |  | 16.200 | 0.772 | 0.131 |
| B | forest | balanced | 1.858 |  | 2317.718 |  | 25243.600 | 16.063 | 13.813 |
| B | forest | none | 2.126 | 11.200 | 2231.680 |  | 24589.200 | 15.995 | 13.813 |
| B | logreg | balanced | 0.183 |  | 21.219 | 93.000 |  | 2.163 | 0.150 |
| B | logreg | none | 0.168 | 0.828 | 21.219 | 93.000 |  | 2.160 | 0.150 |
| B | majority | none | 0.032 | 0.100 | 19.162 |  |  | 1.776 | 0.014 |
| B | mlp | none | 3.324 | 17.550 | 143.616 | 3548.600 |  | 2.289 | 0.276 |
| B | tree | balanced | 0.091 |  | 23.411 |  | 40.600 | 1.929 | 0.129 |
| B | tree | none | 0.059 | 0.733 | 23.136 |  | 37.400 | 1.915 | 0.127 |
| C | forest | balanced | 1.466 |  | 2323.974 |  | 25266.400 | 16.034 | 13.967 |
| C | forest | none | 1.616 | 10.661 | 2118.758 |  | 23225.200 | 16.078 | 13.973 |
| C | logreg | balanced | 0.136 |  | 25.516 | 93.000 |  | 2.180 | 0.150 |
| C | logreg | none | 0.112 | 0.771 | 25.516 | 93.000 |  | 2.176 | 0.147 |
| C | majority | none | 0.029 | 0.099 | 23.459 |  |  | 1.793 | 0.014 |
| C | mlp | none | 3.413 | 17.385 | 129.438 | 2934.200 |  | 2.320 | 0.272 |
| C | tree | balanced | 0.091 |  | 26.298 |  | 24.200 | 1.921 | 0.134 |
| C | tree | none | 0.053 | 0.721 | 26.161 |  | 22.600 | 1.929 | 0.129 |

### Task 5 diagnostic: logreg (LOSO, norm A, v2 inner CV) with vs without memory_util_gb__* features

| held_out | macro_f1_with | balanced_acc_with | accuracy_with | rec_cpu_with | rec_memory_with | rec_disk_with | macro_f1_without_mem | balanced_acc_without_mem | accuracy_without_mem | rec_cpu_without_mem | rec_memory_without_mem | rec_disk_without_mem |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Infra-A | 0.509 | 0.520 | 0.731 | 1.000 | 0.000 | 0.560 | 0.764 | 0.756 | 0.849 | 0.897 | 0.387 | 0.983 |
| Infra-B | 0.710 | 0.705 | 0.797 | 0.843 | 0.367 | 0.903 | 0.709 | 0.704 | 0.796 | 0.842 | 0.367 | 0.903 |
| Infra-C | 0.319 | 0.373 | 0.606 | 1.000 | 0.000 | 0.120 | 0.354 | 0.394 | 0.624 | 1.000 | 0.000 | 0.183 |
| Infra-D | 0.124 | 0.233 | 0.104 | 0.000 | 0.500 | 0.200 | 0.242 | 0.235 | 0.522 | 0.706 | 0.000 | 0.000 |
| Infra-E | 0.599 | 0.633 | 0.644 | 0.498 | 0.400 | 1.000 | 0.529 | 0.583 | 0.555 | 0.315 | 0.433 | 1.000 |

Infra-D confusion, logreg (rows true, cols pred):

| true | cpu | memory | disk |
|---|---|---|---|
| cpu | 0 | 150 | 360 |
| memory | 0 | 60 | 60 |
| disk | 6 | 42 | 12 |

Infra-D confusion, diag_logreg_no_mem (rows true, cols pred):

| true | cpu | memory | disk |
|---|---|---|---|
| cpu | 360 | 0 | 150 |
| memory | 60 | 0 | 60 |
| disk | 60 | 0 | 0 |

### Confusion matrices, best non-transductive model on LOSO v2 (norm A): forest; and same model under C


norm A, all folds:

| true | cpu | memory | disk |
|---|---|---|---|
| cpu | 1642 | 502 | 646 |
| memory | 276 | 389 | 44 |
| disk | 84 | 62 | 1114 |

norm A, Infra-A:

| true | cpu | memory | disk |
|---|---|---|---|
| cpu | 468 | 0 | 132 |
| memory | 90 | 60 | 0 |
| disk | 19 | 0 | 281 |

norm A, Infra-B:

| true | cpu | memory | disk |
|---|---|---|---|
| cpu | 457 | 84 | 59 |
| memory | 59 | 78 | 2 |
| disk | 0 | 0 | 300 |

norm A, Infra-C:

| true | cpu | memory | disk |
|---|---|---|---|
| cpu | 597 | 3 | 0 |
| memory | 127 | 23 | 0 |
| disk | 65 | 0 | 235 |

norm A, Infra-D:

| true | cpu | memory | disk |
|---|---|---|---|
| cpu | 120 | 75 | 315 |
| memory | 0 | 112 | 8 |
| disk | 0 | 60 | 0 |

norm A, Infra-E:

| true | cpu | memory | disk |
|---|---|---|---|
| cpu | 0 | 340 | 140 |
| memory | 0 | 116 | 34 |
| disk | 0 | 2 | 298 |

norm C, all folds:

| true | cpu | memory | disk |
|---|---|---|---|
| cpu | 1893 | 412 | 485 |
| memory | 296 | 263 | 150 |
| disk | 28 | 0 | 1232 |

norm C, Infra-A:

| true | cpu | memory | disk |
|---|---|---|---|
| cpu | 580 | 20 | 0 |
| memory | 90 | 60 | 0 |
| disk | 0 | 0 | 300 |

norm C, Infra-B:

| true | cpu | memory | disk |
|---|---|---|---|
| cpu | 570 | 30 | 0 |
| memory | 92 | 47 | 0 |
| disk | 28 | 0 | 272 |

norm C, Infra-C:

| true | cpu | memory | disk |
|---|---|---|---|
| cpu | 474 | 28 | 98 |
| memory | 113 | 37 | 0 |
| disk | 0 | 0 | 300 |

norm C, Infra-D:

| true | cpu | memory | disk |
|---|---|---|---|
| cpu | 0 | 123 | 387 |
| memory | 0 | 59 | 61 |
| disk | 0 | 0 | 60 |

norm C, Infra-E:

| true | cpu | memory | disk |
|---|---|---|---|
| cpu | 269 | 211 | 0 |
| memory | 1 | 60 | 89 |
| disk | 0 | 0 | 300 |

### Selected hyperparameters, LOSO v2 (unweighted)

| model | norm | Infra-A | Infra-B | Infra-C | Infra-D | Infra-E |
|---|---|---|---|---|---|---|
| diag_logreg_no_mem | A | {'clf__C': 10.0} | {'clf__C': 0.01} | {'clf__C': 0.01} | {'clf__C': 0.01} | {'clf__C': 10.0} |
| forest | A | {'clf__max_depth': None, 'clf__max_features': 'sqrt'} | {'clf__max_depth': 10, 'clf__max_features': 'sqrt'} | {'clf__max_depth': 10, 'clf__max_features': 'sqrt'} | {'clf__max_depth': 10, 'clf__max_features': 0.5} | {'clf__max_depth': 10, 'clf__max_features': 0.5} |
| forest | B | {'clf__max_depth': None, 'clf__max_features': 'sqrt'} | {'clf__max_depth': None, 'clf__max_features': 0.5} | {'clf__max_depth': None, 'clf__max_features': 'sqrt'} | {'clf__max_depth': 10, 'clf__max_features': 'sqrt'} | {'clf__max_depth': 10, 'clf__max_features': 'sqrt'} |
| forest | C | {'clf__max_depth': 10, 'clf__max_features': 'sqrt'} | {'clf__max_depth': 10, 'clf__max_features': 'sqrt'} | {'clf__max_depth': 10, 'clf__max_features': 'sqrt'} | {'clf__max_depth': None, 'clf__max_features': 'sqrt'} | {'clf__max_depth': 10, 'clf__max_features': 'sqrt'} |
| logreg | A | {'clf__C': 0.01} | {'clf__C': 0.01} | {'clf__C': 0.01} | {'clf__C': 0.1} | {'clf__C': 0.1} |
| logreg | B | {'clf__C': 10.0} | {'clf__C': 0.1} | {'clf__C': 0.01} | {'clf__C': 10.0} | {'clf__C': 1.0} |
| logreg | C | {'clf__C': 0.1} | {'clf__C': 0.01} | {'clf__C': 1.0} | {'clf__C': 0.1} | {'clf__C': 10.0} |
| majority | A | {'norm__mode': 'none'} | {'norm__mode': 'none'} | {'norm__mode': 'none'} | {'norm__mode': 'none'} | {'norm__mode': 'none'} |
| majority | B | {'norm__mode': 'per_server'} | {'norm__mode': 'per_server'} | {'norm__mode': 'per_server'} | {'norm__mode': 'per_server'} | {'norm__mode': 'per_server'} |
| majority | C | {'norm__mode': 'self'} | {'norm__mode': 'self'} | {'norm__mode': 'self'} | {'norm__mode': 'self'} | {'norm__mode': 'self'} |
| mlp | A | {'clf__alpha': 0.0001, 'clf__hidden_layer_sizes': (32,)} | {'clf__alpha': 0.01, 'clf__hidden_layer_sizes': (64, 32)} | {'clf__alpha': 0.0001, 'clf__hidden_layer_sizes': (32,)} | {'clf__alpha': 0.0001, 'clf__hidden_layer_sizes': (32,)} | {'clf__alpha': 0.01, 'clf__hidden_layer_sizes': (64, 32)} |
| mlp | B | {'clf__alpha': 0.0001, 'clf__hidden_layer_sizes': (64, 32)} | {'clf__alpha': 0.0001, 'clf__hidden_layer_sizes': (64, 32)} | {'clf__alpha': 0.0001, 'clf__hidden_layer_sizes': (64, 32)} | {'clf__alpha': 0.0001, 'clf__hidden_layer_sizes': (32,)} | {'clf__alpha': 0.01, 'clf__hidden_layer_sizes': (64, 32)} |
| mlp | C | {'clf__alpha': 0.01, 'clf__hidden_layer_sizes': (32,)} | {'clf__alpha': 0.0001, 'clf__hidden_layer_sizes': (64, 32)} | {'clf__alpha': 0.0001, 'clf__hidden_layer_sizes': (64, 32)} | {'clf__alpha': 0.0001, 'clf__hidden_layer_sizes': (32,)} | {'clf__alpha': 0.0001, 'clf__hidden_layer_sizes': (64, 32)} |
| tree | A | {'clf__max_depth': 3, 'clf__min_samples_leaf': 5} | {'clf__max_depth': 3, 'clf__min_samples_leaf': 1} | {'clf__max_depth': 3, 'clf__min_samples_leaf': 5} | {'clf__max_depth': 3, 'clf__min_samples_leaf': 5} | {'clf__max_depth': 5, 'clf__min_samples_leaf': 5} |
| tree | B | {'clf__max_depth': None, 'clf__min_samples_leaf': 1} | {'clf__max_depth': 5, 'clf__min_samples_leaf': 1} | {'clf__max_depth': 3, 'clf__min_samples_leaf': 1} | {'clf__max_depth': 5, 'clf__min_samples_leaf': 1} | {'clf__max_depth': 3, 'clf__min_samples_leaf': 5} |
| tree | C | {'clf__max_depth': 3, 'clf__min_samples_leaf': 1} | {'clf__max_depth': 5, 'clf__min_samples_leaf': 1} | {'clf__max_depth': 3, 'clf__min_samples_leaf': 1} | {'clf__max_depth': 5, 'clf__min_samples_leaf': 1} | {'clf__max_depth': 5, 'clf__min_samples_leaf': 1} |

Convergence warnings in refits: 0