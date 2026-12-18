
### Summary: macro-F1 mean ± std over folds (all 4,759 runs)

| model | loso_A | loso_B | lco_A | lco_B | grs_A | grs_B | train_s | size_KB | params | nodes | infer_ms_pipeline | infer_ms_model |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| majority | 0.248 ± 0.021 | 0.248 ± 0.021 | 0.246 ± 0.008 | 0.246 ± 0.008 | 0.246 ± 0.000 | 0.246 ± 0.000 | 0.006 | 0.906 |  |  | 0.660 | 0.013 |
| logreg | 0.460 ± 0.237 | 0.521 ± 0.120 | 0.692 ± 0.159 | 0.713 ± 0.132 | 0.793 ± 0.011 | 0.862 ± 0.011 | 0.215 | 2.923 | 93 |  | 1.085 | 0.158 |
| tree | 0.541 ± 0.246 | 0.251 ± 0.195 | 0.731 ± 0.119 | 0.737 ± 0.145 | 0.975 ± 0.014 | 0.912 ± 0.053 | 0.063 | 9.974 |  | 97 | 0.780 | 0.129 |
| forest | 0.656 ± 0.117 | 0.425 ± 0.229 | 0.753 ± 0.113 | 0.758 ± 0.148 | 0.987 ± 0.020 | 0.994 ± 0.004 | 2.176 | 2731.572 |  | 30838 | 15.582 | 15.009 |
| mlp | 0.415 ± 0.219 | 0.403 ± 0.162 | 0.713 ± 0.104 | 0.748 ± 0.087 | 0.938 ± 0.022 | 0.988 ± 0.006 | 5.461 | 72.192 | 1705 |  | 1.171 | 0.275 |

### Cost metrics, normalization B (LOSO mean over folds)

| model | train_time_s | size_kb | param_count | node_count | infer_ms_pipeline | infer_ms_model_only |
|---|---|---|---|---|---|---|
| majority | 0.037 | 19.146 |  |  | 1.838 | 0.018 |
| logreg | 0.127 | 21.203 | 93.000 |  | 2.228 | 0.156 |
| tree | 0.079 | 28.105 |  | 95.400 | 2.153 | 0.139 |
| forest | 1.704 | 2813.633 |  | 31361.200 | 17.162 | 14.715 |
| mlp | 3.728 | 107.122 | 2319.800 |  | 2.361 | 0.277 |

### Accuracy and balanced accuracy, mean over folds

| model | loso_A_acc | loso_A_bal | loso_B_acc | loso_B_bal | lco_A_acc | lco_A_bal | lco_B_acc | lco_B_bal | grs_A_acc | grs_A_bal | grs_B_acc | grs_B_bal |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| majority | 0.595 ± 0.084 | 0.333 ± 0.000 | 0.595 ± 0.084 | 0.333 ± 0.000 | 0.586 ± 0.031 | 0.333 ± 0.000 | 0.586 ± 0.031 | 0.333 ± 0.000 | 0.586 ± 0.000 | 0.333 ± 0.000 | 0.586 ± 0.000 | 0.333 ± 0.000 |
| logreg | 0.517 ± 0.302 | 0.512 ± 0.217 | 0.588 ± 0.117 | 0.572 ± 0.086 | 0.817 ± 0.108 | 0.691 ± 0.133 | 0.821 ± 0.095 | 0.711 ± 0.119 | 0.885 ± 0.006 | 0.765 ± 0.010 | 0.917 ± 0.007 | 0.831 ± 0.013 |
| tree | 0.638 ± 0.278 | 0.569 ± 0.210 | 0.320 ± 0.262 | 0.338 ± 0.215 | 0.809 ± 0.098 | 0.727 ± 0.105 | 0.796 ± 0.129 | 0.736 ± 0.160 | 0.982 ± 0.010 | 0.977 ± 0.010 | 0.941 ± 0.035 | 0.897 ± 0.063 |
| forest | 0.735 ± 0.135 | 0.703 ± 0.067 | 0.502 ± 0.283 | 0.524 ± 0.141 | 0.840 ± 0.084 | 0.745 ± 0.095 | 0.848 ± 0.112 | 0.760 ± 0.136 | 0.991 ± 0.013 | 0.982 ± 0.030 | 0.996 ± 0.003 | 0.992 ± 0.004 |
| mlp | 0.511 ± 0.229 | 0.461 ± 0.155 | 0.489 ± 0.199 | 0.449 ± 0.091 | 0.796 ± 0.072 | 0.715 ± 0.118 | 0.825 ± 0.036 | 0.756 ± 0.081 | 0.959 ± 0.012 | 0.923 ± 0.033 | 0.992 ± 0.004 | 0.987 ± 0.008 |

### Sensitivity: runs < 10 s excluded (4,692 runs) vs all runs, macro-F1

| model | loso_A_all | loso_A_ge10s | loso_B_all | loso_B_ge10s | lco_A_all | lco_A_ge10s | lco_B_all | lco_B_ge10s |
|---|---|---|---|---|---|---|---|---|
| majority | 0.248 ± 0.021 | 0.250 ± 0.024 | 0.248 ± 0.021 | 0.250 ± 0.024 | 0.246 ± 0.008 | 0.248 ± 0.010 | 0.246 ± 0.008 | 0.248 ± 0.010 |
| logreg | 0.460 ± 0.237 | 0.510 ± 0.175 | 0.521 ± 0.120 | 0.500 ± 0.156 | 0.692 ± 0.159 | 0.696 ± 0.148 | 0.713 ± 0.132 | 0.691 ± 0.124 |
| tree | 0.541 ± 0.246 | 0.506 ± 0.174 | 0.251 ± 0.195 | 0.244 ± 0.172 | 0.731 ± 0.119 | 0.663 ± 0.107 | 0.737 ± 0.145 | 0.672 ± 0.085 |
| forest | 0.656 ± 0.117 | 0.648 ± 0.069 | 0.425 ± 0.229 | 0.334 ± 0.153 | 0.753 ± 0.113 | 0.728 ± 0.105 | 0.758 ± 0.148 | 0.748 ± 0.120 |
| mlp | 0.415 ± 0.219 | 0.379 ± 0.188 | 0.403 ± 0.162 | 0.440 ± 0.210 | 0.713 ± 0.104 | 0.706 ± 0.101 | 0.748 ± 0.087 | 0.729 ± 0.066 |

### Per-fold leave-one-server-out, macro-F1 (A = none / B = per-server)

| held_out | fold_majority_acc | n_test | majority_A | majority_B | logreg_A | logreg_B | tree_A | tree_B | forest_A | forest_B | mlp_A | mlp_B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Infra-A | 0.571 | 1050 | 0.242 | 0.242 | 0.751 | 0.624 | 0.693 | 0.148 | 0.718 | 0.658 | 0.647 | 0.594 |
| Infra-B | 0.577 | 1039 | 0.244 | 0.244 | 0.366 | 0.608 | 0.635 | 0.276 | 0.775 | 0.292 | 0.478 | 0.521 |
| Infra-C | 0.571 | 1050 | 0.242 | 0.242 | 0.528 | 0.535 | 0.787 | 0.525 | 0.678 | 0.503 | 0.577 | 0.361 |
| Infra-D | 0.739 | 690 | 0.283 | 0.283 | 0.113 | 0.322 | 0.415 | 0.000 | 0.642 | 0.096 | 0.148 | 0.178 |
| Infra-E | 0.516 | 930 | 0.227 | 0.227 | 0.542 | 0.518 | 0.175 | 0.305 | 0.466 | 0.578 | 0.223 | 0.360 |

### Per-fold leave-one-server-out, accuracy / balanced accuracy, norm A


accuracy:

| held_out | majority | logreg | tree | forest | mlp |
|---|---|---|---|---|---|
| Infra-A | 0.571 | 0.834 | 0.695 | 0.770 | 0.727 |
| Infra-B | 0.577 | 0.368 | 0.669 | 0.834 | 0.658 |
| Infra-C | 0.571 | 0.735 | 0.874 | 0.813 | 0.615 |
| Infra-D | 0.739 | 0.080 | 0.788 | 0.758 | 0.174 |
| Infra-E | 0.516 | 0.567 | 0.162 | 0.500 | 0.378 |

balanced_acc:

| held_out | majority | logreg | tree | forest | mlp |
|---|---|---|---|---|---|
| Infra-A | 0.333 | 0.741 | 0.697 | 0.706 | 0.621 |
| Infra-B | 0.333 | 0.534 | 0.695 | 0.793 | 0.468 |
| Infra-C | 0.333 | 0.541 | 0.755 | 0.650 | 0.603 |
| Infra-D | 0.333 | 0.153 | 0.430 | 0.736 | 0.333 |
| Infra-E | 0.333 | 0.592 | 0.269 | 0.628 | 0.278 |

### Per-fold leave-one-server-out, per-class recall, norm A

| held_out | majority:cpu | majority:memory | majority:disk | logreg:cpu | logreg:memory | logreg:disk | tree:cpu | tree:memory | tree:disk | forest:cpu | forest:memory | forest:disk | mlp:cpu | mlp:memory | mlp:disk |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Infra-A | 1.000 | 0.000 | 0.000 | 0.888 | 0.380 | 0.953 | 0.613 | 0.540 | 0.937 | 0.780 | 0.400 | 0.937 | 0.875 | 0.387 | 0.600 |
| Infra-B | 1.000 | 0.000 | 0.000 | 0.032 | 0.669 | 0.900 | 0.533 | 0.561 | 0.990 | 0.815 | 0.568 | 0.997 | 0.945 | 0.129 | 0.330 |
| Infra-C | 1.000 | 0.000 | 0.000 | 0.952 | 0.000 | 0.670 | 0.978 | 0.367 | 0.920 | 0.990 | 0.187 | 0.773 | 0.610 | 0.533 | 0.667 |
| Infra-D | 1.000 | 0.000 | 0.000 | 0.000 | 0.458 | 0.000 | 0.998 | 0.292 | 0.000 | 0.800 | 0.508 | 0.900 | 0.000 | 1.000 | 0.000 |
| Infra-E | 1.000 | 0.000 | 0.000 | 0.335 | 0.440 | 1.000 | 0.000 | 0.607 | 0.200 | 0.100 | 0.787 | 0.997 | 0.688 | 0.147 | 0.000 |

### Per-fold leave-config-out, macro-F1

| fold | held_out | fold_majority_acc | majority_A | majority_B | logreg_A | logreg_B | tree_A | tree_B | forest_A | forest_B | mlp_A | mlp_B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | cpu-1,cpu-6,cpu-7,cpu-13,disk-2,disk-4,memory-5 | 0.625 | 0.256 | 0.256 | 0.599 | 0.635 | 0.622 | 0.619 | 0.631 | 0.626 | 0.603 | 0.609 |
| 1 | cpu-4,cpu-9,cpu-12,cpu-20,disk-6,disk-10,memory-1 | 0.601 | 0.250 | 0.250 | 0.877 | 0.856 | 0.916 | 0.939 | 0.908 | 0.980 | 0.866 | 0.808 |
| 2 | cpu-2,cpu-15,cpu-16,cpu-18,disk-1,disk-3,memory-2 | 0.548 | 0.236 | 0.236 | 0.534 | 0.570 | 0.638 | 0.575 | 0.660 | 0.620 | 0.634 | 0.724 |
| 3 | cpu-10,cpu-11,cpu-14,cpu-19,disk-5,disk-8,memory-3 | 0.562 | 0.240 | 0.240 | 0.600 | 0.653 | 0.766 | 0.768 | 0.812 | 0.801 | 0.717 | 0.770 |
| 4 | cpu-3,cpu-5,cpu-8,cpu-17,disk-7,disk-9,memory-4 | 0.594 | 0.248 | 0.248 | 0.849 | 0.852 | 0.711 | 0.786 | 0.753 | 0.765 | 0.747 | 0.828 |

### Best model on primary split (LOSO, mean macro-F1): forest / norm A


loso — summed over folds (rows = true, cols = predicted):

| true | cpu | memory | disk |
|---|---|---|---|
| cpu | 2007 | 447 | 336 |
| memory | 281 | 346 | 82 |
| disk | 87 | 8 | 1165 |

loso, held out Infra-A:

| true | cpu | memory | disk |
|---|---|---|---|
| cpu | 468.000 | 0.000 | 132.000 |
| memory | 90.000 | 60.000 | 0.000 |
| disk | 19.000 | 0.000 | 281.000 |

loso, held out Infra-B:

| true | cpu | memory | disk |
|---|---|---|---|
| cpu | 489.000 | 92.000 | 19.000 |
| memory | 59.000 | 79.000 | 1.000 |
| disk | 0.000 | 1.000 | 299.000 |

loso, held out Infra-C:

| true | cpu | memory | disk |
|---|---|---|---|
| cpu | 594.000 | 6.000 | 0.000 |
| memory | 122.000 | 28.000 | 0.000 |
| disk | 68.000 | 0.000 | 232.000 |

loso, held out Infra-D:

| true | cpu | memory | disk |
|---|---|---|---|
| cpu | 408.000 | 8.000 | 94.000 |
| memory | 9.000 | 61.000 | 50.000 |
| disk | 0.000 | 6.000 | 54.000 |

loso, held out Infra-E:

| true | cpu | memory | disk |
|---|---|---|---|
| cpu | 48.000 | 341.000 | 91.000 |
| memory | 1.000 | 118.000 | 31.000 |
| disk | 0.000 | 1.000 | 299.000 |

lco — summed over folds (rows = true, cols = predicted):

| true | cpu | memory | disk |
|---|---|---|---|
| cpu | 2534 | 244 | 12 |
| memory | 380 | 299 | 30 |
| disk | 88 | 3 | 1169 |

grs — summed over folds (rows = true, cols = predicted):

| true | cpu | memory | disk |
|---|---|---|---|
| cpu | 2786 | 2 | 2 |
| memory | 38 | 672 | 0 |
| disk | 0 | 0 | 1260 |

### Best hyperparameters chosen by inner CV (LOSO, all runs)

| model | norm | Infra-A | Infra-B | Infra-C | Infra-D | Infra-E |
|---|---|---|---|---|---|---|
| forest | A | {'clf__max_depth': None, 'clf__max_features': 'sqrt'} | {'clf__max_depth': 10, 'clf__max_features': 0.5} | {'clf__max_depth': None, 'clf__max_features': 'sqrt'} | {'clf__max_depth': None, 'clf__max_features': 'sqrt'} | {'clf__max_depth': None, 'clf__max_features': 'sqrt'} |
| forest | B | {'clf__max_depth': None, 'clf__max_features': 'sqrt'} | {'clf__max_depth': None, 'clf__max_features': 'sqrt'} | {'clf__max_depth': None, 'clf__max_features': 'sqrt'} | {'clf__max_depth': None, 'clf__max_features': 'sqrt'} | {'clf__max_depth': None, 'clf__max_features': 'sqrt'} |
| logreg | A | {'clf__C': 10.0} | {'clf__C': 10.0} | {'clf__C': 1.0} | {'clf__C': 1.0} | {'clf__C': 1.0} |
| logreg | B | {'clf__C': 0.1} | {'clf__C': 0.1} | {'clf__C': 1.0} | {'clf__C': 0.1} | {'clf__C': 10.0} |
| majority | A | {'norm__mode': 'none'} | {'norm__mode': 'none'} | {'norm__mode': 'none'} | {'norm__mode': 'none'} | {'norm__mode': 'none'} |
| majority | B | {'norm__mode': 'per_server'} | {'norm__mode': 'per_server'} | {'norm__mode': 'per_server'} | {'norm__mode': 'per_server'} | {'norm__mode': 'per_server'} |
| mlp | A | {'clf__alpha': 0.0001, 'clf__hidden_layer_sizes': (32,)} | {'clf__alpha': 0.01, 'clf__hidden_layer_sizes': (32,)} | {'clf__alpha': 0.01, 'clf__hidden_layer_sizes': (64, 32)} | {'clf__alpha': 0.0001, 'clf__hidden_layer_sizes': (32,)} | {'clf__alpha': 0.01, 'clf__hidden_layer_sizes': (32,)} |
| mlp | B | {'clf__alpha': 0.01, 'clf__hidden_layer_sizes': (32,)} | {'clf__alpha': 0.0001, 'clf__hidden_layer_sizes': (64, 32)} | {'clf__alpha': 0.0001, 'clf__hidden_layer_sizes': (64, 32)} | {'clf__alpha': 0.0001, 'clf__hidden_layer_sizes': (32,)} | {'clf__alpha': 0.0001, 'clf__hidden_layer_sizes': (32,)} |
| tree | A | {'clf__max_depth': None, 'clf__min_samples_leaf': 1} | {'clf__max_depth': None, 'clf__min_samples_leaf': 5} | {'clf__max_depth': None, 'clf__min_samples_leaf': 1} | {'clf__max_depth': 3, 'clf__min_samples_leaf': 1} | {'clf__max_depth': None, 'clf__min_samples_leaf': 1} |
| tree | B | {'clf__max_depth': 5, 'clf__min_samples_leaf': 1} | {'clf__max_depth': None, 'clf__min_samples_leaf': 1} | {'clf__max_depth': 10, 'clf__min_samples_leaf': 5} | {'clf__max_depth': None, 'clf__min_samples_leaf': 1} | {'clf__max_depth': None, 'clf__min_samples_leaf': 5} |

### Inner-CV macro-F1 (train-side estimate) vs outer test macro-F1, mean over folds

| split | norm | model | inner_cv_macro_f1 | macro_f1 |
|---|---|---|---|---|
| grs | A | forest | 0.748 | 0.987 |
| grs | A | logreg | 0.691 | 0.793 |
| grs | A | majority | 0.246 | 0.246 |
| grs | A | mlp | 0.722 | 0.938 |
| grs | A | tree | 0.737 | 0.975 |
| grs | B | forest | 0.791 | 0.994 |
| grs | B | logreg | 0.712 | 0.862 |
| grs | B | majority | 0.246 | 0.246 |
| grs | B | mlp | 0.752 | 0.988 |
| grs | B | tree | 0.746 | 0.912 |
| lco | A | forest | 0.695 | 0.753 |
| lco | A | logreg | 0.652 | 0.692 |
| lco | A | majority | 0.275 | 0.246 |
| lco | A | mlp | 0.683 | 0.713 |
| lco | A | tree | 0.682 | 0.731 |
| lco | B | forest | 0.739 | 0.758 |
| lco | B | logreg | 0.667 | 0.713 |
| lco | B | majority | 0.275 | 0.246 |
| lco | B | mlp | 0.706 | 0.748 |
| lco | B | tree | 0.681 | 0.737 |
| loso | A | forest | 0.745 | 0.656 |
| loso | A | logreg | 0.694 | 0.460 |
| loso | A | majority | 0.246 | 0.248 |
| loso | A | mlp | 0.719 | 0.415 |
| loso | A | tree | 0.744 | 0.541 |
| loso | B | forest | 0.787 | 0.425 |
| loso | B | logreg | 0.731 | 0.521 |
| loso | B | majority | 0.246 | 0.248 |
| loso | B | mlp | 0.758 | 0.403 |
| loso | B | tree | 0.747 | 0.251 |

Convergence warnings during refits: 0

### Feature importance, LOSO, mean over 5 folds (top 12)


tree, norm A:

| feature | mean | std |
|---|---|---|
| sda_write_count_during_interval__mean | 0.4414 | 0.0952 |
| sda_read_count_during_interval__mean | 0.1498 | 0.0470 |
| memory_util_gb__std | 0.0826 | 0.0363 |
| sda_write_count_during_interval__max | 0.0490 | 0.0406 |
| energy_util_during_interval_j__mean | 0.0430 | 0.0351 |
| cpu_std__mean | 0.0322 | 0.0353 |
| cpu_std__max | 0.0236 | 0.0321 |
| energy_util_during_interval_j__std | 0.0235 | 0.0196 |
| memory_util_gb__mean | 0.0182 | 0.0162 |
| sda_write_count_during_interval__std | 0.0182 | 0.0110 |
| cpu_median__max | 0.0165 | 0.0138 |
| cpu_frequency_ghz__mean | 0.0155 | 0.0136 |

forest, norm A:

| feature | mean | std |
|---|---|---|
| sda_write_count_during_interval__mean | 0.1459 | 0.0432 |
| sda_write_count_during_interval__std | 0.1162 | 0.0157 |
| sda_write_count_during_interval__max | 0.1015 | 0.0051 |
| sda_read_count_during_interval__mean | 0.0584 | 0.0079 |
| memory_util_gb__std | 0.0517 | 0.0138 |
| sda_read_count_during_interval__std | 0.0512 | 0.0104 |
| energy_util_during_interval_j__mean | 0.0384 | 0.0034 |
| sda_read_count_during_interval__max | 0.0370 | 0.0058 |
| cpu_std__mean | 0.0308 | 0.0046 |
| cpu_std__max | 0.0291 | 0.0041 |
| memory_util_gb__mean | 0.0269 | 0.0050 |
| cpu_max__max | 0.0267 | 0.0104 |

logreg_mean_abs_coef, norm A:

| feature | mean | std |
|---|---|---|
| memory_util_gb__max | 4.8247 | 3.9049 |
| memory_util_gb__mean | 4.5207 | 3.7080 |
| energy_util_during_interval_j__max | 4.0030 | 2.8501 |
| cpu_frequency_ghz__mean | 3.6997 | 1.6224 |
| energy_util_during_interval_j__std | 2.8183 | 2.8942 |
| cpu_max__max | 2.7487 | 1.5734 |
| cpu_frequency_ghz__max | 2.6864 | 1.9520 |
| cpu_max__mean | 2.5033 | 1.4881 |
| sda_write_count_during_interval__mean | 2.4253 | 1.2114 |
| energy_util_during_interval_j__mean | 2.3570 | 0.6363 |
| sda_read_count_during_interval__mean | 2.1521 | 1.4230 |
| cpu_median__mean | 1.9733 | 1.6331 |

tree, norm B:

| feature | mean | std |
|---|---|---|
| cpu_frequency_ghz__mean | 0.2077 | 0.1946 |
| sda_write_count_during_interval__mean | 0.1990 | 0.1945 |
| energy_util_during_interval_j__mean | 0.1110 | 0.0597 |
| sda_read_count_during_interval__std | 0.1045 | 0.0764 |
| sda_write_count_during_interval__std | 0.0905 | 0.1717 |
| memory_util_gb__mean | 0.0459 | 0.0307 |
| memory_util_gb__std | 0.0307 | 0.0519 |
| cpu_min__max | 0.0192 | 0.0253 |
| cpu_max__max | 0.0188 | 0.0301 |
| cpu_max__mean | 0.0179 | 0.0311 |
| energy_util_during_interval_j__max | 0.0175 | 0.0264 |
| cpu_min__mean | 0.0174 | 0.0315 |

forest, norm B:

| feature | mean | std |
|---|---|---|
| sda_write_count_during_interval__std | 0.1009 | 0.0092 |
| sda_write_count_during_interval__mean | 0.0997 | 0.0085 |
| cpu_frequency_ghz__mean | 0.0908 | 0.0184 |
| energy_util_during_interval_j__mean | 0.0794 | 0.0174 |
| sda_write_count_during_interval__max | 0.0764 | 0.0044 |
| sda_read_count_during_interval__std | 0.0551 | 0.0139 |
| sda_read_count_during_interval__mean | 0.0371 | 0.0032 |
| memory_util_gb__mean | 0.0368 | 0.0087 |
| sda_read_count_during_interval__max | 0.0355 | 0.0080 |
| memory_util_gb__std | 0.0319 | 0.0041 |
| memory_util_gb__max | 0.0300 | 0.0074 |
| cpu_min__max | 0.0266 | 0.0062 |

logreg_mean_abs_coef, norm B:

| feature | mean | std |
|---|---|---|
| energy_util_during_interval_j__mean | 2.4209 | 2.7864 |
| memory_util_gb__mean | 1.8274 | 1.5070 |
| memory_util_gb__max | 1.7661 | 1.7564 |
| sda_write_count_during_interval__mean | 1.4282 | 0.7459 |
| sda_write_count_during_interval__std | 1.2707 | 1.7518 |
| cpu_max__max | 1.1908 | 1.3699 |
| memory_util_gb__std | 1.0472 | 0.9438 |
| cpu_max__mean | 0.9823 | 1.0337 |
| cpu_median__mean | 0.7677 | 0.7264 |
| energy_util_during_interval_j__max | 0.7589 | 0.4453 |
| energy_util_during_interval_j__std | 0.7297 | 0.4074 |
| sda_write_count_during_interval__max | 0.7078 | 0.7158 |

logreg standardized coefficients per class (norm A, mean over folds, top 12 by max |coef|):

| feature | cpu | memory | disk |
|---|---|---|---|
| memory_util_gb__max | 7.229 | -5.382 | -1.847 |
| memory_util_gb__mean | -5.526 | 6.720 | -1.194 |
| cpu_frequency_ghz__mean | 3.134 | 2.415 | -5.550 |
| energy_util_during_interval_j__max | 0.265 | -5.389 | 5.124 |
| energy_util_during_interval_j__std | 0.857 | 3.238 | -4.095 |
| cpu_frequency_ghz__max | -2.279 | -1.750 | 4.030 |
| cpu_max__max | -0.063 | 3.934 | -3.872 |
| cpu_max__mean | 2.394 | 1.340 | -3.734 |
| sda_write_count_during_interval__mean | -2.105 | -1.533 | 3.638 |
| energy_util_during_interval_j__mean | 1.116 | 2.419 | -3.535 |
| sda_read_count_during_interval__mean | -0.704 | -2.524 | 3.228 |
| cpu_median__mean | -0.424 | -2.211 | 2.635 |

### Diagnostic: norm B under LOSO — feature location after scaling (train ~0 by construction)

| held_out | train_median_|mean_z| | test_median_|mean_z| | test_max_|mean_z| | test_median_std_z | worst_feature |
|---|---|---|---|---|---|
| Infra-A | 0.000 | 0.300 | 0.894 | 0.537 | cpu_max__max |
| Infra-B | 0.000 | 0.655 | 3.445 | 0.804 | sda_write_count_during_interval__std |
| Infra-C | 0.000 | 0.279 | 1.305 | 0.451 | cpu_std__max |
| Infra-D | 0.000 | 0.251 | 16.555 | 0.571 | memory_util_gb__mean |
| Infra-E | 0.000 | 0.796 | 3.967 | 0.989 | cpu_min__max |