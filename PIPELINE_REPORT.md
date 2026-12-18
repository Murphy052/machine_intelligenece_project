# Feature pipeline and evaluation splits — report (ECE 6210, Group 8)

No models were trained in this step. All numbers come from `reports/*_output.txt`.

## What was built

| File | Purpose |
|---|---|
| `src/preprocess.py` | Re-derives the 1 s series from `raw_data/` with the authors' logic, minus all padding. Writes `data/processed/`, `data/processed/preprocess_log.csv`, `data/run_table.parquet` (+ `.csv`) |
| `src/features.py` | Builds `data/features.parquet`. Index = key `(infra, config, run)`; columns = 30 features only. `load_features()` returns `(X, keys)` |
| `src/splits.py` | `leave_one_server_out`, `leave_config_out`, `grouped_run_split` (all yield positional `train_idx, test_idx`) |
| `src/normalization.py` | `PerServerScaler`, fit on train only. Not applied anywhere by default |
| `tests/test_splits.py` | Split-invariant tests (13 pass) |
| `scripts/sanity_check_preprocess.py`, `scripts/pipeline_report.py` | Sanity check against the authors' output; durations, fold counts, scale analysis |

Rerun the whole pipeline in this order:
```
.venv/Scripts/python -I src/preprocess.py data/raw/raw_data data/processed
.venv/Scripts/python -I scripts/sanity_check_preprocess.py data/raw/preprocessed_data data/processed data/run_table.parquet
.venv/Scripts/python -I src/features.py data/processed data/run_table.parquet data/features.parquet
.venv/Scripts/python -m pytest -v
.venv/Scripts/python -I scripts/pipeline_report.py
```

## 1. Preprocessing (no padding)

- 4,770 raw files were processed. **4,759 are OK**, and 11 were skipped as empty (the Infra-B memory-1 runs 04, 07, 09, 13, 14, 18, 19, 21, 24, 28, 30). The output has 0 NaN cells.
- **Garbled rows dropped (logged):**
  - `Infra-C/disk-5` run 22: 6 rows dropped (raw lines 4704–4709, non-UTF-8 bytes and corrupted commas). Line 4704 is garbled only in `memory_usage_perce`, a column the pipeline doesn't use, but I counted it as garbled too.
  - **Not covered by your instruction:** `Infra-B/cpu-11` run 29, 1 row dropped. Raw line 590 has 236 fields instead of 139: two samples merged by a missing newline. Dropping it changes only seconds 189–190 of that run. Energy in second 189 becomes 71.5 J instead of the authors' 107.4 J, because that second's sum loses a sample. **Please confirm the drop is OK.**
- **Energy spikes > 2,000 J/s set to NaN and linearly interpolated within the run:** Infra-A 0, Infra-B 0, **Infra-C 200 rows (200 files)**, **Infra-D 5 rows (3 files)**, Infra-E 0.
  The authors' padded data showed 214 such rows only because their padding copied spikes into the padded tails.

**Sanity check against `preprocessed_data/`.** A run had no padding in the authors' output exactly when their length equals ours. That holds for 1,705 runs; the other 3,054 were padded by the authors.

| run (one random pick per server, no spike or garbled fix) | length (s) | max abs diff |
|---|---|---|
| Infra-A cpu-12 #29 | 300 | 1.42e-14 |
| Infra-B disk-8 #23 | 300 | 1.42e-14 |
| Infra-C disk-4 #12 | 300 | 7.11e-15 |
| Infra-D memory-2 #22 | 600 | 7.11e-15 |
| Infra-E memory-4 #15 | 270 | 1.42e-14 |

- **The values are not bit-identical.** The maximum relative difference is 3.4e-16, i.e. 1–2 ULP. It comes from the floating-point computation itself, probably a different pandas version (we use 3.1.1): our own CSVs read back with a difference of exactly 0.0.
- Across all 1,705 unpadded runs, every run is within 1e-9 except Infra-B cpu-11 #29 (the merged-line drop above).
- On 50 random padded runs, our series equals the first *n* rows of the authors' series to within 2.8e-14 (energy column excluded).

## 2. Run table and true durations

`data/run_table.parquet` has one row per run, 4,759 rows, unique key `(infra, config, run)`. Columns:
- `infra, config, run, class`. `class` is the config prefix and is used only as the label.
- `true_duration_s`: raw last timestamp minus first, no padding.
- `n_seconds`: rows in the 1 s series.
- Cleaning counters.

**Durations:** min 1.62 s, 1st percentile 6.5 s, 5th 27.6 s, median 299.7 s, 90th 600 s, max 3,180.7 s. The shortest 1 s series has 3 rows, so `std` is defined everywhere.

| threshold | runs below | by class |
|---|---|---|
| < 5 s | 32 | |
| **< 10 s** | **67** | memory 67 (all memory) |
| **< 30 s** | **258** | memory 169, disk 59, cpu 30 |
| < 60 s | 440 | memory 229, disk 151, cpu 60 |

The short runs come from whole configs, not random failures. 14 server×config combos are entirely under 60 s:
- memory-1 on all servers. Its median length is 3.3 s on B, 5.5 s on D, 11.7 s on A and 20.6 s on C.
- memory-4 on A–D (10.6 s on B, 18.2 s on D).
- disk-9 on A, B and C, about 32 s.
- disk-10 on A and B, about 25 s.
- cpu-14 on A and B, 23–48 s.
- 1 disk-10 run on E.

The runs under 10 s are memory-1 on D (30 of 30), B (19 of 19) and A (6), plus memory-4 on B (12).

**Proposed rule. Nothing has been dropped; I'm waiting for your decision.** Keep all 4,759 runs. Our features are per-run aggregates, so a run doesn't need to fill a 60 s window. Dropping by duration would be class-skewed: a 10 s cut removes only memory runs, including memory-1 from Infra-D and Infra-B entirely. A 30 s cut removes 258 runs and, with them, memory-1 from A–D, memory-4 from B and D, disk-10 from A and B, and cpu-14 from B. I suggest reporting a sensitivity check that excludes runs under 10 s.
The risk of keeping them is that short series have systematically different max and std, so "short-run shape" may act as a proxy for memory-1 and memory-4. The leave-config-out split exposes this, because those configs get held out.

## 3. Features

`data/features.parquet`: shape 4,759 × 30, 0 NaN. For each of the 10 per-second columns it has `__mean`, `__max` and `__std` (ddof=1).
The key `(infra, config, run)` is the parquet index, separate from the columns. The label is not in this file; it's in `run_table.parquet`.
There is no duration, config ID, run number, infra ID or timestamp among the features.

## 4–5. Splits and tests

- **(a) `leave_one_server_out`:** 5 folds, one per server.
- **(b) `leave_config_out(n_splits=5, seed=0)`:**
  - Configs are grouped by name across all servers and dealt to folds stratified by class: every test fold holds 4 CPU + 1 memory + 2 disk configs.
  - `n_splits=None` gives leave-one-config-out (35 folds).
  - Because Infra-D and Infra-E are missing configs, test-fold sizes vary between 930 and 960 runs.
- **(c) `grouped_run_split(test_size=0.2, n_repeats=5)`:** stratified random split by run key. Use it only as an upper bound.
- All splits group by run key, so they stay valid if we later move to multiple windows per run.

`pytest -v` gives **13 passed** in 9.6 s. For every fold of every split (including leave-one-config-out), the tests check:
- no shared index and no shared `(infra, config, run)` key between train and test,
- all 3 classes present in train,
- for the CV-style splits, every row tested exactly once.

Further tests check no infra overlap for (a), no config overlap for (b) and its 35-fold variant, the 4/1/2 stratification, and determinism. The full output is in `reports/pytest_output.txt`.

## 6. Class counts and majority-class baseline (predict the train majority on test)

**(a) Leave one server out**

| held out | train cpu/mem/disk | test cpu/mem/disk | majority acc |
|---|---|---|---|
| Infra-A | 2190 / 559 / 960 | 600 / 150 / 300 | 0.571 |
| Infra-B | 2190 / 570 / 960 | 600 / 139 / 300 | 0.578 |
| Infra-C | 2190 / 559 / 960 | 600 / 150 / 300 | 0.571 |
| Infra-D | 2280 / 589 / 1200 | 510 / 120 / 60 | **0.739** |
| Infra-E | 2310 / 559 / 960 | 480 / 150 / 300 | 0.516 |
| mean / pooled | | | 0.595 / 0.586 |

**(b) Leave config out (5 folds)**

| test configs | train cpu/mem/disk | test cpu/mem/disk | majority acc |
|---|---|---|---|
| cpu-1,6,7,13; disk-2,4; memory-5 | 2190 / 589 / 1020 | 600 / 120 / 240 | 0.625 |
| cpu-4,9,12,20; disk-6,10; memory-1 | 2220 / 570 / 1020 | 570 / 139 / 240 | 0.601 |
| cpu-2,15,16,18; disk-1,3; memory-2 | 2280 / 559 / 990 | 510 / 150 / 270 | 0.548 |
| cpu-10,11,14,19; disk-5,8; memory-3 | 2250 / 559 / 990 | 540 / 150 / 270 | 0.563 |
| cpu-3,5,8,17; disk-7,9; memory-4 | 2220 / 559 / 1020 | 570 / 150 / 240 | 0.594 |
| mean / pooled | | | 0.586 / 0.586 |

The train majority is always CPU. Raw accuracy rewards predicting CPU (0.59 overall, 0.74 on Infra-D), so the primary metric should be **macro-F1 or balanced accuracy**. Majority balanced accuracy is 1/3 on every fold where all three classes are in test, which is every fold here.

## 7. Server-dependent scale: yes, strongly

Share of variance explained (η²) by server vs. by class, per feature: **for 23 of 30 features the server explains more than the class.** Examples:
- `cpu_mean__mean`: η² 0.68 by server vs 0.01 by class. The per-server mean runs from 3.6% on B (128 threads) to 64.7% on E (4 threads).
- `cpu_frequency_ghz__max`: 0.86 vs 0.002.
- `energy__mean`: 0.71 vs 0.04 (12.8 J/s on E vs 113.6 J/s on B).
- `memory_util_gb__mean`: 0.55 vs 0.01 (2 GB on C vs 44 GB on D).

Only the disk read/write features (6) and `memory_util_gb__std` are more class-driven than server-driven.

So I implemented `PerServerScaler(method="standard"|"robust", unseen="error"|"global"|"self")` in `src/normalization.py`, fit on train rows only. It is **not applied by default**. A smoke test confirms that per-server train means come out ~0 and that `unseen="error"` raises on a held-out server.
The module docstring explains how to handle a held-out server in leave-one-server-out:
- `"global"`: use pooled train stats. No test information is used, but the scale shift remains.
- `"self"`: transductive. Use the held-out server's own unlabeled feature rows. This is valid only if deployment really has a calibration batch, and it leaks the test class mix indirectly. Report it separately.
- A hardware-spec alternative: divide CPU features by the known core count or RAM size.

## Problems and open decisions

1. **Short-run rule:** I propose keeping all runs, plus a sensitivity check excluding runs under 10 s. Your call.
2. **Infra-B cpu-11 run 29:** I dropped 1 merged malformed line, which you didn't explicitly authorize. Keep the drop?
3. **Normalization for the leave-one-server-out headline result:** none, `global`, `self`, or hardware-spec scaling? This choice will change the cross-server results the most.
4. **Leakage risk:** with 23 of 30 features dominated by the server, a pooled model can identify the server. Combined with each server's different class mix (Infra-D has 60 disk runs from 2 configs), this inflates (c), the upper-bound split, more than (a) or (b).
5. Our output agrees with the authors' to 1–2 ULP, not bit-for-bit, because of library version differences. It agrees exactly with itself on rerun.
6. `data/features.parquet` and `data/run_table.*` are small and not git-ignored, so they can be committed. `data/processed/` is ignored. The folder still isn't a git repo.
