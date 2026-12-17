# SWEAT dataset — inspection report (ECE 6210, Group 8)

Source: Zenodo record 20181490 (v1.0, CC-BY-4.0), single file `SWEAT.zip`, 328,762,402 B,
md5 `c8d3854ab7a8d9b03db5454607d21127` (verified after download). Extracted to `data/raw/` (git-ignored).
Numbers below come from `scripts/inspect_data.py`. Full output is in `reports/inspect_output.txt` and
`reports/followup_output.txt`; per-file tables are `reports/raw_files.csv` and `reports/preprocessed_files.csv`.

## 1. File layout

| Path | Contents | Size |
|---|---|---|
| `raw_data/Infra-{A..E}/<config>/<config>_data_NN.csv` | 4,770 CSVs as collected (irregular sampling, one column per CPU thread) | 2.23 GB |
| `preprocessed_data/` (same tree) | 4,759 CSVs, 1 s resampled, 10 features, **no timestamp column** | 213 MB |
| `scripts/preprocess_time_series.py` | the authors' raw → preprocessed script | |
| `README.md` | the authors' README (same text as the Zenodo page) | |

There is no metadata file. Everything is encoded in the path:
- **server** is the `Infra-X` directory (5 infrastructures),
- **configuration** is the directory name (`cpu-1..20`, `memory-1..5`, `disk-1..10`),
- **class** is the configuration prefix (`cpu` / `memory` / `disk`),
- **run** is `NN` in `_data_NN.csv` (01–30). The README says `_run_NN`, but the files are actually named `_data_NN`.

The file-name prefix always equals the directory name. There are no other files and no stray formats.

## 2. Schema

**Preprocessed** (all 4,759 files have exactly these 10 columns, all `float64`, 1 row = 1 s):

| Feature | Unit (per authors) | Derived from raw |
|---|---|---|
| cpu_mean / cpu_max / cpu_min / cpu_median | % | across per-thread `CpuN_usage` columns, then 1 s mean/max/min/median |
| cpu_std | % | across-thread std; the 1 s aggregate is the **max** |
| cpu_frequency_ghz | GHz | `cpu_frequency` MHz/1000, 1 s mean |
| memory_util_gb | GB | `memory_usage` KB/1024², 1 s mean |
| energy_util_during_interval_j | J per 1 s | `Energy_usage_during_time` µJ/1e6, 1 s sum |
| sda_write_count_during_interval | "ops" per 1 s | `write_rate_during_time`, 1 s sum |
| sda_read_count_during_interval | "ops" per 1 s | `read_rate_during_time`, 1 s sum |

**Raw:** `Timestamp` (Unix seconds, float), `CpuALL_usage`, `Cpu0..CpuK_usage`, `cpu_frequency`, `memory_usage`,
`Reads_on_sda`, `Writes_on_sda` (cumulative counters), `Energy_usage_during_time`, `memory_usage_perce`,
`write_rate_during_time`, `read_rate_during_time`, and `psys_energy_uj` on B/C/D only.
The column count differs by server: A 46, B 139, C 35, D 43 **or 51**, E 14.

**Sampling interval:** the raw data is irregular. Median Δt per server: A 0.169 s, B 0.319 s, C 0.171 s,
D 0.264 s, E 0.169 s (E ranges 0.126–0.439 s). Preprocessed data is on a regular 1 s grid. No raw timestamps go backwards.

## 3. Counts. **These differ from the expected 5,250 runs.**

The cause is that configurations are missing, not runs. Every configuration that exists has exactly 30 run files.

| | expected | raw files | usable raw (non-empty) | preprocessed |
|---|---|---|---|---|
| total | 5,250 | **4,770** | **4,759** | **4,759** |
| CPU | 3,000 | 2,790 | 2,790 | 2,790 |
| memory | 750 | 720 | 709 | 709 |
| disk | 1,500 | 1,260 | 1,260 | 1,260 |
| configurations (server × config) | 175 | 159 | | |

Runs per server × class (preprocessed):

| | CPU | disk | memory | total | configs |
|---|---|---|---|---|---|
| Infra-A | 600 | 300 | 150 | 1,050 | 35 |
| Infra-B | 600 | 300 | **139** | 1,039 | 35 |
| Infra-C | 600 | 300 | 150 | 1,050 | 35 |
| Infra-D | **510** | **60** | **120** | 690 | **23** |
| Infra-E | **480** | 300 | 150 | 930 | **31** |

- **Infra-D is missing 12 configs:** cpu-14, cpu-15, cpu-16, memory-5, and disk-2, 3, 4, 6, 7, 8, 9, 10. It has only **2 disk configs** (disk-1, disk-5).
- **Infra-E is missing 4 configs:** cpu-17, cpu-18, cpu-19, cpu-20.
- **Infra-B memory-1:** 11 of its 30 raw files (runs 04, 07, 09, 13, 14, 18, 19, 21, 24, 28, 30) contain only a header line (1,736 B, byte-identical), so the authors' script skipped them. Their header lists 24 CPU columns, but Infra-B has 128 (24 is Infra-C's count).
- The class ratio is 58.6% CPU / 14.9% memory / 26.5% disk overall. It is **very different on Infra-D**: only 60 disk runs, all from 2 configs.

## 4. Data quality

- **Missing values / inf / negatives (preprocessed):** 0 / 0 / 0. The authors already ffill/bfilled and interpolated.
- **Constant columns:** no feature is constant globally. 2,001 of 4,759 files have at least one column that is constant *within the run*:
  cpu_min 1,191 files (it sits at 0 on many-core servers), sda_read 878, cpu_frequency 454, cpu_median 435, cpu_max 414,
  cpu_mean 49, cpu_std 47. Almost none of these are on Infra-E (1 file).
- **Duplicated runs:** none. There are 0 identical preprocessed files and 0 identical value matrices. Only the 11 empty raw files are byte-identical.
  6 distinct row vectors appear in more than one run (13 rows in total), which is negligible. Inside runs, 208 files have repeated rows (47,363 rows in total),
  mostly from forward-fill and constant segments.
- **Corrupted raw file:** `raw_data/Infra-C/disk-5/disk-5_data_22.csv` has 5 rows (index 4703–4707 of 8,367) with
  garbled non-UTF-8 bytes in `Timestamp`. Reading it with plain `pd.read_csv` fails with `UnicodeDecodeError`.
- **Energy outliers:** 214 rows in 203 files have energy above 2,000 J/s. 209 of those rows are on Infra-C, with values around **196,650 J in a single second**
  (normal values are 8–150 J/s). This looks like a counter-wraparound artifact and will dominate any energy statistics.
  Infra-D has 5 rows at about 2,050 J.
- **Infra-D hardware is mixed:** cpu-2/3/4 (90 runs, recorded 2025-10-17/18) have 40 CPU columns. All other Infra-D runs have 32.
  The README lists 64 threads for Infra-D.
- **Units for the disk counters are unconfirmed:** values reach 310,861 "ops"/s, which looks more like sectors or bytes than operations. I have not verified this.

## 5. Run lengths (preprocessed rows = seconds). **The lengths are not all the same.**

min 60, median 300, mean 402.8, max 3,240, with 76 distinct lengths. Most runs are 5-minute stress-ng runs (300 s).

| class | min | median | max |
|---|---|---|---|
| CPU | 60 | 300 | 1,440 |
| disk | 60 | 360 | 1,980 |
| memory | 60 | 300 | 3,240 |

Length depends heavily on config and server. For example, Infra-D disk runs have a median of 1,815 s, while memory runs on A/B reach about 3,200 s.

**Synthetic padding in `preprocessed_data/`:** the authors' script pads every run up to a 60 s window grid using
"last value + Gaussian noise (3–7% of the run's std)":
- **440 raw runs are shorter than 60 s**, so their preprocessed files are entirely padded up to 60 rows. These runs come from a few configs:
  memory-1 and memory-4 on all 5 servers, disk-9 on A/B/C, disk-10 on A/B, cpu-14 on A/B, and 1 disk-10 run on E.
- 3,054 of 4,759 files contain padded rows. In total, **148,586 of 1,917,120 rows (7.8%) are synthetic.**

## 6. Basic stats per class (preprocessed, all rows)

| feature | CPU min / mean / max | memory min / mean / max | disk min / mean / max |
|---|---|---|---|
| cpu_mean % | 0.01 / 26.7 / 95.0 | 0.05 / 30.2 / 87.4 | 0.04 / 26.3 / 90.2 |
| cpu_max % | 0.05 / 39.4 / 95.0 | 0.15 / 42.2 / 87.8 | 0.16 / 30.2 / 91.1 |
| cpu_min % | 0.00 / 20.7 / 95.0 | 0.01 / 26.4 / 87.2 | 0.02 / 22.8 / 89.8 |
| cpu_std % | 0.00 / 4.32 / 28.6 | 0.01 / 3.12 / 13.8 | 0.005 / 2.36 / 19.0 |
| cpu_median % | 0.01 / 26.3 / 95.0 | 0.03 / 29.7 / 87.4 | 0.03 / 26.3 / 90.7 |
| cpu_frequency_ghz | 0.80 / 2.53 / 3.73 | 0.94 / 2.38 / 3.72 | 0.84 / 2.14 / 3.73 |
| memory_util_gb | 1.26 / 11.3 / 88.7 | 0.76 / 8.68 / 70.7 | 0.91 / 17.4 / 92.0 |
| energy J/s | 0 / 72.5 / 196,739 | 0 / 77.7 / 196,682 | 0 / 55.5 / 196,651 |
| sda_write /s | 0 / 3.67 / 22,535 | 0 / 18.4 / 43,282 | 0 / 12,663 / 310,861 |
| sda_read /s | 0 / 0.18 / 1,846 | 0 / 24.8 / 29,045 | 0 / 10,592 / 114,160 |

Pooled CPU statistics hide a strong server effect. For example, mean cpu_mean for the CPU class is 3.6% on Infra-B (128 threads)
but 69.9% on Infra-E (4 threads), and memory_util_gb is about 2 GB on A/C but about 38–79 GB on D. See `reports/means_per_infra_class.csv`.
Disk I/O is the clearest single class signal, with one exception: Infra-D disk runs have almost no reads (0.01/s).

## 7. Risks for later stages (leakage and confounds)

1. **The label is in the path.** Class and config come from the directory and file name. Derive `y` from the path, but never let the path, config ID,
   or anything derived from them (for example the config number) become a feature.
2. **Run IDs are not unique.** `_data_01..30` repeats in every config and on every server. The unique run key is `(infra, config, run)`.
   A split on `run` alone would be meaningless.
3. **Windows from the same run must stay together.** The authors use 60 s windows with stride 30, so neighbouring windows share 50% of their rows.
   Splitting windows randomly leaks whole runs. Split by run at minimum.
4. **Config-level leakage.** The 30 runs of a config are near-replicates, so a run-level split still lets the model memorise each config's signature.
   To measure real generalisation, use leave-config-out (grouped by config) and/or leave-server-out splits. The paper's cross-infrastructure setting is the second.
5. **Time confound.** Within each server, the 30 runs of a config are back-to-back (about 60 s apart), and configs never interleave.
   Collection dates also differ (E: Mar–Jun 2025; A/B/C: Oct–Nov 2025; D: Oct 2025–Apr 2026). Raw timestamps, and any slowly drifting
   signal (memory baseline, thermals), correlate with config and therefore with the label. Never use timestamps as features.
6. **Padding artifact correlated with class.** Synthetic noise-padded tails (7.8% of rows, and most of the content of the 440 fully padded runs) come from a few configs,
   2 of the 5 memory configs among them. A model could learn "flat noisy tail ⇒ memory". The noise level also uses each run's own full-run std,
   which is computed over the whole run, including rows that will later fall into other windows.
7. **Run length and window count vary by config** (60–3,240 s), so long-running configs contribute far more windows (for example memory runs on A/B, disk runs on D).
   Weight or cap per run, or the class and config balance seen by the model will not match the run-level balance.
8. **Server identity is strongly encoded** (core count drives cpu_min/max/std, absolute memory scale, energy scale), and the class mix differs per server.
   Infra-D has very few disk runs and they are atypical. Pooled models can use the server as a proxy for the class.
   Per-server normalisation must be fit on training data only.
9. Data-cleaning items to decide on: the 11 empty Infra-B memory-1 files, the corrupted Infra-C disk-5 run 22, the about-196 kJ energy spikes on Infra-C,
   and the mixed hardware within Infra-D (cpu-2/3/4).

## 8. Open questions for the group

- Should we use the dataset as published (**4,759 runs, 159 server×config combos**) instead of the expected 5,250?
- Should we start from `preprocessed_data/` (which contains noise padding) or re-derive features from `raw_data/` with our own preprocessing, without synthetic padding?
- Which evaluation split is primary: grouped by run, leave-config-out, or leave-server-out?
