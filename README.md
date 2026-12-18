Video: https://youtu.be/gxATDtcoE54

# Workload-type classification across servers (SWEAT) — ECE 6210 Final Project, Group 8

**Team:** Aysu Azammadova · Fagan Fataliyev · Ismayil Guliyev

We classify a benchmark run as **CPU-, memory- or disk-I/O-intensive** from its per-second system measurements
(CPU utilization statistics, CPU frequency, memory use, energy, disk read/write counts), using the public
SWEAT dataset. The question that matters in practice is whether a classifier trained on some servers still
works on a server it has never seen. We therefore evaluate mainly with **leave-one-server-out** cross-validation
and report the usual random split only as an optimistic upper bound.

- Report: [report/ECE6210_Final_Azammadova_Fataliyev_Guliyev.pdf](report/ECE6210_Final_Azammadova_Fataliyev_Guliyev.pdf)
- Slides: [slides/ECE6210_Final_Presentation_Group8.pptx](slides/ECE6210_Final_Presentation_Group8.pptx)
- Detailed working notes behind every number: [DATA_REPORT.md](DATA_REPORT.md), [PIPELINE_REPORT.md](PIPELINE_REPORT.md),
  [RESULTS_REPORT.md](RESULTS_REPORT.md) (v1), [RESULTS_V2_REPORT.md](RESULTS_V2_REPORT.md) (v2), [RESULTS_V3_REPORT.md](RESULTS_V3_REPORT.md) (v3)

## Results at a glance

Macro-F1, mean ± std over 5 folds, no normalization (`report_assets/table_main_results.csv`).
LOSO = leave-one-server-out (primary), LCO = leave-config-out.

| Model | LOSO | LCO | Random grouped-run split *(optimistic upper bound, not a result)* |
|---|---|---|---|
| Majority class (baseline) | 0.248 ± 0.021 | 0.246 ± 0.008 | 0.246 ± 0.000 |
| Logistic regression | 0.452 ± 0.233 | 0.692 ± 0.159 | 0.793 ± 0.011 |
| Decision tree | 0.543 ± 0.201 | 0.731 ± 0.119 | 0.975 ± 0.014 |
| Random forest | 0.570 ± 0.197 | 0.753 ± 0.113 | 0.987 ± 0.020 |
| MLP | 0.458 ± 0.188 | 0.713 ± 0.104 | 0.938 ± 0.022 |

- Every trained model beats the majority baseline on average, but under LOSO the fold-to-fold spread
  (std 0.19–0.23) is larger than the gaps between models: **no model ranking is supported**.
- The random split (~0.99 for the forest) mostly measures recognition of near-identical repeated runs, not generalization.
- Normalization **C** (each server standardized with its own *unlabeled* statistics; needs an unlabeled batch of
  ≥ ~30 runs from the new server with a representative class mix) raises LOSO macro-F1 for the MLP to
  0.667 ± 0.064 and logistic regression to 0.636 ± 0.092 (`report_assets/table_normalization_C.csv`).
  With 5 servers no difference can be statistically significant (smallest possible sign-flip p = 0.0625).
- Cost: random forest ≈ 1.9 MB and 13.8 ms per single prediction (model only); decision tree 3.0 KB / 0.13 ms;
  MLP 90 KB / 0.27 ms (`report_assets/table_cost.csv`).

## Data

SWEAT dataset: Nguyen, Noureddine, Pham, Zenodo record [20181490](https://zenodo.org/records/20181490)
(CC-BY-4.0), file `SWEAT.zip`, 328,762,402 bytes, md5 `c8d3854ab7a8d9b03db5454607d21127`.
The data is **not** in this repository. Download, verify and extract it with:

```bash
# Linux / macOS
.venv/bin/python run_all.py --steps download
```
```powershell
# Windows
.venv\Scripts\python run_all.py --steps download
```

This writes `data/raw/` (≈ 2.5 GB after extraction; git-ignored). If the download keeps failing, download
`SWEAT.zip` by hand from the Zenodo page and run `python run_all.py --steps download --data-zip PATH/TO/SWEAT.zip`.

What we use: 4,759 runs (2,790 CPU / 709 memory / 1,260 disk) on 5 servers, 159 server × configuration
combinations, 10 per-second columns summarized into 30 per-run features (mean, max, std). The dataset page
describes 5,250 runs; 16 server × configuration combinations are absent and 11 raw files are empty
(see [DATA_REPORT.md](DATA_REPORT.md)).

## Install

Python 3.13 (tested with 3.13.5).

```bash
# Linux / macOS
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```
```powershell
# Windows
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## Run

Everything (download → preprocess → features → tests → experiments v1, v2, v3 → final tables and figures),
about 2.3 h (measured: 135.8 min for a clean run including the download, on a desktop PC with an Intel Core i7-4790,
4 cores / 8 threads; `reports/run_all_timing.csv` records each step):

```bash
.venv/bin/python run_all.py              # Linux / macOS
```
```powershell
.venv\Scripts\python run_all.py          # Windows
```

Useful variants (replace the interpreter path on Windows):

```bash
.venv/bin/python run_all.py --list                        # steps and runtime estimates
.venv/bin/python run_all.py --steps test                  # unit tests for the evaluation splits
.venv/bin/python run_all.py --steps assets                # rebuild report_assets/ from saved results (1 min)
.venv/bin/python -m pytest -q                             # same tests directly
.venv/bin/python scripts/compare_runs.py . ../other_copy  # compare all result tables of two copies
```

Step names: `download, inspect, preprocess, sanity, features, test, pipeline, v1, v2, v3, assets, timing`
(`timing` measures feature extraction + prediction per run; wall-clock numbers vary between runs and machines).
Re-run note: v1 model sizes differ by 16 bytes when re-run, because the normalization step gained an attribute (`exclude`) after v1 was run; all model sizes reported in the final report, slides and README come from v2.

Each step writes its console output to `reports/`. Results are deterministic (fixed seeds); only the
wall-clock timing columns change between machines.

The report and slides PDFs are built from HTML with a Chromium browser (Microsoft Edge or Google Chrome)
in headless mode: `python report/build_report.py` and `python slides/build_slides.py`.

## Repository layout

```
run_all.py                 single reproduction entry point
requirements.txt           pinned dependencies
src/
  preprocess.py            raw SWEAT CSV -> 1 s series WITHOUT padding (adapted from the SWEAT authors' script)
  features.py              30 per-run features -> data/features.parquet
  splits.py                leave-one-server-out, leave-config-out, grouped random split
  normalization.py         per-server scaler (fit on train only; options for an unseen server)
  models.py                model pipelines and hyperparameter grids
tests/test_splits.py       leakage tests for every split
scripts/                   inspection, sanity check, experiments (v1/v2/v3), summaries, report assets,
                           compare_runs.py
data/run_table.*           one row per run (key, label, duration, cleaning counters)
data/features.parquet      30 features per run (index = infra, config, run)
results/, results_v2/, results_v3/   per-fold metrics, confusion matrices, costs, predictions
results_timing/            end-to-end latency (features + prediction per run)
reports/                   console logs and intermediate tables of every step
figures/, report_assets/   figures and final tables used in the report and slides
report/                    report source (HTML) + build script + PDF
slides/                    final presentation (PPTX), earlier HTML draft + build script, speaker notes, video script
*_REPORT.md                working notes for each stage (data, pipeline, v1, v2, v3)
```

## Code credit

`src/preprocess.py` is adapted from `scripts/preprocess_time_series.py` in the SWEAT dataset (Nguyen, Noureddine,
Pham; Zenodo record 20181490, CC-BY-4.0). Our changes: the synthetic Gaussian-noise padding is removed, garbled
rows are dropped and logged, and energy spikes above 2,000 J/s are interpolated. Everything else follows the
original. All other code was written for this project (see the AI-use disclosure in the report).

## Known limitations

- **Only 5 servers.** Leave-one-server-out has 5 folds, so no comparison can reach p < 0.05 with the exact
  sign-flip test (minimum p = 0.0625). All comparisons in the report are descriptive.
- **Two servers dominate the errors.** Infra-D (74% CPU runs, only 60 disk runs from 2 configurations, very
  different memory scale) and Infra-E (4 hardware threads) are the hardest held-out servers.
- **Memory-intensive runs are the weakest class for most models** (lowest pooled recall under LOSO with A or C and
  under LCO, except the MLP under LOSO without normalization, whose CPU recall is lower).
- **Normalization C is transductive.** It needs an unlabeled batch from the new server; with fewer than ~30 runs
  or a single-class batch it can be worse than no normalization (RESULTS_V3_REPORT.md).
- **Single dataset, benchmark workloads only.** The configurations are synthetic stress benchmarks; real
  production workloads are mixed and were not tested.
- The dataset page describes 5,250 runs; 4,759 are usable (DATA_REPORT.md).
