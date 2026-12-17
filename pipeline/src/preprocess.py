"""Re-derive the 1 s SWEAT time series from raw_data/ WITHOUT synthetic padding.

Adapted from the authors' data/raw/scripts/preprocess_time_series.py. Differences vs. the original:
  1. No padding at all: the "last value + Gaussian noise" augmentation for short files and for the
     incomplete last 60 s window is removed. Each run keeps its true length.
  2. Robust reading: files that fail a plain UTF-8 numeric read (non-UTF-8 bytes / garbled fields) are
     re-read line by line; only rows with the wrong field count or a non-numeric cell are dropped (logged).
  3. Header-only (empty) raw files are skipped (logged), as the authors' script also does.
  4. Energy spikes: after the authors' resample/fill steps, energy values > ENERGY_SPIKE_J (J per 1 s)
     are set to NaN and linearly interpolated within the run (logged).
Everything else (unit conversions, CPU aggregation, 1 s resampling, fill rules, column names) is identical.

Usage:
  .venv/Scripts/python -I src/preprocess.py data/raw/raw_data data/processed
Writes data/processed/<Infra>/<config>/<file>.csv, data/processed/preprocess_log.csv and
data/run_table.parquet (+ .csv).
"""
import csv
import io
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ENERGY_SPIKE_J = 2000.0
FEATURES = [
    "cpu_mean", "cpu_max", "cpu_min", "cpu_std", "cpu_median", "cpu_frequency_ghz",
    "memory_util_gb", "energy_util_during_interval_j",
    "sda_write_count_during_interval", "sda_read_count_during_interval",
]
ENERGY_COL = "energy_util_during_interval_j"


def parse_path(path: Path):
    infra, config = path.parts[-3], path.parts[-2]
    run = int(path.stem.rpartition("_data_")[2])
    return infra, config, run


def class_of(config: str) -> str:
    return config.split("-")[0]  # cpu / memory / disk


def read_raw(path: Path):
    """Return (df, n_garbled_rows). Fast path = the authors' plain pd.read_csv."""
    try:
        df = pd.read_csv(path)
        if all(pd.api.types.is_numeric_dtype(t) for t in df.dtypes):
            return df, 0
    except (UnicodeDecodeError, pd.errors.ParserError):
        pass
    # Slow path: keep only rows with the right field count where every cell parses as a float.
    text = path.read_bytes().decode("latin-1")
    rows = csv.reader(io.StringIO(text))
    header = next(rows)
    good, bad = [], 0
    for r in rows:
        if len(r) != len(header):
            bad += 1
            continue
        try:
            good.append([float(x) for x in r])
        except ValueError:
            bad += 1
    return pd.DataFrame(good, columns=header), bad


def resample_1s(df: pd.DataFrame) -> pd.DataFrame:
    """The authors' preprocessing up to (and excluding) the padding step, plus their final rename."""
    df = df.copy()
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], unit="s")
    df = df.set_index("Timestamp")
    new_cols = pd.DataFrame({
        "memory_used_GB": df["memory_usage"].astype(float) / (1024 * 1024),
        "Energy_usage_during_time_J": df["Energy_usage_during_time"] / 1e6,
        "cpu_frequency_ghz": df["cpu_frequency"] / 1000,
    })
    cpu_columns = [c for c in df.columns if c.startswith("Cpu") and c.endswith("_usage") and c != "CpuALL_usage"]
    if not cpu_columns:
        raise ValueError("No CpuX_usage columns")
    cpu_stats = pd.DataFrame({
        "cpu_mean": df[cpu_columns].mean(axis=1),
        "cpu_max": df[cpu_columns].max(axis=1),
        "cpu_min": df[cpu_columns].min(axis=1),
        "cpu_std": df[cpu_columns].std(axis=1),
        "cpu_median": df[cpu_columns].median(axis=1),
    })
    df = pd.concat([df, new_cols, cpu_stats], axis=1)
    df_1s = df.resample("1s").agg({
        "cpu_mean": "mean", "cpu_max": "max", "cpu_min": "min", "cpu_std": "max", "cpu_median": "median",
        "cpu_frequency_ghz": "mean", "memory_used_GB": "mean", "Energy_usage_during_time_J": "sum",
        "write_rate_during_time": "sum", "read_rate_during_time": "sum",
    })
    mean_cols = ["cpu_mean", "cpu_max", "cpu_min", "cpu_std", "cpu_median", "cpu_frequency_ghz", "memory_used_GB"]
    sum_cols = ["Energy_usage_during_time_J", "write_rate_during_time", "read_rate_during_time"]
    df_1s[mean_cols] = df_1s[mean_cols].ffill().bfill()
    df_1s[sum_cols] = df_1s[sum_cols].interpolate(method="linear", limit=3, limit_direction="both")
    df_1s = df_1s.reset_index(drop=True)
    # (authors' Gaussian-noise padding removed here)
    df_1s = df_1s.rename(columns={
        "memory_used_GB": "memory_util_gb",
        "Energy_usage_during_time_J": "energy_util_during_interval_j",
        "write_rate_during_time": "sda_write_count_during_interval",
        "read_rate_during_time": "sda_read_count_during_interval",
    })
    return df_1s[FEATURES]


def fix_energy_spikes(df_1s: pd.DataFrame):
    df_1s = df_1s.copy()
    mask = df_1s[ENERGY_COL] > ENERGY_SPIKE_J
    n = int(mask.sum())
    if n:
        df_1s.loc[mask, ENERGY_COL] = np.nan
        df_1s[ENERGY_COL] = df_1s[ENERGY_COL].interpolate(method="linear", limit_direction="both")
    return df_1s, n


def process_one(args):
    path, raw_root, out_root = args
    path, raw_root, out_root = Path(path), Path(raw_root), Path(out_root)
    infra, config, run = parse_path(path)
    rec = dict(infra=infra, config=config, run=run, raw_path=str(path.relative_to(raw_root)),
               status="ok", n_raw_rows=0, n_garbled_rows_dropped=0, n_energy_spikes_fixed=0,
               true_duration_s=np.nan, n_seconds=0)
    df, bad = read_raw(path)
    rec["n_garbled_rows_dropped"] = bad
    if df.empty or len(df.columns) <= 1:
        rec["status"] = "skipped_empty"
        return rec
    rec["n_raw_rows"] = len(df)
    rec["true_duration_s"] = float(df["Timestamp"].max() - df["Timestamp"].min())
    df_1s, n_spk = fix_energy_spikes(resample_1s(df))
    rec["n_energy_spikes_fixed"] = n_spk
    rec["n_seconds"] = len(df_1s)
    rec["n_nan_after"] = int(df_1s.isna().sum().sum())
    out = out_root / path.relative_to(raw_root)
    out.parent.mkdir(parents=True, exist_ok=True)
    df_1s.to_csv(out, index=False)
    return rec


def main(raw_root, out_root):
    raw_root, out_root = Path(raw_root), Path(out_root)
    files = sorted(raw_root.rglob("*.csv"))
    with Pool(8) as pool:
        recs = pool.map(process_one, [(str(f), str(raw_root), str(out_root)) for f in files], chunksize=8)
    log = pd.DataFrame(recs).sort_values(["infra", "config", "run"])
    out_root.mkdir(parents=True, exist_ok=True)
    log.to_csv(out_root / "preprocess_log.csv", index=False)

    rt = log[log.status == "ok"].copy()
    rt["class"] = rt.config.map(class_of)
    rt = rt[["infra", "config", "run", "class", "true_duration_s", "n_seconds", "n_raw_rows",
             "n_garbled_rows_dropped", "n_energy_spikes_fixed"]].reset_index(drop=True)
    assert not rt.duplicated(["infra", "config", "run"]).any()
    rt.to_parquet(out_root.parent / "run_table.parquet", index=False)
    rt.to_csv(out_root.parent / "run_table.csv", index=False)

    print("files:", len(log), "| status:", log.status.value_counts().to_dict())
    print("skipped:", log.loc[log.status != "ok", "raw_path"].tolist())
    g = log[log.n_garbled_rows_dropped > 0]
    print("files with garbled rows dropped:", g[["raw_path", "n_garbled_rows_dropped"]].to_dict("records"))
    print("energy spikes fixed per server (rows):", log.groupby("infra").n_energy_spikes_fixed.sum().to_dict())
    print("energy spikes fixed per server (files):",
          log[log.n_energy_spikes_fixed > 0].groupby("infra").size().to_dict())
    print("NaN cells after processing:", int(log.n_nan_after.fillna(0).sum()))
    print("run table rows:", len(rt))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
