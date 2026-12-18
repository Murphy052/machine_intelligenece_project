"""Per-run summary features: mean, max, std of each of the 10 per-second columns (30 features).

Output data/features.parquet:
  * index  = (infra, config, run)  -- KEY columns only, never features
  * columns = the 30 feature columns only (no duration, config id, run number, infra id, timestamps)
The label lives in data/run_table.parquet ('class'); join on the same key.

Usage: .venv/Scripts/python -I src/features.py data/processed data/run_table.parquet data/features.parquet
"""
import sys
from pathlib import Path

import pandas as pd

KEY = ["infra", "config", "run"]
SERIES_COLS = [
    "cpu_mean", "cpu_max", "cpu_min", "cpu_std", "cpu_median", "cpu_frequency_ghz",
    "memory_util_gb", "energy_util_during_interval_j",
    "sda_write_count_during_interval", "sda_read_count_during_interval",
]
AGGS = ["mean", "max", "std"]
FEATURE_COLS = [f"{c}__{a}" for c in SERIES_COLS for a in AGGS]


def run_features(df: pd.DataFrame) -> dict:
    out = {}
    for c in SERIES_COLS:
        s = df[c]
        out[f"{c}__mean"] = s.mean()
        out[f"{c}__max"] = s.max()
        out[f"{c}__std"] = s.std(ddof=1)  # NaN for 1-row runs (none exist; checked in report)
    return out


def load_features(path="data/features.parquet", run_table="data/run_table.parquet"):
    """Return (X, keys) aligned by row; keys has infra/config/run/class, X has only FEATURE_COLS."""
    X = pd.read_parquet(path)
    rt = pd.read_parquet(run_table).set_index(KEY)
    keys = rt.loc[X.index, ["class"]].reset_index()
    return X.reset_index(drop=True)[FEATURE_COLS], keys


def main(processed, run_table, out):
    rt = pd.read_parquet(run_table)
    recs = []
    for r in rt.itertuples():
        df = pd.read_csv(Path(processed) / r.infra / r.config / f"{r.config}_data_{r.run:02d}.csv")
        recs.append({"infra": r.infra, "config": r.config, "run": r.run, **run_features(df)})
    X = pd.DataFrame(recs).set_index(KEY)[FEATURE_COLS]
    X.to_parquet(out)
    print("features:", X.shape, "| NaN cells:", int(X.isna().sum().sum()))
    print("NaN per column:", {k: int(v) for k, v in X.isna().sum().items() if v})


if __name__ == "__main__":
    main(*sys.argv[1:4])
