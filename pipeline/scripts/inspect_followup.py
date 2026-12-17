"""Follow-up checks behind DATA_REPORT.md section 4 (energy spikes, run ordering, Infra-D schema,
duplicate/empty raw files, the corrupted Infra-C disk-5 run 22). Read-only.

Needs the per-file tables written by scripts/inspect_data.py.
Usage: python -I scripts/inspect_followup.py data/raw reports
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R, REP = Path(sys.argv[1]), Path(sys.argv[2])
pre = pd.read_csv(REP / "preprocessed_files.csv")
raw = pd.read_csv(REP / "raw_files.csv")
print("feature dtypes:", pre["dtypes"].value_counts().to_dict())

# energy outliers in the authors' preprocessed data
big = []
for p in sorted((R / "preprocessed_data").rglob("*.csv")):
    e = pd.read_csv(p, usecols=["energy_util_during_interval_j"]).iloc[:, 0]
    n = int((e > 2000).sum())
    if n:
        big.append((p.parts[-3], str(p.relative_to(R)), n, len(e), round(float(e.max()), 1)))
big = pd.DataFrame(big, columns=["infra", "path", "n", "len", "max"])
print("files with energy > 2000 J/s:", len(big), "rows:", int(big.n.sum()))
print(big.groupby("infra").agg(files=("n", "size"), rows=("n", "sum")).to_string())

# runs out of time order within a config (NaN starts = empty files)
for (i, c), g in raw.groupby(["infra", "config"]):
    g = g.sort_values("run")
    if not (np.diff(g.t_start.values) > 0).all():
        print("out-of-order or missing start:", i, c, "runs without timestamps:", g.run[g.t_start.isna()].tolist())

# gaps between consecutive runs on a server
raw = raw.sort_values(["infra", "t_start"])
raw["gap_s"] = raw.groupby("infra").t_start.diff() - raw.groupby("infra").duration_s.shift()
print("median gap between consecutive runs (s) per infra:", raw.groupby("infra").gap_s.median().round(1).to_dict())

# Infra-D schema change
d = raw[raw.infra == "Infra-D"].groupby("n_cols").agg(n=("run", "size"), configs=("config", lambda s: sorted(set(s))),
                                                      start=("t_start", "min"), end=("t_end", "max"))
d["start"] = pd.to_datetime(d.start, unit="s"); d["end"] = pd.to_datetime(d.end, unit="s")
print(d.to_string())

# byte-identical raw files
print(raw[raw.md5.duplicated(keep=False)][["path", "bytes", "n_rows"]].to_string())

# corrupted timestamps
p = R / "raw_data/Infra-C/disk-5/disk-5_data_22.csv"
df = pd.read_csv(p, encoding="latin-1", dtype=str)
bad = pd.to_numeric(df.Timestamp, errors="coerce").isna()
print("unparseable Timestamp rows (0-based index):", list(df.index[bad]), "of", len(df))

# header of an empty raw file
hdr = open(R / "raw_data/Infra-B/memory-1/memory-1_data_04.csv", encoding="latin-1").readline().strip().split(",")
print("empty Infra-B memory-1 file: header columns =", len(hdr),
      "| CPU columns =", sum(c.startswith("Cpu") and c.endswith("_usage") and c != "CpuALL_usage" for c in hdr))
