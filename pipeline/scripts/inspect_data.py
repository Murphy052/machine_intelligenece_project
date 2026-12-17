"""Inspect the SWEAT dataset (raw + preprocessed). Read-only: writes summaries to reports/.

Usage: .venv/Scripts/python -I scripts/inspect_data.py data/raw reports
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "cpu_mean", "cpu_max", "cpu_min", "cpu_std", "cpu_median", "cpu_frequency_ghz",
    "memory_util_gb", "energy_util_during_interval_j",
    "sda_write_count_during_interval", "sda_read_count_during_interval",
]
CLASS_OF = {"cpu": "cpu", "memory": "memory", "disk": "disk"}


def parse(path: Path):
    infra, config = path.parts[-3], path.parts[-2]
    stem = path.stem  # e.g. cpu-1_data_01
    prefix, _, run = stem.rpartition("_data_")
    return dict(infra=infra, config=config, cls=CLASS_OF[config.split("-")[0]],
                run=int(run), fname_prefix_matches_dir=(prefix == config))


def md5(path: Path):
    return hashlib.md5(path.read_bytes()).hexdigest()


# ---------------- raw ----------------
raw_rows = []
for p in sorted((ROOT / "raw_data").rglob("*.csv")):
    meta = parse(p)
    header = p.open(encoding="latin-1").readline().strip().split(",")
    ts_raw = pd.read_csv(p, usecols=["Timestamp"], encoding="latin-1", dtype=str)["Timestamp"]
    ts = pd.to_numeric(ts_raw, errors="coerce")
    n_bad_ts = int(ts.isna().sum())
    ts = ts.dropna()
    d = np.diff(ts.values)
    ncpu = sum(1 for c in header if c.startswith("Cpu") and c.endswith("_usage") and c != "CpuALL_usage")
    raw_rows.append(dict(
        **meta, path=str(p.relative_to(ROOT)), bytes=p.stat().st_size, n_cols=len(header),
        n_cpu_cols=ncpu, has_psys="psys_energy_uj" in header, n_rows=len(ts), n_bad_ts=n_bad_ts,
        t_start=ts.min(), t_end=ts.max(), duration_s=ts.max() - ts.min(),
        dt_median=np.median(d) if len(d) else np.nan, dt_min=d.min() if len(d) else np.nan,
        dt_max=d.max() if len(d) else np.nan, ts_nonmonotonic=int((d <= 0).sum()),
        n_1s_bins=int(np.floor(ts.max()) - np.floor(ts.min()) + 1) if len(ts) else 0,
        md5=md5(p),
    ))
raw = pd.DataFrame(raw_rows)
raw.to_csv(OUT / "raw_files.csv", index=False)

# ---------------- preprocessed ----------------
pre_rows, frames = [], []
for p in sorted((ROOT / "preprocessed_data").rglob("*.csv")):
    meta = parse(p)
    df = pd.read_csv(p)
    vals = df[FEATURES].to_numpy(dtype=float)
    pre_rows.append(dict(
        **meta, path=str(p.relative_to(ROOT)), bytes=p.stat().st_size,
        columns_ok=list(df.columns) == FEATURES, n_rows=len(df),
        n_nan=int(np.isnan(vals).sum()), n_inf=int(np.isinf(vals).sum()),
        n_neg=int((vals < 0).sum()),
        const_cols=";".join(c for c in FEATURES if df[c].nunique(dropna=False) <= 1),
        dup_rows_within=int(df.duplicated().sum()),
        md5=md5(p), values_hash=hashlib.md5(np.ascontiguousarray(vals).tobytes()).hexdigest(),
        dtypes=";".join(sorted(set(str(t) for t in df.dtypes))),
    ))
    df = df.assign(infra=meta["infra"], config=meta["config"], cls=meta["cls"], run=meta["run"])
    frames.append(df)
pre = pd.DataFrame(pre_rows)
pre.to_csv(OUT / "preprocessed_files.csv", index=False)
allpre = pd.concat(frames, ignore_index=True)


def section(title):
    print("\n" + "=" * 8 + " " + title)


pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 50)
pd.set_option("display.max_rows", 200)

for name, t in [("RAW", raw), ("PREPROCESSED", pre)]:
    section(f"{name}: counts")
    print("total files:", len(t), " total MB:", round(t.bytes.sum() / 1e6, 1))
    print(t.groupby("cls").size().to_string())
    print(pd.crosstab(t.infra, t.cls, margins=True).to_string())
    print("configs per infra:", t.groupby("infra").config.nunique().to_dict())
    rc = t.groupby(["infra", "config"]).size()
    print("runs/config value counts:", rc.value_counts().to_dict())
    print("run ids per config always 1..30?",
          bool(t.groupby(["infra", "config"]).run.apply(lambda s: set(s) <= set(range(1, 31))).all()))
    print("file prefix == dir name everywhere:", bool(t.fname_prefix_matches_dir.all()))

section("RAW: schema / sampling")
print(raw.groupby("infra")[["n_cols", "n_cpu_cols", "has_psys"]].agg(lambda s: sorted(set(s))).to_string())
print(raw.groupby("infra")[["dt_median", "dt_min", "dt_max", "n_rows", "duration_s"]].median().round(3).to_string())
print("nonmonotonic timestamps (files):", int((raw.ts_nonmonotonic > 0).sum()))
print("raw date range per infra:")
print(raw.groupby("infra").agg(start=("t_start", "min"), end=("t_end", "max"))
      .apply(lambda s: pd.to_datetime(s, unit="s")).to_string())
print("raw duplicate files (md5):", int(raw.md5.duplicated(keep=False).sum()))
print("raw files with < 2 rows:", int((raw.n_rows < 2).sum()))
print("raw files with unparseable Timestamp values:", int((raw.n_bad_ts > 0).sum()))
print(raw[raw.n_bad_ts > 0][["path", "n_bad_ts", "n_rows"]].to_string())

section("RAW: duration (s) by infra x class")
print(raw.groupby(["infra", "cls"]).duration_s.describe()[["min", "50%", "max"]].round(1).to_string())

section("RAW: time ordering of runs within config (run_k starts after run_{k-1})")
def ordered(g):
    g = g.sort_values("run")
    return bool((np.diff(g.t_start.values) > 0).all())
print(raw.groupby(["infra", "config"]).apply(ordered, include_groups=False).value_counts().to_dict())
# Are configs executed in contiguous blocks? overlap of config time spans within infra
spans = raw.groupby(["infra", "config"]).agg(s=("t_start", "min"), e=("t_end", "max")).reset_index()
ov = 0
for inf, g in spans.groupby("infra"):
    g = g.sort_values("s")
    ov += int((g.s.values[1:] < g.e.values[:-1]).sum())
print("config time-span overlaps (interleaved scheduling) count:", ov)

section("PREPROCESSED: integrity")
print("columns == 10 expected features in all files:", bool(pre.columns_ok.all()))
print("dtypes seen:", pre.dtypes.unique().tolist())
print("files with NaN:", int((pre.n_nan > 0).sum()), " total NaN cells:", int(pre.n_nan.sum()))
print("files with inf:", int((pre.n_inf > 0).sum()), " files with negatives:", int((pre.n_neg > 0).sum()))
cc = pre[pre.const_cols != ""]
print("files with >=1 constant column:", len(cc))
print(cc.const_cols.str.split(";").explode().value_counts().to_string())
print("constant-col files by infra x class:")
print(pd.crosstab(cc.infra, cc.cls).to_string() if len(cc) else "none")
print("duplicate files (md5):", int(pre.md5.duplicated(keep=False).sum()),
      " duplicate value matrices:", int(pre.values_hash.duplicated(keep=False).sum()))
if pre.values_hash.duplicated(keep=False).any():
    print(pre[pre.values_hash.duplicated(keep=False)].sort_values("values_hash")[["path", "n_rows"]].to_string())
print("files with duplicated rows inside:", int((pre.dup_rows_within > 0).sum()),
      " total dup rows:", int(pre.dup_rows_within.sum()))
print("global per-feature: n_unique over all rows / std")
print(allpre[FEATURES].agg(["nunique", "std"]).T.to_string())

# cross-file identical rows (rows that appear in >1 run)
key = allpre[FEATURES].round(9).astype(str).agg("|".join, axis=1)
rowfile = allpre.assign(k=key, fid=allpre.infra + "/" + allpre.config + "/" + allpre.run.astype(str))
mf = rowfile.groupby("k").fid.nunique()
print("distinct row vectors appearing in >1 run:", int((mf > 1).sum()),
      " rows involved:", int(rowfile.k.isin(mf[mf > 1].index).sum()))

section("PREPROCESSED: run length (rows = seconds)")
print(pre.n_rows.describe().round(1).to_string())
print("all same length:", pre.n_rows.nunique() == 1, " #distinct lengths:", pre.n_rows.nunique())
print(pre.groupby(["infra", "cls"]).n_rows.describe()[["count", "min", "50%", "max"]].to_string())
print("by class:")
print(pre.groupby("cls").n_rows.describe()[["count", "min", "50%", "max"]].to_string())
print("files with exactly 60 rows (likely padded short runs):", int((pre.n_rows == 60).sum()))

section("PREPROCESSED vs RAW: estimated padded (synthetic) rows")
m = pre.merge(raw[["infra", "config", "run", "n_1s_bins", "n_rows"]], on=["infra", "config", "run"],
              suffixes=("", "_raw"))
m["pad_est"] = m.n_rows - m.n_1s_bins
print(m.pad_est.describe().round(1).to_string())
print("files with pad_est > 0:", int((m.pad_est > 0).sum()), " sum padded rows:", int(m.pad_est.clip(lower=0).sum()),
      " of", int(m.n_rows.sum()))
print("raw runs shorter than 60s:", int((m.n_1s_bins < 60).sum()))
print(m[m.n_1s_bins < 60].groupby(["infra", "config"]).size().to_string())

section("RAW files missing from preprocessed")
miss = raw.merge(pre[["infra", "config", "run"]], how="left", indicator=True)
miss = miss[miss._merge == "left_only"]
print(miss[["path", "n_rows", "duration_s", "bytes"]].to_string())

section("PREPROCESSED: per-feature stats per class (all rows)")
st = allpre.groupby("cls")[FEATURES].agg(["min", "mean", "max"]).T
print(st.round(3).to_string())
st.to_csv(OUT / "stats_per_class.csv")
st2 = allpre.groupby(["infra", "cls"])[FEATURES].mean().T
print("\nmean per infra x class:")
print(st2.round(2).to_string())
st2.to_csv(OUT / "means_per_infra_class.csv")
