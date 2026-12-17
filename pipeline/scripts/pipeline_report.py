"""Durations, per-fold class counts + majority baseline, and server-dependence of features. No models.
Usage: .venv/Scripts/python -I scripts/pipeline_report.py   (run from project root)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from src.features import FEATURE_COLS, load_features
from src.normalization import PerServerScaler
from src.splits import grouped_run_split, leave_config_out, leave_one_server_out

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 200)
rt = pd.read_parquet("data/run_table.parquet")
X, keys = load_features()
assert list(keys.columns) == ["infra", "config", "run", "class"] and len(X) == len(keys) == len(rt)


def sec(t):
    print("\n" + "=" * 8 + " " + t)


sec("true durations (s): raw last - first timestamp, no padding")
d = rt.true_duration_s
print(d.describe(percentiles=[.01, .05, .1, .25, .5, .75, .9, .99]).round(2).to_string())
for t in (5, 10, 30, 60):
    print(f"runs < {t:>2} s: {(d < t).sum():4d}")
print("n_seconds (rows of 1 s series):", rt.n_seconds.describe()[["min", "50%", "max"]].to_dict())
print("runs with n_seconds < 2 (std undefined):", int((rt.n_seconds < 2).sum()))
short = rt[d < 60]
print("\n<60 s runs per infra x config: count, and min/median/max duration")
print(short.groupby(["infra", "config"]).true_duration_s.agg(["size", "min", "median", "max"]).round(1).to_string())
print("\n<60 s runs per class:", short["class"].value_counts().to_dict(),
      "| <10 s per class:", rt[d < 10]["class"].value_counts().to_dict(),
      "| <30 s per class:", rt[d < 30]["class"].value_counts().to_dict())
print("configs entirely < 60 s on a server:", int((short.groupby(["infra", "config"]).size() == 30).sum()))
print("<10 s per infra x config:"); print(rt[d < 10].groupby(["infra", "config"]).size().to_string())
print("<30 s per infra x config:"); print(rt[d < 30].groupby(["infra", "config"]).size().to_string())

sec("cleaning log")
print("garbled rows dropped:", rt.loc[rt.n_garbled_rows_dropped > 0, ["infra", "config", "run", "n_garbled_rows_dropped"]].to_dict("records"))
print("energy spike rows fixed per server:", rt.groupby("infra").n_energy_spikes_fixed.sum().to_dict())
print("feature NaN cells:", int(X.isna().sum().sum()))


def fold_table(name, folds, label):
    sec(name)
    rows = []
    for i, (tr, te) in enumerate(folds):
        ytr, yte = keys["class"].iloc[tr], keys["class"].iloc[te]
        maj = ytr.value_counts().idxmax()
        ctr, cte = ytr.value_counts(), yte.value_counts()
        rows.append({"fold": i, "held_out": label(te),
                     **{f"tr_{c}": int(ctr.get(c, 0)) for c in ("cpu", "memory", "disk")},
                     **{f"te_{c}": int(cte.get(c, 0)) for c in ("cpu", "memory", "disk")},
                     "train_majority": maj, "majority_acc": round(float((yte == maj).mean()), 4)})
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    print("mean majority-baseline accuracy:", round(t.majority_acc.mean(), 4),
          "| pooled:", round(float((t.majority_acc * (t.te_cpu + t.te_memory + t.te_disk)).sum()
                                    / (t.te_cpu + t.te_memory + t.te_disk).sum()), 4))
    return t


fold_table("(a) leave_one_server_out", list(leave_one_server_out(keys)),
           lambda te: keys.infra.iloc[te].iloc[0])
fold_table("(b) leave_config_out (5 folds, class-stratified by config)", list(leave_config_out(keys)),
           lambda te: ",".join(sorted(keys.config.iloc[te].unique(), key=lambda c: (c.split('-')[0], int(c.split('-')[1])))))
fold_table("(c) grouped_run_split (upper bound, 5 repeats, 20% test)", list(grouped_run_split(keys)),
           lambda te: f"{len(te)} runs")

sec("server dependence: eta^2 (share of variance explained) by infra vs by class, per feature")
def eta2(x, g):
    x = pd.Series(np.asarray(x, float)); g = pd.Series(np.asarray(g))
    m = x.groupby(g).transform("mean")
    return float(((m - x.mean()) ** 2).sum() / ((x - x.mean()) ** 2).sum())
E = pd.DataFrame({f: {"eta2_infra": eta2(X[f], keys.infra), "eta2_class": eta2(X[f], keys["class"])}
                  for f in FEATURE_COLS}).T
E["infra_dominates"] = E.eta2_infra > E.eta2_class
print(E.round(3).to_string())
print("features where infra explains more variance than class:", int(E.infra_dominates.sum()), "of", len(E))
print("\nmean of selected features per infra:")
print(X.groupby(keys.infra)[["cpu_mean__mean", "cpu_min__mean", "memory_util_gb__mean",
                             "energy_util_during_interval_j__mean", "cpu_frequency_ghz__mean"]].mean().round(2).to_string())

sec("PerServerScaler smoke test (not used by default)")
tr, te = next(leave_one_server_out(keys))
sc = PerServerScaler(unseen="global").fit(X.iloc[tr], keys.infra.iloc[tr])
Z = sc.transform(X.iloc[tr], keys.infra.iloc[tr])
print("train per-server mean ~0:", float(Z.groupby(keys.infra.iloc[tr].to_numpy()).mean().abs().max().max()) < 1e-8)
try:
    PerServerScaler().fit(X.iloc[tr], keys.infra.iloc[tr]).transform(X.iloc[te], keys.infra.iloc[te])
except KeyError as e:
    print("unseen='error' on held-out server raises:", e)
