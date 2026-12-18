"""Compare our unpadded 1 s series (data/processed) with the authors' preprocessed_data.

A run had no padding in the authors' output iff its authors' length == our length. On such runs the
values must match exactly, except where we fixed energy spikes. Reports:
  * 5 chosen runs (one per server, no energy spikes): max |diff| per run.
  * all eligible runs: global max |diff| (energy column excluded on runs with spike fixes).
Usage: .venv/Scripts/python -I scripts/sanity_check_preprocess.py data/raw/preprocessed_data data/processed data/run_table.parquet
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AUTH, OURS, RT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
rt = pd.read_parquet(RT)


def fname(r):
    return Path(r.infra) / r.config / f"{r.config}_data_{r.run:02d}.csv"


rows = []
for r in rt.itertuples():
    a_path = AUTH / fname(r)
    if not a_path.exists():
        rows.append(dict(infra=r.infra, config=r.config, run=r.run, eligible=False, reason="no authors file"))
        continue
    a = pd.read_csv(a_path)
    o = pd.read_csv(OURS / fname(r))
    if len(a) != len(o):
        rows.append(dict(infra=r.infra, config=r.config, run=r.run, eligible=False,
                         reason="authors padded", len_auth=len(a), len_ours=len(o)))
        continue
    cols = list(o.columns)
    if r.n_energy_spikes_fixed > 0:
        cols = [c for c in cols if c != "energy_util_during_interval_j"]
    d = np.abs(a[cols].to_numpy() - o[cols].to_numpy())
    rows.append(dict(infra=r.infra, config=r.config, run=r.run, eligible=True, len_ours=len(o),
                     spikes=r.n_energy_spikes_fixed, garbled=r.n_garbled_rows_dropped,
                     max_abs_diff=float(d.max()), n_cells_diff=int((d > 0).sum())))
res = pd.DataFrame(rows)
res.to_csv(Path("reports") / "sanity_check_all.csv", index=False)

el = res[res.eligible]
print("runs compared (no authors padding):", len(el), "of", len(res))
print("not eligible:", res[~res.eligible].reason.value_counts().to_dict())
pick = el[(el.spikes == 0) & (el.garbled == 0)].groupby("infra").sample(1, random_state=0)
print("\n5 chosen unpadded runs:")
print(pick[["infra", "config", "run", "len_ours", "max_abs_diff", "n_cells_diff"]].to_string(index=False))
print("\nall eligible runs: global max |diff| =", el.max_abs_diff.max(),
      "| runs with any diff > 0:", int((el.max_abs_diff > 0).sum()),
      "| runs with diff > 1e-9:", int((el.max_abs_diff > 1e-9).sum()))
if (el.max_abs_diff > 1e-9).any():
    print(el[el.max_abs_diff > 1e-9].sort_values("max_abs_diff", ascending=False).head(10).to_string(index=False))
# padded runs: our series should equal the authors' prefix
pref = []
for r in res[res.reason == "authors padded"].sample(50, random_state=0).itertuples():
    a = pd.read_csv(AUTH / fname(r)); o = pd.read_csv(OURS / fname(r))
    cols = [c for c in o.columns if c != "energy_util_during_interval_j"]
    pref.append(float(np.abs(a[cols].to_numpy()[: len(o)] - o[cols].to_numpy()).max()))
print("\n50 random padded runs: max |diff| of our series vs authors' first n rows (energy excl.) =", max(pref))
