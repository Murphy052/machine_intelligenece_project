"""End-to-end latency for one run: compute the 30 features from the run's 1 s series, then predict.

Models: the four classifiers with the hyperparameters selected in v2 for LOSO fold 0 (held-out Infra-A,
norm A, seed 0), refit on that fold's training servers. Timed on 200 runs of the held-out server
(seed 0 sample), each repeated 5 times; reading the CSV from disk is timed separately.
Needs data/processed/ (run_all.py step 'preprocess').
Usage: python -I -X utf8 scripts/time_end_to_end.py  -> results_timing/end_to_end_latency.csv
"""
import ast
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd

from src.features import FEATURE_COLS, load_features, run_features
from src.models import make_models
from src.splits import leave_one_server_out

OUT = ROOT / "results_timing"; OUT.mkdir(exist_ok=True)
N_RUNS, REPS = 200, 5
X, keys = load_features(ROOT / "data/features.parquet", ROOT / "data/run_table.parquet")
Xi = X.assign(infra=keys.infra.to_numpy()); y = keys["class"].to_numpy()
tr, te = next(leave_one_server_out(keys))
bp = pd.read_csv(ROOT / "results_v2/best_params.csv")
bp = bp[(bp.split == "loso") & (bp.norm == "A") & (bp.class_weight == "none") & (bp.fold == 0)]
rng = np.random.default_rng(0)
sample = keys.iloc[te].iloc[rng.choice(len(te), N_RUNS, replace=False)]
series = []
t_read = []
for r in sample.itertuples():
    p = ROOT / "data/processed" / r.infra / r.config / f"{r.config}_data_{r.run:02d}.csv"
    t0 = time.perf_counter(); df = pd.read_csv(p); t_read.append(time.perf_counter() - t0)
    series.append((r.infra, df))
rows = []
for name in ("logreg", "tree", "forest", "mlp"):
    params = ast.literal_eval(bp[bp.model == name].best_params.iloc[0])
    model = make_models("none")[name][0].set_params(**params).fit(Xi.iloc[tr], y[tr])
    for infra, df in series[:10]:  # warm-up
        model.predict(pd.DataFrame([run_features(df)])[FEATURE_COLS].assign(infra=infra))
    t_feat, t_pred = [], []
    for _ in range(REPS):
        for infra, df in series:
            t0 = time.perf_counter()
            row = pd.DataFrame([run_features(df)])[FEATURE_COLS].assign(infra=infra)
            t1 = time.perf_counter()
            model.predict(row)
            t2 = time.perf_counter()
            t_feat.append(t1 - t0); t_pred.append(t2 - t1)
    tf, tp = np.array(t_feat) * 1e3, np.array(t_pred) * 1e3
    rows.append({"model": name, "n_runs": N_RUNS, "repeats": REPS,
                 "median_len_s": float(np.median([len(d) for _, d in series])),
                 "features_ms_median": round(float(np.median(tf)), 2), "features_ms_p95": round(float(np.percentile(tf, 95)), 2),
                 "predict_ms_median": round(float(np.median(tp)), 2), "predict_ms_p95": round(float(np.percentile(tp, 95)), 2),
                 "total_ms_median": round(float(np.median(tf + tp)), 2), "total_ms_p95": round(float(np.percentile(tf + tp, 95)), 2),
                 "read_csv_ms_median": round(float(np.median(t_read) * 1e3), 2)})
res = pd.DataFrame(rows)
res.to_csv(OUT / "end_to_end_latency.csv", index=False)
print(res.to_string(index=False))
