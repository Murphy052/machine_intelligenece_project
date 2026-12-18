"""v3 task 1+2: robustness of normalization C (transductive) to the calibration batch, LOSO.

For each LOSO fold and model (mlp, logreg, tree, forest; unweighted; v2 per-fold hyperparameters,
seed 0), the pipeline is fit on the 4 training servers exactly as in v2. Then the held-out server's
statistics are computed from an UNLABELED calibration subset only, and ALL held-out runs are predicted.
  random subsets: k in {10, 30, 100} x 10 draws; k = all (1 draw, = v2 C)
  class-mix subsets (k = 30, 10 draws): only cpu / only memory / only disk runs
    (labels are used here only to BUILD the biased subset for this stress test; the model never sees them)
Subsets depend only on (fold, condition, draw), so every model sees the same subsets (paired).
Usage: .venv/Scripts/python -I scripts/run_v3_calibration.py [--smoke]   -> results_v3/calibration_metrics.csv
"""
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score

from src.features import FEATURE_COLS, load_features
from src.models import make_models
from src.splits import leave_one_server_out

SMOKE = "--smoke" in sys.argv
OUT = ROOT / "results_v3"; OUT.mkdir(exist_ok=True)
CLASSES = ["cpu", "memory", "disk"]
MODELS = ["mlp", "logreg", "tree", "forest"]
N_DRAWS = 2 if SMOKE else 10

Xf, keys = load_features(ROOT / "data/features.parquet", ROOT / "data/run_table.parquet")
X = Xf.assign(infra=keys["infra"].to_numpy()); y = keys["class"].to_numpy()
bp = pd.read_csv(ROOT / "results_v2/best_params.csv")
bp = bp[(bp.split == "loso") & (bp.norm == "C") & (bp.class_weight == "none")]
v2 = pd.read_csv(ROOT / "results_v2/fold_metrics.csv")
v2 = v2[(v2.split == "loso") & (v2.norm == "C") & (v2.class_weight == "none")]

COND = [("random", k, d) for k in (10, 30, 100) for d in range(N_DRAWS)] + [("random", "all", 0)]
COND += [(f"only_{c}", 30, d) for c in CLASSES for d in range(N_DRAWS)]
COND_CODE = {"random": 0, "only_cpu": 1, "only_memory": 2, "only_disk": 3}

rows = []
folds = list(leave_one_server_out(keys))
for fi, (tr, te) in enumerate(folds if not SMOKE else folds[3:4]):
    fi = fi if not SMOKE else 3
    held = keys.infra.iloc[te].iloc[0]
    Xte, yte = X.iloc[te], y[te]
    for name in MODELS:
        params = ast.literal_eval(bp[(bp.model == name) & (bp.fold == fi)].best_params.iloc[0])
        pipe = make_models("self")[name][0].set_params(**params).fit(X.iloc[tr], y[tr])
        norm = pipe.named_steps["norm"]
        for kind, k, d in COND:
            if kind == "random":
                pool = np.arange(len(te))
            else:
                pool = np.flatnonzero(yte == kind.split("_")[1])
                if len(pool) < 30:
                    continue
            if k == "all":
                sub = pool
            else:
                rng = np.random.default_rng([fi, COND_CODE[kind], int(k), d])
                sub = rng.choice(pool, size=int(k), replace=False)
            norm.scaler_.stats_.pop(held, None)
            calib = Xte.iloc[sub]
            norm.calibrate(calib)
            n_zero_std = int((calib[FEATURE_COLS].std(ddof=0) == 0).sum())
            yp = pipe.predict(Xte)
            rec = recall_score(yte, yp, labels=CLASSES, average=None, zero_division=0)
            rows.append(dict(fold=fi, held_out=held, model=name, calib=kind, k=str(k), draw=d,
                             macro_f1=f1_score(yte, yp, labels=CLASSES, average="macro", zero_division=0),
                             balanced_acc=balanced_accuracy_score(yte, yp),
                             **{f"rec_{c}": rec[i] for i, c in enumerate(CLASSES)},
                             calib_class_mix=str(pd.Series(yte[sub]).value_counts().to_dict()),
                             n_zero_std_features=n_zero_std))
        a = [r for r in rows if r["fold"] == fi and r["model"] == name and r["k"] == "all"][0]
        ref = v2[(v2.model == name) & (v2.fold == fi)].macro_f1.iloc[0]
        print(f"{held} {name:7s} k=all F1={a['macro_f1']:.4f} (v2 C {ref:.4f})", flush=True)

pd.DataFrame(rows).to_csv(OUT / ("calibration_metrics_smoke.csv" if SMOKE else "calibration_metrics.csv"), index=False)
print("done")
