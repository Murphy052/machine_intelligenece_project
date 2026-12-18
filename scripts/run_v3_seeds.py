"""v3 task 3: seed noise. MLP and forest, LOSO, norms A and C, seeds 0-4.

Each seed reruns the full v2 procedure (inner leave-one-server-out grid search on the 4 training
servers, refit, test), with random_state=seed for the model. The inner CV itself has no randomness
(LeaveOneGroupOut). Seed 0 must reproduce v2.
Usage: .venv/Scripts/python -I scripts/run_v3_seeds.py [--smoke]   -> results_v3/seed_metrics.csv
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut

from src.features import load_features
from src.models import make_models
from src.splits import leave_one_server_out

SMOKE = "--smoke" in sys.argv
OUT = ROOT / "results_v3"; OUT.mkdir(exist_ok=True)
CLASSES = ["cpu", "memory", "disk"]
SEEDS = [0, 1] if SMOKE else [0, 1, 2, 3, 4]
NORM_MODE = {"A": "none", "C": "self"}

Xf, keys = load_features(ROOT / "data/features.parquet", ROOT / "data/run_table.parquet")
X = Xf.assign(infra=keys["infra"].to_numpy()); y = keys["class"].to_numpy()
rows, cms = [], []
folds = list(leave_one_server_out(keys))
for fi, (tr, te) in enumerate(folds):
    if SMOKE and fi != 3:
        continue
    held = keys.infra.iloc[te].iloc[0]
    for norm, mode in NORM_MODE.items():
        for name in ("mlp", "forest"):
            for seed in SEEDS:
                pipe, grid = make_models(mode)[name]
                pipe.set_params(clf__random_state=seed)
                gs = GridSearchCV(pipe, grid, scoring="f1_macro", cv=LeaveOneGroupOut(), n_jobs=-1, refit=True)
                gs.fit(X.iloc[tr], y[tr], groups=keys.infra.iloc[tr].to_numpy())
                yp = gs.best_estimator_.predict(X.iloc[te])
                rec = recall_score(y[te], yp, labels=CLASSES, average=None, zero_division=0)
                tag = dict(fold=fi, held_out=held, norm=norm, model=name, seed=seed)
                rows.append({**tag, "macro_f1": f1_score(y[te], yp, labels=CLASSES, average="macro", zero_division=0),
                             "balanced_acc": balanced_accuracy_score(y[te], yp),
                             **{f"rec_{c}": rec[i] for i, c in enumerate(CLASSES)},
                             "inner_cv_macro_f1": gs.best_score_, "best_params": str(gs.best_params_)})
                cm = confusion_matrix(y[te], yp, labels=CLASSES)
                cms += [{**tag, "true": t, "pred": p, "count": int(cm[i, j])}
                        for i, t in enumerate(CLASSES) for j, p in enumerate(CLASSES)]
                print(f"{held} {norm} {name:6s} seed{seed} F1={rows[-1]['macro_f1']:.4f} {gs.best_params_}", flush=True)

sfx = "_smoke" if SMOKE else ""
pd.DataFrame(rows).to_csv(OUT / f"seed_metrics{sfx}.csv", index=False)
pd.DataFrame(cms).to_csv(OUT / f"seed_confusion{sfx}.csv", index=False)
print("done")
