"""Train + evaluate baseline models on all splits, with and without per-server normalization.

Hyperparameters are chosen ONLY by inner StratifiedGroupKFold (groups = config) on the outer TRAIN part,
scored by macro-F1. Outer test data is used only for the final metrics.

Usage (from project root):  .venv/Scripts/python -I scripts/run_baselines.py [--smoke]
Writes results/*.csv.
"""
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

from src.features import FEATURE_COLS, load_features
from src.models import SEED, make_models, node_count, param_count
from src.splits import grouped_run_split, leave_config_out, leave_one_server_out

CLASSES = ["cpu", "memory", "disk"]
SMOKE = "--smoke" in sys.argv
OUT = ROOT / ("results_smoke" if SMOKE else "results")
OUT.mkdir(exist_ok=True)
TMP = OUT / "_models"; TMP.mkdir(exist_ok=True)

X_feat, keys = load_features(ROOT / "data/features.parquet", ROOT / "data/run_table.parquet")
rt = pd.read_parquet(ROOT / "data/run_table.parquet").set_index(["infra", "config", "run"])
dur = rt.loc[pd.MultiIndex.from_frame(keys[["infra", "config", "run"]]), "true_duration_s"].to_numpy()
X_all = X_feat.assign(infra=keys["infra"].to_numpy())
y_all = keys["class"].to_numpy()

SPLITS = {
    "loso": lambda k: leave_one_server_out(k),
    "lco": lambda k: leave_config_out(k, n_splits=5, seed=0),
    "grs": lambda k: grouped_run_split(k, test_size=0.2, n_repeats=5, seed=0),
}
EXPERIMENTS = [  # (split, subset)
    ("loso", "all"), ("lco", "all"), ("grs", "all"), ("loso", "ge10s"), ("lco", "ge10s"),
]
NORMS = {"A": "none", "B": "per_server"}


def fold_label(split, k_te):
    if split == "loso":
        return k_te.infra.iloc[0]
    if split == "lco":
        return ",".join(sorted(k_te.config.unique(), key=lambda c: (c.split("-")[0], int(c.split("-")[1]))))
    return f"{len(k_te)} runs"


def single_sample_ms(fn, rows, n=1000):
    for r in rows[:20]:
        fn(r)  # warm-up
    t = time.perf_counter()
    for i in range(n):
        fn(rows[i % len(rows)])
    return (time.perf_counter() - t) / n * 1e3


metrics, cms, params, costs, imps, preds = [], [], [], [], [], []
for split, subset in EXPERIMENTS:
    mask = np.ones(len(keys), bool) if subset == "all" else dur >= 10
    X, y, k = X_all[mask].reset_index(drop=True), y_all[mask], keys[mask].reset_index(drop=True)
    folds = list(SPLITS[split](k))
    if SMOKE:
        folds = folds[:1]
    for fi, (tr, te) in enumerate(folds):
        Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y[tr], y[te]
        groups_tr = k.config.iloc[tr].to_numpy()
        label = fold_label(split, k.iloc[te])
        fold_major = pd.Series(ytr).value_counts().idxmax()
        fold_major_acc = float((yte == fold_major).mean())
        for norm, mode in NORMS.items():
            for name, (pipe, grid) in make_models(mode).items():
                if SMOKE and name in ("forest", "mlp") and norm == "B":
                    continue
                inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
                gs = GridSearchCV(pipe, grid or {"norm__mode": [mode]}, scoring="f1_macro", cv=inner,
                                  n_jobs=-1, refit=True, error_score="raise")
                t0 = time.perf_counter()
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always", ConvergenceWarning)
                    gs.fit(Xtr, ytr, groups=groups_tr)
                n_conv = sum(issubclass(x.category, ConvergenceWarning) for x in w)
                search_s = time.perf_counter() - t0
                model = gs.best_estimator_
                yp = model.predict(Xte)
                tag = dict(split=split, subset=subset, norm=norm, model=name, fold=fi, held_out=label)
                p, r, f, s = precision_recall_fscore_support(yte, yp, labels=CLASSES, zero_division=0)
                metrics.append({**tag, "n_train": len(tr), "n_test": len(te),
                                "accuracy": accuracy_score(yte, yp),
                                "macro_f1": f1_score(yte, yp, labels=CLASSES, average="macro", zero_division=0),
                                "balanced_acc": balanced_accuracy_score(yte, yp),
                                **{f"prec_{c}": p[i] for i, c in enumerate(CLASSES)},
                                **{f"rec_{c}": r[i] for i, c in enumerate(CLASSES)},
                                **{f"support_{c}": int(s[i]) for i, c in enumerate(CLASSES)},
                                "fold_majority_class": fold_major, "fold_majority_acc": fold_major_acc,
                                "inner_cv_macro_f1": gs.best_score_, "convergence_warnings_refit": n_conv})
                cm = confusion_matrix(yte, yp, labels=CLASSES)
                for i, t in enumerate(CLASSES):
                    for j, pc in enumerate(CLASSES):
                        cms.append({**tag, "true": t, "pred": pc, "count": int(cm[i, j])})
                params.append({**tag, "best_params": str(gs.best_params_)})
                preds.append(pd.DataFrame({**tag, "infra": k.infra.iloc[te].to_numpy(),
                                           "config": k.config.iloc[te].to_numpy(),
                                           "run": k.run.iloc[te].to_numpy(), "y_true": yte, "y_pred": yp}))
                clf = model.named_steps["clf"]
                # cost metrics + importances: primary split, full data only
                if split == "loso" and subset == "all":
                    f_path = TMP / f"{name}_{norm}_{fi}.joblib"
                    joblib.dump(model, f_path)
                    rows_df = [Xte.iloc[[i]] for i in range(min(200, len(Xte)))]
                    Zte = model[:-1].transform(Xte.iloc[:200])
                    rows_np = [Zte[[i]] for i in range(len(Zte))]
                    costs.append({**tag, "train_time_s": gs.refit_time_, "search_time_s": search_s,
                                  "size_kb": f_path.stat().st_size / 1024,
                                  "param_count": param_count(clf), "node_count": node_count(clf),
                                  "infer_ms_pipeline": single_sample_ms(model.predict, rows_df),
                                  "infer_ms_model_only": single_sample_ms(clf.predict, rows_np)})
                    if name in ("tree", "forest"):
                        for fc, v in zip(FEATURE_COLS, clf.feature_importances_):
                            imps.append({**tag, "feature": fc, "kind": "impurity_importance", "class": "",
                                         "value": v})
                    if name == "logreg":
                        for ci, c in enumerate(clf.classes_):
                            for fc, v in zip(FEATURE_COLS, clf.coef_[ci]):
                                imps.append({**tag, "feature": fc, "kind": "std_coef", "class": c, "value": v})
                print(f"{split:4s} {subset:5s} fold{fi} {norm} {name:8s} macroF1={metrics[-1]['macro_f1']:.3f} "
                      f"({search_s:.1f}s) {gs.best_params_}", flush=True)

pd.DataFrame(metrics).to_csv(OUT / "fold_metrics.csv", index=False)
pd.DataFrame(cms).to_csv(OUT / "confusion_matrices.csv", index=False)
pd.DataFrame(params).to_csv(OUT / "best_params.csv", index=False)
pd.DataFrame(costs).to_csv(OUT / "cost.csv", index=False)
pd.DataFrame(imps).to_csv(OUT / "feature_importance.csv", index=False)
pd.concat(preds).to_csv(OUT / "predictions.csv", index=False)
print("done")
