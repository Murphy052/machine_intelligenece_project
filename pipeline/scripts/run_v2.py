"""v2 experiments. Writes results_v2/ only (v1 results/ untouched).

  LOSO: inner CV = leave-one-SERVER-out on the 4 training servers (LeaveOneGroupOut, groups=infra).
        Norms: A (none), B (per_server/global, v1 variant, reference only), C (self, transductive).
  LCO : inner CV unchanged from v1 (StratifiedGroupKFold(5), groups=config, seed 0). Norms A, B.
  Class weighting: for logreg/tree/forest, each fold's selected hyperparameters are reused with
        clf__class_weight="balanced" (refit on the same outer train). MLPClassifier has no class_weight.
  Diagnostic: LOSO, norm A, logreg without the 3 memory_util_gb__* features (same inner CV).
Hyperparameters are selected only on outer TRAIN data. Usage: .venv/Scripts/python -I scripts/run_v2.py [--smoke]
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
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut, StratifiedGroupKFold, cross_val_score

from src.features import FEATURE_COLS, load_features
from src.models import SEED, make_models, node_count, param_count
from src.splits import leave_config_out, leave_one_server_out

CLASSES = ["cpu", "memory", "disk"]
SMOKE = "--smoke" in sys.argv
OUT = ROOT / ("results_v2_smoke" if SMOKE else "results_v2")
OUT.mkdir(exist_ok=True)
TMP = OUT / "_models"; TMP.mkdir(exist_ok=True)
MEM_COLS = [c for c in FEATURE_COLS if c.startswith("memory_util_gb__")]

X_feat, keys = load_features(ROOT / "data/features.parquet", ROOT / "data/run_table.parquet")
X = X_feat.assign(infra=keys["infra"].to_numpy())
y = keys["class"].to_numpy()

NORM_MODE = {"A": "none", "B": "per_server", "C": "self"}
PLAN = [
    # split, folds, norms, inner-cv kind
    ("loso", list(leave_one_server_out(keys)), ["A", "B", "C"], "server"),
    ("lco", list(leave_config_out(keys, n_splits=5, seed=0)), ["A", "B"], "config"),
]
BALANCE = {"logreg", "tree", "forest"}


def inner_cv(kind, tr):
    if kind == "server":
        return LeaveOneGroupOut(), keys.infra.iloc[tr].to_numpy()
    return StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED), keys.config.iloc[tr].to_numpy()


def fold_label(split, te):
    k = keys.iloc[te]
    if split == "loso":
        return k.infra.iloc[0]
    return ",".join(sorted(k.config.unique(), key=lambda c: (c.split("-")[0], int(c.split("-")[1]))))


def single_sample_ms(fn, rows, n=1000):
    for r in rows[:20]:
        fn(r)
    t = time.perf_counter()
    for i in range(n):
        fn(rows[i % len(rows)])
    return (time.perf_counter() - t) / n * 1e3


metrics, cms, params, costs, imps, preds = [], [], [], [], [], []


def evaluate(model, tr, te, tag, inner_score, refit_s, search_s, do_cost):
    Xte, yte, ytr = X.iloc[te], y[te], y[tr]
    yp = model.predict(Xte)  # mode "self": the held-out server is scaled with stats of this test batch
    maj = pd.Series(ytr).value_counts().idxmax()
    p, r, f, s = precision_recall_fscore_support(yte, yp, labels=CLASSES, zero_division=0)
    metrics.append({**tag, "n_train": len(tr), "n_test": len(te), "accuracy": accuracy_score(yte, yp),
                    "macro_f1": f1_score(yte, yp, labels=CLASSES, average="macro", zero_division=0),
                    "balanced_acc": balanced_accuracy_score(yte, yp),
                    **{f"prec_{c}": p[i] for i, c in enumerate(CLASSES)},
                    **{f"rec_{c}": r[i] for i, c in enumerate(CLASSES)},
                    **{f"support_{c}": int(s[i]) for i, c in enumerate(CLASSES)},
                    "fold_majority_class": maj, "fold_majority_acc": float((yte == maj).mean()),
                    "inner_cv_macro_f1": inner_score})
    cm = confusion_matrix(yte, yp, labels=CLASSES)
    for i, t in enumerate(CLASSES):
        for j, pc in enumerate(CLASSES):
            cms.append({**tag, "true": t, "pred": pc, "count": int(cm[i, j])})
    preds.append(pd.DataFrame({**tag, "infra": keys.infra.iloc[te].to_numpy(), "config": keys.config.iloc[te].to_numpy(),
                               "run": keys.run.iloc[te].to_numpy(), "y_true": yte, "y_pred": yp}))
    clf = model.named_steps["clf"]
    if do_cost:
        if tag["norm"] == "C":
            model.named_steps["norm"].calibrate(Xte)  # needs the unlabeled test batch, see ServerNorm
        f_path = TMP / f"{tag['model']}_{tag['norm']}_{tag['fold']}.joblib"
        joblib.dump(model, f_path)
        rows_df = [Xte.iloc[[i]] for i in range(min(200, len(Xte)))]
        Z = model[:-1].transform(Xte.iloc[:200])
        rows_np = [Z[[i]] for i in range(len(Z))]
        costs.append({**tag, "train_time_s": refit_s, "search_time_s": search_s, "size_kb": f_path.stat().st_size / 1024,
                      "param_count": param_count(clf), "node_count": node_count(clf),
                      "infer_ms_pipeline": single_sample_ms(model.predict, rows_df),
                      "infer_ms_model_only": single_sample_ms(clf.predict, rows_np)})
    if tag["split"] == "loso" and not tag["model"].startswith("diag"):
        cols = model.named_steps["norm"]._cols()
        if hasattr(clf, "feature_importances_"):
            for fc, v in zip(cols, clf.feature_importances_):
                imps.append({**tag, "feature": fc, "kind": "impurity_importance", "class": "", "value": v})
        if hasattr(clf, "coef_"):
            for ci, c in enumerate(clf.classes_):
                for fc, v in zip(cols, clf.coef_[ci]):
                    imps.append({**tag, "feature": fc, "kind": "std_coef", "class": c, "value": v})
    return metrics[-1]


def run_grid(pipe, grid, mode, tr, kind):
    cv, groups = inner_cv(kind, tr)
    gs = GridSearchCV(pipe, grid or {"norm__mode": [mode]}, scoring="f1_macro", cv=cv, n_jobs=-1,
                      refit=True, error_score="raise")
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        gs.fit(X.iloc[tr], y[tr], groups=groups)
    return gs, time.perf_counter() - t0, sum(issubclass(x.category, ConvergenceWarning) for x in w)


for split, folds, norms, kind in PLAN:
    if SMOKE:
        folds = folds[3:4] if split == "loso" else folds[:1]
    for fi_, (tr, te) in enumerate(folds):
        fi = 3 if (SMOKE and split == "loso") else fi_
        label = fold_label(split, te)
        cv, groups = inner_cv(kind, tr)
        for norm in norms:
            mode = NORM_MODE[norm]
            for name, (pipe, grid) in make_models(mode).items():
                if SMOKE and name in ("forest", "mlp"):
                    continue
                gs, search_s, nconv = run_grid(pipe, grid, mode, tr, kind)
                tag = dict(split=split, norm=norm, model=name, class_weight="none", fold=fi, held_out=label)
                r = evaluate(gs.best_estimator_, tr, te, tag, gs.best_score_, gs.refit_time_, search_s, split == "loso")
                r["convergence_warnings_refit"] = nconv
                params.append({**tag, "best_params": str(gs.best_params_)})
                print(f"{split} f{fi} {norm} {name:8s} F1={r['macro_f1']:.3f} inner={gs.best_score_:.3f} {gs.best_params_}", flush=True)
                if name in BALANCE:
                    bal = clone(gs.best_estimator_).set_params(clf__class_weight="balanced")
                    inner_bal = float(np.mean(cross_val_score(bal, X.iloc[tr], y[tr], groups=groups, cv=cv,
                                                              scoring="f1_macro", n_jobs=-1)))
                    t0 = time.perf_counter(); bal.fit(X.iloc[tr], y[tr]); refit_s = time.perf_counter() - t0
                    tagb = {**tag, "class_weight": "balanced"}
                    rb = evaluate(bal, tr, te, tagb, inner_bal, refit_s, np.nan, split == "loso")
                    params.append({**tagb, "best_params": str(gs.best_params_) + " +balanced"})
                    print(f"{split} f{fi} {norm} {name:8s} BAL F1={rb['macro_f1']:.3f} inner={inner_bal:.3f}", flush=True)
        if split == "loso":  # diagnostic: logreg without memory_util_gb features, norm A
            pipe, grid = make_models("none", exclude=tuple(MEM_COLS))["logreg"]
            gs, search_s, _ = run_grid(pipe, grid, "none", tr, kind)
            tag = dict(split=split, norm="A", model="diag_logreg_no_mem", class_weight="none", fold=fi, held_out=label)
            r = evaluate(gs.best_estimator_, tr, te, tag, gs.best_score_, gs.refit_time_, search_s, False)
            params.append({**tag, "best_params": str(gs.best_params_)})
            print(f"{split} f{fi} A diag_no_mem F1={r['macro_f1']:.3f}", flush=True)

pd.DataFrame(metrics).to_csv(OUT / "fold_metrics.csv", index=False)
pd.DataFrame(cms).to_csv(OUT / "confusion_matrices.csv", index=False)
pd.DataFrame(params).to_csv(OUT / "best_params.csv", index=False)
pd.DataFrame(costs).to_csv(OUT / "cost.csv", index=False)
pd.DataFrame(imps).to_csv(OUT / "feature_importance.csv", index=False)
pd.concat(preds).to_csv(OUT / "predictions.csv", index=False)
print("done")
