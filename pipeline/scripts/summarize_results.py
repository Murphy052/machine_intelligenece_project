"""Summarize results/*.csv into tables (markdown to reports/results_tables.md, csv to results/).
Usage: .venv/Scripts/python -I scripts/summarize_results.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd

from src.features import FEATURE_COLS, load_features
from src.normalization import PerServerScaler
from src.splits import leave_one_server_out

R = ROOT / "results"
m = pd.read_csv(R / "fold_metrics.csv")
cm = pd.read_csv(R / "confusion_matrices.csv")
cost = pd.read_csv(R / "cost.csv")
imp = pd.read_csv(R / "feature_importance.csv")
bp = pd.read_csv(R / "best_params.csv")
MODELS = ["majority", "logreg", "tree", "forest", "mlp"]
CL = ["cpu", "memory", "disk"]
out = []


def md(df, floatfmt=3):
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else f"{v:.{floatfmt}f}")
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def h(t):
    out.append(f"\n### {t}\n")


# ---- mean/std of every metric
met_cols = ["accuracy", "macro_f1", "balanced_acc"] + [f"{p}_{c}" for p in ("prec", "rec") for c in CL] + ["fold_majority_acc"]
agg = m.groupby(["split", "subset", "norm", "model"])[met_cols].agg(["mean", "std"])
agg.columns = [f"{a}_{b}" for a, b in agg.columns]
agg.reset_index().to_csv(R / "summary_metrics.csv", index=False)


def pm(split, subset, norm, model, col="macro_f1"):
    s = m[(m.split == split) & (m.subset == subset) & (m.norm == norm) & (m.model == model)][col]
    return f"{s.mean():.3f} ± {s.std():.3f}" if len(s) else ""


# ---- 1. summary table
h("Summary: macro-F1 mean ± std over folds (all 4,759 runs)")
c = cost[cost.norm == "A"].groupby("model")[["train_time_s", "size_kb", "param_count", "node_count",
                                             "infer_ms_pipeline", "infer_ms_model_only"]].mean()
rows = []
for mod in MODELS:
    rows.append({"model": mod,
                 **{f"{sp}_{n}": pm(sp, "all", n, mod) for sp in ("loso", "lco", "grs") for n in ("A", "B")},
                 "train_s": c.loc[mod, "train_time_s"], "size_KB": c.loc[mod, "size_kb"],
                 "params": "" if pd.isna(c.loc[mod, "param_count"]) else int(c.loc[mod, "param_count"]),
                 "nodes": "" if pd.isna(c.loc[mod, "node_count"]) else int(c.loc[mod, "node_count"]),
                 "infer_ms_pipeline": c.loc[mod, "infer_ms_pipeline"],
                 "infer_ms_model": c.loc[mod, "infer_ms_model_only"]})
S = pd.DataFrame(rows); S.to_csv(R / "summary_table.csv", index=False); out.append(md(S, 3))

h("Cost metrics, normalization B (LOSO mean over folds)")
cB = cost[cost.norm == "B"].groupby("model")[["train_time_s", "size_kb", "param_count", "node_count",
                                              "infer_ms_pipeline", "infer_ms_model_only"]].mean().reindex(MODELS)
out.append(md(cB.reset_index(), 3))

h("Accuracy and balanced accuracy, mean over folds")
rows = []
for mod in MODELS:
    rows.append({"model": mod, **{f"{sp}_{n}_{k}": pm(sp, "all", n, mod, col)
                                  for sp in ("loso", "lco", "grs") for n in ("A", "B")
                                  for k, col in (("acc", "accuracy"), ("bal", "balanced_acc"))}})
out.append(md(pd.DataFrame(rows)))

h("Sensitivity: runs < 10 s excluded (4,692 runs) vs all runs, macro-F1")
rows = []
for mod in MODELS:
    rows.append({"model": mod, **{f"{sp}_{n}_{sub}": pm(sp, sub, n, mod)
                                  for sp in ("loso", "lco") for n in ("A", "B") for sub in ("all", "ge10s")}})
out.append(md(pd.DataFrame(rows)))

# ---- 2. per-fold LOSO
h("Per-fold leave-one-server-out, macro-F1 (A = none / B = per-server)")
L = m[(m.split == "loso") & (m.subset == "all")]
pf = L.pivot_table(index="held_out", columns=["model", "norm"], values="macro_f1")
pf.columns = [f"{a}_{b}" for a, b in pf.columns]
pf = pf[[f"{mo}_{n}" for mo in MODELS for n in ("A", "B")]]
maj = L.groupby("held_out")[["fold_majority_acc", "n_test"]].first()
pf = maj.join(pf).reset_index(); pf.to_csv(R / "loso_per_fold_macro_f1.csv", index=False)
out.append(md(pf))
h("Per-fold leave-one-server-out, accuracy / balanced accuracy, norm A")
for col in ("accuracy", "balanced_acc"):
    t = L[L.norm == "A"].pivot_table(index="held_out", columns="model", values=col)[MODELS]
    out.append(f"\n{col}:\n\n" + md(t.reset_index()))
h("Per-fold leave-one-server-out, per-class recall, norm A")
t = L[L.norm == "A"].pivot_table(index=["held_out"], columns="model", values=[f"rec_{c}" for c in CL])
t = t.reindex(columns=[(f"rec_{c}", mo) for mo in MODELS for c in CL])
t.columns = [f"{mo}:{r.split('_')[1]}" for r, mo in t.columns]
out.append(md(t.reset_index()))

h("Per-fold leave-config-out, macro-F1")
Lc = m[(m.split == "lco") & (m.subset == "all")]
pc = Lc.pivot_table(index="fold", columns=["model", "norm"], values="macro_f1")
pc.columns = [f"{a}_{b}" for a, b in pc.columns]
pc = pc[[f"{mo}_{n}" for mo in MODELS for n in ("A", "B")]]
pc = Lc.groupby("fold")[["held_out", "fold_majority_acc"]].first().join(pc).reset_index()
out.append(md(pc))

# ---- 3. best model confusion matrices
best = (m[(m.split == "loso") & (m.subset == "all")].groupby(["model", "norm"]).macro_f1.mean().idxmax())
h(f"Best model on primary split (LOSO, mean macro-F1): {best[0]} / norm {best[1]}")
for sp in ("loso", "lco", "grs"):
    sub = cm[(cm.split == sp) & (cm.subset == "all") & (cm.model == best[0]) & (cm.norm == best[1])]
    tot = sub.pivot_table(index="true", columns="pred", values="count", aggfunc="sum").reindex(index=CL, columns=CL)
    out.append(f"\n{sp} — summed over folds (rows = true, cols = predicted):\n\n" + md(tot.reset_index()))
    if sp == "loso":
        for f, g in sub.groupby("held_out"):
            t = g.pivot_table(index="true", columns="pred", values="count").reindex(index=CL, columns=CL)
            out.append(f"\nloso, held out {f}:\n\n" + md(t.reset_index()))
cm_sum = cm[cm.subset == "all"].groupby(["split", "norm", "model", "true", "pred"])["count"].sum().reset_index()
cm_sum.to_csv(R / "confusion_matrices_summed.csv", index=False)

h("Best hyperparameters chosen by inner CV (LOSO, all runs)")
t = bp[(bp.split == "loso") & (bp.subset == "all")].pivot_table(index=["model", "norm"], columns="held_out",
                                                                values="best_params", aggfunc="first")
out.append(md(t.reset_index()))
h("Inner-CV macro-F1 (train-side estimate) vs outer test macro-F1, mean over folds")
t = m[m.subset == "all"].groupby(["split", "norm", "model"])[["inner_cv_macro_f1", "macro_f1"]].mean().reset_index()
out.append(md(t))
out.append(f"\nConvergence warnings during refits: {int(m.convergence_warnings_refit.sum())}")

# ---- feature importance (LOSO, all runs)
h("Feature importance, LOSO, mean over 5 folds (top 12)")
L = imp[(imp.split == "loso") & (imp.subset == "all")]
fi = []
for norm in ("A", "B"):
    for mod in ("tree", "forest"):
        s = L[(L.model == mod) & (L.norm == norm)].groupby("feature").value.agg(["mean", "std"]).sort_values("mean", ascending=False)
        s["model"], s["norm"] = mod, norm; fi.append(s.reset_index())
    lr = L[(L.model == "logreg") & (L.norm == norm)]
    s = lr.assign(a=lr.value.abs()).groupby(["feature", "fold"]).a.mean().groupby("feature").agg(["mean", "std"])
    s = s.sort_values("mean", ascending=False); s["model"], s["norm"] = "logreg_mean_abs_coef", norm
    fi.append(s.reset_index())
FI = pd.concat(fi); FI.to_csv(R / "feature_importance_summary.csv", index=False)
for (mod, norm), g in FI.groupby(["model", "norm"], sort=False):
    out.append(f"\n{mod}, norm {norm}:\n\n" + md(g.head(12)[["feature", "mean", "std"]], 4))
lrc = L[(L.model == "logreg") & (L.norm == "A")].groupby(["feature", "class"]).value.mean().unstack()[CL]
lrc = lrc.reindex(lrc.abs().max(axis=1).sort_values(ascending=False).index).head(12)
out.append("\nlogreg standardized coefficients per class (norm A, mean over folds, top 12 by max |coef|):\n\n"
           + md(lrc.reset_index(), 3))

# ---- diagnostic: norm B train/test shift under LOSO
h("Diagnostic: norm B under LOSO — feature location after scaling (train ~0 by construction)")
X, keys = load_features(ROOT / "data/features.parquet", ROOT / "data/run_table.parquet")
rows = []
for tr, te in leave_one_server_out(keys):
    sc = PerServerScaler(unseen="global").fit(X.iloc[tr], keys.infra.iloc[tr])
    Zte = sc.transform(X.iloc[te], keys.infra.iloc[te])
    Ztr = sc.transform(X.iloc[tr], keys.infra.iloc[tr])
    rows.append({"held_out": keys.infra.iloc[te].iloc[0],
                 "train_median_|mean_z|": float(Ztr.mean().abs().median()),
                 "test_median_|mean_z|": float(Zte.mean().abs().median()),
                 "test_max_|mean_z|": float(Zte.mean().abs().max()),
                 "test_median_std_z": float(Zte.std().median()),
                 "worst_feature": Zte.mean().abs().idxmax()})
out.append(md(pd.DataFrame(rows)))

(ROOT / "reports" / "results_tables.md").write_text("\n".join(out), encoding="utf-8")
sys.stdout.reconfigure(encoding="utf-8")  # tables contain non-ASCII (Δ, ±)
print("\n".join(out))
