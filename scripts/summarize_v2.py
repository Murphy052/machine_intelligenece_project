"""Summarize results_v2/ against v1 results/. Writes reports/results_v2_tables.md and results_v2/summary_*.csv.

"Within noise" rule: a change is marked within noise when |mean_new - mean_ref| < max(std_ref, std_new),
with std = standard deviation over the 5 outer folds.
Usage: .venv/Scripts/python -I scripts/summarize_v2.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
V1, V2 = ROOT / "results", ROOT / "results_v2"
m1 = pd.read_csv(V1 / "fold_metrics.csv"); m1 = m1[m1.subset == "all"].assign(class_weight="none", ver="v1")
m2 = pd.read_csv(V2 / "fold_metrics.csv").assign(ver="v2")
cm2 = pd.read_csv(V2 / "confusion_matrices.csv")
cost2 = pd.read_csv(V2 / "cost.csv")
bp2 = pd.read_csv(V2 / "best_params.csv")
MODELS = ["majority", "logreg", "tree", "forest", "mlp"]
CL = ["cpu", "memory", "disk"]
out = []


def md(df):
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else f"{v:.3f}")
    cols = [str(c) for c in df.columns]
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] +
                     ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)])


def h(t):
    out.append(f"\n### {t}\n")


def sel(m, split, norm, model, cw="none"):
    return m[(m.split == split) & (m.norm == norm) & (m.model == model) & (m.class_weight == cw)].sort_values("fold")


def ms(s):
    return f"{s.mean():.3f} ± {s.std():.3f}" if len(s) else ""


def delta(ref, new):
    if not len(ref) or not len(new):
        return ""
    d = new.mean() - ref.mean()
    noise = max(ref.std(), new.std())
    return f"{d:+.3f}" + (" (within noise)" if abs(d) < noise else "")


# ---------- paired fold wins (cited in RESULTS_V2_REPORT.md): how many of the 5 folds improved
def _f(m, sp, n, mo, cw="none", col="macro_f1"):
    return m[(m.split == sp) & (m.norm == n) & (m.model == mo) & (m.class_weight == cw)].sort_values("fold")[col].values


_rows = []
for mo in ["logreg", "tree", "forest", "mlp"]:
    for col in ["macro_f1", "balanced_acc"]:
        _rows.append(("C>A loso v2", mo, col, int((_f(m2, "loso", "C", mo, col=col) > _f(m2, "loso", "A", mo, col=col)).sum())))
        _rows.append(("A v2>v1 loso", mo, col, int((_f(m2, "loso", "A", mo, col=col) > _f(m1, "loso", "A", mo, col=col)).sum())))
        if mo != "mlp":  # MLPClassifier has no class_weight
            for sp, n in [("loso", "A"), ("loso", "C"), ("lco", "A"), ("lco", "B")]:
                _rows.append((f"bal>unw {sp} {n}", mo, col,
                              int((_f(m2, sp, n, mo, "balanced", col) > _f(m2, sp, n, mo, col=col)).sum())))
            _rows.append(("bal>unw loso A rec_memory", mo, "rec_memory",
                          int((_f(m2, "loso", "A", mo, "balanced", "rec_memory") > _f(m2, "loso", "A", mo, col="rec_memory")).sum())))
            _rows.append(("bal>=unw loso A rec_memory (ties)", mo, "rec_memory",
                          int((_f(m2, "loso", "A", mo, "balanced", "rec_memory") == _f(m2, "loso", "A", mo, col="rec_memory")).sum())))
pd.DataFrame(_rows, columns=["comparison", "model", "metric", "folds_improved_of_5"]).to_csv(V2 / "paired_fold_wins.csv", index=False)

# ---------- 0. LCO reproduction check (v2 uses the same inner CV as v1)
h("Check: LCO v2 reproduces v1 (same inner CV, same seeds)")
rows = []
for norm in ("A", "B"):
    for mod in MODELS:
        a, b = sel(m1, "lco", norm, mod), sel(m2, "lco", norm, mod)
        rows.append({"norm": norm, "model": mod, "max_abs_diff_macro_f1": float(np.abs(a.macro_f1.values - b.macro_f1.values).max())})
out.append(md(pd.DataFrame(rows)))

# ---------- 1. inner CV vs test
h("Task 1: inner-CV vs outer-test macro-F1 under LOSO (mean over 5 folds)")
rows = []
for norm in ("A", "B", "C"):
    for mod in MODELS:
        for ver, m, inner in (("v1", m1, "config-grouped"), ("v2", m2, "server-LOSO")):
            s = sel(m, "loso", norm, mod)
            if not len(s):
                continue
            rows.append({"norm": norm, "model": mod, "version": ver, "inner_cv": inner,
                         "inner_macro_f1": s.inner_cv_macro_f1.mean(), "test_macro_f1": s.macro_f1.mean(),
                         "gap_inner_minus_test": (s.inner_cv_macro_f1 - s.macro_f1).mean(),
                         "test_std": s.macro_f1.std()})
T1 = pd.DataFrame(rows); T1.to_csv(V2 / "summary_inner_vs_test.csv", index=False); out.append(md(T1))
h("Task 1: per-fold inner vs test, LOSO norm A, v2")
s = m2[(m2.split == "loso") & (m2.norm == "A") & (m2.class_weight == "none")]
out.append(md(s.pivot_table(index="held_out", columns="model", values=["inner_cv_macro_f1", "macro_f1"])
              .swaplevel(axis=1).sort_index(axis=1).pipe(lambda d: d.set_axis([f"{a}:{b}" for a, b in d.columns], axis=1))
              .reset_index()))

# ---------- main table
for metric in ("macro_f1", "balanced_acc"):
    h(f"Main table: {metric}, mean ± std over 5 folds (unweighted models)")
    rows = []
    for mod in MODELS:
        r1A, r2A = sel(m1, "loso", "A", mod)[metric], sel(m2, "loso", "A", mod)[metric]
        r2C, r2B = sel(m2, "loso", "C", mod)[metric], sel(m2, "loso", "B", mod)[metric]
        rows.append({"model": mod, "LOSO_A_v1": ms(r1A), "LOSO_A_v2": ms(r2A), "Δ A v2−v1": delta(r1A, r2A),
                     "LOSO_C_v2 (transductive)": ms(r2C), "Δ C−A (v2)": delta(r2A, r2C),
                     "LOSO_B_v2 (ref only)": ms(r2B),
                     "LCO_A": ms(sel(m2, "lco", "A", mod)[metric]), "LCO_B": ms(sel(m2, "lco", "B", mod)[metric])})
    T = pd.DataFrame(rows); T.to_csv(V2 / f"summary_{metric}.csv", index=False); out.append(md(T))

# ---------- class weighting
h("Task 3: class_weight='balanced' vs unweighted (same per-fold hyperparameters)")
rows = []
for split, norms in (("loso", ("A", "B", "C")), ("lco", ("A", "B"))):
    for norm in norms:
        for mod in ("logreg", "tree", "forest"):
            u, b = sel(m2, split, norm, mod), sel(m2, split, norm, mod, "balanced")
            row = {"split": split, "norm": norm, "model": mod,
                   "macro_f1 unw → bal": f"{u.macro_f1.mean():.3f} → {b.macro_f1.mean():.3f}", "Δ macro_f1": delta(u.macro_f1, b.macro_f1),
                   "bal_acc unw → bal": f"{u.balanced_acc.mean():.3f} → {b.balanced_acc.mean():.3f}", "Δ bal_acc": delta(u.balanced_acc, b.balanced_acc)}
            for c in CL:
                row[f"rec_{c} unw → bal"] = f"{u[f'rec_{c}'].mean():.3f} → {b[f'rec_{c}'].mean():.3f}"
                row[f"Δ rec_{c}"] = delta(u[f"rec_{c}"], b[f"rec_{c}"])
            rows.append(row)
T3 = pd.DataFrame(rows); T3.to_csv(V2 / "summary_class_weight.csv", index=False); out.append(md(T3))
h("Task 3: memory recall per fold, LOSO norm A, unweighted vs balanced")
s = m2[(m2.split == "loso") & (m2.norm == "A") & m2.model.isin(["logreg", "tree", "forest"])]
out.append(md(s.pivot_table(index="held_out", columns=["model", "class_weight"], values="rec_memory")
              .pipe(lambda d: d.set_axis([f"{a}:{b}" for a, b in d.columns], axis=1)).reset_index()))

# ---------- per-class recall
h("Per-class recall, mean ± std over folds (unweighted)")
rows = []
for split, norms in (("loso", ("A", "C", "B")), ("lco", ("A", "B"))):
    for norm in norms:
        for mod in MODELS:
            s = sel(m2, split, norm, mod)
            rows.append({"split": split, "norm": norm, "model": mod, **{f"rec_{c}": ms(s[f"rec_{c}"]) for c in CL}})
out.append(md(pd.DataFrame(rows)))

# ---------- per-fold LOSO
for metric in ("macro_f1", "balanced_acc"):
    h(f"Per-fold LOSO {metric} (v2; A, C, B=ref; u = unweighted, b = balanced)")
    s = m2[(m2.split == "loso") & ~m2.model.str.startswith("diag")]
    p = s.pivot_table(index="held_out", columns=["model", "norm", "class_weight"], values=metric)
    order = [(mo, n, cw) for mo in MODELS for n in ("A", "C", "B") for cw in ("none", "balanced") if (mo, n, cw) in p.columns]
    p = p[order]; p.columns = [f"{a}_{b}{'' if c == 'none' else '_bal'}" for a, b, c in p.columns]
    maj = s.groupby("held_out")[["fold_majority_acc"]].first()
    P = maj.join(p).reset_index(); P.to_csv(V2 / f"loso_per_fold_{metric}.csv", index=False); out.append(md(P))
for metric in ("macro_f1", "balanced_acc"):
    h(f"Per-fold LCO {metric} (v2)")
    s = m2[m2.split == "lco"]
    p = s.pivot_table(index="fold", columns=["model", "norm", "class_weight"], values=metric)
    order = [(mo, n, cw) for mo in MODELS for n in ("A", "B") for cw in ("none", "balanced") if (mo, n, cw) in p.columns]
    p = p[order]; p.columns = [f"{a}_{b}{'' if c == 'none' else '_bal'}" for a, b, c in p.columns]
    out.append(md(s.groupby("fold")[["fold_majority_acc"]].first().join(p).reset_index()))

# ---------- cost
h("Cost metrics, LOSO v2 (mean over 5 folds)")
c = cost2.groupby(["norm", "model", "class_weight"])[["train_time_s", "search_time_s", "size_kb", "param_count", "node_count",
                                                       "infer_ms_pipeline", "infer_ms_model_only"]].mean().reset_index()
c.to_csv(V2 / "summary_cost.csv", index=False); out.append(md(c))

# ---------- diagnostic
h("Task 5 diagnostic: logreg (LOSO, norm A, v2 inner CV) with vs without memory_util_gb__* features")
a, d = sel(m2, "loso", "A", "logreg"), sel(m2, "loso", "A", "diag_logreg_no_mem")
D = a[["held_out", "macro_f1", "balanced_acc", "accuracy"] + [f"rec_{c}" for c in CL]].merge(
    d[["held_out", "macro_f1", "balanced_acc", "accuracy"] + [f"rec_{c}" for c in CL]], on="held_out", suffixes=("_with", "_without_mem"))
out.append(md(D))
for mod in ("logreg", "diag_logreg_no_mem"):
    t = cm2[(cm2.split == "loso") & (cm2.norm == "A") & (cm2.model == mod) & (cm2.class_weight == "none") & (cm2.held_out == "Infra-D")]
    t = t.pivot_table(index="true", columns="pred", values="count").reindex(index=CL, columns=CL).astype(int)
    out.append(f"\nInfra-D confusion, {mod} (rows true, cols pred):\n\n" + md(t.reset_index()))

# ---------- best model confusion (by LOSO A v2 mean macro-F1, unweighted, non-transductive)
s = m2[(m2.split == "loso") & (m2.norm == "A") & (m2.class_weight == "none") & ~m2.model.str.startswith("diag")]
best = s.groupby("model").macro_f1.mean().idxmax()
h(f"Confusion matrices, best non-transductive model on LOSO v2 (norm A): {best}; and same model under C")
for norm in ("A", "C"):
    t = cm2[(cm2.split == "loso") & (cm2.norm == norm) & (cm2.model == best) & (cm2.class_weight == "none")]
    for f, g in [("all folds", t)] + list(t.groupby("held_out")):
        tt = g.pivot_table(index="true", columns="pred", values="count", aggfunc="sum").reindex(index=CL, columns=CL).astype(int)
        out.append(f"\nnorm {norm}, {f}:\n\n" + md(tt.reset_index()))

h("Selected hyperparameters, LOSO v2 (unweighted)")
t = bp2[(bp2.split == "loso") & (bp2.class_weight == "none")].pivot_table(index=["model", "norm"], columns="held_out", values="best_params", aggfunc="first")
out.append(md(t.reset_index()))
out.append(f"\nConvergence warnings in refits: {int(m2.convergence_warnings_refit.fillna(0).sum())}")

(ROOT / "reports" / "results_v2_tables.md").write_text("\n".join(out), encoding="utf-8")
sys.stdout.reconfigure(encoding="utf-8")  # tables contain non-ASCII (Δ, ±)
print("\n".join(out))
