"""v3 summary: calibration robustness, class-mix, seed noise, paired comparisons, figures.
Inputs: results_v2/ (seed-0 per-fold metrics, cost, confusion), results_v3/ (calibration, seeds).
Outputs: results_v3/*.csv, reports/results_v3_tables.md, figures/*.png
Usage: .venv/Scripts/python -I scripts/summarize_v3.py
"""
import itertools
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
V2, V3, FIG = ROOT / "results_v2", ROOT / "results_v3", ROOT / "figures"
FIG.mkdir(exist_ok=True)
CL = ["cpu", "memory", "disk"]
MODELS = ["logreg", "tree", "forest", "mlp"]
SERVERS = ["Infra-A", "Infra-B", "Infra-C", "Infra-D", "Infra-E"]
out = []


def md(df, nd=3):
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else f"{v:.{nd}f}")
    cols = [str(c) for c in df.columns]
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] +
                     ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)])


def h(t):
    out.append(f"\n### {t}\n")


m2 = pd.read_csv(V2 / "fold_metrics.csv")
m2 = m2[(m2.split == "loso") & (m2.class_weight == "none")]
cal = pd.read_csv(V3 / "calibration_metrics.csv")
sd = pd.read_csv(V3 / "seed_metrics.csv")

# ------------------------------------------------------------- 1. calibration size
h("Task 1: normalization C with a calibration subset of size k (random, unlabeled), LOSO")
r = cal[cal.calib == "random"]
for metric in ("macro_f1", "balanced_acc"):
    g = r.groupby(["model", "k", "held_out"])[metric].agg(["mean", "std"]).reset_index()
    g["cell"] = g.apply(lambda x: f"{x['mean']:.3f} ± {0 if pd.isna(x['std']) else x['std']:.3f}", axis=1)
    p = g.pivot_table(index=["model", "k"], columns="held_out", values="cell", aggfunc="first")
    # average over folds: per draw, average the 5 folds; then mean/std over draws (k=all: 1 draw)
    per_draw = r.groupby(["model", "k", "draw"])[metric].mean()
    avg = per_draw.groupby(["model", "k"]).agg(["mean", "std"])
    fold_std = r.groupby(["model", "k", "held_out"])[metric].mean().groupby(["model", "k"]).std()
    p["fold-avg mean ± std over draws"] = [f"{avg.loc[i, 'mean']:.3f} ± {0 if pd.isna(avg.loc[i, 'std']) else avg.loc[i, 'std']:.3f}" for i in p.index]
    p["std over folds"] = [f"{fold_std.loc[i]:.3f}" for i in p.index]
    p = p.reindex([(mo, k) for mo in MODELS for k in ("10", "30", "100", "all")])
    p.reset_index().to_csv(V3 / f"calibration_size_{metric}.csv", index=False)
    out.append(f"\n{metric} (cells: mean ± std over 10 draws; k=all is a single deterministic draw):\n\n" + md(p.reset_index()))
z = r.groupby("k").n_zero_std_features.agg(["mean", "max"])
out.append("\nfeatures with zero std in the calibration subset (scaled by 1/1e-12 -> extreme values):\n\n" + md(z.reset_index()))
zf = r[r.model == "mlp"].groupby(["k", "held_out"]).n_zero_std_features.mean().unstack()
out.append("\nzero-std features per server (mean over draws):\n\n" + md(zf.reset_index(), 1))

# ------------------------------------------------------------- 2. class mix
h("Task 2: k = 30 calibration from a single class vs random k = 30, LOSO")
c = cal[(cal.k == "30")]
rows = []
for metric in ("macro_f1", "balanced_acc"):
    g = c.groupby(["model", "calib", "held_out"])[metric].mean().unstack("held_out")[SERVERS]
    g["mean_over_folds"] = g.mean(axis=1)
    base = g.xs("random", level="calib")["mean_over_folds"]
    g["delta_vs_random"] = [g.loc[(mo, cb), "mean_over_folds"] - base.loc[mo] for mo, cb in g.index]
    g["folds_below_random"] = [int((g.loc[(mo, cb), SERVERS] < g.loc[(mo, "random"), SERVERS]).sum()) for mo, cb in g.index]
    g = g.reindex([(mo, cb) for mo in MODELS for cb in ("random", "only_cpu", "only_memory", "only_disk")])
    g.reset_index().to_csv(V3 / f"class_mix_{metric}.csv", index=False)
    out.append(f"\n{metric} (mean over 10 draws per fold):\n\n" + md(g.reset_index()))
rec = c.groupby(["model", "calib"])[[f"rec_{x}" for x in CL]].mean().reindex(
    [(mo, cb) for mo in MODELS for cb in ("random", "only_cpu", "only_memory", "only_disk")])
out.append("\nper-class recall, mean over folds and draws:\n\n" + md(rec.reset_index()))
out.append("\nzero-std features in single-class subsets (mean): " +
           str(c.groupby("calib").n_zero_std_features.mean().round(2).to_dict()))

# ------------------------------------------------------------- 3. seeds
h("Task 3: seed noise (MLP, forest; LOSO; A and C; seeds 0-4; full v2 procedure per seed)")
chk = sd[sd.seed == 0].merge(m2[["norm", "model", "fold", "macro_f1"]], on=["norm", "model", "fold"], suffixes=("", "_v2"))
out.append(f"seed-0 reproduces v2: max |diff| = {float((chk.macro_f1 - chk.macro_f1_v2).abs().max()):.2e}\n")
rows = []
for metric in ("macro_f1", "balanced_acc"):
    for (norm, mo), g in sd.groupby(["norm", "model"]):
        per_fold_seed_std = g.groupby("held_out")[metric].std()
        per_seed_fold_std = g.groupby("seed")[metric].std()
        seed_avg = g.groupby("held_out")[metric].mean()
        overall_per_seed = g.groupby("seed")[metric].mean()
        rows.append({"metric": metric, "norm": norm, "model": mo,
                     "mean (all seeds, folds)": g[metric].mean(),
                     "std across seeds, within fold (mean over folds)": per_fold_seed_std.mean(),
                     "max within-fold seed std": per_fold_seed_std.max(),
                     "std across folds (mean over seeds)": per_seed_fold_std.mean(),
                     "std across folds of seed-avg": seed_avg.std(),
                     "std of 5-fold mean across seeds": overall_per_seed.std(),
                     "min..max of 5-fold mean over seeds": f"{overall_per_seed.min():.3f}..{overall_per_seed.max():.3f}"})
S = pd.DataFrame(rows); S.to_csv(V3 / "seed_noise_summary.csv", index=False); out.append(md(S))
for metric in ("macro_f1",):
    p = sd.pivot_table(index=["norm", "model", "held_out"], columns="seed", values=metric)
    p["std_over_seeds"] = p.std(axis=1)
    out.append(f"\nper fold x seed {metric}:\n\n" + md(p.reset_index()))
hp = sd.groupby(["norm", "model", "held_out"]).best_params.nunique().rename("distinct_selected_params").reset_index()
out.append("\nnumber of distinct hyperparameter settings selected across the 5 seeds:\n\n" +
           md(hp.pivot_table(index=["norm", "model"], columns="held_out", values="distinct_selected_params").reset_index(), 0))

# ------------------------------------------------------------- 4. paired comparisons
h("Task 4: paired per-fold comparisons (LOSO, 5 folds)")
out.append("Method: d_f = score_X(fold f) - score_Y(fold f). Reported: per-fold d, mean, folds won by X, exact two-sided "
           "sign-flip permutation p over the 2^5 = 32 sign patterns (smallest possible p = 0.0625, so no comparison can "
           "reach p < 0.05 with 5 folds), and a paired-t 95% CI (assumes normal differences; weak with n = 5).\n")


def paired(a, b):
    d = np.asarray(a) - np.asarray(b)
    signs = np.array(list(itertools.product([1, -1], repeat=len(d))))
    perm = np.abs((signs * np.abs(d)).mean(axis=1))
    p = float((perm >= abs(d.mean()) - 1e-12).mean())
    ci = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=stats.sem(d)) if d.std() > 0 else (d.mean(), d.mean())
    return d, p, ci


def score_table(source):
    """source: 'seed0' -> v2 results for all 4 models; 'seedavg' -> mean over 5 seeds (mlp, forest only)."""
    if source == "seed0":
        t = m2[m2.model.isin(MODELS + ["majority"])]
        return {(n, mo, met): t[(t.norm == n) & (t.model == mo)].set_index("held_out")[met].reindex(SERVERS)
                for n in ("A", "C") for mo in MODELS + ["majority"] for met in ("macro_f1", "balanced_acc")}
    g = sd.groupby(["norm", "model", "held_out"])[["macro_f1", "balanced_acc"]].mean()
    return {(n, mo, met): g.loc[(n, mo)][met].reindex(SERVERS) for n in ("A", "C") for mo in ("mlp", "forest")
            for met in ("macro_f1", "balanced_acc")}


rows = []
for source in ("seed0", "seedavg"):
    T = score_table(source)
    mods = MODELS if source == "seed0" else ["mlp", "forest"]
    comps = [(f"{mo}: C − A", (("C", mo), ("A", mo))) for mo in mods]
    for n in ("A", "C"):
        comps += [(f"{a} − {b} (norm {n})", ((n, a), (n, b))) for a, b in itertools.combinations(mods, 2)]
        if source == "seed0":
            comps += [(f"{a} − majority (norm {n})", ((n, a), (n, "majority"))) for a in mods]
    for met in ("macro_f1", "balanced_acc"):
        for label, (x, yy) in comps:
            d, p, ci = paired(T[(*x, met)], T[(*yy, met)])
            rows.append({"scores": source, "metric": met, "comparison": label,
                         **{s: d[i] for i, s in enumerate(SERVERS)}, "mean_d": d.mean(),
                         "folds_won": f"{int((d > 0).sum())}/5" + (f" ({int((d == 0).sum())} tie)" if (d == 0).any() else ""),
                         "sign_flip_p": p, "t_CI95": f"[{ci[0]:+.3f}, {ci[1]:+.3f}]",
                         "CI_excludes_0": bool(ci[0] > 0 or ci[1] < 0)})
P = pd.DataFrame(rows); P.to_csv(V3 / "paired_comparisons.csv", index=False)
for (src, met), g in P.groupby(["scores", "metric"], sort=False):
    out.append(f"\nscores = {src}, metric = {met}:\n\n" + md(g.drop(columns=["scores", "metric"])))

# ------------------------------------------------------------- 5. figures
INK, INK2, MUTED, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
COL_A, COL_C = "#2a78d6", "#eb6834"
MODEL_COL = {"logreg": "#2a78d6", "tree": "#eb6834", "forest": "#1baf7a", "mlp": "#eda100", "majority": "#e87ba4"}
NAMES = {"logreg": "Logistic reg.", "tree": "Decision tree", "forest": "Random forest", "mlp": "MLP", "majority": "Majority"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.facecolor": SURF, "figure.facecolor": SURF,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True)


# (a) macro-F1 per model under A and C, one dot per fold
fig, ax = plt.subplots(figsize=(8, 4.6))
order = MODELS + ["majority"]
for i, mo in enumerate(order):
    for j, (n, col) in enumerate((("A", COL_A), ("C", COL_C))):
        v = m2[(m2.model == mo) & (m2.norm == n)].set_index("held_out").macro_f1.reindex(SERVERS)
        x = i + (-0.17 if n == "A" else 0.17)
        jit = np.linspace(-0.06, 0.06, 5)
        ax.scatter(x + jit, v.values, s=42, color=col, edgecolor=SURF, linewidth=1.5, zorder=3,
                   label=("A: no normalization" if n == "A" else "C: transductive per-server (needs unlabeled batch)") if i == 0 else None)
        ax.hlines(v.mean(), x - 0.12, x + 0.12, color=INK, linewidth=2, zorder=4)
        if mo == "mlp":
            for xx, vv, s in zip(x + jit, v.values, SERVERS):
                if s == "Infra-D":
                    ax.annotate("D", (xx, vv), xytext=(5, -3), textcoords="offset points", fontsize=8, color=INK2)
ax.set_xticks(range(len(order))); ax.set_xticklabels([NAMES[m] for m in order], color=INK)
ax.set_ylim(0, 1); ax.set_ylabel("Macro-F1 on held-out server")
ax.set_title("Leave-one-server-out macro-F1 per fold (dots) and mean (bar), seed 0", loc="left", color=INK, fontsize=11)
style(ax); ax.legend(frameon=False, loc="upper right", fontsize=9, labelcolor=INK2)
fig.text(0.01, 0.01, "5 folds = 5 held-out servers. 'D' marks Infra-D for the MLP. Source: results_v2/fold_metrics.csv",
         fontsize=8, color=MUTED)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(FIG / "a_macro_f1_per_fold_A_vs_C.png"); plt.close(fig)

# (b) macro-F1 vs single-sample inference time and model size (log x)
cost = pd.read_csv(V2 / "cost.csv")
cost = cost[(cost.split == "loso") & (cost.class_weight == "none") & cost.norm.isin(["A", "C"])]
cs = cost.groupby(["norm", "model"])[["infer_ms_pipeline", "size_kb"]].mean()
f1 = m2.groupby(["norm", "model"]).macro_f1.agg(["mean", "std"])
LABEL_OFF = {  # (dx, dy) in points per (model, norm), chosen to avoid collisions
    "infer_ms_pipeline": {("tree", "A"): (-8, 6), ("logreg", "A"): (-8, -10), ("mlp", "A"): (8, -6),
                          ("majority", "A"): (8, -8), ("majority", "C"): (8, 6), ("tree", "C"): (8, -10),
                          ("logreg", "C"): (-8, 8), ("mlp", "C"): (8, 6), ("forest", "A"): (8, -10),
                          ("forest", "C"): (8, 10)},
    "size_kb": {("tree", "A"): (-8, 6), ("logreg", "A"): (8, -8), ("mlp", "A"): (8, -8), ("majority", "A"): (8, -8),
                ("majority", "C"): (8, 6), ("tree", "C"): (8, -10), ("logreg", "C"): (-8, 8), ("mlp", "C"): (8, 6),
                ("forest", "A"): (8, -10), ("forest", "C"): (8, 10)},
}
fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
for ax, col, xl in ((axes[0], "infer_ms_pipeline", "Single-sample inference time, ms (log scale)"),
                    (axes[1], "size_kb", "Model size on disk, KB (log scale)")):
    for (n, mo), row in cs.iterrows():
        if mo not in MODEL_COL:
            continue
        mean, sdv = f1.loc[(n, mo), "mean"], f1.loc[(n, mo), "std"]
        ax.errorbar(row[col], mean, yerr=sdv, fmt="o" if n == "A" else "^", ms=8, color=MODEL_COL[mo],
                    mec=SURF, mew=1.5, ecolor=MODEL_COL[mo], elinewidth=1, capsize=0, zorder=3)
        dx, dy = LABEL_OFF[col].get((mo, n), (8, 4))
        ax.annotate(f"{NAMES[mo]} ({n})", (row[col], mean), xytext=(dx, dy), textcoords="offset points",
                    fontsize=8, color=INK2, ha="left" if dx > 0 else "right", va="center")
    ax.set_xscale("log"); ax.set_xlabel(xl); style(ax); ax.grid(axis="x", color=GRID, linewidth=0.6)
axes[0].set_ylabel("LOSO macro-F1 (mean ± fold std)"); axes[0].set_ylim(0, 1)
axes[0].set_xlim(0.2, 40); axes[1].set_xlim(0.4, 1e4)
fig.suptitle("Accuracy vs cost: circle = A (none), triangle = C (transductive); bars = ±1 std over 5 folds",
             x=0.01, ha="left", color=INK, fontsize=11)
fig.text(0.01, 0.01, "Inference = mean of 1,000 single-row predict() calls incl. pipeline; C assumes stats precomputed. "
         "Source: results_v2/cost.csv", fontsize=8, color=MUTED)
fig.tight_layout(rect=(0, 0.03, 1, 0.95)); fig.savefig(FIG / "b_macro_f1_vs_cost.png"); plt.close(fig)

# (c) confusion matrices: MLP under C, forest under A (summed over LOSO folds, seed 0)
cm = pd.read_csv(V2 / "confusion_matrices.csv")
cm = cm[(cm.split == "loso") & (cm.class_weight == "none")]
seq = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
for ax, (mo, n, title) in zip(axes, (("mlp", "C", "MLP, norm C (transductive)"), ("forest", "A", "Random forest, norm A (none)"))):
    t = cm[(cm.model == mo) & (cm.norm == n)].pivot_table(index="true", columns="pred", values="count", aggfunc="sum").reindex(index=CL, columns=CL)
    rown = t.div(t.sum(axis=1), axis=0)
    ax.imshow(rown.values, cmap=seq, vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            v = rown.values[i, j]
            ax.text(j, i, f"{int(t.values[i, j])}\n{v:.0%}", ha="center", va="center", fontsize=9,
                    color="#ffffff" if v > 0.5 else INK)
    ax.set_xticks(range(3)); ax.set_xticklabels(CL); ax.set_yticks(range(3)); ax.set_yticklabels(CL)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title, color=INK, fontsize=10, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-.5, 3), minor=True); ax.set_yticks(np.arange(-.5, 3), minor=True)
    ax.grid(which="minor", color=SURF, linewidth=2); ax.tick_params(which="minor", length=0)
fig.suptitle("Confusion matrices, summed over 5 LOSO folds (count and row %)", x=0.01, ha="left", color=INK, fontsize=11)
fig.text(0.01, 0.01, "Colour = share of the true class (row-normalized). Source: results_v2/confusion_matrices.csv, seed 0",
         fontsize=8, color=MUTED)
fig.tight_layout(rect=(0, 0.03, 1, 0.94)); fig.savefig(FIG / "c_confusion_mlp_C_forest_A.png"); plt.close(fig)

(ROOT / "reports" / "results_v3_tables.md").write_text("\n".join(out), encoding="utf-8")
sys.stdout.reconfigure(encoding="utf-8")
print("\n".join(out))
