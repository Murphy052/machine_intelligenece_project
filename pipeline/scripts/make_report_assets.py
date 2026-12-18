"""Final tables and figures for the report and slides, built only from files produced by the pipeline.

Inputs : data/run_table.parquet, reports/raw_files.csv, results/, results_v2/, results_v3/, figures/
Outputs: report_assets/*.csv (+ .md and .html table fragments) and report_assets/*.png
Usage  : python -I -X utf8 scripts/make_report_assets.py

Protocol used for the headline numbers (see RESULTS_V2_REPORT.md):
  * leave-one-server-out (LOSO) and leave-config-out (LCO): results_v2 (seed 0). LCO v2 == v1 exactly.
    LOSO hyperparameters come from an inner leave-one-server-out CV on the 4 training servers.
  * random grouped-run split: results/ (v1) -- an optimistic upper bound, not a result.
  * normalization C is reported separately: it needs an unlabeled calibration batch from the new server.
"""
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report_assets"
OUT.mkdir(exist_ok=True)
MODELS = ["majority", "logreg", "tree", "forest", "mlp"]
NAMES = {"majority": "Majority class", "logreg": "Logistic regression", "tree": "Decision tree",
         "forest": "Random forest", "mlp": "MLP"}
CL = ["cpu", "memory", "disk"]
SERVERS = ["Infra-A", "Infra-B", "Infra-C", "Infra-D", "Infra-E"]
log = []


def save(df, name, caption, index=False):
    df.to_csv(OUT / f"{name}.csv", index=index)
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(v) for v in r) + " |" for r in d.itertuples(index=False)]
    (OUT / f"{name}.md").write_text(f"{caption}\n\n" + "\n".join(md) + "\n", encoding="utf-8")
    esc = lambda s: str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    html = ["<table>", "<thead><tr>" + "".join(f"<th>{esc(c)}</th>" for c in cols) + "</tr></thead>", "<tbody>"]
    html += ["<tr>" + "".join(f"<td>{esc(v)}</td>" for v in r) + "</tr>" for r in d.itertuples(index=False)]
    html += ["</tbody>", "</table>"]
    (OUT / f"{name}.html").write_text("\n".join(html), encoding="utf-8")
    log.append(f"{name}: {caption}\n{d.to_string(index=False)}\n")


def pm(s, nd=3):
    return f"{s.mean():.{nd}f} ± {s.std():.{nd}f}"


# ---------------------------------------------------------------- (a) dataset summary
rt = pd.read_parquet(ROOT / "data/run_table.parquet")
raw = pd.read_csv(ROOT / "reports/raw_files.csv")
X = pd.read_parquet(ROOT / "data/features.parquet")
rows = [
    ("Source", "SWEAT, Zenodo record 20181490 (raw_data/, re-processed without padding)"),
    ("Servers (infrastructures)", rt.infra.nunique()),
    ("Benchmark configurations (names)", rt.config.nunique()),
    ("Server x configuration combinations", rt.groupby(["infra", "config"]).ngroups),
    ("Raw run files", len(raw)),
    ("Empty raw files skipped", int((raw.n_rows == 0).sum())),
    ("Runs used", len(rt)),
    ("Runs per class (cpu / memory / disk)", " / ".join(str(int((rt["class"] == c).sum())) for c in CL)),
    ("Per-second columns", 10),
    ("Per-run features (mean, max, std of each column)", X.shape[1]),
    ("Run duration, s (min / median / max)", f"{rt.true_duration_s.min():.1f} / {rt.true_duration_s.median():.1f} / {rt.true_duration_s.max():.1f}"),
    ("Runs shorter than 10 s / 60 s", f"{int((rt.true_duration_s < 10).sum())} / {int((rt.true_duration_s < 60).sum())}"),
]
save(pd.DataFrame(rows, columns=["Item", "Value"]), "table_dataset_summary", "Dataset summary (from data/run_table.parquet)")
ct = pd.crosstab(rt.infra, rt["class"])[CL]
ct["total"] = ct.sum(axis=1)
ct["configs"] = rt.groupby("infra").config.nunique()
ct.loc["All"] = [*ct[CL].sum(), ct.total.sum(), rt.groupby(["infra", "config"]).ngroups]
save(ct.reset_index().rename(columns={"infra": "Server", "configs": "server x config"}), "table_runs_per_server",
     "Runs per server and class (last column: configurations present on that server; All = combinations)")

# ---------------------------------------------------------------- (b) main results
m1 = pd.read_csv(ROOT / "results/fold_metrics.csv"); m1 = m1[m1.subset == "all"]
m2 = pd.read_csv(ROOT / "results_v2/fold_metrics.csv"); m2 = m2[m2.class_weight == "none"]


def cell(m, split, norm, model, col):
    s = m[(m.split == split) & (m.norm == norm) & (m.model == model)][col]
    return pm(s) if len(s) else ""


rows = []
for mo in MODELS:
    rows.append({"Model": NAMES[mo],
                 "LOSO macro-F1": cell(m2, "loso", "A", mo, "macro_f1"),
                 "LOSO bal. acc.": cell(m2, "loso", "A", mo, "balanced_acc"),
                 "LCO macro-F1": cell(m2, "lco", "A", mo, "macro_f1"),
                 "LCO bal. acc.": cell(m2, "lco", "A", mo, "balanced_acc"),
                 "Random split macro-F1 (upper bound, not a result)": cell(m1, "grs", "A", mo, "macro_f1"),
                 "Random split bal. acc. (upper bound, not a result)": cell(m1, "grs", "A", mo, "balanced_acc")})
save(pd.DataFrame(rows), "table_main_results",
     "Main results, no normalization (A). Mean ± std over 5 folds. LOSO = leave-one-server-out; "
     "LCO = leave-config-out; random split = grouped-run split, optimistic upper bound, not a result.")
rows = []
for mo in MODELS:
    rows.append({"Model": NAMES[mo],
                 "LOSO macro-F1, A (none)": cell(m2, "loso", "A", mo, "macro_f1"),
                 "LOSO macro-F1, C": cell(m2, "loso", "C", mo, "macro_f1"),
                 "LOSO bal. acc., A (none)": cell(m2, "loso", "A", mo, "balanced_acc"),
                 "LOSO bal. acc., C": cell(m2, "loso", "C", mo, "balanced_acc")})
save(pd.DataFrame(rows), "table_normalization_C",
     "Normalization C (needs an unlabeled calibration batch from the new server), LOSO, mean ± std over 5 folds. "
     "Reported separately from A; not comparable to single-sample deployment.")
pf = m2[(m2.split == "loso") & (m2.norm.isin(["A", "C"])) & (m2.model != "diag_logreg_no_mem")]
pf = pf.pivot_table(index="held_out", columns=["model", "norm"], values="macro_f1")
pf.columns = [f"{NAMES[a]} ({b})" for a, b in pf.columns]
pf = pf[[f"{NAMES[mo]} ({n})" for mo in MODELS[1:] for n in ("A", "C")]].round(3)
maj = m2[(m2.split == "loso") & (m2.model == "majority") & (m2.norm == "A")].set_index("held_out")
pf.insert(0, "majority acc.", maj.fold_majority_acc.round(3))
pf.insert(1, "Majority macro-F1", maj.macro_f1.round(3))
save(pf.reset_index().rename(columns={"held_out": "Held-out server"}), "table_loso_per_fold",
     "LOSO macro-F1 per held-out server (seed 0; A = none, C = transductive, needs unlabeled batch)")
# seed-averaged (v3)
sd = pd.read_csv(ROOT / "results_v3/seed_metrics.csv")
g = sd.groupby(["norm", "model", "held_out"]).macro_f1.mean().groupby(["norm", "model"])
rows = [{"Norm": n, "Model": NAMES[mo], "macro-F1, mean of 5 seeds (± fold std)": f"{v.mean():.3f} ± {v.std():.3f}",
         "within-fold seed std (mean)": round(sd[(sd.norm == n) & (sd.model == mo)].groupby("held_out").macro_f1.std().mean(), 3)}
        for (n, mo), v in g]
save(pd.DataFrame(rows), "table_seed_noise", "Seed noise, LOSO, seeds 0-4 (results_v3/seed_metrics.csv)")
pc = pd.read_csv(ROOT / "results_v3/paired_comparisons.csv")
keep = pc[(pc.metric == "macro_f1") & pc.comparison.isin([
    "mlp: C − A", "forest: C − A", "logreg: C − A", "tree: C − A", "mlp − forest (norm A)", "mlp − forest (norm C)"])]
keep = keep[["scores", "comparison"] + SERVERS + ["mean_d", "folds_won", "sign_flip_p", "t_CI95"]].round(3)
save(keep, "table_paired", "Paired per-fold differences, LOSO macro-F1 (descriptive; smallest possible sign-flip p with 5 folds = 0.0625)")
pcls = m2[(m2.split == "loso") & (m2.norm == "A")].groupby("model")[[f"rec_{c}" for c in CL]].mean().reindex(MODELS).round(3)
pcls.index = [NAMES[i] for i in pcls.index]
save(pcls.reset_index().rename(columns={"index": "Model"}), "table_recall_per_class",
     "Per-class recall, LOSO, no normalization, mean over 5 folds")

# ---------------------------------------------------------------- (c) cost
cost = pd.read_csv(ROOT / "results_v2/cost.csv")
cost = cost[(cost.split == "loso") & (cost.class_weight == "none") & (cost.norm == "A")]
c = cost.groupby("model")[["param_count", "node_count", "size_kb", "train_time_s", "infer_ms_model_only",
                           "infer_ms_pipeline"]].mean().reindex(MODELS)
c = pd.DataFrame({"Model": [NAMES[i] for i in c.index],
                  "Parameters": [("" if pd.isna(v) else f"{v:.0f}") for v in c.param_count],
                  "Tree nodes": [("" if pd.isna(v) else f"{v:.0f}") for v in c.node_count],
                  "Size on disk (KB)": c.size_kb.round(1).values,
                  "Training time (s)": c.train_time_s.round(3).values,
                  "ms per single prediction (model)": c.infer_ms_model_only.round(3).values,
                  "ms per single prediction (pipeline)": c.infer_ms_pipeline.round(2).values})
save(c, "table_cost", "Cost, LOSO, no normalization, mean over 5 folds (results_v2/cost.csv). Training time = final "
     "refit; size = joblib dump of the whole pipeline; latency = mean of 1,000 single-row predict() calls.")

# ---------------------------------------------------------------- (d) figures
for f in ("a_macro_f1_per_fold_A_vs_C.png", "b_macro_f1_vs_cost.png", "c_confusion_mlp_C_forest_A.png"):
    shutil.copyfile(ROOT / "figures" / f, OUT / f"fig_{f}")
INK, INK2, MUTED, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
MCOL = {"logreg": "#2a78d6", "tree": "#eb6834", "forest": "#1baf7a", "mlp": "#eda100"}
CCOL = {"cpu": "#2a78d6", "memory": "#eb6834", "disk": "#1baf7a"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.facecolor": SURF, "figure.facecolor": SURF,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})

# calibration batch size k
cal = pd.read_csv(ROOT / "results_v3/calibration_metrics.csv")
cal = cal[cal.calib == "random"]
ks = ["10", "30", "100", "all"]
fig, ax = plt.subplots(figsize=(7.2, 4.2))
rows = []
for mo in ["mlp", "logreg", "forest", "tree"]:
    per_draw = cal[cal.model == mo].groupby(["k", "draw"]).macro_f1.mean()
    mean = [per_draw.loc[k].mean() for k in ks]
    sdv = [0 if len(per_draw.loc[k]) < 2 else per_draw.loc[k].std() for k in ks]
    ax.errorbar(range(4), mean, yerr=sdv, color=MCOL[mo], marker="o", ms=7, mec=SURF, mew=1.5, lw=2, capsize=0, zorder=3)
    a = m2[(m2.split == "loso") & (m2.norm == "A") & (m2.model == mo)].macro_f1.mean()
    # reference: same model without normalization, drawn as a hollow marker at its own x position
    ax.scatter([4.6], [a], s=55, facecolor=SURF, edgecolor=MCOL[mo], linewidth=2, zorder=3)
    ax.annotate(NAMES[mo], (3, mean[-1]), xytext=(10, {"mlp": 7, "logreg": 1, "forest": -6, "tree": 0}[mo]),
                textcoords="offset points", fontsize=9, color=INK2, va="center")
    rows += [{"Model": NAMES[mo], "k": k, "macro-F1 (fold-avg)": round(mm, 3), "std over 10 draws": round(ss, 3)}
             for k, mm, ss in zip(ks, mean, sdv)]
    rows.append({"Model": NAMES[mo], "k": "no normalization (A)", "macro-F1 (fold-avg)": round(a, 3), "std over 10 draws": ""})
ax.axvline(4.0, color=GRID, lw=1)
ax.set_xticks([0, 1, 2, 3, 4.6]); ax.set_xticklabels(["k = 10", "k = 30", "k = 100", "all runs", "no norm.\n(A)"])
ax.set_xlim(-0.3, 5.0)
ax.set_ylim(0.3, 0.8); ax.set_ylabel("LOSO macro-F1 (mean of 5 servers)")
ax.set_xlabel("Normalization C: unlabeled calibration runs from the new server")
ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.set_title("Normalization C vs calibration batch size (±1 std over 10 random draws)", loc="left", color=INK, fontsize=11)
fig.text(0.01, 0.01, "Source: results_v3/calibration_metrics.csv (random subsets), results_v2/fold_metrics.csv (A)",
         fontsize=8, color=MUTED)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(OUT / "fig_calibration_k.png"); plt.close(fig)
save(pd.DataFrame(rows), "table_calibration_k", "Normalization C vs calibration batch size k (fold-averaged)")

# dataset plot: runs per server and class
fig, ax = plt.subplots(figsize=(7.2, 3.8))
w = 0.26
for i, cl in enumerate(CL):
    v = pd.crosstab(rt.infra, rt["class"])[cl].reindex(SERVERS)
    x = np.arange(5) + (i - 1) * (w + 0.02)
    ax.bar(x, v.values, width=w, color=CCOL[cl], label=cl, zorder=3)
    for xx, vv in zip(x, v.values):
        ax.text(xx, vv + 8, str(vv), ha="center", va="bottom", fontsize=7.5, color=INK2)
ax.set_xticks(range(5)); ax.set_xticklabels(SERVERS, color=INK); ax.set_ylabel("Runs")
ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.legend(frameon=False, ncol=3, loc="upper right", labelcolor=INK2)
ax.set_title(f"SWEAT runs used: {len(rt):,} on 5 servers ({rt.groupby(['infra', 'config']).ngroups} server x config combinations)",
             loc="left", color=INK, fontsize=11)
fig.text(0.01, 0.01, "Infra-D lacks 12 configs (only 60 disk runs); Infra-E lacks 4. Source: data/run_table.parquet",
         fontsize=8, color=MUTED)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(OUT / "fig_runs_per_server.png"); plt.close(fig)

# ---------------------------------------------------------------- (e) confusion matrices
cm = pd.read_csv(ROOT / "results_v2/confusion_matrices.csv")
cm = cm[(cm.split == "loso") & (cm.class_weight == "none") & cm.norm.isin(["A", "C"])]
rows = []
for (mo, n), gg in cm.groupby(["model", "norm"]):
    if mo.startswith("diag"):
        continue
    t = gg.pivot_table(index="true", columns="pred", values="count", aggfunc="sum").reindex(index=CL, columns=CL)
    for tr in CL:
        rows.append({"Model": NAMES[mo], "Norm": n, "True class": tr, **{f"pred {p}": int(t.loc[tr, p]) for p in CL},
                     "recall": round(t.loc[tr, tr] / t.loc[tr].sum(), 3)})
save(pd.DataFrame(rows), "table_confusion_loso", "Confusion matrices summed over the 5 LOSO folds (seed 0)")

(OUT / "assets_log.txt").write_text("\n".join(log), encoding="utf-8")
print("\n".join(log))
print("wrote", len(list(OUT.iterdir())), "files to", OUT)
