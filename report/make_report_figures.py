"""Figures for the PDF report, drawn at their exact printed width so that every label is >= 11 pt.

Same data as report_assets/ (results_v2/fold_metrics.csv, results_v2/confusion_matrices.csv,
results_v3/calibration_metrics.csv); this script only changes sizes and fonts for print.
Usage: python -I -X utf8 report/make_report_figures.py   -> report/figures/*.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
W = 6.9  # printed width in inches (text width of the report)
INK, INK2, MUTED, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
COL_A, COL_C = "#2a78d6", "#eb6834"
MCOL = {"logreg": "#2a78d6", "tree": "#eb6834", "forest": "#1baf7a", "mlp": "#eda100"}
NAMES = {"majority": "Majority", "logreg": "Log. reg.", "tree": "Tree", "forest": "Forest", "mlp": "MLP"}
CL = ["cpu", "memory", "disk"]
SERVERS = ["Infra-A", "Infra-B", "Infra-C", "Infra-D", "Infra-E"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 11, "axes.labelsize": 11,
                     "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 11,
                     "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 220,
                     "figure.facecolor": SURF, "axes.facecolor": SURF})
m2 = pd.read_csv(ROOT / "results_v2/fold_metrics.csv")
m2 = m2[(m2.split == "loso") & (m2.class_weight == "none")]

# Figure 1: per-server macro-F1, A vs C
fig, ax = plt.subplots(figsize=(W, 2.9))
order = ["majority", "logreg", "tree", "forest", "mlp"]
for i, mo in enumerate(order):
    for n, col, dx in (("A", COL_A, -0.18), ("C", COL_C, 0.18)):
        v = m2[(m2.model == mo) & (m2.norm == n)].set_index("held_out").macro_f1.reindex(SERVERS)
        x = i + dx + np.linspace(-0.07, 0.07, 5)
        ax.scatter(x, v.values, s=34, color=col, edgecolor=SURF, linewidth=1.2, zorder=3,
                   label=None if i else ("A: no normalization" if n == "A" else "C: per-server, unlabeled batch"))
        ax.hlines(v.mean(), i + dx - 0.13, i + dx + 0.13, color=INK, lw=2, zorder=4)
        d = v["Infra-D"]
        if mo in ("logreg", "mlp") and n == "A":
            ax.annotate("D", (x[3], d), xytext=(5, -2), textcoords="offset points", color=INK2)
ax.set_xticks(range(5)); ax.set_xticklabels([NAMES[m] for m in order], color=INK)
ax.set_ylim(0, 1); ax.set_ylabel("Macro-F1")
ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.legend(frameon=False, loc="upper left", ncol=2, labelcolor=INK2, handletextpad=0.2, columnspacing=1.0,
          bbox_to_anchor=(0, 1.13))
fig.tight_layout(); fig.savefig(OUT / "fig1_loso_per_server.png"); plt.close(fig)

# Figure 2: (left) C vs calibration batch size; (right) pooled confusion matrix forest A
cal = pd.read_csv(ROOT / "results_v3/calibration_metrics.csv")
cal = cal[cal.calib == "random"]
ks = ["10", "30", "100", "all"]
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(W, 2.9), gridspec_kw={"width_ratios": [1.25, 1]})
for mo in ["mlp", "logreg", "forest", "tree"]:
    pdw = cal[cal.model == mo].groupby(["k", "draw"]).macro_f1.mean()
    mean = [pdw.loc[k].mean() for k in ks]
    sd = [0 if len(pdw.loc[k]) < 2 else pdw.loc[k].std() for k in ks]
    ax.errorbar(range(4), mean, yerr=sd, color=MCOL[mo], marker="o", ms=5, lw=1.8, capsize=0, label=NAMES[mo])
    a = m2[(m2.norm == "A") & (m2.model == mo)].macro_f1.mean()
    ax.scatter([4.3], [a], s=36, facecolor=SURF, edgecolor=MCOL[mo], linewidth=1.8, zorder=3)
ax.axvline(3.65, color=GRID, lw=1)
ax.set_xticks([0, 1, 2, 3, 4.3]); ax.set_xticklabels(["10", "30", "100", "all", "A"])
ax.set_xlabel("k unlabeled runs (C)  |  no norm."); ax.set_ylabel("LOSO macro-F1")
ax.set_ylim(0.4, 0.84); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.legend(frameon=False, ncol=2, loc="upper left", labelcolor=INK2, handlelength=1.2, columnspacing=0.8,
          borderaxespad=0.1)
cm = pd.read_csv(ROOT / "results_v2/confusion_matrices.csv")
cm = cm[(cm.split == "loso") & (cm.class_weight == "none") & (cm.model == "forest") & (cm.norm == "A")]
t = cm.pivot_table(index="true", columns="pred", values="count", aggfunc="sum").reindex(index=CL, columns=CL)
r = t.div(t.sum(axis=1), axis=0)
seq = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
ax2.imshow(r.values, cmap=seq, vmin=0, vmax=1)
for i in range(3):
    for j in range(3):
        ax2.text(j, i, f"{int(t.values[i, j])}\n{r.values[i, j]:.0%}", ha="center", va="center",
                 color="#ffffff" if r.values[i, j] > 0.5 else INK)
ax2.set_xticks(range(3)); ax2.set_xticklabels(["cpu", "mem", "disk"]); ax2.set_yticks(range(3))
ax2.set_yticklabels(["cpu", "mem", "disk"]); ax2.set_xlabel("Predicted"); ax2.set_ylabel("True")
for s in ax2.spines.values():
    s.set_visible(False)
ax2.tick_params(length=0)
fig.tight_layout(w_pad=1.5); fig.savefig(OUT / "fig2_calibration_and_confusion.png"); plt.close(fig)
print("wrote", sorted(p.name for p in OUT.iterdir()))
