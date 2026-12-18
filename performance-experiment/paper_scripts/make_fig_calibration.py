"""Paper figures: AUC (top row) and calibration gap (bottom row) by ability group.

Run from performance-experiment/:
    python make_fig_calibration.py
Reads  results/phase5_analysis/ability_group_metrics_summary.csv   (AUC, SD across seeds)
       results/phase5_analysis/ability_group_bootstrap_ci.csv      (calibration gap + 95% CI)
       results/group_merges.csv                                    (merged outer SD bands)
Writes results/paper/fig_groups_quartile.pdf   (Figure 1, main text)
       results/paper/fig_groups_sd_group.pdf   (appendix figure)
"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
RES = ROOT / "results"
OUT = RES / "paper"
OUT.mkdir(parents=True, exist_ok=True)

DATASETS = [("a09", "ASSISTments 2009"), ("a17", "ASSISTments 2017"), ("junyi", "Junyi")]
# One hue and marker per model family; individualized variants share the family
# hue with a dashed line and a hollow marker.
STYLE = {
    "pfa":     dict(label="PFA",     color="#257de0", marker="o", ls="-",  hollow=False),
    "pfa_ind": dict(label="PFA-IND", color="#257de0", marker="o", ls="--", hollow=True),
    "bkt":     dict(label="BKT",     color="#f47230", marker="s", ls="-",  hollow=False),
    "bkt_ind": dict(label="BKT-IND", color="#f47230", marker="s", ls="--", hollow=True),
    "dkt":     dict(label="DKT",     color="#00b894", marker="^", ls="-",  hollow=False),
    "sakt":    dict(label="SAKT",    color="#d28e05", marker="D", ls="-",  hollow=False),
}

# SD-band codes: -4 (<= -1.5 SD) ... -1 (-0.5 to 0), 1 (0 to +0.5) ... 4 (>= +1.5 SD)
SD_EDGES = {-4: (None, -1.5), -3: (-1.5, -1.0), -2: (-1.0, -0.5), -1: (-0.5, 0.0),
            1: (0.0, 0.5), 2: (0.5, 1.0), 3: (1.0, 1.5), 4: (1.5, None)}

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.titlesize": 9.5,
    "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#666666", "xtick.color": "#444444", "ytick.color": "#444444",
    "pdf.fonttype": 42,
})


def fmt(v):
    return f"{v:g}".replace("-", "−")


def sd_edges(ds, codes, merges):
    """Boundary values between neighbouring SD bands, after the outer-band merges."""
    edges = dict(SD_EDGES)
    for _, r in merges[merges.dataset == ds].iterrows():
        g, into = int(r.group), int(r.merge_into)
        a, b = edges[g], edges[into]
        lo = None if None in (a[0], b[0]) else min(a[0], b[0])
        hi = None if None in (a[1], b[1]) else max(a[1], b[1])
        edges[into] = (lo, hi)
    return [edges[c][1] for c in codes[:-1]]


def draw(group_type, fname):
    auc = pd.read_csv(RES / "phase5_analysis" / "ability_group_metrics_summary.csv")
    cal = pd.read_csv(RES / "phase5_analysis" / "ability_group_bootstrap_ci.csv")
    merges = pd.read_csv(RES / "group_merges.csv")
    auc, cal = auc[auc.group_type == group_type], cal[cal.group_type == group_type]

    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.9 if group_type == "quartile" else 5.2),
                             sharey="row")
    for j, (ds, title) in enumerate(DATASETS):
        codes = sorted(cal[cal.dataset == ds].group.unique())
        pos = {c: i for i, c in enumerate(codes)}
        width = 0.09 if group_type == "quartile" else 0.06
        offset = {m: (i - 2.5) * width for i, m in enumerate(STYLE)}
        for row, (src, col, lo, hi) in enumerate([(auc, "auc_mean", None, "auc_std"),
                                                   (cal, "calibration_gap", "cal_ci_low", "cal_ci_high")]):
            ax = axes[row, j]
            ax.grid(axis="y", color="#e6e6e6", lw=0.6, zorder=0)
            if row == 1:
                ax.axhline(0, color="#999999", lw=0.8, zorder=0)
            for m, s in STYLE.items():
                g = src[(src.dataset == ds) & (src.model == m)].sort_values("group")
                if g.empty:
                    continue
                x = g.group.map(pos).to_numpy() + offset[m]
                if row == 0:
                    y = g[col].to_numpy()
                    sd = g[hi].fillna(0).to_numpy()
                    err = [sd, sd]
                else:
                    y = g[col].to_numpy() * 100
                    err = [y - g[lo].to_numpy() * 100, g[hi].to_numpy() * 100 - y]
                ax.errorbar(x, y, yerr=err, color=s["color"], ls=s["ls"], lw=1.3,
                            marker=s["marker"], ms=4.5 if group_type == "quartile" else 4,
                            mfc="white" if s["hollow"] else s["color"], mec=s["color"],
                            mew=1.0, elinewidth=0.8, capsize=0, label=s["label"], zorder=3)
            ax.set_xticks(range(len(codes)))
            if group_type == "quartile":
                ax.set_xticklabels(["Q1\n(lowest)", "Q2", "Q3", "Q4\n(highest)"])
            else:
                # points sit at band centres; ticks mark the boundaries between bands
                ax.set_xticks([i + 0.5 for i in range(len(codes) - 1)])
                edges = sd_edges(ds, codes, merges)
                # with many bands, label whole-SD boundaries only so labels do not collide
                ax.set_xticklabels([fmt(e) if len(edges) <= 6 or float(e).is_integer() else ""
                                    for e in edges], fontsize=8)
            ax.set_xlim(-0.5, len(codes) - 0.5)
            if row == 0:
                ax.set_title(title)
    axes[0, 0].set_ylabel("AUC within group")
    axes[1, 0].set_ylabel("Calibration gap (pp)\n+ = over-predicts")
    xl = "Early-window ability quartile" if group_type == "quartile" else "Early-window ability (SD from mean)"
    fig.supxlabel(xl, fontsize=9, y=0.01)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.01),
               handlelength=2.6, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=1.2)
    fig.savefig(OUT / f"{fname}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{fname}.png", dpi=200, bbox_inches="tight")
    print("Saved", OUT / f"{fname}.pdf")


draw("quartile", "fig_groups_quartile")
draw("sd_group", "fig_groups_sd_group")