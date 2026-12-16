"""Writes results/paper/table_primary.tex: discrimination slopes under three skill definitions.

Run from performance-experiment/:  python paper_scripts/make_table_primary.py
Bold = 95% bootstrap CI excludes zero.
"""
from pathlib import Path
import sys
import pandas as pd

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
d = pd.read_csv(ROOT / "results" / "phase5_analysis" / "primary_regressions.csv")
SPECS = [("primary", "Ratio (primary)"), ("robust_outlier_winsorized_1pct", "Ratio, winsorized 1\\%"),
         ("robust_difference_not_ratio", "Difference")]
MODELS = [("pfa", "PFA"), ("pfa_ind", "PFA-IND"), ("bkt", "BKT"), ("bkt_ind", "BKT-IND"),
          ("dkt", "DKT"), ("sakt", "SAKT")]
DS = ("a09", "a17", "junyi")


def cell(r):
    s = f"{r.beta_theta:+.3f}".replace("-", "$-$")
    return f"\\textbf{{{s}}}" if r.ci_excludes_zero else s


lines = [
    "\\begin{table*}",
    "\\centering",
    "\\caption{Slope of per-student log-loss skill on standardized early-window ability, under three definitions of skill "
    "(A09 / A17 / Junyi). Positive = the model improves more on the baseline for higher-ability students. "
    "\\textbf{Bold}: 95\\% bootstrap CI excludes zero. Winsorized: skill capped at the 1st and 99th percentiles. "
    "Difference: baseline minus model log loss, instead of their ratio.}",
    "\\label{tab:primary}",
    "\\small",
    "\\begin{tabular}{l" + "|ccc" * len(SPECS) + "}",
    "\\hline",
    " & " + " & ".join(f"\\multicolumn{{3}}{{c{'|' if i < len(SPECS) - 1 else ''}}}{{{lab}}}"
                       for i, (_, lab) in enumerate(SPECS)) + " \\\\",
    "Model" + " & A09 & A17 & Junyi" * len(SPECS) + " \\\\",
    "\\hline",
]
for m, lab in MODELS:
    cells = []
    for spec, _ in SPECS:
        for ds in DS:
            cells.append(cell(d[(d.dataset == ds) & (d.model == m) & (d.analysis == spec)].iloc[0]))
    lines.append(lab + " & " + " & ".join(cells) + " \\\\")
    if m == "bkt_ind":
        lines.append("\\hline")
lines += ["\\hline", "\\end{tabular}", "\\end{table*}"]
out = ROOT / "results" / "paper" / "table_primary.tex"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("\n".join(lines) + "\n")
print("Saved", out)
