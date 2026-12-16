"""Writes results/paper/appendix_tables.tex: Jonckheere-Terpstra trend tests and
reliability-corrected slopes.  Run from performance-experiment/:  python paper_scripts/make_appendix_tables.py
"""
from pathlib import Path
import sys
import pandas as pd

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
A = ROOT / "results" / "phase5_analysis"
MODELS = [("pfa", "PFA"), ("pfa_ind", "PFA-IND"), ("bkt", "BKT"), ("bkt_ind", "BKT-IND"),
          ("dkt", "DKT"), ("sakt", "SAKT")]
DS = ("a09", "a17", "junyi")
neg = lambda s: s.replace("-", "$-$")

jt = pd.read_csv(A / "jonckheere_trend_tests.csv")
reg = pd.read_csv(A / "primary_regressions.csv")


def jt_cell(r):
    arrow = "$\\uparrow$" if r.direction == "increasing" else "$\\downarrow$"
    p = r.permutation_p_two_sided
    ps = "$<$.001" if p < 0.001 else f"{p:.3f}".lstrip("0")
    s = f"{arrow} {ps}"
    return f"\\textbf{{{s}}}" if p < 0.05 else s


L = ["\\begin{table}", "\\centering",
     "\\caption{Jonckheere--Terpstra permutation tests for an ordered trend in per-student log-loss skill "
     "across ability quartiles (1,000 permutations, two-sided). Arrow: direction of the trend; "
     "\\textbf{bold}: $p < .05$. With 1,000 permutations the smallest attainable $p$ is about .001.}",
     "\\label{tab:jt}", "\\small", "\\begin{tabular}{lccc}", "\\hline",
     "Model & A09 & A17 & Junyi \\\\", "\\hline"]
for m, lab in MODELS:
    L.append(lab + " & " + " & ".join(jt_cell(jt[(jt.dataset == d) & (jt.model == m)].iloc[0]) for d in DS) + " \\\\")
L += ["\\hline", "\\end{tabular}", "\\end{table}", ""]

L += ["\\begin{table*}", "\\centering",
      "\\caption{Slopes on early-window $\\theta$ approximately corrected for measurement error "
      "(observed slope divided by $\\theta$ reliability: 0.77, 0.74, 0.77). Correction scales each slope "
      "within a dataset by the same factor, so signs and model rankings are unchanged.}",
      "\\label{tab:disatt}", "\\small", "\\begin{tabular}{l|ccc|ccc}", "\\hline",
      " & \\multicolumn{3}{c|}{Log-loss skill} & \\multicolumn{3}{c}{Calibration gap} \\\\",
      "Model & A09 & A17 & Junyi & A09 & A17 & Junyi \\\\", "\\hline"]
for m, lab in MODELS:
    cells = []
    for a in ("primary", "calibration"):
        for d in DS:
            v = reg[(reg.dataset == d) & (reg.model == m) & (reg.analysis == a)].beta_disattenuated_approx.iloc[0]
            cells.append(neg(f"{v:+.3f}"))
    L.append(lab + " & " + " & ".join(cells) + " \\\\")
L += ["\\hline", "\\end{tabular}", "\\end{table*}"]

out = ROOT / "results" / "paper" / "appendix_tables.tex"
out.write_text("\n".join(L) + "\n")
print("Saved", out)
