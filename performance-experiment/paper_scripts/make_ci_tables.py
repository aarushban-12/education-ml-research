"""Writes results/paper/appendix_ci_tables.tex: full 95% confidence intervals behind
Tables 3-5 (skill slopes, calibration slopes, paired model differences).

Run from performance-experiment/:  python paper_scripts/make_ci_tables.py
"""
from pathlib import Path
import sys
import pandas as pd

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
A = ROOT / "results" / "phase5_analysis"
MODELS = [("pfa", "PFA"), ("pfa_ind", "PFA-IND"), ("bkt", "BKT"), ("bkt_ind", "BKT-IND"),
          ("dkt", "DKT"), ("sakt", "SAKT")]
DS = ("a09", "a17", "junyi")
reg = pd.read_csv(A / "primary_regressions.csv")
pair = pd.read_csv(A / "paired_model_slope_differences.csv")
mcas = pd.read_csv(A / "mcas_calibration_check.csv")


def fmt(b, lo, hi, d=3):
    # show 4 decimals when an interval endpoint would round to zero
    m = min(abs(lo), abs(hi))
    if m < 0.0005:
        d = 4 if m >= 0.00005 else 5
    f = lambda v: f"{v:+.{d}f}".replace("-", "$-$")
    return f"{f(b)} [{f(lo)}, {f(hi)}]"


def reg_cell(ds, m, analysis, d=3):
    r = reg[(reg.dataset == ds) & (reg.model == m) & (reg.analysis == analysis)]
    if r.empty:
        return "--"
    r = r.iloc[0]
    return fmt(r.beta_theta, r.ci_low, r.ci_high, d)


def header(caption, label, cols):
    return ["\\begin{table*}", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
            "\\setlength{\\tabcolsep}{4pt}", "\\resizebox{\\textwidth}{!}{%", "\\begin{tabular}{ll" + "c" * len(cols) + "}", "\\hline",
            " & & " + " & ".join(cols) + " \\\\", "\\hline"]


L = []
# A. Skill slopes (Table 3)
L += header("Slopes of per-student skill (log-loss and Brier) on standardized early-window ability with 95\\% "
            "student-bootstrap confidence intervals (values behind Table~\\ref{tab:primary}). More decimals are shown where an interval endpoint is near zero. Brier skill slopes are large in ASSISTments 2009 because the ratio is unstable when a student's baseline Brier score is near zero.",
            "tab:ci_skill", ["A09", "A17", "Junyi"])
for spec, lab in (("primary", "Ratio"), ("robust_outlier_winsorized_1pct", "Winsorized"),
                  ("robust_difference_not_ratio", "Difference"), ("secondary", "Brier skill")):
    for i, (m, ml) in enumerate(MODELS):
        L.append((lab if i == 0 else "") + f" & {ml} & " +
                 " & ".join(reg_cell(d, m, spec) for d in DS) + " \\\\")
    L.append("\\hline")
L += ["\\end{tabular}}", "\\end{table*}", ""]

# B. Calibration slopes (Table 4)
L += header("Slopes of the signed calibration gap on standardized ability with 95\\% student-bootstrap "
            "confidence intervals (values behind Table~\\ref{tab:calib}). MCAS: ASSISTments 2017 only.",
            "tab:ci_calib", ["A09", "A17", "Junyi"])
for spec, lab in (("calibration", "Early $\\theta$"), ("calibration_theta_all", "$\\theta_{\\mathrm{all}}$")):
    for i, (m, ml) in enumerate(MODELS):
        L.append((lab if i == 0 else "") + f" & {ml} & " +
                 " & ".join(reg_cell(d, m, spec) for d in DS) + " \\\\")
    L.append("\\hline")
for i, (m, ml) in enumerate(MODELS):
    r = mcas[mcas.comparison == m].iloc[0]
    L.append(("MCAS" if i == 0 else "") + f" & {ml} & -- & {fmt(r.slope_per_sd_mcas, r.ci_low, r.ci_high)} & -- \\\\")
L += ["\\hline", "\\end{tabular}}", "\\end{table*}", ""]

# C. Paired differences in calibration slopes (early theta)
L += header("Paired differences in calibration slopes under early-window $\\theta$ (first model minus second), "
            "with 95\\% paired student-bootstrap confidence intervals. Negative values mean the first model's "
            "ability-linked bias is steeper.", "tab:ci_paired", ["A09", "A17", "Junyi"])
PAIRS = [("pfa", "pfa_ind", "Individualization"), ("bkt", "bkt_ind", ""),
         ("pfa", "bkt", "Model ordering"), ("bkt", "dkt", ""), ("dkt", "sakt", ""),
         ("pfa_ind", "dkt", "Individualized vs.\\ DKT"), ("bkt_ind", "dkt", "")]
name = dict(MODELS)
q = pair[pair.outcome == "calibration_gap"]
for a, b, grp in PAIRS:
    cells = []
    for d in DS:
        r = q[(q.dataset == d) & (q.model_1 == a) & (q.model_2 == b)]
        if r.empty:
            r = q[(q.dataset == d) & (q.model_1 == b) & (q.model_2 == a)]
            cells.append(fmt(-r.iloc[0].beta_difference_model1_minus_model2, -r.iloc[0].ci_high,
                             -r.iloc[0].ci_low) if not r.empty else "--")
        else:
            r = r.iloc[0]
            cells.append(fmt(r.beta_difference_model1_minus_model2, r.ci_low, r.ci_high))
    L.append(f"{grp} & {name[a]} $-$ {name[b]} & " + " & ".join(cells) + " \\\\")
L += ["\\hline", "\\end{tabular}}", "\\end{table*}"]

out = ROOT / "results" / "paper" / "appendix_ci_tables.tex"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("\n".join(L) + "\n")
print("Saved", out)