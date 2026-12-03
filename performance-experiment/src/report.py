"""4.13 Tables and figures for the Methods section, generated from frozen files only.

    python src/report.py

Table 1 needs results/cleaning_counts_<ds>.csv (columns: step, rows, students),
written by the last cell of each cleaning notebook. Missing files are skipped.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config as C  # noqa: E402

R = C.RESULTS_DIR
READY = [d for d in C.DATASETS if (C.OUT_DIR / f"{d}_students.parquet").exists()]

for ds in ["a09", "a17", "junyi"]:
    s = pd.read_parquet(f"enriched/{ds}_students.parquet")
    rel = 1 - (s.theta_early_sd**2).mean() / s.theta_early.var()
    print(ds, "reliability:", round(rel, 3))
    print(s.groupby("quartile").p_in_quartile.mean().round(2).to_dict())

def table1():
    parts = []
    for ds in READY:
        f = R / f"cleaning_counts_{ds}.csv"
        if f.exists():
            parts.append(pd.read_csv(f).assign(dataset=ds))
        else:
            print(f"  Table 1: {f.name} missing, skipped")
        st = pd.read_parquet(C.OUT_DIR / f"{ds}_students.parquet")
        parts.append(pd.DataFrame([{"dataset": ds, "step": "final (enriched)",
                                    "rows": int(st["n_interactions"].sum()),
                                    "students": len(st)}]))
    pd.concat(parts)[["dataset", "step", "rows", "students"]].to_csv(R / "table1_counts.csv", index=False)


def table2():
    rows = []
    for ds in READY:
        s = json.loads((R / f"sanity_{ds}.json").read_text())
        st = pd.read_parquet(C.OUT_DIR / f"{ds}_students.parquet")
        e = s["excluded_vs_included"]
        rows.append({
            "dataset": ds,
            "students": len(st),
            "irt_items_early": s["irt_early"]["n_items"],
            "irt_responses_early": s["irt_early"]["n_responses"],
            "mean_theta_sd": round(float(st["theta_early_sd"].mean()), 3),
            "quartile_cuts_theta": ", ".join(f"{c:.2f}" for c in s["quartile_cut_points_theta"]),
            "min_seed_r_early": round(s["irt_early"]["min_seed_corr"], 4),
            "min_seed_r_all": round(s["irt_all"]["min_seed_corr"], 4),
            "kappa_early_vs_all": round(s["kappa_quartile_vs_quartile_all"], 3),
            "mean_p_in_quartile": round(s["mean_p_in_quartile"], 3),
            "mean_p_in_sd_group": round(s["mean_p_in_sd_group"], 3),
            "theta_vs_n_spearman": round(s["theta_vs_n_interactions_spearman"], 3),
            "theta_vs_mcas_r": round(s["theta_vs_mcas_pearson"], 3) if "theta_vs_mcas_pearson" in s else None,
            "acc_included": round(e["accuracy_mean_included"], 3),
            "acc_excluded": round(e["accuracy_mean_excluded"], 3) if e["accuracy_mean_excluded"] is not None else None,
        })
    pd.DataFrame(rows).to_csv(R / "table2_irt.csv", index=False)


def figures():
    for ds in READY:
        st = pd.read_parquet(C.OUT_DIR / f"{ds}_students.parquet")
        s = json.loads((R / f"sanity_{ds}.json").read_text())
        fig, ax = plt.subplots(2, 2, figsize=(11, 8))

        a = ax[0, 0]
        a.hist(st["theta_early"], bins=50, color="#4C72B0", alpha=.85)
        for c in s["quartile_cut_points_theta"]:
            a.axvline(c, color="k", lw=1.2)
        mu, sd = s["theta_mean"], s["theta_sd"]
        for k in range(-3, 4):
            a.axvline(mu + k * C.SD_STEP * sd, color="#C44E52", lw=.8, ls="--")
        a.set(title="θ_early (black = quartile cuts, red = 0.5-SD edges)", xlabel="θ", ylabel="students")

        a = ax[0, 1]
        for seed in C.IRT_SEEDS:
            f = R / f"irt_loss_{ds}_early_seed{seed}.csv"
            if f.exists():
                L = pd.read_csv(f)
                a.plot(L["epoch"], L["elbo_loss"], lw=.4, alpha=.35)
                a.plot(L["epoch"], L["nll"], lw=1.2, label=f"seed {seed} (nll)")
        a.set(title="IRT loss, early window (faint = −ELBO, bold = nll)", xlabel="epoch", ylabel="loss",
              yscale="log"); a.legend()

        a = ax[1, 0]
        a.scatter(st["theta_all"], st["theta_early"], s=4, alpha=.4)
        lim = [min(st["theta_all"].min(), st["theta_early"].min()), max(st["theta_all"].max(), st["theta_early"].max())]
        a.plot(lim, lim, "k--", lw=.8)
        a.set(title=f"θ_early vs θ_all (κ quartiles = {s['kappa_quartile_vs_quartile_all']:.2f})",
              xlabel="θ_all", ylabel="θ_early")

        a = ax[1, 1]
        if "MCAS" in st and st["MCAS"].notna().any():
            ok = st["MCAS"].notna()
            a.scatter(st.loc[ok, "MCAS"], st.loc[ok, "theta_early"], s=4, alpha=.4)
            a.set(title=f"θ_early vs MCAS (r = {s['theta_vs_mcas_pearson']:.2f})", xlabel="MCAS", ylabel="θ_early")
        else:
            a.scatter(st["n_interactions"], st["theta_early"], s=4, alpha=.4)
            a.set_xscale("log")
            a.set(title=f"θ_early vs responses (ρ = {s['theta_vs_n_interactions_spearman']:.2f})",
                  xlabel="interactions (log)", ylabel="θ_early")
        fig.suptitle(ds); fig.tight_layout()
        fig.savefig(R / f"fig_methods_{ds}.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    table1(); table2(); figures()
    print("Wrote table1_counts.csv, table2_irt.csv, fig_methods_<ds>.png to", R)
