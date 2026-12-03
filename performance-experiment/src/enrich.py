"""Phase 4: Enrichment. Run once per dataset, then the outputs are frozen.

    cd performance-experiment
    python src/enrich.py --dataset a09        # or a17, junyi, all
    pytest tests/test_enrichment.py -v
    python src/report.py                      # 4.13 tables + figures

Step order matters: windows -> IRT -> groups -> folds.
"""
import argparse
import hashlib
import json
import re
from datetime import date

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, norm, spearmanr, pearsonr
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import StratifiedKFold

import config as C
from fit_irt import fit_irt


# ---------------------------------------------------------------------------
# Loading: every frame leaves here grouped by student, in position order.
# ---------------------------------------------------------------------------
def load_rows(ds: str, which: str) -> pd.DataFrame:
    cfg = C.DATASETS[ds]
    df = pd.read_parquet(cfg[which])

    if cfg["order"] == "position":
        df = df.sort_values(["user_id", "position"], kind="mergesort")
    elif cfg["order"] == "sort":
        df = df.sort_values(["user_id"] + cfg["sort_cols"], kind="mergesort")
    elif cfg["order"] == "file":
        # Keep saved order. Each student's rows must already be one contiguous block.
        starts = df["user_id"].ne(df["user_id"].shift()).sum()
        assert starts == df["user_id"].nunique(), f"{ds}: student rows are not contiguous"
    df = df.reset_index(drop=True)
    df["position"] = df.groupby("user_id", sort=False).cumcount()
    return df


# ---------------------------------------------------------------------------
# 4.1 Order-based columns. Uses only strictly earlier rows of the same student.
# ---------------------------------------------------------------------------
def add_order_columns(df: pd.DataFrame, qcol: str, scol: str) -> pd.DataFrame:
    df = df.copy()
    df["n_interactions"] = df.groupby("user_id", sort=False)["user_id"].transform("size")
    df["is_first_encounter"] = ~df.duplicated(["user_id", qcol], keep="first")
    g = df.groupby(["user_id", scol], sort=False)
    df["prior_attempts_skill"] = g.cumcount()
    df["prior_correct_skill"] = g["correct"].cumsum() - df["correct"]
    df["prior_incorrect_skill"] = df["prior_attempts_skill"] - df["prior_correct_skill"]
    return df


# ---------------------------------------------------------------------------
# 4.2 Early window. ONE function used for both inclusion and windows.
# ---------------------------------------------------------------------------
def early_window_lengths(df: pd.DataFrame) -> pd.DataFrame:
    """Per student: n_rows, n_first, early_len, n_eval, eligible.
    Same formula as the cleaning notebooks: max(ceil(40% of rows), rows to 20th first encounter).
    """
    fe_cum = df.groupby("user_id", sort=False)["is_first_encounter"].cumsum()
    hit = df.loc[df["is_first_encounter"] & (fe_cum == C.MIN_FIRST_ENCOUNTERS), ["user_id", "position"]]
    rows_to_20 = hit.set_index("user_id")["position"] + 1

    s = df.groupby("user_id", sort=False).agg(
        n_rows=("position", "size"), n_first=("is_first_encounter", "sum"))
    s["fraction_len"] = np.ceil(C.EARLY_FRACTION * s["n_rows"]).astype(int)
    s["rows_to_20th"] = rows_to_20.reindex(s.index)
    s["early_len"] = np.maximum(s["fraction_len"], s["rows_to_20th"].fillna(np.inf))
    s["n_eval"] = s["n_rows"] - s["early_len"]
    s["eligible"] = (s["n_first"] >= C.MIN_FIRST_ENCOUNTERS) & (s["n_eval"] >= C.MIN_EVAL_ROWS)
    return s.reset_index()


def add_windows(df: pd.DataFrame, win: pd.DataFrame) -> pd.DataFrame:
    df = df.merge(win[["user_id", "early_len"]], on="user_id", how="left", validate="many_to_one")
    df["in_early_window"] = df["position"] < df["early_len"]
    df["is_eval_target"] = ~df["in_early_window"]
    return df.drop(columns="early_len")


# ---------------------------------------------------------------------------
# 4.6 / 4.7 Groups
# ---------------------------------------------------------------------------
def quartiles(theta: pd.Series) -> pd.Series:
    r = theta.rank(method="first")
    return (1 + np.floor(4 * (r - 1) / len(theta))).astype(int)


def sd_group(z: pd.Series) -> pd.Series:
    k = np.clip(np.floor(z / C.SD_STEP), -4, 3).astype(int)
    return pd.Series(np.where(k >= 0, k + 1, k), index=z.index)


def sd_label(g: int) -> str:
    k = g - 1 if g > 0 else g                       # back to bin index -4..3
    lo, hi = k * C.SD_STEP, (k + 1) * C.SD_STEP
    if k == -4:
        return f"below {hi:+.1f} SD"
    if k == 3:
        return f"{lo:+.1f} SD and above"
    return f"{lo:+.1f} to {hi:+.1f} SD"


def sd_edges(g: int):
    k = g - 1 if g > 0 else g
    lo = -np.inf if k == -4 else k * C.SD_STEP
    hi = np.inf if k == 3 else (k + 1) * C.SD_STEP
    return lo, hi


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def enrich(ds: str):
    cfg = C.DATASETS[ds]
    q, sk = cfg["question_col"], cfg["skill_col"]
    print(f"\n=== {ds} ===")

    # 4.1 + 4.2 on included students
    df = add_order_columns(load_rows(ds, "filtered"), q, sk)
    win = early_window_lengths(df)
    assert win["eligible"].all(), (
        f"{ds}: {int((~win['eligible']).sum())} students in the filtered file fail the "
        "inclusion rule -> notebook filter and enrich.py disagree. Fix before continuing.")
    df = add_windows(df, win)
    flt = cfg.get("irt_filter")
    df["is_original"] = df.eval(flt).astype(bool) if flt else True
    df["is_scored"] = df["is_eval_target"] & df["is_original"]      # Phase 5 scores only these

    # 4.3 theta_early: early-window first encounters of real items only
    early_resp = df.loc[df["in_early_window"] & df["is_first_encounter"] & df["is_original"],
                        ["user_id", q, "correct"]]
    missing = set(df["user_id"]) - set(early_resp["user_id"])
    assert not missing, f"{ds}: {len(missing)} students have no early original-question answers"
    st_early, items_early, rep_early = fit_irt(early_resp, q, f"{ds}_early")
    items_early.to_csv(C.RESULTS_DIR / f"irt_items_{ds}.csv", index=False)

    # Scaffolding sensitivity: the same fit with every row as an item (the previous version)
    st_alt, rep_alt = None, None
    if flt:
        alt_resp = df.loc[df["in_early_window"] & df["is_first_encounter"], ["user_id", q, "correct"]]
        st_alt, _, rep_alt = fit_irt(alt_resp, q, f"{ds}_early_allrows")

    # 4.4 theta_all: all first encounters, all cleaned students (included + excluded)
    dfa = add_order_columns(load_rows(ds, "unfiltered"), q, sk)
    win_all = early_window_lengths(dfa)
    keep_a = dfa.eval(flt).astype(bool) if flt else True
    all_resp = dfa.loc[dfa["is_first_encounter"] & keep_a, ["user_id", q, "correct"]]
    st_all, _, rep_all = fit_irt(all_resp, q, f"{ds}_all")

    # 4.3 done-when gate: stop before anything is written if IRT is not trustworthy
    problems = []
    for tag, rep in (("early", rep_early), ("all", rep_all), ("early_allrows", rep_alt)):
        if rep is None:
            continue
        if not rep["all_converged"]:
            problems.append(f"{tag}: IRT did not converge (raise IRT_MAX_EPOCHS or lower IRT_LR)")
        if rep["min_seed_corr"] < C.IRT_SEED_CORR_MIN:
            problems.append(f"{tag}: seed correlation {rep['min_seed_corr']:.4f} < {C.IRT_SEED_CORR_MIN}")
    if problems:
        raise RuntimeError(f"{ds} NOT frozen (nothing written):\n  " + "\n  ".join(problems))

    # Student table (sorted by user_id so rank ties break deterministically)
    st = (win[["user_id", "n_rows", "n_first", "early_len", "n_eval"]]
          .rename(columns={"n_rows": "n_interactions"})
          .merge(st_early.rename(columns={"theta": "theta_early", "theta_sd": "theta_early_sd"}),
                 on="user_id", how="left", validate="one_to_one")
          .merge(st_all.rename(columns={"theta": "theta_all", "theta_sd": "theta_all_sd"}),
                 on="user_id", how="left", validate="one_to_one")
          .sort_values("user_id").reset_index(drop=True))
    st["early_len"] = st["early_len"].astype(int)
    st["n_eval"] = st["n_eval"].astype(int)
    assert st["theta_early"].notna().all() and st["theta_all"].notna().all()

    # 4.5 standardise over included students
    mu, sd = st["theta_early"].mean(), st["theta_early"].std(ddof=0)
    st["z_early"] = (st["theta_early"] - mu) / sd
    st["theta_sd_z"] = st["theta_early_sd"] / sd

    # 4.6 / 4.7 groups
    st["quartile"] = quartiles(st["theta_early"])
    st["quartile_all"] = quartiles(st["theta_all"])
    st["sd_group"] = sd_group(st["z_early"])
    st["sd_group_label"] = st["sd_group"].map(sd_label)

    # 4.8 grouping certainty (normal approx. around theta_early)
    qmax = st.groupby("quartile")["theta_early"].max()
    qmin = st.groupby("quartile")["theta_early"].min()
    cuts = {k: (qmax[k] + qmin[k + 1]) / 2 for k in (1, 2, 3)}
    lo_q = st["quartile"].map({1: -np.inf, 2: cuts[1], 3: cuts[2], 4: cuts[3]})
    hi_q = st["quartile"].map({1: cuts[1], 2: cuts[2], 3: cuts[3], 4: np.inf})
    s_ = st["theta_early_sd"]
    st["p_in_quartile"] = norm.cdf((hi_q - st["theta_early"]) / s_) - norm.cdf((lo_q - st["theta_early"]) / s_)
    lo_z = st["sd_group"].map(lambda g: sd_edges(g)[0])
    hi_z = st["sd_group"].map(lambda g: sd_edges(g)[1])
    st["p_in_sd_group"] = (norm.cdf((hi_z - st["z_early"]) / st["theta_sd_z"])
                           - norm.cdf((lo_z - st["z_early"]) / st["theta_sd_z"]))
    acc = early_resp.groupby("user_id")["correct"].mean()
    st["early_all_same"] = st["user_id"].map(acc).isin([0.0, 1.0])
    st["early_accuracy"] = st["user_id"].map(acc)

    # A17: MCAS (sentinel values -> missing)
    sanity = {}
    if cfg["mcas"] is not None:
        mc = pd.read_parquet(cfg["mcas"])[["user_id", "MCAS"]]
        bad = mc["MCAS"] < C.MCAS_MIN_VALID
        sanity["mcas_sentinel_or_invalid"] = int(bad.sum())
        mc.loc[bad, "MCAS"] = np.nan
        st = st.merge(mc, on="user_id", how="left", validate="one_to_one")
        ok = st["MCAS"].notna()
        st["mcas_quartile"] = pd.NA
        st.loc[ok, "mcas_quartile"] = quartiles(st.loc[ok, "MCAS"]).values
        st["mcas_quartile"] = st["mcas_quartile"].astype("Int64")

    # 4.9 group sizes + pre-registered merges
    sizes = pd.concat([
        st["quartile"].value_counts().sort_index().rename("n").reset_index()
          .rename(columns={"quartile": "group"}).assign(kind="quartile"),
        st["sd_group"].value_counts().reindex([-4, -3, -2, -1, 1, 2, 3, 4], fill_value=0)
          .rename("n").rename_axis("group").reset_index().assign(kind="sd_group"),
    ])[["kind", "group", "n"]]
    sizes.to_csv(C.RESULTS_DIR / f"group_sizes_{ds}.csv", index=False)
    merges = [{"dataset": ds, "group": g, "n_students": int(n), "merge_into": int(np.sign(g) * 3),
               "rule": f"n < {C.MIN_OUTER_GROUP}", "decided_on": str(date.today())}
              for g, n in sizes.loc[(sizes["kind"] == "sd_group") & (sizes["group"].abs() == 4), ["group", "n"]].values
              if n < C.MIN_OUTER_GROUP]
    mpath = C.RESULTS_DIR / "group_merges.csv"
    cols = ["dataset", "group", "n_students", "merge_into", "rule", "decided_on"]
    old = pd.read_csv(mpath) if mpath.exists() else pd.DataFrame(columns=cols)
    keep = [x for x in (old[old["dataset"] != ds], pd.DataFrame(merges, columns=cols)) if len(x)]
    out = pd.concat(keep) if keep else pd.DataFrame(columns=cols)
    out = out.astype({"group": int, "n_students": int, "merge_into": int}) if len(out) else out
    out.to_csv(mpath, index=False)

    # 4.10 folds (one column shared by every model)
    y = st["quartile"].to_numpy()
    st["fold"] = -1
    for k, (_, te) in enumerate(StratifiedKFold(C.N_FOLDS, shuffle=True, random_state=C.FOLD_SEED).split(st, y)):
        st.loc[te, "fold"] = k
    st["val_bucket"] = -1
    for k, (_, te) in enumerate(StratifiedKFold(C.N_VAL_BUCKETS, shuffle=True, random_state=C.VAL_SEED).split(st, y)):
        st.loc[te, "val_bucket"] = k

    # 4.11 sanity checks
    r_n = spearmanr(st["theta_early"], st["n_interactions"])
    sanity.update({
        "theta_vs_n_interactions_spearman": float(r_n.statistic),
        "theta_vs_n_interactions_p": float(r_n.pvalue),
        "kappa_quartile_vs_quartile_all": float(cohen_kappa_score(st["quartile"], st["quartile_all"])),
        "kappa_quartile_vs_quartile_all_weighted": float(
            cohen_kappa_score(st["quartile"], st["quartile_all"], weights="linear")),
        "mean_p_in_quartile": float(st["p_in_quartile"].mean()),
        "mean_p_in_sd_group": float(st["p_in_sd_group"].mean()),
        "pct_early_all_same": float(100 * st["early_all_same"].mean()),
        "theta_mean": float(mu), "theta_sd": float(sd),
        "quartile_cut_points_theta": [float(cuts[k]) for k in (1, 2, 3)],
        "irt_early": rep_early, "irt_all": rep_all,
    })
    if st_alt is not None:
        st = st.merge(st_alt[["user_id", "theta"]].rename(columns={"theta": "theta_early_allrows"}),
                      on="user_id", how="left", validate="one_to_one")
        q_alt = quartiles(st["theta_early_allrows"])
        sanity["scaffold_sensitivity"] = {
            "irt_filter": flt,
            "n_items_filtered": rep_early["n_items"], "n_items_allrows": rep_alt["n_items"],
            "n_responses_filtered": rep_early["n_responses"], "n_responses_allrows": rep_alt["n_responses"],
            "pearson_theta": float(pearsonr(st["theta_early"], st["theta_early_allrows"]).statistic),
            "kappa_quartile": float(cohen_kappa_score(st["quartile"], q_alt)),
            "kappa_quartile_weighted": float(cohen_kappa_score(st["quartile"], q_alt, weights="linear")),
            "min_seed_corr_allrows": rep_alt["min_seed_corr"],
        }
    sanity["pct_rows_scored"] = float(100 * df["is_scored"].mean())
    if "MCAS" in st:
        ok = st["MCAS"].notna()
        sanity["theta_vs_mcas_pearson"] = float(pearsonr(st.loc[ok, "theta_early"], st.loc[ok, "MCAS"]).statistic)
        sanity["theta_vs_mcas_spearman"] = float(spearmanr(st.loc[ok, "theta_early"], st.loc[ok, "MCAS"]).statistic)
        sanity["n_with_mcas"] = int(ok.sum())
    # (d) excluded vs included, on theta_all and raw accuracy
    excl_ids = set(win_all.loc[~win_all["user_id"].isin(st["user_id"]), "user_id"])
    th_all = st_all.set_index("user_id")["theta"]
    acc_all = dfa.groupby("user_id")["correct"].mean()
    inc, exc = th_all[th_all.index.isin(st["user_id"])], th_all[th_all.index.isin(excl_ids)]
    sanity["excluded_vs_included"] = {
        "n_included": int(len(inc)), "n_excluded": int(len(exc)),
        "theta_all_mean_included": float(inc.mean()),
        "theta_all_mean_excluded": float(exc.mean()) if len(exc) else None,
        "accuracy_mean_included": float(acc_all[acc_all.index.isin(st["user_id"])].mean()),
        "accuracy_mean_excluded": float(acc_all[acc_all.index.isin(excl_ids)].mean()) if len(exc) else None,
        "mannwhitney_p_theta_all": float(mannwhitneyu(inc, exc).pvalue) if len(exc) else None,
    }
    (C.RESULTS_DIR / f"sanity_{ds}.json").write_text(json.dumps(sanity, indent=2))

    # 4.12 join, write, freeze
    df = df.drop(columns=[c for c in C.LEAKY_COLS if c in df.columns])
    # MCAS / early_accuracy stay in the students file only: never next to model inputs
    stu_cols = [c for c in st.columns
                if c not in ("n_interactions", "MCAS", "mcas_quartile", "early_accuracy")]
    df = df.drop(columns="n_interactions").merge(
        st[stu_cols + ["n_interactions"]], on="user_id", how="left", validate="many_to_one")
    assert df.notna().all().all(), "missing values after join"

    C.OUT_DIR.mkdir(exist_ok=True)
    p_int = C.OUT_DIR / f"{ds}_interactions.parquet"
    p_stu = C.OUT_DIR / f"{ds}_students.parquet"
    df.to_parquet(p_int, index=False)
    st.to_parquet(p_stu, index=False)
    write_checksums(ds, [p_int, p_stu])

    print(f"  students={len(st):,} rows={len(df):,} eval rows={int(df['is_eval_target'].sum()):,}")
    print(f"  quartile sizes={st['quartile'].value_counts().sort_index().tolist()} "
          f"sd groups={st['sd_group'].value_counts().sort_index().to_dict()}")
    print(f"  {ds} done and frozen.")


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_checksums(ds, paths):
    start, end = f"<!-- {ds}:start -->", f"<!-- {ds}:end -->"
    block = "\n".join([start, f"### {ds} (frozen {date.today()})"] +
                      [f"- `{p.name}`: `{sha256(p)}`" for p in paths] + [end])
    text = C.DATA_MD.read_text() if C.DATA_MD.exists() else "# Frozen data checksums (SHA-256)\n"
    pattern = re.compile(re.escape(start) + ".*?" + re.escape(end), re.S)
    text = pattern.sub(block, text) if pattern.search(text) else text.rstrip() + "\n\n" + block + "\n"
    C.DATA_MD.write_text(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(C.DATASETS) + ["all"], required=True)
    args = ap.parse_args()
    C.RESULTS_DIR.mkdir(exist_ok=True)
    for ds in (C.DATASETS if args.dataset == "all" else [args.dataset]):
        enrich(ds)
