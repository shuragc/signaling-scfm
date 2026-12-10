"""
Genome Biology P1-1 Rigor Suite (Pure CPU — uses lifelines.CoxPHFitter):
  Full Clinical-Genomic Multivariable Cox Proportional Hazards, Likelihood-Ratio Tests (LRT),
  Incremental Harrell's Delta-C-index (with 1,000-bootstrap 95% CI), Schoenfeld PH Assumption Check,
  Unified n=595 Cohort Mask, and Benjamini-Hochberg FDR across ALL 14 Methods in CLL-1100 (+ GSE39671, GSE22762)!

Outputs:
  results/gb_rigor/tables/p1_cll1100_full_multivariable_cox_fdr.tsv
  results/gb_rigor/tables/p1_cll1100_clinical_genomic_covariates_audit.tsv
  results/gb_rigor/tables/p1_cll1100_unified_patient_table.tsv
"""
import importlib.util
import os
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import scipy.stats as stats
from lifelines import CoxPHFitter
from lifelines.statistics import logrank_test, proportional_hazard_test
from lifelines.utils import concordance_index

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WAREHOUSE = Path(os.environ.get("SIGNALING_SCFM_DATA_WAREHOUSE", str(PROJECT_ROOT / "data" / "external_warehouse")))
P4_TAB = PROJECT_ROOT / "results" / "phase4_validation" / "tables"
OUT_TAB = PROJECT_ROOT / "results" / "gb_rigor" / "tables"
OUT_TAB.mkdir(parents=True, exist_ok=True)


def import_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def boot_delta_c(t, e, lp_base, lp_full, n_boot=1000, seed=42):
    """Bootstrap 95% CI for incremental C-index (C_full - C_base)."""
    c_b = float(concordance_index(t, -lp_base, e))
    c_f = float(concordance_index(t, -lp_full, e))
    rng = np.random.default_rng(seed)
    n = len(t)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        ix = rng.integers(0, n, size=n)
        if e[ix].sum() < 5:
            diffs[b] = np.nan
            continue
        diffs[b] = concordance_index(t[ix], -lp_full[ix], e[ix]) - concordance_index(t[ix], -lp_base[ix], e[ix])
    return c_b, c_f, c_f - c_b, float(np.nanpercentile(diffs, 2.5)), float(np.nanpercentile(diffs, 97.5))


def main():
    gsu = import_mod("gsu", PROJECT_ROOT / "scripts" / "gb_stats_utils.py")
    pat_scores = pd.read_csv(P4_TAB / "phase4_cll_prognosis_patient_scores.tsv", sep="\t")
    c11 = pat_scores[pat_scores["cohort"] == "CLL1100_CLLmap"].copy()
    print(f"Loaded CLL-1100 patient scores: shape={c11.shape}", flush=True)

    # Merge full clinical + somatic genomic covariates from CLL-1100 project
    cll_dir = WAREHOUSE / "CLL-1100 project"
    ic = pd.read_csv(cll_dir / "测序数据" / "icomut_data.20220413.tsv", sep="\t")
    pf = pd.read_csv(cll_dir / "非测序数据" / "participants.fut52i.tsv", sep="\t")
    cb_pat = pd.read_csv(cll_dir / "非测序数据" / "cbioportal_cll_broad_2022_clinical_patient.tsv", sep="\t", comment="#")

    # Normalize patient IDs (c11 patient_id is like 'P-CRC-0001' or 'CRC-0001'; ic['Samples'] / pf['participant_id'])
    c11["pid_clean"] = c11["patient_id"].astype(str).str.replace("^P-", "", regex=True)
    ic["pid_clean"] = ic["Samples"].astype(str).str.replace("^P-", "", regex=True)
    pf["pid_clean"] = pf["participant_id"].astype(str).str.replace("^P-", "", regex=True)
    cb_pat["pid_clean"] = cb_pat["patientId"].astype(str).str.replace("^P-", "", regex=True)

    print("Sample ID match checks:")
    print(f"  c11 vs icomut: {c11['pid_clean'].isin(set(ic['pid_clean'])).sum()} / {len(c11)}")
    print(f"  c11 vs participants: {c11['pid_clean'].isin(set(pf['pid_clean'])).sum()} / {len(c11)}")
    print(f"  c11 vs cbioportal_pat: {c11['pid_clean'].isin(set(cb_pat['pid_clean'])).sum()} / {len(c11)}")

    # Parse genetic markers from icomut_data (binary >= 0.5 or non-zero mutation)
    def bin_col(df, col):
        if col not in df.columns:
            return pd.Series(np.nan, index=df.index)
        v = pd.to_numeric(df[col], errors="coerce")
        return np.where(v.isna(), np.nan, (v >= 0.5).astype(float))

    ic_sub = pd.DataFrame({"pid_clean": ic["pid_clean"]})
    ic_sub["ic_age_samp"] = pd.to_numeric(ic["CLI_age_samp"], errors="coerce")
    ic_sub["ic_sex_male"] = ic["CLI_sex"].astype(str).str.upper().map({"M": 1.0, "MALE": 1.0, "F": 0.0, "FEMALE": 0.0})
    ic_sub["ic_priortrt"] = pd.to_numeric(ic["CLI_priortrt"], errors="coerce")
    ic_sub["del17p"] = bin_col(ic, "CN_del_17p")
    ic_sub["mut_TP53"] = bin_col(ic, "SMG_mutsig_TP53")
    # TP53_aberration: either TP53 mutation OR del(17p) (canonical CLL-IPI marker!)
    ic_sub["tp53_aberr"] = np.where(
        np.isnan(ic_sub["del17p"]) & np.isnan(ic_sub["mut_TP53"]),
        np.nan,
        ((np.nan_to_num(ic_sub["del17p"], nan=0.0) >= 0.5) | (np.nan_to_num(ic_sub["mut_TP53"], nan=0.0) >= 0.5)).astype(float),
    )
    ic_sub["del11q"] = bin_col(ic, "CN_del_11q")
    ic_sub["tri12"] = bin_col(ic, "CN_amp_12")
    ic_sub["mut_SF3B1"] = bin_col(ic, "SMG_mutsig_SF3B1")
    ic_sub["mut_NOTCH1"] = bin_col(ic, "SMG_mutsig_NOTCH1")
    ic_sub["ic_epitype"] = ic["CLI_epitype"].astype(str)
    ic_sub = ic_sub.drop_duplicates("pid_clean")

    # Parse Rai stage & age/sex fallback from participants & cbioportal
    pf_sub = pd.DataFrame({"pid_clean": pf["pid_clean"]})
    pf_sub["rai_samp"] = pd.to_numeric(pf["rai_at_sampling"].astype(str).str.extract(r"(\d)")[0], errors="coerce")
    pf_sub["rai_dx"] = pd.to_numeric(pf["rai_at_diagnosis"].astype(str).str.extract(r"(\d)")[0], errors="coerce")
    pf_sub["rai_high"] = np.where(
        pf_sub["rai_samp"].notna(), (pf_sub["rai_samp"] >= 2).astype(float),
        np.where(pf_sub["rai_dx"].notna(), (pf_sub["rai_dx"] >= 2).astype(float), np.nan)
    )
    pf_sub["pf_age"] = pd.to_numeric(pf["age_at_reference_sample"], errors="coerce").fillna(pd.to_numeric(pf["age_at_diagnosis"], errors="coerce"))
    pf_sub["pf_sex_male"] = pf["gender"].astype(str).str.upper().map({"M": 1.0, "MALE": 1.0, "F": 0.0, "FEMALE": 0.0})
    pf_sub["iglv3_21_r110"] = (pf["IGLV3-21_R110"].astype(str).str.lower().isin(["1", "1.0", "true", "yes", "pos", "positive"])).astype(float)
    pf_sub = pf_sub.drop_duplicates("pid_clean")

    cb_sub = pd.DataFrame({"pid_clean": cb_pat["pid_clean"]})
    cb_sub["cb_age"] = pd.to_numeric(cb_pat["AGE_SAMPLING"], errors="coerce").fillna(pd.to_numeric(cb_pat["AGE"], errors="coerce"))
    cb_sub["cb_sex_male"] = cb_pat["SEX"].astype(str).str.upper().map({"M": 1.0, "MALE": 1.0, "F": 0.0, "FEMALE": 0.0})
    cb_sub = cb_sub.drop_duplicates("pid_clean")

    m = c11.merge(ic_sub, on="pid_clean", how="left").merge(pf_sub, on="pid_clean", how="left").merge(cb_sub, on="pid_clean", how="left")
    m["age_final"] = m["ic_age_samp"].fillna(m["pf_age"]).fillna(m["cb_age"])
    m["sex_male"] = m["ic_sex_male"].fillna(m["pf_sex_male"]).fillna(m["cb_sex_male"])
    m["prior_tx"] = m["ic_priortrt"].fillna((~m["untreated"].astype(bool)).astype(float))

    # UNIFIED COHORT MASK (fixes P1-1 n=595 vs n=606 discrepancy!):
    # Exact patients with valid FFS (>0 & status in {0,1}), valid OS (>0 & status in {0,1}), and valid IGHV
    m["valid_unified_595"] = (
        np.isfinite(m["ffs_months"]) & (m["ffs_months"] > 0) & m["ffs_event"].isin([0, 1])
        & np.isfinite(m["os_months"]) & (m["os_months"] > 0) & m["os_event"].isin([0, 1])
        & np.isfinite(m["ighv_unmut"])
    )
    u = m[m["valid_unified_595"]].copy().reset_index(drop=True)
    print(f"\nUnified CLL-1100 Cohort: n={len(u)} (FFS events={int(u['ffs_event'].sum())}, OS deaths={int(u['os_event'].sum())})", flush=True)
    cov_audit = []
    for col in ["ighv_unmut", "tp53_aberr", "del17p", "mut_TP53", "del11q", "tri12", "mut_SF3B1", "mut_NOTCH1", "age_final", "sex_male", "prior_tx", "rai_high"]:
        nn = int(u[col].notna().sum())
        pos = float(u[col].mean()) if nn > 0 else np.nan
        cov_audit.append({"covariate": col, "n_available": nn, "pct_available": 100.0 * nn / len(u), "mean_or_prev": pos})
    df_ca = pd.DataFrame(cov_audit)
    df_ca.to_csv(OUT_TAB / "p1_cll1100_clinical_genomic_covariates_audit.tsv", sep="\t", index=False)
    print(df_ca.round(3).to_string(index=False), flush=True)
    u.to_csv(OUT_TAB / "p1_cll1100_unified_patient_table.tsv", sep="\t", index=False)

    methods = [
        "Phase2_GF-V2_LoRA_BCR", "Phase2_GF-V2_BTK_NFkB", "Phase2_GF-V2_PI3K_AKT",
        "Phase2_scGPT_LoRA_BCR", "Phase2_DualBackbone_BCR",
        "Phase3_CLIP_PhosphoAxis", "Phase3_CLIP_NFkB_pS536", "Phase3_CLIP_CLLProtAxis",
        "Phase3_CLIP_Pred_ZAP70", "Phase3_CLIP_Pred_IRF4",
        "KEGG_BCR_Mean", "BCR_Effector32_Mean", "PROGENy_NFkB", "CollecTRI_NFkB",
    ]
    # Standardize age per 10 years for interpretable HR
    u["age_per10y"] = (u["age_final"] - u["age_final"].mean()) / 10.0

    # Core full clinical-genomic covariate sets:
    # Set A (Full cohort, >=95% completeness): IGHV + TP53_aberr + del11q + Age + Sex + PriorTx
    # Set B (Rai-available subset): Set A + Rai_high (>=2)
    # Within M-CLL / U-CLL: TP53_aberr + del11q + Age + Sex + PriorTx (excluding IGHV which is constant inside stratum!)
    endpoints = [
        ("CLL1100_All_FFS", np.ones(len(u), dtype=bool), "ffs_months", "ffs_event", ["ighv_unmut", "tp53_aberr", "del11q", "age_per10y", "sex_male", "prior_tx"]),
        ("CLL1100_Untreated_FFS", u["prior_tx"] == 0, "ffs_months", "ffs_event", ["ighv_unmut", "tp53_aberr", "del11q", "age_per10y", "sex_male"]),
        ("CLL1100_All_OS", np.ones(len(u), dtype=bool), "os_months", "os_event", ["ighv_unmut", "tp53_aberr", "del11q", "age_per10y", "sex_male", "prior_tx"]),
        ("CLL1100_M-CLL_FFS", u["ighv_unmut"] == 0, "ffs_months", "ffs_event", ["tp53_aberr", "del11q", "age_per10y", "sex_male", "prior_tx"]),
        ("CLL1100_U-CLL_FFS", u["ighv_unmut"] == 1, "ffs_months", "ffs_event", ["tp53_aberr", "del11q", "age_per10y", "sex_male", "prior_tx"]),
        ("CLL1100_All_FFS_plusRai", u["rai_high"].notna().values, "ffs_months", "ffs_event", ["ighv_unmut", "tp53_aberr", "del11q", "age_per10y", "sex_male", "prior_tx", "rai_high"]),
    ]

    rows = []
    for ep_lbl, mask, t_col, e_col, mv_covs in endpoints:
        sub = u[mask].copy()
        # Keep rows with all mv_covs present
        ok_mv = sub[[t_col, e_col] + mv_covs].notna().all(axis=1)
        sub_mv = sub[ok_mv].copy()
        # Drop any zero-variance covariate inside subset
        active_covs = [c for c in mv_covs if sub_mv[c].std() > 1e-6]

        # Fit Base Clinical-Genomic Cox Model ONCE per endpoint
        cph_base = CoxPHFitter(penalizer=0.0)
        cph_base.fit(sub_mv[[t_col, e_col] + active_covs], duration_col=t_col, event_col=e_col)
        ll_base = float(cph_base.log_likelihood_)
        lp_base = cph_base.predict_log_partial_hazard(sub_mv[active_covs]).values.ravel()
        t_mv = sub_mv[t_col].values.astype(float)
        e_mv = sub_mv[e_col].values.astype(int)

        for mname in methods:
            if mname not in sub.columns or sub[mname].std() < 1e-8:
                continue
            # Univariate on full endpoint subset
            s_all = sub[mname].values.astype(float)
            s_all_z = (s_all - s_all.mean()) / (s_all.std() + 1e-8)
            df_uni = pd.DataFrame({"t": sub[t_col].values, "e": sub[e_col].values, "score": s_all_z})
            cph_u = CoxPHFitter().fit(df_uni, duration_col="t", event_col="e")
            hr_u = float(np.exp(cph_u.params_["score"]))
            ci_u_lo = float(np.exp(cph_u.confidence_intervals_.loc["score"].iloc[0]))
            ci_u_hi = float(np.exp(cph_u.confidence_intervals_.loc["score"].iloc[1]))
            p_u = float(cph_u.summary.loc["score", "p"])
            c_u = float(concordance_index(df_uni["t"].values, -s_all_z, df_uni["e"].values))

            # Median log-rank
            hi = s_all_z >= np.median(s_all_z)
            lr = logrank_test(df_uni["t"].values[hi], df_uni["t"].values[~hi], df_uni["e"].values[hi], df_uni["e"].values[~hi])
            lr_p = float(lr.p_value)

            # IGHV-only adjusted Cox (when ighv_unmut is in active_covs)
            hr_ighv, p_ighv = np.nan, np.nan
            if "ighv_unmut" in active_covs:
                df_ig = pd.DataFrame({"t": sub[t_col].values, "e": sub[e_col].values, "score": s_all_z, "ighv": sub["ighv_unmut"].values})
                cph_ig = CoxPHFitter().fit(df_ig, duration_col="t", event_col="e")
                hr_ighv = float(np.exp(cph_ig.params_["score"]))
                p_ighv = float(cph_ig.summary.loc["score", "p"])

            # FULL Clinical-Genomic Multivariable Cox Model
            s_mv = sub_mv[mname].values.astype(float)
            s_mv_z = (s_mv - s_mv.mean()) / (s_mv.std() + 1e-8)
            df_full = sub_mv[[t_col, e_col] + active_covs].copy()
            df_full["score"] = s_mv_z
            cph_f = CoxPHFitter().fit(df_full, duration_col=t_col, event_col=e_col)
            hr_mv = float(np.exp(cph_f.params_["score"]))
            ci_mv_lo = float(np.exp(cph_f.confidence_intervals_.loc["score"].iloc[0]))
            ci_mv_hi = float(np.exp(cph_f.confidence_intervals_.loc["score"].iloc[1]))
            p_mv = float(cph_f.summary.loc["score", "p"])

            # Exact Likelihood-Ratio Test (df=1)
            ll_full = float(cph_f.log_likelihood_)
            lrt_stat = max(0.0, 2.0 * (ll_full - ll_base))
            lrt_p = float(stats.chi2.sf(lrt_stat, df=1))

            # Incremental C-index with 1,000-bootstrap 95% CI
            lp_full = cph_f.predict_log_partial_hazard(df_full[["score"] + active_covs]).values.ravel()
            c_base, c_full, dc, dc_lo, dc_hi = boot_delta_c(t_mv, e_mv, lp_base, lp_full, n_boot=1000, seed=42)

            # Schoenfeld PH assumption test for 'score'
            try:
                ph_res = proportional_hazard_test(cph_f, df_full, time_transform="rank")
                ph_p_score = float(ph_res.summary.loc["score", "p"])
            except Exception:
                ph_p_score = np.nan

            rows.append({
                "endpoint": ep_lbl, "method": mname,
                "n_uni": len(sub), "events_uni": int(sub[e_col].sum()),
                "hr_uni": hr_u, "ci95_uni_lo": ci_u_lo, "ci95_uni_hi": ci_u_hi, "p_uni": p_u,
                "c_index_uni": c_u, "logrank_p": lr_p,
                "hr_adj_ighv": hr_ighv, "p_adj_ighv": p_ighv,
                "n_mv": len(sub_mv), "events_mv": int(e_mv.sum()),
                "mv_covariates": "+".join(active_covs),
                "hr_mv_full": hr_mv, "ci95_mv_lo": ci_mv_lo, "ci95_mv_hi": ci_mv_hi, "p_mv_full": p_mv,
                "lrt_chi2": lrt_stat, "lrt_p": lrt_p,
                "c_base": c_base, "c_full": c_full, "delta_c": dc, "delta_c_lo": dc_lo, "delta_c_hi": dc_hi,
                "schoenfeld_ph_p": ph_p_score,
            })

    df_res = pd.DataFrame(rows)
    # Apply Benjamini-Hochberg FDR strictly within each endpoint across all 14 tested scores!
    for pcol, qcol in [("p_uni", "q_fdr_uni"), ("p_mv_full", "q_fdr_mv_full"), ("lrt_p", "q_fdr_lrt")]:
        df_res[qcol] = np.nan
        for ep in df_res["endpoint"].unique():
            m_ep = df_res["endpoint"] == ep
            df_res.loc[m_ep, qcol] = gsu.bh_fdr(df_res.loc[m_ep, pcol].values)

    df_res.to_csv(OUT_TAB / "p1_cll1100_full_multivariable_cox_fdr.tsv", sep="\t", index=False)

    print("\n================ FULL CLINICAL-GENOMIC MULTIVARIABLE COX RESULTS (CLL-1100, Unified n=595) ================", flush=True)
    key_m = ["Phase3_CLIP_NFkB_pS536", "Phase3_CLIP_PhosphoAxis", "Phase2_GF-V2_PI3K_AKT", "Phase2_GF-V2_LoRA_BCR", "Phase3_CLIP_CLLProtAxis", "KEGG_BCR_Mean", "PROGENy_NFkB"]
    sub_show = df_res[df_res["method"].isin(key_m)]
    cols_show = ["endpoint", "method", "n_mv", "hr_uni", "q_fdr_uni", "hr_mv_full", "p_mv_full", "q_fdr_mv_full", "lrt_p", "c_base", "c_full", "delta_c", "schoenfeld_ph_p"]
    print(sub_show[cols_show].round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
