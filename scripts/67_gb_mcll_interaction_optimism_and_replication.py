"""
Genome Biology Revision — Item 5: Deep Clinical Prognostic Validation of M-CLL
  1. Verify exact CLLmap FFS definition (Knisbacher et al. 2022, PMC10084830):
     compare unified n=595 (M-CLL n=316) vs strictly treatment-naive n=556 (M-CLL n=304)
     & official `set_clinical_genomic_treatment_naive_mcll`.
  2. Formal IGHV x Score interaction test (Wald p + LRT p) in full CLL-1100 multivariable Cox PH.
  3. Internal Harrell bootstrap optimism-corrected C-index, optimism-corrected Delta-C,
     and bootstrap calibration slope (B = 1,000 resamples) in M-CLL FFS & All OS.
  4. Multi-center geographic replication inside CLL-1100 (ICGC Spain vs GCLLSG Germany vs US centers)
     with Cochran's Q & I^2 heterogeneity test.
  5. Independent external German RNA-seq replication in Meier-Abt 2021 (n=78 valid TTT; M-CLL n=40, U-CLL n=38)
     using strictly frozen Phase 2 GF-V2 + Phase 3 CCLE Heme155 RPPA CLIP (zero Meier-Abt training!).

Outputs:
  results/gb_rigor/tables/rev_mcll_interaction_and_naive_ffs.tsv
  results/gb_rigor/tables/rev_mcll_optimism_corrected_cindex.tsv
  results/gb_rigor/tables/rev_mcll_multicenter_and_external_meierabt.tsv
"""
import importlib.util
import os
import sys
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import scipy.stats as stats
import torch
from lifelines import CoxPHFitter
from lifelines.statistics import logrank_test, proportional_hazard_test
from lifelines.utils import concordance_index

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WAREHOUSE = Path(os.environ.get("SIGNALING_SCFM_DATA_WAREHOUSE", str(PROJECT_ROOT / "data" / "external_warehouse")))
OUT_TAB = PROJECT_ROOT / "results" / "gb_rigor" / "tables"
OUT_TAB.mkdir(parents=True, exist_ok=True)


def import_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fit_cox_safe(df_in, duration_col, event_col, penalizer=0.01):
    cph = CoxPHFitter(penalizer=penalizer)
    cph.fit(df_in, duration_col=duration_col, event_col=event_col)
    return cph


def harrell_optimism_bootstrap(df_full, base_covs, score_col, t_col, e_col, n_boot=1000, seed=42):
    """Exact Harrell (1996) bootstrap optimism correction for C-index, Delta-C, and calibration slope."""
    df = df_full[[t_col, e_col, score_col] + base_covs].dropna().reset_index(drop=True).copy()
    df[score_col] = (df[score_col] - df[score_col].mean()) / (df[score_col].std() + 1e-8)

    cph_b0 = fit_cox_safe(df[[t_col, e_col] + base_covs], t_col, e_col)
    cph_f0 = fit_cox_safe(df[[t_col, e_col, score_col] + base_covs], t_col, e_col)
    t_orig = df[t_col].values.astype(float)
    e_orig = df[e_col].values.astype(int)
    lp_b0 = cph_b0.predict_log_partial_hazard(df[base_covs]).values.ravel()
    lp_f0 = cph_f0.predict_log_partial_hazard(df[[score_col] + base_covs]).values.ravel()

    c_app_base = float(concordance_index(t_orig, -lp_b0, e_orig))
    c_app_full = float(concordance_index(t_orig, -lp_f0, e_orig))
    dc_app = c_app_full - c_app_base

    rng = np.random.default_rng(seed)
    n = len(df)
    opt_base, opt_full, opt_dc, cal_slopes, boot_dcs = [], [], [], [], []
    for _ in range(n_boot):
        ix = rng.integers(0, n, size=n)
        dfb = df.iloc[ix]
        if dfb[e_col].sum() < 10 or any(dfb[c].nunique() < 2 for c in base_covs):
            continue
        try:
            cb = fit_cox_safe(dfb[[t_col, e_col] + base_covs], t_col, e_col)
            cf = fit_cox_safe(dfb[[t_col, e_col, score_col] + base_covs], t_col, e_col)
            tb = dfb[t_col].values.astype(float)
            eb = dfb[e_col].values.astype(int)
            c_b_boot = float(concordance_index(tb, -cb.predict_log_partial_hazard(dfb[base_covs]).values.ravel(), eb))
            c_f_boot = float(concordance_index(tb, -cf.predict_log_partial_hazard(dfb[[score_col] + base_covs]).values.ravel(), eb))

            lp_b_test = cb.predict_log_partial_hazard(df[base_covs]).values.ravel()
            lp_f_test = cf.predict_log_partial_hazard(df[[score_col] + base_covs]).values.ravel()
            c_b_orig = float(concordance_index(t_orig, -lp_b_test, e_orig))
            c_f_orig = float(concordance_index(t_orig, -lp_f_test, e_orig))

            opt_base.append(c_b_boot - c_b_orig)
            opt_full.append(c_f_boot - c_f_orig)
            opt_dc.append((c_f_boot - c_b_boot) - (c_f_orig - c_b_orig))
            boot_dcs.append(c_f_orig - c_b_orig)

            cal_df = pd.DataFrame({t_col: t_orig, e_col: e_orig, "lp": lp_f_test})
            ccal = fit_cox_safe(cal_df, t_col, e_col, penalizer=0.0)
            cal_slopes.append(float(ccal.params_["lp"]))
        except Exception:
            continue

    mean_opt_b = float(np.mean(opt_base)) if opt_base else np.nan
    mean_opt_f = float(np.mean(opt_full)) if opt_full else np.nan
    mean_opt_dc = float(np.mean(opt_dc)) if opt_dc else np.nan
    return {
        "n_pts": int(n),
        "n_events": int(e_orig.sum()),
        "n_valid_boot": int(len(opt_dc)),
        "c_app_base": c_app_base,
        "opt_base": mean_opt_b,
        "c_corr_base": c_app_base - mean_opt_b,
        "c_app_full": c_app_full,
        "opt_full": mean_opt_f,
        "c_corr_full": c_app_full - mean_opt_f,
        "delta_c_app": dc_app,
        "opt_delta_c": mean_opt_dc,
        "delta_c_corr": dc_app - mean_opt_dc,
        "oob_delta_c_ci95_lo": float(np.percentile(boot_dcs, 2.5)) if boot_dcs else np.nan,
        "oob_delta_c_ci95_hi": float(np.percentile(boot_dcs, 97.5)) if boot_dcs else np.nan,
        "cal_slope_mean": float(np.mean(cal_slopes)) if cal_slopes else np.nan,
        "cal_slope_sd": float(np.std(cal_slopes)) if cal_slopes else np.nan,
    }


def score_meier_abt_frozen_clip():
    """Score Meier-Abt 2021 (n=82 RNA-seq) using STRICTLY FROZEN Phase 2 GF-V2 + Phase 3 CCLE Heme155 CLIP."""
    m31 = import_mod("m31", PROJECT_ROOT / "scripts" / "31_phase3_crossmodal_clip_alignment.py")
    m40 = import_mod("m40", PROJECT_ROOT / "scripts" / "40_phase4_cll_prognosis_and_multicohort_dlbcl.py")

    d = np.load(PROJECT_ROOT / "data" / "processed" / "phase3_crossmodal" / "meier_abt_cll_proteomics_paired.npz", allow_pickle=True)
    pids = d["patient_ids"].astype(str)
    emb_gf = d["emb_gf_p2"].astype(np.float32)
    z_gf = d["z_gf_p2"].astype(np.float32)
    bcr_gf = d["bcr_gf_p2"].astype(np.float32)
    br_gf = d["br_gf_p2"].astype(np.float32)
    bcr_sc = d["bcr_sc_p2"].astype(np.float32)
    X_base = d["X_base"].astype(np.float32)
    base_genes = d["base_genes"].astype(str).tolist()

    ck = torch.load(PROJECT_ROOT / "checkpoints" / "phase3_clip" / "ccle_heme_rppa_phospho_clip_gf_p2.pt",
                    map_location="cpu", weights_only=False)
    sig_names = np.asarray(ck["sig_names"], dtype=str)
    sc_x_mu = np.asarray(ck["sc_x_mean"], dtype=np.float32)
    sc_x_sd = np.maximum(np.asarray(ck["sc_x_scale"], dtype=np.float32), 1e-6)
    sc_y_mu = np.asarray(ck["sc_y_mean"], dtype=np.float32)
    sc_y_sd = np.asarray(ck["sc_y_scale"], dtype=np.float32)

    mdl = m31.CrossModalCLIPTower(ck["d_rna"], ck["d_sig"], hidden_dim=128, clip_dim=64)
    mdl.load_state_dict(ck["state_dict"])
    mdl.eval()

    X_cat = np.hstack([emb_gf, z_gf]).astype(np.float32)
    Xs = np.clip((X_cat - sc_x_mu) / sc_x_sd, -8.0, 8.0).astype(np.float32)
    with torch.no_grad():
        _, yh_s = mdl.forward_rna(torch.from_numpy(Xs))
    yh = yh_s.numpy() * sc_y_sd + sc_y_mu

    core5 = ["Akt_pS473", "Akt_pT308", "NF-kB-p65_pS536_Caution", "p70S6K_pT389", "S6_pS235_S236"]
    val4 = ["Akt_pS473", "Akt_pT308", "p70S6K_pT389", "S6_pS235_S236"]

    def make_axis(cols):
        ix = [int(np.where(sig_names == k)[0][0]) for k in cols]
        sub = yh[:, ix]
        return ((sub - sub.mean(0)) / (sub.std(0) + 1e-6)).mean(1)

    ph_core5 = make_axis(core5)
    ph_val4 = make_axis(val4)
    nfkb_caut = yh[:, int(np.where(sig_names == "NF-kB-p65_pS536_Caution")[0][0])]

    progeny_w = m40.load_progeny_nfkb()
    collectri_w = m40.load_collectri_nfkb()
    trad = m40.score_traditional_bulk(X_base, base_genes, progeny_w, collectri_w)

    df_sc = pd.DataFrame({
        "patID": pids,
        "Phase2_GF-V2_LoRA_BCR": bcr_gf,
        "Phase2_GF-V2_BTK_NFkB": br_gf[:, 0],
        "Phase2_GF-V2_PI3K_AKT": br_gf[:, 1],
        "Phase2_scGPT_LoRA_BCR": bcr_sc,
        "Phase3_CLIP_PhosphoAxis": ph_core5,
        "Phase3_CLIP_Val4_PhosphoAxis": ph_val4,
        "Phase3_CLIP_NFkB_pS536": nfkb_caut,
        "KEGG_BCR_Mean": trad["KEGG_BCR_Mean"],
        "BCR_Effector32_Mean": trad["BCR_Effector32_Mean"],
        "PROGENy_NFkB": trad["PROGENy_NFkB"],
    })

    ma_dir = PROJECT_ROOT / "data" / "processed" / "phase3_crossmodal" / "meier_abt_cll"
    pm = pd.read_csv(ma_dir / "patMeta.tsv", sep="\t")
    st = pd.read_csv(ma_dir / "survT.tsv", sep="\t")
    m = df_sc.merge(pm, left_on="patID", right_on="Patient.ID", how="left").merge(st, on="patID", how="left")
    m["ighv_m"] = (m["IGHV.status"].astype(str) == "M").astype(float)
    m["ighv_unmut"] = (m["IGHV.status"].astype(str) == "U").astype(float)
    tp53 = pd.to_numeric(m["TP53"], errors="coerce").fillna(0.0)
    d17 = pd.to_numeric(m["del17p"], errors="coerce").fillna(0.0)
    m["tp53_aberr"] = ((tp53 >= 0.5) | (d17 >= 0.5)).astype(float)
    m["del11q_bin"] = (pd.to_numeric(m["del11q"], errors="coerce").fillna(0.0) >= 0.5).astype(float)
    m["sex_male"] = (m["sex"].astype(str).str.lower() == "m").astype(float)
    m["age_10y"] = (pd.to_numeric(m["age"], errors="coerce") - pd.to_numeric(m["age"], errors="coerce").mean()) / 10.0
    m["prior_tx"] = (pd.to_numeric(m["pretreat"], errors="coerce").fillna(0.0) >= 0.5).astype(float)
    return m


def main():
    gsu = import_mod("gsu", PROJECT_ROOT / "scripts" / "gb_stats_utils.py")
    c11 = pd.read_csv(OUT_TAB / "p1_cll1100_unified_patient_table.tsv", sep="\t")
    pf_path = WAREHOUSE / "CLL-1100 project" / "非测序数据" / "participants.fut52i.tsv"
    pf = pd.read_csv(pf_path, sep="\t")
    pf["pid_clean"] = pf["participant_id"].astype(str).str.replace("^P-", "", regex=True)
    pf_keep = pf[["pid_clean", "cohort", "treatment_status_at_samp",
                  "set_clinical_genomic_treatment_naive_mcll",
                  "set_clinical_genomic_treatment_naive_ucll"]].drop_duplicates("pid_clean").rename(
        columns={"cohort": "cllmap_center"}
    )
    c11 = c11.merge(pf_keep, on="pid_clean", how="left")
    c11["ighv_m"] = 1.0 - c11["ighv_unmut"].astype(float)
    c11["age_10y"] = (c11["age_final"] - c11["age_final"].mean()) / 10.0
    c11["prior_tx_bin"] = c11["prior_tx"].fillna(0.0).astype(float)

    print("=== CLL-1100 Official CLLmap FFS Audit ===", flush=True)
    print(f"Unified n={len(c11)} | M-CLL={int((c11['ighv_m'] == 1).sum())} | U-CLL={int((c11['ighv_m'] == 0).sum())}", flush=True)
    print(f"Treatment-naive (untreated==True): All={int(c11['untreated'].sum())}, M-CLL={int((c11['untreated'] & (c11['ighv_m'] == 1)).sum())}", flush=True)
    tn_mcll_official = c11["set_clinical_genomic_treatment_naive_mcll"].astype(str).str.lower().isin(["1", "1.0", "true", "yes"])
    print(f"Official CLLmap `set_clinical_genomic_treatment_naive_mcll`: n={int(tn_mcll_official.sum())} (FFS events={int(c11.loc[tn_mcll_official, 'ffs_event'].sum())})", flush=True)
    print("Center distribution in M-CLL:", c11.loc[c11["ighv_m"] == 1, "cllmap_center"].value_counts(dropna=False).to_dict(), flush=True)

    methods = [
        "Phase3_CLIP_PhosphoAxis", "Phase3_CLIP_NFkB_pS536",
        "Phase2_GF-V2_LoRA_BCR", "Phase2_GF-V2_PI3K_AKT",
        "Phase3_CLIP_CLLProtAxis", "KEGG_BCR_Mean", "PROGENy_NFkB",
    ]

    # PART 1: IGHV x Score Interaction & Treatment-Naive FFS
    inter_rows = []
    for ep_name, t_col, e_col in [("FFS", "ffs_months", "ffs_event"), ("OS", "os_months", "os_event")]:
        for subset_name, sub_mask, adj_covs in [
            ("Unified_All_n595", pd.Series(True, index=c11.index), ["tp53_aberr", "del11q", "age_10y", "sex_male", "prior_tx_bin"]),
            ("TreatmentNaive_All_n556", c11["untreated"].astype(bool), ["tp53_aberr", "del11q", "age_10y", "sex_male"]),
        ]:
            sub = c11[sub_mask].copy()
            for mcol in methods:
                df_m = sub[[t_col, e_col, "ighv_m", mcol] + adj_covs].dropna().copy()
                df_m["score_z"] = (df_m[mcol] - df_m[mcol].mean()) / (df_m[mcol].std() + 1e-8)
                df_m["ighv_m_x_score"] = df_m["ighv_m"] * df_m["score_z"]

                cph_add = fit_cox_safe(df_m[[t_col, e_col, "ighv_m", "score_z"] + adj_covs], t_col, e_col, penalizer=0.01)
                cph_int = fit_cox_safe(df_m[[t_col, e_col, "ighv_m", "score_z", "ighv_m_x_score"] + adj_covs], t_col, e_col, penalizer=0.01)
                lrt_stat = max(0.0, 2.0 * (cph_int.log_likelihood_ - cph_add.log_likelihood_))
                lrt_p = float(stats.chi2.sf(lrt_stat, df=1))
                int_hr = float(np.exp(cph_int.params_["ighv_m_x_score"]))
                int_lo = float(np.exp(cph_int.confidence_intervals_.loc["ighv_m_x_score"].iloc[0]))
                int_hi = float(np.exp(cph_int.confidence_intervals_.loc["ighv_m_x_score"].iloc[1]))
                int_wald_p = float(cph_int.summary.loc["ighv_m_x_score", "p"])

                sub_m = df_m[df_m["ighv_m"] == 1].copy()
                sub_m["score_z"] = (sub_m[mcol] - sub_m[mcol].mean()) / (sub_m[mcol].std() + 1e-8)
                cph_m = fit_cox_safe(sub_m[[t_col, e_col, "score_z"] + adj_covs], t_col, e_col, penalizer=0.01)

                sub_u = df_m[df_m["ighv_m"] == 0].copy()
                sub_u["score_z"] = (sub_u[mcol] - sub_u[mcol].mean()) / (sub_u[mcol].std() + 1e-8)
                cph_u = fit_cox_safe(sub_u[[t_col, e_col, "score_z"] + adj_covs], t_col, e_col, penalizer=0.01)

                inter_rows.append({
                    "endpoint": ep_name, "cohort_subset": subset_name, "method": mcol,
                    "n_total": int(len(df_m)), "n_events": int(df_m[e_col].sum()),
                    "mcll_n": int(len(sub_m)), "mcll_events": int(sub_m[e_col].sum()),
                    "mcll_mv_hr": float(np.exp(cph_m.params_["score_z"])),
                    "mcll_mv_p": float(cph_m.summary.loc["score_z", "p"]),
                    "ucll_n": int(len(sub_u)),
                    "ucll_mv_hr": float(np.exp(cph_u.params_["score_z"])),
                    "ucll_mv_p": float(cph_u.summary.loc["score_z", "p"]),
                    "interaction_hr_mcll_vs_ucll": int_hr,
                    "interaction_ci95_lo": int_lo, "interaction_ci95_hi": int_hi,
                    "interaction_wald_p": int_wald_p, "interaction_lrt_stat": lrt_stat, "interaction_lrt_p": lrt_p,
                })

    # Official CLLmap treatment-naive M-CLL subset
    sub_off = c11[tn_mcll_official].copy()
    for mcol in methods:
        df_m = sub_off[["ffs_months", "ffs_event", mcol, "tp53_aberr", "del11q", "age_10y", "sex_male"]].dropna().copy()
        df_m["score_z"] = (df_m[mcol] - df_m[mcol].mean()) / (df_m[mcol].std() + 1e-8)
        cph_b = fit_cox_safe(df_m[["ffs_months", "ffs_event", "tp53_aberr", "del11q", "age_10y", "sex_male"]], "ffs_months", "ffs_event", penalizer=0.01)
        cph_f = fit_cox_safe(df_m[["ffs_months", "ffs_event", "score_z", "tp53_aberr", "del11q", "age_10y", "sex_male"]], "ffs_months", "ffs_event", penalizer=0.01)
        lrt_stat = max(0.0, 2.0 * (cph_f.log_likelihood_ - cph_b.log_likelihood_))
        lrt_p = float(stats.chi2.sf(lrt_stat, df=1))
        inter_rows.append({
            "endpoint": "FFS", "cohort_subset": "Official_CLLmap_TN_MCLL", "method": mcol,
            "n_total": int(len(df_m)), "n_events": int(df_m["ffs_event"].sum()),
            "mcll_n": int(len(df_m)), "mcll_events": int(df_m["ffs_event"].sum()),
            "mcll_mv_hr": float(np.exp(cph_f.params_["score_z"])),
            "mcll_mv_p": float(cph_f.summary.loc["score_z", "p"]),
            "ucll_n": 0, "ucll_mv_hr": np.nan, "ucll_mv_p": np.nan,
            "interaction_hr_mcll_vs_ucll": np.nan, "interaction_ci95_lo": np.nan, "interaction_ci95_hi": np.nan,
            "interaction_wald_p": np.nan, "interaction_lrt_stat": lrt_stat, "interaction_lrt_p": lrt_p,
        })

    if "--part3-only" not in sys.argv:
        df_inter = pd.DataFrame(inter_rows)
        df_inter.to_csv(OUT_TAB / "rev_mcll_interaction_and_naive_ffs.tsv", sep="\t", index=False)
        print("\n=== PART 1: IGHV x Score Interaction & Treatment-Naive FFS ===", flush=True)
        print(df_inter[["cohort_subset", "method", "mcll_n", "mcll_mv_hr", "mcll_mv_p", "ucll_mv_hr", "interaction_hr_mcll_vs_ucll", "interaction_wald_p", "interaction_lrt_p"]].to_string(index=False), flush=True)

        # PART 2: Harrell Bootstrap Optimism-Corrected C-index (B=1,000)
        print("\n=== PART 2: Harrell Bootstrap Optimism-Corrected C-index (B=1,000) ===", flush=True)
        opt_rows = []
        specs = [
            ("M-CLL_FFS_Unified_n316", c11[c11["ighv_m"] == 1], ["tp53_aberr", "del11q", "age_10y", "sex_male", "prior_tx_bin"], "ffs_months", "ffs_event"),
            ("M-CLL_FFS_TreatmentNaive_n304", c11[(c11["ighv_m"] == 1) & c11["untreated"].astype(bool)], ["tp53_aberr", "del11q", "age_10y", "sex_male"], "ffs_months", "ffs_event"),
            ("All_OS_Unified_n595", c11, ["ighv_unmut", "tp53_aberr", "del11q", "age_10y", "sex_male", "prior_tx_bin"], "os_months", "os_event"),
        ]
        for sname, sdf, bcovs, tcol, ecol in specs:
            for mcol in ["Phase3_CLIP_PhosphoAxis", "Phase3_CLIP_NFkB_pS536", "Phase2_GF-V2_LoRA_BCR", "KEGG_BCR_Mean"]:
                res = harrell_optimism_bootstrap(sdf, bcovs, mcol, tcol, ecol, n_boot=1000, seed=42)
                res["stratum"] = sname
                res["method"] = mcol
                opt_rows.append(res)
                print(f"  [{sname:28s}] {mcol:24s} | C_app: {res['c_app_base']:.4f}->{res['c_app_full']:.4f} (dC={res['delta_c_app']:+.4f}) "
                      f"| C_opt_corr: {res['c_corr_base']:.4f}->{res['c_corr_full']:.4f} (dC_corr={res['delta_c_corr']:+.4f}, "
                      f"OOB 95%CI [{res['oob_delta_c_ci95_lo']:+.4f},{res['oob_delta_c_ci95_hi']:+.4f}], cal_slope={res['cal_slope_mean']:.3f})", flush=True)

        df_opt = pd.DataFrame(opt_rows)
        df_opt.to_csv(OUT_TAB / "rev_mcll_optimism_corrected_cindex.tsv", sep="\t", index=False)

    # PART 3: Multi-Center Replication (CLL-1100 Centers) + Independent External Meier-Abt 2021
    print("\n=== PART 3: Multi-Center Replication (CLL-1100 Centers) + Independent External Meier-Abt 2021 ===", flush=True)
    rep_rows = []
    c11_m = c11[c11["ighv_m"] == 1].copy()
    c11_m["geo_group"] = c11_m["cllmap_center"].astype(str).map(
        lambda x: "ICGC_Spain" if "ICGC" in x else ("GCLLSG_Germany" if "GCLLSG" in x else "US_Centers_DFCI_NHLBI_UCSD")
    )
    for gname, gdf in c11_m.groupby("geo_group"):
        for mcol in ["Phase3_CLIP_PhosphoAxis", "Phase3_CLIP_NFkB_pS536", "Phase2_GF-V2_LoRA_BCR", "KEGG_BCR_Mean"]:
            covs = [c for c in ["tp53_aberr", "del11q", "age_10y", "sex_male"] if gdf[c].nunique() >= 2]
            df_m = gdf[["ffs_months", "ffs_event", mcol] + covs].dropna().copy()
            df_m["score_z"] = (df_m[mcol] - df_m[mcol].mean()) / (df_m[mcol].std() + 1e-8)
            cu = fit_cox_safe(df_m[["ffs_months", "ffs_event", "score_z"]], "ffs_months", "ffs_event", penalizer=0.0)
            cm = fit_cox_safe(df_m[["ffs_months", "ffs_event", "score_z"] + covs], "ffs_months", "ffs_event", penalizer=0.02)
            c_idx = float(concordance_index(df_m["ffs_months"].values, -df_m["score_z"].values, df_m["ffs_event"].values))
            rep_rows.append({
                "cohort": f"CLL1100_{gname}", "stratum": "M-CLL", "endpoint": "FFS", "method": mcol,
                "n_pts": int(len(df_m)), "n_events": int(df_m["ffs_event"].sum()),
                "uni_hr": float(np.exp(cu.params_["score_z"])),
                "uni_p": float(cu.summary.loc["score_z", "p"]),
                "uni_c_index": c_idx,
                "mv_hr": float(np.exp(cm.params_["score_z"])),
                "mv_ci_lo": float(np.exp(cm.confidence_intervals_.loc["score_z"].iloc[0])),
                "mv_ci_hi": float(np.exp(cm.confidence_intervals_.loc["score_z"].iloc[1])),
                "mv_p": float(cm.summary.loc["score_z", "p"]),
                "log_hr_mv": float(cm.params_["score_z"]),
                "se_mv": float(cm.standard_errors_["score_z"]),
            })

    # Fixed-effect meta-analysis across the 3 centers for CLIP PhosphoAxis
    sub_meta = [r for r in rep_rows if r["method"] == "Phase3_CLIP_PhosphoAxis"]
    w = np.array([1.0 / (r["se_mv"] ** 2) for r in sub_meta])
    b_vals = np.array([r["log_hr_mv"] for r in sub_meta])
    b_fe = float(np.sum(w * b_vals) / np.sum(w))
    Q = float(np.sum(w * ((b_vals - b_fe) ** 2)))
    Q_p = float(stats.chi2.sf(Q, df=len(sub_meta) - 1))
    I2 = max(0.0, 100.0 * (Q - (len(sub_meta) - 1)) / max(Q, 1e-8))
    print(f"  CLL-1100 3-Center Meta-Analysis (CLIP PhosphoAxis M-CLL FFS): Pooled HR={np.exp(b_fe):.3f}, Cochran Q={Q:.3f} (p={Q_p:.3f}), I^2={I2:.1f}%", flush=True)

    # Independent External German Cohort: Meier-Abt 2021 (n=78 valid TTT)
    ma = score_meier_abt_frozen_clip()
    ma_valid = ma[np.isfinite(ma["TTT"]) & (ma["TTT"] > 0) & ma["treatedAfter"].isin([0, 1])].copy()
    print(f"  External Meier-Abt 2021 valid TTT: All n={len(ma_valid)} (events={int(ma_valid['treatedAfter'].sum())}), "
          f"M-CLL n={int((ma_valid['ighv_m'] == 1).sum())}, U-CLL n={int((ma_valid['ighv_unmut'] == 1).sum())}", flush=True)

    for st_name, sub_ma, covs_base in [
        ("All_TTT", ma_valid, ["ighv_unmut", "tp53_aberr", "del11q_bin", "age_10y", "sex_male", "prior_tx"]),
        ("M-CLL_TTT", ma_valid[ma_valid["ighv_m"] == 1], ["tp53_aberr", "del11q_bin", "age_10y", "sex_male", "prior_tx"]),
        ("M-CLL_TTT_Untreated", ma_valid[(ma_valid["ighv_m"] == 1) & (ma_valid["prior_tx"] == 0)], ["tp53_aberr", "del11q_bin", "age_10y", "sex_male"]),
        ("U-CLL_TTT", ma_valid[ma_valid["ighv_unmut"] == 1], ["tp53_aberr", "del11q_bin", "age_10y", "sex_male", "prior_tx"]),
    ]:
        for mcol in ["Phase3_CLIP_PhosphoAxis", "Phase3_CLIP_Val4_PhosphoAxis", "Phase3_CLIP_NFkB_pS536", "Phase2_GF-V2_LoRA_BCR", "KEGG_BCR_Mean", "PROGENy_NFkB"]:
            covs_use = [c for c in covs_base if sub_ma[c].dropna().nunique() >= 2]
            cols_needed = ["TTT", "treatedAfter", mcol] + covs_use
            df_m = sub_ma[cols_needed].dropna().copy()
            if len(df_m) < 12 or df_m["treatedAfter"].sum() < 5:
                continue
            df_m["score_z"] = (df_m[mcol] - df_m[mcol].mean()) / (df_m[mcol].std() + 1e-8)
            cu = fit_cox_safe(df_m[["TTT", "treatedAfter", "score_z"]], "TTT", "treatedAfter", penalizer=0.0)
            cm = fit_cox_safe(df_m[["TTT", "treatedAfter", "score_z"] + covs_use], "TTT", "treatedAfter", penalizer=0.05)
            c_idx = float(concordance_index(df_m["TTT"].values, -df_m["score_z"].values, df_m["treatedAfter"].values))
            rep_rows.append({
                "cohort": "External_MeierAbt2021_Germany", "stratum": st_name, "endpoint": "TTT", "method": mcol,
                "n_pts": int(len(df_m)), "n_events": int(df_m["treatedAfter"].sum()),
                "uni_hr": float(np.exp(cu.params_["score_z"])),
                "uni_p": float(cu.summary.loc["score_z", "p"]),
                "uni_c_index": c_idx,
                "mv_hr": float(np.exp(cm.params_["score_z"])),
                "mv_ci_lo": float(np.exp(cm.confidence_intervals_.loc["score_z"].iloc[0])),
                "mv_ci_hi": float(np.exp(cm.confidence_intervals_.loc["score_z"].iloc[1])),
                "mv_p": float(cm.summary.loc["score_z", "p"]),
                "log_hr_mv": float(cm.params_["score_z"]),
                "se_mv": float(cm.standard_errors_["score_z"]),
            })

    df_rep = pd.DataFrame(rep_rows)
    df_rep.to_csv(OUT_TAB / "rev_mcll_multicenter_and_external_meierabt.tsv", sep="\t", index=False)
    print("\nReplication Summary (CLIP PhosphoAxis + Comparators):", flush=True)
    sub_sh = df_rep[df_rep["method"].isin(["Phase3_CLIP_PhosphoAxis", "Phase3_CLIP_Val4_PhosphoAxis", "Phase3_CLIP_NFkB_pS536", "Phase2_GF-V2_LoRA_BCR", "KEGG_BCR_Mean"])]
    print(sub_sh[["cohort", "stratum", "method", "n_pts", "n_events", "uni_hr", "uni_p", "uni_c_index", "mv_hr", "mv_p"]].round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
