"""
Phase 4 Part 1: Clinical Translation & Multi-Cohort Cross-Disease Zero-Shot Transfer
  1. Multi-Cohort CLL Clinical Prognosis (TTFT / FFS / OS, Univariate + Multivariate Cox PH adjusting for IGHV,
     and sub-stratification strictly INSIDE M-CLL and U-CLL!):
     - CLL-1100 / CLLmap (Knisbacher 2022, Bulk RNA-seq TPM, n~600, FFS + OS + IGHV + treatment status)
     - GSE39671 (Chuang 2012, GPL570 microarray, n=130 untreated CLL, TTFT)
     - GSE22762 (Herold 2011, GPL570 microarray, n=107 untreated CLL, TTFT + OS)
  2. Multi-Cohort Cross-Disease Zero-Shot Transfer (CLL -> DLBCL ABC vs GCB + OS across 3 independent cohorts, n~960!):
     - GSE10846 (Lenz 2008, n=350 ABC vs GCB + OS)
     - GSE31312 (Visco 2012, n=451 R-CHOP FFPET ABC vs GCB)
     - GSE11318 (Lenz 2008, n~165 GPL570 ABC vs GCB + OS)
  3. BTKi Relapse Clonal & Bypass Pathway Dissection (Cadot 2020 GSE152469 CITE-seq, n=12,038 cells: M0->M3->M27)
Outputs:
  results/phase4_validation/tables/phase4_cll_prognosis_cox_summary.tsv
  results/phase4_validation/tables/phase4_cll_prognosis_patient_scores.tsv
  results/phase4_validation/tables/phase4_multicohort_dlbcl_transfer.tsv
  results/phase4_validation/tables/phase4_btki_relapse_dissection.tsv
"""
import os
import gzip
import importlib.util
import re
import time
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import scipy.stats as stats
import anndata as ad
import torch
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.duration.survfunc import survdiff

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = PROJECT_ROOT / "data" / "processed"
RAW_CLL = PROJECT_ROOT / "data" / "raw" / "cll"
WAREHOUSE = Path(os.environ.get("SIGNALING_SCFM_DATA_WAREHOUSE", str(Path(__file__).resolve().parents[1] / "data" / "external_warehouse")))
P2_TAB = PROJECT_ROOT / "results" / "phase2_cll_lora" / "tables"
CKPT_CLIP = PROJECT_ROOT / "checkpoints" / "phase3_clip"
OUT_TAB = PROJECT_ROOT / "results" / "phase4_validation" / "tables"
OUT_TAB.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

KEGG_BCR_GENES = [
    "CD79A", "CD79B", "CD19", "CD81", "CR2", "LYN", "SYK", "BTK", "BLNK", "PLCG2",
    "PIK3CA", "PIK3CB", "PIK3CD", "PIK3R1", "PIK3R2", "AKT1", "AKT2", "AKT3",
    "PRKCB", "CARD11", "BCL10", "MALT1", "CHUK", "IKBKB", "IKBKG", "NFKBIA", "NFKB1", "RELA",
    "SOS1", "GRB2", "KRAS", "HRAS", "NRAS", "RAF1", "MAP2K1", "MAP2K2", "MAPK1", "MAPK3",
    "PPP3CA", "PPP3CB", "NFATC1", "NFATC2", "FOS", "JUN", "CD22", "PTPN6", "INPP5D", "FCGR2B", "VAV1", "RAC1", "RAC2",
]
BCR_EFFECTORS_32 = [
    "CCL3", "CCL4", "EGR1", "EGR2", "EGR3", "MYC", "CCND2", "BCL2A1",
    "IRF4", "CD83", "CD69", "ICAM1", "CD86", "NFKB2", "RELB", "BIRC3",
    "TRAF1", "MARCKS", "IL4I1", "JUNB", "FOSB", "FOS", "JUN", "IER2",
    "IER3", "NR4A1", "NR4A2", "NR4A3", "PIM2", "PIM3", "GADD45B", "BTG2",
]


def import_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_progeny_nfkb():
    p = WAREHOUSE / "PROGENy" / "非测序数据" / "PROGENy_top500_weights.csv"
    df = pd.read_csv(p)
    sub = df[df["pathway"] == "NFkB"]
    return dict(zip(sub["gene"].astype(str), sub["weight"].astype(float)))


def load_collectri_nfkb():
    p = PROJECT_ROOT / "data" / "non_sequencing" / "tf_priors" / "collectri_human.tsv"
    if not p.exists():
        return {}
    df = pd.read_csv(p, sep="\t")
    src_col = "source_genesymbol" if "source_genesymbol" in df.columns else df.columns[0]
    tgt_col = "target_genesymbol" if "target_genesymbol" in df.columns else df.columns[1]
    sub = df[df[src_col].isin(["NFKB1", "RELA", "RELB", "REL", "NFKB2"])]
    w = {}
    for _, r in sub.iterrows():
        sgn = -1.0 if ("is_inhibition" in df.columns and int(r.get("is_inhibition", 0)) == 1 and int(r.get("is_stimulation", 0)) == 0) else 1.0
        g = str(r[tgt_col])
        w[g] = w.get(g, 0.0) + sgn
    return w


def score_traditional_bulk(X_log: np.ndarray, gene_names, progeny_w, collectri_w):
    """Compute standardized traditional pathway scores on log-scale expression matrix (n_samples x n_genes)."""
    g2i = {g: i for i, g in enumerate(gene_names)}
    # Z-score each gene across cohort for fair traditional linear/enrichment readouts
    mu = X_log.mean(axis=0); sd = X_log.std(axis=0)
    Xz = np.where(sd > 1e-6, (X_log - mu) / np.where(sd > 1e-6, sd, 1.0), 0.0)

    def mean_set(glist):
        ix = [g2i[g] for g in glist if g in g2i]
        return Xz[:, ix].mean(axis=1) if ix else np.zeros(len(X_log))

    def weighted_sum(wdict):
        ix, wt = [], []
        for g, v in wdict.items():
            if g in g2i:
                ix.append(g2i[g]); wt.append(v)
        if not ix:
            return np.zeros(len(X_log))
        wt = np.array(wt, dtype=np.float64)
        return (Xz[:, ix] @ wt) / (np.abs(wt).sum() + 1e-6)

    return {
        "KEGG_BCR_Mean": mean_set(KEGG_BCR_GENES),
        "BCR_Effector32_Mean": mean_set(BCR_EFFECTORS_32),
        "PROGENy_NFkB": weighted_sum(progeny_w),
        "CollecTRI_NFkB": weighted_sum(collectri_w),
    }


def harrell_c_index(times, events, scores):
    """Exact Harrell's concordance index (higher score -> higher hazard -> shorter survival)."""
    t = np.asarray(times, dtype=np.float64)
    e = np.asarray(events, dtype=int)
    s = np.asarray(scores, dtype=np.float64)
    conc, perm = 0.0, 0.0
    n = len(t)
    for i in range(n):
        if e[i] != 1:
            continue
        # Compare against all j with t[j] > t[i]
        m = t > t[i]
        if not np.any(m):
            continue
        perm += float(np.sum(m))
        conc += float(np.sum(s[i] > s[m])) + 0.5 * float(np.sum(s[i] == s[m]))
    return conc / perm if perm > 0 else np.nan


def fit_cox_and_logrank(times, events, score, covar=None, label_dict=None):
    """Univariate (+ optional covariate-adjusted Multivariate) Cox PH via statsmodels.PHReg + Median Log-Rank."""
    t = np.asarray(times, dtype=np.float64)
    e = np.asarray(events, dtype=int)
    s = np.asarray(score, dtype=np.float64)
    ok = np.isfinite(t) & np.isfinite(s) & (t > 0) & np.isin(e, [0, 1])
    if covar is not None:
        cv = np.asarray(covar, dtype=np.float64)
        ok = ok & np.isfinite(cv)
    t, e, s = t[ok], e[ok], s[ok]
    if len(t) < 20 or e.sum() < 5 or np.std(s) < 1e-8:
        return None
    sz = (s - s.mean()) / (s.std() + 1e-8)

    # Univariate Cox (per 1-SD increase)
    res_u = PHReg(t, sz.reshape(-1, 1), status=e).fit()
    hr_u = float(np.exp(res_u.params[0]))
    se_u = float(res_u.bse[0])
    p_u = float(res_u.pvalues[0])
    ci_lo, ci_hi = float(np.exp(res_u.params[0] - 1.96 * se_u)), float(np.exp(res_u.params[0] + 1.96 * se_u))
    c_idx = float(harrell_c_index(t, e, sz))

    # Median-split Log-Rank test
    grp = (sz >= np.median(sz)).astype(int)
    try:
        lr_stat, lr_p = survdiff(t, e, grp)
        lr_p = float(lr_p)
    except Exception:
        lr_p = np.nan

    # Multivariate Cox (adjusting for IGHV if provided)
    hr_m, p_m = np.nan, np.nan
    if covar is not None:
        cv = np.asarray(covar, dtype=np.float64)[ok]
        if np.std(cv) > 1e-8:
            X_mv = np.column_stack([sz, cv])
            res_m = PHReg(t, X_mv, status=e).fit()
            hr_m = float(np.exp(res_m.params[0]))
            p_m = float(res_m.pvalues[0])

    out = {
        "n_pts": int(len(t)), "n_events": int(e.sum()),
        "hr_per_sd": hr_u, "ci95_lo": ci_lo, "ci95_hi": ci_hi, "cox_p": p_u,
        "c_index": c_idx, "logrank_p": lr_p,
        "mv_hr_adj_ighv": hr_m, "mv_p_adj_ighv": p_m,
    }
    if label_dict:
        out.update(label_dict)
    return out


def score_cohort_all_models(X_lin, X_log, gene_names, ens_ids, models_pack, progeny_w, collectri_w):
    """Score a bulk RNA-seq / microarray cohort with ALL Phase 2 + Phase 3 + Traditional methods."""
    gf21, sc22, m30, gf_fz, gf_p2, gf_heads, sc_p2, sc_vocab, cls_id, pad_id, gf_dicts, clip_heme, clip_prot = models_pack
    tok_dict, med_dict, name2ens, ens_map = gf_dicts

    map_gf = gf21.resolve_ensembl_ids(list(gene_names), ens_ids, tok_dict, med_dict, name2ens, ens_map)
    seqs_gf = gf21.tokenize_rank_value(X_lin, [x[0] for x in map_gf], [x[1] for x in map_gf], [x[2] for x in map_gf], max_len=1024)
    emb_gf_fz, _, _, _ = m30.extract_gf_embeddings(gf_fz, None, seqs_gf, batch_size=48)
    emb_gf_p2, z_gf_p2, bcr_gf_p2, br_gf_p2 = m30.extract_gf_embeddings(gf_p2, gf_heads, seqs_gf, batch_size=48)

    s_id, _, s_bn = sc22.tokenize_scgpt_pathway_blind(X_log, list(gene_names), sc_vocab, cls_id, max_genes=1200)
    emb_sc_p2, z_sc_p2, bcr_sc_p2 = m30.extract_scgpt_embeddings(sc_p2, s_id, s_bn, pad_id, batch_size=48)

    # Phase 3 CLIP Heme155 RNA->Phospho Inference
    h_mdl, h_scx, h_scy, h_names = clip_heme
    X_gf_cat = np.hstack([emb_gf_p2, z_gf_p2])
    Xs = h_scx.transform(X_gf_cat).astype(np.float32)
    with torch.no_grad():
        _, yh_s = h_mdl.forward_rna(torch.from_numpy(Xs).to(DEVICE))
    yh_ph = h_scy.inverse_transform(yh_s.cpu().numpy())
    core_ph = ["Akt_pS473", "Akt_pT308", "NF-kB-p65_pS536_Caution", "p70S6K_pT389", "S6_pS235_S236"]
    c_ix = [int(np.where(h_names == k)[0][0]) for k in core_ph]
    sub_ph = yh_ph[:, c_ix]
    ph_axis = ((sub_ph - sub_ph.mean(0)) / (sub_ph.std(0) + 1e-6)).mean(1)
    nfkb_p65_pred = yh_ph[:, int(np.where(h_names == "NF-kB-p65_pS536_Caution")[0][0])]

    # Phase 3 CLIP CLL Proteomics Inference (DualBackbone -> ZAP70/IRF4/SYK/NFKB1/BTK composite)
    p_mdl, p_scx, p_scy, p_names = clip_prot
    X_dual = np.hstack([emb_gf_p2, z_gf_p2, emb_sc_p2, z_sc_p2])
    Xp_s = np.clip(p_scx.transform(X_dual), -8.0, 8.0).astype(np.float32)
    with torch.no_grad():
        _, yp_s = p_mdl.forward_rna(torch.from_numpy(Xp_s).to(DEVICE))
    yp_prot = p_scy.inverse_transform(yp_s.cpu().numpy())
    prot_key = [g for g in ["ZAP70", "SYK", "BTK", "IRF4", "NFKB1", "RELA", "PLCG2"] if g in p_names]
    pk_ix = [int(np.where(p_names == g)[0][0]) for g in prot_key]
    sub_pr = yp_prot[:, pk_ix]
    cll_prot_axis = ((sub_pr - sub_pr.mean(0)) / (sub_pr.std(0) + 1e-6)).mean(1)
    zap70_pred = yp_prot[:, int(np.where(p_names == "ZAP70")[0][0])] if "ZAP70" in p_names else np.zeros(len(X_lin))
    irf4_pred = yp_prot[:, int(np.where(p_names == "IRF4")[0][0])] if "IRF4" in p_names else np.zeros(len(X_lin))

    # Dual-Backbone Phase 2 Z-Ensemble
    z_gf = (bcr_gf_p2 - bcr_gf_p2.mean()) / (bcr_gf_p2.std() + 1e-6)
    z_sc = (bcr_sc_p2 - bcr_sc_p2.mean()) / (bcr_sc_p2.std() + 1e-6)
    dual_p2 = 0.5 * (z_gf + z_sc)

    trad = score_traditional_bulk(X_log, gene_names, progeny_w, collectri_w)
    scores = {
        "Phase2_GF-V2_LoRA_BCR": bcr_gf_p2,
        "Phase2_GF-V2_BTK_NFkB": br_gf_p2[:, 0],
        "Phase2_GF-V2_PI3K_AKT": br_gf_p2[:, 1],
        "Phase2_scGPT_LoRA_BCR": bcr_sc_p2,
        "Phase2_DualBackbone_BCR": dual_p2,
        "Phase3_CLIP_PhosphoAxis": ph_axis,
        "Phase3_CLIP_NFkB_pS536": nfkb_p65_pred,
        "Phase3_CLIP_CLLProtAxis": cll_prot_axis,
        "Phase3_CLIP_Pred_ZAP70": zap70_pred,
        "Phase3_CLIP_Pred_IRF4": irf4_pred,
    }
    scores.update(trad)
    return scores


def main():
    t0 = time.time()
    print(f"=== Phase 4 Part 1: Clinical Prognosis & Multi-Cohort DLBCL Transfer (Device: {DEVICE}) ===", flush=True)
    m20 = import_mod("m20", PROJECT_ROOT / "scripts" / "20_standardize_cll_phase2_anchors.py")
    gf21 = import_mod("gf21", PROJECT_ROOT / "scripts" / "21_phase2_geneformer_v2_deconfounded_lora.py")
    sc22 = import_mod("sc22", PROJECT_ROOT / "scripts" / "22_phase2_scgpt_deconfounded_lora.py")
    m30 = import_mod("m30", PROJECT_ROOT / "scripts" / "30_prepare_phase3_paired_modalities.py")
    m31 = import_mod("m31", PROJECT_ROOT / "scripts" / "31_phase3_crossmodal_clip_alignment.py")

    gf_dicts = gf21.load_geneformer_dicts()
    gf_fz, gf_p2, gf_heads, sc_p2, sc_vocab, cls_id, pad_id = m30.load_phase2_models(sc22)

    # Load Phase 3 CLIP towers
    def load_clip(fn):
        ck = torch.load(CKPT_CLIP / fn, map_location=DEVICE, weights_only=False)
        d_rna = int(ck["d_rna"]) if "d_rna" in ck else len(ck["sc_x_mean"])
        d_sig = int(ck["d_sig"]) if "d_sig" in ck else len(ck["sc_y_mean"])
        h_dim = ck["state_dict"]["rna_enc.2.weight"].shape[0]
        mdl = m31.CrossModalCLIPTower(d_rna, d_sig, hidden_dim=h_dim).to(DEVICE)
        mdl.load_state_dict(ck["state_dict"]); mdl.eval()
        scx = StandardScaler(); scx.mean_ = ck["sc_x_mean"]; scx.scale_ = ck["sc_x_scale"]
        scy = StandardScaler(); scy.mean_ = ck["sc_y_mean"]; scy.scale_ = ck["sc_y_scale"]
        return (mdl, scx, scy, ck["sig_names"])

    clip_heme = load_clip("ccle_heme_rppa_phospho_clip_gf_p2.pt")
    clip_prot = load_clip("cll_proteomics_clip_dual.pt")
    models_pack = (gf21, sc22, m30, gf_fz, gf_p2, gf_heads, sc_p2, sc_vocab, cls_id, pad_id, gf_dicts, clip_heme, clip_prot)
    progeny_w = load_progeny_nfkb()
    collectri_w = load_collectri_nfkb()
    p2g_570 = m20.load_gpl_annot(m20.GPL570_PATH)

    cox_rows = []
    patient_records = []

    # ==================== PART 1A: CLL-1100 / CLLmap (Knisbacher 2022, Bulk RNA-seq, n~600) ====================
    print("\n================ [1/3] CLL-1100 / CLLmap Clinical Prognosis (FFS / OS / IGHV) ================", flush=True)
    cll_dir = WAREHOUSE / "CLL-1100 project"
    pat_df = pd.read_csv(cll_dir / "非测序数据" / "cbioportal_cll_broad_2022_clinical_patient.tsv", sep="\t", comment="#")
    samp_df = pd.read_csv(cll_dir / "非测序数据" / "cbioportal_cll_broad_2022_clinical_sample.tsv", sep="\t", comment="#")
    clin_cll = samp_df.merge(pat_df, on="patientId", how="inner")
    # Also load participant converter if sample IDs use SCLL- vs CRC-
    conv_p = cll_dir / "非测序数据" / "scll_icgc_to_cllmap_converter_20220217.tsv"
    conv_map = {}
    if conv_p.exists():
        cdf = pd.read_csv(conv_p, sep="\t")
        if cdf.shape[1] >= 2:
            for _, r in cdf.iterrows():
                conv_map[str(r.iloc[0])] = str(r.iloc[1])
                conv_map[str(r.iloc[1])] = str(r.iloc[0])

    tpm_df = pd.read_csv(cll_dir / "测序数据" / "cllmap_rnaseq_tpms_full.tsv.gz", sep="\t")
    ens_c = tpm_df["Name"].astype(str).str.split(".").str[0].values
    sym_c = tpm_df["Description"].astype(str).values
    expr_cols = list(tpm_df.columns[2:])
    # Match sample columns to clin_cll sampleId or patientId
    s2row = {}
    for _, r in clin_cll.iterrows():
        sid = str(r["sampleId"])
        pid = str(r["patientId"]).replace("P-", "")
        s2row[sid] = r; s2row[pid] = r
        if sid in conv_map:
            s2row[conv_map[sid]] = r

    matched_cols, matched_meta = [], []
    seen_pat = set()
    for col in expr_cols:
        c_key = col if col in s2row else conv_map.get(col, None)
        if c_key is not None and c_key in s2row:
            r = s2row[c_key]
            pid = str(r["patientId"])
            if pid in seen_pat:
                continue
            seen_pat.add(pid)
            matched_cols.append(col)
            matched_meta.append(r)
    meta_c = pd.DataFrame(matched_meta).reset_index(drop=True)
    # Filter to protein-coding / non-zero expressed genes (keep top 22k expressed)
    X_tpm = tpm_df[matched_cols].values.T.astype(np.float32)  # (n_pts, n_genes)
    keep_g = (X_tpm > 0).mean(axis=0) > 0.05
    X_tpm = X_tpm[:, keep_g]; sym_c = sym_c[keep_g]; ens_c = ens_c[keep_g]
    X_log_c = np.log1p(np.maximum(X_tpm, 0.0)).astype(np.float32)
    print(f"  CLL-1100 matched unique patients: n={len(meta_c)}, genes={X_tpm.shape[1]}", flush=True)

    sc_c11 = score_cohort_all_models(X_tpm, X_log_c, sym_c, ens_c, models_pack, progeny_w, collectri_w)
    ffs_t = pd.to_numeric(meta_c["FFS_MONTHS"], errors="coerce").values
    ffs_e = meta_c["FFS_STATUS"].astype(str).str.startswith("1").astype(int).values
    ffs_e = np.where(meta_c["FFS_STATUS"].isna(), np.nan, ffs_e)
    os_t = pd.to_numeric(meta_c["OS_MONTHS"], errors="coerce").values
    os_e = meta_c["OS_STATUS"].astype(str).str.startswith("1").astype(int).values
    os_e = np.where(meta_c["OS_STATUS"].isna(), np.nan, os_e)
    ighv_s = meta_c["IGHV_MUTATION_STATUS"].astype(str).str.lower().values
    ighv_u = np.where(ighv_s == "unmutated", 1.0, np.where(ighv_s == "mutated", 0.0, np.nan))
    is_untr = meta_c["TREATMENT_STATUS"].astype(str).str.lower().str.contains("untreat|pre-treat|pre_treat|naive").values
    print(f"  CLL-1100 IGHV: U={int(np.nansum(ighv_u==1))}, M={int(np.nansum(ighv_u==0))}; Untreated={int(is_untr.sum())}; FFS events={int(np.nansum(ffs_e==1))}, OS events={int(np.nansum(os_e==1))}", flush=True)

    # Save per-patient table for KM plotting!
    df_c11_pat = pd.DataFrame({
        "cohort": "CLL1100_CLLmap", "patient_id": meta_c["patientId"].values,
        "ffs_months": ffs_t, "ffs_event": ffs_e, "os_months": os_t, "os_event": os_e,
        "ighv_unmut": ighv_u, "untreated": is_untr, "expr_cluster": meta_c["EXPRESSION_CLUSTER"].values,
    })
    for k, v in sc_c11.items():
        df_c11_pat[k] = v
    patient_records.append(df_c11_pat)

    # Evaluate Cox PH on ALL CLL-1100 (FFS & OS), Untreated-only (FFS), AND strictly within M-CLL & U-CLL!
    for mname, sv in sc_c11.items():
        for sub_lbl, mask, t_arr, e_arr, cv_arr in [
            ("CLL1100_All_FFS", np.ones(len(meta_c), dtype=bool), ffs_t, ffs_e, ighv_u),
            ("CLL1100_Untreated_FFS", is_untr, ffs_t, ffs_e, ighv_u),
            ("CLL1100_All_OS", np.ones(len(meta_c), dtype=bool), os_t, os_e, ighv_u),
            ("CLL1100_M-CLL_only_FFS", ighv_u == 0.0, ffs_t, ffs_e, None),
            ("CLL1100_U-CLL_only_FFS", ighv_u == 1.0, ffs_t, ffs_e, None),
            ("CLL1100_M-CLL_only_OS", ighv_u == 0.0, os_t, os_e, None),
        ]:
            r = fit_cox_and_logrank(t_arr[mask], e_arr[mask], sv[mask],
                                    covar=None if cv_arr is None else cv_arr[mask],
                                    label_dict={"cohort_endpoint": sub_lbl, "method": mname})
            if r is not None:
                # Also record IGHV U vs M AUROC on All_FFS row
                if sub_lbl == "CLL1100_All_FFS":
                    ok_i = np.isfinite(ighv_u)
                    r["ighv_auroc"] = float(roc_auc_score(ighv_u[ok_i].astype(int), sv[ok_i]))
                else:
                    r["ighv_auroc"] = np.nan
                cox_rows.append(r)

    # ==================== PART 1B: GSE39671 (Untreated CLL GPL570, n=130, TTFT) ====================
    print("\n================ [2/3] GSE39671 (n=130) & GSE22762 (n=107) Untreated CLL Prognosis ================", flush=True)
    m39, e39 = m20.parse_geo_series_matrix(RAW_CLL / "GSE39671" / "GSE39671_series_matrix.txt.gz")
    g39 = m20.collapse_probes_to_genes(e39, p2g_570)
    X39_log = g39.values.T.astype(np.float32)
    X39_lin = np.maximum(np.power(2.0, X39_log.astype(np.float64)) - 1.0, 0.0).astype(np.float32) if X39_log.max() < 30 else np.maximum(X39_log, 0.0)
    if X39_log.max() >= 30:
        X39_log = np.log2(np.maximum(X39_log, 0.0) + 1.0).astype(np.float32)
    # Extract TTFT years & event from series_matrix characteristics
    ttft39 = np.full(len(m39), np.nan); ev39 = np.full(len(m39), np.nan)
    for col in [c for c in m39.columns if "characteristics" in c]:
        vals = m39[col].astype(str).values
        for i, s in enumerate(vals):
            if "time to first treatment" in s.lower():
                mm = re.search(r":\s*([0-9\.]+)", s)
                if mm: ttft39[i] = float(mm.group(1))
            elif "treatment event" in s.lower():
                mm = re.search(r":\s*([01])\s*$", s)
                if mm: ev39[i] = float(mm.group(1))
    print(f"  GSE39671: n={len(m39)}, genes={g39.shape[0]}, valid TTFT={int(np.isfinite(ttft39).sum())}, events={int(np.nansum(ev39==1))}", flush=True)
    sc39 = score_cohort_all_models(X39_lin, X39_log, g39.index.values, None, models_pack, progeny_w, collectri_w)
    df_39_pat = pd.DataFrame({"cohort": "GSE39671", "patient_id": m39.index.values, "ffs_months": ttft39 * 12.0, "ffs_event": ev39, "os_months": np.nan, "os_event": np.nan, "ighv_unmut": np.nan, "untreated": True, "expr_cluster": ""})
    for k, v in sc39.items(): df_39_pat[k] = v
    patient_records.append(df_39_pat)
    for mname, sv in sc39.items():
        r = fit_cox_and_logrank(ttft39, ev39, sv, label_dict={"cohort_endpoint": "GSE39671_Untreated_TTFT", "method": mname})
        if r is not None:
            r["ighv_auroc"] = np.nan; cox_rows.append(r)

    # ==================== PART 1C: GSE22762 (GPL570 CLL, n=107, TTFT + OS) ====================
    m22, e22 = m20.parse_geo_series_matrix(WAREHOUSE / "GSE22762" / "测序数据" / "GSE22762-GPL570_series_matrix.txt.gz")
    g22 = m20.collapse_probes_to_genes(e22, p2g_570)
    c22 = pd.read_csv(WAREHOUSE / "GSE22762" / "非测序数据" / "GSE22762_GEO_clinical_table.tsv", sep="\t").set_index("Sample_geo_accession")
    c22 = c22.reindex(m22.index)
    X22_log = g22.values.T.astype(np.float32)
    X22_lin = np.maximum(np.power(2.0, X22_log.astype(np.float64)) - 1.0, 0.0).astype(np.float32) if X22_log.max() < 30 else np.maximum(X22_log, 0.0)
    if X22_log.max() >= 30:
        X22_log = np.log2(np.maximum(X22_log, 0.0) + 1.0).astype(np.float32)
    ttft22 = pd.to_numeric(c22["char_time_to_treatment_(days)"], errors="coerce").values / 30.4375
    ev22_t = pd.to_numeric(c22["char_treatment_status_(censoring_day)"], errors="coerce").values
    os22 = pd.to_numeric(c22["char_overall_survival_(days)"], errors="coerce").values / 30.4375
    ev22_o = pd.to_numeric(c22["char_life_status_(censoring_day)"], errors="coerce").values
    print(f"  GSE22762 (GPL570): n={len(m22)}, genes={g22.shape[0]}, TTFT events={int(np.nansum(ev22_t==1))}, OS events={int(np.nansum(ev22_o==1))}", flush=True)
    sc22_res = score_cohort_all_models(X22_lin, X22_log, g22.index.values, None, models_pack, progeny_w, collectri_w)
    df_22_pat = pd.DataFrame({"cohort": "GSE22762", "patient_id": m22.index.values, "ffs_months": ttft22, "ffs_event": ev22_t, "os_months": os22, "os_event": ev22_o, "ighv_unmut": np.nan, "untreated": True, "expr_cluster": ""})
    for k, v in sc22_res.items(): df_22_pat[k] = v
    patient_records.append(df_22_pat)
    for mname, sv in sc22_res.items():
        for lbl, t_a, e_a in [("GSE22762_TTFT", ttft22, ev22_t), ("GSE22762_OS", os22, ev22_o)]:
            r = fit_cox_and_logrank(t_a, e_a, sv, label_dict={"cohort_endpoint": lbl, "method": mname})
            if r is not None:
                r["ighv_auroc"] = np.nan; cox_rows.append(r)

    df_cox = pd.DataFrame(cox_rows)
    df_cox.to_csv(OUT_TAB / "phase4_cll_prognosis_cox_summary.tsv", sep="\t", index=False)
    pd.concat(patient_records, ignore_index=True).to_csv(OUT_TAB / "phase4_cll_prognosis_patient_scores.tsv", sep="\t", index=False)

    print("\n  --- CLL Clinical Prognosis Headline (Cox HR per SD, p-value, C-index, Multivariate adj-IGHV) ---", flush=True)
    key_m = ["Phase2_GF-V2_LoRA_BCR", "Phase2_GF-V2_BTK_NFkB", "Phase2_GF-V2_PI3K_AKT", "Phase2_DualBackbone_BCR",
             "Phase3_CLIP_CLLProtAxis", "Phase3_CLIP_Pred_ZAP70", "Phase3_CLIP_PhosphoAxis", "KEGG_BCR_Mean", "PROGENy_NFkB"]
    sub_c = df_cox[df_cox["method"].isin(key_m)]
    print(sub_c[["cohort_endpoint", "method", "n_pts", "hr_per_sd", "cox_p", "c_index", "logrank_p", "mv_hr_adj_ighv", "mv_p_adj_ighv", "ighv_auroc"]].round(4).to_string(index=False), flush=True)

    # ==================== PART 2: MULTI-COHORT CROSS-DISEASE ZERO-SHOT TRANSFER (CLL -> 3 DLBCL COHORTS!) ====================
    print("\n================ [3/3] Multi-Cohort Cross-Disease Zero-Shot Transfer: CLL -> 3 DLBCL Cohorts (n~960) ================", flush=True)
    dlbcl_rows = []

    # 2A. GSE10846 (n=350 ABC vs GCB + OS)
    ad10 = ad.read_h5ad(PROC_DIR / "GSE10846_dlbcl_abc_gcb.h5ad")
    sub10_str = ad10.obs["dlbcl_subtype"].astype(str).values
    m10_abc = np.isin(sub10_str, ["ABC", "GCB", "ABC DLBCL", "GCB DLBCL"])
    ad10_s = ad10[m10_abc].copy()
    X10_log = np.asarray(ad10_s.X, dtype=np.float32)
    X10_lin = np.asarray(ad10_s.layers["linear"], dtype=np.float32) if "linear" in ad10_s.layers else np.maximum(np.power(2.0, X10_log) - 1.0, 0.0)
    y10 = ad10_s.obs["dlbcl_subtype"].astype(str).str.startswith("ABC").values.astype(int)
    os10_t = pd.to_numeric(ad10_s.obs["os_years"], errors="coerce").values
    os10_e = pd.to_numeric(ad10_s.obs["os_status"], errors="coerce").values
    sc10 = score_cohort_all_models(X10_lin, X10_log, ad10_s.var_names.values, None, models_pack, progeny_w, collectri_w)
    for mname, sv in sc10.items():
        auc = float(roc_auc_score(y10, sv))
        cx = fit_cox_and_logrank(os10_t, os10_e, sv, covar=y10)
        dlbcl_rows.append({
            "cohort": "GSE10846_Lenz_n350", "method": mname, "n_abc": int(y10.sum()), "n_gcb": int((1 - y10).sum()),
            "auroc_abc_vs_gcb": auc, "os_hr_per_sd": cx["hr_per_sd"] if cx else np.nan, "os_cox_p": cx["cox_p"] if cx else np.nan,
            "os_mv_p_adj_coo": cx["mv_p_adj_ighv"] if cx else np.nan,
        })

    # 2B. GSE31312 (n=451 R-CHOP FFPET ABC vs GCB!)
    m31_geo, e31 = m20.parse_geo_series_matrix(WAREHOUSE / "GSE31312" / "测序数据" / "GSE31312_series_matrix.txt.gz")
    g31 = m20.collapse_probes_to_genes(e31, p2g_570)
    c31 = pd.read_csv(WAREHOUSE / "GSE31312" / "非测序数据" / "GSE31312_GEO_clinical_table.tsv", sep="\t").set_index("Sample_geo_accession").reindex(m31_geo.index)
    sub31 = c31["char_gene_expression_profiling_subgroup"].astype(str).values
    ok31 = np.isin(sub31, ["ABC", "GCB"])
    X31_log = g31.values.T[ok31].astype(np.float32)
    X31_lin = np.maximum(np.power(2.0, X31_log.astype(np.float64)) - 1.0, 0.0).astype(np.float32) if X31_log.max() < 30 else np.maximum(X31_log, 0.0)
    if X31_log.max() >= 30:
        X31_log = np.log2(np.maximum(X31_log, 0.0) + 1.0).astype(np.float32)
    y31 = (sub31[ok31] == "ABC").astype(int)
    print(f"  GSE31312 R-CHOP DLBCL: n={len(y31)} (ABC={y31.sum()}, GCB={(1-y31).sum()}), genes={g31.shape[0]}", flush=True)
    sc31 = score_cohort_all_models(X31_lin, X31_log, g31.index.values, None, models_pack, progeny_w, collectri_w)
    for mname, sv in sc31.items():
        dlbcl_rows.append({
            "cohort": "GSE31312_RCHOP_n451", "method": mname, "n_abc": int(y31.sum()), "n_gcb": int((1 - y31).sum()),
            "auroc_abc_vs_gcb": float(roc_auc_score(y31, sv)), "os_hr_per_sd": np.nan, "os_cox_p": np.nan, "os_mv_p_adj_coo": np.nan,
        })

    # 2C. GSE11318 (GPL570 DLBCL ABC vs GCB + OS!)
    m113, e113 = m20.parse_geo_series_matrix(WAREHOUSE / "GSE11318" / "测序数据" / "GSE11318-GPL570_series_matrix.txt.gz")
    g113 = m20.collapse_probes_to_genes(e113, p2g_570)
    c113 = pd.read_csv(WAREHOUSE / "GSE11318" / "非测序数据" / "GSE11318_GEO_clinical_table.tsv", sep="\t").set_index("Sample_geo_accession").reindex(m113.index)
    info113 = c113["char_Clinical_info"].astype(str).values
    coo113, os113_t, os113_e = [], [], []
    for s in info113:
        if "ABC DLBCL" in s: coo113.append("ABC")
        elif "GCB DLBCL" in s: coo113.append("GCB")
        else: coo113.append("OTHER")
        m_st = re.search(r"Follow up status:\s*(DEAD|ALIVE)", s)
        os113_e.append(1.0 if (m_st and m_st.group(1) == "DEAD") else (0.0 if m_st else np.nan))
        m_yr = re.search(r"Follow up years:\s*([0-9\.]+)", s)
        os113_t.append(float(m_yr.group(1)) if m_yr else np.nan)
    coo113 = np.array(coo113); os113_t = np.array(os113_t); os113_e = np.array(os113_e)
    ok113 = np.isin(coo113, ["ABC", "GCB"])
    X113_log = g113.values.T[ok113].astype(np.float32)
    X113_lin = np.maximum(np.power(2.0, X113_log.astype(np.float64)) - 1.0, 0.0).astype(np.float32) if X113_log.max() < 30 else np.maximum(X113_log, 0.0)
    if X113_log.max() >= 30:
        X113_log = np.log2(np.maximum(X113_log, 0.0) + 1.0).astype(np.float32)
    y113 = (coo113[ok113] == "ABC").astype(int)
    print(f"  GSE11318 DLBCL: n={len(y113)} (ABC={y113.sum()}, GCB={(1-y113).sum()}), genes={g113.shape[0]}", flush=True)
    sc113 = score_cohort_all_models(X113_lin, X113_log, g113.index.values, None, models_pack, progeny_w, collectri_w)
    for mname, sv in sc113.items():
        cx = fit_cox_and_logrank(os113_t[ok113], os113_e[ok113], sv, covar=y113)
        dlbcl_rows.append({
            "cohort": f"GSE11318_n{len(y113)}", "method": mname, "n_abc": int(y113.sum()), "n_gcb": int((1 - y113).sum()),
            "auroc_abc_vs_gcb": float(roc_auc_score(y113, sv)),
            "os_hr_per_sd": cx["hr_per_sd"] if cx else np.nan, "os_cox_p": cx["cox_p"] if cx else np.nan,
            "os_mv_p_adj_coo": cx["mv_p_adj_ighv"] if cx else np.nan,
        })

    df_dlbcl = pd.DataFrame(dlbcl_rows)
    df_dlbcl.to_csv(OUT_TAB / "phase4_multicohort_dlbcl_transfer.tsv", sep="\t", index=False)
    print("\n  --- Multi-Cohort Zero-Shot CLL -> DLBCL (ABC vs GCB AUROC & OS HR across 3 cohorts!) ---", flush=True)
    print(df_dlbcl.pivot_table(index="method", columns="cohort", values="auroc_abc_vs_gcb").round(3).to_string(), flush=True)
    print("\n  DLBCL OS Cox PH (GSE10846 + GSE11318):", flush=True)
    print(df_dlbcl[df_dlbcl["os_hr_per_sd"].notna()][["cohort", "method", "auroc_abc_vs_gcb", "os_hr_per_sd", "os_cox_p", "os_mv_p_adj_coo"]].round(4).to_string(index=False), flush=True)

    # ==================== PART 3: BTKi RELAPSE CLONAL & BYPASS DISSECTION (GSE152469 CITE-seq) ====================
    print("\n================ [4/4] BTKi Relapse Clonal & Bypass Dissection (GSE152469 M0->M3->M27) ================", flush=True)
    df_rel = pd.read_csv(P2_TAB / "geneformer_v2_cond_preds_GSE152469_CITEseq.tsv", sep="\t")
    df_rel["log_adt_CD69"] = np.log1p(df_rel["adt_CD69"].values)
    # Define M0-calibrated thresholds (median of M0) for BTK/NFkB branch vs PI3K/AKT branch
    m0_mask = df_rel["timepoint_group"] == "M0_PreBTKi"
    thr_btk = float(df_rel.loc[m0_mask, "btk_nfkb"].quantile(0.25))
    thr_pi3k = float(df_rel.loc[m0_mask, "pi3k_akt"].quantile(0.25))
    hi_btk = df_rel["btk_nfkb"] >= thr_btk
    hi_pi3k = df_rel["pi3k_akt"] >= thr_pi3k
    df_rel["pathway_state"] = np.where(
        hi_btk & hi_pi3k, "Dual_Reactivated (BTK+PI3K)",
        np.where(hi_btk & (~hi_pi3k), "BTK_NFkB_Only",
                 np.where((~hi_btk) & hi_pi3k, "PI3K_AKT_Bypass", "Quiescent_Blocked"))
    )
    rel_sum = df_rel.groupby("timepoint_group").agg(
        n_cells=("bcr_score", "count"),
        mean_bcr=("bcr_score", "mean"),
        mean_btk_nfkb=("btk_nfkb", "mean"),
        mean_pi3k_akt=("pi3k_akt", "mean"),
        median_adt_CD69=("adt_CD69", "median"),
        frac_dual=("pathway_state", lambda s: float((s == "Dual_Reactivated (BTK+PI3K)").mean())),
        frac_btk_only=("pathway_state", lambda s: float((s == "BTK_NFkB_Only").mean())),
        frac_pi3k_bypass=("pathway_state", lambda s: float((s == "PI3K_AKT_Bypass").mean())),
        frac_quiescent=("pathway_state", lambda s: float((s == "Quiescent_Blocked").mean())),
    ).reset_index()
    # Also compute M27 vs M3 AUROCs per branch
    m273 = df_rel["timepoint_group"].isin(["M27_RelapseBTKi", "M3_SteadyBTKi"])
    y273 = (df_rel.loc[m273, "timepoint_group"] == "M27_RelapseBTKi").astype(int)
    for col in ["bcr_score", "btk_nfkb", "pi3k_akt", "log_adt_CD69"]:
        print(f"  GSE152469 Relapse Rebound (M27 vs M3) {col:14s}: AUROC={roc_auc_score(y273, df_rel.loc[m273, col]):.3f}, r_vs_ADT_CD69={stats.spearmanr(df_rel[col], df_rel['log_adt_CD69']).statistic:+.3f}", flush=True)
    rel_sum.to_csv(OUT_TAB / "phase4_btki_relapse_dissection.tsv", sep="\t", index=False)
    print(rel_sum.round(3).to_string(index=False), flush=True)
    print(f"\n=== PHASE 4 PART 1 COMPLETE IN {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
