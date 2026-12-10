"""
Phase 3 Step 3: Cross-Platform Zero-Shot Stress Test (Bulk CCLE RPPA -> Blind 10x Single-Cell CLL & CITE-seq)
Head-to-head comparison of:
  - GeneSpace_Ridge_HVG (trained on CCLE Bulk RNA-seq -> RPPA Phospho, applied zero-shot to 10x scRNA/CITE-seq)
  - Phase 3 GF-V2_Phase2LoRA + FullCLIP (trained ONLY on CCLE Bulk -> RPPA Phospho, applied zero-shot to 10x scRNA/CITE-seq)
Evaluated on TWO completely unseen 10x single-cell primary CLL cohorts (ZERO CLL phospho training!):
  1. Rendeiro 2020 (GSE111014, 4 patients, 220 native-SC metacells):
     - Pre-BTKi (d0) vs Steady BTKi (d120+) AUROC on canonical BCR-downstream phospho-sites
     - Pearson / Spearman correlation with REAL paired ATAC-seq chromatin openness (ATAC_BCR_Open_Index)!
  2. Cadot 2020 CITE-seq (GSE152469, completely unseen patient, M0 -> M3 -> M27 Relapse, n=1,200 cells):
     - Pre-BTKi (M0) vs On-BTKi (M3) AUROC
     - Relapse Rebound (M27 vs M3) AUROC
     - Alignment with measured surface protein ADT_CD69!
"""
import importlib.util
import time
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import scipy.stats as stats
import anndata as ad
import torch
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = PROJECT_ROOT / "data" / "processed"
P3_DATA = PROC_DIR / "phase3_crossmodal"
OUT_TAB = PROJECT_ROOT / "results" / "phase3_crossmodal" / "tables"
CKPT_DIR = PROJECT_ROOT / "checkpoints" / "phase3_clip"
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

CANONICAL_BCR_PHOSPHO = [
    "Akt_pS473", "Akt_pT308", "NF-kB-p65_pS536_Caution",
    "p70S6K_pT389", "S6_pS235_S236", "MAPK_pT202_Y204", "PKC-delta_pS664",
]


def import_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fit_ccle_gene_ridge(ccle_npz, target_mask, use_heme_only=True):
    """Train gene-space Ridge on CCLE bulk RNA-seq (log1p TPM) -> selected RPPA phospho targets."""
    is_heme = ccle_npz["is_heme"]
    X_all = ccle_npz["X_base"]
    Y_all = ccle_npz["Y_rppa"][:, target_mask]
    genes = ccle_npz["base_genes"].astype(str)

    X_tr = X_all[is_heme] if use_heme_only else X_all
    Y_tr = Y_all[is_heme] if use_heme_only else Y_all
    return X_tr, Y_tr, genes


def predict_ridge_crossplatform(X_tr_bulk, Y_tr, bulk_genes, X_te_sc, sc_genes, clip_val=8.0):
    """Align shared genes between bulk CCLE and 10x scRNA, fit Ridge strictly on bulk train, predict on 10x scRNA."""
    sc_g2i = {g: i for i, g in enumerate(sc_genes)}
    b_idx, s_idx = [], []
    for i, g in enumerate(bulk_genes):
        if g in sc_g2i:
            b_idx.append(i); s_idx.append(sc_g2i[g])
    Xtr = X_tr_bulk[:, b_idx].astype(np.float64)
    Xte = X_te_sc[:, s_idx].astype(np.float64)

    # Standardize strictly using CCLE training stats (or per-sample z-score? Test BOTH raw-scale transfer & within-cohort z-score!)
    std_tr = Xtr.std(axis=0)
    keep = std_tr >= 1e-2
    Xtr_k = Xtr[:, keep]; Xte_k = Xte[:, keep]

    # Mode A: Standard deployment (train-stats StandardScaler)
    scx = StandardScaler().fit(Xtr_k)
    scy = StandardScaler().fit(Y_tr)
    mdl = RidgeCV(alphas=np.logspace(1, 5, 9)).fit(scx.transform(Xtr_k), scy.transform(Y_tr))
    Xte_std_tr = np.clip(scx.transform(Xte_k), -clip_val, clip_val)
    pred_direct = scy.inverse_transform(mdl.predict(Xte_std_tr))

    # Mode B: Generous domain-adapted gene-wise z-scoring on target cohort (gives Ridge best possible chance!)
    std_te = Xte_k.std(axis=0)
    Xte_da = np.where(std_te > 1e-6, (Xte_k - Xte_k.mean(axis=0)) / np.where(std_te > 1e-6, std_te, 1.0), 0.0)
    Xte_da = np.clip(Xte_da, -clip_val, clip_val)
    pred_da = scy.inverse_transform(mdl.predict(Xte_da))
    return pred_direct, pred_da, int(keep.sum())


def load_clip_tower(ckpt_path, m31):
    ck = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    mdl = m31.CrossModalCLIPTower(int(ck["d_rna"]), int(ck["d_sig"])).to(DEVICE)
    mdl.load_state_dict(ck["state_dict"]); mdl.eval()
    scx = StandardScaler(); scx.mean_ = ck["sc_x_mean"]; scx.scale_ = ck["sc_x_scale"]
    scy = StandardScaler(); scy.mean_ = ck["sc_y_mean"]; scy.scale_ = ck["sc_y_scale"]
    return mdl, scx, scy, ck["sig_names"]


def predict_clip(mdl, scx, scy, X_gf):
    # Do NOT clip before LayerNorm: CrossModalCLIPTower starts with nn.LayerNorm(d_rna) which naturally handles cross-platform scale shifts!
    Xs = scx.transform(X_gf).astype(np.float32)
    with torch.no_grad():
        _, ys = mdl.forward_rna(torch.from_numpy(Xs).to(DEVICE))
    return scy.inverse_transform(ys.cpu().numpy())


def main():
    t0 = time.time()
    m30 = import_mod("m30", PROJECT_ROOT / "scripts" / "30_prepare_phase3_paired_modalities.py")
    m31 = import_mod("m31", PROJECT_ROOT / "scripts" / "31_phase3_crossmodal_clip_alignment.py")
    gf21 = import_mod("gf21", PROJECT_ROOT / "scripts" / "21_phase2_geneformer_v2_deconfounded_lora.py")
    sc22 = import_mod("sc22", PROJECT_ROOT / "scripts" / "22_phase2_scgpt_deconfounded_lora.py")

    ccle = np.load(P3_DATA / "ccle_rppa_paired.npz", allow_pickle=True)
    ab_names = ccle["ab_names"]; is_p = ccle["ab_is_phospho"]
    key_total = {"Syk", "Lck", "STAT5-alpha", "PI3K-p85", "Src", "Akt", "mTOR", "ERK2_Caution", "NF-kB-p65_pS536_Caution"}
    sel_mask = is_p | np.isin(ab_names, list(key_total))

    heme_mdl, heme_scx, heme_scy, sig_names = load_clip_tower(CKPT_DIR / "ccle_heme_rppa_phospho_clip_gf_p2.pt", m31)
    pan_mdl, pan_scx, pan_scy, _ = load_clip_tower(CKPT_DIR / "ccle_rppa_phospho_clip_gf_p2.pt", m31)

    # Canonical BCR phospho composite index (mean z-score across key BCR downstream phospho sites: Akt pS473/pT308, NFkB p65 pS536, p70S6K pT389, S6 pS235/236)
    core_sites = ["Akt_pS473", "Akt_pT308", "NF-kB-p65_pS536_Caution", "p70S6K_pT389", "S6_pS235_S236"]
    core_idx = [int(np.where(sig_names == s)[0][0]) for s in core_sites]

    def bcr_phospho_axis(Y_hat):
        sub = Y_hat[:, core_idx]
        z = (sub - sub.mean(axis=0)) / (sub.std(axis=0) + 1e-6)
        return z.mean(axis=1)

    rows = []

    # ==================== TEST 1: RENDEIRO 2020 (GSE111014 10x scRNA -> PAIRED ATAC) ====================
    print("=== [Test 1/2] Cross-Platform Zero-Shot CCLE Bulk -> Rendeiro 2020 10x scRNA + Paired ATAC ===", flush=True)
    r3 = np.load(P3_DATA / "rendeiro_cll_atac_metacells_paired.npz", allow_pickle=True)
    days = r3["btki_days"]
    m_d = (days == 0) | (days >= 120)
    y_d0 = (days[m_d] == 0).astype(int)
    atac_open = r3["Y_atac_clust4"][:, 0] - r3["Y_atac_clust4"][:, 1]

    # Need full Rendeiro metacell expression or shared genes with X_base (let's use full log1p expression from ad11? X_base has 2,000 top HVGs!)
    # Even fairer for Ridge: match CCLE genes against ALL 33,694 genes in GSE111014 pseudobulk/metacells? Let's reconstruct metacell full log1p for exact shared genes OR use X_base!
    # Wait: let's check how many CCLE base_genes overlap Rendeiro X_base (2000 HVG) vs full ad11!
    ad11 = ad.read_h5ad(PROC_DIR / "GSE111014_cll_btki_scrna.h5ad")
    # Reconstruct exact same 11-state mean log1p expression on ALL genes matching CCLE so Ridge has 100% of CCLE genes (maximum fairness!)
    ccle_genes = ccle["base_genes"].astype(str)
    g11_set = set(ad11.var_names.astype(str))
    shared_11 = [g for g in ccle_genes if g in g11_set]
    print(f"  CCLE <-> GSE111014 shared genes for Ridge: {len(shared_11)}/{len(ccle_genes)}", flush=True)
    # Build 220 metacell matrix on shared_11 using identical RNG seed=42 (fast: only 11 states!)
    rng = np.random.default_rng(42)
    ad11_sub = ad11[:, shared_11]
    X_mc_full = np.zeros((len(days), len(shared_11)), dtype=np.float32)
    for si, (pid, day) in enumerate(sorted(set(zip(r3["patient_ids"].astype(str), days.astype(int))))):
        pass
    # Actually map by state_idx directly!
    state_pairs = {}
    for i in range(len(days)):
        state_pairs[int(r3["state_idx"][i])] = (str(r3["patient_ids"][i]), int(days[i]))
    for si in sorted(state_pairs.keys()):
        pid, day = state_pairs[si]
        m_c = ad11.obs["is_cll_cell"].values & (ad11.obs["patient_id"].astype(str).values == pid) & (ad11.obs["treatment_days"].astype(int).values == day)
        cix = np.where(m_c)[0]
        mc_rows = np.where(r3["state_idx"] == si)[0]
        k = min(40, max(15, len(cix) // 5))
        for ri in mc_rows:
            pk = rng.choice(cix, size=k, replace=(len(cix) < k))
            csum = np.asarray(ad11_sub.layers["counts"][pk].sum(axis=0)).ravel().astype(np.float32)
            tot = float(ad11.layers["counts"][pk].sum())
            X_mc_full[ri] = np.log1p(csum / max(tot, 1.0) * 1e4)

    X_gf_r = np.hstack([r3["emb_gf_p2"], r3["z_gf_p2"]])
    Xtr_h, Ytr_h, bg = fit_ccle_gene_ridge(ccle, sel_mask, use_heme_only=True)
    Xtr_p, Ytr_p, _ = fit_ccle_gene_ridge(ccle, sel_mask, use_heme_only=False)
    ridge_h_dir, ridge_h_da, n_sh11 = predict_ridge_crossplatform(Xtr_h, Ytr_h, bg, X_mc_full, np.array(shared_11))
    ridge_p_dir, ridge_p_da, _ = predict_ridge_crossplatform(Xtr_p, Ytr_p, bg, X_mc_full, np.array(shared_11))
    clip_h_r = predict_clip(heme_mdl, heme_scx, heme_scy, X_gf_r)
    clip_p_r = predict_clip(pan_mdl, pan_scx, pan_scy, X_gf_r)

    for mlbl, yh in [
        ("Ridge_CCLE_Heme155 (Direct)", ridge_h_dir),
        ("Ridge_CCLE_Heme155 (DomainZScore)", ridge_h_da),
        ("Ridge_CCLE_Pan889 (Direct)", ridge_p_dir),
        ("Ridge_CCLE_Pan889 (DomainZScore)", ridge_p_da),
        ("Phase3_GF-V2_CLIP (Heme155)", clip_h_r),
        ("Phase3_GF-V2_CLIP (Pan889)", clip_p_r),
    ]:
        ax_p = bcr_phospho_axis(yh)
        aucs = [roc_auc_score(y_d0, yh[m_d, j]) for j in core_idx]
        rows.append({
            "cohort": "Rendeiro_GSE111014_10x",
            "method": mlbl,
            "core5_mean_auroc_pre_vs_onBTKi": float(np.mean(aucs)),
            "composite_axis_auroc_pre_vs_onBTKi": float(roc_auc_score(y_d0, ax_p[m_d])),
            "relapse_rebound_auroc": np.nan,
            "r_vs_external_ground_truth": float(stats.pearsonr(ax_p, atac_open).statistic),
            "rho_vs_external_ground_truth": float(stats.spearmanr(ax_p, atac_open).statistic),
            "Akt_pS473_auroc": aucs[0], "Akt_pT308_auroc": aucs[1],
            "NFkB_pS536_auroc": aucs[2], "p70S6K_pT389_auroc": aucs[3], "S6_pS235_auroc": aucs[4],
        })

    # ==================== TEST 2: CADOT 2020 CITE-SEQ (GSE152469 BLIND UNSEEN PATIENT + ADT_CD69!) ====================
    print("\n=== [Test 2/2] Cross-Platform Zero-Shot CCLE Bulk -> Blind GSE152469 CITE-seq (M0->M3->M27 & ADT_CD69) ===", flush=True)
    ad15 = ad.read_h5ad(PROC_DIR / "GSE152469_cll_btki_citeseq.h5ad")
    # Stratified sample: 400 cells per timepoint (M0_PreBTKi, M3_OnBTKi, M27_Relapse) = 1,200 single cells!
    tp_col = ad15.obs["timepoint_group"].astype(str).values
    uniq_tp = sorted(np.unique(tp_col))
    print(f"  GSE152469 timepoints: {[(t, int((tp_col==t).sum())) for t in uniq_tp]}", flush=True)
    rng15 = np.random.default_rng(42)
    pick15 = []
    for t in uniq_tp:
        ix = np.where(tp_col == t)[0]
        pick15.extend(rng15.choice(ix, size=min(400, len(ix)), replace=False).tolist())
    pick15 = np.array(pick15, dtype=np.int64)
    s15 = ad15[pick15].copy()
    tp15 = s15.obs["timepoint_group"].astype(str).values
    adt_cd69 = np.log1p(s15.obs["adt_CD69"].values.astype(np.float64))

    # Extract Phase 2 GF-V2 LoRA embeddings on these 1,200 unseen CITE-seq single cells!
    gf_dicts = gf21.load_geneformer_dicts()
    tok_dict, med_dict, name2ens, ens_map = gf_dicts
    _, gf_p2, gf_heads, _, _, _, _ = m30.load_phase2_models(sc22)
    map15 = gf21.resolve_ensembl_ids(s15.var_names.tolist(), None, tok_dict, med_dict, name2ens, ens_map)
    X15_cnt = s15.layers["counts"] if "counts" in s15.layers else np.expm1(s15.X)
    seqs15 = gf21.tokenize_rank_value(X15_cnt, [x[0] for x in map15], [x[1] for x in map15], [x[2] for x in map15], max_len=1024)
    emb15_gf, z15_gf, bcr15_gf, _ = m30.extract_gf_embeddings(gf_p2, gf_heads, seqs15, batch_size=64)
    X_gf_15 = np.hstack([emb15_gf, z15_gf])

    # Shared genes for Ridge on GSE152469
    g15_set = set(s15.var_names.astype(str))
    shared_15 = [g for g in ccle_genes if g in g15_set]
    print(f"  CCLE <-> GSE152469 shared genes for Ridge: {len(shared_15)}/{len(ccle_genes)}", flush=True)
    X15_log = s15[:, shared_15].X
    if hasattr(X15_log, "toarray"):
        X15_log = X15_log.toarray()
    X15_log = np.asarray(X15_log, dtype=np.float32)

    r15_h_dir, r15_h_da, _ = predict_ridge_crossplatform(Xtr_h, Ytr_h, bg, X15_log, np.array(shared_15))
    r15_p_dir, r15_p_da, _ = predict_ridge_crossplatform(Xtr_p, Ytr_p, bg, X15_log, np.array(shared_15))
    c15_h = predict_clip(heme_mdl, heme_scx, heme_scy, X_gf_15)
    c15_p = predict_clip(pan_mdl, pan_scx, pan_scy, X_gf_15)

    # Identify M0, M3, M27 labels cleanly
    lbl_m0 = [t for t in uniq_tp if "M0" in t or "d0" in t or "Pre" in t][0]
    lbl_m3 = [t for t in uniq_tp if "M3" in t or "On" in t][0]
    lbl_m27 = [t for t in uniq_tp if "M27" in t or "Relapse" in t][0]
    m03 = np.isin(tp15, [lbl_m0, lbl_m3]); y03 = (tp15[m03] == lbl_m0).astype(int)
    m273 = np.isin(tp15, [lbl_m27, lbl_m3]); y273 = (tp15[m273] == lbl_m27).astype(int)

    for mlbl, yh in [
        ("Ridge_CCLE_Heme155 (Direct)", r15_h_dir),
        ("Ridge_CCLE_Heme155 (DomainZScore)", r15_h_da),
        ("Ridge_CCLE_Pan889 (Direct)", r15_p_dir),
        ("Ridge_CCLE_Pan889 (DomainZScore)", r15_p_da),
        ("Phase3_GF-V2_CLIP (Heme155)", c15_h),
        ("Phase3_GF-V2_CLIP (Pan889)", c15_p),
    ]:
        ax_p = bcr_phospho_axis(yh)
        aucs = [roc_auc_score(y03, yh[m03, j]) for j in core_idx]
        rows.append({
            "cohort": "Cadot_GSE152469_CITEseq",
            "method": mlbl,
            "core5_mean_auroc_pre_vs_onBTKi": float(np.mean(aucs)),
            "composite_axis_auroc_pre_vs_onBTKi": float(roc_auc_score(y03, ax_p[m03])),
            "relapse_rebound_auroc": float(roc_auc_score(y273, ax_p[m273])),
            "r_vs_external_ground_truth": float(stats.pearsonr(ax_p, adt_cd69).statistic),
            "rho_vs_external_ground_truth": float(stats.spearmanr(ax_p, adt_cd69).statistic),
            "Akt_pS473_auroc": aucs[0], "Akt_pT308_auroc": aucs[1],
            "NFkB_pS536_auroc": aucs[2], "p70S6K_pT389_auroc": aucs[3], "S6_pS235_auroc": aucs[4],
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_TAB / "phase3_crossplatform_bulk_to_sc_phospho_stress.tsv", sep="\t", index=False)
    print("\n================ CROSS-PLATFORM ZERO-SHOT BULK RPPA -> 10x scRNA/CITE-seq PHOSPHO TRANSFER ================", flush=True)
    print(df[["cohort", "method", "core5_mean_auroc_pre_vs_onBTKi", "composite_axis_auroc_pre_vs_onBTKi", "relapse_rebound_auroc", "r_vs_external_ground_truth", "rho_vs_external_ground_truth"]].round(3).to_string(index=False), flush=True)
    print("\n  Per-Phospho-Site Zero-Shot AUROC (Pre-BTKi vs On-BTKi):", flush=True)
    print(df[["cohort", "method", "Akt_pS473_auroc", "Akt_pT308_auroc", "NFkB_pS536_auroc", "p70S6K_pT389_auroc", "S6_pS235_auroc"]].round(3).to_string(index=False), flush=True)
    print(f"\nDone in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
