"""
Genome Biology P0 Rigor Fix #1–#3 (CLL Zero-Leakage Audit):
  Fixes ALL 3 CLL P0 red-line issues simultaneously on GPU:
    P0-1A: Bulk CCLE -> 10x Single-Cell Phospho Zero-Shot Stress Test using STRICT LOCO-1 Bulk-Only
           Phase 2 encoder (ZERO GSE111014 cells, ZERO BTKi drug samples ever seen in Phase 2 OR Phase 3!),
           plus Frozen GF-V2 CLIP baseline & Ridge Heme155 (Direct / DomainZ) with exact DeLong p-values.
    P0-1B: Pillar 3 Paired ATAC-seq STRICT Zero-Leakage 4-Fold Patient-Isolated LOPO CV:
           For each held-out patient p in {CLL1, CLL5, CLL6, CLL8}, train a dedicated Fold-p Phase 2
           LoRA encoder excluding ALL cells of patient p, extract native-SC embedding-space metacells,
           and evaluate BOTH metacell-level (n=220) AND independent patient-timepoint level (n=11)!
    P0-2 : Fix GSE152469 is_cll_cell filtering bug (strictly purified 3,000 CLL cells [1,000/timepoint]
           from n=1 patient GSE152469_CPT1, never mixed PBMC!).
    P0-3 : Separate Heme155 and Pan889 transparently (zero model-mixing!), and separate strictly
           Validated RPPA phospho-sites (Core-4: Akt_pS473, Akt_pT308, p70S6K_pT389, S6_pS235_S236)
           from explicitly tagged _Caution antibodies (NF-kB-p65_pS536_Caution)!

Outputs:
  checkpoints/gb_rigor/gf_v2_loco1_bulk_only/
  results/gb_rigor/tables/p0_cll_crossplatform_bulk_to_10x_zero_leakage.tsv
  results/gb_rigor/tables/p0_cll_crossplatform_delong_tests.tsv
  results/gb_rigor/tables/p0_cll_atac_strict_lopo_zero_leakage.tsv
  results/gb_rigor/tables/p0_cll_atac_sample_level_n11.tsv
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
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = PROJECT_ROOT / "data" / "processed"
P3_DATA = PROC_DIR / "phase3_crossmodal"
OUT_TAB = PROJECT_ROOT / "results" / "gb_rigor" / "tables"
CKPT_GB = PROJECT_ROOT / "checkpoints" / "gb_rigor"
for p in [OUT_TAB, CKPT_GB]:
    p.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def import_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@torch.no_grad()
def extract_from_deconf_model(mdl, seqs, batch_size=64, pad_id=0):
    """Extract L11 Mean (768d), z_path (128d), bcr_score (1d), branch (2d) directly from DeconfoundedGFv2LoRA."""
    mdl.eval()
    n = len(seqs)
    emb = np.zeros((n, 768), dtype=np.float32)
    z_out = np.zeros((n, 128), dtype=np.float32)
    bcr = np.zeros(n, dtype=np.float32)
    br = np.zeros((n, 2), dtype=np.float32)
    order = np.argsort([len(s) for s in seqs])
    for st in range(0, n, batch_size):
        ix = order[st:st + batch_size]
        batch = [seqs[j] for j in ix]
        max_l = max(len(s) for s in batch)
        inp = torch.full((len(batch), max_l), pad_id, dtype=torch.long, device=DEVICE)
        attn = torch.zeros((len(batch), max_l), dtype=torch.long, device=DEVICE)
        gm = torch.zeros((len(batch), max_l), dtype=torch.float32, device=DEVICE)
        for bi, s in enumerate(batch):
            L = len(s)
            inp[bi, :L] = torch.from_numpy(s.astype(np.int64))
            attn[bi, :L] = 1
            if L > 2:
                gm[bi, 1:L - 1] = 1.0
            else:
                gm[bi, 0] = 1.0
        pooled = mdl.encode_l11_mean(inp, attn, gm)
        z = mdl.proj(pooled)
        sc = mdl.bcr_head(z).squeeze(-1)
        b2 = mdl.branch_head(z)
        emb[ix] = pooled.cpu().numpy()
        z_out[ix] = z.cpu().numpy()
        bcr[ix] = sc.cpu().numpy()
        br[ix] = b2.cpu().numpy()
    return emb, z_out, bcr, br


def build_native_sc_metacells_from_encoder(mdl, ad11, r3, map11, gf21):
    """
    Re-extract native single-cell embeddings from a ZERO-LEAKAGE encoder for all 11 (patient, day) states
    and aggregate into the exact 220 embedding-space metacells (k=40, seed=42) matching r3!
    """
    days = r3["btki_days"].astype(int)
    pids = r3["patient_ids"].astype(str)
    sidx = r3["state_idx"].astype(int)
    state_pairs = {}
    for i in range(len(days)):
        state_pairs[int(sidx[i])] = (pids[i], int(days[i]))

    emb_mc = np.zeros((len(days), 768), dtype=np.float32)
    z_mc = np.zeros((len(days), 128), dtype=np.float32)
    bcr_mc = np.zeros(len(days), dtype=np.float32)

    rng = np.random.default_rng(42)
    for si in sorted(state_pairs.keys()):
        pid, day = state_pairs[si]
        m_c = (
            ad11.obs["is_cll_cell"].values
            & (ad11.obs["patient_id"].astype(str).values == pid)
            & (ad11.obs["treatment_days"].astype(int).values == day)
        )
        cix = np.where(m_c)[0]
        seqs_st = gf21.tokenize_rank_value(
            ad11.layers["counts"][cix], [x[0] for x in map11], [x[1] for x in map11], [x[2] for x in map11], max_len=1024
        )
        e_st, z_st, b_st, _ = extract_from_deconf_model(mdl, seqs_st, batch_size=64)
        mc_rows = np.where(sidx == si)[0]
        k = min(40, max(15, len(cix) // 5))
        local_idx = np.arange(len(cix))
        for ri in mc_rows:
            pk = rng.choice(local_idx, size=k, replace=(len(cix) < k))
            emb_mc[ri] = e_st[pk].mean(axis=0)
            z_mc[ri] = z_st[pk].mean(axis=0)
            bcr_mc[ri] = float(b_st[pk].mean())
    return emb_mc, z_mc, bcr_mc


def main():
    t0 = time.time()
    print(f"=== Genome Biology P0 CLL Zero-Leakage Suite (Device: {DEVICE}) ===", flush=True)
    gf21 = import_mod("gf21", PROJECT_ROOT / "scripts" / "21_phase2_geneformer_v2_deconfounded_lora.py")
    m23 = import_mod("m23", PROJECT_ROOT / "scripts" / "23_phase2_conditional_deconf_upgrade.py")
    m31 = import_mod("m31", PROJECT_ROOT / "scripts" / "31_phase3_crossmodal_clip_alignment.py")
    m32 = import_mod("m32", PROJECT_ROOT / "scripts" / "32_phase3_crossplatform_zeroshot_test.py")
    gsu = import_mod("gsu", PROJECT_ROOT / "scripts" / "gb_stats_utils.py")

    gf_dicts = gf21.load_geneformer_dicts()
    tok_dict, med_dict, name2ens, ens_map = gf_dicts
    ds_gf = gf21.load_all_cll_datasets(tok_dict, med_dict, name2ens, ens_map, max_len=1024)

    # Full-transcriptome CCLE sequences (57,820 genes -> 19k+ mapped tokens)
    ccle_pack = gsu.get_or_build_ccle_full_gf_seqs(PROJECT_ROOT, gf21, gf_dicts, max_len=1024)
    ccle_seqs = ccle_pack["seqs"]
    ccle = np.load(P3_DATA / "ccle_rppa_paired.npz", allow_pickle=True)
    ab_names = ccle["ab_names"].astype(str)
    is_p = ccle["ab_is_phospho"]
    is_heme = ccle["is_heme"]
    key_total = {"Syk", "Lck", "STAT5-alpha", "PI3K-p85", "Src", "Akt", "mTOR", "ERK2_Caution", "NF-kB-p65_pS536_Caution"}
    sel_mask = is_p | np.isin(ab_names, list(key_total))
    sig_names = ab_names[sel_mask]
    Y_rppa = ccle["Y_rppa"][:, sel_mask]

    # Load Rendeiro & strictly purified GSE152469 (FIXING P0-2 is_cll_cell BUG!)
    ad11 = ad.read_h5ad(PROC_DIR / "GSE111014_cll_btki_scrna.h5ad")
    map11 = gf21.resolve_ensembl_ids(ad11.var_names.tolist(), ad11.var["ensembl_id"].tolist(), tok_dict, med_dict, name2ens, ens_map)
    r3 = np.load(P3_DATA / "rendeiro_cll_atac_metacells_paired.npz", allow_pickle=True)

    ad15_raw = ad.read_h5ad(PROC_DIR / "GSE152469_cll_btki_citeseq.h5ad")
    # P0-2 FIX: Filter strictly to purified CLL tumor cells (n=1 patient GSE152469_CPT1, 1,000/timepoint = 3,000 cells!)
    ad15_cll = ad15_raw[ad15_raw.obs["is_cll_cell"].values].copy()
    rng15 = np.random.default_rng(123)  # Exact same 3,000 cells as Phase 2!
    idx15 = []
    for tp, grp in ad15_cll.obs.groupby("timepoint_group", observed=True):
        ix = grp.index.values
        if len(ix) > 1000:
            ix = rng15.choice(ix, size=1000, replace=False)
        idx15.extend(ix.tolist())
    s15 = ad15_cll[idx15].copy()
    tp15 = s15.obs["timepoint_group"].astype(str).values
    adt_cd69 = np.log1p(s15.obs["adt_CD69"].values.astype(np.float64))
    map15 = gf21.resolve_ensembl_ids(s15.var_names.tolist(), None, tok_dict, med_dict, name2ens, ens_map)
    seqs15 = gf21.tokenize_rank_value(s15.layers["counts"], [x[0] for x in map15], [x[1] for x in map15], [x[2] for x in map15], max_len=1024)
    print(f"  [P0-2 FIXED] GSE152469 purified is_cll_cell==True: n={len(s15)} cells (1 patient GSE152469_CPT1), groups={pd.Series(tp15).value_counts().to_dict()}", flush=True)

    # =========================================================================
    # PART 1: P0-1A & P0-3 — TRUE ZERO-LEAKAGE BULK CCLE -> 10x STRESS TEST
    # =========================================================================
    print("\n================ [PART 1/2] P0-1A: STRICT LOCO-1 (BULK-ONLY) BULK CCLE -> BLIND 10x PHOSPHO ================", flush=True)
    # Train or reload LOCO-1 CondDeconf LoRA strictly on bulk/microarray anchors (ZERO scRNA, ZERO GSE111014, ZERO BTKi!)
    loco1_dir = CKPT_GB / "gf_v2_loco1_bulk_only"
    if (loco1_dir / "lora_adapter").exists() and (loco1_dir / "task_heads.pt").exists():
        print("  Reloading already-trained strict LOCO-1 Bulk-Only encoder...", flush=True)
        from transformers import BertModel as _BM
        from peft import PeftModel as _PM
        mdl_loco1 = gf21.DeconfoundedGeneformerLoRA(gf21.GF_DIR, n_domains=4).to(DEVICE)
        base_b = _BM.from_pretrained(str(gf21.GF_DIR), torch_dtype=torch.bfloat16, attn_implementation="sdpa")
        mdl_loco1.backbone = _PM.from_pretrained(base_b, str(loco1_dir / "lora_adapter")).to(DEVICE)
        hd = torch.load(loco1_dir / "task_heads.pt", map_location=DEVICE)
        mdl_loco1.proj.load_state_dict(hd["proj"])
        mdl_loco1.bcr_head.load_state_dict(hd["bcr_head"])
        mdl_loco1.branch_head.load_state_dict(hd["branch_head"])
        mdl_loco1.eval()
    else:
        pool_loco1 = gf21.build_training_pool(ds_gf, ["GSE39411", "GSE130385", "GSE52774", "GSE21029"])
        mdl_loco1 = m23.train_gf_cond(gf21, pool_loco1, n_steps=180, batch_size=24, lr=3e-4, seed=42)
        loco1_dir.mkdir(parents=True, exist_ok=True)
        mdl_loco1.backbone.save_pretrained(str(loco1_dir / "lora_adapter"))
        torch.save({
            "proj": mdl_loco1.proj.state_dict(),
            "bcr_head": mdl_loco1.bcr_head.state_dict(),
            "branch_head": mdl_loco1.branch_head.state_dict(),
        }, loco1_dir / "task_heads.pt")

    # Extract LOCO-1 embeddings for CCLE, Rendeiro (100% blind!), and purified GSE152469 (100% blind!)
    emb_ccle_l1, z_ccle_l1, _, _ = extract_from_deconf_model(mdl_loco1, ccle_seqs, batch_size=48)
    X_ccle_l1 = np.hstack([emb_ccle_l1, z_ccle_l1])

    emb_r11_l1, z_r11_l1, bcr_r11_l1 = build_native_sc_metacells_from_encoder(mdl_loco1, ad11, r3, map11, gf21)
    X_r11_l1 = np.hstack([emb_r11_l1, z_r11_l1])

    emb_15_l1, z_15_l1, bcr_15_l1, _ = extract_from_deconf_model(mdl_loco1, seqs15, batch_size=64)
    X_15_l1 = np.hstack([emb_15_l1, z_15_l1])

    # Also evaluate Frozen GF-V2 (ZERO Phase 2 supervision at all!) + CLIP as ultra-conservative reference
    from transformers import BertModel
    gf_fz = BertModel.from_pretrained(str(gf21.GF_DIR), torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(DEVICE)
    gf_fz.eval()
    m30 = import_mod("m30", PROJECT_ROOT / "scripts" / "30_prepare_phase3_paired_modalities.py")
    emb_ccle_fz = ccle["emb_gf_fz"]
    emb_r11_fz = r3["emb_gf_fz"]
    emb_15_fz, _, _, _ = m30.extract_gf_embeddings(gf_fz, None, seqs15, batch_size=64)
    del gf_fz; torch.cuda.empty_cache()

    # Also evaluate Production Phase 2 GF-V2 on strictly purified GSE152469 (100% blind to GSE152469, zero leak for GSE152469!)
    _, gf_p2_prod, gf_heads_prod, _, _, _, _ = m30.load_phase2_models(import_mod("sc22", PROJECT_ROOT / "scripts" / "22_phase2_scgpt_deconfounded_lora.py"))
    emb_15_prod, z_15_prod, _, _ = m30.extract_gf_embeddings(gf_p2_prod, gf_heads_prod, seqs15, batch_size=64)
    X_15_prod = np.hstack([emb_15_prod, z_15_prod])
    X_ccle_prod = np.hstack([ccle["emb_gf_p2"], ccle["z_gf_p2"]])
    del gf_p2_prod; torch.cuda.empty_cache()

    # Train CLIP towers strictly on CCLE (Heme155 AND Pan889 separately!)
    def fit_and_eval_clip(X_tr, Y_tr, X_te, seed=42):
        yhat, _, _, _, _, _ = m31.train_and_predict_clip(X_tr, Y_tr, X_te, Y_te=None, use_clip=True, seed=seed)
        return yhat

    # 1A. Rendeiro GSE111014 (100% ZERO-LEAKAGE: LOCO-1 Bulk-Only & Frozen GF-V2 vs Ridge!)
    days = r3["btki_days"].astype(int)
    m_d = (days == 0) | (days >= 120)
    y_d0 = (days[m_d] == 0).astype(int)
    atac_open = r3["Y_atac_clust4"][:, 0] - r3["Y_atac_clust4"][:, 1]

    # Reconstruct exact shared-gene metacells for Ridge (100% same genes as 32_)
    ccle_genes = ccle["base_genes"].astype(str)
    g11_set = set(ad11.var_names.astype(str))
    shared_11 = [g for g in ccle_genes if g in g11_set]
    ad11_sub = ad11[:, shared_11]
    X_mc_full = np.zeros((len(days), len(shared_11)), dtype=np.float32)
    state_pairs = {int(r3["state_idx"][i]): (str(r3["patient_ids"][i]), int(days[i])) for i in range(len(days))}
    rng_r = np.random.default_rng(42)
    for si in sorted(state_pairs.keys()):
        pid, day = state_pairs[si]
        m_c = ad11.obs["is_cll_cell"].values & (ad11.obs["patient_id"].astype(str).values == pid) & (ad11.obs["treatment_days"].astype(int).values == day)
        cix = np.where(m_c)[0]
        mc_rows = np.where(r3["state_idx"] == si)[0]
        k = min(40, max(15, len(cix) // 5))
        for ri in mc_rows:
            pk = rng_r.choice(cix, size=k, replace=(len(cix) < k))
            csum = np.asarray(ad11_sub.layers["counts"][pk].sum(axis=0)).ravel().astype(np.float32)
            tot = float(ad11.layers["counts"][pk].sum())
            X_mc_full[ri] = np.log1p(csum / max(tot, 1.0) * 1e4)

    Xtr_h, Ytr_h, bg = m32.fit_ccle_gene_ridge(ccle, sel_mask, use_heme_only=True)
    Xtr_p, Ytr_p, _ = m32.fit_ccle_gene_ridge(ccle, sel_mask, use_heme_only=False)
    r11_h_dir, r11_h_da, _ = m32.predict_ridge_crossplatform(Xtr_h, Ytr_h, bg, X_mc_full, np.array(shared_11))
    r11_p_dir, r11_p_da, _ = m32.predict_ridge_crossplatform(Xtr_p, Ytr_p, bg, X_mc_full, np.array(shared_11))

    clip_l1_heme_r11 = fit_and_eval_clip(X_ccle_l1[is_heme], Y_rppa[is_heme], X_r11_l1)
    clip_l1_pan_r11 = fit_and_eval_clip(X_ccle_l1, Y_rppa, X_r11_l1)
    clip_fz_heme_r11 = fit_and_eval_clip(emb_ccle_fz[is_heme], Y_rppa[is_heme], emb_r11_fz)
    clip_fz_pan_r11 = fit_and_eval_clip(emb_ccle_fz, Y_rppa, emb_r11_fz)

    # 1B. Purified GSE152469 CITE-seq (n=1 patient, 3,000 pure is_cll_cell==True cells!)
    g15_set = set(s15.var_names.astype(str))
    shared_15 = [g for g in ccle_genes if g in g15_set]
    X15_log = s15[:, shared_15].X
    X15_log = X15_log.toarray() if hasattr(X15_log, "toarray") else np.asarray(X15_log, dtype=np.float32)
    r15_h_dir, r15_h_da, _ = m32.predict_ridge_crossplatform(Xtr_h, Ytr_h, bg, X15_log, np.array(shared_15))
    r15_p_dir, r15_p_da, _ = m32.predict_ridge_crossplatform(Xtr_p, Ytr_p, bg, X15_log, np.array(shared_15))

    clip_l1_heme_15 = fit_and_eval_clip(X_ccle_l1[is_heme], Y_rppa[is_heme], X_15_l1)
    clip_l1_pan_15 = fit_and_eval_clip(X_ccle_l1, Y_rppa, X_15_l1)
    clip_fz_heme_15 = fit_and_eval_clip(emb_ccle_fz[is_heme], Y_rppa[is_heme], emb_15_fz)
    clip_prod_heme_15 = fit_and_eval_clip(X_ccle_prod[is_heme], Y_rppa[is_heme], X_15_prod)
    clip_prod_pan_15 = fit_and_eval_clip(X_ccle_prod, Y_rppa, X_15_prod)

    # Separate strictly Validated Core-4 vs Core-5 (including explicitly tagged NF-kB-p65_pS536_Caution)
    val4_sites = ["Akt_pS473", "Akt_pT308", "p70S6K_pT389", "S6_pS235_S236"]
    core5_sites = ["Akt_pS473", "Akt_pT308", "NF-kB-p65_pS536_Caution", "p70S6K_pT389", "S6_pS235_S236"]
    val4_idx = [int(np.where(sig_names == s)[0][0]) for s in val4_sites]
    core5_idx = [int(np.where(sig_names == s)[0][0]) for s in core5_sites]

    def axis_score(Y_hat, idxs):
        sub = Y_hat[:, idxs]
        return ((sub - sub.mean(0)) / (sub.std(0) + 1e-6)).mean(1)

    m03 = np.isin(tp15, ["M0_PreBTKi", "M3_SteadyBTKi"])
    y03 = (tp15[m03] == "M0_PreBTKi").astype(int)
    m273 = np.isin(tp15, ["M27_RelapseBTKi", "M3_SteadyBTKi"])
    y273 = (tp15[m273] == "M27_RelapseBTKi").astype(int)

    cp_rows = []
    delong_rows = []

    r11_preds = {
        "Ridge_CCLE_Heme155 (Direct)": r11_h_dir,
        "Ridge_CCLE_Heme155 (DomainZ)": r11_h_da,
        "Ridge_CCLE_Pan889 (Direct)": r11_p_dir,
        "Ridge_CCLE_Pan889 (DomainZ)": r11_p_da,
        "Frozen_GF-V2_CLIP (Heme155, Zero-P2)": clip_fz_heme_r11,
        "Frozen_GF-V2_CLIP (Pan889, Zero-P2)": clip_fz_pan_r11,
        "LOCO1_BulkOnly_GF-V2_CLIP (Heme155, Zero-Leak)": clip_l1_heme_r11,
        "LOCO1_BulkOnly_GF-V2_CLIP (Pan889, Zero-Leak)": clip_l1_pan_r11,
    }
    for mlbl, yh in r11_preds.items():
        ax4 = axis_score(yh, val4_idx)
        ax5 = axis_score(yh, core5_idx)
        aucs5 = [roc_auc_score(y_d0, yh[m_d, j]) for j in core5_idx]
        aucs4 = [roc_auc_score(y_d0, yh[m_d, j]) for j in val4_idx]
        # Sample-level (n=11) correlation with ATAC!
        st_ids = sorted(set(r3["state_idx"].astype(int)))
        ax4_n11 = np.array([ax4[r3["state_idx"] == si].mean() for si in st_ids])
        ax5_n11 = np.array([ax5[r3["state_idx"] == si].mean() for si in st_ids])
        atac_n11 = np.array([atac_open[r3["state_idx"] == si].mean() for si in st_ids])
        cp_rows.append({
            "cohort": "Rendeiro_GSE111014_BlindZeroLeak (4 pts)",
            "method": mlbl,
            "val4_mean_auroc": float(np.mean(aucs4)),
            "val4_axis_auroc": float(roc_auc_score(y_d0, ax4[m_d])),
            "core5_incl_caution_mean_auroc": float(np.mean(aucs5)),
            "core5_incl_caution_axis_auroc": float(roc_auc_score(y_d0, ax5[m_d])),
            "relapse_M27vM3_val4_auroc": np.nan,
            "relapse_M27vM3_core5_auroc": np.nan,
            "r_vs_gt_mc220_val4": float(stats.pearsonr(ax4, atac_open).statistic),
            "r_vs_gt_n11_val4": float(stats.pearsonr(ax4_n11, atac_n11).statistic),
            "r_vs_gt_n11_core5": float(stats.pearsonr(ax5_n11, atac_n11).statistic),
            "Akt_pS473": aucs5[0], "Akt_pT308": aucs5[1],
            "NFkB_pS536_Caution": aucs5[2], "p70S6K_pT389": aucs5[3], "S6_pS235_S236": aucs5[4],
        })

    # DeLong tests on Rendeiro (LOCO1 Heme155 & Frozen Heme155 vs Ridge Direct & DomainZ)
    for m_a in ["LOCO1_BulkOnly_GF-V2_CLIP (Heme155, Zero-Leak)", "Frozen_GF-V2_CLIP (Heme155, Zero-P2)"]:
        for m_b in ["Ridge_CCLE_Heme155 (Direct)", "Ridge_CCLE_Heme155 (DomainZ)"]:
            for tag, idxs in [("Validated4_Axis", val4_idx), ("Core5_inclCaution_Axis", core5_idx)]:
                dl = gsu.delong_paired_test(y_d0, axis_score(r11_preds[m_a], idxs)[m_d], axis_score(r11_preds[m_b], idxs)[m_d])
                dl.update({"cohort": "Rendeiro_GSE111014_ZeroLeak", "metric": tag, "model_a": m_a, "model_b": m_b})
                delong_rows.append(dl)

    # Purified GSE152469 CITE-seq (n=1 patient, 3,000 pure CLL cells!)
    c15_preds = {
        "Ridge_CCLE_Heme155 (Direct)": r15_h_dir,
        "Ridge_CCLE_Heme155 (DomainZ)": r15_h_da,
        "Ridge_CCLE_Pan889 (Direct)": r15_p_dir,
        "Ridge_CCLE_Pan889 (DomainZ)": r15_p_da,
        "Frozen_GF-V2_CLIP (Heme155, Zero-P2)": clip_fz_heme_15,
        "LOCO1_BulkOnly_GF-V2_CLIP (Heme155)": clip_l1_heme_15,
        "LOCO1_BulkOnly_GF-V2_CLIP (Pan889)": clip_l1_pan_15,
        "Phase2Prod_GF-V2_CLIP (Heme155, Blind-CITE)": clip_prod_heme_15,
        "Phase2Prod_GF-V2_CLIP (Pan889, Blind-CITE)": clip_prod_pan_15,
    }
    for mlbl, yh in c15_preds.items():
        ax4 = axis_score(yh, val4_idx)
        ax5 = axis_score(yh, core5_idx)
        aucs5 = [roc_auc_score(y03, yh[m03, j]) for j in core5_idx]
        aucs4 = [roc_auc_score(y03, yh[m03, j]) for j in val4_idx]
        cp_rows.append({
            "cohort": "Cadot_GSE152469_PureCLL_n1pt (3000 cells)",
            "method": mlbl,
            "val4_mean_auroc": float(np.mean(aucs4)),
            "val4_axis_auroc": float(roc_auc_score(y03, ax4[m03])),
            "core5_incl_caution_mean_auroc": float(np.mean(aucs5)),
            "core5_incl_caution_axis_auroc": float(roc_auc_score(y03, ax5[m03])),
            "relapse_M27vM3_val4_auroc": float(roc_auc_score(y273, ax4[m273])),
            "relapse_M27vM3_core5_auroc": float(roc_auc_score(y273, ax5[m273])),
            "r_vs_gt_mc220_val4": float(stats.spearmanr(ax4, adt_cd69).statistic),
            "r_vs_gt_n11_val4": np.nan,
            "r_vs_gt_n11_core5": float(stats.spearmanr(ax5, adt_cd69).statistic),
            "Akt_pS473": aucs5[0], "Akt_pT308": aucs5[1],
            "NFkB_pS536_Caution": aucs5[2], "p70S6K_pT389": aucs5[3], "S6_pS235_S236": aucs5[4],
        })

    for m_a in ["Phase2Prod_GF-V2_CLIP (Heme155, Blind-CITE)", "Phase2Prod_GF-V2_CLIP (Pan889, Blind-CITE)", "LOCO1_BulkOnly_GF-V2_CLIP (Heme155)"]:
        for m_b in ["Ridge_CCLE_Heme155 (Direct)", "Ridge_CCLE_Heme155 (DomainZ)"]:
            for tag, idxs in [("Validated4_Axis", val4_idx), ("Core5_inclCaution_Axis", core5_idx)]:
                dl = gsu.delong_paired_test(y03, axis_score(c15_preds[m_a], idxs)[m03], axis_score(c15_preds[m_b], idxs)[m03])
                dl.update({"cohort": "Cadot_GSE152469_PureCLL_n1pt", "metric": tag, "model_a": m_a, "model_b": m_b})
                delong_rows.append(dl)

    df_cp = pd.DataFrame(cp_rows)
    df_dl = pd.DataFrame(delong_rows)
    df_dl["q_fdr"] = gsu.bh_fdr(df_dl["p_delong"].values)
    df_cp.to_csv(OUT_TAB / "p0_cll_crossplatform_bulk_to_10x_zero_leakage.tsv", sep="\t", index=False)
    df_dl.to_csv(OUT_TAB / "p0_cll_crossplatform_delong_tests.tsv", sep="\t", index=False)
    print("\n--- P0-1A/2/3 Zero-Leakage Bulk CCLE -> 10x CLL Summary ---", flush=True)
    print(df_cp[["cohort", "method", "val4_mean_auroc", "val4_axis_auroc", "core5_incl_caution_axis_auroc", "Akt_pS473", "Akt_pT308", "NFkB_pS536_Caution", "r_vs_gt_n11_core5"]].round(3).to_string(index=False), flush=True)

    # =========================================================================
    # PART 2: P0-1B — STRICT ZERO-LEAKAGE 4-FOLD LOPO ATAC-SEQ (n=220 & n=11!)
    # =========================================================================
    print("\n================ [PART 2/2] P0-1B: STRICT ZERO-LEAKAGE 4-FOLD LOPO ATAC-SEQ ================", flush=True)
    pats = r3["patient_ids"].astype(str)
    uniq_pats = sorted(np.unique(pats))
    Y_atac = np.hstack([r3["Y_atac_clust4"], r3["Y_atac_mod16"], atac_open.reshape(-1, 1)])  # 21 targets
    t_names = [f"Cluster_{k}" for k in range(1, 5)] + [f"Mod_{k}" for k in range(1, 17)] + ["ATAC_BCR_Open_Index"]
    X_base_atac = r3["X_base"]
    sidx_all = r3["state_idx"].astype(int)

    # Store strictly out-of-fold predictions per method
    oof_bcr_p2 = np.zeros(len(pats), dtype=np.float32)
    oof_preds = {
        "ZeroShot_Phase2_LOPO_bcr (0 ATAC train)": np.zeros(len(pats), dtype=np.float32),
        "Frozen_GF-V2 + FullCLIP (Zero-P2)": np.zeros_like(Y_atac),
        "ZeroLeak_LOPO_GF-V2 + HuberOnly": np.zeros_like(Y_atac),
        "ZeroLeak_LOPO_GF-V2 + FullCLIP": np.zeros_like(Y_atac),
        "ZeroLeak_Hybrid_LOPOGF_ExprPCA + FullCLIP": np.zeros_like(Y_atac),
        "GeneSpace_Ridge_HVG (Within-10x)": np.zeros_like(Y_atac),
    }

    for fold_i, hold_p in enumerate(uniq_pats):
        print(f"  [ATAC Strict Zero-Leak Fold {fold_i + 1}/4] Holding out patient {hold_p} from BOTH Phase 2 LoRA & Phase 3 CLIP...", flush=True)
        # Subset GSE111014_sc strictly excluding hold_p
        ds11 = ds_gf["GSE111014_sc"]
        keep11 = (ds11["patient_id"].astype(str) != hold_p)
        ds11_sub = {k: (v[keep11] if isinstance(v, np.ndarray) and len(v) == len(keep11) else ([v[j] for j in np.where(keep11)[0]] if isinstance(v, list) and len(v) == len(keep11) else v)) for k, v in ds11.items()}
        ds_fold = dict(ds_gf)
        ds_fold["GSE111014_sc"] = ds11_sub
        pool_fold = gf21.build_training_pool(ds_fold, ["GSE39411", "GSE130385", "GSE52774", "GSE21029", "GSE111014_sc"])
        mdl_fold = m23.train_gf_cond(gf21, pool_fold, n_steps=160, batch_size=24, lr=3e-4, seed=42 + fold_i)

        # Extract native-SC embedding-space metacells for ALL 220 metacells using ONLY Fold-p's zero-leakage encoder
        emb_f, z_f, bcr_f = build_native_sc_metacells_from_encoder(mdl_fold, ad11, r3, map11, gf21)
        del mdl_fold; torch.cuda.empty_cache()

        tr = (pats != hold_p)
        te = (pats == hold_p)
        X_gf_f = np.hstack([emb_f, z_f])

        # Zero-shot Phase 2 LOPO bcr_score (ZERO ATAC training!)
        oof_preds["ZeroShot_Phase2_LOPO_bcr (0 ATAC train)"][te] = bcr_f[te]

        # Frozen GF-V2 CLIP
        yh_fz, _, _, _, _, _ = m31.train_and_predict_clip(emb_r11_fz[tr], Y_atac[tr], emb_r11_fz[te], group_tr=sidx_all[tr], use_clip=True, seed=42 + fold_i)
        oof_preds["Frozen_GF-V2 + FullCLIP (Zero-P2)"][te] = yh_fz

        # Zero-leakage LOPO GF-V2 HuberOnly & FullCLIP
        yh_hub, _, _, _, _, _ = m31.train_and_predict_clip(X_gf_f[tr], Y_atac[tr], X_gf_f[te], group_tr=sidx_all[tr], use_clip=False, seed=42 + fold_i)
        oof_preds["ZeroLeak_LOPO_GF-V2 + HuberOnly"][te] = yh_hub

        yh_cl, _, _, _, _, _ = m31.train_and_predict_clip(X_gf_f[tr], Y_atac[tr], X_gf_f[te], group_tr=sidx_all[tr], use_clip=True, seed=42 + fold_i)
        oof_preds["ZeroLeak_LOPO_GF-V2 + FullCLIP"][te] = yh_cl

        # Zero-leakage Hybrid (LOPO GF-V2 + ExprPCA)
        Xtr_h, Xte_h = m31.make_hybrid_features(emb_f[tr], z_f[tr], X_base_atac[tr], emb_f[te], z_f[te], X_base_atac[te], n_emb_pca=48, n_expr_pca=64, seed=42 + fold_i)
        yh_hyb, _, _, _, _, _ = m31.train_and_predict_clip(Xtr_h, Y_atac[tr], Xte_h, group_tr=sidx_all[tr], use_clip=True, seed=42 + fold_i)
        oof_preds["ZeroLeak_Hybrid_LOPOGF_ExprPCA + FullCLIP"][te] = yh_hyb

        # Ridge HVG within-10x
        oof_preds["GeneSpace_Ridge_HVG (Within-10x)"][te] = m31.train_and_predict_ridge(X_base_atac[tr], Y_atac[tr], X_base_atac[te])

    # Evaluate BOTH Metacell-level (n=220) AND Independent Sample-Timepoint Level (n=11)!
    st_ids = sorted(set(sidx_all))
    atac_rows = []
    n11_records = []
    for si in st_ids:
        m_s = (sidx_all == si)
        rec = {
            "state_idx": si, "patient_id": pats[m_s][0], "btki_day": int(days[m_s][0]),
            "true_ATAC_BCR_Open_Index": float(atac_open[m_s].mean()),
            "true_Cluster1_Close": float(Y_atac[m_s, 0].mean()),
            "true_Cluster2_Open": float(Y_atac[m_s, 1].mean()),
        }
        for mlbl, pred in oof_preds.items():
            v = pred[m_s] if pred.ndim == 1 else pred[m_s, -1]
            rec[mlbl] = float(v.mean())
        n11_records.append(rec)
    df_n11 = pd.DataFrame(n11_records)
    df_n11.to_csv(OUT_TAB / "p0_cll_atac_sample_level_n11.tsv", sep="\t", index=False)

    for mlbl, pred in oof_preds.items():
        y_idx_mc = pred if pred.ndim == 1 else pred[:, -1]
        r_mc, p_mc = stats.pearsonr(y_idx_mc, atac_open)
        rho_mc, _ = stats.spearmanr(y_idx_mc, atac_open)
        # Independent n=11 sample level!
        y_n11 = df_n11[mlbl].values
        t_n11 = df_n11["true_ATAC_BCR_Open_Index"].values
        r_11, p_11 = stats.pearsonr(y_n11, t_n11)
        rho_11, prho_11 = stats.spearmanr(y_n11, t_n11)
        # Patient directional concordance (d0 > d120+ for each of 4 patients)
        dir_ok = 0
        for p_id in uniq_pats:
            sub = df_n11[df_n11["patient_id"] == p_id].sort_values("btki_day")
            if len(sub) >= 2 and (sub[mlbl].iloc[0] > sub[mlbl].iloc[-1]):
                dir_ok += 1
        mean21 = np.nan
        r_c1 = np.nan; r_c2 = np.nan
        if pred.ndim == 2:
            mean21 = float(np.nanmean([stats.pearsonr(pred[:, j], Y_atac[:, j]).statistic for j in range(Y_atac.shape[1])]))
            r_c1 = float(stats.pearsonr(pred[:, 0], Y_atac[:, 0]).statistic)
            r_c2 = float(stats.pearsonr(pred[:, 1], Y_atac[:, 1]).statistic)
        atac_rows.append({
            "method": mlbl,
            "mc220_mean21_r": mean21,
            "mc220_r_open_index": float(r_mc), "mc220_rho_open_index": float(rho_mc),
            "mc220_r_cluster1": r_c1, "mc220_r_cluster2": r_c2,
            "sample_n11_r": float(r_11), "sample_n11_p": float(p_11),
            "sample_n11_rho": float(rho_11), "sample_n11_rho_p": float(prho_11),
            "patient_dir_concordance": f"{dir_ok}/{len(uniq_pats)}",
        })

    df_atac = pd.DataFrame(atac_rows)
    df_atac.to_csv(OUT_TAB / "p0_cll_atac_strict_lopo_zero_leakage.tsv", sep="\t", index=False)
    print("\n--- P0-1B Strict Zero-Leakage 4-Fold LOPO ATAC-seq (n=220 Metacells & n=11 Independent Samples) ---", flush=True)
    print(df_atac.round(4).to_string(index=False), flush=True)
    print(f"\nDONE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
