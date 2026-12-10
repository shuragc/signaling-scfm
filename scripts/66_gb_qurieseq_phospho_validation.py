"""
Genome Biology Revision — Direct Single-Cell Intracellular Phosphoproteomics Validation
Dataset: GSE162461 QuRIE-seq (Rivello et al., Cell Reports Methods 2021, 1:100070)
  - 7,447 QC-filtered paired human BJAB B cells (RNA UMI >= 200, Protein UMI >= 100)
    with simultaneous 25,463-gene scRNA-seq + 80 DNA-barcoded intracellular (phospho)protein antibodies
    across 8 conditions: 0, 2, 4, 6, 60, 180 min anti-Ig +/- ibrutinib (6m+Ibru, 180m+Ibru).
  - STRICTLY ZERO-SHOT (never seen in Phase 1, Phase 2, or Phase 3!)

Evaluates:
  1. Empirical sub-10-minute biophysical kinetic lag (6 min proximal phospho AUROC ~0.985 vs RNA ~0.50).
  2. Depth-matched 180-min ibrutinib blockade (180m aIg vs 180m+Ibru): Signaling-scFM vs Fair 5-Anchor
     ElasticNet, PROGENy NFkB, KEGG BCR, and directly measured Oracle p-S6.
  3. Direct RNA-only vs measured intracellular phospho correlations (single-cell & k=25 metacells).
  4. All 15 exact overlapping CCLE RPPA <-> QuRIE-seq phospho-sites (honest steady-state vs acute boundary).

Outputs:
  results/gb_rigor/tables/rev_qurieseq_temporal_kinetics.tsv
  results/gb_rigor/tables/rev_qurieseq_bcr_and_ibrutinib_auroc.tsv
  results/gb_rigor/tables/rev_qurieseq_singlecell_phospho_correlations.tsv
  results/gb_rigor/tables/rev_qurieseq_matched_phosphosite_clip_vs_mrna.tsv
"""
import importlib.util
import time
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import scipy.stats as stats
import torch
import torch.nn as nn
import anndata as ad
from sklearn.metrics import roc_auc_score
from transformers import BertModel
from peft import PeftModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "cll" / "GSE162461" / "extracted"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
P3_DATA = PROC_DIR / "phase3_crossmodal"
CKPT_CLIP = PROJECT_ROOT / "checkpoints" / "phase3_clip"
OUT_TAB = PROJECT_ROOT / "results" / "gb_rigor" / "tables"
OUT_TAB.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

CONDITIONS = [
    ("0min_aIg",       0,   0, "GSM4952447_1amRNA.counts.tsv.gz",  "GSM4952455_1aprot_sc.counts.fullytrim.m1.n1.l8.e75.FraMod.matrix.gz"),
    ("2min_aIg",       2,   0, "GSM4952448_3amrna.counts.tsv.gz",  "GSM4952456_3aprot_sc.counts.fullytrim.m1.n1.l8.e75.FraMod.matrix.gz"),
    ("4min_aIg",       4,   0, "GSM4952449_4amrna.counts.tsv.gz",  "GSM4952457_4aprot_sc.counts.fullytrim.m1.n1.l8.e75.FraMod.matrix.gz"),
    ("6min_aIg",       6,   0, "GSM4952450_5amrna.counts.tsv.gz",  "GSM4952458_5aprot_sc.counts.fullytrim.m1.n1.l8.e75.FraMod.matrix.gz"),
    ("6min_aIg_Ibru",  6,   1, "GSM4952451_6amrna.counts.tsv.gz",  "GSM4952459_6aprot_sc.counts.fullytrim.m1.n1.l8.e75.FraMod.matrix.gz"),
    ("60min_aIg",      60,  0, "GSM4952452_10amrna.counts.tsv.gz", "GSM4952460_10aprot_sc.counts.fullytrim.m1.n1.l8.e75.FraMod.matrix.gz"),
    ("180min_aIg",     180, 0, "GSM4952453_11amrna.counts.tsv.gz", "GSM4952461_11aprot_sc.counts.fullytrim.m1.n1.l8.e75.FraMod.matrix.gz"),
    ("180min_aIg_Ibru",180, 1, "GSM4952454_12amrna.counts.tsv.gz", "GSM4952462_12aprot_sc.counts.fullytrim.m1.n1.l8.e75.FraMod.matrix.gz"),
]

MATCHED_15_SITES = [
    ("S6_pS235_S236",           "p-S6",         "RPS6"),
    ("S6_pS240_S244",           "p-S6",         "RPS6"),
    ("Akt_pS473",               "p-Akt",        "AKT1/AKT2"),
    ("Akt_pT308",               "p-Akt",        "AKT1/AKT2"),
    ("MAPK_pT202_Y204",         "p-Erk1/2",     "MAPK1/MAPK3"),
    ("NF-kB-p65_pS536_Caution", "p-p65",        "RELA"),
    ("c-Jun_pS73",              "p-c-Jun",      "JUN"),
    ("Src_pY416_Caution",       "p-Src",        "SRC"),
    ("SHP-2_pY542_Caution",     "p-SHP-2",      "PTPN11"),
    ("mTOR_pS2448_Caution",     "p-TOR",        "MTOR"),
    ("Rb_pS807_S811",           "p-Rb",         "RB1"),
    ("AMPK_pT172",              "p-AMPK-a1/2",  "PRKAA1/PRKAA2"),
    ("p38_pT180_Y182",          "p-p38",        "MAPK14"),
    ("JNK_pT183_Y185",          "p-JNK",        "MAPK8/MAPK9"),
    ("STAT3_pY705",             "p-STAT3",      "STAT3"),
]


def import_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def resid_umi(scores, umi):
    lu = np.log1p(np.maximum(np.asarray(umi, dtype=np.float64), 0.0))
    M = np.column_stack([np.ones_like(lu), lu])
    b, _, _, _ = np.linalg.lstsq(M, np.asarray(scores, dtype=np.float64), rcond=None)
    return np.asarray(scores, dtype=np.float64) - M @ b


def clr_rows(X):
    """Centered log-ratio (CLR) normalization per cell across all 80 antibodies."""
    lp = np.log1p(np.maximum(np.asarray(X, dtype=np.float64), 0.0))
    return (lp - lp.mean(axis=1, keepdims=True)).astype(np.float32)


def z_mean_cols(df_in, cols):
    sub = df_in[cols].values.astype(np.float64)
    return ((sub - sub.mean(0)) / (sub.std(0) + 1e-8)).mean(1).astype(np.float32)


def load_qurieseq_paired():
    """Load and QC-filter all 8 GSE162461 paired scRNA-seq + 80-antibody intracellular protein matrices."""
    rna_dfs, prot_dfs, meta_rows = [], [], []
    common_genes = None
    for cond, mins, is_ib, mf, pf in CONDITIONS:
        dm = pd.read_csv(RAW_DIR / mf, sep="\t", index_col=0)
        dp = pd.read_csv(RAW_DIR / pf, sep="\t", index_col=0).T
        dp.index = dp.index.astype(str).str.extract(r"(bc[A-Z0-9]+)")[0].values
        shared = dm.index.intersection(dp.index)
        dm = dm.loc[shared]
        dp = dp.loc[shared]
        ru = dm.sum(axis=1).values.astype(np.float64)
        pu = dp.sum(axis=1).values.astype(np.float64)
        ok = (ru >= 200) & (pu >= 100)
        dm = dm.loc[ok]
        dp = dp.loc[ok]
        common_genes = dm.columns if common_genes is None else common_genes.intersection(dm.columns)
        rna_dfs.append(dm)
        prot_dfs.append(dp)
        for bc, r_u, p_u in zip(dm.index.astype(str), ru[ok], pu[ok]):
            meta_rows.append({"cell_id": f"{cond}_{bc}", "condition": cond, "minutes": mins, "is_ibru": is_ib,
                              "rna_umi": float(r_u), "prot_umi": float(p_u)})
        print(f"  {cond:16s} | n={len(dm):4d} | med_rna={np.median(ru[ok]):6.1f} | med_prot={np.median(pu[ok]):6.1f}", flush=True)

    genes = list(common_genes)
    X_rna = np.vstack([d[genes].values.astype(np.float32) for d in rna_dfs])
    ab_cols = list(prot_dfs[0].columns)
    X_prot = np.vstack([d[ab_cols].values.astype(np.float32) for d in prot_dfs])
    meta = pd.DataFrame(meta_rows)
    return X_rna, genes, X_prot, ab_cols, meta


def make_condition_metacells(cond_arr, mat_dict, k=25, seed=42):
    """Build non-overlapping k-cell random metacells strictly within each condition."""
    rng = np.random.default_rng(seed)
    out = {name: [] for name in mat_dict}
    for cond in pd.unique(cond_arr):
        ix = np.where(cond_arr == cond)[0]
        perm = rng.permutation(ix)
        n_mc = len(perm) // k
        for m in range(n_mc):
            sl = perm[m * k:(m + 1) * k]
            for name, arr in mat_dict.items():
                out[name].append(float(np.mean(arr[sl])))
    return {name: np.asarray(vals, dtype=np.float64) for name, vals in out.items()}


def main():
    t0 = time.time()
    print(f"=== Genome Biology Revision: GSE162461 QuRIE-seq Direct Single-Cell Phospho Validation ({DEVICE}) ===", flush=True)
    gf21 = import_mod("gf21", PROJECT_ROOT / "scripts" / "21_phase2_geneformer_v2_deconfounded_lora.py")
    m20 = import_mod("m20", PROJECT_ROOT / "scripts" / "20_standardize_cll_phase2_anchors.py")
    m30 = import_mod("m30", PROJECT_ROOT / "scripts" / "30_prepare_phase3_paired_modalities.py")
    m31 = import_mod("m31", PROJECT_ROOT / "scripts" / "31_phase3_crossmodal_clip_alignment.py")
    m32 = import_mod("m32", PROJECT_ROOT / "scripts" / "32_phase3_crossplatform_zeroshot_test.py")
    m40 = import_mod("m40", PROJECT_ROOT / "scripts" / "40_phase4_cll_prognosis_and_multicohort_dlbcl.py")
    m63 = import_mod("m63", PROJECT_ROOT / "scripts" / "63_gb_p0p1_unified_ablation_and_stats.py")
    gsu = import_mod("gsu", PROJECT_ROOT / "scripts" / "gb_stats_utils.py")

    X_rna, genes, X_prot, ab_cols, meta = load_qurieseq_paired()
    X_clr = pd.DataFrame(clr_rows(X_prot), columns=ab_cols)

    # Measured intracellular phospho & effector composite targets
    prox_cols = ["p-Syk", "p-Btk", "p-PLC-y2", "p-PLC-y2Y759", "p-BLNK", "p-CD79a"]
    down_cols = ["p-Erk1/2", "p-Akt", "p-S6", "p-p65", "p-IKKa/b", "p-c-Jun"]
    core4_cols = ["p-S6", "p-Akt", "p-Erk1/2", "p-p65"]
    eff_cols = ["CCL3/4", "IRF4", "c-Myc", "CD86", "CD80"]

    meas = {
        "Meas_Proximal_BCR_Phospho": z_mean_cols(X_clr, prox_cols),
        "Meas_Downstream_BCR_Phospho": z_mean_cols(X_clr, down_cols),
        "Meas_Core4_RPPA_Overlap": z_mean_cols(X_clr, core4_cols),
        "Meas_Downstream_Effector_Prot": z_mean_cols(X_clr, eff_cols),
    }
    for ab in ["p-Syk", "p-Btk", "p-PLC-y2", "p-Erk1/2", "p-Akt", "p-S6", "p-p65", "p-IKKa/b", "p-c-Jun", "CCL3/4", "IRF4", "c-Myc", "CD86"]:
        meas[f"CLR_{ab}"] = X_clr[ab].values.astype(np.float32)
    for ph, tot in [("p-S6", "S6"), ("p-Akt", "Akt"), ("p-Erk1/2", "Erk1/2"), ("p-p65", "p65")]:
        meas[f"Ratio_{ph}"] = (X_clr[ph].values - X_clr[tot].values).astype(np.float32)

    # Phase 2 GF-V2 Zero-Shot Embeddings (load cached NPZ if present, else compute on GPU)
    cache_p = PROC_DIR / "qurieseq_gse162461_gf_p2_cache.npz"
    if cache_p.exists():
        print(f"Loading cached QuRIE-seq Phase 2 embeddings from {cache_p}...", flush=True)
        cc = np.load(cache_p, allow_pickle=True)
        emb_p2, z_p2, bcr_p2, br_p2, bcr_fix256, seq_len = cc["emb_p2"], cc["z_p2"], cc["bcr_p2"], cc["br_p2"], cc["bcr_fix256"], cc["seq_len"]
    else:
        gf_dicts = gf21.load_geneformer_dicts()
        tok_dict, med_dict, name2ens, ens_map = gf_dicts
        map_g = gf21.resolve_ensembl_ids(genes, None, tok_dict, med_dict, name2ens, ens_map)
        seqs_1024 = gf21.tokenize_rank_value(X_rna, [x[0] for x in map_g], [x[1] for x in map_g], [x[2] for x in map_g], max_len=1024)
        seqs_256 = [s[:256] for s in seqs_1024]
        seq_len = np.array([len(s) for s in seqs_1024], dtype=np.int64)

        p2_dir = PROJECT_ROOT / "checkpoints" / "phase2_cll_lora" / "geneformer_v2_cond_deconf"
        base_gf = BertModel.from_pretrained(str(gf21.GF_DIR), output_hidden_states=True)
        gf_p2 = PeftModel.from_pretrained(base_gf, str(p2_dir / "lora_adapter")).merge_and_unload().to(device=DEVICE, dtype=torch.bfloat16)
        gf_p2.eval()
        h_sd = torch.load(p2_dir / "task_heads.pt", map_location=DEVICE, weights_only=False)
        proj = nn.Sequential(nn.LayerNorm(768), nn.Dropout(0.15), nn.Linear(768, 128), nn.GELU(), nn.LayerNorm(128)).to(DEVICE)
        bcr_h = nn.Linear(128, 1).to(DEVICE)
        br_h = nn.Linear(128, 2).to(DEVICE)
        proj.load_state_dict(h_sd["proj"]); bcr_h.load_state_dict(h_sd["bcr_head"]); br_h.load_state_dict(h_sd["branch_head"])
        proj.eval(); bcr_h.eval(); br_h.eval()

        emb_p2, z_p2, bcr_p2, br_p2 = m30.extract_gf_embeddings(gf_p2, (proj, bcr_h, br_h), seqs_1024, batch_size=32)
        _, _, bcr_fix256, _ = m30.extract_gf_embeddings(gf_p2, (proj, bcr_h, br_h), seqs_256, batch_size=64)
        del gf_p2, base_gf; torch.cuda.empty_cache()
        np.savez_compressed(cache_p, emb_p2=emb_p2, z_p2=z_p2, bcr_p2=bcr_p2, br_p2=br_p2, bcr_fix256=bcr_fix256, seq_len=seq_len)

    # Phase 3 Frozen Bulk CCLE Heme155 RPPA CLIP Zero-Shot Predictions
    ck = torch.load(CKPT_CLIP / "ccle_heme_rppa_phospho_clip_gf_p2.pt", map_location="cpu", weights_only=False)
    sig_names = np.asarray(ck["sig_names"], dtype=str)
    sc_x_mu = np.asarray(ck["sc_x_mean"], dtype=np.float32)
    sc_x_sd = np.maximum(np.asarray(ck["sc_x_scale"], dtype=np.float32), 1e-6)
    sc_y_mu = np.asarray(ck["sc_y_mean"], dtype=np.float32)
    sc_y_sd = np.asarray(ck["sc_y_scale"], dtype=np.float32)
    clip_mdl = m31.CrossModalCLIPTower(ck["d_rna"], ck["d_sig"], hidden_dim=128, clip_dim=64).to(DEVICE)
    clip_mdl.load_state_dict(ck["state_dict"])
    clip_mdl.eval()
    X_cat = np.hstack([emb_p2, z_p2]).astype(np.float32)
    Xs = np.clip((X_cat - sc_x_mu) / sc_x_sd, -8.0, 8.0).astype(np.float32)
    yh_list = []
    with torch.no_grad():
        for s0 in range(0, len(Xs), 512):
            _, yh = clip_mdl.forward_rna(torch.from_numpy(Xs[s0:s0 + 512]).to(DEVICE))
            yh_list.append(yh.cpu().numpy())
    yh_clip = np.vstack(yh_list) * sc_y_sd + sc_y_mu

    # Log1p-CP10k RNA matrix for Ridge, ElasticNet, PROGENy, KEGG
    lib = np.maximum(X_rna.sum(axis=1, keepdims=True), 1.0)
    X_log = np.log1p(X_rna / lib * 10000.0).astype(np.float32)

    ccle = np.load(P3_DATA / "ccle_rppa_paired.npz", allow_pickle=True)
    ab_ccle = ccle["ab_names"].astype(str)
    key_total = {"Syk", "Lck", "STAT5-alpha", "PI3K-p85", "Src", "Akt", "mTOR", "ERK2_Caution", "NF-kB-p65_pS536_Caution"}
    sel_mask = ccle["ab_is_phospho"] | np.isin(ab_ccle, list(key_total))
    Xtr_h, Ytr_h, bg = m32.fit_ccle_gene_ridge(ccle, sel_mask, use_heme_only=True)
    g2i = {g: i for i, g in enumerate(genes)}
    sh_g = [g for g in bg.astype(str) if g in g2i]
    X_sh = X_log[:, [g2i[g] for g in sh_g]]
    yh_rdir, yh_rdz, _ = m32.predict_ridge_crossplatform(Xtr_h, Ytr_h, bg, X_sh, np.array(sh_g))

    val4_cols = ["Akt_pS473", "Akt_pT308", "p70S6K_pT389", "S6_pS235_S236"]
    core5_cols = val4_cols + ["NF-kB-p65_pS536_Caution"]

    def mk_ax(mat, names, cols):
        ix = [int(np.where(names == c)[0][0]) for c in cols]
        sub = mat[:, ix]
        return ((sub - sub.mean(0)) / (sub.std(0) + 1e-6)).mean(1)

    # Fair 5-Anchor ElasticNet + Traditional Scorers
    ad21_g = set(ad.read_h5ad(PROC_DIR / "GSE21029_cll_ln_bm_pb.h5ad").var_names.astype(str))
    keep_g = [g for g in genes if g in ad21_g]
    X_en = X_log[:, [g2i[g] for g in keep_g]]
    _, _, en_ext, _, _, _ = m63.build_5anchor_gene_space_data(m20, {"QuRIE": {"genes": keep_g, "X_log": X_en}})
    en_score = en_ext["QuRIE"]
    trad = m40.score_traditional_bulk(X_log, genes, m40.load_progeny_nfkb(), m40.load_collectri_nfkb())

    rna_scores = {
        "Signaling_scFM_BCR": bcr_p2,
        "Signaling_scFM_BTK_NFkB": br_p2[:, 0],
        "Signaling_scFM_PI3K_AKT": br_p2[:, 1],
        "Signaling_scFM_FixedLen256": bcr_fix256,
        "Phase3_CLIP_Val4_Phospho": mk_ax(yh_clip, sig_names, val4_cols),
        "Phase3_CLIP_Core5_Phospho": mk_ax(yh_clip, sig_names, core5_cols),
        "Ridge_Heme155_Direct_Val4": mk_ax(yh_rdir, sig_names, val4_cols),
        "Ridge_Heme155_Direct_Core5": mk_ax(yh_rdir, sig_names, core5_cols),
        "Ridge_Heme155_DomainZ_Val4": mk_ax(yh_rdz, sig_names, val4_cols),
        "Ridge_Heme155_DomainZ_Core5": mk_ax(yh_rdz, sig_names, core5_cols),
        "Fair_5Anchor_ElasticNet": en_score,
        "PROGENy_NFkB": trad["PROGENy_NFkB"],
        "KEGG_BCR_Mean": trad["KEGG_BCR_Mean"],
        "BCR_Effector32_Mean": trad["BCR_Effector32_Mean"],
    }

    # --- TABLE 1: Temporal Kinetics Across All 8 Conditions ---
    kin_rows = []
    for cond, mins, is_ib, _, _ in CONDITIONS:
        m = (meta["condition"].values == cond)
        rec = {
            "condition": cond, "minutes": mins, "is_ibru": is_ib, "n_cells": int(m.sum()),
            "med_rna_umi": float(np.median(meta.loc[m, "rna_umi"])),
            "med_prot_umi": float(np.median(meta.loc[m, "prot_umi"])),
        }
        for k in ["Meas_Proximal_BCR_Phospho", "Meas_Downstream_BCR_Phospho", "Meas_Core4_RPPA_Overlap", "Meas_Downstream_Effector_Prot",
                  "CLR_p-Syk", "CLR_p-Btk", "CLR_p-PLC-y2", "CLR_p-Erk1/2", "CLR_p-Akt", "CLR_p-S6", "CLR_p-p65", "CLR_p-c-Jun",
                  "CLR_CCL3/4", "CLR_IRF4", "CLR_c-Myc", "CLR_CD86", "Ratio_p-S6", "Ratio_p-Akt", "Ratio_p-Erk1/2", "Ratio_p-p65"]:
            rec[k] = float(np.mean(meas[k][m]))
        for k in ["Signaling_scFM_BCR", "Signaling_scFM_BTK_NFkB", "Signaling_scFM_PI3K_AKT", "Signaling_scFM_FixedLen256",
                  "Phase3_CLIP_Val4_Phospho", "Phase3_CLIP_Core5_Phospho", "Fair_5Anchor_ElasticNet", "PROGENy_NFkB", "KEGG_BCR_Mean"]:
            rec[f"RNA_{k}"] = float(np.mean(rna_scores[k][m]))
        kin_rows.append(rec)
    pd.DataFrame(kin_rows).to_csv(OUT_TAB / "rev_qurieseq_temporal_kinetics.tsv", sep="\t", index=False)

    # --- TABLE 2: BCR Activation & Ibrutinib Blockade AUROC + DeLong Tests ---
    contrasts = [
        ("180min_aIg_vs_0min_aIg",       "180min_aIg", "0min_aIg"),
        ("180min_aIg_vs_180min_Ibru",    "180min_aIg", "180min_aIg_Ibru"),
        ("60min_aIg_vs_0min_aIg",        "60min_aIg",  "0min_aIg"),
        ("6min_aIg_vs_0min_aIg_Early",   "6min_aIg",   "0min_aIg"),
        ("6min_aIg_vs_6min_Ibru_Early",  "6min_aIg",   "6min_aIg_Ibru"),
    ]
    eval_methods = [
        ("Oracle_Meas_Downstream_Phospho", meas["Meas_Downstream_BCR_Phospho"], True),
        ("Oracle_Meas_Proximal_Phospho",   meas["Meas_Proximal_BCR_Phospho"],   True),
        ("Oracle_Meas_p-S6_CLR",           meas["CLR_p-S6"],                    True),
        ("Oracle_Meas_p-Erk1/2_CLR",       meas["CLR_p-Erk1/2"],                True),
        ("Oracle_Meas_Effector_Prot",      meas["Meas_Downstream_Effector_Prot"], True),
    ] + [(k, v, False) for k, v in rna_scores.items()]

    auc_rows = []
    cond_v = meta["condition"].values
    umi_v = meta["rna_umi"].values
    for cname, pos_c, neg_c in contrasts:
        m = (cond_v == pos_c) | (cond_v == neg_c)
        y = (cond_v[m] == pos_c).astype(int)
        u = umi_v[m]
        ref_u = resid_umi(rna_scores["Signaling_scFM_BCR"][m], u)
        for mname, sc, is_orc in eval_methods:
            s_m = sc[m]
            s_u = resid_umi(s_m, u)
            au_r = float(roc_auc_score(y, s_m))
            au_u = float(roc_auc_score(y, s_u))
            rho_u = float(stats.spearmanr(s_m, u).statistic)
            if is_orc or mname == "Signaling_scFM_BCR":
                diff, pv = np.nan, np.nan
            else:
                dl = gsu.delong_paired_test(y, ref_u, s_u)
                diff, pv = float(dl["diff"]), float(dl["p_delong"])
            auc_rows.append({
                "contrast": cname, "method": mname, "n_pos": int(y.sum()), "n_neg": int((1 - y).sum()),
                "auroc_raw": au_r, "auroc_umi_ctrl": au_u, "spearman_umi": rho_u,
                "delta_vs_scFM_umi": diff, "delong_p_vs_scFM": pv,
            })
    pd.DataFrame(auc_rows).to_csv(OUT_TAB / "rev_qurieseq_bcr_and_ibrutinib_auroc.tsv", sep="\t", index=False)

    # --- TABLE 3: Direct RNA-Only vs Measured Intracellular Phospho Correlations ---
    subsets = [
        ("Propagated_0m_60m_180m_Ibru", ["0min_aIg", "60min_aIg", "180min_aIg", "180min_aIg_Ibru"]),
        ("Ibrutinib_180m_vs_180mIbru",  ["180min_aIg", "180min_aIg_Ibru"]),
        ("All_8_Conditions",            [c[0] for c in CONDITIONS]),
    ]
    cor_targets = [
        "Meas_Downstream_BCR_Phospho", "Meas_Core4_RPPA_Overlap", "Meas_Downstream_Effector_Prot",
        "CLR_p-S6", "CLR_p-Akt", "CLR_p-Erk1/2", "CLR_p-p65", "CLR_p-c-Jun", "CLR_p-IKKa/b",
        "Ratio_p-S6", "Ratio_p-Akt", "Ratio_p-Erk1/2", "Ratio_p-p65",
        "CLR_CCL3/4", "CLR_IRF4", "CLR_c-Myc", "CLR_CD86",
    ]
    cor_methods = [
        "Signaling_scFM_BCR", "Signaling_scFM_FixedLen256",
        "Phase3_CLIP_Val4_Phospho", "Phase3_CLIP_Core5_Phospho",
        "Ridge_Heme155_Direct_Core5", "Ridge_Heme155_DomainZ_Core5",
        "Fair_5Anchor_ElasticNet", "PROGENy_NFkB", "KEGG_BCR_Mean",
    ]
    cor_rows = []
    for sname, clist in subsets:
        m = np.isin(cond_v, clist)
        sub_dict = {t: meas[t][m] for t in cor_targets}
        for rm in cor_methods:
            sub_dict[f"M__{rm}"] = rna_scores[rm][m]
        mc = make_condition_metacells(cond_v[m], sub_dict, k=25, seed=42)
        n_mc = len(mc[cor_targets[0]])
        u_sub = umi_v[m]
        for t in cor_targets:
            tv = meas[t][m]
            for rm in cor_methods:
                rv = rna_scores[rm][m]
                rv_u = resid_umi(rv, u_sub)
                sr_raw = stats.spearmanr(rv, tv)
                sr_umi = stats.spearmanr(rv_u, tv)
                pr_mc = stats.pearsonr(mc[f"M__{rm}"], mc[t])
                sr_mc = stats.spearmanr(mc[f"M__{rm}"], mc[t])
                cor_rows.append({
                    "subset": sname, "n_cells": int(m.sum()), "n_metacells": int(n_mc),
                    "measured_target": t, "rna_method": rm,
                    "sc_spearman_raw": float(sr_raw.statistic), "sc_p_raw": float(sr_raw.pvalue),
                    "sc_spearman_umi_ctrl": float(sr_umi.statistic), "sc_p_umi_ctrl": float(sr_umi.pvalue),
                    "mc_pearson_r": float(pr_mc.statistic), "mc_spearman_rho": float(sr_mc.statistic), "mc_p": float(pr_mc.pvalue),
                })
    pd.DataFrame(cor_rows).to_csv(OUT_TAB / "rev_qurieseq_singlecell_phospho_correlations.tsv", sep="\t", index=False)

    # --- TABLE 4: All 15 Exact Overlapping CCLE RPPA <-> QuRIE-seq Phospho-Sites ---
    m_prop = np.isin(cond_v, ["0min_aIg", "60min_aIg", "180min_aIg", "180min_aIg_Ibru"])
    m_180 = np.isin(cond_v, ["180min_aIg", "180min_aIg_Ibru"])
    y_180 = (cond_v[m_180] == "180min_aIg").astype(int)
    site_rows = []
    for rppa_s, qr_ab, enc_g in MATCHED_15_SITES:
        j_rppa = int(np.where(sig_names == rppa_s)[0][0])
        y_meas = X_clr[qr_ab].values
        g_parts = [g for g in enc_g.split("/") if g in g2i]
        m_rna = X_log[:, [g2i[g] for g in g_parts]].mean(axis=1) if g_parts else np.zeros(len(X_log))
        c_p = yh_clip[:, j_rppa]
        rd_p = yh_rdir[:, j_rppa]
        rz_p = yh_rdz[:, j_rppa]
        mc_s = make_condition_metacells(cond_v[m_prop], {"y": y_meas[m_prop], "c": c_p[m_prop], "m": m_rna[m_prop], "rd": rd_p[m_prop], "rz": rz_p[m_prop]}, k=25, seed=42)
        has_var = np.std(m_rna[m_prop]) > 1e-8
        site_rows.append({
            "rppa_site": rppa_s, "qurieseq_ab": qr_ab, "encoding_mRNA": enc_g,
            "oracle_meas_ibru_auroc": float(roc_auc_score(y_180, y_meas[m_180])),
            "clip_sc_rho": float(stats.spearmanr(c_p[m_prop], y_meas[m_prop]).statistic),
            "mrna_sc_rho": float(stats.spearmanr(m_rna[m_prop], y_meas[m_prop]).statistic) if has_var else np.nan,
            "ridge_dir_sc_rho": float(stats.spearmanr(rd_p[m_prop], y_meas[m_prop]).statistic),
            "ridge_dz_sc_rho": float(stats.spearmanr(rz_p[m_prop], y_meas[m_prop]).statistic),
            "clip_mc_r": float(stats.pearsonr(mc_s["c"], mc_s["y"]).statistic),
            "mrna_mc_r": float(stats.pearsonr(mc_s["m"], mc_s["y"]).statistic) if np.std(mc_s["m"]) > 1e-8 else np.nan,
            "ridge_dir_mc_r": float(stats.pearsonr(mc_s["rd"], mc_s["y"]).statistic),
            "ridge_dz_mc_r": float(stats.pearsonr(mc_s["rz"], mc_s["y"]).statistic),
            "clip_ibru_auroc": float(roc_auc_score(y_180, c_p[m_180])),
            "mrna_ibru_auroc": float(roc_auc_score(y_180, m_rna[m_180])),
            "ridge_dir_ibru_auroc": float(roc_auc_score(y_180, rd_p[m_180])),
            "ridge_dz_ibru_auroc": float(roc_auc_score(y_180, rz_p[m_180])),
        })
    df_s = pd.DataFrame(site_rows)
    df_s.to_csv(OUT_TAB / "rev_qurieseq_matched_phosphosite_clip_vs_mrna.tsv", sep="\t", index=False)
    print("\n15-Site CCLE CLIP vs QuRIE-seq Summary:", flush=True)
    print(df_s[["rppa_site", "qurieseq_ab", "clip_mc_r", "mrna_mc_r", "ridge_dir_mc_r"]].round(3).to_string(index=False), flush=True)
    print(f"\nDONE GSE162461 QuRIE-seq validation in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
