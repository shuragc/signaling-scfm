"""
CPU-Only Apple-to-Apple External Baseline Benchmark on:
  1) GSE152469_CITEseq (exact same 3,000 balanced purified CLL cells: M0 / M3 / M27 + ADT_CD69)
  2) GSE10846_DLBCL (n=350 ABC vs GCB DLBCL)
Evaluates Traditional Pathway/TF scores (KEGG_BCR, REACTOME_BCR, Curated Class2 Effectors, PROGENy_NFkB,
DoRothEA_BCR_CoreTF) + Gene-Space LASSO/ElasticNet (trained identically on multi-anchor CLL) for direct
head-to-head comparison against Phase 2 Deconfounded scFM LoRA models.
"""
import os
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.stats as stats
import anndata as ad
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = PROJECT_ROOT / "data" / "processed"
PRIOR_DIR = PROJECT_ROOT / "data" / "non_sequencing" / "priors_regulons_motifs"
WAREHOUSE = Path(os.environ.get("SIGNALING_SCFM_DATA_WAREHOUSE", str(Path(__file__).resolve().parents[1] / "data" / "external_warehouse")))
OUT_TAB = PROJECT_ROOT / "results" / "phase2_cll_lora" / "tables"
OUT_TAB.mkdir(parents=True, exist_ok=True)

BCR_POS_EFFECTORS = [
    "CCL3", "CCL4", "EGR1", "EGR2", "EGR3", "MYC", "CCND2", "BCL2A1",
    "IRF4", "CD83", "CD69", "ICAM1", "CD86", "NFKB2", "RELB", "BIRC3",
    "TRAF1", "MARCKS", "IL4I1", "JUNB", "FOSB", "FOS", "JUN", "IER2",
    "IER3", "NR4A1", "NR4A2", "NR4A3", "PIM2", "PIM3", "GADD45B", "BTG2",
]
CORE_TFS = ["NFKB1", "RELA", "REL", "RELB", "IRF4", "MYC", "EGR1", "NFATC1", "NFATC2", "JUN", "FOS"]


def parse_gmt(path: Path) -> dict:
    gs = {}
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            p = line.rstrip("\r\n").split("\t")
            if len(p) >= 3:
                gs[p[0]] = [g for g in p[2:] if g]
    return gs


def score_mean_z(X, var_names, genes):
    idx = [i for i, g in enumerate(var_names) if g in set(genes)]
    if not idx:
        return np.zeros(X.shape[0])
    sub = X[:, idx].toarray() if sp.issparse(X) else np.asarray(X[:, idx], dtype=np.float64)
    return sub.mean(axis=1)


def score_linear_weights(X, var_names, w_dict):
    v2i = {g: i for i, g in enumerate(var_names)}
    cols, ws = [], []
    for g, w in w_dict.items():
        if g in v2i:
            cols.append(v2i[g]); ws.append(w)
    if not cols:
        return np.zeros(X.shape[0])
    sub = X[:, cols].toarray() if sp.issparse(X) else np.asarray(X[:, cols], dtype=np.float64)
    w_arr = np.array(ws, dtype=np.float64)
    # Z-score per gene then weighted average (standard decoupleR ULM/WMEAN proxy)
    sub_z = (sub - sub.mean(axis=0)) / (sub.std(axis=0) + 1e-6)
    return (sub_z @ w_arr) / (np.abs(w_arr).sum() + 1e-6)


def resid_umi(sc_v, umi_v):
    lu = np.log1p(np.maximum(umi_v.astype(float), 0.0))
    M = np.column_stack([np.ones_like(lu), lu])
    b, _, _, _ = np.linalg.lstsq(M, sc_v.astype(float), rcond=None)
    return sc_v - M @ b


def main():
    # Load gene sets & priors
    kegg_gmt = parse_gmt(PRIOR_DIR / "c2.cp.kegg_legacy.v2024.1.Hs.symbols.gmt")
    react_gmt = parse_gmt(WAREHOUSE / "MSigDB_2025.1.Hs" / "非测序数据" / "c2.cp.reactome.v2025.1.Hs.symbols.gmt")
    prog_df = pd.read_csv(WAREHOUSE / "PROGENy" / "非测序数据" / "PROGENy_top500_weights.csv")
    p_col = "pathway" if "pathway" in prog_df.columns else prog_df.columns[1]
    g_col = "gene" if "gene" in prog_df.columns else prog_df.columns[0]
    w_col = "weight" if "weight" in prog_df.columns else prog_df.columns[2]
    nfkb_w = prog_df[prog_df[p_col] == "NFkB"].set_index(g_col)[w_col].to_dict()
    dor_df = pd.read_csv(PRIOR_DIR / "dorothea_human_decoupler.tsv", sep="\t")
    dor_sub = dor_df[dor_df["source"].isin(CORE_TFS)]
    dor_w = dor_sub.groupby("target")["weight"].mean().to_dict()

    # Load exact same 3,000 GSE152469 CITE-seq CLL cells
    ad152 = ad.read_h5ad(PROC_DIR / "GSE152469_cll_btki_citeseq.h5ad")
    ad152_c = ad152[ad152.obs["is_cll_cell"].values].copy()
    rng152 = np.random.default_rng(123)
    idx152 = []
    for tp, grp in ad152_c.obs.groupby("timepoint_group", observed=True):
        ix = grp.index.values
        if len(ix) > 1000:
            ix = rng152.choice(ix, size=1000, replace=False)
        idx152.extend(ix.tolist())
    ad152_s = ad152_c[idx152].copy()
    tp152 = ad152_s.obs["timepoint_group"].values
    umi152 = ad152_s.obs["total_counts"].values
    cd69_152 = np.log1p(ad152_s.obs["adt_CD69"].values)

    # Load GSE10846 DLBCL (n=350 ABC vs GCB)
    ad108 = ad.read_h5ad(PROC_DIR / "GSE10846_dlbcl_abc_gcb.h5ad")
    ad108_s = ad108[ad108.obs["is_abc_vs_gcb"].values].copy()
    y108 = ad108_s.obs["is_abc"].values.astype(int)

    # Also build Gene-Space Multi-Anchor LASSO & ElasticNet trained on exact same CLL multi-anchors
    ad21 = ad.read_h5ad(PROC_DIR / "GSE21029_cll_ln_bm_pb.h5ad")
    X21_df = pd.DataFrame(ad21.X, index=ad21.obs_names, columns=ad21.var_names)
    obs21 = ad21.obs.copy(); obs21["pc"] = obs21["patient_id"].astype(str) + "__" + obs21["compartment"].astype(str)
    X21_col = X21_df.groupby(obs21["pc"]).mean()
    m21_meta = obs21.groupby("pc")[["patient_id", "compartment"]].first().loc[X21_col.index]
    m21 = m21_meta["compartment"].isin(["LN", "PB"]).values
    X21_lnpb = X21_col.loc[m21]; y21 = (m21_meta.loc[m21, "compartment"].values == "LN").astype(int)

    ad39 = ad.read_h5ad(PROC_DIR / "GSE39411_cll_antiIgM_microarray.h5ad")
    ad39_c = ad39[ad39.obs["is_clean_cll_stim"].values].copy()
    ad11 = ad.read_h5ad(PROC_DIR / "GSE111014_cll_btki_scrna.h5ad")
    rng = np.random.default_rng(42)
    m11 = ad11.obs["is_cll_cell"].values & ad11.obs["timepoint_group"].isin(["d0_PreBTKi", "d120plus_SteadyBTKi"]).values
    sub11 = ad11[m11].copy()
    k11 = []
    for _, grp in sub11.obs.groupby(["patient_id", "timepoint_group"], observed=True):
        ix = grp.index.values
        if len(ix) > 600: ix = rng.choice(ix, size=600, replace=False)
        k11.extend(ix.tolist())
    cll11 = sub11[k11].copy(); y11 = (cll11.obs["timepoint_group"].values == "d0_PreBTKi").astype(int)

    common = sorted(set(X21_lnpb.columns) & set(ad39_c.var_names) & set(cll11.var_names) & set(ad152_s.var_names) & set(ad108_s.var_names))
    # Top 2000 HVG across GSE111014
    X11_c = cll11[:, common].X.toarray()
    hvg = np.argsort(-X11_c.var(axis=0))[:2000]
    genes_hvg = [common[i] for i in hvg]

    def z_mat(M):
        M = M.toarray() if sp.issparse(M) else np.asarray(M, dtype=np.float64)
        return (M - M.mean(axis=0)) / (M.std(axis=0) + 1e-6)

    X_tr_joint = np.vstack([
        z_mat(X21_lnpb[genes_hvg].values),
        z_mat(ad39_c[:, genes_hvg].X),
        z_mat(cll11[:, genes_hvg].X),
    ])
    y_tr_joint = np.concatenate([y21, ad39_c.obs["bcr_active"].values.astype(int), y11])
    # Equal cohort weight
    w_tr = np.concatenate([
        np.full(len(y21), 1.0 / len(y21)),
        np.full(ad39_c.n_obs, 1.0 / ad39_c.n_obs),
        np.full(len(y11), 1.0 / len(y11)),
    ])
    w_tr /= w_tr.mean()

    X152_z = z_mat(ad152_s[:, genes_hvg].X)
    X108_z = z_mat(ad108_s[:, genes_hvg].X)

    clf_lasso = LogisticRegression(l1_ratio=1.0, solver="saga", C=0.1, max_iter=300, random_state=42).fit(X_tr_joint, y_tr_joint, sample_weight=w_tr)
    clf_enet  = LogisticRegression(l1_ratio=0.5, solver="saga", C=0.1, max_iter=300, random_state=42).fit(X_tr_joint, y_tr_joint, sample_weight=w_tr)

    methods_152 = {
        "Pathway_KEGG_BCR": score_mean_z(ad152_s.X, ad152_s.var_names, kegg_gmt["KEGG_B_CELL_RECEPTOR_SIGNALING_PATHWAY"]),
        "Pathway_REACTOME_BCR": score_mean_z(ad152_s.X, ad152_s.var_names, react_gmt["REACTOME_SIGNALING_BY_THE_B_CELL_RECEPTOR_BCR"]),
        "Curated_Class2_Effectors": score_mean_z(ad152_s.X, ad152_s.var_names, BCR_POS_EFFECTORS),
        "PROGENy_NFkB": score_linear_weights(ad152_s.X, ad152_s.var_names, nfkb_w),
        "DoRothEA_BCR_CoreTF": score_linear_weights(ad152_s.X, ad152_s.var_names, dor_w),
        "MultiAnchor_LASSO": clf_lasso.decision_function(X152_z),
        "MultiAnchor_ElasticNet": clf_enet.decision_function(X152_z),
    }
    methods_108 = {
        "Pathway_KEGG_BCR": score_mean_z(ad108_s.X, ad108_s.var_names, kegg_gmt["KEGG_B_CELL_RECEPTOR_SIGNALING_PATHWAY"]),
        "Pathway_REACTOME_BCR": score_mean_z(ad108_s.X, ad108_s.var_names, react_gmt["REACTOME_SIGNALING_BY_THE_B_CELL_RECEPTOR_BCR"]),
        "Curated_Class2_Effectors": score_mean_z(ad108_s.X, ad108_s.var_names, BCR_POS_EFFECTORS),
        "PROGENy_NFkB": score_linear_weights(ad108_s.X, ad108_s.var_names, nfkb_w),
        "DoRothEA_BCR_CoreTF": score_linear_weights(ad108_s.X, ad108_s.var_names, dor_w),
        "MultiAnchor_LASSO": clf_lasso.decision_function(X108_z),
        "MultiAnchor_ElasticNet": clf_enet.decision_function(X108_z),
    }

    rows = []
    m03 = np.isin(tp152, ["M0_PreBTKi", "M3_SteadyBTKi"])
    y03 = (tp152[m03] == "M0_PreBTKi").astype(int)
    m273 = np.isin(tp152, ["M27_RelapseBTKi", "M3_SteadyBTKi"])
    y273 = (tp152[m273] == "M27_RelapseBTKi").astype(int)

    for mname, sc152 in methods_152.items():
        sc108 = methods_108[mname]
        rows.append({
            "method": mname,
            "GSE152469_M0vsM3_Raw_AUROC": float(roc_auc_score(y03, sc152[m03])),
            "GSE152469_M0vsM3_UMI_Ctrl_AUROC": float(roc_auc_score(y03, resid_umi(sc152[m03], umi152[m03]))),
            "GSE152469_rho_UMI": float(stats.spearmanr(sc152, umi152).statistic),
            "GSE152469_within_cond_abs_rho_UMI": float(np.mean([abs(stats.spearmanr(sc152[tp152==t], umi152[tp152==t]).statistic) for t in ["M0_PreBTKi","M3_SteadyBTKi","M27_RelapseBTKi"]])),
            "GSE152469_r_ADT_CD69": float(stats.spearmanr(sc152, cd69_152).statistic),
            "GSE152469_Rebound_M27vsM3_AUROC": float(roc_auc_score(y273, sc152[m273])),
            "GSE10846_DLBCL_ABCvsGCB_AUROC": float(roc_auc_score(y108, sc108)),
        })
    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT_TAB / "phase2_external_traditional_baselines.tsv", sep="\t", index=False)
    print("=== EXTERNAL BLIND BASELINES (GSE152469 CITE-seq & GSE10846 DLBCL) ===")
    print(df_out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
