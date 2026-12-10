"""
Phase 1 Benchmark & Bias Diagnostic on Clean CLL Causal Anchors:
  - Anchor 1: GSE21029 (Paired CLL Lymph Node [BCR High] vs Peripheral Blood [BCR Low])
  - Anchor 2: GSE111014 (Isolated CLL scRNA-seq Day 0 Pre-BTKi [BCR High] vs Day 120+ Steady BTKi [BCR Low])

Runs:
  1. Patient-aware Differential Expression on both anchors (Active - Inactive convention)
  2. ORA (Fisher exact test) & Preranked GSEA across canonical BCR/NFkB/PI3K/MYC sets
  3. Sample- & Single-Cell-level scoring: ssGSEA, AUCell, PROGENy (verify BCR absence!),
     CollecTRI/DoRothEA TF activity, LASSO & ElasticNet (patient-isolated CV + cross-context transfer)
  4. Three-Class Gene Behavior Deconstruction:
     Pathway Membership vs Positive Effectors vs Negative Feedback Inhibitors
  5. Confounder leakage profiling (UMI depth, Cell Cycle S/G2M, CXCR4/CD5 egress, Patient ID R^2)
  6. Publication-quality multi-panel diagnostic figure (Figure 1 pilot) + full quantitative tables
"""
import os
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import scipy.stats as stats
import scipy.sparse as sp
import anndata as ad
import gseapy as gp
import decoupler as dc
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneGroupOut
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WAREHOUSE = Path(os.environ.get("SIGNALING_SCFM_DATA_WAREHOUSE", str(Path(__file__).resolve().parents[1] / "data" / "external_warehouse")))
PROC_DIR = PROJECT_ROOT / "data" / "processed"
PRIOR_DIR = PROJECT_ROOT / "data" / "non_sequencing" / "priors_regulons_motifs"
OUT_TAB = PROJECT_ROOT / "results" / "phase1_cll_pilot" / "tables"
OUT_FIG = PROJECT_ROOT / "results" / "phase1_cll_pilot" / "figures"
OUT_TAB.mkdir(parents=True, exist_ok=True)
OUT_FIG.mkdir(parents=True, exist_ok=True)


# ==================== CURATED MUTUALLY-EXCLUSIVE 3-CLASS GENE SETS ====================
THREE_CLASS_GENES = {
    "Class1_Membership": [
        "CD79A", "CD79B", "SYK", "LYN", "BLK", "BTK", "BLNK", "PLCG2",
        "PIK3CD", "PIK3CA", "PIK3CB", "PIK3R1", "PIK3AP1", "AKT1", "AKT2",
        "CARD11", "BCL10", "MALT1", "PRKCB", "VAV1", "VAV2", "CD19", "CD81",
        "CHUK", "IKBKB", "IKBKG", "NFKB1", "RELA", "MAPK1", "MAPK3",
        "RAF1", "KRAS", "HRAS", "NRAS", "SOS1", "GRB2", "RAC1", "RAC2",
        "PTPRC", "PPP3CA", "PPP3CB", "PPP3R1", "NFATC1", "NFATC2", "BTK",
    ],
    "Class2_Positive_Effectors": [
        "CCL3", "CCL4", "EGR1", "EGR2", "EGR3", "MYC", "CCND2", "BCL2A1",
        "IRF4", "CD83", "CD69", "ICAM1", "CD86", "NFKB2", "RELB", "BIRC3",
        "TRAF1", "MARCKS", "IL4I1", "JUNB", "FOSB", "FOS", "JUN", "IER2",
        "IER3", "NR4A1", "NR4A2", "NR4A3", "PIM2", "PIM3", "MIR155HG",
        "GADD45B", "BTG2", "PPP1R15A", "LTA", "TNF", "IL2RA", "SLAMF1",
        "NAMPT", "MKI67", "CDK4",
    ],
    "Class3a_Induced_NegFeedback": [
        "NFKBIA", "NFKBIE", "NFKBIZ", "TNFAIP3", "DUSP1", "DUSP2", "DUSP4",
        "DUSP5", "DUSP6", "SOCS1", "SOCS3", "CISH", "ZFP36", "ZFP36L1",
        "ZFP36L2", "RGS1", "RGS2", "TRIB1", "ERRFI1", "CBLB", "CBL", "SPRY2",
    ],
    "Class3b_Inhibitory_Receptors_Phosphatases": [
        "CD22", "CD72", "FCGR2B", "PTPN6", "PTPN22", "INPP5D", "LAIR1",
        "SIGLEC10", "PAG1", "LILRB1", "CD5",
    ],
}
# Enforce strict mutual exclusivity & uniqueness
_seen = set()
for k in list(THREE_CLASS_GENES.keys()):
    clean = []
    for g in THREE_CLASS_GENES[k]:
        if g not in _seen:
            clean.append(g)
            _seen.add(g)
    THREE_CLASS_GENES[k] = clean


def load_gmt(path: Path) -> dict:
    sets = {}
    if not path.exists():
        return sets
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) >= 3:
                sets[parts[0]] = [g.strip() for g in parts[2:] if g.strip()]
    return sets


def load_all_gene_sets() -> dict:
    gmts = [
        WAREHOUSE / "MSigDB_2025.1.Hs" / "非测序数据" / "h.all.v2025.1.Hs.symbols.gmt",
        WAREHOUSE / "MSigDB_2025.1.Hs" / "非测序数据" / "c2.cp.reactome.v2025.1.Hs.symbols.gmt",
        PRIOR_DIR / "c2.cp.kegg_legacy.v2024.1.Hs.symbols.gmt",
        PRIOR_DIR / "c2.cp.kegg_medicus.v2024.1.Hs.symbols.gmt",
        PRIOR_DIR / "c2.cp.pid.v2024.1.Hs.symbols.gmt",
    ]
    all_sets = {}
    for p in gmts:
        all_sets.update(load_gmt(p))

    # Select canonical BCR, NF-kB, PI3K, MYC, Cell Cycle sets
    target_names = [
        "KEGG_B_CELL_RECEPTOR_SIGNALING_PATHWAY",
        "REACTOME_SIGNALING_BY_THE_B_CELL_RECEPTOR_BCR",
        "REACTOME_DOWNSTREAM_SIGNALING_EVENTS_OF_B_CELL_RECEPTOR_BCR",
        "REACTOME_ANTIGEN_ACTIVATES_B_CELL_RECEPTOR_BCR_LEADING_TO_GENERATION_OF_SECOND_MESSENGERS",
        "REACTOME_CD22_MEDIATED_BCR_REGULATION",
        "PID_BCR_5PATHWAY",
        "HALLMARK_TNFA_SIGNALING_VIA_NFKB",
        "HALLMARK_PI3K_AKT_MTOR_SIGNALING",
        "HALLMARK_MYC_TARGETS_V1",
        "HALLMARK_MYC_TARGETS_V2",
        "HALLMARK_E2F_TARGETS",
        "HALLMARK_G2M_CHECKPOINT",
        "HALLMARK_INTERFERON_ALPHA_RESPONSE",
    ]
    selected = {}
    for name in target_names:
        if name in all_sets:
            selected[name] = all_sets[name]
    # Also find any KEGG_MEDICUS BCR set if present
    for k, v in all_sets.items():
        if "BCR" in k and k.startswith("KEGG_MEDICUS") and len(v) >= 15:
            selected[k] = v
    # Add curated 3-class sets for direct comparison
    for k, v in THREE_CLASS_GENES.items():
        selected[f"CURATED_{k}"] = v
    print(f"Loaded {len(selected)} target gene sets:")
    for k, v in selected.items():
        print(f"  - {k}: {len(v)} genes")
    return selected


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    pvals = np.asarray(pvals, dtype=float)
    n = len(pvals)
    valid = np.isfinite(pvals)
    out = np.full(n, np.nan)
    pv = pvals[valid]
    if len(pv) == 0:
        return out
    order = np.argsort(pv)
    ranked = pv[order]
    adj = ranked * len(pv) / np.arange(1, len(pv) + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    res = np.empty_like(pv)
    res[order] = adj
    out[valid] = res
    return out


def compute_de_gse21029(ad21029):
    """Collapse technical replicates per (patient, compartment) and run paired + unpaired LN vs PB DE."""
    X = pd.DataFrame(ad21029.X, index=ad21029.obs_names, columns=ad21029.var_names)
    obs = ad21029.obs.copy()
    obs["pat_comp"] = obs["patient_id"].astype(str) + "__" + obs["compartment"].astype(str)
    X_col = X.groupby(obs["pat_comp"]).mean()
    meta_col = obs.groupby("pat_comp")[["patient_id", "compartment"]].first().loc[X_col.index]

    ln_df = X_col[meta_col["compartment"] == "LN"]
    pb_df = X_col[meta_col["compartment"] == "PB"]
    ln_meta = meta_col.loc[ln_df.index]
    pb_meta = meta_col.loc[pb_df.index]

    # Paired patients with both LN & PB
    ln_by_p = ln_df.copy(); ln_by_p.index = ln_meta["patient_id"].values
    pb_by_p = pb_df.copy(); pb_by_p.index = pb_meta["patient_id"].values
    common_p = sorted(set(ln_by_p.index) & set(pb_by_p.index))
    print(f"GSE21029 DE: {len(ln_df)} LN vs {len(pb_df)} PB unique patient-compartments ({len(common_p)} paired LN-PB patients)")

    diff_paired = ln_by_p.loc[common_p].values - pb_by_p.loc[common_p].values  # (n_p, n_genes)
    t_pair, p_pair = stats.ttest_1samp(diff_paired, popmean=0.0, axis=0, nan_policy="omit")
    log2fc_paired = np.nanmean(diff_paired, axis=0)
    sd_paired = np.nanstd(diff_paired, axis=0, ddof=1)
    cohen_d = log2fc_paired / np.where(sd_paired > 1e-8, sd_paired, np.nan)

    # Also unpaired Welch t-test across all LN vs all PB
    t_welch, p_welch = stats.ttest_ind(ln_df.values, pb_df.values, axis=0, equal_var=False, nan_policy="omit")
    log2fc_all = ln_df.values.mean(axis=0) - pb_df.values.mean(axis=0)

    de = pd.DataFrame({
        "gene": X_col.columns,
        "log2FC": log2fc_paired,
        "log2FC_all_LN_PB": log2fc_all,
        "t_stat": np.nan_to_num(t_pair, nan=0.0),
        "t_stat_welch": np.nan_to_num(t_welch, nan=0.0),
        "cohen_d": cohen_d,
        "pval": p_pair,
        "fdr": bh_fdr(p_pair),
        "mean_LN": ln_df.values.mean(axis=0),
        "mean_PB": pb_df.values.mean(axis=0),
    }).set_index("gene")
    return de, X_col, meta_col


def compute_de_gse111014(ad111014, pb111014):
    """Patient-paired pseudobulk DE + balanced single-cell DE on isolated CLL cells: d0 (Active) vs d120+ (Blocked)."""
    # 1. Patient-paired pseudobulk DE (collapse multiple d120+ timepoints per patient so each patient has equal weight)
    pb_X = pd.DataFrame(pb111014.X, index=pb111014.obs_names, columns=pb111014.var_names)
    pb_obs = pb111014.obs.copy()
    sub = pb_obs[pb_obs["timepoint_group"].isin(["d0_PreBTKi", "d120plus_SteadyBTKi"])].copy()
    d0_pat = pb_X.loc[sub[sub["timepoint_group"] == "d0_PreBTKi"].index].groupby(
        sub.loc[sub["timepoint_group"] == "d0_PreBTKi", "patient_id"]
    ).mean()
    late_pat = pb_X.loc[sub[sub["timepoint_group"] == "d120plus_SteadyBTKi"].index].groupby(
        sub.loc[sub["timepoint_group"] == "d120plus_SteadyBTKi", "patient_id"]
    ).mean()
    common_p = sorted(set(d0_pat.index) & set(late_pat.index))
    print(f"GSE111014 pseudobulk DE: {len(common_p)} paired patients ({common_p}), d0_PreBTKi minus d120+_SteadyBTKi")

    diff_pb = d0_pat.loc[common_p].values - late_pat.loc[common_p].values
    t_pb, p_pb = stats.ttest_1samp(diff_pb, popmean=0.0, axis=0, nan_policy="omit")
    log2fc_pb = np.nanmean(diff_pb, axis=0)
    sd_pb = np.nanstd(diff_pb, axis=0, ddof=1)
    cohen_d_pb = log2fc_pb / np.where(sd_pb > 1e-8, sd_pb, np.nan)

    # 2. Balanced single-cell DE on isolated CLL cells (max 600 cells per patient x group for balanced ranking)
    rng = np.random.default_rng(42)
    cll_mask = ad111014.obs["is_cll_cell"].values & ad111014.obs["timepoint_group"].isin(["d0_PreBTKi", "d120plus_SteadyBTKi"]).values
    cll_sub = ad111014[cll_mask].copy()
    keep_idx = []
    for (pid, grp_name), grp in cll_sub.obs.groupby(["patient_id", "timepoint_group"], observed=True):
        ix = grp.index.values
        if len(ix) > 600:
            ix = rng.choice(ix, size=600, replace=False)
        keep_idx.extend(ix.tolist())
    cll_bal = cll_sub[keep_idx].copy()
    is_d0 = (cll_bal.obs["timepoint_group"] == "d0_PreBTKi").values
    X_bal = cll_bal.X.toarray() if sp.issparse(cll_bal.X) else np.asarray(cll_bal.X)
    # Keep genes expressed in >= 1% of balanced CLL cells for clean ranking
    det_frac = (X_bal > 0).mean(axis=0)
    m_d0 = X_bal[is_d0].mean(axis=0)
    m_late = X_bal[~is_d0].mean(axis=0)
    t_sc, p_sc = stats.ttest_ind(X_bal[is_d0], X_bal[~is_d0], axis=0, equal_var=False)
    log2fc_sc = (m_d0 - m_late) / np.log(2.0)  # natural log1p diff -> approx log2FC

    # Moderated paired pseudobulk t-stat (add small empirical variance prior so n=4 paired t isn't noisy)
    s0 = np.nanmedian(sd_pb[det_frac >= 0.02])
    mod_t = log2fc_pb / (np.sqrt((sd_pb**2 + (0.25 * s0)**2) / len(common_p)))

    de = pd.DataFrame({
        "gene": pb_X.columns,
        "log2FC": log2fc_pb,
        "log2FC_sc": log2fc_sc,
        "t_stat": np.nan_to_num(mod_t, nan=0.0),  # moderated paired pseudobulk t-stat
        "t_stat_pb_raw": np.nan_to_num(t_pb, nan=0.0),
        "t_stat_sc": np.nan_to_num(t_sc, nan=0.0),
        "cohen_d": cohen_d_pb,
        "pval": p_pb,
        "fdr": bh_fdr(p_pb),
        "pval_sc": p_sc,
        "fdr_sc": bh_fdr(p_sc),
        "det_frac_cll": det_frac,
        "mean_d0": d0_pat.values.mean(axis=0),
        "mean_late": late_pat.values.mean(axis=0),
    }).set_index("gene")
    return de, cll_bal


def run_ora_and_gsea(de: pd.DataFrame, gene_sets: dict, anchor_name: str, min_det_frac: float = None, fc_thresh: float = 0.5):
    """Run ORA (Fisher exact test on top UP & top DOWN DEGs) and Preranked GSEA."""
    df = de.copy()
    if min_det_frac is not None and "det_frac_cll" in df.columns:
        df = df[df["det_frac_cll"] >= min_det_frac].copy()
    universe = set(df.index)
    n_univ = len(universe)

    # Define UP DEGs using scale-aware threshold (e.g. 0.15 for MAS5-VST ~log10 ~= 0.5 log2FC; 0.5 for log2CPM)
    up_strict = set(df[(df["log2FC"] > fc_thresh) & (df["fdr"] < 0.05)].index)
    dn_strict = set(df[(df["log2FC"] < -fc_thresh) & (df["fdr"] < 0.05)].index)
    if len(up_strict) < 50:
        # Use scRNA FDR if available, otherwise top 250 by moderated t_stat
        if "fdr_sc" in df.columns:
            up_set = set(df[(df["log2FC"] > 0.35) & (df["fdr_sc"] < 0.01)].index)
            dn_set = set(df[(df["log2FC"] < -0.35) & (df["fdr_sc"] < 0.01)].index)
            deg_rule = "pb_log2FC>0.35 & sc_FDR<0.01"
        else:
            up_set = set(df.nlargest(250, "t_stat").index)
            dn_set = set(df.nsmallest(250, "t_stat").index)
            deg_rule = "top250_tstat"
    else:
        up_set, dn_set = up_strict, dn_strict
        deg_rule = f"delta>{fc_thresh} & FDR<0.05"
    print(f"[{anchor_name}] Universe={n_univ}, ORA UP DEGs={len(up_set)}, DOWN DEGs={len(dn_set)} (rule: {deg_rule})")

    # ORA Fisher exact
    ora_rows = []
    for gs_name, genes in gene_sets.items():
        gs_in = set(genes) & universe
        if len(gs_in) < 5:
            continue
        for direction, deg_set in [("UP_Active", up_set), ("DOWN_Blocked", dn_set)]:
            a = len(gs_in & deg_set)
            b = len(gs_in - deg_set)
            c = len(deg_set - gs_in)
            d = n_univ - a - b - c
            odds, pval = stats.fisher_exact([[a, b], [c, d]], alternative="greater")
            ora_rows.append({
                "anchor": anchor_name,
                "gene_set": gs_name,
                "direction": direction,
                "gs_size_measured": len(gs_in),
                "overlap": a,
                "deg_total": len(deg_set),
                "odds_ratio": odds,
                "ora_pval": pval,
                "deg_rule": deg_rule,
            })
    ora_df = pd.DataFrame(ora_rows)
    for d in ["UP_Active", "DOWN_Blocked"]:
        m = ora_df["direction"] == d
        ora_df.loc[m, "ora_fdr"] = bh_fdr(ora_df.loc[m, "ora_pval"].values)

    # Preranked GSEA via gseapy
    rnk = df[["t_stat"]].dropna().sort_values("t_stat", ascending=False)
    rnk = rnk[~rnk.index.duplicated(keep="first")]
    pre = gp.prerank(
        rnk=rnk,
        gene_sets=gene_sets,
        min_size=5,
        max_size=1000,
        permutation_num=1000,
        outdir=None,
        seed=42,
        verbose=False,
    )
    gsea_df = pre.res2d.copy()
    gsea_df["anchor"] = anchor_name
    gsea_df = gsea_df.rename(columns={
        "Term": "gene_set", "ES": "gsea_es", "NES": "gsea_nes",
        "NOM p-val": "gsea_pval", "FDR q-val": "gsea_fdr", "Tag %": "tag_pct", "Gene %": "gene_pct"
    })
    return ora_df, gsea_df


def score_ssgsea_fast(X_df: pd.DataFrame, gene_sets: dict, alpha: float = 0.25) -> pd.DataFrame:
    """Exact Barbie et al. 2009 ssGSEA rank-weighted enrichment per row (samples/cells x genes)."""
    genes = list(X_df.columns)
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    X = X_df.values.astype(np.float64)
    n_samples, n_genes = X.shape
    # Rank descending per sample (1..n_genes -> weight = (n_genes - rank + 1)^alpha)
    order = np.argsort(-X, axis=1)  # descending
    ranks = np.empty_like(order)
    row_idx = np.arange(n_samples)[:, None]
    ranks[row_idx, order] = np.arange(n_genes, 0, -1)  # highest expr gets rank=n_genes
    weights = np.power(ranks, alpha)

    out = {}
    for gs_name, glist in gene_sets.items():
        idxs = [gene_to_idx[g] for g in glist if g in gene_to_idx]
        if len(idxs) < 5:
            continue
        in_set = np.zeros(n_genes, dtype=bool)
        in_set[idxs] = True
        in_sorted = in_set[order]  # (n_samples, n_genes)
        w_sorted = np.where(in_sorted, weights[row_idx, order], 0.0)
        w_sum = np.maximum(w_sorted.sum(axis=1, keepdims=True), 1e-12)
        p_hit = np.cumsum(w_sorted / w_sum, axis=1)
        n_miss = n_genes - len(idxs)
        p_miss = np.cumsum((~in_sorted).astype(np.float64) / max(n_miss, 1), axis=1)
        es = (p_hit - p_miss).sum(axis=1) / n_genes
        out[gs_name] = es
    return pd.DataFrame(out, index=X_df.index)


def score_aucell_fast(X_df: pd.DataFrame, gene_sets: dict, auc_max_rank_frac: float = 0.05) -> pd.DataFrame:
    """Exact Aibar et al. 2017 AUCell top-5% recovery AUC per row (samples/cells x genes)."""
    genes = list(X_df.columns)
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    X = X_df.values.astype(np.float64)
    n_samples, n_genes = X.shape
    max_rank = max(int(np.ceil(n_genes * auc_max_rank_frac)), 50)
    # Top max_rank gene indices per sample (descending)
    top_idx = np.argpartition(-X, max_rank, axis=1)[:, :max_rank]
    row_idx = np.arange(n_samples)[:, None]
    top_vals = X[row_idx, top_idx]
    sub_order = np.argsort(-top_vals, axis=1)
    top_sorted = top_idx[row_idx, sub_order]  # (n_samples, max_rank)

    out = {}
    for gs_name, glist in gene_sets.items():
        idxs = [gene_to_idx[g] for g in glist if g in gene_to_idx]
        if len(idxs) < 5:
            continue
        in_set = np.zeros(n_genes, dtype=bool)
        in_set[idxs] = True
        hits = in_set[top_sorted]  # (n_samples, max_rank)
        cum_hits = np.cumsum(hits, axis=1)
        # Max possible area for min(len(idxs), max_rank) hits
        k = min(len(idxs), max_rank)
        max_auc = k * max_rank - k * (k - 1) / 2.0
        auc = cum_hits.sum(axis=1) / max(max_auc, 1.0)
        out[gs_name] = auc
    return pd.DataFrame(out, index=X_df.index)


def score_progeny(X_df: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    """Score all 14 PROGENy pathways using verified local PROGENy_top500_weights.csv."""
    prog_path = WAREHOUSE / "PROGENy" / "非测序数据" / "PROGENy_top500_weights.csv"
    prog = pd.read_csv(prog_path)
    pathways = sorted(prog["pathway"].unique().tolist())
    # Standardize expression per gene across samples/cells for linear weighted projection
    X_z = (X_df - X_df.mean(axis=0)) / X_df.std(axis=0).replace(0, np.nan)
    X_z = X_z.fillna(0.0)
    scores = {}
    for pw in pathways:
        sub = prog[prog["pathway"] == pw].set_index("gene")["weight"]
        common = sub.index.intersection(X_z.columns)
        if len(common) < 10:
            continue
        w = sub.loc[common].values
        scores[f"PROGENy_{pw}"] = (X_z[common].values @ w) / (np.linalg.norm(w) + 1e-8)
    return pd.DataFrame(scores, index=X_df.index), pathways


def load_collectri_dorothea():
    """Load CollecTRI & DoRothEA (cached locally via decoupler/OmniPath OpenSSL)."""
    col_cache = PRIOR_DIR / "collectri_human_decoupler.tsv"
    dor_cache = PRIOR_DIR / "dorothea_human_decoupler.tsv"
    col_net, dor_net = None, None
    if col_cache.exists() and col_cache.stat().st_size > 1000:
        col_net = pd.read_csv(col_cache, sep="\t")
        print(f"CollecTRI loaded from cache: {len(col_net):,} edges, {col_net['source'].nunique()} TFs")
    else:
        print("INFO: CollecTRI cache not present; using DoRothEA A-C regulons.")
    if dor_cache.exists() and dor_cache.stat().st_size > 1000:
        dor_net = pd.read_csv(dor_cache, sep="\t")
        print(f"DoRothEA (A-C) loaded from cache: {len(dor_net):,} edges, {dor_net['source'].nunique()} TFs")
    return col_net, dor_net


def score_tf_regulons(X_df: pd.DataFrame, net: pd.DataFrame, prefix: str, target_tfs: list) -> pd.DataFrame:
    if net is None or len(net) == 0:
        return pd.DataFrame(index=X_df.index)
    X_z = (X_df - X_df.mean(axis=0)) / X_df.std(axis=0).replace(0, np.nan)
    X_z = X_z.fillna(0.0)
    out = {}
    for tf in target_tfs:
        sub = net[net["source"] == tf]
        if len(sub) == 0:
            continue
        sub = sub.drop_duplicates(subset=["target"]).set_index("target")["weight"]
        common = sub.index.intersection(X_z.columns)
        if len(common) < 5:
            continue
        w = sub.loc[common].values.astype(float)
        out[f"{prefix}_{tf}"] = (X_z[common].values @ w) / (np.sqrt(len(common)) + 1e-8)
    df = pd.DataFrame(out, index=X_df.index)
    # Composite core BCR-downstream TF activity (RELA, NFKB1, REL, IRF4, MYC, EGR1)
    core = [f"{prefix}_{t}" for t in ["NFKB1", "RELA", "REL", "IRF4", "MYC", "EGR1"] if f"{prefix}_{t}" in df.columns]
    if len(core) >= 2:
        df[f"{prefix}_BCR_CoreTF_Composite"] = df[core].mean(axis=1)
    return df


def eval_scores(score_df: pd.DataFrame, y_bin: np.ndarray, patient_ids: np.ndarray, anchor_name: str, method_family: str) -> pd.DataFrame:
    rows = []
    for col in score_df.columns:
        s = score_df[col].values.astype(float)
        if not np.isfinite(s).all() or np.std(s) < 1e-12:
            continue
        auroc = roc_auc_score(y_bin, s)
        auprc = average_precision_score(y_bin, s)
        s1, s0 = s[y_bin == 1], s[y_bin == 0]
        pooled_sd = np.sqrt(((len(s1)-1)*np.var(s1, ddof=1) + (len(s0)-1)*np.var(s0, ddof=1)) / max(len(s1)+len(s0)-2, 1))
        cohen_d = (s1.mean() - s0.mean()) / (pooled_sd + 1e-12)
        # Patient-level paired direction consistency
        pat_diffs = []
        for pid in np.unique(patient_ids):
            m1 = (patient_ids == pid) & (y_bin == 1)
            m0 = (patient_ids == pid) & (y_bin == 0)
            if m1.any() and m0.any():
                pat_diffs.append(s[m1].mean() - s[m0].mean())
        pat_consistency = float(np.mean([d > 0 for d in pat_diffs])) if pat_diffs else np.nan
        rows.append({
            "anchor": anchor_name,
            "method_family": method_family,
            "feature": col,
            "auroc": auroc,
            "auprc": auprc,
            "cohen_d": cohen_d,
            "patient_dir_consistency": pat_consistency,
            "n_paired_patients": len(pat_diffs),
        })
    return pd.DataFrame(rows)


def run_lasso_elasticnet_baselines(X21_lnpb, y21, p21, X11_cells, y11, p11, X11_pb, y11_pb, p11_pb):
    """Patient-isolated Leave-One-Patient-Out CV + Cross-Context Zero-Shot Transfer."""
    common_genes = sorted(set(X21_lnpb.columns) & set(X11_cells.columns) & set(X11_pb.columns))
    # Restrict to top 3000 most variable genes in training set inside each fold to prevent leakage & keep fast
    X21_c = X21_lnpb[common_genes].values.astype(np.float32)
    X11_c = X11_cells[common_genes].values.astype(np.float32)
    X11_pb_c = X11_pb[common_genes].values.astype(np.float32)
    print(f"Linear baselines (LASSO/ElasticNet) on {len(common_genes)} shared genes")

    results = []
    # 1. Patient-isolated LOPO CV inside GSE21029 (LN vs PB)
    logo = LeaveOneGroupOut()
    for model_name, pen, l1r in [("LASSO_L1", "l1", None), ("ElasticNet", "elasticnet", 0.5)]:
        oof = np.zeros(len(y21))
        for tr, te in logo.split(X21_c, y21, p21):
            if len(np.unique(y21[tr])) < 2:
                continue
            v = X21_c[tr].var(axis=0)
            topg = np.argsort(-v)[:2000]
            sc_tr = StandardScaler().fit(X21_c[tr][:, topg])
            clf = LogisticRegression(penalty=pen, l1_ratio=l1r, C=0.2, solver="saga", max_iter=500, random_state=42)
            clf.fit(sc_tr.transform(X21_c[tr][:, topg]), y21[tr])
            oof[te] = clf.decision_function(sc_tr.transform(X21_c[te][:, topg]))
        results.append({
            "anchor": "GSE21029_LN_vs_PB",
            "method_family": "Linear_InCohort_LOPO",
            "feature": f"{model_name}_InCohort_LOPO",
            "auroc": roc_auc_score(y21, oof),
            "auprc": average_precision_score(y21, oof),
            "cohen_d": (oof[y21==1].mean() - oof[y21==0].mean()) / (oof.std() + 1e-8),
            "patient_dir_consistency": np.nan,
            "n_paired_patients": len(np.unique(p21)),
        })

    # 2. Patient-isolated LOPO CV inside GSE111014 CLL cells (d0 vs d120+)
    for model_name, pen, l1r in [("LASSO_L1", "l1", None), ("ElasticNet", "elasticnet", 0.5)]:
        oof = np.zeros(len(y11))
        for tr, te in logo.split(X11_c, y11, p11):
            v = X11_c[tr].var(axis=0)
            topg = np.argsort(-v)[:2000]
            sc_tr = StandardScaler().fit(X11_c[tr][:, topg])
            clf = LogisticRegression(penalty=pen, l1_ratio=l1r, C=0.1, solver="saga", max_iter=300, random_state=42)
            clf.fit(sc_tr.transform(X11_c[tr][:, topg]), y11[tr])
            oof[te] = clf.decision_function(sc_tr.transform(X11_c[te][:, topg]))
        results.append({
            "anchor": "GSE111014_CLL_d0_vs_d120plus",
            "method_family": "Linear_InCohort_LOPO",
            "feature": f"{model_name}_InCohort_LOPO",
            "auroc": roc_auc_score(y11, oof),
            "auprc": average_precision_score(y11, oof),
            "cohen_d": (oof[y11==1].mean() - oof[y11==0].mean()) / (oof.std() + 1e-8),
            "patient_dir_consistency": np.mean([oof[(p11==pid)&(y11==1)].mean() > oof[(p11==pid)&(y11==0)].mean() for pid in np.unique(p11)]),
            "n_paired_patients": len(np.unique(p11)),
        })

    # 3. Cross-Context Zero-Shot Transfer: Train on GSE21029 (LN vs PB) -> Test on GSE111014 (d0 vs d120+) & vice versa!
    v21 = X21_c.var(axis=0); top21 = np.argsort(-v21)[:2000]
    sc21 = StandardScaler().fit(X21_c[:, top21])
    sc11_for21 = StandardScaler().fit(X11_c[:, top21])
    sc11pb_for21 = StandardScaler().fit(X11_pb_c[:, top21])
    for model_name, pen, l1r in [("LASSO_L1", "l1", None), ("ElasticNet", "elasticnet", 0.5)]:
        clf = LogisticRegression(penalty=pen, l1_ratio=l1r, C=0.2, solver="saga", max_iter=500, random_state=42)
        clf.fit(sc21.transform(X21_c[:, top21]), y21)
        pred_sc = clf.decision_function(sc11_for21.transform(X11_c[:, top21]))
        pred_pb = clf.decision_function(sc11pb_for21.transform(X11_pb_c[:, top21]))
        results.append({
            "anchor": "GSE111014_CLL_d0_vs_d120plus",
            "method_family": "Linear_CrossContext_ZeroShot",
            "feature": f"{model_name}_TrainGSE21029_TestGSE111014_sc",
            "auroc": roc_auc_score(y11, pred_sc),
            "auprc": average_precision_score(y11, pred_sc),
            "cohen_d": (pred_sc[y11==1].mean() - pred_sc[y11==0].mean()) / (pred_sc.std() + 1e-8),
            "patient_dir_consistency": np.mean([pred_sc[(p11==pid)&(y11==1)].mean() > pred_sc[(p11==pid)&(y11==0)].mean() for pid in np.unique(p11)]),
            "n_paired_patients": len(np.unique(p11)),
        })
        results.append({
            "anchor": "GSE111014_Pseudobulk_d0_vs_d120plus",
            "method_family": "Linear_CrossContext_ZeroShot",
            "feature": f"{model_name}_TrainGSE21029_TestGSE111014_pb",
            "auroc": roc_auc_score(y11_pb, pred_pb),
            "auprc": average_precision_score(y11_pb, pred_pb),
            "cohen_d": (pred_pb[y11_pb==1].mean() - pred_pb[y11_pb==0].mean()) / (pred_pb.std() + 1e-8),
            "patient_dir_consistency": np.mean([pred_pb[(p11_pb==pid)&(y11_pb==1)].mean() > pred_pb[(p11_pb==pid)&(y11_pb==0)].mean() for pid in np.unique(p11_pb)]),
            "n_paired_patients": len(np.unique(p11_pb)),
        })

    # Reverse transfer: Train on GSE111014 CLL cells -> Test on GSE21029 LN vs PB
    v11 = X11_c.var(axis=0); top11 = np.argsort(-v11)[:2000]
    sc11 = StandardScaler().fit(X11_c[:, top11])
    sc21_for11 = StandardScaler().fit(X21_c[:, top11])
    for model_name, pen, l1r in [("LASSO_L1", "l1", None), ("ElasticNet", "elasticnet", 0.5)]:
        clf = LogisticRegression(penalty=pen, l1_ratio=l1r, C=0.1, solver="saga", max_iter=300, random_state=42)
        clf.fit(sc11.transform(X11_c[:, top11]), y11)
        pred_21 = clf.decision_function(sc21_for11.transform(X21_c[:, top11]))
        results.append({
            "anchor": "GSE21029_LN_vs_PB",
            "method_family": "Linear_CrossContext_ZeroShot",
            "feature": f"{model_name}_TrainGSE111014_TestGSE21029",
            "auroc": roc_auc_score(y21, pred_21),
            "auprc": average_precision_score(y21, pred_21),
            "cohen_d": (pred_21[y21==1].mean() - pred_21[y21==0].mean()) / (pred_21.std() + 1e-8),
            "patient_dir_consistency": np.nan,
            "n_paired_patients": len(np.unique(p21)),
        })

    return pd.DataFrame(results)


def analyze_three_classes(de21: pd.DataFrame, de11: pd.DataFrame, kegg_bcr_genes: list):
    """Quantify gene behavior across Membership vs Positive Effectors vs Negative Feedback."""
    rows = []
    for cls_name, glist in THREE_CLASS_GENES.items():
        for g in glist:
            in21 = g in de21.index
            in11 = g in de11.index
            rows.append({
                "gene": g,
                "gene_class": cls_name,
                "in_KEGG_BCR": g in kegg_bcr_genes,
                "delta_LN_vs_PB": float(de21.loc[g, "log2FC"]) if in21 else np.nan,
                "cohen_d_LN_vs_PB": float(de21.loc[g, "cohen_d"]) if in21 else np.nan,
                "t_LN_vs_PB": float(de21.loc[g, "t_stat"]) if in21 else np.nan,
                "fdr_LN_vs_PB": float(de21.loc[g, "fdr"]) if in21 else np.nan,
                "log2FC_BTKi_d0_vs_late": float(de11.loc[g, "log2FC"]) if in11 else np.nan,
                "cohen_d_BTKi_d0_vs_late": float(de11.loc[g, "cohen_d"]) if in11 else np.nan,
                "t_BTKi_d0_vs_late": float(de11.loc[g, "t_stat"]) if in11 else np.nan,
                "fdr_sc_BTKi": float(de11.loc[g, "fdr_sc"]) if in11 else np.nan,
            })
    df3 = pd.DataFrame(rows)

    summary_rows = []
    for cls_name, grp in df3.groupby("gene_class"):
        g21 = grp["cohen_d_LN_vs_PB"].dropna()
        g21_raw = grp["delta_LN_vs_PB"].dropna()
        g11 = grp["log2FC_BTKi_d0_vs_late"].dropna()
        both = grp.dropna(subset=["cohen_d_LN_vs_PB", "log2FC_BTKi_d0_vs_late"])
        summary_rows.append({
            "gene_class": cls_name,
            "n_genes_21029": len(g21),
            "mean_delta_LN_vs_PB_VST": float(g21_raw.mean()),
            "mean_cohen_d_LN_vs_PB": float(g21.mean()),
            "median_cohen_d_LN_vs_PB": float(g21.median()),
            "pct_active_up_LN_vs_PB_dgt0.5": float((g21 > 0.5).mean() * 100),
            "pct_inverted_LN_vs_PB_dlt_neg0.5": float((g21 < -0.5).mean() * 100),
            "n_genes_111014": len(g11),
            "mean_log2FC_BTKi": float(g11.mean()),
            "median_log2FC_BTKi": float(g11.median()),
            "pct_positive_BTKi_fcgt0.3": float((g11 > 0.3).mean() * 100),
            "pct_inverted_BTKi_fclt_neg0.3": float((g11 < -0.3).mean() * 100),
            "pct_concordant_pos_both": float(((both["cohen_d_LN_vs_PB"] > 0.5) & (both["log2FC_BTKi_d0_vs_late"] > 0.3)).mean() * 100),
        })
    sum3 = pd.DataFrame(summary_rows)

    # Breakdown of EVERY gene inside canonical KEGG_B_CELL_RECEPTOR_SIGNALING_PATHWAY
    kegg_rows = []
    gene_to_cls = {g: c for c, gl in THREE_CLASS_GENES.items() for g in gl}
    for g in kegg_bcr_genes:
        if g in de21.index:
            fc21 = float(de21.loc[g, "log2FC"])
            cd21 = float(de21.loc[g, "cohen_d"])
            fc11 = float(de11.loc[g, "log2FC"]) if g in de11.index else np.nan
            kegg_rows.append({
                "gene": g,
                "assigned_class": gene_to_cls.get(g, "KEGG_BCR_Other_Signaling"),
                "delta_LN_vs_PB_VST": fc21,
                "cohen_d_LN_vs_PB": cd21,
                "t_LN_vs_PB": float(de21.loc[g, "t_stat"]),
                "fdr_LN_vs_PB": float(de21.loc[g, "fdr"]),
                "log2FC_BTKi_d0_vs_late": fc11,
                "t_BTKi_d0_vs_late": float(de11.loc[g, "t_stat"]) if g in de11.index else np.nan,
                "behavior_LN_vs_PB": "Active_UP (d>0.5)" if cd21 > 0.5 else ("Inverted_DN (d<-0.5)" if cd21 < -0.5 else "Flat/Null (|d|<=0.5)"),
            })
    kegg_df = pd.DataFrame(kegg_rows).sort_values("cohen_d_LN_vs_PB", ascending=False)
    return df3, sum3, kegg_df


def compute_confounder_leakage(score_mat: pd.DataFrame, obs_df: pd.DataFrame, y_bin: np.ndarray) -> pd.DataFrame:
    """Measure Spearman correlation of each baseline score with UMI, Cell Cycle, CXCR4-CD5 egress, Patient R^2, AND UMI-residualized AUROC."""
    rows = []
    log_umi = np.log1p(obs_df["total_counts"].values.astype(float))
    x_design = np.column_stack([np.ones_like(log_umi), log_umi])
    for col in score_mat.columns:
        s = score_mat[col].values.astype(float)
        if np.std(s) < 1e-12:
            continue
        r_umi = stats.spearmanr(s, obs_df["total_counts"].values).statistic
        r_s = stats.spearmanr(s, obs_df["S_score"].values).statistic
        r_g2m = stats.spearmanr(s, obs_df["G2M_score"].values).statistic
        r_egress = stats.spearmanr(s, obs_df["cxcr4_cd5_egress_index"].values).statistic
        # Linearly residualize log1p(UMI) to test how much apparent AUROC is a UMI-depth artifact
        beta, _, _, _ = np.linalg.lstsq(x_design, s, rcond=None)
        s_resid = s - x_design @ beta
        auroc_raw = roc_auc_score(y_bin, s)
        auroc_umi_resid = roc_auc_score(y_bin, s_resid)
        # Patient ID variance explained (ANOVA R^2)
        grand = s.mean()
        ss_tot = np.sum((s - grand) ** 2)
        ss_bet = 0.0
        for pid in obs_df["patient_id"].unique():
            m = (obs_df["patient_id"] == pid).values
            ss_bet += m.sum() * (s[m].mean() - grand) ** 2
        r2_pat = ss_bet / (ss_tot + 1e-12)
        rows.append({
            "score_method": col,
            "auroc_raw": auroc_raw,
            "auroc_umi_residualized": auroc_umi_resid,
            "auroc_drop_after_umi_ctrl": auroc_raw - auroc_umi_resid,
            "spearman_UMI": r_umi,
            "spearman_S_phase": r_s,
            "spearman_G2M_phase": r_g2m,
            "spearman_CXCR4_CD5_egress": r_egress,
            "patient_batch_R2": r2_pat,
        })
    return pd.DataFrame(rows)


def make_figure1_pilot(gsea_all, bench_all, df3, kegg_df, conf_df):
    sns.set_style("whitegrid")
    fig, axes = plt.subplots(2, 3, figsize=(19, 11.5), dpi=180)

    # Panel A: GSEA NES comparison across Canonical BCR vs Downstream Effectors on BOTH anchors
    ax = axes[0, 0]
    key_sets = [
        "KEGG_B_CELL_RECEPTOR_SIGNALING_PATHWAY",
        "REACTOME_SIGNALING_BY_THE_B_CELL_RECEPTOR_BCR",
        "PID_BCR_5PATHWAY",
        "HALLMARK_PI3K_AKT_MTOR_SIGNALING",
        "HALLMARK_TNFA_SIGNALING_VIA_NFKB",
        "HALLMARK_MYC_TARGETS_V1",
        "CURATED_Class1_Membership",
        "CURATED_Class2_Positive_Effectors",
        "CURATED_Class3a_Induced_NegFeedback",
    ]
    g_sub = gsea_all[gsea_all["gene_set"].isin(key_sets)].copy()
    g_piv = g_sub.pivot(index="gene_set", columns="anchor", values="gsea_nes").reindex(key_sets).dropna(how="all")
    short_map = {
        "KEGG_B_CELL_RECEPTOR_SIGNALING_PATHWAY": "KEGG BCR (Canonical)",
        "REACTOME_SIGNALING_BY_THE_B_CELL_RECEPTOR_BCR": "Reactome BCR (Canonical)",
        "PID_BCR_5PATHWAY": "PID BCR (Canonical)",
        "HALLMARK_PI3K_AKT_MTOR_SIGNALING": "Hallmark PI3K-AKT-mTOR",
        "HALLMARK_TNFA_SIGNALING_VIA_NFKB": "Hallmark NF-kB",
        "HALLMARK_MYC_TARGETS_V1": "Hallmark MYC Targets",
        "CURATED_Class1_Membership": "Class 1: BCR Membership",
        "CURATED_Class2_Positive_Effectors": "Class 2: Positive Effectors",
        "CURATED_Class3a_Induced_NegFeedback": "Class 3a: Induced NegFeedback",
    }
    g_piv.index = [short_map.get(x, x) for x in g_piv.index]
    g_piv = g_piv.rename(columns={"GSE21029_LN_vs_PB": "GSE21029 (LN vs PB)", "GSE111014_CLL_d0_vs_d120plus": "GSE111014 (scRNA BTKi)"})
    g_piv.iloc[::-1].plot(kind="barh", ax=ax, color=["#1F77B4", "#D62728"], width=0.72, edgecolor="k", linewidth=0.4)
    ax.axvline(0, color="black", lw=1)
    ax.set_title("A. Preranked GSEA NES: Canonical BCR Weak vs Effectors", fontweight="bold", fontsize=11, pad=18)
    ax.set_xlabel("Normalized Enrichment Score (NES; + = Active BCR)")
    ax.legend(title="", fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=2, frameon=False)

    # Panel B: Sample/Cell-Level AUROC Benchmark Leaderboard
    ax = axes[0, 1]
    pick_features = [
        ("ssGSEA", "KEGG_B_CELL_RECEPTOR_SIGNALING_PATHWAY", "ssGSEA: KEGG BCR"),
        ("AUCell", "KEGG_B_CELL_RECEPTOR_SIGNALING_PATHWAY", "AUCell: KEGG BCR"),
        ("ssGSEA", "REACTOME_SIGNALING_BY_THE_B_CELL_RECEPTOR_BCR", "ssGSEA: Reactome BCR"),
        ("AUCell", "PID_BCR_5PATHWAY", "AUCell: PID BCR"),
        ("PROGENy", "PROGENy_NFkB", "PROGENy: NFkB (proxy)"),
        ("PROGENy", "PROGENy_PI3K", "PROGENy: PI3K (proxy)"),
        ("DoRothEA", "DoRothEA_BCR_CoreTF_Composite", "DoRothEA: BCR Core TFs"),
        ("ssGSEA", "HALLMARK_TNFA_SIGNALING_VIA_NFKB", "ssGSEA: Hallmark NFkB"),
        ("ssGSEA", "CURATED_Class1_Membership", "ssGSEA: Class 1 Membership"),
        ("ssGSEA", "CURATED_Class2_Positive_Effectors", "ssGSEA: Class 2 Effectors"),
        ("Linear_InCohort_LOPO", "LASSO_L1_InCohort_LOPO", "LASSO (In-Cohort LOPO)"),
    ]
    rows_b = []
    for fam, feat, lbl in pick_features:
        for anc, anc_lbl in [("GSE21029_LN_vs_PB", "GSE21029 (LN vs PB)"), ("GSE111014_CLL_d0_vs_d120plus", "GSE111014 (scRNA BTKi)")]:
            m = (bench_all["anchor"] == anc) & (bench_all["method_family"] == fam) & (bench_all["feature"] == feat)
            if m.any():
                rows_b.append({"label": lbl, "anchor": anc_lbl, "auroc": float(bench_all.loc[m, "auroc"].iloc[0])})
    # Add Cross-Context LASSO transfer explicitly
    m_tr1 = (bench_all["feature"] == "LASSO_L1_TrainGSE111014_TestGSE21029")
    m_tr2 = (bench_all["feature"] == "LASSO_L1_TrainGSE21029_TestGSE111014_sc")
    if m_tr1.any():
        rows_b.append({"label": "LASSO (Cross-Context Transfer)", "anchor": "GSE21029 (LN vs PB)", "auroc": float(bench_all.loc[m_tr1, "auroc"].iloc[0])})
    if m_tr2.any():
        rows_b.append({"label": "LASSO (Cross-Context Transfer)", "anchor": "GSE111014 (scRNA BTKi)", "auroc": float(bench_all.loc[m_tr2, "auroc"].iloc[0])})
    df_b = pd.DataFrame(rows_b)
    if len(df_b) > 0:
        piv_b = df_b.pivot(index="label", columns="anchor", values="auroc")
        order_b = [x[2] for x in pick_features] + ["LASSO (Cross-Context Transfer)"]
        piv_b = piv_b.reindex([x for x in order_b if x in piv_b.index])
        piv_b.iloc[::-1].plot(kind="barh", ax=ax, color=["#1F77B4", "#D62728"], width=0.75, edgecolor="k", linewidth=0.4)
        ax.axvline(0.5, color="black", ls="--", lw=1)
        ax.set_xlim(0.0, 1.05)
        ax.set_title("B. Single-Sample / Single-Cell AUROC Benchmark", fontweight="bold", fontsize=11, pad=18)
        ax.set_xlabel("AUROC (0.5 = Random; <0.5 = Inverted!)")
        ax.set_ylabel("")
        ax.legend(title="", fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=2, frameon=False)

    # Panel C: Three-Class Gene Behavior Deconstruction (GSE21029 LN vs PB)
    ax = axes[0, 2]
    cls_order = [
        "Class1_Membership",
        "Class3b_Inhibitory_Receptors_Phosphatases",
        "Class3a_Induced_NegFeedback",
        "Class2_Positive_Effectors",
    ]
    cls_labels = {
        "Class1_Membership": "Class 1\nMembership",
        "Class3b_Inhibitory_Receptors_Phosphatases": "Class 3b\nInhib. Rec/Phos",
        "Class3a_Induced_NegFeedback": "Class 3a\nInduced NegFB",
        "Class2_Positive_Effectors": "Class 2\nPos. Effectors",
    }
    cls_pal = {
        "Class1_Membership": "#7F7F7F",
        "Class3b_Inhibitory_Receptors_Phosphatases": "#9467BD",
        "Class3a_Induced_NegFeedback": "#FF7F0E",
        "Class2_Positive_Effectors": "#2CA02C",
    }
    sns.boxplot(data=df3, x="gene_class", y="cohen_d_LN_vs_PB", order=cls_order, palette=cls_pal, ax=ax, showfliers=False, width=0.55)
    sns.stripplot(data=df3, x="gene_class", y="cohen_d_LN_vs_PB", order=cls_order, color="black", alpha=0.55, size=4, ax=ax)
    ax.axhline(0, color="black", ls="--", lw=1)
    ax.set_xticklabels([cls_labels[c] for c in cls_order], fontsize=9)
    ax.set_xlabel("")
    ax.set_ylabel("Paired Cohen's d (LN - PB)")
    ax.set_title("C. Three-Class Gene Deconstruction (GSE21029)", fontweight="bold", fontsize=11)

    # Panel D: Cross-Anchor Concordance (LN-PB Cohen's d vs BTKi d0-d120+ log2FC)
    ax = axes[1, 0]
    both = df3.dropna(subset=["cohen_d_LN_vs_PB", "log2FC_BTKi_d0_vs_late"])
    for c in cls_order:
        sub = both[both["gene_class"] == c]
        ax.scatter(sub["cohen_d_LN_vs_PB"], sub["log2FC_BTKi_d0_vs_late"], label=cls_labels[c].replace("\n", " "),
                   color=cls_pal[c], s=48, alpha=0.85, edgecolors="k", linewidths=0.4)
    # Annotate hallmark genes
    for g_ann in ["CCL3", "CCL4", "EGR1", "MYC", "CD83", "NFKBIA", "TNFAIP3", "DUSP2", "RGS1", "BTK", "SYK", "CD79A", "CD79B", "CD22", "BLNK"]:
        row = both[both["gene"] == g_ann]
        if len(row) == 1:
            ax.annotate(g_ann, (row["cohen_d_LN_vs_PB"].iloc[0], row["log2FC_BTKi_d0_vs_late"].iloc[0]),
                        fontsize=7.5, xytext=(3, 3), textcoords="offset points")
    ax.axhline(0, color="black", ls="--", lw=0.8)
    ax.axvline(0, color="black", ls="--", lw=0.8)
    ax.set_xlabel("GSE21029 Paired Cohen's d (LN - PB)")
    ax.set_ylabel("GSE111014 CLL log2FC (d0 Pre-BTKi - d120+ BTKi)")
    ax.set_title("D. Cross-Anchor Concordance by Gene Class", fontweight="bold", fontsize=11)
    ax.legend(fontsize=7.5, loc="upper left", frameon=True)

    # Panel E: Inside KEGG_B_CELL_RECEPTOR_SIGNALING_PATHWAY Waterfall
    ax = axes[1, 1]
    kd = kegg_df.sort_values("cohen_d_LN_vs_PB", ascending=True).reset_index(drop=True)
    bar_cols = ["#D62728" if v > 0.5 else ("#1F77B4" if v < -0.5 else "#BFBFBF") for v in kd["cohen_d_LN_vs_PB"]]
    ax.bar(np.arange(len(kd)), kd["cohen_d_LN_vs_PB"], color=bar_cols, width=0.9)
    ax.axhline(0, color="black", lw=0.8)
    ax.axhline(0.5, color="#D62728", ls=":", lw=0.8)
    ax.axhline(-0.5, color="#1F77B4", ls=":", lw=0.8)
    n_up = int((kd["cohen_d_LN_vs_PB"] > 0.5).sum())
    n_flat = int((kd["cohen_d_LN_vs_PB"].abs() <= 0.5).sum())
    n_dn = int((kd["cohen_d_LN_vs_PB"] < -0.5).sum())
    ax.set_title(f"E. Inside KEGG_BCR ({len(kd)} genes): {n_up} UP, {n_flat} Flat, {n_dn} Inverted!", fontweight="bold", fontsize=11)
    ax.set_xlabel("KEGG BCR Pathway Genes (sorted by Paired Cohen's d)")
    ax.set_ylabel("Paired Cohen's d (LN - PB)")
    ax.set_ylim(kd["cohen_d_LN_vs_PB"].min() - 0.65, kd["cohen_d_LN_vs_PB"].max() + 0.75)
    # Label top 3 and bottom 3 clearly
    for idx_r in [0, 1, len(kd)-2, len(kd)-1]:
        y_v = kd.loc[idx_r, "cohen_d_LN_vs_PB"]
        ax.text(idx_r, y_v + (0.08 if y_v >= 0 else -0.08), kd.loc[idx_r, "gene"], fontsize=7.5, rotation=35, ha="center",
                va="bottom" if y_v >= 0 else "top")

    # Panel F: Confounder Leakage Heatmap in GSE111014 scRNA-seq
    ax = axes[1, 2]
    pick_conf = [
        "KEGG_B_CELL_RECEPTOR_SIGNALING_PATHWAY",
        "REACTOME_SIGNALING_BY_THE_B_CELL_RECEPTOR_BCR",
        "HALLMARK_TNFA_SIGNALING_VIA_NFKB",
        "CURATED_Class1_Membership",
        "CURATED_Class2_Positive_Effectors",
        "PROGENy_NFkB",
        "PROGENy_PI3K",
        "PROGENy_Androgen",
        "DoRothEA_BCR_CoreTF_Composite",
    ]
    c_sub = conf_df[conf_df["score_method"].isin(pick_conf)].set_index("score_method")
    c_sub = c_sub.reindex([x for x in pick_conf if x in c_sub.index])
    c_sub.index = [short_map.get(x, x) for x in c_sub.index]
    c_plot = c_sub[["spearman_UMI", "auroc_drop_after_umi_ctrl", "spearman_G2M_phase", "spearman_CXCR4_CD5_egress", "patient_batch_R2"]]
    c_plot.columns = ["UMI Depth\n(rho)", "AUROC Drop\n(UMI Ctrl)", "Cell Cycle\nG2M (rho)", "CXCR4-CD5\nEgress (rho)", "Patient\nBatch (R^2)"]
    sns.heatmap(c_plot, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-0.7, vmax=0.7, ax=ax, linewidths=0.5, cbar_kws={"shrink": 0.8})
    ax.set_title("F. UMI & Confounder Leakage (GSE111014 CLL Cells)", fontweight="bold", fontsize=11)
    ax.set_ylabel("")

    plt.tight_layout()
    out_png = OUT_FIG / "Fig1_phase1_ora_gsea_bias_diagnostic.png"
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"Saved Phase 1 Figure 1 pilot: {out_png}")


def main():
    print("=== Loading Standardized Pilot Datasets ===")
    ad21029 = ad.read_h5ad(PROC_DIR / "GSE21029_cll_ln_bm_pb.h5ad")
    ad111014 = ad.read_h5ad(PROC_DIR / "GSE111014_cll_btki_scrna.h5ad")
    pb111014 = ad.read_h5ad(PROC_DIR / "GSE111014_cll_pseudobulk.h5ad")

    gene_sets = load_all_gene_sets()
    col_net, dor_net = load_collectri_dorothea()

    # 1. Paired DE on both anchors
    de21, X21_col, meta21_col = compute_de_gse21029(ad21029)
    de11, cll11_bal = compute_de_gse111014(ad111014, pb111014)
    de21.to_csv(OUT_TAB / "GSE21029_DE_LN_vs_PB.tsv", sep="\t")
    de11.to_csv(OUT_TAB / "GSE111014_DE_CLL_d0_vs_d120plus.tsv", sep="\t")

    # 2. ORA & GSEA on both anchors (fc_thresh=0.15 on GSE21029 MAS5-VST ~log10 scale ~= 0.5 log2FC)
    ora21, gsea21 = run_ora_and_gsea(de21, gene_sets, "GSE21029_LN_vs_PB", fc_thresh=0.15)
    ora11, gsea11 = run_ora_and_gsea(de11, gene_sets, "GSE111014_CLL_d0_vs_d120plus", min_det_frac=0.01, fc_thresh=0.5)
    ora_all = pd.concat([ora21, ora11], ignore_index=True)
    gsea_all = pd.concat([gsea21, gsea11], ignore_index=True)
    ora_all.to_csv(OUT_TAB / "phase1_ORA_results.tsv", sep="\t", index=False)
    gsea_all.to_csv(OUT_TAB / "phase1_GSEA_results.tsv", sep="\t", index=False)

    print("\n=== KEY GSEA RESULTS (Active BCR > Inactive/Blocked) ===")
    cols_show = ["anchor", "gene_set", "gsea_nes", "gsea_pval", "gsea_fdr"]
    print(gsea_all[gsea_all["gene_set"].str.contains("B_CELL_RECEPTOR|BCR|NFKB|PI3K|MYC_TARGETS_V1|CURATED")][cols_show].to_string(index=False))

    # 3. Sample-level & Single-Cell scoring (ssGSEA, AUCell, PROGENy, CollecTRI, DoRothEA)
    m21 = meta21_col["compartment"].isin(["LN", "PB"]).values
    X21_lnpb = X21_col.loc[m21]
    y21 = (meta21_col.loc[m21, "compartment"] == "LN").astype(int).values
    p21 = meta21_col.loc[m21, "patient_id"].values

    # Single-cell balanced CLL matrix (keep genes expressed in >= 1% cells to keep ssGSEA/AUCell crisp & fast)
    X11_full = cll11_bal.X.toarray() if sp.issparse(cll11_bal.X) else np.asarray(cll11_bal.X)
    det_mask = (X11_full > 0).mean(axis=0) >= 0.01
    X11_df = pd.DataFrame(X11_full[:, det_mask], index=cll11_bal.obs_names, columns=cll11_bal.var_names[det_mask])
    y11 = (cll11_bal.obs["timepoint_group"] == "d0_PreBTKi").astype(int).values
    p11 = cll11_bal.obs["patient_id"].values

    # Pseudobulk matrix for GSE111014 d0 vs d120+
    m11_pb = pb111014.obs["timepoint_group"].isin(["d0_PreBTKi", "d120plus_SteadyBTKi"]).values
    X11_pb_df = pd.DataFrame(pb111014.X[m11_pb], index=pb111014.obs_names[m11_pb], columns=pb111014.var_names)
    y11_pb = (pb111014.obs.loc[m11_pb, "timepoint_group"] == "d0_PreBTKi").astype(int).values
    p11_pb = pb111014.obs.loc[m11_pb, "patient_id"].values

    print(f"\nScoring ssGSEA & AUCell on GSE21029 ({X21_lnpb.shape}) and GSE111014 balanced CLL cells ({X11_df.shape})...")
    ss21 = score_ssgsea_fast(X21_lnpb, gene_sets)
    au21 = score_aucell_fast(X21_lnpb, gene_sets)
    ss11 = score_ssgsea_fast(X11_df, gene_sets)
    au11 = score_aucell_fast(X11_df, gene_sets)

    prog21, prog_pathways = score_progeny(X21_lnpb)
    prog11, _ = score_progeny(X11_df)
    print(f"PROGENy 14 pathways verified: {prog_pathways} -> BCR present? {'BCR' in prog_pathways}")

    target_tfs = ["NFKB1", "RELA", "REL", "RELB", "IRF4", "MYC", "EGR1", "EGR2", "NFATC1", "NFATC2", "JUN", "FOS", "FOXO1", "STAT1", "STAT5A"]
    col21 = score_tf_regulons(X21_lnpb, col_net, "CollecTRI", target_tfs)
    col11 = score_tf_regulons(X11_df, col_net, "CollecTRI", target_tfs)
    dor21 = score_tf_regulons(X21_lnpb, dor_net, "DoRothEA", target_tfs)
    dor11 = score_tf_regulons(X11_df, dor_net, "DoRothEA", target_tfs)

    bench_parts = [
        eval_scores(ss21, y21, p21, "GSE21029_LN_vs_PB", "ssGSEA"),
        eval_scores(au21, y21, p21, "GSE21029_LN_vs_PB", "AUCell"),
        eval_scores(prog21, y21, p21, "GSE21029_LN_vs_PB", "PROGENy"),
        eval_scores(col21, y21, p21, "GSE21029_LN_vs_PB", "CollecTRI"),
        eval_scores(dor21, y21, p21, "GSE21029_LN_vs_PB", "DoRothEA"),
        eval_scores(ss11, y11, p11, "GSE111014_CLL_d0_vs_d120plus", "ssGSEA"),
        eval_scores(au11, y11, p11, "GSE111014_CLL_d0_vs_d120plus", "AUCell"),
        eval_scores(prog11, y11, p11, "GSE111014_CLL_d0_vs_d120plus", "PROGENy"),
        eval_scores(col11, y11, p11, "GSE111014_CLL_d0_vs_d120plus", "CollecTRI"),
        eval_scores(dor11, y11, p11, "GSE111014_CLL_d0_vs_d120plus", "DoRothEA"),
    ]
    lin_df = run_lasso_elasticnet_baselines(X21_lnpb, y21, p21, X11_df, y11, p11, X11_pb_df, y11_pb, p11_pb)
    bench_parts.append(lin_df)
    bench_all = pd.concat(bench_parts, ignore_index=True)
    bench_all.to_csv(OUT_TAB / "phase1_baseline_benchmark_leaderboard.tsv", sep="\t", index=False)

    # 4. Three-Class Gene Behavior Deconstruction
    kegg_bcr = gene_sets.get("KEGG_B_CELL_RECEPTOR_SIGNALING_PATHWAY", [])
    df3, sum3, kegg_df = analyze_three_classes(de21, de11, kegg_bcr)
    df3.to_csv(OUT_TAB / "phase1_three_class_genes_detail.tsv", sep="\t", index=False)
    sum3.to_csv(OUT_TAB / "phase1_three_class_genes_summary.tsv", sep="\t", index=False)
    kegg_df.to_csv(OUT_TAB / "phase1_kegg_bcr_gene_breakdown.tsv", sep="\t", index=False)
    print("\n=== THREE-CLASS GENE BEHAVIOR SUMMARY ===")
    print(sum3.to_string(index=False))

    # Mann-Whitney U test: Class2_Positive_Effectors vs Class1_Membership
    c1_21 = df3.loc[df3["gene_class"]=="Class1_Membership", "cohen_d_LN_vs_PB"].dropna()
    c2_21 = df3.loc[df3["gene_class"]=="Class2_Positive_Effectors", "cohen_d_LN_vs_PB"].dropna()
    c3a_21 = df3.loc[df3["gene_class"]=="Class3a_Induced_NegFeedback", "cohen_d_LN_vs_PB"].dropna()
    p_c2_vs_c1_21 = stats.mannwhitneyu(c2_21, c1_21, alternative="greater").pvalue
    p_c3a_vs_c1_21 = stats.mannwhitneyu(c3a_21, c1_21, alternative="greater").pvalue
    print(f"GSE21029 Mann-Whitney U (Cohen's d): Positive_Effectors > Membership p={p_c2_vs_c1_21:.2e}; Induced_NegFeedback > Membership p={p_c3a_vs_c1_21:.2e}")

    # 5. Confounder leakage in GSE111014 balanced CLL cells (including UMI-residualized AUROC!)
    comb_scores_11 = pd.concat([ss11, prog11, col11, dor11], axis=1)
    conf_df = compute_confounder_leakage(comb_scores_11, cll11_bal.obs, y11)
    conf_df.to_csv(OUT_TAB / "phase1_GSE111014_confounder_leakage.tsv", sep="\t", index=False)

    # 6. Plot Figure 1 pilot
    make_figure1_pilot(gsea_all, bench_all, df3, kegg_df, conf_df)
    print("\n=== PHASE 1 BENCHMARK & DIAGNOSTIC COMPLETE ===")


if __name__ == "__main__":
    main()
