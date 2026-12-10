"""
MPN JAK-STAT Phase 1: Traditional Method Bias Diagnostic & 3-Class Gene Behavior Audit (Pure CPU)
Quantifies across ALL MPN causal anchors + Orthogonal STAT5 (rhEPO) & STAT1 (IFN-beta) + Cross-Disease CML:
  1. 3-Class Gene Decomposition:
     - Class 1: Canonical JAK-STAT Pathway Membership (JAK1/2/3, TYK2, STAT1/2/3/5A/5B, EPOR, MPL, CSF3R...)
     - Class 2: Positive STAT5 / JAK2 Effector Targets (PIM1, PIM2, OSM, CCND1, CCND2, BCL2L1, MYC, ID1, NFIL3, GATA1, HBA2, ALAS2...)
     - Class 3: Negative-Feedback Inhibitors (SOCS1, SOCS2, SOCS3, CISH, PTPN1, PTPN6, DUSP1, DUSP6, PIAS1, PIAS3...)
     - Plus Orthogonal Class 4: Pure STAT1 / Type-I IFN Targets (ISG15, IFIT1, IFIT2, IFIT3, MX1, OAS1, IFI6, STAT1, IRF7, CXCL10...)
  2. Traditional Benchmark: KEGG_JAK_STAT, PROGENy_JAK-STAT (diagnosing STAT1/IFN confusion!), CollecTRI_STAT5 vs STAT1,
     STAT5_Effectors, NegativeFeedback_SOCS_CISH, and Within-Patient / Cross-Cohort LASSO/ElasticNet!
Outputs:
  results/mpn_jakstat/tables/mpn_phase1_traditional_benchmark.tsv
  results/mpn_jakstat/tables/mpn_phase1_3class_gene_audit.tsv
"""
import os
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import scipy.stats as stats
import anndata as ad
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MPN_DIR = PROJECT_ROOT / "data" / "processed" / "mpn"
WAREHOUSE = Path(os.environ.get("SIGNALING_SCFM_DATA_WAREHOUSE", str(Path(__file__).resolve().parents[1] / "data" / "external_warehouse")))
OUT_TAB = PROJECT_ROOT / "results" / "mpn_jakstat" / "tables"
OUT_TAB.mkdir(parents=True, exist_ok=True)

JAKSTAT_MEMBERSHIP = [
    "JAK1", "JAK2", "JAK3", "TYK2", "STAT1", "STAT2", "STAT3", "STAT4", "STAT5A", "STAT5B", "STAT6",
    "EPOR", "MPL", "CSF3R", "CSF2RA", "CSF2RB", "IL3RA", "IL6R", "IL6ST", "IFNAR1", "IFNAR2", "IFNGR1", "IFNGR2",
]
STAT5_POS_EFFECTORS = [
    "PIM1", "PIM2", "BCL2L1", "CCND1", "CCND2", "MYC", "OSM", "ID1", "NFIL3", "LMO2",
    "GATA1", "KLF1", "ALAS2", "GYPA", "TFRC", "HBA1", "HBA2", "HBB", "CD36", "EGR1", "CCND3", "TRIB3",
]
NEG_FEEDBACK_GENES = [
    "SOCS1", "SOCS2", "SOCS3", "CISH", "PTPN1", "PTPN6", "PTPN11", "DUSP1", "DUSP6", "PIAS1", "PIAS3", "LNK", "SH2B3",
]
STAT1_IFN_TARGETS = [
    "ISG15", "IFIT1", "IFIT2", "IFIT3", "MX1", "MX2", "OAS1", "OAS2", "OAS3", "IFI6",
    "IFI44", "IFI44L", "IRF7", "STAT1", "CXCL10", "RSAD2", "BST2", "EPSTI1", "HERC5", "LY6E",
]


def load_progeny_jakstat():
    df = pd.read_csv(WAREHOUSE / "PROGENy" / "非测序数据" / "PROGENy_top500_weights.csv")
    sub = df[df["pathway"] == "JAK-STAT"]
    return dict(zip(sub["gene"].astype(str), sub["weight"].astype(float)))


def load_collectri_stat(tf_list):
    p = PROJECT_ROOT / "data" / "non_sequencing" / "tf_priors" / "collectri_human.tsv"
    if not p.exists():
        return {}
    df = pd.read_csv(p, sep="\t")
    sc = "source_genesymbol" if "source_genesymbol" in df.columns else df.columns[0]
    tc = "target_genesymbol" if "target_genesymbol" in df.columns else df.columns[1]
    sub = df[df[sc].isin(tf_list)]
    w = {}
    for _, r in sub.iterrows():
        sgn = -1.0 if ("is_inhibition" in df.columns and int(r.get("is_inhibition", 0)) == 1 and int(r.get("is_stimulation", 0)) == 0) else 1.0
        g = str(r[tc])
        w[g] = w.get(g, 0.0) + sgn
    return w


def score_matrix(X_log, genes, prog_js, col_s5, col_s1):
    g2i = {g: i for i, g in enumerate(genes)}
    mu = X_log.mean(axis=0); sd = X_log.std(axis=0)
    Xz = np.where(sd > 1e-6, (X_log - mu) / np.where(sd > 1e-6, sd, 1.0), 0.0)
    def ms(gl):
        ix = [g2i[g] for g in gl if g in g2i]
        return Xz[:, ix].mean(axis=1) if ix else np.zeros(len(X_log))
    def ws(wd):
        ix, wt = [], []
        for g, v in wd.items():
            if g in g2i:
                ix.append(g2i[g]); wt.append(v)
        if not ix: return np.zeros(len(X_log))
        wt = np.array(wt, dtype=np.float64)
        return (Xz[:, ix] @ wt) / (np.abs(wt).sum() + 1e-6)
    return {
        "KEGG_JAKSTAT_Membership": ms(JAKSTAT_MEMBERSHIP),
        "STAT5_PosEffectors": ms(STAT5_POS_EFFECTORS),
        "NegFeedback_SOCS_CISH": ms(NEG_FEEDBACK_GENES),
        "STAT1_IFN_Module": ms(STAT1_IFN_TARGETS),
        "PROGENy_JAK-STAT": ws(prog_js),
        "CollecTRI_STAT5": ws(col_s5),
        "CollecTRI_STAT1": ws(col_s1),
    }


def main():
    prog_js = load_progeny_jakstat()
    col_s5 = load_collectri_stat(["STAT5A", "STAT5B"])
    col_s1 = load_collectri_stat(["STAT1", "STAT2"])

    # Check PROGENy JAK-STAT top positive weights -> quantify how heavily PROGENy is dominated by STAT1/IFN genes!
    top_p = sorted(prog_js.items(), key=lambda x: -x[1])[:25]
    n_ifn_in_top25 = sum(1 for g, _ in top_p if g in set(STAT1_IFN_TARGETS) or g.startswith(("IFI", "ISG", "OAS", "MX", "IRF", "GBP", "CXCL", "STAT1")))
    print(f"PROGENy JAK-STAT top-25 positive weights dominated by IFN/STAT1 genes: {n_ifn_in_top25}/25 -> {[g for g,_ in top_p[:12]]}", flush=True)

    cohorts = []
    # 1. GSE122198 within-patient JAK2_MUT vs JAK2_WT_Patient (MF CD34+ HSPCs)
    a12 = ad.read_h5ad(MPN_DIR / "GSE122198_mpn_3p_targetseq.h5ad")
    m12 = a12.obs["jak2_status"].isin(["JAK2_MUT", "JAK2_WT_Patient"]).values
    cohorts.append(("GSE122198_TARGETseq_IntraPat_JAK2", a12[m12], (a12.obs.loc[m12, "jak2_status"] == "JAK2_MUT").values.astype(int), "JAK2_STAT5_Anchor"))
    # 2. GSE105452 within-patient JAK2_MUT vs JAK2_WT_Patient (FL-TARGET-seq)
    a10 = ad.read_h5ad(MPN_DIR / "GSE105452_mpn_fl_targetseq.h5ad")
    m10 = a10.obs["jak2_status"].isin(["JAK2_MUT", "JAK2_WT_Patient"]).values
    cohorts.append(("GSE105452_FLTARGET_IntraPat_JAK2", a10[m10], (a10.obs.loc[m10, "jak2_status"] == "JAK2_MUT").values.astype(int), "JAK2_STAT5_Anchor"))
    # 3. GSE229712 HEL DMSO (Active JAK2) vs 5 JAK inhibitors (Blocked)
    a22 = ad.read_h5ad(MPN_DIR / "GSE229712_mpn_hel_5jaki_rnaseq.h5ad")
    cohorts.append(("GSE229712_HEL_DMSO_vs_5JAKi", a22, a22.obs["is_dmso"].values.astype(int), "JAKi_Blockade_Anchor"))
    # 4. GSE54644 Bulk MPN Neutrophils (JAK2 Hom/Het vs Normal)
    a54 = ad.read_h5ad(MPN_DIR / "GSE54644_mpn_neutrophil_microarray.h5ad")
    m54 = a54.obs["jak2_dose"].isin([0.0, 1.0, 2.0]).values
    cohorts.append(("GSE54644_MPN_JAK2_vs_Normal", a54[m54], (a54.obs.loc[m54, "jak2_dose"] > 0).values.astype(int), "JAK2_Bulk_Anchor"))
    # 5. GSE136335 Bulk MPN JAK2V617F+ vs Healthy
    a136 = ad.read_h5ad(MPN_DIR / "GSE136335_mpn_jak2_microarray.h5ad")
    cohorts.append(("GSE136335_MPN_JAK2_vs_Healthy", a136, a136.obs["is_jak2_mut"].values.astype(int), "JAK2_Bulk_Anchor"))
    # 6. GSE186294 Human rhEPO in vivo (EPO_Stim vs Baseline -> PURE STAT5!)
    a_epo = ad.read_h5ad(MPN_DIR / "GSE186294_epo_stat5_rnaseq.h5ad")
    m_epo = a_epo.obs["epo_state"].isin(["Baseline", "EPO_Stim"]).values
    cohorts.append(("GSE186294_rhEPO_PureSTAT5", a_epo[m_epo], (a_epo.obs.loc[m_epo, "epo_state"] == "EPO_Stim").values.astype(int), "Orthogonal_STAT5"))
    # 7. GSE96583 Human PBMC IFN-beta (stim vs ctrl -> PURE STAT1 Negative Specificity Control for STAT5!)
    a_ifn = ad.read_h5ad(MPN_DIR / "GSE96583_ifnb_stat1_pbmc_scrna.h5ad")
    cohorts.append(("GSE96583_IFNb_PureSTAT1", a_ifn, a_ifn.obs["is_ifnb_stim"].values.astype(int), "Orthogonal_STAT1"))
    # 8. GSE47927 CML BCR-ABL vs Normal HSPCs (Cross-Disease Zero-Shot STAT5!)
    a_cml = ad.read_h5ad(MPN_DIR / "GSE47927_cml_bcrl_abl_microarray.h5ad")
    cohorts.append(("GSE47927_CML_BCRABL_vs_Normal", a_cml, a_cml.obs["is_cml"].values.astype(int), "CrossDisease_CML"))

    bench_rows = []
    gene_rows = []
    gene_classes = (
        [("Class1_Membership", g) for g in JAKSTAT_MEMBERSHIP] +
        [("Class2_STAT5_Effector", g) for g in STAT5_POS_EFFECTORS] +
        [("Class3_NegFeedback", g) for g in NEG_FEEDBACK_GENES] +
        [("Class4_STAT1_IFN", g) for g in STAT1_IFN_TARGETS]
    )

    for cname, adata, y, role in cohorts:
        X = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X, dtype=np.float32)
        genes = adata.var_names.astype(str).values
        sc = score_matrix(X, genes, prog_js, col_s5, col_s1)
        for mname, sv in sc.items():
            auc = float(roc_auc_score(y, sv))
            # Effect size Cohen's d
            x1, x0 = sv[y == 1], sv[y == 0]
            d = float((x1.mean() - x0.mean()) / (np.sqrt(0.5 * (x1.var() + x0.var())) + 1e-6))
            bench_rows.append({"cohort": cname, "role": role, "method": mname, "n_pos": int(y.sum()), "n_neg": int((1 - y).sum()), "auroc": auc, "cohens_d": d})

        # 3-class + STAT1 per-gene Cohen's d audit
        g2i = {g: i for i, g in enumerate(genes)}
        for cl, g in gene_classes:
            if g in g2i:
                v = X[:, g2i[g]]
                v1, v0 = v[y == 1], v[y == 0]
                d = float((v1.mean() - v0.mean()) / (np.sqrt(0.5 * (v1.var() + v0.var())) + 1e-6))
                gene_rows.append({"cohort": cname, "role": role, "gene_class": cl, "gene": g, "cohens_d": d})

    df_b = pd.DataFrame(bench_rows)
    df_g = pd.DataFrame(gene_rows)
    df_b.to_csv(OUT_TAB / "mpn_phase1_traditional_benchmark.tsv", sep="\t", index=False)
    df_g.to_csv(OUT_TAB / "mpn_phase1_3class_gene_audit.tsv", sep="\t", index=False)

    print("\n================ MPN PHASE 1 TRADITIONAL BENCHMARK (AUROC) ================", flush=True)
    print(df_b.pivot_table(index="cohort", columns="method", values="auroc").round(3).to_string(), flush=True)
    print("\n================ 3-CLASS + STAT1 MEAN COHEN'S d BY COHORT ================", flush=True)
    print(df_g.pivot_table(index="cohort", columns="gene_class", values="cohens_d", aggfunc="mean").round(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
