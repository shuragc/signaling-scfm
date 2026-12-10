"""
Phase 2 Step 1: Standardize ALL CLL Multi-Source Causal Anchors + External Validation Cohorts
Produces clean, patient-isolated, HGNC-harmonized .h5ad files in data/processed/:
  1. GSE39411_cll_antiIgM_microarray.h5ad  (Vallat 2013, GPL570, n=152: 88 clean paired CLL + 48 Healthy B + 16 RNAi)
  2. GSE130385_cll_antiIgM_rnaseq.h5ad     (Primary U-CLL Bulk RNA-seq time-course, n=54: 6 patients x 9 timepoints T0..96h)
  3. GSE52774_cll_antiIgM_agilent.h5ad     (B-CLL immobilized anti-IgM microarray, GPL6480, n=32)
  4. GSE152469_cll_btki_citeseq.h5ad       (Cadot 2020 independent longitudinal ibrutinib CITE-seq: M0/M3/M27 + ADT CD69/CD19/CD5)
  5. GSE10846_dlbcl_abc_gcb.h5ad           (Lenz 2008 blind external cross-disease DLBCL transfer: ABC vs GCB, GPL570, n=420)
"""
import os
import gzip
import re
import tarfile
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scanpy as sc
import anndata as ad

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_CLL = PROJECT_ROOT / "data" / "raw" / "cll"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
META_DIR = PROJECT_ROOT / "data" / "metadata"
WAREHOUSE = Path(os.environ.get("SIGNALING_SCFM_DATA_WAREHOUSE", str(Path(__file__).resolve().parents[1] / "data" / "external_warehouse")))

GPL570_PATH = WAREHOUSE / "GPL570" / "非测序数据" / "GPL570.annot.gz"
GPL6480_PATH = PROJECT_ROOT / "data" / "non_sequencing" / "platform_annotations" / "GPL6480.annot.gz"
GSE10846_MAT = WAREHOUSE / "GSE10846" / "测序数据" / "GSE10846_series_matrix.txt.gz"
GSE10846_CLIN = WAREHOUSE / "GSE10846" / "非测序数据" / "GSE10846_GEO_clinical_table.tsv"

PROC_DIR.mkdir(parents=True, exist_ok=True)
META_DIR.mkdir(parents=True, exist_ok=True)

BCR_POS_EFFECTORS = [
    "CCL3", "CCL4", "EGR1", "EGR2", "EGR3", "MYC", "CCND2", "BCL2A1",
    "IRF4", "CD83", "CD69", "ICAM1", "CD86", "NFKB2", "RELB", "BIRC3",
    "TRAF1", "MARCKS", "IL4I1", "JUNB", "FOSB", "FOS", "JUN", "IER2",
    "IER3", "NR4A1", "NR4A2", "NR4A3", "PIM2", "PIM3", "GADD45B", "BTG2",
]

# Tirosh cell-cycle gene sets (same as Phase 1 script 10)
S_GENES = [
    "MCM5", "PCNA", "TYMS", "FEN1", "MCM2", "MCM4", "RRM1", "UNG", "GINS2", "MCM6",
    "CDCA7", "DTL", "PRIM1", "UHRF1", "MLF1IP", "HELLS", "RFC2", "RPA2", "NASP", "RAD51AP1",
    "GMNN", "WDR76", "SLBP", "CCNE2", "UBR7", "POLD3", "MSH2", "ATAD2", "RAD51", "RRM2",
    "CDC45", "CDC6", "EXO1", "TIPIN", "DSCC1", "BLM", "CASP8AP2", "USP1", "CLSPN", "POLA1",
    "CHAF1B", "BRIP1", "E2F8",
]
G2M_GENES = [
    "HMGB2", "CDK1", "NUSAP1", "UBE2C", "BIRC5", "TPX2", "TOP2A", "NDC80", "CKS2", "NUF2",
    "CKS1B", "MKI67", "TMPO", "CENPF", "TACC3", "FAM64A", "SMC4", "CCNB2", "CKAP2L", "CKAP2",
    "AURKB", "BUB1", "KIF11", "ANP32E", "TUBB4B", "GTSE1", "KIF20B", "HJURP", "CDCA3", "HN1",
    "CDC20", "TTK", "CDC25C", "KIF2C", "RANGAP1", "NCAPD2", "DLGAP5", "CDCA2", "CDCA8", "ECT2",
    "KIF23", "HMMR", "AURKA", "PSRC1", "ANLN", "LBR", "CKAP5", "CENPE", "CTCF", "NEK2",
    "G2E3", "GAS2L3", "CBX5", "CENPA",
]


def load_gpl_annot(path: Path) -> dict:
    """Parse GEO .annot.gz into probe_id -> clean HGNC symbol (unambiguous first symbol)."""
    p2g = {}
    with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
        in_tbl = False
        idx_id, idx_sym = 0, 2
        for line in f:
            if line.startswith("!platform_table_begin"):
                in_tbl = True
                hdr = f.readline().rstrip("\r\n").split("\t")
                idx_id = hdr.index("ID")
                idx_sym = hdr.index("Gene symbol")
                continue
            if line.startswith("!platform_table_end"):
                break
            if not in_tbl:
                continue
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) <= max(idx_id, idx_sym):
                continue
            pid = parts[idx_id].strip()
            raw_sym = parts[idx_sym].strip()
            if not raw_sym or raw_sym in ("---", "NA"):
                continue
            # Prefer unambiguous probes; if /// take first non-empty HGNC symbol only if unique
            syms = [s.strip() for s in raw_sym.split("///") if s.strip()]
            if len(syms) == 1:
                p2g[pid] = syms[0]
            elif len(syms) > 1:
                # Keep first symbol only if probe doesn't conflict; better: take first clean symbol
                p2g[pid] = syms[0]
    return p2g


def parse_geo_series_matrix(path: Path):
    """Parse GEO series_matrix.txt.gz -> (meta_df indexed by GSM, expr_df probes x GSM)."""
    meta = {}
    sample_ids = []
    data_lines = []
    in_tbl = False
    with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                in_tbl = True
                continue
            if line.startswith("!series_matrix_table_end"):
                in_tbl = False
                break
            if in_tbl:
                data_lines.append(line)
                continue
            if line.startswith("!Sample_"):
                parts = [x.strip().strip('"') for x in line.rstrip("\r\n").split("\t")]
                k = parts[0]
                if k == "!Sample_geo_accession":
                    sample_ids = parts[1:]
                else:
                    if k in meta:
                        k = f"{k}_{sum(1 for kk in meta if kk.startswith(k))}"
                    meta[k] = parts[1:]
    meta_df = pd.DataFrame(meta, index=sample_ids)
    meta_df.index.name = "gsm_id"
    if len(data_lines) <= 1:
        return meta_df, pd.DataFrame()
    hdr = [x.strip().strip('"') for x in data_lines[0].rstrip("\r\n").split("\t")]
    probes = []
    mat = []
    for ln in data_lines[1:]:
        parts = ln.rstrip("\r\n").split("\t")
        probes.append(parts[0].strip('"'))
        vals = [float(x) if x not in ("", "null", "NA", "NaN") else np.nan for x in parts[1:]]
        mat.append(vals)
    expr_df = pd.DataFrame(np.array(mat, dtype=np.float32), index=probes, columns=hdr[1:])
    return meta_df, expr_df


def collapse_probes_to_genes(expr_df: pd.DataFrame, p2g: dict) -> pd.DataFrame:
    """Collapse probes to HGNC symbols keeping the highest-mean-expression probe per gene."""
    genes = pd.Series({p: p2g[p] for p in expr_df.index if p in p2g})
    sub = expr_df.loc[genes.index].copy()
    # Impute rare NaNs with row median
    if sub.isna().any().any():
        row_med = sub.median(axis=1)
        sub = sub.T.fillna(row_med).T
    means = sub.mean(axis=1)
    tmp = pd.DataFrame({"probe": sub.index, "gene": genes.values, "mean": means.values})
    best_probes = tmp.sort_values("mean", ascending=False).drop_duplicates("gene")["probe"].values
    out = sub.loc[best_probes].copy()
    out.index = genes.loc[best_probes].values
    out = out[~out.index.duplicated(keep="first")]
    return out  # genes x samples


def quick_effector_delta(adata: ad.AnnData, mask_hi: np.ndarray, mask_lo: np.ndarray) -> float:
    eff = [g for g in BCR_POS_EFFECTORS if g in adata.var_names]
    if not eff:
        return np.nan
    X = adata[:, eff].X
    if sp.issparse(X):
        X = X.toarray()
    s = np.asarray(X, dtype=np.float64).mean(axis=1)
    return float(s[mask_hi].mean() - s[mask_lo].mean())


def standardize_gse39411(gpl570: dict):
    print("\n=== [1/5] Standardizing GSE39411 (Vallat 2013 in vitro anti-IgM, GPL570) ===")
    meta, expr = parse_geo_series_matrix(RAW_CLL / "GSE39411" / "GSE39411_series_matrix.txt.gz")
    gene_expr = collapse_probes_to_genes(expr, gpl570)  # genes x samples (linear MAS5/RMA intensity)
    X_lin = np.maximum(gene_expr.T.values.astype(np.float32), 0.0)
    X_log2 = np.log2(X_lin + 1.0).astype(np.float32)

    obs = pd.DataFrame(index=gene_expr.columns)
    obs["title"] = meta.loc[obs.index, "!Sample_title"]
    obs["disease_group"] = meta.loc[obs.index, "!Sample_characteristics_ch1"].str.replace("cell classification: ", "", regex=False)
    obs["cell_type"] = np.where(
        meta.loc[obs.index, "!Sample_characteristics_ch1_1"].str.contains("Healthy", case=False),
        "Healthy_B", "CLL"
    )
    obs["condition"] = meta.loc[obs.index, "!Sample_characteristics_ch1_2"].str.extract(r":\s*(US|S)$")[0]
    obs["timepoint_min"] = meta.loc[obs.index, "!Sample_characteristics_ch1_3"].str.extract(r"T(\d+)")[0].astype(int)
    obs["transfection"] = meta.loc[obs.index, "!Sample_characteristics_ch1_4"].str.replace("transfected with: ", "", regex=False)
    # Extract subject/patient ID from title (e.g. "subject N1_" or "patient UM4_" or "patient M1_")
    obs["patient_id"] = obs["title"].str.extract(r"(?:subject|patient)\s+([A-Za-z0-9\-]+)")[0].fillna("UNK")
    obs["patient_id"] = "GSE39411_" + obs["patient_id"].astype(str)
    obs["is_clean_cll_stim"] = (obs["cell_type"] == "CLL") & (obs["transfection"] == "none")
    obs["is_clean_all_stim"] = obs["transfection"] == "none"
    obs["bcr_active"] = (obs["condition"] == "S").astype(int)

    adata = ad.AnnData(X=X_log2, obs=obs, var=pd.DataFrame(index=gene_expr.index))
    adata.layers["linear"] = X_lin
    adata.write_h5ad(PROC_DIR / "GSE39411_cll_antiIgM_microarray.h5ad")

    m_cll = obs["is_clean_cll_stim"].values
    d_eff = quick_effector_delta(adata, m_cll & (obs["bcr_active"].values == 1), m_cll & (obs["bcr_active"].values == 0))
    print(f"  Saved GSE39411: shape={adata.shape}, clean CLL={m_cll.sum()} ({obs.loc[m_cll, 'patient_id'].nunique()} pts), "
          f"clean HealthyB={((obs['cell_type']=='Healthy_B')&(obs['transfection']=='none')).sum()}, "
          f"CLL BCR effector delta(log2)={d_eff:+.3f}")
    return {
        "cohort": "GSE39411", "role": "Anchor_InVitro_antiIgM_Microarray", "platform": "Affymetrix_GPL570",
        "n_samples_or_cells": int(adata.n_obs), "n_clean_primary": int(m_cll.sum()),
        "n_patients": int(obs.loc[m_cll, "patient_id"].nunique()), "n_genes": int(adata.n_vars),
        "bcr_effector_delta": round(d_eff, 4),
    }


def standardize_gse130385():
    print("\n=== [2/5] Standardizing GSE130385 (Primary U-CLL anti-IgM Time-Course RNA-seq) ===")
    meta, _ = parse_geo_series_matrix(RAW_CLL / "GSE130385" / "GSE130385_series_matrix.txt.gz")
    df_raw = pd.read_csv(RAW_CLL / "GSE130385" / "GSE130385_Raw_counts.csv.gz", sep=";", index_col=0)
    # Clean duplicated gene symbols if any
    df_raw = df_raw[~df_raw.index.isna()]
    df_raw.index = df_raw.index.astype(str).str.strip()
    df_raw = df_raw.groupby(df_raw.index).sum()

    # Align metadata by !Sample_title (matches column names CLL_P1_0 .. CLL_NP3_8)
    meta_by_title = meta.set_index("!Sample_title")
    common = [c for c in df_raw.columns if c in meta_by_title.index]
    df_raw = df_raw[common]
    m_sub = meta_by_title.loc[common]

    counts = df_raw.T.values.astype(np.float32)  # samples x genes
    lib = counts.sum(axis=1, keepdims=True)
    log_cp10k = np.log1p(counts / np.maximum(lib, 1.0) * 1e4).astype(np.float32)

    obs = pd.DataFrame(index=common)
    obs["gsm_id"] = m_sub.index.map(lambda x: meta.index[meta["!Sample_title"] == x][0])
    obs["patient_id"] = ["GSE130385_" + "_".join(c.split("_")[:2]) for c in common]
    obs["timepoint_idx"] = [int(c.split("_")[-1]) for c in common]
    obs["time_label"] = m_sub["!Sample_characteristics_ch1_7"].str.replace("time after stimulation: ", "", regex=False).values
    hour_map = {"T0": 0.0, "1h": 1.0, "1h30": 1.5, "3h30": 3.5, "6h30": 6.5, "12h": 12.0, "24h": 24.0, "48h": 48.0, "96h": 96.0}
    obs["hours"] = obs["time_label"].map(hour_map).astype(float)
    obs["is_stimulated"] = (obs["timepoint_idx"] > 0).astype(int)
    obs["is_acute_stim"] = obs["hours"].isin([1.0, 1.5, 3.5, 6.5, 12.0]).astype(int)
    obs["total_counts"] = lib.ravel()

    adata = ad.AnnData(X=log_cp10k, obs=obs, var=pd.DataFrame(index=df_raw.index))
    adata.layers["counts"] = counts
    adata.write_h5ad(PROC_DIR / "GSE130385_cll_antiIgM_rnaseq.h5ad")

    # Verify timecourse effector trajectory T0 vs 1h..96h
    eff = [g for g in BCR_POS_EFFECTORS if g in adata.var_names]
    eff_mean = adata[:, eff].X.mean(axis=1)
    obs_tmp = obs.copy(); obs_tmp["eff"] = eff_mean
    traj = obs_tmp.groupby("hours")["eff"].mean().round(3).to_dict()
    d_acute = float(eff_mean[obs["is_acute_stim"].values == 1].mean() - eff_mean[obs["hours"].values == 0.0].mean())
    print(f"  Saved GSE130385: shape={adata.shape}, patients={obs['patient_id'].nunique()}, acute(1-12h) vs T0 delta={d_acute:+.3f}")
    print(f"  BCR effector trajectory by hours: {traj}")
    return {
        "cohort": "GSE130385", "role": "Anchor_InVitro_antiIgM_RNAseq", "platform": "IonProton_RNAseq_GPL17303",
        "n_samples_or_cells": int(adata.n_obs), "n_clean_primary": int((obs["hours"].isin([0.0, 1.0, 1.5, 3.5, 6.5, 12.0])).sum()),
        "n_patients": int(obs["patient_id"].nunique()), "n_genes": int(adata.n_vars),
        "bcr_effector_delta": round(d_acute, 4),
    }


def standardize_gse52774(gpl6480: dict):
    print("\n=== [3/5] Standardizing GSE52774 (Primary B-CLL Immobilized anti-IgM, GPL6480) ===")
    meta, expr = parse_geo_series_matrix(RAW_CLL / "GSE52774" / "GSE52774_series_matrix.txt.gz")
    gene_expr = collapse_probes_to_genes(expr, gpl6480)
    X = gene_expr.T.values.astype(np.float32)  # Already log2-scale Agilent normalized ratios
    # Shift per-sample min for positive linear proxy (2^x)
    X_lin = np.power(2.0, np.clip(X, -10, 20)).astype(np.float32)

    obs = pd.DataFrame(index=gene_expr.columns)
    obs["title"] = meta.loc[obs.index, "!Sample_title"]
    obs["treatment"] = meta.loc[obs.index, "!Sample_characteristics_ch1_3"].str.replace("treatment: ", "", regex=False)
    obs["bcr_active"] = obs["treatment"].str.contains("anti-IgM", case=False).astype(int)
    # Extract replicate pair ID (rep1..rep16)
    obs["patient_id"] = "GSE52774_" + obs["title"].str.extract(r"(rep\d+)")[0].fillna(obs.index.to_series())

    adata = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=gene_expr.index))
    adata.layers["linear"] = X_lin
    adata.write_h5ad(PROC_DIR / "GSE52774_cll_antiIgM_agilent.h5ad")

    d_eff = quick_effector_delta(adata, obs["bcr_active"].values == 1, obs["bcr_active"].values == 0)
    print(f"  Saved GSE52774: shape={adata.shape}, stimulated={obs['bcr_active'].sum()}/{len(obs)}, BCR effector delta={d_eff:+.3f}")
    return {
        "cohort": "GSE52774", "role": "Anchor_InVitro_antiIgM_Agilent", "platform": "Agilent_GPL6480",
        "n_samples_or_cells": int(adata.n_obs), "n_clean_primary": int(adata.n_obs),
        "n_patients": int(obs["patient_id"].nunique()), "n_genes": int(adata.n_vars),
        "bcr_effector_delta": round(d_eff, 4),
    }


def standardize_gse152469():
    print("\n=== [4/5] Standardizing GSE152469 (Cadot 2020 Independent Longitudinal Ibrutinib CITE-seq) ===")
    tar_path = RAW_CLL / "GSE152469" / "GSE152469_RAW.tar"
    samples = [
        ("M0_PreBTKi", "GSM4616298_Exp_UMI_CLL_CPT1_M0.tsv.gz", "GSM4616298_Ab_CLL_CPT1_M0.csv.gz", 0),
        ("M3_SteadyBTKi", "GSM4616299_Exp_UMI_CLL_CPT1_M3.tsv.gz", "GSM4616299_Ab_CLL_CPT1_M3.csv.gz", 90),
        ("M27_RelapseBTKi", "GSM4616300_Exp_UMI_CLL_CPT1_M27.tsv.gz", "GSM4616300_Ab_CLL_CPT1_M27.csv.gz", 810),
    ]
    adatas = []
    with tarfile.open(tar_path, "r") as tf:
        for tp_lbl, exp_name, ab_name, days in samples:
            with gzip.open(tf.extractfile(exp_name), "rt", encoding="utf-8") as f:
                df_exp = pd.read_csv(f, sep="\t", index_col=0)
            with gzip.open(tf.extractfile(ab_name), "rt", encoding="utf-8") as f:
                df_ab = pd.read_csv(f, sep="\t", index_col=0)
            # Align barcodes (strip trailing -1 from RNA index to match Ab barcode)
            rna_bc_clean = df_exp.index.str.replace(r"-1$", "", regex=True)
            df_exp.index = rna_bc_clean
            common_bc = df_exp.index.intersection(df_ab.index)
            df_exp = df_exp.loc[common_bc]
            df_ab = df_ab.loc[common_bc]

            X_sp = sp.csr_matrix(df_exp.values.astype(np.float32))
            obs = pd.DataFrame(index=common_bc)
            obs["patient_id"] = "GSE152469_CPT1"
            obs["timepoint_group"] = tp_lbl
            obs["btki_days"] = days
            for col in df_ab.columns:
                obs[f"adt_{col}"] = df_ab[col].values.astype(np.float32)
            a = ad.AnnData(X=X_sp, obs=obs, var=pd.DataFrame(index=df_exp.columns))
            adatas.append(a)

    adata = ad.concat(adatas, join="inner")
    adata.layers["counts"] = adata.X.copy()
    adata.var["mt"] = adata.var_names.str.upper().str.startswith("MT-")
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], inplace=True)
    # Standard QC
    keep = (adata.obs["n_genes_by_counts"] >= 200) & (adata.obs["pct_counts_mt"] < 20.0) & (adata.obs["total_counts"] >= 400)
    adata = adata[keep].copy()

    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

    # Cell cycle + CXCR4/CD5 egress index
    s_present = [g for g in S_GENES if g in adata.var_names]
    g2m_present = [g for g in G2M_GENES if g in adata.var_names]
    sc.tl.score_genes_cell_cycle(adata, s_genes=s_present, g2m_genes=g2m_present)
    cxcr4 = adata[:, "CXCR4"].X.toarray().ravel() if "CXCR4" in adata.var_names else np.zeros(adata.n_obs)
    cd5 = adata[:, "CD5"].X.toarray().ravel() if "CD5" in adata.var_names else np.zeros(adata.var_names)
    adata.obs["cxcr4_cd5_egress_index"] = (cxcr4 - cd5).astype(np.float32)

    # Purify CLL B cells using CITE-seq ADT surface proteins (CD19 high, CD3/CD14 low) + RNA CD79A/MS4A1
    adt_cd19 = np.log1p(adata.obs["adt_CD19"].values)
    adt_cd3 = np.log1p(adata.obs["adt_CD3"].values)
    adt_cd14 = np.log1p(adata.obs["adt_CD14"].values)
    adt_cd5 = np.log1p(adata.obs["adt_CD5"].values)
    adata.obs["is_cll_cell"] = (adt_cd19 > 2.5) & (adt_cd3 < 3.5) & (adt_cd14 < 2.5)

    adata.write_h5ad(PROC_DIR / "GSE152469_cll_btki_citeseq.h5ad")

    cll_obs = adata.obs[adata.obs["is_cll_cell"]]
    print(f"  Saved GSE152469: total QC cells={adata.n_obs}, purified CLL={len(cll_obs)}")
    print("  CLL summary by timepoint (n, median UMI, median ADT_CD69 surface activation protein):")
    print(cll_obs.groupby("timepoint_group")[["total_counts", "n_genes_by_counts", "adt_CD69", "adt_CD19", "adt_CD5"]].agg(["count", "median"]).iloc[:, [0, 1, 3, 5, 7]].to_string())
    m_m0 = adata.obs["is_cll_cell"].values & (adata.obs["timepoint_group"].values == "M0_PreBTKi")
    m_m3 = adata.obs["is_cll_cell"].values & (adata.obs["timepoint_group"].values == "M3_SteadyBTKi")
    d_eff = quick_effector_delta(adata, m_m0, m_m3)
    print(f"  CLL M0 vs M3 BCR effector delta={d_eff:+.3f}")
    return {
        "cohort": "GSE152469", "role": "Independent_External_BTKi_CITEseq", "platform": "10x_CITEseq_GPL21697",
        "n_samples_or_cells": int(adata.n_obs), "n_clean_primary": int(len(cll_obs)),
        "n_patients": 1, "n_genes": int(adata.n_vars),
        "bcr_effector_delta": round(d_eff, 4),
    }


def standardize_gse10846_dlbcl(gpl570: dict):
    print("\n=== [5/5] Standardizing GSE10846 (Blind External Cross-Disease Transfer: ABC vs GCB DLBCL) ===")
    meta, expr = parse_geo_series_matrix(GSE10846_MAT)
    gene_expr = collapse_probes_to_genes(expr, gpl570)
    # GSE10846 series_matrix is already log2 MAS5-normalized (~4..15)
    X_log2 = gene_expr.T.values.astype(np.float32)
    X_lin = np.power(2.0, np.clip(X_log2, 0.0, 20.0)).astype(np.float32)

    clin = pd.read_csv(GSE10846_CLIN, sep="\t").set_index("Sample_geo_accession")
    obs = pd.DataFrame(index=gene_expr.columns)
    info = clin.loc[obs.index, "char_Clinical_info"].fillna("")
    obs["dlbcl_subtype"] = info.str.extract(r"Final microarray diagnosis:\s*([^|]+)")[0].str.strip().fillna("NA")
    obs["chemo"] = info.str.extract(r"Chemotherapy:\s*([^|]+)")[0].str.strip().fillna("NA")
    obs["os_status"] = info.str.extract(r"Follow up status:\s*([^|]+)")[0].str.strip().fillna("NA")
    obs["os_years"] = pd.to_numeric(info.str.extract(r"Follow up years:\s*([^|]+)")[0].str.strip(), errors="coerce")
    obs["is_abc_vs_gcb"] = obs["dlbcl_subtype"].isin(["ABC DLBCL", "GCB DLBCL"])
    obs["is_abc"] = (obs["dlbcl_subtype"] == "ABC DLBCL").astype(int)

    adata = ad.AnnData(X=X_log2, obs=obs, var=pd.DataFrame(index=gene_expr.index))
    adata.layers["linear"] = X_lin
    adata.write_h5ad(PROC_DIR / "GSE10846_dlbcl_abc_gcb.h5ad")

    m_sub = obs["is_abc_vs_gcb"].values
    d_eff = quick_effector_delta(adata, obs["dlbcl_subtype"].values == "ABC DLBCL", obs["dlbcl_subtype"].values == "GCB DLBCL")
    print(f"  Saved GSE10846: shape={adata.shape}, subtype counts={obs['dlbcl_subtype'].value_counts().to_dict()}, ABC vs GCB BCR effector delta={d_eff:+.3f}")
    return {
        "cohort": "GSE10846", "role": "Blind_CrossDisease_DLBCL_ABC_vs_GCB", "platform": "Affymetrix_GPL570",
        "n_samples_or_cells": int(adata.n_obs), "n_clean_primary": int(m_sub.sum()),
        "n_patients": int(m_sub.sum()), "n_genes": int(adata.n_vars),
        "bcr_effector_delta": round(d_eff, 4),
    }


def main():
    print("Loading GPL570 & GPL6480 probe-to-HGNC maps...")
    gpl570 = load_gpl_annot(GPL570_PATH)
    gpl6480 = load_gpl_annot(GPL6480_PATH)
    print(f"  GPL570 probes mapped: {len(gpl570)}, GPL6480 probes mapped: {len(gpl6480)}")

    summary = [
        standardize_gse39411(gpl570),
        standardize_gse130385(),
        standardize_gse52774(gpl6480),
        standardize_gse152469(),
        standardize_gse10846_dlbcl(gpl570),
    ]
    df_sum = pd.DataFrame(summary)
    df_sum.to_csv(META_DIR / "cll_phase2_anchors_summary.tsv", sep="\t", index=False)
    print("\n=== PHASE 2 CLL ANCHORS & EXTERNAL COHORTS SUMMARY ===")
    print(df_sum.to_string(index=False))


if __name__ == "__main__":
    main()
