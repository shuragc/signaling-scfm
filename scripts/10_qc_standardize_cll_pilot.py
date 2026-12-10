"""
Phase 0/1 Pilot: Data QC & Standardization for GSE21029 (CLL LN/BM/PB paired)
and GSE111014 (CLL BTKi longitudinal scRNA-seq).
Produces standardized AnnData (.h5ad) files, cleaned patient-level metadata,
and quantitative QC tables + diagnostic plots.
"""
import gzip
import os
import re
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp
import anndata as ad
import scanpy as sc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WAREHOUSE = Path(os.environ.get("SIGNALING_SCFM_DATA_WAREHOUSE", str(Path(__file__).resolve().parents[1] / "data" / "external_warehouse")))

OUT_PROC = PROJECT_ROOT / "data" / "processed"
OUT_META = PROJECT_ROOT / "data" / "metadata"
OUT_FIG = PROJECT_ROOT / "results" / "phase1_cll_pilot" / "figures"
OUT_TAB = PROJECT_ROOT / "results" / "phase1_cll_pilot" / "tables"
for p in [OUT_PROC, OUT_META, OUT_FIG, OUT_TAB]:
    p.mkdir(parents=True, exist_ok=True)


def parse_gse21029():
    print("\n================ [1/2] QC & Standardize GSE21029 (CLL LN/BM/PB) ================")
    mat_path = PROJECT_ROOT / "data" / "raw" / "cll" / "GSE21029" / "GSE21029_series_matrix.txt.gz"
    gpl_path = WAREHOUSE / "GPL570" / "非测序数据" / "GPL570_probe_symbols.tsv"

    meta_rows = {}
    char_lines = []
    table_lines = []
    in_table = False

    with gzip.open(mat_path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if line == "!series_matrix_table_begin":
                in_table = True
                continue
            if line == "!series_matrix_table_end":
                in_table = False
                continue
            if in_table:
                table_lines.append(line)
            elif line.startswith("!Sample_"):
                parts = [x.strip('"') for x in line.split("\t")]
                key, vals = parts[0], parts[1:]
                if key == "!Sample_characteristics_ch1":
                    char_lines.append(vals)
                else:
                    meta_rows[key] = vals

    header = [x.strip('"') for x in table_lines[0].split("\t")]
    sample_ids = header[1:]
    n_samples = len(sample_ids)
    print(f"Parsed GSE21029 matrix header: {n_samples} samples, {len(table_lines)-1} probes")

    # Build probe x sample matrix
    probe_ids = []
    data_rows = []
    for row in table_lines[1:]:
        parts = row.split("\t")
        probe_ids.append(parts[0].strip('"'))
        data_rows.append([float(x) if x not in ("", "NA", "null") else np.nan for x in parts[1:]])
    expr_probe = pd.DataFrame(data_rows, index=probe_ids, columns=sample_ids)

    # Parse sample metadata
    meta = pd.DataFrame({"sample_id": sample_ids})
    meta["geo_accession"] = meta_rows.get("!Sample_geo_accession", sample_ids)
    meta["title"] = meta_rows.get("!Sample_title", [""] * n_samples)
    meta["source_name"] = meta_rows.get("!Sample_source_name_ch1", [""] * n_samples)

    for idx, cl in enumerate(char_lines):
        # Infer key prefix like "origin: " or "patient: "
        parsed_key = None
        parsed_vals = []
        for v in cl:
            if ":" in v:
                k, val = v.split(":", 1)
                parsed_key = k.strip().lower().replace(" ", "_")
                parsed_vals.append(val.strip())
            else:
                parsed_vals.append(v.strip())
        col_name = parsed_key if parsed_key else f"char_{idx}"
        if col_name in meta.columns:
            col_name = f"{col_name}_{idx}"
        meta[col_name] = parsed_vals

    # Standardize compartment (LN / BM / PB) & patient_id & replicate flag
    def extract_compartment(row):
        txt = f"{row['source_name']} {row.get('origin', '')} {row['title']}".lower()
        if "lymph node" in txt or " ln " in f" {txt} ":
            return "LN"
        if "bone marrow" in txt or " bm " in f" {txt} ":
            return "BM"
        if "peripheral blood" in txt or " pb " in f" {txt} ":
            return "PB"
        return "UNKNOWN"

    def extract_patient(row):
        txt = f"{row.get('patient', '')} {row['title']}"
        m = re.search(r"patient\s*#?\s*(\d+)", txt, flags=re.I)
        return f"GSE21029_P{int(m.group(1)):02d}" if m else f"GSE21029_UNK_{row['sample_id']}"

    meta["compartment"] = meta.apply(extract_compartment, axis=1)
    meta["patient_id"] = meta.apply(extract_patient, axis=1)
    meta["is_replicate"] = meta["title"].str.contains("replicate", case=False, na=False)
    meta = meta.set_index("sample_id")

    # QC checks on scale / missingness (GSE21029 GEO matrix uses MAS5.0 + NIH MSCL VST ~log10 scale, range ~[0, 4.8])
    vals = expr_probe.values
    nan_frac = float(np.isnan(vals).mean())
    q0, q25, q50, q75, q99, q100 = np.nanpercentile(vals, [0, 25, 50, 75, 99, 100])
    expr_scale = "MAS5_VST_log10_scale" if (q100 < 10.0) else ("log2_scale" if q100 < 30.0 else "linear_transformed_log2")
    print(f"Probe expression range: min={q0:.3f}, Q25={q25:.3f}, median={q50:.3f}, Q75={q75:.3f}, Q99={q99:.3f}, max={q100:.3f}, NaN={nan_frac:.6f}, scale={expr_scale}")
    if q100 >= 30.0:
        expr_probe = np.log2(np.maximum(expr_probe, 0.0) + 1.0)
        print("Applied log2(x + 1) transform.")

    # Map GPL570 probes -> HGNC gene symbols (keep unambiguous single_symbol; resolve duplicates by highest IQR across samples)
    gpl = pd.read_csv(gpl_path, sep="\t", dtype=str)
    gpl_valid = gpl[(gpl["status"] == "single_symbol") & gpl["gene_symbol"].notna() & (gpl["gene_symbol"].str.strip() != "")].copy()
    gpl_valid["gene_symbol"] = gpl_valid["gene_symbol"].str.strip()
    probe_to_sym = dict(zip(gpl_valid["probe_id"], gpl_valid["gene_symbol"]))

    mapped_mask = expr_probe.index.isin(probe_to_sym)
    expr_mapped = expr_probe.loc[mapped_mask].copy()
    expr_mapped["gene_symbol"] = [probe_to_sym[p] for p in expr_mapped.index]
    # Compute IQR per probe for deterministic tie-breaking
    num_cols = sample_ids
    iqr = expr_mapped[num_cols].quantile(0.75, axis=1) - expr_mapped[num_cols].quantile(0.25, axis=1)
    expr_mapped["_iqr"] = iqr
    expr_dedup = (
        expr_mapped.sort_values("_iqr", ascending=False)
        .drop_duplicates(subset=["gene_symbol"], keep="first")
        .set_index("gene_symbol")[num_cols]
    )
    print(f"GPL570 mapping: {mapped_mask.sum()}/{len(expr_probe)} single-symbol probes -> {len(expr_dedup)} unique HGNC genes.")

    # Collapse technical replicates ONLY as an auxiliary view; preserve all 62 samples in AnnData with replicate flag!
    pair_ct = pd.crosstab(meta["patient_id"], meta["compartment"])
    n_patients = meta["patient_id"].nunique()
    n_ln_pb_paired = int(((pair_ct.get("LN", 0) > 0) & (pair_ct.get("PB", 0) > 0)).sum())
    n_bm_pb_paired = int(((pair_ct.get("BM", 0) > 0) & (pair_ct.get("PB", 0) > 0)).sum())
    n_all3_paired = int(((pair_ct.get("LN", 0) > 0) & (pair_ct.get("BM", 0) > 0) & (pair_ct.get("PB", 0) > 0)).sum())
    print("Compartment counts:\n", meta["compartment"].value_counts().to_dict())
    print(f"Patients total={n_patients}, LN+PB paired={n_ln_pb_paired}, BM+PB paired={n_bm_pb_paired}, LN+BM+PB all-3={n_all3_paired}, replicates={int(meta['is_replicate'].sum())}")

    # Build AnnData (samples x genes)
    adata = ad.AnnData(X=expr_dedup.T.astype(np.float32), obs=meta.loc[expr_dedup.columns].copy())
    adata.var_names_make_unique()
    adata.obs["sample_median_expr"] = np.median(adata.X, axis=1)
    adata.obs["sample_iqr_expr"] = np.percentile(adata.X, 75, axis=1) - np.percentile(adata.X, 25, axis=1)
    # Key BCR / homing / egress sanity markers
    for g in ["CD19", "MS4A1", "CD79A", "BTK", "SYK", "CCL3", "CCL4", "EGR1", "MYC", "NFKBIA", "CXCR4", "CD5", "MKI67"]:
        if g in adata.var_names:
            adata.obs[f"expr_{g}"] = np.asarray(adata[:, g].X).ravel()

    # PCA for QC visualization
    sc.pp.pca(adata, n_comps=10)
    adata.write_h5ad(OUT_PROC / "GSE21029_cll_ln_bm_pb.h5ad")
    meta_out = adata.obs.reset_index()
    meta_out.to_csv(OUT_META / "GSE21029_sample_metadata.tsv", sep="\t", index=False)
    pair_ct.to_csv(OUT_TAB / "GSE21029_patient_compartment_pairing.tsv", sep="\t")

    qc_summary = {
        "dataset": "GSE21029",
        "modality": "Microarray_GPL570",
        "n_samples_raw": int(n_samples),
        "n_patients": int(n_patients),
        "n_genes_mapped": int(adata.n_vars),
        "expr_scale": expr_scale,
        "nan_fraction": nan_frac,
        "n_LN": int((meta["compartment"] == "LN").sum()),
        "n_BM": int((meta["compartment"] == "BM").sum()),
        "n_PB": int((meta["compartment"] == "PB").sum()),
        "n_paired_LN_PB_patients": n_ln_pb_paired,
        "n_paired_BM_PB_patients": n_bm_pb_paired,
        "n_technical_replicates": int(meta["is_replicate"].sum()),
    }
    return adata, qc_summary


def parse_gse111014():
    print("\n================ [2/2] QC & Standardize GSE111014 (CLL BTKi scRNA-seq) ================")
    # Verified intact archive copy (top-level 97.15MB copy in external archive has zlib corruption; 95.53MB copy is intact)
    base_seq = WAREHOUSE / "GSE111014" / "测序数据" / "CLL遗传转录组_2026-12-05" / "data" / "GSE111014"
    mtx = scipy.io.mmread(base_seq / "GSE111014_matrix.mtx.gz").T.tocsr()  # cells x genes
    genes = pd.read_csv(base_seq / "GSE111014_genes.tsv.gz", sep="\t", header=None, names=["ensembl_id", "gene_symbol"])
    barcodes = pd.read_csv(base_seq / "GSE111014_barcodes.tsv.gz", sep="\t", header=None, names=["barcode"])
    print(f"Loaded GSE111014 raw matrix: {mtx.shape[0]} cells x {mtx.shape[1]} genes, nnz={mtx.nnz:,}")

    adata = ad.AnnData(X=mtx.astype(np.float32))
    adata.obs_names = barcodes["barcode"].values
    adata.var["ensembl_id"] = genes["ensembl_id"].values
    adata.var_names = genes["gene_symbol"].astype(str).values
    adata.var_names_make_unique()

    # Parse patient_id & treatment_days from barcode suffix: e.g. AAACCTGAGACCTTTG-scRNA-seq_CLL6_d0
    pat_list, day_list, sample_tag_list = [], [], []
    for bc in adata.obs_names:
        m = re.search(r"scRNA-seq_(CLL\d+)_d(\d+)", bc)
        if m:
            pat_list.append(m.group(1))
            day_list.append(int(m.group(2)))
            sample_tag_list.append(f"{m.group(1)}_d{m.group(2)}")
        else:
            pat_list.append("UNKNOWN")
            day_list.append(-1)
            sample_tag_list.append("UNKNOWN")
    adata.obs["patient_id"] = pat_list
    adata.obs["treatment_days"] = day_list
    adata.obs["sample_id"] = sample_tag_list
    adata.obs["timepoint_group"] = np.where(
        adata.obs["treatment_days"] == 0, "d0_PreBTKi",
        np.where(adata.obs["treatment_days"] == 30, "d30_EarlyEgress", "d120plus_SteadyBTKi")
    )

    # QC metrics
    adata.var["mt"] = adata.var_names.str.upper().str.startswith("MT-")
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True)
    n_raw_cells = adata.n_obs

    # Standard gentle scRNA QC
    qc_pass = (
        (adata.obs["n_genes_by_counts"] >= 200)
        & (adata.obs["total_counts"] >= 400)
        & (adata.obs["pct_counts_mt"] < 15.0)
    )
    print(f"QC filter (n_genes>=200, UMI>=400, pct_mt<15%): {int(qc_pass.sum()):,}/{n_raw_cells:,} cells retained ({100*qc_pass.mean():.1f}%)")
    adata = adata[qc_pass].copy()
    adata.layers["counts"] = adata.X.copy()

    # Normalize & log1p for cell typing, confounder scoring, and downstream Phase 1 baselines
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

    # Lineage marker module scoring to cleanly separate CLL tumor B cells from T / NK / Myeloid PBMC compartments
    lineage_markers = {
        "score_B_CLL": ["CD79A", "CD79B", "MS4A1", "CD19", "TCL1A", "CD37", "HLA-DRA", "CD74", "CD5"],
        "score_T_cell": ["CD3D", "CD3E", "CD3G", "IL7R", "TRAC", "LCK", "CD2"],
        "score_NK_cell": ["NKG7", "GNLY", "KLRD1", "KLRB1", "PRF1", "GZMB"],
        "score_Myeloid": ["LYZ", "S100A8", "S100A9", "CD14", "FCGR3A", "CST3", "FCN1"],
    }
    for col, glist in lineage_markers.items():
        present = [g for g in glist if g in adata.var_names]
        Xsub = adata[:, present].X
        adata.obs[col] = np.asarray(Xsub.mean(axis=1)).ravel()

    # Deterministic, transparent marker-based cell-type assignment (no black-box drift)
    score_mat = adata.obs[["score_B_CLL", "score_T_cell", "score_NK_cell", "score_Myeloid"]].values
    labels = np.array(["CLL_B_cell", "T_cell", "NK_cell", "Myeloid"])
    top_idx = score_mat.argmax(axis=1)
    top_val = score_mat.max(axis=1)
    cell_type = np.where(top_val > 0.15, labels[top_idx], "Other_LowMarker")

    # Additional purity guard for CLL_B_cell: must have higher B/CLL score than T/Myeloid/NK and non-zero B marker
    non_b_max = adata.obs[["score_T_cell", "score_NK_cell", "score_Myeloid"]].max(axis=1).values
    is_cll = (cell_type == "CLL_B_cell") & (adata.obs["score_B_CLL"].values > non_b_max + 0.15)
    adata.obs["cell_type_coarse"] = np.where(is_cll, "CLL_B_cell", np.where(cell_type == "CLL_B_cell", "Ambiguous_B_Doublet", cell_type))
    adata.obs["is_cll_cell"] = is_cll

    # Cell cycle scoring (Tirosh/Seurat S & G2M gene lists)
    s_genes = [g for g in [
        "MCM5","PCNA","TYMS","FEN1","MCM2","MCM4","RRM1","UNG","GINS2","MCM6","CDCA7","DTL",
        "PRIM1","UHRF1","HELLS","RFC2","RPA2","NASP","RAD51AP1","GMNN","WDR76","SLBP","CCNE2",
        "UBR7","POLD3","MSH2","ATAD2","RAD51","RRM2","CDC45","CDC6","EXO1","TIPIN","DSCC1",
        "BLM","CASP8AP2","USP1","CLSPN","POLA1","CHAF1B","BRIP1","E2F8"
    ] if g in adata.var_names]
    g2m_genes = [g for g in [
        "HMGB2","CDK1","NUSAP1","UBE2C","BIRC5","TPX2","TOP2A","NDC80","CKS2","NUF2","CKS1B",
        "MKI67","TMPO","CENPF","TACC3","SMC4","CCNB2","CKAP2L","CKAP2","AURKB","BUB1","KIF11",
        "ANP32E","TUBB4B","GTSE1","KIF20B","HJURP","CDCA3","CDC20","TTK","CDC25C","KIF2C",
        "RANGAP1","NCAPD2","DLGAP5","CDCA2","CDCA8","ECT2","KIF23","HMMR","AURKA","PSRC1",
        "ANLN","LBR","CKAP5","CENPE","CTCF","NEK2","G2E3","GAS2L3","CBX5","CENPA"
    ] if g in adata.var_names]
    sc.tl.score_genes_cell_cycle(adata, s_genes=s_genes, g2m_genes=g2m_genes)

    # CXCR4 / CD5 egress state (key Phase 0/2 confounder in CLL BTKi!)
    for g in ["CXCR4", "CD5", "CD69", "CD83", "CCL3", "CCL4", "NFKBIA", "KLF2", "S1PR1", "BTK", "CD79A", "CD79B"]:
        if g in adata.var_names:
            adata.obs[f"expr_{g}"] = np.asarray(adata[:, g].X.toarray()).ravel()
    adata.obs["cxcr4_cd5_egress_index"] = adata.obs.get("expr_CXCR4", 0.0) - adata.obs.get("expr_CD5", 0.0)

    # Summary per sample (patient x timepoint)
    samp_summary = (
        adata.obs.groupby(["sample_id", "patient_id", "treatment_days", "timepoint_group"], observed=True)
        .agg(
            n_cells_qc=("is_cll_cell", "size"),
            n_cll_cells=("is_cll_cell", "sum"),
            cll_fraction=("is_cll_cell", "mean"),
            median_umi=("total_counts", "median"),
            median_genes=("n_genes_by_counts", "median"),
            median_pct_mt=("pct_counts_mt", "median"),
            mean_cxcr4_cll=("expr_CXCR4", lambda s: s[adata.obs.loc[s.index, "is_cll_cell"]].mean()),
            mean_cd5_cll=("expr_CD5", lambda s: s[adata.obs.loc[s.index, "is_cll_cell"]].mean()),
        )
        .reset_index()
        .sort_values(["patient_id", "treatment_days"])
    )
    print("\nGSE111014 sample-level QC & PBMC composition shift:")
    print(samp_summary.to_string(index=False))

    # Build CLL-only pseudobulk (patient x timepoint, log1p CPM) for clean matched comparison with Bulk methods!
    cll_ad = adata[adata.obs["is_cll_cell"]].copy()
    pb_counts = []
    pb_meta = []
    for sid, grp in cll_ad.obs.groupby("sample_id", observed=True):
        idx = cll_ad.obs_names.isin(grp.index)
        c_sum = np.asarray(cll_ad[idx].layers["counts"].sum(axis=0)).ravel()
        pb_counts.append(c_sum)
        pb_meta.append({
            "sample_id": sid,
            "patient_id": grp["patient_id"].iloc[0],
            "treatment_days": int(grp["treatment_days"].iloc[0]),
            "timepoint_group": grp["timepoint_group"].iloc[0],
            "n_cll_cells": int(idx.sum()),
            "total_umi_sum": float(c_sum.sum()),
            "mean_S_score": float(grp["S_score"].mean()),
            "mean_G2M_score": float(grp["G2M_score"].mean()),
            "mean_cxcr4_cd5_egress": float(grp["cxcr4_cd5_egress_index"].mean()),
        })
    pb_counts_mat = np.vstack(pb_counts).astype(np.float32)
    pb_cpm = pb_counts_mat / np.maximum(pb_counts_mat.sum(axis=1, keepdims=True), 1.0) * 1e6
    pb_log2cpm = np.log2(pb_cpm + 1.0)
    pb_obs = pd.DataFrame(pb_meta).set_index("sample_id")
    pb_ad = ad.AnnData(X=pb_log2cpm.astype(np.float32), obs=pb_obs, var=cll_ad.var.copy())
    pb_ad.layers["raw_counts"] = pb_counts_mat

    # Save standardized h5ad & summaries
    adata.write_h5ad(OUT_PROC / "GSE111014_cll_btki_scrna.h5ad", compression="gzip")
    pb_ad.write_h5ad(OUT_PROC / "GSE111014_cll_pseudobulk.h5ad")
    samp_summary.to_csv(OUT_META / "GSE111014_sample_summary.tsv", sep="\t", index=False)
    ct_table = pd.crosstab(adata.obs["sample_id"], adata.obs["cell_type_coarse"])
    ct_table.to_csv(OUT_TAB / "GSE111014_celltype_composition.tsv", sep="\t")

    qc_summary = {
        "dataset": "GSE111014",
        "modality": "10x_scRNA_PBMC",
        "n_cells_raw": int(n_raw_cells),
        "n_cells_qc": int(adata.n_obs),
        "n_cll_cells": int(adata.obs["is_cll_cell"].sum()),
        "n_samples": int(adata.obs["sample_id"].nunique()),
        "n_patients": int(adata.obs["patient_id"].nunique()),
        "n_genes": int(adata.n_vars),
        "cll_frac_d0": float(adata.obs.loc[adata.obs["treatment_days"] == 0, "is_cll_cell"].mean()),
        "cll_frac_d30": float(adata.obs.loc[adata.obs["treatment_days"] == 30, "is_cll_cell"].mean()),
        "cll_frac_d120plus": float(adata.obs.loc[adata.obs["treatment_days"] >= 120, "is_cll_cell"].mean()),
    }
    return adata, pb_ad, samp_summary, qc_summary


def plot_qc_diagnostics(ad21029, ad111014, samp111014):
    sns.set_style("whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), dpi=160)

    # Panel A: GSE21029 PCA colored by Compartment (LN / BM / PB)
    ax = axes[0, 0]
    pca = ad21029.obsm["X_pca"]
    palette = {"LN": "#D62728", "BM": "#FF7F0E", "PB": "#1F77B4"}
    for comp in ["PB", "BM", "LN"]:
        m = ad21029.obs["compartment"] == comp
        ax.scatter(pca[m, 0], pca[m, 1], label=f"{comp} (n={m.sum()})", color=palette[comp], s=55, alpha=0.85, edgecolors="k", linewidths=0.4)
    # Draw thin grey lines connecting paired LN-PB of same patient
    for pid, grp in ad21029.obs.groupby("patient_id"):
        if ("LN" in grp["compartment"].values) and ("PB" in grp["compartment"].values):
            ln_i = np.where(ad21029.obs_names == grp[grp["compartment"] == "LN"].index[0])[0][0]
            pb_i = np.where(ad21029.obs_names == grp[grp["compartment"] == "PB"].index[0])[0][0]
            ax.plot([pca[pb_i, 0], pca[ln_i, 0]], [pca[pb_i, 1], pca[ln_i, 1]], color="gray", alpha=0.35, lw=0.8)
    ax.set_title("A. GSE21029 PCA (Paired CLL LN / BM / PB)", fontweight="bold")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(frameon=True)

    # Panel B: GSE21029 Canonical BCR Kinases vs Downstream Effectors (LN vs PB)
    ax = axes[0, 1]
    markers = ["CD79A", "BTK", "SYK", "CCL3", "CCL4", "EGR1", "MYC", "NFKBIA", "CXCR4"]
    rows = []
    sub = ad21029[ad21029.obs["compartment"].isin(["LN", "PB"])]
    for g in markers:
        if g in sub.var_names:
            x_ln = np.asarray(sub[sub.obs["compartment"] == "LN", g].X).ravel()
            x_pb = np.asarray(sub[sub.obs["compartment"] == "PB", g].X).ravel()
            rows.append({"gene": g, "log2FC_LN_vs_PB": float(x_ln.mean() - x_pb.mean())})
    df_m = pd.DataFrame(rows)
    colors = ["#2CA02C" if v > 0.15 else ("#1F77B4" if v < -0.15 else "#7F7F7F") for v in df_m["log2FC_LN_vs_PB"]]
    ax.barh(df_m["gene"][::-1], df_m["log2FC_LN_vs_PB"][::-1], color=colors[::-1], edgecolor="k", linewidth=0.5)
    ax.axvline(0, color="black", lw=1)
    ax.set_title("B. GSE21029 LN vs PB: Upstream Kinases Flat, Effectors Surge", fontweight="bold")
    ax.set_xlabel("Mean Delta (LN - PB, MAS5-VST ~log10 scale)")

    # Panel C: GSE111014 PBMC Composition Shift Under Ibrutinib (Confounder Alert!)
    ax = axes[1, 0]
    ct_frac = pd.crosstab(ad111014.obs["sample_id"], ad111014.obs["cell_type_coarse"], normalize="index") * 100
    order = samp111014["sample_id"].tolist()
    ct_frac = ct_frac.loc[order]
    cols_plot = [c for c in ["CLL_B_cell", "T_cell", "NK_cell", "Myeloid", "Ambiguous_B_Doublet", "Other_LowMarker"] if c in ct_frac.columns]
    ct_frac[cols_plot].plot(kind="bar", stacked=True, ax=ax, colormap="tab10", width=0.75)
    ax.set_title("C. GSE111014 PBMC Composition Shift Under Ibrutinib", fontweight="bold")
    ax.set_ylabel("Cell Fraction (%)")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=45)
    ax.legend(loc="upper right", fontsize=8, frameon=True)

    # Panel D: GSE111014 CLL-only CXCR4 / CD5 Egress Dynamics Across Timepoints
    ax = axes[1, 1]
    cll_obs = ad111014.obs[ad111014.obs["is_cll_cell"]].copy()
    tp_order = ["d0_PreBTKi", "d30_EarlyEgress", "d120plus_SteadyBTKi"]
    melt = cll_obs.melt(id_vars=["timepoint_group"], value_vars=["expr_CXCR4", "expr_CD5", "expr_CD83", "expr_NFKBIA"], var_name="marker", value_name="log1p_expr")
    melt["marker"] = melt["marker"].str.replace("expr_", "")
    sns.boxplot(data=melt, x="marker", y="log1p_expr", hue="timepoint_group", hue_order=tp_order, ax=ax, showfliers=False)
    ax.set_title("D. GSE111014 Isolated CLL Cells: Egress & BCR Markers", fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Normalized log1p expression")
    ax.legend(title="", fontsize=8)

    plt.tight_layout()
    fig.savefig(OUT_FIG / "Fig0_cll_pilot_qc_diagnostics.png", dpi=180)
    plt.close(fig)
    print(f"Saved QC diagnostic figure: {OUT_FIG / 'Fig0_cll_pilot_qc_diagnostics.png'}")


if __name__ == "__main__":
    ad21029, qc1 = parse_gse21029()
    ad111014, pb111014, samp111014, qc2 = parse_gse111014()
    plot_qc_diagnostics(ad21029, ad111014, samp111014)
    pd.DataFrame([qc1, qc2]).to_csv(OUT_TAB / "pilot_qc_summary.tsv", sep="\t", index=False)
    print("\n=== ALL PILOT QC & STANDARDIZATION COMPLETE ===")
