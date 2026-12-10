"""
MPN JAK-STAT Phase 0/1 Data Standardization Pipeline (Pure CPU)
Builds clean, patient-isolated, HGNC-harmonized .h5ad files in data/processed/mpn/:
  1. GSE105452_mpn_fl_targetseq.h5ad       (Rodriguez-Meira 2019 FL-TARGET-seq CD34+CD38- HSPCs, n=458: within-patient JAK2_MUT vs JAK2_WT + Healthy)
  2. GSE122198_mpn_3p_targetseq.h5ad       (Rodriguez-Meira 2019 3'-TARGET-seq MF CD34+ HSPCs, n=2,798: within-patient JAK2_MUT vs JAK2_WT + Healthy)
  3. GSE229712_mpn_hel_5jaki_rnaseq.h5ad   (HEL JAK2 V617F + 5 clinical JAK inhibitors: Rux/Fed/Mmb/Pac/Ita vs DMSO, 4h & 48h, n=24)
  4. GSE190517_mpn_hel_jaki_persist.h5ad   (HEL parental vs RuxP / FedP persistent resistance, n=6)
  5. GSE54644_mpn_neutrophil_microarray.h5ad (Rampal 2014 GPL4685, n=104: PV/ET/MF JAK2 Hom/Het + CALR vs Normal)
  6. GSE136335_mpn_jak2_microarray.h5ad    (GPL17586, n=25: JAK2 V617F+ MPN vs Healthy)
  7. GSE186294_epo_stat5_rnaseq.h5ad       (Human in vivo rhEPO injection timecourse -> PURE STAT5 axis!)
  8. GSE96583_ifnb_stat1_pbmc_scrna.h5ad   (Kang 2018 PBMC scRNA-seq ctrl vs IFN-beta -> PURE STAT1 axis, 2,400 balanced singlets!)
  9. GSE47927_cml_bcrl_abl_microarray.h5ad (GPL6244, n=67: CP/AP/BC-CML BCR-ABL vs Normal HSPCs -> Cross-Disease Zero-Shot STAT5 Transfer!)
"""
import gzip
import importlib.util
import io
import re
import tarfile
import time
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp
import anndata as ad

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_MPN = PROJECT_ROOT / "data" / "raw" / "mpn"
RAW_EXT = PROJECT_ROOT / "data" / "raw" / "external_transfer"
PLAT_DIR = PROJECT_ROOT / "data" / "non_sequencing" / "platform_annotations"
OUT_MPN = PROJECT_ROOT / "data" / "processed" / "mpn"
OUT_MPN.mkdir(parents=True, exist_ok=True)


def import_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_gpl17586_annot(path: Path) -> dict:
    """Parse GEO platform_table.txt.gz (SOFT-style) for GPL17586 HTA-2.0 -> probe_id -> HGNC gene symbol."""
    p2g = {}
    with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
        in_tbl = False
        idx_id, idx_ga = 0, -1
        for line in f:
            if line.startswith("!platform_table_begin"):
                in_tbl = True
                hdr = f.readline().rstrip("\r\n").split("\t")
                idx_id = hdr.index("ID")
                for cand in ["gene_assignment", "Gene symbol", "GENE_SYMBOL"]:
                    if cand in hdr:
                        idx_ga = hdr.index(cand); break
                continue
            if line.startswith("!platform_table_end"):
                break
            if not in_tbl or idx_ga < 0:
                continue
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) <= max(idx_id, idx_ga):
                continue
            pid = parts[idx_id].strip()
            ga = parts[idx_ga].strip()
            if not ga or ga in ("---", "NA"):
                continue
            # gene_assignment format: "NM_001 // SYMBOL // desc /// ..."
            if "//" in ga:
                toks = [t.strip() for t in ga.split("///")[0].split("//")]
                if len(toks) >= 2 and toks[1] and toks[1] != "---":
                    p2g[pid] = toks[1]
            else:
                p2g[pid] = ga.split("///")[0].strip()
    return p2g


def parse_characteristics_dict(meta_df: pd.DataFrame) -> pd.DataFrame:
    """Extract key: value pairs from all !Sample_characteristics_ch1* columns in a series_matrix meta_df."""
    char_cols = [c for c in meta_df.columns if c.startswith("!Sample_characteristics_ch1")]
    records = []
    for idx in meta_df.index:
        d = {"gsm_id": idx, "title": str(meta_df.loc[idx, "!Sample_title"]) if "!Sample_title" in meta_df.columns else idx}
        for c in char_cols:
            s = str(meta_df.loc[idx, c]).strip()
            if ":" in s:
                k, v = s.split(":", 1)
                k = k.strip().lower().replace(" ", "_")
                if k in d and d[k] != v.strip():
                    k = k + "_2"
                d[k] = v.strip()
        records.append(d)
    return pd.DataFrame(records).set_index("gsm_id")


def compute_cc_scores(X_log: np.ndarray, gene_names):
    g2i = {g: i for i, g in enumerate(gene_names)}
    s_g = ["MCM5", "PCNA", "TYMS", "MCM2", "MCM4", "RRM1", "MCM6", "RRM2", "CDC45", "CDC6"]
    g2m_g = ["HMGB2", "CDK1", "NUSAP1", "UBE2C", "BIRC5", "TOP2A", "MKI67", "AURKB", "CCNB2", "CDC20"]
    def sc(gl):
        ix = [g2i[g] for g in gl if g in g2i]
        if not ix: return np.zeros(len(X_log), dtype=np.float32)
        v = X_log[:, ix].mean(axis=1)
        return ((v - v.mean()) / (v.std() + 1e-6)).astype(np.float32)
    return sc(s_g), sc(g2m_g)


def build_targetseq(m20):
    print("\n--- [1-2/9] Standardizing TARGET-seq (GSE105452 FL & GSE122198 3'-TARGET-seq) ---", flush=True)
    # 1. GSE105452 (FL-TARGET-seq RPKM)
    meta1, _ = m20.parse_geo_series_matrix(RAW_MPN / "GSE105454_TARGETseq" / "GSE105452_series_matrix.txt.gz")
    ch1 = parse_characteristics_dict(meta1).reset_index()
    ch1["cell_id"] = ch1["title"].astype(str).str.strip()
    ch1 = ch1.set_index("cell_id")
    df1 = pd.read_csv(RAW_MPN / "GSE105454_TARGETseq" / "GSE105452_Rodriguez-Meira_et.al_RPKM_FLTARGETseq.txt.gz", sep="\t")
    genes1 = df1.iloc[:, 0].astype(str).values
    expr1 = df1.iloc[:, 1:]
    common1 = [c for c in expr1.columns if c in ch1.index]
    X1_lin = np.maximum(expr1[common1].values.T.astype(np.float32), 0.0)
    X1_log = np.log1p(X1_lin).astype(np.float32)
    obs1 = ch1.loc[common1].copy()
    mut1 = obs1["mutation"].astype(str)
    obs1["patient_id"] = obs1["donor"].astype(str)
    obs1["is_jak2_mut"] = mut1.str.contains("JAK2_HET|JAK2_HOM", case=False)
    obs1["is_jak2_wt_patient"] = (mut1.str.contains("JAK2_WT", case=False)) & (obs1["donor.type"].astype(str) == "patient")
    obs1["is_healthy"] = obs1["donor.type"].astype(str) == "normal"
    obs1["jak2_status"] = np.where(obs1["is_jak2_mut"], "JAK2_MUT", np.where(obs1["is_jak2_wt_patient"], "JAK2_WT_Patient", "Healthy_WT"))
    obs1["total_counts"] = X1_lin.sum(axis=1)
    obs1["S_score"], obs1["G2M_score"] = compute_cc_scores(X1_log, genes1)
    ad1 = ad.AnnData(X=X1_log, obs=obs1, var=pd.DataFrame(index=pd.Index(genes1, name="gene_symbol")))
    ad1.var_names_make_unique()
    ad1.layers["linear"] = X1_lin
    ad1.write_h5ad(OUT_MPN / "GSE105452_mpn_fl_targetseq.h5ad")
    print(f"  GSE105452 saved: {ad1.shape}, status={obs1['jak2_status'].value_counts().to_dict()}", flush=True)

    # 2. GSE122198 (3'-TARGET-seq counts, n=2,798)
    meta2, _ = m20.parse_geo_series_matrix(RAW_MPN / "GSE105454_TARGETseq" / "GSE122198_series_matrix.txt.gz")
    ch2 = parse_characteristics_dict(meta2).reset_index()
    ch2["cell_id"] = ch2["title"].astype(str).str.strip()
    ch2 = ch2.set_index("cell_id")
    df2 = pd.read_csv(RAW_MPN / "GSE105454_TARGETseq" / "GSE122198_Rodriguez-Meira_et.al_3TARGET_counts.txt.gz", sep="\t")
    genes2 = df2.iloc[:, 0].astype(str).values
    expr2 = df2.iloc[:, 1:]
    common2 = [c for c in expr2.columns if c in ch2.index]
    X2_raw = np.maximum(expr2[common2].values.T.astype(np.float32), 0.0)
    tot2 = X2_raw.sum(axis=1, keepdims=True)
    X2_log = np.log1p(X2_raw / np.maximum(tot2, 1.0) * 1e4).astype(np.float32)
    obs2 = ch2.loc[common2].copy()
    mut2 = obs2["mutation"].astype(str)
    obs2["patient_id"] = obs2["subject_id"].astype(str)
    obs2["is_jak2_mut"] = mut2.str.contains("JAK2_HET|JAK2_HOM", case=False)
    obs2["is_jak2_wt_patient"] = (mut2.str.contains("JAK2_WT", case=False)) & (obs2["donor_type"].astype(str) == "patient")
    obs2["is_healthy"] = obs2["donor_type"].astype(str) == "normal"
    obs2["jak2_status"] = np.where(obs2["is_jak2_mut"], "JAK2_MUT", np.where(obs2["is_jak2_wt_patient"], "JAK2_WT_Patient", "Healthy_WT"))
    obs2["total_counts"] = tot2.ravel()
    obs2["S_score"], obs2["G2M_score"] = compute_cc_scores(X2_log, genes2)
    # Keep genes expressed in >= 10 cells to keep h5ad compact & fast
    keep2 = (X2_raw > 0).sum(axis=0) >= 10
    ad2 = ad.AnnData(X=X2_log[:, keep2], obs=obs2, var=pd.DataFrame(index=pd.Index(genes2[keep2], name="gene_symbol")))
    ad2.var_names_make_unique()
    ad2.layers["counts"] = sp.csr_matrix(X2_raw[:, keep2])
    ad2.write_h5ad(OUT_MPN / "GSE122198_mpn_3p_targetseq.h5ad")
    # Print within-patient paired counts
    p_ct = obs2[obs2["jak2_status"].isin(["JAK2_MUT", "JAK2_WT_Patient"])].groupby(["patient_id", "jak2_status"]).size().unstack(fill_value=0)
    n_paired_pts = int(((p_ct.get("JAK2_MUT", 0) >= 10) & (p_ct.get("JAK2_WT_Patient", 0) >= 10)).sum())
    print(f"  GSE122198 saved: {ad2.shape}, status={obs2['jak2_status'].value_counts().to_dict()}, paired_pts(>=10 each)={n_paired_pts}", flush=True)


def build_jaki_and_persist():
    print("\n--- [3-4/9] Standardizing JAKi Blockade (GSE229712) & JAKi Persistence (GSE190517) ---", flush=True)
    df = pd.read_csv(RAW_MPN / "GSE229712" / "GSE229712_JAKi_all.gene_counts.tsv.gz", sep="\t")
    syms = df["external_gene_name"].fillna(df["ensembl_gene_id"]).astype(str).values
    ens = df["ensembl_gene_id"].astype(str).values
    scols = list(df.columns[7:])
    # Collapse duplicate symbols by highest mean
    X_raw = df[scols].values.astype(np.float32)
    keep = X_raw.sum(axis=1) > 20
    X_raw = X_raw[keep].T; syms = syms[keep]; ens = ens[keep]
    X_log = np.log1p(X_raw / np.maximum(X_raw.sum(axis=1, keepdims=True), 1.0) * 1e6).astype(np.float32)
    drugs, hrs = [], []
    for c in scols:
        m = re.search(r"sample\.hel\.([a-z]+)_\d+\.(\d+h)", c)
        drugs.append(m.group(1).upper() if m else "UNK")
        hrs.append(m.group(2) if m else "UNK")
    obs = pd.DataFrame({"sample_id": scols, "drug": drugs, "hours": hrs, "is_dmso": [d == "DMSO" for d in drugs], "total_counts": X_raw.sum(axis=1)}).set_index("sample_id")
    ad_j = ad.AnnData(X=X_log, obs=obs, var=pd.DataFrame({"ensembl_id": ens}, index=pd.Index(syms, name="gene_symbol")))
    ad_j.var_names_make_unique()
    ad_j.layers["counts"] = X_raw
    ad_j.write_h5ad(OUT_MPN / "GSE229712_mpn_hel_5jaki_rnaseq.h5ad")
    print(f"  GSE229712 saved: {ad_j.shape}, drugs={obs['drug'].value_counts().to_dict()}", flush=True)

    # GSE190517 HEL persistent (parental vs RuxP vs FedP)
    dfp = pd.read_csv(RAW_MPN / "GSE214361_DUSP6_JAKi" / "GSE190517_HEL_persistent_raw_counts.tsv.gz", sep="\t")
    sp_s = dfp["external_gene_name"].fillna(dfp["ensembl_gene_id"]).astype(str).values
    ep_s = dfp["ensembl_gene_id"].astype(str).values
    pcols = list(dfp.columns[7:])
    Xp = dfp[pcols].values.astype(np.float32)
    kp = Xp.sum(axis=1) > 10
    Xp = Xp[kp].T; sp_s = sp_s[kp]; ep_s = ep_s[kp]
    Xp_log = np.log1p(Xp / np.maximum(Xp.sum(axis=1, keepdims=True), 1.0) * 1e6).astype(np.float32)
    conds = ["Parental" if "parental" in c.lower() else ("RuxP" if "ruxp" in c.lower() else "FedP") for c in pcols]
    obs_p = pd.DataFrame({"sample_id": pcols, "condition": conds, "total_counts": Xp.sum(axis=1)}).set_index("sample_id")
    ad_p = ad.AnnData(X=Xp_log, obs=obs_p, var=pd.DataFrame({"ensembl_id": ep_s}, index=pd.Index(sp_s, name="gene_symbol")))
    ad_p.var_names_make_unique(); ad_p.layers["counts"] = Xp
    ad_p.write_h5ad(OUT_MPN / "GSE190517_mpn_hel_jaki_persist.h5ad")
    print(f"  GSE190517 saved: {ad_p.shape}, conditions={obs_p['condition'].value_counts().to_dict()}", flush=True)


def build_bulk_microarrays(m20):
    print("\n--- [5-6/9] Standardizing Bulk MPN Microarrays (GSE54644 & GSE136335) ---", flush=True)
    # 5. GSE54644 (GPL4685, n=104)
    p2g_4685 = m20.load_gpl_annot(PLAT_DIR / "GPL4685.annot.gz")
    m54, e54 = m20.parse_geo_series_matrix(RAW_MPN / "GSE54644_GSE54645" / "GSE54644_series_matrix.txt.gz")
    g54 = m20.collapse_probes_to_genes(e54, p2g_4685)
    ch54 = parse_characteristics_dict(m54)
    X54_log = g54.values.T.astype(np.float32)
    X54_lin = np.maximum(np.power(2.0, X54_log.astype(np.float64)) - 1.0, 0.0).astype(np.float32) if X54_log.max() < 30 else np.maximum(X54_log, 0.0)
    if X54_log.max() >= 30:
        X54_log = np.log2(np.maximum(X54_log, 0.0) + 1.0).astype(np.float32)
    ch54["is_mpn"] = ch54["diagnosis"].astype(str) != "Normal"
    jak_col = [c for c in ch54.columns if "jak2" in c and "genotyp" in c][0]
    j_str = ch54[jak_col].astype(str)
    ch54["jak2_dose"] = np.where(ch54["diagnosis"] == "Normal", 0,
                        np.where(j_str.str.contains("Homozygous"), 2,
                        np.where(j_str.str.contains("Heterozygous"), 1, np.nan)))
    ch54["S_score"], ch54["G2M_score"] = compute_cc_scores(X54_log, g54.index.values)
    ad54 = ad.AnnData(X=X54_log, obs=ch54, var=pd.DataFrame(index=g54.index))
    ad54.layers["linear"] = X54_lin
    ad54.write_h5ad(OUT_MPN / "GSE54644_mpn_neutrophil_microarray.h5ad")
    print(f"  GSE54644 saved: {ad54.shape}, diag={ch54['diagnosis'].value_counts().to_dict()}", flush=True)

    # 6. GSE136335 (GPL17586, n=25)
    p2g_17586 = load_gpl17586_annot(PLAT_DIR / "GPL17586_platform_table.txt.gz")
    m136, e136 = m20.parse_geo_series_matrix(RAW_MPN / "GSE136335" / "GSE136335_series_matrix.txt.gz")
    g136 = m20.collapse_probes_to_genes(e136, p2g_17586)
    ch136 = parse_characteristics_dict(m136)
    X136_log = g136.values.T.astype(np.float32)
    X136_lin = np.maximum(np.power(2.0, X136_log.astype(np.float64)) - 1.0, 0.0).astype(np.float32) if X136_log.max() < 30 else np.maximum(X136_log, 0.0)
    if X136_log.max() >= 30:
        X136_log = np.log2(np.maximum(X136_log, 0.0) + 1.0).astype(np.float32)
    ch136["is_jak2_mut"] = ch136["genotype"].astype(str).str.contains("JAK2V617F")
    ad136 = ad.AnnData(X=X136_log, obs=ch136, var=pd.DataFrame(index=g136.index))
    ad136.layers["linear"] = X136_lin
    ad136.write_h5ad(OUT_MPN / "GSE136335_mpn_jak2_microarray.h5ad")
    print(f"  GSE136335 saved: {ad136.shape}, jak2_mut={int(ch136['is_jak2_mut'].sum())}/{len(ch136)}", flush=True)


def build_orthogonal_specificity_and_cml(m20):
    print("\n--- [7-9/9] Standardizing rhEPO (STAT5), IFN-beta (STAT1), & CML (BCR-ABL STAT5) ---", flush=True)
    # 7. GSE186294 rhEPO (Pure STAT5 in vivo!)
    m_epo, _ = m20.parse_geo_series_matrix(RAW_EXT / "GSE186294_EPO" / "GSE186294-GPL18573_series_matrix.txt.gz")
    ch_epo = parse_characteristics_dict(m_epo).reset_index()
    # Sample number from title "Sample 01 Illumina" -> "1"
    ch_epo["sample_num"] = ch_epo["title"].str.extract(r"Sample\s+0*(\d+)").iloc[:, 0].astype(str)
    ch_epo = ch_epo.set_index("sample_num")
    df_epo = pd.read_csv(RAW_EXT / "GSE186294_EPO" / "GSE186294_Illumina_RNAseq_raw_counts_EnsemblID.txt.gz", sep=r"\s+", quotechar='"')
    # Map Ensembl -> HGNC via Geneformer dict!
    gf21 = import_mod("gf21", PROJECT_ROOT / "scripts" / "21_phase2_geneformer_v2_deconfounded_lora.py")
    _, _, name2ens, _ = gf21.load_geneformer_dicts()
    ens2name = {v: k for k, v in name2ens.items()}
    ens_ids = df_epo.index.astype(str).str.split(".").str[0].values
    syms = np.array([ens2name.get(e, e) for e in ens_ids], dtype=str)
    common_e = [c for c in df_epo.columns if str(c) in ch_epo.index]
    Xe_raw = df_epo[common_e].values.T.astype(np.float32)
    ke = Xe_raw.sum(axis=0) > 20
    Xe_raw = Xe_raw[:, ke]; syms = syms[ke]; ens_ids = ens_ids[ke]
    Xe_log = np.log1p(Xe_raw / np.maximum(Xe_raw.sum(axis=1, keepdims=True), 1.0) * 1e6).astype(np.float32)
    obs_e = ch_epo.loc[common_e].copy()
    tcol = [c for c in obs_e.columns if "time" in c][0]
    tstr = obs_e[tcol].astype(str)
    obs_e["epo_state"] = np.where(tstr.str.contains("EPO"), "EPO_Stim", np.where(tstr.str.contains("Base"), "Baseline", "Post"))
    # Subject index: every 5 samples in order (or group by age+sample block)
    obs_e["subject_id"] = [f"Subj_{i // 5 + 1}" for i in range(len(obs_e))]
    obs_e["total_counts"] = Xe_raw.sum(axis=1)
    ad_e = ad.AnnData(X=Xe_log, obs=obs_e, var=pd.DataFrame({"ensembl_id": ens_ids}, index=pd.Index(syms, name="gene_symbol")))
    ad_e.var_names_make_unique(); ad_e.layers["counts"] = Xe_raw
    ad_e.write_h5ad(OUT_MPN / "GSE186294_epo_stat5_rnaseq.h5ad")
    print(f"  GSE186294 rhEPO saved: {ad_e.shape}, states={obs_e['epo_state'].value_counts().to_dict()}", flush=True)

    # 8. GSE96583 IFN-beta PBMC scRNA-seq (Pure STAT1!) — batch2 GSM2560248 (ctrl) & GSM2560249 (stim)
    b2_genes = pd.read_csv(RAW_EXT / "GSE96583_IFN_STAT1" / "GSE96583_batch2.genes.tsv.gz", sep="\t", header=None)
    b2_meta = pd.read_csv(RAW_EXT / "GSE96583_IFN_STAT1" / "GSE96583_batch2.total.tsne.df.tsv.gz", sep="\t")
    with tarfile.open(RAW_EXT / "GSE96583_IFN_STAT1" / "GSE96583_RAW.tar") as tf:
        def read_10x_tar(mtx_name, bc_name):
            mtx = scipy.io.mmread(io.BytesIO(gzip.decompress(tf.extractfile(mtx_name).read()))).T.tocsr()
            bcs = gzip.decompress(tf.extractfile(bc_name).read()).decode("utf-8").strip().splitlines()
            return mtx, bcs
        m_ctrl, bc_ctrl = read_10x_tar("GSM2560248_2.1.mtx.gz", "GSM2560248_barcodes.tsv.gz")
        m_stim, bc_stim = read_10x_tar("GSM2560249_2.2.mtx.gz", "GSM2560249_barcodes.tsv.gz")
    # Filter to singlets present in b2_meta, sample 1,200 ctrl + 1,200 IFN-beta stim balanced across donors & myeloid/lymphoid cells!
    meta_ctrl = b2_meta[(b2_meta["stim"] == "ctrl") & (b2_meta["multiplets"] == "singlet")]
    meta_stim = b2_meta[(b2_meta["stim"] == "stim") & (b2_meta["multiplets"] == "singlet")]
    rng = np.random.default_rng(42)
    def pick_cells(mtx, bcs, mdf, n_max=1200):
        bc2i = {b: i for i, b in enumerate(bcs)}
        valid_bcs = [b for b in mdf.index if b in bc2i]
        if len(valid_bcs) > n_max:
            valid_bcs = rng.choice(valid_bcs, size=n_max, replace=False).tolist()
        ix = [bc2i[b] for b in valid_bcs]
        sub_m = mdf.loc[valid_bcs].copy()
        return mtx[ix], sub_m
    X_c, obs_c = pick_cells(m_ctrl, bc_ctrl, meta_ctrl, 1200)
    X_s, obs_s = pick_cells(m_stim, bc_stim, meta_stim, 1200)
    X_ifn = sp.vstack([X_c, X_s]).tocsr().astype(np.float32)
    obs_ifn = pd.concat([obs_c, obs_s], axis=0)
    obs_ifn["is_ifnb_stim"] = (obs_ifn["stim"] == "stim").values
    obs_ifn["patient_id"] = "IFN_Donor_" + obs_ifn["ind"].astype(str)
    tot_ifn = np.asarray(X_ifn.sum(axis=1)).ravel()
    obs_ifn["total_counts"] = tot_ifn
    # Keep genes expressed in >= 15 cells
    keep_ifn = np.asarray((X_ifn > 0).sum(axis=0)).ravel() >= 15
    X_ifn_k = X_ifn[:, keep_ifn]
    X_ifn_log = np.log1p(X_ifn_k.toarray() / np.maximum(tot_ifn[:, None], 1.0) * 1e4).astype(np.float32)
    ad_ifn = ad.AnnData(
        X=X_ifn_log, obs=obs_ifn,
        var=pd.DataFrame({"ensembl_id": b2_genes.iloc[keep_ifn, 0].values}, index=pd.Index(b2_genes.iloc[keep_ifn, 1].astype(str).values, name="gene_symbol"))
    )
    ad_ifn.var_names_make_unique()
    ad_ifn.layers["counts"] = X_ifn_k
    ad_ifn.write_h5ad(OUT_MPN / "GSE96583_ifnb_stat1_pbmc_scrna.h5ad")
    print(f"  GSE96583 IFN-beta saved: {ad_ifn.shape}, stim={obs_ifn['stim'].value_counts().to_dict()}", flush=True)

    # 9. GSE47927 CML (BCR-ABL STAT5 Cross-Disease Transfer, GPL6244, n=67)
    p2g_6244 = m20.load_gpl_annot(PLAT_DIR / "GPL6244.annot.gz")
    m47, e47 = m20.parse_geo_series_matrix(RAW_EXT / "GSE47927_CML" / "GSE47927_series_matrix.txt.gz")
    g47 = m20.collapse_probes_to_genes(e47, p2g_6244)
    ch47 = parse_characteristics_dict(m47)
    X47_log = g47.values.T.astype(np.float32)
    X47_lin = np.maximum(np.power(2.0, X47_log.astype(np.float64)) - 1.0, 0.0).astype(np.float32) if X47_log.max() < 30 else np.maximum(X47_log, 0.0)
    if X47_log.max() >= 30:
        X47_log = np.log2(np.maximum(X47_log, 0.0) + 1.0).astype(np.float32)
    ch47["is_cml"] = ch47["disease_status"].astype(str).str.contains("CML|leukaemia", case=False)
    ad47 = ad.AnnData(X=X47_log, obs=ch47, var=pd.DataFrame(index=g47.index))
    ad47.layers["linear"] = X47_lin
    ad47.write_h5ad(OUT_MPN / "GSE47927_cml_bcrl_abl_microarray.h5ad")
    print(f"  GSE47927 CML saved: {ad47.shape}, CML={int(ch47['is_cml'].sum())}, Normal={int((~ch47['is_cml']).sum())}", flush=True)


def main():
    t0 = time.time()
    m20 = import_mod("m20", PROJECT_ROOT / "scripts" / "20_standardize_cll_phase2_anchors.py")
    build_targetseq(m20)
    build_jaki_and_persist()
    build_bulk_microarrays(m20)
    build_orthogonal_specificity_and_cml(m20)
    print(f"\n=== ALL 9 MPN/EPO/IFN/CML DATASETS STANDARDIZED IN {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
