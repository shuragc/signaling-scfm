"""
Phase 3 Step 1: Build Standardized Paired Cross-Modal Datasets & Extract RNA Backbone Representations
Builds 3 strictly aligned RNA <-> Non-Sequencing Signal datasets in data/processed/phase3_crossmodal/:
  1. CCLE / DepMap RPPA Phosphoproteomics <-> Paired Bulk RNA-seq (n=889 all, n=155 Heme/Lymphoid, 55 phospho-sites + signaling proteins)
  2. Meier-Abt 2021 Primary CLL Proteomics (QRILC_combat) + Ex-Vivo Kinase Drug Sensitivity <-> Paired Bulk RNA-seq (n=82 primary CLL patients)
  3. Rendeiro 2020 Paired Longitudinal CLL ATAC-seq (GSE111013 narrowPeak x MOESM11 6,797 dynamic regions) <-> GSE111014 scRNA Metacells (4 patients, 12 timepoints -> 240 metacells)

For every dataset, extracts 3 aligned RNA representations on RTX 5090 (bf16):
  - emb_gf_p2  : Phase 2 CondDeconf Geneformer-V2-104M LoRA (L11 Mean 768d) + z_path (128d) + bcr/branch scores
  - emb_gf_fz  : Phase 1 Frozen Geneformer-V2-104M (L11 Mean 768d) [ablation baseline]
  - emb_sc_p2  : Phase 2 CondDeconf scGPT_human LoRA (L12 Mean 512d) + z_path (128d)
  + Clean log-normalized gene expression matrices for Same-Gene mRNA & Gene-Space Ridge/PLS baselines.
"""
import os
import gzip
import importlib.util
import json
import re
import time
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.stats as stats
import anndata as ad
import torch
from transformers import BertModel
from peft import PeftModel
from safetensors.torch import load_file as load_safetensors
from sklearn.decomposition import PCA

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = PROJECT_ROOT / "data" / "processed"
P3_DIR = PROC_DIR / "phase3_crossmodal"
P3_DIR.mkdir(parents=True, exist_ok=True)

RPPA_DIR = PROJECT_ROOT / "data" / "non_sequencing" / "rppa_depmap"
MEIER_DIR = P3_DIR / "meier_abt_cll"
ATAC_DIR = PROJECT_ROOT / "data" / "non_sequencing" / "atac_cll_GSE111013"
MOESM11_PATH = Path(os.environ.get("SIGNALING_SCFM_DATA_WAREHOUSE", str(Path(__file__).resolve().parents[1] / "data" / "external_warehouse"))) / "GSE111014" / "41467_2019_14081_MOESM11_ESM.xlsx"

GF_BASE = Path(os.environ.get("SIGNALING_SCFM_GF_DIR", str(Path.home() / "models" / "scfm" / "Geneformer-V2-104M")))
GF_LORA_DIR = PROJECT_ROOT / "checkpoints" / "phase2_cll_lora" / "geneformer_v2_cond_deconf"
SCGPT_BASE = Path(os.environ.get("SIGNALING_SCFM_SCGPT_DIR", str(Path.home() / "models" / "scfm" / "scGPT_human")))
SCGPT_LORA_PT = PROJECT_ROOT / "checkpoints" / "phase2_cll_lora" / "scgpt_human_cond_deconf" / "scgpt_cll_bcr_lora_and_heads.pt"

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# Curated BCR / JAK-STAT / PI3K / NFkB / MAPK / Survival signaling proteins for primary CLL proteomics evaluation
CLL_SIGNALING_PROTEINS = [
    "BTK", "SYK", "LYN", "BLNK", "PLCG2", "CD79A", "CD79B", "CD19", "MS4A1", "CARD11", "MALT1", "BCL10",
    "PIK3CD", "PIK3R1", "PIK3CA", "AKT1", "AKT2", "MTOR", "RPS6", "EIF4EBP1", "GSK3B", "FOXO1",
    "NFKB1", "NFKB2", "RELA", "RELB", "REL", "CHUK", "IKBKB", "IKBKG", "NFKBIA", "TRAF1", "BIRC3",
    "MAPK1", "MAPK3", "MAP2K1", "MAP2K2", "RAF1", "PRKCB", "VAV1", "RAC1", "RAC2",
    "STAT1", "STAT3", "STAT5A", "STAT5B", "STAT6", "JAK1", "JAK2", "JAK3", "TYK2",
    "BCL2", "MCL1", "BCL2L1", "MYC", "IRF4", "PAX5", "EBF1", "SPI1", "TCF3", "ZAP70", "CXCR4", "CD38", "CD5",
    "JUNB", "JUN", "FOS", "EGR1", "ICAM1", "CD83", "CD69", "MARCKS", "PTPN6", "INPP5D", "CD22", "FCGR2B",
]


def import_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@torch.no_grad()
def extract_gf_embeddings(model_backbone, task_heads, seqs, batch_size=32, pad_id=0):
    model_backbone.eval()
    n = len(seqs)
    emb_l11 = np.zeros((n, 768), dtype=np.float32)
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
            gm[bi, 1:L-1] = 1.0 if L > 2 else 0.0
            if L <= 2:
                gm[bi, 0] = 1.0
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model_backbone(input_ids=inp, attention_mask=attn, output_hidden_states=True)
        h = out.hidden_states[-2].float()
        pooled = (h * gm.unsqueeze(-1)).sum(dim=1) / gm.sum(dim=1, keepdim=True).clamp(min=1.0)
        emb_l11[ix] = pooled.cpu().numpy()

    if task_heads is None:
        return emb_l11, None, None, None

    # Pass through saved Phase 2 proj + bcr_head + branch_head
    proj, bcr_h, br_h = task_heads
    t_emb = torch.from_numpy(emb_l11).to(DEVICE)
    z = proj(t_emb)
    bcr = bcr_h(z).squeeze(-1).cpu().numpy()
    br = br_h(z).cpu().numpy()
    return emb_l11, z.cpu().numpy(), bcr, br


@torch.no_grad()
def extract_scgpt_embeddings(sc_model, seqs_ids, seqs_vals, pad_id, batch_size=32):
    sc_model.eval()
    n = len(seqs_ids)
    emb_m = np.zeros((n, 512), dtype=np.float32)
    z_out = np.zeros((n, 128), dtype=np.float32)
    bcr_out = np.zeros(n, dtype=np.float32)
    order = np.argsort([len(s) for s in seqs_ids])
    for st in range(0, n, batch_size):
        ix = order[st:st + batch_size]
        max_l = max(len(seqs_ids[j]) for j in ix)
        inp = torch.full((len(ix), max_l), pad_id, dtype=torch.long, device=DEVICE)
        val = torch.full((len(ix), max_l), -2.0, dtype=torch.float32, device=DEVICE)
        pm = torch.ones((len(ix), max_l), dtype=torch.bool, device=DEVICE)
        for bi, j in enumerate(ix):
            L = len(seqs_ids[j])
            inp[bi, :L] = torch.from_numpy(seqs_ids[j].astype(np.int64))
            val[bi, :L] = torch.from_numpy(seqs_vals[j].astype(np.float32))
            pm[bi, :L] = False
        pooled = sc_model.encode_mean(inp, val, pm)
        z = sc_model.proj(pooled)
        bcr = sc_model.bcr_head(z).squeeze(-1)
        emb_m[ix] = pooled.cpu().numpy()
        z_out[ix] = z.cpu().numpy()
        bcr_out[ix] = bcr.cpu().numpy()
    return emb_m, z_out, bcr_out


def load_phase2_models(sc_mod):
    print("Loading Frozen GF-V2, Phase 2 CondDeconf GF-V2 LoRA, and Phase 2 CondDeconf scGPT LoRA...", flush=True)
    # 1. Frozen Geneformer-V2
    gf_fz = BertModel.from_pretrained(str(GF_BASE), torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(DEVICE)
    gf_fz.eval()

    # 2. Phase 2 CondDeconf Geneformer-V2 LoRA + Heads
    gf_base2 = BertModel.from_pretrained(str(GF_BASE), torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    gf_p2 = PeftModel.from_pretrained(gf_base2, str(GF_LORA_DIR / "lora_adapter")).to(DEVICE)
    gf_p2.eval()
    h_sd = torch.load(GF_LORA_DIR / "task_heads.pt", map_location=DEVICE)
    proj = torch.nn.Sequential(
        torch.nn.LayerNorm(768), torch.nn.Dropout(0.15), torch.nn.Linear(768, 128), torch.nn.GELU(), torch.nn.LayerNorm(128)
    ).to(DEVICE)
    bcr_h = torch.nn.Linear(128, 1).to(DEVICE)
    br_h = torch.nn.Linear(128, 2).to(DEVICE)
    proj.load_state_dict(h_sd["proj"]); bcr_h.load_state_dict(h_sd["bcr_head"]); br_h.load_state_dict(h_sd["branch_head"])
    proj.eval(); bcr_h.eval(); br_h.eval()

    # 3. Phase 2 CondDeconf scGPT LoRA
    with open(SCGPT_BASE / "vocab.json", "r", encoding="utf-8") as f:
        sc_vocab = json.load(f)
    with open(SCGPT_BASE / "config.json", "r", encoding="utf-8") as f:
        sc_cfg = json.load(f)
    pad_id = int(sc_vocab["<pad>"]); cls_id = int(sc_vocab["<cls>"])
    sc_sd = load_safetensors(str(SCGPT_BASE / "model.safetensors"))
    sc_p2 = sc_mod.DeconfoundedScGPTLoRA(sc_sd, sc_cfg, pad_id, n_domains=2).to(DEVICE)
    lora_sd = torch.load(SCGPT_LORA_PT, map_location=DEVICE)
    sc_p2.load_state_dict(lora_sd, strict=False)
    sc_p2.eval()
    return gf_fz, gf_p2, (proj, bcr_h, br_h), sc_p2, sc_vocab, cls_id, pad_id


# ==================== MODALITY 1: CCLE RPPA PHOSPHOPROTEOMICS ====================
def prepare_ccle_rppa(gf_mod, sc_mod, gf_dicts, gf_fz, gf_p2, gf_heads, sc_p2, sc_vocab, cls_id, pad_id):
    print("\n=== [Modality 1/3] Preparing CCLE/DepMap Paired RPPA Phosphoproteomics <-> RNA-seq ===", flush=True)
    ab_df = pd.read_csv(RPPA_DIR / "CCLE_RPPA_Ab_info_20180123.csv")
    rppa = pd.read_csv(RPPA_DIR / "CCLE_RPPA_20180123.csv", index_col=0)
    ann = pd.read_csv(RPPA_DIR / "Cell_lines_annotations_20181226.txt", sep="\t").set_index("CCLE_ID")

    # Read CCLE RNA-seq TPM (gene_id, transcript_ids, cell_lines...)
    rna_df = pd.read_csv(RPPA_DIR / "CCLE_RNAseq_rsem_genes_tpm_20180929.txt.gz", sep="\t")
    ens_ids = rna_df["gene_id"].astype(str).str.split(".").str[0].values
    rna_mat_df = rna_df.iloc[:, 2:]
    paired_ids = sorted(set(rppa.index) & set(rna_mat_df.columns))
    print(f"  Paired CCLE cell lines: {len(paired_ids)}")

    # Map Ensembl IDs to HGNC symbols using Geneformer dict (reverse of name2ens)
    tok_dict, med_dict, name2ens, ens_map = gf_dicts
    ens2sym = {}
    for sym, eid in name2ens.items():
        if eid not in ens2sym:
            ens2sym[eid] = sym
    syms = np.array([ens2sym.get(e, e) for e in ens_ids], dtype=str)

    # Extract TPM matrix (cells x genes)
    X_tpm = rna_mat_df[paired_ids].values.T.astype(np.float32)  # (889, 57820)
    X_log = np.log1p(X_tpm)

    # Select top-2000 HVG for gene-space Ridge/PLS baselines + exact RPPA target genes for Same-Gene mRNA baseline!
    ab_target_genes = set()
    for tg in ab_df["Target_Genes"].dropna():
        for g in re.split(r"[\s,;]+", str(tg).strip()):
            if g:
                ab_target_genes.add(g)
    var_g = X_log.var(axis=0)
    top_hvg_idx = np.argsort(-var_g)[:2000]
    tgt_idx = [i for i, s in enumerate(syms) if s in ab_target_genes]
    keep_base_idx = sorted(set(top_hvg_idx.tolist()) | set(tgt_idx))
    X_base = X_log[:, keep_base_idx].astype(np.float32)
    base_genes = syms[keep_base_idx]

    # Tokenize & embed with GF-V2 (Frozen + Phase 2) and scGPT (Phase 2)
    map_gf = gf_mod.resolve_ensembl_ids(syms.tolist(), ens_ids.tolist(), tok_dict, med_dict, name2ens, ens_map)
    seqs_gf = gf_mod.tokenize_rank_value(X_tpm, [x[0] for x in map_gf], [x[1] for x in map_gf], [x[2] for x in map_gf], max_len=1024)
    emb_gf_fz, _, _, _ = extract_gf_embeddings(gf_fz, None, seqs_gf, batch_size=32)
    emb_gf_p2, z_gf_p2, bcr_gf_p2, br_gf_p2 = extract_gf_embeddings(gf_p2, gf_heads, seqs_gf, batch_size=32)

    s_id, _, s_bn = sc_mod.tokenize_scgpt_pathway_blind(X_log, syms.tolist(), sc_vocab, cls_id, max_genes=1200)
    emb_sc_p2, z_sc_p2, bcr_sc_p2 = extract_scgpt_embeddings(sc_p2, s_id, s_bn, pad_id, batch_size=32)

    # Clean RPPA matrix (impute rare NaNs with column median)
    Y_df = rppa.loc[paired_ids].copy()
    for c in Y_df.columns:
        if Y_df[c].isna().any():
            Y_df[c] = Y_df[c].fillna(Y_df[c].median())
    ab_names = Y_df.columns.values.astype(str)
    ab_is_phospho = np.array([bool(re.search(r"_p[STY]|Phospho", a, re.I)) for a in ab_names])
    ab_map = ab_df.set_index("Antibody_Name")["Target_Genes"].to_dict()
    ab_targets = np.array([str(ab_map.get(a, "")) for a in ab_names], dtype=str)

    # Lineage annotations
    site = np.array([str(ann.loc[cid, "Site_Primary"]) if cid in ann.index else "UNKNOWN" for cid in paired_ids], dtype=str)
    hist = np.array([str(ann.loc[cid, "Hist_Subtype1"]) if cid in ann.index else "UNKNOWN" for cid in paired_ids], dtype=str)
    is_heme = np.array(["haematopoietic" in s.lower() or "lymphoid" in s.lower() for s in site])

    np.savez_compressed(
        P3_DIR / "ccle_rppa_paired.npz",
        cell_ids=np.array(paired_ids, dtype=str),
        site=site, hist_subtype=hist, is_heme=is_heme,
        Y_rppa=Y_df.values.astype(np.float32),
        ab_names=ab_names, ab_is_phospho=ab_is_phospho, ab_targets=ab_targets,
        emb_gf_fz=emb_gf_fz, emb_gf_p2=emb_gf_p2, z_gf_p2=z_gf_p2, bcr_gf_p2=bcr_gf_p2, br_gf_p2=br_gf_p2,
        emb_sc_p2=emb_sc_p2, z_sc_p2=z_sc_p2, bcr_sc_p2=bcr_sc_p2,
        X_base=X_base, base_genes=base_genes,
    )
    print(f"  Saved ccle_rppa_paired.npz: n={len(paired_ids)} (heme={is_heme.sum()}), n_ab={len(ab_names)} (phospho={ab_is_phospho.sum()}), GF_mapped={len(map_gf)}", flush=True)


# ==================== MODALITY 2: MEIER-ABT 2021 PRIMARY CLL PROTEOMICS ====================
def prepare_meier_cll_proteomics(gf_mod, sc_mod, gf_dicts, gf_fz, gf_p2, gf_heads, sc_p2, sc_vocab, cls_id, pad_id):
    print("\n=== [Modality 2/3] Preparing Meier-Abt 2021 Primary CLL Proteomics + Drug <-> RNA-seq ===", flush=True)
    rna_df = pd.read_csv(MEIER_DIR / "rna_counts.tsv.gz", sep="\t", index_col=0)
    prot_df = pd.read_csv(MEIER_DIR / "protein_matrix_combat.tsv", sep="\t", index_col=0)
    prot_rd = pd.read_csv(MEIER_DIR / "protein_rowdata.tsv", sep="\t").set_index("protein_id")
    pat_meta = pd.read_csv(MEIER_DIR / "patMeta.tsv", sep="\t").set_index("Patient.ID")
    drug_df = pd.read_csv(MEIER_DIR / "drug_viability_mean.tsv", sep="\t")

    paired_pts = sorted(set(rna_df.columns) & set(prot_df.columns))
    print(f"  Paired primary CLL patients (RNA-seq + QRILC_combat Proteomics): n={len(paired_pts)}")

    # Map RNA Ensembl IDs to HGNC symbols
    tok_dict, med_dict, name2ens, ens_map = gf_dicts
    ens2sym = {}
    for sym, eid in name2ens.items():
        if eid not in ens2sym:
            ens2sym[eid] = sym
    rna_ens = rna_df.index.astype(str).str.split(".").str[0].values
    rna_syms = np.array([ens2sym.get(e, e) for e in rna_ens], dtype=str)

    counts = rna_df[paired_pts].values.T.astype(np.float32)  # (82, G)
    lib = counts.sum(axis=1, keepdims=True)
    X_log = np.log1p(counts / np.maximum(lib, 1.0) * 1e4).astype(np.float32)

    # Map Protein IDs to clean HGNC symbols (keep unique symbol with highest variance if duplicated)
    p_sub = prot_df[paired_pts].copy()
    p_syms = prot_rd.loc[p_sub.index, "hgnc_symbol"].fillna("").astype(str).str.strip()
    valid_p = p_syms != ""
    p_sub = p_sub.loc[valid_p].copy()
    p_sub["sym"] = p_syms.loc[valid_p].values
    p_sub["v"] = p_sub[paired_pts].var(axis=1)
    p_clean = p_sub.sort_values("v", ascending=False).drop_duplicates("sym").set_index("sym")[paired_pts]
    # Impute any rare missing protein values with row median
    p_clean = p_clean.T.fillna(p_clean.median(axis=1)).T
    Y_prot = p_clean.values.T.astype(np.float32)  # (82, n_prot)
    prot_syms = p_clean.index.values.astype(str)
    sig_mask = np.isin(prot_syms, CLL_SIGNALING_PROTEINS)
    print(f"  Clean unique HGNC proteins: {len(prot_syms)}, curated CLL signaling proteins detected: {sig_mask.sum()}/{len(CLL_SIGNALING_PROTEINS)}")

    # Keep top-2000 HVG + all protein-matched genes for baselines
    var_g = X_log.var(axis=0)
    keep_base_idx = sorted(set(np.argsort(-var_g)[:2000].tolist()) | set([i for i, s in enumerate(rna_syms) if s in set(prot_syms)]))
    X_base = X_log[:, keep_base_idx].astype(np.float32)
    base_genes = rna_syms[keep_base_idx]

    # Tokenize & embed
    map_gf = gf_mod.resolve_ensembl_ids(rna_syms.tolist(), rna_ens.tolist(), tok_dict, med_dict, name2ens, ens_map)
    seqs_gf = gf_mod.tokenize_rank_value(counts, [x[0] for x in map_gf], [x[1] for x in map_gf], [x[2] for x in map_gf], max_len=1024)
    emb_gf_fz, _, _, _ = extract_gf_embeddings(gf_fz, None, seqs_gf, batch_size=16)
    emb_gf_p2, z_gf_p2, bcr_gf_p2, br_gf_p2 = extract_gf_embeddings(gf_p2, gf_heads, seqs_gf, batch_size=16)

    s_id, _, s_bn = sc_mod.tokenize_scgpt_pathway_blind(X_log, rna_syms.tolist(), sc_vocab, cls_id, max_genes=1200)
    emb_sc_p2, z_sc_p2, bcr_sc_p2 = extract_scgpt_embeddings(sc_p2, s_id, s_bn, pad_id, batch_size=16)

    # Align IGHV & Key Kinase Inhibitor Ex-Vivo Viability via verified 82/82 P-to-H map!
    p2h_df = pd.read_csv(MEIER_DIR / "patient_P_to_H_map.tsv", sep="\t").set_index("P")
    paired_H = [str(p2h_df.loc[p, "H_rna"]) for p in paired_pts]
    ighv = np.array([str(pat_meta.loc[h, "IGHV.status"]) if h in pat_meta.index else "NA" for h in paired_H], dtype=str)
    tri12 = np.array([str(pat_meta.loc[h, "trisomy12"]) if h in pat_meta.index else "NA" for h in paired_H], dtype=str)
    key_drugs = ["Ibrutinib", "ONO-4059", "PRT062607", "Idelalisib", "Duvelisib", "Dasatinib", "MK-2206", "AZD8055", "Venetoclax"]
    drug_piv = drug_df.pivot_table(index="patientID", columns="Drug", values="normVal", aggfunc="mean")
    drug_mat = np.full((len(paired_pts), len(key_drugs)), np.nan, dtype=np.float32)
    for pi, hid in enumerate(paired_H):
        if hid in drug_piv.index:
            for di, dn in enumerate(key_drugs):
                if dn in drug_piv.columns:
                    drug_mat[pi, di] = drug_piv.loc[hid, dn]

    # Sanity-check biological checksum: ZAP70 / CD38 mRNA <-> protein correlation!
    for chk_g in ["ZAP70", "CD38", "SYK", "BTK"]:
        if chk_g in prot_syms and chk_g in base_genes:
            ri = int(np.where(base_genes == chk_g)[0][0])
            pi_g = int(np.where(prot_syms == chk_g)[0][0])
            r_chk = stats.spearmanr(X_base[:, ri], Y_prot[:, pi_g]).statistic
            print(f"  [Biological Checksum] {chk_g} mRNA <-> Protein Spearman r = {r_chk:+.3f}", flush=True)

    np.savez_compressed(
        P3_DIR / "meier_abt_cll_proteomics_paired.npz",
        patient_ids=np.array(paired_H, dtype=str),
        ighv=ighv, trisomy12=tri12,
        Y_prot=Y_prot, prot_syms=prot_syms, prot_is_signaling=sig_mask,
        drug_viability=drug_mat, drug_names=np.array(key_drugs, dtype=str),
        emb_gf_fz=emb_gf_fz, emb_gf_p2=emb_gf_p2, z_gf_p2=z_gf_p2, bcr_gf_p2=bcr_gf_p2, br_gf_p2=br_gf_p2,
        emb_sc_p2=emb_sc_p2, z_sc_p2=z_sc_p2, bcr_sc_p2=bcr_sc_p2,
        X_base=X_base, base_genes=base_genes,
    )
    print(f"  Saved meier_abt_cll_proteomics_paired.npz: n={len(paired_pts)}, Y_prot={Y_prot.shape}, drugs_nonNaN={(~np.isnan(drug_mat[:,0])).sum()}/{len(paired_pts)}", flush=True)


# ==================== MODALITY 3: RENDEIRO 2020 PAIRED ATAC-SEQ <-> scRNA METACELLS ====================
def quant_narrowpeak_over_regions(peak_gz: Path, reg_by_chr: dict, n_regions: int) -> np.ndarray:
    """Fast interval overlap: max peak signalValue (col 6) & -log10(q) (col 8) per MOESM11 dynamic chromatin region."""
    sig_vec = np.zeros(n_regions, dtype=np.float32)
    with gzip.open(peak_gz, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            p = line.rstrip("\r\n").split("\t")
            if len(p) < 9:
                continue
            ch = p[0]
            if ch not in reg_by_chr:
                continue
            ps, pe = int(p[1]), int(p[2])
            val = float(p[6])  # MACS2 fold-enrichment signalValue
            starts, ends, r_idxs = reg_by_chr[ch]
            # Binary search candidate overlapping regions
            hi = np.searchsorted(starts, pe, side="right")
            lo = max(0, np.searchsorted(starts, ps - 20000, side="left"))
            for k in range(lo, hi):
                if ends[k] >= ps and starts[k] <= pe:
                    ri = r_idxs[k]
                    if val > sig_vec[ri]:
                        sig_vec[ri] = val
    return np.log1p(sig_vec)


def prepare_rendeiro_atac_metacells(gf_mod, sc_mod, gf_dicts, gf_fz, gf_p2, gf_heads, sc_p2, sc_vocab, cls_id, pad_id):
    print("\n=== [Modality 3/3] Preparing Rendeiro 2020 Paired Longitudinal CLL ATAC-seq <-> scRNA Metacells ===", flush=True)
    m11 = pd.read_excel(MOESM11_PATH)
    # Parse Region chr:start-end
    chrs, starts, ends = [], [], []
    for r in m11["Region"].astype(str):
        c, span = r.split(":")
        s, e = span.split("-")
        chrs.append(c); starts.append(int(s)); ends.append(int(e))
    m11["chr"] = chrs; m11["start"] = starts; m11["end"] = ends
    n_reg = len(m11)
    clusters = m11["Cluster assignment"].values.astype(int)

    reg_by_chr = {}
    for ch, grp in m11.groupby("chr"):
        g_s = grp.sort_values("start")
        reg_by_chr[ch] = (g_s["start"].values, g_s["end"].values, g_s.index.values)

    # Quantify all paired CLL ATAC narrowPeak files for scRNA patients (CLL1/5/6/8)
    ad11 = ad.read_h5ad(PROC_DIR / "GSE111014_cll_btki_scrna.h5ad")
    cll_obs = ad11.obs[ad11.obs["is_cll_cell"].values].copy()
    # Check exact (patient_id, btki_days) combinations available in GSE111014 scRNA!
    sc_pairs = sorted(set(zip(cll_obs["patient_id"].astype(str), cll_obs["treatment_days"].astype(int))))
    print(f"  GSE111014 scRNA (patient, day) pairs: {sc_pairs}")

    # Match each scRNA (patient, day) to its exact GSE111013 ATAC-seq narrowPeak file
    atac_files = {}
    for fp in sorted(ATAC_DIR.glob("*_CLL.peaks.narrowPeak.gz")):
        m = re.search(r"_(CLL\d+)_0*(\d+)d_CLL\.peaks", fp.name)
        if m:
            atac_files[(m.group(1), int(m.group(2)))] = fp

    matched_pairs = [pair for pair in sc_pairs if pair in atac_files]
    print(f"  EXACT 1-to-1 (patient, day) scRNA <-> ATAC pairs matched: {len(matched_pairs)}: {matched_pairs}")

    # Compute ATAC accessibility matrix (n_matched_states x 6,797 dynamic regions)
    atac_mat = np.zeros((len(matched_pairs), n_reg), dtype=np.float32)
    for si, pair in enumerate(matched_pairs):
        atac_mat[si] = quant_narrowpeak_over_regions(atac_files[pair], reg_by_chr, n_reg)
    # Row-normalize each ATAC sample (quantile/z-score across dynamic regions to remove ATAC library depth!)
    atac_norm = (atac_mat - atac_mat.mean(axis=1, keepdims=True)) / (atac_mat.std(axis=1, keepdims=True) + 1e-6)

    # Compute 4 dynamic temporal cluster chromatin scores + top-10 PCA chromatin state vector
    clust_scores = np.zeros((len(matched_pairs), 4), dtype=np.float32)
    for ci in range(4):
        clust_scores[:, ci] = atac_norm[:, clusters == (ci + 1)].mean(axis=1)
    # Chromatin BCR-Open Index = Closing-on-BTKi Cluster minus Opening-on-BTKi Cluster (determined strictly from d0 vs d120+ sign!)
    d0_mask = np.array([d == 0 for _, d in matched_pairs])
    late_mask = np.array([d >= 120 for _, d in matched_pairs])
    print("  MOESM11 Cluster ATAC accessibility (d0 mean vs d120+ mean):")
    for ci in range(4):
        print(f"    Cluster {ci+1} (n={(clusters==ci+1).sum():4d}): d0={clust_scores[d0_mask, ci].mean():+.3f}, d120+={clust_scores[late_mask, ci].mean():+.3f}")

    # Build 20 Embedding-Space Metacells per matched (patient, day) state from GSE111014 isolated CLL single cells!
    # Crucially, scFM embeddings (Geneformer-V2 & scGPT) are computed on NATIVE SINGLE CELLS first, then mean-pooled
    # across k=40 cells per metacell (avoiding the rank-tokenization UMI-asymmetry crossover of raw-count-summed pools!).
    rng = np.random.default_rng(42)
    n_mc_per_state = 20
    tok_dict, med_dict, name2ens, ens_map = gf_dicts
    map_gf = gf_mod.resolve_ensembl_ids(ad11.var_names.tolist(), ad11.var["ensembl_id"].tolist(), tok_dict, med_dict, name2ens, ens_map)

    # First collect up to 600 isolated CLL single cells per matched (patient, day) state for native single-cell inference
    state_cell_ranges = []
    sc_cell_indices = []
    for si, (pid, day) in enumerate(matched_pairs):
        mask = ad11.obs["is_cll_cell"].values & (ad11.obs["patient_id"].astype(str).values == pid) & (ad11.obs["treatment_days"].astype(int).values == day)
        cell_ix = np.where(mask)[0]
        if len(cell_ix) > 600:
            cell_ix = rng.choice(cell_ix, size=600, replace=False)
        st_off = len(sc_cell_indices)
        sc_cell_indices.extend(cell_ix.tolist())
        state_cell_ranges.append((st_off, len(sc_cell_indices)))
    sc_cell_indices = np.array(sc_cell_indices, dtype=np.int64)
    print(f"  Running native single-cell scFM inference on {len(sc_cell_indices):,} CLL cells across {len(matched_pairs)} ATAC-matched states...", flush=True)

    X_sc_cnt = ad11.layers["counts"][sc_cell_indices]
    X_sc_log = ad11.X[sc_cell_indices]
    seqs_gf_sc = gf_mod.tokenize_rank_value(X_sc_cnt, [x[0] for x in map_gf], [x[1] for x in map_gf], [x[2] for x in map_gf], max_len=1024)
    sc_emb_gf_fz, _, _, _ = extract_gf_embeddings(gf_fz, None, seqs_gf_sc, batch_size=64)
    sc_emb_gf_p2, sc_z_gf_p2, sc_bcr_gf_p2, sc_br_gf_p2 = extract_gf_embeddings(gf_p2, gf_heads, seqs_gf_sc, batch_size=64)

    s_id_sc, _, s_bn_sc = sc_mod.tokenize_scgpt_pathway_blind(X_sc_log, ad11.var_names.tolist(), sc_vocab, cls_id, max_genes=1200)
    sc_emb_sc_p2, sc_z_sc_p2, sc_bcr_sc_p2 = extract_scgpt_embeddings(sc_p2, s_id_sc, s_bn_sc, pad_id, batch_size=64)

    # Aggregate into 20 metacells per state (k=40 single cells per metacell):
    # - Gene-space X_base: log1p(CPM) of summed counts
    # - scFM representations: mean of native single-cell embeddings & scores!
    mc_log_list = []
    mc_pat, mc_day, mc_state_idx, mc_umi = [], [], [], []
    mc_atac_clust, mc_atac_full = [], []
    mc_gf_fz, mc_gf_p2, mc_z_gf, mc_bcr_gf, mc_br_gf = [], [], [], [], []
    mc_sc_p2, mc_z_sc, mc_bcr_sc = [], [], []

    for si, (pid, day) in enumerate(matched_pairs):
        lo, hi = state_cell_ranges[si]
        pool_loc = np.arange(lo, hi)
        k_cells = min(40, max(15, len(pool_loc) // 5))
        for mi in range(n_mc_per_state):
            pick_loc = rng.choice(pool_loc, size=k_cells, replace=(len(pool_loc) < k_cells))
            pick_glob = sc_cell_indices[pick_loc]
            c_sum = np.asarray(ad11.layers["counts"][pick_glob].sum(axis=0)).ravel().astype(np.float32)
            l_norm = np.log1p(c_sum / max(c_sum.sum(), 1.0) * 1e4).astype(np.float32)
            mc_log_list.append(l_norm)
            mc_pat.append(pid); mc_day.append(day); mc_state_idx.append(si); mc_umi.append(float(c_sum.sum()))
            mc_atac_clust.append(clust_scores[si])
            mc_atac_full.append(atac_norm[si])
            mc_gf_fz.append(sc_emb_gf_fz[pick_loc].mean(axis=0))
            mc_gf_p2.append(sc_emb_gf_p2[pick_loc].mean(axis=0))
            mc_z_gf.append(sc_z_gf_p2[pick_loc].mean(axis=0))
            mc_bcr_gf.append(float(sc_bcr_gf_p2[pick_loc].mean()))
            mc_br_gf.append(sc_br_gf_p2[pick_loc].mean(axis=0))
            mc_sc_p2.append(sc_emb_sc_p2[pick_loc].mean(axis=0))
            mc_z_sc.append(sc_z_sc_p2[pick_loc].mean(axis=0))
            mc_bcr_sc.append(float(sc_bcr_sc_p2[pick_loc].mean()))

    X_mc_log = np.vstack(mc_log_list)
    Y_atac_clust = np.vstack(mc_atac_clust).astype(np.float32)
    Y_atac_reg = np.vstack(mc_atac_full).astype(np.float32)
    emb_gf_fz = np.vstack(mc_gf_fz).astype(np.float32)
    emb_gf_p2 = np.vstack(mc_gf_p2).astype(np.float32)
    z_gf_p2 = np.vstack(mc_z_gf).astype(np.float32)
    bcr_gf_p2 = np.array(mc_bcr_gf, dtype=np.float32)
    br_gf_p2 = np.vstack(mc_br_gf).astype(np.float32)
    emb_sc_p2 = np.vstack(mc_sc_p2).astype(np.float32)
    z_sc_p2 = np.vstack(mc_z_sc).astype(np.float32)
    bcr_sc_p2 = np.array(mc_bcr_sc, dtype=np.float32)

    # Sanity check zero-shot correlation of native-scFM bcr_gf_p2 vs measured ATAC_BCR_Open_Index!
    open_idx_chk = Y_atac_clust[:, 0] - Y_atac_clust[:, 1]
    print(f"  [Native-SC Metacell Sanity] GF-V2 P2 bcr_score vs ATAC_BCR_Open_Index: r={stats.pearsonr(bcr_gf_p2, open_idx_chk).statistic:+.3f}, rho={stats.spearmanr(bcr_gf_p2, open_idx_chk).statistic:+.3f}", flush=True)
    print(f"  [Native-SC Metacell Sanity] scGPT P2 bcr_score vs ATAC_BCR_Open_Index: r={stats.pearsonr(bcr_sc_p2, open_idx_chk).statistic:+.3f}, rho={stats.spearmanr(bcr_sc_p2, open_idx_chk).statistic:+.3f}", flush=True)

    # Also build 16-dim compressed epigenomic module vector (4 clusters x 4 sub-quantile blocks by D-statistic = zero leakage, deterministic!)
    d_stat = m11["D statistic"].values
    epig_mods = []
    epig_names = []
    for ci in range(1, 5):
        c_idx = np.where(clusters == ci)[0]
        q_edges = np.quantile(d_stat[c_idx], [0.0, 0.25, 0.5, 0.75, 1.0])
        q_edges[-1] += 1e-6
        for qi in range(4):
            sub_i = c_idx[(d_stat[c_idx] >= q_edges[qi]) & (d_stat[c_idx] < q_edges[qi + 1])]
            if len(sub_i) == 0:
                sub_i = c_idx
            epig_mods.append(Y_atac_reg[:, sub_i].mean(axis=1))
            epig_names.append(f"ATAC_Clust{ci}_Q{qi+1}")
    Y_atac_mod16 = np.column_stack(epig_mods).astype(np.float32)

    # Top-2000 HVG for gene-space baseline
    top_hvg = np.argsort(-X_mc_log.var(axis=0))[:2000]
    X_base = X_mc_log[:, top_hvg].astype(np.float32)
    base_genes = ad11.var_names.values[top_hvg].astype(str)

    np.savez_compressed(
        P3_DIR / "rendeiro_cll_atac_metacells_paired.npz",
        patient_ids=np.array(mc_pat, dtype=str),
        btki_days=np.array(mc_day, dtype=np.int32),
        state_idx=np.array(mc_state_idx, dtype=np.int32),
        total_counts=np.array(mc_umi, dtype=np.float32),
        Y_atac_clust4=Y_atac_clust,
        Y_atac_mod16=Y_atac_mod16,
        epig_names=np.array(epig_names, dtype=str),
        emb_gf_fz=emb_gf_fz, emb_gf_p2=emb_gf_p2, z_gf_p2=z_gf_p2, bcr_gf_p2=bcr_gf_p2, br_gf_p2=br_gf_p2,
        emb_sc_p2=emb_sc_p2, z_sc_p2=z_sc_p2, bcr_sc_p2=bcr_sc_p2,
        X_base=X_base, base_genes=base_genes,
    )
    print(f"  Saved rendeiro_cll_atac_metacells_paired.npz: n_metacells={len(mc_pat)} ({len(matched_pairs)} states x {n_mc_per_state}), Y_mod16={Y_atac_mod16.shape}", flush=True)


def main():
    t0 = time.time()
    gf_mod = import_mod("gf21", PROJECT_ROOT / "scripts" / "21_phase2_geneformer_v2_deconfounded_lora.py")
    sc_mod = import_mod("sc22", PROJECT_ROOT / "scripts" / "22_phase2_scgpt_deconfounded_lora.py")
    gf_dicts = gf_mod.load_geneformer_dicts()
    gf_fz, gf_p2, gf_heads, sc_p2, sc_vocab, cls_id, pad_id = load_phase2_models(sc_mod)

    if not (P3_DIR / "ccle_rppa_paired.npz").exists():
        prepare_ccle_rppa(gf_mod, sc_mod, gf_dicts, gf_fz, gf_p2, gf_heads, sc_p2, sc_vocab, cls_id, pad_id)
    else:
        print("\n=== [Modality 1/3] ccle_rppa_paired.npz already built, skipping ===", flush=True)
    if not (P3_DIR / "meier_abt_cll_proteomics_paired.npz").exists():
        prepare_meier_cll_proteomics(gf_mod, sc_mod, gf_dicts, gf_fz, gf_p2, gf_heads, sc_p2, sc_vocab, cls_id, pad_id)
    else:
        print("\n=== [Modality 2/3] meier_abt_cll_proteomics_paired.npz already built, skipping ===", flush=True)
    prepare_rendeiro_atac_metacells(gf_mod, sc_mod, gf_dicts, gf_fz, gf_p2, gf_heads, sc_p2, sc_vocab, cls_id, pad_id)
    print(f"\n=== ALL 3 PHASE 3 PAIRED CROSS-MODAL DATASETS BUILT IN {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
