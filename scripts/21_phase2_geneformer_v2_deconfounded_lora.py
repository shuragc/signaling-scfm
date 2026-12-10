"""
Phase 2: Deconfounded Multi-Anchor LoRA Fine-Tuning for Geneformer-V2-104M (CLL BCR Signaling)
Runs on RTX 5090 (bf16 + SDPA + PEFT LoRA on L4-L11, L11 Mean pooling):
  - Architecture:
      * Frozen Geneformer-V2-104M backbone + PEFT LoRA (r=8, alpha=16, Q/K/V/O on encoder layers 4..11)
      * L11 Mean gene-token pooling (per Phase 1 discovery; avoids L12 CLS length-sink collapse!)
      * Bottleneck z_path (128d) -> Main BCR activity head + 2-Branch Decoupling Head (BTK/NFkB vs PI3K/AKT)
      * Explicit Deconfounding:
          1) Sequence-length / UMI random token-subsampling augmentation + Siamese consistency loss
          2) Squared Pearson orthogonality penalty against log1p(UMI), seq_len, G2M_score, S_score, CXCR4-CD5 egress
          3) Gradient Reversal Layer (GRL) adversary against continuous confounders + patient/cohort ID
      * Within-patient pairwise ranking loss + ordinal multi-anchor loss (Active > Basal > Blocked)
  - Strict Zero-Leakage Evaluation Suite:
      1) LOCO-1 (Train Bulk/Microarray InVitro + GSE21029 ONLY -> 100% BLIND test on GSE111014 scRNA/pb + GSE152469 CITE-seq + GSE10846 DLBCL)
      2) LOCO-2 (Train InVitro + GSE111014 -> 100% BLIND test on GSE21029 LN/PB + GSE152469 + GSE10846)
      3) LOCO-3 (Train GSE21029 + GSE111014 -> 100% BLIND test on GSE39411 + GSE130385 + GSE52774)
      4) Joint Multi-Anchor Patient-Isolated LOPO CV on GSE111014 + Deconfounding Ablation (Full vs NoDeconf)
      5) High-Dropout Stress Test (30% / 50% / 70% token dropout) + Production LoRA checkpoint export
"""
import os
import copy
import json
import math
import pickle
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
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertModel
from peft import LoraConfig, get_peft_model
from sklearn.metrics import roc_auc_score, average_precision_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = PROJECT_ROOT / "data" / "processed"
GF_DIR = Path(os.environ.get("SIGNALING_SCFM_GF_DIR", str(Path.home() / "models" / "scfm" / "Geneformer-V2-104M")))

OUT_DIR = PROJECT_ROOT / "results" / "phase2_cll_lora"
OUT_TAB = OUT_DIR / "tables"
CKPT_DIR = PROJECT_ROOT / "checkpoints" / "phase2_cll_lora" / "geneformer_v2"
for p in [OUT_TAB, CKPT_DIR]:
    p.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# Curated orthogonal branch transcriptional readout genes (for auxiliary branch head supervision on training split)
BTK_NFKB_GENES = [
    "CCL3", "CCL4", "NFKB2", "RELB", "BCL2A1", "BIRC3", "TRAF1",
    "CD83", "CD69", "ICAM1", "EGR1", "EGR2", "EGR3", "IRF4", "NFKBIA",
]
PI3K_AKT_GENES = [
    "MYC", "CCND2", "PIM2", "PIM3", "HK2", "LDHA", "SLC2A1",
    "VEGFA", "DDIT4", "NCL", "NOP56", "NPM1", "ODC1", "SRM",
]


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==================== GENEFORMER TOKENIZATION ====================
def load_geneformer_dicts():
    with open(GF_DIR / "dicts" / "token_dictionary_gc104M.pkl", "rb") as f:
        tok_dict = pickle.load(f)
    with open(GF_DIR / "dicts" / "gene_median_dictionary_gc104M.pkl", "rb") as f:
        med_dict = pickle.load(f)
    with open(GF_DIR / "dicts" / "gene_name_id_dict_gc104M.pkl", "rb") as f:
        name2ens = pickle.load(f)
    with open(GF_DIR / "dicts" / "ensembl_mapping_dict_gc104M.pkl", "rb") as f:
        ens_map = pickle.load(f)
    return tok_dict, med_dict, name2ens, ens_map


def resolve_ensembl_ids(symbols, ensembl_ids, tok_dict, med_dict, name2ens, ens_map):
    mapped = []
    seen_tok = set()
    for i, sym in enumerate(symbols):
        eid = None
        if ensembl_ids is not None:
            raw_e = str(ensembl_ids[i]).split(".")[0]
            if raw_e in tok_dict and raw_e in med_dict:
                eid = raw_e
            elif raw_e in ens_map and ens_map[raw_e] in tok_dict and ens_map[raw_e] in med_dict:
                eid = ens_map[raw_e]
        if eid is None and sym in name2ens:
            cand = name2ens[sym]
            if cand in tok_dict and cand in med_dict:
                eid = cand
            elif cand in ens_map and ens_map[cand] in tok_dict and ens_map[cand] in med_dict:
                eid = ens_map[cand]
        if eid is not None:
            tid = int(tok_dict[eid])
            if tid not in seen_tok:
                seen_tok.add(tid)
                mapped.append((i, tid, float(med_dict[eid])))
    return mapped


def tokenize_rank_value(X_raw, col_indices, token_ids, medians, max_len=1024, cls_id=2, eos_id=3):
    """Official Geneformer V2 median-normalized rank encoding -> list of int32 numpy arrays."""
    seqs = []
    is_sparse = sp.issparse(X_raw)
    X_sub = X_raw[:, col_indices]
    tok_arr = np.asarray(token_ids, dtype=np.int32)
    med_arr = np.asarray(medians, dtype=np.float64)
    max_genes = max_len - 2
    for i in range(X_raw.shape[0]):
        row = X_sub[i].toarray().ravel() if is_sparse else np.asarray(X_sub[i], dtype=np.float64).ravel()
        nz = np.nonzero(row > 0)[0]
        if len(nz) == 0:
            seqs.append(np.array([cls_id, eos_id], dtype=np.int32))
            continue
        vals = row[nz]
        tot = vals.sum()
        norm_vals = (vals / max(tot, 1e-12) * 1e4) / med_arr[nz]
        order = np.argsort(-norm_vals)[:max_genes]
        ranked = tok_arr[nz[order]]
        seq = np.empty(len(ranked) + 2, dtype=np.int32)
        seq[0] = cls_id
        seq[1:-1] = ranked
        seq[-1] = eos_id
        seqs.append(seq)
    return seqs


def compute_branch_targets(adata: ad.AnnData):
    """Compute within-cohort z-scored BTK/NFkB and PI3K/AKT expression targets + cell cycle/egress proxies."""
    def score_set(genes):
        g_in = [g for g in genes if g in adata.var_names]
        if not g_in:
            return np.zeros(adata.n_obs, dtype=np.float32)
        X = adata[:, g_in].X
        if sp.issparse(X):
            X = X.toarray()
        v = np.asarray(X, dtype=np.float64).mean(axis=1)
        return ((v - v.mean()) / (v.std() + 1e-6)).astype(np.float32)

    btk_s = score_set(BTK_NFKB_GENES)
    pi3k_s = score_set(PI3K_AKT_GENES)
    # Orthogonalize PI3K residual weakly so the 2 heads capture distinct variance
    g2m = adata.obs["G2M_score"].values.astype(np.float32) if "G2M_score" in adata.obs.columns else score_set(["MKI67", "TOP2A", "CDK1", "CCNB2", "UBE2C", "BIRC5"])
    s_sc = adata.obs["S_score"].values.astype(np.float32) if "S_score" in adata.obs.columns else score_set(["PCNA", "MCM2", "MCM4", "TYMS", "RRM2"])
    if "cxcr4_cd5_egress_index" in adata.obs.columns:
        egress = adata.obs["cxcr4_cd5_egress_index"].values.astype(np.float32)
    else:
        cx = score_set(["CXCR4"])
        c5 = score_set(["CD5"])
        egress = (cx - c5).astype(np.float32)
    return btk_s, pi3k_s, g2m, s_sc, egress


def load_all_cll_datasets(tok_dict, med_dict, name2ens, ens_map, max_len=1024):
    """Load and tokenize ALL CLL causal anchors + blind external validation cohorts into uniform dict records."""
    print("=== Loading & Tokenizing ALL Phase 2 CLL Anchors + External Validation Sets ===")
    datasets = {}

    def pack(name, context_group, seqs, y_bin, y_ord, pat_ids, total_counts, btk_t, pi3k_t, g2m, s_sc, egress, extra_obs=None):
        seq_lens = np.array([len(s) - 2 for s in seqs], dtype=np.float32)
        log_umi = np.log1p(np.maximum(total_counts.astype(np.float32), 0.0))
        # Standardize confounders within cohort for balanced regression/penalty
        def z(a):
            return ((a - np.nanmean(a)) / (np.nanstd(a) + 1e-6)).astype(np.float32)
        conf_mat = np.column_stack([z(log_umi), z(seq_lens), z(g2m), z(s_sc), z(egress)]).astype(np.float32)
        return {
            "name": name,
            "context_group": context_group,
            "seqs": seqs,
            "y_bin": np.asarray(y_bin, dtype=np.float32),
            "y_ord": np.asarray(y_ord, dtype=np.float32),
            "patient_id": np.asarray(pat_ids, dtype=str),
            "total_counts": np.asarray(total_counts, dtype=np.float32),
            "seq_lens": seq_lens,
            "g2m": np.asarray(g2m, dtype=np.float32),
            "s_score": np.asarray(s_sc, dtype=np.float32),
            "egress": np.asarray(egress, dtype=np.float32),
            "conf_mat": conf_mat,  # [log_umi, seq_len, g2m, s_score, egress]
            "branch_targets": np.column_stack([btk_t, pi3k_t]).astype(np.float32),
            "extra_obs": extra_obs,
        }

    # 1. GSE21029 (In-vivo Microenvironment LN vs PB, collapsed technical replicates)
    ad21 = ad.read_h5ad(PROC_DIR / "GSE21029_cll_ln_bm_pb.h5ad")
    X21_df = pd.DataFrame(ad21.X, index=ad21.obs_names, columns=ad21.var_names)
    obs21 = ad21.obs.copy()
    obs21["pat_comp"] = obs21["patient_id"].astype(str) + "__" + obs21["compartment"].astype(str)
    X21_col = X21_df.groupby(obs21["pat_comp"]).mean()
    meta21 = obs21.groupby("pat_comp")[["patient_id", "compartment"]].first().loc[X21_col.index]
    m21 = meta21["compartment"].isin(["LN", "PB"]).values
    ad21_sub = ad.AnnData(X=X21_col.loc[m21].values.astype(np.float32), obs=meta21.loc[m21].copy(), var=pd.DataFrame(index=X21_col.columns))
    X21_lin = np.maximum(np.power(10.0, ad21_sub.X.astype(np.float64)) - 1.0, 0.0)
    map21 = resolve_ensembl_ids(ad21_sub.var_names.tolist(), None, tok_dict, med_dict, name2ens, ens_map)
    seqs21 = tokenize_rank_value(X21_lin, [x[0] for x in map21], [x[1] for x in map21], [x[2] for x in map21], max_len=max_len)
    btk21, pi3k21, g2m21, s21, egr21 = compute_branch_targets(ad21_sub)
    y21 = (ad21_sub.obs["compartment"].values == "LN").astype(np.float32)
    datasets["GSE21029"] = pack(
        "GSE21029", "InVivo_LN_PB", seqs21, y21, np.where(y21 == 1, 1.0, 0.0),
        "GSE21029_" + ad21_sub.obs["patient_id"].astype(str).values,
        X21_lin.sum(axis=1), btk21, pi3k21, g2m21, s21, egr21
    )

    # 2. GSE39411 (In-vitro anti-IgM microarray, clean CLL n=88)
    ad39 = ad.read_h5ad(PROC_DIR / "GSE39411_cll_antiIgM_microarray.h5ad")
    ad39_c = ad39[ad39.obs["is_clean_cll_stim"].values].copy()
    map39 = resolve_ensembl_ids(ad39_c.var_names.tolist(), None, tok_dict, med_dict, name2ens, ens_map)
    seqs39 = tokenize_rank_value(ad39_c.layers["linear"], [x[0] for x in map39], [x[1] for x in map39], [x[2] for x in map39], max_len=max_len)
    btk39, pi3k39, g2m39, s39, egr39 = compute_branch_targets(ad39_c)
    y39 = ad39_c.obs["bcr_active"].values.astype(np.float32)
    datasets["GSE39411"] = pack(
        "GSE39411", "InVitro_antiIgM", seqs39, y39, np.where(y39 == 1, 1.0, 0.0),
        ad39_c.obs["patient_id"].values, ad39_c.layers["linear"].sum(axis=1), btk39, pi3k39, g2m39, s39, egr39,
        extra_obs=ad39_c.obs.copy()
    )

    # 3. GSE130385 (In-vitro anti-IgM RNA-seq: T0 vs acute 1h-12h n=36 + full 54 for kinetic validation)
    ad130 = ad.read_h5ad(PROC_DIR / "GSE130385_cll_antiIgM_rnaseq.h5ad")
    map130 = resolve_ensembl_ids(ad130.var_names.tolist(), None, tok_dict, med_dict, name2ens, ens_map)
    m130_ac = ad130.obs["hours"].isin([0.0, 1.0, 1.5, 3.5, 6.5, 12.0]).values
    ad130_ac = ad130[m130_ac].copy()
    seqs130 = tokenize_rank_value(ad130_ac.layers["counts"], [x[0] for x in map130], [x[1] for x in map130], [x[2] for x in map130], max_len=max_len)
    btk130, pi3k130, g2m130, s130, egr130 = compute_branch_targets(ad130_ac)
    y130 = (ad130_ac.obs["hours"].values > 0).astype(np.float32)
    datasets["GSE130385"] = pack(
        "GSE130385", "InVitro_antiIgM", seqs130, y130, np.where(y130 == 1, 1.0, 0.0),
        ad130_ac.obs["patient_id"].values, ad130_ac.obs["total_counts"].values, btk130, pi3k130, g2m130, s130, egr130,
        extra_obs=ad130_ac.obs.copy()
    )

    # 4. GSE52774 (In-vitro immobilized anti-IgM Agilent, n=32)
    ad52 = ad.read_h5ad(PROC_DIR / "GSE52774_cll_antiIgM_agilent.h5ad")
    map52 = resolve_ensembl_ids(ad52.var_names.tolist(), None, tok_dict, med_dict, name2ens, ens_map)
    seqs52 = tokenize_rank_value(ad52.layers["linear"], [x[0] for x in map52], [x[1] for x in map52], [x[2] for x in map52], max_len=max_len)
    btk52, pi3k52, g2m52, s52, egr52 = compute_branch_targets(ad52)
    y52 = ad52.obs["bcr_active"].values.astype(np.float32)
    datasets["GSE52774"] = pack(
        "GSE52774", "InVitro_antiIgM", seqs52, y52, np.where(y52 == 1, 1.0, 0.0),
        ad52.obs["patient_id"].values, ad52.layers["linear"].sum(axis=1), btk52, pi3k52, g2m52, s52, egr52
    )

    # 5. GSE111014 (Exact same 4,419 balanced isolated CLL single cells + pseudobulks as Phase 1!)
    ad11 = ad.read_h5ad(PROC_DIR / "GSE111014_cll_btki_scrna.h5ad")
    pb11 = ad.read_h5ad(PROC_DIR / "GSE111014_cll_pseudobulk.h5ad")
    rng = np.random.default_rng(42)
    cll_mask = ad11.obs["is_cll_cell"].values & ad11.obs["timepoint_group"].isin(["d0_PreBTKi", "d120plus_SteadyBTKi"]).values
    cll_sub = ad11[cll_mask].copy()
    keep_idx = []
    for (pid, grp_name), grp in cll_sub.obs.groupby(["patient_id", "timepoint_group"], observed=True):
        ix = grp.index.values
        if len(ix) > 600:
            ix = rng.choice(ix, size=600, replace=False)
        keep_idx.extend(ix.tolist())
    cll_bal = cll_sub[keep_idx].copy()
    map11 = resolve_ensembl_ids(cll_bal.var_names.tolist(), cll_bal.var["ensembl_id"].tolist(), tok_dict, med_dict, name2ens, ens_map)
    seqs11_sc = tokenize_rank_value(cll_bal.layers["counts"], [x[0] for x in map11], [x[1] for x in map11], [x[2] for x in map11], max_len=max_len)
    btk11, pi3k11, g2m11, s11, egr11 = compute_branch_targets(cll_bal)
    y11_sc = (cll_bal.obs["timepoint_group"].values == "d0_PreBTKi").astype(np.float32)
    datasets["GSE111014_sc"] = pack(
        "GSE111014_sc", "Clinical_BTKi", seqs11_sc, y11_sc, np.where(y11_sc == 1, 0.0, -1.0),
        cll_bal.obs["patient_id"].astype(str).values, cll_bal.obs["total_counts"].values, btk11, pi3k11, g2m11, s11, egr11,
        extra_obs=cll_bal.obs.copy()
    )

    m11_pb = pb11.obs["timepoint_group"].isin(["d0_PreBTKi", "d120plus_SteadyBTKi"]).values
    pb11_sub = pb11[m11_pb].copy()
    seqs11_pb = tokenize_rank_value(pb11_sub.layers["raw_counts"], [x[0] for x in map11], [x[1] for x in map11], [x[2] for x in map11], max_len=max_len)
    btk_pb, pi3k_pb, g2m_pb, s_pb, egr_pb = compute_branch_targets(pb11_sub)
    y11_pb = (pb11_sub.obs["timepoint_group"].values == "d0_PreBTKi").astype(np.float32)
    datasets["GSE111014_pb"] = pack(
        "GSE111014_pb", "Clinical_BTKi_PB", seqs11_pb, y11_pb, np.where(y11_pb == 1, 0.0, -1.0),
        pb11_sub.obs["patient_id"].astype(str).values, pb11_sub.layers["raw_counts"].sum(axis=1), btk_pb, pi3k_pb, g2m_pb, s_pb, egr_pb
    )

    # 6. GSE152469 (100% BLIND External Clinical Ibrutinib CITE-seq: balanced 1,000 CLL cells/timepoint = 3,000 cells)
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
    map152 = resolve_ensembl_ids(ad152_s.var_names.tolist(), None, tok_dict, med_dict, name2ens, ens_map)
    seqs152 = tokenize_rank_value(ad152_s.layers["counts"], [x[0] for x in map152], [x[1] for x in map152], [x[2] for x in map152], max_len=max_len)
    btk152, pi3k152, g2m152, s152, egr152 = compute_branch_targets(ad152_s)
    y152 = (ad152_s.obs["timepoint_group"].values == "M0_PreBTKi").astype(np.float32)
    datasets["GSE152469_CITEseq"] = pack(
        "GSE152469_CITEseq", "Blind_External_CITEseq", seqs152, y152, y152,
        ad152_s.obs["patient_id"].astype(str).values, ad152_s.obs["total_counts"].values, btk152, pi3k152, g2m152, s152, egr152,
        extra_obs=ad152_s.obs.copy()
    )

    # 7. GSE10846 (100% BLIND External Cross-Disease DLBCL: ABC=167 vs GCB=183)
    ad108 = ad.read_h5ad(PROC_DIR / "GSE10846_dlbcl_abc_gcb.h5ad")
    ad108_s = ad108[ad108.obs["is_abc_vs_gcb"].values].copy()
    map108 = resolve_ensembl_ids(ad108_s.var_names.tolist(), None, tok_dict, med_dict, name2ens, ens_map)
    seqs108 = tokenize_rank_value(ad108_s.layers["linear"], [x[0] for x in map108], [x[1] for x in map108], [x[2] for x in map108], max_len=max_len)
    btk108, pi3k108, g2m108, s108, egr108 = compute_branch_targets(ad108_s)
    y108 = ad108_s.obs["is_abc"].values.astype(np.float32)
    datasets["GSE10846_DLBCL"] = pack(
        "GSE10846_DLBCL", "Blind_CrossDisease_DLBCL", seqs108, y108, y108,
        ad108_s.obs_names.astype(str).values, ad108_s.layers["linear"].sum(axis=1), btk108, pi3k108, g2m108, s108, egr108,
        extra_obs=ad108_s.obs.copy()
    )

    for k, d in datasets.items():
        print(f"  {k:18s}: n={len(d['seqs']):4d}, med_len={np.median(d['seq_lens']):6.0f}, pos_rate={d['y_bin'].mean():.2f}, n_pts={len(np.unique(d['patient_id']))}")
    return datasets


# ==================== MODEL: DECONFOUNDED GENEFORMER-V2 LoRA ====================
class GradReverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None


def grad_reverse(x, lambd=1.0):
    return GradReverseFn.apply(x, lambd)


class DeconfoundedGeneformerLoRA(nn.Module):
    def __init__(self, base_dir: Path, n_domains: int, lora_r=8, lora_alpha=16, lora_dropout=0.1,
                 target_layers=(4, 5, 6, 7, 8, 9, 10, 11), bottleneck_dim=128):
        super().__init__()
        backbone = BertModel.from_pretrained(str(base_dir), torch_dtype=torch.bfloat16, attn_implementation="sdpa")
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=["query", "key", "value", "dense"],
            layers_to_transform=list(target_layers),
            layers_pattern="layer",
            bias="none",
        )
        self.backbone = get_peft_model(backbone, lora_cfg)
        self.backbone.gradient_checkpointing_enable()
        hidden = backbone.config.hidden_size  # 768

        # Keep heads in fp32 for rock-solid ranking/deconfounding stability
        self.proj = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Dropout(0.15),
            nn.Linear(hidden, bottleneck_dim),
            nn.GELU(),
            nn.LayerNorm(bottleneck_dim),
        )
        self.bcr_head = nn.Linear(bottleneck_dim, 1)
        self.branch_head = nn.Linear(bottleneck_dim, 2)  # [BTK/NFkB, PI3K/AKT]

        # Adversarial deconfounding heads (receive GRL-reversed z_path)
        self.adv_cont = nn.Sequential(
            nn.Linear(bottleneck_dim, 64),
            nn.GELU(),
            nn.Linear(64, 5),  # [log_umi, seq_len, g2m, s_score, egress]
        )
        self.adv_dom = nn.Sequential(
            nn.Linear(bottleneck_dim, 64),
            nn.GELU(),
            nn.Linear(64, max(n_domains, 2)),
        )

    def encode_l11_mean(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, gene_mask: torch.Tensor):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = self.backbone(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        h_l11 = out.hidden_states[-2].float()  # penultimate layer (L11 Mean!)
        denom = gene_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        pooled = (h_l11 * gene_mask.unsqueeze(-1)).sum(dim=1) / denom
        return pooled

    def forward(self, input_ids, attention_mask, gene_mask, grl_lambda=1.0):
        pooled = self.encode_l11_mean(input_ids, attention_mask, gene_mask)
        z = self.proj(pooled)
        bcr_score = self.bcr_head(z).squeeze(-1)
        branch_pred = self.branch_head(z)
        z_rev = grad_reverse(z, grl_lambda)
        conf_pred = self.adv_cont(z_rev)
        dom_logits = self.adv_dom(z_rev)
        return bcr_score, branch_pred, conf_pred, dom_logits, z


def subsample_seq(seq: np.ndarray, rng: np.random.Generator, min_frac=0.30, max_frac=0.65, min_keep=180, max_keep=650):
    """Randomly subsample gene tokens (preserving [CLS], [EOS], and relative rank order) to enforce UMI/length invariance."""
    genes = seq[1:-1]
    n = len(genes)
    if n <= min_keep:
        return seq
    target_n = int(rng.uniform(min_frac, max_frac) * n)
    target_n = max(min_keep, min(target_n, max_keep, n - 1))
    keep_idx = np.sort(rng.choice(n, size=target_n, replace=False))
    out = np.empty(target_n + 2, dtype=np.int32)
    out[0] = seq[0]
    out[1:-1] = genes[keep_idx]
    out[-1] = seq[-1]
    return out


def collate_seqs(seqs, pad_id=0):
    max_l = max(len(s) for s in seqs)
    B = len(seqs)
    inp = torch.full((B, max_l), pad_id, dtype=torch.long, device=DEVICE)
    attn = torch.zeros((B, max_l), dtype=torch.long, device=DEVICE)
    gmask = torch.zeros((B, max_l), dtype=torch.float32, device=DEVICE)
    for i, s in enumerate(seqs):
        L = len(s)
        inp[i, :L] = torch.from_numpy(s.astype(np.int64))
        attn[i, :L] = 1
        if L > 2:
            gmask[i, 1:L-1] = 1.0
        else:
            gmask[i, 0] = 1.0
    return inp, attn, gmask


def squared_pearson_penalty(score: torch.Tensor, conf_mat: torch.Tensor):
    """Differentiable sum of squared Pearson correlations between bcr_score and continuous confounders."""
    s = score - score.mean()
    s_norm = torch.sqrt((s ** 2).sum() + 1e-6)
    pen = 0.0
    for c_idx in range(conf_mat.shape[1]):
        c = conf_mat[:, c_idx]
        c = c - c.mean()
        c_norm = torch.sqrt((c ** 2).sum() + 1e-6)
        if c_norm > 1e-3:
            r = (s * c).sum() / (s_norm * c_norm)
            pen = pen + r ** 2
    return pen / conf_mat.shape[1]


def within_patient_pairwise_loss(scores: torch.Tensor, y_bin: torch.Tensor, pat_ids: np.ndarray, tau=1.0):
    """Pairwise logistic ranking loss strictly between Active (1) and Inactive (0) samples of the SAME patient."""
    losses = []
    for pid in np.unique(pat_ids):
        pos = np.where((pat_ids == pid) & (y_bin.detach().cpu().numpy() > 0.5))[0]
        neg = np.where((pat_ids == pid) & (y_bin.detach().cpu().numpy() < 0.5))[0]
        if len(pos) > 0 and len(neg) > 0:
            # All pairs (subsampled if huge)
            sp_t = scores[pos].unsqueeze(1)
            sn_t = scores[neg].unsqueeze(0)
            diff = (sp_t - sn_t) / tau
            losses.append(F.softplus(-diff).mean())
    if not losses:
        return torch.tensor(0.0, device=scores.device)
    return torch.stack(losses).mean()


def residualize_umi(scores: np.ndarray, total_counts: np.ndarray) -> np.ndarray:
    log_u = np.log1p(np.maximum(total_counts.astype(float), 0.0))
    X = np.column_stack([np.ones_like(log_u), log_u])
    beta, _, _, _ = np.linalg.lstsq(X, scores.astype(float), rcond=None)
    return scores - X @ beta


@torch.no_grad()
def predict_dataset(model, ds, batch_size=32, dropout_rate=0.0, seed=42):
    model.eval()
    seqs = ds["seqs"]
    if dropout_rate > 0.0:
        rng = np.random.default_rng(seed)
        sub_seqs = []
        for s in seqs:
            genes = s[1:-1]
            keep_n = max(20, int(round(len(genes) * (1.0 - dropout_rate))))
            if keep_n < len(genes):
                idx = np.sort(rng.choice(len(genes), size=keep_n, replace=False))
                ns = np.empty(keep_n + 2, dtype=np.int32)
                ns[0] = s[0]; ns[1:-1] = genes[idx]; ns[-1] = s[-1]
                sub_seqs.append(ns)
            else:
                sub_seqs.append(s)
        seqs = sub_seqs

    n = len(seqs)
    scores = np.zeros(n, dtype=np.float32)
    branches = np.zeros((n, 2), dtype=np.float32)
    order = np.argsort([len(s) for s in seqs])
    for st in range(0, n, batch_size):
        ix = order[st:st + batch_size]
        inp, attn, gmask = collate_seqs([seqs[j] for j in ix])
        sc_o, br_o, _, _, _ = model(inp, attn, gmask, grl_lambda=0.0)
        scores[ix] = sc_o.cpu().numpy()
        branches[ix] = br_o.cpu().numpy()
    return scores, branches


def evaluate_predictions(scores, branches, ds, exp_name: str, backbone_tag: str):
    y = ds["y_bin"]
    pats = ds["patient_id"]
    name = ds["name"]

    row = {
        "backbone": backbone_tag,
        "experiment": exp_name,
        "eval_dataset": name,
        "n_eval": len(y),
        "auroc": np.nan,
        "auprc": np.nan,
        "auroc_umi_resid": np.nan,
        "spearman_UMI": np.nan,
        "spearman_seqlen": np.nan,
        "spearman_G2M": np.nan,
        "spearman_CXCR4_CD5": np.nan,
        "patient_batch_R2": np.nan,
        "patient_dir_consistency": np.nan,
        "extra_metric": "",
    }

    if name == "GSE152469_CITEseq":
        obs = ds["extra_obs"]
        tp = obs["timepoint_group"].values
        m_m03 = np.isin(tp, ["M0_PreBTKi", "M3_SteadyBTKi"])
        y_m03 = (tp[m_m03] == "M0_PreBTKi").astype(int)
        s_m03 = scores[m_m03]
        row["auroc"] = float(roc_auc_score(y_m03, s_m03))
        row["auprc"] = float(average_precision_score(y_m03, s_m03))
        s_m03_r = residualize_umi(s_m03, ds["total_counts"][m_m03])
        row["auroc_umi_resid"] = float(roc_auc_score(y_m03, s_m03_r))
        row["spearman_UMI"] = float(stats.spearmanr(scores, ds["total_counts"]).statistic)
        row["spearman_seqlen"] = float(stats.spearmanr(scores, ds["seq_lens"]).statistic)
        row["spearman_G2M"] = float(stats.spearmanr(scores, ds["g2m"]).statistic)
        row["spearman_CXCR4_CD5"] = float(stats.spearmanr(scores, ds["egress"]).statistic)
        # CITE-seq protein ground truth correlation (ADT_CD69) & M0/M3/M27 trajectory!
        adt_cd69 = np.log1p(obs["adt_CD69"].values)
        r_cd69 = float(stats.spearmanr(scores, adt_cd69).statistic)
        m0_mean = float(scores[tp == "M0_PreBTKi"].mean())
        m3_mean = float(scores[tp == "M3_SteadyBTKi"].mean())
        m27_mean = float(scores[tp == "M27_RelapseBTKi"].mean())
        m_m27_3 = np.isin(tp, ["M27_RelapseBTKi", "M3_SteadyBTKi"])
        auc_rebound = float(roc_auc_score((tp[m_m27_3] == "M27_RelapseBTKi").astype(int), scores[m_m27_3]))
        row["extra_metric"] = f"r_ADT_CD69={r_cd69:+.3f}|Rebound_M27vsM3_AUC={auc_rebound:.3f}|M0={m0_mean:+.2f},M3={m3_mean:+.2f},M27={m27_mean:+.2f}"
        return row

    if len(np.unique(y)) >= 2:
        row["auroc"] = float(roc_auc_score(y, scores))
        row["auprc"] = float(average_precision_score(y, scores))

    if name in ("GSE111014_sc",):
        s_r = residualize_umi(scores, ds["total_counts"])
        row["auroc_umi_resid"] = float(roc_auc_score(y, s_r))
        row["spearman_UMI"] = float(stats.spearmanr(scores, ds["total_counts"]).statistic)
        row["spearman_seqlen"] = float(stats.spearmanr(scores, ds["seq_lens"]).statistic)
        row["spearman_G2M"] = float(stats.spearmanr(scores, ds["g2m"]).statistic)
        row["spearman_CXCR4_CD5"] = float(stats.spearmanr(scores, ds["egress"]).statistic)
        grand = scores.mean()
        ss_tot = np.sum((scores - grand) ** 2) + 1e-12
        ss_bet = sum(((pats == pid).sum() * (scores[pats == pid].mean() - grand) ** 2) for pid in np.unique(pats))
        row["patient_batch_R2"] = float(ss_bet / ss_tot)

    paired = []
    for pid in np.unique(pats):
        m1 = (pats == pid) & (y == 1)
        m0 = (pats == pid) & (y == 0)
        if m1.any() and m0.any():
            paired.append(float(scores[m1].mean() > scores[m0].mean()))
    if paired:
        row["patient_dir_consistency"] = float(np.mean(paired))

    # Branch decoupling diagnostic
    if len(np.unique(y)) >= 2:
        auc_btk = float(roc_auc_score(y, branches[:, 0]))
        auc_pi3k = float(roc_auc_score(y, branches[:, 1]))
        row["extra_metric"] = f"BTK_NFkB_AUC={auc_btk:.3f}|PI3K_AKT_AUC={auc_pi3k:.3f}"
    return row


def build_training_pool(datasets, train_specs):
    """
    Combine specified (dataset_name, optional_index_mask) tuples with balanced anchor sampling weights
    so Bulk anchors (~32-88 samples) aren't drowned out by 3,000+ single cells!
    """
    all_seqs, all_y, all_yord, all_pats, all_conf, all_branch, all_dom, all_weights = [], [], [], [], [], [], [], []
    dom_map = {}
    for spec in train_specs:
        ds_name, mask = spec if isinstance(spec, tuple) else (spec, None)
        ds = datasets[ds_name]
        idx = np.arange(len(ds["seqs"])) if mask is None else np.where(mask)[0]
        # Balance weight inversely proportional to sqrt(n_cohort) so every causal anchor contributes equally
        w_cohort = 1.0 / math.sqrt(max(len(idx), 1))
        for i in idx:
            pat = ds["patient_id"][i]
            if pat not in dom_map:
                dom_map[pat] = len(dom_map)
            all_seqs.append(ds["seqs"][i])
            all_y.append(ds["y_bin"][i])
            all_yord.append(ds["y_ord"][i])
            all_pats.append(pat)
            all_conf.append(ds["conf_mat"][i])
            all_branch.append(ds["branch_targets"][i])
            all_dom.append(dom_map[pat])
            all_weights.append(w_cohort)

    w_arr = np.array(all_weights, dtype=np.float64)
    w_arr /= w_arr.sum()
    return {
        "seqs": all_seqs,
        "y_bin": np.array(all_y, dtype=np.float32),
        "y_ord": np.array(all_yord, dtype=np.float32),
        "patient_id": np.array(all_pats, dtype=str),
        "conf_mat": np.array(all_conf, dtype=np.float32),
        "branch_targets": np.array(all_branch, dtype=np.float32),
        "dom_id": np.array(all_dom, dtype=np.int64),
        "sample_probs": w_arr,
        "n_domains": len(dom_map),
    }


def train_geneformer_lora(pool, use_deconf=True, n_steps=160, batch_size=24, lr=3e-4, seed=42):
    """Train Deconfounded Geneformer-V2-104M LoRA on RTX 5090 (bf16)."""
    set_seed(seed)
    rng = np.random.default_rng(seed)
    model = DeconfoundedGeneformerLoRA(GF_DIR, n_domains=pool["n_domains"]).to(DEVICE)

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_tot = sum(p.numel() for p in model.parameters())
    if seed == 42:
        print(f"  [Geneformer-V2 LoRA] trainable={n_train/1e6:.2f}M / {n_tot/1e6:.2f}M ({100*n_train/n_tot:.2f}%), deconf={use_deconf}")

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.1)

    # Pre-group indices by patient so every batch includes within-patient Active/Inactive pairs!
    pat_groups = {}
    for i, p in enumerate(pool["patient_id"]):
        pat_groups.setdefault(p, []).append(i)
    pat_list = list(pat_groups.keys())
    pat_weights = np.array([pool["sample_probs"][pat_groups[p]].sum() for p in pat_list], dtype=np.float64)
    pat_weights /= pat_weights.sum()

    model.train()
    t0 = time.time()
    for step in range(1, n_steps + 1):
        # Sample 6-8 patients per batch, taking balanced Active + Inactive examples per patient
        b_idx = []
        chosen_pats = rng.choice(pat_list, size=min(8, len(pat_list)), replace=True, p=pat_weights)
        for p in chosen_pats:
            ixs = np.array(pat_groups[p])
            pos = ixs[pool["y_bin"][ixs] > 0.5]
            neg = ixs[pool["y_bin"][ixs] < 0.5]
            if len(pos) > 0 and len(neg) > 0:
                b_idx.append(int(rng.choice(pos)))
                b_idx.append(int(rng.choice(neg)))
            else:
                b_idx.append(int(rng.choice(ixs)))
        while len(b_idx) < batch_size:
            b_idx.append(int(rng.choice(len(pool["seqs"]), p=pool["sample_probs"])))
        b_idx = np.array(b_idx[:batch_size])

        raw_seqs = [pool["seqs"][i] for i in b_idx]
        # View 1: standard (or slightly subsampled if deconf=True for Bulk->scRNA bridging!)
        if use_deconf:
            seqs_v1 = [subsample_seq(s, rng, 0.55, 0.95, 220, 960) if len(s) > 700 else s for s in raw_seqs]
            seqs_v2 = [subsample_seq(s, rng, 0.28, 0.60, 180, 550) for s in raw_seqs]
        else:
            seqs_v1 = raw_seqs
            seqs_v2 = None

        y_t = torch.from_numpy(pool["y_bin"][b_idx]).to(DEVICE)
        br_t = torch.from_numpy(pool["branch_targets"][b_idx]).to(DEVICE)
        conf_t = torch.from_numpy(pool["conf_mat"][b_idx]).to(DEVICE)
        dom_t = torch.from_numpy(pool["dom_id"][b_idx]).to(DEVICE)
        pats_b = pool["patient_id"][b_idx]

        # Warm up GRL schedule smoothly from 0 -> 1.0
        prog = step / n_steps
        grl_lam = float(2.0 / (1.0 + math.exp(-5.0 * prog)) - 1.0) if use_deconf else 0.0

        inp1, attn1, gm1 = collate_seqs(seqs_v1)
        sc1, br1, cpred1, dlog1, _ = model(inp1, attn1, gm1, grl_lambda=grl_lam)

        # 1. Pathway loss: BCE + within-patient pairwise ranking
        l_bce = F.binary_cross_entropy_with_logits(sc1, y_t)
        l_rank = within_patient_pairwise_loss(sc1, y_t, pats_b, tau=1.0)
        l_path = l_bce + 0.8 * l_rank

        # 2. Branch decoupling loss (Huber)
        l_branch = F.smooth_l1_loss(br1, br_t)

        # 3. Explicit Deconfounding loss (Consistency + Pearson orthogonality + GRL adversary)
        if use_deconf:
            inp2, attn2, gm2 = collate_seqs(seqs_v2)
            sc2, br2, _, _, _ = model(inp2, attn2, gm2, grl_lambda=0.0)
            l_cons = F.mse_loss(sc1, sc2) + 0.5 * F.mse_loss(br1, br2)
            # Recompute dynamic seq_len confounder for v1
            lens_v1 = np.array([len(s) - 2 for s in seqs_v1], dtype=np.float32)
            lens_v1_z = (lens_v1 - lens_v1.mean()) / (lens_v1.std() + 1e-6)
            conf_dyn = conf_t.clone()
            conf_dyn[:, 1] = torch.from_numpy(lens_v1_z).to(DEVICE)

            l_orth = squared_pearson_penalty(sc1, conf_dyn)
            l_adv_c = F.mse_loss(cpred1, conf_dyn)
            l_adv_d = F.cross_entropy(dlog1, dom_t)
            loss = l_path + 0.25 * l_branch + 0.60 * l_cons + 1.20 * l_orth + 0.20 * (l_adv_c + 0.3 * l_adv_d)
        else:
            loss = l_path + 0.25 * l_branch

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        sched.step()

        if step in (40, 80, 120, n_steps):
            print(f"    step {step:3d}/{n_steps} | loss={loss.item():.4f} (path={l_path.item():.3f}, br={l_branch.item():.3f}) [{time.time()-t0:.1f}s]")
    return model


def main():
    print(f"=== Phase 2 Geneformer-V2-104M Deconfounded Multi-Anchor LoRA (Device: {DEVICE}) ===")
    tok_dict, med_dict, name2ens, ens_map = load_geneformer_dicts()
    datasets = load_all_cll_datasets(tok_dict, med_dict, name2ens, ens_map, max_len=1024)

    results = []
    dropout_rows = []
    tag = "GeneformerV2_104M_LoRA"

    # ==================== EXP 1: LOCO-1 (BLIND CLINICAL BTKi TEST!) ====================
    print("\n>>> [EXP 1] LOCO-1: Train Bulk/Microarray (InVitro + GSE21029) -> 100% BLIND Test on Clinical BTKi (GSE111014 + GSE152469 CITE-seq) & DLBCL")
    pool_loco1 = build_training_pool(datasets, ["GSE39411", "GSE130385", "GSE52774", "GSE21029"])
    m_loco1 = train_geneformer_lora(pool_loco1, use_deconf=True, n_steps=150, batch_size=24, lr=3e-4, seed=42)
    for ev in ["GSE111014_sc", "GSE111014_pb", "GSE152469_CITEseq", "GSE10846_DLBCL"]:
        sc_o, br_o = predict_dataset(m_loco1, datasets[ev])
        results.append(evaluate_predictions(sc_o, br_o, datasets[ev], "LOCO1_BlindClinicalBTKi_FullDeconf", tag))
    del m_loco1; torch.cuda.empty_cache()

    # ==================== EXP 2: LOCO-2 (BLIND MICROENVIRONMENT LN/PB TEST!) ====================
    print("\n>>> [EXP 2] LOCO-2: Train InVitro + GSE111014 -> 100% BLIND Test on GSE21029 (LN vs PB) & GSE152469 & DLBCL")
    pool_loco2 = build_training_pool(datasets, ["GSE39411", "GSE130385", "GSE52774", "GSE111014_sc"])
    m_loco2 = train_geneformer_lora(pool_loco2, use_deconf=True, n_steps=160, batch_size=24, lr=3e-4, seed=42)
    for ev in ["GSE21029", "GSE152469_CITEseq", "GSE10846_DLBCL"]:
        sc_o, br_o = predict_dataset(m_loco2, datasets[ev])
        results.append(evaluate_predictions(sc_o, br_o, datasets[ev], "LOCO2_BlindMicroenvLNPB_FullDeconf", tag))
    del m_loco2; torch.cuda.empty_cache()

    # ==================== EXP 3: LOCO-3 (BLIND IN-VITRO STIMULATION TEST!) ====================
    print("\n>>> [EXP 3] LOCO-3: Train GSE21029 + GSE111014 -> 100% BLIND Test on InVitro anti-IgM (GSE39411, GSE130385, GSE52774)")
    pool_loco3 = build_training_pool(datasets, ["GSE21029", "GSE111014_sc"])
    m_loco3 = train_geneformer_lora(pool_loco3, use_deconf=True, n_steps=150, batch_size=24, lr=3e-4, seed=42)
    for ev in ["GSE39411", "GSE130385", "GSE52774"]:
        sc_o, br_o = predict_dataset(m_loco3, datasets[ev])
        results.append(evaluate_predictions(sc_o, br_o, datasets[ev], "LOCO3_BlindInVitroStim_FullDeconf", tag))
    del m_loco3; torch.cuda.empty_cache()

    # ==================== EXP 4: JOINT MULTI-ANCHOR PATIENT-ISOLATED LOPO + ABLATION ====================
    print("\n>>> [EXP 4] Joint Multi-Anchor Patient-Isolated LOPO on GSE111014: Full Deconf LoRA vs No-Deconf Ablation")
    ds11 = datasets["GSE111014_sc"]
    uniq_pats = sorted(np.unique(ds11["patient_id"]))

    for abl_name, use_dc in [("JointLOPO_FullDeconf", True), ("JointLOPO_Ablation_NoDeconf", False)]:
        oof_sc = np.zeros(len(ds11["y_bin"]), dtype=np.float32)
        oof_br = np.zeros((len(ds11["y_bin"]), 2), dtype=np.float32)
        oof_drop = {dr: np.zeros(len(ds11["y_bin"]), dtype=np.float32) for dr in [0.3, 0.5, 0.7]}

        for fi, hold_pat in enumerate(uniq_pats):
            print(f"  [{abl_name}] LOPO Fold {fi+1}/4: holding out {hold_pat}")
            tr_mask = ds11["patient_id"] != hold_pat
            te_mask = ds11["patient_id"] == hold_pat
            pool_f = build_training_pool(datasets, ["GSE39411", "GSE130385", "GSE52774", "GSE21029", ("GSE111014_sc", tr_mask)])
            m_f = train_geneformer_lora(pool_f, use_deconf=use_dc, n_steps=150, batch_size=24, lr=3e-4, seed=42 + fi)
            # Slice test patient dict cleanly
            ds_te = {k: (v[te_mask] if isinstance(v, np.ndarray) else ([v[j] for j in np.where(te_mask)[0]] if k == "seqs" else v))
                     for k, v in ds11.items()}
            sc_te, br_te = predict_dataset(m_f, ds_te)
            oof_sc[te_mask] = sc_te
            oof_br[te_mask] = br_te
            # High-dropout stress test on held-out patient
            for dr in [0.3, 0.5, 0.7]:
                sc_d, _ = predict_dataset(m_f, ds_te, dropout_rate=dr, seed=100 + fi)
                oof_drop[dr][te_mask] = sc_d
            del m_f; torch.cuda.empty_cache()

        results.append(evaluate_predictions(oof_sc, oof_br, ds11, abl_name, tag))
        # Record dropout stress metrics
        for dr_lbl, sc_arr in [(0.0, oof_sc), (0.3, oof_drop[0.3]), (0.5, oof_drop[0.5]), (0.7, oof_drop[0.7])]:
            s_r = residualize_umi(sc_arr, ds11["total_counts"])
            dropout_rows.append({
                "backbone": tag, "model_variant": abl_name, "dropout_rate": dr_lbl,
                "auroc_raw": float(roc_auc_score(ds11["y_bin"], sc_arr)),
                "auroc_umi_resid": float(roc_auc_score(ds11["y_bin"], s_r)),
                "spearman_UMI": float(stats.spearmanr(sc_arr, ds11["total_counts"]).statistic),
            })

    # ==================== EXP 5: FINAL JOINT PRODUCTION CHECKPOINT -> BLIND EXTERNAL TESTS ====================
    print("\n>>> [EXP 5] Final Production Joint Multi-Anchor Deconfounded LoRA -> Blind GSE152469 CITE-seq & GSE10846 DLBCL")
    pool_all = build_training_pool(datasets, ["GSE39411", "GSE130385", "GSE52774", "GSE21029", "GSE111014_sc"])
    m_prod = train_geneformer_lora(pool_all, use_deconf=True, n_steps=180, batch_size=24, lr=3e-4, seed=42)
    m_prod.backbone.save_pretrained(str(CKPT_DIR / "lora_adapter"))
    torch.save({
        "proj": m_prod.proj.state_dict(),
        "bcr_head": m_prod.bcr_head.state_dict(),
        "branch_head": m_prod.branch_head.state_dict(),
    }, CKPT_DIR / "task_heads.pt")

    for ev in ["GSE152469_CITEseq", "GSE10846_DLBCL"]:
        sc_o, br_o = predict_dataset(m_prod, datasets[ev])
        results.append(evaluate_predictions(sc_o, br_o, datasets[ev], "JointProd_BlindExternal_FullDeconf", tag))
        # Save cell/sample-level predictions for plotting!
        df_pred = pd.DataFrame({"bcr_score": sc_o, "btk_nfkb": br_o[:, 0], "pi3k_akt": br_o[:, 1], "y_bin": datasets[ev]["y_bin"]})
        if datasets[ev]["extra_obs"] is not None:
            for c in ["timepoint_group", "adt_CD69", "total_counts", "dlbcl_subtype", "os_status", "os_years"]:
                if c in datasets[ev]["extra_obs"].columns:
                    df_pred[c] = datasets[ev]["extra_obs"][c].values
        df_pred.to_csv(OUT_TAB / f"geneformer_v2_prod_preds_{ev}.tsv", sep="\t", index=False)

    res_df = pd.DataFrame(results)
    drop_df = pd.DataFrame(dropout_rows)
    res_df.to_csv(OUT_TAB / "geneformer_v2_phase2_loco_and_ablation.tsv", sep="\t", index=False)
    drop_df.to_csv(OUT_TAB / "geneformer_v2_phase2_dropout_stress.tsv", sep="\t", index=False)

    print("\n================ PHASE 2 GENEFORMER-V2-104M SUMMARY ================")
    print(res_df[["experiment", "eval_dataset", "auroc", "auroc_umi_resid", "spearman_UMI", "spearman_G2M", "patient_dir_consistency", "extra_metric"]].to_string(index=False))
    print("\n================ HIGH-DROPOUT STRESS TEST ================")
    print(drop_df.to_string(index=False))
    print(f"\nSaved production LoRA adapter to: {CKPT_DIR}")


if __name__ == "__main__":
    main()
