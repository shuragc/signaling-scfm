"""
Phase 2: Deconfounded Multi-Anchor LoRA Fine-Tuning for scGPT_human (33M, CLL BCR Signaling)
Runs natively in PyTorch on RTX 5090 (bf16 + native SDPA, ZERO flash-attn dependency):
  - Architecture:
      * Frozen scGPT_human (12L x 8H, d=512) + Pure-PyTorch LoRA (r=8, alpha=16, QKV + OutProj) on Layers 5..10
        (directly guided by Phase 1 Layer Profile peak at L5/L7-L9!)
      * L12 Mean gene-token pooling (L2-normalized) + 128d bottleneck z_path
      * Main BCR Head + 2-Branch Decoupling Head (BTK/NFkB vs PI3K/AKT)
      * Explicit Deconfounding: random gene-subsampling + re-binning Siamese consistency, squared Pearson
        orthogonality against [log1p(UMI), seq_len, G2M, S, CXCR4-CD5], and GRL patient/confounder adversary
  - Identical Zero-Leakage 5-Experiment Suite as Geneformer-V2:
      1) LOCO-1 (Train Bulk/Microarray ONLY -> 100% BLIND test on GSE111014 scRNA/pb + GSE152469 CITE-seq + GSE10846 DLBCL)
      2) LOCO-2 (Train InVitro + GSE111014 -> 100% BLIND test on GSE21029 + GSE152469 + GSE10846)
      3) LOCO-3 (Train GSE21029 + GSE111014 -> 100% BLIND test on GSE39411 + GSE130385 + GSE52774)
      4) Joint Multi-Anchor Patient-Isolated LOPO on GSE111014 + Deconfounding Ablation (Full vs NoDeconf) + Dropout Stress
      5) Production LoRA Checkpoint -> Blind GSE152469 CITE-seq & GSE10846 DLBCL
"""
import os
import json
import math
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
from safetensors.torch import load_file as load_safetensors
from sklearn.metrics import roc_auc_score, average_precision_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = PROJECT_ROOT / "data" / "processed"
SCGPT_DIR = Path(os.environ.get("SIGNALING_SCFM_SCGPT_DIR", str(Path.home() / "models" / "scfm" / "scGPT_human")))

OUT_DIR = PROJECT_ROOT / "results" / "phase2_cll_lora"
OUT_TAB = OUT_DIR / "tables"
CKPT_DIR = PROJECT_ROOT / "checkpoints" / "phase2_cll_lora" / "scgpt_human"
for p in [OUT_TAB, CKPT_DIR]:
    p.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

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


# ==================== PURE-PYTORCH scGPT WITH NATIVE SDPA + LoRA ====================
class LoRASDPASelfAttention(nn.Module):
    """Drop-in replacement for nn.MultiheadAttention supporting exact weight copy + optional LoRA + native SDPA."""

    def __init__(self, embed_dim: int, num_heads: int, use_lora: bool = False, lora_r: int = 8, lora_alpha: int = 16, lora_dropout: float = 0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.in_proj_weight = nn.Parameter(torch.empty(3 * embed_dim, embed_dim), requires_grad=False)
        self.in_proj_bias = nn.Parameter(torch.empty(3 * embed_dim), requires_grad=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        for p in self.out_proj.parameters():
            p.requires_grad = False

        self.use_lora = use_lora
        if use_lora:
            self.scale = lora_alpha / float(lora_r)
            self.lora_drop = nn.Dropout(lora_dropout)
            self.lora_qkv_A = nn.Linear(embed_dim, lora_r, bias=False)
            self.lora_qkv_B = nn.Linear(lora_r, 3 * embed_dim, bias=False)
            self.lora_out_A = nn.Linear(embed_dim, lora_r, bias=False)
            self.lora_out_B = nn.Linear(lora_r, embed_dim, bias=False)
            nn.init.kaiming_uniform_(self.lora_qkv_A.weight, a=math.sqrt(5))
            nn.init.zeros_(self.lora_qkv_B.weight)
            nn.init.kaiming_uniform_(self.lora_out_A.weight, a=math.sqrt(5))
            nn.init.zeros_(self.lora_out_B.weight)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor = None):
        B, L, D = x.shape
        qkv = F.linear(x, self.in_proj_weight, self.in_proj_bias)
        if self.use_lora:
            qkv = qkv + self.scale * self.lora_qkv_B(self.lora_qkv_A(self.lora_drop(x)))
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

        attn_mask = None
        if key_padding_mask is not None:
            # key_padding_mask: True = PAD -> convert to float additive mask (B, 1, 1, L)
            attn_mask = torch.zeros((B, 1, 1, L), dtype=q.dtype, device=q.device)
            attn_mask.masked_fill_(key_padding_mask.unsqueeze(1).unsqueeze(2), float("-inf"))

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).contiguous().view(B, L, D)
        proj = F.linear(out, self.out_proj.weight, self.out_proj.bias)
        if self.use_lora:
            proj = proj + self.scale * self.lora_out_B(self.lora_out_A(self.lora_drop(out)))
        return proj


class ScGPTLoRALayer(nn.Module):
    def __init__(self, embsize=512, nhead=8, d_hid=512, use_lora=False, lora_r=8, lora_alpha=16, lora_dropout=0.1):
        super().__init__()
        self.self_attn = LoRASDPASelfAttention(embsize, nhead, use_lora=use_lora, lora_r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout)
        self.linear1 = nn.Linear(embsize, d_hid)
        self.linear2 = nn.Linear(d_hid, embsize)
        self.norm1 = nn.LayerNorm(embsize)
        self.norm2 = nn.LayerNorm(embsize)
        for m in [self.linear1, self.linear2, self.norm1, self.norm2]:
            for p in m.parameters():
                p.requires_grad = False

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor = None):
        attn_out = self.self_attn(x, key_padding_mask=key_padding_mask)
        x = self.norm1(x + attn_out)
        ff = self.linear2(F.relu(self.linear1(x)))
        x = self.norm2(x + ff)
        return x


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


class DeconfoundedScGPTLoRA(nn.Module):
    def __init__(self, scgpt_sd: dict, cfg: dict, pad_id: int, n_domains: int,
                 lora_layers=(5, 6, 7, 8, 9, 10), lora_r=8, lora_alpha=16, lora_dropout=0.1, bottleneck_dim=128):
        super().__init__()
        embsize = cfg["embsize"]
        d_hid = cfg["d_hid"]
        nlayers = cfg["nlayers"]
        nhead = cfg["nhead"]
        self.pad_id = pad_id

        self.gene_encoder = nn.ModuleDict({
            "embedding": nn.Embedding(cfg["vocab_size"], embsize, padding_idx=pad_id),
            "enc_norm": nn.LayerNorm(embsize),
        })
        self.value_encoder = nn.ModuleDict({
            "linear1": nn.Linear(1, embsize),
            "linear2": nn.Linear(embsize, embsize),
            "norm": nn.LayerNorm(embsize),
        })
        for m in [self.gene_encoder, self.value_encoder]:
            for p in m.parameters():
                p.requires_grad = False

        self.layers = nn.ModuleList([
            ScGPTLoRALayer(embsize, nhead, d_hid, use_lora=(i in lora_layers), lora_r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout)
            for i in range(nlayers)
        ])

        # Load frozen pretrained weights cleanly
        enc_map = {}
        for k, v in scgpt_sd.items():
            if k.startswith(("gene_encoder.", "value_encoder.")):
                enc_map[k] = v
            elif k.startswith("transformer.layers."):
                enc_map[k.replace("transformer.layers.", "layers.")] = v
        missing, unexpected = self.load_state_dict(enc_map, strict=False)
        # Only LoRA & downstream heads should be missing!
        bad_missing = [k for k in missing if not any(t in k for t in ("lora_", "proj.", "bcr_head.", "branch_head.", "adv_"))]
        assert len(bad_missing) == 0, f"Unexpected missing scGPT weights: {bad_missing}"

        self.proj = nn.Sequential(
            nn.LayerNorm(embsize),
            nn.Dropout(0.15),
            nn.Linear(embsize, bottleneck_dim),
            nn.GELU(),
            nn.LayerNorm(bottleneck_dim),
        )
        self.bcr_head = nn.Linear(bottleneck_dim, 1)
        self.branch_head = nn.Linear(bottleneck_dim, 2)
        self.adv_cont = nn.Sequential(nn.Linear(bottleneck_dim, 64), nn.GELU(), nn.Linear(64, 5))
        self.adv_dom = nn.Sequential(nn.Linear(bottleneck_dim, 64), nn.GELU(), nn.Linear(64, max(n_domains, 2)))

    def encode_mean(self, input_ids: torch.Tensor, values: torch.Tensor, pad_mask: torch.Tensor):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            g_emb = self.gene_encoder["enc_norm"](self.gene_encoder["embedding"](input_ids))
            v_emb = self.value_encoder["linear1"](values.unsqueeze(-1))
            v_emb = F.leaky_relu(v_emb)
            v_emb = self.value_encoder["norm"](self.value_encoder["linear2"](v_emb))
            x = g_emb + v_emb
            for layer in self.layers:
                x = layer(x, key_padding_mask=pad_mask)
        h = x.float()
        valid = (~pad_mask).float()
        valid[:, 0] = 0.0  # exclude <cls>
        denom = valid.sum(dim=1, keepdim=True).clamp(min=1.0)
        pooled = (h * valid.unsqueeze(-1)).sum(dim=1) / denom
        return F.normalize(pooled, p=2, dim=-1)

    def forward(self, input_ids, values, pad_mask, grl_lambda=1.0):
        pooled = self.encode_mean(input_ids, values, pad_mask)
        z = self.proj(pooled)
        bcr_score = self.bcr_head(z).squeeze(-1)
        branch_pred = self.branch_head(z)
        z_rev = grad_reverse(z, grl_lambda)
        conf_pred = self.adv_cont(z_rev)
        dom_logits = self.adv_dom(z_rev)
        return bcr_score, branch_pred, conf_pred, dom_logits, z


# ==================== TOKENIZATION & DATA LOADING ====================
def bin_expression_row(vals: np.ndarray, n_bins: int = 51, rng=None) -> np.ndarray:
    if len(vals) == 0:
        return vals.astype(np.float32)
    edges = np.quantile(vals, np.linspace(0.0, 1.0, n_bins - 1))
    left = np.digitize(vals, edges, right=False)
    right = np.digitize(vals, edges, right=True)
    if rng is None:
        rng = np.random.default_rng(0)
    lo = np.minimum(right, left)
    hi = np.maximum(right, left)
    binned = lo + np.floor(rng.random(len(vals)) * (hi - lo + 1)).astype(np.int64)
    return np.clip(binned, 1, n_bins - 1).astype(np.float32)


def tokenize_scgpt_pathway_blind(X_expr, gene_names, vocab, cls_id, max_genes=1200, seed=42):
    """100% pathway-blind scGPT tokenization -> lists of (token_ids int32, raw_vals float32, binned_vals float32)."""
    rng = np.random.default_rng(seed)
    col_idx, tok_ids = [], []
    seen = set()
    for i, g in enumerate(gene_names):
        if g in vocab:
            tid = int(vocab[g])
            if tid not in seen:
                seen.add(tid)
                col_idx.append(i)
                tok_ids.append(tid)
    col_idx = np.array(col_idx, dtype=np.int64)
    tok_arr = np.array(tok_ids, dtype=np.int32)
    is_sparse = sp.issparse(X_expr)
    X_sub = X_expr[:, col_idx]

    seqs_ids, seqs_raw, seqs_bin = [], [], []
    for i in range(X_sub.shape[0]):
        row = X_sub[i].toarray().ravel() if is_sparse else np.asarray(X_sub[i], dtype=np.float64).ravel()
        nz = np.nonzero(row > 0)[0]
        if len(nz) == 0:
            seqs_ids.append(np.array([cls_id], dtype=np.int32))
            seqs_raw.append(np.array([0.0], dtype=np.float32))
            seqs_bin.append(np.array([0.0], dtype=np.float32))
            continue
        sel = nz[np.argsort(-row[nz])[:max_genes]] if len(nz) > max_genes else nz
        r_vals = row[sel].astype(np.float32)
        b_vals = bin_expression_row(r_vals, n_bins=51, rng=rng)
        ids = np.empty(len(sel) + 1, dtype=np.int32)
        raw_v = np.empty(len(sel) + 1, dtype=np.float32)
        bin_v = np.empty(len(sel) + 1, dtype=np.float32)
        ids[0] = cls_id; raw_v[0] = 0.0; bin_v[0] = 0.0
        ids[1:] = tok_arr[sel]; raw_v[1:] = r_vals; bin_v[1:] = b_vals
        seqs_ids.append(ids); seqs_raw.append(raw_v); seqs_bin.append(bin_v)
    return seqs_ids, seqs_raw, seqs_bin


def compute_branch_targets(adata: ad.AnnData):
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
    g2m = adata.obs["G2M_score"].values.astype(np.float32) if "G2M_score" in adata.obs.columns else score_set(["MKI67", "TOP2A", "CDK1", "CCNB2", "UBE2C", "BIRC5"])
    s_sc = adata.obs["S_score"].values.astype(np.float32) if "S_score" in adata.obs.columns else score_set(["PCNA", "MCM2", "MCM4", "TYMS", "RRM2"])
    egress = adata.obs["cxcr4_cd5_egress_index"].values.astype(np.float32) if "cxcr4_cd5_egress_index" in adata.obs.columns else (score_set(["CXCR4"]) - score_set(["CD5"])).astype(np.float32)
    return btk_s, pi3k_s, g2m, s_sc, egress


def load_all_cll_datasets_scgpt(vocab, cls_id, max_genes=1200):
    print("=== Loading & Tokenizing ALL Phase 2 CLL Anchors for scGPT (100% Pathway-Blind) ===")
    datasets = {}

    def pack(name, context_group, ids, raw_v, bin_v, y_bin, pat_ids, total_counts, btk_t, pi3k_t, g2m, s_sc, egress, extra_obs=None):
        seq_lens = np.array([len(s) - 1 for s in ids], dtype=np.float32)
        log_umi = np.log1p(np.maximum(total_counts.astype(np.float32), 0.0))
        def z(a):
            return ((a - np.nanmean(a)) / (np.nanstd(a) + 1e-6)).astype(np.float32)
        conf_mat = np.column_stack([z(log_umi), z(seq_lens), z(g2m), z(s_sc), z(egress)]).astype(np.float32)
        return {
            "name": name, "context_group": context_group,
            "seqs_ids": ids, "seqs_raw": raw_v, "seqs_bin": bin_v,
            "y_bin": np.asarray(y_bin, dtype=np.float32),
            "patient_id": np.asarray(pat_ids, dtype=str),
            "total_counts": np.asarray(total_counts, dtype=np.float32),
            "seq_lens": seq_lens, "g2m": np.asarray(g2m, dtype=np.float32),
            "s_score": np.asarray(s_sc, dtype=np.float32), "egress": np.asarray(egress, dtype=np.float32),
            "conf_mat": conf_mat, "branch_targets": np.column_stack([btk_t, pi3k_t]).astype(np.float32),
            "extra_obs": extra_obs,
        }

    # 1. GSE21029
    ad21 = ad.read_h5ad(PROC_DIR / "GSE21029_cll_ln_bm_pb.h5ad")
    X21_df = pd.DataFrame(ad21.X, index=ad21.obs_names, columns=ad21.var_names)
    obs21 = ad21.obs.copy()
    obs21["pat_comp"] = obs21["patient_id"].astype(str) + "__" + obs21["compartment"].astype(str)
    X21_col = X21_df.groupby(obs21["pat_comp"]).mean()
    meta21 = obs21.groupby("pat_comp")[["patient_id", "compartment"]].first().loc[X21_col.index]
    m21 = meta21["compartment"].isin(["LN", "PB"]).values
    ad21_sub = ad.AnnData(X=X21_col.loc[m21].values.astype(np.float32), obs=meta21.loc[m21].copy(), var=pd.DataFrame(index=X21_col.columns))
    s_id, s_rw, s_bn = tokenize_scgpt_pathway_blind(ad21_sub.X, ad21_sub.var_names.tolist(), vocab, cls_id, max_genes=max_genes)
    btk, pi3k, g2m, ssc, egr = compute_branch_targets(ad21_sub)
    y21 = (ad21_sub.obs["compartment"].values == "LN").astype(np.float32)
    datasets["GSE21029"] = pack("GSE21029", "InVivo_LN_PB", s_id, s_rw, s_bn, y21,
                                "GSE21029_" + ad21_sub.obs["patient_id"].astype(str).values,
                                ad21_sub.X.sum(axis=1), btk, pi3k, g2m, ssc, egr)

    # 2. GSE39411 (clean CLL n=88)
    ad39 = ad.read_h5ad(PROC_DIR / "GSE39411_cll_antiIgM_microarray.h5ad")
    ad39_c = ad39[ad39.obs["is_clean_cll_stim"].values].copy()
    s_id, s_rw, s_bn = tokenize_scgpt_pathway_blind(ad39_c.X, ad39_c.var_names.tolist(), vocab, cls_id, max_genes=max_genes)
    btk, pi3k, g2m, ssc, egr = compute_branch_targets(ad39_c)
    datasets["GSE39411"] = pack("GSE39411", "InVitro_antiIgM", s_id, s_rw, s_bn, ad39_c.obs["bcr_active"].values,
                                ad39_c.obs["patient_id"].values, ad39_c.layers["linear"].sum(axis=1), btk, pi3k, g2m, ssc, egr, ad39_c.obs.copy())

    # 3. GSE130385 (acute T0 vs 1-12h n=36)
    ad130 = ad.read_h5ad(PROC_DIR / "GSE130385_cll_antiIgM_rnaseq.h5ad")
    ad130_ac = ad130[ad130.obs["hours"].isin([0.0, 1.0, 1.5, 3.5, 6.5, 12.0]).values].copy()
    s_id, s_rw, s_bn = tokenize_scgpt_pathway_blind(ad130_ac.X, ad130_ac.var_names.tolist(), vocab, cls_id, max_genes=max_genes)
    btk, pi3k, g2m, ssc, egr = compute_branch_targets(ad130_ac)
    datasets["GSE130385"] = pack("GSE130385", "InVitro_antiIgM", s_id, s_rw, s_bn, (ad130_ac.obs["hours"].values > 0).astype(np.float32),
                                 ad130_ac.obs["patient_id"].values, ad130_ac.obs["total_counts"].values, btk, pi3k, g2m, ssc, egr, ad130_ac.obs.copy())

    # 4. GSE52774 (shift positive for Agilent log-ratios)
    ad52 = ad.read_h5ad(PROC_DIR / "GSE52774_cll_antiIgM_agilent.h5ad")
    X52_pos = np.maximum(ad52.X - ad52.X.min(axis=1, keepdims=True) + 0.01, 0.0)
    s_id, s_rw, s_bn = tokenize_scgpt_pathway_blind(X52_pos, ad52.var_names.tolist(), vocab, cls_id, max_genes=max_genes)
    btk, pi3k, g2m, ssc, egr = compute_branch_targets(ad52)
    datasets["GSE52774"] = pack("GSE52774", "InVitro_antiIgM", s_id, s_rw, s_bn, ad52.obs["bcr_active"].values,
                                ad52.obs["patient_id"].values, ad52.layers["linear"].sum(axis=1), btk, pi3k, g2m, ssc, egr)

    # 5. GSE111014 (exact same 4,419 balanced isolated CLL cells + pseudobulk)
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
    s_id, s_rw, s_bn = tokenize_scgpt_pathway_blind(cll_bal.X, cll_bal.var_names.tolist(), vocab, cls_id, max_genes=max_genes)
    btk, pi3k, g2m, ssc, egr = compute_branch_targets(cll_bal)
    datasets["GSE111014_sc"] = pack("GSE111014_sc", "Clinical_BTKi", s_id, s_rw, s_bn,
                                    (cll_bal.obs["timepoint_group"].values == "d0_PreBTKi").astype(np.float32),
                                    cll_bal.obs["patient_id"].astype(str).values, cll_bal.obs["total_counts"].values, btk, pi3k, g2m, ssc, egr, cll_bal.obs.copy())

    pb11_sub = pb11[pb11.obs["timepoint_group"].isin(["d0_PreBTKi", "d120plus_SteadyBTKi"]).values].copy()
    s_id, s_rw, s_bn = tokenize_scgpt_pathway_blind(pb11_sub.X, pb11_sub.var_names.tolist(), vocab, cls_id, max_genes=max_genes)
    btk, pi3k, g2m, ssc, egr = compute_branch_targets(pb11_sub)
    datasets["GSE111014_pb"] = pack("GSE111014_pb", "Clinical_BTKi_PB", s_id, s_rw, s_bn,
                                    (pb11_sub.obs["timepoint_group"].values == "d0_PreBTKi").astype(np.float32),
                                    pb11_sub.obs["patient_id"].astype(str).values, pb11_sub.layers["raw_counts"].sum(axis=1), btk, pi3k, g2m, ssc, egr)

    # 6. GSE152469 (100% BLIND External CITE-seq, exact same 3,000 balanced CLL cells!)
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
    s_id, s_rw, s_bn = tokenize_scgpt_pathway_blind(ad152_s.X, ad152_s.var_names.tolist(), vocab, cls_id, max_genes=max_genes)
    btk, pi3k, g2m, ssc, egr = compute_branch_targets(ad152_s)
    datasets["GSE152469_CITEseq"] = pack("GSE152469_CITEseq", "Blind_External_CITEseq", s_id, s_rw, s_bn,
                                         (ad152_s.obs["timepoint_group"].values == "M0_PreBTKi").astype(np.float32),
                                         ad152_s.obs["patient_id"].astype(str).values, ad152_s.obs["total_counts"].values, btk, pi3k, g2m, ssc, egr, ad152_s.obs.copy())

    # 7. GSE10846 (100% BLIND External Cross-Disease DLBCL ABC vs GCB)
    ad108 = ad.read_h5ad(PROC_DIR / "GSE10846_dlbcl_abc_gcb.h5ad")
    ad108_s = ad108[ad108.obs["is_abc_vs_gcb"].values].copy()
    s_id, s_rw, s_bn = tokenize_scgpt_pathway_blind(ad108_s.X, ad108_s.var_names.tolist(), vocab, cls_id, max_genes=max_genes)
    btk, pi3k, g2m, ssc, egr = compute_branch_targets(ad108_s)
    datasets["GSE10846_DLBCL"] = pack("GSE10846_DLBCL", "Blind_CrossDisease_DLBCL", s_id, s_rw, s_bn, ad108_s.obs["is_abc"].values,
                                      ad108_s.obs_names.astype(str).values, ad108_s.layers["linear"].sum(axis=1), btk, pi3k, g2m, ssc, egr, ad108_s.obs.copy())

    for k, d in datasets.items():
        print(f"  {k:18s}: n={len(d['seqs_ids']):4d}, med_len={np.median(d['seq_lens']):6.0f}")
    return datasets


def subsample_scgpt(ids: np.ndarray, raw_v: np.ndarray, rng: np.random.Generator, min_frac=0.28, max_frac=0.60, min_keep=180, max_keep=550):
    n = len(ids) - 1
    if n <= min_keep:
        return ids, bin_expression_row(raw_v[1:], 51, rng=rng) if n > 0 else raw_v
    target_n = max(min_keep, min(int(rng.uniform(min_frac, max_frac) * n), max_keep, n - 1))
    keep = rng.choice(n, size=target_n, replace=False) + 1
    new_ids = np.empty(target_n + 1, dtype=np.int32)
    new_vals = np.empty(target_n + 1, dtype=np.float32)
    new_ids[0] = ids[0]; new_vals[0] = 0.0
    new_ids[1:] = ids[keep]
    new_vals[1:] = bin_expression_row(raw_v[keep], 51, rng=rng)
    return new_ids, new_vals


def collate_scgpt(list_ids, list_vals, pad_id):
    max_l = max(len(s) for s in list_ids)
    B = len(list_ids)
    inp = torch.full((B, max_l), pad_id, dtype=torch.long, device=DEVICE)
    val = torch.full((B, max_l), -2.0, dtype=torch.float32, device=DEVICE)
    pmask = torch.ones((B, max_l), dtype=torch.bool, device=DEVICE)
    for i, (ids, vals) in enumerate(zip(list_ids, list_vals)):
        L = len(ids)
        inp[i, :L] = torch.from_numpy(ids.astype(np.int64))
        val[i, :L] = torch.from_numpy(vals.astype(np.float32))
        pmask[i, :L] = False
    return inp, val, pmask


def squared_pearson_penalty(score: torch.Tensor, conf_mat: torch.Tensor):
    s = score - score.mean()
    s_norm = torch.sqrt((s ** 2).sum() + 1e-6)
    pen = 0.0
    for c_idx in range(conf_mat.shape[1]):
        c = conf_mat[:, c_idx] - conf_mat[:, c_idx].mean()
        c_norm = torch.sqrt((c ** 2).sum() + 1e-6)
        if c_norm > 1e-3:
            pen = pen + ((s * c).sum() / (s_norm * c_norm)) ** 2
    return pen / conf_mat.shape[1]


def within_patient_pairwise_loss(scores: torch.Tensor, y_bin: torch.Tensor, pat_ids: np.ndarray, tau=1.0):
    losses = []
    yn = y_bin.detach().cpu().numpy()
    for pid in np.unique(pat_ids):
        pos = np.where((pat_ids == pid) & (yn > 0.5))[0]
        neg = np.where((pat_ids == pid) & (yn < 0.5))[0]
        if len(pos) > 0 and len(neg) > 0:
            diff = (scores[pos].unsqueeze(1) - scores[neg].unsqueeze(0)) / tau
            losses.append(F.softplus(-diff).mean())
    return torch.stack(losses).mean() if losses else torch.tensor(0.0, device=scores.device)


def residualize_umi(scores: np.ndarray, total_counts: np.ndarray) -> np.ndarray:
    log_u = np.log1p(np.maximum(total_counts.astype(float), 0.0))
    X = np.column_stack([np.ones_like(log_u), log_u])
    beta, _, _, _ = np.linalg.lstsq(X, scores.astype(float), rcond=None)
    return scores - X @ beta


@torch.no_grad()
def predict_scgpt(model, ds, pad_id, batch_size=32, dropout_rate=0.0, seed=42):
    model.eval()
    ids_list = ds["seqs_ids"]
    vals_list = ds["seqs_bin"]
    if dropout_rate > 0.0:
        rng = np.random.default_rng(seed)
        sub_ids, sub_vals = [], []
        for ids, raw_v in zip(ds["seqs_ids"], ds["seqs_raw"]):
            n = len(ids) - 1
            keep_n = max(20, int(round(n * (1.0 - dropout_rate))))
            if keep_n < n:
                idx = rng.choice(n, size=keep_n, replace=False) + 1
                ni = np.empty(keep_n + 1, dtype=np.int32); nv = np.empty(keep_n + 1, dtype=np.float32)
                ni[0] = ids[0]; nv[0] = 0.0
                ni[1:] = ids[idx]; nv[1:] = bin_expression_row(raw_v[idx], 51, rng=rng)
                sub_ids.append(ni); sub_vals.append(nv)
            else:
                sub_ids.append(ids); sub_vals.append(bin_expression_row(raw_v[1:], 51, rng=rng) if n > 0 else raw_v)
        ids_list, vals_list = sub_ids, sub_vals

    n = len(ids_list)
    scores = np.zeros(n, dtype=np.float32)
    branches = np.zeros((n, 2), dtype=np.float32)
    order = np.argsort([len(s) for s in ids_list])
    for st in range(0, n, batch_size):
        ix = order[st:st + batch_size]
        inp, val, pm = collate_scgpt([ids_list[j] for j in ix], [vals_list[j] for j in ix], pad_id)
        sc_o, br_o, _, _, _ = model(inp, val, pm, grl_lambda=0.0)
        scores[ix] = sc_o.cpu().numpy()
        branches[ix] = br_o.cpu().numpy()
    return scores, branches


def evaluate_predictions(scores, branches, ds, exp_name: str, backbone_tag: str):
    y = ds["y_bin"]; pats = ds["patient_id"]; name = ds["name"]
    row = {
        "backbone": backbone_tag, "experiment": exp_name, "eval_dataset": name, "n_eval": len(y),
        "auroc": np.nan, "auprc": np.nan, "auroc_umi_resid": np.nan, "spearman_UMI": np.nan,
        "spearman_seqlen": np.nan, "spearman_G2M": np.nan, "spearman_CXCR4_CD5": np.nan,
        "patient_batch_R2": np.nan, "patient_dir_consistency": np.nan, "extra_metric": "",
    }
    if name == "GSE152469_CITEseq":
        obs = ds["extra_obs"]; tp = obs["timepoint_group"].values
        m_m03 = np.isin(tp, ["M0_PreBTKi", "M3_SteadyBTKi"])
        y_m03 = (tp[m_m03] == "M0_PreBTKi").astype(int); s_m03 = scores[m_m03]
        row["auroc"] = float(roc_auc_score(y_m03, s_m03))
        row["auprc"] = float(average_precision_score(y_m03, s_m03))
        row["auroc_umi_resid"] = float(roc_auc_score(y_m03, residualize_umi(s_m03, ds["total_counts"][m_m03])))
        row["spearman_UMI"] = float(stats.spearmanr(scores, ds["total_counts"]).statistic)
        row["spearman_seqlen"] = float(stats.spearmanr(scores, ds["seq_lens"]).statistic)
        row["spearman_G2M"] = float(stats.spearmanr(scores, ds["g2m"]).statistic)
        row["spearman_CXCR4_CD5"] = float(stats.spearmanr(scores, ds["egress"]).statistic)
        r_cd69 = float(stats.spearmanr(scores, np.log1p(obs["adt_CD69"].values)).statistic)
        m_m27_3 = np.isin(tp, ["M27_RelapseBTKi", "M3_SteadyBTKi"])
        auc_reb = float(roc_auc_score((tp[m_m27_3] == "M27_RelapseBTKi").astype(int), scores[m_m27_3]))
        row["extra_metric"] = f"r_ADT_CD69={r_cd69:+.3f}|Rebound_M27vsM3_AUC={auc_reb:.3f}|M0={scores[tp=='M0_PreBTKi'].mean():+.2f},M3={scores[tp=='M3_SteadyBTKi'].mean():+.2f},M27={scores[tp=='M27_RelapseBTKi'].mean():+.2f}"
        return row

    if len(np.unique(y)) >= 2:
        row["auroc"] = float(roc_auc_score(y, scores))
        row["auprc"] = float(average_precision_score(y, scores))
    if name == "GSE111014_sc":
        row["auroc_umi_resid"] = float(roc_auc_score(y, residualize_umi(scores, ds["total_counts"])))
        row["spearman_UMI"] = float(stats.spearmanr(scores, ds["total_counts"]).statistic)
        row["spearman_seqlen"] = float(stats.spearmanr(scores, ds["seq_lens"]).statistic)
        row["spearman_G2M"] = float(stats.spearmanr(scores, ds["g2m"]).statistic)
        row["spearman_CXCR4_CD5"] = float(stats.spearmanr(scores, ds["egress"]).statistic)
        grand = scores.mean()
        ss_tot = np.sum((scores - grand) ** 2) + 1e-12
        ss_bet = sum(((pats == pid).sum() * (scores[pats == pid].mean() - grand) ** 2) for pid in np.unique(pats))
        row["patient_batch_R2"] = float(ss_bet / ss_tot)
    paired = [float(scores[(pats == pid) & (y == 1)].mean() > scores[(pats == pid) & (y == 0)].mean())
              for pid in np.unique(pats) if ((pats == pid) & (y == 1)).any() and ((pats == pid) & (y == 0)).any()]
    if paired:
        row["patient_dir_consistency"] = float(np.mean(paired))
    if len(np.unique(y)) >= 2:
        row["extra_metric"] = f"BTK_NFkB_AUC={roc_auc_score(y, branches[:,0]):.3f}|PI3K_AKT_AUC={roc_auc_score(y, branches[:,1]):.3f}"
    return row


def build_pool_scgpt(datasets, train_specs):
    all_ids, all_raw, all_bin, all_y, all_pats, all_conf, all_br, all_dom, all_w = [], [], [], [], [], [], [], [], []
    dom_map = {}
    for spec in train_specs:
        ds_name, mask = spec if isinstance(spec, tuple) else (spec, None)
        ds = datasets[ds_name]
        idx = np.arange(len(ds["seqs_ids"])) if mask is None else np.where(mask)[0]
        w_c = 1.0 / math.sqrt(max(len(idx), 1))
        for i in idx:
            pat = ds["patient_id"][i]
            if pat not in dom_map:
                dom_map[pat] = len(dom_map)
            all_ids.append(ds["seqs_ids"][i]); all_raw.append(ds["seqs_raw"][i]); all_bin.append(ds["seqs_bin"][i])
            all_y.append(ds["y_bin"][i]); all_pats.append(pat); all_conf.append(ds["conf_mat"][i])
            all_br.append(ds["branch_targets"][i]); all_dom.append(dom_map[pat]); all_w.append(w_c)
    w_arr = np.array(all_w, dtype=np.float64); w_arr /= w_arr.sum()
    return {
        "seqs_ids": all_ids, "seqs_raw": all_raw, "seqs_bin": all_bin,
        "y_bin": np.array(all_y, dtype=np.float32), "patient_id": np.array(all_pats, dtype=str),
        "conf_mat": np.array(all_conf, dtype=np.float32), "branch_targets": np.array(all_br, dtype=np.float32),
        "dom_id": np.array(all_dom, dtype=np.int64), "sample_probs": w_arr, "n_domains": len(dom_map),
    }


def train_scgpt_lora(pool, scgpt_sd, cfg, pad_id, use_deconf=True, n_steps=160, batch_size=24, lr=4e-4, seed=42):
    set_seed(seed)
    rng = np.random.default_rng(seed)
    model = DeconfoundedScGPTLoRA(scgpt_sd, cfg, pad_id, n_domains=pool["n_domains"]).to(DEVICE)

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_tot = sum(p.numel() for p in model.parameters())
    if seed == 42:
        print(f"  [scGPT_human LoRA] trainable={n_train/1e6:.2f}M / {n_tot/1e6:.2f}M ({100*n_train/n_tot:.2f}%), deconf={use_deconf}")

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.1)

    pat_groups = {}
    for i, p in enumerate(pool["patient_id"]):
        pat_groups.setdefault(p, []).append(i)
    pat_list = list(pat_groups.keys())
    pat_weights = np.array([pool["sample_probs"][pat_groups[p]].sum() for p in pat_list], dtype=np.float64)
    pat_weights /= pat_weights.sum()

    model.train()
    t0 = time.time()
    for step in range(1, n_steps + 1):
        b_idx = []
        chosen_pats = rng.choice(pat_list, size=min(8, len(pat_list)), replace=True, p=pat_weights)
        for p in chosen_pats:
            ixs = np.array(pat_groups[p])
            pos = ixs[pool["y_bin"][ixs] > 0.5]; neg = ixs[pool["y_bin"][ixs] < 0.5]
            if len(pos) > 0 and len(neg) > 0:
                b_idx.extend([int(rng.choice(pos)), int(rng.choice(neg))])
            else:
                b_idx.append(int(rng.choice(ixs)))
        while len(b_idx) < batch_size:
            b_idx.append(int(rng.choice(len(pool["seqs_ids"]), p=pool["sample_probs"])))
        b_idx = np.array(b_idx[:batch_size])

        if use_deconf:
            ids1, vals1, ids2, vals2 = [], [], [], []
            for i in b_idx:
                s_id, s_rw, s_bn = pool["seqs_ids"][i], pool["seqs_raw"][i], pool["seqs_bin"][i]
                if len(s_id) > 700:
                    i1, v1 = subsample_scgpt(s_id, s_rw, rng, 0.55, 0.95, 220, 1050)
                else:
                    i1, v1 = s_id, s_bn
                i2, v2 = subsample_scgpt(s_id, s_rw, rng, 0.28, 0.60, 180, 550)
                ids1.append(i1); vals1.append(v1); ids2.append(i2); vals2.append(v2)
        else:
            ids1 = [pool["seqs_ids"][i] for i in b_idx]
            vals1 = [pool["seqs_bin"][i] for i in b_idx]

        y_t = torch.from_numpy(pool["y_bin"][b_idx]).to(DEVICE)
        br_t = torch.from_numpy(pool["branch_targets"][b_idx]).to(DEVICE)
        conf_t = torch.from_numpy(pool["conf_mat"][b_idx]).to(DEVICE)
        dom_t = torch.from_numpy(pool["dom_id"][b_idx]).to(DEVICE)
        pats_b = pool["patient_id"][b_idx]

        prog = step / n_steps
        grl_lam = float(2.0 / (1.0 + math.exp(-5.0 * prog)) - 1.0) if use_deconf else 0.0

        inp1, val1, pm1 = collate_scgpt(ids1, vals1, pad_id)
        sc1, br1, cpred1, dlog1, _ = model(inp1, val1, pm1, grl_lambda=grl_lam)

        l_path = F.binary_cross_entropy_with_logits(sc1, y_t) + 0.8 * within_patient_pairwise_loss(sc1, y_t, pats_b, tau=1.0)
        l_branch = F.smooth_l1_loss(br1, br_t)

        if use_deconf:
            inp2, val2, pm2 = collate_scgpt(ids2, vals2, pad_id)
            sc2, br2, _, _, _ = model(inp2, val2, pm2, grl_lambda=0.0)
            l_cons = F.mse_loss(sc1, sc2) + 0.5 * F.mse_loss(br1, br2)
            lens1 = np.array([len(s) - 1 for s in ids1], dtype=np.float32)
            conf_dyn = conf_t.clone()
            conf_dyn[:, 1] = torch.from_numpy((lens1 - lens1.mean()) / (lens1.std() + 1e-6)).to(DEVICE)
            l_orth = squared_pearson_penalty(sc1, conf_dyn)
            l_adv = F.mse_loss(cpred1, conf_dyn) + 0.3 * F.cross_entropy(dlog1, dom_t)
            loss = l_path + 0.25 * l_branch + 0.60 * l_cons + 1.20 * l_orth + 0.20 * l_adv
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
    print(f"=== Phase 2 scGPT_human Deconfounded Multi-Anchor LoRA (Device: {DEVICE}) ===")
    with open(SCGPT_DIR / "vocab.json", "r", encoding="utf-8") as f:
        vocab = json.load(f)
    with open(SCGPT_DIR / "config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
    pad_id = int(vocab["<pad>"]); cls_id = int(vocab["<cls>"])
    scgpt_sd = load_safetensors(str(SCGPT_DIR / "model.safetensors"))

    datasets = load_all_cll_datasets_scgpt(vocab, cls_id, max_genes=1200)
    results = []
    dropout_rows = []
    tag = "scGPT_human_LoRA"

    # EXP 1: LOCO-1 (Blind Clinical BTKi)
    print("\n>>> [EXP 1] LOCO-1: Train Bulk/Microarray ONLY -> 100% BLIND Clinical BTKi (GSE111014 + GSE152469 CITE-seq) & DLBCL")
    m1 = train_scgpt_lora(build_pool_scgpt(datasets, ["GSE39411", "GSE130385", "GSE52774", "GSE21029"]), scgpt_sd, cfg, pad_id, True, 150, 24, 4e-4, 42)
    for ev in ["GSE111014_sc", "GSE111014_pb", "GSE152469_CITEseq", "GSE10846_DLBCL"]:
        sc_o, br_o = predict_scgpt(m1, datasets[ev], pad_id)
        results.append(evaluate_predictions(sc_o, br_o, datasets[ev], "LOCO1_BlindClinicalBTKi_FullDeconf", tag))
    del m1; torch.cuda.empty_cache()

    # EXP 2: LOCO-2 (Blind LN vs PB)
    print("\n>>> [EXP 2] LOCO-2: Train InVitro + GSE111014 -> 100% BLIND GSE21029 & GSE152469 & DLBCL")
    m2 = train_scgpt_lora(build_pool_scgpt(datasets, ["GSE39411", "GSE130385", "GSE52774", "GSE111014_sc"]), scgpt_sd, cfg, pad_id, True, 160, 24, 4e-4, 42)
    for ev in ["GSE21029", "GSE152469_CITEseq", "GSE10846_DLBCL"]:
        sc_o, br_o = predict_scgpt(m2, datasets[ev], pad_id)
        results.append(evaluate_predictions(sc_o, br_o, datasets[ev], "LOCO2_BlindMicroenvLNPB_FullDeconf", tag))
    del m2; torch.cuda.empty_cache()

    # EXP 3: LOCO-3 (Blind InVitro Stimulation)
    print("\n>>> [EXP 3] LOCO-3: Train GSE21029 + GSE111014 -> 100% BLIND InVitro anti-IgM")
    m3 = train_scgpt_lora(build_pool_scgpt(datasets, ["GSE21029", "GSE111014_sc"]), scgpt_sd, cfg, pad_id, True, 150, 24, 4e-4, 42)
    for ev in ["GSE39411", "GSE130385", "GSE52774"]:
        sc_o, br_o = predict_scgpt(m3, datasets[ev], pad_id)
        results.append(evaluate_predictions(sc_o, br_o, datasets[ev], "LOCO3_BlindInVitroStim_FullDeconf", tag))
    del m3; torch.cuda.empty_cache()

    # EXP 4: Joint Patient-Isolated LOPO + Deconfounding Ablation + Dropout Stress
    print("\n>>> [EXP 4] Joint Multi-Anchor LOPO on GSE111014: Full Deconf vs No-Deconf Ablation")
    ds11 = datasets["GSE111014_sc"]
    uniq_pats = sorted(np.unique(ds11["patient_id"]))
    for abl_name, use_dc in [("JointLOPO_FullDeconf", True), ("JointLOPO_Ablation_NoDeconf", False)]:
        oof_sc = np.zeros(len(ds11["y_bin"]), dtype=np.float32)
        oof_br = np.zeros((len(ds11["y_bin"]), 2), dtype=np.float32)
        oof_drop = {dr: np.zeros(len(ds11["y_bin"]), dtype=np.float32) for dr in [0.3, 0.5, 0.7]}
        for fi, hold_pat in enumerate(uniq_pats):
            print(f"  [{abl_name}] LOPO Fold {fi+1}/4: holding out {hold_pat}")
            tr_mask = ds11["patient_id"] != hold_pat; te_mask = ds11["patient_id"] == hold_pat
            pool_f = build_pool_scgpt(datasets, ["GSE39411", "GSE130385", "GSE52774", "GSE21029", ("GSE111014_sc", tr_mask)])
            m_f = train_scgpt_lora(pool_f, scgpt_sd, cfg, pad_id, use_dc, 150, 24, 4e-4, 42 + fi)
            te_ix = np.where(te_mask)[0]
            ds_te = {k: (v[te_mask] if isinstance(v, np.ndarray) else ([v[j] for j in te_ix] if k.startswith("seqs_") else v))
                     for k, v in ds11.items()}
            sc_te, br_te = predict_scgpt(m_f, ds_te, pad_id)
            oof_sc[te_mask] = sc_te; oof_br[te_mask] = br_te
            for dr in [0.3, 0.5, 0.7]:
                sc_d, _ = predict_scgpt(m_f, ds_te, pad_id, dropout_rate=dr, seed=100 + fi)
                oof_drop[dr][te_mask] = sc_d
            del m_f; torch.cuda.empty_cache()

        results.append(evaluate_predictions(oof_sc, oof_br, ds11, abl_name, tag))
        for dr_lbl, sc_arr in [(0.0, oof_sc), (0.3, oof_drop[0.3]), (0.5, oof_drop[0.5]), (0.7, oof_drop[0.7])]:
            dropout_rows.append({
                "backbone": tag, "model_variant": abl_name, "dropout_rate": dr_lbl,
                "auroc_raw": float(roc_auc_score(ds11["y_bin"], sc_arr)),
                "auroc_umi_resid": float(roc_auc_score(ds11["y_bin"], residualize_umi(sc_arr, ds11["total_counts"]))),
                "spearman_UMI": float(stats.spearmanr(sc_arr, ds11["total_counts"]).statistic),
            })

    # EXP 5: Production Checkpoint -> Blind External CITE-seq & DLBCL
    print("\n>>> [EXP 5] Production Joint Multi-Anchor scGPT LoRA -> Blind GSE152469 CITE-seq & GSE10846 DLBCL")
    m_prod = train_scgpt_lora(build_pool_scgpt(datasets, ["GSE39411", "GSE130385", "GSE52774", "GSE21029", "GSE111014_sc"]), scgpt_sd, cfg, pad_id, True, 180, 24, 4e-4, 42)
    lora_state = {k: v.cpu() for k, v in m_prod.state_dict().items() if any(t in k for t in ("lora_", "proj.", "bcr_head.", "branch_head."))}
    torch.save(lora_state, CKPT_DIR / "scgpt_cll_bcr_lora_and_heads.pt")

    for ev in ["GSE152469_CITEseq", "GSE10846_DLBCL"]:
        sc_o, br_o = predict_scgpt(m_prod, datasets[ev], pad_id)
        results.append(evaluate_predictions(sc_o, br_o, datasets[ev], "JointProd_BlindExternal_FullDeconf", tag))
        df_pred = pd.DataFrame({"bcr_score": sc_o, "btk_nfkb": br_o[:, 0], "pi3k_akt": br_o[:, 1], "y_bin": datasets[ev]["y_bin"]})
        if datasets[ev]["extra_obs"] is not None:
            for c in ["timepoint_group", "adt_CD69", "total_counts", "dlbcl_subtype", "os_status", "os_years"]:
                if c in datasets[ev]["extra_obs"].columns:
                    df_pred[c] = datasets[ev]["extra_obs"][c].values
        df_pred.to_csv(OUT_TAB / f"scgpt_human_prod_preds_{ev}.tsv", sep="\t", index=False)

    res_df = pd.DataFrame(results); drop_df = pd.DataFrame(dropout_rows)
    res_df.to_csv(OUT_TAB / "scgpt_human_phase2_loco_and_ablation.tsv", sep="\t", index=False)
    drop_df.to_csv(OUT_TAB / "scgpt_human_phase2_dropout_stress.tsv", sep="\t", index=False)

    print("\n================ PHASE 2 scGPT_human SUMMARY ================")
    print(res_df[["experiment", "eval_dataset", "auroc", "auroc_umi_resid", "spearman_UMI", "spearman_G2M", "patient_dir_consistency", "extra_metric"]].to_string(index=False))
    print("\n================ HIGH-DROPOUT STRESS TEST ================")
    print(drop_df.to_string(index=False))
    print(f"\nSaved production scGPT LoRA checkpoint to: {CKPT_DIR}")


if __name__ == "__main__":
    main()
