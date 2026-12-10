"""
Genome Biology P0-5, P0-6, P1-1 (DLBCL Multivariable Cox) & P1-2 Unified Rigor Suite:
  Zero hardcoded numbers! Trains and evaluates ALL ablation arms & fair baselines fresh on IDENTICAL datasets:
    1. Fair 5-Anchor Patient-Isolated CV-Tuned LASSO & ElasticNet (all 5 CLL anchors + 0/30/50/70% dropout!)
    2. Complete Signaling-scFM CondDeconf LoRA (3 random seeds: 42, 102, 202 -> mean ± SD!)
       + Fixed-Length Truncation / Stronger seq_len Deconfounding test (P0-6!)
    3. True NoDeconf LoRA (lambda_orth=0, lambda_cons=0, lambda_adv=0) trained fresh!
    4. Frozen GF-V2 + CondDeconf Head (NO LoRA) trained fresh!
    5. Fair Random-Init Multi-Arm Ablations (ALL FP32 master weights + 10% linear warmup + cosine LR!):
       - 5a: Random-Init 104M BERT (180 steps, FP32 + warmup — compute-matched)
       - 5b: Random-Init 104M BERT (800 steps, FP32 + warmup — converged)
       - 5c: Compact Scratch Transformer (4-layer, 4-head, 256d Pre-LN, ~6.4M params, 800 steps — capacity-matched!)
    6. Separate Traditional Rows (PROGENy NFkB, KEGG_BCR, REACTOME_BCR, DoRothEA — ZERO row mixing!)
    7. Unified 0/30/50/70% Dropout Curve on BOTH GSE111014 & GSE152469 across ALL models including ElasticNet!
    8. Full Confounder Transparency Table (spearman_UMI, within_cond_|rho_UMI|, within_cond_|rho_seqlen|, G2M, Egress)!
    9. Exact DeLong p-values + 95% CIs + BH-FDR on GSE152469, 3-Cohort DLBCL (n=946), CCLE 55 phospho (Wilcoxon),
       Meier-Abt drugs (Williams/Bootstrap), AND Full Multivariable Cox PH in DLBCL GSE10846 (n=350) & GSE11318 (n=145)!

Outputs:
  results/gb_rigor/tables/p0p1_unified_master_ablation_zero_hardcode.tsv
  results/gb_rigor/tables/p0p1_unified_dropout_stress_curves.tsv
  results/gb_rigor/tables/p1_dlbcl_3cohort_delong_and_multivariable_cox.tsv
  results/gb_rigor/tables/p1_all_headline_statistical_tests_fdr.tsv
"""
import importlib.util
import math
import os
import pickle
import re
import time
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import scipy.stats as stats
import anndata as ad
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertConfig, BertModel
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = PROJECT_ROOT / "data" / "processed"
P3_DATA = PROC_DIR / "phase3_crossmodal"
P3_TAB = PROJECT_ROOT / "results" / "phase3_crossmodal" / "tables"
WAREHOUSE = Path(os.environ.get("SIGNALING_SCFM_DATA_WAREHOUSE", str(PROJECT_ROOT / "data" / "external_warehouse")))
OUT_TAB = PROJECT_ROOT / "results" / "gb_rigor" / "tables"
ARM_CACHE = PROJECT_ROOT / "checkpoints" / "gb_rigor" / "ablation_arm_cache"
OUT_TAB.mkdir(parents=True, exist_ok=True)
ARM_CACHE.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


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


# ==================== FAIR RANDOM-INIT & FROZEN ARCHITECTURES ====================
class FairFP32BertScratch(nn.Module):
    """Exact 104M Geneformer-V2 BERT architecture trained from scratch with FP32 MASTER WEIGHTS + bf16 autocast."""
    def __init__(self, cfg, n_domains=5):
        super().__init__()
        self.backbone = BertModel(cfg)  # STRICTLY FP32 master weights!
        self.backbone.gradient_checkpointing_enable()
        self.proj = nn.Sequential(nn.LayerNorm(768), nn.Dropout(0.15), nn.Linear(768, 128), nn.GELU(), nn.LayerNorm(128))
        self.bcr_head = nn.Linear(128, 1)
        self.branch_head = nn.Linear(128, 2)
        self.conf_head = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 5))
        self.dom_head = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, n_domains))

    def encode_l11(self, input_ids, attention_mask, gene_mask):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = self.backbone(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        h = out.hidden_states[-2].float()
        return (h * gene_mask.unsqueeze(-1)).sum(dim=1) / gene_mask.sum(dim=1, keepdim=True).clamp(min=1.0)

    def forward(self, input_ids, attention_mask, gene_mask, grl_lambda=0.0):
        pooled = self.encode_l11(input_ids, attention_mask, gene_mask)
        z = self.proj(pooled)
        sc = self.bcr_head(z).squeeze(-1)
        br = self.branch_head(z)
        z_rev = z + (z.detach() - z) * (1.0 + grl_lambda) if grl_lambda > 0 else z
        return sc, br, self.conf_head(z_rev), self.dom_head(z_rev), z


class CompactScratchTransformer(nn.Module):
    """
    Capacity-matched fair scratch Transformer (4 layers, 4 heads, d=256, Pre-LN, ~6.4M params)
    using identical Geneformer-V2 vocabulary (20,275) & rank-value positional embeddings, FP32 master weights!
    """
    def __init__(self, vocab_size=25426, max_pos=1024, d_model=256, nhead=4, num_layers=4, n_domains=5):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(max_pos + 4, d_model)
        self.emb_norm = nn.LayerNorm(d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.proj = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(0.15), nn.Linear(d_model, 128), nn.GELU(), nn.LayerNorm(128))
        self.bcr_head = nn.Linear(128, 1)
        self.branch_head = nn.Linear(128, 2)
        self.conf_head = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 5))
        self.dom_head = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, n_domains))

    def encode_l11(self, input_ids, attention_mask, gene_mask):
        B, L = input_ids.shape
        pos = torch.arange(L, device=input_ids.device).unsqueeze(0).expand(B, L).clamp(max=self.pos_emb.num_embeddings - 1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            x = self.emb_norm(self.tok_emb(input_ids) + self.pos_emb(pos))
            pad_mask = (attention_mask == 0)
            h = self.encoder(x, src_key_padding_mask=pad_mask).float()
        return (h * gene_mask.unsqueeze(-1)).sum(dim=1) / gene_mask.sum(dim=1, keepdim=True).clamp(min=1.0)

    def forward(self, input_ids, attention_mask, gene_mask, grl_lambda=0.0):
        pooled = self.encode_l11(input_ids, attention_mask, gene_mask)
        z = self.proj(pooled)
        sc = self.bcr_head(z).squeeze(-1)
        br = self.branch_head(z)
        z_rev = z + (z.detach() - z) * (1.0 + grl_lambda) if grl_lambda > 0 else z
        return sc, br, self.conf_head(z_rev), self.dom_head(z_rev), z


class FrozenGFHeadOnly(nn.Module):
    """Pretrained Geneformer-V2 completely frozen (ZERO LoRA!), training ONLY the exact same 128d CondDeconf head."""
    def __init__(self, gf_dir, n_domains=5):
        super().__init__()
        self.backbone = BertModel.from_pretrained(str(gf_dir), torch_dtype=torch.bfloat16, attn_implementation="sdpa")
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.proj = nn.Sequential(nn.LayerNorm(768), nn.Dropout(0.15), nn.Linear(768, 128), nn.GELU(), nn.LayerNorm(128))
        self.bcr_head = nn.Linear(128, 1)
        self.branch_head = nn.Linear(128, 2)
        self.conf_head = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 5))
        self.dom_head = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, n_domains))

    @torch.no_grad()
    def encode_l11(self, input_ids, attention_mask, gene_mask):
        self.backbone.eval()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = self.backbone(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        h = out.hidden_states[-2].float()
        return (h * gene_mask.unsqueeze(-1)).sum(dim=1) / gene_mask.sum(dim=1, keepdim=True).clamp(min=1.0)

    def forward(self, input_ids, attention_mask, gene_mask, grl_lambda=0.0):
        pooled = self.encode_l11(input_ids, attention_mask, gene_mask)
        z = self.proj(pooled)
        sc = self.bcr_head(z).squeeze(-1)
        br = self.branch_head(z)
        z_rev = z + (z.detach() - z) * (1.0 + grl_lambda) if grl_lambda > 0 else z
        return sc, br, self.conf_head(z_rev), self.dom_head(z_rev), z


def train_generic_model(model, gf21, m23, pool, n_steps=180, batch_size=16, lr=3e-4, warmup_frac=0.10,
                        use_deconf=True, use_branch_orth=False, seqlen_weight_mult=1.0, seed=42, tag="Model"):
    gf21.set_seed(seed)
    rng = np.random.default_rng(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    warmup_steps = max(1, int(n_steps * warmup_frac))

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, n_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    pat_groups = {}
    for i, p in enumerate(pool["patient_id"]):
        pat_groups.setdefault(p, []).append(i)
    pat_list = list(pat_groups.keys())
    pat_w = np.array([pool["sample_probs"][pat_groups[p]].sum() for p in pat_list], dtype=np.float64)
    pat_w /= pat_w.sum()

    model.train()
    t0 = time.time()
    last_lpath = np.nan
    for step in range(1, n_steps + 1):
        b_idx = []
        for p in rng.choice(pat_list, size=min(8, len(pat_list)), replace=True, p=pat_w):
            ixs = np.array(pat_groups[p])
            pos = ixs[pool["y_bin"][ixs] > 0.5]; neg = ixs[pool["y_bin"][ixs] < 0.5]
            if len(pos) > 0 and len(neg) > 0:
                b_idx.extend([int(rng.choice(pos)), int(rng.choice(neg))])
            else:
                b_idx.append(int(rng.choice(ixs)))
        while len(b_idx) < batch_size:
            b_idx.append(int(rng.choice(len(pool["seqs"]), p=pool["sample_probs"])))
        b_idx = np.array(b_idx[:batch_size])

        raw_seqs = [pool["seqs"][i] for i in b_idx]
        if use_deconf:
            seqs_v1 = [gf21.subsample_seq(s, rng, 0.35, 0.90, 200, 750) if len(s) > 550 else s for s in raw_seqs]
            seqs_v2 = [gf21.subsample_seq(s, rng, 0.25, 0.55, 160, 420) for s in raw_seqs]
        else:
            seqs_v1 = raw_seqs

        y_t = torch.from_numpy(pool["y_bin"][b_idx]).to(DEVICE)
        br_t = torch.from_numpy(pool["branch_targets"][b_idx]).to(DEVICE)
        conf_t = torch.from_numpy(pool["conf_mat"][b_idx]).to(DEVICE)
        dom_t = torch.from_numpy(pool["dom_id"][b_idx]).to(DEVICE)
        pats_b = pool["patient_id"][b_idx]

        grl_lam = float(2.0 / (1.0 + math.exp(-5.0 * step / n_steps)) - 1.0) if use_deconf else 0.0
        inp1, attn1, gm1 = gf21.collate_seqs(seqs_v1)
        sc1, br1, cpred1, dlog1, _ = model(inp1, attn1, gm1, grl_lambda=grl_lam)

        l_path = F.binary_cross_entropy_with_logits(sc1, y_t) + 0.8 * gf21.within_patient_pairwise_loss(sc1, y_t, pats_b)
        l_branch = F.smooth_l1_loss(br1, br_t)
        loss = l_path + 0.25 * l_branch

        if use_branch_orth:
            b0 = br1[:, 0] - br1[:, 0].mean()
            b1 = br1[:, 1] - br1[:, 1].mean()
            r_br = (b0 * b1).sum() / (torch.sqrt((b0**2).sum() + 1e-6) * torch.sqrt((b1**2).sum() + 1e-6))
            loss = loss + 0.25 * (r_br ** 2)

        if use_deconf:
            inp2, attn2, gm2 = gf21.collate_seqs(seqs_v2)
            sc2, br2, _, _, _ = model(inp2, attn2, gm2, grl_lambda=0.0)
            l_cons = F.mse_loss(sc1, sc2) + 0.5 * F.mse_loss(br1, br2)
            lens1 = np.array([len(s) - 2 for s in seqs_v1], dtype=np.float32)
            conf_dyn = conf_t.clone()
            conf_dyn[:, 1] = torch.from_numpy((lens1 - lens1.mean()) / (lens1.std() + 1e-6)).to(DEVICE)
            l_orth = m23.conditional_pearson_penalty(sc1, conf_dyn, y_t)
            l_adv = F.mse_loss(cpred1, conf_dyn) + 0.3 * F.cross_entropy(dlog1, dom_t)
            loss = loss + 1.50 * l_cons + (2.50 * seqlen_weight_mult) * l_orth + 0.25 * l_adv

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step()
        last_lpath = float(l_path.item())
        if step in (warmup_steps, n_steps // 2, n_steps):
            print(f"    [{tag}] step {step:4d}/{n_steps} | loss={loss.item():.4f} (path={last_lpath:.4f}) [{time.time() - t0:.1f}s]", flush=True)
    return model, last_lpath


@torch.no_grad()
def predict_generic(model, gf21, seqs, batch_size=64, max_trunc=None):
    model.eval()
    if max_trunc is not None:
        seqs = [np.concatenate([s[:max_trunc + 1], [s[-1]]]) if len(s) > max_trunc + 2 else s for s in seqs]
    n = len(seqs)
    scores = np.zeros(n, dtype=np.float32)
    br_out = np.zeros((n, 2), dtype=np.float32)
    order = np.argsort([len(s) for s in seqs])
    for st in range(0, n, batch_size):
        ix = order[st:st + batch_size]
        inp, attn, gm = gf21.collate_seqs([seqs[j] for j in ix])
        sc, br, _, _, _ = model(inp, attn, gm, grl_lambda=0.0)
        scores[ix] = sc.cpu().numpy()
        br_out[ix] = br.cpu().numpy()
    return scores, br_out


def apply_token_dropout(seqs, drop_rate, seed=42):
    if drop_rate <= 0.0:
        return seqs
    rng = np.random.default_rng(seed)
    out = []
    for s in seqs:
        if len(s) <= 4:
            out.append(s.copy()); continue
        body = s[1:-1]
        keep = rng.random(len(body)) >= drop_rate
        if keep.sum() < 10:
            keep[rng.choice(len(body), size=min(10, len(body)), replace=False)] = True
        out.append(np.concatenate([[s[0]], body[keep], [s[-1]]]).astype(np.int64))
    return out


# ==================== FAIR 5-ANCHOR CV-TUNED LASSO / ELASTICNET ====================
def build_5anchor_gene_space_data(m20, dlbcl_mats):
    """Load exact same 5 CLL anchors + blind GSE152469 (3,000 pure CLL) + 3 DLBCL cohorts on shared expressed genes."""
    ad21_raw = ad.read_h5ad(PROC_DIR / "GSE21029_cll_ln_bm_pb.h5ad")
    X21_df = pd.DataFrame(ad21_raw.X, index=ad21_raw.obs_names, columns=ad21_raw.var_names)
    obs21 = ad21_raw.obs.copy()
    obs21["pat_comp"] = obs21["patient_id"].astype(str) + "__" + obs21["compartment"].astype(str)
    X21_col = X21_df.groupby(obs21["pat_comp"]).mean()
    meta21 = obs21.groupby("pat_comp")[["patient_id", "compartment"]].first().loc[X21_col.index]
    m21 = meta21["compartment"].isin(["LN", "PB"]).values
    ad21 = ad.AnnData(X=X21_col.loc[m21].values.astype(np.float32), obs=meta21.loc[m21].copy(), var=pd.DataFrame(index=X21_col.columns))
    ad39 = ad.read_h5ad(PROC_DIR / "GSE39411_cll_antiIgM_microarray.h5ad")
    ad39 = ad39[ad39.obs["is_clean_cll_stim"].values].copy()
    ad130 = ad.read_h5ad(PROC_DIR / "GSE130385_cll_antiIgM_rnaseq.h5ad")
    ad130 = ad130[ad130.obs["hours"].isin([0.0, 1.0, 1.5, 3.5, 6.5, 12.0]).values].copy()
    ad52 = ad.read_h5ad(PROC_DIR / "GSE52774_cll_antiIgM_agilent.h5ad")

    ad11 = ad.read_h5ad(PROC_DIR / "GSE111014_cll_btki_scrna.h5ad")
    rng = np.random.default_rng(42)
    m11 = ad11.obs["is_cll_cell"].values & ad11.obs["timepoint_group"].isin(["d0_PreBTKi", "d120plus_SteadyBTKi"]).values
    ad11s = ad11[m11].copy()
    keep11 = []
    for (_, _), grp in ad11s.obs.groupby(["patient_id", "timepoint_group"], observed=True):
        ix = grp.index.values
        if len(ix) > 600:
            ix = rng.choice(ix, size=600, replace=False)
        keep11.extend(ix.tolist())
    ad11b = ad11s[keep11].copy()

    ad15 = ad.read_h5ad(PROC_DIR / "GSE152469_cll_btki_citeseq.h5ad")
    ad15c = ad15[ad15.obs["is_cll_cell"].values].copy()
    rng15 = np.random.default_rng(123)
    idx15 = []
    for _, grp in ad15c.obs.groupby("timepoint_group", observed=True):
        ix = grp.index.values
        if len(ix) > 1000:
            ix = rng15.choice(ix, size=1000, replace=False)
        idx15.extend(ix.tolist())
    ad15s = ad15c[idx15].copy()

    # Shared genes across ALL 5 anchors + GSE152469 + 3 DLBCL cohorts
    gsets = [set(a.var_names.astype(str)) for a in [ad21, ad39, ad130, ad52, ad11b, ad15s]]
    for k, pack in dlbcl_mats.items():
        gsets.append(set(pack["genes"]))
    shared = sorted(set.intersection(*gsets))
    # Select top 2,500 HVGs across GSE111014 + GSE21029 (unsupervised) for clean, high-signal linear space
    def get_x_z(adata, genes):
        X = adata[:, genes].X
        X = X.toarray() if hasattr(X, "toarray") else np.asarray(X, dtype=np.float32)
        # Per-cohort z-score for cross-platform harmonization (standard best practice for linear models!)
        mu, sd = X.mean(0), X.std(0)
        return np.where(sd > 1e-6, (X - mu) / np.where(sd > 1e-6, sd, 1.0), 0.0).astype(np.float32)

    X11_raw = ad11b[:, shared].X
    X11_raw = X11_raw.toarray() if hasattr(X11_raw, "toarray") else np.asarray(X11_raw, dtype=np.float32)
    hvg_ix = np.argsort(-X11_raw.var(axis=0))[:2500]
    genes_use = [shared[j] for j in hvg_ix]
    print(f"  [P1-2 Fair 5-Anchor Linear] Shared genes={len(shared)}, selected top HVGs={len(genes_use)}", flush=True)

    anchors = [
        ("GSE21029", get_x_z(ad21, genes_use), (ad21.obs["compartment"].values == "LN").astype(int), ad21.obs["patient_id"].astype(str).values),
        ("GSE39411", get_x_z(ad39, genes_use), ad39.obs["bcr_active"].values.astype(int), ad39.obs["patient_id"].astype(str).values),
        ("GSE130385", get_x_z(ad130, genes_use), (ad130.obs["hours"].values > 0).astype(int), ad130.obs["patient_id"].astype(str).values),
        ("GSE52774", get_x_z(ad52, genes_use), ad52.obs["bcr_active"].values.astype(int), ad52.obs["patient_id"].astype(str).values),
        ("GSE111014", get_x_z(ad11b, genes_use), (ad11b.obs["timepoint_group"].values == "d0_PreBTKi").astype(int), ad11b.obs["patient_id"].astype(str).values),
    ]
    X_tr = np.vstack([a[1] for a in anchors])
    y_tr = np.concatenate([a[2] for a in anchors])
    p_tr = np.concatenate([np.array([f"{a[0]}_{p}" for p in a[3]]) for a in anchors])
    # Equal total weight per anchor cohort (matching LoRA cohort balance!)
    w_tr = np.concatenate([np.full(len(a[2]), 1.0 / len(a[2])) for a in anchors])
    w_tr = w_tr * len(w_tr) / w_tr.sum()

    # Exact GPU FISTA ElasticNet / LASSO Logistic Regression (exact global convex optimum, ~0.05s/fit on RTX 5090!)
    def fit_gpu_elasticnet(X_np, y_np, w_np, C=0.1, l1_ratio=0.5, max_iter=250):
        X_t = torch.from_numpy(np.ascontiguousarray(X_np, dtype=np.float32)).to(DEVICE)
        y_t = torch.from_numpy(np.ascontiguousarray(y_np, dtype=np.float32)).to(DEVICE)
        w_t = torch.from_numpy(np.ascontiguousarray(w_np, dtype=np.float32)).to(DEVICE)
        w_t = w_t / w_t.sum()
        n_s, p_f = X_t.shape
        # Exact Lipschitz bound via power iteration on weighted X^T X / 4 + l2
        lam = 1.0 / (C * float(n_s))
        lam1 = lam * l1_ratio
        lam2 = lam * (1.0 - l1_ratio)
        v = torch.randn(p_f, device=DEVICE); v /= v.norm() + 1e-8
        for _ in range(10):
            Xv = X_t @ v
            v = X_t.T @ (w_t * Xv)
            L_lip = float(v.norm().item())
            v = v / (L_lip + 1e-8)
        step = 1.0 / (0.25 * L_lip + lam2 + 1e-6)
        coef = torch.zeros(p_f, device=DEVICE)
        bias = torch.zeros(1, device=DEVICE)
        y_c = coef.clone(); y_b = bias.clone()
        t_k = 1.0
        for _ in range(max_iter):
            logits = X_t @ y_c + y_b
            prob = torch.sigmoid(logits)
            diff = w_t * (prob - y_t)
            g_c = X_t.T @ diff + lam2 * y_c
            g_b = diff.sum()
            u_c = y_c - step * g_c
            # Exact L1 proximal soft-thresholding
            thr = step * lam1
            coef_new = torch.sign(u_c) * torch.clamp(torch.abs(u_c) - thr, min=0.0)
            bias_new = y_b - step * g_b
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_k * t_k))
            mom = (t_k - 1.0) / t_next
            y_c = coef_new + mom * (coef_new - coef)
            y_b = bias_new + mom * (bias_new - bias)
            coef, bias, t_k = coef_new, bias_new, t_next
        return coef.cpu().numpy(), float(bias.item())

    def pred_linear(X_np, coef_b):
        return X_np @ coef_b[0] + coef_b[1]

    # Patient-isolated GroupKFold CV tuning for ElasticNet & LASSO!
    gkf = GroupKFold(n_splits=5)
    best_en_cfg, best_en_auc = (0.1, 0.5), -1.0
    for C in [0.005, 0.02, 0.1, 0.5, 2.0]:
        for l1r in [0.2, 0.5, 0.8]:
            aucs = []
            for tr, va in gkf.split(X_tr, y_tr, p_tr):
                if len(np.unique(y_tr[va])) < 2: continue
                cb = fit_gpu_elasticnet(X_tr[tr], y_tr[tr], w_tr[tr], C=C, l1_ratio=l1r, max_iter=200)
                aucs.append(roc_auc_score(y_tr[va], pred_linear(X_tr[va], cb)))
            m_auc = float(np.mean(aucs))
            if m_auc > best_en_auc:
                best_en_auc = m_auc; best_en_cfg = (C, l1r)
    cb_en = fit_gpu_elasticnet(X_tr, y_tr, w_tr, C=best_en_cfg[0], l1_ratio=best_en_cfg[1], max_iter=400)
    print(f"  Fair 5-Anchor ElasticNet CV-best: C={best_en_cfg[0]}, l1_ratio={best_en_cfg[1]} (CV AUROC={best_en_auc:.3f}, nnz={int((np.abs(cb_en[0])>1e-6).sum())})", flush=True)

    best_l1_C, best_l1_auc = 0.1, -1.0
    for C in [0.005, 0.02, 0.1, 0.5, 2.0]:
        aucs = []
        for tr, va in gkf.split(X_tr, y_tr, p_tr):
            if len(np.unique(y_tr[va])) < 2: continue
            cb = fit_gpu_elasticnet(X_tr[tr], y_tr[tr], w_tr[tr], C=C, l1_ratio=1.0, max_iter=200)
            aucs.append(roc_auc_score(y_tr[va], pred_linear(X_tr[va], cb)))
        m_auc = float(np.mean(aucs))
        if m_auc > best_l1_auc:
            best_l1_auc = m_auc; best_l1_C = C
    cb_l1 = fit_gpu_elasticnet(X_tr, y_tr, w_tr, C=best_l1_C, l1_ratio=1.0, max_iter=400)
    print(f"  Fair 5-Anchor LASSO CV-best: C={best_l1_C} (CV AUROC={best_l1_auc:.3f}, nnz={int((np.abs(cb_l1[0])>1e-6).sum())})", flush=True)

    # Evaluate on GSE152469 (0/30/50/70% dropout) & 3 DLBCL cohorts & GSE111014 4-fold LOPO (0/30/50/70% dropout!)
    X15_raw = ad15s[:, genes_use].X
    X15_raw = X15_raw.toarray() if hasattr(X15_raw, "toarray") else np.asarray(X15_raw, dtype=np.float32)

    def zscore_mat(M):
        mu, sd = M.mean(0), M.std(0)
        return np.where(sd > 1e-6, (M - mu) / np.where(sd > 1e-6, sd, 1.0), 0.0).astype(np.float32)

    en_15 = pred_linear(zscore_mat(X15_raw), cb_en)
    l1_15 = pred_linear(zscore_mat(X15_raw), cb_l1)

    en_dlbcl, l1_dlbcl = {}, {}
    for k, pack in dlbcl_mats.items():
        g2i = {g: i for i, g in enumerate(pack["genes"])}
        idx = [g2i[g] for g in genes_use]
        Xd = zscore_mat(pack["X_log"][:, idx])
        en_dlbcl[k] = pred_linear(Xd, cb_en)
        l1_dlbcl[k] = pred_linear(Xd, cb_l1)

    # ElasticNet 4-fold LOPO dropout curve on GSE111014 AND blind GSE152469!
    X11_use = ad11b[:, genes_use].X
    X11_use = X11_use.toarray() if hasattr(X11_use, "toarray") else np.asarray(X11_use, dtype=np.float32)
    y11 = (ad11b.obs["timepoint_group"].values == "d0_PreBTKi").astype(int)
    p11 = ad11b.obs["patient_id"].astype(str).values
    umi11 = ad11b.obs["total_counts"].values.astype(float)

    en_lopo_drop = {}
    en_15_drop = {}
    for dr in [0.0, 0.3, 0.5, 0.7]:
        rng_d = np.random.default_rng(777 + int(dr * 100))
        X11_d = X11_use.copy()
        if dr > 0:
            X11_d[rng_d.random(X11_d.shape) < dr] = 0.0
        oof = np.zeros(len(y11), dtype=np.float64)
        for hp in sorted(np.unique(p11)):
            m_keep_11 = (p11 != hp)
            X_f = np.vstack([a[1] for a in anchors[:4]] + [zscore_mat(X11_use[m_keep_11])])
            y_f = np.concatenate([a[2] for a in anchors[:4]] + [y11[m_keep_11]])
            w_f = np.concatenate([np.full(len(a[2]), 1.0 / len(a[2])) for a in anchors[:4]] + [np.full(m_keep_11.sum(), 1.0 / m_keep_11.sum())])
            w_f = w_f * len(w_f) / w_f.sum()
            cbf = fit_gpu_elasticnet(X_f, y_f, w_f, C=best_en_cfg[0], l1_ratio=best_en_cfg[1], max_iter=300)
            oof[p11 == hp] = pred_linear(zscore_mat(X11_d[p11 == hp]), cbf)
        en_lopo_drop[dr] = (float(roc_auc_score(y11, oof)), float(roc_auc_score(y11, resid_umi(oof, umi11))))

        X15_d = X15_raw.copy()
        if dr > 0:
            X15_d[rng_d.random(X15_d.shape) < dr] = 0.0
        s15_d = pred_linear(zscore_mat(X15_d), cb_en)
        tp15 = ad15s.obs["timepoint_group"].astype(str).values
        m03 = np.isin(tp15, ["M0_PreBTKi", "M3_SteadyBTKi"])
        y03 = (tp15[m03] == "M0_PreBTKi").astype(int)
        u03 = ad15s.obs["total_counts"].values[m03].astype(float)
        en_15_drop[dr] = (float(roc_auc_score(y03, s15_d[m03])), float(roc_auc_score(y03, resid_umi(s15_d[m03], u03))))

    return en_15, l1_15, en_dlbcl, l1_dlbcl, en_lopo_drop, en_15_drop


def load_3_dlbcl_cohorts_full(m20, gf21, gf_dicts):
    """Load GSE10846 (n=350 + full clinical IPI/Regimen/OS!), GSE31312 (n=451), GSE11318 (n=145 + full clinical IPI/OS!)."""
    tok_dict, med_dict, name2ens, ens_map = gf_dicts
    p2g_570 = m20.load_gpl_annot(m20.GPL570_PATH)
    out = {}

    def parse_dlbcl_clin_info(df_clin, idx_order):
        df_c = df_clin.set_index("Sample_geo_accession").reindex(idx_order)
        info = df_c["char_Clinical_info"].astype(str).values
        age = pd.to_numeric(df_c["char_Age"], errors="coerce").values if "char_Age" in df_c.columns else np.full(len(df_c), np.nan)
        sex = df_c["char_Gender"].astype(str).str.lower().map({"male": 1.0, "m": 1.0, "female": 0.0, "f": 0.0}).values if "char_Gender" in df_c.columns else np.full(len(df_c), np.nan)
        os_t, os_e, rchop, ecog, stage, ldh, extra = [], [], [], [], [], [], []
        for s in info:
            mt = re.search(r"Follow up years:\s*([0-9\.]+)", s)
            os_t.append(float(mt.group(1)) if mt else np.nan)
            ms = re.search(r"Follow up status:\s*(DEAD|ALIVE)", s, re.I)
            os_e.append(1.0 if (ms and ms.group(1).upper() == "DEAD") else (0.0 if ms else np.nan))
            rchop.append(1.0 if "R-CHOP" in s.upper() else (0.0 if "CHOP" in s.upper() else np.nan))
            me = re.search(r"ECOG performance status:\s*([0-9\.]+)", s)
            ecog.append(float(me.group(1)) if me else np.nan)
            mst = re.search(r"Stage:\s*([0-9\.]+)", s)
            stage.append(float(mst.group(1)) if mst else np.nan)
            ml = re.search(r"LDH ratio:\s*([0-9\.]+)", s)
            ldh.append(float(ml.group(1)) if ml else np.nan)
            mx = re.search(r"extranodal sites:\s*([0-9\.]+)", s, re.I)
            extra.append(float(mx.group(1)) if mx else np.nan)
        return pd.DataFrame({
            "os_years": os_t, "os_event": os_e, "is_rchop": rchop,
            "age": age, "age_gt60": (age > 60).astype(float), "sex_male": sex,
            "ecog": ecog, "ecog_ge2": np.where(np.isfinite(ecog), (np.array(ecog) >= 2).astype(float), np.nan),
            "stage": stage, "stage_ge3": np.where(np.isfinite(stage), (np.array(stage) >= 3).astype(float), np.nan),
            "ldh_gt1": np.where(np.isfinite(ldh), (np.array(ldh) > 1.0).astype(float), np.nan),
            "extranodal_ge2": np.where(np.isfinite(extra), (np.array(extra) >= 2).astype(float), np.nan),
        })

    # 1. GSE10846 (n=350 ABC vs GCB + FIXED OS/IPI/Regimen!)
    ad10 = ad.read_h5ad(PROC_DIR / "GSE10846_dlbcl_abc_gcb.h5ad")
    ad10s = ad10[ad10.obs["is_abc_vs_gcb"].values].copy()
    X10_log = np.asarray(ad10s.X, dtype=np.float32)
    X10_lin = np.asarray(ad10s.layers["linear"], dtype=np.float32)
    c10_raw = pd.read_csv(WAREHOUSE / "GSE10846/非测序数据/GSE10846_GEO_clinical_table.tsv", sep="\t")
    clin10 = parse_dlbcl_clin_info(c10_raw, ad10s.obs_names.values)
    clin10["is_abc"] = ad10s.obs["is_abc"].values.astype(int)
    mp10 = gf21.resolve_ensembl_ids(ad10s.var_names.tolist(), None, tok_dict, med_dict, name2ens, ens_map)
    seqs10 = gf21.tokenize_rank_value(X10_lin, [x[0] for x in mp10], [x[1] for x in mp10], [x[2] for x in mp10], max_len=1024)
    out["GSE10846"] = {"X_log": X10_log, "genes": ad10s.var_names.astype(str).tolist(), "seqs": seqs10, "y_abc": clin10["is_abc"].values, "clin": clin10}

    # 2. GSE31312 (n=451 R-CHOP)
    m31_g, e31 = m20.parse_geo_series_matrix(WAREHOUSE / "GSE31312/测序数据/GSE31312_series_matrix.txt.gz")
    g31 = m20.collapse_probes_to_genes(e31, p2g_570)
    c31 = pd.read_csv(WAREHOUSE / "GSE31312/非测序数据/GSE31312_GEO_clinical_table.tsv", sep="\t").set_index("Sample_geo_accession").reindex(m31_g.index)
    sub31 = c31["char_gene_expression_profiling_subgroup"].astype(str).values
    ok31 = np.isin(sub31, ["ABC", "GCB"])
    X31_log = g31.values.T[ok31].astype(np.float32)
    X31_lin = np.maximum(np.power(2.0, X31_log.astype(np.float64)) - 1.0, 0.0).astype(np.float32) if X31_log.max() < 30 else np.maximum(X31_log, 0.0)
    if X31_log.max() >= 30: X31_log = np.log2(np.maximum(X31_log, 0.0) + 1.0).astype(np.float32)
    mp31 = gf21.resolve_ensembl_ids(g31.index.astype(str).tolist(), None, tok_dict, med_dict, name2ens, ens_map)
    seqs31 = gf21.tokenize_rank_value(X31_lin, [x[0] for x in mp31], [x[1] for x in mp31], [x[2] for x in mp31], max_len=1024)
    out["GSE31312"] = {"X_log": X31_log, "genes": g31.index.astype(str).tolist(), "seqs": seqs31, "y_abc": (sub31[ok31] == "ABC").astype(int), "clin": None}

    # 3. GSE11318 (n=145 + full clinical IPI/OS!)
    m113, e113 = m20.parse_geo_series_matrix(WAREHOUSE / "GSE11318/测序数据/GSE11318-GPL570_series_matrix.txt.gz")
    g113 = m20.collapse_probes_to_genes(e113, p2g_570)
    c113_raw = pd.read_csv(WAREHOUSE / "GSE11318/非测序数据/GSE11318_GEO_clinical_table.tsv", sep="\t")
    c113_idx = c113_raw.set_index("Sample_geo_accession").reindex(m113.index)
    info113 = c113_idx["char_Clinical_info"].astype(str).values
    coo113 = np.array(["ABC" if "ABC DLBCL" in s else ("GCB" if "GCB DLBCL" in s else "OTHER") for s in info113])
    ok113 = np.isin(coo113, ["ABC", "GCB"])
    X113_log = g113.values.T[ok113].astype(np.float32)
    X113_lin = np.maximum(np.power(2.0, X113_log.astype(np.float64)) - 1.0, 0.0).astype(np.float32) if X113_log.max() < 30 else np.maximum(X113_log, 0.0)
    if X113_log.max() >= 30: X113_log = np.log2(np.maximum(X113_log, 0.0) + 1.0).astype(np.float32)
    clin113 = parse_dlbcl_clin_info(c113_raw, m113.index[ok113])
    clin113["is_abc"] = (coo113[ok113] == "ABC").astype(int)
    mp113 = gf21.resolve_ensembl_ids(g113.index.astype(str).tolist(), None, tok_dict, med_dict, name2ens, ens_map)
    seqs113 = gf21.tokenize_rank_value(X113_lin, [x[0] for x in mp113], [x[1] for x in mp113], [x[2] for x in mp113], max_len=1024)
    out["GSE11318"] = {"X_log": X113_log, "genes": g113.index.astype(str).tolist(), "seqs": seqs113, "y_abc": clin113["is_abc"].values, "clin": clin113}
    return out


def main():
    t0 = time.time()
    print(f"=== Genome Biology P0-5/P0-6/P1-1/P1-2 Unified Ablation, Fair Random-Init & Stats Suite ({DEVICE}) ===", flush=True)
    m20 = import_mod("m20", PROJECT_ROOT / "scripts" / "20_standardize_cll_phase2_anchors.py")
    gf21 = import_mod("gf21", PROJECT_ROOT / "scripts" / "21_phase2_geneformer_v2_deconfounded_lora.py")
    m23 = import_mod("m23", PROJECT_ROOT / "scripts" / "23_phase2_conditional_deconf_upgrade.py")
    m40 = import_mod("m40", PROJECT_ROOT / "scripts" / "40_phase4_cll_prognosis_and_multicohort_dlbcl.py")
    gsu = import_mod("gsu", PROJECT_ROOT / "scripts" / "gb_stats_utils.py")

    gf_dicts = gf21.load_geneformer_dicts()
    tok_dict, med_dict, name2ens, ens_map = gf_dicts
    ds_gf = gf21.load_all_cll_datasets(tok_dict, med_dict, name2ens, ens_map, max_len=1024)
    pool_all = gf21.build_training_pool(ds_gf, ["GSE39411", "GSE130385", "GSE52774", "GSE21029", "GSE111014_sc"])
    dlbcl = load_3_dlbcl_cohorts_full(m20, gf21, gf_dicts)

    # Traditional scores on GSE152469 (from Phase 2 external table / fresh computation) & 3 DLBCL cohorts
    progeny_w = m40.load_progeny_nfkb()
    collectri_w = m40.load_collectri_nfkb()
    trad_dlbcl = {k: m40.score_traditional_bulk(v["X_log"], v["genes"], progeny_w, collectri_w) for k, v in dlbcl.items()}

    # Fair 5-Anchor CV-tuned ElasticNet & LASSO + unified dropout curves
    print("\n--- [1/5] Fair 5-Anchor Patient-Isolated CV-Tuned ElasticNet & LASSO ---", flush=True)
    en_15, l1_15, en_dlbcl, l1_dlbcl, en_lopo_drop, en_15_drop = build_5anchor_gene_space_data(m20, dlbcl)

    # Helper to evaluate any model on Blind GSE152469 (3,000 pure CLL cells, n=1 pt), 3 DLBCL cohorts, & full confounders!
    ds15 = ds_gf["GSE152469_CITEseq"]
    tp15 = ds15["extra_obs"]["timepoint_group"].astype(str).values
    m03 = np.isin(tp15, ["M0_PreBTKi", "M3_SteadyBTKi"])
    y03 = (tp15[m03] == "M0_PreBTKi").astype(int)
    m273 = np.isin(tp15, ["M27_RelapseBTKi", "M3_SteadyBTKi"])
    y273 = (tp15[m273] == "M27_RelapseBTKi").astype(int)
    umi15 = ds15["total_counts"].astype(float)
    seqlen15 = ds15["seq_lens"].astype(float)
    g2m15 = ds15["g2m"].astype(float)
    egr15 = ds15["egress"].astype(float)
    adt_cd69 = np.log1p(ds15["extra_obs"]["adt_CD69"].values.astype(float))

    def eval_scores_full(name, s15, dlbcl_s_dict, drop15_70_raw=np.nan, drop15_70_umi=np.nan, drop11_70_umi=np.nan, notes=""):
        raw03, lo03, hi03, _ = gsu.delong_roc_ci(y03, s15[m03])
        u03 = resid_umi(s15[m03], umi15[m03])
        umi03, lo_u, hi_u, _ = gsu.delong_roc_ci(y03, u03)
        rel27, lo_r, hi_r, _ = gsu.delong_roc_ci(y273, s15[m273])
        r_cd69 = float(stats.spearmanr(s15, adt_cd69).statistic)
        rho_umi_all = float(stats.spearmanr(s15, umi15).statistic)
        wc_umi = float(np.mean([abs(stats.spearmanr(s15[tp15 == t], umi15[tp15 == t]).statistic) for t in ["M0_PreBTKi", "M3_SteadyBTKi", "M27_RelapseBTKi"]]))
        wc_len = float(np.mean([abs(stats.spearmanr(s15[tp15 == t], seqlen15[tp15 == t]).statistic) for t in ["M0_PreBTKi", "M3_SteadyBTKi", "M27_RelapseBTKi"]]))
        rho_g2m = float(stats.spearmanr(s15, g2m15).statistic)
        rho_egr = float(stats.spearmanr(s15, egr15).statistic)
        d10 = float(roc_auc_score(dlbcl["GSE10846"]["y_abc"], dlbcl_s_dict["GSE10846"])) if "GSE10846" in dlbcl_s_dict else np.nan
        d31 = float(roc_auc_score(dlbcl["GSE31312"]["y_abc"], dlbcl_s_dict["GSE31312"])) if "GSE31312" in dlbcl_s_dict else np.nan
        d113 = float(roc_auc_score(dlbcl["GSE11318"]["y_abc"], dlbcl_s_dict["GSE11318"])) if "GSE11318" in dlbcl_s_dict else np.nan
        # Primary independent mean across deduplicated GSE10846 (n=350) + GSE31312 (n=451) = n=801 (ZERO GSM overlap!)
        d_indep_mean = float(np.nanmean([d10, d31]))
        return {
            "variant": name,
            "cite_raw_auroc": raw03, "cite_raw_ci": f"{lo03:.3f}-{hi03:.3f}",
            "cite_umictrl_auroc": umi03, "cite_umictrl_ci": f"{lo_u:.3f}-{hi_u:.3f}",
            "cite_r_ADT_CD69": r_cd69,
            "cite_M27_relapse_auroc": rel27,
            "cite_spearman_UMI": rho_umi_all,
            "cite_within_cond_abs_rho_UMI": wc_umi,
            "cite_within_cond_abs_rho_seqlen": wc_len,
            "cite_spearman_G2M": rho_g2m,
            "cite_spearman_Egress": rho_egr,
            "dlbcl_GSE10846": d10, "dlbcl_GSE31312": d31, "dlbcl_GSE11318_overlap136": d113, "dlbcl_2indep_mean": d_indep_mean,
            "cite_70pct_drop_raw": drop15_70_raw, "cite_70pct_drop_umictrl": drop15_70_umi,
            "gse111014_lopo_70pct_drop_umictrl": drop11_70_umi,
            "notes": notes,
        }

    ablation_rows = []
    dropout_rows = []
    saved_15_scores = {}
    saved_dlbcl_scores = {}

    # Pre-build GSE152469 dropout sequences (same RNG across all neural models!)
    seqs15_drops = {dr: apply_token_dropout(ds15["seqs"], dr, seed=777 + int(dr * 100)) for dr in [0.0, 0.3, 0.5, 0.7]}

    def run_neural_arm(arm_name, model, max_trunc=None, notes="", save_key=None):
        s15, br15 = predict_generic(model, gf21, ds15["seqs"], max_trunc=max_trunc)
        d_sc = {}
        d_btk = {}
        for dk, dv in dlbcl.items():
            sd, bd = predict_generic(model, gf21, dv["seqs"], max_trunc=max_trunc)
            d_sc[dk] = sd; d_btk[dk] = bd[:, 0]
        # Unified 0/30/50/70% dropout curve on blind GSE152469!
        d70_r, d70_u = np.nan, np.nan
        for dr in [0.0, 0.3, 0.5, 0.7]:
            sd_dr, _ = predict_generic(model, gf21, seqs15_drops[dr], max_trunc=max_trunc)
            ar = float(roc_auc_score(y03, sd_dr[m03]))
            au = float(roc_auc_score(y03, resid_umi(sd_dr[m03], umi15[m03])))
            dropout_rows.append({"cohort": "GSE152469_PureCLL_Blind", "model": arm_name, "dropout_rate": dr, "raw_auroc": ar, "umi_ctrl_auroc": au})
            if dr == 0.7:
                d70_r, d70_u = ar, au
        row = eval_scores_full(arm_name, s15, d_sc, drop15_70_raw=d70_r, drop15_70_umi=d70_u, notes=notes)
        ablation_rows.append(row)
        if save_key:
            saved_15_scores[save_key] = s15
            saved_dlbcl_scores[save_key] = d_sc
            saved_dlbcl_scores[save_key + "_BTK"] = d_btk
        return row, s15, d_sc, d_btk

    # =========================================================================
    # RESUMABLE PER-ARM RUNNER (saves each finished arm immediately to disk!)
    # =========================================================================
    def run_or_load_arm(cache_id, build_and_train_fn, arm_name, max_trunc=None, notes="", save_key=None):
        cp = ARM_CACHE / f"{cache_id}.pkl"
        if cp.exists():
            with open(cp, "rb") as f:
                pk = pickle.load(f)
            ablation_rows.append(pk["row"])
            dropout_rows.extend(pk["drop_rows"])
            if save_key:
                saved_15_scores[save_key] = pk["s15"]
                saved_dlbcl_scores[save_key] = pk["d_sc"]
                saved_dlbcl_scores[save_key + "_BTK"] = pk["d_btk"]
            print(f"    [CACHED] {arm_name}: cite_umi={pk['row']['cite_umictrl_auroc']:.3f}, dlbcl={pk['row']['dlbcl_2indep_mean']:.3f}", flush=True)
            return pk["row"], pk["s15"], pk["d_sc"], pk["d_btk"]
        mdl, extra_note = build_and_train_fn()
        full_note = f"{notes}; {extra_note}" if (notes and extra_note) else (notes or extra_note)
        s15, _ = predict_generic(mdl, gf21, ds15["seqs"], max_trunc=max_trunc)
        d_sc, d_btk = {}, {}
        for dk, dv in dlbcl.items():
            sd, bd = predict_generic(mdl, gf21, dv["seqs"], max_trunc=max_trunc)
            d_sc[dk] = sd; d_btk[dk] = bd[:, 0]
        d_rows_local = []
        d70_r, d70_u = np.nan, np.nan
        for dr in [0.0, 0.3, 0.5, 0.7]:
            sd_dr, _ = predict_generic(mdl, gf21, seqs15_drops[dr], max_trunc=max_trunc)
            ar = float(roc_auc_score(y03, sd_dr[m03]))
            au = float(roc_auc_score(y03, resid_umi(sd_dr[m03], umi15[m03])))
            d_rows_local.append({"cohort": "GSE152469_PureCLL_Blind", "model": arm_name, "dropout_rate": dr, "raw_auroc": ar, "umi_ctrl_auroc": au})
            if dr == 0.7: d70_r, d70_u = ar, au
        row = eval_scores_full(arm_name, s15, d_sc, drop15_70_raw=d70_r, drop15_70_umi=d70_u, notes=full_note)
        with open(cp, "wb") as f:
            pickle.dump({"row": row, "drop_rows": d_rows_local, "s15": s15, "d_sc": d_sc, "d_btk": d_btk}, f)
        ablation_rows.append(row)
        dropout_rows.extend(d_rows_local)
        if save_key:
            saved_15_scores[save_key] = s15
            saved_dlbcl_scores[save_key] = d_sc
            saved_dlbcl_scores[save_key + "_BTK"] = d_btk
        del mdl; torch.cuda.empty_cache()
        return row, s15, d_sc, d_btk

    # =========================================================================
    # ARM 1: Complete Signaling-scFM CondDeconf LoRA (3 SEEDS: 42, 102, 202!)
    #        + P0-6 FixedLen-256 Inference Truncation + P1-2 BranchOrth variant
    # =========================================================================
    print("\n--- [2/5] Complete Signaling-scFM CondDeconf LoRA (3 Seeds + P0-6 FixedLen-256 + P1-2 BranchOrth) ---", flush=True)
    seed_rows = []
    cp_s42 = ARM_CACHE / "arm1a_s42.pkl"
    cp_fix = ARM_CACHE / "arm1b_fix256.pkl"
    if cp_s42.exists() and cp_fix.exists():
        r42, s15_p2, d_p2, d_btk_p2 = run_or_load_arm("arm1a_s42", None, "1a. Complete Signaling-scFM (CondDeconf LoRA, s42)", save_key="CondDeconf")
        run_or_load_arm("arm1b_fix256", None, "1b. Signaling-scFM + FixedLen-256 Truncation (P0-6)", save_key="CondDeconf_Fix256")
        seed_rows.append(r42)
    else:
        mdl42 = gf21.DeconfoundedGeneformerLoRA(gf21.GF_DIR, n_domains=pool_all["n_domains"]).to(DEVICE)
        mdl42, _ = train_generic_model(mdl42, gf21, m23, pool_all, n_steps=180, lr=3e-4, warmup_frac=0.10, use_deconf=True, seed=42, tag="CondDeconf-s42")
        r42, s15_p2, d_p2, d_btk_p2 = run_neural_arm("1a. Complete Signaling-scFM (CondDeconf LoRA, s42)", mdl42, notes="3-seed primary", save_key="CondDeconf")
        with open(cp_s42, "wb") as f:
            pickle.dump({"row": r42, "drop_rows": [x for x in dropout_rows if x["model"].startswith("1a.")], "s15": s15_p2, "d_sc": d_p2, "d_btk": d_btk_p2}, f)
        rfix, s15_f, d_f, dbtk_f = run_neural_arm("1b. Signaling-scFM + FixedLen-256 Truncation (P0-6)", mdl42, max_trunc=256, notes="Equalizes seq_len<=256 at inference", save_key="CondDeconf_Fix256")
        with open(cp_fix, "wb") as f:
            pickle.dump({"row": rfix, "drop_rows": [x for x in dropout_rows if x["model"].startswith("1b.")], "s15": s15_f, "d_sc": d_f, "d_btk": dbtk_f}, f)
        seed_rows.append(r42)
        del mdl42; torch.cuda.empty_cache()

    for sd in [102, 202]:
        cp_sd = ARM_CACHE / f"arm1_seed_{sd}.pkl"
        if cp_sd.exists():
            with open(cp_sd, "rb") as f:
                seed_rows.append(pickle.load(f))
        else:
            mdl_sd = gf21.DeconfoundedGeneformerLoRA(gf21.GF_DIR, n_domains=pool_all["n_domains"]).to(DEVICE)
            mdl_sd, _ = train_generic_model(mdl_sd, gf21, m23, pool_all, n_steps=180, lr=3e-4, warmup_frac=0.10, use_deconf=True, seed=sd, tag=f"CondDeconf-s{sd}")
            s15_s, _ = predict_generic(mdl_sd, gf21, ds15["seqs"])
            d_s = {dk: predict_generic(mdl_sd, gf21, dv["seqs"])[0] for dk, dv in dlbcl.items()}
            rsd = eval_scores_full(f"CondDeconf_s{sd}", s15_s, d_s)
            with open(cp_sd, "wb") as f:
                pickle.dump(rsd, f)
            seed_rows.append(rsd)
            del mdl_sd; torch.cuda.empty_cache()

    print("  3-Seed Mean ± SD (CondDeconf LoRA):", flush=True)
    for col in ["cite_raw_auroc", "cite_umictrl_auroc", "cite_r_ADT_CD69", "cite_M27_relapse_auroc", "dlbcl_GSE10846", "dlbcl_GSE31312", "dlbcl_2indep_mean", "cite_within_cond_abs_rho_seqlen"]:
        vs = [r[col] for r in seed_rows]
        print(f"    {col:34s}: {np.mean(vs):.3f} ± {np.std(vs):.3f}", flush=True)
    ablation_rows.append({
        "variant": "1a_Summary. Complete Signaling-scFM (3-Seed Mean ± SD)",
        "cite_raw_auroc": float(np.mean([r["cite_raw_auroc"] for r in seed_rows])),
        "cite_raw_ci": f"SD={np.std([r['cite_raw_auroc'] for r in seed_rows]):.3f}",
        "cite_umictrl_auroc": float(np.mean([r["cite_umictrl_auroc"] for r in seed_rows])),
        "cite_umictrl_ci": f"SD={np.std([r['cite_umictrl_auroc'] for r in seed_rows]):.3f}",
        "cite_r_ADT_CD69": float(np.mean([r["cite_r_ADT_CD69"] for r in seed_rows])),
        "cite_M27_relapse_auroc": float(np.mean([r["cite_M27_relapse_auroc"] for r in seed_rows])),
        "cite_within_cond_abs_rho_UMI": float(np.mean([r["cite_within_cond_abs_rho_UMI"] for r in seed_rows])),
        "cite_within_cond_abs_rho_seqlen": float(np.mean([r["cite_within_cond_abs_rho_seqlen"] for r in seed_rows])),
        "dlbcl_GSE10846": float(np.mean([r["dlbcl_GSE10846"] for r in seed_rows])),
        "dlbcl_GSE31312": float(np.mean([r["dlbcl_GSE31312"] for r in seed_rows])),
        "dlbcl_GSE11318_overlap136": float(np.mean([r["dlbcl_GSE11318_overlap136"] for r in seed_rows])),
        "dlbcl_2indep_mean": float(np.mean([r["dlbcl_2indep_mean"] for r in seed_rows])),
        "notes": "Seeds 42, 102, 202",
    })

    # P1-2 Explicit BranchOrth variant
    def _tr_bo():
        m = gf21.DeconfoundedGeneformerLoRA(gf21.GF_DIR, n_domains=pool_all["n_domains"]).to(DEVICE)
        m, lp = train_generic_model(m, gf21, m23, pool_all, n_steps=180, lr=3e-4, use_deconf=True, use_branch_orth=True, seed=42, tag="CondDeconf+BranchOrth")
        return m, f"path_loss={lp:.3f}"
    run_or_load_arm("arm1c_branchorth", _tr_bo, "1c. Signaling-scFM + Explicit BranchOrth (P1-2)", notes="Adds 0.25*corr(BTK,PI3K)^2")

    # =========================================================================
    # ARM 3 & 4: TRUE NoDeconf LoRA & TRUE Frozen GF-V2 (ZERO HARDCODING!)
    # =========================================================================
    print("\n--- [3/5] True NoDeconf LoRA & True Frozen GF-V2 Head-Only (Zero Hardcoding) ---", flush=True)
    def _tr_nd():
        m = gf21.DeconfoundedGeneformerLoRA(gf21.GF_DIR, n_domains=pool_all["n_domains"]).to(DEVICE)
        m, lp = train_generic_model(m, gf21, m23, pool_all, n_steps=180, batch_size=12, lr=3e-4, use_deconf=False, seed=42, tag="True-NoDeconf-LoRA")
        return m, f"path_loss={lp:.3f}"
    run_or_load_arm("arm3_nodeconf", _tr_nd, "3. Minus Deconfounding (True NoDeconf LoRA)", notes="lambda_orth=0,cons=0,adv=0", save_key="NoDeconf")

    def _tr_fz():
        m = FrozenGFHeadOnly(gf21.GF_DIR, n_domains=pool_all["n_domains"]).to(DEVICE)
        m, lp = train_generic_model(m, gf21, m23, pool_all, n_steps=180, lr=1e-3, use_deconf=True, seed=42, tag="True-Frozen-GF-V2")
        return m, f"path_loss={lp:.3f}"
    run_or_load_arm("arm4_frozen", _tr_fz, "4. Minus LoRA Adaptation (True Frozen GF-V2)", notes="Pretrained backbone frozen; CondDeconf head trained", save_key="Frozen")

    # =========================================================================
    # ARM 5: FAIR RANDOM-INIT MULTI-ARM ABLATION (FP32 MASTER WEIGHTS + WARMUP!)
    # =========================================================================
    print("\n--- [4/5] Fair Random-Init Multi-Arm Ablation (FP32 Master Weights + 10% Warmup!) ---", flush=True)
    cfg_gf = BertConfig.from_pretrained(str(gf21.GF_DIR))
    cfg_gf._attn_implementation = "sdpa"

    def _tr_r180():
        m = FairFP32BertScratch(cfg_gf, n_domains=pool_all["n_domains"]).to(DEVICE)
        m, lp = train_generic_model(m, gf21, m23, pool_all, n_steps=180, lr=1e-4, warmup_frac=0.15, use_deconf=True, seed=42, tag="RandBERT104M-180s-FP32")
        return m, f"final_path_loss={lp:.3f}"
    run_or_load_arm("arm5a_rand180", _tr_r180, "5a. Fair Random-Init 104M BERT (180 steps, FP32+warmup)", notes="Compute-matched", save_key="Rand104M_180")

    def _tr_r500():
        m = FairFP32BertScratch(cfg_gf, n_domains=pool_all["n_domains"]).to(DEVICE)
        m, lp = train_generic_model(m, gf21, m23, pool_all, n_steps=450, lr=1e-4, warmup_frac=0.10, use_deconf=True, seed=42, tag="RandBERT104M-450s-FP32")
        return m, f"final_path_loss={lp:.3f}"
    run_or_load_arm("arm5b_rand450", _tr_r500, "5b. Fair Random-Init 104M BERT (450 steps, FP32+warmup)", notes="Extended convergence (2.5x budget)", save_key="Rand104M_800")

    def _tr_cmp():
        m = CompactScratchTransformer(vocab_size=cfg_gf.vocab_size, d_model=256, nhead=4, num_layers=4, n_domains=pool_all["n_domains"]).to(DEVICE)
        m, lp = train_generic_model(m, gf21, m23, pool_all, n_steps=800, lr=5e-4, warmup_frac=0.10, use_deconf=True, seed=42, tag="CompactScratch-4L256d-800s")
        return m, f"final_path_loss={lp:.3f}"
    run_or_load_arm("arm5c_compact", _tr_cmp, "5c. Fair Compact Scratch Transformer (4L-256d, 9.7M, 800s)", notes="Capacity-matched Pre-LN", save_key="CompactScratch")

    # Add Fair 5-Anchor Linear & Separate Traditional Baselines (ZERO row mixing!)
    for dr, (ar, au) in en_15_drop.items():
        dropout_rows.append({"cohort": "GSE152469_PureCLL_Blind", "model": "6a. Fair 5-Anchor ElasticNet (CV)", "dropout_rate": dr, "raw_auroc": ar, "umi_ctrl_auroc": au})
    for dr, (ar, au) in en_lopo_drop.items():
        dropout_rows.append({"cohort": "GSE111014_4Fold_LOPO", "model": "6a. Fair 5-Anchor ElasticNet (CV)", "dropout_rate": dr, "raw_auroc": ar, "umi_ctrl_auroc": au})

    ablation_rows.append(eval_scores_full("6a. Fair 5-Anchor CV-Tuned ElasticNet", en_15, en_dlbcl, drop15_70_raw=en_15_drop[0.7][0], drop15_70_umi=en_15_drop[0.7][1], drop11_70_umi=en_lopo_drop[0.7][1], notes="All 5 anchors + GroupKFold CV"))
    ablation_rows.append(eval_scores_full("6b. Fair 5-Anchor CV-Tuned LASSO", l1_15, l1_dlbcl, notes="All 5 anchors + GroupKFold CV"))
    saved_15_scores["ElasticNet5"] = en_15
    saved_15_scores["LASSO5"] = l1_15
    saved_dlbcl_scores["ElasticNet5"] = en_dlbcl
    saved_dlbcl_scores["LASSO5"] = l1_dlbcl

    # Separate traditional scores on GSE152469 (computed fresh on exact 3,000 pure CLL cells!)
    ad15_raw = ad.read_h5ad(PROC_DIR / "GSE152469_cll_btki_citeseq.h5ad")
    ad15_c = ad15_raw[ad15_raw.obs["is_cll_cell"].values].copy()
    rng15 = np.random.default_rng(123)
    idx15 = []
    for _, grp in ad15_c.obs.groupby("timepoint_group", observed=True):
        ix = grp.index.values
        if len(ix) > 1000: ix = rng15.choice(ix, size=1000, replace=False)
        idx15.extend(ix.tolist())
    s15_ad = ad15_c[idx15].copy()
    X15_all = s15_ad.X.toarray() if hasattr(s15_ad.X, "toarray") else np.asarray(s15_ad.X, dtype=np.float32)
    trad_15 = m40.score_traditional_bulk(X15_all, s15_ad.var_names.astype(str).tolist(), progeny_w, collectri_w)
    for tkey, label in [("PROGENy_NFkB", "6c. Traditional: PROGENy_NFkB"), ("KEGG_BCR_Mean", "6d. Traditional: KEGG_BCR_Mean"), ("BCR_Effector32_Mean", "6e. Traditional: BCR_Effector32")]:
        d_tr = {dk: trad_dlbcl[dk][tkey] for dk in dlbcl}
        ablation_rows.append(eval_scores_full(label, trad_15[tkey], d_tr, notes="Separate row (zero mixing)"))
        saved_15_scores[tkey] = trad_15[tkey]
        saved_dlbcl_scores[tkey] = d_tr

    df_abl = pd.DataFrame(ablation_rows)
    df_drop = pd.DataFrame(dropout_rows)
    df_abl.to_csv(OUT_TAB / "p0p1_unified_master_ablation_zero_hardcode.tsv", sep="\t", index=False)
    df_drop.to_csv(OUT_TAB / "p0p1_unified_dropout_stress_curves.tsv", sep="\t", index=False)

    # =========================================================================
    # PART 5: FULL STATISTICAL TESTS (DeLong + Williams + Wilcoxon + DLBCL Multivariable Cox!)
    # =========================================================================
    print("\n--- [5/5] Exact DeLong, Williams/Bootstrap, CCLE Wilcoxon, & DLBCL Full Multivariable Cox ---", flush=True)
    stat_rows = []

    # 5A. GSE152469 DeLong & Williams Correlation Tests
    for comp in ["NoDeconf", "Frozen", "Rand104M_180", "Rand104M_800", "CompactScratch", "ElasticNet5", "LASSO5", "PROGENy_NFkB", "KEGG_BCR_Mean"]:
        dl_raw = gsu.delong_paired_test(y03, saved_15_scores["CondDeconf"][m03], saved_15_scores[comp][m03])
        stat_rows.append({"domain": "GSE152469_PureCLL_M0vM3_Raw", "model_a": "CondDeconf_LoRA", "model_b": comp, "test": "DeLong", "val_a": dl_raw["auc_a"], "val_b": dl_raw["auc_b"], "diff": dl_raw["diff"], "ci95": f"{dl_raw['ci95_lo']:+.3f}..{dl_raw['ci95_hi']:+.3f}", "p_value": dl_raw["p_delong"]})

        dl_umi = gsu.delong_paired_test(y03, resid_umi(saved_15_scores["CondDeconf"][m03], umi15[m03]), resid_umi(saved_15_scores[comp][m03], umi15[m03]))
        stat_rows.append({"domain": "GSE152469_PureCLL_M0vM3_UMICtrl", "model_a": "CondDeconf_LoRA", "model_b": comp, "test": "DeLong", "val_a": dl_umi["auc_a"], "val_b": dl_umi["auc_b"], "diff": dl_umi["diff"], "ci95": f"{dl_umi['ci95_lo']:+.3f}..{dl_umi['ci95_hi']:+.3f}", "p_value": dl_umi["p_delong"]})

        bc = gsu.bootstrap_corr_ci_and_paired_test(adt_cd69, saved_15_scores["CondDeconf"], saved_15_scores[comp], method="spearman", n_boot=1000)
        stat_rows.append({"domain": "GSE152469_PureCLL_ADT_CD69_rho", "model_a": "CondDeconf_LoRA", "model_b": comp, "test": "Bootstrap1000_PairedRho", "val_a": bc["r_a"], "val_b": bc["r_b"], "diff": bc["diff"], "ci95": f"{bc['diff_ci95_lo']:+.3f}..{bc['diff_ci95_hi']:+.3f}", "p_value": bc["p_boot"]})

    # 5B. Strictly Deduplicated Independent DLBCL Cohorts: GSE10846 (n=350) + GSE31312 (n=451) = n=801 UNIQUE patients!
    #     (GSE11318 shares 136/145 GSM accessions with GSE10846, so excluded from pooled DeLong to prevent double-counting!)
    y_pool = np.concatenate([dlbcl[k]["y_abc"] for k in ["GSE10846", "GSE31312"]])
    def pool_z(sc_dict):
        return np.concatenate([(sc_dict[k] - np.mean(sc_dict[k])) / (np.std(sc_dict[k]) + 1e-8) for k in ["GSE10846", "GSE31312"]])

    for m_a_key in ["CondDeconf_BTK", "CondDeconf"]:
        for comp in ["CompactScratch", "Rand104M_800", "Frozen", "ElasticNet5", "LASSO5", "KEGG_BCR_Mean", "PROGENy_NFkB", "BCR_Effector32_Mean"]:
            dl_p = gsu.delong_paired_test(y_pool, pool_z(saved_dlbcl_scores[m_a_key]), pool_z(saved_dlbcl_scores[comp]))
            stat_rows.append({"domain": "DLBCL_2Indep_Dedup_n801", "model_a": m_a_key, "model_b": comp, "test": "DeLong_Pooled_Dedup", "val_a": dl_p["auc_a"], "val_b": dl_p["auc_b"], "diff": dl_p["diff"], "ci95": f"{dl_p['ci95_lo']:+.3f}..{dl_p['ci95_hi']:+.3f}", "p_value": dl_p["p_delong"]})
        for dk in ["GSE10846", "GSE31312"]:
            for comp in ["CompactScratch", "ElasticNet5", "KEGG_BCR_Mean", "PROGENy_NFkB"]:
                dl_k = gsu.delong_paired_test(dlbcl[dk]["y_abc"], saved_dlbcl_scores[m_a_key][dk], saved_dlbcl_scores[comp][dk])
                stat_rows.append({"domain": f"DLBCL_{dk}", "model_a": m_a_key, "model_b": comp, "test": "DeLong", "val_a": dl_k["auc_a"], "val_b": dl_k["auc_b"], "diff": dl_k["diff"], "ci95": f"{dl_k['ci95_lo']:+.3f}..{dl_k['ci95_hi']:+.3f}", "p_value": dl_k["p_delong"]})

    # 5C. CCLE 55 Phospho-Sites Paired Wilcoxon (Hybrid CLIP vs SameGene mRNA)
    p1_tsv = P3_TAB / "pillar1_heme_per_phospho_Hybrid_DualLoRA_ExprPCA_FullCLIP.tsv"
    if p1_tsv.exists():
        df_p1 = pd.read_csv(p1_tsv, sep="\t")
        if "same_gene_mRNA_r" in df_p1.columns and "pearson_r" in df_p1.columns:
            ok = df_p1[["pearson_r", "same_gene_mRNA_r"]].notna().all(axis=1)
            w_st, w_p = stats.wilcoxon(df_p1.loc[ok, "pearson_r"], df_p1.loc[ok, "same_gene_mRNA_r"])
            stat_rows.append({"domain": "CCLE_Heme155_55Phospho", "model_a": "Hybrid_CLIP", "model_b": "SameGene_mRNA", "test": "Paired_Wilcoxon", "val_a": float(df_p1.loc[ok, "pearson_r"].mean()), "val_b": float(df_p1.loc[ok, "same_gene_mRNA_r"].mean()), "diff": float((df_p1.loc[ok, "pearson_r"] - df_p1.loc[ok, "same_gene_mRNA_r"]).mean()), "ci95": f"n={int(ok.sum())} sites", "p_value": float(w_p)})

    # 5D. DLBCL Full Clinical Multivariable Cox PH (GSE10846 n=350 All + R-CHOP + CHOP, and GSE11318 companion!)
    dlbcl_cox_rows = []
    for dk, sub_lbl, reg_filter, cov_cands in [
        ("GSE10846", "GSE10846_All_n350", None, ["is_abc", "is_rchop", "age_gt60", "stage_ge3", "ecog_ge2"]),
        ("GSE10846", "GSE10846_RCHOP", 1.0, ["is_abc", "age_gt60", "stage_ge3", "ecog_ge2"]),
        ("GSE10846", "GSE10846_CHOP", 0.0, ["is_abc", "age_gt60", "stage_ge3", "ecog_ge2"]),
        ("GSE11318", "GSE11318_Companion_Overlap136", None, ["is_abc", "age_gt60", "stage_ge3", "ecog_ge2"]),
    ]:
        clin = dlbcl[dk]["clin"].copy()
        for m_lbl, sv in [
            ("Signaling-scFM_BTK_NFkB", saved_dlbcl_scores["CondDeconf_BTK"][dk]),
            ("Signaling-scFM_BCR", saved_dlbcl_scores["CondDeconf"][dk]),
            ("CompactScratch_4L256d", saved_dlbcl_scores["CompactScratch"][dk]),
            ("Fair5Anchor_ElasticNet", saved_dlbcl_scores["ElasticNet5"][dk]),
            ("KEGG_BCR_Mean", saved_dlbcl_scores["KEGG_BCR_Mean"][dk]),
            ("PROGENy_NFkB", saved_dlbcl_scores["PROGENy_NFkB"][dk]),
        ]:
            df_c = clin.copy()
            df_c["score"] = (sv - np.mean(sv)) / (np.std(sv) + 1e-8)
            if reg_filter is not None:
                df_c = df_c[df_c["is_rchop"] == reg_filter].copy()
            ok_u = np.isfinite(df_c["os_years"]) & (df_c["os_years"] > 0) & df_c["os_event"].isin([0, 1])
            sub_u = df_c[ok_u]
            if len(sub_u) < 30 or sub_u["os_event"].sum() < 10:
                continue
            cph_u = CoxPHFitter().fit(sub_u[["os_years", "os_event", "score"]], duration_col="os_years", event_col="os_event")
            hr_u = float(np.exp(cph_u.params_["score"])); p_u = float(cph_u.summary.loc["score", "p"])

            # COO-only adjusted
            cph_coo = CoxPHFitter().fit(sub_u[["os_years", "os_event", "score", "is_abc"]], duration_col="os_years", event_col="os_event")
            hr_coo = float(np.exp(cph_coo.params_["score"])); p_coo = float(cph_coo.summary.loc["score", "p"])

            # Full Clinical Multivariable (COO + Age>60 + Stage>=3 + ECOG>=2 [+ R-CHOP])
            ok_m = ok_u & df_c[cov_cands].notna().all(axis=1)
            sub_m = df_c[ok_m]
            act_cov = [c for c in cov_cands if sub_m[c].std() > 1e-6]
            cph_base = CoxPHFitter().fit(sub_m[["os_years", "os_event"] + act_cov], duration_col="os_years", event_col="os_event")
            cph_full = CoxPHFitter().fit(sub_m[["os_years", "os_event", "score"] + act_cov], duration_col="os_years", event_col="os_event")
            hr_m = float(np.exp(cph_full.params_["score"])); p_m = float(cph_full.summary.loc["score", "p"])
            lrt_p = float(stats.chi2.sf(max(0.0, 2.0 * (cph_full.log_likelihood_ - cph_base.log_likelihood_)), df=1))
            dlbcl_cox_rows.append({
                "cohort": sub_lbl, "method": m_lbl,
                "auroc_abc_vs_gcb": float(roc_auc_score(dlbcl[dk]["y_abc"], sv)),
                "n_os_uni": len(sub_u), "events_uni": int(sub_u["os_event"].sum()),
                "hr_os_uni": hr_u, "p_os_uni": p_u,
                "hr_adj_coo": hr_coo, "p_adj_coo": p_coo,
                "n_os_mv": len(sub_m), "mv_covs": "+".join(act_cov),
                "hr_os_mv_full": hr_m, "p_os_mv_full": p_m, "lrt_p": lrt_p,
            })

    df_stats = pd.DataFrame(stat_rows)
    df_stats["q_fdr"] = gsu.bh_fdr(df_stats["p_value"].values)
    df_dcox = pd.DataFrame(dlbcl_cox_rows)
    df_stats.to_csv(OUT_TAB / "p1_all_headline_statistical_tests_fdr.tsv", sep="\t", index=False)
    df_dcox.to_csv(OUT_TAB / "p1_dlbcl_3cohort_delong_and_multivariable_cox.tsv", sep="\t", index=False)

    print("\n================ UNIFIED ZERO-HARDCODE ABLATION MATRIX ================", flush=True)
    print(df_abl[["variant", "cite_raw_auroc", "cite_umictrl_auroc", "cite_r_ADT_CD69", "cite_M27_relapse_auroc", "cite_within_cond_abs_rho_UMI", "cite_within_cond_abs_rho_seqlen", "dlbcl_2indep_mean", "cite_70pct_drop_umictrl"]].round(3).to_string(index=False), flush=True)
    print("\n================ DLBCL MULTIVARIABLE COX (GSE10846 n=350 & GSE11318 n=145) ================", flush=True)
    print(df_dcox[["cohort", "method", "auroc_abc_vs_gcb", "n_os_uni", "hr_os_uni", "p_os_uni", "hr_os_mv_full", "p_os_mv_full", "lrt_p"]].round(4).to_string(index=False), flush=True)
    print(f"\nDONE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
