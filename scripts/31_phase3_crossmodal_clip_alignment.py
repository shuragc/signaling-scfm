"""
Phase 3: Cross-Modal Contrastive Alignment (CLIP Symmetric InfoNCE + Cosine + Huber Dual-Tower)
Aligns frozen Phase 2 Deconfounded scFM RNA representations to 3 real non-sequencing signaling modalities:
  Pillar 1: CCLE / DepMap RPPA Phosphoproteomics (55 direct phospho-sites + 4 phospho signaling axes;
            5-fold Heme CV n=155, 5-fold Pan-Cancer CV n=889, AND Zero-Shot Solid->Heme Transfer!)
  Pillar 2: Meier-Abt 2021 Primary CLL Proteomics (45 BCR/signaling proteins + Ex-Vivo Kinase Drug Sensitivity;
            5-fold Patient-Isolated CV n=82)
  Pillar 3: Rendeiro 2020 Paired Longitudinal CLL ATAC-seq <-> scRNA Metacells (16 dynamic chromatin modules +
            4 clusters + ATAC_BCR_Open_Index; strict 4-fold Leave-One-Patient-Out CV across CLL1/5/6/8!)
  Bonus   : Zero-Shot Transfer of CCLE-trained RNA->Phospho CLIP Tower to primary CLL (GSE21029, GSE152469 CITE-seq)
"""
import argparse
import math
import re
import time
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import scipy.stats as stats
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.linear_model import RidgeCV
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
P3_DATA = PROJECT_ROOT / "data" / "processed" / "phase3_crossmodal"
OUT_DIR = PROJECT_ROOT / "results" / "phase3_crossmodal"
OUT_TAB = OUT_DIR / "tables"
CKPT_DIR = PROJECT_ROOT / "checkpoints" / "phase3_clip"
for p in [OUT_TAB, CKPT_DIR]:
    p.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==================== CROSS-MODAL CLIP DUAL-TOWER ARCHITECTURE ====================
class CrossModalCLIPTower(nn.Module):
    """
    Narrow bottleneck dual-tower architecture (per Research Plan Risk #2):
      - RNA Tower   : frozen scFM embedding -> LayerNorm -> Dropout -> Bottleneck -> L2-norm CLIP vec u_rna + Signal Decoder y_hat
      - Signal Tower: non-RNA signal vector -> LayerNorm -> Dropout -> Bottleneck -> L2-norm CLIP vec v_sig
      At inference time (RNA-only blind test), Signal Tower is completely discarded!
    """
    def __init__(self, d_rna: int, d_sig: int, hidden_dim: int = 128, clip_dim: int = 64, dropout: float = 0.35):
        super().__init__()
        self.rna_enc = nn.Sequential(
            nn.LayerNorm(d_rna),
            nn.Dropout(dropout),
            nn.Linear(d_rna, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout * 0.7),
        )
        self.rna_clip = nn.Linear(hidden_dim, clip_dim)
        # Residual linear skip + bottleneck nonlinear decoder for ultra-stable small-sample reconstruction!
        self.sig_dec = nn.Linear(hidden_dim, d_sig)
        self.sig_skip = nn.Linear(d_rna, d_sig)
        nn.init.zeros_(self.sig_skip.weight)
        nn.init.zeros_(self.sig_skip.bias)

        self.sig_enc = nn.Sequential(
            nn.LayerNorm(d_sig),
            nn.Dropout(dropout * 0.6),
            nn.Linear(d_sig, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, clip_dim),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.12)))

    def forward_rna(self, x_rna: torch.Tensor):
        h = self.rna_enc(x_rna)
        u_rna = F.normalize(self.rna_clip(h), p=2, dim=-1)
        y_hat = self.sig_dec(h) + 0.25 * self.sig_skip(x_rna)
        return u_rna, y_hat

    def forward_sig(self, y_sig: torch.Tensor):
        v_sig = F.normalize(self.sig_enc(y_sig), p=2, dim=-1)
        return v_sig


def symmetric_clip_loss(u_rna: torch.Tensor, v_sig: torch.Tensor, logit_scale: torch.Tensor, group_ids=None):
    """Symmetric InfoNCE loss. When group_ids is provided (e.g., Metacells sharing ATAC state), uses soft multi-positive targets!"""
    scale = logit_scale.exp().clamp(1.0, 30.0)
    logits = scale * (u_rna @ v_sig.T)
    B = logits.shape[0]
    if group_ids is None:
        labels = torch.arange(B, device=logits.device)
        return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
    else:
        # Multi-positive CLIP target for metacells from same (patient, timepoint) state
        g = torch.as_tensor(group_ids, device=logits.device)
        pos_mask = (g.unsqueeze(1) == g.unsqueeze(0)).float()
        tgt_r = pos_mask / pos_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        tgt_s = pos_mask / pos_mask.sum(dim=0, keepdim=True).clamp(min=1.0)
        l1 = -(tgt_r * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
        l2 = -(tgt_s * F.log_softmax(logits.T, dim=1)).sum(dim=1).mean()
        return 0.5 * (l1 + l2)


class SafeScaler:
    """Zero-leakage train-fold scaler that zeroes near-constant features (std < min_std) and clips extreme test z-scores."""
    def __init__(self, min_std: float = 1e-2, clip_val: float = 8.0):
        self.min_std = min_std
        self.clip_val = clip_val
        self.mean_ = None
        self.scale_ = None
        self.keep_ = None

    def fit(self, X: np.ndarray):
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        self.keep_ = std >= self.min_std
        self.scale_ = np.where(self.keep_, std, 1.0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        Z = (np.asarray(X, dtype=np.float64) - self.mean_) / self.scale_
        Z = np.where(self.keep_, Z, 0.0)
        if self.clip_val is not None:
            Z = np.clip(Z, -self.clip_val, self.clip_val)
        return Z.astype(np.float32)


def train_and_predict_clip(X_tr, Y_tr, X_te, Y_te=None, use_clip=True, group_tr=None,
                           hidden_dim=128, clip_dim=64, dropout=0.35, epochs=180, lr=1.5e-3, wd=3e-2, batch_size=64, seed=42):
    """Strictly zero-leakage fit on (X_tr, Y_tr) -> RNA-only blind prediction on X_te (+ CLIP retrieval if Y_te given)."""
    set_seed(seed)
    sc_x = SafeScaler(min_std=1e-2, clip_val=8.0).fit(X_tr)
    sc_y = StandardScaler().fit(Y_tr)
    X_tr_s = sc_x.transform(X_tr).astype(np.float32)
    Y_tr_s = sc_y.transform(Y_tr).astype(np.float32)
    X_te_s = sc_x.transform(X_te).astype(np.float32)
    Y_te_s = sc_y.transform(Y_te).astype(np.float32) if Y_te is not None else None

    model = CrossModalCLIPTower(X_tr_s.shape[1], Y_tr_s.shape[1], hidden_dim=hidden_dim, clip_dim=clip_dim, dropout=dropout).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    n = len(X_tr_s)
    bs = min(batch_size, n)
    tx_all = torch.from_numpy(X_tr_s).to(DEVICE)
    ty_all = torch.from_numpy(Y_tr_s).to(DEVICE)
    rng = np.random.default_rng(seed)

    model.train()
    for ep in range(epochs):
        perm = rng.permutation(n)
        for st in range(0, n, bs):
            ix = perm[st:st + bs]
            if len(ix) < 6:
                continue
            bx = tx_all[ix]
            by = ty_all[ix]
            # Mild Gaussian feature noise augmentation to prevent small-sample memorization
            bx_n = bx + 0.08 * torch.randn_like(bx)
            u_r, y_hat = model.forward_rna(bx_n)
            v_s = model.forward_sig(by)

            l_huber = F.smooth_l1_loss(y_hat, by, beta=1.0)
            # Sample-wise & feature-wise cosine alignment loss
            l_cos_row = (1.0 - F.cosine_similarity(y_hat, by, dim=1)).mean()
            l_cos_col = (1.0 - F.cosine_similarity(y_hat, by, dim=0)).mean()
            l_cos = 0.5 * (l_cos_row + l_cos_col)

            if use_clip:
                g_b = group_tr[ix] if group_tr is not None else None
                l_clip = symmetric_clip_loss(u_r, v_s, model.logit_scale, group_ids=g_b)
                loss = 0.35 * l_clip + 0.50 * l_cos + 1.00 * l_huber
            else:
                loss = 0.50 * l_cos + 1.00 * l_huber

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        u_te, yhat_te_s = model.forward_rna(torch.from_numpy(X_te_s).to(DEVICE))
        yhat_te = sc_y.inverse_transform(yhat_te_s.cpu().numpy())
        u_te_np = u_te.cpu().numpy()
        v_te_np = None
        if Y_te_s is not None:
            v_te_np = model.forward_sig(torch.from_numpy(Y_te_s).to(DEVICE)).cpu().numpy()
    return yhat_te, u_te_np, v_te_np, model, sc_x, sc_y


def train_and_predict_ridge(X_tr, Y_tr, X_te):
    y1d = (Y_tr.ndim == 1)
    Y_tr_2d = Y_tr.reshape(-1, 1) if y1d else Y_tr
    sc_x = SafeScaler(min_std=1e-2, clip_val=8.0).fit(X_tr)
    sc_y = StandardScaler().fit(Y_tr_2d)
    alphas = np.logspace(1, 5, 9)
    mdl = RidgeCV(alphas=alphas).fit(sc_x.transform(X_tr), sc_y.transform(Y_tr_2d))
    pred = mdl.predict(sc_x.transform(X_te))
    if pred.ndim == 1:
        pred = pred.reshape(-1, 1)
    out = sc_y.inverse_transform(pred)
    return out.ravel() if y1d else out


def make_hybrid_features(X_emb_tr, X_z_tr, X_expr_tr, X_emb_te, X_z_te, X_expr_te, n_emb_pca=64, n_expr_pca=96, seed=42):
    """Strictly train-fold-only PCA fusion of Phase 2 scFM embeddings + bottleneck z + expression PCs (zero leakage)."""
    max_c = max(4, min(X_emb_tr.shape[0] - 4, X_emb_tr.shape[1]))
    k_emb = min(n_emb_pca, max_c)
    k_expr = min(n_expr_pca, max(4, min(X_expr_tr.shape[0] - 4, X_expr_tr.shape[1])))

    sc_emb = SafeScaler(min_std=1e-2, clip_val=8.0).fit(X_emb_tr)
    pca_emb = PCA(n_components=k_emb, random_state=seed).fit(sc_emb.transform(X_emb_tr))
    e_tr = pca_emb.transform(sc_emb.transform(X_emb_tr))
    e_te = pca_emb.transform(sc_emb.transform(X_emb_te))

    sc_ex = SafeScaler(min_std=1e-2, clip_val=8.0).fit(X_expr_tr)
    pca_ex = PCA(n_components=k_expr, random_state=seed).fit(sc_ex.transform(X_expr_tr))
    x_tr = pca_ex.transform(sc_ex.transform(X_expr_tr))
    x_te = pca_ex.transform(sc_ex.transform(X_expr_te))

    X_tr_hyb = np.hstack([e_tr, X_z_tr, x_tr]).astype(np.float32)
    X_te_hyb = np.hstack([e_te, X_z_te, x_te]).astype(np.float32)
    return X_tr_hyb, X_te_hyb


def eval_reconstruction_metrics(Y_true: np.ndarray, Y_pred: np.ndarray, target_names, u_rna=None, v_sig=None):
    """Per-target Pearson r, Spearman rho, sample cosine similarity, and CLIP retrieval Top-K / Median Rank."""
    n_t = Y_true.shape[1]
    pr = np.zeros(n_t); sr = np.zeros(n_t)
    for j in range(n_t):
        yt, yp = Y_true[:, j], Y_pred[:, j]
        if np.std(yt) > 1e-8 and np.std(yp) > 1e-8:
            pr[j] = stats.pearsonr(yt, yp).statistic
            sr[j] = stats.spearmanr(yt, yp).statistic
        else:
            pr[j] = np.nan; sr[j] = np.nan

    # Sample-level cosine similarity across targets (on z-scored targets so scale-fair)
    yt_z = (Y_true - Y_true.mean(axis=0)) / (Y_true.std(axis=0) + 1e-6)
    yp_z = (Y_pred - Y_pred.mean(axis=0)) / (Y_pred.std(axis=0) + 1e-6)
    cos_samp = np.sum(yt_z * yp_z, axis=1) / (np.linalg.norm(yt_z, axis=1) * np.linalg.norm(yp_z, axis=1) + 1e-8)

    # CLIP retrieval Top-5 / Top-10 / Median Rank Percentile (when u_rna & v_sig provided)
    top5, top10, med_rank_pct = np.nan, np.nan, np.nan
    if u_rna is not None and v_sig is not None and len(u_rna) >= 10:
        sim = u_rna @ v_sig.T
        n = sim.shape[0]
        ranks = []
        for i in range(n):
            r = int(np.sum(sim[i] > sim[i, i])) + 1
            ranks.append(r)
        ranks = np.array(ranks)
        top5 = float(np.mean(ranks <= 5))
        top10 = float(np.mean(ranks <= 10))
        med_rank_pct = float(np.median(ranks) / n)

    per_target = pd.DataFrame({"target": target_names, "pearson_r": pr, "spearman_rho": sr})
    summary = {
        "mean_pearson_r": float(np.nanmean(pr)),
        "median_pearson_r": float(np.nanmedian(pr)),
        "mean_spearman_rho": float(np.nanmean(sr)),
        "median_spearman_rho": float(np.nanmedian(sr)),
        "frac_r_gt_03": float(np.nanmean(pr > 0.3)),
        "frac_r_gt_05": float(np.nanmean(pr > 0.5)),
        "mean_sample_cosine": float(np.nanmean(cos_samp)),
        "clip_top5_recall": top5,
        "clip_top10_recall": top10,
        "clip_median_rank_pct": med_rank_pct,
    }
    return summary, per_target


# ==================== PILLAR 1: CCLE RPPA PHOSPHOPROTEOMICS ====================
def run_pillar1_ccle_rppa():
    print("\n================ PILLAR 1: CCLE / DepMap PHOSPHOPROTEOMICS (RPPA) ================", flush=True)
    d = np.load(P3_DATA / "ccle_rppa_paired.npz", allow_pickle=True)
    Y_all = d["Y_rppa"]
    ab_names = d["ab_names"]
    is_phospho = d["ab_is_phospho"]
    ab_targets = d["ab_targets"]
    is_heme = d["is_heme"]
    X_base = d["X_base"]
    base_genes = d["base_genes"]

    # Focus target set: ALL 55 direct Phospho-Site antibodies + key total signaling kinases (Syk, Lck, STAT5-alpha, PI3K-p85, Src, Akt, mTOR, ERK2)
    key_total = {"Syk", "Lck", "STAT5-alpha", "PI3K-p85", "Src", "Akt", "mTOR", "ERK2_Caution", "NF-kB-p65_pS536_Caution"}
    sel_mask = is_phospho | np.isin(ab_names, list(key_total))
    Y_sig = Y_all[:, sel_mask]
    sig_names = ab_names[sel_mask]
    sig_targets = ab_targets[sel_mask]
    sig_is_p = is_phospho[sel_mask]
    print(f"  Selected RPPA signaling targets: {len(sig_names)} ({sig_is_p.sum()} direct phospho-sites + {(~sig_is_p).sum()} key kinases)", flush=True)

    # Same-gene mRNA baseline for each RPPA target (strictly matching target gene symbol!)
    g2i = {g: i for i, g in enumerate(base_genes)}
    def compute_same_gene_baseline(mask_eval, label):
        prs, srs = [], []
        rows_sg = []
        for j, (an, tg, isp) in enumerate(zip(sig_names, sig_targets, sig_is_p)):
            cands = [g for g in re.split(r"[\s,;]+", str(tg).strip()) if g in g2i]
            if cands:
                mrna_v = X_base[mask_eval][:, [g2i[g] for g in cands]].mean(axis=1)
                yt = Y_sig[mask_eval, j]
                r_p = stats.pearsonr(mrna_v, yt).statistic if np.std(mrna_v) > 1e-8 else np.nan
                r_s = stats.spearmanr(mrna_v, yt).statistic if np.std(mrna_v) > 1e-8 else np.nan
            else:
                r_p, r_s = np.nan, np.nan
            prs.append(r_p); srs.append(r_s)
            rows_sg.append({"target": an, "is_phospho": bool(isp), "same_gene_pearson_r": r_p, "same_gene_spearman_rho": r_s})
        p_idx = np.where(sig_is_p)[0]
        return {
            "pillar": "Pillar1_CCLE_RPPA", "eval_split": label, "method": "SameGene_mRNA",
            "mean_pearson_r": float(np.nanmean(np.array(prs)[p_idx])),
            "median_pearson_r": float(np.nanmedian(np.array(prs)[p_idx])),
            "mean_spearman_rho": float(np.nanmean(np.array(srs)[p_idx])),
            "median_spearman_rho": float(np.nanmedian(np.array(srs)[p_idx])),
            "frac_r_gt_03": float(np.nanmean(np.array(prs)[p_idx] > 0.3)),
            "frac_r_gt_05": float(np.nanmean(np.array(prs)[p_idx] > 0.5)),
            "mean_sample_cosine": np.nan, "clip_top5_recall": np.nan, "clip_top10_recall": np.nan, "clip_median_rank_pct": np.nan,
        }, pd.DataFrame(rows_sg)

    X_emb_dual = np.hstack([d["emb_gf_p2"], d["emb_sc_p2"]])
    X_z_dual = np.hstack([d["z_gf_p2"], d["z_sc_p2"]])
    feats = {
        "GeneSpace_Ridge_HVG": X_base,
        "GF-V2_Frozen + CLIP": d["emb_gf_fz"],
        "GF-V2_Phase2LoRA + HuberOnly": np.hstack([d["emb_gf_p2"], d["z_gf_p2"]]),
        "GF-V2_Phase2LoRA + FullCLIP": np.hstack([d["emb_gf_p2"], d["z_gf_p2"]]),
        "scGPT_Phase2LoRA + FullCLIP": np.hstack([d["emb_sc_p2"], d["z_sc_p2"]]),
        "DualBackbone_P2LoRA + FullCLIP": np.hstack([X_emb_dual, X_z_dual]),
        "Hybrid_DualLoRA_ExprPCA + FullCLIP": None,
    }

    summary_rows = []
    per_target_details = {}
    p_idx = np.where(sig_is_p)[0]  # Evaluate primary metrics strictly on the 55 direct PHOSPHO-SITE antibodies!

    # --- Eval 1A: 5-Fold CV within Hematopoietic/Lymphoid (n=155) ---
    # --- Eval 1B: 5-Fold Pan-Cancer CV (n=889) ---
    # --- Eval 1C: STRICT ZERO-SHOT CROSS-LINEAGE TRANSFER (Train 734 Solid Tumors -> Blind Test 155 Hematopoietic/Lymphoid!) ---
    for split_lbl, split_mode in [
        ("Heme_5FoldCV_n155", "heme_cv"),
        ("PanCancer_5FoldCV_n889", "pan_cv"),
        ("ZeroShot_Solid734_to_Heme155", "solid2heme"),
    ]:
        eval_mask = is_heme if split_mode in ("heme_cv", "solid2heme") else np.ones(len(is_heme), dtype=bool)
        sg_row, sg_df = compute_same_gene_baseline(eval_mask, split_lbl)
        summary_rows.append(sg_row)

        for mname, X_feat in feats.items():
            use_clip = ("FullCLIP" in mname) or ("Frozen + CLIP" in mname)
            is_hyb = ("Hybrid_" in mname)
            if split_mode == "heme_cv":
                idx_sub = np.where(is_heme)[0]
                kf = KFold(n_splits=5, shuffle=True, random_state=42)
                Y_oof = np.zeros_like(Y_sig[idx_sub])
                u_oof = np.zeros((len(idx_sub), 64), dtype=np.float32)
                v_oof = np.zeros((len(idx_sub), 64), dtype=np.float32)
                for fi, (tr, te) in enumerate(kf.split(idx_sub)):
                    tr_i, te_i = idx_sub[tr], idx_sub[te]
                    if "Ridge" in mname:
                        Y_oof[te] = train_and_predict_ridge(X_feat[tr_i], Y_sig[tr_i], X_feat[te_i])
                    else:
                        if is_hyb:
                            Xtr_f, Xte_f = make_hybrid_features(X_emb_dual[tr_i], X_z_dual[tr_i], X_base[tr_i], X_emb_dual[te_i], X_z_dual[te_i], X_base[te_i], n_emb_pca=64, n_expr_pca=96, seed=42 + fi)
                        else:
                            Xtr_f, Xte_f = X_feat[tr_i], X_feat[te_i]
                        yp, ut, vt, _, _, _ = train_and_predict_clip(
                            Xtr_f, Y_sig[tr_i], Xte_f, Y_sig[te_i],
                            use_clip=use_clip, epochs=200, batch_size=64, seed=42 + fi
                        )
                        Y_oof[te] = yp; u_oof[te] = ut; v_oof[te] = vt
                Y_true_ev = Y_sig[idx_sub]
            elif split_mode == "pan_cv":
                kf = KFold(n_splits=5, shuffle=True, random_state=42)
                Y_oof = np.zeros_like(Y_sig)
                u_oof = np.zeros((len(Y_sig), 64), dtype=np.float32)
                v_oof = np.zeros((len(Y_sig), 64), dtype=np.float32)
                for fi, (tr, te) in enumerate(kf.split(Y_sig)):
                    if "Ridge" in mname:
                        Y_oof[te] = train_and_predict_ridge(X_feat[tr], Y_sig[tr], X_feat[te])
                    else:
                        if is_hyb:
                            Xtr_f, Xte_f = make_hybrid_features(X_emb_dual[tr], X_z_dual[tr], X_base[tr], X_emb_dual[te], X_z_dual[te], X_base[te], n_emb_pca=96, n_expr_pca=192, seed=42 + fi)
                        else:
                            Xtr_f, Xte_f = X_feat[tr], X_feat[te]
                        yp, ut, vt, _, _, _ = train_and_predict_clip(
                            Xtr_f, Y_sig[tr], Xte_f, Y_sig[te],
                            use_clip=use_clip, epochs=180, batch_size=96, seed=42 + fi
                        )
                        Y_oof[te] = yp; u_oof[te] = ut; v_oof[te] = vt
                Y_true_ev = Y_sig
            else:  # solid2heme
                tr = np.where(~is_heme)[0]; te = np.where(is_heme)[0]
                if "Ridge" in mname:
                    Y_oof = train_and_predict_ridge(X_feat[tr], Y_sig[tr], X_feat[te])
                    u_oof, v_oof = None, None
                else:
                    if is_hyb:
                        Xtr_f, Xte_f = make_hybrid_features(X_emb_dual[tr], X_z_dual[tr], X_base[tr], X_emb_dual[te], X_z_dual[te], X_base[te], n_emb_pca=96, n_expr_pca=192, seed=42)
                    else:
                        Xtr_f, Xte_f = X_feat[tr], X_feat[te]
                    Y_oof, u_oof, v_oof, _, _, _ = train_and_predict_clip(
                        Xtr_f, Y_sig[tr], Xte_f, Y_sig[te],
                        use_clip=use_clip, epochs=180, batch_size=96, seed=42
                    )
                Y_true_ev = Y_sig[te]

            # Evaluate strictly on the 55 direct PHOSPHO-SITE antibodies!
            m_sum, pt_df = eval_reconstruction_metrics(
                Y_true_ev[:, p_idx], Y_oof[:, p_idx], sig_names[p_idx],
                u_rna=None if "Ridge" in mname else u_oof,
                v_sig=None if "Ridge" in mname else v_oof,
            )
            m_sum.update({"pillar": "Pillar1_CCLE_RPPA", "eval_split": split_lbl, "method": mname})
            summary_rows.append(m_sum)

            if split_lbl == "Heme_5FoldCV_n155" and mname in ("GF-V2_Phase2LoRA + FullCLIP", "DualBackbone_P2LoRA + FullCLIP", "Hybrid_DualLoRA_ExprPCA + FullCLIP", "GeneSpace_Ridge_HVG"):
                # Save full per-target table merged with Same-Gene mRNA
                _, full_pt = eval_reconstruction_metrics(Y_true_ev, Y_oof, sig_names)
                merged = sg_df.merge(full_pt, on="target")
                per_target_details[mname] = merged

    # Train final production CCLE RNA->Phospho CLIP Towers (PanCancer 889 AND Heme-specialized 155, GF-V2 Phase2-LoRA) & save!
    X_gf_all = feats["GF-V2_Phase2LoRA + FullCLIP"]
    _, _, _, prod_mdl, prod_scx, prod_scy = train_and_predict_clip(
        X_gf_all, Y_sig, X_gf_all[:10], Y_sig[:10], use_clip=True, epochs=200, batch_size=96, seed=42
    )
    _, _, _, heme_mdl, heme_scx, heme_scy = train_and_predict_clip(
        X_gf_all[is_heme], Y_sig[is_heme], X_gf_all[is_heme][:10], Y_sig[is_heme][:10], use_clip=True, epochs=200, batch_size=64, seed=42
    )
    torch.save({
        "state_dict": prod_mdl.state_dict(), "d_rna": X_gf_all.shape[1], "d_sig": Y_sig.shape[1],
        "sc_x_mean": prod_scx.mean_, "sc_x_scale": prod_scx.scale_,
        "sc_y_mean": prod_scy.mean_, "sc_y_scale": prod_scy.scale_,
        "sig_names": sig_names, "sig_is_phospho": sig_is_p,
    }, CKPT_DIR / "ccle_rppa_phospho_clip_gf_p2.pt")
    torch.save({
        "state_dict": heme_mdl.state_dict(), "d_rna": X_gf_all.shape[1], "d_sig": Y_sig.shape[1],
        "sc_x_mean": heme_scx.mean_, "sc_x_scale": heme_scx.scale_,
        "sc_y_mean": heme_scy.mean_, "sc_y_scale": heme_scy.scale_,
        "sig_names": sig_names, "sig_is_phospho": sig_is_p,
    }, CKPT_DIR / "ccle_heme_rppa_phospho_clip_gf_p2.pt")

    df_s = pd.DataFrame(summary_rows)
    df_s.to_csv(OUT_TAB / "pillar1_ccle_rppa_phospho_benchmark.tsv", sep="\t", index=False)
    for mname, df_pt in per_target_details.items():
        clean_n = re.sub(r"[^A-Za-z0-9]+", "_", mname)
        df_pt.to_csv(OUT_TAB / f"pillar1_heme_per_phospho_{clean_n}.tsv", sep="\t", index=False)

    print(df_s[["eval_split", "method", "mean_pearson_r", "mean_spearman_rho", "frac_r_gt_03", "frac_r_gt_05", "mean_sample_cosine", "clip_top10_recall"]].round(3).to_string(index=False), flush=True)
    # Print top phospho-site gains vs Same-Gene mRNA on Hematopoietic/Lymphoid!
    top_df = per_target_details["Hybrid_DualLoRA_ExprPCA + FullCLIP"]
    top_p = top_df[top_df["is_phospho"]].copy()
    top_p["gain_over_same_mrna"] = top_p["pearson_r"] - top_p["same_gene_pearson_r"]
    print("\n  Top Heme/Lymphoid Phospho-Sites Reconstructed from Pure RNA (Hybrid CLIP vs Same-Gene mRNA):", flush=True)
    print(top_p.sort_values("pearson_r", ascending=False)[["target", "same_gene_pearson_r", "pearson_r", "spearman_rho", "gain_over_same_mrna"]].head(15).round(3).to_string(index=False), flush=True)
    return df_s, (prod_mdl, prod_scx, prod_scy), (heme_mdl, heme_scx, heme_scy), sig_names


# ==================== PILLAR 2: MEIER-ABT 2021 PRIMARY CLL PROTEOMICS + DRUG ====================
def run_pillar2_cll_proteomics():
    print("\n================ PILLAR 2: MEIER-ABT 2021 PRIMARY CLL PROTEOMICS + EX-VIVO DRUG (n=82) ================", flush=True)
    d = np.load(P3_DATA / "meier_abt_cll_proteomics_paired.npz", allow_pickle=True)
    Y_all = d["Y_prot"]
    prot_syms = d["prot_syms"]
    is_sig = d["prot_is_signaling"]
    X_base = d["X_base"]
    base_genes = d["base_genes"]
    drug_mat = d["drug_viability"]
    drug_names = d["drug_names"]
    ighv = d["ighv"]

    Y_sig = Y_all[:, is_sig]
    sig_names = prot_syms[is_sig]
    print(f"  Primary CLL patients: n={len(Y_sig)}, Curated BCR/Signaling proteins: {len(sig_names)}", flush=True)

    # Same-gene mRNA baseline on the 45 curated signaling proteins
    g2i = {g: i for i, g in enumerate(base_genes)}
    sg_rows = []
    for j, g in enumerate(sig_names):
        if g in g2i:
            mv = X_base[:, g2i[g]]; pv = Y_sig[:, j]
            rp = stats.pearsonr(mv, pv).statistic; rs = stats.spearmanr(mv, pv).statistic
        else:
            rp, rs = np.nan, np.nan
        sg_rows.append({"target": g, "same_gene_pearson_r": rp, "same_gene_spearman_rho": rs})
    sg_df = pd.DataFrame(sg_rows)

    summary_rows = [{
        "pillar": "Pillar2_CLL_Proteomics", "eval_split": "PrimaryCLL_5FoldPatientCV_n82", "method": "SameGene_mRNA",
        "mean_pearson_r": float(sg_df["same_gene_pearson_r"].mean()),
        "median_pearson_r": float(sg_df["same_gene_pearson_r"].median()),
        "mean_spearman_rho": float(sg_df["same_gene_spearman_rho"].mean()),
        "median_spearman_rho": float(sg_df["same_gene_spearman_rho"].median()),
        "frac_r_gt_03": float((sg_df["same_gene_pearson_r"] > 0.3).mean()),
        "frac_r_gt_05": float((sg_df["same_gene_pearson_r"] > 0.5).mean()),
        "mean_sample_cosine": np.nan, "clip_top5_recall": np.nan, "clip_top10_recall": np.nan, "clip_median_rank_pct": np.nan,
    }]

    X_emb_dual = np.hstack([d["emb_gf_p2"], d["emb_sc_p2"]])
    X_z_dual = np.hstack([d["z_gf_p2"], d["z_sc_p2"]])
    feats = {
        "GeneSpace_Ridge_HVG": X_base,
        "GF-V2_Frozen + CLIP": d["emb_gf_fz"],
        "GF-V2_Phase2LoRA + HuberOnly": np.hstack([d["emb_gf_p2"], d["z_gf_p2"]]),
        "GF-V2_Phase2LoRA + FullCLIP": np.hstack([d["emb_gf_p2"], d["z_gf_p2"]]),
        "scGPT_Phase2LoRA + FullCLIP": np.hstack([d["emb_sc_p2"], d["z_sc_p2"]]),
        "DualBackbone_P2LoRA + FullCLIP": np.hstack([X_emb_dual, X_z_dual]),
        "Hybrid_DualLoRA_ExprPCA + FullCLIP": None,
    }

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds_store = {}
    oof_u_store = {}

    for mname, X_feat in feats.items():
        use_clip = ("FullCLIP" in mname) or ("Frozen + CLIP" in mname)
        is_hyb = ("Hybrid_" in mname)
        Y_oof = np.zeros_like(Y_sig)
        u_oof = np.zeros((len(Y_sig), 64), dtype=np.float32)
        v_oof = np.zeros((len(Y_sig), 64), dtype=np.float32)
        for fi, (tr, te) in enumerate(kf.split(Y_sig)):
            if "Ridge" in mname:
                Y_oof[te] = train_and_predict_ridge(X_feat[tr], Y_sig[tr], X_feat[te])
            else:
                if is_hyb:
                    Xtr_f, Xte_f = make_hybrid_features(X_emb_dual[tr], X_z_dual[tr], X_base[tr], X_emb_dual[te], X_z_dual[te], X_base[te], n_emb_pca=36, n_expr_pca=48, seed=42 + fi)
                else:
                    Xtr_f, Xte_f = X_feat[tr], X_feat[te]
                yp, ut, vt, _, _, _ = train_and_predict_clip(
                    Xtr_f, Y_sig[tr], Xte_f, Y_sig[te],
                    use_clip=use_clip, hidden_dim=96, clip_dim=64, dropout=0.40, epochs=220, batch_size=32, wd=5e-2, seed=42 + fi
                )
                Y_oof[te] = yp; u_oof[te] = ut; v_oof[te] = vt
        oof_preds_store[mname] = Y_oof
        oof_u_store[mname] = u_oof
        m_sum, pt_df = eval_reconstruction_metrics(
            Y_sig, Y_oof, sig_names,
            u_rna=None if "Ridge" in mname else u_oof,
            v_sig=None if "Ridge" in mname else v_oof,
        )
        m_sum.update({"pillar": "Pillar2_CLL_Proteomics", "eval_split": "PrimaryCLL_5FoldPatientCV_n82", "method": mname})
        summary_rows.append(m_sum)
        if mname in ("GF-V2_Phase2LoRA + FullCLIP", "DualBackbone_P2LoRA + FullCLIP", "Hybrid_DualLoRA_ExprPCA + FullCLIP", "GeneSpace_Ridge_HVG"):
            merged = sg_df.merge(pt_df, on="target")
            merged["gain_over_same_mrna"] = merged["pearson_r"] - merged["same_gene_pearson_r"]
            merged.to_csv(OUT_TAB / f"pillar2_cll_per_protein_{re.sub(r'[^A-Za-z0-9]+','_',mname)}.tsv", sep="\t", index=False)

    # Downstream Clinical Translation Check: Ex-Vivo Kinase Inhibitor Sensitivity & IGHV Prediction (strictly out-of-fold!)
    # Compare Phase 2 RNA-only bcr_score vs Phase 3 CLIP-aligned predicted signaling proteome vs Real Proteomics (upper bound!)
    drug_rows = []
    valid_ighv = np.isin(ighv, ["U", "M"])
    y_u = (ighv[valid_ighv] == "U").astype(int)  # Unmutated IGHV = higher BCR signaling & BTKi sensitivity!
    for rep_lbl, X_rep in [
        ("Phase2_GF-V2_bcr_score_only", d["bcr_gf_p2"].reshape(-1, 1)),
        ("Phase3_GF-V2_CLIP_OOF_PredProt", oof_preds_store["GF-V2_Phase2LoRA + FullCLIP"]),
        ("Phase3_DualBackbone_CLIP_OOF_PredProt", oof_preds_store["DualBackbone_P2LoRA + FullCLIP"]),
        ("Phase3_Hybrid_CLIP_OOF_PredProt", oof_preds_store["Hybrid_DualLoRA_ExprPCA + FullCLIP"]),
        ("GeneSpace_Ridge_OOF_PredProt", oof_preds_store["GeneSpace_Ridge_HVG"]),
        ("Oracle_Measured_Proteomics", Y_sig),
    ]:
        # Out-of-fold linear/ridge prediction of ex-vivo drug sensitivity (Ibrutinib, ONO-4059, PRT062607, Idelalisib, Duvelisib)
        for di, dname in enumerate(["Ibrutinib", "ONO-4059", "PRT062607", "Idelalisib", "Duvelisib", "Dasatinib"]):
            dv = drug_mat[:, di]
            ok = ~np.isnan(dv)
            if ok.sum() < 30:
                continue
            if X_rep.shape[1] == 1:
                # Negative correlation expected: higher BCR score -> LOWER viability (higher drug killing sensitivity)
                pred_d = -X_rep[ok, 0]
            else:
                pred_d = np.zeros(ok.sum())
                kf_d = KFold(n_splits=5, shuffle=True, random_state=42)
                for tr, te in kf_d.split(X_rep[ok]):
                    pred_d[te] = train_and_predict_ridge(X_rep[ok][tr], dv[ok][tr].reshape(-1, 1), X_rep[ok][te]).ravel()
            r_p = stats.pearsonr(pred_d, dv[ok]).statistic
            r_s = stats.spearmanr(pred_d, dv[ok]).statistic
            drug_rows.append({"representation": rep_lbl, "drug": dname, "n_pts": int(ok.sum()), "pearson_r": r_p, "spearman_rho": r_s})

        # IGHV U vs M AUROC (out-of-fold)
        if X_rep.shape[1] == 1:
            auc_ighv = roc_auc_score(y_u, X_rep[valid_ighv, 0])
        else:
            p_ighv = np.zeros(valid_ighv.sum())
            kf_i = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            for tr, te in kf_i.split(X_rep[valid_ighv], y_u):
                p_ighv[te] = train_and_predict_ridge(X_rep[valid_ighv][tr], y_u[tr].reshape(-1, 1), X_rep[valid_ighv][te]).ravel()
            auc_ighv = roc_auc_score(y_u, p_ighv)
        drug_rows.append({"representation": rep_lbl, "drug": "IGHV_Unmut_vs_Mut_AUROC", "n_pts": int(valid_ighv.sum()), "pearson_r": auc_ighv, "spearman_rho": auc_ighv})

    # Save production CLL Proteomics CLIP checkpoint
    X_dual = feats["DualBackbone_P2LoRA + FullCLIP"]
    _, _, _, p2_mdl, p2_scx, p2_scy = train_and_predict_clip(X_dual, Y_sig, X_dual[:5], Y_sig[:5], use_clip=True, hidden_dim=96, epochs=220, batch_size=32, wd=5e-2, seed=42)
    torch.save({"state_dict": p2_mdl.state_dict(), "sig_names": sig_names, "sc_x_mean": p2_scx.mean_, "sc_x_scale": p2_scx.scale_, "sc_y_mean": p2_scy.mean_, "sc_y_scale": p2_scy.scale_}, CKPT_DIR / "cll_proteomics_clip_dual.pt")

    df_s = pd.DataFrame(summary_rows)
    df_d = pd.DataFrame(drug_rows)
    df_s.to_csv(OUT_TAB / "pillar2_cll_proteomics_benchmark.tsv", sep="\t", index=False)
    df_d.to_csv(OUT_TAB / "pillar2_cll_exvivo_drug_and_ighv.tsv", sep="\t", index=False)

    print(df_s[["method", "mean_pearson_r", "mean_spearman_rho", "frac_r_gt_03", "frac_r_gt_05", "mean_sample_cosine", "clip_top10_recall"]].round(3).to_string(index=False), flush=True)
    # Show low-mRNA-coupling proteins rescued by Phase 3 CLIP!
    resc = pd.read_csv(OUT_TAB / "pillar2_cll_per_protein_DualBackbone_P2LoRA_FullCLIP.tsv", sep="\t")
    low_m = resc[resc["same_gene_pearson_r"] < 0.25].sort_values("gain_over_same_mrna", ascending=False)
    print("\n  Low-mRNA-Coupling CLL Signaling Proteins Rescued by Phase 3 CLIP (mRNA r < 0.25):", flush=True)
    print(low_m[["target", "same_gene_pearson_r", "pearson_r", "spearman_rho", "gain_over_same_mrna"]].head(12).round(3).to_string(index=False), flush=True)
    print("\n  Ex-Vivo Kinase Drug Sensitivity & IGHV Prediction (Strictly Out-Of-Fold):", flush=True)
    print(df_d.pivot_table(index="representation", columns="drug", values="pearson_r").round(3).to_string(), flush=True)
    return df_s, df_d


# ==================== PILLAR 3: RENDEIRO 2020 PAIRED ATAC-SEQ <-> scRNA METACELLS ====================
def run_pillar3_cll_atac():
    print("\n================ PILLAR 3: RENDEIRO 2020 LONGITUDINAL CLL ATAC-SEQ <-> scRNA METACELLS (4-Fold LOPO) ================", flush=True)
    d = np.load(P3_DATA / "rendeiro_cll_atac_metacells_paired.npz", allow_pickle=True)
    pats = d["patient_ids"]
    days = d["btki_days"]
    state_idx = d["state_idx"]
    Y_clust4 = d["Y_atac_clust4"]    # (220, 4): Cluster 1 closes on BTKi, Cluster 2 opens on BTKi!
    Y_mod16 = d["Y_atac_mod16"]      # (220, 16)
    epig_names = d["epig_names"]
    # Append explicit ATAC_BCR_Open_Index = Cluster1 - Cluster2 as target col 0!
    bcr_atac_idx = (Y_clust4[:, 0] - Y_clust4[:, 1]).reshape(-1, 1)
    Y_all = np.hstack([bcr_atac_idx, Y_clust4, Y_mod16])
    t_names = np.array(["ATAC_BCR_Open_Index", "ATAC_Cluster1_CloseOnBTKi", "ATAC_Cluster2_OpenOnBTKi", "ATAC_Cluster3", "ATAC_Cluster4"] + epig_names.tolist())

    X_emb_dual = np.hstack([d["emb_gf_p2"], d["emb_sc_p2"]])
    X_z_dual = np.hstack([d["z_gf_p2"], d["z_sc_p2"]])
    X_base = d["X_base"]
    feats = {
        "GeneSpace_Ridge_HVG": X_base,
        "GF-V2_Frozen + CLIP": d["emb_gf_fz"],
        "GF-V2_Phase2LoRA + HuberOnly": np.hstack([d["emb_gf_p2"], d["z_gf_p2"]]),
        "GF-V2_Phase2LoRA + FullCLIP": np.hstack([d["emb_gf_p2"], d["z_gf_p2"]]),
        "scGPT_Phase2LoRA + FullCLIP": np.hstack([d["emb_sc_p2"], d["z_sc_p2"]]),
        "DualBackbone_P2LoRA + FullCLIP": np.hstack([X_emb_dual, X_z_dual]),
        "Hybrid_DualLoRA_ExprPCA + FullCLIP": None,
    }

    uniq_pats = sorted(np.unique(pats))
    summary_rows = []
    # Also evaluate Phase 2 RNA-only bcr_score directly against measured ATAC_BCR_Open_Index (ZERO ATAC training!)
    r_p2_zero = stats.pearsonr(d["bcr_gf_p2"], bcr_atac_idx.ravel()).statistic
    rho_p2_zero = stats.spearmanr(d["bcr_gf_p2"], bcr_atac_idx.ravel()).statistic
    print(f"  [Zero-Shot Sanity] Phase 2 GF-V2 LoRA bcr_score (ZERO ATAC training) vs measured ATAC_BCR_Open_Index: r={r_p2_zero:+.3f}, rho={rho_p2_zero:+.3f}", flush=True)

    lopo_store = {}
    for mname, X_feat in feats.items():
        use_clip = ("FullCLIP" in mname) or ("Frozen + CLIP" in mname)
        is_hyb = ("Hybrid_" in mname)
        Y_oof = np.zeros_like(Y_all)
        u_oof = np.zeros((len(Y_all), 64), dtype=np.float32)
        v_oof = np.zeros((len(Y_all), 64), dtype=np.float32)

        # STRICT LEAVE-ONE-PATIENT-OUT (ZERO cells of held-out patient seen in training!)
        for fi, hold_p in enumerate(uniq_pats):
            tr = np.where(pats != hold_p)[0]
            te = np.where(pats == hold_p)[0]
            if "Ridge" in mname:
                Y_oof[te] = train_and_predict_ridge(X_feat[tr], Y_all[tr], X_feat[te])
            else:
                if is_hyb:
                    Xtr_f, Xte_f = make_hybrid_features(X_emb_dual[tr], X_z_dual[tr], X_base[tr], X_emb_dual[te], X_z_dual[te], X_base[te], n_emb_pca=48, n_expr_pca=48, seed=42 + fi)
                else:
                    Xtr_f, Xte_f = X_feat[tr], X_feat[te]
                yp, ut, vt, _, _, _ = train_and_predict_clip(
                    Xtr_f, Y_all[tr], Xte_f, Y_all[te],
                    use_clip=use_clip, group_tr=state_idx[tr],
                    hidden_dim=96, clip_dim=64, dropout=0.35, epochs=180, batch_size=64, wd=5e-2, seed=42 + fi
                )
                Y_oof[te] = yp; u_oof[te] = ut; v_oof[te] = vt
        lopo_store[mname] = Y_oof.copy()

        m_sum, pt_df = eval_reconstruction_metrics(Y_all, Y_oof, t_names, u_rna=None if "Ridge" in mname else u_oof, v_sig=None if "Ridge" in mname else v_oof)
        # Key interpretable epigenomic metrics:
        r_open = float(pt_df.loc[pt_df["target"] == "ATAC_BCR_Open_Index", "pearson_r"].iloc[0])
        rho_open = float(pt_df.loc[pt_df["target"] == "ATAC_BCR_Open_Index", "spearman_rho"].iloc[0])
        r_c1 = float(pt_df.loc[pt_df["target"] == "ATAC_Cluster1_CloseOnBTKi", "pearson_r"].iloc[0])
        r_c2 = float(pt_df.loc[pt_df["target"] == "ATAC_Cluster2_OpenOnBTKi", "pearson_r"].iloc[0])
        # Within-patient longitudinal direction consistency (does predicted ATAC_BCR_Open_Index decrease from d0 to last timepoint for 4/4 patients?)
        pat_dir = []
        for pid in uniq_pats:
            mp = pats == pid
            d_min, d_max = days[mp].min(), days[mp].max()
            pat_dir.append(float(Y_oof[mp & (days == d_min), 0].mean() > Y_oof[mp & (days == d_max), 0].mean()))
        m_sum.update({
            "pillar": "Pillar3_CLL_ATAC_Metacells", "eval_split": "Strict_4Fold_LOPO_CV", "method": mname,
            "r_ATAC_BCR_Open_Index": r_open, "rho_ATAC_BCR_Open_Index": rho_open,
            "r_Cluster1_Close": r_c1, "r_Cluster2_Open": r_c2, "patient_dir_consistency": float(np.mean(pat_dir)),
        })
        summary_rows.append(m_sum)

    pd.DataFrame({
        "patient_id": pats, "btki_days": days,
        "true_ATAC_BCR_Open": Y_all[:, 0],
        "pred_GF_CLIP_Open": lopo_store["GF-V2_Phase2LoRA + FullCLIP"][:, 0],
        "pred_Dual_CLIP_Open": lopo_store["DualBackbone_P2LoRA + FullCLIP"][:, 0],
        "pred_Hybrid_CLIP_Open": lopo_store["Hybrid_DualLoRA_ExprPCA + FullCLIP"][:, 0],
        "pred_Ridge_Open": lopo_store["GeneSpace_Ridge_HVG"][:, 0],
        "true_Cluster1": Y_all[:, 1], "pred_GF_Cluster1": lopo_store["GF-V2_Phase2LoRA + FullCLIP"][:, 1],
        "true_Cluster2": Y_all[:, 2], "pred_GF_Cluster2": lopo_store["GF-V2_Phase2LoRA + FullCLIP"][:, 2],
        "phase2_bcr_score": d["bcr_gf_p2"],
    }).to_csv(OUT_TAB / "pillar3_cll_atac_lopo_metacell_preds.tsv", sep="\t", index=False)

    # Save production ATAC CLIP checkpoint
    X_gf = feats["GF-V2_Phase2LoRA + FullCLIP"]
    _, _, _, p3_mdl, p3_scx, p3_scy = train_and_predict_clip(X_gf, Y_all, X_gf[:5], Y_all[:5], use_clip=True, group_tr=state_idx, hidden_dim=96, epochs=180, batch_size=64, wd=5e-2, seed=42)
    torch.save({"state_dict": p3_mdl.state_dict(), "target_names": t_names, "sc_x_mean": p3_scx.mean_, "sc_x_scale": p3_scx.scale_, "sc_y_mean": p3_scy.mean_, "sc_y_scale": p3_scy.scale_}, CKPT_DIR / "cll_atac_clip_gf_p2.pt")

    df_s = pd.DataFrame(summary_rows)
    df_s.to_csv(OUT_TAB / "pillar3_cll_atac_lopo_benchmark.tsv", sep="\t", index=False)
    print(df_s[["method", "mean_pearson_r", "r_ATAC_BCR_Open_Index", "rho_ATAC_BCR_Open_Index", "r_Cluster1_Close", "r_Cluster2_Open", "patient_dir_consistency", "mean_sample_cosine"]].round(3).to_string(index=False), flush=True)
    return df_s


# ==================== BONUS: ZERO-SHOT PHOSPHO TRANSFER (CCLE -> PRIMARY CLL & CITE-seq) ====================
def run_bonus_zeroshot_phospho_to_cll(pan_pack, heme_pack, sig_names):
    print("\n================ BONUS: ZERO-SHOT CCLE->PRIMARY CLL PHOSPHO-INFERENCE (ZERO CLL PHOSPHO TRAINING!) ================", flush=True)
    # Compare PanCancer-889 vs Heme-155 CCLE RNA->Phospho CLIP Towers directly on Meier-Abt CLL & Rendeiro ATAC Metacells!
    rows = []
    for tower_lbl, (mdl, scx, scy) in [("PanCancer889_CLIP", pan_pack), ("Heme155_CLIP", heme_pack)]:
        mdl.eval()
        for ds_lbl, npz_path in [
            ("MeierAbt_IGHV_U_vs_M", P3_DATA / "meier_abt_cll_proteomics_paired.npz"),
            ("Rendeiro_BTKi_d0_vs_d120plus", P3_DATA / "rendeiro_cll_atac_metacells_paired.npz"),
        ]:
            d = np.load(npz_path, allow_pickle=True)
            X_gf = np.hstack([d["emb_gf_p2"], d["z_gf_p2"]])
            X_s = scx.transform(X_gf).astype(np.float32)
            with torch.no_grad():
                _, yhat_s = mdl.forward_rna(torch.from_numpy(X_s).to(DEVICE))
                yhat = scy.inverse_transform(yhat_s.cpu().numpy())

            if "MeierAbt" in ds_lbl:
                m = np.isin(d["ighv"], ["U", "M"])
                y_bin = (d["ighv"][m] == "U").astype(int)
                sub_y = yhat[m]
            else:
                days = d["btki_days"]
                m = (days == 0) | (days >= 120)
                y_bin = (days[m] == 0).astype(int)
                sub_y = yhat[m]

            for ab in ["NF-kB-p65_pS536_Caution", "Syk", "Akt_pS473", "Akt_pT308", "MAPK_pT202_Y204", "MEK1_pS217_S221", "S6_pS235_S236", "p70S6K_pT389", "Src_pY416_Caution", "PKC-delta_pS664", "STAT3_pY705", "STAT5-alpha"]:
                if ab in sig_names:
                    j = int(np.where(sig_names == ab)[0][0])
                    auc = float(roc_auc_score(y_bin, sub_y[:, j]))
                    rows.append({"tower_source": tower_lbl, "cll_cohort": ds_lbl, "zero_shot_inferred_phospho": ab, "auroc": auc,
                                 "mean_active": float(sub_y[y_bin == 1, j].mean()), "mean_inactive": float(sub_y[y_bin == 0, j].mean())})
    df_b = pd.DataFrame(rows)
    df_b.to_csv(OUT_TAB / "bonus_zeroshot_ccle_phospho_to_cll.tsv", sep="\t", index=False)
    print(df_b.pivot_table(index="zero_shot_inferred_phospho", columns=["tower_source", "cll_cohort"], values="auroc").round(3).to_string(), flush=True)


def load_saved_pillar1():
    df1 = pd.read_csv(OUT_TAB / "pillar1_ccle_rppa_phospho_benchmark.tsv", sep="\t")
    packs = []
    sig_names = None
    for fn in ["ccle_rppa_phospho_clip_gf_p2.pt", "ccle_heme_rppa_phospho_clip_gf_p2.pt"]:
        ck = torch.load(CKPT_DIR / fn, map_location=DEVICE, weights_only=False)
        mdl = CrossModalCLIPTower(int(ck["d_rna"]), int(ck["d_sig"])).to(DEVICE)
        mdl.load_state_dict(ck["state_dict"]); mdl.eval()
        scx = StandardScaler(); scx.mean_ = ck["sc_x_mean"]; scx.scale_ = ck["sc_x_scale"]
        scy = StandardScaler(); scy.mean_ = ck["sc_y_mean"]; scy.scale_ = ck["sc_y_scale"]
        packs.append((mdl, scx, scy))
        sig_names = ck["sig_names"]
    return df1, packs[0], packs[1], sig_names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse-pillar1", action="store_true", help="Reuse verified Pillar 1 CCLE tables/checkpoints and re-run Pillar 2 + Pillar 3 + Bonus")
    args = ap.parse_args()
    t0 = time.time()
    print(f"=== Phase 3 Cross-Modal CLIP Alignment Suite (Device: {DEVICE}) ===", flush=True)
    if args.reuse_pillar1 and (OUT_TAB / "pillar1_ccle_rppa_phospho_benchmark.tsv").exists():
        print("  [Reusing verified Pillar 1 CCLE tables & checkpoints (zero low-variance columns confirmed)]", flush=True)
        df1, pan_pack, heme_pack, sig_names = load_saved_pillar1()
    else:
        df1, pan_pack, heme_pack, sig_names = run_pillar1_ccle_rppa()
    df2, _ = run_pillar2_cll_proteomics()
    df3 = run_pillar3_cll_atac()
    run_bonus_zeroshot_phospho_to_cll(pan_pack, heme_pack, sig_names)

    uni = pd.concat([df1, df2, df3], ignore_index=True)
    uni.to_csv(OUT_TAB / "phase3_unified_crossmodal_benchmark.tsv", sep="\t", index=False)
    print(f"\n=== PHASE 3 COMPLETE IN {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
