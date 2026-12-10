"""
Phase 1 Zero-Shot scFM Evaluation & Contextual Attention Probe: scGPT (whole-human 33M)
Runs natively in PyTorch on RTX 5090 (bf16, ZERO flash-attn dependency):
  - Loads official tdc/scGPT (scGPT_human) safetensors + wanglab/scGPT-human 60,697 vocab.json
  - Verifies 100% state_dict parameter loading (prints missing/unexpected keys)
  - Part A: Frozen scGPT zero-shot embeddings (CLS + mean-pooled gene tokens) on GSE21029 & GSE111014:
      * Patient-isolated LOPO CV linear probes
      * UMI-residualized AUROC & confounder leakage audit
      * Cross-Context Zero-Shot Transfer (GSE21029 <-> GSE111014) vs Geneformer-V2 & LASSO
  - Part B: Explicit 12-layer x 8-head Contextual TF/Kinase <-> Target Attention Probe
"""
import os
import json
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
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import roc_auc_score, average_precision_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = PROJECT_ROOT / "data" / "processed"
PRIOR_DIR = PROJECT_ROOT / "data" / "non_sequencing" / "priors_regulons_motifs"
SCGPT_DIR = Path(os.environ.get("SIGNALING_SCFM_SCGPT_DIR", str(Path.home() / "models" / "scfm" / "scGPT_human")))

OUT_DIR = PROJECT_ROOT / "results" / "phase1_scfm_zeroshot"
OUT_TAB = OUT_DIR / "tables"
OUT_EMB = OUT_DIR / "embeddings"
for p in [OUT_TAB, OUT_EMB]:
    p.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

BCR_TFS = ["NFKB1", "RELA", "REL", "RELB", "IRF4", "MYC", "NFATC1", "NFATC2", "EGR1", "FOS", "JUN", "FOXO1"]
BCR_UPSTREAM_KINASES = ["BTK", "SYK", "CD79A", "CD79B", "BLNK", "PLCG2", "PIK3CD", "LYN", "CARD11"]
BCR_POS_EFFECTORS = [
    "CCL3", "CCL4", "EGR1", "EGR2", "EGR3", "MYC", "CCND2", "BCL2A1",
    "IRF4", "CD83", "CD69", "ICAM1", "CD86", "NFKB2", "RELB", "BIRC3",
    "TRAF1", "MARCKS", "IL4I1", "JUNB", "FOSB", "FOS", "JUN", "IER2",
    "IER3", "NR4A1", "NR4A2", "NR4A3", "PIM2", "PIM3", "GADD45B", "BTG2",
]


class PurePyTorchScGPT(nn.Module):
    """Exact architectural match to tdc/scGPT (bowang-lab/scGPT whole-human) with optional attention output."""

    def __init__(self, vocab_size=60697, embsize=512, d_hid=512, nlayers=12, nhead=8, pad_token_id=60694):
        super().__init__()
        self.pad_token_id = pad_token_id
        self.nlayers = nlayers
        self.gene_encoder = nn.ModuleDict({
            "embedding": nn.Embedding(vocab_size, embsize, padding_idx=pad_token_id),
            "enc_norm": nn.LayerNorm(embsize),
        })
        self.value_encoder = nn.ModuleDict({
            "linear1": nn.Linear(1, embsize),
            "linear2": nn.Linear(embsize, embsize),
            "norm": nn.LayerNorm(embsize),
            "dropout": nn.Dropout(0.0),
        })
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=embsize,
                nhead=nhead,
                dim_feedforward=d_hid,
                dropout=0.0,
                activation="relu",
                batch_first=True,
            ),
            num_layers=nlayers,
        )

    def encode_inputs(self, input_ids: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        g_emb = self.gene_encoder["enc_norm"](self.gene_encoder["embedding"](input_ids))
        v = values.unsqueeze(-1)
        v_emb = self.value_encoder["linear1"](v)
        v_emb = F.leaky_relu(v_emb)
        v_emb = self.value_encoder["linear2"](v_emb)
        v_emb = self.value_encoder["norm"](v_emb)
        return g_emb + v_emb

    def forward_embeddings(self, input_ids: torch.Tensor, values: torch.Tensor, pad_mask: torch.Tensor):
        """Fast forward returning CLS & mean-pooled gene embeddings (L12)."""
        x = self.encode_inputs(input_ids, values)
        h = self.transformer(x, src_key_padding_mask=pad_mask)
        cls_emb = h[:, 0, :]
        # Mean over non-pad gene tokens (exclude position 0 CLS)
        valid = (~pad_mask).float()
        valid[:, 0] = 0.0
        denom = valid.sum(dim=1, keepdim=True).clamp(min=1.0)
        mean_emb = (h * valid.unsqueeze(-1)).sum(dim=1) / denom
        # L2 normalize cell embedding (official scGPT practice)
        cls_emb = F.normalize(cls_emb, p=2, dim=-1)
        mean_emb = F.normalize(mean_emb, p=2, dim=-1)
        return mean_emb, cls_emb

    def forward_with_attentions(self, input_ids: torch.Tensor, values: torch.Tensor, pad_mask: torch.Tensor):
        """Explicit layer-by-layer forward capturing head-averaged attention weights (12, B, L, L)."""
        x = self.encode_inputs(input_ids, values)
        attns = []
        for layer in self.transformer.layers:
            # Post-norm standard PyTorch TransformerEncoderLayer
            attn_out, attn_w = layer.self_attn(
                x, x, x,
                key_padding_mask=pad_mask,
                need_weights=True,
                average_attn_weights=True,
            )
            attns.append(attn_w)
            x = layer.norm1(x + attn_out)
            ff = layer.linear2(layer.dropout(layer.activation(layer.linear1(x))))
            x = layer.norm2(x + ff)
        return x, attns


def load_scgpt_model():
    with open(SCGPT_DIR / "vocab.json", "r", encoding="utf-8") as f:
        vocab = json.load(f)
    with open(SCGPT_DIR / "config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
    pad_id = int(vocab.get("<pad>", cfg.get("pad_token_id", 0)))
    cls_id = int(vocab["<cls>"])

    sd = load_safetensors(str(SCGPT_DIR / "model.safetensors"))
    # Filter to encoder/transformer keys (ignore expr_decoder for zero-shot embeddings & attention)
    enc_keys = {k: v for k, v in sd.items() if k.startswith(("gene_encoder.", "value_encoder.", "transformer."))}
    print(f"scGPT safetensors total keys={len(sd)}, encoder+transformer keys={len(enc_keys)}")

    model = PurePyTorchScGPT(
        vocab_size=cfg["vocab_size"],
        embsize=cfg["embsize"],
        d_hid=cfg["d_hid"],
        nlayers=cfg["nlayers"],
        nhead=cfg["nhead"],
        pad_token_id=pad_id,
    )
    missing, unexpected = model.load_state_dict(enc_keys, strict=False)
    print(f"scGPT load_state_dict: missing={missing}, unexpected={unexpected}")
    assert len(missing) == 0, f"Missing scGPT encoder weights: {missing}"
    model = model.to(DEVICE).to(torch.bfloat16)
    model.eval()
    return model, vocab, cls_id, pad_id


def bin_expression_row(vals: np.ndarray, n_bins: int = 51, rng=None) -> np.ndarray:
    """Official scGPT per-cell quantile binning of non-zero expression into [1..n_bins-1] with tie-breaking."""
    if len(vals) == 0:
        return vals.astype(np.float32)
    edges = np.quantile(vals, np.linspace(0.0, 1.0, n_bins - 1))
    left = np.digitize(vals, edges, right=False)
    right = np.digitize(vals, edges, right=True)
    if rng is None:
        rng = np.random.default_rng(0)
    # Official scGPT _digitize: uniform integer in [right, left] when edges tie (e.g., 10x UMI=1)
    lo = np.minimum(right, left)
    hi = np.maximum(right, left)
    binned = lo + np.floor(rng.random(len(vals)) * (hi - lo + 1)).astype(np.int64)
    return np.clip(binned, 1, n_bins - 1).astype(np.float32)


def tokenize_scgpt(X_expr, gene_names, vocab, cls_id, max_genes=1200, priority_genes=None, seed=42):
    """Tokenize matrix (samples/cells x genes) using scGPT vocab + official 51-bin continuous expression."""
    rng = np.random.default_rng(seed)
    col_idx = []
    tok_ids = []
    is_priority = []
    prio_set = set(priority_genes) if priority_genes else set()
    seen_tok = set()
    for i, g in enumerate(gene_names):
        if g in vocab:
            tid = int(vocab[g])
            if tid not in seen_tok:
                seen_tok.add(tid)
                col_idx.append(i)
                tok_ids.append(tid)
                is_priority.append(g in prio_set)
    col_idx = np.array(col_idx, dtype=np.int64)
    tok_arr = np.array(tok_ids, dtype=np.int64)
    prio_arr = np.array(is_priority, dtype=bool)
    is_sparse = sp.issparse(X_expr)
    X_sub = X_expr[:, col_idx]

    seqs_ids, seqs_vals = [], []
    for i in range(X_sub.shape[0]):
        row = X_sub[i].toarray().ravel() if is_sparse else np.asarray(X_sub[i], dtype=np.float64).ravel()
        nz = np.nonzero(row > 0)[0]
        if len(nz) == 0:
            seqs_ids.append(np.array([cls_id], dtype=np.int64))
            seqs_vals.append(np.array([0.0], dtype=np.float32))
            continue
        if len(nz) > max_genes:
            # Keep priority BCR genes that are expressed + highest-expressed genes up to max_genes
            nz_prio = nz[prio_arr[nz]]
            nz_other = nz[~prio_arr[nz]]
            n_rem = max(0, max_genes - len(nz_prio))
            if len(nz_other) > n_rem:
                top_o = nz_other[np.argsort(-row[nz_other])[:n_rem]]
            else:
                top_o = nz_other
            sel = np.concatenate([nz_prio, top_o])
        else:
            sel = nz
        vals_b = bin_expression_row(row[sel], n_bins=51, rng=rng)
        ids = np.empty(len(sel) + 1, dtype=np.int64)
        vals = np.empty(len(sel) + 1, dtype=np.float32)
        ids[0] = cls_id
        vals[0] = 0.0
        ids[1:] = tok_arr[sel]
        vals[1:] = vals_b
        seqs_ids.append(ids)
        seqs_vals.append(vals)
    return seqs_ids, seqs_vals, len(col_idx)


@torch.no_grad()
def extract_scgpt_embeddings(model, seqs_ids, seqs_vals, pad_id, batch_size=32):
    n = len(seqs_ids)
    emb_dim = model.gene_encoder["embedding"].embedding_dim
    emb_mean = np.zeros((n, emb_dim), dtype=np.float32)
    emb_cls = np.zeros((n, emb_dim), dtype=np.float32)
    order = np.argsort([len(s) for s in seqs_ids])

    for start in range(0, n, batch_size):
        idx = order[start:start + batch_size]
        max_l = max(len(seqs_ids[j]) for j in idx)
        inp = torch.full((len(idx), max_l), pad_id, dtype=torch.long, device=DEVICE)
        val = torch.full((len(idx), max_l), -2.0, dtype=torch.bfloat16, device=DEVICE)
        pad_mask = torch.ones((len(idx), max_l), dtype=torch.bool, device=DEVICE)
        for bi, j in enumerate(idx):
            L = len(seqs_ids[j])
            inp[bi, :L] = torch.from_numpy(seqs_ids[j])
            val[bi, :L] = torch.from_numpy(seqs_vals[j]).to(torch.bfloat16)
            pad_mask[bi, :L] = False
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            m_e, c_e = model.forward_embeddings(inp, val, pad_mask)
        emb_mean[idx] = m_e.float().cpu().numpy()
        emb_cls[idx] = c_e.float().cpu().numpy()
    return emb_mean, emb_cls


def residualize_umi(scores: np.ndarray, total_counts: np.ndarray) -> np.ndarray:
    log_u = np.log1p(total_counts.astype(float))
    X = np.column_stack([np.ones_like(log_u), log_u])
    beta, _, _, _ = np.linalg.lstsq(X, scores.astype(float), rcond=None)
    return scores - X @ beta


def evaluate_embedding_probes(emb21, y21, p21, emb11_sc, y11_sc, p11_sc, obs11_sc, emb11_pb, y11_pb, p11_pb, tag: str):
    logo = LeaveOneGroupOut()
    rows = []

    oof21 = np.zeros(len(y21))
    for tr, te in logo.split(emb21, y21, p21):
        if len(np.unique(y21[tr])) < 2:
            continue
        sc = StandardScaler().fit(emb21[tr])
        clf = LogisticRegression(C=0.1, max_iter=1000, random_state=42).fit(sc.transform(emb21[tr]), y21[tr])
        oof21[te] = clf.decision_function(sc.transform(emb21[te]))
    rows.append({
        "model": tag, "eval_mode": "InCohort_LOPO", "anchor": "GSE21029_LN_vs_PB",
        "auroc": roc_auc_score(y21, oof21), "auprc": average_precision_score(y21, oof21),
        "auroc_umi_resid": np.nan, "spearman_UMI": np.nan, "spearman_G2M": np.nan,
        "spearman_CXCR4_CD5": np.nan, "patient_batch_R2": np.nan,
        "patient_dir_consistency": np.mean([oof21[(p21==pid)&(y21==1)].mean() > oof21[(p21==pid)&(y21==0)].mean()
                                            for pid in np.unique(p21) if ((p21==pid)&(y21==1)).any() and ((p21==pid)&(y21==0)).any()]),
    })

    oof11 = np.zeros(len(y11_sc))
    for tr, te in logo.split(emb11_sc, y11_sc, p11_sc):
        sc = StandardScaler().fit(emb11_sc[tr])
        clf = LogisticRegression(C=0.1, max_iter=1000, random_state=42).fit(sc.transform(emb11_sc[tr]), y11_sc[tr])
        oof11[te] = clf.decision_function(sc.transform(emb11_sc[te]))
    oof11_resid = residualize_umi(oof11, obs11_sc["total_counts"].values)
    grand = oof11.mean()
    ss_tot = np.sum((oof11 - grand)**2) + 1e-12
    ss_bet = sum(((p11_sc == pid).sum() * (oof11[p11_sc == pid].mean() - grand)**2) for pid in np.unique(p11_sc))
    rows.append({
        "model": tag, "eval_mode": "InCohort_LOPO", "anchor": "GSE111014_CLL_d0_vs_d120plus",
        "auroc": roc_auc_score(y11_sc, oof11), "auprc": average_precision_score(y11_sc, oof11),
        "auroc_umi_resid": roc_auc_score(y11_sc, oof11_resid),
        "spearman_UMI": stats.spearmanr(oof11, obs11_sc["total_counts"].values).statistic,
        "spearman_G2M": stats.spearmanr(oof11, obs11_sc["G2M_score"].values).statistic,
        "spearman_CXCR4_CD5": stats.spearmanr(oof11, obs11_sc["cxcr4_cd5_egress_index"].values).statistic,
        "patient_batch_R2": ss_bet / ss_tot,
        "patient_dir_consistency": np.mean([oof11[(p11_sc==pid)&(y11_sc==1)].mean() > oof11[(p11_sc==pid)&(y11_sc==0)].mean() for pid in np.unique(p11_sc)]),
    })

    sc21 = StandardScaler().fit(emb21)
    clf21 = LogisticRegression(C=0.1, max_iter=1000, random_state=42).fit(sc21.transform(emb21), y21)
    for align_lbl, sc_eval_sc, sc_eval_pb in [
        ("TargetZNorm", StandardScaler().fit(emb11_sc), StandardScaler().fit(emb11_pb)),
        ("SourceScaler", sc21, sc21),
    ]:
        pred_sc = clf21.decision_function(sc_eval_sc.transform(emb11_sc))
        pred_sc_resid = residualize_umi(pred_sc, obs11_sc["total_counts"].values)
        pred_pb = clf21.decision_function(sc_eval_pb.transform(emb11_pb))
        grand_p = pred_sc.mean()
        ss_tot_p = np.sum((pred_sc - grand_p)**2) + 1e-12
        ss_bet_p = sum(((p11_sc == pid).sum() * (pred_sc[p11_sc == pid].mean() - grand_p)**2) for pid in np.unique(p11_sc))
        rows.append({
            "model": tag, "eval_mode": f"CrossContext_Train21029_Test111014sc_{align_lbl}", "anchor": "GSE111014_CLL_d0_vs_d120plus",
            "auroc": roc_auc_score(y11_sc, pred_sc), "auprc": average_precision_score(y11_sc, pred_sc),
            "auroc_umi_resid": roc_auc_score(y11_sc, pred_sc_resid),
            "spearman_UMI": stats.spearmanr(pred_sc, obs11_sc["total_counts"].values).statistic,
            "spearman_G2M": stats.spearmanr(pred_sc, obs11_sc["G2M_score"].values).statistic,
            "spearman_CXCR4_CD5": stats.spearmanr(pred_sc, obs11_sc["cxcr4_cd5_egress_index"].values).statistic,
            "patient_batch_R2": ss_bet_p / ss_tot_p,
            "patient_dir_consistency": np.mean([pred_sc[(p11_sc==pid)&(y11_sc==1)].mean() > pred_sc[(p11_sc==pid)&(y11_sc==0)].mean() for pid in np.unique(p11_sc)]),
        })
        rows.append({
            "model": tag, "eval_mode": f"CrossContext_Train21029_Test111014pb_{align_lbl}", "anchor": "GSE111014_Pseudobulk_d0_vs_d120plus",
            "auroc": roc_auc_score(y11_pb, pred_pb), "auprc": average_precision_score(y11_pb, pred_pb),
            "auroc_umi_resid": np.nan, "spearman_UMI": np.nan, "spearman_G2M": np.nan,
            "spearman_CXCR4_CD5": np.nan, "patient_batch_R2": np.nan,
            "patient_dir_consistency": np.mean([pred_pb[(p11_pb==pid)&(y11_pb==1)].mean() > pred_pb[(p11_pb==pid)&(y11_pb==0)].mean() for pid in np.unique(p11_pb)]),
        })

    sc11 = StandardScaler().fit(emb11_sc)
    clf11 = LogisticRegression(C=0.1, max_iter=1000, random_state=42).fit(sc11.transform(emb11_sc), y11_sc)
    for align_lbl, sc_eval_21 in [("TargetZNorm", StandardScaler().fit(emb21)), ("SourceScaler", sc11)]:
        pred21 = clf11.decision_function(sc_eval_21.transform(emb21))
        rows.append({
            "model": tag, "eval_mode": f"CrossContext_Train111014_Test21029_{align_lbl}", "anchor": "GSE21029_LN_vs_PB",
            "auroc": roc_auc_score(y21, pred21), "auprc": average_precision_score(y21, pred21),
            "auroc_umi_resid": np.nan, "spearman_UMI": np.nan, "spearman_G2M": np.nan,
            "spearman_CXCR4_CD5": np.nan, "patient_batch_R2": np.nan,
            "patient_dir_consistency": np.mean([pred21[(p21==pid)&(y21==1)].mean() > pred21[(p21==pid)&(y21==0)].mean()
                                                for pid in np.unique(p21) if ((p21==pid)&(y21==1)).any() and ((p21==pid)&(y21==0)).any()]),
        })
    return pd.DataFrame(rows)


@torch.no_grad()
def run_scgpt_attention_probe(model, seqs_ids, seqs_vals, labels_bin, sample_ids, patient_ids, vocab, dor_map, anchor_name: str):
    reg_list = BCR_TFS + BCR_UPSTREAM_KINASES
    reg_toks = {g: int(vocab[g]) for g in reg_list if g in vocab}
    eff_toks = {int(vocab[g]) for g in BCR_POS_EFFECTORS if g in vocab}
    all_bcr_toks = set(reg_toks.values()) | eff_toks
    tf_dor_toks = {tf: {int(vocab[t]) for t in dor_map[tf] if t in vocab and t != tf} for tf in BCR_TFS if tf in dor_map}
    rng = np.random.default_rng(123)

    pair_records = []
    layer_records = []
    print(f"[{anchor_name}] Running scGPT explicit 12-layer Attention probe on {len(seqs_ids)} samples/cells...")
    for idx_s in range(len(seqs_ids)):
        s_ids = seqs_ids[idx_s]
        s_vals = seqs_vals[idx_s]
        L = len(s_ids)
        if L < 30:
            continue
        pos_map = {int(tok): pos for pos, tok in enumerate(s_ids)}
        present_regs = {g: pos_map[tid] for g, tid in reg_toks.items() if tid in pos_map}
        if not present_regs:
            continue
        present_eff_pos = [pos_map[tid] for tid in eff_toks if tid in pos_map]
        bg_cands = [p for p in range(1, L) if int(s_ids[p]) not in all_bcr_toks]
        if len(bg_cands) < 20:
            continue
        bg_pos = rng.choice(bg_cands, size=min(60, len(bg_cands)), replace=False)

        inp = torch.from_numpy(s_ids).unsqueeze(0).to(DEVICE)
        val = torch.from_numpy(s_vals).unsqueeze(0).to(DEVICE).to(torch.bfloat16)
        pad_mask = torch.zeros((1, L), dtype=torch.bool, device=DEVICE)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, attns = model.forward_with_attentions(inp, val, pad_mask)
        # attns: list of 12 tensors (1, L, L)
        att_stack = torch.stack([a[0].float() for a in attns], dim=0)  # (12, L, L)
        att_sym = 0.5 * (att_stack + att_stack.transpose(1, 2)) * float(L)
        att_np = att_sym.cpu().numpy()
        att_late = att_np[6:].mean(axis=0)

        for reg_gene, rpos in present_regs.items():
            bg_late = float(att_late[rpos, bg_pos].mean())
            eff_pos_clean = [p for p in present_eff_pos if p != rpos]
            eff_late = float(att_late[rpos, eff_pos_clean].mean()) if len(eff_pos_clean) >= 3 else np.nan
            dor_pos = [pos_map[tid] for tid in tf_dor_toks.get(reg_gene, set()) if tid in pos_map and pos_map[tid] != rpos]
            dor_late = float(att_late[rpos, dor_pos].mean()) if len(dor_pos) >= 3 else np.nan

            pair_records.append({
                "anchor": anchor_name, "sample_id": sample_ids[idx_s], "patient_id": patient_ids[idx_s],
                "label_active": int(labels_bin[idx_s]), "seq_len": L, "regulator": reg_gene,
                "reg_type": "TF" if reg_gene in BCR_TFS else "Upstream_Kinase",
                "n_eff_present": len(eff_pos_clean), "n_dor_present": len(dor_pos),
                "attn_late_eff": eff_late, "attn_late_dor": dor_late, "attn_late_bg": bg_late,
                "eff_vs_bg_ratio": (eff_late / (bg_late + 1e-8)) if np.isfinite(eff_late) else np.nan,
                "dor_vs_bg_ratio": (dor_late / (bg_late + 1e-8)) if np.isfinite(dor_late) else np.nan,
                "eff_minus_bg": (eff_late - bg_late) if np.isfinite(eff_late) else np.nan,
                "dor_minus_bg": (dor_late - bg_late) if np.isfinite(dor_late) else np.nan,
            })
            if len(eff_pos_clean) >= 5:
                for lyr in range(12):
                    val_eff = float(att_np[lyr, rpos, eff_pos_clean].mean())
                    val_bg = float(att_np[lyr, rpos, bg_pos].mean())
                    val_dor = float(att_np[lyr, rpos, dor_pos].mean()) if len(dor_pos) >= 3 else np.nan
                    layer_records.append({
                        "anchor": anchor_name, "layer": lyr + 1, "label_active": int(labels_bin[idx_s]),
                        "regulator": reg_gene, "reg_type": "TF" if reg_gene in BCR_TFS else "Upstream_Kinase",
                        "eff_minus_bg": val_eff - val_bg,
                        "dor_minus_bg": (val_dor - val_bg) if np.isfinite(val_dor) else np.nan,
                    })
        if (idx_s + 1) % 80 == 0:
            print(f"  processed {idx_s + 1}/{len(seqs_ids)}...")
    return pd.DataFrame(pair_records), pd.DataFrame(layer_records)


def main():
    print(f"=== Phase 1 scGPT (whole-human) Zero-Shot & Attention Probe (Device: {DEVICE}) ===")
    model, vocab, cls_id, pad_id = load_scgpt_model()
    dor_df = pd.read_csv(PRIOR_DIR / "dorothea_human_decoupler.tsv", sep="\t")
    dor_map = dor_df.groupby("source")["target"].apply(set).to_dict()
    prio_genes = set(BCR_TFS + BCR_UPSTREAM_KINASES + BCR_POS_EFFECTORS)

    # 1. GSE21029
    ad21 = ad.read_h5ad(PROC_DIR / "GSE21029_cll_ln_bm_pb.h5ad")
    X21_df = pd.DataFrame(ad21.X, index=ad21.obs_names, columns=ad21.var_names)
    obs21 = ad21.obs.copy()
    obs21["pat_comp"] = obs21["patient_id"].astype(str) + "__" + obs21["compartment"].astype(str)
    X21_col = X21_df.groupby(obs21["pat_comp"]).mean()
    meta21 = obs21.groupby("pat_comp")[["patient_id", "compartment"]].first().loc[X21_col.index]
    m21 = meta21["compartment"].isin(["LN", "PB"]).values
    X21_lnpb = X21_col.loc[m21]
    meta21_lnpb = meta21.loc[m21]
    y21 = (meta21_lnpb["compartment"] == "LN").astype(int).values
    p21 = meta21_lnpb["patient_id"].values

    # Part A uses 100% pathway-blind tokenization (priority_genes=None); max_genes=1535 matches config max_seq_len=1536
    s21_ids, s21_vals, n_map21 = tokenize_scgpt(X21_lnpb.values, X21_lnpb.columns.tolist(), vocab, cls_id, max_genes=1535, priority_genes=None)
    # Part B attention probe on dense microarray ensures queried BCR regulators/effectors are present in window
    s21_att_ids, s21_att_vals, _ = tokenize_scgpt(X21_lnpb.values, X21_lnpb.columns.tolist(), vocab, cls_id, max_genes=1535, priority_genes=prio_genes)
    print(f"GSE21029 mapped to scGPT vocab: {n_map21}/{X21_lnpb.shape[1]} genes, seq len={np.median([len(s) for s in s21_ids]):.0f}")

    # 2. GSE111014 (exact same 4,419 balanced isolated CLL cells!)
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
    y11_sc = (cll_bal.obs["timepoint_group"] == "d0_PreBTKi").astype(int).values
    p11_sc = cll_bal.obs["patient_id"].values

    s11_ids, s11_vals, n_map11 = tokenize_scgpt(cll_bal.X, cll_bal.var_names.tolist(), vocab, cls_id, max_genes=1535, priority_genes=None)
    lens11 = np.array([len(s) for s in s11_ids])
    print(f"GSE111014 mapped to scGPT vocab: {n_map11}/{cll_bal.n_vars} genes, median len d0={np.median(lens11[y11_sc==1]):.0f}, d120+={np.median(lens11[y11_sc==0]):.0f}")

    m11_pb = pb11.obs["timepoint_group"].isin(["d0_PreBTKi", "d120plus_SteadyBTKi"]).values
    pb11_sub = pb11[m11_pb].copy()
    y11_pb = (pb11_sub.obs["timepoint_group"] == "d0_PreBTKi").astype(int).values
    p11_pb = pb11_sub.obs["patient_id"].values
    s11pb_ids, s11pb_vals, _ = tokenize_scgpt(pb11_sub.X, pb11_sub.var_names.tolist(), vocab, cls_id, max_genes=1535, priority_genes=None)

    # ==================== PART A: ZERO-SHOT EMBEDDINGS ====================
    print("\n--- Extracting scGPT Zero-Shot Embeddings on RTX 5090 ---")
    emb21_mean, emb21_cls = extract_scgpt_embeddings(model, s21_ids, s21_vals, pad_id, batch_size=16)
    emb11_sc_mean, emb11_sc_cls = extract_scgpt_embeddings(model, s11_ids, s11_vals, pad_id, batch_size=32)
    emb11_pb_mean, emb11_pb_cls = extract_scgpt_embeddings(model, s11pb_ids, s11pb_vals, pad_id, batch_size=8)

    np.savez_compressed(
        OUT_EMB / "scgpt_human_zeroshot_embeddings.npz",
        emb21_mean=emb21_mean, emb21_cls=emb21_cls, y21=y21, p21=p21, ids21=X21_lnpb.index.values,
        emb11_sc_mean=emb11_sc_mean, emb11_sc_cls=emb11_sc_cls, y11_sc=y11_sc, p11_sc=p11_sc, ids11_sc=cll_bal.obs_names.values,
        emb11_pb_mean=emb11_pb_mean, emb11_pb_cls=emb11_pb_cls, y11_pb=y11_pb, p11_pb=p11_pb, ids11_pb=pb11_sub.obs_names.values,
    )

    res_mean = evaluate_embedding_probes(emb21_mean, y21, p21, emb11_sc_mean, y11_sc, p11_sc, cll_bal.obs, emb11_pb_mean, y11_pb, p11_pb, "scGPT_human_L12Mean")
    res_cls  = evaluate_embedding_probes(emb21_cls,  y21, p21, emb11_sc_cls,  y11_sc, p11_sc, cll_bal.obs, emb11_pb_cls,  y11_pb, p11_pb, "scGPT_human_L12CLS")
    probe_df = pd.concat([res_mean, res_cls], ignore_index=True)
    probe_df.to_csv(OUT_TAB / "scgpt_human_zeroshot_probe_benchmark.tsv", sep="\t", index=False)
    print("\n=== scGPT_human ZERO-SHOT LINEAR PROBE RESULTS ===")
    print(probe_df[["model", "eval_mode", "auroc", "auroc_umi_resid", "spearman_UMI", "patient_dir_consistency"]].to_string(index=False))

    # ==================== PART B: EXPLICIT ATTENTION PROBE ====================
    pair21, lyr21 = run_scgpt_attention_probe(model, s21_att_ids, s21_att_vals, y21, X21_lnpb.index.values, p21, vocab, dor_map, "GSE21029_LN_vs_PB")

    rng_a = np.random.default_rng(7)
    sub_pos = []
    for pid in sorted(np.unique(p11_sc)):
        for lab in [1, 0]:
            cand = np.where((p11_sc == pid) & (y11_sc == lab))[0]
            take = rng_a.choice(cand, size=min(40, len(cand)), replace=False)
            sub_pos.extend(take.tolist())
    sub_pos = np.array(sub_pos)
    pair11, lyr11 = run_scgpt_attention_probe(
        model, [s11_ids[i] for i in sub_pos], [s11_vals[i] for i in sub_pos],
        y11_sc[sub_pos], cll_bal.obs_names.values[sub_pos], p11_sc[sub_pos], vocab, dor_map, "GSE111014_BTKi_d0_vs_d120plus"
    )

    sub_matched = []
    for pid in sorted(np.unique(p11_sc)):
        for lab in [1, 0]:
            cand = np.where((p11_sc == pid) & (y11_sc == lab) & (lens11 >= 400) & (lens11 <= 850))[0]
            if len(cand) >= 10:
                take = rng_a.choice(cand, size=min(30, len(cand)), replace=False)
                sub_matched.extend(take.tolist())
    sub_matched = np.array(sub_matched)
    pair11_m, lyr11_m = run_scgpt_attention_probe(
        model, [s11_ids[i] for i in sub_matched], [s11_vals[i] for i in sub_matched],
        y11_sc[sub_matched], cll_bal.obs_names.values[sub_matched], p11_sc[sub_matched], vocab, dor_map, "GSE111014_BTKi_UMIMatched"
    )

    pair_all = pd.concat([pair21, pair11, pair11_m], ignore_index=True)
    lyr_all = pd.concat([lyr21, lyr11, lyr11_m], ignore_index=True)
    pair_all.to_csv(OUT_TAB / "scgpt_human_attention_probe_cells.tsv", sep="\t", index=False)
    lyr_all.to_csv(OUT_TAB / "scgpt_human_attention_layers.tsv", sep="\t", index=False)

    de21 = pd.read_csv(PROJECT_ROOT / "results" / "phase1_cll_pilot" / "tables" / "GSE21029_DE_LN_vs_PB.tsv", sep="\t", index_col=0)
    de11 = pd.read_csv(PROJECT_ROOT / "results" / "phase1_cll_pilot" / "tables" / "GSE111014_DE_CLL_d0_vs_d120plus.tsv", sep="\t", index_col=0)
    sum_rows = []
    for (anc, reg), grp in pair_all.groupby(["anchor", "regulator"]):
        g1 = grp[grp["label_active"] == 1]; g0 = grp[grp["label_active"] == 0]
        if len(g1) < 5 or len(g0) < 5:
            continue
        eff_spec = grp["eff_minus_bg"].dropna(); dor_spec = grp["dor_minus_bg"].dropna()
        p_eff_spec = stats.wilcoxon(eff_spec, alternative="greater").pvalue if len(eff_spec) >= 6 and (eff_spec != 0).any() else np.nan
        p_dor_spec = stats.wilcoxon(dor_spec, alternative="greater").pvalue if len(dor_spec) >= 6 and (dor_spec != 0).any() else np.nan
        e1 = g1["eff_minus_bg"].dropna(); e0 = g0["eff_minus_bg"].dropna()
        p_rewire_eff = stats.mannwhitneyu(e1, e0, alternative="two-sided").pvalue if len(e1) >= 5 and len(e0) >= 5 else np.nan
        d1 = g1["dor_minus_bg"].dropna(); d0 = g0["dor_minus_bg"].dropna()
        p_rewire_dor = stats.mannwhitneyu(d1, d0, alternative="two-sided").pvalue if len(d1) >= 5 and len(d0) >= 5 else np.nan
        sum_rows.append({
            "anchor": anc, "regulator": reg, "reg_type": grp["reg_type"].iloc[0],
            "n_active": len(g1), "n_inactive": len(g0),
            "mrna_cohen_d_LN_PB": float(de21.loc[reg, "cohen_d"]) if reg in de21.index else np.nan,
            "mrna_log2FC_BTKi": float(de11.loc[reg, "log2FC"]) if reg in de11.index else np.nan,
            "mean_eff_vs_bg_ratio": float(grp["eff_vs_bg_ratio"].mean()),
            "mean_dor_vs_bg_ratio": float(grp["dor_vs_bg_ratio"].mean()),
            "p_eff_gt_bg": p_eff_spec, "p_dor_gt_bg": p_dor_spec,
            "eff_minus_bg_Active": float(e1.mean()) if len(e1) else np.nan,
            "eff_minus_bg_Inactive": float(e0.mean()) if len(e0) else np.nan,
            "delta_rewire_eff": float(e1.mean() - e0.mean()) if len(e1) and len(e0) else np.nan,
            "p_rewire_eff": p_rewire_eff,
            "delta_rewire_dor": float(d1.mean() - d0.mean()) if len(d1) and len(d0) else np.nan,
            "p_rewire_dor": p_rewire_dor,
        })
    att_sum = pd.DataFrame(sum_rows).sort_values(["anchor", "p_rewire_eff"])
    att_sum.to_csv(OUT_TAB / "scgpt_human_attention_rewiring_summary.tsv", sep="\t", index=False)
    print("\n=== TOP CONTEXTUAL ATTENTION REWIRING FINDINGS (scGPT_human) ===")
    print(att_sum[["anchor", "regulator", "reg_type", "mrna_cohen_d_LN_PB", "mean_eff_vs_bg_ratio", "mean_dor_vs_bg_ratio", "delta_rewire_eff", "p_rewire_eff"]].head(24).to_string(index=False))
    print("\n=== scGPT_human PHASE 1 PROBE COMPLETE ===")


if __name__ == "__main__":
    main()
