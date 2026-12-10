"""
Phase 1 Zero-Shot scFM Evaluation & Contextual Attention Probe: Geneformer-V2-104M
Runs on RTX 5090 (bf16):
  Part A: Frozen Geneformer-V2-104M zero-shot cell/sample embeddings on GSE21029 (LN vs PB)
          and GSE111014 (isolated CLL cells d0 vs d120+ & pseudobulk):
          - Patient-isolated LOPO CV linear probes
          - UMI-residualized AUROC & confounder leakage audit (directly vs Phase 1 traditional baselines)
          - Cross-Context Zero-Shot Transfer (GSE21029 <-> GSE111014)
  Part B: Layer-by-layer contextual TF/Kinase <-> Target Attention Probe (output_attentions=True):
          - Length-normalized attention enrichment A_tilde = L * (A[i->j] + A[j->i]) / 2
          - Specificity test: TF <-> DoRothEA A-C targets vs background genes
          - Mechanistic test: Contextual attention rewiring between FLAT-mRNA upstream regulators
            (BTK, SYK, CD79A, RELA, NFKB1, PLCG2, etc.) and downstream BCR effectors in Active vs Blocked BCR
            (including a sequence-length/UMI-matched subset in GSE111014!)
"""
import os
import pickle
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
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import roc_auc_score, average_precision_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = PROJECT_ROOT / "data" / "processed"
PRIOR_DIR = PROJECT_ROOT / "data" / "non_sequencing" / "priors_regulons_motifs"
GF_DIR = Path(os.environ.get("SIGNALING_SCFM_GF_DIR", str(Path.home() / "models" / "scfm" / "Geneformer-V2-104M")))

OUT_DIR = PROJECT_ROOT / "results" / "phase1_scfm_zeroshot"
OUT_TAB = OUT_DIR / "tables"
OUT_EMB = OUT_DIR / "embeddings"
for p in [OUT_TAB, OUT_EMB]:
    p.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# Regulators and downstream BCR effectors for Attention Probe
BCR_TFS = ["NFKB1", "RELA", "REL", "RELB", "IRF4", "MYC", "NFATC1", "NFATC2", "EGR1", "FOS", "JUN", "FOXO1"]
BCR_UPSTREAM_KINASES = ["BTK", "SYK", "CD79A", "CD79B", "BLNK", "PLCG2", "PIK3CD", "LYN", "CARD11"]
BCR_POS_EFFECTORS = [
    "CCL3", "CCL4", "EGR1", "EGR2", "EGR3", "MYC", "CCND2", "BCL2A1",
    "IRF4", "CD83", "CD69", "ICAM1", "CD86", "NFKB2", "RELB", "BIRC3",
    "TRAF1", "MARCKS", "IL4I1", "JUNB", "FOSB", "FOS", "JUN", "IER2",
    "IER3", "NR4A1", "NR4A2", "NR4A3", "PIM2", "PIM3", "GADD45B", "BTG2",
]


def load_geneformer_dicts():
    with open(GF_DIR / "dicts" / "token_dictionary_gc104M.pkl", "rb") as f:
        tok_dict = pickle.load(f)
    with open(GF_DIR / "dicts" / "gene_median_dictionary_gc104M.pkl", "rb") as f:
        med_dict = pickle.load(f)
    with open(GF_DIR / "dicts" / "gene_name_id_dict_gc104M.pkl", "rb") as f:
        name2ens = pickle.load(f)
    with open(GF_DIR / "dicts" / "ensembl_mapping_dict_gc104M.pkl", "rb") as f:
        ens_map = pickle.load(f)
    # Build reverse token -> HGNC symbol map for readability
    ens2name = {}
    for sym, eid in name2ens.items():
        if eid not in ens2name:
            ens2name[eid] = sym
    tok2sym = {tid: ens2name.get(eid, eid) for eid, tid in tok_dict.items()}
    return tok_dict, med_dict, name2ens, ens_map, tok2sym


def resolve_ensembl_ids(symbols, ensembl_ids, tok_dict, med_dict, name2ens, ens_map):
    """Map dataset features to (col_idx, token_id, median_val, symbol)."""
    mapped = []
    seen_tok = set()
    for i, sym in enumerate(symbols):
        eid = None
        if ensembl_ids is not None:
            raw_e = str(ensembl_ids[i]).split(".")[0]
            if raw_e in tok_dict and raw_e in med_dict:
                eid = raw_e
            elif raw_e in ens_map:
                cand = ens_map[raw_e]
                if cand in tok_dict and cand in med_dict:
                    eid = cand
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
                mapped.append((i, tid, float(med_dict[eid]), str(sym)))
    return mapped


def tokenize_rank_value(X_raw, col_indices, token_ids, medians, max_len=2048, cls_id=2, eos_id=3):
    """Official Geneformer V2 rank-value encoding: norm to 10k -> divide by median -> sort desc -> [CLS]+tokens+[EOS]."""
    seqs = []
    n_rows = X_raw.shape[0]
    is_sparse = sp.issparse(X_raw)
    X_sub = X_raw[:, col_indices]
    tok_arr = np.asarray(token_ids, dtype=np.int64)
    med_arr = np.asarray(medians, dtype=np.float64)
    max_genes = max_len - 2

    for i in range(n_rows):
        row = X_sub[i].toarray().ravel() if is_sparse else np.asarray(X_sub[i], dtype=np.float64).ravel()
        nz = np.nonzero(row > 0)[0]
        if len(nz) == 0:
            seqs.append(np.array([cls_id, eos_id], dtype=np.int64))
            continue
        vals = row[nz]
        # Normalize row total to 10,000 then divide by Genecorpus median
        tot = vals.sum()
        norm_vals = (vals / max(tot, 1e-12) * 1e4) / med_arr[nz]
        order = np.argsort(-norm_vals)[:max_genes]
        ranked_toks = tok_arr[nz[order]]
        seq = np.empty(len(ranked_toks) + 2, dtype=np.int64)
        seq[0] = cls_id
        seq[1:-1] = ranked_toks
        seq[-1] = eos_id
        seqs.append(seq)
    return seqs


@torch.no_grad()
def extract_geneformer_embeddings(model, seqs, batch_size=32, pad_id=0):
    """Extract frozen L11 mean-pooled gene embeddings & L12 CLS embeddings on GPU (bf16)."""
    model.eval()
    n = len(seqs)
    hidden = model.config.hidden_size
    emb_l11_mean = np.zeros((n, hidden), dtype=np.float32)
    emb_l12_cls = np.zeros((n, hidden), dtype=np.float32)

    # Sort by length for ultra-fast minimal padding, then unsort
    order = np.argsort([len(s) for s in seqs])
    for start in range(0, n, batch_size):
        idx = order[start:start + batch_size]
        batch_seqs = [seqs[j] for j in idx]
        max_l = max(len(s) for s in batch_seqs)
        inp = torch.full((len(batch_seqs), max_l), pad_id, dtype=torch.long, device=DEVICE)
        attn = torch.zeros((len(batch_seqs), max_l), dtype=torch.long, device=DEVICE)
        gene_mask = torch.zeros((len(batch_seqs), max_l), dtype=torch.float32, device=DEVICE)
        for bi, s in enumerate(batch_seqs):
            L = len(s)
            inp[bi, :L] = torch.from_numpy(s)
            attn[bi, :L] = 1
            if L > 2:
                gene_mask[bi, 1:L-1] = 1.0  # exclude [CLS] and [EOS]
            else:
                gene_mask[bi, 0] = 1.0

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=inp, attention_mask=attn, output_hidden_states=True)
        h_l11 = out.hidden_states[-2].float()  # penultimate layer (official Geneformer emb_layer=-1)
        h_l12 = out.hidden_states[-1].float()
        denom = gene_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        pooled = (h_l11 * gene_mask.unsqueeze(-1)).sum(dim=1) / denom
        cls_v = h_l12[:, 0, :]

        emb_l11_mean[idx] = pooled.cpu().numpy()
        emb_l12_cls[idx] = cls_v.cpu().numpy()
    return emb_l11_mean, emb_l12_cls


def residualize_umi(scores: np.ndarray, total_counts: np.ndarray) -> np.ndarray:
    log_u = np.log1p(total_counts.astype(float))
    X = np.column_stack([np.ones_like(log_u), log_u])
    beta, _, _, _ = np.linalg.lstsq(X, scores.astype(float), rcond=None)
    return scores - X @ beta


def evaluate_embedding_probes(emb21, y21, p21, emb11_sc, y11_sc, p11_sc, obs11_sc, emb11_pb, y11_pb, p11_pb, tag: str):
    """Patient-isolated LOPO CV + UMI-residualized AUROC + Cross-Context Zero-Shot Transfer."""
    logo = LeaveOneGroupOut()
    rows = []

    # 1. In-cohort LOPO on GSE21029 (LN vs PB)
    oof21 = np.zeros(len(y21))
    for tr, te in logo.split(emb21, y21, p21):
        if len(np.unique(y21[tr])) < 2:
            continue
        sc = StandardScaler().fit(emb21[tr])
        clf = LogisticRegression(C=0.1, max_iter=1000, random_state=42)
        clf.fit(sc.transform(emb21[tr]), y21[tr])
        oof21[te] = clf.decision_function(sc.transform(emb21[te]))
    rows.append({
        "model": tag, "eval_mode": "InCohort_LOPO", "anchor": "GSE21029_LN_vs_PB",
        "auroc": roc_auc_score(y21, oof21), "auprc": average_precision_score(y21, oof21),
        "auroc_umi_resid": np.nan, "spearman_UMI": np.nan, "spearman_G2M": np.nan,
        "spearman_CXCR4_CD5": np.nan, "patient_batch_R2": np.nan,
        "patient_dir_consistency": np.mean([oof21[(p21==pid)&(y21==1)].mean() > oof21[(p21==pid)&(y21==0)].mean()
                                            for pid in np.unique(p21) if ((p21==pid)&(y21==1)).any() and ((p21==pid)&(y21==0)).any()]),
    })

    # 2. In-cohort LOPO on GSE111014 CLL single cells (d0 vs d120+)
    oof11 = np.zeros(len(y11_sc))
    for tr, te in logo.split(emb11_sc, y11_sc, p11_sc):
        sc = StandardScaler().fit(emb11_sc[tr])
        clf = LogisticRegression(C=0.1, max_iter=1000, random_state=42)
        clf.fit(sc.transform(emb11_sc[tr]), y11_sc[tr])
        oof11[te] = clf.decision_function(sc.transform(emb11_sc[te]))
    oof11_resid = residualize_umi(oof11, obs11_sc["total_counts"].values)
    # Patient batch R^2 on oof11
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

    # 3. Cross-Context Zero-Shot Transfer: Train GSE21029 (LN vs PB) -> Test GSE111014 (scRNA & pseudobulk)
    sc21 = StandardScaler().fit(emb21)
    clf21 = LogisticRegression(C=0.1, max_iter=1000, random_state=42).fit(sc21.transform(emb21), y21)
    # Test both raw-scaler and target-domain z-standardized (standard domain alignment for cross-platform probes)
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

    # 4. Reverse Transfer: Train GSE111014 (CLL scRNA) -> Test GSE21029 (LN vs PB)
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
def run_attention_probe(model_eager, seqs, labels_bin, sample_ids, patient_ids, sym2tok, dor_map, anchor_name: str, max_len_attn=1024):
    """
    Extract exact length-normalized contextual attention A_tilde = L * (A[i->j] + A[j->i]) / 2
    across all 12 layers for core BCR TFs & upstream flat kinases vs:
      1) DoRothEA A-C targets
      2) Curated BCR Positive Effectors
      3) Random background genes in the same cell/sample
    """
    model_eager.eval()
    reg_list = BCR_TFS + BCR_UPSTREAM_KINASES
    reg_toks = {g: sym2tok[g] for g in reg_list if g in sym2tok}
    eff_toks = {sym2tok[g] for g in BCR_POS_EFFECTORS if g in sym2tok}
    all_bcr_toks = set(reg_toks.values()) | eff_toks
    rng = np.random.default_rng(123)

    # Also build TF -> DoRothEA target token sets
    tf_dor_toks = {}
    for tf in BCR_TFS:
        if tf in dor_map:
            tf_dor_toks[tf] = {sym2tok[t] for t in dor_map[tf] if t in sym2tok and t != tf}

    # Accumulate per-sample / per-cell summary rows for layers 0..11
    pair_records = []
    layer_spec_records = []

    print(f"[{anchor_name}] Running eager Attention probe on {len(seqs)} samples/cells (max_len={max_len_attn})...")
    for idx_s, s in enumerate(seqs):
        s_trunc = s[:max_len_attn]
        L = len(s_trunc)
        if L < 30:
            continue
        # Map token -> position in sequence
        pos_map = {int(tok): pos for pos, tok in enumerate(s_trunc)}
        present_regs = {g: pos_map[tid] for g, tid in reg_toks.items() if tid in pos_map}
        if len(present_regs) == 0:
            continue
        present_eff_pos = [pos_map[tid] for tid in eff_toks if tid in pos_map]
        # Background positions: gene tokens (exclude CLS=0, EOS=L-1, and BCR tokens)
        bg_cands = [p for p in range(1, L - 1) if int(s_trunc[p]) not in all_bcr_toks]
        if len(bg_cands) < 20:
            continue
        bg_pos = rng.choice(bg_cands, size=min(60, len(bg_cands)), replace=False)

        inp = torch.from_numpy(s_trunc).unsqueeze(0).to(DEVICE)
        attn_mask = torch.ones((1, L), dtype=torch.long, device=DEVICE)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model_eager(input_ids=inp, attention_mask=attn_mask, output_attentions=True)
        # out.attentions: tuple of 12 tensors each (1, 12, L, L)
        # Average over heads -> (12, L, L), multiply by L so uniform random = 1.0
        att_stack = torch.stack([a[0].float().mean(dim=0) for a in out.attentions], dim=0)  # (12, L, L)
        att_sym = 0.5 * (att_stack + att_stack.transpose(1, 2)) * float(L)
        att_np = att_sym.cpu().numpy()  # (12, L, L)

        # Late-layer summary (layers 7..12, i.e., indices 6..11, where semantic/contextual relations concentrate)
        att_late = att_np[6:].mean(axis=0)  # (L, L)
        att_mid  = att_np[3:6].mean(axis=0)

        for reg_gene, rpos in present_regs.items():
            # Background mean attention to this regulator
            bg_late = float(att_late[rpos, bg_pos].mean())
            eff_pos_clean = [p for p in present_eff_pos if p != rpos]
            eff_late = float(att_late[rpos, eff_pos_clean].mean()) if len(eff_pos_clean) >= 3 else np.nan

            dor_pos = []
            if reg_gene in tf_dor_toks:
                dor_pos = [pos_map[tid] for tid in tf_dor_toks[reg_gene] if tid in pos_map and pos_map[tid] != rpos]
            dor_late = float(att_late[rpos, dor_pos].mean()) if len(dor_pos) >= 3 else np.nan

            pair_records.append({
                "anchor": anchor_name,
                "sample_id": sample_ids[idx_s],
                "patient_id": patient_ids[idx_s],
                "label_active": int(labels_bin[idx_s]),
                "seq_len": L,
                "regulator": reg_gene,
                "reg_type": "TF" if reg_gene in BCR_TFS else "Upstream_Kinase",
                "reg_rank_frac": float(rpos) / float(L),
                "n_eff_present": len(eff_pos_clean),
                "n_dor_present": len(dor_pos),
                "attn_late_eff": eff_late,
                "attn_late_dor": dor_late,
                "attn_late_bg": bg_late,
                "eff_vs_bg_ratio": (eff_late / (bg_late + 1e-8)) if np.isfinite(eff_late) else np.nan,
                "dor_vs_bg_ratio": (dor_late / (bg_late + 1e-8)) if np.isfinite(dor_late) else np.nan,
                "eff_minus_bg": (eff_late - bg_late) if np.isfinite(eff_late) else np.nan,
                "dor_minus_bg": (dor_late - bg_late) if np.isfinite(dor_late) else np.nan,
            })

            # Layer-wise profile for TFs with >=3 DoRothEA targets or >=5 effectors
            if len(eff_pos_clean) >= 5:
                for lyr in range(12):
                    val_eff = float(att_np[lyr, rpos, eff_pos_clean].mean())
                    val_bg = float(att_np[lyr, rpos, bg_pos].mean())
                    val_dor = float(att_np[lyr, rpos, dor_pos].mean()) if len(dor_pos) >= 3 else np.nan
                    layer_spec_records.append({
                        "anchor": anchor_name,
                        "layer": lyr + 1,
                        "label_active": int(labels_bin[idx_s]),
                        "regulator": reg_gene,
                        "reg_type": "TF" if reg_gene in BCR_TFS else "Upstream_Kinase",
                        "attn_eff": val_eff,
                        "attn_dor": val_dor,
                        "attn_bg": val_bg,
                        "eff_minus_bg": val_eff - val_bg,
                        "dor_minus_bg": (val_dor - val_bg) if np.isfinite(val_dor) else np.nan,
                    })

        if (idx_s + 1) % 80 == 0:
            print(f"  processed {idx_s + 1}/{len(seqs)}...")

    return pd.DataFrame(pair_records), pd.DataFrame(layer_spec_records)


def main():
    print(f"=== Phase 1 Geneformer-V2-104M Zero-Shot & Attention Probe (Device: {DEVICE}) ===")
    tok_dict, med_dict, name2ens, ens_map, tok2sym = load_geneformer_dicts()
    sym2tok = {}
    for sym, eid in name2ens.items():
        if eid in tok_dict:
            sym2tok[sym] = int(tok_dict[eid])
        elif eid in ens_map and ens_map[eid] in tok_dict:
            sym2tok[sym] = int(tok_dict[ens_map[eid]])

    # Load DoRothEA A-C map
    dor_df = pd.read_csv(PRIOR_DIR / "dorothea_human_decoupler.tsv", sep="\t")
    dor_map = dor_df.groupby("source")["target"].apply(set).to_dict()

    # 1. Load GSE21029 (collapse technical replicates identically to Phase 1 script 11!)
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
    # Convert MAS5-VST (~log10) to positive linear relative abundance 10^x for median-normalized rank encoding
    X21_lin = np.power(10.0, X21_lnpb.values.astype(np.float64)) - 1.0
    X21_lin = np.maximum(X21_lin, 0.0)

    map21 = resolve_ensembl_ids(X21_lnpb.columns.tolist(), None, tok_dict, med_dict, name2ens, ens_map)
    print(f"GSE21029 mapped to Geneformer-V2 vocab: {len(map21)}/{X21_lnpb.shape[1]} genes")
    seqs21 = tokenize_rank_value(X21_lin, [x[0] for x in map21], [x[1] for x in map21], [x[2] for x in map21], max_len=2048)
    print(f"GSE21029 tokenized: n={len(seqs21)}, median seq len={np.median([len(s) for s in seqs21]):.0f}")

    # 2. Load GSE111014 (exact same 4,419 balanced isolated CLL cells as Phase 1 script 11!)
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

    map11 = resolve_ensembl_ids(cll_bal.var_names.tolist(), cll_bal.var["ensembl_id"].tolist(), tok_dict, med_dict, name2ens, ens_map)
    print(f"GSE111014 mapped to Geneformer-V2 vocab: {len(map11)}/{cll_bal.n_vars} genes")
    seqs11_sc = tokenize_rank_value(cll_bal.layers["counts"], [x[0] for x in map11], [x[1] for x in map11], [x[2] for x in map11], max_len=2048)
    lens11 = np.array([len(s) for s in seqs11_sc])
    print(f"GSE111014 scRNA tokenized: n={len(seqs11_sc)}, median len d0={np.median(lens11[y11_sc==1]):.0f}, d120+={np.median(lens11[y11_sc==0]):.0f}")

    # Pseudobulk tokenization (raw summed counts)
    m11_pb = pb11.obs["timepoint_group"].isin(["d0_PreBTKi", "d120plus_SteadyBTKi"]).values
    pb11_sub = pb11[m11_pb].copy()
    y11_pb = (pb11_sub.obs["timepoint_group"] == "d0_PreBTKi").astype(int).values
    p11_pb = pb11_sub.obs["patient_id"].values
    seqs11_pb = tokenize_rank_value(pb11_sub.layers["raw_counts"], [x[0] for x in map11], [x[1] for x in map11], [x[2] for x in map11], max_len=2048)

    # ==================== PART A: ZERO-SHOT EMBEDDINGS (SDPA) ====================
    print("\n--- Loading Geneformer-V2-104M (SDPA bf16) for Zero-Shot Embeddings ---")
    model_sdpa = BertModel.from_pretrained(str(GF_DIR), torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(DEVICE)
    emb21_mean, emb21_cls = extract_geneformer_embeddings(model_sdpa, seqs21, batch_size=16)
    emb11_sc_mean, emb11_sc_cls = extract_geneformer_embeddings(model_sdpa, seqs11_sc, batch_size=32)
    emb11_pb_mean, emb11_pb_cls = extract_geneformer_embeddings(model_sdpa, seqs11_pb, batch_size=8)
    del model_sdpa
    torch.cuda.empty_cache()

    np.savez_compressed(
        OUT_EMB / "geneformer_v2_104m_zeroshot_embeddings.npz",
        emb21_mean=emb21_mean, emb21_cls=emb21_cls, y21=y21, p21=p21, ids21=X21_lnpb.index.values,
        emb11_sc_mean=emb11_sc_mean, emb11_sc_cls=emb11_sc_cls, y11_sc=y11_sc, p11_sc=p11_sc, ids11_sc=cll_bal.obs_names.values,
        emb11_pb_mean=emb11_pb_mean, emb11_pb_cls=emb11_pb_cls, y11_pb=y11_pb, p11_pb=p11_pb, ids11_pb=pb11_sub.obs_names.values,
    )

    res_mean = evaluate_embedding_probes(emb21_mean, y21, p21, emb11_sc_mean, y11_sc, p11_sc, cll_bal.obs, emb11_pb_mean, y11_pb, p11_pb, "GeneformerV2_104M_L11Mean")
    res_cls  = evaluate_embedding_probes(emb21_cls,  y21, p21, emb11_sc_cls,  y11_sc, p11_sc, cll_bal.obs, emb11_pb_cls,  y11_pb, p11_pb, "GeneformerV2_104M_L12CLS")
    probe_df = pd.concat([res_mean, res_cls], ignore_index=True)
    probe_df.to_csv(OUT_TAB / "geneformer_v2_zeroshot_probe_benchmark.tsv", sep="\t", index=False)
    print("\n=== GENEFORMER-V2-104M ZERO-SHOT LINEAR PROBE RESULTS ===")
    print(probe_df[["model", "eval_mode", "auroc", "auroc_umi_resid", "spearman_UMI", "patient_dir_consistency"]].to_string(index=False))

    # ==================== PART B: CONTEXTUAL ATTENTION PROBE (EAGER) ====================
    print("\n--- Loading Geneformer-V2-104M (Eager bf16) for Contextual Attention Probe ---")
    model_eager = BertModel.from_pretrained(str(GF_DIR), torch_dtype=torch.bfloat16, attn_implementation="eager").to(DEVICE)

    # 1. GSE21029 (all 41 LN/PB samples, max_len=1536 fits comfortably in 24GB VRAM!)
    pair21, lyr21 = run_attention_probe(
        model_eager, seqs21, y21, X21_lnpb.index.values, p21, sym2tok, dor_map, "GSE21029_LN_vs_PB", max_len_attn=1536
    )

    # 2. GSE111014 stratified subset (40 d0 + 40 d120+ per patient = 320 cells)
    rng_a = np.random.default_rng(7)
    sub_pos = []
    for pid in sorted(np.unique(p11_sc)):
        for lab in [1, 0]:
            cand = np.where((p11_sc == pid) & (y11_sc == lab))[0]
            take = rng_a.choice(cand, size=min(40, len(cand)), replace=False)
            sub_pos.extend(take.tolist())
    sub_pos = np.array(sub_pos)
    pair11, lyr11 = run_attention_probe(
        model_eager, [seqs11_sc[i] for i in sub_pos], y11_sc[sub_pos],
        cll_bal.obs_names.values[sub_pos], p11_sc[sub_pos], sym2tok, dor_map, "GSE111014_BTKi_d0_vs_d120plus", max_len_attn=1200
    )

    # 3. GSE111014 LENGTH/UMI-MATCHED SUBSET (seq_len in [400, 850] for BOTH d0 and d120+!)
    sub_matched = []
    for pid in sorted(np.unique(p11_sc)):
        for lab in [1, 0]:
            cand = np.where((p11_sc == pid) & (y11_sc == lab) & (lens11 >= 400) & (lens11 <= 850))[0]
            if len(cand) >= 10:
                take = rng_a.choice(cand, size=min(30, len(cand)), replace=False)
                sub_matched.extend(take.tolist())
    sub_matched = np.array(sub_matched)
    pair11_m, lyr11_m = run_attention_probe(
        model_eager, [seqs11_sc[i] for i in sub_matched], y11_sc[sub_matched],
        cll_bal.obs_names.values[sub_matched], p11_sc[sub_matched], sym2tok, dor_map, "GSE111014_BTKi_UMIMatched", max_len_attn=1024
    )

    del model_eager
    torch.cuda.empty_cache()

    pair_all = pd.concat([pair21, pair11, pair11_m], ignore_index=True)
    lyr_all = pd.concat([lyr21, lyr11, lyr11_m], ignore_index=True)
    pair_all.to_csv(OUT_TAB / "geneformer_v2_attention_probe_cells.tsv", sep="\t", index=False)
    lyr_all.to_csv(OUT_TAB / "geneformer_v2_attention_layers.tsv", sep="\t", index=False)

    # Summarize Attention Rewiring per Regulator & Anchor, merged with mRNA DE from Phase 1!
    de21 = pd.read_csv(PROJECT_ROOT / "results" / "phase1_cll_pilot" / "tables" / "GSE21029_DE_LN_vs_PB.tsv", sep="\t", index_col=0)
    de11 = pd.read_csv(PROJECT_ROOT / "results" / "phase1_cll_pilot" / "tables" / "GSE111014_DE_CLL_d0_vs_d120plus.tsv", sep="\t", index_col=0)

    sum_rows = []
    for (anc, reg), grp in pair_all.groupby(["anchor", "regulator"]):
        g1 = grp[grp["label_active"] == 1]
        g0 = grp[grp["label_active"] == 0]
        if len(g1) < 5 or len(g0) < 5:
            continue
        # Test 1: Overall specificity vs background (eff_minus_bg > 0, dor_minus_bg > 0)
        eff_spec = grp["eff_minus_bg"].dropna()
        dor_spec = grp["dor_minus_bg"].dropna()
        p_eff_spec = stats.wilcoxon(eff_spec, alternative="greater").pvalue if len(eff_spec) >= 6 and (eff_spec != 0).any() else np.nan
        p_dor_spec = stats.wilcoxon(dor_spec, alternative="greater").pvalue if len(dor_spec) >= 6 and (dor_spec != 0).any() else np.nan
        # Test 2: Condition-dependent contextual rewiring (Active vs Inactive on eff_minus_bg & attn_late_eff)
        e1 = g1["eff_minus_bg"].dropna(); e0 = g0["eff_minus_bg"].dropna()
        p_rewire_eff = stats.mannwhitneyu(e1, e0, alternative="two-sided").pvalue if len(e1) >= 5 and len(e0) >= 5 else np.nan
        d1 = g1["dor_minus_bg"].dropna(); d0 = g0["dor_minus_bg"].dropna()
        p_rewire_dor = stats.mannwhitneyu(d1, d0, alternative="two-sided").pvalue if len(d1) >= 5 and len(d0) >= 5 else np.nan
        sum_rows.append({
            "anchor": anc,
            "regulator": reg,
            "reg_type": grp["reg_type"].iloc[0],
            "n_active": len(g1),
            "n_inactive": len(g0),
            "mrna_cohen_d_LN_PB": float(de21.loc[reg, "cohen_d"]) if reg in de21.index else np.nan,
            "mrna_log2FC_BTKi": float(de11.loc[reg, "log2FC"]) if reg in de11.index else np.nan,
            "mean_eff_vs_bg_ratio": float(grp["eff_vs_bg_ratio"].mean()),
            "mean_dor_vs_bg_ratio": float(grp["dor_vs_bg_ratio"].mean()),
            "p_eff_gt_bg": p_eff_spec,
            "p_dor_gt_bg": p_dor_spec,
            "eff_minus_bg_Active": float(e1.mean()) if len(e1) else np.nan,
            "eff_minus_bg_Inactive": float(e0.mean()) if len(e0) else np.nan,
            "delta_rewire_eff": float(e1.mean() - e0.mean()) if len(e1) and len(e0) else np.nan,
            "p_rewire_eff": p_rewire_eff,
            "delta_rewire_dor": float(d1.mean() - d0.mean()) if len(d1) and len(d0) else np.nan,
            "p_rewire_dor": p_rewire_dor,
        })
    att_sum = pd.DataFrame(sum_rows).sort_values(["anchor", "p_rewire_eff"])
    att_sum.to_csv(OUT_TAB / "geneformer_v2_attention_rewiring_summary.tsv", sep="\t", index=False)
    print("\n=== TOP CONTEXTUAL ATTENTION REWIRING FINDINGS (Geneformer-V2-104M) ===")
    print(att_sum[["anchor", "regulator", "reg_type", "mrna_cohen_d_LN_PB", "mean_eff_vs_bg_ratio", "mean_dor_vs_bg_ratio", "delta_rewire_eff", "p_rewire_eff"]].head(24).to_string(index=False))
    print("\n=== GENEFORMER-V2-104M PHASE 1 PROBE COMPLETE ===")


if __name__ == "__main__":
    main()
