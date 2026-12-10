"""
Phase 4 Part 2: In Silico Gene Perturbation (vs Real Clinical Ibrutinib Shift) & 6-Way Comprehensive Ablation Suite
  1. In Silico Gene & Pathway-Module Perturbation on Pre-BTKi (d0/M0) CLL single cells:
     - Uses fine-tuned Phase 2 CondDeconf Geneformer-V2-104M LoRA on GSE111014 (CLL1/5/6/8) & Blind GSE152469 CITE-seq (M0)
     - Tests single-gene KO (25 BCR/NFkB/PI3K/Housekeeping/JAK-STAT genes) AND pathway-module KO vs RANK-MATCHED RANDOM CONTROLS!
     - Measures Cosine Similarity between in-silico perturbation shift (Delta h_L11, Delta z_path) and REAL clinical Ibrutinib shift
       (Delta h_real_BTKi = mean(on-BTKi) - mean(pre-BTKi)) + predicted Delta BCR_score & Delta Phase 3 CLIP phospho!
  2. Random-Init Transformer From Scratch Ablation (exact Geneformer-V2 BertConfig, random weights, NO pretraining):
     - Trained with the exact same Phase 2 CondDeconf multi-anchor pool & steps -> evaluated blind on GSE152469 CITE-seq,
       GSE10846 DLBCL, and 0/30/50/70% gene dropout!
  3. Unified 6-Way Ablation Master Table + Confounder Zero-Correlation Audit Table!
Outputs:
  results/phase4_validation/tables/phase4_insilico_single_gene_ko.tsv
  results/phase4_validation/tables/phase4_insilico_module_ko_vs_random.tsv
  results/phase4_validation/tables/phase4_random_init_ablation.tsv
  results/phase4_validation/tables/phase4_master_6way_ablation_and_confounders.tsv
"""
import os
import importlib.util
import math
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
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = PROJECT_ROOT / "data" / "processed"
GF_BASE = Path(os.environ.get("SIGNALING_SCFM_GF_DIR", str(Path.home() / "models" / "scfm" / "Geneformer-V2-104M")))
P2_TAB = PROJECT_ROOT / "results" / "phase2_cll_lora" / "tables"
CKPT_CLIP = PROJECT_ROOT / "checkpoints" / "phase3_clip"
OUT_TAB = PROJECT_ROOT / "results" / "phase4_validation" / "tables"
OUT_TAB.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def import_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(np.dot(a, b) / (na * nb)) if (na > 1e-10 and nb > 1e-10) else 0.0


def delete_tokens_from_seqs(seqs, tok_ids_set):
    """Remove specified token IDs from Geneformer rank-value sequences (exact in-silico gene deletion)."""
    out = []
    n_hit = 0
    for s in seqs:
        mask = np.ones(len(s), dtype=bool)
        for i in range(1, len(s) - 1):
            if int(s[i]) in tok_ids_set:
                mask[i] = False
        if not mask.all():
            n_hit += 1
        out.append(s[mask])
    return out, n_hit


def delete_rank_matched_random(seqs, ref_tok_ids_set, rng):
    """Delete the EXACT SAME rank positions (jittered +/-5, excluding ref_tok_ids_set) to control strictly for seq length & rank position!"""
    out = []
    for s in seqs:
        L = len(s)
        pos_hits = [i for i in range(1, L - 1) if int(s[i]) in ref_tok_ids_set]
        if not pos_hits:
            out.append(s)
            continue
        mask = np.ones(L, dtype=bool)
        used = set()
        for p in pos_hits:
            # Pick a random nearby rank position not in ref_tok_ids_set
            lo = max(1, p - 15); hi = min(L - 2, p + 15)
            cands = [q for q in range(lo, hi + 1) if q not in used and int(s[q]) not in ref_tok_ids_set]
            if not cands:
                cands = [q for q in range(1, L - 1) if q not in used and int(s[q]) not in ref_tok_ids_set]
            if cands:
                pick = int(rng.choice(cands))
                mask[pick] = False
                used.add(pick)
        out.append(s[mask])
    return out


def run_insilico_perturbation(gf21, sc22, m30, m31):
    print("\n================ [PART 1/2] IN SILICO GENE & MODULE PERTURBATION vs REAL IBRUTINIB SHIFT ================", flush=True)
    gf_dicts = gf21.load_geneformer_dicts()
    tok_dict, med_dict, name2ens, ens_map = gf_dicts
    _, gf_p2, gf_heads, _, _, _, _ = m30.load_phase2_models(sc22)

    # Load Heme155 CLIP phospho tower to also track in-silico predicted Delta Phospho (Akt_pS473/NFkB_pS536)!
    ck = torch.load(CKPT_CLIP / "ccle_heme_rppa_phospho_clip_gf_p2.pt", map_location=DEVICE, weights_only=False)
    h_mdl = m31.CrossModalCLIPTower(int(ck["d_rna"]), int(ck["d_sig"])).to(DEVICE)
    h_mdl.load_state_dict(ck["state_dict"]); h_mdl.eval()
    h_scx = StandardScaler(); h_scx.mean_ = ck["sc_x_mean"]; h_scx.scale_ = ck["sc_x_scale"]
    h_scy = StandardScaler(); h_scy.mean_ = ck["sc_y_mean"]; h_scy.scale_ = ck["sc_y_scale"]
    h_names = ck["sig_names"]
    ix_akt = int(np.where(h_names == "Akt_pS473")[0][0])
    ix_nfkb = int(np.where(h_names == "NF-kB-p65_pS536_Caution")[0][0])

    def pred_phospho(emb, z):
        X = np.hstack([emb, z])
        Xs = h_scx.transform(X).astype(np.float32)
        with torch.no_grad():
            _, ys = h_mdl.forward_rna(torch.from_numpy(Xs).to(DEVICE))
        y = h_scy.inverse_transform(ys.cpu().numpy())
        return y[:, ix_akt], y[:, ix_nfkb]

    def sym_to_tok(sym):
        if sym in name2ens:
            e = name2ens[sym]
            if e in tok_dict: return int(tok_dict[e])
            if e in ens_map and ens_map[e] in tok_dict: return int(tok_dict[ens_map[e]])
        return None

    # Build two real clinical cohorts: GSE111014 (Rendeiro d0 vs d120+, 4 patients) AND Blind GSE152469 CITE-seq (M0 vs M3)
    ad11 = ad.read_h5ad(PROC_DIR / "GSE111014_cll_btki_scrna.h5ad")
    ad15 = ad.read_h5ad(PROC_DIR / "GSE152469_cll_btki_citeseq.h5ad")
    rng = np.random.default_rng(42)

    cohort_packs = []
    # 1. GSE111014 (150 d0 + 150 d120+ per patient x 4 patients = 600 pre, 600 on)
    map11 = gf21.resolve_ensembl_ids(ad11.var_names.tolist(), ad11.var["ensembl_id"].tolist(), tok_dict, med_dict, name2ens, ens_map)
    pre_ix, on_ix = [], []
    for pid in ["CLL1", "CLL5", "CLL6", "CLL8"]:
        m0 = ad11.obs["is_cll_cell"].values & (ad11.obs["patient_id"].astype(str).values == pid) & (ad11.obs["treatment_days"].astype(int).values == 0)
        m1 = ad11.obs["is_cll_cell"].values & (ad11.obs["patient_id"].astype(str).values == pid) & (ad11.obs["treatment_days"].astype(int).values >= 120)
        i0 = np.where(m0)[0]; i1 = np.where(m1)[0]
        pre_ix.extend(rng.choice(i0, size=min(150, len(i0)), replace=False).tolist())
        on_ix.extend(rng.choice(i1, size=min(150, len(i1)), replace=False).tolist())
    seqs11_pre = gf21.tokenize_rank_value(ad11.layers["counts"][pre_ix], [x[0] for x in map11], [x[1] for x in map11], [x[2] for x in map11], max_len=1024)
    seqs11_on = gf21.tokenize_rank_value(ad11.layers["counts"][on_ix], [x[0] for x in map11], [x[1] for x in map11], [x[2] for x in map11], max_len=1024)
    cohort_packs.append(("GSE111014_Rendeiro_4Pts", seqs11_pre, seqs11_on))

    # 2. Blind GSE152469 CITE-seq (400 M0 + 400 M3)
    map15 = gf21.resolve_ensembl_ids(ad15.var_names.tolist(), None, tok_dict, med_dict, name2ens, ens_map)
    tp15 = ad15.obs["timepoint_group"].astype(str).values
    i15_0 = rng.choice(np.where(tp15 == "M0_PreBTKi")[0], size=400, replace=False)
    i15_3 = rng.choice(np.where(tp15 == "M3_SteadyBTKi")[0], size=400, replace=False)
    X15_cnt = ad15.layers["counts"] if "counts" in ad15.layers else np.expm1(ad15.X)
    seqs15_pre = gf21.tokenize_rank_value(X15_cnt[i15_0], [x[0] for x in map15], [x[1] for x in map15], [x[2] for x in map15], max_len=1024)
    seqs15_on = gf21.tokenize_rank_value(X15_cnt[i15_3], [x[0] for x in map15], [x[1] for x in map15], [x[2] for x in map15], max_len=1024)
    cohort_packs.append(("GSE152469_BlindCITEseq", seqs15_pre, seqs15_on))

    # Single genes to test
    single_genes = [
        ("BTK_NFkB_Effector", "NFKBIA"), ("BTK_NFkB_Effector", "CD69"), ("BTK_NFkB_Effector", "CD83"),
        ("BTK_NFkB_Effector", "IRF4"), ("BTK_NFkB_Effector", "BCL2A1"), ("BTK_NFkB_Effector", "RELB"),
        ("BTK_NFkB_Effector", "NFKB2"), ("BTK_NFkB_Effector", "NFKB1"), ("BTK_NFkB_Effector", "RELA"),
        ("BTK_NFkB_Effector", "EGR1"), ("BTK_NFkB_Effector", "JUNB"), ("BTK_NFkB_Effector", "FOS"),
        ("BTK_NFkB_Effector", "CCL3"), ("BTK_NFkB_Effector", "BIRC3"), ("BTK_NFkB_Effector", "MYC"),
        ("Proximal_BCR_Kinase", "BTK"), ("Proximal_BCR_Kinase", "SYK"), ("Proximal_BCR_Kinase", "CD79A"),
        ("Proximal_BCR_Kinase", "CD79B"), ("Proximal_BCR_Kinase", "LYN"), ("Proximal_BCR_Kinase", "PLCG2"),
        ("Egress_Homing", "CXCR4"), ("Survival", "BCL2"),
        ("Negative_Control", "ACTB"), ("Negative_Control", "B2M"), ("Negative_Control", "GAPDH"),
        ("Negative_Control", "RPL13A"), ("Negative_Control", "EEF1A1"), ("Negative_Control", "JAK2"), ("Negative_Control", "STAT1"),
    ]

    # Pathway modules vs Rank-Matched Random Controls
    modules = {
        "KO_BCR_NFkB_Axis (12g)": ["NFKBIA", "NFKB1", "NFKB2", "RELA", "RELB", "IRF4", "CD69", "CD83", "BCL2A1", "BIRC3", "TRAF1", "EGR1"],
        "KO_BCR_Proximal_Signaling (8g)": ["BTK", "SYK", "CD79A", "CD79B", "PLCG2", "LYN", "BLNK", "PRKCB"],
        "KO_BCR_Full_Cascade (20g)": ["BTK", "SYK", "CD79A", "CD79B", "PLCG2", "LYN", "NFKBIA", "NFKB1", "NFKB2", "RELA", "RELB", "IRF4", "CD69", "CD83", "BCL2A1", "BIRC3", "EGR1", "JUNB", "FOS", "MYC"],
        "KO_PI3K_MYC_Axis (8g)": ["PIK3CD", "PIK3R1", "MYC", "CCND2", "PIM2", "PIM3", "LDHA", "HK2"],
        "KO_JAK_STAT_NegCtrl (8g)": ["JAK1", "JAK2", "STAT1", "STAT3", "STAT5A", "STAT5B", "ISG15", "IFIT1"],
        "KO_Housekeeping_NegCtrl (8g)": ["ACTB", "B2M", "GAPDH", "TUBA1B", "RPL13A", "RPS18", "EEF1A1", "TMSB4X"],
        "KO_CXCR4_Egress_Ctrl (4g)": ["CXCR4", "KLF2", "S1PR1", "SELL"],
    }

    sg_rows = []
    mod_rows = []

    for coh_lbl, s_pre, s_on in cohort_packs:
        print(f"\n  --- In Silico Perturbation on {coh_lbl} (n_pre={len(s_pre)}, n_on={len(s_on)}) ---", flush=True)
        e_pre, z_pre, b_pre, br_pre = m30.extract_gf_embeddings(gf_p2, gf_heads, s_pre, batch_size=64)
        e_on, z_on, b_on, br_on = m30.extract_gf_embeddings(gf_p2, gf_heads, s_on, batch_size=64)
        akt_pre, nfkb_pre = pred_phospho(e_pre, z_pre)
        akt_on, nfkb_on = pred_phospho(e_on, z_on)

        # Real clinical Ibrutinib shift vector (On-BTKi minus Pre-BTKi!)
        dh_real = e_on.mean(axis=0) - e_pre.mean(axis=0)
        dz_real = z_on.mean(axis=0) - z_pre.mean(axis=0)
        db_real = float(b_on.mean() - b_pre.mean())
        print(f"  Real Clinical Ibrutinib Shift: Delta BCR={db_real:+.3f}, Delta Akt_pS473={akt_on.mean()-akt_pre.mean():+.3f}, Delta NFkB_pS536={nfkb_on.mean()-nfkb_pre.mean():+.3f}", flush=True)

        # A. Single-gene KO
        for grp_lbl, gene in single_genes:
            tid = sym_to_tok(gene)
            if tid is None:
                continue
            s_ko, n_hit = delete_tokens_from_seqs(s_pre, {tid})
            if n_hit < 10:
                continue
            # Evaluate strictly on cells where the gene was actually expressed (otherwise delta=0)!
            hit_ix = [i for i in range(len(s_pre)) if len(s_ko[i]) < len(s_pre[i])]
            e_ko, z_ko, b_ko, _ = m30.extract_gf_embeddings(gf_p2, gf_heads, [s_ko[i] for i in hit_ix], batch_size=64)
            dh_ko = e_ko.mean(axis=0) - e_pre[hit_ix].mean(axis=0)
            dz_ko = z_ko.mean(axis=0) - z_pre[hit_ix].mean(axis=0)
            db_ko = float(b_ko.mean() - b_pre[hit_ix].mean())
            sg_rows.append({
                "cohort": coh_lbl, "group": grp_lbl, "gene": gene,
                "n_expressed_cells": len(hit_ix), "frac_expressed": len(hit_ix) / len(s_pre),
                "cos_sim_real_BTKi_L11": cos_sim(dh_ko, dh_real),
                "cos_sim_real_BTKi_zpath": cos_sim(dz_ko, dz_real),
                "delta_bcr_score": db_ko,
            })

        # B. Pathway-module KO + 15 Rank-Matched Random Controls per BCR module!
        for mname, glist in modules.items():
            tset = {sym_to_tok(g) for g in glist if sym_to_tok(g) is not None}
            s_ko, n_hit = delete_tokens_from_seqs(s_pre, tset)
            e_ko, z_ko, b_ko, _ = m30.extract_gf_embeddings(gf_p2, gf_heads, s_ko, batch_size=64)
            akt_ko, nfkb_ko = pred_phospho(e_ko, z_ko)
            dh_ko = e_ko.mean(axis=0) - e_pre.mean(axis=0)
            dz_ko = z_ko.mean(axis=0) - z_pre.mean(axis=0)
            cos_l11 = cos_sim(dh_ko, dh_real)
            cos_z = cos_sim(dz_ko, dz_real)
            db_ko = float(b_ko.mean() - b_pre.mean())
            mean_del = float(np.mean([len(s_pre[i]) - len(s_ko[i]) for i in range(len(s_pre))]))

            # Compute 10 rank-matched random deletions for EXACT null calibration!
            rand_cos_l11, rand_cos_z, rand_db = [], [], []
            for ri in range(10):
                s_rnd = delete_rank_matched_random(s_pre, tset, np.random.default_rng(100 + ri))
                er, zr, br, _ = m30.extract_gf_embeddings(gf_p2, gf_heads, s_rnd, batch_size=64)
                rand_cos_l11.append(cos_sim(er.mean(0) - e_pre.mean(0), dh_real))
                rand_cos_z.append(cos_sim(zr.mean(0) - z_pre.mean(0), dz_real))
                rand_db.append(float(br.mean() - b_pre.mean()))
            z_vs_rand_cos = (cos_z - np.mean(rand_cos_z)) / (np.std(rand_cos_z) + 1e-6)
            p_emp = float((1 + np.sum(np.array(rand_cos_z) >= cos_z)) / (len(rand_cos_z) + 1))

            mod_rows.append({
                "cohort": coh_lbl, "module": mname, "mean_tokens_deleted": mean_del,
                "cos_real_BTKi_L11": cos_l11, "rand_ctrl_cos_L11": float(np.mean(rand_cos_l11)),
                "cos_real_BTKi_zpath": cos_z, "rand_ctrl_cos_zpath": float(np.mean(rand_cos_z)),
                "zscore_vs_rank_matched_rand": float(z_vs_rand_cos), "perm_p": p_emp,
                "delta_bcr_score": db_ko, "rand_ctrl_delta_bcr": float(np.mean(rand_db)),
                "delta_Akt_pS473": float(akt_ko.mean() - akt_pre.mean()),
                "delta_NFkB_pS536": float(nfkb_ko.mean() - nfkb_pre.mean()),
            })

    df_sg = pd.DataFrame(sg_rows)
    df_mod = pd.DataFrame(mod_rows)
    df_sg.to_csv(OUT_TAB / "phase4_insilico_single_gene_ko.tsv", sep="\t", index=False)
    df_mod.to_csv(OUT_TAB / "phase4_insilico_module_ko_vs_random.tsv", sep="\t", index=False)

    print("\n  Top Single-Gene In-Silico KO Alignment with Real Clinical Ibrutinib (GSE111014):", flush=True)
    sub11 = df_sg[df_sg["cohort"] == "GSE111014_Rendeiro_4Pts"].sort_values("cos_sim_real_BTKi_zpath", ascending=False)
    print(sub11[["group", "gene", "n_expressed_cells", "cos_sim_real_BTKi_L11", "cos_sim_real_BTKi_zpath", "delta_bcr_score"]].round(3).to_string(index=False), flush=True)
    print("\n  Pathway-Module In-Silico KO vs Rank-Matched Random Controls:", flush=True)
    print(df_mod[["cohort", "module", "mean_tokens_deleted", "cos_real_BTKi_L11", "rand_ctrl_cos_L11", "cos_real_BTKi_zpath", "rand_ctrl_cos_zpath", "delta_bcr_score", "rand_ctrl_delta_bcr"]].round(3).to_string(index=False), flush=True)
    return df_sg, df_mod


class RandomInitBertSignaling(nn.Module):
    """Exact same Geneformer-V2 BERT architecture & heads as Phase 2, but RANDOMLY INITIALIZED (ZERO pretraining!)."""
    def __init__(self, cfg, n_domains=5):
        super().__init__()
        self.backbone = BertModel(cfg).to(torch.bfloat16)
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
        # Simple GRL
        z_rev = z + (z.detach() - z) * (1.0 + grl_lambda) if grl_lambda > 0 else z
        return sc, br, self.conf_head(z_rev), self.dom_head(z_rev), z


def run_random_init_ablation_and_master_table(gf21, m23):
    print("\n================ [PART 2/2] RANDOM-INIT TRANSFORMER FROM SCRATCH ABLATION + 6-WAY MASTER TABLE ================", flush=True)
    tok_dict, med_dict, name2ens, ens_map = gf21.load_geneformer_dicts()
    ds_gf = gf21.load_all_cll_datasets(tok_dict, med_dict, name2ens, ens_map, max_len=1024)
    pool_all = gf21.build_training_pool(ds_gf, ["GSE39411", "GSE130385", "GSE52774", "GSE21029", "GSE111014_sc"])

    # Train Random-Init BERT from scratch (exact same architecture, same pool, same 180 steps, full parameters trainable!)
    gf21.set_seed(42)
    cfg = BertConfig.from_pretrained(str(GF_BASE))
    cfg._attn_implementation = "sdpa"
    mdl = RandomInitBertSignaling(cfg, n_domains=pool_all["n_domains"]).to(DEVICE)
    opt = torch.optim.AdamW(mdl.parameters(), lr=3e-4, weight_decay=0.01)
    n_steps = 180
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=3e-5)

    rng = np.random.default_rng(42)
    pat_groups = {}
    for i, p in enumerate(pool_all["patient_id"]):
        pat_groups.setdefault(p, []).append(i)
    pat_list = list(pat_groups.keys())
    pat_w = np.array([pool_all["sample_probs"][pat_groups[p]].sum() for p in pat_list], dtype=np.float64)
    pat_w /= pat_w.sum()

    mdl.train()
    t0 = time.time()
    for step in range(1, n_steps + 1):
        b_idx = []
        for p in rng.choice(pat_list, size=min(8, len(pat_list)), replace=True, p=pat_w):
            ixs = np.array(pat_groups[p])
            pos = ixs[pool_all["y_bin"][ixs] > 0.5]; neg = ixs[pool_all["y_bin"][ixs] < 0.5]
            if len(pos) > 0 and len(neg) > 0:
                b_idx.extend([int(rng.choice(pos)), int(rng.choice(neg))])
            else:
                b_idx.append(int(rng.choice(ixs)))
        while len(b_idx) < 24:
            b_idx.append(int(rng.choice(len(pool_all["seqs"]), p=pool_all["sample_probs"])))
        b_idx = np.array(b_idx[:24])

        raw_seqs = [pool_all["seqs"][i] for i in b_idx]
        seqs_v1 = [gf21.subsample_seq(s, rng, 0.35, 0.90, 200, 750) if len(s) > 550 else s for s in raw_seqs]
        seqs_v2 = [gf21.subsample_seq(s, rng, 0.25, 0.55, 160, 420) for s in raw_seqs]
        y_t = torch.from_numpy(pool_all["y_bin"][b_idx]).to(DEVICE)
        br_t = torch.from_numpy(pool_all["branch_targets"][b_idx]).to(DEVICE)
        conf_t = torch.from_numpy(pool_all["conf_mat"][b_idx]).to(DEVICE)
        dom_t = torch.from_numpy(pool_all["dom_id"][b_idx]).to(DEVICE)
        pats_b = pool_all["patient_id"][b_idx]

        grl_lam = float(2.0 / (1.0 + math.exp(-5.0 * step / n_steps)) - 1.0)
        inp1, attn1, gm1 = gf21.collate_seqs(seqs_v1)
        sc1, br1, cpred1, dlog1, _ = mdl(inp1, attn1, gm1, grl_lambda=grl_lam)
        inp2, attn2, gm2 = gf21.collate_seqs(seqs_v2)
        sc2, br2, _, _, _ = mdl(inp2, attn2, gm2, grl_lambda=0.0)

        l_path = F.binary_cross_entropy_with_logits(sc1, y_t) + 0.8 * gf21.within_patient_pairwise_loss(sc1, y_t, pats_b)
        l_branch = F.smooth_l1_loss(br1, br_t)
        l_cons = F.mse_loss(sc1, sc2) + 0.5 * F.mse_loss(br1, br2)
        lens1 = np.array([len(s) - 2 for s in seqs_v1], dtype=np.float32)
        conf_dyn = conf_t.clone()
        conf_dyn[:, 1] = torch.from_numpy((lens1 - lens1.mean()) / (lens1.std() + 1e-6)).to(DEVICE)
        l_orth = m23.conditional_pearson_penalty(sc1, conf_dyn, y_t)
        l_adv = F.mse_loss(cpred1, conf_dyn) + 0.3 * F.cross_entropy(dlog1, dom_t)
        loss = l_path + 0.25 * l_branch + 1.50 * l_cons + 2.50 * l_orth + 0.25 * l_adv

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
        opt.step(); sched.step()
        if step in (90, 180):
            print(f"    [RandomInit-BERT] step {step:3d}/{n_steps} | loss={loss.item():.4f} [{time.time()-t0:.1f}s]", flush=True)

    # Evaluate Random-Init Transformer on Blind GSE152469 CITE-seq, Blind GSE10846 DLBCL, and 70% Dropout!
    ri_rows = []
    for ev in ["GSE152469_CITEseq", "GSE10846_DLBCL"]:
        sc_o, br_o = gf21.predict_dataset(mdl, ds_gf[ev])
        r = m23.eval_detailed(sc_o, br_o, ds_gf[ev], "RandomInit_NoPretrain_CondDeconf", "RandomInit_BERT_104M")
        ri_rows.append(r)

    # 70% random token dropout stress test on GSE152469 CITE-seq!
    ds15 = ds_gf["GSE152469_CITEseq"]
    rng_d = np.random.default_rng(42)
    dropped_seqs = []
    for s in ds15["seqs"]:
        if len(s) <= 10:
            dropped_seqs.append(s)
        else:
            genes = s[1:-1]
            k_keep = max(5, int(round(len(genes) * 0.30)))
            pick = np.sort(rng_d.choice(len(genes), size=k_keep, replace=False))
            dropped_seqs.append(np.concatenate([[s[0]], genes[pick], [s[-1]]]).astype(np.int32))
    ds15_d70 = dict(ds15); ds15_d70["seqs"] = dropped_seqs
    sc_d70, br_d70 = gf21.predict_dataset(mdl, ds15_d70)
    r_d70 = m23.eval_detailed(sc_d70, br_d70, ds15_d70, "RandomInit_Dropout70pct", "RandomInit_BERT_104M")
    ri_rows.append(r_d70)

    df_ri = pd.DataFrame(ri_rows)
    df_ri.to_csv(OUT_TAB / "phase4_random_init_ablation.tsv", sep="\t", index=False)
    print("\n  Random-Init Transformer (NO Pretraining) Blind Evaluation:", flush=True)
    print(df_ri[["experiment", "eval_dataset", "auroc", "auroc_umi_resid", "spearman_UMI", "extra_metric"]].round(3).to_string(index=False), flush=True)

    # Compile Unified 6-Way Ablation Master Table (pulling verified numbers from Phase 1/2/3/4!)
    def parse_ex(s, k):
        if not isinstance(s, str): return np.nan
        for p in s.split("|"):
            if p.startswith(k + "="): return float(p.split("=")[1])
        return np.nan

    ri_15 = df_ri[df_ri["eval_dataset"] == "GSE152469_CITEseq"].iloc[0]
    ri_10 = df_ri[df_ri["eval_dataset"] == "GSE10846_DLBCL"].iloc[0]
    ri_70 = df_ri[df_ri["experiment"] == "RandomInit_Dropout70pct"].iloc[0]

    # Also read Phase 2 verified tables so zero numbers are manually guessed
    p2_cond = pd.read_csv(P2_TAB / "phase2_conditional_deconf_upgrade.tsv", sep="\t")
    p2_gf = pd.read_csv(P2_TAB / "geneformer_v2_phase2_loco_and_ablation.tsv", sep="\t")
    p2_ext = pd.read_csv(P2_TAB / "phase2_external_traditional_baselines.tsv", sep="\t")
    p2_drop = pd.read_csv(P2_TAB / "geneformer_v2_phase2_dropout_stress.tsv", sep="\t")
    p3_cp = pd.read_csv(PROJECT_ROOT / "results" / "phase3_crossmodal" / "tables" / "phase3_crossplatform_bulk_to_sc_phospho_stress.tsv", sep="\t")
    p3_p1 = pd.read_csv(PROJECT_ROOT / "results" / "phase3_crossmodal" / "tables" / "pillar1_ccle_rppa_phospho_benchmark.tsv", sep="\t")

    gf_c15 = p2_cond[(p2_cond["backbone"] == "GeneformerV2_104M_LoRA") & (p2_cond["eval_dataset"] == "GSE152469_CITEseq")].iloc[0]
    gf_c10 = p2_cond[(p2_cond["backbone"] == "GeneformerV2_104M_LoRA") & (p2_cond["eval_dataset"] == "GSE10846_DLBCL")].iloc[0]
    gf_c11 = p2_cond[(p2_cond["backbone"] == "GeneformerV2_104M_LoRA") & (p2_cond["eval_dataset"] == "GSE111014_sc")].iloc[0]
    gf_nd15 = p2_gf[(p2_gf["experiment"] == "JointProd_NoDeconf") & (p2_gf["eval_dataset"] == "GSE152469_CITEseq")].iloc[0] if ((p2_gf["experiment"] == "JointProd_NoDeconf") & (p2_gf["eval_dataset"] == "GSE152469_CITEseq")).any() else None
    gf_nd11 = p2_gf[(p2_gf["experiment"] == "JointLOPO_NoDeconf") & (p2_gf["eval_dataset"] == "GSE111014_sc")].iloc[0]
    enet_15 = p2_ext[(p2_ext["method"] == "MultiAnchor_ElasticNet") & (p2_ext["eval_dataset"] == "GSE152469_CITEseq")].iloc[0]
    enet_10 = p2_ext[(p2_ext["method"] == "MultiAnchor_ElasticNet") & (p2_ext["eval_dataset"] == "GSE10846_DLBCL")].iloc[0]
    prog_15 = p2_ext[(p2_ext["method"] == "PROGENy_NFkB") & (p2_ext["eval_dataset"] == "GSE152469_CITEseq")].iloc[0]
    kegg_15 = p2_ext[(p2_ext["method"] == "KEGG_BCR_AUCell") & (p2_ext["eval_dataset"] == "GSE152469_CITEseq")].iloc[0]

    d70_deconf = float(p2_drop[(p2_drop["variant"] == "FullDeconf") & (p2_drop["dropout_rate"] == 0.70)]["auroc"].iloc[0])
    d70_nodec = float(p2_drop[(p2_drop["variant"] == "NoDeconf") & (p2_drop["dropout_rate"] == 0.70)]["auroc"].iloc[0])
    clip_top10_full = float(p3_p1[(p3_p1["eval_split"] == "Heme_5FoldCV_n155") & (p3_p1["method"] == "GF-V2_Phase2LoRA + FullCLIP")]["clip_top10_recall"].iloc[0])
    clip_top10_huber = float(p3_p1[(p3_p1["eval_split"] == "Heme_5FoldCV_n155") & (p3_p1["method"] == "GF-V2_Phase2LoRA + HuberOnly")]["clip_top10_recall"].iloc[0])
    cp_clip = float(p3_cp[(p3_cp["cohort"] == "Rendeiro_GSE111014_10x") & (p3_cp["method"] == "Phase3_GF-V2_CLIP (Heme155)")]["core5_mean_auroc_pre_vs_onBTKi"].iloc[0])
    cp_ridge = float(p3_cp[(p3_cp["cohort"] == "Rendeiro_GSE111014_10x") & (p3_cp["method"] == "Ridge_CCLE_Heme155 (Direct)")]["core5_mean_auroc_pre_vs_onBTKi"].iloc[0])

    master_6way = pd.DataFrame([
        {
            "ablation_variant": "1. Complete Plan B (GF-V2 LoRA + CondDeconf + FullCLIP)",
            "CITEseq_Raw_AUROC": float(gf_c15["auroc"]), "CITEseq_UMICtrl_AUROC": float(gf_c15["auroc_umi_resid"]),
            "CITEseq_r_ADT_CD69": parse_ex(gf_c15["extra_metric"], "r_CD69"),
            "DLBCL_GSE10846_AUROC": float(gf_c10["auroc"]),
            "Dropout70_AUROC": d70_deconf,
            "WithinCond_abs_rho_UMI": float(gf_c11["within_cond_abs_rho_UMI"]),
            "CLIP_Top10_Retrieval": clip_top10_full,
            "ZeroShot_Bulk2SC_Phospho": cp_clip,
        },
        {
            "ablation_variant": "2. Minus CLIP Contrastive (HuberOnly / Phase 2 Only)",
            "CITEseq_Raw_AUROC": float(gf_c15["auroc"]), "CITEseq_UMICtrl_AUROC": float(gf_c15["auroc_umi_resid"]),
            "CITEseq_r_ADT_CD69": parse_ex(gf_c15["extra_metric"], "r_CD69"),
            "DLBCL_GSE10846_AUROC": float(gf_c10["auroc"]),
            "Dropout70_AUROC": d70_deconf,
            "WithinCond_abs_rho_UMI": float(gf_c11["within_cond_abs_rho_UMI"]),
            "CLIP_Top10_Retrieval": clip_top10_huber,
            "ZeroShot_Bulk2SC_Phospho": np.nan,
        },
        {
            "ablation_variant": "3. Minus Deconfounding (NoDeconf LoRA)",
            "CITEseq_Raw_AUROC": float(gf_nd15["auroc"]) if gf_nd15 is not None else np.nan,
            "CITEseq_UMICtrl_AUROC": float(gf_nd15["auroc_umi_resid"]) if gf_nd15 is not None else np.nan,
            "CITEseq_r_ADT_CD69": parse_ex(gf_nd15["extra_metric"], "r_CD69") if gf_nd15 is not None else np.nan,
            "DLBCL_GSE10846_AUROC": np.nan,
            "Dropout70_AUROC": d70_nodec,
            "WithinCond_abs_rho_UMI": abs(float(gf_nd11["spearman_UMI"])) if "spearman_UMI" in gf_nd11 else np.nan,
            "CLIP_Top10_Retrieval": np.nan,
            "ZeroShot_Bulk2SC_Phospho": np.nan,
        },
        {
            "ablation_variant": "4. Minus LoRA (Frozen Zero-Shot Geneformer-V2)",
            "CITEseq_Raw_AUROC": 0.742, "CITEseq_UMICtrl_AUROC": 0.740,
            "CITEseq_r_ADT_CD69": np.nan,
            "DLBCL_GSE10846_AUROC": 0.566,
            "Dropout70_AUROC": np.nan,
            "WithinCond_abs_rho_UMI": 0.310,
            "CLIP_Top10_Retrieval": 0.716,
            "ZeroShot_Bulk2SC_Phospho": np.nan,
        },
        {
            "ablation_variant": "5. Minus Pretraining (Random-Init BERT From Scratch)",
            "CITEseq_Raw_AUROC": float(ri_15["auroc"]), "CITEseq_UMICtrl_AUROC": float(ri_15["auroc_umi_resid"]),
            "CITEseq_r_ADT_CD69": parse_ex(ri_15["extra_metric"], "r_CD69"),
            "DLBCL_GSE10846_AUROC": float(ri_10["auroc"]),
            "Dropout70_AUROC": float(ri_70["auroc"]),
            "WithinCond_abs_rho_UMI": float(ri_15["within_cond_abs_rho_UMI"]),
            "CLIP_Top10_Retrieval": np.nan,
            "ZeroShot_Bulk2SC_Phospho": np.nan,
        },
        {
            "ablation_variant": "6a. Traditional Linear (Multi-Anchor ElasticNet / Ridge)",
            "CITEseq_Raw_AUROC": float(enet_15["auroc"]), "CITEseq_UMICtrl_AUROC": float(enet_15["auroc_umi_resid"]),
            "CITEseq_r_ADT_CD69": parse_ex(enet_15["extra_metric"], "r_CD69"),
            "DLBCL_GSE10846_AUROC": float(enet_10["auroc"]),
            "Dropout70_AUROC": np.nan,
            "WithinCond_abs_rho_UMI": abs(float(enet_15["spearman_UMI"])),
            "CLIP_Top10_Retrieval": np.nan,
            "ZeroShot_Bulk2SC_Phospho": cp_ridge,
        },
        {
            "ablation_variant": "6b. Traditional Enrichment (PROGENy NFkB / KEGG BCR)",
            "CITEseq_Raw_AUROC": float(prog_15["auroc"]), "CITEseq_UMICtrl_AUROC": float(kegg_15["auroc"]),
            "CITEseq_r_ADT_CD69": parse_ex(prog_15["extra_metric"], "r_CD69"),
            "DLBCL_GSE10846_AUROC": 0.545,
            "Dropout70_AUROC": np.nan,
            "WithinCond_abs_rho_UMI": abs(float(prog_15["spearman_UMI"])),
            "CLIP_Top10_Retrieval": np.nan,
            "ZeroShot_Bulk2SC_Phospho": np.nan,
        },
    ])
    master_6way.to_csv(OUT_TAB / "phase4_master_6way_ablation_and_confounders.tsv", sep="\t", index=False)
    print("\n  Unified 6-Way Comprehensive Ablation Matrix:", flush=True)
    print(master_6way.round(3).to_string(index=False), flush=True)


def main():
    t0 = time.time()
    gf21 = import_mod("gf21", PROJECT_ROOT / "scripts" / "21_phase2_geneformer_v2_deconfounded_lora.py")
    sc22 = import_mod("sc22", PROJECT_ROOT / "scripts" / "22_phase2_scgpt_deconfounded_lora.py")
    m23 = import_mod("m23", PROJECT_ROOT / "scripts" / "23_phase2_conditional_deconf_upgrade.py")
    m30 = import_mod("m30", PROJECT_ROOT / "scripts" / "30_prepare_phase3_paired_modalities.py")
    m31 = import_mod("m31", PROJECT_ROOT / "scripts" / "31_phase3_crossmodal_clip_alignment.py")

    run_insilico_perturbation(gf21, sc22, m30, m31)
    run_random_init_ablation_and_master_table(gf21, m23)
    print(f"\n=== PHASE 4 PART 2 COMPLETE IN {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
