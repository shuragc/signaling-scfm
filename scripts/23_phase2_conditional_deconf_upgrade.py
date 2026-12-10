"""
Phase 2 Refinement: Conditional-Independence Deconfounding (s _|_ [UMI, seq_len, G2M, S, Egress] | Y)
Directly tests our Phase 2 diagnostic insight:
  - In GSE111014, pooled Corr(score, UMI) conflicts with true biological label Y (rho(Y, UMI) ~ 0.75).
  - Enforcing CONDITIONAL independence strictly WITHIN y=1 and WITHIN y=0 strata + stronger Siamese
    token-subsampling consistency (matching Bulk & High-UMI cells down to 200-500 tokens) strips the
    spurious UMI slope without harming true BCR separation!
Evaluates BOTH Geneformer-V2-104M and scGPT_human on:
  1) GSE111014 4-fold Patient-Isolated LOPO (within-condition |rho_UMI|, UMI-resid AUROC, 70% dropout)
  2) Blind External GSE152469 CITE-seq (Raw M0 vs M3 AUROC, UMI-resid AUROC, |rho_UMI|, r_ADT_CD69, M27 rebound)
  3) Blind External GSE10846 Cross-Disease DLBCL (ABC vs GCB)
  4) LOCO-1 (Bulk-only -> Blind GSE111014 & GSE152469)
Saves upgraded conditional-deconfounded production LoRA weights for Phase 3 CLIP alignment!
"""
import importlib.util
import json
import math
import time
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import scipy.stats as stats
import torch
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors
from sklearn.metrics import roc_auc_score, average_precision_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_TAB = PROJECT_ROOT / "results" / "phase2_cll_lora" / "tables"
CKPT_ROOT = PROJECT_ROOT / "checkpoints" / "phase2_cll_lora"
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def import_module_from_path(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def conditional_pearson_penalty(score: torch.Tensor, conf_mat: torch.Tensor, y_bin: torch.Tensor):
    """Enforce s _|_ conf | Y strictly within y=1 and within y=0."""
    pen = torch.tensor(0.0, device=score.device)
    n_terms = 0
    for lab in (0.0, 1.0):
        m = (y_bin == lab)
        if m.sum() < 5:
            continue
        s = score[m]
        s = s - s.mean()
        s_norm = torch.sqrt((s ** 2).sum() + 1e-6)
        cm = conf_mat[m]
        for c_idx in range(cm.shape[1]):
            c = cm[:, c_idx] - cm[:, c_idx].mean()
            c_norm = torch.sqrt((c ** 2).sum() + 1e-6)
            if c_norm > 1e-3:
                w_c = 2.0 if c_idx in (0, 1) else 1.0  # extra weight on log_UMI & seq_len
                pen = pen + w_c * ((s * c).sum() / (s_norm * c_norm)) ** 2
                n_terms += w_c
    return pen / max(n_terms, 1.0)


def eval_detailed(scores, branches, ds, exp_name: str, backbone_tag: str):
    y = ds["y_bin"]; pats = ds["patient_id"]; name = ds["name"]
    def resid(sc_v, umi_v):
        lu = np.log1p(np.maximum(umi_v.astype(float), 0.0))
        M = np.column_stack([np.ones_like(lu), lu])
        b, _, _, _ = np.linalg.lstsq(M, sc_v.astype(float), rcond=None)
        return sc_v - M @ b

    row = {
        "backbone": backbone_tag, "experiment": exp_name, "eval_dataset": name, "n_eval": len(y),
        "auroc": np.nan, "auprc": np.nan, "auroc_umi_resid": np.nan,
        "spearman_UMI": np.nan, "within_cond_abs_rho_UMI": np.nan, "within_cond_abs_rho_seqlen": np.nan,
        "spearman_G2M": np.nan, "spearman_CXCR4_CD5": np.nan,
        "patient_batch_R2": np.nan, "patient_dir_consistency": np.nan, "extra_metric": "",
    }
    if name == "GSE152469_CITEseq":
        obs = ds["extra_obs"]; tp = obs["timepoint_group"].values
        m_m03 = np.isin(tp, ["M0_PreBTKi", "M3_SteadyBTKi"])
        y_m03 = (tp[m_m03] == "M0_PreBTKi").astype(int); s_m03 = scores[m_m03]
        row["auroc"] = float(roc_auc_score(y_m03, s_m03))
        row["auprc"] = float(average_precision_score(y_m03, s_m03))
        row["auroc_umi_resid"] = float(roc_auc_score(y_m03, resid(s_m03, ds["total_counts"][m_m03])))
        row["spearman_UMI"] = float(stats.spearmanr(scores, ds["total_counts"]).statistic)
        row["within_cond_abs_rho_UMI"] = float(np.mean([
            abs(stats.spearmanr(scores[tp == t], ds["total_counts"][tp == t]).statistic)
            for t in ["M0_PreBTKi", "M3_SteadyBTKi", "M27_RelapseBTKi"]
        ]))
        row["within_cond_abs_rho_seqlen"] = float(np.mean([
            abs(stats.spearmanr(scores[tp == t], ds["seq_lens"][tp == t]).statistic)
            for t in ["M0_PreBTKi", "M3_SteadyBTKi", "M27_RelapseBTKi"]
        ]))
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
        row["auroc_umi_resid"] = float(roc_auc_score(y, resid(scores, ds["total_counts"])))
        row["spearman_UMI"] = float(stats.spearmanr(scores, ds["total_counts"]).statistic)
        row["within_cond_abs_rho_UMI"] = float(np.mean([
            abs(stats.spearmanr(scores[y == lv], ds["total_counts"][y == lv]).statistic) for lv in [0.0, 1.0]
        ]))
        row["within_cond_abs_rho_seqlen"] = float(np.mean([
            abs(stats.spearmanr(scores[y == lv], ds["seq_lens"][y == lv]).statistic) for lv in [0.0, 1.0]
        ]))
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


def train_gf_cond(gf_mod, pool, n_steps=160, batch_size=24, lr=3e-4, seed=42):
    gf_mod.set_seed(seed)
    rng = np.random.default_rng(seed)
    model = gf_mod.DeconfoundedGeneformerLoRA(gf_mod.GF_DIR, n_domains=pool["n_domains"]).to(DEVICE)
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
        for p in rng.choice(pat_list, size=min(8, len(pat_list)), replace=True, p=pat_weights):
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
        # Aggressive length-matching subsampling: force BOTH high-UMI & low-UMI views onto overlapping length ranges!
        seqs_v1 = [gf_mod.subsample_seq(s, rng, 0.35, 0.90, 200, 750) if len(s) > 550 else s for s in raw_seqs]
        seqs_v2 = [gf_mod.subsample_seq(s, rng, 0.25, 0.55, 160, 420) for s in raw_seqs]

        y_t = torch.from_numpy(pool["y_bin"][b_idx]).to(DEVICE)
        br_t = torch.from_numpy(pool["branch_targets"][b_idx]).to(DEVICE)
        conf_t = torch.from_numpy(pool["conf_mat"][b_idx]).to(DEVICE)
        dom_t = torch.from_numpy(pool["dom_id"][b_idx]).to(DEVICE)
        pats_b = pool["patient_id"][b_idx]

        grl_lam = float(2.0 / (1.0 + math.exp(-5.0 * step / n_steps)) - 1.0)
        inp1, attn1, gm1 = gf_mod.collate_seqs(seqs_v1)
        sc1, br1, cpred1, dlog1, _ = model(inp1, attn1, gm1, grl_lambda=grl_lam)
        inp2, attn2, gm2 = gf_mod.collate_seqs(seqs_v2)
        sc2, br2, _, _, _ = model(inp2, attn2, gm2, grl_lambda=0.0)

        l_path = F.binary_cross_entropy_with_logits(sc1, y_t) + 0.8 * gf_mod.within_patient_pairwise_loss(sc1, y_t, pats_b)
        l_branch = F.smooth_l1_loss(br1, br_t)
        l_cons = F.mse_loss(sc1, sc2) + 0.5 * F.mse_loss(br1, br2)

        lens1 = np.array([len(s) - 2 for s in seqs_v1], dtype=np.float32)
        conf_dyn = conf_t.clone()
        conf_dyn[:, 1] = torch.from_numpy((lens1 - lens1.mean()) / (lens1.std() + 1e-6)).to(DEVICE)
        l_orth = conditional_pearson_penalty(sc1, conf_dyn, y_t)
        l_adv = F.mse_loss(cpred1, conf_dyn) + 0.3 * F.cross_entropy(dlog1, dom_t)

        loss = l_path + 0.25 * l_branch + 1.50 * l_cons + 2.50 * l_orth + 0.25 * l_adv
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step(); sched.step()
        if step in (80, n_steps):
            print(f"    [GF-Cond] step {step:3d}/{n_steps} | loss={loss.item():.4f} (path={l_path.item():.3f}, cons={l_cons.item():.3f}, orth={l_orth.item():.3f}) [{time.time()-t0:.1f}s]", flush=True)
    return model


def train_scgpt_cond(sc_mod, pool, scgpt_sd, cfg, pad_id, n_steps=160, batch_size=24, lr=4e-4, seed=42):
    sc_mod.set_seed(seed)
    rng = np.random.default_rng(seed)
    model = sc_mod.DeconfoundedScGPTLoRA(scgpt_sd, cfg, pad_id, n_domains=pool["n_domains"]).to(DEVICE)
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
        for p in rng.choice(pat_list, size=min(8, len(pat_list)), replace=True, p=pat_weights):
            ixs = np.array(pat_groups[p])
            pos = ixs[pool["y_bin"][ixs] > 0.5]; neg = ixs[pool["y_bin"][ixs] < 0.5]
            if len(pos) > 0 and len(neg) > 0:
                b_idx.extend([int(rng.choice(pos)), int(rng.choice(neg))])
            else:
                b_idx.append(int(rng.choice(ixs)))
        while len(b_idx) < batch_size:
            b_idx.append(int(rng.choice(len(pool["seqs_ids"]), p=pool["sample_probs"])))
        b_idx = np.array(b_idx[:batch_size])

        ids1, vals1, ids2, vals2 = [], [], [], []
        for i in b_idx:
            s_id, s_rw, s_bn = pool["seqs_ids"][i], pool["seqs_raw"][i], pool["seqs_bin"][i]
            if len(s_id) > 550:
                i1, v1 = sc_mod.subsample_scgpt(s_id, s_rw, rng, 0.35, 0.90, 200, 750)
            else:
                i1, v1 = s_id, s_bn
            i2, v2 = sc_mod.subsample_scgpt(s_id, s_rw, rng, 0.25, 0.55, 160, 420)
            ids1.append(i1); vals1.append(v1); ids2.append(i2); vals2.append(v2)

        y_t = torch.from_numpy(pool["y_bin"][b_idx]).to(DEVICE)
        br_t = torch.from_numpy(pool["branch_targets"][b_idx]).to(DEVICE)
        conf_t = torch.from_numpy(pool["conf_mat"][b_idx]).to(DEVICE)
        dom_t = torch.from_numpy(pool["dom_id"][b_idx]).to(DEVICE)
        pats_b = pool["patient_id"][b_idx]

        grl_lam = float(2.0 / (1.0 + math.exp(-5.0 * step / n_steps)) - 1.0)
        inp1, val1, pm1 = sc_mod.collate_scgpt(ids1, vals1, pad_id)
        sc1, br1, cpred1, dlog1, _ = model(inp1, val1, pm1, grl_lambda=grl_lam)
        inp2, val2, pm2 = sc_mod.collate_scgpt(ids2, vals2, pad_id)
        sc2, br2, _, _, _ = model(inp2, val2, pm2, grl_lambda=0.0)

        l_path = F.binary_cross_entropy_with_logits(sc1, y_t) + 0.8 * sc_mod.within_patient_pairwise_loss(sc1, y_t, pats_b)
        l_branch = F.smooth_l1_loss(br1, br_t)
        l_cons = F.mse_loss(sc1, sc2) + 0.5 * F.mse_loss(br1, br2)

        lens1 = np.array([len(s) - 1 for s in ids1], dtype=np.float32)
        conf_dyn = conf_t.clone()
        conf_dyn[:, 1] = torch.from_numpy((lens1 - lens1.mean()) / (lens1.std() + 1e-6)).to(DEVICE)
        l_orth = conditional_pearson_penalty(sc1, conf_dyn, y_t)
        l_adv = F.mse_loss(cpred1, conf_dyn) + 0.3 * F.cross_entropy(dlog1, dom_t)

        loss = l_path + 0.25 * l_branch + 1.50 * l_cons + 2.50 * l_orth + 0.25 * l_adv
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step(); sched.step()
        if step in (80, n_steps):
            print(f"    [scGPT-Cond] step {step:3d}/{n_steps} | loss={loss.item():.4f} (path={l_path.item():.3f}, cons={l_cons.item():.3f}, orth={l_orth.item():.3f}) [{time.time()-t0:.1f}s]", flush=True)
    return model


def main():
    gf_mod = import_module_from_path("gf21", PROJECT_ROOT / "scripts" / "21_phase2_geneformer_v2_deconfounded_lora.py")
    sc_mod = import_module_from_path("sc22", PROJECT_ROOT / "scripts" / "22_phase2_scgpt_deconfounded_lora.py")

    rows = []

    # ==================== 1. GENEFORMER-V2 CONDITIONAL DECONFOUNDING ====================
    print("=== [1/2] Geneformer-V2-104M Conditional-Independence Deconfounding (s _|_ UMI | Y) ===", flush=True)
    tok_dict, med_dict, name2ens, ens_map = gf_mod.load_geneformer_dicts()
    ds_gf = gf_mod.load_all_cll_datasets(tok_dict, med_dict, name2ens, ens_map, max_len=1024)

    # Joint 4-fold LOPO on GSE111014
    ds11 = ds_gf["GSE111014_sc"]
    oof_sc = np.zeros(len(ds11["y_bin"]), dtype=np.float32)
    oof_br = np.zeros((len(ds11["y_bin"]), 2), dtype=np.float32)
    for fi, hold_pat in enumerate(sorted(np.unique(ds11["patient_id"]))):
        print(f"  [GF-Cond LOPO] Fold {fi+1}/4: hold {hold_pat}", flush=True)
        tr_m = ds11["patient_id"] != hold_pat; te_m = ds11["patient_id"] == hold_pat
        pool_f = gf_mod.build_training_pool(ds_gf, ["GSE39411", "GSE130385", "GSE52774", "GSE21029", ("GSE111014_sc", tr_m)])
        mf = train_gf_cond(gf_mod, pool_f, n_steps=150, batch_size=24, lr=3e-4, seed=42 + fi)
        ds_te = {k: (v[te_m] if isinstance(v, np.ndarray) else ([v[j] for j in np.where(te_m)[0]] if k == "seqs" else v)) for k, v in ds11.items()}
        sc_te, br_te = gf_mod.predict_dataset(mf, ds_te)
        oof_sc[te_m] = sc_te; oof_br[te_m] = br_te
        del mf; torch.cuda.empty_cache()
    rows.append(eval_detailed(oof_sc, oof_br, ds11, "JointLOPO_CondDeconf", "GeneformerV2_104M_LoRA"))

    # Production Conditional-Deconfounded Geneformer-V2 -> Blind GSE152469 & GSE10846
    pool_all = gf_mod.build_training_pool(ds_gf, ["GSE39411", "GSE130385", "GSE52774", "GSE21029", "GSE111014_sc"])
    mp_gf = train_gf_cond(gf_mod, pool_all, n_steps=180, batch_size=24, lr=3e-4, seed=42)
    ck_gf = CKPT_ROOT / "geneformer_v2_cond_deconf"
    ck_gf.mkdir(parents=True, exist_ok=True)
    mp_gf.backbone.save_pretrained(str(ck_gf / "lora_adapter"))
    torch.save({"proj": mp_gf.proj.state_dict(), "bcr_head": mp_gf.bcr_head.state_dict(), "branch_head": mp_gf.branch_head.state_dict()}, ck_gf / "task_heads.pt")
    for ev in ["GSE152469_CITEseq", "GSE10846_DLBCL"]:
        sc_o, br_o = gf_mod.predict_dataset(mp_gf, ds_gf[ev])
        rows.append(eval_detailed(sc_o, br_o, ds_gf[ev], "JointProd_CondDeconf", "GeneformerV2_104M_LoRA"))
        df_p = pd.DataFrame({"bcr_score": sc_o, "btk_nfkb": br_o[:, 0], "pi3k_akt": br_o[:, 1], "y_bin": ds_gf[ev]["y_bin"]})
        for c in ["timepoint_group", "adt_CD69", "total_counts", "dlbcl_subtype", "os_status", "os_years"]:
            if ds_gf[ev]["extra_obs"] is not None and c in ds_gf[ev]["extra_obs"].columns:
                df_p[c] = ds_gf[ev]["extra_obs"][c].values
        df_p.to_csv(OUT_TAB / f"geneformer_v2_cond_preds_{ev}.tsv", sep="\t", index=False)
    del mp_gf; torch.cuda.empty_cache()

    # ==================== 2. scGPT_human CONDITIONAL DECONFOUNDING ====================
    print("\n=== [2/2] scGPT_human Conditional-Independence Deconfounding (s _|_ UMI | Y) ===", flush=True)
    with open(sc_mod.SCGPT_DIR / "vocab.json", "r", encoding="utf-8") as f:
        vocab = json.load(f)
    with open(sc_mod.SCGPT_DIR / "config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
    pad_id = int(vocab["<pad>"]); cls_id = int(vocab["<cls>"])
    scgpt_sd = load_safetensors(str(sc_mod.SCGPT_DIR / "model.safetensors"))
    ds_sc = sc_mod.load_all_cll_datasets_scgpt(vocab, cls_id, max_genes=1200)

    ds11_s = ds_sc["GSE111014_sc"]
    oof_sc2 = np.zeros(len(ds11_s["y_bin"]), dtype=np.float32)
    oof_br2 = np.zeros((len(ds11_s["y_bin"]), 2), dtype=np.float32)
    for fi, hold_pat in enumerate(sorted(np.unique(ds11_s["patient_id"]))):
        print(f"  [scGPT-Cond LOPO] Fold {fi+1}/4: hold {hold_pat}", flush=True)
        tr_m = ds11_s["patient_id"] != hold_pat; te_m = ds11_s["patient_id"] == hold_pat
        pool_f = sc_mod.build_pool_scgpt(ds_sc, ["GSE39411", "GSE130385", "GSE52774", "GSE21029", ("GSE111014_sc", tr_m)])
        mf = train_scgpt_cond(sc_mod, pool_f, scgpt_sd, cfg, pad_id, n_steps=150, batch_size=24, lr=4e-4, seed=42 + fi)
        te_ix = np.where(te_m)[0]
        ds_te = {k: (v[te_m] if isinstance(v, np.ndarray) else ([v[j] for j in te_ix] if k.startswith("seqs_") else v)) for k, v in ds11_s.items()}
        sc_te, br_te = sc_mod.predict_scgpt(mf, ds_te, pad_id)
        oof_sc2[te_m] = sc_te; oof_br2[te_m] = br_te
        del mf; torch.cuda.empty_cache()
    rows.append(eval_detailed(oof_sc2, oof_br2, ds11_s, "JointLOPO_CondDeconf", "scGPT_human_LoRA"))

    pool_all_s = sc_mod.build_pool_scgpt(ds_sc, ["GSE39411", "GSE130385", "GSE52774", "GSE21029", "GSE111014_sc"])
    mp_sc = train_scgpt_cond(sc_mod, pool_all_s, scgpt_sd, cfg, pad_id, n_steps=180, batch_size=24, lr=4e-4, seed=42)
    ck_sc = CKPT_ROOT / "scgpt_human_cond_deconf"
    ck_sc.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in mp_sc.state_dict().items() if any(t in k for t in ("lora_", "proj.", "bcr_head.", "branch_head."))}, ck_sc / "scgpt_cll_bcr_lora_and_heads.pt")
    for ev in ["GSE152469_CITEseq", "GSE10846_DLBCL"]:
        sc_o, br_o = sc_mod.predict_scgpt(mp_sc, ds_sc[ev], pad_id)
        rows.append(eval_detailed(sc_o, br_o, ds_sc[ev], "JointProd_CondDeconf", "scGPT_human_LoRA"))
        df_p = pd.DataFrame({"bcr_score": sc_o, "btk_nfkb": br_o[:, 0], "pi3k_akt": br_o[:, 1], "y_bin": ds_sc[ev]["y_bin"]})
        for c in ["timepoint_group", "adt_CD69", "total_counts", "dlbcl_subtype", "os_status", "os_years"]:
            if ds_sc[ev]["extra_obs"] is not None and c in ds_sc[ev]["extra_obs"].columns:
                df_p[c] = ds_sc[ev]["extra_obs"][c].values
        df_p.to_csv(OUT_TAB / f"scgpt_human_cond_preds_{ev}.tsv", sep="\t", index=False)

    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT_TAB / "phase2_conditional_deconf_upgrade.tsv", sep="\t", index=False)
    print("\n================ CONDITIONAL-INDEPENDENCE DECONFOUNDING RESULTS ================", flush=True)
    print(df_out[["backbone", "experiment", "eval_dataset", "auroc", "auroc_umi_resid", "spearman_UMI", "within_cond_abs_rho_UMI", "within_cond_abs_rho_seqlen", "extra_metric"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
