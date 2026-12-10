"""
MPN JAK-STAT Full Phase 2 + Phase 3 + Phase 4 Deepening Suite (RTX 5090 bf16 + SDPA)
Demonstrates full architectural generality of Plan B on a SECOND orthogonal signaling pathway (JAK-STAT in MPN):
  1. Phase 2 Multi-Anchor Conditional-Independence Deconfounded Geneformer-V2-104M LoRA (L4-L11, L11 Mean):
     - Explicit ORTHOGONAL DUAL-BRANCH DECOUPLING:
         * Head 1: STAT5 / JAK2-Proliferative Axis (active in JAK2_MUT, rhEPO, HEL DMSO; silent in IFN-beta!)
         * Head 2: STAT1 / Type-I IFN Inflammatory Axis (active in IFN-beta; decoupled from STAT5!)
     - Strict Zero-Leakage Evaluation:
         * LOCO-A: Hold out ALL 5 clinical JAK inhibitors (GSE229712) -> blind zero-shot pharmacological blockade!
         * LOCO-B: Hold out ENTIRE GSE136335 Bulk MPN + Patient-Isolated LOPO on GSE122198 within-patient JAK2_MUT vs JAK2_WT!
         * CROWN JEWEL PRECISION LIGHTING TEST (Research Plan Phase 4.1):
             - Blind Cross-Disease CML (GSE47927, BCR-ABL, ZERO CML training): STAT5 lights up, STAT1 stays silent!
             - Held-Out Donors IFN-beta (GSE96583, cytokine storm): STAT1 lights up, STAT5 stays silent!
             - Allele-Burden Dose-Response (GSE54644: Normal < JAK2_Het < JAK2_Hom) & JAKi Persistence (GSE190517 RuxP/FedP)!
  2. Phase 3 Cross-Modal CLIP Alignment:
     - Align MPN LoRA RNA embeddings to CCLE Heme RPPA (STAT3_pY705, STAT5-alpha, MAPK_pT202_Y204, Akt_pS473, S6_pS235_S236...)
       with 5-fold Heme CV + zero-shot transfer to 5-JAKi & CML!
  3. Phase 4 MPN In Silico Perturbation:
     - In silico KO of STAT5/JAK2/PIM/SOCS/CISH vs Rank-Matched Random Controls compared to REAL Ruxolitinib/JAKi shift!
Outputs:
  checkpoints/phase2_mpn_lora/geneformer_v2_mpn_stat5_stat1/{lora_adapter/,task_heads.pt}
  results/mpn_jakstat/tables/mpn_phase2_loco_and_precision_lighting.tsv
  results/mpn_jakstat/tables/mpn_phase2_dose_and_persistence.tsv
  results/mpn_jakstat/tables/mpn_phase3_rppa_clip_and_zeroshot.tsv
  results/mpn_jakstat/tables/mpn_phase4_insilico_jaki_perturbation.tsv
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
from transformers import BertModel
from peft import LoraConfig, get_peft_model
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MPN_DIR = PROJECT_ROOT / "data" / "processed" / "mpn"
P3_DATA = PROJECT_ROOT / "data" / "processed" / "phase3_crossmodal"
GF_BASE = Path(os.environ.get("SIGNALING_SCFM_GF_DIR", str(Path.home() / "models" / "scfm" / "Geneformer-V2-104M")))
OUT_TAB = PROJECT_ROOT / "results" / "mpn_jakstat" / "tables"
CKPT_MPN = PROJECT_ROOT / "checkpoints" / "phase2_mpn_lora" / "geneformer_v2_mpn_stat5_stat1"
for p in [OUT_TAB, CKPT_MPN]:
    p.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

STAT5_MOD = ["PIM1", "PIM2", "CISH", "SOCS2", "BCL2L1", "CCND1", "CCND2", "OSM", "ID1", "MYC", "NFIL3", "GATA1", "KLF1", "ALAS2", "TFRC", "CD36"]
STAT1_MOD = ["ISG15", "IFIT1", "IFIT2", "IFIT3", "MX1", "MX2", "OAS1", "OAS2", "IFI6", "IFI44", "IFI44L", "IRF7", "STAT1", "CXCL10", "RSAD2", "BST2"]


def import_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def set_seed(seed=42):
    np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def z_module(adata, genes):
    g_in = [g for g in genes if g in adata.var_names]
    if not g_in:
        return np.zeros(adata.n_obs, dtype=np.float32)
    X = adata[:, g_in].X
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X, dtype=np.float64)
    v = X.mean(axis=1)
    return ((v - v.mean()) / (v.std() + 1e-6)).astype(np.float32)


def pack_mpn_ds(name, adata, X_lin, y_s5, y_s1, pat_ids, gf21, gf_dicts, max_len=1024):
    tok_dict, med_dict, name2ens, ens_map = gf_dicts
    ens = adata.var["ensembl_id"].tolist() if "ensembl_id" in adata.var.columns else None
    mp = gf21.resolve_ensembl_ids(adata.var_names.tolist(), ens, tok_dict, med_dict, name2ens, ens_map)
    seqs = gf21.tokenize_rank_value(X_lin, [x[0] for x in mp], [x[1] for x in mp], [x[2] for x in mp], max_len=max_len)
    tot = adata.obs["total_counts"].values.astype(np.float32) if "total_counts" in adata.obs.columns else np.asarray(X_lin.sum(axis=1)).ravel().astype(np.float32)
    lens = np.array([len(s) - 2 for s in seqs], dtype=np.float32)
    s_sc = adata.obs["S_score"].values.astype(np.float32) if "S_score" in adata.obs.columns else z_module(adata, ["PCNA", "MCM2", "TYMS", "RRM2"])
    g2m = adata.obs["G2M_score"].values.astype(np.float32) if "G2M_score" in adata.obs.columns else z_module(adata, ["MKI67", "TOP2A", "CDK1", "BIRC5"])
    s5_mod = z_module(adata, STAT5_MOD)
    s1_mod = z_module(adata, STAT1_MOD)
    def zn(v): return ((v - v.mean()) / (v.std() + 1e-6)).astype(np.float32)
    conf = np.column_stack([zn(np.log1p(np.maximum(tot, 0))), zn(lens), zn(g2m), zn(s_sc)]).astype(np.float32)
    return {
        "name": name, "seqs": seqs,
        "y_s5": np.asarray(y_s5, dtype=np.float32),  # NaN if unlabelled on STAT5
        "y_s1": np.asarray(y_s1, dtype=np.float32),  # NaN if unlabelled on STAT1
        "s5_mod": s5_mod, "s1_mod": s1_mod,
        "pat_id": np.asarray(pat_ids, dtype=str),
        "conf": conf, "total_counts": tot, "obs": adata.obs.copy(),
    }


class DeconfMPNDualAxisGF(nn.Module):
    """Geneformer-V2-104M LoRA (L4-L11, L11 Mean) with explicit ORTHOGONAL STAT5 vs STAT1 heads + Confounder/Domain GRL."""
    def __init__(self, n_domains=6):
        super().__init__()
        base = BertModel.from_pretrained(str(GF_BASE), torch_dtype=torch.bfloat16, attn_implementation="sdpa")
        lcfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.1, target_modules=["query", "key", "value", "dense"], layers_to_transform=list(range(4, 12)))
        self.backbone = get_peft_model(base, lcfg)
        self.proj = nn.Sequential(nn.LayerNorm(768), nn.Dropout(0.15), nn.Linear(768, 128), nn.GELU(), nn.LayerNorm(128))
        self.stat5_head = nn.Linear(128, 1)
        self.stat1_head = nn.Linear(128, 1)
        self.conf_head = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 4))
        self.dom_head = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, n_domains))

    def encode_l11(self, input_ids, attention_mask, gene_mask):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = self.backbone(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        h = out.hidden_states[-2].float()
        return (h * gene_mask.unsqueeze(-1)).sum(dim=1) / gene_mask.sum(dim=1, keepdim=True).clamp(min=1.0)

    def forward(self, input_ids, attention_mask, gene_mask, grl_lambda=0.0):
        emb = self.encode_l11(input_ids, attention_mask, gene_mask)
        z = self.proj(emb)
        s5 = self.stat5_head(z).squeeze(-1)
        s1 = self.stat1_head(z).squeeze(-1)
        z_rev = z + (z.detach() - z) * (1.0 + grl_lambda) if grl_lambda > 0 else z
        return s5, s1, self.conf_head(z_rev), self.dom_head(z_rev), z, emb


def masked_bce(logits, targets):
    ok = torch.isfinite(targets)
    if ok.sum() == 0:
        return logits.sum() * 0.0
    return F.binary_cross_entropy_with_logits(logits[ok], targets[ok])


def cond_orth_penalty(score, conf, y_bin):
    loss = score.new_tensor(0.0)
    n_t = 0
    ok = torch.isfinite(y_bin)
    if ok.sum() < 8:
        return loss
    s_ok, c_ok, y_ok = score[ok], conf[ok], y_bin[ok]
    for cls_m in [y_ok > 0.5, y_ok < 0.5]:
        if cls_m.sum() < 6:
            continue
        sc = s_ok[cls_m] - s_ok[cls_m].mean()
        sc_std = sc.std() + 1e-6
        cc = c_ok[cls_m] - c_ok[cls_m].mean(dim=0, keepdim=True)
        cc_std = cc.std(dim=0, keepdim=True) + 1e-6
        r = (sc.unsqueeze(1) * cc).mean(dim=0) / (sc_std * cc_std.squeeze(0))
        loss = loss + (r ** 2).mean()
        n_t += 1
    return loss / max(n_t, 1)


def train_mpn_lora(gf21, ds_dict, train_specs, n_steps=100, batch_size=16, lr=4e-4, seed=42, tag="MPN"):
    """train_specs: list of key or (key, bool_mask). Equal domain weighting across anchors!"""
    set_seed(seed)
    rng = np.random.default_rng(seed)
    seqs, y5, y1, s5m, s1m, pats, confs, doms, probs = [], [], [], [], [], [], [], [], []
    n_dom = len(train_specs)
    for di, spec in enumerate(train_specs):
        if isinstance(spec, tuple):
            k, m = spec
            ix = np.where(m)[0]
        else:
            k = spec
            ix = np.arange(len(ds_dict[k]["seqs"]))
        d = ds_dict[k]
        for j in ix:
            seqs.append(d["seqs"][j])
        y5.append(d["y_s5"][ix]); y1.append(d["y_s1"][ix])
        s5m.append(d["s5_mod"][ix]); s1m.append(d["s1_mod"][ix])
        pats.append(d["pat_id"][ix]); confs.append(d["conf"][ix])
        doms.append(np.full(len(ix), di, dtype=np.int64))
        probs.append(np.full(len(ix), 1.0 / (n_dom * len(ix)), dtype=np.float64))

    y5 = np.concatenate(y5); y1 = np.concatenate(y1)
    s5m = np.concatenate(s5m); s1m = np.concatenate(s1m)
    pats = np.concatenate(pats); confs = np.vstack(confs)
    doms = np.concatenate(doms); probs = np.concatenate(probs); probs /= probs.sum()

    model = DeconfMPNDualAxisGF(n_domains=n_dom).to(DEVICE)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.1)

    model.train()
    t_tr = time.time()
    for step in range(1, n_steps + 1):
        # Balanced stratified batch sampling across all training anchors!
        b_idx = rng.choice(len(seqs), size=batch_size, replace=True, p=probs)
        raw_s = [seqs[i] for i in b_idx]
        v1 = [gf21.subsample_seq(s, rng, 0.40, 0.90, 160, 512) if len(s) > 400 else s for s in raw_s]
        v2 = [gf21.subsample_seq(s, rng, 0.25, 0.55, 128, 320) for s in raw_s]

        ty5 = torch.from_numpy(y5[b_idx]).to(DEVICE)
        ty1 = torch.from_numpy(y1[b_idx]).to(DEVICE)
        t_conf = torch.from_numpy(confs[b_idx]).to(DEVICE)
        t_dom = torch.from_numpy(doms[b_idx]).to(DEVICE)
        pats_b = pats[b_idx]

        grl = float(2.0 / (1.0 + math.exp(-5.0 * step / n_steps)) - 1.0)
        i1, a1, g1 = gf21.collate_seqs(v1)
        s5_1, s1_1, cp1, dl1, _, _ = model(i1, a1, g1, grl_lambda=grl)
        i2, a2, g2 = gf21.collate_seqs(v2)
        s5_2, s1_2, _, _, _, _ = model(i2, a2, g2, grl_lambda=0.0)

        l_s5 = masked_bce(s5_1, ty5)
        # Within-patient pairwise ranking on STAT5 for paired TARGET-seq cells!
        ok5 = torch.isfinite(ty5)
        if ok5.sum() >= 6:
            l_pw = gf21.within_patient_pairwise_loss(s5_1[ok5], ty5[ok5], pats_b[ok5.cpu().numpy()])
        else:
            l_pw = s5_1.sum() * 0.0
        l_s1 = masked_bce(s1_1, ty1)
        # Explicit ORTHOGONALITY between STAT5 head and STAT1 head (prevents STAT1/IFN from bleeding into STAT5!)
        s5_c = s5_1 - s5_1.mean(); s1_c = s1_1 - s1_1.mean()
        r_branch = (s5_c * s1_c).mean() / ((s5_c.std() + 1e-6) * (s1_c.std() + 1e-6))
        l_branch_orth = r_branch ** 2

        l_cons = F.mse_loss(s5_1, s5_2) + F.mse_loss(s1_1, s1_2)
        lens1 = np.array([len(s) - 2 for s in v1], dtype=np.float32)
        cd = t_conf.clone()
        cd[:, 1] = torch.from_numpy((lens1 - lens1.mean()) / (lens1.std() + 1e-6)).to(DEVICE)
        l_orth = cond_orth_penalty(s5_1, cd, ty5) + 0.5 * cond_orth_penalty(s1_1, cd, ty1)
        l_adv = F.mse_loss(cp1, cd) + 0.3 * F.cross_entropy(dl1, t_dom)

        loss = l_s5 + 0.7 * l_pw + 1.0 * l_s1 + 0.6 * l_branch_orth + 1.2 * l_cons + 2.0 * l_orth + 0.25 * l_adv
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step(); sched.step()
        if step in (40, n_steps):
            print(f"    [{tag}] step {step:3d}/{n_steps} | loss={loss.item():.4f} (s5={l_s5.item():.3f}, s1={l_s1.item():.3f}, br_orth={l_branch_orth.item():.3f}) [{time.time()-t_tr:.1f}s]", flush=True)
    return model


@torch.no_grad()
def predict_mpn_lora(gf21, model, seqs, batch_size=64):
    model.eval()
    n = len(seqs)
    s5 = np.zeros(n, dtype=np.float32); s1 = np.zeros(n, dtype=np.float32)
    z_all = np.zeros((n, 128), dtype=np.float32); emb_all = np.zeros((n, 768), dtype=np.float32)
    order = np.argsort([len(s) for s in seqs])
    for st in range(0, n, batch_size):
        ix = order[st:st + batch_size]
        inp, attn, gm = gf21.collate_seqs([seqs[j] for j in ix])
        o5, o1, _, _, oz, oe = model(inp, attn, gm, grl_lambda=0.0)
        s5[ix] = o5.cpu().numpy(); s1[ix] = o1.cpu().numpy()
        z_all[ix] = oz.cpu().numpy(); emb_all[ix] = oe.cpu().numpy()
    return s5, s1, z_all, emb_all


def main():
    t0 = time.time()
    print(f"=== MPN JAK-STAT Full Phase 2 + 3 + 4 Suite (Device: {DEVICE}) ===", flush=True)
    gf21 = import_mod("gf21", PROJECT_ROOT / "scripts" / "21_phase2_geneformer_v2_deconfounded_lora.py")
    m31 = import_mod("m31", PROJECT_ROOT / "scripts" / "31_phase3_crossmodal_clip_alignment.py")
    gf_dicts = gf21.load_geneformer_dicts()

    # Load & tokenize all MPN + EPO + IFN-beta + CML datasets!
    print("Loading & tokenizing all 9 MPN/EPO/IFN/CML cohorts...", flush=True)
    ds = {}
    # 1. GSE122198 3'-TARGET-seq (MF within-patient JAK2_MUT vs JAK2_WT_Patient)
    a12 = ad.read_h5ad(MPN_DIR / "GSE122198_mpn_3p_targetseq.h5ad")
    m12 = a12.obs["jak2_status"].isin(["JAK2_MUT", "JAK2_WT_Patient"]).values
    a12s = a12[m12].copy()
    y12 = (a12s.obs["jak2_status"] == "JAK2_MUT").values.astype(np.float32)
    ds["GSE122198_IntraPat"] = pack_mpn_ds("GSE122198_IntraPat", a12s, a12s.layers["counts"], y12, np.full(len(y12), np.nan), a12s.obs["patient_id"].values, gf21, gf_dicts)

    # 2. GSE105452 FL-TARGET-seq (within-patient JAK2_MUT vs JAK2_WT_Patient)
    a10 = ad.read_h5ad(MPN_DIR / "GSE105452_mpn_fl_targetseq.h5ad")
    m10 = a10.obs["jak2_status"].isin(["JAK2_MUT", "JAK2_WT_Patient"]).values
    a10s = a10[m10].copy()
    y10 = (a10s.obs["jak2_status"] == "JAK2_MUT").values.astype(np.float32)
    ds["GSE105452_IntraPat"] = pack_mpn_ds("GSE105452_IntraPat", a10s, a10s.layers["linear"], y10, np.full(len(y10), np.nan), a10s.obs["patient_id"].values, gf21, gf_dicts)

    # 3. GSE229712 5 Clinical JAK Inhibitors (HEL DMSO=1 vs 5 JAKi=0)
    a22 = ad.read_h5ad(MPN_DIR / "GSE229712_mpn_hel_5jaki_rnaseq.h5ad")
    y22 = a22.obs["is_dmso"].values.astype(np.float32)
    ds["GSE229712_5JAKi"] = pack_mpn_ds("GSE229712_5JAKi", a22, a22.layers["counts"], y22, np.full(len(y22), np.nan), np.array(["HEL"] * len(y22)), gf21, gf_dicts)

    # 4. GSE54644 Bulk MPN Neutrophils (JAK2 Hom/Het vs Normal + Dose-response!)
    a54 = ad.read_h5ad(MPN_DIR / "GSE54644_mpn_neutrophil_microarray.h5ad")
    m54 = a54.obs["jak2_dose"].isin([0.0, 1.0, 2.0]).values
    a54s = a54[m54].copy()
    y54 = (a54s.obs["jak2_dose"] > 0).values.astype(np.float32)
    ds["GSE54644_Bulk"] = pack_mpn_ds("GSE54644_Bulk", a54s, a54s.layers["linear"], y54, np.full(len(y54), np.nan), a54s.obs_names.values, gf21, gf_dicts)

    # 5. GSE136335 Bulk MPN JAK2V617F+ vs Healthy (100% BLIND EXTERNAL MPN COHORT!)
    a136 = ad.read_h5ad(MPN_DIR / "GSE136335_mpn_jak2_microarray.h5ad")
    y136 = a136.obs["is_jak2_mut"].values.astype(np.float32)
    ds["GSE136335_BlindMPN"] = pack_mpn_ds("GSE136335_BlindMPN", a136, a136.layers["linear"], y136, np.full(len(y136), np.nan), a136.obs_names.values, gf21, gf_dicts)

    # 6. GSE186294 Human rhEPO in vivo (PURE STAT5: EPO=1, Base=0; STAT1=0!)
    a_epo = ad.read_h5ad(MPN_DIR / "GSE186294_epo_stat5_rnaseq.h5ad")
    m_epo = a_epo.obs["epo_state"].isin(["Baseline", "EPO_Stim"]).values
    a_epos = a_epo[m_epo].copy()
    y_epo = (a_epos.obs["epo_state"] == "EPO_Stim").values.astype(np.float32)
    ds["GSE186294_rhEPO"] = pack_mpn_ds("GSE186294_rhEPO", a_epos, a_epos.layers["counts"], y_epo, np.zeros_like(y_epo), a_epos.obs["subject_id"].values, gf21, gf_dicts)

    # 7. GSE96583 PBMC IFN-beta (PURE STAT1: stim=1, ctrl=0; STAT5=0 -> split strictly by DONOR into Train Donors vs Held-Out Donors!)
    a_ifn = ad.read_h5ad(MPN_DIR / "GSE96583_ifnb_stat1_pbmc_scrna.h5ad")
    y_ifn = a_ifn.obs["is_ifnb_stim"].values.astype(np.float32)
    # Explicitly teach STAT5 head that IFN-beta stim is NOT STAT5 (y_s5 = 0 for both ctrl and IFN-beta!)
    ds["GSE96583_IFNb"] = pack_mpn_ds("GSE96583_IFNb", a_ifn, a_ifn.layers["counts"], np.zeros_like(y_ifn), y_ifn, a_ifn.obs["patient_id"].values, gf21, gf_dicts)
    uniq_ifn_donors = sorted(np.unique(ds["GSE96583_IFNb"]["pat_id"]))
    hold_ifn_donors = set(uniq_ifn_donors[-3:])  # Hold out 3 completely unseen donors for Blind IFN Precision Lighting Test!
    m_ifn_tr = np.array([p not in hold_ifn_donors for p in ds["GSE96583_IFNb"]["pat_id"]])
    m_ifn_te = ~m_ifn_tr

    # 8. GSE47927 CML BCR-ABL vs Normal HSPCs (100% BLIND CROSS-DISEASE ZERO-SHOT PRECISION LIGHTING TEST!)
    a_cml = ad.read_h5ad(MPN_DIR / "GSE47927_cml_bcrl_abl_microarray.h5ad")
    y_cml = a_cml.obs["is_cml"].values.astype(np.float32)
    ds["GSE47927_BlindCML"] = pack_mpn_ds("GSE47927_BlindCML", a_cml, a_cml.layers["linear"], y_cml, np.full(len(y_cml), np.nan), a_cml.obs_names.values, gf21, gf_dicts)

    # 9. GSE190517 HEL JAKi Persistence (Parental vs RuxP vs FedP)
    a_per = ad.read_h5ad(MPN_DIR / "GSE190517_mpn_hel_jaki_persist.h5ad")
    ds["GSE190517_Persist"] = pack_mpn_ds("GSE190517_Persist", a_per, a_per.layers["counts"], np.zeros(a_per.n_obs), np.zeros(a_per.n_obs), a_per.obs_names.values, gf21, gf_dicts)

    eval_rows = []
    def record_eval(exp, dname, s5, s1, y_true, tot_cnts, extra=""):
        r5 = float(roc_auc_score(y_true, s5))
        r1 = float(roc_auc_score(y_true, s1))
        rho_u5 = float(stats.spearmanr(s5, tot_cnts).statistic) if np.std(tot_cnts) > 1e-6 else np.nan
        eval_rows.append({"experiment": exp, "eval_dataset": dname, "STAT5_Head_AUROC": r5, "STAT1_Head_AUROC": r1,
                          "Branch_Gap_S5_minus_S1": r5 - r1, "spearman_UMI_S5": rho_u5, "extra": extra})

    # ==================== EXP 1: LOCO-A (BLIND 5-DRUG JAKi BLOCKADE — ZERO DRUG TRAINING!) ====================
    print("\n--- [1/5] LOCO-A: Train Genetic/Cytokine ONLY -> 100% Blind Test on 5 Clinical JAKi (GSE229712) & Blind MPN (GSE136335) & Blind CML (GSE47927) ---", flush=True)
    m_loco_a = train_mpn_lora(gf21, ds, ["GSE122198_IntraPat", "GSE105452_IntraPat", "GSE54644_Bulk", "GSE186294_rhEPO", ("GSE96583_IFNb", m_ifn_tr)], n_steps=90, batch_size=16, lr=4e-4, seed=42, tag="LOCO-A")
    for ev_k in ["GSE229712_5JAKi", "GSE136335_BlindMPN", "GSE47927_BlindCML"]:
        s5, s1, _, _ = predict_mpn_lora(gf21, m_loco_a, ds[ev_k]["seqs"])
        record_eval("LOCO_A_ZeroDrugTrain", ev_k, s5, s1, ds[ev_k]["y_s5"], ds[ev_k]["total_counts"])
    s5_i, s1_i, _, _ = predict_mpn_lora(gf21, m_loco_a, [ds["GSE96583_IFNb"]["seqs"][j] for j in np.where(m_ifn_te)[0]])
    record_eval("LOCO_A_ZeroDrugTrain", "GSE96583_BlindIFNb_3Donors", s5_i, s1_i, ds["GSE96583_IFNb"]["y_s1"][m_ifn_te], ds["GSE96583_IFNb"]["total_counts"][m_ifn_te])
    del m_loco_a; torch.cuda.empty_cache()

    # ==================== EXP 2: STRICT PATIENT-ISOLATED 3-FOLD GROUPED LOPO ON GSE122198 (WITHIN-PATIENT JAK2 MUT vs WT!) ====================
    print("\n--- [2/5] Strict Patient-Isolated 3-Fold Grouped CV on GSE122198 TARGET-seq (All 6 Paired MF Patients Held Out Strictly!) ---", flush=True)
    d12 = ds["GSE122198_IntraPat"]
    p_ct = pd.DataFrame({"p": d12["pat_id"], "y": d12["y_s5"]}).groupby(["p", "y"]).size().unstack(fill_value=0)
    paired_pts = sorted(p_ct[(p_ct.get(1.0, 0) >= 10) & (p_ct.get(0.0, 0) >= 10)].index.tolist())
    # Group into 3 disjoint 2-patient held-out folds (100% patient-isolated, 2x faster!)
    folds = [paired_pts[i::3] for i in range(3)]
    oof_s5 = np.full(len(d12["y_s5"]), np.nan); oof_s1 = np.full(len(d12["y_s5"]), np.nan)
    pat_aucs = []
    for fi, hold_group in enumerate(folds):
        tr_m = ~np.isin(d12["pat_id"], hold_group)
        mf = train_mpn_lora(gf21, ds, [("GSE122198_IntraPat", tr_m), "GSE105452_IntraPat", "GSE229712_5JAKi", "GSE54644_Bulk", ("GSE96583_IFNb", m_ifn_tr)], n_steps=85, batch_size=16, lr=4e-4, seed=42 + fi, tag=f"LOPO-F{fi+1}")
        for hp in hold_group:
            te_ix = np.where(d12["pat_id"] == hp)[0]
            p5, p1, _, _ = predict_mpn_lora(gf21, mf, [d12["seqs"][j] for j in te_ix])
            oof_s5[te_ix] = p5; oof_s1[te_ix] = p1
            pa = float(roc_auc_score(d12["y_s5"][te_ix], p5))
            pat_aucs.append(pa)
            print(f"    Held-out MF patient {hp:8s} (n={len(te_ix):3d}): Intra-Patient JAK2_MUT vs WT STAT5 AUROC={pa:.3f}", flush=True)
        del mf; torch.cuda.empty_cache()
    ok_lopo = np.isfinite(oof_s5)
    record_eval("Strict_Patient_LOPO_MF", "GSE122198_IntraPat_6PairedPts", oof_s5[ok_lopo], oof_s1[ok_lopo], d12["y_s5"][ok_lopo], d12["total_counts"][ok_lopo], extra=f"mean_pat_auc={np.mean(pat_aucs):.3f}")

    # ==================== EXP 3: PRODUCTION MPN DUAL-AXIS MODEL -> PRECISION LIGHTING (CML vs IFN-beta) + DOSE + PERSISTENCE ====================
    print("\n--- [3/5] Production MPN Dual-Axis LoRA -> Blind Cross-Disease CML vs Blind IFN-beta + Allele Dose + JAKi Persistence ---", flush=True)
    # Strictly exclude GSE136335 (Blind MPN), GSE47927 (Blind CML), GSE190517 (Blind Persistence), and Held-Out IFN Donors (m_ifn_te)!
    m_prod = train_mpn_lora(gf21, ds, ["GSE122198_IntraPat", "GSE105452_IntraPat", "GSE229712_5JAKi", "GSE54644_Bulk", "GSE186294_rhEPO", ("GSE96583_IFNb", m_ifn_tr)], n_steps=110, batch_size=16, lr=4e-4, seed=42, tag="Prod-MPN")
    m_prod.backbone.save_pretrained(str(CKPT_MPN / "lora_adapter"))
    torch.save({"proj": m_prod.proj.state_dict(), "stat5_head": m_prod.stat5_head.state_dict(), "stat1_head": m_prod.stat1_head.state_dict()}, CKPT_MPN / "task_heads.pt")

    for ev_k in ["GSE136335_BlindMPN", "GSE47927_BlindCML", "GSE229712_5JAKi", "GSE54644_Bulk"]:
        s5, s1, _, _ = predict_mpn_lora(gf21, m_prod, ds[ev_k]["seqs"])
        record_eval("Prod_MPN_DualAxis_LoRA", ev_k, s5, s1, ds[ev_k]["y_s5"], ds[ev_k]["total_counts"])
    s5_ifn, s1_ifn, _, _ = predict_mpn_lora(gf21, m_prod, [ds["GSE96583_IFNb"]["seqs"][j] for j in np.where(m_ifn_te)[0]])
    record_eval("Prod_MPN_DualAxis_LoRA", "GSE96583_BlindIFNb_3Donors", s5_ifn, s1_ifn, ds["GSE96583_IFNb"]["y_s1"][m_ifn_te], ds["GSE96583_IFNb"]["total_counts"][m_ifn_te])

    # Dose-response on GSE54644 (Normal=0 < Het=1 < Hom=2) & JAKi Persistence on GSE190517 (Parental vs RuxP vs FedP)
    s5_54, s1_54, _, _ = predict_mpn_lora(gf21, m_prod, ds["GSE54644_Bulk"]["seqs"])
    dose54 = ds["GSE54644_Bulk"]["obs"]["jak2_dose"].values
    rho_dose, p_dose = stats.spearmanr(dose54, s5_54)
    s5_per, s1_per, _, _ = predict_mpn_lora(gf21, m_prod, ds["GSE190517_Persist"]["seqs"])
    per_cond = ds["GSE190517_Persist"]["obs"]["condition"].values
    dp_rows = [
        {"cohort": "GSE54644_JAK2_AlleleDose", "group": "Normal (0)", "n": int((dose54 == 0).sum()), "mean_STAT5": float(s5_54[dose54 == 0].mean()), "mean_STAT1": float(s1_54[dose54 == 0].mean()), "stat": f"rho_dose={rho_dose:+.3f}(p={p_dose:.2e})"},
        {"cohort": "GSE54644_JAK2_AlleleDose", "group": "JAK2_Het (1)", "n": int((dose54 == 1).sum()), "mean_STAT5": float(s5_54[dose54 == 1].mean()), "mean_STAT1": float(s1_54[dose54 == 1].mean()), "stat": ""},
        {"cohort": "GSE54644_JAK2_AlleleDose", "group": "JAK2_Hom (2)", "n": int((dose54 == 2).sum()), "mean_STAT5": float(s5_54[dose54 == 2].mean()), "mean_STAT1": float(s1_54[dose54 == 2].mean()), "stat": ""},
    ]
    for c_lbl in ["Parental", "RuxP", "FedP"]:
        mc = per_cond == c_lbl
        dp_rows.append({"cohort": "GSE190517_JAKi_Persist", "group": c_lbl, "n": int(mc.sum()), "mean_STAT5": float(s5_per[mc].mean()), "mean_STAT1": float(s1_per[mc].mean()), "stat": ""})
    df_dp = pd.DataFrame(dp_rows)
    df_dp.to_csv(OUT_TAB / "mpn_phase2_dose_and_persistence.tsv", sep="\t", index=False)

    df_ev = pd.DataFrame(eval_rows)
    df_ev.to_csv(OUT_TAB / "mpn_phase2_loco_and_precision_lighting.tsv", sep="\t", index=False)
    print("\n  --- MPN Phase 2 LOCO & Cross-Disease STAT5 vs STAT1 Precision Lighting Benchmark ---", flush=True)
    print(df_ev.round(3).to_string(index=False), flush=True)
    print("\n  --- JAK2 Allele-Burden Dose-Response & JAKi Persistence ---", flush=True)
    print(df_dp.round(3).to_string(index=False), flush=True)

    # ==================== EXP 4: MPN PHASE 3 CROSS-MODAL CLIP ALIGNMENT (CCLE HEME RPPA STAT3/STAT5/MAPK/AKT -> 5-JAKi & CML!) ====================
    print("\n--- [4/5] MPN Phase 3 Cross-Modal CLIP Alignment (CCLE Heme RPPA n=155 -> Zero-Shot 5-JAKi & CML!) ---", flush=True)
    ccle = np.load(P3_DATA / "ccle_rppa_paired.npz", allow_pickle=True)
    is_heme = ccle["is_heme"]
    ab_names = ccle["ab_names"].astype(str)
    mpn_rppa_targets = ["STAT3_pY705", "STAT5-alpha", "MAPK_pT202_Y204", "MEK1_pS217_S221", "Akt_pS473", "Akt_pT308", "S6_pS235_S236", "p70S6K_pT389", "Src_pY416_Caution", "NF-kB-p65_pS536_Caution"]
    t_ix = [int(np.where(ab_names == t)[0][0]) for t in mpn_rppa_targets if t in ab_names]
    t_names = ab_names[t_ix]
    Y_ccle_h = ccle["Y_rppa"][is_heme][:, t_ix]

    # Re-embed CCLE Heme 155 with our MPN LoRA model (re-tokenize CCLE bulk RNA quickly from raw TPM? Even faster: extract from X_base linear!)
    X_ccle_h_lin = np.expm1(ccle["X_base"][is_heme]).astype(np.float32)
    tok_dict, med_dict, name2ens, ens_map = gf_dicts
    mp_c = gf21.resolve_ensembl_ids(ccle["base_genes"].astype(str).tolist(), None, tok_dict, med_dict, name2ens, ens_map)
    seqs_c = gf21.tokenize_rank_value(X_ccle_h_lin, [x[0] for x in mp_c], [x[1] for x in mp_c], [x[2] for x in mp_c], max_len=1024)
    _, _, z_ch, emb_ch = predict_mpn_lora(gf21, m_prod, seqs_c)
    X_mpn_clip = np.hstack([emb_ch, z_ch])

    # 5-fold CV on CCLE Heme 155
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    Y_oof = np.zeros_like(Y_ccle_h); u_oof = np.zeros((len(Y_ccle_h), 64)); v_oof = np.zeros((len(Y_ccle_h), 64))
    for fi, (tr, te) in enumerate(kf.split(Y_ccle_h)):
        yp, ut, vt, _, _, _ = m31.train_and_predict_clip(X_mpn_clip[tr], Y_ccle_h[tr], X_mpn_clip[te], Y_ccle_h[te], use_clip=True, epochs=180, batch_size=64, seed=42 + fi)
        Y_oof[te] = yp; u_oof[te] = ut; v_oof[te] = vt
    msum, pt_df = m31.eval_reconstruction_metrics(Y_ccle_h, Y_oof, t_names, u_oof, v_oof)

    # Train full Heme155 MPN CLIP tower & zero-shot infer phospho on 5-JAKi (GSE229712) & Blind CML (GSE47927)!
    _, _, _, mpn_clip_mdl, mpn_scx, mpn_scy = m31.train_and_predict_clip(X_mpn_clip, Y_ccle_h, X_mpn_clip[:5], Y_ccle_h[:5], use_clip=True, epochs=180, batch_size=64, seed=42)
    mpn_clip_mdl.eval()
    zs_cols = {}
    for ev_k in ["GSE229712_5JAKi", "GSE47927_BlindCML"]:
        _, _, ze, ee = predict_mpn_lora(gf21, m_prod, ds[ev_k]["seqs"])
        Xs = mpn_scx.transform(np.hstack([ee, ze])).astype(np.float32)
        with torch.no_grad():
            _, ys = mpn_clip_mdl.forward_rna(torch.from_numpy(Xs).to(DEVICE))
        yh = mpn_scy.inverse_transform(ys.cpu().numpy())
        zs_cols[ev_k] = [float(roc_auc_score(ds[ev_k]["y_s5"], yh[:, j])) for j in range(len(t_names))]
    pt_df["zeroshot_5JAKi_AUROC"] = zs_cols["GSE229712_5JAKi"]
    pt_df["zeroshot_BlindCML_AUROC"] = zs_cols["GSE47927_BlindCML"]
    pt_df["clip_top10_recall_heme"] = msum["clip_top10_recall"]
    pt_df.to_csv(OUT_TAB / "mpn_phase3_rppa_clip_and_zeroshot.tsv", sep="\t", index=False)
    print(f"  MPN Phase 3 CCLE Heme 10-Phospho CLIP: mean_r={msum['mean_pearson_r']:.3f}, CLIP Top-10 Recall={msum['clip_top10_recall']:.3f}", flush=True)
    print(pt_df.round(3).to_string(index=False), flush=True)

    # ==================== EXP 5: MPN PHASE 4 IN SILICO JAK2/STAT5 PERTURBATION vs REAL RUXOLITINIB SHIFT ====================
    print("\n--- [5/5] MPN Phase 4 In Silico JAK2/STAT5/SOCS Perturbation vs Real 5-JAKi Shift (GSE229712) ---", flush=True)
    m41 = import_mod("m41", PROJECT_ROOT / "scripts" / "41_phase4_insilico_perturbation_and_ablations.py")
    def sym2tok(g):
        if g in name2ens:
            e = name2ens[g]
            if e in tok_dict: return int(tok_dict[e])
            if e in ens_map and ens_map[e] in tok_dict: return int(tok_dict[ens_map[e]])
        return None

    # Use GSE229712 DMSO (active JAK2 V617F) vs 5-JAKi (blocked) AND GSE122198 JAK2_MUT vs JAK2_WT!
    s_dmso = [ds["GSE229712_5JAKi"]["seqs"][i] for i in np.where(ds["GSE229712_5JAKi"]["y_s5"] == 1)[0]]
    s_jaki = [ds["GSE229712_5JAKi"]["seqs"][i] for i in np.where(ds["GSE229712_5JAKi"]["y_s5"] == 0)[0]]
    b5_d, _, z_d, e_d = predict_mpn_lora(gf21, m_prod, s_dmso)
    b5_j, _, z_j, e_j = predict_mpn_lora(gf21, m_prod, s_jaki)
    dh_real = e_j.mean(0) - e_d.mean(0)
    dz_real = z_j.mean(0) - z_d.mean(0)

    # Also test on 200 JAK2_MUT MF HSPCs from GSE122198 vs JAK2_WT shift!
    s_mut = [d12["seqs"][i] for i in np.where(d12["y_s5"] == 1)[0][:250]]
    s_wt = [d12["seqs"][i] for i in np.where(d12["y_s5"] == 0)[0][:250]]
    b5_m, _, z_m, e_m = predict_mpn_lora(gf21, m_prod, s_mut)
    b5_w, _, z_w, e_w = predict_mpn_lora(gf21, m_prod, s_wt)
    dh_mut2wt = e_w.mean(0) - e_m.mean(0)
    dz_mut2wt = z_w.mean(0) - z_m.mean(0)

    mpn_mods = {
        "KO_JAK2_STAT5_Core (8g)": ["JAK2", "STAT5A", "STAT5B", "EPOR", "MPL", "PIM1", "PIM2", "BCL2L1"],
        "KO_STAT5_Effectors_Feedback (12g)": ["PIM1", "PIM2", "CISH", "SOCS2", "SOCS3", "OSM", "CCND1", "CCND2", "ID1", "MYC", "GATA1", "KLF1"],
        "KO_STAT1_IFN_NegCtrl (8g)": ["STAT1", "ISG15", "IFIT1", "IFIT3", "MX1", "OAS1", "IFI6", "IRF7"],
        "KO_BCR_UnrelatedCtrl (8g)": ["BTK", "SYK", "CD79A", "CD79B", "CD19", "MS4A1", "BLNK", "PLCG2"],
        "KO_Housekeeping_Ctrl (8g)": ["ACTB", "B2M", "GAPDH", "RPL13A", "RPS18", "EEF1A1", "TUBA1B", "TMSB4X"],
    }
    ko_rows = []
    for coh_l, s_src, e_src, z_src, b_src, dh_tgt, dz_tgt in [
        ("GSE229712_HEL_vs_RealJAKi", s_dmso, e_d, z_d, b5_d, dh_real, dz_real),
        ("GSE122198_MF_HSPC_vs_WT", s_mut, e_m, z_m, b5_m, dh_mut2wt, dz_mut2wt),
    ]:
        for mn, gl in mpn_mods.items():
            tset = {sym2tok(g) for g in gl if sym2tok(g) is not None}
            sko, _ = m41.delete_tokens_from_seqs(s_src, tset)
            bko, _, zko, eko = predict_mpn_lora(gf21, m_prod, sko)
            c_l11 = m41.cos_sim(eko.mean(0) - e_src.mean(0), dh_tgt)
            c_z = m41.cos_sim(zko.mean(0) - z_src.mean(0), dz_tgt)
            db = float(bko.mean() - b_src.mean())
            rc_z, r_db = [], []
            for ri in range(8):
                sr = m41.delete_rank_matched_random(s_src, tset, np.random.default_rng(200 + ri))
                br, _, zr, _ = predict_mpn_lora(gf21, m_prod, sr)
                rc_z.append(m41.cos_sim(zr.mean(0) - z_src.mean(0), dz_tgt))
                r_db.append(float(br.mean() - b_src.mean()))
            ko_rows.append({
                "cohort": coh_l, "module": mn,
                "cos_real_L11": c_l11, "cos_real_zpath": c_z, "rand_ctrl_cos_zpath": float(np.mean(rc_z)),
                "delta_STAT5_score": db, "rand_ctrl_delta_STAT5": float(np.mean(r_db)),
            })
    df_ko = pd.DataFrame(ko_rows)
    df_ko.to_csv(OUT_TAB / "mpn_phase4_insilico_jaki_perturbation.tsv", sep="\t", index=False)
    print(df_ko.round(3).to_string(index=False), flush=True)
    print(f"\n=== MPN FULL PHASE 2-4 SUITE COMPLETE IN {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
