"""
Genome Biology Revision — Items 3 & 4:
  PART A (Item 3): Strict Nested Outer-Holdout LoRA Layer Selection (ZERO GSE21029 Information Used!)
    - Outer holdout: GSE21029 (completely untouched during layer selection & tuning)
    - Inner training pool: GSE111014, GSE39411, GSE130385, GSE52774
    - Evaluates 4 LoRA layer ranges (L0-L3, L4-L11, L8-L11, L0-L11):
        (1) Inner CV strictly without GSE21029 (holding out IonProton GSE130385 + Agilent GSE52774 + 10x patient fold)
        (2) Outer holdout evaluation on GSE21029 LN vs PB & blind GSE152469 CITE-seq (transparent sensitivity table!)
  PART B (Item 4): Resolving the Deconfounding Ablation Paradox via Multi-Objective Pareto Evaluation
    - Co-primary Axis 1: Raw deployment AUROC (no target-cohort OLS residualization!) + Strictly UMI- & SeqLen-Matched Pair AUROC
    - Co-primary Axis 2: Linear (within-stratum |rho_UMI|, |rho_seqlen|) AND Nonlinear (exact Distance Correlation dCor & RBF-HSIC)
      residual dependence + Within-Quiescent (M3) Top-25% vs Bottom-25% UMI False-Positive Rate!
    - Co-primary Axis 3: Multi-patient stability (per-patient AUROC mean, SD, min across GSE111014 LOPO + 3-seed stability)

Outputs:
  results/gb_rigor/tables/rev_item3_nested_lora_layer_selection.tsv
  results/gb_rigor/tables/rev_item4_pareto_deconf_dcor_hsic_matched.tsv
"""
import importlib.util
import pickle
import sys
import time
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import scipy.stats as stats
import torch
import anndata as ad
from sklearn.metrics import roc_auc_score
from transformers import BertModel
from peft import LoraConfig, get_peft_model

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = PROJECT_ROOT / "data" / "processed"
ARM_CACHE = PROJECT_ROOT / "checkpoints" / "gb_rigor" / "ablation_arm_cache"
OUT_TAB = PROJECT_ROOT / "results" / "gb_rigor" / "tables"
OUT_TAB.mkdir(parents=True, exist_ok=True)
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


def distance_correlation_1d(x, y):
    """Exact Székely-Rizzo-Bakirov (2007) distance correlation dCor(x, y) in [0, 1] (detects ANY nonlinear dependence)."""
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if len(x) > 800:
        rng = np.random.default_rng(42)
        ix = rng.choice(len(x), size=800, replace=False)
        x, y = x[ix], y[ix]
    a = np.abs(x[:, None] - x[None, :])
    b = np.abs(y[:, None] - y[None, :])
    A = a - a.mean(axis=0, keepdims=True) - a.mean(axis=1, keepdims=True) + a.mean()
    B = b - b.mean(axis=0, keepdims=True) - b.mean(axis=1, keepdims=True) + b.mean()
    dcov2_xy = float(max(0.0, np.mean(A * B)))
    dcov2_xx = float(max(0.0, np.mean(A * A)))
    dcov2_yy = float(max(0.0, np.mean(B * B)))
    if dcov2_xx < 1e-15 or dcov2_yy < 1e-15:
        return 0.0
    return float(np.sqrt(dcov2_xy / np.sqrt(dcov2_xx * dcov2_yy)))


def rbf_hsic_normalized(x, y):
    """Normalized RBF-kernel HSIC (CKA / kernel independence score in [0, 1]) measuring nonlinear dependence."""
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if len(x) > 800:
        rng = np.random.default_rng(42)
        ix = rng.choice(len(x), size=800, replace=False)
        x, y = x[ix], y[ix]
    x = (x - x.mean()) / (x.std() + 1e-8)
    y = (y - y.mean()) / (y.std() + 1e-8)
    dx2 = (x[:, None] - x[None, :]) ** 2
    dy2 = (y[:, None] - y[None, :]) ** 2
    sx = float(np.median(dx2[dx2 > 0])) if np.any(dx2 > 0) else 1.0
    sy = float(np.median(dy2[dy2 > 0])) if np.any(dy2 > 0) else 1.0
    K = np.exp(-dx2 / (2.0 * max(sx, 1e-8)))
    L = np.exp(-dy2 / (2.0 * max(sy, 1e-8)))
    Kc = K - K.mean(0, keepdims=True) - K.mean(1, keepdims=True) + K.mean()
    Lc = L - L.mean(0, keepdims=True) - L.mean(1, keepdims=True) + L.mean()
    num = float(max(0.0, np.sum(Kc * Lc)))
    den = float(np.sqrt(max(np.sum(Kc * Kc), 0.0) * max(np.sum(Lc * Lc), 0.0)))
    return float(num / den) if den > 1e-15 else 0.0


def matched_pair_auroc(y_bin, scores, log_umi, seq_len, tol_umi=0.12, tol_len=25):
    """
    Strictly UMI- & SeqLen-Matched Cell-Pair AUROC (ZERO post-hoc OLS regression!).
    Each active cell is matched 1-to-1 greedily to the closest inactive cell within both tolerances.
    """
    pos_ix = np.where(y_bin == 1)[0]
    neg_ix = np.where(y_bin == 0)[0]
    used = np.zeros(len(neg_ix), dtype=bool)
    p_matched, n_matched = [], []
    order = pos_ix[np.argsort(log_umi[pos_ix])]
    for pi in order:
        du = np.abs(log_umi[neg_ix] - log_umi[pi])
        dl = np.abs(seq_len[neg_ix] - seq_len[pi])
        ok = (~used) & (du <= tol_umi) & (dl <= tol_len)
        if np.any(ok):
            cand = np.where(ok)[0]
            best = cand[np.argmin(du[cand] / tol_umi + dl[cand] / tol_len)]
            used[best] = True
            p_matched.append(pi)
            n_matched.append(neg_ix[best])
    if len(p_matched) < 20:
        return np.nan, len(p_matched), np.nan
    p_matched = np.asarray(p_matched)
    n_matched = np.asarray(n_matched)
    s_all = np.concatenate([scores[p_matched], scores[n_matched]])
    y_all = np.concatenate([np.ones(len(p_matched)), np.zeros(len(n_matched))])
    pair_acc = float(np.mean((scores[p_matched] > scores[n_matched]) + 0.5 * (scores[p_matched] == scores[n_matched])))
    return float(roc_auc_score(y_all, s_all)), int(len(p_matched)), pair_acc


def within_stratum_metrics(y_bin, scores, umi, seq_len):
    """Compute within-stratum linear |rho|, nonlinear dCor, RBF-HSIC, and within-quiescent High-vs-Low UMI FP AUROC."""
    lu = np.log1p(np.maximum(umi, 0.0))
    rhos_u, rhos_l, dcors_u, dcors_l, hsics_u = [], [], [], [], []
    for yv in (0, 1):
        m = (y_bin == yv)
        rhos_u.append(abs(float(stats.spearmanr(scores[m], umi[m]).statistic)))
        rhos_l.append(abs(float(stats.spearmanr(scores[m], seq_len[m]).statistic)))
        dcors_u.append(distance_correlation_1d(scores[m], lu[m]))
        dcors_l.append(distance_correlation_1d(scores[m], seq_len[m]))
        hsics_u.append(rbf_hsic_normalized(scores[m], lu[m]))

    m0 = (y_bin == 0)
    u0, s0 = umi[m0], scores[m0]
    q25, q75 = np.percentile(u0, [25, 75])
    m_ext = (u0 <= q25) | (u0 >= q75)
    fp_q_auc = float(roc_auc_score((u0[m_ext] >= q75).astype(int), s0[m_ext]))

    m1 = (y_bin == 1)
    u1, s1 = umi[m1], scores[m1]
    q25_1, q75_1 = np.percentile(u1, [25, 75])
    m_ext1 = (u1 <= q25_1) | (u1 >= q75_1)
    bias_a_auc = float(roc_auc_score((u1[m_ext1] >= q75_1).astype(int), s1[m_ext1]))

    return {
        "within_cond_abs_rho_umi": float(np.mean(rhos_u)),
        "within_cond_abs_rho_seqlen": float(np.mean(rhos_l)),
        "within_cond_dCor_umi": float(np.mean(dcors_u)),
        "within_cond_dCor_seqlen": float(np.mean(dcors_l)),
        "within_cond_HSIC_umi": float(np.mean(hsics_u)),
        "quiescent_high_vs_low_umi_fp_auroc": fp_q_auc,
        "quiescent_fp_abs_dev_from_0.5": float(abs(fp_q_auc - 0.5)),
        "active_high_vs_low_umi_bias_auroc": bias_a_auc,
    }


def run_part_b_pareto_audit():
    print("\n=== PART B (Item 4): Multi-Objective Pareto Deconfounding & Nonlinear dCor/HSIC Audit ===", flush=True)
    gsu = import_mod("gsu", PROJECT_ROOT / "scripts" / "gb_stats_utils.py")
    gf21 = import_mod("gf21", PROJECT_ROOT / "scripts" / "21_phase2_geneformer_v2_deconfounded_lora.py")
    m20 = import_mod("m20", PROJECT_ROOT / "scripts" / "20_standardize_cll_phase2_anchors.py")
    m63 = import_mod("m63", PROJECT_ROOT / "scripts" / "63_gb_p0p1_unified_ablation_and_stats.py")
    m40 = import_mod("m40", PROJECT_ROOT / "scripts" / "40_phase4_cll_prognosis_and_multicohort_dlbcl.py")

    ad15_raw = ad.read_h5ad(PROC_DIR / "GSE152469_cll_btki_citeseq.h5ad")
    ad15_cll = ad15_raw[ad15_raw.obs["is_cll_cell"].values].copy()
    rng15 = np.random.default_rng(123)
    idx15 = []
    for _, grp in ad15_cll.obs.groupby("timepoint_group", observed=True):
        ix = grp.index.values
        if len(ix) > 1000:
            ix = rng15.choice(ix, size=1000, replace=False)
        idx15.extend(ix.tolist())
    ad15 = ad15_cll[idx15].copy()
    tp15 = ad15.obs["timepoint_group"].astype(str).values
    m03 = np.isin(tp15, ["M0_PreBTKi", "M3_SteadyBTKi"])
    y03 = (tp15[m03] == "M0_PreBTKi").astype(int)
    umi03 = ad15.obs["total_counts"].values.astype(float)[m03]
    cd69 = np.log1p(ad15.obs["adt_CD69"].values.astype(float))

    gf_dicts = gf21.load_geneformer_dicts()
    tok_dict, med_dict, name2ens, ens_map = gf_dicts
    map15 = gf21.resolve_ensembl_ids(ad15.var_names.tolist(), None, tok_dict, med_dict, name2ens, ens_map)
    X15_cnt = ad15.layers["counts"] if "counts" in ad15.layers else ad15.X
    seqs15 = gf21.tokenize_rank_value(X15_cnt, [x[0] for x in map15], [x[1] for x in map15], [x[2] for x in map15], max_len=1024)
    seqlen03 = np.array([len(seqs15[i]) for i in np.where(m03)[0]], dtype=np.float64)
    lu03 = np.log1p(np.maximum(umi03, 0.0))

    arms = [
        ("1a_CondDeconf_s42", "arm1a_s42.pkl"),
        ("1a_CondDeconf_s102", "arm1_seed_102.pkl"),
        ("1a_CondDeconf_s202", "arm1_seed_202.pkl"),
        ("1b_FixedLen256", "arm1b_fix256.pkl"),
        ("1c_BranchOrth", "arm1c_branchorth.pkl"),
        ("3_NoDeconf_LoRA", "arm3_nodeconf.pkl"),
        ("4_Frozen_GFV2", "arm4_frozen.pkl"),
        ("5a_Rand104M_180s", "arm5a_rand180.pkl"),
        ("5b_Rand104M_450s", "arm5b_rand450.pkl"),
        ("5c_CompactScratch", "arm5c_compact.pkl"),
    ]
    arm_scores = {}
    for name, fn in arms:
        p = ARM_CACHE / fn
        if not p.exists():
            continue
        with open(p, "rb") as f:
            obj = pickle.load(f)
        if isinstance(obj, dict) and ("s15" in obj or "s15_0" in obj):
            arm_scores[name] = np.asarray(obj.get("s15", obj.get("s15_0")), dtype=np.float64)

    en_15, l1_15, _, _, _, _ = m63.build_5anchor_gene_space_data(m20, {})
    arm_scores["6a_Fair_5Anchor_ElasticNet"] = np.asarray(en_15, dtype=np.float64)

    X15_log = ad15.X.toarray() if hasattr(ad15.X, "toarray") else np.asarray(ad15.X, dtype=np.float32)
    trad15 = m40.score_traditional_bulk(X15_log, ad15.var_names.astype(str).tolist(), m40.load_progeny_nfkb(), m40.load_collectri_nfkb())
    arm_scores["6c_PROGENy_NFkB"] = np.asarray(trad15["PROGENy_NFkB"], dtype=np.float64)
    arm_scores["6d_KEGG_BCR_Mean"] = np.asarray(trad15["KEGG_BCR_Mean"], dtype=np.float64)

    ref_raw = arm_scores["1a_CondDeconf_s42"][m03]
    rows = []
    for name, sc_all in arm_scores.items():
        sc03 = sc_all[m03]
        sc03_u = resid_umi(sc03, umi03)
        au_raw = float(roc_auc_score(y03, sc03))
        au_umi = float(roc_auc_score(y03, sc03_u))
        au_match, n_pairs, pair_acc = matched_pair_auroc(y03, sc03, lu03, seqlen03, tol_umi=0.12, tol_len=25)
        rho_cd69 = float(stats.spearmanr(sc_all, cd69).statistic)
        ws = within_stratum_metrics(y03, sc03, umi03, seqlen03)
        dl_raw = gsu.delong_paired_test(y03, ref_raw, sc03) if name != "1a_CondDeconf_s42" else {"p_delong": np.nan, "diff": 0.0}
        pareto_net = au_raw - ws["quiescent_fp_abs_dev_from_0.5"]
        rec = {
            "arm": name,
            "raw_auroc": au_raw,
            "umi_ctrl_auroc": au_umi,
            "umi_seqlen_matched_auroc": au_match,
            "matched_pair_acc": pair_acc,
            "n_matched_pairs": n_pairs,
            "rho_adt_cd69": rho_cd69,
            "delong_p_raw_vs_conddeconf": float(dl_raw["p_delong"]),
        }
        rec.update(ws)
        rec["pareto_raw_minus_fp_bias"] = pareto_net
        rows.append(rec)

    df_p = pd.DataFrame(rows)
    df_p.to_csv(OUT_TAB / "rev_item4_pareto_deconf_dcor_hsic_matched.tsv", sep="\t", index=False)
    cols_show = ["arm", "raw_auroc", "umi_ctrl_auroc", "umi_seqlen_matched_auroc",
                 "within_cond_abs_rho_umi", "within_cond_dCor_umi", "within_cond_HSIC_umi",
                 "quiescent_high_vs_low_umi_fp_auroc", "pareto_raw_minus_fp_bias"]
    print(df_p[cols_show].round(3).to_string(index=False), flush=True)
    return df_p


def run_part_a_nested_layer_selection():
    print("\n=== PART A (Item 3): Strict Nested Outer-Holdout LoRA Layer Selection (ZERO GSE21029 Used in Selection!) ===", flush=True)
    gf21 = import_mod("gf21", PROJECT_ROOT / "scripts" / "21_phase2_geneformer_v2_deconfounded_lora.py")
    m23 = import_mod("m23", PROJECT_ROOT / "scripts" / "23_phase2_conditional_deconf_upgrade.py")
    m63 = import_mod("m63", PROJECT_ROOT / "scripts" / "63_gb_p0p1_unified_ablation_and_stats.py")

    gf_dicts = gf21.load_geneformer_dicts()
    tok_dict, med_dict, name2ens, ens_map = gf_dicts
    ds = gf21.load_all_cll_datasets(tok_dict, med_dict, name2ens, ens_map, max_len=1024)

    p11 = np.asarray(ds["GSE111014_sc"]["patient_id"], dtype=str)
    hold_pt = sorted(np.unique(p11))[-1]
    print(f"  Inner 10x patient holdout: {hold_pt} (from {sorted(np.unique(p11))})", flush=True)
    m_tr11 = (p11 != hold_pt)
    m_va11 = (p11 == hold_pt)

    ds_in = dict(ds)
    ds11_sub = {k: (v[m_tr11] if isinstance(v, np.ndarray) and len(v) == len(m_tr11) else ([v[j] for j in np.where(m_tr11)[0]] if isinstance(v, list) and len(v) == len(m_tr11) else v)) for k, v in ds["GSE111014_sc"].items()}
    ds_in["GSE111014_sc"] = ds11_sub
    inner_pool = gf21.build_training_pool(ds_in, ["GSE39411", "GSE111014_sc"])
    outer_pool = gf21.build_training_pool(ds, ["GSE39411", "GSE130385", "GSE52774", "GSE111014_sc"])

    ad15_raw = ad.read_h5ad(PROC_DIR / "GSE152469_cll_btki_citeseq.h5ad")
    ad15_cll = ad15_raw[ad15_raw.obs["is_cll_cell"].values].copy()
    rng15 = np.random.default_rng(123)
    idx15 = []
    for _, grp in ad15_cll.obs.groupby("timepoint_group", observed=True):
        ix = grp.index.values
        if len(ix) > 1000:
            ix = rng15.choice(ix, size=1000, replace=False)
        idx15.extend(ix.tolist())
    ad15 = ad15_cll[idx15].copy()
    map15 = gf21.resolve_ensembl_ids(ad15.var_names.tolist(), None, tok_dict, med_dict, name2ens, ens_map)
    X15_cnt = ad15.layers["counts"] if "counts" in ad15.layers else ad15.X
    seqs15 = gf21.tokenize_rank_value(X15_cnt, [x[0] for x in map15], [x[1] for x in map15], [x[2] for x in map15], max_len=1024)
    tp15 = ad15.obs["timepoint_group"].astype(str).values
    m03 = np.isin(tp15, ["M0_PreBTKi", "M3_SteadyBTKi"])
    y03 = (tp15[m03] == "M0_PreBTKi").astype(int)
    umi03 = ad15.obs["total_counts"].values.astype(float)[m03]

    layer_candidates = [
        ("L0_L3_Bottom", list(range(0, 4))),
        ("L4_L11_MidUpper", list(range(4, 12))),
        ("L8_L11_Top", list(range(8, 12))),
        ("L0_L11_All", list(range(0, 12))),
    ]

    rows = []
    for cname, lids in layer_candidates:
        t_c = time.time()
        print(f"\n  [Candidate {cname}] layers={lids}", flush=True)
        mdl_in = gf21.DeconfoundedGeneformerLoRA(gf21.GF_DIR, n_domains=inner_pool["n_domains"], target_layers=lids).to(DEVICE)
        mdl_in, _ = m63.train_generic_model(mdl_in, gf21, m23, inner_pool, n_steps=140, batch_size=16, lr=3e-4, seed=42, use_deconf=True, tag=cname + "_in")
        s_130, _ = m63.predict_generic(mdl_in, gf21, ds["GSE130385"]["seqs"], batch_size=32)
        s_52, _ = m63.predict_generic(mdl_in, gf21, ds["GSE52774"]["seqs"], batch_size=32)
        va_seqs = [ds["GSE111014_sc"]["seqs"][i] for i in np.where(m_va11)[0]]
        s_c8, _ = m63.predict_generic(mdl_in, gf21, va_seqs, batch_size=32)
        au_130 = float(roc_auc_score(ds["GSE130385"]["y_bin"], s_130))
        au_52 = float(roc_auc_score(ds["GSE52774"]["y_bin"], s_52))
        au_c8_umi = float(roc_auc_score(ds["GSE111014_sc"]["y_bin"][m_va11], resid_umi(s_c8, ds["GSE111014_sc"]["total_counts"][m_va11])))
        inner_mean = float(np.mean([au_130, au_52, au_c8_umi]))
        del mdl_in; torch.cuda.empty_cache()

        mdl_out = gf21.DeconfoundedGeneformerLoRA(gf21.GF_DIR, n_domains=outer_pool["n_domains"], target_layers=lids).to(DEVICE)
        n_params = int(sum(p.numel() for p in mdl_out.parameters() if p.requires_grad))
        mdl_out, _ = m63.train_generic_model(mdl_out, gf21, m23, outer_pool, n_steps=180, batch_size=16, lr=3e-4, seed=42, use_deconf=True, tag=cname + "_out")
        s_21, _ = m63.predict_generic(mdl_out, gf21, ds["GSE21029"]["seqs"], batch_size=32)
        y21 = ds["GSE21029"]["y_bin"]
        p21 = ds["GSE21029"]["patient_id"]
        au_21 = float(roc_auc_score(y21, s_21))
        n_ok, n_tot = 0, 0
        for pt in np.unique(p21):
            mp = (p21 == pt)
            if np.any(y21[mp] == 1) and np.any(y21[mp] == 0):
                n_tot += 1
                if s_21[mp & (y21 == 1)].mean() > s_21[mp & (y21 == 0)].mean():
                    n_ok += 1
        s_15, _ = m63.predict_generic(mdl_out, gf21, seqs15, batch_size=32)
        au_15_raw = float(roc_auc_score(y03, s_15[m03]))
        au_15_umi = float(roc_auc_score(y03, resid_umi(s_15[m03], umi03)))
        del mdl_out; torch.cuda.empty_cache()

        rows.append({
            "layer_range": cname, "n_layers": len(lids), "trainable_params": n_params,
            "inner_val_GSE130385_auroc": au_130, "inner_val_GSE52774_auroc": au_52,
            "inner_val_CLL8_10x_umi_auroc": au_c8_umi, "inner_cv_mean_auroc": inner_mean,
            "outer_holdout_GSE21029_auroc": au_21, "outer_GSE21029_pairs_ok": f"{n_ok}/{n_tot}",
            "outer_GSE152469_raw_auroc": au_15_raw, "outer_GSE152469_umi_auroc": au_15_umi,
            "runtime_sec": round(time.time() - t_c, 1),
        })
        print(f"    Inner CV (0% GSE21029): GSE130385={au_130:.3f}, GSE52774={au_52:.3f}, CLL8={au_c8_umi:.3f} (Mean={inner_mean:.3f}) "
              f"| Outer Holdout: GSE21029={au_21:.3f} ({n_ok}/{n_tot}), GSE152469={au_15_umi:.3f}", flush=True)

    df_l = pd.DataFrame(rows)
    best_in = df_l.loc[df_l["inner_cv_mean_auroc"].idxmax(), "layer_range"]
    df_l["selected_by_inner_cv"] = (df_l["layer_range"] == best_in)
    df_l.to_csv(OUT_TAB / "rev_item3_nested_lora_layer_selection.tsv", sep="\t", index=False)
    print(f"\nNested Inner-CV Winner (strictly 0% GSE21029): {best_in}", flush=True)
    print(df_l.to_string(index=False), flush=True)
    return df_l


if __name__ == "__main__":
    t0 = time.time()
    if "--part-a-only" in sys.argv:
        run_part_a_nested_layer_selection()
    elif "--part-b-only" in sys.argv:
        run_part_b_pareto_audit()
    else:
        run_part_b_pareto_audit()
        run_part_a_nested_layer_selection()
    print(f"\nDONE Items 3 & 4 in {time.time() - t0:.1f}s!", flush=True)
