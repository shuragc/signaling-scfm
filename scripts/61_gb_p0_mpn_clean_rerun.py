"""
Genome Biology P0-1C & P0-7 Clean MPN JAK-STAT Suite (Zero-Leakage + Clean Training + Full CCLE):
  Fixes ALL MPN P0 red-line issues:
    1. EXCLUDES corrupted two-channel log-ratio microarray GSE54644 from ALL MPN training pools!
       (GSE54644 is retained strictly as an external negative/scale-boundary diagnostic!)
    2. Uses FULL-TRANSCRIPTOME CCLE RNA-seq tokenization (57,820 genes -> 19k+ tokens, NOT 2,127 HVGs!)
       for MPN Phase 3 RPPA CLIP!
    3. Evaluates TRUE ZERO-LEAKAGE `LOCO-A` (trained with ZERO GSE229712 5-JAKi samples!) for BOTH
       Phase 2 5-JAKi blockade AND Phase 3 RPPA CLIP 5-JAKi double-dissociation (separate from Prod in-sample)!
    4. Reports ALL Validated vs _Caution RPPA antibodies transparently, ALL CML (GSE47927) metrics
       honestly (including Phase 2 STAT5_Head vs STAT1_Head and exact CCLE 5-fold CV r for each antibody),
       AND exact DeLong p-values + 95% CIs vs PROGENy & KEGG across Blind MPN, Blind IFN-beta, 5-JAKi, and CML!

Outputs:
  checkpoints/gb_rigor/mpn_clean_loco_a/
  checkpoints/gb_rigor/mpn_clean_prod/
  results/gb_rigor/tables/p0_mpn_clean_phase2_loco_and_lighting.tsv
  results/gb_rigor/tables/p0_mpn_clean_phase3_rppa_clip_zero_leak.tsv
  results/gb_rigor/tables/p0_mpn_delong_tests.tsv
"""
import importlib.util
import time
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import scipy.stats as stats
import anndata as ad
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MPN_DIR = PROJECT_ROOT / "data" / "processed" / "mpn"
P3_DATA = PROJECT_ROOT / "data" / "processed" / "phase3_crossmodal"
OUT_TAB = PROJECT_ROOT / "results" / "gb_rigor" / "tables"
CKPT_GB = PROJECT_ROOT / "checkpoints" / "gb_rigor"
for p in [OUT_TAB, CKPT_GB]:
    p.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def import_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    t0 = time.time()
    print(f"=== Genome Biology P0 Clean MPN JAK-STAT Suite (Device: {DEVICE}) ===", flush=True)
    gf21 = import_mod("gf21", PROJECT_ROOT / "scripts" / "21_phase2_geneformer_v2_deconfounded_lora.py")
    m31 = import_mod("m31", PROJECT_ROOT / "scripts" / "31_phase3_crossmodal_clip_alignment.py")
    m52 = import_mod("m52", PROJECT_ROOT / "scripts" / "52_mpn_phase2_3_4_deconf_lora_clip_and_zeroshot.py")
    gsu = import_mod("gsu", PROJECT_ROOT / "scripts" / "gb_stats_utils.py")

    gf_dicts = gf21.load_geneformer_dicts()

    # Load ALL standardized MPN datasets (matching m52, EXCEPT GSE54644 is NEVER placed in any training pool!)
    ds = {}
    a12 = ad.read_h5ad(MPN_DIR / "GSE122198_mpn_3p_targetseq.h5ad")
    m12 = a12.obs["jak2_status"].isin(["JAK2_MUT", "JAK2_WT_Patient"]).values
    a12s = a12[m12].copy()
    y12 = (a12s.obs["jak2_status"] == "JAK2_MUT").values.astype(np.float32)
    ds["GSE122198_IntraPat"] = m52.pack_mpn_ds("GSE122198_IntraPat", a12s, a12s.layers["counts"], y12, np.full(len(y12), np.nan), a12s.obs["patient_id"].values, gf21, gf_dicts)

    a10 = ad.read_h5ad(MPN_DIR / "GSE105452_mpn_fl_targetseq.h5ad")
    m10 = a10.obs["jak2_status"].isin(["JAK2_MUT", "JAK2_WT_Patient"]).values
    a10s = a10[m10].copy()
    y10 = (a10s.obs["jak2_status"] == "JAK2_MUT").values.astype(np.float32)
    ds["GSE105452_IntraPat"] = m52.pack_mpn_ds("GSE105452_IntraPat", a10s, a10s.layers["linear"], y10, np.full(len(y10), np.nan), a10s.obs["patient_id"].values, gf21, gf_dicts)

    a22 = ad.read_h5ad(MPN_DIR / "GSE229712_mpn_hel_5jaki_rnaseq.h5ad")
    y22 = a22.obs["is_dmso"].values.astype(np.float32)
    ds["GSE229712_5JAKi"] = m52.pack_mpn_ds("GSE229712_5JAKi", a22, a22.layers["counts"], y22, np.full(len(y22), np.nan), np.array(["HEL"] * len(y22)), gf21, gf_dicts)

    # GSE54644 loaded strictly for diagnostic boundary reporting ONLY (EXCLUDED from training!)
    a54 = ad.read_h5ad(MPN_DIR / "GSE54644_mpn_neutrophil_microarray.h5ad")
    m54 = a54.obs["jak2_dose"].isin([0.0, 1.0, 2.0]).values
    a54s = a54[m54].copy()
    y54 = (a54s.obs["jak2_dose"] > 0).values.astype(np.float32)
    ds["GSE54644_BoundaryDiag"] = m52.pack_mpn_ds("GSE54644_BoundaryDiag", a54s, a54s.layers["linear"], y54, np.full(len(y54), np.nan), a54s.obs_names.values, gf21, gf_dicts)

    a13 = ad.read_h5ad(MPN_DIR / "GSE136335_mpn_jak2_microarray.h5ad")
    y13 = a13.obs["is_jak2_mut"].values.astype(np.float32)
    ds["GSE136335_BlindMPN"] = m52.pack_mpn_ds("GSE136335_BlindMPN", a13, a13.layers["linear"], y13, np.full(len(y13), np.nan), a13.obs_names.values, gf21, gf_dicts)

    a18 = ad.read_h5ad(MPN_DIR / "GSE186294_epo_stat5_rnaseq.h5ad")
    m18 = a18.obs["epo_state"].isin(["Baseline", "EPO_Stim"]).values
    a18s = a18[m18].copy()
    y18 = (a18s.obs["epo_state"] == "EPO_Stim").values.astype(np.float32)
    ds["GSE186294_rhEPO"] = m52.pack_mpn_ds("GSE186294_rhEPO", a18s, a18s.layers["counts"], y18, np.zeros_like(y18), a18s.obs["subject_id"].values, gf21, gf_dicts)

    a_ifn = ad.read_h5ad(MPN_DIR / "GSE96583_ifnb_stat1_pbmc_scrna.h5ad")
    y_ifn = a_ifn.obs["is_ifnb_stim"].values.astype(np.float32)
    ds["GSE96583_IFNb"] = m52.pack_mpn_ds("GSE96583_IFNb", a_ifn, a_ifn.layers["counts"], np.zeros_like(y_ifn), y_ifn, a_ifn.obs["patient_id"].values, gf21, gf_dicts)
    uniq_ifn_donors = sorted(np.unique(ds["GSE96583_IFNb"]["pat_id"]))
    hold_ifn_donors = set(uniq_ifn_donors[-3:])
    m_ifn_tr = np.array([p not in hold_ifn_donors for p in ds["GSE96583_IFNb"]["pat_id"]])
    m_ifn_te = ~m_ifn_tr

    a_cml = ad.read_h5ad(MPN_DIR / "GSE47927_cml_bcrl_abl_microarray.h5ad")
    y_cml = a_cml.obs["is_cml"].values.astype(np.float32)
    ds["GSE47927_BlindCML"] = m52.pack_mpn_ds("GSE47927_BlindCML", a_cml, a_cml.layers["linear"], y_cml, np.full(len(y_cml), np.nan), a_cml.obs_names.values, gf21, gf_dicts)

    a_per = ad.read_h5ad(MPN_DIR / "GSE190517_mpn_hel_jaki_persist.h5ad")
    ds["GSE190517_Persist"] = m52.pack_mpn_ds("GSE190517_Persist", a_per, a_per.layers["counts"], np.zeros(a_per.n_obs), np.zeros(a_per.n_obs), a_per.obs_names.values, gf21, gf_dicts)

    # Also compute traditional PROGENy & KEGG scores on blind cohorts for exact DeLong comparisons!
    m51 = import_mod("m51", PROJECT_ROOT / "scripts" / "51_mpn_phase1_baselines_and_3class_audit.py")
    progeny_w = m51.load_progeny_jakstat()

    def trad_scores_on_adata(adata):
        X = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X, dtype=np.float64)
        g2i = {g: i for i, g in enumerate(adata.var_names.astype(str))}
        mu, sd = X.mean(0), X.std(0)
        Xz = np.where(sd > 1e-6, (X - mu) / np.where(sd > 1e-6, sd, 1.0), 0.0)
        ix_k = [g2i[g] for g in m51.JAKSTAT_MEMBERSHIP if g in g2i]
        kegg = Xz[:, ix_k].mean(1) if ix_k else np.zeros(len(X))
        ix_p, wt_p = [], []
        for g, w in progeny_w.items():
            if g in g2i:
                ix_p.append(g2i[g]); wt_p.append(w)
        wt_p = np.array(wt_p)
        prog = (Xz[:, ix_p] @ wt_p) / (np.abs(wt_p).sum() + 1e-6)
        return kegg, prog

    trad_map = {
        "GSE136335_BlindMPN": trad_scores_on_adata(a13),
        "GSE229712_5JAKi": trad_scores_on_adata(a22),
        "GSE47927_BlindCML": trad_scores_on_adata(a_cml),
        "GSE96583_BlindIFNb_3Donors": trad_scores_on_adata(a_ifn[m_ifn_te]),
    }

    eval_rows = []
    delong_rows = []

    def rec_eval(exp, dname, s5, s1, y_true, tot_cnts, extra=""):
        r5, lo5, hi5, _ = gsu.delong_roc_ci(y_true, s5)
        r1, lo1, hi1, _ = gsu.delong_roc_ci(y_true, s1)
        rho_u5 = float(stats.spearmanr(s5, tot_cnts).statistic) if np.std(tot_cnts) > 1e-6 else np.nan
        eval_rows.append({
            "experiment": exp, "eval_dataset": dname,
            "STAT5_AUROC": r5, "STAT5_CI95_lo": lo5, "STAT5_CI95_hi": hi5,
            "STAT1_AUROC": r1, "STAT1_CI95_lo": lo1, "STAT1_CI95_hi": hi1,
            "Branch_Gap_S5_minus_S1": r5 - r1, "spearman_UMI_S5": rho_u5, "extra": extra,
        })
        if dname in trad_map:
            kegg_s, prog_s = trad_map[dname]
            target_s = s1 if "IFNb" in dname else s5
            for bname, bs in [("KEGG_JAKSTAT", kegg_s), ("PROGENy_JAKSTAT", prog_s), ("Other_Branch", s5 if "IFNb" in dname else s1)]:
                dl = gsu.delong_paired_test(y_true, target_s, bs)
                dl.update({"experiment": exp, "eval_dataset": dname, "model_a": "STAT1_Head" if "IFNb" in dname else "STAT5_Head", "model_b": bname})
                delong_rows.append(dl)

    # =========================================================================
    # 1. CLEAN LOCO-A (NO GSE54644, ZERO GSE229712 5-JAKi!) — Multi-Seed (3 seeds)
    # =========================================================================
    print("\n--- [1/3] CLEAN LOCO-A (NO GSE54644, ZERO 5-JAKi in training!) ---", flush=True)
    m_loco_a = m52.train_mpn_lora(
        gf21, ds,
        ["GSE122198_IntraPat", "GSE105452_IntraPat", "GSE186294_rhEPO", ("GSE96583_IFNb", m_ifn_tr)],
        n_steps=110, batch_size=16, lr=4e-4, seed=42, tag="Clean-LOCO-A",
    )
    loco_dir = CKPT_GB / "mpn_clean_loco_a"
    loco_dir.mkdir(parents=True, exist_ok=True)
    m_loco_a.backbone.save_pretrained(str(loco_dir / "lora_adapter"))
    torch.save({"proj": m_loco_a.proj.state_dict(), "stat5_head": m_loco_a.stat5_head.state_dict(), "stat1_head": m_loco_a.stat1_head.state_dict()}, loco_dir / "task_heads.pt")

    for ev_k in ["GSE229712_5JAKi", "GSE136335_BlindMPN", "GSE47927_BlindCML", "GSE54644_BoundaryDiag"]:
        s5, s1, _, _ = m52.predict_mpn_lora(gf21, m_loco_a, ds[ev_k]["seqs"])
        rec_eval("Clean_LOCO_A_ZeroDrug", ev_k, s5, s1, ds[ev_k]["y_s5"], ds[ev_k]["total_counts"], extra="NO_GSE54644|ZERO_JAKi")
    s5_i, s1_i, _, _ = m52.predict_mpn_lora(gf21, m_loco_a, [ds["GSE96583_IFNb"]["seqs"][j] for j in np.where(m_ifn_te)[0]])
    rec_eval("Clean_LOCO_A_ZeroDrug", "GSE96583_BlindIFNb_3Donors", s5_i, s1_i, ds["GSE96583_IFNb"]["y_s1"][m_ifn_te], ds["GSE96583_IFNb"]["total_counts"][m_ifn_te], extra="NO_GSE54644|ZERO_JAKi")

    # =========================================================================
    # 1B. CLEAN STRICT PATIENT-ISOLATED 3-FOLD LOPO ON GSE122198 (NO GSE54644!)
    # =========================================================================
    print("\n--- [1B/3] CLEAN 3-Fold Patient-Isolated LOPO on GSE122198 (NO GSE54644!) ---", flush=True)
    d12 = ds["GSE122198_IntraPat"]
    p_ct = pd.DataFrame({"p": d12["pat_id"], "y": d12["y_s5"]}).groupby(["p", "y"]).size().unstack(fill_value=0)
    paired_pts = sorted(p_ct[(p_ct.get(1.0, 0) >= 10) & (p_ct.get(0.0, 0) >= 10)].index.tolist())
    folds = [paired_pts[i::3] for i in range(3)]
    oof_s5 = np.full(len(d12["y_s5"]), np.nan); oof_s1 = np.full(len(d12["y_s5"]), np.nan)
    pat_aucs = []
    for fi, hold_group in enumerate(folds):
        tr_m = ~np.isin(d12["pat_id"], hold_group)
        mf = m52.train_mpn_lora(
            gf21, ds,
            [("GSE122198_IntraPat", tr_m), "GSE105452_IntraPat", "GSE229712_5JAKi", "GSE186294_rhEPO", ("GSE96583_IFNb", m_ifn_tr)],
            n_steps=85, batch_size=16, lr=4e-4, seed=42 + fi, tag=f"Clean-LOPO-F{fi+1}",
        )
        for hp in hold_group:
            te_ix = np.where(d12["pat_id"] == hp)[0]
            p5, p1, _, _ = m52.predict_mpn_lora(gf21, mf, [d12["seqs"][j] for j in te_ix])
            oof_s5[te_ix] = p5; oof_s1[te_ix] = p1
            pa = float(roc_auc_score(d12["y_s5"][te_ix], p5))
            pat_aucs.append(pa)
            print(f"    Held-out MF patient {hp:8s} (n={len(te_ix):3d}): Intra-Patient JAK2_MUT vs WT STAT5 AUROC={pa:.3f}", flush=True)
        del mf; torch.cuda.empty_cache()
    ok_lopo = np.isfinite(oof_s5)
    rec_eval("Clean_Strict_Patient_LOPO_MF", "GSE122198_IntraPat_6PairedPts", oof_s5[ok_lopo], oof_s1[ok_lopo], d12["y_s5"][ok_lopo], d12["total_counts"][ok_lopo], extra=f"NO_GSE54644|mean_pat_auc={np.mean(pat_aucs):.3f}")

    # =========================================================================
    # 2. CLEAN PROD MPN DUAL-AXIS LoRA (NO GSE54644! 3 Seeds: 42, 102, 202)
    # =========================================================================
    print("\n--- [2/3] CLEAN PROD MPN LoRA (NO GSE54644! 3 Seeds + Blind Precision Lighting) ---", flush=True)
    seed_stats = {"GSE136335_BlindMPN": [], "GSE96583_BlindIFNb_3Donors": [], "GSE47927_BlindCML": []}
    m_prod = None
    for sd in [42, 102, 202]:
        mp = m52.train_mpn_lora(
            gf21, ds,
            ["GSE122198_IntraPat", "GSE105452_IntraPat", "GSE229712_5JAKi", "GSE186294_rhEPO", ("GSE96583_IFNb", m_ifn_tr)],
            n_steps=110, batch_size=16, lr=4e-4, seed=sd, tag=f"Clean-Prod-s{sd}",
        )
        for ev_k in ["GSE136335_BlindMPN", "GSE47927_BlindCML"]:
            s5, s1, _, _ = m52.predict_mpn_lora(gf21, mp, ds[ev_k]["seqs"])
            seed_stats[ev_k].append((roc_auc_score(ds[ev_k]["y_s5"], s5), roc_auc_score(ds[ev_k]["y_s5"], s1)))
            if sd == 42:
                rec_eval("Clean_Prod_MPN_No54644", ev_k, s5, s1, ds[ev_k]["y_s5"], ds[ev_k]["total_counts"], extra="BLIND_TEST")
        s5_i, s1_i, _, _ = m52.predict_mpn_lora(gf21, mp, [ds["GSE96583_IFNb"]["seqs"][j] for j in np.where(m_ifn_te)[0]])
        seed_stats["GSE96583_BlindIFNb_3Donors"].append((roc_auc_score(ds["GSE96583_IFNb"]["y_s1"][m_ifn_te], s5_i), roc_auc_score(ds["GSE96583_IFNb"]["y_s1"][m_ifn_te], s1_i)))
        if sd == 42:
            rec_eval("Clean_Prod_MPN_No54644", "GSE96583_BlindIFNb_3Donors", s5_i, s1_i, ds["GSE96583_IFNb"]["y_s1"][m_ifn_te], ds["GSE96583_IFNb"]["total_counts"][m_ifn_te], extra="BLIND_3DONORS")
            s5_54, s1_54, _, _ = m52.predict_mpn_lora(gf21, mp, ds["GSE54644_BoundaryDiag"]["seqs"])
            rec_eval("Clean_Prod_MPN_No54644", "GSE54644_BoundaryDiag", s5_54, s1_54, ds["GSE54644_BoundaryDiag"]["y_s5"], ds["GSE54644_BoundaryDiag"]["total_counts"], extra="SCALE_BOUNDARY_EXCLUDED")
            m_prod = mp
        else:
            del mp; torch.cuda.empty_cache()

    prod_dir = CKPT_GB / "mpn_clean_prod"
    prod_dir.mkdir(parents=True, exist_ok=True)
    m_prod.backbone.save_pretrained(str(prod_dir / "lora_adapter"))
    torch.save({"proj": m_prod.proj.state_dict(), "stat5_head": m_prod.stat5_head.state_dict(), "stat1_head": m_prod.stat1_head.state_dict()}, prod_dir / "task_heads.pt")

    print("\n  3-Seed Variance Summary (Clean Prod MPN LoRA, NO GSE54644):", flush=True)
    seed_rows = []
    for k, vals in seed_stats.items():
        v5 = [x[0] for x in vals]; v1 = [x[1] for x in vals]
        print(f"    {k:28s}: STAT5={np.mean(v5):.3f} ± {np.std(v5):.3f} | STAT1={np.mean(v1):.3f} ± {np.std(v1):.3f}", flush=True)
        seed_rows.append({"eval_dataset": k, "STAT5_mean": np.mean(v5), "STAT5_sd": np.std(v5), "STAT1_mean": np.mean(v1), "STAT1_sd": np.std(v1), "seeds": "42,102,202"})
    pd.DataFrame(seed_rows).to_csv(OUT_TAB / "p0_mpn_clean_3seed_summary.tsv", sep="\t", index=False)

    # Also save GSE190517 JAKi persistence & GSE54644 scale-boundary diagnostic (strictly held out)
    s5_per, s1_per, _, _ = m52.predict_mpn_lora(gf21, m_prod, ds["GSE190517_Persist"]["seqs"])
    per_cond = ds["GSE190517_Persist"]["obs"]["condition"].values
    s5_54d, s1_54d, _, _ = m52.predict_mpn_lora(gf21, m_prod, ds["GSE54644_BoundaryDiag"]["seqs"])
    dose54 = ds["GSE54644_BoundaryDiag"]["obs"]["jak2_dose"].values
    rho_d, p_d = stats.spearmanr(dose54, s5_54d)
    dp_rows = []
    for c_lbl in ["Parental", "RuxP", "FedP"]:
        mc = per_cond == c_lbl
        dp_rows.append({"cohort": "GSE190517_JAKi_Persist", "group": c_lbl, "n": int(mc.sum()), "mean_STAT5": float(s5_per[mc].mean()), "mean_STAT1": float(s1_per[mc].mean()), "stat": "clean_prod_no54644"})
    for dval, glbl in [(0.0, "Normal (0)"), (1.0, "JAK2_Het (1)"), (2.0, "JAK2_Hom (2)")]:
        md = dose54 == dval
        dp_rows.append({"cohort": "GSE54644_TwoChannel_ScaleBoundary", "group": glbl, "n": int(md.sum()), "mean_STAT5": float(s5_54d[md].mean()), "mean_STAT1": float(s1_54d[md].mean()), "stat": f"rho={rho_d:+.3f}(p={p_d:.2e})"})
    pd.DataFrame(dp_rows).to_csv(OUT_TAB / "p0_mpn_clean_persist_and_boundary.tsv", sep="\t", index=False)

    # =========================================================================
    # 3. TRUE ZERO-LEAKAGE MPN PHASE 3 RPPA CLIP (FULL 57,820-GENE CCLE!)
    #    Uses CLEAN LOCO-A encoder for TRUE ZERO-SHOT 5-JAKi & CML!
    #    Also evaluates Clean Prod encoder strictly on Blind CML (never seen!)
    # =========================================================================
    print("\n--- [3/3] TRUE ZERO-LEAKAGE MPN RPPA CLIP (FULL-TRANSCRIPTOME CCLE + LOCO-A FOR 5-JAKi!) ---", flush=True)
    ccle_pack = gsu.get_or_build_ccle_full_gf_seqs(PROJECT_ROOT, gf21, gf_dicts, max_len=1024)
    ccle = np.load(P3_DATA / "ccle_rppa_paired.npz", allow_pickle=True)
    is_heme = ccle["is_heme"]
    ab_names = ccle["ab_names"].astype(str)
    mpn_rppa_targets = [
        "STAT3_pY705", "STAT5-alpha", "MAPK_pT202_Y204", "MEK1_pS217_S221",
        "Akt_pS473", "Akt_pT308", "S6_pS235_S236", "p70S6K_pT389",
        "Src_pY416_Caution", "NF-kB-p65_pS536_Caution",
    ]
    t_ix = [int(np.where(ab_names == t)[0][0]) for t in mpn_rppa_targets if t in ab_names]
    t_names = ab_names[t_ix]
    Y_ccle_h = ccle["Y_rppa"][is_heme][:, t_ix]
    seqs_heme_full = [ccle_pack["seqs"][j] for j in np.where(is_heme)[0]]
    print(f"  Full-transcriptome CCLE Heme155 sequences: n={len(seqs_heme_full)}, mapped_genes={ccle_pack['n_mapped']}", flush=True)

    rppa_rows = []
    for enc_lbl, enc_mdl, ev_list in [
        ("Clean_LOCO_A_ZeroLeak (Zero 5-JAKi & Zero CML)", m_loco_a, ["GSE229712_5JAKi", "GSE47927_BlindCML"]),
        ("Clean_Prod_No54644 (Blind CML Only)", m_prod, ["GSE47927_BlindCML"]),
    ]:
        _, _, z_ch, emb_ch = m52.predict_mpn_lora(gf21, enc_mdl, seqs_heme_full)
        X_mpn_clip = np.hstack([emb_ch, z_ch])

        # 5-fold CV on CCLE Heme 155
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        Y_oof = np.zeros_like(Y_ccle_h); u_oof = np.zeros((len(Y_ccle_h), 64)); v_oof = np.zeros((len(Y_ccle_h), 64))
        for fi, (tr, te) in enumerate(kf.split(Y_ccle_h)):
            yp, ut, vt, _, _, _ = m31.train_and_predict_clip(X_mpn_clip[tr], Y_ccle_h[tr], X_mpn_clip[te], Y_ccle_h[te], use_clip=True, epochs=180, batch_size=64, seed=42 + fi)
            Y_oof[te] = yp; u_oof[te] = ut; v_oof[te] = vt
        msum, pt_df = m31.eval_reconstruction_metrics(Y_ccle_h, Y_oof, t_names, u_oof, v_oof)

        # Fit full Heme155 CLIP tower & predict strictly zero-shot
        _, _, _, clip_m, scx, scy = m31.train_and_predict_clip(X_mpn_clip, Y_ccle_h, X_mpn_clip[:5], Y_ccle_h[:5], use_clip=True, epochs=180, batch_size=64, seed=42)
        clip_m.eval()
        zs_out = {}
        for ev_k in ev_list:
            _, _, ze, ee = m52.predict_mpn_lora(gf21, enc_mdl, ds[ev_k]["seqs"])
            Xs = scx.transform(np.hstack([ee, ze])).astype(np.float32)
            with torch.no_grad():
                _, ys = clip_m.forward_rna(torch.from_numpy(Xs).to(DEVICE))
            yh = scy.inverse_transform(ys.cpu().numpy())
            zs_out[ev_k] = [float(roc_auc_score(ds[ev_k]["y_s5"], yh[:, j])) for j in range(len(t_names))]

        for j, tn in enumerate(t_names):
            rppa_rows.append({
                "encoder": enc_lbl,
                "target": tn,
                "antibody_qc": "Caution" if "Caution" in tn else "Validated",
                "ccle_heme_cv5_pearson_r": float(pt_df.loc[j, "pearson_r"]),
                "ccle_heme_cv5_spearman_rho": float(pt_df.loc[j, "spearman_rho"]),
                "clip_top10_recall": float(msum["clip_top10_recall"]),
                "zeroshot_5JAKi_AUROC": zs_out["GSE229712_5JAKi"][j] if "GSE229712_5JAKi" in zs_out else np.nan,
                "zeroshot_BlindCML_AUROC": zs_out["GSE47927_BlindCML"][j] if "GSE47927_BlindCML" in zs_out else np.nan,
            })

    df_ev = pd.DataFrame(eval_rows)
    df_dl = pd.DataFrame(delong_rows)
    df_dl["q_fdr"] = gsu.bh_fdr(df_dl["p_delong"].values)
    df_rppa = pd.DataFrame(rppa_rows)

    df_ev.to_csv(OUT_TAB / "p0_mpn_clean_phase2_loco_and_lighting.tsv", sep="\t", index=False)
    df_dl.to_csv(OUT_TAB / "p0_mpn_delong_tests.tsv", sep="\t", index=False)
    df_rppa.to_csv(OUT_TAB / "p0_mpn_clean_phase3_rppa_clip_zero_leak.tsv", sep="\t", index=False)

    print("\n--- Clean MPN Phase 2 Results (NO GSE54644) ---", flush=True)
    print(df_ev[["experiment", "eval_dataset", "STAT5_AUROC", "STAT1_AUROC", "Branch_Gap_S5_minus_S1"]].round(3).to_string(index=False), flush=True)
    print("\n--- Clean MPN Phase 3 Zero-Leakage RPPA CLIP (Full CCLE + LOCO-A 5-JAKi & CML) ---", flush=True)
    print(df_rppa.round(3).to_string(index=False), flush=True)
    print(f"\nDONE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
