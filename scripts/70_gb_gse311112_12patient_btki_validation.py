"""
Genome Biology Revision — 12-Patient Longitudinal CLL BTKi Sensitivity & Resistance Validation
Dataset: GSE311112 (2026, PMID: 42018044)
  - 12 independent CLL patients across 35 longitudinal scRNA-seq + paired BCR clonotype samples:
      * 4 Ibrutinib-Sensitive (IBS, pt_1..pt_4): baseline -> 3yrs -> 5yrs
      * 8 Ibrutinib-Resistant (IBR, pt_5..pt_12): baseline -> btk_clone (BTK C481S) -> clinical relapse
  - STRICTLY ZERO-SHOT (never seen in Phase 1, Phase 2, or Phase 3!)

Resolves:
  1. Multi-patient external generalization (n=12 patients, overcoming single-patient GSE152469 limitation)
  2. Multi-patient resistance & relapse trajectory (IBR n=8 relapse vs IBS n=4 remission; BTK/NF-kB vs PI3K/AKT branches)
  3. Cross-patient stability & Pareto deconfounding audit across 12 patients (CondDeconf vs FixedLen-256 vs NoDeconf vs ElasticNet vs PROGENy/KEGG)
  4. Zero-shot Phase 3 Bulk CCLE Heme155 RPPA CLIP transfer across 12 unseen patients!

Outputs:
  results/gb_rigor/tables/rev_gse311112_sample_qc_and_patient_trajectories.tsv
  results/gb_rigor/tables/rev_gse311112_multipatient_benchmarks_and_pareto.tsv
  results/gb_rigor/tables/rev_gse311112_ibr_vs_ibs_relapse_and_branches.tsv
"""
import gzip
import importlib.util
import re
import time
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import scipy.io as sio
import scipy.sparse as sp
import scipy.stats as stats
import torch
import torch.nn as nn
import anndata as ad
from sklearn.metrics import roc_auc_score
from transformers import BertModel
from peft import PeftModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GSM_DIR = PROJECT_ROOT / "data" / "raw" / "cll" / "GSE311112" / "gsm_files"
CKPT_CLIP = PROJECT_ROOT / "checkpoints" / "phase3_clip"
OUT_TAB = PROJECT_ROOT / "results" / "gb_rigor" / "tables"
CACHE_DIR = PROJECT_ROOT / "data" / "processed" / "gse311112_cache"
for _d in (OUT_TAB, CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)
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


def discover_35_samples():
    """Parse all 35 longitudinal (patient, group, timepoint) samples from downloaded GSM files."""
    mats = sorted(GSM_DIR.glob("*_matrix.mtx.gz"))
    bcr_files = {p.name: p for p in sorted(GSM_DIR.glob("*_bcr_all_contig_annotations.csv.gz"))}
    tp_order_map = {"baseline": 0, "3yrs": 1, "btk_clone": 1, "5yrs": 2, "relapse": 2}
    samples = []
    pat = re.compile(r"(GSM\d+)_pt_(\d+)_(baseline|3yrs|5yrs|btk_clone|relapse)_matrix\.mtx\.gz")
    for mp in mats:
        m = pat.match(mp.name)
        if not m:
            continue
        gsm, pt_num, tp = m.group(1), int(m.group(2)), m.group(3)
        prefix = f"{gsm}_pt_{pt_num}_{tp}"
        bc_p = GSM_DIR / f"{prefix}_barcodes.tsv.gz"
        ft_p = GSM_DIR / f"{prefix}_features.tsv.gz"
        if not (bc_p.exists() and ft_p.exists()):
            continue
        bcr_match = [p for fn, p in bcr_files.items() if f"_cll_{pt_num}_{tp}_bcr_" in fn or f"_pt_{pt_num}_{tp}_bcr_" in fn]
        group = "IBS" if pt_num <= 4 else "IBR"
        tp_ord = tp_order_map[tp]
        samples.append({
            "gsm": gsm, "patient_id": f"pt_{pt_num}", "pt_num": pt_num,
            "group": group, "timepoint": tp, "tp_ord": tp_ord,
            "matrix": mp, "barcodes": bc_p, "features": ft_p,
            "bcr": bcr_match[0] if bcr_match else None,
        })
    samples.sort(key=lambda x: (x["pt_num"], x["tp_ord"]))
    return samples


def load_and_purify_cll_cells(samples, max_cells_per_sample=250, seed=42):
    """
    Purify malignant CLL B cells across all 35 samples (strict B-cell / BCR-positive & T/Myeloid-negative)
    and balance up to `max_cells_per_sample` purified CLL cells per (patient, timepoint).
    """
    cache_h5 = CACHE_DIR / f"gse311112_purified_bal{max_cells_per_sample}.npz"
    cache_meta = CACHE_DIR / f"gse311112_purified_bal{max_cells_per_sample}_meta.tsv"
    if cache_h5.exists() and cache_meta.exists():
        print(f"Loading cached purified GSE311112 cells from {cache_h5}...", flush=True)
        d = np.load(cache_h5, allow_pickle=True)
        X_cnt = sp.csr_matrix((d["data"], d["indices"], d["indptr"]), shape=tuple(d["shape"]))
        meta = pd.read_csv(cache_meta, sep="\t")
        return X_cnt, d["genes"].astype(str), d["ens_ids"].astype(str), meta

    rng = np.random.default_rng(seed)
    X_rows, meta_rows, qc_rows = [], [], []
    ref_genes, ref_ens = None, None
    b_markers = ("CD79A", "CD79B", "MS4A1", "CD19", "TCL1A")
    nonb_markers = ("CD3D", "CD3E", "CD3G", "TRAC", "LYZ", "S100A8", "S100A9", "NKG7", "GNLY")

    for s in samples:
        with gzip.open(s["features"], "rt") as f:
            feats = [ln.strip().split("\t") for ln in f]
        ens = [x[0] for x in feats]
        syms = [x[1] for x in feats]
        if ref_genes is None:
            ref_genes, ref_ens = np.array(syms, dtype=str), np.array(ens, dtype=str)
        elif len(syms) != len(ref_genes):
            raise RuntimeError(f"Feature mismatch in {s['gsm']}: {len(syms)} vs {len(ref_genes)}")

        mt_mask = np.array([g.startswith("MT-") for g in syms], dtype=bool)
        b_idx = [idx for idx, g in enumerate(syms) if g in b_markers]
        nonb_idx = [idx for idx, g in enumerate(syms) if g in nonb_markers]

        with gzip.open(s["barcodes"], "rt") as f:
            bcs = [ln.strip() for ln in f]
        mat = sio.mmread(s["matrix"]).T.tocsr()
        if mat.shape[1] != len(ref_genes):
            cols_map = {e: i for i, e in enumerate(ens)}
            order_c = [cols_map.get(e, -1) for e in ref_ens]
            mat = mat[:, [c for c in order_c if c >= 0]]

        bcr_bcs, dom_bcs = set(), set()
        if s["bcr"] is not None and s["bcr"].exists():
            dfb = pd.read_csv(s["bcr"], usecols=["barcode", "is_cell", "productive", "raw_clonotype_id"])
            dfb = dfb[dfb["is_cell"].astype(str).str.lower().isin(["true", "1"]) & dfb["productive"].astype(str).str.lower().isin(["true", "1"])]
            bcr_bcs = set(dfb["barcode"].astype(str))
            if len(dfb) > 0:
                vc = dfb.drop_duplicates("barcode")["raw_clonotype_id"].value_counts()
                top_clones = set(vc.head(2).index.tolist())
                dom_bcs = set(dfb.loc[dfb["raw_clonotype_id"].isin(top_clones), "barcode"].astype(str))

        tot_umi = np.asarray(mat.sum(axis=1)).ravel().astype(np.float32)
        n_genes = np.asarray((mat > 0).sum(axis=1)).ravel().astype(np.int32)
        mt_umi = np.asarray(mat[:, mt_mask].sum(axis=1)).ravel().astype(np.float32)
        pct_mt = 100.0 * mt_umi / np.maximum(tot_umi, 1.0)
        b_cnt = np.asarray(mat[:, b_idx].sum(axis=1)).ravel()
        nonb_cnt = np.asarray(mat[:, nonb_idx].sum(axis=1)).ravel()
        has_bcr = np.array([bc in bcr_bcs for bc in bcs], dtype=bool)
        is_dom_clone = np.array([bc in dom_bcs for bc in bcs], dtype=bool)

        is_cll = (tot_umi >= 500) & (n_genes >= 250) & (pct_mt <= 20.0) & ((b_cnt >= 1) | has_bcr) & (nonb_cnt == 0)
        cll_ix = np.where(is_cll)[0]
        n_raw, n_cll = len(bcs), len(cll_ix)
        if n_cll < 15:
            is_cll_rel = (tot_umi >= 500) & (n_genes >= 250) & (pct_mt <= 20.0) & (nonb_cnt == 0)
            cll_ix = np.where(is_cll_rel)[0]
            n_cll = len(cll_ix)

        pick = np.sort(rng.choice(cll_ix, size=min(max_cells_per_sample, n_cll), replace=False)) if n_cll > 0 else np.array([], dtype=int)
        X_rows.append(mat[pick])
        qc_rows.append({
            "gsm": s["gsm"], "patient_id": s["patient_id"], "group": s["group"], "timepoint": s["timepoint"],
            "n_raw_cells": n_raw, "n_purified_cll": n_cll, "n_sampled": len(pick),
            "cll_purity_frac": float(n_cll / max(n_raw, 1)),
            "frac_dom_bcr_clone": float(is_dom_clone[pick].mean()) if len(pick) else 0.0,
            "med_umi": float(np.median(tot_umi[pick])) if len(pick) else 0.0,
            "med_genes": float(np.median(n_genes[pick])) if len(pick) else 0.0,
        })
        print(f"  {s['patient_id']:5s} ({s['group']}) {s['timepoint']:10s} | raw={n_raw:5d} -> pure_CLL={n_cll:5d} ({100*n_cll/max(n_raw,1):4.1f}%) "
              f"| sampled={len(pick):3d} | domBCR={100*qc_rows[-1]['frac_dom_bcr_clone']:4.1f}% | medUMI={qc_rows[-1]['med_umi']:.0f}", flush=True)
        for ci in pick:
            meta_rows.append({
                "cell_id": f"{s['gsm']}_{bcs[ci]}", "gsm": s["gsm"], "patient_id": s["patient_id"],
                "pt_num": s["pt_num"], "group": s["group"], "timepoint": s["timepoint"], "tp_ord": s["tp_ord"],
                "total_counts": float(tot_umi[ci]), "n_genes": int(n_genes[ci]), "pct_mt": float(pct_mt[ci]),
                "has_bcr": bool(has_bcr[ci]), "is_dom_clone": bool(is_dom_clone[ci]),
            })

    X_cnt = sp.vstack(X_rows).tocsr()
    meta = pd.DataFrame(meta_rows)
    pd.DataFrame(qc_rows).to_csv(OUT_TAB / "rev_gse311112_sample_qc_summary.tsv", sep="\t", index=False)
    meta.to_csv(cache_meta, sep="\t", index=False)
    np.savez_compressed(cache_h5, data=X_cnt.data, indices=X_cnt.indices, indptr=X_cnt.indptr, shape=X_cnt.shape, genes=ref_genes, ens_ids=ref_ens)
    print(f"Total purified GSE311112 CLL cells cached: {len(meta)} across {meta['patient_id'].nunique()} patients & {meta['gsm'].nunique()} samples!", flush=True)
    return X_cnt, ref_genes, ref_ens, meta


def main():
    t0 = time.time()
    print(f"=== Genome Biology Revision: GSE311112 12-Patient Longitudinal CLL Validation (Device: {DEVICE}) ===", flush=True)
    gf21 = import_mod("gf21", PROJECT_ROOT / "scripts" / "21_phase2_geneformer_v2_deconfounded_lora.py")
    m20 = import_mod("m20", PROJECT_ROOT / "scripts" / "20_standardize_cll_phase2_anchors.py")
    m23 = import_mod("m23", PROJECT_ROOT / "scripts" / "23_phase2_conditional_deconf_upgrade.py")
    m30 = import_mod("m30", PROJECT_ROOT / "scripts" / "30_prepare_phase3_paired_modalities.py")
    m31 = import_mod("m31", PROJECT_ROOT / "scripts" / "31_phase3_crossmodal_clip_alignment.py")
    m40 = import_mod("m40", PROJECT_ROOT / "scripts" / "40_phase4_cll_prognosis_and_multicohort_dlbcl.py")
    m63 = import_mod("m63", PROJECT_ROOT / "scripts" / "63_gb_p0p1_unified_ablation_and_stats.py")
    m69 = import_mod("m69", PROJECT_ROOT / "scripts" / "69_gb_nested_layer_selection_and_pareto_audit.py")
    gsu = import_mod("gsu", PROJECT_ROOT / "scripts" / "gb_stats_utils.py")

    samples = discover_35_samples()
    print(f"Discovered {len(samples)} complete longitudinal GEX samples across {len({s['patient_id'] for s in samples})} patients!", flush=True)
    X_cnt, genes, ens_ids, meta = load_and_purify_cll_cells(samples, max_cells_per_sample=250, seed=42)

    emb_cache = CACHE_DIR / "gse311112_model_scores_cache.npz"
    if emb_cache.exists():
        print(f"Loading cached GSE311112 model scores from {emb_cache}...", flush=True)
        ec = np.load(emb_cache, allow_pickle=True)
        emb_p2 = ec["emb_p2"]
        z_p2 = ec["z_p2"]
        bcr_p2 = ec["bcr_p2"]
        br_p2 = ec["br_p2"]
        bcr_fix256 = ec["bcr_fix256"]
        bcr_nodeconf = ec["bcr_nodeconf"]
        seq_lens = ec["seq_lens"]
    else:
        gf_dicts = gf21.load_geneformer_dicts()
        tok_dict, med_dict, name2ens, ens_map = gf_dicts
        map_g = gf21.resolve_ensembl_ids(genes.tolist(), ens_ids.tolist(), tok_dict, med_dict, name2ens, ens_map)
        print(f"Mapped {len(map_g)} / {len(genes)} GSE311112 genes to Geneformer-V2 vocabulary", flush=True)
        seqs_1024 = gf21.tokenize_rank_value(X_cnt, [x[0] for x in map_g], [x[1] for x in map_g], [x[2] for x in map_g], max_len=1024)
        seqs_256 = [s[:256] for s in seqs_1024]
        seq_lens = np.array([len(s) for s in seqs_1024], dtype=np.float32)

        p2_dir = PROJECT_ROOT / "checkpoints" / "phase2_cll_lora" / "geneformer_v2_cond_deconf"
        base_gf = BertModel.from_pretrained(str(gf21.GF_DIR), output_hidden_states=True)
        gf_p2 = PeftModel.from_pretrained(base_gf, str(p2_dir / "lora_adapter")).merge_and_unload().to(device=DEVICE, dtype=torch.bfloat16)
        gf_p2.eval()
        h_sd = torch.load(p2_dir / "task_heads.pt", map_location=DEVICE, weights_only=False)
        proj = nn.Sequential(nn.LayerNorm(768), nn.Dropout(0.15), nn.Linear(768, 128), nn.GELU(), nn.LayerNorm(128)).to(DEVICE)
        bcr_h = nn.Linear(128, 1).to(DEVICE)
        br_h = nn.Linear(128, 2).to(DEVICE)
        proj.load_state_dict(h_sd["proj"]); bcr_h.load_state_dict(h_sd["bcr_head"]); br_h.load_state_dict(h_sd["branch_head"])
        proj.eval(); bcr_h.eval(); br_h.eval()

        print("Running Phase 2 CondDeconf GF-V2 zero-shot inference on all 12 patients (1024 & FixedLen-256)...", flush=True)
        emb_p2, z_p2, bcr_p2, br_p2 = m30.extract_gf_embeddings(gf_p2, (proj, bcr_h, br_h), seqs_1024, batch_size=24)
        _, _, bcr_fix256, _ = m30.extract_gf_embeddings(gf_p2, (proj, bcr_h, br_h), seqs_256, batch_size=48)
        del gf_p2, base_gf; torch.cuda.empty_cache()

        print("Training True NoDeconf LoRA (180 steps, zero GSE311112) for 12-patient Pareto stability comparison...", flush=True)
        ds_cll = gf21.load_all_cll_datasets(tok_dict, med_dict, name2ens, ens_map, max_len=1024)
        pool5 = gf21.build_training_pool(ds_cll, ["GSE21029", "GSE39411", "GSE130385", "GSE52774", "GSE111014_sc"])
        mdl_nd = gf21.DeconfoundedGeneformerLoRA(gf21.GF_DIR, n_domains=pool5["n_domains"]).to(DEVICE)
        mdl_nd, _ = m63.train_generic_model(mdl_nd, gf21, m23, pool5, n_steps=180, batch_size=12, lr=3e-4, seed=42, use_deconf=False, tag="NoDeconf_12pt")
        bcr_nodeconf, _ = m63.predict_generic(mdl_nd, gf21, seqs_1024, batch_size=24)
        del mdl_nd; torch.cuda.empty_cache()

        np.savez_compressed(emb_cache, emb_p2=emb_p2, z_p2=z_p2, bcr_p2=bcr_p2, br_p2=br_p2, bcr_fix256=bcr_fix256, bcr_nodeconf=bcr_nodeconf, seq_lens=seq_lens)
        print(f"Saved GSE311112 score cache -> {emb_cache}", flush=True)

    meta["seq_len"] = seq_lens

    # Phase 3 Frozen Bulk CCLE Heme155 RPPA CLIP Zero-Shot Inference
    ck = torch.load(CKPT_CLIP / "ccle_heme_rppa_phospho_clip_gf_p2.pt", map_location="cpu", weights_only=False)
    h_names = np.asarray(ck["sig_names"], dtype=str)
    sc_x_mu = np.asarray(ck["sc_x_mean"], dtype=np.float32)
    sc_x_sd = np.maximum(np.asarray(ck["sc_x_scale"], dtype=np.float32), 1e-6)
    sc_y_mu = np.asarray(ck["sc_y_mean"], dtype=np.float32)
    sc_y_sd = np.asarray(ck["sc_y_scale"], dtype=np.float32)
    clip_mdl = m31.CrossModalCLIPTower(ck["d_rna"], ck["d_sig"], hidden_dim=128, clip_dim=64).to(DEVICE)
    clip_mdl.load_state_dict(ck["state_dict"])
    clip_mdl.eval()

    X_cat = np.hstack([emb_p2, z_p2]).astype(np.float32)
    Xs = np.clip((X_cat - sc_x_mu) / sc_x_sd, -8.0, 8.0).astype(np.float32)
    yh_list = []
    with torch.no_grad():
        for s0 in range(0, len(Xs), 512):
            _, yh = clip_mdl.forward_rna(torch.from_numpy(Xs[s0:s0 + 512]).to(DEVICE))
            yh_list.append(yh.cpu().numpy())
    yh_clip = np.vstack(yh_list) * sc_y_sd + sc_y_mu

    val4_cols = ["Akt_pS473", "Akt_pT308", "p70S6K_pT389", "S6_pS235_S236"]
    core5_cols = val4_cols + ["NF-kB-p65_pS536_Caution"]

    def mk_ax(mat, names, cols):
        ix = [int(np.where(names == c)[0][0]) for c in cols]
        sub = mat[:, ix]
        return ((sub - sub.mean(0)) / (sub.std(0) + 1e-6)).mean(1)

    clip_val4 = mk_ax(yh_clip, h_names, val4_cols)
    clip_core5 = mk_ax(yh_clip, h_names, core5_cols)
    clip_nfkb = yh_clip[:, int(np.where(h_names == "NF-kB-p65_pS536_Caution")[0][0])]

    # Deduplicate genes & log1p-CP10k normalize sparse matrix for Traditional & Fair 5-Anchor ElasticNet
    _, uniq_ix = np.unique(genes, return_index=True)
    uniq_ix = np.sort(uniq_ix)
    genes_u = genes[uniq_ix]
    X_u = X_cnt[:, uniq_ix].astype(np.float32)
    lib_sz = np.maximum(np.asarray(X_u.sum(axis=1)).ravel(), 1.0)
    X_norm = sp.diags(10000.0 / lib_sz) @ X_u
    X_norm.data = np.log1p(X_norm.data)

    progeny_w = m40.load_progeny_nfkb()
    collectri_w = m40.load_collectri_nfkb()
    g2i = {g: i for i, g in enumerate(genes_u)}

    def fast_trad_sparse(X_sp):
        def z_mean(glist):
            ix = [g2i[g] for g in glist if g in g2i]
            M = X_sp[:, ix].toarray()
            mu, sd = M.mean(0), M.std(0)
            Mz = np.where(sd > 1e-6, (M - mu) / np.where(sd > 1e-6, sd, 1.0), 0.0)
            return Mz.mean(axis=1)

        def z_wsum(wdict):
            ix, wt = [], []
            for g, v in wdict.items():
                if g in g2i:
                    ix.append(g2i[g]); wt.append(v)
            M = X_sp[:, ix].toarray()
            mu, sd = M.mean(0), M.std(0)
            Mz = np.where(sd > 1e-6, (M - mu) / np.where(sd > 1e-6, sd, 1.0), 0.0)
            wt = np.asarray(wt, dtype=np.float64)
            return (Mz @ wt) / (np.abs(wt).sum() + 1e-6)

        return {
            "KEGG_BCR_Mean": z_mean(m40.KEGG_BCR_GENES),
            "BCR_Effector32_Mean": z_mean(m40.BCR_EFFECTORS_32),
            "PROGENy_NFkB": z_wsum(progeny_w),
            "CollecTRI_NFkB": z_wsum(collectri_w),
        }

    trad = fast_trad_sparse(X_norm)

    print("Scoring Fair 5-Anchor ElasticNet on all 12 GSE311112 patients...", flush=True)
    ad21_genes = set(ad.read_h5ad(PROJECT_ROOT / "data" / "processed" / "GSE21029_cll_ln_bm_pb.h5ad").var_names.astype(str))
    keep_g = [g for g in genes_u if g in ad21_genes]
    keep_ix = [g2i[g] for g in keep_g]
    X_en_dense = X_norm[:, keep_ix].toarray().astype(np.float32)
    _, _, en_ext, l1_ext, _, _ = m63.build_5anchor_gene_space_data(m20, {"GSE311112": {"genes": keep_g, "X_log": X_en_dense}})
    en_score = en_ext["GSE311112"]

    scores = {
        "Signaling_scFM_CondDeconf": bcr_p2,
        "Signaling_scFM_BTK_NFkB": br_p2[:, 0],
        "Signaling_scFM_PI3K_AKT": br_p2[:, 1],
        "Signaling_scFM_FixedLen256": bcr_fix256,
        "Ablation_NoDeconf_LoRA": bcr_nodeconf,
        "Phase3_CLIP_Val4_Phospho": clip_val4,
        "Phase3_CLIP_Core5_Phospho": clip_core5,
        "Phase3_CLIP_NFkB_pS536": clip_nfkb,
        "Fair_5Anchor_ElasticNet": en_score,
        "PROGENy_NFkB": trad["PROGENy_NFkB"],
        "KEGG_BCR_Mean": trad["KEGG_BCR_Mean"],
        "BCR_Effector32_Mean": trad["BCR_Effector32_Mean"],
    }
    for k, v in scores.items():
        meta[k] = np.asarray(v, dtype=np.float64)

    btk_zu = resid_umi(br_p2[:, 0], meta["total_counts"].values)
    pi3k_zu = resid_umi(br_p2[:, 1], meta["total_counts"].values)
    btk_z = (btk_zu - btk_zu.mean()) / (btk_zu.std() + 1e-8)
    pi3k_z = (pi3k_zu - pi3k_zu.mean()) / (pi3k_zu.std() + 1e-8)
    meta["quad_dual_active"] = ((btk_z > 0) & (pi3k_z > 0)).astype(float)
    meta["quad_pi3k_bypass"] = ((btk_z <= 0) & (pi3k_z > 0)).astype(float)
    meta["quad_btk_only"] = ((btk_z > 0) & (pi3k_z <= 0)).astype(float)
    meta["quad_quiescent"] = ((btk_z <= 0) & (pi3k_z <= 0)).astype(float)

    agg_cols = {c: "mean" for c in list(scores.keys()) + ["total_counts", "seq_len", "quad_dual_active", "quad_pi3k_bypass", "quad_btk_only", "quad_quiescent"]}
    agg_cols["cell_id"] = "count"
    pt_traj = meta.groupby(["patient_id", "pt_num", "group", "timepoint", "tp_ord"], as_index=False).agg(agg_cols).rename(columns={"cell_id": "n_cells"})
    front_cols = ["patient_id", "pt_num", "group", "timepoint", "tp_ord", "n_cells"]
    pt_traj = pt_traj[front_cols + [c for c in pt_traj.columns if c not in front_cols]].sort_values(["pt_num", "tp_ord"])
    pt_traj.to_csv(OUT_TAB / "rev_gse311112_sample_qc_and_patient_trajectories.tsv", sep="\t", index=False)

    # Multi-Patient Benchmarks & 35-Sample Confounding Pareto
    m_ibs_sup = (meta["group"] == "IBS") & meta["timepoint"].isin(["baseline", "3yrs", "5yrs"])
    y_ibs_sup = (meta.loc[m_ibs_sup, "timepoint"] == "baseline").astype(int).values
    u_ibs_sup = meta.loc[m_ibs_sup, "total_counts"].values
    l_ibs_sup = meta.loc[m_ibs_sup, "seq_len"].values
    p_ibs_sup = meta.loc[m_ibs_sup, "patient_id"].values

    m_rel_rem = ((meta["group"] == "IBR") & (meta["timepoint"] == "relapse")) | ((meta["group"] == "IBS") & meta["timepoint"].isin(["3yrs", "5yrs"]))
    y_rel_rem = (meta.loc[m_rel_rem, "group"] == "IBR").astype(int).values
    u_rel_rem = meta.loc[m_rel_rem, "total_counts"].values
    l_rel_rem = meta.loc[m_rel_rem, "seq_len"].values

    m_ibr_reb = (meta["group"] == "IBR") & meta["timepoint"].isin(["btk_clone", "relapse"])
    y_ibr_reb = (meta.loc[m_ibr_reb, "timepoint"] == "relapse").astype(int).values
    u_ibr_reb = meta.loc[m_ibr_reb, "total_counts"].values
    p_ibr_reb = meta.loc[m_ibr_reb, "patient_id"].values

    ref_ibs_raw = meta.loc[m_ibs_sup, "Signaling_scFM_CondDeconf"].values
    ref_ibs_umi = resid_umi(ref_ibs_raw, u_ibs_sup)
    ref_rr_raw = meta.loc[m_rel_rem, "Signaling_scFM_CondDeconf"].values
    ref_rr_umi = resid_umi(ref_rr_raw, u_rel_rem)

    bench_rows = []
    for mname in scores.keys():
        sc = meta[mname].values
        sc_a = sc[m_ibs_sup.values]
        sc_au = resid_umi(sc_a, u_ibs_sup)
        au_a_raw = float(roc_auc_score(y_ibs_sup, sc_a))
        au_a_umi = float(roc_auc_score(y_ibs_sup, sc_au))
        au_a_mat, n_mat_a, _ = m69.matched_pair_auroc(y_ibs_sup, sc_a, np.log1p(u_ibs_sup), l_ibs_sup, tol_umi=0.12, tol_len=30)

        pt_aucs_raw, pt_aucs_umi = [], []
        for pt in sorted(np.unique(p_ibs_sup)):
            mp = (p_ibs_sup == pt)
            if y_ibs_sup[mp].sum() >= 5 and (1 - y_ibs_sup[mp]).sum() >= 5:
                pt_aucs_raw.append(float(roc_auc_score(y_ibs_sup[mp], sc_a[mp])))
                pt_aucs_umi.append(float(roc_auc_score(y_ibs_sup[mp], resid_umi(sc_a[mp], u_ibs_sup[mp]))))

        dl_a = gsu.delong_paired_test(y_ibs_sup, ref_ibs_umi, sc_au)["p_delong"] if mname != "Signaling_scFM_CondDeconf" else np.nan
        dl_a_raw = gsu.delong_paired_test(y_ibs_sup, ref_ibs_raw, sc_a)["p_delong"] if mname != "Signaling_scFM_CondDeconf" else np.nan

        sc_b = sc[m_rel_rem.values]
        sc_bu = resid_umi(sc_b, u_rel_rem)
        au_b_raw = float(roc_auc_score(y_rel_rem, sc_b))
        au_b_umi = float(roc_auc_score(y_rel_rem, sc_bu))
        au_b_mat, n_mat_b, _ = m69.matched_pair_auroc(y_rel_rem, sc_b, np.log1p(u_rel_rem), l_rel_rem, tol_umi=0.12, tol_len=30)
        dl_b = gsu.delong_paired_test(y_rel_rem, ref_rr_umi, sc_bu)["p_delong"] if mname != "Signaling_scFM_CondDeconf" else np.nan

        ibr_pt_meds = meta[(meta["group"] == "IBR") & (meta["timepoint"] == "relapse")].groupby("patient_id")[mname].mean().values
        ibs_pt_meds = meta[(meta["group"] == "IBS") & meta["timepoint"].isin(["3yrs", "5yrs"])].groupby("patient_id")[mname].mean().values
        pt_rr_auc = float(roc_auc_score(np.r_[np.ones(len(ibr_pt_meds)), np.zeros(len(ibs_pt_meds))], np.r_[ibr_pt_meds, ibs_pt_meds]))
        pt_rr_p = float(stats.mannwhitneyu(ibr_pt_meds, ibs_pt_meds, alternative="two-sided").pvalue)

        sc_c = sc[m_ibr_reb.values]
        au_c_raw = float(roc_auc_score(y_ibr_reb, sc_c))
        au_c_umi = float(roc_auc_score(y_ibr_reb, resid_umi(sc_c, u_ibr_reb)))
        pt_reb_ok, pt_reb_tot = 0, 0
        for pt in sorted(np.unique(p_ibr_reb)):
            mp = (p_ibr_reb == pt)
            if y_ibr_reb[mp].sum() >= 5 and (1 - y_ibr_reb[mp]).sum() >= 5:
                pt_reb_tot += 1
                if sc_c[mp & (y_ibr_reb == 1)].mean() > sc_c[mp & (y_ibr_reb == 0)].mean():
                    pt_reb_ok += 1

        ws_rhos, ws_dcors, ws_fp_aucs = [], [], []
        for gsm_id, grp in meta.groupby("gsm"):
            if len(grp) < 40:
                continue
            s_g = grp[mname].values
            u_g = grp["total_counts"].values
            ws_rhos.append(abs(float(stats.spearmanr(s_g, u_g).statistic)))
            ws_dcors.append(m69.distance_correlation_1d(s_g, np.log1p(u_g)))
            q25, q75 = np.percentile(u_g, [25, 75])
            me = (u_g <= q25) | (u_g >= q75)
            ws_fp_aucs.append(float(roc_auc_score((u_g[me] >= q75).astype(int), s_g[me])))

        bench_rows.append({
            "method": mname,
            "ibs_sup_raw_auroc": au_a_raw, "ibs_sup_umi_auroc": au_a_umi, "ibs_sup_matched_auroc": au_a_mat,
            "ibs_per_pt_raw_mean": float(np.mean(pt_aucs_raw)), "ibs_per_pt_raw_sd": float(np.std(pt_aucs_raw)),
            "ibs_per_pt_umi_mean": float(np.mean(pt_aucs_umi)), "ibs_per_pt_umi_min": float(np.min(pt_aucs_umi)),
            "ibs_delong_p_umi": dl_a, "ibs_delong_p_raw": dl_a_raw,
            "ibr_rel_vs_ibs_rem_raw_auroc": au_b_raw, "ibr_rel_vs_ibs_rem_umi_auroc": au_b_umi, "ibr_rel_vs_ibs_rem_matched_auroc": au_b_mat,
            "ibr_rel_vs_ibs_rem_pt_auroc_8v4": pt_rr_auc, "ibr_rel_vs_ibs_rem_pt_mwu_p": pt_rr_p,
            "ibr_rel_vs_ibs_rem_delong_p_umi": dl_b,
            "ibr_rel_vs_clone_raw_auroc": au_c_raw, "ibr_rel_vs_clone_umi_auroc": au_c_umi,
            "ibr_rel_vs_clone_pts_rebound": f"{pt_reb_ok}/{pt_reb_tot}",
            "mean_within_sample_abs_rho_umi": float(np.mean(ws_rhos)),
            "mean_within_sample_dCor_umi": float(np.mean(ws_dcors)),
            "mean_within_sample_high_vs_low_umi_fp_auroc": float(np.mean(ws_fp_aucs)),
            "mean_within_sample_fp_abs_dev": float(np.mean([abs(x - 0.5) for x in ws_fp_aucs])),
        })

    df_b = pd.DataFrame(bench_rows)
    df_b.to_csv(OUT_TAB / "rev_gse311112_multipatient_benchmarks_and_pareto.tsv", sep="\t", index=False)

    grp_sum = pt_traj.groupby(["group", "timepoint", "tp_ord"], as_index=False).agg(
        n_patients=("patient_id", "nunique"),
        total_cells=("n_cells", "sum"),
        bcr_mean=("Signaling_scFM_CondDeconf", "mean"),
        bcr_sd=("Signaling_scFM_CondDeconf", "std"),
        btk_mean=("Signaling_scFM_BTK_NFkB", "mean"),
        pi3k_mean=("Signaling_scFM_PI3K_AKT", "mean"),
        fix256_mean=("Signaling_scFM_FixedLen256", "mean"),
        clip_core5_mean=("Phase3_CLIP_Core5_Phospho", "mean"),
        en_mean=("Fair_5Anchor_ElasticNet", "mean"),
        frac_dual_active=("quad_dual_active", "mean"),
        frac_pi3k_bypass=("quad_pi3k_bypass", "mean"),
        frac_btk_only=("quad_btk_only", "mean"),
        frac_quiescent=("quad_quiescent", "mean"),
    )
    grp_sum = grp_sum.sort_values(["group", "tp_ord"]).reset_index(drop=True)
    grp_sum.to_csv(OUT_TAB / "rev_gse311112_ibr_vs_ibs_relapse_and_branches.tsv", sep="\t", index=False)

    print("\n=== TABLE 2: GSE311112 12-Patient Multi-Patient Benchmarks & 35-Sample Confounding Pareto ===", flush=True)
    cols_s = ["method", "ibs_sup_raw_auroc", "ibs_sup_umi_auroc", "ibs_sup_matched_auroc", "ibs_per_pt_umi_mean",
              "ibr_rel_vs_ibs_rem_raw_auroc", "ibr_rel_vs_ibs_rem_umi_auroc", "ibr_rel_vs_ibs_rem_pt_auroc_8v4",
              "mean_within_sample_abs_rho_umi", "mean_within_sample_dCor_umi", "mean_within_sample_high_vs_low_umi_fp_auroc"]
    print(df_b[cols_s].round(3).to_string(index=False), flush=True)
    print("\n=== TABLE 3: GSE311112 Longitudinal Group Trajectories (IBS n=4 vs IBR n=8) & Dual-Branch Quadrants ===", flush=True)
    print(grp_sum.round(3).to_string(index=False), flush=True)
    print(f"\nDONE GSE311112 12-patient validation in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
