"""
Statistical Rigor Utilities for Genome Biology Submission:
  1. Exact Fast DeLong test (Sun & Xu 2014) for paired AUROC comparison + 95% CI
  2. Paired Bootstrap 95% CI & two-sided p-value (AUROC, Pearson r, Spearman rho, C-index)
  3. Steiger's Z-test for dependent overlapping Pearson correlations
  4. Benjamini-Hochberg FDR correction
  5. Full-transcriptome CCLE Geneformer-V2 tokenization cache (prevents HVG-truncated tokenization!)
"""
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.stats as stats
from sklearn.metrics import roc_auc_score


def _compute_midrank(x):
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n, dtype=np.float64)
    i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1.0
        i = k
    t2 = np.empty(n, dtype=np.float64)
    t2[j] = t
    return t2


def fast_delong(preds_sorted_transposed, label_1_count):
    """Exact Sun & Xu (2014) Fast DeLong AUC and covariance matrix."""
    m = int(label_1_count)
    n = preds_sorted_transposed.shape[1] - m
    pos_ex = preds_sorted_transposed[:, :m]
    neg_ex = preds_sorted_transposed[:, m:]
    k = preds_sorted_transposed.shape[0]

    tx = np.empty([k, m], dtype=np.float64)
    ty = np.empty([k, n], dtype=np.float64)
    tz = np.empty([k, m + n], dtype=np.float64)
    for r in range(k):
        tx[r, :] = _compute_midrank(pos_ex[r, :])
        ty[r, :] = _compute_midrank(neg_ex[r, :])
        tz[r, :] = _compute_midrank(preds_sorted_transposed[r, :])

    aucs = (tz[:, :m].sum(axis=1) - m * (m + 1.0) / 2.0) / (m * n)
    v01 = (tz[:, :m] - tx[:, :]) / n
    v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m
    sx = np.cov(v01) if k > 1 else np.array([[np.var(v01, ddof=1)]])
    sy = np.cov(v10) if k > 1 else np.array([[np.var(v10, ddof=1)]])
    cov = sx / m + sy / n
    return aucs, cov


def delong_roc_ci(y_true, y_score, alpha=0.95):
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=np.float64)
    order = np.argsort(-y)
    y_ord = y[order]
    s_ord = s[order].reshape(1, -1)
    m = int(np.sum(y_ord == 1))
    aucs, cov = fast_delong(s_ord, m)
    auc = float(aucs[0])
    se = float(np.sqrt(max(cov[0, 0], 0.0)))
    z = stats.norm.ppf(0.5 + alpha / 2.0)
    return auc, max(0.0, auc - z * se), min(1.0, auc + z * se), se


def delong_paired_test(y_true, score_a, score_b):
    """Exact two-sided paired DeLong test: H0: AUC(score_a) == AUC(score_b)."""
    y = np.asarray(y_true, dtype=int)
    sa = np.asarray(score_a, dtype=np.float64)
    sb = np.asarray(score_b, dtype=np.float64)
    order = np.argsort(-y)
    y_ord = y[order]
    m = int(np.sum(y_ord == 1))
    preds = np.vstack([sa[order], sb[order]])
    aucs, cov = fast_delong(preds, m)
    diff = float(aucs[0] - aucs[1])
    var_diff = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    se_diff = float(np.sqrt(max(var_diff, 1e-12)))
    z = diff / se_diff if var_diff > 1e-12 else 0.0
    p = float(2.0 * stats.norm.sf(abs(z)))
    ci_lo = diff - 1.96 * se_diff
    ci_hi = diff + 1.96 * se_diff
    return {
        "auc_a": float(aucs[0]), "auc_b": float(aucs[1]),
        "diff": diff, "ci95_lo": float(ci_lo), "ci95_hi": float(ci_hi),
        "z": float(z), "p_delong": p,
    }


def bootstrap_corr_ci_and_paired_test(y, x_a, x_b=None, method="pearson", n_boot=2000, seed=42):
    """Bootstrap 95% CI for correlation, and optional paired difference test + Steiger's Z."""
    y = np.asarray(y, dtype=np.float64)
    xa = np.asarray(x_a, dtype=np.float64)
    ok = np.isfinite(y) & np.isfinite(xa)
    if x_b is not None:
        xb = np.asarray(x_b, dtype=np.float64)
        ok = ok & np.isfinite(xb)
        xb = xb[ok]
    y, xa = y[ok], xa[ok]
    fn = (lambda u, v: stats.pearsonr(u, v).statistic) if method == "pearson" else (lambda u, v: stats.spearmanr(u, v).statistic)
    r_a = float(fn(y, xa))
    rng = np.random.default_rng(seed)
    n = len(y)
    boot_a = np.empty(n_boot, dtype=np.float64)
    boot_diff = np.empty(n_boot, dtype=np.float64) if x_b is not None else None
    for b in range(n_boot):
        ix = rng.integers(0, n, size=n)
        ra_b = fn(y[ix], xa[ix])
        boot_a[b] = ra_b
        if x_b is not None:
            boot_diff[b] = ra_b - fn(y[ix], xb[ix])
    out = {
        "r_a": r_a,
        "ci95_lo": float(np.nanpercentile(boot_a, 2.5)),
        "ci95_hi": float(np.nanpercentile(boot_a, 97.5)),
    }
    if x_b is not None:
        r_b = float(fn(y, xb))
        diff = r_a - r_b
        # Two-sided bootstrap p-value around 0
        p_boot = float(2.0 * min(np.mean(boot_diff <= 0), np.mean(boot_diff >= 0)))
        p_boot = max(p_boot, 1.0 / (n_boot + 1))
        out.update({
            "r_b": r_b, "diff": diff,
            "diff_ci95_lo": float(np.nanpercentile(boot_diff, 2.5)),
            "diff_ci95_hi": float(np.nanpercentile(boot_diff, 97.5)),
            "p_boot": p_boot,
        })
        if method == "pearson" and n > 4:
            # Steiger's Z (Williams' t-test) for dependent overlapping correlations
            r12 = float(stats.pearsonr(xa, xb).statistic)
            det = 1.0 - r_a**2 - r_b**2 - r12**2 + 2.0 * r_a * r_b * r12
            r_bar = 0.5 * (r_a + r_b)
            denom = np.sqrt(max((2.0 * (n - 1) / (n - 3)) * det + (r_bar**2) * (1.0 - r12)**3, 1e-12))
            # Williams' t statistic
            t_num = (r_a - r_b) * np.sqrt((n - 1) * (1.0 + r12))
            t_den = np.sqrt(max(2.0 * ((n - 1) / (n - 3)) * det + (r_bar**2) * ((1.0 - r12)**3), 1e-12))
            t_val = t_num / t_den
            out["p_williams"] = float(2.0 * stats.t.sf(abs(t_val), df=n - 3))
    return out


def bh_fdr(pvals):
    """Exact Benjamini-Hochberg FDR q-values preserving NaNs."""
    p = np.asarray(pvals, dtype=np.float64)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not np.any(ok):
        return q
    pv = p[ok]
    m = len(pv)
    order = np.argsort(pv)
    ranked = pv[order]
    adj = ranked * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    out_ok = np.empty(m, dtype=np.float64)
    out_ok[order] = adj
    q[ok] = out_ok
    return q


def get_or_build_ccle_full_gf_seqs(project_root: Path, gf21, gf_dicts, max_len=1024):
    """Load or build full 57,820-gene CCLE Geneformer-V2 rank-value sequences aligned to ccle_rppa_paired.npz."""
    cache_p = project_root / "data" / "processed" / "phase3_crossmodal" / "ccle_full_gf_seqs.pkl"
    if cache_p.exists():
        with open(cache_p, "rb") as f:
            return pickle.load(f)
    rppa_dir = project_root / "data" / "non_sequencing" / "rppa_depmap"
    ccle = np.load(project_root / "data" / "processed" / "phase3_crossmodal" / "ccle_rppa_paired.npz", allow_pickle=True)
    paired_ids = ccle["cell_ids"].astype(str).tolist()
    rna_df = pd.read_csv(rppa_dir / "CCLE_RNAseq_rsem_genes_tpm_20180929.txt.gz", sep="\t")
    ens_ids = rna_df["gene_id"].astype(str).str.split(".").str[0].values
    tok_dict, med_dict, name2ens, ens_map = gf_dicts
    ens2sym = {}
    for sym, eid in name2ens.items():
        if eid not in ens2sym:
            ens2sym[eid] = sym
    syms = [ens2sym.get(e, e) for e in ens_ids]
    X_tpm = rna_df[paired_ids].values.T.astype(np.float32)
    map_gf = gf21.resolve_ensembl_ids(syms, ens_ids.tolist(), tok_dict, med_dict, name2ens, ens_map)
    seqs = gf21.tokenize_rank_value(X_tpm, [x[0] for x in map_gf], [x[1] for x in map_gf], [x[2] for x in map_gf], max_len=max_len)
    payload = {"cell_ids": paired_ids, "seqs": seqs, "n_mapped": len(map_gf)}
    with open(cache_p, "wb") as f:
        pickle.dump(payload, f)
    return payload
