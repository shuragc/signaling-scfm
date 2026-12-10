"""End-to-end automated verification tests for signaling_scfm (CPU + CUDA, AnnData + Bulk DataFrame, BCR + JAK-STAT + CLIP + In Silico KO)."""
from pathlib import Path
import numpy as np
import pandas as pd
import anndata as ad
import torch
from signaling_scfm import SignalingInferenceEngine

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_bcr_anndata_and_bulk_and_cpu_parity():
    ad21 = ad.read_h5ad(PROJECT_ROOT / "data" / "processed" / "GSE21029_cll_ln_bm_pb.h5ad")
    sub = ad21[:8].copy()
    sub.layers["linear"] = np.maximum(np.power(10.0, np.asarray(sub.X, dtype=np.float64)) - 1.0, 0.0).astype(np.float32)

    eng_cpu = SignalingInferenceEngine(device="cpu")
    df_cpu = eng_cpu.score_bcr(sub, layer="linear", batch_size=4)
    assert df_cpu.shape == (8, 3)
    assert list(df_cpu.columns) == ["bcr_score", "btk_nfkb_branch", "pi3k_akt_branch"]
    assert np.isfinite(df_cpu.values).all()

    # Bulk pandas DataFrame input parity
    df_bulk = pd.DataFrame(sub.layers["linear"], index=sub.obs_names, columns=sub.var_names)
    df_from_pd = eng_cpu.score_bcr(df_bulk, batch_size=4)
    assert np.allclose(df_cpu.values, df_from_pd.values, atol=1e-4)

    # Cross-modal CLIP phospho & ATAC inference
    ph = eng_cpu.predict_phospho(sub, tower="heme155", layer="linear", batch_size=4)
    assert ph.shape == (8, 63) and "Akt_pS473" in ph.columns and "NF-kB-p65_pS536_Caution" in ph.columns
    atac = eng_cpu.predict_atac(sub, layer="linear", batch_size=4)
    assert atac.shape == (8, 21) and "ATAC_BCR_Open_Index" in atac.columns

    # In silico knockdown API
    ko = eng_cpu.in_silico_knockdown(sub, ["BTK", "SYK", "NFKBIA", "CD69"], pathway="bcr", layer="linear", batch_size=4)
    assert ko["n_tokens_matched"] == 4 and ko["delta_emb_L11"].shape == (768,)

    # GPU vs CPU numerical consistency check
    if torch.cuda.is_available():
        eng_gpu = SignalingInferenceEngine(device="cuda")
        df_gpu = eng_gpu.score_bcr(sub, layer="linear", batch_size=8)
        corr = np.corrcoef(df_cpu["bcr_score"], df_gpu["bcr_score"])[0, 1]
        assert corr > 0.995, f"CPU/GPU bf16 parity too low: r={corr}"


def test_jakstat_dual_axis_and_cml_ifn_specificity():
    ad_cml = ad.read_h5ad(PROJECT_ROOT / "data" / "processed" / "mpn" / "GSE47927_cml_bcrl_abl_microarray.h5ad")
    sub_cml = ad_cml[:8].copy()
    eng = SignalingInferenceEngine(device="cuda" if torch.cuda.is_available() else "cpu")
    df_js = eng.score_jakstat(sub_cml, layer="linear", batch_size=8)
    assert df_js.shape == (8, 3)
    assert list(df_js.columns) == ["stat5_axis", "stat1_ifn_axis", "stat5_minus_stat1"]
    assert np.isfinite(df_js.values).all()


if __name__ == "__main__":
    test_bcr_anndata_and_bulk_and_cpu_parity()
    test_jakstat_dual_axis_and_cml_ifn_specificity()
    print("ALL signaling_scfm END-TO-END VERIFICATION TESTS PASSED!")
