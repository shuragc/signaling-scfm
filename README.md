# Signaling-scFM: From Signaling Biology to Transcriptomics

**Within-Stratum Decorrelated Single-Cell Foundation Model LoRA + Lineage-Matched Cross-Modal Contrastive Alignment (CLIP) for Mechanistic Pathway Inference in Hematologic Malignancies (CLL BCR & MPN JAK-STAT)**

---

## Overview

Conventional transcriptomic pathway scoring (`ORA`, `GSEA`, `ssGSEA`, `AUCell`, `PROGENy`, `DoRothEA`) breaks down systematically across hematologic malignancies due to three structural failure modes:
1. **Post-translational decoupling & membership dilution**: Constitutive signaling kinases and receptors (`BTK`, `SYK`, `LYN`, `PLCG2`, `JAK2`, `STAT5A/B`) are regulated primarily by phosphorylation rather than mRNA amplitude (`73.3%` of `KEGG_BCR` genes are flat or inverted in CLL lymph nodes; `KEGG_BCR` clinically inverts in `CLL-1100` OS, multivariable HR = `0.745`, `q = 0.0012`).
2. **Negative-feedback & cytokine cross-talk**: Negative-feedback inhibitors (`SOCS1/2/3`, `CISH`, `DUSP2/4`, `NFKBIA`) dominate transcriptional amplitude (`d = +1.00` under 5 clinical JAK inhibitors), while `20/25 (80%)` top positive weights in `PROGENy JAK-STAT` are Type-I IFN/STAT1 genes (`IFIT1`, `RSAD2`, `ISG15`), causing inversion on true *JAK2* V617F (`0.335`), *in vivo* rhEPO (`0.263`), and *BCR-ABL* CML (`0.386`).
3. **Single-cell technical & biological confounding**: Acute drug-induced transcriptional quiescence causes 3–4× collapses in UMI depth and detected gene length alongside cell-cycle, tumor-purity, and tissue-egress (`CXCR4/CD5`) shifts, inflating raw single-cell enrichment scores—even irrelevant negative controls (`PROGENy Androgen` raw `0.740` → UMI-residualized `0.521`).

**Signaling-scFM** resolves these failure modes across **26 public hematologic malignancy, perturbation, and multi-omics cohorts** on a single consumer GPU (**NVIDIA RTX 5090 24 GB, `bf16` + PyTorch SDPA**):
- **Phase 1 (Bias Audit & Zero-Shot scFM Probe)**: Quantitative three-class gene audit and zero-shot `Geneformer-V2-104M` / `scGPT_human` attention and pooling diagnostics (exposing `L12 [CLS]` cross-platform sequence-length collapse vs `L11 Mean` pooling).
- **Phase 2 (Within-Stratum Decorrelated LoRA)**: Multi-anchor LoRA adaptation penalizing within-stratum linear correlations against `log(1+UMI)`, `seq_len`, `G2M`, `S`, and `CXCR4/CD5` egress alongside Siamese length subsampling, GRL, dual-branch heads (`BTK/NF-κB` & `PI3K/AKT` in CLL; explicitly orthogonalized `STAT5` vs `STAT1` in MPN), inference-time `FixedLen-256` truncation, strict nested outer-holdout layer validation (`0% GSE21029` selection leakage), and multi-objective Pareto auditing (`Matched-Pair AUROC`, `dCor`, `RBF-HSIC`, quiescent depth FP).
- **Phase 3 (Patient- & Cohort-Isolated Cross-Modal CLIP)**: Narrow-bottleneck contrastive alignment (`InfoNCE + Cosine + Huber`) bridging frozen RNA embeddings to full-transcriptome CCLE hematologic RPPA phosphoproteomics (`n = 155`, 55 phospho-sites; explicitly tagging `_Caution` antibodies), primary CLL MS proteomics & *ex vivo* kinase drugs (`Meier-Abt 2021`, `n = 82/74`), and patient-isolated 4-fold LOPO ATAC-seq (`Rendeiro 2020`, `n = 220` metacells & `n = 11` independent patient-timepoints). Non-RNA towers are discarded at deployment.
- **Phase 4 (Translational, Single-Cell Phospho, & Multi-Patient Validation)**:
  - Unified `CLL-1100` (`n = 595`) full clinical-genomic multivariable Cox PH (`lifelines`, 6–7 covariates, `IGHV × Score` interaction LRT, Harrell `B = 1,000` optimism-corrected `ΔC`, multicenter stratification) + independent external German `Meier-Abt 2021` TTT replication (`n = 78`, `M-CLL n = 40`).
  - Direct single-cell RNA + 80 intracellular (phospho)protein validation (`GSE162461` QuRIE-seq, `7,447` BJAB B cells) quantifying both RNA→phospho tracking and the empirical sub-10-minute kinetic horizon.
  - Multi-patient longitudinal BTKi sensitivity and *BTK*-mutant resistance validation (`GSE311112`, 12 CLL patients, 35 samples, `6,247` clonal CLL cells) alongside purified blind CITE-seq (`GSE152469`, `3,000` CLL cells, `n = 1` exploratory) and strictly deduplicated independent bulk DLBCL (`GSE10846 + GSE31312`, `n = 801`, excluding overlapping `GSE11318`).
  - Length- and position-preserving in-place `<mask>` *in silico* perturbation (`B = 200` rank-matched null + unselected single-gene group MWU tests) and clean MPN JAK-STAT generalization (excluding two-channel log-ratio `GSE54644` from training).
- **Phase 5 (`signaling-scfm` Python Package)**: Path-independent, installable toolkit supporting CPU (`fp32`) and CUDA (`bf16` + SDPA) on `AnnData` or bulk `DataFrame` inputs, defaulting to clean MPN weights (`checkpoints/gb_rigor/mpn_clean_prod`) and length-preserving `mode="mask"` knockdown.

---

## Quick Start (`signaling_scfm`)

### Environment Variables (Path-Independent)
```bash
export SIGNALING_SCFM_GF_DIR=/path/to/Geneformer-V2-104M
export SIGNALING_SCFM_CKPT_DIR=/path/to/checkpoints         # optional; defaults to <repo>/checkpoints
export SIGNALING_SCFM_DATA_WAREHOUSE=/path/to/raw_cohorts   # only required for full re-training scripts 63/64
```

### Python API
```python
import anndata as ad
from signaling_scfm import SignalingInferenceEngine

eng = SignalingInferenceEngine(
    gf_base_dir=None,      # resolves SIGNALING_SCFM_GF_DIR if omitted
    checkpoint_root=None,  # resolves SIGNALING_SCFM_CKPT_DIR or <repo>/checkpoints
    device="auto",         # automatically uses CUDA bf16 + SDPA or CPU fp32
)

adata = ad.read_h5ad("data/processed/GSE152469_cll_btki_citeseq.h5ad")
adata = adata[adata.obs["is_cll_cell"]].copy()  # purify malignant CLL cells

# 1. Within-stratum decorrelated CLL BCR + Dual-Branch Scores
bcr_df = eng.score_bcr(adata)                    # bcr_score, btk_nfkb_branch, pi3k_akt_branch

# 2. Clean MPN Orthogonal STAT5 vs STAT1 Scores (trained without GSE54644)
js_df = eng.score_jakstat(adata)                 # stat5_axis, stat1_ifn_axis, stat5_minus_stat1

# 3. RNA-Only Zero-Shot Cross-Modal Phosphoproteomics & ATAC Chromatin Inference (Phase 3 CLIP)
phospho_df = eng.predict_phospho(adata, tower="heme155")  # 55 phospho-sites (Validated + _Caution) + 8 kinases
atac_df = eng.predict_atac(adata, group_col="timepoint_group")

# 4. Length- and Position-Preserving In-Place <mask> Perturbation (default mode="mask")
ko = eng.in_silico_knockdown(adata, ["BTK", "SYK", "NFKBIA", "CD69"], pathway="bcr", mode="mask")
```

### CLI Usage
```bash
python -m signaling_scfm --input cohort.h5ad --pathway bcr --phospho --output scored.tsv
```

### End-to-End Tests
```bash
python tests/test_signaling_scfm.py
```

---

## Reproducibility Index (Genome Biology Suite)

### Primary Rigor & Publication Pipeline (`results/gb_rigor/`)
| Module | Script | Primary Outputs | Publication Figures |
| :--- | :--- | :--- | :--- |
| **Shared Statistics** | `scripts/gb_stats_utils.py` | Exact Fast DeLong, BH-FDR, Bootstrap CI, Full-CCLE tokenizer | — |
| **CLL Zero-Leakage Audit (P0-1/2/3)** | `scripts/60_gb_p0_cll_zero_leakage.py` | `results/gb_rigor/tables/p0_cll_*` (`LOCO-1`, 4-fold LOPO ATAC `n=220 & n=11`, purified `GSE152469`) | `Fig4` |
| **Clean MPN JAK-STAT Suite (P0-1C/7)** | `scripts/61_gb_p0_mpn_clean_rerun.py` | `results/gb_rigor/tables/p0_mpn_clean_*` (3-seed, no `GSE54644`, full CCLE, `LOCO-A` CLIP) | `Fig7` |
| **Fixed-Length `<mask>` Perturbation (P0-4)** | `scripts/62_gb_p0_fixedlen_insilico_ko.py` | `results/gb_rigor/tables/p0_fixedlen_*` (`B=200` rank-matched + unselected single-gene MWU) | `Fig6A–B` |
| **Unified Ablations, Scratch & DLBCL (P0-5/6)** | `scripts/63_gb_p0p1_unified_ablation_and_stats.py` | `results/gb_rigor/tables/p0p1_unified_*`, `p1_dlbcl_*`, `p1_all_headline_*` | `Fig3`, `Fig5C` |
| **CLL-1100 Multivariable Cox + FDR (P1-1)** | `scripts/64_gb_p1_multivariable_cox_and_fdr.py` | `results/gb_rigor/tables/p1_cll1100_*` (`lifelines`, unified `n=595`, 6–7 covariates) | `Fig5A–B` |
| **Publication Figure Generator (Figs 1–4, 7)** | `scripts/65_gb_plot_7_publication_figures.py` | `results/gb_rigor/figures/Fig{1,2,3,4,7}_*.{png,pdf}` (`--figs 1 3` supported) | `Fig1`–`Fig4`, `Fig7` |
| **Direct Single-Cell Phospho (`GSE162461` QuRIE-seq)** | `scripts/66_gb_qurieseq_phospho_validation.py` | `results/gb_rigor/tables/rev_qurieseq_*` (`7,447` cells, 80 Abs, 15 matched sites) | `Fig8A–B` |
| **M-CLL Interaction, Optimism & `Meier-Abt` Replication** | `scripts/67_gb_mcll_interaction_optimism_and_replication.py` | `results/gb_rigor/tables/rev_mcll_*` (`B=1,000` Harrell optimism, center split, TTT) | `Fig5A–B` |
| **Nested Layer Selection & Pareto `dCor`/`HSIC` Audit** | `scripts/69_gb_nested_layer_selection_and_pareto_audit.py` | `results/gb_rigor/tables/rev_item3_*`, `rev_item4_*` (`--part-a-only` / `--part-b-only`) | `Fig6C–D` |
| **12-Patient Longitudinal BTKi (`GSE311112`)** | `scripts/70_gb_gse311112_12patient_btki_validation.py` | `results/gb_rigor/tables/rev_gse311112_*` (`12` pts, `35` samples, `6,247` CLL cells) | `Fig8C–D` |
| **Revision Figure Generator (Figs 5, 6, 8)** | `scripts/71_gb_update_revision_figures.py` | `results/gb_rigor/figures/Fig{5,6,8}_*.{png,pdf}` (300 DPI PNG + vector PDF) | `Fig5`, `Fig6`, `Fig8` |

### Reproducing Publication Figures Directly (No Raw Data Required)
All verified summary tables (`results/gb_rigor/tables/` plus the 12 Phase 1–4 plotting-input summary tables) are bundled in this repository so that all 8 publication figures (`Fig1`–`Fig8`, 300 DPI PNG + vector PDF) can be regenerated directly:
```bash
python scripts/65_gb_plot_7_publication_figures.py --figs 1 2 3 4 7
python scripts/71_gb_update_revision_figures.py
```

### Shared Core / Phase 0–4 Modules
- **Publication Figures (300 DPI PNG + Vector PDF)**: `results/gb_rigor/figures/Fig1` through `Fig8`.
- **Shared Core / Phase 0–4 Data Prep & Architecture Modules**: `scripts/00..53` provide data standardization, tokenization, baseline benchmarking, and model architecture definitions imported by `scripts/60..70`. All primary manuscript statistics come strictly from `results/gb_rigor/tables/`.

---

## Installation & Pretrained Checkpoints

### 1. Install `signaling-scfm`
```bash
pip install -e .
```
For GPU acceleration (PyTorch CUDA `bf16` + native SDPA), install PyTorch matching your CUDA toolkit first (see `scripts/setup_wsl_rtx5090_env.sh` for the reference RTX 5090 / CUDA 12.8 setup).

### 2. Download Base scFM Pretrained Weights
Download `Geneformer-V2-104M` (`ctheodoris/Geneformer`) and optionally `scGPT_human` (`bowang-lab/scGPT`) via `scripts/05_download_scfm_weights.sh` (see `models/README.md`) and point `SIGNALING_SCFM_GF_DIR` (and optionally `SIGNALING_SCFM_SCGPT_DIR`) to the downloaded directories.

### 3. Download Signaling-scFM LoRA & CLIP Checkpoints
Trained production LoRA adapters (`geneformer_v2_cond_deconf`, `scgpt_human_cond_deconf`, `mpn_clean_prod`, `mpn_clean_loco_a`, `gf_v2_loco1_bulk_only`) and cross-modal CLIP projection checkpoints (`phase3_clip/*.pt`) are distributed via **GitHub Releases** ([v0.1.0](https://github.com/shuragc/signaling-scfm/releases/tag/v0.1.0), `signaling_scfm_checkpoints_v0.1.0.zip`) rather than Git history. Extract the archive into the repository root so that `checkpoints/` sits alongside `signaling_scfm/`:
```bash
unzip signaling_scfm_checkpoints_v0.1.0.zip -d .
```

### 4. Optional Path Configuration Template
Copy `configs/paths.example.yaml` to `configs/paths.yaml` (gitignored) or configure `SIGNALING_SCFM_GF_DIR`, `SIGNALING_SCFM_CKPT_DIR`, and `SIGNALING_SCFM_DATA_WAREHOUSE` via environment variables.

---

## Archive, License & Contact

- **Zenodo Archive (`v0.1.0`)**: [10.5281/zenodo.25045065](https://doi.org/10.5281/zenodo.25045065) (Concept DOI: [10.5281/zenodo.25045064](https://doi.org/10.5281/zenodo.25045064))
- **Authors**: Chao Guo<sup>*</sup> (ORCID: [0000-0003-3729-4594](https://orcid.org/0000-0003-3729-4594)), Ya-yue Gao, and Zhen-ling Li — Department of Hematology, China-Japan Friendship Hospital
- **Correspondence**: Chao Guo (`guochao@cjfh.org.cn`)
- **Funding**: Not applicable.
- **Competing Interests**: No conflict of interest was reported.
- **License**: Released under the [MIT License](LICENSE).

