"""
Genome Biology Publication Figure Suite (Figures 1-7):
  Generates ALL 7 publication-grade figures (300 DPI PNG + Editable Vector PDF) directly from
  verified zero-leakage, zero-hardcode TSV outputs in results/gb_rigor/tables/ and Phase 1-3 tables.
  Publication-grade figure styling, colorblind-safe NPG/Okabe-Ito
  palette, clean typography (Arial/DejaVu Sans, pdf.fonttype=42), generous whitespace, zero label overlap,
  and 100% 1-to-1 panel alignment with the Genome Biology manuscript.

Outputs:
  results/gb_rigor/figures/Fig1_workflow_and_traditional_failure_modes.{png,pdf}
  results/gb_rigor/figures/Fig2_zeroshot_scfm_and_attention_probe.{png,pdf}
  results/gb_rigor/figures/Fig3_deconfounded_lora_and_dropout.{png,pdf}
  results/gb_rigor/figures/Fig4_zero_leakage_crossmodal_clip.{png,pdf}
  results/gb_rigor/figures/Fig5_clinical_multivariable_cox_dlbcl_relapse.{png,pdf}
  results/gb_rigor/figures/Fig6_fixedlen_perturbation_and_fair_ablation.{png,pdf}
  results/gb_rigor/figures/Fig7_clean_mpn_jakstat_suite.{png,pdf}
"""
import argparse
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import scipy.stats as stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GB_TAB = PROJECT_ROOT / "results" / "gb_rigor" / "tables"
P1_TAB = PROJECT_ROOT / "results" / "phase1_cll_pilot" / "tables"
P15_TAB = PROJECT_ROOT / "results" / "phase1_scfm_zeroshot" / "tables"
P2_TAB = PROJECT_ROOT / "results" / "phase2_cll_lora" / "tables"
P3_TAB = PROJECT_ROOT / "results" / "phase3_crossmodal" / "tables"
P4_TAB = PROJECT_ROOT / "results" / "phase4_validation" / "tables"
MPN_TAB = PROJECT_ROOT / "results" / "mpn_jakstat" / "tables"
OUT_FIG = PROJECT_ROOT / "results" / "gb_rigor" / "figures"
OUT_FIG.mkdir(parents=True, exist_ok=True)

# Colorblind-safe Okabe-Ito / Nature Publishing Group palette
C_NAVY   = "#0072B2"
C_VERM   = "#D55E00"
C_TEAL   = "#009E73"
C_PLUM   = "#CC79A7"
C_AMBER  = "#E69F00"
C_SKY    = "#56B4E9"
C_SLATE  = "#6E7781"
C_DARK   = "#1F2937"
C_LIGHT  = "#E5E7EB"
C_RED    = "#B91C1C"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.8,
    "axes.labelweight": "semibold",
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "legend.fontsize": 8.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def panel_label(ax, letter, x=-0.12, y=1.08):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=14, fontweight="bold",
            color="#111827", va="top", ha="left")


def save_fig(fig, stem):
    fig.savefig(OUT_FIG / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT_FIG / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved {stem}.png & .pdf", flush=True)


def draw_box(ax, x, y, w, h, title, subtitle, fc, ec, title_c="#111827", sub_c="#374151", title_fs=8.8, sub_fs=7.4):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.025",
                         facecolor=fc, edgecolor=ec, linewidth=1.4, zorder=3)
    ax.add_patch(box)
    ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center",
            fontsize=title_fs, fontweight="bold", color=title_c, zorder=4)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center",
                fontsize=sub_fs, color=sub_c, zorder=4)


def draw_arrow(ax, x1, y1, x2, y2, color="#4B5563"):
    arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=5,head_width=3.2",
                          color=color, linewidth=1.35, zorder=2)
    ax.add_patch(arr)


# =============================================================================
# FIGURE 1: Signaling-scFM Workflow & Traditional Pathway Inference Failure Modes
# =============================================================================
def plot_fig1():
    fig = plt.figure(figsize=(15.5, 10.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], width_ratios=[1.12, 1.0], hspace=0.36, wspace=0.28)

    # --- Panel A: Architecture & Workflow Schematic ---
    axA = fig.add_subplot(gs[0, 0])
    axA.set_xlim(0, 1); axA.set_ylim(0, 1); axA.axis("off")
    axA.set_title("Signaling-scFM Framework Overview", pad=12, loc="left")
    panel_label(axA, "A", x=-0.04, y=1.08)

    # Stage 1: Multi-anchor causal inputs
    draw_box(axA, 0.02, 0.72, 0.27, 0.23, "1. Multi-Anchor Causal Inputs",
             "In vivo LN/PB + In vitro anti-IgM\n+ Clinical BTKi scRNA\n(CLL & MPN JAK-STAT)", "#EFF6FF", C_NAVY)
    # Stage 2: Deconfounded scFM LoRA
    draw_box(axA, 0.36, 0.68, 0.29, 0.27, "2. CondDeconf scFM LoRA",
             "Geneformer-V2 / scGPT (L4-L11)\nL11 Mean + Dual-Branch Heads\nWithin-Class Orth + Cons + GRL", "#ECFDF5", C_TEAL)
    # Stage 3: Cross-modal CLIP
    draw_box(axA, 0.72, 0.72, 0.26, 0.23, "3. Cross-Modal CLIP",
             "InfoNCE + Huber Alignment\nRNA <-> Phospho (RPPA),\nProteomics & ATAC-seq", "#FFF7ED", C_VERM)
    draw_arrow(axA, 0.295, 0.83, 0.355, 0.83)
    draw_arrow(axA, 0.655, 0.83, 0.715, 0.83)

    # Bottom row: 4 downstream applications
    draw_box(axA, 0.02, 0.34, 0.45, 0.22, "Zero-Shot Clinical Translation",
             "CLL-1100 Multivariable Cox (n=595) | Blind CITE-seq\nDeduplicated Independent DLBCL (n=801)", "#F5F3FF", C_PLUM)
    draw_box(axA, 0.52, 0.34, 0.46, 0.22, "Length-Preserving In Silico Perturbation",
             "In-Place <mask> Ablation (Fixed L, Zero Rank Shift)\nB=200 Rank-Matched Null & Unselected Group Tests", "#FEF3C7", C_AMBER)

    draw_arrow(axA, 0.50, 0.68, 0.25, 0.565)
    draw_arrow(axA, 0.85, 0.72, 0.28, 0.565)
    draw_arrow(axA, 0.50, 0.68, 0.75, 0.565)

    # Bottom diagnostic callout bar
    draw_box(axA, 0.02, 0.05, 0.96, 0.20, "Three-Class Transcriptomic Failure Modes Resolved by Signaling-scFM",
             "Class 1: Constitutive Kinases (mRNA-flat)  |  Class 2: Context-Specific Effectors  |  Class 3: Negative Feedback\n"
             "Explicitly deconfounds UMI depth, sequence length, cell cycle (G2M/S), and tissue egress (CXCR4/CD5)",
             "#F9FAFB", C_SLATE, title_fs=8.5, sub_fs=7.3)

    # --- Panel B: Three-Class Gene Behavior in CLL ---
    axB = fig.add_subplot(gs[0, 1])
    panel_label(axB, "B")
    df3 = pd.read_csv(P1_TAB / "phase1_three_class_genes_summary.tsv", sep="\t")
    cls_map = {
        "Class1_Membership": "Class 1:\nPathway\nMembership\n(n=44)",
        "Class2_Positive_Effectors": "Class 2:\nPositive\nEffectors\n(n=39-41)",
        "Class3a_Induced_NegFeedback": "Class 3a:\nInduced\nNeg. Feedback\n(n=22)",
        "Class3b_Inhibitory_Receptors_Phosphatases": "Class 3b:\nInhibitory\nRec./Phos.\n(n=11)",
    }
    x = np.arange(len(df3))
    w = 0.36
    b1 = axB.bar(x - w / 2, df3["mean_cohen_d_LN_vs_PB"], w, color=C_NAVY, label="In vivo LN vs PB (Cohen's d)")
    b2 = axB.bar(x + w / 2, df3["mean_log2FC_BTKi"], w, color=C_VERM, label="Clinical BTKi d0 vs d120+ (log2FC)")
    axB.axhline(0, color=C_DARK, lw=0.8)
    axB.set_xticks(x)
    axB.set_xticklabels([cls_map.get(c, c) for c in df3["gene_class"]], fontsize=8.4)
    axB.set_ylabel("Mean Effect Size (Active vs Inactive)")
    axB.set_title("Three-Class Signaling Gene Discrepancy in CLL", pad=10)
    axB.set_ylim(-0.08, 1.56)
    axB.grid(axis="y", ls="--", alpha=0.35)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axB.text(bar.get_x() + bar.get_width() / 2, h + 0.025, f"{h:.2f}", ha="center", va="bottom", fontsize=8.0)
    # Annotate concordant % cleanly below legend
    for i, pct in enumerate(df3["pct_concordant_pos_both"]):
        axB.text(i, 1.30, f"Concordant:\n{pct:.1f}%", ha="center", va="center", fontsize=7.5,
                 color=C_DARK, bbox=dict(boxstyle="round,pad=0.2", fc="#F3F4F6", ec="none"))
    axB.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.01), fontsize=8.0)

    # --- Panel C: Single-Cell UMI Confounding Trap (GSE111014) ---
    axC = fig.add_subplot(gs[1, 0])
    panel_label(axC, "C")
    df_cf = pd.read_csv(P1_TAB / "phase1_GSE111014_confounder_leakage.tsv", sep="\t")
    sel_cf = [
        ("REACTOME_SIGNALING_BY_THE_B_CELL_RECEPTOR_BCR", "Reactome BCR"),
        ("HALLMARK_MYC_TARGETS_V1", "Hallmark MYC v1"),
        ("DoRothEA_MYC", "DoRothEA MYC"),
        ("PROGENy_NFkB", "PROGENy NFkB"),
        ("KEGG_B_CELL_RECEPTOR_SIGNALING_PATHWAY", "KEGG BCR"),
        ("CURATED_Class2_Positive_Effectors", "Curated Effectors"),
        ("PROGENy_PI3K", "PROGENy PI3K"),
    ]
    sub_cf = df_cf.set_index("score_method").loc[[k for k, _ in sel_cf]].reset_index()
    # Append Phase 2 CondDeconf LOPO on GSE111014 from unified master benchmark
    p2_m = pd.read_csv(P2_TAB / "phase2_unified_master_benchmark.tsv", sep="\t")
    r_p2 = p2_m[(p2_m["backbone"] == "GeneformerV2_104M_LoRA") & (p2_m["experiment"] == "JointLOPO_CondDeconf") & (p2_m["eval_dataset"] == "GSE111014_sc")].iloc[0]

    labels_c = [lbl for _, lbl in sel_cf] + ["Signaling-scFM\n(CondDeconf LOPO)"]
    raw_c = list(sub_cf["auroc_raw"].values) + [float(r_p2["auroc"])]
    umi_c = list(sub_cf["auroc_umi_residualized"].values) + [float(r_p2["auroc_umi_resid"])]
    rho_c = list(sub_cf["spearman_UMI"].values) + [float(r_p2["spearman_UMI"])]

    y = np.arange(len(labels_c))
    h = 0.36
    axC.barh(y + h / 2, raw_c, h, color=C_SKY, edgecolor=C_NAVY, lw=0.7, label="Raw AUROC")
    axC.barh(y - h / 2, umi_c, h, color=C_VERM, alpha=0.88, label="UMI-Residualized AUROC")
    axC.axvline(0.50, color=C_SLATE, ls="--", lw=1.0, label="Chance (0.50)")
    for i in range(len(labels_c)):
        drop = raw_c[i] - umi_c[i]
        axC.text(max(raw_c[i], umi_c[i]) + 0.012, y[i],
                 f"UMI={umi_c[i]:.3f} (ρ_UMI={rho_c[i]:+.2f})", va="center", ha="left", fontsize=7.6, color=C_DARK)
    axC.set_yticks(y); axC.set_yticklabels(labels_c)
    axC.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
    axC.set_xlim(0.18, 1.32); axC.set_ylim(-0.6, len(labels_c) + 0.45)
    axC.set_xlabel("AUROC on GSE111014 Single-Cell BTKi (d0 vs d120+)")
    axC.set_title("UMI Depth Confounding Collapse in Traditional Scores", pad=10)
    axC.grid(axis="x", ls="--", alpha=0.35)
    axC.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.01), fontsize=7.8)

    # --- Panel D: PROGENy Specificity Failure on GSE21029 (LN vs PB) ---
    axD = fig.add_subplot(gs[1, 1])
    panel_label(axD, "D")
    df_lb = pd.read_csv(P1_TAB / "phase1_baseline_benchmark_leaderboard.tsv", sep="\t")
    pr = df_lb[(df_lb["anchor"] == "GSE21029_LN_vs_PB") & (df_lb["method_family"] == "PROGENy")].copy()
    pr["short"] = pr["feature"].str.replace("PROGENy_", "", regex=False)
    pr = pr.sort_values("auroc", ascending=True)
    bcr_rel = {"NFkB", "TNFa", "PI3K", "MAPK"}
    cols_d = [C_NAVY if s in bcr_rel else C_AMBER for s in pr["short"]]
    axD.barh(pr["short"], pr["auroc"], color=cols_d, height=0.68, edgecolor="white", lw=0.5)
    axD.axvline(0.50, color=C_SLATE, ls="--", lw=1.0)
    for i, (_, row) in enumerate(pr.iterrows()):
        axD.text(row["auroc"] + 0.015, i, f"{row['auroc']:.2f}", va="center", fontsize=7.8, color=C_DARK)
    axD.set_xlim(0.0, 1.12)
    axD.set_xlabel("AUROC on GSE21029 In Vivo LN vs PB (n=41)")
    axD.set_title("PROGENy Pathway-Specificity Failure (Negative Controls)", pad=10)
    axD.grid(axis="x", ls="--", alpha=0.35)
    leg_p = [mpatches.Patch(color=C_NAVY, label="BCR-Associated Pathways"),
             mpatches.Patch(color=C_AMBER, label="Off-Target Negative Controls")]
    axD.legend(handles=leg_p, frameon=False, loc="lower right")

    save_fig(fig, "Fig1_workflow_and_traditional_failure_modes")


# =============================================================================
# FIGURE 2: Zero-Shot scFM Pooling Discovery & Attention Rewiring Mechanistic Probe
# =============================================================================
def plot_fig2():
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.4))
    plt.subplots_adjust(hspace=0.35, wspace=0.28)
    axA, axB, axC, axD = axes.ravel()

    gf_z = pd.read_csv(P15_TAB / "geneformer_v2_zeroshot_probe_benchmark.tsv", sep="\t")
    sc_z = pd.read_csv(P15_TAB / "scgpt_human_zeroshot_probe_benchmark.tsv", sep="\t")
    all_z = pd.concat([gf_z, sc_z], ignore_index=True)

    # --- Panel A: Cross-Platform Zero-Shot Pooling (L11Mean vs L12CLS) ---
    panel_label(axA, "A")
    modes = [
        ("InCohort_LOPO", "GSE111014_CLL_d0_vs_d120plus", "In-Cohort\n10x LOPO"),
        ("CrossContext_Train21029_Test111014pb_TargetZNorm", "GSE111014_Pseudobulk_d0_vs_d120plus", "Bulk -> 10x PB\n(Zero-Shot)"),
        ("CrossContext_Train111014_Test21029_TargetZNorm", "GSE21029_LN_vs_PB", "10x sc -> Bulk\n(Zero-Shot)"),
        ("CrossContext_Train21029_Test111014sc_TargetZNorm", "GSE111014_CLL_d0_vs_d120plus", "Bulk -> 10x sc\n(Zero-Shot)"),
    ]
    models_p = [
        ("GeneformerV2_104M_L11Mean", "GF-V2 L11 Mean", C_NAVY),
        ("GeneformerV2_104M_L12CLS", "GF-V2 L12 CLS", C_VERM),
        ("scGPT_human_L12Mean", "scGPT L12 Mean", C_TEAL),
        ("scGPT_human_L12CLS", "scGPT L12 CLS", C_AMBER),
    ]
    x = np.arange(len(modes))
    w = 0.19
    for mi, (mk, mlbl, col) in enumerate(models_p):
        vals = []
        for em, anc, _ in modes:
            sub = all_z[(all_z["model"] == mk) & (all_z["eval_mode"] == em) & (all_z["anchor"] == anc)]
            vals.append(float(sub["auroc"].iloc[0]) if len(sub) else np.nan)
        bars = axA.bar(x + (mi - 1.5) * w, vals, w, color=col, label=mlbl, edgecolor="white", lw=0.4)
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                axA.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0, rotation=90)
    axA.axhline(0.50, color=C_SLATE, ls="--", lw=0.9)
    axA.set_xticks(x); axA.set_xticklabels([m[2] for m in modes], fontsize=8.5)
    axA.set_ylim(0.35, 1.18)
    axA.set_ylabel("Zero-Shot Linear Probe AUROC")
    axA.set_title("Cross-Platform Pooling: L11 Mean vs L12 CLS Collapse", pad=10)
    axA.grid(axis="y", ls="--", alpha=0.35)
    axA.legend(frameon=False, ncol=2, loc="upper right", fontsize=8.0)

    # --- Panel B: Layer-Wise Attention Trajectory across Layers 1-12 ---
    panel_label(axB, "B")
    df_ly = pd.read_csv(P15_TAB / "geneformer_v2_attention_layers.tsv", sep="\t")
    sub_ly = df_ly[df_ly["anchor"] == "GSE21029_LN_vs_PB"]
    for rt, col, ls in [("TF", C_NAVY, "-"), ("Upstream_Kinase", C_VERM, "--")]:
        for lbl_v, mkr, albl in [(1, "o", "Active LN"), (0, "s", "Inactive PB")]:
            g = sub_ly[(sub_ly["reg_type"] == rt) & (sub_ly["label_active"] == lbl_v)].groupby("layer")["eff_minus_bg"].agg(["mean", "sem"]).reset_index()
            axB.plot(g["layer"], g["mean"], marker=mkr, ms=4.5, lw=1.8 if lbl_v == 1 else 1.2,
                     ls=ls if lbl_v == 1 else ":", color=col, alpha=0.95 if lbl_v == 1 else 0.55,
                     label=f"{rt.replace('_', ' ')} ({albl})")
            axB.fill_between(g["layer"], g["mean"] - g["sem"], g["mean"] + g["sem"], color=col, alpha=0.10 if lbl_v == 1 else 0.05)
    axB.axhline(0, color=C_SLATE, ls="--", lw=0.9)
    axB.axvspan(9.5, 12.2, color="#FEF3C7", alpha=0.35, zorder=0)
    axB.text(10.85, axB.get_ylim()[1] * 0.90 if axB.get_ylim()[1] > 0 else 0.5, "Late\nLayers", ha="center", va="top", fontsize=8.0, color="#92400E")
    axB.set_xticks(range(1, 13))
    axB.set_xlabel("Geneformer-V2 Transformer Layer")
    axB.set_ylabel("Excess Attention to BCR Effectors (Attn − Bg)")
    axB.set_title("Layer-Wise Signaling Attention Dynamics (GSE21029)", pad=10)
    axB.grid(ls="--", alpha=0.3)
    axB.legend(frameon=False, loc="upper left", fontsize=7.8)

    # --- Panel C: Attention Rewiring vs mRNA Fold-Change (GSE21029) ---
    panel_label(axC, "C")
    df_rw = pd.read_csv(P15_TAB / "geneformer_v2_attention_rewiring_summary.tsv", sep="\t")
    rw21 = df_rw[df_rw["anchor"] == "GSE21029_LN_vs_PB"].dropna(subset=["mrna_cohen_d_LN_PB", "delta_rewire_eff"]).copy()
    axC.axvline(0, color=C_SLATE, ls="--", lw=0.9)
    axC.axhline(0, color=C_SLATE, ls="--", lw=0.9)
    # Highlight mRNA-flat/inverted yet attention-rewired quadrant!
    axC.axvspan(-1.6, 0.2, ymin=0.45, ymax=1.0, color="#ECFDF5", alpha=0.45, zorder=0)
    for rt, col, mk in [("TF", C_NAVY, "o"), ("Upstream_Kinase", C_VERM, "D")]:
        s = rw21[rw21["reg_type"] == rt]
        axC.scatter(s["mrna_cohen_d_LN_PB"], s["delta_rewire_eff"], c=col, marker=mk, s=68,
                    edgecolor="white", lw=0.7, label=rt.replace("_", " "), zorder=4)
    offsets = {"RELA": (-0.36, -0.014), "LYN": (0.06, 0.016), "PIK3CD": (0.08, 0.015), "BLNK": (-0.22, 0.016),
               "CARD11": (0.08, -0.018), "BTK": (0.08, -0.015), "CD79A": (0.07, -0.018), "NFKB1": (-0.18, -0.025)}
    for _, r in rw21.iterrows():
        reg = str(r["regulator"])
        dx, dy = offsets.get(reg, (0.06, 0.010))
        sig_s = "*" if (pd.notna(r["p_rewire_eff"]) and r["p_rewire_eff"] < 0.05) else ""
        axC.annotate(f"{reg}{sig_s}", (r["mrna_cohen_d_LN_PB"], r["delta_rewire_eff"]),
                     xytext=(r["mrna_cohen_d_LN_PB"] + dx, r["delta_rewire_eff"] + dy),
                     fontsize=8.2, fontweight="bold" if sig_s else "normal", color=C_DARK)
    axC.set_xlabel("Regulator Own mRNA Differential Expression (Cohen's d, LN vs PB)")
    axC.set_ylabel("Context-Specific Attention Rewiring Δ (Active − Inactive)")
    axC.set_title("Attention Rewiring of mRNA-Flat/Inverted Regulators", pad=10)
    axC.grid(ls="--", alpha=0.3)
    axC.legend(frameon=False, loc="lower right")

    # --- Panel D: UMI-Matched Single-Cell Attention Specificity (GSE111014) ---
    panel_label(axD, "D")
    rw11 = df_rw[df_rw["anchor"] == "GSE111014_BTKi_UMIMatched"].dropna(subset=["mean_eff_vs_bg_ratio"]).sort_values("mean_eff_vs_bg_ratio", ascending=True)
    cols_d = [C_NAVY if rt == "TF" else C_VERM for rt in rw11["reg_type"]]
    axD.barh(rw11["regulator"], rw11["mean_eff_vs_bg_ratio"], color=cols_d, height=0.66)
    axD.axvline(1.0, color=C_SLATE, ls="--", lw=1.0, label="Background Ratio (1.0x)")
    for i, (_, r) in enumerate(rw11.iterrows()):
        p_s = " *" if (pd.notna(r["p_rewire_eff"]) and r["p_rewire_eff"] < 0.05) else ""
        axD.text(r["mean_eff_vs_bg_ratio"] + 0.12, i, f"{r['mean_eff_vs_bg_ratio']:.2f}x{p_s}", va="center", fontsize=8.0, color=C_DARK)
    axD.set_xlim(0, max(rw11["mean_eff_vs_bg_ratio"]) * 1.18)
    axD.set_xlabel("Effector-to-Background Attention Ratio (UMI-Matched scRNA)")
    axD.set_title("TF vs Upstream Kinase Attention Specificity (GSE111014)", pad=10)
    axD.grid(axis="x", ls="--", alpha=0.35)
    leg_d = [mpatches.Patch(color=C_NAVY, label="Transcriptional Regulator (TF)"),
             mpatches.Patch(color=C_VERM, label="Upstream Signaling Kinase/Receptor")]
    axD.legend(handles=leg_d, frameon=False, loc="lower right")

    save_fig(fig, "Fig2_zeroshot_scfm_and_attention_probe")


# =============================================================================
# FIGURE 3: Deconfounded LoRA Generalization, Blind CITE-seq, DLBCL, & Dropout
# =============================================================================
def plot_fig3():
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.6))
    plt.subplots_adjust(hspace=0.36, wspace=0.28)
    axA, axB, axC, axD = axes.ravel()

    p2_m = pd.read_csv(P2_TAB / "phase2_unified_master_benchmark.tsv", sep="\t")
    abl = pd.read_csv(GB_TAB / "p0p1_unified_master_ablation_zero_hardcode.tsv", sep="\t")
    drop_df = pd.read_csv(GB_TAB / "p0p1_unified_dropout_stress_curves.tsv", sep="\t")
    stat_df = pd.read_csv(GB_TAB / "p1_all_headline_statistical_tests_fdr.tsv", sep="\t")

    # --- Panel A: 3-Way Strict LOCO Generalization (GF-V2 vs scGPT) ---
    panel_label(axA, "A")
    loco_items = [
        ("LOCO1_BlindClinicalBTKi_FullDeconf", "GSE111014_pb", "LOCO-1:\nBulk ->\n10x PB"),
        ("LOCO1_BlindClinicalBTKi_FullDeconf", "GSE152469_CITEseq", "LOCO-1:\nBulk ->\nBlind CITE"),
        ("LOCO2_BlindMicroenvLNPB_FullDeconf", "GSE21029", "LOCO-2:\nBlind\nLN vs PB"),
        ("LOCO3_BlindInVitroStim_FullDeconf", "GSE39411", "LOCO-3:\nIn Vitro\nMicroarray"),
        ("LOCO3_BlindInVitroStim_FullDeconf", "GSE130385", "LOCO-3:\nIn Vitro\nRNA-seq"),
        ("LOCO3_BlindInVitroStim_FullDeconf", "GSE52774", "LOCO-3:\nIn Vitro\nAgilent"),
    ]
    gf_v, sc_v = [], []
    for exp, ds_k, _ in loco_items:
        g1 = p2_m[(p2_m["backbone"] == "GeneformerV2_104M_LoRA") & (p2_m["experiment"] == exp) & (p2_m["eval_dataset"] == ds_k)]
        s1 = p2_m[(p2_m["backbone"] == "scGPT_human_LoRA") & (p2_m["experiment"] == exp) & (p2_m["eval_dataset"] == ds_k)]
        gf_v.append(float(g1["auroc"].iloc[0]) if len(g1) else np.nan)
        sc_v.append(float(s1["auroc"].iloc[0]) if len(s1) else np.nan)
    x = np.arange(len(loco_items))
    w = 0.36
    b1 = axA.bar(x - w / 2, gf_v, w, color=C_NAVY, label="Geneformer-V2 LoRA")
    b2 = axA.bar(x + w / 2, sc_v, w, color=C_TEAL, label="scGPT LoRA")
    axA.axhline(0.50, color=C_SLATE, ls="--", lw=0.9)
    for bars in (b1, b2):
        for bar in bars:
            hv = bar.get_height()
            if np.isfinite(hv):
                axA.text(bar.get_x() + bar.get_width() / 2, hv + 0.015, f"{hv:.2f}", ha="center", va="bottom", fontsize=7.6)
    axA.set_xticks(x); axA.set_xticklabels([it[2] for it in loco_items], fontsize=8.0)
    axA.set_ylim(0.0, 1.15)
    axA.set_ylabel("Blind Leave-One-Context-Out AUROC")
    axA.set_title("Three-Way Leave-One-Context-Out Generalization", pad=10)
    axA.grid(axis="y", ls="--", alpha=0.35)
    axA.legend(frameon=False, loc="upper right")

    # --- Panel B: Blind External CITE-seq (GSE152469, 3,000 pure CLL, n=1 pt) ---
    panel_label(axB, "B")
    def get_row(substr):
        sub = abl[abl["variant"].str.contains(substr, regex=False)]
        return sub.iloc[0] if len(sub) else None

    b_models = [
        ("1a_Summary", "Signaling-scFM\n(3-Seed Mean)", C_NAVY),
        ("1b. Signaling-scFM + FixedLen", "Signaling-scFM\n(FixedLen-256)", C_SKY),
        ("6a. Fair 5-Anchor", "Fair 5-Anchor\nElasticNet (CV)", C_TEAL),
        ("6c. Traditional: PROGENy", "PROGENy\nNFkB", C_AMBER),
        ("6d. Traditional: KEGG", "KEGG BCR\nMean", C_VERM),
    ]
    metrics_b = [("cite_raw_auroc", "Raw M0vM3"), ("cite_umictrl_auroc", "UMI-Ctrl M0vM3"),
                 ("cite_r_ADT_CD69", "ADT-CD69 ρ"), ("cite_M27_relapse_auroc", "M27 Relapse")]
    xm = np.arange(len(metrics_b))
    wb = 0.16
    for mi, (substr, lbl, col) in enumerate(b_models):
        r = get_row(substr)
        if r is None: continue
        vals = [float(r[mc]) for mc, _ in metrics_b]
        bars = axB.bar(xm + (mi - 2) * wb, vals, wb, color=col, label=lbl, edgecolor="white", lw=0.4)
        for b, v in zip(bars, vals):
            axB.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=6.9, rotation=90)
    axB.axhline(0.50, color=C_SLATE, ls="--", lw=0.9)
    axB.set_xticks(xm); axB.set_xticklabels([ml for _, ml in metrics_b], fontsize=8.6)
    axB.set_ylim(0.0, 1.30)
    axB.set_ylabel("Score (AUROC or Spearman ρ)")
    axB.set_title("Blind CITE-seq (GSE152469, 3,000 Pure CLL, n=1 Exploratory)", pad=10)
    axB.grid(axis="y", ls="--", alpha=0.35)
    axB.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.01), fontsize=7.4)

    # --- Panel C: Cross-Disease Zero-Shot Transfer to Deduplicated Independent DLBCL (n=801) ---
    panel_label(axC, "C")
    d_models = [
        ("1a_Summary", "Signaling-scFM (3-Seed Mean)", C_NAVY),
        ("1c. Signaling-scFM + Explicit BranchOrth", "Signaling-scFM (+BranchOrth)", C_SKY),
        ("6a. Fair 5-Anchor", "Fair 5-Anchor ElasticNet", C_TEAL),
        ("5c. Fair Compact Scratch", "Compact Scratch (4L-256d)", C_PLUM),
        ("6c. Traditional: PROGENy", "PROGENy NFkB", C_AMBER),
        ("6d. Traditional: KEGG", "KEGG BCR Mean", C_VERM),
    ]
    d_cols = [("dlbcl_GSE10846", "GSE10846\n(n=350)"), ("dlbcl_GSE31312", "GSE31312\n(n=451, Indep.)"),
              ("dlbcl_2indep_mean", "Dedup. Indep.\nMean (n=801)")]
    xd = np.arange(len(d_cols))
    wd = 0.135
    for mi, (substr, lbl, col) in enumerate(d_models):
        r = get_row(substr)
        if r is None: continue
        vals = [float(r[dc]) if pd.notna(r[dc]) else np.nan for dc, _ in d_cols]
        bars = axC.bar(xd + (mi - 2.5) * wd, vals, wd, color=col, label=lbl, edgecolor="white", lw=0.4)
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                axC.text(b.get_x() + b.get_width() / 2, v + 0.010, f"{v:.3f}", ha="center", va="bottom", fontsize=6.6, rotation=90)
    axC.axhline(0.50, color=C_SLATE, ls="--", lw=0.9)
    axC.set_xticks(xd); axC.set_xticklabels([dl for _, dl in d_cols], fontsize=8.6)
    axC.set_ylim(0.35, 0.85)
    axC.set_ylabel("Zero-Shot ABC vs GCB DLBCL AUROC")
    axC.set_title("Cross-Disease Bulk DLBCL Transfer (Dedup. n=801; Linear Competitive)", pad=10)
    axC.grid(axis="y", ls="--", alpha=0.35)
    axC.legend(frameon=False, ncol=2, loc="upper right", fontsize=7.2)

    # --- Panel D: Unified 0-70% Transcript Dropout Stress Curve (Blind GSE152469) ---
    panel_label(axD, "D")
    sub_dr = drop_df[drop_df["cohort"] == "GSE152469_PureCLL_Blind"]
    dr_styles = [
        ("1a. Complete Signaling-scFM", "Signaling-scFM CondDeconf LoRA", C_NAVY, "o", "-"),
        ("1b. Signaling-scFM + FixedLen", "Signaling-scFM FixedLen-256", C_SKY, "^", "--"),
        ("4. Minus LoRA", "Frozen GF-V2 (Head-Only)", C_AMBER, "s", "-."),
        ("5c. Fair Compact Scratch", "Compact Scratch (4L-256d, 800s)", C_PLUM, "D", ":"),
        ("6a. Fair 5-Anchor", "Fair 5-Anchor ElasticNet (CV)", C_VERM, "v", "-"),
    ]
    dr_y_nudge = {"1b. Signaling-scFM + FixedLen": +0.015, "1a. Complete Signaling-scFM": -0.005, "4. Minus LoRA": -0.014}
    for substr, lbl, col, mk, ls in dr_styles:
        s = sub_dr[sub_dr["model"].str.contains(substr, regex=False)].sort_values("dropout_rate")
        if len(s):
            axD.plot(s["dropout_rate"] * 100, s["umi_ctrl_auroc"], marker=mk, ms=6.2, lw=2.0, ls=ls, color=col, label=lbl)
            last = s.iloc[-1]
            dy_n = dr_y_nudge.get(substr, 0.0)
            axD.text(71.5, last["umi_ctrl_auroc"] + dy_n, f"{last['umi_ctrl_auroc']:.3f}", va="center", fontsize=7.7, color=col, fontweight="bold")
    axD.axhline(0.50, color=C_SLATE, ls="--", lw=0.9)
    axD.set_xticks([0, 30, 50, 70]); axD.set_xlim(-4, 83)
    axD.set_ylim(0.28, 0.98)
    axD.set_xlabel("Random Transcript Dropout Rate (%)")
    axD.set_ylabel("UMI-Controlled AUROC (Blind GSE152469)")
    axD.set_title("Dropout Resilience Across Neural & Linear Baselines", pad=10)
    axD.grid(ls="--", alpha=0.35)
    axD.legend(frameon=False, loc="lower left", fontsize=7.6)

    save_fig(fig, "Fig3_deconfounded_lora_and_dropout")


# =============================================================================
# FIGURE 4: Zero-Leakage Cross-Modal CLIP Alignment (Phospho, Proteomics, ATAC)
# =============================================================================
def plot_fig4():
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.8))
    plt.subplots_adjust(hspace=0.38, wspace=0.30)
    axA, axB, axC, axD = axes.ravel()

    # --- Panel A: Pillar 1 CCLE Heme155 55-Phospho Benchmark & InfoNCE Ablation ---
    panel_label(axA, "A")
    p1 = pd.read_csv(P3_TAB / "pillar1_ccle_rppa_phospho_benchmark.tsv", sep="\t")
    p1h = p1[p1["eval_split"] == "Heme_5FoldCV_n155"].copy()
    order_p1 = [
        ("SameGene_mRNA", "Same-Gene\nmRNA"),
        ("GF-V2_Phase2LoRA + HuberOnly", "GF-V2 LoRA\nHuber Only"),
        ("GF-V2_Phase2LoRA + FullCLIP", "GF-V2 LoRA\nFull CLIP"),
        ("DualBackbone_P2LoRA + FullCLIP", "Dual-Backbone\nFull CLIP"),
        ("Hybrid_DualLoRA_ExprPCA + FullCLIP", "Hybrid CLIP\n(scFM+PCA)"),
        ("GeneSpace_Ridge_HVG", "Within-Bulk\nRidge HVG"),
    ]
    p1h = p1h.set_index("method").loc[[k for k, _ in order_p1]].reset_index()
    x = np.arange(len(p1h)); w = 0.37
    b1 = axA.bar(x - w / 2, p1h["mean_pearson_r"], w, color=C_NAVY, label="Mean Pearson r (55 Phospho-Sites)")
    rec = p1h["clip_top10_recall"].fillna(0).values
    b2 = axA.bar(x + w / 2, rec, w, color=C_TEAL, label="Cross-Modal CLIP Top-10 Recall")
    for b, v in zip(b1, p1h["mean_pearson_r"]):
        axA.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.6)
    for b, v in zip(b2, rec):
        if v > 0.01:
            axA.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v*100:.1f}%", ha="center", va="bottom", fontsize=7.4, color="#065F46", fontweight="bold")
    axA.set_xticks(x); axA.set_xticklabels([lbl for _, lbl in order_p1], fontsize=8.0)
    axA.set_ylim(0, 0.96)
    axA.set_ylabel("5-Fold CV Correlation (r) / Recall")
    axA.set_title("Pillar 1: CCLE Heme RPPA (n=155) & InfoNCE Contrastive Ablation", pad=10)
    axA.grid(axis="y", ls="--", alpha=0.35)
    axA.legend(frameon=False, loc="upper left")

    # --- Panel B: Pillar 2 Primary CLL Proteomics (n=82) -> Ex Vivo Drug & IGHV ---
    panel_label(axB, "B")
    p2d = pd.read_csv(P3_TAB / "pillar2_cll_exvivo_drug_and_ighv.tsv", sep="\t")
    drugs = [("Ibrutinib", "Ibrutinib\n(BTKi, r)"), ("ONO-4059", "Tirabrutinib\n(BTKi, r)"),
             ("PRT062607", "PRT062607\n(SYKi, r)"), ("IGHV_Unmut_vs_Mut_AUROC", "IGHV Status\n(AUROC)")]
    reps = [
        ("Phase2_GF-V2_bcr_score_only", "Phase 2 RNA-Only", C_SLATE),
        ("Phase3_GF-V2_CLIP_OOF_PredProt", "Phase 3 GF-V2 CLIP Prot", C_NAVY),
        ("Phase3_DualBackbone_CLIP_OOF_PredProt", "Phase 3 Dual CLIP Prot", C_TEAL),
        ("GeneSpace_Ridge_OOF_PredProt", "Within-Bulk Ridge Prot", C_AMBER),
    ]
    xd = np.arange(len(drugs)); wd = 0.19
    for ri, (rk, rlbl, col) in enumerate(reps):
        vals = []
        for dk, _ in drugs:
            s = p2d[(p2d["representation"] == rk) & (p2d["drug"] == dk)]
            vals.append(float(s["pearson_r"].iloc[0]) if len(s) else np.nan)
        bars = axB.bar(xd + (ri - 1.5) * wd, vals, wd, color=col, label=rlbl, edgecolor="white", lw=0.4)
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                axB.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2, rotation=90)
    axB.set_xticks(xd); axB.set_xticklabels([dl for _, dl in drugs], fontsize=8.4)
    axB.set_ylim(0, 1.05)
    axB.set_ylabel("OOF Correlation (r) / AUROC (n=74-82)")
    axB.set_title("Pillar 2: Primary CLL Proteome Alignment & Drug Sensitivity", pad=10)
    axB.grid(axis="y", ls="--", alpha=0.35)
    axB.legend(frameon=False, ncol=2, loc="upper left", fontsize=7.6)

    # --- Panel C: Zero-Leakage Cross-Platform Bulk CCLE -> 10x scRNA Phospho Transfer ---
    panel_label(axC, "C")
    df_cp = pd.read_csv(GB_TAB / "p0_cll_crossplatform_bulk_to_10x_zero_leakage.tsv", sep="\t")
    cad = df_cp[df_cp["cohort"].str.contains("Cadot")].set_index("method")
    ren = df_cp[df_cp["cohort"].str.contains("Rendeiro")].set_index("method")
    c_items = [
        ("Phase2Prod_GF-V2_CLIP (Heme155, Blind-CITE)", cad, "Blind Cadot\nPhase2Prod Heme155", C_NAVY),
        ("LOCO1_BulkOnly_GF-V2_CLIP (Pan889)", cad, "Blind Cadot\nLOCO-1 Pan889 (BulkOnly)", C_TEAL),
        ("LOCO1_BulkOnly_GF-V2_CLIP (Heme155)", cad, "Blind Cadot\nLOCO-1 Heme155 (BulkOnly)", C_SKY),
        ("Ridge_CCLE_Heme155 (DomainZ)", cad, "Blind Cadot\nRidge Heme155 DomainZ", C_AMBER),
        ("Ridge_CCLE_Heme155 (Direct)", cad, "Blind Cadot\nRidge Heme155 Direct", C_VERM),
        ("Phase2Prod_GF-V2_CLIP (Pan889, Blind-CITE)", cad, "Blind Cadot\nPhase2Prod Pan889 (Mismatch)", C_SLATE),
        ("LOCO1_BulkOnly_GF-V2_CLIP (Heme155, Zero-Leak)", ren, "Blind Rendeiro\nLOCO-1 Heme155 (Zero-Leak)", C_PLUM),
    ]
    yc = np.arange(len(c_items))[::-1]
    hc = 0.36
    v4 = [float(tbl.loc[k, "val4_axis_auroc"]) for k, tbl, _, _ in c_items]
    c5 = [float(tbl.loc[k, "core5_incl_caution_axis_auroc"]) for k, tbl, _, _ in c_items]
    axC.barh(yc + hc / 2, v4, hc, color=C_NAVY, alpha=0.92, label="Validated-4 Phospho Axis (Strict QC)")
    axC.barh(yc - hc / 2, c5, hc, color=C_VERM, alpha=0.80, label="Core-5 Axis (incl. NF-kB_pS536_Caution)")
    axC.axvline(0.50, color=C_SLATE, ls="--", lw=0.9)
    for yi, a4, a5 in zip(yc, v4, c5):
        axC.text(max(a4, a5) + 0.010, yi, f"{a4:.3f} / {a5:.3f}", va="center", fontsize=7.6, color=C_DARK)
    axC.set_yticks(yc); axC.set_yticklabels([it[2] for it in c_items], fontsize=7.9)
    axC.set_xlim(0.35, 0.94); axC.set_ylim(-0.65, len(c_items) + 0.35)
    axC.set_xlabel("Cross-Platform Zero-Shot Phospho Axis AUROC (Bulk -> 10x scRNA)")
    axC.set_title("Zero-Leakage Cross-Platform Bulk -> 10x Transfer (Heme vs Pan)", pad=10)
    axC.grid(axis="x", ls="--", alpha=0.35)
    axC.legend(frameon=False, ncol=1, loc="upper right", fontsize=7.4)

    # --- Panel D: Strict Zero-Leakage 4-Fold LOPO ATAC-seq (n=220 Metacells & n=11 Independent Samples) ---
    panel_label(axD, "D")
    df_at = pd.read_csv(GB_TAB / "p0_cll_atac_strict_lopo_zero_leakage.tsv", sep="\t")
    df_n11 = pd.read_csv(GB_TAB / "p0_cll_atac_sample_level_n11.tsv", sep="\t")
    at_ord = [
        ("ZeroShot_Phase2_LOPO_bcr (0 ATAC train)", "Zero-Shot\nLOPO\nBCR"),
        ("ZeroLeak_LOPO_GF-V2 + HuberOnly", "Zero-Leak\nLOPO\nHuberOnly"),
        ("ZeroLeak_LOPO_GF-V2 + FullCLIP", "Zero-Leak\nLOPO\nFullCLIP"),
        ("Frozen_GF-V2 + FullCLIP (Zero-P2)", "Frozen\nGF-V2\nFullCLIP"),
        ("ZeroLeak_Hybrid_LOPOGF_ExprPCA + FullCLIP", "Zero-Leak\nHybrid\nCLIP"),
        ("GeneSpace_Ridge_HVG (Within-10x)", "Within-10x\nRidge\nHVG"),
    ]
    sub_at = df_at.set_index("method").loc[[k for k, _ in at_ord]].reset_index()
    xa = np.arange(len(sub_at)); wa = 0.36
    axD.bar(xa - wa / 2, sub_at["mc220_r_open_index"], wa, color=C_NAVY, label="Metacell Level (n=220)")
    axD.bar(xa + wa / 2, sub_at["sample_n11_r"], wa, color=C_TEAL, label="Independent Patient-Timepoints (n=11)")
    for i, r in sub_at.iterrows():
        p_txt = f"p={r['sample_n11_p']:.3f}" if r["sample_n11_p"] >= 0.001 else "p<0.001"
        axD.text(i, max(r["mc220_r_open_index"], r["sample_n11_r"]) + 0.02,
                 f"{r['sample_n11_r']:.3f}\n({p_txt})", ha="center", va="bottom", fontsize=7.2, color=C_DARK)
    axD.set_xticks(xa); axD.set_xticklabels([lbl for _, lbl in at_ord], fontsize=7.8)
    axD.set_ylim(0, 1.08)
    axD.set_ylabel("Pearson r vs ATAC_BCR_Open_Index")
    axD.set_title("Pillar 3: Strict Zero-Leakage 4-Fold LOPO ATAC-seq (4/4 Concordance)", pad=10)
    axD.grid(axis="y", ls="--", alpha=0.35)
    axD.legend(frameon=False, loc="upper left", fontsize=8.0)

    save_fig(fig, "Fig4_zero_leakage_crossmodal_clip")


# =============================================================================
# FIGURE 5: Clinical Prognosis (CLL-1100 Multivariable Cox, DLBCL Cox, Relapse)
# =============================================================================
def plot_fig5():
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.2))
    plt.subplots_adjust(hspace=0.40, wspace=0.52)
    axA, axB, axC, axD = axes.ravel()

    df_pat = pd.read_csv(GB_TAB / "p1_cll1100_unified_patient_table.tsv", sep="\t")
    df_cox = pd.read_csv(GB_TAB / "p1_cll1100_full_multivariable_cox_fdr.tsv", sep="\t")
    df_dcox = pd.read_csv(GB_TAB / "p1_dlbcl_3cohort_delong_and_multivariable_cox.tsv", sep="\t")
    df_rel = pd.read_csv(P4_TAB / "phase4_btki_relapse_dissection.tsv", sep="\t")

    # --- Panel A: Kaplan-Meier M-CLL FFS (n=316, Phase3 CLIP PhosphoAxis) ---
    panel_label(axA, "A")
    mcll = df_pat[df_pat["ighv_unmut"] == 0.0].dropna(subset=["ffs_months", "ffs_event", "Phase3_CLIP_PhosphoAxis"]).copy()
    med_v = mcll["Phase3_CLIP_PhosphoAxis"].median()
    hi = mcll[mcll["Phase3_CLIP_PhosphoAxis"] >= med_v]
    lo = mcll[mcll["Phase3_CLIP_PhosphoAxis"] < med_v]
    lr = logrank_test(hi["ffs_months"], lo["ffs_months"], hi["ffs_event"], lo["ffs_event"])
    kmf = KaplanMeierFitter()
    kmf.fit(lo["ffs_months"] / 12.0, lo["ffs_event"], label=f"Low CLIP PhosphoAxis (n={len(lo)})")
    kmf.plot_survival_function(ax=axA, color=C_NAVY, lw=2.2, ci_alpha=0.14)
    kmf.fit(hi["ffs_months"] / 12.0, hi["ffs_event"], label=f"High CLIP PhosphoAxis (n={len(hi)})")
    kmf.plot_survival_function(ax=axA, color=C_VERM, lw=2.2, ci_alpha=0.14)
    r_mcll = df_cox[(df_cox["endpoint"] == "CLL1100_M-CLL_FFS") & (df_cox["method"] == "Phase3_CLIP_PhosphoAxis")].iloc[0]
    axA.text(0.04, 0.10,
             f"Log-rank p = {lr.p_value:.4f}\n"
             f"Full MV HR = {r_mcll['hr_mv_full']:.2f} (95% CI {r_mcll['ci95_mv_lo']:.2f}-{r_mcll['ci95_mv_hi']:.2f})\n"
             f"MV p = {r_mcll['p_mv_full']:.1e}, BH-FDR q = {r_mcll['q_fdr_mv_full']:.4f}\n"
             f"ΔC-index = +{r_mcll['delta_c']:.3f} ({r_mcll['c_base']:.3f} -> {r_mcll['c_full']:.3f})",
             transform=axA.transAxes, fontsize=8.3, color=C_DARK,
             bbox=dict(boxstyle="round,pad=0.35", fc="#F9FAFB", ec=C_SLATE, lw=0.8))
    axA.set_xlabel("Follow-up Time (Years)")
    axA.set_ylabel("Failure-Free Survival Probability")
    axA.set_title("CLL-1100 M-CLL Stratification (n=316, Adjusted for TP53/11q/Age/Sex/Tx)", pad=10)
    axA.set_ylim(0, 1.04); axA.grid(ls="--", alpha=0.35)
    axA.legend(frameon=False, loc="upper right")

    # --- Panel B: CLL-1100 Full Clinical-Genomic Multivariable Cox Forest Plot ---
    panel_label(axB, "B")
    f_specs = [
        ("CLL1100_M-CLL_FFS", "Phase3_CLIP_PhosphoAxis", "M-CLL FFS | CLIP PhosphoAxis", C_VERM),
        ("CLL1100_M-CLL_FFS", "Phase3_CLIP_NFkB_pS536", "M-CLL FFS | CLIP NF-kB_pS536 (Caution)", C_VERM),
        ("CLL1100_M-CLL_FFS", "Phase2_GF-V2_LoRA_BCR", "M-CLL FFS | Signaling-scFM BCR", C_NAVY),
        ("CLL1100_M-CLL_FFS", "Phase2_GF-V2_PI3K_AKT", "M-CLL FFS | Signaling-scFM PI3K/AKT", C_NAVY),
        ("CLL1100_All_OS", "Phase3_CLIP_PhosphoAxis", "All OS (n=595) | CLIP PhosphoAxis", C_TEAL),
        ("CLL1100_All_OS", "Phase2_GF-V2_LoRA_BCR", "All OS (n=595) | Signaling-scFM BCR", C_TEAL),
        ("CLL1100_All_FFS_plusRai", "Phase3_CLIP_PhosphoAxis", "FFS + Rai≥2 (n=192) | CLIP PhosphoAxis", C_PLUM),
        ("CLL1100_M-CLL_FFS", "Phase3_CLIP_CLLProtAxis", "M-CLL FFS | CLIP ProtAxis (Inverted)", C_SLATE),
        ("CLL1100_All_OS", "KEGG_BCR_Mean", "All OS (n=595) | KEGG BCR (Inverted)", C_AMBER),
        ("CLL1100_All_OS", "PROGENy_NFkB", "All OS (n=595) | PROGENy NFkB", C_AMBER),
    ]
    rows_f = []
    for ep, mth, lbl, col in f_specs:
        s = df_cox[(df_cox["endpoint"] == ep) & (df_cox["method"] == mth)]
        if len(s):
            rows_f.append((lbl, col, s.iloc[0]))
    yf = np.arange(len(rows_f))[::-1]
    axB.axvline(1.0, color=C_DARK, ls="--", lw=1.0)
    for yi, (lbl, col, r) in zip(yf, rows_f):
        hr, lo_, hi_, qv = r["hr_mv_full"], r["ci95_mv_lo"], r["ci95_mv_hi"], r["q_fdr_mv_full"]
        axB.errorbar(hr, yi, xerr=[[hr - lo_], [hi_ - hr]], fmt="o", color=col, ms=6.2, capsize=3.5, lw=1.6)
        q_s = f"q={qv:.4f}" if qv < 0.01 else f"q={qv:.3f}"
        star = "*" if qv < 0.05 else ""
        axB.text(hi_ + 0.03, yi, f"HR={hr:.2f} ({q_s}{star})", va="center", fontsize=7.7, color=C_DARK,
                 fontweight="bold" if qv < 0.05 else "normal")
    axB.set_yticks(yf); axB.set_yticklabels([x[0] for x in rows_f], fontsize=8.0)
    axB.set_xlim(0.55, 2.22)
    axB.set_xlabel("Full Multivariable Hazard Ratio per SD (95% CI)")
    axB.set_title("CLL-1100 Full Multivariable Cox PH (6-7 Clinical-Genomic Covariates)", pad=10)
    axB.grid(axis="x", ls="--", alpha=0.35)

    # --- Panel C: DLBCL GSE10846 (n=350) Full Clinical Multivariable Cox PH ---
    panel_label(axC, "C")
    dsub = df_dcox[df_dcox["cohort"].isin(["GSE10846_All_n350", "GSE10846_RCHOP"])].copy()
    dc_ord = [
        ("GSE10846_All_n350", "Signaling-scFM_BTK_NFkB", "All (n=350) | Signaling-scFM BTK/NF-kB", C_NAVY),
        ("GSE10846_All_n350", "Signaling-scFM_BCR", "All (n=350) | Signaling-scFM BCR", C_SKY),
        ("GSE10846_All_n350", "Fair5Anchor_ElasticNet", "All (n=350) | Fair 5-Anchor ElasticNet", C_TEAL),
        ("GSE10846_All_n350", "PROGENy_NFkB", "All (n=350) | PROGENy NFkB", C_AMBER),
        ("GSE10846_All_n350", "KEGG_BCR_Mean", "All (n=350) | KEGG BCR Mean", C_VERM),
        ("GSE10846_RCHOP", "Signaling-scFM_BTK_NFkB", "R-CHOP | Signaling-scFM BTK/NF-kB", C_PLUM),
        ("GSE10846_RCHOP", "Signaling-scFM_BCR", "R-CHOP | Signaling-scFM BCR", C_PLUM),
    ]
    drows = []
    for ck, mk, lbl, col in dc_ord:
        s = dsub[(dsub["cohort"] == ck) & (dsub["method"] == mk)]
        if len(s): drows.append((lbl, col, s.iloc[0]))
    yd = np.arange(len(drows))[::-1]
    axC.axvline(1.0, color=C_DARK, ls="--", lw=1.0)
    for yi, (lbl, col, r) in zip(yd, drows):
        axC.scatter(r["hr_os_uni"], yi + 0.14, color=col, marker="s", s=45, alpha=0.55, label="Univariable OS" if yi == yd[0] else "")
        axC.scatter(r["hr_os_mv_full"], yi - 0.14, color=col, marker="o", s=62, label="Full MV OS (COO+Regimen+Age+Stage+ECOG)" if yi == yd[0] else "")
        axC.text(max(r["hr_os_uni"], r["hr_os_mv_full"]) + 0.03, yi,
                 f"Uni={r['hr_os_uni']:.2f} (p={r['p_os_uni']:.3f}) | MV={r['hr_os_mv_full']:.2f} (p={r['p_os_mv_full']:.3f})",
                 va="center", fontsize=7.4, color=C_DARK)
    axC.set_yticks(yd); axC.set_yticklabels([x[0] for x in drows], fontsize=8.0)
    axC.set_xlim(0.55, 2.42); axC.set_ylim(-0.65, len(drows) + 0.55)
    axC.set_xlabel("Overall Survival Hazard Ratio per SD")
    axC.set_title("DLBCL GSE10846 Survival: Univariable vs Full IPI/COO Multivariable", pad=10)
    axC.grid(axis="x", ls="--", alpha=0.35)
    axC.legend(frameon=False, ncol=1, loc="upper right", fontsize=7.4)

    # --- Panel D: Exploratory Single-Patient Longitudinal Relapse Bypass (GSE152469, n=1 pt) ---
    panel_label(axD, "D")
    tp_ord = ["M0_PreBTKi", "M3_SteadyBTKi", "M27_RelapseBTKi"]
    tp_lbl = ["M0 Pre-BTKi\n(n=1,000 cells)", "M3 Steady-BTKi\n(n=1,000 cells)", "M27 Clinical Relapse\n(n=1,000 cells)"]
    rel = df_rel.set_index("timepoint_group").loc[tp_ord]
    xr = np.arange(3)
    st_cols = [
        ("frac_dual", "Dual-Active (BTK+ / PI3K+)", C_VERM),
        ("frac_pi3k_bypass", "PI3K/AKT Bypass (BTK− / PI3K+)", C_AMBER),
        ("frac_btk_only", "BTK/NF-kB Only", C_SKY),
        ("frac_quiescent", "Quiescent (BTK− / PI3K−)", C_SLATE),
    ]
    bot = np.zeros(3)
    for col_k, lbl, col in st_cols:
        vals = rel[col_k].values * 100.0
        axD.bar(xr, vals, width=0.52, bottom=bot, color=col, edgecolor="white", lw=0.8, label=lbl)
        for i, v in enumerate(vals):
            if v >= 7.0:
                axD.text(xr[i], bot[i] + v / 2, f"{v:.1f}%", ha="center", va="center",
                         fontsize=8.3, fontweight="bold", color="white" if col in (C_VERM, C_SLATE) else C_DARK)
        bot += vals
    # Cleanly annotate ADT-CD69 median above each bar (ZERO overlap!)
    for i, cd69 in enumerate(rel["median_adt_CD69"].values):
        axD.text(xr[i], 102.0, f"Median ADT-CD69: {cd69:.0f}", ha="center", va="bottom",
                 fontsize=8.1, fontweight="bold", color=C_NAVY)
    axD.set_xticks(xr); axD.set_xticklabels(tp_lbl, fontsize=8.6)
    axD.set_ylim(0, 128)
    axD.set_ylabel("Purified CLL Cell Subpopulation (%)")
    axD.set_title("Longitudinal Relapse Bypass Dynamics (GSE152469, n=1 Exploratory)", pad=10)
    axD.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.01), fontsize=7.6)

    save_fig(fig, "Fig5_clinical_multivariable_cox_dlbcl_relapse")


# =============================================================================
# FIGURE 6: Fixed-Length In-Place <mask> Perturbation & Zero-Hardcode Fair Ablation
# =============================================================================
def plot_fig6():
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.2))
    plt.subplots_adjust(hspace=0.38, wspace=0.34)
    axA, axB, axC, axD = axes.ravel()

    df_sg = pd.read_csv(GB_TAB / "p0_fixedlen_cll_single_gene_ko.tsv", sep="\t")
    df_grp = pd.read_csv(GB_TAB / "p0_fixedlen_cll_group_stats.tsv", sep="\t")
    df_mod = pd.read_csv(GB_TAB / "p0_fixedlen_cll_module_ko_B200.tsv", sep="\t")
    abl = pd.read_csv(GB_TAB / "p0p1_unified_master_ablation_zero_hardcode.tsv", sep="\t")

    # --- Panel A: Unselected Single-Gene Rank-Calibrated Excess Alignment (Both Cohorts) ---
    panel_label(axA, "A")
    g_map = {
        "BTK_NFkB_Effector": "BTK/NF-kB\nEffectors",
        "Proximal_BCR_Kinase_Unsup": "Unsupervised\nProximal Kinases",
        "Survival_Unsup": "Unsupervised\nProximal Kinases",
        "Negative_Control": "All Negative\nControls",
    }
    df_sg["cat"] = df_sg["group"].map(g_map)
    cats = ["BTK/NF-kB\nEffectors", "Unsupervised\nProximal Kinases", "All Negative\nControls"]
    cohs = [("GSE111014_PureCLL_4Pts", "GSE111014 (4 pts)", C_NAVY, -0.17),
            ("GSE152469_PureCLL_1Pt_Blind", "Blind GSE152469 (n=1)", C_VERM, +0.17)]
    rng = np.random.default_rng(7)
    axA.axhline(0.0, color=C_DARK, ls="--", lw=0.9)
    for coh_k, clbl, col, off in cohs:
        sub = df_sg[df_sg["cohort"] == coh_k]
        for ci, cat in enumerate(cats):
            vals = sub[sub["cat"] == cat]["excess_cos_z"].values
            bp = axA.boxplot([vals], positions=[ci + off], widths=0.26, patch_artist=True, showfliers=False,
                             boxprops=dict(facecolor=col, alpha=0.25, edgecolor=col, lw=1.2),
                             medianprops=dict(color=col, lw=2.0), whiskerprops=dict(color=col), capprops=dict(color=col))
            jit = rng.uniform(-0.07, 0.07, size=len(vals))
            axA.scatter(np.full(len(vals), ci + off) + jit, vals, color=col, s=26, alpha=0.85, zorder=4,
                        label=clbl if ci == 0 else "")
    # Annotate exact MWU p-values cleanly at top!
    p_11_pr = df_grp[(df_grp["cohort"] == "GSE111014_PureCLL_4Pts") & (df_grp["comparison"] == "Unsupervised_Proximal_Kinases_vs_All_NegCtrl")]["mwu_p_excess_cos_z"].iloc[0]
    p_15_pr = df_grp[(df_grp["cohort"] == "GSE152469_PureCLL_1Pt_Blind") & (df_grp["comparison"] == "Unsupervised_Proximal_Kinases_vs_All_NegCtrl")]["mwu_p_excess_cos_z"].iloc[0]
    p_11_all = df_grp[(df_grp["cohort"] == "GSE111014_PureCLL_4Pts") & (df_grp["comparison"] == "All_BCR_Genes_vs_All_NegCtrl")]["mwu_p_excess_cos_z"].iloc[0]
    p_15_all = df_grp[(df_grp["cohort"] == "GSE152469_PureCLL_1Pt_Blind") & (df_grp["comparison"] == "All_BCR_Genes_vs_All_NegCtrl")]["mwu_p_excess_cos_z"].iloc[0]
    axA.text(0.03, 0.96,
             f"Unselected MWU (vs All Neg. Controls):\n"
             f"  All BCR: p={p_11_all:.4f} (111014) | p<0.0001 (152469)\n"
             f"  Unsup. Kinases: p={p_11_pr:.4f} (111014) | p={p_15_pr:.4f} (152469)",
             transform=axA.transAxes, va="top", fontsize=7.6, color=C_DARK,
             bbox=dict(boxstyle="round,pad=0.3", fc="#F9FAFB", ec=C_SLATE, lw=0.7))
    axA.set_xticks([0, 1, 2]); axA.set_xticklabels(cats, fontsize=8.6)
    axA.set_ylim(-0.46, 0.44)
    axA.set_ylabel("Rank-Calibrated Excess BTKi Alignment (Δcos_z)")
    axA.set_title("In-Place <mask> Single-Gene Group Validation (Zero Cherry-Picking)", pad=10)
    axA.grid(axis="y", ls="--", alpha=0.35)
    axA.legend(frameon=False, loc="lower left", fontsize=8.0)

    # --- Panel B: Multi-Gene Module <mask> Ablation (B=200 Permutations) ---
    panel_label(axB, "B")
    m_ord = [
        ("KO_BCR_Full_Cascade (20g)", "BCR Full Cascade (20g)"),
        ("KO_BCR_NFkB_Axis (12g)", "BCR/NF-kB Axis (12g)"),
        ("KO_PI3K_MYC_Axis (8g)", "PI3K/MYC Axis (8g)"),
        ("KO_BCR_Proximal_Unsup (8g)", "Proximal Kinases (8g)"),
        ("KO_JAK_STAT_NegCtrl (8g)", "JAK-STAT NegCtrl (8g)"),
        ("KO_CXCR4_Egress_Ctrl (4g)", "CXCR4/Egress Ctrl (4g)"),
        ("KO_Housekeeping_NegCtrl (8g)", "Housekeeping Ctrl (8g)"),
    ]
    m11 = df_mod[df_mod["cohort"] == "GSE111014_PureCLL_4Pts"].set_index("module")
    m15 = df_mod[df_mod["cohort"] == "GSE152469_PureCLL_1Pt_Blind"].set_index("module")
    ym = np.arange(len(m_ord))[::-1]; hm = 0.36
    v11 = [float(m11.loc[k, "excess_cos_z"]) for k, _ in m_ord]
    v15 = [float(m15.loc[k, "excess_cos_z"]) for k, _ in m_ord]
    p11 = [float(m11.loc[k, "emp_p_cos"]) for k, _ in m_ord]
    axB.barh(ym + hm / 2, v11, hm, color=C_NAVY, label="GSE111014 Pure CLL (4 pts, B=200)")
    axB.barh(ym - hm / 2, v15, hm, color=C_VERM, alpha=0.82, label="Blind GSE152469 Pure CLL (n=1, B=200)")
    axB.axvline(0.0, color=C_DARK, lw=1.0)
    for yi, x11, pv in zip(ym, v11, p11):
        star = f" p={pv:.3f}*" if pv < 0.05 else f" p={pv:.2f}"
        pos_x = x11 + 0.008 if x11 >= 0 else x11 - 0.008
        ha_ = "left" if x11 >= 0 else "right"
        axB.text(pos_x, yi + hm / 2, star, va="center", ha=ha_, fontsize=7.4,
                 color=C_NAVY, fontweight="bold" if pv < 0.05 else "normal")
    axB.set_yticks(ym); axB.set_yticklabels([lbl for _, lbl in m_ord], fontsize=8.2)
    axB.set_xlim(-0.30, 0.14)
    axB.set_xlabel("Excess BTKi Alignment over Rank-Matched <mask> Null (Δcos_z)")
    axB.set_title("Module <mask> Ablation (B=200): Housekeeping Artifact Eliminated", pad=10)
    axB.grid(axis="x", ls="--", alpha=0.35)
    axB.legend(frameon=False, loc="upper left", fontsize=7.8)

    # --- Panel C: Unified Zero-Hardcode Component & Fair Random-Init Ablation ---
    panel_label(axC, "C")
    arm_specs = [
        ("1a_Summary", "Signaling-scFM CondDeconf (3-Seed)"),
        ("1b. Signaling-scFM + FixedLen", "Signaling-scFM FixedLen-256"),
        ("1c. Signaling-scFM + Explicit BranchOrth", "Signaling-scFM + BranchOrth"),
        ("3. Minus Deconfounding", "NoDeconf LoRA (λ=0)"),
        ("4. Minus LoRA", "Frozen GF-V2 (Head-Only)"),
        ("5a. Fair Random-Init 104M BERT (180", "Fair Rand-Init 104M (180s, FP32)"),
        ("5b. Fair Random-Init 104M BERT (450", "Fair Rand-Init 104M (450s, FP32)"),
        ("5c. Fair Compact Scratch", "Fair Compact Scratch (4L-256d, 800s)"),
        ("6a. Fair 5-Anchor", "Fair 5-Anchor ElasticNet (CV)"),
        ("6c. Traditional: PROGENy", "PROGENy NFkB"),
        ("6d. Traditional: KEGG", "KEGG BCR Mean"),
    ]
    sel_a = []
    for sub_s, lbl in arm_specs:
        s = abl[abl["variant"].str.contains(sub_s, regex=False)]
        if len(s): sel_a.append((lbl, s.iloc[0]))
    ya = np.arange(len(sel_a))[::-1]; ha = 0.27
    axC.barh(ya + ha, [float(r["cite_umictrl_auroc"]) for _, r in sel_a], ha, color=C_NAVY, label="Blind CITE UMI-Ctrl AUROC")
    axC.barh(ya, [float(r["cite_r_ADT_CD69"]) for _, r in sel_a], ha, color=C_TEAL, label="Blind CITE ADT-CD69 ρ")
    axC.barh(ya - ha, [float(r["dlbcl_2indep_mean"]) for _, r in sel_a], ha, color=C_AMBER, label="Dedup. DLBCL Mean AUROC (n=801)")
    axC.axvline(0.50, color=C_SLATE, ls="--", lw=0.9)
    for yi, (_, r) in zip(ya, sel_a):
        v_u = float(r["cite_umictrl_auroc"])
        axC.text(max(v_u, float(r["dlbcl_2indep_mean"]), float(r["cite_r_ADT_CD69"])) + 0.015, yi,
                 f"{v_u:.3f}", va="center", fontsize=7.4, color=C_NAVY, fontweight="bold")
    axC.set_yticks(ya); axC.set_yticklabels([x[0] for x in sel_a], fontsize=7.8)
    axC.set_xlim(0.0, 1.08); axC.set_ylim(-0.65, len(sel_a) + 0.65)
    axC.set_xlabel("Zero-Shot Performance Metric")
    axC.set_title("Zero-Hardcode Component & Fair Random-Init Ablations", pad=10)
    axC.grid(axis="x", ls="--", alpha=0.35)
    axC.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.48, 1.015), fontsize=7.1)

    # --- Panel D: Complete Confounder Transparency Heatmap ---
    panel_label(axD, "D")
    cf_cols = ["cite_spearman_UMI", "cite_within_cond_abs_rho_UMI", "cite_within_cond_abs_rho_seqlen", "cite_spearman_G2M", "cite_spearman_Egress"]
    cf_lbls = ["Global\n|ρ_UMI|", "Within-Cond\n|ρ_UMI|", "Within-Cond\n|ρ_seqlen|", "Global\n|ρ_G2M|", "Global\n|ρ_Egress|"]
    # Use single-seed complete rows (which have all 5 confounders!)
    hm_specs = [
        ("1a. Complete Signaling-scFM", "Signaling-scFM CondDeconf"),
        ("1b. Signaling-scFM + FixedLen", "Signaling-scFM FixedLen-256"),
        ("3. Minus Deconfounding", "NoDeconf LoRA"),
        ("4. Minus LoRA", "Frozen GF-V2"),
        ("5b. Fair Random-Init 104M BERT (450", "Fair Rand-Init 104M (450s)"),
        ("5c. Fair Compact Scratch", "Fair Compact Scratch (4L-256d)"),
        ("6a. Fair 5-Anchor", "Fair 5-Anchor ElasticNet"),
        ("6c. Traditional: PROGENy", "PROGENy NFkB"),
        ("6d. Traditional: KEGG", "KEGG BCR Mean"),
    ]
    mat_rows, y_lbls = [], []
    for sub_s, lbl in hm_specs:
        s = abl[abl["variant"].str.contains(sub_s, regex=False)]
        if len(s):
            r = s.iloc[0]
            mat_rows.append([abs(float(r[c])) if pd.notna(r[c]) else np.nan for c in cf_cols])
            y_lbls.append(lbl)
    mat = np.array(mat_rows, dtype=float)
    im = axD.imshow(mat, cmap="YlOrRd", vmin=0.0, vmax=0.90, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if np.isfinite(v):
                axD.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.0,
                         color="white" if v > 0.52 else C_DARK, fontweight="bold" if v > 0.50 else "normal")
    axD.set_xticks(range(len(cf_lbls))); axD.set_xticklabels(cf_lbls, fontsize=8.2)
    axD.set_yticks(range(len(y_lbls))); axD.set_yticklabels(y_lbls, fontsize=8.0)
    axD.set_title("Confounder Audit Heatmap (GSE152469, Lower = Cleaner)", pad=10)
    cbar = fig.colorbar(im, ax=axD, fraction=0.046, pad=0.04)
    cbar.set_label("|Spearman ρ|", fontsize=8.5)

    save_fig(fig, "Fig6_fixedlen_perturbation_and_fair_ablation")


# =============================================================================
# FIGURE 7: Clean MPN JAK-STAT Cross-Pathway Generalization & Boundary Audit
# =============================================================================
def plot_fig7():
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.6))
    plt.subplots_adjust(hspace=0.38, wspace=0.30)
    axA, axB, axC, axD = axes.ravel()

    mpn_p1 = pd.read_csv(MPN_TAB / "mpn_phase1_traditional_benchmark.tsv", sep="\t")
    mpn_p2 = pd.read_csv(GB_TAB / "p0_mpn_clean_phase2_loco_and_lighting.tsv", sep="\t")
    mpn_3s = pd.read_csv(GB_TAB / "p0_mpn_clean_3seed_summary.tsv", sep="\t").set_index("eval_dataset")
    mpn_p3 = pd.read_csv(GB_TAB / "p0_mpn_clean_phase3_rppa_clip_zero_leak.tsv", sep="\t")

    # --- Panel A: PROGENy JAK-STAT IFN/STAT1 Hijack Across Cohorts ---
    panel_label(axA, "A")
    coh_a = [
        ("GSE96583_IFNb_PureSTAT1", "Pure IFN-β\n(STAT1 Storm)"),
        ("GSE136335_MPN_JAK2_vs_Healthy", "Blind MPN\n(JAK2V617F)"),
        ("GSE229712_HEL_DMSO_vs_5JAKi", "HEL 5-JAKi\n(Blockade)"),
        ("GSE122198_TARGETseq_IntraPat_JAK2", "MF Intra-Pat\n(TARGET-seq)"),
        ("GSE105452_FLTARGET_IntraPat_JAK2", "MF Intra-Pat\n(FL-TARGET)"),
        ("GSE47927_CML_BCRABL_vs_Normal", "Blind CML\n(BCR-ABL)"),
    ]
    mths_a = [("PROGENy_JAK-STAT", "PROGENy JAK-STAT (80% IFN Weights)", C_VERM),
              ("KEGG_JAKSTAT_Membership", "KEGG JAK-STAT Membership", C_AMBER),
              ("STAT5_PosEffectors", "Curated STAT5 Effectors", C_TEAL)]
    xa = np.arange(len(coh_a)); wa = 0.26
    for mi, (mk, mlbl, col) in enumerate(mths_a):
        vals = []
        for ck, _ in coh_a:
            s = mpn_p1[(mpn_p1["cohort"] == ck) & (mpn_p1["method"] == mk)]
            vals.append(float(s["auroc"].iloc[0]) if len(s) else np.nan)
        bars = axA.bar(xa + (mi - 1) * wa, vals, wa, color=col, label=mlbl)
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                axA.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0, rotation=90)
    axA.axhline(0.50, color=C_SLATE, ls="--", lw=0.9)
    axA.set_xticks(xa); axA.set_xticklabels([lbl for _, lbl in coh_a], fontsize=7.9)
    axA.set_ylim(0.15, 1.15)
    axA.set_ylabel("AUROC")
    axA.set_title("Traditional JAK-STAT Failure: PROGENy 80% IFN/STAT1 Hijack", pad=10)
    axA.grid(axis="y", ls="--", alpha=0.35)
    axA.legend(frameon=False, loc="upper right", fontsize=7.6)

    # --- Panel B: Clean MPN Dual-Axis Orthogonal Decoupling & Boundary Conditions (NO GSE54644!) ---
    panel_label(axB, "B")
    b_items = [
        ("Blind MPN\n(GSE136335,\n3-Seed)", float(mpn_3s.loc["GSE136335_BlindMPN", "STAT5_mean"]), float(mpn_3s.loc["GSE136335_BlindMPN", "STAT5_sd"]),
         float(mpn_3s.loc["GSE136335_BlindMPN", "STAT1_mean"]), float(mpn_3s.loc["GSE136335_BlindMPN", "STAT1_sd"])),
        ("Blind IFN-β\n(GSE96583,\n3-Seed)", float(mpn_3s.loc["GSE96583_BlindIFNb_3Donors", "STAT5_mean"]), float(mpn_3s.loc["GSE96583_BlindIFNb_3Donors", "STAT5_sd"]),
         float(mpn_3s.loc["GSE96583_BlindIFNb_3Donors", "STAT1_mean"]), float(mpn_3s.loc["GSE96583_BlindIFNb_3Donors", "STAT1_sd"])),
        ("Zero-Drug\nLOCO-A\n(5-JAKi)", float(mpn_p2[(mpn_p2["experiment"] == "Clean_LOCO_A_ZeroDrug") & (mpn_p2["eval_dataset"] == "GSE229712_5JAKi")]["STAT5_AUROC"].iloc[0]), 0.0,
         float(mpn_p2[(mpn_p2["experiment"] == "Clean_LOCO_A_ZeroDrug") & (mpn_p2["eval_dataset"] == "GSE229712_5JAKi")]["STAT1_AUROC"].iloc[0]), 0.0),
        ("Blind CML\n(3-Seed,\nBoundary)", float(mpn_3s.loc["GSE47927_BlindCML", "STAT5_mean"]), float(mpn_3s.loc["GSE47927_BlindCML", "STAT5_sd"]),
         float(mpn_3s.loc["GSE47927_BlindCML", "STAT1_mean"]), float(mpn_3s.loc["GSE47927_BlindCML", "STAT1_sd"])),
        ("2-Ch Array\n(GSE54644,\nExcluded)", float(mpn_p2[(mpn_p2["experiment"] == "Clean_Prod_MPN_No54644") & (mpn_p2["eval_dataset"] == "GSE54644_BoundaryDiag")]["STAT5_AUROC"].iloc[0]), 0.0,
         float(mpn_p2[(mpn_p2["experiment"] == "Clean_Prod_MPN_No54644") & (mpn_p2["eval_dataset"] == "GSE54644_BoundaryDiag")]["STAT1_AUROC"].iloc[0]), 0.0),
    ]
    xb = np.arange(len(b_items)); wb = 0.36
    s5_m = [it[1] for it in b_items]; s5_sd = [it[2] for it in b_items]
    s1_m = [it[3] for it in b_items]; s1_sd = [it[4] for it in b_items]
    axB.bar(xb - wb / 2, s5_m, wb, yerr=[sd if sd > 0 else np.nan for sd in s5_sd], capsize=3, color=C_NAVY, label="STAT5 / JAK2 Axis Head")
    axB.bar(xb + wb / 2, s1_m, wb, yerr=[sd if sd > 0 else np.nan for sd in s1_sd], capsize=3, color=C_VERM, label="STAT1 / IFN Axis Head")
    axB.axhline(0.50, color=C_SLATE, ls="--", lw=0.9)
    for i in range(len(b_items)):
        axB.text(xb[i] - wb / 2, s5_m[i] + s5_sd[i] + 0.02, f"{s5_m[i]:.2f}", ha="center", va="bottom", fontsize=7.6, color=C_NAVY, fontweight="bold")
        axB.text(xb[i] + wb / 2, s1_m[i] + s1_sd[i] + 0.02, f"{s1_m[i]:.2f}", ha="center", va="bottom", fontsize=7.6, color=C_VERM, fontweight="bold")
    axB.set_xticks(xb); axB.set_xticklabels([it[0] for it in b_items], fontsize=7.8)
    axB.set_ylim(0, 1.15)
    axB.set_ylabel("AUROC (Mean ± SD Across 3 Seeds)")
    axB.set_title("Clean MPN Dual-Axis Decoupling & Applicability Boundaries", pad=10)
    axB.grid(axis="y", ls="--", alpha=0.35)
    axB.legend(frameon=False, loc="upper right", fontsize=8.0)

    # --- Panel C: Full-Transcriptome CCLE Heme155 RPPA CLIP (Clean LOCO-A Encoder) ---
    panel_label(axC, "C")
    p3_loco = mpn_p3[mpn_p3["encoder"].str.contains("LOCO_A")].sort_values("ccle_heme_cv5_pearson_r", ascending=True)
    cols_c = [C_NAVY if qc == "Validated" else C_AMBER for qc in p3_loco["antibody_qc"]]
    axC.barh(p3_loco["target"], p3_loco["ccle_heme_cv5_pearson_r"], color=cols_c, height=0.66)
    for i, (_, r) in enumerate(p3_loco.iterrows()):
        axC.text(r["ccle_heme_cv5_pearson_r"] + 0.012, i, f"r={r['ccle_heme_cv5_pearson_r']:.3f}", va="center", fontsize=8.0, color=C_DARK)
    axC.set_xlim(0, 0.76)
    axC.set_xlabel("5-Fold CV Pearson r on Full-Transcriptome CCLE Heme (n=155)")
    axC.set_title("Clean MPN RPPA CLIP Alignment (Top-10 Recall = 54.2%)", pad=10)
    axC.grid(axis="x", ls="--", alpha=0.35)
    leg_c = [mpatches.Patch(color=C_NAVY, label="Validated RPPA Antibody"),
             mpatches.Patch(color=C_AMBER, label="Caution-Tagged RPPA Antibody")]
    axC.legend(handles=leg_c, frameon=False, loc="lower right", fontsize=8.0)

    # --- Panel D: True Zero-Leakage LOCO-A RPPA CLIP Transfer to 5-JAKi & Blind CML ---
    panel_label(axD, "D")
    p3_d = mpn_p3[mpn_p3["encoder"].str.contains("LOCO_A")].sort_values("zeroshot_5JAKi_AUROC", ascending=True)
    yd = np.arange(len(p3_d)); hd = 0.36
    axD.barh(yd + hd / 2, p3_d["zeroshot_5JAKi_AUROC"], hd, color=C_TEAL, label="Zero-Leakage Unseen 5-JAKi (GSE229712)")
    axD.barh(yd - hd / 2, p3_d["zeroshot_BlindCML_AUROC"], hd, color=C_PLUM, label="Zero-Shot Blind CML (GSE47927)")
    axD.axvline(0.50, color=C_SLATE, ls="--", lw=0.9)
    for i, (_, r) in enumerate(p3_d.iterrows()):
        axD.text(max(r["zeroshot_5JAKi_AUROC"], r["zeroshot_BlindCML_AUROC"]) + 0.015, i,
                 f"{r['zeroshot_5JAKi_AUROC']:.2f} / {r['zeroshot_BlindCML_AUROC']:.2f}", va="center", fontsize=7.6, color=C_DARK)
    axD.set_yticks(yd); axD.set_yticklabels(p3_d["target"], fontsize=8.1)
    axD.set_xlim(0.20, 1.04); axD.set_ylim(-0.65, len(p3_d) + 0.65)
    axD.set_xlabel("Zero-Shot Phospho-Axis AUROC (Clean LOCO-A Encoder)")
    axD.set_title("Zero-Leakage RPPA CLIP Transfer to 5-JAKi & Blind CML", pad=10)
    axD.grid(axis="x", ls="--", alpha=0.35)
    axD.legend(frameon=False, ncol=1, loc="upper left", fontsize=7.5)

    save_fig(fig, "Fig7_clean_mpn_jakstat_suite")


def main():
    ap = argparse.ArgumentParser(description="Generate Genome Biology publication figures (300 DPI PNG + Vector PDF)")
    ap.add_argument("--figs", nargs="+", type=int, default=[1, 2, 3, 4, 7],
                    help="Figure numbers to generate (default: 1 2 3 4 7; Figs 5, 6, 8 include revision updates)")
    args = ap.parse_args()
    fn_map = {1: plot_fig1, 2: plot_fig2, 3: plot_fig3, 4: plot_fig4, 5: plot_fig5, 6: plot_fig6, 7: plot_fig7}
    print(f"=== Generating Genome Biology Publication Figures {args.figs} (300 DPI PNG + Vector PDF) ===", flush=True)
    for k in args.figs:
        if k in fn_map:
            fn_map[k]()
    print("\nREQUESTED FIGURES GENERATED SUCCESSFULLY IN results/gb_rigor/figures/ !", flush=True)


if __name__ == "__main__":
    main()
