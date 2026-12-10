"""
Genome Biology Revision Publication Figures Update (300 DPI PNG + Vector PDF):
  - Updates Fig 5: adds IGHV x Score interaction LRT p=0.00031, Harrell optimism-corrected dC=+0.041,
    CLL-1100 center split (ICGC/US observational vs GCLLSG trial), and External German Meier-Abt 2021 M-CLL TTT!
  - Updates Fig 6: adds Item 4 Multi-Objective Pareto (Strictly UMI+SeqLen-Matched AUROC vs Quiescent Depth FP & HSIC)
    and Item 3 Nested Outer-Holdout LoRA Layer Selection (0% GSE21029 used in selection!)
  - Generates NEW Fig 8:
      * 8A: GSE162461 QuRIE-seq temporal kinetics (0m->2m->6m->60m->180m +/- Ibru) & depth-matched 180m vs 180m+Ibru AUROC
      * 8B: GSE162461 direct RNA -> measured intracellular phospho metacell correlations + steady-state CLIP boundary
      * 8C: GSE311112 12-patient longitudinal trajectories (4 IBS remission vs 8 IBR BTK-mutant relapse; 6/7 paired rebound)
      * 8D: GSE311112 12-patient benchmark, worst-patient floor, and 35-sample within-sample depth FP bias!
"""
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TAB = PROJECT_ROOT / "results" / "gb_rigor" / "tables"
P4_TAB = PROJECT_ROOT / "results" / "phase4_validation" / "tables"
FIG_DIR = PROJECT_ROOT / "results" / "gb_rigor" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.8,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_NAVY   = "#1B365D"
C_BLUE   = "#2563EB"
C_TEAL   = "#0D9488"
C_RED    = "#DC2626"
C_ORANGE = "#D97706"
C_PURPLE = "#7C3AED"
C_GRAY   = "#64748B"
C_LGRAY  = "#CBD5E1"


def panel_lbl(ax, letter):
    ax.text(-0.13, 1.07, letter, transform=ax.transAxes, fontsize=12.5,
            fontweight="bold", va="top", ha="left", color="#0F172A")


def save_fig(fig, stem):
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {stem}.{{png,pdf}}", flush=True)


# =============================================================================
# FIGURE 5 (UPDATED): M-CLL KM + Interaction/Optimism, Center & External Forest,
#                     DLBCL Boundary, & Exploratory Single-Patient Bypass
# =============================================================================
def plot_fig5_updated():
    pat = pd.read_csv(TAB / "p1_cll1100_unified_patient_table.tsv", sep="\t")
    c11 = pd.read_csv(TAB / "p1_cll1100_full_multivariable_cox_fdr.tsv", sep="\t")
    rep = pd.read_csv(TAB / "rev_mcll_multicenter_and_external_meierabt.tsv", sep="\t")
    dlbcl = pd.read_csv(TAB / "p1_dlbcl_3cohort_delong_and_multivariable_cox.tsv", sep="\t")
    rel = pd.read_csv(P4_TAB / "phase4_btki_relapse_dissection.tsv", sep="\t")

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.0))
    plt.subplots_adjust(wspace=0.58, hspace=0.44)

    # --- Panel A: M-CLL KM Curve + Interaction & Optimism Callout ---
    ax = axes[0, 0]
    mcll = pat[pat["ighv_unmut"] == 0].copy()
    med = mcll["Phase3_CLIP_PhosphoAxis"].median()
    hi = mcll[mcll["Phase3_CLIP_PhosphoAxis"] >= med]
    lo = mcll[mcll["Phase3_CLIP_PhosphoAxis"] < med]

    kmf = KaplanMeierFitter()
    kmf.fit(lo["ffs_months"] / 12.0, lo["ffs_event"], label=f"Low CLIP PhosphoAxis (n={len(lo)})")
    kmf.plot_survival_function(ax=ax, ci_show=True, color=C_TEAL, lw=2.1)
    kmf.fit(hi["ffs_months"] / 12.0, hi["ffs_event"], label=f"High CLIP PhosphoAxis (n={len(hi)})")
    kmf.plot_survival_function(ax=ax, ci_show=True, color=C_RED, lw=2.1)

    lr = logrank_test(lo["ffs_months"], hi["ffs_months"], lo["ffs_event"], hi["ffs_event"])
    ax.text(
        0.03, 0.05,
        f"Log-rank p = {lr.p_value:.4f}"
        "\nMV HR = 1.45 (q = 0.0001; TN n=304: 1.43)"
        "\nIGHV×Score Interaction: HR = 1.48, LRT p = 0.00031"
        "\nHarrell Opt-Corr ΔC = +0.041 (95% CI +0.026 to +0.054)",
        transform=ax.transAxes, fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.35", fc="#FFF7ED", ec=C_ORANGE, lw=0.8),
    )
    ax.set_xlabel("Time from sampling (years)")
    ax.set_ylabel("Failure-Free Survival (FFS) probability")
    ax.set_title("M-CLL (n=316, 150 events): Zero-shot CLIP PhosphoAxis")
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 1.03)
    ax.legend(frameon=False, loc="upper right", fontsize=7.4)
    panel_lbl(ax, "A")

    # --- Panel B: Multivariable Forest Plot (CLL-1100 + Centers + External Meier-Abt) ---
    ax = axes[0, 1]

    def get_c11(ep, m):
        r = c11[(c11["endpoint"] == ep) & (c11["method"] == m)].iloc[0]
        return float(r["hr_mv_full"]), float(r["ci95_mv_lo"]), float(r["ci95_mv_hi"]), f"q={r['q_fdr_mv_full']:.4f}"

    def get_rep(coh, st, m):
        r = rep[(rep["cohort"] == coh) & (rep["stratum"] == st) & (rep["method"] == m)].iloc[0]
        return float(r["mv_hr"]), float(r["mv_ci_lo"]), float(r["mv_ci_hi"]), f"p={r['mv_p']:.3f}"

    forest_specs = [
        ("CLL-1100 M-CLL FFS (n=316): CLIP Phos", *get_c11("CLL1100_M-CLL_FFS", "Phase3_CLIP_PhosphoAxis"), C_RED),
        ("CLL-1100 All OS (n=595): CLIP Phos", *get_c11("CLL1100_All_OS", "Phase3_CLIP_PhosphoAxis"), C_RED),
        ("CLL-1100 FFS+Rai≥2 (n=192): CLIP Phos", *get_c11("CLL1100_All_FFS_plusRai", "Phase3_CLIP_PhosphoAxis"), C_ORANGE),
        ("  ICGC Spain M-CLL (Obs, n=162)", *get_rep("CLL1100_ICGC_Spain", "M-CLL", "Phase3_CLIP_PhosphoAxis"), C_BLUE),
        ("  US Centers M-CLL (Obs, n=87): NFkB*", *get_rep("CLL1100_US_Centers_DFCI_NHLBI_UCSD", "M-CLL", "Phase3_CLIP_NFkB_pS536"), C_BLUE),
        ("  GCLLSG Trial M-CLL (n=67)", *get_rep("CLL1100_GCLLSG_Germany", "M-CLL", "Phase3_CLIP_PhosphoAxis"), C_GRAY),
        ("Ext. Meier-Abt All TTT (n=78): NFkB*", *get_rep("External_MeierAbt2021_Germany", "All_TTT", "Phase3_CLIP_NFkB_pS536"), C_PURPLE),
        ("Ext. Meier-Abt M-CLL (n=40): NFkB*", *get_rep("External_MeierAbt2021_Germany", "M-CLL_TTT", "Phase3_CLIP_NFkB_pS536"), C_PURPLE),
        ("CLL-1100 M-CLL: CLIP Prot (Inverted)", *get_c11("CLL1100_M-CLL_FFS", "Phase3_CLIP_CLLProtAxis"), C_TEAL),
        ("CLL-1100 All OS: KEGG BCR (Inverted)", *get_c11("CLL1100_All_OS", "KEGG_BCR_Mean"), C_GRAY),
    ]

    yy = np.arange(len(forest_specs))[::-1]
    ax.axvline(1.0, color="#1E293B", ls="--", lw=1.0)
    for y_pos, (lbl, hr, lo_ci, hi_ci, ptxt, col) in zip(yy, forest_specs):
        ax.errorbar(
            hr, y_pos,
            xerr=[[max(hr - lo_ci, 0.01)], [max(hi_ci - hr, 0.01)]],
            fmt="o", color=col, ecolor=col, elinewidth=1.6, capsize=2.8, markersize=5.5,
        )
        tx = 2.48 if hi_ci > 2.25 else 1.98
        fw = "bold" if col in (C_RED, C_PURPLE) else "normal"
        ax.text(tx, y_pos, f"{hr:.2f} ({ptxt})", va="center", ha="left", fontsize=6.9, color=col, fontweight=fw)

    ax.set_yticks(yy)
    ax.set_yticklabels([x[0] for x in forest_specs], fontsize=7.0)
    ax.set_xlim(0.45, 3.05)
    ax.set_xlabel("Full Multivariable Hazard Ratio per 1 SD (95% CI)")
    ax.set_title("Multivariable Cox PH, Center Stratification & External Replication")
    ax.text(0.02, -0.17, "*CCLE _Caution antibody; Meier-Abt M-CLL univariate HR=1.63 (p=0.037, C=0.634).",
            transform=ax.transAxes, fontsize=6.8, color=C_GRAY, style="italic")
    panel_lbl(ax, "B")

    # --- Panel C: Honest DLBCL Multivariable Boundary ---
    ax = axes[1, 0]
    d_sub = dlbcl[dlbcl["cohort"] == "GSE10846_All_n350"]
    d_rch = dlbcl[dlbcl["cohort"] == "GSE10846_RCHOP"]
    m_ord = [
        ("Signaling-scFM_BCR", "Signaling-scFM BCR (All)"),
        ("Fair5Anchor_ElasticNet", "Fair 5-Anchor ElasticNet (All)"),
        ("PROGENy_NFkB", "PROGENy NFkB (All)"),
        ("KEGG_BCR_Mean", "KEGG BCR (All)"),
    ]
    rows_d = []
    for k, lbl in m_ord:
        r = d_sub[d_sub["method"] == k].iloc[0]
        rows_d.append((lbl, float(r["hr_os_uni"]), float(r["hr_os_mv_full"]), float(r["p_os_mv_full"])))
    r_rc = d_rch[d_rch["method"] == "Signaling-scFM_BCR"].iloc[0]
    rows_d.append(("Signaling-scFM BCR (R-CHOP)", float(r_rc["hr_os_uni"]), float(r_rc["hr_os_mv_full"]), float(r_rc["p_os_mv_full"])))

    yd = np.arange(len(rows_d))[::-1]
    h = 0.34
    ax.axvline(1.0, color="#1E293B", ls="--", lw=1.0)
    ax.barh(yd + h / 2, [x[1] for x in rows_d], height=h, color="#93C5FD", label="Univariable HR")
    ax.barh(yd - h / 2, [x[2] for x in rows_d], height=h, color=C_NAVY, label="Multivariable HR (COO+Regimen+IPI)")
    for y_p, (_, u_hr, m_hr, m_p) in zip(yd, rows_d):
        ax.text(max(u_hr, m_hr) + 0.03, y_p - h / 2, f"MV={m_hr:.2f} (p={m_p:.2f})", va="center", fontsize=7.2, color=C_NAVY)
    ax.set_yticks(yd)
    ax.set_yticklabels([x[0] for x in rows_d], fontsize=7.6)
    ax.set_xlim(0.4, 1.85)
    ax.set_ylim(-0.6, 5.15)
    ax.set_xlabel("Hazard Ratio per 1 SD (GSE10846 DLBCL OS, n=349, 142 deaths)")
    ax.set_title("Honest Boundary: CLL BCR Scores Null Beyond COO+IPI in DLBCL")
    ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=7.2, bbox_to_anchor=(0.5, 1.01))
    panel_lbl(ax, "C")

    # --- Panel D: Exploratory Single-Patient Bypass Quadrant Dynamics ---
    ax = axes[1, 1]
    tps = ["M0_PreBTKi", "M3_SteadyBTKi", "M27_RelapseBTKi"]
    tp_lbls = ["M0 Pre-BTKi\n(CD69=91)", "M3 On-BTKi\n(CD69=4)", "M27 Relapse\n(CD69=121)"]
    sub_r = rel.set_index("timepoint_group").loc[tps]
    x = np.arange(3)
    b1 = sub_r["frac_dual"].values * 100
    b2 = sub_r["frac_pi3k_bypass"].values * 100
    b3 = sub_r["frac_btk_only"].values * 100
    b4 = sub_r["frac_quiescent"].values * 100
    ax.bar(x, b1, width=0.52, color=C_RED, label="Dual Active (BTK+ & PI3K+)")
    ax.bar(x, b2, width=0.52, bottom=b1, color=C_ORANGE, label="PI3K/AKT Bypass (BTK− & PI3K+)")
    ax.bar(x, b3, width=0.52, bottom=b1 + b2, color=C_BLUE, label="BTK/NF-κB Only")
    ax.bar(x, b4, width=0.52, bottom=b1 + b2 + b3, color="#94A3B8", label="Quiescent (Dual−)")
    for xi, (v1, v2) in enumerate(zip(b1, b2)):
        ax.text(xi, v1 / 2, f"{v1:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.0)
        if v2 >= 4.0:
            ax.text(xi, v1 + v2 / 2, f"{v2:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=7.8)
    ax.annotate("4.5× Bypass\nsurge", xy=(1.26, b1[1] + b2[1] / 2), xytext=(1.5, 56),
                arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.3),
                fontsize=7.8, fontweight="bold", color=C_ORANGE)
    ax.set_xticks(x)
    ax.set_xticklabels(tp_lbls, fontsize=7.8)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Purified CLL cell fraction (%)")
    ax.set_title("Exploratory Single-Patient (GSE152469, n=1): Bypass Dynamics")
    ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=7.0, bbox_to_anchor=(0.5, 1.02))
    panel_lbl(ax, "D")

    save_fig(fig, "Fig5_clinical_multivariable_cox_dlbcl_relapse")


# =============================================================================
# FIGURE 6 (UPDATED): Fixed-Length <mask> KO, Pareto HSIC/Matched Audit,
#                     & Strict Nested Outer-Holdout Layer Selection
# =============================================================================
def plot_fig6_updated():
    sg = pd.read_csv(TAB / "p0_fixedlen_cll_single_gene_ko.tsv", sep="\t")
    mod = pd.read_csv(TAB / "p0_fixedlen_cll_module_ko_B200.tsv", sep="\t")
    par = pd.read_csv(TAB / "rev_item4_pareto_deconf_dcor_hsic_matched.tsv", sep="\t")
    nes = pd.read_csv(TAB / "rev_item3_nested_lora_layer_selection.tsv", sep="\t")

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.6))
    plt.subplots_adjust(wspace=0.35, hspace=0.42)

    # --- Panel A: Single-Gene <mask> KO Boxplot + Scatter ---
    ax = axes[0, 0]
    cohorts = [("GSE111014_PureCLL_4Pts", "GSE111014\n(4 pts)", 0), ("GSE152469_PureCLL_1Pt_Blind", "GSE152469\n(Blind n=1)", 1)]
    grp_specs = [
        (["BTK_NFkB_Effector"], "BCR/NF-κB Eff.", C_RED, -0.25),
        (["Proximal_BCR_Kinase_Unsup", "Survival_Unsup"], "Unsup. Prox. Kinases", C_ORANGE, 0.0),
        (["Negative_Control"], "All Neg. Controls", C_GRAY, 0.25),
    ]
    rng = np.random.default_rng(7)
    ax.axhline(0, color="#1E293B", ls="--", lw=0.9)
    for cname, clbl, ci in cohorts:
        sub = sg[sg["cohort"] == cname]
        for gs, glbl, col, off in grp_specs:
            vals = sub[sub["group"].isin(gs)]["excess_cos_z"].values
            xp = ci + off
            ax.boxplot(
                [vals], positions=[xp], widths=0.19, patch_artist=True, showfliers=False,
                medianprops=dict(color="black", lw=1.6),
                boxprops=dict(facecolor=col, alpha=0.30, edgecolor=col),
                whiskerprops=dict(color=col), capprops=dict(color=col),
            )
            jit = rng.uniform(-0.05, 0.05, size=len(vals))
            ax.scatter(np.full(len(vals), xp) + jit, vals, color=col, s=18, zorder=4, alpha=0.85,
                       label=glbl if ci == 0 else None)
    ax.text(0, 0.285, "All BCR p=0.0008\nUnsup. Kinases p=0.0052", ha="center", fontsize=7.2, fontweight="bold", color=C_NAVY)
    ax.text(1.0, 0.285, "All BCR p<0.0001\nUnsup. Kinases p=0.0005", ha="center", fontsize=7.2, fontweight="bold", color=C_NAVY)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([c[1] for c in cohorts], fontsize=8.4)
    ax.set_ylim(-0.46, 0.36)
    ax.set_ylabel("Rank-calibrated excess BTKi alignment (Δcos_z)")
    ax.set_title("Length-Preserving In-Place <mask> Single-Gene KO")
    ax.legend(frameon=False, loc="lower left", fontsize=7.2)
    panel_lbl(ax, "A")

    # --- Panel B: Module <mask> Permutation Z-Scores (B=200) ---
    ax = axes[0, 1]
    mod_ord = [
        "KO_BCR_Full_Cascade (20g)",
        "KO_BCR_NFkB_Axis (12g)",
        "KO_JAK_STAT_NegCtrl (8g)",
        "KO_CXCR4_Egress_Ctrl (4g)",
        "KO_Housekeeping_NegCtrl (8g)",
    ]
    mod_lbls = [
        "BCR Full Cascade (20g)",
        "BCR/NF-κB Axis (12g)",
        "Off-Pathway JAK-STAT",
        "Egress (CXCR4/KLF2)",
        "Housekeeping Controls",
    ]
    y = np.arange(len(mod_ord))[::-1]
    h = 0.35
    m11 = mod[mod["cohort"] == "GSE111014_PureCLL_4Pts"].set_index("module").loc[mod_ord]
    m15 = mod[mod["cohort"] == "GSE152469_PureCLL_1Pt_Blind"].set_index("module").loc[mod_ord]
    ax.axvline(0, color="#1E293B", ls="--", lw=0.9)
    ax.axvline(1.96, color=C_RED, ls=":", lw=1.0, label="Z = +1.96 (p < 0.025)")
    ax.barh(y + h / 2, m11["z_cos_vs_rand"].values, height=h, color=C_BLUE, label="GSE111014 (4 pts)")
    ax.barh(y - h / 2, m15["z_cos_vs_rand"].values, height=h, color=C_TEAL, label="GSE152469 (Blind n=1)")
    for yi, (z1, p1, z2) in zip(y, zip(m11["z_cos_vs_rand"].values, m11["emp_p_cos"].values, m15["z_cos_vs_rand"].values)):
        if z1 > 1.5:
            ax.text(z1 + 0.6, yi + h / 2, f"Z={z1:+.2f} (p={p1:.3f})", va="center", fontsize=6.9, color=C_NAVY, fontweight="bold")
        elif z1 < -0.5:
            ax.text(z1 - 0.6, yi + h / 2, f"{z1:+.1f}", va="center", ha="right", fontsize=6.9, color=C_BLUE)
        if z2 < -5:
            ax.text(z2 - 0.6, yi - h / 2, f"{z2:+.1f}", va="center", ha="right", fontsize=6.9, color=C_TEAL)
    ax.set_yticks(y)
    ax.set_yticklabels(mod_lbls, fontsize=7.6)
    ax.set_xlim(-38, 13.5)
    ax.set_xlabel("Rank-Matched <mask> Permutation Z-score (B = 200)")
    ax.set_title("In-Place <mask> Reverses Housekeeping Artifact")
    ax.legend(frameon=False, loc="upper left", fontsize=7.2)
    panel_lbl(ax, "B")

    # --- Panel C: Multi-Objective Pareto Audit (Matched-Pair AUROC vs HSIC & FP) ---
    ax = axes[1, 0]
    p_keep = [
        ("1b_FixedLen256", "FixedLen-256", C_TEAL, "D", (10, 6)),
        ("1a_CondDeconf_s42", "Signaling-scFM", C_NAVY, "o", (12, -2)),
        ("4_Frozen_GFV2", "Frozen GF-V2", C_BLUE, "s", (-6, -42)),
        ("6a_Fair_5Anchor_ElasticNet", "Fair 5-Anchor EN", C_PURPLE, "^", (-18, -26)),
        ("3_NoDeconf_LoRA", "NoDeconf LoRA\n(OLS=0.953 artifact!)", C_RED, "X", (-90, -38)),
        ("5c_CompactScratch", "Compact Scratch", C_ORANGE, "v", (10, -8)),
        ("5a_Rand104M_180s", "Rand-Init 104M", "#64748B", "v", (10, -10)),
        ("6d_KEGG_BCR_Mean", "KEGG BCR", C_GRAY, "P", (10, 4)),
        ("6c_PROGENy_NFkB", "PROGENy NFkB", "#475569", "P", (10, -4)),
    ]
    p_idx = par.set_index("arm")
    ax.axvspan(-0.02, 0.25, color="#ECFDF5", alpha=0.45, zorder=0)
    ax.annotate("Ideal Pareto\n(High Matched AUROC,\nLow Nonlinear HSIC)", xy=(0.01, 0.895),
                fontsize=6.8, color=C_TEAL, fontweight="bold")
    for k, lbl, col, mk, ofs in p_keep:
        if k not in p_idx.index:
            continue
        r = p_idx.loc[k]
        xv = float(r["within_cond_HSIC_umi"])
        yv = float(r["umi_seqlen_matched_auroc"])
        fp = float(r["quiescent_high_vs_low_umi_fp_auroc"])
        sz = 85 if k in ("1b_FixedLen256", "1a_CondDeconf_s42", "3_NoDeconf_LoRA") else 55
        ax.scatter(xv, yv, s=sz, c=col, marker=mk, edgecolors="black", linewidths=0.7, zorder=5)
        ann = f"{lbl}\n(Mat={yv:.3f}, FP={fp:.2f})"
        arr = dict(arrowstyle="-", color=col, lw=0.7, alpha=0.7) if k in ("1a_CondDeconf_s42", "3_NoDeconf_LoRA", "4_Frozen_GFV2", "6a_Fair_5Anchor_ElasticNet") else None
        fw = "bold" if k in ("1b_FixedLen256", "1a_CondDeconf_s42", "3_NoDeconf_LoRA") else "normal"
        ax.annotate(ann, xy=(xv, yv), xytext=ofs, textcoords="offset points",
                    fontsize=6.5, color=col, arrowprops=arr, fontweight=fw)
    ax.set_xlim(-0.02, 0.44)
    ax.set_ylim(0.34, 0.98)
    ax.set_xlabel("Within-stratum nonlinear dependence: HSIC(s, UMI | Y) ↓")
    ax.set_ylabel("Strictly UMI+SeqLen-Matched Pair AUROC (Zero OLS) ↑")
    ax.set_title("Pareto Audit: NoDeconf Collapses on Matched Pairs (0.725)")
    panel_lbl(ax, "C")

    # --- Panel D: Strict Nested Outer-Holdout LoRA Layer Selection ---
    ax = axes[1, 1]
    l_lbls = ["L0–L3\n(Bottom, 4L)", "L4–L11\n(Mid-Up, 8L)", "L8–L11\n(Top, 4L)", "L0–L11*\n(All, 12L)"]
    x = np.arange(len(l_lbls))
    w = 0.25
    ax.bar(x - w, nes["inner_cv_mean_auroc"].values, width=w, color=C_ORANGE, label="Inner CV Mean (0% GSE21029)")
    ax.bar(x, nes["outer_holdout_GSE21029_auroc"].values, width=w, color=C_NAVY, label="Outer Holdout GSE21029 (17/17 all!)")
    ax.bar(x + w, nes["outer_GSE152469_umi_auroc"].values, width=w, color=C_TEAL, label="Outer Blind GSE152469 (UMI-Ctrl)")
    for xi, (vi, vo, vc) in enumerate(zip(nes["inner_cv_mean_auroc"], nes["outer_holdout_GSE21029_auroc"], nes["outer_GSE152469_umi_auroc"])):
        ax.text(xi - w, vi + 0.012, f"{vi:.2f}", ha="center", fontsize=6.7, color=C_ORANGE, fontweight="bold")
        ax.text(xi, vo + 0.012, f"{vo:.3f}", ha="center", fontsize=6.7, color=C_NAVY, fontweight="bold")
        ax.text(xi + w, vc + 0.012, f"{vc:.3f}", ha="center", fontsize=6.7, color=C_TEAL, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(l_lbls, fontsize=7.8)
    ax.set_ylim(0.55, 1.13)
    ax.set_ylabel("AUROC")
    ax.set_title("Strict Nested Layer Selection (0% GSE21029 in Selection)")
    ax.text(0.02, 0.03,
            "*Inner-CV Winner (L0–L11): Outer GSE21029 = 0.985 (17/17 pairs)\n"
            "Fair Scratch Controls (FP32+warmup): 0.494–0.564 (p < 1e-135)",
            transform=ax.transAxes, fontsize=6.7,
            bbox=dict(boxstyle="round,pad=0.28", fc="#F8FAFC", ec=C_GRAY, lw=0.75))
    ax.legend(frameon=False, loc="upper left", fontsize=7.1)
    panel_lbl(ax, "D")

    save_fig(fig, "Fig6_fixedlen_perturbation_and_fair_ablation")


# =============================================================================
# FIGURE 8 (NEW): GSE162461 QuRIE-seq Intracellular Phospho + GSE311112 12-Patient BTKi
# =============================================================================
def plot_fig8_new_cohorts():
    q_kin = pd.read_csv(TAB / "rev_qurieseq_temporal_kinetics.tsv", sep="\t")
    q_auc = pd.read_csv(TAB / "rev_qurieseq_bcr_and_ibrutinib_auroc.tsv", sep="\t")
    q_cor = pd.read_csv(TAB / "rev_qurieseq_singlecell_phospho_correlations.tsv", sep="\t")
    q_sit = pd.read_csv(TAB / "rev_qurieseq_matched_phosphosite_clip_vs_mrna.tsv", sep="\t")
    g_ben = pd.read_csv(TAB / "rev_gse311112_multipatient_benchmarks_and_pareto.tsv", sep="\t")
    g_trj = pd.read_csv(TAB / "rev_gse311112_sample_qc_and_patient_trajectories.tsv", sep="\t")
    g_grp = pd.read_csv(TAB / "rev_gse311112_ibr_vs_ibs_relapse_and_branches.tsv", sep="\t")

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.8))
    plt.subplots_adjust(wspace=0.36, hspace=0.42)

    # --- Panel A: QuRIE-seq 180m Ibrutinib Blockade vs 6m Kinetic Lag ---
    ax = axes[0, 0]
    m_list = [
        ("Oracle_Meas_p-S6_CLR", "Oracle Meas. p-S6 (Protein)", C_GRAY),
        ("Signaling_scFM_BTK_NFkB", "Signaling-scFM BTK/NF-κB", C_RED),
        ("Signaling_scFM_BCR", "Signaling-scFM BCR", C_NAVY),
        ("Signaling_scFM_FixedLen256", "Signaling-scFM FixedLen-256", C_TEAL),
        ("Fair_5Anchor_ElasticNet", "Fair 5-Anchor ElasticNet", C_PURPLE),
        ("KEGG_BCR_Mean", "KEGG BCR", "#94A3B8"),
        ("PROGENy_NFkB", "PROGENy NFkB", "#CBD5E1"),
    ]
    a180 = q_auc[q_auc["contrast"] == "180min_aIg_vs_180min_Ibru"].set_index("method")
    a6 = q_auc[q_auc["contrast"] == "6min_aIg_vs_0min_aIg_Early"].set_index("method")
    y = np.arange(len(m_list))[::-1]
    h = 0.36
    v180 = [float(a180.loc[k, "auroc_umi_ctrl"]) for k, _, _ in m_list]
    v6 = [float(a6.loc[k, "auroc_umi_ctrl"]) for k, _, _ in m_list]
    ax.axvline(0.5, color="#1E293B", ls="--", lw=0.9)
    ax.barh(y + h / 2, v180, height=h, color=[c for _, _, c in m_list], label="180m aIg vs 180m+Ibru (Depth-Matched)")
    ax.barh(y - h / 2, v6, height=h, color="#E2E8F0", edgecolor="#64748B", lw=0.7, hatch="///", label="6m vs 0m (Biophysical Kinetic Lag)")
    for yi, (v1, (k, _, _)) in zip(y, zip(v180, m_list)):
        p_str = ""
        if k in ("Fair_5Anchor_ElasticNet", "PROGENy_NFkB", "KEGG_BCR_Mean"):
            pv = float(a180.loc[k, "delong_p_vs_scFM"])
            p_str = f" (p={pv:.1e})"
        fw = "bold" if k.startswith("Signaling_scFM") else "normal"
        ax.text(v1 + 0.008, yi + h / 2, f"{v1:.3f}{p_str}", va="center", fontsize=6.8, fontweight=fw, color="#0F172A")
    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl, _ in m_list], fontsize=7.5)
    ax.set_xlim(0.35, 0.85)
    ax.set_ylim(-1.45, 7.55)
    ax.set_xlabel("UMI-Controlled AUROC (GSE162461 QuRIE-seq, n=7,447 B cells)")
    ax.set_title("QuRIE-seq: 180m Ibrutinib Blockade vs 6m Kinetic Lag")
    ax.text(0.02, 0.025,
            "6m Oracle Prox. Phospho = 0.973 vs RNA = 0.45–0.55 (empirical sub-10-min biophysical lag)",
            transform=ax.transAxes, fontsize=6.6,
            bbox=dict(boxstyle="round,pad=0.25", fc="#FFF7ED", ec=C_ORANGE, lw=0.75))
    ax.legend(frameon=False, loc="upper center", ncol=1, fontsize=6.9, bbox_to_anchor=(0.56, 1.01))
    panel_lbl(ax, "A")

    # --- Panel B: QuRIE-seq Direct RNA -> Measured Intracellular Phospho Metacell r ---
    ax = axes[0, 1]
    sub_c = q_cor[q_cor["subset"] == "Propagated_0m_60m_180m_Ibru"].pivot(
        index="measured_target", columns="rna_method", values="mc_pearson_r"
    )
    t_rows = [
        ("CLR_p-S6", "Meas. p-S6"),
        ("CLR_p-Erk1/2", "Meas. p-Erk1/2"),
        ("CLR_p-Akt", "Meas. p-Akt"),
        ("Meas_Downstream_BCR_Phospho", "Downstream\nPhospho"),
    ]
    x = np.arange(len(t_rows))
    w = 0.18
    bars_spec = [
        ("Signaling_scFM_BCR", "Phase 2 Signaling-scFM", C_NAVY, -1.5),
        ("Fair_5Anchor_ElasticNet", "Fair 5-Anchor EN", C_PURPLE, -0.5),
        ("PROGENy_NFkB", "PROGENy NFkB", C_ORANGE, 0.5),
        ("KEGG_BCR_Mean", "KEGG BCR", C_GRAY, 1.5),
    ]
    ax.axhline(0.0, color="#1E293B", lw=0.9)
    for k, lbl, col, dx in bars_spec:
        vals = [float(sub_c.loc[t, k]) for t, _ in t_rows]
        ax.bar(x + dx * w, vals, width=w, color=col, label=lbl)
    ax.text(
        0.03, 0.03,
        "Matched Bulk CCLE CLIP (steady-state -> 3h acute):\n"
        "  Rescues p-Erk1/2 (r=+0.704 vs mRNA +0.019),\n"
        "  p-p65 (+0.380), p-TOR (+0.264); inverts acute\n"
        "  p-S6/p-Akt (15-site mean r=-0.086 vs mRNA -0.132)",
        transform=ax.transAxes, fontsize=6.7,
        bbox=dict(boxstyle="round,pad=0.28", fc="#F8FAFC", ec=C_BLUE, lw=0.75),
    )
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in t_rows], fontsize=7.8)
    ax.set_ylim(-1.02, 0.56)
    ax.set_ylabel("Metacell Pearson r (RNA-only vs Measured Phospho)")
    ax.set_title("QuRIE-seq: Direct RNA -> Intracellular Phospho Tracking")
    ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=6.9)
    panel_lbl(ax, "B")

    # --- Panel C: GSE311112 12-Patient Longitudinal Trajectories ---
    ax = axes[1, 0]
    for pt, gdf in g_trj.groupby("patient_id"):
        grp = gdf["group"].iloc[0]
        col = C_TEAL if grp == "IBS" else C_RED
        sg_df = gdf.sort_values("tp_ord")
        ax.plot(sg_df["tp_ord"].values, sg_df["Signaling_scFM_CondDeconf"].values,
                color=col, alpha=0.30, lw=1.1, marker="o", markersize=3.5)
    for grp, col, lbl in [
        ("IBS", C_TEAL, "Sensitive IBS (n=4): Base -> 3yr -> 5yr"),
        ("IBR", C_RED, "Resistant IBR (n=8): Base -> BTK-C481S -> Relapse"),
    ]:
        sg_df = g_grp[g_grp["group"] == grp].sort_values("tp_ord")
        sem = sg_df["bcr_sd"].values / np.sqrt(np.maximum(sg_df["n_patients"].values, 1))
        ax.errorbar(sg_df["tp_ord"].values, sg_df["bcr_mean"].values, yerr=sem,
                    color=col, lw=2.5, marker="s", markersize=6.5, capsize=4, label=lbl, zorder=5)
    ax.annotate("6/7 paired IBR pts\nrebound at relapse!", xy=(2.0, 1.285), xytext=(1.22, 1.54),
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.3),
                fontsize=7.4, fontweight="bold", color=C_RED)
    ax.annotate("Sustained suppression\n(4/4 IBS pts)", xy=(2.0, 1.15), xytext=(1.08, 0.90),
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.3),
                fontsize=7.4, fontweight="bold", color=C_TEAL)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["Baseline\n(Pre-BTKi)", "3yr (IBS) /\nBTK Clone (IBR)", "5yr Remission (IBS) /\nClinical Relapse (IBR)"], fontsize=7.6)
    ax.set_ylim(0.80, 1.72)
    ax.set_ylabel("Signaling-scFM BCR Score (Purified Clonal CLL)")
    ax.set_title("GSE311112 (12 Patients, 35 Samples): Multi-Patient Trajectories")
    ax.legend(frameon=False, loc="lower left", fontsize=7.0)
    panel_lbl(ax, "C")

    # --- Panel D: GSE311112 Cross-Patient Floor & Relapse Discrimination ---
    ax = axes[1, 1]
    b_rows = [
        ("Signaling_scFM_FixedLen256", "FixedLen-256"),
        ("Signaling_scFM_CondDeconf", "Signaling-scFM"),
        ("Phase3_CLIP_Core5_Phospho", "Phase 3 CLIP Core-5"),
        ("Ablation_NoDeconf_LoRA", "NoDeconf LoRA*"),
        ("Fair_5Anchor_ElasticNet", "Fair 5-Anchor EN"),
        ("KEGG_BCR_Mean", "KEGG BCR"),
        ("PROGENy_NFkB", "PROGENy NFkB"),
    ]
    b_idx = g_ben.set_index("method")
    y = np.arange(len(b_rows))[::-1]
    h = 0.25
    v_umi = [float(b_idx.loc[k, "ibs_sup_umi_auroc"]) for k, _ in b_rows]
    v_min = [float(b_idx.loc[k, "ibs_per_pt_umi_min"]) for k, _ in b_rows]
    v_pt = [float(b_idx.loc[k, "ibr_rel_vs_ibs_rem_pt_auroc_8v4"]) for k, _ in b_rows]
    ax.axvline(0.5, color="#1E293B", ls="--", lw=0.9)
    ax.barh(y + h, v_umi, height=h, color=C_NAVY, label="IBS Suppression UMI-Ctrl (4 pts)")
    ax.barh(y, v_min, height=h, color=C_TEAL, label="IBS Worst-Patient Floor (min of 4 pts)")
    ax.barh(y - h, v_pt, height=h, color=C_ORANGE, label="IBR Relapse vs IBS Remission (8 vs 4 pts)")
    for yi, (vu, vm, vp) in zip(y, zip(v_umi, v_min, v_pt)):
        ax.text(vu + 0.012, yi + h, f"{vu:.2f}", va="center", fontsize=6.6, color=C_NAVY, fontweight="bold")
        ax.text(vm + 0.012, yi, f"{vm:.2f}", va="center", fontsize=6.6, color=C_TEAL, fontweight="bold")
        ax.text(vp + 0.012, yi - h, f"{vp:.2f}", va="center", fontsize=6.6, color=C_ORANGE, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels([l for _, l in b_rows], fontsize=7.5)
    ax.set_xlim(0.18, 1.15)
    ax.set_ylim(-1.65, 7.65)
    ax.set_xlabel("AUROC (High-Depth 10x 5′ GEX, med UMI ≈ 3,500–4,300)")
    ax.set_title("GSE311112: Cross-Patient Floor & Relapse Discrimination")
    ax.text(0.02, 0.025,
            "*NoDeconf: worst 35-sample depth FP bias (0.884, dCor=0.614). ElasticNet drops to 0.493 on pt_3.",
            transform=ax.transAxes, fontsize=6.6,
            bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec=C_GRAY, lw=0.75))
    ax.legend(frameon=False, loc="upper center", ncol=1, fontsize=6.8, bbox_to_anchor=(0.58, 1.01))
    panel_lbl(ax, "D")

    save_fig(fig, "Fig8_qurieseq_phospho_and_12pt_btki_validation")


if __name__ == "__main__":
    plot_fig5_updated()
    plot_fig6_updated()
    plot_fig8_new_cohorts()
    print("ALL REVISION FIGURES RENDERED SUCCESSFULLY!", flush=True)
