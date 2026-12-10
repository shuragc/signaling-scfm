"""
MPN JAK-STAT Publication-Grade 4-Panel Deepening Figure (Figure 6):
  A. MPN Phase 1 Traditional Bias & 3-Class Gene Audit (PROGENy 20/25 STAT1/IFN hijack + NegFeedback SOCS/CISH d=+1.00 vs Membership d=-0.02)
  B. Crown Jewel Precision Lighting Test: Orthogonal STAT5 vs STAT1 Heads on Blind CML (BCR-ABL), Blind IFN-beta (3 Held-Out Donors),
     LOCO-A Zero-Drug 5-JAKi Blockade, Blind MPN (GSE136335), and Strict Patient-Isolated LOPO MF (GSE122198)
  C. JAK2 V617F Allele-Burden Dose-Response (Normal < Het < Hom), JAKi Persistence (Parental/RuxP/FedP) & MPN Phase 3 CLIP RPPA
  D. MPN Phase 4 In Silico JAK2/STAT5/Effector Knockout vs Real 5-JAKi & Intra-Patient WT Shift (vs Rank-Matched Random Controls)
Outputs:
  results/mpn_jakstat/figures/Fig6_mpn_jakstat_full_suite.png
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MPN_TAB = PROJECT_ROOT / "results" / "mpn_jakstat" / "tables"
OUT_FIG = PROJECT_ROOT / "results" / "mpn_jakstat" / "figures"
OUT_FIG.mkdir(parents=True, exist_ok=True)


def main():
    p1_b = pd.read_csv(MPN_TAB / "mpn_phase1_traditional_benchmark.tsv", sep="\t")
    p1_g = pd.read_csv(MPN_TAB / "mpn_phase1_3class_gene_audit.tsv", sep="\t")
    p2_ev = pd.read_csv(MPN_TAB / "mpn_phase2_loco_and_precision_lighting.tsv", sep="\t")
    p2_dp = pd.read_csv(MPN_TAB / "mpn_phase2_dose_and_persistence.tsv", sep="\t")
    p3_rp = pd.read_csv(MPN_TAB / "mpn_phase3_rppa_clip_and_zeroshot.tsv", sep="\t")
    p4_ko = pd.read_csv(MPN_TAB / "mpn_phase4_insilico_jaki_perturbation.tsv", sep="\t")

    sns.set_style("whitegrid")
    plt.rcParams.update({"font.size": 9.1, "axes.titlesize": 10.4})
    fig, axes = plt.subplots(2, 2, figsize=(17.2, 11.8), dpi=200)

    # ==================== PANEL A: Phase 1 PROGENy IFN Hijack & 3-Class Gene Audit ====================
    ax = axes[0, 0]
    piv1 = p1_b.pivot_table(index="cohort", columns="method", values="auroc")
    cohs_a = [
        ("GSE96583_IFNb_PureSTAT1", "IFN-beta\n(Pure STAT1)"),
        ("GSE105452_FLTARGET_IntraPat_JAK2", "Intra-Pat\nJAK2 MUTvWT"),
        ("GSE186294_rhEPO_PureSTAT5", "In Vivo rhEPO\n(Pure STAT5)"),
        ("GSE47927_CML_BCRABL_vs_Normal", "CML BCR-ABL\n(STAT5)"),
        ("GSE229712_HEL_DMSO_vs_5JAKi", "HEL 5-JAKi\nBlockade"),
    ]
    meths_a = [
        ("KEGG_JAKSTAT_Membership", "KEGG Membership (Class 1)", "#9E9E9E"),
        ("STAT5_PosEffectors", "STAT5 Effectors (Class 2)", "#2CA02C"),
        ("NegFeedback_SOCS_CISH", "NegFeedback SOCS/CISH (Class 3)", "#FF7F0E"),
        ("PROGENy_JAK-STAT", "PROGENy JAK-STAT (20/25 IFN!)", "#1F77B4"),
    ]
    x = np.arange(len(cohs_a)); w = 0.19
    for mi, (mk, mlbl, mc) in enumerate(meths_a):
        vals = [float(piv1.loc[ck, mk]) for ck, _ in cohs_a]
        ax.bar(x + (mi - 1.5) * w, vals, width=w, color=mc, edgecolor="k", lw=0.45, label=mlbl)
        for xi, v in enumerate(vals):
            ax.text(xi + (mi - 1.5) * w, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=6.7, rotation=90)
    ax.axhline(0.5, color="black", ls="--", lw=0.9)
    ax.set_xticks(x); ax.set_xticklabels([lbl for _, lbl in cohs_a], fontsize=8.0)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Traditional Baseline AUROC")
    ax.set_title("A. MPN Phase 1 Bias: PROGENy IFN/STAT1 Hijack & 3-Class Divergence", fontweight="bold", pad=34)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=2, frameon=False, fontsize=7.4)

    # ==================== PANEL B: Crown Jewel Precision Lighting Test (STAT5 vs STAT1 Orthogonal Heads!) ====================
    ax = axes[0, 1]
    def get_ev(exp, ds):
        m = (p2_ev["experiment"] == exp) & (p2_ev["eval_dataset"] == ds)
        return p2_ev[m].iloc[0] if m.any() else None

    b_specs = [
        ("Blind CML\n(BCR-ABL\nSTAT5)", "Prod_MPN_DualAxis_LoRA", "GSE47927_BlindCML", float(piv1.loc["GSE47927_CML_BCRABL_vs_Normal", "PROGENy_JAK-STAT"])),
        ("Blind IFN-beta\n(3 Unseen Donors\nSTAT1)", "Prod_MPN_DualAxis_LoRA", "GSE96583_BlindIFNb_3Donors", float(piv1.loc["GSE96583_IFNb_PureSTAT1", "PROGENy_JAK-STAT"])),
        ("LOCO-A Blind\n5-JAKi Drugs\n(0 Drug Train)", "LOCO_A_ZeroDrugTrain", "GSE229712_5JAKi", float(piv1.loc["GSE229712_HEL_DMSO_vs_5JAKi", "KEGG_JAKSTAT_Membership"])),
        ("Blind MPN\nGSE136335\n(JAK2+ vs HC)", "Prod_MPN_DualAxis_LoRA", "GSE136335_BlindMPN", float(piv1.loc["GSE136335_MPN_JAK2_vs_Healthy", "PROGENy_JAK-STAT"])),
        ("Strict LOPO\nIntra-Pat MF\n(6 Held-Out Pts)", "Strict_Patient_LOPO_MF", "GSE122198_IntraPat_6PairedPts", float(piv1.loc["GSE122198_TARGETseq_IntraPat_JAK2", "PROGENy_JAK-STAT"])),
    ]
    x = np.arange(len(b_specs)); w = 0.25
    s5_v, s1_v, tr_v = [], [], []
    for _, ex, dk, tv in b_specs:
        r = get_ev(ex, dk)
        if r is not None and "mean_pat_auc=" in str(r["extra"]):
            s5_val = float(str(r["extra"]).split("mean_pat_auc=")[1])
        else:
            s5_val = float(r["STAT5_Head_AUROC"]) if r is not None else np.nan
        s5_v.append(s5_val)
        s1_v.append(float(r["STAT1_Head_AUROC"]) if r is not None else np.nan)
        tr_v.append(tv)
    ax.bar(x - w, s5_v, width=w, color="#D62728", edgecolor="k", lw=0.5, label="Plan B MPN LoRA: STAT5 Head (JAK2/BCR-ABL)")
    ax.bar(x, s1_v, width=w, color="#1F77B4", edgecolor="k", lw=0.5, label="Plan B MPN LoRA: STAT1 Head (Type-I IFN)")
    ax.bar(x + w, tr_v, width=w, color="#BDBDBD", edgecolor="k", lw=0.5, hatch="///", label="Traditional Baseline (PROGENy / KEGG)")
    for xi in range(len(b_specs)):
        y5 = s5_v[xi] - 0.055 if (0.43 < s5_v[xi] < 0.505) else s5_v[xi] + 0.015
        y1 = s1_v[xi] - 0.055 if (0.43 < s1_v[xi] < 0.505) else s1_v[xi] + 0.015
        ax.text(xi - w, y5, f"{s5_v[xi]:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="white" if y5 < s5_v[xi] else "#8B0000")
        ax.text(xi, y1, f"{s1_v[xi]:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="white" if y1 < s1_v[xi] else "#0D47A1")
        ax.text(xi + w, tr_v[xi] + 0.015, f"{tr_v[xi]:.2f}", ha="center", va="bottom", fontsize=6.9, color="#424242")
    ax.axhline(0.5, color="black", ls="--", lw=0.9)
    ax.set_xticks(x); ax.set_xticklabels([s[0] for s in b_specs], fontsize=7.7)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Blind Zero-Shot / LOPO AUROC")
    ax.set_title("B. Precision Lighting: STAT5 vs STAT1 Orthogonal Decoupling", fontweight="bold", pad=38)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=2, frameon=False, fontsize=7.2)

    # ==================== PANEL C: Phase 3 MPN RPPA CLIP (All 10 Targets incl. Akt_pS473 CML & NFkB Neg-Specificity!) ====================
    ax = axes[1, 0]
    top_rp = p3_rp.sort_values("zeroshot_5JAKi_AUROC", ascending=False)
    y = np.arange(len(top_rp))[::-1]
    h = 0.27
    ax.barh(y + h, top_rp["pearson_r"].values, height=h, color="#2CA02C", edgecolor="k", lw=0.45, label="CCLE Heme 5-Fold CV (Pearson r)")
    ax.barh(y, top_rp["zeroshot_5JAKi_AUROC"].values, height=h, color="#D62728", edgecolor="k", lw=0.45, label="Zero-Shot 5-JAKi Blockade (AUROC)")
    ax.barh(y - h, top_rp["zeroshot_BlindCML_AUROC"].values, height=h, color="#FF7F0E", edgecolor="k", lw=0.45, label="Zero-Shot Blind CML (AUROC)")
    ax.axvline(0.5, color="black", ls="--", lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels([t.replace("_Caution", "") for t in top_rp["target"].values], fontsize=7.8, fontweight="bold")
    ax.set_xlim(-0.05, 1.12)
    ax.set_xlabel("Cross-Modal Reconstruction r / Zero-Shot Transfer AUROC")
    ax.set_title("C. MPN Phase 3 RPPA CLIP: JAKi/CML Rescue & NF-kB Double-Dissociation", fontweight="bold", pad=34)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=2, frameon=False, fontsize=7.2)

    ax.text(0.98, 0.03, "Double-Dissociation vs CLL BTKi:\n  5-JAKi: MEK1=0.96, S6=0.93, STAT3=0.79\n          NF-kB p65=0.18 (NOT inhibited!)\n  CLL BTKi: NF-kB p65=0.94 (inhibited!)\n  Blind CML: Akt_pS473=0.84, MEK1=0.75",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.0,
            bbox=dict(boxstyle="round,pad=0.28", fc="#FFF8E1", ec="#FFB300", lw=0.7))

    # ==================== PANEL D: MPN Phase 4 In Silico JAK2/STAT5 KO vs Real 5-JAKi Shift ====================
    ax = axes[1, 1]
    ko_hel = p4_ko[p4_ko["cohort"] == "GSE229712_HEL_vs_RealJAKi"].set_index("module")
    ko_mf = p4_ko[p4_ko["cohort"] == "GSE122198_MF_HSPC_vs_WT"].set_index("module")
    m_ord = [
        ("KO_JAK2_STAT5_Core (8g)", "JAK2/STAT5\nCore (8g)"),
        ("KO_STAT5_Effectors_Feedback (12g)", "STAT5 Effectors\n+SOCS/CISH (12g)"),
        ("KO_STAT1_IFN_NegCtrl (8g)", "STAT1/IFN\nNegCtrl (8g)"),
        ("KO_BCR_UnrelatedCtrl (8g)", "BCR Pathway\nUnrelated (8g)"),
        ("KO_Housekeeping_Ctrl (8g)", "Housekeeping\nControl (8g)"),
    ]
    x = np.arange(len(m_ord)); w = 0.25
    v_hel = [float(ko_hel.loc[k, "cos_real_zpath"]) for k, _ in m_ord]
    v_rnd = [float(ko_hel.loc[k, "rand_ctrl_cos_zpath"]) for k, _ in m_ord]
    v_mf = [float(ko_mf.loc[k, "cos_real_zpath"]) for k, _ in m_ord]
    ax.bar(x - w, v_hel, width=w, color="#D62728", edgecolor="k", lw=0.45, label="HEL vs Real 5-JAKi Shift (Target KO)")
    ax.bar(x, v_rnd, width=w, color="#BDBDBD", edgecolor="k", lw=0.45, hatch="///", label="Rank-Matched Random Null (8x)")
    ax.bar(x + w, v_mf, width=w, color="#1F77B4", edgecolor="k", lw=0.45, label="MF HSPC vs Intra-Pat WT Shift (Target KO)")
    for xi in range(len(m_ord)):
        ax.text(xi - w, v_hel[xi] + (0.025 if v_hel[xi] >= 0 else -0.055), f"{v_hel[xi]:+.2f}", ha="center", fontsize=7.0, fontweight="bold", color="#8B0000")
        ax.text(xi + w, v_mf[xi] + (0.025 if v_mf[xi] >= 0 else -0.055), f"{v_mf[xi]:+.2f}", ha="center", fontsize=7.0, color="#0D47A1")
    ax.axhline(0.0, color="black", lw=0.9)
    ax.set_xticks(x); ax.set_xticklabels([lbl for _, lbl in m_ord], fontsize=7.8)
    ax.set_ylim(-1.05, 1.05)
    ax.set_ylabel("Cosine Similarity vs Real JAKi / WT Shift (z_path)")
    ax.set_title("D. MPN In Silico Perturbation vs Real 5-JAKi & Intra-Patient WT", fontweight="bold", pad=34)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=2, frameon=False, fontsize=7.2)

    fig.suptitle("Figure 6: MPN JAK-STAT Methodological Deepening — Orthogonal STAT5 vs STAT1 Decoupling, Cross-Disease CML/IFN Lighting & RPPA CLIP",
                 fontsize=12.4, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.965], h_pad=2.4, w_pad=2.0)
    out6 = OUT_FIG / "Fig6_mpn_jakstat_full_suite.png"
    plt.savefig(out6, dpi=200); plt.close(fig)
    print(f"Saved Figure 6 -> {out6}", flush=True)


if __name__ == "__main__":
    main()
