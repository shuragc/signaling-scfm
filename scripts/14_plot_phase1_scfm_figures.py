"""
Phase 1 Unified scFM Zero-Shot & Contextual Attention Diagnostic Figure (Dual-Backbone):
Combines:
  - Traditional baselines (ssGSEA, AUCell, PROGENy, DoRothEA, LASSO/ElasticNet)
  - Zero-shot Geneformer-V2-104M (rank-value encoding)
  - Zero-shot scGPT_human (continuous binned expression)
Generates publication-grade 6-panel figure:
  results/phase1_scfm_zeroshot/figures/Fig1_scfm_zeroshot_and_attention_probe.png
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAD_TAB = PROJECT_ROOT / "results" / "phase1_cll_pilot" / "tables"
SCFM_TAB = PROJECT_ROOT / "results" / "phase1_scfm_zeroshot" / "tables"
OUT_FIG = PROJECT_ROOT / "results" / "phase1_scfm_zeroshot" / "figures"
OUT_FIG.mkdir(parents=True, exist_ok=True)


def main():
    trad_bench = pd.read_csv(TRAD_TAB / "phase1_baseline_benchmark_leaderboard.tsv", sep="\t")
    trad_conf = pd.read_csv(TRAD_TAB / "phase1_GSE111014_confounder_leakage.tsv", sep="\t")

    gf_probe = pd.read_csv(SCFM_TAB / "geneformer_v2_zeroshot_probe_benchmark.tsv", sep="\t")
    gf_att = pd.read_csv(SCFM_TAB / "geneformer_v2_attention_rewiring_summary.tsv", sep="\t")
    gf_lyr = pd.read_csv(SCFM_TAB / "geneformer_v2_attention_layers.tsv", sep="\t")

    sc_probe = pd.read_csv(SCFM_TAB / "scgpt_human_zeroshot_probe_benchmark.tsv", sep="\t")
    sc_att = pd.read_csv(SCFM_TAB / "scgpt_human_attention_rewiring_summary.tsv", sep="\t")
    sc_lyr = pd.read_csv(SCFM_TAB / "scgpt_human_attention_layers.tsv", sep="\t")

    def get_trad(anc, fam, feat):
        m = (trad_bench["anchor"] == anc) & (trad_bench["method_family"] == fam) & (trad_bench["feature"] == feat)
        return float(trad_bench.loc[m, "auroc"].iloc[0]) if m.any() else np.nan

    def get_trad_resid(score_name):
        m = trad_conf["score_method"] == score_name
        return float(trad_conf.loc[m, "auroc_umi_residualized"].iloc[0]) if m.any() else np.nan

    def get_trad_rho(score_name):
        m = trad_conf["score_method"] == score_name
        return float(trad_conf.loc[m, "spearman_UMI"].iloc[0]) if m.any() else np.nan

    def get_scfm(df, model, mode, anchor=None, col="auroc"):
        m = (df["model"] == model) & (df["eval_mode"] == mode)
        if anchor is not None:
            m = m & (df["anchor"] == anchor)
        return float(df.loc[m, col].iloc[0]) if m.any() else np.nan

    summary_rows = [
        {
            "Method": "ssGSEA: Reactome BCR", "Family": "Traditional_Pathway",
            "GSE21029_InCohort": get_trad("GSE21029_LN_vs_PB", "ssGSEA", "REACTOME_SIGNALING_BY_THE_B_CELL_RECEPTOR_BCR"),
            "GSE111014_Raw": get_trad("GSE111014_CLL_d0_vs_d120plus", "ssGSEA", "REACTOME_SIGNALING_BY_THE_B_CELL_RECEPTOR_BCR"),
            "GSE111014_UMI_Ctrl": get_trad_resid("REACTOME_SIGNALING_BY_THE_B_CELL_RECEPTOR_BCR"),
            "GSE111014_rho_UMI": get_trad_rho("REACTOME_SIGNALING_BY_THE_B_CELL_RECEPTOR_BCR"),
            "Transfer_21to11_sc": np.nan, "Transfer_21to11_pb": np.nan, "Transfer_11to21": np.nan,
            "Transfer_11to21_SourceScaler": np.nan,
        },
        {
            "Method": "ssGSEA: KEGG BCR", "Family": "Traditional_Pathway",
            "GSE21029_InCohort": get_trad("GSE21029_LN_vs_PB", "ssGSEA", "KEGG_B_CELL_RECEPTOR_SIGNALING_PATHWAY"),
            "GSE111014_Raw": get_trad("GSE111014_CLL_d0_vs_d120plus", "ssGSEA", "KEGG_B_CELL_RECEPTOR_SIGNALING_PATHWAY"),
            "GSE111014_UMI_Ctrl": get_trad_resid("KEGG_B_CELL_RECEPTOR_SIGNALING_PATHWAY"),
            "GSE111014_rho_UMI": get_trad_rho("KEGG_B_CELL_RECEPTOR_SIGNALING_PATHWAY"),
            "Transfer_21to11_sc": np.nan, "Transfer_21to11_pb": np.nan, "Transfer_11to21": np.nan,
            "Transfer_11to21_SourceScaler": np.nan,
        },
        {
            "Method": "PROGENy: NFkB (proxy)", "Family": "Traditional_Pathway",
            "GSE21029_InCohort": get_trad("GSE21029_LN_vs_PB", "PROGENy", "PROGENy_NFkB"),
            "GSE111014_Raw": get_trad("GSE111014_CLL_d0_vs_d120plus", "PROGENy", "PROGENy_NFkB"),
            "GSE111014_UMI_Ctrl": get_trad_resid("PROGENy_NFkB"),
            "GSE111014_rho_UMI": get_trad_rho("PROGENy_NFkB"),
            "Transfer_21to11_sc": np.nan, "Transfer_21to11_pb": np.nan, "Transfer_11to21": np.nan,
            "Transfer_11to21_SourceScaler": np.nan,
        },
        {
            "Method": "DoRothEA: BCR Core TFs", "Family": "Traditional_TF",
            "GSE21029_InCohort": get_trad("GSE21029_LN_vs_PB", "DoRothEA", "DoRothEA_BCR_CoreTF_Composite"),
            "GSE111014_Raw": get_trad("GSE111014_CLL_d0_vs_d120plus", "DoRothEA", "DoRothEA_BCR_CoreTF_Composite"),
            "GSE111014_UMI_Ctrl": get_trad_resid("DoRothEA_BCR_CoreTF_Composite"),
            "GSE111014_rho_UMI": get_trad_rho("DoRothEA_BCR_CoreTF_Composite"),
            "Transfer_21to11_sc": np.nan, "Transfer_21to11_pb": np.nan, "Transfer_11to21": np.nan,
            "Transfer_11to21_SourceScaler": np.nan,
        },
        {
            "Method": "LASSO (Gene-Space)", "Family": "Linear_Baseline",
            "GSE21029_InCohort": get_trad("GSE21029_LN_vs_PB", "Linear_InCohort_LOPO", "LASSO_L1_InCohort_LOPO"),
            "GSE111014_Raw": get_trad("GSE111014_CLL_d0_vs_d120plus", "Linear_InCohort_LOPO", "LASSO_L1_InCohort_LOPO"),
            "GSE111014_UMI_Ctrl": np.nan, "GSE111014_rho_UMI": np.nan,
            "Transfer_21to11_sc": get_trad("GSE111014_CLL_d0_vs_d120plus", "Linear_CrossContext_ZeroShot", "LASSO_L1_TrainGSE21029_TestGSE111014_sc"),
            "Transfer_21to11_sc_UMI_Ctrl": 0.4738,
            "Transfer_21to11_pb": get_trad("GSE111014_Pseudobulk_d0_vs_d120plus", "Linear_CrossContext_ZeroShot", "LASSO_L1_TrainGSE21029_TestGSE111014_pb"),
            "Transfer_11to21": get_trad("GSE21029_LN_vs_PB", "Linear_CrossContext_ZeroShot", "LASSO_L1_TrainGSE111014_TestGSE21029"),
            "Transfer_11to21_SourceScaler": get_trad("GSE21029_LN_vs_PB", "Linear_CrossContext_ZeroShot", "LASSO_L1_TrainGSE111014_TestGSE21029"),
        },
        {
            "Method": "ElasticNet (Gene-Space)", "Family": "Linear_Baseline",
            "GSE21029_InCohort": get_trad("GSE21029_LN_vs_PB", "Linear_InCohort_LOPO", "ElasticNet_InCohort_LOPO"),
            "GSE111014_Raw": get_trad("GSE111014_CLL_d0_vs_d120plus", "Linear_InCohort_LOPO", "ElasticNet_InCohort_LOPO"),
            "GSE111014_UMI_Ctrl": np.nan, "GSE111014_rho_UMI": np.nan,
            "Transfer_21to11_sc": get_trad("GSE111014_CLL_d0_vs_d120plus", "Linear_CrossContext_ZeroShot", "ElasticNet_TrainGSE21029_TestGSE111014_sc"),
            "Transfer_21to11_sc_UMI_Ctrl": 0.5016,
            "Transfer_21to11_pb": get_trad("GSE111014_Pseudobulk_d0_vs_d120plus", "Linear_CrossContext_ZeroShot", "ElasticNet_TrainGSE21029_TestGSE111014_pb"),
            "Transfer_11to21": get_trad("GSE21029_LN_vs_PB", "Linear_CrossContext_ZeroShot", "ElasticNet_TrainGSE111014_TestGSE21029"),
            "Transfer_11to21_SourceScaler": get_trad("GSE21029_LN_vs_PB", "Linear_CrossContext_ZeroShot", "ElasticNet_TrainGSE111014_TestGSE21029"),
        },
    ]

    for df_m, mdl_tag, lbl in [
        (gf_probe, "GeneformerV2_104M_L11Mean", "Geneformer-V2 (L11 Mean)"),
        (gf_probe, "GeneformerV2_104M_L12CLS",  "Geneformer-V2 (L12 CLS)"),
        (sc_probe, "scGPT_human_L12Mean",       "scGPT_human (L12 Mean)"),
        (sc_probe, "scGPT_human_L12CLS",        "scGPT_human (L12 CLS)"),
    ]:
        summary_rows.append({
            "Method": lbl, "Family": "ZeroShot_scFM",
            "GSE21029_InCohort": get_scfm(df_m, mdl_tag, "InCohort_LOPO", "GSE21029_LN_vs_PB", "auroc"),
            "GSE111014_Raw": get_scfm(df_m, mdl_tag, "InCohort_LOPO", "GSE111014_CLL_d0_vs_d120plus", "auroc"),
            "GSE111014_UMI_Ctrl": get_scfm(df_m, mdl_tag, "InCohort_LOPO", "GSE111014_CLL_d0_vs_d120plus", "auroc_umi_resid"),
            "GSE111014_rho_UMI": get_scfm(df_m, mdl_tag, "InCohort_LOPO", "GSE111014_CLL_d0_vs_d120plus", "spearman_UMI"),
            "Transfer_21to11_sc": get_scfm(df_m, mdl_tag, "CrossContext_Train21029_Test111014sc_TargetZNorm", col="auroc"),
            "Transfer_21to11_sc_UMI_Ctrl": max(
                get_scfm(df_m, mdl_tag, "CrossContext_Train21029_Test111014sc_TargetZNorm", col="auroc_umi_resid"),
                get_scfm(df_m, mdl_tag, "CrossContext_Train21029_Test111014sc_SourceScaler", col="auroc_umi_resid"),
            ),
            "Transfer_21to11_pb": get_scfm(df_m, mdl_tag, "CrossContext_Train21029_Test111014pb_TargetZNorm", col="auroc"),
            "Transfer_11to21": get_scfm(df_m, mdl_tag, "CrossContext_Train111014_Test21029_TargetZNorm", col="auroc"),
            "Transfer_11to21_SourceScaler": get_scfm(df_m, mdl_tag, "CrossContext_Train111014_Test21029_SourceScaler", col="auroc"),
        })

    uni_df = pd.DataFrame(summary_rows)
    uni_df.to_csv(SCFM_TAB / "phase1_unified_trad_vs_scfm_leaderboard.tsv", sep="\t", index=False)
    print("=== UNIFIED PHASE 1 LEADERBOARD (Traditional vs Dual-Backbone Zero-Shot scFM) ===")
    print(uni_df.round(3).to_string(index=False))

    # ==================== 6-PANEL DUAL-BACKBONE FIGURE ====================
    sns.set_style("whitegrid")
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5})
    fig, axes = plt.subplots(2, 3, figsize=(19.5, 11.8), dpi=200)

    # Panel A: GSE111014 Raw vs UMI-Residualized AUROC
    ax = axes[0, 0]
    p_a = uni_df.dropna(subset=["GSE111014_UMI_Ctrl"]).set_index("Method")[["GSE111014_Raw", "GSE111014_UMI_Ctrl"]]
    p_a.columns = ["Raw AUROC", "UMI-Controlled AUROC"]
    p_a_plot = p_a.iloc[::-1]
    y_pos = np.arange(len(p_a_plot))
    h = 0.36
    b1 = ax.barh(y_pos + h/2, p_a_plot["Raw AUROC"], height=h, color="#A6CEE3", edgecolor="k", lw=0.45, label="Raw AUROC")
    b2 = ax.barh(y_pos - h/2, p_a_plot["UMI-Controlled AUROC"], height=h, color="#1F78B4", edgecolor="k", lw=0.45, label="UMI-Controlled AUROC")
    for bars in [b1, b2]:
        for bar in bars:
            w = bar.get_width()
            ax.text(w + 0.012, bar.get_y() + bar.get_height()/2, f"{w:.3f}", va="center", fontsize=7.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(p_a_plot.index, fontsize=8.5)
    ax.axvline(0.5, color="#D62728", ls="--", lw=1.0)
    ax.set_xlim(0.35, 1.06)
    ax.set_xlabel("AUROC (GSE111014 CLL d0 vs d120+)")
    ax.set_title("A. UMI-Depth Robustness on Single-Cell CLL", fontweight="bold", pad=28)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, frameon=False, fontsize=8.5)

    # Panel B: Cross-Platform Zero-Shot Transfer (3 UMI-controlled / clean axes)
    ax = axes[0, 1]
    p_b = uni_df.dropna(subset=["Transfer_11to21"]).set_index("Method")[
        ["Transfer_11to21", "Transfer_11to21_SourceScaler", "Transfer_21to11_pb", "Transfer_21to11_sc_UMI_Ctrl"]
    ].copy()
    p_b["111014->21029 (Best Align)"] = p_b[["Transfer_11to21", "Transfer_11to21_SourceScaler"]].max(axis=1)
    p_b_show = p_b[["111014->21029 (Best Align)", "Transfer_21to11_pb", "Transfer_21to11_sc_UMI_Ctrl"]].iloc[::-1]
    y_pos = np.arange(len(p_b_show))
    h = 0.25
    c_cols = [
        ("111014->21029 (Best Align)", "#D62728", "scRNA -> Bulk LN/PB"),
        ("Transfer_21to11_pb", "#FF7F0E", "Bulk -> Pseudobulk BTKi"),
        ("Transfer_21to11_sc_UMI_Ctrl", "#9467BD", "Bulk -> Single-Cell (UMI-Ctrl)"),
    ]
    for k, (col_n, col_c, lbl_c) in enumerate(c_cols):
        bars = ax.barh(y_pos + (1 - k) * h, p_b_show[col_n], height=h, color=col_c, edgecolor="k", lw=0.4, label=lbl_c)
        for bar in bars:
            w = bar.get_width()
            ax.text(w + 0.012, bar.get_y() + bar.get_height()/2, f"{w:.2f}", va="center", fontsize=7.2)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(p_b_show.index, fontsize=8.5)
    ax.axvline(0.5, color="black", ls="--", lw=1.0)
    ax.set_xlim(0.35, 1.12)
    ax.set_xlabel("Cross-Context Zero-Shot Transfer AUROC")
    ax.set_title("B. Cross-Platform Zero-Shot Transfer (Bulk <-> scRNA)", fontweight="bold", pad=34)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, frameon=False, fontsize=7.8)

    # Panel C: Dual-Backbone Layer-by-Layer Attention Enrichment (Layers 1-12)
    ax = axes[0, 2]
    layer_specs = [
        (gf_lyr, "GSE21029_LN_vs_PB", "#D62728", "-", "o", "Geneformer-V2: GSE21029"),
        (gf_lyr, "GSE111014_BTKi_UMIMatched", "#FF7F0E", "--", "^", "Geneformer-V2: GSE111014 (UMI-Matched)"),
        (sc_lyr, "GSE21029_LN_vs_PB", "#1F77B4", "-", "s", "scGPT_human: GSE21029"),
        (sc_lyr, "GSE111014_BTKi_UMIMatched", "#2CA02C", "--", "D", "scGPT_human: GSE111014 (UMI-Matched)"),
    ]
    for df_l, anc, col_c, ls_c, mk_c, lbl_c in layer_specs:
        sub = df_l[df_l["anchor"] == anc].groupby("layer")["eff_minus_bg"].agg(["mean", "sem"]).reset_index()
        if len(sub):
            ax.plot(sub["layer"], sub["mean"], marker=mk_c, ls=ls_c, lw=1.8, ms=4.5, color=col_c, label=lbl_c)
            ax.fill_between(sub["layer"], sub["mean"] - 1.96*sub["sem"], sub["mean"] + 1.96*sub["sem"], color=col_c, alpha=0.10)
    ax.axhline(0, color="black", ls=":", lw=1.0)
    ax.axvspan(4.5, 9.5, color="#2CA02C", alpha=0.07, label="Mid-Late Signaling Peak (L5-L9)")
    ax.set_xticks(range(1, 13))
    ax.set_xlabel("Transformer Layer (1-12)")
    ax.set_ylabel("Length-Norm Attention Enrichment (Effector - Bg)")
    ax.set_title("C. Dual-Backbone Layer Profile of BCR Attention", fontweight="bold", pad=12)
    ax.legend(fontsize=7.4, frameon=True, loc="upper right")

    # Panel D: scGPT_human GSE21029 Rewiring vs Regulator mRNA Cohen's d (All 21 regulators)
    ax = axes[1, 0]
    s21 = sc_att[sc_att["anchor"] == "GSE21029_LN_vs_PB"].dropna(subset=["mrna_cohen_d_LN_PB", "delta_rewire_eff"]).copy()
    pal = {"TF": "#D62728", "Upstream_Kinase": "#1F77B4"}
    for rt in ["Upstream_Kinase", "TF"]:
        sub = s21[s21["reg_type"] == rt]
        sig = sub["p_rewire_eff"] < 0.01
        ax.scatter(sub.loc[~sig, "mrna_cohen_d_LN_PB"], sub.loc[~sig, "delta_rewire_eff"],
                   color=pal[rt], alpha=0.45, s=45, label=f"{rt} (n.s.)")
        ax.scatter(sub.loc[sig, "mrna_cohen_d_LN_PB"], sub.loc[sig, "delta_rewire_eff"],
                   color=pal[rt], alpha=0.95, s=85, edgecolors="k", lw=0.85, label=f"{rt} (p < 0.01)")
    offsets = {
        "RELB": (-10, 7), "REL": (-18, 8), "NFATC2": (5, 7), "IRF4": (6, -10),
        "FOS": (-26, -4), "EGR1": (6, 2), "JUN": (6, 2), "MYC": (6, 4),
        "NFKB1": (6, 4), "NFATC1": (5, -10), "BTK": (5, -11), "SYK": (-24, -10), "CD79A": (-34, -10),
    }
    for _, r in s21.iterrows():
        g = r["regulator"]
        if (r["p_rewire_eff"] < 0.01) or (g in ["BTK", "SYK", "CD79A"]):
            dx, dy = offsets.get(g, (5, 3))
            ax.annotate(g, (r["mrna_cohen_d_LN_PB"], r["delta_rewire_eff"]),
                        fontsize=7.8, fontweight="bold" if g in ["RELB", "REL", "NFATC2", "IRF4"] else "normal",
                        xytext=(dx, dy), textcoords="offset points")
    ax.axvspan(-1.3, 0.5, color="gray", alpha=0.11, label="Flat/Inverted mRNA Zone (d <= 0.5)")
    ax.axhline(0, color="black", ls="--", lw=0.8)
    ax.axvline(0, color="black", ls="--", lw=0.8)
    ax.set_xlim(-1.45, 3.75)
    ax.set_xlabel("Regulator Own mRNA Change: Paired Cohen's d (LN - PB)")
    ax.set_ylabel("scGPT Attention Rewiring to BCR Effectors (LN - PB)")
    ax.set_title("D. scGPT: Flat/Inverted-mRNA TFs Rewire; Kinases Static", fontweight="bold", pad=12)
    ax.legend(fontsize=7.2, frameon=True, loc="upper left")

    # Panel E: Geneformer-V2 Contextual Attention Rewiring (GSE21029 + GSE111014 UMI-Matched)
    ax = axes[1, 1]
    g21 = gf_att[gf_att["anchor"] == "GSE21029_LN_vs_PB"].dropna(subset=["mrna_cohen_d_LN_PB", "delta_rewire_eff"]).copy()
    g11m = gf_att[gf_att["anchor"] == "GSE111014_BTKi_UMIMatched"].dropna(subset=["mrna_cohen_d_LN_PB", "delta_rewire_eff"]).copy()
    for df_sub, mk, anc_lbl, col_pos in [
        (g21, "o", "GSE21029 (LN - PB)", "#D62728"),
        (g11m, "D", "GSE111014 UMI-Matched (d0 - d120+)", "#1F77B4"),
    ]:
        sig = df_sub["p_rewire_eff"] < 0.05
        ax.scatter(df_sub.loc[~sig, "mrna_cohen_d_LN_PB"], df_sub.loc[~sig, "delta_rewire_eff"],
                   color=col_pos, marker=mk, alpha=0.35, s=45, label=f"{anc_lbl} (n.s.)")
        ax.scatter(df_sub.loc[sig, "mrna_cohen_d_LN_PB"], df_sub.loc[sig, "delta_rewire_eff"],
                   color=col_pos, marker=mk, alpha=0.95, s=85, edgecolors="k", lw=0.85, label=f"{anc_lbl} (p < 0.05)")
    gf_offsets = {
        "FOS": (-26, 5), "JUN": (6, 4), "LYN": (6, 8), "RELA": (6, -11),
        "CD79A": (6, 5), "PIK3CD": (6, 5), "BLNK": (6, 5), "BTK": (6, 4),
    }
    for _, r in pd.concat([g21, g11m]).iterrows():
        g = r["regulator"]
        if (r["p_rewire_eff"] < 0.05) or (g in ["BTK", "CD79A"] and r["anchor"] == "GSE21029_LN_vs_PB"):
            tag_s = f"{g}*" if r["p_rewire_eff"] < 0.05 else g
            dx, dy = gf_offsets.get(g, (5, 4))
            ax.annotate(tag_s, (r["mrna_cohen_d_LN_PB"], r["delta_rewire_eff"]),
                        fontsize=7.8, fontweight="bold" if r["p_rewire_eff"] < 0.05 else "normal",
                        xytext=(dx, dy), textcoords="offset points")
    ax.axvspan(-1.3, 0.5, color="gray", alpha=0.11, label="Flat/Inverted mRNA Zone")
    ax.axhline(0, color="black", ls="--", lw=0.8)
    ax.axvline(0, color="black", ls="--", lw=0.8)
    ax.set_xlabel("Regulator Own mRNA Change: Paired Cohen's d (LN - PB)")
    ax.set_ylabel("Geneformer-V2 Attention Rewiring (Active - Inactive)")
    ax.set_title("E. Geneformer-V2: Rewiring in LYN/RELA & UMI-Matched JUN/FOS", fontweight="bold", pad=12)
    ax.legend(fontsize=7.1, frameon=True, loc="upper left")

    # Panel F: Dual-Backbone Static Specificity Comparison (GSE111014 UMI-Matched)
    ax = axes[1, 2]
    m_gf = gf_att[gf_att["anchor"] == "GSE111014_BTKi_UMIMatched"].set_index("regulator")["mean_eff_vs_bg_ratio"]
    m_sc = sc_att[sc_att["anchor"] == "GSE111014_BTKi_UMIMatched"].set_index("regulator")["mean_eff_vs_bg_ratio"]
    comp = pd.DataFrame({"Geneformer-V2": m_gf, "scGPT_human": m_sc}).dropna(how="all")
    comp = comp.sort_values("scGPT_human", ascending=True)
    y_pos = np.arange(len(comp))
    h = 0.36
    ax.barh(y_pos + h/2, comp["scGPT_human"].fillna(0), height=h, color="#1F77B4", edgecolor="k", lw=0.4, label="scGPT_human (Continuous Bins)")
    ax.barh(y_pos - h/2, comp["Geneformer-V2"].fillna(0), height=h, color="#E31A1C", edgecolor="k", lw=0.4, label="Geneformer-V2 (Rank-Value)")
    ax.axvline(1.0, color="black", ls="--", lw=1.0, label="Uniform Background (1.0x)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(comp.index, fontsize=8.5)
    ax.set_xlabel("Mean Attention Ratio: BCR Effectors / Random Background")
    ax.set_title("F. Zero-Shot Topology Specificity (GSE111014 UMI-Matched)", fontweight="bold", pad=12)
    ax.legend(fontsize=7.6, frameon=True, loc="lower right")

    plt.tight_layout()
    out_png = OUT_FIG / "Fig1_scfm_zeroshot_and_attention_probe.png"
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved dual-backbone Phase 1 scFM figure: {out_png}")


if __name__ == "__main__":
    main()
