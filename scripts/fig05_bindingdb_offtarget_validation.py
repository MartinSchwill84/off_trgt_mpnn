#!/usr/bin/env python3
"""Figure 5: BindingDB & Human Kinase Panel Off-Target Validation (Two-Layer Output Validation).

FAIR Reproducible Figure Script:
  - Reads the 5-seed BindingDB & Davis Kinome Panel prediction traces produced by
    `scripts/08_benchmark_bindingdb_offtargets.py`.
  - Exports exact figure CSV traces:
      * `figures/fig05a_bindingdb_affinity_correlation.csv`
      * `figures/fig05b_kinase_selectivity_heatmap.csv`
      * `figures/fig05c_offtarget_roc_curves.csv`
  - Renders publication-quality vector PDF + 300-DPI PNG:
      * `figures/fig05_bindingdb_offtarget_validation.pdf`
      * `figures/fig05_bindingdb_offtarget_validation.png`
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import auc, precision_recall_curve, roc_curve

REPO_ROOT = Path(__file__).resolve().parents[1]

DAVIS_PUBCHEM_NAMES = {
    "5291": "Imatinib",
    "156414": "Erlotinib",
    "123631": "Gefitinib",
    "3062316": "Dasatinib",
    "216239": "Sorafenib",
    "5329102": "Sunitinib",
    "208908": "Lapatinib",
    "11626560": "Crizotinib",
    "9933475": "Nilotinib",
    "3081361": "Vandetanib",
    "5328940": "Bosutinib",
    "447077": "AST-487",
    "25127112": "AZD-6482",
    "9915743": "BMS-387032",
    "10184653": "Afatinib",
    "11409972": "Foretinib",
    "42642645": "Dovitinib",
    "11314340": "GSK-690693",
    "24779724": "JNJ-28312141",
    "10113978": " Pazopanib",
}


def format_davis_drug_label(raw_id: str) -> str:
    cid = str(raw_id).replace("DAVIS_", "").split(".")[0].strip()
    name = DAVIS_PUBCHEM_NAMES.get(cid)
    return f"{name} ({cid})" if name else f"CID {cid}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Figure 5 (BindingDB & Kinase Off-Target Validation).")
    parser.add_argument("--bdb-dir", type=Path, default=REPO_ROOT / "predictions" / "bindingdb")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "figures")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df_multi = pd.read_csv(args.bdb_dir / "bindingdb_multifamily_predictions.csv")
    df_kin_kd = pd.read_csv(args.bdb_dir / "bindingdb_kinase_kd_predictions.csv")
    df_davis = pd.read_csv(args.bdb_dir / "bindingdb_davis_kinome_panel_predictions.csv")
    df_per_t = pd.read_csv(args.bdb_dir / "bindingdb_per_target_correlations.csv")

    # Save Panel A scatter trace (titrated + off-target BindingDB pairs)
    df_scatter = df_multi[
        [
            "compound_id",
            "gene_symbol",
            "uniprot_id",
            "leiden_cluster",
            "is_kinase",
            "true_pKd",
            "pred_pKd_mean",
            "pred_pKd_std",
            "binding_prob_mean",
            "proteinmpnn_seq_identity",
            "proteinmpnn_biochem_similarity",
        ]
    ].copy()
    df_scatter.to_csv(args.out_dir / "fig05a_bindingdb_affinity_correlation.csv", index=False)

    # Build Panel B Kinase Selectivity Heatmap Matrix (top 14 multi-target drugs x top 16 human kinases)
    act_counts_k = df_davis[df_davis["true_pKd"] > 5.5]["gene_symbol"].value_counts()
    top_kinases = act_counts_k.head(16).index.tolist()
    if len(top_kinases) < 8:
        top_kinases = df_davis["gene_symbol"].value_counts().head(16).index.tolist()

    sub_d = df_davis[df_davis["gene_symbol"].isin(top_kinases)]
    drug_var = sub_d.groupby("compound_id")["true_pKd"].std().fillna(0.0).sort_values(ascending=False)
    top_drugs = drug_var.head(14).index.tolist()
    piv_true = sub_d[sub_d["compound_id"].isin(top_drugs)].pivot_table(
        index="compound_id", columns="gene_symbol", values="true_pKd", aggfunc="mean"
    )
    piv_pred = sub_d[sub_d["compound_id"].isin(top_drugs)].pivot_table(
        index="compound_id", columns="gene_symbol", values="pred_pKd_mean", aggfunc="mean"
    )
    piv_pred = piv_pred.reindex(index=piv_true.index, columns=piv_true.columns)
    piv_pred.to_csv(args.out_dir / "fig05b_kinase_selectivity_heatmap.csv")

    # Compute ROC curves for Off-Target Detection (BindingDB All & Kinase <= 1 uM and <= 100 nM)
    roc_traces = []
    roc_curves_plot = []
    for label, df_src, col_y, color, ls in [
        ("BindingDB Multi-Family (Kd ≤ 100 nM)", df_multi, "is_potent_100nM", "#d62728", "-"),
        ("BindingDB Multi-Family (Kd ≤ 1 µM)", df_multi, "is_active_1uM", "#1f77b4", "-"),
        ("BindingDB Human Kinases (Kd ≤ 100 nM)", df_kin_kd, "is_potent_100nM", "#ff7f0e", "--"),
        ("Davis Kinome Panel (Kd ≤ 100 nM)", df_davis, "is_potent_100nM", "#2ca02c", "-."),
    ]:
        if df_src.empty or df_src[col_y].nunique() < 2:
            continue
        fpr, tpr, _ = roc_curve(df_src[col_y].to_numpy(dtype=int), df_src["pred_pKd_mean"].to_numpy(dtype=float))
        roc_auc = float(auc(fpr, tpr))
        roc_curves_plot.append((label, fpr, tpr, roc_auc, color, ls))
        step = max(1, len(fpr) // 120)
        for fx, tx in zip(fpr[::step], tpr[::step]):
            roc_traces.append({"panel": label, "fpr": round(float(fx), 5), "tpr": round(float(tx), 5), "auroc": round(roc_auc, 4)})
    pd.DataFrame(roc_traces).to_csv(args.out_dir / "fig05c_offtarget_roc_curves.csv", index=False)

    # Render 2x2 publication figure
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.8, "axes.labelsize": 9.8})
    fig, axes = plt.subplots(2, 2, figsize=(15.4, 11.8), constrained_layout=True)

    # Panel A: BindingDB Experimental vs Predicted pKd Correlation
    ax_a = axes[0, 0]
    yt = df_scatter["true_pKd"].to_numpy(dtype=float)
    yp = df_scatter["pred_pKd_mean"].to_numpy(dtype=float)
    kin_m = df_scatter["is_kinase"].to_numpy(dtype=bool)

    ax_a.scatter(yt[~kin_m], yp[~kin_m], c="#1f77b4", s=16, alpha=0.45, label=f"Non-Kinase Targets (n={(~kin_m).sum()})")
    ax_a.scatter(yt[kin_m], yp[kin_m], c="#d62728", s=20, alpha=0.58, label=f"Human Kinase Targets (n={kin_m.sum()})")

    if len(yt) > 3 and np.std(yp) > 1e-8:
        pr, pval = pearsonr(yt, yp)
        sr, _ = spearmanr(yt, yp)
        slope, intercept = np.polyfit(yt, yp, 1)
        xs = np.linspace(float(yt.min()), float(yt.max()), 100)
        ax_a.plot(xs, slope * xs + intercept, color="#111111", linewidth=2.0, label=f"Linear Fit (r={pr:.3f}, ρ={sr:.3f})")
    else:
        pr, sr, pval = 0.0, 0.0, 1.0

    ax_a.set_title("A. External BindingDB Off-Target Affinity Correlation (5-Seed Ensemble)", fontweight="bold")
    ax_a.set_xlabel("Experimental BindingDB pKd (-log10 M)")
    ax_a.set_ylabel("OffTarget-MPNN Predicted Score / pKd")
    p_str = "< 1e-30" if pval < 1e-30 else f"= {pval:.2e}"
    ax_a.text(
        0.03,
        0.96,
        f"Pearson r = {pr:.3f} (p {p_str})\nSpearman ρ = {sr:.3f}\nZero PLINDER train/val overlap",
        transform=ax_a.transAxes,
        va="top",
        ha="left",
        fontsize=8.8,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.9, "edgecolor": "#444444"},
    )
    ax_a.legend(loc="lower right", fontsize=8.4)
    ax_a.grid(True, linestyle="--", alpha=0.3)

    # Panel B: Human Kinase Selectivity Heatmap (Predicted Off-Target Profile across Kinome Panel)
    ax_b = axes[0, 1]
    if not piv_pred.empty:
        mat_p = piv_pred.fillna(piv_pred.min().min()).to_numpy(dtype=float)
        im_b = ax_b.imshow(mat_p, cmap="viridis", aspect="auto")
        ax_b.set_xticks(np.arange(len(piv_pred.columns)))
        ax_b.set_xticklabels(piv_pred.columns.tolist(), rotation=45, ha="right", fontsize=8.3)
        ax_b.set_yticks(np.arange(len(piv_pred.index)))
        ax_b.set_yticklabels([format_davis_drug_label(x) for x in piv_pred.index.tolist()], fontsize=8.1)
        # Overlay experimental active stars (true pKd >= 7.0, i.e., Kd <= 100 nM)
        mat_t = piv_true.to_numpy(dtype=float)
        for ri in range(mat_t.shape[0]):
            for ci in range(mat_t.shape[1]):
                if np.isfinite(mat_t[ri, ci]) and mat_t[ri, ci] >= 7.0:
                    ax_b.text(ci, ri, "★", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        fig.colorbar(im_b, ax=ax_b, fraction=0.046, pad=0.03, label="Predicted Off-Target pKd")
    ax_b.set_title("B. Human Kinase Selectivity Matrix (★ = Experimental Kd ≤ 100 nM)", fontweight="bold")
    ax_b.set_xlabel("Human Kinase Pocket Targets (ProteinMPNN 3D Bank)")
    ax_b.set_ylabel("Clinical Kinase Inhibitors")

    # Panel C: ROC Curves for Active & Potent Off-Target Detection
    ax_c = axes[1, 0]
    ax_c.plot([0, 1], [0, 1], color="#888888", linestyle=":", linewidth=1.1, label="Random (AUROC = 0.500)")
    for label, fpr, tpr, r_auc, col, ls in roc_curves_plot:
        ax_c.plot(fpr, tpr, color=col, linestyle=ls, linewidth=2.1, label=f"{label} (AUROC = {r_auc:.3f})")
    ax_c.set_title("C. Layer-1 Off-Target Detection ROC Across BindingDB & Kinome Panels", fontweight="bold")
    ax_c.set_xlabel("False Positive Rate (1 - Specificity)")
    ax_c.set_ylabel("True Positive Rate (Sensitivity)")
    ax_c.legend(loc="lower right", fontsize=8.3, frameon=True)
    ax_c.grid(True, linestyle="--", alpha=0.3)

    # Panel D: Top Validated Human Kinase Targets (Per-Kinase Pearson r & Layer-2 ProteinMPNN Sequence Conservation)
    ax_d = axes[1, 1]
    human_kin = df_per_t[(df_per_t["is_kinase"] == True) & (df_per_t["gene_symbol"].astype(str).str.isupper())]  # noqa: E712
    top_k_df = human_kin.head(12).iloc[::-1]
    if top_k_df.empty:
        top_k_df = df_per_t.head(12).iloc[::-1]
    if not top_k_df.empty:
        yk = np.arange(len(top_k_df))
        h_bar = 0.36
        ax_d.barh(yk + h_bar / 2, top_k_df["pearson_r"], height=h_bar, color="#d62728", edgecolor="#222222", label="Affinity Pearson r (Layer 1)")
        ax_d.barh(
            yk - h_bar / 2,
            top_k_df["proteinmpnn_biochem_similarity"],
            height=h_bar,
            color="#2ca02c",
            edgecolor="#222222",
            alpha=0.85,
            label="MPNN Pocket Seq Biochem Conservation (Layer 2)",
        )
        ax_d.set_yticks(yk)
        ax_d.set_yticklabels([f"{r.gene_symbol} ({r.leiden_cluster})" for r in top_k_df.itertuples(index=False)], fontsize=8.6)
        ax_d.set_xlabel("Correlation / Sequence Conservation Score")
        ax_d.set_xlim(min(-0.05, float(top_k_df["pearson_r"].min()) - 0.05), 1.02)
        ax_d.axvline(0.0, color="#333333", linewidth=0.8)
        ax_d.legend(loc="lower right", fontsize=8.3, frameon=True)
    ax_d.set_title("D. Two-Layer Validation Across Human Kinase Off-Targets", fontweight="bold")
    ax_d.grid(axis="x", linestyle="--", alpha=0.3)

    fig.savefig(args.out_dir / "fig05_bindingdb_offtarget_validation.pdf", dpi=300)
    fig.savefig(args.out_dir / "fig05_bindingdb_offtarget_validation.png", dpi=300)
    plt.close(fig)
    print(f"[fig05] Saved BindingDB & Kinase Validation CSV traces & figures to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
