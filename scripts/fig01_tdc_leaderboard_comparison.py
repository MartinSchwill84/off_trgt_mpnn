#!/usr/bin/env python3
"""Figure 1 & Table 1: Official 5-Seed TDC ADMET Leaderboard Comparison & Training Dynamics.

FAIR Reproducible Figure Script:
  - Reads `predictions/tdc_leaderboard_report.json` and `checkpoints/*_history_seed*.json`
  - Exports exact data traces:
      * `figures/fig01_tdc_leaderboard_comparison.csv`
      * `figures/fig01b_training_curves_5seed.csv`
      * `figures/table01_tdc_leaderboard.md`
      * `figures/table01_tdc_leaderboard.tex`
  - Renders publication-quality vector PDF + 300-DPI PNG:
      * `figures/fig01_tdc_leaderboard_comparison.pdf`
      * `figures/fig01_tdc_leaderboard_comparison.png`
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from off_trgt_mpnn.tdc_specs import TDC_ADMET_SPECS  # noqa: E402

CATEGORY_COLORS = {
    "Absorption": "#1f77b4",
    "Distribution": "#2ca02c",
    "Metabolism": "#ff7f0e",
    "Excretion": "#9467bd",
    "Toxicity": "#d62728",
}


def build_leaderboard_dataframe(report_json: Path) -> pd.DataFrame:
    with open(report_json, "r", encoding="utf-8") as fh:
        rep = json.load(fh)

    off_m = rep.get("off_trgt_mpnn", {}).get("tdc_metrics_mean_std", {})
    van_m = rep.get("quadmet_vanilla", {}).get("tdc_metrics_mean_std", {})

    rows = []
    for spec in TDC_ADMET_SPECS:
        o_mean, o_std = off_m.get(spec.csv_prefix, [np.nan, np.nan])
        v_mean, v_std = van_m.get(spec.csv_prefix, [np.nan, np.nan])

        # Signed relative improvement (%) where positive ALWAYS means OffTarget-MPNN is better
        if np.isfinite(o_mean) and np.isfinite(v_mean) and abs(v_mean) > 1e-8:
            if spec.higher_is_better:
                rel_gain_pct = 100.0 * (o_mean - v_mean) / max(abs(v_mean), 0.05)
                signed_delta = o_mean - v_mean
            else:
                rel_gain_pct = 100.0 * (v_mean - o_mean) / abs(v_mean)
                signed_delta = v_mean - o_mean
        else:
            rel_gain_pct = 0.0
            signed_delta = 0.0

        rows.append(
            {
                "endpoint_idx": spec.idx + 1,
                "category": spec.category,
                "benchmark": spec.tdc_name,
                "csv_prefix": spec.csv_prefix,
                "task_type": spec.task_type,
                "metric": spec.metric.upper(),
                "direction": "higher_better" if spec.higher_is_better else "lower_better",
                "off_trgt_mpnn_mean": round(float(o_mean), 4),
                "off_trgt_mpnn_std": round(float(o_std), 4),
                "quadmet_vanilla_mean": round(float(v_mean), 4),
                "quadmet_vanilla_std": round(float(v_std), 4),
                "signed_improvement": round(float(signed_delta), 4),
                "relative_gain_pct": round(float(rel_gain_pct), 2),
                "winner": "OffTarget-MPNN" if signed_delta > 1e-6 else ("QuADMET-Vanilla" if signed_delta < -1e-6 else "Tie"),
            }
        )
    return pd.DataFrame(rows)


def export_publication_tables(df: pd.DataFrame, out_dir: Path) -> None:
    # Markdown table
    wins_off = int((df["winner"] == "OffTarget-MPNN").sum())
    wins_van = int((df["winner"] == "QuADMET-Vanilla").sum())
    md_lines = [
        "# Table 1: Therapeutics Data Commons (TDC) 22-Endpoint ADMET Benchmark Group (5-Seed Scaffold Split)",
        "",
        "| # | Category | Benchmark | Metric | Dir | `QuADMET-Former (Vanilla)` | `OffTarget-MPNN (Ours)` | Rel. Δ (%) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in df.itertuples(index=False):
        arr = "↑" if r.direction == "higher_better" else "↓"
        v_s = f"{r.quadmet_vanilla_mean:.4f} ± {r.quadmet_vanilla_std:.4f}"
        o_s = f"**{r.off_trgt_mpnn_mean:.4f} ± {r.off_trgt_mpnn_std:.4f}**" if r.winner == "OffTarget-MPNN" else f"{r.off_trgt_mpnn_mean:.4f} ± {r.off_trgt_mpnn_std:.4f}"
        sign = "+" if r.relative_gain_pct >= 0 else ""
        md_lines.append(
            f"| {r.endpoint_idx} | {r.category} | `{r.benchmark}` | {r.metric} | {arr} | {v_s} | {o_s} | {sign}{r.relative_gain_pct:.1f}% |"
        )
    md_lines.append("")
    md_lines.append(f"**Summary:** `OffTarget-MPNN` outperforms `QuADMET-Former (Vanilla)` on **{wins_off} / {len(df)}** TDC ADMET benchmarks.")
    (out_dir / "table01_tdc_leaderboard.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # LaTeX booktabs table for ChemRxiv manuscript
    tex = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\caption{Official 5-seed scaffold-split evaluation across all 22 Therapeutics Data Commons (TDC) ADMET Benchmark Group endpoints ($\text{mean} \pm \text{std}$, seeds $1\dots 5$). Bold indicates superior performance.}",
        r"\label{tab:tdc_leaderboard}",
        r"\begin{tabular}{clllccc}",
        r"\toprule",
        r"\# & Category & Benchmark & Metric & QuADMET-Former (Vanilla) & OffTarget-MPNN (Ours) & Rel.\ Gain \\",
        r"\midrule",
    ]
    for r in df.itertuples(index=False):
        arr = r"$\uparrow$" if r.direction == "higher_better" else r"$\downarrow$"
        b_name = r.benchmark.replace("_", r"\_")
        v_str = f"{r.quadmet_vanilla_mean:.3f} $\\pm$ {r.quadmet_vanilla_std:.3f}"
        o_raw = f"{r.off_trgt_mpnn_mean:.3f} $\\pm$ {r.off_trgt_mpnn_std:.3f}"
        o_str = f"\\textbf{{{o_raw}}}" if r.winner == "OffTarget-MPNN" else o_raw
        sign = "+" if r.relative_gain_pct >= 0 else ""
        tex.append(f"{r.endpoint_idx} & {r.category} & {b_name} & {r.metric} {arr} & {v_str} & {o_str} & {sign}{r.relative_gain_pct:.1f}\\% \\\\")
    tex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (out_dir / "table01_tdc_leaderboard.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


def build_training_history_dataframe(ckpt_dir: Path) -> pd.DataFrame:
    rows = []
    for m_type in ("off_trgt_mpnn", "quadmet_vanilla"):
        for p in sorted(ckpt_dir.glob(f"{m_type}_history_seed*.json")):
            seed_str = p.stem.split("seed")[-1]
            seed = int(seed_str) if seed_str.isdigit() else 1
            hist = json.loads(p.read_text(encoding="utf-8"))
            for rec in hist:
                pl_m = rec.get("plinder_valid_metrics", {})
                rows.append(
                    {
                        "model_type": m_type,
                        "seed": seed,
                        "epoch": int(rec["epoch"]),
                        "train_loss": float(rec["train_loss"]),
                        "mean_admet_utility": float(rec["mean_admet_utility"]),
                        "selection_score": float(rec["selection_score"]),
                        "pocket_cosine_sim": float(pl_m.get("pocket_cosine_sim", np.nan)),
                        "pAffinity_spearman": float(pl_m.get("pAffinity_spearman", np.nan)),
                        "leiden_cluster_acc": float(pl_m.get("leiden_cluster_acc", np.nan)),
                        "elapsed_sec": float(rec.get("elapsed_sec", 0.0)),
                    }
                )
    return pd.DataFrame(rows)


def render_figure_1(df_lb: pd.DataFrame, df_hist: pd.DataFrame, out_dir: Path) -> None:
    plt.rcParams.update({"font.size": 9.2, "axes.titlesize": 9.8, "axes.labelsize": 9.5})
    fig = plt.figure(figsize=(16.2, 8.0), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.45, 1.0])

    # Panel A: Horizontal relative gain bar chart across all 22 TDC endpoints
    ax_a = fig.add_subplot(gs[:, 0])
    df_plot = df_lb.iloc[::-1].reset_index(drop=True)
    y_pos = np.arange(len(df_plot))
    vals = np.clip(df_plot["relative_gain_pct"].to_numpy(dtype=float), -45.0, 95.0)
    colors = [
        CATEGORY_COLORS.get(cat, "#333333") if g >= 0 else "#b0b0b0"
        for cat, g in zip(df_plot["category"], vals)
    ]
    ax_a.barh(y_pos, vals, color=colors, edgecolor="#222222", linewidth=0.55, height=0.72, alpha=0.92)
    ax_a.axvline(0.0, color="#111111", linestyle="-", linewidth=1.0)
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([f"{r.benchmark} ({r.metric})" for r in df_plot.itertuples(index=False)], fontsize=8.5)
    ax_a.set_xlabel("Relative Performance Gain of OffTarget-MPNN over QuADMET-Former Vanilla (%)  [>0 favors OffTarget-MPNN]")
    wins = int((df_lb["winner"] == "OffTarget-MPNN").sum())
    ax_a.set_title(f"A. 5-Seed TDC ADMET Leaderboard Head-to-Head ({wins}/{len(df_lb)} Endpoints Won by OffTarget-MPNN)", fontweight="bold")
    ax_a.grid(axis="x", linestyle="--", alpha=0.35)

    # Legend for ADMET categories
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=col, edgecolor="#222222", label=cat)
        for cat, col in CATEGORY_COLORS.items()
    ]
    ax_a.legend(handles=handles, title="TDC ADMET Category", loc="lower right", frameon=True, fontsize=8.5)

    # Panel B: Validation ADMET Utility across epochs (OffTarget-MPNN vs QuADMET-Vanilla)
    ax_b = fig.add_subplot(gs[0, 1])
    if not df_hist.empty:
        for m_type, label, col in [
            ("off_trgt_mpnn", "OffTarget-MPNN (3D Pocket Group-Lifted)", "#d62728"),
            ("quadmet_vanilla", "QuADMET-Former (Vanilla Baseline)", "#1f77b4"),
        ]:
            sub = df_hist[df_hist["model_type"] == m_type]
            if sub.empty:
                continue
            grp = sub.groupby("epoch")["mean_admet_utility"]
            ep = grp.mean().index.to_numpy()
            mu = grp.mean().to_numpy()
            sd = grp.std().fillna(0.0).to_numpy()
            ax_b.plot(ep, mu, label=label, color=col, linewidth=2.1)
            ax_b.fill_between(ep, mu - sd, mu + sd, color=col, alpha=0.18)
            if len(ep) > 10:
                ax_b.axvline(10.5, color="#555555", linestyle=":", linewidth=1.1)
        ax_b.set_title("B. 5-Seed Validation ADMET Utility Trajectory (Stage 1 → Stage 2)", fontweight="bold")
        ax_b.set_xlabel("Training Epoch")
        ax_b.set_ylabel("Normalized 22-Task Validation Utility")
        ax_b.legend(loc="lower right", fontsize=8.5)
        ax_b.grid(True, linestyle="--", alpha=0.35)

    # Panel C: Held-out Validation ProteinMPNN Pocket Cosine & pAffinity Correlation across epochs
    ax_c = fig.add_subplot(gs[1, 1])
    sub_off = df_hist[df_hist["model_type"] == "off_trgt_mpnn"] if not df_hist.empty else pd.DataFrame()
    if not sub_off.empty:
        g_cos = sub_off.groupby("epoch")["pocket_cosine_sim"]
        g_aff = sub_off.groupby("epoch")["pAffinity_spearman"]
        ep = g_cos.mean().index.to_numpy()
        mu_c, sd_c = g_cos.mean().to_numpy(), g_cos.std().fillna(0.0).to_numpy()
        mu_a, sd_a = g_aff.mean().to_numpy(), g_aff.std().fillna(0.0).to_numpy()
        ax_c.plot(ep, mu_c, color="#2ca02c", linewidth=2.1, label="ProteinMPNN Pocket Latent Cosine Sim")
        ax_c.fill_between(ep, mu_c - sd_c, mu_c + sd_c, color="#2ca02c", alpha=0.18)
        ax_c.plot(ep, mu_a, color="#9467bd", linewidth=2.1, linestyle="--", label="PLINDER Val pAffinity Spearman ρ")
        ax_c.fill_between(ep, mu_a - sd_a, mu_a + sd_a, color="#9467bd", alpha=0.18)
        if len(ep) > 10:
            ax_c.axvline(10.5, color="#555555", linestyle=":", linewidth=1.1, label="Stage 2 Unfreeze (Top-2 SE(3) Layers)")
        ax_c.set_title("C. 3D Off-Target Pocket Alignment & Potency Convergence", fontweight="bold")
        ax_c.set_xlabel("Training Epoch")
        ax_c.set_ylabel("Validation Metric (mean ± std)")
        ax_c.legend(loc="lower right", fontsize=8.2)
        ax_c.grid(True, linestyle="--", alpha=0.35)

    fig.savefig(out_dir / "fig01_tdc_leaderboard_comparison.pdf", dpi=300)
    fig.savefig(out_dir / "fig01_tdc_leaderboard_comparison.png", dpi=300)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Figure 1 & Table 1 (TDC Leaderboard & Training Curves).")
    parser.add_argument("--report-json", type=Path, default=REPO_ROOT / "predictions" / "tdc_leaderboard_report.json")
    parser.add_argument("--ckpt-dir", type=Path, default=REPO_ROOT / "checkpoints")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "figures")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df_lb = build_leaderboard_dataframe(args.report_json)
    df_lb.to_csv(args.out_dir / "fig01_tdc_leaderboard_comparison.csv", index=False)
    export_publication_tables(df_lb, args.out_dir)

    df_hist = build_training_history_dataframe(args.ckpt_dir)
    df_hist.to_csv(args.out_dir / "fig01b_training_curves_5seed.csv", index=False)

    render_figure_1(df_lb, df_hist, args.out_dir)
    print(f"[fig01] Wrote CSV traces, Markdown/LaTeX tables, and PNG/PDF figures to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
