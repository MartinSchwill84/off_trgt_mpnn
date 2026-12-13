#!/usr/bin/env python3
"""fig_bindingdb_correlation.py - External BindingDB off-target pKd correlation plot.

Follows Python_plot_rules_for_publication_figures.md (Figure A):
  - Vector PDF at COL1 (86 mm) width, Type 42 embedded fonts, no bbox_inches='tight'
  - Single square axes, equal aspect, identical x/y limits, dashed y = x reference line only
  - Small rasterized scatter points (s=5, alpha=0.65, lw=0), 2 colors from ps.PALETTE
  - Reserved bottom strip reporting Pearson r [95% bootstrap CI, B=2,000], Spearman rho, RMSE, n
  - Exact plotted CSV exported directly from predictions/bindingdb/bindingdb_multifamily_predictions.csv

Environment: Python 3.12.3, numpy 2.4.1, pandas 2.3.3, scipy 1.17.1, matplotlib 3.10.8
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

import pubstyle as ps  # noqa: E402

SEED = 0
N_BOOT = 2000
XCOL, YCOL = "true_pKd", "pred_pKd_mean"
XLABEL = "Measured BindingDB pK$_d$ (-log$_{10}$ M)"
YLABEL = "Predicted OffTarget-MPNN pK$_d$ (-log$_{10}$ M)"
GROUPS = ["Human kinases", "Non-kinase targets"]


def boot_ci(x: np.ndarray, y: np.ndarray, n_boot: int = N_BOOT) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    rs = [float(stats.pearsonr(x[i], y[i])[0]) for i in idx]
    lo, hi = np.percentile(rs, [2.5, 97.5])
    return float(lo), float(hi)


def compute_group_metrics(x: np.ndarray, y: np.ndarray) -> dict[str, float | int]:
    lo, hi = boot_ci(x, y)
    return {
        "n": int(len(x)),
        "r": float(stats.pearsonr(x, y)[0]),
        "r_lo": lo,
        "r_hi": hi,
        "rho": float(stats.spearmanr(x, y)[0]),
        "rmse": float(np.sqrt(np.mean((y - x) ** 2))),
    }


def main() -> int:
    ps.apply()

    src_csv = REPO_ROOT / "predictions" / "bindingdb" / "bindingdb_multifamily_predictions.csv"
    out_dir = REPO_ROOT / "figures_chemrxiv"
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(src_csv)
    df = raw[
        [
            "compound_id",
            "inchikey14",
            "gene_symbol",
            "uniprot_id",
            "leiden_cluster",
            "is_kinase",
            XCOL,
            YCOL,
        ]
    ].copy()
    df["target_group"] = np.where(df["is_kinase"].astype(bool), "Human kinases", "Non-kinase targets")

    fig, (ax, note) = plt.subplots(
        2,
        1,
        figsize=(ps.COL1, ps.COL1 * 1.34),
        gridspec_kw={"height_ratios": [1.0, 0.34]},
    )

    lo_v = float(df[[XCOL, YCOL]].min().min())
    hi_v = float(df[[XCOL, YCOL]].max().max())
    pad = 0.05 * (hi_v - lo_v)
    lims = (lo_v - pad, hi_v + pad)

    # Only reference line: y = x in light gray dashed below data
    ax.plot(lims, lims, color=ps.LIGHT, lw=0.6, ls=(0, (3, 2)), zorder=0)

    colors = {
        "Human kinases": ps.PALETTE["blue"],
        "Non-kinase targets": ps.PALETTE["orange"],
    }
    # Draw largest group first
    order = df["target_group"].value_counts().loc[GROUPS].sort_values(ascending=False).index.tolist()
    for grp_name in order:
        sub = df[df["target_group"] == grp_name]
        ax.scatter(
            sub[XCOL],
            sub[YCOL],
            s=5,
            color=colors[grp_name],
            alpha=0.65,
            lw=0,
            rasterized=True,
            zorder=2,
        )

    ax.set(xlim=lims, ylim=lims, xlabel=XLABEL, ylabel=YLABEL)
    ticks = [4, 6, 8, 10]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_aspect("equal", adjustable="box")

    # Compute metrics per group + All combined
    rows = []
    for grp_name in GROUPS:
        sub = df[df["target_group"] == grp_name]
        rows.append((grp_name, colors[grp_name], compute_group_metrics(sub[XCOL].to_numpy(), sub[YCOL].to_numpy())))
    rows.append(("All pairs", ps.INK, compute_group_metrics(df[XCOL].to_numpy(), df[YCOL].to_numpy())))

    # Reserved annotation strip below axes (zero text inside data region)
    note.set_xlim(0, 1)
    note.set_ylim(0, 1)
    note.axis("off")

    cols = [("r [95% CI]", 0.65), ("ρ", 0.77), ("RMSE", 0.89), ("n", 1.00)]
    note.text(0.04, 0.98, "Group", color=ps.GRAY, ha="left", va="top")
    for label, xp in cols:
        note.text(xp, 0.98, label, color=ps.GRAY, ha="right", va="top")
    note.plot([0, 1], [0.80, 0.80], color=ps.LIGHT, lw=0.5, clip_on=False)

    for i, (g_label, col_hex, m) in enumerate(rows):
        y_pos = 0.64 - i * 0.24
        note.scatter([0.01], [y_pos], s=11, color=col_hex, lw=0, clip_on=False)
        note.text(0.04, y_pos, g_label, ha="left", va="center")
        vals = [
            f"{m['r']:.2f} [{m['r_lo']:.2f}, {m['r_hi']:.2f}]",
            f"{m['rho']:.2f}",
            f"{m['rmse']:.2f}",
            f"{m['n']:,}",
        ]
        for (_, xp), v_str in zip(cols, vals):
            note.text(xp, y_pos, v_str, ha="right", va="center")

    pdf_out = out_dir / "fig_bindingdb_correlation.pdf"
    ps.save_pdf(fig, pdf_out)

    df.to_csv(out_dir / "fig_bindingdb_correlation_data.csv", index=False)
    metrics_df = pd.DataFrame([{"group": g_label, **m} for g_label, _, m in rows])
    metrics_df.to_csv(out_dir / "fig_bindingdb_correlation_metrics.csv", index=False)
    print(f"[fig_bindingdb_correlation] Wrote {pdf_out} and CSV traces.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
