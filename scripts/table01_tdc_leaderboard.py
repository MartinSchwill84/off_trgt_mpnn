#!/usr/bin/env python3
"""table01_tdc_leaderboard.py - Booktabs Table 1 for 5-seed TDC ADMET Leaderboard comparison.

Follows Python_plot_rules_for_publication_figures.md (Tables for the PDF):
  - Plain three-rule booktabs table (no vertical lines, no shading, no color, <= 7 columns)
  - Copied directly from predictions/tdc_leaderboard_report.json (PyTDC evaluate_many verified)
  - Best value per benchmark in bold; units/metrics in column headers; 5-seed mean +/- std.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from off_trgt_mpnn.tdc_specs import TDC_ADMET_SPECS  # noqa: E402


def main() -> int:
    rep_path = REPO_ROOT / "predictions" / "tdc_leaderboard_report.json"
    out_dir = REPO_ROOT / "figures_chemrxiv"
    out_dir.mkdir(parents=True, exist_ok=True)

    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    off_m = rep["off_trgt_mpnn"]["tdc_metrics_mean_std"]
    van_m = rep["quadmet_vanilla"]["tdc_metrics_mean_std"]

    rows = []
    for spec in TDC_ADMET_SPECS:
        o_mu, o_sd = off_m[spec.csv_prefix]
        v_mu, v_sd = van_m[spec.csv_prefix]
        off_better = (o_mu > v_mu) if spec.higher_is_better else (o_mu < v_mu)
        if spec.higher_is_better:
            rel_pct = 100.0 * (o_mu - v_mu) / max(abs(v_mu), 0.05)
        else:
            rel_pct = 100.0 * (v_mu - o_mu) / max(abs(v_mu), 1e-6)
        rows.append(
            {
                "idx": spec.idx + 1,
                "category": spec.category,
                "benchmark": spec.tdc_name,
                "metric": f"{spec.metric.upper()} ({'↑' if spec.higher_is_better else '↓'})",
                "quadmet_mean": round(float(v_mu), 4),
                "quadmet_std": round(float(v_sd), 4),
                "offtrgt_mean": round(float(o_mu), 4),
                "offtrgt_std": round(float(o_sd), 4),
                "rel_delta_pct": round(float(rel_pct), 1),
                "winner": "OffTarget-MPNN" if off_better else "QuADMET-Former",
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "table01_tdc_leaderboard.csv", index=False)

    # Plain 6-column booktabs LaTeX table (<= 7 columns)
    tex = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Official 5-seed scaffold-split evaluation across the 22 Therapeutics Data Commons (TDC) ADMET Benchmark Group endpoints (mean $\pm$ SD, seeds $1\dots 5$, verified via \texttt{PyTDC} \texttt{admet\_group.evaluate\_many()}). Bold indicates superior 5-seed mean performance.}",
        r"\label{tab:tdc_leaderboard}",
        r"\begin{tabular}{lllrrr}",
        r"\toprule",
        r"Benchmark & Category & Metric & QuADMET-Former & OffTarget-MPNN & $\Delta$ (\%) \\",
        r"\midrule",
    ]
    md = [
        "| Benchmark | Category | Metric | QuADMET-Former (mean ± SD) | OffTarget-MPNN (mean ± SD) | Δ (%) |",
        "| :--- | :--- | :--- | ---: | ---: | ---: |",
    ]

    for r in df.itertuples(index=False):
        b_tex = r.benchmark.replace("_", r"\_")
        m_tex = r.metric.replace("↑", r"$\uparrow$").replace("↓", r"$\downarrow$")
        q_raw = f"{r.quadmet_mean:.3f} $\\pm$ {r.quadmet_std:.3f}"
        o_raw = f"{r.offtrgt_mean:.3f} $\\pm$ {r.offtrgt_std:.3f}"
        q_md = f"{r.quadmet_mean:.3f} ± {r.quadmet_std:.3f}"
        o_md = f"{r.offtrgt_mean:.3f} ± {r.offtrgt_std:.3f}"
        if r.winner == "OffTarget-MPNN":
            o_tex_s, q_tex_s = f"\\textbf{{{o_raw}}}", q_raw
            o_md_s, q_md_s = f"**{o_md}**", q_md
        else:
            o_tex_s, q_tex_s = o_raw, f"\\textbf{{{q_raw}}}"
            o_md_s, q_md_s = o_md, f"**{q_md}**"
        sign = "+" if r.rel_delta_pct >= 0 else ""
        tex.append(f"{b_tex} & {r.category} & {m_tex} & {q_tex_s} & {o_tex_s} & {sign}{r.rel_delta_pct:.1f} \\\\")
        md.append(f"| {r.benchmark} | {r.category} | {r.metric} | {q_md_s} | {o_md_s} | {sign}{r.rel_delta_pct:.1f}% |")

    tex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (out_dir / "table01_tdc_leaderboard.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    (out_dir / "table01_tdc_leaderboard.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[table01_tdc_leaderboard] Wrote CSV, booktabs LaTeX, and Markdown tables to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
