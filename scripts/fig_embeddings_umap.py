#!/usr/bin/env python3
"""fig_embeddings_umap.py - Three comparable embedding UMAP panels in one 178 mm figure.

Follows Python_plot_rules_for_publication_figures.md (Figures B1 to B3):
  - Built in ONE script from ONE config on identical compounds & row order (N = 2,200:
    1,200 leak-free PLINDER ligands + 1,000 stratified TDC ADMET molecules)
  - Identical projection method & hyperparameters (UMAP n_neighbors=15, min_dist=0.1, random_state=0);
    only the input representation and distance metric differ:
      a: Tanimoto, ECFP4 (jaccard)
      b: QuADMET-Former (cosine)
      c: OffTarget-MPNN (cosine)
  - Vector PDF at COL2 (178 mm) width, Type 42 fonts, rasterized scatter layers only, no grids/titles
  - Consistent 4-hue ps.PALETTE + ps.LIGHT gray background across all 3 panels:
      * Light gray (#C9C9C9): TDC ADMET & background scaffolds
      * Blue   (#2B5C8A): CL2 Receptor/non-receptor tyrosine kinases
      * Orange (#D1783A): CL6 CYP450 & xenobiotic monooxygenases
      * Teal   (#3C8D83): CL1 Nucleotide & carbonic anhydrase enzymes
      * Plum   (#8C5A8F): CL3 Chromatin & nuclear hormone receptors
  - Reserved strip below each panel reports distance metric and trustworthiness T(15)
  - Exports fig_embeddings_umap.pdf, fig_embeddings_umap.csv, fig_embeddings_coords.npz,
    and companion table02_embedding_resolution.{csv,tex,md}.

Environment: Python 3.12.3, numpy 2.4.1, scikit-learn 1.8.0, umap-learn 0.5.12, matplotlib 3.10.8
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import trustworthiness
from sklearn.metrics import pairwise_distances
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import umap

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

import pubstyle as ps  # noqa: E402

SEED = 0
PROJECTION = dict(n_neighbors=15, min_dist=0.1, n_components=2, random_state=SEED)

HIGHLIGHT_CLUSTERS = [
    ("CL2", "CL2 Tyrosine kinases", "blue"),
    ("CL6", "CL6 CYP450 metabolism", "orange"),
    ("CL1", "CL1 Metabolic / CA enzymes", "teal"),
    ("CL3", "CL3 Nuclear / chromatin", "plum"),
]


def effective_spectral_rank(X: np.ndarray) -> float:
    Xc = X - X.mean(axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(Xc, full_matrices=False)
    s_pos = s[s > 1e-9]
    p = s_pos / s_pos.sum()
    return float(np.exp(-np.sum(p * np.log(p + 1e-12))))


def knn10_purity(dist_mat: np.ndarray, labels: np.ndarray, k: int = 10) -> float:
    nn = NearestNeighbors(n_neighbors=k + 1, metric="precomputed").fit(dist_mat)
    _, idx = nn.kneighbors(dist_mat)
    return float(np.mean(labels[idx[:, 1:]] == labels[:, None]))


def main() -> int:
    ps.apply()

    emb_npz = np.load(REPO_ROOT / "figures" / "embeddings_export.npz", allow_pickle=True)
    meta_raw = pd.read_csv(REPO_ROOT / "figures" / "fig03_umap_group_lifting_compounds.csv")
    out_dir = REPO_ROOT / "figures_chemrxiv"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Deduplicate to strictly unique canonical SMILES (N = 1,836: 838 unique PLINDER + 998 unique TDC_ADMET)
    # so identical cofactors across crystal structures do not form 0-distance cliques or leak across CV folds.
    meta_raw["_orig_idx"] = np.arange(len(meta_raw))
    meta_raw["_is_plinder"] = (meta_raw["domain"] == "PLINDER").astype(int)
    meta_dedup = (
        meta_raw.sort_values(["_is_plinder", "p_affinity"], ascending=[False, False])
        .drop_duplicates(subset=["smiles"], keep="first")
        .sort_values("_orig_idx")
        .reset_index(drop=True)
    )
    uniq_idx = meta_dedup["_orig_idx"].to_numpy()
    meta_csv = meta_dedup.drop(columns=["_orig_idx", "_is_plinder"])

    # Identical compound order across all three spaces (N = 1,836 <= 5,000)
    X_ecfp = emb_npz["morgan_1024"][uniq_idx].astype(bool)
    X_quad = emb_npz["quadmet_vanilla_256"][uniq_idx].astype(np.float32)
    X_lift_raw = emb_npz["offtrgt_group_lifted_532"][uniq_idx].astype(np.float32)
    X_lift = StandardScaler().fit_transform(X_lift_raw).astype(np.float32)
    X_lift = X_lift / np.maximum(np.linalg.norm(X_lift, axis=-1, keepdims=True), 1e-8)

    clusters = meta_csv["leiden_cluster"].astype(str).to_numpy()
    domains = meta_csv["domain"].astype(str).to_numpy()

    spaces = [
        {"name": "Tanimoto, ECFP4", "X": X_ecfp, "metric": "jaccard"},
        {"name": "QuADMET-Former", "X": X_quad, "metric": "cosine"},
        {"name": "OffTarget-MPNN", "X": X_lift, "metric": "cosine"},
    ]

    fig, axs = plt.subplots(
        2,
        3,
        figsize=(ps.COL2, ps.COL2 / 3 * 1.28),
        gridspec_kw={"height_ratios": [1.0, 0.15]},
    )

    highlight_set = {c for c, _, _ in HIGHLIGHT_CLUSTERS}
    bg_mask = np.asarray([c not in highlight_set for c in clusters], dtype=bool)

    coords_list = []
    trust_list = []

    for col, (sp, tag) in enumerate(zip(spaces, "abc")):
        ax, note = axs[0, col], axs[1, col]
        X = sp["X"]
        metric = sp["metric"]

        # Exact precomputed distance guarantees identical distance definition for UMAP and trustworthiness
        D = pairwise_distances(X, metric=metric)
        Z = umap.UMAP(metric="precomputed", **PROJECTION).fit_transform(D)
        T15 = float(trustworthiness(D, Z, n_neighbors=15, metric="precomputed"))

        coords_list.append(Z)
        trust_list.append(T15)

        # Draw gray background context first, then 4 consistent palette groups in fixed order
        ax.scatter(
            Z[bg_mask, 0],
            Z[bg_mask, 1],
            s=2.0,
            color=ps.LIGHT,
            alpha=0.65,
            lw=0,
            rasterized=True,
            zorder=1,
        )
        for cid, _, pal_key in HIGHLIGHT_CLUSTERS:
            m = clusters == cid
            ax.scatter(
                Z[m, 0],
                Z[m, 1],
                s=3.2,
                color=ps.PALETTE[pal_key],
                alpha=0.82,
                lw=0,
                rasterized=True,
                zorder=2,
            )

        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel("UMAP 1")
        if col == 0:
            ax.set_ylabel("UMAP 2")
        else:
            ax.set_ylabel("")
        ps.panel_letter(ax, tag)
        ax.text(0.09, 1.04, sp["name"], transform=ax.transAxes, color=ps.GRAY, ha="left", va="bottom")

        note.axis("off")
        note.text(
            0.0,
            0.5,
            f"{metric} · T(15) = {T15:.2f}",
            transform=note.transAxes,
            color=ps.GRAY,
            ha="left",
            va="center",
        )

    handles = [
        Line2D([], [], marker="o", ls="", ms=3.2, color=ps.LIGHT, label="TDC & other folds"),
        *[
            Line2D([], [], marker="o", ls="", ms=3.5, color=ps.PALETTE[pk], label=lbl)
            for _, lbl, pk in HIGHLIGHT_CLUSTERS
        ],
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3)

    pdf_out = out_dir / "fig_embeddings_umap.pdf"
    ps.save_pdf(fig, pdf_out)

    # Save exact plotted coordinates CSV & NPZ
    out_csv = meta_csv[["sample_id", "domain", "smiles", "gene_symbol", "leiden_cluster", "p_affinity"]].copy()
    out_csv["umap_ecfp4_x"] = np.round(coords_list[0][:, 0], 5)
    out_csv["umap_ecfp4_y"] = np.round(coords_list[0][:, 1], 5)
    out_csv["umap_quadmet_x"] = np.round(coords_list[1][:, 0], 5)
    out_csv["umap_quadmet_y"] = np.round(coords_list[1][:, 1], 5)
    out_csv["umap_offtrgt_x"] = np.round(coords_list[2][:, 0], 5)
    out_csv["umap_offtrgt_y"] = np.round(coords_list[2][:, 1], 5)
    out_csv.to_csv(out_dir / "fig_embeddings_umap.csv", index=False)

    np.savez_compressed(
        out_dir / "fig_embeddings_coords.npz",
        sample_id=out_csv["sample_id"].to_numpy(dtype=object),
        leiden_cluster=clusters,
        domain=domains,
        Z_ecfp4=coords_list[0],
        Z_quadmet=coords_list[1],
        Z_offtrgt=coords_list[2],
    )

    # Companion Table 2: quantitative functional resolution metrics on PLINDER ligands (n=1,200 across CL1..CL10)
    pl_idx = np.flatnonzero(domains == "PLINDER")
    y_pl = meta_csv.loc[pl_idx, "leiden_idx"].to_numpy(dtype=int)
    d_tan_pl = pairwise_distances(X_ecfp[pl_idx], metric="jaccard")
    same_cl = (y_pl[:, None] == y_pl[None, :]) & (~np.eye(len(pl_idx), dtype=bool))
    low_tan = same_cl & (d_tan_pl > 0.70)

    table_rows = []
    for sp, t15 in zip(spaces, trust_list):
        Xp = sp["X"][pl_idx].astype(np.float32)
        Dp = pairwise_distances(sp["X"][pl_idx], metric=sp["metric"])
        pur = knn10_purity(Dp, y_pl, k=10)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        probe = float(
            np.mean(
                cross_val_score(
                    LogisticRegression(max_iter=600, C=1.0),
                    StandardScaler().fit_transform(Xp),
                    y_pl,
                    cv=cv,
                )
            )
        )
        thr = float(np.percentile(Dp[~np.eye(len(Dp), dtype=bool)], 15.0))
        hop = float(np.mean(Dp[low_tan] <= thr))
        erank = effective_spectral_rank(Xp)
        table_rows.append(
            {
                "Representation": sp["name"],
                "Dim": int(Xp.shape[1]),
                "Metric": sp["metric"],
                "T_15": round(t15, 3),
                "kNN10_purity": round(pur, 3),
                "Probe_5fold_acc": round(probe, 3),
                "Scaffold_hop_recall": round(hop, 3),
                "Effective_rank": round(erank, 1),
            }
        )
    df_t2 = pd.DataFrame(table_rows)
    df_t2.to_csv(out_dir / "table02_embedding_resolution.csv", index=False)
    print(f"[fig_embeddings_umap] Wrote {pdf_out}, CSV/NPZ traces, and table02_embedding_resolution.csv.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
