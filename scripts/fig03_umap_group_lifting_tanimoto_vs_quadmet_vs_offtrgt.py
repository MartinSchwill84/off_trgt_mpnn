#!/usr/bin/env python3
"""Figure 3: Group-Lifting Hypothesis — Tanimoto (2D) vs QuADMET-Former (3D Compound-Only) vs OffTarget-MPNN (3D Protein-Lifted).

FAIR Reproducible Figure Script:
  - Evaluates the central representation hypothesis on PLINDER + TDC ADMET compounds:
      1. 2D Morgan Fingerprint Tanimoto space (`1 - Jaccard`)
      2. Compound-only SE(3) space (`QuADMET-Former Vanilla` 256-d `mol_pooled`)
      3. Group-Lifted OffTarget-MPNN Similarity-MLP space (`group_lifted_emb` 532-d combining
         `e_L`, attention-imputed 3D ProteinMPNN pocket context, and 10-cluster Leiden profile)
  - Computes quantitative resolution & informational richness metrics (10-NN functional class
    purity, 5-fold linear probe accuracy, low-Tanimoto (<0.30) scaffold-hopping recall, and
    Roy-Vetterli spectral effective rank).
  - Exports exact CSV traces & raw embeddings:
      * `figures/fig03_umap_group_lifting_compounds.csv`
      * `figures/fig03b_representation_richness_metrics.csv`
      * `figures/fig03c_tanimoto_vs_embedding_pairs.csv`
      * `figures/embeddings_export.npz`
  - Renders publication-quality vector PDF + 300-DPI PNG:
      * `figures/fig03_umap_group_lifting_comparison.pdf`
      * `figures/fig03_umap_group_lifting_comparison.png`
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
import torch
import torch.nn.functional as F
import umap
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import pairwise_distances
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from off_trgt_mpnn.data import Molecule3DCache  # noqa: E402
from off_trgt_mpnn.device_utils import resolve_device  # noqa: E402
from off_trgt_mpnn.model import OffTargetMPNN, OffTargetModelConfig, VanillaQuADMETBaseline  # noqa: E402
from off_trgt_mpnn.rq_codebook import LEIDEN_CLUSTER_ORDER  # noqa: E402

CLUSTER_PALETTE = {
    "CL1": "#1f77b4",
    "CL2": "#d62728",
    "CL3": "#9467bd",
    "CL4": "#ff7f0e",
    "CL5": "#2ca02c",
    "CL6": "#8c564b",
    "CL7": "#e377c2",
    "CL8": "#17becf",
    "CL9": "#bcbd22",
    "CL10": "#7f7f7f",
    "TDC_ADMET": "#cccccc",
}


def morgan_binary_matrix(smiles_list: list[str], n_bits: int = 1024) -> np.ndarray:
    mat = np.zeros((len(smiles_list), n_bits), dtype=bool)
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        bv = rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=n_bits, useChirality=True)
        for bit in bv.GetOnBits():
            if 0 <= bit < n_bits:
                mat[i, bit] = True
    return mat


def effective_spectral_rank(X: np.ndarray) -> float:
    """Compute Roy & Vetterli (2007) effective rank exp(H(singular_values)) of centered representations."""
    Xc = X - X.mean(axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(Xc, full_matrices=False)
    s_pos = s[s > 1e-9]
    if len(s_pos) == 0:
        return 1.0
    p = s_pos / s_pos.sum()
    entropy = -float(np.sum(p * np.log(p + 1e-12)))
    return float(np.exp(entropy))


def knn_label_purity(dist_mat: np.ndarray, labels: np.ndarray, k: int = 10) -> float:
    nn = NearestNeighbors(n_neighbors=min(k + 1, len(labels)), metric="precomputed")
    nn.fit(dist_mat)
    _, indices = nn.kneighbors(dist_mat)
    nbr_labels = labels[indices[:, 1:]]
    return float(np.mean(nbr_labels == labels[:, None]))


@torch.no_grad()
def extract_representations(
    smiles_list: list[str],
    off_model: OffTargetMPNN,
    van_model: VanillaQuADMETBaseline,
    mol_cache: Molecule3DCache,
    device: torch.device,
    batch_size: int = 64,
) -> dict[str, np.ndarray]:
    mol_cache.precompute_many(smiles_list)
    van_embs, cpd_projs, pkt_preds, lifted_embs, leiden_probs = [], [], [], [], []

    for start in range(0, len(smiles_list), batch_size):
        chunk = smiles_list[start : start + batch_size]
        graphs = [mol_cache.get(smi, sample_random_conf=False) for smi in chunk]
        z_l, pos_l, chem_l, keep_l, b_idx = [], [], [], [], []
        for b_i, g in enumerate(graphs):
            n_a = len(g.z)
            z_l.append(torch.from_numpy(g.z))
            pos_l.append(torch.from_numpy(g.pos))
            chem_l.append(torch.from_numpy(g.atom_chem))
            keep_l.append(torch.from_numpy(g.keep_token_mask))
            b_idx.append(torch.full((n_a,), b_i, dtype=torch.long))

        batch = {
            "z": torch.cat(z_l, dim=0).to(device),
            "pos": torch.cat(pos_l, dim=0).to(device),
            "atom_chem": torch.cat(chem_l, dim=0).to(device),
            "keep_token_mask": torch.cat(keep_l, dim=0).to(device),
            "batch": torch.cat(b_idx, dim=0).to(device),
            "global_fp": torch.from_numpy(np.stack([g.global_fp for g in graphs], axis=0)).to(device),
        }

        q_van = van_model.quadmet(
            z=batch["z"],
            pos=batch["pos"],
            batch=batch["batch"],
            num_graphs=len(chunk),
        )
        van_embs.append(F.normalize(q_van.mol_pooled, dim=-1).cpu().numpy())

        out = off_model(batch, teacher_force_pockets=False)
        cpd_projs.append(out["compound_proj"].cpu().numpy())
        pkt_preds.append(out["pred_pocket_emb"].cpu().numpy())
        lifted_embs.append(out["group_lifted_emb"].cpu().numpy())
        leiden_probs.append(out["leiden_probs"].cpu().numpy())

    return {
        "quadmet_vanilla_256": np.concatenate(van_embs, axis=0),
        "offtrgt_compound_proj_256": np.concatenate(cpd_projs, axis=0),
        "offtrgt_pred_pocket_256": np.concatenate(pkt_preds, axis=0),
        "offtrgt_group_lifted_532": np.concatenate(lifted_embs, axis=0),
        "offtrgt_leiden_probs_10": np.concatenate(leiden_probs, axis=0),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Figure 3 (Group-Lifting UMAP & Richness Comparison).")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data_processed")
    parser.add_argument("--ckpt-dir", type=Path, default=REPO_ROOT / "checkpoints")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "figures")
    parser.add_argument("--n-tdc-sample", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    dev_info = resolve_device(args.device, enable_amp=False)

    # Load seed-1 best checkpoints for OffTarget-MPNN & Vanilla QuADMET-Former
    off_ckpt = torch.load(args.ckpt_dir / "off_trgt_mpnn_best_seed1.pt", map_location="cpu", weights_only=False)
    off_model = OffTargetMPNN(cfg=OffTargetModelConfig(**off_ckpt.get("model_config", {})), quadmet_ckpt_path=None)
    off_model.load_state_dict(off_ckpt["model_state_dict"], strict=True)
    off_model.to(dev_info.device).eval()

    van_ckpt = torch.load(args.ckpt_dir / "quadmet_vanilla_best_seed1.pt", map_location="cpu", weights_only=False)
    van_model = VanillaQuADMETBaseline(ckpt_path=None)
    van_model.load_state_dict(van_ckpt["model_state_dict"], strict=True)
    van_model.to(dev_info.device).eval()

    # Load all 1,200 PLINDER compounds + stratified TDC ADMET molecules
    pl_metas = [
        json.loads(line)
        for line in open(args.data_dir / "plinder_pockets_meta.jsonl", "r", encoding="utf-8")
        if line.strip()
    ]
    tdc_tr = np.load(args.data_dir / "tdc_admet" / "multitask_train_seed1.npz", allow_pickle=True)
    rng = np.random.default_rng(args.seed)
    tdc_smis_all = tdc_tr["smiles"].tolist()
    tdc_mask_all = tdc_tr["mask"]
    obs_cnt = tdc_mask_all.sum(axis=1)
    probs = obs_cnt / max(obs_cnt.sum(), 1.0)
    pick_tdc = np.sort(rng.choice(len(tdc_smis_all), size=min(args.n_tdc_sample, len(tdc_smis_all)), replace=False, p=probs))

    records = []
    for m in pl_metas:
        records.append(
            {
                "sample_id": m["ligand_id"],
                "domain": "PLINDER",
                "smiles": m["smiles"],
                "gene_symbol": m.get("gene_symbol", ""),
                "leiden_cluster": m["leiden_cluster"],
                "leiden_idx": int(m["leiden_idx"]),
                "p_affinity": float(m.get("p_affinity", 0.0)),
                "split": m.get("dataset_split", "train"),
            }
        )
    for idx in pick_tdc:
        records.append(
            {
                "sample_id": f"TDC_{int(idx)}",
                "domain": "TDC_ADMET",
                "smiles": str(tdc_smis_all[int(idx)]),
                "gene_symbol": "",
                "leiden_cluster": "TDC_ADMET",
                "leiden_idx": -1,
                "p_affinity": np.nan,
                "split": "train",
            }
        )
    df_meta = pd.DataFrame(records)
    smiles_list = df_meta["smiles"].tolist()

    cache_3 = args.data_dir / "mol3d_cache_3conf.npz"
    cache_1 = args.data_dir / "mol3d_cache_1conf.npz"
    mol_cache = Molecule3DCache(cache_npz_path=cache_3 if cache_3.exists() else cache_1, num_confs=1)

    reps = extract_representations(smiles_list, off_model, van_model, mol_cache, dev_info.device)
    fp_bin = morgan_binary_matrix(smiles_list, n_bits=1024)

    # Standardize group-lifted representation before cosine distance & UMAP so affinity/prob & 256-d vectors balance
    lifted_norm = StandardScaler().fit_transform(reps["offtrgt_group_lifted_532"])
    lifted_norm = lifted_norm / np.maximum(np.linalg.norm(lifted_norm, axis=-1, keepdims=True), 1e-8)

    # Distance matrices
    dist_tanimoto = pairwise_distances(fp_bin, metric="jaccard")
    dist_quadmet = pairwise_distances(reps["quadmet_vanilla_256"], metric="cosine")
    dist_lifted = pairwise_distances(lifted_norm, metric="cosine")

    # Compute UMAP projections
    umap_tan = umap.UMAP(n_neighbors=25, min_dist=0.22, metric="precomputed", random_state=args.seed).fit_transform(dist_tanimoto)
    umap_quad = umap.UMAP(n_neighbors=25, min_dist=0.22, metric="cosine", random_state=args.seed).fit_transform(reps["quadmet_vanilla_256"])
    umap_lift = umap.UMAP(n_neighbors=25, min_dist=0.22, metric="cosine", random_state=args.seed).fit_transform(lifted_norm)

    df_meta["inferred_leiden_cluster"] = [LEIDEN_CLUSTER_ORDER[int(c)] for c in reps["offtrgt_leiden_probs_10"].argmax(axis=1)]
    df_meta["umap_tanimoto_x"] = np.round(umap_tan[:, 0], 5)
    df_meta["umap_tanimoto_y"] = np.round(umap_tan[:, 1], 5)
    df_meta["umap_quadmet_x"] = np.round(umap_quad[:, 0], 5)
    df_meta["umap_quadmet_y"] = np.round(umap_quad[:, 1], 5)
    df_meta["umap_offtrgt_lifted_x"] = np.round(umap_lift[:, 0], 5)
    df_meta["umap_offtrgt_lifted_y"] = np.round(umap_lift[:, 1], 5)
    df_meta.to_csv(args.out_dir / "fig03_umap_group_lifting_compounds.csv", index=False)

    # Save full embedding export archive
    np.savez_compressed(
        args.out_dir / "embeddings_export.npz",
        sample_id=df_meta["sample_id"].to_numpy(dtype=object),
        domain=df_meta["domain"].to_numpy(dtype=object),
        leiden_cluster=df_meta["leiden_cluster"].to_numpy(dtype=object),
        morgan_1024=fp_bin.astype(np.uint8),
        quadmet_vanilla_256=reps["quadmet_vanilla_256"].astype(np.float32),
        offtrgt_compound_proj_256=reps["offtrgt_compound_proj_256"].astype(np.float32),
        offtrgt_pred_pocket_256=reps["offtrgt_pred_pocket_256"].astype(np.float32),
        offtrgt_group_lifted_532=reps["offtrgt_group_lifted_532"].astype(np.float32),
    )

    # Quantitative Richness & Resolution Metrics on PLINDER functional ligands (n=1,200 across CL1..CL10)
    pl_idx = np.flatnonzero((df_meta["domain"] == "PLINDER").to_numpy())
    y_pl = df_meta.loc[pl_idx, "leiden_idx"].to_numpy(dtype=int)

    d_tan_pl = dist_tanimoto[np.ix_(pl_idx, pl_idx)]
    d_quad_pl = dist_quadmet[np.ix_(pl_idx, pl_idx)]
    d_cpd_pl = pairwise_distances(reps["offtrgt_compound_proj_256"][pl_idx], metric="cosine")
    d_lift_pl = dist_lifted[np.ix_(pl_idx, pl_idx)]

    # Scaffold-hopping recall: same Leiden functional class with low 2D Tanimoto (<0.30, i.e. distance > 0.70)
    same_cl_mat = (y_pl[:, None] == y_pl[None, :]) & (~np.eye(len(pl_idx), dtype=bool))
    low_tan_same_cl = same_cl_mat & (d_tan_pl > 0.70)

    def _probe_acc(X_feat: np.ndarray) -> float:
        clf = LogisticRegression(max_iter=600, C=1.0)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
        return float(np.mean(cross_val_score(clf, StandardScaler().fit_transform(X_feat), y_pl, cv=cv)))

    def _scaf_hop_recall(d_mat: np.ndarray) -> float:
        thresh = float(np.percentile(d_mat[~np.eye(len(d_mat), dtype=bool)], 15.0))
        return float(np.mean(d_mat[low_tan_same_cl] <= thresh)) if low_tan_same_cl.any() else 0.0

    richness_rows = [
        {
            "representation": "2D Morgan Fingerprint (Tanimoto)",
            "dim": 1024,
            "knn10_functional_purity": round(knn_label_purity(d_tan_pl, y_pl, k=10), 4),
            "cv5_functional_probe_acc": round(_probe_acc(fp_bin[pl_idx].astype(np.float32)), 4),
            "low_tanimoto_scaffold_hop_recall": round(_scaf_hop_recall(d_tan_pl), 4),
            "effective_spectral_rank": round(effective_spectral_rank(fp_bin[pl_idx].astype(np.float32)), 2),
        },
        {
            "representation": "QuADMET-Former Vanilla (3D Compound-Only)",
            "dim": 256,
            "knn10_functional_purity": round(knn_label_purity(d_quad_pl, y_pl, k=10), 4),
            "cv5_functional_probe_acc": round(_probe_acc(reps["quadmet_vanilla_256"][pl_idx]), 4),
            "low_tanimoto_scaffold_hop_recall": round(_scaf_hop_recall(d_quad_pl), 4),
            "effective_spectral_rank": round(effective_spectral_rank(reps["quadmet_vanilla_256"][pl_idx]), 2),
        },
        {
            "representation": "OffTarget-MPNN Compound Proj (e_L, 256-d)",
            "dim": 256,
            "knn10_functional_purity": round(knn_label_purity(d_cpd_pl, y_pl, k=10), 4),
            "cv5_functional_probe_acc": round(_probe_acc(reps["offtrgt_compound_proj_256"][pl_idx]), 4),
            "low_tanimoto_scaffold_hop_recall": round(_scaf_hop_recall(d_cpd_pl), 4),
            "effective_spectral_rank": round(effective_spectral_rank(reps["offtrgt_compound_proj_256"][pl_idx]), 2),
        },
        {
            "representation": "OffTarget-MPNN Group-Lifted Similarity-MLP (532-d)",
            "dim": 532,
            "knn10_functional_purity": round(knn_label_purity(d_lift_pl, y_pl, k=10), 4),
            "cv5_functional_probe_acc": round(_probe_acc(lifted_norm[pl_idx]), 4),
            "low_tanimoto_scaffold_hop_recall": round(_scaf_hop_recall(d_lift_pl), 4),
            "effective_spectral_rank": round(effective_spectral_rank(lifted_norm[pl_idx]), 2),
        },
    ]
    df_rich = pd.DataFrame(richness_rows)
    df_rich.to_csv(args.out_dir / "fig03b_representation_richness_metrics.csv", index=False)

    # Sample 4,000 pairwise distances on PLINDER for Panel D Tanimoto vs Embedding Similarity scatter trace
    tri_i, tri_j = np.triu_indices(len(pl_idx), k=1)
    pick_pairs = rng.choice(len(tri_i), size=min(4000, len(tri_i)), replace=False)
    pi, pj = tri_i[pick_pairs], tri_j[pick_pairs]
    df_pairs = pd.DataFrame(
        {
            "tanimoto_sim": np.round(1.0 - d_tan_pl[pi, pj], 4),
            "quadmet_cosine_sim": np.round(1.0 - d_quad_pl[pi, pj], 4),
            "offtrgt_lifted_cosine_sim": np.round(1.0 - d_lift_pl[pi, pj], 4),
            "same_leiden_cluster": (y_pl[pi] == y_pl[pj]).astype(int),
        }
    )
    df_pairs.to_csv(args.out_dir / "fig03c_tanimoto_vs_embedding_pairs.csv", index=False)

    # Render 2x2 publication figure
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.8, "axes.labelsize": 9.8})
    fig, axes = plt.subplots(2, 2, figsize=(15.2, 12.2), constrained_layout=True)

    panels = [
        (axes[0, 0], "umap_tanimoto_x", "umap_tanimoto_y", "A. 2D Topological Tanimoto Space (Morgan ECFP4)", df_rich.iloc[0]),
        (axes[0, 1], "umap_quadmet_x", "umap_quadmet_y", "B. Compound-Only SE(3) Space (QuADMET-Former Vanilla)", df_rich.iloc[1]),
        (axes[1, 0], "umap_offtrgt_lifted_x", "umap_offtrgt_lifted_y", "C. 3D Protein-Interaction Group-Lifted Space (OffTarget-MPNN)", df_rich.iloc[3]),
    ]
    for ax, xcol, ycol, title, m_row in panels:
        sub_tdc = df_meta[df_meta["domain"] == "TDC_ADMET"]
        ax.scatter(
            sub_tdc[xcol],
            sub_tdc[ycol],
            c="#d9d9d9",
            s=11,
            alpha=0.45,
            label="TDC ADMET Background",
        )
        for cid in LEIDEN_CLUSTER_ORDER:
            sub = df_meta[(df_meta["domain"] == "PLINDER") & (df_meta["leiden_cluster"] == cid)]
            ax.scatter(
                sub[xcol],
                sub[ycol],
                c=CLUSTER_PALETTE[cid],
                s=20,
                alpha=0.84,
                edgecolors="white",
                linewidths=0.22,
                label=cid,
            )
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("UMAP-1")
        ax.set_ylabel("UMAP-2")
        ax.text(
            0.02,
            0.97,
            f"10-NN Functional Purity: {m_row['knn10_functional_purity']*100:.1f}%\n"
            f"5-Fold Functional Probe: {m_row['cv5_functional_probe_acc']*100:.1f}%\n"
            f"Scaffold-Hop Recall (<0.3 Tan): {m_row['low_tanimoto_scaffold_hop_recall']*100:.1f}%",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8.4,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.88, "edgecolor": "#666666"},
        )
        ax.grid(True, linestyle="--", alpha=0.25)

    axes[0, 0].legend(loc="lower right", ncol=3, fontsize=7.5, frameon=True)

    # Panel D: Quantitative Resolution & Scaffold-Hopping Comparison Bar Plot
    ax_d = axes[1, 1]
    metric_cols = ["knn10_functional_purity", "cv5_functional_probe_acc", "low_tanimoto_scaffold_hop_recall"]
    metric_names = ["10-NN Target Class\nPurity", "5-Fold Linear Probe\nTarget Accuracy", "Low-Tanimoto (<0.30)\nScaffold-Hop Recall"]
    x_pos = np.arange(len(metric_cols))
    width = 0.20
    rep_colors = ["#7f7f7f", "#1f77b4", "#ff7f0e", "#d62728"]
    short_rep_names = [
        "2D Morgan Tanimoto",
        "QuADMET-Former (3D Cpd-Only)",
        "OffTarget-MPNN (e_L 256-d)",
        "OffTarget-MPNN Group-Lifted (532-d)",
    ]
    for r_idx, (_, r_row) in enumerate(df_rich.iterrows()):
        vals = [float(r_row[mc]) * 100.0 for mc in metric_cols]
        bars = ax_d.bar(
            x_pos + (r_idx - 1.5) * width,
            vals,
            width=width,
            color=rep_colors[r_idx],
            edgecolor="#222222",
            linewidth=0.6,
            label=short_rep_names[r_idx],
        )
        for b in bars:
            h = b.get_height()
            ax_d.text(b.get_x() + b.get_width() / 2.0, h + 0.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5)

    ax_d.set_xticks(x_pos)
    ax_d.set_xticklabels(metric_names, fontsize=9.2)
    ax_d.set_ylabel("Functional Target Resolution (%)")
    ax_d.set_ylim(0, max(100.0, df_rich[metric_cols].to_numpy().max() * 118.0))
    ax_d.set_title("D. Quantitative Proof of Group-Lifting Representation Richness", fontweight="bold")
    ax_d.legend(loc="upper left", fontsize=8.3, frameon=True)
    ax_d.grid(axis="y", linestyle="--", alpha=0.35)

    fig.savefig(args.out_dir / "fig03_umap_group_lifting_comparison.pdf", dpi=300)
    fig.savefig(args.out_dir / "fig03_umap_group_lifting_comparison.png", dpi=300)
    plt.close(fig)
    print(f"[fig03] Saved Group-Lifting UMAPs, embeddings_export.npz, and richness CSV traces to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
