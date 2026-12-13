#!/usr/bin/env python3
"""Figure 4: Joint Compound–Protein Contrastive Co-Embedding UMAP & Sparse-to-Continuous Matrix Interpolation.

FAIR Reproducible Figure Script:
  - Co-embeds Ligand embeddings (`compound_proj` / `<PKT_LATENT>`) and 3D Vanilla ProteinMPNN
    pocket embeddings (`pocket_emb_256`) into a shared UMAP space and computes the sparse
    observed interaction matrix alongside the continuous interpolated `SimilarityImputationMLP`
    matrix (`S^joint = gamma * S^MLP + (1 - gamma) * S^GPT`) across `CL1`..`CL10`.
  - Exports exact CSV traces:
      * `figures/fig04_joint_compound_protein_umap.csv`
      * `figures/fig04b_continuous_interpolated_matrix.csv`
  - Renders publication-quality vector PDF + 300-DPI PNG:
      * `figures/fig04_joint_compound_protein_similarity.pdf`
      * `figures/fig04_joint_compound_protein_similarity.png`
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

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from off_trgt_mpnn.data import Molecule3DCache  # noqa: E402
from off_trgt_mpnn.device_utils import resolve_device  # noqa: E402
from off_trgt_mpnn.model import OffTargetMPNN, OffTargetModelConfig  # noqa: E402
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
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Figure 4 (Joint Compound-Protein UMAP & Continuous Matrix).")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data_processed")
    parser.add_argument("--ckpt-path", type=Path, default=REPO_ROOT / "checkpoints" / "off_trgt_mpnn_best_seed1.pt")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "figures")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    dev_info = resolve_device(args.device, enable_amp=False)

    ckpt = torch.load(args.ckpt_path, map_location="cpu", weights_only=False)
    model = OffTargetMPNN(cfg=OffTargetModelConfig(**ckpt.get("model_config", {})), quadmet_ckpt_path=None)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(dev_info.device).eval()
    gamma_val = float(torch.sigmoid(model.similarity_mlp.interp_logit).item())

    pl_npz = np.load(args.data_dir / "plinder_pockets.npz", allow_pickle=True)
    pkt_embs = pl_npz["pocket_emb_256"].astype(np.float32)
    pkt_embs = pkt_embs / np.maximum(np.linalg.norm(pkt_embs, axis=-1, keepdims=True), 1e-8)
    metas = [
        json.loads(line)
        for line in open(args.data_dir / "plinder_pockets_meta.jsonl", "r", encoding="utf-8")
        if line.strip()
    ]

    # Select 400 stratified PLINDER complexes (40 per cluster CL1..CL10) for crisp co-embedding & 100x100 matrix
    by_cl: dict[str, list[int]] = {c: [] for c in LEIDEN_CLUSTER_ORDER}
    for idx, m in enumerate(metas):
        by_cl[m["leiden_cluster"]].append(idx)

    sel_idx: list[int] = []
    mat_idx: list[int] = []
    for cid in LEIDEN_CLUSTER_ORDER:
        c_list = by_cl[cid]
        sel_idx.extend(c_list[:40])
        mat_idx.extend(c_list[:10])

    cache_3 = args.data_dir / "mol3d_cache_3conf.npz"
    cache_1 = args.data_dir / "mol3d_cache_1conf.npz"
    mol_cache = Molecule3DCache(cache_npz_path=cache_3 if cache_3.exists() else cache_1, num_confs=1)

    sel_smis = [metas[i]["smiles"] for i in sel_idx]
    mol_cache.precompute_many(sel_smis)

    pred_pkt_list, cpd_proj_list, leiden_logp_list = [], [], []
    with torch.no_grad():
        for start in range(0, len(sel_smis), 64):
            chunk = sel_smis[start : start + 64]
            graphs = [mol_cache.get(s, sample_random_conf=False) for s in chunk]
            z_l, pos_l, chem_l, keep_l, b_idx = [], [], [], [], []
            for b_i, g in enumerate(graphs):
                n_a = len(g.z)
                z_l.append(torch.from_numpy(g.z))
                pos_l.append(torch.from_numpy(g.pos))
                chem_l.append(torch.from_numpy(g.atom_chem))
                keep_l.append(torch.from_numpy(g.keep_token_mask))
                b_idx.append(torch.full((n_a,), b_i, dtype=torch.long))
            batch = {
                "z": torch.cat(z_l, dim=0).to(dev_info.device),
                "pos": torch.cat(pos_l, dim=0).to(dev_info.device),
                "atom_chem": torch.cat(chem_l, dim=0).to(dev_info.device),
                "keep_token_mask": torch.cat(keep_l, dim=0).to(dev_info.device),
                "batch": torch.cat(b_idx, dim=0).to(dev_info.device),
                "global_fp": torch.from_numpy(np.stack([g.global_fp for g in graphs], axis=0)).to(dev_info.device),
            }
            out = model(batch, teacher_force_pockets=False)
            pred_pkt_list.append(out["pred_pocket_emb"].cpu().numpy())
            cpd_proj_list.append(out["compound_proj"].cpu().numpy())
            leiden_logp_list.append(F.log_softmax(out["pocket_code_logits"][0], dim=-1).cpu().numpy())

    pred_pkt_arr = np.concatenate(pred_pkt_list, axis=0)   # [N, 256] ligand->predicted pocket in ProteinMPNN space
    cpd_proj_arr = np.concatenate(cpd_proj_list, axis=0)   # [N, 256]
    leiden_logp_arr = np.concatenate(leiden_logp_list, axis=0)
    true_pkt_arr = pkt_embs[sel_idx]                       # [N, 256] true ProteinMPNN pocket

    # Joint co-embedding UMAP of Ligand->Pocket Vectors & True ProteinMPNN Pocket Vectors in S^255
    joint_vecs = np.concatenate([pred_pkt_arr, true_pkt_arr], axis=0)
    joint_coords = umap.UMAP(n_neighbors=22, min_dist=0.20, metric="cosine", random_state=args.seed).fit_transform(joint_vecs)
    n_sel = len(sel_idx)
    lig_xy = joint_coords[:n_sel]
    pkt_xy = joint_coords[n_sel:]

    umap_rows = []
    for k, orig_i in enumerate(sel_idx):
        m = metas[orig_i]
        cos_align = float(np.sum(pred_pkt_arr[k] * true_pkt_arr[k]))
        for modality, xy in [("Compound_Interaction_Vector", lig_xy[k]), ("ProteinMPNN_3D_Pocket", pkt_xy[k])]:
            umap_rows.append(
                {
                    "pair_id": k,
                    "ligand_id": m["ligand_id"],
                    "gene_symbol": m.get("gene_symbol", ""),
                    "uniprot_id": m.get("uniprot_id", ""),
                    "leiden_cluster": m["leiden_cluster"],
                    "p_affinity": round(float(m.get("p_affinity", 0.0)), 4),
                    "modality": modality,
                    "pair_cosine_alignment": round(cos_align, 4),
                    "umap_x": round(float(xy[0]), 5),
                    "umap_y": round(float(xy[1]), 5),
                }
            )
    df_joint = pd.DataFrame(umap_rows)
    df_joint.to_csv(args.out_dir / "fig04_joint_compound_protein_umap.csv", index=False)

    # Build 100x100 Sparse Crystal Matrix vs Continuous Interpolated S^joint Matrix (10 per Leiden cluster)
    sub_pos = [sel_idx.index(i) for i in mat_idx]
    with torch.no_grad():
        c_sub = torch.from_numpy(cpd_proj_arr[sub_pos]).to(dev_info.device)
        p_pred_sub = torch.from_numpy(pred_pkt_arr[sub_pos]).to(dev_info.device)
        p_true_sub = torch.from_numpy(pkt_embs[mat_idx]).to(dev_info.device)
        l_logp_sub = torch.from_numpy(leiden_logp_arr[sub_pos]).to(dev_info.device)
        c_ids_sub = torch.tensor([metas[i]["leiden_idx"] for i in mat_idx], dtype=torch.long, device=dev_info.device)

        s_mlp, a_mlp = model.similarity_mlp.score_pairs(c_sub, p_true_sub)
        s_gpt = 5.0 * (p_pred_sub @ p_true_sub.T) + l_logp_sub[:, c_ids_sub]
        s_joint = model.similarity_mlp.interpolate(s_mlp, s_gpt).cpu().numpy()
        a_mlp_np = a_mlp.cpu().numpy()

    sparse_obs = np.zeros_like(s_joint)
    for k, orig_i in enumerate(mat_idx):
        sparse_obs[k, k] = float(metas[orig_i]["p_affinity"])

    mat_labels = [f"{metas[i]['leiden_cluster']}:{metas[i].get('gene_symbol') or metas[i]['pdb_id']}" for i in mat_idx]
    pd.DataFrame(np.round(s_joint, 4), index=mat_labels, columns=mat_labels).to_csv(
        args.out_dir / "fig04b_continuous_interpolated_matrix.csv"
    )

    # Render 3-panel publication figure
    plt.rcParams.update({"font.size": 9.2, "axes.titlesize": 9.8, "axes.labelsize": 9.5})
    fig = plt.figure(figsize=(16.8, 6.2), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 0.9, 1.0])

    # Panel A: Co-embedding UMAP of Compounds (circles) & ProteinMPNN Pockets (stars)
    ax_a = fig.add_subplot(gs[0, 0])
    # Draw subtle pairing lines for high-affinity pairs
    for k, orig_i in enumerate(sel_idx):
        if metas[orig_i]["p_affinity"] >= 7.5 and k % 2 == 0:
            ax_a.plot(
                [lig_xy[k, 0], pkt_xy[k, 0]],
                [lig_xy[k, 1], pkt_xy[k, 1]],
                color=CLUSTER_PALETTE[metas[orig_i]["leiden_cluster"]],
                alpha=0.22,
                linewidth=0.7,
            )
    for cid in LEIDEN_CLUSTER_ORDER:
        c_mask = np.asarray([metas[i]["leiden_cluster"] == cid for i in sel_idx])
        ax_a.scatter(
            pkt_xy[c_mask, 0],
            pkt_xy[c_mask, 1],
            c=CLUSTER_PALETTE[cid],
            marker="^",
            s=42,
            alpha=0.88,
            edgecolors="#111111",
            linewidths=0.35,
        )
        ax_a.scatter(
            lig_xy[c_mask, 0],
            lig_xy[c_mask, 1],
            c=CLUSTER_PALETTE[cid],
            marker="o",
            s=18,
            alpha=0.75,
            edgecolors="white",
            linewidths=0.2,
            label=cid,
        )
    mean_cos = float(np.mean(np.sum(pred_pkt_arr * true_pkt_arr, axis=-1)))
    ax_a.set_title(f"A. Shared Compound (●) & Pocket (▲) UMAP (Cos={mean_cos:.3f})", fontweight="bold")
    ax_a.set_xlabel("Shared Interaction UMAP-1")
    ax_a.set_ylabel("Shared Interaction UMAP-2")
    ax_a.legend(loc="lower right", ncol=2, fontsize=7.8, frameon=True, title="STRING Leiden")
    ax_a.grid(True, linestyle="--", alpha=0.25)

    # Panel B: Sparse Observed Crystal Interaction Matrix
    ax_b = fig.add_subplot(gs[0, 1])
    im_b = ax_b.imshow(sparse_obs, cmap="Greys", aspect="auto", vmin=0.0, vmax=10.0)
    ticks = np.arange(5, 100, 10)
    ax_b.set_xticks(ticks)
    ax_b.set_xticklabels(LEIDEN_CLUSTER_ORDER, rotation=45, fontsize=8)
    ax_b.set_yticks(ticks)
    ax_b.set_yticklabels(LEIDEN_CLUSTER_ORDER, fontsize=8)
    for boundary in range(10, 100, 10):
        ax_b.axhline(boundary - 0.5, color="#cccccc", linewidth=0.4)
        ax_b.axvline(boundary - 0.5, color="#cccccc", linewidth=0.4)
    ax_b.set_title("B. Sparse Observed Crystal Pairs (1% Dense)", fontweight="bold")
    ax_b.set_xlabel("3D ProteinMPNN Target Pockets (CL1–CL10)")
    ax_b.set_ylabel("Small-Molecule Ligands (CL1–CL10)")
    fig.colorbar(im_b, ax=ax_b, fraction=0.046, pad=0.03, label="Observed pAffinity")

    # Panel C: Continuous Interpolated Similarity-MLP + GPT Matrix (S^joint)
    ax_c = fig.add_subplot(gs[0, 2])
    vmin_j, vmax_j = np.percentile(s_joint, [5, 98])
    im_c = ax_c.imshow(s_joint, cmap="magma", aspect="auto", vmin=vmin_j, vmax=vmax_j)
    ax_c.set_xticks(ticks)
    ax_c.set_xticklabels(LEIDEN_CLUSTER_ORDER, rotation=45, fontsize=8)
    ax_c.set_yticks(ticks)
    ax_c.set_yticklabels(LEIDEN_CLUSTER_ORDER, fontsize=8)
    for boundary in range(10, 100, 10):
        ax_c.axhline(boundary - 0.5, color="white", alpha=0.25, linewidth=0.5)
        ax_c.axvline(boundary - 0.5, color="white", alpha=0.25, linewidth=0.5)
    ax_c.set_title(f"C. Continuous Interpolated S^joint Matrix (γ={gamma_val:.2f})", fontweight="bold")
    ax_c.set_xlabel("3D ProteinMPNN Target Pockets (CL1–CL10)")
    ax_c.set_ylabel("Small-Molecule Ligands (CL1–CL10)")
    fig.colorbar(im_c, ax=ax_c, fraction=0.046, pad=0.03, label="Interpolated Compatibility S^joint")

    fig.savefig(args.out_dir / "fig04_joint_compound_protein_similarity.pdf", dpi=300)
    fig.savefig(args.out_dir / "fig04_joint_compound_protein_similarity.png", dpi=300)
    plt.close(fig)
    print(f"[fig04] Saved Joint Co-Embedding UMAP & Continuous Matrix traces/figures to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
