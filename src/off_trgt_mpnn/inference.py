"""SMILES-Only Inference API for OffTarget-MPNN.

Given ONLY a SMILES string (no 3D crystal structure required at test/inference time),
``OffTargetPredictor`` produces:
  1. Top-K (e.g., Top-3 to Top-10) predicted off-target protein interaction partners
     ranked by the interpolated GPT + Contrastive Similarity MLP score, including:
       - Target Gene Symbol, UniProt ID, Pfam Domain, and STRING Leiden Cluster (CL1..CL10)
       - Predicted binding affinity ``pAffinity`` (-log10 M) and estimated Kd/Ki in uM
       - Vanilla ProteinMPNN backbone-decoded pocket amino-acid sequence
       - Native PLINDER wild-type binding pocket amino-acid sequence + residue IDs
  2. De novo ligand-conditioned ProteinMPNN 21-AA pocket motif sequence decoded
     directly from ``<PKT_LATENT>`` + ligand SE(3) atom tokens.
  3. Continuous off-target pharmacological profile across all 10 STRING Leiden protein classes.
  4. All 22 calibrated Therapeutics Data Commons (TDC) ADMET endpoint predictions.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .chem_featurizer import smiles_to_3d_graph
from .device_utils import resolve_device
from .model import OffTargetMPNN, OffTargetModelConfig
from .protein_mpnn_wrapper import MPNN_ALPHABET
from .rq_codebook import LEIDEN_CLUSTER_ORDER, LEIDEN_IDX_TO_ID
from .tdc_specs import TDC_ADMET_SPECS


@dataclass
class OffTargetHit:
    rank: int
    gene_symbol: str
    uniprot_id: str
    protein_name: str
    pfam: str
    leiden_cluster: str
    leiden_description: str
    reference_ligand_id: str
    pdb_id: str
    joint_similarity_score: float
    binding_probability: float
    predicted_pAffinity: float
    estimated_Kd_uM: float
    proteinmpnn_pocket_sequence: str
    native_pocket_sequence: str
    pocket_residue_ids: str


@dataclass
class CompoundCharacterization:
    smiles: str
    canonical_smiles: str
    inchikey: str
    predicted_semantic_pocket_code: list[int]
    denovo_proteinmpnn_pocket_motif: str
    leiden_cluster_profile: dict[str, dict[str, float | str]]
    top_off_targets: list[OffTargetHit]
    admet_predictions: dict[str, dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PocketReferenceBank:
    """Searchable PLINDER Pocket Reference Bank for Top-K off-target retrieval & sequence readout."""

    def __init__(
        self,
        embeddings: np.ndarray,
        leiden_indices: np.ndarray,
        rq_codes: np.ndarray,
        metadata: list[dict[str, Any]],
        cluster_descriptions: dict[str, str] | None = None,
    ):
        norms = np.linalg.norm(embeddings, axis=-1, keepdims=True)
        self.embeddings = (embeddings / np.maximum(norms, 1e-8)).astype(np.float32)
        self.leiden_indices = leiden_indices.astype(np.int64)
        self.rq_codes = rq_codes.astype(np.int64)
        self.metadata = metadata
        self.cluster_descriptions = cluster_descriptions or {c: c for c in LEIDEN_CLUSTER_ORDER}

    @classmethod
    def load(cls, data_dir: str | Path, splits: Sequence[str] | None = None) -> "PocketReferenceBank":
        root = Path(data_dir)
        npz_path = root / "plinder_pockets.npz"
        meta_path = root / "plinder_pockets_meta.jsonl"
        ont_path = root / "leiden_clusters.json"

        d = np.load(npz_path, allow_pickle=True)
        meta: list[dict[str, Any]] = []
        with open(meta_path, "r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    meta.append(json.loads(line))

        cluster_desc = {}
        if ont_path.exists():
            with open(ont_path, "r", encoding="utf-8") as fh:
                cluster_desc = json.load(fh).get("cluster_descriptions", {})

        embs = d["pocket_emb_256"]
        codes = d["pocket_codes"]
        if splits is not None and "split" in d:
            allowed = set(splits)
            sp_list = d["split"].tolist()
            keep_idx = [i for i, sp in enumerate(sp_list) if str(sp) in allowed]
            embs = embs[keep_idx]
            codes = codes[keep_idx]
            meta = [meta[i] for i in keep_idx]

        return cls(
            embeddings=embs,
            leiden_indices=codes[:, 0],
            rq_codes=codes,
            metadata=meta,
            cluster_descriptions=cluster_desc,
        )


class OffTargetPredictor:
    """End-to-end SMILES -> Top-K Off-Target Pocket Sequences + Affinities + 22 ADMET Predictor."""

    def __init__(
        self,
        model: OffTargetMPNN,
        pocket_bank: PocketReferenceBank | None = None,
        device: str | None = None,
    ):
        self.dev_info = resolve_device(device, enable_amp=False)
        self.device = self.dev_info.device
        self.model = model.to(self.device).eval()
        self.pocket_bank = pocket_bank

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str | Path,
        data_dir: str | Path | None = None,
        device: str | None = None,
    ) -> "OffTargetPredictor":
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg_dict = ckpt.get("model_config", {})
        cfg = OffTargetModelConfig(**cfg_dict) if cfg_dict else OffTargetModelConfig()
        model = OffTargetMPNN(cfg=cfg, quadmet_ckpt_path=None)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)

        bank = None
        if data_dir and (Path(data_dir) / "plinder_pockets.npz").exists():
            bank = PocketReferenceBank.load(data_dir)
        return cls(model=model, pocket_bank=bank, device=device)

    @torch.no_grad()
    def predict_smiles(
        self,
        smiles_list: str | Sequence[str],
        top_k: int = 5,
        deduplicate_targets: bool = True,
        seed: int = 42,
    ) -> list[CompoundCharacterization]:
        if isinstance(smiles_list, str):
            smiles_seq = [smiles_list]
        else:
            smiles_seq = list(smiles_list)

        graphs = [smiles_to_3d_graph(smi, num_confs=1, seed=seed) for smi in smiles_seq]

        z_list, pos_list, chem_list, keep_list, batch_idx = [], [], [], [], []
        for b_i, g in enumerate(graphs):
            n_a = len(g.z)
            z_list.append(torch.from_numpy(g.z))
            pos_list.append(torch.from_numpy(g.pos))
            chem_list.append(torch.from_numpy(g.atom_chem))
            keep_list.append(torch.from_numpy(g.keep_token_mask))
            batch_idx.append(torch.full((n_a,), b_i, dtype=torch.long))

        batch = {
            "z": torch.cat(z_list, dim=0).to(self.device),
            "pos": torch.cat(pos_list, dim=0).to(self.device),
            "atom_chem": torch.cat(chem_list, dim=0).to(self.device),
            "keep_token_mask": torch.cat(keep_list, dim=0).to(self.device),
            "batch": torch.cat(batch_idx, dim=0).to(self.device),
            "global_fp": torch.from_numpy(np.stack([g.global_fp for g in graphs], axis=0)).to(self.device),
        }

        out = self.model(batch, teacher_force_pockets=False)
        admet_logits = out["admet_final_logits"].cpu().numpy()       # [B, 22]
        pred_codes = out["pred_pocket_codes"].cpu().numpy()          # [B, 4]
        seq_logits = out["pocket_seq_logits"].cpu().numpy()          # [B, L_max, 21]
        leiden_probs = out["leiden_probs"].cpu().numpy()             # [B, 10]
        cl_aff = out["cluster_imputed_pAffinity"].cpu().numpy()      # [B, 10]

        t_mean = self.model.admet_target_mean.cpu().numpy()
        t_std = self.model.admet_target_std.cpu().numpy()

        # Score against full PLINDER Reference Pocket Bank if loaded
        bank_sim_np: np.ndarray | None = None
        bank_aff_np: np.ndarray | None = None
        if self.pocket_bank is not None and len(self.pocket_bank.metadata) > 0:
            bank_embs = torch.from_numpy(self.pocket_bank.embeddings).to(self.device)
            bank_leiden = torch.from_numpy(self.pocket_bank.leiden_indices).to(self.device)
            bank_rq = torch.from_numpy(self.pocket_bank.rq_codes).to(self.device)

            sim_mlp_all, aff_mlp_all = self.model.similarity_mlp.score_pairs(out["compound_proj"], bank_embs)
            leiden_logp = F.log_softmax(out["pocket_code_logits"][0], dim=-1)
            rq1_logp = F.log_softmax(out["pocket_code_logits"][1], dim=-1)
            sim_gpt_all = (
                5.0 * (out["pred_pocket_emb"] @ bank_embs.T)
                + leiden_logp[:, bank_leiden]
                + 0.5 * rq1_logp[:, bank_rq[:, 1]]
            )
            joint_all = self.model.similarity_mlp.interpolate(sim_mlp_all, sim_gpt_all)
            # Blend target-specific Similarity MLP affinity with compatibility-gated GPT primary potency prior
            comp_gate = torch.sigmoid((joint_all - joint_all.mean(dim=1, keepdim=True)) / joint_all.std(dim=1, keepdim=True).clamp_min(1e-4))
            gpt_prior = comp_gate * out["pred_affinity_gpt"].unsqueeze(1) + (1.0 - comp_gate) * 4.5
            aff_joint_all = 0.80 * aff_mlp_all + 0.20 * gpt_prior

            bank_sim_np = joint_all.cpu().numpy()
            bank_aff_np = aff_joint_all.cpu().numpy()

        results: list[CompoundCharacterization] = []
        for b_i, g in enumerate(graphs):
            # 1. Decode de novo ligand-conditioned ProteinMPNN pocket motif (20 canonical AAs, length 18)
            aa_idx = seq_logits[b_i, :18, :20].argmax(axis=-1)
            denovo_motif = "".join(MPNN_ALPHABET[int(a)] for a in aa_idx)

            # 2. Calibrated 22 TDC ADMET predictions
            admet_dict: dict[str, dict[str, Any]] = {}
            for spec in TDC_ADMET_SPECS:
                raw_logit = float(admet_logits[b_i, spec.idx])
                if spec.task_type == "regression":
                    val = raw_logit * float(t_std[spec.idx]) + float(t_mean[spec.idx])
                else:
                    val = float(1.0 / (1.0 + np.exp(-np.clip(raw_logit, -30.0, 30.0))))
                admet_dict[spec.tdc_name] = {
                    "value": round(val, 5),
                    "task_type": spec.task_type,
                    "category": spec.category,
                    "tdc_metric": spec.metric,
                }

            # 3. Continuous 10-cluster STRING Leiden interaction profile
            leiden_profile: dict[str, dict[str, float | str]] = {}
            desc_map = self.pocket_bank.cluster_descriptions if self.pocket_bank else {}
            for c_idx, cid in LEIDEN_IDX_TO_ID.items():
                leiden_profile[cid] = {
                    "description": desc_map.get(cid, cid),
                    "target_class_probability": round(float(leiden_probs[b_i, c_idx]), 4),
                    "imputed_class_pAffinity": round(float(cl_aff[b_i, c_idx]), 3),
                }

            # 4. Retrieve Top-K distinct off-target hits with ProteinMPNN & native pocket sequences
            hits: list[OffTargetHit] = []
            if bank_sim_np is not None and bank_aff_np is not None and self.pocket_bank is not None:
                scores_b = bank_sim_np[b_i]
                affs_b = bank_aff_np[b_i]
                order = np.argsort(-scores_b)
                # Calibrate binding probability via temperature-scaled sigmoid around top distribution
                s_mean, s_std = float(np.mean(scores_b)), float(max(np.std(scores_b), 1e-4))

                seen_targets: set[str] = set()
                for cand_idx in order:
                    m = self.pocket_bank.metadata[int(cand_idx)]
                    target_key = (
                        m.get("uniprot_id")
                        or m.get("gene_symbol")
                        or m.get("pfam")
                        or m.get("ligand_id", str(cand_idx))
                    )
                    if deduplicate_targets and target_key in seen_targets:
                        continue
                    seen_targets.add(target_key)

                    sc = float(scores_b[int(cand_idx)])
                    z_sc = (sc - s_mean) / s_std
                    bind_prob = float(1.0 / (1.0 + np.exp(-np.clip(0.85 * z_sc, -20.0, 20.0))))
                    p_aff = float(np.clip(affs_b[int(cand_idx)], 3.0, 12.0))
                    kd_um = float((10.0 ** (-p_aff)) * 1e6)
                    cid = m.get("leiden_cluster", "CL10")

                    hits.append(
                        OffTargetHit(
                            rank=len(hits) + 1,
                            gene_symbol=m.get("gene_symbol") or "UNKNOWN",
                            uniprot_id=m.get("uniprot_id") or "UNKNOWN",
                            protein_name=m.get("protein_name") or "",
                            pfam=m.get("pfam") or "UNKNOWN",
                            leiden_cluster=cid,
                            leiden_description=desc_map.get(cid, cid),
                            reference_ligand_id=m.get("ligand_id", ""),
                            pdb_id=m.get("pdb_id", ""),
                            joint_similarity_score=round(sc, 4),
                            binding_probability=round(bind_prob, 4),
                            predicted_pAffinity=round(p_aff, 3),
                            estimated_Kd_uM=round(kd_um, 4),
                            proteinmpnn_pocket_sequence=m.get("pocket_seq_mpnn", denovo_motif),
                            native_pocket_sequence=m.get("pocket_seq_native", ""),
                            pocket_residue_ids=m.get("pocket_residue_ids", ""),
                        )
                    )
                    if len(hits) >= top_k:
                        break

            results.append(
                CompoundCharacterization(
                    smiles=g.smiles,
                    canonical_smiles=g.canonical_smiles,
                    inchikey=g.inchikey,
                    predicted_semantic_pocket_code=[int(x) for x in pred_codes[b_i].tolist()],
                    denovo_proteinmpnn_pocket_motif=denovo_motif,
                    leiden_cluster_profile=leiden_profile,
                    top_off_targets=hits,
                    admet_predictions=admet_dict,
                )
            )

        return results
