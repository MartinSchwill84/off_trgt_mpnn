"""Vanilla ProteinMPNN SE(3) Pocket Encoder, 3D Pocket Extractor, and Sequence Decoder.

Wraps upstream Vanilla ProteinMPNN (``v_48_020.pt``, 3 encoder layers + 3 decoder
layers, hidden_dim=128, k_neighbors=48) so ``off_trgt_mpnn`` is 100% self-contained
for transfer to NVIDIA GB10.

Capabilities:
  1. Encodes protein PDB backbones (``main_chain.pdb`` or ``complex.pdb``) into
     SE(3)-invariant residue representations ``h_V`` ([L, 128]) and multi-layer
     representations ``h_V_layers`` ([L, 3, 128]).
  2. Extracts the ligand-contacting 3D binding pocket using heavy-atom ligand
     coordinates from ``ligand.sdf`` (or ``complex.pdb`` HETATM records), returning:
       - ``pocket_emb_256``: [256] mean+max pooled SE(3) pocket representation
       - ``pocket_residue_h``: [L_pkt, 128] ordered residue embeddings of the pocket
       - ``pocket_seq_native``: wild-type pocket amino-acid sequence
       - ``pocket_seq_mpnn``: ProteinMPNN-decoded pocket sequence from the 3D backbone
       - ``mpnn_pocket_recovery``: sequence recovery fraction on the binding pocket
       - ``pocket_residue_ids``: semicolon-joined chain:resnumAA tags
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem

from ._vendor.protein_mpnn_utils import (
    ProteinMPNN,
    cat_neighbors_nodes,
    gather_nodes,
    parse_PDB,
    tied_featurize,
)
from .logging_utils import repo_root

MPNN_ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"
AA_TO_IDX = {aa: idx for idx, aa in enumerate(MPNN_ALPHABET)}


@dataclass
class PocketEncoding:
    """Extracted SE(3) pocket representation and native + ProteinMPNN sequences."""

    pdb_path: str
    n_total_residues: int
    n_pocket_residues: int
    pocket_emb_256: np.ndarray       # [256] float32 (mean + max of final h_V over pocket)
    pocket_emb_384: np.ndarray       # [384] float32 (mean over pocket of all 3 encoder layers)
    pocket_residue_h: np.ndarray     # [L_pkt, 128] float32 per-residue final h_V
    pocket_seq_native: str           # Native pocket amino-acid sequence (e.g. "QFHWLHT...")
    pocket_seq_mpnn: str             # Vanilla ProteinMPNN backbone-decoded pocket sequence
    mpnn_pocket_recovery: float      # Exact residue match rate between native and MPNN decoded
    pocket_residue_ids: str          # e.g. "A:92Q;A:94H;A:96H;..."


def default_proteinmpnn_ckpt() -> Path:
    return repo_root() / "weights" / "proteinmpnn" / "vanilla_model_weights" / "v_48_020.pt"


def read_sdf_heavy_xyz(sdf_path: str | Path) -> np.ndarray:
    """Extract [N_heavy, 3] heavy-atom 3D coordinates from a PLINDER ``ligand.sdf`` file."""
    p = Path(sdf_path)
    if not p.exists():
        return np.zeros((0, 3), dtype=np.float32)

    try:
        suppl = Chem.SDMolSupplier(str(p), sanitize=False, removeHs=False)
        for mol in suppl:
            if mol is None or mol.GetNumConformers() == 0:
                continue
            conf = mol.GetConformer()
            coords = []
            for idx, atom in enumerate(mol.GetAtoms()):
                if atom.GetAtomicNum() > 1:
                    pt = conf.GetAtomPosition(idx)
                    coords.append([pt.x, pt.y, pt.z])
            if coords:
                return np.asarray(coords, dtype=np.float32)
    except Exception:
        pass

    # Pure-text V2000/V3000 fallback parser
    coords_fb: list[list[float]] = []
    with open(p, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) >= 4 and parts[3].isalpha() and parts[3] not in ("H", "D", "M", "V2000", "V3000"):
                try:
                    x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
                    coords_fb.append([x, y, z])
                except ValueError:
                    continue
    if coords_fb:
        return np.asarray(coords_fb, dtype=np.float32)
    return np.zeros((0, 3), dtype=np.float32)


def read_pdb_hetatm_xyz(pdb_path: str | Path, exclude: tuple[str, ...] = ("HOH", "WAT", "DOD", "MSE")) -> np.ndarray:
    """Fallback: read non-water HETATM heavy-atom coordinates from ``complex.pdb``."""
    coords: list[list[float]] = []
    p = Path(pdb_path)
    if not p.exists():
        return np.zeros((0, 3), dtype=np.float32)
    with open(p, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if not line.startswith("HETATM"):
                continue
            resname = line[17:20].strip()
            if resname in exclude:
                continue
            elem = line[76:78].strip() if len(line) >= 78 else ""
            if elem in ("H", "D"):
                continue
            try:
                xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
                coords.append(xyz)
            except ValueError:
                continue
    return np.asarray(coords, dtype=np.float32) if coords else np.zeros((0, 3), dtype=np.float32)


def _chain_residue_numbers(pdb_path: str, chain: str) -> list[str]:
    """Match ``parse_PDB_biounits`` residue ordering for one chain (gaps included)."""
    seen: dict[int, set[str]] = {}
    with open(pdb_path, "rb") as fh:
        for raw in fh:
            line = raw.decode("utf-8", "ignore").rstrip()
            if line[:6] == "HETATM" and line[17:20] == "MSE":
                line = "ATOM  " + line[6:]
            if line[:4] != "ATOM" or line[21:22] != chain:
                continue
            tok = line[22:27].strip()
            if not tok:
                continue
            if tok[-1].isalpha():
                num, ic = int(tok[:-1]), tok[-1]
            else:
                num, ic = int(tok), ""
            seen.setdefault(num - 1, set()).add(ic)
    if not seen:
        return []
    labels: list[str] = []
    for r in range(min(seen), max(seen) + 1):
        if r in seen:
            for ic in sorted(seen[r]):
                labels.append(f"{r + 1}{ic}")
        else:
            labels.append(f"{r + 1}")
    return labels


def _compute_virtual_cb(X_backbone: np.ndarray) -> np.ndarray:
    """Compute virtual C-beta coordinates from [L, 4, 3] (N, CA, C, O), matching ProteinMPNN."""
    N = X_backbone[:, 0, :]
    CA = X_backbone[:, 1, :]
    C = X_backbone[:, 2, :]
    b = CA - N
    c = C - CA
    a = np.cross(b, c)
    Cb = -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + CA
    return Cb.astype(np.float32)


class VanillaProteinMPNNWrapper:
    """Frozen Vanilla ProteinMPNN encoder + backbone-conditioned pocket sequence decoder."""

    def __init__(
        self,
        ckpt_path: str | Path | None = None,
        device: str | torch.device = "cpu",
    ):
        self.ckpt_path = Path(ckpt_path) if ckpt_path else default_proteinmpnn_ckpt()
        if not self.ckpt_path.exists():
            raise FileNotFoundError(
                f"ProteinMPNN checkpoint not found at {self.ckpt_path}. Run scripts/01_stage_and_verify_weights.py."
            )
        self.device = torch.device(device)
        self.ca_only = "ca_model_weights" in str(self.ckpt_path)
        ckpt = torch.load(self.ckpt_path, map_location="cpu", weights_only=True)
        self.num_edges = int(ckpt["num_edges"])
        self.noise_level = float(ckpt.get("noise_level", 0.2))

        self.model = ProteinMPNN(
            ca_only=self.ca_only,
            num_letters=21,
            node_features=128,
            edge_features=128,
            hidden_dim=128,
            num_encoder_layers=3,
            num_decoder_layers=3,
            augment_eps=0.0,  # Deterministic evaluation/feature extraction
            k_neighbors=self.num_edges,
        )
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def get_w_out_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return pretrained ProteinMPNN ``W_out`` (weight [21, 128], bias [21]) for sequence heads."""
        return (
            self.model.W_out.weight.detach().cpu().clone(),
            self.model.W_out.bias.detach().cpu().clone(),
        )

    @torch.no_grad()
    def encode_and_decode_pocket(
        self,
        pdb_path: str | Path,
        ligand_xyz: np.ndarray | None = None,
        sdf_path: str | Path | None = None,
        chains: list[str] | None = None,
        backbone_cutoff_A: float = 6.5,
        min_pocket_residues: int = 10,
        max_pocket_residues: int = 48,
    ) -> PocketEncoding:
        """Run ProteinMPNN encoder + backbone-only decoder and extract the 3D binding pocket."""
        pdb_str = str(pdb_path)
        parsed = parse_PDB(pdb_str, input_chain_list=chains, ca_only=self.ca_only)[0]
        present = sorted(k[len("seq_chain_") :] for k in parsed if k.startswith("seq_chain_"))
        if not present:
            raise ValueError(f"No valid protein ATOM chains parsed from {pdb_str}")

        feats = tied_featurize([parsed], self.device, {parsed["name"]: (list(present), [])}, ca_only=self.ca_only)
        X, S_true, mask, _, _, chain_enc, letters_batch = feats[:7]
        residue_idx = feats[12]
        letters = letters_batch[0]

        m = self.model
        E, E_idx = m.features(X, mask, residue_idx, chain_enc)
        h_V = torch.zeros((E.shape[0], E.shape[1], E.shape[-1]), device=self.device)
        h_E = m.W_e(E)
        mask_attend = gather_nodes(mask.unsqueeze(-1), E_idx).squeeze(-1)
        mask_attend = mask.unsqueeze(-1) * mask_attend

        per_layer = []
        for layer in m.encoder_layers:
            h_V, h_E = layer(h_V, h_E, E_idx, mask, mask_attend)
            per_layer.append(h_V)
        h_layers = torch.stack(per_layer, dim=2)  # [1, L, 3, 128]

        # Run ProteinMPNN backbone-only decoder (unconditional on ground-truth S_true -> zero sequence leakage!)
        h_EX_enc = cat_neighbors_nodes(torch.zeros_like(h_V), h_E, E_idx)
        h_EXV_enc = cat_neighbors_nodes(h_V, h_EX_enc, E_idx)
        mask_1D = mask.view([mask.size(0), mask.size(1), 1, 1])
        h_V_dec = h_V.clone()
        for dec_layer in m.decoder_layers:
            h_V_dec = dec_layer(h_V_dec, mask_1D * h_EXV_enc, mask)
        logits = m.W_out(h_V_dec)[0]  # [L, 21], index 20 is 'X'
        # Mask out unknown 'X' token (index 20) when picking canonical 20 AAs
        pred_aa_idx = logits[:, :20].argmax(dim=-1).cpu().numpy()

        # Align residue metadata with valid backbone mask
        keep = mask[0].bool().cpu().numpy()
        if not keep.any():
            raise ValueError(f"All residues missing backbone N/CA/C/O in {pdb_str}")

        chain_tags: list[str] = []
        aa_chars: list[str] = []
        for ch in letters:
            seq_ch = parsed[f"seq_chain_{ch}"]
            res_labels = _chain_residue_numbers(pdb_str, ch)
            if len(res_labels) != len(seq_ch):
                res_labels = [str(i + 1) for i in range(len(seq_ch))]
            for r_lbl, aa_c in zip(res_labels, seq_ch):
                chain_tags.append(f"{ch}:{r_lbl}")
                aa_chars.append(aa_c if aa_c != "-" else "X")

        valid_tags = np.asarray(chain_tags)[keep]
        valid_native_aa = np.asarray(aa_chars)[keep]
        valid_mpnn_aa = np.asarray([MPNN_ALPHABET[int(i)] for i in pred_aa_idx[keep]])
        X_valid = X[0].cpu().numpy()[keep]            # [L_val, 4, 3]
        h_final_valid = h_V[0].cpu().numpy()[keep]    # [L_val, 128]
        h_layers_valid = h_layers[0].cpu().numpy()[keep]  # [L_val, 3, 128]

        # Obtain ligand coordinates if not directly supplied
        lig_coords = ligand_xyz
        if (lig_coords is None or len(lig_coords) == 0) and sdf_path is not None:
            lig_coords = read_sdf_heavy_xyz(sdf_path)
        if lig_coords is None or len(lig_coords) == 0:
            lig_coords = read_pdb_hetatm_xyz(pdb_str)

        n_val = len(valid_native_aa)
        if lig_coords is not None and len(lig_coords) > 0:
            lig_coords = np.asarray(lig_coords, dtype=np.float32).reshape(-1, 3)
            if X_valid.ndim == 3 and X_valid.shape[1] == 4:
                cb = _compute_virtual_cb(X_valid)[:, None, :]       # [L_val, 1, 3]
                atom_pts = np.concatenate([X_valid, cb], axis=1)    # [L_val, 5, 3]
            else:
                atom_pts = X_valid[:, None, :]
            # Min distance from any residue backbone+Cb atom to any ligand heavy atom
            dists = np.linalg.norm(atom_pts[:, :, None, :] - lig_coords[None, None, :, :], axis=-1).min(axis=(1, 2))
            in_cutoff = np.flatnonzero(dists <= backbone_cutoff_A)
            if len(in_cutoff) < min(min_pocket_residues, n_val):
                k_take = min(max(min_pocket_residues, 12), n_val)
                nearest = np.argsort(dists)[:k_take]
                pkt_indices = np.sort(nearest)
            elif len(in_cutoff) > max_pocket_residues:
                # Keep the closest max_pocket_residues residues sorted in canonical sequence order
                closest_sub = in_cutoff[np.argsort(dists[in_cutoff])[:max_pocket_residues]]
                pkt_indices = np.sort(closest_sub)
            else:
                pkt_indices = np.sort(in_cutoff)
        else:
            # Fallback if no ligand coordinates exist: take central window up to max_pocket_residues
            pkt_indices = np.arange(min(n_val, max_pocket_residues))

        h_pkt = h_final_valid[pkt_indices]                         # [L_pkt, 128]
        h_pkt_layers = h_layers_valid[pkt_indices].reshape(len(pkt_indices), -1)  # [L_pkt, 384]

        pkt_emb_256 = np.concatenate([h_pkt.mean(axis=0), h_pkt.max(axis=0)], axis=0).astype(np.float32)
        pkt_emb_384 = h_pkt_layers.mean(axis=0).astype(np.float32)

        native_seq = "".join(valid_native_aa[pkt_indices].tolist())
        mpnn_seq = "".join(valid_mpnn_aa[pkt_indices].tolist())
        matches = sum(1 for a, b in zip(native_seq, mpnn_seq) if a == b and a != "X")
        denom = max(1, sum(1 for a in native_seq if a != "X"))
        recovery = float(matches / denom)

        res_ids = ";".join(
            f"{tag}{aa}" for tag, aa in zip(valid_tags[pkt_indices].tolist(), valid_native_aa[pkt_indices].tolist())
        )

        return PocketEncoding(
            pdb_path=pdb_str,
            n_total_residues=int(n_val),
            n_pocket_residues=int(len(pkt_indices)),
            pocket_emb_256=pkt_emb_256,
            pocket_emb_384=pkt_emb_384,
            pocket_residue_h=h_pkt.astype(np.float32),
            pocket_seq_native=native_seq,
            pocket_seq_mpnn=mpnn_seq,
            mpnn_pocket_recovery=recovery,
            pocket_residue_ids=res_ids,
        )
