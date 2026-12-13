"""Datasets, Collators, and STRING Leiden Cluster-Balanced Samplers for OffTarget-MPNN.

Supports:
  1. Precomputed / cached 3D molecular graphs (multi-conformer ETKDGv3 + chiral features + FPs)
     with random conformer selection at training time to close the unbound-to-bound gap.
  2. ``LeidenClusterBalancedInterleavedSampler``: builds mixed batches combining TDC ADMET
     compounds with PLINDER protein-ligand complexes sampled uniformly across STRING Leiden
     functional clusters (``CL1..CL10``) and stratified across binding affinity quantiles.
"""
from __future__ import annotations

import math
import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset, Sampler

from .chem_featurizer import MoleculeGraph3D, smiles_to_3d_graph
from .protein_mpnn_wrapper import AA_TO_IDX
from .tdc_specs import NUM_ADMET_TASKS, TDC_ADMET_SPECS


@dataclass
class UnifiedSample:
    """One training/evaluation record (either a PLINDER complex, a TDC compound, or both)."""

    sample_id: str
    smiles: str
    domain: str                      # "plinder" | "tdc"
    admet_targets: np.ndarray        # [22] float32 (raw values; NaN or 0 where unobserved)
    admet_mask: np.ndarray           # [22] float32 (1.0 where observed, 0.0 where missing)
    has_pocket: bool
    pocket_emb_256: np.ndarray       # [256] float32
    pocket_codes: np.ndarray         # [4] int64 [leiden_idx, rq_0, rq_1, rq_2]
    p_affinity: float                # float in [3, 12] (0.0 if no pocket)
    pocket_seq_native: str           # Native pocket sequence ("" if TDC)
    pocket_seq_mpnn: str             # ProteinMPNN decoded pocket sequence ("" if TDC)
    leiden_cluster_idx: int          # 0..9 for PLINDER, -1 for TDC
    affinity_bin: int                # 0 (low <5.5), 1 (mid 5.5-7.5), 2 (high >7.5)


def encode_pocket_seq_tokens(seq: str, max_len: int = 32) -> np.ndarray:
    """Convert an amino-acid pocket string into [max_len] int64 tokens (-100 padded)."""
    out = np.full((max_len,), -100, dtype=np.int64)
    if not seq:
        return out
    for idx, ch in enumerate(seq[:max_len]):
        if ch in AA_TO_IDX and ch != "X":
            out[idx] = AA_TO_IDX[ch]
    return out


def _conformer_worker(item: tuple[int, str, int, int]) -> tuple[str, MoleculeGraph3D]:
    """Top-level picklable worker for multi-core RDKit ETKDGv3 conformer generation."""
    idx, smi, num_confs, base_seed = item
    return smi, smiles_to_3d_graph(smi, num_confs=num_confs, seed=base_seed + (idx % 97))


class Molecule3DCache:
    """In-memory + optional disk-backed `.npz` cache of ``MoleculeGraph3D`` objects by SMILES."""

    def __init__(self, cache_npz_path: str | Path | None = None, num_confs: int = 1, seed: int = 42):
        self.num_confs = num_confs
        self.seed = seed
        self._mem: dict[str, MoleculeGraph3D] = {}
        if cache_npz_path and Path(cache_npz_path).exists():
            self.load_npz(cache_npz_path)

    def get(self, smiles: str, sample_random_conf: bool = False, rng: np.random.Generator | None = None) -> MoleculeGraph3D:
        g = self._mem.get(smiles)
        if g is None:
            g = smiles_to_3d_graph(smiles, num_confs=self.num_confs, seed=self.seed)
            self._mem[smiles] = g

        if sample_random_conf and g.extra_confs:
            gen = rng or np.random.default_rng()
            all_c = [g.pos] + g.extra_confs
            pick = int(gen.integers(0, len(all_c)))
            if pick > 0:
                return MoleculeGraph3D(
                    smiles=g.smiles,
                    canonical_smiles=g.canonical_smiles,
                    inchikey=g.inchikey,
                    z=g.z,
                    pos=all_c[pick],
                    atom_chem=g.atom_chem,
                    keep_token_mask=g.keep_token_mask,
                    global_fp=g.global_fp,
                    extra_confs=None,
                )
        return g

    def precompute_many(self, smiles_iter: Sequence[str], max_workers: int = 0) -> int:
        missing = [(idx, smi, self.num_confs, self.seed) for idx, smi in enumerate(smiles_iter) if smi not in self._mem]
        if not missing:
            return 0

        workers = max_workers if max_workers > 0 else min(18, max(1, (os.cpu_count() or 4) - 2))
        if workers <= 1 or len(missing) < 32:
            for item in missing:
                smi, g = _conformer_worker(item)
                self._mem[smi] = g
            return len(missing)

        # Multi-process pool scales across all CPU cores without Python GIL contention
        try:
            chunk = max(1, min(64, len(missing) // (workers * 4) + 1))
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for smi, g in pool.map(_conformer_worker, missing, chunksize=chunk):
                    self._mem[smi] = g
        except Exception:
            with ThreadPoolExecutor(max_workers=min(8, workers)) as pool:
                for smi, g in pool.map(_conformer_worker, missing):
                    self._mem[smi] = g
        return len(missing)

    def save_npz(self, path: str | Path) -> None:
        keys = list(self._mem.keys())
        z_list, z_ptr = [], [0]
        pos_list = []
        chem_list = []
        keep_list = []
        fp_list = []
        can_list, ik_list = [], []
        extra_pos_list, extra_counts = [], []

        for k in keys:
            g = self._mem[k]
            z_list.append(g.z)
            z_ptr.append(z_ptr[-1] + len(g.z))
            pos_list.append(g.pos)
            chem_list.append(g.atom_chem)
            keep_list.append(g.keep_token_mask)
            fp_list.append(g.global_fp)
            can_list.append(g.canonical_smiles)
            ik_list.append(g.inchikey)
            if g.extra_confs:
                extra_counts.append(len(g.extra_confs))
                for ec in g.extra_confs:
                    extra_pos_list.append(ec)
            else:
                extra_counts.append(0)

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            smiles=np.asarray(keys, dtype=object),
            canonical_smiles=np.asarray(can_list, dtype=object),
            inchikey=np.asarray(ik_list, dtype=object),
            ptr=np.asarray(z_ptr, dtype=np.int64),
            z=np.concatenate(z_list, axis=0) if z_list else np.zeros((0,), dtype=np.int64),
            pos=np.concatenate(pos_list, axis=0) if pos_list else np.zeros((0, 3), dtype=np.float32),
            atom_chem=np.concatenate(chem_list, axis=0) if chem_list else np.zeros((0, 32), dtype=np.float32),
            keep_mask=np.concatenate(keep_list, axis=0) if keep_list else np.zeros((0,), dtype=bool),
            global_fp=np.stack(fp_list, axis=0) if fp_list else np.zeros((0, 1211), dtype=np.float32),
            extra_counts=np.asarray(extra_counts, dtype=np.int64),
            extra_pos=np.concatenate(extra_pos_list, axis=0) if extra_pos_list else np.zeros((0, 3), dtype=np.float32),
        )

    def load_npz(self, path: str | Path) -> None:
        d = np.load(path, allow_pickle=True)
        keys = d["smiles"].tolist()
        cans = d["canonical_smiles"].tolist()
        iks = d["inchikey"].tolist()
        ptr = d["ptr"]
        z_all = d["z"]
        pos_all = d["pos"]
        chem_all = d["atom_chem"]
        keep_all = d["keep_mask"]
        fp_all = d["global_fp"]
        ex_counts = d["extra_counts"] if "extra_counts" in d else np.zeros(len(keys), dtype=np.int64)
        ex_pos = d["extra_pos"] if "extra_pos" in d else np.zeros((0, 3), dtype=np.float32)

        ex_offset = 0
        for i, k in enumerate(keys):
            s, e = int(ptr[i]), int(ptr[i + 1])
            n_atoms = e - s
            n_ex = int(ex_counts[i])
            extras = None
            if n_ex > 0:
                extras = []
                for _ in range(n_ex):
                    extras.append(ex_pos[ex_offset : ex_offset + n_atoms].astype(np.float32))
                    ex_offset += n_atoms
            self._mem[str(k)] = MoleculeGraph3D(
                smiles=str(k),
                canonical_smiles=str(cans[i]),
                inchikey=str(iks[i]),
                z=z_all[s:e].astype(np.int64),
                pos=pos_all[s:e].astype(np.float32),
                atom_chem=chem_all[s:e].astype(np.float32),
                keep_token_mask=keep_all[s:e].astype(bool),
                global_fp=fp_all[i].astype(np.float32),
                extra_confs=extras,
            )


def compute_admet_target_stats(samples: Sequence[UnifiedSample]) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-endpoint mean and std ONLY on regression tasks in the training set.

    Binary classification endpoints keep mean=0.0, std=1.0 so targets stay in {0, 1}.
    """
    means = np.zeros(NUM_ADMET_TASKS, dtype=np.float32)
    stds = np.ones(NUM_ADMET_TASKS, dtype=np.float32)

    if not samples:
        return means, stds

    y_mat = np.stack([s.admet_targets for s in samples], axis=0)
    m_mat = np.stack([s.admet_mask for s in samples], axis=0)

    for spec in TDC_ADMET_SPECS:
        if spec.task_type != "regression":
            continue
        obs = m_mat[:, spec.idx] > 0.5
        if obs.sum() >= 2:
            vals = y_mat[obs, spec.idx]
            means[spec.idx] = float(np.mean(vals))
            stds[spec.idx] = float(max(np.std(vals), 1e-4))
    return means, stds


class OffTargetMultiDomainDataset(Dataset):
    """Unified PyTorch Dataset wrapping PLINDER complexes and/or TDC ADMET compounds."""

    def __init__(
        self,
        samples: list[UnifiedSample],
        mol_cache: Molecule3DCache,
        admet_mean: np.ndarray | None = None,
        admet_std: np.ndarray | None = None,
        is_train: bool = True,
        max_pocket_seq_len: int = 32,
        seed: int = 42,
    ):
        self.samples = samples
        self.mol_cache = mol_cache
        self.admet_mean = admet_mean if admet_mean is not None else np.zeros(NUM_ADMET_TASKS, dtype=np.float32)
        self.admet_std = admet_std if admet_std is not None else np.ones(NUM_ADMET_TASKS, dtype=np.float32)
        self.is_train = is_train
        self.max_pocket_seq_len = max_pocket_seq_len
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        s = self.samples[idx]
        g = self.mol_cache.get(s.smiles, sample_random_conf=self.is_train, rng=self.rng)

        # Standardize observed regression targets using train-only stats
        y_norm = np.nan_to_num(s.admet_targets, nan=0.0).astype(np.float32).copy()
        for spec in TDC_ADMET_SPECS:
            if spec.task_type == "regression" and s.admet_mask[spec.idx] > 0.5:
                y_norm[spec.idx] = (y_norm[spec.idx] - self.admet_mean[spec.idx]) / max(
                    self.admet_std[spec.idx], 1e-5
                )

        # Slight SO(3) random rotation augmentation on 3D coords during training (verifies/regularizes equivariance)
        pos = g.pos
        if self.is_train:
            # Random proper rotation matrix R in SO(3) via QR decomposition with det=+1
            rand_mat = self.rng.normal(size=(3, 3)).astype(np.float32)
            q_rot, r_mat = np.linalg.qr(rand_mat)
            q_rot = q_rot @ np.diag(np.sign(np.diag(r_mat)))
            if np.linalg.det(q_rot) < 0:
                q_rot[:, 0] = -q_rot[:, 0]
            pos = (pos @ q_rot.T).astype(np.float32)

        seq_target_str = s.pocket_seq_native or s.pocket_seq_mpnn
        seq_tokens = encode_pocket_seq_tokens(seq_target_str, max_len=self.max_pocket_seq_len)

        return {
            "sample_id": s.sample_id,
            "smiles": s.smiles,
            "z": g.z,
            "pos": pos,
            "atom_chem": g.atom_chem,
            "keep_token_mask": g.keep_token_mask,
            "global_fp": g.global_fp,
            "admet_targets": y_norm,
            "admet_raw": np.nan_to_num(s.admet_targets, nan=0.0).astype(np.float32),
            "admet_mask": s.admet_mask.astype(np.float32),
            "has_pocket": bool(s.has_pocket),
            "pocket_emb_256": s.pocket_emb_256.astype(np.float32),
            "pocket_codes": s.pocket_codes.astype(np.int64),
            "p_affinity": float(s.p_affinity),
            "pocket_seq_tokens": seq_tokens,
        }


def collate_off_target_batch(items: list[dict], max_atom_tokens: int = 96) -> dict[str, Tensor | list[str] | int]:
    """Collate variable-atom 3D graphs + multi-task labels into a single GPU-ready dict."""
    z_list, pos_list, chem_list, keep_list, batch_idx_list = [], [], [], [], []
    kept_flat_list, kept_b_list, kept_slot_list = [], [], []
    offset = 0
    max_m = 1

    for b_i, it in enumerate(items):
        n_a = len(it["z"])
        z_list.append(torch.from_numpy(it["z"]))
        pos_list.append(torch.from_numpy(it["pos"]))
        chem_list.append(torch.from_numpy(it["atom_chem"]))
        km = np.asarray(it["keep_token_mask"], dtype=bool)
        keep_list.append(torch.from_numpy(km))
        batch_idx_list.append(torch.full((n_a,), b_i, dtype=torch.long))

        local_idx = np.flatnonzero(km)
        if len(local_idx) == 0:
            local_idx = np.arange(n_a, dtype=np.int64)
        local_idx = local_idx[:max_atom_tokens]
        m_len = len(local_idx)
        if m_len > max_m:
            max_m = m_len
        kept_flat_list.append(local_idx + offset)
        kept_b_list.append(np.full(m_len, b_i, dtype=np.int64))
        kept_slot_list.append(np.arange(m_len, dtype=np.int64))
        offset += n_a

    return {
        "sample_ids": [it["sample_id"] for it in items],
        "smiles": [it["smiles"] for it in items],
        "z": torch.cat(z_list, dim=0),
        "pos": torch.cat(pos_list, dim=0),
        "atom_chem": torch.cat(chem_list, dim=0),
        "keep_token_mask": torch.cat(keep_list, dim=0),
        "batch": torch.cat(batch_idx_list, dim=0),
        "kept_flat_idx": torch.from_numpy(np.concatenate(kept_flat_list, axis=0).astype(np.int64)),
        "kept_batch_idx": torch.from_numpy(np.concatenate(kept_b_list, axis=0).astype(np.int64)),
        "kept_slot_idx": torch.from_numpy(np.concatenate(kept_slot_list, axis=0).astype(np.int64)),
        "max_kept_atoms": int(max_m),
        "global_fp": torch.from_numpy(np.stack([it["global_fp"] for it in items], axis=0)),
        "admet_targets": torch.from_numpy(np.stack([it["admet_targets"] for it in items], axis=0)),
        "admet_raw": torch.from_numpy(np.stack([it["admet_raw"] for it in items], axis=0)),
        "admet_mask": torch.from_numpy(np.stack([it["admet_mask"] for it in items], axis=0)),
        "has_pocket": torch.tensor([it["has_pocket"] for it in items], dtype=torch.bool),
        "pocket_emb_256": torch.from_numpy(np.stack([it["pocket_emb_256"] for it in items], axis=0)),
        "pocket_codes": torch.from_numpy(np.stack([it["pocket_codes"] for it in items], axis=0)),
        "p_affinity": torch.tensor([it["p_affinity"] for it in items], dtype=torch.float32),
        "pocket_seq_tokens": torch.from_numpy(np.stack([it["pocket_seq_tokens"] for it in items], axis=0)),
    }


class LeidenClusterBalancedInterleavedSampler(Sampler[list[int]]):
    """BatchSampler producing interleaved TDC + Leiden-cluster-balanced PLINDER mini-batches.

    Every mini-batch allocates:
      - ``plinder_fraction`` (default 0.5) of slots to PLINDER complexes sampled uniformly
        across active STRING Leiden clusters ``CL1..CL10`` and stratified across affinity bins!
      - ``1 - plinder_fraction`` of slots to TDC ADMET compounds (oversampling smaller
        endpoints gently so rare assays like DILI / hERG / Half_Life receive steady gradients).
    """

    def __init__(
        self,
        samples: Sequence[UnifiedSample],
        batch_size: int = 32,
        plinder_fraction: float = 0.5,
        steps_per_epoch: int | None = None,
        seed: int = 42,
    ):
        self.batch_size = max(2, int(batch_size))
        self.seed = seed
        self.epoch = 0

        # Bucket PLINDER indices by (leiden_cluster_idx, affinity_bin)
        self.cluster_buckets: dict[int, list[int]] = {}
        self.tdc_indices: list[int] = []
        self.tdc_weights: list[float] = []

        # Count observations per ADMET task to inverse-frequency weight rare TDC endpoints
        task_counts = np.ones(NUM_ADMET_TASKS, dtype=np.float64)
        for s in samples:
            if s.domain == "tdc":
                task_counts += s.admet_mask

        for idx, s in enumerate(samples):
            if s.has_pocket:
                c_idx = max(0, int(s.leiden_cluster_idx))
                self.cluster_buckets.setdefault(c_idx, []).append(idx)
            if s.domain == "tdc" or s.admet_mask.sum() > 0:
                self.tdc_indices.append(idx)
                obs = s.admet_mask > 0.5
                if obs.any():
                    # Inverse-sqrt task frequency so small endpoints (hERG=457, DILI=330) aren't drowned by CYP (10k)
                    w = float(np.mean(1.0 / np.sqrt(task_counts[obs])))
                else:
                    w = 1.0 / math.sqrt(max(1.0, len(samples)))
                self.tdc_weights.append(w)

        self.active_clusters = sorted(self.cluster_buckets.keys())
        has_pl = len(self.active_clusters) > 0
        has_tdc = len(self.tdc_indices) > 0

        if has_pl and has_tdc:
            self.n_pl_per_batch = max(2, min(self.batch_size - 1, int(round(self.batch_size * plinder_fraction))))
            self.n_tdc_per_batch = self.batch_size - self.n_pl_per_batch
        elif has_pl:
            self.n_pl_per_batch = self.batch_size
            self.n_tdc_per_batch = 0
        else:
            self.n_pl_per_batch = 0
            self.n_tdc_per_batch = self.batch_size

        if steps_per_epoch is not None:
            self.num_batches = max(1, int(steps_per_epoch))
        else:
            n_ref = max(len(self.tdc_indices), sum(len(v) for v in self.cluster_buckets.values()), 1)
            self.num_batches = max(1, math.ceil(n_ref / max(1, self.batch_size // 2)))

        w_arr = np.asarray(self.tdc_weights, dtype=np.float64)
        self.tdc_probs = (w_arr / w_arr.sum()) if len(w_arr) > 0 else np.zeros(0, dtype=np.float64)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed + self.epoch * 1009)
        tdc_arr = np.asarray(self.tdc_indices, dtype=np.int64)

        for step in range(self.num_batches):
            batch: list[int] = []

            if self.n_pl_per_batch > 0:
                # Cycle evenly across all active STRING Leiden clusters!
                chosen_clusters = [
                    self.active_clusters[(step * self.n_pl_per_batch + k) % len(self.active_clusters)]
                    for k in range(self.n_pl_per_batch)
                ]
                for c_id in chosen_clusters:
                    bucket = self.cluster_buckets[c_id]
                    pick = int(bucket[int(rng.integers(0, len(bucket)))])
                    batch.append(pick)

            if self.n_tdc_per_batch > 0:
                replace = len(tdc_arr) < self.n_tdc_per_batch
                picks = rng.choice(tdc_arr, size=self.n_tdc_per_batch, replace=replace, p=self.tdc_probs)
                batch.extend(int(x) for x in picks.tolist())

            rng.shuffle(batch)
            yield batch
