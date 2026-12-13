"""STRING Leiden Protein Cluster Ontology & Residual-Quantized (RQ) Pocket Codebook.

Implements two key components of the OffTarget-MPNN design:
  1. Maps every PLINDER protein-ligand system to its biological functional class
     from ``string_leiden_cluster_descriptions_sampling_group.tsv`` (``CL1``..``CL9``,
     plus ``CL10`` for remaining non-human/orphan Pfam folds), using a 3-tier lookup:
       (a) Direct gene_symbol -> STRING preferredName -> Leiden cluster
       (b) UniProt accession -> uniprot_annotations.tsv gene/synonyms -> Leiden cluster
       (c) Homologous ``system_pocket_Pfam`` majority vote -> Leiden cluster
  2. Quantizes continuous 256-dim ProteinMPNN SE(3) pocket embeddings into compact
     hierarchical Semantic IDs ``[z_1, z_2, z_3, z_4]``:
       - ``z_1 in [0..9]`` : STRING Leiden functional cluster (CL1..CL10)
       - ``z_2 in [0..K-1]``: Level-1 coarse ProteinMPNN pocket centroid
       - ``z_3 in [0..K-1]``: Level-2 residual sub-pocket code
       - ``z_4 in [0..K-1]``: Level-3 fine binding-site residual code
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.cluster import MiniBatchKMeans


NUM_LEIDEN_CLUSTERS = 10  # CL1..CL9 + CL10 (Other Pfam)
DEFAULT_RQ_LEVELS = 3
DEFAULT_RQ_CODEBOOK_SIZE = 32

LEIDEN_CLUSTER_ORDER = ["CL1", "CL2", "CL3", "CL4", "CL5", "CL6", "CL7", "CL8", "CL9", "CL10"]
LEIDEN_ID_TO_IDX = {cid: idx for idx, cid in enumerate(LEIDEN_CLUSTER_ORDER)}
LEIDEN_IDX_TO_ID = {idx: cid for idx, cid in enumerate(LEIDEN_CLUSTER_ORDER)}


@dataclass
class LeidenClusterOntology:
    """Lookup table mapping genes, UniProt IDs, and Pfam families to CL1..CL10."""

    cluster_descriptions: dict[str, str]
    gene_to_cluster: dict[str, str]
    alias_to_preferred: dict[str, str]
    uniprot_to_genes: dict[str, list[str]]
    pfam_to_cluster: dict[str, str]

    @classmethod
    def from_plinder_files(
        cls,
        leiden_tsv: str | Path,
        string_mapping_tsv: str | Path | None = None,
        uniprot_tsv: str | Path | None = None,
        plinder_csv_for_pfam: str | Path | None = None,
    ) -> "LeidenClusterOntology":
        cluster_descriptions: dict[str, str] = {}
        gene_to_cluster: dict[str, str] = {}

        with open(leiden_tsv, "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("#") or not line.strip():
                    continue
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 9:
                    continue
                cid = parts[1].strip()
                prim = parts[5].strip()
                sec = parts[6].strip()
                desc = f"{prim} ({sec})" if sec and sec != "-" else prim
                cluster_descriptions[cid] = desc
                for g in parts[8].split(","):
                    g_clean = g.strip().upper()
                    if g_clean:
                        gene_to_cluster[g_clean] = cid

        cluster_descriptions["CL10"] = "Other / Non-human / Orphan Pfam Pocket Families"

        alias_to_preferred: dict[str, str] = {}
        if string_mapping_tsv and Path(string_mapping_tsv).exists():
            with open(string_mapping_tsv, "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("#") or not line.strip():
                        continue
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) >= 4:
                        alias_to_preferred[parts[1].strip().upper()] = parts[3].strip().upper()

        uniprot_to_genes: dict[str, list[str]] = {}
        if uniprot_tsv and Path(uniprot_tsv).exists():
            with open(uniprot_tsv, "r", encoding="utf-8") as fh:
                _ = next(fh, None)
                for line in fh:
                    parts = line.rstrip("\n").split("\t")
                    if not parts:
                        continue
                    up_id = parts[0].strip()
                    candidates: list[str] = []
                    if len(parts) >= 2 and parts[1].strip():
                        candidates.append(parts[1].strip().upper())
                    if len(parts) >= 3 and parts[2].strip():
                        for syn in parts[2].replace(",", " ").replace(";", " ").split():
                            s_up = syn.strip().upper()
                            if s_up and s_up not in candidates:
                                candidates.append(s_up)
                    if up_id and candidates:
                        uniprot_to_genes[up_id] = candidates

        pfam_to_cluster: dict[str, str] = {}
        temp = cls(
            cluster_descriptions=cluster_descriptions,
            gene_to_cluster=gene_to_cluster,
            alias_to_preferred=alias_to_preferred,
            uniprot_to_genes=uniprot_to_genes,
            pfam_to_cluster={},
        )

        if plinder_csv_for_pfam and Path(plinder_csv_for_pfam).exists():
            pfam_votes: dict[str, Counter] = defaultdict(Counter)
            with open(plinder_csv_for_pfam, "r", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    pf = (row.get("system_pocket_Pfam") or "").strip()
                    if not pf:
                        continue
                    cid = temp.resolve_gene_or_uniprot(
                        row.get("gene_symbol", ""),
                        row.get("uniprot_id", ""),
                    )
                    if cid is not None:
                        pfam_votes[pf][cid] += 1
            pfam_to_cluster = {pf: votes.most_common(1)[0][0] for pf, votes in pfam_votes.items() if votes}

        temp.pfam_to_cluster = pfam_to_cluster
        return temp

    def resolve_gene_or_uniprot(self, gene_symbol: str, uniprot_id: str) -> str | None:
        candidates: list[str] = []
        if gene_symbol and gene_symbol.strip():
            candidates.append(gene_symbol.strip().upper())
        if uniprot_id and uniprot_id.strip():
            candidates.extend(self.uniprot_to_genes.get(uniprot_id.strip(), []))

        for cand in candidates:
            pref = self.alias_to_preferred.get(cand, cand)
            if pref in self.gene_to_cluster:
                return self.gene_to_cluster[pref]
            if cand in self.gene_to_cluster:
                return self.gene_to_cluster[cand]
        return None

    def assign_cluster(self, gene_symbol: str = "", uniprot_id: str = "", pfam: str = "") -> tuple[str, int, str]:
        """Return (cluster_id 'CL1..CL10', cluster_idx 0..9, assignment_source)."""
        direct = self.resolve_gene_or_uniprot(gene_symbol, uniprot_id)
        if direct is not None:
            return direct, LEIDEN_ID_TO_IDX[direct], "gene_uniprot"

        pf_clean = (pfam or "").strip()
        if pf_clean:
            # Handle multi-domain semicolon/comma strings
            for sub_pf in pf_clean.replace(",", ";").split(";"):
                sub_pf = sub_pf.strip()
                if sub_pf in self.pfam_to_cluster:
                    cid = self.pfam_to_cluster[sub_pf]
                    return cid, LEIDEN_ID_TO_IDX[cid], "pfam_homology"

        return "CL10", LEIDEN_ID_TO_IDX["CL10"], "other_pfam"

    def to_json(self, path: str | Path) -> None:
        payload = {
            "cluster_order": LEIDEN_CLUSTER_ORDER,
            "cluster_descriptions": self.cluster_descriptions,
            "gene_to_cluster": self.gene_to_cluster,
            "alias_to_preferred": self.alias_to_preferred,
            "pfam_to_cluster": self.pfam_to_cluster,
        }
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, path: str | Path) -> "LeidenClusterOntology":
        with open(path, "r", encoding="utf-8") as fh:
            d: dict[str, Any] = json.load(fh)
        return cls(
            cluster_descriptions=d["cluster_descriptions"],
            gene_to_cluster=d["gene_to_cluster"],
            alias_to_preferred=d.get("alias_to_preferred", {}),
            uniprot_to_genes={},
            pfam_to_cluster=d.get("pfam_to_cluster", {}),
        )


class ResidualPocketCodebook:
    """3-level Residual Vector Quantizer over L2-normalized ProteinMPNN 256-dim pocket embeddings.

    Together with ``z_1 = leiden_cluster_idx (0..9)``, forms the 4-token hierarchical
    Semantic ID ``[z_1, z_2, z_3, z_4]`` predicted autoregressively by the Prefix-Causal GPT.
    """

    def __init__(
        self,
        num_levels: int = DEFAULT_RQ_LEVELS,
        codebook_size: int = DEFAULT_RQ_CODEBOOK_SIZE,
        dim: int = 256,
    ):
        self.num_levels = num_levels
        self.codebook_size = codebook_size
        self.dim = dim
        self.centroids: list[np.ndarray] = []  # List of [K, dim] float32 arrays

    @staticmethod
    def _l2_norm(x: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(x, axis=-1, keepdims=True)
        return x / np.maximum(norms, 1e-8)

    def fit(self, embeddings: np.ndarray, seed: int = 42) -> "ResidualPocketCodebook":
        """Fit hierarchical residual codebooks ONLY on training-split PLINDER pockets."""
        x = self._l2_norm(np.asarray(embeddings, dtype=np.float32))
        n, d = x.shape
        self.dim = d
        self.centroids = []
        residual = x.copy()

        for lvl in range(self.num_levels):
            k_eff = min(self.codebook_size, max(2, n // 2))
            km = MiniBatchKMeans(
                n_clusters=k_eff,
                random_state=seed + lvl * 17,
                batch_size=min(1024, max(64, n)),
                n_init=5,
                max_iter=200,
            )
            labels = km.fit_predict(residual)
            centers = km.cluster_centers_.astype(np.float32)
            if k_eff < self.codebook_size:
                pad = np.zeros((self.codebook_size - k_eff, d), dtype=np.float32)
                centers = np.concatenate([centers, pad], axis=0)
            self.centroids.append(centers)
            residual = residual - centers[labels]

        return self

    def encode(self, embeddings: np.ndarray, leiden_indices: np.ndarray) -> np.ndarray:
        """Encode [N, dim] embeddings + [N] leiden_idx into [N, 1 + num_levels] Semantic IDs."""
        if not self.centroids:
            raise RuntimeError("ResidualPocketCodebook must be fitted or loaded before encode().")
        x = self._l2_norm(np.asarray(embeddings, dtype=np.float32))
        residual = x.copy()
        codes = [np.asarray(leiden_indices, dtype=np.int64).reshape(-1, 1)]

        for lvl in range(self.num_levels):
            c = self.centroids[lvl]  # [K, dim]
            # Avoid picking zero-padded unused centroids if k_eff < codebook_size
            valid_c = np.linalg.norm(c, axis=-1) > 1e-9
            dists = ((residual[:, None, :] - c[None, :, :]) ** 2).sum(axis=-1)
            if not valid_c.all():
                dists[:, ~valid_c] = 1e9
            idx = dists.argmin(axis=1).astype(np.int64)
            codes.append(idx.reshape(-1, 1))
            residual = residual - c[idx]

        return np.concatenate(codes, axis=1)  # [N, 4]

    def decode_rq(self, rq_codes: np.ndarray) -> np.ndarray:
        """Reconstruct approximate L2-normalized [N, dim] ProteinMPNN embedding from [z_2..z_4]."""
        codes = np.asarray(rq_codes, dtype=np.int64)
        if codes.shape[-1] == self.num_levels + 1:
            codes = codes[:, 1:]
        rec = np.zeros((codes.shape[0], self.dim), dtype=np.float32)
        for lvl in range(self.num_levels):
            rec = rec + self.centroids[lvl][codes[:, lvl]]
        return self._l2_norm(rec)

    def save(self, path: str | Path) -> None:
        stacked = np.stack(self.centroids, axis=0)  # [L, K, dim]
        np.savez_compressed(
            path,
            centroids=stacked,
            num_levels=np.array(self.num_levels),
            codebook_size=np.array(self.codebook_size),
            dim=np.array(self.dim),
        )

    @classmethod
    def load(cls, path: str | Path) -> "ResidualPocketCodebook":
        data = np.load(path)
        obj = cls(
            num_levels=int(data["num_levels"]),
            codebook_size=int(data["codebook_size"]),
            dim=int(data["dim"]),
        )
        stacked = data["centroids"].astype(np.float32)
        obj.centroids = [stacked[i] for i in range(stacked.shape[0])]
        return obj
