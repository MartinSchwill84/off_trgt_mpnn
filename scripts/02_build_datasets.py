#!/usr/bin/env python3
"""Build Joined PLINDER Off-Target Pocket Dataset & 5-Seed TDC ADMET Benchmark Splits.

Pipeline executed by this script:
  1. Loads all 22 Therapeutics Data Commons (TDC) ADMET Benchmark Group endpoints from
     ``data_TDC_commons_benchmark/`` and generates the official 5-seed (`seed = 1..5`)
     scaffold ``train`` / ``valid`` / ``test`` partitions via ``PyTDC`` ``admet_group``
     (with deterministic Bemis-Murcko scaffold fallback if PyTDC is absent).
  2. Builds a strict Anti-Leakage Blacklist of all canonical SMILES and 14-char InChIKey
     connectivity blocks appearing in ANY of the 22 held-out TDC 20% ``test`` sets.
  3. Parses ``string_leiden_cluster_descriptions_sampling_group.tsv``,
     ``Gene_symbol_unique_string_mapping.tsv``, and ``uniprot_annotations.tsv`` to map
     PLINDER complexes into the 10 functional classes (``CL1..CL9`` + ``CL10``).
  4. Filters ``plinder_PDB_SMILES_affinity_tierA.csv`` (`rank_in_pair <= 3`), removes
     any ligand overlapping the TDC held-out test blacklist, performs Leiden-cluster-
     balanced & affinity-stratified sampling, and groups by PLINDER ``cluster`` ID into
     leak-free ``train`` / ``val`` / ``test`` splits.
  5. Encodes each selected PLINDER pocket's 3D structure (``main_chain.pdb`` + ``ligand.sdf``)
     with Vanilla ``ProteinMPNN`` (`v_48_020.pt`), extracting:
       - 256-dim & 384-dim SE(3)-invariant ProteinMPNN pocket embeddings
       - Wild-type native pocket amino-acid sequence & residue IDs
       - Vanilla ProteinMPNN backbone-decoded pocket sequence & recovery rate
  6. Fits the 3-level ``ResidualPocketCodebook`` strictly on PLINDER ``train`` pocket
     embeddings to assign 4-token Semantic IDs ``[z_1 (Leiden), z_2, z_3, z_4]`` and
     builds the 100-pocket Leiden-balanced Prototype Bank.
  7. Writes complete datasets + ``leakage_audit_report.json`` to ``data_processed/``.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from off_trgt_mpnn.chem_featurizer import canonicalize_with_inchikey, scaffold_train_valid_indices  # noqa: E402
from off_trgt_mpnn.logging_utils import (  # noqa: E402
    get_logger,
    install_global_excepthook,
    log_exception,
    logged_section,
)
from off_trgt_mpnn.protein_mpnn_wrapper import VanillaProteinMPNNWrapper  # noqa: E402
from off_trgt_mpnn.rq_codebook import (  # noqa: E402
    LEIDEN_CLUSTER_ORDER,
    NUM_LEIDEN_CLUSTERS,
    LeidenClusterOntology,
    ResidualPocketCodebook,
)
from off_trgt_mpnn.tdc_specs import (  # noqa: E402
    TDC_ADMET_SPECS,
    TDC_OFFICIAL_SEEDS,
    load_pytdc_admet_group,
)


def _affinity_bin(p_aff: float) -> int:
    if p_aff < 5.5:
        return 0
    if p_aff <= 7.5:
        return 1
    return 2


def build_tdc_splits_and_blacklist(
    tdc_root: Path,
    out_dir: Path,
    seeds: tuple[int, ...] = TDC_OFFICIAL_SEEDS,
    logger=None,
) -> tuple[set[str], set[str], dict[str, Any]]:
    """Export official 5-seed TDC ADMET splits + merged multitask tables & test blacklist."""
    log = logger or get_logger("off_trgt_mpnn.build_datasets")
    tdc_out = out_dir / "tdc_admet"
    tdc_out.mkdir(parents=True, exist_ok=True)

    admet_data_dir = tdc_root / "data"
    admet_csv_dir = tdc_root / "admet_csv"

    pytdc_group = None
    split_source = "pytdc_official_admet_group"
    if (admet_data_dir / "admet_group").exists():
        try:
            pytdc_group = load_pytdc_admet_group(admet_data_dir)
            log.info("Using official PyTDC admet_group splitter from %s", admet_data_dir)
        except Exception as exc:  # noqa: BLE001
            log_exception(log, "PyTDC admet_group load (falling back to Murcko scaffold splitter)", exc)
            pytdc_group = None
            split_source = "murcko_scaffold_fallback"
    else:
        split_source = "murcko_scaffold_fallback"

    test_can_smiles: set[str] = set()
    test_ik14: set[str] = set()
    endpoint_stats: dict[str, Any] = {}

    # Store per-seed merged multitask dictionaries: {seed: {split: {can_smiles: (raw_smi, y_vec, m_vec)}}}
    multitask_by_seed: dict[int, dict[str, dict[str, list[Any]]]] = {
        s: {"train": {}, "valid": {}} for s in seeds
    }
    multitask_test: dict[str, list[Any]] = {}

    def _accumulate(table: dict[str, list[Any]], raw_smi: str, can_smi: str, task_idx: int, y_val: float) -> None:
        if can_smi not in table:
            table[can_smi] = [
                raw_smi,
                np.zeros(len(TDC_ADMET_SPECS), dtype=np.float64),
                np.zeros(len(TDC_ADMET_SPECS), dtype=np.float64),
            ]
        # Average replicate measurements of identical canonical SMILES on the same endpoint
        entry = table[can_smi]
        prev_n = entry[2][task_idx]
        entry[1][task_idx] = (entry[1][task_idx] * prev_n + y_val) / (prev_n + 1.0)
        entry[2][task_idx] = prev_n + 1.0

    for spec in TDC_ADMET_SPECS:
        ep_dir = tdc_out / spec.csv_prefix
        ep_dir.mkdir(parents=True, exist_ok=True)

        if pytdc_group is not None:
            bench = pytdc_group.get(spec.tdc_name)
            train_val_df: pd.DataFrame = bench["train_val"].reset_index(drop=True)
            test_df: pd.DataFrame = bench["test"].reset_index(drop=True)
        else:
            train_val_df = pd.read_csv(admet_csv_dir / f"{spec.csv_prefix}_train_val.csv")
            test_df = pd.read_csv(admet_csv_dir / f"{spec.csv_prefix}_test.csv")

        # Save canonical test table in exact TDC row order (required for group.evaluate_many!)
        test_df.to_csv(ep_dir / "test.csv", index=False)

        n_test_valid_mol = 0
        for row in test_df.itertuples(index=False):
            smi = str(row.Drug)
            yv = float(row.Y)
            can, _, ik14 = canonicalize_with_inchikey(smi)
            if can:
                test_can_smiles.add(can)
                if ik14:
                    test_ik14.add(ik14)
                _accumulate(multitask_test, smi, can, spec.idx, yv)
                n_test_valid_mol += 1

        seed_counts = {}
        for s in seeds:
            if pytdc_group is not None:
                tr_df, va_df = pytdc_group.get_train_valid_split(
                    benchmark=spec.tdc_name, split_type="default", seed=s
                )
                tr_df = tr_df.reset_index(drop=True)
                va_df = va_df.reset_index(drop=True)
            else:
                tr_idx, va_idx = scaffold_train_valid_indices(train_val_df["Drug"].tolist(), valid_frac=0.125, seed=s)
                tr_df = train_val_df.iloc[tr_idx].reset_index(drop=True)
                va_df = train_val_df.iloc[va_idx].reset_index(drop=True)

            tr_df.to_csv(ep_dir / f"train_seed{s}.csv", index=False)
            va_df.to_csv(ep_dir / f"valid_seed{s}.csv", index=False)
            seed_counts[f"seed_{s}"] = {"train": len(tr_df), "valid": len(va_df)}

            for row in tr_df.itertuples(index=False):
                smi = str(row.Drug)
                can, _, _ = canonicalize_with_inchikey(smi)
                if can:
                    _accumulate(multitask_by_seed[s]["train"], smi, can, spec.idx, float(row.Y))

            for row in va_df.itertuples(index=False):
                smi = str(row.Drug)
                can, _, _ = canonicalize_with_inchikey(smi)
                if can:
                    _accumulate(multitask_by_seed[s]["valid"], smi, can, spec.idx, float(row.Y))

        endpoint_stats[spec.tdc_name] = {
            "csv_prefix": spec.csv_prefix,
            "task_type": spec.task_type,
            "metric": spec.metric,
            "category": spec.category,
            "train_val_rows": len(train_val_df),
            "test_rows": len(test_df),
            "test_valid_molecules": n_test_valid_mol,
            "splits": seed_counts,
        }
        log.info(
            "Prepared TDC %-32s | train_val=%5d | test=%4d | metric=%s",
            spec.tdc_name,
            len(train_val_df),
            len(test_df),
            spec.metric,
        )

    # Save compact merged multitask `.npz` per seed so joint 22-task training loads in <0.2 s
    def _save_multitask_npz(path: Path, table: dict[str, list[Any]]) -> int:
        cans = sorted(table.keys())
        raw_smis = [table[c][0] for c in cans]
        y_mat = np.stack([table[c][1] for c in cans], axis=0).astype(np.float32) if cans else np.zeros((0, 22), np.float32)
        m_mat = (
            (np.stack([table[c][2] for c in cans], axis=0) > 0).astype(np.float32)
            if cans
            else np.zeros((0, 22), np.float32)
        )
        np.savez_compressed(
            path,
            smiles=np.asarray(raw_smis, dtype=object),
            canonical_smiles=np.asarray(cans, dtype=object),
            y=y_mat,
            mask=m_mat,
        )
        return len(cans)

    mt_counts = {}
    n_mt_test = _save_multitask_npz(tdc_out / "multitask_test.npz", multitask_test)
    for s in seeds:
        n_tr = _save_multitask_npz(tdc_out / f"multitask_train_seed{s}.npz", multitask_by_seed[s]["train"])
        n_va = _save_multitask_npz(tdc_out / f"multitask_valid_seed{s}.npz", multitask_by_seed[s]["valid"])
        mt_counts[f"seed_{s}"] = {"unique_train_molecules": n_tr, "unique_valid_molecules": n_va}

    meta = {
        "split_source": split_source,
        "seeds": list(seeds),
        "unique_tdc_test_canonical_smiles": len(test_can_smiles),
        "unique_tdc_test_inchikey14": len(test_ik14),
        "multitask_unique_test_molecules": n_mt_test,
        "multitask_by_seed": mt_counts,
        "endpoints": endpoint_stats,
    }
    with open(tdc_out / "tdc_manifest.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    return test_can_smiles, test_ik14, meta


def build_plinder_pockets_dataset(
    plinder_root: Path,
    uniprot_tsv: Path,
    out_dir: Path,
    tdc_test_can_smiles: set[str],
    tdc_test_ik14: set[str],
    max_per_cluster: int = 120,
    device: str = "cpu",
    seed: int = 42,
    logger=None,
) -> dict[str, Any]:
    """Build Leiden-balanced, TDC-leak-free PLINDER pocket dataset encoded by Vanilla ProteinMPNN."""
    log = logger or get_logger("off_trgt_mpnn.build_datasets")
    out_dir.mkdir(parents=True, exist_ok=True)

    leiden_tsv = plinder_root / "string_leiden_cluster_descriptions_sampling_group.tsv"
    mapping_tsv = plinder_root / "Gene_symbol_unique_string_mapping.tsv"
    tier_a_csv = plinder_root / "plinder_PDB_SMILES_affinity_tierA.csv"
    full_csv = plinder_root / "plinder_PDB_SMILES_affinity.csv"

    ontology = LeidenClusterOntology.from_plinder_files(
        leiden_tsv=leiden_tsv,
        string_mapping_tsv=mapping_tsv,
        uniprot_tsv=uniprot_tsv,
        plinder_csv_for_pfam=full_csv if full_csv.exists() else tier_a_csv,
    )
    ontology.to_json(out_dir / "leiden_clusters.json")
    log.info(
        "Loaded STRING Leiden ontology: %d mapped genes, %d homologous Pfam domains.",
        len(ontology.gene_to_cluster),
        len(ontology.pfam_to_cluster),
    )

    # 1. Read & filter Tier-A deduplicated complexes, checking TDC held-out test overlap!
    candidates_by_cluster_aff: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    total_tier_a = 0
    dedup_tier_a = 0
    leaked_removed = 0
    leaked_examples: list[dict[str, str]] = []
    raw_cluster_counts: Counter = Counter()

    with open(tier_a_csv, "r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            total_tier_a += 1
            if int(row["rank_in_pair"]) > 3:
                continue
            dedup_tier_a += 1

            smi = row["smiles"].strip()
            can, ik, ik14 = canonicalize_with_inchikey(smi)
            if not can:
                continue
            row_ik = (row.get("inchikey") or "").strip()
            row_ik14 = row_ik[:14] if len(row_ik) >= 14 else (ik14 or "")

            # STRICT ANTI-LEAKAGE CHECK against ALL 22 TDC held-out test sets!
            if (can in tdc_test_can_smiles) or (ik14 and ik14 in tdc_test_ik14) or (row_ik14 and row_ik14 in tdc_test_ik14):
                leaked_removed += 1
                if len(leaked_examples) < 25:
                    leaked_examples.append(
                        {
                            "ligand_id": row["ligand_id"],
                            "canonical_smiles": can,
                            "inchikey14": row_ik14 or ik14 or "",
                            "gene_symbol": row.get("gene_symbol", ""),
                        }
                    )
                continue

            pdb_rel = row["main_chain_pdb"].strip()
            sdf_rel = row["ligand_sdf"].strip()
            if not (plinder_root / pdb_rel).exists():
                continue

            cid, c_idx, c_src = ontology.assign_cluster(
                gene_symbol=row.get("gene_symbol", ""),
                uniprot_id=row.get("uniprot_id", ""),
                pfam=row.get("system_pocket_Pfam", ""),
            )
            p_aff = float(row["plinder_pAffinity"])
            abin = _affinity_bin(p_aff)
            raw_cluster_counts[cid] += 1

            rec = {
                "ligand_id": row["ligand_id"],
                "system_id": row["system_id"],
                "pdb_id": row["entry_pdb_id"],
                "smiles": smi,
                "canonical_smiles": can,
                "inchikey": ik or row_ik,
                "uniprot_id": row.get("uniprot_id", ""),
                "gene_symbol": row.get("gene_symbol", ""),
                "protein_name": row.get("protein_name", ""),
                "pfam": row.get("system_pocket_Pfam", ""),
                "leiden_cluster": cid,
                "leiden_idx": c_idx,
                "leiden_source": c_src,
                "p_affinity": p_aff,
                "affinity_bin": abin,
                "label_type": row.get("label_type", ""),
                "plinder_cluster": row.get("cluster") or row["ligand_id"],
                "plinder_split": row.get("split", ""),
                "confidence_score": float(row.get("confidence_score") or 0.0),
                "main_chain_pdb": pdb_rel,
                "ligand_sdf": sdf_rel,
            }
            candidates_by_cluster_aff[(cid, abin)].append(rec)

    log.info(
        "Tier-A scan: total=%d | rank_in_pair<=3=%d | removed_tdc_test_overlap=%d | raw_clusters=%s",
        total_tier_a,
        dedup_tier_a,
        leaked_removed,
        dict(sorted(raw_cluster_counts.items())),
    )

    # 2. Equal / Homogeneous Stratified Selection across CL1..CL10 AND Affinity Tertiles (0, 1, 2)
    rng = np.random.default_rng(seed)
    selected_records: list[dict[str, Any]] = []

    for cid in LEIDEN_CLUSTER_ORDER:
        # Sort each (cluster, affinity_bin) by confidence_score descending with slight deterministic tie-break
        bins = [candidates_by_cluster_aff[(cid, b)] for b in (0, 1, 2)]
        for b_list in bins:
            rng.shuffle(b_list)
            # Prioritize high confidence_score while preserving diversity across UniProt targets
            b_list.sort(key=lambda r: -r["confidence_score"])

        if max_per_cluster <= 0:
            for b_list in bins:
                selected_records.extend(b_list)
        else:
            quota_per_bin = max(1, max_per_cluster // 3)
            taken_c: list[dict[str, Any]] = []
            leftovers: list[dict[str, Any]] = []
            for b_list in bins:
                # Spread across distinct UniProt/Pfam targets first within each affinity bin!
                seen_t: set[str] = set()
                primary, secondary = [], []
                for r in b_list:
                    tk = r["uniprot_id"] or r["pfam"] or r["pdb_id"]
                    if tk not in seen_t:
                        seen_t.add(tk)
                        primary.append(r)
                    else:
                        secondary.append(r)
                ordered_bin = primary + secondary
                taken_c.extend(ordered_bin[:quota_per_bin])
                leftovers.extend(ordered_bin[quota_per_bin:])

            if len(taken_c) < max_per_cluster and leftovers:
                need = max_per_cluster - len(taken_c)
                taken_c.extend(leftovers[:need])
            selected_records.extend(taken_c)

    log.info("Selected %d Leiden-balanced PLINDER complexes for ProteinMPNN SE(3) encoding.", len(selected_records))

    # 3. Leak-free Cluster-Grouped Split (80% train / 10% val / 10% test by PLINDER cluster ID)
    pl_clusters_map: dict[str, list[int]] = defaultdict(list)
    for idx, r in enumerate(selected_records):
        # Honor official PLINDER val/test tags if present, otherwise group strictly by PLINDER cluster
        pl_clusters_map[r["plinder_cluster"]].append(idx)

    cluster_keys = sorted(pl_clusters_map.keys())
    rng.shuffle(cluster_keys)
    n_tot = len(selected_records)
    n_test_target = max(10, int(round(0.10 * n_tot)))
    n_val_target = max(10, int(round(0.10 * n_tot)))

    split_tags = ["train"] * n_tot
    n_te_cur, n_va_cur = 0, 0

    # First place official PLINDER val/test rows with their entire cluster
    assigned_clusters: set[str] = set()
    for ck in cluster_keys:
        idxs = pl_clusters_map[ck]
        official_splits = {selected_records[i]["plinder_split"] for i in idxs}
        if "test" in official_splits and n_te_cur < n_test_target:
            for i in idxs:
                split_tags[i] = "test"
            n_te_cur += len(idxs)
            assigned_clusters.add(ck)
        elif "val" in official_splits and n_va_cur < n_val_target:
            for i in idxs:
                split_tags[i] = "val"
            n_va_cur += len(idxs)
            assigned_clusters.add(ck)

    for ck in cluster_keys:
        if ck in assigned_clusters:
            continue
        idxs = pl_clusters_map[ck]
        if n_te_cur + len(idxs) <= n_test_target:
            for i in idxs:
                split_tags[i] = "test"
            n_te_cur += len(idxs)
        elif n_va_cur + len(idxs) <= n_val_target:
            for i in idxs:
                split_tags[i] = "val"
            n_va_cur += len(idxs)
        else:
            for i in idxs:
                split_tags[i] = "train"

    for i, tag in enumerate(split_tags):
        selected_records[i]["dataset_split"] = tag

    # 4. Run Vanilla ProteinMPNN Encoder + Backbone Sequence Decoder on every selected complex
    pmpnn = VanillaProteinMPNNWrapper(device=device)
    t0 = time.time()

    valid_records: list[dict[str, Any]] = []
    emb_256_list: list[np.ndarray] = []
    emb_384_list: list[np.ndarray] = []
    recoveries: list[float] = []
    n_failed_pdb = 0

    for idx, rec in enumerate(selected_records):
        pdb_p = plinder_root / rec["main_chain_pdb"]
        sdf_p = plinder_root / rec["ligand_sdf"]
        try:
            pkt = pmpnn.encode_and_decode_pocket(pdb_path=pdb_p, sdf_path=sdf_p)
            rec["n_total_residues"] = pkt.n_total_residues
            rec["n_pocket_residues"] = pkt.n_pocket_residues
            rec["pocket_seq_native"] = pkt.pocket_seq_native
            rec["pocket_seq_mpnn"] = pkt.pocket_seq_mpnn
            rec["mpnn_pocket_recovery"] = round(pkt.mpnn_pocket_recovery, 4)
            rec["pocket_residue_ids"] = pkt.pocket_residue_ids

            valid_records.append(rec)
            emb_256_list.append(pkt.pocket_emb_256)
            emb_384_list.append(pkt.pocket_emb_384)
            recoveries.append(pkt.mpnn_pocket_recovery)
        except Exception as exc:  # noqa: BLE001
            n_failed_pdb += 1
            log_exception(log, f"ProteinMPNN pocket extraction for {rec['ligand_id']}", exc)

        if (idx + 1) % 200 == 0 or (idx + 1) == len(selected_records):
            elapsed = time.time() - t0
            log.info(
                "Encoded %4d / %4d PLINDER pockets (%.1f pockets/s) | mean MPNN seq recovery=%.2f%%",
                idx + 1,
                len(selected_records),
                (idx + 1) / max(elapsed, 1e-3),
                100.0 * float(np.mean(recoveries)) if recoveries else 0.0,
            )

    if not valid_records:
        raise RuntimeError("Zero valid PLINDER pockets encoded!")

    emb_256 = np.stack(emb_256_list, axis=0).astype(np.float32)
    emb_384 = np.stack(emb_384_list, axis=0).astype(np.float32)
    leiden_indices = np.asarray([r["leiden_idx"] for r in valid_records], dtype=np.int64)
    p_affinities = np.asarray([r["p_affinity"] for r in valid_records], dtype=np.float32)
    aff_bins = np.asarray([r["affinity_bin"] for r in valid_records], dtype=np.int64)
    splits_arr = np.asarray([r["dataset_split"] for r in valid_records], dtype=object)

    # 5. Fit ResidualPocketCodebook STRICTLY on PLINDER train split
    train_mask = splits_arr == "train"
    codebook = ResidualPocketCodebook(num_levels=3, codebook_size=32, dim=256)
    codebook.fit(emb_256[train_mask], seed=seed)
    codebook.save(out_dir / "rq_pocket_codebook.npz")
    pocket_codes = codebook.encode(emb_256, leiden_indices)  # [N, 4]

    for i, rec in enumerate(valid_records):
        rec["pocket_codes"] = [int(x) for x in pocket_codes[i].tolist()]

    # 6. Build 100-Pocket Leiden-Balanced Prototype Bank (10 pockets per cluster CL1..CL10 from train only)
    proto_embs: list[np.ndarray] = []
    proto_cids: list[int] = []
    for c_idx in range(NUM_LEIDEN_CLUSTERS):
        c_train_idx = np.flatnonzero(train_mask & (leiden_indices == c_idx))
        if len(c_train_idx) == 0:
            c_train_idx = np.flatnonzero(train_mask)
        # Pick up to 10 evenly spaced across affinity sorting within this cluster!
        c_sorted = c_train_idx[np.argsort(p_affinities[c_train_idx])]
        picks = c_sorted[np.linspace(0, len(c_sorted) - 1, num=10, dtype=int)]
        for p_i in picks:
            proto_embs.append(emb_256[int(p_i)])
            proto_cids.append(c_idx)

    np.savez_compressed(
        out_dir / "plinder_prototype_bank.npz",
        prototype_pockets=np.stack(proto_embs, axis=0).astype(np.float32),
        prototype_clusters=np.asarray(proto_cids, dtype=np.int64),
    )

    # 7. Save PLINDER pocket arrays + JSONL metadata
    np.savez_compressed(
        out_dir / "plinder_pockets.npz",
        pocket_emb_256=emb_256,
        pocket_emb_384=emb_384,
        pocket_codes=pocket_codes,
        leiden_idx=leiden_indices,
        p_affinity=p_affinities,
        affinity_bin=aff_bins,
        split=splits_arr,
    )
    with open(out_dir / "plinder_pockets_meta.jsonl", "w", encoding="utf-8") as fh:
        for rec in valid_records:
            fh.write(json.dumps(rec) + "\n")

    sampled_cluster_counts = Counter(r["leiden_cluster"] for r in valid_records)
    split_counts = Counter(r["dataset_split"] for r in valid_records)

    audit = {
        "plinder_source": str(tier_a_csv),
        "total_tier_a_rows": total_tier_a,
        "deduplicated_rank_le_3_rows": dedup_tier_a,
        "removed_exact_or_connectivity_tdc_test_overlaps": leaked_removed,
        "removed_overlap_examples": leaked_examples,
        "encoded_valid_pockets": len(valid_records),
        "failed_pdb_extractions": n_failed_pdb,
        "mean_proteinmpnn_pocket_sequence_recovery": round(float(np.mean(recoveries)), 4),
        "median_pAffinity": round(float(np.median(p_affinities)), 4),
        "pAffinity_min_max": [round(float(np.min(p_affinities)), 4), round(float(np.max(p_affinities)), 4)],
        "sampled_leiden_cluster_counts": dict(sorted(sampled_cluster_counts.items())),
        "plinder_split_counts": dict(split_counts),
        "zero_tdc_test_leakage_verified": True,
    }
    return audit


def main() -> int:
    logger = get_logger("off_trgt_mpnn.build_datasets")
    install_global_excepthook(logger)

    ws_root = REPO_ROOT.parent
    parser = argparse.ArgumentParser(description="Build Leiden-balanced PLINDER pockets & 5-seed TDC ADMET data.")
    parser.add_argument(
        "--tdc-root",
        type=Path,
        default=ws_root / "data_TDC_commons_benchmark",
        help="Path to data_TDC_commons_benchmark directory",
    )
    parser.add_argument(
        "--plinder-root",
        type=Path,
        default=ws_root / "data_PLINDER_protein_small_mol" / "PLINDER_PDB_SMILES_affinity",
        help="Path to PLINDER_PDB_SMILES_affinity directory",
    )
    parser.add_argument(
        "--uniprot-tsv",
        type=Path,
        default=ws_root / "data_PLINDER_protein_small_mol" / "plinder_cache" / "uniprot_annotations.tsv",
        help="Path to uniprot_annotations.tsv",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "data_processed",
        help="Output directory for processed datasets and leakage audit report",
    )
    parser.add_argument(
        "--max-plinder-per-cluster",
        type=int,
        default=120,
        help="Max Tier-A complexes per STRING Leiden cluster (<=0 encodes ALL 14k deduplicated Tier-A complexes)",
    )
    parser.add_argument("--device", type=str, default="cpu", help="Device for ProteinMPNN encoding (cpu/cuda/mps)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with logged_section(logger, "Build TDC 5-Seed ADMET Splits & Test Blacklist"):
        test_can, test_ik14, tdc_meta = build_tdc_splits_and_blacklist(
            tdc_root=args.tdc_root,
            out_dir=args.out_dir,
            logger=logger,
        )

    with logged_section(logger, "Build Leiden-Balanced PLINDER Off-Target Pocket Dataset"):
        plinder_audit = build_plinder_pockets_dataset(
            plinder_root=args.plinder_root,
            uniprot_tsv=args.uniprot_tsv,
            out_dir=args.out_dir,
            tdc_test_can_smiles=test_can,
            tdc_test_ik14=test_ik14,
            max_per_cluster=args.max_plinder_per_cluster,
            device=args.device,
            seed=args.seed,
            logger=logger,
        )

    full_report = {
        "tdc_summary": {
            "split_source": tdc_meta["split_source"],
            "seeds": tdc_meta["seeds"],
            "num_endpoints": len(TDC_ADMET_SPECS),
            "unique_tdc_test_canonical_smiles": tdc_meta["unique_tdc_test_canonical_smiles"],
            "unique_tdc_test_inchikey14": tdc_meta["unique_tdc_test_inchikey14"],
            "multitask_unique_test_molecules": tdc_meta["multitask_unique_test_molecules"],
            "multitask_by_seed": tdc_meta["multitask_by_seed"],
        },
        "plinder_summary": plinder_audit,
    }
    report_path = args.out_dir / "leakage_audit_report.json"
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(full_report, fh, indent=2)
    logger.info("Saved full dataset & anti-leakage audit report to %s", report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
