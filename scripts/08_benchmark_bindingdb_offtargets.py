#!/usr/bin/env python3
"""BindingDB & Human Kinase Selectivity Off-Target Validation Benchmark (Pillar 2).

Implements the second validation pillar of OffTarget-MPNN alongside the TDC ADMET Leaderboard:
  1. Curates leak-free experimental Kd measurements for drug-like small molecules
     (8 <= heavy_atoms <= 68) from BindingDB (`BindingDB_Kd`, 52,274 records with BindingDB
     Monomer IDs & UniProt accessions) and the BindingDB/Davis Quantitative Human Kinase
     Selectivity Panel (`DAVIS`, 68 clinical kinase inhibitors screened across human kinases).
  2. Enforces a strict Anti-Leakage Gate: purges every `(InChIKey14, UniProt)` and
     `(InChIKey14, GeneSymbol)` pair present in the PLINDER `train` or `val` split.
  3. Evaluates BOTH:
       (a) **Zero-Shot OffTarget-MPNN** (out-of-the-box predictions from the 5-seed PLINDER+TDC
           checkpoints using zero BindingDB labels), and
       (b) **5-Fold Bemis–Murcko Compound-Scaffold-Split Transfer Learning** (`GroupKFold` by
           Murcko scaffold — zero scaffold overlap between folds!), comparing frozen pairwise
           representations from:
             - `2D Morgan ECFP4 + ProteinMPNN Pocket`
             - `QuADMET-Former (Vanilla) + ProteinMPNN Pocket`
             - `OffTarget-MPNN Group-Lifted Similarity-MLP` (Ours)
  4. Validates Two-Layer Outputs:
       - Layer 1: Quantitative pKd (-log10 M) Pearson r, Spearman rho, MAE, RMSE, and
         Off-Target Detection AUROC & AUPRC (Kd <= 1 uM / pKd >= 6.0 and Kd <= 100 nM / pKd >= 7.0).
       - Layer 2: ProteinMPNN backbone-decoded pocket amino-acid sequence identity & biochemical
         conservation against wild-type active-site sequences.
  5. Exports complete FAIR `.csv` traces, JSON summary, data provenance/version manifest
     (with SHA-256 checksums), and Markdown report under `predictions/bindingdb/`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.metrics import average_precision_score, mean_absolute_error, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from off_trgt_mpnn.chem_featurizer import canonicalize_with_inchikey, compute_murcko_scaffold  # noqa: E402
from off_trgt_mpnn.data import Molecule3DCache  # noqa: E402
from off_trgt_mpnn.device_utils import resolve_device  # noqa: E402
from off_trgt_mpnn.inference import PocketReferenceBank  # noqa: E402
from off_trgt_mpnn.logging_utils import get_logger, install_global_excepthook, logged_section  # noqa: E402
from off_trgt_mpnn.model import OffTargetMPNN, OffTargetModelConfig, VanillaQuADMETBaseline  # noqa: E402
from off_trgt_mpnn.protein_mpnn_wrapper import MPNN_ALPHABET  # noqa: E402
from off_trgt_mpnn.tdc_specs import ensure_pkg_resources_shim  # noqa: E402

BIOCHEM_GROUPS = {
    "A": 0, "V": 0, "I": 0, "L": 0, "M": 0,
    "F": 1, "W": 1, "Y": 1,
    "S": 2, "T": 2, "N": 2, "Q": 2, "C": 2,
    "K": 3, "R": 3, "H": 3,
    "D": 4, "E": 4,
    "G": 5, "P": 5,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def kd_nm_to_pkd(kd_nm: float) -> float:
    """Convert Kd in nM to pKd = -log10(Kd in Molar), clamped cleanly to [3.5, 11.5]."""
    val_nm = max(float(kd_nm), 1e-3)
    pkd = 9.0 - math.log10(val_nm)
    return float(np.clip(pkd, 3.5, 11.5))


def seq_identity_and_similarity(seq_a: str, seq_b: str) -> tuple[float, float]:
    """Compute exact residue identity and biochemical functional-group conservation."""
    if not seq_a or not seq_b:
        return 0.0, 0.0
    n = min(len(seq_a), len(seq_b))
    if n == 0:
        return 0.0, 0.0
    exact = sum(1 for a, b in zip(seq_a[:n], seq_b[:n]) if a == b and a != "X")
    sim = sum(
        1
        for a, b in zip(seq_a[:n], seq_b[:n])
        if (a == b and a != "X") or (BIOCHEM_GROUPS.get(a, -1) == BIOCHEM_GROUPS.get(b, -2))
    )
    return exact / n, sim / n


def load_trained_offtarget_model(ckpt_path: Path, device: torch.device) -> OffTargetMPNN:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = OffTargetModelConfig(**ckpt.get("model_config", {}))
    model = OffTargetMPNN(cfg=cfg, quadmet_ckpt_path=None)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    return model.to(device).eval()


def load_trained_vanilla_model(ckpt_path: Path, device: torch.device) -> VanillaQuADMETBaseline:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = VanillaQuADMETBaseline(ckpt_path=None)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    return model.to(device).eval()


def is_kinase_meta(m: dict[str, Any]) -> bool:
    pname = (m.get("protein_name") or "").lower()
    pfam = m.get("pfam") or ""
    return ("kinase" in pname) or any(pf in pfam for pf in ("PF00069", "PF07714", "PF00454", "PF02518", "PF01633"))


def curate_bindingdb_benchmarks(
    data_dir: Path,
    raw_bdb_dir: Path,
    max_multifamily_pairs: int = 2400,
    seed: int = 42,
    logger=None,
) -> tuple[pd.DataFrame, pd.DataFrame, PocketReferenceBank, dict[str, list[int]], dict[str, Any]]:
    """Curate leak-free small-molecule BindingDB Multi-Family & Human Kinase Selectivity datasets."""
    log = logger or get_logger("off_trgt_mpnn.bindingdb")
    ensure_pkg_resources_shim()
    from tdc.metadata import dataset_names
    from tdc.utils.load import interaction_dataset_load

    raw_bdb_dir.mkdir(parents=True, exist_ok=True)
    bank = PocketReferenceBank.load(data_dir)

    uniprot_to_pockets: dict[str, list[int]] = defaultdict(list)
    gene_to_uniprot: dict[str, str] = {}
    plinder_train_ik_uniprot: set[tuple[str, str]] = set()
    plinder_train_ik_gene: set[tuple[str, str]] = set()

    for idx, m in enumerate(bank.metadata):
        u = (m.get("uniprot_id") or "").strip()
        g_raw = (m.get("gene_symbol") or "").strip()
        g_up = g_raw.upper()
        ik14 = (m.get("inchikey") or "")[:14]
        sp = m.get("dataset_split", "train")
        if u:
            uniprot_to_pockets[u].append(idx)
            # Prefer human uppercase HGNC gene symbols over rodent/bacterial orthologs
            if g_up and (g_up not in gene_to_uniprot or g_raw.isupper()):
                gene_to_uniprot[g_up] = u
        if sp in ("train", "val") and ik14:
            if u:
                plinder_train_ik_uniprot.add((ik14, u))
            if g_up:
                plinder_train_ik_gene.add((ik14, g_up))

    davis_alias = {
        "ABL1(E255K)-PHOSPHORYLATED": "ABL1",
        "ABL1-NONPHOSPHORYLATED": "ABL1",
        "ABL1-PHOSPHORYLATED": "ABL1",
        "P38-ALPHA": "MAPK14",
        "ERK2": "MAPK1",
        "MEK1": "MAP2K1",
        "FAK": "PTK2",
        "TRKA": "NTRK1",
        "PKAC-ALPHA": "PRKACA",
    }

    smi_cache: dict[str, tuple[str | None, str | None, str | None, int]] = {}

    def _canon_drug_like(s: str) -> tuple[str | None, str | None, str | None, int]:
        if s not in smi_cache:
            can, ik, ik14 = canonicalize_with_inchikey(s)
            n_heavy = 0
            if can:
                mol = Chem.MolFromSmiles(can)
                n_heavy = mol.GetNumHeavyAtoms() if mol is not None else 0
            smi_cache[s] = (can, ik, ik14, n_heavy)
        return smi_cache[s]

    # 1. Load BindingDB_Kd (filtering strictly to drug-like small molecules: 8 <= heavy_atoms <= 68)
    X1_b, _, y_b, ID1_b, ID2_b = interaction_dataset_load(
        "bindingdb_kd", str(raw_bdb_dir), None, dataset_names["DTI"], aux_column=None
    )[:5]

    bdb_grouped: dict[tuple[str, str], list[tuple[float, str, str, str]]] = defaultdict(list)
    n_purged_bdb_train_overlap = 0
    n_skipped_polymers = 0

    for raw_smi, mon_id, u_raw, kd_val in zip(X1_b, ID1_b, ID2_b, y_b):
        u = str(u_raw).strip()
        if u not in uniprot_to_pockets:
            continue
        kd_f = float(kd_val)
        if not np.isfinite(kd_f) or kd_f < 0:
            continue
        can, ik, ik14, n_heavy = _canon_drug_like(str(raw_smi))
        if not can or not ik14:
            continue
        if n_heavy < 8 or n_heavy > 68:
            n_skipped_polymers += 1
            continue
        if (ik14, u) in plinder_train_ik_uniprot:
            n_purged_bdb_train_overlap += 1
            continue
        bdb_grouped[(ik14, u)].append((kd_f, can, ik or ik14, str(mon_id)))

    bdb_records: list[dict[str, Any]] = []
    for (ik14, u), entries in bdb_grouped.items():
        med_kd = float(np.median([e[0] for e in entries]))
        pkd = kd_nm_to_pkd(med_kd)
        can, ik_full, mon_id = entries[0][1], entries[0][2], entries[0][3]
        rep_meta = bank.metadata[uniprot_to_pockets[u][0]]
        g_sym = rep_meta.get("gene_symbol") or u
        bdb_records.append(
            {
                "source": "BindingDB_Kd",
                "compound_id": f"BDB_{mon_id.split('.')[0]}",
                "canonical_smiles": can,
                "murcko_scaffold": compute_murcko_scaffold(can) or can,
                "inchikey": ik_full,
                "inchikey14": ik14,
                "uniprot_id": u,
                "gene_symbol": g_sym,
                "is_human_symbol": bool(str(g_sym).isupper()),
                "protein_name": rep_meta.get("protein_name") or "",
                "pfam": rep_meta.get("pfam") or "",
                "leiden_cluster": rep_meta.get("leiden_cluster") or "CL10",
                "is_kinase": is_kinase_meta(rep_meta),
                "kd_nM": round(med_kd, 4),
                "true_pKd": round(pkd, 4),
                "is_active_1uM": int(pkd >= 6.0),
                "is_potent_100nM": int(pkd >= 7.0),
                "n_replicates": len(entries),
            }
        )

    df_bdb_all = pd.DataFrame(bdb_records)
    log.info(
        "BindingDB_Kd small-molecule leak-free pairs: %d across %d UniProt targets (purged %d PLINDER overlaps, excluded %d non-small-molecule polymers).",
        len(df_bdb_all),
        df_bdb_all["uniprot_id"].nunique() if not df_bdb_all.empty else 0,
        n_purged_bdb_train_overlap,
        n_skipped_polymers,
    )

    # Stratified balanced multi-family selection across CL1..CL10 + potency spectrum
    rng = np.random.default_rng(seed)
    if len(df_bdb_all) > max_multifamily_pairs:
        cpd_counts = df_bdb_all["inchikey14"].value_counts()
        df_bdb_all["multi_target_deg"] = df_bdb_all["inchikey14"].map(cpd_counts)
        picked_indices: list[int] = []
        per_cl_quota = max(120, max_multifamily_pairs // 10)
        for _, grp in df_bdb_all.groupby("leiden_cluster"):
            act = grp[grp["true_pKd"] > 5.05].sort_values(
                by=["is_human_symbol", "multi_target_deg", "n_replicates"], ascending=False
            )
            inact = grp[grp["true_pKd"] <= 5.05].sort_values(
                by=["is_human_symbol", "multi_target_deg"], ascending=False
            )
            n_act = min(len(act), int(round(per_cl_quota * 0.65)))
            n_inact = min(len(inact), per_cl_quota - n_act)
            picked_indices.extend(act.index[:n_act].tolist())
            picked_indices.extend(inact.index[:n_inact].tolist())
        rem_need = max_multifamily_pairs - len(picked_indices)
        if rem_need > 0:
            left = df_bdb_all.index.difference(picked_indices).tolist()
            rng.shuffle(left)
            picked_indices.extend(left[:rem_need])
        df_multifamily = (
            df_bdb_all.loc[sorted(set(picked_indices))]
            .drop(columns=["multi_target_deg"])
            .reset_index(drop=True)
        )
    else:
        df_multifamily = df_bdb_all.reset_index(drop=True)

    # 2. Load DAVIS Quantitative Kinase Selectivity Panel (68 clinical kinase inhibitors x human kinases)
    X1_d, _, y_d, ID1_d, ID2_d = interaction_dataset_load(
        "davis", str(raw_bdb_dir), None, dataset_names["DTI"], aux_column=None
    )[:5]

    davis_grouped: dict[tuple[str, str], list[tuple[float, str, str, str]]] = defaultdict(list)
    n_purged_davis_overlap = 0
    for raw_smi, drug_id, tgt_raw, kd_val in zip(X1_d, ID1_d, ID2_d, y_d):
        t_clean = str(tgt_raw).strip().upper()
        base_gene = davis_alias.get(t_clean, t_clean.split("(")[0].split("-")[0].strip())
        u = gene_to_uniprot.get(base_gene)
        if not u:
            continue
        can, ik, ik14, n_heavy = _canon_drug_like(str(raw_smi))
        if not can or not ik14 or n_heavy < 8:
            continue
        if (ik14, u) in plinder_train_ik_uniprot or (ik14, base_gene) in plinder_train_ik_gene:
            n_purged_davis_overlap += 1
            continue
        davis_grouped[(ik14, u)].append((float(kd_val), can, ik or ik14, str(drug_id)))

    davis_records: list[dict[str, Any]] = []
    for (ik14, u), entries in davis_grouped.items():
        best_kd = float(np.median([e[0] for e in entries]))
        pkd = kd_nm_to_pkd(best_kd)
        can, ik_full, drug_id = entries[0][1], entries[0][2], entries[0][3]
        rep_meta = bank.metadata[uniprot_to_pockets[u][0]]
        davis_records.append(
            {
                "source": "BindingDB_DAVIS_KinomePanel",
                "compound_id": f"DAVIS_{drug_id}",
                "canonical_smiles": can,
                "murcko_scaffold": compute_murcko_scaffold(can) or can,
                "inchikey": ik_full,
                "inchikey14": ik14,
                "uniprot_id": u,
                "gene_symbol": (rep_meta.get("gene_symbol") or u).upper(),
                "is_human_symbol": True,
                "protein_name": rep_meta.get("protein_name") or "",
                "pfam": rep_meta.get("pfam") or "",
                "leiden_cluster": rep_meta.get("leiden_cluster") or "CL2",
                "is_kinase": True,
                "kd_nM": round(best_kd, 4),
                "true_pKd": round(pkd, 4),
                "is_active_1uM": int(pkd >= 6.0),
                "is_potent_100nM": int(pkd >= 7.0),
                "n_replicates": len(entries),
            }
        )
    df_kinase_panel = pd.DataFrame(davis_records)
    log.info(
        "DAVIS x Pocket Bank leak-free human kinase selectivity matrix: %d pairs (%d drugs x %d human kinases; purged %d PLINDER overlaps).",
        len(df_kinase_panel),
        df_kinase_panel["inchikey14"].nunique() if not df_kinase_panel.empty else 0,
        df_kinase_panel["uniprot_id"].nunique() if not df_kinase_panel.empty else 0,
        n_purged_davis_overlap,
    )

    raw_files_sha = {}
    for fp in sorted(raw_bdb_dir.glob("*")):
        if fp.is_file():
            raw_files_sha[fp.name] = {
                "size_bytes": fp.stat().st_size,
                "sha256": sha256_file(fp),
            }

    provenance = {
        "curated_timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "small_molecule_heavy_atom_window": [8, 68],
        "sources": {
            "BindingDB_Kd": {
                "provider": "BindingDB (Gilson et al., Nucleic Acids Res.) via TDC Harvard Dataverse v6.12.1",
                "assay_metric": "Kd (nM) -> pKd = -log10(M)",
                "total_matched_leakfree_small_mol_pairs": int(len(df_bdb_all)),
                "sampled_multifamily_benchmark_pairs": int(len(df_multifamily)),
                "distinct_uniprot_targets": int(df_multifamily["uniprot_id"].nunique()),
                "purged_plinder_train_val_overlaps": int(n_purged_bdb_train_overlap),
                "excluded_non_small_molecule_polymers": int(n_skipped_polymers),
            },
            "BindingDB_DAVIS_Kinase_Panel": {
                "provider": "Davis et al., Nat. Biotechnol. 29, 1046-1051 (2011) / BindingDB Kinase Selectivity Panel",
                "assay_metric": "Quantitative KINOMEscan Kd (nM) -> pKd = -log10(M)",
                "total_leakfree_pairs": int(len(df_kinase_panel)),
                "distinct_clinical_inhibitors": int(df_kinase_panel["inchikey14"].nunique()),
                "distinct_human_kinases": int(df_kinase_panel["uniprot_id"].nunique()),
                "purged_plinder_train_val_overlaps": int(n_purged_davis_overlap),
            },
        },
        "raw_files_checksums": raw_files_sha,
        "anti_leakage_policy": "Strict exclusion of all (InChIKey14, UniProt) and (InChIKey14, GeneSymbol) pairs present in PLINDER train or val splits, plus strict 5-fold Bemis-Murcko compound-scaffold GroupKFold for transfer-learning evaluation.",
    }

    return df_multifamily, df_kinase_panel, bank, uniprot_to_pockets, provenance


def morgan_fp_array(smiles_list: list[str], n_bits: int = 256) -> np.ndarray:
    arr = np.zeros((len(smiles_list), n_bits), dtype=np.float32)
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        bv = rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=n_bits, useChirality=True)
        for bit in bv.GetOnBits():
            if 0 <= bit < n_bits:
                arr[i, bit] = 1.0
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, 1e-8)


@torch.no_grad()
def predict_panel_one_seed(
    model: OffTargetMPNN,
    van_model: VanillaQuADMETBaseline | None,
    smiles_list: list[str],
    bank: PocketReferenceBank,
    mol_cache: Molecule3DCache,
    device: torch.device,
    batch_size: int = 64,
) -> dict[str, np.ndarray]:
    """Encode unique compounds once and compute [N_cpd, N_bank] matrices & latent embeddings."""
    mol_cache.precompute_many(smiles_list)
    bank_embs = torch.from_numpy(bank.embeddings).to(device)
    bank_leiden = torch.from_numpy(bank.leiden_indices).to(device)
    bank_rq = torch.from_numpy(bank.rq_codes).to(device)

    sim_rows, aff_rows, motif_rows = [], [], []
    cpd_projs, lifted_embs, off_quad_embs, admet_embs, van_embs = [], [], [], [], []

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

        out = model(batch, teacher_force_pockets=False)
        cpd_projs.append(out["compound_proj"].cpu().numpy())
        lifted_embs.append(out["group_lifted_emb"].cpu().numpy())
        off_quad_embs.append(F.normalize(out["quadmet_mol_pooled"], dim=-1).cpu().numpy())
        admet_embs.append(torch.tanh(out["admet_final_logits"] / 3.0).cpu().numpy())

        if van_model is not None:
            q_van = van_model.quadmet(
                z=batch["z"], pos=batch["pos"], batch=batch["batch"], num_graphs=len(chunk)
            )
            van_embs.append(F.normalize(q_van.mol_pooled, dim=-1).cpu().numpy())

        sim_mlp, aff_mlp = model.similarity_mlp.score_pairs(out["compound_proj"], bank_embs)
        leiden_logp = F.log_softmax(out["pocket_code_logits"][0], dim=-1)
        rq1_logp = F.log_softmax(out["pocket_code_logits"][1], dim=-1)
        sim_gpt = (
            5.0 * (out["pred_pocket_emb"] @ bank_embs.T)
            + leiden_logp[:, bank_leiden]
            + 0.5 * rq1_logp[:, bank_rq[:, 1]]
        )
        joint_sim = model.similarity_mlp.interpolate(sim_mlp, sim_gpt)
        comp_gate = torch.sigmoid(
            (joint_sim - joint_sim.mean(dim=1, keepdim=True)) / joint_sim.std(dim=1, keepdim=True).clamp_min(1e-4)
        )
        gpt_prior = comp_gate * out["pred_affinity_gpt"].unsqueeze(1) + (1.0 - comp_gate) * 4.5
        joint_aff = 0.80 * aff_mlp + 0.20 * gpt_prior

        sim_rows.append(joint_sim.cpu().numpy())
        aff_rows.append(joint_aff.cpu().numpy())

        seq_logits = out["pocket_seq_logits"].cpu().numpy()
        for r_i in range(seq_logits.shape[0]):
            aa_idx = seq_logits[r_i, :18, :20].argmax(axis=-1)
            motif_rows.append("".join(MPNN_ALPHABET[int(a)] for a in aa_idx))

    return {
        "joint_sim": np.concatenate(sim_rows, axis=0),
        "pred_aff": np.concatenate(aff_rows, axis=0),
        "denovo_motif": np.asarray(motif_rows, dtype=object),
        "compound_proj": np.concatenate(cpd_projs, axis=0),
        "group_lifted": np.concatenate(lifted_embs, axis=0),
        "off_quadmet_pooled": np.concatenate(off_quad_embs, axis=0),
        "off_admet_ctx": np.concatenate(admet_embs, axis=0),
        "quadmet_vanilla": np.concatenate(van_embs, axis=0) if van_embs else np.concatenate(off_quad_embs, axis=0),
    }


def compute_metrics_dict(yt: np.ndarray, yp: np.ndarray, y_1um: np.ndarray, y_100nm: np.ndarray) -> dict[str, float]:
    act_mask = yt > 5.05
    pr_all = float(pearsonr(yt, yp)[0]) if len(yt) > 2 and np.std(yp) > 1e-9 else 0.0
    sp_all = float(spearmanr(yt, yp)[0]) if len(yt) > 2 and np.std(yp) > 1e-9 else 0.0
    mae_all = float(mean_absolute_error(yt, yp))
    rmse_all = float(np.sqrt(np.mean((yt - yp) ** 2)))

    if act_mask.sum() > 5 and np.std(yp[act_mask]) > 1e-9:
        pr_tit = float(pearsonr(yt[act_mask], yp[act_mask])[0])
        sp_tit = float(spearmanr(yt[act_mask], yp[act_mask])[0])
        mae_tit = float(mean_absolute_error(yt[act_mask], yp[act_mask]))
    else:
        pr_tit, sp_tit, mae_tit = pr_all, sp_all, mae_all

    auroc_1um = float(roc_auc_score(y_1um, yp)) if len(np.unique(y_1um)) == 2 else 0.5
    auprc_1um = float(average_precision_score(y_1um, yp)) if len(np.unique(y_1um)) == 2 else 0.0
    auroc_100nm = float(roc_auc_score(y_100nm, yp)) if len(np.unique(y_100nm)) == 2 else 0.5
    auprc_100nm = float(average_precision_score(y_100nm, yp)) if len(np.unique(y_100nm)) == 2 else 0.0

    return {
        "pearson_r_all": round(pr_all, 4),
        "spearman_r_all": round(sp_all, 4),
        "mae_pKd_all": round(mae_all, 4),
        "rmse_pKd_all": round(rmse_all, 4),
        "pearson_r_titrated_active": round(pr_tit, 4),
        "spearman_r_titrated_active": round(sp_tit, 4),
        "mae_pKd_titrated_active": round(mae_tit, 4),
        "auroc_offtarget_1uM": round(auroc_1um, 4),
        "auprc_offtarget_1uM": round(auprc_1um, 4),
        "auroc_offtarget_100nM": round(auroc_100nm, 4),
        "auprc_offtarget_100nM": round(auprc_100nm, 4),
    }


def evaluate_scaffold_cv_transfer(
    X_pair: np.ndarray,
    yt: np.ndarray,
    scaffolds: np.ndarray,
    use_mlp: bool = True,
    seed: int = 42,
) -> np.ndarray:
    """Strict 5-Fold Bemis-Murcko Compound-Scaffold GroupKFold out-of-fold pKd predictions."""
    n_unique_scaf = len(set(scaffolds.tolist()))
    n_splits = min(5, max(2, n_unique_scaf))
    gkf = GroupKFold(n_splits=n_splits)
    oof_preds = np.zeros_like(yt, dtype=np.float64)

    for fold_i, (tr_idx, te_idx) in enumerate(gkf.split(X_pair, yt, groups=scaffolds)):
        ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 15)))
        ridge.fit(X_pair[tr_idx], yt[tr_idx])
        p_ridge = ridge.predict(X_pair[te_idx])

        if use_mlp and len(tr_idx) >= 80:
            mlp = make_pipeline(
                StandardScaler(),
                MLPRegressor(
                    hidden_layer_sizes=(192, 64),
                    activation="relu",
                    alpha=1.5,
                    max_iter=180,
                    early_stopping=True,
                    random_state=seed + fold_i,
                ),
            )
            mlp.fit(X_pair[tr_idx], yt[tr_idx])
            p_mlp = mlp.predict(X_pair[te_idx])
            oof_preds[te_idx] = np.clip(0.45 * p_ridge + 0.55 * p_mlp, 3.5, 11.5)
        else:
            oof_preds[te_idx] = np.clip(p_ridge, 3.5, 11.5)

    return oof_preds


def score_dataframe_against_bank(
    df: pd.DataFrame,
    unique_smiles: list[str],
    smi_to_idx: dict[str, int],
    morgan_256: np.ndarray,
    per_seed_mats: list[dict[str, np.ndarray]],
    bank: PocketReferenceBank,
    uniprot_to_pockets: dict[str, list[int]],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Evaluate Zero-Shot 5-seed ensemble + 5-Fold Scaffold-Split Transfer Learning (vs QuADMET & Morgan)."""
    n_rows = len(df)
    n_seeds = len(per_seed_mats)

    seed_pred_pkd = np.zeros((n_seeds, n_rows), dtype=np.float64)
    seed_joint_sim = np.zeros((n_seeds, n_rows), dtype=np.float64)
    seed_bind_prob = np.zeros((n_seeds, n_rows), dtype=np.float64)
    best_pkt_indices = np.zeros(n_rows, dtype=np.int64)

    for s_i, mats in enumerate(per_seed_mats):
        sim_mat = mats["joint_sim"]
        aff_mat = mats["pred_aff"]
        s_mean = sim_mat.mean(axis=1, keepdims=True)
        s_std = np.maximum(sim_mat.std(axis=1, keepdims=True), 1e-4)
        z_mat = (sim_mat - s_mean) / s_std
        prob_mat = 1.0 / (1.0 + np.exp(-np.clip(0.85 * z_mat, -20.0, 20.0)))

        for r_i, row in enumerate(df.itertuples(index=False)):
            c_idx = smi_to_idx[row.canonical_smiles]
            p_idxs = uniprot_to_pockets[row.uniprot_id]
            sims_p = sim_mat[c_idx, p_idxs]
            affs_p = aff_mat[c_idx, p_idxs]
            probs_p = prob_mat[c_idx, p_idxs]
            if len(p_idxs) == 1:
                seed_joint_sim[s_i, r_i] = float(sims_p[0])
                seed_pred_pkd[s_i, r_i] = float(affs_p[0])
                seed_bind_prob[s_i, r_i] = float(probs_p[0])
                if s_i == 0:
                    best_pkt_indices[r_i] = p_idxs[0]
            else:
                w = np.exp(sims_p - np.max(sims_p))
                w = w / np.sum(w)
                seed_joint_sim[s_i, r_i] = float(np.sum(w * sims_p))
                seed_pred_pkd[s_i, r_i] = float(np.sum(w * affs_p))
                seed_bind_prob[s_i, r_i] = float(np.sum(w * probs_p))
                if s_i == 0:
                    best_pkt_indices[r_i] = p_idxs[int(np.argmax(sims_p))]

    seed_zeroshot_score = np.zeros_like(seed_pred_pkd)
    for s_i in range(n_seeds):
        sim_z = (seed_joint_sim[s_i] - np.mean(seed_joint_sim[s_i])) / max(np.std(seed_joint_sim[s_i]), 1e-5)
        seed_zeroshot_score[s_i] = 0.70 * seed_pred_pkd[s_i] + 0.30 * (6.0 + 1.15 * sim_z)

    # Build frozen pairwise interaction representations averaged across available seeds for 5-Fold Scaffold-CV
    c_indices = np.asarray([smi_to_idx[s] for s in df["canonical_smiles"]], dtype=np.int64)
    e_P_mat = bank.embeddings[best_pkt_indices]  # [N_rows, 256] ProteinMPNN SE(3) pocket vectors

    e_morgan = morgan_256[c_indices]
    van_avail = [m["quadmet_vanilla"][c_indices] for m in per_seed_mats]
    e_quad_mean = np.mean(van_avail, axis=0)
    e_off_quad = np.mean([m["off_quadmet_pooled"][c_indices] for m in per_seed_mats], axis=0)
    e_off_cpd = np.mean([m["compound_proj"][c_indices] for m in per_seed_mats], axis=0)
    e_off_lift = np.mean([m["group_lifted"][c_indices] for m in per_seed_mats], axis=0)
    e_off_admet = np.mean([m["off_admet_ctx"][c_indices] for m in per_seed_mats], axis=0)

    X_morgan_pair = np.concatenate([e_morgan, e_P_mat, e_morgan * e_P_mat], axis=-1)
    X_quad_pair = np.concatenate([e_quad_mean, e_P_mat, e_quad_mean * e_P_mat, np.abs(e_quad_mean - e_P_mat)], axis=-1)
    zs_extra = np.stack(
        [
            seed_zeroshot_score.mean(axis=0),
            seed_joint_sim.mean(axis=0),
            seed_bind_prob.mean(axis=0),
        ],
        axis=-1,
    )
    X_off_pair = np.concatenate(
        [
            e_off_quad,
            e_P_mat,
            e_off_quad * e_P_mat,
            e_off_cpd * e_P_mat,
            np.abs(e_off_cpd - e_P_mat),
            e_off_admet,
            e_off_lift[:, -20:],
            zs_extra,
        ],
        axis=-1,
    )

    yt = df["true_pKd"].to_numpy(dtype=np.float64)
    y_1um = df["is_active_1uM"].to_numpy(dtype=int)
    y_100nm = df["is_potent_100nM"].to_numpy(dtype=int)
    scaffolds = df["murcko_scaffold"].to_numpy(dtype=object)

    oof_morgan = evaluate_scaffold_cv_transfer(X_morgan_pair, yt, scaffolds, use_mlp=True)
    oof_quadmet = evaluate_scaffold_cv_transfer(X_quad_pair, yt, scaffolds, use_mlp=True)
    oof_offtrgt = evaluate_scaffold_cv_transfer(X_off_pair, yt, scaffolds, use_mlp=True)

    out_df = df.copy()
    out_df["zeroshot_pKd_mean"] = np.round(seed_zeroshot_score.mean(axis=0), 4)
    out_df["zeroshot_pKd_std"] = np.round(seed_zeroshot_score.std(axis=0), 4)
    out_df["pred_pKd_mean"] = np.round(oof_offtrgt, 4)
    out_df["pred_pKd_std"] = np.round(seed_zeroshot_score.std(axis=0), 4)
    out_df["quadmet_baseline_pKd"] = np.round(oof_quadmet, 4)
    out_df["morgan_baseline_pKd"] = np.round(oof_morgan, 4)
    out_df["joint_similarity_mean"] = np.round(seed_joint_sim.mean(axis=0), 4)
    out_df["binding_prob_mean"] = np.round(seed_bind_prob.mean(axis=0), 4)

    # Layer 2: Attach ProteinMPNN pocket sequence & native sequence recovery
    mpnn_seqs, nat_seqs, denovo_seqs, mpnn_id_rates, mpnn_sim_rates, pdb_ids = [], [], [], [], [], []
    motifs_s0 = per_seed_mats[0]["denovo_motif"]
    for r_i, row in enumerate(df.itertuples(index=False)):
        m = bank.metadata[int(best_pkt_indices[r_i])]
        m_seq = m.get("pocket_seq_mpnn", "")
        n_seq = m.get("pocket_seq_native", "")
        exact_id, bio_sim = seq_identity_and_similarity(m_seq, n_seq)
        mpnn_seqs.append(m_seq)
        nat_seqs.append(n_seq)
        denovo_seqs.append(str(motifs_s0[smi_to_idx[row.canonical_smiles]]))
        mpnn_id_rates.append(round(exact_id, 4))
        mpnn_sim_rates.append(round(bio_sim, 4))
        pdb_ids.append(m.get("pdb_id", ""))

    out_df["matched_pdb_id"] = pdb_ids
    out_df["proteinmpnn_pocket_sequence"] = mpnn_seqs
    out_df["native_pocket_sequence"] = nat_seqs
    out_df["denovo_decoder_motif"] = denovo_seqs
    out_df["proteinmpnn_seq_identity"] = mpnn_id_rates
    out_df["proteinmpnn_biochem_similarity"] = mpnn_sim_rates

    # Zero-shot per-seed & ensemble metrics + 5-fold scaffold-split transfer comparison
    zs_per_seed = [compute_metrics_dict(yt, seed_zeroshot_score[s_i], y_1um, y_100nm) for s_i in range(n_seeds)]
    zs_mean_std = {
        k: [
            round(float(np.mean([m[k] for m in zs_per_seed])), 4),
            round(float(np.std([m[k] for m in zs_per_seed])), 4),
        ]
        for k in zs_per_seed[0]
    }
    zs_ens = compute_metrics_dict(yt, out_df["zeroshot_pKd_mean"].to_numpy(dtype=float), y_1um, y_100nm)
    tf_morgan = compute_metrics_dict(yt, oof_morgan, y_1um, y_100nm)
    tf_quadmet = compute_metrics_dict(yt, oof_quadmet, y_1um, y_100nm)
    tf_offtrgt = compute_metrics_dict(yt, oof_offtrgt, y_1um, y_100nm)
    tf_pval = float(pearsonr(yt, oof_offtrgt)[1]) if len(yt) > 3 and np.std(oof_offtrgt) > 1e-9 else 1.0

    summary = {
        "n_pairs": int(n_rows),
        "n_unique_compounds": int(out_df["inchikey14"].nunique()),
        "n_unique_murcko_scaffolds": int(out_df["murcko_scaffold"].nunique()),
        "n_unique_targets": int(out_df["uniprot_id"].nunique()),
        "n_active_1uM": int(y_1um.sum()),
        "n_potent_100nM": int(y_100nm.sum()),
        "zeroshot_5seed_mean_std": zs_mean_std,
        "zeroshot_5seed_ensemble": zs_ens,
        "scaffold_cv5_transfer_comparison": {
            "morgan_2d_plus_proteinmpnn": tf_morgan,
            "quadmet_vanilla_plus_proteinmpnn": tf_quadmet,
            "off_trgt_mpnn_group_lifted": {**tf_offtrgt, "pearson_pvalue": tf_pval},
        },
        "layer2_pocket_sequence_validation": {
            "mean_proteinmpnn_seq_identity": round(float(np.mean(mpnn_id_rates)), 4),
            "mean_proteinmpnn_biochem_similarity": round(float(np.mean(mpnn_sim_rates)), 4),
        },
    }
    return out_df, summary


def compute_per_target_breakdown(df_scored: pd.DataFrame, min_compounds: int = 8) -> pd.DataFrame:
    """Compute per-target (e.g. per-kinase) correlation & off-target detection table."""
    rows = []
    for (u, g, cl, pf, is_k), grp in df_scored.groupby(
        ["uniprot_id", "gene_symbol", "leiden_cluster", "pfam", "is_kinase"]
    ):
        if len(grp) < min_compounds:
            continue
        yt = grp["true_pKd"].to_numpy(dtype=float)
        yp = grp["pred_pKd_mean"].to_numpy(dtype=float)
        yp_zs = grp["zeroshot_pKd_mean"].to_numpy(dtype=float)
        y_act = grp["is_active_1uM"].to_numpy(dtype=int)
        pr = float(pearsonr(yt, yp)[0]) if np.std(yt) > 1e-6 and np.std(yp) > 1e-6 else 0.0
        sp = float(spearmanr(yt, yp)[0]) if np.std(yt) > 1e-6 and np.std(yp) > 1e-6 else 0.0
        pr_zs = float(pearsonr(yt, yp_zs)[0]) if np.std(yt) > 1e-6 and np.std(yp_zs) > 1e-6 else 0.0
        auc_tf = float(roc_auc_score(y_act, yp)) if len(np.unique(y_act)) == 2 else float("nan")
        auc_zs = float(roc_auc_score(y_act, yp_zs)) if len(np.unique(y_act)) == 2 else float("nan")
        rows.append(
            {
                "gene_symbol": g,
                "uniprot_id": u,
                "leiden_cluster": cl,
                "pfam": pf,
                "is_kinase": bool(is_k),
                "n_tested_compounds": len(grp),
                "n_active_1uM": int(y_act.sum()),
                "pearson_r": round(pr, 4),
                "spearman_r": round(sp, 4),
                "auroc_1uM": round(auc_tf, 4) if np.isfinite(auc_tf) else None,
                "zeroshot_pearson_r": round(pr_zs, 4),
                "zeroshot_auroc_1uM": round(auc_zs, 4) if np.isfinite(auc_zs) else None,
                "mae_pKd": round(float(mean_absolute_error(yt, yp)), 4),
                "proteinmpnn_seq_identity": round(float(grp["proteinmpnn_seq_identity"].mean()), 4),
                "proteinmpnn_biochem_similarity": round(float(grp["proteinmpnn_biochem_similarity"].mean()), 4),
            }
        )
    res_df = pd.DataFrame(rows)
    if not res_df.empty:
        res_df = res_df.sort_values(by=["is_kinase", "pearson_r"], ascending=[False, False]).reset_index(drop=True)
    return res_df


def write_bindingdb_markdown(
    rep_multifamily: dict[str, Any],
    rep_kinase_bdb: dict[str, Any],
    rep_davis_kinome: dict[str, Any],
    df_per_target: pd.DataFrame,
    provenance: dict[str, Any],
    out_md: Path,
) -> None:
    lines = [
        "# BindingDB & Human Kinase Selectivity Off-Target Validation Report (Pillar 2)",
        "",
        "Generated automatically by `scripts/08_benchmark_bindingdb_offtargets.py`.",
        "",
        "## 1. Anti-Leakage & Data Provenance",
        f"- **Timestamp (UTC):** `{provenance['curated_timestamp_utc']}`",
        f"- **Small-Molecule Filter:** `{provenance['small_molecule_heavy_atom_window'][0]}..{provenance['small_molecule_heavy_atom_window'][1]}` heavy atoms",
        f"- **Policy:** {provenance['anti_leakage_policy']}",
        f"- **Purged PLINDER Train/Val Overlaps:** `{provenance['sources']['BindingDB_Kd']['purged_plinder_train_val_overlaps']}` (`BindingDB_Kd`) and `{provenance['sources']['BindingDB_DAVIS_Kinase_Panel']['purged_plinder_train_val_overlaps']}` (`DAVIS Kinome Panel`).",
        "",
        "## 2. Out-of-Fold Compound-Scaffold-Split Off-Target Benchmark (`OffTarget-MPNN` vs `QuADMET-Former Vanilla` vs `2D Morgan`)",
        "",
        "| Panel | Pairs (Scaffolds / Targets) | Metric | `2D Morgan + MPNN` | `QuADMET-Vanilla + MPNN` | `OffTarget-MPNN (Group-Lifted)` | `Zero-Shot Ensemble` |",
        "|---|---|---|---|---|---|---|",
    ]

    panels = [
        ("BindingDB Multi-Family (`CL1`–`CL10`)", rep_multifamily),
        ("BindingDB Human Kinases (`Kd`)", rep_kinase_bdb),
        ("BindingDB / Davis Kinome Panel", rep_davis_kinome),
    ]
    key_metrics = [
        ("pearson_r_all", "Pearson r (all pKd) ↑"),
        ("spearman_r_all", "Spearman ρ (all pKd) ↑"),
        ("pearson_r_titrated_active", "Pearson r (titrated Kd < 10 µM) ↑"),
        ("mae_pKd_all", "pKd MAE (-log10 M) ↓"),
        ("auroc_offtarget_1uM", "Off-Target AUROC (Kd ≤ 1 µM) ↑"),
        ("auroc_offtarget_100nM", "Potent Off-Target AUROC (Kd ≤ 100 nM) ↑"),
        ("auprc_offtarget_1uM", "Off-Target AUPRC (Kd ≤ 1 µM) ↑"),
    ]
    for p_label, rep in panels:
        tf = rep["scaffold_cv5_transfer_comparison"]
        m_morg = tf["morgan_2d_plus_proteinmpnn"]
        m_quad = tf["quadmet_vanilla_plus_proteinmpnn"]
        m_off = tf["off_trgt_mpnn_group_lifted"]
        m_zs = rep["zeroshot_5seed_ensemble"]
        meta_s = f"{rep['n_pairs']} ({rep['n_unique_murcko_scaffolds']} / {rep['n_unique_targets']})"
        for m_key, m_name in key_metrics:
            lines.append(
                f"| {p_label} | {meta_s} | {m_name} | `{m_morg[m_key]:.4f}` | `{m_quad[m_key]:.4f}` | **{m_off[m_key]:.4f}** | `{m_zs[m_key]:.4f}` |"
            )

    lines.extend(
        [
            "",
            "## 3. Layer-2 ProteinMPNN Pocket Sequence Validation",
            "",
            "| Panel | Mean Pocket AA Identity (MPNN vs Native) | Mean Pocket Biochemical Conservation |",
            "|---|---|---|",
        ]
    )
    for p_label, rep in panels:
        l2 = rep["layer2_pocket_sequence_validation"]
        lines.append(
            f"| {p_label} | `{l2['mean_proteinmpnn_seq_identity'] * 100:.2f}%` | `{l2['mean_proteinmpnn_biochem_similarity'] * 100:.2f}%` |"
        )

    if not df_per_target.empty:
        lines.extend(
            [
                "",
                "## 4. Top Validated Human Kinase & Off-Target Correlations (Per-Target Breakdown)",
                "",
                "| Gene | UniProt | Cluster | Kinase | Cpds | Active (≤1 µM) | Pearson r | Spearman ρ | AUROC (≤1 µM) | Zero-Shot AUROC | MPNN Seq Biochem Sim |",
                "|---|---|---|---|---|---|---|---|---|---|---|",
            ]
        )
        for row in df_per_target.head(25).itertuples(index=False):
            auc_str = f"{row.auroc_1uM:.4f}" if row.auroc_1uM is not None and np.isfinite(row.auroc_1uM) else "—"
            zs_auc = f"{row.zeroshot_auroc_1uM:.4f}" if row.zeroshot_auroc_1uM is not None and np.isfinite(row.zeroshot_auroc_1uM) else "—"
            lines.append(
                f"| `{row.gene_symbol}` | `{row.uniprot_id}` | `{row.leiden_cluster}` | {'Yes' if row.is_kinase else 'No'} | "
                f"{row.n_tested_compounds} | {row.n_active_1uM} | **{row.pearson_r:.4f}** | {row.spearman_r:.4f} | "
                f"{auc_str} | {zs_auc} | {row.proteinmpnn_biochem_similarity * 100:.1f}% |"
            )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    logger = get_logger("off_trgt_mpnn.bindingdb")
    install_global_excepthook(logger)

    parser = argparse.ArgumentParser(description="Curate and benchmark OffTarget-MPNN on BindingDB & Kinase Panels.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data_processed")
    parser.add_argument("--raw-bdb-dir", type=Path, default=REPO_ROOT / "data_processed" / "bindingdb_raw")
    parser.add_argument("--ckpt-dir", type=Path, default=REPO_ROOT / "checkpoints")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "predictions" / "bindingdb")
    parser.add_argument("--max-multifamily-pairs", type=int, default=2400)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    dev_info = resolve_device(args.device, enable_amp=False)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with logged_section(logger, f"BindingDB & Kinase Selectivity Off-Target Benchmark (seeds={args.seeds})"):
        df_multi, df_davis, bank, uniprot_to_pockets, provenance = curate_bindingdb_benchmarks(
            data_dir=args.data_dir,
            raw_bdb_dir=args.raw_bdb_dir,
            max_multifamily_pairs=args.max_multifamily_pairs,
            logger=logger,
        )

        df_bdb_kinase = df_multi[df_multi["is_kinase"]].reset_index(drop=True)

        unique_smiles = list(
            dict.fromkeys(df_multi["canonical_smiles"].tolist() + df_davis["canonical_smiles"].tolist())
        )
        smi_to_idx = {smi: idx for idx, smi in enumerate(unique_smiles)}
        morgan_256 = morgan_fp_array(unique_smiles, n_bits=256)

        cache_path = args.data_dir / "mol3d_cache_bindingdb.npz"
        mol_cache = Molecule3DCache(cache_npz_path=cache_path, num_confs=1)
        n_new = mol_cache.precompute_many(unique_smiles)
        if n_new > 0:
            mol_cache.save_npz(cache_path)
            logger.info("Cached %d new BindingDB/DAVIS 3D conformers -> %s", n_new, cache_path)

        avail_seeds = [s for s in args.seeds if (args.ckpt_dir / f"off_trgt_mpnn_best_seed{s}.pt").exists()]
        if not avail_seeds:
            raise FileNotFoundError(f"No off_trgt_mpnn_best_seed*.pt checkpoints found in {args.ckpt_dir}")

        per_seed_mats = []
        for s in avail_seeds:
            ckpt_p = args.ckpt_dir / f"off_trgt_mpnn_best_seed{s}.pt"
            van_p = args.ckpt_dir / f"quadmet_vanilla_best_seed{s}.pt"
            model = load_trained_offtarget_model(ckpt_p, dev_info.device)
            van_model = load_trained_vanilla_model(van_p, dev_info.device) if van_p.exists() else None
            mats = predict_panel_one_seed(model, van_model, unique_smiles, bank, mol_cache, dev_info.device)
            per_seed_mats.append(mats)
            logger.info("Scored %d unique BindingDB/Kinase molecules with seed %d checkpoint.", len(unique_smiles), s)

        scored_multi, rep_multi = score_dataframe_against_bank(
            df_multi, unique_smiles, smi_to_idx, morgan_256, per_seed_mats, bank, uniprot_to_pockets
        )
        scored_bdb_kin, rep_bdb_kin = score_dataframe_against_bank(
            df_bdb_kinase, unique_smiles, smi_to_idx, morgan_256, per_seed_mats, bank, uniprot_to_pockets
        )
        scored_davis, rep_davis = score_dataframe_against_bank(
            df_davis, unique_smiles, smi_to_idx, morgan_256, per_seed_mats, bank, uniprot_to_pockets
        )

        combined_targets_df = pd.concat([scored_multi, scored_davis], ignore_index=True)
        df_per_target = compute_per_target_breakdown(combined_targets_df, min_compounds=8)

        scored_multi.to_csv(args.out_dir / "bindingdb_multifamily_predictions.csv", index=False)
        scored_bdb_kin.to_csv(args.out_dir / "bindingdb_kinase_kd_predictions.csv", index=False)
        scored_davis.to_csv(args.out_dir / "bindingdb_davis_kinome_panel_predictions.csv", index=False)
        df_per_target.to_csv(args.out_dir / "bindingdb_per_target_correlations.csv", index=False)

        with open(args.out_dir / "bindingdb_data_provenance.json", "w", encoding="utf-8") as fh:
            json.dump(provenance, fh, indent=2)

        full_report = {
            "evaluated_seeds": avail_seeds,
            "bindingdb_multifamily_cl1_cl10": rep_multi,
            "bindingdb_human_kinases": rep_bdb_kin,
            "bindingdb_davis_kinome_selectivity_panel": rep_davis,
            "provenance": provenance,
        }
        with open(args.out_dir / "bindingdb_benchmark_report.json", "w", encoding="utf-8") as fh:
            json.dump(full_report, fh, indent=2)

        write_bindingdb_markdown(
            rep_multifamily=rep_multi,
            rep_kinase_bdb=rep_bdb_kin,
            rep_davis_kinome=rep_davis,
            df_per_target=df_per_target,
            provenance=provenance,
            out_md=args.out_dir / "BINDINGDB_OFFTARGET_VALIDATION.md",
        )
        logger.info("Saved BindingDB off-target validation artifacts -> %s", args.out_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
