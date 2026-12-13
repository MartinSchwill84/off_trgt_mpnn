"""SMILES -> 3D Conformer(s), SE(3)-Chiral Atom Features, Global Fingerprints, and Scaffolds.

Implements the chemical representation requirements from ``DESIGN_QuADMET_GPT_MLP.md``
and ``Desing01_GPT_MLP.md``:
  1. Explicit-hydrogen 3D conformer generation via RDKit ETKDGv3 + MMFF94 (with
     UFF and deterministic fallback so no valid SMILES ever crashes).
  2. Per-atom 32-dim SE(3)-chiral & pharmacophore feature vector combining CIP
     stereochemistry (R/S), 3D signed tetrahedral chiral volume (invariant under
     SO(3) rotations & translations, negated under mirror reflections), formal
     charge, hybridization, aromaticity, HBD/HBA, ring sizes, Gasteiger charge,
     and polar vs non-polar hydrogen flags.
  3. Global 1211-dim molecular descriptor combining 1024-dim count-based Chiral
     Morgan FP (ECFP4), 167-dim MACCS keys, and 20 standardized 2D descriptors.
  4. Bemis-Murcko scaffold extraction and InChIKey computation for strict
     TDC ADMET anti-leakage auditing.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Crippen, Descriptors, Lipinski, MACCSkeys, QED, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

from .logging_utils import get_logger

RDLogger.DisableLog("rdApp.*")

ATOM_CHEM_DIM = 32
MORGAN_DIM = 1024
MACCS_DIM = 167
PHYSCHEM_DIM = 20
GLOBAL_FP_DIM = MORGAN_DIM + MACCS_DIM + PHYSCHEM_DIM  # 1211


@dataclass
class MoleculeGraph3D:
    """3D explicit-hydrogen molecular graph ready for QuADMET-Former + Prefix-GPT."""

    smiles: str
    canonical_smiles: str
    inchikey: str
    z: np.ndarray               # [N_atoms] int64 atomic numbers (with explicit H)
    pos: np.ndarray             # [N_atoms, 3] float32 3D coordinates (Å)
    atom_chem: np.ndarray       # [N_atoms, 32] float32 SE(3)-chiral & pharmacophore features
    keep_token_mask: np.ndarray # [N_atoms] bool (True for heavy atoms + polar N-H/O-H/S-H)
    global_fp: np.ndarray       # [1211] float32 (Chiral count Morgan + MACCS + 20 physchem)
    extra_confs: list[np.ndarray] | None = None  # Optional additional [N_atoms, 3] conformers


def _parse_mol_tolerant(smiles: str) -> Chem.Mol | None:
    """Parse SMILES with standard RDKit sanitization, falling back to relaxed valence for AqSolDB zwitterions."""
    if not smiles or not isinstance(smiles, str):
        return None
    cleaned = smiles.strip()
    if "*" in cleaned:
        cleaned = cleaned.replace("*", "[H]")
    mol = Chem.MolFromSmiles(cleaned)
    if mol is None and "*" in smiles:
        mol = Chem.MolFromSmiles(smiles.replace("*", ""))
    if mol is None and "[NH+2]([O-])[CH-]" in cleaned:
        mol = Chem.MolFromSmiles(cleaned.replace("[NH+2]([O-])[CH-]", "[NH+]([O-])C"))
    if mol is None:
        # Handle hypervalent N-oxide / zwitterion representations (e.g. AqSolDB '[NH+2]([O-])[CH-]')
        mol_ns = Chem.MolFromSmiles(cleaned, sanitize=False)
        if mol_ns is not None and mol_ns.GetNumAtoms() > 0:
            try:
                mol_ns.UpdatePropertyCache(strict=False)
                Chem.SanitizeMol(
                    mol_ns,
                    Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES,
                )
                Chem.FastFindRings(mol_ns)
                mol_ns.UpdatePropertyCache(strict=False)
                mol = mol_ns
            except Exception:
                mol = None
    return mol


def canonicalize_with_inchikey(smiles: str) -> tuple[str | None, str | None, str | None]:
    """Return (canonical_smiles, inchikey, connectivity_block_14) or (None, None, None)."""
    mol = _parse_mol_tolerant(smiles)
    if mol is None:
        return None, None, None
    try:
        can = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        ik = Chem.MolToInchiKey(mol)
        ik14 = ik[:14] if ik and len(ik) >= 14 else ik
        return can, ik, ik14
    except Exception:
        can = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        return can, None, None


def compute_murcko_scaffold(smiles: str) -> str:
    """Compute canonical Bemis-Murcko scaffold SMILES (empty string for acyclic molecules)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles
    try:
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        return scaf or ""
    except Exception:
        return ""


def _signed_tetrahedral_volumes(mol: Chem.Mol, pos: np.ndarray) -> np.ndarray:
    """Compute strictly SO(3)-invariant, reflection-antisymmetric signed volumes per atom.

    For any atom with >=3 neighbors (ordered deterministically by CIP rank, then
    atomic number, then atom index), computes det([v1, v2, v3]) / (||v1|| ||v2|| ||v3|| + eps).
    """
    n = mol.GetNumAtoms()
    vols = np.zeros(n, dtype=np.float32)
    try:
        ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=True))
    except Exception:
        ranks = list(range(n))

    for i in range(n):
        atom = mol.GetAtomWithIdx(i)
        nbrs = [nb.GetIdx() for nb in atom.GetNeighbors()]
        if len(nbrs) < 3:
            continue
        nbrs_sorted = sorted(nbrs, key=lambda idx: (ranks[idx], mol.GetAtomWithIdx(idx).GetAtomicNum(), idx))
        v1 = pos[nbrs_sorted[0]] - pos[i]
        v2 = pos[nbrs_sorted[1]] - pos[i]
        v3 = pos[nbrs_sorted[2]] - pos[i]
        denom = (np.linalg.norm(v1) * np.linalg.norm(v2) * np.linalg.norm(v3)) + 1e-6
        det = float(np.dot(v1, np.cross(v2, v3)))
        vols[i] = float(np.clip(det / denom, -1.0, 1.0))
    return vols


def _extract_atom_chem_features(mol: Chem.Mol, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build [N, 32] per-atom SE(3)-chiral chemical features and [N] keep_token_mask."""
    try:
        Chem.AssignStereochemistry(mol, force=True, cleanIt=True)
    except Exception:
        pass
    try:
        AllChem.ComputeGasteigerCharges(mol)
    except Exception:
        pass

    signed_vols = _signed_tetrahedral_volumes(mol, pos)
    n = mol.GetNumAtoms()
    feats = np.zeros((n, ATOM_CHEM_DIM), dtype=np.float32)
    keep_mask = np.ones(n, dtype=bool)

    hyb_types = [
        Chem.rdchem.HybridizationType.S,
        Chem.rdchem.HybridizationType.SP,
        Chem.rdchem.HybridizationType.SP2,
        Chem.rdchem.HybridizationType.SP3,
        Chem.rdchem.HybridizationType.SP3D,
    ]
    polar_heavy = {7, 8, 15, 16}  # N, O, P, S
    acceptor_nums = {7, 8, 9, 16}  # N, O, F, S
    ring_info = mol.GetRingInfo()

    for i, atom in enumerate(mol.GetAtoms()):
        z = atom.GetAtomicNum()
        cip = atom.GetProp("_CIPCode") if atom.HasProp("_CIPCode") else ""
        if cip == "R":
            feats[i, 0] = 1.0
        elif cip == "S":
            feats[i, 1] = 1.0
        else:
            feats[i, 2] = 1.0

        feats[i, 3] = signed_vols[i]
        feats[i, 4] = float(np.clip(atom.GetFormalCharge() / 3.0, -1.5, 1.5))

        hyb = atom.GetHybridization()
        if hyb in hyb_types:
            feats[i, 5 + hyb_types.index(hyb)] = 1.0
        else:
            feats[i, 10] = 1.0

        feats[i, 11] = 1.0 if atom.GetIsAromatic() else 0.0
        in_ring = atom.IsInRing()
        feats[i, 12] = 1.0 if in_ring else 0.0
        if in_ring:
            for r_idx, r_size in enumerate((3, 4, 5, 6)):
                if ring_info.IsAtomInRingOfSize(i, r_size):
                    feats[i, 13 + r_idx] = 1.0
            if any(ring_info.IsAtomInRingOfSize(i, rs) for rs in (7, 8, 9, 10)):
                feats[i, 17] = 1.0

        nbrs = atom.GetNeighbors()
        has_attached_h = any(nb.GetAtomicNum() == 1 for nb in nbrs)
        is_polar_h = z == 1 and any(nb.GetAtomicNum() in polar_heavy for nb in nbrs)
        is_nonpolar_h = z == 1 and not is_polar_h

        is_hbd = (z in polar_heavy and has_attached_h) or is_polar_h
        is_hba = (z in acceptor_nums) and (atom.GetFormalCharge() <= 0)
        feats[i, 18] = 1.0 if is_hbd else 0.0
        feats[i, 19] = 1.0 if is_hba else 0.0
        feats[i, 20] = 1.0 if is_polar_h else 0.0
        feats[i, 21] = 1.0 if is_nonpolar_h else 0.0

        deg = atom.GetDegree()
        if 1 <= deg <= 4:
            feats[i, 22 + (deg - 1)] = 1.0
        elif deg >= 5:
            feats[i, 26] = 1.0
        else:
            feats[i, 27] = 1.0

        feats[i, 28] = float(atom.GetMass() / 100.0)
        g_charge = 0.0
        if atom.HasProp("_GasteigerCharge"):
            try:
                val = float(atom.GetProp("_GasteigerCharge"))
                if np.isfinite(val):
                    g_charge = float(np.clip(val, -1.0, 1.0))
            except Exception:
                g_charge = 0.0
        feats[i, 29] = g_charge
        feats[i, 30] = float(atom.GetNumRadicalElectrons())
        feats[i, 31] = 1.0 if z > 1 else 0.0

        # Keep all heavy atoms + polar hydrogens for GPT tokens (drop non-polar C-H after 3D GNN)
        if is_nonpolar_h:
            keep_mask[i] = False

    if not keep_mask.any():
        keep_mask[:] = True
    return feats, keep_mask


def compute_global_descriptors(mol_no_h: Chem.Mol) -> np.ndarray:
    """Compute 1211-dim global topological + physicochemical feature vector."""
    out = np.zeros(GLOBAL_FP_DIM, dtype=np.float32)

    # 1. Count-based chiral Morgan fingerprint (1024 dims, log1p scaled)
    try:
        from rdkit.Chem import rdFingerprintGenerator
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=MORGAN_DIM, includeChirality=True)
        cfp = gen.GetCountFingerprintAsNumPy(mol_no_h)
        out[:MORGAN_DIM] = np.log1p(cfp.astype(np.float32))
    except Exception:
        try:
            Chem.FastFindRings(mol_no_h)
            fp = rdMolDescriptors.GetHashedMorganFingerprint(mol_no_h, 2, nBits=MORGAN_DIM, useChirality=True)
            for idx, count in fp.GetNonzeroElements().items():
                if 0 <= idx < MORGAN_DIM:
                    out[idx] = float(np.log1p(count))
        except Exception:
            pass

    # 2. MACCS structural keys (167 dims)
    try:
        maccs = MACCSkeys.GenMACCSKeys(mol_no_h)
        arr = np.zeros(MACCS_DIM, dtype=np.float32)
        for bit in maccs.GetOnBits():
            if 0 <= bit < MACCS_DIM:
                arr[bit] = 1.0
        out[MORGAN_DIM : MORGAN_DIM + MACCS_DIM] = arr
    except Exception:
        pass

    # 3. 20 standardized 2D physicochemical descriptors
    offset = MORGAN_DIM + MACCS_DIM
    try:
        desc = [
            Descriptors.MolWt(mol_no_h) / 500.0,
            Crippen.MolLogP(mol_no_h) / 5.0,
            rdMolDescriptors.CalcTPSA(mol_no_h) / 150.0,
            Lipinski.NumHDonors(mol_no_h) / 5.0,
            Lipinski.NumHAcceptors(mol_no_h) / 10.0,
            Lipinski.NumRotatableBonds(mol_no_h) / 10.0,
            rdMolDescriptors.CalcNumRings(mol_no_h) / 5.0,
            rdMolDescriptors.CalcNumAromaticRings(mol_no_h) / 4.0,
            rdMolDescriptors.CalcFractionCSP3(mol_no_h),
            QED.qed(mol_no_h),
            Descriptors.BertzCT(mol_no_h) / 1000.0,
            Crippen.MolMR(mol_no_h) / 130.0,
            mol_no_h.GetNumHeavyAtoms() / 40.0,
            Chem.GetFormalCharge(mol_no_h) / 3.0,
            rdMolDescriptors.CalcLabuteASA(mol_no_h) / 200.0,
            Descriptors.BalabanJ(mol_no_h) / 4.0,
            Descriptors.HallKierAlpha(mol_no_h) / 5.0,
            rdMolDescriptors.CalcNumHeteroatoms(mol_no_h) / 10.0,
            rdMolDescriptors.CalcNumAliphaticRings(mol_no_h) / 4.0,
            rdMolDescriptors.CalcNumSaturatedRings(mol_no_h) / 4.0,
        ]
        desc_arr = np.nan_to_num(np.asarray(desc, dtype=np.float32), nan=0.0, posinf=5.0, neginf=-5.0)
        out[offset : offset + PHYSCHEM_DIM] = np.clip(desc_arr, -10.0, 10.0)
    except Exception:
        pass

    return out


def _embed_3d_conformers(mol_h: Chem.Mol, num_confs: int = 1, seed: int = 42) -> list[np.ndarray]:
    """Generate 1..K low-energy 3D conformers with ETKDGv3 + MMFF94 (macrocycle-safe & fast)."""
    n_atoms = mol_h.GetNumAtoms()
    params = AllChem.ETKDGv3()
    params.randomSeed = max(1, int(seed))
    params.numThreads = 1

    cids: list[int] = []
    try:
        # Macrocycles / large peptides (>75 atoms) embed 50x faster with useRandomCoords=True
        if n_atoms > 75:
            params.useRandomCoords = True
            params.maxIterations = 120
            cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=max(1, num_confs), params=params))
        else:
            params.useRandomCoords = False
            params.maxIterations = 150
            cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=max(1, num_confs), params=params))
            if not cids:
                params.useRandomCoords = True
                params.maxIterations = 250
                cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=max(1, num_confs), params=params))
    except Exception:
        cids = []

    if cids:
        # Run fast force-field relaxation on standard small molecules; skip slow O(N^2) FF on huge peptides (>95 atoms)
        if n_atoms <= 95:
            try:
                if AllChem.MMFFHasAllMoleculeParams(mol_h):
                    AllChem.MMFFOptimizeMoleculeConfs(mol_h, numThreads=1, maxIters=100)
                else:
                    AllChem.UFFOptimizeMoleculeConfs(mol_h, numThreads=1, maxIters=100)
            except Exception:
                pass
        coords = []
        for cid in cids:
            pos = np.asarray(mol_h.GetConformer(cid).GetPositions(), dtype=np.float32)
            pos = pos - pos.mean(axis=0, keepdims=True)
            coords.append(pos)
        return coords

    # Deterministic fallback: 2D depiction + small deterministic z-jitter so graph never drops
    rng = np.random.default_rng(seed)
    try:
        AllChem.Compute2DCoords(mol_h)
        pos2d = np.asarray(mol_h.GetConformer().GetPositions(), dtype=np.float32)
    except Exception:
        angles = np.linspace(0.0, 2.0 * np.pi, num=max(1, n_atoms), endpoint=False, dtype=np.float32)
        rad = max(1.5, n_atoms * 0.24)
        pos2d = np.stack([rad * np.cos(angles), rad * np.sin(angles), np.zeros_like(angles)], axis=-1)
    pos2d[:, 2] = rng.normal(0.0, 0.25, size=pos2d.shape[0]).astype(np.float32)
    pos2d = pos2d - pos2d.mean(axis=0, keepdims=True)
    return [pos2d]


def smiles_to_3d_graph(
    smiles: str,
    num_confs: int = 1,
    seed: int = 42,
    max_atoms: int = 160,
) -> MoleculeGraph3D:
    """Convert a SMILES string into an explicit-H 3D graph + chiral features + global descriptors."""
    logger = get_logger("off_trgt_mpnn.chem_featurizer")
    can, ik, _ = canonicalize_with_inchikey(smiles)
    if can is None:
        raise ValueError(f"Invalid SMILES cannot be parsed by RDKit: {smiles!r}")

    mol_no_h = _parse_mol_tolerant(can) or _parse_mol_tolerant(smiles)
    if mol_no_h is None:
        raise ValueError(f"Canonical SMILES failed re-parse: {can!r}")

    # Keep largest fragment if disconnected salt/counterion mixture exceeds size or has ions
    if "." in can and mol_no_h.GetNumHeavyAtoms() > 6:
        try:
            frags = Chem.GetMolFrags(mol_no_h, asMols=True, sanitizeFrags=True)
        except Exception:
            frags = Chem.GetMolFrags(mol_no_h, asMols=True, sanitizeFrags=False)
        if frags:
            mol_no_h = max(frags, key=lambda m: m.GetNumHeavyAtoms())
            mol_no_h.UpdatePropertyCache(strict=False)
            Chem.FastFindRings(mol_no_h)
            can = Chem.MolToSmiles(mol_no_h, canonical=True, isomericSmiles=True)

    global_fp = compute_global_descriptors(mol_no_h)
    try:
        mol_h = Chem.AddHs(mol_no_h)
    except Exception:
        mol_h = mol_no_h

    # Cap pathological macrocycles/polymers gracefully by stripping explicit H if > max_atoms
    if mol_h.GetNumAtoms() > max_atoms:
        logger.warning(
            "Molecule %s has %d all-atom nodes (> %d); using polar-H/heavy graph to bound memory.",
            can[:48],
            mol_h.GetNumAtoms(),
            max_atoms,
        )
        mol_h = mol_no_h

    confs = _embed_3d_conformers(mol_h, num_confs=num_confs, seed=seed)
    pos0 = confs[0]
    z = np.asarray([min(atom.GetAtomicNum(), 99) for atom in mol_h.GetAtoms()], dtype=np.int64)
    atom_chem, keep_mask = _extract_atom_chem_features(mol_h, pos0)

    return MoleculeGraph3D(
        smiles=smiles,
        canonical_smiles=can,
        inchikey=ik or "",
        z=z,
        pos=pos0,
        atom_chem=atom_chem,
        keep_token_mask=keep_mask,
        global_fp=global_fp,
        extra_confs=confs[1:] if len(confs) > 1 else None,
    )


def scaffold_train_valid_indices(
    smiles_list: Sequence[str],
    valid_frac: float = 0.125,
    seed: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic seed-shuffled Bemis-Murcko scaffold split (matching TDC 70/10/20 ratio).

    In TDC ADMET Group, ``train_val`` is 80% of the full dataset and ``test`` is 20%.
    Splitting ``train_val`` with ``valid_frac=0.125`` yields 70% train / 10% valid / 20% test.
    """
    scaf_to_indices: dict[str, list[int]] = {}
    for idx, smi in enumerate(smiles_list):
        scaf = compute_murcko_scaffold(smi)
        scaf_to_indices.setdefault(scaf, []).append(idx)

    n_total = len(smiles_list)
    n_valid_target = max(1, int(round(n_total * valid_frac)))

    rng = np.random.RandomState(seed)
    groups = list(scaf_to_indices.values())
    # Shuffle scaffold groups with the given seed (standard randomized scaffold split across seeds 1..5)
    order = rng.permutation(len(groups))

    train_idx: list[int] = []
    valid_idx: list[int] = []
    for g_i in order:
        grp = groups[int(g_i)]
        if len(valid_idx) + len(grp) <= n_valid_target or (len(valid_idx) == 0 and len(grp) < n_total):
            valid_idx.extend(grp)
        else:
            train_idx.extend(grp)

    if not train_idx and len(valid_idx) > 1:
        mid = max(1, len(valid_idx) - n_valid_target)
        train_idx = valid_idx[:mid]
        valid_idx = valid_idx[mid:]

    return np.asarray(sorted(train_idx), dtype=np.int64), np.asarray(sorted(valid_idx), dtype=np.int64)
