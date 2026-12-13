#!/usr/bin/env python3
"""SMILES-Only Off-Target Pocket Sequence, Affinity & 22-Endpoint ADMET Predictor CLI.

Example:
    python scripts/05_predict_smiles.py \
        --smiles "Nc1cc(Cl)c(S(N)(=O)=O)cc1S(N)(=O)=O" \
        --top-k 5 \
        --out-json outputs/prediction.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from off_trgt_mpnn.inference import OffTargetPredictor, PocketReferenceBank  # noqa: E402
from off_trgt_mpnn.logging_utils import get_logger, install_global_excepthook, logged_section  # noqa: E402
from off_trgt_mpnn.model import OffTargetMPNN, OffTargetModelConfig  # noqa: E402
from off_trgt_mpnn.protein_mpnn_wrapper import VanillaProteinMPNNWrapper  # noqa: E402


def format_characterization_report(char_dict: dict) -> str:
    lines = [
        "=" * 88,
        f"COMPOUND CHARACTERIZATION | SMILES: {char_dict['smiles']}",
        f"Canonical SMILES : {char_dict['canonical_smiles']}",
        f"InChIKey         : {char_dict['inchikey']}",
        f"Semantic Pocket  : {char_dict['predicted_semantic_pocket_code']} (z1=Leiden Cluster, z2..z4=RQ-MPNN)",
        f"De Novo MPNN Seq : {char_dict['denovo_proteinmpnn_pocket_motif']}",
        "-" * 88,
        "TOP PREDICTED OFF-TARGET INTERACTION PARTNERS (ProteinMPNN Pocket Sequence + Affinity):",
    ]
    for hit in char_dict["top_off_targets"]:
        lines.extend(
            [
                f"  #{hit['rank']} [{hit['leiden_cluster']}] {hit['gene_symbol']} (UniProt: {hit['uniprot_id']} | Pfam: {hit['pfam']} | PDB: {hit['pdb_id']})",
                f"     Class      : {hit['leiden_description']}",
                f"     Affinity   : pAffinity = {hit['predicted_pAffinity']:.2f} (~Kd {hit['estimated_Kd_uM']:.3f} uM) | Bind Prob = {hit['binding_probability']:.3f}",
                f"     MPNN Seq   : {hit['proteinmpnn_pocket_sequence']}",
                f"     Native Seq : {hit['native_pocket_sequence']}",
            ]
        )
    lines.append("-" * 88)
    lines.append("PREDICTED TDC ADMET PROFILE (22 Endpoints):")
    for ep_name, info in char_dict["admet_predictions"].items():
        tag = "prob" if info["task_type"] == "binary" else "val "
        lines.append(f"  [{info['category']:12s}] {ep_name:32s}: {info['value']:10.4f} ({tag})")
    lines.append("=" * 88)
    return "\n".join(lines)


def main() -> int:
    logger = get_logger("off_trgt_mpnn.predict_smiles")
    install_global_excepthook(logger)

    parser = argparse.ArgumentParser(description="Predict Top-K off-target pocket sequences, affinities & ADMET from SMILES.")
    parser.add_argument("--smiles", type=str, nargs="*", default=None, help="One or more SMILES strings")
    parser.add_argument("--input-csv", type=Path, default=None, help="Optional CSV containing a 'smiles' or 'Drug' column")
    parser.add_argument("--checkpoint", type=Path, default=REPO_ROOT / "checkpoints" / "off_trgt_mpnn_best_seed1.pt")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data_processed")
    parser.add_argument("--top-k", type=int, default=5, help="Number of top off-target partners to predict (e.g. 3 to 10)")
    parser.add_argument("--device", type=str, default="auto", help="auto | cuda | mps | cpu")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    smiles_inputs: list[str] = []
    if args.smiles:
        smiles_inputs.extend(args.smiles)
    if args.input_csv:
        df = pd.read_csv(args.input_csv)
        col = "smiles" if "smiles" in df.columns else ("Drug" if "Drug" in df.columns else df.columns[0])
        smiles_inputs.extend(df[col].astype(str).tolist())
    if not smiles_inputs:
        # Default demonstration drug: Hydrochlorothiazide / CA2 & off-target sulfonamide
        smiles_inputs = ["Nc1cc(Cl)c(S(N)(=O)=O)cc1S(N)(=O)=O"]

    with logged_section(logger, f"Predict Off-Targets & ADMET for {len(smiles_inputs)} SMILES (top_k={args.top_k})"):
        if args.checkpoint.exists():
            predictor = OffTargetPredictor.from_checkpoint(
                ckpt_path=args.checkpoint,
                data_dir=args.data_dir,
                device=args.device,
            )
        else:
            logger.warning("Checkpoint %s not found; initializing directly from pretrained QuADMET + ProteinMPNN weights.", args.checkpoint)
            pmpnn = VanillaProteinMPNNWrapper()
            q_ckpt = REPO_ROOT / "weights" / "quadmetformer" / "single_conf" / "dipole_moment_e3fp_hl_gap_total_energy_lowdin.ckpt"
            model = OffTargetMPNN(
                cfg=OffTargetModelConfig(),
                quadmet_ckpt_path=q_ckpt,
                proteinmpnn_w_out=pmpnn.get_w_out_weights(),
            )
            bank = PocketReferenceBank.load(args.data_dir) if (args.data_dir / "plinder_pockets.npz").exists() else None
            predictor = OffTargetPredictor(model=model, pocket_bank=bank, device=args.device)

        characterizations = predictor.predict_smiles(smiles_inputs, top_k=args.top_k)
        payload = [c.to_dict() for c in characterizations]

        for item in payload:
            print(format_characterization_report(item))

        if args.out_json:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            with open(args.out_json, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2)
            logger.info("Saved JSON characterization report -> %s", args.out_json)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
