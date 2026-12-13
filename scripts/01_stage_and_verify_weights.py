#!/usr/bin/env python3
"""Stage and cryptographically verify Vanilla ProteinMPNN and QuADMET-Former weights.

Copies the required pretrained checkpoints from the workspace upstream folders into
``off_trgt_mpnn/weights/`` (so the repo is 100% self-contained for transfer to NVIDIA GB10)
and writes/verifies ``weights/SHA256SUMS``.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from off_trgt_mpnn.logging_utils import get_logger, install_global_excepthook, logged_section  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stage_weights(workspace_root: Path, weights_dir: Path, verify_only: bool = False) -> dict[str, str]:
    logger = get_logger("off_trgt_mpnn.stage_weights")
    weights_dir.mkdir(parents=True, exist_ok=True)
    sha_file = weights_dir / "SHA256SUMS"

    if verify_only:
        if not sha_file.exists():
            raise FileNotFoundError(f"Missing {sha_file}; run without --verify-only first.")
        verified = {}
        with open(sha_file, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                expected, rel = line.split(None, 1)
                rel = rel.lstrip("*")
                target = weights_dir / rel
                if not target.exists():
                    raise FileNotFoundError(f"Weight file missing: {target}")
                actual = sha256_file(target)
                if actual != expected:
                    raise ValueError(f"SHA256 mismatch for {rel}: expected {expected}, got {actual}")
                verified[rel] = actual
                logger.info("VERIFIED SHA256: %s (%s...)", rel, actual[:12])
        return verified

    # Upstream checkpoint locations in workspace
    pmpnn_root = workspace_root / "algo_Protein_MPNN_Baker_protein_mpnn" / "proteinmpnn-encoder" / "weights"
    if not pmpnn_root.exists():
        pmpnn_root = workspace_root / "algo_Protein_MPNN_Baker_protein_mpnn" / "ProteinMPNN"

    quadmet_root = workspace_root / "algo_quadmetformer" / "quadmetformer_weights"

    files_to_stage = [
        (
            pmpnn_root / "vanilla_model_weights" / "v_48_020.pt",
            weights_dir / "proteinmpnn" / "vanilla_model_weights" / "v_48_020.pt",
        ),
        (
            pmpnn_root / "vanilla_model_weights" / "v_48_002.pt",
            weights_dir / "proteinmpnn" / "vanilla_model_weights" / "v_48_002.pt",
        ),
        (
            quadmet_root / "single_conf" / "dipole_moment_e3fp_hl_gap_total_energy_lowdin.ckpt",
            weights_dir / "quadmetformer" / "single_conf" / "dipole_moment_e3fp_hl_gap_total_energy_lowdin.ckpt",
        ),
        (
            quadmet_root / "multi_conf" / "dipole_moment_e3fp_hl_gap_total_energy_lowdin.ckpt",
            weights_dir / "quadmetformer" / "multi_conf" / "dipole_moment_e3fp_hl_gap_total_energy_lowdin.ckpt",
        ),
    ]

    checksums: dict[str, str] = {}
    for src, dst in files_to_stage:
        if not src.exists():
            if dst.exists():
                logger.warning("Upstream %s not present; keeping already-staged %s", src, dst)
            else:
                raise FileNotFoundError(f"Required pretrained checkpoint not found: {src}")
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists() or dst.stat().st_size != src.stat().st_size:
                shutil.copy2(src, dst)
                logger.info("Staged %s -> %s (%.2f MB)", src.name, dst.relative_to(REPO_ROOT), dst.stat().st_size / 1e6)
            else:
                logger.info("Already staged %s (%.2f MB)", dst.relative_to(REPO_ROOT), dst.stat().st_size / 1e6)

        rel = dst.relative_to(weights_dir).as_posix()
        checksums[rel] = sha256_file(dst)

    with open(sha_file, "w", encoding="utf-8") as fh:
        for rel, digest in sorted(checksums.items()):
            fh.write(f"{digest}  {rel}\n")

    logger.info("Wrote %d SHA-256 entries to %s", len(checksums), sha_file)
    return checksums


def main() -> int:
    logger = get_logger("off_trgt_mpnn.stage_weights")
    install_global_excepthook(logger)

    parser = argparse.ArgumentParser(description="Stage and verify ProteinMPNN & QuADMET-Former checkpoints.")
    parser.add_argument("--workspace-root", type=Path, default=REPO_ROOT.parent)
    parser.add_argument("--weights-dir", type=Path, default=REPO_ROOT / "weights")
    parser.add_argument("--verify-only", action="store_true", help="Only verify existing weights against SHA256SUMS")
    args = parser.parse_args()

    with logged_section(logger, "Stage & Verify Pretrained Checkpoints"):
        stage_weights(args.workspace_root, args.weights_dir, verify_only=args.verify_only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
