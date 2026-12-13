#!/usr/bin/env python3
"""Download trained OffTarget-MPNN checkpoints & 1,200-pocket reference bank from Hugging Face Hub."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil

from huggingface_hub import hf_hub_download

REPO_ROOT = Path(__file__).resolve().parents[1]

POCKET_BANK_FILES = [
    "plinder_pockets.npz",
    "plinder_pockets_meta.jsonl",
    "leiden_clusters.json",
    "plinder_prototype_bank.npz",
    "rq_pocket_codebook.npz",
    "leakage_audit_report.json",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch OffTarget-MPNN weights from Hugging Face Hub.")
    parser.add_argument("--repo-id", type=str, default="mschwill/off-trgt-mpnn-v0.1-beta", help="Hugging Face model repo ID")
    parser.add_argument("--revision", type=str, default="main", help="Git tag or branch on Hugging Face (e.g. v0.1.0-beta)")
    parser.add_argument("--all-seeds", action="store_true", help="Download all 5 TDC seeds (+ vanilla baseline) instead of seed 1 only")
    args = parser.parse_args()

    ckpt_dir = REPO_ROOT / "checkpoints"
    data_dir = REPO_ROOT / "data_processed"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    seeds = [1, 2, 3, 4, 5] if args.all_seeds else [1]
    for s in seeds:
        fn = f"off_trgt_mpnn_best_seed{s}.pt"
        cached = hf_hub_download(repo_id=args.repo_id, filename=fn, revision=args.revision)
        shutil.copy2(cached, ckpt_dir / fn)
        print(f"[HF] Downloaded {fn} -> {ckpt_dir / fn}")
        if args.all_seeds:
            vfn = f"quadmet_vanilla_best_seed{s}.pt"
            vcached = hf_hub_download(repo_id=args.repo_id, filename=vfn, revision=args.revision)
            shutil.copy2(vcached, ckpt_dir / vfn)
            print(f"[HF] Downloaded {vfn} -> {ckpt_dir / vfn}")

    for pfn in POCKET_BANK_FILES:
        cached = hf_hub_download(repo_id=args.repo_id, filename=f"pocket_reference_bank/{pfn}", revision=args.revision)
        shutil.copy2(cached, data_dir / pfn)
        print(f"[HF] Downloaded pocket_reference_bank/{pfn} -> {data_dir / pfn}")

    print("[HF] Ready! Launch the studio with: python scripts/10_serve_local_web.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
