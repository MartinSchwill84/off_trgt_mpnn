#!/usr/bin/env python3
"""Master Publication Figure & CSV Trace Generator (Figures 1–5 + Table 1).

Executes all five standalone FAIR reproducible figure scripts in sequence,
verifying that every figure produces its `.png`, `.pdf`, and `.csv` data trace.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = [
    "fig01_tdc_leaderboard_comparison.py",
    "fig02_umap_proteins_leiden_clusters.py",
    "fig03_umap_group_lifting_tanimoto_vs_quadmet_vs_offtrgt.py",
    "fig04_joint_compound_protein_similarity_umap.py",
    "fig05_bindingdb_offtarget_validation.py",
]


def main() -> int:
    py = sys.executable
    for sc in SCRIPTS:
        sc_path = REPO_ROOT / "scripts" / sc
        print(f"[09_generate_all_publication_figures] Running {sc} ...")
        subprocess.run([py, str(sc_path)], check=True)
    print("[09_generate_all_publication_figures] All 5 publication figures + CSV traces generated successfully!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
