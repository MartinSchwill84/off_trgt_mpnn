#!/usr/bin/env python3
"""Build Separate FAIR GitHub/Zenodo & Standalone Researcher HTML Studio Release Packages.

Creates two clean, self-contained, SHA-256 verified distribution packages under
`../release_packages/` (or `--out-root`):

  1. `off_trgt_mpnn_tdc_github_zenodo/` (+ `.tar.gz` & `.sha256`):
       Full TDC-Leaderboard-compliant reproducible research archive for GitHub & Zenodo:
       - All source code (`src/off_trgt_mpnn`), pipeline & figure scripts (`scripts/`), `tests/`
       - `LICENSE` (MIT), `THIRD_PARTY_NOTICES.md`, `CITATION.cff`, `.zenodo.json`
       - `docs/` (`methods.md` for ChemRxiv, `TRAINING_AND_DECISION_LOG.md`, `ARCHITECTURE_AND_THEORY.md`,
         `TDC_LEADERBOARD_SUBMISSION.md`, `GB10_CUDA_TRAINING_GUIDE.md`)
       - `data_processed/leakage_audit_report.json` + pocket reference bank (`plinder_pockets.npz`,
         `plinder_pockets_meta.jsonl`, `leiden_clusters.json`, `plinder_prototype_bank.npz`, `rq_pocket_codebook.npz`)
       - Official 5-seed TDC Leaderboard audit predictions (`predictions/off_trgt_mpnn/seed_{1..5}/`,
         `predictions/quadmet_vanilla/seed_{1..5}/`, `TDC_BENCHMARK_COMPARISON.md`, `tdc_leaderboard_report.json`)
       - Pillar-2 BindingDB & Human Kinase Panel validation CSVs & report (`predictions/bindingdb/`)
       - All 5 publication figures + reproducible `.csv` data traces (`figures/`)
       - Trained GB10 production checkpoints + 5-seed training histories (`checkpoints/`)

  2. `off_trgt_mpnn_local_studio/` (+ `.tar.gz` & `.sha256`):
       Lightweight, turnkey **Standalone Local Researcher Repository** for macOS (Apple Silicon MPS / CPU)
       and Linux/Windows (NVIDIA CUDA / CPU):
       - Paste any SMILES in the browser (`http://127.0.0.1:8765`) or CLI to obtain Top-K 3D off-target
         ProteinMPNN pocket sequences, affinities (`pAffinity` & `Kd`), Leiden functional profile, and
         all 22 TDC ADMET predictions.
       - Includes `./run_studio.sh` 1-command launcher, `web/off_trgt_mpnn_app.html`, `serve_studio.py`,
         `predict_smiles.py`, `src/off_trgt_mpnn/`, trained production checkpoint, 1,200-pocket 3D
         reference bank, `SHA256SUMS`, `LICENSE`, `CITATION.cff`, and `.zenodo.json`.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import tarfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_clean_tree(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    shutil.copytree(
        src,
        dst,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store", ".pytest_cache", "mol3d_cache_*.npz", "bindingdb_raw", "pytdc_raw"),
    )


def make_tar_gz_with_sha256(folder: Path) -> tuple[Path, Path]:
    tar_path = folder.parent / f"{folder.name}.tar.gz"
    if tar_path.exists():
        tar_path.unlink()
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(folder, arcname=folder.name)
    digest = sha256_file(tar_path)
    sha_path = Path(f"{tar_path}.sha256")
    sha_path.write_text(f"{digest}  {tar_path.name}\n", encoding="utf-8")
    return tar_path, sha_path


def build_local_studio_package(studio_dir: Path) -> None:
    if studio_dir.exists():
        shutil.rmtree(studio_dir)
    studio_dir.mkdir(parents=True, exist_ok=True)

    # Core inference library & HTML web app
    copy_clean_tree(REPO_ROOT / "src", studio_dir / "src")
    copy_clean_tree(REPO_ROOT / "web", studio_dir / "web")

    for fname in ("LICENSE", "THIRD_PARTY_NOTICES.md", "CITATION.cff", ".zenodo.json", "pyproject.toml"):
        src_f = REPO_ROOT / fname
        if src_f.exists():
            shutil.copy2(src_f, studio_dir / fname)

    # Standalone scripts inside scripts/ + thin top-level launchers so REPO_ROOT resolves identically
    (studio_dir / "scripts").mkdir(exist_ok=True)
    for sc_name in ("05_predict_smiles.py", "10_serve_local_web.py"):
        shutil.copy2(REPO_ROOT / "scripts" / sc_name, studio_dir / "scripts" / sc_name)

    (studio_dir / "serve_studio.py").write_text(
        '#!/usr/bin/env python3\nimport runpy\nfrom pathlib import Path\n'
        'runpy.run_path(str(Path(__file__).resolve().parent / "scripts" / "10_serve_local_web.py"), run_name="__main__")\n',
        encoding="utf-8",
    )
    (studio_dir / "predict_smiles.py").write_text(
        '#!/usr/bin/env python3\nimport runpy\nfrom pathlib import Path\n'
        'runpy.run_path(str(Path(__file__).resolve().parent / "scripts" / "05_predict_smiles.py"), run_name="__main__")\n',
        encoding="utf-8",
    )

    # Pocket reference bank (only 4.5 MB!)
    dp_dst = studio_dir / "data_processed"
    dp_dst.mkdir(parents=True, exist_ok=True)
    for dp_file in (
        "plinder_pockets.npz",
        "plinder_pockets_meta.jsonl",
        "leiden_clusters.json",
        "plinder_prototype_bank.npz",
        "rq_pocket_codebook.npz",
        "leakage_audit_report.json",
    ):
        src_dp = REPO_ROOT / "data_processed" / dp_file
        if src_dp.exists():
            shutil.copy2(src_dp, dp_dst / dp_file)

    # Trained production model checkpoint (seed 1 best GB10 checkpoint)
    ckpt_dst = studio_dir / "checkpoints"
    ckpt_dst.mkdir(parents=True, exist_ok=True)
    best_s1 = REPO_ROOT / "checkpoints" / "off_trgt_mpnn_best_seed1.pt"
    if best_s1.exists():
        shutil.copy2(best_s1, ckpt_dst / "off_trgt_mpnn_best_seed1.pt")
    sum_f = REPO_ROOT / "checkpoints" / "off_trgt_mpnn_training_summary.json"
    if sum_f.exists():
        shutil.copy2(sum_f, ckpt_dst / "off_trgt_mpnn_training_summary.json")

    # 1-click launcher script for macOS (Apple Silicon MPS / CPU) & Linux (NVIDIA CUDA / CPU)
    launcher = studio_dir / "run_studio.sh"
    launcher.write_text(
        """#!/usr/bin/env bash
# ==============================================================================
# OffTarget-MPNN Local Research Studio — 1-Command Launcher
# Runs natively on:
#   - macOS Apple Silicon (M1/M2/M3/M4 Metal MPS) & Intel Mac (CPU)
#   - Linux / Windows WSL2 with NVIDIA GPU (CUDA) or CPU
# ==============================================================================
set -euo pipefail

STUDIO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$STUDIO_DIR"

if [ ! -d ".venv" ]; then
    echo "[OffTarget-MPNN Studio] Creating local Python virtual environment (.venv)..."
    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install --upgrade pip
    python -m pip install numpy torch scipy scikit-learn pandas rdkit tqdm
    python -m pip install --no-build-isolation --no-deps -e .
else
    source .venv/bin/activate
fi

PORT="${PORT:-8765}"
echo "[OffTarget-MPNN Studio] Starting local server on http://127.0.0.1:${PORT} ..."
python scripts/10_serve_local_web.py --port "$PORT" --open-browser "$@"
""",
        encoding="utf-8",
    )
    launcher.chmod(0o755)

    # Dedicated user-friendly README for experimentalists & medicinal chemists
    (studio_dir / "README.md").write_text(
        """# OffTarget-MPNN Local Research Studio (`SMILES → 3D Off-Target Pocket Sequences, Affinities & 22 ADMET`)

**Run `OffTarget-MPNN` 100% locally on your MacBook (`Apple Silicon MPS` / `CPU`) or Linux/Windows workstation (`NVIDIA CUDA` / `CPU`) — paste any small-molecule `SMILES` in your browser and obtain full 3D off-target & ADMET characterization in under 1 second.**

---

## 1. Quick Start (2 Commands on MacBook or Linux/CUDA)

```bash
chmod +x run_studio.sh
./run_studio.sh
```

This automatically sets up `.venv` (PyTorch + RDKit), loads the NVIDIA-GB10-trained `OffTarget-MPNN` weights (`checkpoints/off_trgt_mpnn_best_seed1.pt`) and the 1,200-pocket 3D `ProteinMPNN` Reference Bank, detects **CUDA** or **Apple Silicon MPS**, and opens **`http://127.0.0.1:8765`** in your browser!

*(Note for Linux NVIDIA CUDA users: if you prefer a specific CUDA wheel such as `cu128` or `cu130`, activate `.venv` and run `pip install torch --index-url https://download.pytorch.org/whl/cu130` before `./run_studio.sh`.)*

---

## 2. Command-Line Batch / Single-SMILES Usage

You can also characterize single molecules or CSV libraries directly from the terminal:

```bash
source .venv/bin/activate

# Single or multiple SMILES -> console report + JSON export
python scripts/05_predict_smiles.py \\
    --smiles "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1" \\
    --top-k 5 \\
    --device auto \\
    --out-json imatinib_report.json

# Batch CSV input (column 'smiles' or 'Drug')
python scripts/05_predict_smiles.py --input-csv my_compounds.csv --top-k 3 --out-json batch_results.json
```

---

## 3. What `OffTarget-MPNN` Outputs from SMILES Alone

1. **Top-K Predicted 3D Off-Target Protein Interaction Partners** (Gene Symbol, UniProt ID, Pfam Domain, PDB Structure, STRING Leiden Functional Class `CL1`–`CL10`).
2. **Quantitative Binding Affinity**: Predicted `pAffinity` ($-\\log_{10} M$), estimated $K_d$ ($\\mu\\text{M}$ / $\\text{nM}$), and calibrated binding probability.
3. **Two-Layer Binding-Pocket Amino-Acid Sequences**:
   * **ProteinMPNN Backbone-Decoded Pocket Sequence** & **Wild-Type Native Pocket Sequence** (highlighting conserved active-site residues).
   * **De Novo Ligand-Conditioned 21-AA Pocket Motif** decoded directly from `<PKT_LATENT>` + $SE(3)$ ligand atom tokens.
4. **10-Cluster STRING Leiden Functional Polypharmacology Profile** (`CL1`–`CL10`).
5. **All 22 Therapeutics Data Commons (TDC) ADMET Endpoints** (Absorption, Distribution, CYP450 Metabolism, Excretion, and hERG/DILI/AMES/LD50 Toxicity).

---

## 4. License & Citation

* **Software License:** MIT (`LICENSE`; third-party notices in `THIRD_PARTY_NOTICES.md`).
* **Privacy:** Runs 100% offline/locally; proprietary SMILES never leave your machine.
""",
        encoding="utf-8",
    )

    # Write cryptographic checksum manifest for studio weights & pocket bank
    sha_lines = []
    for rel_p in sorted(studio_dir.rglob("*")):
        if rel_p.is_file() and rel_p.suffix in (".pt", ".npz", ".jsonl", ".html"):
            sha_lines.append(f"{sha256_file(rel_p)}  {rel_p.relative_to(studio_dir).as_posix()}")
    (studio_dir / "SHA256SUMS").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")


def build_full_tdc_zenodo_package(full_dir: Path, include_all_seed_ckpts: bool = True) -> None:
    if full_dir.exists():
        shutil.rmtree(full_dir)
    full_dir.mkdir(parents=True, exist_ok=True)

    for fname in ("LICENSE", "THIRD_PARTY_NOTICES.md", "CITATION.cff", ".zenodo.json", "pyproject.toml", "README.md", "log.txt"):
        src_f = REPO_ROOT / fname
        if src_f.exists():
            shutil.copy2(src_f, full_dir / fname)

    for folder in ("configs", "docs", "src", "scripts", "tests", "web", "figures", "predictions", "weights"):
        copy_clean_tree(REPO_ROOT / folder, full_dir / folder)

    # Copy processed splits & anti-leakage audit (excluding giant multi-GB conformer cache files)
    copy_clean_tree(REPO_ROOT / "data_processed", full_dir / "data_processed")

    # Copy training histories, summaries, and trained checkpoints
    ckpt_dst = full_dir / "checkpoints"
    ckpt_dst.mkdir(parents=True, exist_ok=True)
    for f in sorted((REPO_ROOT / "checkpoints").glob("*")):
        if not f.is_file():
            continue
        if f.suffix == ".json" or include_all_seed_ckpts or "seed1.pt" in f.name:
            shutil.copy2(f, ckpt_dst / f.name)

    # Write master SHA256SUMS for Zenodo & TDC Leaderboard audit verification
    sha_lines = []
    for rel_p in sorted(full_dir.rglob("*")):
        if rel_p.is_file() and rel_p.name != "SHA256SUMS" and rel_p.suffix in (".pt", ".ckpt", ".json", ".csv", ".pdf", ".png"):
            sha_lines.append(f"{sha256_file(rel_p)}  {rel_p.relative_to(full_dir).as_posix()}")
    (full_dir / "SHA256SUMS").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build GitHub/Zenodo TDC Archive and Standalone Local Studio Repo.")
    parser.add_argument("--out-root", type=Path, default=REPO_ROOT.parent / "release_packages")
    parser.add_argument("--lite-zenodo-ckpts", action="store_true", help="Include only seed1 .pt in tar archive to reduce upload size")
    args = parser.parse_args()

    args.out_root.mkdir(parents=True, exist_ok=True)

    studio_dir = args.out_root / "off_trgt_mpnn_local_studio"
    print(f"[11_build_release] 1/2 Building standalone researcher repo -> {studio_dir} ...")
    build_local_studio_package(studio_dir)
    st_tar, st_sha = make_tar_gz_with_sha256(studio_dir)
    print(f"    Archive: {st_tar} ({st_tar.stat().st_size / 1e6:.1f} MB) | SHA256: {st_sha.read_text().strip()}")

    full_dir = args.out_root / "off_trgt_mpnn_tdc_github_zenodo"
    print(f"[11_build_release] 2/2 Building full TDC-compliant GitHub/Zenodo archive -> {full_dir} ...")
    build_full_tdc_zenodo_package(full_dir, include_all_seed_ckpts=not args.lite_zenodo_ckpts)
    fl_tar, fl_sha = make_tar_gz_with_sha256(full_dir)
    print(f"    Archive: {fl_tar} ({fl_tar.stat().st_size / 1e6:.1f} MB) | SHA256: {fl_sha.read_text().strip()}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
