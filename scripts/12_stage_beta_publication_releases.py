#!/usr/bin/env python3
"""12_stage_beta_publication_releases.py - Build release_package_off_trgt_mpnn_BETA/.

Creates the complete 5-platform BETA release staging hierarchy and step-by-step
best-practice user guides under:
    /home/mschwil/Desktop/off_trgt_mpnn_training/release_package_off_trgt_mpnn_BETA/

Subdirectories produced:
  00_MASTER_RELEASE_STRATEGY_AND_CHECKLIST.md
  01_chemrxiv_submission/
  02_zenodo_html_local_studio/
  03_github_mit_code_repo/
  04_huggingface_model_weights/
  05_tdc_leaderboard_submission/
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import tarfile
import zipfile

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
WORKSPACE_ROOT = REPO_ROOT.parent
PUB_DIR = WORKSPACE_ROOT / "00_ChemRxiv_off_trgt_mpnn_publication"
OUT_ROOT = WORKSPACE_ROOT / "release_package_off_trgt_mpnn_BETA"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def make_executable(path: Path) -> None:
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def copy_clean_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(
        src,
        dst,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store", "*.egg-info", ".pytest_cache"),
    )


def stage_00_master_guide() -> None:
    text = """# Master Release Strategy & Synchronized Launch Checklist (`off_trgt_mpnn` BETA v0.1.0-beta)

**Manuscript Title:** *Exploratory off-target prediction for small molecule compounds for human safety prediction in SE(3) Equivariant MPNN Transformer*  
**Author & Contact:** Martin Schwill (`Schwill84@gmail.com`) · Preliminary Beta / Pre-Review ChemRxiv Release (2026)

---

## Why Order Matters: Avoiding Circular DOI / URL Deadlocks

Releasing a multi-platform scientific ML artifact creates a dependency cycle:
* **ChemRxiv** requires permanent links to your **GitHub code**, **Hugging Face model weights**, and **Zenodo Local HTML Studio DOI**.
* **TDC ADMET Leaderboard** requires a live **ChemRxiv preprint link/DOI** alongside a public **GitHub repository**.
* **GitHub** and **Hugging Face** READMEs should cite the live **ChemRxiv DOI** once moderation completes.

Follow the **5-Phase Execution Order** below so zero broken links ever appear in an immutable preprint PDF.

---

## Directory Map of `release_package_off_trgt_mpnn_BETA/`

| Folder | Target Platform | Primary Upload Artifact(s) | Detailed Step-by-Step Guide |
| :--- | :--- | :--- | :--- |
| `01_chemrxiv_submission/` | **ChemRxiv** (`https://chemrxiv.org/`) | `Exploratory_OffTarget_Prediction_SE3_MPNN_Transformer_2026.pdf` + `supplementary_reproducibility_data.zip` | `01_chemrxiv_submission/GUIDE_01_CHEMRXIV_UPLOAD.md` |
| `02_zenodo_html_local_studio/` | **Zenodo** (`https://zenodo.org/`) | `off_trgt_mpnn_local_studio_BETA.tar.gz` (+ `.sha256`) | `02_zenodo_html_local_studio/GUIDE_02_ZENODO_HTML_STUDIO_RELEASE.md` |
| `03_github_mit_code_repo/` | **GitHub** (`https://github.com/`) | `off_trgt_mpnn_github_repo/` (MIT code decoupled from large `.pt` binaries) | `03_github_mit_code_repo/GUIDE_03_GITHUB_VERSIONING_AND_REVIEW.md` |
| `04_huggingface_model_weights/` | **Hugging Face Hub** (`https://huggingface.co/`) | `hf_upload_staging/` uploaded via `upload_to_huggingface.py` | `04_huggingface_model_weights/GUIDE_04_HUGGINGFACE_MODEL_RELEASE.md` |
| `05_tdc_leaderboard_submission/` | **TDC Leaderboard** (`https://tdcommons.ai/`) | `TDC_LEADERBOARD_SUBMISSION/` (5-seed predictions + form values) | `05_tdc_leaderboard_submission/GUIDE_05_TDC_LEADERBOARD_SUBMISSION.md` |

---

## 5-Phase Execution Checklist

### Phase 1 — Lock Permanent Identifiers (Private / Draft Mode, ~15 min)
- [ ] **1.1 Reserve Zenodo DOI (Do NOT publish yet):** Create a new upload at `https://zenodo.org/uploads/new` and click **"Reserve DOI"**. Record `10.5281/zenodo.XXXXXXX`.
- [ ] **1.2 Create Private GitHub Repo:** Create `https://github.com/<your-username>/off_trgt_mpnn` (keep Private initially) to lock the URL.
- [ ] **1.3 Create Private Hugging Face Model Repo:** Create `https://huggingface.co/<your-username>/off-trgt-mpnn-v0.1-beta` and upload `04_huggingface_model_weights/hf_upload_staging/` via `upload_to_huggingface.py --private`.

### Phase 2 — Synchronized Public Flip (Day 1, ~15 min)
- [ ] **2.1 Replace URL Placeholders:** Replace `[GITHUB_URL]`, `[HUGGINGFACE_URL]`, and `[ZENODO_DOI]` in:
  * `03_github_mit_code_repo/off_trgt_mpnn_github_repo/README.md` & `CITATION.cff`
  * `04_huggingface_model_weights/hf_upload_staging/README.md`
  * `01_chemrxiv_submission/Exploratory_OffTarget_Prediction_SE3_MPNN_Transformer_2026.md` (then run `python build_chemrxiv_pdf.py` to regenerate the PDF!).
- [ ] **2.2 Push GitHub & Tag `v0.1.0-beta`:** Flip GitHub visibility to **Public** and push tag `v0.1.0-beta`.
- [ ] **2.3 Flip Hugging Face to Public & Tag `v0.1.0-beta`:** Verify unauthenticated `hf_hub_download` works.
- [ ] **2.4 Publish Zenodo HTML Local Studio:** Upload `off_trgt_mpnn_local_studio_BETA.tar.gz` to the reserved Zenodo record, add GitHub & Hugging Face under *Related Identifiers*, and click **Publish**.

### Phase 3 — ChemRxiv Preprint Submission (Day 1–2)
- [ ] **3.1 Upload Main Manuscript PDF & Supplementary Reproducibility Zip** at `https://chemrxiv.org/` following `GUIDE_01_CHEMRXIV_UPLOAD.md` (License: `CC-BY-4.0`).
- [ ] **3.2 Back-Propagate Live ChemRxiv DOI (after 1–3 business day moderation):** Update `[CHEMRXIV_DOI]` in GitHub `README.md`/`CITATION.cff`, Hugging Face Model Card, and Zenodo *Related Identifiers* (metadata edit on Zenodo requires no new version DOI).

### Phase 4 — Official TDC ADMET Leaderboard Submission (Day 2–5)
- [ ] **4.1 Run Local Verification:** Execute `python 05_tdc_leaderboard_submission/TDC_LEADERBOARD_SUBMISSION/verify_tdc_submission_locally.py`.
- [ ] **4.2 Submit Official TDC Form / PR:** Follow `GUIDE_05_TDC_LEADERBOARD_SUBMISSION.md` using your live **ChemRxiv DOI** and **GitHub URL**.

### Phase 5 — Future Roadmap (Later Implementation — *Not Required for Current Beta Launch*)
- [ ] **5.1 Google Colab Interactive Cloud Notebook:** Planned for post-beta rollout once GitHub (`v0.1.0-beta`) and Hugging Face weights are live (`notebooks/colab_demo.ipynb` pulling weights via `hf_hub_download` on a free Colab T4 GPU).
- [ ] **5.2 Full-PLINDER & Membrane-Channel (`hERG` Cryo-EM) v1.0 Retraining:** Scaling beyond the 1,200-pocket stratified Tier-A core to all 11,140 leak-free Tier-A complexes plus transmembrane ion channels.
"""
    (OUT_ROOT / "00_MASTER_RELEASE_STRATEGY_AND_CHECKLIST.md").write_text(text, encoding="utf-8")


def stage_01_chemrxiv() -> None:
    d = OUT_ROOT / "01_chemrxiv_submission"
    d.mkdir(parents=True, exist_ok=True)
    fig_vec = d / "figures_vector_pdf"
    fig_vec.mkdir(parents=True, exist_ok=True)
    logo_dir = d / "logo"
    logo_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(PUB_DIR / "Exploratory_OffTarget_Prediction_SE3_MPNN_Transformer_2026.pdf", d / "Exploratory_OffTarget_Prediction_SE3_MPNN_Transformer_2026.pdf")
    shutil.copy2(PUB_DIR / "Exploratory_OffTarget_Prediction_SE3_MPNN_Transformer_2026.md", d / "Exploratory_OffTarget_Prediction_SE3_MPNN_Transformer_2026.md")
    shutil.copy2(PUB_DIR / "build_chemrxiv_pdf.py", d / "build_chemrxiv_pdf.py")
    shutil.copy2(PUB_DIR / "FACT_CHECK_AND_CODE_AUDIT.md", d / "FACT_CHECK_AND_CODE_AUDIT.md")
    shutil.copy2(PUB_DIR / "FIGURES_METHODS_AND_CAPTIONS.md", d / "FIGURES_METHODS_AND_CAPTIONS.md")
    shutil.copy2(
        PUB_DIR / "logo" / "01_FavoritLOGO_Gemini_Generated_Image_hike95hike95hike.jpeg",
        logo_dir / "01_FavoritLOGO_Gemini_Generated_Image_hike95hike95hike.jpeg",
    )

    src_fig = REPO_ROOT / "figures_chemrxiv"
    for fn in ["fig_bindingdb_correlation.pdf", "fig_embeddings_umap.pdf", "table01_tdc_leaderboard.tex", "table01_tdc_leaderboard.md"]:
        shutil.copy2(src_fig / fn, fig_vec / fn)

    # Build supplementary_reproducibility_data.zip (scripts + CSV/NPZ traces + provenance)
    supp_zip = d / "supplementary_reproducibility_data.zip"
    with zipfile.ZipFile(supp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fn in [
            "table01_tdc_leaderboard.csv",
            "table01_tdc_leaderboard.tex",
            "table01_tdc_leaderboard.md",
            "table02_embedding_resolution.csv",
            "fig_bindingdb_correlation.pdf",
            "fig_bindingdb_correlation_data.csv",
            "fig_bindingdb_correlation_metrics.csv",
            "fig_embeddings_umap.pdf",
            "fig_embeddings_umap.csv",
            "fig_embeddings_coords.npz",
        ]:
            zf.write(src_fig / fn, arcname=f"figures_and_tables/{fn}")
        for sfn in ["pubstyle.py", "table01_tdc_leaderboard.py", "fig_bindingdb_correlation.py", "fig_embeddings_umap.py"]:
            zf.write(REPO_ROOT / "scripts" / sfn, arcname=f"figure_scripts/{sfn}")
        zf.write(PUB_DIR / "FIGURES_METHODS_AND_CAPTIONS.md", arcname="FIGURES_METHODS_AND_CAPTIONS.md")
        zf.write(PUB_DIR / "FACT_CHECK_AND_CODE_AUDIT.md", arcname="FACT_CHECK_AND_CODE_AUDIT.md")
        zf.write(PUB_DIR / "string_leiden_cluster_descriptions_sampling_group.tsv", arcname="data_provenance/string_leiden_cluster_descriptions_sampling_group.tsv")
        zf.write(REPO_ROOT / "data_processed" / "leakage_audit_report.json", arcname="data_provenance/leakage_audit_report.json")
        zf.write(REPO_ROOT / "predictions" / "tdc_leaderboard_report.json", arcname="data_provenance/tdc_leaderboard_report.json")
        zf.write(REPO_ROOT / "predictions" / "bindingdb" / "bindingdb_benchmark_report.json", arcname="data_provenance/bindingdb_benchmark_report.json")

    guide = """# Guide 01 — ChemRxiv Preprint Submission (`https://chemrxiv.org/`)

## 1. Files Staged in This Directory
* **`Exploratory_OffTarget_Prediction_SE3_MPNN_Transformer_2026.pdf`** — Main manuscript PDF with embedded brand logo, plain 3-rule booktabs tables (`Table 1`, `Table 2`), and 600-DPI vector-rendered figures (`Figure 1` at exact `86 mm`, `Figure 2` at exact `178 mm` on an A4 `178 mm` text block). **ChemRxiv requires figures and tables embedded inside a single main PDF.**
* **`Exploratory_OffTarget_Prediction_SE3_MPNN_Transformer_2026.md`** + **`build_chemrxiv_pdf.py`** — Editable Markdown source and one-command PDF compiler.
* **`supplementary_reproducibility_data.zip`** — Upload under ChemRxiv *Supporting Information* (contains every exact plotted `.csv` and `.npz` trace, `pubstyle.py`, figure scripts, vector PDFs, `leakage_audit_report.json`, and `string_leiden_cluster_descriptions_sampling_group.tsv`).
* **`FACT_CHECK_AND_CODE_AUDIT.md`** — Pre-submission audit verifying every numerical and architectural statement against actual executed code.

---

## 2. Final Pre-Upload URL Insertion (Run Once After Phase 2)
Once your Zenodo DOI, GitHub URL, and Hugging Face URL are live, edit Section 7.3 of `Exploratory_OffTarget_Prediction_SE3_MPNN_Transformer_2026.md` to replace `[GITHUB_URL]`, `[HUGGINGFACE_URL]`, and `[ZENODO_DOI]`, then recompile the PDF:

```bash
/home/mschwil/Desktop/off_trgt_mpnn_training/off_trgt_mpnn/.venv/bin/python build_chemrxiv_pdf.py
```

*(Note: If run inside `01_chemrxiv_submission/`, edit `FIG_DIR` in `build_chemrxiv_pdf.py` or run `/home/mschwil/Desktop/off_trgt_mpnn_training/00_ChemRxiv_off_trgt_mpnn_publication/build_chemrxiv_pdf.py` directly and copy the updated `.pdf`.)*

---

## 3. Recommended ChemRxiv Submission Portal Metadata
* **Portal:** `https://chemrxiv.org/` (Cambridge Open Engage / ACS-RSC-GDCh preprint server; requires free ORCID login — **no arXiv endorsement required**).
* **Title:** `Exploratory off-target prediction for small molecule compounds for human safety prediction in SE(3) Equivariant MPNN Transformer`
* **Author:** `Martin Schwill` (`Schwill84@gmail.com`)
* **Primary Category:** `Biological and Medicinal Chemistry`
* **Secondary Category:** `Theoretical and Computational Chemistry`
* **Keywords:** `Off-target prediction`, `ADMET`, `SE(3) equivariant MPNN`, `ProteinMPNN`, `QuADMET-Former`, `Therapeutics Data Commons`, `BindingDB`, `Drug safety`
* **License:** **`CC BY 4.0`** (Creative Commons Attribution 4.0 International — recommended for TDC Leaderboard & open-science compliance).
* **Competing Interests / Funding Statement:** Declare as applicable (e.g., *"The author declares no competing financial interests."*).

---

## 4. What to Expect After Clicking Submit
1. **Moderation Check (1–3 Business Days):** ChemRxiv performs a scope, formatting, plagiarism, and non-clinical-advice screening (not peer review). Our explicit pre-review beta caution banner on Page 1 satisfies responsible computational toxicology disclosure.
2. **DOI Assignment:** Upon approval, ChemRxiv mints a permanent Crossref DOI (`https://doi.org/10.26434/chemrxiv-2026-XXXXX`).
3. **Immediate Next Step:** Copy that live ChemRxiv DOI URL into the **TDC ADMET Leaderboard submission form** (`GUIDE_05_TDC_LEADERBOARD_SUBMISSION.md`) and update your GitHub & Hugging Face `README.md` badges.
"""
    (d / "GUIDE_01_CHEMRXIV_UPLOAD.md").write_text(guide, encoding="utf-8")


def stage_02_zenodo_html_studio() -> None:
    d = OUT_ROOT / "02_zenodo_html_local_studio"
    d.mkdir(parents=True, exist_ok=True)
    studio = d / "off_trgt_mpnn_local_studio_BETA"
    if studio.exists():
        shutil.rmtree(studio)
    studio.mkdir(parents=True, exist_ok=True)

    # 1. Code package + web + assets + scripts
    copy_clean_tree(REPO_ROOT / "src", studio / "src")
    (studio / "web").mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "web" / "off_trgt_mpnn_app.html", studio / "web" / "off_trgt_mpnn_app.html")
    (studio / "assets").mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "assets" / "off_trgt_mpnn_logo.jpeg", studio / "assets" / "off_trgt_mpnn_logo.jpeg")
    (studio / "scripts").mkdir(parents=True, exist_ok=True)
    for sfn in ["05_predict_smiles.py", "10_serve_local_web.py"]:
        shutil.copy2(REPO_ROOT / "scripts" / sfn, studio / "scripts" / sfn)

    # 2. Pocket Reference Bank (without multi-hundred-MB multitask training parquet/cache files)
    (studio / "data_processed").mkdir(parents=True, exist_ok=True)
    for dfn in [
        "plinder_pockets.npz",
        "plinder_pockets_meta.jsonl",
        "leiden_clusters.json",
        "plinder_prototype_bank.npz",
        "rq_pocket_codebook.npz",
        "leakage_audit_report.json",
    ]:
        shutil.copy2(REPO_ROOT / "data_processed" / dfn, studio / "data_processed" / dfn)

    # 3. Best trained production checkpoint
    (studio / "checkpoints").mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "checkpoints" / "off_trgt_mpnn_best_seed1.pt", studio / "checkpoints" / "off_trgt_mpnn_best_seed1.pt")

    # 4. Legal & packaging files
    for root_fn in ["LICENSE", "THIRD_PARTY_NOTICES.md", "pyproject.toml", "requirements.txt"]:
        shutil.copy2(REPO_ROOT / root_fn, studio / root_fn)

    # 5. Thin top-level wrappers (preserving parents[1] == studio root)
    (studio / "serve_studio.py").write_text(
        "#!/usr/bin/env python3\n"
        '"""Launch the local white-theme OffTarget-MPNN Research Studio web server."""\n'
        "from pathlib import Path\nimport runpy\n\n"
        "if __name__ == '__main__':\n"
        "    runpy.run_path(str(Path(__file__).resolve().parent / 'scripts' / '10_serve_local_web.py'), run_name='__main__')\n",
        encoding="utf-8",
    )
    make_executable(studio / "serve_studio.py")

    (studio / "predict_smiles.py").write_text(
        "#!/usr/bin/env python3\n"
        '"""Command-line SMILES-to-Off-Target & 22-Endpoint ADMET predictor."""\n'
        "from pathlib import Path\nimport runpy\n\n"
        "if __name__ == '__main__':\n"
        "    runpy.run_path(str(Path(__file__).resolve().parent / 'scripts' / '05_predict_smiles.py'), run_name='__main__')\n",
        encoding="utf-8",
    )
    make_executable(studio / "predict_smiles.py")

    (studio / "run_studio.sh").write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'cd "$(dirname "$0")"\n'
        "if [ ! -d .venv ]; then\n"
        '  echo "[OffTarget-MPNN Studio] Creating local Python virtual environment (.venv)..."\n'
        "  python3 -m venv .venv\n"
        "  source .venv/bin/activate\n"
        "  python -m pip install --upgrade pip\n"
        "  python -m pip install torch numpy scipy pandas scikit-learn rdkit\n"
        "  python -m pip install --no-deps -e .\n"
        "else\n"
        "  source .venv/bin/activate\n"
        "fi\n"
        'echo "[OffTarget-MPNN Studio] Starting white-theme local server at http://127.0.0.1:8000 (auto-detects CUDA / Apple MPS / CPU)..."\n'
        'exec python serve_studio.py --host 127.0.0.1 --port 8000 "$@"\n',
        encoding="utf-8",
    )
    make_executable(studio / "run_studio.sh")

    zenodo_meta = {
        "title": "OffTarget-MPNN Local Research Studio (BETA v0.1.0-beta): Standalone SMILES-to-Off-Target Pocket Sequence & 22-Endpoint TDC ADMET Predictor for macOS MPS and Linux CUDA",
        "upload_type": "software",
        "publication_date": "2026-12-13",
        "creators": [{"name": "Schwill, Martin", "affiliation": "Independent Researcher"}],
        "description": (
            "Standalone white-theme local HTML Research Studio and Python CLI for OffTarget-MPNN (off_trgt_mpnn), "
            "accompanying the ChemRxiv preprint 'Exploratory off-target prediction for small molecule compounds "
            "for human safety prediction in SE(3) Equivariant MPNN Transformer' (Schwill, 2026, Schwill84@gmail.com). "
            "Runs 100% locally on Apple Silicon (macOS MPS), Linux NVIDIA CUDA, or CPU with zero external cloud telemetry. "
            "Preliminary beta pre-review research software; interpret computational predictions with caution."
        ),
        "access_right": "open",
        "license": "MIT",
        "keywords": [
            "OffTarget-MPNN",
            "ADMET",
            "off-target prediction",
            "SE(3) equivariant MPNN",
            "ProteinMPNN",
            "QuADMET-Former",
            "Therapeutics Data Commons",
            "drug safety",
        ],
        "version": "0.1.0-beta",
    }
    (studio / ".zenodo.json").write_text(json.dumps(zenodo_meta, indent=2), encoding="utf-8")

    studio_readme = """# OffTarget-MPNN Local Research Studio (`v0.1.0-beta` · Zenodo Standalone Distribution)

**Reference:** *Exploratory off-target prediction for small molecule compounds for human safety prediction in SE(3) Equivariant MPNN Transformer* — **Martin Schwill (2026)** · `Schwill84@gmail.com`  
**Status:** Preliminary Beta · Pre-Review ChemRxiv Submission — *Take computational predictions with caution alongside experimental verification.*

---

## What Is Included
* **White-Theme Scientific Web Interface (`web/off_trgt_mpnn_app.html`):** Paste any SMILES string to inspect its 2D chemical structure, 10-cluster STRING-DB Leiden biological target profile, all 22 TDC ADMET safety/PK endpoints, and top-ranked 3D off-target protein interaction partners with `ProteinMPNN` & native pocket sequences + one-click FASTA / NCBI BLASTp search.
* **Bundled Production Weights (`checkpoints/off_trgt_mpnn_best_seed1.pt`) & 1,200-Pocket Reference Bank (`data_processed/`):** Zero internet downloads required after installing Python dependencies.
* **Cross-Platform Hardware Acceleration:** Automatically selects NVIDIA **`CUDA`** on Linux workstations, Apple Silicon Metal (**`MPS`**) on M1/M2/M3/M4 MacBooks, or **`CPU`** fallback.

---

## System Requirements
* **Operating System:** macOS 13+ (Apple Silicon `arm64` MPS or Intel CPU) or Linux (`x86_64` / `aarch64` with optional NVIDIA CUDA 12.x/13.x GPU).
* **Python:** `3.10`, `3.11`, or `3.12`
* **Memory & Disk:** `>= 4 GB` RAM (`>= 2 GB` VRAM if using GPU), `~250 MB` free disk space (plus PyTorch/RDKit virtualenv).
* **Core Python Packages:** `torch>=2.2`, `rdkit>=2023.9`, `numpy`, `scipy`, `pandas`, `scikit-learn` (zero `torch_cluster` or C++ compiler required!).

---

## 1-Command Quickstart (macOS MPS & Linux CUDA/CPU)

```bash
./run_studio.sh
```

Then open **`http://127.0.0.1:8000`** in Safari, Chrome, or Firefox.

*(Note for Linux NVIDIA CUDA users: if you want specific CUDA wheel acceleration rather than PyPI's default Linux CUDA build, activate `.venv` and install the matching PyTorch wheel first, e.g. `pip install torch --index-url https://download.pytorch.org/whl/cu128`, then run `./run_studio.sh`.)*

## Command-Line Batch Inference

```bash
source .venv/bin/activate
python predict_smiles.py --smiles "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1" --top-k 5 --out-json imatinib_report.json
```

## License
MIT License (`LICENSE`), with third-party attributions in `THIRD_PARTY_NOTICES.md`.
"""
    (studio / "README.md").write_text(studio_readme, encoding="utf-8")

    # Create tar.gz + sha256 for direct Zenodo upload
    tar_path = d / "off_trgt_mpnn_local_studio_BETA.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(studio, arcname="off_trgt_mpnn_local_studio_BETA")
    digest = sha256_file(tar_path)
    (d / "off_trgt_mpnn_local_studio_BETA.tar.gz.sha256").write_text(
        f"{digest}  off_trgt_mpnn_local_studio_BETA.tar.gz\n", encoding="utf-8"
    )

    guide = f"""# Guide 02 — Zenodo Standalone HTML Local Studio Release (`https://zenodo.org/`)

## 1. Staged Artifact & Checksum
* **Folder:** `off_trgt_mpnn_local_studio_BETA/` (self-contained local studio + `off_trgt_mpnn_best_seed1.pt` + 1,200-pocket `ProteinMPNN` bank)
* **Upload Archive:** `off_trgt_mpnn_local_studio_BETA.tar.gz` (`{tar_path.stat().st_size / (1024*1024):.1f} MB`)
* **SHA-256:** `{digest}`

---

## 2. Step-by-Step Zenodo Best-Practice Workflow
1. **Sign in to Zenodo (`https://zenodo.org/`)** using your ORCID / GitHub account and click **New Upload**.
2. **Reserve DOI First (Phase 1):** Under *Digital Object Identifier*, click **"Reserve DOI"**. Copy the reserved DOI (`10.5281/zenodo.XXXXXXX`) into your manuscript (`Section 7.3`), GitHub `README.md`, and Hugging Face Model Card **before** submitting to ChemRxiv.
3. **Upload File:** Drag and drop `off_trgt_mpnn_local_studio_BETA.tar.gz` (and `off_trgt_mpnn_local_studio_BETA.tar.gz.sha256`).
4. **Fill Metadata (Matches `.zenodo.json` inside the archive):**
   * **Resource type:** `Software`
   * **Title:** `OffTarget-MPNN Local Research Studio (BETA v0.1.0-beta): Standalone SMILES-to-Off-Target Pocket Sequence & 22-Endpoint TDC ADMET Predictor for macOS MPS and Linux CUDA`
   * **Creator:** `Schwill, Martin` (`Schwill84@gmail.com`)
   * **Version:** `0.1.0-beta`
   * **License:** `MIT License`
   * **Related Identifiers:**
     - `Is supplemented by` -> Your GitHub repo URL (`https://github.com/<user>/off_trgt_mpnn`)
     - `Is supplemented by` -> Your Hugging Face model URL (`https://huggingface.co/<user>/off-trgt-mpnn-v0.1-beta`)
     - *(After ChemRxiv goes live, click **Edit** on Zenodo to add `Is cited by` -> `10.26434/chemrxiv-...`; metadata edits do not change your Zenodo DOI!)*
5. **Verify White-Theme Studio Checklist (All Completed in This Bundle):**
   * Clean white scientific UI (`web/off_trgt_mpnn_app.html`) with brand logo (`assets/off_trgt_mpnn_logo.jpeg`).
   * Top layout: SMILES input & 2D vector molecular structure + 10-cluster STRING Leiden target profile + 22-endpoint TDC ADMET table.
   * Lower layout: Specific 3D off-target protein hits with `ProteinMPNN` & native pocket sequences + one-click FASTA copy & NCBI BLASTp link.
   * Bottom layout: Full glossary, direct links to PLINDER (`plinder.sh`), STRING-DB (`string-db.org`), and TDC (`tdcommons.ai`), macOS MPS & Linux CUDA requirements, and preliminary beta caution notice (`Martin Schwill, 2026, Schwill84@gmail.com`).
"""
    (d / "GUIDE_02_ZENODO_HTML_STUDIO_RELEASE.md").write_text(guide, encoding="utf-8")


def stage_03_github_repo() -> None:
    d = OUT_ROOT / "03_github_mit_code_repo"
    d.mkdir(parents=True, exist_ok=True)
    repo = d / "off_trgt_mpnn_github_repo"
    if repo.exists():
        shutil.rmtree(repo)
    repo.mkdir(parents=True, exist_ok=True)

    # Copy lightweight MIT source tree (strictly excluding large .pt / .ckpt binaries!)
    for sub in ["src", "scripts", "configs", "tests", "web", "assets", "figures_chemrxiv"]:
        copy_clean_tree(REPO_ROOT / sub, repo / sub)

    for root_fn in ["LICENSE", "THIRD_PARTY_NOTICES.md", "CITATION.cff", "pyproject.toml", "requirements.txt", ".gitignore"]:
        if (REPO_ROOT / root_fn).exists():
            shutil.copy2(REPO_ROOT / root_fn, repo / root_fn)

    # Add Hugging Face weights + pocket bank auto-downloader script
    dl_script = """#!/usr/bin/env python3
\"\"\"Download trained OffTarget-MPNN checkpoints & 1,200-pocket reference bank from Hugging Face Hub.\"\"\"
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
"""
    (repo / "scripts" / "download_hf_weights.py").write_text(dl_script, encoding="utf-8")
    make_executable(repo / "scripts" / "download_hf_weights.py")

    gh_readme = """<p align="center">
  <img src="assets/off_trgt_mpnn_logo.jpeg" alt="OffTarget-MPNN Logo" width="160" />
</p>

# OffTarget-MPNN (`off_trgt_mpnn`) — Preliminary Beta (`v0.1.0-beta`)

**Exploratory off-target prediction for small molecule compounds for human safety prediction in SE(3) Equivariant MPNN Transformer**  
**Author:** Martin Schwill (`Schwill84@gmail.com`) · 2026 · **License:** MIT

> **Preliminary Beta / Pre-Review Caution:** This repository accompanies our pre-review **ChemRxiv** submission (`[CHEMRXIV_DOI]`). Computational off-target, pocket sequence, affinity, and ADMET predictions are exploratory research outputs and should be interpreted with caution alongside experimental assays.

* **ChemRxiv Preprint:** `[CHEMRXIV_DOI]`
* **Hugging Face 5-Seed Model Weights & Pocket Bank:** `[HUGGINGFACE_URL]`
* **Zenodo Standalone Local HTML Studio (macOS MPS & Linux CUDA):** `[ZENODO_DOI]`

---

## Architecture Overview

`OffTarget-MPNN` (`9.24M` parameters) bridges two pretrained $SE(3)$ structural encoders without requiring expensive forward 3D docking:
1. **Ligand $SE(3)$ Quantum + Topological Prefix:** Pretrained `QuADMET-Former` (QMugs DFT Löwdin charges, dipole, HOMO–LUMO gap, total energy + 3D E3FP) fused with chiral RDKit Morgan ECFP4, MACCS, and 20 physicochemical descriptors.
2. **6-Layer Prefix-Causal GPT:** Autoregressively predicts 22 intrinsic TDC ADMET endpoints, hierarchical STRING-DB Leiden biological cluster IDs (`CL1`–`CL10`), 3-level `RQ-VAE` pocket codes, and 256-d continuous `Vanilla ProteinMPNN` (`v_48_020.pt`) $SE(3)$ pocket embeddings.
3. **Contrastive Similarity & Imputation MLP:** Smoothly interpolates sparse GPT pocket predictions with dense pairwise interaction scores across a 100-pocket Leiden Prototype Bank (`S^joint = gamma * S^MLP + (1 - gamma) * S^GPT`), feeding 3D multi-pocket interaction context back into a gated ADMET Refinement MLP.

---

## Quickstart (macOS Apple Silicon `MPS`, Linux `CUDA`, or `CPU`)

### 1. Install Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt huggingface_hub
pip install --no-deps -e .
```

### 2. Fetch Trained Checkpoints & Pocket Bank from Hugging Face Hub
```bash
python scripts/download_hf_weights.py --repo-id <your-hf-org>/off-trgt-mpnn-v0.1-beta
```

### 3. Launch White-Theme Local HTML Research Studio or CLI
```bash
python scripts/10_serve_local_web.py --port 8000
# Or run single/batch SMILES CLI inference:
python scripts/05_predict_smiles.py --smiles "Nc1cc(Cl)c(S(N)(=O)=O)cc1S(N)(=O)=O" --top-k 5
```

---

## Reproducing Full 5-Seed Benchmarks & Publication Figures

* **Full 5-Seed NVIDIA GB10 Training (`OffTarget-MPNN` + `QuADMET-Former` baseline):** `./scripts/07_run_gb10_full_5seed.sh`
* **Official 5-Seed TDC ADMET Leaderboard Evaluation (`16/22` wins):** `python scripts/04_benchmark_tdc_leaderboard.py`
* **External Leak-Free BindingDB & Davis Kinome Validation (`r = 0.58 [0.55, 0.61]`):** `python scripts/08_benchmark_bindingdb_offtargets.py`
* **Vector Publication Figures & Booktabs Tables (`figures_chemrxiv/`):**
  ```bash
  python scripts/table01_tdc_leaderboard.py
  python scripts/fig_bindingdb_correlation.py
  python scripts/fig_embeddings_umap.py
  ```

## Citation
If you use `off_trgt_mpnn`, please cite:
> Schwill, M. (2026). *Exploratory off-target prediction for small molecule compounds for human safety prediction in SE(3) Equivariant MPNN Transformer.* ChemRxiv Preprint (`[CHEMRXIV_DOI]`).
"""
    (repo / "README.md").write_text(gh_readme, encoding="utf-8")

    guide = """# Guide 03 — GitHub MIT Repository Setup, Versioning & Peer-Review Expectations

## 1. Architecture of Code vs. Weights (Academic Best Practice)
Per modern ML reproducibility standards (`huggingface_release.txt`), **code** and **binary checkpoints** are cleanly decoupled:
* **`off_trgt_mpnn_github_repo/` (This Folder -> GitHub):** Contains the complete MIT Python package (`src/off_trgt_mpnn/`), training/benchmarking/figure scripts (`scripts/`), unit tests (`tests/`), white-theme HTML app (`web/`), vector figures & CSV data traces (`figures_chemrxiv/`), and `scripts/download_hf_weights.py`. **Zero `.pt` or `.ckpt` binaries are inside this folder**, keeping the repo `< 5 MB` so `git clone` takes 1 second!
* **Model Weights (`04_huggingface_model_weights/` -> Hugging Face Hub):** Hosts all ten 5-seed `.pt` checkpoints (`~385 MB` total) + `pocket_reference_bank/` via Git LFS, pulled automatically by `scripts/download_hf_weights.py`.

---

## 2. Commands to Publish on GitHub
```bash
cd off_trgt_mpnn_github_repo
# 1. Replace [GITHUB_URL], [HUGGINGFACE_URL], [ZENODO_DOI] in README.md and CITATION.cff
git init -b main
git add .
git commit -m "Initial release of OffTarget-MPNN (v0.1.0-beta) for ChemRxiv & TDC Leaderboard"
git remote add origin https://github.com/<your-username>/off_trgt_mpnn.git
git push -u origin main

# 2. Cut an immutable pre-review tag matching Hugging Face & ChemRxiv v1
git tag -a v0.1.0-beta -m "ChemRxiv Preprint v1 & 5-Seed GB10 Benchmark Release"
git push origin v0.1.0-beta
```

---

## 3. Semantic Versioning Roadmap
* **`v0.1.0-beta` (Now — ChemRxiv Preprint v1 & TDC Submission):** Frozen 5-seed `train001` code, 1,200-pocket stratified PLINDER Tier-A core, BindingDB validation, and white-theme HTML studio. **Never overwrite or delete `v0.1.0-beta`** so ChemRxiv v1 links remain permanently reproducible.
* **`v0.2.0-beta` (Community / Google Colab Add-on):** Adds `notebooks/colab_demo.ipynb` ("Open in Colab" badge) without altering `v0.1.0-beta` model weights.
* **`v1.0.0` (Post-Review Revision / Journal Publication):** Incorporates reviewer-requested ablations or expanded 11,140-pocket / membrane-channel (`hERG`) training (`train002`), minted as a new GitHub Release + ChemRxiv `v2`.

---

## 4. What to Expect During Peer Review & TDC Leaderboard Audit (Prepared Answers)
Reviewers and TDC maintainers routinely audit four specific points—all of which are proactively addressed in our codebase and manuscript:
1. **Zero TDC Test-Set Leakage (`data_processed/leakage_audit_report.json`):** Auditors will ask whether PLINDER crystal ligands overlapped any of the 22 TDC held-out test sets. Point directly to `scripts/02_build_datasets.py` and `leakage_audit_report.json`, proving all **2,873** overlapping crystal complexes (by canonical SMILES *and* 14-char connectivity InChIKey) were purged prior to training, `RQ-VAE` fitting, and prototype selection (`zero_tdc_test_leakage_verified: true`).
2. **Disentangling 2D Fingerprints vs. 3D Pocket Group Lifting:** Reviewers will rightly note that `OffTarget-MPNN` adds both hybrid 2D/3D fingerprints *and* 3D pocket group lifting relative to `QuADMET-Former` (`Vanilla`). Our manuscript (Section 3.1) explicitly credits *both* mechanisms rather than overclaiming 100% of ADMET gains from pocket transfer alone, and may invite an intermediate `QuADMET + 2D-FP (no pocket)` ablation for `v1.0.0`.
3. **Why `hERG`, `DILI`, and `Half_Life_Obach` Regressed:** Rather than hiding regressions, Section 3.2 highlights that transmembrane `KCNH2` (`hERG`) has **zero** crystal structures in the 1,200-pocket soluble PLINDER core and that sub-500-sample endpoints exhibit higher variance at `9.24M` vs. `1.83M` parameters. Reviewers strongly value this diagnostic transparency.
4. **Zero-Shot vs. 5-Fold Scaffold-Split BindingDB Evaluation:** Section 4.1 reports *both* pure zero-shot (`r = 0.367`, `AUROC = 0.675`) and 5-fold Bemis–Murcko compound-scaffold transfer (`r = 0.583`, `AUROC = 0.772`) side by side so zero methodological confusion can arise.
"""
    (d / "GUIDE_03_GITHUB_VERSIONING_AND_REVIEW.md").write_text(guide, encoding="utf-8")


def stage_04_huggingface() -> None:
    d = OUT_ROOT / "04_huggingface_model_weights"
    d.mkdir(parents=True, exist_ok=True)
    hf = d / "hf_upload_staging"
    if hf.exists():
        shutil.rmtree(hf)
    hf.mkdir(parents=True, exist_ok=True)
    bank_dir = hf / "pocket_reference_bank"
    bank_dir.mkdir(parents=True, exist_ok=True)

    # Copy all 5 seeds of OffTarget-MPNN and VanillaQuADMETBaseline
    checksum_lines = []
    for prefix in ["off_trgt_mpnn_best_seed", "quadmet_vanilla_best_seed"]:
        for s in range(1, 6):
            fn = f"{prefix}{s}.pt"
            src = REPO_ROOT / "checkpoints" / fn
            dst = hf / fn
            shutil.copy2(src, dst)
            checksum_lines.append(f"{sha256_file(dst)}  {fn}")

    shutil.copy2(REPO_ROOT / "configs" / "default_gb10.json", hf / "config.json")
    checksum_lines.append(f"{sha256_file(hf / 'config.json')}  config.json")

    for pfn in [
        "plinder_pockets.npz",
        "plinder_pockets_meta.jsonl",
        "leiden_clusters.json",
        "plinder_prototype_bank.npz",
        "rq_pocket_codebook.npz",
        "leakage_audit_report.json",
    ]:
        src = REPO_ROOT / "data_processed" / pfn
        dst = bank_dir / pfn
        shutil.copy2(src, dst)
        checksum_lines.append(f"{sha256_file(dst)}  pocket_reference_bank/{pfn}")

    (hf / "SHA256SUMS").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")

    model_card = """---
license: mit
library_name: pytorch
tags:
  - chemistry
  - biology
  - drug-discovery
  - admet
  - off-target-prediction
  - se3-equivariant
  - mpnn
  - proteinmpnn
  - therapeutics-data-commons
---

# OffTarget-MPNN (`off_trgt_mpnn` · `v0.1.0-beta` 5-Seed Checkpoints & Pocket Reference Bank)

**Paper:** *Exploratory off-target prediction for small molecule compounds for human safety prediction in SE(3) Equivariant MPNN Transformer*  
**Author:** Martin Schwill (`Schwill84@gmail.com`) · December 2026  
**Code Repository (MIT):** `[GITHUB_URL]` · **ChemRxiv Preprint:** `[CHEMRXIV_DOI]` · **Zenodo Local Studio:** `[ZENODO_DOI]`

> **Preliminary Beta Caution:** These weights accompany a pre-review ChemRxiv preprint (`v0.1.0-beta`). All predicted off-target interactions, pocket sequences, affinities, and safety/ADMET properties are exploratory computational estimates and must be validated experimentally.

---

## Files Included in This Repository

* `off_trgt_mpnn_best_seed{1..5}.pt` — 5 official TDC scaffold-split seed checkpoints of **`OffTarget-MPNN`** (`9,244,991` parameters; trained in `BF16` on NVIDIA GB10 `aarch64 + CUDA 13.0`).
* `quadmet_vanilla_best_seed{1..5}.pt` — 5 matched seed checkpoints of the ligand-only **`QuADMET-Former` (Vanilla Baseline)** (`1,827,984` parameters).
* `config.json` — Production model & two-stage GB10 training configuration (`d_model=256`, `n_gpt_layers=6`, `n_heads=8`, `num_confs=3`).
* `pocket_reference_bank/` — Pre-encoded leak-free 1,200-pocket `Vanilla ProteinMPNN` (`v_48_020.pt`) reference bank across 10 STRING-DB Leiden functional clusters (`CL1`–`CL10`), 100-pocket prototype bank, 3-level `RQ-VAE` codebook, and `leakage_audit_report.json` (`zero_tdc_test_leakage_verified: true`).
* `SHA256SUMS` — Cryptographic SHA-256 digests of every checkpoint and pocket bank artifact.

---

## Python Usage with `huggingface_hub`

```python
from pathlib import Path
import shutil
from huggingface_hub import hf_hub_download
from off_trgt_mpnn.inference import OffTargetPredictor

repo_id = "<your-hf-username>/off-trgt-mpnn-v0.1-beta"
revision = "v0.1.0-beta"  # Pin to immutable publication tag

ckpt_path = hf_hub_download(repo_id=repo_id, filename="off_trgt_mpnn_best_seed1.pt", revision=revision)
bank_dir = Path("./pocket_bank_cache")
bank_dir.mkdir(exist_ok=True)
for fn in ["plinder_pockets.npz", "plinder_pockets_meta.jsonl", "leiden_clusters.json",
           "plinder_prototype_bank.npz", "rq_pocket_codebook.npz"]:
    p = hf_hub_download(repo_id=repo_id, filename=f"pocket_reference_bank/{fn}", revision=revision)
    shutil.copy2(p, bank_dir / fn)

predictor = OffTargetPredictor.from_checkpoint(ckpt_path=ckpt_path, data_dir=bank_dir, device="auto")
report = predictor.predict_smiles(["Nc1cc(Cl)c(S(N)(=O)=O)cc1S(N)(=O)=O"], top_k=3)[0].to_dict()
print("Top Off-Target:", report["top_off_targets"][0]["gene_symbol"], report["top_off_targets"][0]["predicted_pAffinity"])
```

## Benchmark Summary
* **TDC 22-Endpoint ADMET Benchmark Group (5 seeds):** Wins **16 / 22** endpoints over `QuADMET-Former (Vanilla)`, including `+43.8%` on `Clearance_Hepatocyte_AZ` (`0.458 ± 0.010` vs. `0.319 ± 0.024`) and 3/3 Distribution tasks (`PPBR_AZ`, `VDss_Lombardo`, `BBB_Martins`). Known limitations on transmembrane `hERG` (`0.751` vs. `0.862`) due to soluble-crystal PLINDER Tier-A bias.
* **External BindingDB Validation ($n = 2,400$ leak-free pairs):** Out-of-fold 5-fold compound-scaffold Pearson `r = 0.58 [0.55, 0.61]`; Davis 64-kinase selectivity `AUROC = 0.773` ($K_d <= 100$ nM).
"""
    (hf / "README.md").write_text(model_card, encoding="utf-8")

    uploader = """#!/usr/bin/env python3
\"\"\"Upload hf_upload_staging/ to Hugging Face Hub and optionally tag v0.1.0-beta.\"\"\"
from __future__ import annotations

import argparse
from pathlib import Path
from huggingface_hub import HfApi, login

STAGING_DIR = Path(__file__).resolve().parent / "hf_upload_staging"


def main() -> int:
    parser = argparse.ArgumentParser(description="Upload OffTarget-MPNN weights & pocket bank to Hugging Face Hub.")
    parser.add_argument("--repo-id", type=str, required=True, help="Target HF repo, e.g. your-username/off-trgt-mpnn-v0.1-beta")
    parser.add_argument("--token", type=str, default=None, help="HF Write token (or set HF_TOKEN env var)")
    parser.add_argument("--private", action="store_true", help="Create repository as Private initially (Phase 1)")
    parser.add_argument("--tag", type=str, default="v0.1.0-beta", help="Immutable release tag to create after upload")
    args = parser.parse_args()

    if args.token:
        login(token=args.token)
    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    print(f"[HF Upload] Uploading {STAGING_DIR} -> https://huggingface.co/{args.repo_id} ...")
    api.upload_folder(
        folder_path=str(STAGING_DIR),
        repo_id=args.repo_id,
        repo_type="model",
        commit_message="Upload OffTarget-MPNN 5-seed GB10 checkpoints, config.json, and leak-free pocket reference bank",
    )
    if args.tag:
        api.create_tag(repo_id=args.repo_id, repo_type="model", tag=args.tag, exist_ok=True)
        print(f"[HF Upload] Tagged immutable revision: {args.tag}")
    print(f"[HF Upload] Done! Visit https://huggingface.co/{args.repo_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
"""
    (d / "upload_to_huggingface.py").write_text(uploader, encoding="utf-8")
    make_executable(d / "upload_to_huggingface.py")

    guide = """# Guide 04 — Hugging Face Hub Model Weights Release (`https://huggingface.co/`)

## 1. What Is Staged in `hf_upload_staging/`
* All 5 official TDC seed checkpoints of **`OffTarget-MPNN`**: `off_trgt_mpnn_best_seed{1..5}.pt` (`36 MB` each)
* All 5 matched seed checkpoints of **`QuADMET-Former (Vanilla Baseline)`**: `quadmet_vanilla_best_seed{1..5}.pt` (`7.3 MB` each)
* `config.json` (production GB10 hyperparameters)
* `pocket_reference_bank/` (leak-free 1,200-pocket `ProteinMPNN` bank, 100-pocket prototype bank, `RQ-VAE` codebook, `leakage_audit_report.json`)
* `SHA256SUMS` + Hugging Face Model Card `README.md`

---

## 2. Step-by-Step Upload Instructions

### Step 1: Create a Hugging Face Write Token
1. Log in at `https://huggingface.co`, open **Settings -> Access Tokens**, and generate a token with **Write** permission (`hf_...`).
2. Install `huggingface_hub` if not already installed:
   ```bash
   pip install huggingface_hub
   ```

### Step 2: Upload in Private Mode First (Phase 1)
```bash
cd 04_huggingface_model_weights
export HF_TOKEN="hf_YOUR_WRITE_TOKEN"
python upload_to_huggingface.py --repo-id <your-username>/off-trgt-mpnn-v0.1-beta --private --tag v0.1.0-beta
```

### Step 3: Update Links & Flip to Public (Phase 2)
1. Replace `[GITHUB_URL]`, `[ZENODO_DOI]`, and `[CHEMRXIV_DOI]` in `hf_upload_staging/README.md` and re-run `upload_to_huggingface.py` (without `--private`).
2. In your browser at `https://huggingface.co/<your-username>/off-trgt-mpnn-v0.1-beta/settings`, switch visibility to **Public**.
3. Test token-free download in an unauthenticated terminal:
   ```bash
   HF_TOKEN="" python -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('<your-username>/off-trgt-mpnn-v0.1-beta', 'config.json', revision='v0.1.0-beta'))"
   ```

> **Publication Best Practice:** Always pin `revision="v0.1.0-beta"` in scripts and future Colab notebooks so readers always retrieve the exact checkpoints audited in the ChemRxiv preprint even if you later add `v1.0.0` weights.
"""
    (d / "GUIDE_04_HUGGINGFACE_MODEL_RELEASE.md").write_text(guide, encoding="utf-8")


def stage_05_tdc_leaderboard() -> None:
    d = OUT_ROOT / "05_tdc_leaderboard_submission"
    d.mkdir(parents=True, exist_ok=True)
    sub = d / "TDC_LEADERBOARD_SUBMISSION"
    if sub.exists():
        shutil.rmtree(sub)
    sub.mkdir(parents=True, exist_ok=True)

    copy_clean_tree(REPO_ROOT / "predictions" / "off_trgt_mpnn", sub / "predictions" / "off_trgt_mpnn")
    copy_clean_tree(REPO_ROOT / "predictions" / "quadmet_vanilla", sub / "predictions" / "quadmet_vanilla")
    shutil.copy2(REPO_ROOT / "predictions" / "tdc_leaderboard_report.json", sub / "tdc_leaderboard_report.json")
    shutil.copy2(REPO_ROOT / "predictions" / "TDC_BENCHMARK_COMPARISON.md", sub / "TDC_BENCHMARK_COMPARISON.md")
    shutil.copy2(REPO_ROOT / "figures_chemrxiv" / "table01_tdc_leaderboard.csv", sub / "table01_tdc_leaderboard.csv")
    shutil.copy2(REPO_ROOT / "data_processed" / "leakage_audit_report.json", sub / "leakage_audit_report.json")

    verifier = """#!/usr/bin/env python3
\"\"\"Re-verify staged 5-seed OffTarget-MPNN predictions using official PyTDC admet_group.evaluate_many().\"\"\"
from __future__ import annotations

import importlib.metadata
from pathlib import Path
import sys
import types
import numpy as np

if "pkg_resources" not in sys.modules:
    try:
        __import__("pkg_resources")
    except ModuleNotFoundError:
        shim = types.ModuleType("pkg_resources")
        shim.get_distribution = lambda dist_name: types.SimpleNamespace(version=importlib.metadata.version(dist_name))
        sys.modules["pkg_resources"] = shim

from tdc.benchmark_group import admet_group

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]


def main() -> int:
    data_root = WORKSPACE / "off_trgt_mpnn" / "data_processed" / "pytdc_raw"
    data_root.mkdir(parents=True, exist_ok=True)
    group = admet_group(path=str(data_root))
    pred_list = []
    for seed in [1, 2, 3, 4, 5]:
        seed_dir = HERE / "predictions" / "off_trgt_mpnn" / f"seed_{seed}"
        seed_dict = {}
        for npy_file in sorted(seed_dir.glob("*_y_pred_test.npy")):
            prefix = npy_file.name.replace("_y_pred_test.npy", "")
            seed_dict[prefix] = np.load(npy_file)
        pred_list.append(seed_dict)
    results = group.evaluate_many(pred_list)
    print("=== Official PyTDC admet_group.evaluate_many() Verification (5 Seeds: 1..5) ===")
    for k, (mean_val, std_val) in results.items():
        print(f"  {k:34s}: {mean_val:.3f} +/- {std_val:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
"""
    (sub / "verify_tdc_submission_locally.py").write_text(verifier, encoding="utf-8")
    make_executable(sub / "verify_tdc_submission_locally.py")

    # Build copy-paste markdown table from table01_tdc_leaderboard.csv
    t1_md = (REPO_ROOT / "figures_chemrxiv" / "table01_tdc_leaderboard.md").read_text(encoding="utf-8")

    guide = f"""# Guide 05 — Therapeutics Data Commons (TDC) ADMET Leaderboard Submission

## 1. Mandatory TDC Leaderboard Prerequisites (Verify Before Submitting!)
The official TDC Leaderboard (`https://tdcommons.ai/benchmark/admet_group/overview/`) enforces four strict eligibility rules:
1. **Public Preprint / Paper Link:** Must be live first! Submit **only after** your ChemRxiv DOI (`https://doi.org/10.26434/chemrxiv-...`) is live (Phase 3).
2. **Public GitHub Code Repository:** Must contain full training and evaluation scripts (`03_github_mit_code_repo/` -> `scripts/03_train_off_trgt_mpnn.py` & `scripts/04_benchmark_tdc_leaderboard.py`) and link to public model checkpoints (`04_huggingface_model_weights/`).
3. **5 Official Scaffold-Split Seeds (`1, 2, 3, 4, 5`) via `admet_group.evaluate_many()`:** Checkpoints selected strictly on `valid` without touching `test` during hyperparameter tuning or normalization.
4. **Explicit External Pretraining / Co-Training Anti-Leakage Audit:** Because `OffTarget-MPNN` co-trains on PLINDER Tier-A pockets and uses pretrained `QuADMET-Former` (QMugs DFT) + `Vanilla ProteinMPNN` (`v_48_020.pt`), disclose `leakage_audit_report.json` confirming all **2,873** PLINDER complexes overlapping any of the 22 TDC held-out test sets by canonical SMILES or 14-char connectivity InChIKey were purged (`zero_tdc_test_leakage_verified = true`).

---

## 2. Local Verification Command (5 Seconds)
Before submitting, you can re-verify every 5-seed metric directly through `PyTDC`:

```bash
/home/mschwil/Desktop/off_trgt_mpnn_training/off_trgt_mpnn/.venv/bin/python \\
  TDC_LEADERBOARD_SUBMISSION/verify_tdc_submission_locally.py
```

---

## 3. Copy-Paste Submission Form Fields (`OffTarget-MPNN`)

* **Model Name:** `OffTarget-MPNN (SE(3) QuADMET-Former + ProteinMPNN + Prefix-Causal GPT)`
* **Authors:** `Martin Schwill`
* **Contact Email:** `Schwill84@gmail.com`
* **Paper / Preprint URL:** `https://doi.org/10.26434/chemrxiv-2026-XXXXX` *(insert live ChemRxiv DOI)*
* **GitHub Repository URL:** `https://github.com/<your-username>/off_trgt_mpnn`
* **Model Weights URL:** `https://huggingface.co/<your-username>/off-trgt-mpnn-v0.1-beta`
* **Number of Parameters:** `9,244,991`
* **Training Hardware:** `1x NVIDIA GB10 (aarch64, CUDA 13.0, BF16 mixed precision)`
* **External Data & Anti-Leakage Disclosure (Copy-Paste):**
  > Pretrained backbones: QuADMET-Former (QMugs DFT/E3FP, Zenodo 23537091) and frozen Vanilla ProteinMPNN (v_48_020.pt). Co-trained on 1,200 STRING-Leiden-stratified PLINDER Tier-A 3D pockets after strictly purging all 2,873 crystal complexes matching any molecule across all 22 TDC ADMET held-out test sets by canonical SMILES or 14-character connectivity InChIKey (`zero_tdc_test_leakage_verified = true`). Checkpoints selected strictly on `valid` loss across official TDC seeds 1, 2, 3, 4, 5.

---

## 4. Exact 5-Seed `mean ± SD` Values Across All 22 TDC ADMET Endpoints

{t1_md}

---

## 5. Raw Audit Files Staged in `TDC_LEADERBOARD_SUBMISSION/`
* `predictions/off_trgt_mpnn/seed_{{1..5}}/*_test_predictions.csv` & `.npy` — Per-molecule test-set predictions for all 22 endpoints × 5 seeds.
* `predictions/off_trgt_mpnn/seed_{{1..5}}/pytdc_submission_seed{{1..5}}.json` — Exact dictionaries passed to `admet_group.evaluate_many()`.
* `tdc_leaderboard_report.json` — Complete JSON report including both `OffTarget-MPNN` and `QuADMET-Former (Vanilla)` baseline metrics.
* `leakage_audit_report.json` — Machine-verifiable anti-leakage audit report.
"""
    (d / "GUIDE_05_TDC_LEADERBOARD_SUBMISSION.md").write_text(guide, encoding="utf-8")


def main() -> int:
    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    print("[12_stage_beta] Staging 00_MASTER_RELEASE_STRATEGY_AND_CHECKLIST.md ...")
    stage_00_master_guide()
    print("[12_stage_beta] Staging 01_chemrxiv_submission/ ...")
    stage_01_chemrxiv()
    print("[12_stage_beta] Staging 02_zenodo_html_local_studio/ ...")
    stage_02_zenodo_html_studio()
    print("[12_stage_beta] Staging 03_github_mit_code_repo/ ...")
    stage_03_github_repo()
    print("[12_stage_beta] Staging 04_huggingface_model_weights/ ...")
    stage_04_huggingface()
    print("[12_stage_beta] Staging 05_tdc_leaderboard_submission/ ...")
    stage_05_tdc_leaderboard()

    print(f"[12_stage_beta] Completed all 5 BETA release packages under {OUT_ROOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
