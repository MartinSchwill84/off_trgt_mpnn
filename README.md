<p align="center">
  <img src="assets/off_trgt_mpnn_logo.jpeg" alt="OffTarget-MPNN Logo" width="160" />
</p>

# OffTarget-MPNN (`off_trgt_mpnn`)

**Exploratory off-target prediction for small molecule compounds for human safety prediction in SE(3) Equivariant MPNN Transformer**  
**Author:** Martin Schwill (`Schwill84@gmail.com`) · 2026 · **License:** MIT

[ChemRxiv preprint](https://chemrxiv.org/doi/full/10.26434/chemrxiv.15014011/v1) (pre-review, December 2026)

<p align="center">
  <a href="https://chemrxiv.org/doi/full/10.26434/chemrxiv.15014011/v1">
    <img src="https://img.shields.io/badge/ChemRxiv-10.26434%2Fchemrxiv.15014011-B31B1B?style=flat" alt="ChemRxiv Preprint" />
  </a>
  <a href="https://zenodo.org/records/25151781">
    <img src="https://img.shields.io/badge/Zenodo-25151781-024D88?style=flat&logo=zenodo&logoColor=white" alt="Zenodo Record" />
  </a>
  <a href="https://huggingface.co/MartinSchwill84/off_trgt_mpnn">
    <img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-off__trgt__mpnn-FFD21E?style=flat" alt="Hugging Face" />
  </a>
  <a href="https://github.com/MartinSchwill84/off_trgt_mpnn/blob/main/LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-blue?style=flat" alt="License: MIT" />
  </a>
  <a href="https://ko-fi.com/martinschwill84">
    <img src="https://img.shields.io/badge/Ko--fi-Support-FF5E5B?style=flat&logo=ko-fi&logoColor=white" alt="Ko-fi" />
  </a>
</p>

## Author

Martin Schwill · [Schwill84@gmail.com](mailto:Schwill84@gmail.com) · December 2026

## Links

- **Code repository (MIT):** [Source code on GitHub](https://github.com/MartinSchwill84/off_trgt_mpnn)
- **Model weights (MIT):** [Pretrained weights on Hugging Face](https://huggingface.co/MartinSchwill84/off_trgt_mpnn)
- **Zenodo Standalone HTML Local Studio Release:** [Zenodo record 25151781](https://zenodo.org/records/25151781)
- **Support:** [Ko-fi](https://ko-fi.com/martinschwill84)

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
> Schwill, M. (2026). *Exploratory off-target prediction for small molecule compounds for human safety prediction in SE(3) Equivariant MPNN Transformer.* ChemRxiv Preprint (`[[CHEMRXIV_DOI](https://chemrxiv.org/doi/full/10.26434/chemrxiv.15014011/v1)]`).
