# License Audit & Third-Party Notices (`off_trgt_mpnn`)

`off_trgt_mpnn` software source code is released under the **MIT License** (`LICENSE`).
Trained model weights, processed benchmark splits, CSV figure traces, and documentation
archives distributed via Zenodo are released under **CC-BY-4.0** (compatible with all
upstream data licenses below).

---

## 1. Vendored & Pretrained Model Components

| Component | Upstream Source | License | Compatibility & Attribution |
|---|---|---|---|
| **ProteinMPNN** (`protein_mpnn_utils.py`, `v_48_020.pt`, `v_48_002.pt`) | Dauparas et al., *Science* 378, 49–56 (2022); `github.com/dauparas/ProteinMPNN` | **MIT License** | Fully permissive; copyright & MIT notice retained. |
| **Graph Protein Design utilities** (referenced in `protein_mpnn_utils.py`) | Ingraham et al., *NeurIPS* 32 (2019); `github.com/jingraham/neurips19-graph-protein-design` | **MIT License** | Fully permissive; attribution retained. |
| **TorchMD-NET (`TorchMD_ET`) & QuADMET-Former** (`dipole_moment_e3fp_hl_gap_total_energy_lowdin.ckpt`) | Thölke & De Fabritiis, *ICLR* (2022) `github.com/torchmd/torchmd-net`; `QuADMET-Former` Zenodo archive | **MIT License** (code) / **CC-BY-4.0** (weights) | Pure-PyTorch reimplementation of `TorchMD_ET` loading official QMugs/E3FP pretrained weights. |

---

## 2. Scientific Datasets & Ontologies

| Dataset / Resource | Citation / Provider | License | Usage in `off_trgt_mpnn` |
|---|---|---|---|
| **Therapeutics Data Commons (TDC) ADMET Benchmark Group** | Huang et al., *NeurIPS Datasets & Benchmarks* (2021); `tdcommons.ai` | **MIT** (`PyTDC`) / **CC-BY-4.0** (datasets) | 22-endpoint official 5-seed scaffold-split ADMET training, validation, and held-out leaderboard evaluation. |
| **PLINDER** (Protein–Ligand Interactions Dataset & Evaluation Resource) | Durairaj et al., *bioRxiv / ICML* (2024); `github.com/plinder-org/plinder` | **Apache-2.0** (code) / **CC-BY-4.0** (data; RCSB PDB **CC0**) | 3D protein–ligand pocket extraction (`main_chain.pdb`, `ligand.sdf`, `pAffinity`), strictly filtered to remove all 2,873 TDC test overlaps. |
| **BindingDB** (`BindingDB_Kd`) | Gilson et al., *Nucleic Acids Res.* 44, D1045–D1053 (2016); `bindingdb.org` | **CC-BY-3.0 US** | External Pillar-2 off-target affinity correlation & binary off-target detection benchmark (purged of PLINDER train/val overlaps). |
| **Davis Human Kinase Selectivity Panel** (`DAVIS`) | Davis et al., *Nat. Biotechnol.* 29, 1046–1051 (2011) | Academic / BindingDB **CC-BY-3.0 US** | External human kinome quantitative $K_d$ selectivity validation across clinical kinase inhibitors. |
| **STRING Database** (Leiden Functional Clusters) | Szklarczyk et al., *Nucleic Acids Res.* 51, D638–D646 (2023); `string-db.org` | **CC-BY-4.0** | Functional biological stratification (`CL1`–`CL10`) for homogeneous pocket sampling and group-lifted imputation. |

---

## 3. Core Runtime Libraries

* **PyTorch** (`BSD-3-Clause`), **RDKit** (`BSD-3-Clause`), **NumPy** (`BSD-3-Clause`), **SciPy** (`BSD-3-Clause`), **scikit-learn** (`BSD-3-Clause`), **pandas** (`BSD-3-Clause`), **matplotlib** (`PSF/BSD-compatible`), **umap-learn** (`BSD-3-Clause`).
* Zero GPL / AGPL / proprietary dependencies are linked or bundled.
