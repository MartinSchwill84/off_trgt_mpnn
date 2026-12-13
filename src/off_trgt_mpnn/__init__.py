"""OffTarget-MPNN (off_trgt_mpnn).

Unified SE(3) QuADMET-Former + Vanilla ProteinMPNN + Prefix-Causal GPT +
Contrastive Similarity & Imputation MLP for:
  1. SMILES -> Top-K off-target protein interaction pocket predictions, binding
     affinities (pKd/pKi/pIC50), STRING Leiden protein class, and ProteinMPNN
     pocket amino-acid sequences.
  2. SMILES -> Calibrated 22-endpoint Therapeutics Data Commons (TDC) ADMET
     benchmark predictions (with cross-modal 3D pocket transfer learning).
"""
from __future__ import annotations

__version__ = "0.1.0"
