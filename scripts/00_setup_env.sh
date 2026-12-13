#!/usr/bin/env bash
# ==============================================================================
# off_trgt_mpnn Environment Setup Script
# Works on:
#   - macOS Apple Silicon (arm64, MPS + CPU)
#   - NVIDIA GB10 Grace-Blackwell Superchip (aarch64 + CUDA)
#   - Linux x86_64 + CUDA / CPU
#
# Usage:
#   ./scripts/00_setup_env.sh
#
# Note for NVIDIA GB10 (aarch64 + CUDA):
#   If installing fresh on GB10, install the matching CUDA PyTorch wheel first:
#     source .venv/bin/activate
#     pip install torch --index-url https://download.pytorch.org/whl/cu130
#   Then re-run ./scripts/00_setup_env.sh (existing torch build is preserved).
# ==============================================================================
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

PY="${PYTHON:-python3}"
echo "[00_setup_env] Creating/activating .venv in $REPO_DIR using $PY ..."
if [ ! -d ".venv" ]; then
    "$PY" -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -e ".[test,tdc]"
# Install PyTDC without legacy numpy<2 / pandas<2 metadata pins so Python 3.12-3.15 works cleanly
python -m pip install --no-deps PyTDC || echo "[00_setup_env] Warning: PyTDC install skipped; built-in TDC evaluator remains active."

# Install local proteinmpnn_encoder if sibling directory exists, otherwise vendored wrapper works standalone
SIBLING_PMPNN="$REPO_DIR/../algo_Protein_MPNN_Baker_protein_mpnn/proteinmpnn-encoder"
if [ -d "$SIBLING_PMPNN" ]; then
    python -m pip install -e "$SIBLING_PMPNN"
fi

python -c "
import sys, torch, numpy, rdkit
print('[00_setup_env] Python :', sys.version.split()[0])
print('[00_setup_env] PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| MPS:', torch.backends.mps.is_available())
print('[00_setup_env] NumPy  :', numpy.__version__, '| RDKit:', rdkit.__version__)
try:
    import tdc
    print('[00_setup_env] PyTDC  : available')
except Exception as e:
    print('[00_setup_env] PyTDC  : fallback mode (', e, ')')
"
