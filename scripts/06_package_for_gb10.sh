#!/usr/bin/env bash
# ==============================================================================
# Package off_trgt_mpnn + Pretrained Weights + Processed Datasets for NVIDIA GB10
#
# Creates a self-contained, SHA-256 verified archive ready to transfer via
# scp/rsync onto the NVIDIA GB10 (aarch64 + CUDA) machine:
#   dist/off_trgt_mpnn_gb10_bundle.tar.gz (+ .sha256)
# ==============================================================================
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

mkdir -p dist
BUNDLE="dist/off_trgt_mpnn_gb10_bundle.tar.gz"

echo "[06_package_for_gb10] Verifying staged pretrained checkpoints..."
if [ -x ".venv/bin/python" ]; then
    .venv/bin/python scripts/01_stage_and_verify_weights.py --verify-only
else
    python3 scripts/01_stage_and_verify_weights.py --verify-only
fi

echo "[06_package_for_gb10] Building portable bundle -> $BUNDLE ..."
tar -czf "$BUNDLE" \
    --exclude=".venv" \
    --exclude="dist" \
    --exclude="__pycache__" \
    --exclude=".pytest_cache" \
    --exclude="*.pyc" \
    --exclude=".DS_Store" \
    pyproject.toml \
    README.md \
    docs \
    configs \
    src \
    scripts \
    tests \
    weights \
    data_processed

shasum -a 256 "$BUNDLE" > "${BUNDLE}.sha256"
ls -lh "$BUNDLE" "${BUNDLE}.sha256"
cat "${BUNDLE}.sha256"
echo "[06_package_for_gb10] Done! Transfer to NVIDIA GB10 with:"
echo "  scp $BUNDLE ${BUNDLE}.sha256 <user>@<gb10-host>:~/"
