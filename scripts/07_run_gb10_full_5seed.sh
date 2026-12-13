#!/usr/bin/env bash
# ==============================================================================
# Turnkey 5-Seed Production Training & TDC Leaderboard Benchmark on NVIDIA GB10
#
# Runs:
#   1. SHA-256 verification of ProteinMPNN & QuADMET-Former weights
#   2. Full 5-seed (seeds 1..5) training of OffTarget-MPNN (BF16 CUDA)
#   3. Full 5-seed (seeds 1..5) training of Vanilla QuADMET-Former baseline
#   4. Official 5-seed TDC ADMET Group evaluation + submission artifact export
# ==============================================================================
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

# shellcheck disable=SC1091
source .venv/bin/activate

echo "[GB10 Run] 1/4 Verifying pretrained checkpoint SHA-256 checksums..."
python scripts/01_stage_and_verify_weights.py --verify-only

echo "[GB10 Run] 2/4 Training OffTarget-MPNN across official TDC seeds 1 2 3 4 5..."
python scripts/03_train_off_trgt_mpnn.py \
    --config configs/default_gb10.json \
    --model-type off_trgt_mpnn \
    --device cuda \
    --seeds 1 2 3 4 5

echo "[GB10 Run] 3/4 Training Vanilla QuADMET-Former baseline across seeds 1 2 3 4 5..."
python scripts/03_train_off_trgt_mpnn.py \
    --config configs/default_gb10.json \
    --model-type quadmet_vanilla \
    --device cuda \
    --seeds 1 2 3 4 5

echo "[GB10 Run] 4/4 Running official 5-seed TDC Leaderboard evaluation & report..."
python scripts/04_benchmark_tdc_leaderboard.py \
    --models off_trgt_mpnn quadmet_vanilla \
    --seeds 1 2 3 4 5 \
    --device cuda

echo "[GB10 Run] COMPLETE! Leaderboard comparison: predictions/TDC_BENCHMARK_COMPARISON.md"
