#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python}"
CHECKPOINT="${CHECKPOINT:-models/checkpoints/neural_v1.pt}"
DEVICE="${DEVICE:-cpu}"
SIMULATIONS="${SIMULATIONS:-64}"
POSITIONS="${POSITIONS:-12}"
SEED="${SEED:-20261201}"
MAX_PLY="${MAX_PLY:-36}"
OUTPUT="${OUTPUT:-data/diagnostics/mcts_baseline_profile/run_001/summary.json}"
"$PYTHON" -m training.audit_mcts_baseline_profile \
  --checkpoint "$CHECKPOINT" --device "$DEVICE" \
  --simulations "$SIMULATIONS" --positions "$POSITIONS" \
  --seed "$SEED" --max-ply "$MAX_PLY" --output "$OUTPUT"
