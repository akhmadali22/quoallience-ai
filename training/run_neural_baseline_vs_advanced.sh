#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-.venv/bin/python}"
if [[ ! -x "$PYTHON" ]]; then PYTHON=python; fi

CHECKPOINT="${CHECKPOINT:-models/checkpoints/neural_v1.pt}"
PAIRS="${PAIRS:-10}"
SEED="${SEED:-20261202}"
DEVICE="${DEVICE:-cpu}"
MAX_PLIES="${MAX_PLIES:-200}"
HEURISTIC_TIME_LIMIT="${HEURISTIC_TIME_LIMIT:-0.5}"
HEURISTIC_MAX_DEPTH="${HEURISTIC_MAX_DEPTH:-5}"
OUT="${OUT:-data/diagnostics/neural_baseline_vs_advanced_20261202}"
mkdir -p "$OUT"

"$PYTHON" -m training.evaluate_mcts_vs_advanced_heuristic "$CHECKPOINT" \
  --label incumbent_production_config \
  --budget 64 \
  --pairs "$PAIRS" \
  --seed "$SEED" \
  --max-plies "$MAX_PLIES" \
  --device "$DEVICE" \
  --heuristic-time-limit "$HEURISTIC_TIME_LIMIT" \
  --heuristic-max-depth "$HEURISTIC_MAX_DEPTH" \
  --progressive-widening \
  --output "$OUT/baseline_budget_64.json"

echo "Baseline report: $OUT/baseline_budget_64.json"
