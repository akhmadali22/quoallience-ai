#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

python -m training.audit_evaluator_robustness_depth_sensitivity \
  --dataset data/experiments/exp_001/heuristic_decisive_games.jsonl \
  --output-dir data/diagnostics/evaluator_robustness_depth_sensitivity/run_001 \
  "$@"
