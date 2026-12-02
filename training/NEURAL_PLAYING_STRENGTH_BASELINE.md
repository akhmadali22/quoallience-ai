# Neural AI Playing-Strength Baseline

This is the first direct baseline of the incumbent checkpoint against
`quoridor.advanced_ai` using the same MCTS configuration as the Vue/FastAPI
production game path.

## Run

```bash
bash training/run_neural_baseline_vs_advanced.sh
```

Defaults:
- Checkpoint: `models/checkpoints/neural_v1.pt`
- Neural MCTS: 64 simulations, c_puct=1.5
- Progressive widening: enabled, 8 initial wall candidates
- Root noise: disabled
- Experimental category/repetition/progress/wall-ranking adjustments: disabled
- Advanced AI: 0.5 second time limit, max depth 5
- 10 paired seeds, both seats per seed (20 games)
- CPU; max 200 plies per game

Optional overrides: `PAIRS`, `SEED`, `DEVICE`, `MAX_PLIES`,
`HEURISTIC_TIME_LIMIT`, `HEURISTIC_MAX_DEPTH`, `CHECKPOINT`, and `OUT`.

The report records checkpoint SHA-256, every move, MCTS root statistics,
wall/pawn visit ratios, route-distance deltas, heuristic depth/time/nodes,
seat-paired results, and overall score rate.

## Interpretation

This measures the incumbent against this specific heuristic opponent. It is
not a general Elo estimate or a compute-matched comparison. A 20-game result
is a baseline and diagnostic sample, not proof of broad playing strength.

The evaluator's legacy behavior remains unchanged unless
`--progressive-widening` is explicitly supplied. This preserves the
configuration of the November 19 pilot while allowing this production-config
baseline to match the Vue service.
