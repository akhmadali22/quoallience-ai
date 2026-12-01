# Tactical Value Recognition Audit

## Purpose

Measure whether the frozen incumbent and EXP-001R candidate value heads recognize the exact immediate tactical vulnerabilities exposed by the observed actions at the 15 EXP-001 first-divergence states.

This follows the independent tactical proof and historical exploitation audits. It does not use the heuristic minimax evaluator.

## Frozen inputs

- Dataset: `data/experiments/exp_001/heuristic_decisive_games.jsonl`
- Expected SHA-256: `d9e027c3e4537146dcfa7368baee0ccc01be4fbc067bff01f36fc50f859437b9`
- Expected cohort: 50 games, 3,780 transitions, 19,516 cross-outcome pairs, 15 divergence states, 30 unique observed actions.
- Incumbent: `models/checkpoints/neural_v1.pt`
- Candidate: `models/checkpoints/exp_001r_vonly_strict.pt`

Checkpoint hashes are calculated and included in the output. No hard-coded checkpoint hash is assumed by this audit.

## Measurements

For every divergence state:

1. Evaluate the state before the observed action. This is the value from the acting player's perspective.
2. Apply each unique observed action.
3. Enumerate every legal opponent reply from the resulting state.
4. Record any reply that immediately wins according to the engine.
5. For non-terminal children, evaluate the child state. Its side-to-move is now the opponent.
6. Retain both the raw opponent-to-move value and its sign-converted value from the original actor's perspective.

When an immediate winning reply exists, the expected value sign is positive for the opponent-to-move state and negative from the original actor's perspective. For actions with no immediate winning reply found, the audit makes no sign-based strategic judgment.

## Run

```bash
bash training/run_tactical_value_recognition_audit.sh
```

Optional arguments are forwarded to the Python module, for example:

```bash
bash training/run_tactical_value_recognition_audit.sh --device cpu --threads 1
```

Output:

```
data/diagnostics/tactical_value_recognition/run_001/summary.json
```

The output includes both checkpoint SHA-256 values, per-state/action predictions, exact immediate-winning-reply lists, trajectory-membership counts, aggregate sign recognition on proven immediate wins, and candidate-minus-incumbent value deltas.

## Interpretation limits

- The 15 states and 30 actions are a selected cohort from one 50-game heuristic dataset.
- The same state-action can appear in both positive and negative trajectory groups. Final trajectory labels are not local action-quality labels.
- A proven immediate winning reply is exact within the one-reply horizon. No winning reply found is not proof that an action is safe or strategically good.
- Neural values are predictions, not exact outcomes. Recognition accuracy is reported only for actions with a proven immediate winning reply.
- This is an inference-only diagnostic. It does not train, alter, or write either checkpoint and does not use MCTS, PUCT, `advanced_ai.py`, or a heuristic evaluator.
