# Independent Tactical Proof Audit

## Purpose

Check whether the 30 observed actions at the 15 EXP-001 first-divergence states expose immediate tactical wins or immediate tactical vulnerabilities under the actual Quoridor rules.

This is the next validation step after the evaluator depth-sensitivity audit. It deliberately avoids the shared heuristic evaluator problem.

## Frozen scope

- Dataset: `data/experiments/exp_001/heuristic_decisive_games.jsonl`
- Expected SHA-256: `d9e027c3e4537146dcfa7368baee0ccc01be4fbc067bff01f36fc50f859437b9`
- Expected cohort: 50 games, 3,780 transitions, 19,516 cross-outcome pairs, 15 unique divergence states, 30 unique observed actions.
- Only actions actually observed in the trajectory pairs are evaluated.

## Exact tactical procedure

For each unique divergence state and each observed action:

1. Apply the observed action.
2. If it immediately ends the game, record the winner.
3. Otherwise enumerate **every legal opponent reply**, including every legal wall and pawn move.
4. Record every opponent reply that immediately wins the game.
5. For each non-terminal opponent reply, enumerate every legal pawn move for the original actor and check whether any move reaches the actor's goal row and wins immediately.

No static score is assigned. No heuristic ranking is produced.

## Tactical status definitions

- `observed_action_wins_immediately`: the observed action itself wins.
- `observed_action_loses_immediately`: the transition itself awards a win to the opponent (defensive integrity check).
- `opponent_has_immediate_winning_reply`: at least one legal opponent reply wins immediately.
- `actor_can_force_immediate_win_after_any_reply`: every legal opponent reply is non-terminal and leaves the actor an immediate winning move.
- `actor_immediate_win_depends_on_opponent_reply`: some, but not all, non-terminal opponent replies leave an immediate actor win, and no opponent reply wins immediately.
- `no_immediate_win_proven_within_horizon`: none of the above tactical proofs applies.

The last status is deliberately not called a loss or a bad move. It means this shallow proof procedure found no immediate win.

## Run

```bash
bash training/run_independent_tactical_proof_audit.sh
```

Output:

```
data/diagnostics/independent_tactical_proof/run_001/summary.json
```

## Independence and limits

- Uses `quoridor.engine` legal-action and transition rules only.
- Reconstructs the pinned dataset locally; it does not import other audit/training modules or load a model/checkpoint.
- Does not import or call `advanced_ai.py`.
- Does not use static evaluation, candidate-wall pruning, neural checkpoints, training, or MCTS.
- Opponent replies and actor immediate pawn wins are exhaustive within this horizon.
- This is independent of the previous heuristic evaluator, **not** an independent reimplementation of Quoridor rules.
- Failure to find an immediate win is not proof of a forced loss, draw, or strategic inferiority.
- The 15 states are a selected cohort. The 19,516 trajectory-pair count is not an independent sample size.
- An action can appear in both positive and negative trajectory groups. Outcome labels are retained as descriptive memberships only, not treated as tactical ground truth.

No model, checkpoint, production AI behavior, PUCT, loss, value target, or training data is changed.
