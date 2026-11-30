# Evaluator Robustness and Search-Depth Sensitivity Audit

## Purpose

Test whether the observed positive-trajectory versus negative-trajectory action ranking at the 15 unique first-divergence states remains stable when the existing deterministic minimax evaluator searches deeper.

This is a robustness check of the reference evaluator, not a new source of ground truth.

## Frozen scope

- Dataset: `data/experiments/exp_001/heuristic_decisive_games.jsonl`
- Expected dataset SHA-256: `d9e027c3e4537146dcfa7368baee0ccc01be4fbc067bff01f36fc50f859437b9`
- 50 games, 3,780 transitions, 52 conflicting root states, 1,987 occurrences, 19,516 positive/negative trajectory pairs.
- 15 unique divergence states and 30 unique observed state-action evaluations.
- Only the two observed actions at each divergence state are compared.

## Method

For each of the 15 states, evaluate every unique observed action at search depths 2, 4, and 6 **after applying the forced observed action**. At each depth, compare only the distinct positive/negative action pairs that actually occur in the trajectory-pair data. A state may have multiple distinct observed actions in either outcome class, so the audit must not assume exactly one action per class or invent unobserved Cartesian combinations.

The audit calls the existing `QuoridorAI._minimax` implementation and preserves:
- `max_wall_candidates=8`
- transposition-table limit 50,000
- existing static evaluation and wall-candidate policy
- empty history

Each individual action-depth evaluation receives a fresh `QuoridorAI` instance and fresh caches. This is important: a depth-6 transposition-table entry must not be reused by the depth-2 or depth-4 run. Scores are retained in the divergence actor's perspective.

A timeout aborts the whole run. The audit does not write partial results or silently mix completed depths.

## Run

```bash
bash training/run_evaluator_robustness_depth_sensitivity_audit.sh
```

Optional safety deadline override, in seconds per action-depth evaluation:

```bash
bash training/run_evaluator_robustness_depth_sensitivity_audit.sh --time-limit 7200
```

Output:

```
data/diagnostics/evaluator_robustness_depth_sensitivity/run_001/summary.json
```

## Read the results

- `ranking_counts_by_depth`: number of states where the positive action scores higher, negative action scores higher, or the two tie, from the actor's perspective.
- `ranking_transition_sensitivity`: number of positive/negative observed-action comparisons whose ranking changes between depths 2→4 and 4→6. A tie entering or leaving also counts as a change.
- `comparisons_stable_across_non_tied_depths`: pairwise action comparisons whose non-tied rankings do not contradict each other across all three depths.
- `states_with_all_comparisons_stable`: states for which every positive/negative action comparison is stable.
- `score_delta_summary_by_depth`: descriptive score-gap statistics. Mate-scale values can dominate means, so inspect medians and per-state rows as well.
- `per_state`: the action scores, node counts, timing, and ranking at each depth.

## Interpretation limits

1. Stable rankings mean only that this particular heuristic search is less sensitive to the tested horizons. They do not prove the ranking is correct.
2. The evaluator shares `advanced_ai` static evaluation and candidate-wall generation with the historical teacher.
3. Search is still approximate: at most eight candidate walls are considered per node, and only two observed actions are compared.
4. The sample is 15 unique states. The 19,516 trajectory-pair count is not an independent sample size and is not used for inference.
5. No model training, optimizer, loss, target, checkpoint, replay, PUCT, or production AI code is changed by this audit.
