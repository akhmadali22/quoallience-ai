#!/usr/bin/env python3
"""Measure fixed-depth minimax ranking stability on EXP-001 divergence actions."""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections import Counter
from pathlib import Path

from training.audit_divergence_action_outcome_attribution import (
    EXPECTED_PAIRS,
    action_payload,
    first_divergence,
    load_trajectories,
)
from quoridor.advanced_ai import AIConfig, QuoridorAI, SearchTimeout
from quoridor.neural_ai.encoder import apply_action_index, encode_state
from training.audit_first_divergence_actor_attribution import fingerprint


DEPTHS = (2, 4, 6)
MAX_WALL_CANDIDATES = 8
TT_LIMIT = 50_000
EXPECTED_STATES = 15
EXPECTED_ACTIONS = 30


def evaluate_one(state, action_index: int, depth: int, time_limit: float) -> dict:
    """Use an isolated AI/cache for every action-depth cell."""
    config = AIConfig(
        time_limit=time_limit,
        max_depth=depth,
        max_wall_candidates=MAX_WALL_CANDIDATES,
        transposition_table_limit=TT_LIMIT,
    )
    ai = QuoridorAI(config)
    ai.root_player = state.current_player
    ai.root_ply = state.ply
    ai.deadline = time.monotonic() + time_limit
    child = apply_action_index(state, action_index)
    started = time.perf_counter()
    try:
        score = ai._minimax(child, depth, -math.inf, math.inf)
    except SearchTimeout as exc:
        raise RuntimeError(
            f"Timeout: state_ply={state.ply}, action={action_index}, depth={depth}; "
            "audit aborted, partial depth results are not accepted."
        ) from exc
    return {
        "score_actor_perspective": float(score),
        "terminal_after_forced_action": child.winner is not None,
        "nodes": ai.nodes,
        "transposition_entries": len(ai.transposition_table),
        "elapsed_seconds": round(time.perf_counter() - started, 4),
    }


def rank_label(delta: float) -> str:
    if delta > 1e-9:
        return "positive_action_higher_for_actor"
    if delta < -1e-9:
        return "negative_action_higher_for_actor"
    return "tie"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path,
        default=Path("data/experiments/exp_001/heuristic_decisive_games.jsonl"))
    parser.add_argument("--output-dir", type=Path,
        default=Path("data/diagnostics/evaluator_robustness_depth_sensitivity/run_001"))
    parser.add_argument("--time-limit", type=float, default=3600.0,
        help="Safety deadline per action-depth evaluation (seconds).")
    args = parser.parse_args()
    if not args.dataset.is_file():
        parser.error(f"Dataset missing: {args.dataset}")
    if args.time_limit <= 0:
        parser.error("--time-limit must be positive")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error(f"Output directory is not empty: {args.output_dir}")

    started = time.perf_counter()
    dataset_sha, games, conflicts, transition_count = load_trajectories(args.dataset)
    states: dict[str, dict] = {}
    pair_count = 0

    for _, rows in sorted(conflicts.items()):
        positives = [row for row in rows if row["target"] == 1]
        negatives = [row for row in rows if row["target"] == -1]
        for positive in positives:
            for negative in negatives:
                _, state, pos_action, neg_action = first_divergence(positive, negative)
                fp = fingerprint(encode_state(state))
                item = states.setdefault(fp, {
                    "state": state,
                    "positive_action_indices": set(),
                    "negative_action_indices": set(),
                    "observed_action_pairs": set(),
                    "actor_player": state.current_player,
                })
                if item["actor_player"] != state.current_player:
                    raise ValueError("Divergence fingerprint has inconsistent actor")
                item["positive_action_indices"].add(pos_action)
                item["negative_action_indices"].add(neg_action)
                item["observed_action_pairs"].add((pos_action, neg_action))
                pair_count += 1

    if pair_count != EXPECTED_PAIRS:
        raise ValueError(f"Expected {EXPECTED_PAIRS} pairs, got {pair_count}")
    if len(states) != EXPECTED_STATES:
        raise ValueError(f"Expected {EXPECTED_STATES} divergence states, got {len(states)}")
    unique_action_count = sum(
        len(r["positive_action_indices"] | r["negative_action_indices"])
        for r in states.values()
    )
    if unique_action_count != EXPECTED_ACTIONS:
        raise ValueError(f"Expected {EXPECTED_ACTIONS} unique observed actions, got {unique_action_count}")

    state_results = []
    all_deltas = {depth: [] for depth in DEPTHS}
    rank_counts = {depth: Counter() for depth in DEPTHS}
    total_evaluations = 0
    total_comparisons = 0

    for fp, item in sorted(states.items()):
        pos_actions = sorted(item["positive_action_indices"])
        neg_actions = sorted(item["negative_action_indices"])
        actions = sorted(set(pos_actions) | set(neg_actions))
        if not pos_actions or not neg_actions:
            raise ValueError(f"Missing an outcome class at divergence state: {fp}")

        action_evaluations = {depth: {} for depth in DEPTHS}
        for depth in DEPTHS:
            for action_index in actions:
                action_evaluations[depth][action_index] = evaluate_one(
                    item["state"], action_index, depth, args.time_limit
                )
                total_evaluations += 1

        comparisons = []
        for pos_action, neg_action in sorted(item["observed_action_pairs"]):
                comparison_by_depth = {}
                for depth in DEPTHS:
                    pos_eval = action_evaluations[depth][pos_action]
                    neg_eval = action_evaluations[depth][neg_action]
                    delta = pos_eval["score_actor_perspective"] - neg_eval["score_actor_perspective"]
                    ranking = rank_label(delta)
                    all_deltas[depth].append(delta)
                    rank_counts[depth][ranking] += 1
                    comparison_by_depth[str(depth)] = {
                        "positive_score_actor_perspective": pos_eval["score_actor_perspective"],
                        "negative_score_actor_perspective": neg_eval["score_actor_perspective"],
                        "positive_minus_negative_score_actor_perspective": delta,
                        "ranking": ranking,
                    }
                rankings = [comparison_by_depth[str(depth)]["ranking"] for depth in DEPTHS]
                non_tie = [ranking for ranking in rankings if ranking != "tie"]
                comparisons.append({
                    "positive_action_index": pos_action,
                    "negative_action_index": neg_action,
                    "positive_action": action_payload(pos_action),
                    "negative_action": action_payload(neg_action),
                    "by_depth": comparison_by_depth,
                    "ranking_sequence_depth_2_4_6": rankings,
                    "ranking_stable_across_non_tied_depths": len(set(non_tie)) <= 1,
                    "has_any_tie": "tie" in rankings,
                })
                total_comparisons += 1

        state_results.append({
            "divergence_state_fingerprint": fp,
            "divergence_ply": item["state"].ply,
            "actor_player": item["actor_player"],
            "positive_action_indices": pos_actions,
            "negative_action_indices": neg_actions,
            "unique_observed_action_count": len(actions),
            "unique_positive_negative_action_comparisons": len(comparisons),
            "action_evaluations_by_depth": {
                str(depth): {
                    str(action): action_evaluations[depth][action]
                    for action in actions
                }
                for depth in DEPTHS
            },
            "comparisons": comparisons,
        })

    flat_comparisons = [
        comparison
        for state_result in state_results
        for comparison in state_result["comparisons"]
    ]
    transitions = []
    for left, right in zip(DEPTHS, DEPTHS[1:]):
        changed = sum(
            row["by_depth"][str(left)]["ranking"] != row["by_depth"][str(right)]["ranking"]
            for row in flat_comparisons
        )
        transitions.append({
            "from_depth": left,
            "to_depth": right,
            "ranking_reversals_or_tie_changes": changed,
            "comparison_count": len(flat_comparisons),
        })

    stable_count = sum(
        row["ranking_stable_across_non_tied_depths"] for row in flat_comparisons
    )
    stable_state_count = sum(
        all(row["ranking_stable_across_non_tied_depths"] for row in state["comparisons"])
        for state in state_results
    )
    summary = {
        "experiment": "evaluator_robustness_depth_sensitivity_audit",
        "dataset": str(args.dataset),
        "dataset_sha256": dataset_sha,
        "integrity": {
            "games": len(games),
            "records_and_verified_transitions": transition_count,
            "conflicting_root_states": len(conflicts),
            "cross_outcome_pairs": pair_count,
            "unique_divergence_states": len(states),
            "unique_observed_actions": sum(
                len(r["positive_action_indices"] | r["negative_action_indices"])
                for r in states.values()
            ),
            "action_depth_evaluations": total_evaluations,
            "unique_observed_positive_negative_action_pairs": total_comparisons,
            "all_states_reconstructed_from_common_prefix": True,
            "dataset_sha256_matches_pinned_source": True,
        },
        "method": {
            "depths_after_forced_action": list(DEPTHS),
            "depth_definition": "The observed divergent action is applied first; minimax then searches the child state for the listed number of plies.",
            "evaluator": "quoridor.advanced_ai.QuoridorAI._minimax with existing static evaluation and deterministic path-based wall candidate generation",
            "max_wall_candidates_per_node": MAX_WALL_CANDIDATES,
            "transposition_table_limit": TT_LIMIT,
            "isolation": "A fresh AI instance, transposition table, and caches are used for every individual action-depth evaluation. No deeper result can leak into a shallower search.",
            "perspective": "Scores are reported from the divergence actor's perspective, so positive-minus-negative > 0 means the positive-trajectory action is preferred by the actor.",
            "time_limit_seconds_per_action_depth": args.time_limit,
            "timeout_policy": "Any timeout aborts the complete run; no partial or mixed-depth report is written.",
            "checkpoint_or_training_used": False,
            "source_files_modified": False,
        },
        "ranking_counts_by_depth": {
            str(depth): dict(rank_counts[depth]) for depth in DEPTHS
        },
        "ranking_transition_sensitivity": transitions,
        "comparisons_stable_across_non_tied_depths": stable_count,
        "comparisons_total": len(flat_comparisons),
        "stable_comparison_pct": 100.0 * stable_count / len(flat_comparisons),
        "states_with_all_comparisons_stable": stable_state_count,
        "states_total": len(state_results),
        "stable_state_pct": 100.0 * stable_state_count / len(state_results),
        "score_delta_summary_by_depth": {
            str(depth): {
                "mean": statistics.mean(all_deltas[depth]),
                "median": statistics.median(all_deltas[depth]),
                "mean_absolute": statistics.mean(abs(x) for x in all_deltas[depth]),
            }
            for depth in DEPTHS
        },
        "limitations": [
            "Depth stability is not evidence that the heuristic evaluator is objectively correct.",
            "The evaluator shares static evaluation and candidate-wall generation with advanced_ai and is not independent of the historical teacher.",
            "Wall candidates remain pruned to at most eight per node; the search is not exhaustive.",
            "Only distinct positive/negative action pairs actually observed in trajectory pairs are compared; Cartesian combinations not observed in the dataset are not invented, and unobserved legal actions are not ranked.",
            "There are only 15 unique divergence states. Repeated trajectory-pair rows are not treated as independent samples.",
            "Depth changes can alter both horizon and search tree; ranking reversals indicate sensitivity, not necessarily an implementation defect.",
        ],
        "per_state": state_results,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        key: summary[key] for key in (
            "integrity", "ranking_counts_by_depth", "ranking_transition_sensitivity",
            "comparisons_stable_across_non_tied_depths", "comparisons_total",
            "stable_comparison_pct", "states_with_all_comparisons_stable", "states_total", "stable_state_pct",
            "score_delta_summary_by_depth", "elapsed_seconds",
        )
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
