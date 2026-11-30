#!/usr/bin/env python3
"""Audit exact immediate tactical outcomes for EXP-001 divergence actions.

This audit uses only the legal-action and transition rules in quoridor.engine.
It does not call advanced_ai, a heuristic evaluator, a neural network, or MCTS.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

from training.audit_divergence_action_outcome_attribution import (
    EXPECTED_PAIRS,
    action_payload,
    first_divergence,
    load_trajectories,
)
from training.audit_first_divergence_actor_attribution import fingerprint
from quoridor.engine import apply_move, legal_pawn_moves
from quoridor.neural_ai.encoder import (
    apply_action_index,
    encode_state,
    legal_action_indices,
)

EXPECTED_STATES = 15
EXPECTED_ACTIONS = 30


def immediate_winning_moves(state, player: int) -> list[tuple[int, int]]:
    """Return legal pawn destinations that win immediately for player."""
    if state.winner is not None or state.current_player != player:
        return []
    wins = []
    goal_y = 0 if player == 0 else 8
    for destination in legal_pawn_moves(state, player):
        if destination[1] == goal_y:
            child = apply_move(state, destination, player)
            if child.winner == player:
                wins.append(destination)
    return sorted(wins, key=lambda p: (p[1], p[0]))


def inspect_observed_action(state, action_index: int, actor: int) -> dict:
    child = apply_action_index(state, action_index)
    result = {
        "action_index": action_index,
        "action": action_payload(action_index),
        "terminal_after_action": child.winner is not None,
        "winner_after_action": child.winner,
        "opponent_legal_replies": 0,
        "opponent_immediate_winning_replies": [],
        "replies_after_which_actor_has_immediate_win": 0,
        "replies_after_which_actor_has_no_immediate_win": 0,
        "actor_immediate_wins_by_opponent_reply": [],
        "all_opponent_replies_allow_actor_immediate_win": False,
        "opponent_can_win_immediately": False,
        "tactical_status": None,
    }

    if child.winner == actor:
        result["tactical_status"] = "observed_action_wins_immediately"
        return result
    if child.winner == 1 - actor:
        result["tactical_status"] = "observed_action_loses_immediately"
        return result

    opponent = 1 - actor
    replies = legal_action_indices(child)
    result["opponent_legal_replies"] = len(replies)
    if not replies:
        raise ValueError(
            f"Non-terminal state has no legal opponent reply: ply={child.ply}"
        )

    winning_replies = []
    actor_win_replies = []
    actor_no_win_replies = []

    for reply_index in replies:
        reply_state = apply_action_index(child, reply_index)
        reply_info = {
            "action_index": reply_index,
            "action": action_payload(reply_index),
        }

        if reply_state.winner == opponent:
            winning_replies.append(reply_info)
            continue
        if reply_state.winner == actor:
            # This should not occur on an opponent turn, but keep the
            # transition semantics explicit rather than silently accepting it.
            raise ValueError("Opponent transition unexpectedly awards actor a win")

        wins = immediate_winning_moves(reply_state, actor)
        if wins:
            actor_win_replies.append({
                **reply_info,
                "actor_immediate_winning_destinations": [list(p) for p in wins],
            })
        else:
            actor_no_win_replies.append(reply_info)

    result["opponent_immediate_winning_replies"] = winning_replies
    result["replies_after_which_actor_has_immediate_win"] = len(actor_win_replies)
    result["replies_after_which_actor_has_no_immediate_win"] = len(actor_no_win_replies)
    result["actor_immediate_wins_by_opponent_reply"] = actor_win_replies
    result["opponent_can_win_immediately"] = bool(winning_replies)
    result["all_opponent_replies_allow_actor_immediate_win"] = (
        not winning_replies and not actor_no_win_replies
    )

    if winning_replies:
        result["tactical_status"] = "opponent_has_immediate_winning_reply"
    elif not actor_no_win_replies:
        result["tactical_status"] = "actor_can_force_immediate_win_after_any_reply"
    elif actor_win_replies:
        result["tactical_status"] = "actor_immediate_win_depends_on_opponent_reply"
    else:
        result["tactical_status"] = "no_immediate_win_proven_within_horizon"
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path,
        default=Path("data/experiments/exp_001/heuristic_decisive_games.jsonl"),
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("data/diagnostics/independent_tactical_proof/run_001"),
    )
    args = parser.parse_args()

    if not args.dataset.is_file():
        parser.error(f"Dataset missing: {args.dataset}")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error(f"Output directory is not empty: {args.output_dir}")

    started = time.perf_counter()
    dataset_sha, games, conflicts, transition_count = load_trajectories(args.dataset)

    states = {}
    pair_count = 0
    for _, rows in sorted(conflicts.items()):
        positives = [row for row in rows if row["target"] == 1]
        negatives = [row for row in rows if row["target"] == -1]
        for positive in positives:
            for negative in negatives:
                _, state, positive_action, negative_action = first_divergence(
                    positive, negative
                )
                fp = fingerprint(encode_state(state))
                item = states.setdefault(fp, {
                    "state": state,
                    "actor": state.current_player,
                    "action_labels": defaultdict(set),
                })
                if item["actor"] != state.current_player:
                    raise ValueError("Divergence state has inconsistent actor")
                item["action_labels"][positive_action].add("positive")
                item["action_labels"][negative_action].add("negative")
                pair_count += 1

    if pair_count != EXPECTED_PAIRS:
        raise ValueError(f"Expected {EXPECTED_PAIRS} pairs, got {pair_count}")
    if len(states) != EXPECTED_STATES:
        raise ValueError(f"Expected {EXPECTED_STATES} states, got {len(states)}")
    action_count = sum(len(item["action_labels"]) for item in states.values())
    if action_count != EXPECTED_ACTIONS:
        raise ValueError(f"Expected {EXPECTED_ACTIONS} actions, got {action_count}")

    state_results = []
    action_status_counts = defaultdict(int)
    label_status_counts = {
        "positive": defaultdict(int),
        "negative": defaultdict(int),
    }
    total_opponent_replies = 0

    for fp, item in sorted(states.items()):
        state = item["state"]
        actor = item["actor"]
        legal = set(legal_action_indices(state))
        observed = sorted(item["action_labels"])
        if not set(observed).issubset(legal):
            raise ValueError(f"Observed illegal action at state {fp}")

        action_results = []
        for action_index in observed:
            result = inspect_observed_action(state, action_index, actor)
            result["trajectory_outcome_labels"] = sorted(
                item["action_labels"][action_index]
            )
            action_results.append(result)
            action_status_counts[result["tactical_status"]] += 1
            total_opponent_replies += result["opponent_legal_replies"]
            for label in item["action_labels"][action_index]:
                label_status_counts[label][result["tactical_status"]] += 1

        state_results.append({
            "divergence_state_fingerprint": fp,
            "divergence_ply": state.ply,
            "actor_player": actor,
            "observed_action_count": len(observed),
            "legal_action_count_at_divergence": len(legal),
            "actions": action_results,
        })

    summary = {
        "experiment": "independent_tactical_proof_audit",
        "dataset": str(args.dataset),
        "dataset_sha256": dataset_sha,
        "integrity": {
            "games": len(games),
            "records_and_verified_transitions": transition_count,
            "conflicting_root_states": len(conflicts),
            "cross_outcome_pairs": pair_count,
            "unique_divergence_states": len(states),
            "unique_observed_actions": action_count,
            "all_observed_actions_legal_at_divergence": True,
            "dataset_sha256_matches_pinned_source": True,
        },
        "method": {
            "rules_source": "quoridor.engine legal pawn moves, legal walls, and state transitions via neural_ai.encoder action adapter",
            "search_scope": (
                "Apply the observed action; enumerate every legal opponent reply; "
                "for each non-terminal reply, test every legal actor pawn move for "
                "an immediate goal-row win."
            ),
            "opponent_replies_are_exhaustive": True,
            "actor_immediate_win_check_is_exhaustive_over_legal_pawn_moves": True,
            "advanced_ai_used": False,
            "static_evaluation_used": False,
            "neural_network_or_checkpoint_used": False,
            "mcts_used": False,
            "wall_candidate_pruning_used": False,
            "trajectory_label_is_not_treated_as_tactical_ground_truth": True,
        },
        "action_tactical_status_counts": dict(sorted(action_status_counts.items())),
        "label_status_counts": {
            label: dict(sorted(counts.items()))
            for label, counts in label_status_counts.items()
        },
        "total_opponent_legal_replies_examined": total_opponent_replies,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "interpretation_limits": [
            "This proves only immediate wins or immediate winning opportunities within the tested action-reply-action horizon.",
            "No immediate win found does not prove a forced loss, a draw, or strategic inferiority.",
            "The audit uses the project's engine rules; it is independent of advanced_ai heuristics, not an independent reimplementation of Quoridor rules.",
            "The 15 divergence states are a small, selected cohort, not a representative sample of all positions.",
            "The same observed action can occur in both positive and negative trajectory groups; labels are descriptive memberships, not action-quality ground truth.",
        ],
        "per_state": state_results,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "summary.json"
    output_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "output": str(output_path),
        "integrity": summary["integrity"],
        "action_tactical_status_counts": summary["action_tactical_status_counts"],
        "total_opponent_legal_replies_examined": total_opponent_replies,
        "elapsed_seconds": summary["elapsed_seconds"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
