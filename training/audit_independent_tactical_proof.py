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

import argparse
import hashlib
import json
import math
import struct
import time
from collections import defaultdict
from pathlib import Path

from quoridor.engine import (
    GameState, Wall, apply_move, validate_state, legal_pawn_moves,
)
from quoridor.neural_ai.encoder import (
    apply_action_index, decode_action, encode_state, legal_action_indices,
)

EXPECTED_DATASET_SHA256 = "d9e027c3e4537146dcfa7368baee0ccc01be4fbc067bff01f36fc50f859437b9"
EXPECTED_GAMES = 50
EXPECTED_RECORDS = 3780
EXPECTED_CONFLICT_STATES = 52
EXPECTED_CONFLICT_OCCURRENCES = 1987
EXPECTED_PAIRS = 19516


def fingerprint(encoded: list) -> str:
    digest = hashlib.sha256()

    def walk(value):
        if isinstance(value, list):
            for item in value:
                walk(item)
        else:
            number = float(value)
            if not math.isfinite(number):
                raise ValueError("Non-finite encoded state value")
            digest.update(struct.pack("<f", number))

    walk(encoded)
    return digest.hexdigest()


def action_payload(index: int) -> dict:
    kind, payload = decode_action(index)
    if kind == "move":
        return {"kind": "move", "destination": list(payload)}
    return {
        "kind": "wall", "orientation": payload.orientation,
        "x": payload.x, "y": payload.y,
    }


def same_state(a: GameState, b: GameState) -> bool:
    return (
        a.pawns == b.pawns
        and a.walls == b.walls
        and a.walls_remaining == b.walls_remaining
        and a.current_player == b.current_player
        and a.winner == b.winner
        and a.ply == b.ply
    )


def reconstruct_action(state, expected_next=None, expected_winner=None,
                       expected_terminal_ply=None):
    matches = []
    for index in legal_action_indices(state):
        child = apply_action_index(state, index)
        if expected_next is not None:
            matched = same_state(child, expected_next)
        else:
            matched = (
                child.winner is not None
                and child.winner == expected_winner
                and child.ply == expected_terminal_ply
            )
        if matched:
            matches.append((index, child))
    if len(matches) != 1:
        raise ValueError(
            f"Non-unique action reconstruction at ply {state.ply}: "
            f"{len(matches)} matches"
        )
    return matches[0]


def restore_encoded_state(row: dict) -> GameState:
    planes = row["state"]
    if len(planes) != 10 or any(
        len(plane) != 9 or any(len(line) != 9 for line in plane)
        for plane in planes
    ):
        raise ValueError("Encoded state must have shape 10x9x9")

    def one_hot_position(plane, name):
        found = [
            (x, y)
            for y, line in enumerate(plane)
            for x, value in enumerate(line)
            if value > 0.5
        ]
        if len(found) != 1:
            raise ValueError(f"{name} must contain one marker, found {len(found)}")
        return found[0]

    own = one_hot_position(planes[0], "own pawn plane")
    opponent = one_hot_position(planes[1], "opponent pawn plane")
    own_goal_rows = [
        y for y, line in enumerate(planes[2]) if all(v > 0.5 for v in line)
    ]
    opponent_goal_rows = [
        y for y, line in enumerate(planes[3]) if all(v > 0.5 for v in line)
    ]
    if own_goal_rows == [0] and opponent_goal_rows == [8]:
        player = 0
    elif own_goal_rows == [8] and opponent_goal_rows == [0]:
        player = 1
    else:
        raise ValueError("Cannot infer player identity from goal planes")
    if player != int(row["player"]):
        raise ValueError("Encoded side-to-move disagrees with record player")

    pawns = (own, opponent) if player == 0 else (opponent, own)
    walls = set()
    for y in range(9):
        for x in range(9):
            if planes[4][y][x] > 0.5:
                if x >= 8 or y >= 8:
                    raise ValueError("Horizontal wall marker outside 8x8 anchors")
                walls.add(Wall("H", x, y))
            if planes[5][y][x] > 0.5:
                if x >= 8 or y >= 8:
                    raise ValueError("Vertical wall marker outside 8x8 anchors")
                walls.add(Wall("V", x, y))

    own_walls = int(round(float(planes[6][0][0]) * 10))
    opp_walls = int(round(float(planes[7][0][0]) * 10))
    if not (0 <= own_walls <= 10 and 0 <= opp_walls <= 10):
        raise ValueError("Invalid remaining wall count")
    remaining = (
        (own_walls, opp_walls) if player == 0 else (opp_walls, own_walls)
    )
    ply = int(row["ply"])
    if abs(float(planes[9][0][0]) - min(ply, 200) / 200.0) > 1e-5:
        raise ValueError("Encoded ply disagrees with metadata")

    state = GameState(
        pawns=pawns, walls=frozenset(walls), walls_remaining=remaining,
        current_player=player, winner=None, ply=ply,
    )
    validate_state(state)
    rebuilt = encode_state(state)
    max_diff = max(
        abs(float(planes[c][y][x]) - float(rebuilt[c][y][x]))
        for c in range(10) for y in range(9) for x in range(9)
    )
    if max_diff > 1e-5:
        raise ValueError(f"Encoded state round-trip mismatch: {max_diff}")
    return state


def load_trajectories(dataset: Path):
    raw = dataset.read_bytes()
    dataset_sha = hashlib.sha256(raw).hexdigest()
    if dataset_sha != EXPECTED_DATASET_SHA256:
        raise ValueError(
            f"Dataset SHA mismatch: expected {EXPECTED_DATASET_SHA256}, got {dataset_sha}"
        )

    games = defaultdict(list)
    for line_number, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        required = {"state", "game_id", "ply", "player", "winner", "total_plies"}
        missing = required - record.keys()
        if missing:
            raise ValueError(f"Line {line_number}: missing fields {sorted(missing)}")
        state = restore_encoded_state({
            "state": record["state"], "player": record["player"], "ply": record["ply"],
        })
        games[int(record["game_id"])].append({
            "state": state,
            "fp": fingerprint(record["state"]),
            "game_id": int(record["game_id"]),
            "ply": int(record["ply"]),
            "player": int(record["player"]),
            "winner": int(record["winner"]),
            "total_plies": int(record["total_plies"]),
            "target": 1 if int(record["player"]) == int(record["winner"]) else -1,
        })

    by_state = defaultdict(list)
    transitions = 0
    for game_id, rows in games.items():
        rows.sort(key=lambda row: row["ply"])
        total, winner = rows[0]["total_plies"], rows[0]["winner"]
        if [row["ply"] for row in rows] != list(range(total)):
            raise ValueError(f"Game {game_id}: incomplete or non-contiguous plies")
        if any(
            row["total_plies"] != total or row["winner"] != winner
            for row in rows
        ):
            raise ValueError(f"Game {game_id}: inconsistent terminal metadata")
        for index, row in enumerate(rows):
            if index + 1 < len(rows):
                action, _ = reconstruct_action(
                    row["state"], expected_next=rows[index + 1]["state"]
                )
            else:
                action, child = reconstruct_action(
                    row["state"], expected_winner=winner,
                    expected_terminal_ply=total,
                )
                if child.winner != winner or child.ply != total:
                    raise ValueError(f"Game {game_id}: terminal mismatch")
            row["action"] = action
            transitions += 1
        for index, row in enumerate(rows):
            suffix = rows[index:]
            row["trajectory_actions"] = [item["action"] for item in suffix]
            row["trajectory_states"] = [item["state"] for item in suffix]
            by_state[row["fp"]].append(row)

    conflicts = {
        fp: sorted(rows, key=lambda row: (row["game_id"], row["ply"]))
        for fp, rows in by_state.items()
        if len({row["target"] for row in rows}) > 1
    }
    occurrences = sum(len(rows) for rows in conflicts.values())
    if (
        len(games), transitions, len(conflicts), occurrences
    ) != (
        EXPECTED_GAMES, EXPECTED_RECORDS,
        EXPECTED_CONFLICT_STATES, EXPECTED_CONFLICT_OCCURRENCES,
    ):
        raise ValueError("Frozen EXP-001 integrity cohort mismatch")
    return dataset_sha, games, conflicts, transitions


def first_divergence(positive: dict, negative: dict):
    positive_actions = positive["trajectory_actions"]
    negative_actions = negative["trajectory_actions"]
    limit = min(len(positive_actions), len(negative_actions))
    common = 0
    while (
        common < limit
        and positive_actions[common] == negative_actions[common]
    ):
        common += 1
    if common == limit or not same_state(
        positive["trajectory_states"][common],
        negative["trajectory_states"][common],
    ):
        raise ValueError("Invalid or missing shared first-divergence state")
    return (
        common,
        positive["trajectory_states"][common],
        positive_actions[common],
        negative_actions[common],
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
