#!/usr/bin/env python3
"""Compare frozen neural value predictions with exact one-reply tactical proofs.

Inference-only audit over the 15 EXP-001 first-divergence states and their
30 unique observed actions. No training, MCTS/PUCT, heuristic evaluator,
checkpoint writes, or production AI changes are performed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from quoridor.neural_ai.encoder import (
    apply_action_index, encode_state, legal_action_indices,
)
from quoridor.neural_ai.policy import load_model
from training.audit_independent_tactical_proof import (
    EXPECTED_ACTIONS, EXPECTED_DATASET_SHA256, EXPECTED_GAMES,
    EXPECTED_PAIRS, EXPECTED_RECORDS, EXPECTED_STATES,
    action_payload, fingerprint, first_divergence, load_trajectories,
)


def build_cohort(dataset: Path):
    dataset_sha, games, conflicts, transition_count = load_trajectories(dataset)
    pair_rows = []
    states = {}
    action_occurrences = defaultdict(lambda: {
        "positive": set(), "negative": set(),
    })

    for root_fp, rows in sorted(conflicts.items()):
        positives = [row for row in rows if row["target"] == 1]
        negatives = [row for row in rows if row["target"] == -1]
        for positive in positives:
            for negative in negatives:
                common, state, positive_action, negative_action = first_divergence(
                    positive, negative
                )
                state_fp = fingerprint(encode_state(state))
                record = states.setdefault(state_fp, {
                    "state": state,
                    "actor_player": state.current_player,
                    "ply": state.ply,
                    "actions": set(),
                })
                if record["actor_player"] != state.current_player:
                    raise ValueError("Divergence state has inconsistent actor identity")
                record["actions"].update((positive_action, negative_action))
                action_occurrences[(state_fp, positive_action)]["positive"].add(
                    (positive["game_id"], positive["ply"])
                )
                action_occurrences[(state_fp, negative_action)]["negative"].add(
                    (negative["game_id"], negative["ply"])
                )
                pair_rows.append({
                    "root_state_fingerprint": root_fp,
                    "divergence_state_fingerprint": state_fp,
                    "positive_game_id": positive["game_id"],
                    "positive_start_ply": positive["ply"],
                    "negative_game_id": negative["game_id"],
                    "negative_start_ply": negative["ply"],
                    "common_prefix_actions": common,
                    "positive_action_index": positive_action,
                    "negative_action_index": negative_action,
                })

    unique_action_count = sum(len(row["actions"]) for row in states.values())
    if (
        len(games) != EXPECTED_GAMES
        or transition_count != EXPECTED_RECORDS
        or len(pair_rows) != EXPECTED_PAIRS
        or len(states) != EXPECTED_STATES
        or unique_action_count != EXPECTED_ACTIONS
    ):
        raise ValueError(
            "Frozen cohort mismatch: "
            f"games={len(games)}, records={transition_count}, "
            f"pairs={len(pair_rows)}, states={len(states)}, "
            f"actions={unique_action_count}"
        )

    return {
        "dataset_sha256": dataset_sha,
        "games": games,
        "transition_count": transition_count,
        "conflicts": conflicts,
        "pair_rows": pair_rows,
        "states": states,
        "action_occurrences": action_occurrences,
    }


def immediate_winning_replies(child, opponent: int) -> list[int]:
    """Enumerate every legal reply and retain replies that win immediately."""
    wins = []
    for reply in legal_action_indices(child):
        reply_state = apply_action_index(child, reply)
        if reply_state.winner == opponent:
            wins.append(reply)
    return wins


def build_inference_tasks(states: dict):
    tasks = {}
    action_proofs = {}
    for state_fp, record in sorted(states.items()):
        state = record["state"]
        actor = state.current_player
        root_key = f"{state_fp}:root"
        tasks[root_key] = state

        legal = set(legal_action_indices(state))
        for action in sorted(record["actions"]):
            if action not in legal:
                raise ValueError(
                    f"Observed action {action} is illegal at state {state_fp}"
                )
            child = apply_action_index(state, action)
            proof = {
                "action_index": action,
                "action": action_payload(action),
                "child_terminal": child.winner is not None,
                "child_winner": child.winner,
                "opponent_immediate_winning_replies": [],
            }
            if child.winner is None:
                replies = immediate_winning_replies(child, 1 - actor)
                proof["opponent_immediate_winning_replies"] = replies
                proof["opponent_has_immediate_winning_reply"] = bool(replies)
                child_key = f"{state_fp}:action:{action}:child"
                tasks[child_key] = child
                proof["child_task"] = child_key
            else:
                proof["opponent_has_immediate_winning_reply"] = False
            action_proofs[(state_fp, action)] = proof

    return tasks, action_proofs


def infer_values(checkpoint: Path, tasks: dict, device: str, batch_size: int):
    import torch

    model = load_model(checkpoint, device=device)
    model.eval()
    keys = sorted(tasks)
    result = {}
    with torch.inference_mode():
        for start in range(0, len(keys), batch_size):
            chunk_keys = keys[start:start + batch_size]
            batch = torch.tensor(
                [encode_state(tasks[key]) for key in chunk_keys],
                dtype=torch.float32,
                device=device,
            )
            _, values = model(batch)
            for key, value in zip(chunk_keys, values.detach().cpu().tolist()):
                result[key] = float(value)
    if len(result) != len(tasks):
        raise RuntimeError("Inference result count does not match task count")
    return result


def summarize(values: list[float]) -> dict:
    if not values:
        return {
            "count": 0, "mean": None, "median": None,
            "min": None, "max": None, "positive_count": 0,
            "negative_count": 0, "zero_count": 0,
        }
    return {
        "count": len(values),
        "mean": mean(values),
        "median": median(values),
        "min": min(values),
        "max": max(values),
        "positive_count": sum(value > 0 for value in values),
        "negative_count": sum(value < 0 for value in values),
        "zero_count": sum(value == 0 for value in values),
    }


def evaluate_checkpoint(name: str, checkpoint: Path, values: dict,
                        states: dict, proofs: dict, occurrences: dict) -> dict:
    action_rows = []
    root_values = []
    exposed_child_values = []
    exposed_root_perspective_values = []
    exposed_positive = 0
    exposed_negative_or_zero = 0
    exposed_rows = []
    cohort = Counter()

    for state_fp, record in sorted(states.items()):
        root_value = values[f"{state_fp}:root"]
        root_values.append(root_value)
        for action in sorted(record["actions"]):
            proof = proofs[(state_fp, action)]
            occurrence = occurrences[(state_fp, action)]
            row = {
                "state_fingerprint": state_fp,
                "divergence_ply": record["ply"],
                "actor_player": record["actor_player"],
                "root_value_side_to_move": root_value,
                **proof,
                "trajectory_membership_occurrences": {
                    label: len(ids) for label, ids in occurrence.items()
                },
                "trajectory_membership_distinct_games": {
                    label: len({game_id for game_id, _ in ids})
                    for label, ids in occurrence.items()
                },
            }

            if proof["child_terminal"]:
                winner = proof["child_winner"]
                row["child_value_side_to_move"] = None
                row["child_value_actor_perspective"] = (
                    1.0 if winner == record["actor_player"] else -1.0
                )
                row["value_source"] = "exact_terminal_engine_result"
                row["tactical_class"] = (
                    "observed_action_wins_immediately"
                    if winner == record["actor_player"]
                    else "observed_action_loses_immediately"
                )
            else:
                child_value = values[proof["child_task"]]
                row["child_value_side_to_move"] = child_value
                row["child_value_actor_perspective"] = -child_value
                row["value_source"] = "neural_value_head"
                if proof["opponent_has_immediate_winning_reply"]:
                    row["tactical_class"] = "opponent_has_immediate_winning_reply"
                    exposed_child_values.append(child_value)
                    exposed_root_perspective_values.append(-child_value)
                    if child_value > 0:
                        exposed_positive += 1
                    else:
                        exposed_negative_or_zero += 1
                    exposed_rows.append(row)
                else:
                    row["tactical_class"] = "no_immediate_win_found_within_one_reply"
            cohort[row["tactical_class"]] += 1
            action_rows.append(row)

    return {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "model_value_semantics": (
            "tanh scalar from side-to-move perspective; after a non-terminal "
            "observed action, side to move is the opponent"
        ),
        "root_value_side_to_move": summarize(root_values),
        "opponent_to_move_value_when_an_immediate_win_exists": summarize(
            exposed_child_values
        ),
        "same_values_converted_to_original_actor_perspective": summarize(
            exposed_root_perspective_values
        ),
        "immediate_win_recognition": {
            "proof_positive_action_count": len(exposed_child_values),
            "child_value_positive_count": exposed_positive,
            "child_value_non_positive_count": exposed_negative_or_zero,
            "sign_accuracy_for_proven_immediate_win": (
                exposed_positive / len(exposed_child_values)
                if exposed_child_values else None
            ),
            "expected_sign": "positive for side to move, which has an immediate winning reply",
        },
        "tactical_class_counts": dict(sorted(cohort.items())),
        "actions": action_rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path,
        default=Path("data/experiments/exp_001/heuristic_decisive_games.jsonl"),
    )
    parser.add_argument(
        "--incumbent", type=Path,
        default=Path("models/checkpoints/neural_v1.pt"),
    )
    parser.add_argument(
        "--candidate", type=Path,
        default=Path("models/checkpoints/exp_001r_vonly_strict.pt"),
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("data/diagnostics/tactical_value_recognition/run_001"),
    )
    args = parser.parse_args()

    for path in (args.dataset, args.incumbent, args.candidate):
        if not path.is_file():
            parser.error(f"Required file missing: {path}")
    if min(args.threads, args.batch_size) < 1:
        parser.error("--threads and --batch-size must be positive")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error(f"Output directory is not empty: {args.output_dir}")

    import torch
    torch.set_num_threads(args.threads)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")

    started = time.perf_counter()
    cohort = build_cohort(args.dataset)
    tasks, proofs = build_inference_tasks(cohort["states"])

    incumbent_values = infer_values(
        args.incumbent, tasks, args.device, args.batch_size
    )
    candidate_values = infer_values(
        args.candidate, tasks, args.device, args.batch_size
    )

    incumbent = evaluate_checkpoint(
        "incumbent", args.incumbent, incumbent_values,
        cohort["states"], proofs, cohort["action_occurrences"],
    )
    candidate = evaluate_checkpoint(
        "candidate", args.candidate, candidate_values,
        cohort["states"], proofs, cohort["action_occurrences"],
    )

    candidate_by_key = {
        (row["state_fingerprint"], row["action_index"]): row
        for row in candidate["actions"]
    }
    deltas = []
    for row in incumbent["actions"]:
        other = candidate_by_key[(row["state_fingerprint"], row["action_index"])]
        if row["child_value_side_to_move"] is not None:
            deltas.append({
                "state_fingerprint": row["state_fingerprint"],
                "action_index": row["action_index"],
                "incumbent_child_value_side_to_move": row["child_value_side_to_move"],
                "candidate_child_value_side_to_move": other["child_value_side_to_move"],
                "candidate_minus_incumbent_child_value": (
                    other["child_value_side_to_move"] - row["child_value_side_to_move"]
                ),
                "tactical_class": row["tactical_class"],
            })

    report = {
        "experiment": "tactical_value_recognition_audit",
        "dataset": str(args.dataset),
        "dataset_sha256": cohort["dataset_sha256"],
        "integrity": {
            "games": len(cohort["games"]),
            "records_and_verified_transitions": cohort["transition_count"],
            "cross_outcome_pairs": len(cohort["pair_rows"]),
            "unique_divergence_states": len(cohort["states"]),
            "unique_observed_actions": sum(
                len(record["actions"]) for record in cohort["states"].values()
            ),
            "all_observed_actions_legal": True,
            "all_transitions_reconstructed_by_pinned_dataset_loader": True,
            "dataset_sha256_matches_pinned_source": (
                cohort["dataset_sha256"] == EXPECTED_DATASET_SHA256
            ),
        },
        "tactical_proof": {
            "method": (
                "For every observed action, enumerate every legal opponent reply "
                "and retain replies whose engine transition immediately sets "
                "winner to the opponent."
            ),
            "all_legal_opponent_replies_examined": True,
            "exact_scope": "one opponent reply after the observed action",
            "no_immediate_win_found_is_not_a_proof_of_safety_or_strategic_quality": True,
        },
        "inference": {
            "unique_model_input_states_per_checkpoint": len(tasks),
            "checkpoints_evaluated": ["incumbent", "candidate"],
            "device": args.device,
            "batch_size": args.batch_size,
            "model_mode": "eval",
            "training_performed": False,
            "optimizer_used": False,
            "checkpoint_written": False,
            "mcts_or_puct_used": False,
            "heuristic_evaluator_used": False,
            "production_ai_modified": False,
        },
        "incumbent": incumbent,
        "candidate": candidate,
        "candidate_minus_incumbent_child_value": {
            "count": len(deltas),
            "summary": summarize([
                row["candidate_minus_incumbent_child_value"] for row in deltas
            ]),
            "rows": deltas,
        },
        "pair_rows_are_not_independent_samples": True,
        "interpretation_limits": [
            "The 15 divergence states and 30 observed actions are a selected cohort from one 50-game heuristic dataset, not a representative sample of Quoridor positions.",
            "The same state-action can occur in both positive and negative trajectory groups; final trajectory labels are descriptive membership, not local action-quality ground truth.",
            "An immediate winning reply is an exact tactical proof within the tested horizon. Absence of such a reply does not establish safety, strategic superiority, or a forced result.",
            "Neural values are predictions, not exact outcomes. Sign agreement on proven immediate wins measures recognition only for the proven subset.",
            "The two checkpoints are compared as frozen artifacts; this audit does not establish generalization or justify retraining.",
        ],
        "elapsed_seconds": time.perf_counter() - started,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "summary.json"
    output_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "output": str(output_path),
        "dataset_sha256": cohort["dataset_sha256"],
        "states": len(cohort["states"]),
        "observed_actions": sum(len(row["actions"]) for row in cohort["states"].values()),
        "inference_states_per_checkpoint": len(tasks),
        "incumbent_checkpoint_sha256": incumbent["checkpoint_sha256"],
        "candidate_checkpoint_sha256": candidate["checkpoint_sha256"],
        "incumbent_immediate_win_recognition": incumbent["immediate_win_recognition"],
        "candidate_immediate_win_recognition": candidate["immediate_win_recognition"],
        "elapsed_seconds": report["elapsed_seconds"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
