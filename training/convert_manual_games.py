#!/usr/bin/env python3
"""Convert raw manual game logs into separate value and policy JSONL datasets."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def iter_games(path: Path):
    seen_ids: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                game = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
            game_id = game.get("game_id")
            if not game_id:
                raise ValueError(f"Missing game_id at {path}:{line_number}")
            if game_id in seen_ids:
                raise ValueError(f"Duplicate game_id {game_id!r} at {path}:{line_number}")
            seen_ids.add(game_id)
            yield game


def convert_game(game: dict[str, Any]) -> tuple[list[dict], list[dict]]:
    """Return (value samples, human imitation policy samples)."""
    if game.get("status") not in {"completed", "draw"}:
        return [], []

    winner = game.get("winner")
    if game["status"] == "completed" and winner not in (0, 1):
        raise ValueError(f"{game.get('game_id')}: completed game has invalid winner")
    if game["status"] == "draw" and winner is not None:
        raise ValueError(f"{game.get('game_id')}: draw has a winner")

    values: list[dict] = []
    policies: list[dict] = []
    for action in game.get("actions", []):
        player = action.get("player")
        if player not in (0, 1):
            raise ValueError(f"{game.get('game_id')}: invalid player in action")
        state = action.get("state")
        legal = action.get("legal_actions")
        action_index = action.get("action_index")
        if state is None or not isinstance(legal, list) or not legal:
            raise ValueError(f"{game.get('game_id')}: missing state/legal action mask")
        if action_index not in legal:
            raise ValueError(f"{game.get('game_id')}: chosen action is not legal")

        value = 0.0 if game["status"] == "draw" else (1.0 if player == winner else -1.0)
        common = {
            "state": state,
            "value": value,
            "game_id": game["game_id"],
            "ply": action.get("ply"),
            "player": player,
            "actor_source": action.get("actor_source", "unknown"),
        }
        values.append(common)

        # Human moves are imitation labels, not ground-truth optimal actions.
        # AI policy samples are included only when a real search distribution
        # was explicitly recorded by the caller.
        if action.get("actor_source") == "human":
            policy = {"str": "unused"}
            policy = {
                str(k): float(v)
                for k, v in {str(action_index): 1.0}.items()
            }
            policies.append({
                **common,
                "policy": policy,
                "policy_mask": legal,
                "policy_target_kind": "human_action_imitation",
            })
        elif action.get("policy_target"):
            policies.append({
                **common,
                "policy": action["policy_target"],
                "policy_mask": legal,
                "policy_target_kind": "recorded_search_distribution",
            })

    return values, policies


def write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, separators=(",", ":")) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("games", type=Path, help="Raw games.jsonl from ManualGameRecorder")
    parser.add_argument("--output-dir", type=Path, help="Defaults to the raw log directory")
    args = parser.parse_args()

    output_dir = args.output_dir or args.games.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    value_records: list[dict] = []
    policy_records: list[dict] = []
    completed = draws = aborted = 0

    for game in iter_games(args.games):
        status = game.get("status")
        if status == "completed":
            completed += 1
        elif status == "draw":
            draws += 1
        elif status == "aborted":
            aborted += 1
        else:
            raise ValueError(f"{game.get('game_id')}: unknown status {status!r}")
        values, policies = convert_game(game)
        value_records.extend(values)
        policy_records.extend(policies)

    value_path = output_dir / "value_replay.jsonl"
    policy_path = output_dir / "policy_replay.jsonl"
    write_jsonl(value_path, value_records)
    write_jsonl(policy_path, policy_records)

    print(f"Games: completed={completed}, draws={draws}, aborted={aborted}")
    print(f"Value samples: {len(value_records)} -> {value_path}")
    print(f"Policy samples: {len(policy_records)} -> {policy_path}")
    print("Policy samples are imitation/search targets, not verified optimal moves.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
