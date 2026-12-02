#!/usr/bin/env python3
"""Validate raw manual game logs and derived replay JSONL files."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from quoridor.neural_ai.encoder import ACTION_SIZE, INPUT_CHANNELS


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
    return rows


def validate_state(state, where: str) -> None:
    if not isinstance(state, list) or len(state) != INPUT_CHANNELS:
        raise ValueError(f"{where}: expected {INPUT_CHANNELS} state planes")
    for plane in state:
        if not isinstance(plane, list) or len(plane) != 9:
            raise ValueError(f"{where}: each state plane must have 9 rows")
        if any(not isinstance(row, list) or len(row) != 9 for row in plane):
            raise ValueError(f"{where}: each state row must have 9 values")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory containing games/replay JSONL")
    args = parser.parse_args()
    root = args.directory

    games_path = root / "games.jsonl"
    value_path = root / "value_replay.jsonl"
    policy_path = root / "policy_replay.jsonl"
    games = read_jsonl(games_path)
    values = read_jsonl(value_path)
    policies = read_jsonl(policy_path)

    game_ids = set()
    for i, game in enumerate(games):
        gid = game.get("game_id")
        if not gid or gid in game_ids:
            raise ValueError(f"games.jsonl record {i}: missing/duplicate game_id")
        game_ids.add(gid)
        if game.get("status") not in {"completed", "draw", "aborted"}:
            raise ValueError(f"{gid}: invalid status")
        if game.get("plies") != len(game.get("actions", [])):
            raise ValueError(f"{gid}: plies does not match action count")
        for action in game.get("actions", []):
            validate_state(action.get("state"), f"{gid} ply {action.get('ply')}")
            legal = action.get("legal_actions")
            chosen = action.get("action_index")
            if not isinstance(legal, list) or not legal:
                raise ValueError(f"{gid}: empty legal action mask")
            if any(not isinstance(a, int) or not 0 <= a < ACTION_SIZE for a in legal):
                raise ValueError(f"{gid}: invalid action index in legal mask")
            if chosen not in legal:
                raise ValueError(f"{gid}: chosen action missing from legal mask")

    for label, rows in (("value", values), ("policy", policies)):
        for i, row in enumerate(rows):
            validate_state(row.get("state"), f"{label} sample {i}")
            if row.get("game_id") not in game_ids:
                raise ValueError(f"{label} sample {i}: unknown game_id")
            value = row.get("value")
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)) or not -1 <= value <= 1:
                raise ValueError(f"{label} sample {i}: value outside [-1, 1]")
            if label == "policy":
                mask = row.get("policy_mask")
                policy = row.get("policy")
                if not isinstance(mask, list) or not mask:
                    raise ValueError(f"policy sample {i}: empty policy_mask")
                if any(not isinstance(a, int) or not 0 <= a < ACTION_SIZE for a in mask):
                    raise ValueError(f"policy sample {i}: invalid action in policy_mask")
                if not isinstance(policy, dict) or not policy:
                    raise ValueError(f"policy sample {i}: empty policy")
                mass = 0.0
                for action, probability in policy.items():
                    idx = int(action)
                    p = float(probability)
                    if idx not in mask or not 0 <= idx < ACTION_SIZE or not math.isfinite(p) or p < 0:
                        raise ValueError(f"policy sample {i}: invalid target action/probability")
                    mass += p
                if not math.isfinite(mass) or abs(mass - 1.0) > 1e-5:
                    raise ValueError(f"policy sample {i}: target mass is {mass}, expected 1")

    print(
        f"PASS: {len(games)} games, {len(values)} value samples, "
        f"{len(policies)} policy samples"
    )
    print("Note: this validates structure and legality masks, not strategic quality.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
