#!/usr/bin/env python3
"""Deep integrity audit for recorded manual Quoridor games and replay files.

Checks engine-reconstructed transitions, exact legal-action masks, encoded
states, terminal metadata, replay labels, and cross-game state duplication.
This is an audit only: it never modifies data or trains a model.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from quoridor.engine import GameState, Wall, validate_state
from quoridor.neural_ai.encoder import (
    ACTION_SIZE,
    apply_action_index,
    decode_action,
    encode_state,
    legal_action_indices,
)


def read_jsonl(path: Path, *, required: bool = True) -> list[dict[str, Any]]:
    if not path.exists():
        if required:
            raise FileNotFoundError(path)
        return []
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"{path}:{line_no}: each JSONL row must be an object")
            rows.append(item)
    return rows


def state_from_dict(data: dict[str, Any], where: str) -> GameState:
    try:
        pawns = tuple((int(p["x"]), int(p["y"])) for p in data["pawns"])
        walls = frozenset(
            Wall(str(w["orientation"]), int(w["x"]), int(w["y"]))
            for w in data["walls"]
        )
        state = GameState(
            pawns=pawns,
            walls=walls,
            walls_remaining=tuple(int(n) for n in data["walls_remaining"]),
            current_player=int(data["current_player"]),
            winner=data.get("winner"),
            ply=int(data["ply"]),
        )
        validate_state(state)
        return state
    except Exception as exc:
        raise ValueError(f"{where}: cannot reconstruct valid engine state: {exc}") from exc


def state_key(state: GameState) -> tuple:
    # Deliberately excludes ply: same board/turn/inventory is the same position.
    return (
        state.pawns,
        tuple(sorted((w.orientation, w.x, w.y) for w in state.walls)),
        state.walls_remaining,
        state.current_player,
        state.winner,
    )


def assert_state_equal(actual: GameState, expected: GameState, where: str) -> None:
    if actual.to_dict() != expected.to_dict():
        raise ValueError(
            f"{where}: recorded state differs from engine reconstruction\n"
            f"recorded={actual.to_dict()}\nexpected={expected.to_dict()}"
        )


def assert_encoded(actual: Any, expected: Any, where: str) -> None:
    if actual != expected:
        raise ValueError(f"{where}: encoded state does not match state_dict")


def policy_map(raw: Any, where: str) -> dict[str, float]:
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"{where}: policy target is empty or not an object")
    result = {}
    for key, value in raw.items():
        try:
            idx, prob = int(key), float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{where}: malformed policy entry {key!r}") from exc
        if not 0 <= idx < ACTION_SIZE or not math.isfinite(prob) or prob < 0:
            raise ValueError(f"{where}: invalid policy entry {key!r}: {value!r}")
        result[str(idx)] = prob
    total = sum(result.values())
    if not math.isfinite(total) or total <= 0:
        raise ValueError(f"{where}: policy has no positive finite mass")
    return {k: v / total for k, v in result.items()}


def audit_game(game: dict[str, Any]) -> tuple[list[dict], dict]:
    gid = game.get("game_id")
    if not gid:
        raise ValueError("game record missing game_id")
    status = game.get("status")
    if status not in {"completed", "draw", "aborted"}:
        raise ValueError(f"{gid}: invalid status {status!r}")

    state = state_from_dict(game.get("initial_state"), f"{gid} initial_state")
    initial = state
    value_expected: list[dict] = []
    policy_expected: list[dict] = []
    seen_positions: dict[tuple, int] = {}
    duplicates = 0
    actions = game.get("actions")
    if not isinstance(actions, list):
        raise ValueError(f"{gid}: actions must be a list")

    for offset, action in enumerate(actions):
        where = f"{gid} action[{offset}]"
        if state.winner is not None:
            raise ValueError(f"{where}: action occurs after terminal state")
        if action.get("ply") != state.ply:
            raise ValueError(f"{where}: ply mismatch, expected {state.ply}")
        if action.get("player") != state.current_player:
            raise ValueError(f"{where}: player/turn mismatch")
        if action.get("state_dict") is None:
            raise ValueError(f"{where}: missing state_dict")
        recorded_state = state_from_dict(action["state_dict"], where + " state_dict")
        assert_state_equal(recorded_state, state, where + " state_dict")
        assert_encoded(action.get("state"), encode_state(state), where + " state")
        legal = legal_action_indices(state)
        if action.get("legal_actions") != legal:
            raise ValueError(f"{where}: legal_actions differs from engine-generated legal set")
        index = action.get("action_index")
        if not isinstance(index, int) or index not in legal:
            raise ValueError(f"{where}: selected action is not legal")
        kind, payload = decode_action(index)
        expected_action = (
            {"kind": "move", "destination": list(payload)}
            if kind == "move"
            else {"kind": "wall", "orientation": payload.orientation,
                  "x": payload.x, "y": payload.y}
        )
        if action.get("action") != expected_action:
            raise ValueError(f"{where}: decoded action metadata mismatch")

        key = state_key(state)
        if key in seen_positions:
            duplicates += 1
        else:
            seen_positions[key] = state.ply

        next_state = apply_action_index(state, index)
        next_data = action.get("next_state_dict")
        if next_data is None:
            raise ValueError(f"{where}: missing next_state_dict")
        recorded_next = state_from_dict(next_data, where + " next_state_dict")
        assert_state_equal(recorded_next, next_state, where + " next_state_dict")

        player = state.current_player
        winner = game.get("winner")
        target = 0.0 if status == "draw" else (
            1.0 if status == "completed" and player == winner else
            -1.0 if status == "completed" else None
        )
        if target is not None:
            value_expected.append({
                "game_id": gid, "ply": state.ply, "state": encode_state(state),
                "value": target, "player": player,
                "actor_source": action.get("actor_source", "unknown"),
            })

        source = action.get("actor_source")
        if status in {"completed", "draw"} and source == "human":
            policy_expected.append({
                "game_id": gid, "ply": state.ply, "state": encode_state(state),
                "value": target, "player": player,
                "actor_source": source,
                "policy": {str(index): 1.0},
                "policy_mask": legal,
                "policy_target_kind": "human_action_imitation",
            })
        elif status in {"completed", "draw"} and action.get("policy_target"):
            mask = action.get("policy_target_mask", legal)
            if not isinstance(mask, list) or not mask or len(mask) != len(set(mask)):
                raise ValueError(f"{where}: malformed policy target mask")
            if any(not isinstance(a, int) or a not in legal for a in mask):
                raise ValueError(f"{where}: policy mask is not a legal-action subset")
            normalized = policy_map(action["policy_target"], where + " policy_target")
            if any(int(a) not in mask for a in normalized):
                raise ValueError(f"{where}: policy target contains action outside its mask")
            policy_expected.append({
                "game_id": gid, "ply": state.ply, "state": encode_state(state),
                "value": target, "player": player,
                "actor_source": source,
                "policy": normalized,
                "policy_mask": mask,
                "policy_target_kind": "recorded_search_distribution",
            })
        state = next_state

    if game.get("plies") != len(actions):
        raise ValueError(f"{gid}: plies does not match actions length")
    final_data = game.get("final_state")
    if final_data is None:
        raise ValueError(f"{gid}: missing final_state")
    recorded_final = state_from_dict(final_data, f"{gid} final_state")
    assert_state_equal(recorded_final, state, f"{gid} final_state")

    if status == "completed":
        if state.winner not in (0, 1) or game.get("winner") != state.winner:
            raise ValueError(f"{gid}: completed result does not match engine winner")
    elif status == "draw":
        if state.winner is not None or game.get("winner") is not None:
            raise ValueError(f"{gid}: draw record has a winner")
    elif game.get("winner") is not None:
        raise ValueError(f"{gid}: aborted game must not claim a winner")

    return value_expected, {
        "game_id": gid, "status": status, "winner": game.get("winner"),
        "plies": len(actions), "initial_state": initial.to_dict(),
        "final_state": state.to_dict(), "value": value_expected,
        "policy": policy_expected, "within_game_duplicate_positions": duplicates,
        "position_keys": list(seen_positions.keys()),
        "actors": {
            "human": sum(a.get("actor_source") == "human" for a in actions),
            "ai": sum(a.get("actor_source") == "ai" for a in actions),
        },
    }


def compare_replay(path: Path, actual: list[dict], expected: list[dict], label: str) -> None:
    if len(actual) != len(expected):
        raise ValueError(f"{path}: {len(actual)} records, expected {len(expected)} {label} samples")
    expected_by_key = {(r["game_id"], r["ply"]): r for r in expected}
    seen = set()
    for i, row in enumerate(actual):
        key = (row.get("game_id"), row.get("ply"))
        if key in seen or key not in expected_by_key:
            raise ValueError(f"{path} row {i}: duplicate or unexpected sample key {key}")
        seen.add(key)
        exp = expected_by_key[key]
        for field in ("state", "value", "player", "actor_source"):
            if row.get(field) != exp.get(field):
                raise ValueError(f"{path} row {i} ({key}): {field} differs from raw game")
        if label == "policy":
            if row.get("policy_target_kind") != exp["policy_target_kind"]:
                raise ValueError(f"{path} row {i} ({key}): policy target kind mismatch")
            if row.get("policy_mask") != exp["policy_mask"]:
                raise ValueError(f"{path} row {i} ({key}): policy mask differs from raw game")
            got = policy_map(row.get("policy"), f"{path} row {i}")
            want = exp["policy"]
            if set(got) != set(want) or any(abs(got[k] - want[k]) > 1e-6 for k in want):
                raise ValueError(f"{path} row {i} ({key}): policy distribution differs from raw game")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path,
                        help="One or more directories containing games.jsonl and replay files")
    args = parser.parse_args()

    all_games = []
    expected_values = []
    expected_policies = []
    source_rows = []
    for directory in args.directories:
        games_path = directory / "games.jsonl"
        games = read_jsonl(games_path)
        values = read_jsonl(directory / "value_replay.jsonl", required=False)
        policies = read_jsonl(directory / "policy_replay.jsonl", required=False)
        if not games:
            raise ValueError(f"{games_path}: no game records")
        local_values = []
        local_policies = []
        for game in games:
            v, summary = audit_game(game)
            if any(g.get("game_id") == summary["game_id"] for g in all_games):
                raise ValueError(f"duplicate game_id across input directories: {summary['game_id']}")
            all_games.append(summary)
            local_values.extend(v)
            local_policies.extend(summary["policy"])
        compare_replay(directory / "value_replay.jsonl", values, local_values, "value")
        compare_replay(directory / "policy_replay.jsonl", policies, local_policies, "policy")
        expected_values.extend(local_values)
        expected_policies.extend(local_policies)
        source_rows.append((directory, values, policies))

    state_occurrences: dict[tuple, list[str]] = defaultdict(list)
    for summary in all_games:
        for position in summary["position_keys"]:
            # Exclude ply from identity; compare board, turn, and wall inventory.
            state_occurrences[position].append(summary["game_id"])
    duplicate_groups = {
        key: refs for key, refs in state_occurrences.items()
        if len(set(refs)) > 1
    }

    print("MANUAL GAME INTEGRITY AUDIT: PASS")
    print(f"Games: {len(all_games)} | plies: {sum(g['plies'] for g in all_games)}")
    print(f"Value samples: {len(expected_values)} | policy samples: {len(expected_policies)}")
    print(f"Within-game repeated positions: {sum(g['within_game_duplicate_positions'] for g in all_games)}")
    print(f"Exact encoded states shared across games: {len(duplicate_groups)} groups")
    for gid, status_count in sorted({
        (g["game_id"], g["status"]) for g in all_games
    }):
        g = next(x for x in all_games if x["game_id"] == gid)
        print(f"  {gid}: status={status_count}, winner={g['winner']}, plies={g['plies']}, actors={g['actors']}")
    if duplicate_groups:
        print("Cross-game duplicate state examples:")
        for refs in list(duplicate_groups.values())[:10]:
            print("  " + ", ".join(gid for gid in refs))
    print("No training was performed; source files were read-only.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
