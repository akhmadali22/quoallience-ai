#!/usr/bin/env python3
"""Play a terminal human-vs-neural Quoridor game and record it for training."""
from __future__ import annotations

import argparse
from pathlib import Path

from quoridor.engine import GameState, Wall
from quoridor.neural_ai.encoder import (
    decode_action,
    encode_action,
    legal_action_indices,
)
from quoridor.neural_ai.mcts import MCTS
from quoridor.neural_ai.policy import load_model
from training.manual_game_recorder import ManualGameRecorder


def render(state: GameState) -> str:
    """Compact board display. Coordinates are x=0..8, y=0..8."""
    cells = [["." for _ in range(9)] for _ in range(9)]
    for player, (x, y) in enumerate(state.pawns):
        cells[y][x] = "A" if player == 0 else "B"

    lines = ["    " + " ".join(str(x) for x in range(9))]
    for y, row in enumerate(cells):
        lines.append(f"{y:2d}  " + " ".join(row))
    lines.append(
        f"    walls remaining: A={state.walls_remaining[0]} "
        f"B={state.walls_remaining[1]}"
    )
    if state.walls:
        walls = ", ".join(
            f"{w.orientation}{w.x},{w.y}" for w in sorted(state.walls)
        )
        lines.append(f"    walls: {walls}")
    return "\n".join(lines)


def describe_action(index: int) -> str:
    kind, payload = decode_action(index)
    if kind == "move":
        x, y = payload
        return f"move to ({x},{y})"
    return f"wall {payload.orientation} at ({payload.x},{payload.y})"


def parse_human_action(raw: str, state: GameState) -> int:
    parts = raw.strip().lower().replace(",", " ").split()
    if len(parts) != 3:
        raise ValueError("Use: m x y | h x y | v x y")
    kind, sx, sy = parts
    x, y = int(sx), int(sy)
    if kind in {"m", "move"}:
        if not (0 <= x < 9 and 0 <= y < 9):
            raise ValueError("Pawn coordinates must be between 0 and 8")
        index = encode_action(("move", (x, y)))
    elif kind in {"h", "v"}:
        if not (0 <= x < 8 and 0 <= y < 8):
            raise ValueError("Wall coordinates must be between 0 and 7")
        index = encode_action(("wall", Wall(kind.upper(), x, y)))
    else:
        raise ValueError("Action type must be m, h, or v")
    if index not in legal_action_indices(state):
        raise ValueError("That action is not legal in the current position")
    return index


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Neural checkpoint to play against")
    parser.add_argument("--human-player", type=int, choices=(0, 1), default=0,
                        help="Player A is 0 (starts at bottom); player B is 1.")
    parser.add_argument("--simulations", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", default="data/manual_games/session_001")
    parser.add_argument("--max-plies", type=int, default=200,
                        help="Safety cap; games reaching it are recorded as aborted, not draws.")
    parser.add_argument("--game-id")
    args = parser.parse_args()

    if args.simulations < 1 or args.max_plies < 1:
        parser.error("--simulations and --max-plies must be positive")

    model = load_model(args.checkpoint, device=args.device)
    search = MCTS(
        model,
        simulations=args.simulations,
        c_puct=1.5,
        device=args.device,
        progressive_widening=True,
        initial_wall_candidates=8,
        randomize_selection_ties=False,
    )
    state = GameState.initial()
    names = {"0": "Human" if args.human_player == 0 else "Neural AI",
             "1": "Human" if args.human_player == 1 else "Neural AI"}
    recorder = ManualGameRecorder(
        args.output_dir,
        players=names,
        checkpoint=str(Path(args.checkpoint)),
        game_id=args.game_id,
        initial_state=state,
    )

    print("Quoridor: A starts at bottom and moves toward y=0; B moves toward y=8.")
    print("Commands: m x y (pawn), h x y (horizontal wall), v x y (vertical wall), q (abort).")
    print(f"Human controls player {args.human_player}. Data directory: {args.output_dir}")

    try:
        while state.winner is None and state.ply < args.max_plies:
            print("\n" + render(state))
            player = state.current_player
            if player == args.human_player:
                while True:
                    raw = input(f"Human (player {player}) > ").strip()
                    if raw.lower() in {"q", "quit", "exit"}:
                        recorder.finish(status="aborted", notes="Human aborted from terminal UI")
                        print("Game aborted. Progress retained in games.jsonl.")
                        return 0
                    try:
                        action = parse_human_action(raw, state)
                        break
                    except (ValueError, IndexError) as exc:
                        print(f"Invalid input: {exc}")
                state = recorder.record_action(
                    action, actor_source="human", actor_name="Human"
                )
            else:
                action, visits = search.choose_action(
                    state, temperature=0.0, add_root_noise=False
                )
                stats = search.last_search_stats
                print(
                    f"Neural AI: {describe_action(action)} "
                    f"(simulations={args.simulations}, "
                    f"active_actions={stats.get('root_active_actions')})"
                )
                # MCTS visit probabilities may include pending wall actions
                # with zero visits. The policy mask intentionally contains only
                # active root edges, so keep the target distribution inside it.
                policy_mask = stats.get("root_policy_mask", sorted(visits))
                policy_mask_set = set(policy_mask)
                policy_target = {
                    str(k): float(v)
                    for k, v in visits.items()
                    if k in policy_mask_set and v > 0
                }
                state = recorder.record_action(
                    action,
                    actor_source="ai",
                    actor_name="Neural AI",
                    policy_target=policy_target,
                    policy_mask=policy_mask,
                )

        if state.winner in (0, 1):
            recorder.finish(status="completed")
            print("\n" + render(state))
            print(f"Game complete. Winner: player {state.winner}.")
        else:
            recorder.finish(status="aborted", notes=f"Reached max_plies={args.max_plies}")
            print(f"Reached --max-plies={args.max_plies}; recorded as aborted, not a draw.")
    except KeyboardInterrupt:
        recorder.finish(status="aborted", notes="KeyboardInterrupt")
        print("\nInterrupted. Current game saved as aborted.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
