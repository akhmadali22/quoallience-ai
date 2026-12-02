"""Neural MCTS opponent used by the FastAPI game service."""
from __future__ import annotations

import os
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

from quoridor.engine import GameState
from quoridor.neural_ai.encoder import decode_action
from quoridor.neural_ai.mcts import MCTS
from quoridor.neural_ai.policy import load_model


@lru_cache(maxsize=4)
def _load_shared_model(checkpoint: str, device: str):
    """Load one immutable inference model per checkpoint/device per process."""
    return load_model(checkpoint, device=device)


class NeuralAIService:
    """Own a per-game MCTS instance while sharing immutable model weights."""

    def __init__(
        self,
        *,
        simulations: int = 64,
        checkpoint: str | None = None,
        device: str | None = None,
    ) -> None:
        self.checkpoint = str(
            Path(checkpoint or os.getenv(
                "QUORIDOR_NEURAL_CHECKPOINT",
                "models/checkpoints/neural_v2.pt",
            )).expanduser()
        )
        self.device = device or os.getenv("QUORIDOR_NEURAL_DEVICE", "cpu")
        self.simulations = int(simulations)
        if self.simulations < 1:
            raise ValueError("simulations must be positive")

        checkpoint_path = Path(self.checkpoint)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Neural checkpoint not found: {checkpoint_path}. "
                "Set QUORIDOR_NEURAL_CHECKPOINT to a valid checkpoint."
            )

        model = _load_shared_model(str(checkpoint_path.resolve()), self.device)
        self.search = MCTS(
            model,
            simulations=self.simulations,
            c_puct=1.5,
            device=self.device,
            progressive_widening=True,
            initial_wall_candidates=8,
            randomize_selection_ties=False,
        )

    def choose_action(self, state: GameState) -> dict[str, Any]:
        if state.winner is not None:
            raise ValueError("Cannot search a terminal game state")

        started = time.perf_counter()
        action_index, visits = self.search.choose_action(
            state,
            temperature=0.0,
            add_root_noise=False,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        stats = dict(self.search.last_search_stats)
        policy_mask = list(stats.get("root_policy_mask", sorted(visits)))
        policy_mask_set = set(policy_mask)
        policy_target = {
            str(action): float(probability)
            for action, probability in visits.items()
            if action in policy_mask_set and probability > 0
        }

        kind, payload = decode_action(action_index)
        if kind == "move":
            action = {"type": "move", "destination": list(payload)}
        else:
            action = {
                "type": "wall",
                "orientation": payload.orientation,
                "x": payload.x,
                "y": payload.y,
            }

        # Keep the API payload compact. Full search diagnostics remain
        # available in the in-memory search object during development.
        summary_stats = {
            key: stats.get(key)
            for key in (
                "simulations",
                "expanded_nodes",
                "nn_evaluations",
                "terminal_nodes",
                "root_value",
                "root_legal_actions",
                "root_active_actions",
                "root_active_pawn_actions",
                "root_active_wall_actions",
                "root_pending_wall_actions",
                "root_pawn_visits",
                "root_wall_visits",
                "root_pawn_visit_ratio",
                "root_wall_visit_ratio",
                "root_visit_entropy",
            )
        }
        summary_stats["root_policy_mask"] = policy_mask

        return {
            "action": action,
            "action_index": int(action_index),
            "score": float(stats.get("root_value", 0.0)),
            "depth": int(stats.get("max_leaf_depth", 0)),
            "elapsed_ms": elapsed_ms,
            "timed_out": False,
            "nodes": int(stats.get("expanded_nodes", 0)),
            "statistics": summary_stats,
            "policy_target": policy_target,
            "policy_mask": policy_mask,
        }
