from pathlib import Path
import os

from quoridor.engine import (
    Wall,
    apply_move,
    apply_wall,
    validate_state,
)
from quoridor.neural_ai.encoder import encode_action

from backend.game_manager import GameSession
from backend.services.neural_ai_service import NeuralAIService
from training.manual_game_recorder import ManualGameRecorder


class GameService:
    """Coordinates one human-vs-Neural-MCTS game and records every ply."""

    def __init__(self, session: GameSession):
        self.session = session
        self.ai_service = NeuralAIService(simulations=session.ai_simulations)
        self.recorder = ManualGameRecorder(
            os.getenv("QUORIDOR_MANUAL_DATA_DIR", "data/manual_games/web"),
            players={
                "0": "Human" if session.human_player == 0 else "Neural AI",
                "1": "Human" if session.human_player == 1 else "Neural AI",
            },
            checkpoint=self.ai_service.checkpoint,
            game_id=session.game_id,
            initial_state=session.state,
        )
        self._recording_finalized = False

    def _record_human_action(self, action_index: int) -> None:
        self.recorder.record_action(
            action_index,
            actor_source="human",
            actor_name=f"Human (player {self.session.human_player})",
        )
        self._finalize_if_terminal()

    def _finalize_if_terminal(self) -> None:
        if not self._recording_finalized and self.session.state.winner in (0, 1):
            self.recorder.finish(status="completed")
            self._recording_finalized = True

    def abort(self, reason: str = "Game deleted or abandoned") -> None:
        """Preserve unfinished games without assigning a false draw outcome."""
        if not self._recording_finalized and self.session.state.winner is None:
            self.recorder.finish(status="aborted", notes=reason)
            self._recording_finalized = True

    def human_move(self, destination: tuple[int, int]) -> dict:
        session = self.session
        if session.status() != "in_progress":
            raise ValueError("Permainan sudah selesai.")
        if session.state.current_player != session.human_player:
            raise ValueError("Sekarang giliran AI.")

        action_index = encode_action(("move", destination))
        new_state = apply_move(session.state, destination, session.human_player)
        validate_state(new_state)
        session.state = new_state
        self._record_human_action(action_index)

        session.history.append({
            "ply": new_state.ply,
            "player": session.human_player,
            "action": {"type": "move", "destination": list(destination)},
        })
        return session.to_dict()

    def human_wall(self, orientation: str, x: int, y: int) -> dict:
        session = self.session
        if session.status() != "in_progress":
            raise ValueError("Permainan sudah selesai.")
        if session.state.current_player != session.human_player:
            raise ValueError("Sekarang giliran AI.")
        if orientation not in ("H", "V"):
            raise ValueError("Orientasi dinding harus H atau V.")

        wall = Wall(orientation=orientation, x=x, y=y)
        action_index = encode_action(("wall", wall))
        new_state = apply_wall(session.state, wall, session.human_player)
        validate_state(new_state)
        session.state = new_state
        self._record_human_action(action_index)

        session.history.append({
            "ply": new_state.ply,
            "player": session.human_player,
            "action": {
                "type": "wall",
                "orientation": orientation,
                "x": x,
                "y": y,
            },
        })
        return session.to_dict()

    def ai_move(self) -> dict:
        session = self.session
        if session.status() != "in_progress":
            raise ValueError("Permainan sudah selesai.")
        if session.state.current_player != session.ai_player:
            raise ValueError("Sekarang giliran human.")

        result = self.ai_service.choose_action(session.state)
        action = result["action"]

        if action["type"] == "move":
            new_state = apply_move(
                session.state,
                tuple(action["destination"]),
                session.ai_player,
            )
        else:
            wall = Wall(
                orientation=action["orientation"],
                x=action["x"],
                y=action["y"],
            )
            new_state = apply_wall(session.state, wall, session.ai_player)

        validate_state(new_state)
        session.state = new_state

        self.recorder.record_action(
            result["action_index"],
            actor_source="ai",
            actor_name="Neural MCTS",
            policy_target=result["policy_target"],
            policy_mask=result["policy_mask"],
        )
        self._finalize_if_terminal()

        analysis = {
            key: result[key]
            for key in (
                "score", "depth", "elapsed_ms", "timed_out", "nodes", "statistics"
            )
        }
        session.history.append({
            "ply": new_state.ply,
            "player": session.ai_player,
            "action": action,
            "analysis": analysis,
        })

        return {
            "action": action,
            **analysis,
            "game": session.to_dict(),
        }
