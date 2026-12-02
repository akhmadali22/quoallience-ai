# Manual Quoridor game data collection

This workflow records human-vs-Neural-MCTS games through the existing Vue frontend
and FastAPI backend. It deliberately keeps raw game records separate from
derived training samples. No model, MCTS, or engine behavior is changed.

## Files

- `pending/<game_id>.json`: atomically updated snapshot of an in-progress game,
  rewritten after every move so an interrupted session is not silently lost.
- `games.jsonl`: one raw record per finalized game, including every pre-action
  state, complete legal-action mask, selected action, actor source, and result.
- `value_replay.jsonl`: all positions from completed games, labeled from the
  side-to-move perspective. Compatible with the input schema of
  `training.train_value_only`.
- `policy_replay.jsonl`: selected action targets with legal masks. Human moves
  are marked `human_action_imitation`; explicitly recorded search distributions
  are marked `recorded_search_distribution`.

Aborted games remain in `games.jsonl` for analysis but do not produce training
samples. If the application exits unexpectedly, the latest in-progress snapshot
remains under `pending/`; it is preserved for recovery but is not converted into
training data automatically. A draw must be explicitly finalized as a draw. Reaching a move limit
or closing the application must not silently become a draw.

## Play against Neural MCTS in the Vue frontend

The primary manual-play interface is the existing Vue game screen. FastAPI
uses the neural checkpoint and MCTS for AI turns, and records every human and
AI action through `ManualGameRecorder`. The frontend simulation selector is
passed to the backend when a new game is created.

Configure the backend before starting it:

```bash
export QUORIDOR_NEURAL_CHECKPOINT=models/checkpoints/neural_v1.pt
export QUORIDOR_NEURAL_DEVICE=cpu
export QUORIDOR_MANUAL_DATA_DIR=data/manual_games/web
```

From the repository root, start the FastAPI backend with `uvicorn backend.main:app --reload --port 8000`. In another terminal, run `cd frontend && npm run dev`, then open the Vue frontend and start a new game. Choose 32, 64, 128, or 256 simulations
in the game controls. The default is 64. Player A (0) starts at the bottom and
moves toward row 0; Player B (1) starts at the top and moves toward row 8.

Starting another game or deleting an unfinished game finalizes the previous
match as `aborted`. Completed matches are finalized with the engine-reported
winner. An interrupted backend process leaves the last atomic snapshot under
`pending/`; it is not silently treated as a draw.

## Optional terminal fallback

The `training.play_manual` command remains available for headless debugging,
but it is no longer the primary manual-play interface.

## Recording API

The recorder is UI-independent. The backend game service calls it after a legal
action has been selected:

```python
from training.manual_game_recorder import ManualGameRecorder
from quoridor.neural_ai.encoder import legal_action_indices

recorder = ManualGameRecorder(
    "data/manual_games/session_001",
    players={"0": "Human", "1": "Neural AI"},
    checkpoint="models/checkpoints/neural_v1.pt",
)

# After the game UI resolves a legal action index:
action_index = legal_action_indices(recorder.state)[0]
recorder.record_action(action_index, actor_source="human", actor_name="Human")

# For an AI action, record its actual search distribution when available:
# recorder.record_action(
#     action_index,
#     actor_source="ai",
#     actor_name="Neural AI",
#     policy_target={40: 0.7, 41: 0.3},
#     policy_mask=search_stats["root_policy_mask"],
# )

# Once the engine reports a winner:
recorder.finish(status="completed")
# Or for a genuine draw:
# recorder.finish(status="draw")
# If the game is interrupted:
# recorder.finish(status="aborted", notes="application closed")
```

The recorder validates that each selected action is legal for the exact
pre-action state. It records the encoded state and the full legal action set
before applying the move.

## Convert and validate

After one or more games have been finalized:

```bash
python -m training.convert_manual_games data/manual_games/web/games.jsonl
python -m training.validate_manual_replay data/manual_games/web
```

The converter writes the two replay files beside `games.jsonl`. It rejects
duplicate game IDs and malformed result metadata.

## Training cautions

1. Value targets use the final result from the perspective of the player who
   was about to move in each stored position: +1 win, -1 loss, 0 draw.
2. Human one-hot policy targets mean "imitate this human action", not "this is
   the best action". Do not mix weak human actions into policy training as if
   they were MCTS-quality targets.
3. AI moves enter policy replay only if a real search distribution was supplied
   to the recorder. Pass the MCTS admitted-action mask as `policy_mask` when
   progressive widening is active; do not substitute all legal actions. A
   selected AI action alone is not treated as a policy distribution.
4. The value-only trainer now groups validation by `game_id` when every sample
   has one, preventing positions from the same trajectory from leaking across
   train/validation. If `game_id` is missing, it warns and falls back to a row
   split; do not use that fallback for a serious validation claim.
5. Keep sessions/checkpoints separate. Do not overwrite raw game logs or use
   the same games in both training and evaluation.
6. Collect multiple games with varied seats, opponents, and openings. One game
   is a recording smoke test, not a useful training corpus.

The Vue/FastAPI integration is the primary end-to-end manual-play route. The
terminal interface remains an optional fallback. Recording does not modify the
model or start training.
