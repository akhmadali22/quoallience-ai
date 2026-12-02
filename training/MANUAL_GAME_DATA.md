# Manual Quoridor game data collection

This workflow records human-vs-AI or human-vs-human games before self-play is
ready. It deliberately keeps raw game records separate from derived training
samples. No model, MCTS, or engine behavior is changed.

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

## Play against the neural AI from a terminal

A minimal playable terminal interface is included. It uses the existing engine,
checkpoint loader, and MCTS, and records both human moves and the AI's actual
MCTS visit distribution.

```bash
python -m training.play_manual \\
    --checkpoint models/checkpoints/neural_v1.pt \\
    --human-player 0 \\
    --simulations 64 \\
    --output-dir data/manual_games/session_001
```

Controls:

- `m x y`: move pawn to square (x,y), coordinates 0..8.
- `h x y`: place horizontal wall, coordinates 0..7.
- `v x y`: place vertical wall, coordinates 0..7.
- `q`: abort and preserve the game as aborted.

Player A (0) starts at the bottom and moves toward row 0. Player B (1) starts
at the top and moves toward row 8. Use `--human-player 1` to play as B.
The default maximum ply limit is 200; hitting it records an aborted game, not
a draw. Change it with `--max-plies` if needed.

## Recording API

The recorder is UI-independent. The existing manual-play interface can call it
at the point where a legal action has been selected:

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
python -m training.convert_manual_games data/manual_games/session_001/games.jsonl
python -m training.validate_manual_replay data/manual_games/session_001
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

The terminal interface provides a first end-to-end manual-play route. It does not
modify the model or start training. A graphical UI can later use the same
recorder API.
