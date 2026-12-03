#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-.venv/bin/python}"
if [[ ! -x "$PYTHON" ]]; then PYTHON=python3; fi

EXP2_TRAIN="data/experiments/exp_002/splits/train_40g.jsonl"
EXP2_VAL="data/experiments/exp_002/splits/val_10g.jsonl"
EXP4_DIR="data/experiments/exp_004"
OUT_DIR="data/diagnostics/neural_baseline_vs_advanced_20261202"
V2_CKPT="models/checkpoints/neural_v2.pt"
V2_WARM="models/checkpoints/neural_v2_warmstart.pt"
V4_CAND="models/checkpoints/cand_exp004_calibrated_v1.pt"
DEVICE="${DEVICE:-cpu}"
SEED="${SEED:-20261202}"

mkdir -p "$EXP4_DIR" "$OUT_DIR" models/checkpoints

echo "=== [1/4] Panen Multi-Seed Hard Maze (Train: 24 Seeds, Val: 6 Seeds) ==="
"$PYTHON" - << 'PYEOF'
import json, math, random
from pathlib import Path
import torch
from quoridor.engine import GameState, shortest_distance
from quoridor.neural_ai.encoder import (
    MOVE_ACTIONS, apply_action_index, encode_action, encode_state, legal_action_indices
)
from quoridor.neural_ai.mcts import MCTS
from quoridor.neural_ai.policy import load_model
from quoridor.advanced_ai import AIConfig, QuoridorAI

model = load_model(Path("models/checkpoints/neural_v2.pt"), device="cpu")
model.eval()

oracle_label = QuoridorAI(AIConfig(time_limit=0.35, max_depth=5))
oracle_roll = QuoridorAI(AIConfig(time_limit=0.06, max_depth=3))

def build_soft_policy(state: GameState, oracle_idx: int, mask: list[int], last_pos: tuple[int, int] | None) -> dict[str, float]:
    player = state.current_player
    own_before = shortest_distance(state, player)
    opp_before = shortest_distance(state, 1 - player)
    alt_weights: dict[int, float] = {}

    for idx in mask:
        if idx == oracle_idx:
            continue
        ns = apply_action_index(state, idx)
        if idx < MOVE_ACTIONS:
            own_after = shortest_distance(ns, player)
            if own_before is not None and own_after is not None:
                prog = own_before - own_after
                if prog > 0:
                    alt_weights[idx] = 2.0 * prog
                elif prog == 0 and ns.pawns[player] != last_pos:
                    alt_weights[idx] = 0.5
        else:
            opp_after = shortest_distance(ns, 1 - player)
            own_after = shortest_distance(ns, player)
            if opp_before is not None and opp_after is not None and own_before is not None and own_after is not None:
                net_gain = (opp_after - opp_before) - (own_after - own_before)
                if net_gain >= 2:
                    alt_weights[idx] = 0.5 * net_gain

    if not alt_weights:
        return {str(oracle_idx): 1.0}

    total_alt = sum(alt_weights.values())
    policy = {str(oracle_idx): 0.75}
    for idx, w in alt_weights.items():
        policy[str(idx)] = round(0.25 * (w / total_alt), 6)
    return policy

def calibrated_rollout_value(start_state: GameState, target_player: int, max_roll_plies: int = 36) -> float:
    st = start_state
    steps = 0
    while st.winner is None and steps < max_roll_plies:
        res = oracle_roll.choose_action(st)
        act = res.action
        payload = act.destination if act.kind == "move" else act.wall
        st = apply_action_index(st, encode_action((act.kind, payload)))
        steps += 1
    if st.winner is not None:
        sign = 1.0 if st.winner == target_player else -1.0
        return round(sign * (0.99 ** steps), 4)
    own_d = shortest_distance(st, target_player)
    opp_d = shortest_distance(st, 1 - target_player)
    if own_d is None or opp_d is None:
        return 0.0
    diff = max(-0.75, min(0.75, (opp_d - own_d) / 18.0))
    return round(diff * (0.99 ** steps), 4)

def harvest_seeds(seeds: list[int], game_id_offset: int, max_records: int) -> list[dict]:
    seen = set()
    records = []
    for s_idx, seed in enumerate(seeds):
        if len(records) >= max_records:
            break
        for mcts_player in (0, 1):
            if len(records) >= max_records:
                break
            rng = random.Random(seed)
            mcts = MCTS(model, simulations=64, c_puct=1.5, progressive_widening=True)
            heur = QuoridorAI(AIConfig(time_limit=0.25, max_depth=4))
            state = GameState.initial()
            pawn_hist = {0: [state.pawns[0]], 1: [state.pawns[1]]}

            while state.winner is None and state.ply < 160:
                p = state.current_player
                own_d = shortest_distance(state, p)
                is_osc = len(pawn_hist[p]) >= 4 and len(set(pawn_hist[p][-4:])) <= 2
                is_maze = (own_d is not None and own_d >= 12) or is_osc

                if p == mcts_player:
                    if is_maze and len(records) < max_records:
                        enc = encode_state(state)
                        sig = json.dumps(enc, separators=(",", ":"))
                        if sig not in seen:
                            seen.add(sig)
                            res = oracle_label.choose_action(state)
                            act = res.action
                            payload = act.destination if act.kind == "move" else act.wall
                            oracle_idx = encode_action((act.kind, payload))
                            mask = legal_action_indices(state)
                            if oracle_idx in mask:
                                last_pos = pawn_hist[p][-2] if len(pawn_hist[p]) >= 2 else None
                                soft_p = build_soft_policy(state, oracle_idx, mask, last_pos)
                                val = calibrated_rollout_value(state, p)
                                records.append({
                                    "state": enc,
                                    "policy": soft_p,
                                    "policy_mask": mask,
                                    "value": val,
                                    "game_id": game_id_offset + s_idx * 2 + mcts_player,
                                    "ply": state.ply,
                                    "player": p,
                                    "source": "exp004_calibrated_dagger",
                                })
                    act_idx, _ = mcts.choose_action(state, temperature=0.0, add_root_noise=False, rng=rng)
                else:
                    act = heur.choose_action(state).action
                    payload = act.destination if act.kind == "move" else act.wall
                    act_idx = encode_action((act.kind, payload))

                ns = apply_action_index(state, act_idx)
                if ns.pawns[p] != state.pawns[p]:
                    pawn_hist[p].append(ns.pawns[p])
                state = ns
    return records

train_seeds = list(range(20261300, 20261324))
val_seeds = list(range(20261400, 20261406))

train_maze = harvest_seeds(train_seeds, game_id_offset=4000, max_records=550)
val_maze = harvest_seeds(val_seeds, game_id_offset=5000, max_records=150)

Path("data/experiments/exp_004/maze_train.jsonl").write_text(
    "\n".join(json.dumps(r) for r in train_maze) + "\n", encoding="utf-8"
)
Path("data/experiments/exp_004/maze_val.jsonl").write_text(
    "\n".join(json.dumps(r) for r in val_maze) + "\n", encoding="utf-8"
)

base_lines = [l.strip() for l in Path("data/experiments/exp_002/splits/train_40g.jsonl").open(encoding="utf-8") if l.strip()]
merged = base_lines + [json.dumps(r) for r in train_maze]
rng = random.Random(20261202)
rng.shuffle(merged)
Path("data/experiments/exp_004/train_exp004_merged.jsonl").write_text("\n".join(merged) + "\n", encoding="utf-8")

print(f"Maze train unique states : {len(train_maze)}")
print(f"Maze val unique states   : {len(val_maze)} (disjoint seeds)")
print(f"Merged train total       : {len(merged)} (maze share = {len(train_maze)/len(merged):.1%})")
PYEOF

echo -e "\n=== [2/4] Warm-Start Fine-Tuning dari neural_v2 (lr=2e-4, 6 Epochs) ==="
"$PYTHON" - << 'PYEOF'
import torch
payload = torch.load("models/checkpoints/neural_v2.pt", map_location="cpu", weights_only=False)
warm = {
    "model_state_dict": payload["model_state_dict"],
    "model_config": payload.get("model_config", {"channels": 64, "residual_blocks": 4}),
}
torch.save(warm, "models/checkpoints/neural_v2_warmstart.pt")
print("Saved weights-only warmstart checkpoint: models/checkpoints/neural_v2_warmstart.pt")
PYEOF

"$PYTHON" -m training.train "$EXP4_DIR/train_exp004_merged.jsonl" \
  --checkpoint "$V2_WARM" \
  --output "$V4_CAND" \
  --epochs 6 \
  --batch-size 64 \
  --learning-rate 2e-4 \
  --value-loss-weight 1.0 \
  --weight-decay 2e-4 \
  --channels 64 \
  --residual-blocks 4 \
  --device "$DEVICE" \
  --seed "$SEED"

echo -e "\n=== [3/4] Dual Holdout Audit (exp002_val_10g & exp004_maze_val) ==="
"$PYTHON" - << 'PYEOF'
import torch
from pathlib import Path
from quoridor.neural_ai.policy import load_model
from training.train import load_samples, build_training_tensors

for split_name, path in [
    ("exp002_val_10g", Path("data/experiments/exp_002/splits/val_10g.jsonl")),
    ("exp004_maze_val", Path("data/experiments/exp_004/maze_val.jsonl")),
]:
    samples = load_samples(path)
    x, target_p, mask, target_v = build_training_tensors(samples)
    for name, ckpt in [("neural_v2", "models/checkpoints/neural_v2.pt"),
                       ("cand_exp004", "models/checkpoints/cand_exp004_calibrated_v1.pt")]:
        model = load_model(ckpt, device="cpu")
        model.eval()
        with torch.inference_mode():
            logits, pred_v = model(x)
            masked_logits = logits.masked_fill(~mask, -torch.inf)
            log_probs = torch.log_softmax(masked_logits, dim=1).masked_fill(~mask, 0.0)
            ce = -(target_p * log_probs).sum(dim=1).mean().item()
            top1 = (masked_logits.argmax(dim=1) == target_p.argmax(dim=1)).float().mean().item()
            mse = torch.nn.functional.mse_loss(pred_v, target_v).item()
            pawn_mass = torch.softmax(masked_logits, dim=1)[:, :81].sum(dim=1).mean().item()
        print(f"[{split_name:15s}] {name:12s} | policy_CE={ce:.4f} | top1={top1:.3f} | value_MSE={mse:.4f} | pawn_mass={pawn_mass:.3f}")
PYEOF

echo -e "\n=== [4/4] Evaluasi 20 Pertandingan Berpasangan vs advanced_ai (Budget 64) ==="
RPT="$OUT_DIR/cand_exp004_calibrated_v1_budget_64.json"
"$PYTHON" -m training.evaluate_mcts_vs_advanced_heuristic "$V4_CAND" \
  --label cand_exp004_calibrated_v1 \
  --budget 64 \
  --pairs 10 \
  --seed "$SEED" \
  --max-plies 200 \
  --device "$DEVICE" \
  --heuristic-time-limit 0.5 \
  --heuristic-max-depth 5 \
  --progressive-widening \
  --output "$RPT"

"$PYTHON" - << PYEOF
import json
d = json.load(open("$RPT"))
print("\n=== OVERALL CAND_EXP004 VS ADVANCED AI ===")
print(json.dumps(d["overall"], indent=2))
for i, g in enumerate(d["games"], 1):
    mcts_turns = [t for t in g["turns"] if t["agent"] == "mcts"]
    pawns = sum(1 for t in mcts_turns if t["action_kind"] == "pawn")
    walls = sum(1 for t in mcts_turns if t["action_kind"] == "wall")
    print(f"G{i:02d} | seed={g['seed']} | MCTS=P{g['mcts_player']} | {g['result_for_mcts']:4s} | plies={g['plies']:3d} | pawn/wall={pawns:2d}/{walls:2d}")
PYEOF
