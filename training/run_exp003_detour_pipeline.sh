#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-.venv/bin/python}"
if [[ ! -x "$PYTHON" ]]; then PYTHON=python3; fi

OUT_DIR="data/diagnostics/neural_baseline_vs_advanced_20261202"
EXP3_DIR="data/experiments/exp_003"
V2_CKPT="models/checkpoints/neural_v2.pt"
V3_CAND="models/checkpoints/cand_exp003_dagger_v1.pt"
DEVICE="${DEVICE:-cpu}"
SEED="${SEED:-20261202}"

mkdir -p "$OUT_DIR" "$EXP3_DIR" models/checkpoints

echo "=== [1/4] Verifikasi Konfigurasi Produksi (neural_v2.pt, no-repeat=False) ==="
"$PYTHON" - << 'PYEOF'
from pathlib import Path
svc = Path("backend/services/neural_ai_service.py")
txt = svc.read_text(encoding="utf-8")
assert "models/checkpoints/neural_v2.pt" in txt, "Produksi belum mengarah ke neural_v2.pt!"
assert "avoid_recent_state_repetition=True" not in txt, "avoid_recent_state_repetition harus nonaktif di produksi!"
print("OK: backend/services/neural_ai_service.py aktif dengan neural_v2.pt dan avoid_recent_state_repetition=False")
PYEOF

echo -e "\n=== [2/4] Uji Isolasi Budget Scaling neural_v2 (Budget 128 & 256, 2 Pairs) ==="
for B in 128 256; do
  RPT="$OUT_DIR/neural_v2_budget_${B}_2pairs.json"
  "$PYTHON" -m training.evaluate_mcts_vs_advanced_heuristic "$V2_CKPT" \
    --label "neural_v2_b${B}" \
    --budget "$B" \
    --pairs 2 \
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
print(f"Budget $B -> overall: {d['overall']}")
for i, g in enumerate(d["games"], 1):
    print(f"  G{i:02d} | seed={g['seed']} | MCTS=P{g['mcts_player']} | {g['result_for_mcts']:4s} | plies={g['plies']:3d}")
PYEOF
done

echo -e "\n=== [3/4] Hard-Position Harvesting (DAgger) dari Labirin & Osilasi ==="
"$PYTHON" - << 'PYEOF'
import json, math, random
from pathlib import Path
from quoridor.engine import GameState, shortest_distance
from quoridor.neural_ai.encoder import apply_action_index, encode_action, encode_state, legal_action_indices
from quoridor.advanced_ai import AIConfig, QuoridorAI

diag_path = Path("data/diagnostics/neural_baseline_vs_advanced_20261202/cand_exp002_joint_v1_budget_64.json")
exp2_train = Path("data/experiments/exp_002/splits/train_40g.jsonl")
out_harvest = Path("data/experiments/exp_003/hard_maze_oracle.jsonl")
out_merged = Path("data/experiments/exp_003/train_exp003_merged.jsonl")

diag = json.loads(diag_path.read_text(encoding="utf-8"))
oracle = QuoridorAI(AIConfig(time_limit=0.5, max_depth=5))

seen_states = set()
harvested = []

for g_idx, game in enumerate(diag["games"], 1):
    state = GameState.initial()
    recent_pawns = {0: [state.pawns[0]], 1: [state.pawns[1]]}
    for turn in game["turns"]:
        player = state.current_player
        own_d = shortest_distance(state, player)
        opp_d = shortest_distance(state, 1 - player)
        is_oscillating = len(recent_pawns[player]) >= 4 and len(set(recent_pawns[player][-4:])) <= 2
        is_hard_maze = (own_d is not None and own_d >= 12) or is_oscillating

        if turn["agent"] == "mcts" and is_hard_maze:
            encoded = encode_state(state)
            state_sig = json.dumps(encoded, separators=(",", ":"))
            if state_sig not in seen_states:
                seen_states.add(state_sig)
                res = oracle.choose_action(state)
                act = res.action
                payload = act.destination if act.kind == "move" else act.wall
                oracle_idx = encode_action((act.kind, payload))
                mask = legal_action_indices(state)
                if oracle_idx in mask:
                    # Kalibrasi target value: gabungkan skor minimax oracle + selisih jarak jalur
                    dist_diff = (opp_d - own_d) / 20.0 if (own_d is not None and opp_d is not None) else 0.0
                    raw_val = 0.6 * math.tanh(res.score / 15.0) + 0.4 * math.tanh(dist_diff)
                    val = round(max(-0.99, min(0.99, raw_val)), 4)
                    harvested.append({
                        "state": encoded,
                        "policy": {str(oracle_idx): 1.0},
                        "policy_mask": mask,
                        "value": val,
                        "game_id": 3000 + g_idx,
                        "ply": state.ply,
                        "player": player,
                        "source": "exp003_hard_maze_oracle",
                    })

        next_state = apply_action_index(state, turn["action_index"])
        if next_state.pawns[player] != state.pawns[player]:
            recent_pawns[player].append(next_state.pawns[player])
        state = next_state

out_harvest.write_text("\n".join(json.dumps(r) for r in harvested) + "\n", encoding="utf-8")

# Oversample posisi labirin 3x agar gradien seimbang dengan 2.926 record exp_002
base_lines = [line.strip() for line in exp2_train.open(encoding="utf-8") if line.strip()]
harvest_lines = [json.dumps(r) for r in harvested]
merged_lines = base_lines + (harvest_lines * 3)
rng = random.Random(20261202)
rng.shuffle(merged_lines)
out_merged.write_text("\n".join(merged_lines) + "\n", encoding="utf-8")

pawn_oracle = sum(1 for r in harvested if int(next(iter(r["policy"]))) < 81)
wall_oracle = len(harvested) - pawn_oracle
print(f"Unique hard maze states harvested : {len(harvested)} (oracle pawn={pawn_oracle}, wall={wall_oracle})")
print(f"Merged training dataset size      : {len(merged_lines)} records -> {out_merged}")
PYEOF

echo -e "\n=== [4/4] Training & Evaluasi Kandidat exp_003 ($V3_CAND) ==="
"$PYTHON" -m training.train "$EXP3_DIR/train_exp003_merged.jsonl" \
  --output "$V3_CAND" \
  --epochs 15 \
  --batch-size 64 \
  --learning-rate 1e-3 \
  --value-loss-weight 1.0 \
  --weight-decay 1e-4 \
  --channels 64 \
  --residual-blocks 4 \
  --device "$DEVICE" \
  --seed "$SEED"

"$PYTHON" - << 'PYEOF'
import json, torch
from pathlib import Path
from quoridor.neural_ai.policy import load_model
from training.train import load_samples, build_training_tensors

for split_name, path in [
    ("exp002_val_10g", Path("data/experiments/exp_002/splits/val_10g.jsonl")),
    ("exp003_hard_maze", Path("data/experiments/exp_003/hard_maze_oracle.jsonl")),
]:
    samples = load_samples(path)
    x, target_p, mask, target_v = build_training_tensors(samples)
    for name, ckpt in [("neural_v2", "models/checkpoints/neural_v2.pt"),
                       ("cand_exp003", "models/checkpoints/cand_exp003_dagger_v1.pt")]:
        model = load_model(ckpt, device="cpu")
        model.eval()
        with torch.inference_mode():
            logits, pred_v = model(x)
            masked_logits = logits.masked_fill(~mask, -torch.inf)
            log_probs = torch.log_softmax(masked_logits, dim=1).masked_fill(~mask, 0.0)
            ce = -(target_p * log_probs).sum(dim=1).mean().item()
            top1 = (masked_logits.argmax(dim=1) == target_p.argmax(dim=1)).float().mean().item()
            mse = torch.nn.functional.mse_loss(pred_v, target_v).item()
        print(f"[{split_name:16s}] {name:12s} | policy_CE={ce:.4f} | top1={top1:.3f} | value_MSE={mse:.4f}")
PYEOF

"$PYTHON" -m training.evaluate_mcts_vs_advanced_heuristic "$V3_CAND" \
  --label cand_exp003_dagger_v1 \
  --budget 64 \
  --pairs 10 \
  --seed "$SEED" \
  --max-plies 200 \
  --device "$DEVICE" \
  --heuristic-time-limit 0.5 \
  --heuristic-max-depth 5 \
  --progressive-widening \
  --output "$OUT_DIR/cand_exp003_dagger_v1_budget_64.json"
