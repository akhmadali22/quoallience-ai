#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-.venv/bin/python}"
if [[ ! -x "$PYTHON" ]]; then PYTHON=python3; fi

DATASET="${DATASET:-data/experiments/exp_002/decisive_games_joint.jsonl}"
SPLIT_DIR="${SPLIT_DIR:-data/experiments/exp_002/splits}"
CANDIDATE="${CANDIDATE:-models/checkpoints/cand_exp002_joint_v1.pt}"
INCUMBENT="${INCUMBENT:-models/checkpoints/neural_v1.pt}"
OUT_DIR="${OUT_DIR:-data/diagnostics/neural_baseline_vs_advanced_20261202}"
DEVICE="${DEVICE:-cpu}"
SEED="${SEED:-20261202}"

mkdir -p "$SPLIT_DIR" "$OUT_DIR" "$(dirname "$CANDIDATE")"

echo "=== [1/4] Split Dataset Bebas Kebocoran game_id (40 Train / 10 Val) ==="
"$PYTHON" - << PYEOF
import json, random
from pathlib import Path

src = Path("$DATASET")
out_dir = Path("$SPLIT_DIR")

rows = [json.loads(line) for line in src.open(encoding="utf-8") if line.strip()]
game_ids = sorted({r["game_id"] for r in rows})
rng = random.Random($SEED)
rng.shuffle(game_ids)

val_ids = set(game_ids[:10])
train_ids = set(game_ids[10:])
assert len(train_ids & val_ids) == 0, "Kebocoran game_id terdeteksi!"

train_rows = [r for r in rows if r["game_id"] in train_ids]
val_rows = [r for r in rows if r["game_id"] in val_ids]

(out_dir / "train_40g.jsonl").write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")
(out_dir / "val_10g.jsonl").write_text("\n".join(json.dumps(r) for r in val_rows) + "\n", encoding="utf-8")

print(f"Train split : {len(train_ids)} games, {len(train_rows)} records")
print(f"Val split   : {len(val_ids)} games, {len(val_rows)} records")
print(f"Overlap IDs : {len(train_ids & val_ids)}")
PYEOF

echo -e "\n=== [2/4] Training Kandidat $CANDIDATE ==="
"$PYTHON" -m training.train "$SPLIT_DIR/train_40g.jsonl" --output "$CANDIDATE" --epochs 15 --batch-size 64 --learning-rate 1e-3 --value-loss-weight 1.0 --weight-decay 1e-4 --channels 64 --residual-blocks 4 --device "$DEVICE" --seed "$SEED"

echo -e "\n=== [3/4] Holdout Validation Audit (Incumbent vs Candidate) ==="
"$PYTHON" - << PYEOF
import torch
from pathlib import Path
from quoridor.neural_ai.policy import load_model
from training.train import load_samples, build_training_tensors

val_samples = load_samples(Path("$SPLIT_DIR/val_10g.jsonl"))
x, target_p, mask, target_v = build_training_tensors(val_samples)

for name, ckpt in [("incumbent (neural_v1)", "$INCUMBENT"), ("candidate (cand_exp002)", "$CANDIDATE")]:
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
    print(f"{name:26s} | val_policy_CE={ce:.4f} | top1_acc={top1:.3f} | val_value_MSE={mse:.4f} | pred_pawn_mass={pawn_mass:.3f}")
PYEOF

echo -e "\n=== [4/4] Evaluasi 20 Pertandingan Berpasangan vs advanced_ai ==="
REPORT="$OUT_DIR/cand_exp002_joint_v1_budget_64.json"
"$PYTHON" -m training.evaluate_mcts_vs_advanced_heuristic "$CANDIDATE" --label cand_exp002_joint_v1 --budget 64 --pairs 10 --seed "$SEED" --max-plies 200 --device "$DEVICE" --heuristic-time-limit 0.5 --heuristic-max-depth 5 --progressive-widening --output "$REPORT"

"$PYTHON" - << PYEOF
import json
d = json.load(open("$REPORT"))
print("\n=== RINGKASAN SKOR KANDIDAT VS ADVANCED AI ===")
print(json.dumps(d["overall"], indent=2))
for i, g in enumerate(d["games"], 1):
    mcts_turns = [t for t in g["turns"] if t["agent"] == "mcts"]
    pawns = sum(1 for t in mcts_turns if t["action_kind"] == "pawn")
    walls = sum(1 for t in mcts_turns if t["action_kind"] == "wall")
    print(f"G{i:02d} | seed={g['seed']} | MCTS=P{g['mcts_player']} | {g['result_for_mcts']:4s} | plies={g['plies']:3d} | pawn/wall={pawns:2d}/{walls:2d}")
PYEOF
