"""Observational baseline profile for the current neural MCTS."""
from __future__ import annotations
import argparse, json, random, statistics, time
from collections import Counter
from pathlib import Path
import torch
from quoridor.engine import GameState, PROFILE, clear_has_path_cache, reset_profile
from quoridor.neural_ai.encoder import legal_action_indices, apply_action_index
from quoridor.neural_ai.mcts import MCTS
from quoridor.neural_ai.policy import load_model

def pct(xs, p):
    if not xs: return 0.0
    ys = sorted(xs)
    return float(ys[min(len(ys)-1, round((len(ys)-1)*p))])

def make_positions(seed, count, max_ply):
    rng = random.Random(seed)
    targets = sorted(set(round(max_ply*i/(count-1)) for i in range(count)))
    state, rows = GameState.initial(), []
    for target in targets:
        while state.ply < target and state.winner is None:
            legal = legal_action_indices(state)
            pawn = [a for a in legal if a < 81]
            walls = [a for a in legal if a >= 81]
            pool = pawn if pawn and walls and rng.random() < .65 else walls if pawn and walls else legal
            state = apply_action_index(state, rng.choice(pool))
        if state.winner is not None: break
        rows.append({"id": f"seed{seed}_ply{state.ply:03d}", "target_ply": target, "state": state})
    return rows

def profile(mcts, item):
    clear_has_path_cache()
    reset_profile()
    start = time.perf_counter()
    visits = mcts.search(item["state"], add_root_noise=False)
    elapsed = time.perf_counter() - start
    s = mcts.last_search_stats

    required_stats = {
        "simulations", "expanded_nodes", "nn_evaluations", "terminal_nodes",
        "selection_calls_by_depth", "expanded_nodes_by_depth",
        "nn_evaluations_by_depth", "max_leaf_depth", "average_leaf_depth",
        "root_network_prior_entropy", "root_visit_entropy",
        "root_pawn_visit_ratio", "root_wall_visit_ratio",
        "root_legal_actions", "root_active_actions",
        "root_active_pawn_actions", "root_active_wall_actions",
        "root_pending_wall_actions", "root_action_stats",
    }
    missing = sorted(required_stats - s.keys())
    if missing:
        raise RuntimeError(f"MCTS profiling stats contract changed; missing: {missing}")
    if s["simulations"] != mcts.simulations:
        raise RuntimeError(
            f"Expected {mcts.simulations} simulations, got {s['simulations']}"
        )
    if sum(visits.values()) and abs(sum(visits.values()) - 1.0) > 1e-6:
        raise RuntimeError("MCTS root visit policy does not sum to 1")

    actions = list(s["root_action_stats"].values())
    pawn = [a for a in actions if a.get("category") == "pawn"]
    wall = [a for a in actions if a.get("category") == "wall"]
    return {
        "position_id": item["id"], "target_ply": item["target_ply"],
        "actual_ply": item["state"].ply, "walls_on_board": len(item["state"].walls),
        "search_seconds": elapsed, "simulations": s.get("simulations", 0),
        "root_legal_actions": s.get("root_legal_actions", 0),
        "root_active_actions": s.get("root_active_actions", 0),
        "root_active_pawn_actions": s.get("root_active_pawn_actions", 0),
        "root_active_wall_actions": s.get("root_active_wall_actions", 0),
        "root_pending_wall_actions": s.get("root_pending_wall_actions", 0),
        "expanded_nodes": s.get("expanded_nodes", 0),
        "nn_evaluations": s.get("nn_evaluations", 0),
        "terminal_nodes": s.get("terminal_nodes", 0),
        "selection_calls_by_depth": s.get("selection_calls_by_depth", {}),
        "expanded_nodes_by_depth": s.get("expanded_nodes_by_depth", {}),
        "nn_evaluations_by_depth": s.get("nn_evaluations_by_depth", {}),
        "max_leaf_depth": s.get("max_leaf_depth", 0),
        "average_leaf_depth": s.get("average_leaf_depth", 0.0),
        "root_network_prior_entropy": s.get("root_network_prior_entropy", 0.0),
        "root_visit_entropy": s.get("root_visit_entropy", 0.0),
        "root_pawn_visit_ratio": s.get("root_pawn_visit_ratio", 0.0),
        "root_wall_visit_ratio": s.get("root_wall_visit_ratio", 0.0),
        "root_visited_actions": sum(a.get("visits", 0) > 0 for a in actions),
        "root_unvisited_active_actions": sum(a.get("active", False) and a.get("visits", 0) == 0 for a in actions),
        "root_pawn_visits": sum(a.get("visits", 0) for a in pawn),
        "root_wall_visits": sum(a.get("visits", 0) for a in wall),
        "engine_profile": dict(PROFILE),
        "visit_policy": {str(k): int(v) for k, v in sorted(visits.items())},
    }

def summarize(rows):
    keys = ["search_seconds", "root_legal_actions", "root_active_actions",
            "root_active_wall_actions", "root_pending_wall_actions", "expanded_nodes",
            "nn_evaluations", "max_leaf_depth", "average_leaf_depth",
            "root_visited_actions", "root_unvisited_active_actions",
            "root_pawn_visit_ratio", "root_wall_visit_ratio",
            "root_network_prior_entropy", "root_visit_entropy"]
    out = {"position_count": len(rows)}
    for key in keys:
        xs = [float(r[key]) for r in rows]
        out[key] = {"mean": statistics.fmean(xs), "median": statistics.median(xs),
                    "p90": pct(xs, .9), "min": min(xs), "max": max(xs)}
    depths = {k: Counter() for k in ("selection_calls_by_depth", "expanded_nodes_by_depth", "nn_evaluations_by_depth")}
    engine_calls = Counter()
    engine_times = Counter()
    for row in rows:
        for key in depths: depths[key].update({str(k): v for k, v in row[key].items()})
        engine_calls.update({
            k: row["engine_profile"][k]
            for k in ("has_path_calls", "blocked_calls")
        })
        engine_times.update({
            k: row["engine_profile"][k]
            for k in ("has_path_time", "blocked_time")
        })
    out["depth_totals"] = {k: dict(v) for k, v in depths.items()}
    out["engine_call_totals"] = dict(engine_calls)
    out["engine_time_totals_seconds"] = dict(engine_times)
    out["total_search_seconds"] = sum(r["search_seconds"] for r in rows)
    out["total_nn_evaluations"] = sum(r["nn_evaluations"] for r in rows)
    out["nn_evaluations_per_second"] = (
        out["total_nn_evaluations"] / out["total_search_seconds"]
        if out["total_search_seconds"] > 0 else 0.0
    )
    return out

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="models/checkpoints/neural_v1.pt")
    p.add_argument("--device", default="cpu")
    p.add_argument("--simulations", type=int, default=64)
    p.add_argument("--positions", type=int, default=12)
    p.add_argument("--seed", type=int, default=20261201)
    p.add_argument("--max-ply", type=int, default=36)
    p.add_argument("--output", default="data/diagnostics/mcts_baseline_profile/run_001/summary.json")
    a = p.parse_args()
    if a.positions < 2 or a.simulations < 1 or a.max_ply < 1: p.error("positions >= 2, simulations >= 1, max-ply >= 1 required")
    if not Path(a.checkpoint).is_file(): p.error(f"checkpoint not found: {a.checkpoint}")
    model = load_model(a.checkpoint, device=a.device)
    model.eval()
    corpus = make_positions(a.seed, a.positions, a.max_ply)
    if len(corpus) < 2: p.error("could not generate at least two non-terminal positions")
    # Exclude first-use framework overhead from measurements.
    MCTS(
        model, simulations=min(a.simulations, 8), c_puct=1.5,
        device=a.device, randomize_selection_ties=False,
        progressive_widening=True, initial_wall_candidates=8,
        category_balanced_prior=False, root_category_prior_mix=0.0,
        opening_goal_directed_prior=False,
        avoid_recent_state_repetition=False,
        widening_coefficient=2.0, widening_exponent=0.5,
        category_exploration=0.0, repetition_penalty=0.0,
        pawn_progress_bonus=0.0, wall_distance_weight=0.0,
        wall_route_weight=0.0,
    ).search(GameState.initial())
    mcts = MCTS(
        model, simulations=a.simulations, c_puct=1.5,
        device=a.device, randomize_selection_ties=False,
        progressive_widening=True, initial_wall_candidates=8,
        category_balanced_prior=False, root_category_prior_mix=0.0,
        opening_goal_directed_prior=False,
        avoid_recent_state_repetition=False,
        widening_coefficient=2.0, widening_exponent=0.5,
        category_exploration=0.0, repetition_penalty=0.0,
        pawn_progress_bonus=0.0, wall_distance_weight=0.0,
        wall_route_weight=0.0,
    )
    rows = [profile(mcts, item) for item in corpus]
    output = Path(a.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1, "experiment": "mcts_baseline_profile",
        "checkpoint": a.checkpoint, "device": a.device, "torch_version": torch.__version__,
        "torch_num_threads": torch.get_num_threads(),
        "configuration": {"simulations": a.simulations, "positions": a.positions,
            "seed": a.seed, "max_ply": a.max_ply, "c_puct": mcts.c_puct,
            "progressive_widening": True, "initial_wall_candidates": 8,
            "widening_coefficient": 2.0, "widening_exponent": .5,
            "root_noise": False, "category_exploration": 0.0,
            "repetition_penalty": 0.0, "pawn_progress_bonus": 0.0,
            "wall_distance_weight": 0.0, "wall_route_weight": 0.0,
            "root_category_prior_mix": 0.0, "opening_goal_directed_prior": False,
            "avoid_recent_state_repetition": False},
        "methodology": {"position_source": "seeded legal random playout",
            "pawn_sampling_probability_when_both_categories_legal": .65,
            "warmup_search_excluded": True, "path_cache_cleared_before_each_search": True,
            "training": False, "checkpoint_write": False,
            "production_source_modified": False,
            "warning": "Behavior/performance profile only, not a playing-strength evaluation."},
        "summary": summarize(rows), "positions": rows}
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "positions": len(rows),
        "mean_search_seconds": payload["summary"]["search_seconds"]["mean"],
        "mean_root_legal_actions": payload["summary"]["root_legal_actions"]["mean"],
        "mean_nn_evaluations": payload["summary"]["nn_evaluations"]["mean"],
        "mean_leaf_depth": payload["summary"]["average_leaf_depth"]["mean"]}, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
