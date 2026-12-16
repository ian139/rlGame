"""Official 48-round StrikeBench 2 1v1 Arena benchmark for Eyes-Combat-RL (`eyes_combat:v6_best`).

Runs balanced T/CT matches against all 4 local opponents (`rl_cs10k`, `cautious`,
`scripted_default`, `aggressive`) across all 3 Dust II 1v1 cover scenarios and 2 seeds
using real 3D Metal POV pixels via `run_round`, renders a 1920x1080 64 FPS dual-POV
showcase replay, and refits Bradley-Terry Elo across `outputs/strikebench_v2/leaderboard.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cs2rl.strikebench.agents import create_agent
from cs2rl.strikebench.elo import compute_bradley_terry_elo
from cs2rl.strikebench.eyes_policy import FrozenEyesEncoder
from cs2rl.strikebench.metal_renderer import MetalPOVRenderer, MetalRendererConfig
from cs2rl.strikebench.perception_probe import DEFAULT_GATE_MIX_CKPT
from cs2rl.strikebench.runner import run_round
from cs2rl.strikebench.scenarios import resolve_strikebench_scenarios
from cs2rl.strikebench.video import render_replay_videos
from scripts.train_eyes_combat_ppo import EyesCombatAgent


def _mean_ci95(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    arr = np.asarray(vals, dtype=np.float64)
    m = float(arr.mean())
    if arr.size < 2:
        return round(m, 1), 0.0
    ci = 1.96 * float(arr.std(ddof=1)) / math.sqrt(float(arr.size))
    return round(m, 1), round(ci, 1)


def _model_kind(name: str) -> str:
    if name.startswith(("gemini:", "muse:", "openai:", "anthropic:")):
        return "VLM / LLM"
    if name.startswith(("rl_", "eyes_rl:", "eyes_combat:")):
        return "Visual RL"
    return "Tactical Baseline"


def main() -> None:
    ap = argparse.ArgumentParser(description="Official 48-round 1v1 Arena Elo eval for EyesCombatRL")
    ap.add_argument("--ckpt", type=str, default="outputs/eyes_rl_v5/combat_best.pt")
    ap.add_argument("--model-id", type=str, default="eyes_combat:v6_best")
    ap.add_argument("--leaderboard", type=str, default="outputs/strikebench_v2/leaderboard.json")
    ap.add_argument("--replay-dir", type=str, default="outputs/strikebench_v2")
    ap.add_argument("--opponents", type=str, default="rl_cs10k,cautious,scripted_default,aggressive")
    args = ap.parse_args()

    t0 = time.perf_counter()
    lb_path = Path(args.leaderboard)
    replay_dir = Path(args.replay_dir)
    replay_dir.mkdir(parents=True, exist_ok=True)
    lb = json.loads(lb_path.read_text(encoding="utf-8"))

    model_id = args.model_id
    opponents = [x.strip() for x in args.opponents.split(",") if x.strip()]
    scenarios = resolve_strikebench_scenarios(["sb_1v1_a_long", "sb_1v1_mid", "sb_1v1_b_site"])
    seeds = [0, 1]

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    eyes = FrozenEyesEncoder(DEFAULT_GATE_MIX_CKPT).to(device).eval()
    cand = EyesCombatAgent(args.ckpt, eyes_encoder=eyes, name=model_id)
    renderer = MetalPOVRenderer(
        MetalRendererConfig(width=eyes.img_width, height=eyes.img_height, max_views=2, shadows=True)
    )

    new_rounds: list[dict[str, Any]] = []
    best_showcase_spec: tuple[float, str, int, str, str] | None = None  # (score, sc_name, seed, side, opp_name)

    try:
        for opp_name in opponents:
            opp = create_agent(opp_name)
            opp_wins = 0
            opp_total = 0
            opp_dd: list[float] = []
            for sc in scenarios:
                for seed in seeds:
                    for side in ("T", "CT"):
                        t_ag = cand if side == "T" else opp
                        ct_ag = opp if side == "T" else cand
                        t_name = model_id if side == "T" else opp_name
                        ct_name = opp_name if side == "T" else model_id

                        res = run_round(
                            sc,
                            t_agent=t_ag,
                            ct_agent=ct_ag,
                            candidate_team=side,
                            seed=seed,
                            render_3d=True,
                            metal_renderer=renderer,
                            record_replay=False,
                        )
                        winner_model = t_name if res.winner == "T" else ct_name
                        cand_won = bool(res.candidate_won)
                        opp_wins += int(cand_won)
                        opp_total += 1
                        my_p = res.candidate_pillars
                        opp_p = res.opponent_pillars
                        t_p = my_p if side == "T" else opp_p
                        ct_p = opp_p if side == "T" else my_p
                        opp_dd.append(float(res.candidate_damage_diff))

                        rec = {
                            "scenario": sc.name,
                            "seed": int(seed),
                            "t_model": t_name,
                            "ct_model": ct_name,
                            "winner": res.winner,
                            "winner_model": winner_model,
                            "end_reason": res.end_reason,
                            "duration_sec": round(float(res.duration_sec), 2),
                            "steps": int(res.steps),
                            "replay_id": None,
                            "t_pillars": t_p.to_dict() if t_p is not None else {},
                            "ct_pillars": ct_p.to_dict() if ct_p is not None else {},
                        }
                        new_rounds.append(rec)

                        if cand_won and opp_name in ("aggressive", "scripted_default"):
                            ov_v = float(my_p.overall_score) if my_p is not None else 0.0
                            sh_score = (1000.0 if opp_name == "aggressive" else 800.0) + float(res.candidate_damage_diff) + ov_v
                            if best_showcase_spec is None or sh_score > best_showcase_spec[0]:
                                best_showcase_spec = (sh_score, sc.name, seed, side, opp_name)

            print(
                f"  vs {opp_name:18s}: {opp_wins:2d}/{opp_total} ({opp_wins/max(opp_total,1)*100:5.1f}%) | "
                f"mean_dmg_diff={float(np.mean(opp_dd)):+6.1f}",
                flush=True,
            )

        # Render 1920x1080 64 FPS Dual-POV showcase replay for the best EyesCombatRL win
        featured_replay_id: str | None = None
        if best_showcase_spec is not None:
            _, sc_name, seed, side, opp_name = best_showcase_spec
            sc = resolve_strikebench_scenarios([sc_name])[0]
            opp = create_agent(opp_name)
            t_ag = cand if side == "T" else opp
            ct_ag = opp if side == "T" else cand
            t_name = model_id if side == "T" else opp_name
            ct_name = opp_name if side == "T" else model_id
            slug = f"{model_id.replace(':', '_')}_vs_{opp_name}_{sc_name}_s{seed}_{side}"
            featured_replay_id = f"{slug}.json"
            replay_json_path = replay_dir / featured_replay_id
            print(f"[Showcase] Recording & rendering 1080p 64 FPS Dual-POV replay: {featured_replay_id} ...", flush=True)
            res = run_round(
                sc,
                t_agent=t_ag,
                ct_agent=ct_ag,
                candidate_team=side,
                seed=seed,
                render_3d=True,
                metal_renderer=renderer,
                record_replay=True,
                replay_path=replay_json_path,
                record_pov_jpegs=False,
            )
            render_replay_videos(replay_json_path, width=1920, height=1080, interp_factor=4)
            # Attach replay_id to matching round record
            for r in new_rounds:
                if r["scenario"] == sc_name and r["seed"] == seed and r["t_model"] == t_name and r["ct_model"] == ct_name:
                    r["replay_id"] = featured_replay_id
                    break
            # Add to showcase_replays (replacing any previous entry for model_id)
            showcases = [s for s in lb.get("showcase_replays", []) if model_id not in (s.get("t_model"), s.get("ct_model"))]
            showcases.insert(
                0,
                {
                    "replay_id": featured_replay_id,
                    "scenario": sc_name,
                    "t_model": t_name,
                    "ct_model": ct_name,
                    "winner": res.winner,
                    "winner_model": t_name if res.winner == "T" else ct_name,
                    "end_reason": res.end_reason,
                    "duration_sec": round(float(res.duration_sec), 2),
                    "video_slots": [0, 1],
                    "resolution": "1920x1080",
                    "fps": 64,
                },
            )
            lb["showcase_replays"] = showcases
    finally:
        renderer.close()

    # Merge rounds (replace any prior rounds involving model_id)
    kept_rounds = [r for r in lb.get("rounds", []) if model_id not in (r.get("t_model"), r.get("ct_model"))]
    all_rounds = kept_rounds + new_rounds
    lb["rounds"] = all_rounds
    lb["total_rounds"] = len(all_rounds)
    lb["generated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Refit Bradley-Terry Elo across ALL models
    elo_map = compute_bradley_terry_elo(all_rounds, anchor="scripted_default", anchor_elo=1000.0, n_boot=600, seed=42)

    # Preserve existing model metadata (tokens/cost/featured_replay_id) and update/add model_id
    existing_by_model = {m["model"]: m for m in lb.get("models", [])}
    all_model_names = sorted(elo_map.keys())
    updated_models: list[dict[str, Any]] = []

    for m_name in all_model_names:
        m_rounds = [r for r in all_rounds if r["t_model"] == m_name or r["ct_model"] == m_name]
        if not m_rounds:
            continue
        prev = existing_by_model.get(m_name, {})
        wins = 0
        t_w = t_n = ct_w = ct_n = 0
        dmg_diffs: list[float] = []
        ov_s: list[float] = []
        pe_s: list[float] = []
        ai_s: list[float] = []
        gs_s: list[float] = []
        h2h_w: dict[str, int] = {}
        h2h_n: dict[str, int] = {}
        for r in m_rounds:
            is_t = r["t_model"] == m_name
            opp_m = r["ct_model"] if is_t else r["t_model"]
            won = r["winner_model"] == m_name
            wins += int(won)
            if is_t:
                t_n += 1
                t_w += int(won)
            else:
                ct_n += 1
                ct_w += int(won)
            h2h_w[opp_m] = h2h_w.get(opp_m, 0) + int(won)
            h2h_n[opp_m] = h2h_n.get(opp_m, 0) + 1
            p = r.get("t_pillars" if is_t else "ct_pillars") or {}
            if p:
                dmg_diffs.append(float(p.get("damage_diff", 0.0)))
                ov_s.append(float(p.get("overall_score", 0.0)))
                pe_s.append(float(p.get("perception_score", 0.0)))
                ai_s.append(float(p.get("aim_score", 0.0)))
                gs_s.append(float(p.get("gamesense_score", 0.0)))

        ov_m, ov_ci = _mean_ci95(ov_s)
        pe_m, pe_ci = _mean_ci95(pe_s)
        ai_m, ai_ci = _mean_ci95(ai_s)
        gs_m, gs_ci = _mean_ci95(gs_s)
        er = elo_map[m_name]

        entry = dict(prev)
        entry.update(
            {
                "model": m_name,
                "kind": prev.get("kind") or _model_kind(m_name),
                "rounds": len(m_rounds),
                "wins": wins,
                "win_rate": round(wins / len(m_rounds), 4),
                "t_win_rate": round(t_w / max(t_n, 1), 4),
                "ct_win_rate": round(ct_w / max(ct_n, 1), 4),
                "mean_damage_diff": round(float(np.mean(dmg_diffs)), 1) if dmg_diffs else 0.0,
                "overall_score": ov_m,
                "overall_ci95": ov_ci,
                "perception_score": pe_m,
                "perception_ci95": pe_ci,
                "aim_score": ai_m,
                "aim_ci95": ai_ci,
                "gamesense_score": gs_m,
                "gamesense_ci95": gs_ci,
                "head_to_head": {k: round(h2h_w[k] / h2h_n[k], 3) for k in sorted(h2h_n)},
                "elo": round(er.elo, 1),
                "elo_ci95": round(er.ci_half, 1),
                "elo_ci_low": round(er.ci_low, 1),
                "elo_ci_high": round(er.ci_high, 1),
                "elo_low": round(er.ci_low, 1),
                "elo_high": round(er.ci_high, 1),
            }
        )
        if m_name == model_id:
            entry["featured_replay_id"] = featured_replay_id
            entry["total_tokens"] = 0
            entry["prompt_tokens"] = 0
            entry["completion_tokens"] = 0
            entry["estimated_cost_usd"] = 0.0
            entry["cost_per_100_rounds_usd"] = 0.0
        updated_models.append(entry)

    updated_models.sort(key=lambda x: (-float(x["elo"]), -float(x["win_rate"])))
    for i, m in enumerate(updated_models, start=1):
        m["rank"] = i
    lb["models"] = updated_models
    lb_path.write_text(json.dumps(lb, indent=2), encoding="utf-8")

    print(f"\n=== UPDATED 1v1 ARENA ELO LEADERBOARD ({len(all_rounds)} total rounds, {time.perf_counter()-t0:.1f}s) ===", flush=True)
    for m in updated_models:
        mark = " <-- NEW!" if m["model"] == model_id else ""
        print(
            f"  #{m['rank']:2d} {m['model']:34s} | Elo {m['elo']:6.1f} (±{m['elo_ci95']:5.1f}) | "
            f"Win {m['win_rate']*100:5.1f}% ({m['wins']:2d}/{m['rounds']:2d}) | Dmg {m['mean_damage_diff']:+5.1f} | "
            f"${m.get('cost_per_100_rounds_usd', 0.0):5.2f}{mark}",
            flush=True,
        )


if __name__ == "__main__":
    main()
