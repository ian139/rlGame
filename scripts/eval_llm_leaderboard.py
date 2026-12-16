"""Evaluate frontier LLMs/VLMs (Gemini 4 Neon/Carbon/Hydrogen, Muse Spark 1.1, etc.)
against the StrikeBench 2 anchor pool and merge them incrementally into `leaderboard.json`
with 1920x1080 64 FPS Dual-POV Metal showcase replays.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from cs2rl.sim.nav import get_navigator
from cs2rl.strikebench.agents import create_agent, estimate_cost_usd
from cs2rl.strikebench.metal_renderer import (
    MetalRendererConfig,
    get_metal_renderer,
    is_metal_available,
)
from cs2rl.strikebench.runner import run_round
from cs2rl.strikebench.scenarios import resolve_strikebench_scenarios
from cs2rl.strikebench.video import render_replay_videos


def _mean_ci95(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    a = np.asarray(vals, dtype=np.float64)
    mean = float(a.mean())
    if a.size < 2:
        return round(mean, 1), 0.0
    return round(mean, 1), round(float(1.96 * a.std(ddof=1) / math.sqrt(a.size)), 1)


def main() -> int:
    p = argparse.ArgumentParser(description="Add LLMs/VLMs to the StrikeBench 2 leaderboard.")
    p.add_argument("--models", nargs="+", required=True, help="LLM/VLM specs to benchmark.")
    p.add_argument(
        "--opponents",
        nargs="+",
        default=["aggressive", "scripted_default", "rl_cs10k"],
        help="Anchor opponent pool.",
    )
    p.add_argument(
        "--scenarios",
        nargs="+",
        default=["sb_1v1_a_long", "sb_1v1_mid", "sb_1v1_b_site"],
    )
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--output-dir", default="outputs/strikebench_v2")
    p.add_argument("--no-vision", action="store_true", help="Skip 3D POV vision for non-pixel LLMs.")
    args = p.parse_args()

    root = Path(args.output_dir)
    lb_path = root / "leaderboard.json"
    rdir = root / "replays"
    rdir.mkdir(parents=True, exist_ok=True)
    lb = json.loads(lb_path.read_text()) if lb_path.is_file() else {
        "version": "2.0", "scenarios": args.scenarios, "seeds": args.seeds,
        "models": [], "showcase_replays": [], "rounds": [], "total_rounds": 0,
    }

    scenarios = resolve_strikebench_scenarios(args.scenarios)
    nav = get_navigator()
    opp_agents = {m: create_agent(m) for m in args.opponents}

    metal_ok = is_metal_available()
    sim_metal = None
    vid_rend = None
    if metal_ok:
        try:
            sim_metal = get_metal_renderer(MetalRendererConfig(width=448, height=252, max_views=4, shadows=True))
        except Exception as exc:
            print(f"[warn] Metal 448p init failed ({exc}); running vision-free for non-pixel agents.")
            metal_ok = False

    for spec in args.models:
        t0 = time.perf_counter()
        llm_ag = create_agent(spec)
        safe_tag = spec.replace(":", "_").replace("@", "_").replace("/", "_")
        pillars = []
        t_wins: list[bool] = []
        ct_wins: list[bool] = []
        dmgs: list[float] = []
        h2h: dict[str, list[bool]] = {}
        cands: list[tuple[float, Path, dict[str, Any]]] = []
        total_tokens = 0
        total_cost = 0.0

        print(f"\n=== Evaluating {spec} ({len(args.opponents) * len(scenarios) * len(args.seeds) * 2} rounds) ===", flush=True)
        for opp_name in args.opponents:
            opp_ag = opp_agents[opp_name]
            h2h[opp_name] = []
            need_3d = bool(
                metal_ok
                and (
                    getattr(opp_ag, "is_direct_pixel_agent", False)
                    or (not args.no_vision and getattr(llm_ag, "wants_pov_vision", False))
                )
            )
            if getattr(opp_ag, "is_direct_pixel_agent", False) and not metal_ok:
                print(f"  [skip] {opp_name} requires Metal renderer", flush=True)
                continue

            for sc in scenarios:
                for seed in args.seeds:
                    for side in ("T", "CT"):
                        t_ag = llm_ag if side == "T" else opp_ag
                        ct_ag = opp_ag if side == "T" else llm_ag
                        rname = f"{safe_tag}_vs_{opp_name}_{sc.name}_s{seed}_{side}.json"
                        rpath = rdir / rname
                        if rpath.is_file():
                            saved = json.loads(rpath.read_text())
                            sm = saved.get("strikebench", {}).get("summary", {})
                            cp_d = sm.get("candidate_pillars")
                            if cp_d:
                                from cs2rl.strikebench.scoring import PillarScores

                                pillars.append(PillarScores(**cp_d))
                            won = bool(sm.get("candidate_won", False))
                            (t_wins if side == "T" else ct_wins).append(won)
                            dmgs.append(float(sm.get("candidate_damage_diff", 0.0)))
                            h2h[opp_name].append(won)
                            cu = sm.get("candidate_usage", {})
                            p_tok = int(cu.get("prompt_tokens", 0))
                            c_tok = int(cu.get("completion_tokens", 0))
                            toks = int(cu.get("total_tokens", p_tok + c_tok))
                            bill_c = max(c_tok, max(0, toks - p_tok))
                            total_tokens += toks
                            total_cost += estimate_cost_usd(spec, p_tok, bill_c)
                            rec = {
                                "scenario": sc.name,
                                "seed": seed,
                                "t_model": spec if side == "T" else opp_name,
                                "ct_model": opp_name if side == "T" else spec,
                                "winner": sm.get("winner", ""),
                                "winner_model": (spec if side == "T" else opp_name)
                                if sm.get("winner") == "T"
                                else ((opp_name if side == "T" else spec) if sm.get("winner") == "CT" else ""),
                                "end_reason": sm.get("end_reason", ""),
                                "duration_sec": float(sm.get("duration_sec", 0.0)),
                                "steps": int(sm.get("steps", 0)),
                                "replay_id": rname,
                            }
                            lb["rounds"].append(rec)
                            score = (
                                (200.0 if rec["end_reason"] != "time_expired" else 0.0)
                                + (100.0 if won else 20.0)
                                + (60.0 if 24 <= rec["steps"] <= 320 else 10.0)
                            )
                            cands.append((score, rpath, rec))
                            print(
                                f"  [resumed] {sc.name:14s} {side:2s} vs {opp_name:16s} -> "
                                f"win={int(won)} ({rec['end_reason']:12s}, {rec['duration_sec']:4.1f}s, tok={toks})",
                                flush=True,
                            )
                            continue
                        res = run_round(
                            sc,
                            t_agent=t_ag,
                            ct_agent=ct_ag,
                            candidate_team=side,
                            seed=seed,
                            nav=nav,
                            replay_path=rpath,
                            render_3d=need_3d,
                            metal_renderer=sim_metal if need_3d else None,
                            record_pov_jpegs=False,
                        )
                        if res.candidate_pillars:
                            pillars.append(res.candidate_pillars)
                        (t_wins if side == "T" else ct_wins).append(res.candidate_won)
                        dmgs.append(res.candidate_damage_diff)
                        h2h[opp_name].append(res.candidate_won)
                        total_tokens += res.candidate_usage.total_tokens
                        total_cost += res.candidate_usage.estimated_cost_usd
                        rec = {
                            "scenario": sc.name,
                            "seed": seed,
                            "t_model": spec if side == "T" else opp_name,
                            "ct_model": opp_name if side == "T" else spec,
                            "winner": res.winner,
                            "winner_model": (spec if side == "T" else opp_name)
                            if res.winner == "T"
                            else ((opp_name if side == "T" else spec) if res.winner == "CT" else ""),
                            "end_reason": res.end_reason,
                            "duration_sec": res.duration_sec,
                            "steps": res.steps,
                            "replay_id": rname,
                        }
                        lb["rounds"].append(rec)
                        score = (
                            (200.0 if res.end_reason != "time_expired" else 0.0)
                            + (100.0 if res.candidate_won else 20.0)
                            + (60.0 if 24 <= res.steps <= 320 else 10.0)
                        )
                        cands.append((score, rpath, rec))
                        print(
                            f"  {sc.name:14s} {side:2s} vs {opp_name:16s} -> "
                            f"win={int(res.candidate_won)} ({res.end_reason:12s}, {res.duration_sec:4.1f}s, "
                            f"dec={res.candidate_decisions:2d}, tok={res.candidate_usage.total_tokens})",
                            flush=True,
                        )

        if not pillars:
            continue

        # Render best 1080p 64fps showcase replay for this model
        feat_id = None
        if cands and metal_ok:
            cands.sort(key=lambda x: x[0], reverse=True)
            _, best_p, best_rec = cands[0]
            try:
                if vid_rend is None:
                    vid_rend = get_metal_renderer(MetalRendererConfig(width=1920, height=1080, max_views=2, shadows=True))
                render_replay_videos(best_p, slots=[0, 1], width=1920, height=1080, interp_factor=4, renderer=vid_rend)
                feat_id = best_p.name
                lb["showcase_replays"] = [
                    {
                        "replay_id": best_p.name,
                        "scenario": best_rec["scenario"],
                        "t_model": best_rec["t_model"],
                        "ct_model": best_rec["ct_model"],
                        "winner": best_rec["winner"],
                        "winner_model": best_rec["winner_model"],
                        "end_reason": best_rec["end_reason"],
                        "duration_sec": best_rec["duration_sec"],
                        "video_slots": [0, 1],
                        "resolution": "1920x1080",
                        "fps": 64,
                    }
                ] + [s for s in lb.get("showcase_replays", []) if s["replay_id"] != best_p.name][:7]
            except Exception as exc:
                print(f"  [warn] 1080p render skipped ({exc})", flush=True)

        ov_m, ov_ci = _mean_ci95([x.overall_score for x in pillars])
        pe_m, pe_ci = _mean_ci95([x.perception_score for x in pillars])
        ai_m, ai_ci = _mean_ci95([x.aim_score for x in pillars])
        gs_m, gs_ci = _mean_ci95([x.gamesense_score for x in pillars])
        all_w = t_wins + ct_wins

        entry = {
            "rank": 0,
            "model": spec,
            "kind": "VLM / LLM",
            "rounds": len(all_w),
            "win_rate": round(sum(all_w) / max(len(all_w), 1), 4),
            "t_win_rate": round(sum(t_wins) / max(len(t_wins), 1), 4),
            "ct_win_rate": round(sum(ct_wins) / max(len(ct_wins), 1), 4),
            "mean_damage_diff": round(float(np.mean(dmgs)), 1),
            "overall_score": ov_m,
            "overall_ci95": ov_ci,
            "perception_score": pe_m,
            "perception_ci95": pe_ci,
            "aim_score": ai_m,
            "aim_ci95": ai_ci,
            "gamesense_score": gs_m,
            "gamesense_ci95": gs_ci,
            "head_to_head": {k: round(sum(v) / max(len(v), 1), 3) for k, v in h2h.items() if v},
            "featured_replay_id": feat_id,
            "total_tokens": total_tokens,
            "estimated_cost_usd": round(total_cost, 4),
            "cost_per_100_rounds_usd": round(total_cost / max(len(all_w), 1) * 100.0, 2) if all_w else 0.0,
        }

        lb["models"] = [m for m in lb["models"] if m["model"] != spec] + [entry]
        lb["models"].sort(key=lambda e: (e["overall_score"], e["win_rate"]), reverse=True)
        for idx, m in enumerate(lb["models"], 1):
            m["rank"] = idx
        lb["total_rounds"] = len(lb["rounds"])
        lb["generated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        lb_path.write_text(json.dumps(lb, indent=2))
        print(
            f"  SAVED {spec}: Overall {ov_m}±{ov_ci} | Perc {pe_m} | Aim {ai_m} | GS {gs_m} | "
            f"Win {entry['win_rate']*100:.1f}% | Tokens {total_tokens} ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
