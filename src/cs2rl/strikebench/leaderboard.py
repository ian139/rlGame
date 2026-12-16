"""Multi-round, low-variance Leaderboard benchmark suite for StrikeBench 2.

Runs round-robin side-swapped matches across cover-based Dust II scenarios and multiple
random seeds, computes mean +/- 95% confidence intervals across all three pillars
(Perception, Aim & Micro-Control, Game-Sense), renders 1080p 32fps H.264 MP4 showcase
replays for each model, and writes `leaderboard.json` for the StrikeBench 2 web site.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from cs2rl.sim.nav import get_navigator
from cs2rl.strikebench.agents import TacticalAgent, create_agent
from cs2rl.strikebench.metal_renderer import (
    MetalPOVRenderer,
    MetalRendererConfig,
    get_metal_renderer,
    is_metal_available,
)
from cs2rl.strikebench.runner import RoundResult, run_round
from cs2rl.strikebench.scenarios import resolve_strikebench_scenarios
from cs2rl.strikebench.scoring import PillarScores
from cs2rl.strikebench.video import render_replay_videos

DEFAULT_LEADERBOARD_SCENARIOS: tuple[str, ...] = (
    "sb_1v1_a_long",
    "sb_1v1_mid",
    "sb_1v1_b_site",
    "sb_2v2_a_execute",
    "sb_2v2_b_execute",
)


def _mean_ci95(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(arr.mean())
    if arr.size < 2:
        return round(mean, 1), 0.0
    se = float(arr.std(ddof=1) / math.sqrt(arr.size))
    return round(mean, 1), round(1.96 * se, 1)


@dataclass
class ModelLeaderboardEntry:
    rank: int
    model: str
    kind: str  # "Visual RL" | "VLM / LLM" | "Tactical Baseline"
    rounds: int
    win_rate: float
    t_win_rate: float
    ct_win_rate: float
    mean_damage_diff: float
    overall_score: float
    overall_ci95: float
    perception_score: float
    perception_ci95: float
    aim_score: float
    aim_ci95: float
    gamesense_score: float
    gamesense_ci95: float
    head_to_head: dict[str, float] = field(default_factory=dict)
    featured_replay_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _classify_model(spec: str) -> str:
    low = spec.lower()
    if low.startswith(("rl_", "visual:", "rl:")):
        return "Visual RL"
    if low.startswith(("openai:", "anthropic:", "gemini:", "muse:")):
        return "VLM / LLM"
    return "Tactical Baseline"


def run_leaderboard_benchmark(
    models: Sequence[str],
    *,
    scenario_names: Sequence[str] = DEFAULT_LEADERBOARD_SCENARIOS,
    seeds: Sequence[int] = (0, 1, 2),
    output_dir: str | Path = "outputs/strikebench_v2",
    render_1080p_showcase: bool = True,
    showcase_per_pair: int = 1,
    video_width: int = 1920,
    video_height: int = 1080,
    video_interp: int = 4,
    collision_path: str | None = None,
) -> dict[str, Any]:
    """Run a round-robin multi-seed benchmark and emit `leaderboard.json` + 1080p MP4 replays."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    replays_dir = out_root / "replays"
    replays_dir.mkdir(parents=True, exist_ok=True)

    scenarios = resolve_strikebench_scenarios(list(scenario_names))
    nav = get_navigator(collision_path)
    agent_map: dict[str, TacticalAgent] = {m: create_agent(m) for m in models}

    any_visual = any(
        getattr(a, "is_direct_pixel_agent", False) or getattr(a, "wants_pov_vision", False)
        for a in agent_map.values()
    )
    sim_metal: MetalPOVRenderer | None = None
    if any_visual and is_metal_available():
        max_p = max(len(sc.spawns) for sc in scenarios)
        sim_metal = get_metal_renderer(MetalRendererConfig(width=448, height=252, max_views=max(10, max_p)))

    # Accumulators per model
    per_model_pillars: dict[str, list[PillarScores]] = {m: [] for m in models}
    per_model_sides: dict[str, dict[str, list[bool]]] = {m: {"T": [], "CT": []} for m in models}
    per_model_dmg: dict[str, list[float]] = {m: [] for m in models}
    h2h_wins: dict[str, dict[str, list[bool]]] = {m: {} for m in models}
    showcase_candidates: dict[str, list[tuple[float, Path, dict[str, Any]]]] = {m: [] for m in models}
    all_rounds: list[dict[str, Any]] = []

    t_start = time.perf_counter()
    pair_list = [(models[i], models[j]) for i in range(len(models)) for j in range(i + 1, len(models))]

    for m_a, m_b in pair_list:
        ag_a, ag_b = agent_map[m_a], agent_map[m_b]
        need_sim_3d = bool(
            getattr(ag_a, "is_direct_pixel_agent", False)
            or getattr(ag_b, "is_direct_pixel_agent", False)
            or getattr(ag_a, "wants_pov_vision", False)
            or getattr(ag_b, "wants_pov_vision", False)
        )

        for sc_idx, sc in enumerate(scenarios):
            for seed in seeds:
                for side_a in ("T", "CT"):
                    t_ag = ag_a if side_a == "T" else ag_b
                    ct_ag = ag_b if side_a == "T" else ag_a
                    t_name = m_a if side_a == "T" else m_b
                    ct_name = m_b if side_a == "T" else m_a

                    # Save replay JSON for seed 0 of every scenario & matchup so showcase selection has rich options
                    save_replay = (seed == seeds[0])
                    rname = f"{m_a.replace(':', '_')}_vs_{m_b.replace(':', '_')}_{sc.name}_s{seed}_{side_a}.json"
                    rpath = (replays_dir / rname) if save_replay else None

                    res: RoundResult = run_round(
                        sc,
                        t_agent=t_ag,
                        ct_agent=ct_ag,
                        candidate_team=side_a,
                        seed=seed,
                        nav=nav,
                        replay_path=rpath,
                        collision_path=collision_path,
                        render_3d=need_sim_3d,
                        metal_renderer=sim_metal if need_sim_3d else None,
                        pov_stride=4,
                        record_pov_jpegs=False,
                    )

                    # Record stats symmetrically for BOTH models in this head-to-head round
                    side_b = "CT" if side_a == "T" else "T"
                    won_a = res.candidate_won
                    won_b = not won_a and res.winner == side_b

                    per_model_sides[m_a][side_a].append(won_a)
                    per_model_sides[m_b][side_b].append(won_b)
                    per_model_dmg[m_a].append(res.candidate_damage_diff)
                    per_model_dmg[m_b].append(-res.candidate_damage_diff)
                    h2h_wins[m_a].setdefault(m_b, []).append(won_a)
                    h2h_wins[m_b].setdefault(m_a, []).append(won_b)

                    if res.candidate_pillars is not None:
                        per_model_pillars[m_a].append(res.candidate_pillars)
                    if res.opponent_pillars is not None:
                        per_model_pillars[m_b].append(res.opponent_pillars)

                    rec = {
                        "scenario": sc.name,
                        "seed": seed,
                        "t_model": t_name,
                        "ct_model": ct_name,
                        "winner": res.winner,
                        "winner_model": t_name if res.winner == "T" else (ct_name if res.winner == "CT" else ""),
                        "end_reason": res.end_reason,
                        "duration_sec": res.duration_sec,
                        "steps": res.steps,
                        "replay_id": rname if rpath is not None else None,
                        "t_pillars": (res.candidate_pillars if side_a == "T" else res.opponent_pillars).to_dict()
                        if (res.candidate_pillars and res.opponent_pillars)
                        else None,
                        "ct_pillars": (res.candidate_pillars if side_a == "CT" else res.opponent_pillars).to_dict()
                        if (res.candidate_pillars and res.opponent_pillars)
                        else None,
                    }
                    all_rounds.append(rec)

                    if rpath is not None and rpath.is_file():
                        # Prefer decisive eliminations / bomb finishes over time-expired stalls.
                        decisive_bonus = 200.0 if res.end_reason != "time_expired" else 0.0
                        action_bonus = 60.0 if 24 <= res.steps <= 320 else 10.0
                        score_a = decisive_bonus + action_bonus + (80.0 if won_a else 10.0)
                        score_b = decisive_bonus + action_bonus + (80.0 if won_b else 10.0)
                        showcase_candidates[m_a].append((score_a, rpath, rec))
                        showcase_candidates[m_b].append((score_b, rpath, rec))

    # Render crisp 1080p 32fps H.264 MP4 showcase replays for diverse scenarios
    rendered_videos: list[dict[str, Any]] = []
    if render_1080p_showcase and is_metal_available():
        chosen_paths: dict[Path, dict[str, Any]] = {}
        used_scenarios: set[str] = set()
        for m in models:
            cands = sorted(showcase_candidates[m], key=lambda x: x[0], reverse=True)
            picked = 0
            # First pass: prefer an unused scenario so showcase cards cover A Long, Mid, B Site, etc.
            for _, p, rec in cands:
                if picked >= max(1, showcase_per_pair):
                    break
                if p not in chosen_paths and rec["scenario"] not in used_scenarios:
                    chosen_paths[p] = rec
                    used_scenarios.add(rec["scenario"])
                    picked += 1
            for _, p, rec in cands:
                if picked >= max(1, showcase_per_pair):
                    break
                if p not in chosen_paths:
                    chosen_paths[p] = rec
                    picked += 1

        vid_renderer = get_metal_renderer(
            MetalRendererConfig(width=video_width, height=video_height, max_views=4, shadows=True)
        )
        for p, rec in chosen_paths.items():
            # Render first T and first CT POVs (2 views in parallel -> fast 1080p encode!)
            payload_tmp = json.loads(p.read_text())
            roster = payload_tmp.get("replay", {}).get("roster") or []
            t_slot = next((int(r["player_id"]) for r in roster if r.get("team") == "T"), 0)
            ct_slot = next((int(r["player_id"]) for r in roster if r.get("team") == "CT"), min(1, len(roster) - 1))
            pov_slots = sorted({t_slot, ct_slot})
            render_replay_videos(
                p,
                slots=pov_slots,
                width=video_width,
                height=video_height,
                interp_factor=video_interp,
                renderer=vid_renderer,
            )
            rendered_videos.append(
                {
                    "replay_id": p.name,
                    "scenario": rec["scenario"],
                    "t_model": rec["t_model"],
                    "ct_model": rec["ct_model"],
                    "winner": rec["winner"],
                    "winner_model": rec["winner_model"],
                    "end_reason": rec["end_reason"],
                    "duration_sec": rec["duration_sec"],
                    "video_slots": pov_slots,
                    "resolution": f"{video_width}x{video_height}",
                    "fps": 16 * video_interp,
                }
            )

    # Assemble ranked leaderboard
    entries: list[ModelLeaderboardEntry] = []
    for m in models:
        ps = per_model_pillars[m]
        ov_m, ov_ci = _mean_ci95([p.overall_score for p in ps])
        pe_m, pe_ci = _mean_ci95([p.perception_score for p in ps])
        ai_m, ai_ci = _mean_ci95([p.aim_score for p in ps])
        gs_m, gs_ci = _mean_ci95([p.gamesense_score for p in ps])

        t_list = per_model_sides[m]["T"]
        ct_list = per_model_sides[m]["CT"]
        all_w = t_list + ct_list
        wr = sum(all_w) / max(len(all_w), 1)
        t_wr = sum(t_list) / max(len(t_list), 1)
        ct_wr = sum(ct_list) / max(len(ct_list), 1)
        dmg = float(np.mean(per_model_dmg[m])) if per_model_dmg[m] else 0.0
        h2h = {opp: round(sum(ws) / max(len(ws), 1), 3) for opp, ws in h2h_wins[m].items()}

        feat = next((v["replay_id"] for v in rendered_videos if m in (v["t_model"], v["ct_model"])), None)
        entries.append(
            ModelLeaderboardEntry(
                rank=0,
                model=m,
                kind=_classify_model(m),
                rounds=len(all_w),
                win_rate=round(wr, 4),
                t_win_rate=round(t_wr, 4),
                ct_win_rate=round(ct_wr, 4),
                mean_damage_diff=round(dmg, 1),
                overall_score=ov_m,
                overall_ci95=ov_ci,
                perception_score=pe_m,
                perception_ci95=pe_ci,
                aim_score=ai_m,
                aim_ci95=ai_ci,
                gamesense_score=gs_m,
                gamesense_ci95=gs_ci,
                head_to_head=h2h,
                featured_replay_id=feat,
            )
        )

    entries.sort(key=lambda e: (e.overall_score, e.win_rate), reverse=True)
    for idx, e in enumerate(entries, start=1):
        e.rank = idx

    elapsed_sec = round(time.perf_counter() - t_start, 1)
    board = {
        "version": "2.0",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": elapsed_sec,
        "scenarios": list(scenario_names),
        "seeds": list(seeds),
        "total_rounds": len(all_rounds),
        "video_spec": f"{video_width}x{video_height} @ {16 * video_interp} FPS H.264",
        "models": [e.to_dict() for e in entries],
        "showcase_replays": rendered_videos,
        "rounds": all_rounds,
    }
    (out_root / "leaderboard.json").write_text(json.dumps(board, indent=2))
    return board
