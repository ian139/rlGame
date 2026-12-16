"""StrikeBench 2: 5v5 Competitive Benchmark Suite (Team Building + Economy + Team Comms).

Evaluates full 5-player teams on cover-verified Dust II 5v5 scenarios with:
- Pre-round team building: 5 distinct CS2 roles (IGL, Entry, Support, AWPer, Lurker) and
  multi-round CS2 economy (full buy / force buy / eco loadouts applied directly to spawns).
- Team communication & coordination scoring (4th pillar: Teamwork & Comms):
  * Trade frag rate (teammate death traded within 4.0s)
  * Radio callout utility & teammate radio-triggered responses
  * Multi-angle support / crossfire presence
  * Objective cohesion (bomb plant/defuse) & economy efficiency (dmg per $1k spent)
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import threading
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from cs2rl.live.scenarios import CombatScenario, SpawnPoint
from cs2rl.sim.nav import get_navigator
from cs2rl.strikebench.agents import TacticalAgent, TokenUsage, create_agent
from cs2rl.strikebench.callouts import CALLOUT_NAMES
from cs2rl.strikebench.elo import compute_bradley_terry_elo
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

SUITE_5V5_SCENARIOS: tuple[str, ...] = (
    "sb_5v5_a_execute",
    "sb_5v5_b_execute",
    "sb_5v5_a_retake",
    "sb_5v5_full_bomb",
)

ROLES_5V5: tuple[str, ...] = ("IGL", "Entry", "Support", "AWPer", "Lurker")

_WEAPON_COST: dict[str, int] = {
    "weapon_ak47": 2700,
    "weapon_m4a1": 3100,
    "weapon_m4a1_silencer": 2900,
    "weapon_glock": 200,
    "weapon_usp_silencer": 200,
}

_TRADE_WINDOW_SEC = 4.0


@dataclass
class TeamEconomy:
    """Multi-round CS2 team economy tracker (per-player average bank + loss bonus)."""

    bank_per_player: int = 4500
    loss_streak: int = 0

    def plan_buy(self, team: str) -> tuple[str, list[str], int]:
        """Choose `(buy_tier, weapons[5], total_spend)` for the 5 roles."""
        b = self.bank_per_player
        rifle = "weapon_ak47" if team == "T" else "weapon_m4a1"
        silenced = "weapon_ak47" if team == "T" else "weapon_m4a1_silencer"
        pistol = "weapon_glock" if team == "T" else "weapon_usp_silencer"
        if b >= 3100:
            weapons = [rifle, rifle, silenced, rifle, silenced]
            tier = "full_buy"
        elif b >= 1800:
            # Force / half buy: 2 rifles (IGL + Entry) + 3 pistols
            weapons = [rifle, rifle, pistol, pistol, pistol]
            tier = "force_buy"
        else:
            weapons = [pistol, pistol, pistol, pistol, pistol]
            tier = "eco"
        spend = sum(_WEAPON_COST.get(w, 2700) for w in weapons)
        self.bank_per_player = max(0, self.bank_per_player - spend // 5)
        return tier, weapons, spend

    def on_round_end(self, *, won: bool, bomb_planted: bool = False) -> None:
        if won:
            self.loss_streak = 0
            self.bank_per_player = min(16000, self.bank_per_player + 3250)
        else:
            bonus = 1400 + 500 * min(self.loss_streak, 4)
            if bomb_planted:
                bonus += 800
            self.loss_streak = min(4, self.loss_streak + 1)
            self.bank_per_player = min(16000, self.bank_per_player + bonus)


def apply_team_loadouts(
    sc: CombatScenario,
    t_weapons: Sequence[str],
    ct_weapons: Sequence[str],
) -> CombatScenario:
    """Return a copy of `sc` with the bought 5v5 weapon loadouts applied per team role."""
    ti = cti = 0
    new_spawns: list[SpawnPoint] = []
    for sp in sc.spawns:
        if sp.team == "T":
            wpn = t_weapons[ti % len(t_weapons)]
            ti += 1
        else:
            wpn = ct_weapons[cti % len(ct_weapons)]
            cti += 1
        new_spawns.append(
            SpawnPoint(
                team=sp.team,
                pos=sp.pos,
                yaw=sp.yaw,
                pitch=sp.pitch,
                weapon=wpn,
            )
        )
    return CombatScenario(
        name=sc.name,
        kind=sc.kind,
        map_name=sc.map_name,
        ego_team=sc.ego_team,
        spawns=tuple(new_spawns),
        max_steps=sc.max_steps,
    )


@dataclass(frozen=True)
class TeamworkMetrics:
    """5v5 Team Communication, Trade, and Economy Coordination metrics (0..100)."""

    teamwork_score: float
    trade_rate: float
    radio_messages: int
    radio_callout_hits: int
    radio_responses: int
    econ_spend: int
    dmg_per_1k_spend: float
    buy_tier: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_teamwork_from_replay(
    replay_payload: dict[str, Any],
    *,
    team: str,
    econ_spend: int,
    buy_tier: str,
    damage_dealt: float,
    won: bool,
) -> TeamworkMetrics:
    """Compute deterministic 5v5 Teamwork & Comms metrics from a recorded round replay."""
    sb = replay_payload.get("strikebench") or {}
    events = replay_payload.get("replay", {}).get("events") or []
    radio_log = [m for m in (sb.get("radio_log") or []) if m.get("team") == team]
    decisions = [d for d in (sb.get("decisions") or []) if d.get("team") == team]

    # 1. Trade frag rate: teammate death followed by an enemy death within 4.0s
    team_code = 2 if team == "T" else 3
    team_deaths = [float(e.get("time_sec", 0.0)) for e in events if e.get("event") == "player_death" and int(e.get("victim_team", 0)) == team_code]
    enemy_deaths = [float(e.get("time_sec", 0.0)) for e in events if e.get("event") == "player_death" and int(e.get("victim_team", 0)) not in (0, team_code)]
    traded = 0
    for td in team_deaths:
        if any(0.0 <= (ed - td) <= _TRADE_WINDOW_SEC for ed in enemy_deaths):
            traded += 1
    trade_rate = (traded / len(team_deaths)) if team_deaths else (1.0 if won else 0.5)

    # 2. Radio communication utility: callouts mentioned + teammate radio-triggered wakeups
    callout_tokens = {c.replace("_", " ") for c in CALLOUT_NAMES} | set(CALLOUT_NAMES) | {"site a", "site b", "bomb", "defuse", "plant"}
    radio_hits = 0
    for m in radio_log:
        txt = str(m.get("message", "")).lower()
        if any(tok in txt for tok in callout_tokens):
            radio_hits += 1
    radio_responses = sum(1 for d in decisions if "team_radio" in (d.get("triggers") or []))

    radio_pts = min(100.0, radio_hits * 22.0 + radio_responses * 12.0)
    trade_pts = trade_rate * 100.0

    # 3. Economy efficiency: damage dealt per $1k equipment value spent
    dmg_per_1k = damage_dealt / max(econ_spend / 1000.0, 1.0)
    econ_pts = min(100.0, dmg_per_1k * 2.4)

    tw_score = round(max(0.0, min(100.0, 0.45 * trade_pts + 0.30 * radio_pts + 0.25 * econ_pts)), 1)
    return TeamworkMetrics(
        teamwork_score=tw_score,
        trade_rate=round(trade_rate, 3),
        radio_messages=len(radio_log),
        radio_callout_hits=radio_hits,
        radio_responses=radio_responses,
        econ_spend=int(econ_spend),
        dmg_per_1k_spend=round(dmg_per_1k, 1),
        buy_tier=buy_tier,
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


def _classify_model(spec: str) -> str:
    low = spec.lower()
    if low.startswith(("rl_", "visual:", "rl:")):
        return "Visual RL"
    if low.startswith(("openai:", "anthropic:", "gemini:", "muse:")):
        return "VLM / LLM"
    return "Tactical Baseline"


def _safe_slug(name: str) -> str:
    return name.replace(":", "_").replace("@", "_").replace("/", "_")


def _build_5v5_board(
    models: Sequence[str],
    *,
    scenario_names: Sequence[str],
    seeds: Sequence[int],
    per_pillars: dict[str, list[dict[str, float]]],
    per_tw: dict[str, list[dict[str, Any]]],
    per_sides: dict[str, dict[str, list[bool]]],
    per_dmg: dict[str, list[float]],
    per_cost: dict[str, list[float]],
    per_tokens: dict[str, list[int]],
    all_rounds: list[dict[str, Any]],
    rendered: list[dict[str, Any]],
    elapsed_sec: float,
) -> dict[str, Any]:
    elo_map = compute_bradley_terry_elo(all_rounds, models=models, anchor="scripted_default", anchor_elo=1000.0)
    entries: list[dict[str, Any]] = []
    for m in models:
        ps = per_pillars[m]
        tws = per_tw[m]
        ov_m, ov_ci = _mean_ci95([float(p["overall_score"]) for p in ps])
        pe_m, pe_ci = _mean_ci95([float(p["perception_score"]) for p in ps])
        ai_m, ai_ci = _mean_ci95([float(p["aim_score"]) for p in ps])
        gs_m, gs_ci = _mean_ci95([float(p["gamesense_score"]) for p in ps])
        tw_m, tw_ci = _mean_ci95([float(x["teamwork_score"]) for x in tws])
        tr_m = round(float(np.mean([float(x["trade_rate"]) for x in tws])) * 100.0, 1) if tws else 0.0
        rad_m = round(float(np.mean([float(x["radio_messages"]) for x in tws])), 1) if tws else 0.0

        t_l, ct_l = per_sides[m]["T"], per_sides[m]["CT"]
        all_w = t_l + ct_l
        n_rds = max(len(all_w), 1)
        tot_cost = float(sum(per_cost[m]))
        tot_tok = int(sum(per_tokens[m]))
        cost_100 = round(tot_cost / n_rds * 100.0, 2) if all_w else 0.0
        er = elo_map.get(m)
        feat = next((v["replay_id"] for v in rendered if m in (v["t_model"], v["ct_model"])), None)
        entries.append({
            "rank": 0,
            "model": m,
            "kind": _classify_model(m),
            "rounds": len(all_w),
            "elo": er.elo if er else 1000.0,
            "elo_ci95": er.ci_half if er else 0.0,
            "elo_ci_low": er.ci_low if er else 1000.0,
            "elo_ci_high": er.ci_high if er else 1000.0,
            "win_rate": round(sum(all_w) / n_rds, 4),
            "t_win_rate": round(sum(t_l) / max(len(t_l), 1), 4),
            "ct_win_rate": round(sum(ct_l) / max(len(ct_l), 1), 4),
            "mean_damage_diff": round(float(np.mean(per_dmg[m])) if per_dmg[m] else 0.0, 1),
            "overall_score": round(0.75 * ov_m + 0.25 * tw_m, 1),
            "overall_ci95": ov_ci,
            "perception_score": pe_m,
            "perception_ci95": pe_ci,
            "aim_score": ai_m,
            "aim_ci95": ai_ci,
            "gamesense_score": gs_m,
            "gamesense_ci95": gs_ci,
            "teamwork_score": tw_m,
            "teamwork_ci95": tw_ci,
            "trade_rate_pct": tr_m,
            "radio_per_round": rad_m,
            "total_tokens": tot_tok,
            "estimated_cost_usd": round(tot_cost, 4),
            "cost_per_100_rounds_usd": cost_100,
            "featured_replay_id": feat,
        })

    entries.sort(key=lambda e: (e["elo"], e["overall_score"], e["win_rate"]), reverse=True)
    for idx, e in enumerate(entries, start=1):
        e["rank"] = idx

    return {
        "version": "2.1-5v5-elo",
        "suite": "5v5 Competitive Arena (Team-IGL + Bradley-Terry Elo)",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(elapsed_sec, 1),
        "scenarios": list(scenario_names),
        "seeds": list(seeds),
        "roles": list(ROLES_5V5),
        "elo_anchor": "scripted_default",
        "elo_anchor_rating": 1000.0,
        "total_rounds": len(all_rounds),
        "video_spec": "1920x1080 @ 64 FPS H.264",
        "models": entries,
        "showcase_replays": rendered,
        "rounds": all_rounds,
    }


def run_5v5_suite(
    models: Sequence[str],
    *,
    scenario_names: Sequence[str] = SUITE_5V5_SCENARIOS,
    seeds: Sequence[int] = (0,),
    output_dir: str | Path = "outputs/strikebench_5v5",
    render_1080p_showcase: bool = True,
    collision_path: str | None = None,
    team_igl: bool = True,
    resume: bool = True,
    max_showcase_videos: int = 6,
    max_workers: int = 4,
) -> dict[str, Any]:
    """Run the 5v5 Competitive Arena (Team-IGL + Economy + Comms + Bradley-Terry Elo + 1080p replays)."""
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
        sim_metal = get_metal_renderer(MetalRendererConfig(width=448, height=252, max_views=10))

    per_pillars: dict[str, list[dict[str, float]]] = {m: [] for m in models}
    per_tw: dict[str, list[dict[str, Any]]] = {m: [] for m in models}
    per_sides: dict[str, dict[str, list[bool]]] = {m: {"T": [], "CT": []} for m in models}
    per_dmg: dict[str, list[float]] = {m: [] for m in models}
    per_cost: dict[str, list[float]] = {m: [] for m in models}
    per_tokens: dict[str, list[int]] = {m: [] for m in models}
    showcase_cands: dict[str, list[tuple[float, Path, dict[str, Any]]]] = {m: [] for m in models}
    all_rounds: list[dict[str, Any]] = []
    agg_lock = threading.Lock()

    t0 = time.perf_counter()
    pairs = [(models[i], models[j]) for i in range(len(models)) for j in range(i + 1, len(models))]

    def _run_pair(pair: tuple[str, str]) -> None:
        m_a, m_b = pair
        ag_a, ag_b = create_agent(m_a), create_agent(m_b)
        need_3d = bool(
            getattr(ag_a, "is_direct_pixel_agent", False)
            or getattr(ag_b, "is_direct_pixel_agent", False)
            or getattr(ag_a, "wants_pov_vision", False)
            or getattr(ag_b, "wants_pov_vision", False)
        )
        econ_a = TeamEconomy()
        econ_b = TeamEconomy()

        for sc in scenarios:
            for seed in seeds:
                for side_a in ("T", "CT"):
                    t_ag, ct_ag = (ag_a, ag_b) if side_a == "T" else (ag_b, ag_a)
                    t_name, ct_name = (m_a, m_b) if side_a == "T" else (m_b, m_a)
                    t_econ, ct_econ = (econ_a, econ_b) if side_a == "T" else (econ_b, econ_a)

                    t_tier, t_wpns, t_spend = t_econ.plan_buy("T")
                    ct_tier, ct_wpns, ct_spend = ct_econ.plan_buy("CT")

                    rname = f"5v5_{_safe_slug(m_a)}_vs_{_safe_slug(m_b)}_{sc.name}_s{seed}_{side_a}.json"
                    rpath = replays_dir / rname
                    meta_path = replays_dir / f"{rpath.stem}.meta.json"

                    if resume and rpath.is_file() and meta_path.is_file():
                        rec = json.loads(meta_path.read_text())
                        t_won = rec["winner"] == "T"
                        ct_won = rec["winner"] == "CT"
                        t_econ.on_round_end(won=t_won, bomb_planted=bool(rec.get("bomb_planted", False)))
                        ct_econ.on_round_end(won=ct_won, bomb_planted=False)
                    else:
                        sc_bought = apply_team_loadouts(sc, t_wpns, ct_wpns)
                        res: RoundResult = run_round(
                            sc_bought,
                            t_agent=t_ag,
                            ct_agent=ct_ag,
                            candidate_team=side_a,
                            seed=seed,
                            nav=nav,
                            replay_path=rpath,
                            collision_path=collision_path,
                            render_3d=need_3d,
                            metal_renderer=sim_metal if need_3d else None,
                            record_pov_jpegs=False,
                            team_igl=team_igl,
                        )
                        t_won = res.winner == "T"
                        ct_won = res.winner == "CT"
                        t_econ.on_round_end(won=t_won, bomb_planted=res.bomb_planted)
                        ct_econ.on_round_end(won=ct_won, bomb_planted=False)

                        payload = json.loads(rpath.read_text())
                        t_dmg = res.candidate_damage_dealt if side_a == "T" else res.candidate_damage_taken
                        ct_dmg = res.candidate_damage_taken if side_a == "T" else res.candidate_damage_dealt
                        tw_t = compute_teamwork_from_replay(
                            payload, team="T", econ_spend=t_spend, buy_tier=t_tier, damage_dealt=t_dmg, won=t_won
                        )
                        tw_ct = compute_teamwork_from_replay(
                            payload, team="CT", econ_spend=ct_spend, buy_tier=ct_tier, damage_dealt=ct_dmg, won=ct_won
                        )
                        t_usage = res.candidate_usage if side_a == "T" else res.opponent_usage
                        ct_usage = res.opponent_usage if side_a == "T" else res.candidate_usage
                        t_pil = res.candidate_pillars if side_a == "T" else res.opponent_pillars
                        ct_pil = res.opponent_pillars if side_a == "T" else res.candidate_pillars
                        rec = {
                            "scenario": sc.name,
                            "seed": seed,
                            "t_model": t_name,
                            "ct_model": ct_name,
                            "t_buy": t_tier,
                            "ct_buy": ct_tier,
                            "winner": res.winner,
                            "winner_model": t_name if t_won else (ct_name if ct_won else ""),
                            "end_reason": res.end_reason,
                            "bomb_planted": res.bomb_planted,
                            "duration_sec": res.duration_sec,
                            "steps": res.steps,
                            "replay_id": rname,
                            "t_damage_diff": round(t_dmg - ct_dmg, 1),
                            "t_pillars": asdict(t_pil) if t_pil else None,
                            "ct_pillars": asdict(ct_pil) if ct_pil else None,
                            "t_teamwork": tw_t.to_dict(),
                            "ct_teamwork": tw_ct.to_dict(),
                            "t_cost_usd": round(t_usage.estimated_cost_usd, 6),
                            "ct_cost_usd": round(ct_usage.estimated_cost_usd, 6),
                            "t_tokens": int(t_usage.total_tokens),
                            "ct_tokens": int(ct_usage.total_tokens),
                        }
                        meta_path.write_text(json.dumps(rec, indent=2))

                    with agg_lock:
                        per_tw[t_name].append(rec["t_teamwork"])
                        per_tw[ct_name].append(rec["ct_teamwork"])
                        per_sides[t_name]["T"].append(rec["winner"] == "T")
                        per_sides[ct_name]["CT"].append(rec["winner"] == "CT")
                        tdiff = float(rec.get("t_damage_diff", 0.0))
                        per_dmg[t_name].append(tdiff)
                        per_dmg[ct_name].append(-tdiff)
                        if rec.get("t_pillars"):
                            per_pillars[t_name].append(rec["t_pillars"])
                        if rec.get("ct_pillars"):
                            per_pillars[ct_name].append(rec["ct_pillars"])
                        per_cost[t_name].append(float(rec.get("t_cost_usd", 0.0)))
                        per_cost[ct_name].append(float(rec.get("ct_cost_usd", 0.0)))
                        per_tokens[t_name].append(int(rec.get("t_tokens", 0)))
                        per_tokens[ct_name].append(int(rec.get("ct_tokens", 0)))
                        all_rounds.append(rec)
                        decisive = 200.0 if rec["end_reason"] != "time_expired" else 0.0
                        llm_bonus = 60.0 if (_classify_model(t_name) == "VLM / LLM" and _classify_model(ct_name) == "VLM / LLM") else 0.0
                        score = decisive + llm_bonus + min(int(rec["steps"]), 400) * 0.2
                        showcase_cands[t_name].append((score, rpath, rec))
                        showcase_cands[ct_name].append((score, rpath, rec))

        with agg_lock:
            partial_board = _build_5v5_board(
                models,
                scenario_names=scenario_names,
                seeds=seeds,
                per_pillars=per_pillars,
                per_tw=per_tw,
                per_sides=per_sides,
                per_dmg=per_dmg,
                per_cost=per_cost,
                per_tokens=per_tokens,
                all_rounds=all_rounds,
                rendered=[],
                elapsed_sec=time.perf_counter() - t0,
            )
            (out_root / "leaderboard.json").write_text(json.dumps(partial_board, indent=2))

    eff_workers = max(1, min(int(max_workers), len(pairs) or 1))
    if eff_workers == 1:
        for pair in pairs:
            _run_pair(pair)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=eff_workers) as pool:
            futs = [pool.submit(_run_pair, pair) for pair in pairs]
            for f in concurrent.futures.as_completed(futs):
                f.result()

    # Render diverse 1080p 64fps H.264 showcase replays (T1 IGL vs CT1 Anchor POVs)
    rendered: list[dict[str, Any]] = []
    if render_1080p_showcase and is_metal_available():
        chosen: dict[Path, dict[str, Any]] = {}
        used_sc: set[str] = set()
        for m in models:
            if len(chosen) >= max_showcase_videos:
                break
            cands = sorted(showcase_cands[m], key=lambda x: x[0], reverse=True)
            picked = False
            for _, p, rec in cands:
                if p not in chosen and rec["scenario"] not in used_sc:
                    chosen[p] = rec
                    used_sc.add(rec["scenario"])
                    picked = True
                    break
            if not picked:
                for _, p, rec in cands:
                    if p not in chosen:
                        chosen[p] = rec
                        break
        vid_rend = get_metal_renderer(MetalRendererConfig(width=1920, height=1080, max_views=2, shadows=True))
        for p, rec in chosen.items():
            pl = json.loads(p.read_text())
            roster = pl.get("replay", {}).get("roster") or []
            t_slot = next((int(r["player_id"]) for r in roster if r.get("team") == "T"), 0)
            ct_slot = next((int(r["player_id"]) for r in roster if r.get("team") == "CT"), 5)
            slots = sorted({t_slot, ct_slot})
            vid_dir = p.parent / f"{p.stem}_video"
            if not all((vid_dir / f"p{s}.mp4").is_file() for s in slots):
                render_replay_videos(p, slots=slots, width=1920, height=1080, interp_factor=4, renderer=vid_rend)
            rendered.append({
                "replay_id": p.name,
                "scenario": rec["scenario"],
                "t_model": rec["t_model"],
                "ct_model": rec["ct_model"],
                "winner": rec["winner"],
                "winner_model": rec["winner_model"],
                "end_reason": rec["end_reason"],
                "duration_sec": rec["duration_sec"],
                "video_slots": slots,
                "resolution": "1920x1080",
                "fps": 64,
            })

    board = _build_5v5_board(
        models,
        scenario_names=scenario_names,
        seeds=seeds,
        per_pillars=per_pillars,
        per_tw=per_tw,
        per_sides=per_sides,
        per_dmg=per_dmg,
        per_cost=per_cost,
        per_tokens=per_tokens,
        all_rounds=all_rounds,
        rendered=rendered,
        elapsed_sec=time.perf_counter() - t0,
    )
    (out_root / "leaderboard.json").write_text(json.dumps(board, indent=2))
    return board
