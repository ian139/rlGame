"""StrikeBench v1 evaluation runner: executes multi-player tactical matches and aggregates metrics."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from cs2rl.data.schema import NUM_BUTTONS
from cs2rl.live.scenarios import CombatScenario
from cs2rl.sim.env import BOMB_STATES, GF, PF, TEAM_NAME, FastSimConfig, FastSimVecEnv
from cs2rl.sim.nav import Navigator, get_navigator
from cs2rl.strikebench.agents import TacticalAgent, TokenUsage, create_agent
from cs2rl.strikebench.controller import (
    TacticalActionExecutor,
    TacticalTriggerTracker,
    TeamRadioBus,
    TriggerConfig,
)
from cs2rl.strikebench.observer import serialize_legal_briefing
from cs2rl.strikebench.orders import RadioMessage, TacticalOrder
from cs2rl.strikebench.replay import StrikeBenchReplayRecorder
from cs2rl.strikebench.scenarios import resolve_strikebench_scenarios


@dataclass
class RoundResult:
    """Outcome and telemetry for one simulated StrikeBench round."""

    scenario: str
    seed: int
    candidate_team: str  # "T" or "CT"
    winner: str  # "T", "CT", or ""
    candidate_won: bool
    end_reason: str  # "elimination" | "bomb_exploded" | "bomb_defused" | "time_expired"
    steps: int
    duration_sec: float
    bomb_planted: bool
    bomb_defused: bool
    bomb_exploded: bool
    candidate_damage_dealt: float
    candidate_damage_taken: float
    candidate_damage_diff: float
    candidate_survivors: int
    candidate_team_size: int
    opponent_survivors: int
    opponent_team_size: int
    candidate_decisions: int
    opponent_decisions: int
    radio_messages: int
    candidate_usage: TokenUsage = field(default_factory=TokenUsage)
    opponent_usage: TokenUsage = field(default_factory=TokenUsage)
    replay_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d


@dataclass
class BenchmarkSummary:
    """Aggregated StrikeBench evaluation metrics across a suite of rounds."""

    candidate_agent: str
    opponent_agent: str
    num_rounds: int
    win_rate: float
    t_win_rate: float | None
    ct_win_rate: float | None
    bomb_plants: int
    bomb_defuses: int
    bomb_explosions: int
    mean_damage_diff: float
    survival_rate: float
    total_decisions: int
    mean_decisions_per_round: float
    total_radio_messages: int
    candidate_usage: TokenUsage
    opponent_usage: TokenUsage
    rounds: list[RoundResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_agent": self.candidate_agent,
            "opponent_agent": self.opponent_agent,
            "num_rounds": self.num_rounds,
            "win_rate": round(self.win_rate, 4),
            "t_win_rate": round(self.t_win_rate, 4) if self.t_win_rate is not None else None,
            "ct_win_rate": round(self.ct_win_rate, 4) if self.ct_win_rate is not None else None,
            "bomb_plants": self.bomb_plants,
            "bomb_defuses": self.bomb_defuses,
            "bomb_explosions": self.bomb_explosions,
            "mean_damage_diff": round(self.mean_damage_diff, 2),
            "survival_rate": round(self.survival_rate, 4),
            "total_decisions": self.total_decisions,
            "mean_decisions_per_round": round(self.mean_decisions_per_round, 2),
            "total_radio_messages": self.total_radio_messages,
            "candidate_usage": asdict(self.candidate_usage),
            "opponent_usage": asdict(self.opponent_usage),
            "rounds": [r.to_dict() for r in self.rounds],
        }

    def format_table(self) -> str:
        t_wr = f"{self.t_win_rate * 100:.1f}%" if self.t_win_rate is not None else "n/a"
        ct_wr = f"{self.ct_win_rate * 100:.1f}%" if self.ct_win_rate is not None else "n/a"
        u = self.candidate_usage
        lines = [
            "=== StrikeBench v1 Evaluation Summary ===",
            f"Candidate: {self.candidate_agent}  vs  Opponent: {self.opponent_agent}",
            f"Rounds:    {self.num_rounds}",
            f"Win Rate:  {self.win_rate * 100:.1f}% (T: {t_wr}, CT: {ct_wr})",
            f"Bomb:      {self.bomb_plants} plants, {self.bomb_defuses} defuses, {self.bomb_explosions} explosions",
            f"Dmg Diff:  {self.mean_damage_diff:+.1f} / round",
            f"Survival:  {self.survival_rate * 100:.1f}%",
            f"Decisions: {self.total_decisions} total ({self.mean_decisions_per_round:.1f} / round), Radio: {self.total_radio_messages}",
            f"Tokens:    {u.total_tokens} (prompt={u.prompt_tokens}, completion={u.completion_tokens}, est=${u.estimated_cost_usd:.4f})",
            "",
            "Per-Round Breakdown:",
            f"{'Scenario':24s} {'Seed':>4s} {'Side':>4s} {'Win':>3s} {'Reason':14s} {'Steps':>5s} {'DmgDiff':>8s} {'Dec':>4s}",
        ]
        for r in self.rounds:
            win_s = "YES" if r.candidate_won else "no"
            lines.append(
                f"{r.scenario:24s} {r.seed:4d} {r.candidate_team:>4s} {win_s:>3s} "
                f"{r.end_reason:14s} {r.steps:5d} {r.candidate_damage_diff:+8.1f} {r.candidate_decisions:4d}"
            )
        return "\n".join(lines)


def run_round(
    scenario: CombatScenario,
    *,
    t_agent: TacticalAgent,
    ct_agent: TacticalAgent,
    candidate_team: str = "T",
    seed: int = 0,
    trigger_cfg: TriggerConfig | None = None,
    nav: Navigator | None = None,
    record_replay: bool = False,
    replay_path: str | Path | None = None,
    collision_path: str | None = None,
) -> RoundResult:
    """Run a single multi-player bomb round with Tactical Brain agents controlling both teams."""
    if candidate_team not in ("T", "CT"):
        raise ValueError(f"candidate_team must be 'T' or 'CT', got {candidate_team!r}")

    cfg = FastSimConfig(
        num_envs=1,
        scenarios=(scenario,),
        seed=seed,
        obs_mode="legal",
        collision_path=collision_path,
        terminate_on_ego_death=False,
        auto_reset=False,
        params={
            ("sim", "bomb"): 1.0,
            ("sim", "obs_bomb"): 1.0,
            ("sim", "route_cache"): 1.0,
        },
    )
    env = FastSimVecEnv(cfg)
    n_players = len(scenario.spawns)

    # Give CT slots defuse kits (first CT gets kit) and keep bomb carrier on first T.
    ordered_spawns = env._slot_order(scenario)
    t_slots = [k for k, sp in enumerate(ordered_spawns) if sp.team == "T"]
    ct_slots = [k for k, sp in enumerate(ordered_spawns) if sp.team == "CT"]
    carrier = t_slots[0] if t_slots else -1
    defuser_mask = 0
    for k in ct_slots:
        defuser_mask |= 1 << k
    env.core.set_scenario_bomb([carrier], [defuser_mask])

    # Control every player slot with StrikeBench's Tactical Action Layer.
    env.set_controlled_slots(list(range(n_players)))
    env.reset(seed=seed)

    t_agent.reset_round()
    ct_agent.reset_round()

    # Human-readable slot names (T1, T2, CT1, CT2, ...).
    player_names: list[str] = []
    t_num = ct_num = 0
    slot_teams: list[str] = []
    for slot in range(n_players):
        team = TEAM_NAME[int(env.players[0, slot, PF["team"]])]
        slot_teams.append(team)
        if team == "T":
            t_num += 1
            player_names.append(f"T{t_num}")
        else:
            ct_num += 1
            player_names.append(f"CT{ct_num}")

    nav_inst = nav or get_navigator(collision_path)
    executor = TacticalActionExecutor(env, nav=nav_inst)
    triggers = TacticalTriggerTracker(n_players, trigger_cfg or TriggerConfig())
    radio_bus = TeamRadioBus()
    active_orders: list[TacticalOrder | None] = [None] * n_players

    recorder = (
        StrikeBenchReplayRecorder(
            scenario_name=scenario.name,
            t_agent_name=t_agent.name,
            ct_agent_name=ct_agent.name,
            seed=seed,
            player_names=player_names,
        )
        if (record_replay or replay_path is not None)
        else None
    )

    cand_usage = TokenUsage()
    opp_usage = TokenUsage()
    cand_decisions = 0
    opp_decisions = 0
    cand_dmg_dealt = 0.0
    cand_dmg_taken = 0.0
    bomb_planted = False
    bomb_defused = False
    bomb_exploded = False
    total_radio = 0

    d_pitch = np.zeros((1, env.max_players), dtype=np.float32)
    d_yaw = np.zeros((1, env.max_players), dtype=np.float32)
    buttons = np.zeros((1, env.max_players, NUM_BUTTONS), dtype=np.float32)

    if recorder is not None:
        recorder.record_frame(env, 0, buttons[0])

    # Cap total steps slightly above max_steps + bomb_timer (40s = 640 steps) to prevent infinite loops.
    hard_step_limit = scenario.max_steps + 700
    steps_taken = 0

    for _ in range(hard_step_limit):
        if bool(env.terminated[0]) or bool(env.truncated[0]):
            break

        # 1. Event-driven Tactical Brain wakeups (strictly legal observations)
        for slot in range(n_players):
            if env.players[0, slot, PF["alive"]] <= 0:
                continue
            team = slot_teams[slot]
            team_msgs = radio_bus.for_team(team)
            briefing = serialize_legal_briefing(
                env,
                0,
                slot,
                player_names=player_names,
                team_radio=team_msgs,
                current_order=active_orders[slot],
            )
            last_sender = team_msgs[-1].sender_slot if team_msgs else None
            reasons = triggers.check(
                slot, briefing, active_orders[slot], len(team_msgs), last_sender
            )
            if reasons:
                agent = t_agent if team == "T" else ct_agent
                resp = agent.decide(briefing, reasons)
                active_orders[slot] = resp.order
                triggers.on_new_order(slot)

                if team == candidate_team:
                    cand_decisions += 1
                    cand_usage = cand_usage + resp.usage
                else:
                    opp_decisions += 1
                    opp_usage = opp_usage + resp.usage

                if recorder is not None:
                    recorder.record_decision(
                        step=briefing.step,
                        slot=slot,
                        team=team,
                        agent_name=agent.name,
                        triggers=reasons,
                        order=resp.order,
                        latency_ms=resp.latency_ms,
                        prompt_tokens=resp.usage.prompt_tokens,
                        completion_tokens=resp.usage.completion_tokens,
                    )

                if resp.order.say:
                    rmsg = RadioMessage(
                        step=briefing.step,
                        time_sec=briefing.elapsed_sec,
                        sender_slot=slot,
                        sender_name=player_names[slot],
                        team=team,
                        message=resp.order.say,
                        sender_callout=briefing.self_state.callout,
                    )
                    radio_bus.post(rmsg)
                    total_radio += 1
                    if recorder is not None:
                        recorder.record_radio(rmsg)

        # 2. 16 Hz Aim & Movement Controller execution for all controlled slots
        d_pitch.fill(0.0)
        d_yaw.fill(0.0)
        buttons.fill(0.0)
        for slot in range(n_players):
            order = active_orders[slot]
            if order is None or env.players[0, slot, PF["alive"]] <= 0:
                continue
            dp, dy, btns = executor.compute_slot_action(0, slot, order)
            d_pitch[0, slot] = dp
            d_yaw[0, slot] = dy
            buttons[0, slot] = btns

        env.step({"delta_pitch": d_pitch, "delta_yaw": d_yaw, "buttons": buttons})
        steps_taken += 1

        # 3. Track damage & bomb events
        for ev in env.events_as_dicts(0):
            kind = ev["event"]
            if kind == "player_hurt":
                dmg = float(ev.get("dmg_health", 0))
                atk_team = TEAM_NAME.get(int(ev.get("attacker_team", 0)), "")
                vic_team = TEAM_NAME.get(int(ev.get("victim_team", 0)), "")
                if atk_team == candidate_team and vic_team != candidate_team:
                    cand_dmg_dealt += dmg
                elif vic_team == candidate_team and atk_team != candidate_team:
                    cand_dmg_taken += dmg
            elif kind == "bomb_planted":
                bomb_planted = True
            elif kind == "bomb_defused":
                bomb_defused = True
            elif kind == "bomb_exploded":
                bomb_exploded = True

        if recorder is not None:
            recorder.record_frame(env, 0, buttons[0])

    # Determine winner and end reason
    g = env.globals[0]
    winner = TEAM_NAME.get(int(g[GF["winner"]]), "")
    bomb_state_name = BOMB_STATES.get(int(g[GF["bomb_state"]]), "absent")
    if bomb_exploded or bomb_state_name == "exploded":
        bomb_exploded = True
        end_reason = "bomb_exploded"
    elif bomb_defused or bomb_state_name == "defused":
        bomb_defused = True
        end_reason = "bomb_defused"
    elif bool(env.truncated[0]):
        end_reason = "time_expired"
        if not winner:
            winner = "CT"
    else:
        end_reason = "elimination"

    cand_slots = t_slots if candidate_team == "T" else ct_slots
    opp_slots = ct_slots if candidate_team == "T" else t_slots
    cand_surv = sum(1 for k in cand_slots if env.players[0, k, PF["alive"]] > 0.5)
    opp_surv = sum(1 for k in opp_slots if env.players[0, k, PF["alive"]] > 0.5)

    result = RoundResult(
        scenario=scenario.name,
        seed=seed,
        candidate_team=candidate_team,
        winner=winner,
        candidate_won=(winner == candidate_team),
        end_reason=end_reason,
        steps=steps_taken,
        duration_sec=round(steps_taken / 16.0, 2),
        bomb_planted=bomb_planted,
        bomb_defused=bomb_defused,
        bomb_exploded=bomb_exploded,
        candidate_damage_dealt=cand_dmg_dealt,
        candidate_damage_taken=cand_dmg_taken,
        candidate_damage_diff=cand_dmg_dealt - cand_dmg_taken,
        candidate_survivors=cand_surv,
        candidate_team_size=len(cand_slots),
        opponent_survivors=opp_surv,
        opponent_team_size=len(opp_slots),
        candidate_decisions=cand_decisions,
        opponent_decisions=opp_decisions,
        radio_messages=total_radio,
        candidate_usage=cand_usage,
        opponent_usage=opp_usage,
        replay_path=str(replay_path) if replay_path is not None else None,
    )

    if recorder is not None and replay_path is not None:
        recorder.save(replay_path, summary=result.to_dict())

    return result


def run_benchmark(
    *,
    candidate: str | TacticalAgent = "scripted_default",
    opponent: str | TacticalAgent = "mock",
    scenario_names: Sequence[str] | None = None,
    seeds: Sequence[int] = (0,),
    swap_sides: bool = True,
    trigger_cfg: TriggerConfig | None = None,
    replay_dir: str | Path | None = None,
    collision_path: str | None = None,
) -> BenchmarkSummary:
    """Run StrikeBench across a suite of scenarios and seeds, optionally with side swaps."""
    cand_agent = create_agent(candidate) if isinstance(candidate, str) else candidate
    opp_agent = create_agent(opponent) if isinstance(opponent, str) else opponent
    scenarios = resolve_strikebench_scenarios(list(scenario_names) if scenario_names else None)
    nav = get_navigator(collision_path)

    rounds: list[RoundResult] = []
    sides_to_play = ("T", "CT") if swap_sides else (None,)

    for sc in scenarios:
        for seed in seeds:
            for side in sides_to_play:
                cand_team = side if side is not None else sc.ego_team
                t_ag = cand_agent if cand_team == "T" else opp_agent
                ct_ag = cand_agent if cand_team == "CT" else opp_agent

                rpath: Path | None = None
                if replay_dir is not None:
                    rpath = Path(replay_dir) / f"{sc.name}_seed{seed}_{cand_team}.json"

                res = run_round(
                    sc,
                    t_agent=t_ag,
                    ct_agent=ct_ag,
                    candidate_team=cand_team,
                    seed=seed,
                    trigger_cfg=trigger_cfg,
                    nav=nav,
                    replay_path=rpath,
                    collision_path=collision_path,
                )
                rounds.append(res)

    n = max(len(rounds), 1)
    wins = sum(1 for r in rounds if r.candidate_won)
    t_rounds = [r for r in rounds if r.candidate_team == "T"]
    ct_rounds = [r for r in rounds if r.candidate_team == "CT"]
    t_wr = sum(1 for r in t_rounds if r.candidate_won) / len(t_rounds) if t_rounds else None
    ct_wr = sum(1 for r in ct_rounds if r.candidate_won) / len(ct_rounds) if ct_rounds else None

    total_cand_usage = TokenUsage()
    total_opp_usage = TokenUsage()
    for r in rounds:
        total_cand_usage = total_cand_usage + r.candidate_usage
        total_opp_usage = total_opp_usage + r.opponent_usage

    total_surv = sum(r.candidate_survivors for r in rounds)
    total_team_slots = max(sum(r.candidate_team_size for r in rounds), 1)
    total_dec = sum(r.candidate_decisions for r in rounds)

    return BenchmarkSummary(
        candidate_agent=cand_agent.name,
        opponent_agent=opp_agent.name,
        num_rounds=len(rounds),
        win_rate=wins / n,
        t_win_rate=t_wr,
        ct_win_rate=ct_wr,
        bomb_plants=sum(1 for r in rounds if r.bomb_planted),
        bomb_defuses=sum(1 for r in rounds if r.bomb_defused),
        bomb_explosions=sum(1 for r in rounds if r.bomb_exploded),
        mean_damage_diff=sum(r.candidate_damage_diff for r in rounds) / n,
        survival_rate=total_surv / total_team_slots,
        total_decisions=total_dec,
        mean_decisions_per_round=total_dec / n,
        total_radio_messages=sum(r.radio_messages for r in rounds),
        candidate_usage=total_cand_usage,
        opponent_usage=total_opp_usage,
        rounds=rounds,
    )


def save_benchmark_report(summary: BenchmarkSummary, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(summary.to_dict(), indent=2))
    return p
