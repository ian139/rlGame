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
from cs2rl.strikebench.metal_renderer import (
    AnimationTracker,
    MetalPOVRenderer,
    MetalRendererConfig,
    get_metal_renderer,
    is_metal_available,
)
from cs2rl.strikebench.observer import serialize_legal_briefing
from cs2rl.strikebench.orders import RadioMessage, TacticalOrder
from cs2rl.strikebench.replay import StrikeBenchReplayRecorder
from cs2rl.strikebench.scenarios import resolve_strikebench_scenarios
from cs2rl.strikebench.scoring import (
    PillarScores,
    PillarScoreTracker,
    aggregate_pillar_scores,
)
from cs2rl.strikebench.team_igl import TeamIGLCoordinator
from cs2rl.strikebench.utility import UtilityManager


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
    render_3d: bool = False
    candidate_pillars: PillarScores | None = None
    opponent_pillars: PillarScores | None = None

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
    candidate_pillars: dict[str, float] = field(default_factory=dict)
    opponent_pillars: dict[str, float] = field(default_factory=dict)
    render_3d: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_agent": self.candidate_agent,
            "opponent_agent": self.opponent_agent,
            "num_rounds": self.num_rounds,
            "render_3d": self.render_3d,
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
            "candidate_pillars": dict(self.candidate_pillars),
            "opponent_pillars": dict(self.opponent_pillars),
            "candidate_usage": asdict(self.candidate_usage),
            "opponent_usage": asdict(self.opponent_usage),
            "rounds": [r.to_dict() for r in self.rounds],
        }

    def format_table(self) -> str:
        t_wr = f"{self.t_win_rate * 100:.1f}%" if self.t_win_rate is not None else "n/a"
        ct_wr = f"{self.ct_win_rate * 100:.1f}%" if self.ct_win_rate is not None else "n/a"
        u = self.candidate_usage
        cp = self.candidate_pillars
        op = self.opponent_pillars
        lines = [
            f"=== StrikeBench v2 Evaluation Summary ({'3D Metal' if self.render_3d else 'FastSim'}) ===",
            f"Candidate: {self.candidate_agent}  vs  Opponent: {self.opponent_agent}",
            f"Rounds:    {self.num_rounds}",
            f"Win Rate:  {self.win_rate * 100:.1f}% (T: {t_wr}, CT: {ct_wr})",
            f"Bomb:      {self.bomb_plants} plants, {self.bomb_defuses} defuses, {self.bomb_explosions} explosions",
            f"Dmg Diff:  {self.mean_damage_diff:+.1f} / round",
            f"Survival:  {self.survival_rate * 100:.1f}%",
        ]
        if cp:
            lines.append(
                f"Pillars (Cand): Overall {cp.get('overall_score', 0):.1f} | "
                f"Perception {cp.get('perception_score', 0):.1f} | "
                f"Aim {cp.get('aim_score', 0):.1f} | "
                f"Game-Sense {cp.get('gamesense_score', 0):.1f}"
            )
        if op:
            lines.append(
                f"Pillars (Opp):  Overall {op.get('overall_score', 0):.1f} | "
                f"Perception {op.get('perception_score', 0):.1f} | "
                f"Aim {op.get('aim_score', 0):.1f} | "
                f"Game-Sense {op.get('gamesense_score', 0):.1f}"
            )
        lines.extend([
            f"Decisions: {self.total_decisions} total ({self.mean_decisions_per_round:.1f} / round), Radio: {self.total_radio_messages}",
            f"Tokens:    {u.total_tokens} (prompt={u.prompt_tokens}, completion={u.completion_tokens}, est=${u.estimated_cost_usd:.4f})",
            "",
            "Per-Round Breakdown:",
            f"{'Scenario':24s} {'Seed':>4s} {'Side':>4s} {'Win':>3s} {'Reason':14s} {'Steps':>5s} {'DmgDiff':>8s} {'Aim':>5s} {'Perc':>5s} {'GS':>5s}",
        ])
        for r in self.rounds:
            win_s = "YES" if r.candidate_won else "no"
            aim_s = f"{r.candidate_pillars.aim_score:5.1f}" if r.candidate_pillars else "  n/a"
            perc_s = f"{r.candidate_pillars.perception_score:5.1f}" if r.candidate_pillars else "  n/a"
            gs_s = f"{r.candidate_pillars.gamesense_score:5.1f}" if r.candidate_pillars else "  n/a"
            lines.append(
                f"{r.scenario:24s} {r.seed:4d} {r.candidate_team:>4s} {win_s:>3s} "
                f"{r.end_reason:14s} {r.steps:5d} {r.candidate_damage_diff:+8.1f} {aim_s} {perc_s} {gs_s}"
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
    render_3d: bool = False,
    metal_renderer: MetalPOVRenderer | None = None,
    pov_stride: int = 2,
    record_pov_jpegs: bool = True,
    team_igl: bool = False,
) -> RoundResult:
    """Run a single multi-player bomb round with Tactical Brain / VLM / Visual RL agents."""
    if candidate_team not in ("T", "CT"):
        raise ValueError(f"candidate_team must be 'T' or 'CT', got {candidate_team!r}")

    t_is_pixel = bool(getattr(t_agent, "is_direct_pixel_agent", False))
    ct_is_pixel = bool(getattr(ct_agent, "is_direct_pixel_agent", False))
    need_metal = bool(render_3d or t_is_pixel or ct_is_pixel)
    renderer: MetalPOVRenderer | None = metal_renderer
    if need_metal and renderer is None:
        if not is_metal_available():
            raise RuntimeError(
                "3D Metal rendering requested (or required by a Visual RL agent), "
                "but libcs2.dylib / de_dust2.cs2map were not found on this machine."
            )
        renderer = get_metal_renderer(MetalRendererConfig(max_views=max(10, len(scenario.spawns))))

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
    anim_tracker = AnimationTracker(n_players)
    pillar_tracker = PillarScoreTracker(slot_teams)
    igl_coord = TeamIGLCoordinator() if team_igl else None
    utility_mgr = UtilityManager(n_players, smokes_per_player=1, flashes_per_player=1)

    pov_dir: Path | None = None
    if replay_path is not None and renderer is not None and record_pov_jpegs:
        rp = Path(replay_path)
        pov_dir = rp.parent / f"{rp.stem}_pov"

    recorder = (
        StrikeBenchReplayRecorder(
            scenario_name=scenario.name,
            t_agent_name=t_agent.name,
            ct_agent_name=ct_agent.name,
            seed=seed,
            player_names=player_names,
            pov_dir=pov_dir,
            pov_stride=max(1, int(pov_stride)),
            pov_width=renderer.cfg.width if renderer is not None else 448,
            pov_height=renderer.cfg.height if renderer is not None else 252,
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
        if renderer is not None and pov_dir is not None:
            alive_slots = [s for s in range(n_players) if env.players[0, s, PF["alive"]] > 0.5]
            if alive_slots:
                init_povs = renderer.render_fastsim_povs(
                    env, 0, alive_slots, anim_phases=anim_tracker.anim_phase, death_timers=anim_tracker.death_timer
                )
                recorder.record_pov_frames(0, init_povs)

    # Cap total steps slightly above max_steps + bomb_timer (40s = 640 steps) to prevent infinite loops.
    hard_step_limit = scenario.max_steps + 700
    steps_taken = 0
    eff_pov_stride = max(1, int(pov_stride))

    for _ in range(hard_step_limit):
        if bool(env.terminated[0]) or bool(env.truncated[0]):
            break

        # Mask LOS rays passing through active smoke clouds before observer & executor run.
        utility_mgr.apply_smoke_los_mask(env, 0, steps_taken)

        # 0. Identify wakeups and which player slots need a 3D Metal POV render this step.
        pending_wakeups: list[tuple[int, str, Any, tuple[str, ...]]] = []
        briefings_step: dict[int, Any] = {}
        render_slots: set[int] = set()
        record_pov_this_step = (
            recorder is not None and renderer is not None and pov_dir is not None and (steps_taken % eff_pov_stride == 0)
        )

        for slot in range(n_players):
            if env.players[0, slot, PF["alive"]] <= 0:
                continue
            team = slot_teams[slot]
            is_px = t_is_pixel if team == "T" else ct_is_pixel
            if is_px or record_pov_this_step:
                render_slots.add(slot)
            team_msgs = radio_bus.for_team(team)
            briefing = serialize_legal_briefing(
                env,
                0,
                slot,
                player_names=player_names,
                team_radio=team_msgs,
                current_order=active_orders[slot],
            )
            briefings_step[slot] = briefing
            last_sender = team_msgs[-1].sender_slot if team_msgs else None
            reasons = triggers.check(
                slot, briefing, active_orders[slot], len(team_msgs), last_sender
            )
            if reasons:
                pending_wakeups.append((slot, team, briefing, reasons))
                if renderer is not None:
                    render_slots.add(slot)

        # Single batched GPU render for all needed player POVs this step.
        povs: dict[int, np.ndarray] = {}
        if renderer is not None and render_slots:
            povs = renderer.render_fastsim_povs(
                env,
                0,
                sorted(render_slots),
                anim_phases=anim_tracker.anim_phase,
                death_timers=anim_tracker.death_timer,
                buttons_all=buttons[0],
            )

        # 1. Event-driven Tactical Brain / VLM wakeups (Team-IGL batched for 5v5 LLMs, or per-slot)
        igl_handled_teams: set[str] = set()
        if igl_coord is not None and pending_wakeups:
            for team in ("T", "CT"):
                agent = t_agent if team == "T" else ct_agent
                if not callable(getattr(agent, "complete_json", None)):
                    continue
                team_pending = [w for w in pending_wakeups if w[1] == team]
                if not team_pending:
                    continue
                team_briefings = {
                    s: b for s, b in briefings_step.items() if slot_teams[s] == team
                }
                if not team_briefings:
                    continue
                igl_handled_teams.add(team)
                combined_reasons = tuple(dict.fromkeys(r for w in team_pending for r in w[3]))
                if not igl_coord.should_call(team, steps_taken, combined_reasons):
                    continue
                trig_slot = team_pending[0][0]
                dec = igl_coord.decide_team(
                    agent,
                    team=team,
                    step=steps_taken,
                    briefings_by_slot=team_briefings,
                    player_names=player_names,
                    trigger_slot=trig_slot,
                    trigger_reasons=combined_reasons,
                    trigger_pov_rgb=povs.get(trig_slot),
                )
                for s, order in dec.orders.items():
                    if order.verb in ("throw_smoke", "throw_flash"):
                        kind = "smoke" if order.verb == "throw_smoke" else "flash"
                        utility_mgr.try_throw(
                            env,
                            0,
                            slot=s,
                            team=team,
                            player_name=player_names[s],
                            kind=kind,
                            target_callout=order.callout,
                            step=steps_taken,
                            elapsed_sec=team_briefings[s].elapsed_sec,
                        )
                        order = TacticalOrder(
                            verb="push_and_clear" if kind == "flash" else "hold_angle",
                            callout=order.callout or team_briefings[s].self_state.callout,
                            watch_callout=order.watch_callout or order.callout,
                        )
                    active_orders[s] = order
                    triggers.on_new_order(s)
                if team == candidate_team:
                    cand_decisions += 1
                    cand_usage = cand_usage + dec.usage
                else:
                    opp_decisions += 1
                    opp_usage = opp_usage + dec.usage
                if recorder is not None:
                    for s, order in dec.orders.items():
                        recorder.record_decision(
                            step=team_briefings[s].step,
                            slot=s,
                            team=team,
                            agent_name=agent.name,
                            triggers=combined_reasons,
                            order=order,
                            latency_ms=dec.latency_ms if s == trig_slot else 0.0,
                            prompt_tokens=dec.usage.prompt_tokens if s == trig_slot else 0,
                            completion_tokens=dec.usage.completion_tokens if s == trig_slot else 0,
                        )
                if dec.team_plan:
                    ref_b = team_briefings[trig_slot]
                    rmsg = RadioMessage(
                        step=ref_b.step,
                        time_sec=ref_b.elapsed_sec,
                        sender_slot=trig_slot,
                        sender_name=player_names[trig_slot],
                        team=team,
                        message=dec.team_plan,
                        sender_callout=ref_b.self_state.callout,
                    )
                    radio_bus.post(rmsg)
                    total_radio += 1
                    if recorder is not None:
                        recorder.record_radio(rmsg)

        for slot, team, briefing, reasons in pending_wakeups:
            if team in igl_handled_teams:
                continue
            agent = t_agent if team == "T" else ct_agent
            resp = agent.decide(briefing, reasons, pov_rgb=povs.get(slot))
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

        # 2. 16 Hz Action Execution (Direct Visual RL pixel policy OR Smooth Tactical Controller)
        d_pitch.fill(0.0)
        d_yaw.fill(0.0)
        buttons.fill(0.0)
        for slot in range(n_players):
            if env.players[0, slot, PF["alive"]] <= 0:
                continue
            team = slot_teams[slot]
            agent = t_agent if team == "T" else ct_agent
            if getattr(agent, "is_direct_pixel_agent", False):
                if getattr(agent, "wants_env_for_pixels", False):
                    dp, dy, btns = agent.act_from_pixels_with_env(env, 0, slot, povs[slot])  # type: ignore[attr-defined]
                elif getattr(agent, "wants_self_hud", False):
                    from cs2rl.strikebench.eyes_policy import extract_legal_self_hud_single

                    hud = extract_legal_self_hud_single(env, 0, slot)
                    dp, dy, btns = agent.act_from_pixels(slot, povs[slot], self_hud=hud)  # type: ignore[attr-defined]
                else:
                    dp, dy, btns = agent.act_from_pixels(slot, povs[slot])  # type: ignore[attr-defined]
            else:
                order = active_orders[slot]
                if order is None:
                    continue
                if order.verb in ("throw_smoke", "throw_flash"):
                    kind = "smoke" if order.verb == "throw_smoke" else "flash"
                    utility_mgr.try_throw(
                        env,
                        0,
                        slot=slot,
                        team=team,
                        player_name=player_names[slot],
                        kind=kind,
                        target_callout=order.callout,
                        step=steps_taken,
                        elapsed_sec=steps_taken / 16.0,
                    )
                    order = TacticalOrder(
                        verb="push_and_clear" if kind == "flash" else "hold_angle",
                        callout=order.callout,
                        watch_callout=order.watch_callout or order.callout,
                    )
                    active_orders[slot] = order
                dp, dy, btns = executor.compute_slot_action(0, slot, order)
                if utility_mgr.is_blinded(slot, steps_taken):
                    btns[0] = 0.0  # suppress fire while flash-blinded
                    dy += float(np.sin(steps_taken * 0.7 + slot) * 4.0)
            d_pitch[0, slot] = dp
            d_yaw[0, slot] = dy
            buttons[0, slot] = btns

        pillar_tracker.record_pre_step(env, 0, steps_taken, d_pitch[0], d_yaw[0], buttons[0])
        env.step({"delta_pitch": d_pitch, "delta_yaw": d_yaw, "buttons": buttons})
        steps_taken += 1
        anim_tracker.update(env, 0)

        # 3. Track damage, hits, & bomb events
        step_events = env.events_as_dicts(0)
        pillar_tracker.record_events(step_events)
        for ev in step_events:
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
            if record_pov_this_step and povs:
                recorder.record_pov_frames(steps_taken, povs)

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

    final_pillars = pillar_tracker.finalize(
        env,
        0,
        winner=winner,
        bomb_planted=bomb_planted,
        bomb_defused=bomb_defused,
        bomb_exploded=bomb_exploded,
    )
    opp_team = "CT" if candidate_team == "T" else "T"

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
        render_3d=renderer is not None,
        candidate_pillars=final_pillars[candidate_team],
        opponent_pillars=final_pillars[opp_team],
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
    render_3d: bool = False,
    pov_stride: int = 2,
) -> BenchmarkSummary:
    """Run StrikeBench across a suite of scenarios and seeds, optionally with side swaps and 3D Metal POV."""
    cand_agent = create_agent(candidate) if isinstance(candidate, str) else candidate
    opp_agent = create_agent(opponent) if isinstance(opponent, str) else opponent
    scenarios = resolve_strikebench_scenarios(list(scenario_names) if scenario_names else None)
    nav = get_navigator(collision_path)

    need_metal = bool(
        render_3d
        or getattr(cand_agent, "is_direct_pixel_agent", False)
        or getattr(opp_agent, "is_direct_pixel_agent", False)
    )
    metal_rend: MetalPOVRenderer | None = None
    if need_metal:
        max_p = max(len(sc.spawns) for sc in scenarios)
        metal_rend = get_metal_renderer(MetalRendererConfig(max_views=max(10, max_p)))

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
                    render_3d=need_metal,
                    metal_renderer=metal_rend,
                    pov_stride=pov_stride,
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
    cand_p_list = [r.candidate_pillars for r in rounds if r.candidate_pillars is not None]
    opp_p_list = [r.opponent_pillars for r in rounds if r.opponent_pillars is not None]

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
        candidate_pillars=aggregate_pillar_scores(cand_p_list),
        opponent_pillars=aggregate_pillar_scores(opp_p_list),
        render_3d=need_metal,
    )


def save_benchmark_report(summary: BenchmarkSummary, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(summary.to_dict(), indent=2))
    return p
