"""Tactical Action Layer: event-driven decision triggers + 16 Hz Aim & Movement executor.

Separates high-level tactical orders (`TacticalOrder`) from 16 Hz reflexes:
- `TacticalTriggerTracker` extends `OptionController`'s event-driven pattern using strictly
  fog-of-war-legal observations (round start, timer, enemy spotted/lost, teammate death,
  damage taken, bomb planted/dropped, incoming team radio, order arrival).
- `TacticalActionExecutor` translates each controlled player's active `TacticalOrder` into
  16 Hz view deltas and button presses using Dust II's `Navigator` and `scripted_action_arrays`
  (version 5 with counter-strafing and body-part aiming).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from cs2rl.data.schema import BUTTON_INDEX, NUM_BUTTONS
from cs2rl.sim.env import PF, FastSimVecEnv
from cs2rl.sim.nav import Navigator, Point, get_navigator
from cs2rl.sim.scripted_teacher import (
    FIRE,
    MOVE_BACK,
    MOVE_SCRIPT,
    MOVE_STOP,
    USE,
    ScriptedTeacherConfig,
    enemies_in_view,
    scripted_action_arrays,
)
from cs2rl.strikebench.callouts import site_callout, try_resolve_callout
from cs2rl.strikebench.observer import (
    OBS_BOMB,
    OBS_OTHER,
    OBS_SELF,
    OBS_SOUND,
    LegalBriefing,
    _view_to_world,
)
from cs2rl.strikebench.orders import RadioMessage, TacticalOrder

WALK = BUTTON_INDEX["walk"]


@dataclass(frozen=True)
class TriggerConfig:
    """Timing and thresholds for event-driven tactical wakeups (at 16 Hz)."""

    decision_interval_steps: int = 48  # 3.0 s periodic check-in
    min_retrigger_steps: int = 8  # 0.5 s cooldown on reactive triggers
    arrival_radius: float = 112.0  # units (horizontal) to consider a callout reached
    arrival_z_tol: float = 72.0


@dataclass
class _SlotTriggerState:
    last_decision_step: int = -10_000
    prev_spotted: int = 0
    prev_alive_teammates: int = -1
    prev_hp: int = 100
    prev_bomb_status: str = "unknown"
    last_radio_idx: int = 0
    arrived_notified: bool = False


class TacticalTriggerTracker:
    """Determines which controlled slots should wake up their Tactical Brain on a given step.

    All trigger conditions are computed strictly from `LegalBriefing` (never privileged state).
    """

    def __init__(self, max_players: int, cfg: TriggerConfig | None = None) -> None:
        self.cfg = cfg or TriggerConfig()
        self.max_players = max_players
        self._slots: list[_SlotTriggerState] = [_SlotTriggerState() for _ in range(max_players)]

    def reset(self) -> None:
        self._slots = [_SlotTriggerState() for _ in range(self.max_players)]

    def check(
        self,
        slot: int,
        briefing: LegalBriefing,
        current_order: TacticalOrder | None,
        team_radio_count: int,
        last_radio_sender_slot: int | None,
    ) -> tuple[str, ...]:
        """Return trigger reasons (empty tuple if no decision is due for `slot` this step)."""
        st = self._slots[slot]
        step = briefing.step
        since = step - st.last_decision_step

        if not briefing.self_state.alive:
            return ()

        spotted = len(briefing.enemies_spotted)
        alive_tm = sum(1 for t in briefing.teammates if t.alive)
        hp = briefing.self_state.hp
        bomb_status = briefing.bomb.status

        # Check arrival at callout target for movement orders.
        arrived = False
        if (
            current_order is not None
            and current_order.verb in ("move_to", "fall_back")
            and current_order.callout
            and not st.arrived_notified
        ):
            zone = try_resolve_callout(current_order.callout)
            if zone is not None:
                me = briefing.self_state.pos
                d2 = math.hypot(zone.anchor[0] - me[0], zone.anchor[1] - me[1])
                dz = abs(zone.anchor[2] - me[2])
                if d2 <= self.cfg.arrival_radius and dz <= self.cfg.arrival_z_tol:
                    arrived = True

        immediate: list[str] = []
        reactive: list[str] = []

        if step == 0 or current_order is None:
            immediate.append("round_start")
        if bomb_status == "planted" and st.prev_bomb_status != "planted" and step > 0:
            immediate.append("bomb_planted")

        if since >= self.cfg.decision_interval_steps:
            reactive.append("timer")
        if step > 0:
            if spotted > st.prev_spotted:
                reactive.append("enemy_spotted")
            elif spotted < st.prev_spotted:
                reactive.append("enemy_lost")
            if st.prev_alive_teammates >= 0 and alive_tm < st.prev_alive_teammates:
                reactive.append("teammate_death")
            if hp < st.prev_hp:
                reactive.append("damage_taken")
            if bomb_status == "dropped" and st.prev_bomb_status != "dropped":
                reactive.append("bomb_dropped")
            if team_radio_count > st.last_radio_idx and last_radio_sender_slot != slot:
                reactive.append("team_radio")
            if arrived:
                reactive.append("order_arrived")

        # Update tracked state every step so edge transitions aren't missed.
        st.prev_spotted = spotted
        st.prev_alive_teammates = alive_tm
        st.prev_hp = hp
        st.prev_bomb_status = bomb_status

        reasons: list[str] = list(immediate)
        if reactive and (since >= self.cfg.min_retrigger_steps or immediate):
            reasons.extend(reactive)

        if reasons:
            st.last_decision_step = step
            st.last_radio_idx = team_radio_count
            if arrived:
                st.arrived_notified = True
            return tuple(dict.fromkeys(reasons))
        return ()

    def on_new_order(self, slot: int) -> None:
        self._slots[slot].arrived_notified = False


@dataclass
class TeamRadioBus:
    """Team-isolated radio message log."""

    messages: dict[str, list[RadioMessage]] = field(default_factory=lambda: {"T": [], "CT": []})

    def reset(self) -> None:
        self.messages = {"T": [], "CT": []}

    def post(self, msg: RadioMessage) -> None:
        self.messages.setdefault(msg.team, []).append(msg)

    def for_team(self, team: str) -> list[RadioMessage]:
        return self.messages.get(team, [])


def _legal_bomb_world_pos(obs_vec: np.ndarray, max_players: int) -> tuple[Point | None, str | None, bool]:
    """Extract known bomb `(pos, site, dropped)` strictly from `obs_vec` (never privileged)."""
    o = np.asarray(obs_vec, dtype=np.float32).reshape(-1)
    base = OBS_SELF + (max_players - 1) * OBS_OTHER + OBS_SOUND
    if o.size < base + OBS_BOMB:
        return None, None, False
    b = o[base : base + OBS_BOMB]
    site = "A" if b[3] > 0.5 else ("B" if b[4] > 0.5 else None)
    dropped = bool(b[9] > 0.5)
    if b[8] <= 0.5:
        return None, site, dropped
    me_pos: Point = (float(o[5]) * 4096.0, float(o[6]) * 4096.0, float(o[7]) * 512.0)
    sy, cy = float(o[11]), float(o[12])
    pos = _view_to_world(
        me_pos, sy, cy, float(b[10]) * 2048.0, float(b[11]) * 2048.0, float(b[12]) * 512.0
    )
    return pos, site, dropped


class TacticalActionExecutor:
    """Executes `TacticalOrder`s at 16 Hz over `FastSimVecEnv` + `Navigator` + `scripted_teacher`."""

    def __init__(
        self,
        env: FastSimVecEnv,
        *,
        nav: Navigator | None = None,
        teacher_cfg: ScriptedTeacherConfig | None = None,
        arrival_radius: float = 96.0,
    ) -> None:
        self.env = env
        self.nav = nav or get_navigator(env.cfg.collision_path)
        self.teacher_cfg = teacher_cfg or ScriptedTeacherConfig(aim_height=61.0, version=5)
        self.arrival_radius = float(arrival_radius)
        self._ready_buf = np.zeros(env.num_envs, dtype=np.uint8)
        self._aim_buf = np.zeros((env.num_envs, env.max_players, 3), dtype=np.float32)
        self._walk_buf = np.zeros((env.num_envs, 3), dtype=np.float32)
        self._look_buf = np.zeros((env.num_envs, 3), dtype=np.float32)
        self._prev_turn: dict[int, tuple[float, float]] = {}

    def _route_to(self, start: Point, goal: Point) -> tuple[Point, Point]:
        res = self.nav.route(start, goal, lookahead=3, look_nodes=48)
        if res is not None:
            return res
        s_near = self.nav.nearest(start)
        g_near = self.nav.nearest(goal)
        if s_near is not None and g_near is not None:
            res = self.nav.route(s_near, g_near, lookahead=3, look_nodes=48)
            if res is not None:
                return res
        return goal, goal

    def compute_slot_action(
        self,
        b: int,
        slot: int,
        order: TacticalOrder,
    ) -> tuple[float, float, np.ndarray]:
        """Compute `(delta_pitch, delta_yaw, buttons[12])` for env `b`, player `slot`."""
        env = self.env
        p = env.max_players
        me_row = env.players[b, slot]
        if me_row[PF["alive"]] <= 0:
            return 0.0, 0.0, np.zeros(NUM_BUTTONS, dtype=np.float32)

        me_pos: Point = (
            float(me_row[PF["pos"]]),
            float(me_row[PF["pos"] + 1]),
            float(me_row[PF["pos"] + 2]),
        )

        # Reorder players so `slot` sits at index 0 (as required by `scripted_action_arrays`).
        slot_order = [slot] + [j for j in range(p) if j != slot]
        players_b = env.players[b : b + 1, slot_order]
        old_los = int(env.players[b, slot, PF["los_mask"]])
        remapped_los = 0
        for k, j in enumerate(slot_order):
            remapped_los |= ((old_los >> j) & 1) << k
        los_arr = np.array([remapped_los], dtype=np.int64)

        env.core.ego_aim_points(self._aim_buf, self.teacher_cfg.aim_first, slot)
        aim_b = self._aim_buf[b : b + 1, slot_order]

        in_view = bool(enemies_in_view(players_b, los_arr, self.teacher_cfg).any())
        hold_fire = order.engage_mode == "hold_fire"
        move_opt = MOVE_SCRIPT
        want_walk = False
        want_bomb_use = False

        # Resolve goal point and look point according to the tactical verb.
        goal_pos: Point | None = None
        watch_pos: Point | None = None
        obs_vec = env.obs_all[b, slot]
        bomb_pos, bomb_site, bomb_dropped = _legal_bomb_world_pos(obs_vec, p)

        if order.verb == "plant_bomb":
            target_site = order.site or ("B" if order.callout == "b_site" else "A")
            # Check if carrying bomb via legal obs block.
            bomb_base = OBS_SELF + (p - 1) * OBS_OTHER + OBS_SOUND
            carries = obs_vec.size >= bomb_base + OBS_BOMB and obs_vec[bomb_base] > 0.5
            if carries:
                goal_pos = site_callout(target_site).anchor
                want_bomb_use = True
            elif bomb_dropped and bomb_pos is not None:
                goal_pos = bomb_pos
            else:
                goal_pos = site_callout(target_site).anchor

        elif order.verb == "defuse_bomb":
            want_bomb_use = True
            if bomb_pos is not None:
                goal_pos = bomb_pos
            elif bomb_site is not None:
                goal_pos = site_callout(bomb_site).anchor
            else:
                goal_pos = me_pos

        else:
            zone = try_resolve_callout(order.callout)
            goal_pos = zone.anchor if zone is not None else me_pos
            if order.verb == "hold_angle" and order.watch_callout:
                w_zone = try_resolve_callout(order.watch_callout)
                if w_zone is not None:
                    watch_pos = w_zone.anchor

        dist_2d = math.hypot(goal_pos[0] - me_pos[0], goal_pos[1] - me_pos[1])
        dist_z = abs(goal_pos[2] - me_pos[2])
        at_goal = dist_2d <= self.arrival_radius and dist_z <= 72.0

        if order.verb == "move_to":
            if at_goal:
                move_opt = MOVE_STOP
                walk_pt, look_pt = me_pos, me_pos
            else:
                walk_pt, look_pt = self._route_to(me_pos, goal_pos)
                want_walk = order.pace == "walk"

        elif order.verb == "hold_angle":
            if at_goal:
                move_opt = MOVE_STOP
                walk_pt = me_pos
                look_pt = watch_pos if watch_pos is not None else me_pos
            else:
                walk_pt, look_pt = self._route_to(me_pos, goal_pos)
                want_walk = order.pace == "walk"

        elif order.verb == "push_and_clear":
            if at_goal:
                # Once at target zone, follow legal goal (nearest spotted/heard enemy or site)
                # so the player actively clears angles instead of standing idle.
                env.core.ego_routes(self._walk_buf, self._look_buf, slot=slot, legal=True)
                walk_pt = tuple(float(v) for v in self._walk_buf[b])
                look_pt = tuple(float(v) for v in self._look_buf[b])
            else:
                walk_pt, look_pt = self._route_to(me_pos, goal_pos)
                want_walk = order.pace == "walk"

        elif order.verb == "fall_back":
            if at_goal:
                move_opt = MOVE_STOP
                walk_pt, look_pt = me_pos, me_pos
            else:
                walk_pt, look_pt = self._route_to(me_pos, goal_pos)
                want_walk = order.pace == "walk"
                if in_view:
                    move_opt = MOVE_BACK

        elif order.verb in ("plant_bomb", "defuse_bomb"):
            if at_goal and order.verb == "plant_bomb":
                walk_pt, look_pt = me_pos, me_pos
                move_opt = MOVE_STOP
            elif dist_2d <= 48.0 and dist_z <= 72.0 and order.verb == "defuse_bomb":
                walk_pt, look_pt = me_pos, me_pos
                move_opt = MOVE_STOP
            else:
                walk_pt, look_pt = self._route_to(me_pos, goal_pos)
                want_walk = order.pace == "walk"
        else:
            walk_pt, look_pt = self._route_to(me_pos, goal_pos)

        options = {
            "move": np.array([move_opt], dtype=np.int64),
            "hold_fire": np.array([hold_fire], dtype=bool),
            "target_rank": np.array([0], dtype=np.int64),
        }
        # When holding fire and still moving to a goal (e.g. sticking a defuse/plant or
        # disengaging), suppress combat target-lock so the player keeps walking along the path.
        eff_los = np.zeros(1, dtype=np.int64) if (hold_fire and move_opt == MOVE_SCRIPT) else los_arr
        act = scripted_action_arrays(
            players_b,
            eff_los,
            np.asarray([walk_pt], dtype=np.float32),
            self.teacher_cfg,
            np.asarray([look_pt], dtype=np.float32),
            aim_b,
            options,
        )

        dp = float(act["delta_pitch"][0])
        dy = float(act["delta_yaw"][0])
        buttons = act["buttons"][0].copy()

        # Smooth, focused view motion: dampen abrupt single-step turns during navigation
        # while keeping responsive tracking during live gunfights.
        max_yaw_step = 22.0 if in_view else 14.0
        max_pitch_step = 14.0 if in_view else 8.0
        dy = max(-max_yaw_step, min(max_yaw_step, dy))
        dp = max(-max_pitch_step, min(max_pitch_step, dp))
        alpha = 0.72 if in_view else 0.45
        prev_dp, prev_dy = self._prev_turn.get(slot, (dp, dy))
        dp = alpha * dp + (1.0 - alpha) * prev_dp
        dy = alpha * dy + (1.0 - alpha) * prev_dy
        self._prev_turn[slot] = (dp, dy)

        # Apply silent walk when requested and moving without an active gunfight.
        if want_walk and not in_view and float(buttons[:4].max()) > 0.5:
            buttons[WALK] = 1.0

        # Bomb plant / defuse execution: hold USE when in range and safe (or sticking defuse).
        if want_bomb_use:
            self._ready_buf[:] = 0
            env.core.slot_bomb_ready(self._ready_buf, slot)
            if self._ready_buf[b] > 0 and (not in_view or hold_fire):
                buttons[:4] = 0.0
                buttons[FIRE] = 0.0
                buttons[WALK] = 0.0
                buttons[USE] = 1.0

        return dp, dy, buttons
