"""Live `-insecure` CS2 online RL environment (`LiveCS2Env`) at 16 Hz."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from cs2rl.data.parquet_trajectory import NormStats, RewardConfig
from cs2rl.live.game_log import EpisodeLogWriter
from cs2rl.live.protocol import (
    CS2ServerBridgeClient,
    EncodedCriticState,
    LivePlayerState,
    LiveServerSnapshot,
    LiveVisibilityTargets,
    compute_live_step_reward,
    encode_live_critic_state,
    project_visible_enemies,
    select_ego_player,
)
from cs2rl.live.scenarios import CombatScenario, ScenarioBank, resolve_scenarios
from cs2rl.live.x11_bridge import ClientBridge, send_client_console_command
from cs2rl.models.action_space import BUTTON_NAMES, ActionSpace

logger = logging.getLogger(__name__)
_FIRE_BTN_IDX = BUTTON_NAMES.index("fire")


def episode_win_score(won: bool | None, deaths: int) -> float | None:
    """Win score for one episode, or None when the outcome is genuinely undecided (timeout).

    `terminate_on_ego_death` ends 2v2/3v3 episodes before `round_end` with `won=None`; dropping
    those would remove early ego deaths from the denominator and inflate the win rate.
    """
    if won is not None:
        return 1.0 if won else 0.0
    return 0.0 if deaths > 0 else None


def compute_nearest_enemy_geometry(
    snap: LiveServerSnapshot,
    ego: LivePlayerState | None,
) -> tuple[float, float]:
    """Return `(min_angle_deg, min_dist)` from ego view ray to nearest alive enemy torso."""
    if ego is None or not ego.player_alive:
        return 180.0, 9999.0
    ego_team = int(ego.team_num)
    if ego_team not in (2, 3):
        return 180.0, 9999.0

    pitch_rad = math.radians(float(ego.pitch))
    yaw_rad = math.radians(float(ego.yaw))
    cp = math.cos(pitch_rad)
    vx = cp * math.cos(yaw_rad)
    vy = cp * math.sin(yaw_rad)
    vz = -math.sin(pitch_rad)

    ex, ey, ez = float(ego.pos_x), float(ego.pos_y), float(ego.pos_z) + 64.0
    best_angle = 180.0
    best_dist = 9999.0
    for p in snap.players:
        if not p.player_alive or int(p.team_num) not in (2, 3) or int(p.team_num) == ego_team:
            continue
        dx = float(p.pos_x) - ex
        dy = float(p.pos_y) - ey
        dz = (float(p.pos_z) + 48.0) - ez
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        if dist < 1e-3:
            return 0.0, 0.0
        cos_ang = max(-1.0, min(1.0, (vx * dx + vy * dy + vz * dz) / dist))
        ang = math.degrees(math.acos(cos_ang))
        if dist < best_dist:
            best_dist = dist
        if dist <= 2000.0 and ang < best_angle:
            best_angle = ang
    return best_angle, best_dist


@dataclass(frozen=True)
class LiveCS2EnvConfig:
    """Configuration for the 16 Hz live `-insecure` CS2 RL environment."""

    server_url: str = "http://127.0.0.1:27099"
    # Set both to let `reset` reconnect a client the server dropped (e.g. netchan overflow).
    game_server_port: int | None = None
    client_vcon_port: int | None = None
    client_rejoin_timeout_sec: float = 60.0
    step_hz: float = 16.0
    host_timescale: float = 1.0
    max_episode_steps: int = 384
    terminate_on_ego_death: bool = True
    ego_name: str | None = None
    ego_team: str | None = None
    bot_difficulty: int = 1
    freezetime: int = 0
    round_time_min: float = 1.5
    round_restart_delay: float = 0.25
    reset_timeout_sec: float = 15.0
    mask_dead_players: bool = True
    pace_realtime: bool = True
    use_combat_scenarios: bool = False
    scenario_mode: str = "round_robin"
    scenario_names: tuple[str, ...] | None = None
    scenario_seed: int = 42
    aim_height: str = "chest"
    rewards: RewardConfig = field(default_factory=RewardConfig)
    # Friendly fire: same size as `rewards.ego_damage` / `rewards.ego_kill`, opposite sign.
    # Training shaping (`combat_damage_scale`, `combat_kill_bonus`) scales them the same way.
    ego_team_damage: float = -0.005
    ego_teamkill: float = -1.0
    # Optional training-only dense combat shaping (disabled automatically during fast eval).
    aim_shaping_coef: float = 0.0
    approach_shaping_coef: float = 0.0
    on_target_fire_bonus: float = 0.0
    blind_fire_penalty: float = 0.0
    combat_damage_scale: float = 1.0
    combat_kill_bonus: float = 0.0
    combat_death_scale: float = 1.0
    stall_timeout_penalty: float = 0.0
    shaping_gamma: float = 0.995
    # Post-reset render settle time (s) for real X11 bridges so step-0 captures the teleported view.
    reset_settle_sec: float = 0.12
    # Whole-episode game logs for the offline closed loop (`cs2rl.live.game_log`): the full snapshot
    # every step (+ an H.264 video of the frames with `game_log_video`). None = off.
    game_log_dir: str | None = None
    game_log_video: bool = True


    def __post_init__(self) -> None:
        # YAML configs give `rewards` as a plain mapping of `RewardConfig` overrides.
        if isinstance(self.rewards, Mapping):
            object.__setattr__(self, "rewards", RewardConfig(**self.rewards))


class LiveCS2Env:
    """Gym-style 16 Hz live CS2 environment pairing X11 MIT-SHM visuals with server privileged state."""

    def __init__(
        self,
        config: LiveCS2EnvConfig | None = None,
        *,
        server_client: CS2ServerBridgeClient | None = None,
        client_bridge: ClientBridge,
        norm_stats: NormStats | None = None,
        action_space: ActionSpace | None = None,
    ) -> None:
        self.cfg = config or LiveCS2EnvConfig()
        self.server = server_client or CS2ServerBridgeClient(self.cfg.server_url)
        self.bridge = client_bridge
        self.norm_stats = norm_stats
        self.action_space = action_space or ActionSpace()
        self.scenario_bank: ScenarioBank | None = (
            ScenarioBank(
                resolve_scenarios(self.cfg.scenario_names),
                mode=self.cfg.scenario_mode,
                seed=self.cfg.scenario_seed,
            )
            if self.cfg.use_combat_scenarios
            else None
        )
        self._active_scenario: CombatScenario | None = None
        self._active_max_steps = int(self.cfg.max_episode_steps)

        wall_hz = max(1e-3, float(self.cfg.step_hz) * max(0.25, float(self.cfg.host_timescale)))
        self._step_dt = 1.0 / wall_hz
        self._last_step_t: float | None = None
        self._next_step_deadline: float | None = None
        self._episode_step = 0
        self._last_tick = -1
        self._round_idx = -1
        self._ego_slot = -1
        self._ego_is_ct = True
        self._ep_reward = 0.0
        self._ep_raw_reward = 0.0
        self._ep_kills = 0
        self._ep_deaths = 0
        self.client_rejoins = 0
        self._ep_damage = 0.0
        self._ep_damage_taken = 0.0
        self._ep_team_damage = 0.0
        self._ep_teamkills = 0
        self._prev_aim_phi = 0.0
        self._prev_aim_vis = False
        self._prev_dist_phi = 0.0
        self._last_fire_pressed = False
        self._last_snapshot: LiveServerSnapshot | None = None
        self._last_vis_targets: LiveVisibilityTargets | None = None
        self.shaping_enabled = True
        self._closed = False
        self._last_cmd: dict[str, Any] | None = None
        self.game_log = (
            EpisodeLogWriter(self.cfg.game_log_dir, self.cfg.server_url, video=self.cfg.game_log_video, fps=int(round(self.cfg.step_hz)))
            if self.cfg.game_log_dir
            else None
        )

    def _build_obs(self, rgb: np.ndarray, critic_state: EncodedCriticState) -> dict[str, Any]:
        return {
            "rgb": np.ascontiguousarray(rgb, dtype=np.uint8),
            "own_team": critic_state.own_team,
            "own_mask": critic_state.own_mask,
            "opp_team": critic_state.opp_team,
            "opp_mask": critic_state.opp_mask,
            "global_state": critic_state.global_state,
            "ego_own_idx": np.int64(critic_state.ego_own_idx),
        }

    def _decode_action(
        self, action: Mapping[str, Any]
    ) -> tuple[float, float, np.ndarray, int]:
        if "delta_pitch" in action and "delta_yaw" in action:
            dp = float(action["delta_pitch"])
            dy = float(action["delta_yaw"])
        elif "pitch_bin" in action and "yaw_bin" in action:
            dp = float(self.action_space.dequantize_pitch(np.asarray(action["pitch_bin"])))
            dy = float(self.action_space.dequantize_yaw(np.asarray(action["yaw_bin"])))
        else:
            raise KeyError(
                "Action dict must provide ('pitch_bin', 'yaw_bin') or ('delta_pitch', 'delta_yaw')"
            )

        buttons = np.asarray(action["buttons"], dtype=np.float32).reshape(
            self.action_space.config.num_buttons
        )
        weapon_class = int(action.get("weapon_class", 0))
        return dp, dy, buttons, weapon_class

    @staticmethod
    def _has_human(snap: LiveServerSnapshot | None) -> bool:
        return snap is not None and any(
            (not p.is_bot) and p.team_num in (2, 3) for p in snap.players
        )

    def _rejoin_client(self) -> None:
        """Reconnect a dropped client through its vcon port and put it back on a team."""
        vcon, port = self.cfg.client_vcon_port, self.cfg.game_server_port
        if vcon is None or port is None:
            return
        logger.warning("%s has no connected client; reconnecting via vcon %d", self.cfg.server_url, vcon)
        team = 2 if (self.cfg.ego_team or "CT").strip().upper() == "T" else 3
        deadline = time.monotonic() + float(self.cfg.client_rejoin_timeout_sec)
        attempt = 0
        while time.monotonic() < deadline:
            try:
                if attempt % 6 == 0:
                    send_client_console_command(vcon, f"connect 127.0.0.1:{port}")
                send_client_console_command(vcon, f"jointeam {team}")
            except OSError as exc:
                logger.warning("vcon %d unreachable (%s); is the client process alive?", vcon, exc)
                return
            time.sleep(2.0)
            if self._has_human(self.server.get_state(drain=True)):
                self.client_rejoins += 1
                logger.warning("%s client rejoined (total rejoins: %d)", self.cfg.server_url, self.client_rejoins)
                return
            attempt += 1

    def _require_human_ego(
        self, ego: LivePlayerState | None, snap: LiveServerSnapshot
    ) -> LivePlayerState:
        """Fail loudly when the CS2 client is not in the match instead of training on a bot's stats."""
        if ego is None or ego.is_bot:
            raise RuntimeError(
                f"No connected CS2 client on {self.cfg.server_url}: the ego player is "
                f"{'missing' if ego is None else 'a bot'} ({len(snap.players)} players in the "
                "snapshot). Reconnect the client (`connect` + `jointeam`) before stepping."
            )
        return ego

    def reset(
        self,
        *,
        options: Mapping[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Trigger a fast round reset, wait for live freeze-end, and return initial observation."""
        opts = dict(options or {})
        self.bridge.release_all_inputs()

        prev_snap: LiveServerSnapshot | None = None
        try:
            prev_snap = self.server.get_state(drain=True)
        except Exception:
            prev_snap = None
        if prev_snap is not None and not self._has_human(prev_snap):
            self._rejoin_client()
        prev_round = prev_snap.round_idx if prev_snap is not None else -1

        skip_server_reset = bool(opts.get("skip_server_reset", False))
        scenario: CombatScenario | None = opts.get("scenario")
        if scenario is None and self.scenario_bank is not None and not skip_server_reset:
            scenario = self.scenario_bank.next()
        self._active_scenario = scenario
        self._active_max_steps = (
            int(scenario.max_steps) if scenario is not None else int(self.cfg.max_episode_steps)
        )

        expect_scenario = False
        if not skip_server_reset:
            if scenario is not None:
                expect_scenario = True
                reset_kw = scenario.to_reset_kwargs(
                    host_timescale=float(opts.get("host_timescale", self.cfg.host_timescale)),
                    bot_difficulty=opts.get("bot_difficulty", self.cfg.bot_difficulty),
                )
                reset_kw["full_restart"] = bool(opts.get("full_restart", False))
                self.server.reset_round(**reset_kw)
            else:
                spawns = opts.get("scenario_spawns")
                expect_scenario = bool(spawns)
                self.server.reset_round(
                    map_name=opts.get("map_name"),
                    ego_team=opts.get("ego_team", self.cfg.ego_team),
                    bot_difficulty=opts.get("bot_difficulty", self.cfg.bot_difficulty),
                    freezetime=opts.get("freezetime", self.cfg.freezetime),
                    round_time_min=opts.get("round_time_min", self.cfg.round_time_min),
                    round_restart_delay=opts.get(
                        "round_restart_delay", self.cfg.round_restart_delay
                    ),
                    host_timescale=opts.get("host_timescale", self.cfg.host_timescale),
                    full_restart=bool(opts.get("full_restart", False)),
                    slay_unused_bots=opts.get("slay_unused_bots"),
                    scenario_name=opts.get("scenario_name"),
                    scenario_spawns=spawns,
                )

        deadline = time.monotonic() + float(self.cfg.reset_timeout_sec)
        snap: LiveServerSnapshot | None = None
        saw_new_round = skip_server_reset

        while True:
            snap = self.server.get_state(drain=True)
            if snap.round_idx != prev_round or any(
                ev.get("event") in ("round_start", "round_freeze_end") for ev in snap.events
            ):
                saw_new_round = True

            ego = select_ego_player(snap, ego_name=self.cfg.ego_name)
            scenario_ok = (not expect_scenario) or bool(snap.scenario_applied)
            live_ready = (
                saw_new_round
                and scenario_ok
                and snap.round_phase == "live"
                and ego is not None
                and ego.player_alive
            )
            if live_ready:
                break
            if time.monotonic() >= deadline:
                logger.warning(
                    "LiveCS2Env.reset timed out after %.1fs (phase=%s, round=%d, scenario_applied=%s, players=%d)",
                    self.cfg.reset_timeout_sec,
                    snap.round_phase,
                    snap.round_idx,
                    snap.scenario_applied,
                    len(snap.players),
                )
                break
            time.sleep(0.03)

        assert snap is not None
        if hasattr(self.bridge, "refresh_window"):
            try:
                self.bridge.refresh_window()
            except Exception:
                pass
            if float(self.cfg.reset_settle_sec) > 0.0:
                time.sleep(float(self.cfg.reset_settle_sec))
                snap = self.server.get_state(drain=True)

        ego = self._require_human_ego(select_ego_player(snap, ego_name=self.cfg.ego_name), snap)
        self._last_snapshot = snap
        self._last_tick = int(snap.tick)
        vis_targets = project_visible_enemies(snap, ego_player=ego, aim_height=self.cfg.aim_height)
        self._last_vis_targets = vis_targets
        critic_state = encode_live_critic_state(
            snap,
            ego_player=ego,
            norm_stats=self.norm_stats,
            action_space=self.action_space,
            mask_dead_players=self.cfg.mask_dead_players,
        )
        capture_wall_ts = time.time()
        rgb = self.bridge.capture_rgb()
        server_wall_ts = time.time()

        self._episode_step = 0
        self._round_idx = snap.round_idx
        self._ego_slot = critic_state.ego_slot
        self._ego_is_ct = critic_state.ego_is_ct
        self._ep_reward = 0.0
        self._ep_raw_reward = 0.0
        self._ep_kills = 0
        self._ep_deaths = 0
        self._ep_damage = 0.0
        self._ep_damage_taken = 0.0
        self._ep_team_damage = 0.0
        self._ep_teamkills = 0
        ang0, dist0 = compute_nearest_enemy_geometry(snap, ego)
        vis_ang0 = math.hypot(
            float(vis_targets.target_delta_pitch), float(vis_targets.target_delta_yaw)
        )
        self._prev_aim_vis = bool(vis_targets.enemy_los)
        self._prev_aim_phi = (
            math.exp(-vis_ang0 / 20.0)
            if (vis_targets.enemy_los and float(vis_targets.nearest_visible_dist) <= 2000.0)
            else 0.0
        )
        self._prev_dist_phi = -max(350.0, min(2000.0, dist0))
        self._last_fire_pressed = False
        self._last_step_t = time.perf_counter()
        self._next_step_deadline = self._last_step_t + self._step_dt

        obs = self._build_obs(rgb, critic_state)
        info = {
            "tick": snap.tick,
            "tick_delta": 0,
            "capture_wall_ts": capture_wall_ts,
            "server_wall_ts": server_wall_ts,
            "capture_to_snapshot_ms": (server_wall_ts - capture_wall_ts) * 1000.0,
            "round_idx": snap.round_idx,
            "round_phase": snap.round_phase,
            "map_name": snap.map_name,
            "ego_slot": self._ego_slot,
            "ego_is_ct": self._ego_is_ct,
            "ego_alive": critic_state.ego_alive,
            "num_players": len(snap.players),
            "ct_score": snap.ct_score,
            "t_score": snap.t_score,
            "scenario_name": scenario.name if scenario is not None else snap.scenario_name,
            "snapshot": snap,
            "live_vis_targets": vis_targets,
        }
        if self.game_log is not None:
            self.game_log.begin(snapshot=snap, ego_slot=self._ego_slot, max_steps=self._active_max_steps, scenario=scenario)
            self.game_log.step(snapshot=snap, rgb=rgb, new_episode=True)
        return obs, info

    def apply_action_only(self, action: Mapping[str, Any]) -> None:
        """Inject action immediately without sleeping or capturing (used by vectorized collector)."""
        dp, dy, buttons, weapon_class = self._decode_action(action)
        self._last_fire_pressed = bool(buttons[_FIRE_BTN_IDX] >= 0.5)
        self._last_cmd = {"delta_pitch": float(dp), "delta_yaw": float(dy), "buttons": [float(b) for b in buttons],
                          "weapon_class": int(weapon_class)}  # fmt: skip
        self.bridge.apply_action(
            delta_pitch=dp,
            delta_yaw=dy,
            buttons=buttons,
            weapon_class=weapon_class,
        )

    def observe_after_action(
        self, t0: float
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Capture RGB + server state and compute rewards after pacing."""
        t_cap0 = time.perf_counter()
        capture_wall_ts = time.time()
        rgb = self.bridge.capture_rgb()
        capture_ms = (time.perf_counter() - t_cap0) * 1000.0

        t_srv0 = time.perf_counter()
        snap = self.server.get_state(drain=True)
        server_wall_ts = time.time()
        server_ms = (time.perf_counter() - t_srv0) * 1000.0
        tick_delta = int(snap.tick) - int(self._last_tick) if self._last_tick >= 0 else 0
        self._last_tick = int(snap.tick)
        capture_to_snapshot_ms = (server_wall_ts - capture_wall_ts) * 1000.0

        now = time.perf_counter()
        dt_actual = (now - self._last_step_t) if self._last_step_t is not None else (now - t0)
        self._last_step_t = now
        self._episode_step += 1

        ego = select_ego_player(
            snap,
            ego_name=self.cfg.ego_name,
            ego_slot=self._ego_slot if self._ego_slot >= 0 else None,
        )
        client_dropped = ego is None or ego.is_bot
        if client_dropped:
            # Truncates the episode below; the next `reset` reconnects or raises.
            ego = None
            logger.warning("%s lost its client mid-episode", self.cfg.server_url)
        self._last_snapshot = snap
        vis_targets = project_visible_enemies(snap, ego_player=ego, aim_height=self.cfg.aim_height)
        self._last_vis_targets = vis_targets
        critic_state = encode_live_critic_state(
            snap,
            ego_player=ego,
            norm_stats=self.norm_stats,
            action_space=self.action_space,
            mask_dead_players=self.cfg.mask_dead_players,
        )

        raw_reward, breakdown = compute_live_step_reward(
            snap.events,
            ego_slot=self._ego_slot,
            ego_is_ct=self._ego_is_ct,
            rewards_cfg=self.cfg.rewards,
            ego_team_damage=self.cfg.ego_team_damage,
            ego_teamkill=self.cfg.ego_teamkill,
        )

        round_ended = False
        round_winner = ""
        step_ego_kills = 0
        step_ego_teamkills = 0
        ego_team_num = 3 if self._ego_is_ct else 2
        for ev in snap.events:
            ev_name = str(ev.get("event", ""))
            victim_is_ego = int(ev.get("player_slot", -1)) == self._ego_slot
            by_ego = int(ev.get("attacker_slot", -1)) == self._ego_slot and not victim_is_ego
            on_teammate = int(ev.get("victim_team", 0)) == ego_team_num
            if ev_name == "player_hurt":
                dmg = float(np.clip(float(ev.get("dmg_health", 0.0)), 0.0, 100.0))
                if by_ego and on_teammate:
                    self._ep_team_damage += dmg
                elif by_ego:
                    self._ep_damage += dmg
                if victim_is_ego:
                    self._ep_damage_taken += dmg
            elif ev_name == "player_death":
                if by_ego and on_teammate:
                    self._ep_teamkills += 1
                    step_ego_teamkills += 1
                elif by_ego:
                    self._ep_kills += 1
                    step_ego_kills += 1
                if victim_is_ego:
                    self._ep_deaths += 1
            elif ev_name == "round_end":
                round_ended = True
                round_winner = str(ev.get("winner", "")).strip().upper()

        if snap.round_phase == "over" or (
            self._round_idx > 0 and snap.round_idx > self._round_idx
        ):
            round_ended = True
            if not round_winner:
                round_winner = snap.round_winner.strip().upper()

        ego_died = (
            self.cfg.terminate_on_ego_death
            and (not client_dropped)
            and (not critic_state.ego_alive)
        )
        if ego_died:
            # The `player_death` event can lag the alive flag by a step; the episode ends here.
            self._ep_deaths = max(self._ep_deaths, 1)
        terminated = bool((round_ended or ego_died) and not client_dropped)
        truncated = bool(
            (not terminated)
            and (client_dropped or self._episode_step >= self._active_max_steps)
        )

        reward = float(raw_reward)
        shaping_delta = 0.0
        ang_err, enemy_dist = compute_nearest_enemy_geometry(snap, ego)
        if self.shaping_enabled:
            # Optional offensive/defensive combat reweighting during training.
            if self.cfg.combat_damage_scale != 1.0:
                shaping_delta += (self.cfg.combat_damage_scale - 1.0) * breakdown["ego_damage"]
            if self.cfg.combat_kill_bonus != 0.0 and step_ego_kills > 0:
                shaping_delta += self.cfg.combat_kill_bonus * step_ego_kills
            # Friendly fire is reweighted exactly like enemy damage/kills, so it never pays.
            if self.cfg.combat_damage_scale != 1.0:
                shaping_delta += (self.cfg.combat_damage_scale - 1.0) * breakdown[
                    "ego_team_damage"
                ]
            if self.cfg.combat_kill_bonus != 0.0 and step_ego_teamkills > 0:
                shaping_delta -= self.cfg.combat_kill_bonus * step_ego_teamkills
            if self.cfg.combat_death_scale != 1.0:
                shaping_delta += (self.cfg.combat_death_scale - 1.0) * (
                    breakdown["ego_death"] + breakdown["ego_damage_taken"]
                )

            # Potential-based crosshair alignment strictly gated on visible enemy LOS (zero through-wall noise).
            cur_aim_vis = bool((not terminated) and vis_targets.enemy_los)
            if cur_aim_vis and float(vis_targets.nearest_visible_dist) <= 2000.0:
                vis_ang = math.hypot(
                    float(vis_targets.target_delta_pitch), float(vis_targets.target_delta_yaw)
                )
                aim_phi = math.exp(-vis_ang / 20.0)
            else:
                aim_phi = 0.0
            dist_phi = (
                self._prev_dist_phi
                if terminated
                else -max(350.0, min(2000.0, enemy_dist))
            )
            if self.cfg.aim_shaping_coef != 0.0 and cur_aim_vis and self._prev_aim_vis:
                shaping_delta += self.cfg.aim_shaping_coef * (
                    self.cfg.shaping_gamma * aim_phi - self._prev_aim_phi
                )
            if self.cfg.approach_shaping_coef != 0.0 and not terminated:
                shaping_delta += self.cfg.approach_shaping_coef * (
                    self.cfg.shaping_gamma * dist_phi - self._prev_dist_phi
                )
            self._prev_aim_phi = aim_phi
            self._prev_aim_vis = cur_aim_vis
            self._prev_dist_phi = dist_phi

            # Reward firing on-target and discourage blind wall spraying.
            if self._last_fire_pressed and critic_state.ego_alive:
                if enemy_dist <= 1800.0 and ang_err <= 10.0:
                    shaping_delta += self.cfg.on_target_fire_bonus
                elif ang_err >= 25.0:
                    shaping_delta += self.cfg.blind_fire_penalty

            # Running out the episode clock is never a win. Sized just past `round_loss`, it
            # keeps hiding until truncation from beating a lost fight.
            if truncated and not client_dropped and self.cfg.stall_timeout_penalty != 0.0:
                shaping_delta += self.cfg.stall_timeout_penalty

            reward += shaping_delta

        if terminated or truncated:
            self.bridge.release_all_inputs()

        self._ep_raw_reward += float(raw_reward)
        self._ep_reward += float(reward)
        ego_won_round = (
            (round_winner == "CT" and self._ego_is_ct)
            or (round_winner == "T" and not self._ego_is_ct)
            if round_winner in ("CT", "T")
            else None
        )

        obs = self._build_obs(rgb, critic_state)
        info = {
            "tick": snap.tick,
            "tick_delta": tick_delta,
            "capture_wall_ts": capture_wall_ts,
            "server_wall_ts": server_wall_ts,
            "capture_to_snapshot_ms": capture_to_snapshot_ms,
            "round_idx": snap.round_idx,
            "round_phase": snap.round_phase,
            "map_name": snap.map_name,
            "scenario_name": (
                self._active_scenario.name
                if self._active_scenario is not None
                else snap.scenario_name
            ),
            "ego_slot": self._ego_slot,
            "ego_is_ct": self._ego_is_ct,
            "ego_alive": critic_state.ego_alive,
            "ego_pos": (ego.pos_x, ego.pos_y, ego.pos_z) if ego is not None else (0.0, 0.0, 0.0),
            "ego_pitch": ego.pitch if ego is not None else 0.0,
            "ego_yaw": ego.yaw if ego is not None else 0.0,
            "ego_hp": ego.health if ego is not None else 0.0,
            "enemy_angle_deg": ang_err,
            "enemy_dist": enemy_dist,
            "num_players": len(snap.players),
            "events": list(snap.events),
            "reward_breakdown": breakdown,
            "shaping_reward": shaping_delta,
            "round_ended": round_ended,
            "round_winner": round_winner,
            "ego_won_round": ego_won_round,
            "client_dropped": client_dropped,
            "episode_step": self._episode_step,
            "episode_reward": self._ep_reward,
            "episode_raw_reward": self._ep_raw_reward,
            "episode_kills": self._ep_kills,
            "episode_deaths": self._ep_deaths,
            "episode_damage": self._ep_damage,
            "episode_damage_taken": self._ep_damage_taken,
            "episode_team_damage": self._ep_team_damage,
            "episode_teamkills": self._ep_teamkills,
            # View flags for the returned observation (teammates: frustum only, no occlusion test).
            "enemy_in_view": bool(vis_targets.enemy_los),
            "teammate_in_view": bool(
                project_visible_enemies(
                    snap, ego_player=ego, require_spotted=False, teammates=True
                ).enemy_los
            ),
            "step_ms": dt_actual * 1000.0,
            "effective_hz": 1.0 / max(1e-6, dt_actual),
            "capture_ms": capture_ms,
            "server_ms": server_ms,
            "snapshot": snap,
            "live_vis_targets": vis_targets,
        }
        if self.game_log is not None:
            self.game_log.step(snapshot=snap, rgb=rgb, new_episode=False, cmd=self._last_cmd)
            if terminated or truncated:
                self.game_log.end({k: info[k] for k in ("round_winner", "ego_won_round", "client_dropped", "episode_kills",
                                                        "episode_deaths", "episode_damage", "episode_step")})  # fmt: skip
        return obs, float(reward), terminated, truncated, info

    def step(
        self, action: Mapping[str, Any]
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Inject action, pace to target Hz, grab next RGB frame + privileged state + step reward."""
        t0 = time.perf_counter()
        self.apply_action_only(action)

        if self.cfg.pace_realtime and self._next_step_deadline is not None:
            rem = self._next_step_deadline - time.perf_counter()
            if rem > 0.0005:
                time.sleep(rem)
            self._next_step_deadline = max(
                self._next_step_deadline + self._step_dt,
                time.perf_counter(),
            )

        return self.observe_after_action(t0)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            if self.game_log is not None:
                self.game_log.end({"aborted": "env closed"})
            self.bridge.close()
