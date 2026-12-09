"""Scripted teacher for the fast simulator: walk the nav graph to the enemy, then stand and shoot.

Used to warm-start learned teachers. It is privileged in one way only: with no enemy in
line of sight it walks toward the nearest enemy's true position along the walk graph. With
an enemy in line of sight it uses what a player sees: it stops, turns toward the enemy's
chest with a capped proportional turn, and fires when the turn leaves it on target.

Every decision is a function of the current state (no private counters), so a student that
sees the same state can reproduce it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cs2rl.models.action_space import ActionSpace
from cs2rl.sim.env import PF, FastSimVecEnv

FORWARD, FIRE = 0, 7


@dataclass(frozen=True)
class ScriptedTeacherConfig:
    aim_gain: float = 0.85  # fraction of the aim error closed per step (as the live scripted teacher)
    max_yaw_step: float = 12.0  # degrees per step while aiming
    max_pitch_step: float = 6.0
    fire_within_deg: float = 1.5  # fire when the remaining error after this step's turn is inside this
    walk_turn_step: float = 30.0  # degrees per step while walking to a waypoint
    walk_facing_deg: float = 45.0  # hold forward only when facing the waypoint within this
    aim_height: float = 46.0  # chest, above the enemy's feet
    # Burst control from the magazine, which the student also sees: fire `burst` rounds, then
    # hold fire until the view has settled (see `act`). 0 = fire whenever on target.
    burst: int = 0


def scripted_action(env: FastSimVecEnv, cfg: ScriptedTeacherConfig | None = None) -> dict[str, np.ndarray]:
    """Ego actions `[B]` (continuous view deltas, 12 buttons) for the env's current state."""
    waypoint = np.zeros((env.num_envs, 3), dtype=np.float32)
    env.core.ego_waypoints(waypoint)
    return scripted_action_arrays(env.players, env.players[:, 0, PF["los_mask"]].astype(np.int64), waypoint, cfg)


def scripted_action_arrays(
    players: np.ndarray, los_bits: np.ndarray, waypoint: np.ndarray, cfg: ScriptedTeacherConfig | None = None
) -> dict[str, np.ndarray]:
    """The scripted action from raw arrays (sim state or a live snapshot through the bridge).

    `players` is `[B, P, PLAYER_FEATS]` with the ego in slot 0, `los_bits[b]` the ego's
    line-of-sight mask over slots, `waypoint` `[B, 3]` the point to walk toward when no
    enemy is in sight.
    """
    cfg = cfg or ScriptedTeacherConfig()
    b, p = players.shape[0], players.shape[1]
    me = players[:, 0]
    alive = players[:, :, PF["alive"]] > 0
    enemy = alive & (players[:, :, PF["team"]] != me[:, None, PF["team"]]) & (players[:, :, PF["active"]] > 0)
    visible = enemy & (((los_bits[:, None] >> np.arange(p)[None, :]) & 1) > 0)

    eye = me[:, PF["pos"] : PF["pos"] + 3] + np.stack([np.zeros(b), np.zeros(b), 64.0 - 18.0 * me[:, PF["duck"]]], axis=1)
    target = players[:, :, PF["pos"] : PF["pos"] + 3].copy()
    target[:, :, 2] += cfg.aim_height - 12.0 * players[:, :, PF["duck"]]
    to = target - eye[:, None, :]
    dist = np.linalg.norm(to, axis=2)
    dist_vis = np.where(visible, dist, np.inf)
    j = dist_vis.argmin(axis=1)
    has_target = np.isfinite(dist_vis[np.arange(b), j])
    t = to[np.arange(b), j]
    err_yaw = (np.degrees(np.arctan2(t[:, 1], t[:, 0])) - me[:, PF["yaw"]] + 180.0) % 360.0 - 180.0
    err_pitch = -np.degrees(np.arctan2(t[:, 2], np.hypot(t[:, 0], t[:, 1]))) - me[:, PF["pitch"]]
    aim_dy = np.clip(cfg.aim_gain * err_yaw, -cfg.max_yaw_step, cfg.max_yaw_step)
    aim_dp = np.clip(cfg.aim_gain * err_pitch, -cfg.max_pitch_step, cfg.max_pitch_step)
    on_target = np.hypot(err_yaw - aim_dy, err_pitch - aim_dp) <= cfg.fire_within_deg
    fire = has_target & on_target & (me[:, PF["reloading"]] == 0)
    if cfg.burst > 0:
        shots_in_mag = 30 - me[:, PF["clip"]]
        fire &= (shots_in_mag % (cfg.burst + 2)) < cfg.burst

    w = waypoint - me[:, PF["pos"] : PF["pos"] + 3]
    walk_err = (np.degrees(np.arctan2(w[:, 1], w[:, 0])) - me[:, PF["yaw"]] + 180.0) % 360.0 - 180.0
    walk_dy = np.clip(walk_err, -cfg.walk_turn_step, cfg.walk_turn_step)
    walk_dp = np.clip(-me[:, PF["pitch"]], -cfg.max_pitch_step, cfg.max_pitch_step)
    moving = ~has_target & (np.hypot(w[:, 0], w[:, 1]) > 8.0)

    buttons = np.zeros((b, 12), dtype=np.float32)
    buttons[:, FIRE] = fire
    buttons[:, FORWARD] = moving & (np.abs(walk_err - walk_dy) <= cfg.walk_facing_deg)
    dead = me[:, PF["alive"]] == 0
    buttons[dead] = 0.0
    return {
        "delta_yaw": np.where(dead, 0.0, np.where(has_target, aim_dy, walk_dy)).astype(np.float32),
        "delta_pitch": np.where(dead, 0.0, np.where(has_target, aim_dp, walk_dp)).astype(np.float32),
        "buttons": buttons,
    }


def scripted_labels(env: FastSimVecEnv, space: ActionSpace, cfg: ScriptedTeacherConfig | None = None) -> dict[str, np.ndarray]:
    """The scripted action as policy targets: pitch/yaw bins and the 12 buttons."""
    act = scripted_action(env, cfg)
    return {
        "pitch_bin": space.quantize_pitch(act["delta_pitch"]),
        "yaw_bin": space.quantize_yaw(act["delta_yaw"]),
        "buttons": act["buttons"],
        **act,
    }
