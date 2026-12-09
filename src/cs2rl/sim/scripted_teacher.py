"""Scripted teacher for the fast simulator: walk the nav graph to the enemy, then stand and shoot.

Used to warm-start learned teachers. It is privileged in one way only: with no enemy in
line of sight it walks toward the nearest enemy's true position along the walk graph. With
an enemy in line of sight it uses what a player sees: it stops, turns toward the enemy's
chest with a capped proportional turn, and fires when the turn leaves it on target.

Every decision is a function of the current state (no private counters), so a student that
sees the same state can reproduce it.

Version 2 (`ScriptedTeacherConfig(version=2)`) changes how the view moves, to the shape of
human play (most steps no turn, a tail of large ones), and what it aims at:

- Walking: the view rests on the path's look point (`Navigator.route`: the next corner, or
  the enemy's position once the whole path is in sight) and moves only when it is more than
  `walk_deadband_deg` off, by a share of the error that grows to all of it at
  `walk_full_deg`, capped at `walk_turn_cap`. The feet
  go to the walk point with whichever of the eight key directions is nearest (the next
  nearest while it is barely moving, which frees it from door frames), so walking no longer
  needs the view to follow each path node.
- Aiming: the turn is `aim_gain` of the error up to `flick_yaw_step` / `flick_pitch_step`, so
  a large error is closed in one or two large steps and small ones by small corrections.
- It fires only once it has all but stopped (`fire_max_speed`) and not on the step of a
  turn larger than `fire_max_turn_deg`, and it allows for the aim punch (`recoil_comp`).
  The punch is in the sim state but not in a live snapshot, where it reads as zero.
- It aims at the first part of the enemy in its clear sight (head, chest, knees, then the
  body's edge) instead of always at `aim_height`, which can be behind cover.
- Every turn is an exact action-space bin (walking rounds toward zero so it cannot
  overshoot), and the fire rule tests the error left after that exact turn.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cs2rl.models.action_space import ActionSpace
from cs2rl.sim.env import PF, FastSimVecEnv

FORWARD, BACK, LEFT, RIGHT, FIRE = 0, 1, 2, 3, 7
_SPACE = ActionSpace()
_YAW_STEPS = np.asarray(_SPACE.yaw_centers, dtype=np.float64)
_PITCH_STEPS = np.asarray(_SPACE.pitch_centers, dtype=np.float64)


def _snap(x: np.ndarray, centers: np.ndarray, *, toward_zero: bool) -> np.ndarray:
    """`x` moved to an action-space bin centre: the nearest, or the nearest not beyond it."""
    mags = centers[centers >= 0.0]
    mag = np.minimum(np.abs(x), mags[-1])
    hi = np.clip(np.searchsorted(mags, mag, side="right"), 1, len(mags) - 1)
    lo = hi - 1
    take_hi = (mags[hi] <= mag) if toward_zero else (mags[hi] - mag < mag - mags[lo])
    return np.sign(x) * np.where(take_hi, mags[hi], mags[lo])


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
    version: int = 1  # 2 = human-shaped view movement (module docstring); needs a look point
    aim_first: int = 0  # body point to aim at when it shows: 0 head, 1 chest, 2 knees
    fire_max_speed: float = 30.0  # units/s; hold fire while moving faster (version 2)
    fire_max_turn_deg: float = 8.0  # no shot on the step of a larger turn: flick, then fire (version 2)
    recoil_comp: float = 1.0  # share of the aim punch the aim allows for (version 2)
    walk_deadband_deg: float = 4.0
    walk_full_deg: float = 25.0
    walk_turn_cap: float = 45.0
    walk_obstructed_speed: float = 100.0  # units/s
    flick_yaw_step: float = 45.0
    flick_pitch_step: float = 30.0


def scripted_action(env: FastSimVecEnv, cfg: ScriptedTeacherConfig | None = None) -> dict[str, np.ndarray]:
    """Ego actions `[B]` (continuous view deltas, 12 buttons) for the env's current state."""
    cfg = cfg or ScriptedTeacherConfig()
    waypoint = np.zeros((env.num_envs, 3), dtype=np.float32)
    look = aim = None
    if cfg.version >= 2:
        look = np.zeros((env.num_envs, 3), dtype=np.float32)
        aim = np.zeros((env.num_envs, env.max_players, 3), dtype=np.float32)
        env.core.ego_routes(waypoint, look)
        env.core.ego_aim_points(aim, cfg.aim_first)
    else:
        env.core.ego_waypoints(waypoint)
    return scripted_action_arrays(env.players, env.players[:, 0, PF["los_mask"]].astype(np.int64), waypoint, cfg, look, aim)


def scripted_action_arrays(
    players: np.ndarray,
    los_bits: np.ndarray,
    waypoint: np.ndarray,
    cfg: ScriptedTeacherConfig | None = None,
    look: np.ndarray | None = None,
    aim: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """The scripted action from raw arrays (sim state or a live snapshot through the bridge).

    `players` is `[B, P, PLAYER_FEATS]` with the ego in slot 0, `los_bits[b]` the ego's
    line-of-sight mask over slots, `waypoint` `[B, 3]` the point to walk toward when no
    enemy is in sight, `look` `[B, 3]` the point to rest the view on meanwhile and `aim`
    `[B, P, 3]` the point of each enemy the ego can see (`ego_aim_points`; both version 2).
    """
    cfg = cfg or ScriptedTeacherConfig()
    v2 = cfg.version >= 2
    if v2 and (look is None or aim is None):
        raise ValueError("scripted teacher version 2 needs look and aim points")
    b, p = players.shape[0], players.shape[1]
    me = players[:, 0]
    alive = players[:, :, PF["alive"]] > 0
    enemy = alive & (players[:, :, PF["team"]] != me[:, None, PF["team"]]) & (players[:, :, PF["active"]] > 0)
    visible = enemy & (((los_bits[:, None] >> np.arange(p)[None, :]) & 1) > 0)

    eye = me[:, PF["pos"] : PF["pos"] + 3] + np.stack([np.zeros(b), np.zeros(b), 64.0 - 18.0 * me[:, PF["duck"]]], axis=1)
    target = players[:, :, PF["pos"] : PF["pos"] + 3].copy()
    target[:, :, 2] += cfg.aim_height - 12.0 * players[:, :, PF["duck"]]
    if v2:  # shoot the part that shows: the head can be behind cover while a shoulder is not
        target = np.where(np.isfinite(aim), aim, target)
    to = target - eye[:, None, :]
    dist = np.linalg.norm(to, axis=2)
    dist_vis = np.where(visible, dist, np.inf)
    j = dist_vis.argmin(axis=1)
    has_target = np.isfinite(dist_vis[np.arange(b), j])
    t = to[np.arange(b), j]
    err_yaw = (np.degrees(np.arctan2(t[:, 1], t[:, 0])) - me[:, PF["yaw"]] + 180.0) % 360.0 - 180.0
    err_pitch = -np.degrees(np.arctan2(t[:, 2], np.hypot(t[:, 0], t[:, 1]))) - me[:, PF["pitch"]]
    if v2:
        # Bullets leave along the view plus the aim punch, so that sum is what has to be on target.
        err_yaw = err_yaw - cfg.recoil_comp * me[:, PF["punch_yaw"]]
        err_pitch = err_pitch - cfg.recoil_comp * me[:, PF["punch_pitch"]]
        aim_dy = _snap(np.clip(cfg.aim_gain * err_yaw, -cfg.flick_yaw_step, cfg.flick_yaw_step), _YAW_STEPS, toward_zero=False)
        aim_dp = _snap(np.clip(cfg.aim_gain * err_pitch, -cfg.flick_pitch_step, cfg.flick_pitch_step), _PITCH_STEPS, toward_zero=False)
    else:
        aim_dy = np.clip(cfg.aim_gain * err_yaw, -cfg.max_yaw_step, cfg.max_yaw_step)
        aim_dp = np.clip(cfg.aim_gain * err_pitch, -cfg.max_pitch_step, cfg.max_pitch_step)
    on_target = np.hypot(err_yaw - aim_dy, err_pitch - aim_dp) <= cfg.fire_within_deg
    fire = has_target & on_target & (me[:, PF["reloading"]] == 0)
    if v2:
        speed = np.hypot(me[:, PF["vel"]], me[:, PF["vel"] + 1])
        fire &= speed <= cfg.fire_max_speed
        fire &= np.hypot(err_yaw, err_pitch) <= cfg.fire_max_turn_deg
        # Same test against the body itself (nearer of head and chest, no punch): a shot at
        # a knee or a shoulder showing past cover must not read as fire far off the enemy.
        feet = players[np.arange(b), j, PF["pos"] : PF["pos"] + 3] - eye
        flat = np.hypot(feet[:, 0], feet[:, 1])
        off_yaw = (np.degrees(np.arctan2(feet[:, 1], feet[:, 0])) - me[:, PF["yaw"]] + 180.0) % 360.0 - 180.0
        off = np.minimum(*(np.hypot(off_yaw, -np.degrees(np.arctan2(feet[:, 2] + h, flat)) - me[:, PF["pitch"]]) for h in (61.0, 46.0)))
        fire &= off <= cfg.fire_max_turn_deg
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
    if v2:
        v = look - me[:, PF["pos"] : PF["pos"] + 3]
        flat = np.hypot(v[:, 0], v[:, 1])
        far = flat > 48.0  # nearer than this the bearing swings with every step
        look_yaw = (np.degrees(np.arctan2(v[:, 1], v[:, 0])) - me[:, PF["yaw"]] + 180.0) % 360.0 - 180.0
        # Both ends at standing eye height, so level ground asks for a level view.
        look_pitch = -np.degrees(np.arctan2(v[:, 2] + 18.0 * me[:, PF["duck"]], np.maximum(flat, 1.0))) - me[:, PF["pitch"]]

        def rest(err: np.ndarray, steps: np.ndarray) -> np.ndarray:
            # Share of the error closed this step: none inside the deadband, all of it from
            # `walk_full_deg` up, so drift gets small corrections and a corner one large turn.
            share = np.clip((np.abs(err) - cfg.walk_deadband_deg) / (cfg.walk_full_deg - cfg.walk_deadband_deg), 0.0, 1.0)
            turn = np.clip(share * err, -cfg.walk_turn_cap, cfg.walk_turn_cap)
            return np.where(far, _snap(turn, steps, toward_zero=True), 0.0)

        walk_dy, walk_dp = rest(look_yaw, _YAW_STEPS), rest(look_pitch, _PITCH_STEPS)
        # Feet: of the eight key directions, the one nearest the walk point's bearing from the
        # view after this turn. A key direction can be 22.5 degrees off, enough to wedge on a
        # door frame, so while the ego is barely moving it takes the next one on the far side.
        rel = (walk_err - walk_dy) / 45.0
        near = np.round(rel)
        other = np.where(rel >= near, near + 1.0, near - 1.0)
        held = np.hypot(me[:, PF["vel"]], me[:, PF["vel"] + 1]) < cfg.walk_obstructed_speed
        key = np.radians(45.0 * np.where(held, other, near))
        buttons[:, FORWARD] = moving & (np.cos(key) > 0.38)
        buttons[:, BACK] = moving & (np.cos(key) < -0.38)
        buttons[:, LEFT] = moving & (np.sin(key) > 0.38)
        buttons[:, RIGHT] = moving & (np.sin(key) < -0.38)
    else:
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
