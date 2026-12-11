"""Scripted teacher for the fast simulator: walk the nav graph to the enemy, then stand and shoot.

Used to warm-start learned teachers. It is privileged in one way only: with no enemy in
line of sight it walks toward the nearest enemy's true position along the walk graph. With
an enemy in line of sight it uses what a player sees: it stops, turns toward the enemy's
chest with a capped proportional turn, and fires when the turn leaves it on target.

Every decision is a function of the current state (no private counters), so a student that
sees the same state can reproduce it.

Version 2 (`ScriptedTeacherConfig(version=2)`) changes how the view moves, to the shape of
human play (most steps no turn, a tail of large ones), and what it aims at:

- Walking: the view rests on the path's look point (`Navigator.route`: the next corner;
  always a node of the path, never the enemy itself) and moves only when it is more than
  `walk_deadband_deg` off, by a share of the error that grows to all of it at
  `walk_full_deg`, capped at `walk_turn_cap`. The feet
  go to the walk point with whichever of the eight key directions is nearest, so walking no
  longer needs the view to follow each path node. While it is barely moving it takes the
  next key direction over, which frees it from door frames.
- Aiming: the turn is `aim_gain` of the error up to `flick_yaw_step` / `flick_pitch_step`, so
  a large error is closed in one or two large steps and small ones by small corrections.
- It fires only once it has all but stopped (`fire_max_speed`) and not on the step of a
  turn larger than `fire_max_turn_deg`.
- An enemy is in sight only inside the rendered field of view (`enemies_in_view`), not
  anywhere it has a clear line to. An enemy behind it is walked toward like a hidden one.

What is left that a student cannot infer: with no enemy in view it walks toward the nearest
enemy's true position, and its view follows that direction of travel.

Version 3 is version 2 without that: it walks to its legal goal (the simulator's
`legal_goal`): the most recent place its team saw, or it heard, a living enemy, unless it
has already walked there and found nobody; else the scenario's enemy spawn points and then
a fixed list of map points (A site, B site, mid, CT spawn, T spawn), moving on each time one
is reached. Everything it does follows from what a player knows.

Version 5 is version 4 that counter-strafes in a fight: while faster than the fire gate it
presses the keys opposite to its horizontal velocity, so it is under the gate in 2 steps
instead of 4. The sim's braking matches 28 live counter-strafe reversals (same step under the
gate in 93%). Only when movement is left to the script: a side-step a policy chose is kept.

Version 4 is version 3 firing as soon as it is slow enough to be accurate (73 u/s) instead
of almost stopped (30 u/s). A learned agent found the earlier shot; the looser gate takes
the script from 50% to 62% against version 2 with both seats averaged.
- It aims at the first part of the enemy in its clear sight (head, chest, knees, then the
  body's edge) instead of always at `aim_height`, which can be behind cover.
- Every turn is an exact action-space bin (walking rounds toward zero so it cannot
  overshoot), and the fire rule tests the error left after that exact turn.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cs2rl.models.action_space import ActionSpace
from cs2rl.sim.env import GF, PF, FastSimVecEnv

FORWARD, BACK, LEFT, RIGHT, FIRE, USE = 0, 1, 2, 3, 7, 11
# Movement options a policy can choose in place of the script's own (`options["move"]`):
# the script's movement, stand still, side-step left or right of the view, back off along the path.
MOVE_SCRIPT, MOVE_STOP, MOVE_LEFT, MOVE_RIGHT, MOVE_BACK = range(5)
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
    # Version 4: the game adds no movement inaccuracy below 34% of the weapon's top speed (73 u/s
    # for the AK-47, 76.5 for the M4A4), so there is nothing to gain from waiting longer.
    fire_max_speed_v4: float = 73.0
    # In a fight, while faster than the fire gate, press the keys opposite to the horizontal
    # velocity to stop in about 2 steps instead of 4 (counter-strafing). On from version 5;
    # this flag turns it on for earlier versions (experiments).
    counter_strafe: bool = False
    counter_strafe_min_speed: float = 40.0
    fire_max_turn_deg: float = 8.0  # no shot on the step of a larger turn: flick, then fire (version 2)
    # Half the rendered field of view (live: 106.26 x 73.74 degrees). Version 2 treats an enemy
    # as in sight only inside it.
    fov_half_yaw: float = 53.13
    fov_half_pitch: float = 36.87
    walk_deadband_deg: float = 4.0
    walk_full_deg: float = 25.0
    walk_turn_cap: float = 45.0
    walk_obstructed_speed: float = 100.0  # units/s
    walk_pitch_cap: float = 15.0  # degrees up or down the view rests at while walking
    flick_yaw_step: float = 45.0
    flick_pitch_step: float = 30.0


def _inside_view(to: np.ndarray, me: np.ndarray, cfg: ScriptedTeacherConfig) -> np.ndarray:
    """`[B, P]`: is the point at offset `to[b, j]` from the ego's eye inside its field of view."""
    yaw = (np.degrees(np.arctan2(to[:, :, 1], to[:, :, 0])) - me[:, None, PF["yaw"]] + 180.0) % 360.0 - 180.0
    pitch = -np.degrees(np.arctan2(to[:, :, 2], np.hypot(to[:, :, 0], to[:, :, 1]))) - me[:, None, PF["pitch"]]
    return (np.abs(yaw) <= cfg.fov_half_yaw) & (np.abs(pitch) <= cfg.fov_half_pitch)


def enemies_in_view(players: np.ndarray, los_bits: np.ndarray, cfg: ScriptedTeacherConfig | None = None) -> np.ndarray:
    """`[B, P]`: living enemies the ego has a clear line to and that are inside its field of view.

    The chest stands for the body here. This is "an enemy in sight" for the checks and for
    the hybrid labeller's switch.
    """
    cfg = cfg or ScriptedTeacherConfig(version=2)
    b, p = players.shape[0], players.shape[1]
    me = players[:, 0]
    enemy = (players[:, :, PF["alive"]] > 0) & (players[:, :, PF["active"]] > 0) & (players[:, :, PF["team"]] != me[:, None, PF["team"]])
    eye = me[:, PF["pos"] : PF["pos"] + 3] + np.stack([np.zeros(b), np.zeros(b), 64.0 - 18.0 * me[:, PF["duck"]]], axis=1)
    chest = players[:, :, PF["pos"] : PF["pos"] + 3] + [0.0, 0.0, 46.0]
    clear = ((np.asarray(los_bits, dtype=np.int64)[:, None] >> np.arange(p)[None, :]) & 1) > 0
    return enemy & clear & _inside_view(chest - eye[:, None, :], me, cfg) & (me[:, None, PF["alive"]] > 0)


def scripted_action(
    env: FastSimVecEnv, cfg: ScriptedTeacherConfig | None = None, options: dict[str, np.ndarray] | None = None
) -> dict[str, np.ndarray]:
    """Ego actions `[B]` (continuous view deltas, 12 buttons) for the env's current state."""
    cfg = cfg or ScriptedTeacherConfig()
    waypoint = np.zeros((env.num_envs, 3), dtype=np.float32)
    look = aim = None
    if cfg.version >= 2:
        look = np.zeros((env.num_envs, 3), dtype=np.float32)
        aim = np.zeros((env.num_envs, env.max_players, 3), dtype=np.float32)
        env.core.ego_routes(waypoint, look, legal=cfg.version >= 3)
        env.core.ego_aim_points(aim, cfg.aim_first)
    else:
        env.core.ego_waypoints(waypoint)
    los = env.players[:, 0, PF["los_mask"]].astype(np.int64)
    act = scripted_action_arrays(env.players, los, waypoint, cfg, look, aim, options)
    return _bomb_use(env, 0, env.players, los, act, options)


def _bomb_use(env: FastSimVecEnv, slot: int, players: np.ndarray, los: np.ndarray, act: dict, options: dict | None) -> dict:
    """With the bomb rules on: a player that can plant or defuse right now, with no enemy in its
    own view and movement left to the script (or stopped), stands still and holds `use`. Same
    rule as the Rust executor (`BatchEnv::scripted_actions`)."""
    ready = np.zeros(env.num_envs, dtype=np.uint8)
    env.core.slot_bomb_ready(ready, slot)
    if not ready.any():
        return act
    move = np.asarray(options["move"]) if options is not None and "move" in options else np.zeros(env.num_envs, dtype=np.int64)
    use = (ready > 0) & (move <= MOVE_STOP) & ~enemies_in_view(players, los).any(axis=1)
    act["buttons"][use, :4] = 0.0
    act["buttons"][use, FIRE] = 0.0
    act["buttons"][use, USE] = 1.0
    return act


def scripted_action_arrays(
    players: np.ndarray,
    los_bits: np.ndarray,
    waypoint: np.ndarray,
    cfg: ScriptedTeacherConfig | None = None,
    look: np.ndarray | None = None,
    aim: np.ndarray | None = None,
    options: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """The scripted action from raw arrays (sim state or a live snapshot through the bridge).

    `players` is `[B, P, PLAYER_FEATS]` with the ego in slot 0, `los_bits[b]` the ego's
    line-of-sight mask over slots, `waypoint` `[B, 3]` the point to walk toward when no
    enemy is in sight, `look` `[B, 3]` the point to rest the view on meanwhile and `aim`
    `[B, P, 3]` the point of each enemy the ego can see (`ego_aim_points`; both version 2).

    `options` (version 2 on) replaces three of the script's own decisions with choices made
    elsewhere, per env: `move` (`MOVE_*`), `hold_fire` (bool: never fire this step) and
    `target_rank` (0 = the nearest enemy in view, 1 = the second nearest when there is one).
    Aim, the fire rule and its gates, and the key presses stay the script's.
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
    if v2:
        visible &= _inside_view(to, me, cfg)
    dist = np.linalg.norm(to, axis=2)
    dist_vis = np.where(visible, dist, np.inf)
    j = dist_vis.argmin(axis=1)
    if options is not None and "target_rank" in options:
        ranked = np.argsort(dist_vis, axis=1)[np.arange(b), np.clip(options["target_rank"], 0, p - 1)]
        j = np.where(np.isfinite(dist_vis[np.arange(b), ranked]), ranked, j)  # only among enemies in view
    has_target = np.isfinite(dist_vis[np.arange(b), j])
    t = to[np.arange(b), j]
    err_yaw = (np.degrees(np.arctan2(t[:, 1], t[:, 0])) - me[:, PF["yaw"]] + 180.0) % 360.0 - 180.0
    err_pitch = -np.degrees(np.arctan2(t[:, 2], np.hypot(t[:, 0], t[:, 1]))) - me[:, PF["pitch"]]
    if v2:
        aim_dy = _snap(np.clip(cfg.aim_gain * err_yaw, -cfg.flick_yaw_step, cfg.flick_yaw_step), _YAW_STEPS, toward_zero=False)
        aim_dp = _snap(np.clip(cfg.aim_gain * err_pitch, -cfg.flick_pitch_step, cfg.flick_pitch_step), _PITCH_STEPS, toward_zero=False)
    else:
        aim_dy = np.clip(cfg.aim_gain * err_yaw, -cfg.max_yaw_step, cfg.max_yaw_step)
        aim_dp = np.clip(cfg.aim_gain * err_pitch, -cfg.max_pitch_step, cfg.max_pitch_step)
    on_target = np.hypot(err_yaw - aim_dy, err_pitch - aim_dp) <= cfg.fire_within_deg
    fire = has_target & on_target & (me[:, PF["reloading"]] == 0)
    if v2:
        speed = np.hypot(me[:, PF["vel"]], me[:, PF["vel"] + 1])
        fire &= speed <= (cfg.fire_max_speed_v4 if cfg.version >= 4 else cfg.fire_max_speed)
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
        # Capped: staring down a drop or up a stair would put level enemies outside the view.
        look_pitch = -np.degrees(np.arctan2(v[:, 2] + 18.0 * me[:, PF["duck"]], np.maximum(flat, 1.0)))
        look_pitch = np.clip(look_pitch, -cfg.walk_pitch_cap, cfg.walk_pitch_cap) - me[:, PF["pitch"]]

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
    if options is not None:
        if not v2:
            raise ValueError("options need scripted teacher version 2 or later")
        move = np.asarray(options.get("move", np.zeros(b, dtype=np.int64)))
        chosen = move != MOVE_SCRIPT
        buttons[chosen, :4] = 0.0
        buttons[move == MOVE_LEFT, LEFT] = 1.0
        buttons[move == MOVE_RIGHT, RIGHT] = 1.0
        # Back off: straight back in a fight, else the key direction away from the walk point.
        away = np.radians(45.0 * np.round((walk_err - walk_dy + 180.0) / 45.0))
        back = move == MOVE_BACK
        buttons[back & has_target, BACK] = 1.0
        for key, on in ((FORWARD, np.cos(away) > 0.38), (BACK, np.cos(away) < -0.38), (LEFT, np.sin(away) > 0.38), (RIGHT, np.sin(away) < -0.38)):
            buttons[back & ~has_target & on, key] = 1.0
        buttons[np.asarray(options.get("hold_fire", np.zeros(b, dtype=bool))), FIRE] = 0.0
    if v2 and (cfg.counter_strafe or cfg.version >= 5):
        yaw = np.radians(me[:, PF["yaw"]])
        vx, vy = me[:, PF["vel"]], me[:, PF["vel"] + 1]
        fwd, left = vx * np.cos(yaw) + vy * np.sin(yaw), -vx * np.sin(yaw) + vy * np.cos(yaw)
        gate = cfg.fire_max_speed_v4 if cfg.version >= 4 else cfg.fire_max_speed
        braking = has_target & (np.hypot(vx, vy) > gate)
        if options is not None and "move" in options:  # a movement option the policy chose stays in force
            braking &= np.asarray(options["move"]) == MOVE_SCRIPT
        m = cfg.counter_strafe_min_speed
        buttons[braking, :4] = 0.0
        buttons[braking & (fwd > m), BACK] = 1.0
        buttons[braking & (fwd < -m), FORWARD] = 1.0
        buttons[braking & (left > m), RIGHT] = 1.0
        buttons[braking & (left < -m), LEFT] = 1.0
    dead = me[:, PF["alive"]] == 0
    buttons[dead] = 0.0
    return {
        "has_target": has_target & ~dead,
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


class HybridSwitch:
    """Which labeller acts, per env: the learned teacher in a fight, the scripted one otherwise.

    A fight is any step with an enemy in view (`enemies_in_view`) and the `hold_steps` steps
    after the last such step (16 = one second), so the learned teacher also handles an enemy
    that ducks behind cover. Everything else, which is walking, goes to the scripted teacher:
    a learned teacher has no path in its observation and can take to spinning on the spot.
    """

    def __init__(self, num_envs: int, hold_steps: int = 16) -> None:
        self.hold_steps = int(hold_steps)
        self._since = np.full(num_envs, self.hold_steps + 1, dtype=np.int64)

    def update(self, in_view: np.ndarray, new_episode: np.ndarray, idx: np.ndarray | None = None) -> np.ndarray:
        """Advance envs `idx` (default all) one step; returns True where the learned teacher acts."""
        idx = np.arange(len(self._since)) if idx is None else np.asarray(idx)
        since = np.where(new_episode, self.hold_steps + 1, self._since[idx] + 1)
        since = np.where(in_view, 0, np.minimum(since, self.hold_steps + 1))
        self._since[idx] = since
        return since <= self.hold_steps


def hybrid_labels(
    env: FastSimVecEnv, space: ActionSpace, learned: dict[str, np.ndarray], switch: HybridSwitch, cfg: ScriptedTeacherConfig | None = None
) -> dict[str, np.ndarray]:
    """The hybrid labeller's action in the sim: `learned` (`pitch_bin`, `yaw_bin`, 12 `buttons`) where `switch` says so, scripted version 2 elsewhere."""
    cfg = cfg or ScriptedTeacherConfig(aim_height=61.0, version=2)
    ref = scripted_labels(env, space, cfg)
    in_view = enemies_in_view(env.players, env.players[:, 0, PF["los_mask"]], cfg).any(axis=1)
    use = switch.update(in_view, env.globals[:, GF["step"]] == 0)
    return {
        "pitch_bin": np.where(use, learned["pitch_bin"], ref["pitch_bin"]),
        "yaw_bin": np.where(use, learned["yaw_bin"], ref["yaw_bin"]),
        "buttons": np.where(use[:, None], learned["buttons"], ref["buttons"]).astype(np.float32),
        "learned": use,
    }


def scripted_action_for_slot(
    env: FastSimVecEnv, slot: int, cfg: ScriptedTeacherConfig | None = None, options: dict[str, np.ndarray] | None = None
) -> dict[str, np.ndarray]:
    """The scripted teacher's action for the player in `slot`, as if it were the ego (an opponent or a teammate driven by the script)."""
    cfg = cfg or ScriptedTeacherConfig(aim_height=61.0, version=2)
    n, p = env.num_envs, env.max_players
    order = [slot] + [j for j in range(p) if j != slot]
    players = env.players[:, order]
    old = env.players[:, slot, PF["los_mask"]].astype(np.int64)
    los = np.zeros(n, dtype=np.int64)
    for k, j in enumerate(order):
        los |= ((old >> j) & 1) << k
    walk = np.zeros((n, 3), dtype=np.float32)
    look = np.zeros((n, 3), dtype=np.float32)
    env.core.ego_routes(walk, look, slot=slot, legal=cfg.version >= 3)
    aim = None
    if cfg.version >= 2:
        aim = np.zeros((n, p, 3), dtype=np.float32)
        env.core.ego_aim_points(aim, cfg.aim_first, slot)
        aim = aim[:, order]
    return _bomb_use(env, slot, players, los, scripted_action_arrays(players, los, walk, cfg, look, aim, options), options)


# The configurations the Rust executor (`SimCore.scripted_actions`, rust/cs2sim_core/src/script.rs)
# implements: the ones training rollouts use. `scripted_action_arrays` stays the reference.
RUST_VERSIONS = {ScriptedTeacherConfig(aim_height=61.0, version=v): v for v in (1, 2, 3, 4, 5)}


def rust_version(cfg: ScriptedTeacherConfig) -> int:
    if cfg not in RUST_VERSIONS:
        raise ValueError(f"the Rust executor implements ScriptedTeacherConfig(aim_height=61.0, version=1..5) only, got {cfg}")
    return RUST_VERSIONS[cfg]


def scripted_actions_rust(
    env: FastSimVecEnv, version: np.ndarray, d_pitch: np.ndarray, d_yaw: np.ndarray, buttons: np.ndarray,
    options: dict[str, np.ndarray] | None = None,
) -> None:  # fmt: skip
    """`scripted_action_for_slot` for every (env, slot) with `version[b, s]` above 0, in one Rust call.

    `version` `[B, P]` is the script version per player (0 = not scripted); `options` holds
    `move`, `hold_fire` and `target_rank` as `[B, P]` arrays (used from version 2 on; none =
    the script's own). Writes `d_pitch`, `d_yaw` (float32 `[B, P]`) and `buttons` (uint8
    `[B, P, 12]`, 0/1) for those players only.
    """
    shape = (env.num_envs, env.max_players)
    options = options or {}
    env.core.scripted_actions(
        env.players, np.ascontiguousarray(version, dtype=np.uint8),
        np.ascontiguousarray(options.get("move", np.zeros(shape, dtype=np.int64)), dtype=np.int64),
        np.ascontiguousarray(options.get("hold_fire", np.zeros(shape, dtype=bool)), dtype=np.uint8),
        np.ascontiguousarray(options.get("target_rank", np.zeros(shape, dtype=np.int64)), dtype=np.int64),
        _SPACE.yaw_centers, _SPACE.pitch_centers, d_pitch, d_yaw, buttons,
    )  # fmt: skip


def scripted_action_rust(env: FastSimVecEnv, cfg: ScriptedTeacherConfig, options: dict[str, np.ndarray] | None = None) -> dict[str, np.ndarray]:
    """`scripted_action` (the ego, version 2 on) through the Rust executor: the same delta and button arrays."""
    if rust_version(cfg) < 2:
        raise ValueError("the ego's version 1 walks by ego_waypoints; use scripted_action")
    b, p = env.num_envs, env.max_players
    version = np.zeros((b, p), dtype=np.uint8)
    version[:, 0] = cfg.version
    full = None
    if options is not None:
        full = {}
        for key, dtype in (("move", np.int64), ("hold_fire", bool), ("target_rank", np.int64)):
            if key in options:
                full[key] = np.zeros((b, p), dtype=dtype)
                full[key][:, 0] = options[key]
    d_pitch, d_yaw = np.zeros((b, p), dtype=np.float32), np.zeros((b, p), dtype=np.float32)
    buttons = np.zeros((b, p, 12), dtype=np.uint8)
    scripted_actions_rust(env, version, d_pitch, d_yaw, buttons, full)
    return {"delta_pitch": d_pitch[:, 0].copy(), "delta_yaw": d_yaw[:, 0].copy(), "buttons": buttons[:, 0].astype(np.float32)}


class ScriptedOpponentEnv(FastSimVecEnv):
    """A duel env whose enemy (slot 1) is driven by scripted version 2 instead of the fitted bot."""

    def __init__(self, cfg, opponent: ScriptedTeacherConfig | None = None) -> None:
        super().__init__(cfg)
        if any(len(s.spawns) != 2 for s in self.scenarios):
            raise ValueError("ScriptedOpponentEnv takes duels only")
        self.opponent = opponent or ScriptedTeacherConfig(aim_height=61.0, version=2)
        self.set_controlled_slots([0, 1])

    def step(self, action):
        act = scripted_action_for_slot(self, 1, self.opponent)
        self._d_pitch[:, 1] = act["delta_pitch"]
        self._d_yaw[:, 1] = act["delta_yaw"]
        self._buttons[:, 1] = act["buttons"] >= 0.5
        if np.asarray(action["buttons"]).ndim != 2:
            raise ValueError("ScriptedOpponentEnv takes the ego's action only")
        return super().step(action)
