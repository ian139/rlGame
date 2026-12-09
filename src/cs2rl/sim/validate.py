"""Compare the fast simulator with recorded traces and fit its free constants.

Trace source so far: the 64 Hz human demo labels (`cs2rl.sim.traces`, extracted to
`data/sim_traces/`), split by match into train and held-out. Checks:

- movement: open-loop replay of recorded keys and yaw from a recorded start state;
  position and speed error after 4, 16 and 64 ticks, per stratum, against a
  constant-velocity baseline;
- damage: health and armor damage per hit by weapon, distance, hitgroup and armor;
- fire timing: mean interval between shots while holding fire, and reload duration;
- line of sight: recorded unpenetrated bullet hits must be unobstructed in the sim.

Checks that need the live bridge (input latency, view angles through the mouse path,
recoil per shot, time-to-kill against stock bots, the game's `spotted` mask) are listed by
`pending_live_checks` and stay unvalidated until a live trace is recorded.

Every check raises on an empty sample instead of passing vacuously. `BOUNDS` holds the
acceptance limits; they were fixed before the first run and must not be edited to make a
check pass.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cs2rl.sim.assets import BLOCK_BULLET
from cs2rl.sim.env import GF, PF, FastSimConfig, FastSimVecEnv

TICK_RATE = 64
HORIZONS = (4, 16, 64)  # ticks: one env step, a quarter second, one second
WINDOW_STARTS = (0, 32, 63)
# Max run speed by item id (weapons.vdata); segments holding anything else are skipped.
WEAPON_MAX_SPEED: dict[int, float] = {7: 215.0, 16: 225.0, 60: 225.0, 4: 240.0, 61: 240.0, 32: 240.0, 42: 250.0, 59: 250.0}
STRATA = ("jump", "air", "duck", "walk", "run", "idle")
# Median ticks from `is_reloading` rising to the clip refill, measured on train matches
# (AK n=158, M4A4 n=30). The sim's refill constants were set from these, so this is a
# fitted quantity; no separate held-out measurement exists yet.
RELOAD_REFILL_TICKS: dict[int, int] = {7: 70, 16: 87}

# Acceptance bounds, with the reason for each.
BOUNDS: dict[str, tuple[float, str]] = {
    # One tick of travel at knife speed is 250/64 = 3.9 u, and recorded inputs are sub-tick,
    # so a perfect model is still uncertain by about one tick of motion.
    "move_pos_err_median_16t": (4.0, "one tick of travel at 250 u/s"),
    # Half the hull width: beyond this a peek exposes a different part of the body.
    "move_pos_err_p90_16t": (16.0, "half the 32 u hull width"),
    "move_pos_err_median_64t": (16.0, "half the hull width after one second"),
    "move_pos_err_p90_64t": (48.0, "one and a half hull widths after one second"),
    # 18.5 u/s is one tick of AK acceleration; 73 u/s is the AK accuracy threshold, so a
    # speed error well under that keeps counter-strafe timing within about two ticks.
    "move_speed_err_median_16t": (10.0, "under one tick of acceleration (18.5 u/s)"),
    "move_speed_err_p90_16t": (37.0, "two ticks of acceleration"),
    # Damage is integer arithmetic on known constants; the only unknown is one rounding step.
    "damage_within_1_rate": (0.99, "integer formula; at most the unknown rounding step"),
    "damage_exact_rate": (0.90, "rounding of fractional health differs between event and state"),
    "armor_exact_rate": (0.97, "armor loss is a truncated product of known constants"),
    # Fire timing sets time-to-kill directly.
    "fire_interval_rel_err": (0.01, "1% of the cycle time"),
    "reload_ticks_abs_err": (4.0, "one 16 Hz env step"),
    # Recorded hits include lag-compensated shots at positions up to a tick old.
    "los_positive_clear_rate": (0.97, "unpenetrated hits must have a clear bullet path"),
}


@dataclass(frozen=True)
class MovementWindows:
    """Replay windows cut from recorded movement segments."""

    pos0: np.ndarray  # [W,3]
    vel0: np.ndarray  # [W,3]
    duck0: np.ndarray  # [W]
    grounded0: np.ndarray  # [W] uint8
    jump_held0: np.ndarray  # [W] uint8
    max_speed: np.ndarray  # [W]
    yaw: np.ndarray  # [W,H]
    buttons: np.ndarray  # [W,H,12] uint8
    true_pos: np.ndarray  # [W,H,3]
    true_vel: np.ndarray  # [W,H,3]
    stratum: np.ndarray  # [W]


def load_movement_windows(path: str | Path, *, horizon: int = max(HORIZONS), max_segments: int | None = None) -> MovementWindows:
    """Cut `horizon`-tick windows from a `movement_*.npz` file.

    Row t of a trace holds the keys and yaw that produced state t, so a window starting from
    the state at row t0 replays rows t0+1 .. t0+horizon. Segments with a hit taken (tagging
    slows the player by an amount the trace does not record), a scoped weapon, or a weapon
    without a known max speed are skipped.
    """
    with np.load(path, allow_pickle=False) as z:
        weapon = z["weapon_id"].astype(int)
        known = np.isin(weapon, list(WEAPON_MAX_SPEED)) | (weapon >= 500)  # 500+ are knife skins
        keep = np.flatnonzero(z["not_hurt"] & known & (z["frac_scoped"] == 0))
        if max_segments is not None:
            keep = keep[:max_segments]
        if keep.size == 0:
            raise ValueError(f"{path}: no usable movement segments")
        pos, vel, yaw = z["pos"][keep], z["vel"][keep], z["yaw"][keep]
        buttons, grounded, duck = z["buttons"][keep], z["grounded"][keep], z["duck_amount"][keep]
        stratum = z["stratum"][keep]
        names = [str(n) for n in z["strata_names"]]
        jump_idx = [str(n) for n in z["button_names"]].index("jump")
        weapon = weapon[keep]
    if tuple(names) != STRATA:
        raise ValueError(f"{path}: unexpected strata {names}")
    speed = np.array([WEAPON_MAX_SPEED.get(int(w), 250.0) for w in weapon], dtype=np.float32)
    starts = [t for t in WINDOW_STARTS if t + horizon < pos.shape[1]]
    parts: dict[str, list[np.ndarray]] = {k: [] for k in MovementWindows.__dataclass_fields__}
    for t0 in starts:
        sl = slice(t0 + 1, t0 + 1 + horizon)
        parts["pos0"].append(pos[:, t0])
        parts["vel0"].append(vel[:, t0])
        parts["duck0"].append(duck[:, t0])
        parts["grounded0"].append(grounded[:, t0].astype(np.uint8))
        parts["jump_held0"].append(buttons[:, t0, jump_idx].astype(np.uint8))
        parts["max_speed"].append(speed)
        parts["yaw"].append(yaw[:, sl])
        parts["buttons"].append(buttons[:, sl].astype(np.uint8))
        parts["true_pos"].append(pos[:, sl])
        parts["true_vel"].append(vel[:, sl])
        parts["stratum"].append(stratum)
    return MovementWindows(**{k: np.ascontiguousarray(np.concatenate(v)) for k, v in parts.items()})


def replay_windows(env: FastSimVecEnv, w: MovementWindows) -> tuple[np.ndarray, np.ndarray]:
    """Simulated (pos, vel) `[W,H,3]` for the windows, using the env's current move parameters."""
    n, h = w.yaw.shape
    out_pos = np.zeros((n, h, 3), dtype=np.float32)
    out_vel = np.zeros((n, h, 3), dtype=np.float32)
    env.core.replay_movement(
        h, w.pos0, w.vel0, w.duck0, w.grounded0, w.jump_held0, w.max_speed, w.yaw, w.buttons,
        out_pos, out_vel, np.zeros((n, h), dtype=np.uint8), np.zeros((n, h), dtype=np.float32),
    )  # fmt: skip
    return out_pos, out_vel


def movement_errors(env: FastSimVecEnv, w: MovementWindows) -> dict[str, Any]:
    """Position and speed error at each horizon, overall and per stratum, with a baseline."""
    sim_pos, sim_vel = replay_windows(env, w)
    n = len(w.yaw)
    if n == 0:
        raise ValueError("no movement windows to compare")
    if not np.isfinite(sim_pos).all():
        raise ValueError("simulated positions are not finite")
    travelled = np.linalg.norm(w.true_pos[:, -1] - w.pos0, axis=1)
    out: dict[str, Any] = {"windows": int(n), "median_true_travel_64t": float(np.median(travelled)), "horizons": {}}
    for h in HORIZONS:
        i = h - 1
        pos_err = np.linalg.norm(sim_pos[:, i] - w.true_pos[:, i], axis=1)
        speed_err = np.abs(np.linalg.norm(sim_vel[:, i, :2], axis=1) - np.linalg.norm(w.true_vel[:, i, :2], axis=1))
        # Baseline: keep the start velocity (horizontal only while grounded).
        null_pos = w.pos0 + w.vel0 * (h / TICK_RATE)
        null_err = np.linalg.norm(null_pos - w.true_pos[:, i], axis=1)
        row: dict[str, Any] = {
            "pos_err_median": float(np.median(pos_err)),
            "pos_err_p90": float(np.percentile(pos_err, 90)),
            "pos_err_mean": float(pos_err.mean()),
            "speed_err_median": float(np.median(speed_err)),
            "speed_err_p90": float(np.percentile(speed_err, 90)),
            "baseline_pos_err_median": float(np.median(null_err)),
            "baseline_pos_err_p90": float(np.percentile(null_err, 90)),
            "by_stratum": {},
        }
        for s, name in enumerate(STRATA):
            m = w.stratum == s
            if m.any():
                row["by_stratum"][name] = {
                    "n": int(m.sum()),
                    "pos_err_median": float(np.median(pos_err[m])),
                    "pos_err_p90": float(np.percentile(pos_err[m], 90)),
                }
        out["horizons"][h] = row
    return out


def movement_objective(env: FastSimVecEnv, w: MovementWindows) -> float:
    """Scalar fitting loss: mean position error at 16 ticks plus a quarter of that at 64."""
    sim_pos, _ = replay_windows(env, w)
    e16 = np.linalg.norm(sim_pos[:, 15] - w.true_pos[:, 15], axis=1)
    e64 = np.linalg.norm(sim_pos[:, 63] - w.true_pos[:, 63], axis=1)
    # Clip so a handful of diverged windows (a missed ledge) do not dominate the fit.
    return float(np.minimum(e16, 64.0).mean() + 0.25 * np.minimum(e64, 256.0).mean())


# Movement constants the extraction did not pin down, with the grid searched for each.
FIT_GRID: dict[str, tuple[float, ...]] = {
    "duck_rate": (3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.4, 7.0, 8.0),
    "unduck_rate": (4.0, 5.0, 5.5, 6.0, 6.5, 7.0, 8.0),
    "jump_gravity_ticks": (0.0, 0.25, 0.5, 0.75, 1.0),
    "air_duck_lift": (0.0, 0.25, 0.5, 0.75, 1.0),
    "land_speed_factor": (0.6, 0.7, 0.8, 0.9, 1.0),
    "land_penalty_time": (0.1, 0.2, 0.3, 0.5),
    "land_min_air_time": (0.05, 0.1, 0.2),
}


def fit_movement(env: FastSimVecEnv, train: MovementWindows, *, passes: int = 2) -> dict[str, Any]:
    """Coordinate search of `FIT_GRID` on the training windows; leaves the best values set."""
    start = {k: env.core.get_param("move", k) for k in FIT_GRID}
    best = movement_objective(env, train)
    history = [{"loss": best, **start}]
    for _ in range(passes):
        for name, grid in FIT_GRID.items():
            keep = env.core.get_param("move", name)
            for v in grid:
                env.core.set_param("move", name, v)
                loss = movement_objective(env, train)
                if loss < best - 1e-6:
                    best, keep = loss, v
            env.core.set_param("move", name, keep)
        history.append({"loss": best, **{k: env.core.get_param("move", k) for k in FIT_GRID}})
    return {"start": start, "fitted": {k: env.core.get_param("move", k) for k in FIT_GRID}, "history": history}


LATERAL_OFFSETS = (-12.0, 0.0, 12.0)  # the body is 32 u wide: a shoulder can be hit past a corner


def _blocked(env: FastSimVecEnv, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Bullet-blocking geometry between points, both ends pulled in by 2% (they are not in walls)."""
    a2 = np.ascontiguousarray(a + (b - a) * 0.02, dtype=np.float32)
    b2 = np.ascontiguousarray(b + (a - b) * 0.02, dtype=np.float32)
    out = np.zeros(len(a2), dtype=np.uint8)
    env.core.occluded(a2, b2, BLOCK_BULLET, out)
    return out.astype(bool)


def clear_path_fraction(env: FastSimVecEnv, eyes: Sequence[np.ndarray], bodies: Sequence[np.ndarray]) -> np.ndarray:
    """Fraction of candidate bullet paths that are clear, per row.

    `eyes`: attacker eye positions `[N,3]` (this tick and the previous one: the server
    rewinds targets, so a hit may have been lined up a tick earlier). `bodies`: victim body
    points `[N,P,3]` for the same ticks. Each point is also tried 12 u to either side.
    """
    n = len(eyes[0])
    clear = np.zeros(n, dtype=np.float64)
    total = 0
    for eye in eyes:
        for pts in bodies:
            to = pts[:, 1] - eye
            perp = np.stack([-to[:, 1], to[:, 0], np.zeros(n)], axis=1)
            perp /= np.maximum(np.linalg.norm(perp, axis=1, keepdims=True), 1e-6)
            for k in range(pts.shape[1]):
                for off in LATERAL_OFFSETS:
                    clear += ~_blocked(env, eye, pts[:, k] + perp * off)
                    total += 1
    return clear / total


def damage_errors(env: FastSimVecEnv, damage: Mapping[str, np.ndarray], split: str) -> dict[str, Any]:
    """Health and armor damage of single non-lethal rifle hits against the sim's formula.

    The sim has no bullet penetration, so hits are classed by the sim's own geometry before
    any damage is compared: `clean` (every candidate path clear), `partial` and `blocked`
    (no clear path: a wallbang). The acceptance bounds apply to clean enemy hits with a
    known hitgroup; the other classes are reported so the unmodelled share is visible.
    Friendly-fire hits are checked against the sim's damage times `ff_damage_scale`.
    """
    from cs2rl.sim.traces import body_points, eye_height

    base = (
        (damage["split"] == split)
        & np.isin(damage["attacker_weapon_id"], (7, 16, 60))
        & (damage["same_tick_hits"] == 1)
        & ~damage["killed"]
        & (damage["distance_units"] > 0)
    )
    idx = np.flatnonzero(base)
    if idx.size == 0:
        raise ValueError(f"no damage rows for split {split!r}")
    eyes, bodies = [], []
    for suffix in ("", "_prev"):
        eye = damage[f"attacker_pos{suffix}"][idx].astype(np.float32).copy()
        eye[:, 2] += eye_height(damage[f"attacker_duck_amount{suffix}"][idx])
        eyes.append(eye)
        bodies.append(body_points(damage[f"victim_pos{suffix}"][idx], damage[f"victim_duck_amount{suffix}"][idx]))
    frac = clear_path_fraction(env, eyes, bodies)

    sim_hp = np.zeros(idx.size, dtype=np.int64)
    sim_armor = np.zeros(idx.size, dtype=np.int64)
    for k, i in enumerate(idx):
        sim_hp[k], sim_armor[k] = env.core.damage(
            int(damage["attacker_weapon_id"][i]),
            float(damage["distance_units"][i]),
            int(damage["hitgroup"][i]),
            int(damage["victim_armor_before"][i]),
            bool(damage["victim_has_helmet_before"][i]),
        )
    event_hp = damage["dmg_health"][idx]
    state_hp = damage["victim_health_before"][idx] - damage["victim_health_after"][idx]
    armor = damage["victim_armor_before"][idx] - damage["victim_armor_after"][idx]
    known_hitgroup = damage["hitgroup"][idx] != 0
    enemy = damage["attacker_team"][idx] != damage["victim_team"][idx]
    dist = damage["distance_units"][idx]

    def stats(m: np.ndarray, hp: np.ndarray) -> dict[str, Any]:
        if not m.any():
            return {"n": 0}
        err = hp[m] - event_hp[m]
        return {
            "n": int(m.sum()),
            "exact_rate_vs_event": float((err == 0).mean()),
            "within_1_rate_vs_event": float((np.abs(err) <= 1).mean()),
            "exact_rate_vs_state": float((hp[m] == state_hp[m]).mean()),
            "armor_exact_rate": float((sim_armor[m] == armor[m]).mean()),
            "mean_abs_err": float(np.abs(err).mean()),
            "mean_true_dmg": float(event_hp[m].mean()),
        }

    clean = enemy & known_hitgroup & (frac >= 0.999)
    if not clean.any():
        raise ValueError(f"no clean enemy hits for split {split!r}")
    ff_scale = env.core.get_param("sim", "ff_damage_scale")
    out: dict[str, Any] = {
        "n_all": int(idx.size),
        "clean": stats(clean, sim_hp),
        "partial_cover": stats(enemy & known_hitgroup & (frac > 0) & (frac < 0.999), sim_hp),
        "blocked_wallbang": stats(enemy & known_hitgroup & (frac == 0), sim_hp),
        "generic_hitgroup": stats(enemy & ~known_hitgroup, sim_hp),
        "friendly_fire_clean": stats(~enemy & known_hitgroup & (frac >= 0.999), (sim_hp * ff_scale).astype(np.int64)),
        "by_distance": {},
        "by_weapon": {},
    }
    for lo, hi in ((0, 500), (500, 1000), (1000, 1500), (1500, 99999)):
        out["by_distance"][f"{lo}-{hi}"] = stats(clean & (dist >= lo) & (dist < hi), sim_hp)
    for wid in (7, 16, 60):
        out["by_weapon"][wid] = stats(clean & (damage["attacker_weapon_id"][idx] == wid), sim_hp)
    return out


def fire_timing(fire: Mapping[str, np.ndarray], split: str, scenario: str, weapon_id: int) -> dict[str, Any]:
    """Mean shot interval while holding fire, and reload duration, sim against recorded."""
    sel = (
        (fire["split"] == split)
        & (fire["weapon_id"] == weapon_id)
        & fire["fire_held"]
        & (fire["ammo_before"] - fire["ammo_after"] == 1)
        & (fire["ticks_since_prev_shot"] > 0)
        & (fire["ticks_since_prev_shot"] <= 8)
    )
    if not sel.any():
        raise ValueError(f"no held-fire shots for weapon {weapon_id} in split {split!r}")
    true_interval = float(fire["ticks_since_prev_shot"][sel].mean())

    # Sim: a lone ego holds fire through a full magazine and the reload that follows.
    env = FastSimVecEnv(
        FastSimConfig(num_envs=1, scenario_names=(scenario,), auto_reset=False, params={("bot", "reaction_time"): 1e9, ("bot", "move_mode"): 0, ("sim", "spawn_deploy"): 0})
    )
    env.reset(0)
    if int(env.players[0, 0, PF["weapon"]]) != weapon_id:
        raise ValueError(f"{scenario}: ego does not hold weapon {weapon_id}")
    clip0 = int(env.players[0, 0, PF["clip"]])
    act = {"delta_pitch": np.zeros(1, np.float32), "delta_yaw": np.zeros(1, np.float32), "buttons": np.zeros((1, 12), np.float32)}
    act["buttons"][0, 7] = 1.0
    empty_tick = refill_tick = None
    shots = 0
    for _ in range(140):
        env.step(act)
        shots += int(env.players[0, 0, PF["shots_fired"]])
        tick = int(env.globals[0, GF["tick"]])
        clip = int(env.players[0, 0, PF["clip"]])
        if empty_tick is None and clip == 0:
            empty_tick = tick
        elif empty_tick is not None and clip > 0:
            refill_tick = tick
            break
    if empty_tick is None or refill_tick is None or shots < clip0:
        raise ValueError(f"sim did not empty and reload weapon {weapon_id}: shots={shots}")
    return {
        "weapon_id": weapon_id,
        "n_true_shots": int(sel.sum()),
        "true_interval_ticks": true_interval,
        # First shot lands on tick 0, so the magazine spans (clip - 1) intervals; the env
        # reports ticks in whole steps, hence the 4-tick resolution on the totals.
        "sim_ticks_to_empty": empty_tick,
        "sim_interval_ticks_bounds": [(empty_tick - 4) / (clip0 - 1), empty_tick / (clip0 - 1)],
        # Auto reload starts one fire cycle after the last round; refill follows.
        "sim_refill_after_empty_ticks_bounds": [refill_tick - empty_tick - 4, refill_tick - empty_tick + 4],
        "true_refill_after_reload_start_ticks": RELOAD_REFILL_TICKS[weapon_id],
        "cycle_ticks": true_interval,
    }


def los_positive_agreement(env: FastSimVecEnv, los: Mapping[str, np.ndarray], split: str) -> dict[str, Any]:
    """Share of recorded unpenetrated killing hits with a clear bullet path in the sim's mesh.

    Only kills record a penetration count, so these are the only hits known not to be
    wallbangs. This tests one direction (no false walls); the human data has no reliable
    "not visible" samples, so false gaps are not tested here.
    """
    idx = np.flatnonzero((los["split"] == split) & los["penetrated_known"])
    if idx.size == 0:
        raise ValueError(f"no strict line-of-sight pairs for split {split!r}")
    eye, eye_prev = los["attacker_eye"][idx], los["attacker_eye_prev"][idx]
    pts, pts_prev = los["victim_points"][idx], los["victim_points_prev"][idx]
    direct = _blocked(env, eye, los["victim_target"][idx])
    frac = clear_path_fraction(env, (eye, eye_prev), (pts, pts_prev))
    return {
        "n": int(idx.size),
        "clear_rate_centre_point": float((~direct).mean()),
        "clear_rate_any_path": float((frac > 0).mean()),
    }


def pending_live_checks() -> list[str]:
    """Checks the task asks for that the human demo data cannot support."""
    return [
        "view-angle error through the bridge mouse path (0.022 deg counts, remainder carry, latency)",
        "key and mouse input latency in ticks, and server ticks per 16 Hz env step with jitter",
        "recoil per shot index and aim-punch decay against a stationary spray",
        "time-to-kill and damage per episode against stock bots at the fleet's bot_difficulty",
        "agreement of the sim's spotted mask with the game's spotted_by_slots (both outcomes)",
        "spawn armor and helmet, and friendly-fire damage scale on the fleet's server config",
    ]


def check_bounds(report: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Evaluate `BOUNDS` on a held-out report; every row says whether the bound is met."""
    mv, dmg = report["movement"]["horizons"], report["damage"]
    rows: list[tuple[str, float, str]] = [
        ("move_pos_err_median_16t", mv[16]["pos_err_median"], "max"),
        ("move_pos_err_p90_16t", mv[16]["pos_err_p90"], "max"),
        ("move_pos_err_median_64t", mv[64]["pos_err_median"], "max"),
        ("move_pos_err_p90_64t", mv[64]["pos_err_p90"], "max"),
        ("move_speed_err_median_16t", mv[16]["speed_err_median"], "max"),
        ("move_speed_err_p90_16t", mv[16]["speed_err_p90"], "max"),
        ("damage_within_1_rate", dmg["clean"]["within_1_rate_vs_event"], "min"),
        ("damage_exact_rate", dmg["clean"]["exact_rate_vs_event"], "min"),
        ("armor_exact_rate", dmg["clean"]["armor_exact_rate"], "min"),
        ("los_positive_clear_rate", report["los"]["clear_rate_any_path"], "min"),
    ]
    for f in report["fire"]:
        lo, hi = f["sim_interval_ticks_bounds"]
        true = f["true_interval_ticks"]
        # Smallest relative error consistent with the env's 4-tick read-out resolution.
        rel = 0.0 if lo <= true <= hi else min(abs(lo - true), abs(hi - true)) / true
        rows.append((f"fire_interval_rel_err[w{f['weapon_id']}]", rel, "max"))
        # The sim starts its auto reload one fire cycle after the magazine empties.
        lo, hi = (b - f["cycle_ticks"] for b in f["sim_refill_after_empty_ticks_bounds"])
        true = f["true_refill_after_reload_start_ticks"]
        err = 0.0 if lo <= true <= hi else min(abs(lo - true), abs(hi - true))
        rows.append((f"reload_ticks_abs_err[w{f['weapon_id']}]", err, "max"))
    out = []
    for name, value, kind in rows:
        bound, why = BOUNDS[name.split("[")[0]]
        ok = value <= bound if kind == "max" else value >= bound
        out.append({"check": name, "value": float(value), "bound": bound, "kind": kind, "met": bool(ok), "why": why})
    if not out:
        raise ValueError("no bounds were evaluated")
    return out


def load_table(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        table = {k: z[k] for k in z.files}
    if not table or len(next(iter(table.values()))) == 0:
        raise ValueError(f"{path}: empty table")
    return table


def run_validation(trace_dir: str | Path, *, fit: bool = True, fire_scenarios: Sequence[tuple[str, int]] | None = None) -> dict[str, Any]:
    """Fit on the train split, then report train (fitted) and held-out errors separately."""
    trace_dir = Path(trace_dir)
    # Start from the unfitted core so the fit and its gain are reproducible.
    env = FastSimVecEnv(FastSimConfig(num_envs=1, use_fitted=False))
    train = load_movement_windows(trace_dir / "movement_train.npz")
    held = load_movement_windows(trace_dir / "movement_heldout.npz")
    damage = load_table(trace_dir / "damage.npz")
    fire = load_table(trace_dir / "fire.npz")
    los = load_table(trace_dir / "los_pairs.npz")
    report: dict[str, Any] = {"mesh": env.mesh_source, "unfitted": {"train": movement_errors(env, train), "heldout": movement_errors(env, held)}}
    if fit:
        report["fit"] = fit_movement(env, train)
    fire_scenarios = fire_scenarios or (("dust2_close_a_long_duel_t", 7), ("dust2_a_long_duel_ct", 16))
    for split, windows in (("train", train), ("heldout", held)):
        report[split] = {
            "movement": movement_errors(env, windows),
            "damage": damage_errors(env, damage, split),
            "los": los_positive_agreement(env, los, split),
            "fire": [fire_timing(fire, split, sc, wid) for sc, wid in fire_scenarios],
        }
    report["bounds_heldout"] = check_bounds(report["heldout"])
    report["pending_live_checks"] = pending_live_checks()
    return report
