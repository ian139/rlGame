"""Compare the fast simulator with live-fleet traces recorded by `scripts/record_sim_trace.py`.

Each trace file is one episode: per 16 Hz step the action sent through the bridge and the
server snapshot that followed. Checks:

- step timing: server ticks elapsed per env step;
- movement through the bridge: replay the recorded keys and view angles at 64 Hz with a
  key delay and a mouse delay (in ticks) and compare positions after 1, 4 and 16 steps;
  the two delays are fitted on the train episodes;
- view angles: the bridge's mouse-count arithmetic (0.022 deg counts, remainder carried)
  against the recorded yaw and pitch;
- spotting: the sim's line-of-sight-in-view rule against the game's `spotted_by_slots`;
- spawn facts the sim must copy: armor, helmet, floor height.

`LIVE_BOUNDS` were fixed before the first comparison and must not be edited to pass.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cs2rl.sim.assets import BLOCK_VISION
from cs2rl.sim.env import FastSimVecEnv
from cs2rl.sim.validate import WEAPON_MAX_SPEED

BUTTONS = ("forward", "back", "left", "right", "jump", "duck", "walk", "fire", "rightclick", "reload", "inspect", "use")
TICKS_PER_STEP = 4
MOUSE_COUNT_DEG = 0.022
HORIZON_STEPS = (1, 4, 16)

LIVE_BOUNDS: dict[str, tuple[float, str]] = {
    "ticks_per_step_is_4_rate": (0.95, "the roadmap's 62.5 ms game-time step"),
    "live_pos_err_median_4s": (4.0, "one tick of travel at 250 u/s"),
    "live_pos_err_p90_4s": (16.0, "half the 32 u hull width"),
    "live_pos_err_median_16s": (16.0, "half the hull width after one second"),
    "live_pos_err_p90_16s": (48.0, "one and a half hull widths after one second"),
    "view_yaw_err_p95_deg": (0.044, "two mouse counts"),
    "view_pitch_err_p95_deg": (0.044, "two mouse counts"),
    "spotted_agreement": (0.95, "the live projector trusts this mask for visibility"),
}


@dataclass(frozen=True)
class LiveEpisode:
    path: str
    label: str
    weapon_id: int
    ego_slot: int
    keys: np.ndarray  # [S,12] uint8, keys sent on step s
    d_yaw: np.ndarray  # [S] degrees sent on step s
    d_pitch: np.ndarray  # [S]
    tick: np.ndarray  # [S+1] server tick; row 0 is the reset snapshot, row s+1 follows step s
    pos: np.ndarray  # [S+1,3] ego
    vel: np.ndarray  # [S+1,3]
    yaw: np.ndarray  # [S+1]
    pitch: np.ndarray  # [S+1]
    grounded: np.ndarray  # [S+1]
    duck: np.ndarray  # [S+1]
    snapshots: tuple[dict[str, Any], ...]  # [S+1] raw


def load_episode(path: str | Path) -> LiveEpisode:
    with gzip.open(path, "rt") as f:
        d = json.load(f)
    meta, steps = d["meta"], d["steps"]
    if not steps:
        raise ValueError(f"{path}: episode has no steps")
    ego_slot = int(meta["ego_slot"])
    snaps = [meta["reset_snapshot"], *(s["snapshot"] for s in steps)]
    ego = [next(p for p in sn["players"] if p["slot"] == ego_slot) for sn in snaps]
    keys = np.zeros((len(steps), 12), dtype=np.uint8)
    for i, s in enumerate(steps):
        for k in s["keys"]:
            keys[i, BUTTONS.index(k)] = 1
    return LiveEpisode(
        path=str(path),
        label=str(meta["label"]),
        weapon_id=int(ego[0]["active_weapon_id"]),
        ego_slot=ego_slot,
        keys=keys,
        d_yaw=np.array([s["delta_yaw"] for s in steps], dtype=np.float64),
        d_pitch=np.array([s["delta_pitch"] for s in steps], dtype=np.float64),
        tick=np.array([sn["tick"] for sn in snaps], dtype=np.int64),
        pos=np.array([[p["pos_x"], p["pos_y"], p["pos_z"]] for p in ego], dtype=np.float32),
        vel=np.array([[p["vel_x"], p["vel_y"], p["vel_z"]] for p in ego], dtype=np.float32),
        yaw=np.array([p["yaw"] for p in ego], dtype=np.float64),
        pitch=np.array([p["pitch"] for p in ego], dtype=np.float64),
        grounded=np.array([p["grounded"] for p in ego], dtype=bool),
        duck=np.array([p["duck_amount"] for p in ego], dtype=np.float32),
        snapshots=tuple(snaps),
    )


def load_episodes(paths: Sequence[str | Path]) -> list[LiveEpisode]:
    eps = [load_episode(p) for p in paths]
    if not eps:
        raise ValueError("no live trace episodes")
    return eps


def step_timing(eps: Sequence[LiveEpisode]) -> dict[str, Any]:
    deltas = np.concatenate([np.diff(e.tick)[1:] for e in eps])  # drop the reset-to-first-step gap
    if deltas.size == 0:
        raise ValueError("no steps to time")
    values, counts = np.unique(deltas, return_counts=True)
    return {
        "steps": int(deltas.size),
        "ticks_per_step_is_4_rate": float((deltas == TICKS_PER_STEP).mean()),
        "mean_ticks_per_step": float(deltas.mean()),
        "histogram": {int(v): int(c) for v, c in zip(values, counts, strict=True)},
    }


def _replay_live(env: FastSimVecEnv, eps: Sequence[LiveEpisode], key_delay: int, mouse_delay: int, horizon: int = 16, stride: int = 8, first: int = 8):
    """Replay windows of `horizon` steps; returns (sim_pos [W,H,3], true_pos [W,H,3], labels)."""
    rows: dict[str, list[np.ndarray]] = {k: [] for k in ("pos0", "vel0", "duck0", "g0", "j0", "ms", "yaw", "btn", "true")}
    labels: list[str] = []
    tps = TICKS_PER_STEP
    for e in eps:
        if e.weapon_id not in WEAPON_MAX_SPEED:
            raise ValueError(f"{e.path}: unknown weapon {e.weapon_id}")
        n = len(e.keys)
        # Only windows where the server advanced exactly 4 ticks every step can be replayed.
        ok = np.diff(e.tick) == tps
        for s0 in range(first, n - horizon, stride):
            # State index s0 is the snapshot after step s0-1; replay steps s0 .. s0+horizon-1.
            if not ok[s0 : s0 + horizon].all():
                continue
            yaw = np.zeros(horizon * tps, dtype=np.float32)
            btn = np.zeros((horizon * tps, 12), dtype=np.uint8)
            for k in range(horizon):
                j = s0 + k
                for t in range(tps):
                    btn[k * tps + t] = e.keys[j] if t >= key_delay else e.keys[j - 1]
                    yaw[k * tps + t] = e.yaw[j + 1] if t >= mouse_delay else e.yaw[j]
            rows["pos0"].append(e.pos[s0])
            rows["vel0"].append(e.vel[s0])
            rows["duck0"].append(e.duck[s0])
            rows["g0"].append(np.uint8(e.grounded[s0]))
            rows["j0"].append(e.keys[s0 - 1, BUTTONS.index("jump")])
            rows["ms"].append(np.float32(WEAPON_MAX_SPEED[e.weapon_id]))
            rows["yaw"].append(yaw)
            rows["btn"].append(btn)
            rows["true"].append(e.pos[s0 + 1 : s0 + 1 + horizon])
            labels.append(e.label)
    if not labels:
        raise ValueError("no replayable live windows")
    w = len(labels)
    t = horizon * tps
    out_pos = np.zeros((w, t, 3), dtype=np.float32)
    env.core.replay_movement(
        t,
        np.ascontiguousarray(np.stack(rows["pos0"]), dtype=np.float32),
        np.ascontiguousarray(np.stack(rows["vel0"]), dtype=np.float32),
        np.array(rows["duck0"], dtype=np.float32),
        np.array(rows["g0"], dtype=np.uint8),
        np.array(rows["j0"], dtype=np.uint8),
        np.array(rows["ms"], dtype=np.float32),
        np.ascontiguousarray(np.stack(rows["yaw"])),
        np.ascontiguousarray(np.stack(rows["btn"])),
        out_pos,
        np.zeros((w, t, 3), dtype=np.float32),
        np.zeros((w, t), dtype=np.uint8),
        np.zeros((w, t), dtype=np.float32),
    )
    return out_pos[:, tps - 1 :: tps], np.stack(rows["true"]), labels


def live_movement_errors(env: FastSimVecEnv, eps: Sequence[LiveEpisode], key_delay: int, mouse_delay: int) -> dict[str, Any]:
    sim, true, labels = _replay_live(env, eps, key_delay, mouse_delay)
    moved = np.linalg.norm(true[:, -1] - true[:, 0], axis=1)
    out: dict[str, Any] = {"windows": len(labels), "windows_that_moved_over_50u": int((moved > 50).sum()), "horizons": {}}
    for h in HORIZON_STEPS:
        err = np.linalg.norm(sim[:, h - 1] - true[:, h - 1], axis=1)
        out["horizons"][h] = {
            "pos_err_median": float(np.median(err)),
            "pos_err_p90": float(np.percentile(err, 90)),
            "pos_err_max": float(err.max()),
        }
    kinds = sorted({lab.split("_weapon")[0] for lab in labels})
    e16 = np.linalg.norm(sim[:, -1] - true[:, -1], axis=1)
    out["by_pattern_16s"] = {k: {"n": int(m.sum()), "median": float(np.median(e16[m])), "p90": float(np.percentile(e16[m], 90))} for k in kinds for m in [np.array([lab.startswith(k) for lab in labels])]}
    return out


def fit_delays(env: FastSimVecEnv, train: Sequence[LiveEpisode]) -> dict[str, Any]:
    """Grid search of the key and mouse delays (ticks) on the train episodes."""
    grid: dict[str, float] = {}
    best = (float("inf"), 0, 0)
    for dk in range(TICKS_PER_STEP):
        for dm in range(TICKS_PER_STEP):
            sim, true, _ = _replay_live(env, train, dk, dm)
            loss = float(np.linalg.norm(sim[:, 3] - true[:, 3], axis=1).mean())
            grid[f"key{dk}_mouse{dm}"] = loss
            if loss < best[0]:
                best = (loss, dk, dm)
    return {"key_delay_ticks": best[1], "mouse_delay_ticks": best[2], "loss": best[0], "grid_mean_pos_err_4s": grid}


def view_angle_errors(eps: Sequence[LiveEpisode]) -> dict[str, Any]:
    """Bridge mouse arithmetic against recorded angles, for steps that sent a mouse delta."""
    out: dict[str, Any] = {}
    for lag in (0, 1):  # lag 1: a delta sent on step s only shows up in the snapshot after step s+1
        yaw_err, pitch_err = [], []
        for e in eps:
            rem_y = rem_p = 0.0
            sent: list[tuple[float, float]] = []
            for s in range(len(e.keys)):
                cy = round(e.d_yaw[s] / MOUSE_COUNT_DEG + rem_y)
                rem_y = e.d_yaw[s] / MOUSE_COUNT_DEG + rem_y - cy
                cp = round(e.d_pitch[s] / MOUSE_COUNT_DEG + rem_p)
                rem_p = e.d_pitch[s] / MOUSE_COUNT_DEG + rem_p - cp
                sent.append((cy * MOUSE_COUNT_DEG, cp * MOUSE_COUNT_DEG))
            for s in range(lag, len(e.keys)):
                if e.d_yaw[s - lag] == 0 and e.d_pitch[s - lag] == 0:
                    continue
                dy, dp = sent[s - lag]
                # Predict from the recorded previous angles so errors do not accumulate.
                want_yaw = e.yaw[s] + dy
                want_pitch = min(89.0, max(-89.0, e.pitch[s] + dp))
                yaw_err.append(abs((e.yaw[s + 1] - want_yaw + 180.0) % 360.0 - 180.0))
                pitch_err.append(abs(e.pitch[s + 1] - want_pitch))
        if not yaw_err:
            raise ValueError("no steps with a mouse delta in the live traces")
        out[f"lag{lag}"] = {
            "n": len(yaw_err),
            "yaw_err_median": float(np.median(yaw_err)),
            "yaw_err_p95": float(np.percentile(yaw_err, 95)),
            "pitch_err_median": float(np.median(pitch_err)),
            "pitch_err_p95": float(np.percentile(pitch_err, 95)),
        }
    return out


def spotted_agreement(env: FastSimVecEnv, eps: Sequence[LiveEpisode], fov_half_deg: float | None = None, max_dist: float = 5000.0) -> dict[str, Any]:
    """The sim's rule (line of sight to head, chest or knees, inside the view cone) against the game's mask.

    Only the ego is used as the viewer: the recordings freeze the bots (`bot_stop 1`), and a
    frozen bot never spots anyone, which says nothing about the rule.
    """
    fov = env.core.get_param("sim", "spot_fov_half_deg") if fov_half_deg is None else fov_half_deg
    eyes, points, in_cone, live = [], [], [], []
    for e in eps:
        for sn in e.snapshots:
            alive = [p for p in sn["players"] if p["player_alive"] and p["team_num"] in (2, 3)]
            for viewer in alive:
                if viewer["slot"] != e.ego_slot:
                    continue
                for target in alive:
                    if viewer["team_num"] == target["team_num"]:
                        continue
                    eye = np.array([viewer["pos_x"], viewer["pos_y"], viewer["pos_z"] + 64.0 - 18.0 * viewer["duck_amount"]])
                    d = target["duck_amount"]
                    base = np.array([target["pos_x"], target["pos_y"], target["pos_z"]])
                    pts = base + np.array([[0, 0, 61.0 - 17.0 * d], [0, 0, 46.0 - 12.0 * d], [0, 0, 16.0]])
                    to = pts[1] - eye
                    dist = float(np.linalg.norm(to))
                    p, y = np.radians(viewer["pitch"]), np.radians(viewer["yaw"])
                    fwd = np.array([np.cos(p) * np.cos(y), np.cos(p) * np.sin(y), -np.sin(p)])
                    eyes.append(eye)
                    points.append(pts)
                    in_cone.append(dist <= max_dist and (dist < 1.0 or float(fwd @ to) / dist >= np.cos(np.radians(fov))))
                    live.append(viewer["slot"] in target["spotted_by_slots"])
    if not live:
        raise ValueError("no enemy pairs in the live traces")
    eyes_a = np.array(eyes, dtype=np.float32)
    pts_a = np.array(points, dtype=np.float32)
    clear = np.zeros(len(live), dtype=bool)
    to = pts_a[:, 1] - eyes_a
    side = np.stack([-to[:, 1], to[:, 0], np.zeros(len(to), dtype=np.float32)], axis=1)
    side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-6)
    # Same points as env.rs update_visibility: body centre line, then edge points.
    for k, off in ((0, 0.0), (1, 0.0), (2, 0.0), (1, 12.0), (1, -12.0), (0, 8.0), (0, -8.0), (2, 12.0), (2, -12.0)):
        out = np.zeros(len(live), dtype=np.uint8)
        target = np.ascontiguousarray(pts_a[:, k] + side * off, dtype=np.float32)
        env.core.occluded(np.ascontiguousarray(eyes_a), target, BLOCK_VISION, out)
        clear |= out == 0
    sim = clear & np.array(in_cone)
    live_a = np.array(live)
    return {
        "pairs": int(live_a.size),
        "agreement": float((sim == live_a).mean()),
        "live_spotted_rate": float(live_a.mean()),
        "sim_spotted_rate": float(sim.mean()),
        "both": int((sim & live_a).sum()),
        "sim_only": int((sim & ~live_a).sum()),
        "live_only": int((~sim & live_a).sum()),
        "neither": int((~sim & ~live_a).sum()),
        "sim_line_of_sight_rate": float(clear.mean()),
    }


def spawn_facts(env: FastSimVecEnv, eps: Sequence[LiveEpisode]) -> dict[str, Any]:
    """Armor, helmet and settled floor height at spawn on the live server."""
    armor, helmet, floor = [], [], []
    for e in eps:
        ego = next(p for p in e.snapshots[0]["players"] if p["slot"] == e.ego_slot)
        armor.append(ego["armor_value"])
        helmet.append(bool(ego["has_helmet"]))
        floor.append(float(e.pos[8, 2]))  # at rest after the spawn drop
    return {
        "episodes": len(eps),
        "ego_armor_values": sorted({float(a) for a in armor}),
        "ego_helmet_values": sorted({bool(h) for h in helmet}),
        "sim_spawn_armor": env.core.get_param("sim", "spawn_armor"),
        "sim_spawn_helmet": bool(env.core.get_param("sim", "spawn_helmet")),
        "live_rest_z_median": float(np.median(floor)),
    }


def run_live_validation(train_paths: Sequence[str | Path], heldout_paths: Sequence[str | Path]) -> dict[str, Any]:
    env = FastSimVecEnv()
    train, held = load_episodes(train_paths), load_episodes(heldout_paths)
    fit = fit_delays(env, train)
    dk, dm = fit["key_delay_ticks"], fit["mouse_delay_ticks"]
    report: dict[str, Any] = {
        "train_files": len(train),
        "heldout_files": len(held),
        "timing": step_timing([*train, *held]),
        "fit": fit,
        "unfitted_heldout_movement": live_movement_errors(env, held, 0, 0),
        "train_movement": live_movement_errors(env, train, dk, dm),
        "heldout_movement": live_movement_errors(env, held, dk, dm),
        "view": view_angle_errors([*train, *held]),
        "spotted": spotted_agreement(env, [*train, *held]),
        "spawn": spawn_facts(env, [*train, *held]),
    }
    mv = report["heldout_movement"]["horizons"]
    lag = min(("lag0", "lag1"), key=lambda k: report["view"][k]["yaw_err_p95"])
    report["view_best_lag"] = lag
    rows = [
        ("ticks_per_step_is_4_rate", report["timing"]["ticks_per_step_is_4_rate"], "min"),
        ("live_pos_err_median_4s", mv[4]["pos_err_median"], "max"),
        ("live_pos_err_p90_4s", mv[4]["pos_err_p90"], "max"),
        ("live_pos_err_median_16s", mv[16]["pos_err_median"], "max"),
        ("live_pos_err_p90_16s", mv[16]["pos_err_p90"], "max"),
        ("view_yaw_err_p95_deg", report["view"][lag]["yaw_err_p95"], "max"),
        ("view_pitch_err_p95_deg", report["view"][lag]["pitch_err_p95"], "max"),
        ("spotted_agreement", report["spotted"]["agreement"], "min"),
    ]
    report["bounds"] = [
        {"check": n, "value": float(v), "bound": LIVE_BOUNDS[n][0], "kind": k, "met": bool(v <= LIVE_BOUNDS[n][0] if k == "max" else v >= LIVE_BOUNDS[n][0]), "why": LIVE_BOUNDS[n][1]}
        for n, v, k in rows
    ]
    return report


# ---------------------------------------------------------------------------------------
# Combat: stationary sprays and stock-bot duels
# ---------------------------------------------------------------------------------------

FIRE = BUTTONS.index("fire")


def _ego_and_enemy(sn: dict[str, Any], ego_slot: int) -> tuple[dict[str, Any], dict[str, Any] | None]:
    ego = next(p for p in sn["players"] if p["slot"] == ego_slot)
    foes = [p for p in sn["players"] if p["team_num"] in (2, 3) and p["team_num"] != ego["team_num"] and p["health"] > 0]
    return ego, (foes[0] if foes else None)


def spray_summary(ep: LiveEpisode) -> dict[str, Any]:
    """Shots, hits, damage and kill timing of one recorded spray/burst/tap episode."""
    clip = np.array([next(p for p in sn["players"] if p["slot"] == ep.ego_slot)["ammo_clip"] for sn in ep.snapshots])
    shots_per_step = np.clip(-np.diff(clip), 0, None)
    fire_steps = np.flatnonzero(ep.keys[:, FIRE])
    if fire_steps.size == 0:
        raise ValueError(f"{ep.path}: no fire input")
    first = int(fire_steps[0])
    ego0, foe0 = _ego_and_enemy(ep.snapshots[first], ep.ego_slot)
    if foe0 is None:
        raise ValueError(f"{ep.path}: no living enemy when firing starts")
    dist = float(np.linalg.norm([foe0["pos_x"] - ego0["pos_x"], foe0["pos_y"] - ego0["pos_y"], foe0["pos_z"] - ego0["pos_z"]]))
    hits: list[dict[str, Any]] = []
    kill_step = None
    for s, sn in enumerate(ep.snapshots[1:]):
        for ev in sn["events"]:
            if ev.get("event") == "player_hurt" and ev.get("attacker_slot") == ep.ego_slot:
                hits.append({"step": s, "dmg": int(ev["dmg_health"]), "hitgroup": int(ev.get("hitgroup", 0))})
            if ev.get("event") == "player_death" and ev.get("attacker_slot") == ep.ego_slot and kill_step is None:
                kill_step = s
    end = kill_step if kill_step is not None else len(ep.keys) - 1
    return {
        "label": ep.label,
        "weapon_id": ep.weapon_id,
        "distance": dist,
        "shots_until_kill_or_end": int(shots_per_step[first : end + 1].sum()),
        "hits": len(hits),
        "hit_list": hits,
        "kill_steps_after_first_fire": None if kill_step is None else kill_step - first,
        "enemy_armor": float(foe0["armor_value"]),
        # Does the reported view angle move while no mouse input is sent (aim punch visible)?
        "pitch_range_during_fire": float(np.ptp(ep.pitch[first + 1 : end + 2])) if end > first else 0.0,
        "yaw_range_during_fire": float(np.ptp(ep.yaw[first + 1 : end + 2])) if end > first else 0.0,
    }


def live_damage_check(env: FastSimVecEnv, sprays: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Recorded damage of each hit on the frozen bot against the sim's damage formula."""
    exact = within1 = n = 0
    mism: list[dict[str, Any]] = []
    for s in sprays:
        health = 100
        for h in s["hit_list"]:
            if h["hitgroup"] == 0:
                continue
            sim, _ = env.core.damage(s["weapon_id"], s["distance"], h["hitgroup"], int(s["enemy_armor"]), False)
            lethal = h["dmg"] >= health
            health -= h["dmg"]
            if lethal:
                continue  # the event value of a killing hit is not comparable across builds
            n += 1
            exact += sim == h["dmg"]
            within1 += abs(sim - h["dmg"]) <= 1
            if sim != h["dmg"] and len(mism) < 10:
                mism.append({"label": s["label"], "sim": sim, "live": h["dmg"], "hitgroup": h["hitgroup"], "distance": round(s["distance"])})
    if n == 0:
        raise ValueError("no non-lethal hits with a known hitgroup in the spray traces")
    return {"n": n, "exact_rate": exact / n, "within_1_rate": within1 / n, "mismatches": mism}


def sim_spray(scenario: Any, mode: str, n_envs: int = 256, seed: int = 0) -> dict[str, Any]:
    """The recorder's spray policy run in the sim against a frozen bot at the same spawns."""
    from cs2rl.sim.env import PF, FastSimConfig

    env = FastSimVecEnv(
        FastSimConfig(num_envs=n_envs, scenarios=(scenario,), auto_reset=False, seed=seed, params={("bot", "reaction_time"): 1e9, ("bot", "move_mode"): 0})
    )
    env.reset(seed)
    shots = np.zeros(n_envs)
    hits = np.zeros(n_envs)
    kill = np.full(n_envs, -1)
    hitgroups: list[int] = []
    alive = np.ones(n_envs, dtype=bool)
    for step in range(220):
        me, foe = env.players[:, 0], env.players[:, 1]
        dp = np.zeros(n_envs, np.float32)
        dy = np.zeros(n_envs, np.float32)
        buttons = np.zeros((n_envs, 12), np.float32)
        t = step - 28
        if step < 20:
            to = foe[:, PF["pos"] : PF["pos"] + 3] + [0, 0, 46.0] - (me[:, PF["pos"] : PF["pos"] + 3] + [0, 0, 64.0])
            dy = ((np.degrees(np.arctan2(to[:, 1], to[:, 0])) - me[:, PF["yaw"]] + 180.0) % 360.0 - 180.0).astype(np.float32)
            dp = (-np.degrees(np.arctan2(to[:, 2], np.hypot(to[:, 0], to[:, 1]))) - me[:, PF["pitch"]]).astype(np.float32)
        elif t >= 0:
            fire = t < 64 if mode == "spray" else (t % 15 < 3 and t < 150) if mode == "burst" else (t % 12 == 0 and t < 150)
            buttons[:, 7] = float(fire)
        env.step({"delta_pitch": dp, "delta_yaw": dy, "buttons": buttons})
        shots += env.players[:, 0, PF["shots_fired"]] * alive
        for b in np.flatnonzero(alive):
            for row in env.events[b, : env.n_events[b]]:
                if int(row[0]) == 1 and int(row[3]) == 0:
                    hits[b] += 1
                    hitgroups.append(int(row[5]))
                if int(row[0]) == 2 and int(row[3]) == 0:
                    kill[b] = step - 28
                    alive[b] = False
        if not alive.any():
            break
    killed = kill >= 0
    if shots.sum() == 0:
        raise ValueError("sim spray fired no shots")
    return {
        "n": n_envs,
        "kill_rate": float(killed.mean()),
        "shots_until_kill_or_end_mean": float(shots.mean()),
        "hits_mean": float(hits.mean()),
        "kill_steps_median": float(np.median(kill[killed])) if killed.any() else None,
        "kill_steps_p10_p90": [float(np.percentile(kill[killed], 10)), float(np.percentile(kill[killed], 90))] if killed.any() else None,
        "hitgroup_share": {int(g): float(np.mean(np.array(hitgroups) == g)) for g in sorted(set(hitgroups))},
    }


def duel_summary(ep: LiveEpisode) -> dict[str, Any]:
    """Outcome and timing of one recorded duel against a stock bot."""
    first_hurt = death = kill = None
    dmg_taken = dmg_dealt = 0
    for s, sn in enumerate(ep.snapshots[1:]):
        for ev in sn["events"]:
            name = ev.get("event")
            if name == "player_hurt" and ev.get("player_slot") == ep.ego_slot:
                dmg_taken += int(ev["dmg_health"])
                first_hurt = s if first_hurt is None else first_hurt
            if name == "player_hurt" and ev.get("attacker_slot") == ep.ego_slot and ev.get("player_slot") != ep.ego_slot:
                dmg_dealt += int(ev["dmg_health"])
            if name == "player_death" and ev.get("player_slot") == ep.ego_slot and death is None:
                death = s
            if name == "player_death" and ev.get("attacker_slot") == ep.ego_slot and ev.get("player_slot") != ep.ego_slot and kill is None:
                kill = s
    ego0, foe0 = _ego_and_enemy(ep.snapshots[0], ep.ego_slot)
    return {
        "label": ep.label,
        "steps": len(ep.keys),
        "first_hurt_step": first_hurt,
        "death_step": death,
        "kill_step": kill,
        "damage_taken": dmg_taken,
        "damage_dealt": dmg_dealt,
        "enemy_start_dist": None if foe0 is None else float(np.hypot(foe0["pos_x"] - ego0["pos_x"], foe0["pos_y"] - ego0["pos_y"])),
    }
