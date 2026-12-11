#!/usr/bin/env python3
"""Recoil check on one live worker: spray from rest and log where every bullet lands.

For each weapon (AK-47, M4A4) and mode, standing, from rest, one full magazine:
- `none`: hold fire, no mouse movement;
- `teacher`: the scripted teacher's current rule (burst `--burst-on` steps on / `--burst-off` off,
  pitch pulled down by `--recoil-pitch-per-step` x phase within a burst, snapped to the pitch bins);
- `ramp`: hold fire continuously with the same pull-down ramp (phase keeps counting).

The ego stands at a fixed spot looking `--pitch` degrees down at the floor (the bot is frozen and
far away), so every bullet hits something near. The bridge plugin's `bullet_impact` events
(`cs2rl_log_impacts 1`) give each impact point and the shooter's eye position and angles; impact
angles are measured from the eye, pitch positive down as in CS2. Offsets are relative to the eye
angles before the first shot, i.e. how far each bullet lands from where the spray started.

The summary gives, per weapon and mode, the mean offset per shot over repeats, and from the `none`
runs the per-step pitch/yaw pull that would cancel the mean pattern (the corrected rule).

Usage (on the box, fleet running):
  PYTHONPATH=src python scripts/recoil_check.py --worker 0 --repeats 3 --output-json runs/recoil/recoil.json
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("recoil_check")

WEAPONS = {"ak47": "weapon_ak47", "m4a4": "weapon_m4a1"}
MODES = ("none", "teacher", "ramp")
# Ego in the CT spawn area of `dust2_a_long_duel_ct`, turned away from its T; the T is frozen.
EGO_POS = (1420.0, 1280.0, -4.0)
EGO_YAW = 75.0
T_POS = (1120.0, 560.0, 14.0)


def snap_to_centers(value: float, centers: np.ndarray) -> float:
    return float(centers[int(np.argmin(np.abs(np.asarray(centers) - value)))])


def mode_action(mode: str, step: int, *, burst_on: int, burst_off: int, recoil: float,
                pitch_centers: np.ndarray, max_pitch: float = 30.0) -> tuple[bool, float]:
    """(fire, delta pitch) for step `step` (0-based) of a spray under `mode`."""
    if mode == "none":
        return True, 0.0
    if mode == "ramp":
        phase = step
    elif mode == "teacher":
        phase = step % (burst_on + burst_off)
        if phase >= burst_on:
            return False, 0.0
    else:
        raise ValueError(mode)
    if phase == 0:
        return True, 0.0
    return True, snap_to_centers(float(np.clip(recoil * phase, -max_pitch, max_pitch)), pitch_centers)


def impact_angles(eye: list[float], pos: list[float]) -> tuple[float, float]:
    """(pitch down-positive, yaw) in degrees of the ray from `eye` to `pos`."""
    dx, dy, dz = pos[0] - eye[0], pos[1] - eye[1], pos[2] - eye[2]
    return -math.degrees(math.atan2(dz, math.hypot(dx, dy))), math.degrees(math.atan2(dy, dx))


def wrap180(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def shots_from_events(events: list[tuple[int, dict[str, Any]]], ego_slot: int,
                      eye0: tuple[float, float]) -> list[dict[str, float]]:
    """One record per shot (first impact of each tick, nearest the eye) from (step, event) pairs."""
    by_tick: dict[int, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for step, ev in events:
        if ev.get("event") == "bullet_impact" and int(ev.get("player_slot", -1)) == ego_slot and ev.get("eye_pos"):
            by_tick[int(ev["tick"])].append((step, ev))
    shots = []
    for tick in sorted(by_tick):
        step, ev = min(by_tick[tick], key=lambda se: math.dist(se[1]["eye_pos"], se[1]["pos"]))
        ip, iy = impact_angles(ev["eye_pos"], ev["pos"])
        ang = ev.get("angles") or [float("nan"), float("nan")]
        shots.append({
            "tick": tick, "step": step,
            "impact_dp": ip - eye0[0], "impact_dy": wrap180(iy - eye0[1]),
            "eye_dp": float(ang[0]) - eye0[0], "eye_dy": wrap180(float(ang[1]) - eye0[1]),
        })
    return shots


def summarize(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean per-shot pattern per weapon x mode, and the corrected per-step pull from `none` runs."""
    out: dict[str, Any] = {}
    groups: dict[tuple[str, str], list[list[dict[str, float]]]] = defaultdict(list)
    for r in runs:
        groups[(r["weapon"], r["mode"])].append(r["shots"])
    for (weapon, mode), reps in sorted(groups.items()):
        n = max(len(s) for s in reps)
        dp = np.full((len(reps), n), np.nan)
        dy = np.full((len(reps), n), np.nan)
        for i, s in enumerate(reps):
            dp[i, : len(s)] = [x["impact_dp"] for x in s]
            dy[i, : len(s)] = [x["impact_dy"] for x in s]
        err = np.hypot(dp, dy)
        fin = err[np.isfinite(err)]
        entry: dict[str, Any] = {
            "repeats": len(reps),
            "shots_per_repeat": [len(s) for s in reps],
            "mean_impact_dp_per_shot": np.round(np.nanmean(dp, 0), 2).tolist(),
            "mean_impact_dy_per_shot": np.round(np.nanmean(dy, 0), 2).tolist(),
            "offset_p50_deg": round(float(np.percentile(fin, 50)), 2) if fin.size else None,
            "offset_p90_deg": round(float(np.percentile(fin, 90)), 2) if fin.size else None,
            "within_1deg": round(float(np.mean(fin <= 1.0)), 3) if fin.size else None,
            "within_2deg": round(float(np.mean(fin <= 2.0)), 3) if fin.size else None,
        }
        if mode == "none":
            # Pull that cancels the mean pattern: the mouse must move the view by -offset by each shot.
            # Per agent step (from the first firing step), the change in the mean offset of that step's shots.
            steps: dict[int, list[tuple[float, float]]] = defaultdict(list)
            for s in reps:
                if not s:
                    continue
                s0 = s[0]["step"]
                for x in s:
                    steps[int(x["step"]) - s0].append((x["impact_dp"], x["impact_dy"]))
            cum = {k: np.mean(np.asarray(v), 0) for k, v in sorted(steps.items())}
            prev = np.zeros(2)
            pull = []
            for k, c in cum.items():
                pull.append({"phase": k, "pitch": round(float(-(c[0] - prev[0])), 2), "yaw": round(float(-(c[1] - prev[1])), 2),
                             "shots": len(steps[k])})
                prev = c
            entry["corrected_pull_per_step"] = pull
        out[f"{weapon}/{mode}"] = entry
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--weapons", nargs="+", choices=sorted(WEAPONS), default=["ak47", "m4a4"])
    ap.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    ap.add_argument("--pitch", type=float, default=20.0, help="start pitch, degrees down (aim at the floor)")
    ap.add_argument("--host-timescale", type=float, default=0.9)
    ap.add_argument("--burst-on", type=int, default=3)
    ap.add_argument("--burst-off", type=int, default=2)
    ap.add_argument("--recoil-pitch-per-step", type=float, default=0.8)
    ap.add_argument("--settle-steps", type=int, default=10)
    ap.add_argument("--output-json", required=True)
    args = ap.parse_args()

    from cs2rl.live.live_env import _FIRE_BTN_IDX, LiveCS2EnvConfig
    from cs2rl.live.scenarios import CombatScenario, SpawnPoint
    from cs2rl.live.vec_live_env import VectorizedLiveCS2Env, default_worker_specs
    from cs2rl.live.x11_bridge import X11BridgeConfig

    spec = default_worker_specs(args.worker + 1)[args.worker]
    env_cfg = LiveCS2EnvConfig(
        step_hz=16.0, host_timescale=float(args.host_timescale), freezetime=0, round_time_min=1.5,
        round_restart_delay=0.35, terminate_on_ego_death=True, use_combat_scenarios=True, bot_difficulty=0,
    )
    vec = VectorizedLiveCS2Env.from_worker_specs(
        [spec], env_cfg_template=env_cfg,
        bridge_cfg_template=X11BridgeConfig(target_width=448, target_height=252, focus_window_on_reset=True),
    )
    env = vec.envs[0]
    pitch_centers = np.asarray(env.action_space.pitch_centers)
    n_btn = int(env.action_space.config.num_buttons)
    env.server.send_command("cs2rl_log_impacts 1; bot_stop 1; bot_dont_shoot 1; sv_infinite_ammo 0")
    runs: list[dict[str, Any]] = []
    try:
        for weapon in args.weapons:
            for mode in args.modes:
                n_steps = 100 if mode == "teacher" else 60
                for rep in range(args.repeats):
                    scen = CombatScenario(
                        name=f"recoil_{weapon}_{mode}", kind="duel", map_name="de_dust2", ego_team="CT",
                        max_steps=args.settle_steps + n_steps + 20,
                        spawns=(
                            SpawnPoint("CT", EGO_POS, yaw=EGO_YAW, pitch=float(args.pitch), weapon=WEAPONS[weapon]),
                            SpawnPoint("T", T_POS, yaw=-112.0, weapon="weapon_ak47"),
                        ),
                    )
                    env.reset(options={"scenario": scen})
                    env.server.send_command("bot_stop 1; bot_dont_shoot 1")
                    idle = {"delta_pitch": 0.0, "delta_yaw": 0.0, "buttons": np.zeros(n_btn, np.float32), "weapon_class": 0}
                    eye0 = (float("nan"), float("nan"))
                    # env.step does not pace on its own (the vectorized collectors do): hold 16 Hz wall time.
                    dt = 1.0 / float(env_cfg.step_hz)
                    t_next = time.perf_counter()

                    def paced(action: dict[str, Any]) -> tuple[Any, ...]:
                        nonlocal_t = max(0.0, t_next - time.perf_counter())
                        time.sleep(nonlocal_t)
                        return env.step(action)

                    for _ in range(args.settle_steps):
                        paced(idle)
                        t_next += dt
                    snap = env.server.get_state(drain=True)
                    ego = next((p for p in snap.players if int(p.slot) == int(env._ego_slot)), None)
                    if ego is not None:
                        eye0 = (float(ego.pitch), float(ego.yaw))
                    events: list[tuple[int, dict[str, Any]]] = []
                    for k in range(n_steps):
                        fire, dp = mode_action(mode, k, burst_on=args.burst_on, burst_off=args.burst_off,
                                               recoil=args.recoil_pitch_per_step, pitch_centers=pitch_centers)
                        btn = np.zeros(n_btn, np.float32)
                        btn[_FIRE_BTN_IDX] = 1.0 if fire else 0.0
                        _, _, term, trunc, info = paced({"delta_pitch": dp, "delta_yaw": 0.0, "buttons": btn, "weapon_class": 0})
                        t_next += dt
                        events.extend((k, ev) for ev in info.get("events", ()))
                        if term or trunc:
                            break
                    paced(idle)
                    shots = shots_from_events(events, int(env._ego_slot), eye0)
                    runs.append({"weapon": weapon, "mode": mode, "repeat": rep, "eye0": list(eye0), "shots": shots})
                    logger.info("%s %s rep %d: %d shots, last offset %s", weapon, mode, rep, len(shots),
                                (round(shots[-1]["impact_dp"], 2), round(shots[-1]["impact_dy"], 2)) if shots else None)
    finally:
        try:
            env.server.send_command("cs2rl_log_impacts 0; bot_stop 0; bot_dont_shoot 0")
        finally:
            vec.close()

    report = {"args": vars(args), "summary": summarize(runs), "runs": runs}
    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    for key, s in report["summary"].items():
        logger.info("%s: shots %s, offset p50/p90 %s/%s deg, within 2 deg %s", key, s["shots_per_repeat"],
                    s["offset_p50_deg"], s["offset_p90_deg"], s["within_2deg"])


if __name__ == "__main__":
    main()
