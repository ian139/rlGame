"""Measure fast-simulator throughput (env-steps per second) at several batch sizes.

One env-step = one 16 Hz step = 4 server ticks for every player in the env, including
movement on the Dust2 collision mesh, weapons, hitscan, line of sight, rewards and
observations. Actions are random (movement keys, small view deltas, some firing) so the
physics, combat and reset paths are all exercised; the script asserts that they were.

Usage: python scripts/bench_fast_sim.py [--batch 256 1024 4096 16384] [--steps 300]
       RAYON_NUM_THREADS=1 python scripts/bench_fast_sim.py   (single-thread figure)
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from cs2rl.sim.assets import load_collision_mesh
from cs2rl.sim.env import GF, PF, FastSimConfig, FastSimVecEnv


def random_actions(rng: np.random.Generator, b: int, n_sets: int = 16) -> list[dict[str, np.ndarray]]:
    """A few pre-generated action batches so action generation stays out of the timing."""
    sets = []
    for _ in range(n_sets):
        buttons = np.zeros((b, 12), dtype=np.float32)
        buttons[:, 0] = rng.random(b) < 0.6  # forward
        buttons[:, 2] = rng.random(b) < 0.2  # left
        buttons[:, 3] = rng.random(b) < 0.2  # right
        buttons[:, 4] = rng.random(b) < 0.03  # jump
        buttons[:, 5] = rng.random(b) < 0.05  # duck
        buttons[:, 7] = rng.random(b) < 0.3  # fire
        sets.append(
            {
                "pitch_bin": rng.integers(28, 37, size=b),
                "yaw_bin": rng.integers(24, 41, size=b),
                "buttons": buttons,
            }
        )
    return sets


def bench(b: int, steps: int, warmup: int, scenario_names: tuple[str, ...] | None, mesh) -> dict[str, float]:
    env = FastSimVecEnv(FastSimConfig(num_envs=b, scenario_names=scenario_names, seed=1), mesh=mesh)
    env.reset()
    acts = random_actions(np.random.default_rng(0), b)
    start_pos = env.players[:, 0, PF["pos"] : PF["pos"] + 3].copy()
    for i in range(warmup):
        env.step(acts[i % len(acts)])
    episodes = 0
    events = 0
    shots = 0.0
    moved = 0.0
    t0 = time.perf_counter()
    for i in range(steps):
        _, _, term, trunc, _ = env.step(acts[i % len(acts)])
        episodes += int(term.sum()) + int(trunc.sum())
        events += int(env.n_events.sum())
        shots += float(env.players[:, :, PF["shots_fired"]].sum())
    dt = time.perf_counter() - t0
    moved = float(np.abs(env.players[:, 0, PF["pos"] : PF["pos"] + 3] - start_pos).max())
    players = float(env.globals[:, GF["num_players"]].mean())
    # Non-vacuous: the benchmark must have moved players, fired shots, hit and reset.
    if not (moved > 1.0 and shots > 0 and events > 0 and episodes > 0):
        raise RuntimeError(f"benchmark did not exercise the sim: moved={moved} shots={shots} events={events} episodes={episodes}")
    if float(env.globals[:, GF["events_dropped"]].sum()) != 0:
        raise RuntimeError("event buffer overflowed during the benchmark")
    return {
        "batch": b,
        "env_steps_per_sec": b * steps / dt,
        "player_ticks_per_sec": b * steps * 4 * players / dt,
        "ms_per_batch_step": 1000 * dt / steps,
        "mean_players": players,
        "episodes_finished": episodes,
        "events": events,
        "shots": shots,
        "realtime_factor_per_env": (b * steps / dt) / 16.0 / b,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, nargs="+", default=[256, 1024, 4096, 16384])
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--kind", choices=["duel", "skirmish", "all"], default="all")
    ap.add_argument("--json", type=str, default=None)
    args = ap.parse_args()

    from cs2rl.sim.env import default_sim_scenarios

    names = None
    if args.kind != "all":
        names = tuple(s.name for s in default_sim_scenarios() if s.kind == args.kind)
    mesh = load_collision_mesh()
    threads = os.environ.get("RAYON_NUM_THREADS", f"default ({os.cpu_count()} cpus)")
    print(f"mesh: {len(mesh.triangles)} triangles from {mesh.source}; rayon threads: {threads}; scenarios: {args.kind}")
    rows = [bench(b, args.steps, args.warmup, names, mesh) for b in args.batch]
    for r in rows:
        print(
            f"B={r['batch']:>6}  {r['env_steps_per_sec']:>12,.0f} env-steps/s  "
            f"{r['player_ticks_per_sec']:>13,.0f} player-ticks/s  {r['ms_per_batch_step']:>7.2f} ms/step  "
            f"{r['realtime_factor_per_env']:>7.1f}x realtime/env  players={r['mean_players']:.2f} "
            f"episodes={r['episodes_finished']} shots={r['shots']:.0f} events={r['events']}"
        )
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"threads": threads, "kind": args.kind, "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
