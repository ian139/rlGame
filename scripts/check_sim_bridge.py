"""Feature-level check of the live-snapshot observation bridge (`cs2rl.sim.bridge`).

Part 1 (sim states): run sim episodes, pass every state through `to_live_snapshot` and the
bridge, and report per feature group how far the bridge's observation is from the sim's own.
Part 2 (live states, optional): run recorded live episodes through the bridge and compare
the enemy-visible feature with the game's own `spotted_by_slots`.

Usage: python scripts/check_sim_bridge.py [--live 'data/live_traces/trace2/duel_*.json.gz']
"""

from __future__ import annotations

import argparse
import glob
import gzip
import json

import numpy as np

from cs2rl.live.protocol import LiveServerSnapshot
from cs2rl.sim.bridge import LiveObsBridge
from cs2rl.sim.env import GF, FastSimConfig, FastSimVecEnv
from cs2rl.sim.scenarios import FULL_ROUND_SCENARIOS

SELF = ["alive", "health", "armor", "helmet", "is_ct", "pos_x", "pos_y", "pos_z", "vel_fwd", "vel_left", "vel_up",
        "sin_yaw", "cos_yaw", "pitch", "grounded", "duck", "clip", "reloading", "inaccuracy*", "vel_modifier*",
        "punch_pitch*", "punch_yaw*", "time", "weapon_speed"]  # fmt: skip
OTHER = ["present", "is_enemy", "alive", "visible", "rel_fwd", "rel_left", "rel_up", "dist", "bearing_sin",
         "bearing_cos", "pitch_to", "facing_sin", "facing_cos", "health", "seen_age", "never_seen",
         "heard_fwd", "heard_left", "heard_age", "never_heard"]  # fmt: skip


def feature_names(max_players: int) -> list[str]:
    names = [f"self.{n}" for n in SELF]
    for k in range(max_players - 1):
        names += [f"other{k}.{n}" for n in OTHER]
    names += [f"sound.{kind}[{i}]" for kind in ("steps", "shots") for i in range(24)]
    return names


def sim_gaps(obs_mode: str, n: int, steps: int, seed: int) -> tuple[np.ndarray, list[str]]:
    cfg = FastSimConfig(num_envs=n, scenarios=FULL_ROUND_SCENARIOS, obs_mode=obs_mode, auto_reset=False, seed=seed, params={("sim", "obs_live_compat"): 1})
    env = FastSimVecEnv(cfg)
    bridge = LiveObsBridge(n, env.max_players, obs_mode=obs_mode)
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed)
    gaps = []
    live = np.ones(n, dtype=bool)
    for step in range(steps + 1):
        snaps = [env.to_live_snapshot(b) for b in range(n)]
        got = bridge.observe(snaps, [0] * n, [step] * n, env.globals[:, GF["max_steps"]].astype(int), [step == 0] * n, [range(env.max_players)] * n)
        gaps.append((got - obs)[live])
        buttons = (rng.random((n, 12)) < 0.3).astype(np.float32)
        buttons[:, [8, 10, 11]] = 0
        obs, _, term, trunc, _ = env.step({"pitch_bin": rng.integers(30, 35, n), "yaw_bin": rng.integers(27, 38, n), "buttons": buttons})
        live &= ~((term | trunc).astype(bool))
        if not live.any():
            break
    return np.concatenate(gaps), feature_names(env.max_players)


def live_check(paths: list[str]) -> dict[str, float]:
    bridge = LiveObsBridge(1, 4, obs_mode="legal")
    agree = total = steps = 0
    finite = True
    for path in paths:
        with gzip.open(path, "rt") as f:
            d = json.load(f)
        ego = int(d["meta"]["ego_slot"])
        snaps = [d["meta"]["reset_snapshot"], *(s["snapshot"] for s in d["steps"])]
        # Scenario participants: the living players standing on the scenario's spawn points.
        spawn_xy = np.array([sp["pos"][:2] for sp in d["meta"]["spawns"]])
        part = [
            p["slot"] for p in snaps[0]["players"]
            if p["player_alive"] and np.min(np.hypot(*(spawn_xy - [p["pos_x"], p["pos_y"]]).T)) < 48.0
        ]
        for i, raw in enumerate(snaps):
            snap = LiveServerSnapshot.from_response({"state": raw, "events": raw["events"]})
            me = next((p for p in snap.players if p.slot == ego), None)
            if me is None or not me.player_alive:
                break
            obs = bridge.observe([snap], [ego], [i], [max(len(snaps), 2)], [i == 0], [part])[0]
            finite &= bool(np.isfinite(obs).all())
            steps += 1
            foes = sorted(p.slot for p in snap.players if p.slot in bridge._slots[0] and p.team_num != me.team_num)
            for k, slot in enumerate(foes):
                foe = next(p for p in snap.players if p.slot == slot)
                if not foe.player_alive:
                    continue
                block = obs[24 + (len(bridge._slots[0]) - 1 - len(foes) + k) * len(OTHER) :][: len(OTHER)]
                total += 1
                agree += bool(block[3] > 0.5) == (ego in foe.spotted_by_slots)
    if total == 0:
        raise SystemExit("no live enemy pairs were checked")
    return {"episodes": len(paths), "steps": steps, "pairs": total, "all_finite": float(finite), "visible_vs_game_spotted_agreement": agree / total}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", nargs="*", default=[])
    ap.add_argument("--envs", type=int, default=32)
    ap.add_argument("--steps", type=int, default=400)
    args = ap.parse_args()
    for mode in ("legal", "privileged"):
        gaps, names = sim_gaps(mode, args.envs, args.steps, seed=5)
        absg = np.abs(gaps)
        print(f"\n[{mode}] sim observation vs bridge observation at the same states: {len(gaps)} states x {gaps.shape[1]} features")
        print(f"  features with any mismatch > 1e-4: {int((absg.max(axis=0) > 1e-4).sum())} of {gaps.shape[1]}")
        order = np.argsort(-absg.mean(axis=0))[:10]
        print("  feature                     mismatch rate   mean |gap|   p99 |gap|   max |gap|")
        for j in order:
            if absg[:, j].max() <= 1e-4:
                continue
            print(f"  {names[j]:<27} {(absg[:, j] > 1e-4).mean():>12.4f} {absg[:, j].mean():>12.5f} {np.percentile(absg[:, j], 99):>11.5f} {absg[:, j].max():>11.5f}")
        groups = {"self": slice(0, 24), "others": slice(24, len(names) - 48), "sound": slice(len(names) - 48, len(names))}
        for g, sl in groups.items():
            print(f"  group {g:<7} states with any mismatch: {(absg[:, sl].max(axis=1) > 1e-4).mean():.4f}")
    paths = sorted(f for g in args.live for f in glob.glob(g))
    if paths:
        print("\n[live] recorded live episodes through the bridge:", json.dumps(live_check(paths)))


if __name__ == "__main__":
    main()
