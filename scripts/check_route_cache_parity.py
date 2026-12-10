#!/usr/bin/env python3
"""Parity of the A* path cache (`sim.route_cache`): two identical simulations, cache off and on.

Same seed, same scenarios (full rounds, eval set v2, search scenarios), every opponent kind
(scripted v1-v4, the holder, the fitted bot, an option-policy league member choosing random
options), teammates scripted v4, and an ego driven by scripted v4 under random options. Every
step compares the full observation of every player, the player state, rewards, done flags and
the ego's and opponents' actions; any difference fails. Prints the step time of each.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from cs2rl.sim.env import FastSimConfig
from cs2rl.sim.opponents import OpponentPoolEnv
from cs2rl.sim.options import EXTRA, N_ENGAGE, N_MOVE, N_TARGET
from cs2rl.sim.scenarios import EVAL_V2_SCENARIOS, FULL_ROUND_SCENARIOS, SEARCH_TRAIN_SCENARIOS
from cs2rl.sim.scripted_teacher import ScriptedTeacherConfig, scripted_action


class RandomOptions:
    """A league member that picks options at random from its own generator (same draws in both sims)."""

    def __init__(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def choose(self, obs: np.ndarray, extra: np.ndarray):
        assert extra.shape[1] == EXTRA
        n = len(obs)
        return self.rng.integers(0, N_MOVE, n), self.rng.integers(0, N_ENGAGE, n), self.rng.integers(0, N_TARGET, n)


def make(n: int, seed: int, cache: bool) -> OpponentPoolEnv:
    from cs2rl.sim.options import OptionMember

    params = {
        ("sim", "obs_live_compat"): 1.0, ("sim", "obs_nav_hint"): 2.0, ("sim", "obs_aim_hint"): 2.0,
        ("sim", "spawn_jitter_pos"): 32.0, ("sim", "spawn_jitter_yaw"): 20.0, ("sim", "route_cache"): float(cache),
    }  # fmt: skip
    scenarios = (*FULL_ROUND_SCENARIOS, *EVAL_V2_SCENARIOS, *SEARCH_TRAIN_SCENARIOS)
    shares = {"fitted": 1, "scripted_v1": 1, "scripted_v2": 1, "scripted_v3": 1, "scripted_v4": 1, "scripted_v4_hold": 1, "league": 1}
    env = OpponentPoolEnv(
        FastSimConfig(num_envs=n, scenarios=scenarios, obs_mode="legal", seed=seed, params=params, retakes_as_elimination=True),
        shares, teammates="scripted_v4", seed=seed, hold_start_share=0.5, search_scenarios=tuple(s.name for s in SEARCH_TRAIN_SCENARIOS),
    )  # fmt: skip
    member = RandomOptions(seed + 1)
    member.__class__ = type("RandomMember", (RandomOptions, OptionMember), {})
    env.set_league([member])
    return env


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, default=2048)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    a, b = make(args.envs, args.seed, False), make(args.envs, args.seed, True)
    a.reset(args.seed)
    b.reset(args.seed)
    v4 = ScriptedTeacherConfig(aim_height=61.0, version=4)
    rng = np.random.default_rng(args.seed + 2)
    times = [0.0, 0.0]
    episodes = 0
    for step in range(args.steps):
        opts = {"move": rng.integers(0, N_MOVE, args.envs), "hold_fire": rng.random(args.envs) < 0.3, "target_rank": rng.integers(0, 2, args.envs)}
        acts = []
        for k, env in enumerate((a, b)):
            t = time.time()
            act = scripted_action(env, v4, opts)
            out = env.step({x: act[x] for x in ("delta_pitch", "delta_yaw", "buttons")})
            times[k] += time.time() - t
            acts.append((act, out))
        (aa, (_, ra, ta, ua, _)), (ab, (_, rb, tb, ub, _)) = acts
        for name, x, y in (
            ("ego action", np.concatenate([aa["delta_yaw"], aa["delta_pitch"], aa["buttons"].ravel()]), np.concatenate([ab["delta_yaw"], ab["delta_pitch"], ab["buttons"].ravel()])),
            ("observations", a.obs_all, b.obs_all), ("players", a.players, b.players), ("globals", a.globals, b.globals),
            ("other players' actions", np.concatenate([a._d_yaw.ravel(), a._d_pitch.ravel(), a._buttons.ravel()]), np.concatenate([b._d_yaw.ravel(), b._d_pitch.ravel(), b._buttons.ravel()])),
            ("rewards", ra, rb), ("terminated", ta, tb), ("truncated", ua, ub),
        ):  # fmt: skip
            if not np.array_equal(x, y):
                raise SystemExit(f"MISMATCH at step {step}: {name} differ in {int(np.sum(x != y))} values")
        episodes += int((ta | ua).sum())
    print(f"PARITY OK: {args.steps} steps x {args.envs} envs, {episodes:,} episodes, bit-for-bit equal")
    print(f"step time without cache {1000 * times[0] / args.steps:.0f} ms, with cache {1000 * times[1] / args.steps:.0f} ms ({times[0] / times[1]:.2f}x)")


if __name__ == "__main__":
    main()
