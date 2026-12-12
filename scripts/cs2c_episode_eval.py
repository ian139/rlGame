#!/usr/bin/env python3
"""Episode statistics of a VisualActionPolicy in cs2.c, per match mode (which mode looks like our live eval?).

Runs waves of `--envs` episodes without auto-reset: every env plays until its episode ends (or the
mode's step cap), the final `CS2EnvState`s are read (winner, end reason, the agent's kills, deaths,
damage), then all envs reset. Decoding is the eval decoder (`decode_eval_action`: greedy aim, fire at
0.35, combat heads masked); `--jpeg-quality` adds a JPEG round trip (default none: v2 trains and
deploys on raw frames).

Reports per mode: episode length distribution (steps and seconds at 16 Hz), win rate, end reasons,
kills / deaths / damage per episode, the built-in reward, and how often the nearest enemy is in line
of sight at spawn (privileged obs feature 22), and the behaviour block of `cs2rl.cs2c.episodes.Behaviour`
(reaction, engagement distance, peeks, aim error on shots, speed when firing).

Mode 5 plays `--scenario-set` (a live eval set) or `--scenario-names` (any scenarios of the bank,
e.g. ones held out of training).

Usage (GPU node):
  PYTHONPATH=src python scripts/cs2c_episode_eval.py --lib $WS/cs2c_builds/p0002/sm86/libcs2.so \
      --map $WS/cs2c_assets/cache/de_dust2.cs2map --ckpt $WS/cs2c_rl/ckpt/v2_best.pt \
      --offsets $WS/cs2c_rl/state_offsets.json --modes 0 4 2 --envs 128 --waves 2 --out $WS/cs2c_rl/episodes
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from cs2rl.cs2c.env import CS2CEnvConfig, CS2CVecEnv
from cs2rl.cs2c.episodes import MAX_TICKS, run_episodes
from cs2rl.live.ppo import load_stage2_actor


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lib", required=True)
    ap.add_argument("--map", required=True)
    ap.add_argument("--ckpt", required=True, help="VisualActionPolicy checkpoint (the base, e.g. v2)")
    ap.add_argument("--policy-state", default=None, help="a train_cs2c_ppo.py checkpoint whose policy state replaces the base's")
    ap.add_argument("--offsets", required=True, help="tools/cs2c/state_offsets output for this cs2.c build")
    ap.add_argument("--modes", type=int, nargs="+", default=[0, 4, 2])
    ap.add_argument("--envs", type=int, default=128)
    ap.add_argument("--waves", type=int, default=2)
    ap.add_argument("--backend", default="cuda_fast")
    ap.add_argument("--jpeg-quality", type=int, default=None)
    ap.add_argument("--scenario-set", default="v2.1", help="live eval set for mode 5 (patch 0003)")
    ap.add_argument("--scenario-names", nargs="+", default=None, help="mode-5 scenarios by name (overrides --scenario-set)")
    ap.add_argument("--skills", nargs="+", default=["12:24:0.35:1:0"],
                    help="mode-5 bot skills to sweep, each react_min:react_max:aim_gain:jitter_scale:grenades")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    off = json.loads(Path(args.offsets).read_text())
    dev = torch.device("cuda")
    policy, _ = load_stage2_actor(args.ckpt, device=dev, freeze_backbone=True)
    if args.policy_state:
        policy.load_state_dict(torch.load(args.policy_state, map_location="cpu", weights_only=False)["policy"])
    report: dict = {"gpu": torch.cuda.get_device_name(0), "ckpt": args.ckpt, "policy_state": args.policy_state,
                    "scenario_names": args.scenario_names, "modes": {}}  # fmt: skip
    runs = [(m, sk) for m in args.modes for sk in (args.skills if m == 5 else [None])]
    for mode, skill in runs:
        env = CS2CVecEnv(CS2CEnvConfig(lib_path=args.lib, map_path=args.map, num_envs=args.envs, mode=0 if mode == 5 else mode,
                                       backend=args.backend, draw_players=True, draw_viewmodel=True), device=dev)  # fmt: skip
        if int(env.lib.cs2_wm_env_state_bytes()) != off["env_bytes"]:
            raise RuntimeError("state_offsets.json does not match this libcs2 build")
        if mode == 5:
            from cs2rl.live.scenarios import (
                EVAL_SET_V2_1_SCENARIO_NAMES,
                EVAL_SET_V2_SCENARIO_NAMES,
                resolve_scenarios,
            )

            names = args.scenario_names or (
                EVAL_SET_V2_1_SCENARIO_NAMES if args.scenario_set == "v2.1" else EVAL_SET_V2_SCENARIO_NAMES
            )
            scen = list(resolve_scenarios(list(names)))
            rmin, rmax, gain, jit, gren = skill.split(":")
            env.set_scenarios(scen, seed=5000, bot_skill=(int(rmin), int(rmax), float(gain), float(jit), bool(int(gren))))
            cap = max(sc.max_steps for sc in scen) + 8
        else:
            cap = MAX_TICKS[mode] * 16 + 8
        agg = run_episodes(policy, env, off, waves=args.waves, cap=cap, seed0=1000 * mode, jpeg_quality=args.jpeg_quality)
        env.close()
        key = str(mode) if skill is None else f"{mode}@{skill}"
        report["modes"][key] = agg
        print(json.dumps({"mode": key, **agg}), flush=True)
    (out / "episodes.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
