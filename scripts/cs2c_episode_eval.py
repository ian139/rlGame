#!/usr/bin/env python3
"""Episode statistics of a VisualActionPolicy in cs2.c, per match mode (which mode looks like our live eval?).

Runs waves of `--envs` episodes without auto-reset: every env plays until its episode ends (or the
mode's step cap), the final `CS2EnvState`s are read (winner, end reason, the agent's kills, deaths,
damage), then all envs reset. Decoding is the eval decoder (`decode_eval_action`: greedy aim, fire at
0.35, combat heads masked), with the deploy JPEG q50 round trip, so numbers compare with `eval_ab`.

Reports per mode: episode length distribution (steps and seconds at 16 Hz), win rate, end reasons,
kills / deaths / damage per episode, the built-in reward, and how often the nearest enemy is in line
of sight at spawn (privileged obs feature 22).

Usage (GPU node):
  PYTHONPATH=src python scripts/cs2c_episode_eval.py --lib $WS/cs2c_builds/p0002/sm86/libcs2.so \
      --map $WS/cs2c_assets/cache/de_dust2.cs2map --ckpt $WS/cs2c_rl/ckpt/v2_best.pt \
      --offsets $WS/cs2c_rl/state_offsets.json --modes 0 4 2 --envs 128 --waves 2 --out $WS/cs2c_rl/episodes
"""

from __future__ import annotations

import argparse
import json
import struct
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from cs2rl.cs2c.actions import ActionMapper
from cs2rl.cs2c.env import CS2CEnvConfig, CS2CVecEnv
from cs2rl.cs2c.visual import jpeg_round_trip
from cs2rl.live.ppo import decode_eval_action, load_stage2_actor

CTX = 16
MAX_TICKS = {0: 30, 1: 60, 2: 115, 3: 60, 4: 115}  # seconds per mode (src/game/tick.cuh); 5 = scenario lengths
REASONS = {0: "none", 1: "elimination", 2: "bomb_exploded", 3: "bomb_defused", 4: "time"}


def parse_states(raw: bytes, n: int, off: dict) -> list[dict]:
    out = []
    eb = off["env_bytes"]
    for i in range(n):
        b = i * eb
        ci = struct.unpack_from("<i", raw, b + off["controlled_idx"])[0]
        p = b + off["players"] + ci * off["player_bytes"]
        out.append({
            "done": raw[b + off["done"]],
            "winner": raw[b + off["winner"]],
            "reason": raw[b + off["round_win_reason"]],
            "tick": struct.unpack_from("<i", raw, b + off["tick"])[0],
            "team": raw[p + off["p_team"]],
            "alive": raw[p + off["p_alive"]],
            "kills": struct.unpack_from("<h", raw, p + off["p_kills"])[0],
            "deaths": struct.unpack_from("<h", raw, p + off["p_deaths"])[0],
            "damage": struct.unpack_from("<f", raw, p + off["p_damage_dealt"])[0],
            "hp": struct.unpack_from("<h", raw, p + off["p_hp"])[0],
        })  # fmt: skip
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lib", required=True)
    ap.add_argument("--map", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--offsets", required=True, help="tools/cs2c/state_offsets output for this cs2.c build")
    ap.add_argument("--modes", type=int, nargs="+", default=[0, 4, 2])
    ap.add_argument("--envs", type=int, default=128)
    ap.add_argument("--waves", type=int, default=2)
    ap.add_argument("--backend", default="cuda_fast")
    ap.add_argument("--scenario-set", default="v2.1", help="live eval set for mode 5 (patch 0003)")
    ap.add_argument("--skills", nargs="+", default=["20:36:0.35:1:1"],
                    help="mode-5 bot skills to sweep, each react_min:react_max:aim_gain:jitter_scale:grenades")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    off = json.loads(Path(args.offsets).read_text())
    dev = torch.device("cuda")
    policy, _ = load_stage2_actor(args.ckpt, device=dev, freeze_backbone=True)
    policy.eval()
    mapper = ActionMapper(device=dev)
    report: dict = {"gpu": torch.cuda.get_device_name(0), "ckpt": args.ckpt, "modes": {}}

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

            names = EVAL_SET_V2_1_SCENARIO_NAMES if args.scenario_set == "v2.1" else EVAL_SET_V2_SCENARIO_NAMES
            scen = list(resolve_scenarios(list(names)))
            rmin, rmax, gain, jit, gren = skill.split(":")
            env.set_bot_skill(int(rmin), int(rmax), float(gain), float(jit), bool(int(gren)))
            env.set_scenarios(scen, seed=5000)
            cap = max(sc.max_steps for sc in scen) + 8
        else:
            cap = MAX_TICKS[mode] * 16 + 8
        eps: list[dict] = []
        for wave in range(args.waves):
            obs = env.reset(seed=1000 * mode + wave)
            los0 = (obs["priv"][:, 22] > 0.5).float().cpu().numpy()
            ring = torch.zeros((args.envs, CTX, policy.cfg.d_model), device=dev)
            valid = torch.zeros((args.envs, CTX), dtype=torch.bool, device=dev)
            length = torch.zeros(args.envs, dtype=torch.long, device=dev)
            ret = torch.zeros(args.envs, device=dev)
            ended = torch.zeros(args.envs, dtype=torch.bool, device=dev)
            for _ in range(cap):
                rgb = jpeg_round_trip(obs["rgb"], 50)
                with torch.no_grad():
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        feat, _ = policy.encode_frames(rgb.permute(0, 3, 1, 2))
                    ring = torch.roll(ring, -1, dims=1)
                    valid = torch.roll(valid, -1, dims=1)
                    ring[:, -1], valid[:, -1] = feat.float(), True
                    outs = policy.forward_from_frame_features(ring, valid_frames=valid)
                    last = {k: v[:, -1] for k, v in outs.items() if torch.is_tensor(v) and v.ndim >= 2}
                    act = decode_eval_action(last, aim_deterministic=True, fire_threshold=0.35)
                obs = env.step(mapper(act["pitch_bin"], act["yaw_bin"], act["buttons"]), auto_reset=False)
                live = ~ended
                ret += obs["reward"] * live
                length += live.long()
                ended |= obs["done"].bool()
                if bool(ended.all()):
                    break
            states = parse_states(env.read_states(), args.envs, off)
            for i, st in enumerate(states):
                st.update(length=int(length[i]), ret=float(ret[i]), los_at_spawn=float(los0[i]),
                          win=int(st["winner"] == st["team"] + 1), finished=int(bool(ended[i])))  # fmt: skip
                eps.append(st)
        env.close()
        lens = np.array([e["length"] for e in eps], dtype=float)
        agg = {
            "episodes": len(eps),
            "finished_frac": float(np.mean([e["finished"] for e in eps])),
            "length_steps": {q: float(np.percentile(lens, q)) for q in (10, 25, 50, 75, 90)} | {"mean": float(lens.mean())},
            "length_sec_median": float(np.median(lens) / 16.0),
            "win_rate": float(np.mean([e["win"] for e in eps])),
            "agent_died_frac": float(np.mean([1 - e["alive"] for e in eps])),
            "end_reasons": dict(Counter(REASONS.get(e["reason"], str(e["reason"])) for e in eps)),
            "kills_mean": float(np.mean([e["kills"] for e in eps])),
            "deaths_mean": float(np.mean([e["deaths"] for e in eps])),
            "damage_mean": float(np.mean([e["damage"] for e in eps])),
            "return_mean": float(np.mean([e["ret"] for e in eps])),
            "enemy_los_at_spawn_frac": float(np.mean([e["los_at_spawn"] for e in eps])),
            "agent_team_ct_frac": float(np.mean([e["team"] for e in eps])),
        }
        key = str(mode) if skill is None else f"{mode}@{skill}"
        report["modes"][key] = agg
        print(json.dumps({"mode": key, **agg}), flush=True)
    (out / "episodes.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
