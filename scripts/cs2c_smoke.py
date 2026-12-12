#!/usr/bin/env python3
"""cs2.c harness smoke test and throughput on one GPU (Unity A40), on the synthetic arena.

1. Creates `CS2CVecEnv` (players and viewmodel on only with `--draw-players` and a real model pack).
2. Sign check of cs2.c's raw action units: one step of delta_yaw +10, delta_pitch +5 must change the own
   yaw by -10 (cs2.c turns right; `ActionMapper` negates our left-positive yaw) and pitch by +5 (down).
3. Throughput, frames/s = envs x steps / s, for: env only; env + JPEG q50; env + JPEG + the v2 policy
   (DINOv2 encode of every frame, 16-frame temporal head, factorized sampling, action mapping).
4. Saves a few frames as PNG for a visual check.

Usage (on a GPU node):
  PYTHONPATH=src python scripts/cs2c_smoke.py --lib $WS/cs2.c/out/bin/libcs2.so \
      --map $WS/cs2c_rl/arena/synthetic_arena.cs2map --ckpt runs/live_dagger_v2/best.pt --out $WS/cs2c_rl/smoke
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from cs2rl.cs2c.actions import ActionMapper
from cs2rl.cs2c.env import CS2CEnvConfig, CS2CVecEnv
from cs2rl.cs2c.visual import jpeg_round_trip


def own_angles(legal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(yaw deg, pitch deg) of the controlled player from the legal obs (sin/cos yaw at 6/7, pitch/90 at 8)."""
    yaw = torch.rad2deg(torch.atan2(legal[:, 6], legal[:, 7]))
    return yaw, legal[:, 8] * 90.0


def wrap180(x: torch.Tensor) -> torch.Tensor:
    return (x + 180.0) % 360.0 - 180.0


def timed(fn, steps: int) -> float:
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(steps):
        fn()
    torch.cuda.synchronize()
    return time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lib", required=True)
    ap.add_argument("--map", required=True)
    ap.add_argument("--ckpt", default=None, help="VisualActionPolicy checkpoint for the end-to-end figure")
    ap.add_argument("--envs", type=int, nargs="+", default=[64, 256])
    ap.add_argument("--backends", nargs="+", default=["native", "cuda_fast"])
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--draw-players", action="store_true", help="players and viewmodel on (needs a real model pack)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    report: dict = {"gpu": torch.cuda.get_device_name(0), "runs": []}

    policy = None
    if args.ckpt:
        from cs2rl.live.ppo import load_stage2_actor, sample_factorized_action

        policy, _ = load_stage2_actor(args.ckpt, device=dev, freeze_backbone=True)
        policy.eval()
    mapper = ActionMapper(device=dev)

    for backend in args.backends:
        for n in args.envs:
            cfg = CS2CEnvConfig(lib_path=args.lib, map_path=args.map, num_envs=n, backend=backend,
                                draw_players=args.draw_players, draw_viewmodel=args.draw_players)  # fmt: skip
            env = CS2CVecEnv(cfg, device=dev)
            obs = env.reset(seed=1)
            rec: dict = {"backend": backend, "envs": n}
            # Sign check: one step of +10 deg yaw (left) and +5 deg pitch (down), standing still.
            y0, p0 = own_angles(obs["legal"].clone())
            a = torch.zeros((n, 6), device=dev)
            a[:, 2], a[:, 3] = 10.0, 5.0  # raw cs2.c units: delta_yaw +10 turns right, delta_pitch +5 down
            o = env.step(a)
            y1, p1 = own_angles(o["legal"])
            alive = o["done"] == 0
            rec["sign_dyaw_median"] = float(wrap180(y1 - y0)[alive].median())
            rec["sign_dpitch_median"] = float((p1 - p0)[alive].median())
            if backend == args.backends[0] and n == args.envs[0]:
                from torchvision.io import write_png

                for i in range(min(4, n)):
                    write_png(o["rgb"][i].permute(2, 0, 1).cpu(), str(out / f"frame_{backend}_{i}.png"))

            zero = torch.zeros((n, 6), device=dev)
            rec["env_fps"] = n * args.steps / timed(lambda: env.step(zero), args.steps)
            rec["env_jpeg_fps"] = n * args.steps / timed(lambda: jpeg_round_trip(env.step(zero)["rgb"], 50), args.steps)
            if policy is not None:
                d = policy.cfg.d_model
                ring = torch.zeros((n, 16, d), device=dev)
                valid = torch.zeros((n, 16), dtype=torch.bool, device=dev)
                act = torch.zeros((n, 6), device=dev)

                def full_step() -> None:
                    nonlocal ring, valid, act
                    o = env.step(act)
                    rgb = jpeg_round_trip(o["rgb"], 50)
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        feat, _ = policy.encode_frames(rgb.permute(0, 3, 1, 2))
                        ring = torch.roll(ring, -1, dims=1)
                        valid = torch.roll(valid, -1, dims=1)
                        ring[:, -1], valid[:, -1] = feat.float(), True
                        done = o["done"].bool()
                        ring[done], valid[done] = 0.0, False
                        outs = policy.forward_from_frame_features(ring, valid_frames=valid)
                        last = {k: v[:, -1] for k, v in outs.items() if torch.is_tensor(v) and v.ndim >= 2}
                        action, _ = sample_factorized_action(last, combat_action_mask=True)
                    act = mapper(action["pitch_bin"], action["yaw_bin"], action["buttons"])

                rec["end_to_end_fps"] = n * args.steps / timed(full_step, args.steps)
                rec["gpu_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
            report["runs"].append(rec)
            print(json.dumps(rec), flush=True)
            env.close()
            torch.cuda.empty_cache()
    ok = all(math.isfinite(r["sign_dyaw_median"]) for r in report["runs"])
    report["signs_ok"] = ok and all(abs(r["sign_dyaw_median"] + 10.0) < 1.0 and abs(r["sign_dpitch_median"] - 5.0) < 1.0 for r in report["runs"])
    (out / "smoke.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({"signs_ok": report["signs_ok"]}))


if __name__ == "__main__":
    main()
