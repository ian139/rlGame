#!/usr/bin/env python3
"""Render real de_dust2 frames through cs2.c's C API and check players and the viewmodel are drawn.

Loads the compiled `.cs2map` (the model pack `cs2_models.cs2mdl` sits next to it) with `CS2CVecEnv` at our
capture settings (448 x 252, horizontal FOV 106.26 deg, no HUD), comp 5v5 mode, steps the bots a little with
zero actions, then renders each env three times on the same state: everything on, players off, viewmodel off.
Pixels that change between those renders are player and viewmodel pixels; the frame with the most player
pixels is saved as the sample, plus a grid of all envs and a JSON summary.

Usage (GPU node):
  PYTHONPATH=src python scripts/cs2c_render_sample.py --lib $WS/cs2c_rl/lib/libcs2_f871e70.so \
      --map $WS/cs2c_assets/cache/de_dust2.cs2map --out $WS/cs2c_assets/render
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from cs2rl.cs2c.env import CS2CEnvConfig, CS2CVecEnv


def changed(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """[N] count of pixels whose RGB differs by more than 8 in any channel."""
    return ((a.int() - b.int()).abs().amax(dim=-1) > 8).flatten(1).sum(dim=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True)
    ap.add_argument("--map", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--mode", type=int, default=2, help="cs2.c mode (types.h: 2 = comp 5v5)")
    ap.add_argument("--steps", type=int, default=24, help="zero-action decisions (4 ticks each) before rendering")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cfg = CS2CEnvConfig(lib_path=args.lib, map_path=args.map, num_envs=args.envs, mode=args.mode, seed=args.seed)
    env = CS2CVecEnv(cfg)
    env.reset(args.seed)
    act = torch.zeros((env.n, 6), dtype=torch.float32, device=env.device)
    for _ in range(args.steps):
        env.step(act)

    s = env._stream()

    def render(viewmodel: bool, players: bool) -> torch.Tensor:
        env.lib.cs2_wm_set_render_flags(env.handle, int(viewmodel), int(players), int(cfg.shadows))
        env._check(env.lib.cs2_wm_render_into(env.handle, env.rgb.data_ptr(), None, s), "render_into")
        torch.cuda.synchronize()
        return env.rgb.clone()

    full = render(True, True)
    no_players = render(True, False)
    no_vm = render(False, True)
    player_px = changed(full, no_players).cpu()
    vm_px = changed(full, no_vm).cpu()
    env.close()

    frames = full.cpu().numpy()
    best = int(torch.argmax(player_px))
    Image.fromarray(frames[best]).save(out / "de_dust2_sample.png")
    h, w = frames.shape[1:3]
    cols = 4
    rows = (len(frames) + cols - 1) // cols
    grid = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
    for i, f in enumerate(frames):
        grid[(i // cols) * h : (i // cols + 1) * h, (i % cols) * w : (i % cols + 1) * w] = f
    Image.fromarray(grid).save(out / "de_dust2_grid.png")
    summary = {
        "map": args.map,
        "size": [w, h],
        "fov_deg": cfg.fov_deg,
        "mode": args.mode,
        "envs": env.n,
        "steps": args.steps,
        "player_pixels": player_px.tolist(),
        "viewmodel_pixels": vm_px.tolist(),
        "envs_with_players": int((player_px > 50).sum()),
        "envs_with_viewmodel": int((vm_px > 500).sum()),
        "sample_env": best,
        "mean_rgb": frames.reshape(-1, 3).mean(0).round(1).tolist(),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
