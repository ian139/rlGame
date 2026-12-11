#!/usr/bin/env python3
"""Stage B of the perception labels: the aim point by the sim's own rule (`SimCore.visible_points`).

Runs in an environment with the sim extension (`cs2rl_sim_core`) and the main branch's `cs2rl.sim`
on `PYTHONPATH`; the numpy-only geometry module (`src/cs2rl/data/perception_labels.py` of this repo)
is loaded by path, so the two source trees never mix. Reads each shard's `perception_raw.npz`
(stage A) and writes `perception.npz`, aligned `(window, step, slot)`:

  aim_clear     the player has a body point in clear sight from the eye (sim rule, Dust II mesh)
  aim_kind      0 head, 1 chest, 2 knees, 3 edge point (shoulder/side), -1 none clear
  aim_yaw, aim_pitch, aim_dist, aim_height    offsets (deg; yaw left +, pitch down +), eye-to-point
                distance (u), point height relative to the eye (u); head point when none is clear
  in_view       aim_clear and the point inside the frame's field of view
  is_enemy, is_teammate   alive, present, not the POV itself
  p00, p11      the frame's projection scale (zoom)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

from cs2rl.sim.env import FastSimConfig, FastSimVecEnv


def _load_geometry(path: Path):
    spec = importlib.util.spec_from_file_location("perception_labels", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sim_core():
    env = FastSimVecEnv(FastSimConfig(num_envs=1, obs_mode="legal", seed=0))
    core = env.core
    return core, core.get_param("move", "stand_eye"), core.get_param("move", "duck_eye")


def build_shard(sdir: Path, core, geo) -> dict[str, float]:
    with np.load(sdir / "perception_raw.npz") as z:
        raw = {k: z[k] for k in z.files}
    n, t_len, slots = raw["present"].shape
    view = raw["view"].astype(np.float64)
    proj = raw["proj"].astype(np.float64)
    eye = raw["eye"].astype(np.float64)
    feet = raw["feet"].astype(np.float64)
    duck = raw["duck"].astype(np.float64)
    alive = raw["alive"] & raw["present"] & ~raw["is_self"]
    self_team = np.where(raw["is_self"], raw["team"], 0).max(axis=-1)  # (n, T)
    is_enemy = alive & (raw["team"] != self_team[..., None]) & (self_team[..., None] > 0)
    is_teammate = alive & (raw["team"] == self_team[..., None])

    # One batched call: every living other player at every step with a camera.
    idx = np.argwhere(alive & raw["cam_ok"][..., None])
    eyes = np.ascontiguousarray(eye[idx[:, 0], idx[:, 1]], dtype=np.float32)
    pts_out = np.full((len(idx), 3), np.nan, np.float32)
    if len(idx):
        core.visible_points(
            eyes,
            np.ascontiguousarray(feet[idx[:, 0], idx[:, 1], idx[:, 2]], dtype=np.float32),
            np.ascontiguousarray(duck[idx[:, 0], idx[:, 1], idx[:, 2]], dtype=np.float32),
            pts_out,
        )
    body = geo.body_points(feet, duck)  # (n, T, slots, 3, 3)
    aim = body[..., 0, :].copy()  # head point when nothing is clear
    clear = np.zeros((n, t_len, slots), bool)
    kind = np.full((n, t_len, slots), -1, np.int8)
    got = ~np.isnan(pts_out[:, 0])
    gi = idx[got]
    aim[gi[:, 0], gi[:, 1], gi[:, 2]] = pts_out[got]
    clear[gi[:, 0], gi[:, 1], gi[:, 2]] = True
    for k in range(3):
        same = np.all(np.abs(body[gi[:, 0], gi[:, 1], gi[:, 2], k] - pts_out[got]) < 0.5, axis=-1)
        sel = gi[same & (kind[gi[:, 0], gi[:, 1], gi[:, 2]] < 0)]
        kind[sel[:, 0], sel[:, 1], sel[:, 2]] = k
    edge = gi[kind[gi[:, 0], gi[:, 1], gi[:, 2]] < 0]
    kind[edge[:, 0], edge[:, 1], edge[:, 2]] = 3

    o = geo.project_offsets(view, proj, aim)  # per (n, T) camera over the slot axis
    out = {
        "aim_clear": clear,
        "aim_kind": kind,
        "aim_yaw": o["yaw_deg"].astype(np.float32),
        "aim_pitch": o["pitch_deg"].astype(np.float32),
        "aim_dist": o["dist"].astype(np.float32),
        "aim_height": (aim[..., 2] - eye[..., None, 2]).astype(np.float32),
        "in_view": clear & o["in_frustum"] & raw["cam_ok"][..., None],
        "is_enemy": is_enemy,
        "is_teammate": is_teammate,
        "cam_ok": raw["cam_ok"],
        "p00": proj[..., 0, 0].astype(np.float32),
        "p11": proj[..., 1, 1].astype(np.float32),
    }
    tmp = sdir / "perception.tmp.npz"
    np.savez_compressed(tmp, **out)
    tmp.replace(sdir / "perception.npz")
    return {
        "enemy_steps": float(is_enemy.sum()),
        "enemy_in_view": float((out["in_view"] & is_enemy).sum()),
        "teammate_in_view": float((out["in_view"] & is_teammate).sum()),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--shards-dir", required=True)
    ap.add_argument("--geometry", required=True, help="path to src/cs2rl/data/perception_labels.py")
    args = ap.parse_args()
    geo = _load_geometry(Path(args.geometry))
    core, _, _ = _sim_core()
    root = Path(args.shards_dir)
    shards = sorted(p.parent for p in root.rglob("perception_raw.npz"))
    if not shards:
        raise SystemExit(f"no perception_raw.npz under {root}")
    totals: dict[str, float] = {}
    for sdir in shards:
        for k, v in build_shard(sdir, core, geo).items():
            totals[k] = totals.get(k, 0.0) + v
    print(json.dumps({"shards_dir": str(root), "shards": len(shards), **totals}), flush=True)
    if totals.get("enemy_in_view", 0.0) == 0.0:
        raise SystemExit("no enemy in view anywhere; aim points or cameras are wrong")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
