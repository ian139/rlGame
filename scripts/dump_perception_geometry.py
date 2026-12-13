#!/usr/bin/env python3
"""Dump a perception model's detections with each frame's geometry, for offline checks of the live
glue's detection filters (`scripts/eval_teammate_suppression.py`).

Needs the data-10k checkout on PYTHONPATH (`cs2rl.models.perception`, `cs2rl.data.perception_dataset`).
For every valid frame of the packed shards in `--shards-dir`: detections (score, yaw / pitch offset from
the crosshair in degrees, + left / + down, distance), the eye position, the view yaw / pitch, and per
slot the feet position, crouch, team, alive, self, enemy positive (sim label rule), teammate in view,
and the labelled aim point's yaw / pitch offset and distance.

  PYTHONPATH=$WS/data10k_repo_next/src python scripts/dump_perception_geometry.py \
      --checkpoint $WS/data10k/runs/gate_mix_s0/best.pt --shards-dir $WS/data10k/shards/yardstick_dust2_val \
      --out $WS/data10k/runs/teammate_filter/yardstick_val_dets.npz
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch

MAX_DET = 5


def view_angles(view: np.ndarray) -> tuple[float, float]:
    """Yaw (deg) and pitch (deg, + down) from a row-major view matrix (as `cs2c_scenarios_from_shards.py`)."""
    fwd = -view[2, :3]
    fwd = fwd / max(1e-9, float(np.linalg.norm(fwd)))
    return math.degrees(math.atan2(fwd[1], fwd[0])), -math.degrees(math.asin(float(np.clip(fwd[2], -1.0, 1.0))))


@torch.no_grad()
def main() -> int:
    from cs2rl.data.perception_dataset import PerceptionShardDataset
    from cs2rl.models.perception import PerceptionConfig, PerceptionNet, decode, uv_to_angles

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--shards-dir", required=True)
    ap.add_argument("--min-score", type=float, default=0.2)
    ap.add_argument("--max-windows", type=int, default=100000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    net = PerceptionNet(PerceptionConfig(**ck["config"])).to(dev).eval()
    net.load_state_dict(ck["model"])
    ds = PerceptionShardDataset(args.shards_dir, cache_shards=2, crop_steps=128, crop_mode="center", recompress_prob=0.0, label_rule="sim")
    cols: dict[str, list] = {k: [] for k in ("det", "eye", "view", "feet", "duck", "team", "alive", "is_self", "enemy_pos",
                                             "mate_in_view", "aim_yaw", "aim_pitch", "aim_dist")}  # fmt: skip
    raw_cache: dict[str, dict] = {}
    for i in range(min(len(ds), args.max_windows)):
        it = ds[i]
        row = ds.manifest.iloc[i]
        shard = str(row["shard_dir"])
        if shard not in raw_cache:
            raw_cache.clear()
            with np.load(ds.shard_root / shard / "perception_raw.npz") as z:
                raw_cache[shard] = {k: z[k] for k in ("eye", "view", "feet", "duck", "team", "alive", "is_self", "cam_ok")}
        raw = raw_cache[shard]
        w, t0 = int(row["index_in_shard"]), int(it["crop_t0"])
        p = it["perception"]
        ok = p["frame_ok"].numpy()
        t_len = len(ok)
        frames = it["rgb"][0][ok]
        if len(frames) == 0:
            continue
        x = frames.to(dev)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            out = net(x)
        dets = decode(out, max_det=MAX_DET, min_score=args.min_score)
        p00, p11 = p["p00"].numpy()[ok], p["p11"].numpy()[ok]
        for j, d in enumerate(dets):
            arr = np.full((MAX_DET, 4), np.nan, np.float32)
            yaw, pitch = uv_to_angles(d["u"], d["v"], p00[j], p11[j])
            n = len(d["score"])
            arr[:n] = np.stack([d["score"], yaw, pitch, d["dist"]], axis=1)
            cols["det"].append(arr)
        sl = np.arange(t0, t0 + t_len)[ok]
        cols["eye"].append(raw["eye"][w, sl])
        cols["view"].append(np.array([view_angles(v) for v in raw["view"][w, sl]], np.float32))
        for k in ("feet", "duck", "team", "alive", "is_self"):
            cols[k].append(raw[k][w, sl])
        cols["enemy_pos"].append(p["pos"].numpy()[ok])
        cols["mate_in_view"].append(p["teammate_in_view"].numpy()[ok])
        cols["aim_yaw"].append(p["yaw"].numpy()[ok])
        cols["aim_pitch"].append(p["pitch"].numpy()[ok])
        cols["aim_dist"].append(p["dist"].numpy()[ok])
    res = {k: (np.stack(v) if k == "det" else np.concatenate(v)) for k, v in cols.items()}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **res, checkpoint=args.checkpoint, shards_dir=args.shards_dir)
    print({k: v.shape for k, v in res.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
