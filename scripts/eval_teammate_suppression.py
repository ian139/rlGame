#!/usr/bin/env python3
"""Offline check of the glue's teammate suppression (`perc_mate_deg`) on real labelled frames.

Input: `scripts/dump_perception_geometry.py` output (a perception model's detections plus each frame's
eye, view and players). Each detection becomes a world aim point exactly as the core's
`observe_detections` does (eye + distance x the view direction offset by the detection's angles), and
the core's own `on_teammate` (via `cs2rl_sim_core.on_teammate_batch`) decides it against every
living teammate's body segment (feet + 8 u to eye height + 4 u, crouch-aware).

Reports per score threshold and suppression setting, before / after:
  - false-alarm rate on teammate-only frames (a teammate in view, no labelled enemy) and on all
    frames without an enemy;
  - hit rate on enemy frames (>= 1 detection) and the share of detections on a labelled enemy
    (within `--match-deg` of its aim point) that the filter drops.

  python scripts/eval_teammate_suppression.py --dump runs/teammate_filter/yardstick_val_dets.npz \
      --out runs/teammate_filter/yardstick_val.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

STAND_EYE, DUCK_EYE = 64.0, 46.0  # rust/cs2sim_core/src/movement.rs MoveParams


def forward(pitch_deg: np.ndarray, yaw_deg: np.ndarray) -> np.ndarray:
    """`math::angle_vectors` forward (pitch + down)."""
    p, y = np.radians(pitch_deg), np.radians(yaw_deg)
    return np.stack([np.cos(p) * np.cos(y), np.cos(p) * np.sin(y), -np.sin(p)], axis=-1)


def mate_segments(d: dict) -> tuple[np.ndarray, np.ndarray]:
    """Per frame and slot the teammates' body segments `lo`, `hi` `[F, 10, 3]` (NaN where no teammate)."""
    self_team = np.where(d["is_self"], d["team"], 0).max(axis=1)
    mate = d["alive"] & ~d["is_self"] & (d["team"] == self_team[:, None]) & np.isfinite(d["feet"]).all(-1)
    duck = np.nan_to_num(d["duck"].astype(np.float32))
    lo = d["feet"] + np.array([0.0, 0.0, 8.0], np.float32)
    hi = d["feet"].copy()
    hi[..., 2] += STAND_EYE + (DUCK_EYE - STAND_EYE) * np.clip(duck, 0.0, 1.0) + 4.0
    lo[~mate] = np.nan
    hi[~mate] = np.nan
    return lo.astype(np.float32), hi.astype(np.float32)


def main() -> int:
    import cs2rl_sim_core as core

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dump", required=True)
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.3, 0.4])
    ap.add_argument("--degs", type=float, nargs="+", default=[1.0, 1.5, 2.0, 3.0])
    ap.add_argument("--tols", type=float, nargs="+", default=[0.5])
    ap.add_argument("--match-deg", type=float, default=3.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    with np.load(args.dump) as z:
        d = {k: z[k] for k in z.files}
    det = d["det"]  # [F, D, 4] score, yaw, pitch, dist
    f_n, d_n = det.shape[:2]
    eye = d["eye"].astype(np.float32)
    aim = eye[:, None] + forward(d["view"][:, None, 1] + det[..., 2], d["view"][:, None, 0] + det[..., 1]) * det[..., 3:4]
    lo, hi = mate_segments(d)
    enemy_f = d["enemy_pos"].any(1)
    mate_only = ~enemy_f & d["mate_in_view"].any(1)
    no_enemy = ~enemy_f
    # detections on a labelled enemy (within match_deg of a positive aim point)
    dy = det[..., 1][:, :, None] - d["aim_yaw"][:, None, :]
    dp = det[..., 2][:, :, None] - d["aim_pitch"][:, None, :]
    on_enemy = ((np.hypot(dy, dp) <= args.match_deg) & d["enemy_pos"][:, None, :]).any(-1)
    valid = np.isfinite(det[..., 0])
    flat = valid.reshape(-1)
    rep: dict = {"dump": args.dump, "frames": int(f_n), "teammate_only_frames": int(mate_only.sum()),
                 "no_enemy_frames": int(no_enemy.sum()), "enemy_frames": int(enemy_f.sum()), "rows": []}  # fmt: skip
    rep_mate = np.repeat(np.arange(f_n), d_n)[flat]
    for deg in args.degs:
        for tol in args.tols:
            drop = np.zeros(f_n * d_n, bool)
            drop[flat] = np.asarray(core.on_teammate_batch(
                np.ascontiguousarray(np.repeat(eye, d_n, axis=0)[flat]), np.ascontiguousarray(aim.reshape(-1, 3)[flat].astype(np.float32)),
                np.ascontiguousarray(det[..., 3].reshape(-1)[flat].astype(np.float32)),
                np.ascontiguousarray(lo[rep_mate]), np.ascontiguousarray(hi[rep_mate]), float(deg), float(tol)))  # fmt: skip
            drop = drop.reshape(f_n, d_n)
            for thr in args.thresholds:
                keep0 = valid & (det[..., 0] >= thr)
                keep1 = keep0 & ~drop
                any0, any1 = keep0.any(1), keep1.any(1)
                n_on_enemy = (keep0 & on_enemy).sum()
                row = {
                    "deg": deg, "tol": tol, "threshold": thr,
                    "fa_teammate_only": [float(any0[mate_only].mean()), float(any1[mate_only].mean())],
                    "fa_no_enemy": [float(any0[no_enemy].mean()), float(any1[no_enemy].mean())],
                    "hit_enemy_frames": [float(any0[enemy_f].mean()), float(any1[enemy_f].mean())],
                    "enemy_dets_dropped": float((keep0 & on_enemy & drop).sum() / max(1, n_on_enemy)),
                    "enemy_dets": int(n_on_enemy),
                    "dets_dropped": int((keep0 & drop).sum()), "dets": int(keep0.sum()),
                }  # fmt: skip
                rep["rows"].append(row)
                print(json.dumps(row))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
