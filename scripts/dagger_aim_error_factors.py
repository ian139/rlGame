#!/usr/bin/env python3
"""What a student's remaining aim error correlates with, on stored DAgger chunks.

On enemy-visible target steps, the 2D error between the student's expected-value aim and the
teacher's label, bucketed by: the label turn (how far off the teacher says the crosshair is), the
enemy's box area in the projected 18x32 heatmap (a distance proxy: far enemies cover few cells),
steps since the enemy became visible in the chunk (first frames after it appears), and whether the
crosshair is already on the enemy.

Usage: dagger_aim_error_factors.py --store DIR [--min-update N] [--max-chunks N] [--jpeg-quality Q] CKPT
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import torch

from cs2rl.live.ppo import jpeg_round_trip, load_stage2_actor
from cs2rl.models.action_space import ActionSpace


def _update(f: Path) -> int:
    m = re.search(r"chunk_u(\d+)_", f.name)
    return int(m.group(1)) if m else 0


def _table(name: str, key: np.ndarray, edges: list[float], err: np.ndarray, rel: np.ndarray) -> None:
    print(f"  by {name}:")
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (key >= lo) & (key < hi)
        if m.sum() < 20:
            continue
        print(f"    [{lo:g}, {hi:g}): n={int(m.sum()):5d}  |err| p50/p90 {np.percentile(err[m], 50):5.2f}/{np.percentile(err[m], 90):5.2f} deg"
              f"  err/label p50 {np.percentile(rel[m], 50):.2f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--store", required=True)
    ap.add_argument("--min-update", type=int, default=0)
    ap.add_argument("--max-chunks", type=int, default=300)
    ap.add_argument("--jpeg-quality", type=int, default=None)
    ap.add_argument("ckpt")
    args = ap.parse_args()

    files = [f for f in sorted(Path(args.store).glob("chunk_*_vis.npz")) if _update(f) >= args.min_update]
    rng = np.random.default_rng(1)
    files = [files[i] for i in rng.choice(len(files), size=min(args.max_chunks, len(files)), replace=False)]
    dev = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    pol, _ = load_stage2_actor(args.ckpt, device=dev, freeze_backbone=True)
    pol.eval()
    space = ActionSpace(pol.cfg.action_space)
    yc = torch.as_tensor(np.asarray(space.yaw_centers), dtype=torch.float32, device=dev)
    pc = torch.as_tensor(np.asarray(space.pitch_centers), dtype=torch.float32, device=dev)

    cols: dict[str, list[np.ndarray]] = {k: [] for k in ("err", "label", "area", "since", "on")}
    for f in files:
        ch = dict(np.load(f))
        frames = ch["rgb"] if args.jpeg_quality is None else np.stack([jpeg_round_trip(x, args.jpeg_quality) for x in ch["rgb"]])
        rgb = torch.from_numpy(frames).permute(0, 3, 1, 2).unsqueeze(0).to(dev)
        n_t = int(ch["target_yaw_bin"].shape[0])
        pad = max(0, 15 - int(ch["ctx_len"]))
        valid = torch.ones((1, rgb.shape[1] + pad), dtype=torch.bool, device=dev)
        if pad:
            rgb = torch.cat([torch.zeros((1, pad, *rgb.shape[2:]), dtype=rgb.dtype, device=dev), rgb], 1)
            valid[0, :pad] = False
        with torch.no_grad():
            out = pol.forward_windows(rgb, visual_kind="rgb", window=16, valid_frames=valid)
        ev_y = (torch.softmax(out["yaw_logits"][0, -n_t:].float(), -1) @ yc).cpu().numpy()
        ev_p = (torch.softmax(out["pitch_logits"][0, -n_t:].float(), -1) @ pc).cpu().numpy()
        lab_y = yc[torch.as_tensor(ch["target_yaw_bin"], device=dev).long()].cpu().numpy()
        lab_p = pc[torch.as_tensor(ch["target_pitch_bin"], device=dev).long()].cpu().numpy()
        vis = np.asarray(ch["aux_enemy_los"]) > 0.5
        since = np.zeros(n_t)
        run = 0
        for j in range(n_t):
            run = run + 1 if vis[j] else 0
            since[j] = run - 1
        area = (np.asarray(ch["aux_heatmap"]) > 0.5).reshape(n_t, -1).sum(1)
        label = np.hypot(lab_y, lab_p)
        cols["err"].append(np.hypot(ev_y - lab_y, ev_p - lab_p)[vis])
        cols["label"].append(label[vis])
        cols["area"].append(area[vis])
        cols["since"].append(since[vis])
        cols["on"].append((np.asarray(ch["aux_crosshair_enemy"]) > 0.5)[vis])
    c = {k: np.concatenate(v) for k, v in cols.items()}
    rel = c["err"] / np.maximum(c["label"], 0.5)
    print(f"{Path(args.ckpt).parent.name}: {len(c['err'])} enemy-visible steps from {len(files)} chunks; "
          f"|err| p50/p90 {np.percentile(c['err'], 50):.2f}/{np.percentile(c['err'], 90):.2f} deg")
    _table("label turn (deg)", c["label"], [0, 1, 2, 5, 10, 20, 90], c["err"], rel)
    _table("enemy box area (cells; small = far or partly hidden)", c["area"], [0, 1, 3, 7, 15, 40, 600], c["err"], rel)
    _table("steps since the enemy became visible", c["since"], [0, 1, 3, 6, 16], c["err"], rel)
    _table("crosshair on enemy (0/1)", c["on"].astype(float), [0, 0.5, 1.5], c["err"], rel)
    big = c["err"] > np.percentile(c["err"], 90)
    print(f"  worst 10% of steps: label turn p50 {np.median(c['label'][big]):.1f} deg (all {np.median(c['label']):.1f}); "
          f"box area p50 {np.median(c['area'][big]):.0f} cells (all {np.median(c['area']):.0f}); "
          f"within 2 steps of appearing {np.mean(c['since'][big] <= 2):.2f} (all {np.mean(c['since'] <= 2):.2f}); "
          f"crosshair on enemy {np.mean(c['on'][big]):.2f} (all {np.mean(c['on']):.2f})")


if __name__ == "__main__":
    main()
