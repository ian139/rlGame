#!/usr/bin/env python3
"""Score policies on recorded live frames (DAgger chunks) to catch train/deploy image mismatches.

Each chunk is one HUD-free live frame with the scripted teacher's labels (`rgb`, `target_delta_yaw`,
`target_buttons`, `aux_enemy_los`). Every checkpoint is run frame by frame (single-frame context) on
the raw frames and on the same frames after a JPEG round-trip at each `--jpeg` quality, and reports
yaw entropy, the probability on the zero-turn bin, the expected |yaw|, fire F1 against the teacher at
the checkpoint's threshold, and the enemy-in-view aux probability.

A policy that collapses on raw frames (entropy near 0, p(zero yaw) near 1) but not after JPEG has
learned the training codec's artefacts.

Usage:
  python scripts/eval_live_chunks.py --chunks 'runs/overfit_gate/store/chunk_*.npz' \
      --checkpoint b40k=path/best.pt:0.70 --checkpoint v2=runs/live_dagger_v2/best.pt:0.35 \
      [--jpeg 50] [--out-json out.json]
"""

from __future__ import annotations

import argparse
import glob
import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from cs2rl.models.action_space import BUTTON_NAMES, ActionSpace
from cs2rl.train.train_policy import load_policy_checkpoint

FIRE_IDX = BUTTON_NAMES.index("fire")


def jpeg_roundtrip(frames: np.ndarray, quality: int) -> np.ndarray:
    out = []
    for f in frames:
        buf = io.BytesIO()
        Image.fromarray(f).save(buf, "JPEG", quality=int(quality))
        out.append(np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB")))
    return np.stack(out)


@torch.no_grad()
def score(policy, frames: np.ndarray, t_yaw: np.ndarray, t_fire: np.ndarray, thr: float, device: torch.device) -> dict:
    asp = ActionSpace(policy.cfg.action_space)
    cy = torch.as_tensor(asp.yaw_centers, dtype=torch.float32)
    zero_bin = int(np.argmin(np.abs(asp.yaw_centers)))
    x = torch.from_numpy(frames).permute(0, 3, 1, 2)[:, None].contiguous()  # (N, 1, 3, H, W) uint8
    probs, fire, los = [], [], []
    for i in range(0, len(x), 16):
        xb = x[i : i + 16].to(device)
        o = policy(xb, None, valid_frames=torch.ones(xb.shape[:2], dtype=torch.bool, device=device), return_aux=True)
        probs.append(torch.softmax(o["yaw_logits"][:, -1].float(), -1).cpu())
        fire.append(torch.sigmoid(o["button_logits"][:, -1, FIRE_IDX].float()).cpu())
        if "aux_enemy_los_logits" in o:
            los.append(torch.sigmoid(o["aux_enemy_los_logits"][:, -1].float()).reshape(-1).cpu())
    p = torch.cat(probs)
    e_yaw = (p @ cy).numpy()
    pred_fire = torch.cat(fire).numpy() >= thr
    big = np.abs(t_yaw) > 1.0
    tp = int((pred_fire & t_fire).sum())
    return {
        "n": int(len(frames)),
        "yaw_entropy": float((-(p * p.clamp_min(1e-12).log()).sum(-1)).mean()),
        "p_zero_yaw": float(p[:, zero_bin].mean()),
        "abs_expected_yaw_deg": float(np.abs(e_yaw).mean()),
        "dir_agree_teacher_gt1deg": float((np.sign(e_yaw[big]) == np.sign(t_yaw[big])).mean()) if big.any() else None,
        "n_teacher_gt1deg": int(big.sum()),
        "fire_f1": float(2 * tp / max(1, int(pred_fire.sum()) + int(t_fire.sum()))),
        "fire_rate": float(pred_fire.mean()),
        "p_enemy_los": float(torch.cat(los).mean()) if los else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--chunks", required=True, help="glob of chunk .npz files")
    ap.add_argument("--checkpoint", action="append", required=True, help="name=path:fire_threshold")
    ap.add_argument("--jpeg", type=int, action="append", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    files = sorted(glob.glob(args.chunks))
    if not files:
        raise SystemExit(f"no chunks match {args.chunks!r}")
    chunks = [np.load(f) for f in files]
    raw = np.stack([c["rgb"][0] for c in chunks])
    t_yaw = np.array([float(c["target_delta_yaw"][0]) for c in chunks])
    t_fire = np.array([float(c["target_buttons"][0][FIRE_IDX]) for c in chunks]) >= 0.5
    variants = {"raw": raw}
    for q in args.jpeg or [50]:
        variants[f"jpeg_q{q}"] = jpeg_roundtrip(raw, q)
    device = torch.device(args.device)
    print(f"{len(files)} chunks; teacher fire rate {t_fire.mean():.2f}, |yaw| > 1 deg on {(np.abs(t_yaw) > 1).mean():.2f}")

    report: dict = {"chunks": args.chunks, "n_chunks": len(files), "results": {}}
    for spec in args.checkpoint:
        name, rest = spec.split("=", 1)
        path, thr = rest.rsplit(":", 1)
        policy, meta = load_policy_checkpoint(path, device=device)
        report["results"][name] = {"path": path, "step": meta["global_step"], "fire_threshold": float(thr)}
        for vname, frames in variants.items():
            r = score(policy, frames, t_yaw, t_fire, float(thr), device)
            report["results"][name][vname] = r
            print(
                f"{name:28s} {vname:9s} entropy {r['yaw_entropy']:.2f}  p(zero yaw) {r['p_zero_yaw']:.2f}  "
                f"|E yaw| {r['abs_expected_yaw_deg']:.2f}  fire F1 {r['fire_f1']:.2f}  p(LOS) {r['p_enemy_los']:.2f}"
            )
        del policy
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
