#!/usr/bin/env python3
"""Score policies on recorded live frames (DAgger chunks) to catch train/deploy image mismatches.

Each chunk's `rgb` holds `ctx_len` context frames followed by the labelled frames, with the scripted
teacher's labels for those (`target_delta_yaw`, `target_buttons`, `aux_enemy_los`; label t is frame
`ctx_len + t`). Every checkpoint scores each labelled frame with the chunk's stored context
(`--context full`) or alone (`--context single`), on the raw frames and after a JPEG round-trip at
each `--jpeg` quality, and reports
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
def score(
    policy,
    items: list[tuple[np.ndarray, int]],
    t_yaw: np.ndarray,
    t_fire: np.ndarray,
    thr: float,
    device: torch.device,
    t_los: np.ndarray | None = None,
) -> dict:
    """`items[i] = (clip (T, H, W, 3) uint8, first_label_pos)`; labels are the frames from that position on, in order.

    Clips of equal length are batched; outputs are read at every labelled position (causal model).
    """
    asp = ActionSpace(policy.cfg.action_space)
    cy = torch.as_tensor(asp.yaw_centers, dtype=torch.float32)
    zero_bin = int(np.argmin(np.abs(asp.yaw_centers)))
    p_l, fire_l, los_l, order = [], [], [], []
    offsets = np.cumsum([0] + [c.shape[0] - pos for c, pos in items])
    by_len: dict[int, list[int]] = {}
    for i, (c, _) in enumerate(items):
        by_len.setdefault(int(c.shape[0]), []).append(i)
    for idx in by_len.values():
        for j in range(0, len(idx), 8):
            ib = idx[j : j + 8]
            xb = torch.from_numpy(np.stack([items[i][0] for i in ib])).permute(0, 1, 4, 2, 3).contiguous().to(device)
            o = policy(xb, None, valid_frames=torch.ones(xb.shape[:2], dtype=torch.bool, device=device), return_aux=True)
            for r, i in enumerate(ib):
                pos = items[i][1]
                p_l.append(torch.softmax(o["yaw_logits"][r, pos:].float(), -1).cpu())
                fire_l.append(torch.sigmoid(o["button_logits"][r, pos:, FIRE_IDX].float()).cpu())
                if "aux_enemy_los_logits" in o:
                    los_l.append(torch.sigmoid(o["aux_enemy_los_logits"][r, pos:].float()).reshape(-1).cpu())
                order.append(i)
    # Restore label order (items were processed grouped by clip length).
    n = int(offsets[-1])
    p = torch.zeros((n, len(asp.yaw_centers)))
    fire = np.zeros(n)
    los = np.full(n, np.nan)
    for k, i in enumerate(order):
        sl = slice(int(offsets[i]), int(offsets[i + 1]))
        p[sl] = p_l[k]
        fire[sl] = fire_l[k].numpy()
        if los_l:
            los[sl] = los_l[k].numpy()
    e_yaw = (p @ cy).numpy()
    pred_fire = fire >= thr
    big = np.abs(t_yaw) > 1.0
    tp = int((pred_fire & t_fire).sum())
    by_view: dict[str, dict] = {}
    if t_los is not None:
        # Split by the teacher's enemy-in-view label: blind turning and blind fire show up only in "no_enemy".
        for name, m in (("enemy_visible", t_los >= 0.5), ("no_enemy", t_los < 0.5)):
            if not m.any():
                continue
            ay, ty = np.abs(e_yaw[m]), np.abs(t_yaw[m])
            bm = m & big
            by_view[name] = {
                "n": int(m.sum()),
                "abs_expected_yaw_deg_mean": float(ay.mean()),
                "abs_expected_yaw_deg_p90": float(np.quantile(ay, 0.9)),
                "share_expected_yaw_gt5deg": float((ay > 5.0).mean()),
                "teacher_abs_yaw_deg_mean": float(ty.mean()),
                "teacher_share_yaw_gt5deg": float((ty > 5.0).mean()),
                "fire_rate": float(pred_fire[m].mean()),
                "teacher_fire_rate": float(t_fire[m].mean()),
                "dir_agree_teacher_gt1deg": float((np.sign(e_yaw[bm]) == np.sign(t_yaw[bm])).mean()) if bm.any() else None,
                "p_enemy_los": float(np.nanmean(los[m])) if los_l else None,
            }
    return {
        "by_view": by_view,
        "n": n,
        "yaw_entropy": float((-(p * p.clamp_min(1e-12).log()).sum(-1)).mean()),
        "p_zero_yaw": float(p[:, zero_bin].mean()),
        "abs_expected_yaw_deg": float(np.abs(e_yaw).mean()),
        "dir_agree_teacher_gt1deg": float((np.sign(e_yaw[big]) == np.sign(t_yaw[big])).mean()) if big.any() else None,
        "n_teacher_gt1deg": int(big.sum()),
        "fire_f1": float(2 * tp / max(1, int(pred_fire.sum()) + int(t_fire.sum()))),
        "fire_rate": float(pred_fire.mean()),
        "p_enemy_los": float(np.nanmean(los)) if los_l else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--chunks", required=True, help="glob of chunk .npz files")
    ap.add_argument("--checkpoint", action="append", required=True, help="name=path:fire_threshold")
    ap.add_argument("--jpeg", type=int, action="append", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--context", choices=("full", "single"), default="full")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    files = sorted(glob.glob(args.chunks))
    if not files:
        raise SystemExit(f"no chunks match {args.chunks!r}")
    chunks = [np.load(f) for f in files]
    items: list[tuple[np.ndarray, int]] = []
    for c in chunks:
        ctx, n_lab = int(c["ctx_len"]), int(c["target_delta_yaw"].shape[0])
        if c["rgb"].shape[0] != ctx + n_lab:
            raise ValueError(f"chunk rgb has {c['rgb'].shape[0]} frames, expected ctx_len {ctx} + {n_lab} labels")
        if args.context == "full":
            items.append((c["rgb"], ctx))
        else:
            items.extend((c["rgb"][ctx + t : ctx + t + 1], 0) for t in range(n_lab))
    t_yaw = np.concatenate([c["target_delta_yaw"].astype(np.float64) for c in chunks])
    t_fire = np.concatenate([c["target_buttons"][:, FIRE_IDX] for c in chunks]) >= 0.5
    t_los = np.concatenate([c["aux_enemy_los"] for c in chunks])
    variants = {"raw": items}
    for q in args.jpeg or [50]:
        variants[f"jpeg_q{q}"] = [(jpeg_roundtrip(c, q), pos) for c, pos in items]
    device = torch.device(args.device)
    print(
        f"{len(files)} chunks, {len(t_yaw)} labelled frames; teacher fire {t_fire.mean():.2f}, "
        f"enemy LOS {t_los.mean():.2f}, |yaw| > 1 deg on {(np.abs(t_yaw) > 1).mean():.2f}"
    )

    report: dict = {
        "chunks": args.chunks,
        "n_chunks": len(files),
        "n_labelled_frames": int(len(t_yaw)),
        "teacher": {"fire_rate": float(t_fire.mean()), "enemy_los_rate": float(t_los.mean())},
        "context": args.context,
        "results": {},
    }
    for spec in args.checkpoint:
        name, rest = spec.split("=", 1)
        path, thr = rest.rsplit(":", 1)
        policy, meta = load_policy_checkpoint(path, device=device)
        report["results"][name] = {"path": path, "step": meta["global_step"], "fire_threshold": float(thr)}
        for vname, frames in variants.items():
            r = score(policy, frames, t_yaw, t_fire, float(thr), device, t_los=t_los)
            report["results"][name][vname] = r
            print(
                f"{name:28s} {vname:9s} entropy {r['yaw_entropy']:.2f}  p(zero yaw) {r['p_zero_yaw']:.2f}  "
                f"|E yaw| {r['abs_expected_yaw_deg']:.2f}  fire F1 {r['fire_f1']:.2f}  p(LOS) {r['p_enemy_los']:.2f}"
            )
            for view, b in r["by_view"].items():
                print(
                    f"{'':28s}   {view:13s} n {b['n']:5d}  |E yaw| mean {b['abs_expected_yaw_deg_mean']:.2f} "
                    f"(teacher {b['teacher_abs_yaw_deg_mean']:.2f})  >5deg {b['share_expected_yaw_gt5deg']:.2f} "
                    f"(teacher {b['teacher_share_yaw_gt5deg']:.2f})  fire rate {b['fire_rate']:.2f} (teacher {b['teacher_fire_rate']:.2f})"
                )
        del policy
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
