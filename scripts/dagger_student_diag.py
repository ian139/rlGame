#!/usr/bin/env python3
"""Offline student-vs-teacher-label metrics on stored DAgger chunks (enemy-visible target steps).

For each checkpoint:
- aim, per decoder (argmax, expected value, T=0.25 sampling): 2D |student turn - label turn| p50/p90,
  yaw sign agreement where the label turns >= 0.5 deg, overshoot rate (same sign, > 1.5x label + 1 deg);
- fire: student fire probability by label-implied aim error (|label turn| / 0.85, the v2 rules' gain)
  in 0-2 / 2-10 / >10 deg bins, next to the stored teacher fire labels in the same bins;
- spray proxy: share of steps with label-implied error > 2 deg on which the student would fire
  (fire_p >= 0.35, the eval fire threshold).

Usage: dagger_student_diag.py --store DIR [--min-update N] [--max-update N] [--max-chunks N] CKPT [CKPT ...]
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

from cs2rl.live.ppo import jpeg_round_trip, load_stage2_actor
from cs2rl.models.action_space import ActionSpace

FIRE = 7
BINS = ((0.0, 2.0), (2.0, 10.0), (10.0, 1e9))


def _update(f: Path) -> int:
    m = re.search(r"chunk_u(\d+)_", f.name)
    return int(m.group(1)) if m else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--store", required=True)
    ap.add_argument("--min-update", type=int, default=0)
    ap.add_argument("--max-update", type=int, default=10**9)
    ap.add_argument("--max-chunks", type=int, default=200)
    ap.add_argument("--output-json", default=None)
    ap.add_argument(
        "--jpeg-quality",
        nargs="*",
        default=None,
        help="Per-checkpoint JPEG quality (same order as ckpts; 'none' for raw frames)",
    )
    ap.add_argument("ckpts", nargs="+")
    args = ap.parse_args()

    files = [
        f for f in sorted(Path(args.store).glob("chunk_*_vis.npz"))
        if args.min_update <= _update(f) <= args.max_update
    ]
    rng = np.random.default_rng(1)
    files = [files[i] for i in rng.choice(len(files), size=min(args.max_chunks, len(files)), replace=False)]
    chunks = [dict(np.load(f)) for f in files]
    dev = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"{len(chunks)} vis chunks from {args.store} (updates {args.min_update}..{args.max_update})")
    report: dict[str, dict] = {}

    qualities = [None] * len(args.ckpts)
    if args.jpeg_quality:
        if len(args.jpeg_quality) != len(args.ckpts):
            raise SystemExit("--jpeg-quality needs one value per checkpoint")
        qualities = [None if q.lower() == "none" else int(q) for q in args.jpeg_quality]

    for ck, quality in zip(args.ckpts, qualities, strict=True):
        pol, _ = load_stage2_actor(ck, device=dev, freeze_backbone=True)
        pol.eval()
        space = ActionSpace(pol.cfg.action_space)
        yc = torch.as_tensor(np.asarray(space.yaw_centers), dtype=torch.float32, device=dev)
        pc = torch.as_tensor(np.asarray(space.pitch_centers), dtype=torch.float32, device=dev)
        rows: dict[str, list[np.ndarray]] = {k: [] for k in (
            "lab_y", "lab_p", "lab_turn", "lab_fire", "fire",
            "am_y", "am_p", "ev_y", "ev_p", "s25_y", "s25_p",
        )}
        for ch in chunks:
            frames = ch["rgb"] if quality is None else np.stack([jpeg_round_trip(f, quality) for f in ch["rgb"]])
            rgb = torch.from_numpy(frames).permute(0, 3, 1, 2).unsqueeze(0).to(dev)
            n_t = int(ch["target_yaw_bin"].shape[0])
            pad = max(0, 15 - int(ch["ctx_len"]))
            valid = torch.ones((1, rgb.shape[1] + pad), dtype=torch.bool, device=dev)
            if pad:
                rgb = torch.cat([torch.zeros((1, pad, *rgb.shape[2:]), dtype=rgb.dtype, device=dev), rgb], 1)
                valid[0, :pad] = False
            with torch.no_grad():
                out = pol.forward_windows(rgb, visual_kind="rgb", window=16, valid_frames=valid)
            vis = np.asarray(ch["aux_enemy_los"]) > 0.5
            sel = torch.as_tensor(vis, device=dev)
            for ax, logits_key, centers in (("y", "yaw_logits", yc), ("p", "pitch_logits", pc)):
                lg = out[logits_key][0, -n_t:].float()
                rows[f"am_{ax}"].append(centers[lg.argmax(-1)][sel].cpu().numpy())
                rows[f"ev_{ax}"].append((torch.softmax(lg, -1) @ centers)[sel].cpu().numpy())
                rows[f"s25_{ax}"].append(centers[torch.multinomial(torch.softmax(lg / 0.25, -1), 1)[:, 0]][sel].cpu().numpy())
            rows["lab_y"].append(yc[torch.as_tensor(ch["target_yaw_bin"], device=dev).long()][sel].cpu().numpy())
            rows["lab_p"].append(pc[torch.as_tensor(ch["target_pitch_bin"], device=dev).long()][sel].cpu().numpy())
            rows["lab_turn"].append(np.hypot(ch["target_delta_pitch"], ch["target_delta_yaw"])[vis])
            rows["lab_fire"].append(np.asarray(ch["target_buttons"])[:, FIRE][vis] > 0.5)
            rows["fire"].append(torch.sigmoid(out["button_logits"][0, -n_t:, FIRE].float())[sel].cpu().numpy())
        a = {k: np.concatenate(v) for k, v in rows.items()}
        err_proxy = a["lab_turn"] / 0.85
        turning = np.abs(a["lab_y"]) >= 0.5
        res: dict[str, object] = {"steps": int(len(err_proxy))}
        q_note = f", JPEG q{quality}" if quality is not None else ""
        print(f"\n== {Path(ck).parent.name}/{Path(ck).name}{q_note}: {len(err_proxy)} enemy-visible steps")
        for name in ("am", "ev", "s25"):
            sy, sp = a[f"{name}_y"], a[f"{name}_p"]
            err = np.hypot(sy - a["lab_y"], sp - a["lab_p"])
            sign = float(np.mean(np.sign(sy[turning]) == np.sign(a["lab_y"][turning])))
            over = float(np.mean((np.sign(sy) == np.sign(a["lab_y"])) & (np.abs(sy) > 1.5 * np.abs(a["lab_y"]) + 1.0)))
            res[name] = {"err_p50": float(np.percentile(err, 50)), "err_p90": float(np.percentile(err, 90)),
                         "yaw_sign_agree": sign, "overshoot": over}
            print(f"  aim {name:4s} 2D |err| p50/p90 {np.percentile(err, 50):5.2f}/{np.percentile(err, 90):5.2f} deg  "
                  f"yaw sign agree {sign:.3f}  overshoot {over:.3f}")
        fire_rows = []
        for lo, hi in BINS:
            m = (err_proxy >= lo) & (err_proxy < hi)
            fire_rows.append({"bin": [lo, hi], "n": int(m.sum()), "student_fire_p": float(a["fire"][m].mean()),
                              "student_fire_rate": float(np.mean(a["fire"][m] >= 0.35)),
                              "label_fire_rate": float(a["lab_fire"][m].mean())})
            print(f"  fire | err {lo:g}-{'inf' if hi > 1e8 else f'{hi:g}'} deg: student p {a['fire'][m].mean():.3f} "
                  f"(fires {np.mean(a['fire'][m] >= 0.35):.3f}), label {a['lab_fire'][m].mean():.3f}  n={int(m.sum())}")
        off = err_proxy > 2.0
        spray = float(np.mean(a["fire"][off] >= 0.35))
        print(f"  spray proxy (fires while label error > 2 deg): {spray:.3f} of {int(off.sum())} steps; "
              f"on target (< 2 deg) fires {np.mean(a['fire'][~off] >= 0.35):.3f}")
        res["fire_by_error"] = fire_rows
        res["spray_proxy"] = spray
        res["on_target_fire_rate"] = float(np.mean(a["fire"][~off] >= 0.35))
        report[ck] = res
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
