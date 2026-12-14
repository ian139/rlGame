#!/usr/bin/env python3
"""Frame-level transfer check of a perception checkpoint on saved live chunks.

Live chunks carry no per-enemy truth, only the scripted teacher's per-frame `aux_enemy_los`,
`aux_teammate_vis` and an 18x32 enemy `aux_heatmap`. Per score threshold this reports, for raw frames
and after a JPEG round-trip (the deploy codec):
  - hit rate: share of enemy-LOS frames with >= 1 detection
  - false-alarm rate: share of frames without enemy LOS that have a detection (all, and teammate-only)
  - on-heatmap share: detections on enemy-LOS frames that land within one cell of a heatmap cell > 0.5
The same frame-level hit / false-alarm rates on yardstick frames (`--ref-shards-dir`, sim-rule labels)
give the in-domain reference, so a gap between the two is the live domain gap.

  python scripts/eval_perception_live.py --checkpoint R/best.pt --chunks-dir D1 [--chunks-dir D2] \
      --ref-shards-dir data10k/shards/yardstick_dust2_val --out-json out.json
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from cs2rl.models.perception import PerceptionConfig, PerceptionNet, decode

THRESHOLDS = (0.2, 0.3, 0.4, 0.5)


def jpeg_roundtrip(frames: np.ndarray, quality: int) -> np.ndarray:
    out = np.empty_like(frames)
    for i, f in enumerate(frames):
        buf = io.BytesIO()
        Image.fromarray(f).save(buf, "JPEG", quality=int(quality))
        buf.seek(0)
        out[i] = np.asarray(Image.open(buf).convert("RGB"))
    return out


@torch.no_grad()
def detect(net: PerceptionNet, frames: np.ndarray, device: torch.device, batch: int = 32) -> list[dict]:
    res: list[dict] = []
    for s in range(0, len(frames), batch):
        x = torch.from_numpy(np.ascontiguousarray(frames[s : s + batch])).permute(0, 3, 1, 2).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = net(x)
        res.extend(decode(out, max_det=5, min_score=min(THRESHOLDS)))
    return res


def on_heatmap(u: np.ndarray, v: np.ndarray, heat: np.ndarray, thr: float = 0.5) -> np.ndarray:
    """Whether each (u, v) falls within one cell of a heatmap cell above `thr`."""
    gh, gw = heat.shape
    hot = heat > thr
    pad = np.pad(hot, 1)
    dil = np.zeros_like(hot)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            dil |= pad[dy : dy + gh, dx : dx + gw]
    r = np.clip((v * gh).astype(int), 0, gh - 1)
    c = np.clip((u * gw).astype(int), 0, gw - 1)
    return dil[r, c]


def frame_rates(dets: list[dict], enemy: np.ndarray, teammate: np.ndarray, heat: np.ndarray | None) -> dict:
    out = {}
    for t in THRESHOLDS:
        keep = [d["score"] >= t for d in dets]
        any_det = np.array([k.any() for k in keep])
        neg = ~enemy
        row = {
            "hit_rate": float(any_det[enemy].mean()) if enemy.any() else None,
            "false_alarm_rate": float(any_det[neg].mean()) if neg.any() else None,
            "false_alarm_rate_teammate_only": float(any_det[neg & teammate].mean()) if (neg & teammate).any() else None,
            "detections_per_neg_frame": float(np.mean([k.sum() for k, n in zip(keep, neg) if n])) if neg.any() else None,
        }
        if heat is not None:
            hits = [on_heatmap(d["u"][k], d["v"][k], heat[i]) for i, (d, k) in enumerate(zip(dets, keep)) if enemy[i] and k.any()]
            row["on_heatmap_share"] = float(np.concatenate(hits).mean()) if hits else None
        out[str(t)] = row
    return out


def load_live(dirs: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    frames, los, tm, heat = [], [], [], []
    for d in dirs:
        for f in sorted(Path(d).glob("*.npz")):
            with np.load(f) as c:
                ctx, n = int(c["ctx_len"]), int(c["aux_enemy_los"].shape[0])
                valid = c["aux_valid"].astype(bool)
                frames.append(c["rgb"][ctx : ctx + n][valid])
                los.append(c["aux_enemy_los"][valid] > 0.5)
                tm.append(c["aux_teammate_vis"][valid] > 0.5)
                heat.append(c["aux_heatmap"][valid])
    return np.concatenate(frames), np.concatenate(los), np.concatenate(tm), np.concatenate(heat)


def load_ref(root: str, max_windows: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from cs2rl.data.perception_dataset import PerceptionShardDataset

    ds = PerceptionShardDataset(root, cache_shards=2, crop_steps=16, crop_mode="center", recompress_prob=0.0, label_rule="sim")
    frames, enemy, tm = [], [], []
    for i in range(min(len(ds), max_windows)):
        it = ds[i]
        p = it["perception"]
        ok = p["frame_ok"].numpy()
        frames.append(it["rgb"][0].permute(0, 2, 3, 1).numpy()[ok])
        enemy.append(p["pos"].any(-1).numpy()[ok])
        tm.append(p["teammate_in_view"].any(-1).numpy()[ok])
    return np.concatenate(frames), np.concatenate(enemy), np.concatenate(tm)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--chunks-dir", action="append", required=True)
    ap.add_argument("--ref-shards-dir", default=None)
    ap.add_argument("--ref-windows", type=int, default=320)
    ap.add_argument("--jpeg", type=int, default=50)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--thresholds", default=None, help="comma-separated score thresholds (default 0.2,0.3,0.4,0.5)")
    args = ap.parse_args()
    if args.thresholds:
        global THRESHOLDS
        THRESHOLDS = tuple(float(t) for t in args.thresholds.split(","))

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    net = PerceptionNet(PerceptionConfig(**ck["config"])).to(device).eval()
    net.load_state_dict(ck["model"])

    frames, los, tm, heat = load_live(args.chunks_dir)
    rep: dict = {"checkpoint": args.checkpoint, "step": ck.get("step"), "live_frames": int(len(frames)),
                 "live_enemy_los_frames": int(los.sum()), "live_teammate_only_frames": int((~los & tm).sum())}
    rep["live_raw"] = frame_rates(detect(net, frames, device), los, tm, heat)
    rep[f"live_jpeg_q{args.jpeg}"] = frame_rates(detect(net, jpeg_roundtrip(frames, args.jpeg), device), los, tm, heat)
    if args.ref_shards_dir:
        rf, re, rt = load_ref(args.ref_shards_dir, args.ref_windows)
        rep["ref_frames"], rep["ref_enemy_frames"] = int(len(rf)), int(re.sum())
        rep["ref"] = frame_rates(detect(net, rf, device), re, rt, None)
    Path(args.out_json).write_text(json.dumps(rep, indent=2) + "\n")
    for k in ("ref", "live_raw", f"live_jpeg_q{args.jpeg}"):
        if k in rep:
            print(k, json.dumps({t: {m: (round(v, 3) if isinstance(v, float) else v) for m, v in r.items()} for t, r in rep[k].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
