#!/usr/bin/env python3
"""Per-frame perception detections on saved live chunks, in the live bridge's detection layout.

For every frame of every chunk (context frames included, so fl1-style 16-frame chunks give
consecutive sequences) this writes `detections [N, MAX_DETS=5, 5]` float32 with columns
yaw offset (deg, + left), pitch offset (deg, + down), distance (u), height of the aim point
relative to the eye (u), confidence; rows sorted by confidence, NaN rows empty
(`PerceivedObsBridge.observe_perceived` / `observe_detections` format). Peaks down to
`--min-score` are kept so the consumer picks its own `conf_min`.

Alignment keys per row: `chunk` (file stem), `update_idx` and `seq` (parsed from
`chunk_u{update}_{seq}_{vis|novis}`), `frame` (index within the chunk's `rgb`), `labelled`
(frame >= ctx_len) and, for labelled frames, the teacher's `aux_enemy_los` / `aux_teammate_vis`
(NaN otherwise). Saved chunks carry no zoom, so angles use the unscoped live projection
(448x252, 106.26 deg horizontal FOV); scoped frames, if any, get wrong angles.

  python scripts/export_live_detections.py --checkpoint R/best.pt --chunks-dir D --out D_dets.npz
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import torch

from cs2rl.models.perception import PerceptionConfig, PerceptionNet, decode, uv_to_angles

MAX_DETS = 5
FOV_16_9 = 106.260205
P00 = 1.0 / math.tan(math.radians(FOV_16_9) / 2.0)
P11 = P00 * 448.0 / 252.0
_NAME = re.compile(r"chunk_u(\d+)_(\d+)_")


def detections_array(dets: list[dict], p00: float = P00, p11: float = P11) -> np.ndarray:
    """decode() output -> [N, MAX_DETS, 5] (yaw, pitch, distance, height, confidence), NaN-padded."""
    out = np.full((len(dets), MAX_DETS, 5), np.nan, np.float32)
    for i, d in enumerate(dets):
        k = min(MAX_DETS, len(d["score"]))
        if k == 0:
            continue
        yaw, pitch = uv_to_angles(d["u"][:k], d["v"][:k], p00, p11)
        out[i, :k] = np.stack([yaw, pitch, d["dist"][:k], d["height"][:k], d["score"][:k]], axis=-1)
    return out


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--chunks-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-score", type=float, default=0.05)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    net = PerceptionNet(PerceptionConfig(**ck["config"])).to(device).eval()
    net.load_state_dict(ck["model"])

    rows: dict[str, list] = {k: [] for k in ("chunk", "update_idx", "seq", "frame", "labelled", "teacher_enemy_los", "teacher_teammate_vis")}
    dets_all = []
    for f in sorted(Path(args.chunks_dir).glob("chunk_*.npz")):
        m = _NAME.match(f.name)
        with np.load(f) as c:
            rgb, ctx = c["rgb"], int(c["ctx_len"])
            los, tm = c["aux_enemy_los"], c["aux_teammate_vis"]
        for s in range(0, len(rgb), args.batch):
            x = torch.from_numpy(np.ascontiguousarray(rgb[s : s + args.batch])).permute(0, 3, 1, 2).to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = net(x)
            dets_all.append(detections_array(decode(out, max_det=MAX_DETS, min_score=args.min_score)))
        for j in range(len(rgb)):
            t = j - ctx
            rows["chunk"].append(f.stem)
            rows["update_idx"].append(int(m.group(1)) if m else -1)
            rows["seq"].append(int(m.group(2)) if m else -1)
            rows["frame"].append(j)
            rows["labelled"].append(t >= 0)
            rows["teacher_enemy_los"].append(float(los[t]) if 0 <= t < len(los) else np.nan)
            rows["teacher_teammate_vis"].append(float(tm[t]) if 0 <= t < len(tm) else np.nan)
    det = np.concatenate(dets_all)
    np.savez_compressed(args.out, detections=det, **{k: np.asarray(v) for k, v in rows.items()},
                        columns=np.array(["yaw_deg_left", "pitch_deg_down", "distance_u", "height_rel_eye_u", "confidence"]),
                        checkpoint=np.array(args.checkpoint), p00=np.float32(P00), p11=np.float32(P11))
    summary = {"frames": int(len(det)), "chunks": len(set(rows["chunk"])), "labelled_frames": int(np.sum(rows["labelled"])),
               "frames_with_detection_at_0.3": int((np.nan_to_num(det[:, :, 4]) >= 0.3).any(-1).sum()), "out": args.out}
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
