"""Empirical frame-vs-label alignment on stored DAgger chunks.

For each target step t with a projected enemy heatmap (computed from the same snapshot as the
teacher label), run v2's spatial heatmap head on the stored frames at t-1, t and t+1 and measure the
distance (in 18x32 patches) from the predicted peak to the nearest labelled cell. If frames and
labels are aligned, offset 0 fits best; a shift would make -1 or +1 fit best, most visibly on steps
where the camera turned a lot between frames.

Usage: frame_label_offset.py <store_dir> <max_chunks> <ckpt>
"""
import sys
from pathlib import Path

import numpy as np
import torch

from cs2rl.live.ppo import load_stage2_actor
from cs2rl.models.action_space import ActionSpace

store, max_chunks, ckpt = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
files = sorted(store.glob("chunk_*_vis.npz"))
rng = np.random.default_rng(0)
files = [files[i] for i in rng.choice(len(files), size=min(max_chunks, len(files)), replace=False)]
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
pol, _ = load_stage2_actor(ckpt, device=dev, freeze_backbone=True)
pol.eval()
yaw_c = np.asarray(ActionSpace(pol.cfg.action_space).yaw_centers)

rows = []  # (turn_into_t, turn_out_of_t, d[-1], d[0], d[+1])
for f in files:
    ch = dict(np.load(f))
    rgb, hm_lab = ch["rgb"], ch["aux_heatmap"]
    ctx = int(ch["ctx_len"])
    n_t = int(ch["target_pitch_bin"].shape[0])
    with torch.no_grad():
        x = torch.from_numpy(rgb).permute(0, 3, 1, 2).to(dev)
        _, _, hm = pol._encode_frames_with_hm(x)
    peaks = hm.float().reshape(hm.shape[0], -1).argmax(-1).cpu().numpy()
    gw = hm.shape[-1]
    prev_yaw = yaw_c[ch["prev_yaw_bin"]] * ch["prev_valid"]  # turn applied just before frame i
    for j in range(n_t):
        i = ctx + j
        if i - 1 < 0 or i + 1 >= rgb.shape[0] or hm_lab[j].max() < 0.5:
            continue
        rr, cc = np.nonzero(hm_lab[j] > 0.5)
        d = []
        for k in (i - 1, i, i + 1):
            pr, pc = divmod(int(peaks[k]), gw)
            d.append(float(np.sqrt((rr - pr) ** 2 + (cc - pc) ** 2).min()))
        rows.append((abs(prev_yaw[i]), abs(prev_yaw[i + 1]), *d))

a = np.asarray(rows)
print(f"{len(files)} chunks, {len(a)} target steps with a labelled enemy")
for name, mask in (
    ("all", np.ones(len(a), bool)),
    ("turn into t >= 3 deg", a[:, 0] >= 3),
    ("turn out of t >= 3 deg", a[:, 1] >= 3),
    ("either >= 5 deg", (a[:, 0] >= 5) | (a[:, 1] >= 5)),
):
    m = a[mask]
    if len(m) == 0:
        continue
    best = np.argmin(m[:, 2:5], axis=1)
    print(
        f"  {name:24s} n={len(m):5d}  mean dist (patches) t-1/t/t+1: "
        f"{m[:, 2].mean():.2f}/{m[:, 3].mean():.2f}/{m[:, 4].mean():.2f}  "
        f"best offset share -1/0/+1: {np.mean(best == 0):.2f}/{np.mean(best == 1):.2f}/{np.mean(best == 2):.2f}"
    )
