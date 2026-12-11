"""Diagnosis items 1 and 2 on stored DAgger chunks (teacher labels, student-driven frames).

Usage: student_diag.py <store_dir> <min_update> <max_chunks> <ckpt> [<ckpt> ...]
1. Aim decoders (argmax, expected value, T=0.25 sampling) vs the teacher's labelled yaw turn on
   enemy-visible target steps: |error| p50/p90, sign agreement, overshoot rate, student |turn| p90.
2. Fire probability by the teacher's labelled turn size (a proxy for aim error: v2 rules turn
   0.85 x error), on enemy-visible steps.
"""
import re
import sys
from pathlib import Path

import numpy as np
import torch

from cs2rl.live.ppo import load_stage2_actor
from cs2rl.models.action_space import ActionSpace

store, min_upd, max_chunks, ckpts = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:]
files = [f for f in sorted(store.glob("chunk_u*_vis.npz")) if int(re.search(r"chunk_u(\d+)_", f.name).group(1)) >= min_upd]
rng = np.random.default_rng(1)
files = [files[i] for i in rng.choice(len(files), size=min(max_chunks, len(files)), replace=False)]
chunks = [dict(np.load(f)) for f in files]
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"{len(chunks)} vis chunks from update >= {min_upd}")
FIRE = 7

for ck in ckpts:
    pol, _ = load_stage2_actor(ck, device=dev, freeze_backbone=True)
    pol.eval()
    space = ActionSpace(pol.cfg.action_space)
    yc = torch.as_tensor(np.asarray(space.yaw_centers), dtype=torch.float32, device=dev)
    rows = {k: [] for k in ("lab", "am", "ev", "s25", "fire", "pzero", "pbig")}
    for ch in chunks:
        rgb = torch.from_numpy(ch["rgb"]).permute(0, 3, 1, 2).unsqueeze(0).to(dev)
        n_t = int(ch["target_yaw_bin"].shape[0])
        pad = max(0, 15 - int(ch["ctx_len"]))
        valid = torch.ones((1, rgb.shape[1] + pad), dtype=torch.bool, device=dev)
        if pad:
            rgb = torch.cat([torch.zeros((1, pad, *rgb.shape[2:]), dtype=rgb.dtype, device=dev), rgb], 1)
            valid[0, :pad] = False
        with torch.no_grad():
            out = pol.forward_windows(rgb, visual_kind="rgb", window=16, valid_frames=valid)
        yl = out["yaw_logits"][0, -n_t:].float()
        p = torch.softmax(yl, -1)
        vis = torch.as_tensor(np.asarray(ch["aux_enemy_los"]) > 0.5, device=dev)
        rows["lab"].append(yc[torch.as_tensor(ch["target_yaw_bin"], device=dev).long()][vis].cpu().numpy())
        rows["am"].append(yc[yl.argmax(-1)][vis].cpu().numpy())
        rows["ev"].append((p @ yc)[vis].cpu().numpy())
        rows["s25"].append(yc[torch.multinomial(torch.softmax(yl / 0.25, -1), 1)[:, 0]][vis].cpu().numpy())
        rows["fire"].append(torch.sigmoid(out["button_logits"][0, -n_t:, FIRE].float())[vis].cpu().numpy())
        rows["pzero"].append(p[:, (yc.abs() < 0.5)].sum(-1)[vis].cpu().numpy())
        rows["pbig"].append(p[:, (yc.abs() >= 10)].sum(-1)[vis].cpu().numpy())
    a = {k: np.concatenate(v) for k, v in rows.items()}
    lab = a["lab"]
    print(f"\n== {Path(ck).name}: {len(lab)} enemy-visible steps; teacher |yaw turn| p50/p90/p99 "
          f"{np.percentile(np.abs(lab), 50):.2f}/{np.percentile(np.abs(lab), 90):.2f}/{np.percentile(np.abs(lab), 99):.2f}")
    turn = np.abs(lab) >= 0.5
    for name in ("am", "ev", "s25"):
        s = a[name]
        err = np.abs(s - lab)
        sign = np.mean(np.sign(s[turn]) == np.sign(lab[turn])) if turn.any() else float("nan")
        over = np.mean((np.sign(s) == np.sign(lab)) & (np.abs(s) > 1.5 * np.abs(lab) + 1.0))
        wild = np.mean((np.abs(s) >= 10) & (np.abs(lab) < 3))
        print(f"  {name:4s} |err| p50/p90 {np.percentile(err, 50):5.2f}/{np.percentile(err, 90):5.2f}  sign agree (label>=0.5) {sign:.3f}  "
              f"overshoot {over:.3f}  |turn|>=10 while label<3: {wild:.3f}  student |turn| p50/p90 {np.percentile(np.abs(s), 50):.2f}/{np.percentile(np.abs(s), 90):.2f}")
    print(f"  prob mass |yaw|<0.5: p50 {np.percentile(a['pzero'], 50):.2f}; |yaw|>=10: p50/p90 {np.percentile(a['pbig'], 50):.2f}/{np.percentile(a['pbig'], 90):.2f}")
    err_proxy = np.abs(lab) / 0.85
    for lo, hi in ((0, 2), (2, 10), (10, 1e9)):
        m = (err_proxy >= lo) & (err_proxy < hi)
        if m.any():
            print(f"  fire_p | label-implied aim error {lo}-{hi if hi < 1e9 else 'inf'} deg: mean {a['fire'][m].mean():.3f}  frac>=0.35 {np.mean(a['fire'][m] >= 0.35):.3f}  (n={int(m.sum())})")
