"""Offline real-frame gates (docs/cs2c_pixel_rl.md): a checkpoint vs v2 on held-out real windows.

Shared by `scripts/cs2c_real_gate.py` and the in-run gates of `scripts/train_cs2c_ppo.py`.
"""

from __future__ import annotations

import numpy as np
import torch

from cs2rl.cs2c.anchor import FIRE, HEADS, AnchorSet, last_step

THRESH = 0.35
ON_TARGET_TURN = 1.3  # same rule as the `teacher:v2:fire73:ontarget` relabel (dagger_offline_train --fire-on-target 1.3)


def metrics(out: dict[str, torch.Tensor], a: AnchorSet, yc: torch.Tensor, pc: torch.Tensor) -> dict[str, float]:
    t = a.t
    fire = torch.sigmoid(out["button_logits"][:, FIRE].float()) >= THRESH
    ev_y = torch.softmax(out["yaw_logits"].float(), -1) @ yc
    ev_p = torch.softmax(out["pitch_logits"].float(), -1) @ pc
    turn = torch.hypot(ev_y, ev_p)
    enemy, mate = t["enemy"], t["mate"]
    no_enemy = ~enemy & ~mate
    mate_only = ~enemy & mate
    err = torch.hypot(ev_y - t["lab_dy"], ev_p - t["lab_dp"])[enemy]
    lab_fire = t["lab_fire"][enemy]
    f_vis = fire[enemy]
    tp = (f_vis & lab_fire).sum().item()
    f1 = 2 * tp / max(1, f_vis.sum().item() + lab_fire.sum().item())
    on_target = torch.hypot(t["lab_dy"], t["lab_dp"])[enemy] <= ON_TARGET_TURN
    precision = float(on_target[f_vis].float().mean()) if bool(f_vis.any()) else float("nan")
    return {
        "fire_no_enemy": float(fire[no_enemy].float().mean()) if no_enemy.any() else float("nan"),
        "fire_teammate_only": float(fire[mate_only].float().mean()) if mate_only.any() else float("nan"),
        "turn_gt5_no_enemy": float((turn[no_enemy | mate_only] > 5.0).float().mean()),
        "aim_err_p50_vis": float(err.median()),
        "fire_rate_vis": float(f_vis.float().mean()),
        "on_target_fire_precision": precision,
        "fire_f1_vis": f1,  # logged only: the v2-rules teacher's labels reward firing during turns up to 8 deg off
        "n_no_enemy": int(no_enemy.sum()),
        "n_teammate_only": int(mate_only.sum()),
        "n_vis": int(enemy.sum()),
    }


def gates(m: dict[str, float], v2: dict[str, float]) -> dict[str, bool]:
    def le(x: float, y: float) -> bool:
        return bool(np.isnan(x) or x <= y)

    return {
        "fire_no_enemy": le(m["fire_no_enemy"], 1.5 * v2["fire_no_enemy"]),
        "fire_teammate_only": le(m["fire_teammate_only"], 1.5 * v2["fire_teammate_only"]),
        "turn_gt5_no_enemy": m["turn_gt5_no_enemy"] <= v2["turn_gt5_no_enemy"] + 0.05,
        "aim_err_p50_vis": m["aim_err_p50_vis"] <= 1.1 * v2["aim_err_p50_vis"],
        "fire_rate_vis": m["fire_rate_vis"] >= 0.85 * v2["fire_rate_vis"],
        "on_target_fire_precision": (not np.isnan(m["on_target_fire_precision"]))
        and m["on_target_fire_precision"] >= v2["on_target_fire_precision"] - 0.02,
    }


@torch.no_grad()
def run_policy(policy: torch.nn.Module, a: AnchorSet, batch: int = 2048) -> dict[str, torch.Tensor]:
    policy.eval()
    outs: dict[str, list[torch.Tensor]] = {k: [] for k in HEADS}
    for s in range(0, a.n, batch):
        b = a.batch(torch.arange(s, min(a.n, s + batch), device=a.device))
        o = last_step(policy.forward_from_frame_features(b["win"], valid_frames=b["valid"]))
        for k in HEADS:
            outs[k].append(o[k].float())
    return {k: torch.cat(v) for k, v in outs.items()}


