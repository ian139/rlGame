#!/usr/bin/env python3
"""Offline real-frame gates for cs2.c-trained checkpoints, against v2, on held-out real windows.

From the held-out anchor cache (`scripts/cs2c_anchor_cache.py`): runs each checkpoint's temporal head on
the cached frame features (backbone frozen, so features are shared with v2) and compares with v2's cached
outputs. Gates (docs/cs2c_pixel_rl.md):
- fire rate (p >= 0.35) on no-enemy frames <= 1.5x v2's;
- fire rate on teammate-only frames <= 1.5x v2's;
- share of no-enemy steps whose expected turn exceeds 5 deg <= v2's + 0.05;
- enemy-visible: expected-aim error to the teacher's turn (p50) <= v2's x 1.1 and fire F1 vs teacher >= v2's - 0.02.

Usage: cs2c_real_gate.py --cache runs/cs2c_anchor/heldout.pt --base runs/live_dagger_v2/best.pt CKPT [CKPT ...]
(each CKPT a `train_cs2c_ppo.py` checkpoint with a "policy" state dict).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cs2rl.cs2c.anchor import FIRE, HEADS, AnchorSet, backbone_hash, last_step
from cs2rl.live.ppo import load_stage2_actor
from cs2rl.models.action_space import ActionSpace

THRESH = 0.35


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
    return {
        "fire_no_enemy": float(fire[no_enemy].float().mean()) if no_enemy.any() else float("nan"),
        "fire_teammate_only": float(fire[mate_only].float().mean()) if mate_only.any() else float("nan"),
        "turn_gt5_no_enemy": float((turn[no_enemy | mate_only] > 5.0).float().mean()),
        "aim_err_p50_vis": float(err.median()),
        "fire_f1_vis": f1,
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
        "fire_f1_vis": m["fire_f1_vis"] >= v2["fire_f1_vis"] - 0.02,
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", required=True)
    ap.add_argument("--base", required=True, help="the v2 checkpoint the cache was built from")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    ap.add_argument("--output-json", default=None)
    ap.add_argument("ckpts", nargs="*")
    args = ap.parse_args()
    dev = torch.device(args.device)
    policy, _ = load_stage2_actor(args.base, device=dev, freeze_backbone=True)
    a = AnchorSet(torch.load(args.cache, map_location="cpu", weights_only=False), dev, expect_backbone=backbone_hash(policy))
    space = ActionSpace(policy.cfg.action_space)
    yc = torch.as_tensor(np.asarray(space.yaw_centers), dtype=torch.float32, device=dev)
    pc = torch.as_tensor(np.asarray(space.pitch_centers), dtype=torch.float32, device=dev)
    v2 = metrics({k: a.t[f"v2_{k}"].float() for k in HEADS}, a, yc, pc)
    v2_live = metrics(run_policy(policy, a), a, yc, pc)  # cross-check: the head rerun reproduces the cache
    report = {"v2": v2, "v2_rerun": v2_live, "ckpts": {}}
    print(json.dumps({"v2": v2}), flush=True)
    for ck in args.ckpts:
        sd = torch.load(ck, map_location="cpu", weights_only=False)["policy"]
        policy.load_state_dict(sd)
        if backbone_hash(policy) != a.meta["backbone"]:
            raise ValueError(f"{ck}: backbone differs from the cache's (not frozen?)")
        m = metrics(run_policy(policy, a), a, yc, pc)
        g = gates(m, v2)
        report["ckpts"][ck] = {"metrics": m, "gates": g, "pass": all(g.values())}
        print(json.dumps({"ckpt": ck, **m, "gates": g, "pass": all(g.values())}), flush=True)
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
