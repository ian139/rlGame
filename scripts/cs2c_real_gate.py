#!/usr/bin/env python3
"""Offline real-frame gates for cs2.c-trained checkpoints, against v2, on held-out real windows.

From the held-out anchor cache (`scripts/cs2c_anchor_cache.py`): runs each checkpoint's temporal head on
the cached frame features (backbone frozen, so features are shared with v2) and compares with v2's cached
outputs. Gates (docs/cs2c_pixel_rl.md):
- fire rate (p >= 0.35) on no-enemy frames <= 1.5x v2's;
- fire rate on teammate-only frames <= 1.5x v2's;
- share of no-enemy steps whose expected turn exceeds 5 deg <= v2's + 0.05;
- enemy-visible: expected-aim error to the teacher's turn (p50) <= v2's x 1.1; fire rate >= 0.85 x v2's; on-target
  fire precision (fires whose labelled turn is <= 1.3 deg) >= v2's - 0.02. Fire F1 vs the teacher is logged, not gated.

Usage: cs2c_real_gate.py --cache runs/cs2c_anchor/heldout.pt --base runs/live_dagger_v2/best.pt CKPT [CKPT ...]
(each CKPT a `train_cs2c_ppo.py` checkpoint with a "policy" state dict).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cs2rl.cs2c.anchor import HEADS, AnchorSet, backbone_hash
from cs2rl.cs2c.gates import gates, metrics, run_policy
from cs2rl.live.ppo import load_stage2_actor
from cs2rl.models.action_space import ActionSpace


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
