#!/usr/bin/env python3
"""Where does a cs2.c PPO checkpoint's real-frame fire rate go? (fire-rate gate drift diagnosis)

For each checkpoint, on a real-frame anchor cache (`scripts/cs2c_anchor_cache.py`; the gate's held-out
cache and the anchor's training cache), with the gate's decision (fire probability >= 0.35):
  - fire rate on enemy-visible frames (the gate's `fire_rate_vis`), split by v2's own decision there
    (kept = still fires where v2 fires; new = fires where v2 does not) and by on / off target
    (labelled turn <= 1.3 deg);
  - fire rate on no-enemy and teammate-only frames;
  - mean fire-logit shift from v2 on enemy, no-enemy and teammate-only frames: a uniform shift points to
    a global bias (the no-fire loss spreading), a shift concentrated on enemy / off-target frames to
    learned holding of fire.

  PYTHONPATH=src python scripts/cs2c_fire_drift.py --ckpt $WS/cs2c_rl/ckpt/v2_best.pt \
      --cache gate=$WS/cs2c_rl/anchor/heldout.pt --cache train=$WS/cs2c_rl/anchor/train.pt \
      --states s0_u650=$WS/cs2c_rl/longrun_s0/update_00650.pt ... --out drift.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from cs2rl.cs2c.anchor import FIRE, AnchorSet, backbone_hash
from cs2rl.cs2c.gates import ON_TARGET_TURN, THRESH, run_policy
from cs2rl.live.ppo import load_stage2_actor


def _rate(x: torch.Tensor) -> float | None:
    return float(x.float().mean()) if x.numel() else None


def drift(logit: torch.Tensor, v2: torch.Tensor, a: AnchorSet) -> dict:
    t = a.t
    enemy, mate = t["enemy"], t["mate"]
    no_enemy, mate_only = ~enemy & ~mate, ~enemy & mate
    fire, fire_v2 = torch.sigmoid(logit) >= THRESH, torch.sigmoid(v2) >= THRESH
    on_t = torch.hypot(t["lab_dy"], t["lab_dp"]) <= ON_TARGET_TURN
    d = logit - v2
    return {
        "fire_rate_vis": _rate(fire[enemy]),
        "kept_where_v2_fires": _rate(fire[enemy & fire_v2]),
        "new_where_v2_holds": _rate(fire[enemy & ~fire_v2]),
        "fire_rate_vis_on_target": _rate(fire[enemy & on_t]),
        "fire_rate_vis_off_target": _rate(fire[enemy & ~on_t]),
        "fire_no_enemy": _rate(fire[no_enemy]),
        "fire_teammate_only": _rate(fire[mate_only]),
        "logit_shift_vis": _rate(d[enemy]),
        "logit_shift_vis_on_target": _rate(d[enemy & on_t]),
        "logit_shift_vis_off_target": _rate(d[enemy & ~on_t]),
        "logit_shift_no_enemy": _rate(d[no_enemy]),
        "logit_shift_teammate_only": _rate(d[mate_only]),
        "p_fire_vis_mean": _rate(torch.sigmoid(logit[enemy])),
        "n_vis": int(enemy.sum()), "n_vis_v2_fires": int((enemy & fire_v2).sum()),
    }  # fmt: skip


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", required=True, help="the base VisualActionPolicy (v2)")
    ap.add_argument("--cache", action="append", required=True, help="name=path of an anchor cache")
    ap.add_argument("--states", nargs="+", default=[], help="name=path of train_cs2c_ppo.py checkpoints")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy, _ = load_stage2_actor(args.ckpt, device=dev, freeze_backbone=True)
    base = {k: v.detach().clone() for k, v in policy.state_dict().items()}
    caches = {}
    for spec in args.cache:
        name, path = spec.split("=", 1)
        caches[name] = AnchorSet(torch.load(path, map_location="cpu", weights_only=False), dev, expect_backbone=backbone_hash(policy))
    rep: dict = {"ckpt": args.ckpt, "results": {}}
    for spec in ["v2=", *args.states]:
        name, path = spec.split("=", 1)
        policy.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["policy"] if path else base)
        rep["results"][name] = {}
        for cname, a in caches.items():
            logit = run_policy(policy, a)["button_logits"][:, FIRE]
            v2 = a.t["v2_button_logits"][:, FIRE].float()
            rep["results"][name][cname] = r = drift(logit, v2, a)
            print(json.dumps({"state": name, "cache": cname, **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}}), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
