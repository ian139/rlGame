#!/usr/bin/env python3
"""Export a cs2.c PPO checkpoint (`train_cs2c_ppo.py`: {"policy": state_dict, ...}) as a stage-2 policy
checkpoint that the live tools load (`load_stage2_actor`: eval_ab `--ckpt-a`, record_eval_reel).

The PPO policy was built from the base checkpoint (v2) and only its weights changed, so the export is the
base payload (config, everything else) with its state dict replaced. It checks that the exported file loads
to exactly the PPO policy's weights, and records the sources' sha256 in the payload.

  python scripts/cs2c_export_policy.py --base runs/live_dagger_v2/best.pt \
      --state runs/cs2c_longrun_best/s2_update_00780.pt --out runs/cs2c_longrun_best/s2_u780_stage2.pt
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch

from cs2rl.live.ppo import load_stage2_actor


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", required=True)
    ap.add_argument("--state", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    payload = torch.load(args.base, map_location="cpu", weights_only=False)
    key = next(k for k in ("model", "model_state_dict", "state_dict") if isinstance(payload.get(k), dict))
    ppo = torch.load(args.state, map_location="cpu", weights_only=False)
    payload[key] = {k: v.detach().cpu() for k, v in ppo["policy"].items()}
    payload["cs2c_export"] = {"base": args.base, "base_sha256": sha256(args.base), "state": args.state,
                              "state_sha256": sha256(args.state), "update": ppo.get("update"), "gate": ppo.get("gate")}  # fmt: skip
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.out)
    policy, _ = load_stage2_actor(args.out, device="cpu", freeze_backbone=True)
    got = policy.state_dict()
    bad = [k for k, v in ppo["policy"].items() if k not in got or not torch.equal(got[k].cpu(), v.cpu())]
    if bad:
        raise SystemExit(f"exported weights differ from the PPO policy: {bad[:5]}")
    print(f"{args.out}: {len(got)} tensors match the PPO policy; sha256 {sha256(args.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
