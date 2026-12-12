#!/usr/bin/env python3
"""Build the real-frame anchor caches (train and held-out) for cs2.c PPO and the offline gates.

Train = chunks with update < `--holdout-min-update` from `--store`; held-out = the rest plus every chunk in
`--holdout-store` (the overfit-gate store), matching the offline retrains' split. Features and v2 logits
come from `--ckpt` (v2, backbone frozen in PPO). Runs where the chunks are (the Mac, MPS).

Usage:
  PYTHONPATH=src python scripts/cs2c_anchor_cache.py --store runs/dagger_store_fl1/chunks \
      --holdout-store runs/overfit_gate/store --ckpt runs/live_dagger_v2/best.pt --out runs/cs2c_anchor
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from cs2rl.cs2c.anchor import build_cache, split_files
from cs2rl.live.ppo import load_stage2_actor


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--store", nargs="+", required=True)
    ap.add_argument("--holdout-store", nargs="*", default=[])
    ap.add_argument("--holdout-min-update", type=int, default=70)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--jpeg-quality", type=int, default=None, help="only for bases trained on compressed video")
    ap.add_argument("--max-chunks", type=int, default=None, help="per split, for quick tests")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    policy, _ = load_stage2_actor(args.ckpt, device=dev, freeze_backbone=True)
    train, held = split_files(args.store, args.holdout_min_update, args.holdout_store)
    if args.max_chunks:
        train, held = train[: args.max_chunks], held[: args.max_chunks]
    for name, files in (("heldout", held), ("train", train)):
        t0 = time.time()
        cache = build_cache(policy, files, dev, jpeg_quality=args.jpeg_quality)
        cache["meta"].update(ckpt=args.ckpt, split=name, chunks=len(files), stores=args.store, holdout_stores=args.holdout_store)
        torch.save(cache, out / f"{name}.pt")
        print(json.dumps({"split": name, **{k: v for k, v in cache["meta"].items() if k != "skipped"},
                          "skipped": len(cache["meta"]["skipped"]), "sec": round(time.time() - t0)}), flush=True)


if __name__ == "__main__":
    main()
