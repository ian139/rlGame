#!/usr/bin/env python3
"""Retrain a DAgger student offline on a stored DiskChunkStore, with no fleet.

Uses the live trainer's own update step (`LiveDAggerTrainer.dagger_update(chunks=..., persist=False)`)
under a dummy environment, so losses, weights and optimiser match a live run of the given config.

- `--config-json`: a run's saved `config.json` (e.g. `runs/live_dagger_v2/config.json`) whose `dagger`
  section sets the recipe; `--init` is the starting checkpoint.
- Chunks with update index in `[--holdout-min-update, ...]` are held out (never trained on).
- `--fire-on-target DEG`: relabel fire to `fire AND |teacher label turn| <= DEG` (the v2 rules turn
  0.85 x error, so 1.3 deg of turn is ~1.5 deg of pre-turn error): fire only when already on target.

Usage:
  PYTHONPATH=src python scripts/dagger_offline_train.py --store runs/dagger_store_fl1/chunks \
      --config-json runs/live_dagger_v2/config.json --init runs/live_dagger_v2/best.pt \
      --epochs 2 --holdout-min-update 70 --output-dir runs/offline_v2recipe
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cs2rl.live.dagger import LiveDAggerConfig, LiveDAggerTrainer
from cs2rl.live.live_env import LiveCS2Env, LiveCS2EnvConfig
from cs2rl.live.ppo import jpeg_round_trip
from cs2rl.live.vec_live_env import VectorizedLiveCS2Env
from cs2rl.live.x11_bridge import X11BridgeConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("dagger_offline_train")
FIRE = 7


class _DummyBridge:
    cfg = X11BridgeConfig(target_width=448, target_height=252)

    def capture_rgb(self) -> np.ndarray:
        return np.zeros((252, 448, 3), dtype=np.uint8)

    def apply_action(self, **_kw: Any) -> None:
        pass

    def release_all_inputs(self) -> None:
        pass

    def close(self) -> None:
        pass


class _DummyServer:
    def health(self) -> dict[str, Any]:
        return {"ok": True, "human_players": 1}

    def send_command(self, cmd: str) -> None:
        pass


def chunk_update(path: Path) -> int:
    m = re.search(r"chunk_u(\d+)_", path.name)
    return int(m.group(1)) if m else -1


def relabel_fire_on_target(ch: dict[str, np.ndarray], max_turn_deg: float) -> dict[str, np.ndarray]:
    """Keep a fire label only where the teacher's labelled turn is at most `max_turn_deg`."""
    turn = np.hypot(np.asarray(ch["target_delta_pitch"]), np.asarray(ch["target_delta_yaw"]))
    btn = np.array(ch["target_buttons"], copy=True)
    btn[:, FIRE] = np.where(turn <= max_turn_deg, btn[:, FIRE], 0.0)
    out = dict(ch)
    out["target_buttons"] = btn
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--store", nargs="+", required=True)
    ap.add_argument("--config-json", required=True)
    ap.add_argument("--init", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--chunks-per-update", type=int, default=128)
    ap.add_argument("--holdout-min-update", type=int, default=70)
    ap.add_argument("--fire-on-target", type=float, default=None)
    ap.add_argument(
        "--jpeg-quality",
        type=int,
        default=None,
        help="JPEG round trip of every stored frame (for bases trained on compressed video)",
    )
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    files = [f for d in args.store for f in sorted(Path(d).glob("chunk_*.npz"))]
    train_files = [f for f in files if chunk_update(f) < args.holdout_min_update]
    held = [f for f in files if chunk_update(f) >= args.holdout_min_update]
    n_updates = args.epochs * int(np.ceil(len(train_files) / args.chunks_per_update))
    logger.info("%d chunks: %d train, %d held out (update >= %d); %d updates", len(files),
                len(train_files), len(held), args.holdout_min_update, n_updates)

    raw = json.load(open(args.config_json))
    sec = dict(raw.get("dagger", raw))
    sec.update(
        policy_checkpoint=args.init,
        output_dir=args.output_dir,
        resume_checkpoint=None,
        total_updates=n_updates,
        dagger_epochs=1,
        freeze_backbone=True,
        cache_backbone_tokens=False,
        compile_backbone=False,
        replay_persist=False,
        replay_max_chunks=0,
        replay_mix_ratio=0.0,
        precision="fp32",
        seed=args.seed,
    )
    for k, v in list(sec.items()):
        if isinstance(v, list):
            sec[k] = tuple(v)
    cfg = LiveDAggerConfig(**{k: v for k, v in sec.items() if k in LiveDAggerConfig.__dataclass_fields__})
    env = LiveCS2Env(
        LiveCS2EnvConfig(use_combat_scenarios=False),
        server_client=_DummyServer(),  # type: ignore[arg-type]
        client_bridge=_DummyBridge(),  # type: ignore[arg-type]
    )
    trainer = LiveDAggerTrainer(VectorizedLiveCS2Env([env]), cfg, device=args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "offline_args.json").write_text(json.dumps(vars(args), indent=1))

    rng = np.random.default_rng(args.seed)
    stats: list[dict[str, float]] = []
    t0 = time.time()
    u = 0
    for ep in range(args.epochs):
        order = rng.permutation(len(train_files))
        for start in range(0, len(order), args.chunks_per_update):
            batch = []
            for i in order[start : start + args.chunks_per_update]:
                with np.load(train_files[int(i)]) as z:
                    ch = {k: z[k] for k in z.files}
                if args.fire_on_target is not None:
                    ch = relabel_fire_on_target(ch, args.fire_on_target)
                if args.jpeg_quality is not None:
                    ch["rgb"] = np.stack([jpeg_round_trip(f, args.jpeg_quality) for f in ch["rgb"]])
                batch.append(ch)
            s = trainer.dagger_update(chunks=batch, persist=False)
            u += 1
            stats.append({"update": u, "epoch": ep, **{k: float(v) for k, v in s.items() if isinstance(v, int | float)}})
            if u % 10 == 0 or u == n_updates:
                logger.info("update %d/%d epoch %d loss %.4f act %.4f (%.0f s)", u, n_updates, ep,
                            s.get("total_loss", float("nan")), s.get("action_loss", float("nan")), time.time() - t0)
                trainer.save_checkpoint("latest")
        trainer.save_checkpoint(f"epoch_{ep + 1}")
    (out_dir / "offline_stats.json").write_text(json.dumps(stats))
    logger.info("done in %.0f s", time.time() - t0)


if __name__ == "__main__":
    main()
