#!/usr/bin/env python3
"""Fixed-set overfit gate for live DAgger: can the student fit the teacher's labels at all?

1. Collect about `--frames` teacher-labelled frames on the live fleet with the teacher driving
   (beta = 1), and persist every labelled chunk to a `DiskChunkStore` directory.
2. Split whole episodes 90% train / 10% held out.
3. Score the starting checkpoint on both splits, fine-tune it on the fixed train split only
   (backbone frozen, no replay mixing), and score both splits again after every few updates.

Aim is scored against the split's marginal entropy, the NLL of always predicting the label
frequencies. A student that cannot get well below that on its own training set cannot learn these
labels from pixels, and a full DAgger run on them would not help.

Usage:
  PYTHONPATH=src python scripts/dagger_overfit_gate.py --ckpt runs/live_dagger_v2/best.pt \
      --teacher v2 --frames 5000 --store-dir runs/dagger_store_v1/chunks \
      --output-json runs/overfit_gate/gate.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from cs2rl.live.dagger import (
    TEACHER_PRESETS,
    DiskChunkStore,
    LiveDAggerConfig,
    LiveDAggerTrainer,
    teacher_config_overrides,
)
from cs2rl.live.live_env import LiveCS2EnvConfig
from cs2rl.live.vec_live_env import VectorizedLiveCS2Env, default_worker_specs
from cs2rl.live.x11_bridge import X11BridgeConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("dagger_overfit_gate")

FIRE_BTN = 7


def split_chunks_by_episode(
    trainer: LiveDAggerTrainer, held_out_frac: float, seed: int
) -> tuple[list[dict[str, np.ndarray]], list[dict[str, np.ndarray]], int]:
    """Return `(train_chunks, held_out_chunks, n_episodes)`, assigning whole episodes to one side."""
    episodes: list[list[dict[str, np.ndarray]]] = []
    for buf in trainer.buffers:
        if buf.size == 0:
            continue
        cur: list[dict[str, np.ndarray]] = []
        for ctx_s, ts, e in buf.build_context_chunks(trainer.cfg.chunk_len, trainer.cfg.context_len):
            # build_context_chunks never spans an episode start, so a chunk opening one starts a new episode.
            if cur and bool(buf.episode_start[ts]):
                episodes.append(cur)
                cur = []
            cur.append(trainer._extract_chunk_dict(buf, ctx_s, ts, e))
        if cur:
            episodes.append(cur)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(episodes))
    n_val = max(1, int(round(len(episodes) * held_out_frac)))
    val_ids = {int(i) for i in order[:n_val]}
    train = [c for i, ep in enumerate(episodes) if i not in val_ids for c in ep]
    val = [c for i, ep in enumerate(episodes) if i in val_ids for c in ep]
    return train, val, len(episodes)


def _entropy(labels: np.ndarray) -> float:
    if labels.size == 0:
        return float("nan")
    _, counts = np.unique(labels, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log(p)).sum())


@torch.no_grad()
def score_chunks(trainer: LiveDAggerTrainer, chunks: list[dict[str, np.ndarray]]) -> dict[str, Any]:
    """Aim NLL vs marginal entropy, exact/±1 bin and direction accuracy, fire agreement."""
    pol = trainer.policy
    pol.eval()
    burn = max(0, int(trainer.cfg.context_len) - 1)
    ac_dtype = trainer._autocast_dtype()
    pitch_c = torch.as_tensor(trainer.action_space.pitch_centers, dtype=torch.float32, device=trainer.device)
    yaw_c = torch.as_tensor(trainer.action_space.yaw_centers, dtype=torch.float32, device=trainer.device)
    zero_p = int(torch.argmin(pitch_c.abs()))
    zero_y = int(torch.argmin(yaw_c.abs()))

    rows: dict[str, list[np.ndarray]] = {k: [] for k in (
        "tp", "ty", "pp", "py", "nll_p", "nll_y", "vis", "fire_t", "fire_p"
    )}
    bs = 8
    for start in range(0, len(chunks), bs):
        mb = chunks[start : start + bs]
        max_t = max(int(c["target_pitch_bin"].shape[0]) for c in mb)
        seq_len = burn + max_t
        n = len(mb)
        cache = trainer.cache_mode
        if cache == "backbone_tokens":
            vis_b = torch.zeros((n, seq_len, *mb[0]["backbone_tokens"].shape[1:]), dtype=torch.float16)
        else:
            h, w = mb[0]["rgb"].shape[1:3]
            vis_b = torch.zeros((n, seq_len, 3, h, w), dtype=torch.uint8)
        ctx_valid = torch.zeros((n, seq_len), dtype=torch.bool)
        prev = {
            "valid": torch.zeros((n, seq_len), dtype=torch.bool),
            "pitch_bin": torch.zeros((n, seq_len), dtype=torch.long),
            "yaw_bin": torch.zeros((n, seq_len), dtype=torch.long),
            "buttons": torch.zeros((n, seq_len, 12), dtype=torch.float32),
            "weapon_class": torch.zeros((n, seq_len), dtype=torch.long),
        }
        lens = []
        for bi, ch in enumerate(mb):
            ln = int(ch["target_pitch_bin"].shape[0])
            lo, hi = burn - int(ch.get("ctx_len", 0)), burn + ln
            if cache == "backbone_tokens":
                vis_b[bi, lo:hi] = torch.from_numpy(ch["backbone_tokens"])
            else:
                vis_b[bi, lo:hi] = torch.from_numpy(ch["rgb"]).permute(0, 3, 1, 2)
            ctx_valid[bi, lo:hi] = True
            prev["valid"][bi, lo:hi] = torch.from_numpy(ch["prev_valid"])
            prev["pitch_bin"][bi, lo:hi] = torch.from_numpy(ch["prev_pitch_bin"])
            prev["yaw_bin"][bi, lo:hi] = torch.from_numpy(ch["prev_yaw_bin"])
            prev["buttons"][bi, lo:hi] = torch.from_numpy(ch["prev_buttons"])
            prev["weapon_class"][bi, lo:hi] = torch.from_numpy(ch["prev_weapon_class"])
            lens.append(ln)
        prev_d = {k: v.to(trainer.device) for k, v in prev.items()}
        prev_d["delta_pitch"] = pitch_c[prev_d["pitch_bin"]]
        prev_d["delta_yaw"] = yaw_c[prev_d["yaw_bin"]]
        out = trainer._forward_windows(
            tok_b=vis_b if cache == "backbone_tokens" else None,
            rgb_b=vis_b if cache != "backbone_tokens" else None,
            prev_action_d=prev_d,
            valid_d=ctx_valid.to(trainer.device),
            ac_dtype=ac_dtype,
        )
        for bi, ch in enumerate(mb):
            ln = lens[bi]
            pl = out["pitch_logits"][bi, :ln].float()
            yl = out["yaw_logits"][bi, :ln].float()
            tp = torch.as_tensor(ch["target_pitch_bin"], device=trainer.device, dtype=torch.long)
            ty = torch.as_tensor(ch["target_yaw_bin"], device=trainer.device, dtype=torch.long)
            rows["tp"].append(ch["target_pitch_bin"].astype(np.int64))
            rows["ty"].append(ch["target_yaw_bin"].astype(np.int64))
            rows["pp"].append(pl.argmax(-1).cpu().numpy())
            rows["py"].append(yl.argmax(-1).cpu().numpy())
            rows["nll_p"].append(F.cross_entropy(pl, tp, reduction="none").cpu().numpy())
            rows["nll_y"].append(F.cross_entropy(yl, ty, reduction="none").cpu().numpy())
            rows["vis"].append(np.asarray(ch["aux_enemy_los"]) > 0.5)
            rows["fire_t"].append(np.asarray(ch["target_buttons"])[:, FIRE_BTN] > 0.5)
            rows["fire_p"].append(torch.sigmoid(out["button_logits"][bi, :ln, FIRE_BTN].float()).cpu().numpy())

    a = {k: np.concatenate(v) if v else np.zeros(0) for k, v in rows.items()}

    def _subset(mask: np.ndarray) -> dict[str, Any]:
        tp, ty, pp, py = a["tp"][mask], a["ty"][mask], a["pp"][mask], a["py"][mask]
        if tp.size == 0:
            return {"frames": 0}
        turn = (tp != zero_p) | (ty != zero_y)
        # Direction: sign agreement on each axis where the label turns on that axis, both must agree.
        dir_ok = (
            ((tp == zero_p) | (np.sign(pp - zero_p) == np.sign(tp - zero_p)))
            & ((ty == zero_y) | (np.sign(py - zero_y) == np.sign(ty - zero_y)))
        )
        h_p, h_y = _entropy(tp), _entropy(ty)
        nll_p, nll_y = float(a["nll_p"][mask].mean()), float(a["nll_y"][mask].mean())
        return {
            "frames": int(tp.size),
            "pitch_nll": round(nll_p, 4),
            "pitch_marginal_entropy": round(h_p, 4),
            "pitch_nll_over_entropy": round(nll_p / h_p, 4) if h_p > 0 else None,
            "yaw_nll": round(nll_y, 4),
            "yaw_marginal_entropy": round(h_y, 4),
            "yaw_nll_over_entropy": round(nll_y / h_y, 4) if h_y > 0 else None,
            "pitch_exact": round(float((pp == tp).mean()), 4),
            "yaw_exact": round(float((py == ty).mean()), 4),
            "pitch_pm1": round(float((np.abs(pp - tp) <= 1).mean()), 4),
            "yaw_pm1": round(float((np.abs(py - ty) <= 1).mean()), 4),
            "turn_frames": int(turn.sum()),
            "direction_acc_on_turns": round(float(dir_ok[turn].mean()), 4) if turn.any() else None,
        }

    allm = np.ones_like(a["vis"], dtype=bool)
    fire_t, fire_p, vis = a["fire_t"], a["fire_p"], a["vis"]
    pred = fire_p >= 0.35
    tp_ = int((pred & fire_t).sum())
    prec = tp_ / max(1, int(pred.sum()))
    rec = tp_ / max(1, int(fire_t.sum()))
    return {
        "all": _subset(allm),
        "enemy_visible": _subset(vis),
        "enemy_not_visible": _subset(~vis),
        "fire": {
            "label_rate": round(float(fire_t.mean()), 4) if fire_t.size else None,
            "f1_at_0.35": round(2 * prec * rec / max(1e-9, prec + rec), 4),
            "p_mean_vis": round(float(fire_p[vis].mean()), 4) if vis.any() else None,
            "p_mean_novis": round(float(fire_p[~vis].mean()), 4) if (~vis).any() else None,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/live_dagger_fixed_loop.yaml")
    ap.add_argument("--ckpt", default="runs/live_dagger_v2/best.pt")
    ap.add_argument("--teacher", choices=sorted(TEACHER_PRESETS), required=True)
    ap.add_argument("--frames", type=int, default=5000)
    ap.add_argument("--num-workers", type=int, default=10)
    ap.add_argument("--workers", type=int, nargs="+", default=None,
                    help="Worker indices to use instead of 0..num-workers-1 (e.g. clients relaunched at another render setting)")
    ap.add_argument("--capture-resample", choices=["bilinear", "box"], default=None,
                    help="Downscale filter when the client renders larger than 448x252 (box = area)")
    ap.add_argument("--bot-difficulty", type=int, default=0)
    ap.add_argument("--host-timescale", type=float, default=0.9)
    ap.add_argument("--held-out-frac", type=float, default=0.10)
    ap.add_argument("--updates", type=int, default=12, help="dagger_update calls on the fixed train split")
    ap.add_argument("--score-every", type=int, default=3)
    ap.add_argument("--store-dir", required=True, help="DiskChunkStore directory for every labelled chunk")
    ap.add_argument("--output-json", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    raw = yaml.safe_load(open(args.config, encoding="utf-8"))
    env_sec = {k: v for k, v in raw["env"].items() if hasattr(LiveCS2EnvConfig, k)}
    env_sec.update(host_timescale=float(args.host_timescale), bot_difficulty=int(args.bot_difficulty))
    if isinstance(env_sec.get("scenario_names"), list):
        env_sec["scenario_names"] = tuple(env_sec["scenario_names"])
    env_cfg = LiveCS2EnvConfig(**env_sec)
    bridge_cfg = X11BridgeConfig(**{k: v for k, v in raw["bridge"].items() if hasattr(X11BridgeConfig, k)})
    if args.capture_resample is not None:
        bridge_cfg = dataclasses.replace(bridge_cfg, capture_resample=args.capture_resample)
    # Same teacher as the matching eval_ab arm: defaults plus the named preset, nothing from yaml.
    d_sec = teacher_config_overrides(raw["dagger"], args.teacher)
    d_sec.update(
        policy_checkpoint=args.ckpt,
        output_dir=str(Path(args.output_json).parent / "gate_trainer"),
        rollout_steps=int(args.frames),
        total_updates=int(args.updates),
        compile_backbone=False,
        freeze_backbone=True,
        backbone_unfreeze_blocks=0,
        beta_start=1.0,  # teacher drives: labels describe the teacher's own trajectory
        beta_min=1.0,
        replay_persist=False,  # the gate persists chunks itself, once, and never mixes replay in
        replay_max_chunks=0,
        replay_mix_ratio=0.0,
        eval_every_updates=0,
        seed=int(args.seed),
    )
    for k in ("replay_load_dirs",):
        if isinstance(d_sec.get(k), list):
            d_sec[k] = tuple(d_sec[k])
    cfg = LiveDAggerConfig(**{k: v for k, v in d_sec.items() if hasattr(LiveDAggerConfig, k)})

    specs = default_worker_specs(args.num_workers, base_bridge_port=27099, base_display_num=10)
    if args.workers is not None:
        all_specs = default_worker_specs(max(args.workers) + 1, base_bridge_port=27099, base_display_num=10)
        specs = [all_specs[i] for i in args.workers]
    vec_env = VectorizedLiveCS2Env.from_worker_specs(specs, env_cfg_template=env_cfg, bridge_cfg_template=bridge_cfg)
    trainer = LiveDAggerTrainer(vec_env, cfg, device=torch.device("cuda"))
    t0 = time.perf_counter()
    try:
        roll = trainer.collect_rollout()
    finally:
        vec_env.close()
    collect_sec = time.perf_counter() - t0

    train, val, n_eps = split_chunks_by_episode(trainer, args.held_out_frac, args.seed)
    store = DiskChunkStore(Path(args.store_dir))
    for ch in (*train, *val):
        store.add(ch, has_vis=bool((ch["aux_enemy_los"] > 0.5).any()), update_idx=0)
    logger.info(
        "collected %d frames in %.0fs: %d episodes, %d train / %d held-out chunks, store has %d chunks",
        sum(b.size for b in trainer.buffers), collect_sec, n_eps, len(train), len(val), len(store),
    )

    curve: list[dict[str, Any]] = [
        {"update": 0, "train": score_chunks(trainer, train), "held_out": score_chunks(trainer, val)}
    ]
    logger.info("before: %s", json.dumps({k: curve[0][k]["all"] for k in ("train", "held_out")}))
    losses: list[dict[str, float]] = []
    for u in range(1, int(args.updates) + 1):
        losses.append(trainer.dagger_update(chunks=train, persist=False))
        if u % int(args.score_every) == 0 or u == int(args.updates):
            point = {"update": u, "train": score_chunks(trainer, train), "held_out": score_chunks(trainer, val)}
            curve.append(point)
            logger.info("update %d: %s", u, json.dumps({k: point[k]["all"] for k in ("train", "held_out")}))

    report = {
        "ckpt": args.ckpt,
        "teacher": args.teacher,
        "frames_collected": int(sum(b.size for b in trainer.buffers)),
        "episodes": n_eps,
        "train_chunks": len(train),
        "held_out_chunks": len(val),
        "store_dir": str(args.store_dir),
        "collect_sec": round(collect_sec, 1),
        "rollout_stats": {k: v for k, v in roll.items() if isinstance(v, int | float)},
        "updates": int(args.updates),
        "dagger_epochs_per_update": int(cfg.dagger_epochs),
        "lr": float(cfg.lr),
        "losses": losses,
        "curve": curve,
    }
    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
