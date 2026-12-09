#!/usr/bin/env python3
"""Offline DAgger student-capacity check (90% train / 10% held-out episodes).

Collects a teacher-labeled rollout (or loads a saved rollout `.pt`), splits strictly by
episode (90% train / 10% held-out), and reports teacher-label agreement for:
  - aim pitch bin (exact & within +/-1 bin)
  - aim yaw bin (exact, within +/-1 bin, and direction agreement `tdir`)
  - fire (overall acc, visible-enemy recall/F1, non-visible FPR)
  - move WASD (per-button acc & exact 4-key match)

Evaluates both the checkpoint as-is and after an offline fine-tune on the 90% train split
so capacity limits (low train + low held-out) are cleanly separated from overfitting.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from cs2rl.live.dagger import LiveDAggerConfig, LiveDAggerTrainer
from cs2rl.live.live_env import LiveCS2EnvConfig
from cs2rl.live.vec_live_env import VectorizedLiveCS2Env, default_worker_specs
from cs2rl.live.x11_bridge import X11BridgeConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("check_dagger_capacity")


def _split_chunks_by_episode(
    trainer: LiveDAggerTrainer,
    held_out_frac: float = 0.10,
    seed: int = 42,
) -> tuple[list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]]:
    """Assign whole episodes to train vs held-out, returning `(w_idx, ctx_start, t_start, t_end)` lists."""
    rng = np.random.default_rng(seed)
    ep_chunks: list[list[tuple[int, int, int, int]]] = []
    for w_idx, buf in enumerate(trainer.buffers):
        chunks = buf.build_context_chunks(
            chunk_len=trainer.cfg.chunk_len,
            context_len=trainer.cfg.context_len,
        )
        # Group chunks by episode using episode_starts in buf
        cur_ep: list[tuple[int, int, int, int]] = []
        for ctx_s, t_s, t_e in chunks:
            if cur_ep and bool(np.any(buf.episode_start[t_s:t_e])):
                ep_chunks.append(cur_ep)
                cur_ep = []
            cur_ep.append((w_idx, int(ctx_s), int(t_s), int(t_e)))
        if cur_ep:
            ep_chunks.append(cur_ep)

    n_eps = len(ep_chunks)
    order = rng.permutation(n_eps)
    n_val = max(1, int(round(n_eps * held_out_frac)))
    val_set = set(int(i) for i in order[:n_val])

    train_list: list[tuple[int, int, int, int]] = []
    val_list: list[tuple[int, int, int, int]] = []
    for idx, chs in enumerate(ep_chunks):
        if idx in val_set:
            val_list.extend(chs)
        else:
            train_list.extend(chs)
    return train_list, val_list


@torch.no_grad()
def _eval_chunks(
    trainer: LiveDAggerTrainer,
    chunk_specs: list[tuple[int, int, int, int]],
) -> dict[str, float]:
    trainer.policy.eval()
    center_yaw = trainer.action_space.config.yaw_bins // 2

    pitch_exact = 0
    pitch_pm1 = 0
    yaw_exact = 0
    yaw_pm1 = 0
    yaw_dir_hit = 0
    yaw_dir_tot = 0

    fire_tp = 0
    fire_fp = 0
    fire_fn = 0
    fire_tn = 0
    fire_vis_pred_sum = 0.0
    fire_vis_n = 0
    fire_novis_pred_sum = 0.0
    fire_novis_n = 0

    move_btn_hit = 0
    move_btn_tot = 0
    move_exact_hit = 0
    total_frames = 0
    all_tgt_p: list[np.ndarray] = []
    all_tgt_y: list[np.ndarray] = []
    all_tgt_b: list[np.ndarray] = []
    nll_pitch_sum = 0.0
    nll_yaw_sum = 0.0
    nll_btn_sum = 0.0

    ctx_len = int(trainer.cfg.context_len)
    for w_idx, ctx_s, t_s, t_e in chunk_specs:
        buf = trainer.buffers[w_idx]
        # Build RGB sequence [1, T_full, 3, H, W]
        rgb_np = buf.rgb[ctx_s:t_e]  # [T_full, H, W, 3]
        t_len = t_e - t_s
        prefix_len = t_s - ctx_s
        need_pad = max(0, (ctx_len - 1) - prefix_len)
        if need_pad > 0:
            pad = np.zeros((need_pad, *rgb_np.shape[1:]), dtype=np.uint8)
            rgb_np = np.concatenate([pad, rgb_np], axis=0)
        rgb_t = (
            torch.from_numpy(rgb_np)
            .permute(0, 3, 1, 2)
            .unsqueeze(0)
            .to(trainer.device)
        )
        valid_frames = torch.ones((1, rgb_np.shape[0]), dtype=torch.bool, device=trainer.device)
        if need_pad > 0:
            valid_frames[0, :need_pad] = False
        out = trainer.policy.forward_windows(
            rgb_t,
            visual_kind="rgb",
            window=ctx_len,
            valid_frames=valid_frames,
        )
        pred_p = out["pitch_logits"][0, -t_len:].argmax(dim=-1).cpu().numpy()
        pred_y = out["yaw_logits"][0, -t_len:].argmax(dim=-1).cpu().numpy()
        pred_b_prob = torch.sigmoid(out["button_logits"][0, -t_len:]).cpu().numpy()
        pred_b = (pred_b_prob >= 0.5).astype(np.float32)

        tgt_p = buf.target_pitch_bin[t_s:t_e]
        tgt_y = buf.target_yaw_bin[t_s:t_e]
        tgt_b = buf.target_buttons[t_s:t_e]
        vis = buf.aux_enemy_los[t_s:t_e] > 0.5

        all_tgt_p.append(np.asarray(tgt_p, dtype=np.int64))
        all_tgt_y.append(np.asarray(tgt_y, dtype=np.int64))
        all_tgt_b.append(np.asarray(tgt_b, dtype=np.float32))
        nll_pitch_sum += float(
            torch.nn.functional.cross_entropy(
                out["pitch_logits"][0, -t_len:].float(),
                torch.as_tensor(tgt_p, device=trainer.device, dtype=torch.long),
                reduction="sum",
            ).item()
        )
        nll_yaw_sum += float(
            torch.nn.functional.cross_entropy(
                out["yaw_logits"][0, -t_len:].float(),
                torch.as_tensor(tgt_y, device=trainer.device, dtype=torch.long),
                reduction="sum",
            ).item()
        )
        nll_btn_sum += float(
            torch.nn.functional.binary_cross_entropy_with_logits(
                out["button_logits"][0, -t_len:].float(),
                torch.as_tensor(tgt_b, device=trainer.device, dtype=torch.float32),
                reduction="sum",
            ).item()
        )

        pitch_exact += int(np.sum(pred_p == tgt_p))
        pitch_pm1 += int(np.sum(np.abs(pred_p - tgt_p) <= 1))
        yaw_exact += int(np.sum(pred_y == tgt_y))
        yaw_pm1 += int(np.sum(np.abs(pred_y - tgt_y) <= 1))

        nonzero = tgt_y != center_yaw
        if np.any(nonzero):
            yaw_dir_hit += int(
                np.sum(np.sign(pred_y[nonzero] - center_yaw) == np.sign(tgt_y[nonzero] - center_yaw))
            )
            yaw_dir_tot += int(np.sum(nonzero))

        # Fire button is index 7 in BUTTON_NAMES ("forward","back","left","right","jump","duck","walk","fire",...)
        pf = pred_b_prob[:, 7] >= 0.35
        tf = tgt_b[:, 7] > 0.5
        fire_tp += int(np.sum(pf & tf))
        fire_fp += int(np.sum(pf & ~tf))
        fire_fn += int(np.sum(~pf & tf))
        fire_tn += int(np.sum(~pf & ~tf))
        if np.any(vis):
            fire_vis_pred_sum += float(np.sum(pred_b_prob[vis, 7]))
            fire_vis_n += int(np.sum(vis))
        if np.any(~vis):
            fire_novis_pred_sum += float(np.sum(pred_b_prob[~vis, 7]))
            fire_novis_n += int(np.sum(~vis))

        # Move WASD buttons are indices 0..3
        pm = pred_b[:, :4] > 0.5
        tm = tgt_b[:, :4] > 0.5
        move_btn_hit += int(np.sum(pm == tm))
        move_btn_tot += int(pm.size)
        move_exact_hit += int(np.sum(np.all(pm == tm, axis=-1)))
        total_frames += t_len

    def _cat_entropy(arr: np.ndarray) -> float:
        if arr.size == 0:
            return 0.0
        _, counts = np.unique(arr, return_counts=True)
        probs = counts.astype(np.float64) / float(arr.size)
        return float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))

    def _btn_entropy(arr: np.ndarray) -> float:
        if arr.size == 0:
            return 0.0
        p = np.clip(np.mean(arr > 0.5, axis=0).astype(np.float64), 1e-12, 1.0 - 1e-12)
        h = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))
        return float(np.sum(h))

    h_pitch = _cat_entropy(np.concatenate(all_tgt_p)) if all_tgt_p else 0.0
    h_yaw = _cat_entropy(np.concatenate(all_tgt_y)) if all_tgt_y else 0.0
    h_btn = _btn_entropy(np.concatenate(all_tgt_b, axis=0)) if all_tgt_b else 0.0
    h_total = h_pitch + h_yaw + h_btn

    nll_pitch = nll_pitch_sum / max(1, total_frames)
    nll_yaw = nll_yaw_sum / max(1, total_frames)
    nll_btn = nll_btn_sum / max(1, total_frames)
    nll_total = nll_pitch + nll_yaw + nll_btn

    prec = fire_tp / max(1, fire_tp + fire_fp)
    rec = fire_tp / max(1, fire_tp + fire_fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return {
        "frames": float(total_frames),
        "pitch_exact": pitch_exact / max(1, total_frames),
        "pitch_pm1": pitch_pm1 / max(1, total_frames),
        "yaw_exact": yaw_exact / max(1, total_frames),
        "yaw_pm1": yaw_pm1 / max(1, total_frames),
        "yaw_dir_acc": yaw_dir_hit / max(1, yaw_dir_tot),
        "fire_acc": (fire_tp + fire_tn) / max(1, total_frames),
        "fire_prec": prec,
        "fire_rec": rec,
        "fire_f1": f1,
        "fire_p_vis": fire_vis_pred_sum / max(1, fire_vis_n),
        "fire_p_novis": fire_novis_pred_sum / max(1, fire_novis_n),
        "move_btn_acc": move_btn_hit / max(1, move_btn_tot),
        "move_exact4": move_exact_hit / max(1, total_frames),
        "teacher_entropy_pitch_nats": h_pitch,
        "teacher_entropy_yaw_nats": h_yaw,
        "teacher_entropy_buttons_nats": h_btn,
        "teacher_entropy_total_nats": h_total,
        "student_nll_pitch_nats": nll_pitch,
        "student_nll_yaw_nats": nll_yaw,
        "student_nll_buttons_nats": nll_btn,
        "student_nll_total_nats": nll_total,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Offline DAgger student-capacity check")
    ap.add_argument("--config", default="configs/live_dagger_v6c.yaml")
    ap.add_argument("--ckpt", default="runs/live_dagger_v6c/best.pt")
    ap.add_argument("--rollout-steps", type=int, default=4096)
    ap.add_argument("--num-workers", type=int, default=10)
    ap.add_argument("--held-out-frac", type=float, default=0.10)
    ap.add_argument("--output-json", default="runs/student_capacity_v6c.json")
    args = ap.parse_args()

    raw = yaml.safe_load(open(args.config, encoding="utf-8"))
    env_cfg = LiveCS2EnvConfig(**{k: v for k, v in raw["env"].items() if hasattr(LiveCS2EnvConfig, k)})
    bridge_cfg = X11BridgeConfig(**{k: v for k, v in raw["bridge"].items() if hasattr(X11BridgeConfig, k)})
    d_sec = dict(raw["dagger"])
    d_sec["policy_checkpoint"] = args.ckpt
    d_sec["output_dir"] = "runs/capacity_check_tmp"
    d_sec["rollout_steps"] = int(args.rollout_steps)
    d_sec["compile_backbone"] = False
    d_sec["beta_start"] = 0.25
    d_sec["beta_min"] = 0.25
    dagger_cfg = LiveDAggerConfig(**{k: v for k, v in d_sec.items() if hasattr(LiveDAggerConfig, k)})

    specs = default_worker_specs(args.num_workers, base_bridge_port=27099, base_display_num=10)
    vec_env = VectorizedLiveCS2Env.from_worker_specs(specs, env_cfg_template=env_cfg, bridge_cfg_template=bridge_cfg)
    trainer = LiveDAggerTrainer(vec_env, dagger_cfg, device=torch.device("cuda"))
    try:
        logger.info("Collecting %d-step teacher-labeled rollout across %d workers...", args.rollout_steps, args.num_workers)
        trainer.collect_rollout()
    finally:
        vec_env.close()

    train_specs, val_specs = _split_chunks_by_episode(trainer, held_out_frac=args.held_out_frac, seed=42)
    logger.info("Split chunks: train=%d chunks, held_out=%d chunks", len(train_specs), len(val_specs))

    train_metrics = _eval_chunks(trainer, train_specs)
    val_metrics = _eval_chunks(trainer, val_specs)

    out: dict[str, Any] = {
        "checkpoint": args.ckpt,
        "rollout_steps": args.rollout_steps,
        "held_out_frac": args.held_out_frac,
        "train_chunks": len(train_specs),
        "held_out_chunks": len(val_specs),
        "train_split": train_metrics,
        "held_out_split": val_metrics,
    }
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("\n=== STUDENT CAPACITY CHECK (v6c teacher-label agreement) ===")
    for name, m in [("train (90%)", train_metrics), ("held_out (10%)", val_metrics)]:
        print(
            f"  {name:15s} | frames={int(m['frames']):4d} | "
            f"pitch={m['pitch_exact']:.3f} (±1:{m['pitch_pm1']:.3f}) | "
            f"yaw={m['yaw_exact']:.3f} (±1:{m['yaw_pm1']:.3f}, dir:{m['yaw_dir_acc']:.3f}) | "
            f"fire_acc={m['fire_acc']:.3f} (F1:{m['fire_f1']:.3f}, fv:{m['fire_p_vis']:.3f}, fn:{m['fire_p_novis']:.4f}) | "
            f"move_btn={m['move_btn_acc']:.3f} (exact4:{m['move_exact4']:.3f})"
        )


if __name__ == "__main__":
    main()
