#!/usr/bin/env python3
"""Smoke-test Stage 2b visual policy + Stage 1 critic on a live `-insecure` CS2 round."""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from cs2rl.live.live_env import LiveCS2Env, LiveCS2EnvConfig
from cs2rl.live.ppo import (
    OnlinePPOConfig,
    OnlinePPOTrainer,
    load_stage1_critic_and_norm,
    load_stage2_actor,
)
from cs2rl.live.x11_bridge import X11BridgeConfig, X11ClientBridge

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("smoke_live_cs2")


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test Stage 2b policy in live CS2")
    parser.add_argument("--server-url", default="http://127.0.0.1:27099")
    parser.add_argument("--display", default=os.environ.get("DISPLAY", ":0"))
    parser.add_argument("--xauthority", default=os.environ.get("XAUTHORITY"))
    parser.add_argument("--policy-ckpt", default="runs/stage2b_awr/best.pt")
    parser.add_argument("--critic-ckpt", default="runs/stage1/best_critic.pt")
    parser.add_argument("--norm-stats", default="runs/stage1/norm_stats.json")
    parser.add_argument("--max-steps", type=int, default=640)
    parser.add_argument("--step-hz", type=float, default=16.0)
    parser.add_argument("--use-uinput-mouse", action="store_true")
    parser.add_argument("--eval-decoder", action="store_true")
    parser.add_argument("--save-frame", default="runs/live_smoke_frame.png")
    parser.add_argument("--ego-team", default="CT")
    parser.add_argument("--bot-difficulty", type=int, default=1)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device=%s", device)

    policy, _ = load_stage2_actor(args.policy_ckpt, device=device)
    critic, norm_stats = load_stage1_critic_and_norm(
        args.critic_ckpt,
        norm_stats_path=args.norm_stats,
        device=device,
    )

    bridge = X11ClientBridge(
        X11BridgeConfig(
            display=args.display,
            xauthority=args.xauthority,
            use_uinput_mouse=args.use_uinput_mouse,
        )
    )
    env = LiveCS2Env(
        LiveCS2EnvConfig(
            server_url=args.server_url,
            step_hz=args.step_hz,
            max_episode_steps=args.max_steps,
            terminate_on_ego_death=False,
            ego_team=args.ego_team,
            bot_difficulty=args.bot_difficulty,
            freezetime=1,
        ),
        client_bridge=bridge,
        norm_stats=norm_stats,
    )
    trainer = OnlinePPOTrainer(
        env,
        OnlinePPOConfig(
            policy_checkpoint=args.policy_ckpt,
            critic_checkpoint=args.critic_ckpt,
            norm_stats_path=args.norm_stats,
            output_dir="runs/live_smoke",
            rollout_steps=32,
        ),
        policy=policy,
        critic=critic,
        device=device,
    )

    try:
        obs, info = env.reset()
        logger.info("Reset complete: %s", info)
        if args.save_frame:
            out_img = Path(args.save_frame)
            out_img.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(obs["rgb"], mode="RGB").save(out_img)
            logger.info(
                "Saved initial frame to %s (shape=%s, mean=%.1f, std=%.1f)",
                out_img,
                obs["rgb"].shape,
                float(obs["rgb"].mean()),
                float(obs["rgb"].std()),
            )

        trainer._reset_stream_context()
        t0 = time.perf_counter()
        total_reward = 0.0
        values: list[float] = []
        step_hz_vals: list[float] = []
        capture_ms_vals: list[float] = []
        server_ms_vals: list[float] = []
        yaw_hist: list[float] = []
        pos_hist: list[tuple[float, float, float]] = []
        all_events: list[dict] = []

        for step in range(args.max_steps):
            action, _ = trainer._act_streaming(obs, eval_mode=args.eval_decoder)
            val = trainer._critic_value(obs)
            values.append(val)

            obs, reward, terminated, truncated, info = env.step(action)
            trainer._last_action = action
            total_reward += reward
            step_hz_vals.append(float(info["effective_hz"]))
            capture_ms_vals.append(float(info["capture_ms"]))
            server_ms_vals.append(float(info["server_ms"]))
            yaw_hist.append(float(info["ego_yaw"]))
            pos_hist.append(tuple(float(v) for v in info["ego_pos"]))
            all_events.extend(info.get("events", []))

            if (step + 1) % 32 == 0:
                logger.info(
                    "step=%d hz=%.2f cap=%.2fms srv=%.2fms v_ego=%.3f rew=%.3f hp=%.0f yaw=%.1f alive=%s",
                    step + 1,
                    float(np.mean(step_hz_vals[-32:])),
                    float(np.mean(capture_ms_vals[-32:])),
                    float(np.mean(server_ms_vals[-32:])),
                    float(np.mean(values[-32:])),
                    total_reward,
                    info["ego_hp"],
                    info["ego_yaw"],
                    info["ego_alive"],
                )
            if terminated or truncated:
                logger.info(
                    "Episode finished at step %d (terminated=%s, truncated=%s, winner=%s)",
                    step + 1,
                    terminated,
                    truncated,
                    info.get("round_winner"),
                )
                break

        elapsed = max(1e-6, time.perf_counter() - t0)
        p0 = np.asarray(pos_hist[0]) if pos_hist else np.zeros(3)
        p1 = np.asarray(pos_hist[-1]) if pos_hist else np.zeros(3)
        moved_dist = float(np.linalg.norm(p1 - p0))
        yaw_span = float(max(yaw_hist) - min(yaw_hist)) if yaw_hist else 0.0
        gpu_mb = (
            float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
            if device.type == "cuda"
            else 0.0
        )

        summary = {
            "steps": len(step_hz_vals),
            "elapsed_sec": elapsed,
            "effective_hz": len(step_hz_vals) / elapsed,
            "mean_capture_ms": float(np.mean(capture_ms_vals)) if capture_ms_vals else 0.0,
            "mean_server_ms": float(np.mean(server_ms_vals)) if server_ms_vals else 0.0,
            "total_reward": total_reward,
            "mean_v_ego": float(np.mean(values)) if values else 0.0,
            "ego_moved_units": moved_dist,
            "ego_yaw_span_deg": yaw_span,
            "episode_kills": info.get("episode_kills", 0),
            "episode_deaths": info.get("episode_deaths", 0),
            "episode_damage": info.get("episode_damage", 0.0),
            "round_winner": info.get("round_winner", ""),
            "num_events": len(all_events),
            "rgb_mean": float(obs["rgb"].mean()),
            "rgb_std": float(obs["rgb"].std()),
            "gpu_max_mem_mb": gpu_mb,
        }
        print(json.dumps(summary, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
