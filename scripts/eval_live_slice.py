#!/usr/bin/env python3
"""Fixed-seed fast combat eval slice and `host_timescale` benchmark for live CS2 policies."""

from __future__ import annotations

import argparse
import json
import logging
import os

import torch

from cs2rl.live.live_env import LiveCS2EnvConfig
from cs2rl.live.ppo import OnlinePPOConfig, OnlinePPOTrainer
from cs2rl.live.scenarios import FAST_EVAL_SCENARIO_NAMES, resolve_scenarios
from cs2rl.live.vec_live_env import VectorizedLiveCS2Env, default_worker_specs
from cs2rl.live.x11_bridge import X11BridgeConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("eval_live_slice")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate policy on fixed-seed de_dust2 combat slice")
    parser.add_argument("--policy-ckpt", default="runs/stage2b_awr/best.pt")
    parser.add_argument("--critic-ckpt", default="runs/stage1/best_critic.pt")
    parser.add_argument("--norm-stats", default="runs/stage1/norm_stats.json")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--base-bridge-port", type=int, default=27099)
    parser.add_argument("--base-display", type=int, default=10)
    parser.add_argument("--xauthority", default=None)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--timescales", type=float, nargs="+", default=[1.0])
    parser.add_argument("--bot-difficulty", type=int, default=1)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--scenarios", nargs="*", default=None)
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    specs = default_worker_specs(
        args.num_workers,
        base_bridge_port=args.base_bridge_port,
        base_display_num=args.base_display,
        xauthority=args.xauthority,
    )
    env_cfg = LiveCS2EnvConfig(
        step_hz=16.0,
        host_timescale=float(args.timescales[0]),
        freezetime=0,
        round_time_min=0.45,
        round_restart_delay=0.35,
        terminate_on_ego_death=True,
        use_combat_scenarios=True,
        bot_difficulty=args.bot_difficulty,
    )
    bridge_cfg = X11BridgeConfig(
        target_width=448,
        target_height=252,
        focus_window_on_reset=True,
    )
    vec_env = VectorizedLiveCS2Env.from_worker_specs(
        specs,
        env_cfg_template=env_cfg,
        bridge_cfg_template=bridge_cfg,
    )
    ppo_cfg = OnlinePPOConfig(
        policy_checkpoint=args.policy_ckpt,
        critic_checkpoint=args.critic_ckpt,
        norm_stats_path=args.norm_stats,
        output_dir="runs/eval_live_slice",
        freeze_backbone=True,
        eval_seed=args.seed,
    )
    trainer = OnlinePPOTrainer(vec_env, ppo_cfg, device=device)

    scenarios = resolve_scenarios(args.scenarios or list(FAST_EVAL_SCENARIO_NAMES))
    results: dict[str, dict] = {}
    try:
        for ts in args.timescales:
            logger.info(
                "Evaluating %d scenarios x %d repeats on %d workers at host_timescale=%.2f (seed=%d)...",
                len(scenarios),
                args.repeats,
                args.num_workers,
                ts,
                args.seed,
            )
            res = trainer.evaluate_fast_slice(
                scenarios=scenarios,
                repeats=args.repeats,
                host_timescale=float(ts),
                bot_difficulty=args.bot_difficulty,
                seed=args.seed,
            )
            key = f"timescale_{ts:g}"
            results[key] = res
            logger.info(
                "[%s] eps=%d wall_hz=%.1f dmg/ep=%.1f kills/ep=%.2f deaths/ep=%.2f win=%.2f rew=%.3f steps=%.1f",
                key,
                res["num_episodes"],
                res["aggregate_wall_hz"],
                res["damage_per_ep"],
                res["kills_per_ep"],
                res["deaths_per_ep"],
                res["win_rate"] if res["win_rate"] == res["win_rate"] else -1.0,
                res["mean_reward"],
                res["mean_steps"],
            )
    finally:
        # Reset servers back to timescale 1.0 cleanly if we tested higher timescales.
        for env in vec_env.envs:
            try:
                env.server.send_command("host_timescale 1.0")
            except Exception:
                pass
        vec_env.close()

    if args.output_json:
        os.makedirs(os.path.dirname(args.output_json) or ".", exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    # Print compact summary without huge per-episode arrays.
    compact = {
        k: {mk: mv for mk, mv in v.items() if mk != "episodes"} for k, v in results.items()
    }
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
