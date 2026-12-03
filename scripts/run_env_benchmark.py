#!/usr/bin/env python3
"""Evaluate built-in or custom `module:factory` bots inside `DreamedCS2Env`."""

from __future__ import annotations

import argparse
import dataclasses
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from cs2rl.env import DreamedCS2Env, DreamedEnvConfig, evaluate_bot, load_bot_from_spec


def format_results_table(report: dict[str, Any]) -> str:
    """Format multi-bot benchmark results as a Markdown leaderboard table."""
    lines = [
        "| Bot | Episodes | Mean Return | Std Return | Mean Steps | Survival (s) | K/D | Dmg Delta | Obj % | Drift-Free % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for entry in report["results"]:
        s = entry["summary"]
        lines.append(
            f"| `{entry['bot_spec']}` "
            f"| {s['num_episodes']} "
            f"| {s['mean_return']:.4f} "
            f"| {s['std_return']:.4f} "
            f"| {s['mean_length']:.1f} "
            f"| {s['mean_survival_seconds']:.2f} "
            f"| {s['kd_ratio']:.2f} "
            f"| {s['mean_damage_delta']:.1f} "
            f"| {s['objective_completion_rate'] * 100.0:.1f}% "
            f"| {s['drift_free_survival_rate'] * 100.0:.1f}% |"
        )
    return "\n".join(lines)


def apply_cli_overrides(config: DreamedEnvConfig, args: argparse.Namespace) -> DreamedEnvConfig:
    """Apply optional CLI overrides onto an immutable `DreamedEnvConfig`."""
    scenario = config.scenario
    engine = config.engine
    observation = config.observation
    action = config.action
    reward = config.reward

    if args.maps:
        scenario = dataclasses.replace(scenario, maps=tuple(args.maps))
    if args.num_views is not None:
        scenario = dataclasses.replace(scenario, num_views=int(args.num_views))
    if args.context_frames is not None:
        scenario = dataclasses.replace(scenario, context_frames=int(args.context_frames))
    if args.max_episode_steps is not None:
        scenario = dataclasses.replace(scenario, max_episode_steps=int(args.max_episode_steps))
    if args.shards_dir is not None:
        scenario = dataclasses.replace(scenario, shards_dir=args.shards_dir)

    if args.backend is not None:
        engine = dataclasses.replace(engine, backend=args.backend)
    if args.vae_backend is not None:
        engine = dataclasses.replace(engine, vae_backend=args.vae_backend)
    if args.device is not None:
        engine = dataclasses.replace(engine, device=args.device)
    if args.world_checkpoint is not None:
        engine = dataclasses.replace(engine, world_checkpoint=args.world_checkpoint)

    if args.obs_mode is not None:
        observation = dataclasses.replace(observation, mode=args.obs_mode)
        if args.obs_mode == "latent" and args.decode_rgb is None:
            engine = dataclasses.replace(engine, decode_rgb=False)
    if args.decode_rgb is not None:
        engine = dataclasses.replace(engine, decode_rgb=bool(args.decode_rgb))

    if args.action_mode is not None:
        action = dataclasses.replace(action, mode=args.action_mode)
    if args.opponent_controller is not None:
        action = dataclasses.replace(action, opponent_controller=args.opponent_controller)
    if args.opponent_checkpoint is not None:
        action = dataclasses.replace(action, opponent_checkpoint=args.opponent_checkpoint)

    if args.critic_checkpoint is not None:
        reward = dataclasses.replace(reward, critic_checkpoint=args.critic_checkpoint)
    if args.critic_norm_stats is not None:
        reward = dataclasses.replace(reward, critic_norm_stats=args.critic_norm_stats)

    return DreamedEnvConfig(
        scenario=scenario,
        engine=engine,
        observation=observation,
        action=action,
        reward=reward,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run closed-loop DreamedCS2Env benchmark for built-in or module:factory bots.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/env_sandbox.yaml",
        help="Path to DreamedEnvConfig YAML file.",
    )
    parser.add_argument(
        "--bot",
        dest="bots",
        action="append",
        default=None,
        help="Bot spec ('noop', 'random', 'replay', 'stage2:<ckpt>', or 'module:factory'). Repeatable.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=8,
        help="Number of evaluation episodes per bot.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Base random seed for deterministic scenario and rollout evaluation.",
    )
    parser.add_argument(
        "--num-views",
        type=int,
        default=None,
        help="Override scenario.num_views.",
    )
    parser.add_argument(
        "--context-frames",
        type=int,
        default=None,
        help="Override scenario.context_frames.",
    )
    parser.add_argument(
        "--backend",
        choices=("mock", "factdit"),
        default=None,
        help="Override engine.backend (e.g. 'mock' for fast CPU checks).",
    )
    parser.add_argument(
        "--vae-backend",
        choices=("mock", "diffusers"),
        default=None,
        help="Override engine.vae_backend.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Override engine.device (e.g. 'cpu' or 'cuda').",
    )
    parser.add_argument(
        "--world-checkpoint",
        type=str,
        default=None,
        help="Override engine.world_checkpoint.",
    )
    parser.add_argument(
        "--shards-dir",
        type=str,
        default=None,
        help="Override scenario.shards_dir.",
    )
    parser.add_argument(
        "--max-episode-steps",
        type=int,
        default=None,
        help="Override scenario.max_episode_steps (1..160).",
    )
    parser.add_argument(
        "--obs-mode",
        choices=("rgb", "latent", "rgb+telemetry"),
        default=None,
        help="Override observation.mode.",
    )
    parser.add_argument(
        "--decode-rgb",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override engine.decode_rgb.",
    )
    parser.add_argument(
        "--action-mode",
        choices=("discrete", "continuous"),
        default=None,
        help="Override action.mode.",
    )
    parser.add_argument(
        "--opponent-controller",
        choices=("noop", "random", "replay", "policy"),
        default=None,
        help="Override action.opponent_controller.",
    )
    parser.add_argument(
        "--opponent-checkpoint",
        type=str,
        default=None,
        help="Override action.opponent_checkpoint for opponent_controller='policy'.",
    )
    parser.add_argument(
        "--critic-checkpoint",
        type=str,
        default=None,
        help="Override reward.critic_checkpoint for Stage 1 potential shaping.",
    )
    parser.add_argument(
        "--critic-norm-stats",
        type=str,
        default=None,
        help="Override reward.critic_norm_stats (norm_stats.json).",
    )
    parser.add_argument(
        "--maps",
        nargs="+",
        default=None,
        help="Optional list of map names overriding scenario.maps.",
    )
    parser.add_argument(
        "--format",
        choices=("table", "json"),
        default="table",
        help="Stdout output format ('table' or 'json').",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Optional file path to save the full JSON benchmark report.",
    )
    parser.add_argument(
        "--output-markdown",
        type=str,
        default=None,
        help="Optional file path to save the Markdown leaderboard table.",
    )
    parser.add_argument(
        "--allow-unsafe-pickle",
        action="store_true",
        help="Allow loading trusted checkpoints/shards with weights_only=False.",
    )
    return parser


def run_benchmark(
    config: DreamedEnvConfig,
    bot_specs: Sequence[str],
    *,
    num_episodes: int = 8,
    seed: int = 0,
    maps: Sequence[str] | None = None,
    allow_unsafe_pickle: bool = False,
) -> dict[str, Any]:
    """Evaluate one or more bot specs on the same environment configuration and seed suite."""
    results: list[dict[str, Any]] = []
    eff_Opponent_ctrl = (
        config.action.opponent_controller if config.scenario.num_views > 1 else "none"
    )
    with DreamedCS2Env(config, allow_unsafe_pickle=allow_unsafe_pickle) as env:
        for spec in bot_specs:
            bot = load_bot_from_spec(
                spec,
                config,
                seed=seed,
                device=config.engine.device,
                allow_unsafe_pickle=allow_unsafe_pickle,
            )
            summary = evaluate_bot(
                env,
                bot,
                num_episodes=num_episodes,
                seed=seed,
                maps=maps,
            )
            results.append(
                {
                    "bot_spec": spec,
                    "bot_class": type(bot).__name__,
                    "opponent_controller": eff_Opponent_ctrl,
                    "summary": summary,
                }
            )

    return {
        "config": config.to_dict(),
        "num_episodes": int(num_episodes),
        "seed": int(seed),
        "opponent_controller": eff_Opponent_ctrl,
        "results": results,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    cfg_path = Path(args.config)
    base_cfg = DreamedEnvConfig.from_yaml(cfg_path) if cfg_path.exists() else DreamedEnvConfig()
    cfg = apply_cli_overrides(base_cfg, args)
    bot_specs = args.bots if args.bots else ["noop", "random"]

    report = run_benchmark(
        cfg,
        bot_specs,
        num_episodes=args.episodes,
        seed=args.seed,
        maps=tuple(args.maps) if args.maps else None,
        allow_unsafe_pickle=args.allow_unsafe_pickle,
    )
    table_md = format_results_table(report)

    if args.output_json is not None:
        out_json = Path(args.output_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.output_markdown is not None:
        out_md = Path(args.output_markdown)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(table_md + "\n", encoding="utf-8")

    if args.format == "json":
        print(json.dumps(report, indent=2))
    else:
        print(table_md)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
