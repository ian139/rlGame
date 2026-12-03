#!/usr/bin/env python3
"""Run the Stage 4c Dual-Score Anti-Exploit Leaderboard on a fixed `ScenarioSuite`."""

from __future__ import annotations

import argparse
import dataclasses
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from cs2rl.env import (
    DEFAULT_SUITE_BASE_SEED,
    SUITE_PRESETS,
    SUITE_VERSION_V1,
    SUPPORTED_SUITE_VERSIONS,
    DreamedCS2Env,
    DreamedEnvConfig,
    EligibilityGates,
    LeaderboardEntry,
    ScenarioSuite,
    build_leaderboard_report,
    load_bot_from_spec,
    rank_leaderboard,
    render_leaderboard_markdown,
    run_dual_score_benchmark,
    write_leaderboard_reports,
)


def parse_named_bot_arg(raw: str) -> tuple[str, str]:
    """Parse a `--bot name=spec` (or bare `spec`) CLI entry into `(bot_name, bot_spec)`."""
    text = str(raw).strip()
    if not text:
        raise ValueError("Empty --bot entry")
    if "=" in text:
        name, spec = text.split("=", 1)
        clean_name = name.strip()
        clean_spec = spec.strip()
        if not clean_name or not clean_spec:
            raise ValueError(
                f"Malformed --bot entry {raw!r}; expected 'name=spec' with non-empty name and spec"
            )
        return clean_name, clean_spec
    return text, text


def parse_named_offline_eval_arg(raw: str) -> tuple[str, str]:
    """Parse an `--offline-eval name=path.json` CLI entry into `(bot_name, report_path)`."""
    text = str(raw).strip()
    if "=" not in text:
        raise ValueError(
            f"Malformed --offline-eval entry {raw!r}; expected 'name=path/to/report.json'"
        )
    name, path_str = text.split("=", 1)
    clean_name = name.strip()
    clean_path = path_str.strip()
    if not clean_name or not clean_path:
        raise ValueError(
            f"Malformed --offline-eval entry {raw!r}; expected non-empty name and JSON path"
        )
    return clean_name, clean_path


def apply_cli_overrides(config: DreamedEnvConfig, args: argparse.Namespace) -> DreamedEnvConfig:
    """Apply CLI environment overrides onto an immutable `DreamedEnvConfig`."""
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
    if args.horizon is not None:
        scenario = dataclasses.replace(scenario, max_episode_steps=int(args.horizon))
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
    if args.max_latent_norm is not None:
        engine = dataclasses.replace(engine, max_latent_norm=float(args.max_latent_norm))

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
        description=(
            "Evaluate one or more bots on the Stage 4c fixed ScenarioSuite with "
            "offline ground-truth anchor and latent-drift anti-exploit gates."
        ),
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
        help=(
            "Named bot entry 'name=spec' (built-in 'noop', 'random', 'replay', "
            "'stage2:<ckpt>', or 'module:factory'). Repeatable."
        ),
    )
    parser.add_argument(
        "--offline-eval",
        dest="offline_evals",
        action="append",
        default=None,
        help=(
            "Optional offline Stage 1/2 report JSON 'name=path/to/report.json' "
            "(optional '#predictor' suffix selects a specific predictor). Repeatable."
        ),
    )
    parser.add_argument(
        "--suite-version",
        choices=tuple(sorted(SUPPORTED_SUITE_VERSIONS)),
        default=SUITE_VERSION_V1,
        help="ScenarioSuite benchmark version (default: 'v1').",
    )
    parser.add_argument(
        "--suite-preset",
        choices=SUITE_PRESETS,
        default="full",
        help="ScenarioSuite preset: 'quick' (8 stratified scenarios) or 'full' (32 map x slice grid).",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=None,
        help="Episode horizon in 8 Hz steps (standard: 40, 80, or 160; defaults by preset).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SUITE_BASE_SEED,
        help="Deterministic base seed for ScenarioSuite scenario generation.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="runs/stage4_leaderboard",
        help="Output directory where leaderboard.json and leaderboard.md are written.",
    )
    parser.add_argument(
        "--min-offline-aim-on-bbox",
        type=float,
        default=0.05,
        help="Minimum offline aim_on_bbox_rate eligibility gate (0..1).",
    )
    parser.add_argument(
        "--min-offline-window-fire-recall",
        type=float,
        default=0.05,
        help="Minimum offline window_fire_recall eligibility gate (0..1).",
    )
    parser.add_argument(
        "--max-drift-truncation-rate",
        type=float,
        default=0.10,
        help="Maximum allowed world-model drift truncation rate (0..1).",
    )
    parser.add_argument(
        "--require-offline-anchor",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Require an offline evaluation report for leaderboard eligibility (default: True).",
    )
    parser.add_argument(
        "--maps",
        nargs="+",
        default=None,
        help="Optional map subset overriding the default 8-map pool.",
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
        "--shards-dir",
        type=str,
        default=None,
        help="Override scenario.shards_dir.",
    )
    parser.add_argument(
        "--backend",
        choices=("mock", "factdit"),
        default=None,
        help="Override engine.backend ('mock' for fast CPU checks, 'factdit' for Stage 3b).",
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
        "--max-latent-norm",
        type=float,
        default=None,
        help="Override engine.max_latent_norm drift cutoff.",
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
        help="Override action.opponent_checkpoint.",
    )
    parser.add_argument(
        "--critic-checkpoint",
        type=str,
        default=None,
        help="Override reward.critic_checkpoint.",
    )
    parser.add_argument(
        "--critic-norm-stats",
        type=str,
        default=None,
        help="Override reward.critic_norm_stats.",
    )
    parser.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Stdout display format ('markdown' or 'json').",
    )
    parser.add_argument(
        "--omit-episodes",
        action="store_true",
        help="Omit per-episode trace arrays from leaderboard.json.",
    )
    parser.add_argument(
        "--allow-unsafe-pickle",
        action="store_true",
        help="Allow loading trusted checkpoints/shards with weights_only=False.",
    )
    return parser


def run_leaderboard(
    config: DreamedEnvConfig,
    bot_entries: Sequence[tuple[str, str]],
    *,
    offline_eval_map: Mapping[str, str | Path | Mapping[str, Any]] | None = None,
    suite: ScenarioSuite | None = None,
    gates: EligibilityGates | None = None,
    seed: int = DEFAULT_SUITE_BASE_SEED,
    allow_unsafe_pickle: bool = False,
) -> list[LeaderboardEntry]:
    """Evaluate multiple named bots on the shared `ScenarioSuite` and return ranked entries."""
    if not bot_entries:
        raise ValueError("At least one bot entry is required")

    seen_names: set[str] = set()
    for b_name, _ in bot_entries:
        if b_name in seen_names:
            raise ValueError(f"Duplicate bot name {b_name!r} in leaderboard submission")
        seen_names.add(b_name)

    off_map = dict(offline_eval_map) if offline_eval_map is not None else {}
    unknown_offline = sorted(set(off_map.keys()) - seen_names)
    if unknown_offline:
        raise ValueError(
            f"--offline-eval names {unknown_offline} do not match any submitted --bot names {sorted(seen_names)}"
        )

    eff_suite = suite if suite is not None else ScenarioSuite.v1(preset="full", base_seed=seed)
    eff_gates = gates if gates is not None else EligibilityGates()
    bot_device = "cpu" if config.engine.backend == "mock" else config.engine.device

    raw_entries: list[LeaderboardEntry] = []
    with DreamedCS2Env(config, allow_unsafe_pickle=allow_unsafe_pickle) as env:
        for bot_name, bot_spec in bot_entries:
            bot = load_bot_from_spec(
                bot_spec,
                config,
                seed=seed,
                device=bot_device,
                allow_unsafe_pickle=allow_unsafe_pickle,
            )
            entry = run_dual_score_benchmark(
                env,
                bot,
                bot_name=bot_name,
                bot_spec=bot_spec,
                suite=eff_suite,
                offline_eval=off_map.get(bot_name),
                gates=eff_gates,
                allow_unsafe_pickle=allow_unsafe_pickle,
            )
            raw_entries.append(entry)

    return rank_leaderboard(raw_entries)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    cfg_path = Path(args.config)
    base_cfg = DreamedEnvConfig.from_yaml(cfg_path) if cfg_path.exists() else DreamedEnvConfig()
    cfg = apply_cli_overrides(base_cfg, args)

    raw_bots = args.bots if args.bots else ["noop=noop", "random=random"]
    bot_entries = [parse_named_bot_arg(item) for item in raw_bots]

    offline_map: dict[str, str] = {}
    if args.offline_evals:
        for item in args.offline_evals:
            b_name, b_path = parse_named_offline_eval_arg(item)
            if b_name in offline_map:
                raise ValueError(f"Duplicate --offline-eval entry for bot {b_name!r}")
            offline_map[b_name] = b_path

    suite = ScenarioSuite.from_preset(
        args.suite_preset,
        version=args.suite_version,
        horizon=args.horizon,
        step_hz=cfg.scenario.step_hz,
        base_seed=args.seed,
        maps=cfg.scenario.maps,
        ego_slot=cfg.scenario.ego_slot,
    )
    gates = EligibilityGates(
        min_offline_aim_on_bbox=args.min_offline_aim_on_bbox,
        min_offline_window_fire_recall=args.min_offline_window_fire_recall,
        max_drift_truncation_rate=args.max_drift_truncation_rate,
        require_offline_anchor=args.require_offline_anchor,
    )

    ranked_entries = run_leaderboard(
        cfg,
        bot_entries,
        offline_eval_map=offline_map,
        suite=suite,
        gates=gates,
        seed=args.seed,
        allow_unsafe_pickle=args.allow_unsafe_pickle,
    )

    if args.out_dir:
        write_leaderboard_reports(
            ranked_entries,
            args.out_dir,
            suite=suite,
            gates=gates,
            config=cfg,
            include_episodes=not args.omit_episodes,
        )

    if args.format == "json":
        report = build_leaderboard_report(
            ranked_entries,
            suite=suite,
            gates=gates,
            config=cfg,
            include_episodes=not args.omit_episodes,
        )
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        print(render_leaderboard_markdown(ranked_entries, suite=suite, gates=gates), end="")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
