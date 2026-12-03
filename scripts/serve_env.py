#!/usr/bin/env python3
"""CLI launcher for the Stage 4d Hosted Evaluation Worker HTTP/JSON server."""

from __future__ import annotations

import argparse
import dataclasses
import logging
from collections.abc import Sequence
from pathlib import Path

from cs2rl.env.config import MAX_EPISODE_STEPS_LIMIT, DreamedEnvConfig
from cs2rl.env.server import EnvSessionManager, EnvWorkerConfig, create_env_server


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Launch the Stage 4d DreamedCS2Env hosted evaluation worker HTTP API.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8780,
        help="Bind port (default: 8780; use 0 for an ephemeral port).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/env_sandbox.yaml",
        help="Path to DreamedEnvConfig YAML file (default: configs/env_sandbox.yaml).",
    )
    parser.add_argument(
        "--max-sessions",
        type=int,
        default=4,
        help="Maximum concurrent active sessions before returning HTTP 429 (default: 4).",
    )
    parser.add_argument(
        "--session-ttl-sec",
        type=float,
        default=300.0,
        help="Idle session eviction timeout in seconds (default: 300.0).",
    )
    parser.add_argument(
        "--max-episode-steps",
        type=int,
        default=None,
        help=f"Maximum steps per session episode (1..{MAX_EPISODE_STEPS_LIMIT}).",
    )
    parser.add_argument(
        "--backend",
        choices=("mock", "factdit"),
        default=None,
        help="Override engine.backend ('mock' or 'factdit').",
    )
    parser.add_argument(
        "--vae-backend",
        choices=("mock", "diffusers"),
        default=None,
        help="Override engine.vae_backend ('mock' or 'diffusers').",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Override engine.device (e.g. 'cpu', 'cuda', 'mps').",
    )
    parser.add_argument(
        "--world-checkpoint",
        type=str,
        default=None,
        help="Override engine.world_checkpoint for backend='factdit'.",
    )
    parser.add_argument(
        "--allow-unsafe-pickle",
        action="store_true",
        help="Allow loading checkpoints/shards that require weights_only=False.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug HTTP logging.",
    )
    return parser


def build_worker_config(args: argparse.Namespace) -> EnvWorkerConfig:
    """Resolve `EnvWorkerConfig` from YAML config plus CLI overrides."""
    cfg_path = Path(args.config)
    if cfg_path.exists():
        base_cfg = DreamedEnvConfig.from_yaml(cfg_path)
    elif args.config == "configs/env_sandbox.yaml":
        base_cfg = DreamedEnvConfig()
    else:
        raise FileNotFoundError(f"Environment config file not found: {cfg_path}")

    engine = base_cfg.engine
    scenario = base_cfg.scenario

    if args.backend is not None:
        engine = dataclasses.replace(engine, backend=args.backend)
        if args.backend == "mock":
            if args.vae_backend is None:
                engine = dataclasses.replace(engine, vae_backend="mock")
            if args.device is None:
                engine = dataclasses.replace(engine, device="cpu")
    if args.vae_backend is not None:
        engine = dataclasses.replace(engine, vae_backend=args.vae_backend)
    if args.device is not None:
        engine = dataclasses.replace(engine, device=args.device)
    if args.world_checkpoint is not None:
        engine = dataclasses.replace(engine, world_checkpoint=args.world_checkpoint)

    eff_max_steps = (
        int(args.max_episode_steps)
        if args.max_episode_steps is not None
        else scenario.max_episode_steps
    )
    scenario = dataclasses.replace(scenario, max_episode_steps=eff_max_steps)

    env_cfg = DreamedEnvConfig(
        scenario=scenario,
        engine=engine,
        observation=base_cfg.observation,
        action=base_cfg.action,
        reward=base_cfg.reward,
    )
    return EnvWorkerConfig(
        base_env_config=env_cfg,
        max_concurrent_sessions=int(args.max_sessions),
        session_ttl_sec=float(args.session_ttl_sec),
        max_episode_steps=eff_max_steps,
        allow_unsafe_pickle=bool(args.allow_unsafe_pickle),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    worker_cfg = build_worker_config(args)
    manager = EnvSessionManager(worker_cfg)
    server = create_env_server(manager, host=args.host, port=args.port)
    health = manager.health()
    url = f"http://{args.host}:{server.server_port}"

    logging.info(
        "CS2RL Stage 4d Env Worker listening at %s | backend=%s | device=%s | "
        "max_sessions=%d | ttl=%.1fs | max_episode_steps=%d",
        url,
        health["backend"],
        health["device"],
        health["max_concurrent_sessions"],
        health["session_ttl_sec"],
        health["max_episode_steps"],
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logging.info("Shutting down env worker server.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
