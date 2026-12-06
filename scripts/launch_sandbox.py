"""CLI entrypoint to launch the Stage 1.5 Interactive Replay & Telemetry Inspector."""

from __future__ import annotations

import argparse
import logging
import webbrowser
from pathlib import Path

from cs2rl.train.device import configure_mps_watermarks

# Configure MPS watermarks before importing torch / allocating Metal buffers.
configure_mps_watermarks(0.25, 0.15)

from cs2rl.eval.sandbox import (  # noqa: E402
    SandboxConfig,
    SandboxService,
    create_sandbox_server,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Launch the Stage 1.5 Interactive Replay & Telemetry Inspector web UI."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--cache-dir", default=".cache/cs2", help="Local Parquet cache directory")
    parser.add_argument("--release", default="1k", choices=("recon", "1k", "10k", "25k"))
    parser.add_argument(
        "--checkpoint",
        default="runs/stage1/best_critic.pt",
        help="Path to trained Stage 1 SetIQLCritic checkpoint (or 'none' to disable critic overlay)",
    )
    parser.add_argument(
        "--norm-stats",
        default="runs/stage1/norm_stats.json",
        help="Fallback norm_stats.json if not embedded in checkpoint",
    )
    parser.add_argument(
        "--device",
        default=None,
        choices=(None, "cpu", "mps", "cuda"),
        help="Device for Stage 1 critic and Stage 2b policy scoring (default: auto MPS/CUDA/CPU)",
    )
    parser.add_argument("--mps-high", type=float, default=0.25, help="MPS high watermark ratio")
    parser.add_argument("--mps-low", type=float, default=0.15, help="MPS low watermark ratio")
    parser.add_argument("--batch-size", type=int, default=2048, help="Critic inference batch size")
    parser.add_argument(
        "--policy-checkpoint",
        default=SandboxConfig.policy_checkpoint_path,
        help="Stage 2b VisualActionPolicy checkpoint for the bot-vs-human policy overlay",
    )
    parser.add_argument(
        "--no-policy",
        action="store_true",
        help="Disable the Stage 2b policy overlay",
    )
    parser.add_argument(
        "--world-backend",
        choices=("mock", "factdit"),
        default="mock",
        help="World engine for Stage 3c Take Over / Branch Here rollouts (default: mock)",
    )
    parser.add_argument(
        "--world-checkpoint",
        default=None,
        help="FactDiT world-model checkpoint; implies --world-backend factdit",
    )
    parser.add_argument("--world-config", default=None, help="FactDiT model config YAML (optional)")
    parser.add_argument(
        "--world-vae",
        choices=("diffusers", "mock"),
        default="diffusers",
        help="VAE for FactDiT RGB decode; 'diffusers' loads only from the local HF cache",
    )
    parser.add_argument(
        "--world-latents-dir",
        default=None,
        help="Packed Stage 3 latent shards (scripts/pack_latents.py --out-dir) for FactDiT context",
    )
    parser.add_argument(
        "--allow-unsafe-pickle",
        action="store_true",
        help=(
            "Trust the FactDiT checkpoint and protocol-4 latent shards enough to load them with "
            "torch.load(weights_only=False)"
        ),
    )
    parser.add_argument(
        "--rollout-timeout",
        type=float,
        default=SandboxConfig.rollout_timeout_sec,
        help="Wall-clock limit per branch rollout in seconds",
    )
    parser.add_argument(
        "--no-rollout", action="store_true", help="Disable Stage 3c branch rollouts"
    )
    parser.add_argument(
        "--open-browser",
        action="store_true",
        help="Open the local sandbox URL in the default browser on startup",
    )
    parser.add_argument(
        "--map-assets-dir",
        default=None,
        help=(
            "awpy-data release directory with radar images and map meshes "
            "(default: $CS2RL_MAP_ASSETS, .cache/cs2_maps, or the newest ~/.awpy release; "
            "download with `uvx awpy get`)"
        ),
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug HTTP logging")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    configure_mps_watermarks(args.mps_high, args.mps_low)

    ckpt_arg: str | None = args.checkpoint
    if ckpt_arg is not None and ckpt_arg.lower() == "none":
        ckpt_arg = None

    norm_arg: str | None = args.norm_stats
    if norm_arg is not None and not Path(norm_arg).exists():
        norm_arg = None

    cfg = SandboxConfig(
        cache_dir=args.cache_dir,
        release=args.release,
        checkpoint_path=ckpt_arg,
        norm_stats_path=norm_arg,
        device=args.device,
        mps_high=args.mps_high,
        mps_low=args.mps_low,
        batch_size=args.batch_size,
        map_assets_dir=args.map_assets_dir,
        policy_checkpoint_path=None if args.no_policy else args.policy_checkpoint,
        rollout_enabled=not args.no_rollout,
        world_backend=args.world_backend,
        world_checkpoint=args.world_checkpoint,
        world_config=args.world_config,
        world_vae=args.world_vae,
        world_latents_dir=args.world_latents_dir,
        world_allow_unsafe_pickle=args.allow_unsafe_pickle,
        rollout_timeout_sec=args.rollout_timeout,
    )
    service = SandboxService.from_config(cfg)
    caps = service.capabilities()
    server = create_sandbox_server(service, host=args.host, port=args.port)
    url = f"http://{args.host}:{server.server_port}/"

    logging.info(
        "CS2RL Stage 1.5 Sandbox listening at %s | cached_matches=%d | map_assets=%s | "
        "overlays=%s | rollouts=%s",
        url,
        caps["n_cached_matches"],
        caps["map_assets"]["root"],
        [p["provider_id"] for p in caps["overlay_providers"]],
        [p["provider_id"] for p in caps["rollout_providers"]],
    )
    if args.open_browser:
        webbrowser.open(url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logging.info("Shutting down sandbox server.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
