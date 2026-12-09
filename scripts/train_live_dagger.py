#!/usr/bin/env python3
"""Launch Phase A live privileged-teacher DAgger training on 1..N headless CS2 workers."""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
from pathlib import Path
from typing import Any

# The trainer drives GPUs; default OpenMP would spawn one CPU thread per core and fight the fleet.
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import torch  # noqa: E402
import yaml  # noqa: E402

from cs2rl.live.dagger import (
    TEACHER_PRESETS,
    LiveDAggerConfig,
    LiveDAggerTrainer,
    teacher_config_overrides,
)
from cs2rl.live.live_env import LiveCS2Env, LiveCS2EnvConfig
from cs2rl.live.vec_live_env import VectorizedLiveCS2Env, default_worker_specs
from cs2rl.live.x11_bridge import X11BridgeConfig, X11ClientBridge

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("train_live_dagger")


def _load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train Phase A live privileged-teacher DAgger on live -insecure CS2 fleet"
    )
    parser.add_argument("--config", default="configs/live_dagger.yaml")
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--base-bridge-port", type=int, default=None)
    parser.add_argument("--base-display", type=int, default=None)
    parser.add_argument("--updates", type=int, default=None)
    parser.add_argument("--rollout-steps", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--eval-repeats", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--resume", default=None, help="Path to DAgger checkpoint to resume from")
    parser.add_argument("--policy-ckpt", default=None, help="Base VisualActionPolicy checkpoint")
    parser.add_argument(
        "--teacher",
        choices=sorted(TEACHER_PRESETS),
        default=None,
        help="Teacher preset; replaces every teacher_* key in the config with defaults plus the "
        "preset, so labels come from the same teacher eval_ab measures for that arm",
    )
    parser.add_argument("--display", default=None)
    parser.add_argument("--xauthority", default=os.environ.get("XAUTHORITY"))
    parser.add_argument("--server-url", default=None)
    parser.add_argument("--host-timescale", type=float, default=None)
    parser.add_argument("--bot-difficulty", type=int, default=None)
    parser.add_argument("--use-uinput-mouse", action="store_true")
    parser.add_argument("--prev-action-dropout", type=float, default=None)
    parser.add_argument(
        "--disable-prev-action",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--prev-action-scale", type=float, default=None)
    parser.add_argument(
        "--use-prev-action-norm",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--beta-start", type=float, default=None)
    parser.add_argument("--beta-min", type=float, default=None)
    parser.add_argument("--beta-decay", type=float, default=None)
    parser.add_argument(
        "--freeze-backbone",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Freeze DINOv2-S backbone during DAgger updates (default: true in config)",
    )
    parser.add_argument(
        "--compile-backbone",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Compile frozen DINOv2-S backbone with torch.compile on CUDA",
    )
    parser.add_argument(
        "--cache-backbone-tokens",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Cache frozen backbone spatial tokens across DAgger epochs",
    )
    parser.add_argument(
        "--combat-scenarios",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable rotating short combat duel/retake scenarios (default: true in config)",
    )
    args = parser.parse_args()

    raw = _load_yaml(args.config)
    fleet_sec = dict(raw.get("fleet") or {})
    env_sec = dict(raw.get("env") or {})
    bridge_sec = dict(raw.get("bridge") or {})
    dagger_sec = dict(raw.get("dagger") or {})
    if args.teacher is not None:
        dagger_sec = teacher_config_overrides(dagger_sec, args.teacher)

    num_workers = int(
        args.num_workers if args.num_workers is not None else fleet_sec.get("num_workers", 1)
    )
    base_bridge_port = int(
        args.base_bridge_port
        if args.base_bridge_port is not None
        else fleet_sec.get("base_bridge_port", 27099)
    )
    base_display = int(
        args.base_display if args.base_display is not None else fleet_sec.get("base_display", 10)
    )

    if args.server_url:
        env_sec["server_url"] = args.server_url
    if args.host_timescale is not None:
        env_sec["host_timescale"] = float(args.host_timescale)
    if args.bot_difficulty is not None:
        env_sec["bot_difficulty"] = int(args.bot_difficulty)
    if args.combat_scenarios is not None:
        env_sec["use_combat_scenarios"] = bool(args.combat_scenarios)
    if isinstance(env_sec.get("scenario_names"), list):
        env_sec["scenario_names"] = tuple(env_sec["scenario_names"])

    if args.display:
        bridge_sec["display"] = args.display
    if args.xauthority:
        bridge_sec["xauthority"] = args.xauthority
    if args.use_uinput_mouse:
        bridge_sec["use_uinput_mouse"] = True

    if args.updates is not None:
        dagger_sec["total_updates"] = int(args.updates)
    if args.rollout_steps is not None:
        dagger_sec["rollout_steps"] = int(args.rollout_steps)
    if args.eval_every is not None:
        dagger_sec["eval_every_updates"] = int(args.eval_every)
    if args.eval_repeats is not None:
        dagger_sec["eval_repeats"] = int(args.eval_repeats)
    if args.output_dir is not None:
        dagger_sec["output_dir"] = args.output_dir
    if args.resume is not None:
        dagger_sec["resume_checkpoint"] = args.resume
    if args.policy_ckpt is not None:
        dagger_sec["policy_checkpoint"] = args.policy_ckpt
    if args.prev_action_dropout is not None:
        dagger_sec["prev_action_dropout"] = float(args.prev_action_dropout)
    if args.disable_prev_action is not None:
        dagger_sec["disable_prev_action"] = bool(args.disable_prev_action)
    if args.prev_action_scale is not None:
        dagger_sec["prev_action_scale"] = float(args.prev_action_scale)
    if args.use_prev_action_norm is not None:
        dagger_sec["use_prev_action_norm"] = bool(args.use_prev_action_norm)
    if args.beta_start is not None:
        dagger_sec["beta_start"] = float(args.beta_start)
    if args.beta_min is not None:
        dagger_sec["beta_min"] = float(args.beta_min)
    if args.beta_decay is not None:
        dagger_sec["beta_decay"] = float(args.beta_decay)
    if args.freeze_backbone is not None:
        dagger_sec["freeze_backbone"] = bool(args.freeze_backbone)
    if args.compile_backbone is not None:
        dagger_sec["compile_backbone"] = bool(args.compile_backbone)
    if args.cache_backbone_tokens is not None:
        dagger_sec["cache_backbone_tokens"] = bool(args.cache_backbone_tokens)

    env_cfg = LiveCS2EnvConfig(**env_sec)
    bridge_cfg = X11BridgeConfig(**bridge_sec)
    dagger_cfg = LiveDAggerConfig(**dagger_sec)

    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(
        "Starting live DAgger on device=%s workers=%d freeze_backbone=%s beta=(%.2f->%.2f) output=%s",
        device,
        num_workers,
        dagger_cfg.freeze_backbone,
        dagger_cfg.beta_start,
        dagger_cfg.beta_min,
        dagger_cfg.output_dir,
    )

    if num_workers > 1:
        specs = default_worker_specs(
            num_workers,
            base_bridge_port=base_bridge_port,
            base_display_num=base_display,
            xauthority=bridge_cfg.xauthority if base_display == 0 else None,
        )
        env: LiveCS2Env | VectorizedLiveCS2Env = VectorizedLiveCS2Env.from_worker_specs(
            specs,
            env_cfg_template=env_cfg,
            bridge_cfg_template=bridge_cfg,
        )
    else:
        bridge = X11ClientBridge(bridge_cfg)
        env = LiveCS2Env(env_cfg, client_bridge=bridge)

    trainer = LiveDAggerTrainer(env, dagger_cfg, device=device)

    pid_file = Path(dagger_cfg.output_dir) / "train.pid"
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")

    def _cleanup_pid() -> None:
        try:
            if pid_file.exists() and pid_file.read_text(encoding="utf-8").strip() == str(os.getpid()):
                pid_file.unlink()
        except OSError:
            pass

    def _handle_sig(_signum: int, _frame: Any) -> None:
        logger.warning("Signal received; saving checkpoint and shutting down cleanly...")
        try:
            trainer.save_checkpoint("latest")
        finally:
            _cleanup_pid()
            env.close()
        sys.exit(0)

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    try:
        trainer.train()
    finally:
        _cleanup_pid()
        env.close()


if __name__ == "__main__":
    main()
