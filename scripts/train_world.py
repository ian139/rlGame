"""CLI entrypoint for Stage 3 FactDiT-57M world model training."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from cs2rl.train.train_world import VALID_STAGES, train


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train Stage 3 FactDiT-57M multi-view world model and telemetry head."
    )
    parser.add_argument("--config", default="configs/world_model.yaml")
    parser.add_argument("--stage", default=None, choices=VALID_STAGES)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--val-data-dir", default=None)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument(
        "--mirror-dir",
        default=None,
        help="Mirror directory path, or 'auto' to use drive_mirror_root when Drive is mounted.",
    )
    parser.add_argument("--resume", default=None, help="'auto' or path to checkpoint .pt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--allow-mps", action="store_true")
    parser.add_argument("--precision", default=None, choices=("fp32", "bf16", "fp16"))
    parser.add_argument("--num-views", type=int, default=None)
    parser.add_argument("--expand-views", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--unmatched-round", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--view-selection", default=None, choices=("first", "random", "covisible"))
    parser.add_argument("--covisible-oversample-ratio", type=float, default=None)
    parser.add_argument("--recon-aux", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--grad-clip", type=float, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--min-lr-ratio", type=float, default=None)
    parser.add_argument("--save-every-seconds", type=float, default=None)
    parser.add_argument("--save-every-steps", type=int, default=None)
    parser.add_argument("--val-every-steps", type=int, default=None)
    parser.add_argument("--val-max-batches", type=int, default=None)
    parser.add_argument("--keep-last", type=int, default=None)
    parser.add_argument("--log-every-steps", "--log-every", dest="log_every_steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--allow-unsafe-pickle", action="store_true")
    parser.add_argument("--mmap", action="store_true")
    parser.add_argument("--shard-cache-size", type=int, default=None)
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile on CUDA.")
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    config_path = Path(args.config)
    with open(config_path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    summary = train(
        cfg,
        data_dir=args.data_dir,
        run_dir=args.run_dir,
        val_data_dir=args.val_data_dir,
        mirror_dir=args.mirror_dir,
        stage=args.stage,
        resume=args.resume,
        device=args.device,
        allow_mps=args.allow_mps,
        precision=args.precision,
        num_views=args.num_views,
        expand_views=args.expand_views,
        unmatched_round=args.unmatched_round,
        view_selection=args.view_selection,
        covisible_oversample_ratio=args.covisible_oversample_ratio,
        recon_aux_enabled=args.recon_aux,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        epochs=args.epochs,
        max_steps=args.max_steps,
        lr=args.lr,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        warmup_steps=args.warmup_steps,
        min_lr_ratio=args.min_lr_ratio,
        save_every_seconds=args.save_every_seconds,
        save_every_steps=args.save_every_steps,
        val_every_steps=args.val_every_steps,
        val_max_batches=args.val_max_batches,
        keep_last_checkpoints=args.keep_last,
        log_every_steps=args.log_every_steps,
        seed=args.seed,
        allow_unsafe_pickle=args.allow_unsafe_pickle,
        mmap=args.mmap,
        shard_cache_size=args.shard_cache_size,
        compile_model=args.compile,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


if __name__ == "__main__":
    main()
