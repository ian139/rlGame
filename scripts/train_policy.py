"""CLI entrypoint for Stage 2 advantage precomputation and 4-step policy ablation training."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

from cs2rl.train.device import configure_mps_watermarks

# Configure MPS watermarks before importing torch or allocating Metal buffers.
configure_mps_watermarks(0.25, 0.15)

import torch  # noqa: E402

from cs2rl.train.train_policy import (  # noqa: E402
    VALID_POLICY_VARIANTS,
    precompute_advantages,
    resolve_policy_config,
    train_policy,
)


def _normalize_argv(argv: list[str] | None) -> list[str]:
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] == "precompute-advantages":
        return ["--precompute-only", *raw[1:]]
    return raw


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Precompute Stage 1 critic advantages and train Stage 2 visual-only action policy "
            "across ablation variants (a, b1, b2, c)."
        )
    )
    parser.add_argument("--config", default=None, help="YAML config path (defaults to action_awr.yaml for variant c, else action_bc.yaml).")
    parser.add_argument("--variant", choices=VALID_POLICY_VARIANTS, default=None)
    parser.add_argument("--shards-dir", default=None)
    parser.add_argument("--val-shards-dir", default=None)
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--mirror-dir", default=None)
    parser.add_argument("--resume", default="none", help="'auto', 'none', or explicit checkpoint path.")
    parser.add_argument("--init-checkpoint", default=None, help="Optional BC checkpoint for warm-starting variant c ('none' to disable).")

    parser.add_argument("--precompute-only", action="store_true", help="Only precompute advantages from Stage 1 critic and exit.")
    parser.add_argument("--critic-ckpt", default=None, help="Path to Stage 1 critic checkpoint (e.g. runs/stage1/best_critic.pt).")
    parser.add_argument("--adv-sidecar", default=None, help="Path to advantage sidecar Parquet (input for training, output for precompute).")
    parser.add_argument("--adv-stats-out", default=None, help="Optional stats JSON path for advantage precomputation/loading.")
    parser.add_argument("--split", default="train", help="Dataset split for advantage precomputation.")
    parser.add_argument("--map", dest="map_name", default=None)
    parser.add_argument("--max-matches", type=int, default=None)
    parser.add_argument("--release", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--traj-cache-dir", default=".cache/cs2/stage1_traj")
    parser.add_argument("--overwrite-cache", action="store_true")
    parser.add_argument("--fallback-norm-stats", default=None)

    parser.add_argument("--device", default="auto", help="Training/precompute device: cpu|cuda|mps|auto.")
    parser.add_argument(
        "--pretrained",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable pretrained backbone weights (use --no-pretrained for offline CPU runs).",
    )
    parser.add_argument("--backbone", default=None, help="Backbone name: dinov2_s | vit_s.")
    parser.add_argument("--img-height", type=int, default=None)
    parser.add_argument("--img-width", type=int, default=None)
    parser.add_argument("--d-model", type=int, default=None)
    parser.add_argument("--n-layers", type=int, default=None)
    parser.add_argument("--n-heads", type=int, default=None)
    parser.add_argument(
        "--freeze-backbone",
        action=argparse.BooleanOptionalAction,
        default=None,
    )

    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--backbone-lr-scale", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--grad-clip-norm", type=float, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--lr-schedule", choices=("cosine", "constant"), default=None)
    parser.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default=None)
    parser.add_argument("--save-every-seconds", type=float, default=None)
    parser.add_argument("--eval-every-steps", type=int, default=None)
    parser.add_argument("--keep-last", type=int, default=None)

    parser.add_argument("--beta", type=float, default=None)
    parser.add_argument("--bc-anchor-alpha", type=float, default=None)
    parser.add_argument("--max-sample-weight", type=float, default=None)
    parser.add_argument("--unmatched-weight", type=float, default=None)
    parser.add_argument("--use-batch-adv-stats", action="store_true")
    parser.add_argument("--aim-horizon-steps", type=int, default=None)
    parser.add_argument("--recompress-prob", type=float, default=None)
    parser.add_argument("--outcome-weight-sidecar", default=None)
    parser.add_argument("--require-gpu-substr", default=None)
    return parser


def _collect_overrides(args: argparse.Namespace) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    pairs = (
        ("shards_dir", args.shards_dir),
        ("run_dir", args.run_dir),
        ("mirror_dir", args.mirror_dir),
        ("release", args.release),
        ("cache_dir", args.cache_dir),
        ("backbone", args.backbone),
        ("pretrained", args.pretrained),
        ("img_height", args.img_height),
        ("img_width", args.img_width),
        ("d_model", args.d_model),
        ("n_layers", args.n_layers),
        ("n_heads", args.n_heads),
        ("freeze_backbone", args.freeze_backbone),
        ("seed", args.seed),
        ("epochs", args.epochs),
        ("max_steps", args.max_steps),
        ("batch_size", args.batch_size),
        ("grad_accum_steps", args.grad_accum_steps),
        ("num_workers", args.num_workers),
        ("lr", args.lr),
        ("backbone_lr_scale", args.backbone_lr_scale),
        ("weight_decay", args.weight_decay),
        ("grad_clip_norm", args.grad_clip_norm),
        ("warmup_steps", args.warmup_steps),
        ("lr_schedule", args.lr_schedule),
        ("precision", args.precision),
        ("save_every_seconds", args.save_every_seconds),
        ("eval_every_steps", args.eval_every_steps),
        ("keep_last", args.keep_last),
        ("critic_checkpoint", args.critic_ckpt),
        ("advantage_sidecar", args.adv_sidecar),
        ("beta", args.beta),
        ("bc_anchor_alpha", args.bc_anchor_alpha),
        ("max_sample_weight", args.max_sample_weight),
        ("unmatched_weight", args.unmatched_weight),
        ("aim_horizon_steps", args.aim_horizon_steps),
        ("recompress_prob", args.recompress_prob),
        ("outcome_weight_sidecar", args.outcome_weight_sidecar),
        ("require_gpu_substr", args.require_gpu_substr),
    )
    for k, v in pairs:
        if v is not None:
            overrides[k] = v
    if args.use_batch_adv_stats:
        overrides["use_batch_stats"] = True
    if args.init_checkpoint is not None:
        raw_init = str(args.init_checkpoint).strip()
        if not raw_init or raw_init.lower() == "none":
            overrides["init_checkpoint"] = None
            # Explicitly clear YAML default.
            overrides["train"] = {"init_checkpoint": None}
        else:
            overrides["init_checkpoint"] = raw_init
    return overrides


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    norm_argv = _normalize_argv(argv)
    parser = build_parser()
    args = parser.parse_args(norm_argv)

    default_cfg = "configs/action_awr.yaml" if (args.variant == "c" or args.precompute_only) else "configs/action_bc.yaml"
    cfg_path = args.config if args.config is not None else default_cfg

    overrides = _collect_overrides(args)
    resolved_cfg = resolve_policy_config(cfg_path, variant=args.variant, overrides=overrides)
    mps_cfg = resolved_cfg.get("mps", {})
    configure_mps_watermarks(
        float(mps_cfg.get("high_watermark_ratio", 0.25)),
        float(mps_cfg.get("low_watermark_ratio", 0.15)),
    )
    _ = torch.__version__  # Keep explicit torch reference after watermark setup.

    if args.precompute_only:
        critic_ckpt = args.critic_ckpt or resolved_cfg["awr"].get("critic_checkpoint") or "runs/stage1/best_critic.pt"
        out_sidecar = (
            args.adv_sidecar
            or resolved_cfg["awr"].get("advantage_sidecar")
            or "runs/stage2/advantages_train.parquet"
        )
        eff_shards_dir = args.shards_dir if args.shards_dir is not None else resolved_cfg["data"].get("shards_dir")
        if eff_shards_dir is not None and not (Path(eff_shards_dir) / "manifest.parquet").exists():
            eff_shards_dir = None
        result = precompute_advantages(
            critic_ckpt,
            out_sidecar,
            stats_path=args.adv_stats_out,
            shards_dir=eff_shards_dir,
            repo_id=str(resolved_cfg["data"].get("repo_id", "ArnieRamesh/CounterStrike-Dataset")),
            release=str(resolved_cfg["data"].get("release", "1k")),
            split=str(args.split),
            cache_dir=str(resolved_cfg["data"].get("cache_dir", ".cache/cs2")),
            traj_cache_dir=str(args.traj_cache_dir),
            map_name=args.map_name,
            max_matches=args.max_matches,
            batch_size=int(args.batch_size) if args.batch_size is not None else 2048,
            device=args.device,
            fallback_norm_stats_path=args.fallback_norm_stats,
            overwrite_cache=bool(args.overwrite_cache),
            mps_high=float(mps_cfg.get("high_watermark_ratio", 0.25)),
            mps_low=float(mps_cfg.get("low_watermark_ratio", 0.15)),
        )
        print(json.dumps(result, indent=2, default=str))
        return 0

    explicit_init: str | None = None
    if args.init_checkpoint is not None:
        raw_init = str(args.init_checkpoint).strip()
        if raw_init and raw_init.lower() != "none":
            explicit_init = raw_init

    result = train_policy(
        resolved_cfg,
        variant=args.variant,
        shards_dir=args.shards_dir,
        val_shards_dir=args.val_shards_dir,
        adv_sidecar_path=args.adv_sidecar,
        adv_stats_path=args.adv_stats_out,
        device=args.device,
        resume=args.resume,
        init_checkpoint=explicit_init,
    )
    print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
