"""CLI entrypoint for Stage 1 Parquet-only SetIQLCritic data prep and MPS training."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import replace
from pathlib import Path

from cs2rl.train.device import configure_mps_watermarks

# Configure MPS watermarks before importing torch or allocating Metal buffers.
configure_mps_watermarks(0.25, 0.15)

import torch  # noqa: E402

from cs2rl.eval.offline_action import load_eval_stage1_config  # noqa: E402
from cs2rl.train.train_critic import (  # noqa: E402
    CriticTrainConfig,
    load_critic_train_config,
    train_critic,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare Stage 1 16 Hz Parquet trajectories and train SetIQLCritic on train/val."
    )
    parser.add_argument("--config", default="configs/critic.yaml")
    parser.add_argument("--eval-config", default="configs/eval_stage1.yaml")
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--best-out", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--traj-cache-dir", default=None)
    parser.add_argument("--norm-stats", default=None)
    parser.add_argument("--map", dest="map_name", default=None)
    parser.add_argument("--max-train-matches", type=int, default=None)
    parser.add_argument("--max-val-matches", type=int, default=None)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--overwrite-cache", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--resume-path", default=None)
    parser.add_argument("--device", default=None)

    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--tau", type=float, default=None)
    parser.add_argument("--tau-ego", type=float, default=None)
    parser.add_argument("--n-step", type=int, default=None)
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--polyak-tau", type=float, default=None)
    parser.add_argument("--advantage-beta", type=float, default=None)
    parser.add_argument("--grad-clip-norm", type=float, default=None)
    parser.add_argument("--v-team-loss-weight", type=float, default=None)
    parser.add_argument("--v-team-bce-weight", type=float, default=None)
    parser.add_argument("--v-team-label-smoothing", type=float, default=None)
    parser.add_argument("--v-team-td-weight", type=float, default=None)
    parser.add_argument("--team-return-loss-weight", type=float, default=None)
    parser.add_argument("--v-ego-loss-weight", type=float, default=None)
    parser.add_argument("--ood-action-reg", type=float, default=None)
    parser.add_argument("--v-net-weight-decay", type=float, default=None)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--num-heads", type=int, default=None)
    parser.add_argument("--num-set-layers", type=int, default=None)
    parser.add_argument("--mlp-dropout", type=float, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--lr-schedule", choices=("cosine", "constant"), default=None)
    parser.add_argument("--eval-every-epochs", type=int, default=None)
    parser.add_argument("--eval-every-steps", type=int, default=None)
    parser.add_argument("--early-stop-patience", type=int, default=None)
    parser.add_argument("--val-bootstrap", type=int, default=None)
    parser.add_argument("--save-every-seconds", type=float, default=None)
    parser.add_argument("--keep-last", type=int, default=None)
    parser.add_argument("--feature-dtype", choices=("float32", "float16"), default=None)
    return parser


def apply_cli_overrides(cfg: CriticTrainConfig, args: argparse.Namespace) -> CriticTrainConfig:
    data_cfg = cfg.data
    if args.cache_dir is not None:
        data_cfg = replace(data_cfg, cache_dir=str(args.cache_dir))
    if args.traj_cache_dir is not None:
        data_cfg = replace(data_cfg, traj_cache_dir=str(args.traj_cache_dir))
    if args.norm_stats is not None:
        data_cfg = replace(data_cfg, norm_stats_path=str(args.norm_stats))

    iql_cfg = cfg.iql
    if args.tau is not None:
        iql_cfg = replace(iql_cfg, tau=float(args.tau))
    if args.tau_ego is not None:
        iql_cfg = replace(iql_cfg, tau_ego=float(args.tau_ego))
    if args.n_step is not None:
        iql_cfg = replace(iql_cfg, n_step=int(args.n_step))
    if args.gamma is not None:
        iql_cfg = replace(iql_cfg, gamma=float(args.gamma))
    if args.polyak_tau is not None:
        iql_cfg = replace(iql_cfg, polyak_tau=float(args.polyak_tau))
    if args.advantage_beta is not None:
        iql_cfg = replace(iql_cfg, advantage_beta=float(args.advantage_beta))
    if args.grad_clip_norm is not None:
        iql_cfg = replace(iql_cfg, grad_clip_norm=float(args.grad_clip_norm))
    if args.v_team_loss_weight is not None:
        iql_cfg = replace(iql_cfg, v_team_loss_weight=float(args.v_team_loss_weight))
    if args.v_team_bce_weight is not None:
        iql_cfg = replace(iql_cfg, v_team_bce_weight=float(args.v_team_bce_weight))
    if args.v_team_label_smoothing is not None:
        iql_cfg = replace(iql_cfg, v_team_label_smoothing=float(args.v_team_label_smoothing))
    if args.v_team_td_weight is not None:
        iql_cfg = replace(iql_cfg, v_team_td_weight=float(args.v_team_td_weight))
    if args.team_return_loss_weight is not None:
        iql_cfg = replace(iql_cfg, team_return_loss_weight=float(args.team_return_loss_weight))
    if args.v_ego_loss_weight is not None:
        iql_cfg = replace(iql_cfg, v_ego_loss_weight=float(args.v_ego_loss_weight))
    if args.ood_action_reg is not None:
        iql_cfg = replace(iql_cfg, ood_action_reg=float(args.ood_action_reg))

    model_cfg = replace(
        cfg.model,
        tau=float(iql_cfg.tau),
        tau_ego=float(iql_cfg.tau_ego),
        n_step=int(iql_cfg.n_step),
        gamma=float(iql_cfg.gamma),
        polyak_tau=float(iql_cfg.polyak_tau),
        advantage_beta=float(iql_cfg.advantage_beta),
        v_team_loss_weight=float(iql_cfg.v_team_loss_weight),
        v_team_bce_weight=float(iql_cfg.v_team_bce_weight),
        v_team_label_smoothing=float(iql_cfg.v_team_label_smoothing),
        v_team_td_weight=float(iql_cfg.v_team_td_weight),
        v_team_detach_logit_repr=bool(iql_cfg.v_team_detach_logit_repr),
        team_return_loss_weight=float(iql_cfg.team_return_loss_weight),
        v_ego_loss_weight=float(iql_cfg.v_ego_loss_weight),
        ood_action_reg=float(iql_cfg.ood_action_reg),
    )
    if args.hidden_dim is not None:
        model_cfg = replace(model_cfg, hidden_dim=int(args.hidden_dim))
    if args.num_heads is not None:
        model_cfg = replace(model_cfg, num_heads=int(args.num_heads))
    if args.num_set_layers is not None:
        model_cfg = replace(model_cfg, num_set_layers=int(args.num_set_layers))
    if args.mlp_dropout is not None:
        model_cfg = replace(model_cfg, mlp_dropout=float(args.mlp_dropout))

    train_cfg = cfg.train
    if args.run_dir is not None:
        train_cfg = replace(train_cfg, run_dir=str(args.run_dir))
    if args.seed is not None:
        train_cfg = replace(train_cfg, seed=int(args.seed))
    if args.epochs is not None:
        train_cfg = replace(train_cfg, epochs=int(args.epochs))
        if args.max_steps is None:
            train_cfg = replace(train_cfg, max_steps=None)
    if args.max_steps is not None:
        train_cfg = replace(train_cfg, max_steps=int(args.max_steps))
    if args.batch_size is not None:
        train_cfg = replace(train_cfg, batch_size=int(args.batch_size))
    if args.lr is not None:
        train_cfg = replace(train_cfg, lr=float(args.lr))
    if args.weight_decay is not None:
        train_cfg = replace(train_cfg, weight_decay=float(args.weight_decay))
    if args.v_net_weight_decay is not None:
        train_cfg = replace(train_cfg, v_net_weight_decay=float(args.v_net_weight_decay))
    if args.warmup_steps is not None:
        train_cfg = replace(train_cfg, warmup_steps=int(args.warmup_steps))
    if args.lr_schedule is not None:
        train_cfg = replace(train_cfg, lr_schedule=str(args.lr_schedule))
    if args.eval_every_epochs is not None:
        train_cfg = replace(train_cfg, eval_every_epochs=int(args.eval_every_epochs))
    if args.eval_every_steps is not None:
        train_cfg = replace(train_cfg, eval_every_steps=int(args.eval_every_steps))
    if args.early_stop_patience is not None:
        train_cfg = replace(train_cfg, early_stop_patience=int(args.early_stop_patience))
    if args.save_every_seconds is not None:
        train_cfg = replace(train_cfg, save_every_seconds=float(args.save_every_seconds))
    if args.keep_last is not None:
        train_cfg = replace(train_cfg, keep_last=int(args.keep_last))
    if args.feature_dtype is not None:
        train_cfg = replace(train_cfg, feature_dtype=str(args.feature_dtype))

    return replace(cfg, data=data_cfg, iql=iql_cfg, model=model_cfg, train=train_cfg)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = build_parser()
    args = parser.parse_args(argv)

    cfg = load_critic_train_config(args.config)
    cfg = apply_cli_overrides(cfg, args)
    configure_mps_watermarks(cfg.mps.high_watermark_ratio, cfg.mps.low_watermark_ratio)

    eval_cfg = (
        load_eval_stage1_config(args.eval_config)
        if Path(args.eval_config).exists()
        else None
    )

    if args.best_out is not None:
        best_out: Path | None = Path(args.best_out)
    elif args.run_dir is not None:
        best_out = Path(cfg.train.run_dir) / "best_critic.pt"
    else:
        best_out = Path("runs/stage1/best_critic.pt")

    _ = torch.__version__  # Keep explicit torch import after watermark setup.
    result = train_critic(
        cfg,
        eval_config=eval_cfg,
        map_name=args.map_name,
        max_train_matches=args.max_train_matches,
        max_val_matches=args.max_val_matches,
        prepare_only=bool(args.prepare_only),
        overwrite_cache=bool(args.overwrite_cache),
        resume=bool(args.resume),
        resume_path=args.resume_path,
        device=args.device,
        best_checkpoint_out=best_out,
        val_bootstrap_samples=args.val_bootstrap,
    )
    print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
