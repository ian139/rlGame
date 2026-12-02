"""Stage 1 privileged 10-player SetIQLCritic trainer, checkpointing, and val evaluator."""

from __future__ import annotations

import logging
import math
import random
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import yaml

from cs2rl.data.hub import CounterStrikeHub
from cs2rl.data.parquet_trajectory import (
    EvalRoundData,
    NormStats,
    ParquetTransitionDataset,
    RewardConfig,
    TrajectoryBuildConfig,
    compute_train_norm_stats,
    load_eval_round_data,
    prepare_stage1_cache,
    reward_config_from_dict,
)
from cs2rl.models.critic import SetIQLCritic, SetIQLCriticConfig, iql_losses
from cs2rl.train.checkpoint import (
    CheckpointManager,
    PreemptionHandler,
    ResumeState,
    _atomic_copy,
)
from cs2rl.train.device import (
    clear_device_cache,
    configure_mps_watermarks,
    device_memory_mb,
    pick_device,
    sdpa_dropout,
)

if TYPE_CHECKING:
    from cs2rl.eval.offline_action import EvalStage1Config

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CriticDataConfig:
    repo_id: str = "ArnieRamesh/CounterStrike-Dataset"
    release: str = "1k"
    cache_dir: str = ".cache/cs2"
    traj_cache_dir: str = ".cache/cs2/stage1_traj"
    norm_stats_path: str = "runs/stage1/norm_stats.json"
    parquet_only: bool = True
    tables: tuple[str, ...] = ("actions", "states", "events", "visibility")
    sample_hz: int = 16
    tick_stride: int = 4
    live_ticks_only: bool = True
    require_10_players: bool = True
    include_visibility: bool = False
    cache_dtype: str = "float32"
    train_split: str = "train"
    val_split: str = "val"


@dataclass(frozen=True)
class NormalizationConfig:
    fit_split: str = "train"
    clip_value: float = 10.0
    min_std: float = 1e-4


@dataclass(frozen=True)
class IQLHyperConfig:
    tau: float = 0.75
    tau_ego: float = 0.50
    n_step: int = 8
    gamma: float = 0.994
    polyak_tau: float = 0.005
    advantage_beta: float = 3.0
    max_advantage_weight: float = 20.0
    grad_clip_norm: float = 1.0
    v_team_loss_weight: float = 1.0
    v_team_bce_weight: float = 0.15
    v_team_label_smoothing: float = 0.10
    v_team_td_weight: float = 0.85
    v_team_detach_logit_repr: bool = True
    team_return_loss_weight: float = 1.0
    v_ego_loss_weight: float = 2.0
    ood_action_reg: float = 0.25


@dataclass(frozen=True)
class TrainLoopConfig:
    seed: int = 42
    epochs: int = 20
    batch_size: int = 2048
    num_workers: int = 0
    lr: float = 3.0e-4
    weight_decay: float = 1.0e-4
    v_net_weight_decay: float = 1.0e-2
    lr_schedule: str = "cosine"
    warmup_steps: int = 500
    eval_every_epochs: int = 1
    save_every_seconds: float = 900.0
    keep_last: int = 3
    run_dir: str = "runs/stage1/critic"
    best_metric_name: str = "val_auc_le_0_5"
    best_mode: str = "max"
    max_steps: int | None = None
    eval_every_steps: int | None = None
    early_stop_patience: int = 4
    feature_dtype: str = "float32"


@dataclass(frozen=True)
class CriticMpsConfig:
    high_watermark_ratio: float = 0.25
    low_watermark_ratio: float = 0.15
    dtype: str = "float32"
    log_memory_every_steps: int = 100


@dataclass(frozen=True)
class CriticTrainConfig:
    data: CriticDataConfig = field(default_factory=CriticDataConfig)
    rewards: RewardConfig = field(default_factory=RewardConfig)
    normalization: NormalizationConfig = field(default_factory=NormalizationConfig)
    model: SetIQLCriticConfig = field(default_factory=SetIQLCriticConfig)
    iql: IQLHyperConfig = field(default_factory=IQLHyperConfig)
    train: TrainLoopConfig = field(default_factory=TrainLoopConfig)
    mps: CriticMpsConfig = field(default_factory=CriticMpsConfig)

    def to_dict(self) -> dict[str, Any]:
        return {
            "data": asdict(self.data),
            "rewards": asdict(self.rewards),
            "normalization": asdict(self.normalization),
            "model": asdict(self.model),
            "iql": asdict(self.iql),
            "train": asdict(self.train),
            "mps": asdict(self.mps),
        }


@dataclass
class PreparedCriticData:
    train_cache_paths: list[Path]
    val_cache_paths: list[Path]
    norm_stats: NormStats
    norm_stats_path: Path
    train_stats: dict[str, Any] = field(default_factory=dict)
    val_stats: dict[str, Any] = field(default_factory=dict)


@dataclass
class LoadedCriticCheckpoint:
    critic: SetIQLCritic
    norm_stats: NormStats
    critic_config: SetIQLCriticConfig
    train_config: dict[str, Any]
    epoch: int
    global_step: int
    best_metric: float | None
    metrics: dict[str, float] | None
    path: Path


def _assert_non_test_split(split: str, *, context: str = "train_critic") -> None:
    if split not in ("train", "val"):
        raise ValueError(
            f"Forbidden split {split!r} in {context}; training and selection allow only 'train' and 'val'."
        )


def _validate_critic_train_config(cfg: CriticTrainConfig) -> None:
    if cfg.data.parquet_only is not True:
        raise ValueError(f"Stage 1 requires data.parquet_only=True, got {cfg.data.parquet_only!r}")
    if cfg.data.live_ticks_only is not True:
        raise ValueError(
            f"Stage 1 requires data.live_ticks_only=True, got {cfg.data.live_ticks_only!r}"
        )
    if int(cfg.data.sample_hz) != 16:
        raise ValueError(f"Stage 1 requires data.sample_hz=16, got {cfg.data.sample_hz!r}")
    if int(cfg.data.tick_stride) < 1:
        raise ValueError(f"data.tick_stride must be >= 1, got {cfg.data.tick_stride!r}")
    if cfg.data.train_split != "train":
        raise ValueError(f"data.train_split must be 'train', got {cfg.data.train_split!r}")
    if cfg.data.val_split != "val":
        raise ValueError(f"data.val_split must be 'val', got {cfg.data.val_split!r}")
    if cfg.normalization.fit_split != "train":
        raise ValueError(
            f"normalization.fit_split must be 'train', got {cfg.normalization.fit_split!r}"
        )
    if cfg.mps.dtype != "float32":
        raise ValueError(f"mps.dtype must be 'float32' (zero fp64), got {cfg.mps.dtype!r}")
    if not (0.0 < cfg.mps.low_watermark_ratio <= cfg.mps.high_watermark_ratio <= 1.0):
        raise ValueError(
            f"Invalid MPS watermarks: low={cfg.mps.low_watermark_ratio}, high={cfg.mps.high_watermark_ratio}"
        )
    if cfg.train.lr_schedule not in ("cosine", "constant"):
        raise ValueError(
            f"train.lr_schedule must be 'cosine' or 'constant', got {cfg.train.lr_schedule!r}"
        )
    if cfg.train.best_mode not in ("min", "max"):
        raise ValueError(f"train.best_mode must be 'min' or 'max', got {cfg.train.best_mode!r}")
    if cfg.train.feature_dtype not in ("float32", "float16"):
        raise ValueError(
            f"train.feature_dtype must be 'float32' or 'float16', got {cfg.train.feature_dtype!r}"
        )


def load_critic_train_config(path: str | Path = "configs/critic.yaml") -> CriticTrainConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(raw)!r}")

    data_raw = dict(raw.get("data", {}) or {})
    splits_raw = dict(data_raw.pop("splits", {}) or {})
    train_split = str(splits_raw.get("train", data_raw.pop("train_split", "train")))
    val_split = str(splits_raw.get("val", data_raw.pop("val_split", "val")))
    tables_raw = tuple(str(x) for x in data_raw.pop("tables", ("actions", "states", "events", "visibility")))
    data_cfg = CriticDataConfig(
        **{
            **{k: v for k, v in data_raw.items() if k in CriticDataConfig.__dataclass_fields__},
            "tables": tables_raw,
            "train_split": train_split,
            "val_split": val_split,
        }
    )

    rewards_cfg = reward_config_from_dict(dict(raw.get("rewards", {}) or {}))

    norm_raw = dict(raw.get("normalization", {}) or {})
    norm_cfg = NormalizationConfig(
        **{k: v for k, v in norm_raw.items() if k in NormalizationConfig.__dataclass_fields__}
    )

    iql_raw = dict(raw.get("iql", {}) or {})
    iql_cfg = IQLHyperConfig(
        **{k: v for k, v in iql_raw.items() if k in IQLHyperConfig.__dataclass_fields__}
    )

    model_raw = dict(raw.get("model", {}) or {})
    model_fields = {k: v for k, v in model_raw.items() if k in SetIQLCriticConfig.__dataclass_fields__}
    model_fields.update(
        {
            "tau": float(iql_cfg.tau),
            "tau_ego": float(iql_cfg.tau_ego),
            "n_step": int(iql_cfg.n_step),
            "gamma": float(iql_cfg.gamma),
            "polyak_tau": float(iql_cfg.polyak_tau),
            "advantage_beta": float(iql_cfg.advantage_beta),
            "v_team_loss_weight": float(iql_cfg.v_team_loss_weight),
            "v_team_bce_weight": float(iql_cfg.v_team_bce_weight),
            "v_team_label_smoothing": float(iql_cfg.v_team_label_smoothing),
            "v_team_td_weight": float(iql_cfg.v_team_td_weight),
            "v_team_detach_logit_repr": bool(iql_cfg.v_team_detach_logit_repr),
            "team_return_loss_weight": float(iql_cfg.team_return_loss_weight),
            "v_ego_loss_weight": float(iql_cfg.v_ego_loss_weight),
            "ood_action_reg": float(iql_cfg.ood_action_reg),
        }
    )
    model_cfg = SetIQLCriticConfig(**model_fields)

    train_raw = dict(raw.get("train", {}) or {})
    train_cfg = TrainLoopConfig(
        **{k: v for k, v in train_raw.items() if k in TrainLoopConfig.__dataclass_fields__}
    )

    mps_raw = dict(raw.get("mps", {}) or {})
    mps_cfg = CriticMpsConfig(
        **{k: v for k, v in mps_raw.items() if k in CriticMpsConfig.__dataclass_fields__}
    )

    cfg = CriticTrainConfig(
        data=data_cfg,
        rewards=rewards_cfg,
        normalization=norm_cfg,
        model=model_cfg,
        iql=iql_cfg,
        train=train_cfg,
        mps=mps_cfg,
    )
    _validate_critic_train_config(cfg)
    return cfg


def prepare_critic_data(
    config: CriticTrainConfig,
    *,
    hub: CounterStrikeHub | None = None,
    map_name: str | None = None,
    max_train_matches: int | None = None,
    max_val_matches: int | None = None,
    overwrite: bool = False,
    download_val_visibility: bool = True,
    norm_stats_path: str | Path | None = None,
) -> PreparedCriticData:
    _validate_critic_train_config(config)
    _assert_non_test_split(config.data.train_split, context="prepare_critic_data.train")
    _assert_non_test_split(config.data.val_split, context="prepare_critic_data.val")

    active_hub = hub or CounterStrikeHub(
        repo_id=config.data.repo_id,
        release=config.data.release,
        cache_dir=config.data.cache_dir,
    )
    traj_cfg = TrajectoryBuildConfig(
        tick_stride=int(config.data.tick_stride),
        require_10_players=bool(config.data.require_10_players),
        include_visibility=bool(config.data.include_visibility),
        cache_dtype=str(config.data.cache_dtype),
        rewards=config.rewards,
    )

    train_stats: dict[str, Any] = {}
    val_stats: dict[str, Any] = {}
    train_paths = prepare_stage1_cache(
        active_hub,
        config.data.train_split,
        traj_cache_dir=config.data.traj_cache_dir,
        config=traj_cfg,
        map_name=map_name,
        max_matches=max_train_matches,
        overwrite=overwrite,
        stats_out=train_stats,
    )
    val_paths = prepare_stage1_cache(
        active_hub,
        config.data.val_split,
        traj_cache_dir=config.data.traj_cache_dir,
        config=traj_cfg,
        map_name=map_name,
        max_matches=max_val_matches,
        overwrite=overwrite,
        stats_out=val_stats,
    )

    if download_val_visibility:
        val_mids = active_hub.split_match_ids(split=config.data.val_split, map_name=map_name)
        if max_val_matches is not None:
            val_mids = val_mids[: int(max_val_matches)]
        for mid in val_mids:
            active_hub.download_table(mid, "visibility")

    target_norm_path = Path(norm_stats_path or config.data.norm_stats_path)
    norm_stats = compute_train_norm_stats(
        train_paths,
        clip_value=config.normalization.clip_value,
        min_std=config.normalization.min_std,
        mask_dead_players=True,
        save_path=target_norm_path,
    )
    run_norm_path = Path(config.train.run_dir) / "norm_stats.json"
    if run_norm_path.resolve() != target_norm_path.resolve():
        norm_stats.save_json(run_norm_path)

    return PreparedCriticData(
        train_cache_paths=train_paths,
        val_cache_paths=val_paths,
        norm_stats=norm_stats,
        norm_stats_path=target_norm_path,
        train_stats=train_stats,
        val_stats=val_stats,
    )


def load_split_eval_rounds(
    hub: CounterStrikeHub,
    split: str,
    *,
    eval_config: EvalStage1Config | None = None,
    norm_stats: NormStats | None = None,
    rewards: RewardConfig | None = None,
    map_name: str | None = None,
    max_matches: int | None = None,
    allow_test: bool = False,
) -> tuple[list[str], list[EvalRoundData]]:
    if split == "test" and not allow_test:
        raise ValueError("Refusing to load 'test' split without allow_test=True")
    if split not in ("train", "val", "test"):
        raise ValueError(f"Expected split in ('train', 'val', 'test'), got {split!r}")

    from cs2rl.eval.offline_action import EvalStage1Config as _EvalStage1Config

    cfg = eval_config or _EvalStage1Config()
    traj_cfg = TrajectoryBuildConfig(
        tick_stride=int(cfg.tick_stride),
        require_10_players=True,
        include_visibility=True,
        cache_dtype="float32",
        rewards=rewards or RewardConfig(),
    )
    match_ids = hub.split_match_ids(split=split, map_name=map_name)
    if max_matches is not None:
        match_ids = match_ids[: int(max_matches)]

    eval_rounds: list[EvalRoundData] = []
    for mid in match_ids:
        rounds = load_eval_round_data(
            hub,
            mid,
            norm_stats=norm_stats,
            mask_dead_players=bool(cfg.critic_eval.mask_dead_players),
            config=traj_cfg,
        )
        eval_rounds.extend(rounds)
    return list(match_ids), eval_rounds


def _assert_no_fp64_module(module: torch.nn.Module) -> None:
    for name, p in module.named_parameters():
        if p.dtype == torch.float64:
            raise RuntimeError(f"Found forbidden float64 parameter: {name}")
    for name, b in module.named_buffers():
        if b.dtype == torch.float64:
            raise RuntimeError(f"Found forbidden float64 buffer: {name}")


def _move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for key, val in batch.items():
        if isinstance(val, dict):
            sub: dict[str, Any] = {}
            for sk, sv in val.items():
                if torch.is_tensor(sv):
                    if sv.dtype == torch.float64:
                        raise TypeError(f"Forbidden float64 tensor in batch[{key!r}][{sk!r}]")
                    sub[sk] = sv.to(device=device)
                else:
                    sub[sk] = sv
            moved[key] = sub
        elif torch.is_tensor(val):
            if val.dtype == torch.float64:
                raise TypeError(f"Forbidden float64 tensor in batch[{key!r}]")
            moved[key] = val.to(device=device)
        else:
            moved[key] = val
    return moved


def _critic_config_from_payload(
    cfg_dict: dict[str, Any],
    device: torch.device,
) -> SetIQLCriticConfig:
    if "model" in cfg_dict and isinstance(cfg_dict["model"], dict):
        m_dict = dict(cfg_dict["model"])
    else:
        m_dict = dict(cfg_dict)
    valid = {k: v for k, v in m_dict.items() if k in SetIQLCriticConfig.__dataclass_fields__}
    if "iql" in cfg_dict and isinstance(cfg_dict["iql"], dict):
        iql_d = cfg_dict["iql"]
        for k in (
            "tau",
            "tau_ego",
            "gamma",
            "polyak_tau",
            "advantage_beta",
            "v_team_loss_weight",
            "v_team_bce_weight",
            "v_team_label_smoothing",
            "v_team_td_weight",
            "team_return_loss_weight",
            "v_ego_loss_weight",
            "ood_action_reg",
        ):
            if k in iql_d:
                valid[k] = float(iql_d[k])
        if "v_team_detach_logit_repr" in iql_d:
            valid["v_team_detach_logit_repr"] = bool(iql_d["v_team_detach_logit_repr"])
        if "n_step" in iql_d:
            valid["n_step"] = int(iql_d["n_step"])
    if "attn_dropout" in valid:
        valid["attn_dropout"] = sdpa_dropout(device, float(valid["attn_dropout"]))
    return SetIQLCriticConfig(**valid)


def load_critic_checkpoint(
    checkpoint_path: str | Path,
    *,
    device: torch.device | str | None = None,
    mps_high: float = 0.25,
    mps_low: float = 0.15,
    fallback_norm_stats_path: str | Path | None = None,
) -> LoadedCriticCheckpoint:
    configure_mps_watermarks(mps_high, mps_low)
    dev = pick_device(str(device) if device is not None else None)

    ckpt_path = Path(checkpoint_path)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    train_cfg = dict(payload.get("config", {}) or {})

    norm_dict = payload.get("norm_stats")
    if norm_dict is None:
        norm_dict = train_cfg.get("norm_stats")
    if norm_dict is not None:
        norm_stats = NormStats.from_dict(norm_dict)
    elif fallback_norm_stats_path is not None and Path(fallback_norm_stats_path).exists():
        norm_stats = NormStats.load_json(fallback_norm_stats_path)
    else:
        raise KeyError(
            f"Checkpoint {ckpt_path} does not contain 'norm_stats' and no fallback_norm_stats_path exists."
        )

    critic_cfg = _critic_config_from_payload(train_cfg, dev)
    critic = SetIQLCritic(critic_cfg)
    critic.load_state_dict(payload["model"])
    critic = critic.to(device=dev, dtype=torch.float32)
    _assert_no_fp64_module(critic)
    critic.eval()

    return LoadedCriticCheckpoint(
        critic=critic,
        norm_stats=norm_stats,
        critic_config=critic_cfg,
        train_config=train_cfg,
        epoch=int(payload.get("epoch", 0)),
        global_step=int(payload.get("global_step", 0)),
        best_metric=payload.get("best_metric"),
        metrics=payload.get("metrics"),
        path=ckpt_path,
    )


def _make_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    lr_schedule: str,
    warmup_steps: int,
    total_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup = max(0, int(warmup_steps))
    tot = max(1, int(total_steps))

    def _lr_lambda(step: int) -> float:
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        if lr_schedule == "constant":
            return 1.0
        denom = max(1, tot - warmup)
        prog = min(1.0, max(0.0, float(step - warmup) / float(denom)))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * prog)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


@torch.no_grad()
def _compute_val_dataset_losses(
    critic: SetIQLCritic,
    val_dataset: ParquetTransitionDataset,
    *,
    device: torch.device,
    batch_size: int,
    max_batches: int = 32,
) -> dict[str, float]:
    n = len(val_dataset)
    if n == 0:
        return {}
    was_training = critic.training
    critic.eval()
    v_losses: list[float] = []
    v_team_losses: list[float] = []
    v_team_bce_losses: list[float] = []
    v_team_ret_losses: list[float] = []
    v_ego_losses: list[float] = []
    q_losses: list[float] = []
    ood_losses: list[float] = []
    tot_losses: list[float] = []
    try:
        n_batches = min(max_batches, max(1, math.ceil(n / batch_size)))
        stride_step = max(1, (n // batch_size) // max(1, n_batches))
        total_possible = max(1, math.ceil(n / batch_size))
        for b_i in range(0, total_possible, stride_step):
            if len(tot_losses) >= n_batches:
                break
            start = b_i * batch_size
            end = min(n, start + batch_size)
            idx = torch.arange(start, end, dtype=torch.int64)
            batch = _move_batch_to_device(val_dataset._gather_batch(idx), device)
            losses = iql_losses(critic, batch)
            tot_losses.append(float(losses["loss"].item()))
            v_losses.append(float(losses["v_loss"].item()))
            v_team_losses.append(float(losses["v_team_loss"].item()))
            v_team_bce_losses.append(float(losses["v_team_bce_loss"].item()))
            v_team_ret_losses.append(float(losses["v_team_ret_loss"].item()))
            v_ego_losses.append(float(losses["v_ego_loss"].item()))
            q_losses.append(float(losses["q_loss"].item()))
            ood_losses.append(float(losses["ood_loss"].item()))
    finally:
        critic.train(was_training)
    if not tot_losses:
        return {}
    return {
        "val_loss": float(np.mean(tot_losses)),
        "val_v_loss": float(np.mean(v_losses)),
        "val_v_team_loss": float(np.mean(v_team_losses)),
        "val_v_team_bce_loss": float(np.mean(v_team_bce_losses)),
        "val_v_team_ret_loss": float(np.mean(v_team_ret_losses)),
        "val_v_ego_loss": float(np.mean(v_ego_losses)),
        "val_q_loss": float(np.mean(q_losses)),
        "val_ood_loss": float(np.mean(ood_losses)),
    }


def _assert_resume_hparams_match(ckpt_path: Path, config: CriticTrainConfig) -> None:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    stored = payload.get("config")
    if not isinstance(stored, dict) or not stored:
        return
    mismatches: list[str] = []
    stored_iql = stored.get("iql", {})
    if isinstance(stored_iql, dict):
        for k, cur_v in (
            ("tau", float(config.iql.tau)),
            ("tau_ego", float(config.iql.tau_ego)),
            ("gamma", float(config.iql.gamma)),
            ("polyak_tau", float(config.iql.polyak_tau)),
            ("v_team_loss_weight", float(config.iql.v_team_loss_weight)),
            ("v_team_bce_weight", float(config.iql.v_team_bce_weight)),
            ("v_team_label_smoothing", float(config.iql.v_team_label_smoothing)),
            ("v_team_td_weight", float(config.iql.v_team_td_weight)),
            ("team_return_loss_weight", float(config.iql.team_return_loss_weight)),
            ("v_ego_loss_weight", float(config.iql.v_ego_loss_weight)),
            ("ood_action_reg", float(config.iql.ood_action_reg)),
        ):
            if k in stored_iql and not math.isclose(
                float(stored_iql[k]), cur_v, rel_tol=1e-6, abs_tol=1e-9
            ):
                mismatches.append(f"iql.{k}: ckpt={stored_iql[k]!r} vs current={cur_v!r}")
        if "n_step" in stored_iql and int(stored_iql["n_step"]) != int(config.iql.n_step):
            mismatches.append(
                f"iql.n_step: ckpt={stored_iql['n_step']!r} vs current={config.iql.n_step!r}"
            )
    stored_train = stored.get("train", {})
    if isinstance(stored_train, dict):
        if "lr" in stored_train and not math.isclose(
            float(stored_train["lr"]), float(config.train.lr), rel_tol=1e-6, abs_tol=1e-12
        ):
            mismatches.append(f"train.lr: ckpt={stored_train['lr']!r} vs current={config.train.lr!r}")
        if "lr_schedule" in stored_train and str(stored_train["lr_schedule"]) != str(
            config.train.lr_schedule
        ):
            mismatches.append(
                f"train.lr_schedule: ckpt={stored_train['lr_schedule']!r} vs current={config.train.lr_schedule!r}"
            )
        if "batch_size" in stored_train and int(stored_train["batch_size"]) != int(
            config.train.batch_size
        ):
            mismatches.append(
                f"train.batch_size: ckpt={stored_train['batch_size']!r} vs current={config.train.batch_size!r}"
            )
    del payload
    if mismatches:
        raise ValueError(
            f"Resume hyperparameter mismatch for {ckpt_path}: " + "; ".join(mismatches)
        )


def _finite_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def train_critic_from_datasets(
    config: CriticTrainConfig,
    *,
    train_dataset: ParquetTransitionDataset,
    val_eval_rounds: Sequence[EvalRoundData],
    norm_stats: NormStats,
    val_dataset: ParquetTransitionDataset | None = None,
    eval_config: EvalStage1Config | None = None,
    device: torch.device | str | None = None,
    resume: bool = False,
    resume_path: str | Path | None = None,
    best_checkpoint_out: str | Path | None = None,
    val_bootstrap_samples: int | None = None,
    on_step_end: Callable[[int, int, int], None] | None = None,
) -> dict[str, Any]:
    _validate_critic_train_config(config)
    configure_mps_watermarks(config.mps.high_watermark_ratio, config.mps.low_watermark_ratio)
    dev = pick_device(str(device) if device is not None else None)

    n_train = len(train_dataset)
    if n_train == 0:
        raise ValueError("train_dataset is empty")

    seed = int(config.train.seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    eff_attn_drop = sdpa_dropout(dev, float(config.model.attn_dropout))
    critic_cfg = replace(
        config.model,
        attn_dropout=eff_attn_drop,
        tau=float(config.iql.tau),
        tau_ego=float(config.iql.tau_ego),
        n_step=int(config.iql.n_step),
        gamma=float(config.iql.gamma),
        polyak_tau=float(config.iql.polyak_tau),
        advantage_beta=float(config.iql.advantage_beta),
        v_team_loss_weight=float(config.iql.v_team_loss_weight),
        v_team_bce_weight=float(config.iql.v_team_bce_weight),
        v_team_label_smoothing=float(config.iql.v_team_label_smoothing),
        v_team_td_weight=float(config.iql.v_team_td_weight),
        v_team_detach_logit_repr=bool(config.iql.v_team_detach_logit_repr),
        team_return_loss_weight=float(config.iql.team_return_loss_weight),
        v_ego_loss_weight=float(config.iql.v_ego_loss_weight),
        ood_action_reg=float(config.iql.ood_action_reg),
    )
    critic = SetIQLCritic(critic_cfg).to(device=dev, dtype=torch.float32)
    _assert_no_fp64_module(critic)

    trainable_params = [p for p in critic.parameters() if p.requires_grad]
    v_net_params = [p for p in critic.v_net.parameters() if p.requires_grad]
    v_net_ids = {id(p) for p in v_net_params}
    other_params = [p for p in trainable_params if id(p) not in v_net_ids]
    param_groups = [
        {"params": v_net_params, "weight_decay": float(config.train.v_net_weight_decay)},
        {"params": other_params, "weight_decay": float(config.train.weight_decay)},
    ]
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=float(config.train.lr),
    )

    batch_size = max(1, int(config.train.batch_size))
    steps_per_epoch = max(1, math.ceil(n_train / batch_size))
    max_steps = int(config.train.max_steps) if config.train.max_steps is not None else None
    total_steps = max_steps if max_steps is not None else (int(config.train.epochs) * steps_per_epoch)

    scheduler = _make_lr_scheduler(
        optimizer,
        lr_schedule=config.train.lr_schedule,
        warmup_steps=int(config.train.warmup_steps),
        total_steps=total_steps,
    )

    run_dir = Path(config.train.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    norm_stats.save_json(run_dir / "norm_stats.json")

    from cs2rl.eval.offline_action import (
        EvalStage1Config as _EvalStage1Config,
    )
    from cs2rl.eval.offline_action import (
        evaluate_critic,
    )

    eval_cfg = eval_config or _EvalStage1Config()
    eff_val_bootstrap = (
        int(val_bootstrap_samples)
        if val_bootstrap_samples is not None
        else int(eval_cfg.bootstrap.n_bootstrap)
    )

    ckpt_mgr = CheckpointManager(
        run_dir,
        keep_last=int(config.train.keep_last),
        best_metric_name=config.train.best_metric_name,
        best_mode=config.train.best_mode,
        save_every_seconds=float(config.train.save_every_seconds),
    )

    if resume_path is not None:
        rp = Path(resume_path)
        if not rp.exists():
            raise FileNotFoundError(f"Requested resume_path does not exist: {rp}")
        _assert_resume_hparams_match(rp, config)
        res_state = ckpt_mgr.resume(
            model=critic,
            optimizer=optimizer,
            scheduler=scheduler,
            path=rp,
            map_location=dev,
            restore_rng=True,
        )
    elif resume:
        latest_ckpt = ckpt_mgr.find_latest()
        if latest_ckpt is not None and latest_ckpt.exists():
            _assert_resume_hparams_match(latest_ckpt, config)
        res_state = ckpt_mgr.resume(
            model=critic,
            optimizer=optimizer,
            scheduler=scheduler,
            map_location=dev,
            restore_rng=True,
        )
    else:
        res_state = ResumeState()

    critic = critic.to(device=dev, dtype=torch.float32)
    _assert_no_fp64_module(critic)

    global_step = int(res_state.global_step)
    start_epoch = int(res_state.epoch)
    start_cursor = int(res_state.shard_cursor)

    cfg_dict = config.to_dict()
    extra_payload = {"norm_stats": norm_stats.to_dict()}

    last_metrics: dict[str, float] = dict(res_state.metrics or {})
    last_eval_res: dict[str, Any] | None = None
    last_eval_step = -1
    preempted = False
    early_stopped = False
    no_improve_evals = 0
    patience = max(0, int(config.train.early_stop_patience))

    def _is_better(new_val: float | None, prev_val: float | None) -> bool:
        if new_val is None:
            return False
        if prev_val is None:
            return True
        if config.train.best_mode == "max":
            return new_val > prev_val
        return new_val < prev_val

    def _build_eval_metrics(
        train_stats: dict[str, float],
        eval_res: dict[str, Any],
        val_ds_losses: dict[str, float],
        mem_info: dict[str, float],
    ) -> dict[str, float]:
        metrics: dict[str, float] = {}
        for k, v in train_stats.items():
            fv = _finite_float(v)
            if fv is not None:
                metrics[k] = fv
        for k, v in val_ds_losses.items():
            fv = _finite_float(v)
            if fv is not None:
                metrics[k] = fv

        val_auc = _finite_float(eval_res.get("val_auc_le_0_5"))
        if val_auc is not None:
            metrics["val_auc_le_0_5"] = val_auc

        buckets = eval_res.get("buckets", {})
        for bname in ("overall", "le_0_25", "mid_0_25_to_0_5", "gt_0_5"):
            b_auc = _finite_float(buckets.get(bname, {}).get("auc_critic"))
            if b_auc is not None:
                metrics[f"val_auc_{bname}"] = b_auc
        h_auc = _finite_float(buckets.get("le_0_5", {}).get("auc_heuristic"))
        if h_auc is not None:
            metrics["val_heuristic_auc_le_0_5"] = h_auc

        adv = eval_res.get("advantage_separation", {})
        for src_k, dst_k in (
            ("mean_hit_kill", "val_adv_mean_hit_kill"),
            ("mean_whiff_death", "val_adv_mean_whiff_death"),
            ("mean_diff", "val_adv_diff"),
            ("cohens_d", "val_adv_cohens_d"),
            ("p_value", "val_adv_p_value"),
        ):
            fv = _finite_float(adv.get(src_k))
            if fv is not None:
                metrics[dst_k] = fv

        cal = eval_res.get("calibration", {})
        if isinstance(cal, dict):
            for src_k, dst_k in (
                ("v_prob_bias", "val_v_prob_bias"),
                ("ece_10bin", "val_ece_10bin"),
                ("brier_score", "val_brier_score"),
                ("v_team_ret_bias", "val_v_team_ret_bias"),
            ):
                fv = _finite_float(cal.get(src_k))
                if fv is not None:
                    metrics[dst_k] = fv

        metrics["lr"] = float(optimizer.param_groups[0]["lr"])
        metrics["mps_allocated_mb"] = float(mem_info.get("allocated_mb", 0.0))
        metrics["mps_driver_mb"] = float(mem_info.get("driver_mb", 0.0))
        return metrics

    def _run_eval_and_save(
        epoch_arg: int,
        cursor_arg: int,
        train_stats: dict[str, float],
    ) -> None:
        nonlocal last_metrics, last_eval_res, last_eval_step, no_improve_evals, early_stopped
        eval_res = evaluate_critic(
            critic,
            val_eval_rounds,
            config=eval_cfg,
            device=dev,
            batch_size=batch_size,
            n_bootstrap=eff_val_bootstrap,
            seed=eval_cfg.bootstrap.seed,
            gamma=float(config.iql.gamma),
            rewards_config=config.rewards,
        )
        val_ds_losses = (
            _compute_val_dataset_losses(
                critic, val_dataset, device=dev, batch_size=batch_size
            )
            if val_dataset is not None
            else {}
        )
        mem_info = device_memory_mb(dev)
        metrics = _build_eval_metrics(train_stats, eval_res, val_ds_losses, mem_info)
        prev_best = ckpt_mgr.best_metric
        ckpt_mgr.save(
            model=critic,
            optimizer=optimizer,
            scheduler=scheduler,
            global_step=global_step,
            epoch=epoch_arg,
            shard_cursor=cursor_arg,
            metrics=metrics,
            config=cfg_dict,
            extra=extra_payload,
        )
        if _is_better(ckpt_mgr.best_metric, prev_best):
            no_improve_evals = 0
        else:
            no_improve_evals += 1
        if patience > 0 and no_improve_evals >= patience:
            early_stopped = True
            logger.info(
                "[EarlyStop] step=%d no improvement in %s for %d consecutive evals (best=%s)",
                global_step,
                config.train.best_metric_name,
                no_improve_evals,
                ckpt_mgr.best_metric,
            )

        if best_checkpoint_out is not None and (ckpt_mgr.run_dir / "best.pt").exists():
            _atomic_copy(ckpt_mgr.run_dir / "best.pt", Path(best_checkpoint_out))

        last_metrics = metrics
        last_eval_res = eval_res
        last_eval_step = global_step

        adv = eval_res.get("advantage_separation", {})
        logger.info(
            "[Eval] step=%d epoch=%d val_auc_le_0_5=%s heur_le_0_5=%s adv_diff=%s d=%s p=%s v_prob_bias=%s driver_mb=%.1f",
            global_step,
            epoch_arg,
            metrics.get("val_auc_le_0_5"),
            metrics.get("val_heuristic_auc_le_0_5"),
            metrics.get("val_adv_diff"),
            metrics.get("val_adv_cohens_d"),
            adv.get("p_value"),
            metrics.get("val_v_prob_bias"),
            mem_info.get("driver_mb", 0.0),
        )
        clear_device_cache(dev)

    eval_every_epochs = max(1, int(config.train.eval_every_epochs))
    eval_every_steps = (
        int(config.train.eval_every_steps)
        if (config.train.eval_every_steps is not None and int(config.train.eval_every_steps) > 0)
        else None
    )
    log_mem_every = max(1, int(config.mps.log_memory_every_steps))
    grad_clip = float(config.iql.grad_clip_norm)

    cur_epoch = start_epoch
    cur_cursor = start_cursor
    running_stats: dict[str, float] = {}

    with PreemptionHandler() as preempt, ckpt_mgr:
        max_epoch = int(config.train.epochs)
        if max_steps is not None:
            # Allow cycling epochs if max_steps exceeds epochs * steps_per_epoch.
            needed_epochs = max(max_epoch, math.ceil(max_steps / steps_per_epoch) + 1)
        else:
            needed_epochs = max_epoch

        for epoch in range(start_epoch, needed_epochs):
            if early_stopped or (max_steps is not None and global_step >= max_steps):
                break
            cur_epoch = epoch

            perm_gen = torch.Generator(device="cpu").manual_seed(seed + epoch)
            perm = torch.randperm(n_train, generator=perm_gen, dtype=torch.int64)
            b_start = start_cursor if epoch == start_epoch else 0

            loss_acc = 0.0
            v_acc = 0.0
            v_team_acc = 0.0
            v_ego_acc = 0.0
            q_acc = 0.0
            ood_acc = 0.0
            vm_acc = 0.0
            vem_acc = 0.0
            qm_acc = 0.0
            am_acc = 0.0
            as_acc = 0.0
            n_acc = 0

            critic.train()
            for b_idx in range(b_start, steps_per_epoch):
                idx = perm[b_idx * batch_size : min(n_train, (b_idx + 1) * batch_size)]
                if idx.numel() == 0:
                    continue
                batch = _move_batch_to_device(train_dataset._gather_batch(idx), dev)

                optimizer.zero_grad(set_to_none=True)
                losses = iql_losses(critic, batch)
                loss = losses["loss"]
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"Non-finite IQL loss at step={global_step + 1}: {float(loss.item())}"
                    )
                loss.backward()
                if grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip)
                optimizer.step()
                scheduler.step()
                critic.update_target(config.iql.polyak_tau)

                global_step += 1
                next_epoch = epoch + 1 if (b_idx + 1) >= steps_per_epoch else epoch
                next_cursor = 0 if (b_idx + 1) >= steps_per_epoch else (b_idx + 1)
                cur_epoch = next_epoch
                cur_cursor = next_cursor

                loss_acc += float(loss.item())
                v_acc += float(losses["v_loss"].item())
                v_team_acc += float(losses["v_team_loss"].item())
                v_ego_acc += float(losses["v_ego_loss"].item())
                q_acc += float(losses["q_loss"].item())
                ood_acc += float(losses["ood_loss"].item())
                vm_acc += float(losses["v_mean"].item())
                vem_acc += float(losses["v_ego_mean"].item())
                qm_acc += float(losses["q_mean"].item())
                am_acc += float(losses["adv_mean"].item())
                as_acc += float(losses["adv_std"].item())
                n_acc += 1

                running_stats = {
                    "train_loss": loss_acc / n_acc,
                    "train_v_loss": v_acc / n_acc,
                    "train_v_team_loss": v_team_acc / n_acc,
                    "train_v_ego_loss": v_ego_acc / n_acc,
                    "train_q_loss": q_acc / n_acc,
                    "train_ood_loss": ood_acc / n_acc,
                    "train_v_mean": vm_acc / n_acc,
                    "train_v_ego_mean": vem_acc / n_acc,
                    "train_q_mean": qm_acc / n_acc,
                    "train_adv_mean": am_acc / n_acc,
                    "train_adv_std": as_acc / n_acc,
                }

                if global_step % log_mem_every == 0:
                    mem = device_memory_mb(dev)
                    logger.info(
                        "[Train] step=%d epoch=%d loss=%.4f (vt=%.4f ve=%.4f q=%.4f ood=%.4f) lr=%.2e alloc_mb=%.1f driver_mb=%.1f",
                        global_step,
                        epoch,
                        running_stats["train_loss"],
                        running_stats["train_v_team_loss"],
                        running_stats["train_v_ego_loss"],
                        running_stats["train_q_loss"],
                        running_stats["train_ood_loss"],
                        optimizer.param_groups[0]["lr"],
                        mem["allocated_mb"],
                        mem["driver_mb"],
                    )

                if on_step_end is not None:
                    on_step_end(global_step, epoch, b_idx)

                if preempt.should_stop:
                    mem = device_memory_mb(dev)
                    preempt_metrics = {
                        **running_stats,
                        "lr": float(optimizer.param_groups[0]["lr"]),
                        "mps_allocated_mb": float(mem["allocated_mb"]),
                        "mps_driver_mb": float(mem["driver_mb"]),
                    }
                    ckpt_mgr.save(
                        model=critic,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        global_step=global_step,
                        epoch=next_epoch,
                        shard_cursor=next_cursor,
                        metrics=preempt_metrics,
                        config=cfg_dict,
                        extra=extra_payload,
                    )
                    preempted = True
                    break

                if eval_every_steps is not None and (global_step % eval_every_steps == 0):
                    _run_eval_and_save(next_epoch, next_cursor, running_stats)
                    critic.train()
                elif ckpt_mgr.should_time_save():
                    mem = device_memory_mb(dev)
                    time_metrics = {
                        **running_stats,
                        "lr": float(optimizer.param_groups[0]["lr"]),
                        "mps_allocated_mb": float(mem["allocated_mb"]),
                        "mps_driver_mb": float(mem["driver_mb"]),
                    }
                    ckpt_mgr.save(
                        model=critic,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        global_step=global_step,
                        epoch=next_epoch,
                        shard_cursor=next_cursor,
                        metrics=time_metrics,
                        config=cfg_dict,
                        extra=extra_payload,
                    )

                if early_stopped or (max_steps is not None and global_step >= max_steps):
                    break

            if preempted or early_stopped:
                break

            if max_steps is None and (
                ((epoch + 1) % eval_every_epochs == 0) or ((epoch + 1) == needed_epochs)
            ):
                if last_eval_step != global_step:
                    _run_eval_and_save(epoch + 1, 0, running_stats)
                    if early_stopped:
                        break

        if not preempted and not early_stopped and last_eval_step != global_step and running_stats:
            _run_eval_and_save(cur_epoch, cur_cursor, running_stats)

        latest_pt = ckpt_mgr.run_dir / "latest.pt"
        best_pt = ckpt_mgr.run_dir / "best.pt"
        if not preempted and not best_pt.exists() and latest_pt.exists():
            _atomic_copy(latest_pt, best_pt)
        if best_checkpoint_out is not None and best_pt.exists():
            _atomic_copy(best_pt, Path(best_checkpoint_out))

    return {
        "global_step": global_step,
        "epoch": cur_epoch,
        "shard_cursor": cur_cursor,
        "best_metric": ckpt_mgr.best_metric,
        "best_checkpoint": str(
            Path(best_checkpoint_out)
            if (best_checkpoint_out is not None and Path(best_checkpoint_out).exists())
            else (run_dir / "best.pt")
        ),
        "run_best_checkpoint": str(run_dir / "best.pt"),
        "latest_checkpoint": str(run_dir / "latest.pt"),
        "norm_stats_path": str(run_dir / "norm_stats.json"),
        "metrics": last_metrics,
        "val_eval": last_eval_res,
        "preempted": preempted,
        "early_stopped": early_stopped,
        "device": str(dev),
    }


def train_critic(
    config: CriticTrainConfig,
    *,
    eval_config: EvalStage1Config | None = None,
    hub: CounterStrikeHub | None = None,
    map_name: str | None = None,
    max_train_matches: int | None = None,
    max_val_matches: int | None = None,
    prepare_only: bool = False,
    overwrite_cache: bool = False,
    resume: bool = False,
    resume_path: str | Path | None = None,
    device: torch.device | str | None = None,
    best_checkpoint_out: str | Path | None = None,
    val_bootstrap_samples: int | None = None,
    on_step_end: Callable[[int, int, int], None] | None = None,
) -> dict[str, Any]:
    _validate_critic_train_config(config)
    configure_mps_watermarks(config.mps.high_watermark_ratio, config.mps.low_watermark_ratio)

    active_hub = hub or CounterStrikeHub(
        repo_id=config.data.repo_id,
        release=config.data.release,
        cache_dir=config.data.cache_dir,
    )
    prepared = prepare_critic_data(
        config,
        hub=active_hub,
        map_name=map_name,
        max_train_matches=max_train_matches,
        max_val_matches=max_val_matches,
        overwrite=overwrite_cache,
        download_val_visibility=True,
    )
    if prepare_only:
        return {
            "prepared_only": True,
            "train_matches": len(prepared.train_cache_paths),
            "val_matches": len(prepared.val_cache_paths),
            "norm_stats_path": str(prepared.norm_stats_path),
            "train_stats": prepared.train_stats,
            "val_stats": prepared.val_stats,
        }

    f_dtype = torch.float16 if config.train.feature_dtype == "float16" else torch.float32
    train_dataset = ParquetTransitionDataset(
        prepared.train_cache_paths,
        norm_stats=prepared.norm_stats,
        mask_dead_players=True,
        feature_dtype=f_dtype,
        n_step=int(config.iql.n_step),
        gamma=float(config.iql.gamma),
    )
    val_dataset = ParquetTransitionDataset(
        prepared.val_cache_paths,
        norm_stats=prepared.norm_stats,
        mask_dead_players=True,
        feature_dtype=f_dtype,
        n_step=int(config.iql.n_step),
        gamma=float(config.iql.gamma),
    )

    from cs2rl.eval.offline_action import (
        EvalStage1Config as _EvalStage1Config,
    )
    from cs2rl.eval.offline_action import (
        load_eval_stage1_config,
    )

    eff_eval_cfg = eval_config or (
        load_eval_stage1_config("configs/eval_stage1.yaml")
        if Path("configs/eval_stage1.yaml").exists()
        else _EvalStage1Config()
    )
    _, val_eval_rounds = load_split_eval_rounds(
        active_hub,
        config.data.val_split,
        eval_config=eff_eval_cfg,
        norm_stats=prepared.norm_stats,
        rewards=config.rewards,
        map_name=map_name,
        max_matches=max_val_matches,
        allow_test=False,
    )

    result = train_critic_from_datasets(
        config,
        train_dataset=train_dataset,
        val_eval_rounds=val_eval_rounds,
        norm_stats=prepared.norm_stats,
        val_dataset=val_dataset,
        eval_config=eff_eval_cfg,
        device=device,
        resume=resume,
        resume_path=resume_path,
        best_checkpoint_out=best_checkpoint_out,
        val_bootstrap_samples=val_bootstrap_samples,
        on_step_end=on_step_end,
    )
    result["train_stats"] = prepared.train_stats
    result["val_stats"] = prepared.val_stats
    return result


__all__ = [
    "CriticDataConfig",
    "CriticMpsConfig",
    "CriticTrainConfig",
    "IQLHyperConfig",
    "LoadedCriticCheckpoint",
    "NormalizationConfig",
    "PreparedCriticData",
    "TrainLoopConfig",
    "load_critic_checkpoint",
    "load_critic_train_config",
    "load_split_eval_rounds",
    "prepare_critic_data",
    "train_critic",
    "train_critic_from_datasets",
]
