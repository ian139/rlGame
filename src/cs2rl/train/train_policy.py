"""Stage 2 visual-only action policy training, advantage precomputation, and AWR pipeline."""

from __future__ import annotations

import contextlib
import copy
import json
import logging
import math
import os
import random
import shutil
import signal
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, Sampler
from torch.utils.data._utils.collate import default_collate

from cs2rl.data.hub import CounterStrikeHub
from cs2rl.data.pack import PackedShardDataset, ShardGroupedSampler
from cs2rl.data.parquet_trajectory import (
    MatchTrajectory,
    ParquetTransitionDataset,
    RoundTrajectory,
    TrajectoryBuildConfig,
    build_match_trajectories,
    load_match_cache,
    prepare_stage1_cache,
    reward_config_from_dict,
    save_match_cache,
)
from cs2rl.models.action_space import ActionSpace
from cs2rl.models.policy import (
    VisualActionPolicy,
    VisualActionPolicyConfig,
    _resolve_backbone_spec,
    build_policy_from_config,
    compute_policy_losses,
    shift_prev_action,
)
from cs2rl.train.checkpoint import CheckpointManager, PreemptionHandler, ResumeState
from cs2rl.train.device import configure_mps_watermarks, device_memory_mb, pick_device
from cs2rl.train.train_critic import load_critic_checkpoint

logger = logging.getLogger(__name__)

VALID_POLICY_VARIANTS: tuple[str, ...] = ("a", "b1", "b2", "c")

ADVANTAGE_PARQUET_SCHEMA = pa.schema(
    [
        ("match_id", pa.string()),
        ("round_idx", pa.int32()),
        ("player_id", pa.int16()),
        ("tick", pa.int64()),
        ("advantage", pa.float32()),
    ]
)

_DEFAULT_POLICY_CONFIG: dict[str, Any] = {
    "data": {
        "repo_id": "ArnieRamesh/CounterStrike-Dataset",
        "release": "1k",
        "smoke_release": "recon",
        "cache_dir": ".cache/cs2",
        "shards_dir": "runs/stage2/shards",
        "source_fps": 32,
        "sample_hz": 16,
        "window_frames": 32,
        "stride_frames": 32,
        "crop_steps": None,
        "crop_mode": "event_jitter",
        "aim_horizon_steps": 1,
        "recompress_prob": 0.0,
        "width": 448,
        "height": 252,
        "ring_shards": 2,
        "cache_shards": 2,
        "mask_dead_frames": True,
        "filter_occluded_boxes": True,
        "splits": {"train": "train", "val": "val", "test": "test"},
    },
    "model": {
        "backbone": "dinov2_s",
        "pretrained": True,
        "img_height": 252,
        "img_width": 448,
        "spatial_pool_h": 18,
        "spatial_pool_w": 32,
        "d_model": 384,
        "n_layers": 4,
        "n_heads": 6,
        "mlp_ratio": 4.0,
        "dropout": 0.1,
        "prev_action_dropout": 0.0,
        "freeze_backbone": False,
        "use_aux_heads": True,
        "num_vital_targets": 9,
    },
    "action_space": {
        "pitch_bins": 65,
        "yaw_bins": 65,
        "max_pitch_deg": 30.0,
        "max_yaw_deg": 90.0,
        "mu_pitch": 40.0,
        "mu_yaw": 80.0,
        "num_buttons": 12,
        "num_weapon_classes": 44,
        "button_pos_weight_cap": 8.0,
        "weapon_noop_weight": 0.25,
    },
    "aux": {
        "enabled": True,
        "heatmap_source": "auto",
        "heatmap_weight": 1.0,
        "heatmap_pos_weight": 10.0,
        "enemy_los_weight": 0.5,
        "crosshair_enemy_weight": 0.5,
        "vital_weight": 0.25,
        "weapon_weight": 0.25,
    },
    "sampler": {
        "mode": "event_balanced",
        "ring_shards": 2,
        "shuffle": True,
        "seed": 42,
        "weights": {"combat_los": 0.40, "objective": 0.15, "navigation": 0.45},
    },
    "awr": {
        "enabled": False,
        "beta": 3.0,
        "max_sample_weight": 20.0,
        "bc_anchor_alpha": 0.0,
        "standardize_advantages": True,
        "use_batch_stats": False,
        "advantage_eps": 1.0e-6,
        "unmatched_weight": 1.0,
        "critic_checkpoint": "runs/stage1/best_critic.pt",
        "advantage_sidecar": None,
    },
    "train": {
        "variant": "b2",
        "seed": 42,
        "epochs": 10,
        "max_steps": None,
        "batch_size": 16,
        "grad_accum_steps": 2,
        "num_workers": 2,
        "lr": 1.0e-4,
        "backbone_lr_scale": 0.2,
        "weight_decay": 0.01,
        "grad_clip_norm": 1.0,
        "lr_schedule": "cosine",
        "warmup_steps": 500,
        "precision": "bf16",
        "augment": False,
        "outcome_weight_sidecar": None,
        "require_gpu_substr": None,
        "save_every_seconds": 900.0,
        "eval_every_steps": 2000,
        "keep_last": 4,
        "run_dir": "runs/stage2/action_bc",
        "mirror_dir": "/content/drive/MyDrive/cs2rl/stage2/runs",
        "best_metric_name": "val_loss",
        "best_mode": "min",
        "init_checkpoint": None,
    },
    "eval": {
        "split": "val",
        "map_name": None,
        "max_rounds": 8,
        "chunk_size": 16,
        "max_batch_views": 10,
        "button_threshold": 0.5,
    },
    "mps": {
        "high_watermark_ratio": 0.25,
        "low_watermark_ratio": 0.15,
        "dtype": "float32",
    },
}


@dataclass
class AdvantageSidecar:
    """In-memory index and global summary stats for precomputed Stage 1 advantages."""

    lookup: dict[tuple[str, int, int, int], float]
    mean: float
    std: float
    count: int
    min: float
    max: float
    path: Path
    stats_path: Path | None = None


@dataclass
class JoinedAdvantages:
    """Batch-aligned advantage tensor and match accounting from sidecar join."""

    advantages: torch.Tensor
    matched_mask: torch.Tensor
    matched_frames: int
    unmatched_frames: int
    total_valid_frames: int
    match_rate: float


def _deep_merge(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in updates.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def resolve_policy_config(
    cfg_or_path: dict[str, Any] | str | Path,
    *,
    variant: str | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load YAML/dict config, apply 4-step ablation variant rules, and apply explicit overrides."""
    if isinstance(cfg_or_path, (str, Path)):
        raw_loaded = yaml.safe_load(Path(cfg_or_path).read_text(encoding="utf-8")) or {}
        if not isinstance(raw_loaded, dict):
            raise ValueError(f"Expected YAML mapping in {cfg_or_path}, got {type(raw_loaded)!r}")
        raw_cfg = raw_loaded
    elif isinstance(cfg_or_path, dict):
        raw_cfg = cfg_or_path
    else:
        raise TypeError(f"Expected dict, str, or Path for cfg_or_path, got {type(cfg_or_path)!r}")

    cfg = _deep_merge(_DEFAULT_POLICY_CONFIG, raw_cfg)
    ov = dict(overrides or {})

    # Determine effective variant (`variant` arg > overrides['variant'] > train.variant).
    eff_variant_raw = variant
    if eff_variant_raw is None and ov.get("variant") is not None:
        eff_variant_raw = ov["variant"]
    if eff_variant_raw is None:
        eff_variant_raw = cfg["train"].get("variant", "b2")
    eff_variant = str(eff_variant_raw).strip().lower()
    if eff_variant not in VALID_POLICY_VARIANTS:
        raise ValueError(
            f"Unsupported policy ablation variant {eff_variant!r}; expected one of {VALID_POLICY_VARIANTS}."
        )

    # Apply ablation ladder presets before explicit overrides.
    cfg["train"]["variant"] = eff_variant
    if eff_variant == "a":
        cfg["sampler"]["mode"] = "uniform"
        cfg["model"]["use_aux_heads"] = False
        cfg["aux"]["enabled"] = False
        cfg["awr"]["enabled"] = False
    elif eff_variant == "b1":
        cfg["sampler"]["mode"] = "event_balanced"
        cfg["model"]["use_aux_heads"] = False
        cfg["aux"]["enabled"] = False
        cfg["awr"]["enabled"] = False
    elif eff_variant == "b2":
        cfg["sampler"]["mode"] = "event_balanced"
        cfg["model"]["use_aux_heads"] = True
        cfg["aux"]["enabled"] = True
        cfg["awr"]["enabled"] = False
    elif eff_variant == "c":
        cfg["sampler"]["mode"] = "event_balanced"
        cfg["awr"]["enabled"] = True
        if float(cfg["awr"].get("bc_anchor_alpha", 0.0)) <= 0.0:
            cfg["awr"]["bc_anchor_alpha"] = 0.1

    # Apply explicit nested overrides if provided.
    for section in ("data", "model", "action_space", "aux", "sampler", "awr", "train", "eval", "mps"):
        if isinstance(ov.get(section), dict):
            cfg[section] = _deep_merge(cfg[section], ov[section])

    # Track whether img_height / img_width were explicitly supplied in overrides.
    model_ov = ov.get("model") if isinstance(ov.get("model"), dict) else {}
    explicit_h = ov.get("img_height") is not None or model_ov.get("img_height") is not None
    explicit_w = ov.get("img_width") is not None or model_ov.get("img_width") is not None
    backbone_ov = ov.get("backbone") if ov.get("backbone") is not None else model_ov.get("backbone")

    # Apply flat overrides onto canonical sections.
    flat_map: dict[str, tuple[str, str]] = {
        "repo_id": ("data", "repo_id"),
        "release": ("data", "release"),
        "cache_dir": ("data", "cache_dir"),
        "shards_dir": ("data", "shards_dir"),
        "ring_shards": ("sampler", "ring_shards"),
        "cache_shards": ("data", "cache_shards"),
        "aim_horizon_steps": ("data", "aim_horizon_steps"),
        "recompress_prob": ("data", "recompress_prob"),
        "outcome_weight_sidecar": ("train", "outcome_weight_sidecar"),
        "backbone": ("model", "backbone"),
        "pretrained": ("model", "pretrained"),
        "img_height": ("model", "img_height"),
        "img_width": ("model", "img_width"),
        "spatial_pool_h": ("model", "spatial_pool_h"),
        "spatial_pool_w": ("model", "spatial_pool_w"),
        "d_model": ("model", "d_model"),
        "n_layers": ("model", "n_layers"),
        "n_heads": ("model", "n_heads"),
        "dropout": ("model", "dropout"),
        "freeze_backbone": ("model", "freeze_backbone"),
        "use_aux_heads": ("model", "use_aux_heads"),
        "aux_enabled": ("aux", "enabled"),
        "sampler_mode": ("sampler", "mode"),
        "awr_enabled": ("awr", "enabled"),
        "beta": ("awr", "beta"),
        "max_sample_weight": ("awr", "max_sample_weight"),
        "bc_anchor_alpha": ("awr", "bc_anchor_alpha"),
        "standardize_advantages": ("awr", "standardize_advantages"),
        "use_batch_stats": ("awr", "use_batch_stats"),
        "advantage_eps": ("awr", "advantage_eps"),
        "unmatched_weight": ("awr", "unmatched_weight"),
        "critic_checkpoint": ("awr", "critic_checkpoint"),
        "advantage_sidecar": ("awr", "advantage_sidecar"),
        "seed": ("train", "seed"),
        "epochs": ("train", "epochs"),
        "max_steps": ("train", "max_steps"),
        "batch_size": ("train", "batch_size"),
        "grad_accum_steps": ("train", "grad_accum_steps"),
        "num_workers": ("train", "num_workers"),
        "lr": ("train", "lr"),
        "backbone_lr_scale": ("train", "backbone_lr_scale"),
        "weight_decay": ("train", "weight_decay"),
        "grad_clip_norm": ("train", "grad_clip_norm"),
        "lr_schedule": ("train", "lr_schedule"),
        "warmup_steps": ("train", "warmup_steps"),
        "precision": ("train", "precision"),
        "require_gpu_substr": ("train", "require_gpu_substr"),
        "save_every_seconds": ("train", "save_every_seconds"),
        "eval_every_steps": ("train", "eval_every_steps"),
        "keep_last": ("train", "keep_last"),
        "run_dir": ("train", "run_dir"),
        "mirror_dir": ("train", "mirror_dir"),
        "best_metric_name": ("train", "best_metric_name"),
        "best_mode": ("train", "best_mode"),
        "init_checkpoint": ("train", "init_checkpoint"),
    }
    for flat_k, (sec, sub_k) in flat_map.items():
        if flat_k in ov and ov[flat_k] is not None:
            cfg[sec][sub_k] = ov[flat_k]

    # Auto-update image dimensions to match backbone's 32x18 grid if backbone was overridden
    # without explicit img_height / img_width.
    spec = _resolve_backbone_spec(str(cfg["model"]["backbone"]))
    if backbone_ov is not None:
        if not explicit_h:
            cfg["model"]["img_height"] = spec.default_height
            cfg["data"]["height"] = spec.default_height
        if not explicit_w:
            cfg["model"]["img_width"] = spec.default_width
            cfg["data"]["width"] = spec.default_width
    else:
        if cfg["model"].get("img_height") is None:
            cfg["model"]["img_height"] = spec.default_height
        if cfg["model"].get("img_width") is None:
            cfg["model"]["img_width"] = spec.default_width

    # Keep aux.enabled aligned with model.use_aux_heads if aux heads were disabled.
    if not bool(cfg["model"].get("use_aux_heads", True)):
        cfg["aux"]["enabled"] = False

    return cfg


def _resolve_mirror_dir(mirror_dir: str | Path | None) -> Path | None:
    if mirror_dir is None:
        return None
    raw = str(mirror_dir).strip()
    if not raw or raw.lower() == "none":
        return None
    if raw.startswith("/content/drive/") and not Path("/content/drive/MyDrive").is_dir():
        logger.warning(
            "Disabling mirror_dir=%s because /content/drive/MyDrive is not mounted locally.",
            raw,
        )
        return None
    return Path(raw)


def _resolve_train_device(device: torch.device | str | None) -> torch.device:
    if device is None:
        return pick_device(None)
    if isinstance(device, torch.device):
        dev = device
    else:
        raw = str(device).strip()
        if raw.lower() == "auto":
            return pick_device(None)
        dev = pick_device(raw)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested, but torch.cuda.is_available() is False.")
    if dev.type == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS device requested, but torch.backends.mps.is_available() is False.")
        configure_mps_watermarks()
    return dev


def _resolve_precision(
    precision: str | None, device: torch.device
) -> tuple[str, torch.dtype | None, bool]:
    prec = str(precision or "bf16").strip().lower()
    if prec not in ("fp32", "bf16", "fp16"):
        raise ValueError(f"Unsupported precision {precision!r}; expected 'fp32', 'bf16', or 'fp16'.")
    if device.type != "cuda":
        return ("fp32", None, False)
    if prec == "bf16":
        if torch.cuda.is_bf16_supported():
            return ("bf16", torch.bfloat16, False)
        return ("fp16", torch.float16, True)
    if prec == "fp16":
        return ("fp16", torch.float16, True)
    return ("fp32", None, False)


def _atomic_write_json(payload: dict[str, Any], target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.tmp.{os.getpid()}")
    try:
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return target


def _atomic_write_parquet(table: pa.Table, target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.tmp.{os.getpid()}")
    try:
        pq.write_table(table, tmp)
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return target


def _default_stats_path_for_sidecar(sidecar_path: Path) -> Path:
    return sidecar_path.with_suffix(".stats.json")


def _assert_no_fp64_in_mapping(mapping: dict[str, Any], *, context: str) -> None:
    for k, v in mapping.items():
        if isinstance(v, dict):
            _assert_no_fp64_in_mapping(v, context=f"{context}[{k!r}]")
        elif torch.is_tensor(v) and v.dtype == torch.float64:
            raise TypeError(f"Forbidden float64 tensor at {context}[{k!r}]")


def _iter_round_trajectories(
    *,
    trajectories: Sequence[RoundTrajectory | MatchTrajectory | str | Path] | None,
    shards_dir: str | Path | None,
    hub: CounterStrikeHub | None,
    repo_id: str,
    release: str,
    split: str,
    cache_dir: str | Path,
    traj_cache_dir: str | Path,
    map_name: str | None,
    max_matches: int | None,
    tick_stride: int,
    rewards_cfg: Any,
    overwrite_cache: bool,
) -> Iterator[RoundTrajectory]:
    if trajectories is not None:
        for item in trajectories:
            if isinstance(item, RoundTrajectory):
                yield item
            elif isinstance(item, MatchTrajectory):
                yield from item.rounds
            elif isinstance(item, (str, Path)):
                mt = load_match_cache(Path(item))
                yield from mt.rounds
            else:
                raise TypeError(
                    f"Unsupported trajectory source {type(item)!r}; expected RoundTrajectory, MatchTrajectory, str, or Path."
                )
        return

    traj_cfg = TrajectoryBuildConfig(
        tick_stride=int(tick_stride),
        require_10_players=True,
        include_visibility=False,
        cache_dtype="float32",
        rewards=rewards_cfg,
    )

    if shards_dir is not None:
        manifest_path = Path(shards_dir) / "manifest.parquet"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Shard manifest not found: {manifest_path}")
        manifest = pd.read_parquet(manifest_path)
        if "split" in manifest.columns and split:
            split_mask = manifest["split"].astype(str) == str(split)
            if split_mask.any():
                manifest = manifest[split_mask]
        if map_name is not None and "map_name" in manifest.columns:
            manifest = manifest[manifest["map_name"].astype(str) == str(map_name)]
        match_ids = sorted({str(m) for m in manifest["match_id"].tolist()})
        if max_matches is not None:
            match_ids = match_ids[: int(max_matches)]

        active_hub: CounterStrikeHub | None = hub
        out_dir = Path(traj_cache_dir) / release / split
        out_dir.mkdir(parents=True, exist_ok=True)
        action_space = ActionSpace()
        for mid in match_ids:
            cache_path = out_dir / f"{mid}.pt"
            if cache_path.exists() and not overwrite_cache:
                mt = load_match_cache(cache_path)
            else:
                if active_hub is None:
                    active_hub = CounterStrikeHub(
                        repo_id=repo_id,
                        release=release,
                        cache_dir=cache_dir,
                    )
                mt = build_match_trajectories(
                    active_hub,
                    mid,
                    split=split,
                    config=traj_cfg,
                    action_space=action_space,
                )
                save_match_cache(mt, cache_path, cache_dtype=traj_cfg.cache_dtype)
            yield from mt.rounds
        return

    active_hub = hub or CounterStrikeHub(
        repo_id=repo_id,
        release=release,
        cache_dir=cache_dir,
    )
    cache_paths = prepare_stage1_cache(
        active_hub,
        split=split,
        traj_cache_dir=traj_cache_dir,
        config=traj_cfg,
        map_name=map_name,
        max_matches=max_matches,
        overwrite=overwrite_cache,
    )
    for cache_path in cache_paths:
        mt = load_match_cache(cache_path)
        yield from mt.rounds


def precompute_advantages(
    critic_checkpoint: str | Path,
    output_path: str | Path,
    *,
    stats_path: str | Path | None = None,
    trajectories: Sequence[RoundTrajectory | MatchTrajectory | str | Path] | None = None,
    shards_dir: str | Path | None = None,
    hub: CounterStrikeHub | None = None,
    repo_id: str = "ArnieRamesh/CounterStrike-Dataset",
    release: str = "1k",
    split: str = "train",
    cache_dir: str | Path = ".cache/cs2",
    traj_cache_dir: str | Path = ".cache/cs2/stage1_traj",
    map_name: str | None = None,
    max_matches: int | None = None,
    batch_size: int = 2048,
    device: torch.device | str | None = None,
    fallback_norm_stats_path: str | Path | None = None,
    overwrite_cache: bool = False,
    mps_high: float = 0.25,
    mps_low: float = 0.15,
) -> dict[str, Any]:
    """Precompute frozen Stage 1 `SetIQLCritic` advantages into a `(match_id, round_idx, player_id, tick)` Parquet sidecar."""
    configure_mps_watermarks(mps_high, mps_low)
    dev = _resolve_train_device(device)
    loaded = load_critic_checkpoint(
        critic_checkpoint,
        device=dev,
        mps_high=mps_high,
        mps_low=mps_low,
        fallback_norm_stats_path=fallback_norm_stats_path,
    )
    critic = loaded.critic
    for param in critic.parameters():
        param.requires_grad_(False)
    critic.eval()

    data_cfg = loaded.train_config.get("data", {}) if isinstance(loaded.train_config, dict) else {}
    tick_stride = int(data_cfg.get("tick_stride", 4))
    rewards_raw = loaded.train_config.get("rewards", {}) if isinstance(loaded.train_config, dict) else {}
    rewards_cfg = reward_config_from_dict(dict(rewards_raw or {}))

    eff_batch = max(1, int(batch_size))
    out_parquet = Path(output_path)
    out_stats = Path(stats_path) if stats_path is not None else _default_stats_path_for_sidecar(out_parquet)

    rows_match_id: list[str] = []
    rows_round_idx: list[int] = []
    rows_player_id: list[int] = []
    rows_tick: list[int] = []
    rows_adv: list[float] = []

    nonfinite_dropped = 0
    invalid_pid_dropped = 0
    rounds_processed = 0

    for rt in _iter_round_trajectories(
        trajectories=trajectories,
        shards_dir=shards_dir,
        hub=hub,
        repo_id=repo_id,
        release=release,
        split=split,
        cache_dir=cache_dir,
        traj_cache_dir=traj_cache_dir,
        map_name=map_name,
        max_matches=max_matches,
        tick_stride=tick_stride,
        rewards_cfg=rewards_cfg,
        overwrite_cache=overwrite_cache,
    ):
        if len(rt.ticks) == 0:
            continue
        rounds_processed += 1
        ds = ParquetTransitionDataset(
            [rt],
            norm_stats=loaded.norm_stats,
            mask_dead_players=True,
            feature_dtype=torch.float32,
            n_step=int(loaded.critic_config.n_step),
            gamma=float(loaded.critic_config.gamma),
        )
        ego_indices = torch.nonzero(ds.trans_has_ego_action, as_tuple=False).reshape(-1)
        if len(ego_indices) == 0:
            continue

        rt_match_id = str(rt.match_id)
        rt_round_idx = int(rt.round_idx)

        for start in range(0, len(ego_indices), eff_batch):
            chunk = ego_indices[start : start + eff_batch]
            raw_batch = ds._gather_batch(chunk)
            _assert_no_fp64_in_mapping(raw_batch, context="precompute_advantages")
            own_team = raw_batch["own_team"].to(device=dev)
            own_mask = raw_batch["own_mask"].to(device=dev)
            opp_team = raw_batch["opp_team"].to(device=dev)
            opp_mask = raw_batch["opp_mask"].to(device=dev)
            global_state = raw_batch["global_state"].to(device=dev)
            ego_slot_idx = raw_batch["ego_slot_idx"].to(device=dev)
            ego_action = {
                k: v.to(device=dev) if torch.is_tensor(v) else v
                for k, v in raw_batch["ego_action"].items()
            }

            with torch.inference_mode():
                adv_t = critic.advantage(
                    own_team,
                    own_mask,
                    opp_team,
                    opp_mask,
                    global_state,
                    ego_slot_idx,
                    ego_action,
                    use_target=True,
                )
            adv_np = adv_t.detach().to(device="cpu", dtype=torch.float32).numpy().reshape(-1)
            chunk_list = chunk.tolist()

            for j, row_i in enumerate(chunk_list):
                adv_val = float(adv_np[j])
                if not math.isfinite(adv_val):
                    nonfinite_dropped += 1
                    continue
                step_id = int(ds.trans_step_idx[row_i])
                is_ct = bool(ds.trans_is_ct[row_i])
                slot = int(ds.trans_slot_idx[row_i])
                pid = int(rt.ct_player_ids[step_id, slot]) if is_ct else int(rt.t_player_ids[step_id, slot])
                if pid < 0:
                    invalid_pid_dropped += 1
                    continue
                if pid < -32768 or pid > 32767:
                    raise ValueError(f"player_id {pid} exceeds int16 range [-32768, 32767]")
                tick = int(rt.ticks[step_id])

                rows_match_id.append(rt_match_id)
                rows_round_idx.append(rt_round_idx)
                rows_player_id.append(pid)
                rows_tick.append(tick)
                rows_adv.append(adv_val)

    duplicates_dropped = 0
    if rows_adv:
        df = pd.DataFrame(
            {
                "match_id": pd.Series(rows_match_id, dtype="object"),
                "round_idx": np.asarray(rows_round_idx, dtype=np.int32),
                "player_id": np.asarray(rows_player_id, dtype=np.int16),
                "tick": np.asarray(rows_tick, dtype=np.int64),
                "advantage": np.asarray(rows_adv, dtype=np.float32),
            }
        )
        df = df.sort_values(
            ["match_id", "round_idx", "player_id", "tick"],
            kind="mergesort",
        )
        before_n = len(df)
        df = df.drop_duplicates(subset=["match_id", "round_idx", "player_id", "tick"], keep="first")
        duplicates_dropped = int(before_n - len(df))
        df = df.reset_index(drop=True)

        table = pa.table(
            {
                "match_id": pa.array(df["match_id"].astype(str).tolist(), type=pa.string()),
                "round_idx": pa.array(df["round_idx"].to_numpy(dtype=np.int32), type=pa.int32()),
                "player_id": pa.array(df["player_id"].to_numpy(dtype=np.int16), type=pa.int16()),
                "tick": pa.array(df["tick"].to_numpy(dtype=np.int64), type=pa.int64()),
                "advantage": pa.array(df["advantage"].to_numpy(dtype=np.float32), type=pa.float32()),
            },
            schema=ADVANTAGE_PARQUET_SCHEMA,
        )
        adv_arr = df["advantage"].to_numpy(dtype=np.float64)
        count = int(len(adv_arr))
        mean_val = float(np.mean(adv_arr))
        std_val = float(np.std(adv_arr))
        min_val = float(np.min(adv_arr))
        max_val = float(np.max(adv_arr))
    else:
        table = pa.table(
            {
                "match_id": pa.array([], type=pa.string()),
                "round_idx": pa.array([], type=pa.int32()),
                "player_id": pa.array([], type=pa.int16()),
                "tick": pa.array([], type=pa.int64()),
                "advantage": pa.array([], type=pa.float32()),
            },
            schema=ADVANTAGE_PARQUET_SCHEMA,
        )
        count = 0
        mean_val = 0.0
        std_val = 1.0
        min_val = 0.0
        max_val = 0.0

    _atomic_write_parquet(table, out_parquet)
    stats_payload: dict[str, Any] = {
        "mean": mean_val,
        "std": std_val,
        "count": count,
        "min": min_val,
        "max": max_val,
        "duplicates_dropped": duplicates_dropped,
        "nonfinite_dropped": nonfinite_dropped,
        "invalid_pid_dropped": invalid_pid_dropped,
        "rounds_processed": rounds_processed,
        "critic_checkpoint": str(Path(critic_checkpoint)),
        "n_step": int(loaded.critic_config.n_step),
        "gamma": float(loaded.critic_config.gamma),
    }
    _atomic_write_json(stats_payload, out_stats)

    logger.info(
        "Precomputed %d advantages (%d rounds) to %s (mean=%.4f std=%.4f min=%.4f max=%.4f dup=%d nonfinite=%d invalid_pid=%d)",
        count,
        rounds_processed,
        out_parquet,
        mean_val,
        std_val,
        min_val,
        max_val,
        duplicates_dropped,
        nonfinite_dropped,
        invalid_pid_dropped,
    )
    return {
        "output_path": str(out_parquet.resolve()),
        "stats_path": str(out_stats.resolve()),
        **stats_payload,
    }


def load_advantage_sidecar(
    path: str | Path,
    *,
    stats_path: str | Path | None = None,
) -> AdvantageSidecar:
    """Load precomputed `(match_id, round_idx, player_id, tick) -> advantage` Parquet sidecar and stats."""
    parquet_path = Path(path)
    if not parquet_path.exists():
        raise FileNotFoundError(f"Advantage sidecar Parquet not found: {parquet_path}")

    table = pq.read_table(
        parquet_path,
        columns=["match_id", "round_idx", "player_id", "tick", "advantage"],
    )
    match_ids = table["match_id"].to_pylist()
    round_idxs = table["round_idx"].to_numpy(zero_copy_only=False)
    player_ids = table["player_id"].to_numpy(zero_copy_only=False)
    ticks = table["tick"].to_numpy(zero_copy_only=False)
    advs = table["advantage"].to_numpy(zero_copy_only=False)

    lookup: dict[tuple[str, int, int, int], float] = {}
    for mid, r_idx, pid, tick, adv in zip(match_ids, round_idxs, player_ids, ticks, advs):
        f_adv = float(adv)
        if math.isfinite(f_adv):
            lookup[(str(mid), int(r_idx), int(pid), int(tick))] = f_adv

    resolved_stats_path: Path | None = None
    if stats_path is not None:
        sp = Path(stats_path)
        if not sp.exists():
            raise FileNotFoundError(f"Advantage stats JSON not found: {sp}")
        resolved_stats_path = sp
    else:
        for candidate in (
            _default_stats_path_for_sidecar(parquet_path),
            parquet_path.with_name(f"{parquet_path.stem}_stats.json"),
        ):
            if candidate.exists():
                resolved_stats_path = candidate
                break

    if resolved_stats_path is not None:
        stats = json.loads(resolved_stats_path.read_text(encoding="utf-8"))
        count = int(stats.get("count", len(lookup)))
        mean_val = float(stats.get("mean", 0.0)) if count > 0 else 0.0
        std_val = float(stats.get("std", 1.0)) if count > 0 else 1.0
        min_val = float(stats.get("min", 0.0)) if count > 0 else 0.0
        max_val = float(stats.get("max", 0.0)) if count > 0 else 0.0
    else:
        finite_advs = np.asarray(list(lookup.values()), dtype=np.float64)
        count = int(len(finite_advs))
        if count == 0:
            mean_val, std_val, min_val, max_val = 0.0, 1.0, 0.0, 0.0
        else:
            mean_val = float(np.mean(finite_advs))
            std_val = float(np.std(finite_advs))
            min_val = float(np.min(finite_advs))
            max_val = float(np.max(finite_advs))

    return AdvantageSidecar(
        lookup=lookup,
        mean=mean_val,
        std=std_val,
        count=count,
        min=min_val,
        max=max_val,
        path=parquet_path,
        stats_path=resolved_stats_path,
    )


def _to_int64_numpy(val: Any) -> np.ndarray:
    if torch.is_tensor(val):
        return val.detach().to(device="cpu", dtype=torch.int64).numpy()
    return np.asarray(val, dtype=np.int64)


def _normalize_batch_strings(val: Any, bsz: int, *, name: str) -> list[str]:
    if isinstance(val, str):
        return [val] * bsz
    if isinstance(val, Sequence):
        items = [str(x) for x in val]
        if len(items) == bsz:
            return items
        if len(items) == 1:
            return items * bsz
    raise ValueError(f"Expected {name} as str or sequence of length {bsz}, got {val!r}")


def _normalize_batch_ints(val: Any, bsz: int, *, name: str) -> list[int]:
    if isinstance(val, (int, np.integer)):
        return [int(val)] * bsz
    arr = _to_int64_numpy(val).reshape(-1)
    if len(arr) == bsz:
        return [int(x) for x in arr.tolist()]
    if len(arr) == 1:
        return [int(arr[0])] * bsz
    raise ValueError(f"Expected {name} of length {bsz}, got shape {arr.shape}")


def join_batch_advantages(
    batch: dict[str, Any],
    sidecar: AdvantageSidecar,
    *,
    valid_frames: torch.Tensor | None = None,
) -> JoinedAdvantages:
    """Join `(match_id, round_idx, player_id, tick)` advantages onto a batch, handling `(T,)`, `(V, T)`, `(B, T)`, `(B, V, T)` ticks."""
    vf_src = valid_frames if valid_frames is not None else batch.get("valid_frames")
    if vf_src is None:
        rgb_src = batch.get("rgb")
        if torch.is_tensor(rgb_src) and rgb_src.ndim in (5, 6):
            leading_shape = tuple(rgb_src.shape[:-3])
        else:
            raise ValueError("join_batch_advantages requires 'valid_frames' or 5D/6D 'rgb' in batch.")
        vf_tensor = torch.ones(leading_shape, dtype=torch.bool)
    else:
        vf_tensor = vf_src.detach().to(device="cpu", dtype=torch.bool)
        leading_shape = tuple(vf_tensor.shape)

    # Determine canonical (B, V, T) layout from leading_shape.
    match_raw = batch.get("match_id")
    if match_raw is None:
        raise KeyError("Batch missing required 'match_id' for advantage sidecar join.")
    round_raw = batch.get("round_idx")
    if round_raw is None:
        raise KeyError("Batch missing required 'round_idx' for advantage sidecar join.")
    ticks_raw = batch.get("ticks")
    if ticks_raw is None:
        raise KeyError("Batch missing required 'ticks' for advantage sidecar join.")
    pids_raw = batch.get("player_ids")
    if pids_raw is None:
        raise KeyError("Batch missing required 'player_ids' for advantage sidecar join.")

    if len(leading_shape) == 3:
        bsz, views, seq_len = leading_shape
        vf_bvt = vf_tensor
    elif len(leading_shape) == 2:
        # Either (B, T) with V=1 OR unbatched single-sample (V, T) with B=1.
        is_unbatched_vt = (
            isinstance(match_raw, str)
            and isinstance(round_raw, (int, np.integer))
            and leading_shape[0] > 1
        )
        if not is_unbatched_vt and torch.is_tensor(round_raw) and round_raw.ndim == 0 and isinstance(match_raw, str):
            pids_probe = _to_int64_numpy(pids_raw)
            if pids_probe.ndim == 1 and len(pids_probe) == leading_shape[0]:
                is_unbatched_vt = True
        if is_unbatched_vt:
            bsz = 1
            views, seq_len = leading_shape
            vf_bvt = vf_tensor.unsqueeze(0)
        else:
            bsz, seq_len = leading_shape
            views = 1
            vf_bvt = vf_tensor.unsqueeze(1)
    elif len(leading_shape) == 1:
        bsz, views, seq_len = 1, 1, leading_shape[0]
        vf_bvt = vf_tensor.view(1, 1, seq_len)
    else:
        raise ValueError(f"Unsupported leading_shape {leading_shape} for advantage sidecar join.")

    match_ids = _normalize_batch_strings(match_raw, bsz, name="match_id")
    round_idxs = _normalize_batch_ints(round_raw, bsz, name="round_idx")

    # Normalize ticks to (B, V, T).
    ticks_np = _to_int64_numpy(ticks_raw)
    if ticks_np.ndim == 1:
        if ticks_np.shape != (seq_len,):
            raise ValueError(f"1D ticks expected shape ({seq_len},), got {ticks_np.shape}")
        ticks_bvt = np.broadcast_to(ticks_np.reshape(1, 1, seq_len), (bsz, views, seq_len))
    elif ticks_np.ndim == 2:
        if ticks_np.shape == (bsz, seq_len):
            ticks_bvt = np.broadcast_to(ticks_np.reshape(bsz, 1, seq_len), (bsz, views, seq_len))
        elif ticks_np.shape == (views, seq_len):
            ticks_bvt = np.broadcast_to(ticks_np.reshape(1, views, seq_len), (bsz, views, seq_len))
        else:
            raise ValueError(
                f"2D ticks expected shape ({bsz}, {seq_len}) or ({views}, {seq_len}), got {ticks_np.shape}"
            )
    elif ticks_np.ndim == 3:
        if ticks_np.shape == (bsz, views, seq_len):
            ticks_bvt = ticks_np
        elif ticks_np.shape == (bsz, 1, seq_len) and views > 1:
            ticks_bvt = np.broadcast_to(ticks_np, (bsz, views, seq_len))
        elif ticks_np.shape == (1, views, seq_len) and bsz > 1:
            ticks_bvt = np.broadcast_to(ticks_np, (bsz, views, seq_len))
        else:
            raise ValueError(
                f"3D ticks expected shape {(bsz, views, seq_len)}, got {ticks_np.shape}"
            )
    else:
        raise ValueError(f"Unsupported ticks ndim={ticks_np.ndim}, shape={ticks_np.shape}")

    # Normalize player_ids to (B, V).
    pids_np = _to_int64_numpy(pids_raw)
    if pids_np.ndim == 0:
        pids_bv = np.full((bsz, views), int(pids_np), dtype=np.int64)
    elif pids_np.ndim == 1:
        if pids_np.shape[0] == views and (bsz == 1 or views != bsz):
            pids_bv = np.broadcast_to(pids_np.reshape(1, views), (bsz, views))
        elif pids_np.shape[0] == bsz and views == 1:
            pids_bv = pids_np.reshape(bsz, 1)
        elif pids_np.shape[0] == views:
            # Ambiguous when bsz == views > 1; prefer (V,) when ticks is not per-batch or standard Dataset item.
            pids_bv = np.broadcast_to(pids_np.reshape(1, views), (bsz, views))
        elif pids_np.shape[0] == 1:
            pids_bv = np.broadcast_to(pids_np.reshape(1, 1), (bsz, views))
        else:
            raise ValueError(
                f"1D player_ids expected length {views} or {bsz}, got shape {pids_np.shape}"
            )
    elif pids_np.ndim == 2:
        if pids_np.shape == (bsz, views):
            pids_bv = pids_np
        elif pids_np.shape == (bsz, 1) and views > 1:
            pids_bv = np.broadcast_to(pids_np, (bsz, views))
        elif pids_np.shape == (1, views) and bsz > 1:
            pids_bv = np.broadcast_to(pids_np, (bsz, views))
        else:
            raise ValueError(
                f"2D player_ids expected shape {(bsz, views)}, got {pids_np.shape}"
            )
    else:
        raise ValueError(f"Unsupported player_ids ndim={pids_np.ndim}, shape={pids_np.shape}")

    adv_out = np.zeros((bsz, views, seq_len), dtype=np.float32)
    matched_out = np.zeros((bsz, views, seq_len), dtype=np.bool_)
    vf_np = vf_bvt.numpy()
    lookup = sidecar.lookup

    matched_frames = 0
    unmatched_frames = 0

    for b in range(bsz):
        mid = match_ids[b]
        r_idx = round_idxs[b]
        for v in range(views):
            pid = int(pids_bv[b, v])
            for t in range(seq_len):
                if not vf_np[b, v, t]:
                    continue
                tick = int(ticks_bvt[b, v, t])
                val = lookup.get((mid, r_idx, pid, tick))
                if val is not None and math.isfinite(val):
                    adv_out[b, v, t] = float(val)
                    matched_out[b, v, t] = True
                    matched_frames += 1
                else:
                    unmatched_frames += 1

    total_valid = matched_frames + unmatched_frames
    match_rate = float(matched_frames / total_valid) if total_valid > 0 else 0.0

    adv_t = torch.from_numpy(adv_out).reshape(leading_shape)
    matched_t = torch.from_numpy(matched_out).reshape(leading_shape)
    return JoinedAdvantages(
        advantages=adv_t,
        matched_mask=matched_t,
        matched_frames=matched_frames,
        unmatched_frames=unmatched_frames,
        total_valid_frames=total_valid,
        match_rate=match_rate,
    )


def compute_awr_weights(
    advantages: torch.Tensor,
    matched_mask: torch.Tensor,
    *,
    valid_frames: torch.Tensor | None = None,
    sidecar_mean: float = 0.0,
    sidecar_std: float = 1.0,
    beta: float = 3.0,
    max_sample_weight: float = 20.0,
    standardize_advantages: bool = True,
    use_batch_stats: bool = False,
    advantage_eps: float = 1.0e-6,
    unmatched_weight: float = 1.0,
) -> torch.Tensor:
    """Compute overflow-safe AWR weights `exp(standardize(A) / beta)` with `unmatched_weight` fallback."""
    eff_beta = float(beta)
    eff_max = float(max_sample_weight)
    eff_eps = float(advantage_eps)
    eff_unmatched = float(unmatched_weight)
    if eff_beta <= 0.0 or not math.isfinite(eff_beta):
        raise ValueError(f"beta must be positive and finite, got {beta!r}")
    if eff_max <= 0.0 or not math.isfinite(eff_max):
        raise ValueError(f"max_sample_weight must be positive and finite, got {max_sample_weight!r}")
    if eff_eps <= 0.0 or not math.isfinite(eff_eps):
        raise ValueError(f"advantage_eps must be positive and finite, got {advantage_eps!r}")

    adv = advantages.to(dtype=torch.float32)
    matched = matched_mask.to(device=adv.device, dtype=torch.bool)
    if valid_frames is not None:
        matched = matched & valid_frames.to(device=adv.device, dtype=torch.bool)

    if standardize_advantages:
        if use_batch_stats:
            if bool(matched.any().item()):
                matched_vals = adv[matched]
                mean_val = float(matched_vals.mean().item())
                std_val = float(matched_vals.std(unbiased=False).item())
            else:
                mean_val = 0.0
                std_val = 1.0
        else:
            mean_val = float(sidecar_mean)
            std_val = float(sidecar_std)
        denom = max(std_val, eff_eps)
        norm_adv = (adv - mean_val) / denom
    else:
        norm_adv = adv

    max_exp = math.log(eff_max)
    exponent = (norm_adv / eff_beta).clamp(max=max_exp)
    w_matched = torch.exp(exponent).clamp(min=0.0, max=eff_max)
    fallback = torch.full_like(w_matched, eff_unmatched)
    return torch.where(matched, w_matched, fallback)


def policy_collate_fn(samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Collate policy samples while stripping privileged `states` before batch construction."""
    if not samples:
        raise ValueError("Cannot collate an empty batch.")
    cleaned = [{k: v for k, v in sample.items() if k != "states"} for sample in samples]
    common_keys = [
        k for k in cleaned[0].keys() if all(k in item for item in cleaned[1:])
    ]
    batch: dict[str, Any] = {}
    for key in common_keys:
        vals = [item[key] for item in cleaned]
        if isinstance(vals[0], dict):
            sub_keys = [sk for sk in vals[0].keys() if all(sk in d for d in vals[1:])]
            batch[key] = {
                sk: default_collate([d[sk] for d in vals])
                for sk in sub_keys
            }
        else:
            batch[key] = default_collate(vals)
    return batch


class _EpochBatchSampler(Sampler[list[int]]):
    """Wrap an index `Sampler[int]` into deterministic fixed-size index batches."""

    def __init__(
        self,
        base_sampler: Sampler[int],
        batch_size: int,
        *,
        drop_last: bool = False,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        self.base_sampler = base_sampler
        self.batch_size = int(batch_size)
        self.drop_last = bool(drop_last)

    def set_epoch(self, epoch: int) -> None:
        if hasattr(self.base_sampler, "set_epoch"):
            self.base_sampler.set_epoch(int(epoch))

    def __len__(self) -> int:
        n = len(self.base_sampler)
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[list[int]]:
        batch: list[int] = []
        for idx in self.base_sampler:
            batch.append(int(idx))
            if len(batch) == self.batch_size:
                yield batch
                batch = []
        if batch and not self.drop_last:
            yield batch


class _ResumeSkipBatchSampler(Sampler[list[int]]):
    """Skip the first `skip_batches` batches of an epoch batch sampler on resume."""

    def __init__(self, batch_sampler: Sampler[list[int]], skip_batches: int) -> None:
        self.batch_sampler = batch_sampler
        self.skip_batches = max(0, int(skip_batches))

    def __len__(self) -> int:
        return max(0, len(self.batch_sampler) - self.skip_batches)

    def __iter__(self) -> Iterator[list[int]]:
        it = iter(self.batch_sampler)
        for _ in range(self.skip_batches):
            try:
                next(it)
            except StopIteration:
                return
        yield from it


def _worker_init_ignore_signals(_worker_id: int) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)


def _shutdown_dataloader_iter(loader_iter: Iterator[Any] | None) -> None:
    if loader_iter is not None:
        shutdown = getattr(loader_iter, "_shutdown_workers", None)
        if callable(shutdown):
            try:
                shutdown()
            except Exception:
                pass


def _build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    lr_schedule: str,
    warmup_steps: int,
    total_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup = max(0, int(warmup_steps))
    tot = max(1, int(total_steps))
    sched_mode = str(lr_schedule or "cosine").strip().lower()
    if sched_mode not in ("cosine", "constant"):
        raise ValueError(f"Unsupported lr_schedule {lr_schedule!r}; expected 'cosine' or 'constant'.")

    def _lr_lambda(step: int) -> float:
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        if sched_mode == "constant":
            return 1.0
        denom = max(1, tot - warmup)
        progress = min(1.0, max(0.0, float(step - warmup) / float(denom)))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


def _compute_grad_norm(parameters: Sequence[torch.nn.Parameter]) -> float:
    sq_sum = 0.0
    for p in parameters:
        if p.grad is not None:
            p_norm = float(p.grad.detach().float().norm(2).item())
            sq_sum += p_norm * p_norm
    return math.sqrt(sq_sum)


def _prepare_policy_batch(
    raw_batch: dict[str, Any],
    device: torch.device,
    *,
    use_aux: bool,
    non_blocking: bool = False,
) -> dict[str, Any]:
    """Move ONLY allowed policy inputs and training supervision targets to `device`, dropping `states`."""
    if "rgb" not in raw_batch:
        raise KeyError("Policy batch missing required 'rgb' tensor.")
    if "actions" not in raw_batch or not isinstance(raw_batch["actions"], dict):
        raise KeyError("Policy batch missing required 'actions' dict.")

    rgb_t = raw_batch["rgb"]
    if not torch.is_tensor(rgb_t):
        raise TypeError(f"Expected tensor for batch['rgb'], got {type(rgb_t)!r}")
    if rgb_t.dtype == torch.float64:
        raise TypeError("Forbidden float64 tensor in batch['rgb']")

    leading_shape = tuple(rgb_t.shape[:-3])
    if "valid_frames" in raw_batch and raw_batch["valid_frames"] is not None:
        vf_src = raw_batch["valid_frames"]
        if vf_src.dtype == torch.float64:
            raise TypeError("Forbidden float64 tensor in batch['valid_frames']")
        valid_frames = vf_src.to(device=device, dtype=torch.bool, non_blocking=non_blocking)
    else:
        valid_frames = torch.ones(leading_shape, device=device, dtype=torch.bool)

    actions: dict[str, torch.Tensor] = {}
    for k, v in raw_batch["actions"].items():
        if torch.is_tensor(v):
            if v.dtype == torch.float64:
                raise TypeError(f"Forbidden float64 tensor in batch['actions'][{k!r}]")
            actions[k] = v.to(device=device, non_blocking=non_blocking)

    prepared: dict[str, Any] = {
        "rgb": rgb_t.to(device=device, non_blocking=non_blocking),
        "valid_frames": valid_frames,
        "actions": actions,
    }

    if use_aux:
        if "enemy_mask" in raw_batch and raw_batch["enemy_mask"] is not None:
            em = raw_batch["enemy_mask"]
            if em.dtype == torch.float64:
                raise TypeError("Forbidden float64 tensor in batch['enemy_mask']")
            prepared["enemy_mask"] = em.to(device=device, non_blocking=non_blocking)
        vis_raw = raw_batch.get("visibility")
        if isinstance(vis_raw, dict):
            vis_dev: dict[str, torch.Tensor] = {}
            for vk, vv in vis_raw.items():
                if torch.is_tensor(vv):
                    if vv.dtype == torch.float64:
                        raise TypeError(f"Forbidden float64 tensor in batch['visibility'][{vk!r}]")
                    vis_dev[vk] = vv.to(device=device, non_blocking=non_blocking)
            if vis_dev:
                prepared["visibility"] = vis_dev
        for extra_k in ("vitals", "vitals_valid", "active_weapon_class"):
            if extra_k in raw_batch and raw_batch[extra_k] is not None:
                ev = raw_batch[extra_k]
                if torch.is_tensor(ev):
                    if ev.dtype == torch.float64:
                        raise TypeError(f"Forbidden float64 tensor in batch[{extra_k!r}]")
                    prepared[extra_k] = ev.to(device=device, non_blocking=non_blocking)

    return prepared


def _apply_policy_augment(
    batch: dict[str, Any],
    *,
    max_crop_frac: float = 0.04,
    brightness_jitter: float = 0.12,
    contrast_jitter: float = 0.12,
    gamma_range: tuple[float, float] = (0.85, 1.15),
    noise_std: float = 0.015,
) -> dict[str, Any]:
    """Apply consistent per-window visual augmentation (crop/shift, color/gamma, noise) on GPU.

    Updates `visibility['boxes']` to stay geometrically aligned with the crop/shift.
    """
    rgb = batch["rgb"]
    orig_shape = rgb.shape
    c, h, w = orig_shape[-3], orig_shape[-2], orig_shape[-1]
    if rgb.ndim == 5:
        bsz, seq_len = orig_shape[0], orig_shape[1]
        n_win = bsz
    elif rgb.ndim == 6:
        bsz, views, seq_len = orig_shape[0], orig_shape[1], orig_shape[2]
        n_win = bsz * views
    else:
        return batch

    dev = rgb.device
    x = (rgb.to(dtype=torch.float32) / 255.0) if not rgb.is_floating_point() else rgb.to(dtype=torch.float32)
    x = x.reshape(n_win, seq_len, c, h, w)

    # 1. Small random crop/shift (same crop across all T frames of each window) with matching box update.
    if max_crop_frac > 0.0:
        vis = batch.get("visibility")
        has_boxes = isinstance(vis, dict) and "boxes" in vis and vis["boxes"] is not None
        boxes = vis["boxes"].reshape(n_win, seq_len, -1, 4).clone() if has_boxes else None
        out_frames = torch.empty_like(x)
        for i in range(n_win):
            scale = 1.0 - float(torch.empty((), device=dev).uniform_(0.0, max_crop_frac).item())
            ch = max(2, int(round(h * scale)))
            cw = max(2, int(round(w * scale)))
            y0 = int(torch.randint(0, max(1, h - ch + 1), (1,), device=dev).item())
            x0 = int(torch.randint(0, max(1, w - cw + 1), (1,), device=dev).item())
            cropped = x[i, :, :, y0 : y0 + ch, x0 : x0 + cw]
            out_frames[i] = torch.nn.functional.interpolate(
                cropped, size=(h, w), mode="bilinear", align_corners=False
            )
            if boxes is not None:
                fx0 = float(x0) / float(w)
                fy0 = float(y0) / float(h)
                fw = float(cw) / float(w)
                fh = float(ch) / float(h)
                b = boxes[i]
                b[..., 0] = ((b[..., 0] - fx0) / fw).clamp(0.0, 1.0)
                b[..., 2] = ((b[..., 2] - fx0) / fw).clamp(0.0, 1.0)
                b[..., 1] = ((b[..., 1] - fy0) / fh).clamp(0.0, 1.0)
                b[..., 3] = ((b[..., 3] - fy0) / fh).clamp(0.0, 1.0)
                boxes[i] = b
        x = out_frames
        if boxes is not None and isinstance(vis, dict):
            vis_copy = dict(vis)
            vis_copy["boxes"] = boxes.reshape(vis["boxes"].shape)
            batch["visibility"] = vis_copy

    # 2. Per-window gamma + contrast + brightness jitter.
    gamma = torch.empty((n_win, 1, 1, 1, 1), device=dev).uniform_(gamma_range[0], gamma_range[1])
    contrast = torch.empty((n_win, 1, 1, 1, 1), device=dev).uniform_(
        1.0 - contrast_jitter, 1.0 + contrast_jitter
    )
    brightness = torch.empty((n_win, 1, 1, 1, 1), device=dev).uniform_(
        -brightness_jitter, brightness_jitter
    )
    x = x.clamp(0.0, 1.0).pow(gamma)
    mean = x.mean(dim=(-3, -2, -1), keepdim=True)
    x = (x - mean) * contrast + mean + brightness

    # 3. Mild sensor / compression noise.
    if noise_std > 0.0:
        x = x + torch.randn_like(x) * float(noise_std)

    batch["rgb"] = x.clamp(0.0, 1.0).reshape(orig_shape)
    return batch


def _build_policy_optimizer(
    policy: VisualActionPolicy,
    *,
    lr: float,
    backbone_lr_scale: float,
    weight_decay: float,
) -> torch.optim.AdamW:
    backbone_params = [p for p in policy.backbone.parameters() if p.requires_grad]
    backbone_ids = {id(p) for p in backbone_params}
    non_backbone_params = [
        p for p in policy.parameters() if p.requires_grad and id(p) not in backbone_ids
    ]

    param_groups: list[dict[str, Any]] = []
    if backbone_params:
        param_groups.append(
            {"params": backbone_params, "lr": float(lr) * float(backbone_lr_scale)}
        )
    if non_backbone_params:
        param_groups.append({"params": non_backbone_params, "lr": float(lr)})
    if not param_groups:
        raise ValueError("VisualActionPolicy has zero trainable parameters.")

    return torch.optim.AdamW(param_groups, lr=float(lr), weight_decay=float(weight_decay))


def _load_init_weights(policy: VisualActionPolicy, init_path: Path) -> None:
    payload = torch.load(init_path, map_location="cpu", weights_only=False)
    state_dict = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    if not isinstance(state_dict, dict):
        raise ValueError(f"Invalid init checkpoint format at {init_path}")
    missing, unexpected = policy.load_state_dict(state_dict, strict=False)
    non_aux_missing = [k for k in missing if not k.startswith("aux_")]
    if unexpected or non_aux_missing:
        raise RuntimeError(
            f"Incompatible init checkpoint {init_path}: missing={non_aux_missing}, unexpected={unexpected}"
        )
    if missing:
        logger.info(
            "Warm-started policy from %s with fresh auxiliary heads (%d aux keys initialized).",
            init_path,
            len(missing),
        )
    else:
        logger.info("Warm-started policy weights from %s (fresh global_step=0).", init_path)


@torch.no_grad()
def evaluate_policy_validation(
    policy: VisualActionPolicy,
    val_loader: DataLoader,
    device: torch.device,
    action_space: ActionSpace,
    *,
    use_aux: bool,
    aux_cfg: dict[str, Any],
    button_pos_weight_cap: float,
    weapon_noop_weight: float,
    amp_dtype: torch.dtype | None = None,
    max_batches: int | None = None,
) -> dict[str, float]:
    """Evaluate policy on validation batches without advantage reweighting (`awr_weights=None`)."""
    was_training = policy.training
    policy.eval()
    totals: dict[str, float] = {}
    count = 0
    non_blocking = device.type == "cuda"
    use_amp = amp_dtype is not None and device.type == "cuda"
    val_iter: Iterator[Any] | None = None
    try:
        val_iter = iter(val_loader)
        for batch_idx, raw_batch in enumerate(val_iter):
            if max_batches is not None and batch_idx >= max_batches:
                break
            batch = _prepare_policy_batch(raw_batch, device, use_aux=use_aux, non_blocking=non_blocking)
            prev_action = shift_prev_action(batch["actions"], batch["valid_frames"])
            ctx = (
                torch.amp.autocast("cuda", dtype=amp_dtype)
                if use_amp
                else contextlib.nullcontext()
            )
            with ctx:
                outputs = policy(
                    batch["rgb"],
                    prev_action,
                    valid_frames=batch["valid_frames"],
                    return_aux=use_aux,
                )
            loss_dict = compute_policy_losses(
                outputs,
                batch,
                action_space,
                button_pos_weight_cap=button_pos_weight_cap,
                weapon_noop_weight=weapon_noop_weight,
                awr_weights=None,
                aux_weights=aux_cfg if use_aux else {"enabled": False},
            )
            if not torch.isfinite(loss_dict["loss"]):
                raise FloatingPointError(f"Non-finite validation loss at batch {batch_idx}.")
            for k, v in loss_dict.items():
                val_key = f"val_{k}"
                totals[val_key] = totals.get(val_key, 0.0) + float(v.item())
            count += 1
    finally:
        _shutdown_dataloader_iter(val_iter)
        policy.train(was_training)

    if count == 0:
        raise ValueError("Validation loader yielded zero batches.")
    return {k: v / float(count) for k, v in totals.items()}


def _build_train_sampler(
    dataset: Dataset,
    cfg: dict[str, Any],
    *,
    seed: int,
    rank: int = 0,
    world_size: int = 1,
) -> Sampler[int]:
    sampler_cfg = cfg.get("sampler", {})
    mode = str(sampler_cfg.get("mode", "event_balanced")).strip().lower()
    if mode not in ("uniform", "event_balanced"):
        raise ValueError(f"Unsupported sampler.mode {mode!r}; expected 'uniform' or 'event_balanced'.")

    ring_shards = int(sampler_cfg.get("ring_shards", cfg.get("data", {}).get("ring_shards", 2)))
    shuffle = bool(sampler_cfg.get("shuffle", True))
    sampler_seed = int(sampler_cfg.get("seed", seed))

    if hasattr(dataset, "manifest") and isinstance(dataset.manifest, pd.DataFrame):
        manifest = dataset.manifest
        if mode == "event_balanced":
            weights_cfg = sampler_cfg.get("weights", (0.40, 0.15, 0.45))
            return ShardGroupedSampler(
                manifest,
                shuffle=shuffle,
                seed=sampler_seed,
                ring_shards=ring_shards,
                balanced=True,
                weights=weights_cfg,
                rank=rank,
                world_size=world_size,
            )
        return ShardGroupedSampler(
            manifest,
            shuffle=shuffle,
            seed=sampler_seed,
            ring_shards=ring_shards,
            balanced=False,
            rank=rank,
            world_size=world_size,
        )

    # Generic fallback for synthetic custom Datasets without `.manifest`.
    return _DeterministicIndexSampler(len(dataset), shuffle=shuffle, seed=sampler_seed)


class _DeterministicIndexSampler(Sampler[int]):
    def __init__(self, length: int, *, shuffle: bool = True, seed: int = 0) -> None:
        self.length = int(length)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.length

    def __iter__(self) -> Iterator[int]:
        if not self.shuffle:
            yield from range(self.length)
            return
        rng = np.random.default_rng(self.seed + self.epoch)
        for idx in rng.permutation(self.length):
            yield int(idx)


def train_policy_from_datasets(
    cfg: dict[str, Any],
    *,
    train_dataset: Dataset,
    val_dataset: Dataset | None = None,
    adv_sidecar: AdvantageSidecar | None = None,
    device: torch.device | str | None = None,
    resume: str | bool | Path | None = None,
    init_checkpoint: str | Path | None = None,
    init_checkpoint_explicit: bool = False,
    on_step_end: Callable[[int, int, int], None] | None = None,
) -> dict[str, Any]:
    """Train `VisualActionPolicy` across variants `a`, `b1`, `b2`, `c` with `CheckpointManager` & `PreemptionHandler`."""
    if len(train_dataset) == 0:
        raise ValueError("train_dataset is empty.")

    mps_cfg = cfg.get("mps", {})
    configure_mps_watermarks(
        float(mps_cfg.get("high_watermark_ratio", 0.25)),
        float(mps_cfg.get("low_watermark_ratio", 0.15)),
    )
    dev = _resolve_train_device(device)

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_distributed = world_size > 1 and dev.type == "cuda"
    is_main = rank == 0
    ddp_inited_here = False
    if is_distributed:
        torch.cuda.set_device(local_rank)
        dev = torch.device("cuda", local_rank)
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl")
            ddp_inited_here = True

    train_cfg = cfg["train"]
    model_cfg_raw = cfg["model"]
    as_cfg_raw = cfg.get("action_space", {})
    aux_cfg = dict(cfg.get("aux", {}))
    awr_cfg = dict(cfg.get("awr", {}))

    if dev.type == "cuda" and torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(dev)
        gpu_vram_gb = torch.cuda.get_device_properties(dev).total_memory / (1024.0**3)
        req_substr = train_cfg.get("require_gpu_substr")
        if req_substr is not None and str(req_substr).strip():
            allowed = [s.strip().lower() for s in str(req_substr).split(",") if s.strip()]
            if allowed and not any(tok in gpu_name.lower() for tok in allowed):
                raise RuntimeError(
                    f"GPU card class mismatch: landed on {gpu_name!r}, required one of {allowed}."
                )
    else:
        gpu_name = str(dev)
        gpu_vram_gb = 0.0

    variant = str(train_cfg.get("variant", "b2")).strip().lower()
    if variant not in VALID_POLICY_VARIANTS:
        raise ValueError(f"Unsupported variant {variant!r}; expected one of {VALID_POLICY_VARIANTS}.")

    seed = int(train_cfg.get("seed", 42))
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed + rank)

    eff_precision, amp_dtype, use_scaler = _resolve_precision(train_cfg.get("precision", "bf16"), dev)
    scaler = torch.amp.GradScaler("cuda") if use_scaler else None

    raw_policy, policy_cfg = build_policy_from_config(cfg)
    raw_policy = raw_policy.to(device=dev, dtype=torch.float32)
    policy: torch.nn.Module = raw_policy
    action_space = ActionSpace(policy_cfg.action_space)
    button_pos_weight_cap = float(as_cfg_raw.get("button_pos_weight_cap", 8.0))
    weapon_noop_weight = float(as_cfg_raw.get("weapon_noop_weight", 0.25))

    use_aux = bool(policy_cfg.use_aux_heads) and bool(aux_cfg.get("enabled", True))
    use_awr = bool(awr_cfg.get("enabled", False))
    if use_awr and adv_sidecar is None:
        sidecar_path = awr_cfg.get("advantage_sidecar")
        if sidecar_path:
            adv_sidecar = load_advantage_sidecar(sidecar_path)
        else:
            raise ValueError(
                "AWR is enabled (variant 'c'), but neither adv_sidecar nor awr.advantage_sidecar was provided."
            )

    ow_lookup: dict[tuple[str, int, int, int], float] | None = None
    ow_path_raw = train_cfg.get("outcome_weight_sidecar")
    if ow_path_raw is not None and str(ow_path_raw).strip():
        ow_path = Path(str(ow_path_raw))
        if not ow_path.exists():
            raise FileNotFoundError(f"Outcome weight sidecar not found: {ow_path}")
        ow_tbl = pq.read_table(ow_path, columns=["match_id", "round_idx", "player_id", "tick", "weight"])
        ow_lookup = {
            (str(m), int(r), int(p), int(t)): float(w)
            for m, r, p, t, w in zip(
                ow_tbl["match_id"].to_pylist(),
                ow_tbl["round_idx"].to_pylist(),
                ow_tbl["player_id"].to_pylist(),
                ow_tbl["tick"].to_pylist(),
                ow_tbl["weight"].to_pylist(),
            )
        }
        logger.info("Loaded outcome weight sidecar %s (%d rows).", ow_path, len(ow_lookup))

    optimizer = _build_policy_optimizer(
        raw_policy,
        lr=float(train_cfg.get("lr", 1e-4)),
        backbone_lr_scale=float(train_cfg.get("backbone_lr_scale", 0.2)),
        weight_decay=float(train_cfg.get("weight_decay", 0.01)),
    )

    batch_size = max(1, int(train_cfg.get("batch_size", 16)))
    grad_accum_steps = max(1, int(train_cfg.get("grad_accum_steps", 1)))
    num_workers = max(0, int(train_cfg.get("num_workers", 0)))
    pin_memory = dev.type == "cuda"
    non_blocking = dev.type == "cuda"
    use_amp = amp_dtype is not None and dev.type == "cuda"

    if is_main:
        eff_batch = batch_size * grad_accum_steps * world_size
        logger.info(
            "[STARTUP] gpu=%s vram=%.1fGB precision=%s amp_dtype=%s scaler=%s world_size=%d "
            "bs=%d ga=%d eff_batch=%d num_workers=%d",
            gpu_name,
            gpu_vram_gb,
            eff_precision,
            str(amp_dtype),
            bool(use_scaler),
            world_size,
            batch_size,
            grad_accum_steps,
            eff_batch,
            num_workers,
        )

    base_sampler = _build_train_sampler(train_dataset, cfg, seed=seed, rank=rank, world_size=world_size)
    batch_sampler = _EpochBatchSampler(base_sampler, batch_size=batch_size, drop_last=is_distributed)
    batches_per_epoch = len(batch_sampler)
    steps_per_epoch = max(1, math.ceil(batches_per_epoch / grad_accum_steps))

    explicit_max_steps = train_cfg.get("max_steps")
    max_steps = int(explicit_max_steps) if explicit_max_steps is not None else None
    num_epochs = max(1, int(train_cfg.get("epochs", 10)))
    total_steps = max_steps if max_steps is not None else (num_epochs * steps_per_epoch)

    scheduler = _build_lr_scheduler(
        optimizer,
        lr_schedule=str(train_cfg.get("lr_schedule", "cosine")),
        warmup_steps=int(train_cfg.get("warmup_steps", 500)),
        total_steps=total_steps,
    )

    val_loader: DataLoader | None = None
    if val_dataset is not None and len(val_dataset) > 0:
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=policy_collate_fn,
            worker_init_fn=_worker_init_ignore_signals if num_workers > 0 else None,
        )

    run_dir = Path(train_cfg.get("run_dir", "runs/stage2/action_bc"))
    mirror_dir = _resolve_mirror_dir(train_cfg.get("mirror_dir"))
    best_metric_name = train_cfg.get("best_metric_name", "val_loss")
    best_mode = str(train_cfg.get("best_mode", "min"))
    save_every_seconds = float(train_cfg.get("save_every_seconds", 900.0))
    eval_every_steps = train_cfg.get("eval_every_steps")
    eff_eval_every = int(eval_every_steps) if eval_every_steps is not None and int(eval_every_steps) > 0 else None
    keep_last = max(1, int(train_cfg.get("keep_last", 4)))
    grad_clip_norm = float(train_cfg.get("grad_clip_norm", 1.0))

    # Build sanitized config snapshot (never storing Stage 1 critic objects/weights).
    saved_cfg = copy.deepcopy(cfg)
    saved_cfg["model"] = {
        **dict(model_cfg_raw),
        "backbone": policy_cfg.backbone,
        "pretrained": bool(policy_cfg.pretrained),
        "img_height": int(policy_cfg.img_height),
        "img_width": int(policy_cfg.img_width),
        "spatial_pool_h": int(policy_cfg.spatial_pool_h),
        "spatial_pool_w": int(policy_cfg.spatial_pool_w),
        "d_model": int(policy_cfg.d_model),
        "n_layers": int(policy_cfg.n_layers),
        "n_heads": int(policy_cfg.n_heads),
        "mlp_ratio": float(policy_cfg.mlp_ratio),
        "dropout": float(policy_cfg.dropout),
        "prev_action_dropout": float(policy_cfg.prev_action_dropout),
        "freeze_backbone": bool(policy_cfg.freeze_backbone),
        "use_aux_heads": bool(policy_cfg.use_aux_heads),
        "num_vital_targets": int(policy_cfg.num_vital_targets),
    }

    global_step = 0
    start_epoch = 0
    resume_skip = 0
    steps_this_run = 0
    resumed_from: str | None = None
    last_metrics: dict[str, float] = {}
    preempted = False
    preempt_signal: int | None = None
    last_saved_step = -1

    total_matched_frames = 0
    total_unmatched_frames = 0

    with (
        PreemptionHandler() as preempt,
        CheckpointManager(
            run_dir,
            mirror_dir=mirror_dir,
            async_mirror=True,
            keep_last=keep_last,
            best_metric_name=best_metric_name,
            best_mode=best_mode,
            save_every_seconds=save_every_seconds,
        ) as ckpt_mgr,
    ):
        resume_mode: str | None = None
        if isinstance(resume, bool):
            resume_mode = "auto" if resume else None
        elif resume is not None:
            raw_res = str(resume).strip()
            if raw_res and raw_res.lower() != "none":
                resume_mode = raw_res

        if resume_mode is not None:
            if resume_mode.lower() == "auto":
                r_state: ResumeState = ckpt_mgr.resume(
                    model=raw_policy,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    path=None,
                    map_location=dev,
                    restore_rng=True,
                )
            else:
                explicit_ckpt = Path(resume_mode)
                if not explicit_ckpt.exists():
                    raise FileNotFoundError(f"Requested resume checkpoint does not exist: {explicit_ckpt}")
                r_state = ckpt_mgr.resume(
                    model=raw_policy,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    path=explicit_ckpt,
                    map_location=dev,
                    restore_rng=True,
                )
            if r_state.checkpoint_path is not None:
                resumed_from = str(r_state.checkpoint_path)
                global_step = int(r_state.global_step)
                start_epoch = int(r_state.epoch)
                resume_skip = int(r_state.shard_cursor)
                last_metrics = dict(r_state.metrics or {})
                last_saved_step = global_step
                if is_main:
                    logger.info(
                        "Resumed policy from %s (global_step=%d epoch=%d shard_cursor=%d)",
                        resumed_from,
                        global_step,
                        start_epoch,
                        resume_skip,
                    )

        # Warm-start from BC model weights only when not resuming.
        if resumed_from is None:
            eff_init = init_checkpoint if init_checkpoint is not None else train_cfg.get("init_checkpoint")
            if eff_init is not None:
                init_str = str(eff_init).strip()
                if init_str and init_str.lower() != "none":
                    init_path = Path(init_str)
                    if init_path.exists():
                        _load_init_weights(raw_policy, init_path)
                    elif init_checkpoint_explicit:
                        raise FileNotFoundError(f"Requested init_checkpoint does not exist: {init_path}")
                    elif is_main:
                        logger.warning(
                            "Configured init_checkpoint %s not found; starting variant %r from fresh weights.",
                            init_path,
                            variant,
                        )

        raw_policy = raw_policy.to(device=dev, dtype=torch.float32)
        if is_distributed:
            dist.barrier()
            policy = DDP(
                raw_policy,
                device_ids=[local_rank],
                output_device=local_rank,
                find_unused_parameters=True,
            )
        else:
            policy = raw_policy

        def _local_stop() -> bool:
            # Under DDP a stop is only taken at the synced check in _commit_optimizer_step.
            return preempt.should_stop and not is_distributed

        def _save_ckpt(
            *,
            save_step: int,
            save_epoch: int,
            save_cursor: int,
            metrics_to_save: dict[str, float] | None,
            block_mirror: bool = False,
            force: bool = False,
        ) -> None:
            nonlocal last_saved_step
            if not is_main:
                return
            if not force and save_step == last_saved_step and not metrics_to_save:
                return
            ckpt_mgr.save(
                model=raw_policy,
                optimizer=optimizer,
                global_step=save_step,
                epoch=save_epoch,
                shard_cursor=save_cursor,
                scheduler=scheduler,
                scaler=scaler,
                metrics=metrics_to_save,
                config=saved_cfg,
                block_mirror=block_mirror,
            )
            last_saved_step = save_step

        if global_step >= total_steps:
            return {
                "variant": variant,
                "global_step": global_step,
                "epoch": start_epoch,
                "shard_cursor": resume_skip,
                "steps_this_run": 0,
                "already_complete": True,
                "final_metrics": last_metrics,
                "best_metric": ckpt_mgr.best_metric,
                "preempted": False,
                "signal": None,
                "resumed_from": resumed_from,
                "run_dir": str(run_dir.resolve()),
                "mirror_dir": str(mirror_dir.resolve()) if mirror_dir is not None else None,
                "device": str(dev),
                "precision": eff_precision,
                "matched_frames": total_matched_frames,
                "unmatched_frames": total_unmatched_frames,
                "match_rate": 0.0,
            }

        trainable_params = [p for p in policy.parameters() if p.requires_grad]
        last_epoch_completed = start_epoch
        last_cursor_completed = resume_skip
        stop_by_steps_only = max_steps is not None

        policy.train()
        epoch = start_epoch
        while True:
            if stop_by_steps_only:
                if global_step >= total_steps:
                    break
            elif epoch >= num_epochs or global_step >= total_steps:
                break

            batch_sampler.set_epoch(epoch)
            epoch_num_batches = len(batch_sampler)
            epoch_gen = torch.Generator(device="cpu").manual_seed(seed + epoch)

            start_batch_idx = resume_skip if epoch == start_epoch else 0
            resume_skip = 0

            if start_batch_idx >= epoch_num_batches:
                epoch += 1
                last_epoch_completed = epoch
                last_cursor_completed = 0
                continue

            active_sampler: Sampler[list[int]] = (
                _ResumeSkipBatchSampler(batch_sampler, skip_batches=start_batch_idx)
                if start_batch_idx > 0
                else batch_sampler
            )
            loader_kwargs: dict[str, Any] = {}
            if num_workers > 0:
                loader_kwargs["prefetch_factor"] = 2
                loader_kwargs["persistent_workers"] = True
            epoch_loader = DataLoader(
                train_dataset,
                batch_sampler=active_sampler,
                num_workers=num_workers,
                pin_memory=pin_memory,
                collate_fn=policy_collate_fn,
                worker_init_fn=_worker_init_ignore_signals if num_workers > 0 else None,
                generator=epoch_gen,
                **loader_kwargs,
            )

            optimizer.zero_grad(set_to_none=True)
            accum_count = 0
            window_start_epoch = epoch
            window_start_cursor = start_batch_idx
            accum_metrics_sum: dict[str, float] = {}
            accum_matched = 0
            accum_unmatched = 0
            batch_offset = 0
            epoch_iter: Iterator[Any] | None = None
            prof_logged = False
            prof_start = time.perf_counter()
            prof_load_s = 0.0
            prof_steps = 0

            def _commit_optimizer_step(
                *,
                step_next_epoch: int,
                step_next_cursor: int,
                denom_microbatches: int,
            ) -> None:
                nonlocal global_step, steps_this_run, accum_count
                nonlocal last_epoch_completed, last_cursor_completed, last_metrics
                nonlocal preempted, preempt_signal, prof_steps, prof_logged

                if scaler is not None:
                    scaler.unscale_(optimizer)
                if grad_clip_norm > 0.0:
                    grad_norm = float(
                        torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip_norm).item()
                    )
                else:
                    grad_norm = _compute_grad_norm(trainable_params)

                if scaler is not None:
                    prev_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() >= prev_scale:
                        scheduler.step()
                else:
                    optimizer.step()
                    scheduler.step()

                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                steps_this_run += 1

                step_metrics: dict[str, float] = {
                    k: v / float(max(1, denom_microbatches)) for k, v in accum_metrics_sum.items()
                }
                step_total_valid = accum_matched + accum_unmatched
                step_match_rate = float(accum_matched / step_total_valid) if step_total_valid > 0 else 0.0
                mem = device_memory_mb(dev)
                step_metrics.update(
                    {
                        "grad_norm": grad_norm,
                        "lr": float(optimizer.param_groups[-1]["lr"]),
                        "matched_frames": float(accum_matched),
                        "unmatched_frames": float(accum_unmatched),
                        "match_rate": step_match_rate,
                        "mem_allocated_mb": float(mem["allocated_mb"]),
                    }
                )
                last_metrics = step_metrics
                accum_count = 0
                accum_metrics_sum.clear()

                last_epoch_completed = step_next_epoch
                last_cursor_completed = step_next_cursor

                if on_step_end is not None:
                    on_step_end(global_step, step_next_epoch, step_next_cursor)

                stop_now = preempt.should_stop
                if is_distributed:
                    # Ranks receive the signal at different moments; agree once per step so none hangs in a collective.
                    stop_flag = torch.tensor([1 if stop_now else 0], device=dev, dtype=torch.int32)
                    dist.all_reduce(stop_flag, op=dist.ReduceOp.MAX)
                    stop_now = bool(stop_flag.item())
                if stop_now:
                    preempted = True
                    preempt_signal = preempt.signal_received
                    _save_ckpt(
                        save_step=global_step,
                        save_epoch=step_next_epoch,
                        save_cursor=step_next_cursor,
                        metrics_to_save=step_metrics,
                        block_mirror=True,
                        force=True,
                    )
                    return

                ran_val = bool(
                    val_loader is not None and eff_eval_every is not None and global_step % eff_eval_every == 0
                )
                if ran_val and val_loader is not None:
                    if is_distributed:
                        dist.barrier()
                    if is_main:
                        val_metrics = evaluate_policy_validation(
                            raw_policy,
                            val_loader,
                            dev,
                            action_space,
                            use_aux=use_aux,
                            aux_cfg=aux_cfg,
                            button_pos_weight_cap=button_pos_weight_cap,
                            weapon_noop_weight=weapon_noop_weight,
                            amp_dtype=amp_dtype,
                        )
                        step_metrics.update(val_metrics)
                        last_metrics = dict(step_metrics)
                    if is_distributed:
                        dist.barrier()

                if is_main and (ran_val or ckpt_mgr.should_time_save()):
                    _save_ckpt(
                        save_step=global_step,
                        save_epoch=step_next_epoch,
                        save_cursor=step_next_cursor,
                        metrics_to_save=step_metrics,
                        block_mirror=False,
                    )
                if is_main and not prof_logged:
                    prof_steps += 1
                    elapsed = time.perf_counter() - prof_start
                    if prof_steps >= 20 or elapsed >= 60.0:
                        comp_s = max(0.0, elapsed - prof_load_s)
                        sph = prof_steps / max(elapsed / 3600.0, 1e-9)
                        logger.info(
                            "[PROFILE] steps=%d elapsed=%.1fs steps_per_hr=%.0f step_s=%.3f "
                            "load_s=%.3f (%.1f%%) comp_s=%.3f (%.1f%%)",
                            prof_steps,
                            elapsed,
                            sph,
                            elapsed / prof_steps,
                            prof_load_s / prof_steps,
                            100.0 * prof_load_s / max(elapsed, 1e-9),
                            comp_s / prof_steps,
                            100.0 * comp_s / max(elapsed, 1e-9),
                        )
                        prof_logged = True

            try:
                epoch_iter = iter(epoch_loader)
                while True:
                    if global_step >= total_steps:
                        break
                    try:
                        _t_l0 = time.perf_counter()
                        raw_batch = next(epoch_iter)
                        if not prof_logged:
                            prof_load_s += time.perf_counter() - _t_l0
                    except StopIteration:
                        break
                    except RuntimeError:
                        if _local_stop():
                            preempted = True
                            preempt_signal = preempt.signal_received
                            optimizer.zero_grad(set_to_none=True)
                            cur_batch_idx = start_batch_idx + batch_offset
                            save_ep = window_start_epoch if accum_count > 0 else epoch
                            save_cur = window_start_cursor if accum_count > 0 else cur_batch_idx
                            _save_ckpt(
                                save_step=global_step,
                                save_epoch=save_ep,
                                save_cursor=save_cur,
                                metrics_to_save=last_metrics or None,
                                block_mirror=True,
                                force=True,
                            )
                            break
                        raise

                    batch_idx = start_batch_idx + batch_offset
                    if _local_stop():
                        preempted = True
                        preempt_signal = preempt.signal_received
                        optimizer.zero_grad(set_to_none=True)
                        save_ep = window_start_epoch if accum_count > 0 else epoch
                        save_cur = window_start_cursor if accum_count > 0 else batch_idx
                        _save_ckpt(
                            save_step=global_step,
                            save_epoch=save_ep,
                            save_cursor=save_cur,
                            metrics_to_save=last_metrics or None,
                            block_mirror=True,
                            force=True,
                        )
                        break

                    if accum_count == 0:
                        window_start_epoch = epoch
                        window_start_cursor = batch_idx
                        accum_matched = 0
                        accum_unmatched = 0

                    batch = _prepare_policy_batch(
                        raw_batch,
                        dev,
                        use_aux=use_aux,
                        non_blocking=non_blocking,
                    )
                    if bool(train_cfg.get("augment", False)):
                        batch = _apply_policy_augment(batch)

                    awr_weights: torch.Tensor | None = None
                    eff_max_sample_weight = float(awr_cfg.get("max_sample_weight", 20.0))
                    if use_awr:
                        assert adv_sidecar is not None
                        joined = join_batch_advantages(
                            raw_batch,
                            adv_sidecar,
                            valid_frames=batch["valid_frames"],
                        )
                        accum_matched += joined.matched_frames
                        accum_unmatched += joined.unmatched_frames
                        total_matched_frames += joined.matched_frames
                        total_unmatched_frames += joined.unmatched_frames
                        awr_weights = compute_awr_weights(
                            joined.advantages,
                            joined.matched_mask,
                            valid_frames=batch["valid_frames"],
                            sidecar_mean=adv_sidecar.mean,
                            sidecar_std=adv_sidecar.std,
                            beta=float(awr_cfg.get("beta", 3.0)),
                            max_sample_weight=eff_max_sample_weight,
                            standardize_advantages=bool(awr_cfg.get("standardize_advantages", True)),
                            use_batch_stats=bool(awr_cfg.get("use_batch_stats", False)),
                            advantage_eps=float(awr_cfg.get("advantage_eps", 1.0e-6)),
                            unmatched_weight=float(awr_cfg.get("unmatched_weight", 1.0)),
                        ).to(device=dev, dtype=torch.float32, non_blocking=non_blocking)
                    elif ow_lookup is not None:
                        vf_shape = tuple(batch["valid_frames"].shape)
                        w_arr = np.ones(vf_shape, dtype=np.float32)
                        mids = raw_batch["match_id"]
                        ridxs = raw_batch["round_idx"].tolist() if torch.is_tensor(raw_batch["round_idx"]) else raw_batch["round_idx"]
                        pids = raw_batch["player_ids"].cpu().numpy()
                        ticks = raw_batch["ticks"].cpu().numpy()
                        b_sz = len(mids)
                        for bi in range(b_sz):
                            mid_s = str(mids[bi])
                            ri = int(ridxs[bi])
                            if len(vf_shape) == 3:
                                for vi in range(vf_shape[1]):
                                    pi = int(pids[bi, vi])
                                    for ti in range(vf_shape[2]):
                                        w_arr[bi, vi, ti] = ow_lookup.get((mid_s, ri, pi, int(ticks[bi, ti])), 1.0)
                            else:
                                pi = int(pids[bi, 0]) if pids.ndim >= 2 else int(pids[bi])
                                for ti in range(vf_shape[1]):
                                    w_arr[bi, ti] = ow_lookup.get((mid_s, ri, pi, int(ticks[bi, ti])), 1.0)
                        awr_weights = torch.from_numpy(w_arr).to(device=dev, dtype=torch.float32, non_blocking=non_blocking)
                        eff_max_sample_weight = 100.0

                    prev_action = shift_prev_action(batch["actions"], batch["valid_frames"])
                    ctx = (
                        torch.amp.autocast("cuda", dtype=amp_dtype)
                        if use_amp
                        else contextlib.nullcontext()
                    )
                    with ctx:
                        outputs = policy(
                            batch["rgb"],
                            prev_action,
                            valid_frames=batch["valid_frames"],
                            return_aux=use_aux,
                        )
                    loss_dict = compute_policy_losses(
                        outputs,
                        batch,
                        action_space,
                        button_pos_weight_cap=button_pos_weight_cap,
                        weapon_noop_weight=weapon_noop_weight,
                        awr_weights=awr_weights,
                        max_sample_weight=eff_max_sample_weight,
                        bc_anchor_alpha=float(awr_cfg.get("bc_anchor_alpha", 0.0)) if use_awr else 0.0,
                        aux_weights=aux_cfg if use_aux else {"enabled": False},
                    )
                    loss = loss_dict["loss"]
                    if not torch.isfinite(loss):
                        raise FloatingPointError(
                            f"Non-finite training loss at global_step={global_step}: {loss.item()}"
                        )

                    scaled_loss = loss / float(grad_accum_steps)
                    sync_ctx = (
                        policy.no_sync()
                        if is_distributed and (accum_count + 1) < grad_accum_steps
                        else contextlib.nullcontext()
                    )
                    with sync_ctx:
                        if scaler is not None:
                            scaler.scale(scaled_loss).backward()
                        else:
                            scaled_loss.backward()

                    for lk, lv in loss_dict.items():
                        accum_metrics_sum[lk] = accum_metrics_sum.get(lk, 0.0) + float(lv.item())

                    accum_count += 1
                    batch_offset += 1

                    if (batch_idx + 1) >= epoch_num_batches:
                        next_epoch = epoch + 1
                        next_cursor = 0
                    else:
                        next_epoch = epoch
                        next_cursor = batch_idx + 1

                    if accum_count >= grad_accum_steps:
                        _commit_optimizer_step(
                            step_next_epoch=next_epoch,
                            step_next_cursor=next_cursor,
                            denom_microbatches=accum_count,
                        )
                        if preempted or global_step >= total_steps:
                            break
                    elif _local_stop():
                        # Preempted mid-accumulation window: discard uncommitted gradients and rewind cursor.
                        preempted = True
                        preempt_signal = preempt.signal_received
                        optimizer.zero_grad(set_to_none=True)
                        _save_ckpt(
                            save_step=global_step,
                            save_epoch=window_start_epoch,
                            save_cursor=window_start_cursor,
                            metrics_to_save=last_metrics or None,
                            block_mirror=True,
                            force=True,
                        )
                        break

                # Flush trailing partial accumulation window at natural epoch boundary.
                if not preempted and accum_count > 0 and global_step < total_steps:
                    if not _local_stop():
                        _commit_optimizer_step(
                            step_next_epoch=epoch + 1,
                            step_next_cursor=0,
                            denom_microbatches=accum_count,
                        )
                    else:
                        preempted = True
                        preempt_signal = preempt.signal_received
                        optimizer.zero_grad(set_to_none=True)
                        _save_ckpt(
                            save_step=global_step,
                            save_epoch=window_start_epoch,
                            save_cursor=window_start_cursor,
                            metrics_to_save=last_metrics or None,
                            block_mirror=True,
                            force=True,
                        )
            finally:
                _shutdown_dataloader_iter(epoch_iter)

            if preempted:
                break
            epoch += 1

        if not preempted:
            if is_distributed:
                dist.barrier()
            final_metrics = dict(last_metrics)
            if is_main and val_loader is not None and "val_loss" not in final_metrics:
                val_metrics = evaluate_policy_validation(
                    raw_policy,
                    val_loader,
                    dev,
                    action_space,
                    use_aux=use_aux,
                    aux_cfg=aux_cfg,
                    button_pos_weight_cap=button_pos_weight_cap,
                    weapon_noop_weight=weapon_noop_weight,
                    amp_dtype=amp_dtype,
                )
                final_metrics.update(val_metrics)
                last_metrics = dict(final_metrics)

            if is_main:
                _save_ckpt(
                    save_step=global_step,
                    save_epoch=last_epoch_completed,
                    save_cursor=last_cursor_completed,
                    metrics_to_save=final_metrics or None,
                    block_mirror=True,
                    force=(last_saved_step != global_step or not (run_dir / "latest.pt").exists()),
                )

                latest_path = run_dir / "latest.pt"
                best_path = run_dir / "best.pt"
                if latest_path.exists() and not best_path.exists():
                    shutil.copy2(latest_path, best_path)
                    if mirror_dir is not None:
                        mirror_best = mirror_dir / "best.pt"
                        mirror_best.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(best_path, mirror_best)
            if is_distributed:
                dist.barrier()

    if ddp_inited_here and dist.is_initialized():
        dist.destroy_process_group()

    total_valid_seen = total_matched_frames + total_unmatched_frames
    overall_match_rate = float(total_matched_frames / total_valid_seen) if total_valid_seen > 0 else 0.0
    if use_awr:
        logger.info(
            "AWR sidecar join summary: matched_frames=%d unmatched_frames=%d match_rate=%.4f",
            total_matched_frames,
            total_unmatched_frames,
            overall_match_rate,
        )

    return {
        "variant": variant,
        "global_step": global_step,
        "epoch": last_epoch_completed,
        "shard_cursor": last_cursor_completed,
        "steps_this_run": steps_this_run,
        "already_complete": False,
        "final_metrics": last_metrics,
        "best_metric": ckpt_mgr.best_metric,
        "preempted": preempted,
        "signal": preempt_signal,
        "resumed_from": resumed_from,
        "run_dir": str(run_dir.resolve()),
        "mirror_dir": str(mirror_dir.resolve()) if mirror_dir is not None else None,
        "device": str(dev),
        "precision": eff_precision,
        "matched_frames": total_matched_frames,
        "unmatched_frames": total_unmatched_frames,
        "match_rate": overall_match_rate,
    }


def train_policy(
    cfg_or_path: dict[str, Any] | str | Path,
    *,
    variant: str | None = None,
    overrides: dict[str, Any] | None = None,
    shards_dir: str | Path | None = None,
    val_shards_dir: str | Path | None = None,
    adv_sidecar_path: str | Path | None = None,
    adv_stats_path: str | Path | None = None,
    device: torch.device | str | None = None,
    resume: str | bool | Path | None = None,
    init_checkpoint: str | Path | None = None,
    on_step_end: Callable[[int, int, int], None] | None = None,
) -> dict[str, Any]:
    """Resolve config & variant, open packed video shards, and run Stage 2 policy training."""
    eff_overrides = dict(overrides or {})
    if shards_dir is not None:
        eff_overrides["shards_dir"] = str(shards_dir)
    if adv_sidecar_path is not None:
        eff_overrides["advantage_sidecar"] = str(adv_sidecar_path)
    if init_checkpoint is not None:
        eff_overrides["init_checkpoint"] = str(init_checkpoint)

    cfg = resolve_policy_config(cfg_or_path, variant=variant, overrides=eff_overrides)
    data_cfg = cfg["data"]
    cache_shards = int(data_cfg.get("cache_shards", 2))
    crop_steps_raw = data_cfg.get("crop_steps")
    crop_steps = int(crop_steps_raw) if crop_steps_raw is not None else None
    crop_mode = str(data_cfg.get("crop_mode", "event_jitter"))
    aim_horizon_steps = int(data_cfg.get("aim_horizon_steps", 1))
    eff_shards_dir = Path(data_cfg["shards_dir"])
    train_ds = PackedShardDataset(
        eff_shards_dir,
        cache_shards=cache_shards,
        crop_steps=crop_steps,
        crop_mode=crop_mode,
        aim_horizon_steps=aim_horizon_steps,
        recompress_prob=float(data_cfg.get("recompress_prob", 0.0)),
    )
    val_ds = (
        PackedShardDataset(
            val_shards_dir,
            cache_shards=cache_shards,
            crop_steps=crop_steps,
            crop_mode="center",
            aim_horizon_steps=aim_horizon_steps,
        )
        if val_shards_dir is not None
        else None
    )

    adv_sidecar: AdvantageSidecar | None = None
    if bool(cfg["awr"].get("enabled", False)):
        sc_path = cfg["awr"].get("advantage_sidecar")
        if sc_path is not None and str(sc_path).strip():
            adv_sidecar = load_advantage_sidecar(sc_path, stats_path=adv_stats_path)

    return train_policy_from_datasets(
        cfg,
        train_dataset=train_ds,
        val_dataset=val_ds,
        adv_sidecar=adv_sidecar,
        device=device,
        resume=resume,
        init_checkpoint=init_checkpoint,
        init_checkpoint_explicit=(init_checkpoint is not None),
        on_step_end=on_step_end,
    )


def load_policy_checkpoint(
    path: str | Path,
    *,
    device: torch.device | str = "cpu",
) -> tuple[VisualActionPolicy, dict[str, Any]]:
    """Load a Stage 2 `VisualActionPolicy` checkpoint offline (`pretrained=False`) in `.eval()` mode."""
    ckpt_path = Path(path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Policy checkpoint not found: {ckpt_path}")

    dev = _resolve_train_device(device)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "model" not in payload:
        raise ValueError(f"Checkpoint {ckpt_path} does not contain 'model' state_dict.")

    raw_cfg = copy.deepcopy(payload.get("config") or {})
    if not isinstance(raw_cfg, dict):
        raise ValueError(f"Checkpoint {ckpt_path} has invalid config type {type(raw_cfg)!r}.")
    if "model" in raw_cfg and isinstance(raw_cfg["model"], dict):
        raw_cfg["model"]["pretrained"] = False
        if "spatial_aim_proj.weight" not in payload["model"]:
            raw_cfg["model"]["use_spatial_aim_readout"] = False
    else:
        raw_cfg["pretrained"] = False
        if "spatial_aim_proj.weight" not in payload["model"]:
            raw_cfg["use_spatial_aim_readout"] = False

    policy, policy_cfg = build_policy_from_config(raw_cfg)
    policy.load_state_dict(payload["model"], strict=True)
    policy = policy.to(device=dev, dtype=torch.float32)
    policy.eval()

    meta: dict[str, Any] = {
        "config": raw_cfg,
        "policy_config": policy_cfg,
        "global_step": int(payload.get("global_step", 0)),
        "epoch": int(payload.get("epoch", 0)),
        "shard_cursor": int(payload.get("shard_cursor", 0)),
        "best_metric": payload.get("best_metric"),
        "metrics": payload.get("metrics"),
        "path": ckpt_path,
    }
    return policy, meta


__all__ = [
    "ADVANTAGE_PARQUET_SCHEMA",
    "AdvantageSidecar",
    "JoinedAdvantages",
    "VALID_POLICY_VARIANTS",
    "VisualActionPolicyConfig",
    "compute_awr_weights",
    "evaluate_policy_validation",
    "join_batch_advantages",
    "load_advantage_sidecar",
    "load_policy_checkpoint",
    "policy_collate_fn",
    "precompute_advantages",
    "resolve_policy_config",
    "train_policy",
    "train_policy_from_datasets",
]
