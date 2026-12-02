"""Stage 1 Parquet-only 4-slice offline evaluation benchmark, predictor protocol, and critic suite."""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml

from cs2rl.data.parquet_trajectory import (
    _KNIFE_IDS,
    _P_IDX,
    _PISTOL_IDS,
    _RIFLE_IDS,
    _SMG_SHOTGUN_IDS,
    _SNIPER_IDS,
    _UTIL_C4_IDS,
    PLAYER_FEATURE_DIM,
    EvalRoundData,
    MatchTrajectory,
    RewardConfig,
    RoundTrajectory,
    compute_eval_round_rewards,
)
from cs2rl.data.schema import BUTTON_INDEX, DEMO_TICK_RATE, NUM_BUTTONS
from cs2rl.models.action_space import ActionSpace
from cs2rl.models.critic import SetIQLCritic
from cs2rl.train.device import configure_mps_watermarks, device_memory_mb, pick_device

_FIREARM_IDS: frozenset[int] = _RIFLE_IDS | _SNIPER_IDS | _SMG_SHOTGUN_IDS | _PISTOL_IDS
_WASD_INDICES: tuple[int, ...] = tuple(BUTTON_INDEX[b] for b in ("forward", "back", "left", "right"))
_MODIFIER_INDICES: tuple[int, ...] = tuple(BUTTON_INDEX[b] for b in ("jump", "duck", "walk"))
_FIRE_IDX: int = BUTTON_INDEX["fire"]
_USE_IDX: int = BUTTON_INDEX["use"]


# ---------------------------------------------------------------------------
# Configuration dataclasses & YAML loader
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProgressConfig:
    formula: str = "clamp((t - round_freeze_end) / max(1, round_end - round_freeze_end), 0.0, 1.0)"
    buckets: dict[str, tuple[float, float]] = field(
        default_factory=lambda: {
            "overall": (0.0, 1.0),
            "le_0_5": (0.0, 0.5),
            "le_0_25": (0.0, 0.25),
            "mid_0_25_to_0_5": (0.25, 0.5),
            "gt_0_5": (0.5, 1.0),
        }
    )


@dataclass(frozen=True)
class PreEventBoundaryConfig:
    action_window: str = "[t, t + 4)"
    mode: str = "strict_before_end"
    rule: str = "t + 4 <= event_tick"
    tick_stride: int = 4
    pre_event_window_sec: float = 0.5
    pre_event_window_ticks: int = 32


@dataclass(frozen=True)
class WhiffConfig:
    whiff_hit_window_ticks: int = 8
    firearm_only: bool = True
    hit_events: tuple[str, ...] = ("player_hurt", "player_death")
    exclude_hit_kill_from_whiff: bool = True
    deduplicate_ticks: bool = True


@dataclass(frozen=True)
class ActiveDuelSliceConfig:
    condition: str = "(visible | line_of_sight) & ~smoke_possible & player_alive"
    target_dir_min_offset: float = 0.02
    fire_threshold: float = 0.5


@dataclass(frozen=True)
class DamageKillSliceConfig:
    events: tuple[str, ...] = ("player_hurt", "player_death")
    role: str = "attacker"
    pre_event_window_ticks: int = 32
    boundary_rule: str = "t + 4 <= event_tick"
    fire_threshold: float = 0.5
    default_fx: float = 0.75
    default_fy: float = 1.3333334
    scoped_fx: float = 2.0606
    scoped_fy: float = 3.6633


@dataclass(frozen=True)
class ObjectiveSliceConfig:
    plant_event: str = "bomb_planted"
    plant_window_sec: float = 3.5
    plant_window_ticks: int = 224
    plant_buttons: tuple[str, ...] = ("fire", "use")
    defuse_event: str = "bomb_defused"
    defuse_window_sec: float = 5.0
    defuse_window_ticks: int = 320
    defuse_buttons: tuple[str, ...] = ("use",)
    boundary_rule: str = "t + 4 <= event_tick"
    button_threshold: float = 0.5


@dataclass(frozen=True)
class NavigationSliceConfig:
    exclude_active_duel: bool = True
    exclude_damage_kill_initiation: bool = True
    exclude_objective: bool = True
    wasd_buttons: tuple[str, ...] = ("forward", "back", "left", "right")
    modifier_buttons: tuple[str, ...] = ("jump", "duck", "walk")
    button_threshold: float = 0.5


@dataclass(frozen=True)
class SlicesConfig:
    active_duel: ActiveDuelSliceConfig = field(default_factory=ActiveDuelSliceConfig)
    damage_kill_initiation: DamageKillSliceConfig = field(default_factory=DamageKillSliceConfig)
    objective: ObjectiveSliceConfig = field(default_factory=ObjectiveSliceConfig)
    navigation: NavigationSliceConfig = field(default_factory=NavigationSliceConfig)


@dataclass(frozen=True)
class CriticEvalConfig:
    label: str = "ct_win"
    v_perspective: str = "ct"
    mask_dead_players: bool = True
    heuristic_formula: str = "alive_diff + 0.005 * hp_diff - 1.5 * bomb_planted"
    advantage_use_target: bool = True
    advantage_window_ticks: int = 32


@dataclass(frozen=True)
class BootstrapConfig:
    cluster_unit: str = "round"
    n_bootstrap: int = 2000
    seed: int = 42
    ci_level: float = 0.95
    alternative: str = "greater"


@dataclass(frozen=True)
class MpsConfig:
    high_watermark_ratio: float = 0.25
    low_watermark_ratio: float = 0.15
    dtype: str = "float32"
    eval_batch_size: int = 2048


@dataclass(frozen=True)
class EvalStage1Config:
    release: str = "1k"
    parquet_only: bool = True
    sample_hz: int = 16
    tick_stride: int = 4
    demo_tick_rate: int = DEMO_TICK_RATE
    splits: dict[str, str] = field(default_factory=lambda: {"dev": "val", "test": "test"})
    progress: ProgressConfig = field(default_factory=ProgressConfig)
    pre_event_boundary: PreEventBoundaryConfig = field(default_factory=PreEventBoundaryConfig)
    whiff: WhiffConfig = field(default_factory=WhiffConfig)
    slices: SlicesConfig = field(default_factory=SlicesConfig)
    critic_eval: CriticEvalConfig = field(default_factory=CriticEvalConfig)
    bootstrap: BootstrapConfig = field(default_factory=BootstrapConfig)
    mps: MpsConfig = field(default_factory=MpsConfig)


def load_eval_stage1_config(path: str | Path = "configs/eval_stage1.yaml") -> EvalStage1Config:
    """Load and validate Stage 1 locked offline evaluation config from YAML."""
    cfg_path = Path(path)
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping in {cfg_path}, got {type(raw)!r}")

    prog_raw = raw.get("progress", {})
    buckets_raw = prog_raw.get("buckets", {})
    default_buckets = ProgressConfig().buckets
    buckets = {
        str(k): (float(v[0]), float(v[1]))
        for k, v in (buckets_raw or default_buckets).items()
    }
    progress = ProgressConfig(
        formula=str(prog_raw.get("formula", ProgressConfig.formula)),
        buckets=buckets,
    )

    pe_raw = raw.get("pre_event_boundary", {})
    pre_event_boundary = PreEventBoundaryConfig(
        action_window=str(pe_raw.get("action_window", PreEventBoundaryConfig.action_window)),
        mode=str(pe_raw.get("mode", PreEventBoundaryConfig.mode)),
        rule=str(pe_raw.get("rule", PreEventBoundaryConfig.rule)),
        tick_stride=int(pe_raw.get("tick_stride", PreEventBoundaryConfig.tick_stride)),
        pre_event_window_sec=float(
            pe_raw.get("pre_event_window_sec", PreEventBoundaryConfig.pre_event_window_sec)
        ),
        pre_event_window_ticks=int(
            pe_raw.get("pre_event_window_ticks", PreEventBoundaryConfig.pre_event_window_ticks)
        ),
    )

    whiff_raw = raw.get("whiff", {})
    whiff = WhiffConfig(
        whiff_hit_window_ticks=int(
            whiff_raw.get("whiff_hit_window_ticks", WhiffConfig.whiff_hit_window_ticks)
        ),
        firearm_only=bool(whiff_raw.get("firearm_only", WhiffConfig.firearm_only)),
        hit_events=tuple(whiff_raw.get("hit_events", WhiffConfig().hit_events)),
        exclude_hit_kill_from_whiff=bool(
            whiff_raw.get("exclude_hit_kill_from_whiff", WhiffConfig.exclude_hit_kill_from_whiff)
        ),
        deduplicate_ticks=bool(
            whiff_raw.get("deduplicate_ticks", WhiffConfig.deduplicate_ticks)
        ),
    )

    slices_raw = raw.get("slices", {})
    ad_raw = slices_raw.get("active_duel", {})
    dk_raw = slices_raw.get("damage_kill_initiation", {})
    obj_raw = slices_raw.get("objective", {})
    nav_raw = slices_raw.get("navigation", {})

    slices = SlicesConfig(
        active_duel=ActiveDuelSliceConfig(
            condition=str(ad_raw.get("condition", ActiveDuelSliceConfig.condition)),
            target_dir_min_offset=float(
                ad_raw.get("target_dir_min_offset", ActiveDuelSliceConfig.target_dir_min_offset)
            ),
            fire_threshold=float(
                ad_raw.get("fire_threshold", ActiveDuelSliceConfig.fire_threshold)
            ),
        ),
        damage_kill_initiation=DamageKillSliceConfig(
            events=tuple(dk_raw.get("events", DamageKillSliceConfig().events)),
            role=str(dk_raw.get("role", DamageKillSliceConfig.role)),
            pre_event_window_ticks=int(
                dk_raw.get("pre_event_window_ticks", DamageKillSliceConfig.pre_event_window_ticks)
            ),
            boundary_rule=str(dk_raw.get("boundary_rule", DamageKillSliceConfig.boundary_rule)),
            fire_threshold=float(
                dk_raw.get("fire_threshold", DamageKillSliceConfig.fire_threshold)
            ),
            default_fx=float(dk_raw.get("default_fx", DamageKillSliceConfig.default_fx)),
            default_fy=float(dk_raw.get("default_fy", DamageKillSliceConfig.default_fy)),
            scoped_fx=float(dk_raw.get("scoped_fx", DamageKillSliceConfig.scoped_fx)),
            scoped_fy=float(dk_raw.get("scoped_fy", DamageKillSliceConfig.scoped_fy)),
        ),
        objective=ObjectiveSliceConfig(
            plant_event=str(obj_raw.get("plant_event", ObjectiveSliceConfig.plant_event)),
            plant_window_sec=float(
                obj_raw.get("plant_window_sec", ObjectiveSliceConfig.plant_window_sec)
            ),
            plant_window_ticks=int(
                obj_raw.get("plant_window_ticks", ObjectiveSliceConfig.plant_window_ticks)
            ),
            plant_buttons=tuple(obj_raw.get("plant_buttons", ObjectiveSliceConfig().plant_buttons)),
            defuse_event=str(obj_raw.get("defuse_event", ObjectiveSliceConfig.defuse_event)),
            defuse_window_sec=float(
                obj_raw.get("defuse_window_sec", ObjectiveSliceConfig.defuse_window_sec)
            ),
            defuse_window_ticks=int(
                obj_raw.get("defuse_window_ticks", ObjectiveSliceConfig.defuse_window_ticks)
            ),
            defuse_buttons=tuple(
                obj_raw.get("defuse_buttons", ObjectiveSliceConfig().defuse_buttons)
            ),
            boundary_rule=str(obj_raw.get("boundary_rule", ObjectiveSliceConfig.boundary_rule)),
            button_threshold=float(
                obj_raw.get("button_threshold", ObjectiveSliceConfig.button_threshold)
            ),
        ),
        navigation=NavigationSliceConfig(
            exclude_active_duel=bool(
                nav_raw.get("exclude_active_duel", NavigationSliceConfig.exclude_active_duel)
            ),
            exclude_damage_kill_initiation=bool(
                nav_raw.get(
                    "exclude_damage_kill_initiation",
                    NavigationSliceConfig.exclude_damage_kill_initiation,
                )
            ),
            exclude_objective=bool(
                nav_raw.get("exclude_objective", NavigationSliceConfig.exclude_objective)
            ),
            wasd_buttons=tuple(nav_raw.get("wasd_buttons", NavigationSliceConfig().wasd_buttons)),
            modifier_buttons=tuple(
                nav_raw.get("modifier_buttons", NavigationSliceConfig().modifier_buttons)
            ),
            button_threshold=float(
                nav_raw.get("button_threshold", NavigationSliceConfig.button_threshold)
            ),
        ),
    )

    ce_raw = raw.get("critic_eval", {})
    critic_eval = CriticEvalConfig(
        label=str(ce_raw.get("label", CriticEvalConfig.label)),
        v_perspective=str(ce_raw.get("v_perspective", CriticEvalConfig.v_perspective)),
        mask_dead_players=bool(
            ce_raw.get("mask_dead_players", CriticEvalConfig.mask_dead_players)
        ),
        heuristic_formula=str(
            ce_raw.get("heuristic_formula", CriticEvalConfig.heuristic_formula)
        ),
        advantage_use_target=bool(
            ce_raw.get("advantage_use_target", CriticEvalConfig.advantage_use_target)
        ),
        advantage_window_ticks=int(
            ce_raw.get("advantage_window_ticks", CriticEvalConfig.advantage_window_ticks)
        ),
    )

    bs_raw = raw.get("bootstrap", {})
    bootstrap = BootstrapConfig(
        cluster_unit=str(bs_raw.get("cluster_unit", BootstrapConfig.cluster_unit)),
        n_bootstrap=int(bs_raw.get("n_bootstrap", BootstrapConfig.n_bootstrap)),
        seed=int(bs_raw.get("seed", BootstrapConfig.seed)),
        ci_level=float(bs_raw.get("ci_level", BootstrapConfig.ci_level)),
        alternative=str(bs_raw.get("alternative", BootstrapConfig.alternative)),
    )

    mps_raw = raw.get("mps", {})
    mps = MpsConfig(
        high_watermark_ratio=float(
            mps_raw.get("high_watermark_ratio", MpsConfig.high_watermark_ratio)
        ),
        low_watermark_ratio=float(
            mps_raw.get("low_watermark_ratio", MpsConfig.low_watermark_ratio)
        ),
        dtype=str(mps_raw.get("dtype", MpsConfig.dtype)),
        eval_batch_size=int(mps_raw.get("eval_batch_size", MpsConfig.eval_batch_size)),
    )

    splits_raw = raw.get("splits", {"dev": "val", "test": "test"})
    cfg = EvalStage1Config(
        release=str(raw.get("release", EvalStage1Config.release)),
        parquet_only=bool(raw.get("parquet_only", EvalStage1Config.parquet_only)),
        sample_hz=int(raw.get("sample_hz", EvalStage1Config.sample_hz)),
        tick_stride=int(raw.get("tick_stride", EvalStage1Config.tick_stride)),
        demo_tick_rate=int(raw.get("demo_tick_rate", EvalStage1Config.demo_tick_rate)),
        splits={str(k): str(v) for k, v in splits_raw.items()},
        progress=progress,
        pre_event_boundary=pre_event_boundary,
        whiff=whiff,
        slices=slices,
        critic_eval=critic_eval,
        bootstrap=bootstrap,
        mps=mps,
    )
    if not cfg.parquet_only:
        raise ValueError("Stage 1 eval config must enforce parquet_only=True")
    if cfg.pre_event_boundary.mode != "strict_before_end":
        raise ValueError(
            f"Expected pre_event_boundary.mode='strict_before_end', got {cfg.pre_event_boundary.mode!r}"
        )
    if cfg.tick_stride < 1:
        raise ValueError(f"tick_stride must be >= 1, got {cfg.tick_stride}")
    return cfg


load_eval_config = load_eval_stage1_config


# ---------------------------------------------------------------------------
# ActionPredictor protocol, observation builder, and predictors
# ---------------------------------------------------------------------------


@dataclass
class ActionPrediction:
    """Normalized or raw action predictions returned by Stage 1/2 predictors."""

    delta_pitch: np.ndarray | torch.Tensor | None = None
    delta_yaw: np.ndarray | torch.Tensor | None = None
    button_probs: np.ndarray | torch.Tensor | None = None
    weapon_class: np.ndarray | torch.Tensor | None = None
    pitch_logits: np.ndarray | torch.Tensor | None = None
    yaw_logits: np.ndarray | torch.Tensor | None = None
    button_logits: np.ndarray | torch.Tensor | None = None
    weapon_logits: np.ndarray | torch.Tensor | None = None


@runtime_checkable
class ActionPredictor(Protocol):
    """Reusable action prediction protocol shared across Stage 1 Parquet & Stage 2 visual policies."""

    name: str

    def predict(self, obs: dict[str, Any]) -> ActionPrediction: ...


def _to_numpy_float32(val: np.ndarray | torch.Tensor) -> np.ndarray:
    if torch.is_tensor(val):
        return val.detach().cpu().to(dtype=torch.float32).numpy()
    return np.asarray(val, dtype=np.float32)


def _to_numpy_int64(val: np.ndarray | torch.Tensor) -> np.ndarray:
    if torch.is_tensor(val):
        return val.detach().cpu().to(dtype=torch.int64).numpy()
    return np.asarray(val, dtype=np.int64)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    x64 = np.clip(np.asarray(x, dtype=np.float64), -60.0, 60.0)
    return (1.0 / (1.0 + np.exp(-x64))).astype(np.float32)


def normalize_prediction(
    pred: ActionPrediction | dict[str, Any],
    action_space: ActionSpace | None = None,
) -> ActionPrediction:
    """Convert tensors to CPU NumPy arrays and derive continuous/prob predictions from logits if needed."""
    space = action_space or ActionSpace()
    if isinstance(pred, dict):
        ap = ActionPrediction(
            delta_pitch=pred.get("delta_pitch"),
            delta_yaw=pred.get("delta_yaw"),
            button_probs=pred.get("button_probs"),
            weapon_class=pred.get("weapon_class"),
            pitch_logits=pred.get("pitch_logits"),
            yaw_logits=pred.get("yaw_logits"),
            button_logits=pred.get("button_logits"),
            weapon_logits=pred.get("weapon_logits"),
        )
    elif isinstance(pred, ActionPrediction):
        ap = pred
    else:
        raise TypeError(f"Expected ActionPrediction or dict, got {type(pred)!r}")

    pitch_logits = _to_numpy_float32(ap.pitch_logits) if ap.pitch_logits is not None else None
    yaw_logits = _to_numpy_float32(ap.yaw_logits) if ap.yaw_logits is not None else None
    button_logits = _to_numpy_float32(ap.button_logits) if ap.button_logits is not None else None
    weapon_logits = _to_numpy_float32(ap.weapon_logits) if ap.weapon_logits is not None else None

    if ap.delta_pitch is not None:
        delta_pitch = _to_numpy_float32(ap.delta_pitch)
    elif pitch_logits is not None:
        delta_pitch = space.dequantize_pitch(np.argmax(pitch_logits, axis=-1)).astype(np.float32)
    else:
        raise ValueError("ActionPrediction must provide either delta_pitch or pitch_logits")

    if ap.delta_yaw is not None:
        delta_yaw = _to_numpy_float32(ap.delta_yaw)
    elif yaw_logits is not None:
        delta_yaw = space.dequantize_yaw(np.argmax(yaw_logits, axis=-1)).astype(np.float32)
    else:
        raise ValueError("ActionPrediction must provide either delta_yaw or yaw_logits")

    if ap.button_probs is not None:
        button_probs = _to_numpy_float32(ap.button_probs)
    elif button_logits is not None:
        button_probs = _sigmoid_np(button_logits)
    else:
        raise ValueError("ActionPrediction must provide either button_probs or button_logits")

    if ap.weapon_class is not None:
        weapon_class = _to_numpy_int64(ap.weapon_class)
    elif weapon_logits is not None:
        weapon_class = np.argmax(weapon_logits, axis=-1).astype(np.int64)
    else:
        weapon_class = np.zeros(delta_pitch.shape, dtype=np.int64)

    return ActionPrediction(
        delta_pitch=delta_pitch,
        delta_yaw=delta_yaw,
        button_probs=button_probs,
        weapon_class=weapon_class,
        pitch_logits=pitch_logits,
        yaw_logits=yaw_logits,
        button_logits=button_logits,
        weapon_logits=weapon_logits,
    )


def _extract_gt_player_actions_k10(
    er: EvalRoundData,
) -> dict[str, np.ndarray]:
    """Gather team-slot-indexed ground-truth actions from EvalRoundData into `(K, 10, ...)` arrays."""
    k_len = len(er.ticks)
    dp = np.zeros((k_len, 10), dtype=np.float32)
    dy = np.zeros((k_len, 10), dtype=np.float32)
    btns = np.zeros((k_len, 10, NUM_BUTTONS), dtype=np.float32)
    wc = np.zeros((k_len, 10), dtype=np.int64)
    pb = np.zeros((k_len, 10), dtype=np.int64)
    yb = np.zeros((k_len, 10), dtype=np.int64)
    ws = np.zeros((k_len, 10), dtype=np.int32)

    for k in range(k_len):
        for pid in range(10):
            slot = int(er.player_slot[k, pid])
            if not (0 <= slot < 5):
                continue
            src = er.ct_actions if bool(er.player_is_ct[k, pid]) else er.t_actions
            dp[k, pid] = float(src["delta_pitch"][k, slot])
            dy[k, pid] = float(src["delta_yaw"][k, slot])
            btns[k, pid] = src["buttons"][k, slot]
            wc[k, pid] = int(src["weapon_class"][k, slot])
            pb[k, pid] = int(src["pitch_bin"][k, slot])
            yb[k, pid] = int(src["yaw_bin"][k, slot])
            ws[k, pid] = int(src["weapon_select"][k, slot])

    return {
        "delta_pitch": dp,
        "delta_yaw": dy,
        "buttons": btns,
        "weapon_class": wc,
        "pitch_bin": pb,
        "yaw_bin": yb,
        "weapon_select": ws,
    }


def _extract_player_states_k10(er: EvalRoundData) -> np.ndarray:
    """Gather team-slot-indexed normalized player features into `(K, 10, F)` float32."""
    k_len = len(er.ticks)
    out = np.zeros((k_len, 10, PLAYER_FEATURE_DIM), dtype=np.float32)
    for k in range(k_len):
        for pid in range(10):
            slot = int(er.player_slot[k, pid])
            if not (0 <= slot < 5) or not bool(er.player_alive[k, pid]):
                continue
            if bool(er.player_is_ct[k, pid]):
                out[k, pid] = er.ct_features_norm[k, slot]
            else:
                out[k, pid] = er.t_features_norm[k, slot]
    return out


def build_round_observations(
    er: EvalRoundData,
    *,
    rgb: np.ndarray | torch.Tensor | None = None,
) -> dict[str, Any]:
    """Build canonical `(V=10, T=K)` causal observation dict from `EvalRoundData`.

    Strictly excludes current-step ground-truth `actions`; exposes only shifted `prev_action`
    with `prev_action["valid"][:, 0] == False`.
    """
    k_len = len(er.ticks)
    valid_k10 = er.player_alive & (er.player_slot >= 0) & (er.player_slot < 5)
    valid_vt = np.ascontiguousarray(valid_k10.T)

    gt_k10 = _extract_gt_player_actions_k10(er)
    prev_dp = np.zeros((10, k_len), dtype=np.float32)
    prev_dy = np.zeros((10, k_len), dtype=np.float32)
    prev_btns = np.zeros((10, k_len, NUM_BUTTONS), dtype=np.float32)
    prev_wc = np.zeros((10, k_len), dtype=np.int64)
    prev_pb = np.zeros((10, k_len), dtype=np.int64)
    prev_yb = np.zeros((10, k_len), dtype=np.int64)
    prev_valid = np.zeros((10, k_len), dtype=bool)

    if k_len > 1:
        prev_dp[:, 1:] = gt_k10["delta_pitch"][:-1].T
        prev_dy[:, 1:] = gt_k10["delta_yaw"][:-1].T
        prev_btns[:, 1:] = np.transpose(gt_k10["buttons"][:-1], (1, 0, 2))
        prev_wc[:, 1:] = gt_k10["weapon_class"][:-1].T
        prev_pb[:, 1:] = gt_k10["pitch_bin"][:-1].T
        prev_yb[:, 1:] = gt_k10["yaw_bin"][:-1].T
        prev_valid[:, 1:] = valid_vt[:, :-1]

    states_vt = np.ascontiguousarray(np.transpose(_extract_player_states_k10(er), (1, 0, 2)))
    obs: dict[str, Any] = {
        "match_id": er.match_id,
        "map_name": er.map_name,
        "round_idx": int(er.round_idx),
        "ticks": er.ticks.astype(np.int64, copy=False),
        "player_ids": np.arange(10, dtype=np.int64),
        "is_ct": np.ascontiguousarray(er.player_is_ct.T),
        "valid_frames": valid_vt,
        "states": states_vt,
        "visibility": {
            "enemy_visible": np.ascontiguousarray(er.enemy_visible.T),
            "enemy_boxes": np.ascontiguousarray(np.transpose(er.enemy_boxes, (1, 0, 2, 3))),
            "enemy_box_valid": np.ascontiguousarray(np.transpose(er.enemy_box_valid, (1, 0, 2))),
            "camera_known": np.ascontiguousarray(er.camera_known.T),
        },
        "prev_action": {
            "delta_pitch": prev_dp,
            "delta_yaw": prev_dy,
            "buttons": prev_btns,
            "weapon_class": prev_wc,
            "pitch_bin": prev_pb,
            "yaw_bin": prev_yb,
            "valid": prev_valid,
        },
    }
    if rgb is not None:
        obs["rgb"] = rgb
    return obs


def _obs_vt_shape(obs: dict[str, Any]) -> tuple[int, int]:
    if "valid_frames" in obs and obs["valid_frames"] is not None:
        arr = obs["valid_frames"]
        return int(arr.shape[0]), int(arr.shape[1])
    if "prev_action" in obs and "valid" in obs["prev_action"]:
        arr = obs["prev_action"]["valid"]
        return int(arr.shape[0]), int(arr.shape[1])
    if "states" in obs and obs["states"] is not None:
        arr = obs["states"]
        return int(arr.shape[0]), int(arr.shape[1])
    if "rgb" in obs and obs["rgb"] is not None:
        arr = obs["rgb"]
        if len(arr.shape) == 5:
            return int(arr.shape[0]), int(arr.shape[1])
        if len(arr.shape) == 6:
            return int(arr.shape[1]), int(arr.shape[2])
    raise KeyError("Cannot infer (V, T) shape from obs")


class ZeroActionPredictor:
    """Constant no-op baseline predictor."""

    def __init__(self, name: str = "zero") -> None:
        self.name = name

    def predict(self, obs: dict[str, Any]) -> ActionPrediction:
        v, t = _obs_vt_shape(obs)
        return ActionPrediction(
            delta_pitch=np.zeros((v, t), dtype=np.float32),
            delta_yaw=np.zeros((v, t), dtype=np.float32),
            button_probs=np.zeros((v, t, NUM_BUTTONS), dtype=np.float32),
            weapon_class=np.zeros((v, t), dtype=np.int64),
            pitch_logits=None,
            yaw_logits=None,
        )


class RandomActionPredictor:
    """Uniform random baseline predictor over ActionSpace bins and buttons."""

    def __init__(
        self,
        seed: int = 42,
        action_space: ActionSpace | None = None,
        name: str = "random",
    ) -> None:
        self.name = name
        self.seed = int(seed)
        self.action_space = action_space or ActionSpace()
        self._rng = np.random.default_rng(self.seed)

    def predict(self, obs: dict[str, Any]) -> ActionPrediction:
        v, t = _obs_vt_shape(obs)
        cfg = self.action_space.config
        p_bin = self._rng.integers(0, cfg.pitch_bins, size=(v, t), dtype=np.int64)
        y_bin = self._rng.integers(0, cfg.yaw_bins, size=(v, t), dtype=np.int64)
        w_cls = self._rng.integers(0, cfg.num_weapon_classes, size=(v, t), dtype=np.int64)
        btn_probs = self._rng.random(size=(v, t, NUM_BUTTONS)).astype(np.float32)
        return ActionPrediction(
            delta_pitch=self.action_space.dequantize_pitch(p_bin).astype(np.float32),
            delta_yaw=self.action_space.dequantize_yaw(y_bin).astype(np.float32),
            button_probs=btn_probs,
            weapon_class=w_cls,
            pitch_logits=np.zeros((v, t, cfg.pitch_bins), dtype=np.float32),
            yaw_logits=np.zeros((v, t, cfg.yaw_bins), dtype=np.float32),
            weapon_logits=np.zeros((v, t, cfg.num_weapon_classes), dtype=np.float32),
        )


class PriorActionPredictor:
    """Marginal empirical prior baseline (default safe centered prior or fitted on train)."""

    def __init__(
        self,
        action_space: ActionSpace | None = None,
        name: str = "prior",
        pitch_probs: np.ndarray | None = None,
        yaw_probs: np.ndarray | None = None,
        button_rates: np.ndarray | None = None,
        weapon_probs: np.ndarray | None = None,
    ) -> None:
        self.name = name
        self.action_space = action_space or ActionSpace()
        cfg = self.action_space.config

        if pitch_probs is None:
            p = np.full(cfg.pitch_bins, 1e-3, dtype=np.float64)
            p[cfg.pitch_bins // 2] = 1.0
            p /= p.sum()
            self.pitch_probs = p.astype(np.float32)
        else:
            self.pitch_probs = np.asarray(pitch_probs, dtype=np.float32)

        if yaw_probs is None:
            y = np.full(cfg.yaw_bins, 1e-3, dtype=np.float64)
            y[cfg.yaw_bins // 2] = 1.0
            y /= y.sum()
            self.yaw_probs = y.astype(np.float32)
        else:
            self.yaw_probs = np.asarray(yaw_probs, dtype=np.float32)

        if button_rates is None:
            rates = np.full(NUM_BUTTONS, 0.05, dtype=np.float32)
            rates[BUTTON_INDEX["forward"]] = 0.25
            self.button_rates = rates
        else:
            self.button_rates = np.asarray(button_rates, dtype=np.float32)

        if weapon_probs is None:
            w = np.full(cfg.num_weapon_classes, 1e-3, dtype=np.float64)
            w[0] = 1.0
            w /= w.sum()
            self.weapon_probs = w.astype(np.float32)
        else:
            self.weapon_probs = np.asarray(weapon_probs, dtype=np.float32)

    def fit_from_trajectories(
        self,
        trajectories: Iterable[RoundTrajectory | MatchTrajectory | EvalRoundData | Path | str],
        *,
        smoothing: float = 1e-3,
        require_train_split: bool = False,
    ) -> PriorActionPredictor:
        """Fit marginal bin/button/weapon distributions from train trajectories (streaming-safe)."""
        cfg = self.action_space.config
        p_counts = np.full(cfg.pitch_bins, float(smoothing), dtype=np.float64)
        y_counts = np.full(cfg.yaw_bins, float(smoothing), dtype=np.float64)
        w_counts = np.full(cfg.num_weapon_classes, float(smoothing), dtype=np.float64)
        btn_sum = np.zeros(NUM_BUTTONS, dtype=np.float64)
        total_frames = 0

        def _accum_team(
            alive_mask: np.ndarray,
            p_bin: np.ndarray,
            y_bin: np.ndarray,
            w_cls: np.ndarray,
            btns: np.ndarray,
        ) -> None:
            nonlocal total_frames
            if not alive_mask.any():
                return
            pb = np.clip(p_bin[alive_mask], 0, cfg.pitch_bins - 1)
            yb = np.clip(y_bin[alive_mask], 0, cfg.yaw_bins - 1)
            wc = np.clip(w_cls[alive_mask], 0, cfg.num_weapon_classes - 1)
            p_counts[:] += np.bincount(pb, minlength=cfg.pitch_bins)
            y_counts[:] += np.bincount(yb, minlength=cfg.yaw_bins)
            w_counts[:] += np.bincount(wc, minlength=cfg.num_weapon_classes)
            btn_sum[:] += btns[alive_mask].sum(axis=0, dtype=np.float64)
            total_frames += int(alive_mask.sum())

        def _unpack_bits(bits: np.ndarray) -> np.ndarray:
            shifts = np.arange(NUM_BUTTONS, dtype=np.uint16)
            return ((bits[..., None].astype(np.uint16) >> shifts) & np.uint16(1)).astype(
                np.float32
            )

        for item in trajectories:
            if isinstance(item, (Path, str)):
                payload = torch.load(Path(item), map_location="cpu", weights_only=False)
                if require_train_split and str(payload.get("split", "")) != "train":
                    raise ValueError(
                        f"Refusing to fit PriorActionPredictor on non-train split {payload.get('split')!r}: {item}"
                    )
                for r_dict in payload["rounds"]:
                    ct_m = (r_dict["ct_mask"] & r_dict["ct_alive"]).numpy()
                    t_m = (r_dict["t_mask"] & r_dict["t_alive"]).numpy()
                    _accum_team(
                        ct_m,
                        r_dict["ct_pitch_bin"].numpy(),
                        r_dict["ct_yaw_bin"].numpy(),
                        r_dict["ct_weapon_class"].numpy(),
                        _unpack_bits(r_dict["ct_buttons_mask"].numpy().astype(np.uint16)),
                    )
                    _accum_team(
                        t_m,
                        r_dict["t_pitch_bin"].numpy(),
                        r_dict["t_yaw_bin"].numpy(),
                        r_dict["t_weapon_class"].numpy(),
                        _unpack_bits(r_dict["t_buttons_mask"].numpy().astype(np.uint16)),
                    )
                del payload
                continue

            if isinstance(item, MatchTrajectory):
                if require_train_split and item.split != "train":
                    raise ValueError(
                        f"Refusing to fit PriorActionPredictor on non-train split {item.split!r}: {item.match_id}"
                    )
                rounds_list: Sequence[RoundTrajectory | EvalRoundData] = item.rounds
            else:
                if require_train_split:
                    raise TypeError(
                        f"require_train_split=True requires MatchTrajectory or .pt path, got {type(item)!r}"
                    )
                rounds_list = (item,)
            for r in rounds_list:
                if isinstance(r, RoundTrajectory):
                    ct_m = r.ct_mask & r.ct_alive
                    t_m = r.t_mask & r.t_alive
                    _accum_team(
                        ct_m,
                        r.ct_pitch_bin,
                        r.ct_yaw_bin,
                        r.ct_weapon_class,
                        _unpack_bits(r.ct_buttons_mask),
                    )
                    _accum_team(
                        t_m,
                        r.t_pitch_bin,
                        r.t_yaw_bin,
                        r.t_weapon_class,
                        _unpack_bits(r.t_buttons_mask),
                    )
                elif isinstance(r, EvalRoundData):
                    ct_m = r.ct_mask & r.ct_alive
                    t_m = r.t_mask & r.t_alive
                    _accum_team(
                        ct_m,
                        r.ct_actions["pitch_bin"],
                        r.ct_actions["yaw_bin"],
                        r.ct_actions["weapon_class"],
                        r.ct_actions["buttons"],
                    )
                    _accum_team(
                        t_m,
                        r.t_actions["pitch_bin"],
                        r.t_actions["yaw_bin"],
                        r.t_actions["weapon_class"],
                        r.t_actions["buttons"],
                    )
                else:
                    raise TypeError(f"Unsupported trajectory type: {type(r)!r}")

        self.pitch_probs = (p_counts / p_counts.sum()).astype(np.float32)
        self.yaw_probs = (y_counts / y_counts.sum()).astype(np.float32)
        self.weapon_probs = (w_counts / w_counts.sum()).astype(np.float32)
        if total_frames > 0:
            self.button_rates = np.clip(btn_sum / float(total_frames), 0.0, 1.0).astype(np.float32)
        return self

    @classmethod
    def from_trajectories(
        cls,
        trajectories: Iterable[RoundTrajectory | MatchTrajectory | EvalRoundData | Path | str],
        *,
        action_space: ActionSpace | None = None,
        smoothing: float = 1e-3,
        name: str = "prior",
        require_train_split: bool = False,
    ) -> PriorActionPredictor:
        inst = cls(action_space=action_space, name=name)
        return inst.fit_from_trajectories(
            trajectories,
            smoothing=smoothing,
            require_train_split=require_train_split,
        )

    def predict(self, obs: dict[str, Any]) -> ActionPrediction:
        v, t = _obs_vt_shape(obs)
        eps = 1e-8
        p_logits_1d = np.log(np.clip(self.pitch_probs, eps, 1.0)).astype(np.float32)
        y_logits_1d = np.log(np.clip(self.yaw_probs, eps, 1.0)).astype(np.float32)
        w_logits_1d = np.log(np.clip(self.weapon_probs, eps, 1.0)).astype(np.float32)

        p_bin = int(np.argmax(self.pitch_probs))
        y_bin = int(np.argmax(self.yaw_probs))
        w_cls = int(np.argmax(self.weapon_probs))

        dp_val = float(self.action_space.dequantize_pitch(np.array([p_bin]))[0])
        dy_val = float(self.action_space.dequantize_yaw(np.array([y_bin]))[0])

        return ActionPrediction(
            delta_pitch=np.full((v, t), dp_val, dtype=np.float32),
            delta_yaw=np.full((v, t), dy_val, dtype=np.float32),
            button_probs=np.broadcast_to(self.button_rates[None, None, :], (v, t, NUM_BUTTONS)).copy(),
            weapon_class=np.full((v, t), w_cls, dtype=np.int64),
            pitch_logits=np.broadcast_to(p_logits_1d[None, None, :], (v, t, len(p_logits_1d))).copy(),
            yaw_logits=np.broadcast_to(y_logits_1d[None, None, :], (v, t, len(y_logits_1d))).copy(),
            weapon_logits=np.broadcast_to(w_logits_1d[None, None, :], (v, t, len(w_logits_1d))).copy(),
        )


class PersistenceActionPredictor:
    """Causal persistence baseline predicting `obs['prev_action']` where valid."""

    def __init__(self, name: str = "persistence") -> None:
        self.name = name

    def predict(self, obs: dict[str, Any]) -> ActionPrediction:
        prev = obs["prev_action"]
        valid = np.asarray(prev["valid"], dtype=bool)
        dp = np.where(valid, np.asarray(prev["delta_pitch"], dtype=np.float32), np.float32(0.0))
        dy = np.where(valid, np.asarray(prev["delta_yaw"], dtype=np.float32), np.float32(0.0))
        btns = np.where(
            valid[..., None],
            np.asarray(prev["buttons"], dtype=np.float32),
            np.float32(0.0),
        )
        wc = np.where(valid, np.asarray(prev["weapon_class"], dtype=np.int64), np.int64(0))
        return ActionPrediction(
            delta_pitch=dp.astype(np.float32),
            delta_yaw=dy.astype(np.float32),
            button_probs=btns.astype(np.float32),
            weapon_class=wc.astype(np.int64),
            pitch_logits=None,
            yaw_logits=None,
        )


class VisualPolicyActionPredictor:
    """Adapter wrapping Stage 2 visual `nn.Module(rgb) -> logits dict` as `ActionPredictor`."""

    def __init__(
        self,
        model: nn.Module,
        action_space: ActionSpace | None = None,
        device: torch.device | str | None = None,
        *,
        name: str = "visual_policy",
        rgb_key: str = "rgb",
    ) -> None:
        self.name = name
        self.action_space = action_space or ActionSpace()
        self.rgb_key = rgb_key
        if device is None:
            self.device = pick_device()
        else:
            dev = torch.device(device)
            if dev.type == "mps":
                configure_mps_watermarks(0.25, 0.15)
            self.device = dev
        self.model = model.to(self.device)

    @torch.no_grad()
    def predict(self, obs: dict[str, Any]) -> ActionPrediction:
        if self.rgb_key not in obs or obs[self.rgb_key] is None:
            raise KeyError(
                f"VisualPolicyActionPredictor requires obs[{self.rgb_key!r}]"
            )
        raw_rgb = obs[self.rgb_key]
        if torch.is_tensor(raw_rgb):
            if raw_rgb.dtype == torch.float64:
                raw_rgb = raw_rgb.to(dtype=torch.float32)
            rgb_t = raw_rgb.to(device=self.device)
        else:
            rgb_np = np.asarray(raw_rgb)
            if rgb_np.dtype == np.float64:
                rgb_np = rgb_np.astype(np.float32)
            rgb_t = torch.from_numpy(rgb_np).to(device=self.device)

        squeezed_batch = False
        if rgb_t.ndim == 5:
            rgb_t = rgb_t.unsqueeze(0)
            squeezed_batch = True
        elif rgb_t.ndim != 6:
            raise ValueError(
                f"Expected rgb tensor of shape (V, T, C, H, W) or (B, V, T, C, H, W), got {tuple(rgb_t.shape)}"
            )

        was_training = self.model.training
        self.model.eval()
        try:
            out = self.model(rgb_t)
        finally:
            self.model.train(was_training)

        if not isinstance(out, dict):
            raise TypeError(f"Visual policy model must return dict of logits, got {type(out)!r}")

        if squeezed_batch:
            out = {
                k: (v.squeeze(0) if torch.is_tensor(v) and v.ndim >= 1 and v.shape[0] == 1 else v)
                for k, v in out.items()
            }
        return normalize_prediction(out, self.action_space)


# ---------------------------------------------------------------------------
# Event / Whiff / Pre-event Helpers
# ---------------------------------------------------------------------------


def _parse_optional_int(val: Any) -> int | None:
    if val is None or pd.isna(val):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _parse_optional_float(val: Any) -> float | None:
    if val is None or pd.isna(val):
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _is_firearm_weapon_id(wid: int) -> bool:
    if wid <= 0:
        return False
    if wid in _KNIFE_IDS or (500 <= wid <= 530) or wid in _UTIL_C4_IDS:
        return False
    if wid in _FIREARM_IDS:
        return True
    return False


def _closest_tick_index(ticks: np.ndarray, ev_tick: int) -> int:
    idx = int(np.searchsorted(ticks, ev_tick, side="right")) - 1
    return int(np.clip(idx, 0, len(ticks) - 1))


def _are_opposite_teams(
    er: EvalRoundData,
    pid_a: int,
    pid_b: int,
    ev_tick: int,
) -> bool:
    if not (0 <= pid_a < 10 and 0 <= pid_b < 10):
        return True
    k = _closest_tick_index(er.ticks, ev_tick)
    has_a = bool(er.player_slot[k, pid_a] >= 0)
    has_b = bool(er.player_slot[k, pid_b] >= 0)
    if has_a and has_b:
        return bool(er.player_is_ct[k, pid_a]) != bool(er.player_is_ct[k, pid_b])
    # Fallback across the round if either player was unslotted at exact tick k.
    a_slots = er.player_slot[:, pid_a] >= 0
    b_slots = er.player_slot[:, pid_b] >= 0
    if a_slots.any() and b_slots.any():
        a_ct = bool(er.player_is_ct[a_slots, pid_a][0])
        b_ct = bool(er.player_is_ct[b_slots, pid_b][0])
        return a_ct != b_ct
    return True


def _extract_hit_kill_events(
    er: EvalRoundData,
    hit_events: Sequence[str] = ("player_hurt", "player_death"),
) -> list[tuple[int, int, int]]:
    """Return qualifying attacker `(ev_tick, attacker_id, victim_id)` events."""
    df = er.events_df
    if df is None or df.empty or "event" not in df.columns:
        return []

    sub = df[df["event"].isin(list(hit_events))]
    if sub.empty:
        return []

    has_dmg = "dmg_health" in sub.columns
    has_victim = "player_id" in sub.columns
    has_attacker = "attacker_id" in sub.columns
    if not has_attacker:
        return []

    out: list[tuple[int, int, int]] = []
    for row in sub.itertuples(index=False):
        ev_name = str(getattr(row, "event"))
        ev_tick = _parse_optional_int(getattr(row, "tick", None))
        att = _parse_optional_int(getattr(row, "attacker_id", None))
        if ev_tick is None or att is None or not (0 <= att < 10):
            continue
        if ev_tick < er.round_freeze_end or ev_tick > er.round_end:
            continue
        vic = _parse_optional_int(getattr(row, "player_id", None)) if has_victim else None
        if vic is not None:
            if att == vic:
                continue
            if 0 <= vic < 10 and not _are_opposite_teams(er, att, vic, ev_tick):
                continue
        if ev_name == "player_hurt" and has_dmg:
            dmg = _parse_optional_float(getattr(row, "dmg_health", None))
            if dmg is not None and dmg <= 0.0:
                continue
        out.append((ev_tick, att, vic if vic is not None else -1))
    return out


def _extract_whiff_and_death_events(
    er: EvalRoundData,
    cfg: EvalStage1Config,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Return `(whiff_events, death_events)` as `(ev_tick, ego_pid)` lists."""
    df = er.events_df
    if df is None or df.empty or "event" not in df.columns:
        return [], []

    hit_list = _extract_hit_kill_events(er, hit_events=cfg.whiff.hit_events)
    hit_ticks_by_attacker: dict[int, np.ndarray] = {}
    tmp_hits: dict[int, list[int]] = {}
    for ev_tick, att, _vic in hit_list:
        tmp_hits.setdefault(att, []).append(ev_tick)
    for att, ticks_list in tmp_hits.items():
        hit_ticks_by_attacker[att] = np.sort(np.asarray(ticks_list, dtype=np.int64))

    deaths: list[tuple[int, int]] = []
    if "player_id" in df.columns:
        death_sub = df[df["event"] == "player_death"]
        for row in death_sub.itertuples(index=False):
            ev_tick = _parse_optional_int(getattr(row, "tick", None))
            vic = _parse_optional_int(getattr(row, "player_id", None))
            if (
                ev_tick is not None
                and er.round_freeze_end <= ev_tick <= er.round_end
                and vic is not None
                and 0 <= vic < 10
            ):
                deaths.append((ev_tick, vic))

    whiffs: list[tuple[int, int]] = []
    fire_sub = df[df["event"] == "weapon_fire"]
    if not fire_sub.empty and "player_id" in fire_sub.columns:
        has_wid = "weapon_id" in fire_sub.columns
        hit_win = int(cfg.whiff.whiff_hit_window_ticks)
        k_len = len(er.ticks)
        stride = int(cfg.tick_stride)

        for row in fire_sub.itertuples(index=False):
            fire_tick = _parse_optional_int(getattr(row, "tick", None))
            pid = _parse_optional_int(getattr(row, "player_id", None))
            if fire_tick is None or pid is None or not (0 <= pid < 10):
                continue
            if fire_tick < er.round_freeze_end or fire_tick > er.round_end:
                continue

            if k_len > 0:
                k_fire = int(np.clip((fire_tick - er.round_freeze_end) // stride, 0, k_len - 1))
                if not bool(er.player_alive[k_fire, pid]):
                    continue
            else:
                continue

            wid = _parse_optional_int(getattr(row, "weapon_id", None)) if has_wid else None
            if wid is None:
                wid = int(er.active_weapon_id[k_fire, pid])
            if cfg.whiff.firearm_only and not _is_firearm_weapon_id(wid):
                continue

            att_hits = hit_ticks_by_attacker.get(pid)
            if att_hits is not None and len(att_hits) > 0:
                # Hit within [fire_tick, fire_tick + whiff_hit_window_ticks] cancels whiff.
                left = int(np.searchsorted(att_hits, fire_tick, side="left"))
                if left < len(att_hits) and int(att_hits[left]) <= fire_tick + hit_win:
                    continue
            whiffs.append((fire_tick, pid))

    return whiffs, deaths


def _pre_event_tick_mask(
    ticks: np.ndarray,
    ev_tick: int,
    window_ticks: int,
    tick_stride: int,
) -> np.ndarray:
    """Strict pre-event 16 Hz mask: `ev_tick - window_ticks <= t` and `t + tick_stride <= ev_tick`."""
    return (ticks >= (ev_tick - window_ticks)) & ((ticks + tick_stride) <= ev_tick)


# ---------------------------------------------------------------------------
# Classification & 4-Slice Evaluation
# ---------------------------------------------------------------------------


def _binary_prf1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float | None]:
    if len(y_true) == 0:
        return {"f1": None, "precision": None, "recall": None, "accuracy": None}
    yt = np.asarray(y_true, dtype=bool)
    yp = np.asarray(y_pred, dtype=bool)
    tp = int(np.sum(yt & yp))
    fp = int(np.sum((~yt) & yp))
    fn = int(np.sum(yt & (~yp)))
    acc = float(np.mean(yt == yp))
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float((2.0 * tp) / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
    return {"f1": f1, "precision": prec, "recall": rec, "accuracy": acc}


def _contiguous_true_segments(mask_1d: np.ndarray) -> list[tuple[int, int]]:
    """Return inclusive `(k_start, k_end)` spans for contiguous True runs."""
    n = len(mask_1d)
    if n == 0 or not mask_1d.any():
        return []
    padded = np.concatenate(([False], mask_1d.astype(bool), [False]))
    starts = np.flatnonzero((~padded[:-1]) & padded[1:])
    ends = np.flatnonzero(padded[:-1] & (~padded[1:])) - 1
    return [(int(s), int(e)) for s, e in zip(starts, ends, strict=True)]


def _cross_entropy_nll(logits: np.ndarray, targets: np.ndarray) -> float | None:
    if len(targets) == 0:
        return None
    x = np.asarray(logits, dtype=np.float64)
    tgt = np.asarray(targets, dtype=np.int64)
    m = np.max(x, axis=-1, keepdims=True)
    log_sum_exp = m + np.log(np.sum(np.exp(x - m), axis=-1, keepdims=True))
    log_probs = x - log_sum_exp
    nll = -log_probs[np.arange(len(tgt)), tgt]
    return float(np.mean(nll))


def evaluate_4_slices(
    eval_rounds: Sequence[EvalRoundData],
    predictor: ActionPredictor,
    *,
    config: EvalStage1Config | None = None,
    action_space: ActionSpace | None = None,
    obs_transform: Callable[[EvalRoundData, dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run the Parquet-only 4-slice offline action benchmark across `eval_rounds`."""
    cfg = config or EvalStage1Config()
    space = action_space or ActionSpace()
    stride = int(cfg.tick_stride)
    tick_rate = float(cfg.demo_tick_rate)

    # Slice 1 accumulators
    s1_dp_err: list[np.ndarray] = []
    s1_dy_err: list[np.ndarray] = []
    s1_ang_err: list[np.ndarray] = []
    s1_tdir_hits = 0
    s1_tdir_total = 0
    s1_ydir_hits = 0
    s1_ydir_total = 0
    s1_fire_true: list[np.ndarray] = []
    s1_fire_pred: list[np.ndarray] = []
    s1_ttfs: list[float] = []
    s1_gt_ttfs: list[float] = []
    s1_n_duels = 0
    s1_fired_duels = 0
    s1_gt_fired_duels = 0

    # Slice 2 accumulators
    s2_fire_true: list[np.ndarray] = []
    s2_fire_pred: list[np.ndarray] = []
    s2_n_events = 0
    s2_window_fired = 0
    s2_bbox_hits = 0
    s2_bbox_total = 0

    # Slice 3 accumulators
    s3_plant_true: list[np.ndarray] = []
    s3_plant_pred: list[np.ndarray] = []
    s3_plant_events = 0
    s3_defuse_true: list[np.ndarray] = []
    s3_defuse_pred: list[np.ndarray] = []
    s3_defuse_events = 0

    # Slice 4 accumulators
    s4_btn_true: list[np.ndarray] = []
    s4_btn_pred: list[np.ndarray] = []
    s4_dp_err: list[np.ndarray] = []
    s4_dy_err: list[np.ndarray] = []
    s4_pitch_logits: list[np.ndarray] = []
    s4_yaw_logits: list[np.ndarray] = []
    s4_pitch_bins: list[np.ndarray] = []
    s4_yaw_bins: list[np.ndarray] = []
    s4_logits_available = True

    idx_scoped = _P_IDX["is_scoped"]
    s1_cfg = cfg.slices.active_duel
    s2_cfg = cfg.slices.damage_kill_initiation
    s3_cfg = cfg.slices.objective
    s4_cfg = cfg.slices.navigation

    for er in eval_rounds:
        k_len = len(er.ticks)
        if k_len == 0:
            continue

        obs = build_round_observations(er)
        if obs_transform is not None:
            obs = obs_transform(er, obs)
        pred = normalize_prediction(predictor.predict(obs), space)

        # Transpose predictions from (10, K, ...) -> (K, 10, ...)
        pred_dp = np.ascontiguousarray(pred.delta_pitch.T)
        pred_dy = np.ascontiguousarray(pred.delta_yaw.T)
        pred_btn = np.ascontiguousarray(np.transpose(pred.button_probs, (1, 0, 2)))
        pred_p_logits = (
            np.ascontiguousarray(np.transpose(pred.pitch_logits, (1, 0, 2)))
            if pred.pitch_logits is not None
            else None
        )
        pred_y_logits = (
            np.ascontiguousarray(np.transpose(pred.yaw_logits, (1, 0, 2)))
            if pred.yaw_logits is not None
            else None
        )

        gt = _extract_gt_player_actions_k10(er)
        gt_dp = gt["delta_pitch"]
        gt_dy = gt["delta_yaw"]
        gt_btn = gt["buttons"]
        gt_pb = gt["pitch_bin"]
        gt_yb = gt["yaw_bin"]

        valid_alive = er.player_alive & (er.player_slot >= 0) & (er.player_slot < 5)

        # Gather is_scoped (unscaled in PARQUET_PLAYER_FEATURE_NAMES) -> (K, 10)
        is_scoped_10 = np.zeros((k_len, 10), dtype=bool)
        for k in range(k_len):
            for pid in range(10):
                slot = int(er.player_slot[k, pid])
                if 0 <= slot < 5 and bool(er.player_alive[k, pid]):
                    feats = er.ct_features_norm if bool(er.player_is_ct[k, pid]) else er.t_features_norm
                    is_scoped_10[k, pid] = bool(feats[k, slot, idx_scoped] > 0.5)

        # ------------------------------------------------------------------
        # Slice 1: Active Duel
        # ------------------------------------------------------------------
        s1_mask = valid_alive & er.enemy_visible & er.camera_known
        if s1_mask.any():
            dp_e = np.abs(pred_dp[s1_mask] - gt_dp[s1_mask])
            dy_e = np.abs(pred_dy[s1_mask] - gt_dy[s1_mask])
            ang_e = np.hypot(
                pred_dp[s1_mask] - gt_dp[s1_mask],
                pred_dy[s1_mask] - gt_dy[s1_mask],
            )
            s1_dp_err.append(dp_e)
            s1_dy_err.append(dy_e)
            s1_ang_err.append(ang_e)
            s1_fire_true.append(gt_btn[s1_mask, _FIRE_IDX] >= 0.5)
            s1_fire_pred.append(pred_btn[s1_mask, _FIRE_IDX] >= s1_cfg.fire_threshold)

            ks, pids = np.nonzero(s1_mask)
            for k_i, p_i in zip(ks, pids, strict=True):
                valid_targets = np.flatnonzero(er.enemy_box_valid[k_i, p_i])
                if len(valid_targets) == 0:
                    continue
                boxes = er.enemy_boxes[k_i, p_i, valid_targets]
                cxs = 0.5 * (boxes[:, 0] + boxes[:, 2])
                cys = 0.5 * (boxes[:, 1] + boxes[:, 3])
                best_j = int(np.argmin((cxs - 0.5) ** 2 + (cys - 0.5) ** 2))
                dx_t = float(cxs[best_j] - 0.5)
                dy_t = float(cys[best_j] - 0.5)
                p_dp = float(pred_dp[k_i, p_i])
                p_dy = float(pred_dy[k_i, p_i])
                if math.hypot(dx_t, dy_t) >= s1_cfg.target_dir_min_offset:
                    s1_tdir_total += 1
                    if (-p_dy * dx_t + p_dp * dy_t) > 0.0:
                        s1_tdir_hits += 1
                if abs(dx_t) >= s1_cfg.target_dir_min_offset:
                    s1_ydir_total += 1
                    if (-p_dy * dx_t) > 0.0:
                        s1_ydir_hits += 1

            for pid in range(10):
                segs = _contiguous_true_segments(s1_mask[:, pid])
                for k_start, k_end in segs:
                    s1_n_duels += 1
                    p_fire_seg = pred_btn[k_start : k_end + 1, pid, _FIRE_IDX] >= s1_cfg.fire_threshold
                    g_fire_seg = gt_btn[k_start : k_end + 1, pid, _FIRE_IDX] >= 0.5
                    if p_fire_seg.any():
                        k_shot = k_start + int(np.flatnonzero(p_fire_seg)[0])
                        s1_fired_duels += 1
                        s1_ttfs.append(float(er.ticks[k_shot] - er.ticks[k_start]) / tick_rate)
                    if g_fire_seg.any():
                        k_gshot = k_start + int(np.flatnonzero(g_fire_seg)[0])
                        s1_gt_fired_duels += 1
                        s1_gt_ttfs.append(float(er.ticks[k_gshot] - er.ticks[k_start]) / tick_rate)

        # ------------------------------------------------------------------
        # Slice 2: Damage / Kill Initiation
        # ------------------------------------------------------------------
        s2_mask = np.zeros((k_len, 10), dtype=bool)
        s2_target = np.full((k_len, 10), -1, dtype=np.int64)
        hk_events = _extract_hit_kill_events(er, hit_events=s2_cfg.events)
        seen_windows: set[tuple[int, int, int]] = set()

        for ev_tick, att, vic in hk_events:
            win_mask = _pre_event_tick_mask(
                er.ticks, ev_tick, s2_cfg.pre_event_window_ticks, stride
            ) & valid_alive[:, att]
            if not win_mask.any():
                continue
            win_key = (ev_tick, att, vic)
            if win_key not in seen_windows:
                seen_windows.add(win_key)
                s2_n_events += 1
                if (pred_btn[win_mask, att, _FIRE_IDX] >= s2_cfg.fire_threshold).any():
                    s2_window_fired += 1

            s2_mask[:, att] |= win_mask
            if 0 <= vic < 10:
                assign = win_mask & (s2_target[:, att] < 0)
                s2_target[assign, att] = vic

        if s2_mask.any():
            s2_fire_true.append(gt_btn[s2_mask, _FIRE_IDX] >= 0.5)
            s2_fire_pred.append(pred_btn[s2_mask, _FIRE_IDX] >= s2_cfg.fire_threshold)
            ks, pids = np.nonzero(s2_mask)
            for k_i, p_i in zip(ks, pids, strict=True):
                tid = int(s2_target[k_i, p_i])
                if 0 <= tid < 10:
                    if not bool(er.enemy_box_valid[k_i, p_i, tid]):
                        continue
                    box = er.enemy_boxes[k_i, p_i, tid]
                else:
                    valid_targets = np.flatnonzero(er.enemy_box_valid[k_i, p_i])
                    if len(valid_targets) == 0:
                        continue
                    boxes = er.enemy_boxes[k_i, p_i, valid_targets]
                    cxs = 0.5 * (boxes[:, 0] + boxes[:, 2])
                    cys = 0.5 * (boxes[:, 1] + boxes[:, 3])
                    best_j = int(np.argmin((cxs - 0.5) ** 2 + (cys - 0.5) ** 2))
                    box = boxes[best_j]

                s2_bbox_total += 1
                p_dp = float(pred_dp[k_i, p_i])
                p_dy = float(pred_dy[k_i, p_i])
                if abs(p_dp) >= 89.0 or abs(p_dy) >= 89.0:
                    continue
                fx = s2_cfg.scoped_fx if bool(is_scoped_10[k_i, p_i]) else s2_cfg.default_fx
                fy = s2_cfg.scoped_fy if bool(is_scoped_10[k_i, p_i]) else s2_cfg.default_fy
                dx_ndc = fx * math.tan(-math.radians(p_dy))
                dy_ndc = fy * math.tan(math.radians(p_dp))
                x_pred = 0.5 + 0.5 * dx_ndc
                y_pred = 0.5 + 0.5 * dy_ndc
                x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
                if (x1 <= x_pred <= x2) and (y1 <= y_pred <= y2):
                    s2_bbox_hits += 1

        # ------------------------------------------------------------------
        # Slice 3: Objective (`bomb_planted` -> fire|use, `bomb_defused` -> use)
        # ------------------------------------------------------------------
        plant_mask = np.zeros((k_len, 10), dtype=bool)
        defuse_mask = np.zeros((k_len, 10), dtype=bool)
        df_ev = er.events_df
        if df_ev is not None and not df_ev.empty and "event" in df_ev.columns and "player_id" in df_ev.columns:
            plant_df = df_ev[df_ev["event"] == s3_cfg.plant_event]
            for row in plant_df.itertuples(index=False):
                ev_tick = _parse_optional_int(getattr(row, "tick", None))
                pid = _parse_optional_int(getattr(row, "player_id", None))
                if ev_tick is None or pid is None or not (0 <= pid < 10):
                    continue
                if ev_tick < er.round_freeze_end or ev_tick > er.round_end:
                    continue
                win = _pre_event_tick_mask(
                    er.ticks, ev_tick, s3_cfg.plant_window_ticks, stride
                ) & valid_alive[:, pid]
                if win.any():
                    s3_plant_events += 1
                    plant_mask[:, pid] |= win

            defuse_df = df_ev[df_ev["event"] == s3_cfg.defuse_event]
            for row in defuse_df.itertuples(index=False):
                ev_tick = _parse_optional_int(getattr(row, "tick", None))
                pid = _parse_optional_int(getattr(row, "player_id", None))
                if ev_tick is None or pid is None or not (0 <= pid < 10):
                    continue
                if ev_tick < er.round_freeze_end or ev_tick > er.round_end:
                    continue
                win = _pre_event_tick_mask(
                    er.ticks, ev_tick, s3_cfg.defuse_window_ticks, stride
                ) & valid_alive[:, pid]
                if win.any():
                    s3_defuse_events += 1
                    defuse_mask[:, pid] |= win

        plant_btn_idxs = [BUTTON_INDEX[b] for b in s3_cfg.plant_buttons]
        defuse_btn_idxs = [BUTTON_INDEX[b] for b in s3_cfg.defuse_buttons]
        if plant_mask.any():
            p_true = np.max(gt_btn[plant_mask][:, plant_btn_idxs], axis=-1) >= 0.5
            p_pred = np.max(pred_btn[plant_mask][:, plant_btn_idxs], axis=-1) >= s3_cfg.button_threshold
            s3_plant_true.append(p_true)
            s3_plant_pred.append(p_pred)
        if defuse_mask.any():
            d_true = np.max(gt_btn[defuse_mask][:, defuse_btn_idxs], axis=-1) >= 0.5
            d_pred = np.max(pred_btn[defuse_mask][:, defuse_btn_idxs], axis=-1) >= s3_cfg.button_threshold
            s3_defuse_true.append(d_true)
            s3_defuse_pred.append(d_pred)

        s3_mask = plant_mask | defuse_mask

        # ------------------------------------------------------------------
        # Slice 4: Navigation
        # ------------------------------------------------------------------
        s4_mask = valid_alive.copy()
        if s4_cfg.exclude_active_duel:
            s4_mask &= ~s1_mask
        if s4_cfg.exclude_damage_kill_initiation:
            s4_mask &= ~s2_mask
        if s4_cfg.exclude_objective:
            s4_mask &= ~s3_mask

        if s4_mask.any():
            s4_btn_true.append(gt_btn[s4_mask] >= 0.5)
            s4_btn_pred.append(pred_btn[s4_mask] >= s4_cfg.button_threshold)
            s4_dp_err.append(np.abs(pred_dp[s4_mask] - gt_dp[s4_mask]))
            s4_dy_err.append(np.abs(pred_dy[s4_mask] - gt_dy[s4_mask]))
            if pred_p_logits is not None and pred_y_logits is not None:
                s4_pitch_logits.append(pred_p_logits[s4_mask])
                s4_yaw_logits.append(pred_y_logits[s4_mask])
                s4_pitch_bins.append(gt_pb[s4_mask])
                s4_yaw_bins.append(gt_yb[s4_mask])
            else:
                s4_logits_available = False

    # Aggregate Slice 1
    s1_dp_all = np.concatenate(s1_dp_err) if s1_dp_err else np.empty(0, dtype=np.float32)
    s1_dy_all = np.concatenate(s1_dy_err) if s1_dy_err else np.empty(0, dtype=np.float32)
    s1_ang_all = np.concatenate(s1_ang_err) if s1_ang_err else np.empty(0, dtype=np.float32)
    s1_ft_all = np.concatenate(s1_fire_true) if s1_fire_true else np.empty(0, dtype=bool)
    s1_fp_all = np.concatenate(s1_fire_pred) if s1_fire_pred else np.empty(0, dtype=bool)
    s1_fire_stats = _binary_prf1(s1_ft_all, s1_fp_all)
    slice1_res = {
        "n_frames": int(len(s1_ang_all)),
        "n_duels": int(s1_n_duels),
        "aim_angular_error_deg": float(np.mean(s1_ang_all)) if len(s1_ang_all) > 0 else None,
        "pitch_mae_deg": float(np.mean(s1_dp_all)) if len(s1_dp_all) > 0 else None,
        "yaw_mae_deg": float(np.mean(s1_dy_all)) if len(s1_dy_all) > 0 else None,
        "target_dir_acc": float(s1_tdir_hits / s1_tdir_total) if s1_tdir_total > 0 else None,
        "yaw_dir_acc": float(s1_ydir_hits / s1_ydir_total) if s1_ydir_total > 0 else None,
        "n_target_dir_frames": int(s1_tdir_total),
        "n_yaw_dir_frames": int(s1_ydir_total),
        "fire_f1": s1_fire_stats["f1"],
        "fire_precision": s1_fire_stats["precision"],
        "fire_recall": s1_fire_stats["recall"],
        "time_to_first_shot_sec": float(np.mean(s1_ttfs)) if s1_ttfs else None,
        "time_to_first_shot_median_sec": float(np.median(s1_ttfs)) if s1_ttfs else None,
        "duel_shot_rate": float(s1_fired_duels / s1_n_duels) if s1_n_duels > 0 else None,
        "gt_time_to_first_shot_sec": float(np.mean(s1_gt_ttfs)) if s1_gt_ttfs else None,
        "gt_duel_shot_rate": float(s1_gt_fired_duels / s1_n_duels) if s1_n_duels > 0 else None,
    }

    # Aggregate Slice 2
    s2_ft_all = np.concatenate(s2_fire_true) if s2_fire_true else np.empty(0, dtype=bool)
    s2_fp_all = np.concatenate(s2_fire_pred) if s2_fire_pred else np.empty(0, dtype=bool)
    s2_fire_stats = _binary_prf1(s2_ft_all, s2_fp_all)
    slice2_res = {
        "n_frames": int(len(s2_ft_all)),
        "n_events": int(s2_n_events),
        "n_aim_on_bbox_frames": int(s2_bbox_total),
        "aim_on_bbox_rate": float(s2_bbox_hits / s2_bbox_total) if s2_bbox_total > 0 else None,
        "fire_f1": s2_fire_stats["f1"],
        "fire_precision": s2_fire_stats["precision"],
        "fire_recall": s2_fire_stats["recall"],
        "window_fire_recall": (
            float(s2_window_fired / s2_n_events) if s2_n_events > 0 else None
        ),
    }

    # Aggregate Slice 3
    s3_pt = np.concatenate(s3_plant_true) if s3_plant_true else np.empty(0, dtype=bool)
    s3_pp = np.concatenate(s3_plant_pred) if s3_plant_pred else np.empty(0, dtype=bool)
    s3_dt = np.concatenate(s3_defuse_true) if s3_defuse_true else np.empty(0, dtype=bool)
    s3_dp = np.concatenate(s3_defuse_pred) if s3_defuse_pred else np.empty(0, dtype=bool)
    p_stats = _binary_prf1(s3_pt, s3_pp)
    d_stats = _binary_prf1(s3_dt, s3_dp)
    comb_t = np.concatenate([s3_pt, s3_dt])
    comb_p = np.concatenate([s3_pp, s3_dp])
    c_stats = _binary_prf1(comb_t, comb_p)
    slice3_res = {
        "n_frames": int(len(comb_t)),
        "n_events": int(s3_plant_events + s3_defuse_events),
        "n_plant_frames": int(len(s3_pt)),
        "n_plant_events": int(s3_plant_events),
        "plant_f1": p_stats["f1"],
        "plant_precision": p_stats["precision"],
        "plant_recall": p_stats["recall"],
        "plant_accuracy": p_stats["accuracy"],
        "n_defuse_frames": int(len(s3_dt)),
        "n_defuse_events": int(s3_defuse_events),
        "defuse_f1": d_stats["f1"],
        "defuse_precision": d_stats["precision"],
        "defuse_recall": d_stats["recall"],
        "defuse_accuracy": d_stats["accuracy"],
        "objective_f1": c_stats["f1"],
        "objective_precision": c_stats["precision"],
        "objective_recall": c_stats["recall"],
        "objective_accuracy": c_stats["accuracy"],
    }

    # Aggregate Slice 4
    s4_bt_all = np.concatenate(s4_btn_true, axis=0) if s4_btn_true else np.empty((0, NUM_BUTTONS), dtype=bool)
    s4_bp_all = np.concatenate(s4_btn_pred, axis=0) if s4_btn_pred else np.empty((0, NUM_BUTTONS), dtype=bool)
    s4_dp_all = np.concatenate(s4_dp_err) if s4_dp_err else np.empty(0, dtype=np.float32)
    s4_dy_all = np.concatenate(s4_dy_err) if s4_dy_err else np.empty(0, dtype=np.float32)

    wasd_btn_f1: dict[str, float | None] = {}
    for bname in s4_cfg.wasd_buttons:
        bidx = BUTTON_INDEX[bname]
        st = _binary_prf1(s4_bt_all[:, bidx], s4_bp_all[:, bidx]) if len(s4_bt_all) > 0 else {"f1": None}
        wasd_btn_f1[bname] = st["f1"]

    mod_btn_f1: dict[str, float | None] = {}
    for bname in s4_cfg.modifier_buttons:
        bidx = BUTTON_INDEX[bname]
        st = _binary_prf1(s4_bt_all[:, bidx], s4_bp_all[:, bidx]) if len(s4_bt_all) > 0 else {"f1": None}
        mod_btn_f1[bname] = st["f1"]

    wasd_vals = [v for v in wasd_btn_f1.values() if v is not None]
    mod_vals = [v for v in mod_btn_f1.values() if v is not None]
    pitch_mae_4 = float(np.mean(s4_dp_all)) if len(s4_dp_all) > 0 else None
    yaw_mae_4 = float(np.mean(s4_dy_all)) if len(s4_dy_all) > 0 else None
    mouse_mae_4 = (
        0.5 * (pitch_mae_4 + yaw_mae_4)
        if (pitch_mae_4 is not None and yaw_mae_4 is not None)
        else None
    )

    if s4_logits_available and s4_pitch_logits and s4_yaw_logits:
        p_nll = _cross_entropy_nll(np.concatenate(s4_pitch_logits, axis=0), np.concatenate(s4_pitch_bins))
        y_nll = _cross_entropy_nll(np.concatenate(s4_yaw_logits, axis=0), np.concatenate(s4_yaw_bins))
        mouse_nll = (p_nll + y_nll) if (p_nll is not None and y_nll is not None) else None
    else:
        p_nll = None
        y_nll = None
        mouse_nll = None

    slice4_res = {
        "n_frames": int(len(s4_dp_all)),
        "wasd_f1": float(np.mean(wasd_vals)) if wasd_vals else None,
        "wasd_button_f1": wasd_btn_f1,
        "crouch_jump_walk_f1": float(np.mean(mod_vals)) if mod_vals else None,
        "modifier_button_f1": mod_btn_f1,
        "mouse_mae_deg": mouse_mae_4,
        "pitch_mae_deg": pitch_mae_4,
        "yaw_mae_deg": yaw_mae_4,
        "mouse_nll": mouse_nll,
        "pitch_nll": p_nll,
        "yaw_nll": y_nll,
    }

    return {
        "predictor": predictor.name,
        "n_rounds": int(len(eval_rounds)),
        "slices": {
            "active_duel": slice1_res,
            "damage_kill_initiation": slice2_res,
            "objective": slice3_res,
            "navigation": slice4_res,
        },
    }


# ---------------------------------------------------------------------------
# Pure-NumPy Tie-Aware ROC-AUC & Round-Clustered Bootstrap
# ---------------------------------------------------------------------------


def compute_roc_auc(
    y_true: np.ndarray | Sequence[float | int],
    y_score: np.ndarray | Sequence[float],
) -> float:
    """Compute tie-aware Mann-Whitney ROC-AUC in `np.float64` on CPU (returns `NaN` on single-class)."""
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    s = np.asarray(y_score, dtype=np.float64).reshape(-1)
    if y.shape != s.shape:
        raise ValueError(f"y_true and y_score must have matching shape, got {y.shape} vs {s.shape}")
    if len(y) == 0:
        return float("nan")
    if not np.isfinite(y).all():
        raise ValueError("y_true contains non-finite values")
    if not np.isfinite(s).all():
        raise ValueError("y_score contains non-finite values")

    y_bool = y > 0.5
    n_pos = int(y_bool.sum())
    n_neg = int(len(y_bool) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y_bool[order]

    diff_idx = np.flatnonzero(np.diff(s_sorted) != 0.0)
    starts = np.concatenate(([0], diff_idx + 1))
    ends = np.concatenate((diff_idx + 1, [len(s_sorted)]))
    avg_ranks = 0.5 * (starts.astype(np.float64) + 1.0 + ends.astype(np.float64))

    pos_cum = np.concatenate(([0], np.cumsum(y_sorted, dtype=np.int64)))
    group_pos = (pos_cum[ends] - pos_cum[starts]).astype(np.float64)
    pos_rank_sum = float(np.sum(group_pos * avg_ranks))
    auc = (pos_rank_sum - n_pos * (n_pos + 1.0) / 2.0) / (float(n_pos) * float(n_neg))
    return float(auc)


roc_auc_score_np = compute_roc_auc


@dataclass(frozen=True)
class _PreSortedAUCData:
    n_groups: int
    pos_g: np.ndarray
    pos_c: np.ndarray
    neg_g: np.ndarray
    neg_c: np.ndarray


def _prepare_presorted_auc(
    y_bool: np.ndarray,
    score: np.ndarray,
    cluster_idx: np.ndarray,
) -> _PreSortedAUCData:
    order = np.argsort(score, kind="mergesort")
    s_sorted = score[order]
    y_sorted = y_bool[order]
    c_sorted = cluster_idx[order]

    diff_idx = np.flatnonzero(np.diff(s_sorted) != 0.0)
    starts = np.concatenate(([0], diff_idx + 1))
    ends = np.concatenate((diff_idx + 1, [len(s_sorted)]))
    n_groups = len(starts)
    group_id = np.repeat(np.arange(n_groups, dtype=np.int64), ends - starts)

    pos_mask = y_sorted
    neg_mask = ~y_sorted
    return _PreSortedAUCData(
        n_groups=n_groups,
        pos_g=group_id[pos_mask],
        pos_c=c_sorted[pos_mask],
        neg_g=group_id[neg_mask],
        neg_c=c_sorted[neg_mask],
    )


def _weighted_auc_from_presorted(
    data: _PreSortedAUCData,
    cluster_weights: np.ndarray,
) -> float:
    w = cluster_weights.astype(np.float64, copy=False)
    pos_w = np.bincount(data.pos_g, weights=w[data.pos_c], minlength=data.n_groups)
    neg_w = np.bincount(data.neg_g, weights=w[data.neg_c], minlength=data.n_groups)
    tot_pos = float(pos_w.sum())
    tot_neg = float(neg_w.sum())
    if tot_pos <= 0.0 or tot_neg <= 0.0:
        return float("nan")
    cum_neg_below = np.cumsum(neg_w, dtype=np.float64) - neg_w
    u_stat = float(np.sum(pos_w * (cum_neg_below + 0.5 * neg_w)))
    return float(u_stat / (tot_pos * tot_neg))


def _factorize_clusters(round_ids: Sequence[Any] | np.ndarray) -> tuple[np.ndarray, int]:
    if isinstance(round_ids, np.ndarray) and np.issubdtype(round_ids.dtype, np.integer):
        _, inv = np.unique(round_ids, return_inverse=True)
        return inv.astype(np.int64), int(inv.max() + 1) if len(inv) > 0 else 0
    codes, uniques = pd.factorize(pd.Series(list(round_ids)), sort=False)
    return codes.astype(np.int64), int(len(uniques))


def round_clustered_bootstrap_auc_diff(
    y_true: np.ndarray | Sequence[float | int],
    score_a: np.ndarray | Sequence[float],
    score_b: np.ndarray | Sequence[float],
    round_ids: np.ndarray | Sequence[Any],
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
    ci_level: float = 0.95,
) -> dict[str, Any]:
    """Compute ROC-AUC for `score_a` vs `score_b` and round-clustered bootstrap CI on `AUC_a - AUC_b`."""
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    sa = np.asarray(score_a, dtype=np.float64).reshape(-1)
    sb = np.asarray(score_b, dtype=np.float64).reshape(-1)
    if not (y.shape == sa.shape == sb.shape):
        raise ValueError(
            f"Shape mismatch: y={y.shape}, score_a={sa.shape}, score_b={sb.shape}"
        )
    if len(round_ids) != len(y):
        raise ValueError(f"round_ids length {len(round_ids)} != y_true length {len(y)}")

    n_samples = len(y)
    if n_samples == 0:
        return {
            "auc_a": float("nan"),
            "auc_b": float("nan"),
            "auc_diff": float("nan"),
            "ci_low": None,
            "ci_high": None,
            "ci_excludes_zero": False,
            "n_samples": 0,
            "n_rounds": 0,
            "n_bootstrap": int(n_bootstrap),
            "n_valid_bootstrap": 0,
        }

    cluster_idx, n_rounds = _factorize_clusters(round_ids)
    auc_a = compute_roc_auc(y, sa)
    auc_b = compute_roc_auc(y, sb)
    auc_diff = float(auc_a - auc_b) if (math.isfinite(auc_a) and math.isfinite(auc_b)) else float("nan")

    if n_bootstrap <= 0 or n_rounds == 0 or not math.isfinite(auc_diff):
        return {
            "auc_a": auc_a,
            "auc_b": auc_b,
            "auc_diff": auc_diff,
            "ci_low": None,
            "ci_high": None,
            "ci_excludes_zero": False,
            "n_samples": int(n_samples),
            "n_rounds": int(n_rounds),
            "n_bootstrap": int(n_bootstrap),
            "n_valid_bootstrap": 0,
        }

    y_bool = y > 0.5
    prep_a = _prepare_presorted_auc(y_bool, sa, cluster_idx)
    prep_b = _prepare_presorted_auc(y_bool, sb, cluster_idx)

    rng = np.random.default_rng(int(seed))
    boot_diffs: list[float] = []
    for _ in range(int(n_bootstrap)):
        sampled_clusters = rng.integers(0, n_rounds, size=n_rounds)
        w = np.bincount(sampled_clusters, minlength=n_rounds)
        ba = _weighted_auc_from_presorted(prep_a, w)
        bb = _weighted_auc_from_presorted(prep_b, w)
        if math.isfinite(ba) and math.isfinite(bb):
            boot_diffs.append(ba - bb)

    n_valid = len(boot_diffs)
    if n_valid == 0:
        ci_low = None
        ci_high = None
        excludes_zero = False
    else:
        alpha = 1.0 - float(ci_level)
        arr = np.asarray(boot_diffs, dtype=np.float64)
        ci_low = float(np.quantile(arr, alpha / 2.0))
        ci_high = float(np.quantile(arr, 1.0 - alpha / 2.0))
        excludes_zero = bool((ci_low > 0.0) or (ci_high < 0.0))

    return {
        "auc_a": auc_a,
        "auc_b": auc_b,
        "auc_diff": auc_diff,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "ci_excludes_zero": excludes_zero,
        "n_samples": int(n_samples),
        "n_rounds": int(n_rounds),
        "n_bootstrap": int(n_bootstrap),
        "n_valid_bootstrap": int(n_valid),
    }


round_clustered_auc_bootstrap = round_clustered_bootstrap_auc_diff


def round_clustered_bootstrap_mean_diff(
    pos_values: np.ndarray | Sequence[float],
    pos_round_ids: np.ndarray | Sequence[Any],
    neg_values: np.ndarray | Sequence[float],
    neg_round_ids: np.ndarray | Sequence[Any],
    *,
    all_round_ids: Sequence[Any] | None = None,
    n_bootstrap: int = 2000,
    seed: int = 42,
    ci_level: float = 0.95,
    alternative: str = "greater",
) -> dict[str, Any]:
    """Round-clustered bootstrap CI and p-value for `mean(pos_values) - mean(neg_values)`."""
    pv = np.asarray(pos_values, dtype=np.float64).reshape(-1)
    nv = np.asarray(neg_values, dtype=np.float64).reshape(-1)
    if len(pv) != len(pos_round_ids):
        raise ValueError("pos_values and pos_round_ids length mismatch")
    if len(nv) != len(neg_round_ids):
        raise ValueError("neg_values and neg_round_ids length mismatch")

    mean_pos = float(np.mean(pv)) if len(pv) > 0 else float("nan")
    mean_neg = float(np.mean(nv)) if len(nv) > 0 else float("nan")
    if len(pv) == 0 or len(nv) == 0:
        return {
            "mean_pos": mean_pos,
            "mean_neg": mean_neg,
            "mean_diff": float("nan"),
            "ci_low": None,
            "ci_high": None,
            "p_value": float("nan"),
            "n_pos": int(len(pv)),
            "n_neg": int(len(nv)),
            "n_rounds": 0,
            "n_bootstrap": int(n_bootstrap),
            "n_valid_bootstrap": 0,
        }

    if not (np.isfinite(pv).all() and np.isfinite(nv).all()):
        raise ValueError("pos_values and neg_values must be finite")

    mean_diff = float(mean_pos - mean_neg)

    if all_round_ids is not None:
        universe = list(dict.fromkeys(all_round_ids))
    else:
        universe = list(dict.fromkeys([*pos_round_ids, *neg_round_ids]))
    rid_to_idx = {rid: idx for idx, rid in enumerate(universe)}
    for rid in pos_round_ids:
        if rid not in rid_to_idx:
            rid_to_idx[rid] = len(rid_to_idx)
    for rid in neg_round_ids:
        if rid not in rid_to_idx:
            rid_to_idx[rid] = len(rid_to_idx)

    n_rounds = len(rid_to_idx)
    pos_c = np.array([rid_to_idx[rid] for rid in pos_round_ids], dtype=np.int64)
    neg_c = np.array([rid_to_idx[rid] for rid in neg_round_ids], dtype=np.int64)

    sum_pos = np.bincount(pos_c, weights=pv, minlength=n_rounds).astype(np.float64)
    cnt_pos = np.bincount(pos_c, minlength=n_rounds).astype(np.float64)
    sum_neg = np.bincount(neg_c, weights=nv, minlength=n_rounds).astype(np.float64)
    cnt_neg = np.bincount(neg_c, minlength=n_rounds).astype(np.float64)

    if n_bootstrap <= 0 or n_rounds == 0:
        return {
            "mean_pos": mean_pos,
            "mean_neg": mean_neg,
            "mean_diff": mean_diff,
            "ci_low": None,
            "ci_high": None,
            "p_value": None,
            "n_pos": int(len(pv)),
            "n_neg": int(len(nv)),
            "n_rounds": int(n_rounds),
            "n_bootstrap": int(n_bootstrap),
            "n_valid_bootstrap": 0,
        }

    rng = np.random.default_rng(int(seed))
    boot_diffs: list[float] = []
    for _ in range(int(n_bootstrap)):
        sampled = rng.integers(0, n_rounds, size=n_rounds)
        w = np.bincount(sampled, minlength=n_rounds).astype(np.float64)
        denom_p = float(np.dot(w, cnt_pos))
        denom_n = float(np.dot(w, cnt_neg))
        if denom_p > 0.0 and denom_n > 0.0:
            mp = float(np.dot(w, sum_pos)) / denom_p
            mn = float(np.dot(w, sum_neg)) / denom_n
            boot_diffs.append(mp - mn)

    n_valid = len(boot_diffs)
    if n_valid == 0:
        return {
            "mean_pos": mean_pos,
            "mean_neg": mean_neg,
            "mean_diff": mean_diff,
            "ci_low": None,
            "ci_high": None,
            "p_value": float("nan"),
            "n_pos": int(len(pv)),
            "n_neg": int(len(nv)),
            "n_rounds": int(n_rounds),
            "n_bootstrap": int(n_bootstrap),
            "n_valid_bootstrap": 0,
        }

    arr = np.asarray(boot_diffs, dtype=np.float64)
    alpha = 1.0 - float(ci_level)
    ci_low = float(np.quantile(arr, alpha / 2.0))
    ci_high = float(np.quantile(arr, 1.0 - alpha / 2.0))

    if alternative == "greater":
        p_val = float((1 + int(np.sum(arr <= 0.0))) / (1 + n_valid))
    elif alternative == "less":
        p_val = float((1 + int(np.sum(arr >= 0.0))) / (1 + n_valid))
    elif alternative == "two-sided":
        p_gt = float((1 + int(np.sum(arr <= 0.0))) / (1 + n_valid))
        p_lt = float((1 + int(np.sum(arr >= 0.0))) / (1 + n_valid))
        p_val = float(min(1.0, 2.0 * min(p_gt, p_lt)))
    else:
        raise ValueError(f"Unsupported alternative: {alternative!r}")

    return {
        "mean_pos": mean_pos,
        "mean_neg": mean_neg,
        "mean_diff": mean_diff,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value": p_val,
        "n_pos": int(len(pv)),
        "n_neg": int(len(nv)),
        "n_rounds": int(n_rounds),
        "n_bootstrap": int(n_bootstrap),
        "n_valid_bootstrap": int(n_valid),
    }


round_clustered_diff_bootstrap = round_clustered_bootstrap_mean_diff


# ---------------------------------------------------------------------------
# Critic Evaluation Suite (`evaluate_critic`)
# ---------------------------------------------------------------------------


def _progress_bucket_mask(progress: np.ndarray, name: str, bounds: tuple[float, float]) -> np.ndarray:
    lo, hi = float(bounds[0]), float(bounds[1])
    if name == "overall":
        return np.ones(len(progress), dtype=bool)
    if name in ("le_0_5", "le_0_25") or lo <= 0.0:
        return (progress >= lo) & (progress <= hi)
    return (progress > lo) & (progress <= hi)


def _compute_pooled_sd_and_cohens_d(
    pos_vals: np.ndarray, neg_vals: np.ndarray
) -> tuple[float, float]:
    n1, n2 = len(pos_vals), len(neg_vals)
    if n1 == 0 or n2 == 0 or (n1 + n2) <= 2:
        return float("nan"), float("nan")
    var1 = float(np.var(pos_vals, ddof=1)) if n1 > 1 else 0.0
    var2 = float(np.var(neg_vals, ddof=1)) if n2 > 1 else 0.0
    pooled_var = ((n1 - 1) * var1 + (n2 - 1) * var2) / float(n1 + n2 - 2)
    pooled_sd = float(math.sqrt(max(0.0, pooled_var)))
    if pooled_sd <= 0.0:
        return 0.0, float("nan")
    cohens_d = float((np.mean(pos_vals) - np.mean(neg_vals)) / pooled_sd)
    return pooled_sd, cohens_d


def _compute_ece_10bin(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    if len(y_true) == 0:
        return float("nan")
    ece = 0.0
    n = float(len(y_true))
    for b in range(10):
        lo = b * 0.1
        hi = (b + 1) * 0.1
        mask = (y_prob >= lo) & (y_prob <= hi) if b == 9 else (y_prob >= lo) & (y_prob < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (float(cnt) / n) * abs(
                float(np.mean(y_true[mask])) - float(np.mean(y_prob[mask]))
            )
    return float(ece)


def _safe_pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return float("nan")
    sx = float(np.std(x))
    sy = float(np.std(y))
    if sx <= 1e-12 or sy <= 1e-12:
        return float("nan")
    return float(np.corrcoef(x.astype(np.float64), y.astype(np.float64))[0, 1])


def _compute_team_calibration_slice(
    y_true: np.ndarray,
    v_prob: np.ndarray | None,
    v_ret: np.ndarray | None,
    g_team: np.ndarray,
) -> dict[str, Any]:
    n = int(len(y_true))
    if n == 0:
        return {
            "n_ticks": 0,
            "v_prob_mean": None,
            "ct_win_mean": None,
            "v_prob_bias": None,
            "brier_score": None,
            "log_loss": None,
            "ece_10bin": None,
            "v_team_ret_mean": None,
            "g_team_mean": None,
            "v_team_ret_bias": None,
            "corr_v_ret_g_team": None,
        }
    y_f = y_true.astype(np.float64, copy=False)
    g_f = g_team.astype(np.float64, copy=False)
    out: dict[str, Any] = {
        "n_ticks": n,
        "ct_win_mean": float(np.mean(y_f)),
        "g_team_mean": float(np.mean(g_f)),
    }
    if v_prob is not None and len(v_prob) == n:
        p_f = np.clip(v_prob.astype(np.float64, copy=False), 1e-6, 1.0 - 1e-6)
        out["v_prob_mean"] = float(np.mean(v_prob))
        out["v_prob_bias"] = float(np.mean(v_prob) - np.mean(y_f))
        out["brier_score"] = float(np.mean((v_prob.astype(np.float64) - y_f) ** 2))
        out["log_loss"] = float(-np.mean(y_f * np.log(p_f) + (1.0 - y_f) * np.log(1.0 - p_f)))
        out["ece_10bin"] = _compute_ece_10bin(y_f, v_prob.astype(np.float64))
    else:
        out["v_prob_mean"] = None
        out["v_prob_bias"] = None
        out["brier_score"] = None
        out["log_loss"] = None
        out["ece_10bin"] = None
    if v_ret is not None and len(v_ret) == n:
        r_f = v_ret.astype(np.float64, copy=False)
        out["v_team_ret_mean"] = float(np.mean(r_f))
        out["v_team_ret_bias"] = float(np.mean(r_f) - np.mean(g_f))
        out["corr_v_ret_g_team"] = _safe_pearson_corr(r_f, g_f)
    else:
        out["v_team_ret_mean"] = None
        out["v_team_ret_bias"] = None
        out["corr_v_ret_g_team"] = None
    return out


def _compute_mc_returns_for_eval_round(
    er: EvalRoundData,
    *,
    gamma: float,
    n_step: int,
    rewards_config: RewardConfig,
    tick_stride: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute CT `G_team_mc`, alive-truncated `G_ego_mc`, and alive-truncated `G_ego_n`."""
    ct_rew, t_rew, ct_team_rew, _ = compute_eval_round_rewards(
        er, rewards_config=rewards_config, tick_stride=tick_stride
    )
    k_len = len(er.ticks)
    done_b = np.asarray(er.done, dtype=bool)

    g_team_mc = np.zeros(k_len, dtype=np.float32)
    run_t = 0.0
    for k in range(k_len - 1, -1, -1):
        cont = 0.0 if bool(done_b[k]) else gamma
        run_t = float(ct_team_rew[k]) + cont * run_t
        g_team_mc[k] = np.float32(run_t)

    def _ego_mc_and_n(rew: np.ndarray, alive: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        g_mc = np.zeros((k_len, 5), dtype=np.float32)
        for s in range(5):
            run = 0.0
            for k in range(k_len - 1, -1, -1):
                if not bool(alive[k, s]):
                    run = 0.0
                    continue
                cont = (
                    0.0
                    if (bool(done_b[k]) or k + 1 >= k_len or not bool(alive[k + 1, s]))
                    else gamma
                )
                run = float(rew[k, s]) + cont * run
                g_mc[k, s] = np.float32(run)

        g_n = np.zeros((k_len, 5), dtype=np.float32)
        alive_prefix = alive.copy()
        not_done_prefix = np.ones(k_len, dtype=bool)
        pow_g = 1.0
        for j in range(max(1, int(n_step))):
            vlen = k_len - j
            if vlen <= 0:
                break
            if j > 0:
                not_done_prefix[:vlen] &= ~done_b[j - 1 : k_len - 1]
                alive_prefix[:vlen] &= alive[j:] & not_done_prefix[:vlen, None]
            g_n[:vlen] += np.where(alive_prefix[:vlen], pow_g * rew[j:], 0.0).astype(np.float32)
            pow_g *= gamma
        return g_mc, g_n

    ct_ego_mc, ct_ego_n = _ego_mc_and_n(ct_rew, er.ct_mask & er.ct_alive)
    t_ego_mc, t_ego_n = _ego_mc_and_n(t_rew, er.t_mask & er.t_alive)
    return g_team_mc, ct_ego_mc, t_ego_mc, ct_ego_n, t_ego_n


def _collect_advantage_rows(
    eval_rounds: Sequence[EvalRoundData],
    cfg: EvalStage1Config,
) -> dict[str, Any]:
    stride = int(cfg.tick_stride)
    adv_win = int(cfg.critic_eval.advantage_window_ticks)

    adv_own_team: list[np.ndarray] = []
    adv_own_mask: list[np.ndarray] = []
    adv_opp_team: list[np.ndarray] = []
    adv_opp_mask: list[np.ndarray] = []
    adv_global: list[np.ndarray] = []
    adv_slot_idx: list[np.ndarray] = []
    adv_pitch_bin: list[np.ndarray] = []
    adv_yaw_bin: list[np.ndarray] = []
    adv_buttons: list[np.ndarray] = []
    adv_weapon_cls: list[np.ndarray] = []
    adv_is_hk: list[bool] = []
    adv_is_wd: list[bool] = []
    adv_rid: list[int] = []

    overlap_total = 0
    round_cluster_ids: list[int] = []

    for r_idx, er in enumerate(eval_rounds):
        k_len = len(er.ticks)
        if k_len == 0:
            continue
        round_cluster_ids.append(r_idx)

        if cfg.critic_eval.mask_dead_players:
            ct_eval_mask = er.ct_mask & er.ct_alive
            t_eval_mask = er.t_mask & er.t_alive
        else:
            ct_eval_mask = er.ct_mask
            t_eval_mask = er.t_mask

        valid_alive = er.player_alive & (er.player_slot >= 0) & (er.player_slot < 5)
        hk_events = _extract_hit_kill_events(er, hit_events=cfg.whiff.hit_events)
        whiffs, deaths = _extract_whiff_and_death_events(er, cfg)

        pre_hk_mask = np.zeros((k_len, 10), dtype=bool)
        for ev_tick, att, _vic in hk_events:
            pre_hk_mask[:, att] |= (
                _pre_event_tick_mask(er.ticks, ev_tick, adv_win, stride) & valid_alive[:, att]
            )

        pre_wd_mask = np.zeros((k_len, 10), dtype=bool)
        for ev_tick, pid in whiffs:
            pre_wd_mask[:, pid] |= (
                _pre_event_tick_mask(er.ticks, ev_tick, adv_win, stride) & valid_alive[:, pid]
            )
        for ev_tick, pid in deaths:
            pre_wd_mask[:, pid] |= (
                _pre_event_tick_mask(er.ticks, ev_tick, adv_win, stride) & valid_alive[:, pid]
            )

        overlap_total += int(np.sum(pre_hk_mask & pre_wd_mask))
        if cfg.whiff.exclude_hit_kill_from_whiff:
            pre_wd_mask = pre_wd_mask & (~pre_hk_mask)

        eval_union = pre_hk_mask | pre_wd_mask
        if eval_union.any():
            ks, pids = np.nonzero(eval_union)
            for k_i, p_i in zip(ks, pids, strict=True):
                slot = int(er.player_slot[k_i, p_i])
                is_ct = bool(er.player_is_ct[k_i, p_i])
                if is_ct:
                    adv_own_team.append(er.ct_features_norm[k_i])
                    adv_own_mask.append(ct_eval_mask[k_i])
                    adv_opp_team.append(er.t_features_norm[k_i])
                    adv_opp_mask.append(t_eval_mask[k_i])
                    adv_global.append(er.global_ct_norm[k_i])
                    act = er.ct_actions
                else:
                    adv_own_team.append(er.t_features_norm[k_i])
                    adv_own_mask.append(t_eval_mask[k_i])
                    adv_opp_team.append(er.ct_features_norm[k_i])
                    adv_opp_mask.append(ct_eval_mask[k_i])
                    adv_global.append(er.global_t_norm[k_i])
                    act = er.t_actions

                adv_slot_idx.append(np.int64(slot))
                adv_pitch_bin.append(np.int64(act["pitch_bin"][k_i, slot]))
                adv_yaw_bin.append(np.int64(act["yaw_bin"][k_i, slot]))
                adv_buttons.append(act["buttons"][k_i, slot])
                adv_weapon_cls.append(np.int64(act["weapon_class"][k_i, slot]))
                adv_is_hk.append(bool(pre_hk_mask[k_i, p_i]))
                adv_is_wd.append(bool(pre_wd_mask[k_i, p_i]))
                adv_rid.append(r_idx)

    n_adv = len(adv_rid)
    if n_adv == 0:
        return {
            "n_adv": 0,
            "overlap_total": int(overlap_total),
            "round_cluster_ids": round_cluster_ids,
        }

    return {
        "n_adv": n_adv,
        "own_arr": np.stack(adv_own_team, axis=0).astype(np.float32, copy=False),
        "own_m_arr": np.stack(adv_own_mask, axis=0).astype(bool, copy=False),
        "opp_arr": np.stack(adv_opp_team, axis=0).astype(np.float32, copy=False),
        "opp_m_arr": np.stack(adv_opp_mask, axis=0).astype(bool, copy=False),
        "glob_arr": np.stack(adv_global, axis=0).astype(np.float32, copy=False),
        "slot_arr": np.asarray(adv_slot_idx, dtype=np.int64),
        "pb_arr": np.asarray(adv_pitch_bin, dtype=np.int64),
        "yb_arr": np.asarray(adv_yaw_bin, dtype=np.int64),
        "btn_arr": np.stack(adv_buttons, axis=0).astype(np.float32, copy=False),
        "wc_arr": np.asarray(adv_weapon_cls, dtype=np.int64),
        "is_hk": np.asarray(adv_is_hk, dtype=bool),
        "is_wd": np.asarray(adv_is_wd, dtype=bool),
        "adv_rid": np.asarray(adv_rid, dtype=np.int64),
        "overlap_total": int(overlap_total),
        "round_cluster_ids": round_cluster_ids,
    }


def _score_advantage_rows(
    critic: SetIQLCritic,
    adv_rows: dict[str, Any],
    *,
    dev: torch.device,
    bs: int,
    use_target: bool,
    action_perm: np.ndarray | None = None,
) -> np.ndarray:
    n_adv = int(adv_rows.get("n_adv", 0))
    if n_adv == 0:
        return np.empty(0, dtype=np.float32)

    pb_arr = adv_rows["pb_arr"]
    yb_arr = adv_rows["yb_arr"]
    btn_arr = adv_rows["btn_arr"]
    wc_arr = adv_rows["wc_arr"]
    if action_perm is not None:
        pb_arr = pb_arr[action_perm]
        yb_arr = yb_arr[action_perm]
        btn_arr = btn_arr[action_perm]
        wc_arr = wc_arr[action_perm]

    a_chunks: list[np.ndarray] = []
    for start in range(0, n_adv, bs):
        end = min(n_adv, start + bs)
        ego_act_t = {
            "pitch_bin": torch.from_numpy(pb_arr[start:end]).to(device=dev, dtype=torch.long),
            "yaw_bin": torch.from_numpy(yb_arr[start:end]).to(device=dev, dtype=torch.long),
            "buttons": torch.from_numpy(btn_arr[start:end]).to(device=dev, dtype=torch.float32),
            "weapon_class": torch.from_numpy(wc_arr[start:end]).to(device=dev, dtype=torch.long),
        }
        a_out = critic.advantage(
            torch.from_numpy(adv_rows["own_arr"][start:end]).to(device=dev, dtype=torch.float32),
            torch.from_numpy(adv_rows["own_m_arr"][start:end]).to(device=dev, dtype=torch.bool),
            torch.from_numpy(adv_rows["opp_arr"][start:end]).to(device=dev, dtype=torch.float32),
            torch.from_numpy(adv_rows["opp_m_arr"][start:end]).to(device=dev, dtype=torch.bool),
            torch.from_numpy(adv_rows["glob_arr"][start:end]).to(device=dev, dtype=torch.float32),
            torch.from_numpy(adv_rows["slot_arr"][start:end]).to(device=dev, dtype=torch.long),
            ego_act_t,
            use_target=use_target,
        )
        a_chunks.append(a_out.detach().cpu().to(dtype=torch.float32).numpy())
    return np.concatenate(a_chunks, axis=0)


def _summarize_advantage_values(
    adv_values: np.ndarray,
    adv_rows: dict[str, Any],
    *,
    nb: int,
    sd: int,
    ci: float,
    alternative: str,
) -> dict[str, Any]:
    round_cluster_ids = adv_rows["round_cluster_ids"]
    overlap_total = int(adv_rows["overlap_total"])
    if len(adv_values) > 0:
        hk_mask_arr = adv_rows["is_hk"]
        wd_mask_arr = adv_rows["is_wd"]
        rid_adv_arr = adv_rows["adv_rid"]
        hk_vals = adv_values[hk_mask_arr]
        hk_rids = rid_adv_arr[hk_mask_arr]
        wd_vals = adv_values[wd_mask_arr]
        wd_rids = rid_adv_arr[wd_mask_arr]
        adv_stats = round_clustered_bootstrap_mean_diff(
            hk_vals,
            hk_rids,
            wd_vals,
            wd_rids,
            all_round_ids=round_cluster_ids,
            n_bootstrap=nb,
            seed=sd,
            ci_level=ci,
            alternative=alternative,
        )
        pooled_sd, cohens_d = _compute_pooled_sd_and_cohens_d(hk_vals, wd_vals)
    else:
        adv_stats = {
            "mean_pos": float("nan"),
            "mean_neg": float("nan"),
            "mean_diff": float("nan"),
            "ci_low": None,
            "ci_high": None,
            "p_value": float("nan"),
            "n_pos": 0,
            "n_neg": 0,
            "n_rounds": len(round_cluster_ids),
            "n_valid_bootstrap": 0,
        }
        pooled_sd = float("nan")
        cohens_d = float("nan")

    p_val = adv_stats["p_value"]
    p_lt_0_01 = bool(p_val is not None and math.isfinite(p_val) and p_val < 0.01)
    return {
        "mean_hit_kill": adv_stats["mean_pos"],
        "mean_whiff_death": adv_stats["mean_neg"],
        "mean_diff": adv_stats["mean_diff"],
        "pooled_sd": pooled_sd,
        "cohens_d": cohens_d,
        "ci_low": adv_stats["ci_low"],
        "ci_high": adv_stats["ci_high"],
        "p_value": p_val,
        "p_lt_0_01": p_lt_0_01,
        "n_hit_kill_ticks": int(adv_stats["n_pos"]),
        "n_whiff_death_ticks": int(adv_stats["n_neg"]),
        "overlap_count": overlap_total,
        "n_rounds": int(adv_stats["n_rounds"]),
        "n_valid_bootstrap": int(adv_stats["n_valid_bootstrap"]),
    }


def evaluate_critic(
    critic: SetIQLCritic,
    eval_rounds: Sequence[EvalRoundData],
    *,
    config: EvalStage1Config | None = None,
    device: torch.device | str | None = None,
    batch_size: int | None = None,
    n_bootstrap: int | None = None,
    seed: int | None = None,
    ci_level: float | None = None,
    gamma: float | None = None,
    rewards_config: RewardConfig | None = None,
    _adv_rows: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate CT-side `V_team` vs 3-feature heuristic ROC-AUC, calibration, and `A_ego` separation."""
    cfg = config or EvalStage1Config()
    bs = int(batch_size if batch_size is not None else cfg.mps.eval_batch_size)
    nb = int(n_bootstrap if n_bootstrap is not None else cfg.bootstrap.n_bootstrap)
    sd = int(seed if seed is not None else cfg.bootstrap.seed)
    ci = float(ci_level if ci_level is not None else cfg.bootstrap.ci_level)
    eff_gamma = float(
        gamma if gamma is not None else getattr(getattr(critic, "config", None), "gamma", 0.995)
    )
    rw_cfg = rewards_config or RewardConfig()
    stride = int(cfg.tick_stride)

    if device is None:
        dev = pick_device()
    else:
        dev = torch.device(device)
        if dev.type == "mps":
            configure_mps_watermarks(
                cfg.mps.high_watermark_ratio, cfg.mps.low_watermark_ratio
            )

    critic = critic.to(dev)
    was_training = critic.training
    critic.eval()

    use_dual_v = (
        type(critic).value is SetIQLCritic.value
        and hasattr(critic, "value_logits")
        and hasattr(critic.v_net, "forward_all")
    )

    all_y: list[np.ndarray] = []
    all_v: list[np.ndarray] = []
    all_v_prob: list[np.ndarray] = []
    all_v_ret: list[np.ndarray] = []
    all_g_team: list[np.ndarray] = []
    all_h: list[np.ndarray] = []
    all_prog: list[np.ndarray] = []
    all_rid: list[np.ndarray] = []

    adv_rows = _adv_rows if _adv_rows is not None else _collect_advantage_rows(eval_rounds, cfg)
    round_cluster_ids = adv_rows["round_cluster_ids"]

    try:
        with torch.no_grad():
            for r_idx, er in enumerate(eval_rounds):
                k_len = len(er.ticks)
                if k_len == 0:
                    continue

                if cfg.critic_eval.mask_dead_players:
                    ct_eval_mask = er.ct_mask & er.ct_alive
                    t_eval_mask = er.t_mask & er.t_alive
                else:
                    ct_eval_mask = er.ct_mask
                    t_eval_mask = er.t_mask

                v_chunks: list[np.ndarray] = []
                vp_chunks: list[np.ndarray] = []
                vr_chunks: list[np.ndarray] = []
                for start in range(0, k_len, bs):
                    end = min(k_len, start + bs)
                    ct_t = torch.from_numpy(
                        np.ascontiguousarray(er.ct_features_norm[start:end], dtype=np.float32)
                    ).to(device=dev, dtype=torch.float32)
                    ct_m = torch.from_numpy(
                        np.ascontiguousarray(ct_eval_mask[start:end], dtype=bool)
                    ).to(device=dev, dtype=torch.bool)
                    t_t = torch.from_numpy(
                        np.ascontiguousarray(er.t_features_norm[start:end], dtype=np.float32)
                    ).to(device=dev, dtype=torch.float32)
                    t_m = torch.from_numpy(
                        np.ascontiguousarray(t_eval_mask[start:end], dtype=bool)
                    ).to(device=dev, dtype=torch.bool)
                    g_t = torch.from_numpy(
                        np.ascontiguousarray(er.global_ct_norm[start:end], dtype=np.float32)
                    ).to(device=dev, dtype=torch.float32)
                    if use_dual_v:
                        v_logit, v_ret = critic.v_net.forward_all(ct_t, ct_m, t_t, t_m, g_t)
                        v_prob = torch.sigmoid(v_logit)
                        v_chunks.append(v_logit.detach().cpu().to(dtype=torch.float32).numpy())
                        vp_chunks.append(v_prob.detach().cpu().to(dtype=torch.float32).numpy())
                        vr_chunks.append(v_ret.detach().cpu().to(dtype=torch.float32).numpy())
                    else:
                        v_out = critic.value(ct_t, ct_m, t_t, t_m, g_t)
                        v_chunks.append(v_out.detach().cpu().to(dtype=torch.float32).numpy())

                all_v.append(np.concatenate(v_chunks, axis=0))
                if use_dual_v:
                    all_v_prob.append(np.concatenate(vp_chunks, axis=0))
                    all_v_ret.append(np.concatenate(vr_chunks, axis=0))

                _, _, ct_team_rew, _ = compute_eval_round_rewards(
                    er, rewards_config=rw_cfg, tick_stride=stride
                )
                done_b = np.asarray(er.done, dtype=bool)
                g_tmc = np.zeros(k_len, dtype=np.float32)
                run_t = 0.0
                for k in range(k_len - 1, -1, -1):
                    cont = 0.0 if bool(done_b[k]) else eff_gamma
                    run_t = float(ct_team_rew[k]) + cont * run_t
                    g_tmc[k] = np.float32(run_t)
                all_g_team.append(g_tmc)

                all_h.append(np.asarray(er.heuristic_score, dtype=np.float32))
                all_prog.append(np.asarray(er.progress, dtype=np.float32))
                all_y.append(np.full(k_len, float(er.ct_win), dtype=np.float32))
                all_rid.append(np.full(k_len, r_idx, dtype=np.int64))

            adv_values = _score_advantage_rows(
                critic,
                adv_rows,
                dev=dev,
                bs=bs,
                use_target=cfg.critic_eval.advantage_use_target,
            )
    finally:
        critic.train(was_training)

    mem_info = device_memory_mb(dev)

    if not all_v:
        empty_buckets = {
            bname: {
                "auc_critic": float("nan"),
                "auc_heuristic": float("nan"),
                "auc_diff": float("nan"),
                "ci_low": None,
                "ci_high": None,
                "ci_excludes_zero": False,
                "n_ticks": 0,
                "n_rounds": 0,
                "n_pos_ticks": 0,
                "n_neg_ticks": 0,
                "n_valid_bootstrap": 0,
            }
            for bname in cfg.progress.buckets
        }
        empty_cal = _compute_team_calibration_slice(
            np.empty(0, dtype=np.float32), None, None, np.empty(0, dtype=np.float32)
        )
        return {
            "val_auc_le_0_5": None,
            "buckets": empty_buckets,
            "advantage_separation": {
                "mean_hit_kill": float("nan"),
                "mean_whiff_death": float("nan"),
                "mean_diff": float("nan"),
                "pooled_sd": float("nan"),
                "cohens_d": float("nan"),
                "ci_low": None,
                "ci_high": None,
                "p_value": float("nan"),
                "p_lt_0_01": False,
                "n_hit_kill_ticks": 0,
                "n_whiff_death_ticks": 0,
                "overlap_count": int(adv_rows["overlap_total"]),
                "n_rounds": 0,
                "n_valid_bootstrap": 0,
            },
            "calibration": {
                "gamma": eff_gamma,
                "overall": empty_cal,
                "le_0_5": empty_cal,
                **{k: empty_cal[k] for k in (
                    "v_prob_mean",
                    "ct_win_mean",
                    "v_prob_bias",
                    "brier_score",
                    "log_loss",
                    "ece_10bin",
                    "v_team_ret_mean",
                    "g_team_mean",
                    "v_team_ret_bias",
                    "corr_v_ret_g_team",
                )},
            },
            "device": str(dev),
            "memory_mb": mem_info,
            "n_rounds": 0,
            "n_ticks": 0,
        }

    y_all = np.concatenate(all_y, axis=0)
    v_all = np.concatenate(all_v, axis=0)
    h_all = np.concatenate(all_h, axis=0)
    p_all = np.concatenate(all_prog, axis=0)
    rid_all = np.concatenate(all_rid, axis=0)
    g_team_all = np.concatenate(all_g_team, axis=0)
    v_prob_all = np.concatenate(all_v_prob, axis=0) if all_v_prob else None
    v_ret_all = np.concatenate(all_v_ret, axis=0) if all_v_ret else None

    buckets_out: dict[str, dict[str, Any]] = {}
    for b_idx, (bname, bounds) in enumerate(cfg.progress.buckets.items()):
        bmask = _progress_bucket_mask(p_all, bname, bounds)
        yb = y_all[bmask]
        vb = v_all[bmask]
        hb = h_all[bmask]
        rb = rid_all[bmask]
        res = round_clustered_bootstrap_auc_diff(
            yb,
            vb,
            hb,
            rb,
            n_bootstrap=nb,
            seed=sd + b_idx,
            ci_level=ci,
        )
        n_pos_t = int(np.sum(yb > 0.5))
        n_neg_t = int(len(yb) - n_pos_t)
        buckets_out[bname] = {
            "auc_critic": res["auc_a"],
            "auc_heuristic": res["auc_b"],
            "auc_diff": res["auc_diff"],
            "ci_low": res["ci_low"],
            "ci_high": res["ci_high"],
            "ci_excludes_zero": res["ci_excludes_zero"],
            "n_ticks": int(len(yb)),
            "n_rounds": int(res["n_rounds"]),
            "n_pos_ticks": n_pos_t,
            "n_neg_ticks": n_neg_t,
            "n_valid_bootstrap": int(res["n_valid_bootstrap"]),
        }

    le_0_5_auc = buckets_out.get("le_0_5", {}).get("auc_critic", float("nan"))
    val_auc_le_0_5 = (
        float(le_0_5_auc) if (le_0_5_auc is not None and math.isfinite(le_0_5_auc)) else None
    )

    advantage_sep = _summarize_advantage_values(
        adv_values,
        adv_rows,
        nb=nb,
        sd=sd + 100,
        ci=ci,
        alternative=cfg.bootstrap.alternative,
    )

    le05_mask = _progress_bucket_mask(p_all, "le_0_5", cfg.progress.buckets.get("le_0_5", (0.0, 0.5)))
    cal_overall = _compute_team_calibration_slice(y_all, v_prob_all, v_ret_all, g_team_all)
    cal_le05 = _compute_team_calibration_slice(
        y_all[le05_mask],
        v_prob_all[le05_mask] if v_prob_all is not None else None,
        v_ret_all[le05_mask] if v_ret_all is not None else None,
        g_team_all[le05_mask],
    )
    calibration_out: dict[str, Any] = {
        "gamma": eff_gamma,
        "overall": cal_overall,
        "le_0_5": cal_le05,
        **{
            k: cal_overall[k]
            for k in (
                "v_prob_mean",
                "ct_win_mean",
                "v_prob_bias",
                "brier_score",
                "log_loss",
                "ece_10bin",
                "v_team_ret_mean",
                "g_team_mean",
                "v_team_ret_bias",
                "corr_v_ret_g_team",
            )
        },
    }

    return {
        "val_auc_le_0_5": val_auc_le_0_5,
        "buckets": buckets_out,
        "advantage_separation": advantage_sep,
        "calibration": calibration_out,
        "device": str(dev),
        "memory_mb": mem_info,
        "n_rounds": int(len(round_cluster_ids)),
        "n_ticks": int(len(y_all)),
    }


def evaluate_critic_diagnostics(
    critic: SetIQLCritic,
    eval_rounds: Sequence[EvalRoundData],
    *,
    config: EvalStage1Config | None = None,
    device: torch.device | str | None = None,
    batch_size: int | None = None,
    n_bootstrap: int | None = None,
    seed: int | None = None,
    ci_level: float | None = None,
    gamma: float | None = None,
    n_step: int | None = None,
    rewards_config: RewardConfig | None = None,
) -> dict[str, Any]:
    """Run Gates A (shuffled-action control), B (5-bucket ROC-AUC), and C (MC calibration) on eval rounds."""
    cfg = config or EvalStage1Config()
    bs = int(batch_size if batch_size is not None else cfg.mps.eval_batch_size)
    nb = int(n_bootstrap if n_bootstrap is not None else cfg.bootstrap.n_bootstrap)
    sd = int(seed if seed is not None else cfg.bootstrap.seed)
    ci = float(ci_level if ci_level is not None else cfg.bootstrap.ci_level)
    eff_gamma = float(
        gamma if gamma is not None else getattr(getattr(critic, "config", None), "gamma", 0.995)
    )
    eff_n_step = int(
        n_step if n_step is not None else getattr(getattr(critic, "config", None), "n_step", 8)
    )
    rw_cfg = rewards_config or RewardConfig()

    if device is None:
        dev = pick_device()
    else:
        dev = torch.device(device)
        if dev.type == "mps":
            configure_mps_watermarks(
                cfg.mps.high_watermark_ratio, cfg.mps.low_watermark_ratio
            )

    adv_rows = _collect_advantage_rows(eval_rounds, cfg)
    critic_eval = evaluate_critic(
        critic,
        eval_rounds,
        config=cfg,
        device=dev,
        batch_size=bs,
        n_bootstrap=nb,
        seed=sd,
        ci_level=ci,
        gamma=eff_gamma,
        rewards_config=rw_cfg,
        _adv_rows=adv_rows,
    )

    critic = critic.to(dev)
    was_training = critic.training
    critic.eval()

    ego_v_list: list[np.ndarray] = []
    ego_g_mc_list: list[np.ndarray] = []
    ego_g_n_list: list[np.ndarray] = []
    ego_prog_list: list[np.ndarray] = []

    try:
        with torch.no_grad():
            n_adv = int(adv_rows.get("n_adv", 0))
            if n_adv > 0:
                rng = np.random.default_rng(sd + 777)
                action_perm = rng.permutation(n_adv)
                shuf_adv_vals = _score_advantage_rows(
                    critic,
                    adv_rows,
                    dev=dev,
                    bs=bs,
                    use_target=cfg.critic_eval.advantage_use_target,
                    action_perm=action_perm,
                )
            else:
                shuf_adv_vals = np.empty(0, dtype=np.float32)

            # Collect alive ego rows for Gate C V_ego calibration
            buf_own: list[np.ndarray] = []
            buf_own_m: list[np.ndarray] = []
            buf_opp: list[np.ndarray] = []
            buf_opp_m: list[np.ndarray] = []
            buf_glob: list[np.ndarray] = []
            buf_slot: list[np.ndarray] = []
            buf_count = 0

            def _flush_ego_buf() -> None:
                nonlocal buf_count
                if buf_count == 0:
                    return
                own_arr = np.concatenate(buf_own, axis=0)
                own_m_arr = np.concatenate(buf_own_m, axis=0)
                opp_arr = np.concatenate(buf_opp, axis=0)
                opp_m_arr = np.concatenate(buf_opp_m, axis=0)
                glob_arr = np.concatenate(buf_glob, axis=0)
                slot_arr = np.concatenate(buf_slot, axis=0)
                for s_i in range(0, len(slot_arr), bs):
                    e_i = min(len(slot_arr), s_i + bs)
                    ve = critic.ego_value(
                        torch.from_numpy(own_arr[s_i:e_i]).to(device=dev, dtype=torch.float32),
                        torch.from_numpy(own_m_arr[s_i:e_i]).to(device=dev, dtype=torch.bool),
                        torch.from_numpy(opp_arr[s_i:e_i]).to(device=dev, dtype=torch.float32),
                        torch.from_numpy(opp_m_arr[s_i:e_i]).to(device=dev, dtype=torch.bool),
                        torch.from_numpy(glob_arr[s_i:e_i]).to(device=dev, dtype=torch.float32),
                        torch.from_numpy(slot_arr[s_i:e_i]).to(device=dev, dtype=torch.long),
                    )
                    ego_v_list.append(ve.detach().cpu().to(dtype=torch.float32).numpy())
                buf_own.clear()
                buf_own_m.clear()
                buf_opp.clear()
                buf_opp_m.clear()
                buf_glob.clear()
                buf_slot.clear()
                buf_count = 0

            for er in eval_rounds:
                k_len = len(er.ticks)
                if k_len == 0:
                    continue
                if cfg.critic_eval.mask_dead_players:
                    ct_eval_mask = er.ct_mask & er.ct_alive
                    t_eval_mask = er.t_mask & er.t_alive
                else:
                    ct_eval_mask = er.ct_mask
                    t_eval_mask = er.t_mask

                _, ct_ego_mc, t_ego_mc, ct_ego_n, t_ego_n = _compute_mc_returns_for_eval_round(
                    er,
                    gamma=eff_gamma,
                    n_step=eff_n_step,
                    rewards_config=rw_cfg,
                    tick_stride=int(cfg.tick_stride),
                )

                for is_ct, alive_m, f_own, m_own, f_opp, m_opp, g_arr, g_mc, g_n in (
                    (
                        True,
                        er.ct_mask & er.ct_alive,
                        er.ct_features_norm,
                        ct_eval_mask,
                        er.t_features_norm,
                        t_eval_mask,
                        er.global_ct_norm,
                        ct_ego_mc,
                        ct_ego_n,
                    ),
                    (
                        False,
                        er.t_mask & er.t_alive,
                        er.t_features_norm,
                        t_eval_mask,
                        er.ct_features_norm,
                        ct_eval_mask,
                        er.global_t_norm,
                        t_ego_mc,
                        t_ego_n,
                    ),
                ):
                    _ = is_ct
                    ks, slots = np.nonzero(alive_m)
                    if len(ks) == 0:
                        continue
                    buf_own.append(f_own[ks].astype(np.float32, copy=False))
                    buf_own_m.append(m_own[ks].astype(bool, copy=False))
                    buf_opp.append(f_opp[ks].astype(np.float32, copy=False))
                    buf_opp_m.append(m_opp[ks].astype(bool, copy=False))
                    buf_glob.append(g_arr[ks].astype(np.float32, copy=False))
                    buf_slot.append(slots.astype(np.int64, copy=False))
                    ego_g_mc_list.append(g_mc[ks, slots].astype(np.float32, copy=False))
                    ego_g_n_list.append(g_n[ks, slots].astype(np.float32, copy=False))
                    ego_prog_list.append(er.progress[ks].astype(np.float32, copy=False))
                    buf_count += len(ks)
                    if buf_count >= bs * 8:
                        _flush_ego_buf()
            _flush_ego_buf()
    finally:
        critic.train(was_training)

    shuf_sep = _summarize_advantage_values(
        shuf_adv_vals,
        adv_rows,
        nb=nb,
        sd=sd + 200,
        ci=ci,
        alternative=cfg.bootstrap.alternative,
    )
    real_sep = critic_eval["advantage_separation"]

    real_d = real_sep.get("cohens_d")
    shuf_d = shuf_sep.get("cohens_d")
    real_diff = real_sep.get("mean_diff")
    shuf_diff = shuf_sep.get("mean_diff")
    real_ok = (
        bool(real_sep.get("p_lt_0_01", False))
        and real_d is not None
        and math.isfinite(real_d)
        and real_d > 0.0
        and real_diff is not None
        and math.isfinite(real_diff)
    )
    shuf_ok = (
        shuf_d is not None
        and math.isfinite(shuf_d)
        and shuf_diff is not None
        and math.isfinite(shuf_diff)
    )
    real_exceeds_shuffled = bool(real_ok and shuf_ok and (real_d > shuf_d) and (real_diff > shuf_diff))

    gate_a = {
        "real_actions": real_sep,
        "shuffled_actions": shuf_sep,
        "real_exceeds_shuffled": real_exceeds_shuffled,
        "passed": real_exceeds_shuffled,
    }

    le05 = critic_eval["buckets"].get("le_0_5", {})
    le05_diff = le05.get("auc_diff")
    gate_b = {
        "val_auc_le_0_5": critic_eval.get("val_auc_le_0_5"),
        "buckets": critic_eval["buckets"],
        "le_0_5_auc_diff": le05_diff,
        "le_0_5_ci_low": le05.get("ci_low"),
        "le_0_5_ci_high": le05.get("ci_high"),
        "le_0_5_ci_excludes_zero": bool(le05.get("ci_excludes_zero", False)),
        "passed": bool(
            le05.get("ci_excludes_zero", False)
            and le05_diff is not None
            and math.isfinite(le05_diff)
            and le05_diff > 0.0
        ),
    }

    def _ego_cal_slice(mask: np.ndarray | None = None) -> dict[str, Any]:
        if not ego_v_list:
            return {
                "n_ego_rows": 0,
                "v_ego_mean": None,
                "v_ego_std": None,
                "g_ego_mc_mean": None,
                "g_ego_mc_std": None,
                "v_ego_minus_g_ego_mc": None,
                "corr_v_ego_g_ego_mc": None,
                "g_ego_n_mean": None,
                "v_ego_minus_g_ego_n": None,
                "corr_v_ego_g_ego_n": None,
            }
        ve = np.concatenate(ego_v_list, axis=0)
        gmc = np.concatenate(ego_g_mc_list, axis=0)
        gn = np.concatenate(ego_g_n_list, axis=0)
        if mask is not None:
            ve = ve[mask]
            gmc = gmc[mask]
            gn = gn[mask]
        if len(ve) == 0:
            return {
                "n_ego_rows": 0,
                "v_ego_mean": None,
                "v_ego_std": None,
                "g_ego_mc_mean": None,
                "g_ego_mc_std": None,
                "v_ego_minus_g_ego_mc": None,
                "corr_v_ego_g_ego_mc": None,
                "g_ego_n_mean": None,
                "v_ego_minus_g_ego_n": None,
                "corr_v_ego_g_ego_n": None,
            }
        ve_f = ve.astype(np.float64, copy=False)
        gmc_f = gmc.astype(np.float64, copy=False)
        gn_f = gn.astype(np.float64, copy=False)
        return {
            "n_ego_rows": int(len(ve_f)),
            "v_ego_mean": float(np.mean(ve_f)),
            "v_ego_std": float(np.std(ve_f)),
            "g_ego_mc_mean": float(np.mean(gmc_f)),
            "g_ego_mc_std": float(np.std(gmc_f)),
            "v_ego_minus_g_ego_mc": float(np.mean(ve_f) - np.mean(gmc_f)),
            "corr_v_ego_g_ego_mc": _safe_pearson_corr(ve_f, gmc_f),
            "g_ego_n_mean": float(np.mean(gn_f)),
            "v_ego_minus_g_ego_n": float(np.mean(ve_f) - np.mean(gn_f)),
            "corr_v_ego_g_ego_n": _safe_pearson_corr(ve_f, gn_f),
        }

    ego_prog_all = np.concatenate(ego_prog_list, axis=0) if ego_prog_list else np.empty(0, dtype=np.float32)
    ego_le05_mask = (
        _progress_bucket_mask(ego_prog_all, "le_0_5", cfg.progress.buckets.get("le_0_5", (0.0, 0.5)))
        if len(ego_prog_all) > 0
        else None
    )
    ego_cal_overall = _ego_cal_slice(None)
    ego_cal_le05 = _ego_cal_slice(ego_le05_mask)

    v_prob_bias = critic_eval["calibration"].get("v_prob_bias")
    v_ret_bias = critic_eval["calibration"].get("v_team_ret_bias")
    v_ego_bias = ego_cal_overall.get("v_ego_minus_g_ego_mc")
    gate_c_passed = bool(
        v_prob_bias is not None
        and math.isfinite(v_prob_bias)
        and abs(v_prob_bias) < 0.05
        and v_ret_bias is not None
        and math.isfinite(v_ret_bias)
        and abs(v_ret_bias) < 0.15
        and v_ego_bias is not None
        and math.isfinite(v_ego_bias)
        and abs(v_ego_bias) < 0.15
    )

    gate_c = {
        "gamma": eff_gamma,
        "n_step": eff_n_step,
        "v_team": critic_eval["calibration"],
        "v_ego": {
            "overall": ego_cal_overall,
            "le_0_5": ego_cal_le05,
        },
        "passed": gate_c_passed,
    }

    return {
        "gate_a_shuffled_control": gate_a,
        "gate_b_roc_auc": gate_b,
        "gate_c_mc_calibration": gate_c,
        "all_gates_passed": bool(gate_a["passed"] and gate_b["passed"] and gate_c["passed"]),
        "critic_eval": critic_eval,
        "device": critic_eval["device"],
        "memory_mb": device_memory_mb(dev),
        "n_rounds": critic_eval["n_rounds"],
        "n_ticks": critic_eval["n_ticks"],
    }


# ---------------------------------------------------------------------------
# Report Sanitization & Atomic JSON/Markdown Writer
# ---------------------------------------------------------------------------


def _sanitize_for_json(obj: Any) -> Any:
    if obj is None:
        return None
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_for_json(obj.tolist())
    if torch.is_tensor(obj):
        return _sanitize_for_json(obj.detach().cpu().tolist())
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    return str(obj)


def _fmt_num(val: Any, digits: int = 4) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        f = float(val)
        return "null" if not math.isfinite(f) else f"{f:.{digits}f}"
    return str(val)


def _format_eval_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = ["# Stage 1 Offline Evaluation Report", ""]
    if "split" in report:
        lines.append(f"- Split: `{report['split']}`")
    if report.get("hf_revision"):
        lines.append(f"- HF revision: `{report['hf_revision']}`")
    if "n_matches" in report:
        lines.append(f"- Matches evaluated: `{report['n_matches']}`")
    if "n_rounds" in report:
        lines.append(f"- Rounds evaluated: `{report['n_rounds']}`")

    # Critic section (either nested under `critic` or top-level `buckets`)
    critic_sec = report.get("critic") if isinstance(report.get("critic"), dict) else None
    if critic_sec is None and "buckets" in report:
        critic_sec = report

    if critic_sec is not None:
        lines.extend(["", "## Critic vs. Heuristic ROC-AUC"])
        if "device" in critic_sec:
            mem = critic_sec.get("memory_mb", {})
            lines.append(
                f"- Device: `{critic_sec['device']}` | driver_mb=`{_fmt_num(mem.get('driver_mb'), 2)}` | allocated_mb=`{_fmt_num(mem.get('allocated_mb'), 2)}`"
            )
        lines.append(f"- `val_auc_le_0_5`: `{_fmt_num(critic_sec.get('val_auc_le_0_5'))}`")
        lines.extend(
            [
                "",
                "| Bucket | N Ticks | N Rounds | AUC Critic | AUC Heuristic | AUC Diff | 95% CI | Excludes 0 |",
                "|---|---:|---:|---:|---:|---:|---|---|",
            ]
        )
        for bname, bstats in critic_sec.get("buckets", {}).items():
            ci_str = f"[{_fmt_num(bstats.get('ci_low'))}, {_fmt_num(bstats.get('ci_high'))}]"
            lines.append(
                f"| `{bname}` | {bstats.get('n_ticks', 0)} | {bstats.get('n_rounds', 0)} | "
                f"{_fmt_num(bstats.get('auc_critic'))} | {_fmt_num(bstats.get('auc_heuristic'))} | "
                f"{_fmt_num(bstats.get('auc_diff'))} | {ci_str} | {bstats.get('ci_excludes_zero', False)} |"
            )

        adv = critic_sec.get("advantage_separation", {})
        if adv:
            lines.extend(["", "## Advantage Separation (`pre_hit_kill` vs `pre_whiff_death`)"])
            ci_str = f"[{_fmt_num(adv.get('ci_low'))}, {_fmt_num(adv.get('ci_high'))}]"
            lines.extend(
                [
                    f"- Mean pre-hit/kill advantage: `{_fmt_num(adv.get('mean_hit_kill'))}` (`n={adv.get('n_hit_kill_ticks', 0)}`)",
                    f"- Mean pre-whiff/death advantage: `{_fmt_num(adv.get('mean_whiff_death'))}` (`n={adv.get('n_whiff_death_ticks', 0)}`)",
                    f"- Mean difference: `{_fmt_num(adv.get('mean_diff'))}` | Cohen's d: `{_fmt_num(adv.get('cohens_d'))}` | 95% CI: `{ci_str}`",
                    f"- One-sided bootstrap p-value: `{_fmt_num(adv.get('p_value'), 6)}` (`p < 0.01`: `{adv.get('p_lt_0_01', False)}`)",
                    f"- Pre-event overlap count: `{adv.get('overlap_count', 0)}`",
                ]
            )

        cal = critic_sec.get("calibration", {})
        if isinstance(cal, dict) and cal.get("v_prob_mean") is not None:
            lines.extend(["", "## Calibration (`V_team`)"])
            lines.extend(
                [
                    f"- `v_prob_mean`: `{_fmt_num(cal.get('v_prob_mean'))}` vs `ct_win_mean`: `{_fmt_num(cal.get('ct_win_mean'))}` (bias=`{_fmt_num(cal.get('v_prob_bias'))}`)",
                    f"- `brier_score`: `{_fmt_num(cal.get('brier_score'))}` | `log_loss`: `{_fmt_num(cal.get('log_loss'))}` | `ece_10bin`: `{_fmt_num(cal.get('ece_10bin'))}`",
                    f"- `v_team_ret_mean`: `{_fmt_num(cal.get('v_team_ret_mean'))}` vs `g_team_mean`: `{_fmt_num(cal.get('g_team_mean'))}` (bias=`{_fmt_num(cal.get('v_team_ret_bias'))}`, corr=`{_fmt_num(cal.get('corr_v_ret_g_team'))}`)",
                ]
            )

    diag = report.get("diagnostics")
    if isinstance(diag, dict):
        gate_a = diag.get("gate_a_shuffled_control")
        if isinstance(gate_a, dict):
            lines.extend(
                [
                    "",
                    "## Gate A: Shuffled-Action Advantage Separation",
                    f"- `passed`: `{gate_a.get('passed', False)}` | `real_exceeds_shuffled`: `{gate_a.get('real_exceeds_shuffled', False)}`",
                    "",
                    "| Action Mode | Mean Hit/Kill | Mean Whiff/Death | Mean Diff | Cohen's d | 95% CI | p-value |",
                    "|---|---:|---:|---:|---:|---|---:|",
                ]
            )
            for mode_key in ("real_actions", "shuffled_actions"):
                mstats = gate_a.get(mode_key)
                if isinstance(mstats, dict):
                    ci_str = f"[{_fmt_num(mstats.get('ci_low'))}, {_fmt_num(mstats.get('ci_high'))}]"
                    lines.append(
                        f"| `{mode_key}` | {_fmt_num(mstats.get('mean_hit_kill'))} | "
                        f"{_fmt_num(mstats.get('mean_whiff_death'))} | {_fmt_num(mstats.get('mean_diff'))} | "
                        f"{_fmt_num(mstats.get('cohens_d'))} | {ci_str} | {_fmt_num(mstats.get('p_value'), 6)} |"
                    )

        gate_c = diag.get("gate_c_mc_calibration")
        if isinstance(gate_c, dict):
            lines.extend(
                [
                    "",
                    "## Gate C: Monte Carlo Calibration",
                    f"- `passed`: `{gate_c.get('passed', False)}` | `gamma`: `{_fmt_num(gate_c.get('gamma'), 3)}` | `n_step`: `{gate_c.get('n_step')}`",
                ]
            )
            v_team_cal = gate_c.get("v_team")
            if isinstance(v_team_cal, dict):
                lines.extend(
                    [
                        "",
                        "### `V_team` Calibration",
                        "| Slice | v_prob_mean | ct_win_mean | v_prob_bias | brier_score | log_loss | ece_10bin | v_team_ret_mean | g_team_mean | v_team_ret_bias | corr_v_ret_g_team |",
                        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                    ]
                )
                for skey in ("overall", "le_0_5"):
                    sstats = v_team_cal.get(skey)
                    if isinstance(sstats, dict):
                        lines.append(
                            f"| `{skey}` | {_fmt_num(sstats.get('v_prob_mean'))} | "
                            f"{_fmt_num(sstats.get('ct_win_mean'))} | {_fmt_num(sstats.get('v_prob_bias'))} | "
                            f"{_fmt_num(sstats.get('brier_score'))} | {_fmt_num(sstats.get('log_loss'))} | "
                            f"{_fmt_num(sstats.get('ece_10bin'))} | {_fmt_num(sstats.get('v_team_ret_mean'))} | "
                            f"{_fmt_num(sstats.get('g_team_mean'))} | {_fmt_num(sstats.get('v_team_ret_bias'))} | "
                            f"{_fmt_num(sstats.get('corr_v_ret_g_team'))} |"
                        )

            v_ego_cal = gate_c.get("v_ego")
            if isinstance(v_ego_cal, dict):
                lines.extend(
                    [
                        "",
                        "### `V_ego` Calibration",
                        "| Slice | n_ego_rows | v_ego_mean | g_ego_mc_mean | v_ego_minus_g_ego_mc | corr_v_ego_g_ego_mc | g_ego_n_mean |",
                        "|---|---:|---:|---:|---:|---:|---:|",
                    ]
                )
                for skey in ("overall", "le_0_5"):
                    sstats = v_ego_cal.get(skey)
                    if isinstance(sstats, dict):
                        lines.append(
                            f"| `{skey}` | {sstats.get('n_ego_rows', 0)} | "
                            f"{_fmt_num(sstats.get('v_ego_mean'))} | {_fmt_num(sstats.get('g_ego_mc_mean'))} | "
                            f"{_fmt_num(sstats.get('v_ego_minus_g_ego_mc'))} | {_fmt_num(sstats.get('corr_v_ego_g_ego_mc'))} | "
                            f"{_fmt_num(sstats.get('g_ego_n_mean'))} |"
                        )

    ref_notes = report.get("reference_notes")
    if isinstance(ref_notes, dict) and ref_notes:
        lines.extend(["", "## Heuristic Reference Notes"])
        for ref_key, ref_vals in ref_notes.items():
            if isinstance(ref_vals, dict):
                parts = [
                    f"{k}={_fmt_num(v)}" if isinstance(v, (int, float)) and not isinstance(v, bool) else f"{k}={v}"
                    for k, v in ref_vals.items()
                ]
                lines.append(f"- `{ref_key}`: " + ", ".join(parts))
            else:
                lines.append(f"- `{ref_key}`: {ref_vals}")

    # Action benchmark section (single `slices` or dict `predictors`/`action_benchmarks`)
    action_blocks: list[tuple[str, dict[str, Any]]] = []
    if isinstance(report.get("predictors"), dict):
        for pname, pdata in report["predictors"].items():
            if isinstance(pdata, dict) and "slices" in pdata:
                action_blocks.append((str(pname), pdata["slices"]))
    elif isinstance(report.get("action_benchmarks"), dict):
        for pname, pdata in report["action_benchmarks"].items():
            if isinstance(pdata, dict) and "slices" in pdata:
                action_blocks.append((str(pname), pdata["slices"]))
    elif isinstance(report.get("slices"), dict):
        action_blocks.append((str(report.get("predictor", "predictor")), report["slices"]))

    if action_blocks:
        lines.extend(["", "## 4-Slice Offline Action Benchmarks"])
        for pname, sl in action_blocks:
            lines.extend(["", f"### Predictor: `{pname}`"])
            s1 = sl.get("active_duel", {})
            s2 = sl.get("damage_kill_initiation", {})
            s3 = sl.get("objective", {})
            s4 = sl.get("navigation", {})
            lines.extend(
                [
                    "| Slice | N Frames | Primary Metrics |",
                    "|---|---:|---|",
                    f"| Active Duel | {s1.get('n_frames', 0)} | aim_err={_fmt_num(s1.get('aim_angular_error_deg'))} deg, target_dir_acc={_fmt_num(s1.get('target_dir_acc'))}, fire_f1={_fmt_num(s1.get('fire_f1'))}, ttfs={_fmt_num(s1.get('time_to_first_shot_sec'))}s, shot_rate={_fmt_num(s1.get('duel_shot_rate'))} |",
                    f"| Damage/Kill Init | {s2.get('n_frames', 0)} | aim_on_bbox={_fmt_num(s2.get('aim_on_bbox_rate'))}, fire_f1={_fmt_num(s2.get('fire_f1'))}, fire_recall={_fmt_num(s2.get('fire_recall'))}, win_recall={_fmt_num(s2.get('window_fire_recall'))} |",
                    f"| Objective | {s3.get('n_frames', 0)} | obj_f1={_fmt_num(s3.get('objective_f1'))}, plant_f1={_fmt_num(s3.get('plant_f1'))}, defuse_f1={_fmt_num(s3.get('defuse_f1'))} |",
                    f"| Navigation | {s4.get('n_frames', 0)} | wasd_f1={_fmt_num(s4.get('wasd_f1'))}, mod_f1={_fmt_num(s4.get('crouch_jump_walk_f1'))}, mouse_mae={_fmt_num(s4.get('mouse_mae_deg'))} deg, mouse_nll={_fmt_num(s4.get('mouse_nll'))} |",
                ]
            )

    lines.append("")
    return "\n".join(lines)


def _atomic_write_text(path: Path, content: str) -> None:
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
            encoding="utf-8",
        ) as fh:
            tmp_path = fh.name
            fh.write(content)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path is not None and os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def write_eval_report(
    report: dict[str, Any],
    out_dir: str | Path,
    prefix: str = "eval_report",
) -> tuple[Path, Path]:
    """Atomically write strict RFC 8259 JSON (`NaN`/`Inf` -> `null`) and Markdown reports."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    sanitized = _sanitize_for_json(report)
    json_str = json.dumps(sanitized, indent=2, allow_nan=False) + "\n"
    md_str = _format_eval_markdown(sanitized)

    json_path = target_dir / f"{prefix}.json"
    md_path = target_dir / f"{prefix}.md"
    _atomic_write_text(json_path, json_str)
    _atomic_write_text(md_path, md_str)
    return json_path, md_path
