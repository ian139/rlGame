"""Parquet-only 16 Hz trajectory builder, dense rewards, train norm stats, and Stage 1 datasets."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from cs2rl.data.hub import CounterStrikeHub
from cs2rl.data.schema import (
    BUTTON_NAMES,
    DEMO_TICK_RATE,
    NUM_BUTTONS,
    SOURCE_HEIGHT,
    SOURCE_WIDTH,
    pack_buttons,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from cs2rl.models.action_space import ActionSpace

MAP_NAMES: tuple[str, ...] = (
    "de_ancient",
    "de_anubis",
    "de_cache",
    "de_dust2",
    "de_inferno",
    "de_mirage",
    "de_nuke",
    "de_overpass",
)
_MAP_TO_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(MAP_NAMES)}

PARQUET_PLAYER_FEATURE_NAMES: tuple[str, ...] = (
    # Orientation (4, unscaled trig)
    "sin_pitch",
    "cos_pitch",
    "sin_yaw",
    "cos_yaw",
    # Position & velocity (7, continuous)
    "pos_x",
    "pos_y",
    "pos_z",
    "vel_x",
    "vel_y",
    "vel_z",
    "speed",
    # Movement / aim state (5)
    "grounded",
    "duck_amount",
    "is_scoped",
    "zoom_level",
    "is_reloading",
    # Ammo (3)
    "ammo_clip",
    "ammo_reserve",
    "ammo_reserve_present",
    # Vitals & economy (10)
    "player_alive",
    "health",
    "armor_value",
    "has_helmet",
    "has_defuser",
    "has_bomb",
    "balance",
    "flash_duration",
    "took_fire_damage",
    "kills",
    # Active weapon family (8)
    "wpn_none",
    "wpn_rifle",
    "wpn_sniper",
    "wpn_smg_shotgun",
    "wpn_pistol",
    "wpn_knife",
    "wpn_util_c4",
    "active_weapon_class_norm",
    # Inventory flags (5)
    "inv_has_rifle_or_smg",
    "inv_has_sniper",
    "inv_has_flash",
    "inv_has_smoke",
    "inv_has_he_or_molo",
)
PLAYER_FEATURE_DIM: int = len(PARQUET_PLAYER_FEATURE_NAMES)
_P_IDX: dict[str, int] = {name: idx for idx, name in enumerate(PARQUET_PLAYER_FEATURE_NAMES)}

_PLAYER_UNSCALED_NAMES: frozenset[str] = frozenset(
    {
        "sin_pitch",
        "cos_pitch",
        "sin_yaw",
        "cos_yaw",
        "grounded",
        "is_scoped",
        "is_reloading",
        "ammo_reserve_present",
        "player_alive",
        "has_helmet",
        "has_defuser",
        "has_bomb",
        "took_fire_damage",
        "wpn_none",
        "wpn_rifle",
        "wpn_sniper",
        "wpn_smg_shotgun",
        "wpn_pistol",
        "wpn_knife",
        "wpn_util_c4",
        "inv_has_rifle_or_smg",
        "inv_has_sniper",
        "inv_has_flash",
        "inv_has_smoke",
        "inv_has_he_or_molo",
    }
)
PLAYER_UNSCALED_MASK: np.ndarray = np.array(
    [name in _PLAYER_UNSCALED_NAMES for name in PARQUET_PLAYER_FEATURE_NAMES],
    dtype=bool,
)

PARQUET_GLOBAL_FEATURE_NAMES: tuple[str, ...] = (
    # Perspective & bomb state (8)
    "own_is_ct",
    "bomb_planted",
    "time_since_plant_sec",
    "bomb_pos_x",
    "bomb_pos_y",
    "bomb_pos_z",
    "bomb_site_a",
    "bomb_site_b",
    # Round timing & counts (11)
    "round_time_elapsed_sec",
    "own_alive_count",
    "opp_alive_count",
    "alive_diff",
    "own_hp_total",
    "opp_hp_total",
    "hp_diff",
    "own_score",
    "opp_score",
    "own_has_defuser_count",
    "own_has_bomb",
    # Map identity (8)
    *(f"map_{m}" for m in MAP_NAMES),
)
GLOBAL_FEATURE_DIM: int = len(PARQUET_GLOBAL_FEATURE_NAMES)
_G_IDX: dict[str, int] = {name: idx for idx, name in enumerate(PARQUET_GLOBAL_FEATURE_NAMES)}

_GLOBAL_UNSCALED_NAMES: frozenset[str] = frozenset(
    {
        "own_is_ct",
        "bomb_planted",
        "bomb_site_a",
        "bomb_site_b",
        "own_has_bomb",
        *(f"map_{m}" for m in MAP_NAMES),
    }
)
GLOBAL_UNSCALED_MASK: np.ndarray = np.array(
    [name in _GLOBAL_UNSCALED_NAMES for name in PARQUET_GLOBAL_FEATURE_NAMES],
    dtype=bool,
)

_RIFLE_IDS: frozenset[int] = frozenset({7, 16, 60, 10, 13, 8, 39})
_SNIPER_IDS: frozenset[int] = frozenset({9, 40})
_SMG_SHOTGUN_IDS: frozenset[int] = frozenset({17, 34, 33, 23, 24, 19, 26, 25, 27, 29, 35, 28, 14})
_PISTOL_IDS: frozenset[int] = frozenset({1, 4, 61, 32, 36, 30, 3, 2, 63, 64, 31})
_KNIFE_IDS: frozenset[int] = frozenset({42, 59})
_UTIL_C4_IDS: frozenset[int] = frozenset({43, 44, 45, 46, 47, 48, 49})
_HE_MOLO_IDS: frozenset[int] = frozenset({44, 46, 48})
# Weapons that fire bullets (rifles, snipers, SMGs/shotguns, pistols incl. Zeus).
FIREARM_IDS: frozenset[int] = _RIFLE_IDS | _SNIPER_IDS | _SMG_SHOTGUN_IDS | _PISTOL_IDS

_STATE_PROJECTED_COLS: tuple[str, ...] = (
    "tick",
    "player_id",
    "round_idx",
    "pitch",
    "yaw",
    "pos_x",
    "pos_y",
    "pos_z",
    "vel_x",
    "vel_y",
    "vel_z",
    "grounded",
    "duck_amount",
    "active_weapon_id",
    "inventory_ids",
    "is_scoped",
    "zoom_level",
    "is_reloading",
    "ammo_clip",
    "ammo_reserve",
    "player_alive",
    "health",
    "armor_value",
    "has_helmet",
    "has_defuser",
    "has_bomb",
    "balance",
    "flash_duration",
    "took_fire_damage",
    "team_num",
    "t_score",
    "ct_score",
    "kills",
)

_ACTION_PROJECTED_COLS: tuple[str, ...] = (
    "tick",
    "player_id",
    "round_idx",
    "delta_pitch",
    "delta_yaw",
    *BUTTON_NAMES,
    "weapon_select",
)


def _get_action_space(action_space: ActionSpace | None = None) -> ActionSpace:
    if action_space is not None:
        return action_space
    from cs2rl.models.action_space import ActionSpace as _ActionSpace

    return _ActionSpace()


@dataclass(frozen=True)
class RewardConfig:
    """Dense combat, objective, and terminal reward weights."""

    ego_damage: float = 0.005
    ego_damage_taken: float = -0.0025
    team_damage: float = 0.001
    team_damage_taken: float = -0.0005
    ego_kill: float = 1.0
    ego_assist: float = 0.3
    ego_death: float = -1.0
    team_kill: float = 0.25
    team_death: float = -0.25
    ego_plant: float = 0.75
    team_plant: float = 0.25
    opp_plant: float = -0.25
    ego_defuse: float = 1.0
    team_defuse: float = 0.35
    opp_defuse: float = -0.35
    round_win: float = 1.5
    round_loss: float = -1.5
    step_penalty: float = 0.0


@dataclass(frozen=True)
class TrajectoryBuildConfig:
    """Configuration for Parquet-only 16 Hz trajectory extraction."""

    tick_stride: int = 4
    require_10_players: bool = True
    include_visibility: bool = False
    cache_dtype: str = "float32"
    rewards: RewardConfig = field(default_factory=RewardConfig)


@dataclass(frozen=True)
class RoundInfo:
    """Validated live round boundary extracted from events.parquet."""

    round_idx: int
    round_freeze_end: int
    round_end: int
    winner: str
    reason: str


@dataclass
class RoundTrajectory:
    """16 Hz team-grouped trajectory tensors for a single live round."""

    match_id: str
    map_name: str
    round_idx: int
    round_freeze_end: int
    round_end: int
    winner: str
    reason: str
    ct_win: float
    ticks: np.ndarray
    done: np.ndarray
    progress: np.ndarray
    heuristic_score: np.ndarray
    ct_features: np.ndarray
    t_features: np.ndarray
    ct_mask: np.ndarray
    t_mask: np.ndarray
    ct_alive: np.ndarray
    t_alive: np.ndarray
    ct_player_ids: np.ndarray
    t_player_ids: np.ndarray
    global_ct: np.ndarray
    t_has_bomb: np.ndarray
    ct_rewards: np.ndarray
    t_rewards: np.ndarray
    ct_delta_pitch: np.ndarray
    ct_delta_yaw: np.ndarray
    ct_buttons_mask: np.ndarray
    ct_weapon_select: np.ndarray
    ct_pitch_bin: np.ndarray
    ct_yaw_bin: np.ndarray
    ct_weapon_class: np.ndarray
    t_delta_pitch: np.ndarray
    t_delta_yaw: np.ndarray
    t_buttons_mask: np.ndarray
    t_weapon_select: np.ndarray
    t_pitch_bin: np.ndarray
    t_yaw_bin: np.ndarray
    t_weapon_class: np.ndarray
    ct_enemy_visible: np.ndarray | None = None
    t_enemy_visible: np.ndarray | None = None
    ct_team_rewards: np.ndarray | None = None
    t_team_rewards: np.ndarray | None = None


@dataclass
class MatchTrajectory:
    """All valid live rounds extracted from a match's Parquet tables."""

    match_id: str
    map_name: str
    split: str
    rounds: list[RoundTrajectory]


@dataclass
class EvalRoundData:
    """Normalized tensors, raw action targets, visibility, and events for M2 offline eval."""

    match_id: str
    map_name: str
    round_idx: int
    round_freeze_end: int
    round_end: int
    winner: str
    reason: str
    ct_win: float
    ticks: np.ndarray
    done: np.ndarray
    progress: np.ndarray
    heuristic_score: np.ndarray
    ct_features_norm: np.ndarray
    t_features_norm: np.ndarray
    ct_mask: np.ndarray
    t_mask: np.ndarray
    ct_alive: np.ndarray
    t_alive: np.ndarray
    global_ct_norm: np.ndarray
    global_t_norm: np.ndarray
    ct_player_ids: np.ndarray
    t_player_ids: np.ndarray
    ct_actions: dict[str, np.ndarray]
    t_actions: dict[str, np.ndarray]
    pitch: np.ndarray
    yaw: np.ndarray
    active_weapon_id: np.ndarray
    has_bomb: np.ndarray
    has_defuser: np.ndarray
    player_is_ct: np.ndarray
    player_alive: np.ndarray
    player_slot: np.ndarray
    enemy_visible: np.ndarray
    enemy_boxes: np.ndarray
    enemy_box_valid: np.ndarray
    camera_known: np.ndarray
    events_df: pd.DataFrame


@dataclass
class NormStats:
    """Feature-wise normalization statistics fitted exclusively on train data."""

    player_mean: np.ndarray
    player_std: np.ndarray
    global_mean: np.ndarray
    global_std: np.ndarray
    clip_value: float = 10.0
    min_std: float = 1e-4
    fit_split: str = "train"
    _tensor_cache: dict[str, tuple[torch.Tensor, ...]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def _get_player_tensors(
        self, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cache = getattr(self, "_tensor_cache", None)
        if cache is None:
            cache = {}
            self._tensor_cache = cache
        key = f"p:{device}"
        entry = cache.get(key)
        if entry is None:
            mean = torch.as_tensor(self.player_mean, dtype=torch.float32, device=device)
            std = torch.as_tensor(self.player_std, dtype=torch.float32, device=device)
            unscaled = torch.as_tensor(PLAYER_UNSCALED_MASK, dtype=torch.bool, device=device)
            entry = (mean, std, unscaled)
            cache[key] = entry
        return entry

    def _get_global_tensors(
        self, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cache = getattr(self, "_tensor_cache", None)
        if cache is None:
            cache = {}
            self._tensor_cache = cache
        key = f"g:{device}"
        entry = cache.get(key)
        if entry is None:
            mean = torch.as_tensor(self.global_mean, dtype=torch.float32, device=device)
            std = torch.as_tensor(self.global_std, dtype=torch.float32, device=device)
            unscaled = torch.as_tensor(GLOBAL_UNSCALED_MASK, dtype=torch.bool, device=device)
            entry = (mean, std, unscaled)
            cache[key] = entry
        return entry

    def normalize_player(
        self,
        x: np.ndarray | torch.Tensor,
        mask: np.ndarray | torch.Tensor | None = None,
    ) -> np.ndarray | torch.Tensor:
        if torch.is_tensor(x):
            mean, std, unscaled = self._get_player_tensors(x.device)
            x_f = x.to(dtype=torch.float32)
            normed = ((x_f - mean) / std).clamp(-self.clip_value, self.clip_value)
            out = torch.where(unscaled, x_f, normed)
            if mask is not None:
                mask_b = (mask.to(dtype=torch.float32, device=x.device) > 0.5).unsqueeze(-1)
                out = torch.where(mask_b, out, out.new_zeros(()))
            return out

        arr = np.asarray(x, dtype=np.float32)
        normed_np = np.clip((arr - self.player_mean) / self.player_std, -self.clip_value, self.clip_value)
        out_np = np.where(PLAYER_UNSCALED_MASK, arr, normed_np).astype(np.float32)
        if mask is not None:
            mask_np = (np.asarray(mask, dtype=np.float32) > 0.5)[..., None]
            out_np = np.where(mask_np, out_np, np.float32(0.0)).astype(np.float32)
        return out_np

    def normalize_global(self, x: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
        if torch.is_tensor(x):
            mean, std, unscaled = self._get_global_tensors(x.device)
            x_f = x.to(dtype=torch.float32)
            normed = ((x_f - mean) / std).clamp(-self.clip_value, self.clip_value)
            return torch.where(unscaled, x_f, normed)

        arr = np.asarray(x, dtype=np.float32)
        normed_np = np.clip((arr - self.global_mean) / self.global_std, -self.clip_value, self.clip_value)
        return np.where(GLOBAL_UNSCALED_MASK, arr, normed_np).astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {
            "fit_split": self.fit_split,
            "clip_value": float(self.clip_value),
            "min_std": float(self.min_std),
            "player_feature_names": list(PARQUET_PLAYER_FEATURE_NAMES),
            "global_feature_names": list(PARQUET_GLOBAL_FEATURE_NAMES),
            "player_mean": self.player_mean.tolist(),
            "player_std": self.player_std.tolist(),
            "global_mean": self.global_mean.tolist(),
            "global_std": self.global_std.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NormStats:
        return cls(
            player_mean=np.asarray(data["player_mean"], dtype=np.float32),
            player_std=np.asarray(data["player_std"], dtype=np.float32),
            global_mean=np.asarray(data["global_mean"], dtype=np.float32),
            global_std=np.asarray(data["global_std"], dtype=np.float32),
            clip_value=float(data.get("clip_value", 10.0)),
            min_std=float(data.get("min_std", 1e-4)),
            fit_split=str(data.get("fit_split", "train")),
        )

    def save_json(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + f".tmp.{os.getpid()}")
        tmp.write_text(json.dumps(self.to_dict(), indent=2))
        os.replace(tmp, target)
        return target

    @classmethod
    def load_json(cls, path: str | Path) -> NormStats:
        return cls.from_dict(json.loads(Path(path).read_text()))


def _to_arrow_table(obj: pa.Table | pd.DataFrame) -> pa.Table:
    if isinstance(obj, pa.Table):
        return obj
    if isinstance(obj, pd.DataFrame):
        return pa.Table.from_pandas(obj, preserve_index=False)
    raise TypeError(f"Expected pyarrow.Table or pandas.DataFrame, got {type(obj)!r}")


def _to_pandas_df(obj: pa.Table | pd.DataFrame) -> pd.DataFrame:
    if isinstance(obj, pd.DataFrame):
        return obj
    if isinstance(obj, pa.Table):
        return obj.to_pandas()
    raise TypeError(f"Expected pyarrow.Table or pandas.DataFrame, got {type(obj)!r}")


def _read_parquet_projected(path: Path, columns: Sequence[str]) -> pa.Table:
    pf = pq.ParquetFile(path)
    available = set(pf.schema_arrow.names)
    cols = [c for c in columns if c in available]
    return pq.read_table(path, columns=cols)


def orient_global_features(
    global_ct: np.ndarray | torch.Tensor,
    own_is_ct: bool | np.ndarray | torch.Tensor,
    *,
    t_has_bomb: np.ndarray | torch.Tensor | None = None,
) -> np.ndarray | torch.Tensor:
    """Re-orient CT-perspective `global_features (..., 27)` into `(own, opp)` perspective."""
    is_tensor = torch.is_tensor(global_ct)
    if is_tensor:
        out = global_ct.to(dtype=torch.float32).clone()
        mask_ct = torch.as_tensor(own_is_ct, dtype=torch.bool, device=out.device)
        if mask_ct.ndim == 0:
            mask_ct = mask_ct.expand(out.shape[:-1])
        swap_mask = ~mask_ct
        if not bool(swap_mask.any().item()):
            out[..., _G_IDX["own_is_ct"]] = 1.0
            return out

        swapped = out.clone()
        swapped[..., _G_IDX["own_is_ct"]] = 0.0
        swapped[..., _G_IDX["own_alive_count"]] = out[..., _G_IDX["opp_alive_count"]]
        swapped[..., _G_IDX["opp_alive_count"]] = out[..., _G_IDX["own_alive_count"]]
        swapped[..., _G_IDX["alive_diff"]] = -out[..., _G_IDX["alive_diff"]]
        swapped[..., _G_IDX["own_hp_total"]] = out[..., _G_IDX["opp_hp_total"]]
        swapped[..., _G_IDX["opp_hp_total"]] = out[..., _G_IDX["own_hp_total"]]
        swapped[..., _G_IDX["hp_diff"]] = -out[..., _G_IDX["hp_diff"]]
        swapped[..., _G_IDX["own_score"]] = out[..., _G_IDX["opp_score"]]
        swapped[..., _G_IDX["opp_score"]] = out[..., _G_IDX["own_score"]]
        swapped[..., _G_IDX["own_has_defuser_count"]] = 0.0
        if t_has_bomb is not None:
            swapped[..., _G_IDX["own_has_bomb"]] = torch.as_tensor(
                t_has_bomb, dtype=torch.float32, device=out.device
            )
        else:
            swapped[..., _G_IDX["own_has_bomb"]] = 0.0

        out[..., _G_IDX["own_is_ct"]] = 1.0
        return torch.where(swap_mask.unsqueeze(-1), swapped, out)

    arr = np.array(global_ct, dtype=np.float32, copy=True)
    mask_ct_np = np.asarray(own_is_ct, dtype=bool)
    if mask_ct_np.ndim == 0:
        mask_ct_np = np.broadcast_to(mask_ct_np, arr.shape[:-1])
    swap_np = ~mask_ct_np
    arr[..., _G_IDX["own_is_ct"]] = 1.0
    if not np.any(swap_np):
        return arr

    swapped_np = arr.copy()
    swapped_np[..., _G_IDX["own_is_ct"]] = 0.0
    swapped_np[..., _G_IDX["own_alive_count"]] = arr[..., _G_IDX["opp_alive_count"]]
    swapped_np[..., _G_IDX["opp_alive_count"]] = arr[..., _G_IDX["own_alive_count"]]
    swapped_np[..., _G_IDX["alive_diff"]] = -arr[..., _G_IDX["alive_diff"]]
    swapped_np[..., _G_IDX["own_hp_total"]] = arr[..., _G_IDX["opp_hp_total"]]
    swapped_np[..., _G_IDX["opp_hp_total"]] = arr[..., _G_IDX["own_hp_total"]]
    swapped_np[..., _G_IDX["hp_diff"]] = -arr[..., _G_IDX["hp_diff"]]
    swapped_np[..., _G_IDX["own_score"]] = arr[..., _G_IDX["opp_score"]]
    swapped_np[..., _G_IDX["opp_score"]] = arr[..., _G_IDX["own_score"]]
    swapped_np[..., _G_IDX["own_has_defuser_count"]] = 0.0
    if t_has_bomb is not None:
        swapped_np[..., _G_IDX["own_has_bomb"]] = np.asarray(t_has_bomb, dtype=np.float32)
    else:
        swapped_np[..., _G_IDX["own_has_bomb"]] = 0.0

    return np.where(swap_np[..., None], swapped_np, arr).astype(np.float32)


def extract_live_rounds(events_table: pa.Table | pd.DataFrame) -> list[RoundInfo]:
    """Extract valid live rounds `[round_freeze_end, round_end]` dropping `winner=None` artifacts."""
    df = _to_pandas_df(events_table)
    if (
        df.empty
        or "event" not in df.columns
        or "round_idx" not in df.columns
        or "tick" not in df.columns
        or "winner" not in df.columns
    ):
        return []

    freeze_rows = df[df["event"] == "round_freeze_end"]
    end_rows = df[
        (df["event"] == "round_end")
        & df["winner"].notna()
        & df["winner"].isin(["CT", "T"])
    ]
    if freeze_rows.empty or end_rows.empty:
        return []

    freeze_by_round: dict[int, list[int]] = {}
    for row in freeze_rows[["round_idx", "tick"]].itertuples(index=False):
        if pd.isna(row.round_idx) or pd.isna(row.tick):
            continue
        freeze_by_round.setdefault(int(row.round_idx), []).append(int(row.tick))

    end_by_round: dict[int, list[tuple[int, str, str]]] = {}
    reason_col = "reason" if "reason" in end_rows.columns else None
    cols = ["round_idx", "tick", "winner"] + ([reason_col] if reason_col else [])
    for row in end_rows[cols].itertuples(index=False):
        if pd.isna(row.round_idx) or pd.isna(row.tick) or pd.isna(row.winner):
            continue
        reason_val = ""
        if reason_col and not pd.isna(getattr(row, "reason")):
            reason_val = str(getattr(row, "reason"))
        end_by_round.setdefault(int(row.round_idx), []).append(
            (int(row.tick), str(row.winner), reason_val)
        )

    rounds: list[RoundInfo] = []
    for r_idx in sorted(set(freeze_by_round).intersection(end_by_round)):
        f_ticks = sorted(freeze_by_round[r_idx])
        e_list = sorted(end_by_round[r_idx], key=lambda item: item[0])
        min_f = f_ticks[0]
        valid_ends = [item for item in e_list if item[0] >= min_f]
        if not valid_ends:
            continue
        end_tick, winner, reason = valid_ends[0]
        valid_freezes = [t for t in f_ticks if t <= end_tick]
        if not valid_freezes:
            continue
        freeze_tick = valid_freezes[-1]
        if freeze_tick <= end_tick:
            rounds.append(
                RoundInfo(
                    round_idx=r_idx,
                    round_freeze_end=freeze_tick,
                    round_end=end_tick,
                    winner=winner,
                    reason=reason,
                )
            )
    return rounds


def _arrow_col_float32(table: pa.Table, name: str, n: int) -> np.ndarray:
    if name not in table.column_names:
        return np.zeros(n, dtype=np.float32)
    col = pc.fill_null(table[name], 0.0)
    arr = col.to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)


def _arrow_col_bool_float32(table: pa.Table, name: str, n: int) -> np.ndarray:
    if name not in table.column_names:
        return np.zeros(n, dtype=np.float32)
    col = table[name]
    if pa.types.is_boolean(col.type):
        filled = pc.fill_null(col, False)
    else:
        filled = pc.fill_null(col, 0)
    return (filled.to_numpy(zero_copy_only=False).astype(np.int64, copy=False) > 0).astype(
        np.float32
    )


def _arrow_col_int64(table: pa.Table, name: str, n: int) -> np.ndarray:
    if name not in table.column_names:
        return np.zeros(n, dtype=np.int64)
    col = pc.fill_null(table[name], 0)
    return col.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)


def _encode_parquet_player_rows(
    table: pa.Table,
    action_space: ActionSpace,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Encode Arrow `states` rows `(N,)` into `(N, 42)` float32 plus raw eval metadata."""
    n = table.num_rows
    if n == 0:
        empty_f = np.zeros((0, PLAYER_FEATURE_DIM), dtype=np.float32)
        empty_1 = np.zeros(0, dtype=np.float32)
        empty_b = np.zeros(0, dtype=bool)
        empty_i = np.zeros(0, dtype=np.int64)
        return empty_f, empty_1, empty_1, empty_i, empty_b, empty_b, empty_b

    pitch = _arrow_col_float32(table, "pitch", n)
    yaw = _arrow_col_float32(table, "yaw", n)
    pitch_rad = np.deg2rad(pitch)
    yaw_rad = np.deg2rad(yaw)

    pos_x = _arrow_col_float32(table, "pos_x", n)
    pos_y = _arrow_col_float32(table, "pos_y", n)
    pos_z = _arrow_col_float32(table, "pos_z", n)
    vel_x = _arrow_col_float32(table, "vel_x", n)
    vel_y = _arrow_col_float32(table, "vel_y", n)
    vel_z = _arrow_col_float32(table, "vel_z", n)
    speed = np.sqrt(vel_x * vel_x + vel_y * vel_y + vel_z * vel_z).astype(np.float32)

    grounded = _arrow_col_bool_float32(table, "grounded", n)
    duck_amount = _arrow_col_float32(table, "duck_amount", n)
    is_scoped = _arrow_col_bool_float32(table, "is_scoped", n)
    zoom_level = _arrow_col_float32(table, "zoom_level", n)
    is_reloading = _arrow_col_bool_float32(table, "is_reloading", n)

    ammo_clip = _arrow_col_float32(table, "ammo_clip", n)
    if "ammo_reserve" in table.column_names:
        ammo_res_col = table["ammo_reserve"]
        ammo_reserve_present = (
            pc.is_valid(ammo_res_col).to_numpy(zero_copy_only=False).astype(np.float32)
        )
        ammo_reserve = _arrow_col_float32(table, "ammo_reserve", n)
    else:
        ammo_reserve_present = np.zeros(n, dtype=np.float32)
        ammo_reserve = np.zeros(n, dtype=np.float32)

    player_alive = _arrow_col_bool_float32(table, "player_alive", n)
    health = _arrow_col_float32(table, "health", n)
    armor_value = _arrow_col_float32(table, "armor_value", n)
    has_helmet = _arrow_col_bool_float32(table, "has_helmet", n)
    has_defuser = _arrow_col_bool_float32(table, "has_defuser", n)
    has_bomb = _arrow_col_bool_float32(table, "has_bomb", n)
    balance = _arrow_col_float32(table, "balance", n)
    flash_duration = _arrow_col_float32(table, "flash_duration", n)
    took_fire_damage = _arrow_col_bool_float32(table, "took_fire_damage", n)
    kills = _arrow_col_float32(table, "kills", n)

    aw = _arrow_col_int64(table, "active_weapon_id", n)
    wpn_none = (aw == 0).astype(np.float32)
    wpn_rifle = np.isin(aw, tuple(_RIFLE_IDS)).astype(np.float32)
    wpn_sniper = np.isin(aw, tuple(_SNIPER_IDS)).astype(np.float32)
    wpn_smg_shotgun = np.isin(aw, tuple(_SMG_SHOTGUN_IDS)).astype(np.float32)
    wpn_pistol = np.isin(aw, tuple(_PISTOL_IDS)).astype(np.float32)
    wpn_knife = (np.isin(aw, tuple(_KNIFE_IDS)) | ((aw >= 500) & (aw <= 530))).astype(np.float32)
    wpn_util_c4 = np.isin(aw, tuple(_UTIL_C4_IDS)).astype(np.float32)
    wpn_cls = action_space.encode_weapon_select(aw).astype(np.float32)
    wpn_denom = float(max(1, action_space.config.num_weapon_classes - 1))
    active_weapon_class_norm = wpn_cls / wpn_denom

    inv_rifle_smg = np.zeros(n, dtype=np.float32)
    inv_sniper = np.zeros(n, dtype=np.float32)
    inv_flash = np.zeros(n, dtype=np.float32)
    inv_smoke = np.zeros(n, dtype=np.float32)
    inv_he_molo = np.zeros(n, dtype=np.float32)
    if "inventory_ids" in table.column_names:
        inv_lists = table["inventory_ids"].to_pylist()
        rifle_or_smg_set = _RIFLE_IDS | _SMG_SHOTGUN_IDS
        for idx, inv in enumerate(inv_lists):
            if not inv:
                continue
            for item in inv:
                wid = int(item)
                if wid in rifle_or_smg_set:
                    inv_rifle_smg[idx] = 1.0
                if wid in _SNIPER_IDS:
                    inv_sniper[idx] = 1.0
                if wid == 43:
                    inv_flash[idx] = 1.0
                elif wid == 45:
                    inv_smoke[idx] = 1.0
                elif wid in _HE_MOLO_IDS:
                    inv_he_molo[idx] = 1.0

    feats = np.stack(
        [
            np.sin(pitch_rad).astype(np.float32),
            np.cos(pitch_rad).astype(np.float32),
            np.sin(yaw_rad).astype(np.float32),
            np.cos(yaw_rad).astype(np.float32),
            pos_x,
            pos_y,
            pos_z,
            vel_x,
            vel_y,
            vel_z,
            speed,
            grounded,
            duck_amount,
            is_scoped,
            zoom_level,
            is_reloading,
            ammo_clip,
            ammo_reserve,
            ammo_reserve_present,
            player_alive,
            health,
            armor_value,
            has_helmet,
            has_defuser,
            has_bomb,
            balance,
            flash_duration,
            took_fire_damage,
            kills,
            wpn_none,
            wpn_rifle,
            wpn_sniper,
            wpn_smg_shotgun,
            wpn_pistol,
            wpn_knife,
            wpn_util_c4,
            active_weapon_class_norm,
            inv_rifle_smg,
            inv_sniper,
            inv_flash,
            inv_smoke,
            inv_he_molo,
        ],
        axis=-1,
    ).astype(np.float32)
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    return (
        feats,
        pitch,
        yaw,
        aw,
        has_bomb > 0.5,
        has_defuser > 0.5,
        player_alive > 0.5,
    )


def _safe_float(val: Any) -> float:
    if val is None or pd.isna(val):
        return 0.0
    return float(val)


def _compute_bomb_schedule(
    round_events: pd.DataFrame,
    ticks_16hz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct bomb_planted, time_since_plant_sec, bomb_pos (3,), bomb_site (0/1/2) per step."""
    k_len = len(ticks_16hz)
    bomb_planted = np.zeros(k_len, dtype=np.float32)
    time_since_plant = np.zeros(k_len, dtype=np.float32)
    bomb_pos = np.zeros((k_len, 3), dtype=np.float32)
    bomb_site = np.zeros(k_len, dtype=np.int64)

    if round_events.empty:
        return bomb_planted, time_since_plant, bomb_pos, bomb_site

    bomb_ev = round_events[
        round_events["event"].isin(["bomb_planted", "bomb_defused", "bomb_exploded"])
    ]
    if bomb_ev.empty:
        return bomb_planted, time_since_plant, bomb_pos, bomb_site

    # Sort deterministically by tick ascending (plant before clear on identical tick).
    order_map = {"bomb_planted": 0, "bomb_defused": 1, "bomb_exploded": 2}
    bomb_ev = bomb_ev.assign(_ord=bomb_ev["event"].map(order_map)).sort_values(
        ["tick", "_ord"], kind="mergesort"
    )
    ev_records = list(bomb_ev.itertuples(index=False))

    planted = False
    plant_tick = 0
    cur_pos = np.zeros(3, dtype=np.float32)
    cur_site = 0
    ev_ptr = 0
    num_ev = len(ev_records)

    for k, t_k in enumerate(ticks_16hz):
        tk_int = int(t_k)
        while ev_ptr < num_ev and int(ev_records[ev_ptr].tick) <= tk_int:
            ev = ev_records[ev_ptr]
            ev_name = str(ev.event)
            if ev_name == "bomb_planted":
                planted = True
                plant_tick = int(ev.tick)
                px = _safe_float(getattr(ev, "player_x", 0.0))
                py = _safe_float(getattr(ev, "player_y", 0.0))
                pz = _safe_float(getattr(ev, "player_z", 0.0))
                cur_pos = np.nan_to_num(
                    np.array([px, py, pz], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
                )
                site_raw = getattr(ev, "site", None)
                site_str = "" if pd.isna(site_raw) else str(site_raw)
                if "A" in site_str:
                    cur_site = 1
                elif "B" in site_str:
                    cur_site = 2
                else:
                    cur_site = 0
            elif ev_name in ("bomb_defused", "bomb_exploded"):
                planted = False
                plant_tick = 0
                cur_pos = np.zeros(3, dtype=np.float32)
                cur_site = 0
            ev_ptr += 1

        if planted:
            bomb_planted[k] = 1.0
            time_since_plant[k] = max(0.0, float(tk_int - plant_tick) / float(DEMO_TICK_RATE))
            bomb_pos[k] = cur_pos
            bomb_site[k] = cur_site

    return bomb_planted, time_since_plant, bomb_pos, bomb_site


def _compute_round_rewards(
    round_events: pd.DataFrame,
    round_info: RoundInfo,
    ct_mask: np.ndarray,
    t_mask: np.ndarray,
    ct_alive: np.ndarray,
    t_alive: np.ndarray,
    ct_player_ids: np.ndarray,
    t_player_ids: np.ndarray,
    ticks_16hz: np.ndarray,
    stride: int,
    rewards_cfg: RewardConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute dense shaped combat, objective, and terminal rewards `(K, 5)` and team `(K,)`."""
    k_len = len(ticks_16hz)
    ct_rewards = np.zeros((k_len, 5), dtype=np.float32)
    t_rewards = np.zeros((k_len, 5), dtype=np.float32)
    ct_team_rewards = np.zeros(k_len, dtype=np.float32)
    t_team_rewards = np.zeros(k_len, dtype=np.float32)

    if rewards_cfg.step_penalty != 0.0:
        ct_rewards[ct_mask] += np.float32(rewards_cfg.step_penalty)
        t_rewards[t_mask] += np.float32(rewards_cfg.step_penalty)
        ct_team_rewards[ct_mask.any(axis=1)] += np.float32(rewards_cfg.step_penalty)
        t_team_rewards[t_mask.any(axis=1)] += np.float32(rewards_cfg.step_penalty)

    # Build step-level lookup (pid -> (is_ct, slot)) using step k mapping (or fallback round mapping).
    round_pid_map: dict[int, tuple[bool, int]] = {}
    for k in range(k_len):
        for s in range(5):
            if ct_mask[k, s]:
                round_pid_map[int(ct_player_ids[k, s])] = (True, s)
            if t_mask[k, s]:
                round_pid_map[int(t_player_ids[k, s])] = (False, s)

    def _step_pid_map(k: int) -> dict[int, tuple[bool, int]]:
        m: dict[int, tuple[bool, int]] = {}
        for s in range(5):
            if ct_mask[k, s]:
                m[int(ct_player_ids[k, s])] = (True, s)
            if t_mask[k, s]:
                m[int(t_player_ids[k, s])] = (False, s)
        return m if m else round_pid_map

    def _add_player(k: int, is_ct: bool, slot: int, val: float) -> None:
        if is_ct:
            ct_rewards[k, slot] += np.float32(val)
        else:
            t_rewards[k, slot] += np.float32(val)

    def _add_team(k: int, is_ct: bool, val: float, exclude_slot: int | None = None) -> None:
        arr = ct_rewards if is_ct else t_rewards
        mask = ct_mask if is_ct else t_mask
        for s in range(5):
            if mask[k, s] and s != exclude_slot:
                arr[k, s] += np.float32(val)

    def _add_shared_team(k: int, is_ct: bool, val: float) -> None:
        if is_ct:
            ct_team_rewards[k] += np.float32(val)
        else:
            t_team_rewards[k] += np.float32(val)

    def _victim_reward_steps(k: int, is_ct: bool, slot: int) -> tuple[int, int]:
        alive_arr = ct_alive if is_ct else t_alive
        if not bool(alive_arr[k, slot]) and k > 0 and bool(alive_arr[k - 1, slot]):
            ego_k = k - 1
            all_dead_now = not bool(alive_arr[k].any())
            any_alive_prev = bool(alive_arr[k - 1].any())
            team_k = (k - 1) if (all_dead_now and any_alive_prev) else k
            return ego_k, team_k
        return k, k

    for row in round_events.itertuples(index=False):
        if pd.isna(row.tick):
            continue
        ev_tick = int(row.tick)
        if ev_tick < round_info.round_freeze_end or ev_tick > round_info.round_end:
            continue
        k = (ev_tick - round_info.round_freeze_end) // stride
        if not (0 <= k < k_len):
            continue

        ev_name = str(row.event)
        pid_map = _step_pid_map(k)

        if ev_name == "player_hurt":
            dmg_raw = getattr(row, "dmg_health", 0.0)
            dmg = 0.0 if pd.isna(dmg_raw) else float(np.clip(float(dmg_raw), 0.0, 100.0))
            if dmg <= 0.0:
                continue
            vic_raw = getattr(row, "player_id", None)
            att_raw = getattr(row, "attacker_id", None)
            vic_id = None if pd.isna(vic_raw) else int(vic_raw)
            att_id = None if pd.isna(att_raw) else int(att_raw)

            vic_info = pid_map.get(vic_id) if vic_id is not None else None
            att_info = pid_map.get(att_id) if att_id is not None else None

            if vic_info is not None:
                v_ct, v_slot = vic_info
                ego_k, team_k = _victim_reward_steps(k, v_ct, v_slot)
                _add_player(ego_k, v_ct, v_slot, rewards_cfg.ego_damage_taken * dmg)
                _add_team(team_k, v_ct, rewards_cfg.team_damage_taken * dmg, exclude_slot=v_slot)
                _add_shared_team(team_k, v_ct, rewards_cfg.team_damage_taken * dmg)

            if att_info is not None and (vic_info is None or att_info[0] != vic_info[0]):
                a_ct, a_slot = att_info
                _add_player(k, a_ct, a_slot, rewards_cfg.ego_damage * dmg)
                _add_team(k, a_ct, rewards_cfg.team_damage * dmg, exclude_slot=a_slot)
                _add_shared_team(k, a_ct, rewards_cfg.team_damage * dmg)

        elif ev_name == "player_death":
            vic_raw = getattr(row, "player_id", None)
            att_raw = getattr(row, "attacker_id", None)
            ass_raw = getattr(row, "assister_id", None)
            vic_id = None if pd.isna(vic_raw) else int(vic_raw)
            att_id = None if pd.isna(att_raw) else int(att_raw)
            ass_id = None if pd.isna(ass_raw) else int(ass_raw)

            vic_info = pid_map.get(vic_id) if vic_id is not None else None
            att_info = pid_map.get(att_id) if att_id is not None else None
            ass_info = pid_map.get(ass_id) if ass_id is not None else None

            if vic_info is not None:
                v_ct, v_slot = vic_info
                ego_k, team_k = _victim_reward_steps(k, v_ct, v_slot)
                _add_player(ego_k, v_ct, v_slot, rewards_cfg.ego_death)
                _add_team(team_k, v_ct, rewards_cfg.team_death, exclude_slot=v_slot)
                _add_shared_team(team_k, v_ct, rewards_cfg.team_death)

            if att_info is not None and (vic_info is None or att_info[0] != vic_info[0]):
                a_ct, a_slot = att_info
                _add_player(k, a_ct, a_slot, rewards_cfg.ego_kill)
                _add_team(k, a_ct, rewards_cfg.team_kill, exclude_slot=a_slot)
                _add_shared_team(k, a_ct, rewards_cfg.team_kill)

            if ass_info is not None and (vic_info is None or ass_info[0] != vic_info[0]):
                as_ct, as_slot = ass_info
                _add_player(k, as_ct, as_slot, rewards_cfg.ego_assist)

        elif ev_name == "bomb_planted":
            p_raw = getattr(row, "player_id", None)
            p_id = None if pd.isna(p_raw) else int(p_raw)
            p_info = pid_map.get(p_id) if p_id is not None else None
            if p_info is not None and not p_info[0]:
                _add_player(k, False, p_info[1], rewards_cfg.ego_plant)
                _add_team(k, False, rewards_cfg.team_plant, exclude_slot=p_info[1])
            else:
                _add_team(k, False, rewards_cfg.team_plant)
            _add_shared_team(k, False, rewards_cfg.team_plant)
            _add_team(k, True, rewards_cfg.opp_plant)
            _add_shared_team(k, True, rewards_cfg.opp_plant)

        elif ev_name == "bomb_defused":
            d_raw = getattr(row, "player_id", None)
            d_id = None if pd.isna(d_raw) else int(d_raw)
            d_info = pid_map.get(d_id) if d_id is not None else None
            if d_info is not None and d_info[0]:
                _add_player(k, True, d_info[1], rewards_cfg.ego_defuse)
                _add_team(k, True, rewards_cfg.team_defuse, exclude_slot=d_info[1])
            else:
                _add_team(k, True, rewards_cfg.team_defuse)
            _add_shared_team(k, True, rewards_cfg.team_defuse)
            _add_team(k, False, rewards_cfg.opp_defuse)
            _add_shared_team(k, False, rewards_cfg.opp_defuse)

    # Terminal round win/loss on step K - 1 (where done == True).
    if k_len > 0:
        last_k = k_len - 1
        if round_info.winner == "CT":
            _add_team(last_k, True, rewards_cfg.round_win)
            _add_shared_team(last_k, True, rewards_cfg.round_win)
            _add_team(last_k, False, rewards_cfg.round_loss)
            _add_shared_team(last_k, False, rewards_cfg.round_loss)
        elif round_info.winner == "T":
            _add_team(last_k, False, rewards_cfg.round_win)
            _add_shared_team(last_k, False, rewards_cfg.round_win)
            _add_team(last_k, True, rewards_cfg.round_loss)
            _add_shared_team(last_k, True, rewards_cfg.round_loss)

    return ct_rewards, t_rewards, ct_team_rewards, t_team_rewards


def _series_to_float32(s: pd.Series) -> np.ndarray:
    arr = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float32, na_value=0.0)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)


def _aggregate_round_actions(
    actions_df: pd.DataFrame,
    round_info: RoundInfo,
    ct_mask: np.ndarray,
    t_mask: np.ndarray,
    ct_player_ids: np.ndarray,
    t_player_ids: np.ndarray,
    ticks_16hz: np.ndarray,
    stride: int,
    action_space: ActionSpace,
) -> dict[str, dict[str, np.ndarray]]:
    """Aggregate 64 Hz actions over `[t_k, min(t_k + stride, round_end + 1))` per team slot."""
    k_len = len(ticks_16hz)
    out = {
        "ct": {
            "delta_pitch": np.zeros((k_len, 5), dtype=np.float32),
            "delta_yaw": np.zeros((k_len, 5), dtype=np.float32),
            "buttons": np.zeros((k_len, 5, NUM_BUTTONS), dtype=np.float32),
            "buttons_mask": np.zeros((k_len, 5), dtype=np.uint16),
            "weapon_select": np.zeros((k_len, 5), dtype=np.int32),
        },
        "t": {
            "delta_pitch": np.zeros((k_len, 5), dtype=np.float32),
            "delta_yaw": np.zeros((k_len, 5), dtype=np.float32),
            "buttons": np.zeros((k_len, 5, NUM_BUTTONS), dtype=np.float32),
            "buttons_mask": np.zeros((k_len, 5), dtype=np.uint16),
            "weapon_select": np.zeros((k_len, 5), dtype=np.int32),
        },
    }

    if not actions_df.empty and k_len > 0:
        row_mask = (
            (actions_df["round_idx"] == round_info.round_idx)
            & (actions_df["tick"] >= round_info.round_freeze_end)
            & (actions_df["tick"] <= round_info.round_end)
            & actions_df["tick"].notna()
            & actions_df["player_id"].notna()
        ).fillna(False).to_numpy(dtype=bool)
        sub = actions_df[row_mask]
        if not sub.empty:
            sub = sub.sort_values("tick", kind="mergesort")
            tick_arr = sub["tick"].to_numpy(dtype=np.int64)
            pid_arr = sub["player_id"].to_numpy(dtype=np.int64)
            dp_arr = _series_to_float32(sub["delta_pitch"])
            dy_arr = _series_to_float32(sub["delta_yaw"])
            ws_arr = (
                pd.to_numeric(sub["weapon_select"], errors="coerce")
                .fillna(0)
                .to_numpy(dtype=np.int32)
                if "weapon_select" in sub.columns
                else np.zeros(len(sub), dtype=np.int32)
            )
            btn_cols = np.stack(
                [
                    sub[bname].astype("boolean").fillna(False).to_numpy(dtype=bool)
                    if bname in sub.columns
                    else np.zeros(len(sub), dtype=bool)
                    for bname in BUTTON_NAMES
                ],
                axis=-1,
            )
            shifts = np.arange(NUM_BUTTONS, dtype=np.uint16)
            btn_masks_row = np.sum(btn_cols.astype(np.uint16) << shifts, axis=-1, dtype=np.uint16)

            valid_ct_pids = ct_player_ids[ct_mask]
            valid_t_pids = t_player_ids[t_mask]
            max_pid = max(
                int(valid_ct_pids.max()) if valid_ct_pids.size > 0 else 0,
                int(valid_t_pids.max()) if valid_t_pids.size > 0 else 0,
            )

            if max_pid <= 4096:
                pid_map_arr = np.full((k_len, max_pid + 1), -1, dtype=np.int8)
                ct_ks, ct_ss = np.nonzero(ct_mask)
                ct_pids_v = ct_player_ids[ct_ks, ct_ss]
                ct_ok = ct_pids_v >= 0
                pid_map_arr[ct_ks[ct_ok], ct_pids_v[ct_ok]] = ct_ss[ct_ok].astype(np.int8)

                t_ks, t_ss = np.nonzero(t_mask)
                t_pids_v = t_player_ids[t_ks, t_ss]
                t_ok = t_pids_v >= 0
                pid_map_arr[t_ks[t_ok], t_pids_v[t_ok]] = (5 + t_ss[t_ok]).astype(np.int8)

                k_arr = (tick_arr - round_info.round_freeze_end) // stride
                in_bounds = (
                    (k_arr >= 0) & (k_arr < k_len) & (pid_arr >= 0) & (pid_arr <= max_pid)
                )
                if in_bounds.any():
                    k_b = k_arr[in_bounds]
                    p_b = pid_arr[in_bounds]
                    mapped = pid_map_arr[k_b, p_b]
                    keep = mapped >= 0
                    if keep.any():
                        k_v = k_b[keep]
                        m_v = mapped[keep]
                        dp_v = dp_arr[in_bounds][keep]
                        dy_v = dy_arr[in_bounds][keep]
                        bm_v = btn_masks_row[in_bounds][keep]
                        ws_v = ws_arr[in_bounds][keep]

                        for team_key, is_ct_val in (("ct", True), ("t", False)):
                            tm = (m_v < 5) if is_ct_val else (m_v >= 5)
                            if not tm.any():
                                continue
                            tgt = out[team_key]
                            k_t = k_v[tm]
                            slot_t = m_v[tm] if is_ct_val else (m_v[tm] - 5)
                            np.add.at(tgt["delta_pitch"], (k_t, slot_t), dp_v[tm])
                            np.add.at(tgt["delta_yaw"], (k_t, slot_t), dy_v[tm])
                            np.bitwise_or.at(tgt["buttons_mask"], (k_t, slot_t), bm_v[tm])
                            ws_t = ws_v[tm]
                            for nz_i in np.flatnonzero(ws_t != 0):
                                tgt["weapon_select"][k_t[nz_i], slot_t[nz_i]] = ws_t[nz_i]
                            tgt["buttons"] = (
                                (tgt["buttons_mask"][..., None] >> shifts) & np.uint16(1)
                            ).astype(np.float32)
            else:
                step_lookup: list[dict[int, tuple[str, int]]] = []
                for k in range(k_len):
                    m: dict[int, tuple[str, int]] = {}
                    for s in range(5):
                        if ct_mask[k, s]:
                            m[int(ct_player_ids[k, s])] = ("ct", s)
                        if t_mask[k, s]:
                            m[int(t_player_ids[k, s])] = ("t", s)
                    step_lookup.append(m)
                for i in range(len(sub)):
                    k = int((tick_arr[i] - round_info.round_freeze_end) // stride)
                    if not (0 <= k < k_len):
                        continue
                    slot_info = step_lookup[k].get(int(pid_arr[i]))
                    if slot_info is None:
                        continue
                    team_key, slot = slot_info
                    tgt = out[team_key]
                    tgt["delta_pitch"][k, slot] += dp_arr[i]
                    tgt["delta_yaw"][k, slot] += dy_arr[i]
                    tgt["buttons_mask"][k, slot] |= btn_masks_row[i]
                    if btn_cols[i].any():
                        tgt["buttons"][k, slot] = np.maximum(
                            tgt["buttons"][k, slot], btn_cols[i].astype(np.float32)
                        )
                    if ws_arr[i] != 0:
                        tgt["weapon_select"][k, slot] = ws_arr[i]

    for team_key in ("ct", "t"):
        tgt = out[team_key]
        tgt["buttons_mask"] = pack_buttons(tgt["buttons"])
        enc = action_space.encode_batch(
            tgt["delta_pitch"],
            tgt["delta_yaw"],
            tgt["buttons"],
            tgt["weapon_select"],
        )
        tgt["pitch_bin"] = enc["pitch_bin"].astype(np.int64)
        tgt["yaw_bin"] = enc["yaw_bin"].astype(np.int64)
        tgt["weapon_class"] = enc["weapon_class"].astype(np.int64)

    return out


def _align_round_visibility(
    vis_table: pa.Table | None,
    round_info: RoundInfo,
    ticks_16hz: np.ndarray,
    stride: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Align 32 Hz visibility annotations onto `[t_k, min(t_k + stride, round_end + 1))`."""
    k_len = len(ticks_16hz)
    enemy_visible = np.zeros((k_len, 10), dtype=bool)
    enemy_boxes = np.zeros((k_len, 10, 10, 4), dtype=np.float32)
    enemy_box_valid = np.zeros((k_len, 10, 10), dtype=bool)
    camera_known = np.zeros((k_len, 10), dtype=bool)

    if vis_table is None or vis_table.num_rows == 0:
        return enemy_visible, enemy_boxes, enemy_box_valid, camera_known

    mask = pc.and_(
        pc.and_(
            pc.equal(vis_table["round_idx"], round_info.round_idx),
            pc.and_(
                pc.greater_equal(vis_table["tick"], round_info.round_freeze_end),
                pc.less_equal(vis_table["tick"], round_info.round_end),
            ),
        ),
        pc.and_(
            pc.is_valid(vis_table["tick"]),
            pc.is_valid(vis_table["pov_idx"]),
        ),
    )
    sub = vis_table.filter(mask)
    if sub.num_rows == 0:
        return enemy_visible, enemy_boxes, enemy_box_valid, camera_known

    # Sort by tick ascending so tick == t_k is processed before tick == t_k + 2.
    sort_idx = pc.sort_indices(sub, sort_keys=[("tick", "ascending")])
    sub = sub.take(sort_idx)

    ticks_col = _arrow_col_int64(sub, "tick", sub.num_rows)
    pov_col = _arrow_col_int64(sub, "pov_idx", sub.num_rows)
    cam_col = (
        pc.fill_null(sub["camera_known"], False).to_numpy(zero_copy_only=False).astype(bool)
        if "camera_known" in sub.column_names
        else np.ones(sub.num_rows, dtype=bool)
    )
    players_list = sub["players"].to_pylist() if "players" in sub.column_names else [None] * sub.num_rows

    scale = np.array(
        [SOURCE_WIDTH, SOURCE_HEIGHT, SOURCE_WIDTH, SOURCE_HEIGHT],
        dtype=np.float32,
    )

    for i in range(sub.num_rows):
        pov = int(pov_col[i])
        if not (0 <= pov < 10) or not bool(cam_col[i]):
            continue
        tk = int(ticks_col[i])
        k = (tk - round_info.round_freeze_end) // stride
        if not (0 <= k < k_len):
            continue
        camera_known[k, pov] = True
        entries = players_list[i]
        if not entries:
            continue
        is_exact_tick = tk == int(ticks_16hz[k])
        for item in entries:
            if not isinstance(item, dict):
                continue
            rel = str(item.get("relation", ""))
            vis = bool(item.get("visible", False))
            los = bool(item.get("line_of_sight", False))
            smoke = bool(item.get("smoke_possible", False))
            if rel != "enemy" or not (vis or los) or smoke:
                continue
            enemy_visible[k, pov] = True
            target_pid = item.get("player_id")
            bbox = item.get("bbox")
            if target_pid is None or bbox is None or len(bbox) != 4:
                continue
            tid = int(target_pid)
            if 0 <= tid < 10 and (is_exact_tick or not enemy_box_valid[k, pov, tid]):
                box_arr = np.asarray(bbox, dtype=np.float32) / scale
                enemy_boxes[k, pov, tid] = np.nan_to_num(box_arr, nan=0.0, posinf=0.0, neginf=0.0)
                enemy_box_valid[k, pov, tid] = True

    return enemy_visible, enemy_boxes, enemy_box_valid, camera_known


def _dedup_sorted_rows_by_pid(
    indices: list[int],
    row_teams: np.ndarray,
    row_pids: np.ndarray,
    team_val: int,
) -> list[int]:
    by_pid: dict[int, int] = {}
    for i in indices:
        if row_teams[i] == team_val:
            pid_val = int(row_pids[i])
            if pid_val not in by_pid:
                by_pid[pid_val] = i
    return [by_pid[p] for p in sorted(by_pid)]


def _build_rounds_internal(
    *,
    match_id: str,
    map_name: str,
    split: str,
    states_table: pa.Table | pd.DataFrame,
    actions_table: pa.Table | pd.DataFrame,
    events_table: pa.Table | pd.DataFrame,
    visibility_table: pa.Table | pd.DataFrame | None = None,
    config: TrajectoryBuildConfig | None = None,
    action_space: ActionSpace | None = None,
    collect_eval_meta: bool = False,
    skip_counts: dict[str, int] | None = None,
) -> tuple[MatchTrajectory, list[dict[str, Any]]]:
    cfg = config or TrajectoryBuildConfig()
    space = _get_action_space(action_space)
    stride = int(cfg.tick_stride)
    if stride < 1:
        raise ValueError(f"tick_stride must be >= 1, got {stride}")

    def _bump_skip(reason: str, n: int = 1) -> None:
        if skip_counts is not None:
            skip_counts[reason] = skip_counts.get(reason, 0) + n

    events_df = _to_pandas_df(events_table)
    live_rounds = extract_live_rounds(events_df)
    if not live_rounds:
        _bump_skip("no_live_rounds")
        return MatchTrajectory(match_id=match_id, map_name=map_name, split=split, rounds=[]), []

    states_pa = _to_arrow_table(states_table)
    if states_pa.num_rows > 0:
        team_pa = pa.array([2, 3], type=states_pa["team_num"].type)
        base_state_mask = pc.and_(
            pc.and_(
                pc.is_valid(states_pa["tick"]),
                pc.is_valid(states_pa["player_id"]),
            ),
            pc.and_(
                pc.is_valid(states_pa["team_num"]),
                pc.is_in(states_pa["team_num"], value_set=team_pa),
            ),
        )
        states_pa = states_pa.filter(base_state_mask)

    actions_df = _to_pandas_df(actions_table)
    actions_by_round: dict[int, pd.DataFrame] = {}
    if not actions_df.empty and "round_idx" in actions_df.columns:
        actions_by_round = {
            int(r_k): grp for r_k, grp in actions_df.groupby("round_idx", sort=False)
        }
    events_by_round: dict[int, pd.DataFrame] = {}
    if not events_df.empty and "round_idx" in events_df.columns:
        events_by_round = {
            int(r_k): grp for r_k, grp in events_df.groupby("round_idx", sort=False)
        }

    vis_pa = (
        _to_arrow_table(visibility_table)
        if (visibility_table is not None and (cfg.include_visibility or collect_eval_meta))
        else None
    )

    map_onehot = np.zeros(len(MAP_NAMES), dtype=np.float32)
    if map_name in _MAP_TO_INDEX:
        map_onehot[_MAP_TO_INDEX[map_name]] = 1.0

    round_trajs: list[RoundTrajectory] = []
    eval_extras: list[dict[str, Any]] = []

    for r_info in live_rounds:
        ticks_16hz = np.arange(
            r_info.round_freeze_end, r_info.round_end + 1, stride, dtype=np.int64
        )
        k_len = len(ticks_16hz)
        if k_len == 0:
            _bump_skip("empty_round_states")
            continue

        if states_pa.num_rows == 0:
            _bump_skip("empty_round_states")
            continue

        # Filter states strictly to this round and 16 Hz ticks.
        ticks_pa = pa.array(ticks_16hz, type=states_pa["tick"].type)
        state_mask = pc.and_(
            pc.equal(states_pa["round_idx"], r_info.round_idx),
            pc.is_in(states_pa["tick"], value_set=ticks_pa),
        )
        r_states = states_pa.filter(state_mask)
        if r_states.num_rows == 0:
            _bump_skip("empty_round_states")
            continue

        (
            row_feats,
            row_pitch,
            row_yaw,
            row_aw,
            row_has_bomb,
            row_has_defuser,
            row_alive,
        ) = _encode_parquet_player_rows(r_states, space)
        row_ticks = _arrow_col_int64(r_states, "tick", r_states.num_rows)
        row_pids = _arrow_col_int64(r_states, "player_id", r_states.num_rows)
        row_teams = _arrow_col_int64(r_states, "team_num", r_states.num_rows)
        row_ct_scores = _arrow_col_float32(r_states, "ct_score", r_states.num_rows)
        row_t_scores = _arrow_col_float32(r_states, "t_score", r_states.num_rows)

        # Group row indices by tick.
        tick_to_indices: dict[int, list[int]] = {}
        for idx, tk in enumerate(row_ticks):
            tick_to_indices.setdefault(int(tk), []).append(idx)

        # Verify contiguous 16 Hz ticks exist in states.
        if any(int(tk) not in tick_to_indices for tk in ticks_16hz):
            _bump_skip("missing_16hz_tick")
            continue

        ct_features = np.zeros((k_len, 5, PLAYER_FEATURE_DIM), dtype=np.float32)
        t_features = np.zeros((k_len, 5, PLAYER_FEATURE_DIM), dtype=np.float32)
        ct_mask = np.zeros((k_len, 5), dtype=bool)
        t_mask = np.zeros((k_len, 5), dtype=bool)
        ct_alive = np.zeros((k_len, 5), dtype=bool)
        t_alive = np.zeros((k_len, 5), dtype=bool)
        ct_player_ids = np.full((k_len, 5), -1, dtype=np.int64)
        t_player_ids = np.full((k_len, 5), -1, dtype=np.int64)
        ct_score_step = np.zeros(k_len, dtype=np.float32)
        t_score_step = np.zeros(k_len, dtype=np.float32)

        eval_pitch = np.zeros((k_len, 10), dtype=np.float32) if collect_eval_meta else None
        eval_yaw = np.zeros((k_len, 10), dtype=np.float32) if collect_eval_meta else None
        eval_aw = np.zeros((k_len, 10), dtype=np.int64) if collect_eval_meta else None
        eval_has_bomb = np.zeros((k_len, 10), dtype=bool) if collect_eval_meta else None
        eval_has_def = np.zeros((k_len, 10), dtype=bool) if collect_eval_meta else None
        eval_is_ct = np.zeros((k_len, 10), dtype=bool) if collect_eval_meta else None
        eval_alive = np.zeros((k_len, 10), dtype=bool) if collect_eval_meta else None
        eval_slot = np.full((k_len, 10), -1, dtype=np.int64) if collect_eval_meta else None

        round_valid = True
        saw_pid_ge_10 = False
        for k, tk in enumerate(ticks_16hz):
            idxs = tick_to_indices[int(tk)]
            ct_rows = _dedup_sorted_rows_by_pid(idxs, row_teams, row_pids, 3)
            t_rows = _dedup_sorted_rows_by_pid(idxs, row_teams, row_pids, 2)

            if cfg.require_10_players and (len(ct_rows) < 5 or len(t_rows) < 5):
                round_valid = False
                break

            for s, ri in enumerate(ct_rows[:5]):
                ct_features[k, s] = row_feats[ri]
                ct_mask[k, s] = True
                ct_alive[k, s] = bool(row_alive[ri])
                pid = int(row_pids[ri])
                ct_player_ids[k, s] = pid
                if pid < 0 or pid >= 10:
                    saw_pid_ge_10 = True
                elif collect_eval_meta:
                    eval_pitch[k, pid] = row_pitch[ri]
                    eval_yaw[k, pid] = row_yaw[ri]
                    eval_aw[k, pid] = row_aw[ri]
                    eval_has_bomb[k, pid] = bool(row_has_bomb[ri])
                    eval_has_def[k, pid] = bool(row_has_defuser[ri])
                    eval_is_ct[k, pid] = True
                    eval_alive[k, pid] = bool(row_alive[ri])
                    eval_slot[k, pid] = s

            for s, ri in enumerate(t_rows[:5]):
                t_features[k, s] = row_feats[ri]
                t_mask[k, s] = True
                t_alive[k, s] = bool(row_alive[ri])
                pid = int(row_pids[ri])
                t_player_ids[k, s] = pid
                if pid < 0 or pid >= 10:
                    saw_pid_ge_10 = True
                elif collect_eval_meta:
                    eval_pitch[k, pid] = row_pitch[ri]
                    eval_yaw[k, pid] = row_yaw[ri]
                    eval_aw[k, pid] = row_aw[ri]
                    eval_has_bomb[k, pid] = bool(row_has_bomb[ri])
                    eval_has_def[k, pid] = bool(row_has_defuser[ri])
                    eval_is_ct[k, pid] = False
                    eval_alive[k, pid] = bool(row_alive[ri])
                    eval_slot[k, pid] = s

            used_rows = ct_rows[:5] + t_rows[:5]
            if used_rows:
                ct_score_step[k] = float(row_ct_scores[used_rows[0]])
                t_score_step[k] = float(row_t_scores[used_rows[0]])

        if not round_valid:
            _bump_skip("lt_10_players")
            continue
        if not ct_mask.any() or not t_mask.any():
            _bump_skip("invalid_team_mask")
            continue
        if saw_pid_ge_10:
            _bump_skip("pid_ge_10")
            if collect_eval_meta:
                logger.warning(
                    "Match %s round %d contains player_id outside [0, 9] (ignored in 10-player eval arrays)",
                    match_id,
                    r_info.round_idx,
                )

        ev_r = events_by_round.get(r_info.round_idx)
        if ev_r is not None and not ev_r.empty:
            ev_mask = (
                (ev_r["tick"] >= r_info.round_freeze_end)
                & (ev_r["tick"] <= r_info.round_end)
                & ev_r["tick"].notna()
            ).fillna(False).to_numpy(dtype=bool)
            round_events = ev_r[ev_mask]
        else:
            round_events = events_df.iloc[0:0]

        bomb_planted, time_since_plant, bomb_pos, bomb_site = _compute_bomb_schedule(
            round_events, ticks_16hz
        )

        # Build CT-perspective global_features (K, 27).
        global_ct = np.zeros((k_len, GLOBAL_FEATURE_DIM), dtype=np.float32)
        ct_alive_cnt = ct_alive.sum(axis=1).astype(np.float32)
        t_alive_cnt = t_alive.sum(axis=1).astype(np.float32)
        alive_diff = (ct_alive_cnt - t_alive_cnt).astype(np.float32)

        ct_hp_tot = (ct_features[:, :, _P_IDX["health"]] * ct_alive.astype(np.float32)).sum(axis=1)
        t_hp_tot = (t_features[:, :, _P_IDX["health"]] * t_alive.astype(np.float32)).sum(axis=1)
        hp_diff = (ct_hp_tot - t_hp_tot).astype(np.float32)

        ct_def_cnt = (
            ct_features[:, :, _P_IDX["has_defuser"]] * ct_alive.astype(np.float32)
        ).sum(axis=1)
        t_has_bomb = (
            (t_features[:, :, _P_IDX["has_bomb"]] * t_alive.astype(np.float32)).sum(axis=1) > 0.5
        ).astype(np.float32)

        global_ct[:, _G_IDX["own_is_ct"]] = 1.0
        global_ct[:, _G_IDX["bomb_planted"]] = bomb_planted
        global_ct[:, _G_IDX["time_since_plant_sec"]] = time_since_plant
        global_ct[:, _G_IDX["bomb_pos_x"]] = bomb_pos[:, 0]
        global_ct[:, _G_IDX["bomb_pos_y"]] = bomb_pos[:, 1]
        global_ct[:, _G_IDX["bomb_pos_z"]] = bomb_pos[:, 2]
        global_ct[:, _G_IDX["bomb_site_a"]] = (bomb_site == 1).astype(np.float32)
        global_ct[:, _G_IDX["bomb_site_b"]] = (bomb_site == 2).astype(np.float32)
        global_ct[:, _G_IDX["round_time_elapsed_sec"]] = (
            (ticks_16hz - r_info.round_freeze_end).astype(np.float32) / float(DEMO_TICK_RATE)
        )
        global_ct[:, _G_IDX["own_alive_count"]] = ct_alive_cnt
        global_ct[:, _G_IDX["opp_alive_count"]] = t_alive_cnt
        global_ct[:, _G_IDX["alive_diff"]] = alive_diff
        global_ct[:, _G_IDX["own_hp_total"]] = ct_hp_tot
        global_ct[:, _G_IDX["opp_hp_total"]] = t_hp_tot
        global_ct[:, _G_IDX["hp_diff"]] = hp_diff
        global_ct[:, _G_IDX["own_score"]] = ct_score_step
        global_ct[:, _G_IDX["opp_score"]] = t_score_step
        global_ct[:, _G_IDX["own_has_defuser_count"]] = ct_def_cnt
        global_ct[:, _G_IDX["own_has_bomb"]] = 0.0
        global_ct[:, _G_IDX[f"map_{MAP_NAMES[0]}"] :] = map_onehot[None, :]

        done = (ticks_16hz + stride) > r_info.round_end
        denom_ticks = float(max(1, r_info.round_end - r_info.round_freeze_end))
        progress = np.clip(
            (ticks_16hz - r_info.round_freeze_end).astype(np.float32) / denom_ticks,
            0.0,
            1.0,
        ).astype(np.float32)
        heuristic_score = (alive_diff + 0.005 * hp_diff - 1.5 * bomb_planted).astype(np.float32)

        ct_rewards, t_rewards, ct_team_rewards, t_team_rewards = _compute_round_rewards(
            round_events=round_events,
            round_info=r_info,
            ct_mask=ct_mask,
            t_mask=t_mask,
            ct_alive=ct_alive,
            t_alive=t_alive,
            ct_player_ids=ct_player_ids,
            t_player_ids=t_player_ids,
            ticks_16hz=ticks_16hz,
            stride=stride,
            rewards_cfg=cfg.rewards,
        )

        agg_actions = _aggregate_round_actions(
            actions_df=actions_by_round.get(r_info.round_idx, actions_df.iloc[0:0]),
            round_info=r_info,
            ct_mask=ct_mask,
            t_mask=t_mask,
            ct_player_ids=ct_player_ids,
            t_player_ids=t_player_ids,
            ticks_16hz=ticks_16hz,
            stride=stride,
            action_space=space,
        )

        ct_enemy_vis: np.ndarray | None = None
        t_enemy_vis: np.ndarray | None = None
        if vis_pa is not None:
            enemy_vis_10, enemy_boxes, enemy_box_valid, camera_known = _align_round_visibility(
                vis_pa, r_info, ticks_16hz, stride
            )
            ct_enemy_vis = np.zeros((k_len, 5), dtype=bool)
            t_enemy_vis = np.zeros((k_len, 5), dtype=bool)
            for k in range(k_len):
                for s in range(5):
                    cpid = int(ct_player_ids[k, s])
                    if ct_mask[k, s] and 0 <= cpid < 10:
                        ct_enemy_vis[k, s] = enemy_vis_10[k, cpid]
                    tpid = int(t_player_ids[k, s])
                    if t_mask[k, s] and 0 <= tpid < 10:
                        t_enemy_vis[k, s] = enemy_vis_10[k, tpid]
        else:
            enemy_vis_10 = np.zeros((k_len, 10), dtype=bool)
            enemy_boxes = np.zeros((k_len, 10, 10, 4), dtype=np.float32)
            enemy_box_valid = np.zeros((k_len, 10, 10), dtype=bool)
            camera_known = np.zeros((k_len, 10), dtype=bool)

        rt = RoundTrajectory(
            match_id=match_id,
            map_name=map_name,
            round_idx=r_info.round_idx,
            round_freeze_end=r_info.round_freeze_end,
            round_end=r_info.round_end,
            winner=r_info.winner,
            reason=r_info.reason,
            ct_win=1.0 if r_info.winner == "CT" else 0.0,
            ticks=ticks_16hz,
            done=done,
            progress=progress,
            heuristic_score=heuristic_score,
            ct_features=ct_features,
            t_features=t_features,
            ct_mask=ct_mask,
            t_mask=t_mask,
            ct_alive=ct_alive,
            t_alive=t_alive,
            ct_player_ids=ct_player_ids,
            t_player_ids=t_player_ids,
            global_ct=global_ct,
            t_has_bomb=t_has_bomb,
            ct_rewards=ct_rewards,
            t_rewards=t_rewards,
            ct_delta_pitch=agg_actions["ct"]["delta_pitch"],
            ct_delta_yaw=agg_actions["ct"]["delta_yaw"],
            ct_buttons_mask=agg_actions["ct"]["buttons_mask"],
            ct_weapon_select=agg_actions["ct"]["weapon_select"],
            ct_pitch_bin=agg_actions["ct"]["pitch_bin"],
            ct_yaw_bin=agg_actions["ct"]["yaw_bin"],
            ct_weapon_class=agg_actions["ct"]["weapon_class"],
            t_delta_pitch=agg_actions["t"]["delta_pitch"],
            t_delta_yaw=agg_actions["t"]["delta_yaw"],
            t_buttons_mask=agg_actions["t"]["buttons_mask"],
            t_weapon_select=agg_actions["t"]["weapon_select"],
            t_pitch_bin=agg_actions["t"]["pitch_bin"],
            t_yaw_bin=agg_actions["t"]["yaw_bin"],
            t_weapon_class=agg_actions["t"]["weapon_class"],
            ct_enemy_visible=ct_enemy_vis,
            t_enemy_visible=t_enemy_vis,
            ct_team_rewards=ct_team_rewards,
            t_team_rewards=t_team_rewards,
        )
        round_trajs.append(rt)

        if collect_eval_meta:
            eval_extras.append(
                {
                    "ct_actions": agg_actions["ct"],
                    "t_actions": agg_actions["t"],
                    "pitch": eval_pitch,
                    "yaw": eval_yaw,
                    "active_weapon_id": eval_aw,
                    "has_bomb": eval_has_bomb,
                    "has_defuser": eval_has_def,
                    "player_is_ct": eval_is_ct,
                    "player_alive": eval_alive,
                    "player_slot": eval_slot,
                    "enemy_visible": enemy_vis_10,
                    "enemy_boxes": enemy_boxes,
                    "enemy_box_valid": enemy_box_valid,
                    "camera_known": camera_known,
                    "events_df": round_events.reset_index(drop=True),
                }
            )

    return MatchTrajectory(
        match_id=match_id, map_name=map_name, split=split, rounds=round_trajs
    ), eval_extras


def build_match_trajectories_from_tables(
    match_id: str,
    map_name: str,
    states_table: pa.Table | pd.DataFrame,
    actions_table: pa.Table | pd.DataFrame,
    events_table: pa.Table | pd.DataFrame,
    visibility_table: pa.Table | pd.DataFrame | None = None,
    *,
    split: str = "train",
    config: TrajectoryBuildConfig | None = None,
    action_space: ActionSpace | None = None,
    skip_counts: dict[str, int] | None = None,
) -> MatchTrajectory:
    """Build 16 Hz `MatchTrajectory` directly from in-memory Parquet tables or DataFrames."""
    match_traj, _ = _build_rounds_internal(
        match_id=match_id,
        map_name=map_name,
        split=split,
        states_table=states_table,
        actions_table=actions_table,
        events_table=events_table,
        visibility_table=visibility_table,
        config=config,
        action_space=action_space,
        collect_eval_meta=False,
        skip_counts=skip_counts,
    )
    return match_traj


def build_match_trajectories(
    hub: CounterStrikeHub,
    match_id: str,
    *,
    split: str = "train",
    config: TrajectoryBuildConfig | None = None,
    action_space: ActionSpace | None = None,
    skip_counts: dict[str, int] | None = None,
) -> MatchTrajectory:
    """Download Parquet tables via `CounterStrikeHub.download_table` and build 16 Hz trajectories."""
    cfg = config or TrajectoryBuildConfig()
    map_name = hub.match_map(match_id)

    states_path = hub.download_table(match_id, "states")
    actions_path = hub.download_table(match_id, "actions")
    events_path = hub.download_table(match_id, "events")

    states_table = _read_parquet_projected(states_path, _STATE_PROJECTED_COLS)
    actions_table = _read_parquet_projected(actions_path, _ACTION_PROJECTED_COLS)
    events_table = pq.read_table(events_path)

    vis_table = None
    if cfg.include_visibility:
        vis_path = hub.download_table(match_id, "visibility")
        vis_table = pq.read_table(vis_path)

    return build_match_trajectories_from_tables(
        match_id=match_id,
        map_name=map_name,
        states_table=states_table,
        actions_table=actions_table,
        events_table=events_table,
        visibility_table=vis_table,
        split=split,
        config=cfg,
        action_space=action_space,
        skip_counts=skip_counts,
    )


def _round_to_cache_dict(rt: RoundTrajectory, feature_dtype: torch.dtype) -> dict[str, Any]:
    d: dict[str, Any] = {
        "match_id": rt.match_id,
        "map_name": rt.map_name,
        "round_idx": int(rt.round_idx),
        "round_freeze_end": int(rt.round_freeze_end),
        "round_end": int(rt.round_end),
        "winner": rt.winner,
        "reason": rt.reason,
        "ct_win": float(rt.ct_win),
        "ticks": torch.from_numpy(rt.ticks.astype(np.int64, copy=False)),
        "done": torch.from_numpy(rt.done.astype(bool, copy=False)),
        "progress": torch.from_numpy(rt.progress.astype(np.float32, copy=False)),
        "heuristic_score": torch.from_numpy(rt.heuristic_score.astype(np.float32, copy=False)),
        "ct_features": torch.from_numpy(rt.ct_features).to(dtype=feature_dtype),
        "t_features": torch.from_numpy(rt.t_features).to(dtype=feature_dtype),
        "ct_mask": torch.from_numpy(rt.ct_mask.astype(bool, copy=False)),
        "t_mask": torch.from_numpy(rt.t_mask.astype(bool, copy=False)),
        "ct_alive": torch.from_numpy(rt.ct_alive.astype(bool, copy=False)),
        "t_alive": torch.from_numpy(rt.t_alive.astype(bool, copy=False)),
        "ct_player_ids": torch.from_numpy(rt.ct_player_ids.astype(np.int64, copy=False)),
        "t_player_ids": torch.from_numpy(rt.t_player_ids.astype(np.int64, copy=False)),
        "global_ct": torch.from_numpy(rt.global_ct.astype(np.float32, copy=False)),
        "t_has_bomb": torch.from_numpy(rt.t_has_bomb.astype(np.float32, copy=False)),
        "ct_rewards": torch.from_numpy(rt.ct_rewards.astype(np.float32, copy=False)),
        "t_rewards": torch.from_numpy(rt.t_rewards.astype(np.float32, copy=False)),
        "ct_delta_pitch": torch.from_numpy(rt.ct_delta_pitch.astype(np.float32, copy=False)),
        "ct_delta_yaw": torch.from_numpy(rt.ct_delta_yaw.astype(np.float32, copy=False)),
        "ct_buttons_mask": torch.from_numpy(rt.ct_buttons_mask.astype(np.int32)),
        "ct_weapon_select": torch.from_numpy(rt.ct_weapon_select.astype(np.int32, copy=False)),
        "ct_pitch_bin": torch.from_numpy(rt.ct_pitch_bin.astype(np.int64, copy=False)),
        "ct_yaw_bin": torch.from_numpy(rt.ct_yaw_bin.astype(np.int64, copy=False)),
        "ct_weapon_class": torch.from_numpy(rt.ct_weapon_class.astype(np.int64, copy=False)),
        "t_delta_pitch": torch.from_numpy(rt.t_delta_pitch.astype(np.float32, copy=False)),
        "t_delta_yaw": torch.from_numpy(rt.t_delta_yaw.astype(np.float32, copy=False)),
        "t_buttons_mask": torch.from_numpy(rt.t_buttons_mask.astype(np.int32)),
        "t_weapon_select": torch.from_numpy(rt.t_weapon_select.astype(np.int32, copy=False)),
        "t_pitch_bin": torch.from_numpy(rt.t_pitch_bin.astype(np.int64, copy=False)),
        "t_yaw_bin": torch.from_numpy(rt.t_yaw_bin.astype(np.int64, copy=False)),
        "t_weapon_class": torch.from_numpy(rt.t_weapon_class.astype(np.int64, copy=False)),
    }
    if rt.ct_enemy_visible is not None:
        d["ct_enemy_visible"] = torch.from_numpy(rt.ct_enemy_visible.astype(bool, copy=False))
    if rt.t_enemy_visible is not None:
        d["t_enemy_visible"] = torch.from_numpy(rt.t_enemy_visible.astype(bool, copy=False))
    if rt.ct_team_rewards is not None:
        d["ct_team_rewards"] = torch.from_numpy(rt.ct_team_rewards.astype(np.float32, copy=False))
    if rt.t_team_rewards is not None:
        d["t_team_rewards"] = torch.from_numpy(rt.t_team_rewards.astype(np.float32, copy=False))
    return d


def _cache_dict_to_round(d: dict[str, Any]) -> RoundTrajectory:
    return RoundTrajectory(
        match_id=str(d["match_id"]),
        map_name=str(d["map_name"]),
        round_idx=int(d["round_idx"]),
        round_freeze_end=int(d["round_freeze_end"]),
        round_end=int(d["round_end"]),
        winner=str(d["winner"]),
        reason=str(d["reason"]),
        ct_win=float(d["ct_win"]),
        ticks=d["ticks"].numpy(),
        done=d["done"].numpy(),
        progress=d["progress"].numpy(),
        heuristic_score=d["heuristic_score"].numpy(),
        ct_features=d["ct_features"].to(dtype=torch.float32).numpy(),
        t_features=d["t_features"].to(dtype=torch.float32).numpy(),
        ct_mask=d["ct_mask"].numpy(),
        t_mask=d["t_mask"].numpy(),
        ct_alive=d["ct_alive"].numpy(),
        t_alive=d["t_alive"].numpy(),
        ct_player_ids=d["ct_player_ids"].numpy(),
        t_player_ids=d["t_player_ids"].numpy(),
        global_ct=d["global_ct"].to(dtype=torch.float32).numpy(),
        t_has_bomb=d["t_has_bomb"].to(dtype=torch.float32).numpy(),
        ct_rewards=d["ct_rewards"].to(dtype=torch.float32).numpy(),
        t_rewards=d["t_rewards"].to(dtype=torch.float32).numpy(),
        ct_delta_pitch=d["ct_delta_pitch"].to(dtype=torch.float32).numpy(),
        ct_delta_yaw=d["ct_delta_yaw"].to(dtype=torch.float32).numpy(),
        ct_buttons_mask=d["ct_buttons_mask"].numpy().astype(np.uint16),
        ct_weapon_select=d["ct_weapon_select"].numpy(),
        ct_pitch_bin=d["ct_pitch_bin"].numpy(),
        ct_yaw_bin=d["ct_yaw_bin"].numpy(),
        ct_weapon_class=d["ct_weapon_class"].numpy(),
        t_delta_pitch=d["t_delta_pitch"].to(dtype=torch.float32).numpy(),
        t_delta_yaw=d["t_delta_yaw"].to(dtype=torch.float32).numpy(),
        t_buttons_mask=d["t_buttons_mask"].numpy().astype(np.uint16),
        t_weapon_select=d["t_weapon_select"].numpy(),
        t_pitch_bin=d["t_pitch_bin"].numpy(),
        t_yaw_bin=d["t_yaw_bin"].numpy(),
        t_weapon_class=d["t_weapon_class"].numpy(),
        ct_enemy_visible=d["ct_enemy_visible"].numpy() if "ct_enemy_visible" in d else None,
        t_enemy_visible=d["t_enemy_visible"].numpy() if "t_enemy_visible" in d else None,
        ct_team_rewards=(
            d["ct_team_rewards"].to(dtype=torch.float32).numpy() if "ct_team_rewards" in d else None
        ),
        t_team_rewards=(
            d["t_team_rewards"].to(dtype=torch.float32).numpy() if "t_team_rewards" in d else None
        ),
    )


def save_match_cache(
    match_traj: MatchTrajectory,
    path: str | Path,
    *,
    cache_dtype: str = "float32",
    skip_counts: dict[str, int] | None = None,
) -> Path:
    """Save a `MatchTrajectory` atomically as pure torch tensors (`pickle_protocol=4`)."""
    dtype = torch.float16 if cache_dtype == "float16" else torch.float32
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "match_id": match_traj.match_id,
        "map_name": match_traj.map_name,
        "split": match_traj.split,
        "rounds": [_round_to_cache_dict(rt, dtype) for rt in match_traj.rounds],
    }
    if skip_counts is not None:
        payload["skip_counts"] = dict(skip_counts)
    tmp = target.with_suffix(target.suffix + f".tmp.{os.getpid()}")
    torch.save(payload, tmp, pickle_protocol=4)
    os.replace(tmp, target)
    return target


def load_match_cache(path: str | Path) -> MatchTrajectory:
    """Load a cached `.pt` `MatchTrajectory`."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    rounds = [_cache_dict_to_round(r) for r in payload["rounds"]]
    return MatchTrajectory(
        match_id=str(payload["match_id"]),
        map_name=str(payload["map_name"]),
        split=str(payload["split"]),
        rounds=rounds,
    )


def prepare_stage1_cache(
    hub: CounterStrikeHub,
    split: str,
    *,
    traj_cache_dir: str | Path = ".cache/cs2/stage1_traj",
    config: TrajectoryBuildConfig | None = None,
    map_name: str | None = None,
    max_matches: int | None = None,
    overwrite: bool = False,
    stats_out: dict[str, Any] | None = None,
) -> list[Path]:
    """Build and cache 16 Hz Parquet trajectories for all matches in `split`."""
    if split not in ("train", "val", "test"):
        raise ValueError(f"split must be train, val, or test; got {split!r}")
    cfg = config or TrajectoryBuildConfig()
    space = _get_action_space()
    out_dir = Path(traj_cache_dir) / hub.release / split
    out_dir.mkdir(parents=True, exist_ok=True)

    match_ids = hub.split_match_ids(split=split, map_name=map_name)
    if max_matches is not None:
        match_ids = match_ids[: int(max_matches)]

    paths: list[Path] = []
    skip_totals: dict[str, int] = {}
    n_cached = 0
    n_built = 0
    total_rounds = 0
    total_steps = 0

    for idx, mid in enumerate(match_ids):
        cache_path = out_dir / f"{mid}.pt"
        if cache_path.exists() and not overwrite:
            n_cached += 1
            if stats_out is not None:
                cached = torch.load(cache_path, map_location="cpu", weights_only=False)
                c_rounds = cached.get("rounds", [])
                total_rounds += len(c_rounds)
                total_steps += sum(int(r["ticks"].shape[0]) for r in c_rounds)
                for rk, rv in cached.get("skip_counts", {}).items():
                    skip_totals[rk] = skip_totals.get(rk, 0) + int(rv)
                del cached
            paths.append(cache_path)
            continue
        match_skips: dict[str, int] = {}
        match_traj = build_match_trajectories(
            hub,
            mid,
            split=split,
            config=cfg,
            action_space=space,
            skip_counts=match_skips,
        )
        n_built += 1
        total_rounds += len(match_traj.rounds)
        total_steps += sum(len(rt.ticks) for rt in match_traj.rounds)
        for rk, rv in match_skips.items():
            skip_totals[rk] = skip_totals.get(rk, 0) + int(rv)
        if match_skips:
            logger.info(
                "prepare_stage1_cache[%s] match=%s rounds=%d skips=%s",
                split,
                mid,
                len(match_traj.rounds),
                match_skips,
            )
        elif (idx + 1) % 25 == 0 or (idx + 1) == len(match_ids):
            logger.info(
                "prepare_stage1_cache[%s] progress %d/%d matches (rounds=%d, steps=%d)",
                split,
                idx + 1,
                len(match_ids),
                total_rounds,
                total_steps,
            )
        save_match_cache(
            match_traj,
            cache_path,
            cache_dtype=cfg.cache_dtype,
            skip_counts=match_skips,
        )
        paths.append(cache_path)

    logger.info(
        "prepare_stage1_cache[%s] complete: matches=%d (built=%d, cached=%d) rounds=%d steps=%d skips=%s",
        split,
        len(match_ids),
        n_built,
        n_cached,
        total_rounds,
        total_steps,
        skip_totals,
    )
    if stats_out is not None:
        stats_out.clear()
        stats_out.update(
            {
                "split": split,
                "n_matches": len(match_ids),
                "n_built": n_built,
                "n_cached": n_cached,
                "n_rounds": total_rounds,
                "n_steps": total_steps,
                "skip_counts": skip_totals,
            }
        )
    return paths


def compute_train_norm_stats(
    sources: Iterable[Path | str | MatchTrajectory | RoundTrajectory],
    *,
    clip_value: float = 10.0,
    min_std: float = 1e-4,
    mask_dead_players: bool = True,
    save_path: str | Path | None = None,
) -> NormStats:
    """Fit player & symmetric-global normalization stats exclusively on `train` trajectories."""
    p_count = 0
    p_sum = np.zeros(PLAYER_FEATURE_DIM, dtype=np.float64)
    p_sumsq = np.zeros(PLAYER_FEATURE_DIM, dtype=np.float64)

    g_count = 0
    g_sum = np.zeros(GLOBAL_FEATURE_DIM, dtype=np.float64)
    g_sumsq = np.zeros(GLOBAL_FEATURE_DIM, dtype=np.float64)

    def _accum_round(rt: RoundTrajectory) -> None:
        nonlocal p_count, p_sum, p_sumsq, g_count, g_sum, g_sumsq
        ct_m = (rt.ct_mask & rt.ct_alive) if mask_dead_players else rt.ct_mask
        t_m = (rt.t_mask & rt.t_alive) if mask_dead_players else rt.t_mask
        for feats, mask in ((rt.ct_features, ct_m), (rt.t_features, t_m)):
            valid = feats[mask]
            if valid.shape[0] > 0:
                valid64 = valid.astype(np.float64)
                p_count += int(valid64.shape[0])
                p_sum += valid64.sum(axis=0)
                p_sumsq += (valid64 * valid64).sum(axis=0)

        g_ct = rt.global_ct.astype(np.float64)
        g_t = orient_global_features(
            rt.global_ct, False, t_has_bomb=rt.t_has_bomb
        ).astype(np.float64)
        for g_arr in (g_ct, g_t):
            if g_arr.shape[0] > 0:
                g_count += int(g_arr.shape[0])
                g_sum += g_arr.sum(axis=0)
                g_sumsq += (g_arr * g_arr).sum(axis=0)

    for src in sources:
        if isinstance(src, (str, Path)):
            payload = torch.load(Path(src), map_location="cpu", weights_only=False)
            split_val = str(payload.get("split", "train"))
            if split_val != "train":
                raise ValueError(
                    f"Refusing to fit NormStats on non-train split {split_val!r}: {src}"
                )
            for r_dict in payload["rounds"]:
                _accum_round(_cache_dict_to_round(r_dict))
            del payload
        elif isinstance(src, MatchTrajectory):
            if src.split != "train":
                raise ValueError(
                    f"Refusing to fit NormStats on non-train split {src.split!r}: {src.match_id}"
                )
            for rt in src.rounds:
                _accum_round(rt)
        elif isinstance(src, RoundTrajectory):
            _accum_round(src)
        else:
            raise TypeError(f"Unsupported source type for compute_train_norm_stats: {type(src)!r}")

    if p_count == 0 or g_count == 0:
        raise ValueError("Cannot compute NormStats from empty train trajectories")

    p_mean64 = p_sum / float(p_count)
    p_var64 = np.maximum(p_sumsq / float(p_count) - p_mean64 * p_mean64, 0.0)
    p_std64 = np.maximum(np.sqrt(p_var64), float(min_std))

    g_mean64 = g_sum / float(g_count)
    g_var64 = np.maximum(g_sumsq / float(g_count) - g_mean64 * g_mean64, 0.0)
    g_std64 = np.maximum(np.sqrt(g_var64), float(min_std))

    p_mean = np.where(PLAYER_UNSCALED_MASK, 0.0, p_mean64).astype(np.float32)
    p_std = np.where(PLAYER_UNSCALED_MASK, 1.0, p_std64).astype(np.float32)
    g_mean = np.where(GLOBAL_UNSCALED_MASK, 0.0, g_mean64).astype(np.float32)
    g_std = np.where(GLOBAL_UNSCALED_MASK, 1.0, g_std64).astype(np.float32)

    stats = NormStats(
        player_mean=p_mean,
        player_std=p_std,
        global_mean=g_mean,
        global_std=g_std,
        clip_value=float(clip_value),
        min_std=float(min_std),
        fit_split="train",
    )
    if save_path is not None:
        stats.save_json(save_path)
    return stats


def _infer_shared_team_rewards(rewards: np.ndarray, mask: np.ndarray) -> np.ndarray:
    k_len = rewards.shape[0]
    out = np.zeros(k_len, dtype=np.float32)
    for k in range(k_len):
        valid = rewards[k, mask[k]]
        if valid.size > 0:
            out[k] = np.float32(np.median(valid))
    return out


class ParquetTransitionDataset(Dataset):
    """Vectorized 16 Hz transition dataset over alive ego players + all-dead team states."""

    def __init__(
        self,
        sources: Iterable[Path | str | MatchTrajectory | RoundTrajectory],
        *,
        norm_stats: NormStats | None = None,
        mask_dead_players: bool = True,
        feature_dtype: torch.dtype = torch.float32,
        n_step: int = 8,
        gamma: float = 0.995,
    ) -> None:
        eff_n_step = int(n_step)
        eff_gamma = float(gamma)
        if eff_n_step < 1:
            raise ValueError(f"n_step must be >= 1, got {eff_n_step}")
        if not (0.0 <= eff_gamma < 1.0):
            raise ValueError(f"gamma must be in [0, 1), got {eff_gamma}")

        self.norm_stats = norm_stats
        self.mask_dead_players = bool(mask_dead_players)
        self.feature_dtype = feature_dtype
        self.n_step = eff_n_step
        self.gamma = eff_gamma
        self.nstep_discount_scalar = float(eff_gamma ** eff_n_step)
        self._btn_shifts = torch.arange(NUM_BUTTONS, dtype=torch.int32)

        ct_feat_list: list[torch.Tensor] = []
        t_feat_list: list[torch.Tensor] = []
        ct_mask_list: list[torch.Tensor] = []
        t_mask_list: list[torch.Tensor] = []
        ct_alive_list: list[torch.Tensor] = []
        t_alive_list: list[torch.Tensor] = []
        g_ct_list: list[torch.Tensor] = []
        t_bomb_list: list[torch.Tensor] = []
        ct_rew_list: list[torch.Tensor] = []
        t_rew_list: list[torch.Tensor] = []
        ct_team_rew_list: list[torch.Tensor] = []
        t_team_rew_list: list[torch.Tensor] = []
        ct_nstep_rew_list: list[torch.Tensor] = []
        t_nstep_rew_list: list[torch.Tensor] = []
        ct_done_n_list: list[torch.Tensor] = []
        t_done_n_list: list[torch.Tensor] = []
        ct_team_mc_list: list[torch.Tensor] = []
        t_team_mc_list: list[torch.Tensor] = []
        ct_team_nstep_list: list[torch.Tensor] = []
        t_team_nstep_list: list[torch.Tensor] = []
        done_team_n_list: list[torch.Tensor] = []
        ct_dp_list: list[torch.Tensor] = []
        ct_dy_list: list[torch.Tensor] = []
        ct_btn_list: list[torch.Tensor] = []
        ct_pb_list: list[torch.Tensor] = []
        ct_yb_list: list[torch.Tensor] = []
        ct_wc_list: list[torch.Tensor] = []
        t_dp_list: list[torch.Tensor] = []
        t_dy_list: list[torch.Tensor] = []
        t_btn_list: list[torch.Tensor] = []
        t_pb_list: list[torch.Tensor] = []
        t_yb_list: list[torch.Tensor] = []
        t_wc_list: list[torch.Tensor] = []
        done_list: list[torch.Tensor] = []
        prog_list: list[torch.Tensor] = []
        ct_win_list: list[torch.Tensor] = []
        next_step_list: list[torch.Tensor] = []
        next_n_step_list: list[torch.Tensor] = []
        trans_rows: list[torch.Tensor] = []

        offset = 0

        def _compute_nstep_ego(
            rew: torch.Tensor, alive: torch.Tensor, done_b: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            k_len_local = int(rew.shape[0])
            g_ego = torch.zeros((k_len_local, 5), dtype=torch.float32)
            alive_prefix = alive.clone()
            done_ego_n = torch.ones((k_len_local, 5), dtype=torch.bool)
            not_done_prefix = torch.ones((k_len_local,), dtype=torch.bool)
            pow_g = 1.0
            for j in range(eff_n_step):
                vlen = k_len_local - j
                if vlen <= 0:
                    break
                if j > 0:
                    not_done_prefix[:vlen] &= ~done_b[j - 1 : k_len_local - 1]
                    alive_prefix[:vlen] &= alive[j:] & not_done_prefix[:vlen, None]
                g_ego[:vlen] += torch.where(alive_prefix[:vlen], pow_g * rew[j:], 0.0)
                pow_g *= eff_gamma
            if k_len_local > eff_n_step:
                not_done_end = not_done_prefix[: k_len_local - eff_n_step] & (
                    ~done_b[eff_n_step - 1 : k_len_local - 1]
                )
                boot_ok = (
                    alive_prefix[: k_len_local - eff_n_step]
                    & alive[eff_n_step:]
                    & not_done_end[:, None]
                )
                done_ego_n[: k_len_local - eff_n_step] = ~boot_ok
            return g_ego, done_ego_n

        def _append_tensors(
            *,
            k_len: int,
            ct_f: torch.Tensor,
            t_f: torch.Tensor,
            ct_m: torch.Tensor,
            t_m: torch.Tensor,
            ct_a: torch.Tensor,
            t_a: torch.Tensor,
            g_ct: torch.Tensor,
            t_b: torch.Tensor,
            ct_r: torch.Tensor,
            t_r: torch.Tensor,
            ct_tr: torch.Tensor,
            t_tr: torch.Tensor,
            ct_dp: torch.Tensor,
            ct_dy: torch.Tensor,
            ct_btn: torch.Tensor,
            ct_pb: torch.Tensor,
            ct_yb: torch.Tensor,
            ct_wc: torch.Tensor,
            t_dp: torch.Tensor,
            t_dy: torch.Tensor,
            t_btn: torch.Tensor,
            t_pb: torch.Tensor,
            t_yb: torch.Tensor,
            t_wc: torch.Tensor,
            done_t: torch.Tensor,
            prog_t: torch.Tensor,
            ct_win_val: float,
        ) -> None:
            nonlocal offset
            if k_len == 0:
                return
            ct_feat_list.append(ct_f)
            t_feat_list.append(t_f)
            ct_mask_list.append(ct_m)
            t_mask_list.append(t_m)
            ct_alive_list.append(ct_a)
            t_alive_list.append(t_a)
            g_ct_list.append(g_ct)
            t_bomb_list.append(t_b)
            ct_rew_list.append(ct_r)
            t_rew_list.append(t_r)
            ct_team_rew_list.append(ct_tr)
            t_team_rew_list.append(t_tr)

            done_b = done_t > 0.5
            ct_g_ego, ct_dn = _compute_nstep_ego(ct_r, ct_a & ct_m, done_b)
            t_g_ego, t_dn = _compute_nstep_ego(t_r, t_a & t_m, done_b)
            ct_nstep_rew_list.append(ct_g_ego)
            t_nstep_rew_list.append(t_g_ego)
            ct_done_n_list.append(ct_dn)
            t_done_n_list.append(t_dn)

            ct_mc = torch.zeros(k_len, dtype=torch.float32)
            t_mc = torch.zeros(k_len, dtype=torch.float32)
            done_b_list = done_b.tolist()
            ct_tr_vals = ct_tr.tolist()
            t_tr_vals = t_tr.tolist()
            g_ct_run = 0.0
            g_t_run = 0.0
            for k_i in range(k_len - 1, -1, -1):
                cont = 0.0 if done_b_list[k_i] else eff_gamma
                g_ct_run = ct_tr_vals[k_i] + cont * g_ct_run
                g_t_run = t_tr_vals[k_i] + cont * g_t_run
                ct_mc[k_i] = g_ct_run
                t_mc[k_i] = g_t_run
            ct_team_mc_list.append(ct_mc)
            t_team_mc_list.append(t_mc)

            ct_tn = torch.zeros(k_len, dtype=torch.float32)
            t_tn = torch.zeros(k_len, dtype=torch.float32)
            done_tn = torch.ones(k_len, dtype=torch.bool)
            not_done_tn = torch.ones(k_len, dtype=torch.bool)
            pow_g = 1.0
            for j in range(eff_n_step):
                vlen = k_len - j
                if vlen <= 0:
                    break
                if j > 0:
                    not_done_tn[:vlen] &= ~done_b[j - 1 : k_len - 1]
                ct_tn[:vlen] += torch.where(not_done_tn[:vlen], pow_g * ct_tr[j:], 0.0)
                t_tn[:vlen] += torch.where(not_done_tn[:vlen], pow_g * t_tr[j:], 0.0)
                pow_g *= eff_gamma
            if k_len > eff_n_step:
                done_tn[: k_len - eff_n_step] = ~(
                    not_done_tn[: k_len - eff_n_step] & (~done_b[eff_n_step - 1 : k_len - 1])
                )
            ct_team_nstep_list.append(ct_tn)
            t_team_nstep_list.append(t_tn)
            done_team_n_list.append(done_tn)

            ct_dp_list.append(ct_dp)
            ct_dy_list.append(ct_dy)
            ct_btn_list.append(ct_btn)
            ct_pb_list.append(ct_pb)
            ct_yb_list.append(ct_yb)
            ct_wc_list.append(ct_wc)
            t_dp_list.append(t_dp)
            t_dy_list.append(t_dy)
            t_btn_list.append(t_btn)
            t_pb_list.append(t_pb)
            t_yb_list.append(t_yb)
            t_wc_list.append(t_wc)
            done_list.append(done_t)
            prog_list.append(prog_t)
            ct_win_list.append(torch.full((k_len,), float(ct_win_val), dtype=torch.float32))

            local_next = torch.arange(k_len, dtype=torch.int64)
            local_next[:-1] = local_next[1:].clone()
            local_next[-1] = k_len - 1
            next_step_list.append(local_next + offset)

            local_next_n = torch.clamp(
                torch.arange(k_len, dtype=torch.int64) + eff_n_step, max=k_len - 1
            )
            next_n_step_list.append(local_next_n + offset)

            ct_coords = torch.nonzero(ct_a & ct_m, as_tuple=False)
            if ct_coords.numel() > 0:
                trans_rows.append(
                    torch.stack(
                        [
                            ct_coords[:, 0] + offset,
                            torch.ones(ct_coords.shape[0], dtype=torch.int64),
                            ct_coords[:, 1],
                            torch.ones(ct_coords.shape[0], dtype=torch.int64),
                        ],
                        dim=-1,
                    )
                )
            ct_dead_steps = torch.nonzero(
                (~ct_a.any(dim=1)) & ct_m.any(dim=1), as_tuple=False
            ).reshape(-1)
            if ct_dead_steps.numel() > 0:
                trans_rows.append(
                    torch.stack(
                        [
                            ct_dead_steps + offset,
                            torch.ones(ct_dead_steps.shape[0], dtype=torch.int64),
                            torch.zeros(ct_dead_steps.shape[0], dtype=torch.int64),
                            torch.zeros(ct_dead_steps.shape[0], dtype=torch.int64),
                        ],
                        dim=-1,
                    )
                )

            t_coords = torch.nonzero(t_a & t_m, as_tuple=False)
            if t_coords.numel() > 0:
                trans_rows.append(
                    torch.stack(
                        [
                            t_coords[:, 0] + offset,
                            torch.zeros(t_coords.shape[0], dtype=torch.int64),
                            t_coords[:, 1],
                            torch.ones(t_coords.shape[0], dtype=torch.int64),
                        ],
                        dim=-1,
                    )
                )
            t_dead_steps = torch.nonzero(
                (~t_a.any(dim=1)) & t_m.any(dim=1), as_tuple=False
            ).reshape(-1)
            if t_dead_steps.numel() > 0:
                trans_rows.append(
                    torch.stack(
                        [
                            t_dead_steps + offset,
                            torch.zeros(t_dead_steps.shape[0], dtype=torch.int64),
                            torch.zeros(t_dead_steps.shape[0], dtype=torch.int64),
                            torch.zeros(t_dead_steps.shape[0], dtype=torch.int64),
                        ],
                        dim=-1,
                    )
                )
            offset += k_len

        def _append_round(rt: RoundTrajectory) -> None:
            k_len = len(rt.ticks)
            if k_len == 0:
                return
            ct_team_rew_np = (
                rt.ct_team_rewards
                if rt.ct_team_rewards is not None
                else _infer_shared_team_rewards(rt.ct_rewards, rt.ct_mask)
            )
            t_team_rew_np = (
                rt.t_team_rewards
                if rt.t_team_rewards is not None
                else _infer_shared_team_rewards(rt.t_rewards, rt.t_mask)
            )
            _append_tensors(
                k_len=k_len,
                ct_f=torch.from_numpy(rt.ct_features).to(dtype=feature_dtype).clone(),
                t_f=torch.from_numpy(rt.t_features).to(dtype=feature_dtype).clone(),
                ct_m=torch.from_numpy(rt.ct_mask.astype(bool, copy=False)).clone(),
                t_m=torch.from_numpy(rt.t_mask.astype(bool, copy=False)).clone(),
                ct_a=torch.from_numpy(rt.ct_alive.astype(bool, copy=False)).clone(),
                t_a=torch.from_numpy(rt.t_alive.astype(bool, copy=False)).clone(),
                g_ct=torch.from_numpy(rt.global_ct.astype(np.float32, copy=False)).clone(),
                t_b=torch.from_numpy(rt.t_has_bomb.astype(np.float32, copy=False)).clone(),
                ct_r=torch.from_numpy(rt.ct_rewards.astype(np.float32, copy=False)).clone(),
                t_r=torch.from_numpy(rt.t_rewards.astype(np.float32, copy=False)).clone(),
                ct_tr=torch.from_numpy(ct_team_rew_np.astype(np.float32, copy=False)).clone(),
                t_tr=torch.from_numpy(t_team_rew_np.astype(np.float32, copy=False)).clone(),
                ct_dp=torch.from_numpy(rt.ct_delta_pitch.astype(np.float32, copy=False)).clone(),
                ct_dy=torch.from_numpy(rt.ct_delta_yaw.astype(np.float32, copy=False)).clone(),
                ct_btn=torch.from_numpy(rt.ct_buttons_mask.astype(np.int32)),
                ct_pb=torch.from_numpy(rt.ct_pitch_bin.astype(np.int64, copy=False)).clone(),
                ct_yb=torch.from_numpy(rt.ct_yaw_bin.astype(np.int64, copy=False)).clone(),
                ct_wc=torch.from_numpy(rt.ct_weapon_class.astype(np.int64, copy=False)).clone(),
                t_dp=torch.from_numpy(rt.t_delta_pitch.astype(np.float32, copy=False)).clone(),
                t_dy=torch.from_numpy(rt.t_delta_yaw.astype(np.float32, copy=False)).clone(),
                t_btn=torch.from_numpy(rt.t_buttons_mask.astype(np.int32)),
                t_pb=torch.from_numpy(rt.t_pitch_bin.astype(np.int64, copy=False)).clone(),
                t_yb=torch.from_numpy(rt.t_yaw_bin.astype(np.int64, copy=False)).clone(),
                t_wc=torch.from_numpy(rt.t_weapon_class.astype(np.int64, copy=False)).clone(),
                done_t=torch.from_numpy(rt.done.astype(np.float32)),
                prog_t=torch.from_numpy(rt.progress.astype(np.float32, copy=False)).clone(),
                ct_win_val=float(rt.ct_win),
            )

        def _append_cache_dict(d: dict[str, Any]) -> None:
            k_len = int(d["ticks"].shape[0])
            if k_len == 0:
                return
            ct_m = d["ct_mask"].to(dtype=torch.bool)
            t_m = d["t_mask"].to(dtype=torch.bool)
            ct_r = d["ct_rewards"].to(dtype=torch.float32)
            t_r = d["t_rewards"].to(dtype=torch.float32)
            ct_tr = (
                d["ct_team_rewards"].to(dtype=torch.float32)
                if "ct_team_rewards" in d
                else torch.from_numpy(_infer_shared_team_rewards(ct_r.numpy(), ct_m.numpy()))
            )
            t_tr = (
                d["t_team_rewards"].to(dtype=torch.float32)
                if "t_team_rewards" in d
                else torch.from_numpy(_infer_shared_team_rewards(t_r.numpy(), t_m.numpy()))
            )
            _append_tensors(
                k_len=k_len,
                ct_f=d["ct_features"].to(dtype=feature_dtype),
                t_f=d["t_features"].to(dtype=feature_dtype),
                ct_m=ct_m,
                t_m=t_m,
                ct_a=d["ct_alive"].to(dtype=torch.bool),
                t_a=d["t_alive"].to(dtype=torch.bool),
                g_ct=d["global_ct"].to(dtype=torch.float32),
                t_b=d["t_has_bomb"].to(dtype=torch.float32),
                ct_r=ct_r,
                t_r=t_r,
                ct_tr=ct_tr,
                t_tr=t_tr,
                ct_dp=d["ct_delta_pitch"].to(dtype=torch.float32),
                ct_dy=d["ct_delta_yaw"].to(dtype=torch.float32),
                ct_btn=d["ct_buttons_mask"].to(dtype=torch.int32),
                ct_pb=d["ct_pitch_bin"].to(dtype=torch.int64),
                ct_yb=d["ct_yaw_bin"].to(dtype=torch.int64),
                ct_wc=d["ct_weapon_class"].to(dtype=torch.int64),
                t_dp=d["t_delta_pitch"].to(dtype=torch.float32),
                t_dy=d["t_delta_yaw"].to(dtype=torch.float32),
                t_btn=d["t_buttons_mask"].to(dtype=torch.int32),
                t_pb=d["t_pitch_bin"].to(dtype=torch.int64),
                t_yb=d["t_yaw_bin"].to(dtype=torch.int64),
                t_wc=d["t_weapon_class"].to(dtype=torch.int64),
                done_t=d["done"].to(dtype=torch.float32),
                prog_t=d["progress"].to(dtype=torch.float32),
                ct_win_val=float(d["ct_win"]),
            )

        for src in sources:
            if isinstance(src, (str, Path)):
                payload = torch.load(Path(src), map_location="cpu", weights_only=False)
                for r_dict in payload["rounds"]:
                    _append_cache_dict(r_dict)
                del payload
            elif isinstance(src, MatchTrajectory):
                for rt in src.rounds:
                    _append_round(rt)
            elif isinstance(src, RoundTrajectory):
                _append_round(src)
            else:
                raise TypeError(f"Unsupported dataset source type: {type(src)!r}")

        if offset == 0 or not trans_rows:
            self._init_empty()
            return

        def _cat_and_clear(lst: list[torch.Tensor]) -> torch.Tensor:
            out = torch.cat(lst, dim=0)
            lst.clear()
            return out

        self.ct_features = _cat_and_clear(ct_feat_list)
        self.t_features = _cat_and_clear(t_feat_list)
        self.ct_mask = _cat_and_clear(ct_mask_list)
        self.t_mask = _cat_and_clear(t_mask_list)
        self.ct_alive = _cat_and_clear(ct_alive_list)
        self.t_alive = _cat_and_clear(t_alive_list)
        self.global_ct = _cat_and_clear(g_ct_list)
        self.t_has_bomb = _cat_and_clear(t_bomb_list)
        self.ct_rewards = _cat_and_clear(ct_rew_list)
        self.t_rewards = _cat_and_clear(t_rew_list)
        self.ct_team_rewards = _cat_and_clear(ct_team_rew_list)
        self.t_team_rewards = _cat_and_clear(t_team_rew_list)
        self.ct_nstep_rewards = _cat_and_clear(ct_nstep_rew_list)
        self.t_nstep_rewards = _cat_and_clear(t_nstep_rew_list)
        self.ct_done_n = _cat_and_clear(ct_done_n_list)
        self.t_done_n = _cat_and_clear(t_done_n_list)
        self.ct_team_mc = _cat_and_clear(ct_team_mc_list)
        self.t_team_mc = _cat_and_clear(t_team_mc_list)
        self.ct_team_nstep = _cat_and_clear(ct_team_nstep_list)
        self.t_team_nstep = _cat_and_clear(t_team_nstep_list)
        self.done_team_n = _cat_and_clear(done_team_n_list)
        self.ct_delta_pitch = _cat_and_clear(ct_dp_list)
        self.ct_delta_yaw = _cat_and_clear(ct_dy_list)
        self.ct_buttons_mask = _cat_and_clear(ct_btn_list)
        self.ct_pitch_bin = _cat_and_clear(ct_pb_list)
        self.ct_yaw_bin = _cat_and_clear(ct_yb_list)
        self.ct_weapon_class = _cat_and_clear(ct_wc_list)
        self.t_delta_pitch = _cat_and_clear(t_dp_list)
        self.t_delta_yaw = _cat_and_clear(t_dy_list)
        self.t_buttons_mask = _cat_and_clear(t_btn_list)
        self.t_pitch_bin = _cat_and_clear(t_pb_list)
        self.t_yaw_bin = _cat_and_clear(t_yb_list)
        self.t_weapon_class = _cat_and_clear(t_wc_list)
        self.done = _cat_and_clear(done_list)
        self.progress = _cat_and_clear(prog_list)
        self.ct_win = _cat_and_clear(ct_win_list)
        self.next_step_idx = _cat_and_clear(next_step_list)
        self.next_n_step_idx = _cat_and_clear(next_n_step_list)

        trans_table = _cat_and_clear(trans_rows)
        self.trans_step_idx = trans_table[:, 0]
        self.trans_is_ct = trans_table[:, 1].to(dtype=torch.bool)
        self.trans_slot_idx = trans_table[:, 2]
        self.trans_has_ego_action = trans_table[:, 3].to(dtype=torch.bool)

    def _init_empty(self) -> None:
        self.trans_step_idx = torch.zeros(0, dtype=torch.int64)
        self.trans_is_ct = torch.zeros(0, dtype=torch.bool)
        self.trans_slot_idx = torch.zeros(0, dtype=torch.int64)
        self.trans_has_ego_action = torch.zeros(0, dtype=torch.bool)
        self.ct_nstep_rewards = torch.zeros((0, 5), dtype=torch.float32)
        self.t_nstep_rewards = torch.zeros((0, 5), dtype=torch.float32)
        self.ct_done_n = torch.zeros((0, 5), dtype=torch.bool)
        self.t_done_n = torch.zeros((0, 5), dtype=torch.bool)
        self.ct_team_mc = torch.zeros(0, dtype=torch.float32)
        self.t_team_mc = torch.zeros(0, dtype=torch.float32)
        self.ct_team_nstep = torch.zeros(0, dtype=torch.float32)
        self.t_team_nstep = torch.zeros(0, dtype=torch.float32)
        self.done_team_n = torch.zeros(0, dtype=torch.bool)
        self.next_n_step_idx = torch.zeros(0, dtype=torch.int64)

    def __len__(self) -> int:
        return int(self.trans_step_idx.shape[0])

    def _gather_batch(self, indices: torch.Tensor) -> dict[str, Any]:
        step_ids = self.trans_step_idx[indices]
        next_ids = self.next_step_idx[step_ids]
        next_n_ids = self.next_n_step_idx[step_ids]
        is_ct = self.trans_is_ct[indices]
        slots = self.trans_slot_idx[indices]
        has_ego = self.trans_has_ego_action[indices]

        ct_m = (self.ct_mask & self.ct_alive) if self.mask_dead_players else self.ct_mask
        t_m = (self.t_mask & self.t_alive) if self.mask_dead_players else self.t_mask

        cur_ct_f = self.ct_features[step_ids].to(dtype=torch.float32)
        cur_t_f = self.t_features[step_ids].to(dtype=torch.float32)
        cur_ct_m = ct_m[step_ids]
        cur_t_m = t_m[step_ids]

        nxt_ct_f = self.ct_features[next_ids].to(dtype=torch.float32)
        nxt_t_f = self.t_features[next_ids].to(dtype=torch.float32)
        nxt_ct_m = ct_m[next_ids]
        nxt_t_m = t_m[next_ids]

        nxt_n_ct_f = self.ct_features[next_n_ids].to(dtype=torch.float32)
        nxt_n_t_f = self.t_features[next_n_ids].to(dtype=torch.float32)
        nxt_n_ct_m = ct_m[next_n_ids]
        nxt_n_t_m = t_m[next_n_ids]

        ct_sel = is_ct[:, None, None]
        ct_sel_m = is_ct[:, None]

        own_team = torch.where(ct_sel, cur_ct_f, cur_t_f)
        own_mask = torch.where(ct_sel_m, cur_ct_m, cur_t_m)
        opp_team = torch.where(ct_sel, cur_t_f, cur_ct_f)
        opp_mask = torch.where(ct_sel_m, cur_t_m, cur_ct_m)

        next_own_team = torch.where(ct_sel, nxt_ct_f, nxt_t_f)
        next_own_mask = torch.where(ct_sel_m, nxt_ct_m, nxt_t_m)
        next_opp_team = torch.where(ct_sel, nxt_t_f, nxt_ct_f)
        next_opp_mask = torch.where(ct_sel_m, nxt_t_m, nxt_ct_m)

        next_n_own_team = torch.where(ct_sel, nxt_n_ct_f, nxt_n_t_f)
        next_n_own_mask = torch.where(ct_sel_m, nxt_n_ct_m, nxt_n_t_m)
        next_n_opp_team = torch.where(ct_sel, nxt_n_t_f, nxt_n_ct_f)
        next_n_opp_mask = torch.where(ct_sel_m, nxt_n_t_m, nxt_n_ct_m)

        global_state = orient_global_features(
            self.global_ct[step_ids], is_ct, t_has_bomb=self.t_has_bomb[step_ids]
        )
        next_global_state = orient_global_features(
            self.global_ct[next_ids], is_ct, t_has_bomb=self.t_has_bomb[next_ids]
        )
        next_n_global_state = orient_global_features(
            self.global_ct[next_n_ids], is_ct, t_has_bomb=self.t_has_bomb[next_n_ids]
        )

        if self.norm_stats is not None:
            own_team = self.norm_stats.normalize_player(own_team, mask=own_mask)
            opp_team = self.norm_stats.normalize_player(opp_team, mask=opp_mask)
            next_own_team = self.norm_stats.normalize_player(next_own_team, mask=next_own_mask)
            next_opp_team = self.norm_stats.normalize_player(next_opp_team, mask=next_opp_mask)
            next_n_own_team = self.norm_stats.normalize_player(
                next_n_own_team, mask=next_n_own_mask
            )
            next_n_opp_team = self.norm_stats.normalize_player(
                next_n_opp_team, mask=next_n_opp_mask
            )
            global_state = self.norm_stats.normalize_global(global_state)
            next_global_state = self.norm_stats.normalize_global(next_global_state)
            next_n_global_state = self.norm_stats.normalize_global(next_n_global_state)

        b_idx = torch.arange(len(indices), dtype=torch.int64)
        ego_slot_feat = torch.where(
            has_ego.unsqueeze(-1),
            own_team[b_idx, slots],
            own_team.new_zeros((len(indices), own_team.shape[-1])),
        )

        ego_reward = torch.where(
            is_ct, self.ct_rewards[step_ids, slots], self.t_rewards[step_ids, slots]
        )
        team_reward = torch.where(
            is_ct, self.ct_team_rewards[step_ids], self.t_team_rewards[step_ids]
        )
        reward = torch.where(has_ego, ego_reward, team_reward)

        ego_nstep_rew = torch.where(
            is_ct, self.ct_nstep_rewards[step_ids, slots], self.t_nstep_rewards[step_ids, slots]
        )
        team_nstep_rew = torch.where(
            is_ct, self.ct_team_nstep[step_ids], self.t_team_nstep[step_ids]
        )
        nstep_reward = torch.where(has_ego, ego_nstep_rew, team_nstep_rew)

        ego_done_n = torch.where(
            is_ct, self.ct_done_n[step_ids, slots], self.t_done_n[step_ids, slots]
        )
        done_n = torch.where(has_ego, ego_done_n, self.done_team_n[step_ids]).to(
            dtype=torch.float32
        )
        nstep_discount = torch.full(
            (len(indices),), self.nstep_discount_scalar, dtype=torch.float32
        )

        own_team_won = torch.where(
            is_ct, self.ct_win[step_ids], 1.0 - self.ct_win[step_ids]
        ).to(dtype=torch.float32)
        team_mc_return = torch.where(
            is_ct, self.ct_team_mc[step_ids], self.t_team_mc[step_ids]
        )
        own_alive_count = (
            torch.where(
                is_ct.unsqueeze(-1),
                self.ct_mask[step_ids] & self.ct_alive[step_ids],
                self.t_mask[step_ids] & self.t_alive[step_ids],
            )
            .to(dtype=torch.float32)
            .sum(dim=1)
            .clamp_min(1.0)
        )
        team_step_weight = 1.0 / own_alive_count

        dp = torch.where(
            is_ct, self.ct_delta_pitch[step_ids, slots], self.t_delta_pitch[step_ids, slots]
        )
        dy = torch.where(
            is_ct, self.ct_delta_yaw[step_ids, slots], self.t_delta_yaw[step_ids, slots]
        )
        pb = torch.where(
            is_ct, self.ct_pitch_bin[step_ids, slots], self.t_pitch_bin[step_ids, slots]
        )
        yb = torch.where(
            is_ct, self.ct_yaw_bin[step_ids, slots], self.t_yaw_bin[step_ids, slots]
        )
        wc = torch.where(
            is_ct, self.ct_weapon_class[step_ids, slots], self.t_weapon_class[step_ids, slots]
        )
        btn_mask = torch.where(
            is_ct, self.ct_buttons_mask[step_ids, slots], self.t_buttons_mask[step_ids, slots]
        )
        buttons = ((btn_mask.unsqueeze(-1) >> self._btn_shifts) & 1).to(dtype=torch.float32)

        return {
            "own_team": own_team,
            "own_mask": own_mask,
            "opp_team": opp_team,
            "opp_mask": opp_mask,
            "global_state": global_state,
            "ego_slot_idx": slots,
            "ego_slot_feat": ego_slot_feat,
            "has_ego_action": has_ego.to(dtype=torch.float32),
            "ego_action": {
                "pitch_bin": pb,
                "yaw_bin": yb,
                "buttons": buttons,
                "weapon_class": wc,
                "delta_pitch": dp,
                "delta_yaw": dy,
            },
            "reward": reward,
            "nstep_reward": nstep_reward,
            "done_n": done_n,
            "done_team_n": self.done_team_n[step_ids].to(dtype=torch.float32),
            "nstep_discount": nstep_discount,
            "next_own_team": next_own_team,
            "next_own_mask": next_own_mask,
            "next_opp_team": next_opp_team,
            "next_opp_mask": next_opp_mask,
            "next_global_state": next_global_state,
            "next_n_own_team": next_n_own_team,
            "next_n_own_mask": next_n_own_mask,
            "next_n_opp_team": next_n_opp_team,
            "next_n_opp_mask": next_n_opp_mask,
            "next_n_global_state": next_n_global_state,
            "done": self.done[step_ids],
            "ct_win": self.ct_win[step_ids],
            "own_team_won": own_team_won,
            "team_mc_return": team_mc_return,
            "team_nstep_return": team_nstep_rew,
            "team_step_weight": team_step_weight,
            "progress": self.progress[step_ids],
            "own_is_ct": is_ct.to(dtype=torch.float32),
        }

    def __getitem__(self, idx: int) -> dict[str, Any]:
        batch = self._gather_batch(torch.tensor([int(idx)], dtype=torch.int64))
        out: dict[str, Any] = {}
        for key, val in batch.items():
            if isinstance(val, dict):
                out[key] = {k: v[0] for k, v in val.items()}
            else:
                out[key] = val[0]
        return out

    def sample_batch(
        self,
        batch_size: int,
        *,
        generator: torch.Generator | None = None,
        device: torch.device | str | None = None,
    ) -> dict[str, Any]:
        n = len(self)
        if n == 0:
            raise ValueError("Cannot sample from empty ParquetTransitionDataset")
        idx = torch.randint(0, n, (int(batch_size),), generator=generator, dtype=torch.int64)
        batch = self._gather_batch(idx)
        if device is not None:
            dev = torch.device(device)
            moved: dict[str, Any] = {}
            for key, val in batch.items():
                if isinstance(val, dict):
                    moved[key] = {k: v.to(dev) for k, v in val.items()}
                else:
                    moved[key] = val.to(dev)
            return moved
        return batch


def load_eval_round_data_from_tables(
    match_id: str,
    map_name: str,
    states_table: pa.Table | pd.DataFrame,
    actions_table: pa.Table | pd.DataFrame,
    events_table: pa.Table | pd.DataFrame,
    visibility_table: pa.Table | pd.DataFrame | None = None,
    *,
    norm_stats: NormStats | None = None,
    mask_dead_players: bool = True,
    config: TrajectoryBuildConfig | None = None,
    action_space: ActionSpace | None = None,
) -> list[EvalRoundData]:
    """Build per-round normalized evaluation data directly from tables."""
    cfg = config or TrajectoryBuildConfig(include_visibility=True)
    match_traj, extras = _build_rounds_internal(
        match_id=match_id,
        map_name=map_name,
        split="eval",
        states_table=states_table,
        actions_table=actions_table,
        events_table=events_table,
        visibility_table=visibility_table,
        config=cfg,
        action_space=action_space,
        collect_eval_meta=True,
    )

    results: list[EvalRoundData] = []
    for rt, ex in zip(match_traj.rounds, extras, strict=True):
        global_t = orient_global_features(rt.global_ct, False, t_has_bomb=rt.t_has_bomb)
        ct_m = (rt.ct_mask & rt.ct_alive) if mask_dead_players else rt.ct_mask
        t_m = (rt.t_mask & rt.t_alive) if mask_dead_players else rt.t_mask
        if norm_stats is not None:
            ct_norm = norm_stats.normalize_player(rt.ct_features, mask=ct_m)
            t_norm = norm_stats.normalize_player(rt.t_features, mask=t_m)
            g_ct_norm = norm_stats.normalize_global(rt.global_ct)
            g_t_norm = norm_stats.normalize_global(global_t)
        else:
            ct_norm = (
                np.where(ct_m[..., None], rt.ct_features, np.float32(0.0)).astype(np.float32)
                if mask_dead_players
                else rt.ct_features
            )
            t_norm = (
                np.where(t_m[..., None], rt.t_features, np.float32(0.0)).astype(np.float32)
                if mask_dead_players
                else rt.t_features
            )
            g_ct_norm = rt.global_ct
            g_t_norm = global_t

        results.append(
            EvalRoundData(
                match_id=rt.match_id,
                map_name=rt.map_name,
                round_idx=rt.round_idx,
                round_freeze_end=rt.round_freeze_end,
                round_end=rt.round_end,
                winner=rt.winner,
                reason=rt.reason,
                ct_win=rt.ct_win,
                ticks=rt.ticks,
                done=rt.done,
                progress=rt.progress,
                heuristic_score=rt.heuristic_score,
                ct_features_norm=ct_norm,
                t_features_norm=t_norm,
                ct_mask=rt.ct_mask,
                t_mask=rt.t_mask,
                ct_alive=rt.ct_alive,
                t_alive=rt.t_alive,
                global_ct_norm=g_ct_norm,
                global_t_norm=g_t_norm,
                ct_player_ids=rt.ct_player_ids,
                t_player_ids=rt.t_player_ids,
                ct_actions=ex["ct_actions"],
                t_actions=ex["t_actions"],
                pitch=ex["pitch"],
                yaw=ex["yaw"],
                active_weapon_id=ex["active_weapon_id"],
                has_bomb=ex["has_bomb"],
                has_defuser=ex["has_defuser"],
                player_is_ct=ex["player_is_ct"],
                player_alive=ex["player_alive"],
                player_slot=ex["player_slot"],
                enemy_visible=ex["enemy_visible"],
                enemy_boxes=ex["enemy_boxes"],
                enemy_box_valid=ex["enemy_box_valid"],
                camera_known=ex["camera_known"],
                events_df=ex["events_df"],
            )
        )
    return results


def load_eval_round_data(
    hub: CounterStrikeHub,
    match_id: str,
    *,
    norm_stats: NormStats | None = None,
    mask_dead_players: bool = True,
    config: TrajectoryBuildConfig | None = None,
    action_space: ActionSpace | None = None,
) -> list[EvalRoundData]:
    """Download Parquet tables via `CounterStrikeHub.download_table` and build `EvalRoundData`."""
    map_name = hub.match_map(match_id)
    states_path = hub.download_table(match_id, "states")
    actions_path = hub.download_table(match_id, "actions")
    events_path = hub.download_table(match_id, "events")
    vis_path = hub.download_table(match_id, "visibility")

    states_table = _read_parquet_projected(states_path, _STATE_PROJECTED_COLS)
    actions_table = _read_parquet_projected(actions_path, _ACTION_PROJECTED_COLS)
    events_table = pq.read_table(events_path)
    vis_table = pq.read_table(vis_path)

    return load_eval_round_data_from_tables(
        match_id=match_id,
        map_name=map_name,
        states_table=states_table,
        actions_table=actions_table,
        events_table=events_table,
        visibility_table=vis_table,
        norm_stats=norm_stats,
        mask_dead_players=mask_dead_players,
        config=config,
        action_space=action_space,
    )


def compute_eval_round_rewards(
    er: EvalRoundData,
    *,
    rewards_config: RewardConfig | None = None,
    tick_stride: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Recompute per-step `(ct_rewards, t_rewards, ct_team_rewards, t_team_rewards)` for an `EvalRoundData`."""
    rw = rewards_config or RewardConfig()
    ri = RoundInfo(
        round_idx=int(er.round_idx),
        round_freeze_end=int(er.round_freeze_end),
        round_end=int(er.round_end),
        winner=str(er.winner),
        reason=str(er.reason),
    )
    return _compute_round_rewards(
        er.events_df,
        ri,
        er.ct_mask,
        er.t_mask,
        er.ct_alive,
        er.t_alive,
        er.ct_player_ids,
        er.t_player_ids,
        er.ticks,
        int(tick_stride),
        rw,
    )


__all__ = [
    "EvalRoundData",
    "FIREARM_IDS",
    "GLOBAL_FEATURE_DIM",
    "GLOBAL_UNSCALED_MASK",
    "MAP_NAMES",
    "MatchTrajectory",
    "NormStats",
    "PARQUET_GLOBAL_FEATURE_NAMES",
    "PARQUET_PLAYER_FEATURE_NAMES",
    "PLAYER_FEATURE_DIM",
    "PLAYER_UNSCALED_MASK",
    "ParquetTransitionDataset",
    "RewardConfig",
    "RoundInfo",
    "RoundTrajectory",
    "TrajectoryBuildConfig",
    "build_match_trajectories",
    "build_match_trajectories_from_tables",
    "compute_eval_round_rewards",
    "compute_train_norm_stats",
    "extract_live_rounds",
    "load_eval_round_data",
    "load_eval_round_data_from_tables",
    "load_match_cache",
    "orient_global_features",
    "prepare_stage1_cache",
    "save_match_cache",
]


def reward_config_from_dict(data: dict[str, Any]) -> RewardConfig:
    """Instantiate `RewardConfig` from a YAML config dictionary."""
    valid_keys = set(asdict(RewardConfig()).keys())
    filtered = {k: float(v) for k, v in data.items() if k in valid_keys}
    return RewardConfig(**filtered)
