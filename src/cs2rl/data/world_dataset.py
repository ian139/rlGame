"""Stage 3 latent shard I/O, co-visible multi-POV mining, telemetry extraction, and Dataset."""

from __future__ import annotations

import math
import os
import pickle
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfFileSystem
from torch.utils.data import Dataset, Sampler

from cs2rl.data.hub import CounterStrikeHub
from cs2rl.data.pack import ShardGroupedSampler
from cs2rl.data.schema import plucker_rays_from_cameras

WORLD_SHARD_REQUIRED_KEYS: tuple[str, ...] = (
    "latents",
    "delta_pitch",
    "delta_yaw",
    "buttons",
    "weapon_select",
    "is_scoped",
    "fx",
    "view_matrix",
    "projection",
    "valid_frames",
    "camera_valid",
    "alive",
    "player_positions",
    "player_hp",
    "bomb_planted",
    "bomb_coords",
)

WORLD_SHARD_EXPECTED_DTYPES: dict[str, torch.dtype] = {
    "latents": torch.float16,
    "delta_pitch": torch.float32,
    "delta_yaw": torch.float32,
    "buttons": torch.uint8,
    "weapon_select": torch.int64,
    "is_scoped": torch.bool,
    "fx": torch.float32,
    "view_matrix": torch.float32,
    "projection": torch.float32,
    "valid_frames": torch.bool,
    "camera_valid": torch.bool,
    "alive": torch.bool,
    "player_positions": torch.float32,
    "player_hp": torch.float32,
    "bomb_planted": torch.bool,
    "bomb_coords": torch.float32,
}

WORLD_SHARD_OPTIONAL_KEYS: tuple[str, ...] = (
    "depth",
    "enemy_mask",
    "ticks",
    "player_ids",
    "pov_ids",
    "is_ct",
    "player_alive",
)

WORLD_VIEW_KEYS: tuple[str, ...] = (
    "latents",
    "delta_pitch",
    "delta_yaw",
    "buttons",
    "weapon_select",
    "is_scoped",
    "fx",
    "plucker",
    "view_matrix",
    "projection",
    "valid_frames",
    "camera_valid",
    "depth",
    "enemy_mask",
    "player_alive",
    "player_ids",
    "pov_ids",
    "is_ct",
)

WORLD_ROUND_TELEMETRY_KEYS: tuple[str, ...] = (
    "alive",
    "player_positions",
    "player_hp",
    "bomb_planted",
    "bomb_coords",
    "ticks",
)

_COVISIBLE_COLUMNS: tuple[str, ...] = (
    "match_id",
    "map",
    "split",
    "round_idx",
    "start_frame",
    "start_tick",
    "num_frames",
    "is_covisible",
    "covisible_frames",
    "shared_target_frames",
    "max_covisible_povs",
    "covisible_pov_mask",
)


@dataclass(frozen=True)
class _MockVAEConfig:
    scaling_factor: float = 0.13025


class _MockDiagonalGaussianDistribution:
    """Minimal Gaussian distribution container matching diffusers' `latent_dist` API."""

    def __init__(self, mean: torch.Tensor):
        self.mean = mean

    def sample(self, generator: torch.Generator | None = None) -> torch.Tensor:
        return self.mean

    def mode(self) -> torch.Tensor:
        return self.mean


@dataclass(frozen=True)
class _MockEncoderOutput:
    latent_dist: _MockDiagonalGaussianDistribution


@dataclass(frozen=True)
class _MockDecoderOutput:
    sample: torch.Tensor


class MockImageVAE(nn.Module):
    """Deterministic pure-PyTorch 8x-spatial 4-ch image VAE for offline CPU tests and dry-runs."""

    def __init__(
        self,
        in_channels: int = 3,
        latent_channels: int = 4,
        scaling_factor: float = 0.13025,
        seed: int = 0,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.latent_channels = int(latent_channels)
        self.scaling_factor = float(scaling_factor)
        self.config = _MockVAEConfig(scaling_factor=self.scaling_factor)

        self.pool = nn.AvgPool2d(kernel_size=8, stride=8)
        self.proj = nn.Conv2d(self.in_channels, self.latent_channels, kernel_size=1, bias=True)
        self.deproj = nn.Conv2d(self.latent_channels, self.in_channels, kernel_size=1, bias=True)

        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        with torch.no_grad():
            w_enc = torch.randn(self.latent_channels, self.in_channels, 1, 1, generator=gen) * 0.5
            b_enc = torch.zeros(self.latent_channels)
            self.proj.weight.copy_(w_enc)
            self.proj.bias.copy_(b_enc)

            w_dec = torch.randn(self.in_channels, self.latent_channels, 1, 1, generator=gen) * 0.5
            b_dec = torch.zeros(self.in_channels)
            self.deproj.weight.copy_(w_dec)
            self.deproj.bias.copy_(b_dec)

        self.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> _MockEncoderOutput:
        """Encode `(N, 3, H, W)` normalized RGB into `(N, 4, H // 8, W // 8)` latents."""
        x_cast = x.to(dtype=self.proj.weight.dtype)
        z = self.proj(self.pool(x_cast)) / self.scaling_factor
        return _MockEncoderOutput(latent_dist=_MockDiagonalGaussianDistribution(z))

    @torch.no_grad()
    def decode(self, z: torch.Tensor) -> _MockDecoderOutput:
        """Decode `(N, 4, H_lat, W_lat)` latents back to `(N, 3, H_lat * 8, W_lat * 8)`."""
        z_cast = z.to(dtype=self.deproj.weight.dtype) * self.scaling_factor
        rgb = F.interpolate(self.deproj(z_cast), scale_factor=8, mode="bilinear", align_corners=False)
        return _MockDecoderOutput(sample=rgb)


def compute_anchor_relative_plucker(
    view_matrix: torch.Tensor | np.ndarray,
    projection: torch.Tensor | np.ndarray,
    valid_frames: torch.Tensor | np.ndarray,
    camera_valid: torch.Tensor | np.ndarray,
    height: int = 18,
    width: int = 32,
    origin_scale: float = 1000.0,
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Compute anchor-relative Plucker rays `(..., V, T, 6, H, W)`.

    Anchors on the first frame `(v, t)` where `camera_valid[v, t] & valid_frames[v, t]`
    and the view matrix is finite and invertible, in every mode (`V=1` and `V>1`).
    If no valid frame exists, returns finite zeros.
    """
    vm_np = (
        view_matrix.detach().cpu().numpy()
        if torch.is_tensor(view_matrix)
        else np.asarray(view_matrix)
    )
    proj_np = (
        projection.detach().cpu().numpy()
        if torch.is_tensor(projection)
        else np.asarray(projection)
    )
    valid_np = (
        valid_frames.detach().cpu().numpy().astype(bool)
        if torch.is_tensor(valid_frames)
        else np.asarray(valid_frames, dtype=bool)
    )
    cam_valid_np = (
        camera_valid.detach().cpu().numpy().astype(bool)
        if torch.is_tensor(camera_valid)
        else np.asarray(camera_valid, dtype=bool)
    )

    if vm_np.shape[-2:] != (4, 4) or proj_np.shape != vm_np.shape:
        raise ValueError(
            f"Expected matching (..., 4, 4) view_matrix and projection, got {vm_np.shape} vs {proj_np.shape}"
        )
    if valid_np.shape != vm_np.shape[:-2] or cam_valid_np.shape != vm_np.shape[:-2]:
        raise ValueError(
            f"Mask shapes {valid_np.shape} / {cam_valid_np.shape} do not match leading dims {vm_np.shape[:-2]}"
        )

    if vm_np.ndim == 5:
        items = [
            compute_anchor_relative_plucker(
                vm_np[b],
                proj_np[b],
                valid_np[b],
                cam_valid_np[b],
                height=height,
                width=width,
                origin_scale=origin_scale,
                dtype=dtype,
            )
            for b in range(vm_np.shape[0])
        ]
        return torch.stack(items, dim=0)
    if vm_np.ndim != 4:
        raise ValueError(
            f"Expected 4D (V, T, 4, 4) or 5D (B, V, T, 4, 4) view_matrix, got {vm_np.shape}"
        )

    v_dim, t_dim = vm_np.shape[:2]
    anchor_mask = cam_valid_np & valid_np
    coords = np.argwhere(anchor_mask)
    anchor_vm: np.ndarray | None = None
    for v_i, t_i in coords:
        cand = np.asarray(vm_np[int(v_i), int(t_i)], dtype=np.float64)
        if np.isfinite(cand).all() and abs(np.linalg.det(cand)) >= 1e-12:
            anchor_vm = cand
            break

    if anchor_vm is None:
        return torch.zeros((v_dim, t_dim, 6, int(height), int(width)), dtype=dtype)

    rays = plucker_rays_from_cameras(
        vm_np,
        proj_np,
        height=int(height),
        width=int(width),
        origin_scale=float(origin_scale),
        anchor_view_matrix=anchor_vm,
    )
    rays[~cam_valid_np] = 0.0
    return torch.from_numpy(rays).to(dtype=dtype)


def _assert_no_numpy_or_raw_rgb(obj: Any, prefix: str = "") -> None:
    """Reject NumPy arrays and raw `uint8` RGB tensors before saving a latent shard."""
    if isinstance(obj, np.ndarray):
        raise TypeError(
            f"NumPy array found at {prefix!r}; latent shards must contain native torch.Tensor only"
        )
    if isinstance(obj, dict):
        for k, v in obj.items():
            child = f"{prefix}.{k}" if prefix else str(k)
            _assert_no_numpy_or_raw_rgb(v, child)
        return
    if isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _assert_no_numpy_or_raw_rgb(item, f"{prefix}[{idx}]")
        return
    if torch.is_tensor(obj):
        leaf = prefix.split(".")[-1].split("[")[0]
        if leaf == "rgb" and obj.dtype == torch.uint8:
            raise ValueError("Raw uint8 RGB tensors must never be saved in latent shards")


def save_world_latent_shard(tensors: dict[str, Any], out_path: str | Path) -> Path:
    """Save native `torch.Tensor` Stage 3 latent shard with explicit `pickle_protocol=4`."""
    if not isinstance(tensors, dict):
        raise TypeError(f"Expected dict of tensors, got {type(tensors).__name__}")
    _assert_no_numpy_or_raw_rgb(tensors)

    path = Path(out_path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    try:
        torch.save(tensors, tmp, pickle_protocol=4)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return path


def validate_world_latent_shard(
    loaded: Any,
    path: str | Path = "<shard>",
    *,
    validate_schema: bool = True,
) -> dict[str, torch.Tensor]:
    """Validate that a loaded latent shard is a well-formed `dict[str, torch.Tensor]`."""
    if not isinstance(loaded, dict):
        raise TypeError(f"Expected dict payload in {path}, got {type(loaded).__name__}")
    for k, v in loaded.items():
        if not isinstance(k, str):
            raise TypeError(f"Expected string key in {path}, got {type(k).__name__}")
        if not torch.is_tensor(v):
            raise ValueError(f"Non-tensor value at key {k!r} in {path}: {type(v).__name__}")

    if not validate_schema:
        return loaded

    missing = [k for k in WORLD_SHARD_REQUIRED_KEYS if k not in loaded]
    if missing:
        raise ValueError(f"Latent shard {path} is missing required keys: {missing}")

    for k, expected_dtype in WORLD_SHARD_EXPECTED_DTYPES.items():
        actual_dtype = loaded[k].dtype
        if actual_dtype != expected_dtype:
            raise TypeError(
                f"Key {k!r} in {path} has dtype {actual_dtype}, expected {expected_dtype}"
            )

    if "depth" in loaded and loaded["depth"].dtype != torch.float16:
        raise TypeError(f"Optional key 'depth' in {path} has dtype {loaded['depth'].dtype}, expected float16")
    if "enemy_mask" in loaded and loaded["enemy_mask"].dtype not in (torch.uint8, torch.bool):
        raise TypeError(
            f"Optional key 'enemy_mask' in {path} has dtype {loaded['enemy_mask'].dtype}, expected uint8 or bool"
        )
    if "ticks" in loaded and loaded["ticks"].dtype != torch.int64:
        raise TypeError(f"Optional key 'ticks' in {path} has dtype {loaded['ticks'].dtype}, expected int64")

    lat = loaded["latents"]
    if lat.ndim not in (5, 6):
        raise ValueError(f"Expected 'latents' ndim 5 or 6 in {path}, got shape {tuple(lat.shape)}")
    if lat.ndim == 5:
        lead_vt = tuple(lat.shape[:2])
        lead_t = (int(lat.shape[1]),)
        lead_v = (int(lat.shape[0]),)
    else:
        lead_vt = tuple(lat.shape[:3])
        lead_t = (int(lat.shape[0]), int(lat.shape[2]))
        lead_v = tuple(lat.shape[:2])

    expected_shapes: dict[str, tuple[int, ...]] = {
        "delta_pitch": lead_vt,
        "delta_yaw": lead_vt,
        "buttons": (*lead_vt, 12),
        "weapon_select": lead_vt,
        "is_scoped": lead_vt,
        "fx": lead_vt,
        "view_matrix": (*lead_vt, 4, 4),
        "projection": (*lead_vt, 4, 4),
        "valid_frames": lead_vt,
        "camera_valid": lead_vt,
        "alive": (*lead_t, 10),
        "player_positions": (*lead_t, 10, 3),
        "player_hp": (*lead_t, 10),
        "bomb_planted": lead_t,
        "bomb_coords": (*lead_t, 3),
    }
    for k, exp_shape in expected_shapes.items():
        if tuple(loaded[k].shape) != exp_shape:
            raise ValueError(
                f"Key {k!r} in {path} has shape {tuple(loaded[k].shape)}, expected {exp_shape}"
            )

    if "ticks" in loaded and tuple(loaded["ticks"].shape) != lead_t:
        raise ValueError(
            f"Optional key 'ticks' in {path} has shape {tuple(loaded['ticks'].shape)}, expected {lead_t}"
        )
    if "depth" in loaded:
        d = loaded["depth"]
        if d.ndim != lat.ndim or tuple(d.shape[: len(lead_vt)]) != lead_vt or d.shape[len(lead_vt)] != 1:
            raise ValueError(
                f"Optional key 'depth' in {path} has incompatible shape {tuple(d.shape)} for {lead_vt}"
            )
    if "enemy_mask" in loaded:
        em = loaded["enemy_mask"]
        if em.ndim != len(lead_vt) + 2 or tuple(em.shape[: len(lead_vt)]) != lead_vt:
            raise ValueError(
                f"Optional key 'enemy_mask' in {path} has incompatible shape {tuple(em.shape)} for {lead_vt}"
            )
    for vk in ("player_ids", "pov_ids", "is_ct"):
        if vk in loaded and tuple(loaded[vk].shape) != lead_v:
            raise ValueError(
                f"Optional key {vk!r} in {path} has shape {tuple(loaded[vk].shape)}, expected {lead_v}"
            )

    return loaded


def load_world_latent_shard(
    path: str | Path,
    map_location: str | torch.device = "cpu",
    *,
    weights_only: bool = True,
    allow_unsafe_pickle: bool = False,
    mmap: bool = False,
    validate_schema: bool = True,
) -> dict[str, torch.Tensor]:
    """Load a Stage 3 latent shard with strict `weights_only=True` default.

    Does NOT silently fall back to `weights_only=False`. Protocol-4 shards trigger
    `Unsupported operand 149` under PyTorch `weights_only=True` and require
    explicit `allow_unsafe_pickle=True`. Every load path validates dict structure,
    tensor values, required keys, exact dtypes, and consistent shapes.
    """
    if not weights_only and not allow_unsafe_pickle:
        raise ValueError("weights_only=False requires allow_unsafe_pickle=True")

    shard_path = Path(path)
    try:
        loaded = torch.load(
            shard_path,
            map_location=map_location,
            weights_only=weights_only,
            mmap=mmap,
        )
    except pickle.UnpicklingError as exc:
        if weights_only and "Unsupported operand 149" in str(exc):
            if not allow_unsafe_pickle:
                raise pickle.UnpicklingError(
                    f"{exc} — shard {shard_path} uses pickle_protocol=4; pass "
                    "allow_unsafe_pickle=True explicitly to load trusted protocol-4 shards."
                ) from exc
            loaded = torch.load(
                shard_path,
                map_location=map_location,
                weights_only=False,
                mmap=mmap,
            )
        else:
            raise

    return validate_world_latent_shard(loaded, shard_path, validate_schema=validate_schema)


def _resolve_visibility_source(
    hub: CounterStrikeHub | None,
    match_id: str,
    *,
    prefer_local: bool,
    visibility_df: pd.DataFrame | str | Path | dict[str, pd.DataFrame | str | Path] | None,
) -> tuple[str | pd.DataFrame, bool]:
    """Return `(source, is_local_or_df)` for a match's visibility table."""
    if visibility_df is not None:
        if isinstance(visibility_df, dict):
            if match_id not in visibility_df:
                raise KeyError(f"match_id {match_id!r} missing from visibility_df mapping")
            src = visibility_df[match_id]
        else:
            src = visibility_df
        if isinstance(src, Path):
            return str(src), True
        if isinstance(src, str):
            return src, True
        if isinstance(src, pd.DataFrame):
            if "match_id" in src.columns:
                return src[src["match_id"] == match_id].copy(), True
            return src, True
        raise TypeError(f"Unsupported visibility_df type: {type(src).__name__}")

    if hub is None:
        raise ValueError("Either hub or visibility_df must be provided to mine_covisible_windows")
    rel = hub.label_relpath(match_id, "visibility")
    local = hub.cache_dir / rel
    if prefer_local and local.exists():
        return str(local), True
    return hub.hf_uri(rel), False


def _query_covisible_ticks(
    vis_source: str | pd.DataFrame,
    *,
    min_covisible_povs: int,
    token: str | None = None,
    match_id: str | None = None,
    pov_slot_df: pd.DataFrame | None = None,
    selected_view_slots: Sequence[int] | None = None,
) -> pd.DataFrame:
    """Query `visibility.parquet` (or an in-memory DataFrame) for >=2-POV enemy co-visible ticks."""
    empty_cols = ["round_idx", "tick", "num_povs_seeing_enemy", "pov_mask", "max_shared_watchers"]
    if isinstance(vis_source, pd.DataFrame):
        if vis_source.empty:
            return pd.DataFrame(columns=empty_cols)
        has_nonempty_players = any(
            isinstance(x, (list, tuple, np.ndarray)) and len(x) > 0 for x in vis_source["players"]
        )
        if not has_nonempty_players:
            return pd.DataFrame(columns=empty_cols)

    if selected_view_slots is not None:
        allowed_slots = sorted({int(s) for s in selected_view_slots})
        if len(allowed_slots) < min_covisible_povs:
            return pd.DataFrame(columns=empty_cols)
    else:
        allowed_slots = None

    con = duckdb.connect()
    try:
        params: list[Any] = []
        if isinstance(vis_source, pd.DataFrame):
            tbl = pa.Table.from_pandas(vis_source, preserve_index=False)
            con.register("vis_tbl", tbl)
            source_expr = "vis_tbl"
            has_match_col = "match_id" in vis_source.columns
        else:
            if str(vis_source).startswith("hf://"):
                con.register_filesystem(HfFileSystem(token=token, block_size=128 * 1024))
            source_expr = "read_parquet(?)"
            params.append(str(vis_source))
            has_match_col = False
            row_count_rows = con.execute(f"SELECT COUNT(*) FROM {source_expr}", [str(vis_source)]).fetchall()
            if not row_count_rows or int(row_count_rows[0][0]) == 0:
                return pd.DataFrame(columns=empty_cols)

        if pov_slot_df is not None and not pov_slot_df.empty:
            con.register("pov_slot_tbl", pa.Table.from_pandas(pov_slot_df, preserve_index=False))
            slot_join = """
                LEFT JOIN pov_slot_tbl m
                  ON CAST(v.round_idx AS BIGINT) = m.round_idx
                 AND CAST(v.pov_idx AS INTEGER) = m.pov_idx
            """
            slot_expr = "COALESCE(m.slot, CAST(v.pov_idx AS INTEGER))"
        else:
            slot_join = ""
            slot_expr = "CAST(v.pov_idx AS INTEGER)"

        match_filter = ""
        if has_match_col and match_id is not None:
            match_filter = "AND CAST(v.match_id AS VARCHAR) = ?"
            params.append(str(match_id))

        slot_filter = ""
        if allowed_slots is not None:
            slot_csv = ",".join(str(s) for s in allowed_slots)
            slot_filter = f"AND {slot_expr} IN ({slot_csv})"

        params.append(int(min_covisible_povs))

        sql = f"""
            WITH raw_hits AS (
                SELECT
                    CAST(v.round_idx AS BIGINT) AS round_idx,
                    CAST(v.tick AS BIGINT) AS tick,
                    {slot_expr} AS view_slot,
                    CAST(pl.player_id AS INTEGER) AS target_id
                FROM {source_expr} v
                {slot_join},
                     UNNEST(v.players) AS t(pl)
                WHERE pl.relation = 'enemy'
                  AND (pl.visible OR pl.line_of_sight)
                  AND NOT pl.smoke_possible
                  AND v.pov_idx >= 0 AND v.pov_idx < 10
                  {match_filter}
                  {slot_filter}
            ),
            tick_agg AS (
                SELECT
                    round_idx,
                    tick,
                    COUNT(DISTINCT view_slot) AS num_povs_seeing_enemy,
                    BIT_OR(1 << view_slot) AS pov_mask
                FROM raw_hits
                GROUP BY round_idx, tick
            ),
            target_agg AS (
                SELECT
                    round_idx,
                    tick,
                    MAX(watchers) AS max_shared_watchers
                FROM (
                    SELECT round_idx, tick, target_id, COUNT(DISTINCT view_slot) AS watchers
                    FROM raw_hits
                    GROUP BY round_idx, tick, target_id
                )
                GROUP BY round_idx, tick
            )
            SELECT
                t.round_idx,
                t.tick,
                t.num_povs_seeing_enemy,
                t.pov_mask,
                COALESCE(s.max_shared_watchers, 0) AS max_shared_watchers
            FROM tick_agg t
            LEFT JOIN target_agg s
              ON t.round_idx = s.round_idx AND t.tick = s.tick
            WHERE t.num_povs_seeing_enemy >= ?
            ORDER BY t.round_idx, t.tick
        """
        return con.execute(sql, params).df()
    finally:
        con.close()


def _build_pov_to_player_slot_map(round_clips: pd.DataFrame) -> dict[int, int]:
    """Map `pov_idx` -> canonical `player_id` slot (`0..9`) for a round's clips."""
    if "pov_idx" not in round_clips.columns or "player_id" not in round_clips.columns:
        return {}
    mapping: dict[int, int] = {}
    for pov_val, pid_val in zip(round_clips["pov_idx"], round_clips["player_id"], strict=False):
        if pd.isna(pov_val) or pd.isna(pid_val):
            continue
        pov_i = int(pov_val)
        pid_i = int(pid_val)
        if 0 <= pov_i < 10 and 0 <= pid_i < 10:
            mapping[pov_i] = pid_i
    return mapping


def _build_match_pov_slot_df(m_clips: pd.DataFrame) -> pd.DataFrame | None:
    """Build per-round `(round_idx, pov_idx, slot)` table mapping `pov_idx` to `player_id`."""
    if "pov_idx" not in m_clips.columns or "player_id" not in m_clips.columns:
        return None
    rows: list[tuple[int, int, int]] = []
    for r_idx, grp in m_clips.groupby("round_idx", sort=False):
        p2s = _build_pov_to_player_slot_map(grp)
        for pov_i, slot_i in p2s.items():
            rows.append((int(r_idx), int(pov_i), int(slot_i)))
    if not rows:
        return None
    return pd.DataFrame(rows, columns=["round_idx", "pov_idx", "slot"])


def mine_covisible_windows(
    hub: CounterStrikeHub | None = None,
    match_ids: list[str] | None = None,
    *,
    split: str | None = None,
    map_name: str | None = None,
    window_frames: int = 128,
    stride_frames: int = 128,
    source_fps: int = 32,
    target_fps: int = 8,
    min_covisible_povs: int = 2,
    min_covisible_frames: int = 4,
    min_covisible_ratio: float | None = None,
    selected_view_slots: Sequence[int] | None = None,
    require_shared_target: bool = False,
    include_non_covisible: bool = True,
    require_full_10_povs: bool = True,
    prefer_local: bool = True,
    visibility_df: pd.DataFrame | str | Path | dict[str, pd.DataFrame | str | Path] | None = None,
    clips_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Mine strided multi-POV round windows and annotate 8 Hz selected-view co-visibility."""
    if window_frames <= 0:
        raise ValueError(f"window_frames must be > 0, got {window_frames}")
    if stride_frames <= 0:
        raise ValueError(f"stride_frames must be > 0, got {stride_frames}")
    if source_fps <= 0 or target_fps <= 0 or source_fps % target_fps != 0:
        raise ValueError(f"target_fps ({target_fps}) must divide source_fps ({source_fps})")
    if min_covisible_povs < 2:
        raise ValueError(f"min_covisible_povs must be >= 2, got {min_covisible_povs}")
    if min_covisible_frames < 1:
        raise ValueError(f"min_covisible_frames must be >= 1, got {min_covisible_frames}")

    temporal_stride = source_fps // target_fps
    if window_frames < temporal_stride:
        raise ValueError(
            f"window_frames ({window_frames}) must be >= temporal_stride ({temporal_stride})"
        )
    steps_target = window_frames // temporal_stride
    eff_min_frames = int(min_covisible_frames)
    if min_covisible_ratio is not None:
        eff_min_frames = max(
            eff_min_frames,
            int(math.ceil(float(min_covisible_ratio) * float(steps_target))),
        )

    if clips_df is not None:
        clips = clips_df.copy()
    else:
        if hub is None:
            raise ValueError("Either hub or clips_df must be provided to mine_covisible_windows")
        clips = hub.clips

    if match_ids is None:
        if hub is not None and clips_df is None:
            match_ids = hub.split_match_ids(split=split, map_name=map_name)
        else:
            sub = clips
            if split is not None and "split" in sub.columns:
                sub = sub[sub["split"] == split]
            if map_name is not None and "map" in sub.columns:
                sub = sub[sub["map"] == map_name]
            match_ids = sub["match_id"].drop_duplicates().astype(str).tolist()

    rows: list[dict[str, Any]] = []
    token = hub.token if hub is not None else None

    for match_id in match_ids:
        m_clips = clips[clips["match_id"] == match_id]
        if split is not None and "split" in m_clips.columns:
            m_clips = m_clips[m_clips["split"] == split]
        if map_name is not None and "map" in m_clips.columns:
            m_clips = m_clips[m_clips["map"] == map_name]
        if m_clips.empty:
            continue

        vis_source, _ = _resolve_visibility_source(
            hub,
            str(match_id),
            prefer_local=prefer_local,
            visibility_df=visibility_df,
        )
        pov_slot_df = _build_match_pov_slot_df(m_clips)
        covis_df = _query_covisible_ticks(
            vis_source,
            min_covisible_povs=min_covisible_povs,
            token=token,
            match_id=str(match_id),
            pov_slot_df=pov_slot_df,
            selected_view_slots=selected_view_slots,
        )

        round_lookup: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        if not covis_df.empty:
            for r_idx, r_grp in covis_df.groupby("round_idx", sort=False):
                r_sorted = r_grp.sort_values("tick")
                round_lookup[int(r_idx)] = (
                    r_sorted["tick"].to_numpy(dtype=np.int64),
                    r_sorted["num_povs_seeing_enemy"].to_numpy(dtype=np.int64),
                    r_sorted["pov_mask"].to_numpy(dtype=np.int64),
                    r_sorted["max_shared_watchers"].to_numpy(dtype=np.int64),
                )

        for r_idx, grp in m_clips.groupby("round_idx", sort=True):
            if require_full_10_povs and len(grp) != 10:
                continue
            round_start_tick = int(grp["frame0_tick"].min())
            tick_stride = int(grp["frame_tick_stride"].iloc[0])
            round_end_tick = int((grp["frame0_tick"] + grp["num_frames"] * grp["frame_tick_stride"]).max())
            total_frames = (round_end_tick - round_start_tick) // tick_stride
            if total_frames < window_frames:
                continue

            r_map = str(grp["map"].iloc[0]) if "map" in grp.columns else ""
            r_split = str(grp["split"].iloc[0]) if "split" in grp.columns else (split or "")

            ticks_arr, npovs_arr, mask_arr, shared_arr = round_lookup.get(
                int(r_idx),
                (
                    np.empty(0, dtype=np.int64),
                    np.empty(0, dtype=np.int64),
                    np.empty(0, dtype=np.int64),
                    np.empty(0, dtype=np.int64),
                ),
            )

            sample_offsets = np.arange(steps_target, dtype=np.int64) * (tick_stride * temporal_stride)

            for start_frame in range(0, total_frames - window_frames + 1, stride_frames):
                start_tick = round_start_tick + start_frame * tick_stride
                sample_ticks = start_tick + sample_offsets

                if len(ticks_arr) > 0:
                    pos = np.searchsorted(ticks_arr, sample_ticks, side="left")
                    in_bounds = pos < len(ticks_arr)
                    matched = np.zeros(steps_target, dtype=bool)
                    if in_bounds.any():
                        matched[in_bounds] = ticks_arr[pos[in_bounds]] == sample_ticks[in_bounds]
                    matched_indices = pos[matched]
                else:
                    matched_indices = np.empty(0, dtype=np.int64)

                if len(matched_indices) > 0:
                    covisible_frames = int(len(matched_indices))
                    shared_target_frames = int((shared_arr[matched_indices] >= 2).sum())
                    max_covisible_povs = int(npovs_arr[matched_indices].max())
                    covisible_pov_mask = int(np.bitwise_or.reduce(mask_arr[matched_indices]))
                else:
                    covisible_frames = 0
                    shared_target_frames = 0
                    max_covisible_povs = 0
                    covisible_pov_mask = 0

                is_covisible = covisible_frames >= eff_min_frames and (
                    (not require_shared_target) or shared_target_frames >= eff_min_frames
                )

                if include_non_covisible or is_covisible:
                    rows.append(
                        {
                            "match_id": str(match_id),
                            "map": r_map,
                            "split": r_split,
                            "round_idx": int(r_idx),
                            "start_frame": int(start_frame),
                            "start_tick": int(start_tick),
                            "num_frames": int(window_frames),
                            "is_covisible": bool(is_covisible),
                            "covisible_frames": covisible_frames,
                            "shared_target_frames": shared_target_frames,
                            "max_covisible_povs": max_covisible_povs,
                            "covisible_pov_mask": covisible_pov_mask,
                        }
                    )

    if not rows:
        return pd.DataFrame(columns=list(_COVISIBLE_COLUMNS))
    return pd.DataFrame(rows, columns=list(_COVISIBLE_COLUMNS))


def compute_covisible_weights(
    is_covisible: np.ndarray | Sequence[bool] | torch.Tensor,
    target_covisible_ratio: float = 0.5,
) -> torch.DoubleTensor:
    """Compute normalized per-window sampling weights to achieve `target_covisible_ratio`."""
    if torch.is_tensor(is_covisible):
        mask = is_covisible.detach().cpu().numpy().astype(bool)
    else:
        mask = np.asarray(is_covisible, dtype=bool)

    n = int(len(mask))
    if n == 0:
        return torch.empty(0, dtype=torch.double)

    n_pos = int(mask.sum())
    n_neg = n - n_pos
    r = float(target_covisible_ratio)
    if n_pos == 0 or n_neg == 0 or r <= 0.0:
        return torch.ones(n, dtype=torch.double)

    weights = np.empty(n, dtype=np.float64)
    if r >= 1.0:
        weights[mask] = n / float(n_pos)
        weights[~mask] = 0.0
    else:
        w_neg = 1.0
        w_pos = (r / (1.0 - r)) * (float(n_neg) / float(n_pos))
        weights[mask] = w_pos
        weights[~mask] = w_neg
        weights *= float(n) / float(weights.sum())

    return torch.as_tensor(weights, dtype=torch.double)


class CoVisibleWeightedSampler(Sampler[int]):
    """Weighted sampler oversampling co-visible multi-POV windows to `target_covisible_ratio`."""

    def __init__(
        self,
        is_covisible: Sequence[bool] | np.ndarray | torch.Tensor,
        target_covisible_ratio: float = 0.5,
        *,
        num_samples: int | None = None,
        replacement: bool = True,
        seed: int = 0,
    ):
        self.weights = compute_covisible_weights(is_covisible, target_covisible_ratio)
        self.num_samples = int(num_samples) if num_samples is not None else len(self.weights)
        self.replacement = bool(replacement)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.num_samples

    def __iter__(self) -> Iterator[int]:
        if len(self.weights) == 0 or self.num_samples == 0:
            return iter(())
        gen = torch.Generator(device="cpu").manual_seed(self.seed + self.epoch)
        drawn = torch.multinomial(
            self.weights,
            self.num_samples,
            replacement=self.replacement,
            generator=gen,
        )
        return iter(int(i) for i in drawn.tolist())


def _coerce_table(obj: pd.DataFrame | pa.Table) -> pd.DataFrame:
    if isinstance(obj, pa.Table):
        return obj.to_pandas()
    if isinstance(obj, pd.DataFrame):
        return obj
    raise TypeError(f"Expected pandas.DataFrame or pyarrow.Table, got {type(obj).__name__}")


def _extract_event_coords(row: dict[str, Any]) -> np.ndarray:
    """Extract `(3,)` bomb coordinates from `player_{x,y,z}` with fallback to `event_{x,y,z}`."""
    px = row.get("player_x")
    py = row.get("player_y")
    pz = row.get("player_z")
    ex = row.get("event_x")
    ey = row.get("event_y")
    ez = row.get("event_z")

    def _pick(primary: Any, fallback: Any) -> float:
        for cand in (primary, fallback):
            if cand is not None and not pd.isna(cand):
                val = float(cand)
                if np.isfinite(val):
                    return val
        return 0.0

    return np.array([_pick(px, ex), _pick(py, ey), _pick(pz, ez)], dtype=np.float32)


def compute_bomb_schedule(
    round_events: pd.DataFrame | pa.Table,
    ticks: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct `(bomb_planted (T,), bomb_coords (T, 3))` across 8 Hz ticks."""
    tick_arr = np.asarray(ticks, dtype=np.int64)
    t_len = int(len(tick_arr))
    bomb_planted = np.zeros(t_len, dtype=bool)
    bomb_coords = np.zeros((t_len, 3), dtype=np.float32)
    if t_len == 0:
        return bomb_planted, bomb_coords

    df = _coerce_table(round_events)
    if df.empty or "event" not in df.columns or "tick" not in df.columns:
        return bomb_planted, bomb_coords

    order_map = {"bomb_planted": 0, "bomb_defused": 1, "bomb_exploded": 2}
    sub = df[df["event"].isin(tuple(order_map))].copy()
    if sub.empty:
        return bomb_planted, bomb_coords

    sub["__tick_num"] = pd.to_numeric(sub["tick"], errors="coerce")
    sub = sub.dropna(subset=["__tick_num"]).copy()
    if sub.empty:
        return bomb_planted, bomb_coords
    sub["__tick_num"] = sub["__tick_num"].astype(np.int64)
    sub["__ev_order"] = sub["event"].map(order_map).astype(np.int64)
    sub = sub.sort_values(["__tick_num", "__ev_order"], kind="mergesort")

    ev_rows = sub.to_dict("records")
    ev_ticks = [int(r["__tick_num"]) for r in ev_rows]

    planted = False
    cur_coords = np.zeros(3, dtype=np.float32)
    ev_ptr = 0
    num_evs = len(ev_rows)

    for t_idx in range(t_len):
        t_val = int(tick_arr[t_idx])
        while ev_ptr < num_evs and ev_ticks[ev_ptr] <= t_val:
            ev_row = ev_rows[ev_ptr]
            ev_name = str(ev_row["event"])
            if ev_name == "bomb_planted":
                planted = True
                cur_coords = _extract_event_coords(ev_row)
            else:
                planted = False
                cur_coords = np.zeros(3, dtype=np.float32)
            ev_ptr += 1
        bomb_planted[t_idx] = planted
        bomb_coords[t_idx] = cur_coords

    return bomb_planted, bomb_coords


def _coerce_player_alive(col: pd.Series) -> pd.Series:
    """Normalize boolean or numeric `player_alive` columns, treating sentinel `255` as `False`."""
    if pd.api.types.is_bool_dtype(col.dtype):
        return col.fillna(False).astype(bool)
    if pd.api.types.is_numeric_dtype(col.dtype):
        num = pd.to_numeric(col, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        return pd.Series(np.isfinite(num) & (num != 0.0) & (num != 255.0), index=col.index, dtype=bool)

    def _parse(val: Any) -> bool:
        if val is None or pd.isna(val):
            return False
        if isinstance(val, (bool, np.bool_)):
            return bool(val)
        if isinstance(val, (int, float, np.integer, np.floating)):
            fval = float(val)
            return bool(np.isfinite(fval) and fval != 0.0 and fval != 255.0)
        return False

    return col.map(_parse).astype(bool)


def extract_round_telemetry(
    states_df: pd.DataFrame | pa.Table,
    events_df: pd.DataFrame | pa.Table,
    round_idx: int,
    ticks: np.ndarray,
    *,
    tick_tolerance: int = 2,
) -> dict[str, np.ndarray]:
    """Extract canonical 10-player `(0..9)` and bomb telemetry aligned to 8 Hz `ticks`."""
    tick_arr = np.asarray(ticks, dtype=np.int64)
    t_len = int(len(tick_arr))
    r_id = int(round_idx)

    alive = np.zeros((t_len, 10), dtype=bool)
    player_positions = np.zeros((t_len, 10, 3), dtype=np.float32)
    player_hp = np.zeros((t_len, 10), dtype=np.float32)

    s_df = _coerce_table(states_df)
    if not s_df.empty and t_len > 0:
        if "round_idx" in s_df.columns:
            s_round = s_df[pd.to_numeric(s_df["round_idx"], errors="coerce") == r_id].copy()
        else:
            s_round = s_df.copy()

        if not s_round.empty:
            s_round["_tick"] = pd.to_numeric(s_round["tick"], errors="coerce")
            s_round["_pid"] = pd.to_numeric(s_round["player_id"], errors="coerce")
            s_round = s_round.dropna(subset=["_tick", "_pid"])
            s_round = s_round[(s_round["_pid"] >= 0) & (s_round["_pid"] < 10)]

            if not s_round.empty:
                s_round["_tick"] = s_round["_tick"].astype(np.int64)
                s_round["_pid"] = s_round["_pid"].astype(np.int64)
                s_round["_alive"] = _coerce_player_alive(s_round["player_alive"])
                s_round["_px"] = pd.to_numeric(s_round["pos_x"], errors="coerce").fillna(0.0).astype(np.float32)
                s_round["_py"] = pd.to_numeric(s_round["pos_y"], errors="coerce").fillna(0.0).astype(np.float32)
                s_round["_pz"] = pd.to_numeric(s_round["pos_z"], errors="coerce").fillna(0.0).astype(np.float32)
                hp_raw = pd.to_numeric(s_round["health"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
                hp_clean = np.where(hp_raw >= 255.0, 0.0, np.clip(hp_raw, 0.0, 100.0)).astype(np.float32)
                s_round["_hp"] = np.where(s_round["_alive"].to_numpy(dtype=bool), hp_clean, 0.0).astype(np.float32)

                for pid, grp in s_round.groupby("_pid", sort=False):
                    slot = int(pid)
                    grp_sorted = grp.sort_values("_tick", kind="mergesort")
                    slot_ticks = grp_sorted["_tick"].to_numpy(dtype=np.int64)
                    slot_alive = grp_sorted["_alive"].to_numpy(dtype=bool)
                    slot_pos = np.stack(
                        [
                            grp_sorted["_px"].to_numpy(dtype=np.float32),
                            grp_sorted["_py"].to_numpy(dtype=np.float32),
                            grp_sorted["_pz"].to_numpy(dtype=np.float32),
                        ],
                        axis=-1,
                    )
                    slot_pos = np.nan_to_num(slot_pos, nan=0.0, posinf=0.0, neginf=0.0)
                    slot_hp = grp_sorted["_hp"].to_numpy(dtype=np.float32)

                    idx = np.searchsorted(slot_ticks, tick_arr, side="right") - 1
                    valid_lookup = (idx >= 0) & ((tick_arr - slot_ticks[np.maximum(idx, 0)]) <= tick_tolerance)
                    matched_t = np.nonzero(valid_lookup)[0]
                    matched_i = idx[valid_lookup]

                    alive[matched_t, slot] = slot_alive[matched_i]
                    player_positions[matched_t, slot] = slot_pos[matched_i]
                    player_hp[matched_t, slot] = slot_hp[matched_i]

    e_df = _coerce_table(events_df)
    if not e_df.empty and "round_idx" in e_df.columns:
        e_round = e_df[pd.to_numeric(e_df["round_idx"], errors="coerce") == r_id]
    else:
        e_round = e_df
    bomb_planted, bomb_coords = compute_bomb_schedule(e_round, tick_arr)

    return {
        "alive": alive,
        "player_positions": player_positions,
        "player_hp": player_hp,
        "bomb_planted": bomb_planted,
        "bomb_coords": bomb_coords,
    }


def _normalize_shard_dict(shard: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Normalize single-window `(V, T, ...)` or batched `(N, V, T, ...)` shard to leading `N`."""
    if "latents" not in shard:
        raise KeyError("Latent shard is missing required 'latents' tensor")
    lat = shard["latents"]
    if lat.ndim == 5:
        out: dict[str, torch.Tensor] = {}
        for k, v in shard.items():
            if torch.is_tensor(v):
                out[k] = v.unsqueeze(0)
        return out
    if lat.ndim == 6:
        return {k: v for k, v in shard.items() if torch.is_tensor(v)}
    raise ValueError(f"Expected latents ndim 5 or 6, got shape {tuple(lat.shape)}")


def _canonicalize_sample(sample: dict[str, Any], *, buttons_as_float: bool = True) -> dict[str, Any]:
    """Ensure canonical dtypes and dead-frame masking on a single `(V, T, ...)` sample."""
    out = dict(sample)
    out["latents"] = out["latents"].to(dtype=torch.float16)
    for k in ("delta_pitch", "delta_yaw", "fx", "view_matrix", "projection"):
        if k in out:
            out[k] = out[k].to(dtype=torch.float32)
    if "buttons" in out:
        out["buttons"] = out["buttons"].to(dtype=torch.float32 if buttons_as_float else torch.uint8)
    if "weapon_select" in out:
        out["weapon_select"] = out["weapon_select"].to(dtype=torch.int64)
    for k in ("is_scoped", "camera_valid", "valid_frames"):
        if k in out:
            out[k] = out[k].to(dtype=torch.bool)
    if "player_alive" in out:
        out["valid_frames"] = out["valid_frames"] & (out["player_alive"] != 0)
        out.pop("player_alive", None)

    out["alive"] = out["alive"].to(dtype=torch.bool)
    out["player_positions"] = out["player_positions"].to(dtype=torch.float32)
    out["player_hp"] = out["player_hp"].to(dtype=torch.float32)
    out["bomb_planted"] = out["bomb_planted"].to(dtype=torch.bool)
    out["bomb_coords"] = out["bomb_coords"].to(dtype=torch.float32)
    if "ticks" in out and torch.is_tensor(out["ticks"]):
        out["ticks"] = out["ticks"].to(dtype=torch.int64)
    if "depth" in out and out["depth"] is not None:
        out["depth"] = out["depth"].to(dtype=torch.float16)
    if "enemy_mask" in out and out["enemy_mask"] is not None:
        out["enemy_mask"] = out["enemy_mask"].to(dtype=torch.uint8)
    return out


class LatentShardDataset(Dataset):
    """Dataset over packed `pickle_protocol=4` Stage 3 latent shards.

    Supports `V=1` (native or sliced/`expand_views=True` from `V=10` packs), synchronized
    `V=2..10` (with on-the-fly anchor-relative Plucker computation in ALL modes),
    `unmatched_round=True` (`V=4` from strictly distinct rounds), `mmap=True`, and optional
    `recon` `depth` / `enemy_mask`.
    """

    def __init__(
        self,
        shard_dir: str | Path,
        *,
        num_views: int | None = None,
        expand_views: bool = False,
        unmatched_round: bool = False,
        view_selection: str | None = None,
        recompute_plucker: bool = True,
        recompute_plucker_on_slice: bool = True,
        plucker_origin_scale: float = 1000.0,
        plucker_height: int | None = None,
        plucker_width: int | None = None,
        plucker_dtype: torch.dtype = torch.float32,
        buttons_as_float: bool = True,
        allow_unsafe_pickle: bool = False,
        mmap: bool = False,
        cache_shards: int = 4,
        seed: int = 0,
    ):
        if view_selection is not None and view_selection not in ("first", "random", "covisible"):
            raise ValueError(f"Unsupported view_selection: {view_selection!r}")
        if expand_views and unmatched_round:
            raise ValueError("expand_views=True is incompatible with unmatched_round=True")
        if expand_views and num_views not in (None, 1):
            raise ValueError(f"expand_views=True requires num_views=1 (or None), got {num_views}")

        self.shard_root = Path(shard_dir).resolve()
        self.expand_views = bool(expand_views)
        self.unmatched_round = bool(unmatched_round)
        self.num_views = 1 if self.expand_views else (int(num_views) if num_views is not None else (4 if unmatched_round else None))
        self._view_selection_arg = view_selection
        self.recompute_plucker = bool(recompute_plucker or recompute_plucker_on_slice)
        self.plucker_origin_scale = float(plucker_origin_scale)
        self.plucker_height = int(plucker_height) if plucker_height is not None else None
        self.plucker_width = int(plucker_width) if plucker_width is not None else None
        self.plucker_dtype = plucker_dtype
        self.buttons_as_float = bool(buttons_as_float)
        self.allow_unsafe_pickle = bool(allow_unsafe_pickle)
        self.mmap = bool(mmap)
        self.cache_shards = max(1, int(cache_shards))
        self.seed = int(seed)
        self.epoch = 0

        self._cache: OrderedDict[str, dict[str, torch.Tensor]] = OrderedDict()

        manifest_path = self.shard_root / "manifest.parquet"
        if manifest_path.exists():
            df = pd.read_parquet(manifest_path).reset_index(drop=True)
            if "shard_file" not in df.columns and "shard_dir" in df.columns:
                df["shard_file"] = df["shard_dir"]
            if "shard_dir" not in df.columns and "shard_file" in df.columns:
                df["shard_dir"] = df["shard_file"]
            if "num_steps" not in df.columns and "num_frames" in df.columns:
                df["num_steps"] = df["num_frames"]
            base_manifest = df
        else:
            pt_files = sorted(self.shard_root.glob("match=*/*.pt"))
            if not pt_files:
                pt_files = sorted(self.shard_root.glob("*.pt"))
            if not pt_files:
                raise FileNotFoundError(f"No manifest.parquet or *.pt shards found in {self.shard_root}")
            rows: list[dict[str, Any]] = []
            for pt_path in pt_files:
                rel = str(pt_path.relative_to(self.shard_root))
                norm = _normalize_shard_dict(
                    load_world_latent_shard(
                        pt_path,
                        map_location="cpu",
                        allow_unsafe_pickle=self.allow_unsafe_pickle,
                        mmap=self.mmap,
                    )
                )
                lat = norm["latents"]
                n, v, t = int(lat.shape[0]), int(lat.shape[1]), int(lat.shape[2])
                for i in range(n):
                    rows.append(
                        {
                            "shard_file": rel,
                            "shard_dir": rel,
                            "index_in_shard": i,
                            "match_id": pt_path.parent.name.removeprefix("match=") if pt_path.parent != self.shard_root else pt_path.stem,
                            "round_idx": i,
                            "sample_key": f"{pt_path.stem}_{i:05d}",
                            "num_views": v,
                            "num_steps": t,
                            "num_frames": t,
                            "is_covisible": False,
                            "covisible_pov_mask": 0,
                        }
                    )
            base_manifest = pd.DataFrame(rows)

        if self.expand_views:
            self.manifest = self._expand_manifest_views(base_manifest)
        else:
            self.manifest = base_manifest

        v_shard_ref: int | None = None
        if not base_manifest.empty and "num_views" in base_manifest.columns:
            v_shard_ref = int(base_manifest["num_views"].iloc[0])

        if view_selection is not None:
            self.view_selection = view_selection
        elif self.num_views is not None and v_shard_ref is not None and self.num_views < v_shard_ref:
            self.view_selection = "covisible"
        else:
            self.view_selection = "first"

        self._round_groups: dict[tuple[str, int], list[int]] = {}
        for idx, row in self.manifest.iterrows():
            key = (str(row.get("match_id", "")), int(row.get("round_idx", idx)))
            self._round_groups.setdefault(key, []).append(int(idx))

        if self.unmatched_round:
            target_v = self.num_views or 4
            if len(self._round_groups) < target_v:
                raise ValueError(
                    f"unmatched_round=True with num_views={target_v} requires at least {target_v} "
                    f"distinct (match_id, round_idx) rounds, found {len(self._round_groups)}"
                )

    def _expand_manifest_views(self, base_manifest: pd.DataFrame) -> pd.DataFrame:
        if base_manifest.empty:
            out = base_manifest.copy()
            out["view_slot"] = pd.Series(dtype="int64")
            return out

        shard_valid_cache: dict[str, np.ndarray] = {}
        for sf in base_manifest["shard_file"].astype(str).unique():
            norm = self._load_shard(sf)
            shard_valid_cache[sf] = norm["valid_frames"].any(dim=-1).cpu().numpy()  # (N, V)

        expanded_rows: list[dict[str, Any]] = []
        for row in base_manifest.to_dict("records"):
            sf = str(row["shard_file"])
            local_i = int(row["index_in_shard"])
            alive_slots = np.nonzero(shard_valid_cache[sf][local_i])[0]
            for v_slot in alive_slots:
                new_row = dict(row)
                new_row["shard_num_views"] = int(row.get("num_views", len(shard_valid_cache[sf][local_i])))
                new_row["num_views"] = 1
                new_row["view_slot"] = int(v_slot)
                new_row["is_covisible"] = False
                new_row["covisible_pov_mask"] = 0
                expanded_rows.append(new_row)

        if not expanded_rows:
            out = base_manifest.iloc[0:0].copy()
            out["view_slot"] = pd.Series(dtype="int64")
            return out
        return pd.DataFrame(expanded_rows).reset_index(drop=True)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.manifest)

    def _load_shard(self, shard_file: str) -> dict[str, torch.Tensor]:
        if shard_file in self._cache:
            self._cache.move_to_end(shard_file)
            return self._cache[shard_file]

        raw = load_world_latent_shard(
            self.shard_root / shard_file,
            map_location="cpu",
            allow_unsafe_pickle=self.allow_unsafe_pickle,
            mmap=self.mmap,
        )
        norm = _normalize_shard_dict(raw)
        self._cache[shard_file] = norm
        while len(self._cache) > self.cache_shards:
            self._cache.popitem(last=False)
        return norm

    def _read_raw_sample(self, idx: int) -> tuple[dict[str, Any], pd.Series]:
        row = self.manifest.iloc[int(idx)]
        shard_file = str(row["shard_file"])
        local_i = int(row["index_in_shard"])
        shard = self._load_shard(shard_file)

        sample: dict[str, Any] = {}
        for k, tensor in shard.items():
            sample[k] = tensor[local_i].clone()
        sample = _canonicalize_sample(sample, buttons_as_float=self.buttons_as_float)

        for meta_key in ("match_id", "sample_key", "map"):
            if meta_key in row and pd.notna(row[meta_key]):
                sample[meta_key] = str(row[meta_key])
        if "round_idx" in row and pd.notna(row["round_idx"]):
            sample["round_idx"] = int(row["round_idx"])
        return sample, row

    def _select_view_indices(
        self,
        sample: dict[str, Any],
        row: pd.Series,
        target_v: int,
        idx: int,
    ) -> list[int]:
        v_shard = int(sample["latents"].shape[0])
        if target_v > v_shard:
            raise ValueError(f"Requested num_views={target_v} exceeds shard views V={v_shard}")
        if target_v == v_shard:
            return list(range(v_shard))

        mode = self._view_selection_arg
        if mode is None:
            mode = "covisible" if target_v < v_shard else "first"

        if mode == "first":
            return list(range(target_v))

        valid_any = sample["valid_frames"].any(dim=-1).numpy()
        valid_slots = [i for i in range(v_shard) if bool(valid_any[i])]
        invalid_slots = [i for i in range(v_shard) if not bool(valid_any[i])]

        if mode == "random":
            rng = np.random.default_rng(self.seed + self.epoch * 1_000_003 + idx)
            rng.shuffle(valid_slots)
            rng.shuffle(invalid_slots)
            return (valid_slots + invalid_slots)[:target_v]

        # "covisible": prioritize views participating in co-visible enemy observations, then valid views.
        pov_mask = int(row.get("covisible_pov_mask", 0) or 0)
        covis_slots = [i for i in valid_slots if (pov_mask >> i) & 1]
        other_valid = [i for i in valid_slots if i not in covis_slots]
        ordered = covis_slots + other_valid + invalid_slots
        return ordered[:target_v]

    def _compute_plucker(self, sample: dict[str, Any]) -> None:
        if "view_matrix" not in sample or "projection" not in sample:
            return
        if "plucker" in sample and not self.recompute_plucker:
            return
        p_h = self.plucker_height or int(sample["latents"].shape[-2])
        p_w = self.plucker_width or int(sample["latents"].shape[-1])
        sample["plucker"] = compute_anchor_relative_plucker(
            sample["view_matrix"],
            sample["projection"],
            sample["valid_frames"],
            sample["camera_valid"],
            height=p_h,
            width=p_w,
            origin_scale=self.plucker_origin_scale,
            dtype=self.plucker_dtype,
        )

    def _get_synced(self, idx: int) -> dict[str, Any]:
        sample, row = self._read_raw_sample(idx)
        v_shard = int(sample["latents"].shape[0])

        if self.expand_views:
            chosen = [int(row["view_slot"])]
            idx_t = torch.tensor(chosen, dtype=torch.long)
            for k in WORLD_VIEW_KEYS:
                if k in sample and torch.is_tensor(sample[k]):
                    sample[k] = sample[k].index_select(0, idx_t)
        elif self.num_views is not None and self.num_views != v_shard:
            chosen = self._select_view_indices(sample, row, self.num_views, idx)
            idx_t = torch.tensor(chosen, dtype=torch.long)
            for k in WORLD_VIEW_KEYS:
                if k in sample and torch.is_tensor(sample[k]):
                    sample[k] = sample[k].index_select(0, idx_t)
        else:
            chosen = list(range(v_shard))

        self._compute_plucker(sample)

        raw_mask = int(row.get("covisible_pov_mask", 0) or 0)
        raw_covis = bool(row.get("is_covisible", False))
        if len(chosen) < 2:
            sample["is_covisible"] = False
            sample["covisible_pov_mask"] = 0
        elif len(chosen) == v_shard:
            sample["is_covisible"] = raw_covis
            sample["covisible_pov_mask"] = raw_mask
        else:
            sel_mask = sum(1 << s for s in chosen)
            overlap = raw_mask & sel_mask
            remapped = 0
            for j, s in enumerate(chosen):
                if (raw_mask >> s) & 1:
                    remapped |= 1 << j
            sample["is_covisible"] = bool(raw_covis and overlap.bit_count() >= 2)
            sample["covisible_pov_mask"] = remapped

        sample["telemetry_valid"] = True
        return sample

    def _get_unmatched(self, idx: int) -> dict[str, Any]:
        target_v = self.num_views or 4
        sample0, row0 = self._read_raw_sample(idx)
        round0 = (str(row0.get("match_id", "")), int(row0.get("round_idx", idx)))

        rng = np.random.default_rng(self.seed + self.epoch * 1_000_003 + idx)
        other_rounds = [r for r in self._round_groups if r != round0]
        chosen_round_indices = rng.choice(len(other_rounds), size=target_v - 1, replace=False)

        picked_indices = [idx]
        for r_pos in chosen_round_indices:
            candidates = self._round_groups[other_rounds[int(r_pos)]]
            picked_indices.append(int(candidates[int(rng.integers(0, len(candidates)))]))

        per_view_samples: list[dict[str, Any]] = []
        for j, item_idx in enumerate(picked_indices):
            s_j = sample0 if j == 0 else self._read_raw_sample(item_idx)[0]
            v_j = int(s_j["latents"].shape[0])
            if v_j == 1:
                slot = 0
            else:
                valid_slots = [
                    i for i in range(v_j) if bool(s_j["valid_frames"][i].any().item())
                ]
                slot = int(valid_slots[int(rng.integers(0, len(valid_slots)))]) if valid_slots else 0

            sliced: dict[str, Any] = {}
            for k in WORLD_VIEW_KEYS:
                if k in s_j and torch.is_tensor(s_j[k]):
                    sliced[k] = s_j[k][slot : slot + 1]
            self._compute_plucker(sliced)
            per_view_samples.append(sliced)

        out: dict[str, Any] = {}
        common_view_keys = [
            k
            for k in WORLD_VIEW_KEYS
            if all(k in sv and torch.is_tensor(sv[k]) for sv in per_view_samples)
        ]
        for k in common_view_keys:
            out[k] = torch.cat([sv[k] for sv in per_view_samples], dim=0)

        for k in WORLD_ROUND_TELEMETRY_KEYS:
            if k in sample0 and torch.is_tensor(sample0[k]):
                out[k] = sample0[k]
        for meta_key in ("match_id", "sample_key", "map", "round_idx"):
            if meta_key in sample0:
                out[meta_key] = sample0[meta_key]
        out["is_covisible"] = False
        out["covisible_pov_mask"] = 0
        out["telemetry_valid"] = False
        return out

    def __getitem__(self, idx: int) -> dict[str, Any]:
        if self.unmatched_round:
            return self._get_unmatched(idx)
        return self._get_synced(idx)


def permute_unmatched_round_batch(
    batch: dict[str, Any],
    *,
    plucker_origin_scale: float = 1000.0,
) -> dict[str, Any]:
    """Permute round membership across batch items for Stage 3b unmatched control.

    Preserves the exact sampled view traces and co-visible oversampling distribution from
    `stage3b_synced` while drawing view `v = 1..V-1` from distinct batch items, recomputing
    per-view self-anchored Plucker rays, and marking `telemetry_valid = False`.
    """
    lat = batch["latents"]
    if lat.ndim != 6:
        raise ValueError(f"Expected batched (B, V, T, C, H, W) latents, got {tuple(lat.shape)}")
    b_dim, v_dim = int(lat.shape[0]), int(lat.shape[1])
    if b_dim < 2:
        raise ValueError(
            f"permute_unmatched_round_batch requires batch size B >= 2, got B={b_dim}"
        )

    out = dict(batch)
    if v_dim <= 1:
        out["telemetry_valid"] = torch.zeros(b_dim, dtype=torch.bool, device=lat.device)
        return out

    # Bijective view-slot permutation across batch items for v >= 1.
    src_by_view: list[list[int]] = []
    for v in range(v_dim):
        if v == 0:
            src_by_view.append(list(range(b_dim)))
        elif b_dim >= v_dim:
            src_by_view.append([(b + v) % b_dim for b in range(b_dim)])
        else:
            src_by_view.append([(b + 1 + ((v - 1) % (b_dim - 1))) % b_dim for b in range(b_dim)])

    for key in WORLD_VIEW_KEYS:
        if key == "plucker" or key not in batch or not torch.is_tensor(batch[key]):
            continue
        tensor = batch[key]
        if tensor.ndim < 2 or int(tensor.shape[0]) != b_dim or int(tensor.shape[1]) != v_dim:
            continue
        permuted_views = []
        for v in range(v_dim):
            idx_t = torch.tensor(src_by_view[v], dtype=torch.long, device=tensor.device)
            permuted_views.append(tensor[:, v].index_select(0, idx_t))
        out[key] = torch.stack(permuted_views, dim=1)

    for opt_flag in ("has_depth", "has_enemy_mask"):
        if opt_flag in batch and torch.is_tensor(batch[opt_flag]):
            flags = batch[opt_flag]
            permuted_flags = torch.stack(
                [flags[torch.tensor(src_by_view[v], dtype=torch.long, device=flags.device)] for v in range(v_dim)],
                dim=1,
            )
            out[opt_flag] = permuted_flags.all(dim=1)

    if "view_matrix" in out and "projection" in out:
        p_h = int(batch["plucker"].shape[-2]) if "plucker" in batch else int(lat.shape[-2])
        p_w = int(batch["plucker"].shape[-1]) if "plucker" in batch else int(lat.shape[-1])
        p_dtype = batch["plucker"].dtype if "plucker" in batch else torch.float32
        vm = out["view_matrix"]
        proj = out["projection"]
        valid = out["valid_frames"]
        cam_valid = out["camera_valid"]
        plucker_b = torch.zeros(
            (b_dim, v_dim, int(lat.shape[2]), 6, p_h, p_w),
            dtype=p_dtype,
        )
        for b in range(b_dim):
            for v in range(v_dim):
                plucker_b[b : b + 1, v : v + 1] = compute_anchor_relative_plucker(
                    vm[b : b + 1, v : v + 1],
                    proj[b : b + 1, v : v + 1],
                    valid[b : b + 1, v : v + 1],
                    cam_valid[b : b + 1, v : v + 1],
                    height=p_h,
                    width=p_w,
                    origin_scale=plucker_origin_scale,
                    dtype=p_dtype,
                ).unsqueeze(0)
        out["plucker"] = plucker_b.to(device=lat.device)

    out["telemetry_valid"] = torch.zeros(b_dim, dtype=torch.bool, device=lat.device)
    if "is_covisible" in out and torch.is_tensor(out["is_covisible"]):
        out["is_covisible"] = torch.zeros(b_dim, dtype=torch.bool, device=lat.device)
    return out


def world_collate_fn(
    batch: list[dict[str, Any]],
    *,
    unmatched_round: bool = False,
    plucker_origin_scale: float = 1000.0,
) -> dict[str, Any]:
    """Collate Stage 3 `LatentShardDataset` items into `(B, V, T, ...)` batches."""
    if not batch:
        raise ValueError("Cannot collate an empty batch")

    out: dict[str, Any] = {}
    optional_recon_keys = ("depth", "enemy_mask")
    meta_tensor_keys = ("round_idx", "covisible_pov_mask")
    meta_bool_keys = ("is_covisible",)
    meta_str_keys = ("match_id", "sample_key", "map")
    excluded = (
        set(optional_recon_keys)
        | set(meta_tensor_keys)
        | set(meta_bool_keys)
        | set(meta_str_keys)
        | {"telemetry_valid"}
    )

    common_tensor_keys = [
        k
        for k in batch[0]
        if k not in excluded and all(k in item and torch.is_tensor(item[k]) for item in batch)
    ]
    for k in common_tensor_keys:
        out[k] = torch.stack([item[k] for item in batch], dim=0)

    for opt_key in optional_recon_keys:
        present = [opt_key in item and item[opt_key] is not None for item in batch]
        out[f"has_{opt_key}"] = torch.tensor(present, dtype=torch.bool)
        if any(present):
            ref = next(item[opt_key] for item in batch if opt_key in item and item[opt_key] is not None)
            out[opt_key] = torch.stack(
                [
                    item[opt_key] if (opt_key in item and item[opt_key] is not None) else torch.zeros_like(ref)
                    for item in batch
                ],
                dim=0,
            )

    out["telemetry_valid"] = torch.tensor(
        [bool(item.get("telemetry_valid", True)) for item in batch],
        dtype=torch.bool,
    )
    if all("is_covisible" in item for item in batch):
        out["is_covisible"] = torch.tensor(
            [bool(item["is_covisible"]) for item in batch],
            dtype=torch.bool,
        )
    if all("covisible_pov_mask" in item for item in batch):
        out["covisible_pov_mask"] = torch.tensor(
            [int(item["covisible_pov_mask"]) for item in batch],
            dtype=torch.int64,
        )
    if all("round_idx" in item for item in batch):
        out["round_idx"] = torch.tensor([int(item["round_idx"]) for item in batch], dtype=torch.int64)
    for sk in meta_str_keys:
        if all(sk in item for item in batch):
            out[sk] = [str(item[sk]) for item in batch]

    if unmatched_round:
        return permute_unmatched_round_batch(out, plucker_origin_scale=plucker_origin_scale)
    return out


__all__ = [
    "WORLD_SHARD_REQUIRED_KEYS",
    "WORLD_SHARD_EXPECTED_DTYPES",
    "WORLD_SHARD_OPTIONAL_KEYS",
    "WORLD_VIEW_KEYS",
    "WORLD_ROUND_TELEMETRY_KEYS",
    "MockImageVAE",
    "ShardGroupedSampler",
    "compute_anchor_relative_plucker",
    "save_world_latent_shard",
    "validate_world_latent_shard",
    "load_world_latent_shard",
    "mine_covisible_windows",
    "compute_covisible_weights",
    "CoVisibleWeightedSampler",
    "compute_bomb_schedule",
    "extract_round_telemetry",
    "LatentShardDataset",
    "permute_unmatched_round_batch",
    "world_collate_fn",
]
