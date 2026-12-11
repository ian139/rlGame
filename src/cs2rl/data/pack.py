"""Compact H.264 + NPZ shard packer, latent shard I/O, and shard-grouped PyTorch Dataset.

Replaces raw `torch.save(np.ndarray)` (which triggered pickle_protocol=2 latin-1 byte doubling
at ~14-18 GB/POV-hr) with:
- Stage 2 video shards: 16 Hz H.264 CRF 24 `rgb.mp4` + `np.savez_compressed` `labels.npz`
  (including bitpacked max-pooled `enemy_mask`), ~0.14-0.25 GB/POV-hr (~19-35 GB for Dust II).
- Stage 3 latent shards: native `torch.Tensor` (`fp16`/`bf16`) saved with `pickle_protocol=4`.
- `ShardGroupedSampler` + bounded shard ring cache in `PackedShardDataset` to avoid random-shard thrashing.
"""

from __future__ import annotations

import io
import json
import logging
import math
import os
import shutil
import tempfile
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import av
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler

from cs2rl.data.dataset import CounterStrikeReader, WindowSpec
from cs2rl.data.schema import _clean_uint_flag, _clean_uint_val

logger = logging.getLogger(__name__)

# Label-only auxiliary supervision targets extracted from raw `.states.npy` during packing.
# IMPORTANT: These arrays are auxiliary supervision targets ONLY and must NEVER be passed as policy inputs.
VITAL_TARGET_NAMES: tuple[str, ...] = (
    "health_norm",
    "armor_norm",
    "has_helmet",
    "has_defuser",
    "has_bomb",
    "is_scoped",
    "is_reloading",
    "ammo_clip_norm",
    "ammo_reserve_norm",
)
NUM_VITAL_TARGETS: int = len(VITAL_TARGET_NAMES)

MANIFEST_COLUMNS: tuple[str, ...] = (
    "shard_dir",
    "index_in_shard",
    "num_views",
    "num_steps",
    "height",
    "width",
    "fps",
    "has_rgb",
    "match_id",
    "round_idx",
    "sample_key",
    "scenario",
    "split",
    "map_name",
    "start_frame",
    "start_tick",
)

SCENARIO_CATEGORY_ORDER: tuple[str, ...] = ("combat_los", "objective", "navigation")
DEFAULT_SCENARIO_WEIGHTS: tuple[float, float, float] = (0.40, 0.15, 0.45)

_COMBAT_LOS_SCENARIOS: frozenset[str] = frozenset(
    {"player_hurt", "player_death", "enemy_los", "combat", "combat_los", "los"}
)
_OBJECTIVE_SCENARIOS: frozenset[str] = frozenset(
    {"bomb_planted", "bomb_defused", "bomb_exploded", "objective", "obj"}
)
_NAVIGATION_SCENARIOS: frozenset[str] = frozenset({"navigation", "nav", "unknown", ""})
_WARNED_UNRECOGNIZED_SCENARIOS: set[str] = set()


def _encode_h264_mp4(
    frames_vtchw: np.ndarray,
    out_path: Path,
    *,
    fps: int = 16,
    crf: int = 24,
    preset: str = "fast",
    gop_size: int = 16,
) -> None:
    """Encode `(N_frames, 3, H, W)` uint8 array to H.264 MP4 with deterministic keyframe intervals."""
    n, c, h, w = frames_vtchw.shape
    if c != 3:
        raise ValueError(f"Expected 3 channels, got {c}")
    if h % 2 != 0 or w % 2 != 0:
        raise ValueError(f"H.264 yuv420p requires even width and height, got {w}x{h}")

    tmp = out_path.with_suffix(".tmp.mp4")
    with av.open(str(tmp), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = w
        stream.height = h
        stream.pix_fmt = "yuv420p"
        stream.options = {
            "crf": str(crf),
            "preset": preset,
            "g": str(gop_size),
            "keyint_min": str(gop_size),
            "sc_threshold": "0",
        }
        for i in range(n):
            hwc = np.ascontiguousarray(np.transpose(frames_vtchw[i], (1, 2, 0)))
            frame = av.VideoFrame.from_ndarray(hwc, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    os.replace(tmp, out_path)


def _decode_all_mp4_rgb(mp4_path: Path) -> np.ndarray:
    """Decode an entire compact shard MP4 into `(N_frames, 3, H, W)` uint8."""
    frames: list[np.ndarray] = []
    with av.open(str(mp4_path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for frame in container.decode(video=0):
            frames.append(np.transpose(frame.to_ndarray(format="rgb24"), (2, 0, 1)))
    if not frames:
        raise ValueError(f"Empty video shard: {mp4_path}")
    return np.stack(frames, axis=0)


def _decode_mp4_frame_range(
    mp4_path: Path,
    start_frame: int,
    num_frames: int,
    *,
    fps: int = 16,
) -> np.ndarray:
    """Seek to nearest keyframe at or before `start_frame` and decode only `[start_frame, start_frame + num_frames)`."""
    if num_frames <= 0:
        raise ValueError(f"num_frames must be positive, got {num_frames}")
    end_frame = int(start_frame) + int(num_frames)
    frames: list[np.ndarray] = []
    with av.open(str(mp4_path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "FRAME"
        rate = float(stream.average_rate) if stream.average_rate else float(fps)
        tb = float(stream.time_base) if stream.time_base else (1.0 / max(rate, 1.0))
        if start_frame > 0:
            target_pts = int(round((float(start_frame) / rate) / tb))
            container.seek(target_pts, stream=stream, backward=True, any_frame=False)
        for frame in container.decode(video=0):
            if frame.pts is None:
                # Fallback if PTS missing
                break
            f_idx = int(round(float(frame.pts) * tb * rate))
            if f_idx < start_frame:
                continue
            if f_idx >= end_frame:
                break
            frames.append(np.transpose(frame.to_ndarray(format="rgb24"), (2, 0, 1)))
            if len(frames) == num_frames:
                break
    if len(frames) == num_frames:
        return np.stack(frames, axis=0)
    # Safe fallback to full decode if seek missed due to container quirk.
    all_rgb = _decode_all_mp4_rgb(mp4_path)
    return all_rgb[start_frame:end_frame].copy()


RECOMPRESS_JPEG_Q = (30, 95)
RECOMPRESS_H264_CRF = (18, 36)
RECOMPRESS_H264_FRAC = 0.3


def _recompress_clip(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Re-compress a `(T, 3, H, W)` uint8 clip with one random codec level for the whole clip.

    JPEG at quality U[30, 95] per frame, or (30% of clips) an H.264 re-encode at CRF U[18, 36], so a
    policy cannot rely on the artefacts of the single H.264 setting the shards were packed with.
    """
    if rng.random() < RECOMPRESS_H264_FRAC:
        crf = int(rng.integers(RECOMPRESS_H264_CRF[0], RECOMPRESS_H264_CRF[1] + 1))
        with tempfile.TemporaryDirectory() as tmp:
            mp4 = Path(tmp) / "clip.mp4"
            _encode_h264_mp4(rgb, mp4, fps=16, crf=crf, preset="ultrafast", gop_size=int(rgb.shape[0]))
            out = _decode_all_mp4_rgb(mp4)
        if out.shape != rgb.shape:
            raise RuntimeError(f"H.264 re-encode changed clip shape {rgb.shape} -> {out.shape}")
        return out
    q = int(rng.integers(RECOMPRESS_JPEG_Q[0], RECOMPRESS_JPEG_Q[1] + 1))
    frames = []
    for frame in rgb:
        buf = io.BytesIO()
        Image.fromarray(np.ascontiguousarray(frame.transpose(1, 2, 0))).save(buf, "JPEG", quality=q)
        frames.append(np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB")).transpose(2, 0, 1))
    return np.stack(frames, axis=0)


def _is_present_meta(val: Any) -> bool:
    if val is None:
        return False
    try:
        if pd.isna(val):
            return False
    except (TypeError, ValueError):
        pass
    return bool(str(val).strip())


def _clean_manifest_str(val: Any, default: str = "unknown") -> str:
    if not _is_present_meta(val):
        return default
    return str(val).strip()


def _clean_manifest_int(val: Any, default: int = 0) -> int:
    if val is None:
        return default
    try:
        if pd.isna(val):
            return default
    except (TypeError, ValueError):
        pass
    if isinstance(val, (float, np.floating)) and not math.isfinite(float(val)):
        return default
    try:
        return int(val)
    except (TypeError, ValueError, OverflowError):
        return default


def _atomic_copy_file(src: Path, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp.{os.getpid()}")
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return dst


def extract_vitals_and_weapon(
    states: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract label-only auxiliary vital targets and weapon classes from structured `STATE_DTYPE` rows.

    These targets are auxiliary supervision labels ONLY and must NEVER be passed as policy inputs.
    """
    # Lazy import avoids circular dependency: cs2rl.models -> action_space -> schema -> cs2rl.data -> pack.
    from cs2rl.models.action_space import ActionSpace

    ammo_res_sentinel = 65535 if states["ammo_reserve"].dtype.itemsize >= 2 else 255
    cols = [
        _clean_uint_val(states["health"], sentinel=255, scale=100.0, max_val=1.0),
        _clean_uint_val(states["armor_value"], sentinel=255, scale=100.0, max_val=1.0),
        _clean_uint_flag(states["has_helmet"]),
        _clean_uint_flag(states["has_defuser"]),
        _clean_uint_flag(states["has_bomb"]),
        _clean_uint_flag(states["is_scoped"]),
        _clean_uint_flag(states["is_reloading"]),
        _clean_uint_val(states["ammo_clip"], sentinel=255, scale=30.0, max_val=4.0),
        _clean_uint_val(states["ammo_reserve"], sentinel=ammo_res_sentinel, scale=120.0, max_val=2.5),
    ]
    vitals = np.nan_to_num(
        np.stack(cols, axis=-1).astype(np.float32),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    ).astype(np.float32)

    aw_sentinel = 65535 if states["active_weapon_id"].dtype.itemsize >= 2 else 255
    aw_raw = np.asarray(states["active_weapon_id"], dtype=np.int64)
    aw_clean = np.where((aw_raw < 0) | (aw_raw >= aw_sentinel), 0, aw_raw)
    active_weapon_class = ActionSpace.encode_weapon_select(aw_clean).astype(np.int64)

    alive_raw = np.asarray(states["player_alive"], dtype=np.uint8)
    health_raw = np.asarray(states["health"], dtype=np.uint8)
    vitals_valid = (alive_raw != 0) & (alive_raw != 255) & (health_raw < 255)
    if valid_mask is not None:
        vitals_valid = vitals_valid & np.asarray(valid_mask, dtype=np.bool_)
    vitals_valid = np.asarray(vitals_valid, dtype=np.bool_)

    vitals = np.where(vitals_valid[..., None], vitals, np.float32(0.0)).astype(np.float32)
    active_weapon_class = np.where(vitals_valid, active_weapon_class, np.int64(0)).astype(np.int64)
    return vitals, active_weapon_class, vitals_valid


def _read_clip_vitals_and_weapon(
    reader: CounterStrikeReader,
    match_id: str,
    sample_key: str,
    *,
    start_frame: int,
    num_frames: int,
    valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    stride = int(getattr(reader, "temporal_stride", 2))
    steps = max(0, num_frames // stride) if stride > 0 and num_frames > 0 else 0
    vitals = np.zeros((1, steps, NUM_VITAL_TARGETS), dtype=np.float32)
    weapon_cls = np.zeros((1, steps), dtype=np.int64)
    vitals_valid = np.zeros((1, steps), dtype=np.bool_)
    if stride <= 0 or num_frames <= 0 or steps == 0 or start_frame < 0:
        return vitals, weapon_cls, vitals_valid

    sample_indices = np.arange(steps, dtype=np.int64) * stride

    if bool(getattr(reader.hub, "use_range_fetch", False)):
        if not reader.hub.has_member(match_id, sample_key, "states.npy"):
            return vitals, weapon_cls, vitals_valid
        raw_states = reader.hub.fetch_member_bytes(match_id, sample_key, "states.npy")
    else:
        _, tar_path, tar_index = reader.hub.find_shard_for_sample(match_id, sample_key)
        member = f"{sample_key}.states.npy"
        if member not in tar_index:
            return vitals, weapon_cls, vitals_valid
        off, sz = tar_index[member]
        raw_states = reader.hub.read_tar_bytes(tar_path, off, sz)

    arr = np.load(io.BytesIO(raw_states), allow_pickle=False)
    if start_frame >= len(arr):
        return vitals, weapon_cls, vitals_valid

    window_states = arr[start_frame : start_frame + num_frames]
    avail_positions = np.nonzero(sample_indices < len(window_states))[0]
    if len(avail_positions) == 0:
        return vitals, weapon_cls, vitals_valid
    avail_indices = sample_indices[avail_positions]

    vm_slice: np.ndarray | None = None
    if valid_mask is not None:
        vm_arr = np.asarray(valid_mask, dtype=np.bool_)
        vm_slice = vm_arr[avail_positions]

    sub_v, sub_w, sub_valid = extract_vitals_and_weapon(
        window_states[avail_indices],
        valid_mask=vm_slice,
    )
    vitals[0, avail_positions] = sub_v
    weapon_cls[0, avail_positions] = sub_w
    vitals_valid[0, avail_positions] = sub_valid
    return vitals, weapon_cls, vitals_valid


def _read_round_vitals_and_weapon(
    reader: CounterStrikeReader,
    match_id: str,
    round_idx: int,
    *,
    start_tick: int | None,
    num_frames: int,
    max_views: int,
    valid_frames: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if not hasattr(reader.hub, "clips"):
        return None
    clips = reader.hub.clips
    rows = clips[(clips["match_id"] == match_id) & (clips["round_idx"] == int(round_idx))]
    if len(rows) == 0:
        return None
    rows = rows.sort_values("player_id").reset_index(drop=True)
    if max_views < len(rows):
        rows = rows.iloc[:max_views].reset_index(drop=True)

    stride = int(getattr(reader, "temporal_stride", 2))
    tick_stride = int(rows["frame_tick_stride"].iloc[0])
    eff_start_tick = int(rows["frame0_tick"].min()) if start_tick is None else int(start_tick)
    steps = num_frames // stride
    v = len(rows)

    vitals_out = np.zeros((v, steps, NUM_VITAL_TARGETS), dtype=np.float32)
    weapon_out = np.zeros((v, steps), dtype=np.int64)
    valid_out = np.zeros((v, steps), dtype=np.bool_)

    for slot, row in enumerate(rows.itertuples(index=False)):
        delta_ticks = int(row.frame0_tick) - eff_start_tick
        offset_raw = delta_ticks // tick_stride if delta_ticks % tick_stride == 0 else round(delta_ticks / tick_stride)

        first_step = max(0, (offset_raw + stride - 1) // stride)
        clip_end_raw = offset_raw + int(row.num_frames)
        last_step = min(steps, clip_end_raw // stride)
        if first_step >= last_step:
            continue

        clip_start_raw = first_step * stride - offset_raw
        clip_len_raw = (last_step - first_step) * stride
        if clip_start_raw < 0 or clip_start_raw + clip_len_raw > int(row.num_frames):
            continue

        sub_v, sub_w, sub_valid = _read_clip_vitals_and_weapon(
            reader,
            match_id,
            str(row.sample_key),
            start_frame=clip_start_raw,
            num_frames=clip_len_raw,
            valid_mask=valid_frames[slot, first_step:last_step],
        )
        vitals_out[slot, first_step:last_step] = sub_v[0]
        weapon_out[slot, first_step:last_step] = sub_w[0]
        valid_out[slot, first_step:last_step] = sub_valid[0]

    return vitals_out, weapon_out, valid_out


def _stack_shard_labels(buffer: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    """Flatten nested window label dicts into compact stacked NumPy arrays for `np.savez_compressed`."""
    arrays: dict[str, np.ndarray] = {
        "valid_frames": np.stack([item["valid_frames"] for item in buffer], axis=0).astype(np.bool_),
        "ticks": np.stack([item["ticks"] for item in buffer], axis=0).astype(np.int64),
        "pov_ids": np.stack([item["pov_ids"] for item in buffer], axis=0).astype(np.int16),
        "player_ids": np.stack([item["player_ids"] for item in buffer], axis=0).astype(np.int16),
    }

    if "actions" in buffer[0]:
        for k in buffer[0]["actions"]:
            arrays[f"actions__{k}"] = np.stack([item["actions"][k] for item in buffer], axis=0)

    if "states" in buffer[0]:
        arrays["states"] = np.stack([item["states"] for item in buffer], axis=0).astype(np.float16)

    if "cameras" in buffer[0]:
        arrays["cameras"] = np.stack([item["cameras"] for item in buffer], axis=0).astype(np.float32)
        arrays["camera_valid"] = np.stack([item["camera_valid"] for item in buffer], axis=0).astype(np.bool_)

    if "enemy_mask" in buffer[0]:
        em = np.stack([item["enemy_mask"] for item in buffer], axis=0) > 0
        arrays["enemy_mask_shape"] = np.asarray(em.shape, dtype=np.int64)
        arrays["enemy_mask_bits"] = np.packbits(em.reshape(-1))

    if "visibility" in buffer[0]:
        for k in buffer[0]["visibility"]:
            arr = np.stack([item["visibility"][k] for item in buffer], axis=0)
            if k == "boxes":
                arr = arr.astype(np.float16)
            arrays[f"visibility__{k}"] = arr

    # Label-only auxiliary vital and weapon supervision targets (never policy inputs).
    if any("vitals" in item for item in buffer):
        k_vitals = next(int(item["vitals"].shape[-1]) for item in buffer if "vitals" in item)
        arrays["vitals"] = np.stack(
            [
                np.asarray(item["vitals"], dtype=np.float32)
                if "vitals" in item
                else np.zeros((*item["valid_frames"].shape, k_vitals), dtype=np.float32)
                for item in buffer
            ],
            axis=0,
        ).astype(np.float32)
        arrays["vitals_valid"] = np.stack(
            [
                np.asarray(item["vitals_valid"], dtype=np.bool_)
                if "vitals_valid" in item
                else (
                    np.asarray(item["valid_frames"], dtype=np.bool_)
                    if "vitals" in item
                    else np.zeros(item["valid_frames"].shape, dtype=np.bool_)
                )
                for item in buffer
            ],
            axis=0,
        ).astype(np.bool_)
    elif any("vitals_valid" in item for item in buffer):
        arrays["vitals_valid"] = np.stack(
            [
                np.asarray(item["vitals_valid"], dtype=np.bool_)
                if "vitals_valid" in item
                else np.zeros(item["valid_frames"].shape, dtype=np.bool_)
                for item in buffer
            ],
            axis=0,
        ).astype(np.bool_)

    if any("active_weapon_class" in item for item in buffer):
        arrays["active_weapon_class"] = np.stack(
            [
                np.asarray(item["active_weapon_class"], dtype=np.int64)
                if "active_weapon_class" in item
                else np.zeros(item["valid_frames"].shape, dtype=np.int64)
                for item in buffer
            ],
            axis=0,
        ).astype(np.int64)

    return arrays


def write_video_shard(
    buffer: list[dict[str, Any]],
    shard_dir: Path,
    *,
    fps: int = 16,
    crf: int = 24,
    preset: str = "fast",
) -> list[dict[str, Any]]:
    """Atomically write a list of canonical window dicts into one H.264 + NPZ shard directory."""
    if not buffer:
        return []
    shard_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = shard_dir.with_name(f"{shard_dir.name}.tmp.{os.getpid()}")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        sample_rgb = buffer[0].get("rgb")
        v = int(buffer[0]["valid_frames"].shape[0]) if buffer[0]["valid_frames"].ndim >= 2 else 1
        t, h, w = int(buffer[0]["valid_frames"].shape[-1]), 0, 0
        if sample_rgb is not None:
            v, t, _, h, w = sample_rgb.shape
            stacked_rgb = np.stack([item["rgb"] for item in buffer], axis=0)  # (N, V, T, 3, H, W)
            flat_rgb = stacked_rgb.reshape(-1, 3, h, w)
            _encode_h264_mp4(flat_rgb, tmp_dir / "rgb.mp4", fps=fps, crf=crf, preset=preset, gop_size=v * t)

        labels = _stack_shard_labels(buffer)
        np.savez_compressed(tmp_dir / "labels.npz", **labels)

        manifest_rows: list[dict[str, Any]] = []
        for i, item in enumerate(buffer):
            map_val = item.get("map_name") if _is_present_meta(item.get("map_name")) else item.get("map")
            manifest_rows.append(
                {
                    "shard_dir": shard_dir.name,
                    "index_in_shard": i,
                    "num_views": int(v),
                    "num_steps": int(t),
                    "height": int(h),
                    "width": int(w),
                    "fps": int(fps),
                    "has_rgb": sample_rgb is not None,
                    "match_id": str(item["match_id"]),
                    "round_idx": int(item["round_idx"]),
                    "sample_key": _clean_manifest_str(item.get("sample_key"), ""),
                    "scenario": _clean_manifest_str(item.get("scenario"), "unknown"),
                    "split": _clean_manifest_str(item.get("split"), "unknown"),
                    "map_name": _clean_manifest_str(map_val, "unknown"),
                    "start_frame": _clean_manifest_int(item.get("start_frame"), 0),
                    "start_tick": _clean_manifest_int(item.get("start_tick"), 0),
                }
            )
        (tmp_dir / "shard_meta.json").write_text(json.dumps(manifest_rows), encoding="utf-8")

        if shard_dir.exists():
            shutil.rmtree(shard_dir)
        os.replace(tmp_dir, shard_dir)
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
    return manifest_rows


def _empty_manifest_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "shard_dir": pd.Series(dtype="object"),
            "index_in_shard": pd.Series(dtype="int64"),
            "num_views": pd.Series(dtype="int64"),
            "num_steps": pd.Series(dtype="int64"),
            "height": pd.Series(dtype="int64"),
            "width": pd.Series(dtype="int64"),
            "fps": pd.Series(dtype="int64"),
            "has_rgb": pd.Series(dtype="bool"),
            "match_id": pd.Series(dtype="object"),
            "round_idx": pd.Series(dtype="int64"),
            "sample_key": pd.Series(dtype="object"),
            "scenario": pd.Series(dtype="object"),
            "split": pd.Series(dtype="object"),
            "map_name": pd.Series(dtype="object"),
            "start_frame": pd.Series(dtype="int64"),
            "start_tick": pd.Series(dtype="int64"),
        }
    )


def pack_windows_to_shards(
    reader: CounterStrikeReader,
    windows: pd.DataFrame | list[WindowSpec],
    out_dir: str | Path,
    *,
    modalities: tuple[str, ...] = ("rgb", "actions", "enemy_mask", "cameras", "visibility"),
    multi_pov: bool = False,
    max_views: int = 10,
    samples_per_shard: int = 128,
    crf: int = 24,
    preset: str = "fast",
    include_vitals: bool = True,
    default_split: str = "unknown",
    mirror_dir: str | Path | None = None,
) -> Path:
    """Decode windows via `reader` and write compact H.264 + NPZ shards + `manifest.parquet`."""
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    mirror_root = Path(mirror_dir).resolve() if mirror_dir is not None else None
    if mirror_root is not None and mirror_root == out:
        mirror_root = None
    if mirror_root is not None:
        mirror_root.mkdir(parents=True, exist_ok=True)

    spec_meta_pairs: list[tuple[WindowSpec, dict[str, Any]]]
    if isinstance(windows, pd.DataFrame):
        spec_meta_pairs = []
        for row in windows.to_dict("records"):
            sk_raw = row.get("sample_key")
            st_raw = row.get("start_tick")
            spec = WindowSpec(
                match_id=str(row["match_id"]),
                round_idx=int(row["round_idx"]),
                sample_key=str(sk_raw) if _is_present_meta(sk_raw) else None,
                start_frame=_clean_manifest_int(row.get("start_frame"), 0),
                start_tick=_clean_manifest_int(st_raw, 0) if _is_present_meta(st_raw) else None,
                num_frames=_clean_manifest_int(row.get("num_frames"), 32),
            )
            spec_meta_pairs.append((spec, row))
    else:
        spec_meta_pairs = [(spec, {}) for spec in windows]

    can_read_hub_states = include_vitals and hasattr(reader, "hub") and (
        (
            bool(getattr(reader.hub, "use_range_fetch", False))
            and hasattr(reader.hub, "fetch_member_bytes")
        )
        or (
            hasattr(reader.hub, "find_shard_for_sample")
            and hasattr(reader.hub, "read_tar_bytes")
        )
    )

    manifest_rows: list[dict[str, Any]] = []
    # Process in shard-sized chunks so completed atomic shards can be resumed cleanly on rerun.
    for shard_idx, chunk_start in enumerate(range(0, len(spec_meta_pairs), samples_per_shard)):
        chunk = spec_meta_pairs[chunk_start : chunk_start + samples_per_shard]
        shard_dir = out / f"shard_{shard_idx:05d}"
        meta_path = shard_dir / "shard_meta.json"
        need_rgb = "rgb" in modalities
        if (
            meta_path.is_file()
            and (shard_dir / "labels.npz").is_file()
            and ((not need_rgb) or (shard_dir / "rgb.mp4").is_file())
        ):
            try:
                existing_rows = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(existing_rows, list) and len(existing_rows) == len(chunk):
                    manifest_rows.extend(existing_rows)
                    continue
            except (OSError, json.JSONDecodeError):
                pass

        buffer: list[dict[str, Any]] = []
        for spec, meta in chunk:
            if multi_pov:
                sample = reader.read_round_window(
                    spec.match_id,
                    spec.round_idx,
                    start_tick=spec.start_tick,
                    num_frames=spec.num_frames,
                    modalities=modalities,
                    max_views=max_views,
                )
            else:
                if spec.sample_key is None:
                    raise ValueError("Single-POV packing requires sample_key")
                sample = reader.read_clip_window(
                    spec.sample_key,
                    start_frame=spec.start_frame,
                    num_frames=spec.num_frames,
                    modalities=modalities,
                )

            scenario_val = meta.get("scenario") if _is_present_meta(meta.get("scenario")) else sample.get("scenario")
            split_val = meta.get("split") if _is_present_meta(meta.get("split")) else sample.get("split")
            if _is_present_meta(meta.get("map_name")):
                map_val = meta.get("map_name")
            elif _is_present_meta(meta.get("map")):
                map_val = meta.get("map")
            elif _is_present_meta(sample.get("map_name")):
                map_val = sample.get("map_name")
            else:
                map_val = sample.get("map")

            sample["scenario"] = _clean_manifest_str(scenario_val, "unknown")
            sample["split"] = _clean_manifest_str(split_val, default_split)
            sample["map_name"] = _clean_manifest_str(map_val, "unknown")
            sample["start_frame"] = int(spec.start_frame)
            if spec.start_tick is not None:
                sample["start_tick"] = int(spec.start_tick)
            elif sample.get("ticks") is not None and np.asarray(sample["ticks"]).size > 0:
                sample["start_tick"] = int(np.asarray(sample["ticks"]).reshape(-1)[0])
            else:
                sample["start_tick"] = 0

            if can_read_hub_states:
                if multi_pov:
                    extracted = _read_round_vitals_and_weapon(
                        reader,
                        str(sample["match_id"]),
                        int(sample["round_idx"]),
                        start_tick=int(sample["start_tick"]),
                        num_frames=spec.num_frames,
                        max_views=max_views,
                        valid_frames=np.asarray(sample["valid_frames"], dtype=np.bool_),
                    )
                    if extracted is not None:
                        sample["vitals"], sample["active_weapon_class"], sample["vitals_valid"] = extracted
                elif spec.sample_key is not None:
                    sample["vitals"], sample["active_weapon_class"], sample["vitals_valid"] = _read_clip_vitals_and_weapon(
                        reader,
                        str(sample["match_id"]),
                        spec.sample_key,
                        start_frame=spec.start_frame,
                        num_frames=spec.num_frames,
                        valid_mask=np.asarray(sample["valid_frames"][0], dtype=np.bool_),
                    )

            buffer.append(sample)

        rows = write_video_shard(
            buffer,
            shard_dir,
            fps=reader.target_fps,
            crf=crf,
            preset=preset,
        )
        if mirror_root is not None:
            for fname in ("rgb.mp4", "labels.npz", "shard_meta.json"):
                src_file = shard_dir / fname
                if src_file.exists():
                    _atomic_copy_file(src_file, mirror_root / shard_dir.name / fname)
        manifest_rows.extend(rows)

    manifest_path = out / "manifest.parquet"
    manifest_df = pd.DataFrame(manifest_rows) if manifest_rows else _empty_manifest_df()
    tmp_manifest = out / f"manifest.parquet.tmp.{os.getpid()}"
    try:
        manifest_df.to_parquet(tmp_manifest, index=False)
        os.replace(tmp_manifest, manifest_path)
    finally:
        if tmp_manifest.exists():
            tmp_manifest.unlink(missing_ok=True)
    if mirror_root is not None:
        _atomic_copy_file(manifest_path, mirror_root / "manifest.parquet")
    return manifest_path


def save_latent_shard(tensors: dict[str, torch.Tensor | dict[str, torch.Tensor]], out_path: str | Path) -> Path:
    """Save a Stage 3 latent shard using native `torch.Tensor`s (raw zip storage, zero NumPy bloat)."""
    path = Path(out_path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(tensors, tmp)
    os.replace(tmp, path)
    return path


def load_latent_shard(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    return torch.load(path, map_location=map_location, weights_only=True)


def scenario_to_category(val: Any) -> str:
    """Map a fine-grained scenario label into one of (`combat_los`, `objective`, `navigation`)."""
    if val is None:
        return "navigation"
    try:
        if pd.isna(val):
            return "navigation"
    except (TypeError, ValueError):
        pass
    norm = str(val).strip().lower()
    if norm in _COMBAT_LOS_SCENARIOS:
        return "combat_los"
    if norm in _OBJECTIVE_SCENARIOS:
        return "objective"
    if norm in _NAVIGATION_SCENARIOS:
        return "navigation"
    if norm not in _WARNED_UNRECOGNIZED_SCENARIOS:
        _WARNED_UNRECOGNIZED_SCENARIOS.add(norm)
        logger.warning("Unrecognized scenario %r; mapping to 'navigation'.", val)
    return "navigation"


def _normalize_category_weights(
    weights: Sequence[float] | dict[str, float],
) -> dict[str, float]:
    if isinstance(weights, dict):
        unknown = set(weights.keys()) - set(SCENARIO_CATEGORY_ORDER)
        if unknown:
            raise ValueError(f"Unknown scenario category weight keys: {sorted(unknown)}")
        parsed = {cat: float(weights.get(cat, 0.0)) for cat in SCENARIO_CATEGORY_ORDER}
    else:
        seq = list(weights)
        if len(seq) != len(SCENARIO_CATEGORY_ORDER):
            raise ValueError(
                f"Expected {len(SCENARIO_CATEGORY_ORDER)} category weights {SCENARIO_CATEGORY_ORDER}, got {len(seq)}"
            )
        parsed = {cat: float(val) for cat, val in zip(SCENARIO_CATEGORY_ORDER, seq)}

    for cat, val in parsed.items():
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"Category weight for {cat!r} must be finite and >= 0, got {val!r}")
    return parsed


class EventBalancedShardGroupedSampler(Sampler[int]):
    """Event-balanced (default 40/15/45) shard-grouped sampler preserving `ring_shards` cache locality."""

    def __init__(
        self,
        manifest: pd.DataFrame,
        *,
        weights: tuple[float, float, float] | Sequence[float] | dict[str, float] = DEFAULT_SCENARIO_WEIGHTS,
        ring_shards: int = 2,
        shuffle: bool = True,
        seed: int = 0,
        num_samples: int | None = None,
        scenario_col: str = "scenario",
    ) -> None:
        self.manifest = manifest
        self.ring_shards = max(1, int(ring_shards))
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.epoch = 0
        self.scenario_col = scenario_col
        self.requested_weights = _normalize_category_weights(weights)

        n_rows = len(manifest)
        self.num_samples = 0 if n_rows == 0 else (n_rows if num_samples is None else max(0, int(num_samples)))

        if n_rows > 0 and scenario_col in manifest.columns:
            cats = [scenario_to_category(v) for v in manifest[scenario_col].tolist()]
        else:
            cats = ["navigation"] * n_rows

        self._category_pools: dict[str, np.ndarray] = {
            cat: np.asarray([i for i, c in enumerate(cats) if c == cat], dtype=np.int64)
            for cat in SCENARIO_CATEGORY_ORDER
        }
        self.category_counts: dict[str, int] = {
            cat: int(len(pool)) for cat, pool in self._category_pools.items()
        }
        self.missing_categories: tuple[str, ...] = tuple(
            cat for cat in SCENARIO_CATEGORY_ORDER if self.category_counts[cat] == 0
        )

        present_cats = [cat for cat in SCENARIO_CATEGORY_ORDER if self.category_counts[cat] > 0]
        if not present_cats:
            self.effective_weights: dict[str, float] = {cat: 0.0 for cat in SCENARIO_CATEGORY_ORDER}
        else:
            present_sum = sum(self.requested_weights[cat] for cat in present_cats)
            if present_sum > 0.0:
                self.effective_weights = {
                    cat: (self.requested_weights[cat] / present_sum if self.category_counts[cat] > 0 else 0.0)
                    for cat in SCENARIO_CATEGORY_ORDER
                }
            else:
                uniform_w = 1.0 / len(present_cats)
                self.effective_weights = {
                    cat: (uniform_w if self.category_counts[cat] > 0 else 0.0)
                    for cat in SCENARIO_CATEGORY_ORDER
                }
                logger.warning(
                    "All present scenario categories have zero requested weight; falling back to uniform %s.",
                    self.effective_weights,
                )

        if n_rows > 0 and self.missing_categories:
            logger.info(
                "EventBalancedShardGroupedSampler missing categories %s (counts=%s); "
                "renormalized effective weights=%s",
                self.missing_categories,
                self.category_counts,
                self.effective_weights,
            )

        if n_rows > 0 and "shard_dir" in manifest.columns:
            shard_codes, _ = pd.factorize(manifest["shard_dir"], sort=False)
            self._row_shard_ids = np.asarray(shard_codes, dtype=np.int64)
            self._num_shards = int(self._row_shard_ids.max()) + 1
        elif n_rows > 0:
            self._row_shard_ids = np.zeros(n_rows, dtype=np.int64)
            self._num_shards = 1
        else:
            self._row_shard_ids = np.empty(0, dtype=np.int64)
            self._num_shards = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.num_samples

    def _compute_epoch_quotas(self) -> dict[str, int]:
        m = self.num_samples
        if m == 0 or self._num_shards == 0:
            return {cat: 0 for cat in SCENARIO_CATEGORY_ORDER}
        raw = {cat: m * self.effective_weights[cat] for cat in SCENARIO_CATEGORY_ORDER}
        quotas = {cat: math.floor(raw[cat]) for cat in SCENARIO_CATEGORY_ORDER}
        rem = m - sum(quotas.values())
        if rem > 0:
            present = [cat for cat in SCENARIO_CATEGORY_ORDER if self.category_counts[cat] > 0]
            order = sorted(
                present,
                key=lambda c: (raw[c] - quotas[c], -SCENARIO_CATEGORY_ORDER.index(c)),
                reverse=True,
            )
            for cat in order[:rem]:
                quotas[cat] += 1
        return quotas

    def __iter__(self) -> Iterator[int]:
        if self.num_samples == 0 or self._num_shards == 0:
            return

        rng = np.random.default_rng(self.seed + self.epoch) if self.shuffle else None
        quotas = self._compute_epoch_quotas()

        drawn_parts: list[np.ndarray] = []
        for cat in SCENARIO_CATEGORY_ORDER:
            k_c = quotas[cat]
            if k_c <= 0:
                continue
            pool = self._category_pools[cat]
            reps, rem = divmod(k_c, len(pool))
            if self.shuffle:
                assert rng is not None
                for _ in range(reps):
                    drawn_parts.append(rng.permutation(pool))
                if rem > 0:
                    drawn_parts.append(rng.choice(pool, size=rem, replace=False))
            else:
                for _ in range(reps):
                    drawn_parts.append(pool)
                if rem > 0:
                    drawn_parts.append(pool[:rem])

        if not drawn_parts:
            return

        selected = np.concatenate(drawn_parts)
        sel_shards = self._row_shard_ids[selected]
        order_by_shard = np.argsort(sel_shards, kind="mergesort")
        sorted_sel = selected[order_by_shard]
        sorted_shards = sel_shards[order_by_shard]

        counts = np.bincount(sorted_shards, minlength=self._num_shards)
        offsets = np.zeros(self._num_shards + 1, dtype=np.int64)
        np.cumsum(counts, out=offsets[1:])

        shard_order = rng.permutation(self._num_shards) if self.shuffle and rng is not None else np.arange(self._num_shards)
        for start in range(0, self._num_shards, self.ring_shards):
            chunk_parts = [
                sorted_sel[offsets[int(s)] : offsets[int(s) + 1]]
                for s in shard_order[start : start + self.ring_shards]
                if offsets[int(s)] < offsets[int(s) + 1]
            ]
            if not chunk_parts:
                continue
            chunk = np.concatenate(chunk_parts)
            if self.shuffle and rng is not None:
                chunk = rng.permutation(chunk)
            for idx in chunk:
                yield int(idx)


class ShardGroupedSampler(Sampler[int]):
    """Shuffles shard order and window order within a bounded ring of shards to prevent disk thrashing."""

    def __init__(
        self,
        manifest: pd.DataFrame,
        *,
        shuffle: bool = True,
        seed: int = 0,
        ring_shards: int = 2,
        balanced: bool = False,
        weights: tuple[float, float, float] | Sequence[float] | dict[str, float] = DEFAULT_SCENARIO_WEIGHTS,
        num_samples: int | None = None,
        scenario_col: str = "scenario",
        rank: int = 0,
        world_size: int = 1,
    ):
        self.manifest = manifest
        self.shuffle = shuffle
        self.seed = seed
        self.ring_shards = max(1, int(ring_shards))
        self.epoch = 0
        self.balanced = bool(balanced)
        self.rank = max(0, int(rank))
        self.world_size = max(1, int(world_size))
        self._balanced_sampler: EventBalancedShardGroupedSampler | None = None

        if self.balanced:
            self._balanced_sampler = EventBalancedShardGroupedSampler(
                manifest,
                weights=weights,
                ring_shards=self.ring_shards,
                shuffle=self.shuffle,
                seed=self.seed,
                num_samples=num_samples,
                scenario_col=scenario_col,
            )
            self._shard_groups = []
        else:
            self._shard_groups: list[list[int]] = []
            for _, grp in manifest.groupby("shard_dir", sort=False):
                self._shard_groups.append(grp.index.tolist())

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        if self._balanced_sampler is not None:
            self._balanced_sampler.set_epoch(self.epoch)

    def __len__(self) -> int:
        base = len(self._balanced_sampler) if self._balanced_sampler is not None else len(self.manifest)
        if self.world_size <= 1:
            return base
        return base // self.world_size

    def _iter_full(self) -> Iterator[int]:
        if self._balanced_sampler is not None:
            yield from self._balanced_sampler
            return

        if not self.shuffle:
            for grp in self._shard_groups:
                yield from grp
            return

        rng = np.random.default_rng(self.seed + self.epoch)
        shard_order = rng.permutation(len(self._shard_groups))
        # Mix windows inside consecutive `ring_shards` groups so only `ring_shards` stay hot in RAM.
        for start in range(0, len(shard_order), self.ring_shards):
            chunk_indices: list[int] = []
            for s_idx in shard_order[start : start + self.ring_shards]:
                chunk_indices.extend(self._shard_groups[int(s_idx)])
            perm = rng.permutation(chunk_indices)
            for idx in perm:
                yield int(idx)

    def __iter__(self) -> Iterator[int]:
        if self.world_size <= 1:
            yield from self._iter_full()
            return
        total = (len(self) * self.world_size)
        for pos, idx in enumerate(self._iter_full()):
            if pos >= total:
                break
            if pos % self.world_size == self.rank:
                yield idx


class PackedShardDataset(Dataset):
    """Fast local Dataset backed by compact H.264 + NPZ shards with an LRU decoded-shard ring cache."""

    def __init__(
        self,
        shard_dir: str | Path,
        *,
        cache_shards: int = 2,
        crop_steps: int | None = None,
        crop_mode: str = "random",
        aim_horizon_steps: int = 1,
        recompress_prob: float = 0.0,
    ):
        self.shard_root = Path(shard_dir).resolve()
        self.manifest = pd.read_parquet(self.shard_root / "manifest.parquet").reset_index(drop=True)
        self.cache_shards = max(1, int(cache_shards))
        self.crop_steps = int(crop_steps) if crop_steps is not None else None
        if crop_mode not in ("random", "center", "event_jitter"):
            raise ValueError(f"Unsupported crop_mode: {crop_mode!r}")
        self.crop_mode = crop_mode
        self.aim_horizon_steps = max(1, int(aim_horizon_steps))
        self.recompress_prob = float(recompress_prob)
        if not 0.0 <= self.recompress_prob <= 1.0:
            raise ValueError(f"recompress_prob must be in [0, 1], got {recompress_prob}")
        self._action_space = None
        if self.aim_horizon_steps > 1:
            from cs2rl.models.action_space import ActionSpace
            self._action_space = ActionSpace()
        self._cache: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def __len__(self) -> int:
        return len(self.manifest)

    def _adjust_crop_t0(self, row: Any, local_i: int, t0: int, max_off: int) -> int:
        """Hook for subclasses to move the crop start (e.g. onto frames with a target); identity here."""
        return t0

    def _load_shard_labels_only(self, shard_name: str) -> dict[str, Any]:
        if shard_name in self._cache:
            self._cache.move_to_end(shard_name)
            return self._cache[shard_name]
        sdir = self.shard_root / shard_name
        with np.load(sdir / "labels.npz") as npz:
            labels = {k: npz[k] for k in npz.files}
        enemy_mask = None
        if "enemy_mask_bits" in labels:
            shape = tuple(int(x) for x in labels["enemy_mask_shape"])
            total = int(np.prod(shape))
            enemy_mask = np.unpackbits(labels["enemy_mask_bits"])[:total].reshape(shape)
        entry = {"rgb": None, "labels": labels, "enemy_mask": enemy_mask}
        self._cache[shard_name] = entry
        while len(self._cache) > self.cache_shards:
            self._cache.popitem(last=False)
        return entry

    def _load_shard(self, shard_name: str, v: int, t: int, has_rgb: bool) -> dict[str, Any]:
        if shard_name in self._cache:
            entry = self._cache[shard_name]
            self._cache.move_to_end(shard_name)
            if not has_rgb or entry["rgb"] is not None:
                return entry

        sdir = self.shard_root / shard_name
        if shard_name in self._cache:
            entry = self._cache[shard_name]
            labels = entry["labels"]
            enemy_mask = entry["enemy_mask"]
        else:
            with np.load(sdir / "labels.npz") as npz:
                labels = {k: npz[k] for k in npz.files}
            enemy_mask = None
            if "enemy_mask_bits" in labels:
                shape = tuple(int(x) for x in labels["enemy_mask_shape"])
                total = int(np.prod(shape))
                enemy_mask = np.unpackbits(labels["enemy_mask_bits"])[:total].reshape(shape)

        n = int(labels["valid_frames"].shape[0])
        rgb = None
        if has_rgb and (sdir / "rgb.mp4").exists():
            flat = _decode_all_mp4_rgb(sdir / "rgb.mp4")
            rgb = flat.reshape(n, v, t, 3, flat.shape[-2], flat.shape[-1])

        entry = {"rgb": rgb, "labels": labels, "enemy_mask": enemy_mask}
        self._cache[shard_name] = entry
        while len(self._cache) > self.cache_shards:
            self._cache.popitem(last=False)
        return entry

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.manifest.iloc[idx]
        shard_name = str(row["shard_dir"])
        local_i = int(row["index_in_shard"])
        v = int(row["num_views"])
        t = int(row["num_steps"])
        has_rgb = bool(row["has_rgb"])

        use_seek_crop = self.crop_steps is not None and 0 < self.crop_steps < t and v == 1
        entry = (
            self._load_shard_labels_only(shard_name)
            if use_seek_crop
            else self._load_shard(shard_name, v, t, has_rgb)
        )
        labels = entry["labels"]

        if self.crop_steps is not None and 0 < self.crop_steps < t:
            max_off = max(0, t - self.crop_steps - (self.aim_horizon_steps - 1))
            if self.crop_mode == "center":
                t0 = max_off // 2
            elif self.crop_mode == "event_jitter":
                cat = scenario_to_category(row.get("scenario"))
                if cat in ("combat_los", "objective"):
                    # Mined events sit near the window midpoint (t // 2); jitter so the event stays inside the crop.
                    center = t // 2
                    lo = max(0, center - self.crop_steps + 1)
                    hi = min(max_off, center)
                    if hi < lo:
                        lo = hi
                    t0 = int(torch.randint(lo, hi + 1, (1,)).item())
                else:
                    t0 = int(torch.randint(0, max_off + 1, (1,)).item())
            else:
                t0 = int(torch.randint(0, max_off + 1, (1,)).item())
            t0 = int(min(max(self._adjust_crop_t0(row, local_i, t0, max_off), 0), max_off))
            tsl = slice(t0, t0 + self.crop_steps)
        else:
            t0 = 0
            tsl = slice(None)

        out: dict[str, Any] = {
            "match_id": str(row["match_id"]),
            "round_idx": int(row["round_idx"]),
            "sample_key": str(row["sample_key"]),
            "valid_frames": torch.from_numpy(labels["valid_frames"][local_i, :, tsl].copy()),
            "ticks": torch.from_numpy(labels["ticks"][local_i, tsl].copy()),
            "crop_t0": int(t0),
            "pov_ids": torch.from_numpy(labels["pov_ids"][local_i].astype(np.int64)),
            "player_ids": torch.from_numpy(labels["player_ids"][local_i].astype(np.int64)),
        }
        if use_seek_crop and has_rgb:
            mp4_path = self.shard_root / shard_name / "rgb.mp4"
            if mp4_path.exists():
                fps = int(row.get("fps", 16))
                start_f = local_i * t + t0
                crop_rgb = _decode_mp4_frame_range(mp4_path, start_f, int(self.crop_steps), fps=fps)
                out["rgb"] = torch.from_numpy(crop_rgb[None, ...].copy())
        elif entry["rgb"] is not None:
            out["rgb"] = torch.from_numpy(entry["rgb"][local_i, :, tsl].copy())
        if "rgb" in out and self.recompress_prob > 0.0:
            rng = np.random.default_rng(int(torch.randint(0, 2**62, (1,)).item()))
            if rng.random() < self.recompress_prob:
                clip = out["rgb"].numpy()
                out["rgb"] = torch.from_numpy(
                    np.stack([_recompress_clip(clip[v], rng) for v in range(clip.shape[0])], axis=0)
                )
        if entry["enemy_mask"] is not None:
            out["enemy_mask"] = torch.from_numpy(entry["enemy_mask"][local_i, :, tsl].copy())
        if "states" in labels:
            out["states"] = torch.from_numpy(labels["states"][local_i, :, tsl].astype(np.float32))
        if "cameras" in labels:
            out["cameras"] = torch.from_numpy(labels["cameras"][local_i, :, tsl].copy())
            out["camera_valid"] = torch.from_numpy(labels["camera_valid"][local_i, :, tsl].copy())

        # Label-only auxiliary vital and weapon supervision targets (never policy inputs).
        if "vitals" in labels:
            out["vitals"] = torch.from_numpy(labels["vitals"][local_i, :, tsl].astype(np.float32))
        if "active_weapon_class" in labels:
            out["active_weapon_class"] = torch.from_numpy(labels["active_weapon_class"][local_i, :, tsl].astype(np.int64))
        if "vitals_valid" in labels:
            out["vitals_valid"] = torch.from_numpy(labels["vitals_valid"][local_i, :, tsl].astype(np.bool_).copy())

        actions = {
            k[len("actions__") :]: torch.from_numpy(labels[k][local_i, :, tsl].copy())
            for k in labels
            if k.startswith("actions__")
        }
        if actions and self.aim_horizon_steps > 1 and self._action_space is not None:
            # Sum delta_pitch / delta_yaw over the next H valid alive frames (aim-only; fire & buttons unchanged).
            h_steps = self.aim_horizon_steps
            full_vf = labels["valid_frames"][local_i].astype(np.bool_)
            full_dp = labels["actions__delta_pitch"][local_i].astype(np.float32)
            full_dy = labels["actions__delta_yaw"][local_i].astype(np.float32)
            crop_len = int(actions["delta_pitch"].shape[-1])
            sum_dp = np.zeros((v, crop_len), dtype=np.float32)
            sum_dy = np.zeros((v, crop_len), dtype=np.float32)
            for k_off in range(h_steps):
                end_idx = min(t, t0 + crop_len + k_off)
                avail = end_idx - (t0 + k_off)
                if avail <= 0:
                    continue
                vf_k = full_vf[:, t0 + k_off : end_idx]
                sum_dp[:, :avail] += np.where(vf_k, full_dp[:, t0 + k_off : end_idx], 0.0)
                sum_dy[:, :avail] += np.where(vf_k, full_dy[:, t0 + k_off : end_idx], 0.0)
            enc = self._action_space.encode_batch(
                sum_dp,
                sum_dy,
                np.zeros((*sum_dp.shape, 12), dtype=np.float32),
                np.zeros(sum_dp.shape, dtype=np.int64),
            )
            actions["delta_pitch"] = torch.from_numpy(sum_dp)
            actions["delta_yaw"] = torch.from_numpy(sum_dy)
            actions["pitch_bin"] = torch.from_numpy(enc["pitch_bin"].astype(np.int64))
            actions["yaw_bin"] = torch.from_numpy(enc["yaw_bin"].astype(np.int64))
        if actions:
            out["actions"] = actions

        visibility = {
            k[len("visibility__") :]: torch.from_numpy(
                labels[k][local_i, :, tsl].astype(np.float32) if k.endswith("boxes") else labels[k][local_i, :, tsl].copy()
            )
            for k in labels
            if k.startswith("visibility__")
        }
        if visibility:
            out["visibility"] = visibility

        return out
