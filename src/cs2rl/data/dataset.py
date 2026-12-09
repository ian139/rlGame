"""Unified single-POV (V=1) and synchronized multi-POV (V=2..10) reader and PyTorch Dataset."""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import TYPE_CHECKING

import av
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.utils.data import Dataset

from cs2rl.data.hub import CounterStrikeHub
from cs2rl.data.schema import (
    DEMO_TICK_RATE,
    SOURCE_FPS,
    SOURCE_HEIGHT,
    SOURCE_WIDTH,
    STATE_DIM,
    aggregate_actions,
    downsample_binary_mask_maxpool,
    encode_state_vector,
    extract_enemy_body_mask,
    plucker_rays_from_cameras,
)

if TYPE_CHECKING:
    from cs2rl.models.action_space import ActionSpace

ALL_MODALITIES = (
    "rgb",
    "actions",
    "states",
    "masks",
    "enemy_mask",
    "depth",
    "cameras",
    "visibility",
    "plucker",
)


@dataclass(frozen=True)
class WindowSpec:
    """Specifies either a single-POV clip window or a synchronized round window."""

    match_id: str
    round_idx: int
    sample_key: str | None = None  # Required for single-POV; None for multi-POV round
    start_frame: int = 0           # In 32 FPS clip frames (single-POV)
    start_tick: int | None = None  # In 64 Hz demo ticks (multi-POV)
    num_frames: int = 32           # In 32 FPS source frames (before temporal subsampling)


def _decode_video_window(
    raw_bytes: bytes,
    start_frame: int,
    num_frames: int,
    fps: int,
    *,
    pixel_format: str = "rgb24",
    width: int | None = None,
    height: int | None = None,
    nearest_resize: bool = False,
) -> np.ndarray:
    """Decode exact frame slice `[start_frame, start_frame + num_frames)` from MP4/MKV bytes."""
    end_frame = start_frame + num_frames
    frames: list[np.ndarray] = []

    with av.open(io.BytesIO(raw_bytes)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        start_time = stream.start_time or 0
        time_base = float(stream.time_base)

        if start_frame > 32 and time_base > 0:
            target_sec = max(0.0, (start_frame - 8) / float(fps))
            target_pts = start_time + int(target_sec / time_base)
            try:
                container.seek(target_pts, stream=stream, backward=True)
            except av.error.FFmpegError:
                container.seek(0)

        for decoded in container.decode(video=0):
            if decoded.pts is None:
                continue
            idx = round((decoded.pts - start_time) * time_base * fps)
            if idx < start_frame:
                continue
            if idx >= end_frame:
                break

            if width is not None and height is not None and not nearest_resize:
                arr = decoded.reformat(width=width, height=height, format=pixel_format).to_ndarray()
            else:
                arr = decoded.to_ndarray(format=pixel_format)
                if width is not None and height is not None and nearest_resize:
                    arr = np.asarray(
                        Image.fromarray(arr).resize((width, height), Image.Resampling.NEAREST)
                    )
            frames.append(arr)
            if len(frames) == num_frames:
                break

    if len(frames) != num_frames:
        raise ValueError(
            f"Decoded {len(frames)} frames for slice [{start_frame}:{end_frame}], expected {num_frames}"
        )
    return np.stack(frames, axis=0)


class CounterStrikeReader:
    """Low-level aligned window reader supporting single-POV and synchronized 10-POV clips.

    Defaults to `448x252` @ 16 Hz (exact 16:9, divisible by 14 for DINOv2-S patch14; use
    `512x288` for patch16/ResNet or `256x144` @ 8 Hz for Stage 3 latent world models).
    """

    def __init__(
        self,
        hub: CounterStrikeHub,
        *,
        action_space: ActionSpace | None = None,
        width: int = 448,
        height: int = 252,
        target_fps: int = 16,
        mask_dead_frames: bool = True,
        filter_occluded_boxes: bool = True,
        plucker_height: int | None = None,
        plucker_width: int | None = None,
    ):
        if SOURCE_FPS % target_fps != 0:
            raise ValueError(f"target_fps ({target_fps}) must divide source_fps ({SOURCE_FPS})")
        if action_space is None:
            # Lazy import avoids circular dependency with `cs2rl.models.action_space`.
            from cs2rl.models.action_space import ActionSpace as _ActionSpace

            action_space = _ActionSpace()
        self.hub = hub
        self.action_space = action_space
        self.width = width
        self.height = height
        self.target_fps = target_fps
        self.temporal_stride = SOURCE_FPS // target_fps
        self.mask_dead_frames = mask_dead_frames
        self.filter_occluded_boxes = filter_occluded_boxes
        self.plucker_height = plucker_height or height
        self.plucker_width = plucker_width or width

        self._clips_by_key: dict[str, pd.Series] | None = None
        self._round_pov_teams: dict[tuple[str, int], dict[int, str]] = {}
        self._vis_cache_match_id: str | None = None
        self._vis_cache: dict[tuple[int, int], dict[int, list]] = {}

    def _clip_row(self, sample_key: str) -> pd.Series:
        if self._clips_by_key is None:
            clips = self.hub.clips
            self._clips_by_key = {str(row["sample_key"]): row for _, row in clips.iterrows()}
        if sample_key not in self._clips_by_key:
            raise KeyError(f"Unknown sample_key in release {self.hub.release!r}: {sample_key}")
        return self._clips_by_key[sample_key]

    def _pov_teams_for_round(self, match_id: str, round_idx: int) -> dict[int, str]:
        key = (match_id, int(round_idx))
        if key not in self._round_pov_teams:
            clips = self.hub.clips
            rows = clips[(clips["match_id"] == match_id) & (clips["round_idx"] == int(round_idx))]
            self._round_pov_teams[key] = {
                int(r.pov_idx): str(r.team_side) for r in rows.itertuples(index=False)
            }
        return self._round_pov_teams[key]

    def _read_cameras(
        self, match_id: str, sample_key: str, start: int, length: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `(cameras (T, 2, 4, 4), camera_valid (T,))` for `camera_kind == 'pov'`."""
        path = self.hub.download_table(match_id, "cameras")
        table = pq.read_table(
            path,
            columns=["sample_key", "frame_idx", "camera_kind", "view_matrix", "projection"],
            filters=[
                ("sample_key", "==", sample_key),
                ("camera_kind", "==", "pov"),
                ("frame_idx", ">=", start),
                ("frame_idx", "<", start + length),
            ],
        )
        cams = np.zeros((length, 2, 4, 4), dtype=np.float32)
        valid = np.zeros(length, dtype=bool)
        for row in table.to_pylist():
            at = int(row["frame_idx"]) - start
            if 0 <= at < length and row["view_matrix"] is not None and row["projection"] is not None:
                cams[at, 0] = np.asarray(row["view_matrix"], dtype=np.float32).reshape(4, 4)
                cams[at, 1] = np.asarray(row["projection"], dtype=np.float32).reshape(4, 4)
                valid[at] = True
        return cams, valid

    def _load_match_visibility(self, match_id: str) -> dict[tuple[int, int], dict[int, list]]:
        if self._vis_cache_match_id == match_id:
            return self._vis_cache
        path = self.hub.download_table(match_id, "visibility")
        table = pq.read_table(
            path,
            columns=["round_idx", "pov_idx", "frame_idx", "players"],
        )
        by_rp: dict[tuple[int, int], dict[int, list]] = {}
        r_col = table["round_idx"].to_pylist()
        p_col = table["pov_idx"].to_pylist()
        f_col = table["frame_idx"].to_pylist()
        pl_col = table["players"].to_pylist()
        for r, p, f, pls in zip(r_col, p_col, f_col, pl_col):
            key = (int(r), int(p))
            frames_map = by_rp.get(key)
            if frames_map is None:
                frames_map = {}
                by_rp[key] = frames_map
            frames_map[int(f)] = pls or ()
        self._vis_cache_match_id = match_id
        self._vis_cache = by_rp
        return by_rp

    def _read_visibility(
        self, match_id: str, round_idx: int, pov_idx: int, start: int, length: int
    ) -> dict[str, np.ndarray]:
        """Return fixed 10-slot visibility (indexed by `player_id`) and normalized `[0, 1]` boxes.

        When `self.filter_occluded_boxes` is True, masks out occluded/wallhack boxes so only
        `(visible | line_of_sight) & ~smoke_possible` boxes have `box_valid == True`.
        """
        by_rp = self._load_match_visibility(match_id)
        frames_map = by_rp.get((int(round_idx), int(pov_idx)), {})

        boxes = np.zeros((length, 10, 4), dtype=np.float32)
        box_valid = np.zeros((length, 10), dtype=bool)
        visible = np.zeros((length, 10), dtype=bool)
        line_of_sight = np.zeros((length, 10), dtype=bool)
        smoke_possible = np.zeros((length, 10), dtype=bool)
        is_enemy = np.zeros((length, 10), dtype=bool)
        annotated = np.zeros(length, dtype=bool)

        scale = np.array([SOURCE_WIDTH, SOURCE_HEIGHT, SOURCE_WIDTH, SOURCE_HEIGHT], dtype=np.float32)
        for at in range(length):
            fidx = int(start) + at
            pls = frames_map.get(fidx)
            if pls is None:
                continue
            annotated[at] = True
            for pl in pls:
                slot = int(pl["player_id"])
                if not (0 <= slot < 10):
                    continue
                is_vis = bool(pl["visible"])
                has_los = bool(pl["line_of_sight"])
                in_smoke = bool(pl["smoke_possible"])
                visible[at, slot] = is_vis
                line_of_sight[at, slot] = has_los
                smoke_possible[at, slot] = in_smoke
                is_enemy[at, slot] = str(pl["relation"]) == "enemy"
                if pl["bbox"] is not None:
                    unoccluded = (is_vis or has_los) and (not in_smoke)
                    if (not self.filter_occluded_boxes) or unoccluded:
                        boxes[at, slot] = np.asarray(pl["bbox"], dtype=np.float32) / scale
                        box_valid[at, slot] = True

        enemy_visible = is_enemy & (visible | line_of_sight) & (~smoke_possible)
        return {
            "boxes": boxes,
            "box_valid": box_valid,
            "visible": visible,
            "line_of_sight": line_of_sight,
            "smoke_possible": smoke_possible,
            "is_enemy": is_enemy,
            "enemy_visible": enemy_visible,
            "annotated": annotated,
        }

    def read_clip_window(
        self,
        sample_key: str,
        start_frame: int = 0,
        num_frames: int = 32,
        *,
        modalities: tuple[str, ...] = ("rgb", "actions", "states"),
        anchor_view_matrix: np.ndarray | None = None,
    ) -> dict[str, np.ndarray | dict]:
        """Read one single-POV window subsampled to `target_fps`, returning leading `V=1` dim."""
        row = self._clip_row(sample_key)
        total_frames = int(row["num_frames"])
        if start_frame < 0 or num_frames < self.temporal_stride or start_frame + num_frames > total_frames:
            raise ValueError(
                f"Window [{start_frame}, {start_frame + num_frames}) out of bounds for {sample_key} ({total_frames} frames)"
            )
        if num_frames % self.temporal_stride != 0:
            raise ValueError(
                f"num_frames ({num_frames}) must be divisible by temporal_stride ({self.temporal_stride})"
            )

        match_id = str(row["match_id"])
        fps = int(row["fps"])
        stride = self.temporal_stride
        steps = num_frames // stride
        sample_indices = np.arange(0, num_frames, stride)

        use_range = bool(getattr(self.hub, "use_range_fetch", False))
        shard_row = None
        tar_path = None
        tar_index = None
        if not use_range:
            shard_row, tar_path, tar_index = self.hub.find_shard_for_sample(match_id, sample_key)

        def _get_member(member_name: str) -> bytes:
            if use_range:
                return self.hub.fetch_member_bytes(match_id, sample_key, member_name)
            assert tar_path is not None and tar_index is not None
            off, sz = tar_index[f"{sample_key}.{member_name}"]
            return self.hub.read_tar_bytes(tar_path, off, sz)

        valid_frames = np.ones((1, steps), dtype=bool)

        # Read states whenever requested OR needed to mask out post-death ragdoll frames.
        sub_states: np.ndarray | None = None
        if "states" in modalities or self.mask_dead_frames:
            arr = np.load(io.BytesIO(_get_member("states.npy")), allow_pickle=False)
            sub_states = arr[start_frame : start_frame + num_frames][sample_indices]
            if self.mask_dead_frames:
                alive = sub_states["player_alive"].astype(np.uint8)
                # Keep frame valid when alive == 1 (mask out confirmed dead frames where alive == 0).
                valid_frames[0] &= alive != 0

        out: dict[str, np.ndarray | dict] = {
            "sample_key": sample_key,
            "match_id": match_id,
            "map": str(row["map"]),
            "round_idx": int(row["round_idx"]),
            "pov_ids": np.array([int(row["pov_idx"])], dtype=np.int64),
            "player_ids": np.array([int(row["player_id"])], dtype=np.int64),
            "team_sides": (str(row["team_side"]),),
            "valid_frames": valid_frames,
            "ticks": int(row["frame0_tick"]) + (start_frame + sample_indices) * int(row["frame_tick_stride"]),
        }

        if "rgb" in modalities:
            raw = _get_member("rgb.mp4")
            frames = _decode_video_window(
                raw, start_frame, num_frames, fps, pixel_format="rgb24", width=self.width, height=self.height
            )
            out["rgb"] = np.transpose(frames[sample_indices], (0, 3, 1, 2))[None, ...]

        if "actions" in modalities:
            arr = np.load(io.BytesIO(_get_member("actions.npy")), allow_pickle=False)
            agg = aggregate_actions(arr[start_frame : start_frame + num_frames], stride)
            enc = self.action_space.encode_batch(
                agg["delta_pitch"], agg["delta_yaw"], agg["buttons"], agg["weapon_select"]
            )
            out["actions"] = {
                "delta_pitch": agg["delta_pitch"][None, ...],
                "delta_yaw": agg["delta_yaw"][None, ...],
                "buttons": agg["buttons"][None, ...],
                "weapon_select": agg["weapon_select"][None, ...],
                "pitch_bin": enc["pitch_bin"][None, ...],
                "yaw_bin": enc["yaw_bin"][None, ...],
                "weapon_class": enc["weapon_class"][None, ...],
            }

        if "states" in modalities:
            assert sub_states is not None
            out["states"] = encode_state_vector(sub_states)[None, ...]

        if "masks" in modalities or "enemy_mask" in modalities:
            if use_range:
                raw = self.hub.fetch_member_bytes(match_id, sample_key, "masks.mkv")
            else:
                assert shard_row is not None
                masks_rel = shard_row.get("masks_file")
                if pd.isna(masks_rel):
                    raise ValueError(f"No companion masks shard available for {sample_key}")
                masks_tar = self.hub.download(str(masks_rel))
                masks_idx = self.hub.tar_member_index(masks_tar)
                off, sz = masks_idx[f"{sample_key}.masks.mkv"]
                raw = self.hub.read_tar_bytes(masks_tar, off, sz)
            # Decode at native 1280x720 first so max-pooled enemy masks have 0% distant-enemy dropout.
            full_masks = _decode_video_window(raw, start_frame, num_frames, fps, pixel_format="gray")[
                sample_indices
            ]
            if "enemy_mask" in modalities:
                pov_teams = self._pov_teams_for_round(match_id, int(row["round_idx"]))
                enemy_full = extract_enemy_body_mask(full_masks, str(row["team_side"]), pov_teams)
                out["enemy_mask"] = downsample_binary_mask_maxpool(enemy_full, self.height, self.width)[
                    None, ...
                ]
            if "masks" in modalities:
                resized = np.stack(
                    [
                        np.asarray(Image.fromarray(f).resize((self.width, self.height), Image.Resampling.NEAREST))
                        for f in full_masks
                    ],
                    axis=0,
                )
                out["masks"] = resized[None, ...]

        if "depth" in modalities:
            depth_rel = shard_row.get("depth_file")
            if pd.isna(depth_rel):
                raise ValueError(f"No companion depth shard available for {sample_key} (requires release='recon')")
            depth_tar = self.hub.download(str(depth_rel))
            depth_idx = self.hub.tar_member_index(depth_tar)
            off, sz = depth_idx[f"{sample_key}.depth.mkv"]
            raw = self.hub.read_tar_bytes(depth_tar, off, sz)
            frames = _decode_video_window(
                raw,
                start_frame,
                num_frames,
                fps,
                pixel_format="gray16le",
                width=self.width,
                height=self.height,
                nearest_resize=True,
            )
            out["depth"] = (frames[sample_indices].astype(np.float32) / 65535.0).astype(np.float16)[
                None, :, None, ...
            ]

        if "cameras" in modalities or "plucker" in modalities:
            cams, cam_valid = self._read_cameras(match_id, sample_key, start_frame, num_frames)
            cams_sub = cams[sample_indices]
            cam_valid_sub = cam_valid[sample_indices]
            out["cameras"] = cams_sub[None, ...]
            out["camera_valid"] = cam_valid_sub[None, ...]
            if "plucker" in modalities:
                rays = plucker_rays_from_cameras(
                    cams_sub[:, 0],
                    cams_sub[:, 1],
                    height=self.plucker_height,
                    width=self.plucker_width,
                    anchor_view_matrix=anchor_view_matrix,
                )
                out["plucker"] = rays[None, ...]

        if "visibility" in modalities:
            vis = self._read_visibility(
                match_id, int(row["round_idx"]), int(row["pov_idx"]), start_frame, num_frames
            )
            out["visibility"] = {k: v[sample_indices][None, ...] for k, v in vis.items()}

        return out

    def read_round_window(
        self,
        match_id: str,
        round_idx: int,
        start_tick: int | None = None,
        num_frames: int = 32,
        *,
        modalities: tuple[str, ...] = ("rgb", "actions", "states"),
        max_views: int = 10,
        anchor_relative_plucker: bool = True,
    ) -> dict[str, np.ndarray | dict]:
        """Read synchronized multi-POV window ordered by canonical `player_id` (0..9).

        Ordering by `player_id` aligns view slots 1-to-1 with `visibility.parquet` across halftime
        side swaps (round 13); `team_sides` and `is_ct` indicate each player's team in this round.
        """
        clips = self.hub.clips
        rows = clips[(clips["match_id"] == match_id) & (clips["round_idx"] == int(round_idx))]
        if len(rows) != 10:
            raise ValueError(f"Expected 10 POVs for match={match_id} round={round_idx}, found {len(rows)}")
        rows = rows.sort_values("player_id").reset_index(drop=True)
        if max_views < 10:
            rows = rows.iloc[:max_views].reset_index(drop=True)

        fps = int(rows["fps"].iloc[0])
        tick_stride = int(rows["frame_tick_stride"].iloc[0])
        if start_tick is None:
            start_tick = int(rows["frame0_tick"].min())
        if num_frames % self.temporal_stride != 0:
            raise ValueError(
                f"num_frames ({num_frames}) must be divisible by temporal_stride ({self.temporal_stride})"
            )

        steps = num_frames // self.temporal_stride
        v = len(rows)
        valid_frames = np.zeros((v, steps), dtype=bool)
        ticks = start_tick + np.arange(steps, dtype=np.int64) * (tick_stride * self.temporal_stride)

        result: dict[str, np.ndarray | dict] = {
            "match_id": match_id,
            "map": str(rows["map"].iloc[0]),
            "round_idx": int(round_idx),
            "pov_ids": rows["pov_idx"].to_numpy(dtype=np.int64),
            "player_ids": rows["player_id"].to_numpy(dtype=np.int64),
            "team_sides": tuple(str(x) for x in rows["team_side"]),
            "is_ct": np.array([str(x) == "CT" for x in rows["team_side"]], dtype=bool),
            "sample_keys": tuple(str(x) for x in rows["sample_key"]),
            "valid_frames": valid_frames,
            "ticks": ticks,
        }

        if "rgb" in modalities:
            result["rgb"] = np.zeros((v, steps, 3, self.height, self.width), dtype=np.uint8)
        if "actions" in modalities:
            result["actions"] = {
                "delta_pitch": np.zeros((v, steps), dtype=np.float32),
                "delta_yaw": np.zeros((v, steps), dtype=np.float32),
                "buttons": np.zeros((v, steps, 12), dtype=np.float32),
                "weapon_select": np.zeros((v, steps), dtype=np.uint16),
                "pitch_bin": np.full((v, steps), self.action_space.config.pitch_bins // 2, dtype=np.int64),
                "yaw_bin": np.full((v, steps), self.action_space.config.yaw_bins // 2, dtype=np.int64),
                "weapon_class": np.zeros((v, steps), dtype=np.int64),
            }
        if "states" in modalities:
            result["states"] = np.zeros((v, steps, STATE_DIM), dtype=np.float32)
        if "masks" in modalities:
            result["masks"] = np.zeros((v, steps, self.height, self.width), dtype=np.uint8)
        if "enemy_mask" in modalities:
            result["enemy_mask"] = np.zeros((v, steps, self.height, self.width), dtype=np.uint8)
        if "depth" in modalities:
            result["depth"] = np.zeros((v, steps, 1, self.height, self.width), dtype=np.float16)
        if "cameras" in modalities or "plucker" in modalities:
            result["cameras"] = np.zeros((v, steps, 2, 4, 4), dtype=np.float32)
            result["camera_valid"] = np.zeros((v, steps), dtype=bool)
        if "plucker" in modalities:
            result["plucker"] = np.zeros((v, steps, 6, self.plucker_height, self.plucker_width), dtype=np.float32)
        if "visibility" in modalities:
            result["visibility"] = {
                "boxes": np.zeros((v, steps, 10, 4), dtype=np.float32),
                "box_valid": np.zeros((v, steps, 10), dtype=bool),
                "visible": np.zeros((v, steps, 10), dtype=bool),
                "line_of_sight": np.zeros((v, steps, 10), dtype=bool),
                "smoke_possible": np.zeros((v, steps, 10), dtype=bool),
                "is_enemy": np.zeros((v, steps, 10), dtype=bool),
                "enemy_visible": np.zeros((v, steps, 10), dtype=bool),
                "annotated": np.zeros((v, steps), dtype=bool),
            }

        # Defer Plucker computation until all views' cameras are collected so anchor-relative rays share 1 anchor.
        per_clip_mods = tuple(m for m in modalities if m != "plucker")
        if "plucker" in modalities and "cameras" not in per_clip_mods:
            per_clip_mods = (*per_clip_mods, "cameras")

        for slot, row in enumerate(rows.itertuples(index=False)):
            delta_ticks = int(row.frame0_tick) - start_tick
            offset_raw = delta_ticks // tick_stride if delta_ticks % tick_stride == 0 else round(delta_ticks / tick_stride)

            first_step = max(0, (offset_raw + self.temporal_stride - 1) // self.temporal_stride)
            clip_end_raw = offset_raw + int(row.num_frames)
            last_step = min(steps, clip_end_raw // self.temporal_stride)
            if first_step >= last_step:
                continue

            clip_start_raw = first_step * self.temporal_stride - offset_raw
            clip_len_raw = (last_step - first_step) * self.temporal_stride
            if clip_start_raw < 0 or clip_start_raw + clip_len_raw > int(row.num_frames):
                continue

            sub = self.read_clip_window(
                str(row.sample_key),
                start_frame=clip_start_raw,
                num_frames=clip_len_raw,
                modalities=per_clip_mods,
            )
            valid_frames[slot, first_step:last_step] = sub["valid_frames"][0]
            for key in ("rgb", "states", "masks", "enemy_mask", "depth", "cameras", "camera_valid"):
                if key in sub:
                    result[key][slot, first_step:last_step] = sub[key][0]
            if "actions" in sub:
                for ak, av_arr in sub["actions"].items():
                    result["actions"][ak][slot, first_step:last_step] = av_arr[0]
            if "visibility" in sub:
                for vk, vv_arr in sub["visibility"].items():
                    result["visibility"][vk][slot, first_step:last_step] = vv_arr[0]

        if "plucker" in modalities:
            anchor_view: np.ndarray | None = None
            if anchor_relative_plucker:
                # Pick the first valid view at t=0 (or earliest valid frame) as the shared anchor frame.
                cam_valid = result["camera_valid"]
                valid_coords = np.argwhere(cam_valid & valid_frames)
                if len(valid_coords) > 0:
                    s0, t0 = int(valid_coords[0, 0]), int(valid_coords[0, 1])
                    anchor_view = result["cameras"][s0, t0, 0]
            result["plucker"] = plucker_rays_from_cameras(
                result["cameras"][:, :, 0],
                result["cameras"][:, :, 1],
                height=self.plucker_height,
                width=self.plucker_width,
                anchor_view_matrix=anchor_view,
            )

        _ = (fps, DEMO_TICK_RATE)
        return result


def _to_tensors(obj):
    if isinstance(obj, np.ndarray):
        return torch.from_numpy(obj)
    if isinstance(obj, dict):
        return {k: _to_tensors(v) for k, v in obj.items()}
    return obj


class CounterStrikeWindowDataset(Dataset):
    """PyTorch Dataset returning canonical `(V, T, ...)` tensors for single- or multi-POV windows."""

    def __init__(
        self,
        reader: CounterStrikeReader,
        windows: list[WindowSpec] | pd.DataFrame,
        *,
        modalities: tuple[str, ...] = ("rgb", "actions", "states"),
        multi_pov: bool = False,
        max_views: int = 10,
    ):
        self.reader = reader
        self.modalities = modalities
        self.multi_pov = multi_pov
        self.max_views = max_views
        if isinstance(windows, pd.DataFrame):
            self.windows = [
                WindowSpec(
                    match_id=str(r.match_id),
                    round_idx=int(r.round_idx),
                    sample_key=str(r.sample_key) if hasattr(r, "sample_key") and pd.notna(r.sample_key) else None,
                    start_frame=int(getattr(r, "start_frame", 0)),
                    start_tick=int(r.start_tick) if hasattr(r, "start_tick") and pd.notna(r.start_tick) else None,
                    num_frames=int(getattr(r, "num_frames", 32)),
                )
                for r in windows.itertuples(index=False)
            ]
        else:
            self.windows = list(windows)

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> dict:
        spec = self.windows[idx]
        if self.multi_pov:
            sample = self.reader.read_round_window(
                spec.match_id,
                spec.round_idx,
                start_tick=spec.start_tick,
                num_frames=spec.num_frames,
                modalities=self.modalities,
                max_views=self.max_views,
            )
        else:
            if spec.sample_key is None:
                raise ValueError("Single-POV WindowSpec requires sample_key")
            sample = self.reader.read_clip_window(
                spec.sample_key,
                start_frame=spec.start_frame,
                num_frames=spec.num_frames,
                modalities=self.modalities,
            )
        return _to_tensors(sample)
