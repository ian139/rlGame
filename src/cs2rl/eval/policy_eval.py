"""Stage 2 visual policy ActionPredictor adapter, lazy RGB loaders, and 4-slice eval helpers."""

from __future__ import annotations

import io
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import av
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from cs2rl.data.dataset import CounterStrikeReader
from cs2rl.data.hub import CounterStrikeHub
from cs2rl.data.pack import VITAL_TARGET_NAMES
from cs2rl.data.parquet_trajectory import (
    _P_IDX,
    GLOBAL_FEATURE_DIM,
    PLAYER_FEATURE_DIM,
    EvalRoundData,
)
from cs2rl.data.schema import NUM_BUTTONS, STATE_FEATURE_NAMES
from cs2rl.eval.offline_action import (
    ActionPrediction,
    EvalStage1Config,
    PersistenceActionPredictor,
    _sigmoid_np,
    evaluate_4_slices,
)
from cs2rl.models.action_space import ActionSpace
from cs2rl.models.policy import VisualActionPolicy
from cs2rl.train.device import configure_mps_watermarks, pick_device

_PREV_ACTION_SCALAR_FLOAT_KEYS: tuple[str, ...] = ("delta_pitch", "delta_yaw")
_PREV_ACTION_SCALAR_INT_KEYS: tuple[str, ...] = ("weapon_class", "pitch_bin", "yaw_bin")

_STATE_IS_SCOPED_IDX: int = STATE_FEATURE_NAMES.index("is_scoped")
_STATE_ALIVE_IDX: int = STATE_FEATURE_NAMES.index("player_alive")
_STATE_IS_CT_IDX: int = STATE_FEATURE_NAMES.index("is_ct")
_VITAL_IS_SCOPED_IDX: int = VITAL_TARGET_NAMES.index("is_scoped")


def _to_cpu_tensor_no_fp64(arr: np.ndarray | torch.Tensor, *, dtype: torch.dtype | None = None) -> torch.Tensor:
    if torch.is_tensor(arr):
        t = arr.detach()
        if t.dtype == torch.float64:
            t = t.to(dtype=torch.float32)
        if dtype is not None and t.dtype != dtype:
            t = t.to(dtype=dtype)
        return t
    np_arr = np.asarray(arr)
    if np_arr.dtype == np.float64:
        np_arr = np_arr.astype(np.float32)
    t = torch.from_numpy(np.ascontiguousarray(np_arr))
    if dtype is not None and t.dtype != dtype:
        t = t.to(dtype=dtype)
    return t


def _resize_rgb_chunk(
    rgb_chunk: torch.Tensor,
    target_height: int,
    target_width: int,
) -> torch.Tensor:
    """Resize `(1, V_chunk, T_chunk, 3, H, W)` tensor cleanly to `(target_height, target_width)`."""
    bsz, views, seq_len, channels, height, width = rgb_chunk.shape
    if (height, width) == (target_height, target_width):
        return rgb_chunk
    if not rgb_chunk.is_floating_point():
        x = rgb_chunk.to(dtype=torch.float32) / 255.0
    else:
        x = rgb_chunk.to(dtype=torch.float32)
    flat = x.reshape(bsz * views * seq_len, channels, height, width)
    resized = F.interpolate(
        flat,
        size=(target_height, target_width),
        mode="bilinear",
        align_corners=False,
    ).clamp(0.0, 1.0)
    return resized.reshape(bsz, views, seq_len, channels, target_height, target_width)


def _resize_rgb_array_uint8(
    rgb: np.ndarray,
    target_height: int,
    target_width: int,
) -> np.ndarray:
    """Resize `(..., 3, H, W)` uint8/float RGB array to `(..., 3, target_height, target_width)` uint8."""
    arr = np.asarray(rgb)
    if arr.dtype != np.uint8:
        arr_f = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
        if arr_f.size > 0 and float(np.max(arr_f)) <= 1.0:
            arr_f = arr_f * 255.0
        arr = np.clip(np.rint(arr_f), 0.0, 255.0).astype(np.uint8)
    src_h, src_w = int(arr.shape[-2]), int(arr.shape[-1])
    if (src_h, src_w) == (target_height, target_width):
        return np.ascontiguousarray(arr)
    lead = arr.shape[:-3]
    flat = arr.reshape(-1, 3, src_h, src_w)
    out = np.empty((flat.shape[0], 3, target_height, target_width), dtype=np.uint8)
    for i in range(flat.shape[0]):
        hwc = np.transpose(flat[i], (1, 2, 0))
        resized = Image.fromarray(hwc).resize((target_width, target_height), Image.Resampling.BILINEAR)
        out[i] = np.transpose(np.asarray(resized, dtype=np.uint8), (2, 0, 1))
    return out.reshape(*lead, 3, target_height, target_width)


class Stage2PolicyActionPredictor:
    """Bounded-memory causal chunked `ActionPredictor` adapter for `VisualActionPolicy`.

    Strictly visual-only: reads only `obs[rgb_key]`, optional `obs["prev_action"]`,
    optional `obs["valid_frames"]`, and optional `obs["rgb_valid"]`. Never touches
    `obs["states"]` or `obs["visibility"]`.
    """

    def __init__(
        self,
        policy: VisualActionPolicy,
        *,
        action_space: ActionSpace | None = None,
        device: torch.device | str | None = None,
        name: str = "stage2_policy",
        rgb_key: str = "rgb",
        chunk_size: int = 16,
        context_len: int | None = None,
        view_batch_size: int = 10,
        max_batch_views: int | None = None,
        overlap: int = 0,
        zero_prev_action: bool = False,
        button_threshold: float = 0.5,
        use_expected_aim: bool = False,
    ) -> None:
        if int(chunk_size) < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
        if int(overlap) < 0:
            raise ValueError(f"overlap must be >= 0, got {overlap}")

        eff_views = int(max_batch_views if max_batch_views is not None else view_batch_size)
        if eff_views < 1:
            raise ValueError(f"view_batch_size/max_batch_views must be >= 1, got {eff_views}")

        if context_len is not None:
            eff_context = int(context_len)
            if eff_context < 1:
                raise ValueError(f"context_len must be >= 1, got {context_len}")
            eff_emit_step = min(int(chunk_size), eff_context)
        else:
            eff_context = int(chunk_size) + int(overlap)
            eff_emit_step = int(chunk_size)

        self.name = str(name)
        self.rgb_key = str(rgb_key)
        self.chunk_size = int(chunk_size)
        self.context_len = eff_context
        self.emit_step = eff_emit_step
        self.overlap = int(overlap)
        self.view_batch_size = eff_views
        self.max_batch_views = eff_views
        self.zero_prev_action = bool(zero_prev_action)
        self.button_threshold = float(button_threshold)
        self.use_expected_aim = bool(use_expected_aim)

        if device is None:
            self.device = pick_device()
        else:
            dev = torch.device(device)
            if dev.type == "mps":
                configure_mps_watermarks(0.25, 0.15)
            self.device = dev

        self.policy = policy.to(device=self.device, dtype=torch.float32)
        self.policy.eval()
        self.action_space = action_space or ActionSpace(policy.cfg.action_space)

    def _slice_prev_action_chunk(
        self,
        prev_action: Mapping[str, Any],
        b_idx: int | None,
        v0: int,
        v1: int,
        t0: int,
        t1: int,
    ) -> dict[str, torch.Tensor]:
        def _slice_arr(val: Any) -> torch.Tensor:
            if b_idx is None:
                sliced = val[v0:v1, t0:t1]
            else:
                sliced = val[b_idx, v0:v1, t0:t1]
            t = _to_cpu_tensor_no_fp64(sliced)
            return t.unsqueeze(0).to(device=self.device)

        chunk: dict[str, torch.Tensor] = {}
        for key in _PREV_ACTION_SCALAR_FLOAT_KEYS:
            if key in prev_action and prev_action[key] is not None:
                chunk[key] = _slice_arr(prev_action[key]).to(dtype=torch.float32)
        if "buttons" in prev_action and prev_action["buttons"] is not None:
            chunk["buttons"] = _slice_arr(prev_action["buttons"]).to(dtype=torch.float32)
        for key in _PREV_ACTION_SCALAR_INT_KEYS:
            if key in prev_action and prev_action[key] is not None:
                chunk[key] = _slice_arr(prev_action[key]).to(dtype=torch.long)
        if "valid" in prev_action and prev_action["valid"] is not None:
            chunk["valid"] = _slice_arr(prev_action["valid"]).to(dtype=torch.bool)
        return chunk

    def predict(self, obs: dict[str, Any]) -> ActionPrediction:
        if self.rgb_key not in obs or obs[self.rgb_key] is None:
            raise KeyError(f"Stage2PolicyActionPredictor requires obs[{self.rgb_key!r}]")

        raw_rgb = obs[self.rgb_key]
        if len(raw_rgb.shape) == 5:
            has_batch = False
            bsz = 1
            views, seq_len, channels, _, _ = (int(x) for x in raw_rgb.shape)
        elif len(raw_rgb.shape) == 6:
            has_batch = True
            bsz, views, seq_len, channels, _, _ = (int(x) for x in raw_rgb.shape)
        else:
            raise ValueError(
                f"Expected obs[{self.rgb_key!r}] shape (V, T, 3, H, W) or (B, V, T, 3, H, W), "
                f"got {tuple(raw_rgb.shape)}"
            )

        if channels != 3:
            raise ValueError(f"Expected 3 RGB channels, got {channels}")

        as_cfg = self.action_space.config
        lead_shape = (bsz, views, seq_len) if has_batch else (views, seq_len)

        if seq_len == 0 or views == 0 or bsz == 0:
            return ActionPrediction(
                delta_pitch=np.zeros(lead_shape, dtype=np.float32),
                delta_yaw=np.zeros(lead_shape, dtype=np.float32),
                button_probs=np.zeros((*lead_shape, as_cfg.num_buttons), dtype=np.float32),
                weapon_class=np.zeros(lead_shape, dtype=np.int64),
                pitch_logits=np.zeros((*lead_shape, as_cfg.pitch_bins), dtype=np.float32),
                yaw_logits=np.zeros((*lead_shape, as_cfg.yaw_bins), dtype=np.float32),
                button_logits=np.zeros((*lead_shape, as_cfg.num_buttons), dtype=np.float32),
                weapon_logits=np.zeros((*lead_shape, as_cfg.num_weapon_classes), dtype=np.float32),
            )

        raw_prev = None if self.zero_prev_action else obs.get("prev_action")
        raw_valid = obs.get("valid_frames")
        raw_rgb_valid = obs.get("rgb_valid")

        pitch_logits_out = np.empty((bsz, views, seq_len, as_cfg.pitch_bins), dtype=np.float32)
        yaw_logits_out = np.empty((bsz, views, seq_len, as_cfg.yaw_bins), dtype=np.float32)
        button_logits_out = np.empty((bsz, views, seq_len, as_cfg.num_buttons), dtype=np.float32)
        weapon_logits_out = np.empty((bsz, views, seq_len, as_cfg.num_weapon_classes), dtype=np.float32)

        target_h = int(self.policy.cfg.img_height)
        target_w = int(self.policy.cfg.img_width)

        was_training = self.policy.training
        self.policy.eval()
        try:
            with torch.inference_mode():
                for b in range(bsz):
                    b_sel = b if has_batch else None
                    for v0 in range(0, views, self.view_batch_size):
                        v1 = min(views, v0 + self.view_batch_size)
                        emit_start = 0
                        while emit_start < seq_len:
                            t1 = min(seq_len, emit_start + self.emit_step)
                            win_start = max(0, t1 - self.context_len)
                            emit_offset = emit_start - win_start

                            rgb_slice = (
                                raw_rgb[b, v0:v1, win_start:t1]
                                if has_batch
                                else raw_rgb[v0:v1, win_start:t1]
                            )
                            rgb_t = _to_cpu_tensor_no_fp64(rgb_slice).unsqueeze(0).to(device=self.device)
                            rgb_t = _resize_rgb_chunk(rgb_t, target_h, target_w)

                            prev_chunk = (
                                self._slice_prev_action_chunk(raw_prev, b_sel, v0, v1, win_start, t1)
                                if raw_prev is not None
                                else None
                            )

                            vf_chunk: torch.Tensor | None = None
                            if raw_valid is not None:
                                vf_slice = (
                                    raw_valid[b, v0:v1, win_start:t1]
                                    if has_batch
                                    else raw_valid[v0:v1, win_start:t1]
                                )
                                vf_chunk = (
                                    _to_cpu_tensor_no_fp64(vf_slice, dtype=torch.bool)
                                    .unsqueeze(0)
                                    .to(device=self.device)
                                )
                            if raw_rgb_valid is not None:
                                rvf_slice = (
                                    raw_rgb_valid[b, v0:v1, win_start:t1]
                                    if has_batch
                                    else raw_rgb_valid[v0:v1, win_start:t1]
                                )
                                rvf_t = (
                                    _to_cpu_tensor_no_fp64(rvf_slice, dtype=torch.bool)
                                    .unsqueeze(0)
                                    .to(device=self.device)
                                )
                                vf_chunk = rvf_t if vf_chunk is None else (vf_chunk & rvf_t)

                            out = self.policy(
                                rgb_t,
                                prev_chunk,
                                valid_frames=vf_chunk,
                                return_aux=False,
                            )

                            pitch_logits_out[b, v0:v1, emit_start:t1] = (
                                out["pitch_logits"][0, :, emit_offset:].detach().cpu().to(torch.float32).numpy()
                            )
                            yaw_logits_out[b, v0:v1, emit_start:t1] = (
                                out["yaw_logits"][0, :, emit_offset:].detach().cpu().to(torch.float32).numpy()
                            )
                            button_logits_out[b, v0:v1, emit_start:t1] = (
                                out["button_logits"][0, :, emit_offset:].detach().cpu().to(torch.float32).numpy()
                            )
                            weapon_logits_out[b, v0:v1, emit_start:t1] = (
                                out["weapon_logits"][0, :, emit_offset:].detach().cpu().to(torch.float32).numpy()
                            )
                            emit_start = t1
        finally:
            self.policy.train(was_training)

        if not has_batch:
            pitch_logits = pitch_logits_out[0]
            yaw_logits = yaw_logits_out[0]
            button_logits = button_logits_out[0]
            weapon_logits = weapon_logits_out[0]
        else:
            pitch_logits = pitch_logits_out
            yaw_logits = yaw_logits_out
            button_logits = button_logits_out
            weapon_logits = weapon_logits_out

        button_probs = _sigmoid_np(button_logits)
        weapon_class = np.argmax(weapon_logits, axis=-1).astype(np.int64)

        if self.use_expected_aim:
            p_prob = np.exp(pitch_logits - np.max(pitch_logits, axis=-1, keepdims=True))
            p_prob /= np.sum(p_prob, axis=-1, keepdims=True)
            delta_pitch = np.tensordot(
                p_prob, self.action_space.pitch_centers.astype(np.float32), axes=([-1], [0])
            ).astype(np.float32)

            y_prob = np.exp(yaw_logits - np.max(yaw_logits, axis=-1, keepdims=True))
            y_prob /= np.sum(y_prob, axis=-1, keepdims=True)
            delta_yaw = np.tensordot(
                y_prob, self.action_space.yaw_centers.astype(np.float32), axes=([-1], [0])
            ).astype(np.float32)
        else:
            delta_pitch = self.action_space.dequantize_pitch(np.argmax(pitch_logits, axis=-1)).astype(np.float32)
            delta_yaw = self.action_space.dequantize_yaw(np.argmax(yaw_logits, axis=-1)).astype(np.float32)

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


def decode_clip_rgb_strided(
    raw_bytes: bytes,
    start_frame: int,
    num_frames: int,
    stride: int,
    fps: int,
    *,
    width: int,
    height: int,
) -> dict[int, np.ndarray]:
    """Decode only frames where `(idx - start_frame) % stride == 0` into `(3, H, W)` uint8."""
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    if num_frames <= 0:
        return {}

    end_frame = int(start_frame) + int(num_frames)
    frames: dict[int, np.ndarray] = {}
    expected_steps = (int(num_frames) + int(stride) - 1) // int(stride)

    with av.open(io.BytesIO(raw_bytes)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        start_time = stream.start_time or 0
        time_base = float(stream.time_base)

        if start_frame > 32 and time_base > 0:
            target_sec = max(0.0, (start_frame - 8) / float(max(1, fps)))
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
            rel = idx - start_frame
            if rel % stride != 0:
                continue
            step = rel // stride
            arr = decoded.reformat(width=width, height=height, format="rgb24").to_ndarray()
            frames[step] = np.ascontiguousarray(np.transpose(arr, (2, 0, 1)))
            if len(frames) >= expected_steps:
                break

    return frames


ClipLocator = Callable[[str, str], tuple[Path, Mapping[str, Sequence[int]]] | None]
"""`locate(match_id, sample_key) -> (tar_path, tar_index) | None`; `tar_index` maps member name -> `(offset, size)`."""


def _read_tar_member(tar_path: Path, offset: int, size: int) -> bytes:
    with open(tar_path, "rb") as fh:
        fh.seek(int(offset))
        return fh.read(int(size))


def load_round_rgb_from_clips(
    clips: pd.DataFrame,
    er: EvalRoundData,
    locate: ClipLocator,
    *,
    width: int,
    height: int,
    target_fps: int = 16,
    player_ids: Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load step-aligned RGB `(V, K, 3, H, W)` uint8 and `rgb_valid` `(V, K)` from `{sample_key}.rgb.mp4` clips.

    `V = len(player_ids)` (default all 10 POVs, view `i` is `player_ids[i]`). Clips are aligned to the
    round steps via `frame0_tick` / `frame_tick_stride`, and only strided target frames are decoded.
    Clips whose `locate` returns `None` or whose tar index lacks the RGB member are skipped.
    """
    pids = list(range(10)) if player_ids is None else [int(p) for p in player_ids]
    view_of = {pid: v for v, pid in enumerate(pids)}
    k_len = len(er.ticks)
    rgb = np.zeros((len(pids), k_len, 3, height, width), dtype=np.uint8)
    rgb_valid = np.zeros((len(pids), k_len), dtype=bool)
    if k_len == 0 or not pids:
        return rgb, rgb_valid

    rows = clips[(clips["match_id"] == er.match_id) & (clips["round_idx"] == int(er.round_idx))]
    if len(rows) == 0:
        return rgb, rgb_valid

    start_tick = int(er.ticks[0])
    for row in rows.itertuples(index=False):
        view = view_of.get(int(row.player_id))
        if view is None:
            continue

        fps = int(row.fps)
        temporal_stride = max(1, round(fps / float(max(1, target_fps))))
        tick_stride = max(1, int(row.frame_tick_stride))
        row_num_frames = int(row.num_frames)
        if row_num_frames <= 0:
            continue

        delta_ticks = int(row.frame0_tick) - start_tick
        offset_raw = (
            delta_ticks // tick_stride
            if delta_ticks % tick_stride == 0
            else round(delta_ticks / tick_stride)
        )
        first_step = max(0, (offset_raw + temporal_stride - 1) // temporal_stride)
        clip_end_raw = offset_raw + row_num_frames
        last_step = min(k_len, clip_end_raw // temporal_stride)
        if first_step >= last_step:
            continue

        clip_start_raw = first_step * temporal_stride - offset_raw
        clip_len_raw = (last_step - first_step) * temporal_stride
        if clip_start_raw < 0 or clip_start_raw + clip_len_raw > row_num_frames:
            continue

        sample_key = str(row.sample_key)
        located = locate(er.match_id, sample_key)
        if located is None:
            continue
        tar_path, tar_index = located
        member = tar_index.get(f"{sample_key}.rgb.mp4")
        if member is None:
            continue
        off, sz = member
        decoded_steps = decode_clip_rgb_strided(
            _read_tar_member(Path(tar_path), off, sz),
            start_frame=clip_start_raw,
            num_frames=clip_len_raw,
            stride=temporal_stride,
            fps=fps,
            width=width,
            height=height,
        )
        for step_idx, frame_chw in decoded_steps.items():
            k_pos = first_step + int(step_idx)
            if 0 <= k_pos < k_len:
                rgb[view, k_pos] = frame_chw
                rgb_valid[view, k_pos] = True

    return rgb, rgb_valid


def load_round_rgb_from_hub(
    hub: CounterStrikeHub,
    er: EvalRoundData,
    *,
    width: int,
    height: int,
    target_fps: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Lazily load `(10, K, 3, H, W)` uint8 RGB and `rgb_valid` `(10, K)` from HF tar clips.

    Tolerates rounds with `<10` POVs in `hub.clips`; may download shards via `hub.find_shard_for_sample`.
    """

    def _locate(match_id: str, sample_key: str) -> tuple[Path, Mapping[str, Sequence[int]]]:
        _, tar_path, tar_index = hub.find_shard_for_sample(match_id, sample_key)
        return tar_path, tar_index

    return load_round_rgb_from_clips(
        hub.clips, er, _locate, width=width, height=height, target_fps=target_fps
    )


def _decode_shard_mp4(mp4_path: Path) -> np.ndarray:
    frames: list[np.ndarray] = []
    with av.open(str(mp4_path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for frame in container.decode(video=0):
            frames.append(np.ascontiguousarray(np.transpose(frame.to_ndarray(format="rgb24"), (2, 0, 1))))
    if not frames:
        raise ValueError(f"Empty video shard: {mp4_path}")
    return np.stack(frames, axis=0)


class ShardRoundRGBIndex:
    """Lazy round RGB reader backed by packed H.264 + NPZ shards with bounded LRU cache."""

    def __init__(
        self,
        shards_dir: str | Path,
        *,
        width: int = 448,
        height: int = 252,
        cache_shards: int = 2,
    ) -> None:
        self.shard_root = Path(shards_dir).resolve()
        self.width = int(width)
        self.height = int(height)
        self.cache_shards = max(1, int(cache_shards))
        self.manifest = pd.read_parquet(self.shard_root / "manifest.parquet").reset_index(drop=True)
        self._cache: OrderedDict[str, dict[str, Any]] = OrderedDict()

        self._round_to_rows: dict[tuple[str, int], list[dict[str, Any]]] = {}
        for row in self.manifest.to_dict(orient="records"):
            key = (str(row["match_id"]), int(row["round_idx"]))
            self._round_to_rows.setdefault(key, []).append(row)

    def _load_shard(self, shard_name: str, v: int, t: int, has_rgb: bool) -> dict[str, Any]:
        if shard_name in self._cache:
            self._cache.move_to_end(shard_name)
            return self._cache[shard_name]

        sdir = self.shard_root / shard_name
        with np.load(sdir / "labels.npz") as npz:
            labels = {k: npz[k] for k in npz.files}

        n = int(labels["valid_frames"].shape[0])
        rgb = None
        if has_rgb and (sdir / "rgb.mp4").exists():
            flat = _decode_shard_mp4(sdir / "rgb.mp4")
            rgb = flat.reshape(n, v, t, 3, flat.shape[-2], flat.shape[-1])

        entry = {"rgb": rgb, "labels": labels}
        self._cache[shard_name] = entry
        while len(self._cache) > self.cache_shards:
            self._cache.popitem(last=False)
        return entry

    def load_round_rgb(self, er: EvalRoundData) -> tuple[np.ndarray, np.ndarray]:
        k_len = len(er.ticks)
        rgb = np.zeros((10, k_len, 3, self.height, self.width), dtype=np.uint8)
        rgb_valid = np.zeros((10, k_len), dtype=bool)
        if k_len == 0:
            return rgb, rgb_valid

        rows = self._round_to_rows.get((str(er.match_id), int(er.round_idx)), [])
        if not rows:
            return rgb, rgb_valid

        tick_to_k = {int(tk): k for k, tk in enumerate(er.ticks)}
        for row in rows:
            shard_name = str(row["shard_dir"])
            local_i = int(row["index_in_shard"])
            v = int(row["num_views"])
            t = int(row["num_steps"])
            has_rgb = bool(row["has_rgb"])

            entry = self._load_shard(shard_name, v, t, has_rgb)
            if entry["rgb"] is None:
                continue

            labels = entry["labels"]
            win_ticks = labels["ticks"][local_i]
            win_pids = labels["player_ids"][local_i]
            win_valid = labels["valid_frames"][local_i]
            win_rgb = entry["rgb"][local_i]
            if (int(win_rgb.shape[-2]), int(win_rgb.shape[-1])) != (self.height, self.width):
                win_rgb = _resize_rgb_array_uint8(win_rgb, self.height, self.width)

            for t_idx, tk in enumerate(win_ticks):
                k_pos = tick_to_k.get(int(tk))
                if k_pos is None:
                    continue
                for v_idx, pid in enumerate(win_pids):
                    pid_i = int(pid)
                    if 0 <= pid_i < 10 and bool(win_valid[v_idx, t_idx]):
                        rgb[pid_i, k_pos] = win_rgb[v_idx, t_idx]
                        rgb_valid[pid_i, k_pos] = True

        return rgb, rgb_valid


def make_lazy_rgb_obs_transform(
    *,
    hub: CounterStrikeHub | None = None,
    reader: CounterStrikeReader | None = None,
    shards_dir: str | Path | None = None,
    rgb_provider: (
        Callable[[EvalRoundData], np.ndarray | tuple[np.ndarray, np.ndarray]]
        | Mapping[tuple[str, int], np.ndarray | tuple[np.ndarray, np.ndarray]]
        | None
    ) = None,
    width: int = 448,
    height: int = 252,
    target_fps: int = 16,
    cache_shards: int = 2,
) -> Callable[[EvalRoundData, dict[str, Any]], dict[str, Any]]:
    """Create a per-round lazy `obs_transform` attaching `(10, K, 3, H, W)` uint8 `rgb` and `rgb_valid`."""
    eff_hub = hub if hub is not None else (reader.hub if reader is not None else None)
    shard_index = (
        ShardRoundRGBIndex(shards_dir, width=width, height=height, cache_shards=cache_shards)
        if (rgb_provider is None and shards_dir is not None)
        else None
    )
    if rgb_provider is None and shard_index is None and eff_hub is None:
        raise ValueError("Provide at least one of rgb_provider, shards_dir, hub, or reader")

    def _transform(er: EvalRoundData, obs: dict[str, Any]) -> dict[str, Any]:
        k_len = len(er.ticks)
        rgb_valid: np.ndarray | None = None

        if rgb_provider is not None:
            raw = (
                rgb_provider[(str(er.match_id), int(er.round_idx))]
                if isinstance(rgb_provider, Mapping)
                else rgb_provider(er)
            )
            if isinstance(raw, tuple):
                raw_rgb, raw_valid = raw
                rgb_valid = np.asarray(raw_valid, dtype=bool)
            else:
                raw_rgb = raw
            arr = _resize_rgb_array_uint8(np.asarray(raw_rgb), height, width)
            if arr.shape[0] < 10:
                padded = np.zeros((10, k_len, 3, height, width), dtype=np.uint8)
                padded[: arr.shape[0]] = arr
                if rgb_valid is None:
                    rgb_valid = np.zeros((10, k_len), dtype=bool)
                    rgb_valid[: arr.shape[0]] = True
                elif rgb_valid.shape[0] < 10:
                    pv = np.zeros((10, k_len), dtype=bool)
                    pv[: rgb_valid.shape[0]] = rgb_valid
                    rgb_valid = pv
                arr = padded
            elif rgb_valid is None:
                rgb_valid = np.ones((10, k_len), dtype=bool)
            rgb = arr
        elif shard_index is not None:
            rgb, rgb_valid = shard_index.load_round_rgb(er)
        else:
            assert eff_hub is not None
            rgb, rgb_valid = load_round_rgb_from_hub(
                eff_hub,
                er,
                width=width,
                height=height,
                target_fps=target_fps,
            )

        new_obs = dict(obs)
        new_obs["rgb"] = rgb
        if rgb_valid is not None:
            new_obs["rgb_valid"] = rgb_valid
        return new_obs

    return _transform


def load_eval_rounds_from_shards(
    shards_dir: str | Path,
    *,
    split: str | None = None,
    maps: Sequence[str] | str | None = None,
    max_rounds: int | None = None,
    action_space: ActionSpace | None = None,
) -> list[EvalRoundData]:
    """Reconstruct `EvalRoundData` objects offline from packed `manifest.parquet` + `labels.npz`."""
    root = Path(shards_dir).resolve()
    manifest_path = root / "manifest.parquet"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Shard manifest not found: {manifest_path}")

    manifest = pd.read_parquet(manifest_path).reset_index(drop=True)
    if split is not None and "split" in manifest.columns:
        manifest = manifest[manifest["split"].astype(str) == str(split)]

    if maps is not None:
        if isinstance(maps, str):
            map_set = {m.strip() for m in maps.split(",") if m.strip()}
        else:
            map_set = {str(m).strip() for m in maps if str(m).strip()}
        if map_set and "map_name" in manifest.columns:
            manifest = manifest[manifest["map_name"].astype(str).isin(map_set)]

    if manifest.empty:
        return []

    space = action_space or ActionSpace()
    shard_labels_cache: dict[str, dict[str, np.ndarray]] = {}

    def _get_shard_labels(shard_name: str) -> dict[str, np.ndarray]:
        if shard_name not in shard_labels_cache:
            with np.load(root / shard_name / "labels.npz") as npz:
                shard_labels_cache[shard_name] = {k: npz[k] for k in npz.files}
        return shard_labels_cache[shard_name]

    grouped_rows: OrderedDict[tuple[str, int], list[dict[str, Any]]] = OrderedDict()
    for row in manifest.to_dict(orient="records"):
        key = (str(row["match_id"]), int(row["round_idx"]))
        if key not in grouped_rows and max_rounds is not None and len(grouped_rows) >= int(max_rounds):
            continue
        grouped_rows.setdefault(key, []).append(row)

    eval_rounds: list[EvalRoundData] = []
    for (match_id, round_idx), rows in grouped_rows.items():
        map_name = "unknown"
        for row in rows:
            if "map_name" in row and str(row["map_name"]).strip():
                map_name = str(row["map_name"]).strip()
                break

        tick_sets: list[np.ndarray] = []
        for row in rows:
            lbl = _get_shard_labels(str(row["shard_dir"]))
            tick_sets.append(lbl["ticks"][int(row["index_in_shard"])].astype(np.int64))
        ticks = np.unique(np.concatenate(tick_sets)) if tick_sets else np.zeros(0, dtype=np.int64)
        k_len = len(ticks)
        if k_len == 0:
            continue
        tick_to_k = {int(tk): k for k, tk in enumerate(ticks)}

        player_alive = np.zeros((k_len, 10), dtype=bool)
        player_is_ct = np.zeros((k_len, 10), dtype=bool)
        player_is_ct[:, :5] = True
        player_slot = np.full((k_len, 10), -1, dtype=np.int64)
        ct_mask = np.zeros((k_len, 5), dtype=bool)
        t_mask = np.zeros((k_len, 5), dtype=bool)
        ct_alive = np.zeros((k_len, 5), dtype=bool)
        t_alive = np.zeros((k_len, 5), dtype=bool)
        ct_player_ids = np.full((k_len, 5), -1, dtype=np.int64)
        t_player_ids = np.full((k_len, 5), -1, dtype=np.int64)

        ct_features_norm = np.zeros((k_len, 5, PLAYER_FEATURE_DIM), dtype=np.float32)
        t_features_norm = np.zeros((k_len, 5, PLAYER_FEATURE_DIM), dtype=np.float32)
        global_ct_norm = np.zeros((k_len, GLOBAL_FEATURE_DIM), dtype=np.float32)
        global_t_norm = np.zeros((k_len, GLOBAL_FEATURE_DIM), dtype=np.float32)

        def _empty_team_actions() -> dict[str, np.ndarray]:
            return {
                "delta_pitch": np.zeros((k_len, 5), dtype=np.float32),
                "delta_yaw": np.zeros((k_len, 5), dtype=np.float32),
                "buttons": np.zeros((k_len, 5, NUM_BUTTONS), dtype=np.float32),
                "weapon_class": np.zeros((k_len, 5), dtype=np.int64),
                "pitch_bin": np.full((k_len, 5), space.config.pitch_bins // 2, dtype=np.int64),
                "yaw_bin": np.full((k_len, 5), space.config.yaw_bins // 2, dtype=np.int64),
                "weapon_select": np.zeros((k_len, 5), dtype=np.int64),
            }

        ct_actions = _empty_team_actions()
        t_actions = _empty_team_actions()

        dp_10 = np.zeros((k_len, 10), dtype=np.float32)
        dy_10 = np.zeros((k_len, 10), dtype=np.float32)
        btn_10 = np.zeros((k_len, 10, NUM_BUTTONS), dtype=np.float32)
        wc_10 = np.zeros((k_len, 10), dtype=np.int64)
        pb_10 = np.full((k_len, 10), space.config.pitch_bins // 2, dtype=np.int64)
        yb_10 = np.full((k_len, 10), space.config.yaw_bins // 2, dtype=np.int64)
        ws_10 = np.zeros((k_len, 10), dtype=np.int64)
        scoped_10 = np.zeros((k_len, 10), dtype=bool)
        present_10 = np.zeros((k_len, 10), dtype=bool)

        enemy_visible = np.zeros((k_len, 10), dtype=bool)
        enemy_boxes = np.zeros((k_len, 10, 10, 4), dtype=np.float32)
        enemy_box_valid = np.zeros((k_len, 10, 10), dtype=bool)
        camera_known = np.zeros((k_len, 10), dtype=bool)

        for row in rows:
            lbl = _get_shard_labels(str(row["shard_dir"]))
            li = int(row["index_in_shard"])
            win_ticks = lbl["ticks"][li]
            win_pids = lbl["player_ids"][li]
            win_valid = lbl["valid_frames"][li]

            states_arr = lbl["states"][li] if "states" in lbl else None
            vitals_arr = lbl["vitals"][li] if "vitals" in lbl else None
            dp_arr = lbl["actions__delta_pitch"][li] if "actions__delta_pitch" in lbl else None
            dy_arr = lbl["actions__delta_yaw"][li] if "actions__delta_yaw" in lbl else None
            btn_arr = lbl["actions__buttons"][li] if "actions__buttons" in lbl else None
            wc_arr = lbl["actions__weapon_class"][li] if "actions__weapon_class" in lbl else None
            pb_arr = lbl["actions__pitch_bin"][li] if "actions__pitch_bin" in lbl else None
            yb_arr = lbl["actions__yaw_bin"][li] if "actions__yaw_bin" in lbl else None
            ws_arr = lbl["actions__weapon_select"][li] if "actions__weapon_select" in lbl else None

            cam_valid = lbl["camera_valid"][li] if "camera_valid" in lbl else None
            vis_ann = lbl["visibility__annotated"][li] if "visibility__annotated" in lbl else None
            vis_ev = lbl["visibility__enemy_visible"][li] if "visibility__enemy_visible" in lbl else None
            vis_boxes = lbl["visibility__boxes"][li] if "visibility__boxes" in lbl else None
            vis_bv = lbl["visibility__box_valid"][li] if "visibility__box_valid" in lbl else None
            vis_ie = lbl["visibility__is_enemy"][li] if "visibility__is_enemy" in lbl else None

            for t_idx, tk in enumerate(win_ticks):
                k_pos = tick_to_k.get(int(tk))
                if k_pos is None:
                    continue
                for v_idx, pid in enumerate(win_pids):
                    pid_i = int(pid)
                    if not (0 <= pid_i < 10):
                        continue
                    v_ok = bool(win_valid[v_idx, t_idx])
                    if not v_ok:
                        continue
                    present_10[k_pos, pid_i] = True
                    alive_flag = True
                    if states_arr is not None:
                        alive_flag = bool(states_arr[v_idx, t_idx, _STATE_ALIVE_IDX] > 0.5)
                        player_is_ct[k_pos, pid_i] = bool(states_arr[v_idx, t_idx, _STATE_IS_CT_IDX] > 0.5)
                        scoped_10[k_pos, pid_i] = bool(states_arr[v_idx, t_idx, _STATE_IS_SCOPED_IDX] > 0.5)
                    elif vitals_arr is not None:
                        scoped_10[k_pos, pid_i] = bool(vitals_arr[v_idx, t_idx, _VITAL_IS_SCOPED_IDX] > 0.5)

                    player_alive[k_pos, pid_i] = alive_flag
                    if dp_arr is not None:
                        dp_val = float(dp_arr[v_idx, t_idx])
                        dp_10[k_pos, pid_i] = dp_val
                        pb_10[k_pos, pid_i] = (
                            int(pb_arr[v_idx, t_idx])
                            if pb_arr is not None
                            else int(space.quantize_pitch(np.array([dp_val], dtype=np.float32))[0])
                        )
                    if dy_arr is not None:
                        dy_val = float(dy_arr[v_idx, t_idx])
                        dy_10[k_pos, pid_i] = dy_val
                        yb_10[k_pos, pid_i] = (
                            int(yb_arr[v_idx, t_idx])
                            if yb_arr is not None
                            else int(space.quantize_yaw(np.array([dy_val], dtype=np.float32))[0])
                        )
                    if btn_arr is not None:
                        btn_10[k_pos, pid_i] = btn_arr[v_idx, t_idx].astype(np.float32)
                    if wc_arr is not None:
                        wc_10[k_pos, pid_i] = int(wc_arr[v_idx, t_idx])
                    if ws_arr is not None:
                        ws_10[k_pos, pid_i] = int(ws_arr[v_idx, t_idx])

                    if cam_valid is not None:
                        camera_known[k_pos, pid_i] = bool(cam_valid[v_idx, t_idx])
                    elif vis_ann is not None:
                        camera_known[k_pos, pid_i] = bool(vis_ann[v_idx, t_idx])
                    else:
                        camera_known[k_pos, pid_i] = True

                    if vis_ev is not None:
                        if vis_ev.ndim >= 3:
                            ev_vec = vis_ev[v_idx, t_idx]
                            if vis_ie is not None:
                                ev_vec = ev_vec & vis_ie[v_idx, t_idx]
                            enemy_visible[k_pos, pid_i] = bool(np.any(ev_vec))
                        else:
                            enemy_visible[k_pos, pid_i] = bool(vis_ev[v_idx, t_idx])

                    if vis_boxes is not None and vis_bv is not None:
                        enemy_boxes[k_pos, pid_i] = vis_boxes[v_idx, t_idx].astype(np.float32)
                        bv_vec = vis_bv[v_idx, t_idx].astype(bool)
                        if vis_ie is not None:
                            bv_vec = bv_vec & vis_ie[v_idx, t_idx].astype(bool)
                        enemy_box_valid[k_pos, pid_i] = bv_vec

        idx_scoped = _P_IDX["is_scoped"]
        idx_alive = _P_IDX["player_alive"]
        for k in range(k_len):
            ct_s = 0
            t_s = 0
            for pid_i in range(10):
                if not present_10[k, pid_i]:
                    continue
                is_ct = bool(player_is_ct[k, pid_i])
                if is_ct and ct_s < 5:
                    slot = ct_s
                    ct_s += 1
                    player_slot[k, pid_i] = slot
                    ct_mask[k, slot] = True
                    ct_alive[k, slot] = bool(player_alive[k, pid_i])
                    ct_player_ids[k, slot] = pid_i
                    ct_features_norm[k, slot, idx_scoped] = 1.0 if scoped_10[k, pid_i] else 0.0
                    ct_features_norm[k, slot, idx_alive] = 1.0 if player_alive[k, pid_i] else 0.0
                    ct_actions["delta_pitch"][k, slot] = dp_10[k, pid_i]
                    ct_actions["delta_yaw"][k, slot] = dy_10[k, pid_i]
                    ct_actions["buttons"][k, slot] = btn_10[k, pid_i]
                    ct_actions["weapon_class"][k, slot] = wc_10[k, pid_i]
                    ct_actions["pitch_bin"][k, slot] = pb_10[k, pid_i]
                    ct_actions["yaw_bin"][k, slot] = yb_10[k, pid_i]
                    ct_actions["weapon_select"][k, slot] = ws_10[k, pid_i]
                elif (not is_ct) and t_s < 5:
                    slot = t_s
                    t_s += 1
                    player_slot[k, pid_i] = slot
                    t_mask[k, slot] = True
                    t_alive[k, slot] = bool(player_alive[k, pid_i])
                    t_player_ids[k, slot] = pid_i
                    t_features_norm[k, slot, idx_scoped] = 1.0 if scoped_10[k, pid_i] else 0.0
                    t_features_norm[k, slot, idx_alive] = 1.0 if player_alive[k, pid_i] else 0.0
                    t_actions["delta_pitch"][k, slot] = dp_10[k, pid_i]
                    t_actions["delta_yaw"][k, slot] = dy_10[k, pid_i]
                    t_actions["buttons"][k, slot] = btn_10[k, pid_i]
                    t_actions["weapon_class"][k, slot] = wc_10[k, pid_i]
                    t_actions["pitch_bin"][k, slot] = pb_10[k, pid_i]
                    t_actions["yaw_bin"][k, slot] = yb_10[k, pid_i]
                    t_actions["weapon_select"][k, slot] = ws_10[k, pid_i]

        done = np.zeros(k_len, dtype=bool)
        done[-1] = True
        denom = float(max(1, int(ticks[-1]) - int(ticks[0])))
        progress = np.clip((ticks - int(ticks[0])).astype(np.float32) / denom, 0.0, 1.0).astype(np.float32)

        eval_rounds.append(
            EvalRoundData(
                match_id=match_id,
                map_name=map_name,
                round_idx=round_idx,
                round_freeze_end=int(ticks[0]),
                round_end=int(ticks[-1]),
                winner="CT",
                reason="shard_reconstructed",
                ct_win=0.5,
                ticks=ticks,
                done=done,
                progress=progress,
                heuristic_score=np.zeros(k_len, dtype=np.float32),
                ct_features_norm=ct_features_norm,
                t_features_norm=t_features_norm,
                ct_mask=ct_mask,
                t_mask=t_mask,
                ct_alive=ct_alive,
                t_alive=t_alive,
                global_ct_norm=global_ct_norm,
                global_t_norm=global_t_norm,
                ct_player_ids=ct_player_ids,
                t_player_ids=t_player_ids,
                ct_actions=ct_actions,
                t_actions=t_actions,
                pitch=np.zeros((k_len, 10), dtype=np.float32),
                yaw=np.zeros((k_len, 10), dtype=np.float32),
                active_weapon_id=np.zeros((k_len, 10), dtype=np.int64),
                has_bomb=np.zeros((k_len, 10), dtype=bool),
                has_defuser=np.zeros((k_len, 10), dtype=bool),
                player_is_ct=player_is_ct,
                player_alive=player_alive,
                player_slot=player_slot,
                enemy_visible=enemy_visible,
                enemy_boxes=enemy_boxes,
                enemy_box_valid=enemy_box_valid,
                camera_known=camera_known,
                events_df=pd.DataFrame(columns=["tick", "event", "player_id", "attacker_id", "round_idx"]),
            )
        )

    return eval_rounds


def _extract_key_metrics(eval_res: dict[str, Any]) -> dict[str, float | None]:
    slices = eval_res.get("slices", {})
    s1 = slices.get("active_duel", {})
    s2 = slices.get("damage_kill_initiation", {})
    return {
        "target_dir_acc": s1.get("target_dir_acc"),
        "time_to_first_shot_sec": s1.get("time_to_first_shot_sec"),
        "aim_on_bbox_rate": s2.get("aim_on_bbox_rate"),
        "window_fire_recall": s2.get("window_fire_recall"),
    }


def evaluate_stage2_policy(
    eval_rounds: Sequence[EvalRoundData],
    policy: VisualActionPolicy,
    *,
    eval_config: EvalStage1Config | None = None,
    obs_transform: Callable[[EvalRoundData, dict[str, Any]], dict[str, Any]] | None = None,
    device: torch.device | str | None = None,
    chunk_size: int = 16,
    context_len: int | None = None,
    view_batch_size: int = 10,
    max_batch_views: int | None = None,
    overlap: int = 0,
    button_threshold: float = 0.5,
    use_expected_aim: bool = False,
    include_persistence: bool = True,
    include_zero_prev_action: bool = True,
    policy_name: str = "stage2_policy",
) -> dict[str, Any]:
    """Evaluate a Stage 2 visual policy alongside `PersistenceActionPredictor` and zeroed `prev_action`."""
    rounds_list = list(eval_rounds)
    action_space = ActionSpace(policy.cfg.action_space)
    eff_views = int(max_batch_views if max_batch_views is not None else view_batch_size)

    policy_pred = Stage2PolicyActionPredictor(
        policy,
        action_space=action_space,
        device=device,
        name=policy_name,
        chunk_size=chunk_size,
        context_len=context_len,
        view_batch_size=eff_views,
        overlap=overlap,
        zero_prev_action=False,
        button_threshold=button_threshold,
        use_expected_aim=use_expected_aim,
    )

    predictors_res: dict[str, Any] = {}
    predictors_res[policy_name] = evaluate_4_slices(
        rounds_list,
        policy_pred,
        config=eval_config,
        action_space=action_space,
        obs_transform=obs_transform,
    )

    if include_persistence:
        persistence_pred = PersistenceActionPredictor()
        predictors_res["persistence"] = evaluate_4_slices(
            rounds_list,
            persistence_pred,
            config=eval_config,
            action_space=action_space,
            obs_transform=None,
        )

    if include_zero_prev_action:
        zero_prev_name = f"{policy_name}_zero_prev_action"
        zero_prev_pred = Stage2PolicyActionPredictor(
            policy,
            action_space=action_space,
            device=device,
            name=zero_prev_name,
            chunk_size=chunk_size,
            context_len=context_len,
            view_batch_size=eff_views,
            overlap=overlap,
            zero_prev_action=True,
            button_threshold=button_threshold,
            use_expected_aim=use_expected_aim,
        )
        predictors_res[zero_prev_name] = evaluate_4_slices(
            rounds_list,
            zero_prev_pred,
            config=eval_config,
            action_space=action_space,
            obs_transform=obs_transform,
        )

    summary = {pname: _extract_key_metrics(pdata) for pname, pdata in predictors_res.items()}
    return {
        "n_rounds": len(rounds_list),
        "predictors": predictors_res,
        "summary": summary,
    }


__all__ = [
    "ClipLocator",
    "ShardRoundRGBIndex",
    "Stage2PolicyActionPredictor",
    "decode_clip_rgb_strided",
    "evaluate_stage2_policy",
    "load_eval_rounds_from_shards",
    "load_round_rgb_from_clips",
    "load_round_rgb_from_hub",
    "make_lazy_rgb_obs_transform",
]
