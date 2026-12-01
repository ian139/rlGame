"""Compact H.264 + NPZ shard packer, latent shard I/O, and shard-grouped PyTorch Dataset.

Replaces raw `torch.save(np.ndarray)` (which triggered pickle_protocol=2 latin-1 byte doubling
at ~14-18 GB/POV-hr) with:
- Stage 2 video shards: 16 Hz H.264 CRF 24 `rgb.mp4` + `np.savez_compressed` `labels.npz`
  (including bitpacked max-pooled `enemy_mask`), ~0.14-0.25 GB/POV-hr (~19-35 GB for Dust II).
- Stage 3 latent shards: native `torch.Tensor` (`fp16`/`bf16`) saved with `pickle_protocol=4`.
- `ShardGroupedSampler` + bounded shard ring cache in `PackedShardDataset` to avoid random-shard thrashing.
"""

from __future__ import annotations

import os
from collections import OrderedDict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import av
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler

from cs2rl.data.dataset import CounterStrikeReader, WindowSpec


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

    return arrays


def write_video_shard(
    buffer: list[dict[str, Any]],
    shard_dir: Path,
    *,
    fps: int = 16,
    crf: int = 24,
    preset: str = "fast",
) -> list[dict[str, Any]]:
    """Write a list of canonical window dicts into one H.264 + NPZ shard directory."""
    if not buffer:
        return []
    shard_dir.mkdir(parents=True, exist_ok=True)

    sample_rgb = buffer[0].get("rgb")
    v, t, h, w = 1, int(buffer[0]["valid_frames"].shape[-1]), 0, 0
    if sample_rgb is not None:
        v, t, _, h, w = sample_rgb.shape
        stacked_rgb = np.stack([item["rgb"] for item in buffer], axis=0)  # (N, V, T, 3, H, W)
        flat_rgb = stacked_rgb.reshape(-1, 3, h, w)
        _encode_h264_mp4(flat_rgb, shard_dir / "rgb.mp4", fps=fps, crf=crf, preset=preset, gop_size=v * t)

    labels = _stack_shard_labels(buffer)
    tmp_npz = shard_dir / "labels.tmp.npz"
    np.savez_compressed(tmp_npz, **labels)
    os.replace(tmp_npz, shard_dir / "labels.npz")

    manifest_rows: list[dict[str, Any]] = []
    for i, item in enumerate(buffer):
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
                "sample_key": str(item.get("sample_key", "")),
            }
        )
    return manifest_rows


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
) -> Path:
    """Decode windows via `reader` and write compact H.264 + NPZ shards + `manifest.parquet`."""
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    if isinstance(windows, pd.DataFrame):
        specs = [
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
        specs = list(windows)

    manifest_rows: list[dict[str, Any]] = []
    buffer: list[dict[str, Any]] = []
    shard_idx = 0

    def _flush() -> None:
        nonlocal shard_idx
        if not buffer:
            return
        rows = write_video_shard(
            buffer,
            out / f"shard_{shard_idx:05d}",
            fps=reader.target_fps,
            crf=crf,
            preset=preset,
        )
        manifest_rows.extend(rows)
        buffer.clear()
        shard_idx += 1

    for spec in specs:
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
        buffer.append(sample)
        if len(buffer) >= samples_per_shard:
            _flush()
    _flush()

    manifest_path = out / "manifest.parquet"
    pd.DataFrame(manifest_rows).to_parquet(manifest_path, index=False)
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


class ShardGroupedSampler(Sampler[int]):
    """Shuffles shard order and window order within a bounded ring of shards to prevent disk thrashing."""

    def __init__(self, manifest: pd.DataFrame, *, shuffle: bool = True, seed: int = 0, ring_shards: int = 2):
        self.manifest = manifest
        self.shuffle = shuffle
        self.seed = seed
        self.ring_shards = max(1, int(ring_shards))
        self.epoch = 0

        self._shard_groups: list[list[int]] = []
        for _, grp in manifest.groupby("shard_dir", sort=False):
            self._shard_groups.append(grp.index.tolist())

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.manifest)

    def __iter__(self) -> Iterator[int]:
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


class PackedShardDataset(Dataset):
    """Fast local Dataset backed by compact H.264 + NPZ shards with an LRU decoded-shard ring cache."""

    def __init__(self, shard_dir: str | Path, *, cache_shards: int = 2):
        self.shard_root = Path(shard_dir).resolve()
        self.manifest = pd.read_parquet(self.shard_root / "manifest.parquet").reset_index(drop=True)
        self.cache_shards = max(1, int(cache_shards))
        self._cache: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def __len__(self) -> int:
        return len(self.manifest)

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
            flat = _decode_all_mp4_rgb(sdir / "rgb.mp4")
            rgb = flat.reshape(n, v, t, 3, flat.shape[-2], flat.shape[-1])

        enemy_mask = None
        if "enemy_mask_bits" in labels:
            shape = tuple(int(x) for x in labels["enemy_mask_shape"])
            total = int(np.prod(shape))
            enemy_mask = np.unpackbits(labels["enemy_mask_bits"])[:total].reshape(shape)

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

        entry = self._load_shard(shard_name, v, t, has_rgb)
        labels = entry["labels"]

        out: dict[str, Any] = {
            "match_id": str(row["match_id"]),
            "round_idx": int(row["round_idx"]),
            "sample_key": str(row["sample_key"]),
            "valid_frames": torch.from_numpy(labels["valid_frames"][local_i].copy()),
            "ticks": torch.from_numpy(labels["ticks"][local_i].copy()),
            "pov_ids": torch.from_numpy(labels["pov_ids"][local_i].astype(np.int64)),
            "player_ids": torch.from_numpy(labels["player_ids"][local_i].astype(np.int64)),
        }
        if entry["rgb"] is not None:
            out["rgb"] = torch.from_numpy(entry["rgb"][local_i].copy())
        if entry["enemy_mask"] is not None:
            out["enemy_mask"] = torch.from_numpy(entry["enemy_mask"][local_i].copy())
        if "states" in labels:
            out["states"] = torch.from_numpy(labels["states"][local_i].astype(np.float32))
        if "cameras" in labels:
            out["cameras"] = torch.from_numpy(labels["cameras"][local_i].copy())
            out["camera_valid"] = torch.from_numpy(labels["camera_valid"][local_i].copy())

        actions = {
            k[len("actions__") :]: torch.from_numpy(labels[k][local_i].copy())
            for k in labels
            if k.startswith("actions__")
        }
        if actions:
            out["actions"] = actions

        visibility = {
            k[len("visibility__") :]: torch.from_numpy(
                labels[k][local_i].astype(np.float32) if k.endswith("boxes") else labels[k][local_i].copy()
            )
            for k in labels
            if k.startswith("visibility__")
        }
        if visibility:
            out["visibility"] = visibility

        return out
