"""Pack 256x144 @ 8 Hz CS2 windows into fp16 latent shards with pickle_protocol=4."""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import shutil
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import yaml

from cs2rl.data import CounterStrikeHub, CounterStrikeReader
from cs2rl.data.world_dataset import (
    MockImageVAE,
    extract_round_telemetry,
    mine_covisible_windows,
    save_world_latent_shard,
)

_PART_RE = re.compile(r"^\s*(\d+)\s*/\s*(\d+)\s*$")


def _atomic_write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return path


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        df.to_parquet(tmp, index=False)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return path


def _atomic_copy(src: Path, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp.{os.getpid()}")
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return dst


def _resolve_device(device_str: str, *, allow_mps: bool = False) -> torch.device:
    dev = torch.device(device_str)
    if dev.type == "mps" and not allow_mps:
        raise ValueError(
            "Apple MPS GPU is prohibited by default for Stage 3 latent packing; "
            "use 'cpu' or 'cuda', or pass --allow-mps explicitly."
        )
    return dev


def parse_part_spec(part: str) -> tuple[int, int]:
    """Parse 1-based `i/n` match partition spec."""
    m = _PART_RE.match(part)
    if not m:
        raise ValueError(f"Invalid --part format {part!r}; expected 'i/n' (e.g. '1/4')")
    part_idx = int(m.group(1))
    num_parts = int(m.group(2))
    if num_parts < 1 or part_idx < 1 or part_idx > num_parts:
        raise ValueError(
            f"Invalid --part bounds {part!r}; require 1 <= i <= n and n >= 1"
        )
    return part_idx, num_parts


def partition_match_ids(
    match_ids: Sequence[str],
    *,
    filter_match_ids: Sequence[str] | None = None,
    part: str | None = None,
) -> list[str]:
    """Deterministically filter and optionally partition sorted match IDs (`1..n`)."""
    ordered = sorted(dict.fromkeys(str(m) for m in match_ids))
    if filter_match_ids is not None:
        wanted = set(str(m) for m in filter_match_ids)
        ordered = [m for m in ordered if m in wanted]
    if part is not None:
        part_idx, num_parts = parse_part_spec(part)
        ordered = [m for idx, m in enumerate(ordered) if (idx % num_parts) == (part_idx - 1)]
    return ordered


def stratify_windows_across_rounds(windows: pd.DataFrame, max_windows: int) -> pd.DataFrame:
    """Select up to `max_windows` round-robin across `(match_id, round_idx)` rounds."""
    limit = int(max_windows)
    if limit <= 0 or windows.empty or len(windows) <= limit:
        return windows.iloc[: max(0, limit)].reset_index(drop=True)

    sort_cols = [c for c in ("match_id", "round_idx", "start_tick", "sample_key") if c in windows.columns]
    ordered = windows.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    buckets: list[list[int]] = []
    for _, grp in ordered.groupby(["match_id", "round_idx"], sort=True):
        buckets.append(grp.index.tolist())

    selected: list[int] = []
    offset = 0
    while len(selected) < limit:
        progressed = False
        for bucket in buckets:
            if offset < len(bucket):
                selected.append(bucket[offset])
                progressed = True
                if len(selected) >= limit:
                    break
        if not progressed:
            break
        offset += 1

    return ordered.iloc[selected].reset_index(drop=True)


def build_vae(
    backend: str,
    model_id: str,
    device: torch.device,
    *,
    latent_channels: int = 4,
    scaling_factor: float = 0.13025,
) -> tuple[torch.nn.Module, float, torch.dtype]:
    """Instantiate a frozen 1x-temporal 8x-spatial 4-ch image VAE and return `(vae, scaling, dtype)`."""
    if backend == "mock":
        vae = MockImageVAE(
            in_channels=3,
            latent_channels=latent_channels,
            scaling_factor=scaling_factor,
        ).to(device)
        vae.eval()
        return vae, float(vae.scaling_factor), torch.float32

    if backend == "diffusers":
        try:
            from diffusers import AutoencoderKL
        except ImportError as exc:
            raise ImportError(
                "diffusers is required for backend='diffusers'. "
                "Install Colab runtime dependencies via: pip install -r scripts/requirements_colab.txt"
            ) from exc

        vae_dtype = torch.float16 if device.type == "cuda" else torch.float32
        vae = AutoencoderKL.from_pretrained(model_id, torch_dtype=vae_dtype).to(device)
        vae.requires_grad_(False)
        vae.eval()
        sf = float(getattr(vae.config, "scaling_factor", scaling_factor))
        return vae, sf, vae_dtype

    raise ValueError(f"Unsupported VAE backend: {backend!r} (expected 'diffusers' or 'mock')")


def _enumerate_single_pov_windows(
    hub: CounterStrikeHub,
    match_ids: list[str],
    *,
    split: str,
    src_window: int,
    src_stride: int,
    temporal_stride: int,
    source_fps: int,
    target_fps: int,
    covisible_only: bool,
    min_covisible_povs: int,
    min_covisible_frames: int,
    min_covisible_ratio: float | None,
    pack_mode: str = "window",
) -> pd.DataFrame:
    clips = hub.clips
    sub = clips[clips["match_id"].isin(match_ids)]
    if split is not None and "split" in sub.columns:
        sub = sub[sub["split"] == split]

    covis_by_round: dict[tuple[str, int], list[tuple[int, bool, int, int, int]]] | None = None
    if covisible_only:
        round_covis = mine_covisible_windows(
            hub,
            match_ids=match_ids,
            split=split,
            window_frames=src_window,
            stride_frames=src_stride,
            source_fps=source_fps,
            target_fps=target_fps,
            min_covisible_povs=min_covisible_povs,
            min_covisible_frames=min_covisible_frames,
            min_covisible_ratio=min_covisible_ratio,
            include_non_covisible=False,
        )
        covis_by_round = {}
        for r in round_covis.itertuples(index=False):
            covis_by_round.setdefault((str(r.match_id), int(r.round_idx)), []).append(
                (
                    int(r.start_tick),
                    bool(r.is_covisible),
                    int(r.covisible_frames),
                    int(r.max_covisible_povs),
                    int(r.covisible_pov_mask),
                )
            )

    rows: list[dict[str, Any]] = []
    for row in sub.itertuples(index=False):
        n_frames = int(row.num_frames)
        tick_stride = int(row.frame_tick_stride)
        f0 = int(row.frame0_tick)
        m_id = str(row.match_id)
        r_idx = int(row.round_idx)

        if pack_mode == "clip":
            eff_len = (n_frames // temporal_stride) * temporal_stride
            if eff_len < temporal_stride:
                continue
            starts = [(0, eff_len)]
        else:
            if n_frames < src_window:
                continue
            starts = [(sf, src_window) for sf in range(0, n_frames - src_window + 1, src_stride)]

        for sf, w_len in starts:
            st = f0 + sf * tick_stride
            win_ticks = w_len * tick_stride
            is_cov, c_steps, max_p, c_mask = (False, 0, 0, 0)
            if covis_by_round is not None:
                cands = covis_by_round.get((m_id, r_idx), ())
                match_cand = next(
                    (c for c in cands if c[0] == st),
                    next((c for c in cands if c[0] < st + win_ticks and st < c[0] + win_ticks), None),
                )
                if match_cand is None:
                    continue
                _, is_cov, c_steps, max_p, c_mask = match_cand
            rows.append(
                {
                    "match_id": m_id,
                    "map": str(row.map),
                    "split": str(getattr(row, "split", split)),
                    "round_idx": r_idx,
                    "sample_key": str(row.sample_key),
                    "start_frame": int(sf),
                    "start_tick": int(st),
                    "num_frames": int(w_len),
                    "is_covisible": bool(is_cov),
                    "covisible_frames": int(c_steps),
                    "max_covisible_povs": int(max_p),
                    "covisible_pov_mask": int(c_mask),
                }
            )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def _enumerate_multi_pov_clips(
    hub: CounterStrikeHub,
    match_ids: list[str],
    *,
    split: str,
    temporal_stride: int,
    source_fps: int,
    target_fps: int,
    min_covisible_povs: int,
    min_covisible_frames: int,
    min_covisible_ratio: float | None,
    selected_view_slots: Sequence[int] | None,
    covisible_only: bool,
) -> pd.DataFrame:
    clips = hub.clips
    sub = clips[clips["match_id"].isin(match_ids)]
    if split is not None and "split" in sub.columns:
        sub = sub[sub["split"] == split]

    rows: list[dict[str, Any]] = []
    for m_id in match_ids:
        m_sub = sub[sub["match_id"] == m_id]
        for r_idx, grp in m_sub.groupby("round_idx", sort=True):
            if len(grp) != 10:
                continue
            round_start_tick = int(grp["frame0_tick"].min())
            tick_stride = int(grp["frame_tick_stride"].iloc[0])
            round_end_tick = int((grp["frame0_tick"] + grp["num_frames"] * grp["frame_tick_stride"]).max())
            total_frames = ((round_end_tick - round_start_tick) // tick_stride // temporal_stride) * temporal_stride
            if total_frames < temporal_stride:
                continue
            r_df = mine_covisible_windows(
                hub,
                match_ids=[m_id],
                split=split,
                window_frames=total_frames,
                stride_frames=total_frames,
                source_fps=source_fps,
                target_fps=target_fps,
                min_covisible_povs=min_covisible_povs,
                min_covisible_frames=min_covisible_frames,
                min_covisible_ratio=min_covisible_ratio,
                selected_view_slots=selected_view_slots,
                include_non_covisible=not covisible_only,
                clips_df=grp,
            )
            if not r_df.empty:
                rows.append(r_df.iloc[[0]])
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    out["sample_key"] = ""
    return out


def _encode_rgb_window(
    rgb_np: np.ndarray,
    vae: torch.nn.Module,
    *,
    scaling_factor: float,
    vae_dtype: torch.dtype,
    device: torch.device,
    encode_batch_size: int,
    latent_channels: int,
    latent_height: int,
    latent_width: int,
) -> torch.Tensor:
    v, t, c, h, w = rgb_np.shape
    if c != 3:
        raise ValueError(f"Expected 3 RGB channels, got {c}")
    rgb_t = torch.from_numpy(np.ascontiguousarray(rgb_np)).reshape(v * t, c, h, w)
    rgb_norm = rgb_t.to(dtype=vae_dtype) / 127.5 - 1.0

    chunks: list[torch.Tensor] = []
    batch_sz = max(1, int(encode_batch_size))
    with torch.inference_mode():
        for start in range(0, rgb_norm.shape[0], batch_sz):
            batch = rgb_norm[start : start + batch_sz].to(device=device)
            enc = vae.encode(batch).latent_dist.mean * scaling_factor
            chunks.append(enc.to(device="cpu", dtype=torch.float16))

    latents = torch.cat(chunks, dim=0).reshape(v, t, latent_channels, latent_height, latent_width)
    if not torch.isfinite(latents).all():
        raise FloatingPointError("Non-finite values produced during VAE encoding")
    return latents


def _is_match_complete(match_dir: Path) -> bool:
    complete_marker = match_dir / "_COMPLETE"
    manifest_pq = match_dir / "manifest.parquet"
    manifest_js = match_dir / "manifest.json"
    if not (complete_marker.exists() and manifest_pq.exists() and manifest_js.exists()):
        return False
    try:
        df = pd.read_parquet(manifest_pq)
    except Exception:
        return False
    if df.empty or "shard_file" not in df.columns:
        return False
    for sf in df["shard_file"].astype(str).unique():
        if not (match_dir / sf).exists():
            return False
    return True


def _rebuild_root_manifest(
    out_path: Path,
    *,
    eff_release: str,
    split: str,
    maps: list[str] | None,
    multi_pov: bool,
    covisible_only: bool,
    include_depth_masks: bool,
    eff_model_id: str,
    eff_backend: str,
    scaling_factor: float,
    lat_c: int,
    lat_h: int,
    lat_w: int,
    width: int,
    height: int,
    target_fps: int,
    eff_win_8hz: int,
    eff_stride_8hz: int,
    eff_shard_size: int,
    pack_mode: str,
) -> tuple[Path, Path, pd.DataFrame, dict[str, Any]]:
    frames_packed_total = 0
    elapsed_total = 0.0
    total_bytes = 0
    num_shards = 0
    parts_df: list[pd.DataFrame] = []

    for m_dir in sorted(out_path.glob("match=*")):
        if not m_dir.is_dir() or not _is_match_complete(m_dir):
            continue
        m_id = m_dir.name.removeprefix("match=")
        df = pd.read_parquet(m_dir / "manifest.parquet")
        prefix = f"match={m_id}/"
        df["shard_file"] = df["shard_file"].astype(str).map(
            lambda s, p=prefix: s if s.startswith(p) else f"{p}{s}"
        )
        df["shard_dir"] = df["shard_file"]
        parts_df.append(df)

        meta = json.loads((m_dir / "manifest.json").read_text(encoding="utf-8"))
        frames_packed_total += int(meta.get("frames_packed", 0))
        elapsed_total += float(meta.get("elapsed_sec", 0.0))
        total_bytes += int(meta.get("total_bytes", 0))
        num_shards += int(meta.get("num_shards", 0))

    manifest_df = pd.concat(parts_df, ignore_index=True) if parts_df else pd.DataFrame()
    manifest_parquet = out_path / "manifest.parquet"
    _atomic_write_parquet(manifest_df, manifest_parquet)

    overall_fps = float(frames_packed_total / elapsed_total) if elapsed_total > 0.0 else 0.0
    summary = {
        "release": eff_release,
        "split": split,
        "maps": list(maps) if maps else [],
        "multi_pov": bool(multi_pov),
        "covisible_only": bool(covisible_only),
        "include_depth_masks": bool(include_depth_masks),
        "pack_mode": pack_mode,
        "vae_model_id": eff_model_id if eff_backend != "mock" else "mock",
        "vae_backend": eff_backend,
        "scaling_factor": scaling_factor,
        "latent_shape": [lat_c, lat_h, lat_w],
        "width": width,
        "height": height,
        "target_fps": target_fps,
        "window_frames": eff_win_8hz,
        "stride_frames": eff_stride_8hz,
        "shard_size": eff_shard_size,
        "num_matches": len(parts_df),
        "num_shards": num_shards,
        "num_windows": int(len(manifest_df)),
        "covisible_windows": int(manifest_df["is_covisible"].sum()) if not manifest_df.empty else 0,
        "total_valid_frames": int(manifest_df["valid_frame_count"].sum()) if not manifest_df.empty else 0,
        "frames_packed": frames_packed_total,
        "elapsed_sec": elapsed_total,
        "frames_per_sec": overall_fps,
        "total_bytes": total_bytes,
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    manifest_json = out_path / "manifest.json"
    _atomic_write_text(manifest_json, json.dumps(summary, indent=2) + "\n")
    return manifest_parquet, manifest_json, manifest_df, summary


def pack_latents(
    cfg: dict[str, Any],
    *,
    out_dir: str | Path,
    release: str | None = None,
    split: str = "train",
    maps: list[str] | None = None,
    match_ids: list[str] | None = None,
    part: str | None = None,
    max_windows: int | None = None,
    device_str: str = "cpu",
    allow_mps: bool = False,
    multi_pov: bool = False,
    max_views: int = 10,
    covisible_only: bool = False,
    include_depth_masks: bool = False,
    vae_backend: str | None = None,
    vae_model_id: str | None = None,
    mirror_dir: str | Path | None = None,
    cache_dir: str | None = None,
    shard_size: int | None = None,
    window_frames: int | None = None,
    eval_window_frames: int | None = None,
    stride_frames: int | None = None,
    pack_mode: str | None = None,
    hub: CounterStrikeHub | None = None,
    reader: CounterStrikeReader | None = None,
    windows_df: pd.DataFrame | None = None,
) -> Path:
    """Pack CS2 windows into `fp16` native `torch.Tensor` shards (`pickle_protocol=4`)."""
    data_cfg = cfg["data"]
    vae_cfg = cfg["vae"]
    model_cfg = cfg.get("model", {})

    eff_release = release or str(data_cfg["release"])
    eff_cache_dir = cache_dir or str(data_cfg.get("cache_dir", ".cache/cs2"))
    eff_shard_size = int(shard_size if shard_size is not None else data_cfg.get("samples_per_shard", 32))
    eff_pack_mode = str(pack_mode or data_cfg.get("pack_mode", "window"))
    if eff_pack_mode not in ("window", "clip"):
        raise ValueError(f"Unsupported pack_mode {eff_pack_mode!r}; expected 'window' or 'clip'")

    if eval_window_frames is not None:
        eff_win_8hz = int(eval_window_frames)
        eff_stride_8hz = int(stride_frames) if stride_frames is not None else eff_win_8hz
    else:
        eff_win_8hz = int(window_frames if window_frames is not None else data_cfg.get("window_frames", 32))
        eff_stride_8hz = int(stride_frames if stride_frames is not None else data_cfg.get("stride_frames", eff_win_8hz))

    eff_backend = vae_backend or str(vae_cfg.get("backend", "diffusers"))
    eff_model_id = vae_model_id or str(vae_cfg.get("model_id", "madebyollin/sdxl-vae-fp16-fix"))
    min_covis_povs = int(data_cfg.get("covisible_min_views", 2))
    min_covis_frames = int(data_cfg.get("min_covisible_frames", 4))
    min_covis_ratio_raw = data_cfg.get("min_covisible_ratio", None)
    min_covis_ratio = float(min_covis_ratio_raw) if min_covis_ratio_raw is not None else None

    source_fps = int(data_cfg.get("source_fps", 32))
    target_fps = int(data_cfg.get("target_fps", 8))
    if source_fps % target_fps != 0:
        raise ValueError(f"target_fps ({target_fps}) must divide source_fps ({source_fps})")
    temporal_stride = source_fps // target_fps
    src_window = eff_win_8hz * temporal_stride
    src_stride = eff_stride_8hz * temporal_stride

    width = int(data_cfg.get("width", 256))
    height = int(data_cfg.get("height", 144))
    plucker_h = int(data_cfg.get("plucker_height", 18))
    plucker_w = int(data_cfg.get("plucker_width", 32))
    lat_c = int(vae_cfg.get("latent_channels", 4))
    lat_h = int(vae_cfg.get("latent_height", 18))
    lat_w = int(vae_cfg.get("latent_width", 32))
    num_weapons = int(model_cfg.get("num_weapons", 44))
    encode_batch_size = int(vae_cfg.get("encode_batch_size", 64))

    device = _resolve_device(device_str, allow_mps=allow_mps)
    vae, scaling_factor, vae_dtype = build_vae(
        eff_backend,
        eff_model_id,
        device,
        latent_channels=lat_c,
        scaling_factor=float(vae_cfg.get("scaling_factor", 0.13025)),
    )

    if hub is None:
        hub = CounterStrikeHub(
            repo_id=str(data_cfg.get("repo_id", "ArnieRamesh/CounterStrike-Dataset")),
            release=eff_release,
            cache_dir=eff_cache_dir,
            max_shard_cache_gb=float(data_cfg.get("max_shard_cache_gb", 24.0)),
        )
    if reader is None:
        reader = CounterStrikeReader(
            hub,
            width=width,
            height=height,
            target_fps=target_fps,
            mask_dead_frames=bool(data_cfg.get("mask_dead_frames", True)),
            filter_occluded_boxes=bool(data_cfg.get("filter_occluded_boxes", True)),
            plucker_height=plucker_h,
            plucker_width=plucker_w,
        )

    selected_view_slots = list(range(int(max_views))) if (multi_pov and int(max_views) < 10) else None

    if windows_df is None:
        if maps:
            candidate_matches: list[str] = []
            for m in maps:
                candidate_matches.extend(hub.split_match_ids(split=split, map_name=m))
        else:
            candidate_matches = hub.split_match_ids(split=split)

        selected_matches = partition_match_ids(
            candidate_matches,
            filter_match_ids=match_ids,
            part=part,
        )
        if not selected_matches:
            raise RuntimeError("No matches remain after release/split/maps/--match-ids/--part filtering.")

        if multi_pov:
            if eff_pack_mode == "clip":
                windows = _enumerate_multi_pov_clips(
                    hub,
                    selected_matches,
                    split=split,
                    temporal_stride=temporal_stride,
                    source_fps=source_fps,
                    target_fps=target_fps,
                    min_covisible_povs=min_covis_povs,
                    min_covisible_frames=min_covis_frames,
                    min_covisible_ratio=min_covis_ratio,
                    selected_view_slots=selected_view_slots,
                    covisible_only=covisible_only,
                )
            else:
                windows = mine_covisible_windows(
                    hub,
                    match_ids=selected_matches,
                    split=split,
                    window_frames=src_window,
                    stride_frames=src_stride,
                    source_fps=source_fps,
                    target_fps=target_fps,
                    min_covisible_povs=min_covis_povs,
                    min_covisible_frames=min_covis_frames,
                    min_covisible_ratio=min_covis_ratio,
                    selected_view_slots=selected_view_slots,
                    include_non_covisible=not covisible_only,
                )
                if "sample_key" not in windows.columns:
                    windows["sample_key"] = ""
        else:
            windows = _enumerate_single_pov_windows(
                hub,
                selected_matches,
                split=split,
                src_window=src_window,
                src_stride=src_stride,
                temporal_stride=temporal_stride,
                source_fps=source_fps,
                target_fps=target_fps,
                covisible_only=covisible_only,
                min_covisible_povs=min_covis_povs,
                min_covisible_frames=min_covis_frames,
                min_covisible_ratio=min_covis_ratio,
                pack_mode=eff_pack_mode,
            )
    else:
        windows = windows_df.copy()
        if "sample_key" not in windows.columns:
            windows["sample_key"] = ""
        if match_ids is not None or part is not None:
            selected_matches = partition_match_ids(
                windows["match_id"].astype(str).tolist(),
                filter_match_ids=match_ids,
                part=part,
            )
            windows = windows[windows["match_id"].astype(str).isin(set(selected_matches))].reset_index(drop=True)

    if windows.empty:
        raise RuntimeError("No windows found matching release/split/maps/covisible criteria.")

    sort_cols = [c for c in ("match_id", "round_idx", "start_tick", "sample_key") if c in windows.columns]
    if sort_cols:
        windows = windows.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
    if max_windows is not None:
        windows = stratify_windows_across_rounds(windows, int(max_windows))

    out_path = Path(out_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    mirror_path = Path(mirror_dir).resolve() if mirror_dir is not None else None
    if mirror_path is not None:
        mirror_path.mkdir(parents=True, exist_ok=True)

    shards_df = hub.shards
    match_has_depth: dict[str, bool] = {}
    match_has_masks: dict[str, bool] = {}
    for m_id in windows["match_id"].astype(str).unique():
        m_shards = shards_df[shards_df["match_id"] == m_id]
        match_has_depth[m_id] = bool(not m_shards.empty and m_shards["depth_file"].notna().all())
        match_has_masks[m_id] = bool(not m_shards.empty and m_shards["masks_file"].notna().all())

    telemetry_cache: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}

    for m_id, m_windows in windows.groupby("match_id", sort=True):
        m_id = str(m_id)
        match_dir = out_path / f"match={m_id}"
        mirror_match_dir = (mirror_path / f"match={m_id}") if mirror_path is not None else None

        if _is_match_complete(match_dir):
            print(f"[pack_latents] match={m_id} already complete; skipping")
            continue

        match_dir.mkdir(parents=True, exist_ok=True)
        for stale in match_dir.glob("shard_*.pt"):
            stale.unlink(missing_ok=True)
        match_t0 = time.perf_counter()
        match_rows: list[dict[str, Any]] = []
        tensor_buffer: list[dict[str, torch.Tensor]] = []
        meta_buffer: list[dict[str, Any]] = []
        buf_has_depth: bool | None = None
        buf_has_mask: bool | None = None
        buf_num_frames: int | None = None
        shard_idx = 0
        match_bytes = 0
        match_frames_packed = 0

        def _flush_match_buffer() -> None:
            nonlocal shard_idx, match_bytes, buf_has_depth, buf_has_mask, buf_num_frames
            if not tensor_buffer:
                return
            shard_name = f"shard_{shard_idx:05d}.pt"
            shard_file_path = match_dir / shard_name
            keys = list(tensor_buffer[0].keys())
            payload = {k: torch.stack([item[k] for item in tensor_buffer], dim=0) for k in keys}
            saved_path = save_world_latent_shard(payload, shard_file_path)
            match_bytes += int(saved_path.stat().st_size)

            if mirror_match_dir is not None:
                _atomic_copy(saved_path, mirror_match_dir / shard_name)

            for local_i, meta in enumerate(meta_buffer):
                match_rows.append(
                    {
                        "shard_file": shard_name,
                        "shard_dir": shard_name,
                        "index_in_shard": local_i,
                        **meta,
                    }
                )

            tensor_buffer.clear()
            meta_buffer.clear()
            buf_has_depth = None
            buf_has_mask = None
            buf_num_frames = None
            shard_idx += 1

        try:
            for row in m_windows.itertuples(index=False):
                r_idx = int(row.round_idx)
                s_key = str(getattr(row, "sample_key", "") or "")
                n_src_frames = int(getattr(row, "num_frames", src_window))

                has_depth = bool(include_depth_masks and match_has_depth.get(m_id, False))
                has_mask = bool(include_depth_masks and match_has_masks.get(m_id, False))
                expected_t_out = n_src_frames // temporal_stride

                if tensor_buffer and (
                    has_depth != buf_has_depth
                    or has_mask != buf_has_mask
                    or expected_t_out != buf_num_frames
                ):
                    _flush_match_buffer()

                mods: list[str] = ["rgb", "actions", "states", "cameras"]
                if has_mask:
                    mods.append("enemy_mask")
                if has_depth:
                    mods.append("depth")

                if multi_pov:
                    sample = reader.read_round_window(
                        m_id,
                        r_idx,
                        start_tick=int(row.start_tick),
                        num_frames=n_src_frames,
                        modalities=tuple(mods),
                        max_views=int(max_views),
                    )
                else:
                    sample = reader.read_clip_window(
                        s_key,
                        start_frame=int(getattr(row, "start_frame", 0)),
                        num_frames=n_src_frames,
                        modalities=tuple(mods),
                    )

                if m_id not in telemetry_cache:
                    states_p = hub.download_table(m_id, "states")
                    events_p = hub.download_table(m_id, "events")
                    telemetry_cache[m_id] = (
                        pq.read_table(states_p).to_pandas(),
                        pq.read_table(events_p).to_pandas(),
                    )
                states_df, events_df = telemetry_cache[m_id]
                telemetry = extract_round_telemetry(states_df, events_df, r_idx, sample["ticks"])

                latents = _encode_rgb_window(
                    sample["rgb"],
                    vae,
                    scaling_factor=scaling_factor,
                    vae_dtype=vae_dtype,
                    device=device,
                    encode_batch_size=encode_batch_size,
                    latent_channels=lat_c,
                    latent_height=lat_h,
                    latent_width=lat_w,
                )

                actions = sample["actions"]
                weapon_cls = torch.as_tensor(actions["weapon_class"], dtype=torch.int64).clamp(
                    0, num_weapons - 1
                )
                buttons_u8 = (torch.as_tensor(actions["buttons"]) > 0.5).to(dtype=torch.uint8).clone()
                states_t = torch.as_tensor(sample["states"], dtype=torch.float32)
                cameras_t = torch.as_tensor(sample["cameras"], dtype=torch.float32)
                valid_t = torch.as_tensor(sample["valid_frames"], dtype=torch.bool)
                cam_valid_t = torch.as_tensor(sample["camera_valid"], dtype=torch.bool)

                # Plucker rays are intentionally omitted from saved shards (computed on the fly in Dataset).
                item_tensors: dict[str, torch.Tensor] = {
                    "latents": latents,
                    "delta_pitch": torch.as_tensor(actions["delta_pitch"], dtype=torch.float32).clone(),
                    "delta_yaw": torch.as_tensor(actions["delta_yaw"], dtype=torch.float32).clone(),
                    "buttons": buttons_u8,
                    "weapon_select": weapon_cls.clone(),
                    "is_scoped": (states_t[..., 12] > 0.5).to(dtype=torch.bool),
                    "fx": cameras_t[..., 1, 0, 0].to(dtype=torch.float32).clone(),
                    "view_matrix": cameras_t[..., 0, :, :].to(dtype=torch.float32).clone(),
                    "projection": cameras_t[..., 1, :, :].to(dtype=torch.float32).clone(),
                    "valid_frames": valid_t.clone(),
                    "camera_valid": cam_valid_t.clone(),
                    "ticks": torch.as_tensor(sample["ticks"], dtype=torch.int64).clone(),
                    "alive": torch.as_tensor(telemetry["alive"], dtype=torch.bool).clone(),
                    "player_positions": torch.as_tensor(telemetry["player_positions"], dtype=torch.float32).clone(),
                    "player_hp": torch.as_tensor(telemetry["player_hp"], dtype=torch.float32).clone(),
                    "bomb_planted": torch.as_tensor(telemetry["bomb_planted"], dtype=torch.bool).clone(),
                    "bomb_coords": torch.as_tensor(telemetry["bomb_coords"], dtype=torch.float32).clone(),
                }
                if has_depth and "depth" in sample:
                    item_tensors["depth"] = torch.as_tensor(sample["depth"], dtype=torch.float16).clone()
                if has_mask and "enemy_mask" in sample:
                    item_tensors["enemy_mask"] = torch.as_tensor(sample["enemy_mask"], dtype=torch.uint8).clone()

                v_out, t_out = int(latents.shape[0]), int(latents.shape[1])
                match_frames_packed += v_out * t_out
                tensor_buffer.append(item_tensors)
                meta_buffer.append(
                    {
                        "release": eff_release,
                        "split": str(getattr(row, "split", split)),
                        "match_id": m_id,
                        "map": str(sample.get("map", getattr(row, "map", ""))),
                        "round_idx": r_idx,
                        "sample_key": s_key,
                        "start_tick": int(getattr(row, "start_tick", int(sample["ticks"][0]))),
                        "num_views": v_out,
                        "num_frames": t_out,
                        "latent_channels": lat_c,
                        "latent_height": lat_h,
                        "latent_width": lat_w,
                        "valid_frame_count": int(valid_t.sum().item()),
                        "is_covisible": bool(getattr(row, "is_covisible", False)),
                        "covisible_steps": int(getattr(row, "covisible_frames", 0)),
                        "max_covisible_povs": int(getattr(row, "max_covisible_povs", 0)),
                        "covisible_pov_mask": int(getattr(row, "covisible_pov_mask", 0)),
                        "has_depth": "depth" in item_tensors,
                        "has_enemy_mask": "enemy_mask" in item_tensors,
                    }
                )
                buf_has_depth = "depth" in item_tensors
                buf_has_mask = "enemy_mask" in item_tensors
                buf_num_frames = t_out

                if len(tensor_buffer) >= eff_shard_size:
                    _flush_match_buffer()

            _flush_match_buffer()

            match_elapsed = max(time.perf_counter() - match_t0, 1e-9)
            match_fps = float(match_frames_packed / match_elapsed)
            print(
                f"[pack_latents] match={m_id} windows={len(match_rows)} "
                f"frames={match_frames_packed} elapsed={match_elapsed:.2f}s "
                f"throughput={match_fps:.1f} frames/s"
            )

            match_df = pd.DataFrame(match_rows)
            match_pq = _atomic_write_parquet(match_df, match_dir / "manifest.parquet")
            match_summary = {
                "match_id": m_id,
                "release": eff_release,
                "split": split,
                "num_shards": shard_idx,
                "num_windows": int(len(match_df)),
                "frames_packed": match_frames_packed,
                "elapsed_sec": match_elapsed,
                "frames_per_sec": match_fps,
                "total_bytes": match_bytes,
                "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            match_js = _atomic_write_text(
                match_dir / "manifest.json",
                json.dumps(match_summary, indent=2) + "\n",
            )
            complete_marker = _atomic_write_text(
                match_dir / "_COMPLETE",
                json.dumps({"match_id": m_id, "completed_utc": match_summary["created_utc"]}) + "\n",
            )

            if mirror_match_dir is not None:
                _atomic_copy(match_pq, mirror_match_dir / "manifest.parquet")
                _atomic_copy(match_js, mirror_match_dir / "manifest.json")
                _atomic_copy(complete_marker, mirror_match_dir / "_COMPLETE")
        finally:
            telemetry_cache.pop(m_id, None)
            gc.collect()

    manifest_parquet, manifest_json, _, summary = _rebuild_root_manifest(
        out_path,
        eff_release=eff_release,
        split=split,
        maps=maps,
        multi_pov=multi_pov,
        covisible_only=covisible_only,
        include_depth_masks=include_depth_masks,
        eff_model_id=eff_model_id,
        eff_backend=eff_backend,
        scaling_factor=scaling_factor,
        lat_c=lat_c,
        lat_h=lat_h,
        lat_w=lat_w,
        width=width,
        height=height,
        target_fps=target_fps,
        eff_win_8hz=eff_win_8hz,
        eff_stride_8hz=eff_stride_8hz,
        eff_shard_size=eff_shard_size,
        pack_mode=eff_pack_mode,
    )
    print(
        f"[pack_latents] total windows={summary['num_windows']} "
        f"frames={summary['frames_packed']} throughput={summary['frames_per_sec']:.1f} frames/s"
    )

    if mirror_path is not None:
        _atomic_copy(manifest_parquet, mirror_path / "manifest.parquet")
        _atomic_copy(manifest_json, mirror_path / "manifest.json")

    return manifest_parquet


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pack 256x144 @ 8 Hz CS2 windows into Stage 3 fp16 latent shards."
    )
    parser.add_argument("--config", default="configs/world_model.yaml")
    parser.add_argument("--release", default=None, choices=("recon", "1k"))
    parser.add_argument("--split", default="train", choices=("train", "val", "test"))
    parser.add_argument("--maps", nargs="+", default=None)
    parser.add_argument("--match-ids", nargs="+", default=None)
    parser.add_argument("--part", default=None, help="1-based match partition i/n, e.g. '1/4'")
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--allow-mps", action="store_true")
    parser.add_argument("--multi-pov", action="store_true")
    parser.add_argument("--max-views", type=int, default=10)
    parser.add_argument("--covisible-only", action="store_true")
    parser.add_argument("--include-depth-masks", action="store_true")
    parser.add_argument("--vae-backend", default=None, choices=("diffusers", "mock"))
    parser.add_argument("--vae-model-id", default=None)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--mirror-dir", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--shard-size", type=int, default=None)
    parser.add_argument("--window-frames", type=int, default=None)
    parser.add_argument("--eval-window-frames", type=int, default=None)
    parser.add_argument("--stride-frames", type=int, default=None)
    parser.add_argument("--pack-mode", default=None, choices=("window", "clip"))
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    with open(args.config, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    manifest_path = pack_latents(
        cfg,
        out_dir=args.out_dir,
        release=args.release,
        split=args.split,
        maps=args.maps,
        match_ids=args.match_ids,
        part=args.part,
        max_windows=args.max_windows,
        device_str=args.device,
        allow_mps=args.allow_mps,
        multi_pov=args.multi_pov,
        max_views=args.max_views,
        covisible_only=args.covisible_only,
        include_depth_masks=args.include_depth_masks,
        vae_backend=args.vae_backend,
        vae_model_id=args.vae_model_id,
        mirror_dir=args.mirror_dir,
        cache_dir=args.cache_dir,
        shard_size=args.shard_size,
        window_frames=args.window_frames,
        eval_window_frames=args.eval_window_frames,
        stride_frames=args.stride_frames,
        pack_mode=args.pack_mode,
    )
    print(f"Packed Stage 3 latent shards -> {manifest_path}")


if __name__ == "__main__":
    main()
