"""Tests for H.264/NPZ compact packing, latent shard I/O, ShardGroupedSampler, and MPS helpers."""

import numpy as np
import pandas as pd
import torch

from cs2rl.data.pack import (
    PackedShardDataset,
    ShardGroupedSampler,
    load_latent_shard,
    save_latent_shard,
    write_video_shard,
)
from cs2rl.train.device import configure_mps_watermarks, device_memory_mb, sdpa_dropout


def _fake_window(idx: int, *, h: int = 144, w: int = 256, t: int = 8) -> dict:
    rng = np.random.default_rng(idx)
    # Smooth gradient + small noise compresses realistically with H.264.
    base = np.linspace(20, 220, w, dtype=np.uint8)[None, None, None, None, :]
    rgb = np.broadcast_to(base, (1, t, 3, h, w)).copy()
    rgb[:, :, 0, 40:50, 100:110] = 200
    enemy_mask = np.zeros((1, t, h, w), dtype=np.uint8)
    enemy_mask[0, :, 40:50, 100:110] = 1
    return {
        "match_id": "deadbeef00",
        "round_idx": 1,
        "sample_key": f"match_deadbeef00__r001_p{idx:02d}",
        "valid_frames": np.ones((1, t), dtype=bool),
        "ticks": np.arange(t, dtype=np.int64) * 4,
        "pov_ids": np.array([idx], dtype=np.int64),
        "player_ids": np.array([idx], dtype=np.int64),
        "rgb": rgb,
        "enemy_mask": enemy_mask,
        "actions": {
            "delta_pitch": rng.normal(size=(1, t)).astype(np.float32),
            "delta_yaw": rng.normal(size=(1, t)).astype(np.float32),
            "buttons": np.zeros((1, t, 12), dtype=np.float32),
            "pitch_bin": np.full((1, t), 32, dtype=np.int64),
            "yaw_bin": np.full((1, t), 32, dtype=np.int64),
            "weapon_class": np.zeros((1, t), dtype=np.int64),
        },
        "cameras": np.broadcast_to(np.eye(4, dtype=np.float32), (1, t, 2, 4, 4)).copy(),
        "camera_valid": np.ones((1, t), dtype=bool),
    }


def test_h264_npz_shard_roundtrip_and_compact_size(tmp_path):
    rows = []
    for s in range(2):
        buf = [_fake_window(s * 3 + i) for i in range(3)]
        rows.extend(write_video_shard(buf, tmp_path / f"shard_{s:05d}", fps=16, crf=24))
    pd.DataFrame(rows).to_parquet(tmp_path / "manifest.parquet", index=False)

    # Raw RGB for 3 windows of 8 frames @ 256x144 is 2.65 MB; H.264 + NPZ should be < 200 KB.
    s0_bytes = (tmp_path / "shard_00000" / "rgb.mp4").stat().st_size + (
        tmp_path / "shard_00000" / "labels.npz"
    ).stat().st_size
    assert s0_bytes < 200_000

    ds = PackedShardDataset(tmp_path, cache_shards=2)
    assert len(ds) == 6
    sampler = ShardGroupedSampler(ds.manifest, shuffle=True, seed=42, ring_shards=1)
    idxs = list(sampler)
    assert sorted(idxs) == list(range(6))

    item = ds[idxs[0]]
    assert tuple(item["rgb"].shape) == (1, 8, 3, 144, 256)
    assert tuple(item["enemy_mask"].shape) == (1, 8, 144, 256)
    assert int(item["enemy_mask"].sum().item()) == 8 * 10 * 10
    assert tuple(item["cameras"].shape) == (1, 8, 2, 4, 4)


def test_latent_shard_save_and_load_protocol4(tmp_path):
    payload = {
        "latents": torch.randn(4, 2, 8, 4, 18, 32, dtype=torch.float16),
        "valid_frames": torch.ones(4, 2, 8, dtype=torch.bool),
    }
    p = save_latent_shard(payload, tmp_path / "latent_00000.pt")
    # Uncompressed fp16 payload is ~295 KB; no latin-1 byte doubling.
    assert p.stat().st_size < 400_000
    loaded = load_latent_shard(p)
    torch.testing.assert_close(loaded["latents"], payload["latents"])


def test_mps_watermark_and_sdpa_dropout_helpers(monkeypatch):
    monkeypatch.delenv("PYTORCH_MPS_HIGH_WATERMARK_RATIO", raising=False)
    monkeypatch.delenv("PYTORCH_MPS_LOW_WATERMARK_RATIO", raising=False)
    hi, lo = configure_mps_watermarks(high=0.25, low=0.15)
    assert float(hi) == 0.25 and float(lo) == 0.15
    assert sdpa_dropout("mps", 0.1) == 0.0
    assert sdpa_dropout("cpu", 0.1) == 0.1
    assert device_memory_mb("cpu") == {"allocated_mb": 0.0, "driver_mb": 0.0}
