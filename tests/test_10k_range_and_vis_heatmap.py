"""Targeted tests for 10k per-clip HTTP range fetching and visibility-box aux heatmaps."""

from __future__ import annotations

import io
from pathlib import Path

import av
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from cs2rl.data.dataset import CounterStrikeReader, WindowSpec
from cs2rl.data.hub import CounterStrikeHub
from cs2rl.data.pack import PackedShardDataset, pack_windows_to_shards
from cs2rl.data.schema import ACTIONS_DTYPE, STATE_DTYPE
from cs2rl.models.action_space import ActionSpace
from cs2rl.models.policy import (
    VisualActionPolicy,
    VisualActionPolicyConfig,
    compute_policy_losses,
)


def _make_dummy_mp4(num_frames: int = 32, width: int = 160, height: int = 90, fps: int = 32) -> bytes:
    buf = io.BytesIO()
    with av.open(buf, mode="w", format="mp4") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        stream.options = {"preset": "ultrafast", "crf": "28"}
        for i in range(num_frames):
            arr = np.full((height, width, 3), (i * 7) % 255, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
    return buf.getvalue()


def _npy_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    return buf.getvalue()


def test_hub_fetch_mode_defaults(tmp_path: Path) -> None:
    hub_1k = CounterStrikeHub(release="1k", cache_dir=tmp_path / "c1")
    hub_10k = CounterStrikeHub(release="10k", cache_dir=tmp_path / "c2")
    hub_1k_range = CounterStrikeHub(release="1k", cache_dir=tmp_path / "c3", fetch_mode="range")
    hub_10k_shard = CounterStrikeHub(release="10k", cache_dir=tmp_path / "c4", fetch_mode="shard")

    assert hub_1k.use_range_fetch is False
    assert hub_10k.use_range_fetch is True
    assert hub_1k_range.use_range_fetch is True
    assert hub_10k_shard.use_range_fetch is False


def test_range_fetch_pack_and_lru_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache_dir = tmp_path / "cache"
    hub = CounterStrikeHub(release="10k", cache_dir=cache_dir, member_cache_mb=16.0)

    match_id = "m_dust2_01"
    sample_key = f"match_{match_id}__r000_p00"

    # Build synthetic in-memory member payloads.
    rgb_bytes = _make_dummy_mp4(num_frames=64, width=160, height=90, fps=32)
    actions = np.zeros(64, dtype=ACTIONS_DTYPE)
    actions["delta_yaw"] = 1.5
    actions["buttons"] = 1  # fire
    actions_bytes = _npy_bytes(actions)

    states = np.zeros(64, dtype=STATE_DTYPE)
    states["player_alive"] = 1
    states["health"] = 100
    states["active_weapon_id"] = 7  # AK-47
    states_bytes = _npy_bytes(states)

    # Concatenate into a virtual shard blob and write members.parquet.
    blob = rgb_bytes + actions_bytes + states_bytes
    members_rows = [
        (sample_key, "rgb.mp4", "shards/map=de_dust2/match=m_dust2_01/000000.tar", 0, len(rgb_bytes)),
        (sample_key, "actions.npy", "shards/map=de_dust2/match=m_dust2_01/000000.tar", len(rgb_bytes), len(actions_bytes)),
        (
            sample_key,
            "states.npy",
            "shards/map=de_dust2/match=m_dust2_01/000000.tar",
            len(rgb_bytes) + len(actions_bytes),
            len(states_bytes),
        ),
    ]
    members_rel = f"indexes/members/map=de_dust2/match={match_id}/members.parquet"
    members_path = cache_dir / members_rel
    members_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.Table.from_pydict(
            {
                "sample_key": [r[0] for r in members_rows],
                "member": [r[1] for r in members_rows],
                "shard_path": [r[2] for r in members_rows],
                "byte_offset": [r[3] for r in members_rows],
                "byte_length": [r[4] for r in members_rows],
            }
        ),
        members_path,
    )

    # Write a synthetic visibility.parquet with one unoccluded enemy in the center.
    vis_rel = f"annotations/map=de_dust2/match={match_id}/visibility.parquet"
    vis_path = cache_dir / vis_rel
    vis_path.parent.mkdir(parents=True, exist_ok=True)
    vis_rows = [
        {
            "round_idx": 0,
            "pov_idx": 0,
            "frame_idx": fi,
            "players": [
                {
                    "player_id": 5,
                    "relation": "enemy",
                    "visible": True,
                    "line_of_sight": True,
                    "smoke_possible": False,
                    "bbox": [580.0, 300.0, 700.0, 460.0],
                }
            ],
        }
        for fi in range(64)
    ]
    pq.write_table(pa.Table.from_pylist(vis_rows), vis_path)

    # Populate hub metadata directly (no network).
    hub._matches = pd.DataFrame([{"match_id": match_id, "map": "de_dust2", "split": "train"}])
    hub._clips = pd.DataFrame(
        [
            {
                "sample_key": sample_key,
                "match_id": match_id,
                "map": "de_dust2",
                "split": "train",
                "round_idx": 0,
                "pov_idx": 0,
                "player_id": 0,
                "team_side": "CT",
                "frame0_tick": 1000,
                "fps": 32,
                "frame_tick_stride": 2,
                "num_frames": 64,
            }
        ]
    )

    monkeypatch.setattr(hub, "download", lambda rel, **kw: cache_dir / rel)
    monkeypatch.setattr(
        hub,
        "find_shard_for_sample",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("find_shard_for_sample must not be called in range mode")),
    )

    http_calls: list[tuple[str, int, int]] = []

    def fake_http_range(shard_path: str, offset: int, length: int, **kw: object) -> bytes:
        http_calls.append((shard_path, offset, length))
        return blob[offset : offset + length]

    monkeypatch.setattr(hub, "_http_fetch_range", fake_http_range)

    reader = CounterStrikeReader(hub, width=448, height=252, target_fps=16)
    windows = [
        WindowSpec(match_id=match_id, round_idx=0, sample_key=sample_key, start_frame=0, num_frames=32),
        WindowSpec(match_id=match_id, round_idx=0, sample_key=sample_key, start_frame=32, num_frames=32),
    ]
    out_dir = tmp_path / "shards"
    manifest_path = pack_windows_to_shards(
        reader,
        windows,
        out_dir,
        modalities=("rgb", "actions", "visibility"),
        samples_per_shard=4,
        include_vitals=True,
        default_split="train",
    )

    # Each member (states.npy, rgb.mp4, actions.npy) should be fetched via HTTP range exactly ONCE
    # across both windows thanks to the per-clip LRU cache.
    assert len(http_calls) == 3

    ds = PackedShardDataset(out_dir)
    assert len(ds) == 2
    sample0 = ds[0]
    assert sample0["rgb"].shape == (1, 16, 3, 252, 448)
    assert "enemy_mask" not in sample0
    assert sample0["visibility"]["enemy_visible"].any()
    assert sample0["vitals"].shape == (1, 16, 9)
    assert sample0["vitals_valid"].all()

    ds_crop = PackedShardDataset(out_dir, crop_steps=8, crop_mode="center")
    c0 = ds_crop[0]
    assert c0["rgb"].shape == (1, 8, 3, 252, 448)
    assert c0["ticks"].shape == (8,)
    assert c0["actions"]["pitch_bin"].shape == (1, 8)
    assert c0["visibility"]["boxes"].shape == (1, 8, 10, 4)

    ds_h4 = PackedShardDataset(out_dir, crop_steps=8, crop_mode="center", aim_horizon_steps=4)
    h4_0 = ds_h4[0]
    assert h4_0["actions"]["delta_yaw"].shape == (1, 8)
    assert h4_0["actions"]["yaw_bin"].shape == (1, 8)
    # 1.5 deg per 32Hz frame = 3.0 deg per 16Hz step -> 4-step sum = 12.0 deg
    assert float(h4_0["actions"]["delta_yaw"][0, 0].item()) == pytest.approx(12.0, abs=1e-3)

    # Re-compression augmentation: off -> byte-identical frames; always on -> frames change, labels do not.
    rc_off = PackedShardDataset(out_dir, crop_steps=8, crop_mode="center", recompress_prob=0.0)[0]
    assert torch.equal(rc_off["rgb"], c0["rgb"])
    from cs2rl.data import pack as pack_mod

    calls: list[tuple[int, ...]] = []

    def spy(clip: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        calls.append(clip.shape)
        return (clip.astype(np.int16) + 1).clip(0, 255).astype(np.uint8)

    monkeypatch.setattr(pack_mod, "_recompress_clip", spy)
    rc_on = PackedShardDataset(out_dir, crop_steps=8, crop_mode="center", recompress_prob=1.0)[0]
    assert calls == [(8, 3, 252, 448)]
    assert rc_on["rgb"].shape == c0["rgb"].shape and rc_on["rgb"].dtype == torch.uint8
    assert not torch.equal(rc_on["rgb"], c0["rgb"])
    assert torch.equal(rc_on["actions"]["yaw_bin"], c0["actions"]["yaw_bin"])
    calls.clear()
    PackedShardDataset(out_dir, crop_steps=8, crop_mode="center", recompress_prob=0.0)[0]
    assert calls == []
    with pytest.raises(ValueError):
        PackedShardDataset(out_dir, recompress_prob=1.5)


def test_visibility_box_aux_heatmap_loss() -> None:
    cfg = VisualActionPolicyConfig(
        backbone="dinov2_s",
        pretrained=False,
        img_height=252,
        img_width=448,
        spatial_pool_h=18,
        spatial_pool_w=32,
        d_model=64,
        n_layers=1,
        n_heads=4,
        use_aux_heads=True,
        freeze_backbone=True,
    )
    policy = VisualActionPolicy(cfg)
    action_space = ActionSpace(cfg.action_space)

    B, T = 2, 4
    rgb = torch.randint(0, 255, (B, T, 3, 252, 448), dtype=torch.uint8)
    outputs = policy(rgb, return_aux=True)

    boxes = torch.zeros((B, T, 10, 4), dtype=torch.float32)
    box_valid = torch.zeros((B, T, 10), dtype=torch.bool)
    enemy_visible = torch.zeros((B, T, 10), dtype=torch.bool)
    is_enemy = torch.zeros((B, T, 10), dtype=torch.bool)
    # Place one visible enemy box at screen center.
    boxes[:, :, 0] = torch.tensor([0.45, 0.40, 0.55, 0.60])
    box_valid[:, :, 0] = True
    enemy_visible[:, :, 0] = True
    is_enemy[:, :, 0] = True

    batch = {
        "valid_frames": torch.ones((B, T), dtype=torch.bool),
        "actions": {
            "pitch_bin": torch.full((B, T), 32, dtype=torch.long),
            "yaw_bin": torch.full((B, T), 32, dtype=torch.long),
            "buttons": torch.zeros((B, T, 12), dtype=torch.float32),
            "weapon_class": torch.zeros((B, T), dtype=torch.long),
        },
        "visibility": {
            "boxes": boxes,
            "box_valid": box_valid,
            "enemy_visible": enemy_visible,
            "is_enemy": is_enemy,
            "annotated": torch.ones((B, T), dtype=torch.bool),
        },
    }
    losses = compute_policy_losses(outputs, batch, action_space, aux_weights={"enabled": True})
    assert "aux_heatmap_loss" in losses
    assert torch.isfinite(losses["aux_heatmap_loss"])
    assert float(losses["aux_heatmap_loss"].item()) > 0.0

    # When annotated=False, heatmap loss should be 0 in auto mode, and raise in strict visibility_boxes mode.
    batch["visibility"]["annotated"] = torch.zeros((B, T), dtype=torch.bool)
    losses_unann = compute_policy_losses(outputs, batch, action_space, aux_weights={"enabled": True})
    assert float(losses_unann["aux_heatmap_loss"].item()) == 0.0
    with pytest.raises(ValueError, match="zero annotated valid frames"):
        compute_policy_losses(
            outputs,
            batch,
            action_space,
            aux_weights={"enabled": True, "heatmap_source": "visibility_boxes"},
        )

    # Missing visibility raises in strict visibility_boxes mode even if enemy_mask is present.
    batch_no_vis = {k: v for k, v in batch.items() if k != "visibility"}
    batch_no_vis["enemy_mask"] = torch.ones((B, T, 252, 448), dtype=torch.uint8)
    with pytest.raises(ValueError, match="visibility_boxes"):
        compute_policy_losses(
            outputs,
            batch_no_vis,
            action_space,
            aux_weights={"enabled": True, "heatmap_source": "visibility_boxes"},
        )


def test_policy_augment_and_event_jitter() -> None:
    from cs2rl.train.train_policy import _apply_policy_augment

    B, T = 2, 8
    rgb = torch.randint(0, 255, (B, T, 3, 252, 448), dtype=torch.uint8)
    boxes = torch.zeros((B, T, 10, 4), dtype=torch.float32)
    boxes[:, :, 0] = torch.tensor([0.4, 0.4, 0.6, 0.6])
    batch = {
        "rgb": rgb,
        "visibility": {"boxes": boxes},
    }
    aug = _apply_policy_augment(batch)
    assert aug["rgb"].shape == (B, T, 3, 252, 448)
    assert aug["rgb"].dtype == torch.float32
    assert float(aug["rgb"].min()) >= 0.0 and float(aug["rgb"].max()) <= 1.0
    ab = aug["visibility"]["boxes"]
    assert float(ab.min()) >= 0.0 and float(ab.max()) <= 1.0
    assert (ab[:, :, 0, 2] > ab[:, :, 0, 0]).all()



def test_keyframe_seek_crop_exact_and_ddp_sampler(tmp_path: Path) -> None:
    import pandas as pd

    from cs2rl.data.pack import (
        ShardGroupedSampler,
        _decode_all_mp4_rgb,
        _decode_mp4_frame_range,
        _encode_h264_mp4,
    )

    # Encode 3 windows x 32 frames = 96 frames with gop_size=32
    rng = np.random.default_rng(7)
    raw = rng.integers(0, 255, size=(96, 3, 64, 96), dtype=np.uint8)
    mp4 = tmp_path / "test_gop.mp4"
    _encode_h264_mp4(raw, mp4, fps=16, crf=24, preset="fast", gop_size=32)

    full = _decode_all_mp4_rgb(mp4)
    assert full.shape == raw.shape
    for start_f in (0, 7, 32, 41, 64, 80):
        sub = _decode_mp4_frame_range(mp4, start_f, 16, fps=16)
        assert sub.shape == (16, 3, 64, 96)
        assert np.array_equal(sub, full[start_f : start_f + 16]), f"Mismatch at start_f={start_f}"

    # Verify DDP sampler partitioning is disjoint and equal-length across 4 ranks
    df = pd.DataFrame(
        {
            "shard_dir": [f"shard_{i // 4:05d}" for i in range(40)],
            "scenario": ["navigation"] * 20 + ["enemy_los"] * 12 + ["bomb_planted"] * 8,
        }
    )
    parts = [list(ShardGroupedSampler(df, seed=11, ring_shards=2, balanced=True, rank=r, world_size=4)) for r in range(4)]
    assert all(len(p) == 10 for p in parts)
    combined = [x for p in parts for x in p]
    assert len(combined) == 40
    # Verify balanced full stream equals union of rank slices
    full_order = list(ShardGroupedSampler(df, seed=11, ring_shards=2, balanced=True, rank=0, world_size=1))
    assert sorted(combined) == sorted(full_order)


@pytest.mark.parametrize("h264_frac", [0.0, 1.0])
def test_recompress_clip_codecs(monkeypatch: pytest.MonkeyPatch, h264_frac: float) -> None:
    from cs2rl.data import pack

    monkeypatch.setattr(pack, "RECOMPRESS_H264_FRAC", h264_frac)
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[0:64, 0:96]
    base = np.stack([(xx * 2 + yy + 7 * t) % 256 for t in range(8)]).astype(np.uint8)
    clip = np.repeat(base[:, None], 3, axis=1)  # (T, 3, H, W) smooth gradients
    out = pack._recompress_clip(clip, rng)
    assert out.shape == clip.shape and out.dtype == np.uint8
    err = np.abs(out.astype(np.int16) - clip.astype(np.int16)).mean()
    assert 0.0 < err < 20.0, err
