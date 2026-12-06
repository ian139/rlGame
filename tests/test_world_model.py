"""CPU-only unit tests for Stage 3 Milestones 1-4 (`m1_data_pack`, `m2_world_model`, `m3_train_colab`, `m4_eval`)."""

from __future__ import annotations

import ast
import builtins
import importlib.util
import json
import math
import os
import pickle
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

import cs2rl.data as data_pkg
from cs2rl.data.pack import ShardGroupedSampler
from cs2rl.data.world_dataset import (
    WORLD_SHARD_REQUIRED_KEYS,
    CoVisibleWeightedSampler,
    LatentShardDataset,
    MockImageVAE,
    compute_anchor_relative_plucker,
    extract_round_telemetry,
    load_world_latent_shard,
    mine_covisible_windows,
    permute_unmatched_round_batch,
    save_world_latent_shard,
    world_collate_fn,
)
from cs2rl.eval import offline_world
from cs2rl.models.action_space import ActionSpace
from cs2rl.models.world_model import (
    FactDiTConfig,
    FactDiTWorldModel,
    WorldModelOutput,
    _apply_rope,
)
from cs2rl.train.checkpoint import CheckpointManager

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_pack_latents_module():
    spec = importlib.util.spec_from_file_location(
        "pack_latents_mod", REPO_ROOT / "scripts" / "pack_latents.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["pack_latents_mod"] = mod
    spec.loader.exec_module(mod)
    return mod


_pack_mod = _load_pack_latents_module()
_resolve_device = _pack_mod._resolve_device
build_arg_parser = _pack_mod.build_arg_parser
build_vae = _pack_mod.build_vae
pack_latents = _pack_mod.pack_latents


class _SleepingGetItemDataset(torch.utils.data.Dataset):
    """Top-level spawn-picklable dataset whose workers block in __getitem__ after fast_items."""

    def __init__(
        self,
        flag_dir: str,
        *,
        length: int = 16,
        fast_items: int = 2,
        sleep_seconds: float = 30.0,
    ) -> None:
        self.flag_dir = flag_dir
        self.length = length
        self.fast_items = fast_items
        self.sleep_seconds = sleep_seconds

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> torch.Tensor:
        if idx >= self.fast_items:
            import time as _time

            Path(self.flag_dir, f"sleeping_{idx}.flag").write_text("1", encoding="utf-8")
            _time.sleep(self.sleep_seconds)
        return torch.tensor([idx], dtype=torch.int64)


def _persp_proj() -> np.ndarray:
    return np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 16.0 / 9.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, -0.1],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )


def _translated_view(tx: float, ty: float, tz: float) -> np.ndarray:
    vm = np.eye(4, dtype=np.float32)
    vm[:3, 3] = [tx, ty, tz]
    return vm


def _make_canonical_shard(
    n: int = 2,
    v: int = 4,
    t: int = 8,
    *,
    seed: int = 0,
    with_depth: bool = False,
    with_enemy_mask: bool = False,
    alive_views_per_window: list[list[int]] | None = None,
) -> dict[str, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    vm = torch.eye(4, dtype=torch.float32).view(1, 1, 1, 4, 4).repeat(n, v, t, 1, 1)
    proj = torch.from_numpy(_persp_proj()).view(1, 1, 1, 4, 4).repeat(n, v, t, 1, 1)
    for ni in range(n):
        for vi in range(v):
            for ti in range(t):
                vm[ni, vi, ti, :3, 3] = torch.tensor(
                    [-400.0 - 50.0 * ni - 10.0 * vi, 750.0 + 25.0 * ti, -200.0],
                    dtype=torch.float32,
                )

    valid_frames = torch.ones((n, v, t), dtype=torch.bool)
    if alive_views_per_window is not None:
        valid_frames.zero_()
        for ni, slots in enumerate(alive_views_per_window):
            for s in slots:
                valid_frames[ni, s, :] = True

    buttons_u8 = torch.randint(0, 2, (n, v, t, 12), generator=gen, dtype=torch.uint8)
    payload: dict[str, torch.Tensor] = {
        "latents": torch.randn((n, v, t, 4, 18, 32), generator=gen, dtype=torch.float32).to(torch.float16),
        "delta_pitch": torch.randn((n, v, t), generator=gen, dtype=torch.float32),
        "delta_yaw": torch.randn((n, v, t), generator=gen, dtype=torch.float32),
        "buttons": buttons_u8,
        "weapon_select": torch.randint(0, 44, (n, v, t), generator=gen, dtype=torch.int64),
        "is_scoped": torch.zeros((n, v, t), dtype=torch.bool),
        "fx": torch.ones((n, v, t), dtype=torch.float32),
        "view_matrix": vm,
        "projection": proj,
        "valid_frames": valid_frames,
        "camera_valid": torch.ones((n, v, t), dtype=torch.bool),
        "alive": torch.ones((n, t, 10), dtype=torch.bool),
        "player_positions": torch.randn((n, t, 10, 3), generator=gen, dtype=torch.float32) * 100.0,
        "player_hp": torch.full((n, t, 10), 100.0, dtype=torch.float32),
        "bomb_planted": torch.zeros((n, t), dtype=torch.bool),
        "bomb_coords": torch.zeros((n, t, 3), dtype=torch.float32),
        "ticks": torch.arange(t, dtype=torch.int64).unsqueeze(0).repeat(n, 1) * 8,
    }
    if with_depth:
        payload["depth"] = torch.rand((n, v, t, 1, 144, 256), generator=gen, dtype=torch.float32).to(
            torch.float16
        )
    if with_enemy_mask:
        payload["enemy_mask"] = torch.randint(0, 2, (n, v, t, 144, 256), generator=gen, dtype=torch.uint8)
    return payload


def test_world_model_yaml_config_and_clean_exports():
    with open(REPO_ROOT / "configs" / "world_model.yaml", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    data_cfg = cfg["data"]
    assert int(data_cfg["window_frames"]) == 32
    assert int(data_cfg["stride_frames"]) == int(data_cfg["window_frames"])
    assert data_cfg["pack_mode"] in ("window", "clip")
    assert int(data_cfg["min_covisible_frames"]) >= 4
    assert float(data_cfg["covisible_oversample_ratio"]) == pytest.approx(0.5)

    stages = cfg["training"]["stages"]
    assert int(stages["smoke_recon"]["window_frames"]) == 32
    assert int(stages["smoke_recon"]["eval_window_frames"]) >= 128
    assert int(stages["smoke_recon"]["min_stratified_rounds"]) >= 4
    assert int(stages["stage3a"]["num_views"]) == 1
    assert float(stages["stage3b_synced"]["covisible_oversample_ratio"]) == pytest.approx(0.5)
    assert float(stages["stage3b_unmatched"]["covisible_oversample_ratio"]) == pytest.approx(0.5)

    req_text = (REPO_ROOT / "scripts" / "requirements_colab.txt").read_text(encoding="utf-8")
    assert "diffusers" in req_text
    assert "scipy" in req_text
    assert not hasattr(data_pkg, "LatentShardDataset")
    assert (REPO_ROOT / "src" / "cs2rl" / "eval" / "__init__.py").exists()


@pytest.mark.parametrize("num_views", [1, 4])
def test_compute_anchor_relative_plucker_translated_camera_and_dead_skip(num_views: int):
    t_len = 5
    vm = np.zeros((num_views, t_len, 4, 4), dtype=np.float32)
    proj = np.zeros((num_views, t_len, 4, 4), dtype=np.float32)
    valid_frames = np.ones((num_views, t_len), dtype=bool)
    camera_valid = np.ones((num_views, t_len), dtype=bool)

    for v in range(num_views):
        for t in range(t_len):
            vm[v, t] = _translated_view(-450.0 - 20.0 * v, 820.0 + 15.0 * t, -150.0)
            proj[v, t] = _persp_proj()

    # Make early frames dead or camera-invalid so anchor must advance to first (v0, t0) valid frame.
    valid_frames[0, 0] = False
    camera_valid[0, 1] = False
    expected_v0, expected_t0 = (0, 2)

    rays = compute_anchor_relative_plucker(
        vm, proj, valid_frames, camera_valid, height=18, width=32, origin_scale=1000.0
    )
    assert tuple(rays.shape) == (num_views, t_len, 6, 18, 32)
    assert torch.isfinite(rays).all()

    # Anchor frame must have zero ray moments even though camera is far from world origin.
    torch.testing.assert_close(
        rays[expected_v0, expected_t0, 3:6],
        torch.zeros((3, 18, 32), dtype=rays.dtype),
        atol=1e-5,
        rtol=0.0,
    )
    dirs = rays[expected_v0, expected_t0, :3]
    torch.testing.assert_close(
        torch.linalg.norm(dirs, dim=0),
        torch.ones((18, 32), dtype=rays.dtype),
        atol=1e-5,
        rtol=0.0,
    )
    # Later translated frame has non-zero moments.
    assert float(rays[expected_v0, expected_t0 + 1, 3:6].abs().max().item()) > 1e-3

    # Camera-invalid frames are zeroed.
    torch.testing.assert_close(rays[0, 1], torch.zeros((6, 18, 32), dtype=rays.dtype))

    # All-dead window returns finite zeros.
    zeros = compute_anchor_relative_plucker(
        vm, proj, np.zeros_like(valid_frames), camera_valid, height=18, width=32
    )
    assert torch.isfinite(zeros).all()
    torch.testing.assert_close(zeros, torch.zeros_like(zeros))


def test_shard_io_strictness_protocol4_and_tamper_rejection(tmp_path: Path):
    assert "plucker" not in WORLD_SHARD_REQUIRED_KEYS

    with pytest.raises(TypeError, match="NumPy array"):
        save_world_latent_shard({"latents": np.zeros((1, 1, 2, 4, 18, 32))}, tmp_path / "np.pt")
    with pytest.raises(ValueError, match="uint8 RGB"):
        save_world_latent_shard({"rgb": torch.zeros((1, 1, 2, 3, 144, 256), dtype=torch.uint8)}, tmp_path / "rgb.pt")

    payload = _make_canonical_shard(n=1, v=1, t=4, seed=7)
    assert payload["buttons"].dtype == torch.uint8
    p4_path = save_world_latent_shard(payload, tmp_path / "shard_p4.pt")

    with zipfile.ZipFile(p4_path, "r") as zf:
        pkl_name = next(name for name in zf.namelist() if name.endswith("data.pkl"))
        assert zf.read(pkl_name)[:2] == b"\x80\x04"

    # Default weights_only=True, allow_unsafe_pickle=False MUST NOT silently bypass weights_only=True.
    with pytest.raises(pickle.UnpicklingError, match="allow_unsafe_pickle=True"):
        load_world_latent_shard(p4_path)

    with pytest.raises(ValueError, match="allow_unsafe_pickle=True"):
        load_world_latent_shard(p4_path, weights_only=False)

    loaded = load_world_latent_shard(p4_path, allow_unsafe_pickle=True, mmap=True)
    assert "plucker" not in loaded
    assert loaded["buttons"].dtype == torch.uint8
    torch.testing.assert_close(loaded["latents"], payload["latents"])

    # Tampered payloads under protocol 2 and protocol 4 must be rejected on every path.
    for proto in (2, 4):
        bad_list = tmp_path / f"bad_list_p{proto}.pt"
        torch.save([1, 2, 3], bad_list, pickle_protocol=proto)
        with pytest.raises((TypeError, pickle.UnpicklingError)):
            load_world_latent_shard(bad_list)
        with pytest.raises(TypeError):
            load_world_latent_shard(bad_list, allow_unsafe_pickle=True)

        bad_nontensor = tmp_path / f"bad_nontensor_p{proto}.pt"
        torch.save({"latents": "not_a_tensor"}, bad_nontensor, pickle_protocol=proto)
        with pytest.raises((ValueError, pickle.UnpicklingError)):
            load_world_latent_shard(bad_nontensor)
        with pytest.raises(ValueError):
            load_world_latent_shard(bad_nontensor, allow_unsafe_pickle=True)

        missing_key = dict(payload)
        missing_key.pop("buttons")
        bad_missing = tmp_path / f"bad_missing_p{proto}.pt"
        torch.save(missing_key, bad_missing, pickle_protocol=proto)
        with pytest.raises((ValueError, pickle.UnpicklingError)):
            load_world_latent_shard(bad_missing)
        with pytest.raises(ValueError, match="missing required keys"):
            load_world_latent_shard(bad_missing, allow_unsafe_pickle=True)

        wrong_dtype = dict(payload)
        wrong_dtype["buttons"] = payload["buttons"].to(torch.float32)
        bad_dtype = tmp_path / f"bad_dtype_p{proto}.pt"
        torch.save(wrong_dtype, bad_dtype, pickle_protocol=proto)
        with pytest.raises((TypeError, pickle.UnpicklingError)):
            load_world_latent_shard(bad_dtype)
        with pytest.raises(TypeError, match="dtype"):
            load_world_latent_shard(bad_dtype, allow_unsafe_pickle=True)

        wrong_shape = dict(payload)
        wrong_shape["delta_pitch"] = torch.zeros((1, 1, 99), dtype=torch.float32)
        bad_shape = tmp_path / f"bad_shape_p{proto}.pt"
        torch.save(wrong_shape, bad_shape, pickle_protocol=proto)
        with pytest.raises((ValueError, pickle.UnpicklingError)):
            load_world_latent_shard(bad_shape)
        with pytest.raises(ValueError, match="shape"):
            load_world_latent_shard(bad_shape, allow_unsafe_pickle=True)

    # Protocol-2 payload carrying an unsafe pickle global must remain blocked under weights_only=True
    # even if allow_unsafe_pickle=True is set (only protocol-4 opcode 149 may opt in).
    class _UnsafeObj:
        def __reduce__(self):
            return (builtins.eval, ("1+1",))

    unsafe_p2 = tmp_path / "unsafe_p2.pt"
    torch.save({"latents": _UnsafeObj()}, unsafe_p2, pickle_protocol=2)
    with pytest.raises(pickle.UnpicklingError):
        load_world_latent_shard(unsafe_p2, allow_unsafe_pickle=True)


def test_covisible_mining_8hz_selected_views_halftime_and_sampler(tmp_path: Path):
    # 1 round at halftime (round 13): pov_idx 0,1 map to canonical player_id 4,5.
    clip_rows = []
    for pov_idx in range(10):
        player_id = (pov_idx + 4) % 10
        clip_rows.append(
            {
                "match_id": "m_half",
                "map": "de_dust2",
                "split": "train",
                "round_idx": 13,
                "pov_idx": pov_idx,
                "player_id": player_id,
                "sample_key": f"m_half_r13_p{pov_idx}",
                "frame0_tick": 1000,
                "frame_tick_stride": 2,  # 32 FPS -> 8 demo ticks per 8 Hz step
                "num_frames": 32,        # 32 source frames = 8 frames @ 8 Hz
            }
        )
    clips_df = pd.DataFrame(clip_rows)

    def _entry(pid: int, relation: str = "enemy", vis: bool = True, smoke: bool = False) -> dict:
        return {
            "player_id": pid,
            "relation": relation,
            "visible": vis,
            "line_of_sight": False,
            "smoke_possible": smoke,
        }

    vis_rows = []
    # 8 Hz sample ticks are 1000, 1008, 1016, 1024, 1032, 1040, 1048, 1056.
    # Put 4 valid co-visible observations at 8 Hz ticks 1000, 1008, 1016, 1024 for pov_idx 0 & 1 (player_id 4 & 5).
    for k in range(4):
        t_tick = 1000 + k * 8
        vis_rows.append({"round_idx": 13, "tick": t_tick, "pov_idx": 0, "players": [_entry(9, "enemy", True, False)]})
        vis_rows.append({"round_idx": 13, "tick": t_tick, "pov_idx": 1, "players": [_entry(9, "enemy", True, False)]})

    # Put noise on non-8Hz ticks (1002, 1004, 1010, 1012), teammate relation, and smoke_possible=True.
    for non_8hz in (1002, 1004, 1010, 1012):
        vis_rows.append({"round_idx": 13, "tick": non_8hz, "pov_idx": 6, "players": [_entry(9, "enemy", True, False)]})
        vis_rows.append({"round_idx": 13, "tick": non_8hz, "pov_idx": 7, "players": [_entry(9, "enemy", True, False)]})
    for t_tick in (1032, 1040, 1048, 1056):
        vis_rows.append({"round_idx": 13, "tick": t_tick, "pov_idx": 6, "players": [_entry(1, "teammate", True, False)]})
        vis_rows.append({"round_idx": 13, "tick": t_tick, "pov_idx": 7, "players": [_entry(9, "enemy", True, True)]})

    vis_df = pd.DataFrame(vis_rows)

    # Selecting canonical slots [0, 1, 2, 3] must NOT count player_id 4,5 (even though their pov_idx was 0,1).
    res_0123 = mine_covisible_windows(
        match_ids=["m_half"],
        window_frames=32,
        stride_frames=32,
        min_covisible_frames=4,
        selected_view_slots=[0, 1, 2, 3],
        visibility_df=vis_df,
        clips_df=clips_df,
    )
    assert len(res_0123) == 1
    assert not bool(res_0123.iloc[0]["is_covisible"])
    assert int(res_0123.iloc[0]["covisible_frames"]) == 0

    # Selecting canonical slots [0, 1, 4, 5] captures those 4 8Hz frames.
    res_0145 = mine_covisible_windows(
        match_ids=["m_half"],
        window_frames=32,
        stride_frames=32,
        min_covisible_frames=4,
        selected_view_slots=[0, 1, 4, 5],
        visibility_df=vis_df,
        clips_df=clips_df,
    )
    assert len(res_0145) == 1
    assert bool(res_0145.iloc[0]["is_covisible"])
    assert int(res_0145.iloc[0]["covisible_frames"]) == 4
    assert int(res_0145.iloc[0]["covisible_pov_mask"]) == ((1 << 4) | (1 << 5))

    # Requiring 5 co-visible 8Hz frames excludes a 4-frame window.
    res_min5 = mine_covisible_windows(
        match_ids=["m_half"],
        window_frames=32,
        stride_frames=32,
        min_covisible_frames=5,
        selected_view_slots=[0, 1, 4, 5],
        visibility_df=vis_df,
        clips_df=clips_df,
    )
    assert not bool(res_min5.iloc[0]["is_covisible"])

    # CoVisibleWeightedSampler oversamples ~4.75% (19/400) to ~0.5.
    flags = np.zeros(400, dtype=bool)
    flags[:19] = True
    sampler = CoVisibleWeightedSampler(flags, target_covisible_ratio=0.5, num_samples=2000, seed=123)
    drawn = list(sampler)
    pos_frac = sum(bool(flags[i]) for i in drawn) / len(drawn)
    assert 0.42 <= pos_frac <= 0.58

    # LatentShardDataset defaults view_selection='covisible' when num_views < V_shard.
    shard_10 = _make_canonical_shard(n=1, v=10, t=4, seed=11)
    shard_path = save_world_latent_shard(shard_10, tmp_path / "shard_00000.pt")
    pd.DataFrame(
        [
            {
                "shard_file": shard_path.name,
                "shard_dir": shard_path.name,
                "index_in_shard": 0,
                "match_id": "m_half",
                "round_idx": 13,
                "num_views": 10,
                "num_frames": 4,
                "is_covisible": True,
                "covisible_pov_mask": (1 << 6) | (1 << 7),
            }
        ]
    ).to_parquet(tmp_path / "manifest.parquet", index=False)

    ds_covis = LatentShardDataset(tmp_path, num_views=4, allow_unsafe_pickle=True)
    assert ds_covis.view_selection == "covisible"
    item_covis = ds_covis[0]
    assert bool(item_covis["is_covisible"])
    assert int(item_covis["covisible_pov_mask"]) == ((1 << 0) | (1 << 1))

    ds_first = LatentShardDataset(tmp_path, num_views=4, view_selection="first", allow_unsafe_pickle=True)
    item_first = ds_first[0]
    assert not bool(item_first["is_covisible"])
    assert int(item_first["covisible_pov_mask"]) == 0


def test_extract_round_telemetry_sentinels_and_bomb_schedule():
    ticks = np.array([100, 108, 116, 124, 132], dtype=np.int64)
    states_df = pd.DataFrame(
        {
            "round_idx": [1, 1, 1, 1, 1, 1],
            "tick": [100, 100, 108, 108, 116, 100],
            "player_id": pd.Series([0, 1, 0, 1, 0, 12], dtype="Int64"),  # 12 ignored
            "player_alive": pd.Series([1, 255, 0, 1, 1, 1], dtype="object"),  # 255 -> dead
            "pos_x": [10.0, 20.0, 15.0, 25.0, 30.0, 999.0],
            "pos_y": [100.0, 200.0, 105.0, 205.0, 110.0, 999.0],
            "pos_z": [5.0, 6.0, 5.0, 6.0, 5.0, 999.0],
            "health": pd.Series([85, 100, 50, 255, pd.NA, 100], dtype="Int64"),  # 255 & dead & NA -> 0
        }
    )
    events_df = pd.DataFrame(
        [
            {"round_idx": 1, "tick": 106, "event": "bomb_planted", "player_x": 11.0, "player_y": 22.0, "player_z": 33.0},
            {"round_idx": 1, "tick": 114, "event": "bomb_defused", "player_x": 0.0, "player_y": 0.0, "player_z": 0.0},
            {"round_idx": 1, "tick": 122, "event": "bomb_planted", "player_x": 44.0, "player_y": 55.0, "player_z": 66.0},
            {"round_idx": 1, "tick": 132, "event": "bomb_exploded", "player_x": 0.0, "player_y": 0.0, "player_z": 0.0},
        ]
    )

    out = extract_round_telemetry(states_df, events_df, round_idx=1, ticks=ticks)
    assert out["alive"].shape == (5, 10)
    assert bool(out["alive"][0, 0]) is True
    assert bool(out["alive"][0, 1]) is False  # sentinel 255
    assert bool(out["alive"][1, 0]) is False  # died at 108
    assert float(out["player_hp"][0, 0]) == pytest.approx(85.0)
    assert float(out["player_hp"][0, 1]) == pytest.approx(0.0)  # dead -> 0 HP
    assert float(out["player_hp"][1, 0]) == pytest.approx(0.0)  # dead -> 0 HP
    assert float(out["player_hp"][1, 1]) == pytest.approx(0.0)  # health 255 -> 0 HP
    assert float(out["player_hp"][2, 0]) == pytest.approx(0.0)  # <NA> -> 0 HP

    np.testing.assert_array_equal(out["bomb_planted"], [False, True, False, True, False])
    np.testing.assert_allclose(out["bomb_coords"][1], [11.0, 22.0, 33.0])
    np.testing.assert_allclose(out["bomb_coords"][3], [44.0, 55.0, 66.0])


def test_latent_shard_dataset_stage3a_expand_unmatched_collate_and_recon(tmp_path: Path):
    # Create 4 distinct rounds across 2 shards with V=10 (8 alive views in w0, 6 in w1, etc.)
    # and mixed recon depth/enemy_mask.
    alive_sets = [
        [0, 1, 2, 3, 4, 5, 6, 7],
        [0, 1, 2, 3, 4, 5],
    ]
    shard0 = _make_canonical_shard(
        n=2, v=10, t=4, seed=1, with_depth=True, with_enemy_mask=True, alive_views_per_window=alive_sets
    )
    shard1 = _make_canonical_shard(
        n=2, v=10, t=4, seed=2, with_depth=False, with_enemy_mask=False, alive_views_per_window=alive_sets
    )
    save_world_latent_shard(shard0, tmp_path / "match=m0" / "shard_00000.pt")
    save_world_latent_shard(shard1, tmp_path / "match=m1" / "shard_00000.pt")
    rows = [
        {
            "shard_file": "match=m0/shard_00000.pt",
            "shard_dir": "match=m0/shard_00000.pt",
            "index_in_shard": 0,
            "match_id": "m0",
            "round_idx": 1,
            "num_views": 10,
            "num_frames": 4,
            "is_covisible": True,
            "covisible_pov_mask": 0b11,
        },
        {
            "shard_file": "match=m0/shard_00000.pt",
            "shard_dir": "match=m0/shard_00000.pt",
            "index_in_shard": 1,
            "match_id": "m0",
            "round_idx": 2,
            "num_views": 10,
            "num_frames": 4,
            "is_covisible": False,
            "covisible_pov_mask": 0,
        },
        {
            "shard_file": "match=m1/shard_00000.pt",
            "shard_dir": "match=m1/shard_00000.pt",
            "index_in_shard": 0,
            "match_id": "m1",
            "round_idx": 1,
            "num_views": 10,
            "num_frames": 4,
            "is_covisible": True,
            "covisible_pov_mask": 0b1100,
        },
        {
            "shard_file": "match=m1/shard_00000.pt",
            "shard_dir": "match=m1/shard_00000.pt",
            "index_in_shard": 1,
            "match_id": "m1",
            "round_idx": 2,
            "num_views": 10,
            "num_frames": 4,
            "is_covisible": False,
            "covisible_pov_mask": 0,
        },
    ]
    pd.DataFrame(rows).to_parquet(tmp_path / "manifest.parquet", index=False)

    # Default allow_unsafe_pickle=False must refuse protocol-4 shards.
    with pytest.raises(pickle.UnpicklingError):
        LatentShardDataset(tmp_path, num_views=1, expand_views=True)

    # Stage 3a reuse: V=1 expand_views=True across all alive slots (8 + 6 + 8 + 6 = 28 samples) + mmap + ShardGroupedSampler.
    ds_3a_exp = LatentShardDataset(tmp_path, num_views=1, expand_views=True, allow_unsafe_pickle=True, mmap=True)
    assert len(ds_3a_exp) == 28
    sampler = ShardGroupedSampler(ds_3a_exp.manifest, shuffle=True, seed=5, ring_shards=1)
    assert sorted(list(sampler)) == list(range(28))

    s_exp = ds_3a_exp[0]
    assert tuple(s_exp["latents"].shape) == (1, 4, 4, 18, 32)
    assert tuple(s_exp["plucker"].shape) == (1, 4, 6, 18, 32)
    assert s_exp["buttons"].dtype == torch.float32
    torch.testing.assert_close(s_exp["plucker"][0, 0, 3:6], torch.zeros((3, 18, 32)), atol=1e-5, rtol=0.0)

    ds_u8 = LatentShardDataset(tmp_path, num_views=1, buttons_as_float=False, allow_unsafe_pickle=True)
    assert ds_u8[0]["buttons"].dtype == torch.uint8

    # Synced V=4 and controlled batch-permuted unmatched V=4 over identical sampled view traces.
    ds_sync = LatentShardDataset(tmp_path, num_views=4, allow_unsafe_pickle=True, mmap=True)
    assert ds_sync.view_selection == "covisible"
    items = [ds_sync[i] for i in range(4)]
    batch_sync = world_collate_fn(items, unmatched_round=False)
    assert tuple(batch_sync["latents"].shape) == (4, 4, 4, 4, 18, 32)
    assert batch_sync["telemetry_valid"].tolist() == [True, True, True, True]
    assert batch_sync["has_depth"].tolist() == [True, True, False, False]
    assert batch_sync["has_enemy_mask"].tolist() == [True, True, False, False]

    batch_unmatched = world_collate_fn(items, unmatched_round=True)
    assert batch_unmatched["telemetry_valid"].tolist() == [False, False, False, False]
    # View 0 matches item b; view v >= 1 matches item (b + v) % B.
    for b in range(4):
        for v in range(4):
            src_b = (b + v) % 4
            torch.testing.assert_close(batch_unmatched["latents"][b, v], batch_sync["latents"][src_b, v])
            torch.testing.assert_close(batch_unmatched["view_matrix"][b, v], batch_sync["view_matrix"][src_b, v])
            # Self-anchored per view: first valid frame of (b, v) has zero ray moments.
            torch.testing.assert_close(
                batch_unmatched["plucker"][b, v, 0, 3:6],
                torch.zeros((3, 18, 32)),
                atol=1e-5,
                rtol=0.0,
            )

    with pytest.raises(ValueError, match="B >= 2"):
        permute_unmatched_round_batch(world_collate_fn([items[0]]))

    # Dataset-level unmatched_round=True also works across >=4 rounds.
    ds_unmatched = LatentShardDataset(tmp_path, num_views=4, unmatched_round=True, allow_unsafe_pickle=True)
    u_item = ds_unmatched[0]
    assert u_item["telemetry_valid"] is False
    assert tuple(u_item["latents"].shape) == (4, 4, 4, 18, 32)
    for v in range(4):
        torch.testing.assert_close(u_item["plucker"][v, 0, 3:6], torch.zeros((3, 18, 32)), atol=1e-5, rtol=0.0)


@pytest.mark.slow
def test_pack_latents_end_to_end_cpu_mock(tmp_path: Path, capsys, monkeypatch):
    # Guardrails: --device defaults to cpu, mps rejected without --allow-mps, lazy diffusers ImportError.
    parser = build_arg_parser()
    assert parser.parse_args(["--out-dir", str(tmp_path)]).device == "cpu"
    with pytest.raises(ValueError, match="--allow-mps"):
        _resolve_device("mps", allow_mps=False)
    assert _resolve_device("mps", allow_mps=True).type == "mps"

    real_import = builtins.__import__

    def _no_diffusers(name, *args, **kwargs):
        if name == "diffusers" or name.startswith("diffusers."):
            raise ImportError("No module named 'diffusers'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_diffusers)
    monkeypatch.delitem(sys.modules, "diffusers", raising=False)
    with pytest.raises(ImportError, match="requirements_colab.txt"):
        build_vae("diffusers", "madebyollin/sdxl-vae-fp16-fix", torch.device("cpu"))
    monkeypatch.setattr(builtins, "__import__", real_import)

    # Mock Hub and Reader with 2 matches x 3 rounds = 6 rounds.
    matches = ["m0", "m1"]
    clip_rows = []
    shard_rows = []
    states_tables: dict[str, Path] = {}
    events_tables: dict[str, Path] = {}
    tables_dir = tmp_path / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    for m_id in matches:
        shard_rows.append({"match_id": m_id, "depth_file": f"{m_id}.depth.tar", "masks_file": f"{m_id}.masks.tar"})
        st_rows = []
        ev_rows = []
        for r_idx in (1, 2, 3):
            for p_idx in range(10):
                clip_rows.append(
                    {
                        "match_id": m_id,
                        "map": "de_dust2",
                        "split": "train",
                        "round_idx": r_idx,
                        "pov_idx": p_idx,
                        "player_id": p_idx,
                        "sample_key": f"{m_id}_r{r_idx}_p{p_idx}",
                        "frame0_tick": 1000,
                        "frame_tick_stride": 2,
                        "num_frames": 600,
                    }
                )
            for t_step in range(0, 600, 4):
                tick = 1000 + t_step * 2
                for pid in range(10):
                    st_rows.append(
                        {
                            "round_idx": r_idx,
                            "tick": tick,
                            "player_id": pid,
                            "player_alive": 1,
                            "pos_x": float(100 + pid),
                            "pos_y": float(200 + t_step),
                            "pos_z": 10.0,
                            "health": 100,
                        }
                    )
            ev_rows.append({"round_idx": r_idx, "tick": 1020, "event": "bomb_planted", "player_x": 1.0, "player_y": 2.0, "player_z": 3.0})
        sp = tables_dir / f"{m_id}_states.parquet"
        ep = tables_dir / f"{m_id}_events.parquet"
        pd.DataFrame(st_rows).to_parquet(sp, index=False)
        pd.DataFrame(ev_rows).to_parquet(ep, index=False)
        states_tables[m_id] = sp
        events_tables[m_id] = ep

    clips_df = pd.DataFrame(clip_rows)
    shards_df = pd.DataFrame(shard_rows)
    vis_empty = pd.DataFrame(columns=["round_idx", "tick", "pov_idx", "players"])

    class _FakeHub:
        def __init__(self):
            self.clips = clips_df
            self.shards = shards_df
            self.token = None
            self.cache_dir = tmp_path

        def split_match_ids(self, split=None, map_name=None):
            return list(matches)

        def download_table(self, match_id: str, table: str) -> Path:
            return states_tables[match_id] if table == "states" else events_tables[match_id]

        def label_relpath(self, match_id: str, table: str) -> str:
            return f"{match_id}/{table}.parquet"

        def hf_uri(self, rel: str) -> str:
            return rel

    vis_path = tables_dir / "vis_empty.parquet"
    vis_empty.to_parquet(vis_path, index=False)

    class _FakeHubWithVis(_FakeHub):
        def download_table(self, match_id: str, table: str) -> Path:
            if table == "visibility":
                return vis_path
            return super().download_table(match_id, table)

        def label_relpath(self, match_id: str, table: str) -> str:
            if table == "visibility":
                return "tables/vis_empty.parquet"
            return super().label_relpath(match_id, table)

        def hf_uri(self, rel: str) -> str:
            return str(tmp_path / rel)

    class _FakeReader:
        def __init__(self):
            self.target_fps = 8
            self.calls: list[tuple[str, int, int]] = []

        def read_clip_window(self, sample_key, start_frame=0, num_frames=32, modalities=()):
            self.calls.append((str(sample_key), int(start_frame), int(num_frames)))
            t_out = num_frames // 4
            vm = np.broadcast_to(_translated_view(-300.0, 500.0, -100.0), (1, t_out, 2, 4, 4)).copy()
            vm[:, :, 1] = _persp_proj()
            ticks = 1000 + (start_frame + np.arange(t_out, dtype=np.int64) * 4) * 2
            return {
                "sample_key": sample_key,
                "match_id": sample_key.split("_")[0],
                "map": "de_dust2",
                "round_idx": int(sample_key.split("_")[1][1:]),
                "rgb": np.full((1, t_out, 3, 144, 256), 128, dtype=np.uint8),
                "actions": {
                    "delta_pitch": np.zeros((1, t_out), dtype=np.float32),
                    "delta_yaw": np.zeros((1, t_out), dtype=np.float32),
                    "buttons": np.ones((1, t_out, 12), dtype=np.float32),
                    "weapon_class": np.zeros((1, t_out), dtype=np.int64),
                },
                "states": np.zeros((1, t_out, 30), dtype=np.float32),
                "cameras": vm,
                "valid_frames": np.ones((1, t_out), dtype=bool),
                "camera_valid": np.ones((1, t_out), dtype=bool),
                "ticks": ticks,
            }

        def read_round_window(self, match_id, round_idx, start_tick=None, num_frames=128, modalities=(), max_views=10):
            self.calls.append((str(match_id), int(round_idx), int(num_frames)))
            t_out = num_frames // 4
            v = int(max_views)
            vm = np.broadcast_to(_translated_view(-300.0, 500.0, -100.0), (v, t_out, 2, 4, 4)).copy()
            vm[:, :, 1] = _persp_proj()
            ticks = (start_tick or 1000) + np.arange(t_out, dtype=np.int64) * 8
            out = {
                "match_id": match_id,
                "map": "de_dust2",
                "round_idx": round_idx,
                "rgb": np.full((v, t_out, 3, 144, 256), 128, dtype=np.uint8),
                "actions": {
                    "delta_pitch": np.zeros((v, t_out), dtype=np.float32),
                    "delta_yaw": np.zeros((v, t_out), dtype=np.float32),
                    "buttons": np.ones((v, t_out, 12), dtype=np.float32),
                    "weapon_class": np.zeros((v, t_out), dtype=np.int64),
                },
                "states": np.zeros((v, t_out, 30), dtype=np.float32),
                "cameras": vm,
                "valid_frames": np.ones((v, t_out), dtype=bool),
                "camera_valid": np.ones((v, t_out), dtype=bool),
                "ticks": ticks,
            }
            if "depth" in modalities:
                out["depth"] = np.ones((v, t_out, 1, 144, 256), dtype=np.float16)
            if "enemy_mask" in modalities:
                out["enemy_mask"] = np.zeros((v, t_out, 144, 256), dtype=np.uint8)
            return out

    with open(REPO_ROOT / "configs" / "world_model.yaml", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    hub = _FakeHub()
    reader = _FakeReader()
    out_dir = tmp_path / "packed"

    # Explicit windows_df across 6 rounds with --max-windows 4 -> must stratify across 4 distinct rounds.
    windows_df = pd.DataFrame(
        [
            {
                "match_id": m_id,
                "map": "de_dust2",
                "split": "train",
                "round_idx": r_idx,
                "start_frame": sf,
                "start_tick": 1000 + sf * 2,
                "num_frames": 32,  # 8 frames @ 8 Hz
                "is_covisible": False,
                "covisible_frames": 0,
                "max_covisible_povs": 0,
                "covisible_pov_mask": 0,
            }
            for m_id in matches
            for r_idx in (1, 2, 3)
            for sf in (0, 32)
        ]
    )

    manifest_pq = pack_latents(
        cfg,
        out_dir=out_dir,
        max_windows=4,
        device_str="cpu",
        multi_pov=True,
        max_views=4,
        include_depth_masks=True,
        vae_backend="mock",
        window_frames=8,
        stride_frames=8,
        shard_size=2,
        hub=hub,
        reader=reader,
        windows_df=windows_df,
    )
    captured = capsys.readouterr().out
    assert "frames/s" in captured

    root_df = pd.read_parquet(manifest_pq)
    assert len(root_df) == 4
    assert root_df[["match_id", "round_idx"]].drop_duplicates().shape[0] == 4
    assert (out_dir / "match=m0" / "_COMPLETE").exists()
    assert (out_dir / "match=m1" / "_COMPLETE").exists()

    root_meta = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert root_meta["frames_per_sec"] > 0.0

    raw_shard = load_world_latent_shard(out_dir / root_df.iloc[0]["shard_file"], allow_unsafe_pickle=True)
    assert "plucker" not in raw_shard
    assert raw_shard["buttons"].dtype == torch.uint8

    # Skip-if-complete resume: remove m1/_COMPLETE, re-run -> m0 must NOT be re-read.
    (out_dir / "match=m1" / "_COMPLETE").unlink()
    reader.calls.clear()
    pack_latents(
        cfg,
        out_dir=out_dir,
        max_windows=4,
        device_str="cpu",
        multi_pov=True,
        max_views=4,
        include_depth_masks=True,
        vae_backend="mock",
        window_frames=8,
        stride_frames=8,
        shard_size=2,
        hub=hub,
        reader=reader,
        windows_df=windows_df,
    )
    assert all(c[0] == "m1" for c in reader.calls)
    assert (out_dir / "match=m1" / "_COMPLETE").exists()

    # Verify packed shards load cleanly via LatentShardDataset + ShardGroupedSampler + mmap=True.
    ds = LatentShardDataset(out_dir, allow_unsafe_pickle=True, mmap=True)
    sampler = ShardGroupedSampler(ds.manifest, shuffle=False)
    assert len(list(sampler)) == 4
    assert tuple(ds[0]["plucker"].shape) == (4, 8, 6, 18, 32)

    # Verify --part 1/2, --match-ids, and --eval-window-frames 128.
    eval_dir = tmp_path / "eval_128"
    reader.calls.clear()
    eval_manifest = pack_latents(
        cfg,
        out_dir=eval_dir,
        match_ids=["m0", "m1"],
        part="2/2",
        device_str="cpu",
        multi_pov=True,
        max_views=2,
        vae_backend="mock",
        eval_window_frames=128,
        hub=hub,
        reader=reader,
        windows_df=windows_df.assign(num_frames=512).iloc[[0, 6]],  # 1 row in m0, 1 row in m1
    )
    eval_df = pd.read_parquet(eval_manifest)
    assert set(eval_df["match_id"]) == {"m1"}
    assert int(eval_df.iloc[0]["num_frames"]) == 128
    assert reader.calls == [("m1", 1, 512)]

    # End-to-end hub enumeration (windows_df=None) with --eval-window-frames 128 and stratified --max-windows 4.
    hub_vis = _FakeHubWithVis()
    auto_dir = tmp_path / "auto_eval_128"
    reader.calls.clear()
    auto_manifest = pack_latents(
        cfg,
        out_dir=auto_dir,
        max_windows=4,
        device_str="cpu",
        multi_pov=True,
        max_views=4,
        vae_backend="mock",
        eval_window_frames=128,
        hub=hub_vis,
        reader=reader,
    )
    auto_df = pd.read_parquet(auto_manifest)
    assert len(auto_df) == 4
    assert auto_df[["match_id", "round_idx"]].drop_duplicates().shape[0] == 4
    assert (auto_df["num_frames"] == 128).all()
    assert all(c[2] == 512 for c in reader.calls)

    # Single-POV end-to-end pack with V=1 translated camera Plucker check.
    sp_dir = tmp_path / "single_pov"
    pack_latents(
        cfg,
        out_dir=sp_dir,
        match_ids=["m0"],
        max_windows=2,
        device_str="cpu",
        multi_pov=False,
        vae_backend="mock",
        window_frames=8,
        stride_frames=8,
        hub=hub_vis,
        reader=reader,
    )
    ds_sp = LatentShardDataset(sp_dir, allow_unsafe_pickle=True)
    sp_item = ds_sp[0]
    assert tuple(sp_item["latents"].shape) == (1, 8, 4, 18, 32)
    torch.testing.assert_close(sp_item["plucker"][0, 0, 3:6], torch.zeros((3, 18, 32)), atol=1e-5, rtol=0.0)


# ---------------------------------------------------------------------------
# Stage 3 Milestone 2 (`m2_world_model`) CPU-Only Unit Tests
# ---------------------------------------------------------------------------


def _tiny_factdit_config(
    *,
    recon_aux_enabled: bool = False,
    telemetry_enabled: bool = True,
    independent_view_noise: bool = True,
    weapon_ids_are_raw: bool = False,
) -> FactDiTConfig:
    return FactDiTConfig(
        arch="FactDiT-TinyTest",
        latent_channels=4,
        latent_height=18,
        latent_width=32,
        patch_size=2,
        plucker_channels=6,
        num_buttons=12,
        num_weapons=44,
        hidden_dim=64,
        depth=2,
        num_heads=4,
        mlp_ratio=4.0,
        dropout=0.0,
        pos_scale=2500.0,
        hp_scale=100.0,
        independent_view_noise=independent_view_noise,
        telemetry_enabled=telemetry_enabled,
        telemetry_hidden_dim=64,
        recon_aux_enabled=recon_aux_enabled,
        weapon_ids_are_raw=weapon_ids_are_raw,
    )


def _make_world_batch(
    bsz: int = 2,
    views: int = 4,
    frames: int = 8,
    *,
    seed: int = 42,
    with_depth: bool = False,
    with_enemy_mask: bool = False,
    latents_dtype: torch.dtype = torch.float16,
    buttons_dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    buttons = torch.randint(0, 2, (bsz, views, frames, 12), generator=gen, dtype=torch.int64).to(
        dtype=buttons_dtype
    )
    batch: dict[str, torch.Tensor] = {
        "latents": torch.randn((bsz, views, frames, 4, 18, 32), generator=gen).to(dtype=latents_dtype),
        "plucker": torch.randn((bsz, views, frames, 6, 18, 32), generator=gen, dtype=torch.float32),
        "delta_pitch": torch.randn((bsz, views, frames), generator=gen, dtype=torch.float32) * 5.0,
        "delta_yaw": torch.randn((bsz, views, frames), generator=gen, dtype=torch.float32) * 15.0,
        "buttons": buttons,
        "weapon_select": torch.randint(0, 44, (bsz, views, frames), generator=gen, dtype=torch.int64),
        "is_scoped": torch.randint(0, 2, (bsz, views, frames), generator=gen, dtype=torch.int64).bool(),
        "fx": torch.rand((bsz, views, frames), generator=gen, dtype=torch.float32) * 2.0 + 0.5,
        "view_matrix": torch.eye(4, dtype=torch.float32)
        .view(1, 1, 1, 4, 4)
        .expand(bsz, views, frames, 4, 4)
        .clone(),
        "camera_valid": torch.ones((bsz, views, frames), dtype=torch.bool),
        "valid_frames": torch.ones((bsz, views, frames), dtype=torch.bool),
        "alive": torch.ones((bsz, frames, 10), dtype=torch.bool),
        "player_positions": torch.randn((bsz, frames, 10, 3), generator=gen, dtype=torch.float32) * 500.0,
        "player_hp": torch.rand((bsz, frames, 10), generator=gen, dtype=torch.float32) * 100.0,
        "bomb_planted": torch.ones((bsz, frames), dtype=torch.bool),
        "bomb_coords": torch.randn((bsz, frames, 3), generator=gen, dtype=torch.float32) * 500.0,
        "telemetry_valid": torch.ones(bsz, dtype=torch.bool),
        "has_depth": torch.full((bsz,), with_depth, dtype=torch.bool),
        "has_enemy_mask": torch.full((bsz,), with_enemy_mask, dtype=torch.bool),
    }
    if with_depth:
        batch["depth"] = torch.rand((bsz, views, frames, 1, 144, 256), generator=gen).to(torch.float16)
    if with_enemy_mask:
        batch["enemy_mask"] = torch.randint(
            0, 2, (bsz, views, frames, 144, 256), generator=gen, dtype=torch.uint8
        )
    return batch


def test_factdit_param_budget_from_yaml():
    cfg_path = REPO_ROOT / "configs" / "world_model.yaml"
    cfg_base = FactDiTConfig.from_yaml(cfg_path)
    assert cfg_base.arch == "FactDiT-57M"
    assert cfg_base.recon_aux_enabled is False

    model_base = FactDiTWorldModel(cfg_base)
    n_base = model_base.count_parameters()
    assert 52_000_000 <= n_base <= 62_000_000

    with open(cfg_path, encoding="utf-8") as fh:
        raw_yaml = yaml.safe_load(fh)
    cfg_model_only = FactDiTConfig.from_dict(raw_yaml["model"])
    assert cfg_model_only.hidden_dim == cfg_base.hidden_dim
    assert cfg_model_only.depth == cfg_base.depth

    cfg_recon = FactDiTConfig.from_yaml_dict(raw_yaml, stage="smoke_recon")
    assert cfg_recon.recon_aux_enabled is True
    model_recon = FactDiTWorldModel(cfg_recon)
    n_recon = model_recon.count_parameters()
    assert 52_000_000 <= n_recon <= 62_000_000
    assert n_recon > n_base


@pytest.mark.slow
def test_factdit_single_and_multiview_transfer_dead_view_isolation_and_multistep_grads():
    cfg = _tiny_factdit_config(recon_aux_enabled=True)
    model_v1 = FactDiTWorldModel(cfg)
    model_v4 = FactDiTWorldModel(cfg)
    model_v4.load_state_dict(model_v1.state_dict(), strict=True)

    # Check V=1 and V=4 forward shapes (fp16 latents + fp32 plucker).
    for v_cnt in (1, 4):
        batch = _make_world_batch(bsz=2, views=v_cnt, frames=6, seed=10 + v_cnt)
        tau = model_v4.sample_noise_levels(2, v_cnt, 6, device="cpu")
        out = model_v4(batch["latents"], tau, batch, return_aux=True)
        assert isinstance(out, WorldModelOutput)
        assert tuple(out.pred.shape) == (2, v_cnt, 6, 4, 18, 32)
        assert tuple(out.hidden_pooled.shape) == (2, 6, cfg.hidden_dim)
        assert tuple(out.depth_pred.shape) == (2, v_cnt, 6, 1, 144, 256)
        assert tuple(out.mask_pred.shape) == (2, v_cnt, 6, 144, 256)

    # AMP bf16 autocast preserves query/key dtype in _apply_rope and FactDiT forward.
    q_bf16 = torch.randn((1, 4, 16, 16), dtype=torch.bfloat16)
    cos_fp32 = torch.ones((16, 8), dtype=torch.float32)
    sin_fp32 = torch.zeros((16, 8), dtype=torch.float32)
    q_rot = _apply_rope(q_bf16, cos_fp32, sin_fp32)
    assert q_rot.dtype == torch.bfloat16
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out_bf16 = model_v4(batch["latents"], tau, batch, return_aux=True)
    assert out_bf16.pred.dtype == torch.bfloat16
    assert torch.isfinite(out_bf16.pred).all()

    # Multi-step gradient flow on collated M1 canonical shard (fp16 latents + fp32 plucker).
    shard = _make_canonical_shard(n=2, v=2, t=4, seed=99, with_depth=True, with_enemy_mask=True)
    items = []
    for i in range(2):
        s_i = {k: v[i].clone() for k, v in shard.items()}
        s_i["buttons"] = s_i["buttons"].to(torch.float32)
        s_i["plucker"] = torch.randn((2, 4, 6, 18, 32), dtype=torch.float32)
        items.append(s_i)
    collated = world_collate_fn(items)

    opt = torch.optim.AdamW(model_v4.parameters(), lr=1e-3)
    losses = []
    for step in range(3):
        opt.zero_grad()
        loss, _ = model_v4.compute_loss(collated)
        assert torch.isfinite(loss)
        loss.backward()
        if step == 0:
            # Step 1 flows to patch_embed, conditioning, adaLN_modulation, final_layer, and heads.
            assert model_v4.patch_embed.weight.grad is not None
            assert model_v4.patch_embed.weight.grad.abs().sum().item() > 0.0
            assert model_v4.action_mlp[0].weight.grad.abs().sum().item() > 0.0
            assert model_v4.noise_mlp[0].weight.grad.abs().sum().item() > 0.0
            assert model_v4.weapon_emb.weight.grad.abs().sum().item() > 0.0
            assert model_v4.final_layer.linear.weight.grad.abs().sum().item() > 0.0
            assert model_v4.blocks[0].adaLN_modulation[-1].weight.grad.abs().sum().item() > 0.0
            assert model_v4.telemetry_head.net[0].weight.grad.abs().sum().item() > 0.0
            assert model_v4.recon_aux_head.conv1.weight.grad.abs().sum().item() > 0.0
        else:
            # Step 2+ flows through attention and MLP weights once adaLN gates move away from zero.
            assert model_v4.blocks[0].spatial_attn.qkv.weight.grad.abs().sum().item() > 0.0
            assert model_v4.blocks[0].temporal_attn.qkv.weight.grad.abs().sum().item() > 0.0
            assert model_v4.blocks[0].view_attn.qkv.weight.grad.abs().sum().item() > 0.0
            assert model_v4.blocks[0].mlp[0].weight.grad.abs().sum().item() > 0.0
        for p in model_v4.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all()
        opt.step()
        losses.append(float(loss.item()))

    # Dead-view isolation: modifying dead view v=1 must leave alive views and telemetry identical.
    model_v4.eval()
    batch_a = _make_world_batch(bsz=1, views=4, frames=5, seed=21)
    batch_a["valid_frames"][:, 1, :] = False
    tau_a = torch.full((1, 4, 5), 0.3, dtype=torch.float32)

    batch_b = {k: v.clone() for k, v in batch_a.items()}
    batch_b["latents"][:, 1] = batch_b["latents"][:, 1] + 5.0
    batch_b["plucker"][:, 1] = batch_b["plucker"][:, 1] - 3.0
    batch_b["delta_pitch"][:, 1] = 25.0
    batch_b["buttons"][:, 1] = 1.0 - batch_b["buttons"][:, 1]
    batch_b["weapon_select"][:, 1] = 12
    tau_b = tau_a.clone()
    tau_b[:, 1, :] = 0.9

    with torch.no_grad():
        out_a = model_v4(batch_a["latents"], tau_a, batch_a, return_aux=True)
        out_b = model_v4(batch_b["latents"], tau_b, batch_b, return_aux=True)

    for alive_v in (0, 2, 3):
        torch.testing.assert_close(out_a.pred[:, alive_v], out_b.pred[:, alive_v], atol=1e-6, rtol=0.0)
    torch.testing.assert_close(out_a.hidden_pooled, out_b.hidden_pooled, atol=1e-6, rtol=0.0)
    for key in out_a.telemetry_pred:
        torch.testing.assert_close(
            out_a.telemetry_pred[key], out_b.telemetry_pred[key], atol=1e-6, rtol=0.0
        )


def test_factdit_strict_temporal_causality_and_dynamic_rope():
    cfg = _tiny_factdit_config(recon_aux_enabled=False)
    model = FactDiTWorldModel(cfg)
    # Run one optimizer step so AdaLN gates are non-zero and temporal attention actively mixes frames.
    init_batch = _make_world_batch(bsz=1, views=2, frames=10, seed=5)
    loss, _ = model.compute_loss(init_batch)
    loss.backward()
    with torch.no_grad():
        for p in model.parameters():
            if p.grad is not None:
                p.add_(-0.05 * p.grad)
    model.eval()

    batch_a = _make_world_batch(bsz=1, views=2, frames=10, seed=31)
    tau_a = torch.linspace(0.1, 0.9, 10).view(1, 1, 10).expand(1, 2, 10).clone()

    cutoff = 5
    batch_b = {k: v.clone() for k, v in batch_a.items()}
    batch_b["latents"][:, :, cutoff:] = torch.randn_like(batch_b["latents"][:, :, cutoff:])
    batch_b["plucker"][:, :, cutoff:] = torch.randn_like(batch_b["plucker"][:, :, cutoff:])
    batch_b["delta_pitch"][:, :, cutoff:] = 15.0
    batch_b["delta_yaw"][:, :, cutoff:] = -45.0
    batch_b["buttons"][:, :, cutoff:] = 1.0
    batch_b["weapon_select"][:, :, cutoff:] = 9
    batch_b["valid_frames"][:, :, cutoff:] = False
    tau_b = tau_a.clone()
    tau_b[:, :, cutoff:] = 0.0

    with torch.no_grad():
        out_a = model(batch_a["latents"], tau_a, batch_a, return_aux=True)
        out_b = model(batch_b["latents"], tau_b, batch_b, return_aux=True)

    torch.testing.assert_close(
        out_a.pred[:, :, :cutoff], out_b.pred[:, :, :cutoff], atol=1e-6, rtol=0.0
    )
    torch.testing.assert_close(
        out_a.hidden_pooled[:, :cutoff], out_b.hidden_pooled[:, :cutoff], atol=1e-6, rtol=0.0
    )
    for k in out_a.telemetry_pred:
        torch.testing.assert_close(
            out_a.telemetry_pred[k][:, :cutoff],
            out_b.telemetry_pred[k][:, :cutoff],
            atol=1e-6,
            rtol=0.0,
        )

    # Dead past frame isolation: modifying dead frame t=1 leaves future alive frames t >= 2 unchanged.
    batch_c = {k: v.clone() for k, v in batch_a.items()}
    batch_c["valid_frames"][:, :, 1] = False
    batch_d = {k: v.clone() for k, v in batch_c.items()}
    batch_d["latents"][:, :, 1] = batch_d["latents"][:, :, 1] + 10.0
    batch_d["plucker"][:, :, 1] = batch_d["plucker"][:, :, 1] - 10.0
    with torch.no_grad():
        out_c = model(batch_c["latents"], tau_a, batch_c, return_aux=True)
        out_d = model(batch_d["latents"], tau_a, batch_d, return_aux=True)
    torch.testing.assert_close(out_c.pred[:, :, 2:], out_d.pred[:, :, 2:], atol=1e-6, rtol=0.0)
    torch.testing.assert_close(
        out_c.hidden_pooled[:, 2:], out_d.hidden_pooled[:, 2:], atol=1e-6, rtol=0.0
    )

    # Dynamic 1D RoPE supports T=40 and T=128 (> 32 training window) without fixed buffers.
    for long_t in (40, 128):
        long_b = _make_world_batch(bsz=1, views=1, frames=long_t, seed=long_t)
        long_tau = torch.full((1, 1, long_t), 0.2, dtype=torch.float32)
        with torch.no_grad():
            long_out = model(long_b["latents"], long_tau, long_b, return_aux=True)
        assert tuple(long_out.pred.shape) == (1, 1, long_t, 4, 18, 32)
        assert torch.isfinite(long_out.pred).all()


def test_factdit_conditioning_raw_weapons_and_camera_invalid():
    model = FactDiTWorldModel(_tiny_factdit_config())
    model.eval()

    # uint8 and float32 buttons + raw CS2 weapon IDs (60, 500, 520) vs encoded class IDs.
    batch_u8 = _make_world_batch(bsz=1, views=2, frames=4, seed=7, buttons_dtype=torch.uint8)
    raw_ids = torch.tensor([[[60, 500, 520, 7], [60, 500, 520, 7]]], dtype=torch.int64)
    batch_u8["weapon_select"] = raw_ids

    encoded_np = ActionSpace.encode_weapon_select(raw_ids.numpy())
    batch_f32 = {k: v.clone() for k, v in batch_u8.items()}
    batch_f32["buttons"] = batch_u8["buttons"].to(torch.float32)
    batch_f32["weapon_select"] = torch.from_numpy(encoded_np)

    tau = torch.full((1, 2, 4), 0.4, dtype=torch.float32)
    with torch.no_grad():
        out_raw = model(batch_u8["latents"], tau, batch_u8, return_aux=True)
        out_cls = model(batch_f32["latents"], tau, batch_f32, return_aux=True)
    torch.testing.assert_close(out_raw.pred, out_cls.pred, atol=1e-6, rtol=0.0)

    # Explicit weapon_is_raw=True also handles overlapping raw IDs in 0..43 (e.g. 7=ak47 -> class 1).
    model_raw = FactDiTWorldModel(_tiny_factdit_config(weapon_ids_are_raw=True))
    model_raw.load_state_dict(model.state_dict())
    model_raw.eval()
    batch_overlap_raw = {k: v.clone() for k, v in batch_f32.items()}
    batch_overlap_raw["weapon_select"] = torch.full((1, 2, 4), 7, dtype=torch.int64)
    batch_overlap_cls = {k: v.clone() for k, v in batch_f32.items()}
    batch_overlap_cls["weapon_select"] = torch.full(
        (1, 2, 4), int(ActionSpace.encode_weapon_select([7])[0]), dtype=torch.int64
    )
    with torch.no_grad():
        out_o_raw = model_raw(batch_overlap_raw["latents"], tau, batch_overlap_raw, return_aux=False)
        out_o_cls = model(batch_overlap_cls["latents"], tau, batch_overlap_cls, return_aux=False)
    torch.testing.assert_close(out_o_raw.pred, out_o_cls.pred, atol=1e-6, rtol=0.0)

    # camera_valid=False masks plucker and fx completely.
    cam_a = _make_world_batch(bsz=1, views=2, frames=4, seed=13)
    cam_a["camera_valid"][:, :, 2] = False
    cam_b = {k: v.clone() for k, v in cam_a.items()}
    cam_b["plucker"][:, :, 2] = 99.0
    cam_b["fx"][:, :, 2] = 12.0
    with torch.no_grad():
        out_ca = model(cam_a["latents"], tau, cam_a, return_aux=False)
        out_cb = model(cam_b["latents"], tau, cam_b, return_aux=False)
    torch.testing.assert_close(out_ca.pred, out_cb.pred, atol=1e-6, rtol=0.0)


def test_diffusion_forcing_noise_and_dead_frame_gradient_invariance():
    model_indep = FactDiTWorldModel(_tiny_factdit_config(independent_view_noise=True))
    gen = torch.Generator(device="cpu").manual_seed(123)
    tau_indep = model_indep.sample_noise_levels(2, 4, 8, device="cpu", context_frames=3, generator=gen)
    assert tuple(tau_indep.shape) == (2, 4, 8)
    assert float(tau_indep.min().item()) >= 0.0 and float(tau_indep.max().item()) <= 1.0
    torch.testing.assert_close(tau_indep[:, :, :3], torch.zeros((2, 4, 3)))
    assert not torch.allclose(tau_indep[:, 0, 3:], tau_indep[:, 1, 3:])

    model_shared = FactDiTWorldModel(_tiny_factdit_config(independent_view_noise=False))
    tau_shared = model_shared.sample_noise_levels(2, 4, 8, device="cpu", context_frames=2, generator=gen)
    torch.testing.assert_close(tau_shared[:, 0], tau_shared[:, 1])

    clean = torch.randn((1, 2, 4, 4, 18, 32), dtype=torch.float32)
    eps = torch.randn_like(clean)
    torch.testing.assert_close(
        model_indep.add_noise(clean, torch.zeros((1, 2, 4)), noise=eps), clean
    )
    torch.testing.assert_close(
        model_indep.add_noise(clean, torch.ones((1, 2, 4)), noise=eps), eps
    )

    # Dead-frame loss and gradient invariance: modifying valid_frames == False frames yields IDENTICAL loss & grads.
    # Run one step first so attention/MLP weights also receive gradients.
    warmup = _make_world_batch(bsz=2, views=2, frames=4, seed=50)
    w_loss, _ = model_indep.compute_loss(warmup)
    w_loss.backward()
    with torch.no_grad():
        for p in model_indep.parameters():
            if p.grad is not None:
                p.add_(-0.02 * p.grad)

    batch_1 = _make_world_batch(bsz=2, views=2, frames=5, seed=61)
    batch_1["valid_frames"][0, 1, 2] = False
    batch_1["valid_frames"][1, :, 4] = False

    batch_2 = {k: v.clone() for k, v in batch_1.items()}
    batch_2["latents"][0, 1, 2] = 7.0
    batch_2["plucker"][0, 1, 2] = -5.0
    batch_2["delta_pitch"][0, 1, 2] = 19.0
    batch_2["latents"][1, :, 4] = -9.0
    batch_2["alive"][1, 4, :] = False
    batch_2["player_positions"][1, 4, :, :] = 9999.0

    tau_fixed = torch.full((2, 2, 5), 0.5, dtype=torch.float32)
    eps_fixed = torch.randn((2, 2, 5, 4, 18, 32), dtype=torch.float32)

    model_indep.zero_grad()
    loss_1, dict_1 = model_indep.compute_loss(batch_1, noise_levels=tau_fixed, noise=eps_fixed)
    loss_1.backward()
    grads_1 = [
        p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)
        for p in model_indep.parameters()
    ]

    model_indep.zero_grad()
    loss_2, dict_2 = model_indep.compute_loss(batch_2, noise_levels=tau_fixed, noise=eps_fixed)
    loss_2.backward()
    grads_2 = [
        p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)
        for p in model_indep.parameters()
    ]

    torch.testing.assert_close(dict_1["diffusion_loss"], dict_2["diffusion_loss"], atol=1e-6, rtol=0.0)
    torch.testing.assert_close(loss_1, loss_2, atol=1e-6, rtol=0.0)
    for g1, g2 in zip(grads_1, grads_2, strict=True):
        torch.testing.assert_close(g1, g2, atol=1e-6, rtol=0.0)

    # All-dead window produces exact 0.0 loss and zero NaNs.
    dead_batch = _make_world_batch(bsz=2, views=2, frames=4, seed=71)
    dead_batch["valid_frames"].zero_()
    model_indep.zero_grad()
    dead_loss, dead_dict = model_indep.compute_loss(dead_batch)
    assert float(dead_loss.item()) == 0.0
    assert float(dead_dict["diffusion_loss"].item()) == 0.0
    assert torch.isfinite(dead_loss)
    dead_loss.backward()
    for p in model_indep.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


@pytest.mark.slow
def test_factdit_rollout_horizons_and_stage3c_contract():
    for recon_flag in (False, True):
        model = FactDiTWorldModel(_tiny_factdit_config(recon_aux_enabled=recon_flag))
        model.eval()

        # V=1, horizon=40 (T_total=48 > 32) without causal_window cap.
        cond_48 = _make_world_batch(bsz=1, views=1, frames=48, seed=81)
        ctx_8 = cond_48["latents"][:, :, :8]
        out_40 = model.rollout(
            ctx_8,
            cond_48,
            num_steps=2,
            context_frames=8,
            horizon=40,
            generator=torch.Generator(device="cpu").manual_seed(0),
        )
        assert set(out_40.keys()) == {"latents", "telemetry", "depth", "enemy_mask"}
        assert tuple(out_40["latents"].shape) == (1, 1, 48, 4, 18, 32)
        assert torch.isfinite(out_40["latents"]).all()
        torch.testing.assert_close(out_40["latents"][:, :, :8], ctx_8.to(out_40["latents"].dtype))
        if recon_flag:
            assert tuple(out_40["depth"].shape) == (1, 1, 48, 1, 144, 256)
            assert tuple(out_40["enemy_mask"].shape) == (1, 1, 48, 144, 256)
        else:
            assert out_40["depth"] is None
            assert out_40["enemy_mask"] is None

    # V=2, horizon=120 (T_total=128 = 16s @ 8 Hz) with sliding causal_window=16.
    model_mv = FactDiTWorldModel(_tiny_factdit_config(recon_aux_enabled=False))
    model_mv.eval()
    cond_128 = _make_world_batch(bsz=1, views=2, frames=128, seed=82)
    ctx_mv = cond_128["latents"][:, :, :8]
    out_120 = model_mv.rollout(
        ctx_mv,
        cond_128,
        num_steps=2,
        context_frames=8,
        horizon=120,
        causal_window=16,
        generator=torch.Generator(device="cpu").manual_seed(1),
    )
    assert tuple(out_120["latents"].shape) == (1, 2, 128, 4, 18, 32)
    assert torch.isfinite(out_120["latents"]).all()
    torch.testing.assert_close(out_120["latents"][:, :, :8], ctx_mv.to(out_120["latents"].dtype))
    tel = out_120["telemetry"]
    assert tuple(tel["alive"].shape) == (1, 128, 10)
    assert tuple(tel["player_positions"].shape) == (1, 128, 10, 3)
    assert tuple(tel["player_hp"].shape) == (1, 128, 10)
    assert tuple(tel["bomb_planted"].shape) == (1, 128)
    assert tuple(tel["bomb_coords"].shape) == (1, 128, 3)


def test_telemetry_head_scaling_masking_and_all_dead_finiteness():
    cfg = _tiny_factdit_config(telemetry_enabled=True)
    model = FactDiTWorldModel(cfg)
    model.eval()

    batch = _make_world_batch(bsz=2, views=3, frames=6, seed=91)
    tau = torch.zeros((2, 3, 6), dtype=torch.float32)
    with torch.no_grad():
        out = model(batch["latents"], tau, batch, return_aux=True)

    assert tuple(out.telemetry_pred["alive_logits"].shape) == (2, 6, 10)
    assert tuple(out.telemetry_pred["player_positions"].shape) == (2, 6, 10, 3)
    assert tuple(out.telemetry_pred["player_hp"].shape) == (2, 6, 10)
    assert tuple(out.telemetry_pred["bomb_planted_logit"].shape) == (2, 6)
    assert tuple(out.telemetry_pred["bomb_coords"].shape) == (2, 6, 3)

    decoded = model.decode_telemetry(out.telemetry_pred)
    torch.testing.assert_close(
        decoded["player_positions"],
        out.telemetry_pred["player_positions"] * cfg.pos_scale,
    )
    torch.testing.assert_close(
        decoded["bomb_coords"],
        out.telemetry_pred["bomb_coords"] * cfg.pos_scale,
    )
    assert float(decoded["player_hp"].min().item()) >= 0.0
    assert float(decoded["player_hp"].max().item()) <= cfg.hp_scale
    assert decoded["alive"].dtype == torch.bool
    assert decoded["bomb_planted"].dtype == torch.bool

    # telemetry_valid=False zeroes telemetry loss completely.
    batch_unmatched = {k: v.clone() for k, v in batch.items()}
    batch_unmatched["telemetry_valid"] = torch.zeros(2, dtype=torch.bool)
    _, ld_unmatched = model.compute_loss(batch_unmatched)
    assert float(ld_unmatched["telemetry_loss"].item()) == 0.0

    # bomb_planted=False zeroes bomb_coords loss regardless of GT bomb_coords values.
    batch_nobomb = {k: v.clone() for k, v in batch.items()}
    batch_nobomb["bomb_planted"] = torch.zeros((2, 6), dtype=torch.bool)
    batch_nobomb["bomb_coords"] = torch.full((2, 6, 3), 12345.0)
    _, ld_nobomb = model.compute_loss(batch_nobomb)
    assert float(ld_nobomb["telemetry_bomb_coords_loss"].item()) == 0.0

    # All-dead frames -> finite zero hidden_pooled and zero telemetry loss.
    batch_dead = {k: v.clone() for k, v in batch.items()}
    batch_dead["valid_frames"].zero_()
    with torch.no_grad():
        out_dead = model(batch_dead["latents"], tau, batch_dead, return_aux=True)
    assert torch.isfinite(out_dead.hidden_pooled).all()
    torch.testing.assert_close(out_dead.hidden_pooled, torch.zeros_like(out_dead.hidden_pooled))
    _, ld_dead = model.compute_loss(batch_dead)
    assert float(ld_dead["telemetry_loss"].item()) == 0.0


def test_recon_aux_head_present_mixed_and_absent():
    # Disabled recon_aux -> depth_pred=None, mask_pred=None, zero recon losses even if tensors exist.
    model_off = FactDiTWorldModel(_tiny_factdit_config(recon_aux_enabled=False))
    b_full = _make_world_batch(bsz=2, views=2, frames=4, seed=101, with_depth=True, with_enemy_mask=True)
    out_off = model_off(b_full["latents"], torch.zeros((2, 2, 4)), b_full, return_aux=True)
    assert out_off.depth_pred is None
    assert out_off.mask_pred is None
    _, ld_off = model_off.compute_loss(b_full)
    assert float(ld_off["depth_loss"].item()) == 0.0
    assert float(ld_off["mask_loss"].item()) == 0.0

    # Enabled recon_aux -> finite losses when present; zero-padded mixed batch ignores has_depth=False items.
    model_on = FactDiTWorldModel(_tiny_factdit_config(recon_aux_enabled=True))
    tau_zero = torch.zeros((2, 2, 4), dtype=torch.float32)
    eps_zero = torch.zeros((2, 2, 4, 4, 18, 32), dtype=torch.float32)

    b_mixed_a = {k: v.clone() for k, v in b_full.items()}
    b_mixed_a["has_depth"] = torch.tensor([True, False], dtype=torch.bool)
    b_mixed_a["has_enemy_mask"] = torch.tensor([True, False], dtype=torch.bool)
    b_mixed_b = {k: v.clone() for k, v in b_mixed_a.items()}
    b_mixed_b["depth"][1] = 0.99
    b_mixed_b["enemy_mask"][1] = 1

    loss_ma, ld_ma = model_on.compute_loss(b_mixed_a, noise_levels=tau_zero, noise=eps_zero)
    loss_mb, ld_mb = model_on.compute_loss(b_mixed_b, noise_levels=tau_zero, noise=eps_zero)
    assert float(ld_ma["depth_loss"].item()) > 0.0
    assert float(ld_ma["mask_loss"].item()) > 0.0
    torch.testing.assert_close(ld_ma["depth_loss"], ld_mb["depth_loss"], atol=1e-6, rtol=0.0)
    torch.testing.assert_close(ld_ma["mask_loss"], ld_mb["mask_loss"], atol=1e-6, rtol=0.0)
    torch.testing.assert_close(loss_ma, loss_mb, atol=1e-6, rtol=0.0)

    # 1k-like batch (no depth or enemy_mask keys) -> zero depth/mask loss, finite total loss.
    b_1k = _make_world_batch(bsz=2, views=2, frames=4, seed=102, with_depth=False, with_enemy_mask=False)
    loss_1k, ld_1k = model_on.compute_loss(b_1k)
    assert torch.isfinite(loss_1k)
    assert float(ld_1k["depth_loss"].item()) == 0.0
    assert float(ld_1k["mask_loss"].item()) == 0.0


@pytest.mark.slow
def test_factdit_epsilon_rollout_bounded_and_finite():
    for schedule in ("cosine", "linear"):
        cfg_eps = FactDiTConfig(
            arch="FactDiT-TinyTest",
            hidden_dim=64,
            depth=2,
            num_heads=4,
            telemetry_hidden_dim=64,
            prediction_type="epsilon",
            noise_schedule=schedule,
        )
        model_eps = FactDiTWorldModel(cfg_eps).eval()
        cond = _make_world_batch(bsz=1, views=1, frames=12, seed=404)
        ctx = cond["latents"][:, :, :4]

        for n_steps in (1, 4, 16):
            out = model_eps.rollout(
                ctx,
                cond,
                num_steps=n_steps,
                context_frames=4,
                horizon=8,
                generator=torch.Generator(device="cpu").manual_seed(404 + n_steps),
            )
            gen = out["latents"][:, :, 4:]
            assert tuple(out["latents"].shape) == (1, 1, 12, 4, 18, 32)
            assert torch.isfinite(out["latents"]).all()
            assert float(gen.abs().max().item()) < 200.0
            for t_val in out["telemetry"].values():
                assert torch.isfinite(t_val).all()

    # Verify v_prediction continues starting rollout at tau_max = 1.0 unchanged.
    cfg_v = _tiny_factdit_config()
    model_v = FactDiTWorldModel(cfg_v).eval()
    seen_first_taus: list[float] = []
    orig_forward = model_v.forward

    def _spy_forward(latents_noisy, noise_levels, cond_dict=None, return_aux=True):
        if not return_aux and not seen_first_taus:
            seen_first_taus.append(float(noise_levels[:, :, -1].max().item()))
        return orig_forward(latents_noisy, noise_levels, cond_dict, return_aux=return_aux)

    model_v.forward = _spy_forward  # type: ignore[method-assign]
    cond_v = _make_world_batch(bsz=1, views=1, frames=6, seed=405)
    out_v = model_v.rollout(
        cond_v["latents"][:, :, :2],
        cond_v,
        num_steps=4,
        context_frames=2,
        horizon=4,
        generator=torch.Generator(device="cpu").manual_seed(0),
    )
    assert torch.isfinite(out_v["latents"]).all()
    assert seen_first_taus == [pytest.approx(1.0)]


def test_factdit_masked_nan_isolation_and_weapon_2d_broadcast():
    cfg = _tiny_factdit_config(recon_aux_enabled=True)
    model = FactDiTWorldModel(cfg)

    # Warm up one step so AdaLN gates open and all attention/MLP params receive gradients.
    warmup = _make_world_batch(bsz=2, views=3, frames=6, seed=500, with_depth=True, with_enemy_mask=True)
    w_loss, _ = model.compute_loss(warmup)
    w_loss.backward()
    with torch.no_grad():
        for p in model.parameters():
            if p.grad is not None:
                p.add_(-0.02 * p.grad)

    batch = _make_world_batch(
        bsz=2,
        views=3,
        frames=6,
        seed=501,
        with_depth=True,
        with_enemy_mask=True,
        latents_dtype=torch.float32,
    )
    batch["depth"] = batch["depth"].to(torch.float32)
    batch["enemy_mask"] = batch["enemy_mask"].to(torch.float32)

    # Inject NaNs into every masked-out field across camera_valid, valid_frames, alive,
    # bomb_planted, telemetry_valid, has_depth, and has_enemy_mask.
    batch["camera_valid"][0, 0, 1] = False
    batch["fx"][0, 0, 1] = float("nan")
    batch["plucker"][0, 0, 1] = float("nan")

    batch["valid_frames"][0, 1, 2] = False
    batch["valid_frames"][1, :, 4] = False
    for dead_sl in ((0, 1, 2), (1, slice(None), 4)):
        batch["latents"][dead_sl] = float("nan")
        batch["delta_pitch"][dead_sl] = float("nan")
        batch["delta_yaw"][dead_sl] = float("nan")
        batch["fx"][dead_sl] = float("nan")
        batch["is_scoped"][dead_sl] = True
        batch["buttons"][dead_sl] = float("nan")
        batch["plucker"][dead_sl] = float("nan")
        batch["depth"][dead_sl] = float("nan")
        batch["enemy_mask"][dead_sl] = float("nan")

    batch["alive"][0, 2, 3] = False
    batch["player_positions"][0, 2, 3] = float("nan")
    batch["player_hp"][0, 2, 3] = float("nan")

    batch["bomb_planted"][0, 1] = False
    batch["bomb_coords"][0, 1] = float("nan")

    batch["telemetry_valid"][1] = False
    batch["player_positions"][1] = float("nan")
    batch["player_hp"][1] = float("nan")
    batch["bomb_coords"][1] = float("nan")

    batch["has_depth"][1] = False
    batch["depth"][1] = float("nan")
    batch["has_enemy_mask"][1] = False
    batch["enemy_mask"][1] = float("nan")

    tau = model.sample_noise_levels(2, 3, 6, device="cpu")
    tau[0, 1, 2] = float("nan")
    tau[1, :, 4] = float("nan")
    eps = torch.randn_like(batch["latents"])
    eps[0, 1, 2] = float("nan")
    eps[1, :, 4] = float("nan")

    model.eval()
    with torch.no_grad():
        latents_in = batch["latents"].clone()
        out = model(latents_in, tau, batch, return_aux=True)
    assert torch.isfinite(out.pred).all()
    assert torch.isfinite(out.hidden_pooled).all()
    assert torch.isfinite(out.depth_pred).all()
    assert torch.isfinite(out.mask_pred).all()
    for t_val in out.telemetry_pred.values():
        assert torch.isfinite(t_val).all()

    model.train()
    model.zero_grad()
    loss, loss_dict = model.compute_loss(batch, noise_levels=tau, noise=eps)
    assert torch.isfinite(loss)
    for k, v in loss_dict.items():
        assert torch.isfinite(v), f"Non-finite {k}: {v}"

    loss.backward()
    nonzero_grads = 0
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name}"
        if p.grad.abs().sum().item() > 0.0:
            nonzero_grads += 1
    assert nonzero_grads > 0

    # Verify 2D (B, T) weapon_select and weapon_class broadcast cleanly to (B, V, T).
    model.eval()
    b_w3 = _make_world_batch(bsz=2, views=3, frames=5, seed=502)
    w_2d = torch.randint(0, 44, (2, 5), dtype=torch.int64)
    b_w3["weapon_select"] = w_2d.unsqueeze(1).expand(2, 3, 5).clone()
    b_w2 = {k: v.clone() for k, v in b_w3.items()}
    b_w2["weapon_select"] = w_2d
    tau_w = torch.full((2, 3, 5), 0.25, dtype=torch.float32)
    with torch.no_grad():
        out_w3 = model(b_w3["latents"], tau_w, b_w3, return_aux=False)
        out_w2 = model(b_w2["latents"], tau_w, b_w2, return_aux=False)
    torch.testing.assert_close(out_w3.pred, out_w2.pred, atol=1e-6, rtol=0.0)

    b_wc2 = {k: v.clone() for k, v in b_w3.items()}
    b_wc2["weapon_class"] = w_2d
    with torch.no_grad():
        out_wc2 = model(b_wc2["latents"], tau_w, b_wc2, return_aux=False)
    torch.testing.assert_close(out_w3.pred, out_wc2.pred, atol=1e-6, rtol=0.0)


# ---------------------------------------------------------------------------
# Milestone 3 (m3_train_colab): Training Loop, CLI, Preemption/Resume, & Colab
# ---------------------------------------------------------------------------


def _load_train_world_cli_module():
    spec = importlib.util.spec_from_file_location(
        "train_world_cli_mod", REPO_ROOT / "scripts" / "train_world.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["train_world_cli_mod"] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_m3_dataset_dir(
    root: Path,
    *,
    num_rounds: int = 4,
    v: int = 4,
    t: int = 4,
    seed: int = 0,
    with_depth: bool = True,
    with_enemy_mask: bool = True,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for r_idx in range(num_rounds):
        match_id = f"m{r_idx // 2}"
        round_idx = (r_idx % 2) + 1
        shard = _make_canonical_shard(
            n=1,
            v=v,
            t=t,
            seed=seed + r_idx * 17,
            with_depth=with_depth,
            with_enemy_mask=with_enemy_mask,
        )
        rel = f"match={match_id}/shard_{r_idx:05d}.pt"
        save_world_latent_shard(shard, root / rel)
        rows.append(
            {
                "shard_file": rel,
                "shard_dir": rel,
                "index_in_shard": 0,
                "match_id": match_id,
                "round_idx": round_idx,
                "num_views": v,
                "num_frames": t,
                "is_covisible": bool(r_idx % 2 == 0),
                "covisible_pov_mask": 0b11 if (r_idx % 2 == 0) else 0,
            }
        )
    pd.DataFrame(rows).to_parquet(root / "manifest.parquet", index=False)
    return root


def _tiny_world_yaml_dict(*, recon_aux_enabled: bool = True) -> dict[str, object]:
    return {
        "data": {
            "plucker_height": 18,
            "plucker_width": 32,
            "plucker_origin_scale": 1000.0,
            "covisible_oversample_ratio": 0.5,
            "shard_cache_size": 4,
        },
        "model": {
            "arch": "FactDiT-TinyTest",
            "latent_channels": 4,
            "latent_height": 18,
            "latent_width": 32,
            "patch_size": 2,
            "plucker_channels": 6,
            "num_buttons": 12,
            "num_weapons": 44,
            "hidden_dim": 64,
            "depth": 2,
            "num_heads": 4,
            "mlp_ratio": 2.0,
            "dropout": 0.0,
            "pos_scale": 2500.0,
            "hp_scale": 100.0,
            "diffusion_forcing": {
                "prediction_type": "v_prediction",
                "noise_schedule": "cosine",
                "independent_view_noise": True,
                "context_noise_level": 0.0,
            },
            "telemetry_head": {
                "enabled": True,
                "num_players": 10,
                "pos_dim": 3,
                "hidden_dim": 64,
                "loss_weight": 0.1,
            },
            "recon_aux": {
                "enabled": recon_aux_enabled,
                "depth_loss_weight": 0.05,
                "mask_loss_weight": 0.05,
                "output_height": 144,
                "output_width": 256,
            },
        },
        "training": {
            "stage": "smoke_recon",
            "num_views": 4,
            "batch_size": 2,
            "num_workers": 0,
            "lr": 1.0e-3,
            "weight_decay": 0.01,
            "grad_clip": 1.0,
            "precision": "bf16",
            "save_every_seconds": 900.0,
            "keep_last_checkpoints": 3,
            "drive_mirror_root": "/content/drive/MyDrive/cs2rl/stage3",
            "stages": {
                "smoke_recon": {
                    "num_views": 4,
                    "batch_size": 2,
                    "max_steps": 4,
                    "unmatched_round": False,
                    "recon_aux_enabled": recon_aux_enabled,
                },
                "stage3a": {
                    "num_views": 1,
                    "expand_views": True,
                    "batch_size": 2,
                    "epochs": 1,
                    "unmatched_round": False,
                    "covisible_oversample_ratio": 0.0,
                    "recon_aux_enabled": False,
                },
                "stage3b_synced": {
                    "num_views": 4,
                    "batch_size": 4,
                    "epochs": 1,
                    "unmatched_round": False,
                    "covisible_oversample_ratio": 0.5,
                    "recon_aux_enabled": False,
                },
                "stage3b_unmatched": {
                    "num_views": 4,
                    "batch_size": 4,
                    "epochs": 1,
                    "unmatched_round": True,
                    "covisible_oversample_ratio": 0.5,
                    "recon_aux_enabled": False,
                },
            },
        },
    }


def test_train_world_device_guard_and_cli_defaults() -> None:
    from cs2rl.train.train_world import resolve_device, resolve_mirror_dir, resolve_precision

    cli_mod = _load_train_world_cli_module()
    parser = cli_mod.build_arg_parser()
    args = parser.parse_args(["--data-dir", "d", "--run-dir", "r"])
    assert args.device == "cpu"
    assert args.allow_mps is False
    assert args.allow_unsafe_pickle is False
    assert args.log_every_steps == 10

    args_alias = parser.parse_args(["--data-dir", "d", "--run-dir", "r", "--log-every", "1"])
    assert args_alias.log_every_steps == 1

    with pytest.raises(ValueError, match="Apple MPS GPU is prohibited"):
        resolve_device("mps", allow_mps=False)
    assert resolve_device("cpu") == torch.device("cpu")
    assert resolve_precision("bf16", torch.device("cpu")) == ("fp32", None, False)

    cfg = _tiny_world_yaml_dict()
    assert resolve_mirror_dir(None, cfg) is None
    if not Path("/content/drive/MyDrive").is_dir():
        assert resolve_mirror_dir("auto", cfg) is None


@pytest.mark.slow
def test_train_world_smoke_recon_finite_loss_grads_and_val_best_pt(tmp_path: Path) -> None:
    from cs2rl.train.train_world import train

    train_dir = _make_m3_dataset_dir(tmp_path / "train_shards", num_rounds=4, v=4, t=4, seed=10)
    val_dir = _make_m3_dataset_dir(tmp_path / "val_shards", num_rounds=2, v=4, t=4, seed=200)
    run_dir = tmp_path / "run_smoke"
    mirror_dir = tmp_path / "mirror_smoke"
    cfg = _tiny_world_yaml_dict(recon_aux_enabled=True)

    # Default allow_unsafe_pickle=False must refuse protocol-4 shards.
    with pytest.raises(pickle.UnpicklingError):
        train(
            cfg,
            data_dir=train_dir,
            run_dir=run_dir,
            stage="smoke_recon",
            device="cpu",
            max_steps=1,
            num_workers=0,
        )

    summary = train(
        cfg,
        data_dir=train_dir,
        val_data_dir=val_dir,
        run_dir=run_dir,
        mirror_dir=mirror_dir,
        stage="smoke_recon",
        device="cpu",
        max_steps=3,
        batch_size=2,
        num_workers=0,
        val_every_steps=1,
        log_every_steps=1,
        allow_unsafe_pickle=True,
        seed=5,
    )
    assert summary["global_step"] == 3
    assert summary["preempted"] is False
    assert summary["precision"] == "fp32"
    assert np.isfinite(summary["final_metrics"]["train_loss"])
    assert np.isfinite(summary["final_metrics"]["val_loss"])
    assert (run_dir / "best.pt").exists()
    assert (run_dir / "latest.pt").exists()
    assert (mirror_dir / "best.pt").exists()
    assert (mirror_dir / "latest.pt").exists()
    assert (run_dir / "metrics.jsonl").exists()

    lines = [
        json.loads(line)
        for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    steps = [int(rec["step"]) for rec in lines]
    assert steps == [1, 2, 3]


def test_train_world_stage3a_expand_views_and_stage3b_unmatched_round_mixing(tmp_path: Path) -> None:
    from cs2rl.train.train_world import RoundMixingBatchSampler, build_train_dataloader, train

    data_dir = _make_m3_dataset_dir(
        tmp_path / "shards_8rounds",
        num_rounds=8,
        v=4,
        t=4,
        seed=30,
        with_depth=False,
        with_enemy_mask=False,
    )
    cfg = _tiny_world_yaml_dict(recon_aux_enabled=False)

    # Stage 3a with V=1 expand_views=True reusing multi-POV shards.
    s3a = train(
        cfg,
        data_dir=data_dir,
        run_dir=tmp_path / "run_3a",
        stage="stage3a",
        device="cpu",
        max_steps=2,
        batch_size=2,
        num_workers=0,
        allow_unsafe_pickle=True,
        seed=3,
    )
    assert s3a["global_step"] == 2
    assert np.isfinite(s3a["final_metrics"]["train_loss"])

    # Stage 3b synced vs unmatched parity under identical seed and batch_size=4.
    ds_sync, loader_sync, bs_sync = build_train_dataloader(
        data_dir,
        num_views=4,
        unmatched_round=False,
        covisible_oversample_ratio=0.5,
        batch_size=4,
        num_workers=0,
        allow_unsafe_pickle=True,
        seed=7,
    )
    ds_unm, loader_unm, bs_unm = build_train_dataloader(
        data_dir,
        num_views=4,
        unmatched_round=True,
        covisible_oversample_ratio=0.5,
        batch_size=4,
        num_workers=0,
        allow_unsafe_pickle=True,
        seed=7,
    )
    assert list(bs_sync) == list(bs_unm)

    batch_sync = next(iter(loader_sync))
    batch_unm = next(iter(loader_unm))
    assert batch_sync["telemetry_valid"].tolist() == [True, True, True, True]
    assert batch_unm["telemetry_valid"].tolist() == [False, False, False, False]
    assert batch_unm["is_covisible"].tolist() == [False, False, False, False]

    # Every batch in unmatched mode has B >= 2 and 4 distinct (match_id, round_idx) entries.
    pairs = list(zip(batch_unm["match_id"], batch_unm["round_idx"].tolist()))
    assert len(set(pairs)) == 4

    # View 0 of unmatched matches view 0 of synced; views 1..3 come from other items and have
    # zero self-anchored ray moments at t=0.
    torch.testing.assert_close(batch_unm["latents"][:, 0], batch_sync["latents"][:, 0])
    for v_idx in range(1, 4):
        for b_idx in range(4):
            src_b = (b_idx + v_idx) % 4
            torch.testing.assert_close(
                batch_unm["latents"][b_idx, v_idx],
                batch_sync["latents"][src_b, v_idx],
            )
            torch.testing.assert_close(
                batch_unm["plucker"][b_idx, v_idx, 0, 3:6],
                torch.zeros((3, 18, 32)),
                atol=1e-5,
                rtol=0.0,
            )

    # Trailing 1-item tail drop and < 2 rounds ValueError checks.
    tail_manifest = pd.DataFrame(
        [
            {"match_id": "a", "round_idx": 1},
            {"match_id": "a", "round_idx": 2},
            {"match_id": "b", "round_idx": 1},
            {"match_id": "b", "round_idx": 2},
            {"match_id": "a", "round_idx": 1},
        ]
    )
    tail_sampler = RoundMixingBatchSampler(
        list(range(5)),
        tail_manifest,
        batch_size=4,
        min_batch_size=2,
        require_distinct_rounds=True,
    )
    assert len(tail_sampler) == 1
    batches_tail = list(tail_sampler)
    assert len(batches_tail) == 1 and len(batches_tail[0]) == 4

    one_round_manifest = pd.DataFrame(
        [{"match_id": "a", "round_idx": 1}, {"match_id": "a", "round_idx": 1}]
    )
    with pytest.raises(ValueError, match=">= 2 distinct"):
        RoundMixingBatchSampler(
            [0, 1],
            one_round_manifest,
            batch_size=2,
            min_batch_size=2,
            require_distinct_rounds=True,
        )


@pytest.mark.slow
def test_train_world_sigterm_preemption_and_resume_auto_exact_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import signal

    from cs2rl.train.train_world import train

    train_dir = _make_m3_dataset_dir(tmp_path / "train_p", num_rounds=4, v=4, t=4, seed=40)
    val_dir = _make_m3_dataset_dir(tmp_path / "val_p", num_rounds=2, v=4, t=4, seed=400)
    cfg = _tiny_world_yaml_dict(recon_aux_enabled=True)

    ref_dir = tmp_path / "ref_run"
    summary_ref = train(
        cfg,
        data_dir=train_dir,
        val_data_dir=val_dir,
        run_dir=ref_dir,
        stage="smoke_recon",
        device="cpu",
        max_steps=4,
        batch_size=2,
        num_workers=0,
        val_every_steps=4,
        log_every_steps=1,
        allow_unsafe_pickle=True,
        seed=11,
    )
    assert summary_ref["global_step"] == 4

    prev_term_handler = signal.getsignal(signal.SIGTERM)
    orig_compute_loss = FactDiTWorldModel.compute_loss
    call_count = {"n": 0}

    def _compute_loss_and_sigterm(self, batch, noise_levels=None, noise=None):
        out = orig_compute_loss(self, batch, noise_levels=noise_levels, noise=noise)
        if self.training:
            call_count["n"] += 1
            if call_count["n"] == 2:
                os.kill(os.getpid(), signal.SIGTERM)
        return out

    preempt_dir = tmp_path / "preempt_run"
    mirror_dir = tmp_path / "mirror_preempt"
    monkeypatch.setattr(FactDiTWorldModel, "compute_loss", _compute_loss_and_sigterm)
    summary1 = train(
        cfg,
        data_dir=train_dir,
        val_data_dir=val_dir,
        run_dir=preempt_dir,
        mirror_dir=mirror_dir,
        stage="smoke_recon",
        device="cpu",
        max_steps=4,
        batch_size=2,
        num_workers=0,
        val_every_steps=4,
        log_every_steps=1,
        allow_unsafe_pickle=True,
        seed=11,
    )
    monkeypatch.setattr(FactDiTWorldModel, "compute_loss", orig_compute_loss)

    assert signal.getsignal(signal.SIGTERM) == prev_term_handler
    assert summary1["preempted"] is True
    assert summary1["global_step"] == 2
    assert (mirror_dir / "latest.pt").exists()

    # Resume into a brand-new run_dir pointing at the same mirror_dir (simulating fresh Colab VM).
    fresh_vm_dir = tmp_path / "fresh_vm_run"
    summary2 = train(
        cfg,
        data_dir=train_dir,
        val_data_dir=val_dir,
        run_dir=fresh_vm_dir,
        mirror_dir=mirror_dir,
        stage="smoke_recon",
        resume="auto",
        device="cpu",
        max_steps=4,
        batch_size=2,
        num_workers=0,
        val_every_steps=4,
        log_every_steps=1,
        allow_unsafe_pickle=True,
        seed=11,
    )
    assert summary2["preempted"] is False
    assert summary2["global_step"] == 4
    assert summary2["best_metric"] == pytest.approx(summary_ref["best_metric"], rel=1e-6, abs=1e-6)

    ref_ckpt = torch.load(ref_dir / "latest.pt", map_location="cpu", weights_only=False)
    resumed_ckpt = torch.load(fresh_vm_dir / "latest.pt", map_location="cpu", weights_only=False)
    for k, v_ref in ref_ckpt["model"].items():
        torch.testing.assert_close(resumed_ckpt["model"][k], v_ref, atol=1e-6, rtol=1e-6)


def test_train_world_cli_main_smoke(tmp_path: Path) -> None:
    cli_mod = _load_train_world_cli_module()
    data_dir = _make_m3_dataset_dir(tmp_path / "cli_data", num_rounds=2, v=4, t=4, seed=99)
    cfg_path = tmp_path / "tiny_world.yaml"
    cfg_path.write_text(yaml.safe_dump(_tiny_world_yaml_dict(recon_aux_enabled=True)), encoding="utf-8")
    run_dir = tmp_path / "cli_run"

    summary = cli_mod.main(
        [
            "--config",
            str(cfg_path),
            "--stage",
            "smoke_recon",
            "--data-dir",
            str(data_dir),
            "--run-dir",
            str(run_dir),
            "--device",
            "cpu",
            "--max-steps",
            "1",
            "--num-workers",
            "0",
            "--log-every",
            "1",
            "--allow-unsafe-pickle",
        ]
    )
    assert summary["global_step"] == 1
    assert (run_dir / "latest.pt").exists()
    assert (run_dir / "metrics.jsonl").exists()


def _write_mock_colab_bin(
    path: Path,
    log_file: Path,
    captured_dir: Path,
    *,
    drive_mounted: bool = False,
    produce_bundle: bool = True,
    omit_eval_in_bundle: bool = False,
    exec_sleep_sec: float = 0.0,
) -> Path:
    import stat

    captured_dir.mkdir(parents=True, exist_ok=True)
    script = f"""#!{sys.executable}
import io
import json
import os
import pathlib
import sys
import tarfile
import time

log_path = pathlib.Path({str(log_file)!r})
cap_dir = pathlib.Path({str(captured_dir)!r})
args = sys.argv[1:]
with open(log_path, "a", encoding="utf-8") as fh:
    fh.write(json.dumps(args) + "\\n")

# Strip global flags before subcommand
i = 0
while i < len(args) and args[i].startswith("-"):
    if args[i] in ("--config", "-c", "--auth"):
        i += 2
    else:
        i += 1
subcmd = args[i] if i < len(args) else ""
rest = args[i + 1:]

if subcmd == "exec":
    f_path = None
    for idx, tok in enumerate(rest):
        if tok in ("-f", "--file") and idx + 1 < len(rest):
            f_path = pathlib.Path(rest[idx + 1])
            break
    if f_path is not None and f_path.exists():
        content = f_path.read_text(encoding="utf-8")
        idx_n = len(list(cap_dir.glob("exec_*.py")))
        (cap_dir / f"exec_{{idx_n}}.py").write_text(content, encoding="utf-8")
        if "DRIVE_STATUS=" in content:
            print("DRIVE_STATUS=MOUNTED" if {drive_mounted!r} else "DRIVE_STATUS=UNMOUNTED")
        elif {exec_sleep_sec!r} > 0:
            time.sleep({exec_sleep_sec!r})
elif subcmd == "download":
    local_dst = pathlib.Path(rest[-1])
    local_dst.parent.mkdir(parents=True, exist_ok=True)
    if {produce_bundle!r}:
        with tarfile.open(local_dst, "w:gz") as tf:
            def _add_bytes(arcname: str, data: bytes) -> None:
                info = tarfile.TarInfo(name=arcname)
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
            _add_bytes("runs/smoke_recon/latest.pt", b"ckpt-bytes")
            _add_bytes("runs/stage3a/latest.pt", b"ckpt-3a-bytes")
            if not {omit_eval_in_bundle!r}:
                _add_bytes(
                    "runs/smoke_recon/eval_smoke.json",
                    json.dumps({{"motion_epe": 0.1, "reprojection_iou": 0.5}}).encode("utf-8"),
                )
    else:
        sys.exit(2)
"""
    path.write_text(script, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


@pytest.mark.slow
def test_colab_run_syntax_help_and_dry_run(tmp_path: Path) -> None:
    import os
    import subprocess

    script = REPO_ROOT / "scripts" / "colab_run.sh"
    res_n = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
    assert res_n.returncode == 0, res_n.stderr

    res_h = subprocess.run(["bash", str(script), "--help"], capture_output=True, text=True)
    assert res_h.returncode == 0, res_h.stderr
    for flag in (
        "--gpu",
        "--session",
        "--mode",
        "--stage",
        "--mirror-mode",
        "--require-drive",
        "--local-mirror-dir",
        "--max-runtime-sec",
        "--idle-timeout-sec",
        "--keep-session",
        "--dry-run",
        "--resume",
    ):
        assert flag in res_h.stdout

    call_log = tmp_path / "calls.jsonl"
    mock_bin = _write_mock_colab_bin(tmp_path / "mock_colab", call_log, tmp_path / "cap")
    env = dict(os.environ, COLAB_BIN=str(mock_bin))
    res_dry = subprocess.run(
        [
            "bash",
            str(script),
            "--mode",
            "smoke",
            "--gpu",
            "A100",
            "--session",
            "dry-sess",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert res_dry.returncode == 0, res_dry.stderr
    assert not call_log.exists()
    for needle in (
        "new -s dry-sess --gpu A100",
        "--timeout 0",
        "pack_latents.py",
        "--eval-window-frames 128",
        "train_world.py",
        "--resume auto",
        "cs2rl.eval.offline_world",
        "stop -s dry-sess",
    ):
        assert needle in res_dry.stdout

    bad_gpu = subprocess.run(
        ["bash", str(script), "--gpu", "INVALID", "--dry-run"],
        capture_output=True,
        text=True,
        env=env,
    )
    assert bad_gpu.returncode != 0

    bad_combo = subprocess.run(
        ["bash", str(script), "--require-drive", "--mirror-mode", "download", "--dry-run"],
        capture_output=True,
        text=True,
        env=env,
    )
    assert bad_combo.returncode != 0


@pytest.mark.slow
def test_colab_run_mock_drive_missing_hard_error(tmp_path: Path) -> None:
    import os
    import subprocess

    script = REPO_ROOT / "scripts" / "colab_run.sh"
    call_log = tmp_path / "calls.jsonl"
    mock_bin = _write_mock_colab_bin(
        tmp_path / "mock_colab", call_log, tmp_path / "cap", drive_mounted=False
    )
    env = dict(os.environ, COLAB_BIN=str(mock_bin))
    res = subprocess.run(
        [
            "bash",
            str(script),
            "--mode",
            "smoke",
            "--session",
            "drive-fail",
            "--mirror-mode",
            "drive",
            "--drive-wait-sec",
            "1",
            "--require-drive",
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert res.returncode != 0
    combined = res.stdout + res.stderr
    assert "drivemount -s drive-fail" in combined

    calls = [json.loads(line) for line in call_log.read_text(encoding="utf-8").splitlines()]
    subcmds = [c[0] for c in calls]
    assert "drivemount" not in subcmds
    assert ["stop", "-s", "drive-fail"] in calls


@pytest.mark.slow
def test_colab_run_mock_download_fallback_smoke_and_upload_on_resume(tmp_path: Path) -> None:
    import os
    import subprocess

    script = REPO_ROOT / "scripts" / "colab_run.sh"
    call_log = tmp_path / "calls.jsonl"
    cap_dir = tmp_path / "cap"
    mirror_dir = tmp_path / "mirror_out"
    mock_bin = _write_mock_colab_bin(
        tmp_path / "mock_colab", call_log, cap_dir, drive_mounted=False, produce_bundle=True
    )
    env = dict(os.environ, COLAB_BIN=str(mock_bin))

    res = subprocess.run(
        [
            "bash",
            str(script),
            "--mode",
            "smoke",
            "--gpu",
            "L4",
            "--session",
            "dl-smoke",
            "--mirror-mode",
            "auto",
            "--local-mirror-dir",
            str(mirror_dir),
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert res.returncode == 0, res.stderr

    calls = [json.loads(line) for line in call_log.read_text(encoding="utf-8").splitlines()]
    subcmds = [c[0] for c in calls]
    assert "new" in subcmds
    assert "upload" in subcmds
    assert "install" in subcmds
    assert "exec" in subcmds
    assert "download" in subcmds
    assert "stop" in subcmds
    assert any(c[0] == "exec" and "--timeout" in c and "0" in c for c in calls)

    runner_texts = [p.read_text(encoding="utf-8") for p in sorted(cap_dir.glob("exec_*.py"))]
    combined_runner = "\n".join(runner_texts)
    for token in (
        "pack_latents.py",
        "--window-frames",
        "32",
        "--eval-window-frames",
        "128",
        "train_world.py",
        "SIGTERM",
        "--resume",
        "auto",
        "cs2rl.eval.offline_world",
        "--dry-run",
        "max_runtime_sec",
    ):
        assert token in combined_runner

    assert (mirror_dir / "runs" / "smoke_recon" / "latest.pt").is_file()
    assert (mirror_dir / "runs" / "smoke_recon" / "eval_smoke.json").is_file()
    assert (mirror_dir / "cs2rl_mirror_bundle.tar.gz").is_file()

    # Verify upload-on-resume when local mirror bundle exists.
    call_log.unlink()
    res_resume = subprocess.run(
        [
            "bash",
            str(script),
            "--mode",
            "train",
            "--stage",
            "stage3a",
            "--session",
            "dl-resume",
            "--mirror-mode",
            "download",
            "--local-mirror-dir",
            str(mirror_dir),
            "--resume",
            "auto",
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert res_resume.returncode == 0, res_resume.stderr
    resume_calls = [json.loads(line) for line in call_log.read_text(encoding="utf-8").splitlines()]
    assert any(
        c[0] == "upload" and "/content/cs2rl_mirror_bundle_in.tar.gz" in c
        for c in resume_calls
    )


@pytest.mark.slow
def test_colab_run_mock_missing_download_mirror_hard_error(tmp_path: Path) -> None:
    import os
    import subprocess

    script = REPO_ROOT / "scripts" / "colab_run.sh"
    call_log = tmp_path / "calls.jsonl"
    mock_bin = _write_mock_colab_bin(
        tmp_path / "mock_colab",
        call_log,
        tmp_path / "cap",
        drive_mounted=False,
        produce_bundle=True,
        omit_eval_in_bundle=True,
    )
    env = dict(os.environ, COLAB_BIN=str(mock_bin))
    res = subprocess.run(
        [
            "bash",
            str(script),
            "--mode",
            "smoke",
            "--session",
            "dl-missing",
            "--mirror-mode",
            "download",
            "--local-mirror-dir",
            str(tmp_path / "mirror_missing"),
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert res.returncode != 0
    calls = [json.loads(line) for line in call_log.read_text(encoding="utf-8").splitlines()]
    assert ["stop", "-s", "dl-missing"] in calls


@pytest.mark.slow
def test_colab_run_mock_keep_session_and_sigterm_cleanup(tmp_path: Path) -> None:
    import os
    import signal
    import subprocess
    import time

    script = REPO_ROOT / "scripts" / "colab_run.sh"
    call_log_keep = tmp_path / "calls_keep.jsonl"
    mock_keep = _write_mock_colab_bin(
        tmp_path / "mock_keep", call_log_keep, tmp_path / "cap_keep", drive_mounted=False
    )
    res_keep = subprocess.run(
        [
            "bash",
            str(script),
            "--mode",
            "smoke",
            "--session",
            "keep-sess",
            "--mirror-mode",
            "download",
            "--local-mirror-dir",
            str(tmp_path / "mirror_keep"),
            "--keep-session",
        ],
        capture_output=True,
        text=True,
        env=dict(os.environ, COLAB_BIN=str(mock_keep)),
    )
    assert res_keep.returncode == 0, res_keep.stderr
    keep_calls = [json.loads(line) for line in call_log_keep.read_text(encoding="utf-8").splitlines()]
    assert not any(c[0] == "stop" for c in keep_calls)

    # SIGTERM while remote exec is running must trigger cleanup `colab stop`.
    call_log_sig = tmp_path / "calls_sig.jsonl"
    mock_sig = _write_mock_colab_bin(
        tmp_path / "mock_sig",
        call_log_sig,
        tmp_path / "cap_sig",
        drive_mounted=False,
        exec_sleep_sec=10.0,
    )
    proc = subprocess.Popen(
        [
            "bash",
            str(script),
            "--mode",
            "smoke",
            "--session",
            "sig-sess",
            "--mirror-mode",
            "download",
            "--local-mirror-dir",
            str(tmp_path / "mirror_sig"),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=dict(os.environ, COLAB_BIN=str(mock_sig)),
    )
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        if call_log_sig.exists() and "exec" in call_log_sig.read_text(encoding="utf-8"):
            # Give exec time to enter setup/runner sleep
            lines = call_log_sig.read_text(encoding="utf-8").splitlines()
            if sum(1 for ln in lines if '"exec"' in ln) >= 2:
                break
        time.sleep(0.1)
    proc.send_signal(signal.SIGTERM)
    proc.wait(timeout=10.0)
    sig_calls = [json.loads(line) for line in call_log_sig.read_text(encoding="utf-8").splitlines()]
    assert ["stop", "-s", "sig-sess"] in sig_calls


def _make_skewed_m3_dataset_dir(
    root: Path,
    round_specs: list[tuple[str, int, int]],
    *,
    v: int = 4,
    t: int = 4,
    seed: int = 0,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    idx = 0
    for match_id, round_idx, count in round_specs:
        for _ in range(count):
            shard = _make_canonical_shard(
                n=1,
                v=v,
                t=t,
                seed=seed + idx * 13,
                with_depth=False,
                with_enemy_mask=False,
            )
            rel = f"match={match_id}/shard_{idx:05d}.pt"
            save_world_latent_shard(shard, root / rel)
            rows.append(
                {
                    "shard_file": rel,
                    "shard_dir": rel,
                    "index_in_shard": 0,
                    "match_id": match_id,
                    "round_idx": round_idx,
                    "num_views": v,
                    "num_frames": t,
                    "is_covisible": bool(idx % 3 == 0),
                    "covisible_pov_mask": 0b11 if (idx % 3 == 0) else 0,
                }
            )
            idx += 1
    pd.DataFrame(rows).to_parquet(root / "manifest.parquet", index=False)
    return root


def test_round_mixing_batch_sampler_skewed_replacement_and_stage3b_parity(tmp_path: Path) -> None:
    from cs2rl.data.world_dataset import CoVisibleWeightedSampler
    from cs2rl.train.train_world import (
        RoundMixingBatchSampler,
        _extract_round_keys,
        build_train_dataloader,
    )

    # 1. Skewed 3 rounds (12/2/2) with batch_size=4 and 4 rounds (12/2/2/2) with batch_size=4.
    for specs in (
        [("m0", 1, 12), ("m0", 2, 2), ("m1", 1, 2)],
        [("m0", 1, 12), ("m0", 2, 2), ("m1", 1, 2), ("m1", 2, 2)],
    ):
        rows = []
        for mid, ridx, cnt in specs:
            for c_i in range(cnt):
                rows.append({"match_id": mid, "round_idx": ridx, "is_covisible": (c_i % 2 == 0)})
        mf = pd.DataFrame(rows)
        rk = _extract_round_keys(mf)
        base = CoVisibleWeightedSampler(
            mf["is_covisible"].to_numpy(), target_covisible_ratio=0.5, replacement=True, seed=7
        )
        sampler = RoundMixingBatchSampler(
            base,
            mf,
            batch_size=4,
            min_batch_size=2,
            require_distinct_rounds=True,
        )
        for ep in range(4):
            sampler.set_epoch(ep)
            batches = list(sampler)
            assert len(sampler) == len(batches)
            assert len(batches) >= 1
            for b in batches:
                assert len(b) >= 2
                assert len({rk[i] for i in b}) == len(b)

    # 2. Balanced 4x4 dataset under CoVisibleWeightedSampler(replacement=True, ratio=0.5).
    bal_rows = []
    for r_i in range(4):
        for w_i in range(4):
            bal_rows.append({"match_id": "m0", "round_idx": r_i + 1, "is_covisible": (w_i == 0)})
    bal_mf = pd.DataFrame(bal_rows)
    bal_rk = _extract_round_keys(bal_mf)
    bal_base = CoVisibleWeightedSampler(
        bal_mf["is_covisible"].to_numpy(), target_covisible_ratio=0.5, replacement=True, seed=7
    )
    bal_sampler = RoundMixingBatchSampler(
        bal_base, bal_mf, batch_size=4, min_batch_size=2, require_distinct_rounds=True
    )
    for ep in range(6):
        bal_sampler.set_epoch(ep)
        batches = list(bal_sampler)
        assert len(bal_sampler) == len(batches)
        for b in batches:
            assert len(b) >= 2
            assert len({bal_rk[i] for i in b}) == len(b)

    # 3. Single-round replacement collapse fallback yields >= 2 distinct rounds.
    class _SingleRoundCollapseSampler(torch.utils.data.Sampler[int]):
        def __len__(self) -> int:
            return 16

        def __iter__(self):
            return iter([0] * 16)

    collapse_sampler = RoundMixingBatchSampler(
        _SingleRoundCollapseSampler(),
        bal_mf,
        batch_size=4,
        min_batch_size=2,
        require_distinct_rounds=True,
    )
    c_batches = list(collapse_sampler)
    assert len(collapse_sampler) == len(c_batches) == 1
    assert len(c_batches[0]) == 4
    assert len({bal_rk[i] for i in c_batches[0]}) == 4

    # 4. Stage 3b synced vs unmatched batch parity at BOTH ratio=0.5 and ratio=0.0 on skewed data.
    skew_dir = _make_skewed_m3_dataset_dir(
        tmp_path / "skew_shards",
        [("m0", 1, 12), ("m0", 2, 2), ("m1", 1, 2), ("m1", 2, 2)],
        v=4,
        t=4,
        seed=55,
    )
    for ratio in (0.5, 0.0):
        _, loader_s, bs_s = build_train_dataloader(
            skew_dir,
            num_views=4,
            unmatched_round=False,
            covisible_oversample_ratio=ratio,
            batch_size=4,
            num_workers=0,
            allow_unsafe_pickle=True,
            seed=13,
        )
        _, loader_u, bs_u = build_train_dataloader(
            skew_dir,
            num_views=4,
            unmatched_round=True,
            covisible_oversample_ratio=ratio,
            batch_size=4,
            num_workers=0,
            allow_unsafe_pickle=True,
            seed=13,
        )
        assert list(bs_s) == list(bs_u)
        assert len(bs_s) == len(list(bs_s))
        for b_u in loader_u:
            pairs = list(zip(b_u["match_id"], b_u["round_idx"].tolist()))
            assert len(pairs) >= 2
            assert len(set(pairs)) == len(pairs)
            assert b_u["telemetry_valid"].tolist() == [False] * len(pairs)


@pytest.mark.slow
def test_train_world_num_workers_killpg_sigterm_and_resume_auto(tmp_path: Path) -> None:
    import os
    import signal
    import subprocess
    import time

    from cs2rl.eval.offline_world import load_world_model_checkpoint

    train_dir = _make_m3_dataset_dir(tmp_path / "nw_shards", num_rounds=8, v=4, t=4, seed=71)
    cfg_path = tmp_path / "nw_cfg.yaml"
    cfg_dict = _tiny_world_yaml_dict(recon_aux_enabled=True)
    cfg_dict["training"]["num_workers"] = 2
    cfg_path.write_text(yaml.safe_dump(cfg_dict), encoding="utf-8")

    run_dir = tmp_path / "nw_run"
    mirror_dir = tmp_path / "nw_mirror"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    script = REPO_ROOT / "scripts" / "train_world.py"

    proc = subprocess.Popen(
        [
            sys.executable,
            str(script),
            "--config",
            str(cfg_path),
            "--stage",
            "smoke_recon",
            "--data-dir",
            str(train_dir),
            "--run-dir",
            str(run_dir),
            "--mirror-dir",
            str(mirror_dir),
            "--device",
            "cpu",
            "--num-workers",
            "2",
            "--batch-size",
            "2",
            "--max-steps",
            "50",
            "--log-every",
            "1",
            "--allow-unsafe-pickle",
        ],
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        start_new_session=True,
    )

    metrics_file = run_dir / "metrics.jsonl"
    deadline = time.monotonic() + 120.0
    while time.monotonic() < deadline:
        if metrics_file.exists():
            lines = [ln for ln in metrics_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if len(lines) >= 2:
                break
        assert proc.poll() is None, f"Early exit: {proc.stderr.read() if proc.stderr else ''}"
        time.sleep(0.05)
    else:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        pytest.fail("Timed out waiting for 2 metrics lines with num_workers=2")

    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    stdout, stderr = proc.communicate(timeout=30.0)
    assert proc.returncode == 0, f"stderr={stderr}\nstdout={stdout}"
    assert (run_dir / "latest.pt").is_file()
    assert (mirror_dir / "latest.pt").is_file()

    # Verify standalone checkpoint loading recovers exact model_cfg without passing config.
    loaded_model, loaded_cfg, meta = load_world_model_checkpoint(
        run_dir / "latest.pt", device="cpu", allow_unsafe_pickle=True
    )
    assert loaded_cfg.hidden_dim == 64
    assert loaded_cfg.recon_aux_enabled is True
    assert "model" in meta["config"]
    del loaded_model

    recs1 = [
        json.loads(ln)
        for ln in metrics_file.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    steps1 = [int(r["step"]) for r in recs1]
    assert len(steps1) == len(set(steps1))
    assert steps1 == sorted(steps1)

    preempt_step = int(torch.load(run_dir / "latest.pt", map_location="cpu", weights_only=False)["global_step"])
    assert preempt_step >= 2

    target_steps = preempt_step + 4
    res_resume = subprocess.run(
        [
            sys.executable,
            str(script),
            "--config",
            str(cfg_path),
            "--stage",
            "smoke_recon",
            "--data-dir",
            str(train_dir),
            "--run-dir",
            str(run_dir),
            "--mirror-dir",
            str(mirror_dir),
            "--device",
            "cpu",
            "--num-workers",
            "2",
            "--batch-size",
            "2",
            "--resume",
            "auto",
            "--max-steps",
            str(target_steps),
            "--log-every",
            "1",
            "--allow-unsafe-pickle",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        env=env,
        timeout=120.0,
    )
    assert res_resume.returncode == 0, res_resume.stderr
    summary2 = json.loads(res_resume.stdout)
    assert summary2["global_step"] == target_steps

    recs2 = [
        json.loads(ln)
        for ln in metrics_file.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    steps2 = [int(r["step"]) for r in recs2]
    assert len(steps2) == len(set(steps2))
    assert steps2 == list(range(1, target_steps + 1))


@pytest.mark.slow
def test_train_world_mid_epoch_resume_exact_parity_and_metrics_dedup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import signal

    from cs2rl.data.world_dataset import LatentShardDataset
    from cs2rl.train.train_world import train

    # 6 rounds with batch_size=2 -> 3 batches/epoch; preempt at step 2 (shard_cursor=2, epoch=0).
    train_dir = _make_m3_dataset_dir(tmp_path / "mid_train", num_rounds=6, v=4, t=4, seed=42)
    val_dir = _make_m3_dataset_dir(tmp_path / "mid_val", num_rounds=2, v=4, t=4, seed=402)
    cfg = _tiny_world_yaml_dict(recon_aux_enabled=True)

    ref_dir = tmp_path / "mid_ref"
    summary_ref = train(
        cfg,
        data_dir=train_dir,
        val_data_dir=val_dir,
        run_dir=ref_dir,
        stage="smoke_recon",
        device="cpu",
        max_steps=12,
        batch_size=2,
        num_workers=0,
        val_every_steps=4,
        log_every_steps=1,
        allow_unsafe_pickle=True,
        seed=17,
    )
    assert summary_ref["global_step"] == 12

    orig_getitem = LatentShardDataset.__getitem__
    item_calls = {"n": 0}

    def _getitem_sigterm_top_of_batch2(self, idx: int):
        item_calls["n"] += 1
        # Batches 0 and 1 fetch items 1..4 (train_ds); item 5 is the start of batch 2 after step 2 logged.
        if item_calls["n"] == 5:
            os.kill(os.getpid(), signal.SIGTERM)
        return orig_getitem(self, idx)

    preempt_dir = tmp_path / "mid_preempt"
    monkeypatch.setattr(LatentShardDataset, "__getitem__", _getitem_sigterm_top_of_batch2)
    summary1 = train(
        cfg,
        data_dir=train_dir,
        val_data_dir=val_dir,
        run_dir=preempt_dir,
        stage="smoke_recon",
        device="cpu",
        max_steps=12,
        batch_size=2,
        num_workers=0,
        val_every_steps=4,
        log_every_steps=1,
        allow_unsafe_pickle=True,
        seed=17,
    )
    monkeypatch.setattr(LatentShardDataset, "__getitem__", orig_getitem)

    assert summary1["preempted"] is True
    assert summary1["global_step"] == 2
    ckpt1 = torch.load(preempt_dir / "latest.pt", map_location="cpu", weights_only=False)
    assert ckpt1["epoch"] == 0
    assert ckpt1["shard_cursor"] == 2

    recs1 = [
        json.loads(ln)
        for ln in (preempt_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert [int(r["step"]) for r in recs1] == [1, 2]

    summary2 = train(
        cfg,
        data_dir=train_dir,
        val_data_dir=val_dir,
        run_dir=preempt_dir,
        stage="smoke_recon",
        resume="auto",
        device="cpu",
        max_steps=12,
        batch_size=2,
        num_workers=0,
        val_every_steps=4,
        log_every_steps=1,
        allow_unsafe_pickle=True,
        seed=17,
    )
    assert summary2["global_step"] == 12
    assert summary2["best_metric"] == pytest.approx(summary_ref["best_metric"], rel=0.0, abs=1e-7)

    ref_ckpt = torch.load(ref_dir / "latest.pt", map_location="cpu", weights_only=False)
    res_ckpt = torch.load(preempt_dir / "latest.pt", map_location="cpu", weights_only=False)
    for k, v_ref in ref_ckpt["model"].items():
        torch.testing.assert_close(res_ckpt["model"][k], v_ref, atol=0.0, rtol=0.0)

    recs2 = [
        json.loads(ln)
        for ln in (preempt_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert [int(r["step"]) for r in recs2] == list(range(1, 13))


@pytest.mark.slow
def test_colab_run_executes_generated_scripts_and_eval_out_json(tmp_path: Path) -> None:
    import os
    import stat
    import subprocess

    fake_repo = tmp_path / "fake_repo"
    fake_work = tmp_path / "fake_work"
    fake_bundle = tmp_path / "fake_bundle.tar.gz"
    (fake_repo / "scripts").mkdir(parents=True, exist_ok=True)
    (fake_repo / "src" / "cs2rl" / "eval").mkdir(parents=True, exist_ok=True)
    (fake_repo / "src" / "cs2rl" / "__init__.py").write_text("", encoding="utf-8")
    (fake_repo / "src" / "cs2rl" / "eval" / "__init__.py").write_text("", encoding="utf-8")
    (fake_repo / "configs").mkdir(parents=True, exist_ok=True)
    (fake_repo / "configs" / "world_model.yaml").write_text("{}", encoding="utf-8")

    # Stub scripts inside fake_repo so generated remote_runner.py executes end-to-end.
    (fake_repo / "scripts" / "pack_latents.py").write_text(
        """import argparse, pathlib, pandas as pd
p = argparse.ArgumentParser()
p.add_argument("--out-dir", required=True)
p.add_argument("--eval-window-frames", type=int, default=32)
args, _ = p.parse_known_args()
out = pathlib.Path(args.out_dir)
out.mkdir(parents=True, exist_ok=True)
rows = [{"match_id": f"m{i}", "round_idx": i + 1, "num_frames": args.eval_window_frames} for i in range(4)]
pd.DataFrame(rows).to_parquet(out / "manifest.parquet", index=False)
""",
        encoding="utf-8",
    )
    (fake_repo / "scripts" / "train_world.py").write_text(
        """import argparse, json, pathlib, signal, time, torch
p = argparse.ArgumentParser()
p.add_argument("--run-dir", required=True)
p.add_argument("--max-steps", type=int, default=10)
p.add_argument("--resume", default=None)
args, _ = p.parse_known_args()
rd = pathlib.Path(args.run_dir)
rd.mkdir(parents=True, exist_ok=True)
stop = [False]
def _h(s, f):
    stop[0] = True
signal.signal(signal.SIGTERM, _h)
if args.resume:
    torch.save({"global_step": args.max_steps}, rd / "latest.pt")
else:
    with open(rd / "metrics.jsonl", "a", encoding="utf-8") as fh:
        for s in range(1, 5):
            fh.write(json.dumps({"step": s}) + "\\n")
            fh.flush()
    torch.save({"global_step": 4}, rd / "latest.pt")
    deadline = time.monotonic() + 5.0
    while not stop[0] and time.monotonic() < deadline:
        time.sleep(0.05)
""",
        encoding="utf-8",
    )
    (fake_repo / "src" / "cs2rl" / "eval" / "offline_world.py").write_text(
        """import argparse, json, pathlib
p = argparse.ArgumentParser()
p.add_argument("--out-json", required=True)
args, _ = p.parse_known_args()
out = pathlib.Path(args.out_json)
if str(out.parent) not in ("", "."):
    out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"motion_epe": 0.12, "reprojection_iou": 0.55}), encoding="utf-8")
""",
        encoding="utf-8",
    )

    # Verify colab_run.sh invokes COPYFILE_DISABLE=1 tar and includes hatchling.
    sh_text = (REPO_ROOT / "scripts" / "colab_run.sh").read_text(encoding="utf-8")
    assert "COPYFILE_DISABLE=1 tar" in sh_text
    assert "hatchling" in sh_text

    call_log = tmp_path / "exec_calls.jsonl"
    cap_dir = tmp_path / "exec_cap"
    cap_dir.mkdir(parents=True, exist_ok=True)
    mock_bin = tmp_path / "exec_mock_colab"
    mock_bin.write_text(
        f"""#!{sys.executable}
import ast, json, os, pathlib, shutil, subprocess, sys, tarfile

log_path = pathlib.Path({str(call_log)!r})
cap_dir = pathlib.Path({str(cap_dir)!r})
fake_repo = {str(fake_repo)!r}
fake_work = {str(fake_work)!r}
fake_bundle = {str(fake_bundle)!r}

args = sys.argv[1:]
with open(log_path, "a", encoding="utf-8") as fh:
    fh.write(json.dumps(args) + "\\n")

i = 0
while i < len(args) and args[i].startswith("-"):
    i += 2 if args[i] in ("--config", "-c", "--auth") else 1
subcmd = args[i] if i < len(args) else ""
rest = args[i + 1:]

if subcmd == "upload":
    src = pathlib.Path(rest[-2])
    if src.name == "cs2rl_src.tar.gz":
        with tarfile.open(src, "r:gz") as tf:
            bad = [m.name for m in tf.getmembers() if pathlib.Path(m.name).name.startswith("._")]
            assert not bad, f"Unexpected AppleDouble files in tar: {{bad}}"
elif subcmd == "exec":
    f_path = None
    for idx, tok in enumerate(rest):
        if tok in ("-f", "--file") and idx + 1 < len(rest):
            f_path = pathlib.Path(rest[idx + 1])
            break
    assert f_path is not None and f_path.exists()
    content = f_path.read_text(encoding="utf-8")
    idx_n = len(list(cap_dir.glob("exec_*.py")))
    (cap_dir / f"exec_{{idx_n}}.py").write_text(content, encoding="utf-8")

    # Every generated script must parse cleanly as Python.
    tree = ast.parse(content)
    if "DRIVE_STATUS=" in content:
        res = subprocess.run([sys.executable, str(f_path)], capture_output=True, text=True, check=True)
        sys.stdout.write(res.stdout)
    elif "CFG = " in content:
        # Execute the raw CFG assignment line directly in isolation to prove zero NameError.
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "CFG" for t in node.targets
            ):
                ns = {{"json": json}}
                exec(compile(ast.Module(body=[node], type_ignores=[]), str(f_path), "exec"), ns)
                assert isinstance(ns["CFG"], dict)
                break
        patched = (
            content.replace(
                'REPO_ROOT = CFG["repo_root"]',
                f'CFG["repo_root"] = {{fake_repo!r}}\\nCFG["work_root"] = {{fake_work!r}}\\nREPO_ROOT = CFG["repo_root"]',
            )
            .replace('"/content/cs2rl_mirror_bundle.tar.gz"', json.dumps(fake_bundle))
        )
        run_script = cap_dir / f"patched_{{idx_n}}.py"
        run_script.write_text(patched, encoding="utf-8")
        env = dict(os.environ, PYTHONPATH=str(pathlib.Path(fake_repo) / "src"))
        res = subprocess.run([sys.executable, str(run_script)], env=env, capture_output=True, text=True)
        sys.stdout.write(res.stdout)
        sys.stderr.write(res.stderr)
        if res.returncode != 0:
            sys.exit(res.returncode)
elif subcmd == "download":
    local_dst = pathlib.Path(rest[-1])
    local_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(fake_bundle, local_dst)
""",
        encoding="utf-8",
    )
    mock_bin.chmod(mock_bin.stat().st_mode | stat.S_IXUSR)

    script = REPO_ROOT / "scripts" / "colab_run.sh"
    env = dict(os.environ, COLAB_BIN=str(mock_bin))

    # 1. Smoke mode executes remote_runner.py end-to-end including SIGTERM on proc.pid & resume.
    mirror_smoke = tmp_path / "mirror_smoke"
    res_smoke = subprocess.run(
        [
            "bash",
            str(script),
            "--mode",
            "smoke",
            "--session",
            "exec-smoke",
            "--mirror-mode",
            "download",
            "--local-mirror-dir",
            str(mirror_smoke),
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert res_smoke.returncode == 0, f"stdout={res_smoke.stdout}\nstderr={res_smoke.stderr}"
    assert (mirror_smoke / "runs" / "smoke_recon" / "latest.pt").is_file()
    assert (mirror_smoke / "runs" / "smoke_recon" / "eval_smoke.json").is_file()

    calls = [json.loads(ln) for ln in call_log.read_text(encoding="utf-8").splitlines()]
    assert any(c[0] == "install" and "hatchling" in c for c in calls)

    # 2. Eval mode with bare --out-json eval_bare.json in download mode.
    mirror_bare = tmp_path / "mirror_bare"
    res_bare = subprocess.run(
        [
            "bash",
            str(script),
            "--mode",
            "eval",
            "--stage",
            "stage3a",
            "--session",
            "exec-bare",
            "--mirror-mode",
            "download",
            "--local-mirror-dir",
            str(mirror_bare),
            "--checkpoint",
            str(fake_work / "runs" / "smoke_recon" / "latest.pt"),
            "--eval-data-dir",
            str(fake_work / "data" / "smoke_eval"),
            "--out-json",
            "eval_bare.json",
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert res_bare.returncode == 0, f"stdout={res_bare.stdout}\nstderr={res_bare.stderr}"
    assert (mirror_bare / "runs" / "stage3a" / "eval_bare.json").is_file()

    # 3. Eval mode with custom external --out-json path in download mode.
    custom_out = tmp_path / "custom_eval_dir" / "custom_eval.json"
    mirror_custom = tmp_path / "mirror_custom"
    res_custom = subprocess.run(
        [
            "bash",
            str(script),
            "--mode",
            "eval",
            "--stage",
            "stage3a",
            "--session",
            "exec-custom",
            "--mirror-mode",
            "download",
            "--local-mirror-dir",
            str(mirror_custom),
            "--checkpoint",
            str(fake_work / "runs" / "smoke_recon" / "latest.pt"),
            "--eval-data-dir",
            str(fake_work / "data" / "smoke_eval"),
            "--out-json",
            str(custom_out),
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert res_custom.returncode == 0, f"stdout={res_custom.stdout}\nstderr={res_custom.stderr}"
    assert custom_out.is_file()
    assert (mirror_custom / "runs" / "stage3a" / "custom_eval.json").is_file()


@pytest.mark.slow
def test_train_world_num_workers_exception_exits_without_deadlock(tmp_path: Path) -> None:
    import multiprocessing
    import os
    import subprocess
    import time

    from cs2rl.train.train_world import train

    train_dir = _make_m3_dataset_dir(tmp_path / "nw_exc_shards", num_rounds=4, v=4, t=4, seed=101)
    cfg_dict = _tiny_world_yaml_dict(recon_aux_enabled=True)
    cfg_path = tmp_path / "nw_exc_cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg_dict), encoding="utf-8")

    # 1. Subprocess without --allow-unsafe-pickle on protocol-4 shards must fail fast (< 15s), not hang.
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    t0 = time.monotonic()
    res = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "train_world.py"),
            "--config",
            str(cfg_path),
            "--stage",
            "smoke_recon",
            "--data-dir",
            str(train_dir),
            "--run-dir",
            str(tmp_path / "run_unpickle"),
            "--device",
            "cpu",
            "--num-workers",
            "2",
            "--batch-size",
            "2",
            "--max-steps",
            "1",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=15.0,
    )
    elapsed_sub = time.monotonic() - t0
    assert res.returncode != 0
    assert elapsed_sub < 15.0
    assert "UnpicklingError" in (res.stderr + res.stdout)

    # 2. train(..., num_workers=2) on a NaN latent shard raises FloatingPointError without leaking workers.
    nan_dir = tmp_path / "nan_shards"
    nan_dir.mkdir(parents=True, exist_ok=True)
    nan_rows: list[dict[str, object]] = []
    for r_idx in range(2):
        shard = _make_canonical_shard(
            n=1,
            v=4,
            t=4,
            seed=102 + r_idx,
            with_depth=True,
            with_enemy_mask=True,
        )
        shard["latents"] = torch.full_like(shard["latents"], float("nan"))
        rel = f"match=m0/shard_{r_idx:05d}.pt"
        save_world_latent_shard(shard, nan_dir / rel)
        nan_rows.append(
            {
                "shard_file": rel,
                "shard_dir": rel,
                "index_in_shard": 0,
                "match_id": "m0",
                "round_idx": r_idx + 1,
                "num_views": 4,
                "num_frames": 4,
                "is_covisible": False,
                "covisible_pov_mask": 0,
            }
        )
    pd.DataFrame(nan_rows).to_parquet(nan_dir / "manifest.parquet", index=False)

    t1 = time.monotonic()
    with pytest.raises(FloatingPointError):
        train(
            cfg_dict,
            data_dir=nan_dir,
            run_dir=tmp_path / "run_nan_train",
            stage="smoke_recon",
            device="cpu",
            num_workers=2,
            batch_size=2,
            max_steps=1,
            allow_unsafe_pickle=True,
        )
    assert (time.monotonic() - t1) < 15.0
    assert multiprocessing.active_children() == []

    # 3. evaluate_validation(..., num_workers=2) on NaN val shard raises FloatingPointError without leaking workers.
    t2 = time.monotonic()
    with pytest.raises(FloatingPointError):
        train(
            cfg_dict,
            data_dir=train_dir,
            val_data_dir=nan_dir,
            run_dir=tmp_path / "run_nan_val",
            stage="smoke_recon",
            device="cpu",
            num_workers=2,
            batch_size=2,
            max_steps=2,
            val_every_steps=1,
            allow_unsafe_pickle=True,
        )
    assert (time.monotonic() - t2) < 15.0
    assert multiprocessing.active_children() == []

    # 4. Direct _shutdown_dataloader_iter on active SIG_IGN workers avoids PyTorch's 5s-10s SIGTERM stall.
    from torch.utils.data import DataLoader, TensorDataset

    from cs2rl.train.train_world import _shutdown_dataloader_iter, _worker_init_ignore_signals

    tiny_dl = DataLoader(
        TensorDataset(torch.arange(16)),
        batch_size=2,
        num_workers=2,
        worker_init_fn=_worker_init_ignore_signals,
    )
    dl_iter = iter(tiny_dl)
    _ = next(dl_iter)
    t3 = time.monotonic()
    _shutdown_dataloader_iter(dl_iter)
    assert (time.monotonic() - t3) < 2.0
    assert multiprocessing.active_children() == []


@pytest.mark.slow
def test_shutdown_dataloader_iter_kills_sleeping_workers_without_sigchld_stall(
    tmp_path: Path,
) -> None:
    import multiprocessing
    import time

    from torch.utils.data import DataLoader

    from cs2rl.train.train_world import _shutdown_dataloader_iter, _worker_init_ignore_signals

    ds = _SleepingGetItemDataset(str(tmp_path), length=16, fast_items=2, sleep_seconds=30.0)
    dl = DataLoader(
        ds,
        batch_size=1,
        num_workers=2,
        worker_init_fn=_worker_init_ignore_signals,
    )
    dl_iter = iter(dl)
    workers = list(getattr(dl_iter, "_workers", []) or [])
    assert len(workers) == 2

    try:
        assert int(next(dl_iter).item()) == 0
        assert int(next(dl_iter).item()) == 1

        wait_deadline = time.monotonic() + 5.0
        while time.monotonic() < wait_deadline:
            if (tmp_path / "sleeping_2.flag").exists() and (tmp_path / "sleeping_3.flag").exists():
                break
            time.sleep(0.02)
        assert (tmp_path / "sleeping_2.flag").exists()
        assert (tmp_path / "sleeping_3.flag").exists()
        assert all(w.is_alive() for w in workers)

        t0 = time.monotonic()
        _shutdown_dataloader_iter(dl_iter)
        elapsed = time.monotonic() - t0
    finally:
        _shutdown_dataloader_iter(dl_iter)

    assert elapsed < 2.0
    assert multiprocessing.active_children() == []
    assert all((not w.is_alive()) and w.exitcode == -9 for w in workers)


def test_train_world_explicit_epochs_variable_batch_counts_and_lr_decay(tmp_path: Path) -> None:
    from cs2rl.train.train_world import build_train_dataloader, train

    skew_dir = _make_skewed_m3_dataset_dir(
        tmp_path / "skew_ep_shards",
        [("m0", 1, 12), ("m0", 2, 2), ("m1", 1, 2), ("m1", 2, 2)],
        v=4,
        t=4,
        seed=88,
    )
    cfg = _tiny_world_yaml_dict(recon_aux_enabled=False)
    lr = 1.0e-4
    min_lr_ratio = 0.1

    for seed in (0, 2):
        _, _, bs = build_train_dataloader(
            skew_dir,
            num_views=4,
            unmatched_round=True,
            covisible_oversample_ratio=0.5,
            batch_size=4,
            num_workers=0,
            allow_unsafe_pickle=True,
            seed=seed,
        )
        epoch_lengths = []
        for ep in range(4):
            bs.set_epoch(ep)
            epoch_lengths.append(len(bs))
        assert len(set(epoch_lengths)) > 1
        expected_steps = sum(epoch_lengths)

        run_dir = tmp_path / f"run_ep_seed{seed}"
        summary = train(
            cfg,
            data_dir=skew_dir,
            run_dir=run_dir,
            stage="stage3b_unmatched",
            device="cpu",
            epochs=4,
            max_steps=None,
            batch_size=4,
            num_workers=0,
            covisible_oversample_ratio=0.5,
            lr=lr,
            min_lr_ratio=min_lr_ratio,
            log_every_steps=1,
            allow_unsafe_pickle=True,
            seed=seed,
        )
        assert summary["global_step"] == expected_steps
        assert summary["steps_this_run"] == expected_steps
        assert summary["epoch"] == 4
        assert summary["final_metrics"]["lr"] == pytest.approx(min_lr_ratio * lr, rel=1e-6, abs=1e-10)

        ckpt = torch.load(run_dir / "latest.pt", map_location="cpu", weights_only=False)
        assert ckpt["global_step"] == expected_steps
        assert ckpt["epoch"] == 4
        assert ckpt["optimizer"]["param_groups"][0]["lr"] == pytest.approx(
            min_lr_ratio * lr, rel=1e-6, abs=1e-10
        )


def test_train_world_metrics_dedup_on_double_preempt_and_save_every_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import signal

    from cs2rl.data.world_dataset import LatentShardDataset
    from cs2rl.train.train_world import train

    train_dir = _make_m3_dataset_dir(tmp_path / "dedup_train", num_rounds=6, v=4, t=4, seed=51)
    cfg = _tiny_world_yaml_dict(recon_aux_enabled=False)

    # 1. Double preemption: preempt mid-epoch -> --resume auto -> preempt at top of loop before step 3.
    run_dir1 = tmp_path / "double_preempt_run"
    mirror_dir1 = tmp_path / "double_preempt_mirror"
    orig_getitem = LatentShardDataset.__getitem__
    calls = {"n": 0}

    def _preempt_after_2_steps(self, idx: int):
        calls["n"] += 1
        if calls["n"] == 5:
            os.kill(os.getpid(), signal.SIGTERM)
        return orig_getitem(self, idx)

    monkeypatch.setattr(LatentShardDataset, "__getitem__", _preempt_after_2_steps)
    s1 = train(
        cfg,
        data_dir=train_dir,
        run_dir=run_dir1,
        mirror_dir=mirror_dir1,
        stage="smoke_recon",
        device="cpu",
        max_steps=8,
        batch_size=2,
        num_workers=0,
        log_every_steps=1,
        allow_unsafe_pickle=True,
        seed=21,
    )
    monkeypatch.setattr(LatentShardDataset, "__getitem__", orig_getitem)
    assert s1["preempted"] is True
    assert s1["global_step"] == 2

    calls2 = {"n": 0}

    def _preempt_top_of_resume(self, idx: int):
        calls2["n"] += 1
        if calls2["n"] == 1:
            os.kill(os.getpid(), signal.SIGTERM)
        return orig_getitem(self, idx)

    monkeypatch.setattr(LatentShardDataset, "__getitem__", _preempt_top_of_resume)
    s2 = train(
        cfg,
        data_dir=train_dir,
        run_dir=run_dir1,
        mirror_dir=mirror_dir1,
        stage="smoke_recon",
        resume="auto",
        device="cpu",
        max_steps=8,
        batch_size=2,
        num_workers=0,
        log_every_steps=1,
        allow_unsafe_pickle=True,
        seed=21,
    )
    monkeypatch.setattr(LatentShardDataset, "__getitem__", orig_getitem)
    assert s2["preempted"] is True
    assert s2["global_step"] == 2

    run_steps_1 = [
        int(json.loads(ln)["step"])
        for ln in (run_dir1 / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    mir_steps_1 = [
        int(json.loads(ln)["step"])
        for ln in (mirror_dir1 / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert run_steps_1 == [1, 2]
    assert mir_steps_1 == [2]
    assert len(run_steps_1) == len(set(run_steps_1))
    assert len(mir_steps_1) == len(set(mir_steps_1))

    # 2. save_every_steps=1 followed by top-of-loop SIGTERM during next batch fetch.
    run_dir2 = tmp_path / "save_every_run"
    mirror_dir2 = tmp_path / "save_every_mirror"
    calls3 = {"n": 0}

    def _preempt_after_save_every_1(self, idx: int):
        calls3["n"] += 1
        if calls3["n"] == 3:
            os.kill(os.getpid(), signal.SIGTERM)
        return orig_getitem(self, idx)

    monkeypatch.setattr(LatentShardDataset, "__getitem__", _preempt_after_save_every_1)
    s3 = train(
        cfg,
        data_dir=train_dir,
        run_dir=run_dir2,
        mirror_dir=mirror_dir2,
        stage="smoke_recon",
        device="cpu",
        max_steps=4,
        batch_size=2,
        num_workers=0,
        save_every_steps=1,
        log_every_steps=1,
        allow_unsafe_pickle=True,
        seed=23,
    )
    monkeypatch.setattr(LatentShardDataset, "__getitem__", orig_getitem)
    assert s3["preempted"] is True
    assert s3["global_step"] == 1

    run_steps_2 = [
        int(json.loads(ln)["step"])
        for ln in (run_dir2 / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    mir_steps_2 = [
        int(json.loads(ln)["step"])
        for ln in (mirror_dir2 / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert run_steps_2 == [1]
    assert mir_steps_2 == [1]


# ---------------------------------------------------------------------------
# Milestone 4 (m4_eval): Offline World Model Evaluation & CLI
# ---------------------------------------------------------------------------


def _tiny_config(*, recon_aux_enabled: bool = False) -> FactDiTConfig:
    return FactDiTConfig(
        arch="FactDiT-Test",
        hidden_dim=64,
        depth=2,
        num_heads=4,
        mlp_ratio=2.0,
        telemetry_enabled=True,
        telemetry_hidden_dim=64,
        recon_aux_enabled=recon_aux_enabled,
    )


def _make_lookat_view_matrix(eye: list[float], target: list[float]) -> torch.Tensor:
    """Build row-major column-vector CS2 world-to-camera view matrix (`w_clip = -z_cam`)."""
    eye_v = np.asarray(eye, dtype=np.float64)
    tgt_v = np.asarray(target, dtype=np.float64)
    forward = tgt_v - eye_v
    forward = forward / np.linalg.norm(forward)
    up_world = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(forward, up_world)
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    right = right / np.linalg.norm(right)
    up = np.cross(right, forward)
    # Camera axes: +x right, +y up, -z forward (matching Source 2 / cameras.parquet P[3,2]=-1).
    rot = np.stack([right, up, -forward], axis=0)
    trans = -rot @ eye_v
    vm = np.eye(4, dtype=np.float32)
    vm[:3, :3] = rot.astype(np.float32)
    vm[:3, 3] = trans.astype(np.float32)
    return torch.from_numpy(vm)


def _make_cs2_projection(fx: float = 0.75, fy: float = 1.3333334, z_near: float = 6.5, z_far: float = 25000.0) -> torch.Tensor:
    """Build row-major column-vector depth-0..1 projection matching `cameras.parquet`."""
    a = -z_far / (z_far - z_near)
    b = -(z_far * z_near) / (z_far - z_near)
    proj = torch.tensor(
        [
            [fx, 0.0, 0.0, 0.0],
            [0.0, fy, 0.0, 0.0],
            [0.0, 0.0, a, b],
            [0.0, 0.0, -1.0, 0.0],
        ],
        dtype=torch.float32,
    )
    return proj


def _make_synthetic_batch(
    *,
    bsz: int = 2,
    views: int = 2,
    frames: int = 16,
    seed: int = 0,
    with_recon: bool = False,
) -> dict[str, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    latents = torch.randn((bsz, views, frames, 4, 18, 32), generator=gen, dtype=torch.float32).half()
    delta_pitch = torch.randn((bsz, views, frames), generator=gen, dtype=torch.float32) * 2.0
    delta_yaw = torch.randn((bsz, views, frames), generator=gen, dtype=torch.float32) * 3.0
    buttons = torch.randint(0, 2, (bsz, views, frames, 12), generator=gen, dtype=torch.uint8).float()
    weapon_select = torch.randint(0, 10, (bsz, views, frames), generator=gen, dtype=torch.int64)
    is_scoped = torch.zeros((bsz, views, frames), dtype=torch.bool)
    fx = torch.full((bsz, views, frames), 0.75, dtype=torch.float32)

    base_vm = _make_lookat_view_matrix([0.0, -300.0, 64.0], [0.0, 0.0, 36.0])
    base_proj = _make_cs2_projection()
    view_matrix = base_vm.view(1, 1, 1, 4, 4).expand(bsz, views, frames, 4, 4).clone()
    projection = base_proj.view(1, 1, 1, 4, 4).expand(bsz, views, frames, 4, 4).clone()
    valid_frames = torch.ones((bsz, views, frames), dtype=torch.bool)
    camera_valid = torch.ones((bsz, views, frames), dtype=torch.bool)
    plucker = compute_anchor_relative_plucker(view_matrix, projection, valid_frames, camera_valid)

    alive = torch.zeros((bsz, frames, 10), dtype=torch.bool)
    alive[:, :, :2] = True
    player_positions = torch.zeros((bsz, frames, 10, 3), dtype=torch.float32)
    player_positions[:, :, 0] = torch.tensor([0.0, 0.0, 0.0])
    player_positions[:, :, 1] = torch.tensor([120.0, 60.0, 0.0])
    player_hp = torch.zeros((bsz, frames, 10), dtype=torch.float32)
    player_hp[:, :, :2] = 100.0
    bomb_planted = torch.zeros((bsz, frames), dtype=torch.bool)
    bomb_planted[:, frames // 2 :] = True
    bomb_coords = torch.zeros((bsz, frames, 3), dtype=torch.float32)
    bomb_coords[:, frames // 2 :] = torch.tensor([50.0, 20.0, 10.0])

    batch: dict[str, torch.Tensor] = {
        "latents": latents,
        "delta_pitch": delta_pitch,
        "delta_yaw": delta_yaw,
        "buttons": buttons,
        "weapon_select": weapon_select,
        "is_scoped": is_scoped,
        "fx": fx,
        "view_matrix": view_matrix,
        "projection": projection,
        "plucker": plucker,
        "valid_frames": valid_frames,
        "camera_valid": camera_valid,
        "alive": alive,
        "player_positions": player_positions,
        "player_hp": player_hp,
        "bomb_planted": bomb_planted,
        "bomb_coords": bomb_coords,
        "telemetry_valid": torch.ones(bsz, dtype=torch.bool),
    }
    if with_recon:
        batch["depth"] = torch.full((bsz, views, frames, 1, 144, 256), 0.5, dtype=torch.float16)
        batch["enemy_mask"] = torch.zeros((bsz, views, frames, 144, 256), dtype=torch.uint8)
        batch["has_depth"] = torch.ones(bsz, dtype=torch.bool)
        batch["has_enemy_mask"] = torch.ones(bsz, dtype=torch.bool)
    return batch


def _render_projected_player_view(
    pos_xyz: torch.Tensor,
    vm: torch.Tensor,
    proj: torch.Tensor,
    *,
    height: int = 144,
    width: int = 256,
    color_rgb: tuple[float, float, float] = (0.9, -0.8, -0.8),
    shift_px_x: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Render a synthetic 3D player box into RGB `[-1, 1]` and NDC depth `[0, 1]`."""
    rgb = torch.zeros((3, height, width), dtype=torch.float32)
    depth = torch.full((height, width), 0.99, dtype=torch.float32)
    m_vp = (proj @ vm).to(dtype=torch.float64)
    res = offline_world._project_player_box(pos_xyz.to(dtype=torch.float64), m_vp, height, width)
    assert res is not None
    u0, v0, u1, v1, center_w = res
    u0_s = max(0, min(width, u0 + shift_px_x))
    u1_s = max(0, min(width, u1 + shift_px_x))
    if u1_s > u0_s and v1 > v0:
        col = torch.tensor(color_rgb, dtype=torch.float32)[:, None, None]
        rgb[:, v0:v1, u0_s:u1_s] = col

        # Compute exact plane depth at each rendered pixel for recon depth test.
        inv_m = torch.linalg.inv(m_vp)
        inv_v = torch.linalg.inv(vm.to(dtype=torch.float64))
        cam_org = inv_v[:3, 3]
        n_xy = cam_org[:2] - center_w[:2]
        n_xy = n_xy / torch.linalg.vector_norm(n_xy).clamp_min(1e-6)
        normal = torch.tensor([float(n_xy[0]), float(n_xy[1]), 0.0], dtype=torch.float64)

        us = (torch.arange(u0_s, u1_s, dtype=torch.float64) + 0.5) / float(width) * 2.0 - 1.0
        vs = 1.0 - (torch.arange(v0, v1, dtype=torch.float64) + 0.5) / float(height) * 2.0
        gy, gx = torch.meshgrid(vs, us, indexing="ij")
        ndc = torch.stack([gx, gy, torch.ones_like(gx), torch.ones_like(gx)], dim=-1).reshape(-1, 4)
        p_far_h = (inv_m @ ndc.T).T
        p_far = p_far_h[:, :3] / p_far_h[:, 3:4]
        ray = p_far - cam_org[None, :]
        denom = ray @ normal
        num = torch.dot(center_w - cam_org, normal)
        s = num / torch.where(denom.abs() > 1e-6, denom, torch.ones_like(denom))
        x_w = cam_org[None, :] + s.unsqueeze(-1) * ray
        x_w_h = torch.cat([x_w, torch.ones((x_w.shape[0], 1), dtype=torch.float64)], dim=-1)
        clip = (m_vp @ x_w_h.T).T
        z_ndc = (clip[:, 2] / clip[:, 3]).reshape(v1 - v0, u1_s - u0_s).float()
        depth[v0:v1, u0_s:u1_s] = z_ndc.clamp(1e-3, 0.999)
    return rgb, depth


def test_eval_namespace_and_device_guardrails() -> None:
    assert (REPO_ROOT / "src" / "cs2rl" / "eval" / "__init__.py").exists()

    # Static check: offline_world.py must never import or call pick_device.
    src_text = (REPO_ROOT / "src" / "cs2rl" / "eval" / "offline_world.py").read_text(encoding="utf-8")
    tree = ast.parse(src_text)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            assert node.id != "pick_device"
        if isinstance(node, ast.alias):
            assert node.name != "pick_device"

    assert offline_world.resolve_eval_device().type == "cpu"
    assert offline_world.resolve_eval_device("cpu").type == "cpu"

    with pytest.raises(ValueError, match="MPS"):
        offline_world.resolve_eval_device("mps")

    parser = offline_world._build_arg_parser()
    parsed_default = parser.parse_args([])
    assert parsed_default.device == "cpu"
    assert parsed_default.allow_mps is False
    assert parsed_default.dry_run is False

    with pytest.raises(ValueError, match="MPS"):
        offline_world.main(["--device", "mps"])


def test_load_world_model_checkpoint_variants(tmp_path: Path) -> None:
    cfg_recon = _tiny_config(recon_aux_enabled=True)
    model = FactDiTWorldModel(cfg_recon)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

    ckpt_dir = tmp_path / "ckpt_mgr"
    mgr = CheckpointManager(run_dir=ckpt_dir, save_every_seconds=9999.0)
    yaml_dict: dict[str, Any] = {
        "model": {
            "arch": "FactDiT-Test",
            "hidden_dim": 64,
            "depth": 2,
            "num_heads": 4,
            "mlp_ratio": 2.0,
            "telemetry_head": {"enabled": True, "hidden_dim": 64},
            "recon_aux": {"enabled": False},
        }
    }
    ckpt_path = mgr.save(
        model=model,
        optimizer=opt,
        global_step=7,
        epoch=1,
        metrics={"loss": 0.25},
        config=yaml_dict,
    )

    # Without allow_unsafe_pickle, CheckpointManager payloads containing NumPy RNG state must fail.
    with pytest.raises(pickle.UnpicklingError):
        offline_world.load_world_model_checkpoint(ckpt_path, yaml_dict, allow_unsafe_pickle=False)

    # With allow_unsafe_pickle=True, recon_aux_enabled is reconciled with recon_aux_head.* keys.
    loaded_model, loaded_cfg, meta = offline_world.load_world_model_checkpoint(
        ckpt_path, yaml_dict, device="cpu", allow_unsafe_pickle=True
    )
    assert loaded_cfg.recon_aux_enabled is True
    assert meta["global_step"] == 7
    for k, v in model.state_dict().items():
        assert torch.allclose(loaded_model.state_dict()[k], v)

    # Raw state_dict with DDP "module." prefix loads under weights_only=True without allow_unsafe_pickle.
    cfg_no_recon = _tiny_config(recon_aux_enabled=False)
    model_plain = FactDiTWorldModel(cfg_no_recon)
    ddp_sd = {f"module.{k}": v for k, v in model_plain.state_dict().items()}
    raw_path = tmp_path / "raw_ddp.pt"
    torch.save(ddp_sd, raw_path)

    loaded_plain, loaded_plain_cfg, meta_plain = offline_world.load_world_model_checkpoint(
        raw_path, yaml_dict, device="cpu", allow_unsafe_pickle=False
    )
    assert loaded_plain_cfg.recon_aux_enabled is False
    assert meta_plain == {}
    for k, v in model_plain.state_dict().items():
        assert torch.allclose(loaded_plain.state_dict()[k], v)


def test_build_eval_vae_and_decode_roundtrip() -> None:
    vae, sf, dtype = offline_world.build_eval_vae("mock", "unused", torch.device("cpu"))
    assert dtype == torch.float32
    rgb_in = torch.linspace(-0.8, 0.8, 2 * 3 * 144 * 256, dtype=torch.float32).reshape(2, 3, 144, 256)
    lat = vae.encode(rgb_in).latent_dist.mean * sf
    rgb_out = offline_world.decode_latents_to_rgb(lat.half(), vae, scaling_factor=sf, chunk_size=1)
    assert rgb_out.shape == (2, 3, 144, 256)
    assert rgb_out.dtype == torch.float32
    assert float(rgb_out.min().item()) >= -1.0
    assert float(rgb_out.max().item()) <= 1.0


class _ActionDrivenWorldModel(FactDiTWorldModel):
    """Test subclass whose rollout shifts a Gaussian blob proportionally to `delta_yaw`."""

    def __init__(self, config: FactDiTConfig, vae: MockImageVAE) -> None:
        super().__init__(config)
        self.test_vae = vae

    @torch.no_grad()
    def rollout(
        self,
        context_latents: torch.Tensor,
        cond_dict: dict[str, Any],
        num_steps: int = 16,
        context_frames: int | None = None,
        horizon: int | None = None,
        causal_window: int | None = None,
        generator: torch.Generator | None = None,
        anchor_view_matrix: torch.Tensor | None = None,
        anchor_valid: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        t_ctx = context_latents.shape[2] if context_frames is None else int(context_frames)
        h_steps = int(horizon) if horizon is not None else int(cond_dict["delta_yaw"].shape[2] - t_ctx)
        bsz, views = context_latents.shape[:2]
        t_total = t_ctx + h_steps

        # Ensure weapon_select was normalized to 3D before rollout.
        if "weapon_select" in cond_dict and torch.is_tensor(cond_dict["weapon_select"]):
            assert cond_dict["weapon_select"].ndim == 3

        rgb_seq = torch.zeros((bsz, views, t_total, 3, 144, 256), dtype=torch.float32)
        ys = torch.arange(144, dtype=torch.float32).view(1, 144, 1)
        xs = torch.arange(256, dtype=torch.float32).view(1, 1, 256)

        dyaw = cond_dict["delta_yaw"].float()
        for b in range(bsz):
            for v in range(views):
                cx = 0.0
                for t in range(t_total):
                    if t > 0:
                        cx = cx + float(dyaw[b, v, t].item())
                    pat_r = torch.sin(2.0 * math.pi * (xs[0] - cx) / 48.0) * torch.cos(2.0 * math.pi * ys[0] / 48.0)
                    pat_g = torch.cos(2.0 * math.pi * (xs[0] - cx) / 48.0)
                    rgb_seq[b, v, t, 0] = 0.8 * pat_r
                    rgb_seq[b, v, t, 1] = 0.8 * pat_g
                    rgb_seq[b, v, t, 2] = -0.3

        flat_rgb = rgb_seq.reshape(-1, 3, 144, 256)
        lat_seq = (self.test_vae.encode(flat_rgb).latent_dist.mean * self.test_vae.scaling_factor).reshape(
            bsz, views, t_total, 4, 18, 32
        )
        lat_seq = lat_seq.to(dtype=context_latents.dtype)
        if t_ctx > 0:
            lat_seq[:, :, :t_ctx] = context_latents[:, :, :t_ctx]
        return {"latents": lat_seq, "telemetry": {}, "depth": None, "enemy_mask": None}


def test_stage3a_epe_recorded_vs_shuffled_masks_and_backends() -> None:
    vae, sf, _ = offline_world.build_eval_vae("mock", "unused", torch.device("cpu"))
    cfg = _tiny_config()
    action_model = _ActionDrivenWorldModel(cfg, vae)

    bsz, views, frames = 2, 1, 14
    t_ctx = 4
    batch = _make_synthetic_batch(bsz=bsz, views=views, frames=frames, seed=11)
    # Distinct future motion per batch item so cyclic batch shuffle diverges cleanly.
    batch["delta_yaw"] = torch.zeros((bsz, views, frames), dtype=torch.float32)
    batch["delta_yaw"][0, 0, :] = 6.0
    batch["delta_yaw"][1, 0, :] = -6.0
    # Provide 2D weapon_select (B, T) to verify normalization to (B, V, T).
    batch["weapon_select"] = torch.ones((bsz, frames), dtype=torch.int64)

    # Render matching GT latents from recorded actions.
    with torch.no_grad():
        gt_roll = action_model.rollout(
            torch.zeros((bsz, views, t_ctx, 4, 18, 32)),
            offline_world._normalize_cond_for_rollout(batch, num_views=views, num_frames=frames),
            context_frames=0,
            horizon=frames,
        )
        batch["latents"] = gt_roll["latents"].half()

    # Inject corrupted latents on dead frame t=8, plus a scope transition at t=10.
    batch["valid_frames"][:, :, 8] = False
    batch["latents"][:, :, 8] = 50.0
    batch["is_scoped"][:, :, 10:] = True
    batch["fx"][:, :, 10:] = 2.0

    # Without dilation: t=7->8 (dead), t=8->9 (dead), t=9->10 (scope transition) excluded -> 7*2 = 14 pairs.
    res_simple = offline_world.evaluate_stage3a_epe(
        action_model,
        [batch],
        vae,
        scaling_factor=sf,
        context_frames=t_ctx,
        num_denoise_steps=2,
        flow_backend="simple",
        scope_transition_dilation=0,
        seed=0,
        device="cpu",
    )
    assert res_simple["valid_flow_pairs"] == 14
    assert res_simple["epe_recorded"] < 0.05
    assert res_simple["epe_shuffled"] > 0.25
    assert res_simple["relative_reduction"] > 0.85
    assert res_simple["passes_mira_bar"] is True

    # With dilation=1 (and poisoned t=10): t=10->11 is also excluded -> 12 pairs, still clean.
    batch_dilated = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()}
    batch_dilated["latents"][:, :, 10] = -50.0
    res_dilated = offline_world.evaluate_stage3a_epe(
        action_model,
        [batch_dilated],
        vae,
        scaling_factor=sf,
        context_frames=t_ctx,
        num_denoise_steps=2,
        flow_backend="simple",
        scope_transition_dilation=1,
        seed=0,
        device="cpu",
    )
    assert res_dilated["valid_flow_pairs"] == 12
    assert res_dilated["epe_recorded"] < 0.05

    # Single-batch B=1 temporal roll fallback + RAFT (weights=None) backend + real FactDiTWorldModel.
    real_model = FactDiTWorldModel(cfg)
    single_batch = {k: (v[:1] if torch.is_tensor(v) else v) for k, v in batch.items()}
    single_batch["delta_yaw"] = torch.linspace(-4.0, 4.0, frames).view(1, 1, frames)
    res_raft = offline_world.evaluate_stage3a_epe(
        real_model,
        [single_batch],
        vae,
        scaling_factor=sf,
        context_frames=t_ctx,
        num_denoise_steps=2,
        flow_backend="raft",
        raft_weights=False,
        scope_transition_dilation=1,
        seed=0,
        device="cpu",
    )
    assert res_raft["valid_flow_pairs"] == 6
    assert math.isfinite(res_raft["epe_recorded"])
    assert math.isfinite(res_raft["epe_shuffled"])

    # All-dead frames -> 0 valid flow pairs without division by zero.
    dead_batch = dict(single_batch)
    dead_batch["valid_frames"] = torch.zeros_like(single_batch["valid_frames"])
    res_zero = offline_world.evaluate_stage3a_epe(
        real_model,
        [dead_batch],
        vae,
        scaling_factor=sf,
        context_frames=t_ctx,
        num_denoise_steps=2,
        flow_backend="simple",
        device="cpu",
    )
    assert res_zero["valid_flow_pairs"] == 0
    assert res_zero["epe_recorded"] == 0.0
    assert res_zero["epe_shuffled"] == 0.0
    assert res_zero["relative_reduction"] == 0.0
    assert res_zero["passes_mira_bar"] is False


class _FixedLatentRolloutModel(FactDiTWorldModel):
    """Test subclass returning pre-rendered multi-view latents for Stage 3b geometry verification."""

    def __init__(self, config: FactDiTConfig, fixed_latents: torch.Tensor) -> None:
        super().__init__(config)
        self.fixed_latents = fixed_latents

    @torch.no_grad()
    def rollout(
        self,
        context_latents: torch.Tensor,
        cond_dict: dict[str, Any],
        num_steps: int = 16,
        context_frames: int | None = None,
        horizon: int | None = None,
        causal_window: int | None = None,
        generator: torch.Generator | None = None,
        anchor_view_matrix: torch.Tensor | None = None,
        anchor_valid: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        return {
            "latents": self.fixed_latents.clone(),
            "telemetry": {},
            "depth": None,
            "enemy_mask": None,
        }


def test_stage3b_multiview_depth_free_and_recon_depth_iou() -> None:
    vae, sf, _ = offline_world.build_eval_vae("mock", "unused", torch.device("cpu"))
    cfg = _tiny_config()

    bsz, views, frames = 1, 3, 6
    t_ctx = 2
    target_pos = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32)
    vm0 = _make_lookat_view_matrix([0.0, -120.0, 40.0], [0.0, 0.0, 36.0])
    vm1 = _make_lookat_view_matrix([80.0, -100.0, 45.0], [0.0, 0.0, 36.0])
    vm2 = _make_lookat_view_matrix([0.0, -120.0, 40.0], [0.0, -600.0, 40.0])  # looking away
    proj = _make_cs2_projection()

    rgb0, d0 = _render_projected_player_view(target_pos, vm0, proj)
    rgb1_ok, d1 = _render_projected_player_view(target_pos, vm1, proj, shift_px_x=0)
    rgb1_bad, _ = _render_projected_player_view(target_pos, vm1, proj, shift_px_x=45)
    rgb2, d2 = torch.zeros((3, 144, 256)), torch.full((144, 256), 0.99)

    def _encode_seq(rgb_views: list[torch.Tensor]) -> torch.Tensor:
        stack_v = torch.stack(rgb_views, dim=0)  # (V, 3, 144, 256)
        lat_v = vae.encode(stack_v).latent_dist.mean * sf
        return lat_v.unsqueeze(0).unsqueeze(2).expand(bsz, views, frames, -1, -1, -1).clone()

    lat_consistent = _encode_seq([rgb0, rgb1_ok, rgb2])
    lat_shifted = _encode_seq([rgb0, rgb1_bad, rgb2])

    batch = _make_synthetic_batch(bsz=bsz, views=views, frames=frames, seed=5, with_recon=True)
    batch["latents"] = lat_consistent.half()
    batch["view_matrix"] = torch.stack([vm0, vm1, vm2], dim=0).view(1, views, 1, 4, 4).expand(bsz, views, frames, 4, 4).clone()
    batch["projection"] = proj.view(1, 1, 1, 4, 4).expand(bsz, views, frames, 4, 4).clone()
    batch["plucker"] = compute_anchor_relative_plucker(
        batch["view_matrix"], batch["projection"], batch["valid_frames"], batch["camera_valid"]
    )
    batch["alive"] = torch.zeros((bsz, frames, 10), dtype=torch.bool)
    batch["alive"][:, :, 0] = True
    batch["player_positions"] = torch.zeros((bsz, frames, 10, 3), dtype=torch.float32)
    batch["player_positions"][:, :, 0] = target_pos
    batch["depth"] = torch.stack([d0, d1, d2], dim=0).view(1, views, 1, 1, 144, 256).expand(bsz, views, frames, 1, 144, 256).half()

    # Depth-free 1k path (strip depth/has_depth).
    batch_1k = {k: v for k, v in batch.items() if k not in ("depth", "enemy_mask", "has_depth", "has_enemy_mask")}

    model_ok = _FixedLatentRolloutModel(cfg, lat_consistent)
    model_bad = _FixedLatentRolloutModel(cfg, lat_shifted)

    res_1k_ok = offline_world.evaluate_stage3b_multiview(
        model_ok, [batch_1k], vae, scaling_factor=sf, context_frames=t_ctx, num_denoise_steps=2, device="cpu"
    )
    res_1k_bad = offline_world.evaluate_stage3b_multiview(
        model_bad, [batch_1k], vae, scaling_factor=sf, context_frames=t_ctx, num_denoise_steps=2, device="cpu"
    )
    assert res_1k_ok["covisible_pairs"] == 2 * (frames - t_ctx)
    assert res_1k_ok["recon_depth_warp_iou"] is None
    assert res_1k_ok["reprojection_iou"] > 0.55
    assert res_1k_ok["reprojection_iou"] > res_1k_bad["reprojection_iou"] + 0.35

    # Recon depth path: computes both depth-free reprojection_iou AND recon_depth_warp_iou.
    res_recon_ok = offline_world.evaluate_stage3b_multiview(
        model_ok, [batch], vae, scaling_factor=sf, context_frames=t_ctx, num_denoise_steps=2, device="cpu"
    )
    res_recon_bad = offline_world.evaluate_stage3b_multiview(
        model_bad, [batch], vae, scaling_factor=sf, context_frames=t_ctx, num_denoise_steps=2, device="cpu"
    )
    assert res_recon_ok["recon_depth_warp_iou"] is not None
    assert res_recon_ok["depth_warp_pairs"] > 0
    assert res_recon_ok["recon_depth_warp_iou"] > 0.55
    assert res_recon_ok["recon_depth_warp_iou"] > res_recon_bad["recon_depth_warp_iou"] + 0.35

    # Single-view batch or 0 co-visible pairs -> graceful 0 pairs, no NaNs, val_loss masked by valid_frames.
    single_view_batch = {
        k: (v[:, :1] if torch.is_tensor(v) and v.ndim >= 2 and v.shape[1] == views else v)
        for k, v in batch_1k.items()
    }
    single_view_batch["valid_frames"][:, :, 0] = False
    single_view_batch["latents"][:, :, 0] = float("nan")
    res_sv = offline_world.evaluate_stage3b_multiview(
        model_ok, [single_view_batch], vae, scaling_factor=sf, context_frames=t_ctx, num_denoise_steps=2, device="cpu"
    )
    assert res_sv["covisible_pairs"] == 0
    assert res_sv["reprojection_iou"] == 0.0
    assert res_sv["val_loss"] is not None and math.isfinite(res_sv["val_loss"])


def test_stage3b_multiview_excludes_downward_self_pov_without_player_ids() -> None:
    vae, sf, _ = offline_world.build_eval_vae("mock", "unused", torch.device("cpu"))
    cfg = _tiny_config()

    bsz, views, frames = 1, 3, 6
    t_ctx = 2
    target_pos = torch.tensor([100.0, -50.0, 20.0], dtype=torch.float32)
    px, py, pz = float(target_pos[0]), float(target_pos[1]), float(target_pos[2])

    # View 0 is Player 0's own standing POV looking ~61 deg downward (w_c > 20.0 in _project_player_box).
    vm0_stand = _make_lookat_view_matrix([px, py, pz + 64.0], [px, py + 36.0, pz])
    vm0_crouch = _make_lookat_view_matrix([px, py, pz + 46.0], [px, py + 36.0, pz])
    vm1 = _make_lookat_view_matrix([px - 40.0, py - 140.0, pz + 40.0], [px, py, pz + 36.0])
    vm2 = _make_lookat_view_matrix([px + 90.0, py - 120.0, pz + 45.0], [px, py, pz + 36.0])
    proj = _make_cs2_projection()

    # Confirm the raw box projection alone would falsely trigger on the downward self-POV.
    assert (
        offline_world._project_player_box(
            target_pos.to(dtype=torch.float64),
            (proj @ vm0_stand).to(dtype=torch.float64),
            144,
            256,
        )
        is not None
    )
    assert offline_world._is_camera_inside_player_hull(
        torch.tensor([px, py, pz + 200.0], dtype=torch.float64),
        target_pos.to(dtype=torch.float64),
    ) is False

    rgb0 = torch.zeros((3, 144, 256), dtype=torch.float32)
    rgb1, _ = _render_projected_player_view(target_pos, vm1, proj)
    rgb2, _ = _render_projected_player_view(target_pos, vm2, proj)
    stack_v = torch.stack([rgb0, rgb1, rgb2], dim=0)
    lat_v = vae.encode(stack_v).latent_dist.mean * sf
    lat_seq = lat_v.unsqueeze(0).unsqueeze(2).expand(bsz, views, frames, -1, -1, -1).clone()

    batch_no_ids = _make_synthetic_batch(bsz=bsz, views=views, frames=frames, seed=11, with_recon=False)
    batch_no_ids["latents"] = lat_seq.half()
    batch_no_ids["view_matrix"] = (
        torch.stack([vm0_stand, vm1, vm2], dim=0).view(1, views, 1, 4, 4).expand(bsz, views, frames, 4, 4).clone()
    )
    batch_no_ids["projection"] = proj.view(1, 1, 1, 4, 4).expand(bsz, views, frames, 4, 4).clone()
    batch_no_ids["plucker"] = compute_anchor_relative_plucker(
        batch_no_ids["view_matrix"], batch_no_ids["projection"], batch_no_ids["valid_frames"], batch_no_ids["camera_valid"]
    )
    batch_no_ids["alive"] = torch.zeros((bsz, frames, 10), dtype=torch.bool)
    batch_no_ids["alive"][:, :, 0] = True
    batch_no_ids["player_positions"] = torch.zeros((bsz, frames, 10, 3), dtype=torch.float32)
    batch_no_ids["player_positions"][:, :, 0] = target_pos
    assert "player_ids" not in batch_no_ids

    batch_with_ids = dict(batch_no_ids)
    batch_with_ids["player_ids"] = torch.tensor([[0, 1, 2]], dtype=torch.int64)

    model_ok = _FixedLatentRolloutModel(cfg, lat_seq)
    res_no_ids = offline_world.evaluate_stage3b_multiview(
        model_ok, [batch_no_ids], vae, scaling_factor=sf, context_frames=t_ctx, num_denoise_steps=2, device="cpu"
    )
    res_with_ids = offline_world.evaluate_stage3b_multiview(
        model_ok, [batch_with_ids], vae, scaling_factor=sf, context_frames=t_ctx, num_denoise_steps=2, device="cpu"
    )

    expected_pairs = 2 * (frames - t_ctx)
    assert res_no_ids["covisible_pairs"] == expected_pairs
    assert res_no_ids["covisible_pairs"] == res_with_ids["covisible_pairs"]
    assert res_no_ids["reprojection_iou"] > 0.90
    assert abs(res_no_ids["reprojection_iou"] - res_with_ids["reprojection_iou"]) < 1e-6

    # Also verify crouched self-POV eye height (pz + 46) is excluded without player_ids.
    batch_crouch = dict(batch_no_ids)
    batch_crouch["view_matrix"] = (
        torch.stack([vm0_crouch, vm1, vm2], dim=0).view(1, views, 1, 4, 4).expand(bsz, views, frames, 4, 4).clone()
    )
    res_crouch = offline_world.evaluate_stage3b_multiview(
        model_ok, [batch_crouch], vae, scaling_factor=sf, context_frames=t_ctx, num_denoise_steps=2, device="cpu"
    )
    assert res_crouch["covisible_pairs"] == expected_pairs
    assert res_crouch["reprojection_iou"] > 0.90


def test_compare_stage3b_seeds_stats() -> None:
    # Verify pure-Python Student-t p-value and bisected t_crit against exact critical values.
    assert abs(offline_world._student_t_two_sided_p(4.3026527299, 2) - 0.05) < 1e-6
    assert abs(offline_world._student_t_two_sided_p(3.1824463053, 3) - 0.05) < 1e-6
    assert abs(offline_world._student_t_crit_two_sided(0.05, 2) - 4.3026527299) < 1e-6
    assert abs(offline_world._student_t_crit_two_sided(0.05, 3) - 3.1824463053) < 1e-6

    # Reject < 3 seeds and mismatched seed IDs.
    with pytest.raises(ValueError, match="at least 3"):
        offline_world.compare_stage3b_seeds(
            [{"seed": 0, "val_loss": 0.2, "reprojection_iou": 0.6}, {"seed": 1, "val_loss": 0.2, "reprojection_iou": 0.6}],
            [{"seed": 0, "val_loss": 0.3, "reprojection_iou": 0.4}, {"seed": 1, "val_loss": 0.3, "reprojection_iou": 0.4}],
        )

    with pytest.raises(ValueError, match="Mismatched seed"):
        offline_world.compare_stage3b_seeds(
            [
                {"seed": 0, "val_loss": 0.2, "reprojection_iou": 0.6},
                {"seed": 1, "val_loss": 0.2, "reprojection_iou": 0.6},
                {"seed": 2, "val_loss": 0.2, "reprojection_iou": 0.6},
            ],
            [
                {"seed": 0, "val_loss": 0.3, "reprojection_iou": 0.4},
                {"seed": 1, "val_loss": 0.3, "reprojection_iou": 0.4},
                {"seed": 9, "val_loss": 0.3, "reprojection_iou": 0.4},
            ],
        )

    # Joint significant pass across 4 matched seeds (provided out-of-order to test seed alignment).
    synced = [
        {"seed": 2, "val_loss": 0.19, "reprojection_iou": 0.66},
        {"seed": 0, "val_loss": 0.20, "reprojection_iou": 0.62},
        {"seed": 3, "val_loss": 0.21, "reprojection_iou": 0.64},
        {"seed": 1, "val_loss": 0.18, "reprojection_iou": 0.65},
    ]
    unmatched = [
        {"seed": 0, "val_loss": 0.31, "reprojection_iou": 0.41},
        {"seed": 1, "val_loss": 0.30, "reprojection_iou": 0.43},
        {"seed": 2, "val_loss": 0.32, "reprojection_iou": 0.44},
        {"seed": 3, "val_loss": 0.33, "reprojection_iou": 0.42},
    ]
    res_pass = offline_world.compare_stage3b_seeds(synced, unmatched, alpha=0.05)
    assert res_pass["num_seeds"] == 4
    assert res_pass["significant_both"] is True
    assert res_pass["val_loss_reduction"]["ci_95_low"] > 0.0
    assert res_pass["reprojection_iou_improvement"]["ci_95_low"] > 0.0

    # Partial pass (loss significant, IoU noisy/non-significant) -> significant_both False.
    unmatched_partial = [
        {"seed": 0, "val_loss": 0.31, "reprojection_iou": 0.70},
        {"seed": 1, "val_loss": 0.30, "reprojection_iou": 0.40},
        {"seed": 2, "val_loss": 0.32, "reprojection_iou": 0.68},
        {"seed": 3, "val_loss": 0.33, "reprojection_iou": 0.42},
    ]
    res_partial = offline_world.compare_stage3b_seeds(synced, unmatched_partial, alpha=0.05)
    assert res_partial["val_loss_reduction"]["significant"] is True
    assert res_partial["reprojection_iou_improvement"]["significant"] is False
    assert res_partial["significant_both"] is False

    # Reversed direction (synced worse than unmatched) -> significant False.
    res_rev = offline_world.compare_stage3b_seeds(unmatched, synced, alpha=0.05)
    assert res_rev["val_loss_reduction"]["improved"] is False
    assert res_rev["val_loss_reduction"]["significant"] is False
    assert res_rev["significant_both"] is False

    # Zero-variance positive differences -> no NaN, zero_variance=True, p_value=0.0.
    synced_const = [{"seed": i, "val_loss": 0.2, "reprojection_iou": 0.6} for i in range(3)]
    unmatched_const = [{"seed": i, "val_loss": 0.3, "reprojection_iou": 0.4} for i in range(3)]
    res_const = offline_world.compare_stage3b_seeds(synced_const, unmatched_const)
    assert res_const["val_loss_reduction"]["zero_variance"] is True
    assert res_const["val_loss_reduction"]["p_value"] == 0.0
    assert res_const["significant_both"] is True


class _KnownTelemetryModel(FactDiTWorldModel):
    """Test subclass returning deterministic telemetry predictions for metric verification."""

    def __init__(self, config: FactDiTConfig, tel_pred: dict[str, torch.Tensor]) -> None:
        super().__init__(config)
        self.tel_pred = tel_pred

    @torch.no_grad()
    def rollout(
        self,
        context_latents: torch.Tensor,
        cond_dict: dict[str, Any],
        num_steps: int = 16,
        context_frames: int | None = None,
        horizon: int | None = None,
        causal_window: int | None = None,
        generator: torch.Generator | None = None,
        anchor_view_matrix: torch.Tensor | None = None,
        anchor_valid: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        t_ctx = context_latents.shape[2] if context_frames is None else int(context_frames)
        h_steps = int(horizon) if horizon is not None else 0
        t_total = t_ctx + h_steps
        bsz, views = context_latents.shape[:2]
        lat = torch.zeros((bsz, views, t_total, 4, 18, 32), dtype=torch.float32)
        tel_sliced = {k: v[:, :t_total].clone() for k, v in self.tel_pred.items()}
        return {"latents": lat, "telemetry": tel_sliced, "depth": None, "enemy_mask": None}


@pytest.mark.slow
def test_rollout_telemetry_metrics_and_short_sequences() -> None:
    cfg = _tiny_config()
    bsz, views, frames = 2, 2, 24
    t_ctx = 8
    batch = _make_synthetic_batch(bsz=bsz, views=views, frames=frames, seed=19)

    # Set controlled GT for future frames [8..24):
    # Only player 0 is alive on all future frames; player 1 is dead and NaN-poisoned in GT.
    batch["alive"] = torch.zeros((bsz, frames, 10), dtype=torch.bool)
    batch["alive"][:, :, 0] = True
    batch["player_positions"] = torch.zeros((bsz, frames, 10, 3), dtype=torch.float32)
    batch["player_positions"][:, :, 0] = torch.tensor([100.0, 200.0, 50.0])
    batch["player_positions"][:, :, 1] = float("nan")
    batch["player_hp"] = torch.zeros((bsz, frames, 10), dtype=torch.float32)
    batch["player_hp"][:, :, 0] = 80.0
    batch["player_hp"][:, :, 1] = float("nan")

    # Bomb planted on second half of horizon [16..24): 8 planted frames per batch item -> 16 total.
    batch["bomb_planted"] = torch.zeros((bsz, frames), dtype=torch.bool)
    batch["bomb_planted"][:, 16:] = True
    batch["bomb_coords"] = torch.zeros((bsz, frames, 3), dtype=torch.float32)
    batch["bomb_coords"][:, 16:] = torch.tensor([300.0, 400.0, 0.0])

    # Controlled predictions:
    # alive: exact on player 0 (TP = 2*16 = 32), 1 FP on player 2 at t=8 -> F1 = 64 / 65.
    pred_alive = torch.zeros((bsz, frames, 10), dtype=torch.bool)
    pred_alive[:, :, 0] = True
    pred_alive[0, 8, 2] = True
    # pos error: shift player 0 x by +3.0, y by +4.0 -> L2 = 5.0 exactly.
    pred_pos = batch["player_positions"].clone()
    pred_pos[:, :, 0, 0] += 3.0
    pred_pos[:, :, 0, 1] += 4.0
    pred_pos[:, :, 1] = 0.0
    # hp mae: 80 vs 70 -> MAE = 10.0 exactly.
    pred_hp = torch.full((bsz, frames, 10), 70.0, dtype=torch.float32)
    # bomb_planted: exact everywhere except 1 frame per item at t=8 -> acc = 30 / 32 = 0.9375.
    pred_bomb = batch["bomb_planted"].clone()
    pred_bomb[:, 8] = True
    # bomb_coords: shift z by +12.0 -> L2 = 12.0 exactly.
    pred_bc = batch["bomb_coords"].clone()
    pred_bc[:, 16:, 2] += 12.0

    tel_model = _KnownTelemetryModel(
        cfg,
        {
            "alive": pred_alive,
            "player_positions": pred_pos,
            "player_hp": pred_hp,
            "bomb_planted": pred_bomb,
            "bomb_coords": pred_bc,
        },
    )

    res = offline_world.evaluate_rollout_telemetry(
        tel_model,
        [batch],
        device="cpu",
        context_frames=t_ctx,
        horizons=(8, 16, 40, 80, 120),
        num_denoise_steps=2,
    )
    h16 = res["horizons"]["16"]
    assert h16["valid_scored_samples"] == 2
    assert abs(h16["alive_f1"] - (64.0 / 65.0)) < 1e-6
    assert abs(h16["player_pos_error"] - 5.0) < 1e-5
    assert abs(h16["hp_mae"] - 10.0) < 1e-5
    assert abs(h16["bomb_planted_acc"] - (30.0 / 32.0)) < 1e-6
    assert abs(h16["bomb_coords_error"] - 12.0) < 1e-5

    # Horizons longer than T - context_frames = 16 report 0 valid_scored_samples cleanly.
    for long_h in ("40", "80", "120"):
        assert res["horizons"][long_h]["valid_scored_samples"] == 0
        assert res["horizons"][long_h]["alive_f1"] is None
        assert res["horizons"][long_h]["bomb_coords_error"] is None

    # Horizon 8 has 0 bomb-planted GT frames -> bomb_coords_error is None cleanly.
    h8 = res["horizons"]["8"]
    assert h8["valid_scored_samples"] == 2
    assert h8["bomb_planted_frames"] == 0
    assert h8["bomb_coords_error"] is None

    # Real FactDiTWorldModel with 2D (B, T) weapon_select on full >=128-frame window.
    real_model = FactDiTWorldModel(cfg)
    long_batch = _make_synthetic_batch(bsz=1, views=2, frames=128, seed=23)
    long_batch["weapon_select"] = torch.zeros((1, 128), dtype=torch.int64)
    # Plant bomb at frame 24 so all three horizons (40, 80, 120 after context=8) contain planted frames.
    long_batch["bomb_planted"][:, 24:] = True
    long_batch["bomb_coords"][:, 24:] = torch.tensor([50.0, 20.0, 10.0])
    res_long = offline_world.evaluate_rollout_telemetry(
        real_model,
        [long_batch],
        device="cpu",
        context_frames=8,
        horizons=(40, 80, 120),
        num_denoise_steps=1,
        causal_window=16,
    )
    for h_key in ("40", "80", "120"):
        entry = res_long["horizons"][h_key]
        assert entry["valid_scored_samples"] == 1
        assert math.isfinite(entry["alive_f1"])
        assert math.isfinite(entry["player_pos_error"])
        assert math.isfinite(entry["hp_mae"])
        assert math.isfinite(entry["bomb_planted_acc"])
        assert entry["bomb_coords_error"] is not None and math.isfinite(entry["bomb_coords_error"])


@pytest.mark.slow
def test_offline_world_cli_dry_run_and_strict_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # Subprocess --help check confirming PEP 420 namespace package import without __init__.py.
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    help_proc = subprocess.run(
        [sys.executable, "-m", "cs2rl.eval.offline_world", "--help"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--dry-run" in help_proc.stdout
    assert "--allow-unsafe-pickle" in help_proc.stdout

    # Save a CheckpointManager smoke_recon checkpoint.
    cfg_recon = _tiny_config(recon_aux_enabled=True)
    model = FactDiTWorldModel(cfg_recon)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    mgr = CheckpointManager(run_dir=tmp_path / "run", save_every_seconds=9999.0)
    yaml_cfg = {
        "vae": {
            "backend": "mock",
            "model_id": "mock",
            "scaling_factor": 0.13025,
        },
        "model": {
            "arch": "FactDiT-Test",
            "hidden_dim": 64,
            "depth": 2,
            "num_heads": 4,
            "mlp_ratio": 2.0,
            "telemetry_head": {"enabled": True, "hidden_dim": 64},
            "recon_aux": {"enabled": False},
        },
        "training": {
            "stages": {
                "smoke_recon": {"recon_aux_enabled": True},
            }
        },
        "eval": {
            "rollout_context_frames": 8,
            "rollout_horizons_frames": [40, 80, 120],
            "num_denoise_steps": 4,
        },
    }
    cfg_path = tmp_path / "world_model.yaml"
    cfg_path.write_text(yaml.safe_dump(yaml_cfg), encoding="utf-8")
    ckpt_path = mgr.save(model=model, optimizer=opt, global_step=3, config=yaml_cfg)

    # Save a protocol-4 V=4, T=16 shard with recon depth/mask.
    shard_dir = tmp_path / "shards"
    b = _make_synthetic_batch(bsz=1, views=4, frames=16, seed=31, with_recon=True)
    shard_payload = {
        "latents": b["latents"],
        "delta_pitch": b["delta_pitch"],
        "delta_yaw": b["delta_yaw"],
        "buttons": b["buttons"].to(torch.uint8),
        "weapon_select": b["weapon_select"],
        "is_scoped": b["is_scoped"],
        "fx": b["fx"],
        "view_matrix": b["view_matrix"],
        "projection": b["projection"],
        "valid_frames": b["valid_frames"],
        "camera_valid": b["camera_valid"],
        "alive": b["alive"],
        "player_positions": b["player_positions"],
        "player_hp": b["player_hp"],
        "bomb_planted": b["bomb_planted"],
        "bomb_coords": b["bomb_coords"],
        "depth": b["depth"],
        "enemy_mask": b["enemy_mask"],
    }
    save_world_latent_shard(shard_payload, shard_dir / "match=m0" / "shard_0000.pt")

    out_json = tmp_path / "eval_out.json"
    rc = offline_world.main(
        [
            "--config",
            str(cfg_path),
            "--stage",
            "smoke_recon",
            "--dry-run",
            "--checkpoint",
            str(ckpt_path),
            "--data-dir",
            str(shard_dir),
            "--device",
            "cpu",
            "--vae-backend",
            "mock",
            "--flow-backend",
            "simple",
            "--horizons",
            "8",
            "40",
            "80",
            "120",
            "--context-frames",
            "8",
            "--allow-unsafe-pickle",
            "--out-json",
            str(out_json),
        ]
    )
    assert rc == 0
    captured = capsys.readouterr().out
    assert "Stage 3a Optical-Flow Motion EPE" in captured
    assert "Stage 3b Multi-View Evaluation" in captured
    assert "Rollout Telemetry Metrics" in captured

    def _reject_nan(const: str) -> Any:
        raise ValueError(f"Non-finite JSON constant: {const}")

    parsed = json.loads(out_json.read_text(encoding="utf-8"), parse_constant=_reject_nan)
    assert parsed["dry_run"] is True
    assert parsed["stage"] == "smoke_recon"
    assert parsed["device"] == "cpu"
    assert parsed["stage3a"]["valid_flow_pairs"] > 0
    assert parsed["stage3b"]["val_loss"] is not None
    assert parsed["stage3b"]["recon_depth_warp_iou"] is not None
    assert parsed["rollout_telemetry"]["horizons"]["8"]["valid_scored_samples"] == 1
    assert parsed["rollout_telemetry"]["horizons"]["40"]["valid_scored_samples"] == 0

    # Also test seed-comparison-only CLI mode via --stage stage3b + seed JSONs.
    synced_json = tmp_path / "synced.json"
    unmatched_json = tmp_path / "unmatched.json"
    cmp_out_json = tmp_path / "cmp_out.json"
    synced_json.write_text(
        json.dumps([{"seed": i, "val_loss": 0.20 + 0.01 * i, "reprojection_iou": 0.65 + 0.01 * i} for i in range(3)]),
        encoding="utf-8",
    )
    unmatched_json.write_text(
        json.dumps([{"seed": i, "val_loss": 0.35 + 0.01 * i, "reprojection_iou": 0.40 + 0.01 * i} for i in range(3)]),
        encoding="utf-8",
    )
    rc_cmp = offline_world.main(
        [
            "--stage",
            "stage3b",
            "--synced-runs-json",
            str(synced_json),
            "--unmatched-runs-json",
            str(unmatched_json),
            "--out-json",
            str(cmp_out_json),
        ]
    )
    assert rc_cmp == 0
    cmp_parsed = json.loads(cmp_out_json.read_text(encoding="utf-8"), parse_constant=_reject_nan)
    assert cmp_parsed["stage3b_seed_comparison"]["significant_both"] is True


def test_anchor_relative_position_round_trip_and_decode():
    from cs2rl.env.engine import build_cs2_view_matrix
    from cs2rl.models.world_model import (
        anchor_to_world_positions,
        select_anchor_view_matrices,
        world_to_anchor_positions,
    )

    rng = np.random.default_rng(1234)
    bsz, views, frames = 4, 3, 6
    vm = np.zeros((bsz, views, frames, 4, 4), dtype=np.float32)
    valid_frames = np.ones((bsz, views, frames), dtype=bool)
    camera_valid = np.ones((bsz, views, frames), dtype=bool)
    expected_anchors = np.zeros((bsz, 4, 4), dtype=np.float64)

    for b in range(bsz):
        for v in range(views):
            for t in range(frames):
                eye = rng.uniform(-2500.0, 2500.0, size=3)
                pitch = float(rng.uniform(-60.0, 60.0))
                yaw = float(rng.uniform(-180.0, 180.0))
                vm[b, v, t] = build_cs2_view_matrix(eye, pitch, yaw)

    # Force non-trivial anchor selection on items 1..3:
    # item 1: v=0,t=0 invalid camera; v=0,t=1 singular -> anchor should be (v=0, t=2)
    camera_valid[1, 0, 0] = False
    vm[1, 0, 1] = 0.0
    expected_anchors[0] = vm[0, 0, 0].astype(np.float64)
    expected_anchors[1] = vm[1, 0, 2].astype(np.float64)
    # item 2: all v=0 dead, v=1,t=0 NaN -> anchor should be (v=1, t=1)
    valid_frames[2, 0, :] = False
    vm[2, 1, 0] = np.nan
    expected_anchors[2] = vm[2, 1, 1].astype(np.float64)
    # item 3: valid at (0, 0)
    expected_anchors[3] = vm[3, 0, 0].astype(np.float64)

    vm_t = torch.from_numpy(vm)
    vf_t = torch.from_numpy(valid_frames)
    cv_t = torch.from_numpy(camera_valid)

    anchor_vm, anchor_valid = select_anchor_view_matrices(vm_t, vf_t, cv_t)
    assert anchor_valid.tolist() == [True, True, True, True]
    np.testing.assert_allclose(anchor_vm.numpy(), expected_anchors, atol=1e-6)

    # Round-trip player positions and bomb coords in float32 and float64
    gen = torch.Generator(device="cpu").manual_seed(77)
    pos_w = (torch.randn((bsz, frames, 10, 3), generator=gen, dtype=torch.float32) * 1800.0)
    bc_w = (torch.randn((bsz, frames, 3), generator=gen, dtype=torch.float32) * 1800.0)

    pos_rel = world_to_anchor_positions(pos_w, anchor_vm)
    pos_rec = anchor_to_world_positions(pos_rel, anchor_vm)
    torch.testing.assert_close(pos_rec, pos_w, atol=1e-3, rtol=1e-5)

    bc_rel = world_to_anchor_positions(bc_w, anchor_vm)
    bc_rec = anchor_to_world_positions(bc_rel, anchor_vm)
    torch.testing.assert_close(bc_rec, bc_w, atol=1e-3, rtol=1e-5)

    # Float64 round-trip is exact to machine precision
    pos_w64 = pos_w.to(torch.float64)
    pos_rec64 = anchor_to_world_positions(world_to_anchor_positions(pos_w64, anchor_vm), anchor_vm)
    torch.testing.assert_close(pos_rec64, pos_w64, atol=1e-9, rtol=1e-12)

    # Anchor camera eye maps to [0, 0, 0] in the anchor frame (matches Plucker origin=0 at anchor)
    anchor_eyes = torch.linalg.inv(anchor_vm)[:, :3, 3].unsqueeze(1)
    anchor_eyes_rel = world_to_anchor_positions(anchor_eyes, anchor_vm)
    torch.testing.assert_close(anchor_eyes_rel, torch.zeros_like(anchor_eyes_rel), atol=1e-9, rtol=0.0)

    # decode_telemetry with anchor_view_matrix recovers exact map coordinates, and NaNs invalid anchors
    cfg = _tiny_factdit_config()
    model = FactDiTWorldModel(cfg)
    tel_pred = {
        "alive_logits": torch.zeros((bsz, frames, 10)),
        "player_positions": pos_rel / cfg.pos_scale,
        "player_hp": torch.ones((bsz, frames, 10)),
        "bomb_planted_logit": torch.zeros((bsz, frames)),
        "bomb_coords": bc_rel / cfg.pos_scale,
    }
    av_partial = torch.tensor([True, True, False, True], dtype=torch.bool)
    decoded = model.decode_telemetry(
        tel_pred, anchor_view_matrix=anchor_vm, anchor_valid=av_partial
    )
    for idx in (0, 1, 3):
        torch.testing.assert_close(decoded["player_positions"][idx], pos_w[idx], atol=1e-3, rtol=1e-5)
        torch.testing.assert_close(decoded["bomb_coords"][idx], bc_w[idx], atol=1e-3, rtol=1e-5)
    assert torch.isnan(decoded["player_positions"][2]).all()
    assert torch.isnan(decoded["bomb_coords"][2]).all()


def test_anchor_relative_invalid_anchor_masking():
    from cs2rl.env.engine import build_cs2_view_matrix
    from cs2rl.models.world_model import select_anchor_view_matrices

    cfg = _tiny_factdit_config()
    model = FactDiTWorldModel(cfg)
    model.eval()

    batch = _make_world_batch(bsz=3, views=2, frames=4, seed=202)
    vm = torch.zeros((3, 2, 4, 4, 4), dtype=torch.float32)
    # Item 0: valid rigid camera
    vm[0] = torch.from_numpy(build_cs2_view_matrix([500.0, -400.0, 64.0], 10.0, 45.0))
    # Item 1: camera_valid all False
    vm[1] = torch.from_numpy(build_cs2_view_matrix([100.0, 200.0, 64.0], 0.0, 0.0))
    batch["camera_valid"][1] = False
    # Item 2: singular / non-finite view matrices
    vm[2, 0] = 0.0
    vm[2, 1] = float("nan")
    batch["view_matrix"] = vm

    _, anchor_valid = select_anchor_view_matrices(
        batch["view_matrix"], batch["valid_frames"], batch["camera_valid"]
    )
    assert anchor_valid.tolist() == [True, False, False]

    tau = torch.zeros((3, 2, 4), dtype=torch.float32)
    eps = torch.zeros_like(batch["latents"])

    batch_a = {k: v.clone() for k, v in batch.items()}
    batch_b = {k: v.clone() for k, v in batch.items()}
    # Perturb invalid-anchor items massively (including NaN) — must not affect pos/bc loss or xy err
    batch_b["player_positions"][1] = 1e9
    batch_b["player_positions"][2] = float("nan")
    batch_b["bomb_coords"][1] = -1e9
    batch_b["bomb_coords"][2] = float("nan")

    loss_a, ld_a = model.compute_loss(batch_a, noise_levels=tau, noise=eps)
    loss_b, ld_b = model.compute_loss(batch_b, noise_levels=tau, noise=eps)

    assert torch.isfinite(loss_a) and torch.isfinite(loss_b)
    torch.testing.assert_close(ld_a["telemetry_pos_loss"], ld_b["telemetry_pos_loss"])
    torch.testing.assert_close(ld_a["telemetry_bomb_coords_loss"], ld_b["telemetry_bomb_coords_loss"])
    torch.testing.assert_close(ld_a["telemetry_player_xy_err"], ld_b["telemetry_player_xy_err"])
    assert float(ld_a["telemetry_pos_loss"].item()) > 0.0
    assert float(ld_a["telemetry_player_xy_err"].item()) > 0.0

    # Missing view_matrix masks out position and bomb_coords losses cleanly
    batch_no_vm = {k: v.clone() for k, v in batch_a.items() if k != "view_matrix"}
    loss_novm, ld_novm = model.compute_loss(batch_no_vm, noise_levels=tau, noise=eps)
    assert torch.isfinite(loss_novm)
    assert float(ld_novm["telemetry_pos_loss"].item()) == 0.0
    assert float(ld_novm["telemetry_bomb_coords_loss"].item()) == 0.0


def test_evaluate_validation_logs_player_xy_err_and_baseline():
    from cs2rl.env.engine import build_cs2_view_matrix
    from cs2rl.train.train_world import evaluate_validation

    cfg = _tiny_factdit_config()
    model = FactDiTWorldModel(cfg)
    b1 = _make_world_batch(bsz=2, views=2, frames=4, seed=301)
    b2 = _make_world_batch(bsz=2, views=2, frames=4, seed=302)
    b1["view_matrix"][0] = torch.from_numpy(build_cs2_view_matrix([1000.0, 500.0, 64.0], 5.0, 30.0))
    b1["view_matrix"][1] = torch.from_numpy(build_cs2_view_matrix([-800.0, 900.0, 64.0], -5.0, 120.0))
    b2["view_matrix"][0] = torch.from_numpy(build_cs2_view_matrix([300.0, -1200.0, 64.0], 0.0, -90.0))
    b2["view_matrix"][1] = torch.from_numpy(build_cs2_view_matrix([-1500.0, -600.0, 64.0], 15.0, 175.0))

    metrics = evaluate_validation(model, [b1, b2], torch.device("cpu"), eval_seed=7)
    assert "val_player_xy_err" in metrics
    assert "val_player_xy_baseline" in metrics
    assert math.isfinite(metrics["val_player_xy_err"]) and metrics["val_player_xy_err"] > 0.0
    assert math.isfinite(metrics["val_player_xy_baseline"]) and metrics["val_player_xy_baseline"] > 0.0

    # Verify baseline matches dataset-wide constant-mean XY error across both batches
    all_xy = np.concatenate(
        [
            b1["player_positions"][..., :2].reshape(-1, 2).numpy().astype(np.float64),
            b2["player_positions"][..., :2].reshape(-1, 2).numpy().astype(np.float64),
        ],
        axis=0,
    )
    expected_baseline = float(np.linalg.norm(all_xy - all_xy.mean(axis=0, keepdims=True), axis=-1).mean())
    assert abs(metrics["val_player_xy_baseline"] - expected_baseline) < 1e-4
