"""Tests for action aggregation, state normalization, maxpool masks, Plucker rays, and LRU cache."""

import os

import numpy as np

from cs2rl.data.hub import BoundedShardCache
from cs2rl.data.schema import (
    ACTIONS_DTYPE,
    BUTTON_INDEX,
    STATE_DIM,
    STATE_DTYPE,
    aggregate_actions,
    downsample_binary_mask_maxpool,
    encode_state_vector,
    extract_enemy_body_mask,
    pack_buttons,
    plucker_rays_from_cameras,
    unpack_buttons,
)


def test_button_pack_unpack_roundtrip():
    bits = np.array([0, 1, 0b101010101010, (1 << 12) - 1], dtype=np.uint16)
    unpacked = unpack_buttons(bits)
    assert unpacked.shape == (4, 12)
    repacked = pack_buttons(unpacked)
    np.testing.assert_array_equal(repacked, bits)


def test_aggregate_actions_preserves_brief_presses_and_sums_mouse():
    arr = np.zeros(4, dtype=ACTIONS_DTYPE)
    arr["tick"] = [100, 102, 104, 106]
    arr["delta_pitch"] = [0.5, 1.5, -1.0, 0.25]
    arr["delta_yaw"] = [2.0, -0.5, 3.0, 1.0]
    arr["buttons"][0] = 1 << BUTTON_INDEX["forward"]
    arr["buttons"][1] = 1 << BUTTON_INDEX["jump"]
    arr["buttons"][2] = 1 << BUTTON_INDEX["fire"]
    arr["weapon_select"] = [0, 7, 0, 0]

    agg = aggregate_actions(arr, factor=2)
    np.testing.assert_allclose(agg["delta_pitch"], [2.0, -0.75])
    np.testing.assert_allclose(agg["delta_yaw"], [1.5, 4.0])
    assert agg["buttons"][0, BUTTON_INDEX["forward"]] == 1.0
    assert agg["buttons"][0, BUTTON_INDEX["jump"]] == 1.0
    assert agg["buttons"][1, BUTTON_INDEX["fire"]] == 1.0
    assert int(agg["weapon_select"][0]) == 7
    assert int(agg["weapon_select"][1]) == 0


def test_encode_state_vector_handles_uint16_ammo_reserve_and_sentinels():
    assert STATE_DTYPE["ammo_reserve"] == np.dtype(np.uint16)
    st = np.zeros(2, dtype=STATE_DTYPE)
    st["pitch"][0] = np.nan
    st["pos_x"][0] = np.inf
    st["health"][0] = 255
    st["ammo_reserve"][0] = 65535  # uint16 unknown sentinel
    st["balance"][0] = 65535
    st["player_alive"][1] = 1
    st["health"][1] = 100
    st["ammo_reserve"][1] = 90
    st["team_num"][1] = 3

    vec = encode_state_vector(st)
    assert vec.shape == (2, STATE_DIM)
    assert np.isfinite(vec).all()
    assert vec[0, 16] == 0.0  # unknown ammo_reserve -> 0
    np.testing.assert_allclose(vec[1, 16], 90.0 / 120.0, atol=1e-5)
    assert vec[0, 18] == 0.0
    assert vec[1, 18] == 1.0


def test_maxpool_enemy_mask_preserves_single_pixel_distant_enemy():
    # Single enemy pixel in 720p must survive downsampling to 448x252 with 0% dropout.
    label_img = np.zeros((1, 720, 1280), dtype=np.uint8)
    label_img[0, 359, 641] = 2 + 7  # enemy pov_idx=7
    label_img[0, 360, 640] = 2 + 1  # teammate pov_idx=1
    pov_teams = {i: ("CT" if i < 5 else "T") for i in range(10)}
    enemy_full = extract_enemy_body_mask(label_img, viewer_team="CT", pov_teams=pov_teams)
    assert int(enemy_full.sum()) == 1

    pooled = downsample_binary_mask_maxpool(enemy_full, height=252, width=448)
    assert pooled.shape == (1, 252, 448)
    assert int(pooled.sum()) == 1


def test_plucker_rays_world_and_anchor_relative():
    view = np.eye(4, dtype=np.float32)
    view[:3, 3] = [-100.0, -200.0, -300.0]
    proj = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 16.0 / 9.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, -0.1],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    rays = plucker_rays_from_cameras(view[None, ...], proj[None, ...], height=9, width=16)
    assert rays.shape == (1, 6, 9, 16)
    dirs = rays[0, :3]
    moms = rays[0, 3:]
    np.testing.assert_allclose(np.linalg.norm(dirs, axis=0), 1.0, atol=1e-5)
    np.testing.assert_allclose(np.sum(dirs * moms, axis=0), 0.0, atol=1e-5)

    # Anchor-relative to itself: camera origin in anchor frame is (0, 0, 0), so moments == 0.
    rel = plucker_rays_from_cameras(
        view[None, ...], proj[None, ...], height=9, width=16, anchor_view_matrix=view
    )
    np.testing.assert_allclose(rel[0, 3:], 0.0, atol=1e-5)


def test_bounded_shard_cache_evicts_oldest(tmp_path):
    cache = BoundedShardCache(tmp_path, max_bytes=2500)
    files = []
    for i in range(4):
        p = tmp_path / f"00000{i}.tar"
        p.write_bytes(b"x" * 1000)
        os.utime(p, (1000 + i * 10, 1000 + i * 10))
        files.append(p)

    removed = cache.evict_if_needed(keep={files[-1]})
    assert len(removed) == 2
    assert not files[0].exists()
    assert not files[1].exists()
    assert files[2].exists()
    assert files[3].exists()
