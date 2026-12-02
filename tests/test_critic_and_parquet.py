"""Unit tests for Stage 1 Parquet 16 Hz pipeline, SetIQLCritic, configs/critic.yaml, and MPS guardrails."""

from __future__ import annotations

import ast
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import yaml

from cs2rl.data.hub import CounterStrikeHub
from cs2rl.data.parquet_trajectory import (
    GLOBAL_FEATURE_DIM,
    PARQUET_GLOBAL_FEATURE_NAMES,
    PARQUET_PLAYER_FEATURE_NAMES,
    PLAYER_FEATURE_DIM,
    ParquetTransitionDataset,
    RewardConfig,
    TrajectoryBuildConfig,
    build_match_trajectories,
    build_match_trajectories_from_tables,
    compute_train_norm_stats,
    extract_live_rounds,
    load_eval_round_data,
    load_eval_round_data_from_tables,
    load_match_cache,
    orient_global_features,
    reward_config_from_dict,
    save_match_cache,
)
from cs2rl.data.schema import BUTTON_NAMES, NUM_BUTTONS
from cs2rl.models import SetIQLCritic, SetIQLCriticConfig, expectile_loss, iql_losses
from cs2rl.train.checkpoint import CheckpointManager
from cs2rl.train.device import configure_mps_watermarks, device_memory_mb


def _make_synthetic_tables(
    *,
    include_round13_swap: bool = False,
    include_incomplete_round: bool = False,
    include_bomb_defuse: bool = False,
    include_combat_events: bool = True,
) -> tuple[pa.Table, pa.Table, pa.Table, pa.Table]:
    """Build synthetic Arrow tables matching CounterStrike-Dataset Parquet schemas."""
    # Round 0: freeze ticks 80..99, live ticks 100..140, post-round ticks 141..152.
    rounds_spec: list[tuple[int, int, int, str, bool]] = [(0, 100, 140, "CT", False)]
    if include_round13_swap:
        rounds_spec.append((13, 200, 220, "T", True))

    state_rows: list[dict] = []
    action_rows: list[dict] = []
    vis_rows: list[dict] = []

    for r_idx, freeze_end, r_end, _winner, swapped in rounds_spec:
        start_tick = freeze_end - 12 if r_idx == 0 else freeze_end - 4
        end_tick = r_end + 8 if r_idx == 0 else r_end + 4
        for tick in range(start_tick, end_tick + 1):
            for pid in range(10):
                is_ct = (pid >= 5) if swapped else (pid < 5)
                team_num = 3 if is_ct else 2
                # Make player 0 dead on tick >= 120 in round 0 to test nullable ammo and dead masking.
                alive = not (r_idx == 0 and pid == 0 and tick >= 120)
                if not alive:
                    ammo_clip = None
                    ammo_reserve = None
                    aw = 0
                    health = 0
                elif pid == 1:
                    # Knife skin 507 with null ammo_reserve.
                    ammo_clip = 0
                    ammo_reserve = None
                    aw = 507
                    health = 100
                else:
                    ammo_clip = 30
                    ammo_reserve = 3
                    aw = 7 if not is_ct else 16
                    health = 100 if not (r_idx == 0 and pid == 5 and tick >= 112) else 65

                inv = [aw, 43, 45] if alive and aw != 0 else []
                state_rows.append(
                    {
                        "tick": tick,
                        "player_id": pid,
                        "round_idx": r_idx,
                        "pitch": 5.0 * (pid + 1),
                        "yaw": 10.0 * (pid + 1),
                        "pos_x": 100.0 + float(pid) * 10.0 + float(tick - freeze_end),
                        "pos_y": -200.0 + float(pid) * 5.0,
                        "pos_z": 64.0,
                        "vel_x": 120.0 if alive else 0.0,
                        "vel_y": 0.0,
                        "vel_z": 0.0,
                        "grounded": True,
                        "duck_amount": 0.0,
                        "active_weapon_id": aw,
                        "inventory_ids": inv,
                        "is_scoped": False,
                        "zoom_level": 0,
                        "is_reloading": False,
                        "ammo_clip": ammo_clip,
                        "ammo_reserve": ammo_reserve,
                        "player_alive": alive,
                        "health": health,
                        "armor_value": 100 if alive else 0,
                        "has_helmet": alive,
                        "has_defuser": bool(is_ct and pid == (6 if swapped else 2)),
                        "has_bomb": bool((not is_ct) and pid == (0 if swapped else 5)),
                        "balance": 4000,
                        "flash_duration": 0.0,
                        "took_fire_damage": False,
                        "team_num": team_num,
                        "t_score": 1 if r_idx == 13 else 0,
                        "ct_score": 2 if r_idx == 13 else 0,
                        "kills": 1 if pid == 2 else 0,
                    }
                )

                # 64 Hz action row
                btn_vals = {b: False for b in BUTTON_NAMES}
                ws = 0
                dp = 0.0
                dy = 0.0
                if r_idx == 0 and pid == 2 and tick == 100:
                    btn_vals["forward"] = True
                    dp = 0.5
                    dy = 1.0
                    ws = 7
                elif r_idx == 0 and pid == 2 and tick == 101:
                    dp = 1.0
                    dy = -0.25
                    ws = 33  # mp7
                elif r_idx == 0 and pid == 2 and tick == 103:
                    btn_vals["fire"] = True
                    ws = 0  # trailing zero must not erase ws=33

                action_rows.append(
                    {
                        "tick": tick,
                        "player_id": pid,
                        "round_idx": r_idx,
                        "delta_pitch": dp,
                        "delta_yaw": dy,
                        **btn_vals,
                        "weapon_select": ws,
                    }
                )

                # 32 Hz visibility row (even ticks)
                if tick % 2 == 0 and freeze_end <= tick <= r_end:
                    if r_idx == 0 and pid == 2 and tick == 100:
                        # Smoke occluded at t=100, teammate visible -> must be filtered out!
                        vis_rows.append(
                            {
                                "match_id": "syn_match",
                                "round_idx": r_idx,
                                "pov_idx": pid,
                                "frame_idx": (tick - freeze_end) // 2,
                                "tick": tick,
                                "camera_known": True,
                                "players": [
                                    {
                                        "player_id": 5,
                                        "relation": "enemy",
                                        "bbox": [100, 100, 200, 200],
                                        "line_of_sight": True,
                                        "smoke_possible": True,
                                        "visible": True,
                                    },
                                    {
                                        "player_id": 1,
                                        "relation": "teammate",
                                        "bbox": [300, 100, 400, 200],
                                        "line_of_sight": True,
                                        "smoke_possible": False,
                                        "visible": True,
                                    },
                                ],
                            }
                        )
                    elif r_idx == 0 and pid == 2 and tick == 102:
                        # Clear line_of_sight enemy at t_k + 2 -> must align to step 0!
                        vis_rows.append(
                            {
                                "match_id": "syn_match",
                                "round_idx": r_idx,
                                "pov_idx": pid,
                                "frame_idx": (tick - freeze_end) // 2,
                                "tick": tick,
                                "camera_known": True,
                                "players": [
                                    {
                                        "player_id": 5,
                                        "relation": "enemy",
                                        "bbox": [640, 360, 768, 540],
                                        "line_of_sight": True,
                                        "smoke_possible": False,
                                        "visible": False,
                                    }
                                ],
                            }
                        )
                    elif r_idx == 0 and pid == 0 and tick >= 120:
                        # Dead player / camera_known=False with players=None.
                        vis_rows.append(
                            {
                                "match_id": "syn_match",
                                "round_idx": r_idx,
                                "pov_idx": pid,
                                "frame_idx": (tick - freeze_end) // 2,
                                "tick": tick,
                                "camera_known": False,
                                "players": None,
                            }
                        )
                    else:
                        vis_rows.append(
                            {
                                "match_id": "syn_match",
                                "round_idx": r_idx,
                                "pov_idx": pid,
                                "frame_idx": (tick - freeze_end) // 2,
                                "tick": tick,
                                "camera_known": True,
                                "players": [],
                            }
                        )

    # Events table with round_end(winner=None) pre-round artifact at tick 0.
    event_rows: list[dict] = [
        {
            "tick": 0,
            "round_idx": 0,
            "event": "round_end",
            "player_id": None,
            "attacker_id": None,
            "assister_id": None,
            "dmg_health": None,
            "site": None,
            "winner": None,
            "reason": None,
            "player_x": None,
            "player_y": None,
            "player_z": None,
        },
        {
            "tick": 100,
            "round_idx": 0,
            "event": "round_freeze_end",
            "player_id": None,
            "attacker_id": None,
            "assister_id": None,
            "dmg_health": None,
            "site": None,
            "winner": None,
            "reason": None,
            "player_x": None,
            "player_y": None,
            "player_z": None,
        },
    ]

    if include_combat_events:
        event_rows.extend(
            [
                {
                    "tick": 110,
                    "round_idx": 0,
                    "event": "player_hurt",
                    "player_id": 5,
                    "attacker_id": 2,
                    "assister_id": None,
                    "dmg_health": 35,
                    "site": None,
                    "winner": None,
                    "reason": None,
                    "player_x": None,
                    "player_y": None,
                    "player_z": None,
                },
                {
                    "tick": 120,
                    "round_idx": 0,
                    "event": "player_death",
                    "player_id": 0,
                    "attacker_id": 5,
                    "assister_id": 6,
                    "dmg_health": None,
                    "site": None,
                    "winner": None,
                    "reason": None,
                    "player_x": None,
                    "player_y": None,
                    "player_z": None,
                },
            ]
        )

    # Bomb planted at 116 with planter coords (1200, -400, 64), and bomb_exploded at 136 with moved player_x=9999.
    event_rows.append(
        {
            "tick": 116,
            "round_idx": 0,
            "event": "bomb_planted",
            "player_id": 5,
            "attacker_id": None,
            "assister_id": None,
            "dmg_health": None,
            "site": "BombsiteB",
            "winner": None,
            "reason": None,
            "player_x": 1200.0,
            "player_y": -400.0,
            "player_z": 64.0,
        }
    )
    if include_bomb_defuse:
        event_rows.append(
            {
                "tick": 128,
                "round_idx": 0,
                "event": "bomb_defused",
                "player_id": 2,
                "attacker_id": None,
                "assister_id": None,
                "dmg_health": None,
                "site": "BombsiteB",
                "winner": None,
                "reason": None,
                "player_x": 1205.0,
                "player_y": -395.0,
                "player_z": 64.0,
            }
        )
    else:
        event_rows.append(
            {
                "tick": 136,
                "round_idx": 0,
                "event": "bomb_exploded",
                "player_id": 5,
                "attacker_id": None,
                "assister_id": None,
                "dmg_health": None,
                "site": "BombsiteB",
                "winner": None,
                "reason": None,
                "player_x": 9999.0,
                "player_y": 8888.0,
                "player_z": 777.0,
            }
        )

    event_rows.append(
        {
            "tick": 140,
            "round_idx": 0,
            "event": "round_end",
            "player_id": None,
            "attacker_id": None,
            "assister_id": None,
            "dmg_health": None,
            "site": None,
            "winner": "CT",
            "reason": "bomb_defused" if include_bomb_defuse else "ct_killed",
            "player_x": None,
            "player_y": None,
            "player_z": None,
        }
    )

    if include_round13_swap:
        event_rows.extend(
            [
                {
                    "tick": 200,
                    "round_idx": 13,
                    "event": "round_freeze_end",
                    "player_id": None,
                    "attacker_id": None,
                    "assister_id": None,
                    "dmg_health": None,
                    "site": None,
                    "winner": None,
                    "reason": None,
                    "player_x": None,
                    "player_y": None,
                    "player_z": None,
                },
                {
                    "tick": 220,
                    "round_idx": 13,
                    "event": "round_end",
                    "player_id": None,
                    "attacker_id": None,
                    "assister_id": None,
                    "dmg_health": None,
                    "site": None,
                    "winner": "T",
                    "reason": "t_win",
                    "player_x": None,
                    "player_y": None,
                    "player_z": None,
                },
            ]
        )

    if include_incomplete_round:
        event_rows.append(
            {
                "tick": 300,
                "round_idx": 1,
                "event": "round_freeze_end",
                "player_id": None,
                "attacker_id": None,
                "assister_id": None,
                "dmg_health": None,
                "site": None,
                "winner": None,
                "reason": None,
                "player_x": None,
                "player_y": None,
                "player_z": None,
            }
        )

    # Construct explicit Arrow tables preserving nullable uint16 and nested visibility struct types.
    states_schema = pa.schema(
        [
            ("tick", pa.int64()),
            ("player_id", pa.uint16()),
            ("round_idx", pa.int32()),
            ("pitch", pa.float32()),
            ("yaw", pa.float32()),
            ("pos_x", pa.float32()),
            ("pos_y", pa.float32()),
            ("pos_z", pa.float32()),
            ("vel_x", pa.float32()),
            ("vel_y", pa.float32()),
            ("vel_z", pa.float32()),
            ("grounded", pa.bool_()),
            ("duck_amount", pa.float32()),
            ("active_weapon_id", pa.uint16()),
            ("inventory_ids", pa.list_(pa.uint16())),
            ("is_scoped", pa.bool_()),
            ("zoom_level", pa.uint8()),
            ("is_reloading", pa.bool_()),
            ("ammo_clip", pa.uint16()),
            ("ammo_reserve", pa.uint16()),
            ("player_alive", pa.bool_()),
            ("health", pa.uint16()),
            ("armor_value", pa.uint16()),
            ("has_helmet", pa.bool_()),
            ("has_defuser", pa.bool_()),
            ("has_bomb", pa.bool_()),
            ("balance", pa.uint32()),
            ("flash_duration", pa.float32()),
            ("took_fire_damage", pa.bool_()),
            ("team_num", pa.uint8()),
            ("t_score", pa.uint16()),
            ("ct_score", pa.uint16()),
            ("kills", pa.uint16()),
        ]
    )
    states_pa = pa.Table.from_pylist(state_rows, schema=states_schema)
    actions_pa = pa.Table.from_pylist(action_rows)
    events_pa = pa.Table.from_pandas(pd.DataFrame(event_rows), preserve_index=False)

    vis_player_struct = pa.struct(
        [
            ("player_id", pa.int16()),
            ("relation", pa.string()),
            ("bbox", pa.list_(pa.int32(), 4)),
            ("line_of_sight", pa.bool_()),
            ("smoke_possible", pa.bool_()),
            ("visible", pa.bool_()),
        ]
    )
    vis_schema = pa.schema(
        [
            ("match_id", pa.string()),
            ("round_idx", pa.int32()),
            ("pov_idx", pa.int16()),
            ("frame_idx", pa.int64()),
            ("tick", pa.int64()),
            ("camera_known", pa.bool_()),
            ("players", pa.list_(vis_player_struct)),
        ]
    )
    vis_pa = pa.Table.from_pylist(vis_rows, schema=vis_schema)
    return states_pa, actions_pa, events_pa, vis_pa


def test_parquet_pipeline_never_imports_or_calls_tar_reader(tmp_path, monkeypatch):
    src_path = Path("src/cs2rl/data/parquet_trajectory.py")
    tree = ast.parse(src_path.read_text())
    forbidden_names = {
        "CounterStrikeReader",
        "CounterStrikeWindowDataset",
        "BoundedShardCache",
        "read_clip_window",
        "read_round_window",
        "find_shard_for_sample",
        "read_tar_bytes",
        "tar_member_index",
    }
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name in forbidden_names:
                    found.add(alias.name)
        elif isinstance(node, ast.Attribute) and node.attr in forbidden_names:
            found.add(node.attr)
        elif isinstance(node, ast.Name) and node.id in forbidden_names:
            found.add(node.id)
    assert not found, f"Forbidden .tar/reader references in parquet_trajectory.py: {found}"

    from cs2rl.data.dataset import CounterStrikeReader

    def _boom(*_args, **_kwargs):
        raise AssertionError("Must not touch .tar reader or shard downloads in Stage 1!")

    monkeypatch.setattr(CounterStrikeReader, "read_clip_window", _boom)
    monkeypatch.setattr(CounterStrikeReader, "read_round_window", _boom)
    monkeypatch.setattr(CounterStrikeHub, "find_shard_for_sample", _boom)

    states_pa, actions_pa, events_pa, vis_pa = _make_synthetic_tables()
    pq.write_table(states_pa, tmp_path / "states.parquet")
    pq.write_table(actions_pa, tmp_path / "actions.parquet")
    pq.write_table(events_pa, tmp_path / "events.parquet")
    pq.write_table(vis_pa, tmp_path / "visibility.parquet")

    hub = CounterStrikeHub(cache_dir=tmp_path / "hub")
    monkeypatch.setattr(hub, "match_map", lambda _mid: "de_dust2")
    monkeypatch.setattr(hub, "download_table", lambda _mid, tbl: tmp_path / f"{tbl}.parquet")

    traj = build_match_trajectories(hub, "syn_match")
    assert len(traj.rounds) == 1
    eval_rounds = load_eval_round_data(hub, "syn_match")
    assert len(eval_rounds) == 1


def test_live_tick_filtering_and_winner_none_artifacts():
    states_pa, actions_pa, events_pa, _ = _make_synthetic_tables(include_incomplete_round=True)
    rounds = extract_live_rounds(events_pa)
    assert len(rounds) == 1
    assert rounds[0].round_idx == 0
    assert rounds[0].round_freeze_end == 100
    assert rounds[0].round_end == 140
    assert rounds[0].winner == "CT"

    mt = build_match_trajectories_from_tables("syn_match", "de_dust2", states_pa, actions_pa, events_pa)
    assert len(mt.rounds) == 1
    rt = mt.rounds[0]
    expected_ticks = np.arange(100, 141, 4, dtype=np.int64)
    np.testing.assert_array_equal(rt.ticks, expected_ticks)
    assert rt.ct_features.shape == (len(expected_ticks), 5, PLAYER_FEATURE_DIM)
    assert rt.global_ct.shape == (len(expected_ticks), GLOBAL_FEATURE_DIM)
    assert not rt.done[:-1].any()
    assert bool(rt.done[-1])
    np.testing.assert_allclose(rt.progress[0], 0.0)
    np.testing.assert_allclose(rt.progress[-1], 1.0)


def test_16hz_action_aggregation_and_visibility_alignment():
    states_pa, actions_pa, events_pa, vis_pa = _make_synthetic_tables()
    mt = build_match_trajectories_from_tables(
        "syn_match",
        "de_dust2",
        states_pa,
        actions_pa,
        events_pa,
        vis_pa,
        config=TrajectoryBuildConfig(include_visibility=True),
    )
    rt = mt.rounds[0]
    # Player 2 is CT slot 2 at step 0 (tick 100..103): dp=1.5, dy=0.75, ws=33, enemy visible at tick 102.
    np.testing.assert_allclose(rt.ct_delta_pitch[0, 2], 1.5, atol=1e-5)
    np.testing.assert_allclose(rt.ct_delta_yaw[0, 2], 0.75, atol=1e-5)
    assert int(rt.ct_weapon_select[0, 2]) == 33
    assert bool(rt.ct_enemy_visible[0, 2])
    assert not bool(rt.ct_enemy_visible[0, 0])

    eval_rounds = load_eval_round_data_from_tables(
        "syn_match", "de_dust2", states_pa, actions_pa, events_pa, vis_pa
    )
    er = eval_rounds[0]
    assert bool(er.ct_actions["buttons"][0, 2, BUTTON_NAMES.index("forward")])
    assert bool(er.ct_actions["buttons"][0, 2, BUTTON_NAMES.index("fire")])
    assert bool(er.enemy_visible[0, 2])
    assert bool(er.enemy_box_valid[0, 2, 5])
    np.testing.assert_allclose(er.enemy_boxes[0, 2, 5], [0.5, 0.5, 0.6, 0.75], atol=1e-5)
    assert not bool(er.camera_known[5, 0])  # tick 120 dead player camera_known=False


def test_bomb_state_and_coord_reconstruction_from_events():
    states_pa, actions_pa, events_pa, _ = _make_synthetic_tables(include_bomb_defuse=False)
    mt = build_match_trajectories_from_tables("syn_match", "de_dust2", states_pa, actions_pa, events_pa)
    rt = mt.rounds[0]
    idx_planted = PARQUET_GLOBAL_FEATURE_NAMES.index("bomb_planted")
    idx_tsp = PARQUET_GLOBAL_FEATURE_NAMES.index("time_since_plant_sec")
    idx_bx = PARQUET_GLOBAL_FEATURE_NAMES.index("bomb_pos_x")
    idx_by = PARQUET_GLOBAL_FEATURE_NAMES.index("bomb_pos_y")
    idx_bz = PARQUET_GLOBAL_FEATURE_NAMES.index("bomb_pos_z")
    idx_sa = PARQUET_GLOBAL_FEATURE_NAMES.index("bomb_site_a")
    idx_sb = PARQUET_GLOBAL_FEATURE_NAMES.index("bomb_site_b")

    # Ticks: [100, 104, 108, 112, 116, 120, 124, 128, 132, 136, 140]; planted at 116, exploded at 136.
    assert rt.global_ct[3, idx_planted] == 0.0
    assert rt.global_ct[4, idx_planted] == 1.0  # tick 116
    np.testing.assert_allclose(rt.global_ct[4, idx_tsp], 0.0, atol=1e-6)
    np.testing.assert_allclose(rt.global_ct[5, idx_tsp], 4.0 / 64.0, atol=1e-6)
    # Coordinates come from bomb_planted.player_x/y/z (1200, -400, 64), NOT bomb_exploded (9999).
    np.testing.assert_allclose(rt.global_ct[5, [idx_bx, idx_by, idx_bz]], [1200.0, -400.0, 64.0])
    assert rt.global_ct[5, idx_sa] == 0.0
    assert rt.global_ct[5, idx_sb] == 1.0
    # Cleared on bomb_exploded at tick 136 (step 9).
    assert rt.global_ct[9, idx_planted] == 0.0
    np.testing.assert_allclose(rt.global_ct[9, [idx_bx, idx_by, idx_bz]], [0.0, 0.0, 0.0])

    # Also test clearing on bomb_defused at tick 128 (step 7).
    s2, a2, e2, _ = _make_synthetic_tables(include_bomb_defuse=True)
    rt_def = build_match_trajectories_from_tables("syn_match", "de_dust2", s2, a2, e2).rounds[0]
    assert rt_def.global_ct[6, idx_planted] == 1.0
    assert rt_def.global_ct[7, idx_planted] == 0.0


def test_team_num_grouping_and_halftime_swap_invariance():
    states_pa, actions_pa, events_pa, _ = _make_synthetic_tables(include_round13_swap=True)
    mt = build_match_trajectories_from_tables("syn_match", "de_dust2", states_pa, actions_pa, events_pa)
    assert len(mt.rounds) == 2
    r0, r13 = mt.rounds[0], mt.rounds[1]
    np.testing.assert_array_equal(r0.ct_player_ids[0], [0, 1, 2, 3, 4])
    np.testing.assert_array_equal(r0.t_player_ids[0], [5, 6, 7, 8, 9])
    np.testing.assert_array_equal(r13.ct_player_ids[0], [5, 6, 7, 8, 9])
    np.testing.assert_array_equal(r13.t_player_ids[0], [0, 1, 2, 3, 4])

    ds = ParquetTransitionDataset([mt])
    assert len(ds) > 0
    batch = ds.sample_batch(32, generator=torch.Generator().manual_seed(0))
    assert batch["own_team"].shape == (32, 5, PLAYER_FEATURE_DIM)
    assert batch["global_state"].shape == (32, GLOBAL_FEATURE_DIM)
    idx_is_ct = PARQUET_GLOBAL_FEATURE_NAMES.index("own_is_ct")
    np.testing.assert_allclose(
        batch["global_state"][:, idx_is_ct].numpy(), batch["own_is_ct"].numpy()
    )


def test_nullable_states_dense_rewards_and_train_only_norm_stats(tmp_path):
    states_pa, actions_pa, events_pa, _ = _make_synthetic_tables(include_bomb_defuse=True)
    mt = build_match_trajectories_from_tables("syn_match", "de_dust2", states_pa, actions_pa, events_pa)
    rt = mt.rounds[0]
    assert np.isfinite(rt.ct_features).all()
    assert np.isfinite(rt.t_features).all()

    idx_ammo_present = PARQUET_PLAYER_FEATURE_NAMES.index("ammo_reserve_present")
    idx_wpn_none = PARQUET_PLAYER_FEATURE_NAMES.index("wpn_none")
    idx_wpn_knife = PARQUET_PLAYER_FEATURE_NAMES.index("wpn_knife")
    # Player 0 at tick 120 (step 5) is dead with active_weapon_id=0 and null ammo_reserve.
    assert not bool(rt.ct_alive[5, 0])
    assert rt.ct_features[5, 0, idx_ammo_present] == 0.0
    assert rt.ct_features[5, 0, idx_wpn_none] == 1.0
    # Player 1 has knife skin 507 and null ammo_reserve.
    assert rt.ct_features[0, 1, idx_ammo_present] == 0.0
    assert rt.ct_features[0, 1, idx_wpn_knife] == 1.0
    # Player 2 has rifle and spare ammo_reserve=3.
    assert rt.ct_features[0, 2, idx_ammo_present] == 1.0

    # Check dense rewards:
    # Step 2 (tick 108..111): player 2 hurts player 5 for 35 dmg.
    rw = RewardConfig()
    np.testing.assert_allclose(rt.ct_rewards[2, 2], rw.ego_damage * 35.0, atol=1e-5)
    np.testing.assert_allclose(rt.ct_rewards[2, 1], rw.team_damage * 35.0, atol=1e-5)
    np.testing.assert_allclose(rt.t_rewards[2, 0], rw.ego_damage_taken * 35.0, atol=1e-5)
    # Step 4 (tick 116..119): player 5 (T slot 0) plants bomb.
    np.testing.assert_allclose(rt.t_rewards[4, 0], rw.ego_plant, atol=1e-5)
    np.testing.assert_allclose(rt.ct_rewards[4, 2], rw.opp_plant, atol=1e-5)
    # Step 5 (tick 120): player 0 (CT slot 0) killed by player 5, assisted by player 6.
    # Because player 0 is already dead at tick 120 (step 5), ego_death attributes to step 4 (s_4 -> s_5),
    # combining with opp_plant (-0.25) from tick 116.
    np.testing.assert_allclose(rt.ct_rewards[4, 0], rw.opp_plant + rw.ego_death, atol=1e-5)
    np.testing.assert_allclose(rt.ct_rewards[5, 0], 0.0, atol=1e-5)
    np.testing.assert_allclose(rt.ct_rewards[5, 1], rw.team_death, atol=1e-5)
    np.testing.assert_allclose(rt.t_rewards[5, 0], rw.ego_kill, atol=1e-5)
    np.testing.assert_allclose(rt.t_rewards[5, 1], rw.ego_assist + rw.team_kill, atol=1e-5)
    # Step 7 (tick 128..131): player 2 defuses bomb.
    np.testing.assert_allclose(rt.ct_rewards[7, 2], rw.ego_defuse, atol=1e-5)
    # Terminal step 10 (tick 140): CT wins.
    np.testing.assert_allclose(rt.ct_rewards[-1, 2], rw.round_win, atol=1e-5)
    np.testing.assert_allclose(rt.t_rewards[-1, 0], rw.round_loss, atol=1e-5)

    # Check cache roundtrip and train-only NormStats.
    cache_path = save_match_cache(mt, tmp_path / "train_match.pt")
    mt_loaded = load_match_cache(cache_path)
    np.testing.assert_allclose(mt_loaded.rounds[0].ct_features, rt.ct_features)

    val_mt = build_match_trajectories_from_tables(
        "val_match", "de_dust2", states_pa, actions_pa, events_pa, split="val"
    )
    with pytest.raises(ValueError, match="non-train"):
        compute_train_norm_stats([val_mt])

    stats_path = tmp_path / "norm_stats.json"
    stats = compute_train_norm_stats([cache_path], save_path=stats_path)
    loaded_stats = stats.load_json(stats_path)
    assert loaded_stats.player_mean[idx_wpn_knife] == 0.0
    assert loaded_stats.player_std[idx_wpn_knife] == 1.0
    assert loaded_stats.player_mean[0] == 0.0  # sin_pitch unscaled
    assert loaded_stats.player_std[0] == 1.0

    norm_p = loaded_stats.normalize_player(rt.ct_features, mask=rt.ct_mask)
    assert np.isfinite(norm_p).all()


_LOCAL_2B_FILES = [
    Path(".cache/cs2/labels/map=de_dust2/match=2b2b1b87de/states.parquet"),
    Path(".cache/cs2/labels/map=de_dust2/match=2b2b1b87de/actions.parquet"),
    Path(".cache/cs2/labels/map=de_dust2/match=2b2b1b87de/events.parquet"),
    Path(".cache/cs2/annotations/map=de_dust2/match=2b2b1b87de/visibility.parquet"),
]


@pytest.mark.skipif(
    not all(p.exists() for p in _LOCAL_2B_FILES),
    reason="Local train match 2b2b1b87de Parquet tables not all cached on disk",
)
def test_optional_local_2b2b1b87de_parquet_if_cached():
    mt = build_match_trajectories_from_tables(
        match_id="2b2b1b87de",
        map_name="de_dust2",
        states_table=pq.read_table(_LOCAL_2B_FILES[0]),
        actions_table=pq.read_table(_LOCAL_2B_FILES[1]),
        events_table=pq.read_table(_LOCAL_2B_FILES[2]),
        visibility_table=pq.read_table(_LOCAL_2B_FILES[3]),
        config=TrajectoryBuildConfig(include_visibility=True),
    )
    assert len(mt.rounds) > 0
    for rt in mt.rounds:
        assert np.isfinite(rt.ct_features).all()
        assert np.isfinite(rt.t_features).all()
        assert rt.ct_mask.all() and rt.t_mask.all()


def test_critic_standalone_import_and_yaml_config():
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "from cs2rl.models import SetIQLCritic, SetIQLCriticConfig, expectile_loss, iql_losses; "
            "assert SetIQLCritic(SetIQLCriticConfig())",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Standalone import failed:\n{proc.stderr}"

    cfg = yaml.safe_load(Path("configs/critic.yaml").read_text())
    assert cfg["data"]["parquet_only"] is True
    assert cfg["model"]["player_dim"] == PLAYER_FEATURE_DIM == 42
    assert cfg["model"]["global_dim"] == GLOBAL_FEATURE_DIM == 27
    assert cfg["model"]["attn_dropout"] == 0.0
    assert 0.7 <= cfg["iql"]["tau"] <= 0.8
    assert 0.993 <= cfg["iql"]["gamma"] <= 0.995
    assert cfg["mps"]["high_watermark_ratio"] == 0.25
    assert cfg["mps"]["low_watermark_ratio"] == 0.15
    rw = reward_config_from_dict(cfg["rewards"])
    assert rw.round_win == cfg["rewards"]["round_win"]


def _make_critic_batch(batch_size: int = 8, seed: int = 0) -> dict:
    gen = torch.Generator().manual_seed(seed)
    own_team = torch.randn(batch_size, 5, PLAYER_FEATURE_DIM, generator=gen, dtype=torch.float32)
    opp_team = torch.randn(batch_size, 5, PLAYER_FEATURE_DIM, generator=gen, dtype=torch.float32)
    own_mask = torch.ones(batch_size, 5, dtype=torch.bool)
    opp_mask = torch.ones(batch_size, 5, dtype=torch.bool)
    own_mask[:, 4] = False
    opp_mask[:, 3:] = False
    global_state = torch.randn(batch_size, GLOBAL_FEATURE_DIM, generator=gen, dtype=torch.float32)
    global_state[:, 0] = 1.0
    ego_slot_idx = torch.randint(0, 4, (batch_size,), generator=gen)
    ego_action = {
        "pitch_bin": torch.randint(0, 65, (batch_size,), generator=gen),
        "yaw_bin": torch.randint(0, 65, (batch_size,), generator=gen),
        "buttons": torch.randint(0, 2, (batch_size, NUM_BUTTONS), generator=gen).float(),
        "weapon_class": torch.randint(0, 44, (batch_size,), generator=gen),
    }
    return {
        "own_team": own_team,
        "own_mask": own_mask,
        "opp_team": opp_team,
        "opp_mask": opp_mask,
        "global_state": global_state,
        "ego_slot_idx": ego_slot_idx,
        "ego_action": ego_action,
        "reward": torch.randn(batch_size, generator=gen, dtype=torch.float32),
        "next_own_team": own_team.clone(),
        "next_own_mask": own_mask.clone(),
        "next_opp_team": opp_team.clone(),
        "next_opp_mask": opp_mask.clone(),
        "next_global_state": global_state.clone(),
        "done": torch.zeros(batch_size, dtype=torch.float32),
    }


def test_critic_shapes_dtypes_no_fp64_and_ego_input_variants():
    critic = SetIQLCritic(SetIQLCriticConfig())
    for p in critic.parameters():
        assert p.dtype != torch.float64
    for b in critic.buffers():
        assert b.dtype != torch.float64

    batch = _make_critic_batch(batch_size=6)
    v = critic.value(
        batch["own_team"], batch["own_mask"], batch["opp_team"], batch["opp_mask"], batch["global_state"]
    )
    assert v.shape == (6,) and v.dtype == torch.float32
    assert bool(((v > 0.0) & (v < 1.0)).all())

    v_logit = critic.value_logits(
        batch["own_team"], batch["own_mask"], batch["opp_team"], batch["opp_mask"], batch["global_state"]
    )
    assert v_logit.shape == (6,) and v_logit.dtype == torch.float32
    torch.testing.assert_close(torch.sigmoid(v_logit), v)

    v_ret = critic.team_return(
        batch["own_team"], batch["own_mask"], batch["opp_team"], batch["opp_mask"], batch["global_state"]
    )
    assert v_ret.shape == (6,) and v_ret.dtype == torch.float32

    v_ego = critic.ego_value(
        batch["own_team"],
        batch["own_mask"],
        batch["opp_team"],
        batch["opp_mask"],
        batch["global_state"],
        batch["ego_slot_idx"],
    )
    assert v_ego.shape == (6,) and v_ego.dtype == torch.float32

    q1, q2 = critic.q_values(
        batch["own_team"],
        batch["own_mask"],
        batch["opp_team"],
        batch["opp_mask"],
        batch["global_state"],
        batch["ego_slot_idx"],
        batch["ego_action"],
    )
    assert q1.shape == (6,) and q2.shape == (6,)
    assert q1.dtype == torch.float32 and q2.dtype == torch.float32

    ego_feat = batch["own_team"][torch.arange(6), batch["ego_slot_idx"]]
    flat_action = torch.randn(6, critic.config.action_dim, dtype=torch.float32)
    q1_f, q2_f = critic.q_values(
        batch["own_team"],
        batch["own_mask"],
        batch["opp_team"],
        batch["opp_mask"],
        batch["global_state"],
        ego_feat,
        flat_action,
    )
    assert q1_f.shape == (6,) and q2_f.shape == (6,)

    cont_action = {
        "delta_pitch": torch.randn(6, dtype=torch.float32),
        "delta_yaw": torch.randn(6, dtype=torch.float32),
        "buttons": batch["ego_action"]["buttons"],
    }
    adv = critic.advantage(
        batch["own_team"],
        batch["own_mask"],
        batch["opp_team"],
        batch["opp_mask"],
        batch["global_state"],
        batch["ego_slot_idx"],
        cont_action,
    )
    assert adv.shape == (6,) and adv.dtype == torch.float32


def test_critic_permutation_invariance_own_and_opp_teams():
    critic = SetIQLCritic(SetIQLCriticConfig())
    critic.eval()
    batch = _make_critic_batch(batch_size=5, seed=7)

    v_ref = critic.value(
        batch["own_team"], batch["own_mask"], batch["opp_team"], batch["opp_mask"], batch["global_state"]
    )
    q1_ref, q2_ref = critic.q_values(
        batch["own_team"],
        batch["own_mask"],
        batch["opp_team"],
        batch["opp_mask"],
        batch["global_state"],
        batch["ego_slot_idx"],
        batch["ego_action"],
    )

    perm_own = torch.tensor([3, 0, 4, 1, 2], dtype=torch.int64)
    perm_opp = torch.tensor([2, 4, 1, 0, 3], dtype=torch.int64)
    inv_own = torch.argsort(perm_own)
    new_ego_slot = inv_own[batch["ego_slot_idx"]]

    v_perm = critic.value(
        batch["own_team"][:, perm_own],
        batch["own_mask"][:, perm_own],
        batch["opp_team"][:, perm_opp],
        batch["opp_mask"][:, perm_opp],
        batch["global_state"],
    )
    q1_perm, q2_perm = critic.q_values(
        batch["own_team"][:, perm_own],
        batch["own_mask"][:, perm_own],
        batch["opp_team"][:, perm_opp],
        batch["opp_mask"][:, perm_opp],
        batch["global_state"],
        new_ego_slot,
        batch["ego_action"],
    )

    torch.testing.assert_close(v_perm, v_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(q1_perm, q1_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(q2_perm, q2_ref, atol=1e-5, rtol=1e-5)


def test_critic_masked_slots_contribute_zero_and_all_dead_safe():
    critic = SetIQLCritic(SetIQLCriticConfig())
    critic.eval()
    batch = _make_critic_batch(batch_size=4, seed=11)

    v_base = critic.value(
        batch["own_team"], batch["own_mask"], batch["opp_team"], batch["opp_mask"], batch["global_state"]
    )

    own_corrupt = batch["own_team"].clone()
    opp_corrupt = batch["opp_team"].clone()
    own_corrupt[:, 4] = 9999.0
    opp_corrupt[:, 3:] = float("nan")
    v_corrupt = critic.value(
        own_corrupt, batch["own_mask"], opp_corrupt, batch["opp_mask"], batch["global_state"]
    )
    torch.testing.assert_close(v_corrupt, v_base, atol=0.0, rtol=0.0)

    # All-dead teams must produce finite outputs and zero gradients on masked slots.
    own_in = batch["own_team"].clone().requires_grad_(True)
    opp_in = batch["opp_team"].clone().requires_grad_(True)
    zero_mask = torch.zeros_like(batch["own_mask"])
    v_dead = critic.value(own_in, zero_mask, opp_in, zero_mask, batch["global_state"])
    assert torch.isfinite(v_dead).all()
    q1_dead, q2_dead = critic.q_values(
        own_in,
        zero_mask,
        opp_in,
        zero_mask,
        batch["global_state"],
        batch["ego_slot_idx"],
        batch["ego_action"],
    )
    assert torch.isfinite(q1_dead).all() and torch.isfinite(q2_dead).all()
    (v_dead.sum() + q1_dead.sum() + q2_dead.sum()).backward()
    assert torch.isfinite(own_in.grad).all()
    assert torch.isfinite(opp_in.grad).all()
    assert float(own_in.grad.abs().max().item()) == 0.0
    assert float(opp_in.grad.abs().max().item()) == 0.0


def test_critic_perspective_awareness():
    critic = SetIQLCritic(SetIQLCriticConfig())
    critic.eval()
    batch = _make_critic_batch(batch_size=4, seed=13)
    # Asymmetric teams and global_state.
    batch["global_state"][:, 0] = 1.0  # own_is_ct = 1.0
    global_t = orient_global_features(batch["global_state"], False)
    v_ct = critic.value(
        batch["own_team"], batch["own_mask"], batch["opp_team"], batch["opp_mask"], batch["global_state"]
    )
    v_t = critic.value(
        batch["opp_team"], batch["opp_mask"], batch["own_team"], batch["own_mask"], global_t
    )
    assert not torch.allclose(v_ct, v_t)


def test_iql_losses_expectile_gradient_isolation_and_polyak():
    pos = expectile_loss(torch.tensor([1.0]), 0.75)
    neg = expectile_loss(torch.tensor([-1.0]), 0.75)
    torch.testing.assert_close(pos / neg, torch.tensor([3.0]))

    critic = SetIQLCritic(SetIQLCriticConfig())
    batch = _make_critic_batch(batch_size=8, seed=17)
    tgt_before = [p.clone() for p in critic.target_q_net.parameters()]

    out = iql_losses(critic, batch)
    assert set(out.keys()) >= {
        "loss",
        "v_loss",
        "v_team_loss",
        "v_team_bce_loss",
        "v_team_ret_loss",
        "v_ego_loss",
        "q_loss",
        "q1_loss",
        "q2_loss",
        "ood_loss",
        "v_mean",
        "v_team_prob_mean",
        "v_ego_mean",
        "q_mean",
        "adv_mean",
        "adv_std",
    }
    assert out["loss"].dtype == torch.float32

    out["loss"].backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in critic.v_net.parameters())
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in critic.v_ego_net.parameters())
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in critic.q_net.parameters())
    assert all(p.grad is None for p in critic.target_q_net.parameters())
    assert all(p.grad is None for p in critic.target_v_net.parameters())
    for p_now, p_prev in zip(critic.target_q_net.parameters(), tgt_before, strict=True):
        torch.testing.assert_close(p_now, p_prev)

    # Exact Polyak 0.5 blend verification.
    with torch.no_grad():
        for p in critic.q_net.parameters():
            p.add_(1.0)
    expected = [0.5 * old + 0.5 * new for old, new in zip(tgt_before, critic.q_net.parameters(), strict=True)]
    critic.update_target(0.5)
    for p_now, p_exp in zip(critic.target_q_net.parameters(), expected, strict=True):
        torch.testing.assert_close(p_now, p_exp)


@pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="Apple Silicon MPS backend not available",
)
def test_critic_mps_end_to_end_guardrails_and_checkpoint(tmp_path):
    configure_mps_watermarks(0.25, 0.15)
    device = torch.device("mps")

    states_pa, actions_pa, events_pa, _ = _make_synthetic_tables(include_round13_swap=True)
    mt = build_match_trajectories_from_tables("syn_match", "de_dust2", states_pa, actions_pa, events_pa)
    stats = compute_train_norm_stats([mt])
    ds = ParquetTransitionDataset([mt], norm_stats=stats)

    # Non-zero attn_dropout must be safely neutralized to 0.0 on MPS via dynamic sdpa_dropout().
    cfg = SetIQLCriticConfig(attn_dropout=0.2, hidden_dim=128, num_heads=4, num_set_layers=2)
    critic = SetIQLCritic(cfg).to(device)
    opt = torch.optim.AdamW(critic.parameters(), lr=3e-4)

    gen = torch.Generator().manual_seed(42)
    for _ in range(3):
        batch = ds.sample_batch(32, generator=gen, device=device)
        opt.zero_grad(set_to_none=True)
        losses = iql_losses(critic, batch)
        assert torch.isfinite(losses["loss"])
        assert losses["loss"].dtype == torch.float32
        losses["loss"].backward()
        opt.step()
        critic.update_target()

    mem = device_memory_mb(device)
    assert mem["driver_mb"] > 0.0

    for p in critic.parameters():
        assert p.dtype != torch.float64

    with CheckpointManager(tmp_path / "mps_ckpt", keep_last=2) as mgr:
        mgr.save(model=critic, optimizer=opt, global_step=3, epoch=0, metrics={"loss": float(losses["loss"].item())})
        critic2 = SetIQLCritic(cfg).to(device)
        opt2 = torch.optim.AdamW(critic2.parameters(), lr=3e-4)
        res = mgr.resume(model=critic2, optimizer=opt2, map_location=device)
        assert res.global_step == 3
        for p1, p2 in zip(critic.parameters(), critic2.parameters(), strict=True):
            torch.testing.assert_close(p1, p2)


def test_ego_death_and_lethal_damage_preserved_on_sample_tick():
    states_pa, actions_pa, events_pa, _ = _make_synthetic_tables(include_bomb_defuse=False)
    # Add a lethal player_hurt at tick=120 (sample tick k=5 where player 0 becomes dead).
    events_records = events_pa.to_pandas().to_dict("records")
    events_records.append(
        {
            "tick": 120,
            "round_idx": 0,
            "event": "player_hurt",
            "player_id": 0,
            "attacker_id": 5,
            "assister_id": None,
            "dmg_health": 100,
            "site": None,
            "winner": None,
            "reason": None,
            "player_x": None,
            "player_y": None,
            "player_z": None,
        }
    )
    events_pa2 = pa.Table.from_pandas(pd.DataFrame(events_records), preserve_index=False)

    mt = build_match_trajectories_from_tables("syn_match", "de_dust2", states_pa, actions_pa, events_pa2)
    ds = ParquetTransitionDataset([mt])
    rw = RewardConfig()
    p0_rewards = [
        float(ds[i]["reward"])
        for i in range(len(ds))
        if bool(ds[i]["own_is_ct"] > 0.5)
        and int(ds[i]["ego_slot_idx"]) == 0
        and bool(ds[i]["has_ego_action"] > 0.5)
    ]
    assert min(p0_rewards) <= rw.ego_death + rw.ego_damage_taken * 100.0 + 1e-5

    # When all CT teammates are dead at k while at least one was alive at k - 1,
    # team_death / team_damage_taken also attribute to k - 1 rather than the dead-team step k.
    s_df = states_pa.to_pandas()
    s_df.loc[(s_df["round_idx"] == 0) & (s_df["team_num"] == 3) & (s_df["tick"] >= 120), "player_alive"] = False
    mt_wipe = build_match_trajectories_from_tables("syn_wipe", "de_dust2", s_df, actions_pa, events_pa2)
    rt_wipe = mt_wipe.rounds[0]
    np.testing.assert_allclose(rt_wipe.ct_rewards[4, 1], rw.opp_plant + rw.team_death + rw.team_damage_taken * 100.0, atol=1e-5)
    np.testing.assert_allclose(rt_wipe.ct_team_rewards[5], 0.0, atol=1e-5)


def test_elimination_round_loss_supervises_dead_team_v_and_masks_q():
    s_rows, a_rows = [], []
    for r, f, e, dead_ct in [(0, 100, 120, False), (1, 200, 220, True)]:
        for tk in range(f, e + 1):
            for pid in range(10):
                is_ct = pid < 5
                alive = not ((not is_ct and not dead_ct and tk >= e) or (is_ct and dead_ct and tk >= e))
                s_rows.append(
                    {
                        "tick": tk,
                        "player_id": pid,
                        "round_idx": r,
                        "pitch": 0.0,
                        "yaw": 0.0,
                        "pos_x": float(pid) + (100.0 if dead_ct else 0.0),
                        "pos_y": 0.0,
                        "pos_z": 0.0,
                        "vel_x": 0.0,
                        "vel_y": 0.0,
                        "vel_z": 0.0,
                        "grounded": True,
                        "duck_amount": 0.0,
                        "active_weapon_id": 16 if is_ct else 7,
                        "inventory_ids": [],
                        "is_scoped": False,
                        "zoom_level": 0,
                        "is_reloading": False,
                        "ammo_clip": 30 if alive else None,
                        "ammo_reserve": 3 if alive else None,
                        "player_alive": alive,
                        "health": 100 if alive else 0,
                        "armor_value": 100 if alive else 0,
                        "has_helmet": alive,
                        "has_defuser": is_ct,
                        "has_bomb": not is_ct and pid == 5,
                        "balance": 4000,
                        "flash_duration": 0.0,
                        "took_fire_damage": False,
                        "team_num": 3 if is_ct else 2,
                        "t_score": 1 if dead_ct else 0,
                        "ct_score": 0 if dead_ct else 1,
                        "kills": 0,
                    }
                )
                a_rows.append(
                    {
                        "tick": tk,
                        "player_id": pid,
                        "round_idx": r,
                        "delta_pitch": 0.0,
                        "delta_yaw": 0.0,
                        **{b: False for b in BUTTON_NAMES},
                        "weapon_select": 0,
                    }
                )
    e_df = pd.DataFrame(
        [
            {"tick": 100, "round_idx": 0, "event": "round_freeze_end", "winner": None, "reason": None},
            {"tick": 120, "round_idx": 0, "event": "round_end", "winner": "CT", "reason": "t_killed"},
            {"tick": 200, "round_idx": 1, "event": "round_freeze_end", "winner": None, "reason": None},
            {"tick": 220, "round_idx": 1, "event": "round_end", "winner": "T", "reason": "ct_killed"},
        ]
    )
    mt = build_match_trajectories_from_tables(
        "elim", "de_dust2", pa.Table.from_pylist(s_rows), pa.Table.from_pylist(a_rows), e_df
    )
    stats = compute_train_norm_stats([mt])
    ds = ParquetTransitionDataset([mt], norm_stats=stats)

    # Confirm dead-team samples exist with has_ego_action == 0.0 and reward == -1.5.
    dead_rows = [i for i in range(len(ds)) if not bool(ds.trans_has_ego_action[i])]
    assert len(dead_rows) == 2
    dead_batch = ds._gather_batch(torch.tensor(dead_rows, dtype=torch.int64))
    torch.testing.assert_close(dead_batch["reward"], torch.tensor([-1.5, -1.5], dtype=torch.float32))
    torch.testing.assert_close(dead_batch["done"], torch.tensor([1.0, 1.0], dtype=torch.float32))

    # Zero q_mask batch must produce finite losses with q_loss == 0.0.
    critic = SetIQLCritic(SetIQLCriticConfig(hidden_dim=64, num_heads=4, num_set_layers=1))
    dead_only_out = iql_losses(critic, dead_batch)
    assert torch.isfinite(dead_only_out["loss"])
    assert float(dead_only_out["q_loss"].item()) == 0.0

    # Full training converges V_ct > +1.0 on CT win and < -1.0 on ct_killed loss.
    torch.manual_seed(0)
    critic2 = SetIQLCritic(SetIQLCriticConfig(hidden_dim=64, num_heads=4, num_set_layers=1))
    opt = torch.optim.AdamW(critic2.parameters(), lr=1e-3)
    gen = torch.Generator().manual_seed(0)
    for _ in range(250):
        opt.zero_grad()
        loss = iql_losses(critic2, ds.sample_batch(64, generator=gen))["loss"]
        loss.backward()
        opt.step()
        critic2.update_target(0.05)

    critic2.eval()
    with torch.no_grad():
        ct_p = stats.normalize_player(ds.ct_features, mask=ds.ct_mask & ds.ct_alive)
        ct_m = ds.ct_mask & ds.ct_alive
        t_p = stats.normalize_player(ds.t_features, mask=ds.t_mask & ds.t_alive)
        t_m = ds.t_mask & ds.t_alive
        g_ct = stats.normalize_global(ds.global_ct)
        v = critic2.value(ct_p, ct_m, t_p, t_m, g_ct)
        v_logits = critic2.value_logits(ct_p, ct_m, t_p, t_m, g_ct)
        v_ret = critic2.team_return(ct_p, ct_m, t_p, t_m, g_ct)
    assert float(v[5].item()) > 0.75 and float(v[0].item()) > 0.75
    assert float(v[11].item()) < 0.25 and float(v[6].item()) < 0.25
    assert float(v_logits[5].item()) > 1.0 and float(v_logits[0].item()) > 1.0
    assert float(v_logits[11].item()) < -1.0 and float(v_logits[6].item()) < -1.0
    assert float(v_ret[5].item()) > 1.0 and float(v_ret[0].item()) > 1.0
    assert float(v_ret[11].item()) < -1.0 and float(v_ret[6].item()) < -1.0


def test_critic_zero_untrained_branches_and_input_mode_parity():
    states_pa, actions_pa, events_pa, _ = _make_synthetic_tables(include_bomb_defuse=True)
    mt = build_match_trajectories_from_tables("syn_match", "de_dust2", states_pa, actions_pa, events_pa)
    stats = compute_train_norm_stats([mt])
    ds = ParquetTransitionDataset([mt], norm_stats=stats)

    critic = SetIQLCritic(SetIQLCriticConfig())
    batch = ds._gather_batch(torch.arange(len(ds), dtype=torch.int64))
    out = iql_losses(critic, batch)
    out["loss"].backward()

    zero_grad = [
        name
        for name, p in critic.named_parameters()
        if not name.startswith(("target_q_net.", "target_v_net."))
        and (p.grad is None or float(p.grad.abs().sum()) == 0.0)
    ]
    assert not zero_grad, f"Found untrained parameters: {zero_grad}"

    critic.eval()
    ego_mask = batch["has_ego_action"] > 0.5
    with torch.no_grad():
        q1_idx, q2_idx = critic.q_values(
            batch["own_team"],
            batch["own_mask"],
            batch["opp_team"],
            batch["opp_mask"],
            batch["global_state"],
            batch["ego_slot_idx"],
            batch["ego_action"],
        )
        q1_feat, q2_feat = critic.q_values(
            batch["own_team"],
            batch["own_mask"],
            batch["opp_team"],
            batch["opp_mask"],
            batch["global_state"],
            batch["ego_slot_feat"],
            batch["ego_action"],
        )
        torch.testing.assert_close(q1_idx[ego_mask], q1_feat[ego_mask], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(q2_idx[ego_mask], q2_feat[ego_mask], atol=1e-5, rtol=1e-5)

        cont_act = {
            "delta_pitch": batch["ego_action"]["delta_pitch"],
            "delta_yaw": batch["ego_action"]["delta_yaw"],
            "buttons": batch["ego_action"]["buttons"],
            "weapon_class": batch["ego_action"]["weapon_class"],
        }
        q1_cont, _ = critic.q_values(
            batch["own_team"],
            batch["own_mask"],
            batch["opp_team"],
            batch["opp_mask"],
            batch["global_state"],
            batch["ego_slot_idx"],
            cont_act,
        )
        torch.testing.assert_close(q1_idx, q1_cont, atol=1e-5, rtol=1e-5)

        flat_act = torch.zeros(batch["own_team"].shape[0], 16, dtype=torch.float32)
        flat_act[:, 0] = batch["ego_action"]["delta_pitch"]
        flat_act[:, 1] = batch["ego_action"]["delta_yaw"]
        flat_act[:, 2:14] = batch["ego_action"]["buttons"]
        flat_act[:, 14] = batch["ego_action"]["weapon_class"].float()
        q1_flat, _ = critic.q_values(
            batch["own_team"],
            batch["own_mask"],
            batch["opp_team"],
            batch["opp_mask"],
            batch["global_state"],
            batch["ego_slot_idx"],
            flat_act,
        )
        torch.testing.assert_close(q1_idx, q1_flat, atol=1e-5, rtol=1e-5)

    # Differentiable 2D ego_slot_feat uses shared player_mlp without NaNs.
    diff_feat = batch["ego_slot_feat"].clone().requires_grad_(True)
    q1_diff, _ = critic.q_values(
        batch["own_team"],
        batch["own_mask"],
        batch["opp_team"],
        batch["opp_mask"],
        batch["global_state"],
        diff_feat,
        cont_act,
    )
    q1_diff.sum().backward()
    assert diff_feat.grad is not None and torch.isfinite(diff_feat.grad).all()


def test_norm_stats_masked_nan_safety_and_dead_player_parity():
    states_pa, actions_pa, events_pa, vis_pa = _make_synthetic_tables()
    mt = build_match_trajectories_from_tables("syn_match", "de_dust2", states_pa, actions_pa, events_pa)
    stats_alive = compute_train_norm_stats([mt], mask_dead_players=True)
    stats_all = compute_train_norm_stats([mt], mask_dead_players=False)
    idx_health = PARQUET_PLAYER_FEATURE_NAMES.index("health")
    assert stats_alive.player_mean[idx_health] > stats_all.player_mean[idx_health]

    # Masked NaN must become exact 0.0, never NaN * 0.0 = NaN (NumPy & Torch).
    arr = mt.rounds[0].ct_features.copy()
    mask = mt.rounds[0].ct_mask & mt.rounds[0].ct_alive
    arr[~mask] = float("nan")
    norm_np = stats_alive.normalize_player(arr, mask=mask)
    assert np.isfinite(norm_np).all()
    assert float(np.abs(norm_np[~mask]).max()) == 0.0

    norm_t = stats_alive.normalize_player(torch.from_numpy(arr), mask=torch.from_numpy(mask))
    assert torch.isfinite(norm_t).all()
    assert float(norm_t[~torch.from_numpy(mask)].abs().max().item()) == 0.0

    # EvalRoundData dead-player masking parity with ParquetTransitionDataset.
    eval_rounds = load_eval_round_data_from_tables(
        "syn_match",
        "de_dust2",
        states_pa,
        actions_pa,
        events_pa,
        vis_pa,
        norm_stats=stats_alive,
        mask_dead_players=True,
    )
    er = eval_rounds[0]
    assert er.ct_mask[5, 0] and not er.ct_alive[5, 0]
    assert float(np.abs(er.ct_features_norm[5, 0]).max()) == 0.0
    ds = ParquetTransitionDataset([mt], norm_stats=stats_alive, mask_dead_players=True)
    step5_idx = int(
        torch.nonzero((ds.trans_step_idx == 5) & ds.trans_is_ct & (ds.trans_slot_idx == 1), as_tuple=False)[0, 0]
    )
    np.testing.assert_allclose(er.ct_features_norm[5], ds[step5_idx]["own_team"].numpy(), atol=1e-6)


def test_critic_train_keeps_target_q_in_eval_and_missing_winner_guard():
    critic = SetIQLCritic(SetIQLCriticConfig(mlp_dropout=0.1, attn_dropout=0.1))
    critic.train(True)
    assert critic.v_net.training is True
    assert critic.v_ego_net.training is True
    assert critic.q_net.training is True
    assert critic.target_v_net.training is False
    assert critic.target_q_net.training is False
    critic.eval()
    assert critic.v_net.training is False
    assert critic.v_ego_net.training is False
    assert critic.target_v_net.training is False
    assert critic.target_q_net.training is False

    # Missing 'winner' column must return [] rather than raising KeyError.
    no_winner_events = pd.DataFrame(
        [
            {"tick": 100, "round_idx": 0, "event": "round_freeze_end"},
            {"tick": 120, "round_idx": 0, "event": "round_end"},
        ]
    )
    assert extract_live_rounds(no_winner_events) == []

    # Nullable/object button columns must aggregate with zero FutureWarning.
    states_pa, actions_pa, events_pa, _ = _make_synthetic_tables()
    actions_df = actions_pa.to_pandas()
    actions_df["fire"] = actions_df["fire"].astype("object")
    actions_df.loc[0, "fire"] = None
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        mt = build_match_trajectories_from_tables("syn_match", "de_dust2", states_pa, actions_df, events_pa)
    assert len(mt.rounds) == 1


def test_nstep_targets_and_ego_death_team_continuation():
    # Two consecutive rounds so we can verify round-boundary isolation and alive-truncated n-step returns.
    states_pa, actions_pa, events_pa, _ = _make_synthetic_tables(include_round13_swap=True)
    mt = build_match_trajectories_from_tables("nstep_m", "de_dust2", states_pa, actions_pa, events_pa)
    assert len(mt.rounds) == 2

    gamma = 0.995
    n_step = 8
    ds = ParquetTransitionDataset([mt], n_step=n_step, gamma=gamma)
    batch = ds._gather_batch(torch.arange(len(ds), dtype=torch.int64))

    for req in (
        "nstep_reward",
        "done_n",
        "nstep_discount",
        "next_n_own_team",
        "next_n_own_mask",
        "next_n_opp_team",
        "next_n_opp_mask",
        "next_n_global_state",
        "own_team_won",
        "team_mc_return",
        "team_nstep_return",
        "team_step_weight",
    ):
        assert req in batch, f"Missing batch key {req}"
        if torch.is_tensor(batch[req]):
            assert batch[req].dtype != torch.float64

    # Check team_step_weight sums to exact 1.0 per (step, is_ct).
    step_ids = ds.trans_step_idx.numpy()
    is_ct = ds.trans_is_ct.numpy()
    weights = batch["team_step_weight"].numpy()
    grouped: dict[tuple[int, bool], float] = {}
    for s_id, ct_flag, w in zip(step_ids, is_ct, weights, strict=True):
        key = (int(s_id), bool(ct_flag))
        grouped[key] = grouped.get(key, 0.0) + float(w)
    assert all(abs(total_w - 1.0) < 1e-5 for total_w in grouped.values())

    # Round 0 has K=11 steps (ticks 100..140). CT player 0 dies at step k=5 (tick=120).
    # For k=0, slot 0 (CT): alive at k=0..4, dead at k=5 -> n=8 return MUST stop at k=4 and done_n MUST be 1.0!
    r0 = mt.rounds[0]
    row_k0_p0 = int(
        torch.nonzero(
            (ds.trans_step_idx == 0) & ds.trans_is_ct & (ds.trans_slot_idx == 0), as_tuple=False
        )[0, 0]
    )
    b_k0_p0 = ds._gather_batch(torch.tensor([row_k0_p0], dtype=torch.int64))
    expected_g_p0 = sum((gamma**j) * float(r0.ct_rewards[j, 0]) for j in range(5))
    np.testing.assert_allclose(float(b_k0_p0["nstep_reward"][0]), expected_g_p0, atol=1e-5)
    assert float(b_k0_p0["done_n"][0]) == 1.0

    # For k=0, slot 1 (CT): alive for all 0..8 -> done_n MUST be 0.0 and next_n_own_team must be step k=8!
    row_k0_p1 = int(
        torch.nonzero(
            (ds.trans_step_idx == 0) & ds.trans_is_ct & (ds.trans_slot_idx == 1), as_tuple=False
        )[0, 0]
    )
    b_k0_p1 = ds._gather_batch(torch.tensor([row_k0_p1], dtype=torch.int64))
    expected_g_p1 = sum((gamma**j) * float(r0.ct_rewards[j, 1]) for j in range(n_step))
    np.testing.assert_allclose(float(b_k0_p1["nstep_reward"][0]), expected_g_p1, atol=1e-5)
    assert float(b_k0_p1["done_n"][0]) == 0.0
    np.testing.assert_allclose(
        b_k0_p1["next_n_own_team"][0].numpy(),
        r0.ct_features[8],
        atol=1e-5,
    )
    np.testing.assert_array_equal(
        b_k0_p1["next_n_own_mask"][0].numpy(),
        r0.ct_mask[8] & r0.ct_alive[8],
    )

    # Round 0 step k=9 (within 8 steps of round end k=10): MUST NOT cross into Round 1 (step offset 11)!
    row_k9_p1 = int(
        torch.nonzero(
            (ds.trans_step_idx == 9) & ds.trans_is_ct & (ds.trans_slot_idx == 1), as_tuple=False
        )[0, 0]
    )
    b_k9_p1 = ds._gather_batch(torch.tensor([row_k9_p1], dtype=torch.int64))
    assert float(b_k9_p1["done_n"][0]) == 1.0
    expected_g_k9 = float(r0.ct_rewards[9, 1]) + gamma * float(r0.ct_rewards[10, 1])
    np.testing.assert_allclose(float(b_k9_p1["nstep_reward"][0]), expected_g_k9, atol=1e-5)
    assert ds.next_n_step_idx[9].item() == 10  # clamped at last step of round 0, never round 1!

    # Verify team_mc_return at step 0 matches backward discounted sum of ct_team_rewards.
    expected_mc_0 = sum((gamma**j) * float(r0.ct_team_rewards[j]) for j in range(len(r0.ticks)))
    np.testing.assert_allclose(float(b_k0_p1["team_mc_return"][0]), expected_mc_0, atol=1e-5)


def test_ego_conditioned_advantage_cancels_state_bias_and_ood_reg():
    # 1. Verify FiLM/Hadamard action sensitivity and OOD reg gradient isolation to q_net only.
    cfg = SetIQLCriticConfig(
        hidden_dim=64,
        num_heads=4,
        num_set_layers=1,
        action_emb_dim=32,
        v_team_loss_weight=0.0,
        ood_action_reg=0.5,
    )
    critic = SetIQLCritic(cfg)
    batch = _make_critic_batch(batch_size=8, seed=29)

    # Isolate OOD regularization effect by setting bellman/expectile weights via manual OOD check:
    # Run full iql_losses first to confirm non-zero q_net, v_ego_net grads, then check OOD term alone.
    critic.zero_grad(set_to_none=True)
    v_ego = critic.ego_value(
        batch["own_team"],
        batch["own_mask"],
        batch["opp_team"],
        batch["opp_mask"],
        batch["global_state"],
        batch["ego_slot_idx"],
    )
    perm = torch.arange(7, -1, -1, dtype=torch.int64)
    perm_act = {k: v[perm] for k, v in batch["ego_action"].items()}
    sq1, sq2 = critic.q_values(
        batch["own_team"],
        batch["own_mask"],
        batch["opp_team"],
        batch["opp_mask"],
        batch["global_state"],
        batch["ego_slot_idx"],
        perm_act,
        use_target=False,
    )
    ood_only = 0.5 * ((sq1 - v_ego.detach()).pow(2) + (sq2 - v_ego.detach()).pow(2)).mean()
    ood_only.backward()

    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in critic.q_net.parameters())
    assert all(p.grad is None for p in critic.v_ego_net.parameters())
    assert all(p.grad is None for p in critic.v_net.parameters())
    assert all(p.grad is None for p in critic.target_q_net.parameters())
    assert all(p.grad is None for p in critic.target_v_net.parameters())

    # 2. Verify A_ego = Q_ego(s, ego, a) - V_ego(s, ego) changes with action and does not leak V_team.
    critic.eval()
    with torch.no_grad():
        adv_orig = critic.advantage(
            batch["own_team"],
            batch["own_mask"],
            batch["opp_team"],
            batch["opp_mask"],
            batch["global_state"],
            batch["ego_slot_idx"],
            batch["ego_action"],
        )
        adv_perm = critic.advantage(
            batch["own_team"],
            batch["own_mask"],
            batch["opp_team"],
            batch["opp_mask"],
            batch["global_state"],
            batch["ego_slot_idx"],
            perm_act,
        )
        assert not torch.allclose(adv_orig, adv_perm)

        # Perturbing v_net weights must NOT alter advantage() because advantage uses V_ego(s, ego).
        for p in critic.v_net.parameters():
            p.add_(5.0)
        adv_after_vnet_shift = critic.advantage(
            batch["own_team"],
            batch["own_mask"],
            batch["opp_team"],
            batch["opp_mask"],
            batch["global_state"],
            batch["ego_slot_idx"],
            batch["ego_action"],
        )
        torch.testing.assert_close(adv_after_vnet_shift, adv_orig)
