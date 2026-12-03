"""Comprehensive local CPU test suite for Stage 2 (M1-M4) with zero network access."""

from __future__ import annotations

import ast
import io
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from dataclasses import asdict
from pathlib import Path
from typing import Any

import av
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from cs2rl.data.pack import (
    MANIFEST_COLUMNS,
    NUM_VITAL_TARGETS,
    EventBalancedShardGroupedSampler,
    PackedShardDataset,
    pack_windows_to_shards,
    write_video_shard,
)
from cs2rl.data.parquet_trajectory import (
    GLOBAL_FEATURE_DIM,
    PLAYER_FEATURE_DIM,
    NormStats,
    ParquetTransitionDataset,
    RoundTrajectory,
    load_eval_round_data_from_tables,
)
from cs2rl.data.schema import BUTTON_INDEX, BUTTON_NAMES, NUM_BUTTONS, STATE_DTYPE
from cs2rl.eval.offline_action import (
    ActionPrediction,
    ActionPredictor,
    PersistenceActionPredictor,
    build_round_observations,
    evaluate_4_slices,
)
from cs2rl.eval.policy_eval import (
    Stage2PolicyActionPredictor,
    decode_clip_rgb_strided,
    evaluate_stage2_policy,
    load_eval_rounds_from_shards,
    make_lazy_rgb_obs_transform,
)
from cs2rl.eval.visualize import (
    export_eval_round_overlay,
    export_side_by_side_mp4,
    project_aim_delta,
)
from cs2rl.models.action_space import (
    DEFAULT_BUTTON_POS_WEIGHT,
    ActionSpace,
    ActionSpaceConfig,
)
from cs2rl.models.critic import SetIQLCritic, SetIQLCriticConfig
from cs2rl.models.policy import (
    VisualActionPolicy,
    VisualActionPolicyConfig,
    compute_policy_losses,
    shift_prev_action,
)
from cs2rl.train.checkpoint import CheckpointManager
from cs2rl.train.train_critic import load_critic_checkpoint
from cs2rl.train.train_policy import (
    ADVANTAGE_PARQUET_SCHEMA,
    compute_awr_weights,
    join_batch_advantages,
    load_policy_checkpoint,
    policy_collate_fn,
    precompute_advantages,
    resolve_policy_config,
    train_policy,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _block_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Enforce zero network access across all in-process Stage 2 tests."""

    def _forbid(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Network access is forbidden in tests/test_policy_stage2.py")

    monkeypatch.setattr(socket, "socket", _forbid)
    monkeypatch.setattr(socket, "create_connection", _forbid)
    monkeypatch.setattr(urllib.request, "urlopen", _forbid)
    try:
        import huggingface_hub
        import huggingface_hub.file_download as hf_fd

        monkeypatch.setattr(huggingface_hub, "hf_hub_download", _forbid)
        if hasattr(hf_fd, "http_get"):
            monkeypatch.setattr(hf_fd, "http_get", _forbid)
    except ImportError:
        pass


def _tiny_policy_cfg(
    *,
    backbone: str = "dinov2_s",
    img_height: int | None = None,
    img_width: int | None = None,
    use_aux_heads: bool = True,
) -> VisualActionPolicyConfig:
    if backbone in ("vit_s", "vit_small_patch16_224"):
        h = 288 if img_height is None else img_height
        w = 512 if img_width is None else img_width
    else:
        h = 252 if img_height is None else img_height
        w = 448 if img_width is None else img_width
    return VisualActionPolicyConfig(
        backbone=backbone,
        pretrained=False,
        img_height=h,
        img_width=w,
        spatial_pool_h=18,
        spatial_pool_w=32,
        d_model=32,
        n_layers=1,
        n_heads=4,
        mlp_ratio=2.0,
        dropout=0.0,
        use_aux_heads=use_aux_heads,
    )


def _make_synthetic_window(
    idx: int,
    *,
    match_id: str = "m0",
    round_idx: int = 0,
    v: int = 1,
    t: int = 4,
    h: int = 252,
    w: int = 448,
    scenario: str = "navigation",
    split: str = "train",
    map_name: str = "de_dust2",
    start_tick: int = 100,
    include_vitals: bool = True,
    poison_nan_states: bool = False,
    legacy_mode: bool = False,
) -> dict[str, Any]:
    rng = np.random.default_rng(1000 + idx)
    space = ActionSpace()

    rgb = rng.integers(0, 255, size=(v, t, 3, h, w), dtype=np.uint8)
    valid_frames = np.ones((v, t), dtype=bool)
    ticks = start_tick + np.arange(t, dtype=np.int64) * 4
    pov_ids = np.arange(v, dtype=np.int16)
    player_ids = np.arange(v, dtype=np.int16)

    dp = rng.uniform(-5.0, 5.0, size=(v, t)).astype(np.float32)
    dy = rng.uniform(-10.0, 10.0, size=(v, t)).astype(np.float32)
    buttons = np.zeros((v, t, NUM_BUTTONS), dtype=np.float32)
    buttons[:, :, BUTTON_INDEX["forward"]] = 1.0
    if idx % 2 == 0:
        buttons[:, -1, BUTTON_INDEX["fire"]] = 1.0
    ws = np.zeros((v, t), dtype=np.uint16)
    ws[:, 0] = 7
    encoded = space.encode_batch(dp, dy, buttons, ws)

    enemy_mask = np.zeros((v, t, h, w), dtype=np.uint8)
    enemy_mask[:, :, h // 2 - 4 : h // 2 + 4, w // 2 - 4 : w // 2 + 4] = 1

    boxes = np.zeros((v, t, 10, 4), dtype=np.float32)
    box_valid = np.zeros((v, t, 10), dtype=bool)
    is_enemy = np.zeros((v, t, 10), dtype=bool)
    enemy_visible = np.zeros((v, t, 10), dtype=bool)
    annotated = np.ones((v, t), dtype=bool)
    boxes[:, :, 5] = np.array([0.45, 0.45, 0.55, 0.55], dtype=np.float32)
    box_valid[:, :, 5] = True
    is_enemy[:, :, 5] = True
    enemy_visible[:, :, 5] = (idx % 2 == 0)

    win: dict[str, Any] = {
        "match_id": match_id,
        "round_idx": round_idx,
        "sample_key": f"{match_id}_r{round_idx}_w{idx}",
        "rgb": rgb,
        "valid_frames": valid_frames,
        "ticks": ticks,
        "pov_ids": pov_ids,
        "player_ids": player_ids,
        "enemy_mask": enemy_mask,
        "actions": {
            "delta_pitch": dp,
            "delta_yaw": dy,
            "buttons": buttons,
            "weapon_select": ws,
            "pitch_bin": encoded["pitch_bin"],
            "yaw_bin": encoded["yaw_bin"],
            "weapon_class": encoded["weapon_class"],
        },
        "visibility": {
            "boxes": boxes,
            "box_valid": box_valid,
            "is_enemy": is_enemy,
            "enemy_visible": enemy_visible,
            "annotated": annotated,
        },
    }

    if not legacy_mode:
        win["scenario"] = scenario
        win["split"] = split
        win["map_name"] = map_name
        win["start_frame"] = idx * t * 2
        win["start_tick"] = int(ticks[0])

    if include_vitals:
        vitals = np.full((v, t, NUM_VITAL_TARGETS), 0.5, dtype=np.float32)
        vitals[..., 5] = 0.0  # is_scoped
        win["vitals"] = vitals
        win["vitals_valid"] = np.ones((v, t), dtype=bool)
        win["active_weapon_class"] = np.full((v, t), 1, dtype=np.int64)

    if poison_nan_states:
        win["states"] = np.full((v, t, 30), np.nan, dtype=np.float64)

    return win


def _make_synthetic_policy_shards(
    root: Path,
    *,
    num_shards: int = 2,
    per_shard: int = 2,
    v: int = 1,
    t: int = 4,
    h: int = 252,
    w: int = 448,
    scenarios: tuple[str, ...] = ("player_hurt", "bomb_planted", "navigation"),
    split: str = "train",
    include_vitals: bool = True,
    poison_nan_states: bool = False,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict[str, Any]] = []
    idx = 0
    for s_idx in range(num_shards):
        buf = []
        for _ in range(per_shard):
            scen = scenarios[idx % len(scenarios)]
            buf.append(
                _make_synthetic_window(
                    idx,
                    match_id="m_syn",
                    round_idx=0,
                    v=v,
                    t=t,
                    h=h,
                    w=w,
                    scenario=scen,
                    split=split,
                    start_tick=100 + idx * t * 4,
                    include_vitals=include_vitals,
                    poison_nan_states=poison_nan_states,
                )
            )
            idx += 1
        rows = write_video_shard(buf, root / f"shard_{s_idx:05d}", fps=16)
        manifest_rows.extend(rows)
    pd.DataFrame(manifest_rows).to_parquet(root / "manifest.parquet", index=False)
    return root


def _make_synthetic_eval_round(
    *,
    ticks_range: tuple[int, int] = (100, 128),
    match_id: str = "syn_eval_m0",
    round_idx: int = 0,
    with_duel_and_damage: bool = True,
) -> Any:
    freeze_end, r_end = ticks_range
    state_rows: list[dict[str, Any]] = []
    action_rows: list[dict[str, Any]] = []
    vis_rows: list[dict[str, Any]] = []

    for tick in range(freeze_end, r_end + 1):
        for pid in range(10):
            is_ct = pid < 5
            team_num = 3 if is_ct else 2
            state_rows.append(
                {
                    "tick": tick,
                    "player_id": pid,
                    "round_idx": round_idx,
                    "pitch": 0.0,
                    "yaw": 0.0,
                    "pos_x": 100.0 + pid * 15.0,
                    "pos_y": -100.0 + pid * 10.0,
                    "pos_z": 64.0,
                    "vel_x": 50.0,
                    "vel_y": 0.0,
                    "vel_z": 0.0,
                    "grounded": True,
                    "duck_amount": 0.0,
                    "active_weapon_id": 16 if is_ct else 7,
                    "inventory_ids": [16 if is_ct else 7],
                    "is_scoped": False,
                    "zoom_level": 0,
                    "is_reloading": False,
                    "ammo_clip": 30,
                    "ammo_reserve": 90,
                    "player_alive": True,
                    "health": 100,
                    "armor_value": 100,
                    "has_helmet": True,
                    "has_defuser": is_ct and pid == 2,
                    "has_bomb": (not is_ct) and pid == 5,
                    "balance": 4000,
                    "flash_duration": 0.0,
                    "took_fire_damage": False,
                    "team_num": team_num,
                    "t_score": 0,
                    "ct_score": 0,
                    "kills": 0,
                }
            )
            btns = {b: False for b in BUTTON_NAMES}
            if with_duel_and_damage and pid == 0 and tick in (104, 108, 112):
                btns["fire"] = True
            else:
                btns["forward"] = True
            action_rows.append(
                {
                    "tick": tick,
                    "player_id": pid,
                    "round_idx": round_idx,
                    "delta_pitch": 0.0,
                    "delta_yaw": -2.0 if (with_duel_and_damage and pid == 0) else 0.5,
                    **btns,
                    "weapon_select": 0,
                }
            )
            if tick % 2 == 0:
                players_vis = []
                if with_duel_and_damage and pid == 0:
                    players_vis = [
                        {
                            "player_id": 5,
                            "visible": True,
                            "line_of_sight": True,
                            "smoke_possible": False,
                            "bbox": [0.52, 0.44, 0.64, 0.56],
                        }
                    ]
                vis_rows.append(
                    {
                        "match_id": match_id,
                        "round_idx": round_idx,
                        "pov_idx": pid,
                        "frame_idx": (tick - freeze_end) // 2,
                        "tick": tick,
                        "camera_known": True,
                        "players": players_vis,
                    }
                )

    events_rows = [
        {
            "tick": freeze_end,
            "event": "round_freeze_end",
            "round_idx": round_idx,
            "player_id": None,
            "attacker_id": None,
            "winner": None,
            "reason": None,
            "weapon_id": None,
            "site": None,
            "pos_x": None,
            "pos_y": None,
            "pos_z": None,
        },
        {
            "tick": r_end,
            "event": "round_end",
            "round_idx": round_idx,
            "player_id": None,
            "attacker_id": None,
            "winner": "CT",
            "reason": "ct_killed",
            "weapon_id": None,
            "site": None,
            "pos_x": None,
            "pos_y": None,
            "pos_z": None,
        },
    ]
    if with_duel_and_damage:
        events_rows.append(
            {
                "tick": 116,
                "event": "player_hurt",
                "round_idx": round_idx,
                "player_id": 5,
                "attacker_id": 0,
                "winner": None,
                "reason": None,
                "weapon_id": 16,
                "site": None,
                "pos_x": None,
                "pos_y": None,
                "pos_z": None,
            }
        )

    rounds = load_eval_round_data_from_tables(
        match_id=match_id,
        map_name="de_dust2",
        states_table=pa.Table.from_pylist(state_rows),
        actions_table=pa.Table.from_pylist(action_rows),
        events_table=pa.Table.from_pylist(events_rows),
        visibility_table=pa.Table.from_pylist(vis_rows),
    )
    assert len(rounds) == 1
    return rounds[0]


# ---------------------------------------------------------------------------
# Test 1: Configs, Dual Backbones (DINOv2-S 252x448 & ViT-S 288x512), ActionSpace
# ---------------------------------------------------------------------------


def test_configs_and_dual_backbone_32x18_grids() -> None:
    bc_cfg = resolve_policy_config(
        REPO_ROOT / "configs" / "action_bc.yaml",
        overrides={"pretrained": False},
    )
    awr_cfg = resolve_policy_config(
        REPO_ROOT / "configs" / "action_awr.yaml",
        overrides={"pretrained": False},
    )
    assert bc_cfg["train"]["variant"] == "b2"
    assert awr_cfg["train"]["variant"] == "c"
    assert awr_cfg["awr"]["enabled"] is True

    default_space = ActionSpace()
    assert default_space.config == ActionSpaceConfig()
    assert default_space.config.max_pitch_deg == 30.0
    assert default_space.config.max_yaw_deg == 90.0
    assert default_space.config.mu_pitch == 40.0
    assert default_space.config.mu_yaw == 80.0
    assert default_space.config.pitch_bins == 65
    assert default_space.config.yaw_bins == 65
    assert default_space.config.num_buttons == 12
    assert default_space.config.num_weapon_classes == 44
    assert all(w <= 8.0 for w in DEFAULT_BUTTON_POS_WEIGHT)

    for backbone, exp_h, exp_w in (("dinov2_s", 252, 448), ("vit_s", 288, 512)):
        cfg = _tiny_policy_cfg(backbone=backbone, use_aux_heads=True)
        policy = VisualActionPolicy(cfg)
        assert policy.backbone.patch_embed.grid_size == (18, 32)

        rgb = torch.randint(0, 255, (1, 3, 3, exp_h, exp_w), dtype=torch.uint8)
        out_no_aux = policy(rgb, return_aux=False)
        assert set(out_no_aux.keys()) == {"pitch_logits", "yaw_logits", "button_logits", "weapon_logits"}

        out_aux = policy(rgb, return_aux=True)
        assert out_aux["aux_enemy_heatmap_logits"].shape == (1, 3, 18, 32)
        assert out_aux["aux_enemy_los_logits"].shape == (1, 3)
        assert out_aux["aux_crosshair_enemy_logits"].shape == (1, 3)
        assert out_aux["aux_vital_preds"].shape == (1, 3, 9)
        assert out_aux["aux_weapon_logits"].shape == (1, 3, 44)

        wrong_rgb = torch.zeros((1, 2, 3, exp_h + 14, exp_w), dtype=torch.float32)
        with pytest.raises(ValueError, match="Expected rgb spatial/channel dims"):
            policy(wrong_rgb)


# ---------------------------------------------------------------------------
# Test 2: Visual-Only Privacy, Temporal Causality, shift_prev_action & Aux Masking
# ---------------------------------------------------------------------------


def test_visual_only_privacy_and_causality_and_aux_masking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sig = __import__("inspect").signature(VisualActionPolicy.forward)
    assert "states" not in sig.parameters
    assert "visibility" not in sig.parameters
    assert all(p.kind != p.VAR_KEYWORD for p in sig.parameters.values())

    cfg = _tiny_policy_cfg(backbone="dinov2_s", use_aux_heads=True)
    policy = VisualActionPolicy(cfg)
    policy.eval()

    # Causality check: modifying t=2 must not alter outputs at t=0 or t=1.
    torch.manual_seed(0)
    rgb_a = torch.rand((1, 3, 3, 252, 448), dtype=torch.float32)
    rgb_b = rgb_a.clone()
    rgb_b[:, 2] = 1.0 - rgb_b[:, 2]
    with torch.inference_mode():
        out_a = policy(rgb_a, return_aux=False)
        out_b = policy(rgb_b, return_aux=False)
    for k in ("pitch_logits", "yaw_logits", "button_logits", "weapon_logits"):
        assert torch.allclose(out_a[k][:, :2], out_b[k][:, :2], atol=1e-6)

    # shift_prev_action & null_prev_action_emb check (valid=False must not leak bin 0).
    actions = {
        "delta_pitch": torch.tensor([[[10.0, 20.0, 30.0]]], dtype=torch.float32),
        "delta_yaw": torch.tensor([[[-10.0, 15.0, 45.0]]], dtype=torch.float32),
        "buttons": torch.ones((1, 1, 3, 12), dtype=torch.float32),
        "weapon_class": torch.tensor([[[2, 3, 4]]], dtype=torch.int64),
        "pitch_bin": torch.tensor([[[5, 6, 7]]], dtype=torch.int64),
        "yaw_bin": torch.tensor([[[8, 9, 10]]], dtype=torch.int64),
    }
    vf = torch.tensor([[[False, True, True]]], dtype=torch.bool)
    shifted = shift_prev_action(actions, vf)
    assert shifted["valid"].tolist() == [[[False, False, True]]]
    assert float(shifted["delta_pitch"][0, 0, 1]) == 0.0
    assert int(shifted["pitch_bin"][0, 0, 1]) == 0
    assert int(shifted["pitch_bin"][0, 0, 2]) == 6

    with torch.inference_mode():
        out_none = policy(rgb_a, prev_action=None)
        zero_invalid_prev = {
            "delta_pitch": torch.zeros((1, 3), dtype=torch.float32),
            "delta_yaw": torch.zeros((1, 3), dtype=torch.float32),
            "buttons": torch.zeros((1, 3, 12), dtype=torch.float32),
            "weapon_class": torch.zeros((1, 3), dtype=torch.int64),
            "pitch_bin": torch.zeros((1, 3), dtype=torch.int64),
            "yaw_bin": torch.zeros((1, 3), dtype=torch.int64),
            "valid": torch.zeros((1, 3), dtype=torch.bool),
        }
        out_invalid = policy(rgb_a, prev_action=zero_invalid_prev)
    assert torch.allclose(out_none["pitch_logits"], out_invalid["pitch_logits"], atol=1e-6)

    # Aux masking: annotated=False, is_enemy=False, vitals_valid=False, sentinel active_weapon_class.
    with torch.inference_mode():
        out_full = policy(rgb_a, return_aux=True)
    batch_masked = {
        "valid_frames": torch.ones((1, 3), dtype=torch.bool),
        "actions": {
            "pitch_bin": torch.zeros((1, 3), dtype=torch.int64),
            "yaw_bin": torch.zeros((1, 3), dtype=torch.int64),
            "buttons": torch.zeros((1, 3, 12), dtype=torch.float32),
            "weapon_class": torch.zeros((1, 3), dtype=torch.int64),
        },
        "enemy_mask": torch.ones((1, 3, 252, 448), dtype=torch.uint8),
        "visibility": {
            "annotated": torch.zeros((1, 3), dtype=torch.bool),
            "enemy_visible": torch.ones((1, 3, 10), dtype=torch.bool),
            "boxes": torch.tensor([[[0.4, 0.4, 0.6, 0.6]] * 10] * 3, dtype=torch.float32).unsqueeze(0),
            "box_valid": torch.ones((1, 3, 10), dtype=torch.bool),
            "is_enemy": torch.zeros((1, 3, 10), dtype=torch.bool),
        },
        "vitals": torch.full((1, 3, 9), float("nan"), dtype=torch.float32),
        "vitals_valid": torch.zeros((1, 3), dtype=torch.bool),
        "active_weapon_class": torch.tensor([[[-1, 99, 1]]], dtype=torch.int64),
    }
    losses_masked = compute_policy_losses(
        out_full,
        batch_masked,
        ActionSpace(),
        button_pos_weight=torch.full((12,), 25.0),
        button_pos_weight_cap=8.0,
    )
    assert float(losses_masked["aux_enemy_los_loss"]) == 0.0
    assert float(losses_masked["aux_crosshair_enemy_loss"]) == 0.0
    assert float(losses_masked["aux_vital_loss"]) == 0.0
    assert float(losses_masked["aux_weapon_loss"]) == 0.0
    assert torch.isfinite(losses_masked["loss"])

    # Spy on policy.forward during train_policy with poisoned NaN/float64 states in shards.
    shards_dir = _make_synthetic_policy_shards(
        tmp_path / "shards_poison",
        num_shards=1,
        per_shard=2,
        t=3,
        poison_nan_states=True,
    )
    ds = PackedShardDataset(shards_dir)
    collated = policy_collate_fn([ds[0], ds[1]])
    assert "states" not in collated

    seen_forward_kwargs: list[dict[str, Any]] = []
    orig_forward = VisualActionPolicy.forward

    def _spy_forward(
        self_mod: VisualActionPolicy,
        rgb: torch.Tensor,
        prev_action: dict[str, torch.Tensor] | None = None,
        *,
        valid_frames: torch.Tensor | None = None,
        return_aux: bool = False,
    ) -> dict[str, torch.Tensor]:
        seen_forward_kwargs.append(
            {
                "has_prev": prev_action is not None,
                "has_vf": valid_frames is not None,
                "return_aux": return_aux,
            }
        )
        return orig_forward(self_mod, rgb, prev_action, valid_frames=valid_frames, return_aux=return_aux)

    monkeypatch.setattr(VisualActionPolicy, "forward", _spy_forward)
    res = train_policy(
        REPO_ROOT / "configs" / "action_bc.yaml",
        variant="b2",
        shards_dir=shards_dir,
        device="cpu",
        overrides={
            "pretrained": False,
            "d_model": 32,
            "n_layers": 1,
            "n_heads": 4,
            "batch_size": 2,
            "max_steps": 1,
            "num_workers": 0,
            "precision": "fp32",
            "run_dir": str(tmp_path / "run_poison"),
            "mirror_dir": None,
        },
    )
    assert seen_forward_kwargs
    assert np.isfinite(float(res["final_metrics"]["loss"]))


# ---------------------------------------------------------------------------
# Test 3: pack.py Extended Manifest, Label-Only Vitals, Legacy Compat & Balanced Sampler
# ---------------------------------------------------------------------------


def test_pack_extended_manifest_vitals_legacy_compat_and_balanced_sampler(tmp_path: Path) -> None:
    # (a) pack_windows_to_shards with mocked reader + .states.npy hub bytes (sentinels & dead frame).
    t_steps = 4
    n_raw = t_steps * 2
    states_arr = np.zeros(n_raw, dtype=STATE_DTYPE)
    states_arr["player_alive"] = np.array([1, 1, 1, 1, 0, 0, 1, 1], dtype=np.uint8)
    states_arr["health"] = np.array([100, 100, 255, 255, 0, 0, 80, 80], dtype=np.uint8)
    states_arr["armor_value"] = 50
    states_arr["active_weapon_id"] = 7
    states_arr["ammo_clip"] = 255
    states_arr["ammo_reserve"] = 65535
    states_buf = io.BytesIO()
    np.save(states_buf, states_arr, allow_pickle=False)
    states_bytes = states_buf.getvalue()

    class _FakeHub:
        def find_shard_for_sample(self, match_id: str, sample_key: str) -> tuple[Any, Path, dict[str, tuple[int, int]]]:
            return None, Path("unused.tar"), {f"{sample_key}.states.npy": (0, len(states_bytes))}

        def read_tar_bytes(self, tar_path: Path, offset: int, size: int) -> bytes:
            return states_bytes[offset : offset + size]

    class _FakeReader:
        target_fps = 16
        temporal_stride = 2
        hub = _FakeHub()

        def read_clip_window(self, sample_key: str, start_frame: int, num_frames: int, modalities: Any) -> dict[str, Any]:
            win = _make_synthetic_window(
                0,
                match_id="m_pack",
                round_idx=2,
                v=1,
                t=t_steps,
                h=64,
                w=64,
                include_vitals=False,
            )
            win["sample_key"] = sample_key
            win["map"] = "de_dust2"
            return win

    windows_df = pd.DataFrame(
        [
            {
                "match_id": "m_pack",
                "round_idx": 2,
                "sample_key": "sk_0",
                "start_frame": 0,
                "start_tick": 200,
                "num_frames": n_raw,
                "scenario": "player_hurt",
                "split": "train",
                "map_name": "de_dust2",
            }
        ]
    )
    packed_dir = tmp_path / "packed_vitals"
    manifest_path = pack_windows_to_shards(_FakeReader(), windows_df, packed_dir, include_vitals=True)
    manifest = pd.read_parquet(manifest_path)
    for col in MANIFEST_COLUMNS:
        assert col in manifest.columns
    assert manifest.iloc[0]["scenario"] == "player_hurt"
    assert manifest.iloc[0]["split"] == "train"
    assert manifest.iloc[0]["map_name"] == "de_dust2"
    assert int(manifest.iloc[0]["start_tick"]) == 200

    pds = PackedShardDataset(packed_dir)
    item = pds[0]
    assert item["vitals"].shape == (1, t_steps, NUM_VITAL_TARGETS)
    assert item["active_weapon_class"].shape == (1, t_steps)
    # Step 0 alive/valid, step 1 health=255 sentinel -> invalid, step 2 dead -> invalid, step 3 alive/valid.
    assert item["vitals_valid"].tolist() == [[True, False, False, True]]
    assert float(item["vitals"][0, 1].abs().sum()) == 0.0
    assert float(item["vitals"][0, 2].abs().sum()) == 0.0

    # (b) Legacy shard backward compatibility (no vitals, no extended manifest columns).
    legacy_dir = tmp_path / "legacy_shards"
    legacy_rows = write_video_shard(
        [_make_synthetic_window(i, h=64, w=64, include_vitals=False, legacy_mode=True) for i in range(3)],
        legacy_dir / "shard_00000",
        fps=16,
    )
    legacy_df = pd.DataFrame(legacy_rows).drop(columns=["scenario", "split", "map_name", "start_frame", "start_tick"])
    legacy_df.to_parquet(legacy_dir / "manifest.parquet", index=False)
    legacy_ds = PackedShardDataset(legacy_dir)
    leg_item = legacy_ds[0]
    assert "vitals" not in leg_item
    assert "vitals_valid" not in leg_item
    assert "active_weapon_class" not in leg_item
    leg_sampler = EventBalancedShardGroupedSampler(legacy_ds.manifest, ring_shards=2, shuffle=False)
    assert leg_sampler.effective_weights == {"combat_los": 0.0, "objective": 0.0, "navigation": 1.0}
    assert list(leg_sampler) == [0, 1, 2]

    # (c) 40/15/45 quotas + missing-category renormalization + ring_shards locality (<= num_shards MP4 decodes).
    bal_dir = _make_synthetic_policy_shards(
        tmp_path / "balanced_shards",
        num_shards=4,
        per_shard=5,
        h=64,
        w=64,
        scenarios=("player_hurt", "bomb_planted", "navigation"),
    )
    bal_ds = PackedShardDataset(bal_dir, cache_shards=2)
    sampler = EventBalancedShardGroupedSampler(bal_ds.manifest, ring_shards=2, shuffle=True, seed=7)
    indices = list(sampler)
    assert len(indices) == 20
    cats = [bal_ds.manifest.iloc[i]["scenario"] for i in indices]
    n_combat = sum(1 for c in cats if c == "player_hurt")
    n_obj = sum(1 for c in cats if c == "bomb_planted")
    n_nav = sum(1 for c in cats if c == "navigation")
    assert (n_combat, n_obj, n_nav) == (8, 3, 9)

    decode_calls = 0
    orig_load_shard = bal_ds._load_shard

    def _counting_load_shard(shard_name: str, v: int, t: int, has_rgb: bool) -> dict[str, Any]:
        nonlocal decode_calls
        if shard_name not in bal_ds._cache:
            decode_calls += 1
        return orig_load_shard(shard_name, v, t, has_rgb)

    bal_ds._load_shard = _counting_load_shard  # type: ignore[method-assign]
    for idx in indices:
        _ = bal_ds[idx]
    assert decode_calls <= 4

    # Missing objective category -> renormalized 40/45 (~0.4706 / 0.5294).
    no_obj_df = bal_ds.manifest[bal_ds.manifest["scenario"] != "bomb_planted"].reset_index(drop=True)
    no_obj_sampler = EventBalancedShardGroupedSampler(no_obj_df, ring_shards=2)
    assert no_obj_sampler.missing_categories == ("objective",)
    assert pytest.approx(no_obj_sampler.effective_weights["combat_los"], rel=1e-5) == 0.40 / 0.85
    assert pytest.approx(no_obj_sampler.effective_weights["navigation"], rel=1e-5) == 0.45 / 0.85


# ---------------------------------------------------------------------------
# Test 4: Advantage Precomputation, Sidecar Join & AWR Losses
# ---------------------------------------------------------------------------


def test_advantage_precompute_sidecar_join_and_awr_losses(tmp_path: Path) -> None:
    critic_cfg = SetIQLCriticConfig(
        player_dim=PLAYER_FEATURE_DIM,
        global_dim=GLOBAL_FEATURE_DIM,
        hidden_dim=32,
        num_set_layers=1,
        num_heads=4,
        action_emb_dim=32,
        n_step=2,
        gamma=0.99,
    )
    critic = SetIQLCritic(critic_cfg)
    norm_stats = NormStats(
        player_mean=np.zeros(PLAYER_FEATURE_DIM, dtype=np.float32),
        player_std=np.ones(PLAYER_FEATURE_DIM, dtype=np.float32),
        global_mean=np.zeros(GLOBAL_FEATURE_DIM, dtype=np.float32),
        global_std=np.ones(GLOBAL_FEATURE_DIM, dtype=np.float32),
    )
    ckpt_mgr = CheckpointManager(tmp_path / "critic_run")
    critic_opt = torch.optim.AdamW(critic.parameters(), lr=1e-4)
    ckpt_path = ckpt_mgr.save(
        model=critic,
        optimizer=critic_opt,
        global_step=1,
        epoch=1,
        config={"model": asdict(critic_cfg), "iql": {"n_step": 2, "gamma": 0.99}},
        extra={"norm_stats": norm_stats.to_dict()},
    )
    loaded = load_critic_checkpoint(ckpt_path, device="cpu")

    k_len = 4
    ticks = np.array([100, 104, 108, 112], dtype=np.int64)
    ct_pids = np.array([[0, 1, 2, 3, -1]] * k_len, dtype=np.int64)
    t_pids = np.array([[5, 6, 7, 8, 9]] * k_len, dtype=np.int64)
    ct_alive = np.array([[True, True, True, False, True]] * k_len, dtype=bool)
    t_alive = np.ones((k_len, 5), dtype=bool)
    rt = RoundTrajectory(
        match_id="m_adv",
        map_name="de_dust2",
        round_idx=1,
        round_freeze_end=100,
        round_end=112,
        winner="CT",
        reason="elim",
        ct_win=1.0,
        ticks=ticks,
        done=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        progress=np.linspace(0.0, 1.0, k_len, dtype=np.float32),
        heuristic_score=np.zeros(k_len, dtype=np.float32),
        ct_features=np.random.default_rng(1).normal(size=(k_len, 5, PLAYER_FEATURE_DIM)).astype(np.float32),
        t_features=np.random.default_rng(2).normal(size=(k_len, 5, PLAYER_FEATURE_DIM)).astype(np.float32),
        ct_mask=np.ones((k_len, 5), dtype=bool),
        t_mask=np.ones((k_len, 5), dtype=bool),
        ct_alive=ct_alive,
        t_alive=t_alive,
        ct_player_ids=ct_pids,
        t_player_ids=t_pids,
        global_ct=np.zeros((k_len, GLOBAL_FEATURE_DIM), dtype=np.float32),
        t_has_bomb=np.ones(k_len, dtype=np.float32),
        ct_rewards=np.zeros((k_len, 5), dtype=np.float32),
        t_rewards=np.zeros((k_len, 5), dtype=np.float32),
        ct_delta_pitch=np.zeros((k_len, 5), dtype=np.float32),
        ct_delta_yaw=np.zeros((k_len, 5), dtype=np.float32),
        ct_buttons_mask=np.zeros((k_len, 5), dtype=np.uint16),
        ct_weapon_select=np.zeros((k_len, 5), dtype=np.int32),
        ct_pitch_bin=np.full((k_len, 5), 32, dtype=np.int64),
        ct_yaw_bin=np.full((k_len, 5), 32, dtype=np.int64),
        ct_weapon_class=np.zeros((k_len, 5), dtype=np.int64),
        t_delta_pitch=np.zeros((k_len, 5), dtype=np.float32),
        t_delta_yaw=np.zeros((k_len, 5), dtype=np.float32),
        t_buttons_mask=np.zeros((k_len, 5), dtype=np.uint16),
        t_weapon_select=np.zeros((k_len, 5), dtype=np.int32),
        t_pitch_bin=np.full((k_len, 5), 32, dtype=np.int64),
        t_yaw_bin=np.full((k_len, 5), 32, dtype=np.int64),
        t_weapon_class=np.zeros((k_len, 5), dtype=np.int64),
    )

    sidecar_path = tmp_path / "advantages.parquet"
    pre_res = precompute_advantages(
        ckpt_path,
        sidecar_path,
        trajectories=[rt],
        device="cpu",
    )
    assert pre_res["invalid_pid_dropped"] == k_len
    tbl = pq.read_table(sidecar_path)
    assert tbl.schema.equals(ADVANTAGE_PARQUET_SCHEMA)
    assert Path(pre_res["stats_path"]).exists()

    # Parity check against SetIQLCritic.advantage(..., use_target=True)
    ds = ParquetTransitionDataset([rt], norm_stats=loaded.norm_stats, n_step=2, gamma=0.99)
    ego_idx = torch.nonzero(ds.trans_has_ego_action, as_tuple=False).reshape(-1)
    rb = ds._gather_batch(ego_idx)
    with torch.inference_mode():
        direct_adv = loaded.critic.advantage(
            rb["own_team"],
            rb["own_mask"],
            rb["opp_team"],
            rb["opp_mask"],
            rb["global_state"],
            rb["ego_slot_idx"],
            rb["ego_action"],
            use_target=True,
        ).numpy()
    df_sc = tbl.to_pandas()
    row0 = df_sc[(df_sc["player_id"] == 0) & (df_sc["tick"] == 100)].iloc[0]
    # Find matching index in ego_idx for player 0 tick 100
    for j, r_i in enumerate(ego_idx.tolist()):
        if bool(ds.trans_is_ct[r_i]) and int(ds.trans_slot_idx[r_i]) == 0 and int(ds.trans_step_idx[r_i]) == 0:
            assert pytest.approx(float(row0["advantage"]), abs=1e-5) == float(direct_adv[j])

    from cs2rl.train.train_policy import load_advantage_sidecar

    sidecar = load_advantage_sidecar(sidecar_path)

    # Test join across (T,), (V, T), (B, T), (B, V, T) ticks shapes + unmatched=1.0
    for ticks_arr, vf_arr, pids_arr in (
        (np.array([100, 104, 999]), np.ones((3,), dtype=bool), np.array(0)),
        (np.array([[100, 104, 999], [100, 104, 999]]), np.ones((2, 3), dtype=bool), np.array([0, 5])),
        (np.array([[100, 104, 999], [100, 104, 999]]), np.ones((2, 3), dtype=bool), np.array([0, 5])),
        (np.broadcast_to(np.array([100, 104, 999]), (2, 2, 3)).copy(), np.ones((2, 2, 3), dtype=bool), np.array([[0, 5], [0, 5]])),
    ):
        batch = {
            "match_id": ["m_adv", "m_adv"] if ticks_arr.ndim >= 2 and vf_arr.shape[0] == 2 and not (ticks_arr.ndim == 2 and np.asarray(pids_arr).ndim == 1 and isinstance("m_adv", str) and vf_arr.shape == (2, 3)) else "m_adv",
            "round_idx": [1, 1] if ticks_arr.ndim >= 2 and vf_arr.shape[0] == 2 else 1,
            "ticks": torch.from_numpy(ticks_arr),
            "player_ids": torch.from_numpy(np.asarray(pids_arr)),
            "valid_frames": torch.from_numpy(vf_arr),
        }
        if ticks_arr.ndim == 2 and pids_arr.shape == (2,):
            batch["match_id"] = ["m_adv", "m_adv"]
            batch["round_idx"] = [1, 1]
        joined = join_batch_advantages(batch, sidecar)
        assert joined.unmatched_frames >= 1
        w = compute_awr_weights(
            joined.advantages,
            joined.matched_mask,
            valid_frames=batch["valid_frames"],
            sidecar_mean=sidecar.mean,
            sidecar_std=sidecar.std,
            beta=3.0,
            max_sample_weight=20.0,
            unmatched_weight=1.0,
        )
        assert torch.all(w[~joined.matched_mask] == 1.0)

    # Extreme advantage clipping + ess_ratio + bc_anchor_alpha combination
    ext_w = compute_awr_weights(
        torch.tensor([[1000.0, -1000.0]]),
        torch.tensor([[True, True]]),
        valid_frames=torch.tensor([[True, True]]),
        beta=1.0,
        max_sample_weight=20.0,
    )
    assert float(ext_w.max()) == pytest.approx(20.0)

    space = ActionSpace()
    preds = {
        "pitch_logits": torch.randn((1, 2, 65)),
        "yaw_logits": torch.randn((1, 2, 65)),
        "button_logits": torch.randn((1, 2, 12)),
        "weapon_logits": torch.randn((1, 2, 44)),
    }
    loss_batch = {
        "valid_frames": torch.ones((1, 2), dtype=torch.bool),
        "actions": {
            "pitch_bin": torch.tensor([[32, 33]]),
            "yaw_bin": torch.tensor([[32, 31]]),
            "buttons": torch.zeros((1, 2, 12)),
            "weapon_class": torch.zeros((1, 2), dtype=torch.int64),
        },
    }
    l_awr_only = compute_policy_losses(
        preds,
        loss_batch,
        space,
        awr_weights=ext_w,
        bc_anchor_alpha=0.0,
        aux_weights={"enabled": False},
    )
    l_bc_only = compute_policy_losses(
        preds,
        loss_batch,
        space,
        awr_weights=None,
        bc_anchor_alpha=0.0,
        aux_weights={"enabled": False},
    )
    l_mix = compute_policy_losses(
        preds,
        loss_batch,
        space,
        awr_weights=ext_w,
        bc_anchor_alpha=0.25,
        aux_weights={"enabled": False},
    )
    assert 0.0 < float(l_mix["ess_ratio"]) <= 1.0
    expected_mix = 0.75 * float(l_awr_only["loss"]) + 0.25 * float(l_bc_only["loss"])
    assert float(l_mix["loss"]) == pytest.approx(expected_mix, rel=1e-5)


# ---------------------------------------------------------------------------
# Test 5: Ablation Variants (a, b1, b2, c) & scripts/train_policy.py CPU Smoke
# ---------------------------------------------------------------------------


def test_ablation_variants_and_cli_cpu_smoke(tmp_path: Path) -> None:
    shards_dir = _make_synthetic_policy_shards(
        tmp_path / "shards_ablation",
        num_shards=2,
        per_shard=2,
        t=3,
        h=252,
        w=448,
    )

    for variant in ("a", "b1", "b2"):
        run_dir = tmp_path / f"run_{variant}"
        res = train_policy(
            REPO_ROOT / "configs" / "action_bc.yaml",
            variant=variant,
            shards_dir=shards_dir,
            device="cpu",
            overrides={
                "pretrained": False,
                "d_model": 32,
                "n_layers": 1,
                "n_heads": 4,
                "batch_size": 2,
                "max_steps": 2,
                "num_workers": 0,
                "precision": "fp32",
                "run_dir": str(run_dir),
                "mirror_dir": None,
            },
        )
        assert res["global_step"] == 2
        assert np.isfinite(float(res["final_metrics"]["loss"]))
        assert float(res["final_metrics"]["grad_norm"]) > 0.0
        if variant in ("a", "b1"):
            assert float(res["final_metrics"]["aux_loss"]) == 0.0
        else:
            assert float(res["final_metrics"]["aux_loss"]) > 0.0

        raw_ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
        assert not any("critic" in k.lower() for k in raw_ckpt["model"].keys())
        loaded_pol, meta = load_policy_checkpoint(run_dir / "best.pt", device="cpu")
        assert loaded_pol.cfg.pretrained is False
        assert meta["global_step"] == 2

    # Variant c with advantage sidecar + init_checkpoint from b2
    sidecar_path = tmp_path / "adv_c.parquet"
    adv_tbl = pa.table(
        {
            "match_id": pa.array(["m_syn", "m_syn"], type=pa.string()),
            "round_idx": pa.array([0, 0], type=pa.int32()),
            "player_id": pa.array([0, 0], type=pa.int16()),
            "tick": pa.array([100, 104], type=pa.int64()),
            "advantage": pa.array([1.5, -0.5], type=pa.float32()),
        },
        schema=ADVANTAGE_PARQUET_SCHEMA,
    )
    pq.write_table(adv_tbl, sidecar_path)
    (tmp_path / "adv_c.stats.json").write_text(json.dumps({"mean": 0.5, "std": 1.0, "count": 2}))

    res_c = train_policy(
        REPO_ROOT / "configs" / "action_awr.yaml",
        variant="c",
        shards_dir=shards_dir,
        adv_sidecar_path=sidecar_path,
        adv_stats_path=tmp_path / "adv_c.stats.json",
        init_checkpoint=tmp_path / "run_b2" / "best.pt",
        device="cpu",
        overrides={
            "pretrained": False,
            "d_model": 32,
            "n_layers": 1,
            "n_heads": 4,
            "batch_size": 2,
            "max_steps": 2,
            "num_workers": 0,
            "precision": "fp32",
            "run_dir": str(tmp_path / "run_c"),
            "mirror_dir": None,
        },
    )
    assert res_c["matched_frames"] >= 1
    assert res_c["unmatched_frames"] >= 1
    assert 0.0 < float(res_c["final_metrics"]["ess_ratio"]) <= 1.0

    # CLI smoke test on vit_s 288x512 shards
    vit_shards = _make_synthetic_policy_shards(
        tmp_path / "shards_vit",
        num_shards=1,
        per_shard=2,
        t=2,
        h=288,
        w=512,
    )
    vit_run = tmp_path / "run_vit_cli"
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "train_policy.py"),
            "--variant",
            "b2",
            "--shards-dir",
            str(vit_shards),
            "--run-dir",
            str(vit_run),
            "--device",
            "cpu",
            "--no-pretrained",
            "--backbone",
            "vit_s",
            "--d-model",
            "32",
            "--n-layers",
            "1",
            "--n-heads",
            "4",
            "--batch-size",
            "2",
            "--max-steps",
            "2",
            "--num-workers",
            "0",
            "--precision",
            "fp32",
            "--mirror-dir",
            "none",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    cli_out = json.loads(proc.stdout)
    assert cli_out["global_step"] == 2
    assert (vit_run / "best.pt").exists()


# ---------------------------------------------------------------------------
# Test 6: Real Local CPU Subprocess SIGTERM -> --resume auto
# ---------------------------------------------------------------------------


def test_subprocess_sigterm_resume_auto_cpu(tmp_path: Path) -> None:
    train_shards = _make_synthetic_policy_shards(
        tmp_path / "sig_train",
        num_shards=2,
        per_shard=8,
        t=2,
        h=252,
        w=448,
    )
    val_shards = _make_synthetic_policy_shards(
        tmp_path / "sig_val",
        num_shards=1,
        per_shard=2,
        t=2,
        h=252,
        w=448,
        split="val",
    )
    run_dir = tmp_path / "sig_run"
    mirror_dir = tmp_path / "sig_mirror"
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "train_policy.py"),
        "--variant",
        "b2",
        "--shards-dir",
        str(train_shards),
        "--val-shards-dir",
        str(val_shards),
        "--run-dir",
        str(run_dir),
        "--mirror-dir",
        str(mirror_dir),
        "--eval-every-steps",
        "1",
        "--device",
        "cpu",
        "--no-pretrained",
        "--d-model",
        "32",
        "--n-layers",
        "1",
        "--n-heads",
        "4",
        "--batch-size",
        "2",
        "--max-steps",
        "6",
        "--num-workers",
        "0",
        "--precision",
        "fp32",
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )

    metrics_path = run_dir / "metrics.jsonl"
    deadline = time.monotonic() + 90.0
    logged_steps = 0
    try:
        while time.monotonic() < deadline:
            if metrics_path.exists():
                lines = [ln for ln in metrics_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
                logged_steps = len(lines)
                if logged_steps >= 2:
                    break
            assert proc.poll() is None, f"Subprocess exited early with rc={proc.returncode}"
            time.sleep(0.1)
        assert logged_steps >= 2, "Timed out waiting for >=2 steps in metrics.jsonl"

        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        stdout, stderr = proc.communicate(timeout=45.0)
        assert proc.returncode == 0, f"Preempted process failed rc={proc.returncode}\nstderr={stderr}"
        preempt_res = json.loads(stdout)
        assert preempt_res["preempted"] is True
        preempt_step = int(preempt_res["global_step"])
        assert 2 <= preempt_step < 6
        assert (run_dir / "latest.pt").exists()
        assert (mirror_dir / "latest.pt").exists()
    finally:
        if proc.poll() is None:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            proc.wait(timeout=10.0)

    resume_proc = subprocess.run(
        [*cmd, "--resume", "auto"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=90.0,
    )
    resume_res = json.loads(resume_proc.stdout)
    assert resume_res["resumed_from"] is not None
    assert int(resume_res["global_step"]) == 6

    steps = [json.loads(ln)["step"] for ln in metrics_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    dedup_steps = sorted(set(steps))
    assert dedup_steps == [1, 2, 3, 4, 5, 6]


# ---------------------------------------------------------------------------
# Test 7: policy_eval.py, evaluate_4_slices, Lazy RGB (<10 POVs) & eval_policy.py CLI
# ---------------------------------------------------------------------------


def test_stage2_policy_eval_4_slices_and_zero_prev_action(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    er_full = _make_synthetic_eval_round(ticks_range=(100, 120), match_id="m_eval", round_idx=0, with_duel_and_damage=True)
    er_empty = _make_synthetic_eval_round(ticks_range=(200, 216), match_id="m_empty", round_idx=1, with_duel_and_damage=False)

    # Test both dinov2_s (252x448) and vit_s (288x512)
    for backbone, h, w in (("dinov2_s", 252, 448), ("vit_s", 288, 512)):
        cfg = _tiny_policy_cfg(backbone=backbone, use_aux_heads=True)
        policy = VisualActionPolicy(cfg)

        forward_calls: list[tuple[int, int]] = []
        orig_forward = VisualActionPolicy.forward

        def _spy_forward(
            self_mod: VisualActionPolicy,
            rgb: torch.Tensor,
            prev_action: dict[str, torch.Tensor] | None = None,
            *,
            valid_frames: torch.Tensor | None = None,
            return_aux: bool = False,
        ) -> dict[str, torch.Tensor]:
            b_eff = rgb.shape[0] * rgb.shape[1] if rgb.ndim == 6 else rgb.shape[0]
            t_len = rgb.shape[-4]
            forward_calls.append((int(b_eff), int(t_len)))
            return orig_forward(self_mod, rgb, prev_action, valid_frames=valid_frames, return_aux=return_aux)

        monkeypatch.setattr(VisualActionPolicy, "forward", _spy_forward)

        predictor = Stage2PolicyActionPredictor(
            policy,
            device="cpu",
            chunk_size=2,
            context_len=2,
            view_batch_size=3,
        )
        assert isinstance(predictor, ActionPredictor)

        # Build obs with mismatched RGB resolution (128x224) + poisoned states/visibility traps.
        base_obs = build_round_observations(er_full)

        class _NoAccessDict(dict):
            def __getitem__(self, key: str) -> Any:
                if key in ("states", "visibility"):
                    raise AssertionError(f"Predictor illegally read obs[{key!r}]")
                return super().__getitem__(key)

            def get(self, key: str, default: Any = None) -> Any:
                if key in ("states", "visibility"):
                    raise AssertionError(f"Predictor illegally read obs[{key!r}] via get()")
                return super().get(key, default)

        rgb_mismatch = np.random.default_rng(7).integers(0, 255, size=(10, len(er_full.ticks), 3, 128, 224), dtype=np.uint8)
        trapped_obs = _NoAccessDict(base_obs)
        trapped_obs["rgb"] = rgb_mismatch
        pred_a = predictor.predict(trapped_obs)
        assert pred_a.delta_pitch.shape == (10, len(er_full.ticks))
        assert pred_a.pitch_logits is not None and pred_a.yaw_logits is not None
        assert pred_a.button_logits is not None and pred_a.weapon_logits is not None
        assert all(b_eff <= 3 and t_len <= 2 for b_eff, t_len in forward_calls)

        # Strict causality across chunks: mutate future t >= 3 and confirm t < 3 logits unchanged.
        future_obs = dict(base_obs)
        rgb_fut = rgb_mismatch.copy()
        rgb_fut[:, 3:] = 255 - rgb_fut[:, 3:]
        future_obs["rgb"] = rgb_fut
        pred_fut = predictor.predict(future_obs)
        assert np.allclose(pred_a.pitch_logits[:, :3], pred_fut.pitch_logits[:, :3], atol=1e-6)

        # zero_prev_action=True ignores poisoned obs["prev_action"] and matches prev_action=None.
        zero_pred = Stage2PolicyActionPredictor(policy, device="cpu", chunk_size=2, view_batch_size=5, zero_prev_action=True)
        poisoned_obs = dict(base_obs)
        poisoned_obs["rgb"] = rgb_mismatch
        poisoned_obs["prev_action"] = {
            "delta_pitch": np.full((10, len(er_full.ticks)), -29.0, dtype=np.float32),
            "delta_yaw": np.full((10, len(er_full.ticks)), -89.0, dtype=np.float32),
            "buttons": np.ones((10, len(er_full.ticks), 12), dtype=np.float32),
            "weapon_class": np.full((10, len(er_full.ticks)), 5, dtype=np.int64),
            "pitch_bin": np.zeros((10, len(er_full.ticks)), dtype=np.int64),
            "yaw_bin": np.zeros((10, len(er_full.ticks)), dtype=np.int64),
            "valid": np.ones((10, len(er_full.ticks)), dtype=bool),
        }
        no_prev_obs = dict(poisoned_obs)
        no_prev_obs["prev_action"] = None
        res_z = zero_pred.predict(poisoned_obs)
        res_none = zero_pred.predict(no_prev_obs)
        assert np.allclose(res_z.pitch_logits, res_none.pitch_logits, atol=1e-6)

        monkeypatch.undo()

    # Lazy RGB obs_transform via mocked hub with <10 POVs + strided decode.
    clip_mp4 = tmp_path / "sample_pov0.rgb.mp4"
    with av.open(str(clip_mp4), mode="w") as cont:
        st = cont.add_stream("libx264", rate=32)
        st.width = 64
        st.height = 64
        st.pix_fmt = "yuv420p"
        for f_i in range(12):
            arr = np.full((64, 64, 3), f_i * 10, dtype=np.uint8)
            vf = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for pkt in st.encode(vf):
                cont.mux(pkt)
        for pkt in st.encode():
            cont.mux(pkt)
    raw_mp4_bytes = clip_mp4.read_bytes()

    # Verify strided decode skips odd frames
    strided = decode_clip_rgb_strided(raw_mp4_bytes, start_frame=0, num_frames=12, stride=2, fps=32, width=64, height=64)
    assert sorted(strided.keys()) == [0, 1, 2, 3, 4, 5]

    class _MockHub:
        clips = pd.DataFrame(
            [
                {
                    "match_id": "m_eval",
                    "round_idx": 0,
                    "player_id": 0,
                    "sample_key": "sk_p0",
                    "fps": 32,
                    "frame0_tick": 100,
                    "frame_tick_stride": 2,
                    "num_frames": 12,
                }
            ]
        )

        def find_shard_for_sample(self, match_id: str, sample_key: str) -> tuple[Any, Path, dict[str, tuple[int, int]]]:
            return None, clip_mp4, {f"{sample_key}.rgb.mp4": (0, len(raw_mp4_bytes))}

        def read_tar_bytes(self, tar_path: Path, offset: int, size: int) -> bytes:
            return raw_mp4_bytes[offset : offset + size]

    obs_tf = make_lazy_rgb_obs_transform(hub=_MockHub(), width=448, height=252, target_fps=16)  # type: ignore[arg-type]
    tiny_pol = VisualActionPolicy(_tiny_policy_cfg(backbone="dinov2_s", use_aux_heads=False))
    eval_out = evaluate_stage2_policy(
        [er_full],
        tiny_pol,
        obs_transform=obs_tf,
        device="cpu",
        chunk_size=4,
        view_batch_size=5,
    )
    assert set(eval_out["predictors"].keys()) == {"stage2_policy", "persistence", "stage2_policy_zero_prev_action"}
    direct_persist = evaluate_4_slices([er_full], PersistenceActionPredictor())
    assert direct_persist == eval_out["predictors"]["persistence"]
    for pname in ("stage2_policy", "persistence", "stage2_policy_zero_prev_action"):
        summary_m = eval_out["summary"][pname]
        assert set(summary_m.keys()) == {
            "target_dir_acc",
            "time_to_first_shot_sec",
            "aim_on_bbox_rate",
            "window_fire_recall",
        }
        # Empty-slice check (n=0 -> None)
    empty_res = evaluate_stage2_policy(
        [er_empty],
        tiny_pol,
        obs_transform=obs_tf,
        device="cpu",
        chunk_size=4,
        view_batch_size=5,
    )
    assert empty_res["summary"]["stage2_policy"]["target_dir_acc"] is None
    assert empty_res["summary"]["stage2_policy"]["aim_on_bbox_rate"] is None
    assert empty_res["summary"]["stage2_policy"]["window_fire_recall"] is None

    # End-to-end offline CLI scripts/eval_policy.py on synthetic shards + CPU checkpoint
    eval_shards = _make_synthetic_policy_shards(
        tmp_path / "eval_cli_shards",
        num_shards=1,
        per_shard=2,
        v=2,
        t=4,
        h=252,
        w=448,
        split="val",
    )
    ckpt_dir = tmp_path / "eval_cli_ckpt"
    train_policy(
        REPO_ROOT / "configs" / "action_bc.yaml",
        variant="b1",
        shards_dir=eval_shards,
        device="cpu",
        overrides={
            "pretrained": False,
            "d_model": 32,
            "n_layers": 1,
            "n_heads": 4,
            "batch_size": 2,
            "max_steps": 1,
            "num_workers": 0,
            "precision": "fp32",
            "run_dir": str(ckpt_dir),
            "mirror_dir": None,
        },
    )
    reconstructed = load_eval_rounds_from_shards(eval_shards)
    assert len(reconstructed) == 1

    eval_out_dir = tmp_path / "eval_cli_out"
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    cli_proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "eval_policy.py"),
            "--checkpoint",
            str(ckpt_dir / "best.pt"),
            "--shards-dir",
            str(eval_shards),
            "--device",
            "cpu",
            "--chunk-size",
            "2",
            "--view-batch-size",
            "2",
            "--out-dir",
            str(eval_out_dir),
            "--visualize",
            "--num-viz-rounds",
            "1",
            "--video-max-frames",
            "4",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    cli_summary = json.loads(cli_proc.stdout)
    assert Path(cli_summary["json_report"]).exists()
    assert Path(cli_summary["md_report"]).exists()
    assert len(cli_summary["videos"]) == 1
    assert Path(cli_summary["videos"][0]).exists()
    # Verify RFC 8259 JSON (no NaN/Inf)
    json.loads(Path(cli_summary["json_report"]).read_text(encoding="utf-8"), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


# ---------------------------------------------------------------------------
# Test 8: Side-by-Side Overlay MP4 Visualization & Import Hygiene
# ---------------------------------------------------------------------------


def test_visualize_side_by_side_overlay_mp4(tmp_path: Path) -> None:
    # AST check: zero cv2 / imageio imports and no cs2rl.eval.__init__ / sandbox imports.
    for rel_path in (
        "src/cs2rl/eval/policy_eval.py",
        "src/cs2rl/eval/visualize.py",
        "scripts/eval_policy.py",
    ):
        tree = ast.parse((REPO_ROOT / rel_path).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name not in ("cv2", "imageio")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("cv2")
                assert not mod.startswith("imageio")
                assert mod != "cs2rl.eval"
                assert "sandbox" not in mod

    # Projection parity check
    assert project_aim_delta(89.5, 0.0) is None
    px, py = project_aim_delta(0.0, 0.0) or (-1.0, -1.0)
    assert (px, py) == (pytest.approx(0.5), pytest.approx(0.5))
    px_s, py_s = project_aim_delta(5.0, -10.0, is_scoped=True) or (-1.0, -1.0)
    assert px_s > 0.5 and py_s > 0.5

    # Export with odd dimensions (251x447), short T=2, dead frame, zero enemies, missing cameras.
    out_odd = tmp_path / "odd_overlay.mp4"
    frames_odd = np.zeros((2, 3, 251, 447), dtype=np.uint8)
    export_side_by_side_mp4(
        frames_odd,
        out_odd,
        gt_delta_pitch=np.array([2.0, 0.0], dtype=np.float32),
        gt_delta_yaw=np.array([-4.0, 0.0], dtype=np.float32),
        gt_buttons=np.array([[1.0] + [0.0] * 11, [0.0] * 12], dtype=np.float32),
        pred_delta_pitch=np.array([1.0, 0.0], dtype=np.float32),
        pred_delta_yaw=np.array([-2.0, 0.0], dtype=np.float32),
        pred_buttons=np.array([[1.0] + [0.0] * 11, [0.0] * 12], dtype=np.float32),
        valid_frames=np.array([True, False], dtype=bool),
        alive=np.array([True, False], dtype=bool),
        fps=16,
    )
    assert out_odd.exists()
    assert not list(tmp_path.glob("*.tmp.mp4"))

    with av.open(str(out_odd)) as cont:
        stream = cont.streams.video[0]
        assert stream.codec_context.name == "h264"
        assert stream.pix_fmt == "yuv420p"
        decoded = [f.to_ndarray(format="rgb24") for f in cont.decode(video=0)]
    assert len(decoded) == 2
    assert decoded[0].shape == (252, 896, 3)  # padded from 251x447 -> 252x448 per panel
    assert decoded[0].std() > 1.0  # overlays rendered

    # Full EvalRoundData overlay with visible enemy boxes & T=1 edge case
    er = _make_synthetic_eval_round(ticks_range=(100, 116), match_id="m_viz", round_idx=0, with_duel_and_damage=True)
    k_len = len(er.ticks)
    rgb_vt = np.full((10, k_len, 3, 128, 128), 32, dtype=np.uint8)
    pred = ActionPrediction(
        delta_pitch=np.zeros((10, k_len), dtype=np.float32),
        delta_yaw=np.full((10, k_len), -3.0, dtype=np.float32),
        button_probs=np.full((10, k_len, 12), 0.1, dtype=np.float32),
        weapon_class=np.zeros((10, k_len), dtype=np.int64),
    )
    pred.button_probs[:, :, BUTTON_INDEX["fire"]] = 0.9
    out_er = tmp_path / "er_overlay.mp4"
    export_eval_round_overlay(er, rgb_vt, pred, out_er, max_frames=1)
    with av.open(str(out_er)) as cont:
        decoded_er = [f.to_ndarray(format="rgb24") for f in cont.decode(video=0)]
    assert len(decoded_er) == 1
    assert decoded_er[0].shape == (128, 256, 3)
