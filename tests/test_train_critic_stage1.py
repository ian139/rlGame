"""Unit tests for Stage 1 critic training, MPS guardrails, checkpointing, and CLIs."""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import yaml

import cs2rl.train as train_pkg
from cs2rl.data.parquet_trajectory import (
    NormStats,
    ParquetTransitionDataset,
    TrajectoryBuildConfig,
    build_match_trajectories_from_tables,
    save_match_cache,
)
from cs2rl.data.schema import BUTTON_NAMES, unpack_buttons
from cs2rl.eval.offline_action import PriorActionPredictor
from cs2rl.models import SetIQLCritic
from cs2rl.train import (
    CriticTrainConfig,
    LoadedCriticCheckpoint,
    PreparedCriticData,
    configure_mps_watermarks,
    device_memory_mb,
    load_critic_checkpoint,
    load_critic_train_config,
    prepare_critic_data,
    sdpa_dropout,
    train_critic,
    train_critic_from_datasets,
)


def _load_script_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_synthetic_match_tables(
    match_id: str,
    *,
    winners: tuple[str, ...] = ("CT", "T"),
    ticks_per_round: int = 80,
) -> tuple[pa.Table, pa.Table, pa.Table, pa.Table]:
    """Create 64 Hz synthetic states, actions, events, and visibility tables for 10 players."""
    state_rows: list[dict[str, Any]] = []
    action_rows: list[dict[str, Any]] = []
    event_rows: list[dict[str, Any]] = []
    vis_rows: list[dict[str, Any]] = []

    for r_idx, winner in enumerate(winners):
        freeze_end = 100 + r_idx * 1000
        r_end = freeze_end + ticks_per_round
        event_rows.append(
            {
                "tick": freeze_end,
                "round_idx": r_idx,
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
                "weapon_id": None,
            }
        )
        # Combat + plant/defuse events inside live ticks for slice & advantage coverage.
        hurt_tick = freeze_end + 36
        event_rows.append(
            {
                "tick": hurt_tick,
                "round_idx": r_idx,
                "event": "player_hurt",
                "player_id": 5 if winner == "CT" else 0,
                "attacker_id": 0 if winner == "CT" else 5,
                "assister_id": None,
                "dmg_health": 35.0,
                "site": None,
                "winner": None,
                "reason": None,
                "player_x": None,
                "player_y": None,
                "player_z": None,
                "weapon_id": 16,
            }
        )
        plant_tick = freeze_end + 52
        event_rows.append(
            {
                "tick": plant_tick,
                "round_idx": r_idx,
                "event": "bomb_planted",
                "player_id": 5,
                "attacker_id": None,
                "assister_id": None,
                "dmg_health": None,
                "site": "BombsiteA",
                "winner": None,
                "reason": None,
                "player_x": 120.0,
                "player_y": -40.0,
                "player_z": 64.0,
                "weapon_id": 49,
            }
        )
        if winner == "CT":
            event_rows.append(
                {
                    "tick": r_end - 4,
                    "round_idx": r_idx,
                    "event": "bomb_defused",
                    "player_id": 2,
                    "attacker_id": None,
                    "assister_id": None,
                    "dmg_health": None,
                    "site": "BombsiteA",
                    "winner": None,
                    "reason": None,
                    "player_x": None,
                    "player_y": None,
                    "player_z": None,
                    "weapon_id": None,
                }
            )
        event_rows.append(
            {
                "tick": r_end,
                "round_idx": r_idx,
                "event": "round_end",
                "player_id": None,
                "attacker_id": None,
                "assister_id": None,
                "dmg_health": None,
                "site": None,
                "winner": winner,
                "reason": "ct_win" if winner == "CT" else "t_win",
                "player_x": None,
                "player_y": None,
                "player_z": None,
                "weapon_id": None,
            }
        )

        for tick in range(freeze_end, r_end + 1):
            for pid in range(10):
                # Swap teams on round 1 to mirror halftime swap.
                is_ct = (pid < 5) if (r_idx % 2 == 0) else (pid >= 5)
                team_num = 3 if is_ct else 2
                health = 100 if (winner == "CT" or not is_ct or tick < r_end - 8) else 0
                alive = health > 0
                aw = 16 if is_ct else 7
                state_rows.append(
                    {
                        "tick": tick,
                        "player_id": pid,
                        "round_idx": r_idx,
                        "pitch": 1.0 if is_ct else -1.0,
                        "yaw": float(pid * 10),
                        "pos_x": float(100.0 + pid * 15.0 + (tick - freeze_end) * 0.2),
                        "pos_y": float(-80.0 + pid * 12.0),
                        "pos_z": 64.0,
                        "vel_x": 50.0 if alive else 0.0,
                        "vel_y": 0.0,
                        "vel_z": 0.0,
                        "grounded": True,
                        "duck_amount": 0.0,
                        "active_weapon_id": aw if alive else 0,
                        "inventory_ids": [aw] if alive else [],
                        "is_scoped": False,
                        "zoom_level": 0,
                        "is_reloading": False,
                        "ammo_clip": 30 if alive else None,
                        "ammo_reserve": 90 if alive else None,
                        "player_alive": alive,
                        "health": health,
                        "armor_value": 100 if alive else 0,
                        "has_helmet": alive,
                        "has_defuser": bool(is_ct and pid in (2, 7)),
                        "has_bomb": bool((not is_ct) and pid == 5),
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
                btns["forward"] = pid % 2 == 0
                btns["fire"] = tick == hurt_tick - 4 and pid == (0 if winner == "CT" else 5)
                btns["use"] = tick >= r_end - 16 and pid == 2
                action_rows.append(
                    {
                        "tick": tick,
                        "player_id": pid,
                        "round_idx": r_idx,
                        "delta_pitch": 0.5 if pid == 0 else -0.25,
                        "delta_yaw": -1.0 if pid == 5 else 0.5,
                        **btns,
                        "weapon_select": 0,
                    }
                )
                if tick % 2 == 0:
                    enemy_pid = 5 if pid < 5 else 0
                    vis_list = (
                        [
                            {
                                "player_id": enemy_pid,
                                "relation": "enemy",
                                "bbox": [660, 320, 740, 440],
                                "line_of_sight": True,
                                "smoke_possible": False,
                                "visible": True,
                            }
                        ]
                        if (pid in (0, 5) and tick == freeze_end + 16)
                        else []
                    )
                    vis_rows.append(
                        {
                            "match_id": match_id,
                            "round_idx": r_idx,
                            "pov_idx": pid,
                            "frame_idx": (tick - freeze_end) // 2,
                            "tick": tick,
                            "camera_known": alive,
                            "players": vis_list if alive else None,
                        }
                    )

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

    return (
        pa.Table.from_pylist(state_rows, schema=states_schema),
        pa.Table.from_pylist(action_rows),
        pa.Table.from_pandas(pd.DataFrame(event_rows), preserve_index=False),
        pa.Table.from_pylist(vis_rows, schema=vis_schema),
    )


class _FakeParquetHub:
    """In-memory/local-disk fake CounterStrikeHub strictly serving Parquet tables."""

    def __init__(
        self,
        root: Path,
        *,
        train_ids: tuple[str, ...] = ("m_train_0", "m_train_1"),
        val_ids: tuple[str, ...] = ("m_val_0", "m_val_1"),
        test_ids: tuple[str, ...] = ("m_test_0",),
        release: str = "1k",
    ) -> None:
        self.root = Path(root)
        self.release = release
        self.requested_tables: list[tuple[str, str]] = []
        self._splits = {
            "train": list(train_ids),
            "val": list(val_ids),
            "test": list(test_ids),
        }
        self._table_dir = self.root / "tables"
        self._table_dir.mkdir(parents=True, exist_ok=True)
        for split_name, mids in self._splits.items():
            for idx, mid in enumerate(mids):
                winners = ("CT", "T") if idx % 2 == 0 else ("T", "CT")
                s, a, e, v = _make_synthetic_match_tables(mid, winners=winners)
                mdir = self._table_dir / mid
                mdir.mkdir(parents=True, exist_ok=True)
                pq.write_table(s, mdir / "states.parquet")
                pq.write_table(a, mdir / "actions.parquet")
                pq.write_table(e, mdir / "events.parquet")
                pq.write_table(v, mdir / "visibility.parquet")

    def split_match_ids(self, split: str, map_name: str | None = None) -> list[str]:
        _ = map_name
        return list(self._splits.get(split, []))

    def match_map(self, match_id: str) -> str:
        _ = match_id
        return "de_dust2"

    def download_table(self, match_id: str, table: str) -> Path:
        self.requested_tables.append((match_id, table))
        return self._table_dir / match_id / f"{table}.parquet"


def test_load_critic_train_config_and_exports(tmp_path: Path):
    cfg = load_critic_train_config("configs/critic.yaml")
    assert isinstance(cfg, CriticTrainConfig)
    assert cfg.data.parquet_only is True
    assert cfg.data.sample_hz == 16
    assert cfg.data.tick_stride == 4
    assert cfg.data.train_split == "train"
    assert cfg.data.val_split == "val"
    assert cfg.model.tau == cfg.iql.tau
    assert cfg.model.tau_ego == cfg.iql.tau_ego == 0.50
    assert cfg.model.n_step == cfg.iql.n_step == 8
    assert cfg.model.gamma == cfg.iql.gamma == 0.995
    assert cfg.model.polyak_tau == cfg.iql.polyak_tau == 0.02
    assert cfg.model.advantage_beta == cfg.iql.advantage_beta
    assert cfg.model.v_team_loss_weight == cfg.iql.v_team_loss_weight == 1.0
    assert cfg.model.v_team_bce_weight == cfg.iql.v_team_bce_weight == 0.15
    assert cfg.model.v_team_label_smoothing == cfg.iql.v_team_label_smoothing == 0.10
    assert cfg.model.v_team_td_weight == cfg.iql.v_team_td_weight == 0.85
    assert cfg.model.v_team_detach_logit_repr is True
    assert cfg.model.team_return_loss_weight == cfg.iql.team_return_loss_weight == 1.0
    assert cfg.model.v_ego_loss_weight == cfg.iql.v_ego_loss_weight == 2.0
    assert cfg.model.ood_action_reg == cfg.iql.ood_action_reg == 0.25
    assert cfg.model.mlp_dropout == 0.1
    assert cfg.model.attn_dropout == 0.0
    assert cfg.train.early_stop_patience == 4
    assert cfg.mps.high_watermark_ratio == 0.25
    assert cfg.mps.low_watermark_ratio == 0.15

    expected_exports = {
        "CriticDataConfig",
        "CriticMpsConfig",
        "CriticTrainConfig",
        "IQLHyperConfig",
        "LoadedCriticCheckpoint",
        "NormalizationConfig",
        "PreparedCriticData",
        "TrainLoopConfig",
        "load_critic_checkpoint",
        "load_critic_train_config",
        "load_split_eval_rounds",
        "prepare_critic_data",
        "train_critic",
        "train_critic_from_datasets",
    }
    for name in expected_exports:
        assert hasattr(train_pkg, name), f"Missing export {name} in cs2rl.train"

    base_raw = yaml.safe_load(Path("configs/critic.yaml").read_text(encoding="utf-8"))

    # Reject parquet_only=False
    bad_pq = json.loads(json.dumps(base_raw))
    bad_pq["data"]["parquet_only"] = False
    p_bad = tmp_path / "bad_pq.yaml"
    p_bad.write_text(yaml.safe_dump(bad_pq))
    with pytest.raises(ValueError, match="parquet_only"):
        load_critic_train_config(p_bad)

    # Reject fit_split != train
    bad_norm = json.loads(json.dumps(base_raw))
    bad_norm["normalization"]["fit_split"] = "val"
    p_norm = tmp_path / "bad_norm.yaml"
    p_norm.write_text(yaml.safe_dump(bad_norm))
    with pytest.raises(ValueError, match="fit_split"):
        load_critic_train_config(p_norm)

    # Reject mps.dtype = float64
    bad_dtype = json.loads(json.dumps(base_raw))
    bad_dtype["mps"]["dtype"] = "float64"
    p_dtype = tmp_path / "bad_dtype.yaml"
    p_dtype.write_text(yaml.safe_dump(bad_dtype))
    with pytest.raises(ValueError, match="float32"):
        load_critic_train_config(p_dtype)

    # Reject test in train/val split
    bad_split = json.loads(json.dumps(base_raw))
    bad_split["data"]["splits"]["val"] = "test"
    p_split = tmp_path / "bad_split.yaml"
    p_split.write_text(yaml.safe_dump(bad_split))
    with pytest.raises(ValueError, match="val_split"):
        load_critic_train_config(p_split)


def test_strict_split_guard_and_no_tar_or_clip_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    forbidden_names = {
        "CounterStrikeReader",
        "CounterStrikeWindowDataset",
        "BoundedShardCache",
        "read_clip_window",
        "read_round_window",
        "find_shard_for_sample",
        "read_tar_bytes",
        "tar_member_index",
        "scipy",
        "sklearn",
    }
    for rel_path in (
        "src/cs2rl/train/train_critic.py",
        "scripts/train_critic.py",
        "scripts/eval_stage1.py",
    ):
        src_text = Path(rel_path).read_text(encoding="utf-8")
        assert ".tar" not in src_text, f"Unexpected '.tar' literal in {rel_path}"
        tree = ast.parse(src_text)
        found: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in forbidden_names:
                        found.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.module and node.module.split(".")[0] in forbidden_names:
                    found.add(node.module)
                for alias in node.names:
                    if alias.name in forbidden_names:
                        found.add(alias.name)
            elif isinstance(node, ast.Attribute) and node.attr in forbidden_names:
                found.add(node.attr)
            elif isinstance(node, ast.Name) and node.id in forbidden_names:
                found.add(node.id)
        assert not found, f"Forbidden references in {rel_path}: {found}"

    # Verify scripts/train_critic.py has no --split or test options.
    tc_cli = _load_script_module("scripts_train_critic_guard", Path("scripts/train_critic.py"))

    opt_strings = [opt for act in tc_cli.build_parser()._actions for opt in act.option_strings]
    assert "--split" not in opt_strings
    assert all("test" not in o for o in opt_strings)

    # Verify prepare_critic_data & train_critic never touch test matches.
    fake_hub = _FakeParquetHub(tmp_path / "hub")
    base_cfg = load_critic_train_config("configs/critic.yaml")
    cfg = CriticTrainConfig(
        data=type(base_cfg.data)(
            cache_dir=str(tmp_path / "cache"),
            traj_cache_dir=str(tmp_path / "traj"),
            norm_stats_path=str(tmp_path / "norm_stats.json"),
        ),
        rewards=base_cfg.rewards,
        normalization=base_cfg.normalization,
        model=type(base_cfg.model)(hidden_dim=32, num_heads=4, num_set_layers=1, action_emb_dim=16),
        iql=base_cfg.iql,
        train=type(base_cfg.train)(
            epochs=1,
            batch_size=32,
            warmup_steps=2,
            run_dir=str(tmp_path / "run"),
        ),
        mps=base_cfg.mps,
    )
    out = train_critic(
        cfg,
        hub=fake_hub,  # type: ignore[arg-type]
        device="cpu",
        val_bootstrap_samples=0,
    )
    assert Path(out["best_checkpoint"]).exists()
    touched_mids = {mid for mid, _tbl in fake_hub.requested_tables}
    assert "m_test_0" not in touched_mids
    assert touched_mids == {"m_train_0", "m_train_1", "m_val_0", "m_val_1"}
    assert not (tmp_path / "traj" / "1k" / "test").exists()

    # Verify scripts/eval_stage1.py --split test without --allow-test-eval exits 2 BEFORE hub access.
    eval_cli = _load_script_module("scripts_eval_stage1_guard", Path("scripts/eval_stage1.py"))

    def _boom_hub(*_a: Any, **_kw: Any) -> None:
        raise AssertionError("CounterStrikeHub should not be initialized when --split test is gated!")

    monkeypatch.setattr(eval_cli, "CounterStrikeHub", _boom_hub)
    rc = eval_cli.main(["--split", "test"])
    assert rc == 2


def test_mps_guardrails_and_zero_fp64(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    assert sdpa_dropout("mps", 0.2) == 0.0
    mem = device_memory_mb("cpu")
    assert "driver_mb" in mem and "allocated_mb" in mem

    call_order: list[str] = []
    orig_cfg_wm = configure_mps_watermarks

    def _wrapped_wm(high: float = 0.25, low: float = 0.15) -> tuple[str, str]:
        call_order.append("watermarks")
        return orig_cfg_wm(high, low)

    tc_mod = sys.modules["cs2rl.train.train_critic"]

    def _wrapped_pick(prefer: str | None = None) -> torch.device:
        call_order.append("pick")
        return torch.device("cpu")

    monkeypatch.setattr(tc_mod, "configure_mps_watermarks", _wrapped_wm)
    monkeypatch.setattr(tc_mod, "pick_device", _wrapped_pick)

    fake_hub = _FakeParquetHub(tmp_path / "hub")
    base_cfg = load_critic_train_config("configs/critic.yaml")
    cfg = CriticTrainConfig(
        data=type(base_cfg.data)(
            cache_dir=str(tmp_path / "cache"),
            traj_cache_dir=str(tmp_path / "traj"),
            norm_stats_path=str(tmp_path / "norm_stats.json"),
        ),
        rewards=base_cfg.rewards,
        normalization=base_cfg.normalization,
        model=type(base_cfg.model)(
            hidden_dim=32, num_heads=4, num_set_layers=1, action_emb_dim=16, attn_dropout=0.25
        ),
        iql=base_cfg.iql,
        train=type(base_cfg.train)(
            epochs=1,
            batch_size=32,
            warmup_steps=1,
            run_dir=str(tmp_path / "run"),
        ),
        mps=base_cfg.mps,
    )
    train_critic(cfg, hub=fake_hub, device="mps", val_bootstrap_samples=0)  # type: ignore[arg-type]
    assert call_order[0] == "watermarks"
    assert "pick" in call_order
    assert call_order.index("watermarks") < call_order.index("pick")

    # Verify zero float64 in ParquetTransitionDataset batches and real MPS path when available.
    ds = ParquetTransitionDataset(sorted((tmp_path / "traj" / "1k" / "train").glob("*.pt")))
    batch = ds.sample_batch(8)
    for k, v in batch.items():
        if isinstance(v, dict):
            for sk, sv in v.items():
                if torch.is_tensor(sv):
                    assert sv.dtype != torch.float64, f"float64 in batch[{k}][{sk}]"
        elif torch.is_tensor(v):
            assert v.dtype != torch.float64, f"float64 in batch[{k}]"

    if torch.backends.mps.is_available():
        monkeypatch.undo()
        mps_cfg = CriticTrainConfig(
            data=cfg.data,
            rewards=cfg.rewards,
            normalization=cfg.normalization,
            model=cfg.model,
            iql=cfg.iql,
            train=type(cfg.train)(
                epochs=1,
                batch_size=64,
                warmup_steps=1,
                run_dir=str(tmp_path / "run_mps"),
            ),
            mps=cfg.mps,
        )
        res_mps = train_critic(
            mps_cfg,
            hub=fake_hub,  # type: ignore[arg-type]
            device="mps",
            val_bootstrap_samples=0,
        )
        assert res_mps["device"] == "mps"
        assert res_mps["metrics"]["mps_driver_mb"] >= 0.0
        loaded_mps = load_critic_checkpoint(res_mps["best_checkpoint"], device="mps")
        assert loaded_mps.critic.config.attn_dropout == 0.0
        for p in loaded_mps.critic.parameters():
            assert p.dtype == torch.float32


def test_synthetic_end_to_end_training_and_checkpoint_load(tmp_path: Path):
    fake_hub = _FakeParquetHub(tmp_path / "hub")
    base_cfg = load_critic_train_config("configs/critic.yaml")
    run_dir = tmp_path / "critic_run"
    best_out = tmp_path / "best_critic.pt"
    cfg = CriticTrainConfig(
        data=type(base_cfg.data)(
            cache_dir=str(tmp_path / "cache"),
            traj_cache_dir=str(tmp_path / "traj"),
            norm_stats_path=str(tmp_path / "norm_stats.json"),
        ),
        rewards=base_cfg.rewards,
        normalization=base_cfg.normalization,
        model=type(base_cfg.model)(hidden_dim=32, num_heads=4, num_set_layers=1, action_emb_dim=16),
        iql=base_cfg.iql,
        train=type(base_cfg.train)(
            epochs=2,
            batch_size=64,
            warmup_steps=2,
            run_dir=str(run_dir),
            keep_last=2,
        ),
        mps=base_cfg.mps,
    )

    prepared = prepare_critic_data(cfg, hub=fake_hub)  # type: ignore[arg-type]
    assert isinstance(prepared, PreparedCriticData)
    assert len(prepared.train_cache_paths) == 2
    assert len(prepared.val_cache_paths) == 2
    assert prepared.norm_stats.fit_split == "train"
    assert prepared.norm_stats_path.exists()
    assert (run_dir / "norm_stats.json").exists()

    res = train_critic(
        cfg,
        hub=fake_hub,  # type: ignore[arg-type]
        device="cpu",
        best_checkpoint_out=best_out,
        val_bootstrap_samples=10,
    )
    assert res["global_step"] > 0
    assert (run_dir / "latest.pt").exists()
    assert (run_dir / "best.pt").exists()
    assert best_out.exists()
    assert (run_dir / "metrics.jsonl").exists()
    assert len(list(run_dir.glob("step_*.pt"))) >= 1

    payload = torch.load(best_out, map_location="cpu", weights_only=False)
    for req_key in ("model", "optimizer", "norm_stats", "config", "epoch", "global_step", "best_metric"):
        assert req_key in payload, f"Missing checkpoint key {req_key}"

    loaded = load_critic_checkpoint(best_out, device="cpu")
    assert isinstance(loaded, LoadedCriticCheckpoint)
    assert isinstance(loaded.critic, SetIQLCritic)
    assert isinstance(loaded.norm_stats, NormStats)
    assert loaded.norm_stats.fit_split == "train"
    np.testing.assert_allclose(loaded.norm_stats.player_mean, prepared.norm_stats.player_mean)


def test_checkpoint_resume_and_preemption(tmp_path: Path):
    fake_hub = _FakeParquetHub(tmp_path / "hub")
    base_cfg = load_critic_train_config("configs/critic.yaml")
    prepared = prepare_critic_data(
        CriticTrainConfig(
            data=type(base_cfg.data)(
                cache_dir=str(tmp_path / "cache"),
                traj_cache_dir=str(tmp_path / "traj"),
                norm_stats_path=str(tmp_path / "norm_stats.json"),
            ),
            rewards=base_cfg.rewards,
            normalization=base_cfg.normalization,
            model=base_cfg.model,
            iql=base_cfg.iql,
            train=base_cfg.train,
            mps=base_cfg.mps,
        ),
        hub=fake_hub,  # type: ignore[arg-type]
    )

    train_ds = ParquetTransitionDataset(prepared.train_cache_paths, norm_stats=prepared.norm_stats)
    val_ds = ParquetTransitionDataset(prepared.val_cache_paths, norm_stats=prepared.norm_stats)
    from cs2rl.train.train_critic import load_split_eval_rounds

    _, val_rounds = load_split_eval_rounds(fake_hub, "val", norm_stats=prepared.norm_stats)  # type: ignore[arg-type]

    def _make_cfg(run_dir: Path, epochs: int, max_steps: int | None = None, eval_steps: int | None = None) -> CriticTrainConfig:
        return CriticTrainConfig(
            data=type(base_cfg.data)(
                cache_dir=str(tmp_path / "cache"),
                traj_cache_dir=str(tmp_path / "traj"),
                norm_stats_path=str(tmp_path / "norm_stats.json"),
            ),
            rewards=base_cfg.rewards,
            normalization=base_cfg.normalization,
            model=type(base_cfg.model)(hidden_dim=32, num_heads=4, num_set_layers=1, action_emb_dim=16),
            iql=base_cfg.iql,
            train=type(base_cfg.train)(
                seed=7,
                epochs=epochs,
                max_steps=max_steps,
                eval_every_steps=eval_steps,
                batch_size=64,
                warmup_steps=2,
                run_dir=str(run_dir),
            ),
            mps=base_cfg.mps,
        )

    # 1. Preempt mid-epoch (after step 2 via SIGINT) and resume to exact completion.
    preempt_dir = tmp_path / "run_preempt"
    cfg_preempt = _make_cfg(preempt_dir, epochs=2)

    def _trigger_sigint(step: int, _ep: int, _b: int) -> None:
        if step == 2:
            os.kill(os.getpid(), signal.SIGINT)

    res1 = train_critic_from_datasets(
        cfg_preempt,
        train_dataset=train_ds,
        val_eval_rounds=val_rounds,
        norm_stats=prepared.norm_stats,
        val_dataset=val_ds,
        device="cpu",
        val_bootstrap_samples=0,
        on_step_end=_trigger_sigint,
    )
    assert res1["preempted"] is True
    assert res1["global_step"] == 2
    assert res1["shard_cursor"] == 2

    res2 = train_critic_from_datasets(
        cfg_preempt,
        train_dataset=train_ds,
        val_eval_rounds=val_rounds,
        norm_stats=prepared.norm_stats,
        val_dataset=val_ds,
        device="cpu",
        resume=True,
        val_bootstrap_samples=0,
    )
    assert res2["preempted"] is False
    assert res2["epoch"] == 2
    assert res2["shard_cursor"] == 0
    assert res2["global_step"] > 2

    # 2. Missing explicit resume_path raises FileNotFoundError; mismatched hparams raise ValueError.
    with pytest.raises(FileNotFoundError):
        train_critic_from_datasets(
            cfg_preempt,
            train_dataset=train_ds,
            val_eval_rounds=val_rounds,
            norm_stats=prepared.norm_stats,
            device="cpu",
            resume_path=tmp_path / "does_not_exist.pt",
        )

    cfg_mismatch = CriticTrainConfig(
        data=cfg_preempt.data,
        rewards=cfg_preempt.rewards,
        normalization=cfg_preempt.normalization,
        model=cfg_preempt.model,
        iql=type(cfg_preempt.iql)(
            tau=0.80,
            gamma=cfg_preempt.iql.gamma,
            polyak_tau=cfg_preempt.iql.polyak_tau,
            advantage_beta=cfg_preempt.iql.advantage_beta,
            max_advantage_weight=cfg_preempt.iql.max_advantage_weight,
            grad_clip_norm=cfg_preempt.iql.grad_clip_norm,
        ),
        train=cfg_preempt.train,
        mps=cfg_preempt.mps,
    )
    with pytest.raises(ValueError, match="Resume hyperparameter mismatch"):
        train_critic_from_datasets(
            cfg_mismatch,
            train_dataset=train_ds,
            val_eval_rounds=val_rounds,
            norm_stats=prepared.norm_stats,
            device="cpu",
            resume=True,
        )

    cfg_nstep_mismatch = CriticTrainConfig(
        data=cfg_preempt.data,
        rewards=cfg_preempt.rewards,
        normalization=cfg_preempt.normalization,
        model=cfg_preempt.model,
        iql=type(cfg_preempt.iql)(
            tau=cfg_preempt.iql.tau,
            tau_ego=0.65,
            n_step=4,
            gamma=cfg_preempt.iql.gamma,
            polyak_tau=cfg_preempt.iql.polyak_tau,
            advantage_beta=cfg_preempt.iql.advantage_beta,
            max_advantage_weight=cfg_preempt.iql.max_advantage_weight,
            grad_clip_norm=cfg_preempt.iql.grad_clip_norm,
        ),
        train=cfg_preempt.train,
        mps=cfg_preempt.mps,
    )
    with pytest.raises(ValueError, match="iql.tau_ego.*iql.n_step"):
        train_critic_from_datasets(
            cfg_nstep_mismatch,
            train_dataset=train_ds,
            val_eval_rounds=val_rounds,
            norm_stats=prepared.norm_stats,
            device="cpu",
            resume=True,
        )

    # 3. Step-budgeted max_steps + eval_every_steps smoke check.
    step_dir = tmp_path / "run_steps"
    cfg_steps = _make_cfg(step_dir, epochs=1, max_steps=5, eval_steps=2)
    res_steps = train_critic_from_datasets(
        cfg_steps,
        train_dataset=train_ds,
        val_eval_rounds=val_rounds,
        norm_stats=prepared.norm_stats,
        device="cpu",
        val_bootstrap_samples=0,
    )
    assert res_steps["global_step"] == 5
    lines = (step_dir / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert [json.loads(line)["step"] for line in lines] == [2, 4, 5]

    # 4. Early stopping triggers when best_metric_name does not improve for early_stop_patience evals.
    es_dir = tmp_path / "run_early_stop"
    cfg_es = CriticTrainConfig(
        data=cfg_preempt.data,
        rewards=cfg_preempt.rewards,
        normalization=cfg_preempt.normalization,
        model=cfg_preempt.model,
        iql=cfg_preempt.iql,
        train=type(cfg_preempt.train)(
            seed=7,
            epochs=20,
            max_steps=10,
            eval_every_steps=1,
            early_stop_patience=2,
            batch_size=64,
            lr=0.0,
            warmup_steps=0,
            run_dir=str(es_dir),
        ),
        mps=cfg_preempt.mps,
    )
    res_es = train_critic_from_datasets(
        cfg_es,
        train_dataset=train_ds,
        val_eval_rounds=val_rounds,
        norm_stats=prepared.norm_stats,
        device="cpu",
        val_bootstrap_samples=0,
    )
    assert res_es["early_stopped"] is True
    assert res_es["global_step"] == 3  # step 1 sets best, steps 2 & 3 fail to improve -> stop!


def test_cli_help_and_smoke_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    for script in ("scripts/train_critic.py", "scripts/eval_stage1.py"):
        proc = subprocess.run(
            [sys.executable, script, "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr

    fake_hub = _FakeParquetHub(tmp_path / "hub")

    eval_cli = _load_script_module("scripts_eval_stage1_smoke", Path("scripts/eval_stage1.py"))
    train_cli = _load_script_module("scripts_train_critic_smoke", Path("scripts/train_critic.py"))

    tc_mod = sys.modules["cs2rl.train.train_critic"]
    monkeypatch.setattr(
        tc_mod,
        "CounterStrikeHub",
        lambda **_kwargs: fake_hub,
    )
    monkeypatch.setattr(eval_cli, "CounterStrikeHub", lambda **_kwargs: fake_hub)

    run_dir = tmp_path / "cli_run"
    traj_dir = tmp_path / "cli_traj"
    norm_path = tmp_path / "cli_norm.json"

    # --prepare-only smoke run
    rc_prep = train_cli.main(
        [
            "--prepare-only",
            "--run-dir",
            str(run_dir),
            "--cache-dir",
            str(tmp_path / "cli_cache"),
            "--traj-cache-dir",
            str(traj_dir),
            "--norm-stats",
            str(norm_path),
        ]
    )
    assert rc_prep == 0
    assert norm_path.exists()

    # Full CLI train smoke run
    rc_train = train_cli.main(
        [
            "--run-dir",
            str(run_dir),
            "--cache-dir",
            str(tmp_path / "cli_cache"),
            "--traj-cache-dir",
            str(traj_dir),
            "--norm-stats",
            str(norm_path),
            "--epochs",
            "1",
            "--batch-size",
            "64",
            "--hidden-dim",
            "32",
            "--num-heads",
            "4",
            "--num-set-layers",
            "1",
            "--warmup-steps",
            "2",
            "--val-bootstrap",
            "0",
            "--device",
            "cpu",
        ]
    )
    assert rc_train == 0
    best_ckpt = run_dir / "best_critic.pt"
    assert best_ckpt.exists()

    # Full CLI eval_stage1 smoke run on val
    out_dir = tmp_path / "reports"
    rc_eval = eval_cli.main(
        [
            "--split",
            "val",
            "--checkpoint",
            str(best_ckpt),
            "--baselines",
            "zero",
            "random",
            "prior",
            "persistence",
            "--out-dir",
            str(out_dir),
            "--traj-cache-dir",
            str(traj_dir),
            "--n-bootstrap",
            "10",
            "--device",
            "cpu",
            "--diagnostics",
        ]
    )
    assert rc_eval == 0
    val_json = out_dir / "val_report.json"
    val_md = out_dir / "val_report.md"
    val_diag = out_dir / "val_diagnostics_option1.json"
    assert val_json.exists() and val_md.exists() and val_diag.exists()
    diag_parsed = json.loads(val_diag.read_text(encoding="utf-8"))
    assert "gate_a_shuffled_control" in diag_parsed
    assert "gate_b_roc_auc" in diag_parsed
    assert "gate_c_mc_calibration" in diag_parsed
    parsed = json.loads(val_json.read_text(encoding="utf-8"))
    assert parsed["split"] == "val"
    assert parsed["n_matches"] == 2
    assert parsed["n_rounds"] == 4
    assert set(parsed["predictors"].keys()) == {"zero", "random", "prior", "persistence"}
    assert "buckets" in parsed["critic"]

    # Explicit --split test --allow-test-eval smoke gate
    rc_test = eval_cli.main(
        [
            "--split",
            "test",
            "--allow-test-eval",
            "--checkpoint",
            str(best_ckpt),
            "--baselines",
            "zero",
            "--out-dir",
            str(out_dir),
            "--traj-cache-dir",
            str(traj_dir),
            "--n-bootstrap",
            "5",
            "--device",
            "cpu",
        ]
    )
    assert rc_test == 0
    assert (out_dir / "test_report.json").exists()


def test_parquet_real_data_edge_cases_na_dedup_and_streaming(tmp_path: Path):
    s_pa, a_pa, e_pa, v_pa = _make_synthetic_match_tables("edge_m", winners=("CT",), ticks_per_round=24)

    # 1. Inject nullable pd.NA / None rows in actions_df and duplicate (tick, player_id) in states_pa.
    a_df = a_pa.to_pandas()
    a_df["tick"] = a_df["tick"].astype("Int64")
    a_df["player_id"] = a_df["player_id"].astype("Int64")
    a_df_with_na = pd.concat([a_df, a_df.iloc[[0]]], ignore_index=True)
    a_df_with_na.loc[len(a_df_with_na) - 1, "tick"] = pd.NA
    a_df_with_na.loc[len(a_df_with_na) - 1, "player_id"] = pd.NA
    a_df_with_na.loc[len(a_df_with_na) - 1, "delta_pitch"] = np.nan

    # Duplicate pid=0 on tick=100 in states: should deduplicate and NOT push out pid=4!
    s_df = s_pa.to_pandas()
    dup_row = s_df[(s_df["tick"] == 100) & (s_df["player_id"] == 0)].iloc[[0]].copy()
    s_df_dup = pd.concat([s_df, dup_row], ignore_index=True)

    skip_counts: dict[str, int] = {}
    mt = build_match_trajectories_from_tables(
        "edge_m",
        "de_dust2",
        pa.Table.from_pandas(s_df_dup, preserve_index=False),
        a_df_with_na,
        e_pa,
        v_pa,
        split="train",
        skip_counts=skip_counts,
    )
    assert len(mt.rounds) == 1
    assert sorted(mt.rounds[0].ct_player_ids[0].tolist()) == [0, 1, 2, 3, 4]
    assert skip_counts == {}

    # 2. If pid=4 is removed and pid=0 is duplicated (4 unique CT + 1 dup), require_10_players=True MUST skip!
    s_df_4_plus_dup = s_df_dup[~((s_df_dup["tick"] == 100) & (s_df_dup["player_id"] == 4))]
    skip_lt10: dict[str, int] = {}
    mt_skipped = build_match_trajectories_from_tables(
        "edge_m",
        "de_dust2",
        pa.Table.from_pandas(s_df_4_plus_dup, preserve_index=False),
        a_df_with_na,
        e_pa,
        split="train",
        config=TrajectoryBuildConfig(require_10_players=True),
        skip_counts=skip_lt10,
    )
    assert len(mt_skipped.rounds) == 0
    assert skip_lt10.get("lt_10_players") == 1

    # 3. Verify vectorized PyTorch button unpacking in ParquetTransitionDataset matches unpack_buttons.
    train_pt = save_match_cache(mt, tmp_path / "train_m.pt")
    ds = ParquetTransitionDataset([train_pt])
    idx = torch.arange(min(16, len(ds)), dtype=torch.int64)
    batch = ds._gather_batch(idx)
    step_ids = ds.trans_step_idx[idx]
    is_ct = ds.trans_is_ct[idx]
    slots = ds.trans_slot_idx[idx]
    bm = torch.where(is_ct, ds.ct_buttons_mask[step_ids, slots], ds.t_buttons_mask[step_ids, slots])
    expected_btns = unpack_buttons(bm.numpy().astype(np.uint16))
    np.testing.assert_allclose(batch["ego_action"]["buttons"].numpy(), expected_btns)

    # 4. Verify PriorActionPredictor streaming from .pt paths + train split enforcement.
    prior = PriorActionPredictor.from_trajectories([train_pt], require_train_split=True)
    assert prior.button_rates.shape == (12,)

    mt_val = build_match_trajectories_from_tables("edge_v", "de_dust2", s_pa, a_pa, e_pa, split="val")
    val_pt = save_match_cache(mt_val, tmp_path / "val_m.pt")
    with pytest.raises(ValueError, match="non-train split"):
        PriorActionPredictor.from_trajectories([val_pt], require_train_split=True)
