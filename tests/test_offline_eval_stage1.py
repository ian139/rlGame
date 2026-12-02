"""Unit tests for Stage 1 Parquet-only 4-slice offline eval benchmark, bootstrap stats, and MPS guardrails."""

from __future__ import annotations

import ast
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.nn as nn

from cs2rl.data.hub import CounterStrikeHub
from cs2rl.data.parquet_trajectory import (
    EvalRoundData,
    load_eval_round_data,
    load_eval_round_data_from_tables,
)
from cs2rl.data.schema import BUTTON_INDEX, BUTTON_NAMES, NUM_BUTTONS
from cs2rl.eval import (
    ActionPrediction,
    ActionPredictor,
    EvalStage1Config,
    PersistenceActionPredictor,
    PriorActionPredictor,
    RandomActionPredictor,
    VisualPolicyActionPredictor,
    ZeroActionPredictor,
    build_round_observations,
    compute_roc_auc,
    evaluate_4_slices,
    evaluate_critic,
    evaluate_critic_diagnostics,
    load_eval_stage1_config,
    round_clustered_bootstrap_auc_diff,
    round_clustered_bootstrap_mean_diff,
    write_eval_report,
)
from cs2rl.models import ActionSpace, SetIQLCritic, SetIQLCriticConfig
from cs2rl.train.device import configure_mps_watermarks


def _build_synthetic_tables_for_eval(
    *,
    ticks_range: tuple[int, int] = (100, 180),
    winner: str = "CT",
    extra_events: list[dict[str, Any]] | None = None,
    vis_overrides: dict[tuple[int, int], list[dict[str, Any]]] | None = None,
    action_overrides: dict[tuple[int, int], dict[str, Any]] | None = None,
    state_overrides: dict[tuple[int, int], dict[str, Any]] | None = None,
    dead_after: dict[int, int] | None = None,
    round_idx: int = 0,
    include_weapon_id_col: bool = True,
) -> tuple[pa.Table, pa.Table, pa.Table, pa.Table]:
    """Build synthetic 64 Hz Arrow tables for EvalRoundData construction."""
    freeze_end, r_end = ticks_range
    dead_after = dead_after or {}
    vis_overrides = vis_overrides or {}
    action_overrides = action_overrides or {}
    state_overrides = state_overrides or {}

    state_rows: list[dict[str, Any]] = []
    action_rows: list[dict[str, Any]] = []
    vis_rows: list[dict[str, Any]] = []

    for tick in range(freeze_end, r_end + 1):
        for pid in range(10):
            is_ct = pid < 5
            team_num = 3 if is_ct else 2
            alive = tick < dead_after.get(pid, 10**9)
            s_ov = state_overrides.get((tick, pid), {})
            health = int(s_ov.get("health", 100 if alive else 0))
            aw = int(s_ov.get("active_weapon_id", (16 if is_ct else 7) if alive else 0))
            is_scoped = bool(s_ov.get("is_scoped", False))
            zoom_level = int(s_ov.get("zoom_level", 1 if is_scoped else 0))

            state_rows.append(
                {
                    "tick": tick,
                    "player_id": pid,
                    "round_idx": round_idx,
                    "pitch": float(s_ov.get("pitch", 0.0)),
                    "yaw": float(s_ov.get("yaw", 0.0)),
                    "pos_x": float(100.0 + pid * 15.0),
                    "pos_y": float(-100.0 + pid * 10.0),
                    "pos_z": 64.0,
                    "vel_x": 100.0 if alive else 0.0,
                    "vel_y": 0.0,
                    "vel_z": 0.0,
                    "grounded": True,
                    "duck_amount": float(s_ov.get("duck_amount", 0.0)),
                    "active_weapon_id": aw,
                    "inventory_ids": [aw] if alive and aw > 0 else [],
                    "is_scoped": is_scoped,
                    "zoom_level": zoom_level,
                    "is_reloading": False,
                    "ammo_clip": 30 if alive else None,
                    "ammo_reserve": 90 if alive else None,
                    "player_alive": alive,
                    "health": health,
                    "armor_value": 100 if alive else 0,
                    "has_helmet": alive,
                    "has_defuser": bool(is_ct and pid == 2),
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

            a_ov = action_overrides.get((tick, pid), {})
            btn_vals = {b: bool(a_ov.get(b, False)) for b in BUTTON_NAMES}
            action_rows.append(
                {
                    "tick": tick,
                    "player_id": pid,
                    "round_idx": round_idx,
                    "delta_pitch": float(a_ov.get("delta_pitch", 0.0)),
                    "delta_yaw": float(a_ov.get("delta_yaw", 0.0)),
                    **btn_vals,
                    "weapon_select": int(a_ov.get("weapon_select", 0)),
                }
            )

            if tick % 2 == 0:
                players_vis = vis_overrides.get((tick, pid), [])
                vis_rows.append(
                    {
                        "match_id": "syn_m2",
                        "round_idx": round_idx,
                        "pov_idx": pid,
                        "frame_idx": (tick - freeze_end) // 2,
                        "tick": tick,
                        "camera_known": alive,
                        "players": players_vis if alive else None,
                    }
                )

    def _base_event(
        tick: int,
        event: str,
        *,
        player_id: int | None = None,
        attacker_id: int | None = None,
        dmg_health: float | None = None,
        weapon_id: int | None = None,
        winner_val: str | None = None,
        site: str | None = None,
        px: float | None = None,
        py: float | None = None,
        pz: float | None = None,
    ) -> dict[str, Any]:
        row: dict[str, Any] = {
            "tick": tick,
            "round_idx": round_idx,
            "event": event,
            "player_id": player_id,
            "attacker_id": attacker_id,
            "assister_id": None,
            "dmg_health": dmg_health,
            "site": site,
            "winner": winner_val,
            "reason": "ct_win" if winner_val == "CT" else ("t_win" if winner_val == "T" else None),
            "player_x": px,
            "player_y": py,
            "player_z": pz,
        }
        if include_weapon_id_col:
            row["weapon_id"] = weapon_id
        return row

    event_rows: list[dict[str, Any]] = [
        _base_event(freeze_end, "round_freeze_end"),
    ]
    if extra_events:
        for ev in extra_events:
            event_rows.append(_base_event(**ev))
    event_rows.append(_base_event(r_end, "round_end", winner_val=winner))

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


class _OracleTestPredictor:
    """Test-only oracle predictor using side-loaded ground truth from `EvalRoundData`."""

    def __init__(
        self,
        rounds: list[EvalRoundData],
        *,
        action_space: ActionSpace | None = None,
        emit_logits: bool = True,
    ) -> None:
        self.name = "oracle_test"
        self.space = action_space or ActionSpace()
        self.emit_logits = emit_logits
        self._by_key: dict[tuple[str, int], EvalRoundData] = {
            (er.match_id, er.round_idx): er for er in rounds
        }

    def predict(self, obs: dict[str, Any]) -> ActionPrediction:
        er = self._by_key[(str(obs["match_id"]), int(obs["round_idx"]))]
        k_len = len(er.ticks)
        dp = np.zeros((10, k_len), dtype=np.float32)
        dy = np.zeros((10, k_len), dtype=np.float32)
        btns = np.zeros((10, k_len, NUM_BUTTONS), dtype=np.float32)
        wc = np.zeros((10, k_len), dtype=np.int64)
        pb = np.zeros((10, k_len), dtype=np.int64)
        yb = np.zeros((10, k_len), dtype=np.int64)

        for k in range(k_len):
            for pid in range(10):
                slot = int(er.player_slot[k, pid])
                if not (0 <= slot < 5):
                    continue
                src = er.ct_actions if bool(er.player_is_ct[k, pid]) else er.t_actions
                dp[pid, k] = float(src["delta_pitch"][k, slot])
                dy[pid, k] = float(src["delta_yaw"][k, slot])
                btns[pid, k] = src["buttons"][k, slot]
                wc[pid, k] = int(src["weapon_class"][k, slot])
                pb[pid, k] = int(src["pitch_bin"][k, slot])
                yb[pid, k] = int(src["yaw_bin"][k, slot])

        p_logits = None
        y_logits = None
        if self.emit_logits:
            cfg = self.space.config
            p_logits = np.full((10, k_len, cfg.pitch_bins), -10.0, dtype=np.float32)
            y_logits = np.full((10, k_len, cfg.yaw_bins), -10.0, dtype=np.float32)
            for pid in range(10):
                for k in range(k_len):
                    p_logits[pid, k, pb[pid, k]] = 10.0
                    y_logits[pid, k, yb[pid, k]] = 10.0

        return ActionPrediction(
            delta_pitch=dp,
            delta_yaw=dy,
            button_probs=btns,
            weapon_class=wc,
            pitch_logits=p_logits,
            yaw_logits=y_logits,
        )


def test_eval_parquet_only_ast_and_no_tar_reader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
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
    for rel_path in ("src/cs2rl/eval/__init__.py", "src/cs2rl/eval/offline_action.py"):
        src_text = Path(rel_path).read_text(encoding="utf-8")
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

    from cs2rl.data.dataset import CounterStrikeReader

    def _boom(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("Must never touch .tar reader or shard downloads in Stage 1!")

    monkeypatch.setattr(CounterStrikeReader, "read_clip_window", _boom)
    monkeypatch.setattr(CounterStrikeReader, "read_round_window", _boom)
    monkeypatch.setattr(CounterStrikeHub, "find_shard_for_sample", _boom)

    states_pa, actions_pa, events_pa, vis_pa = _build_synthetic_tables_for_eval()
    pq.write_table(states_pa, tmp_path / "states.parquet")
    pq.write_table(actions_pa, tmp_path / "actions.parquet")
    pq.write_table(events_pa, tmp_path / "events.parquet")
    pq.write_table(vis_pa, tmp_path / "visibility.parquet")

    hub = CounterStrikeHub(cache_dir=tmp_path / "hub")
    monkeypatch.setattr(hub, "match_map", lambda _mid: "de_dust2")
    monkeypatch.setattr(hub, "download_table", lambda _mid, tbl: tmp_path / f"{tbl}.parquet")

    eval_rounds = load_eval_round_data(hub, "syn_m2")
    assert len(eval_rounds) == 1

    cfg = load_eval_stage1_config("configs/eval_stage1.yaml")
    action_res = evaluate_4_slices(eval_rounds, ZeroActionPredictor(), config=cfg)
    critic = SetIQLCritic(SetIQLCriticConfig(hidden_dim=64, num_heads=4, num_set_layers=1))
    critic_res = evaluate_critic(
        critic, eval_rounds, config=cfg, device="cpu", batch_size=16, n_bootstrap=10
    )
    j_path, m_path = write_eval_report(
        {"split": "val", "critic": critic_res, "predictors": {"zero": action_res}},
        tmp_path / "reports",
        prefix="val_report",
    )
    assert j_path.exists() and m_path.exists()


def test_eval_stage1_yaml_locked_definitions():
    cfg = load_eval_stage1_config("configs/eval_stage1.yaml")
    assert isinstance(cfg, EvalStage1Config)
    assert cfg.release == "1k"
    assert cfg.parquet_only is True
    assert cfg.sample_hz == 16
    assert cfg.tick_stride == 4
    assert cfg.demo_tick_rate == 64
    assert cfg.splits == {"dev": "val", "test": "test"}
    assert set(cfg.progress.buckets.keys()) == {
        "overall",
        "le_0_5",
        "le_0_25",
        "mid_0_25_to_0_5",
        "gt_0_5",
    }
    assert cfg.pre_event_boundary.action_window == "[t, t + 4)"
    assert cfg.pre_event_boundary.mode == "strict_before_end"
    assert cfg.pre_event_boundary.rule == "t + 4 <= event_tick"
    assert cfg.pre_event_boundary.tick_stride == 4
    assert cfg.pre_event_boundary.pre_event_window_ticks == 32
    assert cfg.whiff.whiff_hit_window_ticks == 8
    assert cfg.whiff.firearm_only is True
    assert cfg.whiff.exclude_hit_kill_from_whiff is True
    assert cfg.slices.objective.plant_window_ticks == 224
    assert cfg.slices.objective.plant_buttons == ("fire", "use")
    assert cfg.slices.objective.defuse_window_ticks == 320
    assert cfg.slices.objective.defuse_buttons == ("use",)
    assert cfg.bootstrap.n_bootstrap == 2000
    assert cfg.bootstrap.seed == 42
    assert cfg.bootstrap.ci_level == 0.95
    assert cfg.mps.high_watermark_ratio == 0.25
    assert cfg.mps.low_watermark_ratio == 0.15


def test_pre_event_boundary_strict_before_end_vs_leaky():
    # Ticks: 100, 104, 108, 112, 116, 120.
    # player_hurt at event_tick=110; fire=True ONLY at tick=109 (inside straddling bin [108, 112)).
    # Under strict t + 4 <= event_tick: bin [108, 112) has 108 + 4 = 112 > 110 -> EXCLUDED!
    # Only ticks 100 and 104 qualify (n_frames=2, fire_recall=0.0).
    states_pa, actions_pa, events_pa, vis_pa = _build_synthetic_tables_for_eval(
        ticks_range=(100, 124),
        extra_events=[
            {"tick": 110, "event": "player_hurt", "player_id": 5, "attacker_id": 2, "dmg_health": 35.0}
        ],
        action_overrides={(109, 2): {"fire": True}},
    )
    er_110 = load_eval_round_data_from_tables("syn", "de_dust2", states_pa, actions_pa, events_pa, vis_pa)
    cfg = load_eval_stage1_config("configs/eval_stage1.yaml")
    res_110 = evaluate_4_slices(er_110, ZeroActionPredictor(), config=cfg)
    assert res_110["slices"]["damage_kill_initiation"]["n_frames"] == 2  # ticks 100, 104 only

    # Verify with Oracle: if tick 108 were leaked, Oracle would predict fire on tick 108 and get recall=1.0.
    oracle_110 = _OracleTestPredictor(er_110)
    res_110_oracle = evaluate_4_slices(er_110, oracle_110, config=cfg)
    assert res_110_oracle["slices"]["damage_kill_initiation"]["n_frames"] == 2
    assert res_110_oracle["slices"]["damage_kill_initiation"]["fire_recall"] == 0.0

    # Now shift event_tick to 112: 108 + 4 == 112 <= 112 -> bin [108, 112) IS strictly pre-event!
    s2, a2, e2, v2 = _build_synthetic_tables_for_eval(
        ticks_range=(100, 124),
        extra_events=[
            {"tick": 112, "event": "player_hurt", "player_id": 5, "attacker_id": 2, "dmg_health": 35.0}
        ],
        action_overrides={(109, 2): {"fire": True}},
    )
    er_112 = load_eval_round_data_from_tables("syn", "de_dust2", s2, a2, e2, v2)
    res_112_oracle = evaluate_4_slices(er_112, _OracleTestPredictor(er_112), config=cfg)
    assert res_112_oracle["slices"]["damage_kill_initiation"]["n_frames"] == 3  # 100, 104, 108
    assert res_112_oracle["slices"]["damage_kill_initiation"]["fire_recall"] == 1.0

    # Also verify Critic Advantage uses exact same strict t + 4 <= event_tick boundary!
    critic = SetIQLCritic(SetIQLCriticConfig(hidden_dim=64, num_heads=4, num_set_layers=1))
    crit_110 = evaluate_critic(critic, er_110, config=cfg, device="cpu", n_bootstrap=0)
    crit_112 = evaluate_critic(critic, er_112, config=cfg, device="cpu", n_bootstrap=0)
    assert crit_110["advantage_separation"]["n_hit_kill_ticks"] == 2
    assert crit_112["advantage_separation"]["n_hit_kill_ticks"] == 3


def test_whiff_firearm_filtering_and_hit_window():
    cfg = load_eval_stage1_config("configs/eval_stage1.yaml")
    # Test 4 weapon_fire cases in ticks 100..180:
    # 1) pid=0 fires knife (42) at tick=120 -> ignored (non-firearm)
    # 2) pid=1 fires smoke (45) at tick=120 -> ignored (non-firearm)
    # 3) pid=2 fires AK (7) at tick=120, hits pid=5 at tick=128 (within +8 window) -> NOT a whiff
    # 4) pid=3 fires M4 (16) at tick=160, hits pid=6 at tick=169 (> +8 window) -> IS a whiff (and pre_hit_kill before 169!)
    # 5) pid=4 fires AWP (9) at tick=160, never hits -> pure whiff!
    extra_events = [
        {"tick": 120, "event": "weapon_fire", "player_id": 0, "weapon_id": 42},
        {"tick": 120, "event": "weapon_fire", "player_id": 1, "weapon_id": 45},
        {"tick": 120, "event": "weapon_fire", "player_id": 2, "weapon_id": 7},
        {"tick": 128, "event": "player_hurt", "player_id": 5, "attacker_id": 2, "dmg_health": 30.0},
        {"tick": 160, "event": "weapon_fire", "player_id": 3, "weapon_id": 16},
        {"tick": 169, "event": "player_hurt", "player_id": 6, "attacker_id": 3, "dmg_health": 25.0},
        {"tick": 160, "event": "weapon_fire", "player_id": 4, "weapon_id": 9},
    ]
    s, a, e, v = _build_synthetic_tables_for_eval(ticks_range=(100, 180), extra_events=extra_events)
    er = load_eval_round_data_from_tables("syn", "de_dust2", s, a, e, v)
    critic = SetIQLCritic(SetIQLCriticConfig(hidden_dim=64, num_heads=4, num_set_layers=1))
    out = evaluate_critic(critic, er, config=cfg, device="cpu", n_bootstrap=0)
    adv = out["advantage_separation"]

    # pid=2 before 128: ticks in [96, 124] -> [100..124] = 7 ticks.
    # pid=3 before 169: ticks in [137, 165] -> [140..164] = 7 ticks. Total pre_hit_kill = 14 ticks.
    assert adv["n_hit_kill_ticks"] == 14
    # pid=3 whiff at 160 overlaps pre_hit_kill at ticks [140..156] (5 ticks) -> excluded, overlap_count == 5!
    # Wait: pre_whiff for tick=160 is [128..156] = 8 ticks (128, 132, 136, 140, 144, 148, 152, 156).
    # For pid=3: 140, 144, 148, 152, 156 (5 ticks) overlap pre_hit_kill, leaving 3 ticks (128, 132, 136).
    # For pid=4: all 8 ticks [128..156] are pure pre_whiff.
    # Total pre_whiff_death = 3 + 8 = 11 ticks; overlap_count = 5!
    assert adv["overlap_count"] == 5
    assert adv["n_whiff_death_ticks"] == 11

    # Also test fallback to er.active_weapon_id when weapon_id column is omitted:
    s2, a2, e2, v2 = _build_synthetic_tables_for_eval(
        ticks_range=(100, 180),
        extra_events=[
            {"tick": 160, "event": "weapon_fire", "player_id": 0},  # active_weapon_id=507 (knife) -> ignored
            {"tick": 160, "event": "weapon_fire", "player_id": 4},  # active_weapon_id=16 (rifle) -> whiff!
        ],
        state_overrides={(t, 0): {"active_weapon_id": 507} for t in range(100, 181)},
        include_weapon_id_col=False,
    )
    er2 = load_eval_round_data_from_tables("syn", "de_dust2", s2, a2, e2, v2)
    out2 = evaluate_critic(critic, er2, config=cfg, device="cpu", n_bootstrap=0)
    assert out2["advantage_separation"]["n_whiff_death_ticks"] == 8  # pid=4 only


def test_4_slices_oracle_vs_baselines_and_objective_fire_or_use():
    # Build rich synthetic round (ticks 100..200) exercising all 4 slices:
    # - Slice 1 (active_duel): pid=2 sees enemy pid=5 to the right-down ([720, 420, 820, 520] -> cx>0.5, cy>0.5)
    #   at ticks 104, 108, 112; smoke-occluded at tick 100 (must be excluded!).
    #   pid=2 turns right-down (delta_yaw=-5.0, delta_pitch=+3.0) and fires at tick 108.
    # - Slice 2 (damage_kill_initiation): pid=2 hurts pid=5 at tick 124 (pre-window ticks 100..120),
    #   with pid=5 bbox centered slightly right-down so projected aim lands inside bbox!
    # - Slice 3 (objective):
    #   - pid=5 (T) plants bomb at tick 156 (pre-window 100..152) holding `fire=True, use=False` at 140..152
    #   - pid=2 (CT) defuses bomb at tick 188 (pre-window 100..184) holding `use=True` at 172..184
    # - Slice 4 (navigation): remaining alive non-duel/non-init/non-objective frames with WASD + duck/jump.
    vis_ov: dict[tuple[int, int], list[dict[str, Any]]] = {}
    act_ov: dict[tuple[int, int], dict[str, Any]] = {}

    # Smoke-occluded at tick 100 for pid=2
    vis_ov[(100, 2)] = [
        {
            "player_id": 5,
            "relation": "enemy",
            "bbox": [600, 340, 680, 440],
            "line_of_sight": True,
            "smoke_possible": True,
            "visible": True,
        }
    ]
    # Clear enemy visibility at ticks 104, 108, 112 for pid=2 (target right-down: cx=770/1280=0.601, cy=470/720=0.653)
    for tk in (104, 108, 112):
        vis_ov[(tk, 2)] = [
            {
                "player_id": 5,
                "relation": "enemy",
                "bbox": [720, 420, 820, 520],
                "line_of_sight": True,
                "smoke_possible": False,
                "visible": True,
            }
        ]
        act_ov[(tk, 2)] = {
            "delta_yaw": -10.0,
            "delta_pitch": 8.0,
            "fire": (tk == 108),
            "forward": True,
        }

    # For Slice 2 pre-hurt at 124 (tick 120 has enemy bbox covering projected aim of dp=+8, dy=-10):
    # dx_ndc = 0.75 * tan(10 deg) = 0.1322 -> x_pred = 0.5661 (~725 px)
    # dy_ndc = 1.3333 * tan(8 deg) = 0.1874 -> y_pred = 0.5937 (~427 px)
    vis_ov[(120, 2)] = [
        {
            "player_id": 5,
            "relation": "enemy",
            "bbox": [700, 400, 760, 460],
            "line_of_sight": True,
            "smoke_possible": False,
            "visible": True,
        }
    ]
    act_ov[(120, 2)] = {"delta_yaw": -10.0, "delta_pitch": 8.0, "fire": True}

    # Objective plant (pid=5, fire=True, use=False) & defuse (pid=2, use=True)
    for tk in range(140, 153, 4):
        act_ov[(tk, 5)] = {"fire": True, "use": False, "duck": True}
    for tk in range(172, 185, 4):
        act_ov[(tk, 2)] = {"use": True, "duck": True}

    # Navigation actions for other alive players (cover all 4 WASD and 3 modifier buttons)
    for tk in range(100, 200, 4):
        act_ov[(tk, 0)] = {
            "forward": True,
            "left": True,
            "jump": (tk % 8 == 0),
            "duck": (tk % 8 == 4),
            "delta_yaw": 2.0,
        }
        act_ov[(tk, 6)] = {"back": True, "right": True, "walk": True, "delta_pitch": -1.5}

    extra_events = [
        {"tick": 124, "event": "player_hurt", "player_id": 5, "attacker_id": 2, "dmg_health": 45.0},
        {
            "tick": 156,
            "event": "bomb_planted",
            "player_id": 5,
            "site": "BombsiteA",
            "px": 100.0,
            "py": 200.0,
            "pz": 64.0,
        },
        {"tick": 188, "event": "bomb_defused", "player_id": 2, "site": "BombsiteA"},
    ]

    s, a, e, v = _build_synthetic_tables_for_eval(
        ticks_range=(100, 200),
        extra_events=extra_events,
        vis_overrides=vis_ov,
        action_overrides=act_ov,
    )
    er = load_eval_round_data_from_tables("syn", "de_dust2", s, a, e, v)
    cfg = load_eval_stage1_config("configs/eval_stage1.yaml")

    # Verify strict causal obs contract (no GT `actions` leak and `prev_action['valid'][:, 0] == False`)
    obs0 = build_round_observations(er[0])
    assert "actions" not in obs0
    assert not obs0["prev_action"]["valid"][:, 0].any()
    assert obs0["prev_action"]["valid"][:, 1].all()

    oracle = _OracleTestPredictor(er)
    zero = ZeroActionPredictor()
    rand = RandomActionPredictor(seed=42)
    prior = PriorActionPredictor().fit_from_trajectories(er)
    persist = PersistenceActionPredictor()

    for pred in (oracle, zero, rand, prior, persist):
        assert isinstance(pred, ActionPredictor)

    res_oracle = evaluate_4_slices(er, oracle, config=cfg)
    res_zero = evaluate_4_slices(er, zero, config=cfg)
    res_rand = evaluate_4_slices(er, rand, config=cfg)
    res_prior = evaluate_4_slices(er, prior, config=cfg)
    res_persist = evaluate_4_slices(er, persist, config=cfg)

    # Slice 1 checks
    o1 = res_oracle["slices"]["active_duel"]
    assert o1["n_frames"] == 4  # ticks 104, 108, 112, 120 (smoke at 100 excluded!)
    assert o1["aim_angular_error_deg"] < 1e-5
    assert o1["target_dir_acc"] == 1.0
    assert o1["yaw_dir_acc"] == 1.0
    assert o1["fire_f1"] == 1.0
    assert o1["duel_shot_rate"] == 1.0
    assert o1["time_to_first_shot_sec"] is not None
    assert res_zero["slices"]["active_duel"]["fire_f1"] == 0.0
    assert res_zero["slices"]["active_duel"]["duel_shot_rate"] == 0.0

    # Slice 2 checks
    o2 = res_oracle["slices"]["damage_kill_initiation"]
    assert o2["n_frames"] == 6  # ticks 100..120 (t + 4 <= 124)
    assert o2["aim_on_bbox_rate"] == 1.0
    assert o2["fire_f1"] == 1.0
    assert o2["window_fire_recall"] == 1.0
    assert res_zero["slices"]["damage_kill_initiation"]["aim_on_bbox_rate"] == 0.0

    # Slice 3 checks: plant accepts `fire | use`, defuse requires `use` only!
    o3 = res_oracle["slices"]["objective"]
    assert o3["plant_f1"] == 1.0
    assert o3["defuse_f1"] == 1.0
    assert o3["objective_f1"] == 1.0

    class _FireOnlyPredictor:
        name = "fire_only"

        def predict(self, obs: dict[str, Any]) -> ActionPrediction:
            vt = obs["valid_frames"].shape
            btns = np.zeros((*vt, NUM_BUTTONS), dtype=np.float32)
            btns[..., BUTTON_INDEX["fire"]] = 1.0
            return ActionPrediction(
                delta_pitch=np.zeros(vt, dtype=np.float32),
                delta_yaw=np.zeros(vt, dtype=np.float32),
                button_probs=btns,
            )

    res_fire_only = evaluate_4_slices(er, _FireOnlyPredictor(), config=cfg)
    assert res_fire_only["slices"]["objective"]["plant_recall"] == 1.0  # fire satisfies plant (`fire | use`)
    assert res_fire_only["slices"]["objective"]["defuse_recall"] == 0.0  # fire does NOT satisfy defuse (`use`)

    # Slice 4 checks: navigation excludes slices 1-3, computes WASD/modifier F1, MAE, NLL
    o4 = res_oracle["slices"]["navigation"]
    assert o4["n_frames"] > 0
    assert o4["wasd_f1"] == 1.0
    assert o4["crouch_jump_walk_f1"] == 1.0
    assert o4["mouse_mae_deg"] < 1e-5
    assert o4["mouse_nll"] is not None and o4["mouse_nll"] < 1e-3
    assert res_zero["slices"]["navigation"]["mouse_nll"] is None
    assert res_persist["slices"]["navigation"]["mouse_nll"] is None
    assert res_rand["slices"]["navigation"]["mouse_nll"] is not None
    assert res_prior["slices"]["navigation"]["mouse_nll"] is not None
    assert o4["wasd_f1"] > res_zero["slices"]["navigation"]["wasd_f1"]
    assert o4["wasd_f1"] > res_rand["slices"]["navigation"]["wasd_f1"]
    assert o4["mouse_mae_deg"] < res_rand["slices"]["navigation"]["mouse_mae_deg"]


def test_stage2_visual_action_predictor_compatibility():
    class _ToyVisualNet(nn.Module):
        def __init__(self, space: ActionSpace) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 8, kernel_size=3, padding=1)
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            self.pitch = nn.Linear(8, space.config.pitch_bins)
            self.yaw = nn.Linear(8, space.config.yaw_bins)
            self.btn = nn.Linear(8, space.config.num_buttons)
            self.wpn = nn.Linear(8, space.config.num_weapon_classes)

        def forward(self, rgb: torch.Tensor) -> dict[str, torch.Tensor]:
            b, v, t, c, h, w = rgb.shape
            x = rgb.reshape(b * v * t, c, h, w).float() / 255.0
            feat = self.pool(torch.relu(self.conv(x))).reshape(b, v, t, 8)
            return {
                "pitch_logits": self.pitch(feat),
                "yaw_logits": self.yaw(feat),
                "button_logits": self.btn(feat),
                "weapon_logits": self.wpn(feat),
            }

    space = ActionSpace()
    vis_pred = VisualPolicyActionPredictor(_ToyVisualNet(space), action_space=space, device="cpu")
    assert isinstance(vis_pred, ActionPredictor)

    # Direct RGB-only call without "states"
    rgb_only_obs = {"rgb": np.zeros((10, 6, 3, 16, 16), dtype=np.uint8)}
    out_direct = vis_pred.predict(rgb_only_obs)
    assert out_direct.delta_pitch.shape == (10, 6)
    assert out_direct.button_probs.shape == (10, 6, NUM_BUTTONS)
    assert out_direct.pitch_logits is not None and out_direct.pitch_logits.shape == (10, 6, 65)

    # Also run cleanly inside evaluate_4_slices with obs_transform attaching synthetic rgb
    s, a, e, v = _build_synthetic_tables_for_eval(ticks_range=(100, 120))
    er = load_eval_round_data_from_tables("syn", "de_dust2", s, a, e, v)

    def _attach_rgb(_er: EvalRoundData, obs: dict[str, Any]) -> dict[str, Any]:
        k_len = len(_er.ticks)
        obs["rgb"] = np.full((10, k_len, 3, 16, 16), 128, dtype=np.uint8)
        return obs

    res = evaluate_4_slices(er, vis_pred, obs_transform=_attach_rgb)
    assert res["slices"]["navigation"]["n_frames"] > 0
    assert res["slices"]["navigation"]["mouse_nll"] is not None
    assert math.isfinite(res["slices"]["navigation"]["mouse_nll"])


def _brute_force_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_score[y_true > 0.5]
    neg = y_score[y_true <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0.0) + 0.5 * (diff == 0.0)))


def test_roc_auc_ties_single_class_and_bootstrap_parity():
    # Ties & general case parity vs pairwise brute-force reference
    y = np.array([0, 1, 0, 1, 1, 0, 1, 0], dtype=np.float64)
    s = np.array([0.1, 0.5, 0.5, 0.9, 0.2, 0.2, 0.7, 0.3], dtype=np.float64)
    assert math.isclose(compute_roc_auc(y, s), _brute_force_roc_auc(y, s), abs_tol=1e-12)

    # Constant score -> exact 0.5
    assert math.isclose(compute_roc_auc(y, np.ones_like(s)), 0.5, abs_tol=1e-12)

    # Single-class -> NaN
    assert math.isnan(compute_roc_auc(np.ones(5), np.arange(5, dtype=np.float64)))
    assert math.isnan(compute_roc_auc(np.zeros(5), np.arange(5, dtype=np.float64)))

    # Fast weighted round-clustered bootstrap parity against explicit round concatenation
    rng = np.random.default_rng(7)
    n_rounds = 12
    y_parts, sa_parts, sb_parts, rid_parts = [], [], [], []
    for r in range(n_rounds):
        k = int(rng.integers(5, 15))
        lbl = float(r % 2)
        y_parts.append(np.full(k, lbl))
        # Discrete tied scores to stress tie-handling inside weighted bootstrap
        sa_parts.append(rng.integers(0, 5, size=k).astype(np.float64) + (0.5 if lbl > 0.5 else 0.0))
        sb_parts.append(rng.integers(0, 5, size=k).astype(np.float64))
        rid_parts.append(np.full(k, r, dtype=np.int64))

    y_all = np.concatenate(y_parts)
    sa_all = np.concatenate(sa_parts)
    sb_all = np.concatenate(sb_parts)
    rid_all = np.concatenate(rid_parts)

    fast_res = round_clustered_bootstrap_auc_diff(
        y_all, sa_all, sb_all, rid_all, n_bootstrap=200, seed=42, ci_level=0.95
    )

    # Brute-force reference using identical RNG stream
    rng_bf = np.random.default_rng(42)
    bf_diffs: list[float] = []
    for _ in range(200):
        drawn = rng_bf.integers(0, n_rounds, size=n_rounds)
        yy = np.concatenate([y_parts[r] for r in drawn])
        aa = np.concatenate([sa_parts[r] for r in drawn])
        bb = np.concatenate([sb_parts[r] for r in drawn])
        auca = _brute_force_roc_auc(yy, aa)
        aucb = _brute_force_roc_auc(yy, bb)
        if math.isfinite(auca) and math.isfinite(aucb):
            bf_diffs.append(auca - aucb)
    bf_arr = np.asarray(bf_diffs, dtype=np.float64)
    assert math.isclose(fast_res["ci_low"], float(np.quantile(bf_arr, 0.025)), abs_tol=1e-12)
    assert math.isclose(fast_res["ci_high"], float(np.quantile(bf_arr, 0.975)), abs_tol=1e-12)
    assert fast_res["n_valid_bootstrap"] == len(bf_diffs)

    # n_bootstrap=0 returns point estimates cleanly
    zero_boot = round_clustered_bootstrap_auc_diff(y_all, sa_all, sb_all, rid_all, n_bootstrap=0)
    assert zero_boot["ci_low"] is None and zero_boot["n_valid_bootstrap"] == 0
    assert math.isfinite(zero_boot["auc_diff"])


def _make_predictive_rounds(
    n_rounds: int = 24,
    *,
    include_events: bool = False,
) -> list[EvalRoundData]:
    rounds: list[EvalRoundData] = []
    # Build rounds with half CT wins and half T wins, equal alive/hp so heuristic ~ 0
    # while CT health or custom signal distinguishes CT wins for a predictive critic.
    for r in range(n_rounds):
        winner = "CT" if (r % 2 == 0) else "T"
        s_ov: dict[tuple[int, int], dict[str, Any]] = {}
        # Vary CT player 0 armor/balance slightly or pitch to carry signal without changing alive/hp diff
        for tk in range(100, 141):
            s_ov[(tk, 0)] = {"pitch": 25.0 if winner == "CT" else -25.0}
        extra = (
            [
                {"tick": 116, "event": "player_hurt", "player_id": 5, "attacker_id": 2, "dmg_health": 25.0},
                {"tick": 132, "event": "weapon_fire", "player_id": 3, "weapon_id": 16},
            ]
            if include_events
            else None
        )
        s, a, e, v = _build_synthetic_tables_for_eval(
            ticks_range=(100, 140),
            winner=winner,
            extra_events=extra,
            dead_after={0: 124},  # player 0 dead after progress=0.5 (ticks >= 124) to test dead masking!
            state_overrides=s_ov,
            round_idx=r,
        )
        ers = load_eval_round_data_from_tables(f"m_{r}", "de_dust2", s, a, e, v)
        rounds.extend(ers)
    return rounds


def test_evaluate_critic_exact_tick_heuristic_alive_mask_and_ci():
    rounds = _make_predictive_rounds(20)
    cfg = load_eval_stage1_config("configs/eval_stage1.yaml")

    # 1. Verify alive-slot masking parity: corrupting dead slots in ct_features_norm must NOT change V_ct!
    critic = SetIQLCritic(SetIQLCriticConfig(hidden_dim=64, num_heads=4, num_set_layers=1))
    res_clean = evaluate_critic(critic, rounds[:4], config=cfg, device="cpu", n_bootstrap=0)

    rounds_corrupt: list[EvalRoundData] = []
    for er in rounds[:4]:
        ct_bad = er.ct_features_norm.copy()
        dead_slots = er.ct_mask & (~er.ct_alive)
        ct_bad[dead_slots] = 999.0  # poison dead player slot
        rounds_corrupt.append(
            EvalRoundData(**{**er.__dict__, "ct_features_norm": ct_bad})
        )
    res_corrupt = evaluate_critic(critic, rounds_corrupt, config=cfg, device="cpu", n_bootstrap=0)
    assert math.isclose(
        res_clean["buckets"]["overall"]["auc_critic"],
        res_corrupt["buckets"]["overall"]["auc_critic"],
        abs_tol=1e-6,
    )

    # 2. Construct a deterministic SetIQLCritic whose V_ct predicts `ct_win` better than heuristic_score!
    class _PredictiveVNet(nn.Module):
        def forward(
            self,
            own_team: torch.Tensor,
            own_mask: torch.Tensor,
            opp_team: torch.Tensor,
            opp_mask: torch.Tensor,
            global_state: torch.Tensor,
        ) -> torch.Tensor:
            # Read sin_pitch (feature 0) of alive CT slot 0 (which is sin(+25 deg) for CT win, sin(-25 deg) for T win)
            # Note: at progress > 0.5, player 0 dies, so use slot 1 + slot 0 on early ticks!
            # Actually let's check: in _make_predictive_rounds, player 0 is alive on progress < 0.5 (ticks 100..116)!
            return own_team[:, 0, 0] * own_mask[:, 0].float()

    pred_critic = SetIQLCritic(SetIQLCriticConfig(hidden_dim=64, num_heads=4, num_set_layers=1))
    pred_critic.v_net = _PredictiveVNet()  # type: ignore[assignment]

    res = evaluate_critic(pred_critic, rounds, config=cfg, device="cpu", n_bootstrap=400, seed=42)
    assert set(res["buckets"].keys()) == {"overall", "le_0_5", "le_0_25", "mid_0_25_to_0_5", "gt_0_5"}
    le05 = res["buckets"]["le_0_5"]
    assert le05["auc_critic"] == 1.0
    assert le05["auc_heuristic"] == 0.5
    assert le05["auc_diff"] == 0.5
    assert le05["ci_low"] > 0.0 and le05["ci_excludes_zero"] is True
    assert res["val_auc_le_0_5"] == 1.0


def test_evaluate_critic_advantage_separation_and_p_value():
    cfg = load_eval_stage1_config("configs/eval_stage1.yaml")
    rounds: list[EvalRoundData] = []
    for r in range(20):
        act_ov: dict[tuple[int, int], dict[str, Any]] = {}
        # On pre-hit/kill ticks (pid=2 before tick 124 -> ticks 100..120), fire=True
        for tk in range(100, 121, 4):
            act_ov[(tk, 2)] = {"fire": True}
        # On pre-whiff ticks (pid=3 fires at tick 160 -> pre-whiff ticks 128..156), fire=False
        extra_events = [
            {"tick": 124, "event": "player_hurt", "player_id": 5, "attacker_id": 2, "dmg_health": 35.0},
            {"tick": 160, "event": "weapon_fire", "player_id": 3, "weapon_id": 16},
        ]
        s, a, e, v = _build_synthetic_tables_for_eval(
            ticks_range=(100, 168),
            winner="CT",
            extra_events=extra_events,
            action_overrides=act_ov,
            round_idx=r,
        )
        rounds.extend(load_eval_round_data_from_tables(f"adv_{r}", "de_dust2", s, a, e, v))

    # 1. Constant-zero critic must give p_value == 1.0
    class _ZeroAdvCritic(SetIQLCritic):
        def advantage(self, *args: Any, **kwargs: Any) -> torch.Tensor:
            own_team = args[0]
            return torch.zeros(own_team.shape[0], dtype=torch.float32, device=own_team.device)

    zero_c = _ZeroAdvCritic(SetIQLCriticConfig(hidden_dim=64, num_heads=4, num_set_layers=1))
    res_zero = evaluate_critic(zero_c, rounds, config=cfg, device="cpu", n_bootstrap=200)
    assert res_zero["advantage_separation"]["mean_diff"] == 0.0
    assert res_zero["advantage_separation"]["p_value"] == 1.0
    assert res_zero["advantage_separation"]["p_lt_0_01"] is False

    # 2. Separated critic sensitive to ego_slot_idx / ego_action:
    #    fire button (index 7) gives +1.0, slot 3 gives -0.5 -> positive pre_hit_kill vs negative pre_whiff!
    class _SeparatedAdvCritic(SetIQLCritic):
        def advantage(self, *args: Any, **kwargs: Any) -> torch.Tensor:
            ego_slot_idx = args[5]
            ego_action = args[6]
            fire = ego_action["buttons"][:, BUTTON_INDEX["fire"]]
            slot_bias = torch.where(ego_slot_idx == 2, 0.5, -0.5)
            return fire + slot_bias

    sep_c = _SeparatedAdvCritic(SetIQLCriticConfig(hidden_dim=64, num_heads=4, num_set_layers=1))
    res_sep = evaluate_critic(sep_c, rounds, config=cfg, device="cpu", n_bootstrap=400)
    adv_s = res_sep["advantage_separation"]
    assert adv_s["mean_hit_kill"] > adv_s["mean_whiff_death"]
    assert adv_s["mean_diff"] > 1.5
    assert adv_s["p_value"] < 0.01
    assert adv_s["p_lt_0_01"] is True

    # 3. Verify ego_slot_idx sensitivity on real SetIQLCritic
    real_c = SetIQLCritic(SetIQLCriticConfig(hidden_dim=64, num_heads=4, num_set_layers=1))
    real_c.eval()
    er0 = rounds[0]
    with torch.no_grad():
        own_t = torch.from_numpy(er0.ct_features_norm[:1])
        own_m = torch.from_numpy((er0.ct_mask & er0.ct_alive)[:1])
        opp_t = torch.from_numpy(er0.t_features_norm[:1])
        opp_m = torch.from_numpy((er0.t_mask & er0.t_alive)[:1])
        glob_t = torch.from_numpy(er0.global_ct_norm[:1])
        act = {
            "pitch_bin": torch.from_numpy(er0.ct_actions["pitch_bin"][:1, 0]),
            "yaw_bin": torch.from_numpy(er0.ct_actions["yaw_bin"][:1, 0]),
            "buttons": torch.from_numpy(er0.ct_actions["buttons"][:1, 0]),
            "weapon_class": torch.from_numpy(er0.ct_actions["weapon_class"][:1, 0]),
        }
        a_slot0 = real_c.advantage(own_t, own_m, opp_t, opp_m, glob_t, torch.tensor([0]), act)
        a_slot2 = real_c.advantage(own_t, own_m, opp_t, opp_m, glob_t, torch.tensor([2]), act)
        assert not torch.allclose(a_slot0, a_slot2)

    # 4. Graceful NaN when one advantage group is empty
    no_ev_s, no_ev_a, no_ev_e, no_ev_v = _build_synthetic_tables_for_eval(ticks_range=(100, 120))
    no_ev_er = load_eval_round_data_from_tables("empty_adv", "de_dust2", no_ev_s, no_ev_a, no_ev_e, no_ev_v)
    res_empty = evaluate_critic(real_c, no_ev_er, config=cfg, device="cpu", n_bootstrap=50)
    assert math.isnan(res_empty["advantage_separation"]["mean_diff"])
    assert math.isnan(res_empty["advantage_separation"]["p_value"])

    # 5. Also test standalone round_clustered_bootstrap_mean_diff edge cases
    empty_bs = round_clustered_bootstrap_mean_diff([], [], [1.0], [0])
    assert math.isnan(empty_bs["mean_diff"]) and math.isnan(empty_bs["p_value"])


def test_write_eval_report_strict_json_and_markdown(tmp_path: Path):
    payload = {
        "split": "val",
        "n_rounds": np.int64(3),
        "val_auc_le_0_5": np.float32(0.75),
        "nan_metric": float("nan"),
        "inf_metric": float("inf"),
        "arr": np.array([1.0, float("nan"), 2.5], dtype=np.float32),
        "critic": {
            "val_auc_le_0_5": 0.75,
            "device": "cpu",
            "memory_mb": {"driver_mb": 0.0, "allocated_mb": 0.0},
            "buckets": {
                "overall": {
                    "n_ticks": 100,
                    "n_rounds": 3,
                    "auc_critic": 0.75,
                    "auc_heuristic": 0.60,
                    "auc_diff": 0.15,
                    "ci_low": 0.05,
                    "ci_high": 0.25,
                    "ci_excludes_zero": True,
                }
            },
            "advantage_separation": {
                "mean_hit_kill": 0.3,
                "mean_whiff_death": -0.1,
                "mean_diff": 0.4,
                "ci_low": 0.2,
                "ci_high": 0.6,
                "p_value": 0.0005,
                "p_lt_0_01": True,
                "n_hit_kill_ticks": 20,
                "n_whiff_death_ticks": 25,
                "overlap_count": 1,
            },
        },
        "predictors": {
            "zero": {
                "slices": {
                    "active_duel": {"n_frames": 10, "aim_angular_error_deg": 2.0, "target_dir_acc": 0.5, "fire_f1": 0.0, "time_to_first_shot_sec": None, "duel_shot_rate": 0.0},
                    "damage_kill_initiation": {"n_frames": 5, "aim_on_bbox_rate": 0.0, "fire_f1": 0.0, "fire_recall": 0.0, "window_fire_recall": 0.0},
                    "objective": {"n_frames": 8, "objective_f1": 0.0, "plant_f1": 0.0, "defuse_f1": 0.0},
                    "navigation": {"n_frames": 50, "wasd_f1": 0.0, "crouch_jump_walk_f1": 0.0, "mouse_mae_deg": 1.0, "mouse_nll": None},
                }
            }
        },
    }
    json_path, md_path = write_eval_report(payload, tmp_path, prefix="val_report")
    assert json_path == tmp_path / "val_report.json"
    assert md_path == tmp_path / "val_report.md"

    def _reject_nan_const(token: str) -> None:
        raise ValueError(f"Non-RFC8259 JSON constant encountered: {token}")

    parsed = json.loads(json_path.read_text(encoding="utf-8"), parse_constant=_reject_nan_const)
    assert parsed["nan_metric"] is None
    assert parsed["inf_metric"] is None
    assert parsed["arr"] == [1.0, None, 2.5]
    assert parsed["val_auc_le_0_5"] == 0.75

    md_text = md_path.read_text(encoding="utf-8")
    assert "Stage 1 Offline Evaluation Report" in md_text
    assert "Critic vs. Heuristic ROC-AUC" in md_text
    assert "4-Slice Offline Action Benchmarks" in md_text


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple Silicon MPS not available")
def test_eval_mps_end_to_end_guardrails():
    high, low = configure_mps_watermarks(0.25, 0.15)
    assert float(high) == 0.25
    assert float(low) == 0.15

    rounds = _make_predictive_rounds(6, include_events=True)
    cfg = load_eval_stage1_config("configs/eval_stage1.yaml")
    # Pass attn_dropout=0.2 to confirm sdpa_dropout forces 0.0 on MPS without NotImplementedError
    critic = SetIQLCritic(
        SetIQLCriticConfig(hidden_dim=64, num_heads=4, num_set_layers=2, attn_dropout=0.2)
    )
    for p in critic.parameters():
        assert p.dtype != torch.float64

    res = evaluate_critic(
        critic,
        rounds,
        config=cfg,
        device="mps",
        batch_size=32,
        n_bootstrap=50,
    )
    assert res["device"] == "mps"
    assert res["memory_mb"]["driver_mb"] > 0.0
    assert math.isfinite(res["buckets"]["overall"]["auc_critic"])
    assert math.isfinite(res["advantage_separation"]["mean_diff"])

    # Also verify VisualPolicyActionPredictor runs cleanly on MPS with zero float64
    class _MpsVisualNet(nn.Module):
        def __init__(self, space: ActionSpace) -> None:
            super().__init__()
            self.net = nn.Linear(3, 16)
            self.p = nn.Linear(16, space.config.pitch_bins)
            self.y = nn.Linear(16, space.config.yaw_bins)
            self.b = nn.Linear(16, space.config.num_buttons)

        def forward(self, rgb: torch.Tensor) -> dict[str, torch.Tensor]:
            assert rgb.device.type == "mps"
            assert rgb.dtype != torch.float64
            x = rgb.float().mean(dim=(-2, -1)) / 255.0
            h = torch.relu(self.net(x))
            return {"pitch_logits": self.p(h), "yaw_logits": self.y(h), "button_logits": self.b(h)}

    space = ActionSpace()
    vis = VisualPolicyActionPredictor(_MpsVisualNet(space), action_space=space, device="mps")
    out = vis.predict({"rgb": np.zeros((10, 4, 3, 8, 8), dtype=np.uint8)})
    assert out.delta_pitch.shape == (10, 4)
    assert np.isfinite(out.delta_pitch).all()

    out_f64 = vis.predict({"rgb": torch.zeros((10, 4, 3, 8, 8), dtype=torch.float64)})
    assert out_f64.delta_pitch.shape == (10, 4)
    assert out_f64.delta_pitch.dtype == np.float32
    assert np.isfinite(out_f64.delta_pitch).all()


def test_visual_policy_accepts_float64_rgb_tensor():
    class _Float64SafeVisualNet(nn.Module):
        def __init__(self, space: ActionSpace) -> None:
            super().__init__()
            self.net = nn.Linear(3, 8)
            self.p = nn.Linear(8, space.config.pitch_bins)
            self.y = nn.Linear(8, space.config.yaw_bins)
            self.b = nn.Linear(8, space.config.num_buttons)

        def forward(self, rgb: torch.Tensor) -> dict[str, torch.Tensor]:
            assert rgb.dtype != torch.float64
            h = torch.relu(self.net(rgb.float().mean(dim=(-2, -1))))
            return {"pitch_logits": self.p(h), "yaw_logits": self.y(h), "button_logits": self.b(h)}

    space = ActionSpace()
    for dev_name in (["cpu", "mps"] if torch.backends.mps.is_available() else ["cpu"]):
        vis = VisualPolicyActionPredictor(
            _Float64SafeVisualNet(space), action_space=space, device=dev_name
        )
        out = vis.predict({"rgb": torch.zeros((10, 4, 3, 8, 8), dtype=torch.float64)})
        assert out.delta_pitch.shape == (10, 4)
        assert out.delta_pitch.dtype == np.float32
        assert np.isfinite(out.delta_pitch).all()


def test_compute_roc_auc_rejects_non_finite_y_true():
    with pytest.raises(ValueError, match="y_true"):
        compute_roc_auc(np.array([1.0, 0.0, float("nan")]), np.array([0.9, 0.1, 0.5]))

    with pytest.raises(ValueError, match="y_true"):
        compute_roc_auc(np.array([1.0, float("inf"), 0.0]), np.array([0.9, 0.5, 0.1]))

    with pytest.raises(ValueError, match="y_score"):
        compute_roc_auc(np.array([1.0, 0.0, 1.0]), np.array([0.9, 0.1, float("nan")]))

    with pytest.raises(ValueError, match="y_true"):
        round_clustered_bootstrap_auc_diff(
            np.array([1.0, 0.0, float("nan"), 1.0]),
            np.array([0.9, 0.1, 0.5, 0.8]),
            np.array([0.8, 0.2, 0.5, 0.7]),
            np.array([0, 0, 1, 1]),
            n_bootstrap=10,
        )


def test_slice1_excludes_camera_known_false():
    s, a, e, v = _build_synthetic_tables_for_eval(ticks_range=(100, 120))
    er0 = load_eval_round_data_from_tables("cam", "de_dust2", s, a, e, v)[0]
    cfg = load_eval_stage1_config("configs/eval_stage1.yaml")

    # Hand-construct EvalRoundData with enemy_visible=True everywhere but camera_known=False
    vis_all = np.ones_like(er0.enemy_visible, dtype=bool)
    cam_none = np.zeros_like(er0.camera_known, dtype=bool)
    er_no_cam = replace(er0, enemy_visible=vis_all, camera_known=cam_none)
    res_none = evaluate_4_slices([er_no_cam], ZeroActionPredictor(), config=cfg)
    assert res_none["slices"]["active_duel"]["n_frames"] == 0

    # Enable camera_known for only 2 (k, pid) pairs
    cam_partial = np.zeros_like(er0.camera_known, dtype=bool)
    cam_partial[1, 2] = True
    cam_partial[3, 5] = True
    er_partial = replace(er0, enemy_visible=vis_all, camera_known=cam_partial)
    res_partial = evaluate_4_slices([er_partial], ZeroActionPredictor(), config=cfg)
    assert res_partial["slices"]["active_duel"]["n_frames"] == 2


def test_out_of_round_events_do_not_leak():
    s, a, e, v = _build_synthetic_tables_for_eval(ticks_range=(100, 140))
    er0 = load_eval_round_data_from_tables("oor", "de_dust2", s, a, e, v)[0]
    cfg = load_eval_stage1_config("configs/eval_stage1.yaml")

    out_of_round_events = pd.DataFrame(
        [
            {"tick": 92, "round_idx": 0, "event": "weapon_fire", "player_id": 3, "attacker_id": None, "dmg_health": None, "weapon_id": 16},
            {"tick": 148, "round_idx": 0, "event": "weapon_fire", "player_id": 3, "attacker_id": None, "dmg_health": None, "weapon_id": 16},
            {"tick": 92, "round_idx": 0, "event": "player_death", "player_id": 4, "attacker_id": 5, "dmg_health": None, "weapon_id": 7},
            {"tick": 148, "round_idx": 0, "event": "player_death", "player_id": 4, "attacker_id": 5, "dmg_health": None, "weapon_id": 7},
            {"tick": 148, "round_idx": 0, "event": "player_hurt", "player_id": 5, "attacker_id": 2, "dmg_health": 35.0, "weapon_id": 16},
            {"tick": 148, "round_idx": 0, "event": "bomb_planted", "player_id": 5, "attacker_id": None, "dmg_health": None, "weapon_id": None},
            {"tick": 148, "round_idx": 0, "event": "bomb_defused", "player_id": 2, "attacker_id": None, "dmg_health": None, "weapon_id": None},
        ]
    )
    er_oor = replace(er0, events_df=out_of_round_events)

    critic = SetIQLCritic(SetIQLCriticConfig(hidden_dim=64, num_heads=4, num_set_layers=1))
    crit_res = evaluate_critic(critic, [er_oor], config=cfg, device="cpu", n_bootstrap=0)
    assert crit_res["advantage_separation"]["n_hit_kill_ticks"] == 0
    assert crit_res["advantage_separation"]["n_whiff_death_ticks"] == 0

    act_res = evaluate_4_slices([er_oor], ZeroActionPredictor(), config=cfg)
    assert act_res["slices"]["damage_kill_initiation"]["n_frames"] == 0
    assert act_res["slices"]["objective"]["n_frames"] == 0


def test_evaluate_critic_respects_mask_dead_players_flag():
    rounds = _make_predictive_rounds(2, include_events=True)
    cfg_true = load_eval_stage1_config("configs/eval_stage1.yaml")
    cfg_false = replace(
        cfg_true,
        critic_eval=replace(cfg_true.critic_eval, mask_dead_players=False),
    )

    class _MaskRecorderCritic(SetIQLCritic):
        def __init__(self, cfg: SetIQLCriticConfig) -> None:
            super().__init__(cfg)
            self.value_own_counts: list[int] = []
            self.adv_own_counts: list[int] = []

        def value(
            self,
            own_team: torch.Tensor,
            own_mask: torch.Tensor,
            opp_team: torch.Tensor,
            opp_mask: torch.Tensor,
            global_state: torch.Tensor,
        ) -> torch.Tensor:
            self.value_own_counts.extend(own_mask.long().sum(dim=-1).tolist())
            return super().value(own_team, own_mask, opp_team, opp_mask, global_state)

        def advantage(
            self,
            own_team: torch.Tensor,
            own_mask: torch.Tensor,
            opp_team: torch.Tensor,
            opp_mask: torch.Tensor,
            global_state: torch.Tensor,
            ego_slot_idx_or_feat: torch.Tensor,
            ego_action: dict[str, torch.Tensor],
            *,
            use_target: bool = True,
        ) -> torch.Tensor:
            self.adv_own_counts.extend(own_mask.long().sum(dim=-1).tolist())
            return super().advantage(
                own_team,
                own_mask,
                opp_team,
                opp_mask,
                global_state,
                ego_slot_idx_or_feat,
                ego_action,
                use_target=use_target,
            )

    # In _make_predictive_rounds, CT player 0 dies at tick >= 124 (last 5 ticks of each round).
    spy_true = _MaskRecorderCritic(SetIQLCriticConfig(hidden_dim=64, num_heads=4, num_set_layers=1))
    evaluate_critic(spy_true, rounds, config=cfg_true, device="cpu", n_bootstrap=0)
    assert 4 in spy_true.value_own_counts
    assert 4 in spy_true.adv_own_counts

    spy_false = _MaskRecorderCritic(SetIQLCriticConfig(hidden_dim=64, num_heads=4, num_set_layers=1))
    evaluate_critic(spy_false, rounds, config=cfg_false, device="cpu", n_bootstrap=0)
    assert all(c == 5 for c in spy_false.value_own_counts)
    assert all(c == 5 for c in spy_false.adv_own_counts)


def test_evaluate_critic_calibration_and_diagnostics_gates():
    cfg = load_eval_stage1_config("configs/eval_stage1.yaml")
    rounds: list[EvalRoundData] = []
    for r in range(24):
        winner = "CT" if (r % 2 == 0) else "T"
        s_ov: dict[tuple[int, int], dict[str, Any]] = {}
        for tk in range(100, 169):
            s_ov[(tk, 0)] = {"pitch": 25.0 if winner == "CT" else -25.0}
        act_ov: dict[tuple[int, int], dict[str, Any]] = {}
        for tk in range(100, 121, 4):
            act_ov[(tk, 2)] = {"fire": True, "forward": (tk % 8 == 0)}
        for tk in range(128, 157, 4):
            act_ov[(tk, 3)] = {"forward": (tk % 8 == 0)}
        extra_events = [
            {"tick": 124, "event": "player_hurt", "player_id": 5, "attacker_id": 2, "dmg_health": 35.0},
            {"tick": 160, "event": "weapon_fire", "player_id": 3, "weapon_id": 16},
        ]
        s, a, e, v = _build_synthetic_tables_for_eval(
            ticks_range=(100, 168),
            winner=winner,
            extra_events=extra_events,
            state_overrides=s_ov,
            action_overrides=act_ov,
            round_idx=r,
        )
        rounds.extend(load_eval_round_data_from_tables(f"diag_{r}", "de_dust2", s, a, e, v))

    class _GateTestCritic(SetIQLCritic):
        def __init__(self, ccfg: SetIQLCriticConfig) -> None:
            super().__init__(ccfg)
            class _DualVNet(nn.Module):
                def forward_all(
                    self,
                    own_team: torch.Tensor,
                    own_mask: torch.Tensor,
                    opp_team: torch.Tensor,
                    opp_mask: torch.Tensor,
                    global_state: torch.Tensor,
                ) -> tuple[torch.Tensor, torch.Tensor]:
                    sig = own_team[:, 0, 0] * own_mask[:, 0].float() * 4.0
                    return sig, sig

                def forward(
                    self,
                    own_team: torch.Tensor,
                    own_mask: torch.Tensor,
                    opp_team: torch.Tensor,
                    opp_mask: torch.Tensor,
                    global_state: torch.Tensor,
                ) -> torch.Tensor:
                    v_l, _ = self.forward_all(own_team, own_mask, opp_team, opp_mask, global_state)
                    return v_l

            self.v_net = _DualVNet()  # type: ignore[assignment]

        def advantage(
            self,
            own_team: torch.Tensor,
            own_mask: torch.Tensor,
            opp_team: torch.Tensor,
            opp_mask: torch.Tensor,
            global_state: torch.Tensor,
            ego_slot_idx_or_feat: torch.Tensor,
            ego_action: dict[str, torch.Tensor],
            *,
            use_target: bool = True,
        ) -> torch.Tensor:
            fire = ego_action["buttons"][:, BUTTON_INDEX["fire"]]
            fwd = ego_action["buttons"][:, BUTTON_INDEX["forward"]]
            return 2.0 * fire + 0.1 * fwd - 0.5

    critic = _GateTestCritic(SetIQLCriticConfig(hidden_dim=64, num_heads=4, num_set_layers=1))
    diag = evaluate_critic_diagnostics(
        critic, rounds, config=cfg, device="cpu", n_bootstrap=200, seed=42, gamma=0.995, n_step=8
    )

    assert "calibration" in diag["critic_eval"]
    cal = diag["critic_eval"]["calibration"]
    assert 0.0 <= cal["v_prob_mean"] <= 1.0
    assert cal["brier_score"] >= 0.0
    assert cal["ece_10bin"] >= 0.0
    assert math.isfinite(cal["v_team_ret_mean"]) and math.isfinite(cal["g_team_mean"])

    ga = diag["gate_a_shuffled_control"]
    assert ga["real_actions"]["cohens_d"] > ga["shuffled_actions"]["cohens_d"]
    assert ga["real_actions"]["mean_diff"] > ga["shuffled_actions"]["mean_diff"]
    assert ga["real_exceeds_shuffled"] is True
    assert ga["passed"] is True

    gb = diag["gate_b_roc_auc"]
    assert set(gb["buckets"].keys()) == {"overall", "le_0_5", "le_0_25", "mid_0_25_to_0_5", "gt_0_5"}
    assert gb["le_0_5_ci_excludes_zero"] is True
    assert gb["passed"] is True

    gc = diag["gate_c_mc_calibration"]
    assert gc["v_ego"]["overall"]["n_ego_rows"] > 0
    assert math.isfinite(gc["v_ego"]["overall"]["g_ego_mc_mean"])
    assert math.isfinite(gc["v_ego"]["overall"]["g_ego_n_mean"])


def test_counterstrike_hub_revision_forwarding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import cs2rl.data.hub as hub_mod

    recorded_calls: list[dict[str, Any]] = []

    def _fake_hf_hub_download(**kwargs: Any) -> str:
        recorded_calls.append(dict(kwargs))
        out = Path(kwargs["local_dir"]) / kwargs["filename"]
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"stub")
        return str(out)

    monkeypatch.setattr(hub_mod, "hf_hub_download", _fake_hf_hub_download)

    pinned_sha = "4a431fb0123d1c8deb11059cca56d5cdc326232f"
    hub = CounterStrikeHub(cache_dir=tmp_path / "hub", revision=pinned_sha)
    monkeypatch.setattr(hub, "match_map", lambda _mid: "de_dust2")

    p1 = hub.download_table("m_test_0", "states")
    assert p1.exists()
    assert recorded_calls[-1]["revision"] == pinned_sha
    assert recorded_calls[-1]["filename"] == "labels/map=de_dust2/match=m_test_0/states.parquet"

    override_sha = "1111111111111111111111111111111111111111"
    p2 = hub.download_table("m_test_0", "visibility", revision=override_sha)
    assert p2.exists()
    assert recorded_calls[-1]["revision"] == override_sha
    assert recorded_calls[-1]["filename"] == "annotations/map=de_dust2/match=m_test_0/visibility.parquet"

    hub_default = CounterStrikeHub(cache_dir=tmp_path / "hub_default")
    hub_default.download("metadata/matches.parquet")
    assert recorded_calls[-1]["revision"] is None


def test_write_eval_report_renders_revision_gates_and_reference_notes(tmp_path: Path):
    pinned_sha = "4a431fb0123d1c8deb11059cca56d5cdc326232f"
    payload = {
        "split": "test",
        "hf_revision": pinned_sha,
        "n_matches": 42,
        "n_rounds": 701,
        "critic": {
            "val_auc_le_0_5": 0.71,
            "device": "cpu",
            "memory_mb": {"driver_mb": 12.5, "allocated_mb": 4.25},
            "buckets": {
                "overall": {
                    "n_ticks": 1000,
                    "n_rounds": 10,
                    "auc_critic": 0.83,
                    "auc_heuristic": 0.81,
                    "auc_diff": 0.02,
                    "ci_low": -0.01,
                    "ci_high": 0.05,
                    "ci_excludes_zero": False,
                },
                "le_0_5": {
                    "n_ticks": 500,
                    "n_rounds": 10,
                    "auc_critic": 0.71,
                    "auc_heuristic": 0.65,
                    "auc_diff": 0.06,
                    "ci_low": 0.02,
                    "ci_high": 0.10,
                    "ci_excludes_zero": True,
                },
            },
        },
        "diagnostics": {
            "gate_a_shuffled_control": {
                "real_actions": {
                    "mean_hit_kill": 0.0182,
                    "mean_whiff_death": 0.0076,
                    "mean_diff": 0.0106,
                    "cohens_d": 0.1335,
                    "ci_low": 0.0092,
                    "ci_high": 0.0120,
                    "p_value": 0.0005,
                },
                "shuffled_actions": {
                    "mean_hit_kill": 0.0107,
                    "mean_whiff_death": 0.0044,
                    "mean_diff": 0.0063,
                    "cohens_d": 0.0788,
                    "ci_low": 0.0051,
                    "ci_high": 0.0073,
                    "p_value": 0.0005,
                },
                "real_exceeds_shuffled": True,
                "passed": True,
            },
            "gate_c_mc_calibration": {
                "gamma": 0.995,
                "n_step": 8,
                "v_team": {
                    "overall": {
                        "v_prob_mean": 0.5121,
                        "ct_win_mean": 0.5000,
                        "v_prob_bias": 0.0121,
                        "brier_score": 0.1647,
                        "log_loss": 0.4876,
                        "ece_10bin": 0.0332,
                        "v_team_ret_mean": 0.0819,
                        "g_team_mean": 0.0707,
                        "v_team_ret_bias": 0.0112,
                        "corr_v_ret_g_team": 0.6177,
                    },
                    "le_0_5": {
                        "v_prob_mean": 0.5150,
                        "ct_win_mean": 0.4904,
                        "v_prob_bias": 0.0246,
                        "brier_score": 0.2100,
                        "log_loss": 0.6000,
                        "ece_10bin": 0.0442,
                        "v_team_ret_mean": 0.0900,
                        "g_team_mean": 0.0641,
                        "v_team_ret_bias": 0.0259,
                        "corr_v_ret_g_team": 0.2743,
                    },
                },
                "v_ego": {
                    "overall": {
                        "n_ego_rows": 1000,
                        "v_ego_mean": 0.1024,
                        "g_ego_mc_mean": 0.1552,
                        "v_ego_minus_g_ego_mc": -0.0528,
                        "corr_v_ego_g_ego_mc": 0.4127,
                        "g_ego_n_mean": 0.0500,
                    },
                    "le_0_5": {
                        "n_ego_rows": 500,
                        "v_ego_mean": 0.0395,
                        "g_ego_mc_mean": 0.0738,
                        "v_ego_minus_g_ego_mc": -0.0343,
                        "corr_v_ego_g_ego_mc": 0.1863,
                        "g_ego_n_mean": 0.0200,
                    },
                },
                "passed": True,
            },
        },
        "reference_notes": {
            "pre_stage1_recon_dust2_heuristic": {"overall": 0.8308, "late": 0.9340},
            "1k_val_heuristic": {"overall": 0.8214, "late_gt_0_5": 0.9255, "le_0_5": 0.6609},
            "1k_test_measured_heuristic": {"overall": 0.8100, "le_0_5": 0.6500},
        },
    }

    j_path, m_path = write_eval_report(payload, tmp_path, prefix="test_report")
    parsed = json.loads(j_path.read_text(encoding="utf-8"))
    assert parsed["hf_revision"] == pinned_sha
    assert parsed["diagnostics"]["gate_a_shuffled_control"]["real_exceeds_shuffled"] is True
    assert parsed["diagnostics"]["gate_c_mc_calibration"]["v_ego"]["overall"]["v_ego_mean"] == 0.1024
    assert parsed["reference_notes"]["pre_stage1_recon_dust2_heuristic"]["overall"] == 0.8308

    md_text = m_path.read_text(encoding="utf-8")
    assert f"HF revision: `{pinned_sha}`" in md_text
    assert "Gate A: Shuffled-Action Advantage Separation" in md_text
    assert "`real_actions`" in md_text and "`shuffled_actions`" in md_text
    assert "Gate C: Monte Carlo Calibration" in md_text
    assert "`V_team` Calibration" in md_text and "`V_ego` Calibration" in md_text
    assert "0.1024" in md_text and "0.0395" in md_text
    assert "Heuristic Reference Notes" in md_text
    assert "0.8308" in md_text and "0.8214" in md_text and "0.6609" in md_text


def test_eval_stage1_cli_forwards_hf_revision_and_writes_full_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import importlib.util

    spec = importlib.util.spec_from_file_location("eval_stage1_mod", Path("scripts/eval_stage1.py"))
    assert spec is not None and spec.loader is not None
    eval_cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eval_cli)

    pinned_sha = "4a431fb0123d1c8deb11059cca56d5cdc326232f"
    hub_init_kwargs: list[dict[str, Any]] = []

    class _StubHub:
        def __init__(self, **kwargs: Any) -> None:
            hub_init_kwargs.append(dict(kwargs))
            self.release = kwargs.get("release", "1k")

    monkeypatch.setattr(eval_cli, "CounterStrikeHub", _StubHub)

    rounds = _make_predictive_rounds(4, include_events=True)
    monkeypatch.setattr(
        eval_cli,
        "load_split_eval_rounds",
        lambda *_args, **_kwargs: (["m0", "m1"], rounds),
    )

    out_dir = tmp_path / "cli_out"
    rc = eval_cli.main(
        [
            "--split",
            "val",
            "--hf-revision",
            pinned_sha,
            "--baselines",
            "zero",
            "--out-dir",
            str(out_dir),
            "--n-bootstrap",
            "0",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    assert hub_init_kwargs and hub_init_kwargs[0]["revision"] == pinned_sha
    rep = json.loads((out_dir / "val_report.json").read_text(encoding="utf-8"))
    assert rep["hf_revision"] == pinned_sha
    assert rep["reference_notes"]["pre_stage1_recon_dust2_heuristic"]["overall"] == 0.8308
    assert rep["reference_notes"]["1k_val_heuristic"]["le_0_5"] == 0.6609
    assert "HF revision" in (out_dir / "val_report.md").read_text(encoding="utf-8")
