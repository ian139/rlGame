"""Unit and HTTP integration tests for Stage 1.5 Interactive Replay & Telemetry Inspector."""

from __future__ import annotations

import json
import math
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from cs2rl.data.parquet_trajectory import (
    GLOBAL_FEATURE_DIM,
    PLAYER_FEATURE_DIM,
    NormStats,
)
from cs2rl.data.schema import BUTTON_NAMES
from cs2rl.eval.sandbox import (
    BranchRequest,
    RecordedReplayRolloutProvider,
    SandboxDataStore,
    SandboxProviderRegistry,
    SandboxRoundContext,
    SandboxService,
    Stage1CriticOverlayProvider,
    _extract_shots,
    aim_error_deg,
    build_replay_payload,
    create_sandbox_server,
    weapon_name,
)
from cs2rl.models.critic import SetIQLCritic, SetIQLCriticConfig


def _write_synthetic_cached_match(
    cache_dir: Path,
    *,
    match_id: str = "m_synth_01",
    map_name: str = "de_dust2",
    split: str = "val",
    release: str = "1k",
) -> None:
    """Write a minimal valid 10-player Parquet match into a temporary cache tree."""
    meta_dir = cache_dir / "metadata"
    rel_dir = cache_dir / "releases" / release
    lbl_dir = cache_dir / "labels" / f"map={map_name}" / f"match={match_id}"
    vis_dir = cache_dir / "annotations" / f"map={map_name}" / f"match={match_id}"
    for d in (meta_dir, rel_dir, lbl_dir, vis_dir):
        d.mkdir(parents=True, exist_ok=True)

    pq.write_table(
        pa.Table.from_pandas(
            pd.DataFrame([{"match_id": match_id, "map": map_name}]),
            preserve_index=False,
        ),
        meta_dir / "matches.parquet",
    )
    pq.write_table(
        pa.Table.from_pandas(
            pd.DataFrame([{"match_id": match_id, "split": split}]),
            preserve_index=False,
        ),
        rel_dir / "matches.parquet",
    )

    freeze_tick = 1000
    end_tick = 1064  # 17 steps at stride 4 (1.0 second)
    ticks = list(range(freeze_tick, end_tick + 1, 2))

    state_rows: list[dict[str, Any]] = []
    action_rows: list[dict[str, Any]] = []
    for tk in ticks:
        for pid in range(10):
            is_ct = pid < 5
            alive = not (pid == 5 and tk >= 1032)
            state_rows.append(
                {
                    "tick": tk,
                    "player_id": pid,
                    "round_idx": 0,
                    "pitch": 0.0,
                    "yaw": 45.0 if is_ct else 225.0,
                    "pos_x": float(-400 + pid * 90 + (tk - freeze_tick)),
                    "pos_y": float(200 if is_ct else -200),
                    "pos_z": 0.0,
                    "vel_x": 10.0 if alive else 0.0,
                    "vel_y": 0.0,
                    "vel_z": 0.0,
                    "grounded": True,
                    "duck_amount": 0.0,
                    "active_weapon_id": 16 if is_ct else 7,
                    "inventory_ids": [16, 61, 42] if is_ct else [7, 4, 42],
                    "is_scoped": False,
                    "zoom_level": 0,
                    "is_reloading": False,
                    "ammo_clip": 28,
                    "ammo_reserve": 90,
                    "player_alive": alive,
                    "health": 100 if alive else 0,
                    "armor_value": 100 if alive else 0,
                    "has_helmet": True,
                    "has_defuser": is_ct and pid == 0,
                    "has_bomb": (not is_ct) and pid == 6 and tk < 1020,
                    "balance": 4200,
                    "flash_duration": 0.0,
                    "took_fire_damage": False,
                    "team_num": 3 if is_ct else 2,
                    "t_score": 4,
                    "ct_score": 5,
                    "kills": 1 if (pid == 0 and tk >= 1032) else 0,
                }
            )
            act = {
                "tick": tk,
                "player_id": pid,
                "round_idx": 0,
                "delta_pitch": 0.0,
                "delta_yaw": 0.5 if pid == 0 else 0.0,
                "weapon_select": 0,
            }
            for b in BUTTON_NAMES:
                act[b] = b == "fire" and pid == 0 and tk == 1028
            action_rows.append(act)

    pq.write_table(
        pa.Table.from_pandas(pd.DataFrame(state_rows), preserve_index=False),
        lbl_dir / "states.parquet",
    )
    pq.write_table(
        pa.Table.from_pandas(pd.DataFrame(action_rows), preserve_index=False),
        lbl_dir / "actions.parquet",
    )

    events_rows = [
        {"tick": 980, "round_idx": 0, "event": "round_start", "winner": None, "reason": None},
        {
            "tick": freeze_tick,
            "round_idx": 0,
            "event": "round_freeze_end",
            "winner": None,
            "reason": None,
        },
        {
            "tick": 1020,
            "round_idx": 0,
            "event": "bomb_planted",
            "player_id": 6,
            "site": "A",
            "event_x": 300.0,
            "event_y": 150.0,
            "event_z": 0.0,
        },
        {
            "tick": 1028,
            "round_idx": 0,
            "event": "player_hurt",
            "attacker_id": 0,
            "player_id": 5,
            "weapon_id": 16,
            "dmg_health": 42,
            "headshot": False,
        },
        {
            "tick": 1032,
            "round_idx": 0,
            "event": "player_death",
            "attacker_id": 0,
            "player_id": 5,
            "weapon_id": 16,
            "headshot": True,
            "player_x": 50.0,
            "player_y": -200.0,
        },
        {
            "tick": 1060,
            "round_idx": 0,
            "event": "bomb_defused",
            "player_id": 0,
            "site": "A",
            "event_x": 300.0,
            "event_y": 150.0,
            "event_z": 0.0,
        },
        {
            "tick": end_tick,
            "round_idx": 0,
            "event": "round_end",
            "winner": "CT",
            "reason": "bomb_defused",
        },
    ]
    pq.write_table(
        pa.Table.from_pandas(pd.DataFrame(events_rows), preserve_index=False),
        lbl_dir / "events.parquet",
    )

    # Visibility annotation: CT player 0 sees T player 5 at tick 1028.
    vis_schema = pa.schema(
        [
            ("match_id", pa.string()),
            ("round_idx", pa.int32()),
            ("pov_idx", pa.int16()),
            ("frame_idx", pa.int64()),
            ("tick", pa.int64()),
            ("camera_known", pa.bool_()),
            (
                "players",
                pa.list_(
                    pa.struct(
                        [
                            ("player_id", pa.int16()),
                            ("relation", pa.string()),
                            ("bbox", pa.list_(pa.int32(), 4)),
                            ("line_of_sight", pa.bool_()),
                            ("smoke_possible", pa.bool_()),
                            ("visible", pa.bool_()),
                        ]
                    )
                ),
            ),
        ]
    )
    vis_table = pa.Table.from_pylist(
        [
            {
                "match_id": match_id,
                "round_idx": 0,
                "pov_idx": 0,
                "frame_idx": 0,
                "tick": 1028,
                "camera_known": True,
                "players": [
                    {
                        "player_id": 5,
                        "relation": "enemy",
                        "bbox": [580, 300, 640, 420],
                        "line_of_sight": True,
                        "smoke_possible": False,
                        "visible": True,
                    }
                ],
            }
        ],
        schema=vis_schema,
    )
    pq.write_table(vis_table, vis_dir / "visibility.parquet")


def _make_dummy_critic_overlay() -> Stage1CriticOverlayProvider:
    cfg = SetIQLCriticConfig(hidden_dim=32, num_heads=2, num_set_layers=1, action_emb_dim=32)
    critic = SetIQLCritic(cfg)
    critic.eval()
    norm = NormStats(
        player_mean=np.zeros(PLAYER_FEATURE_DIM, dtype=np.float32),
        player_std=np.ones(PLAYER_FEATURE_DIM, dtype=np.float32),
        global_mean=np.zeros(GLOBAL_FEATURE_DIM, dtype=np.float32),
        global_std=np.ones(GLOBAL_FEATURE_DIM, dtype=np.float32),
    )
    return Stage1CriticOverlayProvider(critic, norm, device="cpu", batch_size=64)


def test_replay_payload_and_stage1_critic_overlay(tmp_path: Path) -> None:
    _write_synthetic_cached_match(tmp_path)
    store = SandboxDataStore(cache_dir=tmp_path, release="1k", tick_stride=4)

    matches = store.list_matches(split="val")
    assert len(matches) == 1
    assert matches[0]["match_id"] == "m_synth_01"
    assert matches[0]["has_visibility"] is True

    rounds = store.list_rounds("m_synth_01")
    assert len(rounds) == 1
    assert rounds[0]["winner"] == "CT"
    assert rounds[0]["n_steps"] == 17

    ctx = store.load_round_context("m_synth_01", 0)
    replay = build_replay_payload(ctx)
    assert replay["sample_hz"] == 16
    assert replay["n_steps"] == 17
    assert len(replay["roster"]) == 10
    assert len(replay["frames"]) == 17

    # Check weapon names, events, bomb plant/timer, and LOS link at tick 1028 (step 7).
    assert weapon_name(16) == "M4A4"
    assert weapon_name(7) == "AK-47"
    ev_types = {e["type"] for e in replay["events"]}
    assert {"plant", "hurt", "kill", "defuse"}.issubset(ev_types)

    step7 = replay["frames"][7]
    assert step7["tick"] == 1028
    assert [0, 5] in step7["los_links"]
    assert step7["bomb"]["planted"] is True
    assert step7["bomb"]["site"] == "A"
    assert step7["bomb"]["time_remaining_sec"] is not None
    assert 39.0 < step7["bomb"]["time_remaining_sec"] < 40.0

    # Player 5 dies at tick 1032 (step 8).
    p5_after = next(p for p in replay["frames"][8]["players"] if p["id"] == 5)
    assert p5_after["alive"] is False
    assert p5_after["hp"] == 0

    # Score with Stage1CriticOverlayProvider.
    overlay_prov = _make_dummy_critic_overlay()
    overlay = overlay_prov.compute(ctx)
    assert len(overlay["v_team"]) == 17
    assert all(0.0 <= v <= 1.0 for v in overlay["v_team"])
    p5_crit = overlay["players"]["5"]
    assert p5_crit["a_ego"][7] is not None
    assert p5_crit["a_ego"][8] is None  # dead player masked to None
    # Verify A_ego == Q_ego - V_ego numerically.
    assert p5_crit["q_ego"][7] is not None and p5_crit["v_ego"][7] is not None
    assert abs(p5_crit["a_ego"][7] - (p5_crit["q_ego"][7] - p5_crit["v_ego"][7])) < 1e-3


def test_pluggable_overlay_and_rollout_providers_over_http(tmp_path: Path) -> None:
    _write_synthetic_cached_match(tmp_path)
    store = SandboxDataStore(cache_dir=tmp_path, release="1k", tick_stride=4)
    registry = SandboxProviderRegistry()
    registry.register_overlay(_make_dummy_critic_overlay())
    registry.register_rollout(RecordedReplayRolloutProvider())

    # Register a mock Stage 2 POV overlay provider to verify pluggability.
    class _MockStage2Overlay:
        provider_id = "stage2_policy_pov"
        label = "Mock Stage 2 Policy Overlay"
        kind = "policy_pov"
        enabled_by_default = False

        def capabilities(self) -> dict[str, Any]:
            return {
                "provider_id": self.provider_id,
                "label": self.label,
                "kind": self.kind,
                "enabled_by_default": False,
                "surfaces": ["pov_video", "predicted_crosshair"],
            }

        def compute(self, round_ctx: SandboxRoundContext) -> dict[str, Any]:
            return {"n_steps": len(round_ctx.raw_round.ticks), "mock": True}

    # Register a mock Stage 3c rollout provider to verify branching dispatch.
    class _MockStage3Rollout:
        provider_id = "stage3c_factdit"
        label = "Mock Stage 3c FactDiT"
        supports_branching = True

        def capabilities(self) -> dict[str, Any]:
            return {
                "provider_id": self.provider_id,
                "label": self.label,
                "supports_branching": True,
                "modes": ["human_takeover", "bot_takeover"],
            }

        def branch(self, round_ctx: SandboxRoundContext, request: BranchRequest) -> dict[str, Any]:
            return {
                "status": "ok",
                "provider_id": self.provider_id,
                "branch_step": request.step,
                "horizon_steps": request.horizon_steps,
                "match_id": round_ctx.match_id,
            }

    registry.register_overlay(_MockStage2Overlay())
    registry.register_rollout(_MockStage3Rollout())

    service = SandboxService(store, registry)
    server = create_sandbox_server(service, host="127.0.0.1", port=0)
    port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"

        # 1. HTML UI
        with urllib.request.urlopen(f"{base}/") as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200
            assert "CS2RL Sandbox" in html
            assert "window.CS2Sandbox" in html

        # 2. Capabilities advertise both overlays and both rollout providers
        with urllib.request.urlopen(f"{base}/api/capabilities") as resp:
            caps = json.loads(resp.read().decode("utf-8"))
            assert {p["provider_id"] for p in caps["overlay_providers"]} == {
                "stage1_critic",
                "stage2_policy_pov",
            }
            assert {p["provider_id"] for p in caps["rollout_providers"]} == {
                "recorded_replay",
                "stage3c_factdit",
            }

        # 3. Round payload with explicit overlays query
        with urllib.request.urlopen(
            f"{base}/api/matches/m_synth_01/rounds/0?overlays=stage1_critic,stage2_policy_pov"
        ) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            assert payload["replay"]["match_id"] == "m_synth_01"
            assert "stage1_critic" in payload["overlays"]
            assert payload["overlays"]["stage2_policy_pov"]["mock"] is True

        # 4. POST /api/rollout/branch -> default picks stage3c_factdit (200)
        req = urllib.request.Request(
            f"{base}/api/rollout/branch",
            data=json.dumps(
                {"match_id": "m_synth_01", "round_idx": 0, "step": 5, "controller": "bot_takeover"}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            br = json.loads(resp.read().decode("utf-8"))
            assert resp.status == 200
            assert br["status"] == "ok"
            assert br["provider_id"] == "stage3c_factdit"
            assert br["branch_step"] == 5

        # 5. POST /api/rollout/branch explicitly targeting recorded_replay -> 501
        req_501 = urllib.request.Request(
            f"{base}/api/rollout/branch",
            data=json.dumps(
                {
                    "match_id": "m_synth_01",
                    "round_idx": 0,
                    "step": 5,
                    "provider_id": "recorded_replay",
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req_501)
        assert exc_info.value.code == 501
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)


def _player(
    x: float, y: float, z: float, *, yaw: float = 0.0, pitch: float = 0.0, duck: float = 0.0
) -> dict[str, Any]:
    return {"x": x, "y": y, "z": z, "yaw": yaw, "pitch": pitch, "duck": duck}


def test_aim_error_uses_cs2_angle_conventions() -> None:
    target = _player(1000.0, 0.0, 0.0)
    # Standing at the same height, looking straight down +x: crosshair is on the head.
    assert aim_error_deg(_player(0.0, 0.0, 0.0), target) == pytest.approx(0.0, abs=1e-6)
    # Yaw 90 looks down +y, a quarter turn away from a target on +x.
    assert aim_error_deg(_player(0.0, 0.0, 0.0, yaw=90.0), target) == pytest.approx(90.0)
    # Target 1000 units above eye level: positive pitch looks down (away), negative looks up (onto it).
    high = _player(1000.0, 0.0, 1000.0)
    assert aim_error_deg(_player(0.0, 0.0, 0.0, pitch=-45.0), high) == pytest.approx(0.0, abs=1e-6)
    assert aim_error_deg(_player(0.0, 0.0, 0.0, pitch=45.0), high) == pytest.approx(90.0)
    # A fully crouched target's head drops by the crouch amount (18 units over 1000 units).
    crouched = _player(1000.0, 0.0, 0.0, duck=1.0)
    assert aim_error_deg(_player(0.0, 0.0, 0.0), crouched) == pytest.approx(
        math.degrees(math.atan2(18.0, 1000.0))
    )


def test_shots_keep_gunfire_only_and_map_to_next_sample() -> None:
    ticks = np.array([100, 104, 108, 112], dtype=np.int64)
    events = pd.DataFrame(
        {
            "event": [
                "weapon_fire",
                "weapon_fire",
                "weapon_fire",
                "weapon_fire",
                "player_hurt",
                "weapon_fire",
            ],
            "tick": [101, 104, 109, 110, 105, 99],
            "player_id": [3, 7, 3, 4, 7, 3],
            # USP-S, AK-47, knife, smoke grenade, (hurt), USP-S before the first sample
            "weapon_id": [61, 7, 515, 45, 7, 61],
        }
    )
    # 101 rounds up to the sample at 104; 104 lands on its own sample; knife, grenade,
    # non-fire rows and shots outside the sampled range are dropped.
    assert _extract_shots(events, ticks=ticks) == {(1, 3), (1, 7)}
    assert _extract_shots(events.drop(columns=["weapon_id"]), ticks=ticks) == set()
