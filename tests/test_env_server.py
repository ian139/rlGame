"""CPU integration tests for Stage 4d Hosted Evaluation Worker API & Viewer Replay Exporter."""

from __future__ import annotations

import base64
import gzip
import importlib.util
import json
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cs2rl.data.schema import BUTTON_NAMES, NUM_BUTTONS
from cs2rl.env import (
    DreamedCS2Env,
    DreamedEnvConfig,
    DreamedEpisodeRecorder,
    EngineConfig,
    EnvSessionManager,
    EnvWorkerConfig,
    ObservationConfig,
    RandomBot,
    ScenarioConfig,
    create_env_server,
    make_noop_action,
    record_and_export_episode,
)


def _load_serve_env_module() -> Any:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "serve_env.py"
    spec = importlib.util.spec_from_file_location("serve_env", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _http_json(
    base_url: str,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    *,
    accept_gzip: bool = False,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers: dict[str, str] = {}
    if data is not None:
        headers["Content-Type"] = "application/json"
    if accept_gzip:
        headers["Accept-Encoding"] = "gzip"
    req = urllib.request.Request(
        f"{base_url}{path}",
        data=data,
        headers=headers,
        method=method,
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = resp.read()
            if resp.headers.get("Content-Encoding") == "gzip":
                raw = gzip.decompress(raw)
            return int(resp.status), json.loads(raw.decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        if exc.headers.get("Content-Encoding") == "gzip":
            raw = gzip.decompress(raw)
        return int(exc.code), json.loads(raw.decode("utf-8"))


@contextmanager
def _running_server(
    *,
    max_concurrent_sessions: int = 4,
    session_ttl_sec: float = 60.0,
    max_episode_steps: int = 32,
    clock: Any = time.monotonic,
) -> Iterator[tuple[str, EnvSessionManager]]:
    base_cfg = DreamedEnvConfig(
        scenario=ScenarioConfig(
            maps=("de_dust2", "de_mirage"),
            ego_slot=0,
            ego_team="CT",
            num_views=1,
            max_episode_steps=max_episode_steps,
            step_hz=8,
        ),
        engine=EngineConfig(
            backend="mock",
            vae_backend="mock",
            device="cpu",
            decode_rgb=True,
        ),
        observation=ObservationConfig(mode="rgb+telemetry", image_height=64, image_width=96),
    )
    worker_cfg = EnvWorkerConfig(
        base_env_config=base_cfg,
        max_concurrent_sessions=max_concurrent_sessions,
        session_ttl_sec=session_ttl_sec,
        max_episode_steps=max_episode_steps,
    )
    manager = EnvSessionManager(worker_cfg, clock=clock)
    server = create_env_server(manager, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}"
    try:
        yield base_url, manager
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _assert_valid_viewer_replay_schema(
    payload: dict[str, Any],
    *,
    expected_map: str,
    expected_frames: int,
    expected_ego_slot: int = 0,
    expected_ego_team: str = "CT",
) -> None:
    # Strict JSON compatibility (no NaN / Inf).
    encoded = json.dumps(payload, allow_nan=False)
    assert isinstance(encoded, str) and len(encoded) > 0

    assert set(payload.keys()) >= {"replay", "overlays", "rollout", "dreamed"}
    assert isinstance(payload["overlays"], dict)
    assert payload["rollout"]["active_provider"] == "dreamed_env"
    assert payload["rollout"]["supports_branching"] is False

    replay = payload["replay"]
    required_replay_keys = {
        "match_id",
        "map",
        "split",
        "round_idx",
        "winner",
        "reason",
        "ct_win",
        "sample_hz",
        "tick_stride",
        "round_freeze_end",
        "round_end",
        "n_steps",
        "duration_sec",
        "has_visibility",
        "button_names",
        "bounds",
        "roster",
        "ego",
        "heuristic_score",
        "events",
        "utility",
        "frames",
    }
    assert required_replay_keys <= set(replay.keys())
    assert replay["map"] == expected_map
    assert replay["split"] == "dreamed"
    assert replay["n_steps"] == expected_frames
    assert len(replay["frames"]) == expected_frames
    assert len(replay["heuristic_score"]) == expected_frames
    assert replay["button_names"] == list(BUTTON_NAMES)
    assert len(replay["roster"]) == 10
    assert replay["ego"]["player_id"] == expected_ego_slot
    assert replay["ego"]["team"] == expected_ego_team

    bounds = replay["bounds"]
    assert bounds["max_x"] > bounds["min_x"]
    assert bounds["max_y"] > bounds["min_y"]

    for idx, frame in enumerate(replay["frames"]):
        assert frame["step"] == idx
        assert frame["tick"] == idx * replay["tick_stride"]
        assert "ct_alive" in frame and "t_alive" in frame
        assert len(frame["players"]) == 10
        bomb = frame["bomb"]
        assert {"planted", "time_since_plant_sec", "time_remaining_sec", "x", "y", "z", "carrier_id"} <= set(
            bomb.keys()
        )
        for p in frame["players"]:
            assert {"id", "team", "slot", "alive", "x", "y", "z", "yaw", "pitch", "hp", "buttons", "shot"} <= set(
                p.keys()
            )
            assert p["team"] in ("CT", "T")
            assert 0 <= p["hp"] <= 100
            if not p["alive"]:
                assert p["hp"] == 0

    dreamed = payload["dreamed"]
    assert dreamed["num_frames"] == expected_frames
    assert dreamed["num_steps"] == max(0, expected_frames - 1)
    assert dreamed["ego"]["player_id"] == expected_ego_slot
    assert dreamed["ego"]["team"] == expected_ego_team
    assert len(dreamed["rewards"]) == expected_frames
    assert len(dreamed["cumulative_returns"]) == expected_frames
    assert len(dreamed["actions"]) == expected_frames
    assert dreamed["actions"][0] is None
    drift = dreamed["drift"]
    assert {"drift_truncated", "all_finite", "mean_latent_rms", "max_latent_rms", "latent_rms_trace"} <= set(
        drift.keys()
    )
    assert len(drift["latent_rms_trace"]) == expected_frames


def test_health_and_full_session_lifecycle() -> None:
    with _running_server(max_concurrent_sessions=3, session_ttl_sec=60.0, max_episode_steps=16) as (
        base_url,
        _,
    ):
        status, health = _http_json(base_url, "GET", "/health")
        assert status == 200
        assert health["status"] == "ok"
        assert health["backend"] == "mock"
        assert health["device"] == "cpu"
        assert health["active_sessions"] == 0
        assert health["max_concurrent_sessions"] == 3

        # Create a seeded session with horizon=4.
        status, created = _http_json(
            base_url,
            "POST",
            "/v1/sessions",
            {
                "map": "de_mirage",
                "seed": 42,
                "max_episode_steps": 4,
                "observation_mode": "rgb+telemetry",
                "action_mode": "discrete",
            },
        )
        assert status == 201
        sid = created["session_id"]
        assert created["step"] == 0
        assert created["done"] is False
        assert created["config"]["map"] == "de_mirage"
        assert created["config"]["seed"] == 42
        assert created["config"]["max_episode_steps"] == 4
        assert created["observation"]["mode"] == "rgb+telemetry"
        assert len(created["observation"]["player_hp"]) == 10
        assert len(created["observation"]["alive"]) == 10

        status, health_active = _http_json(base_url, "GET", "/health")
        assert status == 200
        assert health_active["active_sessions"] == 1

        # Step through the entire 4-step horizon.
        noop = make_noop_action("discrete")
        noop_json = {
            "pitch_bin": int(noop["pitch_bin"]),
            "yaw_bin": int(noop["yaw_bin"]),
            "buttons": [0.0] * NUM_BUTTONS,
            "weapon_class": int(noop["weapon_class"]),
        }
        noop_json["buttons"][7] = 1.0  # fire button pressed

        last_step_res: dict[str, Any] = {}
        for step_idx in range(1, 5):
            # Alternate between wrapped {"action": ...} and direct action body.
            body = {"action": noop_json} if step_idx % 2 == 1 else noop_json
            status, res = _http_json(base_url, "POST", f"/v1/sessions/{sid}/step", body)
            assert status == 200
            assert res["session_id"] == sid
            assert res["step"] == step_idx
            assert isinstance(res["reward"], float)
            assert isinstance(res["terminated"], bool)
            assert isinstance(res["truncated"], bool)
            assert "telemetry" in res["info"]
            last_step_res = res

        assert last_step_res["truncated"] is True
        assert last_step_res["done"] is True
        assert last_step_res["info"]["truncation_reason"] == "max_episode_steps"
        assert "episode" in last_step_res["info"]
        assert last_step_res["info"]["episode"]["length"] == 4

        # Stepping past episode end returns 409 Conflict.
        status, err = _http_json(base_url, "POST", f"/v1/sessions/{sid}/step", {"action": noop_json})
        assert status == 409
        assert "error" in err

        # Export replay in Stage 1.5 viewer format (also exercise gzip compression).
        status, replay_payload = _http_json(
            base_url,
            "GET",
            f"/v1/sessions/{sid}/replay",
            accept_gzip=True,
        )
        assert status == 200
        _assert_valid_viewer_replay_schema(
            replay_payload,
            expected_map="de_mirage",
            expected_frames=5,  # reset frame + 4 steps
            expected_ego_slot=0,
            expected_ego_team="CT",
        )
        assert replay_payload["dreamed"]["session_id"] == sid
        assert replay_payload["dreamed"]["seed"] == 42
        assert replay_payload["dreamed"]["truncated"] is True
        assert replay_payload["dreamed"]["truncation_reason"] == "max_episode_steps"
        assert replay_payload["dreamed"]["drift"]["drift_truncated"] is False
        assert replay_payload["dreamed"]["drift"]["all_finite"] is True
        # Ego pressed fire on step 1 -> shot flag should be True on frame 1.
        ego_frame1 = [p for p in replay_payload["replay"]["frames"][1]["players"] if p["id"] == 0][0]
        assert ego_frame1["shot"] is True

        # Delete session & verify cleanup.
        status, deleted = _http_json(base_url, "DELETE", f"/v1/sessions/{sid}")
        assert status == 200
        assert deleted == {"session_id": sid, "closed": True}

        status, health_after = _http_json(base_url, "GET", "/health")
        assert status == 200
        assert health_after["active_sessions"] == 0

        # Deleted session now returns 404.
        status, _ = _http_json(base_url, "GET", f"/v1/sessions/{sid}/replay")
        assert status == 404
        status, _ = _http_json(base_url, "DELETE", f"/v1/sessions/{sid}")
        assert status == 404


def test_concurrency_cap_returns_429_and_recovers_after_delete() -> None:
    with _running_server(max_concurrent_sessions=2, session_ttl_sec=60.0) as (base_url, _):
        s1_code, s1 = _http_json(base_url, "POST", "/v1/sessions", {"seed": 1})
        s2_code, s2 = _http_json(base_url, "POST", "/v1/sessions", {"seed": 2})
        assert s1_code == 201
        assert s2_code == 201

        s3_code, s3_err = _http_json(base_url, "POST", "/v1/sessions", {"seed": 3})
        assert s3_code == 429
        assert "Maximum concurrent sessions" in s3_err["error"]

        # Free one slot -> new session succeeds.
        del_code, _ = _http_json(base_url, "DELETE", f"/v1/sessions/{s1['session_id']}")
        assert del_code == 200

        s4_code, s4 = _http_json(base_url, "POST", "/v1/sessions", {"seed": 4})
        assert s4_code == 201
        assert s4["session_id"] != s2["session_id"]


def test_invalid_session_and_bad_requests() -> None:
    with _running_server(max_concurrent_sessions=2, session_ttl_sec=30.0, max_episode_steps=10) as (
        base_url,
        _,
    ):
        # 404 for nonexistent session across all session endpoints.
        for method, path, body in (
            ("POST", "/v1/sessions/does-not-exist/step", {"action": {}}),
            ("GET", "/v1/sessions/does-not-exist/replay", None),
            ("DELETE", "/v1/sessions/does-not-exist", None),
            ("GET", "/v1/unknown", None),
            ("POST", "/v1/unknown", {}),
            ("DELETE", "/v1/unknown", None),
        ):
            code, err = _http_json(base_url, method, path, body)
            assert code == 404
            assert "error" in err

        # 400 for invalid session configuration parameters.
        bad_payloads = [
            {"max_episode_steps": 999},  # exceeds server cap of 10
            {"max_episode_steps": 0},
            {"observation_mode": "invalid_mode"},
            {"action_mode": "invalid_mode"},
            {"ttl_sec": 999.0},  # exceeds server TTL of 30s
            {"ttl_sec": -1.0},
            {"ego_slot": 42},
            {"ego_team": "SPECTATOR"},
        ]
        for bad in bad_payloads:
            code, err = _http_json(base_url, "POST", "/v1/sessions", bad)
            assert code == 400, f"Expected 400 for {bad}, got {code}: {err}"


def test_idle_session_eviction_deterministic_and_realtime() -> None:
    # 1. Deterministic clock test.
    now = [100.0]

    def fake_clock() -> float:
        return now[0]

    with _running_server(
        max_concurrent_sessions=1,
        session_ttl_sec=10.0,
        clock=fake_clock,
    ) as (base_url, _):
        code, s1 = _http_json(base_url, "POST", "/v1/sessions", {"seed": 7})
        assert code == 201
        sid1 = s1["session_id"]

        # Still alive at t=109.0; stepping refreshes activity timestamp.
        now[0] = 109.0
        code, step_res = _http_json(
            base_url,
            "POST",
            f"/v1/sessions/{sid1}/step",
            {"action": {"pitch_bin": 32, "yaw_bin": 32, "buttons": [0.0] * NUM_BUTTONS, "weapon_class": 0}},
        )
        assert code == 200
        assert step_res["step"] == 1

        # At t=115.0 (only 6s since last step), session is still active -> capacity full.
        now[0] = 115.0
        code, _ = _http_json(base_url, "POST", "/v1/sessions", {"seed": 8})
        assert code == 429

        # At t=120.0 (11s since last step > 10s TTL), session is evicted automatically.
        now[0] = 120.0
        code, health = _http_json(base_url, "GET", "/health")
        assert code == 200
        assert health["active_sessions"] == 0

        code, _ = _http_json(base_url, "GET", f"/v1/sessions/{sid1}/replay")
        assert code == 404

        # Slot is freed so a new session can now be created.
        code, s2 = _http_json(base_url, "POST", "/v1/sessions", {"seed": 9})
        assert code == 201
        assert s2["session_id"] != sid1

    # 2. Real monotonic clock test with short TTL.
    with _running_server(max_concurrent_sessions=1, session_ttl_sec=0.08) as (base_url, _):
        code, s1 = _http_json(base_url, "POST", "/v1/sessions", {"seed": 11})
        assert code == 201
        time.sleep(0.12)
        code, health = _http_json(base_url, "GET", "/health")
        assert code == 200
        assert health["active_sessions"] == 0


def test_observation_and_action_modes_and_drift_replay() -> None:
    with _running_server(max_concurrent_sessions=4, session_ttl_sec=60.0) as (base_url, _):
        # Latent observation mode + continuous action mode.
        code, s_lat = _http_json(
            base_url,
            "POST",
            "/v1/sessions",
            {
                "seed": 5,
                "observation_mode": "latent",
                "action_mode": "continuous",
                "max_episode_steps": 5,
            },
        )
        assert code == 201
        assert s_lat["observation"]["mode"] == "latent"
        assert s_lat["observation"]["latent_shape"] == [4, 8, 12]

        code, step_lat = _http_json(
            base_url,
            "POST",
            f"/v1/sessions/{s_lat['session_id']}/step",
            {"action": {"delta_pitch": 1.5, "delta_yaw": -2.5, "buttons": [0.0] * NUM_BUTTONS, "weapon_class": 0}},
        )
        assert code == 200
        assert step_lat["observation"]["mode"] == "latent"

        # RGB observation mode (base64 uint8 roundtrip).
        code, s_rgb = _http_json(
            base_url,
            "POST",
            "/v1/sessions",
            {
                "seed": 6,
                "observation_mode": "rgb",
                "action_mode": "discrete",
            },
        )
        assert code == 201
        assert s_rgb["observation"]["mode"] == "rgb"
        shape = s_rgb["observation"]["rgb_shape"]
        raw_bytes = base64.b64decode(s_rgb["observation"]["rgb_b64"])
        arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(shape)
        assert arr.shape == (64, 96, 3)

        # Non-finite latent injection -> drift_truncated replay with strict JSON (no NaN/Inf).
        code, s_nan = _http_json(
            base_url,
            "POST",
            "/v1/sessions",
            {
                "seed": 99,
                "max_episode_steps": 10,
                "context": {"inject_nan_at_step": 1},
            },
        )
        assert code == 201
        code, step_nan = _http_json(
            base_url,
            "POST",
            f"/v1/sessions/{s_nan['session_id']}/step",
            {"action": {"pitch_bin": 32, "yaw_bin": 32, "buttons": [0.0] * NUM_BUTTONS, "weapon_class": 0}},
        )
        assert code == 200
        assert step_nan["truncated"] is True
        assert step_nan["info"]["truncation_reason"] == "non_finite_latent"

        code, nan_replay = _http_json(base_url, "GET", f"/v1/sessions/{s_nan['session_id']}/replay")
        assert code == 200
        _assert_valid_viewer_replay_schema(
            nan_replay,
            expected_map=s_nan["config"]["map"],
            expected_frames=2,
        )
        assert nan_replay["dreamed"]["drift"]["drift_truncated"] is True
        assert nan_replay["dreamed"]["drift"]["all_finite"] is False
        assert nan_replay["dreamed"]["drift"]["latent_rms_trace"][-1] is None


def test_record_and_export_episode_and_cli_config(tmp_path: Path) -> None:
    cfg = DreamedEnvConfig(
        scenario=ScenarioConfig(maps=("de_dust2",), max_episode_steps=6, step_hz=8),
        engine=EngineConfig(backend="mock", vae_backend="mock", device="cpu"),
        observation=ObservationConfig(mode="rgb+telemetry", image_height=64, image_width=96),
    )
    with DreamedCS2Env(cfg) as env:
        bot = RandomBot(action_mode="discrete", seed=123)
        payload = record_and_export_episode(env, bot, seed=123, session_id="local_test")
        _assert_valid_viewer_replay_schema(
            payload,
            expected_map="de_dust2",
            expected_frames=payload["dreamed"]["num_frames"],
        )
        assert payload["dreamed"]["num_steps"] >= 1

        # Also test DreamedEpisodeRecorder.write_json directly.
        recorder = DreamedEpisodeRecorder(session_id="disk_test", step_hz=8, backend="mock")
        obs, info = env.reset(seed=7)
        recorder.record_reset(info)
        act = make_noop_action("discrete")
        _, rew, term, trunc, info = env.step(act)
        recorder.record_step(act, rew, term, trunc, info)
        out_file = recorder.write_json(tmp_path / "dreamed_replay.json")
        assert out_file.exists()
        loaded = json.loads(out_file.read_text(encoding="utf-8"))
        _assert_valid_viewer_replay_schema(loaded, expected_map="de_dust2", expected_frames=2)

    # Test CLI parser & worker config builder in scripts/serve_env.py.
    serve_env = _load_serve_env_module()
    parser = serve_env.build_parser()
    args = parser.parse_args(
        [
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--backend",
            "mock",
            "--max-sessions",
            "3",
            "--session-ttl-sec",
            "45.5",
            "--max-episode-steps",
            "20",
        ]
    )
    wcfg = serve_env.build_worker_config(args)
    assert wcfg.max_concurrent_sessions == 3
    assert wcfg.session_ttl_sec == pytest.approx(45.5)
    assert wcfg.max_episode_steps == 20
    assert wcfg.base_env_config.engine.backend == "mock"
    assert wcfg.base_env_config.engine.device == "cpu"
