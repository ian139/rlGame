"""Stage 3c `DreamedRolloutProvider`: mock/FactDiT branch rollouts, controllers, HTTP contract."""

from __future__ import annotations

import json
import socket
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from test_sandbox_stage15 import _write_synthetic_cached_match

from cs2rl.data.schema import BUTTON_INDEX
from cs2rl.data.world_dataset import MockImageVAE
from cs2rl.env.engine import MockWorldEngine, build_cs2_projection, build_cs2_view_matrix
from cs2rl.eval.offline_action import _extract_gt_player_actions_k10
from cs2rl.eval.sandbox import (
    BranchRequest,
    RecordedReplayRolloutProvider,
    SandboxDataStore,
    SandboxProviderRegistry,
    SandboxRoundContext,
    SandboxService,
    build_replay_payload,
    create_sandbox_server,
)
from cs2rl.eval.sandbox_rollout import DreamedRolloutProvider
from cs2rl.models.policy import VisualActionPolicy, VisualActionPolicyConfig
from cs2rl.models.world_model import FactDiTConfig, FactDiTWorldModel

MATCH = "m_synth_01"
FRAME_KEYS = {
    "k",
    "replay_step",
    "t_sec",
    "players",
    "bomb",
    "reward",
    "reward_terms",
    "latent_rms",
    "drift",
    "is_finite",
}
PLAYER_KEYS = {"player_id", "team", "x", "y", "z", "yaw", "pitch", "hp", "alive", "controlled"}


@pytest.fixture(autouse=True)
def _block_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail on any non-loopback name resolution (covers sockets, urllib, requests, HF hub)."""
    real_getaddrinfo = socket.getaddrinfo

    def _loopback_only(host: Any, *args: Any, **kwargs: Any) -> Any:
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise AssertionError(f"network access attempted: {host!r}")
        return real_getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", _loopback_only)


@pytest.fixture()
def store(tmp_path: Path) -> SandboxDataStore:
    _write_synthetic_cached_match(tmp_path)
    return SandboxDataStore(cache_dir=tmp_path, release="1k", tick_stride=4)


def _tiny_policy() -> VisualActionPolicy:
    torch.manual_seed(0)
    cfg = VisualActionPolicyConfig(
        backbone="dinov2_s",
        pretrained=False,
        img_height=56,
        img_width=112,
        spatial_pool_h=4,
        spatial_pool_w=8,
        d_model=32,
        n_layers=1,
        n_heads=4,
        mlp_ratio=2.0,
        dropout=0.0,
        use_aux_heads=False,
    )
    return VisualActionPolicy(cfg).eval()


def _req(**kw: Any) -> BranchRequest:
    base: dict[str, Any] = {
        "match_id": MATCH,
        "round_idx": 0,
        "step": 2,
        "player_id": 1,
        "controller": "noop",
        "horizon_steps": 8,
    }
    base.update(kw)
    return BranchRequest(**base)


def _ctx(store: SandboxDataStore) -> SandboxRoundContext:
    return store.load_round_context(MATCH, 0)


def _player(frame: dict[str, Any], pid: int) -> dict[str, Any]:
    return next(p for p in frame["players"] if p["player_id"] == pid)


def test_mock_branch_payload_shape_and_branch_point(store: SandboxDataStore) -> None:
    ctx = _ctx(store)
    res = DreamedRolloutProvider().branch(ctx, _req())
    assert res["status"] == "ready", res["message"]
    for key in (
        "provider_id",
        "backend",
        "controller",
        "match_id",
        "round_idx",
        "player_id",
        "start_step",
        "step_hz",
        "replay_step_stride",
        "n_steps",
        "frames",
        "events",
        "summary",
        "message",
    ):
        assert key in res
    assert res["provider_id"] == "dreamed_rollout"
    assert res["backend"] == "mock"
    assert res["step_hz"] == 8
    assert res["replay_step_stride"] == 2
    assert res["n_steps"] == len(res["frames"]) == 9
    assert [f["replay_step"] for f in res["frames"]] == [2 + 2 * k for k in range(9)]
    assert res["frames"][-1]["t_sec"] == pytest.approx(1.0)
    for f in res["frames"]:
        assert set(f) == FRAME_KEYS
        assert set(f["bomb"]) == {"planted", "x", "y", "z"}
        for p in f["players"]:
            assert set(p) == PLAYER_KEYS
    assert set(res["summary"]) == {
        "backend",
        "controller",
        "seconds",
        "total_reward",
        "final_alive",
        "max_drift",
        "observation",
    }
    assert res["summary"]["observation"] == "none"
    assert res["frames"][0]["drift"] == 1.0

    replay_frame = build_replay_payload(ctx)["frames"][2]
    f0 = res["frames"][0]
    assert len(f0["players"]) == len(replay_frame["players"]) == 10
    for rp in replay_frame["players"]:
        p = _player(f0, rp["id"])
        for key in ("team", "x", "y", "z", "yaw", "pitch", "hp", "alive"):
            assert p[key] == rp[key], (rp["id"], key)
        assert p["controlled"] == (rp["id"] == 1)
    assert f0["bomb"]["planted"] == replay_frame["bomb"]["planted"]

    clamped = DreamedRolloutProvider().branch(ctx, _req(horizon_steps=2))
    assert clamped["n_steps"] == 9
    clamped_hi = DreamedRolloutProvider().branch(ctx, _req(horizon_steps=10_000))
    assert clamped_hi["n_steps"] == 161


def test_noop_holds_controlled_player_while_replayed_players_follow_actions(
    store: SandboxDataStore,
) -> None:
    ctx = _ctx(store)
    er = ctx.raw_round
    # Give player 2 a recorded "forward"-only press so the replayed humans visibly move.
    slot2 = int(er.player_slot[0, 2])
    src = er.ct_actions if bool(er.player_is_ct[0, 2]) else er.t_actions
    src["buttons"][:, slot2, :] = 0.0
    src["buttons"][:, slot2, BUTTON_INDEX["forward"]] = 1.0

    # 12 engine steps from replay step 2 run past the 17-step round, exercising the noop padding.
    res = DreamedRolloutProvider().branch(
        ctx, _req(controller="noop", player_id=1, horizon_steps=12)
    )
    assert res["status"] == "ready", res["message"]
    frames = res["frames"]
    c0 = _player(frames[0], 1)
    for f in frames[1:]:
        c = _player(f, 1)
        assert (c["x"], c["y"], c["z"], c["yaw"], c["pitch"]) == (
            c0["x"],
            c0["y"],
            c0["z"],
            c0["yaw"],
            c0["pitch"],
        )
        assert c["controlled"] is True

    # Player 0 turns by its recorded 16 Hz yaw deltas summed per 8 Hz engine step.
    gt = _extract_gt_player_actions_k10(er)
    k_len = gt["delta_yaw"].shape[0]
    yaw = _player(frames[0], 0)["yaw"]
    for k in range(1, len(frames)):
        lo = 2 + 2 * (k - 1)
        yaw += float(gt["delta_yaw"][lo : min(lo + 2, k_len), 0].sum()) if lo < k_len else 0.0
        assert _player(frames[k], 0)["yaw"] == pytest.approx(
            ((yaw + 180.0) % 360.0) - 180.0, abs=0.15
        )
    assert _player(frames[-1], 0)["yaw"] != _player(frames[0], 0)["yaw"]

    # Player 2 walks forward (215 u/s) while the replay lasts, then stands still (noop padding).
    p2 = [(_player(f, 2)["x"], _player(f, 2)["y"]) for f in frames]
    step_dist = [
        float(np.hypot(b[0] - a[0], b[1] - a[1])) for a, b in zip(p2, p2[1:], strict=False)
    ]
    assert step_dist[0] == pytest.approx(215.0 / 8.0, abs=0.2)
    assert step_dist[-1] == pytest.approx(0.0, abs=1e-6)


def test_random_controller_is_deterministic_per_seed(store: SandboxDataStore) -> None:
    ctx = _ctx(store)
    prov = DreamedRolloutProvider()

    def traj(seed: int | None) -> list[tuple[Any, ...]]:
        extra = {} if seed is None else {"seed": seed}
        res = prov.branch(ctx, _req(controller="random", horizon_steps=16, extra=extra))
        assert res["status"] == "ready", res["message"]
        return [tuple(_player(f, 1)[k] for k in ("x", "y", "yaw", "pitch")) for f in res["frames"]]

    assert traj(7) == traj(7)
    assert traj(None) == traj(None)
    assert traj(7) != traj(8)


def test_stage2_bot_runs_with_policy_and_is_unavailable_without(store: SandboxDataStore) -> None:
    ctx = _ctx(store)
    no_policy = DreamedRolloutProvider()
    assert no_policy.capabilities()["controllers"] == ["random", "noop"]
    res = no_policy.branch(ctx, _req(controller="stage2_bot"))
    assert res["status"] == "unavailable"
    assert "policy" in res["message"]

    prov = DreamedRolloutProvider(policy=_tiny_policy())
    caps = prov.capabilities()
    assert caps["controllers"] == ["stage2_bot", "random", "noop"]
    assert caps["default_controller"] == "stage2_bot"
    res = prov.branch(ctx, _req(controller="stage2_bot", horizon_steps=8))
    assert res["status"] == "ready", res["message"]
    assert res["n_steps"] == 9
    assert res["summary"]["observation"] == "mock_synthetic_rgb"
    assert res["controller"] == "stage2_bot"


def test_concurrent_rollout_is_busy_and_gpu_wait_hits_deadline(store: SandboxDataStore) -> None:
    ctx = _ctx(store)
    gpu_lock = threading.Lock()
    prov = DreamedRolloutProvider(policy=_tiny_policy(), gpu_lock=gpu_lock, timeout_sec=1.0)
    results: dict[str, Any] = {}

    gpu_lock.acquire()
    try:
        worker = threading.Thread(
            target=lambda: results.setdefault(
                "first", prov.branch(ctx, _req(controller="stage2_bot"))
            ),
        )
        worker.start()
        t0 = time.monotonic()
        while not prov._busy.locked() and time.monotonic() - t0 < 5.0:
            time.sleep(0.01)
        busy = prov.branch(ctx, _req(controller="noop"))
        assert busy["status"] == "unavailable"
        assert "Another rollout" in busy["message"]
        worker.join(timeout=10.0)
    finally:
        gpu_lock.release()

    first = results["first"]
    assert first["status"] == "error"
    assert "deadline" in first["message"]
    assert first["n_steps"] == len(first["frames"]) == 1

    after = prov.branch(ctx, _req(controller="stage2_bot"))
    assert after["status"] == "ready", after["message"]


def test_non_finite_step_stops_with_error_and_frames_so_far(
    store: SandboxDataStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_step = MockWorldEngine.step

    def flaky_step(self: MockWorldEngine, view_actions: Any) -> Any:
        res = real_step(self, view_actions)
        if self._slots[0].step_idx >= 3:
            res.is_finite = False
        return res

    monkeypatch.setattr(MockWorldEngine, "step", flaky_step)
    res = DreamedRolloutProvider().branch(_ctx(store), _req())
    assert res["status"] == "error"
    assert "non-finite" in res["message"]
    assert res["n_steps"] == len(res["frames"]) == 3


def _post(base: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    req = urllib.request.Request(
        f"{base}/api/rollout/branch",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def test_http_capabilities_branch_and_bad_params(store: SandboxDataStore) -> None:
    registry = SandboxProviderRegistry()
    registry.register_rollout(RecordedReplayRolloutProvider())
    registry.register_rollout(DreamedRolloutProvider())
    service = SandboxService(store, registry)
    server = create_sandbox_server(service, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        with urllib.request.urlopen(f"{base}/api/capabilities", timeout=10) as resp:
            caps = json.loads(resp.read())
        dreamed = next(
            p for p in caps["rollout_providers"] if p["provider_id"] == "dreamed_rollout"
        )
        assert dreamed == {
            "provider_id": "dreamed_rollout",
            "label": dreamed["label"],
            "supports_branching": True,
            "backend": "mock",
            "controllers": ["random", "noop"],
            "default_controller": "random",
            "horizon": {"min": 8, "max": 160, "default": 80},
            "step_hz": 8,
        }

        body = {
            "match_id": MATCH,
            "round_idx": 0,
            "step": 2,
            "player_id": 1,
            "controller": "random",
            "horizon_steps": 8,
        }
        status, res = _post(base, body)
        assert status == 200
        assert res["status"] == "ready"
        assert res["provider_id"] == "dreamed_rollout"
        assert res["n_steps"] == 9

        status, res = _post(
            base, {**body, "controller": "stage2_bot", "provider_id": "dreamed_rollout"}
        )
        assert status == 200
        assert res["status"] == "unavailable"

        for bad in ({"controller": "aimbot"}, {"step": 17}, {"step": -1}, {"player_id": 42}):
            status, res = _post(base, {**body, **bad})
            assert status == 400, bad
            assert "error" in res
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)


def _write_latent_shard(root: Path, store: SandboxDataStore, views: list[int]) -> None:
    """Tiny unbatched Stage 3 shard (8 Hz) covering round 0 with POVs of `views`."""
    replay = build_replay_payload(_ctx(store))
    frames = replay["frames"][::2][:8]
    t_len, v_len = len(frames), len(views)
    pos = np.zeros((t_len, 10, 3), dtype=np.float32)
    alive = np.zeros((t_len, 10), dtype=bool)
    hp = np.zeros((t_len, 10), dtype=np.float32)
    vm = np.zeros((v_len, t_len, 4, 4), dtype=np.float32)
    for t, fr in enumerate(frames):
        for p in fr["players"]:
            pos[t, p["id"]] = (p["x"], p["y"], p["z"])
            alive[t, p["id"]] = p["alive"]
            hp[t, p["id"]] = p["hp"]
        for v, pid in enumerate(views):
            pl = next(p for p in fr["players"] if p["id"] == pid)
            vm[v, t] = build_cs2_view_matrix(
                [pl["x"], pl["y"], pl["z"] + 64.0], pl["pitch"], pl["yaw"]
            )
    gen = torch.Generator().manual_seed(0)
    shard = {
        "latents": torch.randn((v_len, t_len, 4, 18, 32), generator=gen).to(torch.float16),
        "delta_pitch": torch.zeros((v_len, t_len)),
        "delta_yaw": torch.zeros((v_len, t_len)),
        "buttons": torch.zeros((v_len, t_len, 12), dtype=torch.uint8),
        "weapon_select": torch.zeros((v_len, t_len), dtype=torch.int64),
        "is_scoped": torch.zeros((v_len, t_len), dtype=torch.bool),
        "fx": torch.full((v_len, t_len), 0.75),
        "view_matrix": torch.from_numpy(vm),
        "projection": torch.from_numpy(
            np.broadcast_to(build_cs2_projection(), (v_len, t_len, 4, 4)).copy()
        ),
        "valid_frames": torch.ones((v_len, t_len), dtype=torch.bool),
        "camera_valid": torch.ones((v_len, t_len), dtype=torch.bool),
        "ticks": torch.tensor([fr["tick"] for fr in frames], dtype=torch.int64),
        "alive": torch.from_numpy(alive),
        "player_positions": torch.from_numpy(pos),
        "player_hp": torch.from_numpy(hp),
        "bomb_planted": torch.zeros(t_len, dtype=torch.bool),
        "bomb_coords": torch.zeros((t_len, 3)),
    }
    match_dir = root / f"match={MATCH}"
    match_dir.mkdir(parents=True)
    torch.save(shard, match_dir / "shard_00000.pt")
    pd.DataFrame(
        [
            {
                "match_id": MATCH,
                "round_idx": 0,
                "start_tick": int(frames[0]["tick"]),
                "num_frames": t_len,
                "shard_file": "shard_00000.pt",
                "index_in_shard": 0,
            }
        ]
    ).to_parquet(match_dir / "manifest.parquet")


def _tiny_factdit_provider(latents_dir: Path | None, **kw: Any) -> DreamedRolloutProvider:
    torch.manual_seed(0)
    model = FactDiTWorldModel(
        FactDiTConfig(hidden_dim=32, depth=1, num_heads=2, telemetry_hidden_dim=32)
    ).eval()
    return DreamedRolloutProvider(
        backend="factdit",
        world_model=model,
        vae=MockImageVAE(latent_channels=4),
        latents_dir=latents_dir,
        context_frames=4,
        **kw,
    )


def test_factdit_backend_with_tiny_model_and_local_latents(
    store: SandboxDataStore, tmp_path: Path
) -> None:
    ctx = _ctx(store)
    latents_dir = tmp_path / "world_latents"
    _write_latent_shard(latents_dir, store, views=[0, 1])

    prov = _tiny_factdit_provider(latents_dir, policy=_tiny_policy())
    assert prov.capabilities()["backend"] == "factdit"
    res = prov.branch(ctx, _req(controller="random", step=6, player_id=1, horizon_steps=8))
    assert res["status"] == "ready", res["message"]
    assert res["backend"] == "factdit"
    assert res["n_steps"] == len(res["frames"]) == 9
    assert all(f["is_finite"] for f in res["frames"])
    replay_frame = build_replay_payload(ctx)["frames"][6]
    assert _player(res["frames"][0], 1)["x"] == next(
        p["x"] for p in replay_frame["players"] if p["id"] == 1
    )

    res = prov.branch(ctx, _req(controller="stage2_bot", step=6, player_id=0, horizon_steps=8))
    assert res["status"] == "ready", res["message"]
    assert res["summary"]["observation"] == "engine_rgb"

    no_pov = prov.branch(ctx, _req(controller="noop", step=6, player_id=7))
    assert no_pov["status"] == "unavailable"
    assert "POV" in no_pov["message"]

    uncovered = prov.branch(ctx, _req(controller="noop", step=0, player_id=1))
    assert uncovered["status"] in ("ready", "unavailable")

    no_dir = _tiny_factdit_provider(None).branch(ctx, _req(controller="noop"))
    assert no_dir["status"] == "unavailable"
    assert "--world-latents-dir" in no_dir["message"]
