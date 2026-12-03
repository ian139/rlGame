"""Stage 2b policy overlay: local-only POV frames, background scoring, payload caching, HTTP endpoint."""

from __future__ import annotations

import json
import socket
import tarfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import av
import numpy as np
import pandas as pd
import pytest
import torch
from test_sandbox_stage15 import _write_synthetic_cached_match

from cs2rl.data.schema import BUTTON_NAMES
from cs2rl.eval.offline_action import _extract_gt_player_actions_k10, build_round_observations
from cs2rl.eval.policy_eval import Stage2PolicyActionPredictor
from cs2rl.eval.sandbox import (
    RecordedReplayRolloutProvider,
    SandboxDataStore,
    SandboxProviderRegistry,
    SandboxRoundContext,
    SandboxService,
    create_sandbox_server,
)
from cs2rl.eval.sandbox_policy import LocalClipIndex, Stage2PolicyOverlayProvider
from cs2rl.models.policy import VisualActionPolicy, VisualActionPolicyConfig

GOOD_MATCH = "m_synth_01"
BAD_MATCH = "m_synth_bad"


@pytest.fixture(autouse=True)
def _block_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail on any non-loopback name resolution (covers sockets, urllib, requests, httpx, HF hub)."""
    real_getaddrinfo = socket.getaddrinfo

    def _loopback_only(host: Any, *args: Any, **kwargs: Any) -> Any:
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise AssertionError(f"network access attempted: {host!r}")
        return real_getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", _loopback_only)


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


def _mp4_bytes(tmp_path: Path, n_frames: int) -> bytes:
    path = tmp_path / f"clip_{n_frames}.mp4"
    with av.open(str(path), mode="w") as cont:
        st = cont.add_stream("libx264", rate=32)
        st.width = 64
        st.height = 64
        st.pix_fmt = "yuv420p"
        for i in range(n_frames):
            frame = av.VideoFrame.from_ndarray(
                np.full((64, 64, 3), (i * 7) % 255, dtype=np.uint8), format="rgb24"
            )
            for pkt in st.encode(frame):
                cont.mux(pkt)
        for pkt in st.encode():
            cont.mux(pkt)
    return path.read_bytes()


def _write_local_clips(
    cache_dir: Path, members: dict[str, bytes], rows: list[dict[str, Any]]
) -> None:
    """Write `members` into one shard tar + `.idx.json` sidecar and `rows` into `metadata/clips.parquet`."""
    shard_dir = cache_dir / "shards" / "map=de_dust2" / "match=any"
    shard_dir.mkdir(parents=True, exist_ok=True)
    tar_path = shard_dir / "000000.tar"
    src_dir = cache_dir / "_members"
    src_dir.mkdir(exist_ok=True)
    with tarfile.open(tar_path, "w") as tf:
        for name, data in members.items():
            (src_dir / name).write_bytes(data)
            tf.add(src_dir / name, arcname=name)
    with tarfile.open(tar_path, "r") as tf:
        index = {ti.name: [ti.offset_data, ti.size] for ti in tf.getmembers()}
    (shard_dir / "000000.tar.idx.json").write_text(json.dumps(index))
    (cache_dir / "metadata").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(cache_dir / "metadata" / "clips.parquet", index=False)


def _clip_row(match_id: str, pid: int, *, frame0_tick: int, num_frames: int) -> dict[str, Any]:
    return {
        "match_id": match_id,
        "round_idx": 0,
        "player_id": pid,
        "sample_key": f"{match_id}__r000_p{pid:02d}",
        "fps": 32,
        "frame0_tick": frame0_tick,
        "frame_tick_stride": 2,
        "num_frames": num_frames,
    }


def _round_ctx(cache_dir: Path, match_id: str) -> SandboxRoundContext:
    return SandboxDataStore(cache_dir=cache_dir, release="1k", tick_stride=4).load_round_context(
        match_id, 0
    )


def _wait_terminal(
    provider: Stage2PolicyOverlayProvider, ctx: SandboxRoundContext, timeout: float = 120.0
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        res = provider.compute(ctx)
        if res["status"] != "pending":
            return res
        time.sleep(0.05)
    raise AssertionError(f"overlay still pending after {timeout} s: {res}")


@pytest.fixture
def synth_cache(tmp_path: Path) -> Path:
    """Good match with POVs 0 (starts 2 steps late) and 5 (dies mid-round); bad match with a corrupt clip."""
    _write_synthetic_cached_match(tmp_path, match_id=BAD_MATCH)
    _write_synthetic_cached_match(tmp_path, match_id=GOOD_MATCH)
    good = _mp4_bytes(tmp_path, 34)
    _write_local_clips(
        tmp_path,
        {
            f"{GOOD_MATCH}__r000_p00.rgb.mp4": good,
            f"{GOOD_MATCH}__r000_p05.rgb.mp4": good,
            f"{BAD_MATCH}__r000_p00.rgb.mp4": b"\x00not an mp4\x00" * 64,
        },
        [
            _clip_row(GOOD_MATCH, 0, frame0_tick=1008, num_frames=30),
            _clip_row(GOOD_MATCH, 5, frame0_tick=1000, num_frames=34),
            _clip_row(BAD_MATCH, 0, frame0_tick=1000, num_frames=34),
        ],
    )
    return tmp_path


def test_round_without_local_clips_is_unavailable(tmp_path: Path) -> None:
    _write_synthetic_cached_match(tmp_path)
    ctx = _round_ctx(tmp_path, GOOD_MATCH)

    no_meta = Stage2PolicyOverlayProvider(_tiny_policy(), LocalClipIndex(tmp_path), device="cpu")
    res = no_meta.compute(ctx)
    assert res["status"] == "unavailable"
    assert "clips.parquet" in res["message"]

    # Clip metadata lists the round, but no local shard holds its video.
    pd.DataFrame([_clip_row(GOOD_MATCH, 0, frame0_tick=1000, num_frames=34)]).to_parquet(
        tmp_path / "metadata" / "clips.parquet", index=False
    )
    provider = Stage2PolicyOverlayProvider(_tiny_policy(), LocalClipIndex(tmp_path), device="cpu")
    t0 = time.monotonic()
    res = provider.compute(ctx)
    assert time.monotonic() - t0 < 1.0
    assert res == {
        "provider_id": "stage2_policy",
        "status": "unavailable",
        "message": "No POV video cached locally for this round",
    }


def test_policy_overlay_scores_local_povs_in_background(synth_cache: Path, tmp_path: Path) -> None:
    ctx = _round_ctx(synth_cache, GOOD_MATCH)
    er = ctx.raw_round
    k_len = len(er.ticks)
    result_dir = tmp_path / "results"
    provider = Stage2PolicyOverlayProvider(
        _tiny_policy(),
        LocalClipIndex(synth_cache),
        device="cpu",
        result_dir=result_dir,
        chunk_size=4,
        context_len=8,
    )
    try:
        first = provider.compute(ctx)
        assert first["status"] == "pending"
        assert first["progress"]["total"] == 2
        res = _wait_terminal(provider, ctx)
    finally:
        provider.close(timeout=30)

    assert res["status"] == "ready", res
    assert res["button_names"] == list(BUTTON_NAMES)
    assert set(res["players"]) == {"0", "5"}
    assert res["summary"]["povs"] == 2

    valid = np.asarray(build_round_observations(er)["valid_frames"], dtype=bool)
    gt = _extract_gt_player_actions_k10(er)
    for pid_s, pl in res["players"].items():
        pid = int(pid_s)
        series = [
            pl["yaw"],
            pl["pitch"],
            pl["human_yaw"],
            pl["human_pitch"],
            *pl["buttons"].values(),
        ]
        assert set(pl["buttons"]) == set(BUTTON_NAMES)
        assert all(len(s) == k_len for s in series)
        expected = valid[pid].copy()
        if pid == 0:
            expected[:2] = False  # clip starts at tick 1008 = step 2
        for s in series:
            assert [v is not None for v in s] == expected.tolist()
        for name in BUTTON_NAMES:
            assert all(0.0 <= v <= 1.0 for v in pl["buttons"][name] if v is not None)
        for k in np.flatnonzero(expected):
            assert pl["human_yaw"][k] == pytest.approx(round(float(gt["delta_yaw"][k, pid]), 2))
    assert not valid[5].all(), "player 5 dies mid-round, so some steps must be null"
    assert res["summary"]["frames_scored"] == int(valid[0, 2:].sum() + valid[5].sum())

    # A fresh provider serves the finished result from the on-disk cache without rescoring.
    again = Stage2PolicyOverlayProvider(
        _tiny_policy(), LocalClipIndex(synth_cache), device="cpu", result_dir=result_dir
    )
    assert again.compute(ctx) == res


def test_corrupt_clip_errors_and_worker_keeps_serving(synth_cache: Path) -> None:
    provider = Stage2PolicyOverlayProvider(
        _tiny_policy(), LocalClipIndex(synth_cache), device="cpu", chunk_size=4, context_len=8
    )
    bad_ctx = _round_ctx(synth_cache, BAD_MATCH)
    good_ctx = _round_ctx(synth_cache, GOOD_MATCH)
    try:
        assert provider.compute(bad_ctx)["status"] == "pending"
        assert provider.compute(good_ctx)["status"] == "pending"
        bad = _wait_terminal(provider, bad_ctx)
        good = _wait_terminal(provider, good_ctx)
    finally:
        provider.close(timeout=30)
    assert bad["status"] == "error"
    assert bad["message"]
    assert good["status"] == "ready"
    # Errors are terminal: asking again does not requeue.
    assert provider.compute(bad_ctx) == bad


@pytest.mark.parametrize(("chunk_size", "context_len"), [(4, 8), (3, 7), (5, 5)])
def test_fast_scoring_matches_windowed_predictor(
    tmp_path: Path, chunk_size: int, context_len: int
) -> None:
    """Encode-once + batched windows gives the same outputs as the chunked `Stage2PolicyActionPredictor`."""
    _write_synthetic_cached_match(tmp_path)
    er = _round_ctx(tmp_path, GOOD_MATCH).raw_round
    obs = build_round_observations(er)
    pid = 5
    valid = np.asarray(obs["valid_frames"], dtype=bool)[pid].copy()
    valid[1] = False  # a hole before the player dies
    k_len = valid.shape[0]
    assert k_len > context_len and not valid.all()
    policy = _tiny_policy()
    rgb = np.random.default_rng(0).integers(
        0, 256, (k_len, 3, policy.cfg.img_height, policy.cfg.img_width), dtype=np.uint8
    )
    prev = {k: v[pid] for k, v in obs["prev_action"].items()}

    provider = Stage2PolicyOverlayProvider(
        policy,
        LocalClipIndex(tmp_path),
        device="cpu",
        chunk_size=chunk_size,
        context_len=context_len,
        frame_batch=7,
    )
    yaw, pitch, probs = provider._score_pov(rgb, prev, valid)
    ref = Stage2PolicyActionPredictor(
        policy, device="cpu", chunk_size=chunk_size, context_len=context_len, use_expected_aim=True
    ).predict(
        {
            "rgb": rgb[None],
            "prev_action": {k: v[pid : pid + 1] for k, v in obs["prev_action"].items()},
            "valid_frames": valid[None],
        }
    )
    np.testing.assert_allclose(yaw, ref.delta_yaw[0], atol=1e-4)
    np.testing.assert_allclose(pitch, ref.delta_pitch[0], atol=1e-4)
    np.testing.assert_allclose(probs, ref.button_probs[0], atol=1e-5)


def test_out_of_memory_halves_frame_batch_and_rescores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy = _tiny_policy()
    provider = Stage2PolicyOverlayProvider(
        policy, LocalClipIndex(tmp_path), device="cpu", frame_batch=16
    )
    rgb = np.random.default_rng(1).integers(
        0, 256, (13, 3, policy.cfg.img_height, policy.cfg.img_width), dtype=np.uint8
    )
    expected = provider._encode_frames(rgb)

    real_encode = policy.encode_frames

    def limited(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.shape[0] > 4:
            raise RuntimeError("MPS backend out of memory (MPS allocated: 1 GB)")
        return real_encode(x)

    monkeypatch.setattr(policy, "encode_frames", limited)
    torch.testing.assert_close(provider._encode_frames(rgb), expected)
    assert provider.frame_batch == 4

    monkeypatch.setattr(
        policy, "encode_frames", lambda x: (_ for _ in ()).throw(RuntimeError("shape mismatch"))
    )
    with pytest.raises(RuntimeError, match="shape mismatch"):
        provider._encode_frames(rgb)
    assert provider.frame_batch == 4


class _SwitchableOverlay:
    provider_id = "switchable"
    label = "Switchable"
    kind = "policy"
    enabled_by_default = True

    def __init__(self) -> None:
        self.status = "pending"

    def capabilities(self) -> dict[str, Any]:
        return {"provider_id": self.provider_id}

    def compute(self, round_ctx: SandboxRoundContext) -> dict[str, Any]:
        if self.status == "pending":
            return {"status": "pending", "progress": {"done": 0, "total": 1}, "message": "busy"}
        return {"status": self.status, "players": {}}


def test_round_payload_not_cached_while_pending_and_overlay_endpoint(tmp_path: Path) -> None:
    _write_synthetic_cached_match(tmp_path)
    overlay = _SwitchableOverlay()
    registry = SandboxProviderRegistry()
    registry.register_overlay(overlay)
    registry.register_rollout(RecordedReplayRolloutProvider())
    service = SandboxService(
        SandboxDataStore(cache_dir=tmp_path, release="1k", tick_stride=4), registry
    )

    assert service.get_round_payload(GOOD_MATCH, 0)["overlays"]["switchable"]["status"] == "pending"
    overlay.status = "ready"
    assert service.get_round_payload(GOOD_MATCH, 0)["overlays"]["switchable"]["status"] == "ready"
    overlay.status = "error"  # the ready payload is now cached
    assert service.get_round_payload(GOOD_MATCH, 0)["overlays"]["switchable"]["status"] == "ready"

    server = create_sandbox_server(service, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    # The network guard blocks name resolution; the loopback IP literal needs none.
    base = f"http://127.0.0.1:{server.server_port}/api/matches/{GOOD_MATCH}/rounds/0/overlays"
    try:
        with urllib.request.urlopen(f"{base}/switchable", timeout=10) as resp:
            assert resp.status == 200
            assert json.loads(resp.read())["status"] == "error"
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"{base}/nope", timeout=10)
        assert exc_info.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)
