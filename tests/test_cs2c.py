"""cs2.c harness pieces that run without a GPU: action mapping, render yaml, visual randomisation."""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch

from cs2rl.cs2c.actions import BTN_ATTACK, BTN_ATTACK2, BTN_DUCK, BTN_JUMP, BTN_USE, ActionMapper
from cs2rl.cs2c.env import FOV_16_9, CS2CEnvConfig, render_yaml
from cs2rl.cs2c.visual import VisualRandomConfig, VisualRandomizer, _gaussian_blur, jpeg_round_trip
from cs2rl.data.schema import BUTTON_NAMES


def _buttons(*names: str) -> torch.Tensor:
    b = torch.zeros(1, len(BUTTON_NAMES))
    for n in names:
        b[0, BUTTON_NAMES.index(n)] = 1.0
    return b


def test_movement_buttons_and_view_map_to_cs2c_rows() -> None:
    m = ActionMapper()
    pc, yc = m.pitch_centers, m.yaw_centers
    p_bin, y_bin = int(torch.argmax(pc)), int(torch.argmin(yc))
    row = m(torch.tensor([p_bin]), torch.tensor([y_bin]), _buttons("forward", "left", "fire", "duck", "jump", "rightclick", "use", "inspect"))[0]
    assert row[0] == 1.0 and row[1] == -1.0  # forward, strafe left
    assert row[2] == -yc[y_bin] and row[3] == pc[p_bin]  # cs2.c yaw positive = right
    assert int(row[4]) == BTN_ATTACK | BTN_DUCK | BTN_JUMP | BTN_ATTACK2 | BTN_USE  # inspect dropped
    assert row[5] == 0.0  # weapon switch: no-op
    both = m(torch.tensor([0]), torch.tensor([0]), _buttons("forward", "back", "left", "right"))[0]
    assert both[0] == 0.0 and both[1] == 0.0


def test_render_yaml_keeps_the_create_size_and_capture_fov() -> None:
    y = render_yaml(CS2CEnvConfig(lib_path="x", map_path="y", width=448, height=252, backend="optix"))
    assert "width: 448" in y and "height: 252" in y and f"fov_deg: {FOV_16_9}" in y and "backend: optix" in y


def test_randomizer_is_identity_when_off_and_blur_sigma_zero_is_identity() -> None:
    rgb = torch.randint(0, 256, (3, 8, 10, 3), dtype=torch.uint8)
    vr = VisualRandomizer(3, VisualRandomConfig(), device="cpu")
    assert torch.equal(vr(rgb), rgb)
    x = rgb.permute(0, 3, 1, 2).float()
    assert torch.allclose(_gaussian_blur(x, torch.zeros(3)), x)
    blurred = _gaussian_blur(x, torch.tensor([0.0, 2.0, 0.0]))
    assert torch.allclose(blurred[0], x[0]) and not torch.allclose(blurred[1], x[1])


def test_randomizer_changes_frames_and_resamples_only_done_envs() -> None:
    rgb = torch.full((2, 8, 8, 3), 128, dtype=torch.uint8)
    vr = VisualRandomizer(2, VisualRandomConfig(brightness=0.5, noise_std_max=5.0), device="cpu", seed=1)
    before = {k: v.clone() for k, v in vr.params.items()}
    assert not torch.equal(vr(rgb), rgb)
    vr.resample(torch.tensor([True, False]))
    assert vr.params["bright"][1] == before["bright"][1] and vr.params["bright"][0] != before["bright"][0]


def test_cpu_jpeg_round_trip_matches_the_deploy_path() -> None:
    from cs2rl.live.ppo import jpeg_round_trip as deploy

    rgb = torch.randint(0, 256, (2, 16, 24, 3), dtype=torch.uint8)
    out = jpeg_round_trip(rgb, 50)
    assert np.array_equal(out[1].numpy(), deploy(rgb[1].numpy(), 50))
    assert jpeg_round_trip(rgb, None) is rgb


def test_env_requires_the_library() -> None:
    from cs2rl.cs2c.env import CS2CVecEnv

    with pytest.raises(OSError):
        CS2CVecEnv(CS2CEnvConfig(lib_path="/nonexistent/libcs2.so", map_path="x"), device="cpu")


def test_scenario_table_puts_the_agent_first_and_converts_teams_and_lengths() -> None:
    from cs2rl.cs2c.env import scenario_table
    from cs2rl.live.scenarios import CombatScenario, SpawnPoint

    sc = CombatScenario(
        "t", "skirmish", "de_dust2", "CT",
        (SpawnPoint("T", (1, 2, 3), 10.0), SpawnPoint("CT", (4, 5, 6), 20.0, pitch=-5.0), SpawnPoint("CT", (7, 8, 9), 30.0)),
        max_steps=288,
    )  # fmt: skip
    spawns, meta = scenario_table([sc])
    assert meta.tolist() == [[3, 288 * 4]]
    assert spawns[0, :, 0].tolist() == [1.0, 1.0, 0.0]  # CT agent, CT mate, T enemy
    assert spawns[0, 0].tolist() == [1.0, 4.0, 5.0, 6.0, 20.0, -5.0]


def test_anchor_windows_stop_at_the_chunk_start() -> None:
    from cs2rl.cs2c.anchor import CTX, windows

    feats = torch.arange(40, dtype=torch.float16).view(20, 2)  # frame i has features (2i, 2i+1)
    win, valid = windows(feats, torch.tensor([12, 3]), torch.tensor([10, 0]))
    assert win.shape == (2, CTX, 2)
    assert valid[0].sum() == 3 and valid[0, -3:].all()  # frames 10, 11, 12 only
    assert win[0, -1].tolist() == [24.0, 25.0] and not win[0, : CTX - 3].any()
    assert valid[1].sum() == 4


def test_anchor_losses_kl_zero_at_v2_and_nofire_only_on_no_enemy() -> None:
    from cs2rl.cs2c.anchor import FIRE, anchor_losses

    g = torch.Generator().manual_seed(0)
    outs = {"pitch_logits": torch.randn(4, 9, generator=g), "yaw_logits": torch.randn(4, 11, generator=g),
            "button_logits": torch.randn(4, 12, generator=g), "weapon_logits": torch.randn(4, 5, generator=g)}  # fmt: skip
    b = {f"v2_{k}": v.clone() for k, v in outs.items()}
    b["enemy"] = torch.tensor([True, True, False, False])
    kl, nf, fkl = anchor_losses(outs, b)
    assert float(kl) == pytest.approx(0.0, abs=1e-5) and float(fkl) == pytest.approx(0.0, abs=1e-5)
    fire = outs["button_logits"][2:, FIRE]
    assert float(nf) == pytest.approx(float(torch.nn.functional.softplus(fire).mean()), rel=1e-5)
    # nofire_v2_max: only no-enemy windows where v2 is confident it should not fire
    b["v2_button_logits"][2, FIRE], b["v2_button_logits"][3, FIRE] = -5.0, 2.0
    _, nf_conf, _ = anchor_losses(outs, b, nofire_v2_max=0.1)
    assert float(nf_conf) == pytest.approx(float(torch.nn.functional.softplus(fire[0])), rel=1e-5)
    # fire_kl_vis: only the fire head, only on enemy windows
    moved = {k: v.clone() for k, v in outs.items()}
    moved["button_logits"][0, FIRE] -= 3.0
    _, _, fkl = anchor_losses(moved, b)
    assert float(fkl) > 0.0
    moved = {k: v.clone() for k, v in outs.items()}
    moved["button_logits"][2, FIRE] -= 3.0  # a no-enemy window
    assert float(anchor_losses(moved, b)[2]) == pytest.approx(0.0, abs=1e-5)
    b["enemy"] = torch.ones(4, dtype=torch.bool)
    assert float(anchor_losses(outs, b)[1]) == 0.0


def test_behaviour_measures_reaction_first_hit_peeks_and_aim() -> None:
    from cs2rl.cs2c.episodes import _FIRE, Behaviour, summarize_behaviour

    n = 2
    beh = Behaviour(n, torch.device("cpu"))
    live = torch.ones(n, dtype=torch.bool)
    for t in range(8):
        pre = torch.zeros(n, 32)
        pre[:, 19] = 0.5  # enemy 1000 u away
        if t in (2, 3, 4, 6):  # env 0: LOS from step 2, lost at 5, regained at 6 (two peeks)
            pre[0, 22] = 1.0
            pre[0, 20] = 3.0 / 180.0
        pre[0, 3] = 0.5  # 160 u/s
        btn = torch.zeros(n, 12)
        if t >= 3:
            btn[0, _FIRE] = 1.0
        beh.pre(pre, btn, t, live)
        post = torch.zeros(n, 32)
        post[0, 15] = {4: 1.0, 5: 0.9, 6: 1.0}.get(t, 0.0)  # hit marker rises at 4 and 6
        beh.post(post, t, live & torch.tensor([t < 7, True]))
    e0, e1 = beh.episodes()
    assert (e0["first_los"], e0["first_fire_los"], e0["first_hit"]) == (2.0, 3.0, 4.0)
    assert e0["n_peeks"] == 2 and e0["n_hits"] == 2 and e0["dist_hit"] == 1000.0
    assert e0["n_fire"] == 5 and e0["n_fire_los"] == 3 and e0["n_still_fire"] == 0
    assert e1["first_los"] == -1 and e1["n_fire"] == 0
    s = summarize_behaviour([e0, e1])
    assert s["reaction_steps_p50"] == 1.0 and s["los_ever_frac"] == 0.5
    assert abs(s["aim_err_fire_mean_deg"] - 3.0) < 1e-4 and abs(s["speed_fire_mean"] - 160.0) < 1e-3


def test_mixed_scenario_table_pads_and_weights_the_bank(tmp_path) -> None:
    from cs2rl.cs2c.env import HELDOUT_SCENARIO_NAMES, mixed_scenario_table
    from cs2rl.live.scenarios import EVAL_SET_V2_1_SCENARIO_NAMES, resolve_scenarios

    assert not set(HELDOUT_SCENARIO_NAMES) & set(EVAL_SET_V2_1_SCENARIO_NAMES)
    bank = list(resolve_scenarios(list(EVAL_SET_V2_1_SCENARIO_NAMES)))
    s0, m0 = mixed_scenario_table(bank, None, 0.3)
    assert len(m0) == len(bank)
    real = np.zeros((700, 10, 6), dtype=np.float32)
    real[:, :, 1] = 7.0
    np.savez(tmp_path / "real.npz", spawns=real, meta=np.tile(np.array([[10, 640]], dtype=np.int32), (700, 1)))
    s, m = mixed_scenario_table(bank, str(tmp_path / "real.npz"), 0.3)
    assert s.shape[1:] == (10, 6) and len(s) == len(m)
    bank_rows = len(m) - 700
    assert bank_rows % len(bank) == 0 and abs(bank_rows / len(m) - 0.3) < 0.02
    assert np.array_equal(s[: len(bank), : s0.shape[1]], s0) and not s[: len(bank), s0.shape[1] :].any()
    assert (s[bank_rows:, :, 1] == 7.0).all()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
def test_jpeg_round_trip_on_mps_matches_the_cpu_path_and_stays_on_mps() -> None:
    rgb = torch.randint(0, 256, (3, 16, 24, 3), dtype=torch.uint8)
    out = jpeg_round_trip(rgb.to("mps"), 50)
    assert out.device.type == "mps" and torch.equal(out.cpu(), jpeg_round_trip(rgb, 50))


@pytest.mark.skipif(
    not (os.environ.get("CS2C_METAL_LIB") and os.environ.get("CS2C_MAP")),
    reason="set CS2C_METAL_LIB (cs2.c-metal out/bin/libcs2.dylib) and CS2C_MAP (a .cs2map)",
)
def test_metal_env_uses_shared_buffers_and_returns_frames_on_the_device() -> None:
    from cs2rl.cs2c.env import CS2CVecEnv

    cfg = CS2CEnvConfig(lib_path=os.environ["CS2C_METAL_LIB"], map_path=os.environ["CS2C_MAP"], num_envs=4, width=96, height=54)
    env = CS2CVecEnv(cfg, device="cpu")
    try:
        assert env.shared and env.lib.cs2_wm_api_version() == 4
        obs = env.reset(seed=1)
        assert obs["rgb"].data_ptr() == env._shared_ptrs[1]  # the shared buffer itself, no copy
        assert obs["rgb"].float().std() > 10
        yaw0 = torch.rad2deg(torch.atan2(obs["legal"][:, 6], obs["legal"][:, 7])).clone()
        a = torch.zeros((4, 6))
        a[:, 2] = 10.0
        o = env.step(a)
        dyaw = (torch.rad2deg(torch.atan2(o["legal"][:, 6], o["legal"][:, 7])) - yaw0 + 180) % 360 - 180
        assert torch.allclose(dyaw[o["done"] == 0], torch.tensor(-10.0), atol=0.5)
        assert len(env.read_states()) == 4 * env.lib.cs2_wm_env_state_bytes()
    finally:
        env.close()
    if torch.backends.mps.is_available():
        env = CS2CVecEnv(cfg, device="mps")
        try:
            o = env.step(torch.zeros((4, 6), device="mps"))
            assert all(v.device.type == "mps" for v in o.values()) and o["rgb"].shape == (4, 54, 96, 3)
        finally:
            env.close()
