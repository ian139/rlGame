"""Perception model: coordinate conversions, target/decode round-trip, ignore zones, forward + loss."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from cs2rl.models.perception import (
    PerceptionConfig,
    PerceptionNet,
    angles_to_uv,
    build_targets,
    decode,
    perception_loss,
    uv_to_angles,
)


@pytest.mark.parametrize("p00,p11", [(0.75, 1.333334), (2.06, 3.66)])
def test_angles_uv_roundtrip(p00: float, p11: float) -> None:
    yaw = np.array([0.0, 7.5, -20.0, 0.3])
    pitch = np.array([0.0, -4.0, 10.0, 0.7])
    u, v = angles_to_uv(yaw, pitch, p00, p11)
    assert u[1] < 0.5 and v[1] < 0.5  # left and up of centre
    y2, p2 = uv_to_angles(u, v, p00, p11)
    assert y2 == pytest.approx(yaw, abs=1e-9) and p2 == pytest.approx(pitch, abs=1e-9)


def test_targets_decode_roundtrip_and_ignore() -> None:
    grid = (36, 64)
    yaw = torch.tensor([[3.2, -11.7, 25.0]])
    pitch = torch.tensor([[-1.1, 2.4, 0.0]])
    p00, p11 = 0.75, 1.333334
    u, v = angles_to_uv(yaw.numpy(), pitch.numpy(), p00, p11)
    u, v = torch.tensor(u, dtype=torch.float32), torch.tensor(v, dtype=torch.float32)
    pos = torch.tensor([[True, True, False]])
    ignore = torch.tensor([[False, False, True]])
    dist = torch.tensor([[650.0, 1800.0, 900.0]])
    height = torch.tensor([[-3.0, 12.0, 0.0]])
    tg = build_targets(u, v, pos, ignore, dist, height, grid, sigma=1.0, ignore_radius=2)
    assert tg["heat"].shape == (1, *grid) and tg["heat"].max() == pytest.approx(1.0)
    # The ignored enemy's neighbourhood carries no weight; the positives' peaks always do.
    assert tg["weight"][0, tg["iy"][0, 2], tg["ix"][0, 2]] == 0
    assert tg["weight"][0, tg["iy"][0, 0], tg["ix"][0, 0]] == 1

    # Perfect maps decode back to the targets.
    score = torch.full((1, *grid), -10.0)
    offset = torch.zeros((1, 2, *grid))
    log_dist = torch.zeros((1, *grid))
    hgt = torch.zeros((1, *grid))
    for s in (0, 1):
        iy, ix = tg["iy"][0, s], tg["ix"][0, s]
        score[0, iy, ix] = 5.0
        offset[0, :, iy, ix] = tg["off"][0, s]
        log_dist[0, iy, ix] = tg["log_dist"][0, s]
        hgt[0, iy, ix] = tg["height"][0, s]
    det = decode({"score": score, "offset": offset, "log_dist": log_dist, "height": hgt}, max_det=5, min_score=0.5)[0]
    assert len(det["score"]) == 2
    dy, dp = uv_to_angles(det["u"], det["v"], p00, p11)
    got = sorted(zip(dy, dp, det["dist"], det["height"]))
    want = sorted(zip(yaw[0, :2].tolist(), pitch[0, :2].tolist(), [650.0, 1800.0], [-3.0, 12.0]))
    for g, w in zip(got, want):
        assert g[0] == pytest.approx(w[0], abs=0.05) and g[1] == pytest.approx(w[1], abs=0.05)
        assert g[2] == pytest.approx(w[2], rel=1e-3) and g[3] == pytest.approx(w[3], abs=1e-3)


def test_forward_and_loss_backprop() -> None:
    torch.manual_seed(0)
    net = PerceptionNet(PerceptionConfig(pretrained=False))
    rgb = torch.randint(0, 255, (2, 3, 252, 448), dtype=torch.uint8)
    out = net(rgb)
    assert out["score"].shape == (2, 36, 64) and out["offset"].shape == (2, 2, 36, 64)
    u = torch.tensor([[0.4, 0.6], [0.5, 0.1]])
    v = torch.tensor([[0.5, 0.4], [0.5, 0.9]])
    tg = build_targets(
        u, v, torch.tensor([[True, False], [True, True]]), torch.zeros(2, 2, dtype=torch.bool),
        torch.full((2, 2), 800.0), torch.zeros(2, 2), net.out_grid, sigma=1.0, ignore_radius=2,
    )
    losses = perception_loss(out, tg)
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()
    assert net.head_score.weight.grad is not None and net.head_score.weight.grad.abs().sum() > 0


def test_enemy_centred_crop_covers_the_enemy_frame() -> None:
    from collections import OrderedDict

    from cs2rl.data.perception_dataset import PerceptionShardDataset

    ds = object.__new__(PerceptionShardDataset)
    ds.crop_steps, ds.enemy_crop_prob, ds._pcache_n = 8, 1.0, 4
    t_len, enemy_step = 128, 77
    in_view = np.zeros((2, t_len, 10), bool)
    is_enemy = np.zeros((2, t_len, 10), bool)
    in_view[0, enemy_step, 3] = is_enemy[0, enemy_step, 3] = True
    in_view[1, 10, 4] = True  # a teammate only: not a reason to move the crop
    ds._pcache = OrderedDict(s0={"in_view": in_view, "is_enemy": is_enemy})
    max_off = t_len - ds.crop_steps
    for _ in range(50):
        t0 = min(max(ds._adjust_crop_t0({"shard_dir": "s0"}, 0, 5, max_off), 0), max_off)
        assert t0 <= enemy_step < t0 + ds.crop_steps
    assert ds._adjust_crop_t0({"shard_dir": "s0"}, 1, 5, max_off) == 5
    ds.enemy_crop_prob = 0.0
    assert ds._adjust_crop_t0({"shard_dir": "s0"}, 0, 5, max_off) == 5


def test_label_rules() -> None:
    from cs2rl.data.perception_dataset import label_targets

    # Slots: agreed, sim only, dataset only, smoked, far edge sliver, near edge point, teammate in view.
    enemy = np.array([1, 1, 1, 1, 1, 1, 0], bool)
    sim_in = np.array([1, 1, 0, 1, 1, 1, 1], bool)
    ds_vis = np.array([1, 0, 1, 1, 0, 0, 0], bool)
    smoke = np.array([0, 0, 0, 1, 0, 0, 0], bool)
    kind = np.array([0, 1, 0, 0, 3, 3, 0], np.int8)
    dist = np.array([800, 900, 700, 600, 2400, 900, 500], np.float32)
    pos, ign = label_targets("sim", enemy, sim_in, ds_vis, smoke, kind, dist)
    assert pos.tolist() == [True, True, False, False, False, True, False]
    assert ign.tolist() == [False, False, True, True, True, False, False]
    pos, ign = label_targets("agree", enemy, sim_in, ds_vis, smoke, kind, dist)
    assert pos.tolist() == [True, False, False, False, False, False, False]
    assert ign.tolist() == [False, True, True, True, True, True, False]
    with pytest.raises(ValueError):
        label_targets("both", enemy, sim_in, ds_vis, smoke, kind, dist)


def test_live_keep_mask_and_negative_loss() -> None:
    import numpy as np
    import torch

    from cs2rl.models.perception import live_keep_mask, negative_loss

    heat = np.zeros((2, 18, 32), np.float32)
    heat[0, 9, 16] = 0.7  # one enemy cell -> out-grid cells 18-19 x 32-33, dilated by 2
    keep = live_keep_mask(heat, (36, 64), dilate=2)
    assert keep.shape == (2, 36, 64) and keep[1].all()
    assert not keep[0, 16:22, 30:36].any() and keep[0, 15, 32] and keep[0, 22, 32] and keep[0, 18, 29]
    logits = torch.full((2, 36, 64), -2.0, requires_grad=True)
    loss = negative_loss(logits, torch.from_numpy(keep))
    p = torch.sigmoid(torch.tensor(-2.0))
    expected = -(p**2) * torch.log(1 - p) * float(keep.sum()) / 2
    assert torch.isclose(loss, expected)
    loss.backward()
    assert (logits.grad[0, 18, 32] == 0) and (logits.grad[1, 18, 32] > 0)  # ignored near the enemy, pushed down elsewhere
