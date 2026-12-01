"""Tests for factorized CS2 action space binning, masking, AWR clipping, and standalone imports."""

import subprocess
import sys

import numpy as np
import torch

from cs2rl.data.schema import NUM_BUTTONS
from cs2rl.models.action_space import ActionSpace, ActionSpaceConfig


def test_standalone_action_space_import_has_no_circular_import():
    proc = subprocess.run(
        [sys.executable, "-c", "from cs2rl.models.action_space import ActionSpace; assert ActionSpace()"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Circular import regression:\n{proc.stderr}"


def test_mu_law_default_90deg_yaw_and_micro_aim_precision():
    space = ActionSpace()
    assert space.config.max_yaw_deg == 90.0
    assert space.config.mu_yaw == 80.0
    assert int(space.quantize_pitch(np.array([0.0]))[0]) == 32
    assert int(space.quantize_yaw(np.array([0.0]))[0]) == 32
    assert float(space.dequantize_pitch(np.array([32]))[0]) == 0.0

    # Micro-aiming near 0 degrees preserves fine resolution (< 0.25 deg) while large flicks don't clip at 45 deg.
    small_angles = np.array([-0.5, -0.1, 0.0, 0.1, 0.5, 1.0], dtype=np.float32)
    dq = space.dequantize_yaw(space.quantize_yaw(small_angles))
    assert np.max(np.abs(dq - small_angles)) < 0.25

    flick = np.array([70.0, -75.0], dtype=np.float32)
    q_flick = space.quantize_yaw(flick)
    assert q_flick[0] < 64 and q_flick[1] > 0  # not saturated at boundary

    weird = np.array([np.nan, -180.0, 180.0], dtype=np.float32)
    q_weird = space.quantize_yaw(weird)
    assert int(q_weird[0]) == 32
    assert int(q_weird[1]) == 0
    assert int(q_weird[2]) == 64


def test_weapon_select_encoding_includes_mp7_and_knife_skins():
    space = ActionSpace(ActionSpaceConfig())
    ids = np.array([0, 7, 9, 33, 507, 999], dtype=np.uint16)  # noop, ak47, awp, mp7, karambit, unknown
    cls = space.encode_weapon_select(ids)
    assert cls[0] == 0
    assert cls[1] == 1
    assert cls[3] < space.config.num_weapon_classes - 1  # mp7 mapped to canonical class, not OTHER
    assert cls[4] == space.encode_weapon_select(np.array([42]))[0]  # karambit -> knife
    assert cls[5] == space.config.num_weapon_classes - 1
    decoded = space.decode_weapon_select(cls)
    assert int(decoded[3]) == 33


def test_action_loss_masks_invalid_frames_clips_awr_and_reports_ess():
    space = ActionSpace()
    b, v, t = 2, 3, 4
    preds = {
        "pitch_logits": torch.randn(b, v, t, space.config.pitch_bins, requires_grad=True),
        "yaw_logits": torch.randn(b, v, t, space.config.yaw_bins, requires_grad=True),
        "button_logits": torch.randn(b, v, t, NUM_BUTTONS, requires_grad=True),
        "weapon_logits": torch.randn(b, v, t, space.config.num_weapon_classes, requires_grad=True),
    }
    targets = {
        "pitch_bin": torch.randint(0, space.config.pitch_bins, (b, v, t)),
        "yaw_bin": torch.randint(0, space.config.yaw_bins, (b, v, t)),
        "buttons": torch.randint(0, 2, (b, v, t, NUM_BUTTONS)).float(),
        "weapon_class": torch.randint(0, space.config.num_weapon_classes, (b, v, t)),
    }
    valid = torch.ones((b, v, t), dtype=torch.bool)
    valid[0, 1, 2:] = False
    weights = torch.ones((b, v, t))
    weights[0, 0, 0] = 1000.0  # should be clipped at max_sample_weight=20.0

    out = space.compute_loss(
        preds,
        targets,
        valid_mask=valid,
        sample_weights=weights,
        max_sample_weight=20.0,
        bc_anchor_alpha=0.1,
    )
    out["loss"].backward()
    assert torch.isfinite(out["loss"])
    assert 0.0 < float(out["ess_ratio"].item()) < 1.0
    assert preds["pitch_logits"].grad[0, 1, 2:].abs().max().item() == 0.0
    assert preds["pitch_logits"].grad[0, 0, 0].abs().max().item() > 0.0
