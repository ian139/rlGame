"""Contract tests for scripts/record_eval_reel.py: shared eval decoder and HUD status pills."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from cs2rl.live import ppo
from cs2rl.models.action_space import BUTTON_NAMES

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "record_eval_reel.py"


@pytest.fixture(scope="module")
def reel():
    spec = importlib.util.spec_from_file_location("record_eval_reel", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["record_eval_reel"] = mod
    spec.loader.exec_module(mod)
    yield mod
    sys.modules.pop("record_eval_reel", None)


def _outputs(seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    n_btn = len(BUTTON_NAMES)
    logits = torch.randn(1, n_btn, generator=g) * 3.0
    # Every masked combat button strongly "on", fire just above the 0.35 threshold.
    for idx in ppo._COMBAT_MASKED_BTN_INDICES:
        logits[0, idx] = 8.0
    logits[0, BUTTON_NAMES.index("fire")] = float(np.log(0.4 / 0.6))
    return {
        "pitch_logits": torch.randn(1, 9, generator=g),
        "yaw_logits": torch.randn(1, 15, generator=g),
        "button_logits": logits,
        "weapon_logits": torch.randn(1, 5, generator=g),
    }


def _args(reel, *extra: str) -> argparse.Namespace:
    argv = ["record_eval_reel.py", "--checkpoint", "x.pt", *extra]
    old, sys.argv = sys.argv, argv
    try:
        return reel.parse_args()
    finally:
        sys.argv = old


def test_default_decode_matches_ppo_eval_decoder(reel):
    out = _outputs()
    args = _args(reel)
    assert args.deterministic_aim and args.mask_combat_only and not args.stochastic_buttons
    assert args.fire_threshold == ppo.EVAL_FIRE_THRESHOLD

    got = reel.decode_reel_action(out, args)
    ref = ppo.decode_eval_action(out, fire_threshold=ppo.EVAL_FIRE_THRESHOLD)

    assert got["pitch_bin"] == int(ref["pitch_bin"][0])
    assert got["yaw_bin"] == int(ref["yaw_bin"][0])
    assert got["weapon_class"] == int(ref["weapon_class"][0]) == 0
    np.testing.assert_array_equal(got["buttons"], ref["buttons"][0].numpy())
    for idx in ppo._COMBAT_MASKED_BTN_INDICES:
        assert got["buttons"][idx] == 0.0
    assert got["buttons"][BUTTON_NAMES.index("fire")] == 1.0


def test_stochastic_buttons_still_use_ppo_combat_mask(reel):
    args = _args(reel, "--stochastic-buttons")
    for seed in range(8):
        got = reel.decode_reel_action(_outputs(seed), args)
        assert got["weapon_class"] == 0
        for idx in ppo._COMBAT_MASKED_BTN_INDICES:
            assert got["buttons"][idx] == 0.0


def _render(reel, *, enemy_los: bool, on_target: bool) -> np.ndarray:
    r = reel.HighlightReelRenderer(
        checkpoint_label="test/best", mode_label="STUDENT · DET", fps=16.0, fire_threshold=0.35
    )
    return r.render_frame(
        rgb_raw=np.full((252, 448, 3), 90, dtype=np.uint8),
        duel_idx=1,
        duel_total=2,
        scenario_name="dust2_a_long_duel_ct",
        ep_time_s=1.0,
        ep_max_s=18.0,
        heatmap=None,
        hm_peak=0.0,
        hm_peak_yx=None,
        e_yaw=0.0,
        e_pitch=0.0,
        fire_p=0.1,
        enemy_los=enemy_los,
        on_target=on_target,
        buttons=np.zeros(len(BUTTON_NAMES), dtype=np.float32),
        running_dmg_per_ep=0.0,
        running_kills_total=0,
        running_kills_per_ep=0.0,
        running_win_rate=None,
    )


@pytest.mark.parametrize(
    ("rect", "colour", "flag"),
    [
        ((1356, 445, 1464, 475), "C_AMBER", "enemy_los"),
        ((1472, 445, 1580, 475), "C_GREEN", "on_target"),
    ],
)
def test_status_pills_follow_game_truth_flags(reel, rect, colour, flag):
    x0, y0, x1, y1 = rect
    px = (x0 + 30 + x1) // 2, (y0 + y1) // 2  # inside the pill, right of the dot

    def fill_frac(frame: np.ndarray) -> float:
        patch = frame[y0 + 6 : y1 - 6, x0 + 30 : x1 - 10].astype(int)
        target = np.array(getattr(reel, colour))
        return float((np.abs(patch - target).sum(axis=-1) < 30).mean())

    on = _render(reel, **{"enemy_los": False, "on_target": False, flag: True})
    off = _render(reel, enemy_los=False, on_target=False)
    assert fill_frac(on) > 0.4, px
    assert fill_frac(off) < 0.05


def test_enemy_los_reads_server_visibility(reel):
    class Vis:
        enemy_los = True
        crosshair_on_enemy = False

    assert reel._enemy_los({"live_vis_targets": Vis()}) is True
    assert reel._on_target({"live_vis_targets": Vis()}) is False
    assert reel._enemy_los({}) is False


def test_expected_aim_mode_matches_ppo_eval_decoder(reel):
    args = _args(reel, "--aim-mode", "expected", "--fire-threshold", "0.8")
    for seed in range(4):
        out = _outputs(seed)
        pc = torch.linspace(-20.0, 20.0, out["pitch_logits"].shape[-1])
        yc = torch.linspace(-30.0, 30.0, out["yaw_logits"].shape[-1])
        got = reel.decode_reel_action(out, args, pc, yc)
        ref = ppo.decode_eval_action(
            out, fire_threshold=0.8, aim_mode="expected", pitch_centers=pc, yaw_centers=yc
        )
        assert got["pitch_bin"] == int(ref["pitch_bin"][0])
        assert got["yaw_bin"] == int(ref["yaw_bin"][0])
        np.testing.assert_array_equal(got["buttons"], ref["buttons"][0].numpy())
