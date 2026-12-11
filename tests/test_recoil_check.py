"""Recoil check helpers: spray modes, impact angles, per-shot grouping, corrected pull."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "recoil_check.py"
_SPEC = importlib.util.spec_from_file_location("recoil_check", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mod)

CENTERS = np.array([-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.5, 4.0])


def test_teacher_mode_bursts_and_pulls_down_within_burst() -> None:
    acts = [mod.mode_action("teacher", k, burst_on=3, burst_off=2, recoil=0.8, pitch_centers=CENTERS) for k in range(6)]
    assert [a[0] for a in acts] == [True, True, True, False, False, True]
    # 0.8 snaps to 1.0, 1.6 to 1.5; a new burst starts without pull.
    assert [a[1] for a in acts] == [0.0, 1.0, 1.5, 0.0, 0.0, 0.0]


def test_none_and_ramp_modes() -> None:
    assert mod.mode_action("none", 7, burst_on=3, burst_off=2, recoil=0.8, pitch_centers=CENTERS) == (True, 0.0)
    fire, dp = mod.mode_action("ramp", 4, burst_on=3, burst_off=2, recoil=0.8, pitch_centers=CENTERS)
    assert fire and dp == 2.5  # 3.2 snaps to 2.5 (nearest of 2.5 / 4.0)


def test_impact_angles_pitch_down_positive() -> None:
    p, y = mod.impact_angles([0.0, 0.0, 64.0], [100.0, 0.0, 0.0])
    assert p == pytest.approx(math.degrees(math.atan2(64.0, 100.0)))
    assert y == pytest.approx(0.0)
    p, y = mod.impact_angles([0.0, 0.0, 0.0], [0.0, 50.0, 50.0])
    assert p == pytest.approx(-45.0)
    assert y == pytest.approx(90.0)


def _ev(tick: int, pos: list[float], slot: int = 3) -> dict:
    return {"event": "bullet_impact", "tick": tick, "player_slot": slot, "pos": pos,
            "eye_pos": [0.0, 0.0, 0.0], "angles": [0.0, 0.0]}


def test_shots_keep_nearest_impact_per_tick_and_ego_only() -> None:
    events = [
        (0, _ev(10, [100.0, 0.0, 0.0])),
        (0, _ev(10, [300.0, 0.0, 0.0])),  # penetration exit, same bullet
        (1, _ev(14, [100.0, 0.0, 10.0])),
        (1, _ev(14, [100.0, 0.0, 10.0], slot=5)),  # another player
        (1, {"event": "player_hurt", "tick": 14}),
    ]
    shots = mod.shots_from_events(events, ego_slot=3, eye0=(0.0, 0.0))
    assert [s["tick"] for s in shots] == [10, 14]
    assert shots[0]["impact_dp"] == pytest.approx(0.0)
    assert shots[1]["impact_dp"] == pytest.approx(-math.degrees(math.atan2(10.0, 100.0)))
    assert shots[1]["step"] == 1


def test_summarize_corrected_pull_cancels_mean_pattern() -> None:
    def shot(step: int, dp: float, dy: float) -> dict:
        return {"tick": step * 4, "step": step, "impact_dp": dp, "impact_dy": dy, "eye_dp": 0.0, "eye_dy": 0.0}

    reps = [[shot(5, 0.0, 0.0), shot(6, -1.0, 0.2), shot(7, -3.0, 0.4)],
            [shot(5, 0.0, 0.0), shot(6, -1.2, 0.0), shot(7, -2.8, 0.2)]]
    runs = [{"weapon": "ak47", "mode": "none", "shots": s} for s in reps]
    out = mod.summarize(runs)["ak47/none"]
    pull = out["corrected_pull_per_step"]
    assert [p["phase"] for p in pull] == [0, 1, 2]
    # Recoil climbs (negative pitch); the pull is down (positive) by the step-to-step climb.
    assert [p["pitch"] for p in pull] == pytest.approx([0.0, 1.1, 1.8])
    assert [p["yaw"] for p in pull] == pytest.approx([0.0, -0.1, -0.2])
    assert out["mean_impact_dp_per_shot"] == pytest.approx([0.0, -1.1, -2.9])
    assert out["within_2deg"] == pytest.approx(4 / 6, abs=1e-3)
