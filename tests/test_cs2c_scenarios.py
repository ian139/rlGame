"""cs2.c scenario rows from real frames: view angles and slot layout."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

_SPEC = importlib.util.spec_from_file_location("scen", Path(__file__).resolve().parents[1] / "scripts" / "cs2c_scenarios_from_shards.py")
sc = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(sc)


def _view(yaw: float, pitch: float) -> np.ndarray:
    """Row-major view matrix with rows (right, up, -forward), cs2.c basis (pitch positive = down)."""
    y, p = math.radians(yaw), math.radians(pitch)
    fwd = np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), -math.sin(p)])
    right = np.array([math.sin(y), -math.cos(y), 0.0])
    v = np.eye(4)
    v[:3, :3] = np.stack([right, np.cross(right, fwd), -fwd])
    return v


@pytest.mark.parametrize("yaw,pitch", [(0.0, 0.0), (-122.8, 3.2), (170.0, -20.0)])
def test_view_angles_round_trip(yaw: float, pitch: float) -> None:
    y, p = sc.view_angles(_view(yaw, pitch))
    assert y == pytest.approx(yaw, abs=1e-4) and p == pytest.approx(pitch, abs=1e-4)


def test_scenario_row_puts_pov_first_and_faces_opponents() -> None:
    feet = np.zeros((10, 3), np.float32)
    feet[3] = (100, 0, 0)      # POV (T)
    feet[1] = (100, 500, 0)    # CT north of POV
    feet[7] = (0, 0, 0)        # T teammate west of POV
    team = np.zeros(10, np.uint8)
    team[[3, 7]], team[1] = sc.TEAM_T, sc.TEAM_CT
    alive = np.zeros(10, bool)
    alive[[1, 3, 7]] = True
    is_self = np.zeros(10, bool)
    is_self[3] = True
    rows, n = sc.scenario_row(feet, team, alive, is_self, _view(45.0, 5.0))
    assert n == 3
    assert rows[0].tolist() == pytest.approx([0.0, 100, 0, 0, 45.0, 5.0], abs=1e-4)
    assert rows[1, 0] == 1.0 and rows[1, 4] == pytest.approx(-90.0, abs=1e-3)   # CT faces the nearest T (POV, south)
    assert rows[2, 0] == 0.0 and rows[2, 4] == pytest.approx(math.degrees(math.atan2(500, 100)), abs=1e-3)  # T teammate faces the CT
    alive[1] = False
    assert sc.scenario_row(feet, team, alive, is_self, _view(0, 0)) is None  # no opponent left
