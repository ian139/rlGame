"""cs2.c frame labels: camera-space offsets equal the tested projection, and depth-buffer occlusion."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from cs2rl.data.perception_labels import body_points, project_offsets

_SPEC = importlib.util.spec_from_file_location(
    "cs2c_render", Path(__file__).resolve().parents[1] / "scripts" / "cs2c_render_perception.py"
)
rp = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(rp)

W, H, FOV = 448, 252, rp.FOV_16_9


def _state(ego_yaw: float, ego_pitch: float, others: list[tuple[float, float, float, int]]) -> dict[str, np.ndarray]:
    """One env: ego in slot 0 at the origin (team 0), others as (x, y, z, team)."""
    n_p = 1 + len(others)
    pos = np.zeros((1, rp.MAX_P, 3), np.float32)
    team = np.zeros((1, rp.MAX_P), np.int16)
    for k, (x, y, z, tm) in enumerate(others, start=1):
        pos[0, k] = (x, y, z)
        team[0, k] = tm
    alive = np.zeros((1, rp.MAX_P), bool)
    alive[0, :n_p] = True
    z = np.zeros((1, rp.MAX_P), np.float32)
    yaw = z.copy()
    pitch = z.copy()
    yaw[0, 0], pitch[0, 0] = ego_yaw, ego_pitch
    return {"pos": pos, "yaw": yaw, "pitch": pitch, "punch_pitch": z.copy(), "punch_yaw": z.copy(), "duck": z.copy(),
            "eye_z": z.copy(), "team": team, "alive": alive, "scoped": np.zeros((1, rp.MAX_P), bool),
            "num_players": np.array([n_p], np.int32), "controlled": np.array([0], np.int32), "tick": np.array([0], np.int32),
            "smoke_active": np.zeros(1, bool)}


def _view_proj(yaw: float, pitch: float) -> tuple[np.ndarray, np.ndarray]:
    y, p = math.radians(yaw), math.radians(pitch)
    fwd = np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), -math.sin(p)])
    right = np.array([math.sin(y), -math.cos(y), 0.0])
    up = np.cross(right, fwd)
    eye = np.array([0.0, 0.0, rp.EYE_STAND])
    rot = np.stack([right, up, -fwd])
    view = np.eye(4)
    view[:3, :3], view[:3, 3] = rot, -rot @ eye
    p00 = 1.0 / math.tan(math.radians(FOV) / 2.0)
    proj = np.zeros((4, 4))
    proj[0, 0], proj[1, 1], proj[3, 2], proj[2, 2], proj[2, 3] = p00, p00 * W / H, -1.0, -1.0, -8.0
    return view, proj


@pytest.mark.parametrize("ego_yaw,ego_pitch", [(0.0, 0.0), (37.0, 5.0), (-120.0, -8.0)])
def test_offsets_match_project_offsets(ego_yaw: float, ego_pitch: float) -> None:
    rng = np.random.default_rng(1)
    others = [(float(rng.uniform(-900, 900)), float(rng.uniform(-900, 900)), float(rng.uniform(-40, 40)), 1) for _ in range(6)]
    st = _state(ego_yaw, ego_pitch, others)
    far = np.full((1, H, W), 1e5, np.float32)  # nothing occludes
    lab = rp.label_batch(st, far, W, H, FOV, 12.0, 0.02)
    view, proj = _view_proj(ego_yaw, ego_pitch)
    pts = body_points(st["pos"][0].astype(np.float64), st["duck"][0].astype(np.float64))
    ref = project_offsets(view, proj, pts[:, 0])  # head points (first visible when nothing occludes)
    for s in range(1, 7):
        if ref["in_frustum"][s]:
            assert lab["in_view"][0, s] and lab["aim_kind"][0, s] == 0
            assert lab["aim_yaw"][0, s] == pytest.approx(ref["yaw_deg"][s], abs=1e-4)
            assert lab["aim_pitch"][0, s] == pytest.approx(ref["pitch_deg"][s], abs=1e-4)
            assert lab["aim_dist"][0, s] == pytest.approx(ref["dist"][s], rel=1e-5)
        else:
            assert not lab["in_view"][0, s]
    assert lab["is_enemy"][0, 1:7].all() and not lab["is_enemy"][0, 0]


def test_depth_occlusion_and_teammates() -> None:
    # Enemy straight ahead at 800 u, teammate ahead-left at 600 u.
    st = _state(0.0, 0.0, [(800.0, 0.0, 0.0, 1), (600.0, 100.0, 0.0, 0)])
    clear = np.full((1, H, W), 1e5, np.float32)
    lab = rp.label_batch(st, clear, W, H, FOV, 12.0, 0.02)
    assert lab["in_view"][0, 1] and lab["is_enemy"][0, 1]
    assert lab["in_view"][0, 2] and lab["is_teammate"][0, 2] and not lab["is_enemy"][0, 2]
    # A wall at 400 u in front of everything hides both.
    wall = np.full((1, H, W), 400.0, np.float32)
    lab = rp.label_batch(st, wall, W, H, FOV, 12.0, 0.02)
    assert not lab["in_view"][0, 1] and not lab["in_view"][0, 2] and lab["aim_kind"][0, 1] == -1
    # A low wall: hides the lower body only, so the head is the aim point (rows above the horizon clear).
    low = np.full((1, H, W), 1e5, np.float32)
    low[0, H // 2 + 2 :, :] = 400.0
    lab = rp.label_batch(st, low, W, H, FOV, 12.0, 0.02)
    assert lab["in_view"][0, 1] and lab["aim_kind"][0, 1] == 0
