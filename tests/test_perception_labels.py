"""Geometry of perception targets: offsets, signs, frustum, zoom, body points."""

from __future__ import annotations

import numpy as np
import pytest

from cs2rl.data.perception_labels import (
    body_points,
    camera_position,
    half_fov_deg,
    project_offsets,
)


def _camera(pos, yaw_deg: float, pitch_deg: float, p00: float = 0.75, p11: float = 1.333334):
    """World-to-camera and projection matrices in the dataset layout (rows: right, up, -forward)."""
    y, p = np.radians(yaw_deg), np.radians(pitch_deg)
    fwd = np.array([np.cos(p) * np.cos(y), np.cos(p) * np.sin(y), -np.sin(p)])
    right = np.array([np.sin(y), -np.cos(y), 0.0])
    up = np.cross(right, fwd)
    rot = np.stack([right, up, -fwd])
    view = np.eye(4)
    view[:3, :3] = rot
    view[:3, 3] = -rot @ np.asarray(pos, dtype=np.float64)
    near, far = 4.0, 10000.0
    proj = np.array(
        [
            [p00, 0, 0, 0],
            [0, p11, 0, 0],
            [0, 0, far / (near - far), near * far / (near - far)],
            [0, 0, -1, 0],
        ]
    )
    return view, proj


def _point(pos, yaw_deg: float, pitch_deg: float, dist: float) -> np.ndarray:
    y, p = np.radians(yaw_deg), np.radians(pitch_deg)
    return np.asarray(pos) + dist * np.array([np.cos(p) * np.cos(y), np.cos(p) * np.sin(y), -np.sin(p)])


def test_camera_position_roundtrip() -> None:
    view, _ = _camera([100.0, -50.0, 64.0], 37.0, 5.0)
    assert np.allclose(camera_position(view), [100.0, -50.0, 64.0])


@pytest.mark.parametrize("cam_yaw", [0.0, 90.0, -135.0])
def test_offsets_match_view_angle_change(cam_yaw: float) -> None:
    eye = np.array([10.0, 20.0, 64.0])
    view, proj = _camera(eye, cam_yaw, 0.0)
    pts = np.stack(
        [
            _point(eye, cam_yaw, 0.0, 800.0),  # dead ahead
            _point(eye, cam_yaw + 7.0, 0.0, 800.0),  # 7 deg to the left -> turn left (+yaw)
            _point(eye, cam_yaw - 3.0, 0.0, 300.0),  # 3 deg to the right -> -yaw
            _point(eye, cam_yaw, 4.0, 500.0),  # 4 deg below -> pitch down (+pitch)
        ]
    )
    o = project_offsets(view, proj, pts)
    assert o["yaw_deg"] == pytest.approx([0.0, 7.0, -3.0, 0.0], abs=1e-6)
    assert o["pitch_deg"][[0, 1, 2]] == pytest.approx([0.0, 0.0, 0.0], abs=1e-6)
    assert o["pitch_deg"][3] == pytest.approx(4.0, abs=1e-6)
    assert o["dist"] == pytest.approx([800.0, 800.0, 300.0, 500.0])
    assert o["in_frustum"].all()


def test_frustum_and_zoom() -> None:
    eye = np.zeros(3)
    view, proj = _camera(eye, 0.0, 0.0)
    h, v = half_fov_deg(proj)
    assert h == pytest.approx(53.13, abs=0.01) and v == pytest.approx(36.87, abs=0.01)
    inside, outside, behind = _point(eye, 50.0, 0.0, 500.0), _point(eye, 56.0, 0.0, 500.0), _point(eye, 180.0, 0.0, 500.0)
    o = project_offsets(view, proj, np.stack([inside, outside, behind]))
    assert o["in_frustum"].tolist() == [True, False, False]
    assert o["yaw_deg"][0] == pytest.approx(50.0, abs=1e-6)
    assert np.isnan(o["yaw_deg"][2]) and not o["in_front"][2]
    # Scoped: same 10-degree offset, narrower field of view, still the exact angle.
    zview, zproj = _camera(eye, 0.0, 0.0, p00=2.06, p11=3.66)
    zo = project_offsets(zview, zproj, np.stack([_point(eye, 10.0, 0.0, 900.0), _point(eye, 30.0, 0.0, 900.0)]))
    assert zo["yaw_deg"][0] == pytest.approx(10.0, abs=1e-6)
    assert zo["in_frustum"].tolist() == [True, False]


def test_body_points_match_sim() -> None:
    pts = body_points(np.array([[0.0, 0.0, 10.0], [5.0, 5.0, 10.0]]), np.array([0.0, 1.0]))
    assert pts[0, :, 2].tolist() == [71.0, 56.0, 26.0]  # standing: +61, +46, +16
    assert pts[1, :, 2].tolist() == [54.0, 44.0, 26.0]  # full duck: +44, +34, +16
    assert (pts[1, :, :2] == [5.0, 5.0]).all()
