"""Per-player perception targets from CounterStrike-Dataset `states` + `cameras` (eyes + brain, stage 2).

For a POV frame with its camera (`view_matrix`, `projection`: row-major, column vectors, as in
`cameras.parquet`) and every other player's state, compute for each body point the view-angle change
that puts the crosshair on it, the distance, and the height relative to the eye. Body points match
the sim's `body_points` (`rust/cs2sim_core/src/env.rs`): head, chest, knees above the feet origin.

Angle convention (Source / CS2 view angles): a positive yaw offset turns left, a positive pitch
offset turns down. So an enemy right of the crosshair has a negative yaw offset, and one above it a
negative pitch offset. Offsets come from the frame's own projection, so they stay correct when the
view is zoomed (scoped).
"""

from __future__ import annotations

import numpy as np

# Height above the feet origin of the sim's body points, as (standing, change at full duck).
BODY_POINT_Z = ((61.0, -17.0), (46.0, -12.0), (16.0, 0.0))
BODY_POINT_NAMES = ("head", "chest", "knees")


def body_points(pos: np.ndarray, duck: np.ndarray) -> np.ndarray:
    """`(..., 3)` feet positions and `(...)` duck amount -> `(..., 3 points, 3)` world points."""
    pos = np.asarray(pos, dtype=np.float64)
    duck = np.asarray(duck, dtype=np.float64)
    out = np.repeat(pos[..., None, :], len(BODY_POINT_Z), axis=-2)
    for k, (z0, dz) in enumerate(BODY_POINT_Z):
        out[..., k, 2] += z0 + dz * duck
    return out


def camera_position(view: np.ndarray) -> np.ndarray:
    """World position of the camera for a `(..., 4, 4)` world-to-camera matrix (rigid part)."""
    view = np.asarray(view, dtype=np.float64)
    rot = view[..., :3, :3]
    t = view[..., :3, 3]
    return -np.einsum("...ji,...j->...i", rot, t)


def project_offsets(view: np.ndarray, proj: np.ndarray, pts: np.ndarray) -> dict[str, np.ndarray]:
    """Aim offsets of world points `pts (..., N, 3)` for one camera `view`, `proj` (`(..., 4, 4)`).

    Returns per point: `yaw_deg`, `pitch_deg` (view-angle change that centres the point; see the
    module docstring for signs), `in_front` (point is ahead of the camera), `in_frustum` (inside the
    rendered field of view), and `dist` (straight-line distance from the camera).
    """
    view = np.asarray(view, dtype=np.float64)
    proj = np.asarray(proj, dtype=np.float64)
    pts = np.asarray(pts, dtype=np.float64)
    hom = np.concatenate([pts, np.ones(pts.shape[:-1] + (1,))], axis=-1)
    clip = np.einsum("...ij,...jk,...nk->...ni", proj, view, hom)
    w = clip[..., 3]
    in_front = w > 1e-6
    safe_w = np.where(in_front, w, 1.0)
    ndc_x = clip[..., 0] / safe_w
    ndc_y = clip[..., 1] / safe_w
    p00 = proj[..., 0, 0][..., None]
    p11 = proj[..., 1, 1][..., None]
    # Tangent of the angle from the view axis, per screen axis; exact for a symmetric perspective.
    yaw = -np.degrees(np.arctan2(ndc_x, p00))
    pitch = -np.degrees(np.arctan2(ndc_y, p11))
    in_frustum = in_front & (np.abs(ndc_x) <= 1.0) & (np.abs(ndc_y) <= 1.0)
    dist = np.linalg.norm(pts - camera_position(view)[..., None, :], axis=-1)
    nan = np.full_like(yaw, np.nan)
    return {
        "yaw_deg": np.where(in_front, yaw, nan),
        "pitch_deg": np.where(in_front, pitch, nan),
        "in_front": in_front,
        "in_frustum": in_frustum,
        "dist": dist,
    }


def half_fov_deg(proj: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Horizontal and vertical half field of view of a symmetric perspective projection."""
    proj = np.asarray(proj, dtype=np.float64)
    return np.degrees(np.arctan2(1.0, proj[..., 0, 0])), np.degrees(np.arctan2(1.0, proj[..., 1, 1]))
