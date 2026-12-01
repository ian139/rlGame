"""Canonical schemas, label transforms, and 3D camera ray helpers for CounterStrike-Dataset."""

from __future__ import annotations

import numpy as np

# Exact bit order packed into the uint16 `buttons` field of `.actions.npy`.
BUTTON_NAMES: tuple[str, ...] = (
    "forward",
    "back",
    "left",
    "right",
    "jump",
    "duck",
    "walk",
    "fire",
    "rightclick",
    "reload",
    "inspect",
    "use",
)
NUM_BUTTONS: int = len(BUTTON_NAMES)
BUTTON_INDEX: dict[str, int] = {name: i for i, name in enumerate(BUTTON_NAMES)}

# Source video geometry and tick rate.
SOURCE_WIDTH: int = 1280
SOURCE_HEIGHT: int = 720
SOURCE_FPS: int = 32
DEMO_TICK_RATE: int = 64

# Mask label IDs stored in FFV1 uint8 `.masks.mkv`.
MASK_BG: int = 0
MASK_VIEWMODEL: int = 1
MASK_PLAYER_OFFSET: int = 2   # 2..11 for pov_idx 0..9
MASK_WEAPON_OFFSET: int = 12  # 12..21 for pov_idx 0..9
MASK_DROPPED_WEAPON: int = 22

# Exact structured NumPy dtypes matching shard `.actions.npy` and `.states.npy`.
# Note: verified against live HF shards (`ammo_reserve` is `<u2` uint16 with sentinel 65535).
ACTIONS_DTYPE = np.dtype(
    [
        ("tick", np.uint32),
        ("delta_pitch", np.float32),
        ("delta_yaw", np.float32),
        ("buttons", np.uint16),
        ("weapon_select", np.uint16),
    ]
)

STATE_DTYPE = np.dtype(
    [
        ("tick", np.uint32),
        ("pitch", np.float32),
        ("yaw", np.float32),
        ("pos_x", np.float32),
        ("pos_y", np.float32),
        ("pos_z", np.float32),
        ("vel_x", np.float32),
        ("vel_y", np.float32),
        ("vel_z", np.float32),
        ("grounded", np.uint8),
        ("duck_amount", np.float32),
        ("active_weapon_id", np.uint16),
        ("inventory_ids", np.uint16, (16,)),
        ("is_scoped", np.uint8),
        ("zoom_level", np.uint8),
        ("is_reloading", np.uint8),
        ("ammo_clip", np.uint8),
        ("ammo_reserve", np.uint16),
        ("player_alive", np.uint8),
        ("health", np.uint8),
        ("armor_value", np.uint8),
        ("has_helmet", np.uint8),
        ("has_defuser", np.uint8),
        ("has_bomb", np.uint8),
        ("balance", np.uint16),
        ("flash_duration", np.float32),
        ("took_fire_damage", np.uint8),
        ("team_num", np.uint8),
        ("t_score", np.uint8),
        ("ct_score", np.uint8),
        ("kills", np.uint16),
    ]
)

# Canonical dense state vector layout produced by `encode_state_vector`.
STATE_FEATURE_NAMES: tuple[str, ...] = (
    "sin_pitch",
    "cos_pitch",
    "sin_yaw",
    "cos_yaw",
    "pos_x_norm",
    "pos_y_norm",
    "pos_z_norm",
    "vel_x_norm",
    "vel_y_norm",
    "vel_z_norm",
    "grounded",
    "duck_amount",
    "is_scoped",
    "zoom_level_norm",
    "is_reloading",
    "ammo_clip_norm",
    "ammo_reserve_norm",
    "player_alive",
    "health_norm",
    "armor_norm",
    "has_helmet",
    "has_defuser",
    "has_bomb",
    "balance_norm",
    "flash_duration_norm",
    "took_fire_damage",
    "is_ct",
    "t_score_norm",
    "ct_score_norm",
    "kills_norm",
)
STATE_DIM: int = len(STATE_FEATURE_NAMES)


def unpack_buttons(bits: np.ndarray) -> np.ndarray:
    """Unpack uint16 bitmask array `(...)` into `(..., 12)` float32 array."""
    arr = np.asarray(bits, dtype=np.uint16)
    shifts = np.arange(NUM_BUTTONS, dtype=np.uint16)
    return ((arr[..., None] >> shifts) & np.uint16(1)).astype(np.float32)


def pack_buttons(buttons: np.ndarray) -> np.ndarray:
    """Pack `(..., 12)` boolean/0-1 array into uint16 bitmask array `(...)`."""
    arr = (np.asarray(buttons) > 0.5).astype(np.uint16)
    if arr.shape[-1] != NUM_BUTTONS:
        raise ValueError(f"Expected last dim {NUM_BUTTONS}, got {arr.shape[-1]}")
    shifts = np.arange(NUM_BUTTONS, dtype=np.uint16)
    return np.bitwise_or.reduce(arr << shifts, axis=-1).astype(np.uint16)


def aggregate_actions(actions: np.ndarray, factor: int) -> dict[str, np.ndarray]:
    """Subsample 32 FPS frame-aligned actions by `factor` (e.g. 2 for 16 Hz, 4 for 8 Hz).

    Follows the CounterStrike-25K paper convention:
    - OR button presses across grouped frames so brief presses (jump, tap-fire) survive.
    - SUM mouse deltas (`delta_pitch`, `delta_yaw`) across grouped frames.
    - Keep the last non-zero `weapon_select` within each group.
    """
    if factor < 1:
        raise ValueError(f"factor must be >= 1, got {factor}")
    n = len(actions)
    steps = n // factor
    if steps == 0:
        raise ValueError(f"Need at least {factor} frames to aggregate, got {n}")
    trimmed = actions[: steps * factor]

    if factor == 1:
        dp = np.nan_to_num(trimmed["delta_pitch"].astype(np.float32), nan=0.0)
        dy = np.nan_to_num(trimmed["delta_yaw"].astype(np.float32), nan=0.0)
        btn = trimmed["buttons"].astype(np.uint16)
        ws = trimmed["weapon_select"].astype(np.uint16)
        ticks = trimmed["tick"].astype(np.int64)
        return {
            "tick": ticks,
            "delta_pitch": dp,
            "delta_yaw": dy,
            "buttons_mask": btn,
            "buttons": unpack_buttons(btn),
            "weapon_select": ws,
        }

    dp = np.nan_to_num(trimmed["delta_pitch"].astype(np.float32), nan=0.0).reshape(steps, factor).sum(axis=1)
    dy = np.nan_to_num(trimmed["delta_yaw"].astype(np.float32), nan=0.0).reshape(steps, factor).sum(axis=1)
    btn = np.bitwise_or.reduce(trimmed["buttons"].astype(np.uint16).reshape(steps, factor), axis=1)
    ws_grouped = trimmed["weapon_select"].astype(np.uint16).reshape(steps, factor)
    ws = np.zeros(steps, dtype=np.uint16)
    for k in range(factor):
        nonzero = ws_grouped[:, k] != 0
        ws[nonzero] = ws_grouped[nonzero, k]
    ticks = trimmed["tick"].astype(np.int64).reshape(steps, factor)[:, 0]
    return {
        "tick": ticks,
        "delta_pitch": dp,
        "delta_yaw": dy,
        "buttons_mask": btn,
        "buttons": unpack_buttons(btn),
        "weapon_select": ws,
    }


def _clean_float(arr: np.ndarray, scale: float = 1.0, clip: float | None = None) -> np.ndarray:
    out = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0) / scale
    if clip is not None:
        out = np.clip(out, -clip, clip)
    return out


def _clean_uint_flag(arr: np.ndarray) -> np.ndarray:
    """Convert uint8 bool field where 255 encodes unknown -> {0.0, 1.0}."""
    raw = arr.astype(np.uint8)
    return np.where(raw == 255, 0.0, (raw > 0).astype(np.float32))


def _clean_uint_val(arr: np.ndarray, sentinel: int, scale: float, max_val: float = 1.0) -> np.ndarray:
    raw = arr.astype(np.int64)
    val = np.where(raw >= sentinel, 0.0, raw.astype(np.float32) / scale)
    return np.clip(val, 0.0, max_val)


def encode_state_vector(states: np.ndarray) -> np.ndarray:
    """Encode structured `STATE_DTYPE` array `(...,)` into finite normalized `(..., STATE_DIM)` float32."""
    pitch_rad = np.deg2rad(np.nan_to_num(states["pitch"].astype(np.float32), nan=0.0))
    yaw_rad = np.deg2rad(np.nan_to_num(states["yaw"].astype(np.float32), nan=0.0))
    team_raw = states["team_num"].astype(np.uint8)
    is_ct = np.where(team_raw == 3, 1.0, 0.0).astype(np.float32)

    # Support both `<u2` (live HF shards, sentinel 65535) and legacy `<u1` (sentinel 255).
    ammo_res_sentinel = 65535 if states["ammo_reserve"].dtype.itemsize >= 2 else 255

    cols = [
        np.sin(pitch_rad),
        np.cos(pitch_rad),
        np.sin(yaw_rad),
        np.cos(yaw_rad),
        _clean_float(states["pos_x"], scale=2500.0, clip=2.0),
        _clean_float(states["pos_y"], scale=2500.0, clip=2.0),
        _clean_float(states["pos_z"], scale=1000.0, clip=2.0),
        _clean_float(states["vel_x"], scale=300.0, clip=3.0),
        _clean_float(states["vel_y"], scale=300.0, clip=3.0),
        _clean_float(states["vel_z"], scale=300.0, clip=3.0),
        _clean_uint_flag(states["grounded"]),
        np.clip(_clean_float(states["duck_amount"]), 0.0, 1.0),
        _clean_uint_flag(states["is_scoped"]),
        _clean_uint_val(states["zoom_level"], sentinel=255, scale=2.0, max_val=1.5),
        _clean_uint_flag(states["is_reloading"]),
        _clean_uint_val(states["ammo_clip"], sentinel=255, scale=30.0, max_val=4.0),
        _clean_uint_val(states["ammo_reserve"], sentinel=ammo_res_sentinel, scale=120.0, max_val=2.5),
        _clean_uint_flag(states["player_alive"]),
        _clean_uint_val(states["health"], sentinel=255, scale=100.0, max_val=1.0),
        _clean_uint_val(states["armor_value"], sentinel=255, scale=100.0, max_val=1.0),
        _clean_uint_flag(states["has_helmet"]),
        _clean_uint_flag(states["has_defuser"]),
        _clean_uint_flag(states["has_bomb"]),
        _clean_uint_val(states["balance"], sentinel=65535, scale=16000.0, max_val=1.0),
        np.clip(_clean_float(states["flash_duration"], scale=5.0), 0.0, 2.0),
        _clean_uint_flag(states["took_fire_damage"]),
        is_ct,
        _clean_uint_val(states["t_score"], sentinel=255, scale=16.0, max_val=2.0),
        _clean_uint_val(states["ct_score"], sentinel=255, scale=16.0, max_val=2.0),
        _clean_uint_val(states["kills"], sentinel=65535, scale=30.0, max_val=2.0),
    ]
    return np.stack(cols, axis=-1).astype(np.float32)


def downsample_binary_mask_maxpool(mask: np.ndarray, height: int, width: int) -> np.ndarray:
    """Downsample a binary mask `(..., H_src, W_src)` via max pooling so distant 1-2px enemies survive.

    Avoids the ~12.2% enemy-frame dropout caused by nearest-neighbor resizing at low resolutions.
    """
    arr = np.asarray(mask) > 0
    lead = arr.shape[:-2]
    src_h, src_w = arr.shape[-2:]
    if src_h == height and src_w == width:
        return arr.astype(np.uint8)

    flat = arr.reshape(-1, src_h, src_w)
    y_edges = np.linspace(0, src_h, height + 1, dtype=np.int64)
    x_edges = np.linspace(0, src_w, width + 1, dtype=np.int64)
    # Collapse along Y first, then X, guaranteeing every source pixel contributes to its target cell.
    y_pooled = np.zeros((flat.shape[0], height, src_w), dtype=bool)
    for yi in range(height):
        y0, y1 = int(y_edges[yi]), max(int(y_edges[yi + 1]), int(y_edges[yi]) + 1)
        y_pooled[:, yi, :] = flat[:, y0:y1, :].any(axis=1)

    out = np.zeros((flat.shape[0], height, width), dtype=np.uint8)
    for xi in range(width):
        x0, x1 = int(x_edges[xi]), max(int(x_edges[xi + 1]), int(x_edges[xi]) + 1)
        out[:, :, xi] = y_pooled[:, :, x0:x1].any(axis=2).astype(np.uint8)

    return out.reshape(*lead, height, width)


def extract_enemy_body_mask(
    label_masks: np.ndarray,
    viewer_team: str,
    pov_teams: dict[int, str],
) -> np.ndarray:
    """Extract binary enemy player-body mask `(..., H, W)` from uint8 `.masks.mkv` label IDs.

    Channel IDs `2 + pov_idx` correspond to player body meshes (`pov_idx` in `0..9`).
    """
    enemy_ids = [
        MASK_PLAYER_OFFSET + int(pov)
        for pov, team in pov_teams.items()
        if str(team) != str(viewer_team)
    ]
    if not enemy_ids:
        return np.zeros(label_masks.shape, dtype=np.uint8)
    return np.isin(label_masks, enemy_ids).astype(np.uint8)


def plucker_rays_from_cameras(
    view_matrix: np.ndarray,
    projection: np.ndarray,
    height: int,
    width: int,
    origin_scale: float = 1000.0,
    anchor_view_matrix: np.ndarray | None = None,
) -> np.ndarray:
    """Compute Plucker ray embeddings `(..., 6, H, W)` from 4x4 row-major view & projection matrices.

    Convention from CounterStrike-Dataset `cameras.parquet`:
    `matrix_layout: 'row major; column vectors; depth 0..1'`.
    NDC coordinates map pixel `(u, v)` in `[0, W) x [0, H)` to `x in [-1, 1]`, `y in [1, -1]`.
    If `anchor_view_matrix` (`(4, 4)`) is provided, expresses rays in the anchor camera's local
    frame (anchor-relative Plucker coordinates, preferred for Stage 3 multi-view world modeling).
    """
    view = np.asarray(view_matrix, dtype=np.float64)
    proj = np.asarray(projection, dtype=np.float64)
    lead = view.shape[:-2]
    if view.shape[-2:] != (4, 4) or proj.shape[-2:] != (4, 4):
        raise ValueError(f"Expected (..., 4, 4) matrices, got view={view.shape}, proj={proj.shape}")

    anchor_v: np.ndarray | None = None
    if anchor_view_matrix is not None:
        a = np.asarray(anchor_view_matrix, dtype=np.float64)
        if a.shape != (4, 4):
            raise ValueError(f"Expected (4, 4) anchor_view_matrix, got {a.shape}")
        if np.isfinite(a).all() and abs(np.linalg.det(a)) >= 1e-12:
            anchor_v = a

    view_flat = view.reshape(-1, 4, 4)
    proj_flat = proj.reshape(-1, 4, 4)
    n = view_flat.shape[0]

    xs = (np.arange(width, dtype=np.float64) + 0.5) / width * 2.0 - 1.0
    ys = 1.0 - (np.arange(height, dtype=np.float64) + 0.5) / height * 2.0
    grid_x, grid_y = np.meshgrid(xs, ys)
    ndc = np.stack([grid_x, grid_y, np.ones_like(grid_x), np.ones_like(grid_x)], axis=-1).reshape(-1, 4)

    out = np.zeros((n, 6, height, width), dtype=np.float32)
    for i in range(n):
        v = view_flat[i]
        p = proj_flat[i]
        if not (np.isfinite(v).all() and np.isfinite(p).all()):
            continue
        if abs(np.linalg.det(v)) < 1e-12 or abs(np.linalg.det(p)) < 1e-12:
            continue
        inv_v = np.linalg.inv(v)
        if anchor_v is not None:
            # Map from current camera frame -> world -> anchor camera frame.
            cam_to_ref = anchor_v @ inv_v
        else:
            cam_to_ref = inv_v
        inv_p = np.linalg.inv(p)
        cam_origin = cam_to_ref[:3, 3]
        cam_pts = (inv_p @ ndc.T).T
        w = np.where(np.abs(cam_pts[:, 3:4]) < 1e-12, 1.0, cam_pts[:, 3:4])
        cam_dirs = cam_pts[:, :3] / w
        ref_dirs = (cam_to_ref[:3, :3] @ cam_dirs.T).T
        norms = np.linalg.norm(ref_dirs, axis=-1, keepdims=True)
        ref_dirs = ref_dirs / np.maximum(norms, 1e-8)

        scaled_origin = cam_origin / origin_scale
        moments = np.cross(scaled_origin[None, :], ref_dirs)
        plucker = np.concatenate([ref_dirs, moments], axis=-1)
        out[i] = plucker.T.reshape(6, height, width).astype(np.float32)

    return out.reshape(*lead, 6, height, width)
