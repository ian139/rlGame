"""Counter-Strike 2 movement kinematics, jump/gravity physics, and AWMH map collision.

Enforces grounded Source 2 movement rules for both Stage 3c viewer dream branches
(`DreamedRolloutProvider`) and Stage 4 RL environments (`CS2PhysicsEngineWrapper`):

- 64 Hz sub-stepping (`dt = 1/64 s`) with Source 2 gravity (`800 u/s^2`) and jump impulse
  (`301.993377 u/s`, ~57-unit apex, grounded-only takeoff — no mid-air double-jumping or flying).
- Weapon-specific CS2 max horizontal speeds (`100..250 u/s`), shift-walk (`0.52x`), crouch (`0.34x`,
  `54 u` hull / `46 u` eye height), air-strafe acceleration (`sv_airaccelerate = 12`, wish cap `30`),
  and post-landing stamina recovery.
- Vectorized CSR spatial-grid collision against `awpy` `AWMH` map meshes: walkable floor snapping,
  stair/curb step-up (`<= 18 u`), downward ramp/stair gluing (`<= 18 u`), gravity fall off ledges
  (`> 18 u`), cylinder wall sliding (`radius = 16 u`), and overhead ceiling clamping.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from cs2rl.data.schema import BUTTON_INDEX, NUM_BUTTONS
from cs2rl.eval.map_assets import MapAssetStore, MapMesh, read_awmh_mesh
from cs2rl.models.action_space import CANONICAL_WEAPON_IDS

if TYPE_CHECKING:
    from cs2rl.env.engine import EngineStepResult, WorldEngine

# Source 2 / Counter-Strike 2 movement constants (Source units & seconds).
CS2_SUBSTEP_HZ: int = 64
CS2_GRAVITY: float = 800.0
CS2_JUMP_IMPULSE: float = 301.993377
CS2_TERMINAL_VEL: float = 3500.0
CS2_STEP_SIZE: float = 18.0
CS2_PLAYER_RADIUS: float = 16.0
CS2_HULL_SUPPORT_RADIUS: float = 12.0
CS2_STAND_HEIGHT: float = 72.0
CS2_DUCK_HEIGHT: float = 54.0
CS2_EYE_HEIGHT_STAND: float = 64.0
CS2_EYE_HEIGHT_DUCK: float = 46.0
CS2_WALKABLE_MIN_NZ: float = 0.7
CS2_AIR_ACCELERATE: float = 12.0
CS2_AIR_WISHSPEED_CAP: float = 30.0
CS2_MAX_AIR_HORIZONTAL_SPEED: float = 300.0
CS2_DEFAULT_RUN_SPEED: float = 215.0
CS2_WALK_SPEED_DEFAULT: float = 115.0
CS2_DUCK_SPEED_CAP: float = 85.0
CS2_LANDING_STAMINA_FACTOR: float = 0.65
CS2_STAMINA_RECOVER_PER_SEC: float = 1.4
CS2_DUCK_TRANSITION_PER_SEC: float = 6.0

# Max unscoped horizontal run speed (Source u/s) per CS2 item_def_index.
CS2_WEAPON_MAX_SPEED: dict[int, float] = {
    0: CS2_DEFAULT_RUN_SPEED,
    1: 230.0,   # Desert Eagle
    2: 240.0,   # Dual Berettas
    3: 240.0,   # Five-SeveN
    4: 240.0,   # Glock-18
    7: 215.0,   # AK-47
    8: 220.0,   # AUG
    9: 200.0,   # AWP
    10: 220.0,  # FAMAS
    13: 215.0,  # Galil AR
    14: 195.0,  # M249
    16: 225.0,  # M4A4
    17: 240.0,  # MAC-10
    19: 230.0,  # P90
    23: 235.0,  # MP5-SD
    24: 230.0,  # UMP-45
    25: 215.0,  # XM1014
    26: 230.0,  # PP-Bizon
    27: 225.0,  # MAG-7
    28: 150.0,  # Negev
    29: 210.0,  # Sawed-Off
    30: 240.0,  # Tec-9
    31: 220.0,  # Zeus x27
    32: 240.0,  # P2000
    33: 220.0,  # MP7
    34: 240.0,  # MP9
    35: 220.0,  # Nova
    36: 240.0,  # P250
    39: 210.0,  # SG 553
    40: 230.0,  # SSG 08
    42: 250.0,  # Knife (CT)
    43: 245.0,  # Flashbang
    44: 245.0,  # HE Grenade
    45: 245.0,  # Smoke Grenade
    46: 245.0,  # Molotov
    47: 245.0,  # Decoy
    48: 245.0,  # Incendiary
    49: 250.0,  # C4
    59: 250.0,  # Knife (T)
    60: 225.0,  # M4A1-S
    61: 240.0,  # USP-S
    63: 240.0,  # CZ75-Auto
    64: 220.0,  # R8 Revolver
}

CS2_SCOPED_WEAPON_SPEED: dict[int, float] = {
    8: 150.0,   # AUG scoped
    9: 100.0,   # AWP scoped
    39: 150.0,  # SG 553 scoped
    40: 230.0,  # SSG 08 scoped
}


@dataclass(frozen=True)
class CS2WeaponStats:
    """Armored Counter-Strike 2 hitscan/melee damage, fire interval, and range per weapon."""

    name: str
    body_dmg: float
    head_dmg: float
    cooldown_sec: float
    max_range: float = 4096.0
    can_shoot: bool = True
    is_sniper: bool = False
    is_melee: bool = False


@dataclass(frozen=True)
class CS2CombatHit:
    """Single resolved CS2 damage / kill event produced during a step."""

    attacker_id: int
    victim_id: int
    weapon_id: int
    weapon_name: str
    dmg_health: int
    headshot: bool
    killed: bool


CS2_WEAPON_STATS: dict[int, CS2WeaponStats] = {
    0: CS2WeaponStats("Rifle", 34.0, 108.0, 0.10, 4096.0),
    1: CS2WeaponStats("Desert Eagle", 53.0, 185.0, 0.25, 4096.0),
    2: CS2WeaponStats("Dual Berettas", 24.0, 88.0, 0.12, 3000.0),
    3: CS2WeaponStats("Five-SeveN", 29.0, 102.0, 0.15, 3000.0),
    4: CS2WeaponStats("Glock-18", 22.0, 76.0, 0.15, 3000.0),
    7: CS2WeaponStats("AK-47", 34.0, 111.0, 0.10, 4500.0),
    8: CS2WeaponStats("AUG", 31.0, 101.0, 0.10, 4500.0),
    9: CS2WeaponStats("AWP", 115.0, 450.0, 1.25, 8192.0, is_sniper=True),
    10: CS2WeaponStats("FAMAS", 27.0, 90.0, 0.09, 4096.0),
    13: CS2WeaponStats("Galil AR", 29.0, 94.0, 0.09, 4096.0),
    14: CS2WeaponStats("M249", 32.0, 104.0, 0.08, 4096.0),
    16: CS2WeaponStats("M4A4", 28.0, 92.0, 0.09, 4500.0),
    17: CS2WeaponStats("MAC-10", 22.0, 72.0, 0.075, 2400.0),
    19: CS2WeaponStats("P90", 24.0, 78.0, 0.07, 2800.0),
    23: CS2WeaponStats("MP5-SD", 23.0, 76.0, 0.08, 2600.0),
    24: CS2WeaponStats("UMP-45", 26.0, 86.0, 0.09, 2600.0),
    25: CS2WeaponStats("XM1014", 60.0, 120.0, 0.35, 1100.0),
    26: CS2WeaponStats("PP-Bizon", 21.0, 70.0, 0.08, 2400.0),
    27: CS2WeaponStats("MAG-7", 75.0, 140.0, 0.80, 950.0),
    28: CS2WeaponStats("Negev", 30.0, 98.0, 0.075, 4096.0),
    29: CS2WeaponStats("Sawed-Off", 78.0, 145.0, 0.80, 850.0),
    30: CS2WeaponStats("Tec-9", 30.0, 104.0, 0.14, 3000.0),
    31: CS2WeaponStats("Zeus x27", 120.0, 120.0, 1.00, 190.0),
    32: CS2WeaponStats("P2000", 25.0, 92.0, 0.16, 3200.0),
    33: CS2WeaponStats("MP7", 24.0, 80.0, 0.08, 2600.0),
    34: CS2WeaponStats("MP9", 22.0, 74.0, 0.07, 2500.0),
    35: CS2WeaponStats("Nova", 68.0, 130.0, 0.85, 1050.0),
    36: CS2WeaponStats("P250", 28.0, 96.0, 0.15, 3000.0),
    39: CS2WeaponStats("SG 553", 33.0, 110.0, 0.11, 4500.0),
    40: CS2WeaponStats("SSG 08", 74.0, 290.0, 1.25, 8192.0, is_sniper=True),
    42: CS2WeaponStats("Knife", 55.0, 65.0, 0.50, 78.0, is_melee=True),
    43: CS2WeaponStats("Flashbang", 0.0, 0.0, 0.50, 0.0, can_shoot=False),
    44: CS2WeaponStats("HE Grenade", 0.0, 0.0, 0.50, 0.0, can_shoot=False),
    45: CS2WeaponStats("Smoke Grenade", 0.0, 0.0, 0.50, 0.0, can_shoot=False),
    46: CS2WeaponStats("Molotov", 0.0, 0.0, 0.50, 0.0, can_shoot=False),
    47: CS2WeaponStats("Decoy", 0.0, 0.0, 0.50, 0.0, can_shoot=False),
    48: CS2WeaponStats("Incendiary", 0.0, 0.0, 0.50, 0.0, can_shoot=False),
    49: CS2WeaponStats("C4", 0.0, 0.0, 0.50, 0.0, can_shoot=False),
    59: CS2WeaponStats("Knife", 55.0, 65.0, 0.50, 78.0, is_melee=True),
    60: CS2WeaponStats("M4A1-S", 31.0, 94.0, 0.10, 4500.0),
    61: CS2WeaponStats("USP-S", 25.0, 92.0, 0.16, 3200.0),
    63: CS2WeaponStats("CZ75-Auto", 25.0, 86.0, 0.10, 2600.0),
    64: CS2WeaponStats("R8 Revolver", 78.0, 240.0, 0.50, 4096.0),
}


def cs2_weapon_stats(weapon_id: int) -> CS2WeaponStats:
    """Lookup CS2 combat damage/range stats for `weapon_id` (custom knives `>= 500` map to Knife)."""
    wid = int(weapon_id)
    if wid >= 500:
        return CS2_WEAPON_STATS[42]
    return CS2_WEAPON_STATS.get(wid, CS2_WEAPON_STATS[0])


def weapon_class_to_weapon_id(weapon_class: int) -> int:
    """Convert an encoded `ActionSpace` `weapon_class` (`1..len(CANONICAL_WEAPON_IDS)-1`) to CS2 weapon ID."""
    cls_i = int(weapon_class)
    if 0 <= cls_i < len(CANONICAL_WEAPON_IDS):
        return int(CANONICAL_WEAPON_IDS[cls_i])
    return 0


def cs2_max_speed(
    *,
    weapon_id: int = 0,
    scoped: bool = False,
    walk: bool = False,
    duck_amount: float = 0.0,
    duck_pressed: bool = False,
) -> float:
    """Return legal CS2 horizontal wish speed in Source units/sec for weapon + stance."""
    wid = int(weapon_id)
    if wid >= 500:
        base = 250.0
    elif scoped and wid in CS2_SCOPED_WEAPON_SPEED:
        base = CS2_SCOPED_WEAPON_SPEED[wid]
    else:
        base = CS2_WEAPON_MAX_SPEED.get(wid, CS2_DEFAULT_RUN_SPEED)

    if duck_pressed or duck_amount >= 0.5:
        return min(CS2_DUCK_SPEED_CAP, base * (CS2_DUCK_SPEED_CAP / CS2_DEFAULT_RUN_SPEED))
    if walk:
        return min(130.0, base * (CS2_WALK_SPEED_DEFAULT / CS2_DEFAULT_RUN_SPEED))
    return base


@dataclass(frozen=True)
class _SpatialGrid2D:
    """Compact CSR 2D uniform grid indexing triangle subsets in Source XY coordinates."""

    origin_x: float
    origin_y: float
    cell_size: float
    nx: int
    ny: int
    offsets: np.ndarray   # (nx * ny + 1,) int32
    indices: np.ndarray   # (nnz,) int32

    @classmethod
    def build(
        cls,
        tri_min_xy: np.ndarray,
        tri_max_xy: np.ndarray,
        *,
        cell_size: float = 128.0,
        pad: float = 0.0,
    ) -> _SpatialGrid2D:
        n_tris = int(tri_min_xy.shape[0])
        if n_tris == 0:
            return cls(0.0, 0.0, cell_size, 1, 1, np.zeros(2, dtype=np.int32), np.empty(0, dtype=np.int32))

        lo_x = float(np.min(tri_min_xy[:, 0])) - pad - cell_size
        lo_y = float(np.min(tri_min_xy[:, 1])) - pad - cell_size
        hi_x = float(np.max(tri_max_xy[:, 0])) + pad + cell_size
        hi_y = float(np.max(tri_max_xy[:, 1])) + pad + cell_size
        nx = max(1, int(math.ceil((hi_x - lo_x) / cell_size)))
        ny = max(1, int(math.ceil((hi_y - lo_y) / cell_size)))

        gx0 = np.clip(np.floor((tri_min_xy[:, 0] - pad - lo_x) / cell_size).astype(np.int32), 0, nx - 1)
        gx1 = np.clip(np.floor((tri_max_xy[:, 0] + pad - lo_x) / cell_size).astype(np.int32), 0, nx - 1)
        gy0 = np.clip(np.floor((tri_min_xy[:, 1] - pad - lo_y) / cell_size).astype(np.int32), 0, ny - 1)
        gy1 = np.clip(np.floor((tri_max_xy[:, 1] + pad - lo_y) / cell_size).astype(np.int32), 0, ny - 1)

        counts_per_tri = (gx1 - gx0 + 1) * (gy1 - gy0 + 1)
        total_pairs = int(np.sum(counts_per_tri, dtype=np.int64))
        if total_pairs == 0:
            return cls(lo_x, lo_y, cell_size, nx, ny, np.zeros(nx * ny + 1, dtype=np.int32), np.empty(0, dtype=np.int32))

        # Vectorized expansion for small-span triangles (vast majority) + loop for large spans.
        small_mask = counts_per_tri == 1
        cell_ids_parts: list[np.ndarray] = []
        tri_ids_parts: list[np.ndarray] = []

        if np.any(small_mask):
            s_idx = np.nonzero(small_mask)[0].astype(np.int32)
            cell_ids_parts.append(gy0[s_idx] * nx + gx0[s_idx])
            tri_ids_parts.append(s_idx)

        multi_idx = np.nonzero(~small_mask)[0]
        if multi_idx.size > 0:
            # Group medium triangles (<= 16 cells) vs huge floor slabs.
            med_mask = counts_per_tri[multi_idx] <= 16
            for t_i in multi_idx[med_mask]:
                xs = np.arange(gx0[t_i], gx1[t_i] + 1, dtype=np.int32)
                ys = np.arange(gy0[t_i], gy1[t_i] + 1, dtype=np.int32)
                cells = (ys[:, None] * nx + xs[None, :]).reshape(-1)
                cell_ids_parts.append(cells)
                tri_ids_parts.append(np.full(cells.size, int(t_i), dtype=np.int32))
            for t_i in multi_idx[~med_mask]:
                xs = np.arange(gx0[t_i], gx1[t_i] + 1, dtype=np.int32)
                ys = np.arange(gy0[t_i], gy1[t_i] + 1, dtype=np.int32)
                cells = (ys[:, None] * nx + xs[None, :]).reshape(-1)
                cell_ids_parts.append(cells)
                tri_ids_parts.append(np.full(cells.size, int(t_i), dtype=np.int32))

        all_cells = np.concatenate(cell_ids_parts)
        all_tris = np.concatenate(tri_ids_parts)
        order = np.argsort(all_cells, kind="mergesort")
        sorted_cells = all_cells[order]
        sorted_tris = all_tris[order]

        num_cells = nx * ny
        counts = np.bincount(sorted_cells, minlength=num_cells).astype(np.int32)
        offsets = np.empty(num_cells + 1, dtype=np.int32)
        offsets[0] = 0
        np.cumsum(counts, out=offsets[1:])
        return cls(lo_x, lo_y, cell_size, nx, ny, offsets, sorted_tris)

    def query_point(self, x: float, y: float) -> np.ndarray:
        if self.indices.size == 0:
            return self.indices
        gx = int(math.floor((x - self.origin_x) / self.cell_size))
        gy = int(math.floor((y - self.origin_y) / self.cell_size))
        if gx < 0 or gx >= self.nx or gy < 0 or gy >= self.ny:
            return self.indices[:0]
        cid = gy * self.nx + gx
        return self.indices[self.offsets[cid] : self.offsets[cid + 1]]


class MapCollisionWorld:
    """Pre-indexed Source 2 `AWMH` collision mesh for fast floor, ceiling, and wall queries."""

    def __init__(self, mesh: MapMesh, *, cell_size: float = 128.0) -> None:
        verts = np.asarray(mesh.vertices, dtype=np.float32).reshape(-1, 3)
        tris = np.asarray(mesh.triangles, dtype=np.int64).reshape(-1, 3)

        if len(tris) == 0 or len(verts) == 0:
            empty_f3 = np.empty((0, 3), dtype=np.float32)
            empty_f2 = np.empty((0, 2), dtype=np.float32)
            empty_f1 = np.empty((0,), dtype=np.float32)
            empty_grid = _SpatialGrid2D.build(empty_f2, empty_f2, cell_size=cell_size)
            self.floor_a = empty_f3
            self.floor_e0 = empty_f3
            self.floor_e1 = empty_f3
            self.floor_inv_den = empty_f1
            self.floor_min_xy = empty_f2
            self.floor_max_xy = empty_f2
            self.floor_min_z = empty_f1
            self.floor_max_z = empty_f1
            self.floor_grid = empty_grid
            self.ceil_a = empty_f3
            self.ceil_e0 = empty_f3
            self.ceil_e1 = empty_f3
            self.ceil_inv_den = empty_f1
            self.ceil_min_z = empty_f1
            self.ceil_max_z = empty_f1
            self.ceil_grid = empty_grid
            self.wall_a = empty_f3
            self.wall_b = empty_f3
            self.wall_c = empty_f3
            self.wall_n_xy = empty_f2
            self.wall_min_z = empty_f1
            self.wall_max_z = empty_f1
            self.wall_grid = empty_grid
            self.tri_a = empty_f3
            self.tri_e1 = empty_f3
            self.tri_e2 = empty_f3
            self.tri_min_z = empty_f1
            self.tri_max_z = empty_f1
            self.tri_grid = empty_grid
            return

        v0 = verts[tris[:, 0]]
        v1 = verts[tris[:, 1]]
        v2 = verts[tris[:, 2]]
        raw_n = np.cross(v1 - v0, v2 - v0)
        n_len = np.linalg.norm(raw_n, axis=1)
        valid = n_len > 1e-6
        v0, v1, v2, raw_n, n_len = v0[valid], v1[valid], v2[valid], raw_n[valid], n_len[valid]
        normals = raw_n / n_len[:, None]
        nz = normals[:, 2]

        # Full solid-mesh index for 3D line-of-sight bullet occlusion (`has_line_of_sight`).
        all_min_xy = np.minimum(np.minimum(v0[:, :2], v1[:, :2]), v2[:, :2]).astype(np.float32)
        all_max_xy = np.maximum(np.maximum(v0[:, :2], v1[:, :2]), v2[:, :2]).astype(np.float32)
        self.tri_a = np.ascontiguousarray(v0, dtype=np.float32)
        self.tri_e1 = np.ascontiguousarray(v1 - v0, dtype=np.float32)
        self.tri_e2 = np.ascontiguousarray(v2 - v0, dtype=np.float32)
        self.tri_min_z = np.minimum(np.minimum(v0[:, 2], v1[:, 2]), v2[:, 2]).astype(np.float32)
        self.tri_max_z = np.maximum(np.maximum(v0[:, 2], v1[:, 2]), v2[:, 2]).astype(np.float32)
        self.tri_grid = _SpatialGrid2D.build(all_min_xy, all_max_xy, cell_size=cell_size, pad=6.0)

        # 1. Walkable floors (upward normal >= 0.7).
        f_mask = nz >= CS2_WALKABLE_MIN_NZ
        (
            self.floor_a,
            self.floor_e0,
            self.floor_e1,
            self.floor_inv_den,
            self.floor_min_xy,
            self.floor_max_xy,
            self.floor_min_z,
            self.floor_max_z,
            self.floor_grid,
        ) = self._build_horizontal_set(v0[f_mask], v1[f_mask], v2[f_mask], cell_size=cell_size, pad=2.0)

        # 2. Ceilings (downward normal <= -0.7).
        c_mask = nz <= -CS2_WALKABLE_MIN_NZ
        (
            self.ceil_a,
            self.ceil_e0,
            self.ceil_e1,
            self.ceil_inv_den,
            _,
            _,
            self.ceil_min_z,
            self.ceil_max_z,
            self.ceil_grid,
        ) = self._build_horizontal_set(v0[c_mask], v1[c_mask], v2[c_mask], cell_size=cell_size, pad=2.0)

        # 3. Blocking walls & steep cliffs (|nz| < 0.7).
        w_mask = np.abs(nz) < CS2_WALKABLE_MIN_NZ
        wa, wb, wc = v0[w_mask], v1[w_mask], v2[w_mask]
        wn_xy = normals[w_mask, :2].copy()
        wn_norm = np.linalg.norm(wn_xy, axis=1, keepdims=True)
        ok_w = wn_norm[:, 0] > 1e-5
        wa, wb, wc, wn_xy = wa[ok_w], wb[ok_w], wc[ok_w], wn_xy[ok_w] / wn_norm[ok_w]
        w_min_xy = np.minimum(np.minimum(wa[:, :2], wb[:, :2]), wc[:, :2])
        w_max_xy = np.maximum(np.maximum(wa[:, :2], wb[:, :2]), wc[:, :2])
        self.wall_a = np.ascontiguousarray(wa, dtype=np.float32)
        self.wall_b = np.ascontiguousarray(wb, dtype=np.float32)
        self.wall_c = np.ascontiguousarray(wc, dtype=np.float32)
        self.wall_n_xy = np.ascontiguousarray(wn_xy, dtype=np.float32)
        self.wall_min_z = np.minimum(np.minimum(wa[:, 2], wb[:, 2]), wc[:, 2]).astype(np.float32)
        self.wall_max_z = np.maximum(np.maximum(wa[:, 2], wb[:, 2]), wc[:, 2]).astype(np.float32)
        self.wall_grid = _SpatialGrid2D.build(
            w_min_xy,
            w_max_xy,
            cell_size=cell_size,
            pad=CS2_PLAYER_RADIUS + 4.0,
        )

    @staticmethod
    def _build_horizontal_set(
        a: np.ndarray,
        b: np.ndarray,
        c: np.ndarray,
        *,
        cell_size: float,
        pad: float,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        _SpatialGrid2D,
    ]:
        e0 = c - a
        e1 = b - a
        den = e0[:, 0] * e1[:, 1] - e1[:, 0] * e0[:, 1]
        keep = np.abs(den) > 1e-5
        a, b, c, e0, e1, den = a[keep], b[keep], c[keep], e0[keep], e1[keep], den[keep]
        inv_den = (1.0 / den).astype(np.float32)
        min_xy = np.minimum(np.minimum(a[:, :2], b[:, :2]), c[:, :2]).astype(np.float32)
        max_xy = np.maximum(np.maximum(a[:, :2], b[:, :2]), c[:, :2]).astype(np.float32)
        min_z = np.minimum(np.minimum(a[:, 2], b[:, 2]), c[:, 2]).astype(np.float32)
        max_z = np.maximum(np.maximum(a[:, 2], b[:, 2]), c[:, 2]).astype(np.float32)
        grid = _SpatialGrid2D.build(min_xy, max_xy, cell_size=cell_size, pad=pad)
        return (
            np.ascontiguousarray(a, dtype=np.float32),
            np.ascontiguousarray(e0, dtype=np.float32),
            np.ascontiguousarray(e1, dtype=np.float32),
            inv_den,
            min_xy,
            max_xy,
            min_z,
            max_z,
            grid,
        )

    def _sample_floor_point(self, px: float, py: float, z_lo: float, z_hi: float) -> float | None:
        cand = self.floor_grid.query_point(px, py)
        if cand.size == 0:
            return None
        z_ok = (self.floor_max_z[cand] >= z_lo) & (self.floor_min_z[cand] <= z_hi)
        if not np.any(z_ok):
            return None
        cand = cand[z_ok]
        xy_ok = (
            (px >= self.floor_min_xy[cand, 0] - 1.5)
            & (px <= self.floor_max_xy[cand, 0] + 1.5)
            & (py >= self.floor_min_xy[cand, 1] - 1.5)
            & (py <= self.floor_max_xy[cand, 1] + 1.5)
        )
        if not np.any(xy_ok):
            return None
        cand = cand[xy_ok]

        ax = self.floor_a[cand, 0]
        ay = self.floor_a[cand, 1]
        az = self.floor_a[cand, 2]
        e0x = self.floor_e0[cand, 0]
        e0y = self.floor_e0[cand, 1]
        e0z = self.floor_e0[cand, 2]
        e1x = self.floor_e1[cand, 0]
        e1y = self.floor_e1[cand, 1]
        e1z = self.floor_e1[cand, 2]
        inv_d = self.floor_inv_den[cand]

        vx = px - ax
        vy = py - ay
        u = (vx * e1y - e1x * vy) * inv_d
        v = (e0x * vy - vx * e0y) * inv_d
        inside = (u >= -0.025) & (v >= -0.025) & (u + v <= 1.025)
        if not np.any(inside):
            return None

        tz = az[inside] + u[inside] * e0z[inside] + v[inside] * e1z[inside]
        in_band = (tz >= z_lo) & (tz <= z_hi)
        if not np.any(in_band):
            return None
        return float(np.max(tz[in_band]))

    def query_ceiling_z(self, px: float, py: float, z_bottom: float, z_top: float) -> float | None:
        """Return lowest ceiling Z at `(px, py)` inside `(z_bottom, z_top]`, or `None`."""
        cand = self.ceil_grid.query_point(px, py)
        if cand.size == 0:
            return None
        z_ok = (self.ceil_max_z[cand] >= z_bottom) & (self.ceil_min_z[cand] <= z_top)
        if not np.any(z_ok):
            return None
        cand = cand[z_ok]

        ax = self.ceil_a[cand, 0]
        ay = self.ceil_a[cand, 1]
        az = self.ceil_a[cand, 2]
        e0x = self.ceil_e0[cand, 0]
        e0y = self.ceil_e0[cand, 1]
        e0z = self.ceil_e0[cand, 2]
        e1x = self.ceil_e1[cand, 0]
        e1y = self.ceil_e1[cand, 1]
        e1z = self.ceil_e1[cand, 2]
        inv_d = self.ceil_inv_den[cand]

        vx = px - ax
        vy = py - ay
        u = (vx * e1y - e1x * vy) * inv_d
        v = (e0x * vy - vx * e0y) * inv_d
        inside = (u >= -0.02) & (v >= -0.02) & (u + v <= 1.02)
        if not np.any(inside):
            return None
        tz = az[inside] + u[inside] * e0z[inside] + v[inside] * e1z[inside]
        in_band = (tz > z_bottom) & (tz <= z_top)
        if not np.any(in_band):
            return None
        return float(np.min(tz[in_band]))

    def query_floor_z(
        self,
        px: float,
        py: float,
        z_ref: float,
        *,
        max_step_up: float = CS2_STEP_SIZE,
        max_drop: float = 2500.0,
        min_clearance: float = CS2_DUCK_HEIGHT - 4.0,
        use_hull_support: bool = True,
    ) -> float | None:
        """Find highest standable floor at `(px, py)` in `[z_ref - max_drop, z_ref + max_step_up]`."""
        z_lo = z_ref - max_drop
        z_hi = z_ref + max_step_up

        best = self._sample_floor_point(px, py, z_lo, z_hi)
        if use_hull_support:
            r = CS2_HULL_SUPPORT_RADIUS
            for ox, oy in ((r, 0.0), (-r, 0.0), (0.0, r), (0.0, -r)):
                cand_z = self._sample_floor_point(px + ox, py + oy, z_lo, z_hi)
                if cand_z is not None and (best is None or cand_z > best):
                    best = cand_z

        if best is None:
            return None

        # Reject thin overhead trim if a ceiling immediately blocks player hull above `best`.
        if min_clearance > 0.0:
            ceil_z = self.query_ceiling_z(px, py, best + 12.0, best + min_clearance)
            if ceil_z is not None:
                lower = self._sample_floor_point(px, py, z_lo, best - 2.0)
                if lower is not None:
                    return lower
        return best

    def resolve_walls(
        self,
        px: float,
        py: float,
        z_bottom: float,
        z_top: float,
        vx: float,
        vy: float,
        *,
        radius: float = CS2_PLAYER_RADIUS,
    ) -> tuple[float, float, float, float, bool]:
        """Push cylinder `(px, py, radius, [z_bottom, z_top])` out of walls and clip velocity."""
        if self.wall_grid.indices.size == 0 or z_top <= z_bottom:
            return px, py, vx, vy, False

        hit_any = False
        cur_x, cur_y = float(px), float(py)
        cur_vx, cur_vy = float(vx), float(vy)
        r_sq = radius * radius

        for _ in range(3):
            cand = self.wall_grid.query_point(cur_x, cur_y)
            if cand.size == 0:
                break
            z_ok = (self.wall_max_z[cand] > z_bottom) & (self.wall_min_z[cand] < z_top)
            if not np.any(z_ok):
                break
            cand = cand[z_ok]

            a = self.wall_a[cand]
            b = self.wall_b[cand]
            c = self.wall_c[cand]
            n_xy = self.wall_n_xy[cand]

            # Signed 2D distance to the wall plane (a_xy, n_xy).
            rel_x = cur_x - a[:, 0]
            rel_y = cur_y - a[:, 1]
            plane_dist = rel_x * n_xy[:, 0] + rel_y * n_xy[:, 1]
            near_plane = (plane_dist > -4.0) & (plane_dist < radius)
            if not np.any(near_plane):
                break

            a = a[near_plane]
            b = b[near_plane]
            c = c[near_plane]
            n_xy = n_xy[near_plane]

            # Project (cur_x, cur_y) onto each wall triangle's 2D footprint via its 3 edges.
            best_d2 = np.full(len(a), np.inf, dtype=np.float32)
            best_cx = np.zeros(len(a), dtype=np.float32)
            best_cy = np.zeros(len(a), dtype=np.float32)
            best_cz_lo = np.zeros(len(a), dtype=np.float32)
            best_cz_hi = np.zeros(len(a), dtype=np.float32)

            for p0, p1 in ((a, b), (b, c), (c, a)):
                ex = p1[:, 0] - p0[:, 0]
                ey = p1[:, 1] - p0[:, 1]
                elen2 = np.maximum(ex * ex + ey * ey, 1e-6)
                t = np.clip(((cur_x - p0[:, 0]) * ex + (cur_y - p0[:, 1]) * ey) / elen2, 0.0, 1.0)
                cx = p0[:, 0] + t * ex
                cy = p0[:, 1] + t * ey
                dx = cur_x - cx
                dy = cur_y - cy
                d2 = dx * dx + dy * dy
                # Vertical span of the wall along this vertical line/edge neighborhood.
                ez_min = np.minimum(p0[:, 2], p1[:, 2])
                ez_max = np.maximum(p0[:, 2], p1[:, 2])
                better = d2 < best_d2
                best_d2 = np.where(better, d2, best_d2)
                best_cx = np.where(better, cx, best_cx)
                best_cy = np.where(better, cy, best_cy)
                best_cz_lo = np.where(better, np.minimum(ez_min, np.minimum(a[:, 2], np.minimum(b[:, 2], c[:, 2]))), best_cz_lo)
                best_cz_hi = np.where(better, np.maximum(ez_max, np.maximum(a[:, 2], np.maximum(b[:, 2], c[:, 2]))), best_cz_hi)

            overlap = (best_d2 < r_sq) & (best_cz_hi > z_bottom) & (best_cz_lo < z_top)
            if not np.any(overlap):
                break

            ov_idx = int(np.argmin(np.where(overlap, best_d2, np.inf)))
            d = math.sqrt(max(float(best_d2[ov_idx]), 0.0))
            if d > 1e-4:
                nx_push = (cur_x - float(best_cx[ov_idx])) / d
                ny_push = (cur_y - float(best_cy[ov_idx])) / d
                # Prefer outward wall normal when pushed nearly onto the edge.
                if nx_push * float(n_xy[ov_idx, 0]) + ny_push * float(n_xy[ov_idx, 1]) < 0.0:
                    nx_push = float(n_xy[ov_idx, 0])
                    ny_push = float(n_xy[ov_idx, 1])
            else:
                nx_push = float(n_xy[ov_idx, 0])
                ny_push = float(n_xy[ov_idx, 1])

            penetration = radius - d + 0.05
            cur_x += nx_push * penetration
            cur_y += ny_push * penetration
            vn = cur_vx * nx_push + cur_vy * ny_push
            if vn < 0.0:
                cur_vx -= nx_push * vn
                cur_vy -= ny_push * vn
            hit_any = True

        return cur_x, cur_y, cur_vx, cur_vy, hit_any

    def has_line_of_sight(self, p0: Sequence[float] | np.ndarray, p1: Sequence[float] | np.ndarray) -> bool:
        """Return `True` iff no solid map triangle blocks the 3D segment `(p0, p1)`."""
        if self.tri_grid.indices.size == 0:
            return True
        o = np.asarray(p0, dtype=np.float32).reshape(3)
        dst = np.asarray(p1, dtype=np.float32).reshape(3)
        d = dst - o
        dist = float(np.linalg.norm(d))
        if dist <= 1.0:
            return True

        # Collect candidate triangles from every 2D grid cell visited along `(o[:2], dst[:2])`.
        cs = self.tri_grid.cell_size
        ox_g, oy_g = self.tri_grid.origin_x, self.tri_grid.origin_y
        nx, ny = self.tri_grid.nx, self.tri_grid.ny
        offsets = self.tri_grid.offsets
        indices = self.tri_grid.indices

        dist_xy = float(math.hypot(float(d[0]), float(d[1])))
        n_samples = max(2, int(math.ceil(dist_xy / (0.4 * cs))) + 1)
        ts = np.linspace(0.0, 1.0, n_samples, dtype=np.float32)
        xs = float(o[0]) + float(d[0]) * ts
        ys = float(o[1]) + float(d[1]) * ts
        gxs = np.floor((xs - ox_g) / cs).astype(np.int32)
        gys = np.floor((ys - oy_g) / cs).astype(np.int32)
        in_grid = (gxs >= 0) & (gxs < nx) & (gys >= 0) & (gys < ny)
        if not np.any(in_grid):
            return True
        cids = np.unique(gys[in_grid] * nx + gxs[in_grid])
        parts = [indices[offsets[int(c)] : offsets[int(c) + 1]] for c in cids if offsets[int(c) + 1] > offsets[int(c)]]
        if not parts:
            return True
        cand = np.unique(np.concatenate(parts))

        z_lo = min(float(o[2]), float(dst[2])) - 0.5
        z_hi = max(float(o[2]), float(dst[2])) + 0.5
        z_ok = (self.tri_max_z[cand] >= z_lo) & (self.tri_min_z[cand] <= z_hi)
        if not np.any(z_ok):
            return True
        cand = cand[z_ok]

        # Vectorized Moller-Trumbore ray-triangle intersection over `t in (eps, 1 - eps)`.
        a = self.tri_a[cand]
        e1 = self.tri_e1[cand]
        e2 = self.tri_e2[cand]
        h = np.cross(d[None, :], e2)
        det = np.einsum("ij,ij->i", e1, h)
        valid = np.abs(det) > 1e-6
        if not np.any(valid):
            return True
        a, e1, e2, h, det = a[valid], e1[valid], e2[valid], h[valid], det[valid]
        inv_det = 1.0 / det
        s = o[None, :] - a
        u = inv_det * np.einsum("ij,ij->i", s, h)
        u_ok = (u >= -1e-4) & (u <= 1.0001)
        if not np.any(u_ok):
            return True
        e1, e2, s, u, inv_det = e1[u_ok], e2[u_ok], s[u_ok], u[u_ok], inv_det[u_ok]
        q = np.cross(s, e1)
        v = inv_det * np.einsum("j,ij->i", d, q)
        v_ok = (v >= -1e-4) & (u + v <= 1.0002)
        if not np.any(v_ok):
            return True
        e2, q, inv_det = e2[v_ok], q[v_ok], inv_det[v_ok]
        t_hit = inv_det * np.einsum("ij,ij->i", e2, q)
        eps_t = min(0.02, 2.0 / dist)
        blocked = np.any((t_hit > eps_t) & (t_hit < 1.0 - eps_t))
        return not bool(blocked)


class MapColliderCache:
    """Thread-safe cache of `MapCollisionWorld` instances backed by a `MapAssetStore`."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[tuple[str, str, float], MapCollisionWorld] = {}

    def get(self, map_assets: MapAssetStore | None, map_name: str | None) -> MapCollisionWorld | None:
        if map_assets is None or not map_assets.available or not map_name or map_assets.root is None:
            return None
        clean = str(map_name).strip()
        if not clean:
            return None
        mesh_path = Path(map_assets.root) / "geometry" / f"{clean}.mesh"
        if not mesh_path.is_file():
            return None
        mtime = mesh_path.stat().st_mtime
        key = (str(map_assets.root.resolve()), clean, mtime)
        with self._lock:
            cached = self._entries.get(key)
        if cached is not None:
            return cached
        world = MapCollisionWorld(read_awmh_mesh(mesh_path))
        with self._lock:
            self._entries[key] = world
        return world


GLOBAL_COLLIDER_CACHE = MapColliderCache()


class CS2PhysicsStepper:
    """Stateful 10-player Counter-Strike 2 ground, jump, gravity, and map-collision simulator."""

    def __init__(
        self,
        *,
        num_players: int = 10,
        step_hz: int = 8,
        substep_hz: int = CS2_SUBSTEP_HZ,
        collider: MapCollisionWorld | None = None,
    ) -> None:
        self.num_players = int(num_players)
        self.step_hz = max(1, int(step_hz))
        self.substeps_per_step = max(1, int(round(float(substep_hz) / float(self.step_hz))))
        self.dt_sub = 1.0 / float(self.step_hz * self.substeps_per_step)
        self.collider = collider

        n = self.num_players
        self.positions = np.zeros((n, 3), dtype=np.float32)
        self.velocities = np.zeros((n, 3), dtype=np.float32)
        self.alive = np.ones(n, dtype=bool)
        self.grounded = np.ones(n, dtype=bool)
        self.duck_amount = np.zeros(n, dtype=np.float32)
        self.pitch = np.zeros(n, dtype=np.float32)
        self.yaw = np.zeros(n, dtype=np.float32)
        self.scoped = np.zeros(n, dtype=bool)
        self.weapon_ids = np.zeros(n, dtype=np.int64)
        self.jump_held = np.zeros(n, dtype=bool)
        self.stamina = np.ones(n, dtype=np.float32)
        self.floor_anchor_z = np.zeros(n, dtype=np.float32)
        self.fire_cooldown = np.zeros(n, dtype=np.float32)
        self.recoil_index = np.zeros(n, dtype=np.float32)

    def reset(
        self,
        *,
        positions: np.ndarray,
        alive: np.ndarray,
        pitch: np.ndarray | None = None,
        yaw: np.ndarray | None = None,
        velocities: np.ndarray | None = None,
        grounded: np.ndarray | None = None,
        duck_amount: np.ndarray | None = None,
        scoped: np.ndarray | None = None,
        weapon_ids: np.ndarray | None = None,
        collider: MapCollisionWorld | None = None,
        snap_grounded_to_floor: bool = True,
    ) -> None:
        """Initialize 10-player CS2 kinematic state from replay or context telemetry."""
        if collider is not None:
            self.collider = collider
        n = self.num_players
        self.positions = np.asarray(positions, dtype=np.float32).reshape(n, 3).copy()
        self.alive = np.asarray(alive, dtype=bool).reshape(n).copy()
        self.velocities = (
            np.asarray(velocities, dtype=np.float32).reshape(n, 3).copy()
            if velocities is not None
            else np.zeros((n, 3), dtype=np.float32)
        )
        self.pitch = (
            np.clip(np.asarray(pitch, dtype=np.float32).reshape(n), -89.0, 89.0).copy()
            if pitch is not None
            else np.zeros(n, dtype=np.float32)
        )
        self.yaw = (
            (((np.asarray(yaw, dtype=np.float32).reshape(n) + 180.0) % 360.0) - 180.0).astype(
                np.float32
            )
            if yaw is not None
            else np.zeros(n, dtype=np.float32)
        )
        self.duck_amount = (
            np.clip(np.asarray(duck_amount, dtype=np.float32).reshape(n), 0.0, 1.0).copy()
            if duck_amount is not None
            else np.zeros(n, dtype=np.float32)
        )
        self.scoped = (
            np.asarray(scoped, dtype=bool).reshape(n).copy()
            if scoped is not None
            else np.zeros(n, dtype=bool)
        )
        self.weapon_ids = (
            np.asarray(weapon_ids, dtype=np.int64).reshape(n).copy()
            if weapon_ids is not None
            else np.zeros(n, dtype=np.int64)
        )
        self.jump_held = np.zeros(n, dtype=bool)
        self.stamina = np.ones(n, dtype=np.float32)
        self.floor_anchor_z = self.positions[:, 2].copy()
        self.fire_cooldown = np.zeros(n, dtype=np.float32)
        self.recoil_index = np.zeros(n, dtype=np.float32)

        if grounded is not None:
            self.grounded = np.asarray(grounded, dtype=bool).reshape(n).copy()
        else:
            self.grounded = np.ones(n, dtype=bool)

        if self.collider is not None:
            for p in range(n):
                if not self.alive[p] and self.positions[p, 0] == 0.0 and self.positions[p, 1] == 0.0:
                    continue
                px, py, pz = (
                    float(self.positions[p, 0]),
                    float(self.positions[p, 1]),
                    float(self.positions[p, 2]),
                )
                fz = self.collider.query_floor_z(
                    px,
                    py,
                    pz,
                    max_step_up=CS2_STEP_SIZE,
                    max_drop=2500.0,
                )
                if fz is not None:
                    self.floor_anchor_z[p] = fz
                    if grounded is None:
                        self.grounded[p] = abs(pz - fz) <= 6.0 and abs(float(self.velocities[p, 2])) <= 40.0
                    elif self.grounded[p] and snap_grounded_to_floor and abs(pz - fz) <= CS2_STEP_SIZE:
                        self.positions[p, 2] = fz
                        self.velocities[p, 2] = 0.0

    def eye_positions(self) -> np.ndarray:
        """Return `(N, 3)` eye positions using current `duck_amount` (`64 - 18 * duck`)."""
        eye = self.positions.copy()
        eye[:, 2] += CS2_EYE_HEIGHT_STAND - (CS2_EYE_HEIGHT_STAND - CS2_EYE_HEIGHT_DUCK) * self.duck_amount
        return eye

    def snap_point_to_floor(self, xyz: np.ndarray, *, max_step_up: float = 32.0) -> np.ndarray:
        """Snap a 3D world point (e.g. planted/dropped C4) onto the walkable floor beneath it."""
        out = np.asarray(xyz, dtype=np.float32).reshape(3).copy()
        if self.collider is None or not np.all(np.isfinite(out)):
            return out
        fz = self.collider.query_floor_z(
            float(out[0]),
            float(out[1]),
            float(out[2]),
            max_step_up=max_step_up,
            max_drop=2500.0,
            min_clearance=0.0,
            use_hull_support=True,
        )
        if fz is not None:
            out[2] = fz
        return out

    def step_player_substeps(
        self,
        slot: int,
        *,
        delta_pitch: float,
        delta_yaw: float,
        buttons: np.ndarray,
        weapon_class: int = 0,
        weapon_id_override: int | None = None,
        num_substeps: int | None = None,
        guided_wish_xy: np.ndarray | None = None,
    ) -> None:
        """Advance a single player by `num_substeps` 64-Hz Source ticks under CS2 rules.

        `guided_wish_xy` (optional `(2,)` u/s) lets unmodified non-ego replay players track their
        recorded human XY path while still passing strictly through CS2 speed caps, jump/gravity
        arcs, floor snapping, and wall collision.
        """
        n_sub = self.substeps_per_step if num_substeps is None else max(1, int(num_substeps))
        dt = self.dt_sub

        if not self.alive[slot]:
            self.velocities[slot, :2] = 0.0
            if not self.grounded[slot]:
                for _ in range(n_sub):
                    self._integrate_vertical_only(slot, dt)
            return

        # Clamp per-interval aim delta to physical CS2 limits and integrate evenly across substeps.
        dp_total = float(np.clip(delta_pitch, -89.0, 89.0))
        dy_total = float(np.clip(delta_yaw, -180.0, 180.0))
        dp_sub = dp_total / float(n_sub)
        dy_sub = dy_total / float(n_sub)

        btns = np.asarray(buttons, dtype=np.float32).reshape(-1)
        b_fwd = bool(btns[BUTTON_INDEX["forward"]] > 0.5) if btns.size > BUTTON_INDEX["forward"] else False
        b_back = bool(btns[BUTTON_INDEX["back"]] > 0.5) if btns.size > BUTTON_INDEX["back"] else False
        b_left = bool(btns[BUTTON_INDEX["left"]] > 0.5) if btns.size > BUTTON_INDEX["left"] else False
        b_right = bool(btns[BUTTON_INDEX["right"]] > 0.5) if btns.size > BUTTON_INDEX["right"] else False
        b_jump = bool(btns[BUTTON_INDEX["jump"]] > 0.5) if btns.size > BUTTON_INDEX["jump"] else False
        b_duck = bool(btns[BUTTON_INDEX["duck"]] > 0.5) if btns.size > BUTTON_INDEX["duck"] else False
        b_walk = bool(btns[BUTTON_INDEX["walk"]] > 0.5) if btns.size > BUTTON_INDEX["walk"] else False
        b_rclick = bool(btns[BUTTON_INDEX["rightclick"]] > 0.5) if btns.size > BUTTON_INDEX["rightclick"] else False

        if weapon_id_override is not None and int(weapon_id_override) > 0:
            self.weapon_ids[slot] = int(weapon_id_override)
        elif int(weapon_class) > 0:
            mapped_wid = weapon_class_to_weapon_id(int(weapon_class))
            if mapped_wid > 0:
                self.weapon_ids[slot] = mapped_wid

        if b_rclick:
            self.scoped[slot] = not bool(self.scoped[slot])

        fwd_move = float(b_fwd) - float(b_back)
        side_move = float(b_right) - float(b_left)

        for _ in range(n_sub):
            self.pitch[slot] = float(np.clip(self.pitch[slot] + dp_sub, -89.0, 89.0))
            self.yaw[slot] = float(((self.yaw[slot] + dy_sub + 180.0) % 360.0) - 180.0)

            # Recover post-landing stamina smoothly toward 1.0.
            if self.stamina[slot] < 1.0:
                self.stamina[slot] = min(1.0, float(self.stamina[slot]) + CS2_STAMINA_RECOVER_PER_SEC * dt)

            # Smooth crouch / uncrouch (only uncrouch when ceiling clearance permits standing 72u).
            px, py, pz = (
                float(self.positions[slot, 0]),
                float(self.positions[slot, 1]),
                float(self.positions[slot, 2]),
            )
            prev_duck = float(self.duck_amount[slot])
            is_grounded_pre = bool(self.grounded[slot])
            if b_duck:
                # In CS2, mid-air crouch pulls feet up fast (~0.1s) to clear 64u crates (Xbox, B-plat).
                duck_rate = 10.0 if not is_grounded_pre else CS2_DUCK_TRANSITION_PER_SEC
                self.duck_amount[slot] = min(1.0, prev_duck + duck_rate * dt)
            elif prev_duck > 0.0:
                can_stand = True
                if self.collider is not None:
                    ceil_z = self.collider.query_ceiling_z(px, py, pz + CS2_DUCK_HEIGHT - 2.0, pz + CS2_STAND_HEIGHT)
                    if ceil_z is not None:
                        can_stand = False
                if can_stand:
                    self.duck_amount[slot] = max(0.0, prev_duck - CS2_DUCK_TRANSITION_PER_SEC * dt)

            delta_duck = float(self.duck_amount[slot]) - prev_duck
            if not is_grounded_pre and abs(delta_duck) > 1e-6:
                # Source 2 mid-air crouch-jump lifts player origin (feet) by up to +9 units.
                pz += 9.0 * delta_duck

            height = CS2_STAND_HEIGHT - (CS2_STAND_HEIGHT - CS2_DUCK_HEIGHT) * float(self.duck_amount[slot])
            max_spd = cs2_max_speed(
                weapon_id=int(self.weapon_ids[slot]),
                scoped=bool(self.scoped[slot]),
                walk=b_walk,
                duck_amount=float(self.duck_amount[slot]),
                duck_pressed=b_duck,
            )

            # Compute horizontal wish direction & speed.
            if guided_wish_xy is not None:
                gw = np.asarray(guided_wish_xy, dtype=np.float32).reshape(2)
                gw_norm = float(np.hypot(float(gw[0]), float(gw[1])))
                # Grounded duck/walk caps speed; in mid-air CS2 preserves full horizontal jump momentum!
                if not is_grounded_pre:
                    legal_cap = CS2_MAX_AIR_HORIZONTAL_SPEED
                elif b_duck or b_walk:
                    legal_cap = max_spd
                else:
                    legal_cap = max(max_spd, 250.0)
                if gw_norm > 1e-5:
                    wish_dir = gw / gw_norm
                    wish_speed = min(gw_norm, legal_cap)
                else:
                    wish_dir = np.zeros(2, dtype=np.float32)
                    wish_speed = 0.0
            else:
                if abs(fwd_move) > 0.0 or abs(side_move) > 0.0:
                    yaw_rad = math.radians(float(self.yaw[slot]))
                    fwd_vec = np.array([math.cos(yaw_rad), math.sin(yaw_rad)], dtype=np.float32)
                    right_vec = np.array([math.sin(yaw_rad), -math.cos(yaw_rad)], dtype=np.float32)
                    raw_wish = fwd_move * fwd_vec + side_move * right_vec
                    w_norm = float(np.linalg.norm(raw_wish))
                    wish_dir = raw_wish / max(w_norm, 1e-6)
                    wish_speed = max_spd * float(self.stamina[slot])
                else:
                    wish_dir = np.zeros(2, dtype=np.float32)
                    wish_speed = 0.0

            vx = float(self.velocities[slot, 0])
            vy = float(self.velocities[slot, 1])
            vz = float(self.velocities[slot, 2])
            is_grounded = bool(self.grounded[slot])

            if is_grounded:
                vx = float(wish_dir[0]) * wish_speed
                vy = float(wish_dir[1]) * wish_speed
                if b_jump and not bool(self.jump_held[slot]):
                    vz = CS2_JUMP_IMPULSE
                    is_grounded = False
                    self.jump_held[slot] = True
                elif not b_jump:
                    self.jump_held[slot] = False
                    vz = 0.0
            else:
                if not b_jump:
                    self.jump_held[slot] = False
                if guided_wish_xy is not None:
                    # Bounded airborne tracking capped at CS2 max air speed; never touches vz/gravity!
                    air_cap = CS2_MAX_AIR_HORIZONTAL_SPEED
                    vx = float(wish_dir[0]) * min(wish_speed, air_cap)
                    vy = float(wish_dir[1]) * min(wish_speed, air_cap)
                elif wish_speed > 0.0:
                    # Source 2 PM_AirAccelerate (enables air-strafing without mid-air propulsion).
                    wish_air = min(wish_speed, CS2_AIR_WISHSPEED_CAP)
                    cur_proj = vx * float(wish_dir[0]) + vy * float(wish_dir[1])
                    add_spd = wish_air - cur_proj
                    if add_spd > 0.0:
                        accel_spd = min(add_spd, CS2_AIR_ACCELERATE * max_spd * dt)
                        vx += accel_spd * float(wish_dir[0])
                        vy += accel_spd * float(wish_dir[1])
                    horiz = math.hypot(vx, vy)
                    if horiz > CS2_MAX_AIR_HORIZONTAL_SPEED:
                        scale = CS2_MAX_AIR_HORIZONTAL_SPEED / horiz
                        vx *= scale
                        vy *= scale
                vz = max(-CS2_TERMINAL_VEL, vz - 0.5 * CS2_GRAVITY * dt)

            # Horizontal integration + wall collision (step-up aware).
            new_x = px + vx * dt
            new_y = py + vy * dt
            if self.collider is not None:
                air_lip = 10.0 if float(self.duck_amount[slot]) >= 0.3 else 2.0
                step_clear = CS2_STEP_SIZE if is_grounded else air_lip
                new_x, new_y, vx, vy, _ = self.collider.resolve_walls(
                    new_x,
                    new_y,
                    pz + step_clear,
                    pz + height,
                    vx,
                    vy,
                )
                # If grounded and trying to step onto a waist-high obstacle (> 18u), block lower hull too.
                cand_fz = self.collider.query_floor_z(
                    new_x,
                    new_y,
                    pz,
                    max_step_up=CS2_STEP_SIZE,
                    max_drop=CS2_STEP_SIZE + 4.0,
                    min_clearance=height - 2.0,
                )
                high_fz = self.collider.query_floor_z(
                    new_x,
                    new_y,
                    pz + 42.0,
                    max_step_up=24.0,
                    max_drop=24.0,
                    min_clearance=height - 2.0,
                    use_hull_support=False,
                )
                if is_grounded and cand_fz is None and high_fz is not None and high_fz > pz + CS2_STEP_SIZE:
                    new_x, new_y, vx, vy, _ = self.collider.resolve_walls(
                        new_x,
                        new_y,
                        pz + 1.0,
                        pz + height,
                        vx,
                        vy,
                    )

            # Vertical integration + ceiling & walkable floor resolution.
            new_z = pz
            if not is_grounded:
                new_z = pz + vz * dt
                vz = max(-CS2_TERMINAL_VEL, vz - 0.5 * CS2_GRAVITY * dt)
                if vz > 0.0 and self.collider is not None:
                    ceil_z = self.collider.query_ceiling_z(new_x, new_y, new_z + 18.0, new_z + height)
                    if ceil_z is not None and new_z + height > ceil_z:
                        new_z = ceil_z - height
                        vz = 0.0

            if self.collider is not None:
                if is_grounded:
                    sweep_z_ref = pz
                    sweep_step_up = CS2_STEP_SIZE
                elif vz <= 0.0:
                    # Swept downward CCD from `pz` -> `new_z` so fast falls never tunnel thin floors.
                    sweep_z_ref = pz
                    sweep_step_up = 12.0 if float(self.duck_amount[slot]) >= 0.3 else 4.0
                else:
                    sweep_z_ref = new_z
                    sweep_step_up = 10.0 if float(self.duck_amount[slot]) >= 0.3 else 4.0
                floor_z = self.collider.query_floor_z(
                    new_x,
                    new_y,
                    sweep_z_ref,
                    max_step_up=sweep_step_up,
                    max_drop=2500.0,
                    min_clearance=height - 4.0,
                    use_hull_support=True,
                )
                if floor_z is not None:
                    self.floor_anchor_z[slot] = floor_z
                else:
                    # Mesh boundary fallback: never let a player drop infinitely out of the world.
                    floor_z = float(self.floor_anchor_z[slot])
            else:
                floor_z = float(self.floor_anchor_z[slot])

            if is_grounded:
                drop = pz - floor_z
                climb = floor_z - pz
                if climb <= CS2_STEP_SIZE + 0.5 and drop <= CS2_STEP_SIZE + 2.0:
                    new_z = floor_z
                    vz = 0.0
                    is_grounded = True
                else:
                    # Walked off a ledge > 18 units high -> transition to gravity fall!
                    is_grounded = False
            else:
                if vz <= 0.0 and new_z <= floor_z + 0.15:
                    new_z = floor_z
                    vz = 0.0
                    is_grounded = True
                    self.stamina[slot] = CS2_LANDING_STAMINA_FACTOR

            self.positions[slot] = (new_x, new_y, new_z)
            self.velocities[slot] = (vx, vy, vz)
            self.grounded[slot] = is_grounded

    def _integrate_vertical_only(self, slot: int, dt: float) -> None:
        px, py, pz = (
            float(self.positions[slot, 0]),
            float(self.positions[slot, 1]),
            float(self.positions[slot, 2]),
        )
        vz = max(-CS2_TERMINAL_VEL, float(self.velocities[slot, 2]) - CS2_GRAVITY * dt)
        new_z = pz + vz * dt
        if self.collider is not None:
            floor_z = self.collider.query_floor_z(
                px, py, pz, max_step_up=CS2_STEP_SIZE, max_drop=2500.0, min_clearance=0.0
            )
            if floor_z is not None:
                self.floor_anchor_z[slot] = floor_z
            else:
                floor_z = float(self.floor_anchor_z[slot])
        else:
            floor_z = float(self.floor_anchor_z[slot])

        if new_z <= floor_z + 0.15:
            new_z = floor_z
            vz = 0.0
            self.grounded[slot] = True
        self.positions[slot, 2] = new_z
        self.velocities[slot, 2] = vz

    def sync_alive_and_combat(
        self,
        alive: np.ndarray,
        hp: np.ndarray,
        *,
        monotonic_combat: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Enforce CS2 round combat invariants (dead stay dead, HP non-increasing) and settle corpses."""
        new_alive = np.asarray(alive, dtype=bool).reshape(self.num_players).copy()
        new_hp = np.asarray(hp, dtype=np.float32).reshape(self.num_players).copy()
        if monotonic_combat:
            new_alive &= self.alive
        new_hp = np.where(new_alive, np.clip(new_hp, 0.0, 100.0), 0.0).astype(np.float32)
        new_alive &= new_hp > 0.0
        self.alive = new_alive
        self.velocities[~new_alive, :2] = 0.0
        return new_alive, new_hp

    def acquire_visible_target(
        self,
        shooter: int,
        is_ct: np.ndarray,
        *,
        max_fov_yaw_deg: float = 45.0,
        max_fov_pitch_deg: float = 30.0,
        max_dist: float = 3200.0,
    ) -> tuple[int, float, float, float] | None:
        """Find the closest-to-crosshair enemy in front FOV with clear 3D `AWMH` line of sight.

        Returns `(target_slot, dyaw_deg, dpitch_deg, dist)` in CS2 sign convention (`+dyaw` left,
        `+dpitch` down), or `None` if no alive enemy is visible.
        """
        if not bool(self.alive[shooter]):
            return None
        eyes = self.eye_positions()
        eye_s = eyes[shooter]
        shooter_ct = bool(is_ct[shooter])
        cur_yaw = float(self.yaw[shooter])
        cur_pitch = float(self.pitch[shooter])

        best: tuple[float, int, float, float, float] | None = None
        for tgt in range(self.num_players):
            if tgt == shooter or not bool(self.alive[tgt]) or bool(is_ct[tgt]) == shooter_ct:
                continue
            f_tgt = self.positions[tgt]
            dk = float(self.duck_amount[tgt])
            head_pt = np.array([f_tgt[0], f_tgt[1], f_tgt[2] + 61.0 - 17.0 * dk], dtype=np.float32)
            chest_pt = np.array([f_tgt[0], f_tgt[1], f_tgt[2] + 46.0 - 12.0 * dk], dtype=np.float32)

            rel_c = chest_pt - eye_s
            dist = float(np.linalg.norm(rel_c))
            if dist < 8.0 or dist > max_dist:
                continue

            aim_pt: np.ndarray | None = None
            # Prefer upper-chest/head with verified 3D LOS so headglitches work and walls block!
            for pt in (chest_pt, head_pt):
                if self.collider is None or self.collider.has_line_of_sight(eye_s, pt):
                    aim_pt = pt
                    break
            if aim_pt is None:
                continue

            rel = aim_pt - eye_s
            d_xy = max(float(math.hypot(float(rel[0]), float(rel[1]))), 1e-4)
            target_yaw = math.degrees(math.atan2(float(rel[1]), float(rel[0])))
            target_pitch = math.degrees(math.atan2(-float(rel[2]), d_xy))
            dyaw = ((target_yaw - cur_yaw + 180.0) % 360.0) - 180.0
            dpitch = target_pitch - cur_pitch
            if abs(dyaw) > max_fov_yaw_deg or abs(dpitch) > max_fov_pitch_deg:
                continue

            ang_err = math.hypot(dyaw, dpitch)
            if best is None or ang_err < best[0]:
                best = (ang_err, tgt, dyaw, dpitch, dist)

        if best is None:
            return None
        return best[1], best[2], best[3], best[4]

    def resolve_weapon_shot(
        self,
        shooter: int,
        is_ct: np.ndarray,
        hp: np.ndarray,
        *,
        fire_pressed: bool,
        step_dt: float | None = None,
    ) -> list[CS2CombatHit]:
        """Advance weapon cooldown and resolve 3D hitscan/melee damage against alive enemies."""
        dt = (1.0 / float(self.step_hz)) if step_dt is None else float(step_dt)
        self.fire_cooldown[shooter] = max(0.0, float(self.fire_cooldown[shooter]) - dt)
        if not bool(self.alive[shooter]) or not fire_pressed:
            self.recoil_index[shooter] = max(0.0, float(self.recoil_index[shooter]) - 4.0 * dt)
            return []

        if float(self.fire_cooldown[shooter]) > 1e-4:
            return []

        wid = int(self.weapon_ids[shooter])
        wstats = cs2_weapon_stats(wid)
        if not wstats.can_shoot:
            return []

        # Automatic weapons (~600-666 RPM) fire 1-2 rounds per 125ms step; bolt/pistols obey cooldown.
        rec_prev = float(self.recoil_index[shooter])
        if wstats.cooldown_sec < dt:
            n_rounds = 2 if (int(round(rec_prev * 2.0)) % 2 == 1) else 1
            self.fire_cooldown[shooter] = 0.0
        else:
            n_rounds = 1
            self.fire_cooldown[shooter] = max(0.0, wstats.cooldown_sec - dt)

        eyes = self.eye_positions()
        eye_s = eyes[shooter].astype(np.float64)
        shooter_ct = bool(is_ct[shooter])
        in_air = not bool(self.grounded[shooter])
        unscoped_sniper = wstats.is_sniper and not bool(self.scoped[shooter])

        hits: list[CS2CombatHit] = []
        for r_i in range(n_rounds):
            if not bool(self.alive[shooter]):
                break
            rec = float(self.recoil_index[shooter])
            self.recoil_index[shooter] = min(8.0, rec + 1.0)
            # Mild vertical recoil kick on sustained spray (negative pitch = kick upward in CS2).
            recoil_pitch = -min(1.6, 0.25 * rec) if not wstats.is_sniper else 0.0
            pitch_rad = math.radians(float(np.clip(float(self.pitch[shooter]) + recoil_pitch, -89.0, 89.0)))
            yaw_rad = math.radians(float(self.yaw[shooter]))
            ray_d = np.array(
                [
                    math.cos(pitch_rad) * math.cos(yaw_rad),
                    math.cos(pitch_rad) * math.sin(yaw_rad),
                    -math.sin(pitch_rad),
                ],
                dtype=np.float64,
            )

            # Hitbox radii (Source units) with movement/noscope spread penalty.
            acc_scale = 0.35 if in_air else (0.30 if unscoped_sniper else 1.0)
            best_u = float(wstats.max_range)
            best_tgt: int | None = None
            best_hs = False
            best_pt: np.ndarray | None = None

            for tgt in range(self.num_players):
                if tgt == shooter or not bool(self.alive[tgt]) or bool(is_ct[tgt]) == shooter_ct:
                    continue
                f_tgt = self.positions[tgt].astype(np.float64)
                dk = float(self.duck_amount[tgt])
                head_c = f_tgt + np.array([0.0, 0.0, 61.0 - 17.0 * dk])
                rel_h = head_c - eye_s
                u_h = float(np.dot(rel_h, ray_d))
                if 1.0 < u_h <= best_u:
                    # 1.2 deg discretization grace capped at +12u so 65-bin policy headshots land cleanly.
                    grace_h = min(12.0, u_h * math.tan(math.radians(1.2))) * acc_scale
                    r_head = 8.0 * acc_scale + grace_h
                    perp_h = float(np.linalg.norm(rel_h - u_h * ray_d))
                    if perp_h <= r_head:
                        if self.collider is None or self.collider.has_line_of_sight(eye_s, head_c):
                            best_u = u_h
                            best_tgt = tgt
                            best_hs = True
                            best_pt = head_c
                            continue

                # Torso capsule segment `[z + 18, z + 51 - 14 * dk]`.
                seg_a = f_tgt + np.array([0.0, 0.0, 18.0])
                seg_b = f_tgt + np.array([0.0, 0.0, 51.0 - 14.0 * dk])
                mid_c = 0.5 * (seg_a + seg_b)
                u_m = float(np.dot(mid_c - eye_s, ray_d))
                if not (1.0 < u_m <= best_u):
                    continue
                # Closest point between ray `eye_s + u * ray_d` and vertical segment `[seg_a, seg_b]`.
                # Along `u_m`, clamp Z of ray point onto `[seg_a[2], seg_b[2]]` and refine `u`.
                ray_pt = eye_s + u_m * ray_d
                clamped_z = float(np.clip(ray_pt[2], seg_a[2], seg_b[2]))
                body_pt = np.array([f_tgt[0], f_tgt[1], clamped_z], dtype=np.float64)
                u_b = float(np.dot(body_pt - eye_s, ray_d))
                if not (1.0 < u_b <= best_u):
                    continue
                grace_b = min(22.0, u_b * math.tan(math.radians(2.0))) * acc_scale
                r_body = (24.0 if wstats.is_melee else 16.5 * acc_scale + grace_b)
                perp_b = float(np.linalg.norm((body_pt - eye_s) - u_b * ray_d))
                if perp_b <= r_body:
                    if self.collider is None or self.collider.has_line_of_sight(eye_s, body_pt):
                        best_u = u_b
                        best_tgt = tgt
                        best_hs = False
                        best_pt = body_pt

            if best_tgt is None or best_pt is None:
                continue

            base_dmg = wstats.head_dmg if best_hs else wstats.body_dmg
            # Gentle distance drop-off (~2% per 500u for rifles/pistols; snipers hold lethality).
            falloff = 0.99 ** (best_u / 500.0) if wstats.is_sniper else 0.96 ** (best_u / 500.0)
            dmg = max(1, int(round(base_dmg * falloff)))
            prev_v_hp = float(hp[best_tgt])
            new_v_hp = max(0.0, prev_v_hp - float(dmg))
            hp[best_tgt] = new_v_hp
            killed = new_v_hp <= 0.0
            if killed:
                hp[best_tgt] = 0.0
                self.alive[best_tgt] = False
                self.velocities[best_tgt, :2] = 0.0
            hits.append(
                CS2CombatHit(
                    attacker_id=int(shooter),
                    victim_id=int(best_tgt),
                    weapon_id=wid,
                    weapon_name=wstats.name,
                    dmg_health=dmg,
                    headshot=best_hs,
                    killed=killed,
                )
            )
            if r_i == 0 and killed:
                break

        return hits


def sync_engine_slot_kinematics(
    engine: Any,
    slot_idx: int,
    stepper: CS2PhysicsStepper,
    *,
    alive: np.ndarray,
    hp: np.ndarray,
    bomb_planted: bool,
    bomb_coords: np.ndarray,
) -> None:
    """Propagate grounded CS2 positions & eye poses back into `MockWorldEngine` / `FactDiTWorldEngine`."""
    slots = getattr(engine, "_slots", None)
    if not isinstance(slots, list) or not (0 <= slot_idx < len(slots)):
        return
    slot_st = slots[slot_idx]
    pos_copy = stepper.positions.copy()
    alive_copy = np.asarray(alive, dtype=bool).copy()
    hp_copy = np.asarray(hp, dtype=np.float32).copy()
    bc_copy = np.asarray(bomb_coords, dtype=np.float32).copy()

    # FactDiTWorldEngine slot state
    if hasattr(slot_st, "last_telemetry") and isinstance(slot_st.last_telemetry, dict):
        slot_st.last_telemetry["player_positions"] = pos_copy
        slot_st.last_telemetry["alive"] = alive_copy
        slot_st.last_telemetry["player_hp"] = hp_copy
        slot_st.last_telemetry["bomb_planted"] = bool(bomb_planted)
        slot_st.last_telemetry["bomb_coords"] = bc_copy
    if hasattr(slot_st, "view_eye") and hasattr(slot_st, "view_player_slots"):
        eyes = stepper.eye_positions()
        for v_i, p_slot in enumerate(slot_st.view_player_slots):
            if 0 <= int(p_slot) < stepper.num_players:
                slot_st.view_eye[v_i] = eyes[int(p_slot)]
                if hasattr(slot_st, "view_pitch"):
                    slot_st.view_pitch[v_i] = stepper.pitch[int(p_slot)]
                if hasattr(slot_st, "view_yaw"):
                    slot_st.view_yaw[v_i] = stepper.yaw[int(p_slot)]
                if hasattr(slot_st, "view_scoped"):
                    slot_st.view_scoped[v_i] = stepper.scoped[int(p_slot)]

    # MockWorldEngine slot state
    if hasattr(slot_st, "positions"):
        slot_st.positions = pos_copy
    if hasattr(slot_st, "alive"):
        slot_st.alive = alive_copy
    if hasattr(slot_st, "hp"):
        slot_st.hp = hp_copy
    if hasattr(slot_st, "pitch") and isinstance(getattr(slot_st, "pitch"), np.ndarray):
        if slot_st.pitch.shape == stepper.pitch.shape:
            slot_st.pitch = stepper.pitch.copy()
            slot_st.yaw = stepper.yaw.copy()


class CS2PhysicsEngineWrapper:
    """`WorldEngine` wrapper that constrains any engine (`Mock` or `FactDiT`) to CS2 ground/jump physics.

    Models and RL agents can only move players via legal CS2 inputs (`WASD`, `jump`, `duck`, `walk`,
    `pitch`, `yaw`, `weapon_class`). Any unconstrained 3D position hallucinations from a neural
    telemetry head are replaced or converted into bounded horizontal CS2 ground movement with full
    gravity and `AWMH` floor/wall/ceiling collision.
    """

    def __init__(
        self,
        engine: WorldEngine,
        *,
        map_assets: MapAssetStore | None = None,
        default_map_name: str | None = None,
        step_hz: int = 8,
        num_players: int = 10,
        monotonic_combat: bool = True,
    ) -> None:
        self.engine: Any = engine
        self.map_assets = map_assets if map_assets is not None else MapAssetStore.discover()
        self.default_map_name = default_map_name
        self.step_hz = int(getattr(engine, "step_hz", step_hz))
        self.num_players = int(num_players)
        self.monotonic_combat = bool(monotonic_combat)
        self._steppers: list[CS2PhysicsStepper] = []
        self._prev_hp: list[np.ndarray] = []
        self._planted_coords: list[np.ndarray | None] = []

    @property
    def batch_size(self) -> int:
        return int(self.engine.batch_size)

    @property
    def active_ego_slot(self) -> int:
        return int(self.engine.active_ego_slot)

    def _init_slot_stepper(
        self,
        slot_idx: int,
        res: EngineStepResult,
        ctx: Mapping[str, Any] | None,
    ) -> EngineStepResult:
        map_name = (
            str(ctx["map_name"])
            if ctx is not None and ctx.get("map_name")
            else self.default_map_name
        )
        collider = GLOBAL_COLLIDER_CACHE.get(self.map_assets, map_name)
        stepper = CS2PhysicsStepper(
            num_players=self.num_players,
            step_hz=self.step_hz,
            collider=collider,
        )
        tel = res.telemetry
        pos = np.asarray(tel["player_positions"], dtype=np.float32).reshape(self.num_players, 3)
        alive = np.asarray(tel["alive"], dtype=bool).reshape(self.num_players)
        hp = np.asarray(tel["player_hp"], dtype=np.float32).reshape(self.num_players)
        pitch = np.asarray(
            res.extra.get("pitch", tel.get("pitch", np.zeros(self.num_players))),
            dtype=np.float32,
        ).reshape(self.num_players)
        yaw = np.asarray(
            res.extra.get("yaw", tel.get("yaw", np.zeros(self.num_players))),
            dtype=np.float32,
        ).reshape(self.num_players)

        vel = (
            np.asarray(ctx["player_velocities"], dtype=np.float32).reshape(self.num_players, 3)
            if ctx is not None and ctx.get("player_velocities") is not None
            else None
        )
        grounded = (
            np.asarray(ctx["grounded"], dtype=bool).reshape(self.num_players)
            if ctx is not None and ctx.get("grounded") is not None
            else None
        )
        duck = (
            np.asarray(ctx["duck_amount"], dtype=np.float32).reshape(self.num_players)
            if ctx is not None and ctx.get("duck_amount") is not None
            else None
        )
        wids = (
            np.asarray(ctx["weapon_ids"], dtype=np.int64).reshape(self.num_players)
            if ctx is not None and ctx.get("weapon_ids") is not None
            else None
        )
        stepper.reset(
            positions=pos,
            alive=alive,
            pitch=pitch,
            yaw=yaw,
            velocities=vel,
            grounded=grounded,
            duck_amount=duck,
            weapon_ids=wids,
            collider=collider,
            snap_grounded_to_floor=True,
        )

        bc = stepper.snap_point_to_floor(np.asarray(tel["bomb_coords"], dtype=np.float32))
        bp = bool(tel["bomb_planted"])
        res.telemetry["player_positions"] = stepper.positions.copy()
        res.telemetry["bomb_coords"] = bc
        res.extra["grounded"] = stepper.grounded.copy()
        res.extra["duck_amount"] = stepper.duck_amount.copy()

        while len(self._steppers) <= slot_idx:
            self._steppers.append(stepper)
            self._prev_hp.append(hp.copy())
            self._planted_coords.append(None)
        self._steppers[slot_idx] = stepper
        self._prev_hp[slot_idx] = hp.copy()
        self._planted_coords[slot_idx] = bc.copy() if bp else None

        sync_engine_slot_kinematics(
            self.engine,
            slot_idx,
            stepper,
            alive=alive,
            hp=hp,
            bomb_planted=bp,
            bomb_coords=bc,
        )
        return res

    def reset_batch(
        self,
        *,
        num_envs: int | None = None,
        seeds: Sequence[int | None] | int | None = None,
        contexts: Sequence[Mapping[str, Any] | None] | Mapping[str, Any] | None = None,
    ) -> list[EngineStepResult]:
        raw_results: list[EngineStepResult] = self.engine.reset_batch(
            num_envs=num_envs,
            seeds=seeds,
            contexts=contexts,
        )
        eff_b = len(raw_results)
        if contexts is None:
            ctx_list: list[Mapping[str, Any] | None] = [None] * eff_b
        elif isinstance(contexts, Mapping):
            ctx_list = [contexts] * eff_b
        else:
            ctx_list = list(contexts)
        self._steppers = []
        self._prev_hp = []
        self._planted_coords = []
        return [self._init_slot_stepper(b, raw_results[b], ctx_list[b]) for b in range(eff_b)]

    def reset_slots(
        self,
        slot_indices: Sequence[int],
        *,
        seeds: Sequence[int | None] | None = None,
        contexts: Sequence[Mapping[str, Any] | None] | None = None,
    ) -> list[EngineStepResult]:
        indices = [int(i) for i in slot_indices]
        raw_results: list[EngineStepResult] = self.engine.reset_slots(
            indices,
            seeds=seeds,
            contexts=contexts,
        )
        ctx_list = [None] * len(indices) if contexts is None else list(contexts)
        return [
            self._init_slot_stepper(indices[idx], raw_results[idx], ctx_list[idx])
            for idx in range(len(indices))
        ]

    def step_batch(
        self,
        batch_view_actions: Sequence[Sequence[Mapping[str, Any]] | Mapping[str, Any]],
    ) -> list[EngineStepResult]:
        raw_results: list[EngineStepResult] = self.engine.step_batch(batch_view_actions)
        noop_btn = np.zeros(NUM_BUTTONS, dtype=np.float32)
        dt = 1.0 / float(self.step_hz)

        for b, res in enumerate(raw_results):
            stepper = self._steppers[b]
            view_slots = [int(s) for s in res.extra.get("view_player_slots", [0])]
            acts_in = batch_view_actions[b]
            if isinstance(acts_in, Mapping):
                act_list: list[Mapping[str, Any]] = [acts_in]
            else:
                act_list = list(acts_in)

            tel = res.telemetry
            raw_alive = np.asarray(tel["alive"], dtype=bool).reshape(self.num_players)
            raw_hp = np.asarray(tel["player_hp"], dtype=np.float32).reshape(self.num_players)
            if self.monotonic_combat:
                raw_hp = np.minimum(raw_hp, self._prev_hp[b])
            alive_np, hp_np = stepper.sync_alive_and_combat(
                raw_alive,
                raw_hp,
                monotonic_combat=self.monotonic_combat,
            )
            self._prev_hp[b] = hp_np.copy()

            pred_pos = np.asarray(tel["player_positions"], dtype=np.float32).reshape(
                self.num_players, 3
            )
            acted_slots: set[int] = set()
            for v_i, p_slot in enumerate(view_slots):
                if v_i < len(act_list) and 0 <= p_slot < self.num_players:
                    act = act_list[v_i]
                    stepper.step_player_substeps(
                        p_slot,
                        delta_pitch=float(act.get("delta_pitch", 0.0)),
                        delta_yaw=float(act.get("delta_yaw", 0.0)),
                        buttons=np.asarray(act.get("buttons", noop_btn), dtype=np.float32),
                        weapon_class=int(act.get("weapon_class", 0)),
                    )
                    acted_slots.add(p_slot)

            # Unviewed players (when num_views < 10) can only move along ground within CS2 speed caps.
            for p_slot in range(self.num_players):
                if p_slot in acted_slots:
                    continue
                guided_xy: np.ndarray | None = None
                if alive_np[p_slot] and np.all(np.isfinite(pred_pos[p_slot, :2])):
                    delta_xy = pred_pos[p_slot, :2] - stepper.positions[p_slot, :2]
                    dist_xy = float(np.hypot(float(delta_xy[0]), float(delta_xy[1])))
                    # Ignore catastrophic world-model teleports (> 60 u in one 0.125s step = 480 u/s).
                    if 0.5 < dist_xy <= 60.0:
                        guided_xy = delta_xy / dt
                stepper.step_player_substeps(
                    p_slot,
                    delta_pitch=0.0,
                    delta_yaw=0.0,
                    buttons=noop_btn,
                    guided_wish_xy=guided_xy,
                )

            bp = bool(tel["bomb_planted"])
            if bp:
                if self._planted_coords[b] is None:
                    self._planted_coords[b] = stepper.snap_point_to_floor(
                        np.asarray(tel["bomb_coords"], dtype=np.float32)
                    )
                bc = self._planted_coords[b].copy()
            else:
                self._planted_coords[b] = None
                bc = stepper.snap_point_to_floor(np.asarray(tel["bomb_coords"], dtype=np.float32))

            res.telemetry["alive"] = alive_np.copy()
            res.telemetry["player_hp"] = hp_np.copy()
            res.telemetry["player_positions"] = stepper.positions.copy()
            res.telemetry["bomb_coords"] = bc
            res.extra["pitch"] = stepper.pitch.copy()
            res.extra["yaw"] = stepper.yaw.copy()
            res.extra["grounded"] = stepper.grounded.copy()
            res.extra["duck_amount"] = stepper.duck_amount.copy()

            sync_engine_slot_kinematics(
                self.engine,
                b,
                stepper,
                alive=alive_np,
                hp=hp_np,
                bomb_planted=bp,
                bomb_coords=bc,
            )

        return raw_results

    def reset(
        self,
        *,
        seed: int | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> EngineStepResult:
        return self.reset_batch(num_envs=1, seeds=[seed], contexts=[context])[0]

    def step(
        self,
        view_actions: Sequence[Mapping[str, Any]] | Mapping[str, Any],
    ) -> EngineStepResult:
        return self.step_batch([view_actions])[0]

    def close(self) -> None:
        self._steppers.clear()
        self._prev_hp.clear()
        self._planted_coords.clear()
        self.engine.close()


__all__ = [
    "CS2_DEFAULT_RUN_SPEED",
    "CS2_DUCK_HEIGHT",
    "CS2_DUCK_SPEED_CAP",
    "CS2_EYE_HEIGHT_DUCK",
    "CS2_EYE_HEIGHT_STAND",
    "CS2_GRAVITY",
    "CS2_JUMP_IMPULSE",
    "CS2_PLAYER_RADIUS",
    "CS2_STAND_HEIGHT",
    "CS2_STEP_SIZE",
    "CS2_SUBSTEP_HZ",
    "CS2_WALKABLE_MIN_NZ",
    "CS2_WEAPON_MAX_SPEED",
    "CS2_WEAPON_STATS",
    "CS2CombatHit",
    "CS2PhysicsEngineWrapper",
    "CS2PhysicsStepper",
    "CS2WeaponStats",
    "GLOBAL_COLLIDER_CACHE",
    "MapColliderCache",
    "MapCollisionWorld",
    "cs2_max_speed",
    "cs2_weapon_stats",
    "sync_engine_slot_kinematics",
    "weapon_class_to_weapon_id",
]
