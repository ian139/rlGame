"""Live CS2 server bridge protocol, exact Stage 1 feature encoding, and step rewards."""

from __future__ import annotations

import http.client
import json
import math
import threading
import urllib.parse
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np

from cs2rl.data.parquet_trajectory import (
    GLOBAL_FEATURE_DIM,
    MAP_NAMES,
    PARQUET_GLOBAL_FEATURE_NAMES,
    PARQUET_PLAYER_FEATURE_NAMES,
    PLAYER_FEATURE_DIM,
    NormStats,
    RewardConfig,
)
from cs2rl.models.action_space import ActionSpace

_P_IDX: dict[str, int] = {name: i for i, name in enumerate(PARQUET_PLAYER_FEATURE_NAMES)}
_G_IDX: dict[str, int] = {name: i for i, name in enumerate(PARQUET_GLOBAL_FEATURE_NAMES)}

_RIFLE_IDS: frozenset[int] = frozenset({7, 16, 60, 10, 13, 8, 39})
_SNIPER_IDS: frozenset[int] = frozenset({9, 40})
_SMG_SHOTGUN_IDS: frozenset[int] = frozenset({17, 34, 33, 23, 24, 19, 26, 25, 27, 29, 35, 28, 14})
_PISTOL_IDS: frozenset[int] = frozenset({1, 4, 61, 32, 36, 30, 3, 2, 63, 64, 31})
_KNIFE_IDS: frozenset[int] = frozenset({42, 59})
_UTIL_C4_IDS: frozenset[int] = frozenset({43, 44, 45, 46, 47, 48, 49})
_HE_MOLO_IDS: frozenset[int] = frozenset({44, 46, 48})
_RIFLE_OR_SMG_IDS: frozenset[int] = _RIFLE_IDS | _SMG_SHOTGUN_IDS


@dataclass(frozen=True)
class LivePlayerState:
    """Per-player state snapshot emitted by CS2RLBridge."""

    slot: int
    user_id: int = -1
    steam_id: int = 0
    name: str = ""
    is_bot: bool = True
    team_num: int = 0  # 2=T, 3=CT
    player_alive: bool = False
    health: float = 0.0
    armor_value: float = 0.0
    has_helmet: bool = False
    has_defuser: bool = False
    has_bomb: bool = False
    balance: float = 0.0
    kills: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    pos_x: float = 0.0
    pos_y: float = 0.0
    pos_z: float = 0.0
    vel_x: float = 0.0
    vel_y: float = 0.0
    vel_z: float = 0.0
    grounded: bool = True
    duck_amount: float = 0.0
    is_scoped: bool = False
    zoom_level: float = 0.0
    is_reloading: bool = False
    ammo_clip: float = 0.0
    ammo_reserve: float = 0.0
    ammo_reserve_present: bool = False
    flash_duration: float = 0.0
    took_fire_damage: bool = False
    active_weapon_id: int = 0
    inventory_ids: tuple[int, ...] = ()
    spotted: bool = False
    spotted_by_slots: tuple[int, ...] = ()
    fov: int = 90
    plant_progress: float = 0.0  # 0-1 while planting (C4 in hand, arming)
    defuse_progress: float = 0.0  # 0-1 while defusing

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> LivePlayerState:
        inv_raw = raw.get("inventory_ids") or ()
        inv_tuple = tuple(int(x) for x in inv_raw if x is not None)
        spotted_raw = raw.get("spotted_by_slots") or ()
        spotted_by_tuple = tuple(int(x) for x in spotted_raw if x is not None)
        fov_raw = raw.get("fov", 90)
        fov_val = int(fov_raw) if fov_raw is not None else 90
        return cls(
            slot=int(raw.get("slot", -1)),
            user_id=int(raw.get("user_id", -1)),
            steam_id=int(raw.get("steam_id", 0)),
            name=str(raw.get("name", "")),
            is_bot=bool(raw.get("is_bot", True)),
            team_num=int(raw.get("team_num", 0)),
            player_alive=bool(raw.get("player_alive", False)),
            health=float(raw.get("health", 0.0)),
            armor_value=float(raw.get("armor_value", 0.0)),
            has_helmet=bool(raw.get("has_helmet", False)),
            has_defuser=bool(raw.get("has_defuser", False)),
            has_bomb=bool(raw.get("has_bomb", False)),
            balance=float(raw.get("balance", 0.0)),
            kills=float(raw.get("kills", 0.0)),
            pitch=float(raw.get("pitch", 0.0)),
            yaw=float(raw.get("yaw", 0.0)),
            pos_x=float(raw.get("pos_x", 0.0)),
            pos_y=float(raw.get("pos_y", 0.0)),
            pos_z=float(raw.get("pos_z", 0.0)),
            vel_x=float(raw.get("vel_x", 0.0)),
            vel_y=float(raw.get("vel_y", 0.0)),
            vel_z=float(raw.get("vel_z", 0.0)),
            grounded=bool(raw.get("grounded", True)),
            duck_amount=float(raw.get("duck_amount", 0.0)),
            is_scoped=bool(raw.get("is_scoped", False)),
            zoom_level=float(raw.get("zoom_level", 0.0)),
            is_reloading=bool(raw.get("is_reloading", False)),
            ammo_clip=float(raw.get("ammo_clip", 0.0)),
            ammo_reserve=float(raw.get("ammo_reserve", 0.0)),
            ammo_reserve_present=bool(raw.get("ammo_reserve_present", False)),
            flash_duration=float(raw.get("flash_duration", 0.0)),
            took_fire_damage=bool(raw.get("took_fire_damage", False)),
            active_weapon_id=int(raw.get("active_weapon_id", 0)),
            inventory_ids=inv_tuple,
            spotted=bool(raw.get("spotted", False)),
            spotted_by_slots=spotted_by_tuple,
            fov=fov_val,
            plant_progress=float(raw.get("plant_progress", 0.0)),
            defuse_progress=float(raw.get("defuse_progress", 0.0)),
        )


@dataclass(frozen=True)
class LiveServerSnapshot:
    """Full 10-player server state snapshot plus drained step events."""

    tick: int = 0
    server_time: float = 0.0
    map_name: str = ""
    round_idx: int = 0
    round_phase: str = "warmup"
    round_time_elapsed_sec: float = 0.0
    ct_score: int = 0
    t_score: int = 0
    bomb_planted: bool = False
    time_since_plant_sec: float = 0.0
    bomb_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    bomb_site: str = ""
    bomb_state: int = 0  # 0 absent, 1 carried, 2 dropped, 3 planted, 4 defused, 5 exploded
    bomb_carrier_slot: int = -1
    round_winner: str = ""
    round_end_reason: str = ""
    scenario_applied: bool = True
    scenario_name: str = ""
    players: tuple[LivePlayerState, ...] = ()
    events: tuple[dict[str, Any], ...] = field(default_factory=tuple)

    @classmethod
    def from_response(cls, payload: Mapping[str, Any]) -> LiveServerSnapshot:
        state = payload.get("state", payload)
        bpos_raw = state.get("bomb_pos") or (0.0, 0.0, 0.0)
        bpos = (
            float(bpos_raw[0]) if len(bpos_raw) > 0 else 0.0,
            float(bpos_raw[1]) if len(bpos_raw) > 1 else 0.0,
            float(bpos_raw[2]) if len(bpos_raw) > 2 else 0.0,
        )
        players_raw = state.get("players") or ()
        players = tuple(LivePlayerState.from_dict(p) for p in players_raw)
        events_raw = payload.get("events") or ()
        events = tuple(dict(e) for e in events_raw if isinstance(e, Mapping))
        return cls(
            tick=int(state.get("tick", 0)),
            server_time=float(state.get("server_time", 0.0)),
            map_name=str(state.get("map_name", "")),
            round_idx=int(state.get("round_idx", 0)),
            round_phase=str(state.get("round_phase", "warmup")),
            round_time_elapsed_sec=float(state.get("round_time_elapsed_sec", 0.0)),
            ct_score=int(state.get("ct_score", 0)),
            t_score=int(state.get("t_score", 0)),
            bomb_planted=bool(state.get("bomb_planted", False)),
            time_since_plant_sec=float(state.get("time_since_plant_sec", 0.0)),
            bomb_pos=bpos,
            bomb_site=str(state.get("bomb_site", "")),
            bomb_state=int(state.get("bomb_state", 0)),
            bomb_carrier_slot=int(state.get("bomb_carrier_slot", -1)),
            round_winner=str(state.get("round_winner", "")),
            round_end_reason=str(state.get("round_end_reason", "")),
            scenario_applied=bool(state.get("scenario_applied", True)),
            scenario_name=str(state.get("scenario_name", "")),
            players=players,
            events=events,
        )


@dataclass(frozen=True)
class EncodedCriticState:
    """Normalized Stage 1 `SetIQLCritic` input tensors for a single live step."""

    own_team: np.ndarray  # (5, 42) float32
    own_mask: np.ndarray  # (5,) bool
    opp_team: np.ndarray  # (5, 42) float32
    opp_mask: np.ndarray  # (5,) bool
    global_state: np.ndarray  # (27,) float32
    ego_own_idx: int
    ego_slot: int
    ego_is_ct: bool
    ego_alive: bool


def encode_live_player_features(
    player: LivePlayerState,
    action_space: ActionSpace | None = None,
) -> np.ndarray:
    """Encode one `LivePlayerState` into the exact 42-dim `SetIQLCritic` feature vector."""
    space = action_space or ActionSpace()
    feat = np.zeros(PLAYER_FEATURE_DIM, dtype=np.float32)

    pitch_rad = math.radians(player.pitch)
    yaw_rad = math.radians(player.yaw)
    speed = math.sqrt(
        player.vel_x * player.vel_x + player.vel_y * player.vel_y + player.vel_z * player.vel_z
    )

    aw = int(player.active_weapon_id)
    wpn_none = 1.0 if aw == 0 else 0.0
    wpn_rifle = 1.0 if aw in _RIFLE_IDS else 0.0
    wpn_sniper = 1.0 if aw in _SNIPER_IDS else 0.0
    wpn_smg_shotgun = 1.0 if aw in _SMG_SHOTGUN_IDS else 0.0
    wpn_pistol = 1.0 if aw in _PISTOL_IDS else 0.0
    wpn_knife = 1.0 if (aw in _KNIFE_IDS or (500 <= aw <= 530)) else 0.0
    wpn_util_c4 = 1.0 if aw in _UTIL_C4_IDS else 0.0
    wpn_cls = float(space.encode_weapon_select(np.array([aw], dtype=np.int64))[0])
    wpn_denom = float(max(1, space.config.num_weapon_classes - 1))
    active_weapon_class_norm = wpn_cls / wpn_denom

    inv_rifle_smg = 0.0
    inv_sniper = 0.0
    inv_flash = 0.0
    inv_smoke = 0.0
    inv_he_molo = 0.0
    for wid in player.inventory_ids:
        if wid in _RIFLE_OR_SMG_IDS:
            inv_rifle_smg = 1.0
        if wid in _SNIPER_IDS:
            inv_sniper = 1.0
        if wid == 43:
            inv_flash = 1.0
        elif wid == 45:
            inv_smoke = 1.0
        elif wid in _HE_MOLO_IDS:
            inv_he_molo = 1.0

    values = (
        math.sin(pitch_rad),
        math.cos(pitch_rad),
        math.sin(yaw_rad),
        math.cos(yaw_rad),
        player.pos_x,
        player.pos_y,
        player.pos_z,
        player.vel_x,
        player.vel_y,
        player.vel_z,
        speed,
        1.0 if player.grounded else 0.0,
        player.duck_amount,
        1.0 if player.is_scoped else 0.0,
        player.zoom_level,
        1.0 if player.is_reloading else 0.0,
        player.ammo_clip,
        player.ammo_reserve if player.ammo_reserve_present else 0.0,
        1.0 if player.ammo_reserve_present else 0.0,
        1.0 if player.player_alive else 0.0,
        player.health if player.player_alive else 0.0,
        player.armor_value if player.player_alive else 0.0,
        1.0 if player.has_helmet else 0.0,
        1.0 if player.has_defuser else 0.0,
        1.0 if player.has_bomb else 0.0,
        player.balance,
        player.flash_duration,
        1.0 if player.took_fire_damage else 0.0,
        player.kills,
        wpn_none,
        wpn_rifle,
        wpn_sniper,
        wpn_smg_shotgun,
        wpn_pistol,
        wpn_knife,
        wpn_util_c4,
        active_weapon_class_norm,
        inv_rifle_smg,
        inv_sniper,
        inv_flash,
        inv_smoke,
        inv_he_molo,
    )
    feat[:] = np.nan_to_num(np.asarray(values, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return feat


def select_ego_player(
    snapshot: LiveServerSnapshot,
    *,
    ego_name: str | None = None,
    ego_slot: int | None = None,
) -> LivePlayerState | None:
    """Resolve the controlled ego player: matching slot, matching name, or first human.

    Never falls back to a bot: a worker whose client has dropped would otherwise report a bot's
    combat stats against frames of a menu or a black screen.
    """
    if ego_slot is not None:
        for p in snapshot.players:
            if p.slot == ego_slot:
                return p
    if ego_name:
        target = ego_name.strip().lower()
        for p in snapshot.players:
            if p.name.strip().lower() == target:
                return p
    for p in snapshot.players:
        if not p.is_bot and p.team_num in (2, 3):
            return p
    return None


_CS2_PLAYER_HALF_WIDTH: float = 16.0
_CS2_STAND_HEIGHT: float = 72.0
_CS2_DUCK_HEIGHT_DELTA: float = 18.0
_CS2_EYE_STAND: float = 64.0
_CS2_EYE_DUCK_DELTA: float = 18.0
_CS2_CHEST_STAND: float = 46.0
_CS2_CHEST_DUCK_DELTA: float = 12.0
_CS2_HEAD_STAND: float = 61.0
_CS2_HEAD_DUCK_DELTA: float = 17.0
_AABB_CORNERS_UNIT: tuple[tuple[int, int, int], ...] = (
    (-1, -1, 0),
    (1, -1, 0),
    (1, 1, 0),
    (-1, 1, 0),
    (-1, -1, 1),
    (1, -1, 1),
    (1, 1, 1),
    (-1, 1, 1),
)
_AABB_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
)


@dataclass(frozen=True)
class LiveVisibilityTargets:
    """Server-projected visible-enemy supervision targets for the 18x32 visual grid."""

    heatmap: np.ndarray  # (18, 32) float32 in {0.0, 1.0}
    enemy_los: bool
    crosshair_on_enemy: bool
    target_delta_pitch: float
    target_delta_yaw: float
    target_dx_norm: float
    target_dy_norm: float
    nearest_visible_dist: float
    visible_enemy_count: int
    target_slot: int = -1
    target_boxes: tuple[tuple[float, float, float, float], ...] = ()


def _resolve_fov_43_and_intrinsics(
    ego: LivePlayerState,
    *,
    aspect: float = 16.0 / 9.0,
) -> tuple[float, float, float]:
    """Compute Source 2 Hor+ 4:3 FOV and normalized projection scales `(fov_43, fx, fy)`."""
    if ego.fov > 0 and ego.fov != 90:
        fov_43 = float(ego.fov)
    elif ego.is_scoped:
        zl = int(round(ego.zoom_level))
        if zl >= 2:
            fov_43 = 15.0
        elif zl == 1:
            fov_43 = 40.0
        elif ego.active_weapon_id in (8, 39):  # aug / sg556
            fov_43 = 45.0
        else:
            fov_43 = 40.0
    else:
        fov_43 = float(ego.fov) if ego.fov > 0 else 90.0

    fov_43 = max(5.0, min(150.0, fov_43))
    t_half = math.tan(math.radians(fov_43 * 0.5))
    fy = (4.0 / 3.0) / t_half
    fx = fy / max(1e-6, float(aspect))
    return fov_43, fx, fy


_SIM_LOS_EDGE_OFFSETS: tuple[tuple[int, float], ...] = (
    (1, 12.0),
    (1, -12.0),
    (0, 8.0),
    (0, -8.0),
    (2, 12.0),
    (2, -12.0),
)


class _Dust2SimLOSChecker:
    """Thread-safe 9-point geometric LOS checker on the Dust2 collision mesh (fast-sim 5e1095d)."""

    def __init__(self) -> None:
        import cs2rl_sim_core as core

        from cs2rl.sim.assets import load_collision_mesh

        mesh = load_collision_mesh()
        scen_meta = np.array([[3, 100, 2]], dtype=np.int32)
        spawns = np.zeros((1, 2, 8), dtype=np.float32)
        spawns[0, 0] = [3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 7.0, 100.0]
        spawns[0, 1] = [2.0, 100.0, 0.0, 0.0, 180.0, 0.0, 7.0, 100.0]
        self._core = core.SimCore(
            np.ascontiguousarray(mesh.triangles, dtype=np.float32),
            np.ascontiguousarray(mesh.flags, dtype=np.uint8),
            scen_meta,
            spawns,
            1,
            2,
            0,
        )
        self._mask = int(core.BLOCK_VISION)

    def has_los(self, ego: LivePlayerState, target: LivePlayerState) -> bool:
        ego_dk = max(0.0, min(1.0, float(ego.duck_amount)))
        eye_x = float(ego.pos_x)
        eye_y = float(ego.pos_y)
        eye_z = float(ego.pos_z) + _CS2_EYE_STAND - _CS2_EYE_DUCK_DELTA * ego_dk

        dk = max(0.0, min(1.0, float(target.duck_amount)))
        tx = float(target.pos_x)
        ty = float(target.pos_y)
        tz = float(target.pos_z)
        pts = (
            (tx, ty, tz + 62.0 - 18.0 * dk),  # head
            (tx, ty, tz + 44.0 - 12.0 * dk),  # chest
            (tx, ty, tz + 20.0 - 4.0 * dk),   # knee
        )
        dx = tx - eye_x
        dy = ty - eye_y
        horiz = math.hypot(dx, dy)
        sx, sy = (-dy / horiz, dx / horiz) if horiz > 1.0 else (0.0, 1.0)

        a = np.empty((9, 3), dtype=np.float32)
        b = np.empty((9, 3), dtype=np.float32)
        out = np.empty(9, dtype=np.uint8)
        a[:, 0] = eye_x
        a[:, 1] = eye_y
        a[:, 2] = eye_z
        b[0] = pts[0]
        b[1] = pts[1]
        b[2] = pts[2]
        for j, (k, off) in enumerate(_SIM_LOS_EDGE_OFFSETS, start=3):
            px, py, pz = pts[k]
            b[j] = (px + sx * off, py + sy * off, pz)
        self._core.occluded(a, b, self._mask, out)
        return bool(np.any(out == 0))

    def clear_segments(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Per segment `a[i] -> b[i]` (`[N, 3]` world units): True when no vision-blocking geometry is hit."""
        out = np.empty(len(a), dtype=np.uint8)
        self._core.occluded(
            np.ascontiguousarray(a, dtype=np.float32), np.ascontiguousarray(b, dtype=np.float32), self._mask, out
        )
        return out == 0


@lru_cache(maxsize=1)
def _get_dust2_sim_los_checker() -> _Dust2SimLOSChecker | None:
    try:
        return _Dust2SimLOSChecker()
    except Exception:
        return None


def has_geometric_los(map_name: str, ego: LivePlayerState, target: LivePlayerState) -> bool:
    """Return True if `target` has clear 9-point collision-mesh LOS from `ego`'s eye."""
    if "dust2" not in str(map_name).lower():
        return False
    checker = _get_dust2_sim_los_checker()
    if checker is None:
        return False
    return checker.has_los(ego, target)


# Per-player ground truth for perception training and live accuracy reports (eval/label side
# only: never a policy input). Aim points follow the sim's `visible_point` rule: head, chest,
# knees, the first in clear sight.
GT_MAX_OTHERS: int = 9
GT_PLAYER_FIELDS: tuple[str, ...] = (
    "valid",  # 1 for a real row, 0 for padding
    "slot",
    "team",  # 2 = T, 3 = CT
    "is_enemy",
    "alive",
    "in_fov",  # aim point inside the rendered field of view (zoom-aware)
    "clear",  # aim point in clear sight: 1, 0, or -1 when the map has no collision mesh here
    "aim_point",  # 0 head, 1 chest, 2 knees; -1 none in clear sight (offsets then use the head)
    "yaw_off_deg",  # turn needed to put the aim point on the crosshair; positive = left
    "pitch_off_deg",  # positive = below the crosshair (CS2 pitch grows downward)
    "distance",  # eye to aim point, world units
    "height_rel_eye",  # aim point z minus own eye z
)
GT_EGO_FIELDS: tuple[str, ...] = ("is_scoped", "zoom_level", "fov_43")


def _gt_aim_points(p: LivePlayerState) -> np.ndarray:
    dk = max(0.0, min(1.0, float(p.duck_amount)))
    x, y, z = float(p.pos_x), float(p.pos_y), float(p.pos_z)
    return np.array(
        [
            (x, y, z + _CS2_HEAD_STAND - _CS2_HEAD_DUCK_DELTA * dk),
            (x, y, z + _CS2_CHEST_STAND - _CS2_CHEST_DUCK_DELTA * dk),
            (x, y, z + 16.0),
        ],
        dtype=np.float32,
    )


def player_ground_truth(
    snapshot: LiveServerSnapshot,
    ego_slot: int,
    *,
    aspect: float = 16.0 / 9.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Ground truth for every other player, as seen from the ego, from one server snapshot.

    Returns `(players [GT_MAX_OTHERS, len(GT_PLAYER_FIELDS)], ego [len(GT_EGO_FIELDS)])`, float32.
    Rows are the other players in ascending slot, zero-padded (`valid` = 0). Line of sight uses the
    Dust II collision mesh; on other maps `clear` is -1 and offsets use the head.
    """
    rows = np.zeros((GT_MAX_OTHERS, len(GT_PLAYER_FIELDS)), dtype=np.float32)
    ego = next((p for p in snapshot.players if p.slot == ego_slot), None)
    if ego is None:
        return rows, np.zeros(len(GT_EGO_FIELDS), dtype=np.float32)
    fov_43, _, _ = _resolve_fov_43_and_intrinsics(ego, aspect=aspect)
    t_half = math.tan(math.radians(fov_43 * 0.5))
    half_yaw = math.degrees(math.atan(t_half * aspect / (4.0 / 3.0)))
    half_pitch = math.degrees(math.atan(t_half * 0.75))
    ego_gt = np.array([float(ego.is_scoped), float(ego.zoom_level), fov_43], dtype=np.float32)

    others = sorted((p for p in snapshot.players if p.slot != ego_slot and p.team_num in (2, 3)), key=lambda p: p.slot)
    others = others[:GT_MAX_OTHERS]
    if not others:
        return rows, ego_gt
    dk = max(0.0, min(1.0, float(ego.duck_amount)))
    eye = np.array(
        [float(ego.pos_x), float(ego.pos_y), float(ego.pos_z) + _CS2_EYE_STAND - _CS2_EYE_DUCK_DELTA * dk],
        dtype=np.float32,
    )
    pts = np.stack([_gt_aim_points(p) for p in others])  # [n, 3, 3]
    checker = _get_dust2_sim_los_checker() if "dust2" in str(snapshot.map_name).lower() else None
    if checker is not None:
        b = pts.reshape(-1, 3)
        clear = checker.clear_segments(np.repeat(eye[None], len(b), axis=0), b).reshape(len(others), 3)
    else:
        clear = None
    f = {name: i for i, name in enumerate(GT_PLAYER_FIELDS)}
    for k, p in enumerate(others):
        if clear is None:
            idx, clear_flag = -1, -1.0
        else:
            hits = np.flatnonzero(clear[k])
            idx = int(hits[0]) if hits.size else -1
            clear_flag = 1.0 if hits.size else 0.0
        tgt = pts[k, max(idx, 0)]
        d = tgt - eye
        horiz = math.hypot(float(d[0]), float(d[1]))
        yaw_off = (math.degrees(math.atan2(float(d[1]), float(d[0]))) - float(ego.yaw) + 180.0) % 360.0 - 180.0
        pitch_off = -math.degrees(math.atan2(float(d[2]), horiz)) - float(ego.pitch)
        row = rows[k]
        row[f["valid"]] = 1.0
        row[f["slot"]] = p.slot
        row[f["team"]] = p.team_num
        row[f["is_enemy"]] = float(p.team_num != ego.team_num)
        row[f["alive"]] = float(p.player_alive)
        row[f["in_fov"]] = float(abs(yaw_off) <= half_yaw and abs(pitch_off) <= half_pitch)
        row[f["clear"]] = clear_flag
        row[f["aim_point"]] = idx
        row[f["yaw_off_deg"]] = yaw_off
        row[f["pitch_off_deg"]] = pitch_off
        row[f["distance"]] = float(np.linalg.norm(d))
        row[f["height_rel_eye"]] = float(d[2])
    return rows, ego_gt


def project_visible_enemies(
    snapshot: LiveServerSnapshot,
    ego_slot: int | None = None,
    *,
    ego_player: LivePlayerState | None = None,
    require_spotted: bool = True,
    use_sim_los: bool = True,
    teammates: bool = False,
    grid_h: int = 18,
    grid_w: int = 32,
    aspect: float = 16.0 / 9.0,
    aim_height: str = "chest",
    z_near: float = 8.0,
    max_dist: float = 5000.0,
) -> LiveVisibilityTargets:
    """Project unoccluded alive enemy AABBs into 16:9 normalized screen coords and `18x32` heatmap.

    `teammates=True` projects the ego's alive teammates instead (same fields, read "enemy" as
    "teammate"). Pass `require_spotted=False` with it: the spotted mask is an enemy-spotting
    signal, so teammates are then tested against the view frustum only, not for occlusion.
    """
    if aim_height not in ("chest", "head"):
        raise ValueError(f"aim_height must be 'chest' or 'head', got {aim_height!r}")

    ego = (
        ego_player
        if ego_player is not None
        else (
            select_ego_player(snapshot, ego_slot=ego_slot)
            if ego_slot is not None and ego_slot >= 0
            else select_ego_player(snapshot)
        )
    )
    heatmap = np.zeros((grid_h, grid_w), dtype=np.float32)
    if ego is None or not ego.player_alive or ego.team_num not in (2, 3):
        return LiveVisibilityTargets(
            heatmap=heatmap,
            enemy_los=False,
            crosshair_on_enemy=False,
            target_delta_pitch=0.0,
            target_delta_yaw=0.0,
            target_dx_norm=0.0,
            target_dy_norm=0.0,
            nearest_visible_dist=9999.0,
            visible_enemy_count=0,
        )

    ego_duck = max(0.0, min(1.0, float(ego.duck_amount)))
    eye_x = float(ego.pos_x)
    eye_y = float(ego.pos_y)
    eye_z = float(ego.pos_z) + _CS2_EYE_STAND - _CS2_EYE_DUCK_DELTA * ego_duck

    p_rad = math.radians(max(-89.0, min(89.0, float(ego.pitch))))
    y_rad = math.radians(float(ego.yaw))
    cp, sp = math.cos(p_rad), math.sin(p_rad)
    cy, sy = math.cos(y_rad), math.sin(y_rad)
    fwd_x, fwd_y, fwd_z = cp * cy, cp * sy, -sp
    right_x, right_y, right_z = sy, -cy, 0.0
    up_x, up_y, up_z = sp * cy, sp * sy, cp

    _, fx, fy = _resolve_fov_43_and_intrinsics(ego, aspect=aspect)

    visible_count = 0
    crosshair_on_enemy = False
    nearest_dist = 9999.0
    target_boxes: list[tuple[float, float, float, float]] = []

    best_score: tuple[float, float] | None = None
    best_dp = 0.0
    best_dy = 0.0
    best_dx_norm = 0.0
    best_dy_norm = 0.0
    best_slot = -1

    for p in snapshot.players:
        if not p.player_alive or p.team_num not in (2, 3):
            continue
        if (p.team_num == ego.team_num) != teammates or p.slot == ego.slot:
            continue
        if require_spotted:
            is_spotted = ego.slot >= 0 and (ego.slot in p.spotted_by_slots)
            if not is_spotted and not (use_sim_los and has_geometric_los(snapshot.map_name, ego, p)):
                continue

        dk = max(0.0, min(1.0, float(p.duck_amount)))
        box_h = _CS2_STAND_HEIGHT - _CS2_DUCK_HEIGHT_DELTA * dk
        aim_z_off = (
            (_CS2_HEAD_STAND - _CS2_HEAD_DUCK_DELTA * dk)
            if aim_height == "head"
            else (_CS2_CHEST_STAND - _CS2_CHEST_DUCK_DELTA * dk)
        )
        aim_rx = float(p.pos_x) - eye_x
        aim_ry = float(p.pos_y) - eye_y
        aim_rz = float(p.pos_z) + aim_z_off - eye_z
        dist = math.sqrt(aim_rx * aim_rx + aim_ry * aim_ry + aim_rz * aim_rz)
        if dist < 1e-3 or dist > max_dist:
            continue

        cam_corners: list[tuple[float, float, float]] = []
        for sx_u, sy_u, sz_u in _AABB_CORNERS_UNIT:
            wx = float(p.pos_x) + sx_u * _CS2_PLAYER_HALF_WIDTH - eye_x
            wy = float(p.pos_y) + sy_u * _CS2_PLAYER_HALF_WIDTH - eye_y
            wz = float(p.pos_z) + sz_u * box_h - eye_z
            xc = wx * right_x + wy * right_y + wz * right_z
            yc = wx * up_x + wy * up_y + wz * up_z
            zc = wx * fwd_x + wy * fwd_y + wz * fwd_z
            cam_corners.append((xc, yc, zc))

        clipped_pts: list[tuple[float, float, float]] = [
            pt for pt in cam_corners if pt[2] >= z_near
        ]
        for i, j in _AABB_EDGES:
            ci = cam_corners[i]
            cj = cam_corners[j]
            in_i = ci[2] >= z_near
            in_j = cj[2] >= z_near
            if in_i != in_j:
                t = (z_near - ci[2]) / (cj[2] - ci[2])
                clipped_pts.append(
                    (
                        ci[0] + t * (cj[0] - ci[0]),
                        ci[1] + t * (cj[1] - ci[1]),
                        z_near,
                    )
                )

        if not clipped_pts:
            continue

        us = [0.5 + 0.5 * fx * (xc / zc) for xc, _yc, zc in clipped_pts]
        vs = [0.5 + 0.5 * fy * (-yc / zc) for _xc, yc, zc in clipped_pts]
        u_min, u_max = min(us), max(us)
        v_min, v_max = min(vs), max(vs)
        if u_max <= 0.0 or u_min >= 1.0 or v_max <= 0.0 or v_min >= 1.0:
            continue

        x1 = max(0.0, min(1.0, u_min))
        y1 = max(0.0, min(1.0, v_min))
        x2 = max(0.0, min(1.0, u_max))
        y2 = max(0.0, min(1.0, v_max))
        if x2 <= x1 or y2 <= y1:
            continue

        col0 = max(0, min(grid_w - 1, int(math.floor(x1 * grid_w))))
        col1 = max(0, min(grid_w - 1, int(math.floor(max(x1, x2 - 1e-6) * grid_w))))
        row0 = max(0, min(grid_h - 1, int(math.floor(y1 * grid_h))))
        row1 = max(0, min(grid_h - 1, int(math.floor(max(y1, y2 - 1e-6) * grid_h))))
        heatmap[row0 : row1 + 1, col0 : col1 + 1] = 1.0

        visible_count += 1
        target_boxes.append((x1, y1, x2, y2))
        if dist < nearest_dist:
            nearest_dist = dist
        if x1 <= 0.5 <= x2 and y1 <= 0.5 <= y2:
            crosshair_on_enemy = True

        d_xy = max(math.hypot(aim_rx, aim_ry), 1e-4)
        tgt_yaw = math.degrees(math.atan2(aim_ry, aim_rx))
        tgt_pitch = math.degrees(math.atan2(-aim_rz, d_xy))
        dy = ((tgt_yaw - float(ego.yaw) + 180.0) % 360.0) - 180.0
        dp = tgt_pitch - float(ego.pitch)

        aim_zc = aim_rx * fwd_x + aim_ry * fwd_y + aim_rz * fwd_z
        if aim_zc > z_near:
            aim_xc = aim_rx * right_x + aim_ry * right_y + aim_rz * right_z
            aim_yc = aim_rx * up_x + aim_ry * up_y + aim_rz * up_z
            dx_norm = 0.5 * fx * (aim_xc / aim_zc)
            dy_norm = 0.5 * fy * (-aim_yc / aim_zc)
        else:
            dx_norm = 0.5 * (x1 + x2) - 0.5
            dy_norm = 0.5 * (y1 + y2) - 0.5

        score = (math.hypot(dy, dp), dist)
        if best_score is None or score < best_score:
            best_score = score
            best_dp = dp
            best_dy = dy
            best_dx_norm = dx_norm
            best_dy_norm = dy_norm
            best_slot = p.slot

    return LiveVisibilityTargets(
        heatmap=heatmap,
        enemy_los=(visible_count > 0),
        crosshair_on_enemy=crosshair_on_enemy,
        target_delta_pitch=float(best_dp),
        target_delta_yaw=float(best_dy),
        target_dx_norm=float(best_dx_norm),
        target_dy_norm=float(best_dy_norm),
        nearest_visible_dist=float(nearest_dist),
        visible_enemy_count=int(visible_count),
        target_slot=int(best_slot),
        target_boxes=tuple(target_boxes),
    )


def encode_live_critic_state(
    snapshot: LiveServerSnapshot,
    *,
    ego_player: LivePlayerState | None = None,
    norm_stats: NormStats | None = None,
    action_space: ActionSpace | None = None,
    mask_dead_players: bool = True,
) -> EncodedCriticState:
    """Encode a full `LiveServerSnapshot` into normalized Stage 1 `SetIQLCritic` inputs."""
    space = action_space or ActionSpace()
    ego = ego_player or select_ego_player(snapshot)
    ego_is_ct = True if ego is None else (ego.team_num == 3)
    ego_slot = -1 if ego is None else ego.slot
    ego_alive = False if ego is None else bool(ego.player_alive)

    ct_players = sorted([p for p in snapshot.players if p.team_num == 3], key=lambda p: p.slot)[:5]
    t_players = sorted([p for p in snapshot.players if p.team_num == 2], key=lambda p: p.slot)[:5]

    own_players = ct_players if ego_is_ct else t_players
    opp_players = t_players if ego_is_ct else ct_players

    own_raw = np.zeros((5, PLAYER_FEATURE_DIM), dtype=np.float32)
    opp_raw = np.zeros((5, PLAYER_FEATURE_DIM), dtype=np.float32)
    own_present = np.zeros(5, dtype=bool)
    opp_present = np.zeros(5, dtype=bool)
    own_alive = np.zeros(5, dtype=bool)
    opp_alive = np.zeros(5, dtype=bool)

    ego_own_idx = 0
    for idx, p in enumerate(own_players):
        own_raw[idx] = encode_live_player_features(p, space)
        own_present[idx] = True
        own_alive[idx] = bool(p.player_alive)
        if p.slot == ego_slot:
            ego_own_idx = idx

    for idx, p in enumerate(opp_players):
        opp_raw[idx] = encode_live_player_features(p, space)
        opp_present[idx] = True
        opp_alive[idx] = bool(p.player_alive)

    own_mask = (own_present & own_alive) if mask_dead_players else own_present
    opp_mask = (opp_present & opp_alive) if mask_dead_players else opp_present

    own_alive_cnt = float(np.sum(own_alive))
    opp_alive_cnt = float(np.sum(opp_alive))
    own_hp_tot = float(sum(p.health for p in own_players if p.player_alive))
    opp_hp_tot = float(sum(p.health for p in opp_players if p.player_alive))
    own_def_cnt = float(sum(1 for p in own_players if p.player_alive and p.has_defuser))
    own_has_bomb = 1.0 if any(p.player_alive and p.has_bomb for p in own_players) else 0.0

    global_raw = np.zeros(GLOBAL_FEATURE_DIM, dtype=np.float32)
    global_raw[_G_IDX["own_is_ct"]] = 1.0 if ego_is_ct else 0.0
    global_raw[_G_IDX["bomb_planted"]] = 1.0 if snapshot.bomb_planted else 0.0
    if snapshot.bomb_planted:
        global_raw[_G_IDX["time_since_plant_sec"]] = max(0.0, float(snapshot.time_since_plant_sec))
        global_raw[_G_IDX["bomb_pos_x"]] = float(snapshot.bomb_pos[0])
        global_raw[_G_IDX["bomb_pos_y"]] = float(snapshot.bomb_pos[1])
        global_raw[_G_IDX["bomb_pos_z"]] = float(snapshot.bomb_pos[2])
        site_up = snapshot.bomb_site.strip().upper()
        global_raw[_G_IDX["bomb_site_a"]] = 1.0 if "A" in site_up else 0.0
        global_raw[_G_IDX["bomb_site_b"]] = 1.0 if "B" in site_up else 0.0

    global_raw[_G_IDX["round_time_elapsed_sec"]] = max(0.0, float(snapshot.round_time_elapsed_sec))
    global_raw[_G_IDX["own_alive_count"]] = own_alive_cnt
    global_raw[_G_IDX["opp_alive_count"]] = opp_alive_cnt
    global_raw[_G_IDX["alive_diff"]] = own_alive_cnt - opp_alive_cnt
    global_raw[_G_IDX["own_hp_total"]] = own_hp_tot
    global_raw[_G_IDX["opp_hp_total"]] = opp_hp_tot
    global_raw[_G_IDX["hp_diff"]] = own_hp_tot - opp_hp_tot
    global_raw[_G_IDX["own_score"]] = float(snapshot.ct_score if ego_is_ct else snapshot.t_score)
    global_raw[_G_IDX["opp_score"]] = float(snapshot.t_score if ego_is_ct else snapshot.ct_score)
    global_raw[_G_IDX["own_has_defuser_count"]] = own_def_cnt if ego_is_ct else 0.0
    global_raw[_G_IDX["own_has_bomb"]] = 0.0 if ego_is_ct else own_has_bomb

    map_clean = snapshot.map_name.strip().lower()
    if map_clean in MAP_NAMES:
        global_raw[_G_IDX[f"map_{map_clean}"]] = 1.0

    global_raw = np.nan_to_num(global_raw, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    if norm_stats is not None:
        own_out = np.asarray(norm_stats.normalize_player(own_raw, mask=own_mask), dtype=np.float32)
        opp_out = np.asarray(norm_stats.normalize_player(opp_raw, mask=opp_mask), dtype=np.float32)
        global_out = np.asarray(norm_stats.normalize_global(global_raw), dtype=np.float32)
    else:
        own_out = np.where(own_mask[:, None], own_raw, np.float32(0.0)).astype(np.float32)
        opp_out = np.where(opp_mask[:, None], opp_raw, np.float32(0.0)).astype(np.float32)
        global_out = global_raw

    return EncodedCriticState(
        own_team=own_out,
        own_mask=own_mask,
        opp_team=opp_out,
        opp_mask=opp_mask,
        global_state=global_out,
        ego_own_idx=ego_own_idx,
        ego_slot=ego_slot,
        ego_is_ct=ego_is_ct,
        ego_alive=ego_alive,
    )


def compute_live_step_reward(
    events: tuple[dict[str, Any], ...] | list[dict[str, Any]],
    *,
    ego_slot: int,
    ego_is_ct: bool,
    rewards_cfg: RewardConfig | None = None,
    ego_team_damage: float = 0.0,
    ego_teamkill: float = 0.0,
) -> tuple[float, dict[str, float]]:
    """Compute Stage 1 / Parquet-matched dense combat, objective, and terminal step rewards.

    `ego_team_damage` (per HP) and `ego_teamkill` are live-only friendly-fire weights for damage
    the ego deals to its own teammates; the Stage 1 Parquet rewards have no such term.
    """
    cfg = rewards_cfg or RewardConfig()
    ego_team_num = 3 if ego_is_ct else 2
    breakdown: dict[str, float] = {
        "ego_damage": 0.0,
        "ego_team_damage": 0.0,
        "ego_teamkill": 0.0,
        "ego_damage_taken": 0.0,
        "team_damage": 0.0,
        "team_damage_taken": 0.0,
        "ego_kill": 0.0,
        "ego_assist": 0.0,
        "ego_death": 0.0,
        "team_kill": 0.0,
        "team_death": 0.0,
        "bomb_event": 0.0,
        "round_outcome": 0.0,
        "step_penalty": float(cfg.step_penalty),
    }

    for ev in events:
        name = str(ev.get("event", ""))
        if name == "player_hurt":
            dmg = float(np.clip(float(ev.get("dmg_health", 0.0)), 0.0, 100.0))
            if dmg <= 0.0:
                continue
            v_slot = int(ev.get("player_slot", -1))
            a_slot = int(ev.get("attacker_slot", -1))
            v_team = int(ev.get("victim_team", 0))
            a_team = int(ev.get("attacker_team", 0))

            if v_slot == ego_slot:
                breakdown["ego_damage_taken"] += cfg.ego_damage_taken * dmg
            elif v_team == ego_team_num:
                breakdown["team_damage_taken"] += cfg.team_damage_taken * dmg

            if a_team == ego_team_num and (v_team == 0 or v_team != a_team):
                if a_slot == ego_slot:
                    breakdown["ego_damage"] += cfg.ego_damage * dmg
                else:
                    breakdown["team_damage"] += cfg.team_damage * dmg
            elif a_slot == ego_slot and v_slot != ego_slot and v_team == ego_team_num:
                breakdown["ego_team_damage"] += float(ego_team_damage) * dmg

        elif name == "player_death":
            v_slot = int(ev.get("player_slot", -1))
            a_slot = int(ev.get("attacker_slot", -1))
            as_slot = int(ev.get("assister_slot", -1))
            v_team = int(ev.get("victim_team", 0))
            a_team = int(ev.get("attacker_team", 0))
            as_team = int(ev.get("assister_team", 0))

            if v_slot == ego_slot:
                breakdown["ego_death"] += cfg.ego_death
            elif v_team == ego_team_num:
                breakdown["team_death"] += cfg.team_death

            if a_team == ego_team_num and (v_team == 0 or v_team != a_team):
                if a_slot == ego_slot:
                    breakdown["ego_kill"] += cfg.ego_kill
                else:
                    breakdown["team_kill"] += cfg.team_kill
            elif a_slot == ego_slot and v_slot != ego_slot and v_team == ego_team_num:
                breakdown["ego_teamkill"] += float(ego_teamkill)

            if as_slot == ego_slot and as_team == ego_team_num and v_team != as_team:
                breakdown["ego_assist"] += cfg.ego_assist

        elif name == "bomb_planted":
            p_slot = int(ev.get("player_slot", -1))
            if not ego_is_ct:
                if p_slot == ego_slot:
                    breakdown["bomb_event"] += cfg.ego_plant
                else:
                    breakdown["bomb_event"] += cfg.team_plant
            else:
                breakdown["bomb_event"] += cfg.opp_plant

        elif name == "bomb_defused":
            d_slot = int(ev.get("player_slot", -1))
            if ego_is_ct:
                if d_slot == ego_slot:
                    breakdown["bomb_event"] += cfg.ego_defuse
                else:
                    breakdown["bomb_event"] += cfg.team_defuse
            else:
                breakdown["bomb_event"] += cfg.opp_defuse

        elif name == "round_end":
            winner = str(ev.get("winner", "")).strip().upper()
            if winner in ("CT", "T"):
                ego_won = (winner == "CT" and ego_is_ct) or (winner == "T" and not ego_is_ct)
                breakdown["round_outcome"] += cfg.round_win if ego_won else cfg.round_loss

    total = float(sum(breakdown.values()))
    return total, breakdown


class CS2ServerBridgeClient:
    """Zero-dependency HTTP keep-alive client for the localhost CS2RLBridge plugin."""

    def __init__(self, base_url: str = "http://127.0.0.1:27099", timeout_sec: float = 5.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = float(timeout_sec)
        parsed = urllib.parse.urlparse(self.base_url)
        self._host = parsed.hostname or "127.0.0.1"
        self._port = int(parsed.port or (443 if parsed.scheme == "https" else 80))
        self._prefix = parsed.path.rstrip("/")
        self._conn: http.client.HTTPConnection | None = None
        self._lock = threading.Lock()

    def _get_conn(self) -> http.client.HTTPConnection:
        if self._conn is None:
            self._conn = http.client.HTTPConnection(
                self._host, self._port, timeout=self.timeout_sec
            )
        return self._conn

    def _reset_conn(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def close(self) -> None:
        with self._lock:
            self._reset_conn()

    def _request_json(
        self,
        method: str,
        path: str,
        payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        full_path = f"{self._prefix}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Connection": "keep-alive"}
        if data is not None:
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(data))

        with self._lock:
            last_exc: Exception | None = None
            for _attempt in range(2):
                try:
                    conn = self._get_conn()
                    conn.request(method, full_path, body=data, headers=headers)
                    resp = conn.getresponse()
                    raw = resp.read()
                    if resp.status >= 400:
                        raise RuntimeError(
                            f"CS2RLBridge HTTP {resp.status} for {method} {full_path}: "
                            f"{raw.decode('utf-8', errors='replace')[:200]}"
                        )
                    return json.loads(raw.decode("utf-8"))
                except (http.client.HTTPException, OSError) as exc:
                    last_exc = exc
                    self._reset_conn()
            assert last_exc is not None
            raise last_exc

    def health(self) -> dict[str, Any]:
        return self._request_json("GET", "/health")

    def get_state(self, *, drain: bool = True) -> LiveServerSnapshot:
        suffix = "/state?drain=1" if drain else "/state?drain=0"
        payload = self._request_json("GET", suffix)
        return LiveServerSnapshot.from_response(payload)

    def reset_round(
        self,
        *,
        map_name: str | None = None,
        ego_team: str | None = None,
        bot_difficulty: int | None = None,
        freezetime: int | None = None,
        round_time_min: float | None = None,
        round_restart_delay: float | None = None,
        host_timescale: float | None = None,
        full_restart: bool = False,
        slay_unused_bots: bool | None = None,
        scenario_name: str | None = None,
        scenario_spawns: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"full_restart": bool(full_restart)}
        if map_name is not None:
            body["map"] = map_name
        if ego_team is not None:
            body["ego_team"] = ego_team
        if bot_difficulty is not None:
            body["bot_difficulty"] = int(bot_difficulty)
        if freezetime is not None:
            body["freezetime"] = int(freezetime)
        if round_time_min is not None:
            body["round_time_min"] = float(round_time_min)
        if round_restart_delay is not None:
            body["round_restart_delay"] = float(round_restart_delay)
        if host_timescale is not None:
            body["host_timescale"] = float(host_timescale)
        if slay_unused_bots is not None:
            body["slay_unused_bots"] = bool(slay_unused_bots)
        if scenario_name is not None:
            body["scenario_name"] = str(scenario_name)
        if scenario_spawns is not None:
            body["scenario_spawns"] = scenario_spawns
        return self._request_json("POST", "/reset", body)

    def send_command(self, command: str) -> dict[str, Any]:
        return self._request_json("POST", "/cmd", {"command": str(command)})
