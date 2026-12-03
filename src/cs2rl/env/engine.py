"""World-model stepping engines (`MockWorldEngine` and `FactDiTWorldEngine`) for `cs2rl.env`."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cs2rl.data.schema import BUTTON_INDEX, NUM_BUTTONS, plucker_rays_from_cameras
from cs2rl.data.world_dataset import MockImageVAE, compute_anchor_relative_plucker
from cs2rl.env.config import DreamedEnvConfig
from cs2rl.eval.offline_world import decode_latents_to_rgb, load_world_model_checkpoint
from cs2rl.models.action_space import CANONICAL_WEAPON_IDS
from cs2rl.models.world_model import FactDiTConfig, FactDiTWorldModel

_EYE_HEIGHT_STAND: float = 64.0
_EYE_HEIGHT_DUCK: float = 46.0
_DEFAULT_FX: float = 0.75
_SCOPED_FX: float = 2.25
_DEFAULT_FY: float = 1.3333334
_C4_CLASS: int = CANONICAL_WEAPON_IDS.index(49) if 49 in CANONICAL_WEAPON_IDS else -1


def _to_numpy_float32(val: Any) -> np.ndarray:
    """Safely convert any tensor (including `bfloat16`/`float16`) or array to `float32` NumPy."""
    if torch.is_tensor(val):
        return val.detach().to(dtype=torch.float32).cpu().numpy()
    return np.asarray(val, dtype=np.float32)


def _to_numpy_bool(val: Any) -> np.ndarray:
    """Safely convert any tensor (including `bfloat16`) or array to `bool` NumPy."""
    if torch.is_tensor(val):
        return (val.detach().to(dtype=torch.float32) > 0.5).cpu().numpy()
    return np.asarray(val, dtype=bool)


def _to_numpy_int64(val: Any) -> np.ndarray:
    if torch.is_tensor(val):
        return val.detach().to(dtype=torch.long).cpu().numpy()
    return np.asarray(val, dtype=np.int64)


def build_cs2_view_matrix(
    eye: np.ndarray | Sequence[float],
    pitch_deg: float,
    yaw_deg: float,
) -> np.ndarray:
    """Build a 4x4 row-major Source 2 world-to-camera matrix (`+x` right, `+y` up, `-z` forward)."""
    eye_v = np.asarray(eye, dtype=np.float64).reshape(3)
    pitch = math.radians(float(np.clip(pitch_deg, -89.0, 89.0)))
    yaw = math.radians(float(yaw_deg))

    forward = np.array(
        [
            math.cos(pitch) * math.cos(yaw),
            math.cos(pitch) * math.sin(yaw),
            -math.sin(pitch),
        ],
        dtype=np.float64,
    )
    forward /= max(float(np.linalg.norm(forward)), 1e-8)
    up_world = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(forward, up_world)
    r_norm = float(np.linalg.norm(right))
    if r_norm < 1e-6:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        right /= r_norm
    up = np.cross(right, forward)

    rot = np.stack([right, up, -forward], axis=0)
    trans = -rot @ eye_v
    vm = np.eye(4, dtype=np.float32)
    vm[:3, :3] = rot.astype(np.float32)
    vm[:3, 3] = trans.astype(np.float32)
    return vm


def build_cs2_projection(
    fx: float = _DEFAULT_FX,
    fy: float = _DEFAULT_FY,
    z_near: float = 6.5,
    z_far: float = 25000.0,
) -> np.ndarray:
    """Build a 4x4 row-major Source 2 depth-`0..1` projection matrix (`w_clip = -z_cam`)."""
    a = -z_far / (z_far - z_near)
    b = -(z_far * z_near) / (z_far - z_near)
    return np.array(
        [
            [fx, 0.0, 0.0, 0.0],
            [0.0, fy, 0.0, 0.0],
            [0.0, 0.0, a, b],
            [0.0, 0.0, -1.0, 0.0],
        ],
        dtype=np.float32,
    )


def extract_pose_from_view_matrix(vm: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Recover `(eye_xyz, pitch_deg, yaw_deg)` from a 4x4 Source 2 world-to-camera matrix."""
    mat = np.asarray(vm, dtype=np.float64)
    if mat.shape != (4, 4) or not np.all(np.isfinite(mat)) or abs(np.linalg.det(mat[:3, :3])) < 1e-8:
        return np.zeros(3, dtype=np.float32), 0.0, 0.0
    rot = mat[:3, :3]
    eye = -(rot.T @ mat[:3, 3])
    forward = -rot[2, :]
    f_norm = float(np.linalg.norm(forward))
    if f_norm < 1e-8:
        return eye.astype(np.float32), 0.0, 0.0
    forward = forward / f_norm
    pitch_deg = math.degrees(math.asin(float(np.clip(-forward[2], -1.0, 1.0))))
    yaw_deg = math.degrees(math.atan2(float(forward[1]), float(forward[0])))
    return eye.astype(np.float32), float(pitch_deg), float(yaw_deg)


def default_team_mask_is_ct(ego_slot: int, ego_team: str, num_players: int = 10) -> np.ndarray:
    """Assign 5v5 teams (`True` = CT, `False` = T) so `ego_slot` belongs to `ego_team`."""
    half = num_players // 2
    ego_is_ct = str(ego_team).upper() == "CT"
    is_ct = np.zeros(num_players, dtype=bool)
    if ego_slot < half:
        is_ct[:half] = ego_is_ct
        is_ct[half:] = not ego_is_ct
    else:
        is_ct[half:] = ego_is_ct
        is_ct[:half] = not ego_is_ct
    return is_ct


def resolve_context_view_order_and_slots(
    ctx: Mapping[str, Any] | None,
    *,
    target_num_views: int,
    configured_ego_slot: int,
    num_players: int = 10,
) -> tuple[list[int], list[int]]:
    """Determine `(src_view_order, view_player_slots)` so view 0 aligns with ego's player slot.

    - Maps each source view `0..V_src-1` to its telemetry player slot `0..num_players-1` using
      `pov_ids`, `player_ids`, `V_src == num_players` identity, or camera-to-player XY proximity.
    - If `configured_ego_slot` is present among the source views, places that source view at
      index 0 of `src_view_order` so view 0 (ego observation & camera) always matches `ego_slot`.
    - Otherwise keeps source view 0 as ego and reports its actual player slot in
      `view_player_slots[0]` so reward, camera, and death checks stay aligned to the same player.
    """
    default_slots = [configured_ego_slot]
    for s in range(num_players):
        if len(default_slots) >= target_num_views:
            break
        if s != configured_ego_slot:
            default_slots.append(s)

    if ctx is None:
        return list(range(target_num_views)), default_slots

    v_src: int | None = None
    if "latents" in ctx and ctx["latents"] is not None:
        lat = ctx["latents"]
        lat_shape = tuple(lat.shape)
        if len(lat_shape) == 5:
            v_src = int(lat_shape[0])
        elif len(lat_shape) == 6:
            v_src = int(lat_shape[1])
    if v_src is None:
        for vk in ("pov_ids", "player_ids", "view_matrix", "delta_pitch"):
            if vk in ctx and ctx[vk] is not None:
                arr_shape = tuple(np.shape(ctx[vk]))
                if vk in ("pov_ids", "player_ids"):
                    v_src = int(arr_shape[-1])
                    break
                if vk == "view_matrix" and len(arr_shape) in (4, 5):
                    v_src = int(arr_shape[0] if len(arr_shape) == 4 else arr_shape[1])
                    break
                if vk == "delta_pitch" and len(arr_shape) in (2, 3):
                    v_src = int(arr_shape[0] if len(arr_shape) == 2 else arr_shape[1])
                    break

    if v_src is None or v_src <= 0:
        return list(range(target_num_views)), default_slots

    src_slots: list[int] | None = None
    for id_key in ("pov_ids", "player_ids"):
        if id_key in ctx and ctx[id_key] is not None:
            ids_np = _to_numpy_int64(ctx[id_key]).reshape(-1)
            if ids_np.size == v_src and np.all((ids_np >= 0) & (ids_np < num_players)):
                src_slots = [int(x) for x in ids_np.tolist()]
                break

    if src_slots is None and v_src == num_players:
        src_slots = list(range(num_players))

    if (
        src_slots is None
        and "view_matrix" in ctx
        and ctx["view_matrix"] is not None
        and "player_positions" in ctx
        and ctx["player_positions"] is not None
    ):
        vm_np = _to_numpy_float32(ctx["view_matrix"])
        if vm_np.ndim == 5:
            vm_np = vm_np[0]
        pos_np = _to_numpy_float32(ctx["player_positions"])
        if pos_np.ndim >= 3:
            pos_last = pos_np.reshape(-1, num_players, 3)[-1]
        else:
            pos_last = pos_np.reshape(num_players, 3)

        matched: list[int] = []
        used: set[int] = set()
        for v_i in range(v_src):
            eye, _, _ = extract_pose_from_view_matrix(vm_np[v_i, -1])
            dists = np.linalg.norm(pos_last[:, :2] - eye[:2][None, :], axis=-1)
            order = np.argsort(dists)
            chosen: int | None = None
            for cand in order:
                c_int = int(cand)
                if c_int not in used and float(dists[c_int]) <= 64.0:
                    chosen = c_int
                    break
            if chosen is None:
                matched = []
                break
            matched.append(chosen)
            used.add(chosen)
        if len(matched) == v_src:
            src_slots = matched

    if src_slots is None:
        src_slots = [configured_ego_slot]
        for s in range(num_players):
            if len(src_slots) >= v_src:
                break
            if s != configured_ego_slot:
                src_slots.append(s)

    if configured_ego_slot in src_slots:
        ego_v_idx = src_slots.index(configured_ego_slot)
        reordered = [ego_v_idx, *[i for i in range(v_src) if i != ego_v_idx]]
    else:
        reordered = list(range(v_src))

    if len(reordered) >= target_num_views:
        src_view_order = reordered[:target_num_views]
        view_player_slots = [src_slots[i] for i in src_view_order]
    else:
        src_view_order = list(reordered)
        view_player_slots = [src_slots[i] for i in reordered]
        while len(src_view_order) < target_num_views:
            src_view_order.append(reordered[0])
            next_slot = next(
                (s for s in range(num_players) if s not in view_player_slots),
                view_player_slots[0],
            )
            view_player_slots.append(next_slot)

    return src_view_order, view_player_slots


def resolve_player_team_mask(
    ctx_is_ct: Any,
    *,
    view_player_slots: Sequence[int],
    src_view_order: Sequence[int] | None = None,
    ego_slot: int,
    ego_team: str,
    num_players: int = 10,
) -> np.ndarray:
    """Resolve a `(num_players,)` `is_ct` mask from either per-player `(10,)` or per-view `(V,)` flags."""
    active_ego_slot = int(view_player_slots[0]) if view_player_slots else int(ego_slot)
    base = default_team_mask_is_ct(active_ego_slot, ego_team, num_players=num_players)
    if ctx_is_ct is None:
        return base

    arr = _to_numpy_bool(ctx_is_ct)
    if arr.ndim >= 2 and arr.shape[-1] == num_players and (
        src_view_order is None or arr.shape[-1] != len(src_view_order)
    ):
        return arr.reshape(-1, num_players)[-1].copy()

    flat = arr.reshape(-1)
    # If `ctx_is_ct` matches the source shard view dimension `V_src != num_players`, reorder it first.
    if src_view_order is not None and flat.size != num_players:
        max_src = max(src_view_order, default=-1)
        if flat.size > max_src and flat.size != len(view_player_slots):
            flat = np.array([bool(flat[i]) for i in src_view_order], dtype=bool)
        elif flat.size == len(view_player_slots) and len(src_view_order) == len(view_player_slots):
            if set(src_view_order) == set(range(flat.size)):
                flat = np.array([bool(flat[i]) for i in src_view_order], dtype=bool)

    if flat.size == num_players and len(view_player_slots) != num_players:
        return flat.copy()

    if flat.size == len(view_player_slots) and len(view_player_slots) > 0:
        ego_view_team = "CT" if bool(flat[0]) else "T"
        out = default_team_mask_is_ct(active_ego_slot, ego_view_team, num_players=num_players)
        for v_i, p_slot in enumerate(view_player_slots):
            if 0 <= int(p_slot) < num_players:
                out[int(p_slot)] = bool(flat[v_i])
        return out

    if flat.size == num_players:
        return flat.copy()

    raise ValueError(
        f"Expected context 'is_ct' length {num_players} (per-player) or {len(view_player_slots)} "
        f"(per-view), got shape {arr.shape}"
    )


def _compute_latent_rms_and_finiteness(
    ego_latent: np.ndarray,
    all_latents: np.ndarray,
    telemetry: Mapping[str, Any],
) -> tuple[float, list[float], bool]:
    """Compute max per-view latent RMS across ALL views so any diverging view triggers cutoff."""
    finite_lat = bool(np.all(np.isfinite(all_latents)) and np.all(np.isfinite(ego_latent)))
    finite_tel = (
        bool(np.all(np.isfinite(np.asarray(telemetry["player_positions"]))))
        and bool(np.all(np.isfinite(np.asarray(telemetry["player_hp"]))))
        and bool(np.all(np.isfinite(np.asarray(telemetry["bomb_coords"]))))
    )
    is_finite = finite_lat and finite_tel
    if not finite_lat:
        return float("inf"), [float("inf")] * max(1, int(all_latents.shape[0])), False

    lat64 = all_latents.astype(np.float64)
    if lat64.ndim >= 4:
        per_view_rms_arr = np.sqrt(np.mean(np.square(lat64), axis=(1, 2, 3)))
        per_view_rms = [float(x) for x in per_view_rms_arr.tolist()]
        rms = float(np.max(per_view_rms_arr))
    else:
        rms = float(np.sqrt(np.mean(np.square(ego_latent.astype(np.float64)))))
        per_view_rms = [rms]

    if not math.isfinite(rms):
        return float("inf"), per_view_rms, False
    return rms, per_view_rms, is_finite


def _expand_view_actions(
    view_actions: Sequence[Mapping[str, Any]] | Mapping[str, Any],
    num_views: int,
) -> list[dict[str, Any]]:
    noop = {
        "delta_pitch": 0.0,
        "delta_yaw": 0.0,
        "buttons": np.zeros((NUM_BUTTONS,), dtype=np.float32),
        "weapon_class": 0,
    }
    if isinstance(view_actions, Mapping):
        raw_list: list[Mapping[str, Any]] = [view_actions] + [noop] * max(0, num_views - 1)
    else:
        raw_list = list(view_actions)
        if len(raw_list) < num_views:
            raw_list.extend([noop] * (num_views - len(raw_list)))
        elif len(raw_list) > num_views:
            raw_list = raw_list[:num_views]

    normalized: list[dict[str, Any]] = []
    for act in raw_list:
        dp = float(act.get("delta_pitch", 0.0))
        dy = float(act.get("delta_yaw", 0.0))
        btn = np.asarray(act.get("buttons", noop["buttons"]), dtype=np.float32).reshape(NUM_BUTTONS)
        w_cls = int(act.get("weapon_class", 0))
        normalized.append(
            {
                "delta_pitch": dp,
                "delta_yaw": dy,
                "buttons": (btn >= 0.5).astype(np.float32),
                "weapon_class": w_cls,
            }
        )
    return normalized


@dataclass
class EngineStepResult:
    """Standardized output of `WorldEngine.reset()` and `WorldEngine.step()`."""

    latent: np.ndarray
    all_latents: np.ndarray
    rgb: np.ndarray | None
    all_rgb: np.ndarray | None
    telemetry: dict[str, Any]
    latent_rms: float
    is_finite: bool
    extra: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class WorldEngine(Protocol):
    """Protocol implemented by both `MockWorldEngine` and `FactDiTWorldEngine`."""

    def reset(
        self,
        *,
        seed: int | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> EngineStepResult: ...

    def step(
        self,
        view_actions: Sequence[Mapping[str, Any]] | Mapping[str, Any],
    ) -> EngineStepResult: ...

    def close(self) -> None: ...


class MockWorldEngine:
    """Fast, deterministic CPU kinematics and synthetic latent/RGB engine for tests & CI."""

    def __init__(self, config: DreamedEnvConfig | None = None) -> None:
        self.config = config or DreamedEnvConfig()
        self.num_views = self.config.scenario.num_views
        self.ego_slot = self.config.scenario.ego_slot
        self.ego_team = self.config.scenario.ego_team
        self.step_hz = self.config.scenario.step_hz
        self.obs_h = self.config.observation.image_height
        self.obs_w = self.config.observation.image_width
        self.lat_c = self.config.observation.latent_channels
        self.lat_h = self.config.observation.latent_height
        self.lat_w = self.config.observation.latent_width
        self.decode_rgb = self.config.engine.decode_rgb

        self._rng = np.random.default_rng(0)
        self._step_idx = 0
        self._view_player_slots = self._build_view_slots()
        self._is_ct = default_team_mask_is_ct(self.ego_slot, self.ego_team)
        self._alive = np.ones(10, dtype=bool)
        self._positions = np.zeros((10, 3), dtype=np.float32)
        self._hp = np.full(10, 100.0, dtype=np.float32)
        self._pitch = np.zeros(10, dtype=np.float32)
        self._yaw = np.zeros(10, dtype=np.float32)
        self._scoped = np.zeros(10, dtype=bool)
        self._bomb_planted = False
        self._bomb_coords = np.array([350.0, 150.0, 0.0], dtype=np.float32)
        self._drift_growth: float = 0.0
        self._drift_view: int | None = None
        self._inject_nan_step: int | None = None

    @property
    def active_ego_slot(self) -> int:
        return int(self._view_player_slots[0])

    def _build_view_slots(self) -> list[int]:
        slots = [self.ego_slot]
        for s in range(10):
            if len(slots) >= self.num_views:
                break
            if s != self.ego_slot:
                slots.append(s)
        return slots

    def reset(
        self,
        *,
        seed: int | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> EngineStepResult:
        eff_seed = 0 if seed is None else int(seed)
        self._rng = np.random.default_rng(eff_seed)
        self._step_idx = 0

        ctx = dict(context) if context is not None else {}
        self._drift_growth = float(ctx.get("drift_growth", 0.0))
        self._drift_view = int(ctx["drift_view"]) if ctx.get("drift_view") is not None else None
        self._inject_nan_step = (
            int(ctx["inject_nan_at_step"]) if ctx.get("inject_nan_at_step") is not None else None
        )

        src_view_order, view_slots = resolve_context_view_order_and_slots(
            context,
            target_num_views=self.num_views,
            configured_ego_slot=self.ego_slot,
            num_players=10,
        )
        self._view_player_slots = view_slots
        self._is_ct = resolve_player_team_mask(
            ctx.get("is_ct"),
            view_player_slots=self._view_player_slots,
            src_view_order=src_view_order if context is not None else None,
            ego_slot=self.ego_slot,
            ego_team=self.ego_team,
            num_players=10,
        )

        self._alive = np.ones(10, dtype=bool)
        self._hp = np.full(10, 100.0, dtype=np.float32)
        self._scoped = np.zeros(10, dtype=bool)

        # Spawn teams facing each other across mid so aiming/firing tests are realistic.
        self._positions = np.zeros((10, 3), dtype=np.float32)
        self._pitch = np.zeros(10, dtype=np.float32)
        self._yaw = np.zeros(10, dtype=np.float32)
        for p in range(10):
            lane_offset = float((p % 5) - 2) * 90.0
            jitter = self._rng.uniform(-10.0, 10.0, size=2).astype(np.float32)
            if self._is_ct[p]:
                self._positions[p] = np.array([-300.0 + jitter[0], lane_offset + jitter[1], 0.0], dtype=np.float32)
                self._yaw[p] = 0.0
            else:
                self._positions[p] = np.array([300.0 + jitter[0], lane_offset + jitter[1], 0.0], dtype=np.float32)
                self._yaw[p] = 180.0

        if "alive" in ctx:
            arr = _to_numpy_bool(ctx["alive"])
            self._alive = arr[-1].copy() if arr.ndim >= 2 else arr.reshape(10).copy()
        if "player_positions" in ctx:
            arr_pos = _to_numpy_float32(ctx["player_positions"])
            self._positions = arr_pos[-1].copy() if arr_pos.ndim >= 3 else arr_pos.reshape(10, 3).copy()
        if "player_hp" in ctx:
            arr_hp = _to_numpy_float32(ctx["player_hp"])
            self._hp = arr_hp[-1].copy() if arr_hp.ndim >= 2 else arr_hp.reshape(10).copy()
        self._hp = np.where(self._alive, np.clip(self._hp, 0.0, 100.0), 0.0).astype(np.float32)

        if "bomb_planted" in ctx:
            bp = _to_numpy_bool(ctx["bomb_planted"])
            self._bomb_planted = bool(bp.reshape(-1)[-1])
        else:
            self._bomb_planted = False

        if "bomb_coords" in ctx:
            bc = _to_numpy_float32(ctx["bomb_coords"])
            self._bomb_coords = bc[-1].copy() if bc.ndim >= 2 else bc.reshape(3).copy()
        else:
            self._bomb_coords = np.array([350.0, 0.0, 0.0], dtype=np.float32)

        return self._render_current_state(src_view_order=src_view_order)

    def step(
        self,
        view_actions: Sequence[Mapping[str, Any]] | Mapping[str, Any],
    ) -> EngineStepResult:
        self._step_idx += 1
        acts = _expand_view_actions(view_actions, self.num_views)
        dt = 1.0 / float(self.step_hz)

        idx_fwd = BUTTON_INDEX["forward"]
        idx_back = BUTTON_INDEX["back"]
        idx_left = BUTTON_INDEX["left"]
        idx_right = BUTTON_INDEX["right"]
        idx_duck = BUTTON_INDEX["duck"]
        idx_walk = BUTTON_INDEX["walk"]
        idx_fire = BUTTON_INDEX["fire"]
        idx_rclick = BUTTON_INDEX["rightclick"]
        idx_use = BUTTON_INDEX["use"]

        for v_idx, act in enumerate(acts):
            slot = self._view_player_slots[v_idx]
            if not self._alive[slot]:
                continue

            self._pitch[slot] = float(np.clip(self._pitch[slot] + act["delta_pitch"], -89.0, 89.0))
            self._yaw[slot] = float(((self._yaw[slot] + act["delta_yaw"] + 180.0) % 360.0) - 180.0)
            btns = act["buttons"]
            if btns[idx_rclick] > 0.5:
                self._scoped[slot] = not self._scoped[slot]

            fwd_move = float(btns[idx_fwd] > 0.5) - float(btns[idx_back] > 0.5)
            side_move = float(btns[idx_right] > 0.5) - float(btns[idx_left] > 0.5)
            if abs(fwd_move) > 0.0 or abs(side_move) > 0.0:
                speed = 215.0
                if btns[idx_duck] > 0.5:
                    speed = 85.0
                elif btns[idx_walk] > 0.5:
                    speed = 115.0
                yaw_rad = math.radians(float(self._yaw[slot]))
                fwd_vec = np.array([math.cos(yaw_rad), math.sin(yaw_rad)], dtype=np.float32)
                right_vec = np.array([math.sin(yaw_rad), -math.cos(yaw_rad)], dtype=np.float32)
                wish = fwd_move * fwd_vec + side_move * right_vec
                norm = float(np.linalg.norm(wish))
                if norm > 1e-6:
                    self._positions[slot, :2] += (wish / norm) * (speed * dt)

            # Deterministic ray-cone hit check when firing.
            if btns[idx_fire] > 0.5:
                shooter_ct = bool(self._is_ct[slot])
                yaw_rad = math.radians(float(self._yaw[slot]))
                pitch_rad = math.radians(float(self._pitch[slot]))
                aim_dir = np.array(
                    [
                        math.cos(pitch_rad) * math.cos(yaw_rad),
                        math.cos(pitch_rad) * math.sin(yaw_rad),
                        -math.sin(pitch_rad),
                    ],
                    dtype=np.float64,
                )
                eye = self._positions[slot].astype(np.float64) + np.array([0.0, 0.0, _EYE_HEIGHT_STAND])
                best_target: int | None = None
                best_cos = 0.965  # ~15 deg aim cone for deterministic combat testing
                for tgt in range(10):
                    if not self._alive[tgt] or bool(self._is_ct[tgt]) == shooter_ct:
                        continue
                    tgt_center = self._positions[tgt].astype(np.float64) + np.array([0.0, 0.0, 38.0])
                    delta = tgt_center - eye
                    dist = float(np.linalg.norm(delta))
                    if dist < 1e-3 or dist > 3500.0:
                        continue
                    cos_sim = float(np.dot(delta / dist, aim_dir))
                    if cos_sim > best_cos:
                        best_cos = cos_sim
                        best_target = tgt
                if best_target is not None:
                    dmg = 34.0
                    self._hp[best_target] = max(0.0, float(self._hp[best_target]) - dmg)
                    if self._hp[best_target] <= 0.0:
                        self._hp[best_target] = 0.0
                        self._alive[best_target] = False

            # Bomb plant / defuse mechanics on `use` or C4 fire.
            is_t = not bool(self._is_ct[slot])
            if is_t and not self._bomb_planted:
                wants_plant = (btns[idx_use] > 0.5) or (
                    _C4_CLASS >= 0 and act["weapon_class"] == _C4_CLASS and btns[idx_fire] > 0.5
                )
                if wants_plant:
                    dist_site = float(np.linalg.norm(self._positions[slot, :2] - self._bomb_coords[:2]))
                    if dist_site <= 250.0:
                        self._bomb_planted = True
                        self._bomb_coords = self._positions[slot].copy()
            elif (not is_t) and self._bomb_planted and btns[idx_use] > 0.5:
                dist_bomb = float(np.linalg.norm(self._positions[slot, :2] - self._bomb_coords[:2]))
                if dist_bomb <= 150.0:
                    self._bomb_planted = False

        return self._render_current_state()

    def _render_current_state(self, *, src_view_order: list[int] | None = None) -> EngineStepResult:
        yy = np.linspace(-1.0, 1.0, self.lat_h, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, self.lat_w, dtype=np.float32)[None, :]

        all_latents = np.zeros((self.num_views, self.lat_c, self.lat_h, self.lat_w), dtype=np.float32)
        for v_idx, slot in enumerate(self._view_player_slots):
            yaw_rad = math.radians(float(self._yaw[slot]))
            pitch_rad = math.radians(float(self._pitch[slot]))
            px, py, _ = self._positions[slot] / 1000.0
            alive_f = 1.0 if self._alive[slot] else 0.2

            all_latents[v_idx, 0] = alive_f * np.sin(3.0 * (xx + yaw_rad) + px) * np.cos(2.0 * (yy + pitch_rad))
            all_latents[v_idx, 1] = alive_f * np.cos(2.5 * (xx - py) + yaw_rad)
            all_latents[v_idx, 2] = alive_f * (yy - math.sin(pitch_rad))
            all_latents[v_idx, 3] = (float(self._hp[slot]) / 100.0) * np.exp(-(xx**2 + yy**2))

        if self._drift_growth > 0.0 and self._step_idx > 0:
            scale = 1.0 + self._drift_growth * float(self._step_idx)
            if self._drift_view is not None and 0 <= self._drift_view < self.num_views:
                all_latents[self._drift_view] = all_latents[self._drift_view] * scale
            else:
                all_latents = all_latents * scale

        if self._inject_nan_step is not None and self._step_idx >= self._inject_nan_step:
            all_latents[0, 0, 0, 0] = np.nan

        all_rgb: np.ndarray | None = None
        ego_rgb: np.ndarray | None = None
        if self.decode_rgb:
            all_rgb = np.zeros((self.num_views, self.obs_h, self.obs_w, 3), dtype=np.uint8)
            ry = np.linspace(0.0, 1.0, self.obs_h, dtype=np.float32)[:, None]
            rx = np.linspace(0.0, 1.0, self.obs_w, dtype=np.float32)[None, :]
            for v_idx, slot in enumerate(self._view_player_slots):
                yaw_norm = (float(self._yaw[slot]) + 180.0) / 360.0
                horizon = float(np.clip(0.5 - float(self._pitch[slot]) / 120.0, 0.1, 0.9))
                sky = (ry < horizon).astype(np.float32)
                r_ch = np.broadcast_to(
                    45.0 + 110.0 * sky + 60.0 * np.sin(2.0 * math.pi * (rx + yaw_norm)),
                    (self.obs_h, self.obs_w),
                )
                g_ch = np.broadcast_to(
                    60.0 + 85.0 * sky + 45.0 * (1.0 - ry),
                    (self.obs_h, self.obs_w),
                )
                b_ch = np.broadcast_to(
                    55.0 + 135.0 * sky,
                    (self.obs_h, self.obs_w),
                )
                if not self._alive[slot]:
                    r_ch, g_ch, b_ch = r_ch * 0.35, g_ch * 0.25, b_ch * 0.25
                frame = np.stack([r_ch, g_ch, b_ch], axis=-1)
                all_rgb[v_idx] = np.clip(np.rint(frame), 0.0, 255.0).astype(np.uint8)
            ego_rgb = all_rgb[0]

        telemetry: dict[str, Any] = {
            "alive": self._alive.copy(),
            "player_positions": self._positions.copy(),
            "player_hp": self._hp.copy(),
            "bomb_planted": bool(self._bomb_planted),
            "bomb_coords": self._bomb_coords.copy(),
            "is_ct": self._is_ct.copy(),
            "pitch": self._pitch.copy(),
            "yaw": self._yaw.copy(),
        }
        ego_latent = all_latents[0].copy()
        rms, per_view_rms, is_finite = _compute_latent_rms_and_finiteness(
            ego_latent,
            all_latents,
            telemetry,
        )

        extra: dict[str, Any] = {
            "step": self._step_idx,
            "ego_slot": self.active_ego_slot,
            "view_player_slots": list(self._view_player_slots),
            "per_view_latent_rms": per_view_rms,
            "pitch": self._pitch.copy(),
            "yaw": self._yaw.copy(),
        }
        if src_view_order is not None:
            extra["src_view_order"] = list(src_view_order)

        return EngineStepResult(
            latent=ego_latent,
            all_latents=all_latents,
            rgb=ego_rgb,
            all_rgb=all_rgb,
            telemetry=telemetry,
            latent_rms=rms,
            is_finite=is_finite,
            extra=extra,
        )

    def close(self) -> None:
        return None


class FactDiTWorldEngine:
    """Real Diffusion Forcing world-model engine wrapping `FactDiTWorldModel` + VAE."""

    def __init__(
        self,
        config: DreamedEnvConfig | None = None,
        *,
        model: FactDiTWorldModel | None = None,
        vae: nn.Module | None = None,
        allow_unsafe_pickle: bool = False,
    ) -> None:
        self.config = config or DreamedEnvConfig()
        self.num_views = self.config.scenario.num_views
        self.ego_slot = self.config.scenario.ego_slot
        self.ego_team = self.config.scenario.ego_team
        self.step_hz = self.config.scenario.step_hz
        self.context_frames_default = self.config.scenario.context_frames

        self.obs_h = self.config.observation.image_height
        self.obs_w = self.config.observation.image_width
        self.num_denoise_steps = self.config.engine.num_denoise_steps
        self.causal_window = self.config.engine.causal_window
        self.anchor_frames = self.config.engine.anchor_frames
        self.rollout_context_noise = self.config.engine.rollout_context_noise
        self.decode_rgb = self.config.engine.decode_rgb

        self.device = self._resolve_device(self.config.engine.device)
        self.model = self._init_model(model, allow_unsafe_pickle=allow_unsafe_pickle)
        self.vae, self.vae_scaling_factor = self._init_vae(vae)

        self.lat_c = self.model.config.latent_channels
        self.lat_h = self.model.config.latent_height
        self.lat_w = self.model.config.latent_width

        self._generator = torch.Generator(device="cpu").manual_seed(0)
        self._step_idx = 0
        self._context_len = 0
        self._view_player_slots = self._build_view_slots()
        self._is_ct = default_team_mask_is_ct(
            self.ego_slot,
            self.ego_team,
            num_players=self.model.config.num_players,
        )

        # Sequence history buffers (1, V, T, ...) on self.device.
        self._latents_seq: torch.Tensor | None = None
        self._cond_seq: dict[str, torch.Tensor] = {}
        self._anchor_view_matrix: np.ndarray | None = None
        self._view_pitch = np.zeros(self.num_views, dtype=np.float32)
        self._view_yaw = np.zeros(self.num_views, dtype=np.float32)
        self._view_eye = np.zeros((self.num_views, 3), dtype=np.float32)
        self._view_scoped = np.zeros(self.num_views, dtype=bool)
        self._last_telemetry: dict[str, Any] = {}
        self._taus = self._build_denoise_schedule()

    @property
    def active_ego_slot(self) -> int:
        return int(self._view_player_slots[0])

    @staticmethod
    def _resolve_device(device_str: str) -> torch.device:
        dev = torch.device(device_str)
        if dev.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "EngineConfig specifies device='cuda', but CUDA is not available on this host."
            )
        return dev

    def _build_view_slots(self) -> list[int]:
        slots = [self.ego_slot]
        for s in range(self.model.config.num_players):
            if len(slots) >= self.num_views:
                break
            if s != self.ego_slot:
                slots.append(s)
        return slots

    def _init_model(
        self,
        provided_model: FactDiTWorldModel | None,
        *,
        allow_unsafe_pickle: bool,
    ) -> FactDiTWorldModel:
        if provided_model is not None:
            m = provided_model.to(self.device)
            m.eval()
            m.requires_grad_(False)
            return m

        ckpt = self.config.engine.world_checkpoint
        wcfg_path = self.config.engine.world_config
        if ckpt is not None:
            m, _, _ = load_world_model_checkpoint(
                ckpt,
                config=wcfg_path,
                device=self.device,
                allow_mps=(self.device.type == "mps"),
                allow_unsafe_pickle=allow_unsafe_pickle,
            )
            m.eval()
            m.requires_grad_(False)
            return m

        if wcfg_path is not None:
            m_cfg = FactDiTConfig.from_yaml(wcfg_path)
        else:
            m_cfg = FactDiTConfig()
        m = FactDiTWorldModel(m_cfg).to(self.device)
        m.eval()
        m.requires_grad_(False)
        return m

    def _init_vae(self, provided_vae: nn.Module | None) -> tuple[nn.Module | None, float]:
        if not self.decode_rgb and provided_vae is None:
            return None, 0.13025

        if provided_vae is not None:
            v = provided_vae.to(self.device)
            v.eval()
            v.requires_grad_(False)
            sf = float(
                getattr(
                    getattr(v, "config", None),
                    "scaling_factor",
                    getattr(v, "scaling_factor", 0.13025),
                )
            )
            return v, sf

        backend = self.config.engine.vae_backend
        if backend == "mock":
            v = MockImageVAE(
                in_channels=3,
                latent_channels=self.model.config.latent_channels,
                scaling_factor=0.13025,
            ).to(self.device)
            v.eval()
            return v, float(v.scaling_factor)

        if backend == "diffusers":
            try:
                from diffusers import AutoencoderKL
            except ImportError as exc:
                raise ImportError(
                    "diffusers is required for engine.vae_backend='diffusers'. "
                    "Use vae_backend='mock' for offline CPU runs or install diffusers."
                ) from exc
            vae_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
            v = AutoencoderKL.from_pretrained(
                self.config.engine.vae_model_id,
                torch_dtype=vae_dtype,
            ).to(self.device)
            v.requires_grad_(False)
            v.eval()
            sf = float(getattr(v.config, "scaling_factor", 0.13025))
            return v, sf

        raise ValueError(f"Unsupported VAE backend: {backend!r}")

    def _build_denoise_schedule(self) -> torch.Tensor:
        steps = max(1, int(self.num_denoise_steps))
        s = torch.linspace(0.0, 1.0, steps + 1, device=self.device, dtype=torch.float32)
        if self.model.config.noise_schedule == "cosine":
            taus = 0.5 * (1.0 + torch.cos(math.pi * s))
        else:
            taus = 1.0 - s

        if self.model.config.prediction_type == "epsilon":
            tau_max = 1.0 - max(0.05, 0.5 / max(steps, 1))
            taus = taus * tau_max
            taus[0] = tau_max
        else:
            taus[0] = 1.0
        taus[-1] = 0.0
        return taus

    def _rand_normal(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        cpu_noise = torch.randn(shape, generator=self._generator, dtype=torch.float32)
        return cpu_noise.to(device=self.device, dtype=dtype)

    def _compute_window_indices(self, total_frames: int) -> list[int]:
        """Select `<= causal_window` frame indices with `anchor_frames` pinned at index `0..A-1`."""
        if total_frames <= self.causal_window:
            return list(range(total_frames))
        eff_anchor = min(self.anchor_frames, self._context_len, self.causal_window - 1)
        tail_len = self.causal_window - eff_anchor
        tail_start = total_frames - tail_len
        return [*range(eff_anchor), *range(tail_start, total_frames)]

    def _slice_cond_indices(self, indices: Sequence[int]) -> dict[str, torch.Tensor]:
        idx_t = torch.tensor(list(indices), device=self.device, dtype=torch.long)
        return {k: v.index_select(2, idx_t) for k, v in self._cond_seq.items()}

    def _decode_ego_and_all_rgb(self, latents_vc: torch.Tensor) -> tuple[np.ndarray | None, np.ndarray | None]:
        if not self.decode_rgb or self.vae is None:
            return None, None
        if not bool(torch.isfinite(latents_vc).all().item()):
            zeros = np.zeros((self.num_views, self.obs_h, self.obs_w, 3), dtype=np.uint8)
            return zeros[0], zeros

        decoded = decode_latents_to_rgb(
            latents_vc,
            self.vae,
            scaling_factor=self.vae_scaling_factor,
        )
        if decoded.shape[-2:] != (self.obs_h, self.obs_w):
            decoded = F.interpolate(
                decoded,
                size=(self.obs_h, self.obs_w),
                mode="bilinear",
                align_corners=False,
            )
        rgb_u8 = (
            ((decoded.float().clamp(-1.0, 1.0) + 1.0) * 127.5)
            .round()
            .to(dtype=torch.uint8)
            .permute(0, 2, 3, 1)
            .contiguous()
            .cpu()
            .numpy()
        )
        return rgb_u8[0], rgb_u8

    def _extract_last_frame_telemetry(
        self,
        telemetry_pred: dict[str, torch.Tensor],
        fallback: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        num_p = self.model.config.num_players
        decoded = self.model.decode_telemetry(telemetry_pred)
        if not decoded:
            if fallback is not None:
                return {
                    "alive": _to_numpy_bool(fallback["alive"]).copy(),
                    "player_positions": _to_numpy_float32(fallback["player_positions"]).copy(),
                    "player_hp": _to_numpy_float32(fallback["player_hp"]).copy(),
                    "bomb_planted": bool(fallback["bomb_planted"]),
                    "bomb_coords": _to_numpy_float32(fallback["bomb_coords"]).copy(),
                    "is_ct": self._is_ct.copy(),
                }
            return {
                "alive": np.ones(num_p, dtype=bool),
                "player_positions": np.zeros((num_p, 3), dtype=np.float32),
                "player_hp": np.full(num_p, 100.0, dtype=np.float32),
                "bomb_planted": False,
                "bomb_coords": np.zeros(3, dtype=np.float32),
                "is_ct": self._is_ct.copy(),
            }

        # Cast via `.detach().float().cpu().numpy()` so bf16 models / autocast never fail.
        alive_np = _to_numpy_bool(decoded["alive"][0, -1])
        pos_np = _to_numpy_float32(decoded["player_positions"][0, -1])
        hp_np = _to_numpy_float32(decoded["player_hp"][0, -1])
        hp_np = np.where(alive_np, np.clip(hp_np, 0.0, 100.0), 0.0).astype(np.float32)
        bomb_planted = bool(decoded["bomb_planted"][0, -1].detach().cpu().item())
        bomb_coords = _to_numpy_float32(decoded["bomb_coords"][0, -1])

        if alive_np.shape[0] != len(self._is_ct):
            self._is_ct = default_team_mask_is_ct(
                self.active_ego_slot,
                self.ego_team,
                num_players=int(alive_np.shape[0]),
            )

        return {
            "alive": alive_np,
            "player_positions": pos_np,
            "player_hp": hp_np,
            "bomb_planted": bomb_planted,
            "bomb_coords": bomb_coords,
            "is_ct": self._is_ct.copy(),
        }

    def _build_synthetic_context(self) -> dict[str, Any]:
        t_ctx = self.context_frames_default
        v = self.num_views
        work_dtype = self.model.patch_embed.weight.dtype

        latents = self._rand_normal((1, v, t_ctx, self.lat_c, self.lat_h, self.lat_w), work_dtype) * 0.2
        vm = np.zeros((v, t_ctx, 4, 4), dtype=np.float32)
        proj = np.broadcast_to(build_cs2_projection(), (v, t_ctx, 4, 4)).copy()
        for v_i, slot in enumerate(self._view_player_slots):
            is_ct_slot = bool(self._is_ct[slot])
            lane = float((slot % 5) - 2) * 90.0
            eye = np.array([-300.0 if is_ct_slot else 300.0, lane, _EYE_HEIGHT_STAND], dtype=np.float32)
            yaw = 0.0 if is_ct_slot else 180.0
            vm_single = build_cs2_view_matrix(eye, pitch_deg=0.0, yaw_deg=yaw)
            vm[v_i] = vm_single[None, :, :]

        valid_frames = np.ones((v, t_ctx), dtype=bool)
        camera_valid = np.ones((v, t_ctx), dtype=bool)
        plucker = compute_anchor_relative_plucker(
            vm,
            proj,
            valid_frames,
            camera_valid,
            height=self.lat_h,
            width=self.lat_w,
        ).unsqueeze(0)

        return {
            "latents": latents,
            "delta_pitch": torch.zeros((1, v, t_ctx), device=self.device, dtype=torch.float32),
            "delta_yaw": torch.zeros((1, v, t_ctx), device=self.device, dtype=torch.float32),
            "buttons": torch.zeros(
                (1, v, t_ctx, self.model.config.num_buttons),
                device=self.device,
                dtype=torch.float32,
            ),
            "weapon_class": torch.zeros((1, v, t_ctx), device=self.device, dtype=torch.long),
            "is_scoped": torch.zeros((1, v, t_ctx), device=self.device, dtype=torch.bool),
            "fx": torch.full((1, v, t_ctx), _DEFAULT_FX, device=self.device, dtype=torch.float32),
            "view_matrix": torch.from_numpy(vm).unsqueeze(0).to(self.device),
            "projection": torch.from_numpy(proj).unsqueeze(0).to(self.device),
            "plucker": plucker.to(self.device),
            "valid_frames": torch.ones((1, v, t_ctx), device=self.device, dtype=torch.bool),
            "camera_valid": torch.ones((1, v, t_ctx), device=self.device, dtype=torch.bool),
        }

    def _normalize_provided_context(
        self,
        ctx: Mapping[str, Any],
        src_view_order: Sequence[int],
    ) -> dict[str, Any]:
        work_dtype = self.model.patch_embed.weight.dtype
        raw_lat = torch.as_tensor(ctx["latents"], device=self.device, dtype=work_dtype)
        if raw_lat.ndim == 5:
            raw_lat = raw_lat.unsqueeze(0)
        if raw_lat.ndim != 6:
            raise ValueError(f"Expected context latents rank 5 or 6, got {tuple(raw_lat.shape)}")

        order_t = torch.tensor(list(src_view_order), device=self.device, dtype=torch.long)
        raw_lat = raw_lat.index_select(1, order_t)

        v = self.num_views
        t_ctx = int(raw_lat.shape[2])

        def _select_views(t: torch.Tensor) -> torch.Tensor:
            v_dim = int(t.shape[1])
            clamped = order_t.clamp(0, max(0, v_dim - 1)).to(device=t.device)
            return t.index_select(1, clamped)

        def _norm_bvt(key: str, default_val: Any, dtype: torch.dtype) -> torch.Tensor:
            if key not in ctx or ctx[key] is None:
                return torch.full((1, v, t_ctx), default_val, device=self.device, dtype=dtype)
            t = torch.as_tensor(ctx[key], device=self.device, dtype=dtype)
            if t.ndim == 2:
                t = t.unsqueeze(0)
            t = _select_views(t)
            return t[:, :, :t_ctx].contiguous()

        buttons_raw = ctx.get("buttons")
        n_btn = self.model.config.num_buttons
        if buttons_raw is None:
            buttons = torch.zeros((1, v, t_ctx, n_btn), device=self.device, dtype=torch.float32)
        else:
            bt = torch.as_tensor(buttons_raw, device=self.device, dtype=torch.float32)
            if bt.ndim == 3:
                bt = bt.unsqueeze(0)
            bt = _select_views(bt)
            buttons = bt[:, :, :t_ctx, :n_btn].contiguous()

        if "view_matrix" in ctx and ctx["view_matrix"] is not None:
            vm_t = torch.as_tensor(ctx["view_matrix"], dtype=torch.float32)
            if vm_t.ndim == 4:
                vm_t = vm_t.unsqueeze(0)
            vm_t = _select_views(vm_t)
            vm_np = vm_t[0, :, :t_ctx].detach().float().cpu().numpy()
        else:
            vm_np = np.broadcast_to(
                build_cs2_view_matrix([0.0, 0.0, _EYE_HEIGHT_STAND], 0.0, 0.0),
                (v, t_ctx, 4, 4),
            ).copy()

        if "projection" in ctx and ctx["projection"] is not None:
            pr_t = torch.as_tensor(ctx["projection"], dtype=torch.float32)
            if pr_t.ndim == 4:
                pr_t = pr_t.unsqueeze(0)
            pr_t = _select_views(pr_t)
            proj_np = pr_t[0, :, :t_ctx].detach().float().cpu().numpy()
        else:
            proj_np = np.broadcast_to(build_cs2_projection(), (v, t_ctx, 4, 4)).copy()

        valid_frames = _norm_bvt("valid_frames", True, torch.bool)
        camera_valid = _norm_bvt("camera_valid", True, torch.bool)

        # Always recompute Plucker rays when view order changed so anchor matches new view 0.
        identity_order = list(src_view_order) == list(range(len(src_view_order)))
        if identity_order and "plucker" in ctx and ctx["plucker"] is not None:
            plk = torch.as_tensor(ctx["plucker"], device=self.device, dtype=torch.float32)
            if plk.ndim == 5:
                plk = plk.unsqueeze(0)
            plk = _select_views(plk)[:, :, :t_ctx].contiguous()
        else:
            plk = compute_anchor_relative_plucker(
                vm_np,
                proj_np,
                valid_frames[0].detach().cpu().numpy(),
                camera_valid[0].detach().cpu().numpy(),
                height=self.lat_h,
                width=self.lat_w,
            ).unsqueeze(0).to(self.device)

        wpn_key = "weapon_class" if "weapon_class" in ctx else "weapon_select"
        weapon_cls = _norm_bvt(wpn_key, 0, torch.long).clamp(0, self.model.config.num_weapons - 1)

        return {
            "latents": raw_lat[:, :, :t_ctx].contiguous(),
            "delta_pitch": _norm_bvt("delta_pitch", 0.0, torch.float32),
            "delta_yaw": _norm_bvt("delta_yaw", 0.0, torch.float32),
            "buttons": buttons,
            "weapon_class": weapon_cls,
            "is_scoped": _norm_bvt("is_scoped", False, torch.bool),
            "fx": _norm_bvt("fx", _DEFAULT_FX, torch.float32),
            "view_matrix": torch.from_numpy(vm_np).unsqueeze(0).to(self.device),
            "projection": torch.from_numpy(proj_np).unsqueeze(0).to(self.device),
            "plucker": plk,
            "valid_frames": valid_frames,
            "camera_valid": camera_valid,
        }

    @torch.no_grad()
    def reset(
        self,
        *,
        seed: int | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> EngineStepResult:
        eff_seed = 0 if seed is None else int(seed)
        self._generator = torch.Generator(device="cpu").manual_seed(eff_seed)
        self._step_idx = 0

        num_p = self.model.config.num_players
        src_view_order, view_slots = resolve_context_view_order_and_slots(
            context,
            target_num_views=self.num_views,
            configured_ego_slot=self.ego_slot,
            num_players=num_p,
        )
        self._view_player_slots = view_slots
        self._is_ct = resolve_player_team_mask(
            context.get("is_ct") if context is not None else None,
            view_player_slots=self._view_player_slots,
            src_view_order=src_view_order if context is not None else None,
            ego_slot=self.ego_slot,
            ego_team=self.ego_team,
            num_players=num_p,
        )

        if context is not None and "latents" in context:
            norm_ctx = self._normalize_provided_context(context, src_view_order)
        else:
            norm_ctx = self._build_synthetic_context()

        self._latents_seq = norm_ctx.pop("latents")
        self._cond_seq = norm_ctx
        self._context_len = int(self._latents_seq.shape[2])

        # Capture anchor camera and initial per-view camera poses from the last context frame.
        vm_ctx_np = self._cond_seq["view_matrix"][0].detach().float().cpu().numpy()
        vf_ctx_np = self._cond_seq["valid_frames"][0].detach().cpu().numpy()
        cv_ctx_np = self._cond_seq["camera_valid"][0].detach().cpu().numpy()
        self._anchor_view_matrix = None
        for v_i, t_i in np.argwhere(vf_ctx_np & cv_ctx_np):
            cand = vm_ctx_np[int(v_i), int(t_i)].astype(np.float64)
            if np.all(np.isfinite(cand)) and abs(np.linalg.det(cand)) >= 1e-12:
                self._anchor_view_matrix = cand
                break

        for v_i in range(self.num_views):
            eye, p_deg, y_deg = extract_pose_from_view_matrix(vm_ctx_np[v_i, -1])
            self._view_eye[v_i] = eye
            self._view_pitch[v_i] = p_deg
            self._view_yaw[v_i] = y_deg
            self._view_scoped[v_i] = bool(self._cond_seq["is_scoped"][0, v_i, -1].item())

        win_indices = self._compute_window_indices(self._context_len)
        idx_t = torch.tensor(win_indices, device=self.device, dtype=torch.long)
        win_latents = self._latents_seq.index_select(2, idx_t)
        win_cond = self._slice_cond_indices(win_indices)
        zero_tau = torch.zeros((1, self.num_views, len(win_indices)), device=self.device, dtype=torch.float32)
        aux_out = self.model(win_latents, zero_tau, win_cond, return_aux=True)

        if context is not None and all(
            k in context for k in ("alive", "player_positions", "player_hp", "bomb_planted", "bomb_coords")
        ):
            alive_arr = _to_numpy_bool(context["alive"])
            pos_arr = _to_numpy_float32(context["player_positions"])
            hp_arr = _to_numpy_float32(context["player_hp"])
            bp_arr = _to_numpy_bool(context["bomb_planted"])
            bc_arr = _to_numpy_float32(context["bomb_coords"])
            alive_last = alive_arr[-1].copy() if alive_arr.ndim >= 2 else alive_arr.copy()
            hp_last = hp_arr[-1].copy() if hp_arr.ndim >= 2 else hp_arr.copy()
            telemetry = {
                "alive": alive_last,
                "player_positions": pos_arr[-1].copy() if pos_arr.ndim >= 3 else pos_arr.copy(),
                "player_hp": np.where(alive_last, np.clip(hp_last, 0.0, 100.0), 0.0).astype(np.float32),
                "bomb_planted": bool(bp_arr.reshape(-1)[-1]),
                "bomb_coords": bc_arr[-1].copy() if bc_arr.ndim >= 2 else bc_arr.copy(),
                "is_ct": self._is_ct.copy(),
            }
        else:
            telemetry = self._extract_last_frame_telemetry(aux_out.telemetry_pred)

        self._last_telemetry = telemetry

        last_latents_vc = self._latents_seq[0, :, -1]
        ego_rgb, all_rgb = self._decode_ego_and_all_rgb(last_latents_vc)
        all_latents_np = last_latents_vc.detach().float().cpu().numpy()
        ego_latent_np = all_latents_np[0].copy()
        rms, per_view_rms, is_finite = _compute_latent_rms_and_finiteness(
            ego_latent_np,
            all_latents_np,
            telemetry,
        )

        return EngineStepResult(
            latent=ego_latent_np,
            all_latents=all_latents_np,
            rgb=ego_rgb,
            all_rgb=all_rgb,
            telemetry=telemetry,
            latent_rms=rms,
            is_finite=is_finite,
            extra={
                "step": 0,
                "context_len": self._context_len,
                "window_indices": win_indices,
                "ego_slot": self.active_ego_slot,
                "view_player_slots": list(self._view_player_slots),
                "src_view_order": list(src_view_order),
                "per_view_latent_rms": per_view_rms,
            },
        )

    @torch.no_grad()
    def step(
        self,
        view_actions: Sequence[Mapping[str, Any]] | Mapping[str, Any],
    ) -> EngineStepResult:
        if self._latents_seq is None:
            raise RuntimeError("FactDiTWorldEngine.reset() must be called before step().")

        self._step_idx += 1
        acts = _expand_view_actions(view_actions, self.num_views)
        work_dtype = self.model.patch_embed.weight.dtype
        dt = 1.0 / float(self.step_hz)

        idx_fwd = BUTTON_INDEX["forward"]
        idx_back = BUTTON_INDEX["back"]
        idx_left = BUTTON_INDEX["left"]
        idx_right = BUTTON_INDEX["right"]
        idx_duck = BUTTON_INDEX["duck"]
        idx_walk = BUTTON_INDEX["walk"]
        idx_rclick = BUTTON_INDEX["rightclick"]

        dp_new = np.zeros((1, self.num_views, 1), dtype=np.float32)
        dy_new = np.zeros((1, self.num_views, 1), dtype=np.float32)
        btn_new = np.zeros((1, self.num_views, 1, self.model.config.num_buttons), dtype=np.float32)
        wpn_new = np.zeros((1, self.num_views, 1), dtype=np.int64)
        scoped_new = np.zeros((1, self.num_views, 1), dtype=bool)
        fx_new = np.zeros((1, self.num_views, 1), dtype=np.float32)
        vm_new = np.zeros((self.num_views, 1, 4, 4), dtype=np.float32)
        proj_new = np.zeros((self.num_views, 1, 4, 4), dtype=np.float32)

        prev_positions = _to_numpy_float32(self._last_telemetry["player_positions"])
        for v_i, act in enumerate(acts):
            dp = float(act["delta_pitch"])
            dy = float(act["delta_yaw"])
            btns = act["buttons"]
            w_cls = int(np.clip(act["weapon_class"], 0, self.model.config.num_weapons - 1))

            self._view_pitch[v_i] = float(np.clip(self._view_pitch[v_i] + dp, -89.0, 89.0))
            self._view_yaw[v_i] = float(((self._view_yaw[v_i] + dy + 180.0) % 360.0) - 180.0)
            if btns[idx_rclick] > 0.5:
                self._view_scoped[v_i] = not self._view_scoped[v_i]

            slot = self._view_player_slots[v_i]
            eye_h = _EYE_HEIGHT_DUCK if btns[idx_duck] > 0.5 else _EYE_HEIGHT_STAND
            if slot < prev_positions.shape[0] and np.all(np.isfinite(prev_positions[slot])):
                base_xy = prev_positions[slot, :2].copy()
                base_z = float(prev_positions[slot, 2])
            else:
                base_xy = self._view_eye[v_i, :2].copy()
                base_z = float(self._view_eye[v_i, 2]) - eye_h

            fwd_move = float(btns[idx_fwd] > 0.5) - float(btns[idx_back] > 0.5)
            side_move = float(btns[idx_right] > 0.5) - float(btns[idx_left] > 0.5)
            if abs(fwd_move) > 0.0 or abs(side_move) > 0.0:
                speed = 85.0 if btns[idx_duck] > 0.5 else (115.0 if btns[idx_walk] > 0.5 else 215.0)
                yaw_rad = math.radians(float(self._view_yaw[v_i]))
                fwd_vec = np.array([math.cos(yaw_rad), math.sin(yaw_rad)], dtype=np.float32)
                right_vec = np.array([math.sin(yaw_rad), -math.cos(yaw_rad)], dtype=np.float32)
                wish = fwd_move * fwd_vec + side_move * right_vec
                w_norm = float(np.linalg.norm(wish))
                if w_norm > 1e-6:
                    base_xy = base_xy + (wish / w_norm) * (speed * dt)

            self._view_eye[v_i] = np.array([base_xy[0], base_xy[1], base_z + eye_h], dtype=np.float32)
            fx_val = _SCOPED_FX if self._view_scoped[v_i] else _DEFAULT_FX
            fy_val = fx_val * (_DEFAULT_FY / _DEFAULT_FX)

            dp_new[0, v_i, 0] = dp
            dy_new[0, v_i, 0] = dy
            btn_new[0, v_i, 0, : min(len(btns), self.model.config.num_buttons)] = btns[
                : self.model.config.num_buttons
            ]
            wpn_new[0, v_i, 0] = w_cls
            scoped_new[0, v_i, 0] = self._view_scoped[v_i]
            fx_new[0, v_i, 0] = fx_val
            vm_new[v_i, 0] = build_cs2_view_matrix(
                self._view_eye[v_i],
                self._view_pitch[v_i],
                self._view_yaw[v_i],
            )
            proj_new[v_i, 0] = build_cs2_projection(fx=fx_val, fy=fy_val)

        plucker_np = plucker_rays_from_cameras(
            vm_new,
            proj_new,
            height=self.lat_h,
            width=self.lat_w,
            anchor_view_matrix=self._anchor_view_matrix,
        )

        new_cond_step: dict[str, torch.Tensor] = {
            "delta_pitch": torch.from_numpy(dp_new).to(self.device),
            "delta_yaw": torch.from_numpy(dy_new).to(self.device),
            "buttons": torch.from_numpy(btn_new).to(self.device),
            "weapon_class": torch.from_numpy(wpn_new).to(self.device),
            "is_scoped": torch.from_numpy(scoped_new).to(self.device),
            "fx": torch.from_numpy(fx_new).to(self.device),
            "view_matrix": torch.from_numpy(vm_new).unsqueeze(0).to(self.device),
            "projection": torch.from_numpy(proj_new).unsqueeze(0).to(self.device),
            "plucker": torch.from_numpy(plucker_np).unsqueeze(0).to(self.device),
            "valid_frames": torch.ones((1, self.num_views, 1), device=self.device, dtype=torch.bool),
            "camera_valid": torch.ones((1, self.num_views, 1), device=self.device, dtype=torch.bool),
        }
        for k, tensor_step in new_cond_step.items():
            self._cond_seq[k] = torch.cat([self._cond_seq[k], tensor_step], dim=2)

        z_init = self._rand_normal((1, self.num_views, 1, self.lat_c, self.lat_h, self.lat_w), work_dtype)
        self._latents_seq = torch.cat([self._latents_seq, z_init], dim=2)
        total_frames = int(self._latents_seq.shape[2])

        win_indices = self._compute_window_indices(total_frames)
        win_len = len(win_indices)
        idx_t = torch.tensor(win_indices, device=self.device, dtype=torch.long)
        win_cond = self._slice_cond_indices(win_indices)
        clean_win_latents = self._latents_seq.index_select(2, idx_t).clone()

        gt_tau = float(self.model.config.context_noise_level)
        hist_taus = [
            gt_tau if idx < self._context_len else float(self.rollout_context_noise)
            for idx in win_indices[:-1]
        ]
        tau_win = torch.zeros((1, self.num_views, win_len), device=self.device, dtype=torch.float32)
        if hist_taus:
            tau_hist_1d = torch.tensor(hist_taus, device=self.device, dtype=torch.float32)
            tau_win[:, :, :-1] = tau_hist_1d.view(1, 1, -1).expand(1, self.num_views, win_len - 1)

        work_win_latents = clean_win_latents.clone()
        if win_len > 1 and any(t_val > 0.0 for t_val in hist_taus):
            hist_noise = self._rand_normal(
                (1, self.num_views, win_len - 1, self.lat_c, self.lat_h, self.lat_w),
                work_dtype,
            )
            work_win_latents[:, :, :-1] = self.model.add_noise(
                clean_win_latents[:, :, :-1],
                tau_win[:, :, :-1],
                noise=hist_noise,
            )

        z_cur = clean_win_latents[:, :, -1]
        steps = max(1, int(self.num_denoise_steps))
        for step_i in range(steps):
            tau_cur = float(self._taus[step_i].item())
            tau_next = float(self._taus[step_i + 1].item())
            tau_win[:, :, -1] = tau_cur
            work_win_latents[:, :, -1] = z_cur

            out = self.model(
                work_win_latents,
                tau_win,
                win_cond,
                return_aux=False,
            )
            v_pred = out.pred[:, :, -1]
            if self.model.config.prediction_type == "epsilon":
                denom = max(1.0 - tau_cur, 0.05)
                v_pred = (v_pred - z_cur) / denom
            z_cur = z_cur - (tau_cur - tau_next) * v_pred

        self._latents_seq[:, :, -1] = z_cur
        clean_win_latents[:, :, -1] = z_cur

        zero_tau = torch.zeros((1, self.num_views, win_len), device=self.device, dtype=torch.float32)
        aux_out = self.model(clean_win_latents, zero_tau, win_cond, return_aux=True)
        telemetry = self._extract_last_frame_telemetry(
            aux_out.telemetry_pred,
            fallback=self._last_telemetry,
        )
        self._last_telemetry = telemetry

        last_latents_vc = z_cur[0]
        ego_rgb, all_rgb = self._decode_ego_and_all_rgb(last_latents_vc)
        all_latents_np = last_latents_vc.detach().float().cpu().numpy()
        ego_latent_np = all_latents_np[0].copy()
        rms, per_view_rms, is_finite = _compute_latent_rms_and_finiteness(
            ego_latent_np,
            all_latents_np,
            telemetry,
        )

        return EngineStepResult(
            latent=ego_latent_np,
            all_latents=all_latents_np,
            rgb=ego_rgb,
            all_rgb=all_rgb,
            telemetry=telemetry,
            latent_rms=rms,
            is_finite=is_finite,
            extra={
                "step": self._step_idx,
                "window_indices": win_indices,
                "window_len": win_len,
                "anchor_frames_used": min(self.anchor_frames, self._context_len, self.causal_window - 1)
                if total_frames > self.causal_window
                else 0,
                "ego_slot": self.active_ego_slot,
                "view_player_slots": list(self._view_player_slots),
                "per_view_latent_rms": per_view_rms,
            },
        )

    def close(self) -> None:
        self._latents_seq = None
        self._cond_seq.clear()


__all__ = [
    "EngineStepResult",
    "WorldEngine",
    "MockWorldEngine",
    "FactDiTWorldEngine",
    "build_cs2_view_matrix",
    "build_cs2_projection",
    "extract_pose_from_view_matrix",
    "default_team_mask_is_ct",
    "resolve_context_view_order_and_slots",
    "resolve_player_team_mask",
]
