"""World-model stepping engines (`MockWorldEngine` and `FactDiTWorldEngine`) for `cs2rl.env`."""

from __future__ import annotations

import contextlib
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
from cs2rl.models.world_model import (
    FactDiTConfig,
    FactDiTWorldModel,
    WorldModelOutput,
    _apply_rope,
    _build_1d_rope,
    _build_2d_axial_rope,
    _FactorizedAttention,
    _modulate,
)
from cs2rl.train.device import sdpa_dropout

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


def _normalize_batch_seeds_and_contexts(
    *,
    num_envs: int,
    seeds: Sequence[int | None] | int | None,
    contexts: Sequence[Mapping[str, Any] | None] | Mapping[str, Any] | None,
) -> tuple[list[int | None], list[Mapping[str, Any] | None]]:
    if seeds is None:
        seed_list: list[int | None] = [None] * num_envs
    elif isinstance(seeds, (int, np.integer)):
        base = int(seeds)
        seed_list = [base + b for b in range(num_envs)]
    else:
        seed_list = [None if s is None else int(s) for s in seeds]
        if len(seed_list) != num_envs:
            raise ValueError(f"Expected {num_envs} seeds, got {len(seed_list)}")

    if contexts is None:
        ctx_list: list[Mapping[str, Any] | None] = [None] * num_envs
    elif isinstance(contexts, Mapping):
        ctx_list = [contexts] * num_envs
    else:
        ctx_list = list(contexts)
        if len(ctx_list) != num_envs:
            raise ValueError(f"Expected {num_envs} contexts, got {len(ctx_list)}")

    return seed_list, ctx_list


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


# ---------------------------------------------------------------------------
# Causal Temporal KV Cache & Wrapper for FactDiTWorldModel
# ---------------------------------------------------------------------------


def _rms_norm_safe(x: torch.Tensor, norm: nn.RMSNorm) -> torch.Tensor:
    """Apply `RMSNorm` casting weights to `x.dtype` when needed (e.g. CPU/CUDA bf16 autocast)."""
    if norm.weight is not None and norm.weight.dtype != x.dtype:
        return F.rms_norm(x, norm.normalized_shape, norm.weight.to(dtype=x.dtype), norm.eps)
    return norm(x)


def _run_self_attn(
    attn: _FactorizedAttention,
    x: torch.Tensor,
    *,
    rope: tuple[torch.Tensor, torch.Tensor] | None = None,
    attn_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    b_eff, seq_len, dim = x.shape
    qkv = attn.qkv(x).view(b_eff, seq_len, 3, attn.num_heads, attn.head_dim)
    qkv = qkv.permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)

    q = _rms_norm_safe(q, attn.q_norm)
    k = _rms_norm_safe(k, attn.k_norm)
    if rope is not None:
        cos, sin = rope
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

    dp = sdpa_dropout(q.device, attn.dropout if attn.training else 0.0)
    out = F.scaled_dot_product_attention(
        q,
        k.to(dtype=q.dtype),
        v.to(dtype=q.dtype),
        attn_mask=attn_mask,
        dropout_p=dp,
    )
    out = out.transpose(1, 2).reshape(b_eff, seq_len, dim)
    return attn.proj(out)


def _run_self_attn_with_kv(
    attn: _FactorizedAttention,
    x: torch.Tensor,
    *,
    rope: tuple[torch.Tensor, torch.Tensor] | None = None,
    attn_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b_eff, seq_len, dim = x.shape
    qkv = attn.qkv(x).view(b_eff, seq_len, 3, attn.num_heads, attn.head_dim)
    qkv = qkv.permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)

    q = _rms_norm_safe(q, attn.q_norm)
    k = _rms_norm_safe(k, attn.k_norm)
    if rope is not None:
        cos, sin = rope
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

    v_cast = v.to(dtype=q.dtype)
    k_cast = k.to(dtype=q.dtype)
    dp = sdpa_dropout(q.device, attn.dropout if attn.training else 0.0)
    out = F.scaled_dot_product_attention(q, k_cast, v_cast, attn_mask=attn_mask, dropout_p=dp)
    out = out.transpose(1, 2).reshape(b_eff, seq_len, dim)
    return attn.proj(out), k_cast, v_cast


@dataclass(frozen=True)
class CausalTemporalKVCache:
    """Cached post-RMSNorm, post-RoPE temporal `(K, V)` tensors per `FactDiTBlock`.

    Each entry in `k_per_block` and `v_per_block` has shape `(B * V * S, H, T_ctx, D_head)`,
    so denoising iterations `0..num_denoise_steps - 1` evaluate only the single target frame
    `T_q = 1` without recomputing spatial, temporal K/V, cross-view, or MLP activations over
    the `T_ctx` fixed context frames in `causal_window`.
    """

    k_per_block: tuple[torch.Tensor, ...]
    v_per_block: tuple[torch.Tensor, ...]
    valid_frames_ctx: torch.Tensor
    num_frames: int


class CachedFactDiTWrapper:
    """Non-invasive causal temporal KV-cache and optional `torch.compile` wrapper around `FactDiTWorldModel`."""

    def __init__(
        self,
        model: FactDiTWorldModel,
        *,
        compile_model: bool = False,
    ) -> None:
        self.model = model
        self.compile_model = bool(compile_model)
        self._spatial_rope_cache: dict[
            tuple[int, int, torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]
        ] = {}
        self._temporal_rope_cache: dict[
            tuple[torch.device, torch.dtype], tuple[int, torch.Tensor, torch.Tensor]
        ] = {}

        self._prefill_blocks_fn = self._run_blocks_prefill
        self._step_blocks_fn = self._run_blocks_cached_step
        self._full_forward_fn = self.model.forward
        if self.compile_model:
            self._prefill_blocks_fn = torch.compile(self._run_blocks_prefill, dynamic=True)
            self._step_blocks_fn = torch.compile(self._run_blocks_cached_step, dynamic=True)
            self._full_forward_fn = torch.compile(self.model.forward, dynamic=True)

    def _get_spatial_rope(
        self,
        g_h: int,
        g_w: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = (g_h, g_w, device, dtype)
        cached = self._spatial_rope_cache.get(key)
        if cached is None:
            cached = _build_2d_axial_rope(
                g_h,
                g_w,
                self.model.config.head_dim,
                device=device,
                dtype=dtype,
            )
            self._spatial_rope_cache[key] = cached
        return cached

    def _get_temporal_rope(
        self,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = (device, dtype)
        cached = self._temporal_rope_cache.get(key)
        if cached is None or cached[0] < seq_len:
            alloc_len = max(seq_len, 64)
            cos, sin = _build_1d_rope(
                alloc_len,
                self.model.config.head_dim,
                device=device,
                dtype=dtype,
            )
            self._temporal_rope_cache[key] = (alloc_len, cos, sin)
            cached = (alloc_len, cos, sin)
        _, cos_all, sin_all = cached
        return cos_all[:seq_len], sin_all[:seq_len]

    def _embed_frames(
        self,
        latents_noisy: torch.Tensor,
        noise_levels: torch.Tensor,
        cond_dict: dict[str, Any] | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
        cond_dict = cond_dict or {}
        work_dtype = self.model.patch_embed.weight.dtype
        device = latents_noisy.device
        x_lat = latents_noisy.to(dtype=work_dtype)
        bsz, views, frames, c_lat, h_lat, w_lat = x_lat.shape

        cond, plucker, _, valid_frames = self.model._encode_conditioning(
            noise_levels,
            cond_dict,
            bsz=bsz,
            views=views,
            frames=frames,
            device=device,
            dtype=work_dtype,
        )
        x_lat = torch.where(
            valid_frames[:, :, :, None, None, None],
            x_lat,
            torch.zeros((), device=device, dtype=work_dtype),
        )
        patch_in = torch.cat([x_lat, plucker], dim=3).reshape(
            bsz * views * frames,
            c_lat + self.model.config.plucker_channels,
            h_lat,
            w_lat,
        )
        tokens_grid = self.model.patch_embed(patch_in)
        _, dim, g_h, g_w = tokens_grid.shape
        num_tokens = g_h * g_w
        x = tokens_grid.flatten(2).transpose(1, 2).view(bsz, views, frames, num_tokens, dim)
        x = x + cond.unsqueeze(3)
        return x, cond, valid_frames, g_h, g_w

    def _decode_outputs(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        valid_frames: torch.Tensor,
        g_h: int,
        g_w: int,
        *,
        return_aux: bool,
    ) -> WorldModelOutput:
        pred = self.model.final_layer(x, cond, grid_height=g_h, grid_width=g_w)
        if not return_aux:
            bsz, _, frames, _, dim = x.shape
            hidden_pooled = torch.zeros((bsz, frames, dim), device=x.device, dtype=x.dtype)
            return WorldModelOutput(
                pred=pred,
                hidden_pooled=hidden_pooled,
                telemetry_pred={},
                depth_pred=None,
                mask_pred=None,
            )

        hidden_pooled, telemetry_pred = self.model.telemetry_head(
            x,
            valid_frames,
            enabled=self.model.config.telemetry_enabled,
        )
        depth_pred: torch.Tensor | None = None
        mask_pred: torch.Tensor | None = None
        if self.model.config.recon_aux_enabled and self.model.recon_aux_head is not None:
            depth_pred, mask_pred = self.model.recon_aux_head(x, grid_height=g_h, grid_width=g_w)
        return WorldModelOutput(
            pred=pred,
            hidden_pooled=hidden_pooled,
            telemetry_pred=telemetry_pred,
            depth_pred=depth_pred,
            mask_pred=mask_pred,
        )

    def _run_blocks_prefill(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        spatial_rope: tuple[torch.Tensor, torch.Tensor],
        temporal_rope: tuple[torch.Tensor, torch.Tensor],
        temporal_mask: torch.Tensor,
        view_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
        bsz, views, frames, tokens, dim = x.shape
        k_list: list[torch.Tensor] = []
        v_list: list[torch.Tensor] = []
        for block in self.model.blocks:
            mod = block.adaLN_modulation(cond).unsqueeze(3)
            (
                shift_s,
                scale_s,
                gate_s,
                shift_t,
                scale_t,
                gate_t,
                shift_v,
                scale_v,
                gate_v,
                shift_m,
                scale_m,
                gate_m,
            ) = mod.chunk(12, dim=-1)

            h_s = _modulate(block.norm_space(x), shift_s, scale_s)
            h_s = _run_self_attn(
                block.spatial_attn,
                h_s.reshape(bsz * views * frames, tokens, dim),
                rope=spatial_rope,
                attn_mask=None,
            ).view(bsz, views, frames, tokens, dim)
            x = x + gate_s * h_s

            h_t = _modulate(block.norm_time(x), shift_t, scale_t)
            h_t_flat = h_t.permute(0, 1, 3, 2, 4).reshape(bsz * views * tokens, frames, dim)
            h_t_out, k_ctx, v_ctx = _run_self_attn_with_kv(
                block.temporal_attn,
                h_t_flat,
                rope=temporal_rope,
                attn_mask=temporal_mask,
            )
            k_list.append(k_ctx)
            v_list.append(v_ctx)
            x = x + gate_t * h_t_out.view(bsz, views, tokens, frames, dim).permute(0, 1, 3, 2, 4)

            h_v = _modulate(block.norm_view(x), shift_v, scale_v)
            h_v = _run_self_attn(
                block.view_attn,
                h_v.permute(0, 2, 3, 1, 4).reshape(bsz * frames * tokens, views, dim),
                rope=None,
                attn_mask=view_mask,
            ).view(bsz, frames, tokens, views, dim).permute(0, 3, 1, 2, 4)
            x = x + gate_v * h_v

            h_m = _modulate(block.norm_mlp(x), shift_m, scale_m)
            x = x + gate_m * block.mlp(h_m)

        return x, tuple(k_list), tuple(v_list)

    def _run_blocks_cached_step(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        k_per_block: tuple[torch.Tensor, ...],
        v_per_block: tuple[torch.Tensor, ...],
        spatial_rope: tuple[torch.Tensor, torch.Tensor],
        cos_last: torch.Tensor,
        sin_last: torch.Tensor,
        temporal_mask_last: torch.Tensor,
        view_mask_last: torch.Tensor | None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
        bsz, views, frames, tokens, dim = x.shape
        has_past = len(k_per_block) > 0
        full_k_list: list[torch.Tensor] = []
        full_v_list: list[torch.Tensor] = []

        for block_idx, block in enumerate(self.model.blocks):
            mod = block.adaLN_modulation(cond).unsqueeze(3)
            (
                shift_s,
                scale_s,
                gate_s,
                shift_t,
                scale_t,
                gate_t,
                shift_v,
                scale_v,
                gate_v,
                shift_m,
                scale_m,
                gate_m,
            ) = mod.chunk(12, dim=-1)

            h_s = _modulate(block.norm_space(x), shift_s, scale_s)
            h_s = _run_self_attn(
                block.spatial_attn,
                h_s.reshape(bsz * views * frames, tokens, dim),
                rope=spatial_rope,
                attn_mask=None,
            ).view(bsz, views, frames, tokens, dim)
            x = x + gate_s * h_s

            h_t = _modulate(block.norm_time(x), shift_t, scale_t)
            h_t_flat = h_t.permute(0, 1, 3, 2, 4).reshape(bsz * views * tokens, frames, dim)
            attn = block.temporal_attn
            qkv = attn.qkv(h_t_flat).view(
                bsz * views * tokens,
                frames,
                3,
                attn.num_heads,
                attn.head_dim,
            )
            qkv = qkv.permute(2, 0, 3, 1, 4)
            q_last, k_last, v_last = qkv.unbind(0)

            q_last = _rms_norm_safe(q_last, attn.q_norm)
            k_last = _rms_norm_safe(k_last, attn.k_norm)
            q_last = _apply_rope(q_last, cos_last, sin_last)
            k_last = _apply_rope(k_last, cos_last, sin_last)

            if has_past:
                k_past = k_per_block[block_idx].to(dtype=q_last.dtype)
                v_past = v_per_block[block_idx].to(dtype=q_last.dtype)
                k_full = torch.cat([k_past, k_last.to(dtype=q_last.dtype)], dim=2)
                v_full = torch.cat([v_past, v_last.to(dtype=q_last.dtype)], dim=2)
            else:
                k_full = k_last.to(dtype=q_last.dtype)
                v_full = v_last.to(dtype=q_last.dtype)

            full_k_list.append(k_full)
            full_v_list.append(v_full)

            dp = sdpa_dropout(q_last.device, attn.dropout if attn.training else 0.0)
            out_t = F.scaled_dot_product_attention(
                q_last,
                k_full,
                v_full,
                attn_mask=temporal_mask_last,
                dropout_p=dp,
            )
            out_t = attn.proj(out_t.transpose(1, 2).reshape(bsz * views * tokens, frames, dim))
            x = x + gate_t * out_t.view(bsz, views, tokens, frames, dim).permute(0, 1, 3, 2, 4)

            h_v = _modulate(block.norm_view(x), shift_v, scale_v)
            h_v = _run_self_attn(
                block.view_attn,
                h_v.permute(0, 2, 3, 1, 4).reshape(bsz * frames * tokens, views, dim),
                rope=None,
                attn_mask=view_mask_last,
            ).view(bsz, frames, tokens, views, dim).permute(0, 3, 1, 2, 4)
            x = x + gate_v * h_v

            h_m = _modulate(block.norm_mlp(x), shift_m, scale_m)
            x = x + gate_m * block.mlp(h_m)

        return x, tuple(full_k_list), tuple(full_v_list)

    def forward_full(
        self,
        latents_noisy: torch.Tensor,
        noise_levels: torch.Tensor,
        cond_dict: dict[str, Any] | None = None,
        *,
        return_aux: bool = True,
    ) -> WorldModelOutput:
        return self._full_forward_fn(
            latents_noisy,
            noise_levels,
            cond_dict,
            return_aux=return_aux,
        )

    def prefill_kv_cache(
        self,
        latents_ctx: torch.Tensor,
        noise_levels_ctx: torch.Tensor,
        cond_ctx: dict[str, Any] | None = None,
        *,
        return_aux: bool = False,
    ) -> tuple[CausalTemporalKVCache, WorldModelOutput | None]:
        """Run `FactDiTWorldModel` over `T_ctx` context frames and return `CausalTemporalKVCache`."""
        bsz, views, frames = latents_ctx.shape[:3]
        device = latents_ctx.device
        if frames == 0:
            empty_vf = torch.empty((bsz, views, 0), dtype=torch.bool, device=device)
            return CausalTemporalKVCache((), (), empty_vf, 0), None

        x, cond, valid_frames, g_h, g_w = self._embed_frames(latents_ctx, noise_levels_ctx, cond_ctx)
        work_dtype = self.model.patch_embed.weight.dtype
        num_tokens = g_h * g_w
        spatial_rope = self._get_spatial_rope(g_h, g_w, device, work_dtype)
        temporal_rope = self._get_temporal_rope(frames, device, work_dtype)
        temporal_mask = self.model._build_temporal_mask(valid_frames, num_tokens)
        view_mask = self.model._build_view_mask(valid_frames, num_tokens)

        x, k_tuple, v_tuple = self._prefill_blocks_fn(
            x,
            cond,
            spatial_rope,
            temporal_rope,
            temporal_mask,
            view_mask,
        )
        cache = CausalTemporalKVCache(
            k_per_block=k_tuple,
            v_per_block=v_tuple,
            valid_frames_ctx=valid_frames,
            num_frames=frames,
        )
        out = (
            self._decode_outputs(x, cond, valid_frames, g_h, g_w, return_aux=True)
            if return_aux
            else None
        )
        return cache, out

    def step_with_kv_cache(
        self,
        latent_last: torch.Tensor,
        tau_last: torch.Tensor,
        cond_last: dict[str, Any] | None,
        kv_cache: CausalTemporalKVCache,
        *,
        return_aux: bool = False,
        append_to_cache: bool = False,
    ) -> tuple[WorldModelOutput, CausalTemporalKVCache | None]:
        """Evaluate a single frame (`T_q = 1`) attending to `kv_cache` for frames `0..T_ctx - 1`."""
        if latent_last.shape[2] != 1:
            raise ValueError(
                f"step_with_kv_cache expects T_q=1 frame on dim 2, got {tuple(latent_last.shape)}"
            )
        x, cond, valid_last, g_h, g_w = self._embed_frames(latent_last, tau_last, cond_last)
        bsz, views, _, num_tokens, _ = x.shape
        device = x.device
        work_dtype = self.model.patch_embed.weight.dtype

        t_past = kv_cache.num_frames
        t_total = t_past + 1
        spatial_rope = self._get_spatial_rope(g_h, g_w, device, work_dtype)
        cos_all, sin_all = self._get_temporal_rope(t_total, device, work_dtype)
        cos_last = cos_all[t_past:t_total]
        sin_last = sin_all[t_past:t_total]

        diag_self = torch.ones((bsz, views, 1), dtype=torch.bool, device=device)
        if t_past > 0:
            key_valid = torch.cat([kv_cache.valid_frames_ctx, diag_self], dim=2)
        else:
            key_valid = diag_self
        temporal_mask_last = (
            key_valid.unsqueeze(2)
            .expand(bsz, views, num_tokens, t_total)
            .reshape(bsz * views * num_tokens, 1, 1, t_total)
        )
        view_mask_last = self.model._build_view_mask(valid_last, num_tokens)

        x, full_k_tuple, full_v_tuple = self._step_blocks_fn(
            x,
            cond,
            kv_cache.k_per_block if t_past > 0 else (),
            kv_cache.v_per_block if t_past > 0 else (),
            spatial_rope,
            cos_last,
            sin_last,
            temporal_mask_last,
            view_mask_last,
        )
        out = self._decode_outputs(x, cond, valid_last, g_h, g_w, return_aux=return_aux)
        updated_cache: CausalTemporalKVCache | None = None
        if append_to_cache:
            valid_full = (
                torch.cat([kv_cache.valid_frames_ctx, valid_last], dim=2)
                if t_past > 0
                else valid_last
            )
            updated_cache = CausalTemporalKVCache(
                k_per_block=full_k_tuple,
                v_per_block=full_v_tuple,
                valid_frames_ctx=valid_full,
                num_frames=t_total,
            )
        return out, updated_cache


# ---------------------------------------------------------------------------
# MockWorldEngine (single & batched B >= 1)
# ---------------------------------------------------------------------------


@dataclass
class _MockSlotState:
    rng: np.random.Generator
    step_idx: int
    view_player_slots: list[int]
    is_ct: np.ndarray
    alive: np.ndarray
    positions: np.ndarray
    hp: np.ndarray
    pitch: np.ndarray
    yaw: np.ndarray
    scoped: np.ndarray
    bomb_planted: bool
    bomb_coords: np.ndarray
    drift_growth: float = 0.0
    drift_view: int | None = None
    inject_nan_step: int | None = None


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

        self._slots: list[_MockSlotState] = [self._make_blank_slot()]

    @property
    def batch_size(self) -> int:
        return len(self._slots)

    @property
    def active_ego_slot(self) -> int:
        return int(self._slots[0].view_player_slots[0])

    def _build_view_slots(self) -> list[int]:
        slots = [self.ego_slot]
        for s in range(10):
            if len(slots) >= self.num_views:
                break
            if s != self.ego_slot:
                slots.append(s)
        return slots

    def _make_blank_slot(self) -> _MockSlotState:
        return _MockSlotState(
            rng=np.random.default_rng(0),
            step_idx=0,
            view_player_slots=self._build_view_slots(),
            is_ct=default_team_mask_is_ct(self.ego_slot, self.ego_team),
            alive=np.ones(10, dtype=bool),
            positions=np.zeros((10, 3), dtype=np.float32),
            hp=np.full(10, 100.0, dtype=np.float32),
            pitch=np.zeros(10, dtype=np.float32),
            yaw=np.zeros(10, dtype=np.float32),
            scoped=np.zeros(10, dtype=bool),
            bomb_planted=False,
            bomb_coords=np.array([350.0, 150.0, 0.0], dtype=np.float32),
        )

    def _reset_single_slot(
        self,
        slot_state: _MockSlotState,
        *,
        seed: int | None,
        context: Mapping[str, Any] | None,
    ) -> EngineStepResult:
        eff_seed = 0 if seed is None else int(seed)
        slot_state.rng = np.random.default_rng(eff_seed)
        slot_state.step_idx = 0

        ctx = dict(context) if context is not None else {}
        slot_state.drift_growth = float(ctx.get("drift_growth", 0.0))
        slot_state.drift_view = int(ctx["drift_view"]) if ctx.get("drift_view") is not None else None
        slot_state.inject_nan_step = (
            int(ctx["inject_nan_at_step"]) if ctx.get("inject_nan_at_step") is not None else None
        )

        src_view_order, view_slots = resolve_context_view_order_and_slots(
            context,
            target_num_views=self.num_views,
            configured_ego_slot=self.ego_slot,
            num_players=10,
        )
        slot_state.view_player_slots = view_slots
        slot_state.is_ct = resolve_player_team_mask(
            ctx.get("is_ct"),
            view_player_slots=slot_state.view_player_slots,
            src_view_order=src_view_order if context is not None else None,
            ego_slot=self.ego_slot,
            ego_team=self.ego_team,
            num_players=10,
        )

        slot_state.alive = np.ones(10, dtype=bool)
        slot_state.hp = np.full(10, 100.0, dtype=np.float32)
        slot_state.scoped = np.zeros(10, dtype=bool)

        slot_state.positions = np.zeros((10, 3), dtype=np.float32)
        slot_state.pitch = np.zeros(10, dtype=np.float32)
        slot_state.yaw = np.zeros(10, dtype=np.float32)
        for p in range(10):
            lane_offset = float((p % 5) - 2) * 90.0
            jitter = slot_state.rng.uniform(-10.0, 10.0, size=2).astype(np.float32)
            if slot_state.is_ct[p]:
                slot_state.positions[p] = np.array(
                    [-300.0 + jitter[0], lane_offset + jitter[1], 0.0],
                    dtype=np.float32,
                )
                slot_state.yaw[p] = 0.0
            else:
                slot_state.positions[p] = np.array(
                    [300.0 + jitter[0], lane_offset + jitter[1], 0.0],
                    dtype=np.float32,
                )
                slot_state.yaw[p] = 180.0

        if "alive" in ctx:
            arr = _to_numpy_bool(ctx["alive"])
            slot_state.alive = arr[-1].copy() if arr.ndim >= 2 else arr.reshape(10).copy()
        if "player_positions" in ctx:
            arr_pos = _to_numpy_float32(ctx["player_positions"])
            slot_state.positions = (
                arr_pos[-1].copy() if arr_pos.ndim >= 3 else arr_pos.reshape(10, 3).copy()
            )
        if "player_hp" in ctx:
            arr_hp = _to_numpy_float32(ctx["player_hp"])
            slot_state.hp = arr_hp[-1].copy() if arr_hp.ndim >= 2 else arr_hp.reshape(10).copy()
        slot_state.hp = np.where(
            slot_state.alive,
            np.clip(slot_state.hp, 0.0, 100.0),
            0.0,
        ).astype(np.float32)
        if "pitch" in ctx:
            arr_pitch = _to_numpy_float32(ctx["pitch"])
            last_pitch = arr_pitch[-1] if arr_pitch.ndim >= 2 else arr_pitch.reshape(10)
            slot_state.pitch = np.clip(last_pitch, -89.0, 89.0).astype(np.float32)
        if "yaw" in ctx:
            arr_yaw = _to_numpy_float32(ctx["yaw"])
            last_yaw = arr_yaw[-1] if arr_yaw.ndim >= 2 else arr_yaw.reshape(10)
            slot_state.yaw = (((last_yaw + 180.0) % 360.0) - 180.0).astype(np.float32)

        if "bomb_planted" in ctx:
            bp = _to_numpy_bool(ctx["bomb_planted"])
            slot_state.bomb_planted = bool(bp.reshape(-1)[-1])
        else:
            slot_state.bomb_planted = False

        if "bomb_coords" in ctx:
            bc = _to_numpy_float32(ctx["bomb_coords"])
            slot_state.bomb_coords = bc[-1].copy() if bc.ndim >= 2 else bc.reshape(3).copy()
        else:
            slot_state.bomb_coords = np.array([350.0, 0.0, 0.0], dtype=np.float32)

        return self._render_slot_state(slot_state, src_view_order=src_view_order)

    def _step_single_slot(
        self,
        slot_state: _MockSlotState,
        view_actions: Sequence[Mapping[str, Any]] | Mapping[str, Any],
    ) -> EngineStepResult:
        slot_state.step_idx += 1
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
            slot = slot_state.view_player_slots[v_idx]
            if not slot_state.alive[slot]:
                continue

            slot_state.pitch[slot] = float(
                np.clip(slot_state.pitch[slot] + act["delta_pitch"], -89.0, 89.0)
            )
            slot_state.yaw[slot] = float(
                ((slot_state.yaw[slot] + act["delta_yaw"] + 180.0) % 360.0) - 180.0
            )
            btns = act["buttons"]
            if btns[idx_rclick] > 0.5:
                slot_state.scoped[slot] = not slot_state.scoped[slot]

            fwd_move = float(btns[idx_fwd] > 0.5) - float(btns[idx_back] > 0.5)
            side_move = float(btns[idx_right] > 0.5) - float(btns[idx_left] > 0.5)
            if abs(fwd_move) > 0.0 or abs(side_move) > 0.0:
                speed = 215.0
                if btns[idx_duck] > 0.5:
                    speed = 85.0
                elif btns[idx_walk] > 0.5:
                    speed = 115.0
                yaw_rad = math.radians(float(slot_state.yaw[slot]))
                fwd_vec = np.array([math.cos(yaw_rad), math.sin(yaw_rad)], dtype=np.float32)
                right_vec = np.array([math.sin(yaw_rad), -math.cos(yaw_rad)], dtype=np.float32)
                wish = fwd_move * fwd_vec + side_move * right_vec
                norm = float(np.linalg.norm(wish))
                if norm > 1e-6:
                    slot_state.positions[slot, :2] += (wish / norm) * (speed * dt)

            if btns[idx_fire] > 0.5:
                shooter_ct = bool(slot_state.is_ct[slot])
                yaw_rad = math.radians(float(slot_state.yaw[slot]))
                pitch_rad = math.radians(float(slot_state.pitch[slot]))
                aim_dir = np.array(
                    [
                        math.cos(pitch_rad) * math.cos(yaw_rad),
                        math.cos(pitch_rad) * math.sin(yaw_rad),
                        -math.sin(pitch_rad),
                    ],
                    dtype=np.float64,
                )
                eye = slot_state.positions[slot].astype(np.float64) + np.array(
                    [0.0, 0.0, _EYE_HEIGHT_STAND]
                )
                best_target: int | None = None
                best_cos = 0.965
                for tgt in range(10):
                    if not slot_state.alive[tgt] or bool(slot_state.is_ct[tgt]) == shooter_ct:
                        continue
                    tgt_center = slot_state.positions[tgt].astype(np.float64) + np.array(
                        [0.0, 0.0, 38.0]
                    )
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
                    slot_state.hp[best_target] = max(0.0, float(slot_state.hp[best_target]) - dmg)
                    if slot_state.hp[best_target] <= 0.0:
                        slot_state.hp[best_target] = 0.0
                        slot_state.alive[best_target] = False

            is_t = not bool(slot_state.is_ct[slot])
            if is_t and not slot_state.bomb_planted:
                wants_plant = (btns[idx_use] > 0.5) or (
                    _C4_CLASS >= 0 and act["weapon_class"] == _C4_CLASS and btns[idx_fire] > 0.5
                )
                if wants_plant:
                    dist_site = float(
                        np.linalg.norm(slot_state.positions[slot, :2] - slot_state.bomb_coords[:2])
                    )
                    if dist_site <= 250.0:
                        slot_state.bomb_planted = True
                        slot_state.bomb_coords = slot_state.positions[slot].copy()
            elif (not is_t) and slot_state.bomb_planted and btns[idx_use] > 0.5:
                dist_bomb = float(
                    np.linalg.norm(slot_state.positions[slot, :2] - slot_state.bomb_coords[:2])
                )
                if dist_bomb <= 150.0:
                    slot_state.bomb_planted = False

        return self._render_slot_state(slot_state)

    def _render_slot_state(
        self,
        slot_state: _MockSlotState,
        *,
        src_view_order: list[int] | None = None,
    ) -> EngineStepResult:
        yy = np.linspace(-1.0, 1.0, self.lat_h, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, self.lat_w, dtype=np.float32)[None, :]

        all_latents = np.zeros((self.num_views, self.lat_c, self.lat_h, self.lat_w), dtype=np.float32)
        for v_idx, slot in enumerate(slot_state.view_player_slots):
            yaw_rad = math.radians(float(slot_state.yaw[slot]))
            pitch_rad = math.radians(float(slot_state.pitch[slot]))
            px, py, _ = slot_state.positions[slot] / 1000.0
            alive_f = 1.0 if slot_state.alive[slot] else 0.2

            all_latents[v_idx, 0] = (
                alive_f * np.sin(3.0 * (xx + yaw_rad) + px) * np.cos(2.0 * (yy + pitch_rad))
            )
            all_latents[v_idx, 1] = alive_f * np.cos(2.5 * (xx - py) + yaw_rad)
            all_latents[v_idx, 2] = alive_f * (yy - math.sin(pitch_rad))
            all_latents[v_idx, 3] = (float(slot_state.hp[slot]) / 100.0) * np.exp(-(xx**2 + yy**2))

        if slot_state.drift_growth > 0.0 and slot_state.step_idx > 0:
            scale = 1.0 + slot_state.drift_growth * float(slot_state.step_idx)
            if slot_state.drift_view is not None and 0 <= slot_state.drift_view < self.num_views:
                all_latents[slot_state.drift_view] = all_latents[slot_state.drift_view] * scale
            else:
                all_latents = all_latents * scale

        if slot_state.inject_nan_step is not None and slot_state.step_idx >= slot_state.inject_nan_step:
            all_latents[0, 0, 0, 0] = np.nan

        all_rgb: np.ndarray | None = None
        ego_rgb: np.ndarray | None = None
        if self.decode_rgb:
            all_rgb = np.zeros((self.num_views, self.obs_h, self.obs_w, 3), dtype=np.uint8)
            ry = np.linspace(0.0, 1.0, self.obs_h, dtype=np.float32)[:, None]
            rx = np.linspace(0.0, 1.0, self.obs_w, dtype=np.float32)[None, :]
            for v_idx, slot in enumerate(slot_state.view_player_slots):
                yaw_norm = (float(slot_state.yaw[slot]) + 180.0) / 360.0
                horizon = float(np.clip(0.5 - float(slot_state.pitch[slot]) / 120.0, 0.1, 0.9))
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
                if not slot_state.alive[slot]:
                    r_ch, g_ch, b_ch = r_ch * 0.35, g_ch * 0.25, b_ch * 0.25
                frame = np.stack([r_ch, g_ch, b_ch], axis=-1)
                all_rgb[v_idx] = np.clip(np.rint(frame), 0.0, 255.0).astype(np.uint8)
            ego_rgb = all_rgb[0]

        telemetry: dict[str, Any] = {
            "alive": slot_state.alive.copy(),
            "player_positions": slot_state.positions.copy(),
            "player_hp": slot_state.hp.copy(),
            "bomb_planted": bool(slot_state.bomb_planted),
            "bomb_coords": slot_state.bomb_coords.copy(),
            "is_ct": slot_state.is_ct.copy(),
            "pitch": slot_state.pitch.copy(),
            "yaw": slot_state.yaw.copy(),
        }
        ego_latent = all_latents[0].copy()
        rms, per_view_rms, is_finite = _compute_latent_rms_and_finiteness(
            ego_latent,
            all_latents,
            telemetry,
        )

        extra: dict[str, Any] = {
            "step": slot_state.step_idx,
            "ego_slot": int(slot_state.view_player_slots[0]),
            "view_player_slots": list(slot_state.view_player_slots),
            "per_view_latent_rms": per_view_rms,
            "pitch": slot_state.pitch.copy(),
            "yaw": slot_state.yaw.copy(),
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

    def reset_batch(
        self,
        *,
        num_envs: int | None = None,
        seeds: Sequence[int | None] | int | None = None,
        contexts: Sequence[Mapping[str, Any] | None] | Mapping[str, Any] | None = None,
    ) -> list[EngineStepResult]:
        if num_envs is None:
            if isinstance(seeds, Sequence) and not isinstance(seeds, (str, bytes)):
                eff_b = len(seeds)
            elif isinstance(contexts, Sequence) and not isinstance(contexts, (str, bytes, Mapping)):
                eff_b = len(contexts)
            else:
                eff_b = max(1, len(self._slots))
        else:
            eff_b = int(num_envs)
        if eff_b < 1:
            raise ValueError(f"num_envs must be >= 1, got {eff_b}")

        seed_list, ctx_list = _normalize_batch_seeds_and_contexts(
            num_envs=eff_b,
            seeds=seeds,
            contexts=contexts,
        )
        self._slots = [self._make_blank_slot() for _ in range(eff_b)]
        return [
            self._reset_single_slot(self._slots[b], seed=seed_list[b], context=ctx_list[b])
            for b in range(eff_b)
        ]

    def reset_slots(
        self,
        slot_indices: Sequence[int],
        *,
        seeds: Sequence[int | None] | None = None,
        contexts: Sequence[Mapping[str, Any] | None] | None = None,
    ) -> list[EngineStepResult]:
        indices = [int(i) for i in slot_indices]
        k = len(indices)
        if k == 0:
            return []
        seed_list = [None] * k if seeds is None else [None if s is None else int(s) for s in seeds]
        ctx_list = [None] * k if contexts is None else list(contexts)
        if len(seed_list) != k or len(ctx_list) != k:
            raise ValueError("seeds and contexts lengths must match slot_indices")

        results: list[EngineStepResult] = []
        for idx, b in enumerate(indices):
            if not (0 <= b < len(self._slots)):
                raise IndexError(f"Slot index {b} out of range for batch_size={len(self._slots)}")
            results.append(
                self._reset_single_slot(self._slots[b], seed=seed_list[idx], context=ctx_list[idx])
            )
        return results

    def step_batch(
        self,
        batch_view_actions: Sequence[Sequence[Mapping[str, Any]] | Mapping[str, Any]],
    ) -> list[EngineStepResult]:
        if len(batch_view_actions) != len(self._slots):
            raise ValueError(
                f"Expected {len(self._slots)} batch_view_actions entries, got {len(batch_view_actions)}"
            )
        return [
            self._step_single_slot(self._slots[b], batch_view_actions[b])
            for b in range(len(self._slots))
        ]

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
        return None


# ---------------------------------------------------------------------------
# FactDiTWorldEngine (single & batched B >= 1, KV-cached, bf16, torch.compile)
# ---------------------------------------------------------------------------


@dataclass
class _FactDiTSlotState:
    generator: torch.Generator
    step_idx: int
    context_len: int
    view_player_slots: list[int]
    src_view_order: list[int]
    is_ct: np.ndarray
    latents_seq: torch.Tensor
    cond_seq: dict[str, torch.Tensor]
    anchor_view_matrix: np.ndarray | None
    view_pitch: np.ndarray
    view_yaw: np.ndarray
    view_eye: np.ndarray
    view_scoped: np.ndarray
    last_telemetry: dict[str, Any]


def _factdit_player_angles(
    slot_st: _FactDiTSlotState, num_players: int = 10
) -> dict[str, np.ndarray]:
    """Per-player `(num_players,)` pitch/yaw in degrees from each view's camera (0 if unviewed)."""
    pitch = np.zeros(num_players, dtype=np.float32)
    yaw = np.zeros(num_players, dtype=np.float32)
    for v_i, p_slot in enumerate(slot_st.view_player_slots):
        if 0 <= int(p_slot) < num_players:
            pitch[int(p_slot)] = slot_st.view_pitch[v_i]
            yaw[int(p_slot)] = slot_st.view_yaw[v_i]
    return {"pitch": pitch, "yaw": yaw}


class FactDiTWorldEngine:
    """Real Diffusion Forcing world-model engine wrapping `FactDiTWorldModel` + VAE.

    Supports both single-episode (`reset` / `step`) and batched (`reset_batch` / `reset_slots` /
    `step_batch`) execution across `B >= 1` parallel episodes on CPU or CUDA, with causal temporal
    KV caching across denoising steps, optional `bf16` autocast (`use_bf16`), optional
    `torch.compile` (`compile_model`), and complete VAE bypass when `decode_rgb=False`.
    """

    def __init__(
        self,
        config: DreamedEnvConfig | None = None,
        *,
        model: FactDiTWorldModel | None = None,
        vae: nn.Module | None = None,
        use_kv_cache: bool | None = None,
        use_bf16: bool | None = None,
        compile_model: bool | None = None,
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

        self.use_kv_cache = (
            self.config.engine.use_kv_cache if use_kv_cache is None else bool(use_kv_cache)
        )
        self.use_bf16 = self.config.engine.use_bf16 if use_bf16 is None else bool(use_bf16)
        self.compile_model = (
            self.config.engine.compile_model if compile_model is None else bool(compile_model)
        )

        self.device = self._resolve_device(self.config.engine.device)
        self.model = self._init_model(model, allow_unsafe_pickle=allow_unsafe_pickle)
        self.vae, self.vae_scaling_factor = self._init_vae(vae)
        self.cached_wrapper = CachedFactDiTWrapper(self.model, compile_model=self.compile_model)

        self.lat_c = self.model.config.latent_channels
        self.lat_h = self.model.config.latent_height
        self.lat_w = self.model.config.latent_width

        self._taus = self._build_denoise_schedule()
        self._slots: list[_FactDiTSlotState] = []
        self._clean_kv_cache: CausalTemporalKVCache | None = None
        self._clean_kv_slot_win_indices: list[list[int]] = []

    @property
    def batch_size(self) -> int:
        return len(self._slots)

    @property
    def active_ego_slot(self) -> int:
        if self._slots:
            return int(self._slots[0].view_player_slots[0])
        return int(self._build_view_slots()[0])

    @staticmethod
    def _resolve_device(device_str: str) -> torch.device:
        dev = torch.device(device_str)
        if dev.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "EngineConfig specifies device='cuda', but CUDA is not available on this host."
            )
        return dev

    def _autocast_context(self) -> contextlib.AbstractContextManager[Any]:
        if not self.use_bf16:
            return contextlib.nullcontext()
        if self.device.type == "cuda":
            amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            return torch.amp.autocast("cuda", dtype=amp_dtype)
        if self.device.type == "cpu":
            return torch.amp.autocast("cpu", dtype=torch.bfloat16)
        return contextlib.nullcontext()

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
        if not self.decode_rgb:
            # Skip VAE initialization/download entirely in latent-only mode.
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

    def _rand_normal_gen(
        self,
        generator: torch.Generator,
        shape: tuple[int, ...],
        dtype: torch.dtype,
    ) -> torch.Tensor:
        cpu_noise = torch.randn(shape, generator=generator, dtype=torch.float32)
        return cpu_noise.to(device=self.device, dtype=dtype)

    def _compute_slot_window_indices(self, total_frames: int, context_len: int) -> list[int]:
        """Select `<= causal_window` frame indices with `anchor_frames` pinned at index `0..A-1`."""
        if total_frames <= self.causal_window:
            return list(range(total_frames))
        eff_anchor = min(self.anchor_frames, context_len, self.causal_window - 1)
        tail_len = self.causal_window - eff_anchor
        tail_start = total_frames - tail_len
        return [*range(eff_anchor), *range(tail_start, total_frames)]

    def _decode_batch_rgb(
        self,
        latents_bvc: torch.Tensor,
    ) -> list[tuple[np.ndarray | None, np.ndarray | None]]:
        """Decode `(B, V, C, H, W)` latents in one batched VAE call, or skip completely when `decode_rgb=False`."""
        bsz = int(latents_bvc.shape[0])
        if not self.decode_rgb or self.vae is None:
            return [(None, None)] * bsz

        finite_per_slot = torch.isfinite(latents_bvc).reshape(bsz, -1).all(dim=1)
        results: list[tuple[np.ndarray | None, np.ndarray | None]] = [(None, None)] * bsz

        finite_indices = torch.nonzero(finite_per_slot, as_tuple=False).reshape(-1).tolist()
        if len(finite_indices) < bsz:
            for b in range(bsz):
                if not bool(finite_per_slot[b].item()):
                    zeros = np.zeros((self.num_views, self.obs_h, self.obs_w, 3), dtype=np.uint8)
                    results[b] = (zeros[0], zeros)

        if not finite_indices:
            return results

        idx_t = torch.tensor(finite_indices, device=latents_bvc.device, dtype=torch.long)
        valid_bvc = latents_bvc.index_select(0, idx_t)
        b_valid = int(valid_bvc.shape[0])

        decoded = decode_latents_to_rgb(
            valid_bvc,
            self.vae,
            scaling_factor=self.vae_scaling_factor,
        )  # (b_valid, V, 3, H_dec, W_dec)
        if decoded.shape[-2:] != (self.obs_h, self.obs_w):
            flat_dec = decoded.reshape(b_valid * self.num_views, 3, decoded.shape[-2], decoded.shape[-1])
            flat_dec = F.interpolate(
                flat_dec,
                size=(self.obs_h, self.obs_w),
                mode="bilinear",
                align_corners=False,
            )
            decoded = flat_dec.view(b_valid, self.num_views, 3, self.obs_h, self.obs_w)

        rgb_u8 = (
            ((decoded.float().clamp(-1.0, 1.0) + 1.0) * 127.5)
            .round()
            .to(dtype=torch.uint8)
            .permute(0, 1, 3, 4, 2)
            .contiguous()
            .cpu()
            .numpy()
        )
        for out_i, b in enumerate(finite_indices):
            slot_all_rgb = rgb_u8[out_i]
            results[b] = (slot_all_rgb[0], slot_all_rgb)
        return results

    def _extract_batch_last_frame_telemetry(
        self,
        telemetry_pred: dict[str, torch.Tensor],
        slots: Sequence[_FactDiTSlotState],
        *,
        use_slot_fallback: bool,
    ) -> list[dict[str, Any]]:
        num_p = self.model.config.num_players
        bsz = len(slots)
        anchor_vm_np = np.broadcast_to(np.eye(4, dtype=np.float64), (bsz, 4, 4)).copy()
        anchor_valid_np = np.zeros(bsz, dtype=bool)
        for b, slot_st in enumerate(slots):
            avm = slot_st.anchor_view_matrix
            if avm is not None:
                mat = np.asarray(avm, dtype=np.float64)
                if mat.shape == (4, 4) and np.all(np.isfinite(mat)) and abs(np.linalg.det(mat)) >= 1e-12:
                    anchor_vm_np[b] = mat
                    anchor_valid_np[b] = True

        anchor_dtype = torch.float32 if self.device.type == "mps" else torch.float64
        anchor_vm_t = torch.from_numpy(anchor_vm_np).to(device=self.device, dtype=anchor_dtype)
        anchor_valid_t = torch.from_numpy(anchor_valid_np).to(device=self.device, dtype=torch.bool)
        decoded = self.model.decode_telemetry(
            telemetry_pred,
            anchor_view_matrix=anchor_vm_t,
            anchor_valid=anchor_valid_t,
        )
        if not decoded:
            out_list: list[dict[str, Any]] = []
            for slot_st in slots:
                fb = slot_st.last_telemetry if use_slot_fallback and slot_st.last_telemetry else None
                if fb is not None:
                    out_list.append(
                        {
                            "alive": _to_numpy_bool(fb["alive"]).copy(),
                            "player_positions": _to_numpy_float32(fb["player_positions"]).copy(),
                            "player_hp": _to_numpy_float32(fb["player_hp"]).copy(),
                            "bomb_planted": bool(fb["bomb_planted"]),
                            "bomb_coords": _to_numpy_float32(fb["bomb_coords"]).copy(),
                            "is_ct": slot_st.is_ct.copy(),
                        }
                    )
                else:
                    out_list.append(
                        {
                            "alive": np.ones(num_p, dtype=bool),
                            "player_positions": np.zeros((num_p, 3), dtype=np.float32),
                            "player_hp": np.full(num_p, 100.0, dtype=np.float32),
                            "bomb_planted": False,
                            "bomb_coords": np.zeros(3, dtype=np.float32),
                            "is_ct": slot_st.is_ct.copy(),
                        }
                    )
            return out_list

        alive_batch = _to_numpy_bool(decoded["alive"][:, -1])
        pos_batch = _to_numpy_float32(decoded["player_positions"][:, -1])
        hp_batch = _to_numpy_float32(decoded["player_hp"][:, -1])
        bp_batch = _to_numpy_bool(decoded["bomb_planted"][:, -1])
        bc_batch = _to_numpy_float32(decoded["bomb_coords"][:, -1])

        out_list = []
        for b in range(bsz):
            slot_st = slots[b]
            alive_np = alive_batch[b].copy()
            hp_np = np.where(alive_np, np.clip(hp_batch[b], 0.0, 100.0), 0.0).astype(np.float32)
            fb = slot_st.last_telemetry if use_slot_fallback and slot_st.last_telemetry else None
            if anchor_valid_np[b] and np.all(np.isfinite(pos_batch[b])):
                pos_np = pos_batch[b].copy()
            elif fb is not None and "player_positions" in fb:
                pos_np = _to_numpy_float32(fb["player_positions"]).copy()
            else:
                pos_np = np.zeros((num_p, 3), dtype=np.float32)

            if anchor_valid_np[b] and np.all(np.isfinite(bc_batch[b])):
                bc_np = bc_batch[b].copy()
            elif fb is not None and "bomb_coords" in fb:
                bc_np = _to_numpy_float32(fb["bomb_coords"]).copy()
            else:
                bc_np = np.zeros(3, dtype=np.float32)

            if alive_np.shape[0] != len(slot_st.is_ct):
                slot_st.is_ct = default_team_mask_is_ct(
                    int(slot_st.view_player_slots[0]),
                    self.ego_team,
                    num_players=int(alive_np.shape[0]),
                )
            out_list.append(
                {
                    "alive": alive_np,
                    "player_positions": pos_np,
                    "player_hp": hp_np,
                    "bomb_planted": bool(bp_batch[b]),
                    "bomb_coords": bc_np,
                    "is_ct": slot_st.is_ct.copy(),
                }
            )
        return out_list

    def _build_synthetic_slot_context(
        self,
        generator: torch.Generator,
        view_player_slots: Sequence[int],
        is_ct: np.ndarray,
    ) -> dict[str, torch.Tensor]:
        t_ctx = self.context_frames_default
        v = self.num_views
        work_dtype = self.model.patch_embed.weight.dtype

        latents = (
            self._rand_normal_gen(generator, (1, v, t_ctx, self.lat_c, self.lat_h, self.lat_w), work_dtype)
            * 0.2
        )
        vm = np.zeros((v, t_ctx, 4, 4), dtype=np.float32)
        proj = np.broadcast_to(build_cs2_projection(), (v, t_ctx, 4, 4)).copy()
        for v_i, slot in enumerate(view_player_slots):
            is_ct_slot = bool(is_ct[slot])
            lane = float((slot % 5) - 2) * 90.0
            eye = np.array(
                [-300.0 if is_ct_slot else 300.0, lane, _EYE_HEIGHT_STAND],
                dtype=np.float32,
            )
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
    ) -> dict[str, torch.Tensor]:
        work_dtype = self.model.patch_embed.weight.dtype
        raw_lat = torch.as_tensor(ctx["latents"], device=self.device, dtype=work_dtype)
        if raw_lat.ndim == 5:
            raw_lat = raw_lat.unsqueeze(0)
        if raw_lat.ndim != 6:
            raise ValueError(f"Expected context latents rank 5 or 6, got {tuple(raw_lat.shape)}")
        if raw_lat.shape[0] != 1:
            raw_lat = raw_lat[:1]

        order_t = torch.tensor(list(src_view_order), device=self.device, dtype=torch.long)
        raw_lat = raw_lat.index_select(1, order_t)

        v = self.num_views
        t_ctx = int(raw_lat.shape[2])

        def _select_views(t: torch.Tensor) -> torch.Tensor:
            if t.shape[0] != 1:
                t = t[:1]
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

        has_view_matrix = "view_matrix" in ctx and ctx["view_matrix"] is not None
        if has_view_matrix:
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

        identity_order = list(src_view_order) == list(range(len(src_view_order)))
        if (not has_view_matrix) and identity_order and "plucker" in ctx and ctx["plucker"] is not None:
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

    def _prepare_slot_state(
        self,
        *,
        seed: int | None,
        context: Mapping[str, Any] | None,
    ) -> _FactDiTSlotState:
        eff_seed = 0 if seed is None else int(seed)
        gen = torch.Generator(device="cpu").manual_seed(eff_seed)
        num_p = self.model.config.num_players

        src_view_order, view_slots = resolve_context_view_order_and_slots(
            context,
            target_num_views=self.num_views,
            configured_ego_slot=self.ego_slot,
            num_players=num_p,
        )
        is_ct = resolve_player_team_mask(
            context.get("is_ct") if context is not None else None,
            view_player_slots=view_slots,
            src_view_order=src_view_order if context is not None else None,
            ego_slot=self.ego_slot,
            ego_team=self.ego_team,
            num_players=num_p,
        )

        if context is not None and "latents" in context:
            norm_ctx = self._normalize_provided_context(context, src_view_order)
        else:
            norm_ctx = self._build_synthetic_slot_context(gen, view_slots, is_ct)

        latents_seq = norm_ctx.pop("latents")
        cond_seq = norm_ctx
        context_len = int(latents_seq.shape[2])

        vm_ctx_np = cond_seq["view_matrix"][0].detach().float().cpu().numpy()
        vf_ctx_np = cond_seq["valid_frames"][0].detach().cpu().numpy()
        cv_ctx_np = cond_seq["camera_valid"][0].detach().cpu().numpy()
        has_precomputed_plucker_without_vm = (
            context is not None
            and "latents" in context
            and ("view_matrix" not in context or context["view_matrix"] is None)
            and ("plucker" in context and context["plucker"] is not None)
        )
        anchor_vm: np.ndarray | None = None
        if not has_precomputed_plucker_without_vm:
            for v_i, t_i in np.argwhere(vf_ctx_np & cv_ctx_np):
                cand = vm_ctx_np[int(v_i), int(t_i)].astype(np.float64)
                if np.all(np.isfinite(cand)) and abs(np.linalg.det(cand)) >= 1e-12:
                    anchor_vm = cand
                    break

        view_eye = np.zeros((self.num_views, 3), dtype=np.float32)
        view_pitch = np.zeros(self.num_views, dtype=np.float32)
        view_yaw = np.zeros(self.num_views, dtype=np.float32)
        view_scoped = np.zeros(self.num_views, dtype=bool)
        for v_i in range(self.num_views):
            eye, p_deg, y_deg = extract_pose_from_view_matrix(vm_ctx_np[v_i, -1])
            view_eye[v_i] = eye
            view_pitch[v_i] = p_deg
            view_yaw[v_i] = y_deg
            view_scoped[v_i] = bool(cond_seq["is_scoped"][0, v_i, -1].item())

        return _FactDiTSlotState(
            generator=gen,
            step_idx=0,
            context_len=context_len,
            view_player_slots=view_slots,
            src_view_order=src_view_order,
            is_ct=is_ct,
            latents_seq=latents_seq,
            cond_seq=cond_seq,
            anchor_view_matrix=anchor_vm,
            view_pitch=view_pitch,
            view_yaw=view_yaw,
            view_eye=view_eye,
            view_scoped=view_scoped,
            last_telemetry={},
        )

    def _assemble_window_batch(
        self,
        slots: Sequence[_FactDiTSlotState],
        slot_win_indices: Sequence[Sequence[int]],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], bool]:
        """Assemble `(B, V, W_max, ...)` window tensors, left-padding shorter slots with `valid_frames=False`."""
        bsz = len(slots)
        win_lens = [len(w) for w in slot_win_indices]
        w_max = max(win_lens)
        all_same_len = min(win_lens) == w_max
        work_dtype = self.model.patch_embed.weight.dtype

        if all_same_len:
            lat_parts: list[torch.Tensor] = []
            cond_parts: dict[str, list[torch.Tensor]] = {k: [] for k in slots[0].cond_seq}
            for b, slot_st in enumerate(slots):
                idx_t = torch.tensor(list(slot_win_indices[b]), device=self.device, dtype=torch.long)
                lat_parts.append(slot_st.latents_seq.index_select(2, idx_t))
                for k, v_seq in slot_st.cond_seq.items():
                    cond_parts[k].append(v_seq.index_select(2, idx_t))
            win_latents = torch.cat(lat_parts, dim=0)
            win_cond = {k: torch.cat(parts, dim=0) for k, parts in cond_parts.items()}
            return win_latents, win_cond, True

        win_latents = torch.zeros(
            (bsz, self.num_views, w_max, self.lat_c, self.lat_h, self.lat_w),
            device=self.device,
            dtype=work_dtype,
        )
        win_cond = {}
        for k, ref_t in slots[0].cond_seq.items():
            tail_shape = ref_t.shape[3:]
            win_cond[k] = torch.zeros(
                (bsz, self.num_views, w_max, *tail_shape),
                device=self.device,
                dtype=ref_t.dtype,
            )

        for b, slot_st in enumerate(slots):
            w_len = win_lens[b]
            pad = w_max - w_len
            idx_t = torch.tensor(list(slot_win_indices[b]), device=self.device, dtype=torch.long)
            win_latents[b : b + 1, :, pad:w_max] = slot_st.latents_seq.index_select(2, idx_t)
            for k, v_seq in slot_st.cond_seq.items():
                win_cond[k][b : b + 1, :, pad:w_max] = v_seq.index_select(2, idx_t)

        return win_latents, win_cond, False

    def _finalize_reset_for_slots(
        self,
        target_slots: Sequence[_FactDiTSlotState],
        contexts: Sequence[Mapping[str, Any] | None],
        *,
        populate_global_clean_cache: bool,
    ) -> list[EngineStepResult]:
        bsz = len(target_slots)
        slot_win_indices = [
            self._compute_slot_window_indices(st.context_len, st.context_len)
            for st in target_slots
        ]
        win_latents, win_cond, all_same_len = self._assemble_window_batch(
            target_slots,
            slot_win_indices,
        )
        w_max = int(win_latents.shape[2])
        zero_tau = torch.zeros((bsz, self.num_views, w_max), device=self.device, dtype=torch.float32)

        with self._autocast_context():
            if populate_global_clean_cache and self.use_kv_cache and all_same_len:
                clean_cache, aux_out_opt = self.cached_wrapper.prefill_kv_cache(
                    win_latents,
                    zero_tau,
                    win_cond,
                    return_aux=True,
                )
                assert aux_out_opt is not None
                aux_out = aux_out_opt
                self._clean_kv_cache = clean_cache
                self._clean_kv_slot_win_indices = [list(w) for w in slot_win_indices]
            else:
                aux_out = self.cached_wrapper.forward_full(
                    win_latents,
                    zero_tau,
                    win_cond,
                    return_aux=True,
                )

        pred_telemetries = self._extract_batch_last_frame_telemetry(
            aux_out.telemetry_pred,
            target_slots,
            use_slot_fallback=False,
        )

        last_latents_bvc = torch.cat([st.latents_seq[:, :, -1] for st in target_slots], dim=0)
        rgb_list = self._decode_batch_rgb(last_latents_bvc)
        all_latents_batch_np = last_latents_bvc.detach().float().cpu().numpy()

        results: list[EngineStepResult] = []
        for b, slot_st in enumerate(target_slots):
            ctx = contexts[b]
            if ctx is not None and all(
                k in ctx for k in ("alive", "player_positions", "player_hp", "bomb_planted", "bomb_coords")
            ):
                alive_arr = _to_numpy_bool(ctx["alive"])
                pos_arr = _to_numpy_float32(ctx["player_positions"])
                hp_arr = _to_numpy_float32(ctx["player_hp"])
                bp_arr = _to_numpy_bool(ctx["bomb_planted"])
                bc_arr = _to_numpy_float32(ctx["bomb_coords"])
                alive_last = alive_arr[-1].copy() if alive_arr.ndim >= 2 else alive_arr.copy()
                hp_last = hp_arr[-1].copy() if hp_arr.ndim >= 2 else hp_arr.copy()
                telemetry = {
                    "alive": alive_last,
                    "player_positions": pos_arr[-1].copy() if pos_arr.ndim >= 3 else pos_arr.copy(),
                    "player_hp": np.where(alive_last, np.clip(hp_last, 0.0, 100.0), 0.0).astype(
                        np.float32
                    ),
                    "bomb_planted": bool(bp_arr.reshape(-1)[-1]),
                    "bomb_coords": bc_arr[-1].copy() if bc_arr.ndim >= 2 else bc_arr.copy(),
                    "is_ct": slot_st.is_ct.copy(),
                }
            else:
                telemetry = pred_telemetries[b]

            slot_st.last_telemetry = telemetry
            all_latents_np = all_latents_batch_np[b].copy()
            ego_latent_np = all_latents_np[0].copy()
            ego_rgb, all_rgb = rgb_list[b]
            rms, per_view_rms, is_finite = _compute_latent_rms_and_finiteness(
                ego_latent_np,
                all_latents_np,
                telemetry,
            )
            results.append(
                EngineStepResult(
                    latent=ego_latent_np,
                    all_latents=all_latents_np,
                    rgb=ego_rgb,
                    all_rgb=all_rgb,
                    telemetry=telemetry,
                    latent_rms=rms,
                    is_finite=is_finite,
                    extra={
                        "step": 0,
                        "context_len": slot_st.context_len,
                        "window_indices": list(slot_win_indices[b]),
                        "ego_slot": int(slot_st.view_player_slots[0]),
                        "view_player_slots": list(slot_st.view_player_slots),
                        "src_view_order": list(slot_st.src_view_order),
                        "per_view_latent_rms": per_view_rms,
                        **_factdit_player_angles(slot_st),
                    },
                )
            )
        return results

    @torch.no_grad()
    def reset_batch(
        self,
        *,
        num_envs: int | None = None,
        seeds: Sequence[int | None] | int | None = None,
        contexts: Sequence[Mapping[str, Any] | None] | Mapping[str, Any] | None = None,
    ) -> list[EngineStepResult]:
        """Reset `B >= 1` parallel episodes and run a single batched initial telemetry pass."""
        if num_envs is None:
            if isinstance(seeds, Sequence) and not isinstance(seeds, (str, bytes)):
                eff_b = len(seeds)
            elif isinstance(contexts, Sequence) and not isinstance(contexts, (str, bytes, Mapping)):
                eff_b = len(contexts)
            else:
                eff_b = max(1, len(self._slots))
        else:
            eff_b = int(num_envs)
        if eff_b < 1:
            raise ValueError(f"num_envs must be >= 1, got {eff_b}")

        seed_list, ctx_list = _normalize_batch_seeds_and_contexts(
            num_envs=eff_b,
            seeds=seeds,
            contexts=contexts,
        )
        self._clean_kv_cache = None
        self._clean_kv_slot_win_indices = []
        self._slots = [
            self._prepare_slot_state(seed=seed_list[b], context=ctx_list[b])
            for b in range(eff_b)
        ]
        return self._finalize_reset_for_slots(
            self._slots,
            ctx_list,
            populate_global_clean_cache=True,
        )

    @torch.no_grad()
    def reset_slots(
        self,
        slot_indices: Sequence[int],
        *,
        seeds: Sequence[int | None] | None = None,
        contexts: Sequence[Mapping[str, Any] | None] | None = None,
    ) -> list[EngineStepResult]:
        """Reset a subset of batch slots in-place (used by `VectorizedDreamedCS2Env(auto_reset=True)`)."""
        indices = [int(i) for i in slot_indices]
        k = len(indices)
        if k == 0:
            return []
        seed_list = [None] * k if seeds is None else [None if s is None else int(s) for s in seeds]
        ctx_list = [None] * k if contexts is None else list(contexts)
        if len(seed_list) != k or len(ctx_list) != k:
            raise ValueError("seeds and contexts lengths must match slot_indices")

        for b in indices:
            if not (0 <= b < len(self._slots)):
                raise IndexError(f"Slot index {b} out of range for batch_size={len(self._slots)}")

        self._clean_kv_cache = None
        self._clean_kv_slot_win_indices = []

        target_slots: list[_FactDiTSlotState] = []
        for idx, b in enumerate(indices):
            new_slot = self._prepare_slot_state(seed=seed_list[idx], context=ctx_list[idx])
            self._slots[b] = new_slot
            target_slots.append(new_slot)

        populate_all = k == len(self._slots) and set(indices) == set(range(len(self._slots)))
        if populate_all:
            # Ensure global cache slot ordering matches 0..B-1 when all slots were reset.
            ordered_ctxs: list[Mapping[str, Any] | None] = [None] * len(self._slots)
            for idx, b in enumerate(indices):
                ordered_ctxs[b] = ctx_list[idx]
            all_res = self._finalize_reset_for_slots(
                self._slots,
                ordered_ctxs,
                populate_global_clean_cache=True,
            )
            return [all_res[b] for b in indices]

        return self._finalize_reset_for_slots(
            target_slots,
            ctx_list,
            populate_global_clean_cache=False,
        )

    @torch.no_grad()
    def step_batch(
        self,
        batch_view_actions: Sequence[Sequence[Mapping[str, Any]] | Mapping[str, Any]],
    ) -> list[EngineStepResult]:
        """Advance `B >= 1` episodes simultaneously with KV-cached Diffusion Forcing denoising."""
        if not self._slots:
            raise RuntimeError("FactDiTWorldEngine.reset() or reset_batch() must be called before step().")
        bsz = len(self._slots)
        if len(batch_view_actions) != bsz:
            raise ValueError(
                f"Expected {bsz} batch_view_actions entries, got {len(batch_view_actions)}"
            )

        work_dtype = self.model.patch_embed.weight.dtype
        dt = 1.0 / float(self.step_hz)
        n_btn = self.model.config.num_buttons
        n_wpn = self.model.config.num_weapons

        idx_fwd = BUTTON_INDEX["forward"]
        idx_back = BUTTON_INDEX["back"]
        idx_left = BUTTON_INDEX["left"]
        idx_right = BUTTON_INDEX["right"]
        idx_duck = BUTTON_INDEX["duck"]
        idx_walk = BUTTON_INDEX["walk"]
        idx_rclick = BUTTON_INDEX["rightclick"]

        slot_win_indices: list[list[int]] = []
        slot_total_frames: list[int] = []

        for b, slot_st in enumerate(self._slots):
            slot_st.step_idx += 1
            acts = _expand_view_actions(batch_view_actions[b], self.num_views)

            dp_new = np.zeros((1, self.num_views, 1), dtype=np.float32)
            dy_new = np.zeros((1, self.num_views, 1), dtype=np.float32)
            btn_new = np.zeros((1, self.num_views, 1, n_btn), dtype=np.float32)
            wpn_new = np.zeros((1, self.num_views, 1), dtype=np.int64)
            scoped_new = np.zeros((1, self.num_views, 1), dtype=bool)
            fx_new = np.zeros((1, self.num_views, 1), dtype=np.float32)
            vm_new = np.zeros((self.num_views, 1, 4, 4), dtype=np.float32)
            proj_new = np.zeros((self.num_views, 1, 4, 4), dtype=np.float32)

            prev_positions = _to_numpy_float32(slot_st.last_telemetry["player_positions"])
            for v_i, act in enumerate(acts):
                dp = float(act["delta_pitch"])
                dy = float(act["delta_yaw"])
                btns = act["buttons"]
                w_cls = int(np.clip(act["weapon_class"], 0, n_wpn - 1))

                slot_st.view_pitch[v_i] = float(np.clip(slot_st.view_pitch[v_i] + dp, -89.0, 89.0))
                slot_st.view_yaw[v_i] = float(
                    ((slot_st.view_yaw[v_i] + dy + 180.0) % 360.0) - 180.0
                )
                if btns[idx_rclick] > 0.5:
                    slot_st.view_scoped[v_i] = not slot_st.view_scoped[v_i]

                p_slot = slot_st.view_player_slots[v_i]
                eye_h = _EYE_HEIGHT_DUCK if btns[idx_duck] > 0.5 else _EYE_HEIGHT_STAND
                if p_slot < prev_positions.shape[0] and np.all(np.isfinite(prev_positions[p_slot])):
                    base_xy = prev_positions[p_slot, :2].copy()
                    base_z = float(prev_positions[p_slot, 2])
                else:
                    base_xy = slot_st.view_eye[v_i, :2].copy()
                    base_z = float(slot_st.view_eye[v_i, 2]) - eye_h

                fwd_move = float(btns[idx_fwd] > 0.5) - float(btns[idx_back] > 0.5)
                side_move = float(btns[idx_right] > 0.5) - float(btns[idx_left] > 0.5)
                if abs(fwd_move) > 0.0 or abs(side_move) > 0.0:
                    speed = (
                        85.0
                        if btns[idx_duck] > 0.5
                        else (115.0 if btns[idx_walk] > 0.5 else 215.0)
                    )
                    yaw_rad = math.radians(float(slot_st.view_yaw[v_i]))
                    fwd_vec = np.array([math.cos(yaw_rad), math.sin(yaw_rad)], dtype=np.float32)
                    right_vec = np.array([math.sin(yaw_rad), -math.cos(yaw_rad)], dtype=np.float32)
                    wish = fwd_move * fwd_vec + side_move * right_vec
                    w_norm = float(np.linalg.norm(wish))
                    if w_norm > 1e-6:
                        base_xy = base_xy + (wish / w_norm) * (speed * dt)

                slot_st.view_eye[v_i] = np.array(
                    [base_xy[0], base_xy[1], base_z + eye_h],
                    dtype=np.float32,
                )
                fx_val = _SCOPED_FX if slot_st.view_scoped[v_i] else _DEFAULT_FX
                fy_val = fx_val * (_DEFAULT_FY / _DEFAULT_FX)

                dp_new[0, v_i, 0] = dp
                dy_new[0, v_i, 0] = dy
                btn_new[0, v_i, 0, : min(len(btns), n_btn)] = btns[:n_btn]
                wpn_new[0, v_i, 0] = w_cls
                scoped_new[0, v_i, 0] = slot_st.view_scoped[v_i]
                fx_new[0, v_i, 0] = fx_val
                vm_new[v_i, 0] = build_cs2_view_matrix(
                    slot_st.view_eye[v_i],
                    slot_st.view_pitch[v_i],
                    slot_st.view_yaw[v_i],
                )
                proj_new[v_i, 0] = build_cs2_projection(fx=fx_val, fy=fy_val)

            if slot_st.anchor_view_matrix is not None:
                plucker_np = plucker_rays_from_cameras(
                    vm_new,
                    proj_new,
                    height=self.lat_h,
                    width=self.lat_w,
                    anchor_view_matrix=slot_st.anchor_view_matrix,
                )
                step_cam_valid = torch.ones(
                    (1, self.num_views, 1), device=self.device, dtype=torch.bool
                )
            else:
                plucker_np = np.zeros(
                    (self.num_views, 1, 6, self.lat_h, self.lat_w), dtype=np.float32
                )
                step_cam_valid = torch.zeros(
                    (1, self.num_views, 1), device=self.device, dtype=torch.bool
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
                "camera_valid": step_cam_valid,
            }
            for k, tensor_step in new_cond_step.items():
                slot_st.cond_seq[k] = torch.cat([slot_st.cond_seq[k], tensor_step], dim=2)

            z_init = self._rand_normal_gen(
                slot_st.generator,
                (1, self.num_views, 1, self.lat_c, self.lat_h, self.lat_w),
                work_dtype,
            )
            slot_st.latents_seq = torch.cat([slot_st.latents_seq, z_init], dim=2)
            total_frames = int(slot_st.latents_seq.shape[2])
            slot_total_frames.append(total_frames)
            slot_win_indices.append(
                self._compute_slot_window_indices(total_frames, slot_st.context_len)
            )

        clean_win_latents, win_cond, all_same_len = self._assemble_window_batch(
            self._slots,
            slot_win_indices,
        )
        w_max = int(clean_win_latents.shape[2])
        work_win_latents = clean_win_latents.clone()

        gt_tau = float(self.model.config.context_noise_level)
        rollout_tau = float(self.rollout_context_noise)
        tau_win = torch.zeros((bsz, self.num_views, w_max), device=self.device, dtype=torch.float32)
        any_hist_noise = False

        for b, slot_st in enumerate(self._slots):
            w_indices = slot_win_indices[b]
            w_len = len(w_indices)
            pad = w_max - w_len
            hist_taus = [
                gt_tau if idx < slot_st.context_len else rollout_tau
                for idx in w_indices[:-1]
            ]
            if hist_taus:
                tau_hist_1d = torch.tensor(hist_taus, device=self.device, dtype=torch.float32)
                tau_win[b : b + 1, :, pad : w_max - 1] = tau_hist_1d.view(1, 1, -1).expand(
                    1,
                    self.num_views,
                    w_len - 1,
                )
            if w_len > 1 and any(t_val > 0.0 for t_val in hist_taus):
                any_hist_noise = True
                hist_noise = self._rand_normal_gen(
                    slot_st.generator,
                    (1, self.num_views, w_len - 1, self.lat_c, self.lat_h, self.lat_w),
                    work_dtype,
                )
                work_win_latents[b : b + 1, :, pad : w_max - 1] = self.model.add_noise(
                    clean_win_latents[b : b + 1, :, pad : w_max - 1],
                    tau_win[b : b + 1, :, pad : w_max - 1],
                    noise=hist_noise,
                )

        can_reuse_clean_kv = (
            self.use_kv_cache
            and self._clean_kv_cache is not None
            and len(self._clean_kv_slot_win_indices) == bsz
            and all_same_len
            and all(
                slot_win_indices[b][:-1] == self._clean_kv_slot_win_indices[b]
                for b in range(bsz)
            )
        )

        z_cur = clean_win_latents[:, :, -1]
        steps = max(1, int(self.num_denoise_steps))
        pred_is_eps = self.model.config.prediction_type == "epsilon"

        with self._autocast_context():
            if self.use_kv_cache:
                cond_ctx = {k: v[:, :, :-1] for k, v in win_cond.items()}
                cond_last = {k: v[:, :, -1:] for k, v in win_cond.items()}
                if can_reuse_clean_kv and not any_hist_noise:
                    assert self._clean_kv_cache is not None
                    denoise_kv_cache = self._clean_kv_cache
                else:
                    denoise_kv_cache, _ = self.cached_wrapper.prefill_kv_cache(
                        work_win_latents[:, :, :-1],
                        tau_win[:, :, :-1],
                        cond_ctx,
                        return_aux=False,
                    )

                tau_last = torch.empty(
                    (bsz, self.num_views, 1),
                    device=self.device,
                    dtype=torch.float32,
                )
                for step_i in range(steps):
                    tau_cur = float(self._taus[step_i].item())
                    tau_next = float(self._taus[step_i + 1].item())
                    tau_last.fill_(tau_cur)
                    out, _ = self.cached_wrapper.step_with_kv_cache(
                        z_cur.unsqueeze(2),
                        tau_last,
                        cond_last,
                        denoise_kv_cache,
                        return_aux=False,
                        append_to_cache=False,
                    )
                    v_pred = out.pred[:, :, 0]
                    if pred_is_eps:
                        denom = max(1.0 - tau_cur, 0.05)
                        v_pred_f = (v_pred.float() - z_cur.float()) / denom
                    else:
                        v_pred_f = v_pred.float()
                    z_cur = (z_cur.float() - (tau_cur - tau_next) * v_pred_f).to(dtype=work_dtype)
            else:
                for step_i in range(steps):
                    tau_cur = float(self._taus[step_i].item())
                    tau_next = float(self._taus[step_i + 1].item())
                    tau_win[:, :, -1] = tau_cur
                    work_win_latents[:, :, -1] = z_cur
                    out = self.cached_wrapper.forward_full(
                        work_win_latents,
                        tau_win,
                        win_cond,
                        return_aux=False,
                    )
                    v_pred = out.pred[:, :, -1]
                    if pred_is_eps:
                        denom = max(1.0 - tau_cur, 0.05)
                        v_pred_f = (v_pred.float() - z_cur.float()) / denom
                    else:
                        v_pred_f = v_pred.float()
                    z_cur = (z_cur.float() - (tau_cur - tau_next) * v_pred_f).to(dtype=work_dtype)

            for b, slot_st in enumerate(self._slots):
                slot_st.latents_seq[:, :, -1] = z_cur[b : b + 1]
            clean_win_latents[:, :, -1] = z_cur

            if self.use_kv_cache and can_reuse_clean_kv:
                assert self._clean_kv_cache is not None
                zero_tau_last = torch.zeros(
                    (bsz, self.num_views, 1),
                    device=self.device,
                    dtype=torch.float32,
                )
                cond_last = {k: v[:, :, -1:] for k, v in win_cond.items()}
                aux_out, updated_clean = self.cached_wrapper.step_with_kv_cache(
                    z_cur.unsqueeze(2),
                    zero_tau_last,
                    cond_last,
                    self._clean_kv_cache,
                    return_aux=True,
                    append_to_cache=True,
                )
                self._clean_kv_cache = updated_clean
                self._clean_kv_slot_win_indices = [list(w) for w in slot_win_indices]
            elif self.use_kv_cache and all_same_len:
                zero_tau = torch.zeros(
                    (bsz, self.num_views, w_max),
                    device=self.device,
                    dtype=torch.float32,
                )
                clean_cache, aux_out_opt = self.cached_wrapper.prefill_kv_cache(
                    clean_win_latents,
                    zero_tau,
                    win_cond,
                    return_aux=True,
                )
                assert aux_out_opt is not None
                aux_out = aux_out_opt
                self._clean_kv_cache = clean_cache
                self._clean_kv_slot_win_indices = [list(w) for w in slot_win_indices]
            else:
                zero_tau = torch.zeros(
                    (bsz, self.num_views, w_max),
                    device=self.device,
                    dtype=torch.float32,
                )
                aux_out = self.cached_wrapper.forward_full(
                    clean_win_latents,
                    zero_tau,
                    win_cond,
                    return_aux=True,
                )
                self._clean_kv_cache = None
                self._clean_kv_slot_win_indices = []

        telemetries = self._extract_batch_last_frame_telemetry(
            aux_out.telemetry_pred,
            self._slots,
            use_slot_fallback=True,
        )
        rgb_list = self._decode_batch_rgb(z_cur)
        all_latents_batch_np = z_cur.detach().float().cpu().numpy()

        results: list[EngineStepResult] = []
        for b, slot_st in enumerate(self._slots):
            telemetry = telemetries[b]
            slot_st.last_telemetry = telemetry
            all_latents_np = all_latents_batch_np[b].copy()
            ego_latent_np = all_latents_np[0].copy()
            ego_rgb, all_rgb = rgb_list[b]
            rms, per_view_rms, is_finite = _compute_latent_rms_and_finiteness(
                ego_latent_np,
                all_latents_np,
                telemetry,
            )
            total_f = slot_total_frames[b]
            w_indices = slot_win_indices[b]
            results.append(
                EngineStepResult(
                    latent=ego_latent_np,
                    all_latents=all_latents_np,
                    rgb=ego_rgb,
                    all_rgb=all_rgb,
                    telemetry=telemetry,
                    latent_rms=rms,
                    is_finite=is_finite,
                    extra={
                        "step": slot_st.step_idx,
                        "window_indices": list(w_indices),
                        "window_len": len(w_indices),
                        "anchor_frames_used": min(
                            self.anchor_frames,
                            slot_st.context_len,
                            self.causal_window - 1,
                        )
                        if total_f > self.causal_window
                        else 0,
                        "ego_slot": int(slot_st.view_player_slots[0]),
                        "view_player_slots": list(slot_st.view_player_slots),
                        "per_view_latent_rms": per_view_rms,
                        **_factdit_player_angles(slot_st),
                    },
                )
            )
        return results

    @torch.no_grad()
    def reset(
        self,
        *,
        seed: int | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> EngineStepResult:
        return self.reset_batch(num_envs=1, seeds=[seed], contexts=[context])[0]

    @torch.no_grad()
    def step(
        self,
        view_actions: Sequence[Mapping[str, Any]] | Mapping[str, Any],
    ) -> EngineStepResult:
        return self.step_batch([view_actions])[0]

    def close(self) -> None:
        self._slots.clear()
        self._clean_kv_cache = None
        self._clean_kv_slot_win_indices.clear()


__all__ = [
    "EngineStepResult",
    "WorldEngine",
    "CausalTemporalKVCache",
    "CachedFactDiTWrapper",
    "MockWorldEngine",
    "FactDiTWorldEngine",
    "build_cs2_view_matrix",
    "build_cs2_projection",
    "extract_pose_from_view_matrix",
    "default_team_mask_is_ct",
    "resolve_context_view_order_and_slots",
    "resolve_player_team_mask",
]
