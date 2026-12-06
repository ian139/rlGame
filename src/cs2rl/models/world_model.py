"""Factorized Space-Time-View Diffusion Forcing World Model (`FactDiT-57M`) and Auxiliary Heads."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from cs2rl.models.action_space import ActionSpace
from cs2rl.train.device import sdpa_dropout

_VIEW_COND_KEYS: tuple[str, ...] = (
    "delta_pitch",
    "delta_yaw",
    "buttons",
    "weapon_select",
    "weapon_class",
    "is_scoped",
    "fx",
    "plucker",
    "valid_frames",
    "camera_valid",
    "view_matrix",
    "projection",
    "depth",
    "enemy_mask",
)

_ROUND_TELEMETRY_KEYS: tuple[str, ...] = (
    "alive",
    "player_positions",
    "player_hp",
    "bomb_planted",
    "bomb_coords",
    "ticks",
)


def select_anchor_view_matrices(
    view_matrix: torch.Tensor,
    valid_frames: torch.Tensor | None = None,
    camera_valid: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select one anchor 4x4 world-to-camera view matrix per batch item.

    Matches `compute_anchor_relative_plucker`: picks the first `(v, t)` in row-major
    order (`v` outer, `t` inner) where `valid_frames[b, v, t] & camera_valid[b, v, t]`
    and `view_matrix[b, v, t]` is finite with `|det| >= 1e-12` and a finite inverse.
    For items without a valid anchor, returns `eye(4)` and `anchor_valid[b] = False`.
    """
    if view_matrix.ndim != 5 or view_matrix.shape[-2:] != (4, 4):
        raise ValueError(
            f"Expected (B, V, T, 4, 4) view_matrix, got shape {tuple(view_matrix.shape)}"
        )
    orig_device = view_matrix.device
    calc_device = torch.device("cpu") if orig_device.type == "mps" else orig_device
    bsz, views, frames = view_matrix.shape[:3]

    vm = view_matrix.detach().to(device=calc_device).to(dtype=torch.float64)
    if valid_frames is None:
        vf = torch.ones((bsz, views, frames), dtype=torch.bool, device=calc_device)
    else:
        vf = valid_frames.detach().to(device=calc_device, dtype=torch.bool)
    if camera_valid is None:
        cv = torch.ones((bsz, views, frames), dtype=torch.bool, device=calc_device)
    else:
        cv = camera_valid.detach().to(device=calc_device, dtype=torch.bool)

    eye4 = torch.eye(4, device=calc_device, dtype=torch.float64)
    finite = torch.isfinite(vm).all(dim=(-2, -1))
    vm_safe = torch.where(finite[..., None, None], vm, eye4)
    det_ok = torch.linalg.det(vm_safe).abs() >= 1e-12
    cand_ok = vf & cv & finite & det_ok

    total_slots = views * frames
    cand_flat = cand_ok.reshape(bsz, total_slots)
    anchor_valid = cand_flat.any(dim=1)
    if total_slots == 0:
        anchor_vm = eye4.unsqueeze(0).expand(bsz, 4, 4).clone()
    else:
        slot_idx = torch.arange(total_slots, device=calc_device, dtype=torch.long).unsqueeze(0)
        masked_idx = torch.where(cand_flat, slot_idx, total_slots)
        first_idx = masked_idx.min(dim=1).values.clamp_max(total_slots - 1)
        batch_idx = torch.arange(bsz, device=calc_device, dtype=torch.long)
        anchor_vm = vm_safe.reshape(bsz, total_slots, 4, 4)[batch_idx, first_idx]
        anchor_vm = torch.where(anchor_valid[:, None, None], anchor_vm, eye4)

    inv_vm, info = torch.linalg.inv_ex(anchor_vm)
    inv_ok = (info == 0) & torch.isfinite(inv_vm).all(dim=(-2, -1))
    anchor_valid = anchor_valid & inv_ok
    anchor_vm = torch.where(anchor_valid[:, None, None], anchor_vm, eye4)

    out_dtype = torch.float32 if orig_device.type == "mps" else torch.float64
    return (
        anchor_vm.to(dtype=out_dtype).to(device=orig_device),
        anchor_valid.to(device=orig_device, dtype=torch.bool),
    )


def _apply_homogeneous_4x4(points: torch.Tensor, mat: torch.Tensor) -> torch.Tensor:
    """Apply `(B, 4, 4)` row-major homogeneous transform to `(B, ..., 3)` column points."""
    if points.shape[-1] != 3:
        raise ValueError(f"Expected last dim 3 for 3D points, got {tuple(points.shape)}")
    if mat.ndim != 3 or mat.shape[-2:] != (4, 4) or mat.shape[0] != points.shape[0]:
        raise ValueError(
            f"Expected (B, 4, 4) transform matching B={points.shape[0]}, got {tuple(mat.shape)}"
        )
    orig_device = points.device
    orig_dtype = points.dtype
    calc_device = torch.device("cpu") if orig_device.type == "mps" else orig_device

    bsz = points.shape[0]
    pts = points.to(device=calc_device).to(dtype=torch.float64).reshape(bsz, -1, 3)
    m = mat.to(device=calc_device).to(dtype=torch.float64)
    ones = torch.ones((bsz, pts.shape[1], 1), device=calc_device, dtype=torch.float64)
    pts_h = torch.cat([pts, ones], dim=-1)
    out_h = torch.matmul(pts_h, m.transpose(-1, -2))
    w = out_h[..., 3:4]
    w = torch.where(w.abs() < 1e-12, torch.ones_like(w), w)
    out = out_h[..., :3] / w
    return out.reshape(points.shape).to(dtype=orig_dtype).to(device=orig_device)


def world_to_anchor_positions(positions: torch.Tensor, anchor_vm: torch.Tensor) -> torch.Tensor:
    """Transform 3D map positions `(B, ..., 3)` into the anchor camera's local frame."""
    return _apply_homogeneous_4x4(positions, anchor_vm)


def anchor_to_world_positions(rel_positions: torch.Tensor, anchor_vm: torch.Tensor) -> torch.Tensor:
    """Invert `world_to_anchor_positions`: map anchor-camera `(B, ..., 3)` back to map coords."""
    if rel_positions.shape[-1] != 3:
        raise ValueError(f"Expected last dim 3 for 3D points, got {tuple(rel_positions.shape)}")
    if (
        anchor_vm.ndim != 3
        or anchor_vm.shape[-2:] != (4, 4)
        or anchor_vm.shape[0] != rel_positions.shape[0]
    ):
        raise ValueError(
            f"Expected (B, 4, 4) anchor_vm matching B={rel_positions.shape[0]}, got {tuple(anchor_vm.shape)}"
        )
    orig_device = rel_positions.device
    orig_dtype = rel_positions.dtype
    calc_device = torch.device("cpu") if orig_device.type == "mps" else orig_device
    m = anchor_vm.detach().to(device=calc_device).to(dtype=torch.float64)
    eye4 = torch.eye(4, device=calc_device, dtype=torch.float64)
    finite = torch.isfinite(m).all(dim=(-2, -1))
    m_safe = torch.where(finite[:, None, None], m, eye4)
    inv_m, info = torch.linalg.inv_ex(m_safe)
    ok = finite & (info == 0) & torch.isfinite(inv_m).all(dim=(-2, -1))
    inv_safe = torch.where(ok[:, None, None], inv_m, eye4)

    bsz = rel_positions.shape[0]
    pts = rel_positions.to(device=calc_device).to(dtype=torch.float64).reshape(bsz, -1, 3)
    ones = torch.ones((bsz, pts.shape[1], 1), device=calc_device, dtype=torch.float64)
    pts_h = torch.cat([pts, ones], dim=-1)
    out_h = torch.matmul(pts_h, inv_safe.transpose(-1, -2))
    w = out_h[..., 3:4]
    w = torch.where(w.abs() < 1e-12, torch.ones_like(w), w)
    out = (out_h[..., :3] / w).reshape(rel_positions.shape)
    ok_b = ok
    while ok_b.ndim < out.ndim:
        ok_b = ok_b.unsqueeze(-1)
    out = torch.where(ok_b, out, torch.full_like(out, float("nan")))
    return out.to(dtype=orig_dtype).to(device=orig_device)


@dataclass(frozen=True)
class FactDiTConfig:
    """Configuration for `FactDiTWorldModel` (`FactDiT-57M`) and auxiliary heads."""

    arch: str = "FactDiT-57M"
    latent_channels: int = 4
    latent_height: int = 18
    latent_width: int = 32
    patch_size: int = 2
    plucker_channels: int = 6
    num_buttons: int = 12
    num_weapons: int = 44
    hidden_dim: int = 384
    depth: int = 12
    num_heads: int = 6
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    pos_scale: float = 1000.0
    hp_scale: float = 100.0

    # Diffusion Forcing settings
    prediction_type: str = "v_prediction"
    noise_schedule: str = "cosine"
    independent_view_noise: bool = True
    context_noise_level: float = 0.0

    # Telemetry head settings
    telemetry_enabled: bool = True
    num_players: int = 10
    pos_dim: int = 3
    telemetry_hidden_dim: int = 384
    telemetry_loss_weight: float = 0.1

    # Recon auxiliary decoder settings
    recon_aux_enabled: bool = False
    depth_loss_weight: float = 0.05
    mask_loss_weight: float = 0.05
    recon_output_height: int = 144
    recon_output_width: int = 256

    # Weapon ID handling (packed shards store class IDs 0..43 by default)
    weapon_ids_are_raw: bool = False

    def __post_init__(self) -> None:
        if self.latent_height % self.patch_size != 0 or self.latent_width % self.patch_size != 0:
            raise ValueError(
                f"Latent shape ({self.latent_height}, {self.latent_width}) must be divisible by "
                f"patch_size={self.patch_size}"
            )
        if self.hidden_dim % self.num_heads != 0:
            raise ValueError(
                f"hidden_dim={self.hidden_dim} must be divisible by num_heads={self.num_heads}"
            )
        head_dim = self.hidden_dim // self.num_heads
        if head_dim < 4 or head_dim % 2 != 0:
            raise ValueError(
                f"head_dim={head_dim} must be an even integer >= 4 for 2D axial RoPE"
            )
        if self.prediction_type not in ("v_prediction", "epsilon"):
            raise ValueError(f"Unsupported prediction_type: {self.prediction_type!r}")
        if self.noise_schedule not in ("cosine", "linear"):
            raise ValueError(f"Unsupported noise_schedule: {self.noise_schedule!r}")

    @property
    def grid_height(self) -> int:
        return self.latent_height // self.patch_size

    @property
    def grid_width(self) -> int:
        return self.latent_width // self.patch_size

    @property
    def num_spatial_tokens(self) -> int:
        return self.grid_height * self.grid_width

    @property
    def head_dim(self) -> int:
        return self.hidden_dim // self.num_heads

    @classmethod
    def from_dict(cls, cfg: dict[str, Any], stage: str | None = None) -> FactDiTConfig:
        """Build `FactDiTConfig` from either a full YAML dict or a bare `model` sub-dict."""
        if "model" in cfg and isinstance(cfg["model"], dict):
            root = cfg
            m = cfg["model"]
        else:
            root = {}
            m = cfg

        df = m.get("diffusion_forcing", {}) if isinstance(m.get("diffusion_forcing"), dict) else {}
        tel = m.get("telemetry_head", {}) if isinstance(m.get("telemetry_head"), dict) else {}
        rec = m.get("recon_aux", {}) if isinstance(m.get("recon_aux"), dict) else {}
        data_cfg = root.get("data", {}) if isinstance(root.get("data"), dict) else {}

        recon_aux_enabled = bool(rec.get("enabled", m.get("recon_aux_enabled", False)))
        if stage is not None and isinstance(root.get("training"), dict):
            stages = root["training"].get("stages", {})
            if isinstance(stages, dict) and isinstance(stages.get(stage), dict):
                stage_cfg = stages[stage]
                if "recon_aux_enabled" in stage_cfg:
                    recon_aux_enabled = bool(stage_cfg["recon_aux_enabled"])

        return cls(
            arch=str(m.get("arch", "FactDiT-57M")),
            latent_channels=int(m.get("latent_channels", 4)),
            latent_height=int(m.get("latent_height", 18)),
            latent_width=int(m.get("latent_width", 32)),
            patch_size=int(m.get("patch_size", 2)),
            plucker_channels=int(m.get("plucker_channels", 6)),
            num_buttons=int(m.get("num_buttons", 12)),
            num_weapons=int(m.get("num_weapons", 44)),
            hidden_dim=int(m.get("hidden_dim", 384)),
            depth=int(m.get("depth", 12)),
            num_heads=int(m.get("num_heads", 6)),
            mlp_ratio=float(m.get("mlp_ratio", 4.0)),
            dropout=float(m.get("dropout", 0.0)),
            pos_scale=float(m.get("pos_scale", 1000.0)),
            hp_scale=float(m.get("hp_scale", 100.0)),
            prediction_type=str(df.get("prediction_type", m.get("prediction_type", "v_prediction"))),
            noise_schedule=str(df.get("noise_schedule", m.get("noise_schedule", "cosine"))),
            independent_view_noise=bool(
                df.get("independent_view_noise", m.get("independent_view_noise", True))
            ),
            context_noise_level=float(
                df.get("context_noise_level", m.get("context_noise_level", 0.0))
            ),
            telemetry_enabled=bool(tel.get("enabled", m.get("telemetry_enabled", True))),
            num_players=int(tel.get("num_players", m.get("num_players", 10))),
            pos_dim=int(tel.get("pos_dim", m.get("pos_dim", 3))),
            telemetry_hidden_dim=int(
                tel.get("hidden_dim", m.get("telemetry_hidden_dim", m.get("hidden_dim", 384)))
            ),
            telemetry_loss_weight=float(
                tel.get("loss_weight", m.get("telemetry_loss_weight", 0.1))
            ),
            recon_aux_enabled=recon_aux_enabled,
            depth_loss_weight=float(rec.get("depth_loss_weight", m.get("depth_loss_weight", 0.05))),
            mask_loss_weight=float(rec.get("mask_loss_weight", m.get("mask_loss_weight", 0.05))),
            recon_output_height=int(
                rec.get("output_height", m.get("recon_output_height", data_cfg.get("height", 144)))
            ),
            recon_output_width=int(
                rec.get("output_width", m.get("recon_output_width", data_cfg.get("width", 256)))
            ),
            weapon_ids_are_raw=bool(m.get("weapon_ids_are_raw", False)),
        )

    @classmethod
    def from_yaml_dict(cls, cfg: dict[str, Any], stage: str | None = None) -> FactDiTConfig:
        """Alias for `from_dict`."""
        return cls.from_dict(cfg, stage=stage)

    @classmethod
    def from_yaml(cls, path: str | Path, stage: str | None = None) -> FactDiTConfig:
        """Load `FactDiTConfig` from a YAML file path."""
        with open(Path(path), encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)
        if not isinstance(cfg, dict):
            raise ValueError(f"Expected mapping in {path}, got {type(cfg).__name__}")
        return cls.from_dict(cfg, stage=stage)


@dataclass(frozen=True)
class WorldModelOutput:
    """Output container for `FactDiTWorldModel.forward`."""

    pred: torch.Tensor
    hidden_pooled: torch.Tensor
    telemetry_pred: dict[str, torch.Tensor]
    depth_pred: torch.Tensor | None = None
    mask_pred: torch.Tensor | None = None


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale) + shift


def _sinusoidal_embedding(x: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
    """Create sinusoidal embeddings for tensor `x` of shape `(...)` -> `(..., dim)`."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(half, device=x.device, dtype=torch.float32)
        / max(half, 1)
    )
    args = x.float().unsqueeze(-1) * freqs
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


def _build_1d_rope(
    seq_len: int,
    dim: int,
    device: torch.device,
    dtype: torch.dtype,
    theta: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return freqs.cos().to(dtype=dtype), freqs.sin().to(dtype=dtype)


def _build_2d_axial_rope(
    height: int,
    width: int,
    head_dim: int,
    device: torch.device,
    dtype: torch.dtype,
    theta: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    dim_y = (half // 2) * 2
    if dim_y < 2:
        dim_y = 2
    dim_x = head_dim - dim_y
    cos_y, sin_y = _build_1d_rope(height, dim_y, device, dtype, theta=theta)
    cos_x, sin_x = _build_1d_rope(width, dim_x, device, dtype, theta=theta)

    cos_2d = torch.cat(
        [
            cos_y[:, None, :].expand(height, width, dim_y // 2),
            cos_x[None, :, :].expand(height, width, dim_x // 2),
        ],
        dim=-1,
    )
    sin_2d = torch.cat(
        [
            sin_y[:, None, :].expand(height, width, dim_y // 2),
            sin_x[None, :, :].expand(height, width, dim_x // 2),
        ],
        dim=-1,
    )
    return cos_2d.reshape(height * width, head_dim // 2), sin_2d.reshape(height * width, head_dim // 2)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary embedding to `x` of shape `(B, H, L, D_head)`."""
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    cos_b = cos.to(device=x.device, dtype=x.dtype).unsqueeze(0).unsqueeze(0)
    sin_b = sin.to(device=x.device, dtype=x.dtype).unsqueeze(0).unsqueeze(0)
    out_even = x_even * cos_b - x_odd * sin_b
    out_odd = x_even * sin_b + x_odd * cos_b
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


class _FactorizedAttention(nn.Module):
    """Multi-head self-attention with QK-RMSNorm, optional RoPE, and `sdpa_dropout`."""

    def __init__(self, dim: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.dropout = float(dropout)

        self.qkv = nn.Linear(self.dim, 3 * self.dim, bias=True)
        self.q_norm = nn.RMSNorm(self.head_dim)
        self.k_norm = nn.RMSNorm(self.head_dim)
        self.proj = nn.Linear(self.dim, self.dim, bias=True)

    def forward(
        self,
        x: torch.Tensor,
        *,
        rope: tuple[torch.Tensor, torch.Tensor] | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b_eff, seq_len, dim = x.shape
        qkv = self.qkv(x).view(b_eff, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        q = self.q_norm(q)
        k = self.k_norm(k)
        if rope is not None:
            cos, sin = rope
            q = _apply_rope(q, cos, sin)
            k = _apply_rope(k, cos, sin)

        dp = sdpa_dropout(q.device, self.dropout if self.training else 0.0)
        max_sdpa_batch = 32768
        if b_eff > max_sdpa_batch:
            chunks = []
            mask_has_batch = attn_mask is not None and attn_mask.ndim >= 3 and attn_mask.shape[0] == b_eff
            for start in range(0, b_eff, max_sdpa_batch):
                end = min(start + max_sdpa_batch, b_eff)
                m_slice = attn_mask[start:end] if mask_has_batch else attn_mask
                chunks.append(
                    F.scaled_dot_product_attention(
                        q[start:end], k[start:end], v[start:end], attn_mask=m_slice, dropout_p=dp
                    )
                )
            out = torch.cat(chunks, dim=0)
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dp)
        out = out.transpose(1, 2).reshape(b_eff, seq_len, dim)
        return self.proj(out)


class FactDiTBlock(nn.Module):
    """Factorized Space -> Causal Time -> Cross-View -> MLP block with 4-sublayer AdaLN-Zero."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm_space = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.spatial_attn = _FactorizedAttention(hidden_dim, num_heads, dropout=dropout)

        self.norm_time = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.temporal_attn = _FactorizedAttention(hidden_dim, num_heads, dropout=dropout)

        self.norm_view = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.view_attn = _FactorizedAttention(hidden_dim, num_heads, dropout=dropout)

        self.norm_mlp = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        mlp_hidden = int(hidden_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_hidden, bias=True),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_hidden, hidden_dim, bias=True),
        )

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, 12 * hidden_dim, bias=True),
        )
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        *,
        spatial_rope: tuple[torch.Tensor, torch.Tensor],
        temporal_rope: tuple[torch.Tensor, torch.Tensor],
        temporal_mask: torch.Tensor,
        view_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        bsz, views, frames, tokens, dim = x.shape
        mod = self.adaLN_modulation(cond).unsqueeze(3)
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

        # 1. Spatial attention over S=H_p*W_p tokens per (b, v, t)
        h_s = _modulate(self.norm_space(x), shift_s, scale_s)
        h_s = self.spatial_attn(
            h_s.reshape(bsz * views * frames, tokens, dim),
            rope=spatial_rope,
        ).view(bsz, views, frames, tokens, dim)
        x = x + gate_s * h_s

        # 2. Causal temporal attention over T frames per (b, v, s)
        h_t = _modulate(self.norm_time(x), shift_t, scale_t)
        h_t = h_t.permute(0, 1, 3, 2, 4).reshape(bsz * views * tokens, frames, dim)
        h_t = self.temporal_attn(h_t, rope=temporal_rope, attn_mask=temporal_mask)
        h_t = h_t.view(bsz, views, tokens, frames, dim).permute(0, 1, 3, 2, 4)
        x = x + gate_t * h_t

        # 3. Cross-view attention over V views per (b, t, s) — no view-slot positional embeddings
        h_v = _modulate(self.norm_view(x), shift_v, scale_v)
        h_v = h_v.permute(0, 2, 3, 1, 4).reshape(bsz * frames * tokens, views, dim)
        h_v = self.view_attn(h_v, rope=None, attn_mask=view_mask)
        h_v = h_v.view(bsz, frames, tokens, views, dim).permute(0, 3, 1, 2, 4)
        x = x + gate_v * h_v

        # 4. Pointwise MLP
        h_m = _modulate(self.norm_mlp(x), shift_m, scale_m)
        x = x + gate_m * self.mlp(h_m)
        return x


class FinalLayer(nn.Module):
    """AdaLN-Zero final projection and unpatchification back to latent grids."""

    def __init__(self, hidden_dim: int, patch_size: int, out_channels: int) -> None:
        super().__init__()
        self.patch_size = int(patch_size)
        self.out_channels = int(out_channels)
        self.norm_final = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * hidden_dim, bias=True),
        )
        self.linear = nn.Linear(hidden_dim, self.patch_size * self.patch_size * self.out_channels)

        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)
        nn.init.normal_(self.linear.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.linear.bias)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        grid_height: int,
        grid_width: int,
    ) -> torch.Tensor:
        bsz, views, frames, _, _ = x.shape
        shift, scale = self.adaLN_modulation(cond).unsqueeze(3).chunk(2, dim=-1)
        h = _modulate(self.norm_final(x), shift, scale)
        h = self.linear(h)
        p = self.patch_size
        c = self.out_channels
        h = h.view(bsz, views, frames, grid_height, grid_width, p, p, c)
        h = h.permute(0, 1, 2, 7, 3, 5, 4, 6).contiguous()
        return h.view(bsz, views, frames, c, grid_height * p, grid_width * p)


class TelemetryHead(nn.Module):
    """Causal per-frame auxiliary telemetry decoder over view-pooled world-model tokens."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 384,
        num_players: int = 10,
        pos_dim: int = 3,
    ) -> None:
        super().__init__()
        self.num_players = int(num_players)
        self.pos_dim = int(pos_dim)
        self.out_dim = (
            self.num_players
            + self.num_players * self.pos_dim
            + self.num_players
            + 1
            + self.pos_dim
        )
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.out_dim),
        )

    @staticmethod
    def pool_hidden(h: torch.Tensor, valid_frames: torch.Tensor) -> torch.Tensor:
        """Mean-pool `(B, V, T, S, D)` over `S` and valid views `V` -> `(B, T, D)`."""
        h_spatial = h.mean(dim=3)
        v_mask = valid_frames.unsqueeze(-1)
        h_masked = torch.where(v_mask, h_spatial, torch.zeros_like(h_spatial))
        denom = v_mask.to(dtype=h_spatial.dtype).sum(dim=1).clamp_min(1.0)
        return h_masked.sum(dim=1) / denom

    def forward(
        self,
        h: torch.Tensor,
        valid_frames: torch.Tensor,
        *,
        enabled: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        hidden_pooled = self.pool_hidden(h, valid_frames)
        if not enabled:
            return hidden_pooled, {}

        bsz, frames, _ = hidden_pooled.shape
        raw = self.net(hidden_pooled)

        n_p = self.num_players
        d_p = self.pos_dim
        i0 = n_p
        i1 = i0 + n_p * d_p
        i2 = i1 + n_p
        i3 = i2 + 1

        return hidden_pooled, {
            "alive_logits": raw[..., :i0],
            "player_positions": raw[..., i0:i1].view(bsz, frames, n_p, d_p),
            "player_hp": raw[..., i1:i2],
            "bomb_planted_logit": raw[..., i2],
            "bomb_coords": raw[..., i3:],
        }


class ReconAuxHead(nn.Module):
    """Lightweight 4x upsampling spatial decoder for `recon` depth and enemy mask."""

    def __init__(self, in_dim: int, out_height: int = 144, out_width: int = 256) -> None:
        super().__init__()
        self.out_height = int(out_height)
        self.out_width = int(out_width)
        c1 = max(16, min(64, in_dim // 4))
        c2 = max(16, c1 // 2)
        c3 = max(16, c2 // 2)

        self.conv1 = nn.Conv2d(in_dim, c1, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(c2, c3, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(c3, c3, kernel_size=3, padding=1)
        self.out_proj = nn.Conv2d(c3, 2, kernel_size=1)

    def forward(
        self,
        h: torch.Tensor,
        grid_height: int,
        grid_width: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, views, frames, _, dim = h.shape
        x = h.reshape(bsz * views * frames, grid_height, grid_width, dim)
        x = x.permute(0, 3, 1, 2).contiguous()

        for conv in (self.conv1, self.conv2, self.conv3, self.conv4):
            x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
            x = F.silu(conv(x))

        logits = self.out_proj(x)
        if logits.shape[-2:] != (self.out_height, self.out_width):
            logits = F.interpolate(
                logits,
                size=(self.out_height, self.out_width),
                mode="bilinear",
                align_corners=False,
            )

        depth_pred = torch.sigmoid(logits[:, 0:1]).view(
            bsz, views, frames, 1, self.out_height, self.out_width
        )
        mask_pred = logits[:, 1].view(bsz, views, frames, self.out_height, self.out_width)
        return depth_pred, mask_pred


class FactDiTWorldModel(nn.Module):
    """Factorized Space-Time-View Diffusion Forcing World Model (`FactDiT-57M`)."""

    def __init__(self, config: FactDiTConfig | None = None) -> None:
        super().__init__()
        self.config = config or FactDiTConfig()
        c = self.config
        d = c.hidden_dim

        self.patch_embed = nn.Conv2d(
            c.latent_channels + c.plucker_channels,
            d,
            kernel_size=c.patch_size,
            stride=c.patch_size,
            bias=True,
        )

        self.noise_freq_dim = min(256, d)
        self.noise_mlp = nn.Sequential(
            nn.Linear(self.noise_freq_dim, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )

        action_in_dim = 5 + c.num_buttons
        self.action_mlp = nn.Sequential(
            nn.Linear(action_in_dim, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.weapon_emb = nn.Embedding(c.num_weapons, d)

        self.blocks = nn.ModuleList(
            [
                FactDiTBlock(
                    hidden_dim=d,
                    num_heads=c.num_heads,
                    mlp_ratio=c.mlp_ratio,
                    dropout=c.dropout,
                )
                for _ in range(c.depth)
            ]
        )
        self.final_layer = FinalLayer(d, c.patch_size, c.latent_channels)
        self.telemetry_head = TelemetryHead(
            in_dim=d,
            hidden_dim=c.telemetry_hidden_dim,
            num_players=c.num_players,
            pos_dim=c.pos_dim,
        )
        self.recon_aux_head: ReconAuxHead | None = (
            ReconAuxHead(
                in_dim=d,
                out_height=c.recon_output_height,
                out_width=c.recon_output_width,
            )
            if c.recon_aux_enabled
            else None
        )

    def count_parameters(self, trainable_only: bool = False) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def _encode_weapon_ids(
        self,
        cond_dict: dict[str, Any],
        shape: tuple[int, int, int],
        device: torch.device,
    ) -> torch.Tensor:
        if "weapon_class" in cond_dict and cond_dict["weapon_class"] is not None:
            w = torch.as_tensor(cond_dict["weapon_class"], device=device, dtype=torch.long)
            if w.ndim == 2:
                w = w.unsqueeze(1)
            if w.shape != shape:
                w = w.expand(shape)
            return w.clamp(0, self.config.num_weapons - 1)

        raw_val = cond_dict.get("weapon_select")
        if raw_val is None:
            return torch.zeros(shape, device=device, dtype=torch.long)

        w = torch.as_tensor(raw_val, device=device, dtype=torch.long)
        if w.ndim == 2:
            w = w.unsqueeze(1)
        if w.shape != shape:
            w = w.expand(shape)
        is_raw = bool(self.config.weapon_ids_are_raw or cond_dict.get("weapon_is_raw", False))
        if not is_raw:
            if bool(((w < 0) | (w >= self.config.num_weapons)).any().item()):
                is_raw = True

        if is_raw:
            encoded_np = ActionSpace.encode_weapon_select(w.detach().cpu().numpy())
            return torch.from_numpy(encoded_np).to(device=device, dtype=torch.long).clamp(
                0, self.config.num_weapons - 1
            )
        return w.clamp(0, self.config.num_weapons - 1)

    def _encode_conditioning(
        self,
        noise_levels: torch.Tensor,
        cond_dict: dict[str, Any],
        bsz: int,
        views: int,
        frames: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode per-view-frame conditioning -> `(cond, plucker_masked, camera_valid, valid_frames)`."""
        shape_bvt = (bsz, views, frames)
        zero_val = torch.zeros((), device=device, dtype=dtype)

        def _get_bvt(
            key: str,
            default_val: float | bool,
            out_dtype: torch.dtype,
        ) -> torch.Tensor:
            val = cond_dict.get(key)
            if val is None:
                return torch.full(shape_bvt, default_val, device=device, dtype=out_dtype)
            t = torch.as_tensor(val, device=device, dtype=out_dtype)
            if t.shape != shape_bvt:
                t = t.expand(shape_bvt)
            return t

        camera_valid = _get_bvt("camera_valid", True, torch.bool)
        valid_frames = _get_bvt("valid_frames", True, torch.bool)
        cam_eff = camera_valid & valid_frames
        cam_valid_f = cam_eff.to(dtype=dtype)

        delta_pitch = torch.where(valid_frames, _get_bvt("delta_pitch", 0.0, dtype), zero_val)
        delta_yaw = torch.where(valid_frames, _get_bvt("delta_yaw", 0.0, dtype), zero_val)
        fx_raw = _get_bvt("fx", 1.0, dtype)
        fx_masked = torch.where(cam_eff, fx_raw, zero_val)
        fx_feat = torch.log1p(fx_masked.clamp_min(0.0))
        is_scoped = torch.where(valid_frames, _get_bvt("is_scoped", False, dtype), zero_val)

        buttons_val = cond_dict.get("buttons")
        target_btn_shape = (bsz, views, frames, self.config.num_buttons)
        if buttons_val is None:
            buttons_f = torch.zeros(target_btn_shape, device=device, dtype=dtype)
        else:
            buttons_f = torch.as_tensor(buttons_val, device=device).to(dtype=dtype)
            if buttons_f.shape != target_btn_shape:
                buttons_f = buttons_f.expand(target_btn_shape)
            buttons_f = torch.where(valid_frames.unsqueeze(-1), buttons_f, zero_val)

        plucker_val = cond_dict.get("plucker")
        target_plucker_shape = (
            bsz,
            views,
            frames,
            self.config.plucker_channels,
            self.config.latent_height,
            self.config.latent_width,
        )
        if plucker_val is None:
            plucker = torch.zeros(target_plucker_shape, device=device, dtype=dtype)
        else:
            plucker = torch.as_tensor(plucker_val, device=device).to(dtype=dtype)
            if plucker.shape != target_plucker_shape:
                plucker = plucker.expand(target_plucker_shape)
            plucker = torch.where(cam_eff[:, :, :, None, None, None], plucker, zero_val)

        tau = noise_levels.to(device=device, dtype=dtype)
        if tau.shape != shape_bvt:
            tau = tau.expand(shape_bvt)
        tau = torch.where(valid_frames, tau, zero_val)
        tau_emb = _sinusoidal_embedding(tau * 1000.0, self.noise_freq_dim).to(dtype=dtype)
        t_cond = self.noise_mlp(tau_emb)

        act_feats = torch.cat(
            [
                (delta_pitch / 30.0).unsqueeze(-1),
                (delta_yaw / 90.0).unsqueeze(-1),
                fx_feat.unsqueeze(-1),
                is_scoped.unsqueeze(-1),
                cam_valid_f.unsqueeze(-1),
                buttons_f,
            ],
            dim=-1,
        )
        act_cond = self.action_mlp(act_feats)

        weapon_ids = self._encode_weapon_ids(cond_dict, shape_bvt, device)
        w_cond = self.weapon_emb(weapon_ids)

        cond = t_cond + act_cond + w_cond
        return cond, plucker, camera_valid, valid_frames

    @staticmethod
    def _build_temporal_mask(
        valid_frames: torch.Tensor,
        tokens: int,
    ) -> torch.Tensor:
        """Strict causal mask `(j <= i) & (key_valid[j] | (j == i))` -> `(B*V*S, 1, T, T)`."""
        bsz, views, frames = valid_frames.shape
        device = valid_frames.device
        causal = torch.tril(torch.ones((frames, frames), dtype=torch.bool, device=device))
        diag = torch.eye(frames, dtype=torch.bool, device=device)
        key_valid = valid_frames.unsqueeze(2) | diag.view(1, 1, frames, frames)
        mask = causal.view(1, 1, frames, frames) & key_valid
        mask = mask.unsqueeze(2).expand(bsz, views, tokens, frames, frames)
        return mask.reshape(bsz * views * tokens, 1, frames, frames)

    @staticmethod
    def _build_view_mask(
        valid_frames: torch.Tensor,
        tokens: int,
    ) -> torch.Tensor | None:
        """Cross-view mask `key_valid[v_k] | (v_k == v_q)` -> `(B*T*S, 1, V, V)`."""
        bsz, views, frames = valid_frames.shape
        if views <= 1:
            return None
        device = valid_frames.device
        diag = torch.eye(views, dtype=torch.bool, device=device).view(1, 1, views, views)
        key_valid = valid_frames.permute(0, 2, 1).unsqueeze(2)
        mask = key_valid | diag
        mask = mask.unsqueeze(2).expand(bsz, frames, tokens, views, views)
        return mask.reshape(bsz * frames * tokens, 1, views, views)

    def forward(
        self,
        latents_noisy: torch.Tensor,
        noise_levels: torch.Tensor,
        cond_dict: dict[str, Any] | None = None,
        return_aux: bool = True,
    ) -> WorldModelOutput:
        cond_dict = cond_dict or {}
        work_dtype = self.patch_embed.weight.dtype
        device = latents_noisy.device
        x_lat = latents_noisy.to(dtype=work_dtype)
        bsz, views, frames, c_lat, h_lat, w_lat = x_lat.shape

        cond, plucker, _, valid_frames = self._encode_conditioning(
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
            c_lat + self.config.plucker_channels,
            h_lat,
            w_lat,
        )
        tokens_grid = self.patch_embed(patch_in)
        _, dim, g_h, g_w = tokens_grid.shape
        num_tokens = g_h * g_w
        x = tokens_grid.flatten(2).transpose(1, 2).view(bsz, views, frames, num_tokens, dim)
        x = x + cond.unsqueeze(3)

        spatial_rope = _build_2d_axial_rope(
            g_h, g_w, self.config.head_dim, device=device, dtype=work_dtype
        )
        temporal_rope = _build_1d_rope(
            frames, self.config.head_dim, device=device, dtype=work_dtype
        )
        temporal_mask = self._build_temporal_mask(valid_frames, num_tokens)
        view_mask = self._build_view_mask(valid_frames, num_tokens)

        for block in self.blocks:
            x = block(
                x,
                cond,
                spatial_rope=spatial_rope,
                temporal_rope=temporal_rope,
                temporal_mask=temporal_mask,
                view_mask=view_mask,
            )

        pred = self.final_layer(x, cond, grid_height=g_h, grid_width=g_w)

        if not return_aux:
            hidden_pooled = torch.zeros(
                (bsz, frames, dim), device=device, dtype=work_dtype
            )
            return WorldModelOutput(
                pred=pred,
                hidden_pooled=hidden_pooled,
                telemetry_pred={},
                depth_pred=None,
                mask_pred=None,
            )

        hidden_pooled, telemetry_pred = self.telemetry_head(
            x, valid_frames, enabled=self.config.telemetry_enabled
        )
        depth_pred: torch.Tensor | None = None
        mask_pred: torch.Tensor | None = None
        if self.config.recon_aux_enabled and self.recon_aux_head is not None:
            depth_pred, mask_pred = self.recon_aux_head(x, grid_height=g_h, grid_width=g_w)

        return WorldModelOutput(
            pred=pred,
            hidden_pooled=hidden_pooled,
            telemetry_pred=telemetry_pred,
            depth_pred=depth_pred,
            mask_pred=mask_pred,
        )

    def sample_noise_levels(
        self,
        batch_size: int,
        num_views: int,
        num_frames: int,
        device: torch.device | str,
        context_frames: int = 0,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample Diffusion Forcing noise levels `tau in [0, 1]` of shape `(B, V, T)`."""
        if self.config.independent_view_noise:
            tau = torch.rand(
                (batch_size, num_views, num_frames),
                device=device,
                generator=generator,
                dtype=torch.float32,
            )
        else:
            tau = torch.rand(
                (batch_size, 1, num_frames),
                device=device,
                generator=generator,
                dtype=torch.float32,
            )
            tau = tau.expand(batch_size, num_views, num_frames).clone()

        if context_frames > 0:
            c_len = min(int(context_frames), int(num_frames))
            tau[:, :, :c_len] = float(self.config.context_noise_level)
        return tau

    @staticmethod
    def add_noise(
        clean_latents: torch.Tensor,
        noise_levels: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Linear flow interpolation `(1 - tau) * clean + tau * eps`."""
        eps = (
            torch.randn_like(clean_latents)
            if noise is None
            else noise.to(device=clean_latents.device, dtype=clean_latents.dtype)
        )
        tau = noise_levels.to(device=clean_latents.device, dtype=clean_latents.dtype)
        while tau.ndim < clean_latents.ndim:
            tau = tau.unsqueeze(-1)
        return (1.0 - tau) * clean_latents + tau * eps

    def decode_telemetry(
        self,
        telemetry_pred: dict[str, torch.Tensor],
        *,
        anchor_view_matrix: torch.Tensor | None = None,
        anchor_valid: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Convert normalized telemetry head predictions to map/HP units and flags.

        The telemetry head predicts `player_positions` and `bomb_coords` in the anchor
        camera's local frame (normalized by `pos_scale`). When `anchor_view_matrix`
        (`(B, 4, 4)` world-to-camera) is provided, positions are converted back to map
        coordinates; items with `anchor_valid == False` are set to `NaN`.
        """
        if not telemetry_pred:
            return {}
        alive_logits = telemetry_pred["alive_logits"]
        alive_probs = torch.sigmoid(alive_logits)
        bomb_logit = telemetry_pred["bomb_planted_logit"]
        bomb_prob = torch.sigmoid(bomb_logit)
        player_positions = telemetry_pred["player_positions"] * self.config.pos_scale
        bomb_coords = telemetry_pred["bomb_coords"] * self.config.pos_scale

        if anchor_view_matrix is not None:
            player_positions = anchor_to_world_positions(player_positions, anchor_view_matrix)
            bomb_coords = anchor_to_world_positions(bomb_coords, anchor_view_matrix)
        if anchor_valid is not None:
            av = anchor_valid.to(device=player_positions.device, dtype=torch.bool)
            player_positions = torch.where(
                av[:, None, None, None],
                player_positions,
                torch.full_like(player_positions, float("nan")),
            )
            bomb_coords = torch.where(
                av[:, None, None],
                bomb_coords,
                torch.full_like(bomb_coords, float("nan")),
            )

        return {
            "alive_logits": alive_logits,
            "alive_probs": alive_probs,
            "alive": alive_probs >= 0.5,
            "player_positions": player_positions,
            "player_hp": (telemetry_pred["player_hp"] * self.config.hp_scale).clamp(
                0.0, self.config.hp_scale
            ),
            "bomb_planted_logit": bomb_logit,
            "bomb_planted_prob": bomb_prob,
            "bomb_planted": bomb_prob >= 0.5,
            "bomb_coords": bomb_coords,
        }

    def compute_loss(
        self,
        batch: dict[str, Any],
        noise_levels: torch.Tensor | None = None,
        noise: torch.Tensor | None = None,
        *,
        eval_telemetry_out: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute masked Diffusion Forcing, telemetry, and optional `recon` auxiliary losses."""
        work_dtype = self.patch_embed.weight.dtype
        clean_latents = batch["latents"].to(dtype=work_dtype)
        bsz, views, frames = clean_latents.shape[:3]
        device = clean_latents.device

        valid_frames = batch.get("valid_frames")
        if valid_frames is None:
            valid_frames = torch.ones((bsz, views, frames), dtype=torch.bool, device=device)
        else:
            valid_frames = valid_frames.to(device=device, dtype=torch.bool)

        vf_6d = valid_frames[:, :, :, None, None, None]
        clean_latents = torch.where(
            vf_6d, clean_latents, torch.zeros((), device=device, dtype=work_dtype)
        )

        if noise_levels is None:
            tau = self.sample_noise_levels(bsz, views, frames, device=device)
        else:
            tau = noise_levels.to(device=device, dtype=torch.float32)
        tau = torch.where(valid_frames, tau, torch.zeros((), device=device, dtype=torch.float32))

        eps = (
            torch.randn_like(clean_latents)
            if noise is None
            else torch.where(
                vf_6d,
                noise.to(device=device, dtype=work_dtype),
                torch.zeros((), device=device, dtype=work_dtype),
            )
        )
        latents_noisy = self.add_noise(clean_latents, tau, noise=eps)
        target = eps - clean_latents if self.config.prediction_type == "v_prediction" else eps

        out = self.forward(latents_noisy, tau, batch, return_aux=True)

        sq_err = (out.pred.float() - target.float()).pow(2).mean(dim=(3, 4, 5))
        vf_denom = valid_frames.float().sum().clamp_min(1.0)
        diffusion_loss = torch.where(valid_frames, sq_err, torch.zeros_like(sq_err)).sum() / vf_denom

        zero = torch.zeros((), device=device, dtype=torch.float32)
        alive_loss = zero
        pos_loss = zero
        hp_loss = zero
        bomb_planted_loss = zero
        bomb_coords_loss = zero
        telemetry_loss = zero
        player_xy_err = zero

        if self.config.telemetry_enabled and out.telemetry_pred and "alive" in batch:
            tel_valid = batch.get("telemetry_valid")
            if tel_valid is None:
                tel_valid_b = torch.ones(bsz, dtype=torch.bool, device=device)
            else:
                tel_valid_b = tel_valid.to(device=device, dtype=torch.bool)

            t_valid = valid_frames.any(dim=1) & tel_valid_b[:, None]

            gt_alive = batch["alive"].to(device=device, dtype=torch.bool) & t_valid.unsqueeze(-1)
            alive_mask = t_valid.unsqueeze(-1).expand_as(gt_alive)
            gt_alive_f = torch.where(alive_mask, gt_alive.float(), zero)
            alive_bce = F.binary_cross_entropy_with_logits(
                out.telemetry_pred["alive_logits"].float(),
                gt_alive_f,
                reduction="none",
            )
            alive_loss = (
                torch.where(alive_mask, alive_bce, torch.zeros_like(alive_bce)).sum()
                / alive_mask.float().sum().clamp_min(1.0)
            )

            hp_mask = t_valid.unsqueeze(-1) & gt_alive
            hp_denom = hp_mask.float().sum().clamp_min(1.0)

            vm_batch = batch.get("view_matrix")
            if vm_batch is not None:
                anchor_vm, anchor_valid = select_anchor_view_matrices(
                    vm_batch.to(device=device),
                    valid_frames=valid_frames,
                    camera_valid=batch.get("camera_valid"),
                )
            else:
                anchor_vm = None
                anchor_valid = torch.zeros(bsz, dtype=torch.bool, device=device)

            gt_pos_raw = batch["player_positions"].to(device=device, dtype=torch.float32)
            gt_pos_finite = torch.isfinite(gt_pos_raw).all(dim=-1)
            pos_mask = hp_mask & anchor_valid[:, None, None] & gt_pos_finite
            pos_denom = pos_mask.float().sum().clamp_min(1.0)
            gt_pos_safe = torch.where(pos_mask.unsqueeze(-1), gt_pos_raw, zero)

            if anchor_vm is not None:
                gt_pos_rel = world_to_anchor_positions(gt_pos_safe, anchor_vm)
                gt_pos_rel = torch.where(pos_mask.unsqueeze(-1), gt_pos_rel, zero)
                pos_err = F.smooth_l1_loss(
                    out.telemetry_pred["player_positions"].float(),
                    gt_pos_rel / self.config.pos_scale,
                    reduction="none",
                ).mean(dim=-1)
                pos_loss = (
                    torch.where(pos_mask, pos_err, torch.zeros_like(pos_err)).sum() / pos_denom
                )

                pred_pos_world = anchor_to_world_positions(
                    out.telemetry_pred["player_positions"].detach().float() * self.config.pos_scale,
                    anchor_vm,
                )
                xy_err = torch.linalg.vector_norm(
                    pred_pos_world[..., :2] - gt_pos_safe[..., :2], dim=-1
                )
                xy_err_safe = torch.where(pos_mask, xy_err, torch.zeros_like(xy_err))
                player_xy_err = xy_err_safe.sum() / pos_denom
                if eval_telemetry_out is not None:
                    eval_telemetry_out["pred_pos_world"] = pred_pos_world.detach()
                    eval_telemetry_out["gt_pos_world"] = gt_pos_safe.detach()
                    eval_telemetry_out["pos_mask"] = pos_mask.detach()

            gt_hp = batch["player_hp"].to(device=device, dtype=torch.float32)
            gt_hp = torch.where(hp_mask, gt_hp, zero)
            hp_err = F.smooth_l1_loss(
                out.telemetry_pred["player_hp"].float(),
                gt_hp / self.config.hp_scale,
                reduction="none",
            )
            hp_loss = torch.where(hp_mask, hp_err, torch.zeros_like(hp_err)).sum() / hp_denom

            gt_bomb = batch["bomb_planted"].to(device=device, dtype=torch.bool) & t_valid
            gt_bomb_f = torch.where(t_valid, gt_bomb.float(), zero)
            bomb_bce = F.binary_cross_entropy_with_logits(
                out.telemetry_pred["bomb_planted_logit"].float(),
                gt_bomb_f,
                reduction="none",
            )
            bomb_planted_loss = (
                torch.where(t_valid, bomb_bce, torch.zeros_like(bomb_bce)).sum()
                / t_valid.float().sum().clamp_min(1.0)
            )

            gt_bc_raw = batch["bomb_coords"].to(device=device, dtype=torch.float32)
            gt_bc_finite = torch.isfinite(gt_bc_raw).all(dim=-1)
            bc_mask = t_valid & gt_bomb & anchor_valid[:, None] & gt_bc_finite
            gt_bc_safe = torch.where(bc_mask.unsqueeze(-1), gt_bc_raw, zero)
            if anchor_vm is not None:
                gt_bc_rel = world_to_anchor_positions(gt_bc_safe, anchor_vm)
                gt_bc_rel = torch.where(bc_mask.unsqueeze(-1), gt_bc_rel, zero)
                bc_err = F.smooth_l1_loss(
                    out.telemetry_pred["bomb_coords"].float(),
                    gt_bc_rel / self.config.pos_scale,
                    reduction="none",
                ).mean(dim=-1)
                bomb_coords_loss = (
                    torch.where(bc_mask, bc_err, torch.zeros_like(bc_err)).sum()
                    / bc_mask.float().sum().clamp_min(1.0)
                )

            telemetry_loss = (
                alive_loss + pos_loss + hp_loss + bomb_planted_loss + bomb_coords_loss
            )

        depth_loss = zero
        if (
            self.config.recon_aux_enabled
            and out.depth_pred is not None
            and "depth" in batch
            and batch["depth"] is not None
        ):
            has_depth = batch.get("has_depth")
            has_depth_b = (
                torch.ones(bsz, dtype=torch.bool, device=device)
                if has_depth is None
                else has_depth.to(device=device, dtype=torch.bool)
            )
            d_mask = valid_frames & has_depth_b[:, None, None]
            if bool(d_mask.any().item()):
                gt_depth = batch["depth"].to(device=device, dtype=torch.float32)
                gt_depth = torch.where(d_mask[:, :, :, None, None, None], gt_depth, zero)
                d_err = F.smooth_l1_loss(
                    out.depth_pred.float(), gt_depth, reduction="none"
                ).mean(dim=(3, 4, 5))
                depth_loss = (
                    torch.where(d_mask, d_err, torch.zeros_like(d_err)).sum()
                    / d_mask.float().sum().clamp_min(1.0)
                )

        mask_loss = zero
        if (
            self.config.recon_aux_enabled
            and out.mask_pred is not None
            and "enemy_mask" in batch
            and batch["enemy_mask"] is not None
        ):
            has_mask = batch.get("has_enemy_mask")
            has_mask_b = (
                torch.ones(bsz, dtype=torch.bool, device=device)
                if has_mask is None
                else has_mask.to(device=device, dtype=torch.bool)
            )
            m_mask = valid_frames & has_mask_b[:, None, None]
            if bool(m_mask.any().item()):
                gt_mask = (
                    batch["enemy_mask"].to(device=device, dtype=torch.float32) > 0.5
                ).float()
                gt_mask = torch.where(m_mask[:, :, :, None, None], gt_mask, zero)
                m_err = F.binary_cross_entropy_with_logits(
                    out.mask_pred.float(), gt_mask, reduction="none"
                ).mean(dim=(3, 4))
                mask_loss = (
                    torch.where(m_mask, m_err, torch.zeros_like(m_err)).sum()
                    / m_mask.float().sum().clamp_min(1.0)
                )

        total_loss = (
            diffusion_loss
            + self.config.telemetry_loss_weight * telemetry_loss
            + self.config.depth_loss_weight * depth_loss
            + self.config.mask_loss_weight * mask_loss
        )

        loss_dict = {
            "total_loss": total_loss.detach(),
            "diffusion_loss": diffusion_loss.detach(),
            "telemetry_loss": telemetry_loss.detach(),
            "depth_loss": depth_loss.detach(),
            "mask_loss": mask_loss.detach(),
            "telemetry_alive_loss": alive_loss.detach(),
            "telemetry_pos_loss": pos_loss.detach(),
            "telemetry_hp_loss": hp_loss.detach(),
            "telemetry_bomb_planted_loss": bomb_planted_loss.detach(),
            "telemetry_bomb_coords_loss": bomb_coords_loss.detach(),
            "telemetry_player_xy_err": player_xy_err.detach(),
        }
        return total_loss, loss_dict

    @staticmethod
    def _infer_cond_length(cond_dict: dict[str, Any]) -> int | None:
        for key in _VIEW_COND_KEYS:
            val = cond_dict.get(key)
            if torch.is_tensor(val) and val.ndim >= 3:
                return int(val.shape[2])
        for key in _ROUND_TELEMETRY_KEYS:
            val = cond_dict.get(key)
            if torch.is_tensor(val) and val.ndim >= 2:
                return int(val.shape[1])
        return None

    @staticmethod
    def _slice_cond_window(
        cond_dict: dict[str, Any],
        t_start: int,
        t_end: int,
    ) -> dict[str, Any]:
        sliced: dict[str, Any] = {}
        for k, v in cond_dict.items():
            if k in _VIEW_COND_KEYS and torch.is_tensor(v) and v.ndim >= 3:
                sliced[k] = v[:, :, t_start:t_end]
            elif k in _ROUND_TELEMETRY_KEYS and torch.is_tensor(v) and v.ndim >= 2:
                sliced[k] = v[:, t_start:t_end]
            else:
                sliced[k] = v
        return sliced

    @torch.no_grad()
    def rollout(
        self,
        context_latents: torch.Tensor,
        cond_dict: dict[str, Any],
        num_steps: int = 16,
        context_frames: int | None = None,
        horizon: int | None = None,
        causal_window: int | None = None,
        generator: torch.Generator | None = None,
        anchor_view_matrix: torch.Tensor | None = None,
        anchor_valid: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Clean-context autoregressive Diffusion Forcing rollout over `horizon` frames."""
        work_dtype = self.patch_embed.weight.dtype
        device = context_latents.device
        bsz, views, t_ctx_avail, c_lat, h_lat, w_lat = context_latents.shape

        t_ctx = t_ctx_avail if context_frames is None else int(context_frames)
        if t_ctx < 0 or t_ctx > t_ctx_avail:
            raise ValueError(
                f"context_frames={t_ctx} out of range for context_latents with T={t_ctx_avail}"
            )

        cond_len = self._infer_cond_length(cond_dict)
        if horizon is None:
            if cond_len is None:
                raise ValueError("Either horizon or timed conditioning tensors must be provided")
            t_total = cond_len
            horizon_steps = t_total - t_ctx
        else:
            horizon_steps = int(horizon)
            t_total = t_ctx + horizon_steps

        if horizon_steps < 0:
            raise ValueError(f"horizon must be >= 0, got {horizon_steps}")
        if cond_len is not None and cond_len < t_total:
            raise ValueError(
                f"Conditioning length {cond_len} is shorter than t_ctx + horizon = {t_total}"
            )

        steps = max(1, int(num_steps))
        s = torch.linspace(0.0, 1.0, steps + 1, device=device, dtype=torch.float32)
        if self.config.noise_schedule == "cosine":
            taus = 0.5 * (1.0 + torch.cos(math.pi * s))
        else:
            taus = 1.0 - s
        if self.config.prediction_type == "epsilon":
            # At tau=1.0, z_1=eps carries no z_0 signal so (eps_pred - z_tau)/(1 - tau) is singular;
            # start slightly below 1.0 so 1 - tau_cur >= 0.05 across all steps.
            tau_max = 1.0 - max(0.05, 0.5 / max(steps, 1))
            taus = taus * tau_max
            taus[0] = tau_max
        else:
            taus[0] = 1.0
        taus[-1] = 0.0

        latents_seq = torch.zeros(
            (bsz, views, t_total, c_lat, h_lat, w_lat),
            device=device,
            dtype=work_dtype,
        )
        if t_ctx > 0:
            latents_seq[:, :, :t_ctx] = context_latents[:, :, :t_ctx].to(dtype=work_dtype)

        ctx_tau = float(self.config.context_noise_level)
        for t_idx in range(t_ctx, t_total):
            latents_seq[:, :, t_idx] = torch.randn(
                (bsz, views, c_lat, h_lat, w_lat),
                device=device,
                dtype=work_dtype,
                generator=generator,
            )
            w_start = 0 if causal_window is None else max(0, (t_idx + 1) - int(causal_window))
            win_len = (t_idx + 1) - w_start
            win_cond = self._slice_cond_window(cond_dict, w_start, t_idx + 1)
            tau_win = torch.full((bsz, views, win_len), ctx_tau, device=device, dtype=torch.float32)

            for step_i in range(steps):
                tau_cur = float(taus[step_i].item())
                tau_next = float(taus[step_i + 1].item())
                tau_win[:, :, -1] = tau_cur
                out = self.forward(
                    latents_seq[:, :, w_start : t_idx + 1],
                    tau_win,
                    win_cond,
                    return_aux=False,
                )
                v_pred = out.pred[:, :, -1]
                if self.config.prediction_type == "epsilon":
                    denom = max(1.0 - tau_cur, 0.05)
                    v_pred = (v_pred - latents_seq[:, :, t_idx]) / denom
                latents_seq[:, :, t_idx] = latents_seq[:, :, t_idx] - (tau_cur - tau_next) * v_pred

        full_cond = self._slice_cond_window(cond_dict, 0, t_total)
        zero_tau = torch.zeros((bsz, views, t_total), device=device, dtype=torch.float32)
        aux_out = self.forward(latents_seq, zero_tau, full_cond, return_aux=True)

        dec_anchor_vm = anchor_view_matrix
        dec_anchor_valid = anchor_valid
        if dec_anchor_vm is None:
            anchor_src = cond_dict if ("plucker" in cond_dict and cond_dict["plucker"] is not None) else full_cond
            if "view_matrix" in anchor_src and anchor_src["view_matrix"] is not None:
                dec_anchor_vm, dec_anchor_valid = select_anchor_view_matrices(
                    anchor_src["view_matrix"].to(device=device),
                    valid_frames=anchor_src.get("valid_frames"),
                    camera_valid=anchor_src.get("camera_valid"),
                )

        return {
            "latents": latents_seq,
            "telemetry": self.decode_telemetry(
                aux_out.telemetry_pred,
                anchor_view_matrix=dec_anchor_vm,
                anchor_valid=dec_anchor_valid,
            ),
            "depth": aux_out.depth_pred,
            "enemy_mask": aux_out.mask_pred,
        }


__all__ = [
    "FactDiTConfig",
    "WorldModelOutput",
    "FactDiTBlock",
    "FinalLayer",
    "TelemetryHead",
    "ReconAuxHead",
    "FactDiTWorldModel",
    "select_anchor_view_matrices",
    "world_to_anchor_positions",
    "anchor_to_world_positions",
]
