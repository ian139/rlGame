"""Visual-only Stage 2 action policy (DINOv2-S / ViT-S + causal Transformer + aux heads)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from cs2rl.models.action_space import ActionSpace, ActionSpaceConfig
from cs2rl.train.device import sdpa_dropout


@dataclass(frozen=True)
class _BackboneSpec:
    timm_name: str
    patch_size: int
    default_height: int
    default_width: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]


_BACKBONE_SPECS: dict[str, _BackboneSpec] = {
    "dinov2_s": _BackboneSpec(
        timm_name="vit_small_patch14_dinov2",
        patch_size=14,
        default_height=252,
        default_width=448,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    ),
    "vit_small_patch14_dinov2": _BackboneSpec(
        timm_name="vit_small_patch14_dinov2",
        patch_size=14,
        default_height=252,
        default_width=448,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    ),
    "vit_s": _BackboneSpec(
        timm_name="vit_small_patch16_224",
        patch_size=16,
        default_height=288,
        default_width=512,
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
    ),
    "vit_small_patch16_224": _BackboneSpec(
        timm_name="vit_small_patch16_224",
        patch_size=16,
        default_height=288,
        default_width=512,
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
    ),
}


def _resolve_backbone_spec(name: str) -> _BackboneSpec:
    key = name.strip().lower().replace("-", "_")
    if key not in _BACKBONE_SPECS:
        supported = ", ".join(sorted(_BACKBONE_SPECS))
        raise ValueError(f"Unknown backbone {name!r}; expected one of: {supported}")
    return _BACKBONE_SPECS[key]


@dataclass(frozen=True)
class VisualActionPolicyConfig:
    """Configuration for the RGB-only causal Transformer policy."""

    backbone: str = "dinov2_s"
    pretrained: bool = False
    img_height: int | None = None
    img_width: int | None = None
    d_model: int = 384
    n_layers: int = 4
    n_heads: int = 6
    mlp_ratio: float = 4.0
    spatial_pool_h: int = 18
    spatial_pool_w: int = 32
    dropout: float = 0.1
    prev_action_dropout: float = 0.0
    disable_prev_action: bool = False
    prev_action_scale: float = 1.0
    use_prev_action_norm: bool = False
    freeze_backbone: bool = False
    unfreeze_backbone_layers: int = 0
    use_aux_heads: bool = True
    use_spatial_aim_readout: bool = True
    spatial_aim_local_radius: int = 0
    use_crosshair_fovea: bool = False
    action_space: ActionSpaceConfig = field(default_factory=ActionSpaceConfig)
    num_vital_targets: int = 9

    def __post_init__(self) -> None:
        spec = _resolve_backbone_spec(self.backbone)
        if self.img_height is None:
            object.__setattr__(self, "img_height", spec.default_height)
        if self.img_width is None:
            object.__setattr__(self, "img_width", spec.default_width)
        if isinstance(self.action_space, dict):
            object.__setattr__(self, "action_space", ActionSpaceConfig(**self.action_space))

        assert self.img_height is not None and self.img_width is not None
        if self.img_height <= 0 or self.img_width <= 0:
            raise ValueError(
                f"img_height and img_width must be positive, got {(self.img_height, self.img_width)}"
            )
        if self.spatial_pool_h <= 0 or self.spatial_pool_w <= 0:
            raise ValueError(
                f"spatial_pool_h and spatial_pool_w must be positive, got {(self.spatial_pool_h, self.spatial_pool_w)}"
            )
        if self.img_height % spec.patch_size != 0 or self.img_width % spec.patch_size != 0:
            raise ValueError(
                f"Image size {(self.img_height, self.img_width)} must be divisible by patch size {spec.patch_size} "
                f"for backbone {self.backbone!r}"
            )
        grid_h = self.img_height // spec.patch_size
        grid_w = self.img_width // spec.patch_size
        if (grid_h, grid_w) != (self.spatial_pool_h, self.spatial_pool_w):
            raise ValueError(
                f"Patch grid {(grid_h, grid_w)} for {(self.img_height, self.img_width)} with patch {spec.patch_size} "
                f"does not match expected spatial grid {(self.spatial_pool_h, self.spatial_pool_w)}"
            )
        if self.d_model <= 0 or self.n_layers <= 0 or self.n_heads <= 0:
            raise ValueError("d_model, n_layers, and n_heads must be positive")
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        head_dim = self.d_model // self.n_heads
        if head_dim < 4 or head_dim % 2 != 0:
            raise ValueError(f"head_dim ({head_dim}) must be even and >= 4 for 1D RoPE")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")
        if not (0.0 <= self.prev_action_dropout <= 1.0):
            raise ValueError(
                f"prev_action_dropout must be in [0, 1], got {self.prev_action_dropout}"
            )
        if not math.isfinite(self.prev_action_scale) or self.prev_action_scale < 0.0:
            raise ValueError(
                f"prev_action_scale must be finite and >= 0.0, got {self.prev_action_scale}"
            )
        if self.mlp_ratio <= 0.0:
            raise ValueError(f"mlp_ratio must be positive, got {self.mlp_ratio}")
        if int(self.spatial_aim_local_radius) < 0:
            raise ValueError(
                f"spatial_aim_local_radius must be >= 0, got {self.spatial_aim_local_radius}"
            )
        if int(self.unfreeze_backbone_layers) < 0:
            raise ValueError(
                f"unfreeze_backbone_layers must be >= 0, got {self.unfreeze_backbone_layers}"
            )
        if self.num_vital_targets <= 0:
            raise ValueError(f"num_vital_targets must be positive, got {self.num_vital_targets}")


def _build_1d_rope(
    seq_len: int,
    head_dim: int,
    device: torch.device,
    dtype: torch.dtype,
    theta: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    )
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return freqs.cos().to(dtype=dtype), freqs.sin().to(dtype=dtype)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply 1D rotary embeddings to `x` of shape `(B, H, T, D_head)`."""
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    cos_b = cos.to(device=x.device, dtype=x.dtype).unsqueeze(0).unsqueeze(0)
    sin_b = sin.to(device=x.device, dtype=x.dtype).unsqueeze(0).unsqueeze(0)
    out_even = x_even * cos_b - x_odd * sin_b
    out_odd = x_even * sin_b + x_odd * cos_b
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


class _SpatialResidualBlock(nn.Module):
    """Residual 3x3 spatial refinement block over the (18, 32) patch map."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        num_groups = math.gcd(d_model, 8)
        self.net = nn.Sequential(
            nn.Conv2d(d_model, d_model, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups, d_model),
            nn.GELU(),
            nn.Conv2d(d_model, d_model, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class _SpatialAttentionPool(nn.Module):
    """Multi-head learned-query attention pooling over dense spatial tokens."""

    def __init__(
        self, d_model: int, n_heads: int, num_queries: int = 4, dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.num_queries = num_queries
        self.dropout = float(dropout)

        self.queries = nn.Parameter(torch.randn(1, num_queries, d_model) * 0.02)
        self.norm_kv = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, spatial_tokens: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = spatial_tokens.shape
        kv = self.norm_kv(spatial_tokens)
        q = self.q_proj(self.queries).expand(bsz, -1, -1)
        k = self.k_proj(kv)
        v = self.v_proj(kv)

        q = q.view(bsz, self.num_queries, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        p_drop = sdpa_dropout(spatial_tokens.device, self.dropout) if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=p_drop)
        out = out.transpose(1, 2).contiguous().view(bsz, self.num_queries, self.d_model)
        return self.out_proj(out).mean(dim=1)


class _CausalTemporalBlock(nn.Module):
    """Pre-LN causal Transformer block with QK-RMSNorm, 1D RoPE, and MPS-safe SDPA."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = float(dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.q_norm = nn.RMSNorm(self.head_dim)
        self.k_norm = nn.RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(d_model, d_model)
        self.resid_drop = nn.Dropout(self.dropout) if self.dropout > 0.0 else nn.Identity()

        hidden_dim = max(d_model, int(round(d_model * mlp_ratio)))
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout) if self.dropout > 0.0 else nn.Identity(),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(self.dropout) if self.dropout > 0.0 else nn.Identity(),
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        causal_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        h = self.norm1(x)
        qkv = self.qkv_proj(h).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        # Cast the norm weights to the activation dtype: under bf16 autocast a float32 weight
        # makes `rms_norm` fall back to a slow unfused kernel on every layer.
        q = F.rms_norm(
            q, (self.head_dim,), self.q_norm.weight.to(dtype=q.dtype), self.q_norm.eps
        ).transpose(1, 2)
        k = F.rms_norm(
            k, (self.head_dim,), self.k_norm.weight.to(dtype=k.dtype), self.k_norm.eps
        ).transpose(1, 2)
        v = v.transpose(1, 2)

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        p_drop = sdpa_dropout(x.device, self.dropout) if self.training else 0.0
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=causal_mask, dropout_p=p_drop)
        attn = attn.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        x = x + self.resid_drop(self.out_proj(attn))
        x = x + self.mlp(self.norm2(x))
        return x


class VisualActionPolicy(nn.Module):
    """Visual-only causal Transformer policy over 16 Hz RGB streams and previous actions."""

    def __init__(self, cfg: VisualActionPolicyConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or VisualActionPolicyConfig()
        spec = _resolve_backbone_spec(self.cfg.backbone)

        self.backbone = timm.create_model(
            spec.timm_name,
            pretrained=self.cfg.pretrained,
            num_classes=0,
            img_size=(self.cfg.img_height, self.cfg.img_width),
            attn_drop_rate=0.0,
        )
        self.num_prefix_tokens = int(getattr(self.backbone, "num_prefix_tokens", 1))
        backbone_dim = int(
            getattr(self.backbone, "num_features", getattr(self.backbone, "embed_dim", 384))
        )
        self.backbone_dim = backbone_dim

        patch_embed = getattr(self.backbone, "patch_embed", None)
        if patch_embed is not None and hasattr(patch_embed, "grid_size"):
            grid_size = tuple(int(v) for v in patch_embed.grid_size)
            if grid_size != (self.cfg.spatial_pool_h, self.cfg.spatial_pool_w):
                raise ValueError(
                    f"Backbone {spec.timm_name!r} produced grid_size={grid_size}, "
                    f"expected {(self.cfg.spatial_pool_h, self.cfg.spatial_pool_w)}"
                )

        default_cfg = getattr(self.backbone, "default_cfg", {}) or {}
        mean = default_cfg.get("mean", spec.mean)
        std = default_cfg.get("std", spec.std)
        self.register_buffer(
            "rgb_mean",
            torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "rgb_std",
            torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1),
        )

        # Register mu-law edges so prev_action encoding can quantize continuous deltas when bins are omitted.
        action_helper = ActionSpace(self.cfg.action_space)
        self.register_buffer(
            "pitch_edges",
            torch.tensor(action_helper.pitch_edges, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "yaw_edges",
            torch.tensor(action_helper.yaw_edges, dtype=torch.float32),
            persistent=False,
        )

        self._apply_backbone_freeze_state()

        d_model = self.cfg.d_model
        gh_buf = self.cfg.spatial_pool_h
        gw_buf = self.cfg.spatial_pool_w
        n_tokens = gh_buf * gw_buf
        grid_x = ((torch.arange(gw_buf, dtype=torch.float32) + 0.5) / float(gw_buf) - 0.5) * 2.0
        grid_y = ((torch.arange(gh_buf, dtype=torch.float32) + 0.5) / float(gh_buf) - 0.5) * 2.0
        yy, xx = torch.meshgrid(grid_y, grid_x, indexing="ij")
        self.register_buffer("spatial_grid_dx", xx.reshape(1, n_tokens), persistent=False)
        self.register_buffer("spatial_grid_dy", yy.reshape(1, n_tokens), persistent=False)

        # Dense spatial token projection + 2D positional embedding + residual 3x3 conv.
        self.spatial_proj = nn.Sequential(
            nn.Linear(backbone_dim, d_model),
            nn.LayerNorm(d_model),
        )
        self.spatial_pos_embed = nn.Parameter(torch.randn(1, n_tokens, d_model) * 0.02)
        self.spatial_conv = _SpatialResidualBlock(d_model)

        # Multi-scale frame pooling: global mean + center 2x2 crosshair + learned attention queries.
        self.spatial_attn_pool = _SpatialAttentionPool(
            d_model=d_model,
            n_heads=self.cfg.n_heads,
            num_queries=4,
            dropout=self.cfg.dropout,
        )
        self.frame_pool_proj = nn.Sequential(
            nn.Linear(3 * d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.crosshair_fovea_proj: nn.Sequential | None = None
        if self.cfg.use_crosshair_fovea:
            fovea_h = min(4, gh_buf)
            fovea_w = min(6, gw_buf)
            fovea_ch = max(32, d_model // 4)
            fovea_out = nn.Linear(fovea_h * fovea_w * fovea_ch, d_model)
            nn.init.zeros_(fovea_out.weight)
            nn.init.zeros_(fovea_out.bias)
            self.crosshair_fovea_proj = nn.Sequential(
                nn.Conv2d(d_model, fovea_ch, kernel_size=1),
                nn.GELU(),
                nn.Flatten(1),
                fovea_out,
            )

        # Previous action conditioning with learned null token for t=0 / invalid / dropped steps.
        as_cfg = self.cfg.action_space
        self.prev_action_mlp = nn.Sequential(
            nn.Linear(2 + as_cfg.num_buttons, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.prev_pitch_emb = nn.Embedding(as_cfg.pitch_bins, d_model)
        self.prev_yaw_emb = nn.Embedding(as_cfg.yaw_bins, d_model)
        self.prev_weapon_emb = nn.Embedding(as_cfg.num_weapon_classes, d_model)
        self.null_prev_action_emb = nn.Parameter(torch.randn(d_model) * 0.02)
        self.prev_action_norm: nn.LayerNorm | None = (
            nn.LayerNorm(d_model) if self.cfg.use_prev_action_norm else None
        )

        self.fuse_proj = nn.Linear(2 * d_model, d_model)
        self.fuse_norm = nn.LayerNorm(d_model)

        # Causal temporal Transformer with 1D RoPE.
        self.temporal_blocks = nn.ModuleList(
            [
                _CausalTemporalBlock(
                    d_model=d_model,
                    n_heads=self.cfg.n_heads,
                    mlp_ratio=self.cfg.mlp_ratio,
                    dropout=self.cfg.dropout,
                )
                for _ in range(self.cfg.n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)

        # Factorized 16 Hz action heads.
        self.pitch_head = nn.Linear(d_model, as_cfg.pitch_bins)
        self.yaw_head = nn.Linear(d_model, as_cfg.yaw_bins)
        self.button_head = nn.Linear(d_model, as_cfg.num_buttons)
        self.weapon_head = nn.Linear(d_model, as_cfg.num_weapon_classes)

        # Training-only auxiliary heads (stored in module so checkpoints preserve them).
        if self.cfg.use_aux_heads:
            aux_hidden = max(64, d_model // 2)
            self.aux_heatmap_head = nn.Sequential(
                nn.Conv2d(d_model, aux_hidden, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(aux_hidden, 1, kernel_size=1),
            )
            if self.cfg.use_spatial_aim_readout:
                self.spatial_aim_proj = nn.Linear(d_model + 3, d_model)
                nn.init.zeros_(self.spatial_aim_proj.weight)
                nn.init.zeros_(self.spatial_aim_proj.bias)
            self.aux_enemy_los_head = nn.Sequential(
                nn.Linear(d_model, aux_hidden),
                nn.GELU(),
                nn.Linear(aux_hidden, 1),
            )
            self.aux_crosshair_enemy_head = nn.Sequential(
                nn.Linear(d_model, aux_hidden),
                nn.GELU(),
                nn.Linear(aux_hidden, 1),
            )
            self.aux_vital_head = nn.Sequential(
                nn.Linear(d_model, aux_hidden),
                nn.GELU(),
                nn.Linear(aux_hidden, self.cfg.num_vital_targets),
            )
            self.aux_weapon_head = nn.Sequential(
                nn.Linear(d_model, aux_hidden),
                nn.GELU(),
                nn.Linear(aux_hidden, as_cfg.num_weapon_classes),
            )

    def _apply_backbone_freeze_state(self) -> None:
        if not self.cfg.freeze_backbone:
            return
        for param in self.backbone.parameters():
            param.requires_grad_(False)
        k = int(self.cfg.unfreeze_backbone_layers)
        if k > 0:
            blocks = getattr(self.backbone, "blocks", None)
            if blocks is not None and len(blocks) > 0:
                for blk in list(blocks)[-k:]:
                    for param in blk.parameters():
                        param.requires_grad_(True)
            norm = getattr(self.backbone, "norm", None)
            if norm is not None:
                for param in norm.parameters():
                    param.requires_grad_(True)
        self.backbone.eval()

    def train(self, mode: bool = True) -> VisualActionPolicy:
        super().train(mode)
        if self.cfg.freeze_backbone:
            self.backbone.eval()
        return self

    def _encode_prev_action(
        self,
        prev_action: dict[str, torch.Tensor] | None,
        leading_shape: tuple[int, ...],
        b_eff: int,
        seq_len: int,
        device: torch.device,
    ) -> torch.Tensor:
        d_model = self.cfg.d_model
        null_emb = self.null_prev_action_emb.view(1, 1, d_model).expand(b_eff, seq_len, d_model)
        if self.cfg.disable_prev_action or prev_action is None:
            out = null_emb
            if self.prev_action_norm is not None:
                out = self.prev_action_norm(out)
            if self.cfg.prev_action_scale != 1.0:
                out = out * float(self.cfg.prev_action_scale)
            return out

        as_cfg = self.cfg.action_space

        def _align_scalar(key: str, *, default: float | int, dtype: torch.dtype) -> torch.Tensor:
            if key not in prev_action or prev_action[key] is None:
                return torch.full((b_eff, seq_len), default, device=device, dtype=dtype)
            t = prev_action[key]
            if tuple(t.shape) != leading_shape:
                raise ValueError(
                    f"prev_action[{key!r}] expected shape {leading_shape}, got {tuple(t.shape)}"
                )
            return t.to(device=device, dtype=dtype).reshape(b_eff, seq_len)

        if "valid" in prev_action and prev_action["valid"] is not None:
            valid = prev_action["valid"]
            if tuple(valid.shape) != leading_shape:
                raise ValueError(
                    f"prev_action['valid'] expected shape {leading_shape}, got {tuple(valid.shape)}"
                )
            prev_valid = valid.to(device=device, dtype=torch.bool).reshape(b_eff, seq_len)
        else:
            prev_valid = torch.ones((b_eff, seq_len), device=device, dtype=torch.bool)

        if self.training and self.cfg.prev_action_dropout > 0.0:
            keep = torch.rand((b_eff, seq_len), device=device) >= self.cfg.prev_action_dropout
            prev_valid = prev_valid & keep

        dp = _align_scalar("delta_pitch", default=0.0, dtype=torch.float32)
        dy = _align_scalar("delta_yaw", default=0.0, dtype=torch.float32)
        dp = torch.where(
            prev_valid, torch.nan_to_num(dp, nan=0.0, posinf=0.0, neginf=0.0), torch.zeros_like(dp)
        )
        dy = torch.where(
            prev_valid, torch.nan_to_num(dy, nan=0.0, posinf=0.0, neginf=0.0), torch.zeros_like(dy)
        )

        if "buttons" in prev_action and prev_action["buttons"] is not None:
            btns = prev_action["buttons"]
            expected_btn_shape = (*leading_shape, as_cfg.num_buttons)
            if tuple(btns.shape) != expected_btn_shape:
                raise ValueError(
                    f"prev_action['buttons'] expected shape {expected_btn_shape}, got {tuple(btns.shape)}"
                )
            btns_f = btns.to(device=device, dtype=torch.float32).reshape(
                b_eff, seq_len, as_cfg.num_buttons
            )
            btns_f = torch.where(
                prev_valid.unsqueeze(-1),
                torch.nan_to_num(btns_f, nan=0.0, posinf=0.0, neginf=0.0),
                torch.zeros_like(btns_f),
            )
        else:
            btns_f = torch.zeros(
                (b_eff, seq_len, as_cfg.num_buttons), device=device, dtype=torch.float32
            )

        wpn = _align_scalar("weapon_class", default=0, dtype=torch.long)
        wpn = torch.where(
            prev_valid, wpn.clamp(0, as_cfg.num_weapon_classes - 1), torch.zeros_like(wpn)
        )

        if "pitch_bin" in prev_action and prev_action["pitch_bin"] is not None:
            pbin = _align_scalar("pitch_bin", default=0, dtype=torch.long)
        else:
            pbin = torch.searchsorted(
                self.pitch_edges,
                dp.clamp(-as_cfg.max_pitch_deg, as_cfg.max_pitch_deg),
            )
        pbin = torch.where(prev_valid, pbin.clamp(0, as_cfg.pitch_bins - 1), torch.zeros_like(pbin))

        if "yaw_bin" in prev_action and prev_action["yaw_bin"] is not None:
            ybin = _align_scalar("yaw_bin", default=0, dtype=torch.long)
        else:
            ybin = torch.searchsorted(
                self.yaw_edges,
                dy.clamp(-as_cfg.max_yaw_deg, as_cfg.max_yaw_deg),
            )
        ybin = torch.where(prev_valid, ybin.clamp(0, as_cfg.yaw_bins - 1), torch.zeros_like(ybin))

        cont = torch.cat(
            [
                (dp / max(as_cfg.max_pitch_deg, 1e-6)).unsqueeze(-1),
                (dy / max(as_cfg.max_yaw_deg, 1e-6)).unsqueeze(-1),
                btns_f,
            ],
            dim=-1,
        )
        encoded = (
            self.prev_action_mlp(cont)
            + self.prev_pitch_emb(pbin)
            + self.prev_yaw_emb(ybin)
            + self.prev_weapon_emb(wpn)
        )
        out = torch.where(prev_valid.unsqueeze(-1), encoded, null_emb)
        if self.prev_action_norm is not None:
            out = self.prev_action_norm(out)
        if self.cfg.prev_action_scale != 1.0:
            out = out * float(self.cfg.prev_action_scale)
        return out

    def forward(
        self,
        rgb: torch.Tensor,
        prev_action: dict[str, torch.Tensor] | None = None,
        *,
        valid_frames: torch.Tensor | None = None,
        return_aux: bool = False,
        return_hidden: bool = False,
        attn_window: int | None = None,
    ) -> dict[str, torch.Tensor]:
        if rgb.ndim == 5:
            bsz, seq_len, channels, height, width = rgb.shape
            leading_shape: tuple[int, ...] = (bsz, seq_len)
            b_eff = bsz
        elif rgb.ndim == 6:
            bsz, views, seq_len, channels, height, width = rgb.shape
            leading_shape = (bsz, views, seq_len)
            b_eff = bsz * views
        else:
            raise ValueError(
                f"Expected rgb shape (B, T, 3, H, W) or (B, V, T, 3, H, W), got {tuple(rgb.shape)}"
            )

        if seq_len <= 0:
            raise ValueError(f"Expected positive sequence length T, got {seq_len}")
        if channels != 3 or (height, width) != (self.cfg.img_height, self.cfg.img_width):
            raise ValueError(
                f"Expected rgb spatial/channel dims (3, {self.cfg.img_height}, {self.cfg.img_width}), "
                f"got {(channels, height, width)}"
            )

        frame_visual, spatial_map, hm_logits = self._encode_frames_with_hm(
            rgb.reshape(b_eff * seq_len, channels, height, width)
        )
        return self.forward_from_frame_features(
            frame_visual.reshape(*leading_shape, self.cfg.d_model),
            prev_action=prev_action,
            valid_frames=valid_frames,
            return_aux=return_aux,
            return_hidden=return_hidden,
            attn_window=attn_window,
            spatial_map=spatial_map,
            heatmap_logits=hm_logits,
        )

    def extract_backbone_tokens(self, rgb: torch.Tensor) -> torch.Tensor:
        """Run only the vision backbone on `(N, 3, H, W)` RGB and return `(N, gh*gw, backbone_dim)`."""
        if not rgb.is_floating_point():
            x_rgb = rgb.to(dtype=torch.float32) / 255.0
        else:
            # Avoid float64 everywhere (including MPS) while preserving float32 inputs.
            x_rgb = rgb.to(dtype=torch.float32)
        rgb_norm = (x_rgb - self.rgb_mean) / self.rgb_std

        unfreeze_k = int(self.cfg.unfreeze_backbone_layers)
        blocks = getattr(self.backbone, "blocks", None)
        if (
            self.cfg.freeze_backbone
            and unfreeze_k > 0
            and blocks is not None
            and 0 < unfreeze_k < len(blocks)
            and hasattr(self.backbone, "patch_embed")
            and hasattr(self.backbone, "_pos_embed")
            and hasattr(self.backbone, "norm")
        ):
            with torch.no_grad():
                x = self.backbone.patch_embed(rgb_norm)
                x = self.backbone._pos_embed(x)
                if hasattr(self.backbone, "patch_drop"):
                    x = self.backbone.patch_drop(x)
                if hasattr(self.backbone, "norm_pre"):
                    x = self.backbone.norm_pre(x)
                for blk in blocks[:-unfreeze_k]:
                    x = blk(x)
            with torch.set_grad_enabled(torch.is_grad_enabled()):
                for blk in blocks[-unfreeze_k:]:
                    x = blk(x)
                feats = self.backbone.norm(x)
        else:
            allow_bb_grad = (not self.cfg.freeze_backbone) or (unfreeze_k > 0)
            with torch.set_grad_enabled(allow_bb_grad and torch.is_grad_enabled()):
                feats = self.backbone.forward_features(rgb_norm)
        spatial_tokens = feats[:, self.num_prefix_tokens :, :]
        gh = self.cfg.spatial_pool_h
        gw = self.cfg.spatial_pool_w
        if spatial_tokens.shape[1] != gh * gw:
            raise RuntimeError(
                f"Expected {gh * gw} spatial tokens after stripping {self.num_prefix_tokens} prefix tokens, "
                f"got {spatial_tokens.shape[1]}"
            )
        return spatial_tokens

    def _compute_spatial_aim_residual(
        self, spatial_map: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute differentiable 2D soft-argmax aim readout residual and heatmap logits."""
        n_frames, _, gh, gw = spatial_map.shape
        hm_logits = self.aux_heatmap_head(spatial_map).squeeze(1)
        hm_flat = hm_logits.float().reshape(n_frames, -1)
        radius = int(self.cfg.spatial_aim_local_radius)
        if radius > 0:
            peak_idx = hm_flat.argmax(dim=-1)
            peak_y = (peak_idx // gw).view(n_frames, 1, 1)
            peak_x = (peak_idx % gw).view(n_frames, 1, 1)
            yy = torch.arange(gh, device=spatial_map.device).view(1, gh, 1)
            xx = torch.arange(gw, device=spatial_map.device).view(1, 1, gw)
            local_mask = ((yy - peak_y).abs() <= radius) & ((xx - peak_x).abs() <= radius)
            hm_for_softmax = hm_flat.masked_fill(~local_mask.reshape(n_frames, -1), -1.0e9)
        else:
            hm_for_softmax = hm_flat
        probs = F.softmax(hm_for_softmax, dim=-1)
        dx = (probs * self.spatial_grid_dx.float()).sum(dim=-1, keepdim=True)
        dy = (probs * self.spatial_grid_dy.float()).sum(dim=-1, keepdim=True)
        peak_conf = hm_flat.amax(dim=-1, keepdim=True).sigmoid()
        spatial_flat = spatial_map.flatten(2).transpose(1, 2)
        soft_feat = torch.bmm(probs.to(dtype=spatial_map.dtype).unsqueeze(1), spatial_flat).squeeze(1)
        aim_vec = torch.cat(
            [
                soft_feat,
                dx.to(dtype=spatial_map.dtype),
                dy.to(dtype=spatial_map.dtype),
                peak_conf.to(dtype=spatial_map.dtype),
            ],
            dim=-1,
        )
        return self.spatial_aim_proj(aim_vec), hm_logits

    def _encode_from_backbone_tokens_with_hm(
        self, spatial_tokens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Run trainable spatial adapter + pooling + optional spatial aim readout."""
        n_frames = spatial_tokens.shape[0]
        gh = self.cfg.spatial_pool_h
        gw = self.cfg.spatial_pool_w

        spatial_proj = self.spatial_proj(spatial_tokens) + self.spatial_pos_embed
        spatial_2d = spatial_proj.transpose(1, 2).reshape(n_frames, self.cfg.d_model, gh, gw)
        spatial_map = self.spatial_conv(spatial_2d)

        # Pool dense spatial map: global mean + center 2x2 crosshair + learned attention queries.
        mean_pool = spatial_map.mean(dim=(-2, -1))
        cy = gh // 2
        cx = gw // 2
        sl_y = slice(max(0, cy - 1), min(gh, cy + 1))
        sl_x = slice(max(0, cx - 1), min(gw, cx + 1))
        crosshair_pool = spatial_map[:, :, sl_y, sl_x].mean(dim=(-2, -1))
        attn_pool = self.spatial_attn_pool(spatial_map.flatten(2).transpose(1, 2))
        frame_visual = self.frame_pool_proj(
            torch.cat([mean_pool, crosshair_pool, attn_pool], dim=-1)
        )
        if self.crosshair_fovea_proj is not None:
            fh = min(4, gh)
            fw = min(6, gw)
            fy0 = max(0, cy - fh // 2)
            fx0 = max(0, cx - fw // 2)
            fovea_crop = spatial_map[:, :, fy0 : fy0 + fh, fx0 : fx0 + fw]
            frame_visual = frame_visual + self.crosshair_fovea_proj(fovea_crop)
        hm_logits: torch.Tensor | None = None
        if self.cfg.use_aux_heads and self.cfg.use_spatial_aim_readout:
            aim_res, hm_logits = self._compute_spatial_aim_residual(spatial_map)
            frame_visual = frame_visual + aim_res
        return frame_visual, spatial_map, hm_logits

    def encode_from_backbone_tokens(
        self, spatial_tokens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run trainable spatial adapter + pooling over `(N, gh*gw, backbone_dim)` backbone tokens."""
        frame_visual, spatial_map, _ = self._encode_from_backbone_tokens_with_hm(spatial_tokens)
        return frame_visual, spatial_map

    def _encode_frames_with_hm(
        self, rgb: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        spatial_tokens = self.extract_backbone_tokens(rgb)
        return self._encode_from_backbone_tokens_with_hm(spatial_tokens)

    def encode_frames(self, rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-frame visual encoding of `(N, 3, H, W)` RGB (uint8, or float in [0, 1]).

        Returns `frame_visual (N, d_model)` and `spatial_map (N, d_model, gh, gw)`. Frames are encoded
        independently, so a stream can be encoded once and its features reused by overlapping
        temporal windows (`forward_from_frame_features`).
        """
        spatial_tokens = self.extract_backbone_tokens(rgb)
        return self.encode_from_backbone_tokens(spatial_tokens)

    def forward_from_backbone_tokens(
        self,
        backbone_tokens: torch.Tensor,
        prev_action: dict[str, torch.Tensor] | None = None,
        *,
        valid_frames: torch.Tensor | None = None,
        return_aux: bool = False,
        return_hidden: bool = False,
        attn_window: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """Action logits from cached `(B, T, gh*gw, backbone_dim)` or `(B, V, T, gh*gw, backbone_dim)` tokens."""
        if backbone_tokens.ndim == 4:
            bsz, seq_len, n_tok, d_in = backbone_tokens.shape
            leading_shape: tuple[int, ...] = (bsz, seq_len)
            b_eff = bsz
        elif backbone_tokens.ndim == 5:
            bsz, views, seq_len, n_tok, d_in = backbone_tokens.shape
            leading_shape = (bsz, views, seq_len)
            b_eff = bsz * views
        else:
            raise ValueError(
                f"Expected backbone_tokens shape (B, T, P, D) or (B, V, T, P, D), got {tuple(backbone_tokens.shape)}"
            )
        frame_visual, spatial_map, hm_logits = self._encode_from_backbone_tokens_with_hm(
            backbone_tokens.reshape(b_eff * seq_len, n_tok, d_in)
        )
        return self.forward_from_frame_features(
            frame_visual.reshape(*leading_shape, self.cfg.d_model),
            prev_action=prev_action,
            valid_frames=valid_frames,
            return_aux=return_aux,
            return_hidden=return_hidden,
            attn_window=attn_window,
            spatial_map=spatial_map,
            heatmap_logits=hm_logits,
        )

    def forward_from_frame_features(
        self,
        frame_visual: torch.Tensor,
        prev_action: dict[str, torch.Tensor] | None = None,
        *,
        valid_frames: torch.Tensor | None = None,
        return_aux: bool = False,
        return_hidden: bool = False,
        attn_window: int | None = None,
        spatial_map: torch.Tensor | None = None,
        heatmap_logits: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Action logits from precomputed `encode_frames` features shaped `(B, T, D)` or `(B, V, T, D)`."""
        if frame_visual.ndim not in (3, 4) or frame_visual.shape[-1] != self.cfg.d_model:
            raise ValueError(
                f"Expected frame_visual shape (B, T, {self.cfg.d_model}) or (B, V, T, {self.cfg.d_model}), "
                f"got {tuple(frame_visual.shape)}"
            )
        leading_shape = tuple(int(x) for x in frame_visual.shape[:-1])
        b_eff = math.prod(leading_shape[:-1])
        h = self._temporal(
            frame_visual.reshape(b_eff, leading_shape[-1], self.cfg.d_model),
            prev_action,
            valid_frames=valid_frames,
            leading_shape=leading_shape,
            attn_window=attn_window,
        )
        outputs = self._action_heads(h, leading_shape)
        if return_hidden:
            outputs["actor_hidden"] = h.reshape(*leading_shape, self.cfg.d_model)
        if return_aux and self.cfg.use_aux_heads:
            outputs.update(
                self._aux_heads(
                    h,
                    leading_shape,
                    spatial_map=spatial_map,
                    heatmap_logits=heatmap_logits,
                )
            )
        return outputs

    def forward_windows(
        self,
        visual: torch.Tensor,
        prev_action: dict[str, torch.Tensor] | None = None,
        *,
        visual_kind: str,
        window: int,
        valid_frames: torch.Tensor | None = None,
        return_aux: bool = False,
        return_hidden: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Logits for the last `L - window + 1` frames, each from its own hard `window`-frame context.

        `visual` is `(B, L, ...)` of `visual_kind` in `frame_features | backbone_tokens | rgb`. Frames
        are encoded once, then every target frame gets a separate temporal pass over exactly the
        `window` frames ending at it. This is what a streaming actor that keeps a `window`-frame
        history computes; a single banded-mask pass over `L` frames is not, because stacked layers
        widen its receptive field past `window`. Outputs are shaped `(B, L - window + 1, ...)`.
        """
        bsz, seq_len = int(visual.shape[0]), int(visual.shape[1])
        window = int(window)
        n_tgt = seq_len - window + 1
        if n_tgt < 1:
            raise ValueError(f"Need at least window={window} frames, got {seq_len}")

        spatial_map: torch.Tensor | None = None
        hm_logits: torch.Tensor | None = None
        if visual_kind == "frame_features":
            frame_visual = visual
        elif visual_kind == "backbone_tokens":
            frame_visual, spatial_map, hm_logits = self._encode_from_backbone_tokens_with_hm(
                visual.reshape(bsz * seq_len, *visual.shape[2:])
            )
        elif visual_kind == "rgb":
            frame_visual, spatial_map, hm_logits = self._encode_frames_with_hm(
                visual.reshape(bsz * seq_len, *visual.shape[2:])
            )
        else:
            raise ValueError(f"Unsupported visual_kind: {visual_kind!r}")
        frame_visual = frame_visual.reshape(bsz, seq_len, self.cfg.d_model)

        def _windows(x: torch.Tensor) -> torch.Tensor:
            # (B, L, *rest) -> (B * n_tgt, window, *rest)
            return x.unfold(1, window, 1).movedim(-1, 2).reshape(bsz * n_tgt, window, *x.shape[2:])

        def _targets(x: torch.Tensor) -> torch.Tensor:
            # (B * L, *rest) -> (B * n_tgt, *rest), keeping only target frames
            return x.reshape(bsz, seq_len, *x.shape[1:])[:, window - 1 :].reshape(
                bsz * n_tgt, *x.shape[1:]
            )

        win_leading = (bsz * n_tgt, window)
        h = self._temporal(
            _windows(frame_visual),
            {k: _windows(v) for k, v in prev_action.items()} if prev_action is not None else None,
            valid_frames=_windows(valid_frames) if valid_frames is not None else None,
            leading_shape=win_leading,
        )[:, -1]

        leading_shape = (bsz, n_tgt)
        outputs = self._action_heads(h, leading_shape)
        if return_hidden:
            outputs["actor_hidden"] = h.reshape(*leading_shape, self.cfg.d_model)
        if return_aux and self.cfg.use_aux_heads:
            outputs.update(
                self._aux_heads(
                    h,
                    leading_shape,
                    spatial_map=_targets(spatial_map) if spatial_map is not None else None,
                    heatmap_logits=_targets(hm_logits) if hm_logits is not None else None,
                )
            )
        return outputs

    def _temporal(
        self,
        frame_visual: torch.Tensor,
        prev_action: dict[str, torch.Tensor] | None,
        *,
        valid_frames: torch.Tensor | None,
        leading_shape: tuple[int, ...],
        attn_window: int | None = None,
    ) -> torch.Tensor:
        """Fuse `(b_eff, T, D)` frame features with previous actions and run the causal temporal blocks."""
        b_eff, seq_len, _ = frame_visual.shape
        device = frame_visual.device
        prev_tok = self._encode_prev_action(
            prev_action=prev_action,
            leading_shape=leading_shape,
            b_eff=b_eff,
            seq_len=seq_len,
            device=device,
        )
        fused = self.fuse_norm(
            frame_visual + self.fuse_proj(torch.cat([frame_visual, prev_tok], dim=-1))
        )

        if valid_frames is None:
            valid_flat = torch.ones((b_eff, seq_len), device=device, dtype=torch.bool)
        else:
            if tuple(valid_frames.shape) != leading_shape:
                raise ValueError(
                    f"valid_frames expected shape {leading_shape}, got {tuple(valid_frames.shape)}"
                )
            valid_flat = valid_frames.to(device=device, dtype=torch.bool).reshape(b_eff, seq_len)

        # Diagonal eye guarantees every row has >= 1 unmasked key so all-dead sequences stay finite on CPU/MPS.
        if attn_window is not None and int(attn_window) > 0:
            idx = torch.arange(seq_len, device=device)
            causal = (idx[:, None] >= idx[None, :]) & (
                (idx[:, None] - idx[None, :]) < int(attn_window)
            )
        else:
            causal = torch.tril(torch.ones((seq_len, seq_len), device=device, dtype=torch.bool))
        diag = torch.eye(seq_len, device=device, dtype=torch.bool)
        key_valid = valid_flat.unsqueeze(1) | diag.unsqueeze(0)
        causal_mask = (causal.unsqueeze(0) & key_valid).unsqueeze(1)

        head_dim = self.cfg.d_model // self.cfg.n_heads
        cos, sin = _build_1d_rope(seq_len, head_dim, device=device, dtype=fused.dtype)

        h = fused
        for block in self.temporal_blocks:
            h = block(h, cos=cos, sin=sin, causal_mask=causal_mask)
        return self.final_norm(h)

    def _action_heads(
        self, h: torch.Tensor, leading_shape: tuple[int, ...]
    ) -> dict[str, torch.Tensor]:
        as_cfg = self.cfg.action_space
        return {
            "pitch_logits": self.pitch_head(h).float().reshape(*leading_shape, as_cfg.pitch_bins),
            "yaw_logits": self.yaw_head(h).float().reshape(*leading_shape, as_cfg.yaw_bins),
            "button_logits": self.button_head(h)
            .float()
            .reshape(*leading_shape, as_cfg.num_buttons),
            "weapon_logits": self.weapon_head(h)
            .float()
            .reshape(*leading_shape, as_cfg.num_weapon_classes),
        }

    def _aux_heads(
        self,
        h: torch.Tensor,
        leading_shape: tuple[int, ...],
        *,
        spatial_map: torch.Tensor | None = None,
        heatmap_logits: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        gh = self.cfg.spatial_pool_h
        gw = self.cfg.spatial_pool_w
        if heatmap_logits is not None:
            out["aux_enemy_heatmap_logits"] = (
                heatmap_logits.float().reshape(*leading_shape, gh, gw)
            )
        elif spatial_map is not None:
            out["aux_enemy_heatmap_logits"] = (
                self.aux_heatmap_head(spatial_map)
                .squeeze(1)
                .float()
                .reshape(*leading_shape, gh, gw)
            )
        out["aux_enemy_los_logits"] = (
            self.aux_enemy_los_head(h).squeeze(-1).float().reshape(*leading_shape)
        )
        out["aux_crosshair_enemy_logits"] = (
            self.aux_crosshair_enemy_head(h).squeeze(-1).float().reshape(*leading_shape)
        )
        out["aux_vital_preds"] = (
            self.aux_vital_head(h).float().reshape(*leading_shape, self.cfg.num_vital_targets)
        )
        out["aux_weapon_logits"] = (
            self.aux_weapon_head(h)
            .float()
            .reshape(*leading_shape, self.cfg.action_space.num_weapon_classes)
        )
        return out


def build_policy_from_config(
    cfg: dict[str, Any] | str | Path,
    *,
    model_overrides: Mapping[str, Any] | None = None,
) -> tuple[VisualActionPolicy, VisualActionPolicyConfig]:
    """Build `VisualActionPolicy` and `VisualActionPolicyConfig` from a YAML path or config dict."""
    if isinstance(cfg, (str, Path)):
        with open(cfg, encoding="utf-8") as f:
            raw: dict[str, Any] = yaml.safe_load(f) or {}
    elif isinstance(cfg, dict):
        raw = cfg
    else:
        raise TypeError(f"Expected dict, str, or Path for cfg, got {type(cfg)!r}")

    model_section = (
        dict(raw["model"]) if "model" in raw and isinstance(raw["model"], dict) else dict(raw)
    )
    if model_overrides:
        model_section.update(dict(model_overrides))
    as_section = (
        dict(raw.get("action_space", {})) if isinstance(raw.get("action_space"), dict) else {}
    )

    as_field_names = {f.name for f in fields(ActionSpaceConfig)}
    as_kwargs = {k: v for k, v in as_section.items() if k in as_field_names}
    action_space_cfg = ActionSpaceConfig(**as_kwargs)

    policy_field_names = {f.name for f in fields(VisualActionPolicyConfig)} - {"action_space"}
    policy_kwargs = {k: v for k, v in model_section.items() if k in policy_field_names}
    policy_cfg = VisualActionPolicyConfig(**policy_kwargs, action_space=action_space_cfg)
    policy = VisualActionPolicy(policy_cfg)
    return policy, policy_cfg


def shift_prev_action(
    actions: dict[str, torch.Tensor],
    valid_frames: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Shift ground-truth actions right by 1 step along time `T` for `prev_action` conditioning.

    At `t=0` and after any invalid frame (`~valid_frames[..., t-1]`), `valid` is `False`
    and all shifted fields are zeroed so bin-0 (`-30 deg` / `-90 deg`) never leaks.
    """
    valid_bool = valid_frames.to(dtype=torch.bool)
    seq_len = valid_bool.shape[-1]
    prev_valid = torch.zeros_like(valid_bool)
    if seq_len > 1:
        prev_valid[..., 1:] = valid_bool[..., :-1]

    out: dict[str, torch.Tensor] = {"valid": prev_valid}
    float_keys = ("delta_pitch", "delta_yaw", "buttons")
    int_keys = ("weapon_class", "pitch_bin", "yaw_bin")

    for key in (*float_keys, *int_keys):
        if key not in actions or actions[key] is None:
            continue
        src = actions[key]
        target_dtype = torch.float32 if key in float_keys else torch.int64
        src_cast = src.to(dtype=target_dtype)
        shifted = torch.zeros_like(src_cast)
        if src_cast.ndim == valid_bool.ndim:
            if seq_len > 1:
                shifted[..., 1:] = src_cast[..., :-1]
            shifted = torch.where(prev_valid, shifted, torch.zeros_like(shifted))
        elif src_cast.ndim == valid_bool.ndim + 1:
            if seq_len > 1:
                shifted[..., 1:, :] = src_cast[..., :-1, :]
            shifted = torch.where(prev_valid.unsqueeze(-1), shifted, torch.zeros_like(shifted))
        else:
            raise ValueError(
                f"Action tensor {key!r} has incompatible rank {src_cast.ndim} for valid_frames shape {tuple(valid_bool.shape)}"
            )
        out[key] = shifted
    return out


def compute_policy_losses(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, Any],
    action_space: ActionSpace,
    *,
    button_pos_weight: torch.Tensor | None = None,
    button_pos_weight_cap: float = 8.0,
    weapon_noop_weight: float = 0.25,
    awr_weights: torch.Tensor | None = None,
    max_sample_weight: float = 20.0,
    bc_anchor_alpha: float = 0.0,
    aux_weights: dict[str, Any] | None = None,
    heatmap_pos_weight: float = 10.0,
) -> dict[str, torch.Tensor]:
    """Compute action (BC/AWR) and masked auxiliary perception losses without reading `states`."""
    device = outputs["pitch_logits"].device
    leading_shape = outputs["pitch_logits"].shape[:-1]

    if "valid_frames" in batch and batch["valid_frames"] is not None:
        valid_mask = batch["valid_frames"].to(device=device, dtype=torch.bool)
        if tuple(valid_mask.shape) != leading_shape:
            raise ValueError(
                f"batch['valid_frames'] expected shape {leading_shape}, got {tuple(valid_mask.shape)}"
            )
    else:
        valid_mask = torch.ones(leading_shape, device=device, dtype=torch.bool)

    if button_pos_weight is None:
        pos_w = action_space.default_button_pos_weight(device=device).clamp(
            min=0.0, max=float(button_pos_weight_cap)
        )
    else:
        pos_w = button_pos_weight.to(device=device, dtype=torch.float32).clamp(
            min=0.0, max=float(button_pos_weight_cap)
        )

    raw_actions = batch["actions"]
    action_targets = {
        k: raw_actions[k].to(device=device)
        for k in ("pitch_bin", "yaw_bin", "buttons", "weapon_class")
        if k in raw_actions
    }

    sample_weights_dev: torch.Tensor | None = None
    if awr_weights is not None:
        sample_weights_dev = awr_weights.to(device=device, dtype=torch.float32)
        if tuple(sample_weights_dev.shape) != leading_shape:
            raise ValueError(
                f"awr_weights expected shape {leading_shape}, got {tuple(sample_weights_dev.shape)}"
            )

    action_out = action_space.compute_loss(
        preds=outputs,
        targets=action_targets,
        valid_mask=valid_mask,
        sample_weights=sample_weights_dev,
        button_pos_weight=pos_w,
        weapon_noop_weight=float(weapon_noop_weight),
        max_sample_weight=float(max_sample_weight),
        bc_anchor_alpha=float(bc_anchor_alpha),
    )

    aux_cfg = aux_weights or {}
    aux_enabled = bool(aux_cfg.get("enabled", True))
    w_heatmap = float(aux_cfg.get("heatmap", aux_cfg.get("heatmap_weight", 1.0)))
    w_los = float(aux_cfg.get("enemy_los", aux_cfg.get("enemy_los_weight", 0.5)))
    w_crosshair = float(aux_cfg.get("crosshair_enemy", aux_cfg.get("crosshair_enemy_weight", 0.5)))
    w_vital = float(aux_cfg.get("vital", aux_cfg.get("vital_weight", 0.25)))
    w_weapon = float(aux_cfg.get("weapon", aux_cfg.get("weapon_weight", 0.25)))
    hm_pos_w = float(aux_cfg.get("heatmap_pos_weight", heatmap_pos_weight))

    zero_scalar = torch.zeros((), device=device, dtype=torch.float32)
    aux_heatmap_loss = zero_scalar
    aux_enemy_los_loss = zero_scalar
    aux_crosshair_enemy_loss = zero_scalar
    aux_vital_loss = zero_scalar
    aux_weapon_loss = zero_scalar
    aux_total = zero_scalar

    if aux_enabled:
        # 1. Spatial enemy heatmap (max-pooled to 18x32 token grid).
        if (
            w_heatmap > 0.0
            and "aux_enemy_heatmap_logits" in outputs
            and "enemy_mask" in batch
            and batch["enemy_mask"] is not None
        ):
            hm_logits = outputs["aux_enemy_heatmap_logits"]
            gh, gw = hm_logits.shape[-2:]
            enemy_mask = batch["enemy_mask"].to(device=device, dtype=torch.float32)
            h_img, w_img = enemy_mask.shape[-2:]
            pooled = F.adaptive_max_pool2d(
                enemy_mask.reshape(-1, 1, h_img, w_img), (gh, gw)
            ).reshape(*leading_shape, gh, gw)
            hm_target = (pooled > 0.5).to(dtype=torch.float32)
            pos_w_t = torch.tensor([hm_pos_w], device=device, dtype=torch.float32)
            hm_raw = F.binary_cross_entropy_with_logits(
                hm_logits, hm_target, pos_weight=pos_w_t, reduction="none"
            )
            hm_mask_f = valid_mask.unsqueeze(-1).unsqueeze(-1).to(dtype=torch.float32)
            aux_heatmap_loss = (hm_raw * hm_mask_f).sum() / (
                valid_mask.to(torch.float32).sum() * (gh * gw)
            ).clamp_min(1.0)
            aux_total = aux_total + w_heatmap * aux_heatmap_loss

        vis = batch.get("visibility")
        if isinstance(vis, dict):
            vis_mask = valid_mask
            if "annotated" in vis and vis["annotated"] is not None:
                vis_mask = vis_mask & vis["annotated"].to(device=device, dtype=torch.bool)
            vis_mask_f = vis_mask.to(dtype=torch.float32)
            vis_denom = vis_mask_f.sum().clamp_min(1.0)

            # 2. Unoccluded enemy LOS classifier.
            if (
                w_los > 0.0
                and "aux_enemy_los_logits" in outputs
                and "enemy_visible" in vis
                and vis["enemy_visible"] is not None
            ):
                ev = vis["enemy_visible"].to(device=device, dtype=torch.bool)
                if ev.ndim == valid_mask.ndim + 1:
                    ev = ev.any(dim=-1)
                los_target = ev.to(dtype=torch.float32)
                los_raw = F.binary_cross_entropy_with_logits(
                    outputs["aux_enemy_los_logits"], los_target, reduction="none"
                )
                aux_enemy_los_loss = (los_raw * vis_mask_f).sum() / vis_denom
                aux_total = aux_total + w_los * aux_enemy_los_loss

            # 3. Crosshair-on-enemy classifier (box center (0.5, 0.5) inside enemy box).
            if (
                w_crosshair > 0.0
                and "aux_crosshair_enemy_logits" in outputs
                and "boxes" in vis
                and vis["boxes"] is not None
                and "box_valid" in vis
                and vis["box_valid"] is not None
            ):
                boxes = vis["boxes"].to(device=device, dtype=torch.float32)
                box_valid = vis["box_valid"].to(device=device, dtype=torch.bool)
                if "is_enemy" in vis and vis["is_enemy"] is not None:
                    enemy_valid = box_valid & vis["is_enemy"].to(device=device, dtype=torch.bool)
                else:
                    enemy_valid = box_valid
                on_crosshair = (
                    (boxes[..., 0] <= 0.5)
                    & (0.5 <= boxes[..., 2])
                    & (boxes[..., 1] <= 0.5)
                    & (0.5 <= boxes[..., 3])
                    & (boxes[..., 2] > boxes[..., 0])
                    & (boxes[..., 3] > boxes[..., 1])
                )
                ch_target = (enemy_valid & on_crosshair).any(dim=-1).to(dtype=torch.float32)
                ch_raw = F.binary_cross_entropy_with_logits(
                    outputs["aux_crosshair_enemy_logits"], ch_target, reduction="none"
                )
                aux_crosshair_enemy_loss = (ch_raw * vis_mask_f).sum() / vis_denom
                aux_total = aux_total + w_crosshair * aux_crosshair_enemy_loss

        vitals_valid_extra: torch.Tensor | None = None
        if "vitals_valid" in batch and batch["vitals_valid"] is not None:
            vitals_valid_extra = batch["vitals_valid"].to(device=device, dtype=torch.bool)

        # 4. Label-only vital predictions.
        if (
            w_vital > 0.0
            and "aux_vital_preds" in outputs
            and "vitals" in batch
            and batch["vitals"] is not None
        ):
            vital_preds = outputs["aux_vital_preds"]
            vitals = batch["vitals"].to(device=device, dtype=torch.float32)
            if vitals.shape[-1] != vital_preds.shape[-1]:
                raise ValueError(
                    f"batch['vitals'] last dim ({vitals.shape[-1]}) does not match "
                    f"aux_vital_preds ({vital_preds.shape[-1]})"
                )
            vital_mask = valid_mask & torch.isfinite(vitals).all(dim=-1)
            if vitals_valid_extra is not None:
                vital_mask = vital_mask & vitals_valid_extra
            safe_vitals = torch.nan_to_num(vitals, nan=0.0, posinf=0.0, neginf=0.0)
            vital_raw = F.smooth_l1_loss(vital_preds, safe_vitals, reduction="none").mean(dim=-1)
            vital_mask_f = vital_mask.to(dtype=torch.float32)
            aux_vital_loss = (vital_raw * vital_mask_f).sum() / vital_mask_f.sum().clamp_min(1.0)
            aux_total = aux_total + w_vital * aux_vital_loss

        # 5. Label-only equipped active weapon classifier.
        if (
            w_weapon > 0.0
            and "aux_weapon_logits" in outputs
            and "active_weapon_class" in batch
            and batch["active_weapon_class"] is not None
        ):
            wpn_logits = outputs["aux_weapon_logits"]
            num_wpn = wpn_logits.shape[-1]
            wpn_tgt = batch["active_weapon_class"].to(device=device, dtype=torch.long)
            wpn_mask = valid_mask & (wpn_tgt >= 0) & (wpn_tgt < num_wpn)
            if vitals_valid_extra is not None:
                wpn_mask = wpn_mask & vitals_valid_extra
            safe_wpn = wpn_tgt.clamp(0, num_wpn - 1)
            wpn_raw = F.cross_entropy(
                wpn_logits.reshape(-1, num_wpn),
                safe_wpn.reshape(-1),
                reduction="none",
            ).reshape(leading_shape)
            wpn_mask_f = wpn_mask.to(dtype=torch.float32)
            aux_weapon_loss = (wpn_raw * wpn_mask_f).sum() / wpn_mask_f.sum().clamp_min(1.0)
            aux_total = aux_total + w_weapon * aux_weapon_loss

    total_loss = action_out["loss"] + aux_total
    return {
        "loss": total_loss,
        "action_loss": action_out["loss"].detach(),
        "aux_loss": aux_total.detach(),
        "pitch_loss": action_out["pitch_loss"],
        "yaw_loss": action_out["yaw_loss"],
        "button_loss": action_out["button_loss"],
        "weapon_loss": action_out["weapon_loss"],
        "ess_ratio": action_out["ess_ratio"],
        "aux_heatmap_loss": aux_heatmap_loss.detach(),
        "aux_enemy_los_loss": aux_enemy_los_loss.detach(),
        "aux_crosshair_enemy_loss": aux_crosshair_enemy_loss.detach(),
        "aux_vital_loss": aux_vital_loss.detach(),
        "aux_weapon_loss": aux_weapon_loss.detach(),
    }
