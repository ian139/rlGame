"""Team-grouped permutation-invariant SetIQLCritic for 16 Hz Stage 1 offline RL."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from cs2rl.data.schema import NUM_BUTTONS
from cs2rl.models.action_space import (
    CANONICAL_WEAPON_IDS,
    NUM_WEAPON_CLASSES,
    WEAPON_OTHER_CLASS,
    ActionSpaceConfig,
    make_mu_law_bins,
)
from cs2rl.train.device import sdpa_dropout


@dataclass(frozen=True)
class SetIQLCriticConfig:
    """Configuration for the privileged 10-player SetIQLCritic."""

    player_dim: int = 42
    global_dim: int = 27
    action_dim: int = 16
    hidden_dim: int = 256
    num_heads: int = 4
    num_set_layers: int = 2
    attn_dropout: float = 0.0
    mlp_dropout: float = 0.0
    pitch_bins: int = 65
    yaw_bins: int = 65
    num_buttons: int = NUM_BUTTONS
    num_weapon_classes: int = NUM_WEAPON_CLASSES
    action_emb_dim: int = 128
    tau: float = 0.75
    tau_ego: float = 0.50
    n_step: int = 8
    gamma: float = 0.994
    polyak_tau: float = 0.005
    advantage_beta: float = 3.0
    v_team_loss_weight: float = 1.0
    v_team_bce_weight: float = 0.15
    v_team_label_smoothing: float = 0.10
    v_team_td_weight: float = 0.85
    v_team_detach_logit_repr: bool = True
    team_return_loss_weight: float = 1.0
    v_ego_loss_weight: float = 2.0
    ood_action_reg: float = 0.25
    history_dim: int = 0


def _clean_float_tensor(x: torch.Tensor) -> torch.Tensor:
    return x.to(dtype=torch.float32)


class _SetAttentionBlock(nn.Module):
    """Pre-LN permutation-equivariant self-attention block with safe MPS masking."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        attn_dropout: float = 0.0,
        mlp_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})")
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.attn_dropout = float(attn_dropout)

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.qkv_proj = nn.Linear(hidden_dim, 3 * hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

        self.norm2 = nn.LayerNorm(hidden_dim)
        ffn_drop = nn.Dropout(mlp_dropout) if mlp_dropout > 0.0 else nn.Identity()
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.SiLU(),
            ffn_drop,
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        mask_b = mask.to(dtype=torch.bool)
        mask_f = mask_b.unsqueeze(-1).to(dtype=x.dtype)

        h = self.norm1(x) * mask_f
        qkv = self.qkv_proj(h).view(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Diagonal eye guarantees every row has >= 1 unmasked key so all-dead teams stay finite.
        eye = torch.eye(seq_len, device=x.device, dtype=torch.bool).unsqueeze(0)
        safe_mask = ((mask_b[:, None, :] & mask_b[:, :, None]) | eye).unsqueeze(1)
        p_drop = sdpa_dropout(x.device, self.attn_dropout) if self.training else 0.0

        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=safe_mask, dropout_p=p_drop)
        attn_out = attn_out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_dim)
        x = (x + self.out_proj(attn_out)) * mask_f
        x = (x + self.ffn(self.norm2(x) * mask_f)) * mask_f
        return x


class _TeamSetEncoder(nn.Module):
    """Permutation-equivariant slot encoder and permutation-invariant team pooler."""

    def __init__(
        self,
        player_dim: int,
        hidden_dim: int,
        num_heads: int,
        num_set_layers: int,
        attn_dropout: float = 0.0,
        mlp_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.player_mlp = nn.Sequential(
            nn.Linear(player_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.blocks = nn.ModuleList(
            [
                _SetAttentionBlock(
                    hidden_dim=hidden_dim,
                    num_heads=num_heads,
                    attn_dropout=attn_dropout,
                    mlp_dropout=mlp_dropout,
                )
                for _ in range(num_set_layers)
            ]
        )
        self.pool_query = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.pool_proj = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )

    def forward(self, team_x: torch.Tensor, team_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mask_b = team_mask.to(dtype=torch.bool)
        mask_f = mask_b.unsqueeze(-1).to(dtype=torch.float32)

        # Zero out masked slots before linear layers to block NaNs or arbitrary padded values.
        clean_x = torch.where(mask_b.unsqueeze(-1), _clean_float_tensor(team_x), 0.0)
        tokens = self.player_mlp(clean_x) * mask_f
        for block in self.blocks:
            tokens = block(tokens, mask_b)

        has_any = mask_b.any(dim=1, keepdim=True)
        mean_pool = tokens.sum(dim=1) / mask_f.sum(dim=1).clamp_min(1.0)

        logits = (tokens * self.pool_query).sum(dim=-1) / math.sqrt(float(self.hidden_dim))
        safe_logits = torch.where(mask_b | (~has_any), logits, logits.new_full((), -1e9))
        weights = torch.softmax(safe_logits, dim=1) * mask_b.to(dtype=logits.dtype)
        attn_pool = (weights.unsqueeze(-1) * tokens).sum(dim=1)

        team_emb = self.pool_proj(torch.cat([mean_pool, attn_pool], dim=-1)) * has_any.to(dtype=tokens.dtype)
        return tokens, team_emb


class _StateEncoder(nn.Module):
    """Encodes `(own_team, opp_team, global_state)` with shared team set weights."""

    def __init__(self, config: SetIQLCriticConfig) -> None:
        super().__init__()
        self.team_encoder = _TeamSetEncoder(
            player_dim=config.player_dim,
            hidden_dim=config.hidden_dim,
            num_heads=config.num_heads,
            num_set_layers=config.num_set_layers,
            attn_dropout=config.attn_dropout,
            mlp_dropout=config.mlp_dropout,
        )
        g_dim = max(32, config.hidden_dim // 2)
        self.global_mlp = nn.Sequential(
            nn.Linear(config.global_dim, g_dim),
            nn.LayerNorm(g_dim),
            nn.SiLU(),
            nn.Linear(g_dim, g_dim),
            nn.LayerNorm(g_dim),
            nn.SiLU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(3 * config.hidden_dim + g_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.SiLU(),
        )

    def forward(
        self,
        own_team: torch.Tensor,
        own_mask: torch.Tensor,
        opp_team: torch.Tensor,
        opp_mask: torch.Tensor,
        global_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        own_tokens, own_emb = self.team_encoder(own_team, own_mask)
        _, opp_emb = self.team_encoder(opp_team, opp_mask)
        global_emb = self.global_mlp(_clean_float_tensor(global_state))
        fused = self.fusion(torch.cat([own_emb, opp_emb, own_emb - opp_emb, global_emb], dim=-1))
        return fused, own_tokens


class _ActionEncoder(nn.Module):
    """Encodes ActionSpace dicts (discrete or continuous) or canonical 16-dim flat tensors."""

    def __init__(self, config: SetIQLCriticConfig) -> None:
        super().__init__()
        self.config = config
        d_part = max(16, config.action_emb_dim // 4)
        self.d_part = d_part

        as_cfg = ActionSpaceConfig(pitch_bins=config.pitch_bins, yaw_bins=config.yaw_bins)
        pitch_centers = make_mu_law_bins(as_cfg.pitch_bins, as_cfg.max_pitch_deg, as_cfg.mu_pitch)
        yaw_centers = make_mu_law_bins(as_cfg.yaw_bins, as_cfg.max_yaw_deg, as_cfg.mu_yaw)
        pitch_edges = 0.5 * (pitch_centers[:-1] + pitch_centers[1:])
        yaw_edges = 0.5 * (yaw_centers[:-1] + yaw_centers[1:])
        self.max_pitch_deg = float(as_cfg.max_pitch_deg)
        self.max_yaw_deg = float(as_cfg.max_yaw_deg)
        self.register_buffer("pitch_centers", torch.from_numpy(pitch_centers).to(dtype=torch.float32))
        self.register_buffer("yaw_centers", torch.from_numpy(yaw_centers).to(dtype=torch.float32))
        self.register_buffer("pitch_edges", torch.from_numpy(pitch_edges).to(dtype=torch.float32))
        self.register_buffer("yaw_edges", torch.from_numpy(yaw_edges).to(dtype=torch.float32))

        max_canon = max(CANONICAL_WEAPON_IDS)
        lut = torch.full((max_canon + 1,), WEAPON_OTHER_CLASS, dtype=torch.int64)
        for cls_idx, wid in enumerate(CANONICAL_WEAPON_IDS):
            lut[wid] = cls_idx
        self.register_buffer("weapon_id_lut", lut)
        self.knife_weapon_class = int(lut[42].item())

        self.pitch_emb = nn.Embedding(config.pitch_bins, d_part)
        self.yaw_emb = nn.Embedding(config.yaw_bins, d_part)
        self.btn_proj = nn.Linear(config.num_buttons, d_part)
        self.weapon_emb = nn.Embedding(config.num_weapon_classes, d_part)
        cont_dim = 5
        self.dict_proj = nn.Sequential(
            nn.Linear(4 * d_part + config.num_buttons + cont_dim, config.action_emb_dim),
            nn.LayerNorm(config.action_emb_dim),
            nn.SiLU(),
            nn.Linear(config.action_emb_dim, config.action_emb_dim),
            nn.LayerNorm(config.action_emb_dim),
            nn.SiLU(),
        )
        if config.action_dim != 16:
            self.flat_proj: nn.Module | None = nn.Sequential(
                nn.Linear(config.action_dim, config.action_emb_dim),
                nn.LayerNorm(config.action_emb_dim),
                nn.SiLU(),
            )
        else:
            self.flat_proj = None

    def _quantize_aim(
        self, delta_pitch: torch.Tensor, delta_yaw: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dp = _clean_float_tensor(delta_pitch).reshape(-1)
        dp = torch.nan_to_num(
            dp, nan=0.0, posinf=self.max_pitch_deg, neginf=-self.max_pitch_deg
        ).clamp(-self.max_pitch_deg, self.max_pitch_deg)
        p_idx = torch.bucketize(dp, self.pitch_edges, right=False).clamp(
            0, self.config.pitch_bins - 1
        )

        dy = _clean_float_tensor(delta_yaw).reshape(-1)
        dy = torch.nan_to_num(
            dy, nan=0.0, posinf=self.max_yaw_deg, neginf=-self.max_yaw_deg
        ).clamp(-self.max_yaw_deg, self.max_yaw_deg)
        y_idx = torch.bucketize(dy, self.yaw_edges, right=False).clamp(0, self.config.yaw_bins - 1)
        return p_idx, y_idx

    def _encode_weapon_ids(self, weapon_select: torch.Tensor) -> torch.Tensor:
        wid = weapon_select.reshape(-1).to(dtype=torch.long)
        w_idx = torch.full_like(wid, WEAPON_OTHER_CLASS)
        in_lut = (wid >= 0) & (wid < self.weapon_id_lut.shape[0])
        safe_wid = wid.clamp(0, self.weapon_id_lut.shape[0] - 1)
        w_idx = torch.where(in_lut, self.weapon_id_lut[safe_wid], w_idx)
        is_knife = (wid >= 500) & (wid <= 530)
        w_idx = torch.where(is_knife, w_idx.new_full((), self.knife_weapon_class), w_idx)
        return w_idx.clamp(0, self.config.num_weapon_classes - 1)

    def _encode_factorized(
        self,
        p_idx: torch.Tensor,
        y_idx: torch.Tensor,
        buttons: torch.Tensor,
        w_idx: torch.Tensor,
    ) -> torch.Tensor:
        dp_norm = self.pitch_centers[p_idx] / max(1e-6, self.max_pitch_deg)
        dy_norm = self.yaw_centers[y_idx] / max(1e-6, self.max_yaw_deg)
        dp_log = torch.sign(dp_norm) * torch.log1p(10.0 * dp_norm.abs())
        dy_log = torch.sign(dy_norm) * torch.log1p(10.0 * dy_norm.abs())
        aim_mag = torch.sqrt(dp_norm.pow(2) + dy_norm.pow(2) + 1e-6)
        aim_cont = torch.stack([dp_norm, dy_norm, dp_log, dy_log, aim_mag], dim=-1)
        aim_emb = torch.cat([self.pitch_emb(p_idx), self.yaw_emb(y_idx)], dim=-1)
        btn_emb = self.btn_proj(buttons)
        wpn_emb = self.weapon_emb(w_idx)
        return self.dict_proj(torch.cat([aim_emb, btn_emb, buttons, wpn_emb, aim_cont], dim=-1))

    def forward(self, ego_action: torch.Tensor | dict[str, torch.Tensor]) -> torch.Tensor:
        if isinstance(ego_action, dict):
            if "pitch_bin" in ego_action and "yaw_bin" in ego_action:
                p_idx = (
                    ego_action["pitch_bin"]
                    .reshape(-1)
                    .to(dtype=torch.long)
                    .clamp(0, self.config.pitch_bins - 1)
                )
                y_idx = (
                    ego_action["yaw_bin"]
                    .reshape(-1)
                    .to(dtype=torch.long)
                    .clamp(0, self.config.yaw_bins - 1)
                )
            elif "delta_pitch" in ego_action and "delta_yaw" in ego_action:
                p_idx, y_idx = self._quantize_aim(
                    ego_action["delta_pitch"], ego_action["delta_yaw"]
                )
            else:
                raise KeyError(
                    "ego_action dict must provide ('pitch_bin', 'yaw_bin') or ('delta_pitch', 'delta_yaw')"
                )

            buttons = _clean_float_tensor(ego_action["buttons"])
            if "weapon_class" in ego_action:
                w_idx = (
                    ego_action["weapon_class"]
                    .reshape(-1)
                    .to(dtype=torch.long)
                    .clamp(0, self.config.num_weapon_classes - 1)
                )
            elif "weapon_select" in ego_action:
                w_idx = self._encode_weapon_ids(ego_action["weapon_select"])
            else:
                w_idx = torch.zeros(buttons.shape[0], dtype=torch.long, device=buttons.device)
            return self._encode_factorized(p_idx, y_idx, buttons, w_idx)

        if torch.is_tensor(ego_action):
            act = _clean_float_tensor(ego_action)
            if act.ndim == 1:
                act = act.unsqueeze(0)
            if act.shape[-1] != self.config.action_dim:
                raise ValueError(
                    f"Expected flat ego_action last dim {self.config.action_dim}, got {act.shape[-1]}"
                )
            if self.flat_proj is not None:
                return self.flat_proj(act)
            p_idx, y_idx = self._quantize_aim(act[:, 0], act[:, 1])
            buttons = act[:, 2 : 2 + self.config.num_buttons]
            w_idx = (
                act[:, 2 + self.config.num_buttons]
                .round()
                .to(dtype=torch.long)
                .clamp(0, self.config.num_weapon_classes - 1)
            )
            return self._encode_factorized(p_idx, y_idx, buttons, w_idx)

        raise TypeError(f"Unsupported ego_action type: {type(ego_action)!r}")


def _extract_ego_token(
    state_encoder: _StateEncoder,
    own_team: torch.Tensor,
    own_mask: torch.Tensor,
    own_tokens: torch.Tensor,
    ego_slot_idx_or_feat: torch.Tensor,
) -> torch.Tensor:
    if ego_slot_idx_or_feat.ndim == 1:
        batch_size, num_slots, _ = own_tokens.shape
        idx = ego_slot_idx_or_feat.to(dtype=torch.long).clamp(0, num_slots - 1)
        batch_idx = torch.arange(batch_size, device=own_tokens.device)
        own_mask_b = own_mask.to(dtype=torch.bool)
        slot_valid = own_mask_b[batch_idx, idx].unsqueeze(-1).to(dtype=own_tokens.dtype)
        return own_tokens[batch_idx, idx] * slot_valid
    if ego_slot_idx_or_feat.ndim == 2:
        ego_feat = _clean_float_tensor(ego_slot_idx_or_feat)
        fallback_tok = state_encoder.team_encoder.player_mlp(ego_feat)
        if not ego_feat.requires_grad:
            own_mask_b = own_mask.to(dtype=torch.bool)
            clean_own = torch.where(own_mask_b.unsqueeze(-1), _clean_float_tensor(own_team), 0.0)
            l1_diff = (clean_own - ego_feat.unsqueeze(1)).abs().sum(dim=-1)
            masked_l1 = torch.where(own_mask_b, l1_diff, l1_diff.new_full((), 1e9))
            min_l1, match_idx = masked_l1.min(dim=1)
            is_match = (min_l1 < 1e-4) & own_mask_b.any(dim=1)
            batch_idx = torch.arange(ego_feat.shape[0], device=own_tokens.device)
            matched_tok = own_tokens[batch_idx, match_idx]
            return torch.where(is_match.unsqueeze(-1), matched_tok, fallback_tok)
        return fallback_tok
    raise ValueError(
        f"Expected ego_slot_idx_or_feat ndim 1 or 2, got shape {tuple(ego_slot_idx_or_feat.shape)}"
    )


class _TeamValueNet(nn.Module):
    """Calibrated team outcome network V_team(s): win logit + TD/MC return head."""

    def __init__(self, config: SetIQLCriticConfig) -> None:
        super().__init__()
        self.detach_logit_repr = bool(config.v_team_detach_logit_repr)
        self.state_encoder = _StateEncoder(config)
        self.global_skip = nn.Linear(config.global_dim, 1)
        logit_drop = max(float(config.mlp_dropout), 0.25) if float(config.mlp_dropout) > 0.0 else 0.0
        self.v_logit_head = self._make_logit_head(config.hidden_dim, logit_drop)
        self.v_return_head = self._make_head(config.hidden_dim, config.mlp_dropout)

    @staticmethod
    def _make_logit_head(hidden_dim: int, mlp_dropout: float) -> nn.Sequential:
        proj_dim = max(32, hidden_dim // 4)
        drop = nn.Dropout(mlp_dropout) if mlp_dropout > 0.0 else nn.Identity()
        return nn.Sequential(
            drop,
            nn.Linear(hidden_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.SiLU(),
            drop,
            nn.Linear(proj_dim, 1),
        )

    @staticmethod
    def _make_head(hidden_dim: int, mlp_dropout: float) -> nn.Sequential:
        drop = nn.Dropout(mlp_dropout) if mlp_dropout > 0.0 else nn.Identity()
        return nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            drop,
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward_all(
        self,
        own_team: torch.Tensor,
        own_mask: torch.Tensor,
        opp_team: torch.Tensor,
        opp_mask: torch.Tensor,
        global_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        state_repr, _ = self.state_encoder(own_team, own_mask, opp_team, opp_mask, global_state)
        clean_g = _clean_float_tensor(global_state)
        logit_repr = state_repr.detach() if self.detach_logit_repr else state_repr
        v_logit = self.v_logit_head(logit_repr).squeeze(-1) + self.global_skip(clean_g).squeeze(-1)
        v_ret = self.v_return_head(state_repr).squeeze(-1)
        return v_logit, v_ret

    def forward(
        self,
        own_team: torch.Tensor,
        own_mask: torch.Tensor,
        opp_team: torch.Tensor,
        opp_mask: torch.Tensor,
        global_state: torch.Tensor,
    ) -> torch.Tensor:
        v_logit, _ = self.forward_all(own_team, own_mask, opp_team, opp_mask, global_state)
        return v_logit


_ValueNet = _TeamValueNet


class _EgoValueNet(nn.Module):
    """Ego-conditioned state-value network V_ego(s, ego[, h_t])."""

    def __init__(self, config: SetIQLCriticConfig) -> None:
        super().__init__()
        self.state_encoder = _StateEncoder(config)
        self.ego_norm = nn.LayerNorm(config.hidden_dim)
        self.history_dim = int(config.history_dim)
        if self.history_dim > 0:
            self.history_norm: nn.Module | None = nn.LayerNorm(self.history_dim)
            h_out = nn.Linear(config.hidden_dim, 2 * config.hidden_dim)
            nn.init.zeros_(h_out.weight)
            nn.init.zeros_(h_out.bias)
            self.history_proj: nn.Module | None = nn.Sequential(
                nn.Linear(self.history_dim, config.hidden_dim),
                nn.SiLU(),
                h_out,
            )
        else:
            self.history_norm = None
            self.history_proj = None
        drop = nn.Dropout(config.mlp_dropout) if config.mlp_dropout > 0.0 else nn.Identity()
        self.v_head = nn.Sequential(
            nn.Linear(2 * config.hidden_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.SiLU(),
            drop,
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.SiLU(),
            nn.Linear(config.hidden_dim, 1),
        )

    def forward(
        self,
        own_team: torch.Tensor,
        own_mask: torch.Tensor,
        opp_team: torch.Tensor,
        opp_mask: torch.Tensor,
        global_state: torch.Tensor,
        ego_slot_idx_or_feat: torch.Tensor,
        history_feat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        state_repr, own_tokens = self.state_encoder(
            own_team, own_mask, opp_team, opp_mask, global_state
        )
        ego_token = _extract_ego_token(
            self.state_encoder, own_team, own_mask, own_tokens, ego_slot_idx_or_feat
        )
        ctx = torch.cat([state_repr, self.ego_norm(ego_token)], dim=-1)
        if (
            self.history_proj is not None
            and self.history_norm is not None
            and history_feat is not None
        ):
            h_clean = _clean_float_tensor(history_feat).to(dtype=ctx.dtype)
            ctx = ctx + self.history_proj(self.history_norm(h_clean))
        return self.v_head(ctx).squeeze(-1)


class _DuelingFiLMQHead(nn.Module):
    """Dueling B(s, ego) + A(s, ego, a) head with FiLM and Hadamard action fusion."""

    def __init__(self, hidden_dim: int, action_emb_dim: int, mlp_dropout: float) -> None:
        super().__init__()
        ctx_dim = 2 * hidden_dim
        drop_b = nn.Dropout(mlp_dropout) if mlp_dropout > 0.0 else nn.Identity()
        self.b_head = nn.Sequential(
            nn.Linear(ctx_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            drop_b,
            nn.Linear(hidden_dim, 1),
        )
        self.ctx_proj = nn.Sequential(
            nn.Linear(ctx_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.act_proj = nn.Sequential(
            nn.Linear(action_emb_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.film = nn.Linear(action_emb_dim, 2 * hidden_dim)
        drop_a = nn.Dropout(mlp_dropout) if mlp_dropout > 0.0 else nn.Identity()
        self.a_head = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            drop_a,
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, ctx: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        baseline = self.b_head(ctx).squeeze(-1)
        ctx_h = self.ctx_proj(ctx)
        act_h = self.act_proj(act_emb)
        gamma_a, beta_a = self.film(act_emb).chunk(2, dim=-1)
        film_h = ctx_h * (1.0 + gamma_a) + beta_a
        inter_h = ctx_h * act_h
        adv = self.a_head(torch.cat([film_h, inter_h, act_h], dim=-1)).squeeze(-1)
        return baseline + adv


class _TwinQNet(nn.Module):
    """Action-value dueling twin networks Q1(s, ego, a), Q2(s, ego, a)."""

    def __init__(self, config: SetIQLCriticConfig) -> None:
        super().__init__()
        self.state_encoder = _StateEncoder(config)
        self.ego_norm = nn.LayerNorm(config.hidden_dim)
        self.action_encoder = _ActionEncoder(config)
        self.q1_head = _DuelingFiLMQHead(
            config.hidden_dim, config.action_emb_dim, config.mlp_dropout
        )
        self.q2_head = _DuelingFiLMQHead(
            config.hidden_dim, config.action_emb_dim, config.mlp_dropout
        )

    def forward(
        self,
        own_team: torch.Tensor,
        own_mask: torch.Tensor,
        opp_team: torch.Tensor,
        opp_mask: torch.Tensor,
        global_state: torch.Tensor,
        ego_slot_idx_or_feat: torch.Tensor,
        ego_action: torch.Tensor | dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        state_repr, own_tokens = self.state_encoder(
            own_team, own_mask, opp_team, opp_mask, global_state
        )
        act_emb = self.action_encoder(ego_action)
        ego_token = _extract_ego_token(
            self.state_encoder, own_team, own_mask, own_tokens, ego_slot_idx_or_feat
        )
        ctx = torch.cat([state_repr, self.ego_norm(ego_token)], dim=-1)
        q1 = self.q1_head(ctx, act_emb)
        q2 = self.q2_head(ctx, act_emb)
        return q1, q2


class SetIQLCritic(nn.Module):
    """Privileged 10-player IQL critic with calibrated V_team, ego-conditioned V_ego, and twin Q_ego."""

    def __init__(self, config: SetIQLCriticConfig | None = None) -> None:
        super().__init__()
        cfg = config or SetIQLCriticConfig()
        if cfg.hidden_dim % cfg.num_heads != 0:
            raise ValueError(
                f"hidden_dim ({cfg.hidden_dim}) must be divisible by num_heads ({cfg.num_heads})"
            )
        if not (0.0 < cfg.tau < 1.0):
            raise ValueError(f"tau must be in (0, 1), got {cfg.tau}")
        if not (0.0 < cfg.tau_ego < 1.0):
            raise ValueError(f"tau_ego must be in (0, 1), got {cfg.tau_ego}")
        if cfg.n_step < 1:
            raise ValueError(f"n_step must be >= 1, got {cfg.n_step}")
        if not (0.0 <= cfg.gamma < 1.0):
            raise ValueError(f"gamma must be in [0, 1), got {cfg.gamma}")
        if not (0.0 < cfg.polyak_tau <= 1.0):
            raise ValueError(f"polyak_tau must be in (0, 1], got {cfg.polyak_tau}")
        if cfg.num_set_layers < 1:
            raise ValueError(f"num_set_layers must be >= 1, got {cfg.num_set_layers}")
        if cfg.v_team_loss_weight < 0.0:
            raise ValueError(f"v_team_loss_weight must be >= 0, got {cfg.v_team_loss_weight}")
        if cfg.v_team_bce_weight < 0.0:
            raise ValueError(f"v_team_bce_weight must be >= 0, got {cfg.v_team_bce_weight}")
        if not (0.0 <= cfg.v_team_label_smoothing < 1.0):
            raise ValueError(
                f"v_team_label_smoothing must be in [0, 1), got {cfg.v_team_label_smoothing}"
            )
        if not (0.0 <= cfg.v_team_td_weight <= 1.0):
            raise ValueError(f"v_team_td_weight must be in [0, 1], got {cfg.v_team_td_weight}")
        if cfg.team_return_loss_weight < 0.0:
            raise ValueError(
                f"team_return_loss_weight must be >= 0, got {cfg.team_return_loss_weight}"
            )
        if cfg.v_ego_loss_weight < 0.0:
            raise ValueError(f"v_ego_loss_weight must be >= 0, got {cfg.v_ego_loss_weight}")
        if cfg.ood_action_reg < 0.0:
            raise ValueError(f"ood_action_reg must be >= 0, got {cfg.ood_action_reg}")

        self.config = cfg
        self.v_net = _TeamValueNet(cfg)
        self.target_v_net = copy.deepcopy(self.v_net)
        self.target_v_net.eval()
        for param in self.target_v_net.parameters():
            param.requires_grad_(False)
        self.v_ego_net = _EgoValueNet(cfg)
        self.q_net = _TwinQNet(cfg)
        self.target_q_net = copy.deepcopy(self.q_net)
        self.target_q_net.eval()
        for param in self.target_q_net.parameters():
            param.requires_grad_(False)

    def train(self, mode: bool = True) -> SetIQLCritic:
        super().train(mode)
        self.target_v_net.eval()
        self.target_q_net.eval()
        return self

    def value_logits(
        self,
        own_team: torch.Tensor,
        own_mask: torch.Tensor,
        opp_team: torch.Tensor,
        opp_mask: torch.Tensor,
        global_state: torch.Tensor,
    ) -> torch.Tensor:
        return self.v_net(own_team, own_mask, opp_team, opp_mask, global_state)

    def value(
        self,
        own_team: torch.Tensor,
        own_mask: torch.Tensor,
        opp_team: torch.Tensor,
        opp_mask: torch.Tensor,
        global_state: torch.Tensor,
    ) -> torch.Tensor:
        return torch.sigmoid(
            self.value_logits(own_team, own_mask, opp_team, opp_mask, global_state)
        )

    def team_return(
        self,
        own_team: torch.Tensor,
        own_mask: torch.Tensor,
        opp_team: torch.Tensor,
        opp_mask: torch.Tensor,
        global_state: torch.Tensor,
    ) -> torch.Tensor:
        if hasattr(self.v_net, "forward_all"):
            _, v_ret = self.v_net.forward_all(
                own_team, own_mask, opp_team, opp_mask, global_state
            )
            return v_ret
        return self.v_net(own_team, own_mask, opp_team, opp_mask, global_state)

    def ego_value(
        self,
        own_team: torch.Tensor,
        own_mask: torch.Tensor,
        opp_team: torch.Tensor,
        opp_mask: torch.Tensor,
        global_state: torch.Tensor,
        ego_slot_idx_or_feat: torch.Tensor,
        history_feat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.v_ego_net(
            own_team,
            own_mask,
            opp_team,
            opp_mask,
            global_state,
            ego_slot_idx_or_feat,
            history_feat=history_feat,
        )

    def q_values(
        self,
        own_team: torch.Tensor,
        own_mask: torch.Tensor,
        opp_team: torch.Tensor,
        opp_mask: torch.Tensor,
        global_state: torch.Tensor,
        ego_slot_idx_or_feat: torch.Tensor,
        ego_action: torch.Tensor | dict[str, torch.Tensor],
        *,
        use_target: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        net = self.target_q_net if use_target else self.q_net
        return net(
            own_team,
            own_mask,
            opp_team,
            opp_mask,
            global_state,
            ego_slot_idx_or_feat,
            ego_action,
        )

    @torch.no_grad()
    def target_q_values(
        self,
        own_team: torch.Tensor,
        own_mask: torch.Tensor,
        opp_team: torch.Tensor,
        opp_mask: torch.Tensor,
        global_state: torch.Tensor,
        ego_slot_idx_or_feat: torch.Tensor,
        ego_action: torch.Tensor | dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.q_values(
            own_team,
            own_mask,
            opp_team,
            opp_mask,
            global_state,
            ego_slot_idx_or_feat,
            ego_action,
            use_target=True,
        )

    def advantage(
        self,
        own_team: torch.Tensor,
        own_mask: torch.Tensor,
        opp_team: torch.Tensor,
        opp_mask: torch.Tensor,
        global_state: torch.Tensor,
        ego_slot_idx_or_feat: torch.Tensor,
        ego_action: torch.Tensor | dict[str, torch.Tensor],
        *,
        use_target: bool = True,
    ) -> torch.Tensor:
        q1, q2 = self.q_values(
            own_team,
            own_mask,
            opp_team,
            opp_mask,
            global_state,
            ego_slot_idx_or_feat,
            ego_action,
            use_target=use_target,
        )
        v_ego = self.ego_value(
            own_team, own_mask, opp_team, opp_mask, global_state, ego_slot_idx_or_feat
        )
        return torch.minimum(q1, q2) - v_ego

    @torch.no_grad()
    def update_target(self, polyak_tau: float | None = None) -> None:
        alpha = self.config.polyak_tau if polyak_tau is None else float(polyak_tau)
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"polyak_tau must be in (0, 1], got {alpha}")
        for p_tgt, p_online in zip(
            self.target_q_net.parameters(), self.q_net.parameters(), strict=True
        ):
            p_tgt.lerp_(p_online, alpha)
        for b_tgt, b_online in zip(
            self.target_q_net.buffers(), self.q_net.buffers(), strict=True
        ):
            b_tgt.copy_(b_online)
        for p_tgt, p_online in zip(
            self.target_v_net.parameters(), self.v_net.parameters(), strict=True
        ):
            p_tgt.lerp_(p_online, alpha)
        for b_tgt, b_online in zip(
            self.target_v_net.buffers(), self.v_net.buffers(), strict=True
        ):
            b_tgt.copy_(b_online)


def expectile_loss(diff: torch.Tensor, tau: float) -> torch.Tensor:
    """Elementwise asymmetric L2 expectile loss: |tau - 1_{diff < 0}| * diff^2."""
    if not (0.0 < tau < 1.0):
        raise ValueError(f"tau must be in (0, 1), got {tau}")
    diff_f = diff.to(dtype=torch.float32)
    tau_pos = diff_f.new_full((), float(tau))
    tau_neg = diff_f.new_full((), float(1.0 - tau))
    weight = torch.where(diff_f > 0.0, tau_pos, tau_neg)
    return weight * diff_f.pow(2)


def _extract_ego_slot(batch: dict[str, Any]) -> torch.Tensor:
    for key in ("ego_slot", "ego_slot_idx", "ego_slot_feat"):
        if key in batch and batch[key] is not None:
            return batch[key]
    raise KeyError("Batch must contain one of 'ego_slot', 'ego_slot_idx', or 'ego_slot_feat'")


def _permute_ego_action(
    ego_action: torch.Tensor | dict[str, torch.Tensor], perm: torch.Tensor
) -> torch.Tensor | dict[str, torch.Tensor]:
    if isinstance(ego_action, dict):
        return {k: v[perm].detach() for k, v in ego_action.items()}
    return ego_action[perm].detach()


def iql_losses(
    critic: SetIQLCritic,
    batch: dict[str, Any],
    *,
    tau: float | None = None,
    tau_ego: float | None = None,
    gamma: float | None = None,
) -> dict[str, torch.Tensor]:
    """Compute calibrated V_team loss, n-step ego Bellman Q loss, V_ego expectile loss, and OOD action reg."""
    eff_tau = critic.config.tau if tau is None else float(tau)
    eff_tau_ego = critic.config.tau_ego if tau_ego is None else float(tau_ego)
    eff_gamma = critic.config.gamma if gamma is None else float(gamma)
    if not (0.0 < eff_tau < 1.0):
        raise ValueError(f"tau must be in (0, 1), got {eff_tau}")
    if not (0.0 < eff_tau_ego < 1.0):
        raise ValueError(f"tau_ego must be in (0, 1), got {eff_tau_ego}")
    if not (0.0 <= eff_gamma < 1.0):
        raise ValueError(f"gamma must be in [0, 1), got {eff_gamma}")

    own_team = batch["own_team"]
    own_mask = batch["own_mask"]
    opp_team = batch["opp_team"]
    opp_mask = batch["opp_mask"]
    global_state = batch["global_state"]
    ego_slot = _extract_ego_slot(batch)
    ego_action = batch["ego_action"]

    reward = batch["reward"].to(dtype=torch.float32)
    done = batch["done"].to(dtype=torch.float32)
    if "valid_mask" in batch and batch["valid_mask"] is not None:
        valid_mask = batch["valid_mask"].to(dtype=torch.float32)
    else:
        valid_mask = torch.ones_like(reward, dtype=torch.float32)
    if "has_ego_action" in batch and batch["has_ego_action"] is not None:
        has_ego = (batch["has_ego_action"].to(dtype=torch.float32) > 0.5).to(dtype=torch.float32)
    else:
        has_ego = (valid_mask > 0.5).to(dtype=torch.float32)

    q_mask = valid_mask * has_ego
    q_denom = q_mask.sum().clamp_min(1.0)

    nstep_reward = (
        batch["nstep_reward"].to(dtype=torch.float32)
        if ("nstep_reward" in batch and batch["nstep_reward"] is not None)
        else reward
    )
    done_n = (
        batch["done_n"].to(dtype=torch.float32)
        if ("done_n" in batch and batch["done_n"] is not None)
        else done
    )
    nstep_discount = (
        batch["nstep_discount"].to(dtype=torch.float32)
        if ("nstep_discount" in batch and batch["nstep_discount"] is not None)
        else torch.full_like(done_n, eff_gamma)
    )

    next_n_own_team = (
        batch["next_n_own_team"]
        if ("next_n_own_team" in batch and batch["next_n_own_team"] is not None)
        else batch["next_own_team"]
    )
    next_n_own_mask = (
        batch["next_n_own_mask"]
        if ("next_n_own_mask" in batch and batch["next_n_own_mask"] is not None)
        else batch["next_own_mask"]
    )
    next_n_opp_team = (
        batch["next_n_opp_team"]
        if ("next_n_opp_team" in batch and batch["next_n_opp_team"] is not None)
        else batch["next_opp_team"]
    )
    next_n_opp_mask = (
        batch["next_n_opp_mask"]
        if ("next_n_opp_mask" in batch and batch["next_n_opp_mask"] is not None)
        else batch["next_opp_mask"]
    )
    next_n_global_state = (
        batch["next_n_global_state"]
        if ("next_n_global_state" in batch and batch["next_n_global_state"] is not None)
        else batch["next_global_state"]
    )

    if "own_team_won" in batch and batch["own_team_won"] is not None:
        own_team_won = batch["own_team_won"].to(dtype=torch.float32)
    elif "ct_win" in batch and batch["ct_win"] is not None:
        ct_w = batch["ct_win"].to(dtype=torch.float32)
        if "own_is_ct" in batch and batch["own_is_ct"] is not None:
            is_ct_f = batch["own_is_ct"].to(dtype=torch.float32) > 0.5
            own_team_won = torch.where(is_ct_f, ct_w, 1.0 - ct_w)
        else:
            own_team_won = ct_w
    else:
        own_team_won = (reward > 0.0).to(dtype=torch.float32)

    if "team_mc_return" in batch and batch["team_mc_return"] is not None:
        g_team = batch["team_mc_return"].to(dtype=torch.float32)
    elif "g_team" in batch and batch["g_team"] is not None:
        g_team = batch["g_team"].to(dtype=torch.float32)
    else:
        g_team = reward

    team_nstep_reward = (
        batch["team_nstep_return"].to(dtype=torch.float32)
        if ("team_nstep_return" in batch and batch["team_nstep_return"] is not None)
        else reward
    )
    done_team_n = (
        batch["done_team_n"].to(dtype=torch.float32)
        if ("done_team_n" in batch and batch["done_team_n"] is not None)
        else done
    )

    if "team_step_weight" in batch and batch["team_step_weight"] is not None:
        team_step_weight = batch["team_step_weight"].to(dtype=torch.float32)
    else:
        team_step_weight = torch.ones_like(reward, dtype=torch.float32)
    w_team = valid_mask * team_step_weight
    w_team_denom = w_team.sum().clamp_min(1.0)

    with torch.no_grad():
        tq1, tq2 = critic.target_q_values(
            own_team, own_mask, opp_team, opp_mask, global_state, ego_slot, ego_action
        )
        q_target_min = torch.minimum(tq1, tq2)
        next_v_ego = critic.ego_value(
            next_n_own_team,
            next_n_own_mask,
            next_n_opp_team,
            next_n_opp_mask,
            next_n_global_state,
            ego_slot,
        )
        bellman_target = nstep_reward + nstep_discount * (1.0 - done_n) * next_v_ego
        if hasattr(critic.target_v_net, "forward_all"):
            _, next_v_team_ret = critic.target_v_net.forward_all(
                next_n_own_team,
                next_n_own_mask,
                next_n_opp_team,
                next_n_opp_mask,
                next_n_global_state,
            )
        else:
            next_v_team_ret = critic.target_v_net(
                next_n_own_team,
                next_n_own_mask,
                next_n_opp_team,
                next_n_opp_mask,
                next_n_global_state,
            )
        team_td_target = (
            team_nstep_reward + nstep_discount * (1.0 - done_team_n) * next_v_team_ret
        )

    if hasattr(critic.v_net, "forward_all"):
        v_team_logit, v_team_ret = critic.v_net.forward_all(
            own_team, own_mask, opp_team, opp_mask, global_state
        )
    else:
        v_team_logit = critic.value_logits(own_team, own_mask, opp_team, opp_mask, global_state)
        v_team_ret = v_team_logit

    v_ego = critic.ego_value(
        own_team, own_mask, opp_team, opp_mask, global_state, ego_slot
    )
    q1, q2 = critic.q_values(
        own_team,
        own_mask,
        opp_team,
        opp_mask,
        global_state,
        ego_slot,
        ego_action,
        use_target=False,
    )

    eps = float(critic.config.v_team_label_smoothing)
    smooth_won = own_team_won * (1.0 - eps) + 0.5 * eps
    v_team_bce_loss = (
        F.binary_cross_entropy_with_logits(v_team_logit, smooth_won, reduction="none") * w_team
    ).sum() / w_team_denom
    td_w = float(critic.config.v_team_td_weight)
    v_team_ret_td_loss = ((v_team_ret - team_td_target).pow(2) * w_team).sum() / w_team_denom
    v_team_ret_mc_loss = ((v_team_ret - g_team).pow(2) * w_team).sum() / w_team_denom
    v_team_ret_loss = td_w * v_team_ret_td_loss + (1.0 - td_w) * v_team_ret_mc_loss
    v_team_loss = (
        float(critic.config.v_team_bce_weight) * v_team_bce_loss
        + float(critic.config.team_return_loss_weight) * v_team_ret_loss
    )

    q1_loss = ((q1 - bellman_target).pow(2) * q_mask).sum() / q_denom
    q2_loss = ((q2 - bellman_target).pow(2) * q_mask).sum() / q_denom
    q_loss = 0.5 * (q1_loss + q2_loss)
    v_ego_loss = (expectile_loss(q_target_min - v_ego, eff_tau_ego) * q_mask).sum() / q_denom

    ood_reg_w = float(critic.config.ood_action_reg)
    if ood_reg_w > 0.0 and own_team.shape[0] > 1:
        perm = torch.randperm(own_team.shape[0], device=own_team.device)
        perm_action = _permute_ego_action(ego_action, perm)
        sq1, sq2 = critic.q_values(
            own_team,
            own_mask,
            opp_team,
            opp_mask,
            global_state,
            ego_slot,
            perm_action,
            use_target=False,
        )
        v_ego_det = v_ego.detach()
        ood_loss = (
            0.5 * (((sq1 - v_ego_det).pow(2) + (sq2 - v_ego_det).pow(2)) * q_mask).sum() / q_denom
        )
    else:
        ood_loss = q_loss.new_zeros(())

    total_loss = (
        float(critic.config.v_team_loss_weight) * v_team_loss
        + float(critic.config.v_ego_loss_weight) * v_ego_loss
        + q_loss
        + ood_reg_w * ood_loss
    )
    v_loss = v_team_loss + v_ego_loss

    v_team_prob_mean = (torch.sigmoid(v_team_logit.detach()) * w_team).sum() / w_team_denom
    v_ego_mean = (v_ego.detach() * q_mask).sum() / q_denom
    adv = (q_target_min - v_ego).detach()
    adv_mean = (adv * q_mask).sum() / q_denom
    adv_var = (((adv - adv_mean).pow(2)) * q_mask).sum() / q_denom
    adv_std = torch.sqrt(adv_var.clamp_min(0.0))
    q_mean = (0.5 * (q1.detach() + q2.detach()) * q_mask).sum() / q_denom

    return {
        "loss": total_loss,
        "v_loss": v_loss.detach(),
        "v_team_loss": v_team_loss.detach(),
        "v_team_bce_loss": v_team_bce_loss.detach(),
        "v_team_ret_loss": v_team_ret_loss.detach(),
        "v_ego_loss": v_ego_loss.detach(),
        "q_loss": q_loss.detach(),
        "q1_loss": q1_loss.detach(),
        "q2_loss": q2_loss.detach(),
        "ood_loss": ood_loss.detach(),
        "v_mean": v_team_prob_mean.detach(),
        "v_team_prob_mean": v_team_prob_mean.detach(),
        "v_ego_mean": v_ego_mean.detach(),
        "q_mean": q_mean.detach(),
        "adv_mean": adv_mean.detach(),
        "adv_std": adv_std.detach(),
    }
