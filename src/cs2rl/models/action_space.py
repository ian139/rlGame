"""Factorized discrete/continuous CS2 action space for policies and world models."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from cs2rl.data.schema import BUTTON_NAMES, NUM_BUTTONS

# Canonical CS2 weapon IDs covering all standard rifles, SMGs, shotguns, pistols, knives, and utility.
# Class 0 = no weapon switch (most frames).
CANONICAL_WEAPON_IDS: tuple[int, ...] = (
    0,    # no-op / keep current weapon
    7,    # ak47
    16,   # m4a1 / m4a4
    60,   # m4a1_silencer
    9,    # awp
    1,    # deagle
    4,    # glock
    61,   # usp_silencer
    32,   # hkp2000
    36,   # p250
    30,   # tec9
    3,    # fiveseven
    2,    # elite
    63,   # cz75a
    64,   # revolver
    10,   # famas
    13,   # galilar
    8,    # aug
    39,   # sg556
    17,   # mac10
    34,   # mp9
    33,   # mp7
    23,   # mp5sd
    24,   # ump45
    19,   # p90
    26,   # bizon
    40,   # ssg08
    25,   # xm1014
    27,   # mag7
    29,   # sawedoff
    35,   # nova
    28,   # negev
    14,   # m249
    31,   # taser
    42,   # knife (CT)
    59,   # knife_t
    43,   # flashbang
    44,   # hegrenade
    45,   # smokegrenade
    46,   # molotov
    48,   # incgrenade
    47,   # decoy
    49,   # c4
)
WEAPON_OTHER_CLASS: int = len(CANONICAL_WEAPON_IDS)
NUM_WEAPON_CLASSES: int = WEAPON_OTHER_CLASS + 1
_WEAPON_ID_TO_CLASS: dict[int, int] = {wid: idx for idx, wid in enumerate(CANONICAL_WEAPON_IDS)}

# Empirical capped pos_weight for the 12 CS2 buttons at 16 Hz (forward..use).
# Up-weights sparse combat/objective buttons (fire, rightclick, reload, use) while capping at 8.0.
DEFAULT_BUTTON_POS_WEIGHT: tuple[float, ...] = (
    1.0,  # forward
    1.5,  # back
    1.5,  # left
    1.5,  # right
    3.0,  # jump
    2.5,  # duck
    2.5,  # walk
    6.0,  # fire
    6.0,  # rightclick
    8.0,  # reload
    2.0,  # inspect
    8.0,  # use
)


def make_mu_law_bins(num_bins: int = 65, max_deg: float = 90.0, mu: float = 80.0) -> np.ndarray:
    """Build symmetric mu-law bin centers in degrees, dense near 0 for micro-aiming."""
    if num_bins < 3 or num_bins % 2 == 0:
        raise ValueError(f"num_bins must be odd and >= 3, got {num_bins}")
    u = np.linspace(-1.0, 1.0, num_bins, dtype=np.float32)
    centers = np.sign(u) * (np.expm1(np.abs(u) * np.log1p(mu)) / mu) * max_deg
    centers[num_bins // 2] = 0.0
    return centers.astype(np.float32)


def hl_gauss_aim_targets(
    delta_deg: torch.Tensor,
    *,
    num_bins: int = 65,
    max_deg: float = 90.0,
    mu: float = 80.0,
    sigma_bins: float = 0.75,
) -> torch.Tensor:
    """Histogram-loss Gaussian (HL-Gauss) target distribution in mu-law bin-index space.

    Maps continuous angle `delta_deg` `(...,)` via inverse mu-law to continuous bin coordinate
    `c in [0, num_bins - 1]` and integrates `Normal(c, sigma_bins)` across unit bin intervals
    `[-inf, 0.5, 1.5, ..., num_bins - 1.5, +inf]` so target probabilities always sum to `1.0`.
    """
    if num_bins < 3 or num_bins % 2 == 0:
        raise ValueError(f"num_bins must be odd and >= 3, got {num_bins}")
    if sigma_bins <= 0.0:
        raise ValueError(f"sigma_bins must be > 0, got {sigma_bins}")
    clamped = torch.nan_to_num(delta_deg.float(), nan=0.0).clamp(-float(max_deg), float(max_deg))
    u = torch.sign(clamped) * torch.log1p(float(mu) * (clamped.abs() / float(max_deg))) / math.log1p(
        float(mu)
    )
    c = 0.5 * (u + 1.0) * float(num_bins - 1)
    interior_edges = torch.arange(
        0.5,
        float(num_bins - 1),
        1.0,
        device=clamped.device,
        dtype=torch.float32,
    )
    inv_denom = 1.0 / (float(sigma_bins) * math.sqrt(2.0))
    cdf = 0.5 * (1.0 + torch.erf((interior_edges - c.unsqueeze(-1)) * inv_denom))
    return torch.cat(
        (cdf[..., :1], cdf[..., 1:] - cdf[..., :-1], 1.0 - cdf[..., -1:]),
        dim=-1,
    ).clamp_min(0.0)


def hl_gauss_aim_cross_entropy(
    logits: torch.Tensor,
    delta_deg: torch.Tensor,
    *,
    num_bins: int = 65,
    max_deg: float = 90.0,
    mu: float = 80.0,
    sigma_bins: float = 0.75,
) -> torch.Tensor:
    """Per-element HL-Gauss cross-entropy `-(p_target * log_softmax(logits)).sum(-1)`."""
    targets = hl_gauss_aim_targets(
        delta_deg,
        num_bins=num_bins,
        max_deg=max_deg,
        mu=mu,
        sigma_bins=sigma_bins,
    )
    log_probs = F.log_softmax(logits.float(), dim=-1)
    return -(targets * log_probs).sum(dim=-1)


@dataclass(frozen=True)
class ActionSpaceConfig:
    """Empirically tuned 16 Hz discrete action space.

    `max_yaw_deg=90.0, mu=80.0` cuts 16 Hz yaw MAE by 39.4% and clipping 102x (0.0070%)
    compared to `45.0, 40.0` while preserving ~0.03 deg micro-aiming resolution near 0.
    For 8 Hz Stage 3 world models, pass continuous `(delta_pitch, delta_yaw)` directly.
    """

    pitch_bins: int = 65
    yaw_bins: int = 65
    max_pitch_deg: float = 30.0
    max_yaw_deg: float = 90.0
    mu_pitch: float = 40.0
    mu_yaw: float = 80.0
    num_buttons: int = NUM_BUTTONS
    num_weapon_classes: int = NUM_WEAPON_CLASSES


class ActionSpace:
    """Factorized CS2 action encoder/decoder shared by Track 1 policies and Track 2 world models."""

    def __init__(self, config: ActionSpaceConfig | None = None):
        self.config = config or ActionSpaceConfig()
        self.pitch_centers = make_mu_law_bins(
            self.config.pitch_bins, self.config.max_pitch_deg, self.config.mu_pitch
        )
        self.yaw_centers = make_mu_law_bins(
            self.config.yaw_bins, self.config.max_yaw_deg, self.config.mu_yaw
        )
        self.pitch_edges = 0.5 * (self.pitch_centers[:-1] + self.pitch_centers[1:])
        self.yaw_edges = 0.5 * (self.yaw_centers[:-1] + self.yaw_centers[1:])
        self.button_names = BUTTON_NAMES

    def quantize_pitch(self, delta_pitch: np.ndarray) -> np.ndarray:
        vals = np.clip(
            np.nan_to_num(np.asarray(delta_pitch, dtype=np.float32), nan=0.0),
            -self.config.max_pitch_deg,
            self.config.max_pitch_deg,
        )
        return np.searchsorted(self.pitch_edges, vals).astype(np.int64)

    def quantize_yaw(self, delta_yaw: np.ndarray) -> np.ndarray:
        vals = np.clip(
            np.nan_to_num(np.asarray(delta_yaw, dtype=np.float32), nan=0.0),
            -self.config.max_yaw_deg,
            self.config.max_yaw_deg,
        )
        return np.searchsorted(self.yaw_edges, vals).astype(np.int64)

    def dequantize_pitch(self, bin_idx: np.ndarray) -> np.ndarray:
        idx = np.clip(np.asarray(bin_idx, dtype=np.int64), 0, self.config.pitch_bins - 1)
        return self.pitch_centers[idx]

    def dequantize_yaw(self, bin_idx: np.ndarray) -> np.ndarray:
        idx = np.clip(np.asarray(bin_idx, dtype=np.int64), 0, self.config.yaw_bins - 1)
        return self.yaw_centers[idx]

    @staticmethod
    def encode_weapon_select(weapon_ids: np.ndarray) -> np.ndarray:
        arr = np.asarray(weapon_ids, dtype=np.int64)
        out = np.full(arr.shape, WEAPON_OTHER_CLASS, dtype=np.int64)
        for wid, cls in _WEAPON_ID_TO_CLASS.items():
            out[arr == wid] = cls
        # Map custom knife skin IDs (500..530) to the standard knife class.
        knife_cls = _WEAPON_ID_TO_CLASS[42]
        out[(arr >= 500) & (arr <= 530)] = knife_cls
        return out

    @staticmethod
    def decode_weapon_select(weapon_cls: np.ndarray) -> np.ndarray:
        arr = np.asarray(weapon_cls, dtype=np.int64)
        lut = np.array((*CANONICAL_WEAPON_IDS, 0), dtype=np.uint16)
        return lut[np.clip(arr, 0, len(lut) - 1)]

    def encode_batch(
        self,
        delta_pitch: np.ndarray,
        delta_yaw: np.ndarray,
        buttons: np.ndarray,
        weapon_select: np.ndarray,
    ) -> dict[str, np.ndarray]:
        return {
            "pitch_bin": self.quantize_pitch(delta_pitch),
            "yaw_bin": self.quantize_yaw(delta_yaw),
            "buttons": np.asarray(buttons, dtype=np.float32),
            "weapon_class": self.encode_weapon_select(weapon_select),
        }

    def decode_batch(
        self,
        pitch_bin: np.ndarray,
        yaw_bin: np.ndarray,
        buttons_probs: np.ndarray,
        weapon_class: np.ndarray,
        button_threshold: float = 0.5,
    ) -> dict[str, np.ndarray]:
        return {
            "delta_pitch": self.dequantize_pitch(pitch_bin),
            "delta_yaw": self.dequantize_yaw(yaw_bin),
            "buttons": (np.asarray(buttons_probs) >= button_threshold).astype(np.float32),
            "weapon_select": self.decode_weapon_select(weapon_class),
        }

    def default_button_pos_weight(self, device: torch.device | str = "cpu") -> torch.Tensor:
        return torch.tensor(DEFAULT_BUTTON_POS_WEIGHT, dtype=torch.float32, device=device)

    def compute_loss(
        self,
        preds: dict[str, torch.Tensor],
        targets: dict[str, torch.Tensor],
        valid_mask: torch.Tensor,
        sample_weights: torch.Tensor | None = None,
        button_pos_weight: torch.Tensor | None = None,
        weapon_noop_weight: float = 0.25,
        max_sample_weight: float = 20.0,
        bc_anchor_alpha: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        """Compute masked, optionally advantage-weighted multi-head action loss.

        Supports:
        - Capped `button_pos_weight` (defaults to `DEFAULT_BUTTON_POS_WEIGHT` if not provided).
        - Clipped AWR `sample_weights` (`[0, max_sample_weight]`) with effective sample size (ESS).
        - Optional unweighted BC anchor `(1 - alpha) * L_AWR + alpha * L_BC` for offline RL stability.
        """
        mask = valid_mask.to(dtype=torch.float32)
        if button_pos_weight is None:
            pos_w = self.default_button_pos_weight(device=preds["button_logits"].device).to(
                dtype=preds["button_logits"].dtype
            )
        else:
            pos_w = button_pos_weight.to(device=preds["button_logits"].device, dtype=preds["button_logits"].dtype)

        pitch_raw = F.cross_entropy(
            preds["pitch_logits"].reshape(-1, self.config.pitch_bins),
            targets["pitch_bin"].reshape(-1).long(),
            reduction="none",
        ).reshape(mask.shape)
        yaw_raw = F.cross_entropy(
            preds["yaw_logits"].reshape(-1, self.config.yaw_bins),
            targets["yaw_bin"].reshape(-1).long(),
            reduction="none",
        ).reshape(mask.shape)
        btn_raw = F.binary_cross_entropy_with_logits(
            preds["button_logits"],
            targets["buttons"].to(dtype=preds["button_logits"].dtype),
            pos_weight=pos_w,
            reduction="none",
        ).mean(dim=-1)

        weapon_cls_weights = torch.ones(
            self.config.num_weapon_classes,
            device=preds["weapon_logits"].device,
            dtype=preds["weapon_logits"].dtype,
        )
        weapon_cls_weights[0] = weapon_noop_weight
        weapon_raw = F.cross_entropy(
            preds["weapon_logits"].reshape(-1, self.config.num_weapon_classes),
            targets["weapon_class"].reshape(-1).long(),
            weight=weapon_cls_weights,
            reduction="none",
        ).reshape(mask.shape)

        per_step = pitch_raw + yaw_raw + 2.0 * btn_raw + 0.5 * weapon_raw

        mask_denom = mask.sum().clamp_min(1.0)
        if sample_weights is not None:
            clipped_w = sample_weights.to(dtype=torch.float32).clamp(min=0.0, max=max_sample_weight)
            weights = mask * clipped_w
            denom = weights.sum().clamp_min(1.0)
            # Effective sample size ratio in (0, 1] over valid frames: (sum w)^2 / (N_valid * sum w^2).
            ess = (weights.sum().pow(2) / (weights.pow(2).sum().clamp_min(1e-8))) / mask_denom
            awr_loss = (per_step * weights).sum() / denom
            if bc_anchor_alpha > 0.0:
                bc_loss = (per_step * mask).sum() / mask_denom
                total = (1.0 - bc_anchor_alpha) * awr_loss + bc_anchor_alpha * bc_loss
            else:
                total = awr_loss
        else:
            weights = mask
            denom = mask_denom
            ess = torch.tensor(1.0, device=mask.device)
            total = (per_step * weights).sum() / denom

        return {
            "loss": total,
            "pitch_loss": ((pitch_raw * weights).sum() / denom).detach(),
            "yaw_loss": ((yaw_raw * weights).sum() / denom).detach(),
            "button_loss": ((btn_raw * weights).sum() / denom).detach(),
            "weapon_loss": ((weapon_raw * weights).sum() / denom).detach(),
            "ess_ratio": ess.detach(),
        }
