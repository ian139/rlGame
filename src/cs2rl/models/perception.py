"""Enemy perception ("eyes") for the eyes + brain architecture (stage 2).

From one RGB frame, detect up to `max_det` enemies and estimate, per enemy, the image position of its
aim point (converted to yaw/pitch offsets with the frame's own projection, so zoom is an input, not
something to infer), its distance and the aim point's height relative to the eye.

Design: the policy's DINOv2-S backbone (same `img_size`, so its fine-tuned weights load directly)
gives an 18 x 32 token grid (14 px cells, ~4.8 deg unscoped). A light conv decoder upsamples to a
36 x 64 grid and predicts per cell an enemy score (CenterNet-style), the sub-cell position of the aim
point, log distance and height. Targets: a Gaussian bump around each enemy's aim-point cell,
ignore zones around enemies whose visibility is ambiguous, offsets / distance / height regressed at
the cell holding the aim point.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import timm
import torch
import torch.nn.functional as F
from torch import nn

DIST_LOG_SCALE = 1000.0  # distances regressed as log(d / 1000 u)
HEIGHT_SCALE = 100.0


@dataclass
class PerceptionConfig:
    img_height: int = 252
    img_width: int = 448
    backbone: str = "vit_small_patch14_dinov2.lvd142m"
    pretrained: bool = False
    decoder_dim: int = 256
    upsample: int = 2
    max_det: int = 5
    gauss_sigma_cells: float = 1.0
    ignore_radius_cells: int = 2


class PerceptionNet(nn.Module):
    def __init__(self, cfg: PerceptionConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or PerceptionConfig()
        c = self.cfg
        self.backbone = timm.create_model(
            c.backbone, pretrained=c.pretrained, num_classes=0, img_size=(c.img_height, c.img_width)
        )
        self.num_prefix_tokens = int(getattr(self.backbone, "num_prefix_tokens", 1))
        dim = int(getattr(self.backbone, "num_features", 384))
        self.grid = tuple(int(v) for v in self.backbone.patch_embed.grid_size)  # (18, 32)
        mean = (self.backbone.default_cfg or {}).get("mean", (0.485, 0.456, 0.406))
        std = (self.backbone.default_cfg or {}).get("std", (0.229, 0.224, 0.225))
        self.register_buffer("rgb_mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("rgb_std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))
        d = c.decoder_dim
        self.decoder = nn.Sequential(
            nn.Conv2d(dim, d, 3, padding=1),
            nn.GELU(),
            nn.Upsample(scale_factor=c.upsample, mode="bilinear", align_corners=False),
            nn.Conv2d(d, d, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(d, d, 3, padding=1),
            nn.GELU(),
        )
        self.head_score = nn.Conv2d(d, 1, 1)
        self.head_offset = nn.Conv2d(d, 2, 1)
        self.head_dist = nn.Conv2d(d, 1, 1)
        self.head_height = nn.Conv2d(d, 1, 1)
        nn.init.constant_(self.head_score.bias, -4.6)  # prior ~1% of cells positive

    @property
    def out_grid(self) -> tuple[int, int]:
        return self.grid[0] * self.cfg.upsample, self.grid[1] * self.cfg.upsample

    def forward(self, rgb: torch.Tensor) -> dict[str, torch.Tensor]:
        """`rgb (N, 3, H, W)` uint8 or float in [0, 1] -> per-cell maps on the `out_grid`."""
        x = rgb.float() / 255.0 if not rgb.is_floating_point() else rgb.float()
        x = (x - self.rgb_mean) / self.rgb_std
        feats = self.backbone.forward_features(x)[:, self.num_prefix_tokens :, :]
        n, _, dim = feats.shape
        fmap = feats.transpose(1, 2).reshape(n, dim, self.grid[0], self.grid[1])
        h = self.decoder(fmap)
        return {
            "score": self.head_score(h)[:, 0],
            "offset": torch.sigmoid(self.head_offset(h)),
            "log_dist": self.head_dist(h)[:, 0],
            "height": self.head_height(h)[:, 0],
        }


def load_backbone_from_policy(net: PerceptionNet, policy_ckpt: str) -> int:
    """Copy `backbone.*` weights from a VisualActionPolicy checkpoint; returns tensors loaded."""
    payload = torch.load(policy_ckpt, map_location="cpu", weights_only=False)
    sd = {k[len("backbone.") :]: v for k, v in payload["model"].items() if k.startswith("backbone.")}
    missing, unexpected = net.backbone.load_state_dict(sd, strict=True)
    assert not missing and not unexpected
    return len(sd)


def angles_to_uv(yaw_deg, pitch_deg, p00, p11):
    """Aim offsets (yaw left +, pitch down +) -> normalized image coords (u right, v down)."""
    u = 0.5 - np.tan(np.radians(yaw_deg)) * p00 / 2.0
    v = 0.5 + np.tan(np.radians(pitch_deg)) * p11 / 2.0
    return u, v


def uv_to_angles(u, v, p00, p11):
    yaw = -np.degrees(np.arctan((2.0 * u - 1.0) / p00))
    pitch = np.degrees(np.arctan((2.0 * v - 1.0) / p11))
    return yaw, pitch


def build_targets(
    u: torch.Tensor,
    v: torch.Tensor,
    pos: torch.Tensor,
    ignore: torch.Tensor,
    dist: torch.Tensor,
    height: torch.Tensor,
    grid: tuple[int, int],
    sigma: float,
    ignore_radius: int,
) -> dict[str, torch.Tensor]:
    """Per frame `(N, S)` slot targets -> dense maps on `grid` (gh, gw)."""
    n, s = u.shape
    gh, gw = grid
    dev = u.device
    cx = (u.clamp(0, 1 - 1e-6) * gw)
    cy = (v.clamp(0, 1 - 1e-6) * gh)
    ix, iy = cx.floor().long(), cy.floor().long()
    ys = torch.arange(gh, device=dev).view(1, 1, gh, 1).float()
    xs = torch.arange(gw, device=dev).view(1, 1, 1, gw).float()
    d2 = (xs - ix.view(n, s, 1, 1).float()) ** 2 + (ys - iy.view(n, s, 1, 1).float()) ** 2
    bump = torch.exp(-d2 / (2 * sigma**2)) * pos.view(n, s, 1, 1).float()
    heat = bump.amax(dim=1)
    near = (d2 <= ignore_radius**2) & ignore.view(n, s, 1, 1)
    weight = (~near.any(dim=1)).float()
    weight = torch.maximum(weight, (heat > 0.5).float())  # never ignore a real positive's peak
    return {
        "heat": heat,
        "weight": weight,
        "ix": ix,
        "iy": iy,
        "off": torch.stack([cx - ix.float(), cy - iy.float()], dim=-1),
        "log_dist": torch.log(dist.clamp_min(1.0) / DIST_LOG_SCALE),
        "height": height / HEIGHT_SCALE,
        "pos": pos,
    }


def perception_loss(out: dict[str, torch.Tensor], tg: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    logits = out["score"].float()
    p = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
    heat, w = tg["heat"], tg["weight"]
    is_pos = heat >= 0.999
    pos_l = -((1 - p) ** 2) * torch.log(p) * is_pos
    neg_l = -((1 - heat) ** 4) * (p**2) * torch.log(1 - p) * (~is_pos)
    n_pos = is_pos.sum().clamp_min(1).float()
    focal = ((pos_l + neg_l) * w).sum() / n_pos

    pos = tg["pos"]
    b_idx, s_idx = torch.nonzero(pos, as_tuple=True)
    if len(b_idx):
        iy, ix = tg["iy"][b_idx, s_idx], tg["ix"][b_idx, s_idx]
        off_p = out["offset"][b_idx, :, iy, ix].float()
        off_l = F.l1_loss(off_p, tg["off"][b_idx, s_idx])
        dist_l = F.l1_loss(out["log_dist"][b_idx, iy, ix].float(), tg["log_dist"][b_idx, s_idx])
        h_l = F.l1_loss(out["height"][b_idx, iy, ix].float(), tg["height"][b_idx, s_idx])
    else:
        off_l = dist_l = h_l = logits.sum() * 0.0
    total = focal + off_l + 0.5 * dist_l + 0.25 * h_l
    return {"loss": total, "focal": focal, "offset": off_l, "log_dist": dist_l, "height": h_l}


def negative_loss(logits: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """Focal negative term only (target 0) over cells where `keep` is true, summed per frame and
    averaged over frames: for frames known to show no enemy outside an ignore mask (live chunks)."""
    p = torch.sigmoid(logits.float()).clamp(1e-4, 1 - 1e-4)
    neg_l = -(p**2) * torch.log(1 - p) * keep
    return neg_l.sum() / max(1, logits.shape[0])


def live_keep_mask(heatmap: np.ndarray, out_grid: tuple[int, int], dilate: int = 2) -> np.ndarray:
    """Cells of the model's `out_grid` that are safe negatives: away from the teacher's enemy heatmap
    (`heatmap (N, gh, gw)`, nearest-upsampled to the out grid, then dilated by `dilate` cells)."""
    n, gh, gw = heatmap.shape
    oh, ow = out_grid
    ry = (np.arange(oh) * gh // oh).clip(0, gh - 1)
    rx = (np.arange(ow) * gw // ow).clip(0, gw - 1)
    hot = heatmap[:, ry][:, :, rx] > 0.0
    pad = np.pad(hot, ((0, 0), (dilate, dilate), (dilate, dilate)))
    near = np.zeros_like(hot)
    for dy in range(2 * dilate + 1):
        for dx in range(2 * dilate + 1):
            near |= pad[:, dy : dy + oh, dx : dx + ow]
    return ~near


@torch.no_grad()
def decode(out: dict[str, torch.Tensor], max_det: int = 5, min_score: float = 0.05) -> list[dict[str, np.ndarray]]:
    """Peaks -> per frame arrays `score, u, v, dist, height` (up to `max_det`, sorted by score)."""
    score = torch.sigmoid(out["score"].float())
    n, gh, gw = score.shape
    peak = (score == F.max_pool2d(score[:, None], 3, 1, 1)[:, 0]) & (score >= min_score)
    res = []
    for i in range(n):
        ys, xs = torch.nonzero(peak[i], as_tuple=True)
        sc = score[i, ys, xs]
        order = torch.argsort(sc, descending=True)[:max_det]
        ys, xs, sc = ys[order], xs[order], sc[order]
        off = out["offset"][i, :, ys, xs].float()
        u = (xs.float() + off[0]) / gw
        v = (ys.float() + off[1]) / gh
        res.append(
            {
                "score": sc.cpu().numpy(),
                "u": u.cpu().numpy(),
                "v": v.cpu().numpy(),
                "dist": (torch.exp(out["log_dist"][i, ys, xs].float()) * DIST_LOG_SCALE).cpu().numpy(),
                "height": (out["height"][i, ys, xs].float() * HEIGHT_SCALE).cpu().numpy(),
            }
        )
    return res


def angular_error(yaw_a, pitch_a, yaw_b, pitch_b):
    return np.hypot(np.asarray(yaw_a) - yaw_b, np.asarray(pitch_a) - pitch_b)


__all__ = [
    "negative_loss",
    "live_keep_mask",
    "PerceptionConfig",
    "PerceptionNet",
    "angles_to_uv",
    "angular_error",
    "build_targets",
    "decode",
    "load_backbone_from_policy",
    "perception_loss",
    "uv_to_angles",
]
