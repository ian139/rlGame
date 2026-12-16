"""Frame processing between cs2.c's renderer and the policy, on the GPU.

- `jpeg_round_trip`: the deploy-time JPEG q50 round trip (nvJPEG through torchvision on CUDA,
  PIL on CPU and on any other device such as MPS, where frames go through the CPU and come back),
  so policies trained here see the same compression as live.
- `VisualRandomizer`: per-env visual randomisation hooks, resampled when an env's episode ends:
  brightness/contrast/saturation jitter, Gaussian blur, pixel noise and a random extra JPEG
  quality. All off by default (`VisualRandomConfig()`), so the plain path is the deploy path.

Frames are uint8 `[N, H, W, 3]`, the layout cs2.c renders and the policy reads.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

_JPEG_POOL: ThreadPoolExecutor | None = None


def _jpeg_pool() -> ThreadPoolExecutor:
    global _JPEG_POOL
    if _JPEG_POOL is None:
        _JPEG_POOL = ThreadPoolExecutor(min(16, os.cpu_count() or 1), thread_name_prefix="jpeg")
    return _JPEG_POOL


def jpeg_round_trip(rgb: torch.Tensor, quality: int | torch.Tensor | None) -> torch.Tensor:
    """JPEG-encode and decode each frame of uint8 `[N, H, W, 3]`; `None` returns `rgb` unchanged.

    `quality` may be one int or a per-frame int tensor `[N]`.
    """
    if quality is None:
        return rgb
    from torchvision.io import decode_jpeg, encode_jpeg

    n = rgb.shape[0]
    qs = [int(quality)] * n if not torch.is_tensor(quality) else [int(q) for q in quality.tolist()]
    chw = rgb.permute(0, 3, 1, 2).contiguous()
    if rgb.is_cuda:
        out = rgb.new_empty(rgb.shape)
        for q in sorted(set(qs)):
            idx = [i for i, qi in enumerate(qs) if qi == q]
            enc = encode_jpeg([chw[i] for i in idx], quality=q)
            # torchvision 0.21 decodes on the GPU but wants the encoded bytes on the CPU (small copy).
            dec = decode_jpeg([e.cpu() for e in enc], device=rgb.device)
            for i, d in zip(idx, dec, strict=True):
                out[i] = d.permute(1, 2, 0)
        return out
    from cs2rl.live.ppo import jpeg_round_trip as cpu_round_trip

    # No nvJPEG off CUDA (e.g. macOS / MPS): PIL, the deploy encoder itself, on a CPU copy. PIL drops the
    # GIL while coding, so a thread pool gives ~1.4x on 448x252 frames (byte-identical results).
    host = rgb.cpu().numpy()
    out = torch.from_numpy(np.stack(list(_jpeg_pool().map(lambda i: cpu_round_trip(host[i], qs[i]), range(n)))))
    return out if rgb.device.type == "cpu" else out.to(rgb.device)


@dataclass(frozen=True)
class VisualRandomConfig:
    brightness: float = 0.0  # multiplicative jitter: factor in [1 - b, 1 + b]
    contrast: float = 0.0
    saturation: float = 0.0
    blur_sigma_max: float = 0.0  # Gaussian blur sigma drawn from [0, max] pixels
    noise_std_max: float = 0.0  # additive pixel noise std drawn from [0, max] (0-255 scale)
    extra_jpeg_quality: tuple[int, int] | None = None  # extra JPEG round trip at quality in [lo, hi]


class VisualRandomizer:
    """Per-env augmentation parameters, held for an episode and resampled on `done`."""

    def __init__(self, num_envs: int, cfg: VisualRandomConfig, device: torch.device | str, seed: int = 0) -> None:
        self.cfg = cfg
        self.n = int(num_envs)
        self.device = torch.device(device)
        self.gen = torch.Generator(device="cpu").manual_seed(seed)
        self.params = {k: torch.zeros(self.n) for k in ("bright", "contrast", "sat", "sigma", "noise", "quality")}
        self.resample(torch.ones(self.n, dtype=torch.bool))

    @property
    def active(self) -> bool:
        c = self.cfg
        return any((c.brightness, c.contrast, c.saturation, c.blur_sigma_max, c.noise_std_max)) or c.extra_jpeg_quality is not None

    def _u(self, k: int, lo: float, hi: float) -> torch.Tensor:
        return lo + (hi - lo) * torch.rand(k, generator=self.gen)

    def resample(self, mask: torch.Tensor) -> None:
        idx = torch.nonzero(mask.cpu(), as_tuple=False).flatten()
        k = int(idx.numel())
        if k == 0:
            return
        c = self.cfg
        p = self.params
        p["bright"][idx] = self._u(k, 1 - c.brightness, 1 + c.brightness)
        p["contrast"][idx] = self._u(k, 1 - c.contrast, 1 + c.contrast)
        p["sat"][idx] = self._u(k, 1 - c.saturation, 1 + c.saturation)
        p["sigma"][idx] = self._u(k, 0.0, c.blur_sigma_max)
        p["noise"][idx] = self._u(k, 0.0, c.noise_std_max)
        if c.extra_jpeg_quality is not None:
            lo, hi = c.extra_jpeg_quality
            p["quality"][idx] = torch.randint(lo, hi + 1, (k,), generator=self.gen).float()

    def __call__(self, rgb: torch.Tensor) -> torch.Tensor:
        if not self.active:
            return rgb
        c = self.cfg
        p = {k: v.to(self.device) for k, v in self.params.items()}
        x = rgb.permute(0, 3, 1, 2).float()
        if c.brightness:
            x = x * p["bright"].view(-1, 1, 1, 1)
        if c.contrast:
            mean = x.mean(dim=(1, 2, 3), keepdim=True)
            x = (x - mean) * p["contrast"].view(-1, 1, 1, 1) + mean
        if c.saturation:
            gray = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
            x = (x - gray) * p["sat"].view(-1, 1, 1, 1) + gray
        if c.blur_sigma_max:
            x = _gaussian_blur(x, p["sigma"])
        if c.noise_std_max:
            x = x + torch.randn_like(x) * p["noise"].view(-1, 1, 1, 1)
        out = x.clamp(0, 255).round().to(torch.uint8).permute(0, 2, 3, 1).contiguous()
        if c.extra_jpeg_quality is not None:
            out = jpeg_round_trip(out, p["quality"].long().cpu())
        return out


def _gaussian_blur(x: torch.Tensor, sigma: torch.Tensor, radius: int = 3) -> torch.Tensor:
    """Separable per-image Gaussian blur of float `[N, C, H, W]` with per-image sigma `[N]` (0 = identity)."""
    t = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    s = sigma.clamp_min(1e-3).view(-1, 1)
    k = torch.exp(-0.5 * (t.view(1, -1) / s) ** 2)
    k = torch.where(sigma.view(-1, 1) > 1e-3, k, (t.view(1, -1) == 0).to(x.dtype))
    k = k / k.sum(dim=1, keepdim=True)  # [N, K]
    n, c, h, w = x.shape
    xr = x.reshape(1, n * c, h, w)
    kh = k.repeat_interleave(c, dim=0).view(n * c, 1, 1, -1)
    kv = k.repeat_interleave(c, dim=0).view(n * c, 1, -1, 1)
    xr = F.conv2d(F.pad(xr, (radius, radius, 0, 0), mode="replicate"), kh, groups=n * c)
    xr = F.conv2d(F.pad(xr, (0, 0, radius, radius), mode="replicate"), kv, groups=n * c)
    return xr.view(n, c, h, w)
