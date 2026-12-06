"""Offline held-out evaluation for Stage 3 `FactDiT` world models and telemetry head.

Supports:
- Safe CPU-default device resolution (rejecting Apple MPS unless `--allow-mps` is set).
- Safe-by-default checkpoint loading (`weights_only=True`, explicit `--allow-unsafe-pickle`
  opt-in for `CheckpointManager` payloads) with `recon_aux_head` reconciliation.
- Stage 3a optical-flow motion endpoint error (recorded vs shuffled actions, excluding
  dead frames and scope transitions).
- Stage 3b multi-view validation diffusion loss, depth-free `1k` co-visible cross-view
  reprojection IoU, optional `recon` full-frame depth-warp IoU, and `>=3`-seed paired
  statistical comparison (`compare_stage3b_seeds`).
- 5-15 s rollout telemetry metrics (`alive_f1`, `player_pos_error`, `hp_mae`,
  `bomb_planted_acc`, `bomb_coords_error`) with per-horizon `valid_scored_samples`.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import math
import os
import pickle
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from cs2rl.data.world_dataset import LatentShardDataset, MockImageVAE, world_collate_fn
from cs2rl.models.world_model import (
    FactDiTConfig,
    FactDiTWorldModel,
    select_anchor_view_matrices,
)

_ACTION_KEYS: tuple[str, ...] = (
    "delta_pitch",
    "delta_yaw",
    "buttons",
    "weapon_select",
    "weapon_class",
)

_PLAYER_HALF_WIDTH: float = 16.0
_PLAYER_HEIGHT: float = 72.0
_PLAYER_CENTER_Z_OFFSET: float = 36.0


def resolve_eval_device(
    device: str | torch.device = "cpu",
    *,
    allow_mps: bool = False,
) -> torch.device:
    """Resolve an evaluation device, defaulting to CPU and guarding against MPS."""
    if isinstance(device, str) and not device.strip():
        raise ValueError("Device string must not be empty")
    dev = torch.device(device)
    if dev.type == "mps":
        if not allow_mps:
            raise ValueError(
                "Apple MPS GPU is prohibited by default for Stage 3 evaluation; "
                "use 'cpu' or 'cuda', or pass --allow-mps explicitly."
            )
        if not torch.backends.mps.is_available():
            raise RuntimeError("Requested device 'mps' is not available on this host.")
    elif dev.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested device 'cuda' is not available on this host.")
    return dev


def _cuda_eval_autocast(device: torch.device) -> contextlib.AbstractContextManager[Any]:
    """Use bf16 (or fp16 fallback) autocast on CUDA for fast rollout/loss evaluation."""
    if device.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.amp.autocast("cuda", dtype=amp_dtype)
    return contextlib.nullcontext()


def _extract_state_dict(payload: Any) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Extract a normalized `state_dict` (stripping `module.`) and metadata from payload."""
    if not isinstance(payload, dict):
        raise ValueError(f"Expected checkpoint dict payload, got {type(payload).__name__}")

    meta: dict[str, Any] = {}
    for key in ("global_step", "epoch", "shard_cursor", "best_metric", "metrics", "config", "stage"):
        if key in payload:
            meta[key] = payload[key]

    raw_sd: dict[str, Any] | None = None
    for sd_key in ("model", "model_state_dict", "state_dict"):
        candidate = payload.get(sd_key)
        if isinstance(candidate, dict):
            raw_sd = candidate
            break

    if raw_sd is None:
        if payload and all(torch.is_tensor(v) for v in payload.values()):
            raw_sd = payload
            meta = {}
        else:
            raise ValueError(
                "Checkpoint dict does not contain 'model', 'model_state_dict', 'state_dict', "
                "or a raw tensor state_dict."
            )

    cleaned: dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        if not torch.is_tensor(v):
            raise ValueError(f"Non-tensor value in state_dict for key {k!r}: {type(v).__name__}")
        norm_k = k[len("module.") :] if k.startswith("module.") else k
        cleaned[norm_k] = v
    return cleaned, meta


def load_world_model_checkpoint(
    checkpoint_path: str | Path,
    config: FactDiTConfig | dict[str, Any] | str | Path | None = None,
    *,
    stage: str | None = None,
    device: str | torch.device = "cpu",
    allow_mps: bool = False,
    allow_unsafe_pickle: bool = False,
) -> tuple[FactDiTWorldModel, FactDiTConfig, dict[str, Any]]:
    """Load a `FactDiTWorldModel` checkpoint safely on CPU first and move to `device`.

    Tries `torch.load(..., weights_only=True)` first. If `pickle.UnpicklingError` is
    raised (e.g., `CheckpointManager` payloads containing NumPy RNG state), requires
    `allow_unsafe_pickle=True` to load with `weights_only=False`.
    """
    dev = resolve_eval_device(device, allow_mps=allow_mps)
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    try:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as exc:
        if not allow_unsafe_pickle:
            raise pickle.UnpicklingError(
                f"{exc} -- checkpoint {ckpt_path} could not be loaded under weights_only=True; "
                "pass allow_unsafe_pickle=True / --allow-unsafe-pickle for trusted checkpoints."
            ) from exc
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    state_dict, meta = _extract_state_dict(payload)
    eff_stage = stage if stage is not None else meta.get("stage")
    if isinstance(eff_stage, str) and not eff_stage:
        eff_stage = None

    ckpt_cfg = meta.get("config")
    has_ckpt_model_cfg = isinstance(ckpt_cfg, dict) and (
        "model" in ckpt_cfg or "hidden_dim" in ckpt_cfg or "arch" in ckpt_cfg
    )

    if isinstance(config, FactDiTConfig):
        model_cfg = config
    elif has_ckpt_model_cfg:
        model_cfg = FactDiTConfig.from_dict(ckpt_cfg, stage=eff_stage)
    elif isinstance(config, dict):
        model_cfg = FactDiTConfig.from_dict(config, stage=eff_stage)
    elif isinstance(config, (str, Path)):
        model_cfg = FactDiTConfig.from_yaml(config, stage=eff_stage)
    else:
        model_cfg = FactDiTConfig()

    has_recon_weights = any(k.startswith("recon_aux_head.") for k in state_dict)
    has_tel_weights = any(k.startswith("telemetry_head.") for k in state_dict)
    if model_cfg.recon_aux_enabled != has_recon_weights:
        model_cfg = dataclasses.replace(model_cfg, recon_aux_enabled=has_recon_weights)
    if model_cfg.telemetry_enabled != has_tel_weights:
        model_cfg = dataclasses.replace(model_cfg, telemetry_enabled=has_tel_weights)

    model = FactDiTWorldModel(model_cfg)
    model.load_state_dict(state_dict, strict=True)
    model.to(dev)
    model.eval()
    model.requires_grad_(False)
    return model, model_cfg, meta


def build_eval_vae(
    backend: str = "mock",
    model_id: str = "madebyollin/sdxl-vae-fp16-fix",
    device: str | torch.device = "cpu",
    *,
    allow_mps: bool = False,
    latent_channels: int = 4,
    scaling_factor: float = 0.13025,
) -> tuple[torch.nn.Module, float, torch.dtype]:
    """Instantiate a frozen VAE decoder (`mock` or lazy-imported `diffusers`)."""
    dev = resolve_eval_device(device, allow_mps=allow_mps)
    if backend == "mock":
        vae = MockImageVAE(
            in_channels=3,
            latent_channels=latent_channels,
            scaling_factor=scaling_factor,
        ).to(dev)
        vae.requires_grad_(False)
        vae.eval()
        return vae, float(vae.scaling_factor), torch.float32

    if backend == "diffusers":
        try:
            from diffusers import AutoencoderKL
        except ImportError as exc:
            raise ImportError(
                "diffusers is required for vae backend='diffusers'. "
                "Install Colab dependencies via: pip install -r scripts/requirements_colab.txt"
            ) from exc

        vae_dtype = torch.float16 if dev.type == "cuda" else torch.float32
        vae = AutoencoderKL.from_pretrained(model_id, torch_dtype=vae_dtype).to(dev)
        vae.requires_grad_(False)
        vae.eval()
        sf = float(getattr(vae.config, "scaling_factor", scaling_factor))
        return vae, sf, vae_dtype

    raise ValueError(f"Unsupported VAE backend: {backend!r} (expected 'diffusers' or 'mock')")


@torch.no_grad()
def decode_latents_to_rgb(
    latents: torch.Tensor,
    vae: torch.nn.Module,
    scaling_factor: float = 0.13025,
    *,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Decode `(..., C_lat, H_lat, W_lat)` latents into `[-1, 1]` float32 RGB."""
    if latents.ndim < 4:
        raise ValueError(f"Expected >=4D latents (..., C, H, W), got {tuple(latents.shape)}")
    lead_shape = latents.shape[:-3]
    c_lat, h_lat, w_lat = latents.shape[-3:]
    flat = latents.reshape(-1, c_lat, h_lat, w_lat)
    n = int(flat.shape[0])
    if n == 0:
        return torch.empty((*lead_shape, 3, h_lat * 8, w_lat * 8), dtype=torch.float32, device=latents.device)

    ref_param = next(vae.parameters(), None)
    vae_dev = ref_param.device if ref_param is not None else latents.device
    vae_dtype = ref_param.dtype if ref_param is not None else torch.float32
    sf = float(scaling_factor)

    chunks: list[torch.Tensor] = []
    step = max(1, int(chunk_size))
    for start in range(0, n, step):
        part = flat[start : start + step].to(device=vae_dev, dtype=vae_dtype) / sf
        decoded = vae.decode(part).sample.float().clamp(-1.0, 1.0)
        chunks.append(decoded.to(device=latents.device))
    merged = torch.cat(chunks, dim=0)
    _, c_out, h_out, w_out = merged.shape
    return merged.reshape(*lead_shape, c_out, h_out, w_out)


def _move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in batch.items():
        out[k] = v.to(device) if torch.is_tensor(v) else v
    return out


_ROUND_TELEMETRY_KEYS: tuple[str, ...] = (
    "alive",
    "player_positions",
    "player_hp",
    "bomb_planted",
    "bomb_coords",
    "ticks",
)


def _normalize_cond_for_rollout(
    batch: dict[str, Any],
    *,
    num_views: int,
    num_frames: int,
) -> dict[str, Any]:
    """Slice conditioning tensors to `num_frames` and normalize `(B, T)` weapon keys to `(B, V, T)`."""
    out: dict[str, Any] = {}
    for k, v in batch.items():
        if k == "latents":
            continue
        if k in _ROUND_TELEMETRY_KEYS:
            if torch.is_tensor(v) and v.ndim >= 2:
                v = v[:, :num_frames]
        elif k in ("weapon_select", "weapon_class") and torch.is_tensor(v):
            if v.ndim == 2:
                v = v[:, :num_frames].unsqueeze(1).expand(-1, num_views, -1).clone()
            elif v.ndim >= 3:
                v = v[:, :, :num_frames]
        elif torch.is_tensor(v) and v.ndim >= 3:
            v = v[:, :, :num_frames]
        out[k] = v
    return out


def _build_shuffled_action_cond(
    cond_rec: dict[str, Any],
    *,
    batch_size: int,
    t_ctx: int,
    t_total: int,
    device: torch.device,
) -> dict[str, Any]:
    """Create a shallow copy of `cond_rec` with future action tensors (`t >= t_ctx`) shuffled."""
    cond_shuf: dict[str, Any] = {}
    for k, v in cond_rec.items():
        cond_shuf[k] = v.clone() if torch.is_tensor(v) else v

    horizon = t_total - t_ctx
    if horizon <= 0:
        return cond_shuf

    perm = (torch.arange(batch_size, device=device) + 1) % batch_size
    roll_shift = max(1, horizon // 2)

    for key in _ACTION_KEYS:
        val = cond_shuf.get(key)
        if not torch.is_tensor(val) or val.ndim < 3:
            continue
        fut = val[:, :, t_ctx:t_total]
        if batch_size >= 2:
            val[:, :, t_ctx:t_total] = fut.index_select(0, perm)
        else:
            val[:, :, t_ctx:t_total] = torch.roll(fut, shifts=roll_shift, dims=2)
    return cond_shuf


def _compute_simple_flow(img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
    """Pure-PyTorch Lucas-Kanade structure-tensor optical flow on `[-1, 1]` `(N, 3, H, W)`."""
    weights = torch.tensor([0.299, 0.587, 0.114], device=img1.device, dtype=torch.float32).view(1, 3, 1, 1)
    gray1 = (img1.float() * weights).sum(dim=1, keepdim=True)
    gray2 = (img2.float() * weights).sum(dim=1, keepdim=True)
    gray_avg = 0.5 * (gray1 + gray2)

    pad_x = F.pad(gray_avg, (1, 1, 0, 0), mode="replicate")
    pad_y = F.pad(gray_avg, (0, 0, 1, 1), mode="replicate")
    ix = 0.5 * (pad_x[:, :, :, 2:] - pad_x[:, :, :, :-2])
    iy = 0.5 * (pad_y[:, :, 2:, :] - pad_y[:, :, :-2, :])
    it = gray2 - gray1

    sxx = F.avg_pool2d(ix * ix, kernel_size=7, stride=1, padding=3) + 1e-3
    syy = F.avg_pool2d(iy * iy, kernel_size=7, stride=1, padding=3) + 1e-3
    sxy = F.avg_pool2d(ix * iy, kernel_size=7, stride=1, padding=3)
    sxt = F.avg_pool2d(ix * it, kernel_size=7, stride=1, padding=3)
    syt = F.avg_pool2d(iy * it, kernel_size=7, stride=1, padding=3)

    det = (sxx * syy - sxy * sxy).clamp_min(1e-6)
    u = (-syy * sxt + sxy * syt) / det
    v = (sxy * sxt - sxx * syt) / det
    return torch.cat([u, v], dim=1).clamp(-32.0, 32.0)


def _build_flow_fn(
    flow_backend: str,
    device: torch.device,
    *,
    raft_weights: bool = True,
):
    if flow_backend == "simple":
        return _compute_simple_flow

    if flow_backend == "raft":
        from torchvision.models.optical_flow import Raft_Small_Weights, raft_small

        weights = Raft_Small_Weights.DEFAULT if raft_weights else None
        raft = raft_small(weights=weights).to(device).eval()
        raft.requires_grad_(False)

        @torch.no_grad()
        def _run_raft(img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
            preds = raft(img1.float().clamp(-1.0, 1.0), img2.float().clamp(-1.0, 1.0))
            return preds[-1]

        return _run_raft

    raise ValueError(f"Unsupported flow_backend: {flow_backend!r} (expected 'raft' or 'simple')")


@torch.no_grad()
def evaluate_stage3a_epe(
    model: FactDiTWorldModel,
    batches_or_loader: Iterable[dict[str, Any]],
    vae: torch.nn.Module,
    *,
    scaling_factor: float = 0.13025,
    context_frames: int = 8,
    num_denoise_steps: int = 16,
    causal_window: int | None = None,
    flow_backend: str = "raft",
    raft_weights: bool = True,
    exclude_dead_frames: bool = True,
    exclude_scope_transitions: bool = True,
    scope_fx_delta_threshold: float = 0.1,
    scope_transition_dilation: int = 0,
    mira_threshold: float = 0.142,
    max_batches: int | None = None,
    seed: int = 0,
    device: str | torch.device = "cpu",
    allow_mps: bool = False,
) -> dict[str, Any]:
    """Evaluate Stage 3a action sensitivity via optical-flow motion EPE (recorded vs shuffled)."""
    dev = resolve_eval_device(device, allow_mps=allow_mps)
    model.to(dev).eval()
    flow_fn = _build_flow_fn(flow_backend, dev, raft_weights=raft_weights)

    epe_rec_sum = 0.0
    epe_shuf_sum = 0.0
    valid_flow_pairs = 0
    flow_chunk = 32

    for batch_idx, raw_batch in enumerate(batches_or_loader):
        if max_batches is not None and batch_idx >= int(max_batches):
            break
        batch = _move_batch_to_device(raw_batch, dev)
        latents = batch["latents"]
        bsz, views, frames = int(latents.shape[0]), int(latents.shape[1]), int(latents.shape[2])
        print(
            f"[offline_world][stage3a] batch={batch_idx + 1} B={bsz} V={views} T={frames}",
            flush=True,
        )
        t_ctx = int(context_frames)
        horizon = frames - t_ctx
        if frames < 2 or horizon <= 0:
            continue

        start_dec = max(0, t_ctx - 1)
        pair_valid_all = torch.ones((bsz, views, frames - 1), dtype=torch.bool, device=dev)
        if exclude_dead_frames and "valid_frames" in batch and batch["valid_frames"] is not None:
            vf = batch["valid_frames"][:, :, :frames].to(device=dev, dtype=torch.bool)
            pair_valid_all &= vf[:, :, 1:] & vf[:, :, :-1]

        if exclude_scope_transitions:
            scope_trans = torch.zeros((bsz, views, frames - 1), dtype=torch.bool, device=dev)
            if "is_scoped" in batch and batch["is_scoped"] is not None:
                sc = batch["is_scoped"][:, :, :frames].to(device=dev, dtype=torch.bool)
                scope_trans |= sc[:, :, 1:] != sc[:, :, :-1]
            if "fx" in batch and batch["fx"] is not None:
                fx = batch["fx"][:, :, :frames].to(device=dev, dtype=torch.float32)
                fx_jump = (fx[:, :, 1:] - fx[:, :, :-1]).abs() > float(scope_fx_delta_threshold)
                if "camera_valid" in batch and batch["camera_valid"] is not None:
                    cv = batch["camera_valid"][:, :, :frames].to(device=dev, dtype=torch.bool)
                    fx_jump &= cv[:, :, 1:] & cv[:, :, :-1]
                scope_trans |= fx_jump
            if int(scope_transition_dilation) > 0 and (frames - 1) > 0:
                d = int(scope_transition_dilation)
                scope_trans = (
                    F.max_pool1d(
                        scope_trans.reshape(bsz * views, 1, frames - 1).float(),
                        kernel_size=2 * d + 1,
                        stride=1,
                        padding=d,
                    ).reshape(bsz, views, frames - 1)
                    > 0.5
                )
            pair_valid_all &= ~scope_trans

        pair_valid = pair_valid_all[:, :, start_dec:]
        if not bool(pair_valid.any().item()):
            continue

        cond_rec = _normalize_cond_for_rollout(batch, num_views=views, num_frames=frames)
        cond_shuf = _build_shuffled_action_cond(
            cond_rec,
            batch_size=bsz,
            t_ctx=t_ctx,
            t_total=frames,
            device=dev,
        )

        ctx_lat = latents[:, :, :t_ctx]
        gen_rec = torch.Generator(device=dev).manual_seed(int(seed) + batch_idx)
        gen_shuf = torch.Generator(device=dev).manual_seed(int(seed) + batch_idx)

        with _cuda_eval_autocast(dev):
            roll_rec = model.rollout(
                ctx_lat,
                cond_rec,
                num_steps=num_denoise_steps,
                context_frames=t_ctx,
                horizon=horizon,
                causal_window=causal_window,
                generator=gen_rec,
            )
            roll_shuf = model.rollout(
                ctx_lat,
                cond_shuf,
                num_steps=num_denoise_steps,
                context_frames=t_ctx,
                horizon=horizon,
                causal_window=causal_window,
                generator=gen_shuf,
            )

        rgb_gt = decode_latents_to_rgb(latents[:, :, start_dec:frames], vae, scaling_factor)
        rgb_rec = decode_latents_to_rgb(roll_rec["latents"][:, :, start_dec:frames], vae, scaling_factor)
        rgb_shuf = decode_latents_to_rgb(roll_shuf["latents"][:, :, start_dec:frames], vae, scaling_factor)

        idx_b, idx_v, idx_p = torch.nonzero(pair_valid, as_tuple=True)
        n_pairs = int(idx_b.numel())
        for start in range(0, n_pairs, flow_chunk):
            sl = slice(start, start + flow_chunk)
            bi, vi, pi = idx_b[sl], idx_v[sl], idx_p[sl]

            gt_0 = rgb_gt[bi, vi, pi]
            gt_1 = rgb_gt[bi, vi, pi + 1]
            rec_0 = rgb_rec[bi, vi, pi]
            rec_1 = rgb_rec[bi, vi, pi + 1]
            shuf_0 = rgb_shuf[bi, vi, pi]
            shuf_1 = rgb_shuf[bi, vi, pi + 1]

            flow_gt = flow_fn(gt_0, gt_1)
            flow_rec = flow_fn(rec_0, rec_1)
            flow_shuf = flow_fn(shuf_0, shuf_1)

            err_rec = torch.linalg.vector_norm(flow_rec - flow_gt, dim=1).mean(dim=(1, 2))
            err_shuf = torch.linalg.vector_norm(flow_shuf - flow_gt, dim=1).mean(dim=(1, 2))

            epe_rec_sum += float(err_rec.sum().item())
            epe_shuf_sum += float(err_shuf.sum().item())
            valid_flow_pairs += int(bi.numel())
        print(
            f"[offline_world][stage3a] batch={batch_idx + 1} done valid_flow_pairs={valid_flow_pairs}",
            flush=True,
        )

    if valid_flow_pairs == 0:
        return {
            "epe_recorded": 0.0,
            "epe_shuffled": 0.0,
            "relative_reduction": 0.0,
            "passes_mira_bar": False,
            "valid_flow_pairs": 0,
            "flow_backend": flow_backend,
            "mira_threshold": float(mira_threshold),
        }

    epe_rec = epe_rec_sum / valid_flow_pairs
    epe_shuf = epe_shuf_sum / valid_flow_pairs
    rel_red = (epe_shuf - epe_rec) / epe_shuf if epe_shuf > 0.0 else 0.0
    return {
        "epe_recorded": float(epe_rec),
        "epe_shuffled": float(epe_shuf),
        "relative_reduction": float(rel_red),
        "passes_mira_bar": bool(rel_red > float(mira_threshold)),
        "valid_flow_pairs": int(valid_flow_pairs),
        "flow_backend": flow_backend,
        "mira_threshold": float(mira_threshold),
    }


def _invert_4x4_safe(mat: torch.Tensor) -> torch.Tensor | None:
    if not bool(torch.isfinite(mat).all().item()):
        return None
    if abs(float(torch.linalg.det(mat).item())) < 1e-12:
        return None
    inv = torch.linalg.inv(mat)
    if not bool(torch.isfinite(inv).all().item()):
        return None
    return inv


def _is_camera_inside_player_hull(
    cam_org: torch.Tensor | None,
    pos_xyz: torch.Tensor,
    *,
    xy_margin: float = 4.0,
    z_margin: float = _PLAYER_HALF_WIDTH,
) -> bool:
    """Return True when `cam_org` lies inside/within margin of the player's standing hull."""
    if cam_org is None or not bool(torch.isfinite(cam_org).all().item()):
        return False
    if not bool(torch.isfinite(pos_xyz).all().item()):
        return False
    px, py, pz = float(pos_xyz[0].item()), float(pos_xyz[1].item()), float(pos_xyz[2].item())
    cx, cy, cz = float(cam_org[0].item()), float(cam_org[1].item()), float(cam_org[2].item())
    if math.hypot(cx - px, cy - py) > (_PLAYER_HALF_WIDTH + xy_margin):
        return False
    return (pz - z_margin) <= cz <= (pz + _PLAYER_HEIGHT + z_margin)


def _project_player_box(
    pos_xyz: torch.Tensor,
    m_vp: torch.Tensor,
    height: int,
    width: int,
) -> tuple[int, int, int, int, torch.Tensor] | None:
    """Project canonical CS2 standing player AABB `(r=16, h=72)` into pixel bbox."""
    if not bool(torch.isfinite(pos_xyz).all().item()):
        return None
    px, py, pz = float(pos_xyz[0].item()), float(pos_xyz[1].item()), float(pos_xyz[2].item())
    center_w = torch.tensor(
        [px, py, pz + _PLAYER_CENTER_Z_OFFSET, 1.0],
        dtype=torch.float64,
        device=m_vp.device,
    )
    clip_c = m_vp @ center_w
    w_c = float(clip_c[3].item())
    if w_c <= 20.0:
        return None
    z_ndc_c = float(clip_c[2].item()) / w_c
    if z_ndc_c < 0.0 or z_ndc_c > 1.0:
        return None

    r = _PLAYER_HALF_WIDTH
    h = _PLAYER_HEIGHT
    corners = torch.tensor(
        [
            [px + dx, py + dy, pz + dz, 1.0]
            for dx in (-r, r)
            for dy in (-r, r)
            for dz in (0.0, h)
        ],
        dtype=torch.float64,
        device=m_vp.device,
    )
    clip = (m_vp @ corners.T).T
    w_k = clip[:, 3]
    z_k = clip[:, 2] / torch.where(w_k.abs() > 1e-4, w_k, torch.ones_like(w_k))
    in_front = (w_k > 1e-4) & (z_k >= 0.0) & (z_k <= 1.0)
    if int(in_front.sum().item()) < 2:
        return None

    valid_clip = clip[in_front]
    x_ndc = valid_clip[:, 0] / valid_clip[:, 3]
    y_ndc = valid_clip[:, 1] / valid_clip[:, 3]
    u = (x_ndc + 1.0) * 0.5 * float(width)
    v = (1.0 - y_ndc) * 0.5 * float(height)

    u_min = max(0, int(math.floor(float(u.min().item()))))
    u_max = min(width, int(math.ceil(float(u.max().item()))))
    v_min = max(0, int(math.floor(float(v.min().item()))))
    v_max = min(height, int(math.ceil(float(v.max().item()))))
    if (u_max - u_min) < 2 or (v_max - v_min) < 2:
        return None
    return u_min, v_min, u_max, v_max, center_w[:3]


def _extract_local_contrast_fg(
    rgb: torch.Tensor,
    bbox: tuple[int, int, int, int],
    *,
    fg_contrast_threshold: float,
) -> torch.Tensor:
    """Compute foreground silhouette mask inside `bbox` using border-ring contrast."""
    u_min, v_min, u_max, v_max = bbox
    _, height, width = rgb.shape

    # Step outside the 4px VAE/upsampling halo around `bbox` when space permits.
    gap = 4
    outer = 12
    outer_mask = torch.zeros((height, width), dtype=torch.bool, device=rgb.device)
    outer_mask[
        max(0, v_min - outer) : min(height, v_max + outer),
        max(0, u_min - outer) : min(width, u_max + outer),
    ] = True
    outer_mask[
        max(0, v_min - gap) : min(height, v_max + gap),
        max(0, u_min - gap) : min(width, u_max + gap),
    ] = False

    if not bool(outer_mask.any().item()):
        outer_mask[
            max(0, v_min - 2) : min(height, v_max + 2),
            max(0, u_min - 2) : min(width, u_max + 2),
        ] = True
        outer_mask[v_min:v_max, u_min:u_max] = False
    if not bool(outer_mask.any().item()):
        outer_mask = torch.ones((height, width), dtype=torch.bool, device=rgb.device)
        outer_mask[v_min:v_max, u_min:u_max] = False
    if not bool(outer_mask.any().item()):
        outer_mask = torch.ones((height, width), dtype=torch.bool, device=rgb.device)

    ring_pixels = rgb[:, outer_mask]  # (3, N_ring)
    mu_border = ring_pixels.median(dim=1).values
    mad_ring = float((ring_pixels - mu_border[:, None]).abs().median().item()) if ring_pixels.numel() > 3 else 0.0
    thresh = max(float(fg_contrast_threshold), 2.0 * mad_ring)

    patch = rgb[:, v_min:v_max, u_min:u_max]
    diff = (patch - mu_border[:, None, None]).abs().mean(dim=0)
    return diff > thresh


def _compute_pair_ray_plane_iou(
    rgb_a: torch.Tensor,
    rgb_b: torch.Tensor,
    fg_a_box: torch.Tensor,
    fg_b_box: torch.Tensor,
    bbox_a: tuple[int, int, int, int],
    bbox_b: tuple[int, int, int, int],
    center_w: torch.Tensor,
    m_a: torch.Tensor,
    inv_m_b: torch.Tensor,
    cam_org_b: torch.Tensor,
    *,
    color_match_tol: float,
) -> float:
    """Warp player `bbox_b` from view `v_a` via 3D torso ray-plane intersection and compute IoU."""
    _, height, width = rgb_a.shape
    u_min_a, v_min_a, u_max_a, v_max_a = bbox_a
    u_min_b, v_min_b, u_max_b, v_max_b = bbox_b
    bh = v_max_b - v_min_b
    bw = u_max_b - u_min_b

    n_xy = cam_org_b[:2] - center_w[:2]
    n_xy_norm = float(torch.linalg.vector_norm(n_xy).item())
    if n_xy_norm > 1e-6:
        normal = torch.tensor(
            [float(n_xy[0].item()) / n_xy_norm, float(n_xy[1].item()) / n_xy_norm, 0.0],
            dtype=torch.float64,
            device=m_a.device,
        )
    else:
        n_3d = cam_org_b - center_w
        n_3d_norm = float(torch.linalg.vector_norm(n_3d).item())
        if n_3d_norm > 1e-6:
            normal = n_3d / n_3d_norm
        else:
            normal = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64, device=m_a.device)

    us = (torch.arange(u_min_b, u_max_b, dtype=torch.float64, device=m_a.device) + 0.5) / float(width) * 2.0 - 1.0
    vs = 1.0 - (torch.arange(v_min_b, v_max_b, dtype=torch.float64, device=m_a.device) + 0.5) / float(height) * 2.0
    grid_y, grid_x = torch.meshgrid(vs, us, indexing="ij")
    ones = torch.ones_like(grid_x)
    ndc_b = torch.stack([grid_x, grid_y, ones, ones], dim=-1).reshape(-1, 4)

    p_far_h = (inv_m_b @ ndc_b.T).T
    w_far = p_far_h[:, 3:4]
    valid_far = w_far[:, 0].abs() > 1e-6
    p_far = p_far_h[:, :3] / torch.where(valid_far.unsqueeze(-1), w_far, torch.ones_like(w_far))
    ray_dir = p_far - cam_org_b[None, :]

    denom = ray_dir @ normal
    num = float(torch.dot(center_w - cam_org_b, normal).item())
    valid_ray = valid_far & (denom.abs() > 1e-6)
    s = torch.where(valid_ray, num / torch.where(valid_ray, denom, torch.ones_like(denom)), torch.zeros_like(denom))
    valid_ray &= s > 0.0

    x_w = cam_org_b[None, :] + s.unsqueeze(-1) * ray_dir
    x_w_h = torch.cat([x_w, torch.ones((x_w.shape[0], 1), dtype=torch.float64, device=m_a.device)], dim=-1)
    clip_a = (m_a @ x_w_h.T).T
    w_a = clip_a[:, 3]
    w_a_safe = torch.where(w_a > 1e-4, w_a, torch.ones_like(w_a))
    x_ndc_a = clip_a[:, 0] / w_a_safe
    y_ndc_a = clip_a[:, 1] / w_a_safe
    z_ndc_a = clip_a[:, 2] / w_a_safe

    valid_warp = (
        valid_ray
        & (w_a > 1e-4)
        & (z_ndc_a >= 0.0)
        & (z_ndc_a <= 1.0)
        & (x_ndc_a >= -1.0)
        & (x_ndc_a <= 1.0)
        & (y_ndc_a >= -1.0)
        & (y_ndc_a <= 1.0)
    ).reshape(bh, bw)

    grid = torch.stack([x_ndc_a, -y_ndc_a], dim=-1).reshape(1, bh, bw, 2).to(
        device=rgb_a.device, dtype=torch.float32
    )

    fg_a_full = torch.zeros((1, 1, height, width), dtype=torch.float32, device=rgb_a.device)
    fg_a_full[0, 0, v_min_a:v_max_a, u_min_a:u_max_a] = fg_a_box.float()

    fg_a_sampled = (
        F.grid_sample(fg_a_full, grid, mode="nearest", padding_mode="zeros", align_corners=False)[0, 0] > 0.5
    )
    rgb_a_sampled = F.grid_sample(
        rgb_a.unsqueeze(0).float(), grid, mode="bilinear", padding_mode="zeros", align_corners=False
    )[0]
    rgb_b_patch = rgb_b[:, v_min_b:v_max_b, u_min_b:u_max_b].float()

    valid_warp_dev = valid_warp.to(device=rgb_a.device)
    fg_a_in_b = valid_warp_dev & fg_a_sampled
    fg_b_in_b = valid_warp_dev & fg_b_box
    appear_ok = (rgb_a_sampled - rgb_b_patch).abs().mean(dim=0) < float(color_match_tol)

    inter = int((fg_a_in_b & fg_b_in_b & appear_ok).sum().item())
    union = int((fg_a_in_b | fg_b_in_b).sum().item())
    return float(inter) / float(union) if union > 0 else 0.0


def _compute_fullframe_depth_warp_iou(
    rgb_a: torch.Tensor,
    rgb_b: torch.Tensor,
    depth_a: torch.Tensor,
    depth_b: torch.Tensor,
    m_a: torch.Tensor,
    inv_m_b: torch.Tensor,
    *,
    fg_contrast_threshold: float,
    color_match_tol: float,
    depth_tol: float,
) -> float | None:
    """Compute full-frame `recon` depth-warped foreground agreement IoU from `v_a` into `v_b`."""
    _, height, width = rgb_a.shape
    if depth_a.shape != (height, width):
        depth_a = F.interpolate(
            depth_a[None, None].float(), size=(height, width), mode="bilinear", align_corners=False
        )[0, 0]
    if depth_b.shape != (height, width):
        depth_b = F.interpolate(
            depth_b[None, None].float(), size=(height, width), mode="bilinear", align_corners=False
        )[0, 0]

    d_a_64 = depth_a.to(device=m_a.device, dtype=torch.float64)
    d_b_64 = depth_b.to(device=m_a.device, dtype=torch.float64)
    valid_d_b = torch.isfinite(d_b_64) & (d_b_64 > 1e-4) & (d_b_64 < 1.0 - 1e-4)
    if not bool(valid_d_b.any().item()):
        return None

    us = (torch.arange(width, dtype=torch.float64, device=m_a.device) + 0.5) / float(width) * 2.0 - 1.0
    vs = 1.0 - (torch.arange(height, dtype=torch.float64, device=m_a.device) + 0.5) / float(height) * 2.0
    grid_y, grid_x = torch.meshgrid(vs, us, indexing="ij")
    ndc_b = torch.stack([grid_x, grid_y, d_b_64, torch.ones_like(grid_x)], dim=-1).reshape(-1, 4)

    pw = (inv_m_b @ ndc_b.T).T
    w_pw = pw[:, 3:4]
    valid_pw = valid_d_b.reshape(-1) & (w_pw[:, 0].abs() > 1e-6)
    x_w = pw[:, :3] / torch.where(valid_pw.unsqueeze(-1), w_pw, torch.ones_like(w_pw))
    x_w_h = torch.cat([x_w, torch.ones((x_w.shape[0], 1), dtype=torch.float64, device=m_a.device)], dim=-1)

    clip_a = (m_a @ x_w_h.T).T
    w_a = clip_a[:, 3]
    w_a_safe = torch.where(w_a > 1e-4, w_a, torch.ones_like(w_a))
    x_ndc_a = clip_a[:, 0] / w_a_safe
    y_ndc_a = clip_a[:, 1] / w_a_safe
    z_ndc_a = clip_a[:, 2] / w_a_safe

    in_frustum = (
        valid_pw
        & (w_a > 1e-4)
        & (z_ndc_a >= 0.0)
        & (z_ndc_a <= 1.0)
        & (x_ndc_a >= -1.0)
        & (x_ndc_a <= 1.0)
        & (y_ndc_a >= -1.0)
        & (y_ndc_a <= 1.0)
    ).reshape(height, width)

    grid = torch.stack([x_ndc_a, -y_ndc_a], dim=-1).reshape(1, height, width, 2).to(
        device=rgb_a.device, dtype=torch.float32
    )
    d_a_sampled = F.grid_sample(
        d_a_64[None, None].to(device=rgb_a.device, dtype=torch.float32),
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )[0, 0]
    non_occluded = in_frustum.to(device=rgb_a.device) & (
        (z_ndc_a.reshape(height, width).to(device=rgb_a.device, dtype=torch.float32) - d_a_sampled).abs()
        < float(depth_tol)
    )
    if not bool(non_occluded.any().item()):
        return None

    med_a = rgb_a.reshape(3, -1).median(dim=1).values[:, None, None]
    med_b = rgb_b.reshape(3, -1).median(dim=1).values[:, None, None]
    fg_a = (rgb_a.float() - med_a.float()).abs().mean(dim=0) > float(fg_contrast_threshold)
    fg_b = (rgb_b.float() - med_b.float()).abs().mean(dim=0) > float(fg_contrast_threshold)

    fg_a_sampled = (
        F.grid_sample(
            fg_a[None, None].float(), grid, mode="nearest", padding_mode="zeros", align_corners=False
        )[0, 0]
        > 0.5
    )
    rgb_a_sampled = F.grid_sample(
        rgb_a.unsqueeze(0).float(), grid, mode="bilinear", padding_mode="zeros", align_corners=False
    )[0]

    fg_a_in_b = non_occluded & fg_a_sampled
    fg_b_in_b = non_occluded & fg_b
    appear_ok = (rgb_a_sampled - rgb_b.float()).abs().mean(dim=0) < float(color_match_tol)

    inter = int((fg_a_in_b & fg_b_in_b & appear_ok).sum().item())
    union = int((fg_a_in_b | fg_b_in_b).sum().item())
    if union == 0:
        return None
    return float(inter) / float(union)


@torch.no_grad()
def evaluate_stage3b_multiview(
    model: FactDiTWorldModel,
    batches_or_loader: Iterable[dict[str, Any]],
    vae: torch.nn.Module,
    *,
    scaling_factor: float = 0.13025,
    context_frames: int = 8,
    num_denoise_steps: int = 16,
    causal_window: int | None = None,
    min_views: int = 2,
    fg_contrast_threshold: float = 0.15,
    color_match_tol: float = 0.35,
    depth_tol: float = 0.02,
    max_batches: int | None = None,
    seed: int = 0,
    device: str | torch.device = "cpu",
    allow_mps: bool = False,
) -> dict[str, Any]:
    """Evaluate Stage 3b multi-view diffusion val loss and cross-view reprojection IoU."""
    dev = resolve_eval_device(device, allow_mps=allow_mps)
    model.to(dev).eval()

    val_loss_sum = 0.0
    val_total_loss_sum = 0.0
    val_weight_sum = 0.0

    iou_sum = 0.0
    covisible_pairs = 0
    depth_iou_sum = 0.0
    depth_warp_pairs = 0

    for batch_idx, raw_batch in enumerate(batches_or_loader):
        if max_batches is not None and batch_idx >= int(max_batches):
            break
        batch = _move_batch_to_device(raw_batch, dev)
        latents = batch["latents"]
        bsz, views, frames = int(latents.shape[0]), int(latents.shape[1]), int(latents.shape[2])
        print(
            f"[offline_world][stage3b] batch={batch_idx + 1} B={bsz} V={views} T={frames}",
            flush=True,
        )

        valid_frames = batch.get("valid_frames")
        if valid_frames is None:
            valid_frames = torch.ones((bsz, views, frames), dtype=torch.bool, device=dev)
        else:
            valid_frames = valid_frames.to(device=dev, dtype=torch.bool)

        gen_loss = torch.Generator(device=dev).manual_seed(int(seed) + batch_idx)
        tau = model.sample_noise_levels(bsz, views, frames, device=dev, generator=gen_loss)
        eps = torch.randn(
            latents.shape,
            device=dev,
            dtype=model.patch_embed.weight.dtype,
            generator=gen_loss,
        )
        with _cuda_eval_autocast(dev):
            _, loss_dict = model.compute_loss(batch, noise_levels=tau, noise=eps)
        vf_weight = float(valid_frames.sum().item())
        if vf_weight > 0.0:
            val_loss_sum += float(loss_dict["diffusion_loss"].item()) * vf_weight
            val_total_loss_sum += float(loss_dict["total_loss"].item()) * vf_weight
            val_weight_sum += vf_weight

        t_ctx = int(context_frames)
        horizon = frames - t_ctx
        if views < int(min_views) or horizon <= 0:
            continue

        cond = _normalize_cond_for_rollout(batch, num_views=views, num_frames=frames)
        gen_roll = torch.Generator(device=dev).manual_seed(int(seed) + 10000 + batch_idx)
        with _cuda_eval_autocast(dev):
            roll = model.rollout(
                latents[:, :, :t_ctx],
                cond,
                num_steps=num_denoise_steps,
                context_frames=t_ctx,
                horizon=horizon,
                causal_window=causal_window,
                generator=gen_roll,
            )
        rgb_fut = decode_latents_to_rgb(roll["latents"][:, :, t_ctx:frames], vae, scaling_factor)
        _, _, _, _, height, width = rgb_fut.shape

        cam_valid = batch.get("camera_valid")
        if cam_valid is None:
            cam_valid = torch.ones((bsz, views, frames), dtype=torch.bool, device=dev)
        else:
            cam_valid = cam_valid.to(device=dev, dtype=torch.bool)

        tel_valid = batch.get("telemetry_valid")
        if tel_valid is None:
            tel_valid = torch.ones(bsz, dtype=torch.bool, device=dev)
        else:
            tel_valid = tel_valid.to(device=dev, dtype=torch.bool)

        has_geom = (
            "view_matrix" in batch
            and "projection" in batch
            and "player_positions" in batch
            and "alive" in batch
        )
        has_depth_tensor = "depth" in batch and batch["depth"] is not None
        has_depth_b = (
            batch["has_depth"].to(device=dev, dtype=torch.bool)
            if "has_depth" in batch and batch["has_depth"] is not None
            else torch.full((bsz,), bool(has_depth_tensor), dtype=torch.bool, device=dev)
        )

        if not has_geom and not has_depth_tensor:
            continue

        vm_all = batch["view_matrix"].detach().cpu().to(dtype=torch.float64) if "view_matrix" in batch else None
        proj_all = batch["projection"].detach().cpu().to(dtype=torch.float64) if "projection" in batch else None
        player_ids = batch.get("player_ids")

        for b in range(bsz):
            for t in range(t_ctx, frames):
                t_fut = t - t_ctx
                view_mats: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
                if vm_all is not None and proj_all is not None:
                    for v in range(views):
                        if not (bool(valid_frames[b, v, t].item()) and bool(cam_valid[b, v, t].item())):
                            continue
                        v_mat = vm_all[b, v, t]
                        p_mat = proj_all[b, v, t]
                        inv_v = _invert_4x4_safe(v_mat)
                        inv_p = _invert_4x4_safe(p_mat)
                        if inv_v is None or inv_p is None:
                            continue
                        m_vp = p_mat @ v_mat
                        inv_m = _invert_4x4_safe(m_vp)
                        if inv_m is None:
                            continue
                        view_mats[v] = (m_vp, inv_m, inv_v[:3, 3])

                if len(view_mats) < int(min_views):
                    continue

                if has_geom and bool(tel_valid[b].item()):
                    alive_t = batch["alive"][b, t].detach().cpu().bool()
                    pos_t = batch["player_positions"][b, t].detach().cpu().to(dtype=torch.float64)
                    num_players = int(alive_t.shape[0])
                    for p_idx in range(num_players):
                        if not bool(alive_t[p_idx].item()):
                            continue
                        visible_views: dict[int, tuple[tuple[int, int, int, int], torch.Tensor, torch.Tensor]] = {}
                        for v, (m_vp, _, cam_org) in view_mats.items():
                            if player_ids is not None and torch.is_tensor(player_ids):
                                pid_val = (
                                    int(player_ids[b, v, t].item())
                                    if player_ids.ndim == 3
                                    else int(player_ids[b, v].item())
                                )
                                if pid_val == p_idx:
                                    continue
                            if _is_camera_inside_player_hull(cam_org, pos_t[p_idx]):
                                continue
                            proj_res = _project_player_box(pos_t[p_idx], m_vp, height, width)
                            if proj_res is None:
                                continue
                            u0, v0, u1, v1, center_w = proj_res
                            bbox = (u0, v0, u1, v1)
                            fg_box = _extract_local_contrast_fg(
                                rgb_fut[b, v, t_fut],
                                bbox,
                                fg_contrast_threshold=fg_contrast_threshold,
                            )
                            visible_views[v] = (bbox, fg_box, center_w)

                        if len(visible_views) < 2:
                            continue
                        vis_list = sorted(visible_views.keys())
                        for v_a in vis_list:
                            bbox_a, fg_a, _ = visible_views[v_a]
                            m_a, _, _ = view_mats[v_a]
                            for v_b in vis_list:
                                if v_a == v_b:
                                    continue
                                bbox_b, fg_b, center_w = visible_views[v_b]
                                _, inv_m_b, cam_org_b = view_mats[v_b]
                                iou = _compute_pair_ray_plane_iou(
                                    rgb_fut[b, v_a, t_fut],
                                    rgb_fut[b, v_b, t_fut],
                                    fg_a,
                                    fg_b,
                                    bbox_a,
                                    bbox_b,
                                    center_w,
                                    m_a,
                                    inv_m_b,
                                    cam_org_b,
                                    color_match_tol=color_match_tol,
                                )
                                iou_sum += iou
                                covisible_pairs += 1

                if has_depth_tensor and bool(has_depth_b[b].item()):
                    depth_bt = batch["depth"][b]
                    v_list = sorted(view_mats.keys())
                    for v_a in v_list:
                        m_a, _, _ = view_mats[v_a]
                        d_a = depth_bt[v_a, t, 0] if depth_bt.ndim == 5 else depth_bt[v_a, t]
                        for v_b in v_list:
                            if v_a == v_b:
                                continue
                            _, inv_m_b, _ = view_mats[v_b]
                            d_b = depth_bt[v_b, t, 0] if depth_bt.ndim == 5 else depth_bt[v_b, t]
                            d_iou = _compute_fullframe_depth_warp_iou(
                                rgb_fut[b, v_a, t_fut],
                                rgb_fut[b, v_b, t_fut],
                                d_a,
                                d_b,
                                m_a,
                                inv_m_b,
                                fg_contrast_threshold=fg_contrast_threshold,
                                color_match_tol=color_match_tol,
                                depth_tol=depth_tol,
                            )
                            if d_iou is not None:
                                depth_iou_sum += d_iou
                                depth_warp_pairs += 1
        print(
            f"[offline_world][stage3b] batch={batch_idx + 1} done "
            f"covisible_pairs={covisible_pairs} depth_warp_pairs={depth_warp_pairs}",
            flush=True,
        )

    val_loss = (val_loss_sum / val_weight_sum) if val_weight_sum > 0.0 else None
    val_total_loss = (val_total_loss_sum / val_weight_sum) if val_weight_sum > 0.0 else None
    reproj_iou = (iou_sum / covisible_pairs) if covisible_pairs > 0 else 0.0
    recon_depth_iou = (depth_iou_sum / depth_warp_pairs) if depth_warp_pairs > 0 else None

    return {
        "val_loss": val_loss,
        "val_total_loss": val_total_loss,
        "reprojection_iou": float(reproj_iou),
        "covisible_pairs": int(covisible_pairs),
        "recon_depth_warp_iou": float(recon_depth_iou) if recon_depth_iou is not None else None,
        "depth_warp_pairs": int(depth_warp_pairs),
        "valid_weight_frames": float(val_weight_sum),
    }


def _betacf(a: float, b: float, x: float) -> float:
    """Evaluate continued fraction for incomplete beta function via modified Lentz method."""
    max_iter = 200
    eps = 3.0e-14
    fpmin = 1.0e-300

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function `I_x(a, b)` for `0 <= x <= 1`."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _student_t_two_sided_p(t_abs: float, df: int) -> float:
    if df < 1:
        raise ValueError(f"Degrees of freedom must be >= 1, got {df}")
    if math.isinf(t_abs):
        return 0.0
    if t_abs == 0.0:
        return 1.0
    x = float(df) / (float(df) + t_abs * t_abs)
    return max(0.0, min(1.0, _betainc(0.5 * float(df), 0.5, x)))


def _student_t_crit_two_sided(alpha: float, df: int) -> float:
    """Find `t_crit > 0` such that `P(|T_df| >= t_crit) == alpha` via bisection."""
    lo = 0.0
    hi = 1.0
    while _student_t_two_sided_p(hi, df) > alpha:
        hi *= 2.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if _student_t_two_sided_p(mid, df) > alpha:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _exact_sign_flip_p(diffs: list[float], *, max_exact_n: int = 12, seed: int = 0) -> float:
    n = len(diffs)
    obs = abs(sum(diffs) / float(n))
    if obs == 0.0:
        return 1.0
    tol = obs - 1e-12
    if n <= max_exact_n:
        hits = 0
        total = 1 << n
        for mask in range(total):
            signed_sum = 0.0
            for i, d in enumerate(diffs):
                signed_sum += d if ((mask >> i) & 1) else -d
            if abs(signed_sum / float(n)) >= tol:
                hits += 1
        return float(hits) / float(total)

    import random

    rng = random.Random(seed)
    draws = 10000
    hits = 0
    for _ in range(draws):
        signed_sum = sum(d if rng.random() < 0.5 else -d for d in diffs)
        if abs(signed_sum / float(n)) >= tol:
            hits += 1
    return float(hits + 1) / float(draws + 1)


def _extract_run_metrics(entry: dict[str, Any]) -> dict[str, float]:
    src = entry.get("stage3b", entry) if isinstance(entry.get("stage3b"), dict) else entry
    if "val_loss" not in src or "reprojection_iou" not in src:
        raise ValueError(
            "Each seed run entry must contain 'val_loss' and 'reprojection_iou' "
            f"(got keys={sorted(src.keys())})"
        )
    val_loss = src["val_loss"]
    reproj_iou = src["reprojection_iou"]
    if val_loss is None or reproj_iou is None:
        raise ValueError("Seed run 'val_loss' and 'reprojection_iou' must not be None")
    val_f = float(val_loss)
    iou_f = float(reproj_iou)
    if not (math.isfinite(val_f) and math.isfinite(iou_f)):
        raise ValueError(f"Seed metrics must be finite, got val_loss={val_f}, reprojection_iou={iou_f}")
    return {"val_loss": val_f, "reprojection_iou": iou_f}


def _pair_seed_runs(
    synced_runs: Sequence[dict[str, Any]] | dict[Any, dict[str, Any]],
    unmatched_runs: Sequence[dict[str, Any]] | dict[Any, dict[str, Any]],
) -> tuple[list[Any], list[dict[str, float]], list[dict[str, float]]]:
    if isinstance(synced_runs, dict) and isinstance(unmatched_runs, dict):
        s_keys = set(synced_runs.keys())
        u_keys = set(unmatched_runs.keys())
        if s_keys != u_keys:
            raise ValueError(f"Mismatched seed keys between synced ({sorted(s_keys)}) and unmatched ({sorted(u_keys)})")
        seeds = sorted(s_keys, key=lambda x: str(x))
        return (
            seeds,
            [_extract_run_metrics(synced_runs[k]) for k in seeds],
            [_extract_run_metrics(unmatched_runs[k]) for k in seeds],
        )

    if isinstance(synced_runs, dict) or isinstance(unmatched_runs, dict):
        raise ValueError("synced_runs and unmatched_runs must both be dicts or both be sequences")

    s_list = list(synced_runs)
    u_list = list(unmatched_runs)
    if len(s_list) != len(u_list):
        raise ValueError(f"Mismatched run counts: synced={len(s_list)}, unmatched={len(u_list)}")

    s_has_seed = all(isinstance(r, dict) and "seed" in r for r in s_list)
    u_has_seed = all(isinstance(r, dict) and "seed" in r for r in u_list)
    if s_has_seed and u_has_seed:
        s_map = {r["seed"]: _extract_run_metrics(r) for r in s_list}
        u_map = {r["seed"]: _extract_run_metrics(r) for r in u_list}
        if len(s_map) != len(s_list) or len(u_map) != len(u_list):
            raise ValueError("Duplicate seed IDs found in run lists")
        if set(s_map.keys()) != set(u_map.keys()):
            raise ValueError(
                f"Mismatched seed sets: synced={sorted(s_map.keys())}, unmatched={sorted(u_map.keys())}"
            )
        seeds = sorted(s_map.keys(), key=lambda x: str(x))
        return seeds, [s_map[k] for k in seeds], [u_map[k] for k in seeds]

    if s_has_seed != u_has_seed:
        raise ValueError("Both synced_runs and unmatched_runs must consistently include or omit 'seed'")

    seeds = list(range(len(s_list)))
    return (
        seeds,
        [_extract_run_metrics(r) for r in s_list],
        [_extract_run_metrics(r) for r in u_list],
    )


def _paired_t_summary(
    synced_vals: list[float],
    unmatched_vals: list[float],
    diffs: list[float],
    *,
    alpha: float,
    scipy_stats: Any | None,
) -> dict[str, Any]:
    n = len(diffs)
    df = n - 1
    synced_mean = sum(synced_vals) / float(n)
    unmatched_mean = sum(unmatched_vals) / float(n)
    mean_diff = sum(diffs) / float(n)
    var = sum((d - mean_diff) ** 2 for d in diffs) / float(df)
    std_diff = math.sqrt(max(0.0, var))
    se_diff = std_diff / math.sqrt(float(n))
    perm_p = _exact_sign_flip_p(diffs)

    if se_diff == 0.0:
        if mean_diff > 0.0:
            t_stat: float | None = None
            p_two = 0.0
            p_one = 0.0
        elif mean_diff < 0.0:
            t_stat = None
            p_two = 0.0
            p_one = 1.0
        else:
            t_stat = 0.0
            p_two = 1.0
            p_one = 0.5
        ci_low = mean_diff
        ci_high = mean_diff
    else:
        if scipy_stats is not None:
            t_res = scipy_stats.ttest_rel(diffs, [0.0] * n)
            t_stat = float(t_res.statistic)
            p_two = float(t_res.pvalue)
            t_crit = float(scipy_stats.t.ppf(1.0 - 0.5 * alpha, df))
        else:
            t_stat = mean_diff / se_diff
            p_two = _student_t_two_sided_p(abs(t_stat), df)
            t_crit = _student_t_crit_two_sided(alpha, df)
        p_one = 0.5 * p_two if (t_stat is not None and t_stat >= 0.0) else (1.0 - 0.5 * p_two)
        half_w = t_crit * se_diff
        ci_low = mean_diff - half_w
        ci_high = mean_diff + half_w

    improved = mean_diff > 0.0
    significant = bool(improved and (p_two < alpha))
    return {
        "synced_mean": float(synced_mean),
        "unmatched_mean": float(unmatched_mean),
        "mean_diff": float(mean_diff),
        "std_diff": float(std_diff),
        "se_diff": float(se_diff),
        "t_stat": float(t_stat) if t_stat is not None else None,
        "df": int(df),
        "p_value": float(p_two),
        "p_value_one_sided": float(p_one),
        "permutation_p_value": float(perm_p),
        "ci_95_low": float(ci_low),
        "ci_95_high": float(ci_high),
        "zero_variance": bool(se_diff == 0.0),
        "improved": bool(improved),
        "significant": bool(significant),
    }


def compare_stage3b_seeds(
    synced_runs: Sequence[dict[str, Any]] | dict[Any, dict[str, Any]],
    unmatched_runs: Sequence[dict[str, Any]] | dict[Any, dict[str, Any]],
    *,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compare synchronized vs unmatched-round Stage 3b runs across `>=3` matched seeds."""
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    seeds, synced_m, unmatched_m = _pair_seed_runs(synced_runs, unmatched_runs)
    if len(seeds) < 3:
        raise ValueError(
            f"compare_stage3b_seeds requires at least 3 matched seeds, got {len(seeds)}"
        )

    try:
        from scipy import stats as scipy_stats
        backend = "scipy"
    except ImportError:
        scipy_stats = None
        backend = "pure_python"

    synced_loss = [m["val_loss"] for m in synced_m]
    unmatched_loss = [m["val_loss"] for m in unmatched_m]
    loss_diffs = [u - s for s, u in zip(synced_loss, unmatched_loss, strict=True)]

    synced_iou = [m["reprojection_iou"] for m in synced_m]
    unmatched_iou = [m["reprojection_iou"] for m in unmatched_m]
    iou_diffs = [s - u for s, u in zip(synced_iou, unmatched_iou, strict=True)]

    val_loss_summary = _paired_t_summary(
        synced_loss,
        unmatched_loss,
        loss_diffs,
        alpha=float(alpha),
        scipy_stats=scipy_stats,
    )
    iou_summary = _paired_t_summary(
        synced_iou,
        unmatched_iou,
        iou_diffs,
        alpha=float(alpha),
        scipy_stats=scipy_stats,
    )

    return {
        "num_seeds": len(seeds),
        "seeds": seeds,
        "alpha": float(alpha),
        "stat_test": "paired_t",
        "backend": backend,
        "val_loss_reduction": val_loss_summary,
        "reprojection_iou_improvement": iou_summary,
        "significant_both": bool(val_loss_summary["significant"] and iou_summary["significant"]),
    }


@torch.no_grad()
def evaluate_rollout_telemetry(
    model: FactDiTWorldModel,
    batches_or_loader: Iterable[dict[str, Any]],
    *,
    device: str | torch.device = "cpu",
    allow_mps: bool = False,
    context_frames: int = 8,
    horizons: Sequence[int] = (40, 80, 120),
    num_denoise_steps: int = 16,
    num_steps: int | None = None,
    causal_window: int | None = None,
    max_batches: int | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Evaluate 5-15 s rollout telemetry predictions across multiple frame horizons."""
    dev = resolve_eval_device(device, allow_mps=allow_mps)
    model.to(dev).eval()

    steps = int(num_steps) if num_steps is not None else int(num_denoise_steps)
    sorted_horizons = sorted({int(h) for h in horizons if int(h) > 0})
    if not sorted_horizons:
        raise ValueError("horizons must contain at least one positive integer")

    stats: dict[int, dict[str, float | int]] = {
        h: {
            "valid_scored_samples": 0,
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "pos_err_sum": 0.0,
            "pos_count": 0,
            "hp_err_sum": 0.0,
            "hp_count": 0,
            "bomb_correct": 0,
            "bomb_total": 0,
            "bc_err_sum": 0.0,
            "bc_count": 0,
        }
        for h in sorted_horizons
    }

    t_ctx = int(context_frames)
    max_req_h = sorted_horizons[-1]

    for batch_idx, raw_batch in enumerate(batches_or_loader):
        if max_batches is not None and batch_idx >= int(max_batches):
            break
        batch = _move_batch_to_device(raw_batch, dev)
        latents = batch["latents"]
        bsz, views, frames = int(latents.shape[0]), int(latents.shape[1]), int(latents.shape[2])
        print(
            f"[offline_world][telemetry] batch={batch_idx + 1} B={bsz} V={views} T={frames}",
            flush=True,
        )
        avail_h = frames - t_ctx
        if avail_h <= 0:
            continue

        max_h_batch = min(max_req_h, avail_h)
        t_end_max = t_ctx + max_h_batch
        cond = _normalize_cond_for_rollout(batch, num_views=views, num_frames=t_end_max)
        anchor_vm: torch.Tensor | None = None
        if "view_matrix" in batch and batch["view_matrix"] is not None:
            anchor_vm, anchor_valid = select_anchor_view_matrices(
                batch["view_matrix"].to(device=dev),
                valid_frames=batch.get("valid_frames"),
                camera_valid=batch.get("camera_valid"),
            )
        else:
            anchor_valid = torch.zeros(bsz, dtype=torch.bool, device=dev)
        gen = torch.Generator(device=dev).manual_seed(int(seed) + batch_idx)
        with _cuda_eval_autocast(dev):
            roll = model.rollout(
                latents[:, :, :t_ctx],
                cond,
                num_steps=steps,
                context_frames=t_ctx,
                horizon=max_h_batch,
                causal_window=causal_window,
                generator=gen,
                anchor_view_matrix=anchor_vm,
                anchor_valid=anchor_valid,
            )
        tel = roll.get("telemetry") or {}
        if not tel or "alive" not in batch:
            continue

        valid_frames = batch.get("valid_frames")
        if valid_frames is None:
            valid_frames = torch.ones((bsz, views, t_end_max), dtype=torch.bool, device=dev)
        else:
            valid_frames = valid_frames[:, :, :t_end_max].to(device=dev, dtype=torch.bool)

        tel_valid = batch.get("telemetry_valid")
        if tel_valid is None:
            tel_valid_b = torch.ones(bsz, dtype=torch.bool, device=dev)
        else:
            tel_valid_b = tel_valid.to(device=dev, dtype=torch.bool)

        t_valid = valid_frames.any(dim=1) & tel_valid_b[:, None]

        for h in sorted_horizons:
            if avail_h < h:
                continue
            sl = slice(t_ctx, t_ctx + h)
            tv_h = t_valid[:, sl]  # (B, h)
            st = stats[h]
            st["valid_scored_samples"] = int(st["valid_scored_samples"]) + int(tv_h.any(dim=1).sum().item())
            if not bool(tv_h.any().item()):
                continue

            gt_alive = batch["alive"][:, sl].to(device=dev, dtype=torch.bool) & tv_h.unsqueeze(-1)
            pred_alive = tel["alive"][:, sl].to(device=dev, dtype=torch.bool)
            alive_mask = tv_h.unsqueeze(-1).expand_as(gt_alive)

            st["tp"] = int(st["tp"]) + int((pred_alive & gt_alive & alive_mask).sum().item())
            st["fp"] = int(st["fp"]) + int((pred_alive & ~gt_alive & alive_mask).sum().item())
            st["fn"] = int(st["fn"]) + int((~pred_alive & gt_alive & alive_mask).sum().item())

            pos_mask = alive_mask & gt_alive
            if anchor_valid is not None:
                pos_mask = pos_mask & anchor_valid[:, None, None]
            if "player_positions" in batch and "player_positions" in tel:
                gt_pos = batch["player_positions"][:, sl].to(device=dev, dtype=torch.float32)
                pred_pos = tel["player_positions"][:, sl].to(device=dev, dtype=torch.float32)
                pos_valid = (
                    pos_mask
                    & torch.isfinite(gt_pos).all(dim=-1)
                    & torch.isfinite(pred_pos).all(dim=-1)
                )
                if bool(pos_valid.any().item()):
                    pos_err = torch.linalg.vector_norm(pred_pos - gt_pos, dim=-1)[pos_valid]
                    st["pos_err_sum"] = float(st["pos_err_sum"]) + float(pos_err.sum().item())
                    st["pos_count"] = int(st["pos_count"]) + int(pos_valid.sum().item())

            if "player_hp" in batch and "player_hp" in tel:
                gt_hp = batch["player_hp"][:, sl].to(device=dev, dtype=torch.float32)
                pred_hp = tel["player_hp"][:, sl].to(device=dev, dtype=torch.float32)
                hp_mask = alive_mask & gt_alive
                hp_valid = hp_mask & torch.isfinite(gt_hp) & torch.isfinite(pred_hp)
                if bool(hp_valid.any().item()):
                    hp_err = (pred_hp - gt_hp).abs()[hp_valid]
                    st["hp_err_sum"] = float(st["hp_err_sum"]) + float(hp_err.sum().item())
                    st["hp_count"] = int(st["hp_count"]) + int(hp_valid.sum().item())

            if "bomb_planted" in batch and "bomb_planted" in tel:
                gt_bomb = batch["bomb_planted"][:, sl].to(device=dev, dtype=torch.bool) & tv_h
                pred_bomb = tel["bomb_planted"][:, sl].to(device=dev, dtype=torch.bool)
                st["bomb_correct"] = int(st["bomb_correct"]) + int(((pred_bomb == gt_bomb) & tv_h).sum().item())
                st["bomb_total"] = int(st["bomb_total"]) + int(tv_h.sum().item())

                if "bomb_coords" in batch and "bomb_coords" in tel:
                    gt_bc = batch["bomb_coords"][:, sl].to(device=dev, dtype=torch.float32)
                    pred_bc = tel["bomb_coords"][:, sl].to(device=dev, dtype=torch.float32)
                    bc_valid = (
                        tv_h
                        & gt_bomb
                        & (anchor_valid[:, None] if anchor_valid is not None else True)
                        & torch.isfinite(gt_bc).all(dim=-1)
                        & torch.isfinite(pred_bc).all(dim=-1)
                    )
                    if bool(bc_valid.any().item()):
                        bc_err = torch.linalg.vector_norm(pred_bc - gt_bc, dim=-1)[bc_valid]
                        st["bc_err_sum"] = float(st["bc_err_sum"]) + float(bc_err.sum().item())
                        st["bc_count"] = int(st["bc_count"]) + int(bc_valid.sum().item())
        print(
            f"[offline_world][telemetry] batch={batch_idx + 1} done max_horizon={max_h_batch}",
            flush=True,
        )

    horizons_out: dict[str, dict[str, Any]] = {}
    for h in sorted_horizons:
        st = stats[h]
        n_samples = int(st["valid_scored_samples"])
        tp = int(st["tp"])
        fp = int(st["fp"])
        fn = int(st["fn"])
        f1_denom = 2 * tp + fp + fn
        if n_samples == 0:
            alive_f1: float | None = None
        elif f1_denom == 0:
            alive_f1 = 0.0
        else:
            alive_f1 = float(2 * tp) / float(f1_denom)

        pos_count = int(st["pos_count"])
        hp_count = int(st["hp_count"])
        bomb_total = int(st["bomb_total"])
        bc_count = int(st["bc_count"])

        horizons_out[str(h)] = {
            "horizon_frames": int(h),
            "valid_scored_samples": n_samples,
            "alive_f1": alive_f1,
            "player_pos_error": (float(st["pos_err_sum"]) / pos_count) if pos_count > 0 else None,
            "hp_mae": (float(st["hp_err_sum"]) / hp_count) if hp_count > 0 else None,
            "bomb_planted_acc": (float(st["bomb_correct"]) / bomb_total) if bomb_total > 0 else None,
            "bomb_coords_error": (float(st["bc_err_sum"]) / bc_count) if bc_count > 0 else None,
            "bomb_planted_frames": bc_count,
        }

    return {
        "context_frames": int(t_ctx),
        "horizons": horizons_out,
    }


def _sanitize_for_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    return obj


def _write_json_atomic(data: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f"{out_path.name}.tmp.{os.getpid()}")
    clean = _sanitize_for_json(data)
    text = json.dumps(clean, indent=2, allow_nan=False) + "\n"
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _fmt_num(val: Any, fmt: str = ".4f") -> str:
    if val is None:
        return "n/a"
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return format(val, fmt)
    return str(val)


def _format_summary_table(results: dict[str, Any]) -> str:
    lines: list[str] = ["=== Stage 3 World Model Offline Evaluation ==="]
    lines.append(f"Device: {results.get('device')} | Stage: {results.get('stage')}")

    if "stage3a" in results:
        s3a = results["stage3a"]
        lines.append("\n[Stage 3a Optical-Flow Motion EPE]")
        lines.append(
            f"  recorded={_fmt_num(s3a.get('epe_recorded'))} | "
            f"shuffled={_fmt_num(s3a.get('epe_shuffled'))} | "
            f"rel_reduction={_fmt_num(s3a.get('relative_reduction'))} | "
            f"passes_mira_bar={s3a.get('passes_mira_bar')} | "
            f"valid_pairs={s3a.get('valid_flow_pairs')}"
        )

    if "stage3b" in results:
        s3b = results["stage3b"]
        lines.append("\n[Stage 3b Multi-View Evaluation]")
        if s3b.get("status") == "skipped_single_view":
            lines.append(f"  skipped (single-view data, V={s3b.get('num_views')})")
        else:
            lines.append(
                f"  val_loss={_fmt_num(s3b.get('val_loss'))} | "
                f"reprojection_iou={_fmt_num(s3b.get('reprojection_iou'))} "
                f"(pairs={s3b.get('covisible_pairs')}) | "
                f"recon_depth_warp_iou={_fmt_num(s3b.get('recon_depth_warp_iou'))}"
            )

    if "stage3b_unmatched" in results:
        u3b = results["stage3b_unmatched"]
        lines.append("[Stage 3b Unmatched Control Checkpoint]")
        lines.append(
            f"  val_loss={_fmt_num(u3b.get('val_loss'))} | "
            f"reprojection_iou={_fmt_num(u3b.get('reprojection_iou'))}"
        )

    if "stage3b_seed_comparison" in results:
        cmp_res = results["stage3b_seed_comparison"]
        lines.append("\n[Stage 3b Multi-Seed Paired Comparison]")
        if cmp_res.get("status"):
            lines.append(f"  {cmp_res['status']}")
        else:
            vl = cmp_res["val_loss_reduction"]
            ri = cmp_res["reprojection_iou_improvement"]
            lines.append(
                f"  seeds={cmp_res['num_seeds']} ({cmp_res['backend']}) | "
                f"val_loss_diff={_fmt_num(vl['mean_diff'])} (p={_fmt_num(vl['p_value'], '.4g')}) | "
                f"iou_diff={_fmt_num(ri['mean_diff'])} (p={_fmt_num(ri['p_value'], '.4g')}) | "
                f"significant_both={cmp_res['significant_both']}"
            )

    if "rollout_telemetry" in results:
        rt = results["rollout_telemetry"]
        lines.append(f"\n[Rollout Telemetry Metrics (context_frames={rt.get('context_frames')})]")
        lines.append(
            "  horizon | samples | alive_f1 | pos_err  | hp_mae  | bomb_acc | bomb_pos_err"
        )
        for h_key, h_vals in rt.get("horizons", {}).items():
            lines.append(
                f"  {h_key:>7} | {h_vals['valid_scored_samples']:>7} | "
                f"{_fmt_num(h_vals.get('alive_f1')):>8} | "
                f"{_fmt_num(h_vals.get('player_pos_error'), '.2f'):>8} | "
                f"{_fmt_num(h_vals.get('hp_mae'), '.2f'):>7} | "
                f"{_fmt_num(h_vals.get('bomb_planted_acc')):>8} | "
                f"{_fmt_num(h_vals.get('bomb_coords_error'), '.2f'):>12}"
            )

    return "\n".join(lines)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline evaluation for Stage 3 cs2rl FactDiT world models."
    )
    parser.add_argument("--config", type=str, default="configs/world_model.yaml")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--unmatched-checkpoint", type=str, default=None)
    parser.add_argument("--synced-runs-json", type=str, default=None)
    parser.add_argument("--unmatched-runs-json", type=str, default=None)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--allow-mps", action="store_true")
    parser.add_argument(
        "--stage",
        type=str,
        choices=("smoke", "smoke_recon", "stage3a", "stage3b", "stage3b_synced", "stage3b_unmatched", "all"),
        default="all",
    )
    parser.add_argument("--horizons", type=int, nargs="+", default=None)
    parser.add_argument("--context-frames", type=int, default=None)
    parser.add_argument("--vae-backend", type=str, choices=("diffusers", "mock"), default=None)
    parser.add_argument("--vae-model-id", type=str, default=None)
    parser.add_argument("--flow-backend", type=str, choices=("raft", "simple"), default=None)
    parser.add_argument(
        "--no-raft-weights",
        action="store_true",
        help="Initialize raft_small with random weights instead of downloading pretrained weights.",
    )
    parser.add_argument("--num-steps", type=int, default=None)
    parser.add_argument("--causal-window", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--allow-unsafe-pickle", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run a fast bounded smoke/held-out evaluation without requiring full 1k multi-seed paths.",
    )
    parser.add_argument("--out-json", type=str, default=None)
    return parser


def _load_yaml_config(config_path: str | Path) -> dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as fh:
        loaded = yaml.safe_load(fh)
    return loaded if isinstance(loaded, dict) else {}


def _load_runs_json(path: str | Path) -> Any:
    with open(Path(path), encoding="utf-8") as fh:
        return json.load(fh)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    dev = resolve_eval_device(args.device, allow_mps=args.allow_mps)
    yaml_cfg = _load_yaml_config(args.config)
    eval_cfg = yaml_cfg.get("eval", {}) if isinstance(yaml_cfg.get("eval"), dict) else {}
    vae_cfg = yaml_cfg.get("vae", {}) if isinstance(yaml_cfg.get("vae"), dict) else {}

    raw_stage = str(args.stage)
    stage_norm = {
        "smoke_recon": "smoke",
        "stage3b_synced": "stage3b",
        "stage3b_unmatched": "stage3b",
    }.get(raw_stage, raw_stage)

    horizons = (
        list(args.horizons)
        if args.horizons is not None
        else [int(h) for h in eval_cfg.get("rollout_horizons_frames", [40, 80, 120])]
    )
    context_frames = (
        int(args.context_frames)
        if args.context_frames is not None
        else int(eval_cfg.get("rollout_context_frames", 8))
    )
    num_steps = (
        int(args.num_steps)
        if args.num_steps is not None
        else int(eval_cfg.get("num_denoise_steps", 16))
    )
    max_batches = args.max_batches
    causal_window = args.causal_window
    if args.dry_run:
        if max_batches is None:
            max_batches = 2
        if args.num_steps is None:
            num_steps = min(num_steps, 4)
        if causal_window is None:
            data_cfg = yaml_cfg.get("data", {}) if isinstance(yaml_cfg.get("data"), dict) else {}
            causal_window = int(data_cfg.get("window_frames", 32))

    vae_backend = args.vae_backend or str(vae_cfg.get("backend", "diffusers"))
    vae_model_id = args.vae_model_id or str(vae_cfg.get("model_id", "madebyollin/sdxl-vae-fp16-fix"))
    if args.flow_backend is not None:
        flow_backend = args.flow_backend
    else:
        flow_model_name = str(eval_cfg.get("flow_model", "raft_small"))
        flow_backend = "raft" if "raft" in flow_model_name else "simple"

    results: dict[str, Any] = {
        "stage": raw_stage,
        "device": str(dev),
        "seed": int(args.seed),
        "dry_run": bool(args.dry_run),
    }

    has_seed_jsons = args.synced_runs_json is not None and args.unmatched_runs_json is not None
    if stage_norm == "stage3b" and has_seed_jsons and args.checkpoint is None:
        synced_runs = _load_runs_json(args.synced_runs_json)
        unmatched_runs = _load_runs_json(args.unmatched_runs_json)
        results["stage3b_seed_comparison"] = compare_stage3b_seeds(synced_runs, unmatched_runs)
        print(_format_summary_table(results))
        if args.out_json is not None:
            _write_json_atomic(results, Path(args.out_json))
        return 0

    if args.checkpoint is None or args.data_dir is None:
        parser.error("--checkpoint and --data-dir are required unless running --stage stage3b with seed JSONs")

    ckpt_stage_hint = raw_stage if raw_stage in ("smoke_recon", "stage3a", "stage3b_synced", "stage3b_unmatched") else None
    model, model_cfg, meta = load_world_model_checkpoint(
        args.checkpoint,
        yaml_cfg if yaml_cfg else None,
        stage=ckpt_stage_hint,
        device=dev,
        allow_mps=args.allow_mps,
        allow_unsafe_pickle=args.allow_unsafe_pickle,
    )
    results["checkpoint"] = str(args.checkpoint)
    if "global_step" in meta:
        results["global_step"] = int(meta["global_step"])

    need_vae = stage_norm in ("smoke", "stage3a", "stage3b", "all")
    vae: torch.nn.Module | None = None
    scaling_factor = float(vae_cfg.get("scaling_factor", 0.13025))
    if need_vae:
        vae, scaling_factor, _ = build_eval_vae(
            vae_backend,
            vae_model_id,
            dev,
            allow_mps=args.allow_mps,
            latent_channels=model_cfg.latent_channels,
            scaling_factor=scaling_factor,
        )

    if stage_norm in ("smoke", "stage3a", "all"):
        assert vae is not None
        ds_3a = LatentShardDataset(
            args.data_dir,
            num_views=1,
            expand_views=True,
            allow_unsafe_pickle=args.allow_unsafe_pickle,
            seed=args.seed,
        )
        if len(ds_3a) == 0:
            ds_3a = LatentShardDataset(
                args.data_dir,
                num_views=1,
                expand_views=False,
                view_selection="first",
                allow_unsafe_pickle=args.allow_unsafe_pickle,
                seed=args.seed,
            )
        loader_3a = DataLoader(
            ds_3a,
            batch_size=int(args.batch_size),
            shuffle=False,
            collate_fn=world_collate_fn,
        )
        results["stage3a"] = evaluate_stage3a_epe(
            model,
            loader_3a,
            vae,
            scaling_factor=scaling_factor,
            context_frames=context_frames,
            num_denoise_steps=num_steps,
            causal_window=causal_window,
            flow_backend=flow_backend,
            raft_weights=not args.no_raft_weights,
            exclude_dead_frames=bool(eval_cfg.get("exclude_dead_frames", True)),
            exclude_scope_transitions=bool(eval_cfg.get("exclude_scope_transitions", True)),
            scope_fx_delta_threshold=float(eval_cfg.get("scope_fx_delta_threshold", 0.1)),
            scope_transition_dilation=int(eval_cfg.get("scope_transition_dilation", 1)),
            mira_threshold=float(eval_cfg.get("stage3a_target_epe_reduction", 0.142)),
            max_batches=max_batches,
            seed=args.seed,
            device=dev,
            allow_mps=args.allow_mps,
        )

    if stage_norm in ("smoke", "stage3b", "all"):
        assert vae is not None
        ds_3b = LatentShardDataset(
            args.data_dir,
            allow_unsafe_pickle=args.allow_unsafe_pickle,
            seed=args.seed,
        )
        min_views = int(eval_cfg.get("reprojection_iou_min_views", 2))
        first_v = int(ds_3b[0]["latents"].shape[0]) if len(ds_3b) > 0 else 0
        if first_v >= min_views:
            loader_3b = DataLoader(
                ds_3b,
                batch_size=int(args.batch_size),
                shuffle=False,
                collate_fn=world_collate_fn,
            )
            results["stage3b"] = evaluate_stage3b_multiview(
                model,
                loader_3b,
                vae,
                scaling_factor=scaling_factor,
                context_frames=context_frames,
                num_denoise_steps=num_steps,
                causal_window=causal_window,
                min_views=min_views,
                max_batches=max_batches,
                seed=args.seed,
                device=dev,
                allow_mps=args.allow_mps,
            )
            if args.unmatched_checkpoint is not None:
                unm_model, _, _ = load_world_model_checkpoint(
                    args.unmatched_checkpoint,
                    yaml_cfg if yaml_cfg else None,
                    device=dev,
                    allow_mps=args.allow_mps,
                    allow_unsafe_pickle=args.allow_unsafe_pickle,
                )
                results["stage3b_unmatched"] = evaluate_stage3b_multiview(
                    unm_model,
                    loader_3b,
                    vae,
                    scaling_factor=scaling_factor,
                    context_frames=context_frames,
                    num_denoise_steps=num_steps,
                    causal_window=causal_window,
                    min_views=min_views,
                    max_batches=max_batches,
                    seed=args.seed,
                    device=dev,
                    allow_mps=args.allow_mps,
                )
        else:
            results["stage3b"] = {
                "status": "skipped_single_view",
                "num_views": first_v,
            }

        if has_seed_jsons:
            synced_runs = _load_runs_json(args.synced_runs_json)
            unmatched_runs = _load_runs_json(args.unmatched_runs_json)
            results["stage3b_seed_comparison"] = compare_stage3b_seeds(synced_runs, unmatched_runs)
        else:
            results["stage3b_seed_comparison"] = {"status": "skipped_no_seed_runs"}

    if stage_norm in ("smoke", "all"):
        ds_tel = LatentShardDataset(
            args.data_dir,
            allow_unsafe_pickle=args.allow_unsafe_pickle,
            seed=args.seed,
        )
        loader_tel = DataLoader(
            ds_tel,
            batch_size=int(args.batch_size),
            shuffle=False,
            collate_fn=world_collate_fn,
        )
        results["rollout_telemetry"] = evaluate_rollout_telemetry(
            model,
            loader_tel,
            device=dev,
            allow_mps=args.allow_mps,
            context_frames=context_frames,
            horizons=horizons,
            num_denoise_steps=num_steps,
            causal_window=causal_window,
            max_batches=max_batches,
            seed=args.seed,
        )

    print(_format_summary_table(results))
    if args.out_json is not None:
        _write_json_atomic(results, Path(args.out_json))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
