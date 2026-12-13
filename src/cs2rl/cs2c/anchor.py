"""Real-frame anchor for cs2.c PPO and the offline real-frame gates (docs/cs2c_pixel_rl.md, long-run plan).

The PPO policy keeps v2's frozen DINOv2 backbone, so a real frame's backbone feature is the same for v2 and
for every checkpoint trained from it. A cache therefore stores, once, for every target step of our saved
live chunks: the frame features of its 16-frame window (frames shared, indexed), v2's action logits there,
and the step's labels (enemy in view, teammate in view, the teacher's turn and fire). Training and the gates
then run only the temporal head on real windows.

- `build_cache`: chunks -> cache dict (features computed with the given policy; v2 for anchors).
- `AnchorSet`: the cache on a device; `sample` returns windows, v2 logits and labels for B target steps.
- `anchor_losses`: forward KL(pi_v2 || pi) over all heads on real windows, BCE(fire, 0) on real
  windows with no enemy in view (teammate-only included), and the fire head's KL on enemy windows.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from cs2rl.live.ppo import _bernoulli_kl, _categorical_kl, jpeg_round_trip

CTX = 16
FIRE = 7
HEADS = ("pitch_logits", "yaw_logits", "button_logits", "weapon_logits")


def chunk_update(path: Path) -> int:
    m = re.search(r"chunk_u(\d+)_", Path(path).name)
    return int(m.group(1)) if m else -1


def backbone_hash(policy: torch.nn.Module) -> str:
    """Fingerprint of the frozen backbone the cached features came from."""
    h = hashlib.sha256()
    for p in policy.backbone.parameters():
        h.update(p.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def last_step(outputs: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    return {k: v[:, -1] for k, v in outputs.items() if torch.is_tensor(v) and v.ndim >= 2}


def windows(feats: torch.Tensor, tgt: torch.Tensor, start: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`[B, CTX, D]` windows ending at frame `tgt` (global index), never before the chunk's first frame."""
    offs = torch.arange(-(CTX - 1), 1, device=tgt.device)
    idx = tgt[:, None] + offs[None, :]
    valid = idx >= start[:, None]
    win = feats[torch.maximum(idx, start[:, None])]
    return win.float() * valid[..., None], valid


@torch.no_grad()
def build_cache(
    policy: torch.nn.Module,
    chunk_files: Iterable[Path],
    device: torch.device,
    *,
    jpeg_quality: int | None = None,
    frame_batch: int = 32,
) -> dict[str, Any]:
    """Features, v2-head logits and labels for every target step of `chunk_files` (unreadable chunks skipped)."""
    policy.eval()
    feats: list[torch.Tensor] = []
    rows: dict[str, list] = {k: [] for k in ("tgt", "start", "enemy", "mate", "lab_dp", "lab_dy", "lab_fire")}
    logits: dict[str, list[torch.Tensor]] = {k: [] for k in HEADS}
    skipped: list[str] = []
    n_frames = 0
    for f in chunk_files:
        try:
            with np.load(f) as z:
                ch = {k: z[k] for k in ("rgb", "ctx_len", "aux_enemy_los", "aux_teammate_vis",
                                        "target_delta_pitch", "target_delta_yaw", "target_buttons")}  # fmt: skip
        except Exception:  # noqa: BLE001 - a truncated chunk (e.g. fl1 u0074_011296) is skipped and listed
            skipped.append(str(f))
            continue
        rgb = ch["rgb"]
        if jpeg_quality is not None:
            rgb = np.stack([jpeg_round_trip(x, jpeg_quality) for x in rgb])
        n_t = int(ch["aux_enemy_los"].shape[0])
        ctx = int(ch["ctx_len"])
        x = torch.from_numpy(rgb).to(device).permute(0, 3, 1, 2)
        ff = torch.cat([policy.encode_frames(x[i : i + frame_batch])[0].float() for i in range(0, len(x), frame_batch)])
        start = n_frames
        tgt = torch.arange(ctx, ctx + n_t, device=device) + start
        feats.append(ff.half().cpu())
        all_feats = ff  # this chunk's frames only: windows never cross chunk starts
        win, valid = windows(all_feats, tgt - start, torch.zeros_like(tgt))
        outs = last_step(policy.forward_from_frame_features(win, valid_frames=valid))
        for k in HEADS:
            logits[k].append(outs[k].half().cpu())
        rows["tgt"].append(tgt.cpu())
        rows["start"].append(torch.full((n_t,), start, dtype=torch.long))
        rows["enemy"].append(torch.from_numpy(ch["aux_enemy_los"] > 0.5))
        rows["mate"].append(torch.from_numpy(ch["aux_teammate_vis"] > 0.5))
        rows["lab_dp"].append(torch.from_numpy(ch["target_delta_pitch"].astype(np.float32)))
        rows["lab_dy"].append(torch.from_numpy(ch["target_delta_yaw"].astype(np.float32)))
        rows["lab_fire"].append(torch.from_numpy(ch["target_buttons"][:, FIRE] > 0.5))
        n_frames += len(rgb)
    out: dict[str, Any] = {"feats": torch.cat(feats)}
    out.update({k: torch.cat(v) for k, v in rows.items()})
    out.update({f"v2_{k}": torch.cat(v) for k, v in logits.items()})
    out["meta"] = {"backbone": backbone_hash(policy), "jpeg_quality": jpeg_quality, "skipped": skipped,
                   "targets": int(out["tgt"].numel()), "frames": n_frames}  # fmt: skip
    return out


class AnchorSet:
    """A cache on one device, sampled in minibatches of target steps."""

    def __init__(self, cache: Mapping[str, Any], device: torch.device, *, expect_backbone: str | None = None) -> None:
        if expect_backbone is not None and cache["meta"]["backbone"] != expect_backbone:
            raise ValueError("anchor cache features come from a different backbone than this policy")
        self.meta = dict(cache["meta"])
        self.t = {k: v.to(device) for k, v in cache.items() if torch.is_tensor(v)}
        self.n = int(self.t["tgt"].numel())
        self.device = device

    def batch(self, idx: torch.Tensor) -> dict[str, torch.Tensor]:
        win, valid = windows(self.t["feats"], self.t["tgt"][idx], self.t["start"][idx])
        b = {"win": win, "valid": valid}
        for k in ("enemy", "mate", "lab_dp", "lab_dy", "lab_fire"):
            b[k] = self.t[k][idx]
        for k in HEADS:
            b[f"v2_{k}"] = self.t[f"v2_{k}"][idx].float()
        return b

    def sample(self, n: int, gen: torch.Generator | None = None) -> dict[str, torch.Tensor]:
        idx = torch.randint(0, self.n, (n,), device=self.device, generator=gen)
        return self.batch(idx)


def anchor_losses(
    outs: Mapping[str, torch.Tensor], b: Mapping[str, torch.Tensor], *, nofire_v2_max: float = 1.0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`(kl, nofire, fire_kl_vis)` for policy outputs `outs` (last step) on anchor batch `b`.

    kl: forward KL(pi_v2 || pi), summed over the pitch, yaw, 12 button and weapon heads, mean over the batch.
    nofire: BCE of the fire logit against 0 on windows whose last frame has no enemy in view (0 if none),
    restricted to windows where v2's own fire probability is below `nofire_v2_max` (1 = all of them).
    fire_kl_vis: the fire head's KL(pi_v2 || pi) on windows with an enemy in view (0 if none).
    """
    kl = (
        _categorical_kl(b["v2_pitch_logits"], outs["pitch_logits"].float())
        + _categorical_kl(b["v2_yaw_logits"], outs["yaw_logits"].float())
        + _bernoulli_kl(b["v2_button_logits"], outs["button_logits"].float()).sum(-1)
        + _categorical_kl(b["v2_weapon_logits"], outs["weapon_logits"].float())
    ).mean()
    fire_logit = outs["button_logits"][..., FIRE].float()
    no_enemy = ~b["enemy"]
    if nofire_v2_max < 1.0:
        no_enemy = no_enemy & (torch.sigmoid(b["v2_button_logits"][..., FIRE].float()) < nofire_v2_max)
    if bool(no_enemy.any()):
        nofire = F.binary_cross_entropy_with_logits(fire_logit[no_enemy], torch.zeros_like(fire_logit[no_enemy]))
    else:
        nofire = fire_logit.sum() * 0.0
    vis = b["enemy"]
    if bool(vis.any()):
        fire_kl_vis = _bernoulli_kl(b["v2_button_logits"][vis][..., FIRE : FIRE + 1], outs["button_logits"][vis][..., FIRE : FIRE + 1].float()).mean()
    else:
        fire_kl_vis = fire_logit.sum() * 0.0
    return kl, nofire, fire_kl_vis


def split_files(store_dirs: Iterable[str | Path], holdout_min_update: int, holdout_dirs: Iterable[str | Path] = ()) -> tuple[list[Path], list[Path]]:
    """(train, held-out) chunk files: held out = update >= `holdout_min_update`, plus everything in `holdout_dirs`."""
    train, held = [], []
    for d in store_dirs:
        for f in sorted(Path(d).glob("chunk_*.npz")):
            (held if chunk_update(f) >= holdout_min_update else train).append(f)
    for d in holdout_dirs:
        held.extend(sorted(Path(d).glob("chunk_*.npz")))
    return train, held
