"""Direct 16 Hz Visual RL / CounterStrike-10K agent for StrikeBench v2.

Runs a `VisualActionPolicy` (DINOv2-S + 4-layer causal transformer + spatial aim readout,
pretrained on CounterStrike-10K human Dust II gameplay) directly on real 3D Metal POV frames
at 16 Hz on Apple Silicon MPS, enabling head-to-head battles against LLMs, VLMs, or other RL
checkpoints inside StrikeBench.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cs2rl.data.schema import NUM_BUTTONS
from cs2rl.live.ppo import decode_eval_action, load_stage2_actor
from cs2rl.models.action_space import ActionSpace, ActionSpaceConfig
from cs2rl.models.policy import VisualActionPolicy
from cs2rl.strikebench.agents import AgentResponse, TacticalAgent
from cs2rl.strikebench.observer import LegalBriefing
from cs2rl.strikebench.orders import TacticalOrder

DEFAULT_CS10K_CANDIDATES: tuple[str, ...] = (
    os.environ.get("CS2RL_VISUAL_CKPT", ""),
    "/Users/ian/.t3/worktrees/rlGame/data-10k-325cd37eab55cece/checkpoints/arm_c_1142h_best_13k.pt",
    "/Users/ian/.t3/worktrees/rlGame/data-10k-325cd37eab55cece/checkpoints/arm_b_40k_best_13k.pt",
    "checkpoints/arm_c_1142h_best_13k.pt",
)

_MODEL_CACHE: dict[tuple[str, str], tuple[VisualActionPolicy, ActionSpace]] = {}
_CACHE_LOCK = threading.Lock()


def find_default_cs10k_checkpoint() -> str:
    """Locate the default CounterStrike-10K VisualActionPolicy checkpoint on disk."""
    for p in DEFAULT_CS10K_CANDIDATES:
        if p and Path(p).is_file():
            return p
    raise FileNotFoundError(
        "No CounterStrike-10K VisualActionPolicy checkpoint found. "
        "Pass 'rl_visual:/path/to/checkpoint.pt' or set CS2RL_VISUAL_CKPT."
    )


def _select_device(device: str | None = None) -> torch.device:
    if device:
        return torch.device(device)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _get_cached_policy(
    ckpt_path: str,
    device: torch.device,
) -> tuple[VisualActionPolicy, ActionSpace]:
    key = (str(Path(ckpt_path).resolve()), str(device))
    with _CACHE_LOCK:
        cached = _MODEL_CACHE.get(key)
        if cached is not None:
            return cached
        policy, raw_cfg = load_stage2_actor(ckpt_path, device=device, freeze_backbone=True)
        policy.eval()
        as_cfg = raw_cfg.get("action_space") if isinstance(raw_cfg, dict) else None
        if isinstance(as_cfg, dict):
            space = ActionSpace(
                ActionSpaceConfig(
                    pitch_bins=int(as_cfg.get("pitch_bins", 65)),
                    yaw_bins=int(as_cfg.get("yaw_bins", 65)),
                    max_pitch_deg=float(as_cfg.get("max_pitch_deg", 30.0)),
                    max_yaw_deg=float(as_cfg.get("max_yaw_deg", 90.0)),
                    mu_pitch=float(as_cfg.get("mu_pitch", 40.0)),
                    mu_yaw=float(as_cfg.get("mu_yaw", 80.0)),
                )
            )
        else:
            space = ActionSpace()
        _MODEL_CACHE[key] = (policy, space)
        return policy, space


class VisualPolicyAgent(TacticalAgent):
    """Direct 16 Hz pixel-to-action agent running a CounterStrike-10K `VisualActionPolicy` on MPS."""

    is_direct_pixel_agent: bool = True

    def __init__(
        self,
        checkpoint_path: str | None = None,
        *,
        name: str | None = None,
        device: str | None = None,
        ctx_len: int = 16,
        fire_threshold: float = 0.35,
        button_threshold: float = 0.45,
        aim_deterministic: bool = True,
    ) -> None:
        self.checkpoint_path = checkpoint_path or find_default_cs10k_checkpoint()
        self.name = name or f"rl_visual:{Path(self.checkpoint_path).stem}"
        self.device = _select_device(device)
        self.ctx_len = int(ctx_len)
        self.fire_threshold = float(fire_threshold)
        self.button_threshold = float(button_threshold)
        self.aim_deterministic = bool(aim_deterministic)

        self.policy, self.space = _get_cached_policy(self.checkpoint_path, self.device)
        self._pitch_centers = np.asarray(self.space.pitch_centers, dtype=np.float32)
        self._yaw_centers = np.asarray(self.space.yaw_centers, dtype=np.float32)
        self._d_model = int(self.policy.cfg.d_model)

        # Per-slot temporal context ring buffers for multi-player teams.
        self._rings: dict[int, torch.Tensor] = {}
        self._valids: dict[int, torch.Tensor] = {}
        self._last_aux: dict[int, dict[str, float]] = {}

    def reset_round(self) -> None:
        self._rings.clear()
        self._valids.clear()
        self._last_aux.clear()

    def _slot_buffers(self, slot: int) -> tuple[torch.Tensor, torch.Tensor]:
        if slot not in self._rings:
            self._rings[slot] = torch.zeros(
                (1, self.ctx_len, self._d_model), dtype=torch.float32, device=self.device
            )
            self._valids[slot] = torch.zeros((1, self.ctx_len), dtype=torch.bool, device=self.device)
        return self._rings[slot], self._valids[slot]

    @torch.no_grad()
    def act_from_pixels(
        self,
        slot: int,
        rgb_hwc: np.ndarray,
    ) -> tuple[float, float, np.ndarray]:
        """Compute `(delta_pitch, delta_yaw, buttons[12])` directly from a 3D Metal RGB frame."""
        ring, valid = self._slot_buffers(slot)
        frame = torch.from_numpy(np.ascontiguousarray(rgb_hwc)).to(self.device)
        # encode_frames expects [N, 3, H, W] uint8 or float
        chw = frame.permute(2, 0, 1).unsqueeze(0).contiguous()
        feat, _ = self.policy.encode_frames(chw)

        ring = torch.roll(ring, -1, dims=1)
        valid = torch.roll(valid, -1, dims=1)
        ring[:, -1] = feat.float()
        valid[:, -1] = True
        self._rings[slot] = ring
        self._valids[slot] = valid

        outs = self.policy.forward_from_frame_features(ring, valid_frames=valid)
        last = {k: v[:, -1] for k, v in outs.items() if torch.is_tensor(v) and v.ndim >= 2}
        act = decode_eval_action(
            last,
            aim_deterministic=self.aim_deterministic,
            fire_threshold=self.fire_threshold,
        )

        p_bin = int(act["pitch_bin"][0].item())
        y_bin = int(act["yaw_bin"][0].item())
        btns = act["buttons"][0].detach().cpu().numpy().astype(np.float32)
        if btns.size < NUM_BUTTONS:
            padded = np.zeros(NUM_BUTTONS, dtype=np.float32)
            padded[: btns.size] = btns
            btns = padded

        dp = float(self._pitch_centers[p_bin])
        dy = float(self._yaw_centers[y_bin])

        aux: dict[str, float] = {}
        if "enemy_los_logits" in last:
            aux["enemy_los_prob"] = float(torch.sigmoid(last["enemy_los_logits"][0]).item())
        if "crosshair_enemy_logits" in last:
            aux["crosshair_prob"] = float(torch.sigmoid(last["crosshair_enemy_logits"][0]).item())
        self._last_aux[slot] = aux

        return dp, dy, btns

    def decide(
        self,
        briefing: LegalBriefing,
        trigger_reasons: tuple[str, ...],
        *,
        pov_rgb: np.ndarray | None = None,
    ) -> AgentResponse:
        """Telemetry-only summary order for the StrikeBench decision log (control runs at 16 Hz)."""
        t0 = time.perf_counter()
        aux = self._last_aux.get(briefing.self_state.slot, {})
        los_p = aux.get("enemy_los_prob", 0.0)
        xhair_p = aux.get("crosshair_prob", 0.0)
        order = TacticalOrder(
            verb="push_and_clear",
            callout=briefing.self_state.callout,
            reasoning=f"16Hz VisualActionPolicy (los_p={los_p:.2f}, xhair_p={xhair_p:.2f})",
        )
        return AgentResponse(order=order, latency_ms=(time.perf_counter() - t0) * 1000.0)
