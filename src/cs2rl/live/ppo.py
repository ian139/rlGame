"""Online Asymmetric Actor-Critic PPO trainer warm-started from Stage 1 critic + Stage 2b policy.

Supports single or parallel vectorized live CS2 environments with batched GPU inference,
Stage 2b KL anchoring, frozen-backbone fastpath, and fixed-seed combat scenario evaluation.
"""

from __future__ import annotations

import copy
import io
import json
import logging
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Bernoulli, Categorical

from cs2rl.data.parquet_trajectory import GLOBAL_FEATURE_DIM, PLAYER_FEATURE_DIM, NormStats
from cs2rl.live.live_env import LiveCS2Env, episode_win_score
from cs2rl.live.protocol import LiveVisibilityTargets, project_visible_enemies
from cs2rl.live.scenarios import FAST_EVAL_SCENARIO_NAMES, CombatScenario, resolve_scenarios
from cs2rl.live.vec_live_env import VectorizedLiveCS2Env
from cs2rl.models.action_space import BUTTON_NAMES, ActionSpace
from cs2rl.models.critic import SetIQLCritic, SetIQLCriticConfig
from cs2rl.models.policy import (
    VisualActionPolicy,
    build_policy_from_config,
)

logger = logging.getLogger(__name__)


ACTION_GROUP_NAMES: tuple[str, ...] = (
    "pitch",
    "yaw",
    "fire",
    "movement",
    "other_buttons",
    "weapon",
)
NUM_ACTION_GROUPS = len(ACTION_GROUP_NAMES)
EVAL_FIRE_THRESHOLD = 0.35
EVAL_AIM_TEMPERATURE = 0.25
_FIRE_BTN_INDEX = BUTTON_NAMES.index("fire")
_MOVEMENT_BTN_INDICES: tuple[int, ...] = tuple(
    BUTTON_NAMES.index(n) for n in ("forward", "back", "left", "right", "jump", "duck", "walk")
)
_OTHER_BTN_INDICES: tuple[int, ...] = tuple(
    BUTTON_NAMES.index(n) for n in ("rightclick", "reload", "inspect", "use")
)
# Rifle micro-combat mask. `reload` and `jump` are included because a sampled reload locks out
# firing for ~2.5 s mid-peek and a sampled jump ruins rifle accuracy (an empty clip still
# reloads by itself). Masked heads stay in the KL anchor so they do not drift.
_COMBAT_MASKED_BTN_INDICES: tuple[int, ...] = tuple(
    BUTTON_NAMES.index(n) for n in ("rightclick", "inspect", "use", "reload", "jump")
)
_COMBAT_ACTIVE_BTN_INDICES: tuple[int, ...] = tuple(
    i for i in range(len(BUTTON_NAMES)) if i not in _COMBAT_MASKED_BTN_INDICES
)


@dataclass(frozen=True)
class OnlinePPOConfig:
    """Hyperparameters for online PPO with Stage 2b KL anchor and Stage 1 privileged critic."""

    policy_checkpoint: str = "runs/stage2b_awr/best.pt"
    kl_anchor_checkpoint: str | None = None
    model_overrides: dict[str, Any] | None = None
    critic_checkpoint: str = "runs/stage1/best_critic.pt"
    norm_stats_path: str | None = "runs/stage1/norm_stats.json"
    output_dir: str = "runs/online_ppo"
    resume_checkpoint: str | None = None

    total_updates: int = 500
    rollout_steps: int = 1024  # Total env steps collected across all parallel workers per update
    context_len: int = 16
    chunk_len: int = 16
    ppo_epochs: int = 3
    minibatch_chunks: int = 8
    critic_warmup_updates: int = 0  # Freeze actor for first N updates to calibrate critic
    per_group_ppo_clipping: bool = True  # Separate clipped surrogate per factorized action group
    combat_action_mask: bool = False  # Hard-mask weapon_class=0 and non-combat/reload/jump buttons
    kl_mode: str = "forward"  # "forward": KL(pi_theta || pi_ref); "vpt": KL(pi_ref || pi_theta)
    use_history_critic: bool = False  # Condition critic V(h_t.detach(), s_priv) on actor hidden

    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    kl_coef: float = 0.15
    kl_decay: float = 0.995  # Multiplicative decay per actor update
    kl_min_coef: float = 0.02
    target_kl: float | None = 0.15
    ent_coef: float = 0.001
    vf_coef: float = 0.5
    max_grad_norm: float = 1.0

    # Live server-projected auxiliary grounding retention (Phase B PPO).
    aux_coef: float = 0.0
    aux_heatmap_weight: float = 1.0
    aux_heatmap_pos_weight: float = 12.0
    aux_los_weight: float = 0.5
    aux_crosshair_weight: float = 0.5

    # Good-Episode Self-Imitation / Online AWR replay on episodes with damage or kills.
    sil_coef: float = 0.0
    sil_max_steps: int = 1024
    sil_batch_chunks: int = 4
    sil_min_damage: float = 1.0

    actor_lr: float = 2.0e-5
    backbone_lr_scale: float = 0.1
    freeze_backbone: bool = True  # Default True for fast hillclimbing; toggleable
    freeze_spatial_encoder: bool = False  # False lets spatial adapter adapt to live CS2 frames
    cache_backbone_tokens: bool = True  # Cache frozen visual representations across PPO epochs
    compile_backbone: bool = False  # Keep False on Blackwell multi-worker fleets (eager BF16 avoids CUDAGraph buffer corruption)
    critic_lr: float = 2.0e-4
    weight_decay: float = 0.01

    temperature: float = 1.0
    precision: str = "bf16"
    save_every_updates: int = 5
    keep_last_checkpoints: int = 5
    keep_milestone_every: int = 25
    eval_every_updates: int = 25
    eval_repeats: int = 2
    # Eval decoder (see `decode_eval_action`); shared with DAgger eval and `record_eval_reel.py`.
    eval_aim_deterministic: bool = True
    eval_aim_temperature: float = EVAL_AIM_TEMPERATURE
    eval_fire_threshold: float = EVAL_FIRE_THRESHOLD
    eval_aim_mode: str = "argmax"  # "expected": nearest bin to the expected aim angle
    # JPEG round trip of the policy's RGB input at this quality (None: raw frames). For checkpoints
    # whose backbone trained on compressed video frames and collapses on raw live frames.
    eval_jpeg_quality: int | None = None
    eval_seed: int = 12345
    seed: int = 42

    # Bot difficulty curriculum promotion (0 -> 1 -> 2).
    curriculum_enabled: bool = False
    curriculum_difficulties: tuple[int, ...] = (0, 1, 2)
    curriculum_promote_win_rate: float = 0.65
    curriculum_promote_kills_per_ep: float = 0.0
    curriculum_promote_streak: int = 1

    def __post_init__(self) -> None:
        for name in (
            "aux_coef",
            "aux_heatmap_weight",
            "aux_heatmap_pos_weight",
            "aux_los_weight",
            "aux_crosshair_weight",
        ):
            val = float(getattr(self, name))
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} must be finite and >= 0, got {val}")
        if int(self.curriculum_promote_streak) < 1:
            raise ValueError(
                f"curriculum_promote_streak must be >= 1, got {self.curriculum_promote_streak}"
            )
        if not isinstance(self.curriculum_difficulties, tuple):
            object.__setattr__(
                self,
                "curriculum_difficulties",
                tuple(int(d) for d in self.curriculum_difficulties),
            )


def _materialize_policy_config(
    policy: VisualActionPolicy,
    base_cfg: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize effective `VisualActionPolicyConfig` so resumed checkpoints match `state_dict`."""
    saved_cfg = copy.deepcopy(dict(base_cfg)) if base_cfg else {}
    model_dict = asdict(policy.cfg)
    action_space_dict = model_dict.pop("action_space")
    saved_cfg["model"] = model_dict
    saved_cfg["action_space"] = action_space_dict
    return saved_cfg


def load_stage2_actor(
    checkpoint_path: str | Path,
    *,
    device: torch.device | str = "cpu",
    freeze_backbone: bool = True,
    model_overrides: Mapping[str, Any] | None = None,
) -> tuple[VisualActionPolicy, dict[str, Any]]:
    """Load a Stage 2b or Phase A DAgger `VisualActionPolicy` checkpoint without downloads."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Policy checkpoint not found: {ckpt_path}")

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_cfg = dict(payload.get("config") or {}) if isinstance(payload, Mapping) else {}
    effective_overrides: dict[str, Any] = dict(model_overrides) if model_overrides else {}
    effective_overrides["pretrained"] = False
    effective_overrides["freeze_backbone"] = bool(freeze_backbone)
    if freeze_backbone and "unfreeze_backbone_layers" not in effective_overrides:
        effective_overrides["unfreeze_backbone_layers"] = 0
    cfg_base = copy.deepcopy(raw_cfg) if raw_cfg else {"model": {}}
    policy, _ = build_policy_from_config(cfg_base, model_overrides=effective_overrides)

    raw_sd = None
    if isinstance(payload, Mapping):
        for key in ("model", "model_state_dict", "state_dict"):
            if isinstance(payload.get(key), Mapping):
                raw_sd = payload[key]
                break
    if raw_sd is None:
        raise ValueError(f"Could not extract state_dict from policy checkpoint {ckpt_path}")

    cleaned = {
        (k[len("module.") :] if k.startswith("module.") else k): v for k, v in raw_sd.items()
    }
    missing, unexpected = policy.load_state_dict(cleaned, strict=False)
    if missing:
        logger.warning("Missing keys loading policy %s: %s", ckpt_path, missing[:5])
    if unexpected:
        logger.warning("Unexpected keys loading policy %s: %s", ckpt_path, unexpected[:5])

    policy.to(torch.device(device))
    return policy, _materialize_policy_config(policy, raw_cfg)


def load_stage1_critic_and_norm(
    checkpoint_path: str | Path,
    *,
    norm_stats_path: str | Path | None = None,
    device: torch.device | str = "cpu",
    history_dim: int = 0,
) -> tuple[SetIQLCritic, NormStats | None]:
    """Load Stage 1 `SetIQLCritic` and its train-fitted `NormStats` for asymmetric PPO."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Critic checkpoint not found: {ckpt_path}")

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    is_ppo_ckpt = isinstance(payload, Mapping) and isinstance(payload.get("critic_model"), Mapping)
    cfg_kwargs: dict[str, Any] = {}
    if isinstance(payload, Mapping):
        raw_cfg = payload.get("critic_config") if is_ppo_ckpt else payload.get("config")
        if isinstance(raw_cfg, Mapping):
            model_sec = (
                raw_cfg.get("model", raw_cfg)
                if isinstance(raw_cfg.get("model"), Mapping)
                else raw_cfg
            )
            valid_fields = set(SetIQLCriticConfig.__dataclass_fields__.keys())
            cfg_kwargs = {k: v for k, v in model_sec.items() if k in valid_fields}
    if int(history_dim) > 0:
        cfg_kwargs["history_dim"] = int(history_dim)

    critic = SetIQLCritic(SetIQLCriticConfig(**cfg_kwargs))

    raw_sd = None
    if isinstance(payload, Mapping):
        for key in ("critic_model", "model", "critic", "model_state_dict", "state_dict"):
            if isinstance(payload.get(key), Mapping):
                raw_sd = payload[key]
                break
    if raw_sd is None:
        raise ValueError(f"Could not extract state_dict from critic checkpoint {ckpt_path}")

    cleaned = {
        (k[len("module.") :] if k.startswith("module.") else k): v for k, v in raw_sd.items()
    }
    critic.load_state_dict(cleaned, strict=False)
    critic.to(torch.device(device))

    norm_stats: NormStats | None = None
    if norm_stats_path is not None and Path(norm_stats_path).exists():
        norm_stats = NormStats.load_json(norm_stats_path)
    elif isinstance(payload, Mapping) and isinstance(payload.get("norm_stats"), Mapping):
        ns = payload["norm_stats"]
        norm_stats = NormStats(
            player_mean=np.asarray(ns["player_mean"], dtype=np.float32),
            player_std=np.asarray(ns["player_std"], dtype=np.float32),
            global_mean=np.asarray(ns["global_mean"], dtype=np.float32),
            global_std=np.asarray(ns["global_std"], dtype=np.float32),
            clip_value=float(ns.get("clip_value", 10.0)),
            min_std=float(ns.get("min_std", 1e-4)),
            fit_split=str(ns.get("fit_split", "train")),
        )
    elif (ckpt_path.parent / "norm_stats.json").exists():
        norm_stats = NormStats.load_json(ckpt_path.parent / "norm_stats.json")

    return critic, norm_stats


def _group_log_probs(
    p_lp: torch.Tensor,
    y_lp: torch.Tensor,
    b_lp: torch.Tensor,
    w_lp: torch.Tensor,
) -> torch.Tensor:
    """Stack per-group log-probs `(..., 6)` for `[pitch, yaw, fire, movement, other_buttons, weapon]`."""
    fire_lp = b_lp[..., _FIRE_BTN_INDEX]
    move_lp = b_lp[..., list(_MOVEMENT_BTN_INDICES)].sum(dim=-1)
    other_lp = b_lp[..., list(_OTHER_BTN_INDICES)].sum(dim=-1)
    return torch.stack((p_lp, y_lp, fire_lp, move_lp, other_lp, w_lp), dim=-1)


def jpeg_round_trip(rgb: np.ndarray, quality: int | None) -> np.ndarray:
    """Encode `(H, W, 3)` uint8 RGB as JPEG at `quality` and decode it; `None` returns `rgb` itself."""
    if quality is None:
        return rgb
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(rgb, dtype=np.uint8)).save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)


def decode_eval_action(
    outputs: Mapping[str, torch.Tensor],
    *,
    aim_deterministic: bool = True,
    aim_temperature: float = EVAL_AIM_TEMPERATURE,
    fire_threshold: float = EVAL_FIRE_THRESHOLD,
    aim_mode: str = "argmax",
    pitch_centers: torch.Tensor | None = None,
    yaw_centers: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """The one eval decoder behind every gate number (PPO eval, DAgger eval, eval reels).

    Buttons threshold at 0.5, fire at `fire_threshold`, aim is greedy (or sampled at
    `aim_temperature` when `aim_deterministic` is off), and non-combat heads are masked.

    `aim_mode="expected"` replaces the aim bins with the bin nearest the distribution's expected
    angle (`softmax(logits) @ bin_centers`), for checkpoints whose aim distributions are broad or
    multi-modal (human-data pretraining). It needs the action space's bin centres.
    """
    action, _ = sample_factorized_action(
        outputs,
        deterministic=True,
        combat_action_mask=True,
        aim_deterministic=aim_deterministic,
        aim_temperature=aim_temperature,
        fire_threshold=fire_threshold,
    )
    if aim_mode == "expected":
        if pitch_centers is None or yaw_centers is None:
            raise ValueError("aim_mode='expected' needs pitch_centers and yaw_centers")
        for bin_key, logits_key, centers in (
            ("pitch_bin", "pitch_logits", pitch_centers),
            ("yaw_bin", "yaw_logits", yaw_centers),
        ):
            logits = outputs[logits_key].float()
            c = centers.to(device=logits.device, dtype=torch.float32)
            expected = torch.softmax(logits, dim=-1) @ c
            action[bin_key] = (c - expected.unsqueeze(-1)).abs().argmin(dim=-1)
    elif aim_mode != "argmax":
        raise ValueError(f"Unknown aim_mode {aim_mode!r} (expected 'argmax' or 'expected')")
    return action


def sample_factorized_action(
    outputs: Mapping[str, torch.Tensor],
    *,
    temperature: float = 1.0,
    deterministic: bool = False,
    return_group_log_probs: bool = False,
    combat_action_mask: bool = False,
    aim_deterministic: bool | None = None,
    aim_temperature: float | None = None,
    fire_threshold: float | None = None,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Sample (or take argmax/threshold of) a factorized CS2 action and return `(action, log_prob)`."""
    temp = max(1e-3, float(temperature))
    aim_temp = max(1e-3, float(aim_temperature)) if aim_temperature is not None else temp
    aim_det = deterministic if aim_deterministic is None else bool(aim_deterministic)

    p_logits = outputs["pitch_logits"].float() / aim_temp
    y_logits = outputs["yaw_logits"].float() / aim_temp
    b_logits = outputs["button_logits"].float() / temp
    w_logits = outputs["weapon_logits"].float() / temp

    p_dist = Categorical(logits=p_logits)
    y_dist = Categorical(logits=y_logits)
    b_dist = Bernoulli(logits=b_logits)
    w_dist = Categorical(logits=w_logits)

    if aim_det:
        p_bin = p_logits.argmax(dim=-1)
        y_bin = y_logits.argmax(dim=-1)
    else:
        p_bin = p_dist.sample()
        y_bin = y_dist.sample()

    if deterministic:
        btns = (torch.sigmoid(b_logits) >= 0.5).to(dtype=torch.float32)
        w_cls = w_logits.argmax(dim=-1)
    else:
        btns = b_dist.sample()
        w_cls = w_dist.sample()

    if fire_threshold is not None:
        fire_probs = torch.sigmoid(outputs["button_logits"].float()[..., _FIRE_BTN_INDEX])
        btns = btns.clone()
        btns[..., _FIRE_BTN_INDEX] = (fire_probs >= float(fire_threshold)).to(dtype=torch.float32)

    if combat_action_mask:
        btns = btns.clone()
        for idx in _COMBAT_MASKED_BTN_INDICES:
            btns[..., idx] = 0.0
        w_cls = torch.zeros_like(w_cls)

    p_lp = p_dist.log_prob(p_bin)
    y_lp = y_dist.log_prob(y_bin)
    b_lp = b_dist.log_prob(btns)
    w_lp = w_dist.log_prob(w_cls)
    if combat_action_mask:
        b_lp = b_lp.clone()
        for idx in _COMBAT_MASKED_BTN_INDICES:
            b_lp[..., idx] = 0.0
        w_lp = torch.zeros_like(w_lp)
    group_lp = _group_log_probs(p_lp, y_lp, b_lp, w_lp)
    log_prob = group_lp.sum(dim=-1)
    action = {
        "pitch_bin": p_bin,
        "yaw_bin": y_bin,
        "buttons": btns,
        "weapon_class": w_cls,
    }
    if return_group_log_probs:
        return action, group_lp
    return action, log_prob


def evaluate_factorized_action_groups(
    outputs: Mapping[str, torch.Tensor],
    actions: Mapping[str, torch.Tensor],
    ref_outputs: Mapping[str, torch.Tensor] | None = None,
    *,
    combat_action_mask: bool = False,
    kl_mode: str = "forward",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact per-group `(group_log_prob (..., 6), entropy, kl_to_ref)` for factorized PPO."""
    p_logits = outputs["pitch_logits"].float()
    y_logits = outputs["yaw_logits"].float()
    b_logits = outputs["button_logits"].float()
    w_logits = outputs["weapon_logits"].float()

    p_dist = Categorical(logits=p_logits)
    y_dist = Categorical(logits=y_logits)
    b_dist = Bernoulli(logits=b_logits)
    w_dist = Categorical(logits=w_logits)

    p_lp = p_dist.log_prob(actions["pitch_bin"].long())
    y_lp = y_dist.log_prob(actions["yaw_bin"].long())
    b_lp = b_dist.log_prob(actions["buttons"].float())
    w_lp = w_dist.log_prob(actions["weapon_class"].long())

    if combat_action_mask:
        b_lp = b_lp.clone()
        for idx in _COMBAT_MASKED_BTN_INDICES:
            b_lp[..., idx] = 0.0
        w_lp = torch.zeros_like(w_lp)
        btn_ent = b_dist.entropy()[..., list(_COMBAT_ACTIVE_BTN_INDICES)].sum(dim=-1)
        wpn_ent = torch.zeros_like(p_lp)
    else:
        btn_ent = b_dist.entropy().sum(dim=-1)
        wpn_ent = w_dist.entropy()

    group_lp = _group_log_probs(p_lp, y_lp, b_lp, w_lp)
    entropy = p_dist.entropy() + y_dist.entropy() + btn_ent + wpn_ent

    if ref_outputs is None:
        kl = torch.zeros_like(entropy)
    else:
        ref_p = ref_outputs["pitch_logits"].float()
        ref_y = ref_outputs["yaw_logits"].float()
        ref_b = ref_outputs["button_logits"].float()
        ref_w = ref_outputs["weapon_logits"].float()
        reverse_kl = str(kl_mode).strip().lower() in ("vpt", "reverse", "prior_covering")
        if reverse_kl:
            # VPT prior-covering penalty: KL(pi_ref || pi_theta)
            p_kl = _categorical_kl(ref_p, p_logits)
            y_kl = _categorical_kl(ref_y, y_logits)
            b_kl_all = _bernoulli_kl(ref_b, b_logits)
            w_kl = _categorical_kl(ref_w, w_logits)
        else:
            p_kl = _categorical_kl(p_logits, ref_p)
            y_kl = _categorical_kl(y_logits, ref_y)
            b_kl_all = _bernoulli_kl(b_logits, ref_b)
            w_kl = _categorical_kl(w_logits, ref_w)
        # The anchor covers every head even under `combat_action_mask`: masked heads get no
        # policy-gradient signal, so without it they drift as the shared trunk updates.
        kl = p_kl + y_kl + b_kl_all.sum(dim=-1) + w_kl
    return group_lp, entropy, kl


def evaluate_factorized_actions(
    outputs: Mapping[str, torch.Tensor],
    actions: Mapping[str, torch.Tensor],
    ref_outputs: Mapping[str, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact factorized `(log_prob, entropy, kl_to_ref)` for PPO updates."""
    group_lp, entropy, kl = evaluate_factorized_action_groups(
        outputs, actions, ref_outputs=ref_outputs
    )
    return group_lp.sum(dim=-1), entropy, kl


def _categorical_kl(logits_p: torch.Tensor, logits_q: torch.Tensor) -> torch.Tensor:
    log_p = F.log_softmax(logits_p, dim=-1)
    log_q = F.log_softmax(logits_q, dim=-1)
    p = log_p.exp()
    return (p * (log_p - log_q)).sum(dim=-1).clamp_min(0.0)


def _bernoulli_kl(logits_p: torch.Tensor, logits_q: torch.Tensor) -> torch.Tensor:
    p = torch.sigmoid(logits_p)
    log_p1 = F.logsigmoid(logits_p)
    log_p0 = F.logsigmoid(-logits_p)
    log_q1 = F.logsigmoid(logits_q)
    log_q0 = F.logsigmoid(-logits_q)
    return (p * (log_p1 - log_q1) + (1.0 - p) * (log_p0 - log_q0)).clamp_min(0.0)


class RolloutBuffer:
    """Contiguous single-worker on-policy rollout buffer with dynamic growth headroom."""

    def __init__(
        self,
        capacity: int,
        *,
        img_height: int = 252,
        img_width: int = 448,
        num_buttons: int = 12,
        cache_mode: str = "rgb",
        store_backbone_tokens: bool = False,
        num_backbone_tokens: int = 576,
        backbone_dim: int = 384,
        frame_feature_dim: int = 512,
        grid_h: int = 18,
        grid_w: int = 32,
    ) -> None:
        self.capacity = max(16, int(capacity))
        self.img_height = int(img_height)
        self.img_width = int(img_width)
        self.num_buttons = int(num_buttons)
        if store_backbone_tokens and cache_mode == "rgb":
            cache_mode = "backbone_tokens"
        if cache_mode not in ("rgb", "backbone_tokens", "frame_features"):
            raise ValueError(f"Unsupported RolloutBuffer cache_mode: {cache_mode!r}")
        self.cache_mode = cache_mode
        self.store_backbone_tokens = cache_mode != "rgb"
        self.num_backbone_tokens = int(num_backbone_tokens)
        self.backbone_dim = int(backbone_dim)
        self.frame_feature_dim = int(frame_feature_dim)
        self.grid_h = int(grid_h)
        self.grid_w = int(grid_w)
        self._allocate(self.capacity)
        self.size = 0
        # Last frames of an episode still running when the previous rollout ended. They are
        # context only (never loss targets) and are addressed with negative indices.
        self._prefix: dict[str, np.ndarray] = {}
        self.prefix_len = 0

    @property
    def _visual_field(self) -> str:
        if self.cache_mode == "frame_features":
            return "frame_features"
        return "backbone_tokens" if self.cache_mode == "backbone_tokens" else "rgb"

    @property
    def _context_fields(self) -> tuple[str, ...]:
        return (
            self._visual_field,
            "prev_valid",
            "prev_pitch_bin",
            "prev_yaw_bin",
            "prev_buttons",
            "prev_weapon_class",
        )

    def context_slice(self, name: str, lo: int, hi: int) -> np.ndarray:
        """`name[lo:hi]` where a negative `lo` reaches back into the carried prefix."""
        main = getattr(self, name)
        if lo >= 0:
            return main[lo:hi]
        pre = self._prefix[name]
        return np.concatenate([pre[pre.shape[0] + lo :], main[:hi]], axis=0)

    def _allocate(self, cap: int) -> None:
        if self.cache_mode == "frame_features":
            self.rgb = np.zeros((0, 0, 0, 3), dtype=np.uint8)
            self.backbone_tokens = np.zeros((0, 0, 0), dtype=np.float16)
            self.frame_features = np.zeros((cap, self.frame_feature_dim), dtype=np.float16)
        elif self.cache_mode == "backbone_tokens":
            self.rgb = np.zeros((0, 0, 0, 3), dtype=np.uint8)
            self.backbone_tokens = np.zeros(
                (cap, self.num_backbone_tokens, self.backbone_dim), dtype=np.float16
            )
            self.frame_features = np.zeros((0, 0), dtype=np.float16)
        else:
            self.rgb = np.zeros((cap, self.img_height, self.img_width, 3), dtype=np.uint8)
            self.backbone_tokens = np.zeros((0, 0, 0), dtype=np.float16)
            self.frame_features = np.zeros((0, 0), dtype=np.float16)
        self.own_team = np.zeros((cap, 5, PLAYER_FEATURE_DIM), dtype=np.float32)
        self.own_mask = np.zeros((cap, 5), dtype=bool)
        self.opp_team = np.zeros((cap, 5, PLAYER_FEATURE_DIM), dtype=np.float32)
        self.opp_mask = np.zeros((cap, 5), dtype=bool)
        self.global_state = np.zeros((cap, GLOBAL_FEATURE_DIM), dtype=np.float32)
        self.ego_own_idx = np.zeros((cap,), dtype=np.int64)

        self.pitch_bin = np.zeros((cap,), dtype=np.int64)
        self.yaw_bin = np.zeros((cap,), dtype=np.int64)
        self.buttons = np.zeros((cap, self.num_buttons), dtype=np.float32)
        self.weapon_class = np.zeros((cap,), dtype=np.int64)

        self.prev_valid = np.zeros((cap,), dtype=bool)
        self.prev_pitch_bin = np.zeros((cap,), dtype=np.int64)
        self.prev_yaw_bin = np.zeros((cap,), dtype=np.int64)
        self.prev_buttons = np.zeros((cap, self.num_buttons), dtype=np.float32)
        self.prev_weapon_class = np.zeros((cap,), dtype=np.int64)

        self.log_prob = np.zeros((cap,), dtype=np.float32)
        self.group_log_prob = np.zeros((cap, NUM_ACTION_GROUPS), dtype=np.float32)
        self.value = np.zeros((cap,), dtype=np.float32)
        self.reward = np.zeros((cap,), dtype=np.float32)
        self.done = np.zeros((cap,), dtype=bool)
        self.terminated = np.zeros((cap,), dtype=bool)
        self.truncated = np.zeros((cap,), dtype=bool)
        self.trunc_bootstrap_val = np.zeros((cap,), dtype=np.float32)
        self.episode_start = np.zeros((cap,), dtype=bool)
        self.actor_hidden = np.zeros((cap, self.frame_feature_dim), dtype=np.float16)

        self.aux_valid = np.zeros((cap,), dtype=bool)
        self.aux_heatmap = np.zeros((cap, self.grid_h, self.grid_w), dtype=np.float32)
        self.aux_enemy_los = np.zeros((cap,), dtype=np.float32)
        self.aux_crosshair_enemy = np.zeros((cap,), dtype=np.float32)

        self.advantages = np.zeros((cap,), dtype=np.float32)
        self.returns = np.zeros((cap,), dtype=np.float32)

    def _grow(self) -> None:
        new_cap = self.capacity * 2
        old_size = self.size
        fields = (
            self._visual_field,
            "own_team",
            "own_mask",
            "opp_team",
            "opp_mask",
            "global_state",
            "ego_own_idx",
            "pitch_bin",
            "yaw_bin",
            "buttons",
            "weapon_class",
            "prev_valid",
            "prev_pitch_bin",
            "prev_yaw_bin",
            "prev_buttons",
            "prev_weapon_class",
            "log_prob",
            "group_log_prob",
            "value",
            "reward",
            "done",
            "terminated",
            "truncated",
            "trunc_bootstrap_val",
            "episode_start",
            "actor_hidden",
            "aux_valid",
            "aux_heatmap",
            "aux_enemy_los",
            "aux_crosshair_enemy",
            "advantages",
            "returns",
        )
        old_arrays = {name: getattr(self, name) for name in fields}
        self.capacity = new_cap
        self._allocate(new_cap)
        for name in fields:
            getattr(self, name)[:old_size] = old_arrays[name][:old_size]

    def reset(self, carry_context: int = 0) -> None:
        """Empty the buffer, keeping up to `carry_context` trailing frames of an unfinished episode."""
        keep = 0
        if carry_context > 0 and self.size > 0 and not self.done[self.size - 1]:
            starts = np.flatnonzero(self.episode_start[: self.size])
            ep_lo = int(starts[-1]) if starts.size else -self.prefix_len
            keep = min(int(carry_context), self.size - ep_lo)
        if keep > 0:
            self._prefix = {
                name: np.array(self.context_slice(name, self.size - keep, self.size), copy=True)
                for name in self._context_fields
            }
        else:
            self._prefix = {}
        self.prefix_len = keep
        self.size = 0

    def add(
        self,
        *,
        obs: Mapping[str, Any],
        action: Mapping[str, Any],
        prev_action: Mapping[str, Any] | None,
        log_prob: float,
        value: float,
        reward: float,
        done: bool,
        episode_start: bool,
        terminated: bool | None = None,
        truncated: bool = False,
        trunc_bootstrap_val: float = 0.0,
        group_log_prob: np.ndarray | None = None,
        backbone_tokens: np.ndarray | None = None,
        frame_features: np.ndarray | None = None,
        actor_hidden: np.ndarray | None = None,
        vis_targets: LiveVisibilityTargets | None = None,
    ) -> None:
        if self.size >= self.capacity:
            self._grow()
        i = self.size
        if self.cache_mode == "frame_features":
            if frame_features is None:
                raise ValueError("frame_features is required when cache_mode='frame_features'")
            self.frame_features[i] = frame_features
        elif self.cache_mode == "backbone_tokens":
            if backbone_tokens is None:
                raise ValueError("backbone_tokens is required when cache_mode='backbone_tokens'")
            self.backbone_tokens[i] = backbone_tokens
        else:
            self.rgb[i] = obs["rgb"]
        self.own_team[i] = obs["own_team"]
        self.own_mask[i] = obs["own_mask"]
        self.opp_team[i] = obs["opp_team"]
        self.opp_mask[i] = obs["opp_mask"]
        self.global_state[i] = obs["global_state"]
        self.ego_own_idx[i] = int(obs["ego_own_idx"])

        self.pitch_bin[i] = int(action["pitch_bin"])
        self.yaw_bin[i] = int(action["yaw_bin"])
        self.buttons[i] = np.asarray(action["buttons"], dtype=np.float32)
        self.weapon_class[i] = int(action["weapon_class"])

        if prev_action is not None and not episode_start:
            self.prev_valid[i] = True
            self.prev_pitch_bin[i] = int(prev_action["pitch_bin"])
            self.prev_yaw_bin[i] = int(prev_action["yaw_bin"])
            self.prev_buttons[i] = np.asarray(prev_action["buttons"], dtype=np.float32)
            self.prev_weapon_class[i] = int(prev_action["weapon_class"])
        else:
            self.prev_valid[i] = False
            self.prev_pitch_bin[i] = 0
            self.prev_yaw_bin[i] = 0
            self.prev_buttons[i] = 0.0
            self.prev_weapon_class[i] = 0

        self.log_prob[i] = float(log_prob)
        if group_log_prob is not None:
            self.group_log_prob[i] = np.asarray(group_log_prob, dtype=np.float32)
        else:
            self.group_log_prob[i] = 0.0
        self.value[i] = float(value)
        self.reward[i] = float(reward)
        self.done[i] = bool(done)
        self.terminated[i] = bool(done if terminated is None else terminated)
        self.truncated[i] = bool(truncated)
        self.trunc_bootstrap_val[i] = float(trunc_bootstrap_val)
        self.episode_start[i] = bool(episode_start)
        if actor_hidden is not None:
            self.actor_hidden[i] = np.asarray(actor_hidden, dtype=np.float16)
        else:
            self.actor_hidden[i] = 0.0
        if vis_targets is not None:
            self.aux_valid[i] = True
            self.aux_heatmap[i] = np.asarray(vis_targets.heatmap, dtype=np.float32)
            self.aux_enemy_los[i] = 1.0 if vis_targets.enemy_los else 0.0
            self.aux_crosshair_enemy[i] = 1.0 if vis_targets.crosshair_on_enemy else 0.0
        else:
            self.aux_valid[i] = False
            self.aux_heatmap[i] = 0.0
            self.aux_enemy_los[i] = 0.0
            self.aux_crosshair_enemy[i] = 0.0
        self.size += 1

    def compute_gae(self, last_value: float, *, gamma: float, gae_lambda: float) -> None:
        """Compute GAE across episode boundaries with proper time-limit truncation bootstrapping."""
        gae = 0.0
        for t in reversed(range(self.size)):
            is_trunc_only = bool(self.truncated[t] and not self.terminated[t])
            boot_mask = 0.0 if self.terminated[t] else 1.0
            gae_mask = 0.0 if self.done[t] else 1.0
            if is_trunc_only:
                next_val = float(self.trunc_bootstrap_val[t])
            elif t == self.size - 1:
                next_val = float(last_value)
            else:
                next_val = float(self.value[t + 1])
            delta = self.reward[t] + gamma * next_val * boot_mask - self.value[t]
            gae = delta + gamma * gae_lambda * gae_mask * gae
            self.advantages[t] = gae
            self.returns[t] = gae + self.value[t]

    def build_chunks(self, chunk_len: int) -> list[tuple[int, int]]:
        """Split rollout into episode-contiguous slices of length <= `chunk_len`."""
        chunks: list[tuple[int, int]] = []
        start = 0
        while start < self.size:
            end = min(start + chunk_len, self.size)
            for idx in range(start + 1, end):
                if self.episode_start[idx]:
                    end = idx
                    break
            chunks.append((start, end))
            start = end
        return chunks

    def build_context_chunks(self, chunk_len: int, context_len: int) -> list[tuple[int, int, int]]:
        """Return `(ctx_start, target_start, end)` with up to `context_len - 1` in-episode context frames.

        `ctx_start` is negative when the context reaches into the prefix carried from the
        previous rollout (see `reset`).
        """
        burnin = max(0, int(context_len) - 1)
        ep_starts = np.zeros((self.size,), dtype=np.int64)
        cur_ep = -self.prefix_len
        for i in range(self.size):
            if self.episode_start[i]:
                cur_ep = i
            ep_starts[i] = cur_ep
        out: list[tuple[int, int, int]] = []
        for s, e in self.build_chunks(chunk_len):
            ctx_s = max(int(ep_starts[s]), s - burnin)
            out.append((ctx_s, s, e))
        return out


@dataclass
class _GoodEpisodeRecord:
    """Compact stored trajectory slice for Self-Imitation / Online AWR replay."""

    visual: np.ndarray  # (L, d_model) | (L, P, D) | (L, H, W, 3)
    pitch_bin: np.ndarray
    yaw_bin: np.ndarray
    buttons: np.ndarray
    weapon_class: np.ndarray
    prev_valid: np.ndarray
    prev_pitch_bin: np.ndarray
    prev_yaw_bin: np.ndarray
    prev_buttons: np.ndarray
    prev_weapon_class: np.ndarray
    weight: float
    damage: float
    kills: int

    @property
    def length(self) -> int:
        return int(self.pitch_bin.shape[0])


class GoodEpisodeReplay:
    """Memory-bounded ring buffer of positive-combat episodes (damage > 0 or kills > 0)."""

    def __init__(self, *, max_steps: int = 1024, cache_mode: str = "backbone_tokens") -> None:
        self.max_steps = max(32, int(max_steps))
        self.cache_mode = cache_mode
        self.episodes: list[_GoodEpisodeRecord] = []
        self.total_steps = 0

    def __len__(self) -> int:
        return len(self.episodes)

    def add_from_buffer(
        self,
        buf: RolloutBuffer,
        start: int,
        end: int,
        *,
        ep_damage: float,
        ep_kills: int,
        max_episode_tail: int = 128,
    ) -> bool:
        """Store the combat-relevant tail of a successful episode from `buf[start:end]`."""
        if end <= start:
            return False
        # Keep the last `max_episode_tail` steps (where the actual gunfight occurred) to bound RAM.
        s = max(start, end - max(16, int(max_episode_tail)))
        if self.cache_mode == "frame_features":
            vis = np.array(buf.frame_features[s:end], copy=True)
        elif self.cache_mode == "backbone_tokens":
            vis = np.array(buf.backbone_tokens[s:end], copy=True)
        else:
            vis = np.array(buf.rgb[s:end], copy=True)

        weight = float(np.clip(1.0 + float(ep_damage) / 50.0 + 2.0 * float(ep_kills), 1.0, 6.0))
        rec = _GoodEpisodeRecord(
            visual=vis,
            pitch_bin=np.array(buf.pitch_bin[s:end], copy=True),
            yaw_bin=np.array(buf.yaw_bin[s:end], copy=True),
            buttons=np.array(buf.buttons[s:end], copy=True),
            weapon_class=np.array(buf.weapon_class[s:end], copy=True),
            prev_valid=np.array(buf.prev_valid[s:end], copy=True),
            prev_pitch_bin=np.array(buf.prev_pitch_bin[s:end], copy=True),
            prev_yaw_bin=np.array(buf.prev_yaw_bin[s:end], copy=True),
            prev_buttons=np.array(buf.prev_buttons[s:end], copy=True),
            prev_weapon_class=np.array(buf.prev_weapon_class[s:end], copy=True),
            weight=weight,
            damage=float(ep_damage),
            kills=int(ep_kills),
        )
        self.episodes.append(rec)
        self.total_steps += rec.length

        # Evict oldest episodes (keeping highest-weight kill episodes longest when over budget).
        while self.total_steps > self.max_steps and len(self.episodes) > 1:
            # Drop the lowest-weight episode among the oldest half so fresh kills stay in the buffer.
            half = max(1, len(self.episodes) // 2)
            evict_idx = min(range(half), key=lambda i: self.episodes[i].weight)
            dropped = self.episodes.pop(evict_idx)
            self.total_steps -= dropped.length
        return True

    def sample_chunks(
        self,
        num_chunks: int,
        chunk_len: int,
        rng: np.random.Generator,
    ) -> list[tuple[_GoodEpisodeRecord, int, int]]:
        """Sample up to `num_chunks` weighted episode chunks of length `<= chunk_len`."""
        if not self.episodes or num_chunks <= 0:
            return []
        weights = np.array([ep.weight for ep in self.episodes], dtype=np.float64)
        probs = weights / max(1e-8, float(weights.sum()))
        chosen = rng.choice(len(self.episodes), size=int(num_chunks), replace=True, p=probs)
        out: list[tuple[_GoodEpisodeRecord, int, int]] = []
        for idx in chosen:
            ep = self.episodes[int(idx)]
            if ep.length <= chunk_len:
                out.append((ep, 0, ep.length))
            else:
                # Bias slightly toward the end of the episode where damage/kills landed.
                max_start = ep.length - chunk_len
                if rng.random() < 0.6:
                    s = int(rng.integers(max(0, max_start - chunk_len), max_start + 1))
                else:
                    s = int(rng.integers(0, max_start + 1))
                out.append((ep, s, s + chunk_len))
        return out


class OnlinePPOTrainer:
    """Asymmetric Actor-Critic PPO trainer supporting 1..N parallel CS2 workers with batched GPU inference."""

    def __init__(
        self,
        env: LiveCS2Env | VectorizedLiveCS2Env,
        config: OnlinePPOConfig | None = None,
        *,
        policy: VisualActionPolicy | None = None,
        critic: SetIQLCritic | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        if isinstance(env, VectorizedLiveCS2Env):
            self.vec_env = env
            self.env = env.envs[0]
        else:
            self.env = env
            self.vec_env = VectorizedLiveCS2Env(
                [env],
                step_hz=env.cfg.step_hz,
                host_timescale=env.cfg.host_timescale,
                pace_realtime=env.cfg.pace_realtime,
            )

        self.num_envs = self.vec_env.num_envs
        self.cfg = config or OnlinePPOConfig()
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        torch.manual_seed(self.cfg.seed)
        np.random.seed(self.cfg.seed)

        if policy is not None:
            self.policy = policy.to(self.device)
            if self.cfg.freeze_backbone:
                object.__setattr__(self.policy.cfg, "freeze_backbone", True)
                self.policy._apply_backbone_freeze_state()
            self.policy_raw_cfg: dict[str, Any] = _materialize_policy_config(self.policy)
        else:
            self.policy, self.policy_raw_cfg = load_stage2_actor(
                self.cfg.policy_checkpoint,
                device=self.device,
                freeze_backbone=self.cfg.freeze_backbone,
                model_overrides=self.cfg.model_overrides,
            )

        # Frozen reference policy for exact KL anchoring (Phase A DAgger or Stage 2b).
        if self.cfg.kl_anchor_checkpoint:
            self.ref_policy, _ = load_stage2_actor(
                self.cfg.kl_anchor_checkpoint,
                device=self.device,
                freeze_backbone=True,
            )
        else:
            self.ref_policy = copy.deepcopy(self.policy).to(self.device)
        self.ref_policy.eval()
        for param in self.ref_policy.parameters():
            param.requires_grad_(False)

        self.freeze_spatial_encoder = bool(
            self.cfg.freeze_backbone and self.cfg.freeze_spatial_encoder
        )
        if self.freeze_spatial_encoder:
            spatial_prefixes = (
                "spatial_proj.",
                "spatial_pos_embed",
                "spatial_conv.",
                "spatial_attn_pool.",
                "frame_pool_proj.",
                "crosshair_fovea_proj.",
                "aux_heatmap_head.",
                "spatial_aim_proj.",
            )
            for name, param in self.policy.named_parameters():
                if name.startswith(spatial_prefixes):
                    param.requires_grad_(False)

        if critic is not None:
            self.critic = critic.to(self.device)
        else:
            self.critic, norm_stats = load_stage1_critic_and_norm(
                self.cfg.critic_checkpoint,
                norm_stats_path=self.cfg.norm_stats_path,
                device=self.device,
                history_dim=int(self.policy.cfg.d_model) if self.cfg.use_history_critic else 0,
            )
            if self.env.norm_stats is None and norm_stats is not None:
                self.vec_env.set_norm_stats(norm_stats)

        self.action_space = ActionSpace(self.policy.cfg.action_space)
        self._pitch_centers_t = torch.as_tensor(
            self.action_space.pitch_centers, dtype=torch.float32, device=self.device
        )
        self._yaw_centers_t = torch.as_tensor(
            self.action_space.yaw_centers, dtype=torch.float32, device=self.device
        )
        self.vec_env.set_action_space(self.action_space)

        backbone_params: list[nn.Parameter] = []
        head_params: list[nn.Parameter] = []
        for name, param in self.policy.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith("backbone."):
                backbone_params.append(param)
            else:
                head_params.append(param)

        actor_groups: list[dict[str, Any]] = []
        if backbone_params:
            actor_groups.append(
                {
                    "params": backbone_params,
                    "lr": self.cfg.actor_lr * self.cfg.backbone_lr_scale,
                }
            )
        if head_params:
            actor_groups.append({"params": head_params, "lr": self.cfg.actor_lr})

        self.actor_opt = torch.optim.AdamW(
            actor_groups,
            weight_decay=self.cfg.weight_decay,
        )
        for param in self.critic.parameters():
            param.requires_grad_(False)
        for param in self.critic.v_ego_net.parameters():
            param.requires_grad_(True)
        self.critic_opt = torch.optim.AdamW(
            self.critic.v_ego_net.parameters(),
            lr=self.cfg.critic_lr,
            weight_decay=self.cfg.weight_decay,
        )

        if (
            self.cfg.freeze_backbone
            and int(self.policy.cfg.unfreeze_backbone_layers) == 0
            and self.cfg.cache_backbone_tokens
        ):
            use_backbone_tokens = (
                (not self.freeze_spatial_encoder)
                or (float(self.cfg.aux_coef) > 0.0)
                or bool(self.cfg.kl_anchor_checkpoint)
            )
            self.cache_mode = "backbone_tokens" if use_backbone_tokens else "frame_features"
        else:
            self.cache_mode = "rgb"
        if float(self.cfg.aux_coef) > 0.0 and not self.policy.cfg.use_aux_heads:
            logger.warning(
                "aux_coef=%.3f > 0 but policy.cfg.use_aux_heads is False; aux loss will be skipped",
                float(self.cfg.aux_coef),
            )
        self.use_cached_tokens = self.cache_mode != "rgb"
        img_h = int(self.policy.cfg.img_height or 252)
        img_w = int(self.policy.cfg.img_width or 448)
        grid_h = int(self.policy.cfg.spatial_pool_h)
        grid_w = int(self.policy.cfg.spatial_pool_w)
        n_tok = int(grid_h * grid_w)
        b_dim = int(self.policy.backbone_dim)
        d_model = int(self.policy.cfg.d_model)

        per_worker_cap = max(32, math.ceil(self.cfg.rollout_steps / self.num_envs) + 32)
        self.buffers: list[RolloutBuffer] = [
            RolloutBuffer(
                capacity=per_worker_cap,
                img_height=img_h,
                img_width=img_w,
                num_buttons=self.action_space.config.num_buttons,
                cache_mode=self.cache_mode,
                num_backbone_tokens=n_tok,
                backbone_dim=b_dim,
                frame_feature_dim=d_model,
                grid_h=grid_h,
                grid_w=grid_w,
            )
            for _ in range(self.num_envs)
        ]
        self.buffer = self.buffers[0]

        self._rgb_host_buf = torch.empty(
            (self.num_envs, img_h, img_w, 3),
            dtype=torch.uint8,
            pin_memory=(self.device.type == "cuda"),
        )
        # Pre-allocated CPU staging arrays for prev-action context (avoids per-element CUDA writes).
        ctx_len = int(self.cfg.context_len)
        n_btn = int(self.action_space.config.num_buttons)
        self._prev_valid_np = np.zeros((self.num_envs, ctx_len), dtype=bool)
        self._prev_pbin_np = np.zeros((self.num_envs, ctx_len), dtype=np.int64)
        self._prev_ybin_np = np.zeros((self.num_envs, ctx_len), dtype=np.int64)
        self._prev_dp_np = np.zeros((self.num_envs, ctx_len), dtype=np.float32)
        self._prev_dy_np = np.zeros((self.num_envs, ctx_len), dtype=np.float32)
        self._prev_btns_np = np.zeros((self.num_envs, ctx_len, n_btn), dtype=np.float32)
        self._prev_wcls_np = np.zeros((self.num_envs, ctx_len), dtype=np.int64)

        self._compiled_extract_tokens: Any = None
        self._compiled_encode_frames: Any = None
        if (
            self.device.type == "cuda"
            and self.cfg.compile_backbone
            and self.cfg.freeze_backbone
            and hasattr(torch, "compile")
        ):
            try:
                if self.cache_mode == "frame_features":
                    self._compiled_encode_frames = torch.compile(
                        self.policy.encode_frames,
                        mode="reduce-overhead",
                    )
                    logger.info(
                        "Compiled frozen visual encoder (backbone+spatial) with torch.compile(reduce-overhead)"
                    )
                else:
                    self._compiled_extract_tokens = torch.compile(
                        self.policy.extract_backbone_tokens,
                        mode="reduce-overhead",
                    )
                    logger.info(
                        "Compiled frozen vision backbone with torch.compile(reduce-overhead)"
                    )
                # Eagerly compile Triton kernels + capture CUDA graph before any live CS2 reset.
                ac_dt = self._autocast_dtype()
                dummy_rgb = torch.zeros(
                    (self.num_envs, 3, img_h, img_w), dtype=torch.uint8, device=self.device
                )
                with torch.no_grad(), torch.autocast(
                    device_type=self.device.type, dtype=ac_dt, enabled=ac_dt is not None
                ):
                    for _ in range(2):
                        if self._compiled_encode_frames is not None:
                            _ = self._compiled_encode_frames(dummy_rgb)
                        elif self._compiled_extract_tokens is not None:
                            _ = self._compiled_extract_tokens(dummy_rgb)
            except Exception as exc:
                logger.warning("torch.compile unavailable for visual encoder (%s); using eager", exc)

        self.output_dir = Path(self.cfg.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.output_dir / "metrics.jsonl"
        try:
            with open(self.output_dir / "config.json", "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "ppo": asdict(self.cfg),
                        "env": asdict(self.env.cfg),
                        "num_workers": self.num_envs,
                    },
                    f,
                    indent=2,
                    default=str,
                )
        except Exception:
            pass

        self.global_env_steps = 0
        self.update_idx = 0
        self.actor_update_idx = 0
        self.best_mean_reward = -float("inf")
        self.sil_replay = GoodEpisodeReplay(
            max_steps=self.cfg.sil_max_steps,
            cache_mode=self.cache_mode,
        )
        self._ep_start_idx: list[int] = [0] * self.num_envs

        self._feat_windows: list[list[torch.Tensor]] = [[] for _ in range(self.num_envs)]
        self._prev_action_windows: list[list[dict[str, Any] | None]] = [
            [] for _ in range(self.num_envs)
        ]
        self._last_actions: list[dict[str, Any] | None] = [None] * self.num_envs
        self._initialized = False

        self.current_bot_difficulty = int(self.env.cfg.bot_difficulty)
        self._curriculum_qualify_streak = 0
        if self.cfg.curriculum_enabled and self.cfg.curriculum_difficulties:
            stages = tuple(int(d) for d in self.cfg.curriculum_difficulties)
            if self.current_bot_difficulty not in stages:
                candidates = [d for d in stages if d >= self.current_bot_difficulty]
                self.current_bot_difficulty = candidates[0] if candidates else stages[-1]
            self._set_bot_difficulty(self.current_bot_difficulty)

        if self.cfg.resume_checkpoint:
            self.load_checkpoint(self.cfg.resume_checkpoint)

    def _set_bot_difficulty(self, difficulty: int) -> None:
        diff = int(difficulty)
        self.current_bot_difficulty = diff
        for env in self.vec_env.envs:
            env.cfg = replace(env.cfg, bot_difficulty=diff)

    def _maybe_promote_bot_difficulty(self, eval_stats: Mapping[str, Any]) -> bool:
        if (
            not self.cfg.curriculum_enabled
            or not eval_stats
            or not self.cfg.curriculum_difficulties
        ):
            return False
        stages = tuple(int(d) for d in self.cfg.curriculum_difficulties)
        next_stages = [d for d in stages if d > self.current_bot_difficulty]
        if not next_stages:
            return False
        next_diff = next_stages[0]
        win_rate = float(eval_stats.get("eval_win_rate", float("nan")))
        kills_per_ep = float(eval_stats.get("eval_kills_per_ep", 0.0))
        win_ok = math.isfinite(win_rate) and win_rate >= float(
            self.cfg.curriculum_promote_win_rate
        )
        kills_ok = math.isfinite(kills_per_ep) and kills_per_ep >= float(
            self.cfg.curriculum_promote_kills_per_ep
        )
        if win_ok and kills_ok:
            self._curriculum_qualify_streak += 1
        else:
            self._curriculum_qualify_streak = 0
            return False
        needed = max(1, int(self.cfg.curriculum_promote_streak))
        if self._curriculum_qualify_streak < needed:
            return False
        prev_diff = self.current_bot_difficulty
        self._set_bot_difficulty(next_diff)
        self._curriculum_qualify_streak = 0
        logger.info(
            "[CURRICULUM] Promoted bot_difficulty: %d -> %d (win_rate=%.3f, kills/ep=%.3f)",
            prev_diff,
            next_diff,
            win_rate,
            kills_per_ep,
        )
        return True

    def _extract_backbone_tokens(self, rgb: torch.Tensor) -> torch.Tensor:
        if self._compiled_extract_tokens is not None:
            return self._compiled_extract_tokens(rgb)
        return self.policy.extract_backbone_tokens(rgb)

    def _autocast_dtype(self) -> torch.dtype | None:
        if self.device.type != "cuda":
            return None
        prec = self.cfg.precision.strip().lower()
        if prec == "bf16":
            return torch.bfloat16
        if prec == "fp16":
            return torch.float16
        return None

    def _reset_stream_context(self, worker_idx: int = 0) -> None:
        self._feat_windows[worker_idx].clear()
        self._prev_action_windows[worker_idx].clear()
        self._last_actions[worker_idx] = None

    @property
    def _last_action(self) -> dict[str, Any] | None:
        return self._last_actions[0]

    @_last_action.setter
    def _last_action(self, value: dict[str, Any] | None) -> None:
        self._last_actions[0] = value

    @torch.no_grad()
    def _critic_values_batched(
        self,
        obs_list: Sequence[Mapping[str, Any]],
        history_feats: np.ndarray | None = None,
    ) -> np.ndarray:
        self.critic.eval()
        own_team = torch.from_numpy(np.stack([o["own_team"] for o in obs_list], axis=0)).to(
            self.device, dtype=torch.float32, non_blocking=True
        )
        own_mask = torch.from_numpy(np.stack([o["own_mask"] for o in obs_list], axis=0)).to(
            self.device, dtype=torch.bool, non_blocking=True
        )
        opp_team = torch.from_numpy(np.stack([o["opp_team"] for o in obs_list], axis=0)).to(
            self.device, dtype=torch.float32, non_blocking=True
        )
        opp_mask = torch.from_numpy(np.stack([o["opp_mask"] for o in obs_list], axis=0)).to(
            self.device, dtype=torch.bool, non_blocking=True
        )
        global_s = torch.from_numpy(np.stack([o["global_state"] for o in obs_list], axis=0)).to(
            self.device, dtype=torch.float32, non_blocking=True
        )
        ego_idx = torch.tensor(
            [int(o["ego_own_idx"]) for o in obs_list], dtype=torch.long, device=self.device
        )
        hist_d = (
            torch.from_numpy(np.asarray(history_feats, dtype=np.float32)).to(
                self.device, dtype=torch.float32, non_blocking=True
            )
            if (self.cfg.use_history_critic and history_feats is not None)
            else None
        )
        ac_dtype = self._autocast_dtype()
        with torch.autocast(
            device_type=self.device.type,
            dtype=ac_dtype,
            enabled=ac_dtype is not None,
        ):
            vals = self.critic.ego_value(
                own_team, own_mask, opp_team, opp_mask, global_s, ego_idx, history_feat=hist_d
            )
        return vals.float().cpu().numpy()

    def _critic_value(
        self, obs: Mapping[str, Any], history_feat: np.ndarray | None = None
    ) -> float:
        hist_b = (
            np.asarray(history_feat, dtype=np.float32)[None, :]
            if (self.cfg.use_history_critic and history_feat is not None)
            else None
        )
        return float(self._critic_values_batched([obs], history_feats=hist_b)[0])

    @torch.no_grad()
    def _populate_buffer_values(self) -> None:
        """Evaluate critic V(s[, h_t]) for all collected transitions in one batched GPU forward pass."""
        active = [(w, b) for w, b in enumerate(self.buffers) if b.size > 0]
        if not active:
            return
        self.critic.eval()
        own_team = torch.from_numpy(
            np.concatenate([b.own_team[: b.size] for _, b in active], axis=0)
        ).to(self.device, dtype=torch.float32, non_blocking=True)
        own_mask = torch.from_numpy(
            np.concatenate([b.own_mask[: b.size] for _, b in active], axis=0)
        ).to(self.device, dtype=torch.bool, non_blocking=True)
        opp_team = torch.from_numpy(
            np.concatenate([b.opp_team[: b.size] for _, b in active], axis=0)
        ).to(self.device, dtype=torch.float32, non_blocking=True)
        opp_mask = torch.from_numpy(
            np.concatenate([b.opp_mask[: b.size] for _, b in active], axis=0)
        ).to(self.device, dtype=torch.bool, non_blocking=True)
        global_s = torch.from_numpy(
            np.concatenate([b.global_state[: b.size] for _, b in active], axis=0)
        ).to(self.device, dtype=torch.float32, non_blocking=True)
        ego_idx = torch.from_numpy(
            np.concatenate([b.ego_own_idx[: b.size] for _, b in active], axis=0)
        ).to(self.device, dtype=torch.long, non_blocking=True)
        hist_d = (
            torch.from_numpy(
                np.concatenate([b.actor_hidden[: b.size] for _, b in active], axis=0)
            ).to(self.device, dtype=torch.float32, non_blocking=True)
            if self.cfg.use_history_critic
            else None
        )

        ac_dtype = self._autocast_dtype()
        with torch.autocast(
            device_type=self.device.type,
            dtype=ac_dtype,
            enabled=ac_dtype is not None,
        ):
            vals = self.critic.ego_value(
                own_team, own_mask, opp_team, opp_mask, global_s, ego_idx, history_feat=hist_d
            )
        vals_np = vals.float().cpu().numpy()

        offset = 0
        for _, b in active:
            n = b.size
            b.value[:n] = vals_np[offset : offset + n]
            offset += n

    def _build_prev_action_batch_multi(
        self,
        worker_indices: Sequence[int],
        max_len: int,
    ) -> dict[str, torch.Tensor]:
        """Build prev-action batch in CPU NumPy staging arrays and upload in one bulk H2D pass."""
        bsz = len(worker_indices)
        valid_np = self._prev_valid_np[:bsz, :max_len]
        p_bin_np = self._prev_pbin_np[:bsz, :max_len]
        y_bin_np = self._prev_ybin_np[:bsz, :max_len]
        dp_np = self._prev_dp_np[:bsz, :max_len]
        dy_np = self._prev_dy_np[:bsz, :max_len]
        btns_np = self._prev_btns_np[:bsz, :max_len]
        w_cls_np = self._prev_wcls_np[:bsz, :max_len]

        valid_np.fill(False)
        p_bin_np.fill(0)
        y_bin_np.fill(0)
        dp_np.fill(0.0)
        dy_np.fill(0.0)
        btns_np.fill(0.0)
        w_cls_np.fill(0)

        pitch_centers = self.action_space.pitch_centers
        yaw_centers = self.action_space.yaw_centers
        for bi, w_idx in enumerate(worker_indices):
            prev_list = self._prev_action_windows[w_idx]
            for t, act in enumerate(prev_list):
                if act is None:
                    continue
                valid_np[bi, t] = True
                pb = int(act["pitch_bin"])
                yb = int(act["yaw_bin"])
                p_bin_np[bi, t] = pb
                y_bin_np[bi, t] = yb
                dp_np[bi, t] = float(pitch_centers[pb])
                dy_np[bi, t] = float(yaw_centers[yb])
                btns_np[bi, t] = act["buttons"]
                w_cls_np[bi, t] = int(act["weapon_class"])

        return {
            "valid": torch.from_numpy(valid_np).to(self.device, non_blocking=True),
            "pitch_bin": torch.from_numpy(p_bin_np).to(self.device, non_blocking=True),
            "yaw_bin": torch.from_numpy(y_bin_np).to(self.device, non_blocking=True),
            "delta_pitch": torch.from_numpy(dp_np).to(self.device, non_blocking=True),
            "delta_yaw": torch.from_numpy(dy_np).to(self.device, non_blocking=True),
            "buttons": torch.from_numpy(btns_np).to(self.device, non_blocking=True),
            "weapon_class": torch.from_numpy(w_cls_np).to(self.device, non_blocking=True),
        }

    @torch.no_grad()
    def _act_batched(
        self,
        worker_indices: Sequence[int],
        obs_list: Sequence[Mapping[str, Any]],
        *,
        eval_mode: bool = False,
        return_cache_mode: str | None = None,
    ) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray | None, np.ndarray]:
        """Run one batched DINOv2-S + causal temporal Transformer forward pass across active workers.

        `eval_mode` decodes with `decode_eval_action` (no RNG draw unless eval aim is sampled);
        otherwise actions are sampled for training and the group log-probs are returned.
        """
        self.policy.eval()
        bsz = len(worker_indices)
        use_fixed_batch = (
            self._compiled_encode_frames is not None or self._compiled_extract_tokens is not None
        ) and bsz <= self.num_envs
        enc_bsz = self.num_envs if use_fixed_batch else bsz
        host_slice = self._rgb_host_buf[:enc_bsz]
        host_np = host_slice.numpy()
        for bi, obs in enumerate(obs_list):
            host_np[bi] = jpeg_round_trip(obs["rgb"], self.cfg.eval_jpeg_quality)
        rgb_t = (
            host_slice.to(device=self.device, non_blocking=True)
            .permute(0, 3, 1, 2)
            .contiguous()
        )

        ac_dtype = self._autocast_dtype()
        spatial_tokens: torch.Tensor | None = None
        with torch.autocast(
            device_type=self.device.type,
            dtype=ac_dtype,
            enabled=ac_dtype is not None,
        ):
            hm_logits: torch.Tensor | None = None
            if self._compiled_encode_frames is not None:
                frame_feats_all, _ = self._compiled_encode_frames(rgb_t)
                frame_feats = frame_feats_all[:bsz].clone()
            else:
                # `_extract_backbone_tokens` is the compiled fixed-batch backbone when available,
                # for rollouts and eval alike (`rgb_t` is already padded to `enc_bsz`).
                spatial_tokens = self._extract_backbone_tokens(rgb_t)[:bsz].clone()
                frame_feats, _, hm_logits = self.policy._encode_from_backbone_tokens_with_hm(
                    spatial_tokens
                )
            self._last_hm_logits = hm_logits
            for bi, w_idx in enumerate(worker_indices):
                self._feat_windows[w_idx].append(frame_feats[bi])
                self._prev_action_windows[w_idx].append(self._last_actions[w_idx])
                if len(self._feat_windows[w_idx]) > self.cfg.context_len:
                    self._feat_windows[w_idx].pop(0)
                    self._prev_action_windows[w_idx].pop(0)

            lengths = [len(self._feat_windows[w_idx]) for w_idx in worker_indices]
            max_len = max(lengths)
            d_model = int(self.policy.cfg.d_model)
            seq_feats = torch.zeros(
                (bsz, max_len, d_model), device=self.device, dtype=frame_feats.dtype
            )
            valid_frames = torch.zeros((bsz, max_len), device=self.device, dtype=torch.bool)
            for bi, w_idx in enumerate(worker_indices):
                cur_len = lengths[bi]
                seq_feats[bi, :cur_len] = torch.stack(self._feat_windows[w_idx], dim=0)
                valid_frames[bi, :cur_len] = True

            prev_batch = self._build_prev_action_batch_multi(worker_indices, max_len)
            out = self.policy.forward_from_frame_features(
                seq_feats,
                prev_action=prev_batch,
                valid_frames=valid_frames,
                return_hidden=True,
            )

        batch_idx = torch.arange(bsz, device=self.device)
        last_pos = torch.tensor([ln - 1 for ln in lengths], dtype=torch.long, device=self.device)
        last_hidden_np = out["actor_hidden"][batch_idx, last_pos].to(dtype=torch.float16).cpu().numpy()
        last_out = {
            k: v[batch_idx, last_pos]
            for k, v in out.items()
            if k != "actor_hidden"
        }
        self._last_fire_prob = (
            torch.sigmoid(last_out["button_logits"].float()[:, _FIRE_BTN_INDEX]).cpu().numpy()
        )
        if eval_mode:
            act_t = decode_eval_action(
                last_out,
                aim_deterministic=self.cfg.eval_aim_deterministic,
                aim_temperature=self.cfg.eval_aim_temperature,
                fire_threshold=self.cfg.eval_fire_threshold,
                aim_mode=self.cfg.eval_aim_mode,
                pitch_centers=self._pitch_centers_t,
                yaw_centers=self._yaw_centers_t,
            )
            group_lp_t = torch.zeros((bsz, NUM_ACTION_GROUPS), device=self.device)
        else:
            act_t, group_lp_t = sample_factorized_action(
                last_out,
                temperature=self.cfg.temperature,
                return_group_log_probs=True,
                combat_action_mask=self.cfg.combat_action_mask,
            )

        # Coalesce small action scalars into minimal GPU->CPU transfers.
        scalars_cpu = torch.stack(
            [act_t["pitch_bin"], act_t["yaw_bin"], act_t["weapon_class"]], dim=-1
        ).cpu().numpy()
        b_np = act_t["buttons"].cpu().numpy().astype(np.float32)
        group_lp_np = group_lp_t.float().cpu().numpy()

        cached_np: np.ndarray | None = None
        if return_cache_mode == "frame_features":
            cached_np = frame_feats.to(dtype=torch.float16).cpu().numpy()
        elif return_cache_mode == "backbone_tokens":
            assert spatial_tokens is not None
            cached_np = spatial_tokens.to(dtype=torch.float16).cpu().numpy()

        actions = [
            {
                "pitch_bin": int(scalars_cpu[bi, 0]),
                "yaw_bin": int(scalars_cpu[bi, 1]),
                "buttons": b_np[bi],
                "weapon_class": int(scalars_cpu[bi, 2]),
            }
            for bi in range(bsz)
        ]
        return actions, group_lp_np, cached_np, last_hidden_np

    def _act_streaming(
        self, obs: Mapping[str, Any], *, eval_mode: bool = False
    ) -> tuple[dict[str, Any], float]:
        actions, group_lps, _, _ = self._act_batched([0], [obs], eval_mode=eval_mode)
        return actions[0], float(np.sum(group_lps[0]))

    def _peek_next_hidden(
        self, worker_idx: int, next_obs: Mapping[str, Any], action: Mapping[str, Any]
    ) -> np.ndarray:
        """Actor hidden `h_{t+1}` for `next_obs` after `action`, leaving the stream state untouched.

        The history critic is `V(h, s)`, so bootstrapping `V(s_{t+1})` needs the hidden state the
        actor would have at `s_{t+1}`, not the stale `h_t`.
        """
        saved = (
            list(self._feat_windows[worker_idx]),
            list(self._prev_action_windows[worker_idx]),
            self._last_actions[worker_idx],
        )
        self._last_actions[worker_idx] = dict(action)
        try:
            _, _, _, hidden = self._act_batched([worker_idx], [next_obs], eval_mode=True)
        finally:
            self._feat_windows[worker_idx][:] = saved[0]
            self._prev_action_windows[worker_idx][:] = saved[1]
            self._last_actions[worker_idx] = saved[2]
        return hidden[0]

    def _bootstrap_value(
        self, worker_idx: int, next_obs: Mapping[str, Any], action: Mapping[str, Any]
    ) -> float:
        hist = (
            self._peek_next_hidden(worker_idx, next_obs, action)
            if self.cfg.use_history_critic
            else None
        )
        return self._critic_value(next_obs, history_feat=hist)

    def collect_rollout(self) -> dict[str, float]:
        """Collect `cfg.rollout_steps` total transitions across all parallel workers with batched inference."""
        for buf in self.buffers:
            buf.reset(carry_context=self.cfg.context_len - 1)
        self._ep_start_idx = [0] * self.num_envs

        if not self._initialized:
            self.vec_env.reset_all()
            for w in range(self.num_envs):
                self._reset_stream_context(w)
            self._initialized = True

        ep_rewards: list[float] = []
        ep_kills: list[int] = []
        ep_deaths: list[int] = []
        ep_damage: list[float] = []
        ep_team_damage: list[float] = []
        ep_teamkills: list[int] = []
        ep_wins: list[float] = []
        ep_lengths: list[int] = []
        step_hz_vals: list[float] = []
        capture_ms_vals: list[float] = []
        server_ms_vals: list[float] = []
        infer_ms_vals: list[float] = []
        active_counts: list[int] = []

        collected = 0
        client_drops = 0
        t_rollout0 = time.perf_counter()

        while collected < self.cfg.rollout_steps:
            ready = self.vec_env.ready_indices()
            if not ready:
                continue
            active_counts.append(len(ready))

            # Clear temporal stream context for any worker that just finished an async reset.
            # Capture pre-step s_t visibility targets BEFORE step_active() so async resets
            # and t+1 post-step info never cause off-by-one target lag.
            obs_batch: list[dict[str, Any]] = []
            ep_starts: list[bool] = []
            vis_batch: list[LiveVisibilityTargets | None] = []
            for w in ready:
                is_start = self.vec_env.is_episode_start(w)
                if is_start:
                    self._reset_stream_context(w)
                    self._ep_start_idx[w] = self.buffers[w].size
                obs_batch.append(self.vec_env.current_obs(w))
                ep_starts.append(is_start)
                env_w = self.vec_env.envs[w]
                snap_t = getattr(env_w, "_last_snapshot", None)
                vis_t = getattr(env_w, "_last_vis_targets", None)
                if vis_t is None and snap_t is not None and float(self.cfg.aux_coef) > 0.0:
                    ego_slot_w = getattr(env_w, "_ego_slot", -1)
                    vis_t = project_visible_enemies(
                        snap_t,
                        ego_slot=ego_slot_w if ego_slot_w >= 0 else None,
                    )
                vis_batch.append(vis_t)

            t_inf0 = time.perf_counter()
            actions, group_log_probs, cached_np, hidden_np = self._act_batched(
                ready,
                obs_batch,
                return_cache_mode=self.cache_mode if self.cache_mode != "rgb" else None,
            )
            infer_ms_vals.append((time.perf_counter() - t_inf0) * 1000.0)

            step_results = self.vec_env.step_active(ready, actions)
            for bi, (w, next_obs, reward, terminated, truncated, info) in enumerate(step_results):
                done = bool(terminated or truncated)
                dropped = bool(info.get("client_dropped", False))
                if dropped:
                    # The client left the match: `next_obs` is a menu frame, so cut the episode
                    # here and bootstrap from the last real state instead.
                    client_drops += 1
                    trunc_boot = self._critic_value(obs_batch[bi], history_feat=hidden_np[bi])
                elif truncated and not terminated:
                    trunc_boot = self._bootstrap_value(w, next_obs, actions[bi])
                else:
                    trunc_boot = 0.0
                glp = group_log_probs[bi]
                self.buffers[w].add(
                    obs=obs_batch[bi],
                    action=actions[bi],
                    prev_action=self._last_actions[w],
                    log_prob=float(np.sum(glp)),
                    group_log_prob=glp,
                    value=0.0,
                    reward=float(reward),
                    done=done,
                    terminated=bool(terminated),
                    truncated=bool(truncated),
                    trunc_bootstrap_val=float(trunc_boot),
                    episode_start=ep_starts[bi],
                    backbone_tokens=(
                        cached_np[bi]
                        if (cached_np is not None and self.cache_mode == "backbone_tokens")
                        else None
                    ),
                    frame_features=(
                        cached_np[bi]
                        if (cached_np is not None and self.cache_mode == "frame_features")
                        else None
                    ),
                    actor_hidden=hidden_np[bi],
                    vis_targets=vis_batch[bi],
                )
                collected += 1
                self.global_env_steps += 1
                step_hz_vals.append(float(info.get("effective_hz", 0.0)))
                capture_ms_vals.append(float(info.get("capture_ms", 0.0)))
                server_ms_vals.append(float(info.get("server_ms", 0.0)))

                if done and dropped:
                    # Not a real outcome: keep it out of the episode statistics and SIL replay.
                    self._ep_start_idx[w] = self.buffers[w].size
                    self._reset_stream_context(w)
                elif done:
                    dmg_val = float(info.get("episode_damage", 0.0))
                    kills_val = int(info.get("episode_kills", 0))
                    ep_rewards.append(float(info.get("episode_reward", 0.0)))
                    ep_kills.append(kills_val)
                    ep_deaths.append(int(info.get("episode_deaths", 0)))
                    ep_damage.append(dmg_val)
                    ep_team_damage.append(float(info.get("episode_team_damage", 0.0)))
                    ep_teamkills.append(int(info.get("episode_teamkills", 0)))
                    ep_lengths.append(int(info.get("episode_step", 0)))
                    win = episode_win_score(
                        info.get("ego_won_round"), int(info.get("episode_deaths", 0))
                    )
                    if win is not None:
                        ep_wins.append(win)
                    if (
                        self.cfg.sil_coef > 0.0
                        and (dmg_val >= float(self.cfg.sil_min_damage) or kills_val > 0)
                    ):
                        self.sil_replay.add_from_buffer(
                            self.buffers[w],
                            self._ep_start_idx[w],
                            self.buffers[w].size,
                            ep_damage=dmg_val,
                            ep_kills=kills_val,
                        )
                    self._ep_start_idx[w] = self.buffers[w].size
                    self._reset_stream_context(w)
                else:
                    self._last_actions[w] = actions[bi]

        # Batch-evaluate critic values for all collected rollout steps in one GPU pass before GAE.
        self._populate_buffer_values()

        # Compute GAE independently per worker buffer.
        for w in range(self.num_envs):
            buf = self.buffers[w]
            if buf.size == 0:
                continue
            if buf.done[buf.size - 1] or self.vec_env._obs[w] is None:
                last_val = 0.0
            else:
                last_action = self._last_actions[w]
                assert last_action is not None
                last_val = self._bootstrap_value(w, self.vec_env.current_obs(w), last_action)
            buf.compute_gae(last_val, gamma=self.cfg.gamma, gae_lambda=self.cfg.gae_lambda)

        rollout_sec = max(1e-6, time.perf_counter() - t_rollout0)
        all_rewards = np.concatenate([b.reward[: b.size] for b in self.buffers if b.size > 0])

        return {
            "rollout_sec": rollout_sec,
            "collected_steps": float(collected),
            "num_workers": float(self.num_envs),
            "mean_active_workers": float(np.mean(active_counts)) if active_counts else 0.0,
            "aggregate_step_hz": float(collected) / rollout_sec,
            "rollout_step_hz": float(collected) / rollout_sec,
            "mean_per_worker_hz": float(np.mean(step_hz_vals)) if step_hz_vals else 0.0,
            "mean_step_hz": float(collected) / rollout_sec,
            "mean_batch_infer_ms": float(np.mean(infer_ms_vals)) if infer_ms_vals else 0.0,
            "mean_capture_ms": float(np.mean(capture_ms_vals)) if capture_ms_vals else 0.0,
            "mean_server_ms": float(np.mean(server_ms_vals)) if server_ms_vals else 0.0,
            "mean_step_reward": float(np.mean(all_rewards)) if all_rewards.size > 0 else 0.0,
            "sum_rollout_reward": float(np.sum(all_rewards)) if all_rewards.size > 0 else 0.0,
            "episodes_completed": float(len(ep_rewards)),
            "mean_ep_reward": float(np.mean(ep_rewards)) if ep_rewards else float("nan"),
            "mean_ep_kills": float(np.mean(ep_kills)) if ep_kills else float("nan"),
            "mean_ep_deaths": float(np.mean(ep_deaths)) if ep_deaths else float("nan"),
            "mean_ep_damage": float(np.mean(ep_damage)) if ep_damage else float("nan"),
            "mean_ep_team_damage": (
                float(np.mean(ep_team_damage)) if ep_team_damage else float("nan")
            ),
            "mean_ep_teamkills": float(np.mean(ep_teamkills)) if ep_teamkills else float("nan"),
            "mean_ep_steps": float(np.mean(ep_lengths)) if ep_lengths else float("nan"),
            "round_win_rate": float(np.mean(ep_wins)) if ep_wins else float("nan"),
            "client_drops": float(client_drops),
            **{
                f"client_rejoins_w{w}": float(getattr(env_w, "client_rejoins", 0))
                for w, env_w in enumerate(self.vec_env.envs)
            },
        }

    def _build_window_batch(
        self,
        slices: Sequence[tuple[int, int, int, int]],
        pitch_centers: torch.Tensor,
        yaw_centers: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
        """Assemble `(visual, prev_action, valid)` for `(worker, ctx_start, target_start, end)` chunks.

        Each row is `context_len - 1` context slots followed by the chunk's targets. Real context
        is right-aligned against the first target, so target `j` sits at slot `context_len - 1 + j`
        and its window is slots `j .. j + context_len - 1`. Unused slots stay invalid.
        """
        burn = int(self.cfg.context_len) - 1
        bsz = len(slices)
        seq_len = burn + max(e - ts for _, _, ts, e in slices)
        buf0 = self.buffers[0]
        n_btn = self.action_space.config.num_buttons
        if self.cache_mode == "frame_features":
            vis = torch.zeros((bsz, seq_len, buf0.frame_feature_dim), dtype=torch.float16)
        elif self.cache_mode == "backbone_tokens":
            vis = torch.zeros(
                (bsz, seq_len, buf0.num_backbone_tokens, buf0.backbone_dim), dtype=torch.float16
            )
        else:
            vis = torch.zeros(
                (bsz, seq_len, 3, buf0.img_height, buf0.img_width), dtype=torch.uint8
            )
        valid = torch.zeros((bsz, seq_len), dtype=torch.bool)
        prev_valid = torch.zeros((bsz, seq_len), dtype=torch.bool)
        prev_p = torch.zeros((bsz, seq_len), dtype=torch.long)
        prev_y = torch.zeros((bsz, seq_len), dtype=torch.long)
        prev_btns = torch.zeros((bsz, seq_len, n_btn), dtype=torch.float32)
        prev_w = torch.zeros((bsz, seq_len), dtype=torch.long)

        for bi, (w, cs, ts, e) in enumerate(slices):
            buf = self.buffers[w]
            lo = burn - (ts - cs)
            hi = burn + (e - ts)
            vis_np = torch.from_numpy(buf.context_slice(buf._visual_field, cs, e))
            vis[bi, lo:hi] = vis_np.permute(0, 3, 1, 2) if self.cache_mode == "rgb" else vis_np
            valid[bi, lo:hi] = True
            prev_valid[bi, lo:hi] = torch.from_numpy(buf.context_slice("prev_valid", cs, e))
            prev_p[bi, lo:hi] = torch.from_numpy(buf.context_slice("prev_pitch_bin", cs, e))
            prev_y[bi, lo:hi] = torch.from_numpy(buf.context_slice("prev_yaw_bin", cs, e))
            prev_btns[bi, lo:hi] = torch.from_numpy(buf.context_slice("prev_buttons", cs, e))
            prev_w[bi, lo:hi] = torch.from_numpy(buf.context_slice("prev_weapon_class", cs, e))

        prev_p_d = prev_p.to(self.device, non_blocking=True)
        prev_y_d = prev_y.to(self.device, non_blocking=True)
        prev_action = {
            "valid": prev_valid.to(self.device, non_blocking=True),
            "pitch_bin": prev_p_d,
            "yaw_bin": prev_y_d,
            "delta_pitch": pitch_centers[prev_p_d],
            "delta_yaw": yaw_centers[prev_y_d],
            "buttons": prev_btns.to(self.device, non_blocking=True),
            "weapon_class": prev_w.to(self.device, non_blocking=True),
        }
        return vis, prev_action, valid.to(self.device, non_blocking=True)

    def _forward_windows(
        self,
        model: VisualActionPolicy,
        vis: torch.Tensor,
        prev_action: dict[str, torch.Tensor],
        valid: torch.Tensor,
        ac_dtype: torch.dtype | None,
        *,
        return_aux: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Per-target logits `(B, T_targets, ...)` from a `_build_window_batch` batch."""
        if self.cache_mode == "rgb":
            vis_d = vis.to(self.device, non_blocking=True)
        else:
            vis_d = vis.to(
                device=self.device,
                dtype=ac_dtype if ac_dtype is not None else torch.float32,
                non_blocking=True,
            )
        with torch.autocast(
            device_type=self.device.type,
            dtype=ac_dtype,
            enabled=ac_dtype is not None,
        ):
            return model.forward_windows(
                vis_d,
                prev_action,
                visual_kind=self.cache_mode,
                window=int(self.cfg.context_len),
                valid_frames=valid,
                return_aux=return_aux,
            )

    def _forward_sil_chunks(
        self,
        model: VisualActionPolicy,
        *,
        feat_b: torch.Tensor | None,
        tok_b: torch.Tensor | None,
        rgb_b: torch.Tensor | None,
        prev_action_d: dict[str, torch.Tensor],
        valid_d: torch.Tensor,
        ac_dtype: torch.dtype | None,
        return_aux: bool = False,
        return_hidden: bool = False,
    ) -> dict[str, torch.Tensor]:
        if self.cache_mode == "frame_features":
            assert feat_b is not None
            feat_dtype = ac_dtype if ac_dtype is not None else torch.float32
            feat_d = feat_b.to(device=self.device, dtype=feat_dtype, non_blocking=True)
            with torch.autocast(
                device_type=self.device.type,
                dtype=ac_dtype,
                enabled=ac_dtype is not None,
            ):
                return model.forward_from_frame_features(
                    feat_d,
                    prev_action=prev_action_d,
                    valid_frames=valid_d,
                    return_aux=return_aux,
                    return_hidden=return_hidden,
                )
        if self.cache_mode == "backbone_tokens":
            assert tok_b is not None
            tok_dtype = ac_dtype if ac_dtype is not None else torch.float32
            tok_d = tok_b.to(device=self.device, dtype=tok_dtype, non_blocking=True)
            with torch.autocast(
                device_type=self.device.type,
                dtype=ac_dtype,
                enabled=ac_dtype is not None,
            ):
                return model.forward_from_backbone_tokens(
                    tok_d,
                    prev_action=prev_action_d,
                    valid_frames=valid_d,
                    return_aux=return_aux,
                    return_hidden=return_hidden,
                )
        assert rgb_b is not None
        rgb_d = rgb_b.to(self.device, non_blocking=True)
        with torch.autocast(
            device_type=self.device.type,
            dtype=ac_dtype,
            enabled=ac_dtype is not None,
        ):
            return model(
                rgb_d,
                prev_action=prev_action_d,
                valid_frames=valid_d,
                return_aux=return_aux,
                return_hidden=return_hidden,
            )

    def _compute_sil_loss(
        self,
        *,
        rng: np.random.Generator,
        pitch_centers: torch.Tensor,
        yaw_centers: torch.Tensor,
        ac_dtype: torch.dtype | None,
    ) -> torch.Tensor | None:
        """Compute weighted self-imitation (online AWR) NLL loss on positive-combat episodes."""
        if self.cfg.sil_coef <= 0.0 or len(self.sil_replay) == 0:
            return None
        slices = self.sil_replay.sample_chunks(
            self.cfg.sil_batch_chunks, self.cfg.chunk_len, rng
        )
        if not slices:
            return None

        bsz = len(slices)
        max_t = max(e - s for _, s, e in slices)
        img_h = self.buffers[0].img_height
        img_w = self.buffers[0].img_width
        n_tok = self.buffers[0].num_backbone_tokens
        b_dim = self.buffers[0].backbone_dim
        f_dim = self.buffers[0].frame_feature_dim
        n_btn = self.action_space.config.num_buttons

        feat_b: torch.Tensor | None = None
        tok_b: torch.Tensor | None = None
        rgb_b: torch.Tensor | None = None
        if self.cache_mode == "frame_features":
            feat_b = torch.zeros((bsz, max_t, f_dim), dtype=torch.float16)
        elif self.cache_mode == "backbone_tokens":
            tok_b = torch.zeros((bsz, max_t, n_tok, b_dim), dtype=torch.float16)
        else:
            rgb_b = torch.zeros((bsz, max_t, 3, img_h, img_w), dtype=torch.uint8)

        valid_b = torch.zeros((bsz, max_t), dtype=torch.bool)
        weight_b = torch.zeros((bsz, max_t), dtype=torch.float32)
        p_bin_b = torch.zeros((bsz, max_t), dtype=torch.long)
        y_bin_b = torch.zeros((bsz, max_t), dtype=torch.long)
        btns_b = torch.zeros((bsz, max_t, n_btn), dtype=torch.float32)
        w_cls_b = torch.zeros((bsz, max_t), dtype=torch.long)

        prev_valid_b = torch.zeros((bsz, max_t), dtype=torch.bool)
        prev_p_b = torch.zeros((bsz, max_t), dtype=torch.long)
        prev_y_b = torch.zeros((bsz, max_t), dtype=torch.long)
        prev_btns_b = torch.zeros((bsz, max_t, n_btn), dtype=torch.float32)
        prev_w_b = torch.zeros((bsz, max_t), dtype=torch.long)

        for bi, (ep, s, e) in enumerate(slices):
            length = e - s
            if self.cache_mode == "frame_features":
                assert feat_b is not None
                feat_b[bi, :length] = torch.from_numpy(ep.visual[s:e])
            elif self.cache_mode == "backbone_tokens":
                assert tok_b is not None
                tok_b[bi, :length] = torch.from_numpy(ep.visual[s:e])
            else:
                assert rgb_b is not None
                rgb_b[bi, :length] = torch.from_numpy(ep.visual[s:e]).permute(0, 3, 1, 2)
            valid_b[bi, :length] = True
            weight_b[bi, :length] = float(ep.weight)
            p_bin_b[bi, :length] = torch.from_numpy(ep.pitch_bin[s:e])
            y_bin_b[bi, :length] = torch.from_numpy(ep.yaw_bin[s:e])
            btns_b[bi, :length] = torch.from_numpy(ep.buttons[s:e])
            w_cls_b[bi, :length] = torch.from_numpy(ep.weapon_class[s:e])
            prev_valid_b[bi, :length] = torch.from_numpy(ep.prev_valid[s:e])
            prev_p_b[bi, :length] = torch.from_numpy(ep.prev_pitch_bin[s:e])
            prev_y_b[bi, :length] = torch.from_numpy(ep.prev_yaw_bin[s:e])
            prev_btns_b[bi, :length] = torch.from_numpy(ep.prev_buttons[s:e])
            prev_w_b[bi, :length] = torch.from_numpy(ep.prev_weapon_class[s:e])

        valid_d = valid_b.to(self.device, non_blocking=True)
        weight_d = weight_b.to(self.device, non_blocking=True)
        prev_p_d = prev_p_b.to(self.device, non_blocking=True)
        prev_y_d = prev_y_b.to(self.device, non_blocking=True)
        prev_action_d = {
            "valid": prev_valid_b.to(self.device, non_blocking=True),
            "pitch_bin": prev_p_d,
            "yaw_bin": prev_y_d,
            "delta_pitch": pitch_centers[prev_p_d],
            "delta_yaw": yaw_centers[prev_y_d],
            "buttons": prev_btns_b.to(self.device, non_blocking=True),
            "weapon_class": prev_w_b.to(self.device, non_blocking=True),
        }
        actions_d = {
            "pitch_bin": p_bin_b.to(self.device, non_blocking=True),
            "yaw_bin": y_bin_b.to(self.device, non_blocking=True),
            "buttons": btns_b.to(self.device, non_blocking=True),
            "weapon_class": w_cls_b.to(self.device, non_blocking=True),
        }
        outputs = self._forward_sil_chunks(
            self.policy,
            feat_b=feat_b,
            tok_b=tok_b,
            rgb_b=rgb_b,
            prev_action_d=prev_action_d,
            valid_d=valid_d,
            ac_dtype=ac_dtype,
        )
        group_lp, _, _ = evaluate_factorized_action_groups(outputs, actions_d)
        joint_lp = group_lp.sum(dim=-1)
        w_mask = weight_d * valid_d.float()
        return -(joint_lp * w_mask).sum() / w_mask.sum().clamp_min(1.0)

    def ppo_update(self) -> dict[str, float]:
        """Run `cfg.ppo_epochs` clipped PPO + KL-anchor + aux + critic updates.

        Every target step is re-evaluated from the same hard `context_len`-frame window the
        actor saw during the rollout (`VisualActionPolicy.forward_windows`).
        """
        chunk_refs: list[tuple[int, int, int, int]] = []
        adv_parts: list[np.ndarray] = []
        for w, buf in enumerate(self.buffers):
            if buf.size == 0:
                continue
            adv_parts.append(buf.advantages[: buf.size])
            for ctx_s, tgt_s, e in buf.build_context_chunks(
                self.cfg.chunk_len, self.cfg.context_len
            ):
                chunk_refs.append((w, ctx_s, tgt_s, e))

        if not chunk_refs or not adv_parts:
            return {}

        all_adv = np.concatenate(adv_parts, axis=0)
        adv_mean = float(np.mean(all_adv))
        adv_std = float(np.std(all_adv))
        adv_denom = max(1e-6, adv_std)

        ac_dtype = self._autocast_dtype()
        pitch_centers = torch.as_tensor(
            self.action_space.pitch_centers, dtype=torch.float32, device=self.device
        )
        yaw_centers = torch.as_tensor(
            self.action_space.yaw_centers, dtype=torch.float32, device=self.device
        )

        is_critic_warmup = self.update_idx < int(self.cfg.critic_warmup_updates)
        kl_coef_cur = max(
            float(self.cfg.kl_min_coef),
            float(self.cfg.kl_coef) * (float(self.cfg.kl_decay) ** self.actor_update_idx),
        )

        pg_losses: list[float] = []
        vf_losses: list[float] = []
        kl_refs: list[float] = []
        approx_kls: list[float] = []
        entropies: list[float] = []
        clip_fracs: list[float] = []
        sil_losses: list[float] = []
        aux_losses: list[float] = []
        aux_hm_losses: list[float] = []
        aux_hm_peaks: list[float] = []

        use_aux_loss = float(self.cfg.aux_coef) > 0.0 and bool(self.policy.cfg.use_aux_heads)
        hm_pos_w = torch.tensor(
            [float(self.cfg.aux_heatmap_pos_weight)],
            device=self.device,
            dtype=torch.float32,
        )

        # Keep policy in eval() mode during PPO updates so pretrained Dropout layers
        # do not corrupt on-policy importance ratios (new_lp != old_lp on identical weights).
        self.policy.eval()
        self.critic.v_ego_net.train()
        rng = np.random.default_rng(self.cfg.seed + self.update_idx)

        grid_h = self.buffers[0].grid_h
        grid_w = self.buffers[0].grid_w
        n_btn = self.action_space.config.num_buttons

        # Recompute old log-probs and frozen reference logits ONCE per chunk. With exact
        # windows the recomputed log-probs equal the rollout's up to cache precision;
        # `old_lp_drift` reports the gap so a train/act mismatch cannot hide behind the recompute.
        precomputed_ref: list[dict[str, torch.Tensor]] | None = None
        precomputed_old_glp: list[torch.Tensor] | None = None
        old_lp_drift = 0.0
        if not is_critic_warmup:
            precomputed_old_glp = []
            if self.cache_mode != "rgb":
                precomputed_ref = []
            drift_sum = 0.0
            drift_n = 0
            with torch.no_grad():
                for start_c in range(0, len(chunk_refs), self.cfg.minibatch_chunks):
                    c_slices = chunk_refs[start_c : start_c + self.cfg.minibatch_chunks]
                    vis_c, prev_action_c, valid_c_d = self._build_window_batch(
                        c_slices, pitch_centers, yaw_centers
                    )
                    max_t_c = max(e - ts for _, _, ts, e in c_slices)
                    bsz_c = len(c_slices)
                    ap_c = torch.zeros((bsz_c, max_t_c), dtype=torch.long)
                    ay_c = torch.zeros((bsz_c, max_t_c), dtype=torch.long)
                    ab_c = torch.zeros((bsz_c, max_t_c, n_btn), dtype=torch.float32)
                    aw_c = torch.zeros((bsz_c, max_t_c), dtype=torch.long)
                    for bi, (w, _cs, ts, e) in enumerate(c_slices):
                        buf = self.buffers[w]
                        ln = e - ts
                        ap_c[bi, :ln] = torch.from_numpy(buf.pitch_bin[ts:e])
                        ay_c[bi, :ln] = torch.from_numpy(buf.yaw_bin[ts:e])
                        ab_c[bi, :ln] = torch.from_numpy(buf.buttons[ts:e])
                        aw_c[bi, :ln] = torch.from_numpy(buf.weapon_class[ts:e])
                    old_out = self._forward_windows(
                        self.policy, vis_c, prev_action_c, valid_c_d, ac_dtype
                    )
                    old_glp_c, _, _ = evaluate_factorized_action_groups(
                        old_out,
                        {
                            "pitch_bin": ap_c.to(self.device, non_blocking=True),
                            "yaw_bin": ay_c.to(self.device, non_blocking=True),
                            "buttons": ab_c.to(self.device, non_blocking=True),
                            "weapon_class": aw_c.to(self.device, non_blocking=True),
                        },
                        combat_action_mask=self.cfg.combat_action_mask,
                        kl_mode=self.cfg.kl_mode,
                    )
                    old_glp_cpu = old_glp_c.float().cpu()
                    ref_out = (
                        self._forward_windows(
                            self.ref_policy, vis_c, prev_action_c, valid_c_d, ac_dtype
                        )
                        if precomputed_ref is not None
                        else None
                    )
                    for bi, (w, _cs, ts, e) in enumerate(c_slices):
                        ln = e - ts
                        precomputed_old_glp.append(old_glp_cpu[bi, :ln])
                        stored_lp = torch.from_numpy(self.buffers[w].log_prob[ts:e])
                        drift_sum += float((old_glp_cpu[bi, :ln].sum(dim=-1) - stored_lp).abs().sum())
                        drift_n += ln
                        if ref_out is not None:
                            assert precomputed_ref is not None
                            precomputed_ref.append(
                                {
                                    k: ref_out[k][bi, :ln].to(dtype=torch.float16)
                                    for k in (
                                        "pitch_logits",
                                        "yaw_logits",
                                        "button_logits",
                                        "weapon_logits",
                                    )
                                }
                            )
            old_lp_drift = drift_sum / max(1, drift_n)

        early_stop = False
        for _epoch in range(self.cfg.ppo_epochs):
            order = rng.permutation(len(chunk_refs))
            for mb_start in range(0, len(order), self.cfg.minibatch_chunks):
                mb_indices = order[mb_start : mb_start + self.cfg.minibatch_chunks]
                mb_slices = [chunk_refs[int(i)] for i in mb_indices]
                max_t = max(e - ts for _, _, ts, e in mb_slices)
                bsz = len(mb_slices)

                own_t_list: list[np.ndarray] = []
                own_m_list: list[np.ndarray] = []
                opp_t_list: list[np.ndarray] = []
                opp_m_list: list[np.ndarray] = []
                glob_list: list[np.ndarray] = []
                ego_list: list[np.ndarray] = []
                hist_list: list[np.ndarray] = []
                ret_flat_list: list[np.ndarray] = []

                for w, _cs, ts, e in mb_slices:
                    buf = self.buffers[w]
                    own_t_list.append(buf.own_team[ts:e])
                    own_m_list.append(buf.own_mask[ts:e])
                    opp_t_list.append(buf.opp_team[ts:e])
                    opp_m_list.append(buf.opp_mask[ts:e])
                    glob_list.append(buf.global_state[ts:e])
                    ego_list.append(buf.ego_own_idx[ts:e])
                    if self.cfg.use_history_critic:
                        hist_list.append(buf.actor_hidden[ts:e])
                    ret_flat_list.append(buf.returns[ts:e])

                # Always update privileged critic (including during critic warmup).
                own_t_d = torch.from_numpy(np.concatenate(own_t_list, axis=0)).to(
                    self.device, non_blocking=True
                )
                own_m_d = torch.from_numpy(np.concatenate(own_m_list, axis=0)).to(
                    self.device, non_blocking=True
                )
                opp_t_d = torch.from_numpy(np.concatenate(opp_t_list, axis=0)).to(
                    self.device, non_blocking=True
                )
                opp_m_d = torch.from_numpy(np.concatenate(opp_m_list, axis=0)).to(
                    self.device, non_blocking=True
                )
                glob_d = torch.from_numpy(np.concatenate(glob_list, axis=0)).to(
                    self.device, non_blocking=True
                )
                ego_d = torch.from_numpy(np.concatenate(ego_list, axis=0)).to(
                    self.device, non_blocking=True
                )
                hist_d = (
                    torch.from_numpy(np.concatenate(hist_list, axis=0)).to(
                        self.device, dtype=torch.float32, non_blocking=True
                    )
                    if (self.cfg.use_history_critic and hist_list)
                    else None
                )
                ret_d = torch.from_numpy(np.concatenate(ret_flat_list, axis=0)).to(
                    self.device, non_blocking=True
                )

                v_pred = self.critic.ego_value(
                    own_t_d, own_m_d, opp_t_d, opp_m_d, glob_d, ego_d, history_feat=hist_d
                )
                # Plain MSE: returns are unnormalized (roughly -2..+6), so PPO value clipping
                # would zero the gradient once V moved a fraction of the way to its target.
                vf_loss = 0.5 * (v_pred - ret_d).pow(2).mean()

                self.critic_opt.zero_grad(set_to_none=True)
                (self.cfg.vf_coef * vf_loss).backward()
                torch.nn.utils.clip_grad_norm_(
                    self.critic.v_ego_net.parameters(), self.cfg.max_grad_norm
                )
                self.critic_opt.step()
                vf_losses.append(float(vf_loss.item()))

                if is_critic_warmup:
                    continue

                vis_b, prev_action_d, valid_d = self._build_window_batch(
                    mb_slices, pitch_centers, yaw_centers
                )
                loss_mask_b = torch.zeros((bsz, max_t), dtype=torch.bool)
                p_bin_b = torch.zeros((bsz, max_t), dtype=torch.long)
                y_bin_b = torch.zeros((bsz, max_t), dtype=torch.long)
                btns_b = torch.zeros((bsz, max_t, n_btn), dtype=torch.float32)
                w_cls_b = torch.zeros((bsz, max_t), dtype=torch.long)

                old_lp_b = torch.zeros((bsz, max_t), dtype=torch.float32)
                old_glp_b = torch.zeros((bsz, max_t, NUM_ACTION_GROUPS), dtype=torch.float32)
                adv_b = torch.zeros((bsz, max_t), dtype=torch.float32)
                aux_valid_b = (
                    torch.zeros((bsz, max_t), dtype=torch.bool) if use_aux_loss else None
                )
                aux_hm_b = (
                    torch.zeros((bsz, max_t, grid_h, grid_w), dtype=torch.float32)
                    if use_aux_loss
                    else None
                )
                aux_los_b = (
                    torch.zeros((bsz, max_t), dtype=torch.float32) if use_aux_loss else None
                )
                aux_ch_b = (
                    torch.zeros((bsz, max_t), dtype=torch.float32) if use_aux_loss else None
                )

                for bi, (w, _cs, ts, e) in enumerate(mb_slices):
                    buf = self.buffers[w]
                    length = e - ts
                    loss_mask_b[bi, :length] = True
                    p_bin_b[bi, :length] = torch.from_numpy(buf.pitch_bin[ts:e])
                    y_bin_b[bi, :length] = torch.from_numpy(buf.yaw_bin[ts:e])
                    btns_b[bi, :length] = torch.from_numpy(buf.buttons[ts:e])
                    w_cls_b[bi, :length] = torch.from_numpy(buf.weapon_class[ts:e])

                    if aux_valid_b is not None:
                        assert aux_hm_b is not None
                        assert aux_los_b is not None
                        assert aux_ch_b is not None
                        aux_valid_b[bi, :length] = torch.from_numpy(buf.aux_valid[ts:e])
                        aux_hm_b[bi, :length] = torch.from_numpy(buf.aux_heatmap[ts:e])
                        aux_los_b[bi, :length] = torch.from_numpy(buf.aux_enemy_los[ts:e])
                        aux_ch_b[bi, :length] = torch.from_numpy(buf.aux_crosshair_enemy[ts:e])

                    if precomputed_old_glp is not None:
                        c_old_glp = precomputed_old_glp[int(mb_indices[bi])]
                        old_glp_b[bi, :length] = c_old_glp
                        old_lp_b[bi, :length] = c_old_glp.sum(dim=-1)
                    else:
                        old_lp_b[bi, :length] = torch.from_numpy(buf.log_prob[ts:e])
                        old_glp_b[bi, :length] = torch.from_numpy(buf.group_log_prob[ts:e])
                    adv_b[bi, :length] = torch.from_numpy(
                        (buf.advantages[ts:e] - adv_mean) / adv_denom
                    )

                loss_mask_d = loss_mask_b.to(self.device, non_blocking=True)
                actions_d = {
                    "pitch_bin": p_bin_b.to(self.device, non_blocking=True),
                    "yaw_bin": y_bin_b.to(self.device, non_blocking=True),
                    "buttons": btns_b.to(self.device, non_blocking=True),
                    "weapon_class": w_cls_b.to(self.device, non_blocking=True),
                }
                old_lp_d = old_lp_b.to(self.device, non_blocking=True)
                old_glp_d = old_glp_b.to(self.device, non_blocking=True)
                adv_d = adv_b.to(self.device, non_blocking=True)

                outputs = self._forward_windows(
                    self.policy,
                    vis_b,
                    prev_action_d,
                    valid_d,
                    ac_dtype,
                    return_aux=use_aux_loss,
                )
                if precomputed_ref is not None:
                    ref_outputs: dict[str, torch.Tensor] = {}
                    for k in ("pitch_logits", "yaw_logits", "button_logits", "weapon_logits"):
                        dim_k = int(outputs[k].shape[-1])
                        buf_k = torch.zeros(
                            (bsz, max_t, dim_k), device=self.device, dtype=torch.float32
                        )
                        for bi, c_idx in enumerate(mb_indices):
                            r_chunk = precomputed_ref[int(c_idx)][k]
                            buf_k[bi, : r_chunk.shape[0]] = r_chunk.float()
                        ref_outputs[k] = buf_k
                else:
                    with torch.no_grad():
                        ref_outputs = self._forward_windows(
                            self.ref_policy, vis_b, prev_action_d, valid_d, ac_dtype
                        )

                new_glp, entropy, kl_ref = evaluate_factorized_action_groups(
                    outputs,
                    actions_d,
                    ref_outputs=ref_outputs,
                    combat_action_mask=self.cfg.combat_action_mask,
                    kl_mode=self.cfg.kl_mode,
                )
                mask_f = loss_mask_d.float()
                denom = mask_f.sum().clamp_min(1.0)

                if self.cfg.per_group_ppo_clipping:
                    g_log_ratio = (new_glp - old_glp_d).clamp(-20.0, 20.0)
                    g_ratio = g_log_ratio.exp()
                    adv_exp = adv_d.unsqueeze(-1)
                    surr1 = g_ratio * adv_exp
                    surr2 = (
                        g_ratio.clamp(1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * adv_exp
                    )
                    mask_g = mask_f.unsqueeze(-1)
                    pg_loss = -(torch.minimum(surr1, surr2) * mask_g).sum() / (
                        denom * NUM_ACTION_GROUPS
                    )
                    with torch.no_grad():
                        approx_kl = (
                            (((g_ratio - 1.0) - g_log_ratio) * mask_g).sum(dim=(0, 1)) / denom
                        ).sum()
                        clip_frac = (
                            ((g_ratio - 1.0).abs() > self.cfg.clip_eps).float() * mask_g
                        ).sum() / (denom * NUM_ACTION_GROUPS)
                else:
                    new_lp = new_glp.sum(dim=-1)
                    log_ratio = (new_lp - old_lp_d).clamp(-20.0, 20.0)
                    ratio = log_ratio.exp()
                    surr1 = ratio * adv_d
                    surr2 = ratio.clamp(1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * adv_d
                    pg_loss = -(torch.minimum(surr1, surr2) * mask_f).sum() / denom
                    with torch.no_grad():
                        approx_kl = (((ratio - 1.0) - log_ratio) * mask_f).sum() / denom
                        clip_frac = (
                            ((ratio - 1.0).abs() > self.cfg.clip_eps).float() * mask_f
                        ).sum() / denom

                ent_mean = (entropy * mask_f).sum() / denom
                kl_ref_mean = (kl_ref * mask_f).sum() / denom

                actor_loss = pg_loss + kl_coef_cur * kl_ref_mean - self.cfg.ent_coef * ent_mean
                if use_aux_loss:
                    assert aux_valid_b is not None
                    assert aux_hm_b is not None
                    assert aux_los_b is not None
                    assert aux_ch_b is not None
                    aux_valid_d = aux_valid_b.to(self.device, non_blocking=True)
                    aux_hm_d = aux_hm_b.to(self.device, non_blocking=True)
                    aux_los_d = aux_los_b.to(self.device, non_blocking=True)
                    aux_ch_d = aux_ch_b.to(self.device, non_blocking=True)

                    aux_mask = loss_mask_d & aux_valid_d
                    aux_mask_f = aux_mask.float()
                    aux_denom = aux_mask_f.sum().clamp_min(1.0)
                    zero_scalar = torch.zeros((), device=self.device, dtype=torch.float32)

                    aux_hm_loss = zero_scalar
                    if (
                        float(self.cfg.aux_heatmap_weight) > 0.0
                        and "aux_enemy_heatmap_logits" in outputs
                        and aux_mask.any()
                    ):
                        hm_logits = outputs["aux_enemy_heatmap_logits"]
                        hm_raw = F.binary_cross_entropy_with_logits(
                            hm_logits,
                            aux_hm_d,
                            pos_weight=hm_pos_w,
                            reduction="none",
                        )
                        hm_denom = (
                            aux_mask_f.sum() * float(hm_logits.shape[-2] * hm_logits.shape[-1])
                        ).clamp_min(1.0)
                        aux_hm_loss = (
                            hm_raw * aux_mask_f.unsqueeze(-1).unsqueeze(-1)
                        ).sum() / hm_denom

                    aux_los_loss = zero_scalar
                    if (
                        float(self.cfg.aux_los_weight) > 0.0
                        and "aux_enemy_los_logits" in outputs
                        and aux_mask.any()
                    ):
                        los_raw = F.binary_cross_entropy_with_logits(
                            outputs["aux_enemy_los_logits"],
                            aux_los_d,
                            reduction="none",
                        )
                        aux_los_loss = (los_raw * aux_mask_f).sum() / aux_denom

                    aux_ch_loss = zero_scalar
                    if (
                        float(self.cfg.aux_crosshair_weight) > 0.0
                        and "aux_crosshair_enemy_logits" in outputs
                        and aux_mask.any()
                    ):
                        ch_raw = F.binary_cross_entropy_with_logits(
                            outputs["aux_crosshair_enemy_logits"],
                            aux_ch_d,
                            reduction="none",
                        )
                        aux_ch_loss = (ch_raw * aux_mask_f).sum() / aux_denom

                    aux_loss_t = (
                        float(self.cfg.aux_heatmap_weight) * aux_hm_loss
                        + float(self.cfg.aux_los_weight) * aux_los_loss
                        + float(self.cfg.aux_crosshair_weight) * aux_ch_loss
                    )
                    if aux_mask.any():
                        actor_loss = actor_loss + float(self.cfg.aux_coef) * aux_loss_t
                    aux_losses.append(float(aux_loss_t.item()))
                    aux_hm_losses.append(float(aux_hm_loss.item()))
                    if "aux_enemy_heatmap_logits" in outputs and loss_mask_d.any():
                        with torch.no_grad():
                            hm_pk = (
                                torch.sigmoid(outputs["aux_enemy_heatmap_logits"].float())
                                .amax(dim=(-2, -1))[loss_mask_d]
                                .mean()
                            )
                            aux_hm_peaks.append(float(hm_pk.item()))

                sil_loss_t = self._compute_sil_loss(
                    rng=rng,
                    pitch_centers=pitch_centers,
                    yaw_centers=yaw_centers,
                    ac_dtype=ac_dtype,
                )
                if sil_loss_t is not None:
                    actor_loss = actor_loss + float(self.cfg.sil_coef) * sil_loss_t
                    sil_losses.append(float(sil_loss_t.item()))

                self.actor_opt.zero_grad(set_to_none=True)
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.max_grad_norm)
                self.actor_opt.step()

                pg_losses.append(float(pg_loss.item()))
                kl_refs.append(float(kl_ref_mean.item()))
                approx_kls.append(float(approx_kl.item()))
                entropies.append(float(ent_mean.item()))
                clip_fracs.append(float(clip_frac.item()))

                if (
                    self.cfg.target_kl is not None
                    and float(approx_kl.item()) > 1.5 * self.cfg.target_kl
                ):
                    early_stop = True
                    break
            if early_stop:
                break

        self.update_idx += 1
        if not is_critic_warmup:
            self.actor_update_idx += 1
        return {
            "pg_loss": float(np.mean(pg_losses)) if pg_losses else 0.0,
            "vf_loss": float(np.mean(vf_losses)) if vf_losses else 0.0,
            "kl_to_stage2b": float(np.mean(kl_refs)) if kl_refs else 0.0,
            "kl_coef_cur": kl_coef_cur,
            "approx_kl": float(np.mean(approx_kls)) if approx_kls else 0.0,
            "entropy": float(np.mean(entropies)) if entropies else 0.0,
            "clip_frac": float(np.mean(clip_fracs)) if clip_fracs else 0.0,
            "aux_loss": float(np.mean(aux_losses)) if aux_losses else 0.0,
            "aux_hm_loss": float(np.mean(aux_hm_losses)) if aux_hm_losses else 0.0,
            "aux_hm_peak": float(np.mean(aux_hm_peaks)) if aux_hm_peaks else 0.0,
            "sil_loss": float(np.mean(sil_losses)) if sil_losses else 0.0,
            "sil_episodes": float(len(self.sil_replay)),
            "sil_steps": float(self.sil_replay.total_steps),
            "critic_warmup": 1.0 if is_critic_warmup else 0.0,
            "adv_mean": adv_mean,
            "adv_std": adv_std,
            "early_stop_kl": 1.0 if early_stop else 0.0,
            "old_lp_drift": old_lp_drift,
        }

    def evaluate_fast_slice(
        self,
        scenarios: Sequence[CombatScenario] | None = None,
        *,
        repeats: int = 1,
        host_timescale: float | None = None,
        bot_difficulty: int | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Run a fixed-seed fast evaluation pass over the combat scenario slice across all workers.

        Actions come from `decode_eval_action`. Compare gate numbers only at equal
        `host_timescale`; it is returned in the result for that reason.
        """
        eval_scenarios = list(
            scenarios if scenarios is not None else resolve_scenarios(FAST_EVAL_SCENARIO_NAMES)
        )
        queue: list[CombatScenario] = []
        for _ in range(max(1, int(repeats))):
            queue.extend(eval_scenarios)

        eval_seed = self.cfg.eval_seed if seed is None else int(seed)
        ts = self.vec_env.host_timescale if host_timescale is None else float(host_timescale)

        # Save RNG state and configure fixed eval seed.
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None
        np_rng = np.random.get_state()
        torch.manual_seed(eval_seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed(eval_seed)
        np.random.seed(eval_seed)

        # Temporarily adjust pacing timescale and disable training shaping for pure eval metrics.
        orig_dt = self.vec_env._step_dt
        self.vec_env._step_dt = 1.0 / max(1e-3, self.vec_env.step_hz * max(0.25, ts))
        orig_next_deadline = self.vec_env._next_deadline
        orig_shaping = [getattr(e, "shaping_enabled", True) for e in self.vec_env.envs]
        for e in self.vec_env.envs:
            e.shaping_enabled = False

        try:
            self.vec_env._drain_pending_resets(wait=True)
            episodes: list[dict[str, Any]] = []
            assigned: dict[int, CombatScenario] = {}
            q_idx = 0

            # Seed initial batch of workers with scenarios from the queue.
            init_futs: dict[int, Any] = {}
            for w in range(min(self.num_envs, len(queue))):
                sc = queue[q_idx]
                q_idx += 1
                assigned[w] = sc
                opts: dict[str, Any] = {"scenario": sc, "host_timescale": ts}
                if bot_difficulty is not None:
                    opts["bot_difficulty"] = int(bot_difficulty)
                init_futs[w] = self.vec_env._reset_pool.submit(
                    self.vec_env.envs[w].reset, options=opts
                )

            obs_map: dict[int, dict[str, Any]] = {}
            for w, fut in init_futs.items():
                obs_w, _ = fut.result()
                obs_map[w] = obs_w
                self._reset_stream_context(w)

            self.vec_env._next_deadline = time.perf_counter() + self.vec_env._step_dt
            pending_eval_resets: dict[int, tuple[CombatScenario, Any]] = {}
            total_steps = 0
            dropped_episodes = 0
            # Fire probability on frames with a teammate in view and no enemy in view. The flags
            # come from the step that produced each observation, so reset frames are not counted.
            view_flags: dict[int, tuple[bool, bool]] = {}
            teammate_only_fire_p: list[float] = []
            fire_p_vis: list[float] = []
            fire_p_novis: list[float] = []
            hm_loc_errs: list[float] = []
            # Aim behaviour on frames with an enemy in view, from the action actually sent: whether
            # the turn points toward the enemy, how much of the angular error it removes, and per
            # episode the steps from the enemy first being visible to the first shot.
            vis_abs_dy: list[float] = []
            novis_abs_dy: list[float] = []
            turn_toward: list[float] = []
            ang_red: list[float] = []
            ep_step: dict[int, int] = {}
            first_vis_step: dict[int, int] = {}
            ttfs_steps: list[int] = []
            vis_eps_no_shot = 0
            fired_vis: list[float] = []
            fired_novis: list[float] = []
            fired_ep: dict[int, bool] = {}
            t0 = time.perf_counter()

            while obs_map or pending_eval_resets:
                for w in list(pending_eval_resets.keys()):
                    sc, fut = pending_eval_resets[w]
                    if fut.done():
                        del pending_eval_resets[w]
                        obs_w, _ = fut.result()
                        obs_map[w] = obs_w
                        assigned[w] = sc
                        self._reset_stream_context(w)
                        ep_step[w] = 0
                        first_vis_step.pop(w, None)
                        fired_ep[w] = False

                if not obs_map:
                    time.sleep(0.01)
                    continue

                active_ws = sorted(obs_map.keys())
                obs_batch = [obs_map[w] for w in active_ws]
                actions, _, _, _ = self._act_batched(active_ws, obs_batch, eval_mode=True)
                hm_pred = (
                    self._last_hm_logits.float().cpu().numpy()
                    if self._last_hm_logits is not None
                    else None
                )
                for bi, w in enumerate(active_ws):
                    enemy_in_view, teammate_in_view = view_flags.get(w, (False, False))
                    if teammate_in_view and not enemy_in_view:
                        teammate_only_fire_p.append(float(self._last_fire_prob[bi]))
                    # `_last_vis_targets` describes the observation being acted on right now.
                    vis_t = getattr(self.vec_env.envs[w], "_last_vis_targets", None)
                    if vis_t is None:
                        continue
                    (fire_p_vis if vis_t.enemy_los else fire_p_novis).append(
                        float(self._last_fire_prob[bi])
                    )
                    step_i = ep_step.get(w, 0)
                    ep_step[w] = step_i + 1
                    turn_p = float(self.action_space.pitch_centers[int(actions[bi]["pitch_bin"])])
                    turn_y = float(self.action_space.yaw_centers[int(actions[bi]["yaw_bin"])])
                    (vis_abs_dy if vis_t.enemy_los else novis_abs_dy).append(abs(turn_y))
                    fire_now = bool(float(np.asarray(actions[bi]["buttons"])[_FIRE_BTN_INDEX]) > 0.5)
                    (fired_vis if vis_t.enemy_los else fired_novis).append(1.0 if fire_now else 0.0)
                    if vis_t.enemy_los:
                        first_vis_step.setdefault(w, step_i)
                        err_p = float(vis_t.target_delta_pitch)
                        err_y = float(vis_t.target_delta_yaw)
                        err = math.hypot(err_p, err_y)
                        if err >= 1.0:
                            turn_toward.append(1.0 if turn_p * err_p + turn_y * err_y > 0.0 else 0.0)
                            ang_red.append(1.0 - math.hypot(err_p - turn_p, err_y - turn_y) / err)
                    if fire_now and w in first_vis_step and not fired_ep.get(w, False):
                        fired_ep[w] = True
                        ttfs_steps.append(step_i - first_vis_step[w])
                    if hm_pred is not None and vis_t.enemy_los and float(vis_t.heatmap.max()) > 0.5:
                        pr, pc = np.unravel_index(int(hm_pred[bi].argmax()), hm_pred[bi].shape)
                        gt_rows, gt_cols = np.nonzero(vis_t.heatmap > 0.5)
                        # Distance to the nearest labelled cell (0 when the peak is on an enemy).
                        hm_loc_errs.append(
                            float(np.sqrt((gt_rows - pr) ** 2 + (gt_cols - pc) ** 2).min())
                        )

                t_step = time.perf_counter()
                apply_futs = [
                    self.vec_env._step_pool.submit(self.vec_env.envs[w].apply_action_only, act)
                    for w, act in zip(active_ws, actions, strict=True)
                ]
                for f in apply_futs:
                    f.result()

                if self.vec_env.pace_realtime and self.vec_env._next_deadline is not None:
                    rem = self.vec_env._next_deadline - time.perf_counter()
                    if rem > 0.0005:
                        time.sleep(rem)
                    self.vec_env._next_deadline = max(
                        self.vec_env._next_deadline + self.vec_env._step_dt,
                        time.perf_counter(),
                    )

                obs_futs = [
                    (w, self.vec_env._step_pool.submit(self.vec_env.envs[w].observe_after_action, t_step))
                    for w in active_ws
                ]
                for bi, (w, fut) in enumerate(obs_futs):
                    next_obs, _rew, terminated, truncated, info = fut.result()
                    total_steps += 1
                    view_flags[w] = (
                        bool(info.get("enemy_in_view", False)),
                        bool(info.get("teammate_in_view", False)),
                    )
                    if terminated or truncated:
                        view_flags.pop(w, None)
                        if (
                            not info.get("client_dropped")
                            and w in first_vis_step
                            and not fired_ep.get(w, False)
                        ):
                            vis_eps_no_shot += 1
                        first_vis_step.pop(w, None)
                        fired_ep[w] = False
                        ep_step[w] = 0
                        sc_done = assigned.pop(w)
                        del obs_map[w]
                        self._reset_stream_context(w)
                        if info.get("client_dropped"):
                            # Not a real outcome: discard the episode and rerun its scenario.
                            queue.append(sc_done)
                            dropped_episodes += 1
                        else:
                            episodes.append(
                                {
                                    "scenario": sc_done.name,
                                    "kind": sc_done.kind,
                                    "ego_team": sc_done.ego_team,
                                    "steps": int(info.get("episode_step", 0)),
                                    "reward": float(info.get("episode_reward", 0.0)),
                                    "damage": float(info.get("episode_damage", 0.0)),
                                    "damage_taken": float(info.get("episode_damage_taken", 0.0)),
                                    "kills": int(info.get("episode_kills", 0)),
                                    "team_damage": float(info.get("episode_team_damage", 0.0)),
                                    "teamkills": int(info.get("episode_teamkills", 0)),
                                    "deaths": int(info.get("episode_deaths", 0)),
                                    "won": info.get("ego_won_round"),
                                    "win_score": episode_win_score(
                                        info.get("ego_won_round"), int(info.get("episode_deaths", 0))
                                    ),
                                }
                            )
                        if q_idx < len(queue):
                            next_sc = queue[q_idx]
                            q_idx += 1
                            opts = {"scenario": next_sc, "host_timescale": ts}
                            if bot_difficulty is not None:
                                opts["bot_difficulty"] = int(bot_difficulty)
                            pending_eval_resets[w] = (
                                next_sc,
                                self.vec_env._reset_pool.submit(
                                    self.vec_env.envs[w].reset, options=opts
                                ),
                            )
                    else:
                        obs_map[w] = next_obs
                        self._last_actions[w] = actions[bi]

            elapsed = max(1e-6, time.perf_counter() - t0)
            wins = [ep["win_score"] for ep in episodes if ep["win_score"] is not None]
            duel_wins = [
                ep["win_score"]
                for ep in episodes
                if ep["kind"] == "duel" and ep["win_score"] is not None
            ]
            return {
                "host_timescale": ts,
                "num_episodes": len(episodes),
                "dropped_episodes": dropped_episodes,
                "total_steps": total_steps,
                "elapsed_sec": elapsed,
                "aggregate_wall_hz": total_steps / elapsed,
                "mean_reward": float(np.mean([e["reward"] for e in episodes])) if episodes else 0.0,
                "damage_per_ep": float(np.mean([e["damage"] for e in episodes])) if episodes else 0.0,
                "damage_taken_per_ep": (
                    float(np.mean([e["damage_taken"] for e in episodes])) if episodes else 0.0
                ),
                "kills_per_ep": float(np.mean([e["kills"] for e in episodes])) if episodes else 0.0,
                "team_damage_per_ep": (
                    float(np.mean([e["team_damage"] for e in episodes])) if episodes else 0.0
                ),
                "teamkills_per_ep": (
                    float(np.mean([e["teamkills"] for e in episodes])) if episodes else 0.0
                ),
                "fire_p_teammate_only": (
                    float(np.mean(teammate_only_fire_p)) if teammate_only_fire_p else float("nan")
                ),
                "teammate_only_frames": len(teammate_only_fire_p),
                "fire_p_vis": float(np.mean(fire_p_vis)) if fire_p_vis else float("nan"),
                "turn_toward_enemy_frac": (
                    float(np.mean(turn_toward)) if turn_toward else float("nan")
                ),
                "ang_red_vis": float(np.mean(ang_red)) if ang_red else float("nan"),
                # Fraction of frames on which fire was actually sent (after the fire threshold).
                "fire_rate_vis": float(np.mean(fired_vis)) if fired_vis else float("nan"),
                "fire_rate_novis": float(np.mean(fired_novis)) if fired_novis else float("nan"),
                "ttfs_steps_median": (
                    float(np.median(ttfs_steps)) if ttfs_steps else float("nan")
                ),
                "ttfs_steps": list(ttfs_steps),
                "vis_episodes_no_shot": int(vis_eps_no_shot),
                "vis_abs_dy": vis_abs_dy,
                "novis_abs_dy": novis_abs_dy,
                "fire_p_novis": float(np.mean(fire_p_novis)) if fire_p_novis else float("nan"),
                "hm_loc_err_patches": (
                    float(np.mean(hm_loc_errs)) if hm_loc_errs else float("nan")
                ),
                "damage_se": (
                    float(np.std([e["damage"] for e in episodes], ddof=1) / math.sqrt(len(episodes)))
                    if len(episodes) > 1
                    else float("nan")
                ),
                "deaths_per_ep": float(np.mean([e["deaths"] for e in episodes])) if episodes else 0.0,
                "win_rate": float(np.mean(wins)) if wins else float("nan"),
                "duel_1v1_win_rate": float(np.mean(duel_wins)) if duel_wins else float("nan"),
                "mean_steps": float(np.mean([e["steps"] for e in episodes])) if episodes else 0.0,
                "episodes": episodes,
            }
        finally:
            self.vec_env._step_dt = orig_dt
            self.vec_env._next_deadline = orig_next_deadline
            for e, flag in zip(self.vec_env.envs, orig_shaping, strict=True):
                e.shaping_enabled = flag
            self._initialized = False  # Force clean reset before next training rollout.
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state(cuda_rng, self.device)
            np.random.set_state(np_rng)

    def load_checkpoint(self, checkpoint_path: str | Path) -> None:
        """Resume policy, critic, optimizer states, and counters while keeping Stage 2b KL anchor."""
        ckpt_path = Path(checkpoint_path)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {ckpt_path}")
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if not isinstance(payload, Mapping):
            raise ValueError(f"Invalid checkpoint payload in {ckpt_path}")

        if isinstance(payload.get("model"), Mapping):
            self.policy.load_state_dict(payload["model"], strict=False)
        if isinstance(payload.get("critic_model"), Mapping):
            self.critic.load_state_dict(payload["critic_model"], strict=False)
        if isinstance(payload.get("actor_opt"), Mapping):
            try:
                self.actor_opt.load_state_dict(payload["actor_opt"])
            except Exception as exc:
                logger.warning("Skipped actor optimizer state on resume (%s)", exc)
        if isinstance(payload.get("critic_opt"), Mapping):
            try:
                self.critic_opt.load_state_dict(payload["critic_opt"])
            except Exception as exc:
                logger.warning("Skipped critic optimizer state on resume (%s)", exc)

        self.update_idx = int(payload.get("update", 0))
        self.actor_update_idx = int(
            payload.get(
                "actor_update_idx",
                max(0, self.update_idx - int(self.cfg.critic_warmup_updates)),
            )
        )
        self.global_env_steps = int(payload.get("global_env_steps", 0))
        self.best_mean_reward = float(payload.get("best_mean_reward", -float("inf")))
        if "bot_difficulty" in payload:
            self._set_bot_difficulty(int(payload["bot_difficulty"]))
        if "curriculum_qualify_streak" in payload:
            self._curriculum_qualify_streak = int(payload["curriculum_qualify_streak"])
        logger.info(
            "Resumed online PPO from %s at update=%d steps=%d best_rew=%.4f bot_diff=%d",
            ckpt_path,
            self.update_idx,
            self.global_env_steps,
            self.best_mean_reward,
            self.current_bot_difficulty,
        )

    def _prune_checkpoints(self) -> None:
        """Keep `keep_last_checkpoints` recent updates plus `keep_milestone_every` milestones."""
        keep_last = int(self.cfg.keep_last_checkpoints)
        if keep_last <= 0:
            return
        milestone = int(self.cfg.keep_milestone_every)
        numbered: list[tuple[int, Path]] = []
        for path in self.output_dir.glob("update_*.pt"):
            stem = path.stem
            try:
                u_num = int(stem.split("_", 1)[1])
            except (IndexError, ValueError):
                continue
            numbered.append((u_num, path))
        numbered.sort(key=lambda pair: pair[0])
        if len(numbered) <= keep_last:
            return
        recent_set = {p for _, p in numbered[-keep_last:]}
        for u_num, path in numbered:
            if path in recent_set:
                continue
            if milestone > 0 and u_num % milestone == 0:
                continue
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass

    def save_checkpoint(self, tag: str = "latest") -> Path:
        ckpt_path = self.output_dir / f"{tag}.pt"
        payload = {
            "update": self.update_idx,
            "actor_update_idx": self.actor_update_idx,
            "global_env_steps": self.global_env_steps,
            "best_mean_reward": self.best_mean_reward,
            "bot_difficulty": int(self.current_bot_difficulty),
            "curriculum_qualify_streak": int(self._curriculum_qualify_streak),
            "ppo_config": asdict(self.cfg),
            "config": self.policy_raw_cfg,
            "model": self.policy.state_dict(),
            "critic_model": self.critic.state_dict(),
            "actor_opt": self.actor_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
        }
        tmp_path = ckpt_path.with_suffix(".pt.tmp")
        torch.save(payload, tmp_path)
        tmp_path.replace(ckpt_path)
        return ckpt_path

    def train(self, num_updates: int | None = None) -> list[dict[str, Any]]:
        """Run online PPO updates with periodic eval, checkpointing, and JSONL metrics logging."""
        if num_updates is None:
            total = max(0, int(self.cfg.total_updates) - self.update_idx)
        else:
            total = int(num_updates)
        history: list[dict[str, Any]] = []

        for _ in range(total):
            roll_stats = self.collect_rollout()
            t_upd0 = time.perf_counter()
            upd_stats = self.ppo_update()
            upd_sec = time.perf_counter() - t_upd0

            eval_stats: dict[str, Any] = {}
            eval_bot_diff = int(self.current_bot_difficulty)
            promoted = False
            if (
                self.cfg.eval_every_updates > 0
                and self.update_idx % self.cfg.eval_every_updates == 0
                and self.env.cfg.use_combat_scenarios
            ):
                ev = self.evaluate_fast_slice(
                    repeats=max(1, int(self.cfg.eval_repeats)),
                    bot_difficulty=eval_bot_diff,
                )
                eval_stats = {
                    "eval_bot_difficulty": eval_bot_diff,
                    "eval_mean_reward": ev["mean_reward"],
                    "eval_damage_per_ep": ev["damage_per_ep"],
                    "eval_kills_per_ep": ev["kills_per_ep"],
                    "eval_deaths_per_ep": ev["deaths_per_ep"],
                    "eval_win_rate": ev["win_rate"],
                    "eval_duel_1v1_win_rate": ev["duel_1v1_win_rate"],
                    "eval_team_damage_per_ep": ev["team_damage_per_ep"],
                    "eval_teamkills_per_ep": ev["teamkills_per_ep"],
                    "eval_fire_p_teammate_only": ev["fire_p_teammate_only"],
                    "eval_fire_p_vis": ev["fire_p_vis"],
                    "eval_fire_p_novis": ev["fire_p_novis"],
                    "eval_hm_loc_err_patches": ev["hm_loc_err_patches"],
                    "eval_damage_se": ev["damage_se"],
                    "eval_mean_steps": ev["mean_steps"],
                }
                promoted = self._maybe_promote_bot_difficulty(eval_stats)

            gpu_mem_mb = (
                float(torch.cuda.max_memory_allocated(self.device)) / (1024.0 * 1024.0)
                if self.device.type == "cuda"
                else 0.0
            )
            record: dict[str, Any] = {
                "timestamp": time.time(),
                "update": self.update_idx,
                "global_env_steps": self.global_env_steps,
                "update_sec": upd_sec,
                "gpu_max_mem_mb": gpu_mem_mb,
                "bot_difficulty": int(self.current_bot_difficulty),
                "curriculum_promoted": 1.0 if promoted else 0.0,
                **roll_stats,
                **upd_stats,
                **eval_stats,
            }
            clean_rec = {
                k: (None if isinstance(v, float) and math.isnan(v) else v)
                for k, v in record.items()
            }
            with open(self.metrics_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(clean_rec) + "\n")

            history.append(clean_rec)
            logger.info(
                "update=%d steps=%d workers=%d bot=%d agg_hz=%.1f eps=%d ep_dmg=%.1f ep_k=%.2f kl_ref=%.4f pg=%.4f vf=%.4f aux=%.3f hm=%.3f hm_pk=%.3f sil=%.3f(%d) wu=%d upd=%.2fs vram=%.0fMB",
                self.update_idx,
                self.global_env_steps,
                self.num_envs,
                self.current_bot_difficulty,
                roll_stats.get("aggregate_step_hz", 0.0),
                int(roll_stats.get("episodes_completed", 0.0)),
                0.0
                if math.isnan(roll_stats.get("mean_ep_damage", float("nan")))
                else roll_stats["mean_ep_damage"],
                0.0
                if math.isnan(roll_stats.get("mean_ep_kills", float("nan")))
                else roll_stats["mean_ep_kills"],
                upd_stats.get("kl_to_stage2b", 0.0),
                upd_stats.get("pg_loss", 0.0),
                upd_stats.get("vf_loss", 0.0),
                upd_stats.get("aux_loss", 0.0),
                upd_stats.get("aux_hm_loss", 0.0),
                upd_stats.get("aux_hm_peak", 0.0),
                upd_stats.get("sil_loss", 0.0),
                int(upd_stats.get("sil_episodes", 0.0)),
                int(upd_stats.get("critic_warmup", 0.0)),
                upd_sec,
                gpu_mem_mb,
            )

            if eval_stats:
                fv = float(eval_stats.get("eval_fire_p_vis", float("nan")))
                fn = float(eval_stats.get("eval_fire_p_novis", float("nan")))
                hm_err = float(eval_stats.get("eval_hm_loc_err_patches", float("nan")))
                win1v1 = float(eval_stats.get("eval_duel_1v1_win_rate", float("nan")))
                logger.info(
                    "[EVAL u=%d] bot=%d eps=%d dmg=%.1f k=%.2f d=%.2f win=%.2f win1v1=%.2f"
                    " fv=%.3f fn=%.4f hm_err=%.2f rew=%.3f steps=%.1f"
                    " team_dmg=%.1f tk=%.2f fire_p_tm=%.2f",
                    self.update_idx,
                    eval_bot_diff,
                    int(ev["num_episodes"]),
                    eval_stats["eval_damage_per_ep"],
                    eval_stats["eval_kills_per_ep"],
                    eval_stats["eval_deaths_per_ep"],
                    0.0
                    if math.isnan(eval_stats["eval_win_rate"])
                    else eval_stats["eval_win_rate"],
                    0.0 if math.isnan(win1v1) else win1v1,
                    0.0 if math.isnan(fv) else fv,
                    0.0 if math.isnan(fn) else fn,
                    0.0 if math.isnan(hm_err) else hm_err,
                    eval_stats["eval_mean_reward"],
                    eval_stats["eval_mean_steps"],
                    eval_stats["eval_team_damage_per_ep"],
                    eval_stats["eval_teamkills_per_ep"],
                    eval_stats["eval_fire_p_teammate_only"],
                )
                fire_thr = self.cfg.eval_fire_threshold
                if fire_thr is not None and not math.isnan(fv) and fv < float(fire_thr):
                    logger.warning(
                        "[EVAL u=%d] eval_fire_p_vis (%.3f) < eval_fire_threshold (%.3f): threshold may suppress firing!",
                        self.update_idx,
                        fv,
                        float(fire_thr),
                    )

            if self.cfg.eval_every_updates > 0 and self.env.cfg.use_combat_scenarios:
                if eval_stats:
                    score = float(eval_stats["eval_mean_reward"])
                    if score > self.best_mean_reward:
                        self.best_mean_reward = score
                        self.save_checkpoint("best")
            else:
                score = roll_stats.get("mean_ep_reward", float("nan"))
                if score is None or (isinstance(score, float) and math.isnan(score)):
                    score = roll_stats.get("sum_rollout_reward", -float("inf"))
                if float(score) > self.best_mean_reward:
                    self.best_mean_reward = float(score)
                    self.save_checkpoint("best")

            if self.update_idx % max(1, self.cfg.save_every_updates) == 0:
                self.save_checkpoint("latest")
                self.save_checkpoint(f"update_{self.update_idx:04d}")
                self._prune_checkpoints()

        self.save_checkpoint("latest")
        return history
