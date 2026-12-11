"""Phase A Live Privileged-Teacher DAgger trainer for CS2 visual policies.

Collects rollouts on 1..N parallel live CS2 workers using student/teacher beta mixing,
supervises the visual-only `VisualActionPolicy` (zero privileged inputs at inference)
with a visible-enemy-only speed-capped aim/fire/movement teacher and dense 18x32
server-projected auxiliary grounding heads.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import time
import zipfile
import zlib
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cs2rl.live.live_env import LiveCS2Env, episode_win_score
from cs2rl.live.ppo import decode_eval_action, jpeg_round_trip, sample_factorized_action
from cs2rl.live.protocol import (
    GT_EGO_FIELDS,
    GT_MAX_OTHERS,
    GT_PLAYER_FIELDS,
    LivePlayerState,
    LiveServerSnapshot,
    LiveVisibilityTargets,
    player_ground_truth,
    project_visible_enemies,
    select_ego_player,
)
from cs2rl.live.scenarios import FAST_EVAL_SCENARIO_NAMES, CombatScenario, resolve_scenarios
from cs2rl.live.vec_live_env import VectorizedLiveCS2Env
from cs2rl.models.action_space import (
    BUTTON_NAMES,
    ActionSpace,
    hl_gauss_aim_cross_entropy,
)
from cs2rl.models.policy import (
    VisualActionPolicy,
    build_policy_from_config,
)

logger = logging.getLogger(__name__)

_FWD_BTN_INDEX = BUTTON_NAMES.index("forward")
_BACK_BTN_INDEX = BUTTON_NAMES.index("back")
_LEFT_BTN_INDEX = BUTTON_NAMES.index("left")
_RIGHT_BTN_INDEX = BUTTON_NAMES.index("right")
_DUCK_BTN_INDEX = BUTTON_NAMES.index("duck")
_FIRE_BTN_INDEX = BUTTON_NAMES.index("fire")


@dataclass(frozen=True)
class LiveDAggerConfig:
    """Hyperparameters for Phase A live privileged-teacher DAgger + aux grounding."""

    policy_checkpoint: str | None = "runs/stage2b_awr/best.pt"
    output_dir: str = "runs/live_dagger"
    resume_checkpoint: str | None = None

    total_updates: int = 100
    rollout_steps: int = 1024
    context_len: int = 16
    chunk_len: int = 16
    dagger_epochs: int = 4
    minibatch_chunks: int = 8

    lr: float = 1.0e-4
    backbone_lr_scale: float = 0.1
    min_lr_ratio: float = 0.1
    warmup_updates: int = 5
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0

    # R1 visual-only student architecture & regularization controls.
    freeze_backbone: bool = True
    backbone_unfreeze_blocks: int = 0
    cache_backbone_tokens: bool = True
    compile_backbone: bool = False
    use_spatial_aim_readout: bool = True
    spatial_aim_local_radius: int = 0
    use_crosshair_fovea: bool = False
    use_prev_action_norm: bool = True
    prev_action_scale: float = 0.5
    prev_action_dropout: float = 0.35
    disable_prev_action: bool = False
    use_aux_heads: bool = True

    # DAgger mixing schedule: beta = max(beta_min, beta_start * beta_decay**update_idx).
    beta_start: float = 0.7
    beta_min: float = 0.1
    beta_decay: float = 0.96
    beta_segment_steps: int = 1
    temperature: float = 1.0
    combat_action_mask: bool = True

    # Privileged visible-enemy teacher parameters.
    teacher_aim_kp: float = 0.85
    teacher_max_pitch_deg: float = 6.0
    teacher_max_yaw_deg: float = 12.0
    teacher_fire_max_deg: float = 2.5
    teacher_fire_require_box: bool = False
    teacher_crouch_fire: bool = True
    teacher_crouch_max_dist: float = 1200.0
    teacher_engage_min_dist: float = 450.0
    teacher_strafe_period_steps: int = 8
    teacher_pre_brake_deg: float = 0.0
    teacher_max_fire_speed: float = 0.0
    teacher_counter_strafe_min_dist: float = 300.0
    teacher_use_peek_waypoints: bool = False
    teacher_allow_occluded_oracle: bool = False
    # Burst-fire & pitch recoil compensation (disabled when burst_on_steps <= 0).
    teacher_burst_on_steps: int = 0
    teacher_burst_off_steps: int = 0
    teacher_recoil_pitch_per_step: float = 0.0
    # v2 human-shaped turn rules (ported from cs2rl.sim.scripted_teacher version=2).
    teacher_v2_turn_rules: bool = False
    teacher_v2_fov_half_yaw: float = 53.13
    teacher_v2_fov_half_pitch: float = 36.87
    teacher_v2_walk_deadband_deg: float = 4.0
    teacher_v2_walk_full_deg: float = 25.0
    teacher_v2_walk_turn_cap: float = 45.0
    teacher_v2_walk_pitch_cap: float = 15.0
    teacher_v2_walk_obstructed_speed: float = 100.0
    teacher_v2_flick_yaw_step: float = 45.0
    teacher_v2_flick_pitch_step: float = 30.0
    teacher_v2_fire_max_speed: float = 30.0
    teacher_v2_fire_max_turn_deg: float = 8.0
    teacher_v2_fire_within_deg: float = 1.5

    # DAgger replay aggregation (persists labeled chunks to disk across updates and versions).
    replay_max_chunks: int = 0
    replay_mix_ratio: float = 0.5
    replay_novis_keep_prob: float = 0.25
    replay_persist: bool = True
    replay_persist_dir: str | None = None
    replay_load_dirs: tuple[str, ...] = ()
    replay_vis_balance_prob: float = 0.5

    # Action & auxiliary supervision weights.
    aim_novis_weight: float = 0.1
    aim_hl_gauss_sigma_bins: float = 0.0
    btn_novis_move_weight: float = 1.0
    vis_sample_weight: float = 2.0
    fire_pos_weight: float | None = 6.0
    teammate_fire_neg_weight: float = 1.0
    weapon_noop_weight: float = 0.25
    action_loss_weight: float = 1.0
    aux_heatmap_weight: float = 1.0
    aux_heatmap_pos_weight: float = 12.0
    aux_enemy_los_weight: float = 0.5
    aux_crosshair_enemy_weight: float = 0.5

    precision: str = "bf16"
    # JPEG round trip of every collected frame (student input and stored chunk), for bases trained on
    # compressed video; None keeps raw frames.
    obs_jpeg_quality: int | None = None
    save_every_updates: int = 5
    keep_last_checkpoints: int = 5
    keep_milestone_every: int = 25
    eval_every_updates: int = 10
    eval_repeats: int = 2
    eval_seed: int = 12345
    select_best_by_in_run_eval: bool = False
    seed: int = 42

    def __post_init__(self) -> None:
        if not (0.0 <= float(self.beta_start) <= 1.0):
            raise ValueError(f"beta_start must be in [0, 1], got {self.beta_start}")
        if not (0.0 <= float(self.beta_min) <= 1.0):
            raise ValueError(f"beta_min must be in [0, 1], got {self.beta_min}")
        if not (0.0 <= float(self.beta_decay) <= 1.0):
            raise ValueError(f"beta_decay must be in [0, 1], got {self.beta_decay}")
        if float(self.aim_novis_weight) < 0.0:
            raise ValueError(f"aim_novis_weight must be >= 0, got {self.aim_novis_weight}")
        if float(self.vis_sample_weight) < 0.0:
            raise ValueError(f"vis_sample_weight must be >= 0, got {self.vis_sample_weight}")


# Named scripted-teacher variants. `eval_ab` arms, the overfit gate and DAgger training all build
# their teacher from `LiveDAggerConfig` defaults plus one of these, so the teacher that is measured
# is the teacher that labels. Keys are `LiveDAggerConfig` fields.
TEACHER_PRESETS: dict[str, dict[str, Any]] = {
    # Live scripted teacher v1 (the `teacher` arm).
    "v1": {"teacher_use_peek_waypoints": False, "teacher_v2_turn_rules": False},
    # Sim scripted v2 turn and view rules ported to the live teacher (`teacher:v2`).
    "v2": {"teacher_use_peek_waypoints": True, "teacher_v2_turn_rules": True},
    # v2 rules, firing once horizontal speed is under 73 u/s (34% of rifle top speed, below which
    # the game adds no movement inaccuracy), as in sim scripted v4 (`teacher:v2:fire73`).
    "v2-fire73": {
        "teacher_use_peek_waypoints": True,
        "teacher_v2_turn_rules": True,
        "teacher_v2_fire_max_speed": 73.0,
    },
    # v2-fire73 that fires only when already on target: pre-turn error <= 1.5 deg instead of <= 8,
    # so a shot never rides on the same step's correcting turn (`teacher:v2:fire73:ontarget`).
    "v2-fire73-ontarget": {
        "teacher_use_peek_waypoints": True,
        "teacher_v2_turn_rules": True,
        "teacher_v2_fire_max_speed": 73.0,
        "teacher_v2_fire_max_turn_deg": 1.5,
    },
}


def teacher_config_overrides(section: Mapping[str, Any], preset: str) -> dict[str, Any]:
    """Return `section` with every `teacher_*` key replaced by defaults plus `TEACHER_PRESETS[preset]`."""
    if preset not in TEACHER_PRESETS:
        raise ValueError(f"Unknown teacher preset {preset!r}; choose from {sorted(TEACHER_PRESETS)}")
    out = {k: v for k, v in section.items() if not str(k).startswith("teacher_")}
    out.update(TEACHER_PRESETS[preset])
    return out


def _materialize_policy_config(
    policy: VisualActionPolicy,
    base_cfg: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize effective `VisualActionPolicyConfig` so Phase B `load_stage2_actor` matches."""
    saved_cfg = copy.deepcopy(dict(base_cfg)) if base_cfg else {}
    model_dict = asdict(policy.cfg)
    action_space_dict = model_dict.pop("action_space")
    saved_cfg["model"] = model_dict
    saved_cfg["action_space"] = action_space_dict
    return saved_cfg


def load_policy_for_dagger(
    checkpoint_path: str | Path | None = None,
    *,
    device: torch.device | str = "cpu",
    cfg: LiveDAggerConfig | None = None,
    freeze_backbone: bool | None = None,
    model_overrides: Mapping[str, Any] | None = None,
) -> tuple[VisualActionPolicy, dict[str, Any]]:
    """Load `VisualActionPolicy` for DAgger with R1 overrides and `strict=False` support."""
    effective_overrides: dict[str, Any] = {"pretrained": False}
    if cfg is not None:
        effective_overrides.update(
            {
                "freeze_backbone": bool(cfg.freeze_backbone if freeze_backbone is None else freeze_backbone),
                "use_spatial_aim_readout": bool(cfg.use_spatial_aim_readout),
                "spatial_aim_local_radius": int(cfg.spatial_aim_local_radius),
                "use_crosshair_fovea": bool(cfg.use_crosshair_fovea),
                "use_prev_action_norm": bool(cfg.use_prev_action_norm),
                "prev_action_scale": float(cfg.prev_action_scale),
                "prev_action_dropout": float(cfg.prev_action_dropout),
                "disable_prev_action": bool(cfg.disable_prev_action),
                "use_aux_heads": bool(cfg.use_aux_heads),
            }
        )
    elif freeze_backbone is not None:
        effective_overrides["freeze_backbone"] = bool(freeze_backbone)

    if model_overrides:
        effective_overrides.update(dict(model_overrides))
        effective_overrides["pretrained"] = False

    if checkpoint_path is None or str(checkpoint_path).strip() == "":
        policy, _ = build_policy_from_config(
            {"model": dict(effective_overrides)},
            model_overrides=effective_overrides,
        )
        policy.to(torch.device(device))
        return policy, _materialize_policy_config(policy)

    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Policy checkpoint not found: {ckpt_path}")

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_cfg = dict(payload.get("config") or {}) if isinstance(payload, Mapping) else {}
    cfg_copy = copy.deepcopy(raw_cfg) if raw_cfg else {"model": {}}
    policy, _ = build_policy_from_config(cfg_copy, model_overrides=effective_overrides)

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
        logger.warning("Missing keys loading DAgger policy %s: %s", ckpt_path, missing[:5])
    if unexpected:
        logger.warning("Unexpected keys loading DAgger policy %s: %s", ckpt_path, unexpected[:5])

    policy.to(torch.device(device))
    return policy, _materialize_policy_config(policy, raw_cfg)


def _wrap_angle_180(deg: float) -> float:
    return ((float(deg) + 180.0) % 360.0) - 180.0


def _snap_to_centers(x: float, centers: np.ndarray, *, toward_zero: bool) -> float:
    """Snap `x` to an action-space bin center (nearest, or nearest not beyond `x`)."""
    mags = centers[centers >= 0.0]
    mag = min(abs(float(x)), float(mags[-1]))
    hi = int(np.clip(np.searchsorted(mags, mag, side="right"), 1, len(mags) - 1))
    lo = hi - 1
    take_hi = (
        (float(mags[hi]) <= mag)
        if toward_zero
        else (float(mags[hi]) - mag < mag - float(mags[lo]))
    )
    val = float(mags[hi]) if take_hi else float(mags[lo])
    return math.copysign(val, float(x)) if x != 0.0 else 0.0


_DUST2_NAV_UNSET = object()
_DUST2_NAV_CACHE: Any = _DUST2_NAV_UNSET


def _get_dust2_nav() -> Any | None:
    """Return cached Dust2 walk-graph Navigator when available, else None."""
    global _DUST2_NAV_CACHE
    if _DUST2_NAV_CACHE is not _DUST2_NAV_UNSET:
        return _DUST2_NAV_CACHE
    try:
        from cs2rl.sim.nav import get_navigator

        _DUST2_NAV_CACHE = get_navigator()
    except Exception:
        _DUST2_NAV_CACHE = None
    return _DUST2_NAV_CACHE


def _nav_route_3d(
    ego: LivePlayerState,
    goal: tuple[float, float, float],
    *,
    lookahead: int = 3,
    look_nodes: int = 48,
) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
    """Return `(walk_pt, look_pt)` 3D feet positions using `Navigator.route()` when available.

    `look_pt` is the farthest path node in unbroken sight (the next corner), never `goal` itself.
    """
    nav = _get_dust2_nav()
    if nav is None:
        return None
    start = (float(ego.pos_x), float(ego.pos_y), float(ego.pos_z))
    if hasattr(nav, "route"):
        res = nav.route(start, goal, lookahead=lookahead, look_nodes=look_nodes)
        if res is None:
            return None
        wp_move, wp_look = res
        return (
            (float(wp_move[0]), float(wp_move[1]), float(wp_move[2])),
            (float(wp_look[0]), float(wp_look[1]), float(wp_look[2])),
        )
    wp_move = nav.waypoint(start, goal, lookahead=lookahead)
    if wp_move is None:
        return None
    wp_look = nav.waypoint(start, goal, lookahead=8)
    if (
        wp_look is None
        or math.hypot(wp_look[0] - start[0], wp_look[1] - start[1]) < 32.0
    ):
        wp_look = wp_move
    return (
        (float(wp_move[0]), float(wp_move[1]), float(wp_move[2])),
        (float(wp_look[0]), float(wp_look[1]), float(wp_look[2])),
    )


def _nav_route_to_goal(
    ego: LivePlayerState,
    goal: tuple[float, float, float],
    *,
    move_lookahead: int = 3,
    aim_lookahead: int = 8,
) -> tuple[float, float, float, float] | None:
    """Route along the Dust2 walk-graph toward `goal` and pre-aim the next corner along the path.

    Returns `(move_x, move_y, look_x, look_y)` or `None` if off-graph / unreachable.
    Never looks straight through walls at `goal` when intermediate path corners exist.
    """
    nav = _get_dust2_nav()
    if nav is None:
        return None
    start = (float(ego.pos_x), float(ego.pos_y), float(ego.pos_z))
    wp_move = nav.waypoint(start, goal, lookahead=move_lookahead)
    if wp_move is None:
        return None
    wp_look = nav.waypoint(start, goal, lookahead=aim_lookahead)
    if (
        wp_look is None
        or math.hypot(wp_look[0] - start[0], wp_look[1] - start[1]) < 32.0
    ):
        wp_look = wp_move
    return (float(wp_move[0]), float(wp_move[1]), float(wp_look[0]), float(wp_look[1]))


def _select_dust2_ego_peek_target(
    ego: LivePlayerState,
) -> tuple[float, float, float, float] | None:
    """Return `(move_x, move_y, look_x, look_y)` using ONLY ego position/team (zero occluded oracle).

    Uses the collision-mesh walk-graph (`cs2rl.sim.nav`) for full-round legal routing when
    available, with validated angle-slicing waypoints and angle holds.
    """
    ex, ey, ez = float(ego.pos_x), float(ego.pos_y), float(ego.pos_z)
    is_ct = int(ego.team_num) == 3

    # --- A Site Hold (elevated z > 40): hold angle cleanly without wide-swinging ---
    if 850.0 <= ex <= 1550.0 and 2350.0 <= ey <= 3050.0 and ez > 40.0:
        if is_ct:
            if ex > 1220.0:
                return (ex, ey, 1320.0, 1800.0)
            return (ex, ey, 550.0, 2150.0)
        return (ex, ey, 1240.0, 2240.0)

    # --- Validated CT Spawn -> A Site Retake angle-slicing ---
    if 200.0 < ex < 1420.0 and ey > 1950.0:
        if ex < 1000.0 and ez < -20.0:
            return (1040.0, 2135.0, 1323.0, 2152.0)
        if ex < 1260.0:
            return (1240.0, 2240.0, 1150.0, 2650.0)
        return (1180.0, 2550.0, 1150.0, 2800.0)

    # --- Validated CT Mid -> B Doors Retake angle-slicing ---
    if -1300.0 <= ex < -700.0 and ey > 2050.0:
        if ex > -1170.0:
            return (-1170.0, 2310.0, -1560.0, 2120.0)
        return (-1300.0, 2295.0, -1634.0, 2600.0)

    # --- B Site / Upper B Tunnels (route via walk-graph when available) ---
    if ex < -1300.0:
        if is_ct:
            if ex >= -1500.0 and ey >= 2150.0:
                return (-1380.0, 2340.0, -1680.0, 2650.0)
            if 2120.0 < ey <= 2360.0 and math.hypot(ex - (-1559.0), ey - 2054.0) > 120.0:
                return (-1559.0, 2054.0, -1760.0, 1820.0)
            nav_res = _nav_route_to_goal(ego, (-1896.0, 1375.0, 44.0))
            if nav_res is not None:
                return nav_res
            if ey > 2360.0 and ex < -1500.0:
                return (-1460.0, 2320.0, -1559.0, 2054.0)
            if ey > 2120.0:
                return (-1559.0, 2054.0, -1760.0, 1820.0)
            if ey >= 1840.0:
                return (-1760.0, 1820.0, -1880.0, 1480.0)
            return (-1860.0, 1520.0, -1896.0, 1375.0)
        nav_res = _nav_route_to_goal(ego, (-1634.0, 2600.0, 12.0))
        if nav_res is not None:
            return nav_res
        if ey < 1780.0:
            return (-1760.0, 1820.0, -1559.0, 2054.0)
        if ey <= 2150.0:
            return (-1559.0, 2054.0, -1634.0, 2600.0)
        return (-1580.0, 2280.0, -1634.0, 2600.0)

    # --- A Short / Catwalk (elevated z > 0) ---
    if 250.0 < ex < 750.0 and 1550.0 < ey < 2300.0 and ez > 0.0:
        dest = (325.0, 1630.0, 22.0) if is_ct else (460.0, 2100.0, 102.0)
        nav_res = _nav_route_to_goal(ego, dest)
        if nav_res is not None:
            return nav_res
        if is_ct:
            return (430.0, 1980.0, 325.0, 1630.0)
        return (360.0, 1780.0, 460.0, 2100.0)

    # --- CT Mid Doors / Lower Mid / Top Mid ---
    if -700.0 <= ex < -100.0 and 1800.0 <= ey <= 2350.0:
        nav_res = _nav_route_to_goal(ego, (-450.0, 950.0, -28.0))
        return nav_res if nav_res is not None else (-380.0, 1850.0, -450.0, 1200.0)
    if -650.0 < ex < -120.0 and 850.0 < ey < 1800.0:
        dest = (-430.0, 1980.0, -118.0) if not is_ct else (-450.0, 950.0, -28.0)
        nav_res = _nav_route_to_goal(ego, dest)
        return nav_res if nav_res is not None else (-395.0, 1180.0, -250.0, 1450.0)
    if -650.0 <= ex <= -120.0 and -200.0 <= ey <= 850.0:
        nav_res = _nav_route_to_goal(ego, (-360.0, 1320.0, -116.0))
        return nav_res if nav_res is not None else (-450.0, 820.0, -430.0, 1850.0)

    # --- Outside B Tunnels / T-Side West ---
    if -1700.0 < ex < -650.0 and -200.0 <= ey < 1100.0:
        nav_res = _nav_route_to_goal(ego, (-1896.0, 1375.0, 44.0))
        return nav_res if nav_res is not None else (-1760.0, 1380.0, -1760.0, 1820.0)

    # --- Lower A Long / Upper A Long ---
    if ey < 900.0 and ex > 300.0:
        nav_res = _nav_route_to_goal(ego, (1420.0, 1280.0, -4.0))
        if nav_res is not None:
            return nav_res
        if ex < 900.0 and ey < 520.0:
            return (1120.0, 560.0, 1320.0, 920.0)
        return (1320.0, 920.0, 1450.0, 1600.0)
    if ey > 1050.0 and ex > 1250.0:
        nav_res = _nav_route_to_goal(ego, (1120.0, 560.0, 14.0))
        return nav_res if nav_res is not None else (1320.0, 920.0, 1250.0, 750.0)

    # --- T Spawn (ey < -200) ---
    if ey < -200.0:
        dest = (-450.0, 950.0, -28.0) if ex > -300.0 else (-1896.0, 1375.0, 44.0)
        nav_res = _nav_route_to_goal(ego, dest)
        if nav_res is not None:
            return nav_res
        if ex > -300.0:
            return (-450.0, 150.0, -450.0, 1200.0)
        return (-1100.0, 350.0, -1650.0, 950.0)

    return None


def _select_dust2_peek_target(
    ego: LivePlayerState,
    opp: LivePlayerState,
) -> tuple[float, float, float, float]:
    """Return `(move_x, move_y, look_x, look_y)` routing legally along the Dust2 walk-graph.

    Uses `cs2rl.sim.nav.get_navigator()` when available: walks toward `waypoint(..., lookahead=3)`
    and pre-aims the next corner along the path (`lookahead=8`), never straight at an occluded
    enemy through geometry. If off-graph or no walking path exists, holds position at `(ex, ey)`.
    """
    ex, ey = float(ego.pos_x), float(ego.pos_y)
    ox, oy, oz = float(opp.pos_x), float(opp.pos_y), float(opp.pos_z)

    nav = _get_dust2_nav()
    if nav is not None:
        nav_res = _nav_route_to_goal(ego, (ox, oy, oz))
        if nav_res is not None:
            mx, my, lx, ly = nav_res
            # If move target collapsed onto the occluded enemy itself (same cell, still no LOS),
            # hold current position instead of walking straight into the wall/occluder.
            if math.hypot(mx - ox, my - oy) < 32.0:
                return (ex, ey, lx, ly)
            return (mx, my, lx, ly)
        # Off-graph or unreachable: hold current position and angle; never walk straight at opp.
        return (ex, ey, ox, oy)

    # Fallback when Rust nav crate is unavailable: use legal ego-only waypoints or hold angle.
    ego_wp = _select_dust2_ego_peek_target(ego)
    if ego_wp is not None:
        return ego_wp
    return (ex, ey, ox, oy)


def _compute_teacher_v2_action(
    snap: LiveServerSnapshot | None,
    vis: LiveVisibilityTargets,
    ego: LivePlayerState | None,
    action_space: ActionSpace,
    cfg: LiveDAggerConfig,
    *,
    step_idx: int = 0,
    burst_counter: int | None = None,
) -> dict[str, Any]:
    """Compute human-shaped v2 scripted teacher action (ported from `cs2rl.sim.scripted_teacher` v2).

    - FOV gate: an enemy is in sight only within `±teacher_v2_fov_half_yaw` and `±teacher_v2_fov_half_pitch`.
    - Fighting: error-scaled turn (`teacher_aim_kp * err`) capped at `teacher_v2_flick_yaw_step` /
      `teacher_v2_flick_pitch_step`, snapped to exact action-space bin centers; hold fire while moving
      faster than `teacher_v2_fire_max_speed` or on steps with a turn larger than
      `teacher_v2_fire_max_turn_deg`, or when post-turn residual exceeds `teacher_v2_fire_within_deg`.
    - Walking: view rests on `Navigator.route()`'s next-corner look point (never the unseen enemy),
      pitch clamped to `±teacher_v2_walk_pitch_cap`, deadband `teacher_v2_walk_deadband_deg` -> ramp
      to `teacher_v2_walk_full_deg` -> cap `teacher_v2_walk_turn_cap` snapped toward zero; feet use
      nearest of 8 WASD directions (or adjacent 45 deg direction when obstructed).
    """
    center_pitch_bin = action_space.config.pitch_bins // 2
    center_yaw_bin = action_space.config.yaw_bins // 2
    n_btn = action_space.config.num_buttons
    yaw_centers = np.asarray(action_space.yaw_centers, dtype=np.float64)
    pitch_centers = np.asarray(action_space.pitch_centers, dtype=np.float64)

    buttons = np.zeros((n_btn,), dtype=np.float32)
    dp = 0.0
    dy = 0.0
    next_burst_counter = 0

    err_yaw = float(vis.target_delta_yaw)
    err_pitch = float(vis.target_delta_pitch)
    in_fov = (
        abs(err_yaw) <= float(cfg.teacher_v2_fov_half_yaw)
        and abs(err_pitch) <= float(cfg.teacher_v2_fov_half_pitch)
    )
    enemy_in_view = bool(vis.enemy_los) and in_fov

    if enemy_in_view:
        kp = float(cfg.teacher_aim_kp)
        raw_dy = float(
            np.clip(
                err_yaw * kp,
                -float(cfg.teacher_v2_flick_yaw_step),
                float(cfg.teacher_v2_flick_yaw_step),
            )
        )
        raw_dp = float(
            np.clip(
                err_pitch * kp,
                -float(cfg.teacher_v2_flick_pitch_step),
                float(cfg.teacher_v2_flick_pitch_step),
            )
        )
        dy = _snap_to_centers(raw_dy, yaw_centers, toward_zero=False)
        dp = _snap_to_centers(raw_dp, pitch_centers, toward_zero=False)

        residual_err = math.hypot(err_yaw - dy, err_pitch - dp)
        ang_err = math.hypot(err_yaw, err_pitch)
        if cfg.teacher_fire_require_box:
            on_target = bool(
                vis.crosshair_on_enemy
                and residual_err <= float(cfg.teacher_v2_fire_within_deg)
            )
        else:
            on_target = bool(residual_err <= float(cfg.teacher_v2_fire_within_deg))

        reloading = bool(ego is not None and ego.is_reloading)
        horiz_speed = (
            math.hypot(float(ego.vel_x), float(ego.vel_y)) if ego is not None else 0.0
        )
        max_fire_speed = float(cfg.teacher_v2_fire_max_speed)
        need_brake = ego is not None and max_fire_speed > 0.0 and horiz_speed > max_fire_speed

        teammate_blocking = False
        if on_target and snap is not None and ego is not None:
            tm_vis = project_visible_enemies(
                snap,
                ego_player=ego,
                teammates=True,
                require_spotted=False,
            )
            if tm_vis.crosshair_on_enemy and float(tm_vis.nearest_visible_dist) < float(
                vis.nearest_visible_dist
            ):
                teammate_blocking = True

        fire_now = (
            on_target
            and (not reloading)
            and (not need_brake)
            and (not teammate_blocking)
            and (ang_err <= float(cfg.teacher_v2_fire_max_turn_deg))
        )
        burst_on = int(cfg.teacher_burst_on_steps)
        burst_off = int(cfg.teacher_burst_off_steps)
        if fire_now and burst_on > 0 and burst_off > 0:
            cycle = burst_on + burst_off
            phase = (
                int(burst_counter) % cycle
                if burst_counter is not None
                else int(step_idx) % cycle
            )
            next_burst_counter = phase + 1
            if phase >= burst_on:
                fire_now = False
            elif phase > 0 and float(cfg.teacher_recoil_pitch_per_step) != 0.0:
                dp = _snap_to_centers(
                    float(
                        np.clip(
                            dp + float(cfg.teacher_recoil_pitch_per_step) * float(phase),
                            -float(cfg.teacher_v2_flick_pitch_step),
                            float(cfg.teacher_v2_flick_pitch_step),
                        )
                    ),
                    pitch_centers,
                    toward_zero=False,
                )
        elif fire_now:
            next_burst_counter = (int(burst_counter) + 1) if burst_counter is not None else 1

        pitch_bin = int(action_space.quantize_pitch(np.array([dp], dtype=np.float32))[0])
        yaw_bin = int(action_space.quantize_yaw(np.array([dy], dtype=np.float32))[0])
        buttons[_FIRE_BTN_INDEX] = 1.0 if fire_now else 0.0

        if need_brake and ego is not None:
            yaw_rad = math.radians(float(ego.yaw))
            v_fwd = float(ego.vel_x) * math.cos(yaw_rad) + float(ego.vel_y) * math.sin(yaw_rad)
            v_right = float(ego.vel_x) * math.sin(yaw_rad) - float(ego.vel_y) * math.cos(yaw_rad)
            brake_thresh = 0.35 * max_fire_speed
            if v_fwd > brake_thresh:
                buttons[_BACK_BTN_INDEX] = 1.0
            elif v_fwd < -brake_thresh:
                buttons[_FWD_BTN_INDEX] = 1.0
            if v_right > brake_thresh:
                buttons[_LEFT_BTN_INDEX] = 1.0
            elif v_right < -brake_thresh:
                buttons[_RIGHT_BTN_INDEX] = 1.0
        elif teammate_blocking:
            if err_yaw < 0.0:
                buttons[_RIGHT_BTN_INDEX] = 1.0
            else:
                buttons[_LEFT_BTN_INDEX] = 1.0
    else:
        # No enemy in view: never fire, never look straight at an occluded enemy.
        pitch_bin = int(center_pitch_bin)
        yaw_bin = int(center_yaw_bin)
        buttons[_FIRE_BTN_INDEX] = 0.0

        if (
            snap is not None
            and ego is not None
            and ego.player_alive
            and int(ego.team_num) in (2, 3)
        ):
            ex, ey, ez = float(ego.pos_x), float(ego.pos_y), float(ego.pos_z)
            walk_pt: tuple[float, float, float] | None = None
            look_pt: tuple[float, float, float] | None = None

            if cfg.teacher_allow_occluded_oracle:
                nearest_opp: LivePlayerState | None = None
                best_score = float("inf")
                for p in snap.players:
                    if (
                        not p.player_alive
                        or int(p.team_num) not in (2, 3)
                        or int(p.team_num) == int(ego.team_num)
                    ):
                        continue
                    d_xy = math.hypot(float(p.pos_x) - ex, float(p.pos_y) - ey)
                    dz = abs(float(p.pos_z) - ez)
                    score = d_xy + 4.0 * max(0.0, dz - 72.0)
                    if score < best_score:
                        best_score = score
                        nearest_opp = p
                if nearest_opp is not None:
                    ox, oy, oz = (
                        float(nearest_opp.pos_x),
                        float(nearest_opp.pos_y),
                        float(nearest_opp.pos_z),
                    )
                    route = _nav_route_3d(ego, (ox, oy, oz))
                    if route is not None:
                        wp_m, wp_l = route
                        if math.hypot(wp_m[0] - ox, wp_m[1] - oy) < 32.0:
                            walk_pt = (ex, ey, ez)
                        else:
                            walk_pt = wp_m
                        look_pt = wp_l
            elif cfg.teacher_use_peek_waypoints:
                ego_wp = _select_dust2_ego_peek_target(ego)
                if ego_wp is not None:
                    mx, my, lx, ly = ego_wp
                    walk_pt = (mx, my, ez)
                    look_pt = (lx, ly, ez)

            if walk_pt is not None and look_pt is not None:
                wx = walk_pt[0] - ex
                wy = walk_pt[1] - ey
                moving = math.hypot(wx, wy) > 8.0
                walk_err = _wrap_angle_180(math.degrees(math.atan2(wy, wx)) - float(ego.yaw))

                vx = look_pt[0] - ex
                vy = look_pt[1] - ey
                vz = look_pt[2] - ez
                flat = math.hypot(vx, vy)
                far = flat > 48.0
                look_yaw = _wrap_angle_180(math.degrees(math.atan2(vy, vx)) - float(ego.yaw))
                look_pitch_raw = -math.degrees(
                    math.atan2(vz + 18.0 * float(ego.duck_amount), max(flat, 1.0))
                )
                pitch_cap = float(cfg.teacher_v2_walk_pitch_cap)
                look_pitch = float(np.clip(look_pitch_raw, -pitch_cap, pitch_cap)) - float(
                    ego.pitch
                )

                deadband = float(cfg.teacher_v2_walk_deadband_deg)
                full_deg = max(deadband + 1e-3, float(cfg.teacher_v2_walk_full_deg))
                turn_cap = float(cfg.teacher_v2_walk_turn_cap)

                def _rest(err: float, centers: np.ndarray) -> float:
                    if not far:
                        return 0.0
                    share = float(
                        np.clip((abs(err) - deadband) / (full_deg - deadband), 0.0, 1.0)
                    )
                    turn = float(np.clip(share * err, -turn_cap, turn_cap))
                    return _snap_to_centers(turn, centers, toward_zero=True)

                dy = _rest(look_yaw, yaw_centers)
                dp = _rest(look_pitch, pitch_centers)
                yaw_bin = int(action_space.quantize_yaw(np.array([dy], dtype=np.float32))[0])
                pitch_bin = int(action_space.quantize_pitch(np.array([dp], dtype=np.float32))[0])

                if moving:
                    rel = (walk_err - dy) / 45.0
                    near = round(rel)
                    other = (near + 1.0) if rel >= near else (near - 1.0)
                    horiz_speed = math.hypot(float(ego.vel_x), float(ego.vel_y))
                    held = horiz_speed < float(cfg.teacher_v2_walk_obstructed_speed)
                    key = math.radians(45.0 * (other if held else near))
                    if math.cos(key) > 0.38:
                        buttons[_FWD_BTN_INDEX] = 1.0
                    if math.cos(key) < -0.38:
                        buttons[_BACK_BTN_INDEX] = 1.0
                    if math.sin(key) > 0.38:
                        buttons[_LEFT_BTN_INDEX] = 1.0
                    if math.sin(key) < -0.38:
                        buttons[_RIGHT_BTN_INDEX] = 1.0

    return {
        "pitch_bin": pitch_bin,
        "yaw_bin": yaw_bin,
        "delta_pitch": dp,
        "delta_yaw": dy,
        "buttons": buttons,
        "weapon_class": 0,
        "next_burst_counter": next_burst_counter,
    }


def compute_privileged_teacher_action(
    snap: LiveServerSnapshot | None,
    vis: LiveVisibilityTargets | None,
    action_space: ActionSpace,
    cfg: LiveDAggerConfig,
    *,
    ego_slot: int | None = None,
    ego_name: str | None = None,
    step_idx: int = 0,
    burst_counter: int | None = None,
) -> dict[str, Any]:
    """Compute a visible-enemy-only, speed-capped privileged teacher action for frame `t`."""
    center_pitch_bin = action_space.config.pitch_bins // 2
    center_yaw_bin = action_space.config.yaw_bins // 2
    n_btn = action_space.config.num_buttons

    def _neutral() -> dict[str, Any]:
        return {
            "pitch_bin": int(center_pitch_bin),
            "yaw_bin": int(center_yaw_bin),
            "delta_pitch": 0.0,
            "delta_yaw": 0.0,
            "buttons": np.zeros((n_btn,), dtype=np.float32),
            "weapon_class": 0,
            "next_burst_counter": 0,
        }

    ego: LivePlayerState | None = None
    if snap is not None:
        ego = select_ego_player(
            snap,
            ego_name=ego_name,
            ego_slot=ego_slot if (ego_slot is not None and ego_slot >= 0) else None,
        )

    if vis is None or (ego is not None and not ego.player_alive):
        return _neutral()

    if cfg.teacher_v2_turn_rules:
        return _compute_teacher_v2_action(
            snap,
            vis,
            ego,
            action_space,
            cfg,
            step_idx=step_idx,
            burst_counter=burst_counter,
        )

    buttons = np.zeros((n_btn,), dtype=np.float32)
    dp = 0.0
    dy = 0.0
    next_burst_counter = 0

    if vis.enemy_los:
        kp = float(cfg.teacher_aim_kp)
        dp = float(
            np.clip(
                float(vis.target_delta_pitch) * kp,
                -float(cfg.teacher_max_pitch_deg),
                float(cfg.teacher_max_pitch_deg),
            )
        )
        dy = float(
            np.clip(
                float(vis.target_delta_yaw) * kp,
                -float(cfg.teacher_max_yaw_deg),
                float(cfg.teacher_max_yaw_deg),
            )
        )

        ang_err = math.hypot(float(vis.target_delta_pitch), float(vis.target_delta_yaw))
        if cfg.teacher_fire_require_box:
            on_target = bool(vis.crosshair_on_enemy)
        else:
            on_target = bool(
                vis.crosshair_on_enemy or ang_err <= float(cfg.teacher_fire_max_deg)
            )
        reloading = bool(ego is not None and ego.is_reloading)

        max_fire_speed = float(cfg.teacher_max_fire_speed)
        horiz_speed = (
            math.hypot(float(ego.vel_x), float(ego.vel_y)) if ego is not None else 0.0
        )
        need_counter_strafe = (
            ego is not None
            and max_fire_speed > 0.0
            and float(vis.nearest_visible_dist) >= float(cfg.teacher_counter_strafe_min_dist)
            and horiz_speed > max_fire_speed
            and (on_target or ang_err <= 2.0 * float(cfg.teacher_fire_max_deg))
        )

        teammate_blocking = False
        if on_target and snap is not None and ego is not None:
            tm_vis = project_visible_enemies(
                snap,
                ego_player=ego,
                teammates=True,
                require_spotted=False,
            )
            if tm_vis.crosshair_on_enemy and float(tm_vis.nearest_visible_dist) < float(
                vis.nearest_visible_dist
            ):
                teammate_blocking = True

        fire_now = (
            on_target
            and (not reloading)
            and (not need_counter_strafe)
            and (not teammate_blocking)
        )
        burst_on = int(cfg.teacher_burst_on_steps)
        burst_off = int(cfg.teacher_burst_off_steps)
        if fire_now and burst_on > 0 and burst_off > 0:
            cycle = burst_on + burst_off
            phase = (
                int(burst_counter) % cycle
                if burst_counter is not None
                else int(step_idx) % cycle
            )
            next_burst_counter = phase + 1
            if phase >= burst_on:
                fire_now = False
            elif phase > 0 and float(cfg.teacher_recoil_pitch_per_step) != 0.0:
                dp = float(
                    np.clip(
                        dp + float(cfg.teacher_recoil_pitch_per_step) * float(phase),
                        -float(cfg.teacher_max_pitch_deg),
                        float(cfg.teacher_max_pitch_deg),
                    )
                )
        elif fire_now:
            next_burst_counter = (int(burst_counter) + 1) if burst_counter is not None else 1

        pitch_bin = int(action_space.quantize_pitch(np.array([dp], dtype=np.float32))[0])
        yaw_bin = int(action_space.quantize_yaw(np.array([dy], dtype=np.float32))[0])
        buttons[_FIRE_BTN_INDEX] = 1.0 if fire_now else 0.0

        if need_counter_strafe and ego is not None:
            yaw_rad = math.radians(float(ego.yaw))
            v_fwd = float(ego.vel_x) * math.cos(yaw_rad) + float(ego.vel_y) * math.sin(yaw_rad)
            v_right = float(ego.vel_x) * math.sin(yaw_rad) - float(ego.vel_y) * math.cos(yaw_rad)
            brake_thresh = 0.35 * max_fire_speed
            if v_fwd > brake_thresh:
                buttons[_BACK_BTN_INDEX] = 1.0
            elif v_fwd < -brake_thresh:
                buttons[_FWD_BTN_INDEX] = 1.0
            if v_right > brake_thresh:
                buttons[_LEFT_BTN_INDEX] = 1.0
            elif v_right < -brake_thresh:
                buttons[_RIGHT_BTN_INDEX] = 1.0
        elif teammate_blocking:
            # Deterministic visual clearance: step toward the side the enemy is offset to, never step_idx-clocked.
            if float(vis.target_delta_yaw) < 0.0:
                buttons[_RIGHT_BTN_INDEX] = 1.0
            else:
                buttons[_LEFT_BTN_INDEX] = 1.0
        elif on_target or (
            float(cfg.teacher_pre_brake_deg) > 0.0
            and ang_err <= float(cfg.teacher_pre_brake_deg)
        ):
            if (
                cfg.teacher_crouch_fire
                and float(vis.nearest_visible_dist) <= float(cfg.teacher_crouch_max_dist)
            ):
                buttons[_DUCK_BTN_INDEX] = 1.0
        elif float(vis.nearest_visible_dist) > float(cfg.teacher_engage_min_dist):
            buttons[_FWD_BTN_INDEX] = 1.0
        else:
            # Pixel-inferable micro-adjustment: hold steady when near target instead of step_idx-clocked strafing.
            if float(vis.target_delta_yaw) > 4.0:
                buttons[_LEFT_BTN_INDEX] = 1.0
            elif float(vis.target_delta_yaw) < -4.0:
                buttons[_RIGHT_BTN_INDEX] = 1.0
    else:
        # Occluded enemies are strictly ignored for firing.
        pitch_bin = int(center_pitch_bin)
        yaw_bin = int(center_yaw_bin)
        buttons[_FIRE_BTN_INDEX] = 0.0

        if (
            snap is not None
            and ego is not None
            and ego.player_alive
            and int(ego.team_num) in (2, 3)
        ):
            nearest_opp: LivePlayerState | None = None
            best_score = float("inf")
            if cfg.teacher_allow_occluded_oracle:
                for p in snap.players:
                    if (
                        not p.player_alive
                        or int(p.team_num) not in (2, 3)
                        or int(p.team_num) == int(ego.team_num)
                    ):
                        continue
                    d_xy = math.hypot(
                        float(p.pos_x) - float(ego.pos_x), float(p.pos_y) - float(ego.pos_y)
                    )
                    score = d_xy
                    if cfg.teacher_use_peek_waypoints:
                        dz = abs(float(p.pos_z) - float(ego.pos_z))
                        score = d_xy + 4.0 * max(0.0, dz - 72.0)
                    if score < best_score:
                        best_score = score
                        nearest_opp = p

            move_look: tuple[float, float, float, float] | None = None
            if nearest_opp is not None:
                if cfg.teacher_use_peek_waypoints:
                    move_look = _select_dust2_peek_target(ego, nearest_opp)
                else:
                    # Without peek waypoints, hold current angle toward threat; never walk through walls.
                    move_look = (
                        float(ego.pos_x),
                        float(ego.pos_y),
                        float(nearest_opp.pos_x),
                        float(nearest_opp.pos_y),
                    )
            elif cfg.teacher_use_peek_waypoints:
                move_look = _select_dust2_ego_peek_target(ego)

            if move_look is not None:
                move_x, move_y, look_x, look_y = move_look
                dx_w = move_x - float(ego.pos_x)
                dy_w = move_y - float(ego.pos_y)
                move_dist = math.hypot(dx_w, dy_w)
                if move_dist > 1e-3:
                    yaw_rad = math.radians(float(ego.yaw))
                    fwd_comp = dx_w * math.cos(yaw_rad) + dy_w * math.sin(yaw_rad)
                    right_comp = dx_w * math.sin(yaw_rad) - dy_w * math.cos(yaw_rad)
                    thresh = 0.35 * move_dist
                    if fwd_comp > thresh:
                        buttons[_FWD_BTN_INDEX] = 1.0
                    elif fwd_comp < -thresh:
                        buttons[_BACK_BTN_INDEX] = 1.0
                    if right_comp > thresh:
                        buttons[_RIGHT_BTN_INDEX] = 1.0
                    elif right_comp < -thresh:
                        buttons[_LEFT_BTN_INDEX] = 1.0

                if cfg.teacher_use_peek_waypoints:
                    look_dx = look_x - float(ego.pos_x)
                    look_dy = look_y - float(ego.pos_y)
                    if math.hypot(look_dx, look_dy) > 16.0:
                        tgt_yaw = math.degrees(math.atan2(look_dy, look_dx))
                        yaw_err = _wrap_angle_180(tgt_yaw - float(ego.yaw))
                        turn_kp = 0.5 * float(cfg.teacher_aim_kp)
                        dy = float(
                            np.clip(
                                yaw_err * turn_kp,
                                -float(cfg.teacher_max_yaw_deg),
                                float(cfg.teacher_max_yaw_deg),
                            )
                        )
                        yaw_bin = int(
                            action_space.quantize_yaw(np.array([dy], dtype=np.float32))[0]
                        )
                        if nearest_opp is not None:
                            dz_opp = float(nearest_opp.pos_z) - float(ego.pos_z)
                            d_opp_xy = max(
                                math.hypot(
                                    float(nearest_opp.pos_x) - float(ego.pos_x),
                                    float(nearest_opp.pos_y) - float(ego.pos_y),
                                ),
                                120.0,
                            )
                            tgt_pitch = (
                                math.degrees(math.atan2(-dz_opp, d_opp_xy))
                                if abs(dz_opp) > 48.0
                                else 0.0
                            )
                        elif look_x > 1050.0 and look_y > 2350.0 and float(ego.pos_z) < 40.0:
                            # Pre-aim elevated A Site head height (z ~ 102) from CT Ramp.
                            dz_site = 102.0 - float(ego.pos_z)
                            d_site_xy = max(math.hypot(look_dx, look_dy), 120.0)
                            tgt_pitch = math.degrees(math.atan2(-dz_site, d_site_xy))
                        else:
                            tgt_pitch = 0.0
                        pitch_err = tgt_pitch - float(ego.pitch)
                        if abs(pitch_err) > 0.5:
                            dp = float(
                                np.clip(
                                    pitch_err * turn_kp,
                                    -float(cfg.teacher_max_pitch_deg),
                                    float(cfg.teacher_max_pitch_deg),
                                )
                            )
                            pitch_bin = int(
                                action_space.quantize_pitch(np.array([dp], dtype=np.float32))[0]
                            )

    return {
        "pitch_bin": pitch_bin,
        "yaw_bin": yaw_bin,
        "delta_pitch": dp,
        "delta_yaw": dy,
        "buttons": buttons,
        "weapon_class": 0,
        "next_burst_counter": next_burst_counter,
    }


def compute_dagger_diagnostics(
    outputs: Mapping[str, torch.Tensor],
    action_space: ActionSpace,
    *,
    valid_mask: torch.Tensor,
    aux_valid_mask: torch.Tensor,
    enemy_los: torch.Tensor,
    target_dx_norm: torch.Tensor,
    target_dy_norm: torch.Tensor,
    target_dir_min_offset: float = 0.02,
) -> dict[str, float]:
    """Compute live DAgger aim, fire, heatmap, and target-direction diagnostics."""
    with torch.no_grad():
        device = outputs["yaw_logits"].device
        pitch_centers = torch.as_tensor(
            action_space.pitch_centers, dtype=torch.float32, device=device
        )
        yaw_centers = torch.as_tensor(
            action_space.yaw_centers, dtype=torch.float32, device=device
        )
        yaw_center_bin = action_space.config.yaw_bins // 2

        p_probs = F.softmax(outputs["pitch_logits"].float(), dim=-1)
        y_probs = F.softmax(outputs["yaw_logits"].float(), dim=-1)
        e_dp = (p_probs * pitch_centers).sum(dim=-1)
        e_dy = (y_probs * yaw_centers).sum(dim=-1)

        v = valid_mask.bool()
        v_aux = v & aux_valid_mask.bool()
        los_bool = enemy_los > 0.5
        vis_m = v_aux & los_bool
        novis_m = v_aux & (~los_bool)

        p_yaw_zero = float(y_probs[..., yaw_center_bin][v].mean().item()) if v.any() else float("nan")
        abs_e_yaw = float(e_dy.abs()[v].mean().item()) if v.any() else float("nan")

        fire_probs = torch.sigmoid(outputs["button_logits"][..., _FIRE_BTN_INDEX].float())
        fire_p_vis = float(fire_probs[vis_m].mean().item()) if vis_m.any() else float("nan")
        fire_p_novis = float(fire_probs[novis_m].mean().item()) if novis_m.any() else float("nan")

        if "aux_enemy_heatmap_logits" in outputs and v.any():
            hm_peak = float(
                torch.sigmoid(outputs["aux_enemy_heatmap_logits"].float())
                .amax(dim=(-2, -1))[v]
                .mean()
                .item()
            )
        else:
            hm_peak = float("nan")

        offset_mag = torch.hypot(target_dx_norm.float(), target_dy_norm.float())
        tdir_m = vis_m & (offset_mag >= float(target_dir_min_offset))
        if tdir_m.any():
            dot = -e_dy[tdir_m] * target_dx_norm[tdir_m].float() + e_dp[tdir_m] * target_dy_norm[tdir_m].float()
            target_dir_acc = float((dot > 0.0).float().mean().item())
        else:
            target_dir_acc = float("nan")

    return {
        "p_yaw_zero": p_yaw_zero,
        "abs_e_yaw": abs_e_yaw,
        "fire_p_vis": fire_p_vis,
        "fire_p_novis": fire_p_novis,
        "hm_peak": hm_peak,
        "target_dir_acc": target_dir_acc,
    }


class DAggerRolloutBuffer:
    """Contiguous single-worker DAgger rollout buffer storing teacher and aux targets."""

    def __init__(
        self,
        capacity: int,
        *,
        img_height: int = 252,
        img_width: int = 448,
        num_buttons: int = 12,
        cache_mode: str = "rgb",
        num_backbone_tokens: int = 576,
        backbone_dim: int = 384,
        grid_h: int = 18,
        grid_w: int = 32,
    ) -> None:
        if cache_mode not in ("rgb", "backbone_tokens"):
            raise ValueError(
                f"DAggerRolloutBuffer cache_mode must be 'rgb' or 'backbone_tokens', got {cache_mode!r}"
            )
        self.capacity = max(16, int(capacity))
        self.img_height = int(img_height)
        self.img_width = int(img_width)
        self.num_buttons = int(num_buttons)
        self.cache_mode = cache_mode
        self.num_backbone_tokens = int(num_backbone_tokens)
        self.backbone_dim = int(backbone_dim)
        self.grid_h = int(grid_h)
        self.grid_w = int(grid_w)
        self._allocate(self.capacity)
        self.size = 0
        self._prefix: dict[str, np.ndarray] = {}
        self.prefix_len = 0

    @property
    def _visual_field(self) -> str:
        return "backbone_tokens" if self.cache_mode == "backbone_tokens" else "rgb"

    def context_slice(self, name: str, lo: int, hi: int) -> np.ndarray:
        """Return `name[lo:hi]` where negative `lo` reaches into the carried prefix."""
        arr = getattr(self, name)
        if lo >= 0:
            return arr[lo:hi]
        pre = self._prefix[name]
        pre_part = pre[self.prefix_len + lo :]
        if hi <= 0:
            return pre_part[: hi - lo]
        return np.concatenate([pre_part, arr[0:hi]], axis=0)

    def _allocate(self, cap: int) -> None:
        if self.cache_mode == "backbone_tokens":
            self.rgb = np.zeros((0, 0, 0, 3), dtype=np.uint8)
            self.backbone_tokens = np.zeros(
                (cap, self.num_backbone_tokens, self.backbone_dim), dtype=np.float16
            )
        else:
            self.rgb = np.zeros((cap, self.img_height, self.img_width, 3), dtype=np.uint8)
            self.backbone_tokens = np.zeros((0, 0, 0), dtype=np.float16)

        self.target_pitch_bin = np.zeros((cap,), dtype=np.int64)
        self.target_yaw_bin = np.zeros((cap,), dtype=np.int64)
        self.target_delta_pitch = np.zeros((cap,), dtype=np.float32)
        self.target_delta_yaw = np.zeros((cap,), dtype=np.float32)
        self.target_buttons = np.zeros((cap, self.num_buttons), dtype=np.float32)
        self.target_weapon_class = np.zeros((cap,), dtype=np.int64)

        self.prev_valid = np.zeros((cap,), dtype=bool)
        self.prev_pitch_bin = np.zeros((cap,), dtype=np.int64)
        self.prev_yaw_bin = np.zeros((cap,), dtype=np.int64)
        self.prev_buttons = np.zeros((cap, self.num_buttons), dtype=np.float32)
        self.prev_weapon_class = np.zeros((cap,), dtype=np.int64)

        self.aux_valid = np.zeros((cap,), dtype=bool)
        self.aux_heatmap = np.zeros((cap, self.grid_h, self.grid_w), dtype=np.float32)
        self.aux_enemy_los = np.zeros((cap,), dtype=np.float32)
        self.aux_teammate_vis = np.zeros((cap,), dtype=np.float32)
        self.aux_crosshair_enemy = np.zeros((cap,), dtype=np.float32)
        self.target_dx_norm = np.zeros((cap,), dtype=np.float32)
        self.target_dy_norm = np.zeros((cap,), dtype=np.float32)
        # Per-player ground truth from the same pre-step snapshot as the labels (perception
        # training and accuracy reports; never a policy input). See `player_ground_truth`.
        self.gt_players = np.zeros((cap, GT_MAX_OTHERS, len(GT_PLAYER_FIELDS)), dtype=np.float32)
        self.gt_ego = np.zeros((cap, len(GT_EGO_FIELDS)), dtype=np.float32)

        self.done = np.zeros((cap,), dtype=bool)
        self.episode_start = np.zeros((cap,), dtype=bool)
        self.used_teacher = np.zeros((cap,), dtype=bool)

    def _grow(self) -> None:
        new_cap = self.capacity * 2
        old_size = self.size
        vis_field = "backbone_tokens" if self.cache_mode == "backbone_tokens" else "rgb"
        fields = (
            vis_field,
            "target_pitch_bin",
            "target_yaw_bin",
            "target_delta_pitch",
            "target_delta_yaw",
            "target_buttons",
            "target_weapon_class",
            "prev_valid",
            "prev_pitch_bin",
            "prev_yaw_bin",
            "prev_buttons",
            "prev_weapon_class",
            "aux_valid",
            "aux_heatmap",
            "aux_enemy_los",
            "aux_teammate_vis",
            "aux_crosshair_enemy",
            "target_dx_norm",
            "target_dy_norm",
            "gt_players",
            "gt_ego",
            "done",
            "episode_start",
            "used_teacher",
        )
        old_arrays = {name: getattr(self, name) for name in fields}
        self.capacity = new_cap
        self._allocate(new_cap)
        for name in fields:
            getattr(self, name)[:old_size] = old_arrays[name][:old_size]

    def reset(self, *, carry_prefix: int = 0) -> None:
        keep = 0
        if carry_prefix > 0 and self.size > 0 and not self.done[self.size - 1]:
            starts = np.flatnonzero(self.episode_start[: self.size])
            ep_lo = int(starts[-1]) if starts.size else -self.prefix_len
            keep = min(int(carry_prefix), self.size - ep_lo)
        if keep > 0:
            ctx_fields = (
                self._visual_field,
                "prev_valid",
                "prev_pitch_bin",
                "prev_yaw_bin",
                "prev_buttons",
                "prev_weapon_class",
            )
            self._prefix = {
                name: self.context_slice(name, self.size - keep, self.size).copy()
                for name in ctx_fields
            }
        else:
            self._prefix = {}
        self.prefix_len = keep
        self.size = 0

    def add(
        self,
        *,
        obs: Mapping[str, Any],
        teacher_action: Mapping[str, Any],
        prev_action: Mapping[str, Any] | None,
        vis_targets: LiveVisibilityTargets | None,
        done: bool,
        episode_start: bool,
        used_teacher: bool,
        teammate_vis: bool = False,
        backbone_tokens: np.ndarray | None = None,
        ground_truth: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> None:
        if self.size >= self.capacity:
            self._grow()
        i = self.size
        if self.cache_mode == "backbone_tokens":
            if backbone_tokens is None:
                raise ValueError("backbone_tokens is required when cache_mode='backbone_tokens'")
            self.backbone_tokens[i] = backbone_tokens
        else:
            self.rgb[i] = obs["rgb"]

        self.target_pitch_bin[i] = int(teacher_action["pitch_bin"])
        self.target_yaw_bin[i] = int(teacher_action["yaw_bin"])
        self.target_delta_pitch[i] = float(teacher_action.get("delta_pitch", 0.0))
        self.target_delta_yaw[i] = float(teacher_action.get("delta_yaw", 0.0))
        self.target_buttons[i] = np.asarray(teacher_action["buttons"], dtype=np.float32)
        self.target_weapon_class[i] = int(teacher_action["weapon_class"])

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

        if vis_targets is not None:
            self.aux_valid[i] = True
            self.aux_heatmap[i] = np.asarray(vis_targets.heatmap, dtype=np.float32)
            self.aux_enemy_los[i] = 1.0 if vis_targets.enemy_los else 0.0
            self.aux_crosshair_enemy[i] = 1.0 if vis_targets.crosshair_on_enemy else 0.0
            self.target_dx_norm[i] = float(vis_targets.target_dx_norm)
            self.target_dy_norm[i] = float(vis_targets.target_dy_norm)
        else:
            self.aux_valid[i] = False
            self.aux_heatmap[i] = 0.0
            self.aux_enemy_los[i] = 0.0
            self.aux_crosshair_enemy[i] = 0.0
            self.target_dx_norm[i] = 0.0
            self.target_dy_norm[i] = 0.0

        self.aux_teammate_vis[i] = 1.0 if teammate_vis else 0.0
        if ground_truth is not None:
            self.gt_players[i], self.gt_ego[i] = ground_truth
        else:
            self.gt_players[i] = 0.0
            self.gt_ego[i] = 0.0
        self.done[i] = bool(done)
        self.episode_start[i] = bool(episode_start)
        self.used_teacher[i] = bool(used_teacher)
        self.size += 1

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
        """Return `(ctx_start, target_start, end)` with up to `context_len - 1` in-episode context frames."""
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


class DiskChunkStore:
    """Persistent disk-backed DAgger chunk store for real dataset aggregation across versions.

    Saves every labeled chunk as a compressed `.npz` file (tagged `_vis` or `_novis`) and indexes
    existing chunks from `persist_dir` plus any `extra_load_dirs` so training aggregates across
    runs instead of evicting via a small in-memory FIFO.
    """

    def __init__(
        self,
        persist_dir: Path,
        extra_load_dirs: Sequence[str | Path] = (),
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.vis_paths: list[Path] = []
        self.novis_paths: list[Path] = []
        # Chunks that failed to load (e.g. a write truncated by a full disk); dropped from the index.
        self.unreadable: list[Path] = []
        self._seq = 0
        seen: set[Path] = set()
        for d in (*[Path(p) for p in extra_load_dirs], self.persist_dir):
            if not d.is_dir():
                continue
            for fp in sorted(d.glob("chunk_*.npz")):
                rp = fp.resolve()
                if rp in seen:
                    continue
                seen.add(rp)
                if fp.stem.endswith("_vis"):
                    self.vis_paths.append(fp)
                else:
                    self.novis_paths.append(fp)
        self._seq = len(seen)

    def __len__(self) -> int:
        return len(self.vis_paths) + len(self.novis_paths)

    def add(self, chunk: Mapping[str, np.ndarray], *, has_vis: bool, update_idx: int = 0) -> Path:
        tag = "vis" if has_vis else "novis"
        fp = self.persist_dir / f"chunk_u{int(update_idx):04d}_{self._seq:06d}_{tag}.npz"
        self._seq += 1
        np.savez_compressed(fp, **{k: np.asarray(v) for k, v in chunk.items()})
        if has_vis:
            self.vis_paths.append(fp)
        else:
            self.novis_paths.append(fp)
        return fp

    def sample(
        self,
        n: int,
        rng: np.random.Generator,
        *,
        vis_balance_prob: float = 0.5,
    ) -> list[dict[str, np.ndarray]]:
        total = len(self)
        if n <= 0 or total == 0:
            return []
        n = min(int(n), total)
        n_vis_avail = len(self.vis_paths)
        n_novis_avail = len(self.novis_paths)
        target_vis = int(round(n * max(0.0, min(1.0, float(vis_balance_prob)))))
        n_vis = min(n_vis_avail, target_vis)
        n_novis = min(n_novis_avail, n - n_vis)
        if n_vis + n_novis < n:
            if n_vis < n_vis_avail:
                n_vis = min(n_vis_avail, n - n_novis)
            elif n_novis < n_novis_avail:
                n_novis = min(n_novis_avail, n - n_vis)
        chosen: list[Path] = []
        if n_vis > 0:
            for idx in rng.choice(n_vis_avail, size=n_vis, replace=False):
                chosen.append(self.vis_paths[int(idx)])
        if n_novis > 0:
            for idx in rng.choice(n_novis_avail, size=n_novis, replace=False):
                chosen.append(self.novis_paths[int(idx)])
        out: list[dict[str, np.ndarray]] = []
        for fp in chosen:
            try:
                with np.load(fp) as npz:
                    out.append({k: npz[k] for k in npz.files})
            except (OSError, ValueError, EOFError, zipfile.BadZipFile, zlib.error) as exc:
                self.unreadable.append(fp)
                for paths in (self.vis_paths, self.novis_paths):
                    if fp in paths:
                        paths.remove(fp)
                logger.warning(
                    "DiskChunkStore: skipping unreadable chunk %s (%s: %s); %d unreadable so far",
                    fp, type(exc).__name__, exc, len(self.unreadable),
                )
        return out


class LiveDAggerTrainer:
    """Live privileged-teacher DAgger trainer on 1..N parallel CS2 workers."""

    def __init__(
        self,
        env: LiveCS2Env | VectorizedLiveCS2Env,
        config: LiveDAggerConfig | None = None,
        *,
        policy: VisualActionPolicy | None = None,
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
        self.cfg = config or LiveDAggerConfig()
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        torch.manual_seed(self.cfg.seed)
        np.random.seed(self.cfg.seed)

        if policy is not None:
            self.policy = policy.to(self.device)
            if self.cfg.freeze_backbone and int(self.cfg.backbone_unfreeze_blocks) <= 0:
                object.__setattr__(self.policy.cfg, "freeze_backbone", True)
                for p in self.policy.backbone.parameters():
                    p.requires_grad_(False)
                self.policy.backbone.eval()
            self.policy_raw_cfg = _materialize_policy_config(self.policy)
        else:
            self.policy, self.policy_raw_cfg = load_policy_for_dagger(
                self.cfg.policy_checkpoint,
                device=self.device,
                cfg=self.cfg,
            )

        self._unfreeze_backbone_blocks = max(0, int(self.cfg.backbone_unfreeze_blocks))
        self._frozen_backbone_submodules: list[nn.Module] = []
        if self._unfreeze_backbone_blocks > 0:
            # Partial unfreeze: keep lower backbone frozen in eval(), train only top N blocks + norm.
            object.__setattr__(self.policy.cfg, "freeze_backbone", False)
            for p in self.policy.backbone.parameters():
                p.requires_grad_(False)
            blocks = getattr(self.policy.backbone, "blocks", None)
            if blocks is not None and len(blocks) > 0:
                n_total = len(blocks)
                n_unfreeze = min(self._unfreeze_backbone_blocks, n_total)
                for idx, blk in enumerate(blocks):
                    if idx >= n_total - n_unfreeze:
                        for p in blk.parameters():
                            p.requires_grad_(True)
                    else:
                        blk.eval()
                        self._frozen_backbone_submodules.append(blk)
                for sub_name in ("patch_embed", "pos_drop", "patch_drop", "norm_pre"):
                    sub = getattr(self.policy.backbone, sub_name, None)
                    if isinstance(sub, nn.Module):
                        sub.eval()
                        self._frozen_backbone_submodules.append(sub)
                norm_mod = getattr(self.policy.backbone, "norm", None)
                if isinstance(norm_mod, nn.Module):
                    for p in norm_mod.parameters():
                        p.requires_grad_(True)
            else:
                # Fallback for non-ViT / test backbones: unfreeze all backbone parameters.
                for p in self.policy.backbone.parameters():
                    p.requires_grad_(True)

        self.action_space = ActionSpace(self.policy.cfg.action_space)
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

        param_groups: list[dict[str, Any]] = []
        if backbone_params:
            param_groups.append(
                {
                    "params": backbone_params,
                    "lr": float(self.cfg.lr) * float(self.cfg.backbone_lr_scale),
                }
            )
        if head_params:
            param_groups.append({"params": head_params, "lr": float(self.cfg.lr)})

        self.opt = torch.optim.AdamW(
            param_groups,
            weight_decay=float(self.cfg.weight_decay),
        )
        total_u = max(1, int(self.cfg.total_updates))
        warmup_u = max(0, int(self.cfg.warmup_updates))
        min_ratio = float(self.cfg.min_lr_ratio)

        def _lr_lambda(step: int) -> float:
            if warmup_u > 0 and step < warmup_u:
                return float(step + 1) / float(warmup_u)
            if total_u <= warmup_u:
                return 1.0
            progress = min(1.0, max(0.0, float(step - warmup_u) / float(total_u - warmup_u)))
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_ratio + (1.0 - min_ratio) * cosine

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.opt, lr_lambda=_lr_lambda)

        # Never use "frame_features" because aux_heatmap_head requires spatial_map from tokens.
        # Partial or full backbone unfreezing requires raw RGB frames so backbone grads flow.
        if (
            self.cfg.freeze_backbone
            and self._unfreeze_backbone_blocks <= 0
            and self.cfg.cache_backbone_tokens
        ):
            self.cache_mode = "backbone_tokens"
        else:
            self.cache_mode = "rgb"

        img_h = int(self.policy.cfg.img_height or 252)
        img_w = int(self.policy.cfg.img_width or 448)
        grid_h = int(self.policy.cfg.spatial_pool_h)
        grid_w = int(self.policy.cfg.spatial_pool_w)
        n_tok = grid_h * grid_w
        b_dim = int(self.policy.backbone_dim)

        per_worker_cap = max(32, math.ceil(self.cfg.rollout_steps / self.num_envs) + 32)
        self.buffers: list[DAggerRolloutBuffer] = [
            DAggerRolloutBuffer(
                capacity=per_worker_cap,
                img_height=img_h,
                img_width=img_w,
                num_buttons=self.action_space.config.num_buttons,
                cache_mode=self.cache_mode,
                num_backbone_tokens=n_tok,
                backbone_dim=b_dim,
                grid_h=grid_h,
                grid_w=grid_w,
            )
            for _ in range(self.num_envs)
        ]
        self.buffer = self.buffers[0]
        self._replay_chunks: deque[dict[str, np.ndarray]] = deque(
            maxlen=max(1, int(self.cfg.replay_max_chunks))
            if int(self.cfg.replay_max_chunks) > 0
            else 1
        )
        self._disk_replay: DiskChunkStore | None = None
        if bool(self.cfg.replay_persist):
            pdir = (
                Path(self.cfg.replay_persist_dir)
                if self.cfg.replay_persist_dir
                else (Path(self.cfg.output_dir) / "replay_chunks")
            )
            self._disk_replay = DiskChunkStore(pdir, extra_load_dirs=self.cfg.replay_load_dirs)
        self._replay_enabled = (int(self.cfg.replay_max_chunks) > 0) or (
            self._disk_replay is not None
        )

        self._rgb_host_buf = torch.empty(
            (self.num_envs, img_h, img_w, 3),
            dtype=torch.uint8,
            pin_memory=(self.device.type == "cuda"),
        )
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
        if (
            self.device.type == "cuda"
            and self.cfg.compile_backbone
            and self.cfg.freeze_backbone
            and hasattr(torch, "compile")
        ):
            try:
                self._compiled_extract_tokens = torch.compile(
                    self.policy.extract_backbone_tokens,
                    mode="reduce-overhead",
                )
                logger.info("Compiled frozen vision backbone with torch.compile(reduce-overhead)")
                ac_dt = self._autocast_dtype()
                dummy_rgb = torch.zeros(
                    (self.num_envs, 3, img_h, img_w), dtype=torch.uint8, device=self.device
                )
                with torch.no_grad(), torch.autocast(
                    device_type=self.device.type, dtype=ac_dt, enabled=ac_dt is not None
                ):
                    for _ in range(2):
                        _ = self._compiled_extract_tokens(dummy_rgb)
            except Exception as exc:
                logger.warning("torch.compile unavailable for vision backbone (%s); using eager", exc)

        self.output_dir = Path(self.cfg.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.output_dir / "metrics.jsonl"
        try:
            with open(self.output_dir / "config.json", "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "dagger": asdict(self.cfg),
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
        self.best_metric = -float("inf")

        self._feat_windows: list[list[torch.Tensor]] = [[] for _ in range(self.num_envs)]
        self._prev_action_windows: list[list[dict[str, Any] | None]] = [
            [] for _ in range(self.num_envs)
        ]
        self._last_actions: list[dict[str, Any] | None] = [None] * self.num_envs
        self._worker_step_counts: list[int] = [0] * self.num_envs
        self._teacher_burst_counters: list[int] = [0] * self.num_envs
        self._beta_use_teacher: list[bool] = [False] * self.num_envs
        self._beta_steps_left: list[int] = [0] * self.num_envs
        self._initialized = False

        if self.cfg.resume_checkpoint:
            self.load_checkpoint(self.cfg.resume_checkpoint)

    def current_beta(self) -> float:
        return max(
            float(self.cfg.beta_min),
            float(self.cfg.beta_start) * (float(self.cfg.beta_decay) ** int(self.update_idx)),
        )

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
        self._worker_step_counts[worker_idx] = 0
        self._teacher_burst_counters[worker_idx] = 0
        self._beta_steps_left[worker_idx] = 0

    def _build_prev_action_batch_multi(
        self,
        worker_indices: Sequence[int],
        max_len: int,
    ) -> dict[str, torch.Tensor]:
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
    ) -> tuple[list[dict[str, Any]], np.ndarray | None]:
        """Run one batched visual-only student forward pass across active workers."""
        self.policy.eval()
        bsz = len(worker_indices)
        use_fixed_batch = self._compiled_extract_tokens is not None and bsz <= self.num_envs
        enc_bsz = self.num_envs if use_fixed_batch else bsz
        host_slice = self._rgb_host_buf[:enc_bsz]
        host_np = host_slice.numpy()
        for bi, obs in enumerate(obs_list):
            host_np[bi] = obs["rgb"]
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
            # Compiled fixed-batch backbone when available, for rollouts and eval alike.
            spatial_tokens = self._extract_backbone_tokens(rgb_t)[:bsz].clone()
            frame_feats, _ = self.policy.encode_from_backbone_tokens(spatial_tokens)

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
            )

        batch_idx = torch.arange(bsz, device=self.device)
        last_pos = torch.tensor([ln - 1 for ln in lengths], dtype=torch.long, device=self.device)
        last_out = {k: v[batch_idx, last_pos] for k, v in out.items()}
        if eval_mode:
            act_t = decode_eval_action(last_out)
        else:
            act_t, _ = sample_factorized_action(
                last_out,
                temperature=self.cfg.temperature,
                combat_action_mask=bool(self.cfg.combat_action_mask),
            )

        scalars_cpu = (
            torch.stack(
                [act_t["pitch_bin"], act_t["yaw_bin"], act_t["weapon_class"]], dim=-1
            )
            .cpu()
            .numpy()
        )
        b_np = act_t["buttons"].cpu().numpy().astype(np.float32)

        cached_np: np.ndarray | None = None
        if return_cache_mode == "backbone_tokens":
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
        return actions, cached_np

    def collect_rollout(self) -> dict[str, float]:
        """Collect `cfg.rollout_steps` transitions with beta mixing and pre-step teacher labels."""
        carry_prefix = max(0, int(self.cfg.context_len) - 1)
        for buf in self.buffers:
            buf.reset(carry_prefix=carry_prefix)

        if not self._initialized:
            self.vec_env.reset_all()
            for w in range(self.num_envs):
                self._reset_stream_context(w)
            self._initialized = True

        beta = self.current_beta()
        ep_rewards: list[float] = []
        ep_kills: list[int] = []
        ep_deaths: list[int] = []
        ep_damage: list[float] = []
        ep_wins: list[float] = []
        ep_lengths: list[int] = []
        teacher_used_count = 0
        vis_enemy_count = 0
        crosshair_on_count = 0
        collected = 0
        t_rollout0 = time.perf_counter()

        while collected < self.cfg.rollout_steps:
            ready = self.vec_env.ready_indices()
            if not ready:
                continue

            obs_batch: list[dict[str, Any]] = []
            ep_starts: list[bool] = []
            vis_batch: list[LiveVisibilityTargets | None] = []
            tm_vis_batch: list[bool] = []
            gt_batch: list[tuple[np.ndarray, np.ndarray] | None] = []
            teacher_actions: list[dict[str, Any]] = []

            for w in ready:
                is_start = self.vec_env.is_episode_start(w)
                if is_start:
                    self._reset_stream_context(w)

                obs_w = self.vec_env.current_obs(w)
                if self.cfg.obs_jpeg_quality is not None:
                    obs_w = {**obs_w, "rgb": jpeg_round_trip(obs_w["rgb"], self.cfg.obs_jpeg_quality)}
                obs_batch.append(obs_w)
                ep_starts.append(is_start)

                env_w = self.vec_env.envs[w]
                # Read pre-step snapshot and visibility targets BEFORE step_active() because
                # VectorizedLiveCS2Env._drain_pending_resets() discards reset() info and
                # step_active() returns post-step t+1 info.
                snap_t = getattr(env_w, "_last_snapshot", None)
                vis_t = getattr(env_w, "_last_vis_targets", None)
                ego_slot_w = getattr(env_w, "_ego_slot", -1)
                if vis_t is None and snap_t is not None:
                    vis_t = project_visible_enemies(
                        snap_t,
                        ego_slot=ego_slot_w if ego_slot_w >= 0 else None,
                    )
                vis_batch.append(vis_t)
                gt_batch.append(
                    player_ground_truth(snap_t, ego_slot_w) if (snap_t is not None and ego_slot_w >= 0) else None
                )
                tm_in_view = False
                if snap_t is not None and float(self.cfg.teammate_fire_neg_weight) > 1.0:
                    tm_t = project_visible_enemies(
                        snap_t,
                        ego_slot=ego_slot_w if ego_slot_w >= 0 else None,
                        teammates=True,
                        require_spotted=False,
                    )
                    tm_in_view = bool(tm_t.enemy_los)
                tm_vis_batch.append(tm_in_view)
                t_act = compute_privileged_teacher_action(
                    snap_t,
                    vis_t,
                    self.action_space,
                    self.cfg,
                    ego_slot=ego_slot_w if ego_slot_w >= 0 else None,
                    ego_name=env_w.cfg.ego_name,
                    step_idx=self._worker_step_counts[w],
                    burst_counter=self._teacher_burst_counters[w],
                )
                teacher_actions.append(t_act)

            student_actions, cached_np = self._act_batched(
                ready,
                obs_batch,
                return_cache_mode=self.cache_mode if self.cache_mode != "rgb" else None,
            )

            exec_actions: list[dict[str, Any]] = []
            use_teacher_flags: list[bool] = []
            seg_len = max(1, int(self.cfg.beta_segment_steps))
            burst_on = max(0, int(self.cfg.teacher_burst_on_steps))
            burst_off = max(0, int(self.cfg.teacher_burst_off_steps))
            burst_cycle = burst_on + burst_off
            for bi, w in enumerate(ready):
                if self._beta_steps_left[w] <= 0:
                    self._beta_use_teacher[w] = bool(np.random.random() < beta)
                    self._beta_steps_left[w] = seg_len
                use_t = self._beta_use_teacher[w]
                self._beta_steps_left[w] -= 1
                use_teacher_flags.append(use_t)
                act_exec = teacher_actions[bi] if use_t else student_actions[bi]
                exec_actions.append(act_exec)

                # Drive burst phase from shots actually executed (pixel-inferable), not the teacher's unexecuted counter.
                exec_btns = act_exec.get("buttons")
                actually_fired = bool(
                    exec_btns is not None and float(exec_btns[_FIRE_BTN_INDEX]) >= 0.5
                )
                cur_bc = int(self._teacher_burst_counters[w])
                if burst_on > 0 and burst_off > 0:
                    if actually_fired:
                        self._teacher_burst_counters[w] = (cur_bc + 1) % burst_cycle
                    elif cur_bc >= burst_on:
                        self._teacher_burst_counters[w] = (cur_bc + 1) % burst_cycle
                    else:
                        self._teacher_burst_counters[w] = 0
                else:
                    self._teacher_burst_counters[w] = (cur_bc + 1) if actually_fired else 0

            step_results = self.vec_env.step_active(ready, exec_actions)
            for bi, (w, _next_obs, _reward, terminated, truncated, info) in enumerate(step_results):
                done = bool(terminated or truncated)
                vis_t = vis_batch[bi]
                self.buffers[w].add(
                    obs=obs_batch[bi],
                    teacher_action=teacher_actions[bi],
                    prev_action=self._last_actions[w],
                    vis_targets=vis_t,
                    done=done,
                    episode_start=ep_starts[bi],
                    used_teacher=use_teacher_flags[bi],
                    teammate_vis=tm_vis_batch[bi],
                    ground_truth=gt_batch[bi],
                    backbone_tokens=(
                        cached_np[bi]
                        if (cached_np is not None and self.cache_mode == "backbone_tokens")
                        else None
                    ),
                )
                collected += 1
                self.global_env_steps += 1
                if use_teacher_flags[bi]:
                    teacher_used_count += 1
                if vis_t is not None:
                    if vis_t.enemy_los:
                        vis_enemy_count += 1
                    if vis_t.crosshair_on_enemy:
                        crosshair_on_count += 1

                if done:
                    ep_rewards.append(float(info.get("episode_reward", 0.0)))
                    ep_kills.append(int(info.get("episode_kills", 0)))
                    ep_deaths.append(int(info.get("episode_deaths", 0)))
                    ep_damage.append(float(info.get("episode_damage", 0.0)))
                    ep_lengths.append(int(info.get("episode_step", 0)))
                    win = episode_win_score(
                        info.get("ego_won_round"), int(info.get("episode_deaths", 0))
                    )
                    if win is not None:
                        ep_wins.append(win)
                    self._reset_stream_context(w)
                else:
                    self._last_actions[w] = exec_actions[bi]
                    self._worker_step_counts[w] += 1

        rollout_sec = max(1e-6, time.perf_counter() - t_rollout0)
        denom = max(1, collected)
        return {
            "rollout_sec": rollout_sec,
            "collected_steps": float(collected),
            "beta": float(beta),
            "teacher_action_frac": float(teacher_used_count) / float(denom),
            "vis_enemy_frac": float(vis_enemy_count) / float(denom),
            "crosshair_on_frac": float(crosshair_on_count) / float(denom),
            "aggregate_step_hz": float(collected) / rollout_sec,
            "episodes_completed": float(len(ep_rewards)),
            "mean_ep_reward": float(np.mean(ep_rewards)) if ep_rewards else float("nan"),
            "mean_ep_kills": float(np.mean(ep_kills)) if ep_kills else float("nan"),
            "mean_ep_deaths": float(np.mean(ep_deaths)) if ep_deaths else float("nan"),
            "mean_ep_damage": float(np.mean(ep_damage)) if ep_damage else float("nan"),
            "mean_ep_steps": float(np.mean(ep_lengths)) if ep_lengths else float("nan"),
            "round_win_rate": float(np.mean(ep_wins)) if ep_wins else float("nan"),
        }

    def _forward_policy_from_batch(
        self,
        *,
        tok_b: torch.Tensor | None,
        rgb_b: torch.Tensor | None,
        prev_action_d: dict[str, torch.Tensor],
        valid_d: torch.Tensor,
        ac_dtype: torch.dtype | None,
    ) -> dict[str, torch.Tensor]:
        if self.cache_mode == "backbone_tokens":
            assert tok_b is not None
            tok_dtype = ac_dtype if ac_dtype is not None else torch.float32
            tok_d = tok_b.to(device=self.device, dtype=tok_dtype, non_blocking=True)
            with torch.autocast(
                device_type=self.device.type,
                dtype=ac_dtype,
                enabled=ac_dtype is not None,
            ):
                return self.policy.forward_from_backbone_tokens(
                    tok_d,
                    prev_action=prev_action_d,
                    valid_frames=valid_d,
                    return_aux=True,
                )
        assert rgb_b is not None
        rgb_d = rgb_b.to(self.device, non_blocking=True)
        with torch.autocast(
            device_type=self.device.type,
            dtype=ac_dtype,
            enabled=ac_dtype is not None,
        ):
            return self.policy(
                rgb_d,
                prev_action=prev_action_d,
                valid_frames=valid_d,
                return_aux=True,
            )

    def _forward_windows(
        self,
        *,
        tok_b: torch.Tensor | None,
        rgb_b: torch.Tensor | None,
        prev_action_d: dict[str, torch.Tensor],
        valid_d: torch.Tensor,
        ac_dtype: torch.dtype | None,
    ) -> dict[str, torch.Tensor]:
        """Run `policy.forward_windows` so each target frame sees its exact `context_len` window."""
        if self.cache_mode == "backbone_tokens":
            assert tok_b is not None
            tok_dtype = ac_dtype if ac_dtype is not None else torch.float32
            vis_d = tok_b.to(device=self.device, dtype=tok_dtype, non_blocking=True)
        else:
            assert rgb_b is not None
            vis_d = rgb_b.to(self.device, non_blocking=True)
        with torch.autocast(
            device_type=self.device.type,
            dtype=ac_dtype,
            enabled=ac_dtype is not None,
        ):
            return self.policy.forward_windows(
                vis_d,
                prev_action=prev_action_d,
                visual_kind=self.cache_mode,
                window=int(self.cfg.context_len),
                valid_frames=valid_d,
                return_aux=True,
            )

    def _extract_chunk_dict(
        self, buf: DAggerRolloutBuffer, ctx_s: int, ts: int, e: int
    ) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {
            "ctx_len": np.int64(ts - ctx_s),
            "target_pitch_bin": buf.target_pitch_bin[ts:e].copy(),
            "target_yaw_bin": buf.target_yaw_bin[ts:e].copy(),
            "target_delta_pitch": buf.target_delta_pitch[ts:e].copy(),
            "target_delta_yaw": buf.target_delta_yaw[ts:e].copy(),
            "target_buttons": buf.target_buttons[ts:e].copy(),
            "target_weapon_class": buf.target_weapon_class[ts:e].copy(),
            "prev_valid": buf.context_slice("prev_valid", ctx_s, e).copy(),
            "prev_pitch_bin": buf.context_slice("prev_pitch_bin", ctx_s, e).copy(),
            "prev_yaw_bin": buf.context_slice("prev_yaw_bin", ctx_s, e).copy(),
            "prev_buttons": buf.context_slice("prev_buttons", ctx_s, e).copy(),
            "prev_weapon_class": buf.context_slice("prev_weapon_class", ctx_s, e).copy(),
            "aux_valid": buf.aux_valid[ts:e].copy(),
            "aux_heatmap": buf.aux_heatmap[ts:e].copy(),
            "aux_enemy_los": buf.aux_enemy_los[ts:e].copy(),
            "aux_teammate_vis": buf.aux_teammate_vis[ts:e].copy(),
            "aux_crosshair_enemy": buf.aux_crosshair_enemy[ts:e].copy(),
            "target_dx_norm": buf.target_dx_norm[ts:e].copy(),
            "target_dy_norm": buf.target_dy_norm[ts:e].copy(),
            "gt_players": buf.gt_players[ts:e].copy(),
            "gt_ego": buf.gt_ego[ts:e].copy(),
        }
        if self.cache_mode == "backbone_tokens":
            out["backbone_tokens"] = buf.context_slice("backbone_tokens", ctx_s, e).copy()
        else:
            out["rgb"] = buf.context_slice("rgb", ctx_s, e).copy()
        return out

    def dagger_update(
        self,
        chunks: Sequence[dict[str, np.ndarray]] | None = None,
        *,
        persist: bool = True,
    ) -> dict[str, float]:
        """Run `cfg.dagger_epochs` supervised teacher + aux grounding updates.

        By default the update trains on the current rollout buffers and then persists those chunks
        for replay. Passing `chunks` trains on that fixed list instead (e.g. a fixed-set overfit
        check), and `persist=False` keeps them out of the replay store.
        """
        cur_chunks: list[dict[str, np.ndarray]] = []
        if chunks is not None:
            cur_chunks = list(chunks)
        else:
            for buf in self.buffers:
                if buf.size == 0:
                    continue
                for ctx_s, ts, e in buf.build_context_chunks(self.cfg.chunk_len, self.cfg.context_len):
                    cur_chunks.append(self._extract_chunk_dict(buf, ctx_s, ts, e))

        if not cur_chunks:
            return {}

        ac_dtype = self._autocast_dtype()
        pitch_centers = torch.as_tensor(
            self.action_space.pitch_centers, dtype=torch.float32, device=self.device
        )
        yaw_centers = torch.as_tensor(
            self.action_space.yaw_centers, dtype=torch.float32, device=self.device
        )
        btn_pos_w = self.action_space.default_button_pos_weight(device=self.device)
        if self.cfg.fire_pos_weight is not None:
            btn_pos_w[_FIRE_BTN_INDEX] = float(self.cfg.fire_pos_weight)

        weapon_cls_weights = torch.ones(
            self.action_space.config.num_weapon_classes,
            device=self.device,
            dtype=torch.float32,
        )
        weapon_cls_weights[0] = float(self.cfg.weapon_noop_weight)
        hm_pos_w = torch.tensor(
            [float(self.cfg.aux_heatmap_pos_weight)],
            device=self.device,
            dtype=torch.float32,
        )

        # Keep trainable heads in train() while preserving frozen backbone submodules in eval().
        self.policy.train()
        for sub in self._frozen_backbone_submodules:
            sub.eval()
        rng = np.random.default_rng(self.cfg.seed + self.update_idx)

        img_h = self.buffers[0].img_height
        img_w = self.buffers[0].img_width
        n_tok = self.buffers[0].num_backbone_tokens
        b_dim = self.buffers[0].backbone_dim
        grid_h = self.buffers[0].grid_h
        grid_w = self.buffers[0].grid_w
        n_btn = self.action_space.config.num_buttons
        pitch_bins = self.action_space.config.pitch_bins
        yaw_bins = self.action_space.config.yaw_bins
        yaw_center_bin = yaw_bins // 2

        total_losses: list[float] = []
        action_losses: list[float] = []
        pitch_losses: list[float] = []
        yaw_losses: list[float] = []
        btn_losses: list[float] = []
        fire_losses: list[float] = []
        weapon_losses: list[float] = []
        aux_hm_losses: list[float] = []
        aux_los_losses: list[float] = []
        aux_ch_losses: list[float] = []

        # Accumulate exact rollout-wide diagnostics across the final epoch.
        diag_valid_count = 0
        diag_p_yaw_zero_sum = 0.0
        diag_abs_e_yaw_sum = 0.0
        diag_hm_peak_sum = 0.0
        diag_hm_count = 0
        diag_fire_vis_sum = 0.0
        diag_fire_vis_count = 0
        diag_fire_novis_sum = 0.0
        diag_fire_novis_count = 0
        diag_tdir_hits = 0
        diag_tdir_total = 0

        num_epochs = max(1, int(self.cfg.dagger_epochs))
        rep_ratio = max(0.0, min(0.85, float(self.cfg.replay_mix_ratio)))
        for epoch_idx in range(num_epochs):
            epoch_chunks = list(cur_chunks)
            if self._replay_enabled and rep_ratio > 0.0:
                if self._disk_replay is not None and len(self._disk_replay) > 0:
                    n_rep = min(
                        len(self._disk_replay),
                        max(1, int(round(len(cur_chunks) * rep_ratio / max(1e-6, 1.0 - rep_ratio)))),
                    )
                    epoch_chunks.extend(
                        self._disk_replay.sample(
                            n_rep,
                            rng,
                            vis_balance_prob=float(self.cfg.replay_vis_balance_prob),
                        )
                    )
                elif len(self._replay_chunks) > 0:
                    n_rep = min(
                        len(self._replay_chunks),
                        max(1, int(round(len(cur_chunks) * rep_ratio / max(1e-6, 1.0 - rep_ratio)))),
                    )
                    rep_idxs = rng.choice(len(self._replay_chunks), size=n_rep, replace=False)
                    for ri in rep_idxs:
                        epoch_chunks.append(self._replay_chunks[int(ri)])

            order = rng.permutation(len(epoch_chunks))
            is_last_epoch = epoch_idx == num_epochs - 1

            for mb_start in range(0, len(order), self.cfg.minibatch_chunks):
                mb_indices = order[mb_start : mb_start + self.cfg.minibatch_chunks]
                mb_chunks = [epoch_chunks[int(i)] for i in mb_indices]
                max_t = max(int(c["target_pitch_bin"].shape[0]) for c in mb_chunks)
                burn = max(0, int(self.cfg.context_len) - 1)
                seq_len = burn + max_t
                bsz = len(mb_chunks)

                tok_b = (
                    torch.zeros((bsz, seq_len, n_tok, b_dim), dtype=torch.float16)
                    if self.cache_mode == "backbone_tokens"
                    else None
                )
                rgb_b = (
                    torch.zeros((bsz, seq_len, 3, img_h, img_w), dtype=torch.uint8)
                    if self.cache_mode == "rgb"
                    else None
                )
                ctx_valid_b = torch.zeros((bsz, seq_len), dtype=torch.bool)
                valid_b = torch.zeros((bsz, max_t), dtype=torch.bool)
                tgt_p_b = torch.zeros((bsz, max_t), dtype=torch.long)
                tgt_y_b = torch.zeros((bsz, max_t), dtype=torch.long)
                tgt_dp_b = torch.zeros((bsz, max_t), dtype=torch.float32)
                tgt_dy_b = torch.zeros((bsz, max_t), dtype=torch.float32)
                tgt_btns_b = torch.zeros((bsz, max_t, n_btn), dtype=torch.float32)
                tgt_w_b = torch.zeros((bsz, max_t), dtype=torch.long)

                prev_valid_b = torch.zeros((bsz, seq_len), dtype=torch.bool)
                prev_p_b = torch.zeros((bsz, seq_len), dtype=torch.long)
                prev_y_b = torch.zeros((bsz, seq_len), dtype=torch.long)
                prev_btns_b = torch.zeros((bsz, seq_len, n_btn), dtype=torch.float32)
                prev_w_b = torch.zeros((bsz, seq_len), dtype=torch.long)

                aux_valid_b = torch.zeros((bsz, max_t), dtype=torch.bool)
                aux_hm_b = torch.zeros((bsz, max_t, grid_h, grid_w), dtype=torch.float32)
                aux_los_b = torch.zeros((bsz, max_t), dtype=torch.float32)
                aux_tm_b = torch.zeros((bsz, max_t), dtype=torch.float32)
                aux_ch_b = torch.zeros((bsz, max_t), dtype=torch.float32)
                dx_norm_b = torch.zeros((bsz, max_t), dtype=torch.float32)
                dy_norm_b = torch.zeros((bsz, max_t), dtype=torch.float32)

                for bi, ch in enumerate(mb_chunks):
                    ln = int(ch["target_pitch_bin"].shape[0])
                    c_ctx = int(ch.get("ctx_len", 0))
                    lo = burn - c_ctx
                    hi = burn + ln
                    if tok_b is not None:
                        tok_b[bi, lo:hi] = torch.from_numpy(ch["backbone_tokens"])
                    elif rgb_b is not None:
                        rgb_b[bi, lo:hi] = torch.from_numpy(ch["rgb"]).permute(0, 3, 1, 2)
                    ctx_valid_b[bi, lo:hi] = True
                    valid_b[bi, :ln] = True
                    tgt_p_b[bi, :ln] = torch.from_numpy(ch["target_pitch_bin"])
                    tgt_y_b[bi, :ln] = torch.from_numpy(ch["target_yaw_bin"])
                    if "target_delta_pitch" in ch:
                        tgt_dp_b[bi, :ln] = torch.from_numpy(ch["target_delta_pitch"])
                    if "target_delta_yaw" in ch:
                        tgt_dy_b[bi, :ln] = torch.from_numpy(ch["target_delta_yaw"])
                    tgt_btns_b[bi, :ln] = torch.from_numpy(ch["target_buttons"])
                    tgt_w_b[bi, :ln] = torch.from_numpy(ch["target_weapon_class"])

                    prev_valid_b[bi, lo:hi] = torch.from_numpy(ch["prev_valid"])
                    prev_p_b[bi, lo:hi] = torch.from_numpy(ch["prev_pitch_bin"])
                    prev_y_b[bi, lo:hi] = torch.from_numpy(ch["prev_yaw_bin"])
                    prev_btns_b[bi, lo:hi] = torch.from_numpy(ch["prev_buttons"])
                    prev_w_b[bi, lo:hi] = torch.from_numpy(ch["prev_weapon_class"])

                    aux_valid_b[bi, :ln] = torch.from_numpy(ch["aux_valid"])
                    aux_hm_b[bi, :ln] = torch.from_numpy(ch["aux_heatmap"])
                    aux_los_b[bi, :ln] = torch.from_numpy(ch["aux_enemy_los"])
                    if "aux_teammate_vis" in ch:
                        aux_tm_b[bi, :ln] = torch.from_numpy(ch["aux_teammate_vis"])
                    aux_ch_b[bi, :ln] = torch.from_numpy(ch["aux_crosshair_enemy"])
                    dx_norm_b[bi, :ln] = torch.from_numpy(ch["target_dx_norm"])
                    dy_norm_b[bi, :ln] = torch.from_numpy(ch["target_dy_norm"])

                ctx_valid_d = ctx_valid_b.to(self.device, non_blocking=True)
                valid_d = valid_b.to(self.device, non_blocking=True)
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

                tgt_p_d = tgt_p_b.to(self.device, non_blocking=True)
                tgt_y_d = tgt_y_b.to(self.device, non_blocking=True)
                tgt_dp_d = tgt_dp_b.to(self.device, non_blocking=True)
                tgt_dy_d = tgt_dy_b.to(self.device, non_blocking=True)
                tgt_btns_d = tgt_btns_b.to(self.device, non_blocking=True)
                tgt_w_d = tgt_w_b.to(self.device, non_blocking=True)

                aux_valid_d = aux_valid_b.to(self.device, non_blocking=True)
                aux_hm_d = aux_hm_b.to(self.device, non_blocking=True)
                aux_los_d = aux_los_b.to(self.device, non_blocking=True)
                aux_tm_d = aux_tm_b.to(self.device, non_blocking=True)
                aux_ch_d = aux_ch_b.to(self.device, non_blocking=True)

                outputs = self._forward_windows(
                    tok_b=tok_b,
                    rgb_b=rgb_b,
                    prev_action_d=prev_action_d,
                    valid_d=ctx_valid_d,
                    ac_dtype=ac_dtype,
                )

                valid_f = valid_d.float()
                valid_denom = valid_f.sum().clamp_min(1.0)
                vis_mask = valid_d & aux_valid_d & (aux_los_d > 0.5)

                # Aim loss: upweight visible-enemy frames and downweight non-visible frames
                # so non-visible frames do not cause yaw=0 collapse.
                aim_weights = valid_f * torch.where(
                    vis_mask,
                    float(self.cfg.vis_sample_weight),
                    float(self.cfg.aim_novis_weight),
                )
                aim_denom = aim_weights.sum().clamp_min(1.0)
                hl_sigma = float(self.cfg.aim_hl_gauss_sigma_bins)
                if hl_sigma > 0.0:
                    as_cfg = self.action_space.config
                    pitch_raw = hl_gauss_aim_cross_entropy(
                        outputs["pitch_logits"],
                        tgt_dp_d,
                        num_bins=pitch_bins,
                        max_deg=float(as_cfg.max_pitch_deg),
                        mu=float(as_cfg.mu_pitch),
                        sigma_bins=hl_sigma,
                    )
                    yaw_raw = hl_gauss_aim_cross_entropy(
                        outputs["yaw_logits"],
                        tgt_dy_d,
                        num_bins=yaw_bins,
                        max_deg=float(as_cfg.max_yaw_deg),
                        mu=float(as_cfg.mu_yaw),
                        sigma_bins=hl_sigma,
                    )
                else:
                    pitch_raw = F.cross_entropy(
                        outputs["pitch_logits"].reshape(-1, pitch_bins),
                        tgt_p_d.reshape(-1),
                        reduction="none",
                    ).reshape(bsz, max_t)
                    yaw_raw = F.cross_entropy(
                        outputs["yaw_logits"].reshape(-1, yaw_bins),
                        tgt_y_d.reshape(-1),
                        reduction="none",
                    ).reshape(bsz, max_t)
                pitch_loss = (pitch_raw * aim_weights).sum() / aim_denom
                yaw_loss = (yaw_raw * aim_weights).sum() / aim_denom

                # Button loss: supervise fire=0.0 at >= 1.0 full weight on ALL valid frames,
                # while optionally downweighting non-fire buttons on occluded frames.
                btn_raw = F.binary_cross_entropy_with_logits(
                    outputs["button_logits"],
                    tgt_btns_d,
                    pos_weight=btn_pos_w,
                    reduction="none",
                )
                novis_fire_w = torch.where(
                    aux_tm_d > 0.5,
                    max(1.0, float(self.cfg.teammate_fire_neg_weight)),
                    1.0,
                )
                fire_weights = valid_f * torch.where(
                    vis_mask,
                    max(1.0, float(self.cfg.vis_sample_weight)),
                    novis_fire_w,
                )
                fire_denom = fire_weights.sum().clamp_min(1.0)
                novis_move_w = max(0.0, float(self.cfg.btn_novis_move_weight))
                if abs(novis_move_w - 1.0) > 1e-6:
                    non_fire_w = valid_f * torch.where(
                        vis_mask,
                        max(1.0, float(self.cfg.vis_sample_weight)),
                        novis_move_w,
                    )
                    per_btn_w = non_fire_w.unsqueeze(-1).expand_as(btn_raw).clone()
                    per_btn_w[..., _FIRE_BTN_INDEX] = fire_weights
                    btn_loss = (btn_raw * per_btn_w).sum() / per_btn_w.sum().clamp_min(1.0)
                else:
                    btn_loss = (btn_raw.mean(dim=-1) * fire_weights).sum() / fire_denom
                fire_loss = (btn_raw[..., _FIRE_BTN_INDEX] * fire_weights).sum() / fire_denom

                weapon_raw = F.cross_entropy(
                    outputs["weapon_logits"].reshape(-1, self.action_space.config.num_weapon_classes),
                    tgt_w_d.reshape(-1),
                    weight=weapon_cls_weights,
                    reduction="none",
                ).reshape(bsz, max_t)
                weapon_loss = (weapon_raw * valid_f).sum() / valid_denom

                action_loss = pitch_loss + yaw_loss + 2.0 * btn_loss + 0.5 * weapon_loss

                aux_mask = valid_d & aux_valid_d
                aux_mask_f = aux_mask.float()
                aux_denom = aux_mask_f.sum().clamp_min(1.0)
                zero_scalar = torch.zeros((), device=self.device, dtype=torch.float32)

                aux_hm_loss = zero_scalar
                if (
                    float(self.cfg.aux_heatmap_weight) > 0.0
                    and "aux_enemy_heatmap_logits" in outputs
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
                    aux_hm_loss = (hm_raw * aux_mask_f.unsqueeze(-1).unsqueeze(-1)).sum() / hm_denom

                aux_los_loss = zero_scalar
                if (
                    float(self.cfg.aux_enemy_los_weight) > 0.0
                    and "aux_enemy_los_logits" in outputs
                ):
                    los_raw = F.binary_cross_entropy_with_logits(
                        outputs["aux_enemy_los_logits"],
                        aux_los_d,
                        reduction="none",
                    )
                    aux_los_loss = (los_raw * aux_mask_f).sum() / aux_denom

                aux_ch_loss = zero_scalar
                if (
                    float(self.cfg.aux_crosshair_enemy_weight) > 0.0
                    and "aux_crosshair_enemy_logits" in outputs
                ):
                    ch_raw = F.binary_cross_entropy_with_logits(
                        outputs["aux_crosshair_enemy_logits"],
                        aux_ch_d,
                        reduction="none",
                    )
                    aux_ch_loss = (ch_raw * aux_mask_f).sum() / aux_denom

                loss = (
                    float(self.cfg.action_loss_weight) * action_loss
                    + float(self.cfg.aux_heatmap_weight) * aux_hm_loss
                    + float(self.cfg.aux_enemy_los_weight) * aux_los_loss
                    + float(self.cfg.aux_crosshair_enemy_weight) * aux_ch_loss
                )

                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), float(self.cfg.max_grad_norm))
                self.opt.step()

                total_losses.append(float(loss.item()))
                action_losses.append(float(action_loss.item()))
                pitch_losses.append(float(pitch_loss.item()))
                yaw_losses.append(float(yaw_loss.item()))
                btn_losses.append(float(btn_loss.item()))
                fire_losses.append(float(fire_loss.item()))
                weapon_losses.append(float(weapon_loss.item()))
                aux_hm_losses.append(float(aux_hm_loss.item()))
                aux_los_losses.append(float(aux_los_loss.item()))
                aux_ch_losses.append(float(aux_ch_loss.item()))

                if is_last_epoch:
                    with torch.no_grad():
                        p_probs = F.softmax(outputs["pitch_logits"].float(), dim=-1)
                        y_probs = F.softmax(outputs["yaw_logits"].float(), dim=-1)
                        e_dp = (p_probs * pitch_centers).sum(dim=-1)
                        e_dy = (y_probs * yaw_centers).sum(dim=-1)

                        v_cnt = int(valid_d.sum().item())
                        if v_cnt > 0:
                            diag_valid_count += v_cnt
                            diag_p_yaw_zero_sum += float(
                                y_probs[..., yaw_center_bin][valid_d].sum().item()
                            )
                            diag_abs_e_yaw_sum += float(e_dy.abs()[valid_d].sum().item())
                            if "aux_enemy_heatmap_logits" in outputs:
                                hm_peaks = torch.sigmoid(
                                    outputs["aux_enemy_heatmap_logits"].float()
                                ).amax(dim=(-2, -1))
                                diag_hm_peak_sum += float(hm_peaks[valid_d].sum().item())
                                diag_hm_count += v_cnt

                        fire_probs = torch.sigmoid(
                            outputs["button_logits"][..., _FIRE_BTN_INDEX].float()
                        )
                        if vis_mask.any():
                            diag_fire_vis_sum += float(fire_probs[vis_mask].sum().item())
                            diag_fire_vis_count += int(vis_mask.sum().item())
                        novis_mask = aux_mask & (aux_los_d <= 0.5)
                        if novis_mask.any():
                            diag_fire_novis_sum += float(fire_probs[novis_mask].sum().item())
                            diag_fire_novis_count += int(novis_mask.sum().item())

                        dx_d = dx_norm_b.to(self.device, non_blocking=True)
                        dy_d = dy_norm_b.to(self.device, non_blocking=True)
                        tdir_mask = vis_mask & (torch.hypot(dx_d, dy_d) >= 0.02)
                        if tdir_mask.any():
                            dot = -e_dy[tdir_mask] * dx_d[tdir_mask] + e_dp[tdir_mask] * dy_d[tdir_mask]
                            diag_tdir_hits += int((dot > 0.0).sum().item())
                            diag_tdir_total += int(tdir_mask.sum().item())

        if self._replay_enabled and persist:
            novis_p = float(self.cfg.replay_novis_keep_prob)
            for ch in cur_chunks:
                has_vis = bool((ch["aux_enemy_los"] > 0.5).any())
                has_tm = bool(
                    float(self.cfg.teammate_fire_neg_weight) > 1.0
                    and "aux_teammate_vis" in ch
                    and (ch["aux_teammate_vis"] > 0.5).any()
                )
                if self._disk_replay is not None:
                    # Persist every labeled chunk for true dataset aggregation (balancing happens at sample time).
                    self._disk_replay.add(ch, has_vis=(has_vis or has_tm), update_idx=self.update_idx)
                elif has_vis or has_tm or (novis_p > 0.0 and float(rng.random()) < novis_p):
                    self._replay_chunks.append(ch)

        self.scheduler.step()
        self.update_idx += 1

        return {
            "total_loss": float(np.mean(total_losses)) if total_losses else 0.0,
            "action_loss": float(np.mean(action_losses)) if action_losses else 0.0,
            "pitch_loss": float(np.mean(pitch_losses)) if pitch_losses else 0.0,
            "yaw_loss": float(np.mean(yaw_losses)) if yaw_losses else 0.0,
            "button_loss": float(np.mean(btn_losses)) if btn_losses else 0.0,
            "fire_loss": float(np.mean(fire_losses)) if fire_losses else 0.0,
            "weapon_loss": float(np.mean(weapon_losses)) if weapon_losses else 0.0,
            "aux_heatmap_loss": float(np.mean(aux_hm_losses)) if aux_hm_losses else 0.0,
            "aux_enemy_los_loss": float(np.mean(aux_los_losses)) if aux_los_losses else 0.0,
            "aux_crosshair_enemy_loss": float(np.mean(aux_ch_losses)) if aux_ch_losses else 0.0,
            "lr": float(self.opt.param_groups[-1]["lr"]),
            "p_yaw_zero": (
                diag_p_yaw_zero_sum / float(diag_valid_count)
                if diag_valid_count > 0
                else float("nan")
            ),
            "abs_e_yaw": (
                diag_abs_e_yaw_sum / float(diag_valid_count)
                if diag_valid_count > 0
                else float("nan")
            ),
            "fire_p_vis": (
                diag_fire_vis_sum / float(diag_fire_vis_count)
                if diag_fire_vis_count > 0
                else float("nan")
            ),
            "fire_p_novis": (
                diag_fire_novis_sum / float(diag_fire_novis_count)
                if diag_fire_novis_count > 0
                else float("nan")
            ),
            "hm_peak": (
                diag_hm_peak_sum / float(diag_hm_count)
                if diag_hm_count > 0
                else float("nan")
            ),
            "target_dir_acc": (
                float(diag_tdir_hits) / float(diag_tdir_total)
                if diag_tdir_total > 0
                else float("nan")
            ),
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
        """Run a fixed-seed unshaped evaluation pass over combat scenarios across all workers."""
        eval_scenarios = list(
            scenarios if scenarios is not None else resolve_scenarios(FAST_EVAL_SCENARIO_NAMES)
        )
        queue: list[CombatScenario] = []
        for _ in range(max(1, int(repeats))):
            queue.extend(eval_scenarios)

        eval_seed = self.cfg.eval_seed if seed is None else int(seed)
        ts = self.vec_env.host_timescale if host_timescale is None else float(host_timescale)

        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None
        np_rng = np.random.get_state()
        torch.manual_seed(eval_seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed(eval_seed)
        np.random.seed(eval_seed)

        orig_dt = self.vec_env._step_dt
        self.vec_env._step_dt = 1.0 / max(1e-3, self.vec_env.step_hz * max(0.25, ts))
        orig_next_deadline = self.vec_env._next_deadline
        orig_shaping = [getattr(e, "shaping_enabled", True) for e in self.vec_env.envs]
        for e in self.vec_env.envs:
            e.shaping_enabled = False

        try:
            self.vec_env._drain_pending_resets(wait=True)
            episodes: list[dict[str, Any]] = []
            dropped_episodes = 0
            assigned: dict[int, CombatScenario] = {}
            q_idx = 0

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

                if not obs_map:
                    time.sleep(0.01)
                    continue

                active_ws = sorted(obs_map.keys())
                obs_batch = [obs_map[w] for w in active_ws]
                actions, _ = self._act_batched(active_ws, obs_batch, eval_mode=True)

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
                    (
                        w,
                        self.vec_env._step_pool.submit(
                            self.vec_env.envs[w].observe_after_action, t_step
                        ),
                    )
                    for w in active_ws
                ]
                for bi, (w, fut) in enumerate(obs_futs):
                    next_obs, _rew, terminated, truncated, info = fut.result()
                    total_steps += 1
                    if terminated or truncated:
                        sc_done = assigned.pop(w)
                        del obs_map[w]
                        self._reset_stream_context(w)
                        if info.get("client_dropped") or info.get("client_disconnected"):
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
                "deaths_per_ep": float(np.mean([e["deaths"] for e in episodes])) if episodes else 0.0,
                "win_rate": float(np.mean(wins)) if wins else float("nan"),
                "mean_steps": float(np.mean([e["steps"] for e in episodes])) if episodes else 0.0,
                "episodes": episodes,
            }
        finally:
            self.vec_env._step_dt = orig_dt
            self.vec_env._next_deadline = orig_next_deadline
            for e, flag in zip(self.vec_env.envs, orig_shaping, strict=True):
                e.shaping_enabled = flag
            self._initialized = False
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state(cuda_rng, self.device)
            np.random.set_state(np_rng)

    def load_checkpoint(self, checkpoint_path: str | Path) -> None:
        """Resume DAgger policy, optimizer, scheduler, counters, and beta schedule."""
        ckpt_path = Path(checkpoint_path)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {ckpt_path}")
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if not isinstance(payload, Mapping):
            raise ValueError(f"Invalid checkpoint payload in {ckpt_path}")

        if isinstance(payload.get("model"), Mapping):
            self.policy.load_state_dict(payload["model"], strict=False)
        if isinstance(payload.get("opt"), Mapping):
            try:
                self.opt.load_state_dict(payload["opt"])
            except Exception as exc:
                logger.warning("Skipped optimizer state on resume (%s)", exc)
        if isinstance(payload.get("scheduler"), Mapping):
            try:
                self.scheduler.load_state_dict(payload["scheduler"])
            except Exception as exc:
                logger.warning("Skipped scheduler state on resume (%s)", exc)

        self.update_idx = int(payload.get("update", 0))
        self.global_env_steps = int(payload.get("global_env_steps", 0))
        self.best_metric = float(payload.get("best_metric", -float("inf")))
        logger.info(
            "Resumed live DAgger from %s at update=%d steps=%d beta=%.3f best_metric=%.4f",
            ckpt_path,
            self.update_idx,
            self.global_env_steps,
            self.current_beta(),
            self.best_metric,
        )

    def _prune_checkpoints(self) -> None:
        keep_last = int(self.cfg.keep_last_checkpoints)
        if keep_last <= 0:
            return
        milestone = int(self.cfg.keep_milestone_every)
        numbered: list[tuple[int, Path]] = []
        for path in self.output_dir.glob("update_*.pt"):
            try:
                u_num = int(path.stem.split("_", 1)[1])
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
        """Atomically save DAgger checkpoint compatible with `load_stage2_actor`."""
        ckpt_path = self.output_dir / f"{tag}.pt"
        payload = {
            "update": self.update_idx,
            "global_env_steps": self.global_env_steps,
            "beta": self.current_beta(),
            "best_metric": self.best_metric,
            "dagger_config": asdict(self.cfg),
            "config": self.policy_raw_cfg,
            "model": self.policy.state_dict(),
            "opt": self.opt.state_dict(),
            "scheduler": self.scheduler.state_dict(),
        }
        tmp_path = ckpt_path.with_suffix(".pt.tmp")
        torch.save(payload, tmp_path)
        tmp_path.replace(ckpt_path)
        return ckpt_path

    def train(self, num_updates: int | None = None) -> list[dict[str, Any]]:
        """Run Phase A live DAgger updates with periodic eval, checkpointing, and JSONL logging."""
        if num_updates is None:
            total = max(0, int(self.cfg.total_updates) - self.update_idx)
        else:
            total = int(num_updates)
        history: list[dict[str, Any]] = []

        for _ in range(total):
            roll_stats = self.collect_rollout()
            t_upd0 = time.perf_counter()
            upd_stats = self.dagger_update()
            upd_sec = time.perf_counter() - t_upd0

            eval_stats: dict[str, Any] = {}
            ev: dict[str, Any] = {}
            if (
                self.cfg.eval_every_updates > 0
                and self.update_idx % self.cfg.eval_every_updates == 0
                and self.env.cfg.use_combat_scenarios
            ):
                ev = self.evaluate_fast_slice(
                    repeats=max(1, int(self.cfg.eval_repeats)),
                    bot_difficulty=self.env.cfg.bot_difficulty,
                )
                eval_stats = {
                    "eval_mean_reward": ev["mean_reward"],
                    "eval_damage_per_ep": ev["damage_per_ep"],
                    "eval_kills_per_ep": ev["kills_per_ep"],
                    "eval_deaths_per_ep": ev["deaths_per_ep"],
                    "eval_win_rate": ev["win_rate"],
                    "eval_mean_steps": ev["mean_steps"],
                }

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
                "update=%d steps=%d beta=%.2f loss=%.4f act=%.4f hm=%.4f P(yaw=0)=%.3f |E[yaw]|=%.2f fire_v=%.3f fire_nv=%.3f hm_pk=%.3f tdir=%.3f upd=%.2fs",
                self.update_idx,
                self.global_env_steps,
                roll_stats.get("beta", 0.0),
                upd_stats.get("total_loss", 0.0),
                upd_stats.get("action_loss", 0.0),
                upd_stats.get("aux_heatmap_loss", 0.0),
                0.0 if math.isnan(upd_stats.get("p_yaw_zero", float("nan"))) else upd_stats["p_yaw_zero"],
                0.0 if math.isnan(upd_stats.get("abs_e_yaw", float("nan"))) else upd_stats["abs_e_yaw"],
                0.0 if math.isnan(upd_stats.get("fire_p_vis", float("nan"))) else upd_stats["fire_p_vis"],
                0.0 if math.isnan(upd_stats.get("fire_p_novis", float("nan"))) else upd_stats["fire_p_novis"],
                0.0 if math.isnan(upd_stats.get("hm_peak", float("nan"))) else upd_stats["hm_peak"],
                0.0 if math.isnan(upd_stats.get("target_dir_acc", float("nan"))) else upd_stats["target_dir_acc"],
                upd_sec,
            )

            if eval_stats:
                fv = float(eval_stats.get("eval_fire_p_vis", float("nan")))
                fn = float(eval_stats.get("eval_fire_p_novis", float("nan")))
                hm_err = float(eval_stats.get("eval_hm_loc_err_patches", float("nan")))
                win1v1 = float(eval_stats.get("eval_duel_1v1_win_rate", float("nan")))
                logger.info(
                    "[EVAL u=%d] eps=%d dmg=%.1f k=%.2f d=%.2f win=%.2f win1v1=%.2f fv=%.3f fn=%.4f hm_err=%.2f rew=%.3f steps=%.1f",
                    self.update_idx,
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
                )
                fire_thr = getattr(self.cfg, "eval_fire_threshold", None)
                if fire_thr is not None and not math.isnan(fv) and fv < float(fire_thr):
                    logger.warning(
                        "[EVAL u=%d] eval_fire_p_vis (%.3f) < eval_fire_threshold (%.3f): threshold may suppress firing!",
                        self.update_idx,
                        fv,
                        float(fire_thr),
                    )

            if (
                self.cfg.select_best_by_in_run_eval
                and self.cfg.eval_every_updates > 0
                and self.env.cfg.use_combat_scenarios
            ):
                if eval_stats:
                    score = float(eval_stats["eval_mean_reward"])
                    if score > self.best_metric:
                        self.best_metric = score
                        self.save_checkpoint("best")
            elif self.update_idx % max(1, self.cfg.save_every_updates) == 0:
                # Never pick best.pt as max over noisy 64-ep in-run evals; track latest (eval_ab selects winners).
                self.save_checkpoint("best")

            if self.update_idx % max(1, self.cfg.save_every_updates) == 0:
                self.save_checkpoint("latest")
                self.save_checkpoint(f"update_{self.update_idx:04d}")
                self._prune_checkpoints()

        self.save_checkpoint("latest")
        if not self.cfg.select_best_by_in_run_eval:
            self.save_checkpoint("best")
        return history
