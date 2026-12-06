"""Stage 1.5 Interactive Replay & Telemetry Inspector with pluggable overlay and rollout providers.

Serves cached CounterStrike-Dataset Parquet rounds and Stage 1 `SetIQLCritic` diagnostics
(`V_team`, `V_ego`, `Q_ego`, `A_ego = Q_ego - V_ego`) over a fast local HTTP server.

Architecture:
- `OverlayProvider`: pluggable per-round data/annotation providers (Stage 1 critic today;
  Stage 2 POV video + predicted crosshair/boxes/buttons attaches here without UI rewrites).
- `RolloutProvider`: pluggable branching/rollout providers (`recorded_replay` placeholder plus the
  Stage 3c `dreamed_rollout` "Take Over / Branch Here" world-engine provider via `/api/rollout/branch`).
"""

from __future__ import annotations

import gzip
import json
import logging
import math
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from cs2rl.data.hub import CounterStrikeHub
from cs2rl.data.parquet_trajectory import (
    _ACTION_PROJECTED_COLS,
    _G_IDX,
    _P_IDX,
    _STATE_PROJECTED_COLS,
    FIREARM_IDS,
    EvalRoundData,
    NormStats,
    TrajectoryBuildConfig,
    _read_parquet_projected,
    extract_live_rounds,
    load_eval_round_data_from_tables,
)
from cs2rl.data.schema import BUTTON_NAMES, DEMO_TICK_RATE
from cs2rl.eval._sandbox_ui import render_sandbox_html
from cs2rl.eval.map_assets import MapAssetError, MapAssetStore
from cs2rl.eval.sandbox_policy import Stage2PolicyOverlayProvider
from cs2rl.models.critic import SetIQLCritic
from cs2rl.train.device import configure_mps_watermarks, device_memory_mb, pick_device
from cs2rl.train.train_critic import LoadedCriticCheckpoint, load_critic_checkpoint

if TYPE_CHECKING:
    from cs2rl.eval.sandbox_rollout import DreamedRolloutProvider

logger = logging.getLogger(__name__)

CS2_BOMB_TIMER_SEC: float = 40.0
# Eye height above the player's origin, and how far it drops when fully crouched (as in the 3D view).
EYE_HEIGHT: float = 64.0
CROUCH_DROP: float = 18.0


def aim_error_deg(viewer: dict[str, Any], target: dict[str, Any]) -> float:
    """Angle in degrees between `viewer`'s view direction and the line from its eye to `target`'s head.

    Players are frame dicts with x/y/z, yaw/pitch (CS2 convention: yaw 0 = +x, positive pitch
    looks down) and duck in [0, 1]; the head is taken at the target's eye height.
    """
    yaw = math.radians(viewer["yaw"])
    pitch = math.radians(viewer["pitch"])
    view = (math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), -math.sin(pitch))

    def eye_z(p: dict[str, Any]) -> float:
        return p["z"] + EYE_HEIGHT - CROUCH_DROP * p["duck"]

    delta = (target["x"] - viewer["x"], target["y"] - viewer["y"], eye_z(target) - eye_z(viewer))
    dist = math.sqrt(sum(d * d for d in delta))
    if dist < 1e-6:
        return 0.0
    cos = sum(v * d for v, d in zip(view, delta, strict=True)) / dist
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


WEAPON_ID_NAMES: dict[int, str] = {
    0: "None",
    1: "Desert Eagle",
    2: "Dual Berettas",
    3: "Five-SeveN",
    4: "Glock-18",
    7: "AK-47",
    8: "AUG",
    9: "AWP",
    10: "FAMAS",
    13: "Galil AR",
    14: "M249",
    16: "M4A4",
    17: "MAC-10",
    19: "P90",
    23: "MP5-SD",
    24: "UMP-45",
    25: "XM1014",
    26: "PP-Bizon",
    27: "MAG-7",
    28: "Negev",
    29: "Sawed-Off",
    30: "Tec-9",
    31: "Zeus x27",
    32: "P2000",
    33: "MP7",
    34: "MP9",
    35: "Nova",
    36: "P250",
    39: "SG 553",
    40: "SSG 08",
    42: "Knife",
    43: "Flashbang",
    44: "HE Grenade",
    45: "Smoke",
    46: "Molotov",
    47: "Decoy",
    48: "Incendiary",
    49: "C4",
    59: "Knife",
    60: "M4A1-S",
    61: "USP-S",
    63: "CZ75-Auto",
    64: "R8 Revolver",
}


def weapon_name(weapon_id: int) -> str:
    """Return human-readable CS2 weapon name for an integer weapon ID."""
    wid = int(weapon_id)
    if wid in WEAPON_ID_NAMES:
        return WEAPON_ID_NAMES[wid]
    if wid >= 500:
        return "Knife"
    return f"Wpn#{wid}"


def _clean_float(val: Any, *, digits: int | None = None) -> float | None:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    if digits is not None:
        return round(f, digits)
    return f


def _clean_float_list(arr: np.ndarray, *, digits: int = 4) -> list[float | None]:
    out: list[float | None] = []
    for v in np.asarray(arr, dtype=np.float64).tolist():
        if math.isfinite(v):
            out.append(round(v, digits))
        else:
            out.append(None)
    return out


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    return obj


@dataclass(frozen=True)
class SandboxConfig:
    """Configuration for the Stage 1.5 interactive replay & telemetry sandbox."""

    cache_dir: str = ".cache/cs2"
    release: str = "1k"
    checkpoint_path: str | None = "runs/stage1/best_critic.pt"
    norm_stats_path: str | None = "runs/stage1/norm_stats.json"
    device: str | None = None
    mps_high: float = 0.25
    mps_low: float = 0.15
    tick_stride: int = 4
    mask_dead_players: bool = True
    advantage_use_target: bool = True
    batch_size: int = 2048
    max_cached_matches: int = 4
    max_cached_rounds: int = 16
    map_assets_dir: str | None = None
    policy_checkpoint_path: str | None = "runs/stage2b_awr/best.pt"
    policy_result_dir: str = "runs/sandbox/stage2_policy"
    rollout_enabled: bool = True
    world_backend: str = "mock"
    world_checkpoint: str | None = None
    world_config: str | None = None
    world_vae: str = "diffusers"
    world_latents_dir: str | None = None
    world_allow_unsafe_pickle: bool = False
    rollout_timeout_sec: float = 120.0


@dataclass(frozen=True)
class MatchEntry:
    """Metadata for a locally cached match available in the sandbox."""

    match_id: str
    map_name: str
    split: str
    has_visibility: bool
    states_path: Path
    actions_path: Path
    events_path: Path
    visibility_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "match_id": self.match_id,
            "map": self.map_name,
            "split": self.split,
            "has_visibility": self.has_visibility,
        }


@dataclass(frozen=True)
class SandboxRoundContext:
    """Unnormalized round trajectory + metadata shared with all overlay and rollout providers."""

    match_id: str
    map_name: str
    split: str
    has_visibility: bool
    tick_stride: int
    raw_round: EvalRoundData


@dataclass(frozen=True)
class BranchRequest:
    """Request payload for `/api/rollout/branch` (Stage 3c takeover hook)."""

    match_id: str
    round_idx: int
    step: int
    player_id: int | None = None
    controller: str = "replay"
    horizon_steps: int = 80
    provider_id: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class OverlayProvider(Protocol):
    """Pluggable overlay provider contract (Stage 1 critic, Stage 2 POV/policy overlays, etc.)."""

    provider_id: str
    label: str
    kind: str
    enabled_by_default: bool

    def capabilities(self) -> dict[str, Any]: ...

    def compute(self, round_ctx: SandboxRoundContext) -> dict[str, Any]: ...


@runtime_checkable
class RolloutProvider(Protocol):
    """Pluggable rollout provider contract (Stage 1.5 replay-only, Stage 3c neural branching)."""

    provider_id: str
    label: str
    supports_branching: bool

    def capabilities(self) -> dict[str, Any]: ...

    def branch(self, round_ctx: SandboxRoundContext, request: BranchRequest) -> dict[str, Any]: ...


class Stage1CriticOverlayProvider:
    """Computes `V_team`, `V_ego`, `Q_ego`, and `A_ego = Q_ego - V_ego` over a cached round."""

    provider_id: str = "stage1_critic"
    label: str = "Stage 1 Critic (V_team / A_ego)"
    kind: str = "critic"
    enabled_by_default: bool = True

    def __init__(
        self,
        critic: SetIQLCritic,
        norm_stats: NormStats,
        *,
        device: torch.device | str,
        checkpoint_meta: dict[str, Any] | None = None,
        mask_dead_players: bool = True,
        advantage_use_target: bool = True,
        batch_size: int = 2048,
    ) -> None:
        self.critic = critic
        self.norm_stats = norm_stats
        self.device = torch.device(device)
        self.checkpoint_meta = dict(checkpoint_meta or {})
        self.mask_dead_players = bool(mask_dead_players)
        self.advantage_use_target = bool(advantage_use_target)
        self.batch_size = max(1, int(batch_size))
        self._lock = threading.Lock()

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        *,
        norm_stats_path: str | Path | None = None,
        device: str | None = None,
        mps_high: float = 0.25,
        mps_low: float = 0.15,
        mask_dead_players: bool = True,
        advantage_use_target: bool = True,
        batch_size: int = 2048,
    ) -> Stage1CriticOverlayProvider:
        configure_mps_watermarks(mps_high, mps_low)
        loaded: LoadedCriticCheckpoint = load_critic_checkpoint(
            checkpoint_path,
            device=device,
            mps_high=mps_high,
            mps_low=mps_low,
            fallback_norm_stats_path=norm_stats_path,
        )
        dev = next(loaded.critic.parameters()).device
        meta = {
            "path": str(loaded.path),
            "epoch": int(loaded.epoch),
            "global_step": int(loaded.global_step),
            "best_metric": _clean_float(loaded.best_metric, digits=4),
            "device": str(dev),
        }
        return cls(
            loaded.critic,
            loaded.norm_stats,
            device=dev,
            checkpoint_meta=meta,
            mask_dead_players=mask_dead_players,
            advantage_use_target=advantage_use_target,
            batch_size=batch_size,
        )

    def capabilities(self) -> dict[str, Any]:
        return {
            "provider_id": self.provider_id,
            "label": self.label,
            "kind": self.kind,
            "enabled_by_default": self.enabled_by_default,
            "surfaces": ["v_team_chart", "a_ego_chart", "player_hud_metrics"],
            "device": str(self.device),
            "checkpoint": self.checkpoint_meta,
        }

    def compute(self, round_ctx: SandboxRoundContext) -> dict[str, Any]:
        er = round_ctx.raw_round
        k_len = int(len(er.ticks))
        if k_len == 0:
            return {
                "provider_id": self.provider_id,
                "v_team": [],
                "v_team_return": [],
                "players": {},
                "summary": {},
            }

        ct_m_np = (er.ct_mask & er.ct_alive) if self.mask_dead_players else er.ct_mask
        t_m_np = (er.t_mask & er.t_alive) if self.mask_dead_players else er.t_mask
        ct_norm = self.norm_stats.normalize_player(er.ct_features_norm, mask=ct_m_np)
        t_norm = self.norm_stats.normalize_player(er.t_features_norm, mask=t_m_np)
        g_ct_norm = self.norm_stats.normalize_global(er.global_ct_norm)
        g_t_norm = self.norm_stats.normalize_global(er.global_t_norm)

        dev = self.device
        bs = self.batch_size
        v_prob_parts: list[np.ndarray] = []
        v_ret_parts: list[np.ndarray] = []

        # Collect alive (step, is_ct, slot, pid) rows for batched V_ego / Q_ego scoring.
        step_ids: list[int] = []
        is_ct_flags: list[bool] = []
        slot_ids: list[int] = []
        pid_ids: list[int] = []

        ct_alive_valid = np.asarray(er.ct_mask & er.ct_alive, dtype=bool)
        t_alive_valid = np.asarray(er.t_mask & er.t_alive, dtype=bool)

        for k in range(k_len):
            for s in range(5):
                if ct_alive_valid[k, s]:
                    pid = int(er.ct_player_ids[k, s])
                    if 0 <= pid < 10:
                        step_ids.append(k)
                        is_ct_flags.append(True)
                        slot_ids.append(s)
                        pid_ids.append(pid)
                if t_alive_valid[k, s]:
                    pid = int(er.t_player_ids[k, s])
                    if 0 <= pid < 10:
                        step_ids.append(k)
                        is_ct_flags.append(False)
                        slot_ids.append(s)
                        pid_ids.append(pid)

        v_ego_grid = np.full((k_len, 10), np.nan, dtype=np.float32)
        q_ego_grid = np.full((k_len, 10), np.nan, dtype=np.float32)
        a_ego_grid = np.full((k_len, 10), np.nan, dtype=np.float32)

        with self._lock:
            was_training = self.critic.training
            self.critic.eval()
            try:
                with torch.no_grad():
                    # 1. Score V_team(s) from CT perspective across all K steps.
                    has_dual_v = hasattr(self.critic.v_net, "forward_all")
                    for start in range(0, k_len, bs):
                        end = min(k_len, start + bs)
                        ct_t = torch.from_numpy(
                            np.ascontiguousarray(ct_norm[start:end], dtype=np.float32)
                        ).to(device=dev, dtype=torch.float32)
                        ct_m = torch.from_numpy(
                            np.ascontiguousarray(ct_m_np[start:end], dtype=bool)
                        ).to(device=dev, dtype=torch.bool)
                        t_t = torch.from_numpy(
                            np.ascontiguousarray(t_norm[start:end], dtype=np.float32)
                        ).to(device=dev, dtype=torch.float32)
                        t_m = torch.from_numpy(
                            np.ascontiguousarray(t_m_np[start:end], dtype=bool)
                        ).to(device=dev, dtype=torch.bool)
                        g_t = torch.from_numpy(
                            np.ascontiguousarray(g_ct_norm[start:end], dtype=np.float32)
                        ).to(device=dev, dtype=torch.float32)
                        if has_dual_v:
                            v_logit, v_ret = self.critic.v_net.forward_all(
                                ct_t, ct_m, t_t, t_m, g_t
                            )
                            v_prob = torch.sigmoid(v_logit)
                            v_prob_parts.append(v_prob.detach().cpu().numpy())
                            v_ret_parts.append(v_ret.detach().cpu().numpy())
                        else:
                            v_prob = self.critic.value(ct_t, ct_m, t_t, t_m, g_t)
                            v_prob_parts.append(v_prob.detach().cpu().numpy())
                            v_ret_parts.append(v_prob.detach().cpu().numpy())

                    # 2. Score V_ego, Q_ego, and A_ego = Q_ego - V_ego for all alive player-steps.
                    n_rows = len(step_ids)
                    if n_rows > 0:
                        step_arr = np.asarray(step_ids, dtype=np.int64)
                        is_ct_arr = np.asarray(is_ct_flags, dtype=bool)
                        slot_arr = np.asarray(slot_ids, dtype=np.int64)
                        pid_arr = np.asarray(pid_ids, dtype=np.int64)

                        ct_pb = np.asarray(er.ct_actions["pitch_bin"], dtype=np.int64)
                        ct_yb = np.asarray(er.ct_actions["yaw_bin"], dtype=np.int64)
                        ct_btn = np.asarray(er.ct_actions["buttons"], dtype=np.float32)
                        ct_wc = np.asarray(er.ct_actions["weapon_class"], dtype=np.int64)
                        t_pb = np.asarray(er.t_actions["pitch_bin"], dtype=np.int64)
                        t_yb = np.asarray(er.t_actions["yaw_bin"], dtype=np.int64)
                        t_btn = np.asarray(er.t_actions["buttons"], dtype=np.float32)
                        t_wc = np.asarray(er.t_actions["weapon_class"], dtype=np.int64)

                        for start in range(0, n_rows, bs):
                            end = min(n_rows, start + bs)
                            st_b = step_arr[start:end]
                            ic_b = is_ct_arr[start:end]
                            sl_b = slot_arr[start:end]
                            pid_b = pid_arr[start:end]

                            own_np = np.where(
                                ic_b[:, None, None], ct_norm[st_b], t_norm[st_b]
                            ).astype(np.float32, copy=False)
                            own_m_np = np.where(ic_b[:, None], ct_m_np[st_b], t_m_np[st_b]).astype(
                                bool, copy=False
                            )
                            opp_np = np.where(
                                ic_b[:, None, None], t_norm[st_b], ct_norm[st_b]
                            ).astype(np.float32, copy=False)
                            opp_m_np = np.where(ic_b[:, None], t_m_np[st_b], ct_m_np[st_b]).astype(
                                bool, copy=False
                            )
                            glob_np = np.where(
                                ic_b[:, None], g_ct_norm[st_b], g_t_norm[st_b]
                            ).astype(np.float32, copy=False)

                            pb_np = np.where(ic_b, ct_pb[st_b, sl_b], t_pb[st_b, sl_b])
                            yb_np = np.where(ic_b, ct_yb[st_b, sl_b], t_yb[st_b, sl_b])
                            btn_np = np.where(ic_b[:, None], ct_btn[st_b, sl_b], t_btn[st_b, sl_b])
                            wc_np = np.where(ic_b, ct_wc[st_b, sl_b], t_wc[st_b, sl_b])

                            own_t = torch.from_numpy(np.ascontiguousarray(own_np)).to(
                                device=dev, dtype=torch.float32
                            )
                            own_m_t = torch.from_numpy(np.ascontiguousarray(own_m_np)).to(
                                device=dev, dtype=torch.bool
                            )
                            opp_t = torch.from_numpy(np.ascontiguousarray(opp_np)).to(
                                device=dev, dtype=torch.float32
                            )
                            opp_m_t = torch.from_numpy(np.ascontiguousarray(opp_m_np)).to(
                                device=dev, dtype=torch.bool
                            )
                            glob_t = torch.from_numpy(np.ascontiguousarray(glob_np)).to(
                                device=dev, dtype=torch.float32
                            )
                            slot_t = torch.from_numpy(np.ascontiguousarray(sl_b)).to(
                                device=dev, dtype=torch.long
                            )
                            ego_act_t = {
                                "pitch_bin": torch.from_numpy(np.ascontiguousarray(pb_np)).to(
                                    device=dev, dtype=torch.long
                                ),
                                "yaw_bin": torch.from_numpy(np.ascontiguousarray(yb_np)).to(
                                    device=dev, dtype=torch.long
                                ),
                                "buttons": torch.from_numpy(np.ascontiguousarray(btn_np)).to(
                                    device=dev, dtype=torch.float32
                                ),
                                "weapon_class": torch.from_numpy(np.ascontiguousarray(wc_np)).to(
                                    device=dev, dtype=torch.long
                                ),
                            }

                            v_e = self.critic.ego_value(
                                own_t, own_m_t, opp_t, opp_m_t, glob_t, slot_t
                            )
                            q1, q2 = self.critic.q_values(
                                own_t,
                                own_m_t,
                                opp_t,
                                opp_m_t,
                                glob_t,
                                slot_t,
                                ego_act_t,
                                use_target=self.advantage_use_target,
                            )
                            q_e = torch.minimum(q1, q2)
                            a_e = q_e - v_e

                            v_ego_grid[st_b, pid_b] = v_e.detach().cpu().numpy()
                            q_ego_grid[st_b, pid_b] = q_e.detach().cpu().numpy()
                            a_ego_grid[st_b, pid_b] = a_e.detach().cpu().numpy()
            finally:
                self.critic.train(was_training)

        v_team = np.concatenate(v_prob_parts, axis=0).astype(np.float32)
        v_team_ret = np.concatenate(v_ret_parts, axis=0).astype(np.float32)

        players_out: dict[str, dict[str, Any]] = {}
        time_sec_arr = (er.ticks.astype(np.float64) - float(er.round_freeze_end)) / float(
            DEMO_TICK_RATE
        )
        for pid in range(10):
            a_col = a_ego_grid[:, pid]
            finite_idx = np.flatnonzero(np.isfinite(a_col))
            if finite_idx.size == 0:
                continue
            vals = a_col[finite_idx]
            top_pos_order = finite_idx[np.argsort(vals)[::-1][:5]]
            top_neg_order = finite_idx[np.argsort(vals)[:5]]
            players_out[str(pid)] = {
                "v_ego": _clean_float_list(v_ego_grid[:, pid], digits=4),
                "q_ego": _clean_float_list(q_ego_grid[:, pid], digits=4),
                "a_ego": _clean_float_list(a_col, digits=4),
                "mean_a_ego": _clean_float(float(np.mean(vals)), digits=4),
                "max_a_ego": _clean_float(float(np.max(vals)), digits=4),
                "min_a_ego": _clean_float(float(np.min(vals)), digits=4),
                "top_pos_spikes": [
                    {
                        "step": int(idx),
                        "tick": int(er.ticks[idx]),
                        "time_sec": round(float(time_sec_arr[idx]), 2),
                        "a_ego": round(float(a_col[idx]), 4),
                    }
                    for idx in top_pos_order
                ],
                "top_neg_spikes": [
                    {
                        "step": int(idx),
                        "tick": int(er.ticks[idx]),
                        "time_sec": round(float(time_sec_arr[idx]), 2),
                        "a_ego": round(float(a_col[idx]), 4),
                    }
                    for idx in top_neg_order
                ],
            }

        finite_v = v_team[np.isfinite(v_team)]
        summary = {
            "mean_v_team": _clean_float(float(np.mean(finite_v)), digits=4)
            if finite_v.size
            else None,
            "start_v_team": _clean_float(float(v_team[0]), digits=4) if k_len else None,
            "end_v_team": _clean_float(float(v_team[-1]), digits=4) if k_len else None,
            "min_v_team": _clean_float(float(np.min(finite_v)), digits=4)
            if finite_v.size
            else None,
            "max_v_team": _clean_float(float(np.max(finite_v)), digits=4)
            if finite_v.size
            else None,
            "device": str(self.device),
            "memory_mb": {k: round(v, 1) for k, v in device_memory_mb(self.device).items()},
        }
        return {
            "provider_id": self.provider_id,
            "v_team": _clean_float_list(v_team, digits=4),
            "v_team_return": _clean_float_list(v_team_ret, digits=4),
            "players": players_out,
            "summary": summary,
        }


class RecordedReplayRolloutProvider:
    """Default Stage 1.5 rollout provider (replay-only placeholder for Stage 3c branching)."""

    provider_id: str = "recorded_replay"
    label: str = "Recorded Replay (Stage 1.5)"
    supports_branching: bool = False

    def capabilities(self) -> dict[str, Any]:
        return {
            "provider_id": self.provider_id,
            "label": self.label,
            "supports_branching": self.supports_branching,
            "modes": ["replay"],
            "note": "Attach a Stage 3c FactDiT RolloutProvider to enable Take Over / Branch Here.",
        }

    def branch(self, round_ctx: SandboxRoundContext, request: BranchRequest) -> dict[str, Any]:
        return {
            "status": "not_implemented",
            "provider_id": self.provider_id,
            "supports_branching": False,
            "match_id": round_ctx.match_id,
            "round_idx": int(round_ctx.raw_round.round_idx),
            "step": int(request.step),
            "message": (
                "Stage 1.5 runs in recorded replay mode. Register a Stage 3c RolloutProvider "
                "to run interactive Take Over / Branch Here rollouts."
            ),
        }


class SandboxProviderRegistry:
    """Registry for pluggable overlay and rollout providers."""

    def __init__(self) -> None:
        self._overlays: dict[str, OverlayProvider] = {}
        self._rollouts: dict[str, RolloutProvider] = {}

    def register_overlay(self, provider: OverlayProvider) -> None:
        self._overlays[provider.provider_id] = provider

    def register_rollout(self, provider: RolloutProvider) -> None:
        self._rollouts[provider.provider_id] = provider

    def get_overlay(self, provider_id: str) -> OverlayProvider:
        if provider_id not in self._overlays:
            raise KeyError(f"Unknown overlay provider: {provider_id!r}")
        return self._overlays[provider_id]

    def get_rollout(self, provider_id: str | None = None) -> RolloutProvider:
        if provider_id is not None:
            if provider_id not in self._rollouts:
                raise KeyError(f"Unknown rollout provider: {provider_id!r}")
            return self._rollouts[provider_id]
        # Prefer first provider supporting branching if any is registered.
        for prov in self._rollouts.values():
            if prov.supports_branching:
                return prov
        if not self._rollouts:
            raise KeyError("No rollout providers registered")
        return next(iter(self._rollouts.values()))

    def default_overlay_ids(self) -> list[str]:
        return [pid for pid, prov in self._overlays.items() if prov.enabled_by_default]

    def list_overlay_capabilities(self) -> list[dict[str, Any]]:
        return [prov.capabilities() for prov in self._overlays.values()]

    def list_rollout_capabilities(self) -> list[dict[str, Any]]:
        return [prov.capabilities() for prov in self._rollouts.values()]


class SandboxDataStore:
    """Discovers locally cached Parquet matches and builds LRU-cached round contexts."""

    def __init__(
        self,
        *,
        cache_dir: str | Path = ".cache/cs2",
        release: str = "1k",
        tick_stride: int = 4,
        max_cached_matches: int = 4,
        max_cached_rounds: int = 16,
    ) -> None:
        self.cache_dir = Path(cache_dir).resolve()
        self.release = str(release)
        self.tick_stride = int(tick_stride)
        self.max_cached_matches = max(1, int(max_cached_matches))
        self.max_cached_rounds = max(1, int(max_cached_rounds))

        self._lock = threading.Lock()
        self._matches_by_id: dict[str, MatchEntry] = {}
        self._match_order: list[str] = []
        self._match_rounds_cache: OrderedDict[str, list[EvalRoundData]] = OrderedDict()
        self._round_summary_cache: dict[str, list[dict[str, Any]]] = {}
        self._discover_cached_matches()

    def _load_metadata_df(self) -> pd.DataFrame | None:
        meta_matches = self.cache_dir / "metadata" / "matches.parquet"
        rel_matches = self.cache_dir / "releases" / self.release / "matches.parquet"
        if meta_matches.exists() and rel_matches.exists():
            df = pq.read_table(meta_matches).to_pandas()
            rel = pq.read_table(rel_matches).to_pandas()[["match_id", "split"]]
            return df.merge(rel, on="match_id", how="inner")
        try:
            hub = CounterStrikeHub(release=self.release, cache_dir=self.cache_dir)
            return hub.matches
        except Exception as exc:  # pragma: no cover - offline fallback
            logger.warning("Could not load metadata tables (%s); scanning cache directly.", exc)
            return None

    def _discover_cached_matches(self) -> None:
        entries: dict[str, MatchEntry] = {}
        meta_df = self._load_metadata_df()
        meta_lookup: dict[str, tuple[str, str]] = {}
        if meta_df is not None and not meta_df.empty:
            for row in meta_df[["match_id", "map", "split"]].itertuples(index=False):
                meta_lookup[str(row.match_id)] = (str(row.map), str(row.split))

        labels_root = self.cache_dir / "labels"
        if labels_root.exists():
            for map_dir in sorted(labels_root.glob("map=*")):
                map_name = map_dir.name.split("=", 1)[1]
                for match_dir in sorted(map_dir.glob("match=*")):
                    match_id = match_dir.name.split("=", 1)[1]
                    states_p = match_dir / "states.parquet"
                    actions_p = match_dir / "actions.parquet"
                    events_p = match_dir / "events.parquet"
                    if not (states_p.exists() and actions_p.exists() and events_p.exists()):
                        continue
                    vis_p = (
                        self.cache_dir
                        / "annotations"
                        / f"map={map_name}"
                        / f"match={match_id}"
                        / "visibility.parquet"
                    )
                    meta_map, split = meta_lookup.get(match_id, (map_name, "unknown"))
                    entries[match_id] = MatchEntry(
                        match_id=match_id,
                        map_name=meta_map or map_name,
                        split=split,
                        has_visibility=vis_p.exists(),
                        states_path=states_p,
                        actions_path=actions_p,
                        events_path=events_p,
                        visibility_path=vis_p if vis_p.exists() else None,
                    )

        split_rank = {"val": 0, "train": 1, "test": 2}
        ordered = sorted(
            entries.values(),
            key=lambda e: (split_rank.get(e.split, 3), e.map_name, e.match_id),
        )
        self._matches_by_id = {e.match_id: e for e in ordered}
        self._match_order = [e.match_id for e in ordered]

    def list_matches(
        self,
        *,
        split: str | None = None,
        map_name: str | None = None,
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for mid in self._match_order:
            entry = self._matches_by_id[mid]
            if split and split != "all" and entry.split != split:
                continue
            if map_name and map_name != "all" and entry.map_name != map_name:
                continue
            out.append(entry.to_dict())
        return out

    def get_match_entry(self, match_id: str) -> MatchEntry:
        if match_id not in self._matches_by_id:
            raise KeyError(f"Cached match not found: {match_id!r}")
        return self._matches_by_id[match_id]

    def list_rounds(self, match_id: str) -> list[dict[str, Any]]:
        entry = self.get_match_entry(match_id)
        with self._lock:
            cached = self._round_summary_cache.get(match_id)
            if cached is not None:
                return list(cached)

        events_df = pq.read_table(entry.events_path).to_pandas()
        live_rounds = extract_live_rounds(events_df)
        summaries: list[dict[str, Any]] = []
        for r in live_rounds:
            span = max(0, int(r.round_end) - int(r.round_freeze_end))
            n_steps = (span // self.tick_stride) + 1
            summaries.append(
                {
                    "round_idx": int(r.round_idx),
                    "winner": str(r.winner),
                    "reason": str(r.reason),
                    "round_freeze_end": int(r.round_freeze_end),
                    "round_end": int(r.round_end),
                    "duration_sec": round(span / float(DEMO_TICK_RATE), 2),
                    "n_steps": int(n_steps),
                }
            )
        with self._lock:
            self._round_summary_cache[match_id] = summaries
        return list(summaries)

    def _load_match_rounds(self, entry: MatchEntry) -> list[EvalRoundData]:
        with self._lock:
            if entry.match_id in self._match_rounds_cache:
                self._match_rounds_cache.move_to_end(entry.match_id)
                return self._match_rounds_cache[entry.match_id]

        states_table = _read_parquet_projected(entry.states_path, _STATE_PROJECTED_COLS)
        actions_table = _read_parquet_projected(entry.actions_path, _ACTION_PROJECTED_COLS)
        events_table = pq.read_table(entry.events_path)
        vis_table = (
            pq.read_table(entry.visibility_path)
            if entry.visibility_path is not None and entry.visibility_path.exists()
            else None
        )
        rounds = load_eval_round_data_from_tables(
            match_id=entry.match_id,
            map_name=entry.map_name,
            states_table=states_table,
            actions_table=actions_table,
            events_table=events_table,
            visibility_table=vis_table,
            norm_stats=None,
            mask_dead_players=False,
            config=TrajectoryBuildConfig(
                tick_stride=self.tick_stride,
                require_10_players=True,
                include_visibility=vis_table is not None,
            ),
        )
        with self._lock:
            self._match_rounds_cache[entry.match_id] = rounds
            self._match_rounds_cache.move_to_end(entry.match_id)
            while len(self._match_rounds_cache) > self.max_cached_matches:
                self._match_rounds_cache.popitem(last=False)
        return rounds

    def load_round_context(self, match_id: str, round_idx: int) -> SandboxRoundContext:
        entry = self.get_match_entry(match_id)
        rounds = self._load_match_rounds(entry)
        target = int(round_idx)
        for er in rounds:
            if int(er.round_idx) == target:
                return SandboxRoundContext(
                    match_id=entry.match_id,
                    map_name=entry.map_name,
                    split=entry.split,
                    has_visibility=entry.has_visibility,
                    tick_stride=self.tick_stride,
                    raw_round=er,
                )
        available = [int(r.round_idx) for r in rounds]
        raise KeyError(
            f"Round {target} not found in match {match_id!r} (available valid rounds: {available})"
        )


def _extract_timeline_events(
    events_df: pd.DataFrame,
    *,
    round_freeze_end: int,
    round_end: int,
    tick_stride: int,
    k_len: int,
) -> list[dict[str, Any]]:
    """Extract kill, hurt, bomb plant, defuse, and explosion markers aligned to 16 Hz steps."""
    if events_df is None or events_df.empty or k_len <= 0:
        return []

    wanted = {
        "player_death": "kill",
        "player_hurt": "hurt",
        "bomb_planted": "plant",
        "bomb_defused": "defuse",
        "bomb_exploded": "explode",
    }
    out: list[dict[str, Any]] = []
    ev_col = events_df.get("event")
    if ev_col is None:
        return []

    sub = events_df[ev_col.isin(wanted.keys())].sort_values("tick", kind="mergesort")
    for row in sub.itertuples(index=False):
        raw_tick = getattr(row, "tick", None)
        if raw_tick is None or not math.isfinite(float(raw_tick)):
            continue
        tk = int(raw_tick)
        if tk < round_freeze_end or tk > round_end:
            continue
        step = min(k_len - 1, max(0, (tk - round_freeze_end) // max(1, tick_stride)))
        ev_name = str(getattr(row, "event"))
        ev_type = wanted[ev_name]
        time_sec = round((tk - round_freeze_end) / float(DEMO_TICK_RATE), 2)

        def _opt_int(attr: str) -> int | None:
            v = getattr(row, attr, None)
            if v is None or (isinstance(v, float) and not math.isfinite(v)):
                return None
            try:
                return int(v)
            except (TypeError, ValueError):
                return None

        pid = _opt_int("player_id")
        aid = _opt_int("attacker_id")
        wid = _opt_int("weapon_id")
        dmg = _opt_int("dmg_health")
        hs_raw = getattr(row, "headshot", None)
        headshot = bool(hs_raw) if hs_raw is not None and not pd.isna(hs_raw) else False
        site_raw = getattr(row, "site", None)
        site = str(site_raw) if site_raw is not None and not pd.isna(site_raw) else None
        # Demos name sites "BombsiteA" / "BombsiteB"; keep just the letter, as on the HUD.
        if site is not None and site.lower().startswith("bombsite"):
            site = site[len("bombsite") :].strip() or None

        ex = _clean_float(getattr(row, "event_x", None), digits=1)
        ey = _clean_float(getattr(row, "event_y", None), digits=1)
        if ex is None or ey is None:
            ex = _clean_float(getattr(row, "player_x", None), digits=1)
            ey = _clean_float(getattr(row, "player_y", None), digits=1)

        out.append(
            {
                "type": ev_type,
                "event": ev_name,
                "step": int(step),
                "tick": int(tk),
                "time_sec": time_sec,
                "player_id": pid,
                "attacker_id": aid,
                "weapon_id": wid,
                "weapon_name": weapon_name(wid) if wid is not None else None,
                "dmg_health": dmg,
                "headshot": headshot,
                "site": site,
                "x": ex,
                "y": ey,
            }
        )
    return out


def _extract_dropped_bomb_coords(
    events_df: pd.DataFrame,
    *,
    ticks: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Track last known dropped-bomb `(x, y, z, valid)` across steps for uncarried, unplanted C4.

    `z` is NaN where the drop event carries no height.
    """
    k_len = len(ticks)
    bx = np.zeros(k_len, dtype=np.float32)
    by = np.zeros(k_len, dtype=np.float32)
    bz = np.full(k_len, np.nan, dtype=np.float32)
    bvalid = np.zeros(k_len, dtype=bool)
    if events_df is None or events_df.empty or "event" not in events_df.columns or k_len == 0:
        return bx, by, bz, bvalid

    sub = events_df[events_df["event"].isin(["bomb_dropped", "bomb_pickup", "bomb_planted"])]
    if sub.empty:
        return bx, by, bz, bvalid
    sub = sub.sort_values("tick", kind="mergesort")
    ev_ticks = sub["tick"].to_numpy(dtype=np.int64)
    ev_names = sub["event"].astype(str).tolist()
    px_col = (
        sub["player_x"].to_numpy(dtype=np.float64)
        if "player_x" in sub.columns
        else np.full(len(sub), np.nan)
    )
    py_col = (
        sub["player_y"].to_numpy(dtype=np.float64)
        if "player_y" in sub.columns
        else np.full(len(sub), np.nan)
    )
    pz_col = (
        sub["player_z"].to_numpy(dtype=np.float64)
        if "player_z" in sub.columns
        else np.full(len(sub), np.nan)
    )

    ptr = 0
    cur_valid = False
    cur_x = 0.0
    cur_y = 0.0
    cur_z = float("nan")
    for k in range(k_len):
        tk = int(ticks[k])
        while ptr < len(ev_ticks) and int(ev_ticks[ptr]) <= tk:
            nm = ev_names[ptr]
            if nm == "bomb_dropped" and math.isfinite(px_col[ptr]) and math.isfinite(py_col[ptr]):
                cur_x = float(px_col[ptr])
                cur_y = float(py_col[ptr])
                cur_z = float(pz_col[ptr])
                cur_valid = True
            elif nm in ("bomb_pickup", "bomb_planted"):
                cur_valid = False
            ptr += 1
        bx[k] = cur_x
        by[k] = cur_y
        bz[k] = cur_z
        bvalid[k] = cur_valid
    return bx, by, bz, bvalid


# Grenade effects shown in the viewer: (start event, end event, fallback duration in seconds).
_UTILITY_EVENTS: dict[str, tuple[str, str | None, float]] = {
    "smokegrenade_detonate": ("smoke", "smokegrenade_expired", 18.0),
    "inferno_startburn": ("fire", "inferno_expire", 7.0),
    "hegrenade_detonate": ("he", None, 0.5),
    "flashbang_detonate": ("flash", None, 0.5),
}


def _extract_utility(events_df: pd.DataFrame, *, ticks: np.ndarray) -> list[dict[str, Any]]:
    """Smoke, fire, HE and flash effects as `(kind, x, y, z, start_step, end_step)` intervals.

    Smokes and fires end at their matching expiry event (paired by `entity_id`); if that is
    missing, or for instantaneous HE/flash detonations, a fixed duration is used.
    """
    k_len = len(ticks)
    needed = {"event", "tick", "event_x", "event_y"}
    if events_df is None or events_df.empty or k_len == 0 or not needed <= set(events_df.columns):
        return []
    t0, t1 = int(ticks[0]), int(ticks[-1])
    names = events_df["event"].astype(str)
    end_names = {v[1] for v in _UTILITY_EVENTS.values() if v[1] is not None}
    sub = events_df[names.isin(set(_UTILITY_EVENTS) | end_names)].sort_values(
        "tick", kind="mergesort"
    )
    has_entity = "entity_id" in sub.columns
    has_z = "event_z" in sub.columns

    ends: dict[tuple[str, int], list[int]] = {}
    for row in sub.itertuples(index=False):
        name = str(row.event)
        if name in end_names and has_entity and not pd.isna(row.entity_id):
            ends.setdefault((name, int(row.entity_id)), []).append(int(row.tick))

    out: list[dict[str, Any]] = []
    for row in sub.itertuples(index=False):
        name = str(row.event)
        if name not in _UTILITY_EVENTS:
            continue
        tick = int(row.tick)
        x = _clean_float(row.event_x, digits=1)
        y = _clean_float(row.event_y, digits=1)
        if tick < t0 or tick > t1 or x is None or y is None:
            continue
        kind, end_name, fallback_sec = _UTILITY_EVENTS[name]
        end_tick = tick + int(round(fallback_sec * DEMO_TICK_RATE))
        if end_name is not None and has_entity and not pd.isna(row.entity_id):
            later = [t for t in ends.get((end_name, int(row.entity_id)), []) if t >= tick]
            if later:
                end_tick = min(later)
        out.append(
            {
                "kind": kind,
                "x": x,
                "y": y,
                "z": _clean_float(row.event_z, digits=1) if has_z else None,
                "start_step": int(np.searchsorted(ticks, tick, side="left")),
                "end_step": int(min(k_len - 1, np.searchsorted(ticks, end_tick, side="right") - 1)),
            }
        )
    return out


def _extract_shots(events_df: pd.DataFrame | None, *, ticks: np.ndarray) -> set[tuple[int, int]]:
    """`(step, player_id)` for every gunshot: `weapon_fire` with a firearm, mapped to the first
    sample at or after its tick. Knife swings and grenade throws are left out."""
    needed = {"event", "tick", "player_id", "weapon_id"}
    if (
        events_df is None
        or events_df.empty
        or not needed <= set(events_df.columns)
        or len(ticks) == 0
    ):
        return set()
    sub = events_df[events_df["event"] == "weapon_fire"]
    shots: set[tuple[int, int]] = set()
    for tick, pid, wid in zip(sub["tick"], sub["player_id"], sub["weapon_id"], strict=True):
        if pd.isna(tick) or pd.isna(pid) or pd.isna(wid) or int(wid) not in FIREARM_IDS:
            continue
        if not (ticks[0] <= int(tick) <= ticks[-1]):
            continue
        shots.add((int(np.searchsorted(ticks, int(tick), side="left")), int(pid)))
    return shots


def build_replay_payload(round_ctx: SandboxRoundContext) -> dict[str, Any]:
    """Serialize a `SandboxRoundContext` into a compact JSON-ready replay payload."""
    er = round_ctx.raw_round
    k_len = int(len(er.ticks))
    ct_f = er.ct_features_norm
    t_f = er.t_features_norm
    g_ct = er.global_ct_norm

    time_sec = np.round(
        (er.ticks.astype(np.float64) - float(er.round_freeze_end)) / float(DEMO_TICK_RATE), 3
    )

    # Roster metadata: map player_id (0..9) -> team ("CT"/"T") and slot (0..4) from first valid step.
    roster_map: dict[int, dict[str, Any]] = {}
    for k in range(k_len):
        for s in range(5):
            if er.ct_mask[k, s]:
                pid = int(er.ct_player_ids[k, s])
                if 0 <= pid < 10 and pid not in roster_map:
                    roster_map[pid] = {"player_id": pid, "team": "CT", "slot": s}
            if er.t_mask[k, s]:
                pid = int(er.t_player_ids[k, s])
                if 0 <= pid < 10 and pid not in roster_map:
                    roster_map[pid] = {"player_id": pid, "team": "T", "slot": s}
        if len(roster_map) == 10:
            break

    roster = sorted(roster_map.values(), key=lambda r: (0 if r["team"] == "CT" else 1, r["slot"]))

    # Feature indices for direct extraction from raw ct_features / t_features.
    i_px = _P_IDX["pos_x"]
    i_py = _P_IDX["pos_y"]
    i_pz = _P_IDX["pos_z"]
    i_hp = _P_IDX["health"]
    i_arm = _P_IDX["armor_value"]
    i_helm = _P_IDX["has_helmet"]
    i_def = _P_IDX["has_defuser"]
    i_bomb = _P_IDX["has_bomb"]
    i_bal = _P_IDX["balance"]
    i_fl = _P_IDX["flash_duration"]
    i_kills = _P_IDX["kills"]
    i_clip = _P_IDX["ammo_clip"]
    i_res = _P_IDX["ammo_reserve"]
    i_res_ok = _P_IDX["ammo_reserve_present"]
    i_scoped = _P_IDX["is_scoped"]
    i_duck = _P_IDX["duck_amount"]
    i_zoom = _P_IDX["zoom_level"]
    i_reload = _P_IDX["is_reloading"]

    ct_btn_mask = np.asarray(er.ct_actions["buttons_mask"], dtype=np.int64)
    t_btn_mask = np.asarray(er.t_actions["buttons_mask"], dtype=np.int64)

    drop_bx, drop_by, drop_bz, drop_bvalid = _extract_dropped_bomb_coords(
        er.events_df, ticks=er.ticks
    )
    shots = _extract_shots(er.events_df, ticks=er.ticks)

    xs_all: list[float] = []
    ys_all: list[float] = []
    frames: list[dict[str, Any]] = []

    for k in range(k_len):
        players_frame: list[dict[str, Any]] = []
        carrier_pos: tuple[float, float, float, int] | None = None
        alive_pids: set[int] = set()

        for team_name, feats, mask_row, alive_row, pids_row, btn_row in (
            ("CT", ct_f[k], er.ct_mask[k], er.ct_alive[k], er.ct_player_ids[k], ct_btn_mask[k]),
            ("T", t_f[k], er.t_mask[k], er.t_alive[k], er.t_player_ids[k], t_btn_mask[k]),
        ):
            for s in range(5):
                if not bool(mask_row[s]):
                    continue
                pid = int(pids_row[s])
                if not (0 <= pid < 10):
                    continue
                alive = bool(alive_row[s])
                if alive:
                    alive_pids.add(pid)
                px = float(feats[s, i_px])
                py = float(feats[s, i_py])
                pz = float(feats[s, i_pz])
                if math.isfinite(px) and math.isfinite(py) and (alive or (px != 0.0 or py != 0.0)):
                    xs_all.append(px)
                    ys_all.append(py)
                wid = int(er.active_weapon_id[k, pid])
                has_bomb = bool(feats[s, i_bomb] > 0.5)
                if has_bomb and alive:
                    carrier_pos = (px, py, pz, pid)
                ammo_res = int(round(float(feats[s, i_res]))) if feats[s, i_res_ok] > 0.5 else None
                players_frame.append(
                    {
                        "id": pid,
                        "team": team_name,
                        "slot": s,
                        "alive": alive,
                        "x": round(px, 1),
                        "y": round(py, 1),
                        "z": round(pz, 1),
                        "yaw": round(float(er.yaw[k, pid]), 1),
                        "pitch": round(float(er.pitch[k, pid]), 1),
                        "hp": int(round(float(feats[s, i_hp]))) if alive else 0,
                        "armor": int(round(float(feats[s, i_arm]))),
                        "helmet": bool(feats[s, i_helm] > 0.5),
                        "defuser": bool(feats[s, i_def] > 0.5),
                        "has_bomb": has_bomb,
                        "weapon_id": wid,
                        "weapon": weapon_name(wid),
                        "ammo_clip": int(round(float(feats[s, i_clip]))),
                        "ammo_reserve": ammo_res,
                        "scoped": bool(feats[s, i_scoped] > 0.5),
                        "duck": round(min(1.0, max(0.0, _clean_float(feats[s, i_duck]) or 0.0)), 2),
                        "zoom": int(round(_clean_float(feats[s, i_zoom]) or 0.0)),
                        "reloading": bool(feats[s, i_reload] > 0.5),
                        "balance": int(round(float(feats[s, i_bal]))),
                        "kills": int(round(float(feats[s, i_kills]))),
                        "flash": round(float(feats[s, i_fl]), 2),
                        "buttons": int(btn_row[s]),
                        "shot": (k, pid) in shots,
                    }
                )

        planted = bool(g_ct[k, _G_IDX["bomb_planted"]] > 0.5)
        tsp = float(g_ct[k, _G_IDX["time_since_plant_sec"]]) if planted else 0.0
        bomb_rem = round(max(0.0, CS2_BOMB_TIMER_SEC - tsp), 2) if planted else None
        site: str | None = None
        if planted:
            if g_ct[k, _G_IDX["bomb_site_a"]] > 0.5:
                site = "A"
            elif g_ct[k, _G_IDX["bomb_site_b"]] > 0.5:
                site = "B"
        bomb_x: float | None = None
        bomb_y: float | None = None
        bomb_z: float | None = None
        carrier_id: int | None = None
        if planted:
            bx = float(g_ct[k, _G_IDX["bomb_pos_x"]])
            by = float(g_ct[k, _G_IDX["bomb_pos_y"]])
            if math.isfinite(bx) and math.isfinite(by) and (bx != 0.0 or by != 0.0):
                bomb_x, bomb_y = round(bx, 1), round(by, 1)
                bomb_z = _clean_float(g_ct[k, _G_IDX["bomb_pos_z"]], digits=1)
                xs_all.append(bx)
                ys_all.append(by)
        elif carrier_pos is not None:
            bomb_x, bomb_y = round(carrier_pos[0], 1), round(carrier_pos[1], 1)
            bomb_z, carrier_id = round(carrier_pos[2], 1), carrier_pos[3]
        elif bool(drop_bvalid[k]):
            bomb_x, bomb_y = round(float(drop_bx[k]), 1), round(float(drop_by[k]), 1)
            bomb_z = _clean_float(drop_bz[k], digits=1)

        los_links: list[list[int]] = []
        if round_ctx.has_visibility and er.enemy_box_valid is not None:
            vis_mat = er.enemy_box_valid[k]
            src_idx, dst_idx = np.nonzero(vis_mat)
            for s_id, d_id in zip(src_idx.tolist(), dst_idx.tolist(), strict=True):
                if s_id in alive_pids and d_id in alive_pids:
                    los_links.append([int(s_id), int(d_id)])

        # Crosshair placement: angle to the closest on-screen enemy's head (None if none in view).
        by_id = {p["id"]: p for p in players_frame}
        seen_by: dict[int, list[int]] = {}
        for s_id, d_id in los_links:
            seen_by.setdefault(s_id, []).append(d_id)
        for p in players_frame:
            visible = [by_id[t] for t in seen_by.get(p["id"], []) if t in by_id]
            if p["alive"] and visible:
                err, tid = min((aim_error_deg(p, t), t["id"]) for t in visible)
                p["aim_err"] = round(err, 1)
                p["aim_target"] = tid
            else:
                p["aim_err"] = None
                p["aim_target"] = None

        frames.append(
            {
                "step": k,
                "tick": int(er.ticks[k]),
                "time_sec": float(time_sec[k]),
                "ct_alive": int(round(float(g_ct[k, _G_IDX["own_alive_count"]]))),
                "t_alive": int(round(float(g_ct[k, _G_IDX["opp_alive_count"]]))),
                "ct_score": int(round(float(g_ct[k, _G_IDX["own_score"]]))),
                "t_score": int(round(float(g_ct[k, _G_IDX["opp_score"]]))),
                "bomb": {
                    "planted": planted,
                    "time_since_plant_sec": round(tsp, 2) if planted else 0.0,
                    "time_remaining_sec": bomb_rem,
                    "site": site,
                    "x": bomb_x,
                    "y": bomb_y,
                    "z": bomb_z,
                    "carrier_id": carrier_id,
                },
                "players": players_frame,
                "los_links": los_links,
            }
        )

    if xs_all and ys_all:
        min_x, max_x = float(min(xs_all)), float(max(xs_all))
        min_y, max_y = float(min(ys_all)), float(max(ys_all))
        span = max(max_x - min_x, max_y - min_y, 800.0)
        pad = span * 0.10
        cx = 0.5 * (min_x + max_x)
        cy = 0.5 * (min_y + max_y)
        half = 0.5 * span + pad
        bounds = {
            "min_x": round(cx - half, 1),
            "max_x": round(cx + half, 1),
            "min_y": round(cy - half, 1),
            "max_y": round(cy + half, 1),
        }
    else:
        bounds = {"min_x": -2500.0, "max_x": 2500.0, "min_y": -2500.0, "max_y": 2500.0}

    events = _extract_timeline_events(
        er.events_df,
        round_freeze_end=int(er.round_freeze_end),
        round_end=int(er.round_end),
        tick_stride=round_ctx.tick_stride,
        k_len=k_len,
    )

    return {
        "match_id": er.match_id,
        "map": er.map_name,
        "split": round_ctx.split,
        "round_idx": int(er.round_idx),
        "winner": str(er.winner),
        "reason": str(er.reason),
        "ct_win": float(er.ct_win),
        "sample_hz": int(DEMO_TICK_RATE // max(1, round_ctx.tick_stride)),
        "tick_stride": int(round_ctx.tick_stride),
        "round_freeze_end": int(er.round_freeze_end),
        "round_end": int(er.round_end),
        "n_steps": k_len,
        "duration_sec": float(time_sec[-1]) if k_len else 0.0,
        "has_visibility": bool(round_ctx.has_visibility),
        "button_names": list(BUTTON_NAMES),
        "bounds": bounds,
        "roster": roster,
        "heuristic_score": _clean_float_list(er.heuristic_score, digits=3),
        "events": events,
        "utility": _extract_utility(er.events_df, ticks=er.ticks),
        "frames": frames,
    }


def _build_dreamed_rollout_provider(
    cfg: SandboxConfig,
    policy_overlay: Stage2PolicyOverlayProvider | None,
    map_assets: MapAssetStore | None = None,
) -> DreamedRolloutProvider:
    """Stage 3c provider: `factdit` when a world checkpoint is given, else the mock engine."""
    # Lazy: `cs2rl.env` imports this module (replay export), so a top-level import would cycle.
    from cs2rl.eval.sandbox_rollout import DreamedRolloutProvider

    backend = (
        "factdit" if cfg.world_checkpoint is not None else str(cfg.world_backend).strip().lower()
    )
    shared: dict[str, Any] = {
        "policy": policy_overlay.policy if policy_overlay is not None else None,
        "gpu_lock": policy_overlay.gpu_lock if policy_overlay is not None else None,
        "latents_dir": cfg.world_latents_dir,
        "allow_unsafe_pickle": cfg.world_allow_unsafe_pickle,
        "timeout_sec": cfg.rollout_timeout_sec,
        "map_assets": map_assets,
    }
    if backend == "mock":
        return DreamedRolloutProvider(backend="mock", **shared)
    if backend != "factdit":
        raise ValueError(f"world_backend must be 'mock' or 'factdit', got {cfg.world_backend!r}")
    if cfg.world_checkpoint is None:
        raise ValueError("world_backend='factdit' requires world_checkpoint")
    return DreamedRolloutProvider.from_world_checkpoint(
        cfg.world_checkpoint,
        world_config=cfg.world_config,
        vae_backend=cfg.world_vae,
        device=cfg.device,
        **shared,
    )


class SandboxService:
    """High-level coordinator for the Stage 1.5 sandbox API and pluggable providers."""

    def __init__(
        self,
        store: SandboxDataStore,
        registry: SandboxProviderRegistry,
        *,
        max_cached_payloads: int = 16,
        map_assets: MapAssetStore | None = None,
    ) -> None:
        self.store = store
        self.registry = registry
        self.map_assets = map_assets if map_assets is not None else MapAssetStore(None)
        self._max_cached_payloads = max(1, int(max_cached_payloads))
        self._lock = threading.Lock()
        self._payload_cache: OrderedDict[tuple[str, int, tuple[str, ...]], dict[str, Any]] = (
            OrderedDict()
        )

    @classmethod
    def from_config(cls, config: SandboxConfig | None = None) -> SandboxService:
        cfg = config or SandboxConfig()
        configure_mps_watermarks(cfg.mps_high, cfg.mps_low)
        store = SandboxDataStore(
            cache_dir=cfg.cache_dir,
            release=cfg.release,
            tick_stride=cfg.tick_stride,
            max_cached_matches=cfg.max_cached_matches,
            max_cached_rounds=cfg.max_cached_rounds,
        )
        registry = SandboxProviderRegistry()
        registry.register_rollout(RecordedReplayRolloutProvider())

        if cfg.checkpoint_path is not None:
            ckpt_p = Path(cfg.checkpoint_path)
            if ckpt_p.exists():
                critic_overlay = Stage1CriticOverlayProvider.from_checkpoint(
                    ckpt_p,
                    norm_stats_path=cfg.norm_stats_path,
                    device=cfg.device,
                    mps_high=cfg.mps_high,
                    mps_low=cfg.mps_low,
                    mask_dead_players=cfg.mask_dead_players,
                    advantage_use_target=cfg.advantage_use_target,
                    batch_size=cfg.batch_size,
                )
                registry.register_overlay(critic_overlay)
            else:
                logger.warning(
                    "Critic checkpoint not found at %s; running without critic overlay.", ckpt_p
                )

        policy_overlay: Stage2PolicyOverlayProvider | None = None
        if cfg.policy_checkpoint_path is not None:
            policy_p = Path(cfg.policy_checkpoint_path)
            if policy_p.exists():
                policy_overlay = Stage2PolicyOverlayProvider.from_checkpoint(
                    policy_p,
                    cache_dir=cfg.cache_dir,
                    result_dir=cfg.policy_result_dir,
                    device=cfg.device,
                    mps_high=cfg.mps_high,
                    mps_low=cfg.mps_low,
                )
                registry.register_overlay(policy_overlay)
            else:
                logger.warning(
                    "Policy checkpoint not found at %s; running without Stage 2 policy overlay.",
                    policy_p,
                )

        map_assets = MapAssetStore.discover(cfg.map_assets_dir)
        if not map_assets.available:
            logger.warning(
                "No map assets found; radar underlay and 3D view are disabled. "
                "Run `uvx awpy get` or pass --map-assets-dir."
            )

        if cfg.rollout_enabled:
            registry.register_rollout(
                _build_dreamed_rollout_provider(cfg, policy_overlay, map_assets=map_assets)
            )

        return cls(
            store,
            registry,
            max_cached_payloads=cfg.max_cached_rounds,
            map_assets=map_assets,
        )

    def capabilities(self) -> dict[str, Any]:
        matches = self.store.list_matches()
        splits = sorted({m["split"] for m in matches})
        maps = sorted({m["map"] for m in matches})
        return {
            "stage": "1.5",
            "title": "CS2RL Interactive Replay & Telemetry Inspector",
            "release": self.store.release,
            "cache_dir": str(self.store.cache_dir),
            "sample_hz": int(DEMO_TICK_RATE // max(1, self.store.tick_stride)),
            "n_cached_matches": len(matches),
            "splits": splits,
            "maps": maps,
            "overlay_providers": self.registry.list_overlay_capabilities(),
            "rollout_providers": self.registry.list_rollout_capabilities(),
            "device": str(pick_device(None)),
            "map_assets": {
                "available": self.map_assets.available,
                "root": str(self.map_assets.root) if self.map_assets.root is not None else None,
                "maps": self.map_assets.list_maps(),
            },
        }

    def list_matches(
        self,
        *,
        split: str | None = None,
        map_name: str | None = None,
    ) -> list[dict[str, Any]]:
        return self.store.list_matches(split=split, map_name=map_name)

    def list_rounds(self, match_id: str) -> list[dict[str, Any]]:
        return self.store.list_rounds(match_id)

    def get_round_payload(
        self,
        match_id: str,
        round_idx: int,
        *,
        overlay_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        req_overlays = (
            tuple(overlay_ids)
            if overlay_ids is not None
            else tuple(self.registry.default_overlay_ids())
        )
        cache_key = (match_id, int(round_idx), req_overlays)
        with self._lock:
            cached = self._payload_cache.get(cache_key)
            if cached is not None:
                self._payload_cache.move_to_end(cache_key)
                return cached

        round_ctx = self.store.load_round_context(match_id, int(round_idx))
        replay = build_replay_payload(round_ctx)
        overlays: dict[str, Any] = {}
        for oid in req_overlays:
            prov = self.registry.get_overlay(oid)
            overlays[oid] = prov.compute(round_ctx)

        payload = _sanitize_json(
            {
                "replay": replay,
                "overlays": overlays,
                "rollout": {
                    "active_provider": self.registry.get_rollout().provider_id,
                    "supports_branching": self.registry.get_rollout().supports_branching,
                },
            }
        )
        # Never cache while an overlay is still computing, so a reload picks up the finished data.
        if not any(
            isinstance(res, dict) and res.get("status") == "pending" for res in overlays.values()
        ):
            with self._lock:
                self._payload_cache[cache_key] = payload
                self._payload_cache.move_to_end(cache_key)
                while len(self._payload_cache) > self._max_cached_payloads:
                    self._payload_cache.popitem(last=False)
        return payload

    def get_overlay_result(self, match_id: str, round_idx: int, overlay_id: str) -> dict[str, Any]:
        """Current `compute()` result of one overlay; raises `KeyError` for unknown overlay/round."""
        provider = self.registry.get_overlay(overlay_id)
        round_ctx = self.store.load_round_context(match_id, int(round_idx))
        return _sanitize_json(provider.compute(round_ctx))

    def branch_rollout(self, request: BranchRequest) -> dict[str, Any]:
        round_ctx = self.store.load_round_context(request.match_id, int(request.round_idx))
        provider = self.registry.get_rollout(request.provider_id)
        return _sanitize_json(provider.branch(round_ctx, request))


_MAX_POST_BYTES = 64 * 1024


class SandboxHTTPServer(ThreadingHTTPServer):
    """Threaded HTTP server carrying a `SandboxService` instance."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        service: SandboxService,
    ) -> None:
        self.service = service
        self.html_bytes = render_sandbox_html().encode("utf-8")
        super().__init__(server_address, _SandboxRequestHandler)


class _SandboxRequestHandler(BaseHTTPRequestHandler):
    server: SandboxHTTPServer
    # Bound socket reads so a stalled or half-open client cannot pin a worker thread forever.
    timeout = 30

    def log_message(self, format: str, *args: Any) -> None:
        logger.debug("HTTP %s - " + format, self.address_string(), *args)

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        raw = json.dumps(_sanitize_json(payload), allow_nan=False, separators=(",", ":")).encode(
            "utf-8"
        )
        accept_enc = self.headers.get("Accept-Encoding", "")
        use_gzip = "gzip" in accept_enc and len(raw) >= 1024
        body = gzip.compress(raw, compresslevel=4) if use_gzip else raw
        self.send_response(int(status))
        self.send_header("Content-Type", "application/json; charset=utf-8")
        if use_gzip:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, raw: bytes) -> None:
        self.send_response(int(HTTPStatus.OK))
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_bytes(
        self,
        raw: bytes,
        content_type: str,
        *,
        compress: bool = False,
        gzipped: bytes | None = None,
        max_age: int = 3600,
    ) -> None:
        """Send a binary body; `gzipped` is an already-compressed copy to use when accepted."""
        compress = compress or gzipped is not None
        use_gzip = compress and "gzip" in self.headers.get("Accept-Encoding", "")
        if not use_gzip:
            body = raw
        elif gzipped is not None:
            body = gzipped
        else:
            body = gzip.compress(raw, compresslevel=1)
        self.send_response(int(HTTPStatus.OK))
        self.send_header("Content-Type", content_type)
        if compress:
            self.send_header("Vary", "Accept-Encoding")
        if use_gzip:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", f"private, max-age={int(max_age)}")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        qs = parse_qs(parsed.query)
        svc = self.server.service

        try:
            if path == "/" or path == "/index.html":
                self._send_html(self.server.html_bytes)
                return

            if path == "/api/capabilities":
                self._send_json(HTTPStatus.OK, svc.capabilities())
                return

            if path == "/api/matches":
                split = qs.get("split", [None])[0]
                map_name = qs.get("map", [None])[0]
                self._send_json(
                    HTTPStatus.OK,
                    {"matches": svc.list_matches(split=split, map_name=map_name)},
                )
                return

            parts = [unquote(p) for p in path.split("/") if p]
            if len(parts) >= 3 and parts[0] == "api" and parts[1] == "maps":
                assets = svc.map_assets
                if len(parts) == 3:
                    self._send_json(HTTPStatus.OK, assets.describe(parts[2]))
                    return
                if len(parts) == 4 and parts[3] == "mesh":
                    self._send_bytes(
                        assets.mesh_bytes(parts[2]),
                        "application/octet-stream",
                        gzipped=assets.mesh_gzip(parts[2]),
                    )
                    return
                if len(parts) == 5 and parts[3] == "radar":
                    self._send_bytes(assets.radar_png(parts[2], parts[4]), "image/png")
                    return

            if (
                len(parts) == 4
                and parts[0] == "api"
                and parts[1] == "matches"
                and parts[3] == "rounds"
            ):
                match_id = parts[2]
                self._send_json(
                    HTTPStatus.OK,
                    {"match_id": match_id, "rounds": svc.list_rounds(match_id)},
                )
                return

            if (
                len(parts) == 5
                and parts[0] == "api"
                and parts[1] == "matches"
                and parts[3] == "rounds"
            ):
                match_id = parts[2]
                round_idx = int(parts[4])
                overlays_param = qs.get("overlays", [None])[0]
                if overlays_param is None:
                    overlay_ids = None
                elif overlays_param.strip() == "":
                    overlay_ids = []
                else:
                    overlay_ids = [s.strip() for s in overlays_param.split(",") if s.strip()]
                payload = svc.get_round_payload(match_id, round_idx, overlay_ids=overlay_ids)
                self._send_json(HTTPStatus.OK, payload)
                return

            if (
                len(parts) == 7
                and parts[0] == "api"
                and parts[1] == "matches"
                and parts[3] == "rounds"
                and parts[5] == "overlays"
            ):
                self._send_json(
                    HTTPStatus.OK,
                    svc.get_overlay_result(parts[2], int(parts[4]), parts[6]),
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {path}"})
        except MapAssetError as exc:
            # A broken file on the server is not the client's fault.
            logger.error("Map asset error serving GET %s: %s", self.path, exc)
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
        except KeyError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except Exception as exc:  # pragma: no cover - defensive HTTP handler
            logger.exception("Unhandled error serving GET %s", self.path)
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        svc = self.server.service

        try:
            if path != "/api/rollout/branch":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {path}"})
                return

            length = int(self.headers.get("Content-Length", "0"))
            if length > _MAX_POST_BYTES:
                raise ValueError(f"Request body exceeds {_MAX_POST_BYTES} bytes")
            body = self.rfile.read(length) if length > 0 else b"{}"
            data = json.loads(body.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object")

            req = BranchRequest(
                match_id=str(data["match_id"]),
                round_idx=int(data["round_idx"]),
                step=int(data.get("step", 0)),
                player_id=int(data["player_id"]) if data.get("player_id") is not None else None,
                controller=str(data.get("controller", "replay")),
                horizon_steps=int(data.get("horizon_steps", 80)),
                provider_id=str(data["provider_id"]) if data.get("provider_id") else None,
                extra=dict(data.get("extra", {}) or {}),
            )
            res = svc.branch_rollout(req)
            status = (
                HTTPStatus.NOT_IMPLEMENTED
                if res.get("status") == "not_implemented"
                else HTTPStatus.OK
            )
            self._send_json(status, res)
        except KeyError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Missing or unknown key: {exc}"})
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except Exception as exc:  # pragma: no cover - defensive HTTP handler
            logger.exception("Unhandled error serving POST %s", self.path)
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})


def create_sandbox_server(
    service: SandboxService,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> SandboxHTTPServer:
    """Create a `SandboxHTTPServer` bound to `(host, port)`."""
    return SandboxHTTPServer((host, int(port)), service)


__all__ = [
    "BranchRequest",
    "CS2_BOMB_TIMER_SEC",
    "MatchEntry",
    "OverlayProvider",
    "RecordedReplayRolloutProvider",
    "RolloutProvider",
    "SandboxConfig",
    "SandboxDataStore",
    "SandboxHTTPServer",
    "SandboxProviderRegistry",
    "SandboxRoundContext",
    "SandboxService",
    "Stage1CriticOverlayProvider",
    "WEAPON_ID_NAMES",
    "build_replay_payload",
    "create_sandbox_server",
    "weapon_name",
]
