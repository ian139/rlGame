"""Viewer-compatible replay recording and JSON exporter for `DreamedCS2Env` episodes.

Converts recorded `DreamedCS2Env` trajectories (telemetry, ego actions, rewards,
termination/truncation, and latent-drift diagnostics) into the Stage 1.5 viewer's
round payload schema (`{"replay": ..., "overlays": ..., "rollout": ..., "dreamed": ...}`).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cs2rl.data.schema import BUTTON_INDEX, BUTTON_NAMES, DEMO_TICK_RATE, NUM_BUTTONS
from cs2rl.env.dreamed_env import BotPolicy, DreamedCS2Env
from cs2rl.env.engine import default_team_mask_is_ct
from cs2rl.env.reward import REWARD_TERM_NAMES, zero_reward_terms
from cs2rl.eval.sandbox import CS2_BOMB_TIMER_SEC, weapon_name
from cs2rl.models.action_space import CANONICAL_WEAPON_IDS


def sanitize_json(obj: Any) -> Any:
    """Recursively convert NumPy/PyTorch values into strict JSON-serializable Python types."""
    if isinstance(obj, Mapping):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if torch.is_tensor(obj):
        return sanitize_json(obj.detach().cpu().tolist())
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    return obj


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


def _buttons_to_bitmask(buttons: Any) -> int:
    """Pack a 12-element binary vector (or integer bitmask) into a uint16 button bitmask."""
    if buttons is None:
        return 0
    if isinstance(buttons, (int, np.integer)):
        return int(buttons)
    arr = np.asarray(buttons, dtype=np.float32).reshape(-1)
    mask = 0
    for idx in range(min(NUM_BUTTONS, int(arr.size))):
        if float(arr[idx]) >= 0.5:
            mask |= 1 << idx
    return mask


def _weapon_id_from_class(weapon_class: Any, *, is_ct: bool) -> int:
    default_wid = 16 if is_ct else 7  # M4A4 for CT, AK-47 for T
    if weapon_class is None:
        return default_wid
    try:
        cls_idx = int(weapon_class)
    except (TypeError, ValueError):
        return default_wid
    if 0 < cls_idx < len(CANONICAL_WEAPON_IDS):
        wid = int(CANONICAL_WEAPON_IDS[cls_idx])
        return wid if wid > 0 else default_wid
    return default_wid


def _copy_telemetry(telemetry: Mapping[str, Any]) -> dict[str, Any]:
    copied: dict[str, Any] = {}
    for k, v in telemetry.items():
        if isinstance(v, np.ndarray):
            copied[str(k)] = v.copy()
        elif torch.is_tensor(v):
            copied[str(k)] = v.detach().cpu().numpy().copy()
        else:
            copied[str(k)] = v
    return copied


def _copy_action(action: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if action is None:
        return None
    return sanitize_json(dict(action))


@dataclass(frozen=True)
class RecordedStep:
    """One recorded state transition (or initial reset frame at `step=0`) of a dreamed episode."""

    step: int
    telemetry: dict[str, Any]
    action: dict[str, Any] | None = None
    reward: float = 0.0
    reward_terms: dict[str, float] = field(default_factory=zero_reward_terms)
    terminated: bool = False
    truncated: bool = False
    termination_reason: str | None = None
    truncation_reason: str | None = None
    latent_rms: float = 0.0
    is_finite: bool = True


def _resolve_winner_and_reason(
    steps: Sequence[RecordedStep],
    *,
    ego_team: str,
    episode_summary: Mapping[str, Any] | None,
) -> tuple[str, str, float]:
    if not steps:
        return "unknown", "empty", 0.5

    last = steps[-1]
    term_reason = last.termination_reason
    trunc_reason = last.truncation_reason
    reason = term_reason or trunc_reason or "in_progress"

    ego_t = str(ego_team).strip().upper()
    opp_t = "T" if ego_t == "CT" else "CT"

    winner = ""
    raw_winner = last.telemetry.get("winner")
    if raw_winner is not None:
        cand = str(raw_winner).strip().upper()
        if cand in ("CT", "T"):
            winner = cand

    if not winner:
        if term_reason == "ego_death":
            winner = opp_t
        elif term_reason == "enemies_eliminated":
            winner = ego_t
        elif term_reason == "objective_resolved":
            if episode_summary is not None and "objective_completed" in episode_summary:
                winner = ego_t if bool(episode_summary["objective_completed"]) else opp_t
            else:
                winner = "unknown"
        else:
            winner = "unknown"

    if winner == "CT":
        ct_win = 1.0
    elif winner == "T":
        ct_win = 0.0
    else:
        ct_win = 0.5
    return winner, reason, ct_win


def build_dreamed_replay_payload(
    steps: Sequence[RecordedStep],
    *,
    map_name: str,
    ego_slot: int,
    ego_team: str,
    step_hz: int = 8,
    match_id: str | None = None,
    round_idx: int = 0,
    seed: int | None = None,
    session_id: str | None = None,
    backend: str = "mock",
    action_mode: str = "discrete",
    observation_mode: str = "rgb+telemetry",
    episode_summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert recorded `DreamedCS2Env` steps into a Stage 1.5 viewer-compatible round payload.

    Returns a sanitized JSON-ready dict with top-level keys:
    - `replay`: matches `cs2rl.eval.sandbox.build_replay_payload` schema (plus `ego` metadata)
    - `overlays`: `{}` (compatible with Stage 1.5 viewer)
    - `rollout`: provider descriptor (`active_provider="dreamed_env"`)
    - `dreamed`: dreamed-episode reward, action, termination, and latent-drift summary
    """
    eff_hz = max(1, int(step_hz))
    tick_stride = max(1, int(DEMO_TICK_RATE // eff_hz))
    eff_ego_slot = int(ego_slot)
    eff_ego_team = str(ego_team).strip().upper()
    eff_match_id = match_id or (f"dreamed_{session_id}" if session_id else "dreamed_episode")

    k_len = len(steps)

    # Determine canonical 5v5 team mask from first step (or default).
    if k_len > 0 and steps[0].telemetry.get("is_ct") is not None:
        is_ct_arr = np.asarray(steps[0].telemetry["is_ct"], dtype=bool).reshape(-1)
        if is_ct_arr.size < 10:
            is_ct_arr = default_team_mask_is_ct(eff_ego_slot, eff_ego_team, num_players=10)
    else:
        is_ct_arr = default_team_mask_is_ct(eff_ego_slot, eff_ego_team, num_players=10)

    # Map player_id (0..9) -> (team, team_slot 0..4) for Stage 1.5 viewer roster.
    ct_counter = 0
    t_counter = 0
    player_meta: dict[int, tuple[str, int]] = {}
    for pid in range(10):
        if bool(is_ct_arr[pid]):
            player_meta[pid] = ("CT", ct_counter)
            ct_counter += 1
        else:
            player_meta[pid] = ("T", t_counter)
            t_counter += 1

    roster = sorted(
        [
            {"player_id": pid, "team": team, "slot": slot}
            for pid, (team, slot) in player_meta.items()
        ],
        key=lambda r: (0 if r["team"] == "CT" else 1, r["slot"]),
    )

    ego_team_name, ego_team_slot = player_meta.get(eff_ego_slot, (eff_ego_team, 0))
    ego_meta = {
        "player_id": eff_ego_slot,
        "team": ego_team_name,
        "slot": ego_team_slot,
    }

    xs_all: list[float] = []
    ys_all: list[float] = []
    frames: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    heuristic_score: list[float] = []

    rewards_trace: list[float] = []
    cum_returns_trace: list[float] = []
    actions_trace: list[dict[str, Any] | None] = []
    latent_rms_trace: list[float | None] = []
    reward_terms_total: dict[str, float] = zero_reward_terms()

    cum_return = 0.0
    ego_kills_running = 0
    prev_alive: np.ndarray | None = None
    prev_bomb_planted = False
    plant_step: int | None = None
    ego_weapon_id = _weapon_id_from_class(None, is_ct=(ego_team_name == "CT"))

    idx_fire = BUTTON_INDEX["fire"]
    idx_duck = BUTTON_INDEX["duck"]
    idx_rightclick = BUTTON_INDEX["rightclick"]
    idx_reload = BUTTON_INDEX["reload"]

    for frame_idx, rec in enumerate(steps):
        tel = rec.telemetry
        tick = frame_idx * tick_stride
        time_sec = round(float(frame_idx) / float(eff_hz), 3)

        alive_arr = np.asarray(tel.get("alive", np.ones(10, dtype=bool)), dtype=bool).reshape(-1)
        if alive_arr.size < 10:
            padded = np.zeros(10, dtype=bool)
            padded[: alive_arr.size] = alive_arr
            alive_arr = padded

        pos_arr = np.asarray(
            tel.get("player_positions", np.zeros((10, 3), dtype=np.float32)),
            dtype=np.float32,
        )
        if pos_arr.shape != (10, 3):
            pos_arr = np.zeros((10, 3), dtype=np.float32)

        hp_arr = np.asarray(
            tel.get("player_hp", np.where(alive_arr, 100.0, 0.0)),
            dtype=np.float32,
        ).reshape(-1)
        if hp_arr.size < 10:
            hp_pad = np.zeros(10, dtype=np.float32)
            hp_pad[: hp_arr.size] = hp_arr
            hp_arr = hp_pad

        yaw_arr = np.asarray(tel.get("yaw", np.zeros(10, dtype=np.float32)), dtype=np.float32).reshape(-1)
        pitch_arr = np.asarray(
            tel.get("pitch", np.zeros(10, dtype=np.float32)), dtype=np.float32
        ).reshape(-1)

        bomb_planted = bool(tel.get("bomb_planted", False))
        bomb_exploded = bool(tel.get("bomb_exploded", False))
        bomb_coords = np.asarray(
            tel.get("bomb_coords", np.zeros(3, dtype=np.float32)),
            dtype=np.float32,
        ).reshape(-1)

        if bomb_planted and not prev_bomb_planted:
            plant_step = frame_idx
            bx_ev = _clean_float(bomb_coords[0], digits=1) if bomb_coords.size >= 2 else None
            by_ev = _clean_float(bomb_coords[1], digits=1) if bomb_coords.size >= 2 else None
            events.append(
                {
                    "type": "bomb",
                    "event": "bomb_planted",
                    "step": frame_idx,
                    "tick": tick,
                    "time_sec": round(time_sec, 2),
                    "player_id": None,
                    "attacker_id": None,
                    "weapon_id": 49,
                    "weapon_name": weapon_name(49),
                    "dmg_health": None,
                    "headshot": False,
                    "site": None,
                    "x": bx_ev,
                    "y": by_ev,
                }
            )
        elif prev_bomb_planted and (not bomb_planted or bomb_exploded):
            ev_name = "bomb_exploded" if bomb_exploded else "bomb_defused"
            bx_ev = _clean_float(bomb_coords[0], digits=1) if bomb_coords.size >= 2 else None
            by_ev = _clean_float(bomb_coords[1], digits=1) if bomb_coords.size >= 2 else None
            events.append(
                {
                    "type": "bomb",
                    "event": ev_name,
                    "step": frame_idx,
                    "tick": tick,
                    "time_sec": round(time_sec, 2),
                    "player_id": None,
                    "attacker_id": None,
                    "weapon_id": 49,
                    "weapon_name": weapon_name(49),
                    "dmg_health": None,
                    "headshot": False,
                    "site": None,
                    "x": bx_ev,
                    "y": by_ev,
                }
            )
            plant_step = None

        # Detect kills from alive transitions.
        if prev_alive is not None:
            for pid in range(10):
                if bool(prev_alive[pid]) and not bool(alive_arr[pid]):
                    is_enemy_of_ego = bool(is_ct_arr[pid]) != (ego_team_name == "CT")
                    if is_enemy_of_ego:
                        ego_kills_running += 1
                    px_k = _clean_float(pos_arr[pid, 0], digits=1)
                    py_k = _clean_float(pos_arr[pid, 1], digits=1)
                    events.append(
                        {
                            "type": "kill",
                            "event": "player_death",
                            "step": frame_idx,
                            "tick": tick,
                            "time_sec": round(time_sec, 2),
                            "player_id": pid,
                            "attacker_id": eff_ego_slot if is_enemy_of_ego else None,
                            "weapon_id": ego_weapon_id if is_enemy_of_ego else None,
                            "weapon_name": weapon_name(ego_weapon_id) if is_enemy_of_ego else None,
                            "dmg_health": None,
                            "headshot": False,
                            "site": None,
                            "x": px_k,
                            "y": py_k,
                        }
                    )

        # Extract ego action bitmask & weapon selection for this frame.
        ego_btn_mask = 0
        if rec.action is not None:
            ego_btn_mask = _buttons_to_bitmask(rec.action.get("buttons"))
            if rec.action.get("weapon_class") is not None and int(rec.action["weapon_class"]) > 0:
                ego_weapon_id = _weapon_id_from_class(
                    rec.action.get("weapon_class"),
                    is_ct=(ego_team_name == "CT"),
                )

        players_frame: list[dict[str, Any]] = []
        ct_alive_cnt = 0
        t_alive_cnt = 0

        for pid in range(10):
            team_name, team_slot = player_meta[pid]
            alive = bool(alive_arr[pid])
            if alive:
                if team_name == "CT":
                    ct_alive_cnt += 1
                else:
                    t_alive_cnt += 1

            px = _clean_float(pos_arr[pid, 0], digits=1)
            py = _clean_float(pos_arr[pid, 1], digits=1)
            pz = _clean_float(pos_arr[pid, 2], digits=1)
            px_val = px if px is not None else 0.0
            py_val = py if py is not None else 0.0
            pz_val = pz if pz is not None else 0.0

            if alive or (px_val != 0.0 or py_val != 0.0):
                xs_all.append(px_val)
                ys_all.append(py_val)

            yaw_val = _clean_float(yaw_arr[pid], digits=1) if pid < yaw_arr.size else 0.0
            pitch_val = _clean_float(pitch_arr[pid], digits=1) if pid < pitch_arr.size else 0.0
            hp_clean = _clean_float(hp_arr[pid])
            hp_int = int(round(max(0.0, min(100.0, hp_clean)))) if (alive and hp_clean is not None) else 0

            is_ego = pid == eff_ego_slot
            btn_mask = ego_btn_mask if is_ego else 0
            wid = ego_weapon_id if is_ego else _weapon_id_from_class(None, is_ct=(team_name == "CT"))

            players_frame.append(
                {
                    "id": pid,
                    "team": team_name,
                    "slot": team_slot,
                    "alive": alive,
                    "x": px_val,
                    "y": py_val,
                    "z": pz_val,
                    "yaw": yaw_val if yaw_val is not None else 0.0,
                    "pitch": pitch_val if pitch_val is not None else 0.0,
                    "hp": hp_int,
                    "armor": 100 if alive else 0,
                    "helmet": alive,
                    "defuser": bool(team_name == "CT" and alive),
                    "has_bomb": False,
                    "weapon_id": wid,
                    "weapon": weapon_name(wid),
                    "ammo_clip": 30 if alive else 0,
                    "ammo_reserve": 90 if alive else 0,
                    "scoped": bool(btn_mask & (1 << idx_rightclick)),
                    "duck": 1.0 if bool(btn_mask & (1 << idx_duck)) else 0.0,
                    "zoom": 1 if bool(btn_mask & (1 << idx_rightclick)) else 0,
                    "reloading": bool(btn_mask & (1 << idx_reload)),
                    "balance": 0,
                    "kills": ego_kills_running if is_ego else 0,
                    "flash": 0.0,
                    "buttons": btn_mask,
                    "shot": bool(btn_mask & (1 << idx_fire)),
                    "aim_err": None,
                    "aim_target": None,
                }
            )

        tsp = (
            round(float(frame_idx - plant_step) / float(eff_hz), 2)
            if (bomb_planted and plant_step is not None)
            else 0.0
        )
        bomb_rem = round(max(0.0, CS2_BOMB_TIMER_SEC - tsp), 2) if bomb_planted else None
        bomb_x: float | None = None
        bomb_y: float | None = None
        bomb_z: float | None = None
        if bomb_planted and bomb_coords.size >= 3:
            bx = _clean_float(bomb_coords[0], digits=1)
            by = _clean_float(bomb_coords[1], digits=1)
            bz = _clean_float(bomb_coords[2], digits=1)
            if bx is not None and by is not None:
                bomb_x, bomb_y, bomb_z = bx, by, bz
                xs_all.append(bx)
                ys_all.append(by)

        frames.append(
            {
                "step": frame_idx,
                "tick": tick,
                "time_sec": time_sec,
                "ct_alive": ct_alive_cnt,
                "t_alive": t_alive_cnt,
                "ct_score": 0,
                "t_score": 0,
                "bomb": {
                    "planted": bomb_planted,
                    "time_since_plant_sec": tsp,
                    "time_remaining_sec": bomb_rem,
                    "site": None,
                    "x": bomb_x,
                    "y": bomb_y,
                    "z": bomb_z,
                    "carrier_id": None,
                },
                "players": players_frame,
                "los_links": [],
            }
        )

        step_reward = float(rec.reward) if math.isfinite(float(rec.reward)) else 0.0
        cum_return += step_reward
        rewards_trace.append(round(step_reward, 6))
        cum_returns_trace.append(round(cum_return, 6))
        heuristic_score.append(round(cum_return, 3))
        actions_trace.append(rec.action)
        latent_rms_trace.append(_clean_float(rec.latent_rms, digits=4))
        for term_name in REWARD_TERM_NAMES:
            val = float(rec.reward_terms.get(term_name, 0.0))
            if math.isfinite(val):
                reward_terms_total[term_name] += val

        prev_alive = alive_arr.copy()
        prev_bomb_planted = bomb_planted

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

    winner, reason, ct_win = _resolve_winner_and_reason(
        steps,
        ego_team=ego_team_name,
        episode_summary=episode_summary,
    )

    last_step = steps[-1] if steps else None
    terminated = bool(last_step.terminated) if last_step is not None else False
    truncated = bool(last_step.truncated) if last_step is not None else False
    termination_reason = last_step.termination_reason if last_step is not None else None
    truncation_reason = last_step.truncation_reason if last_step is not None else None
    drift_truncated = truncation_reason in ("latent_drift", "non_finite_latent")
    all_finite = all(bool(s.is_finite) for s in steps)

    finite_rms = [r for r in latent_rms_trace if r is not None]
    mean_rms = round(float(np.mean(finite_rms)), 4) if finite_rms else None
    max_rms = round(float(np.max(finite_rms)), 4) if finite_rms else None

    replay_payload: dict[str, Any] = {
        "match_id": eff_match_id,
        "map": str(map_name),
        "split": "dreamed",
        "round_idx": int(round_idx),
        "winner": winner,
        "reason": reason,
        "ct_win": float(ct_win),
        "sample_hz": eff_hz,
        "tick_stride": tick_stride,
        "round_freeze_end": 0,
        "round_end": (k_len - 1) * tick_stride if k_len > 0 else 0,
        "n_steps": k_len,
        "duration_sec": float(frames[-1]["time_sec"]) if frames else 0.0,
        "has_visibility": False,
        "button_names": list(BUTTON_NAMES),
        "bounds": bounds,
        "roster": roster,
        "ego": ego_meta,
        "heuristic_score": heuristic_score,
        "events": events,
        "utility": [],
        "frames": frames,
    }

    dreamed_summary: dict[str, Any] = {
        "session_id": session_id,
        "seed": int(seed) if seed is not None else None,
        "backend": str(backend),
        "action_mode": str(action_mode),
        "observation_mode": str(observation_mode),
        "ego": ego_meta,
        "num_frames": k_len,
        "num_steps": max(0, k_len - 1),
        "total_return": round(cum_return, 6),
        "terminated": terminated,
        "truncated": truncated,
        "termination_reason": termination_reason,
        "truncation_reason": truncation_reason,
        "drift": {
            "drift_truncated": bool(drift_truncated),
            "all_finite": bool(all_finite),
            "mean_latent_rms": mean_rms,
            "max_latent_rms": max_rms,
            "latent_rms_trace": latent_rms_trace,
        },
        "reward_terms_total": {k: round(v, 6) for k, v in reward_terms_total.items()},
        "rewards": rewards_trace,
        "cumulative_returns": cum_returns_trace,
        "actions": actions_trace,
        "episode_summary": sanitize_json(dict(episode_summary)) if episode_summary is not None else None,
    }

    return sanitize_json(
        {
            "replay": replay_payload,
            "overlays": {},
            "rollout": {
                "active_provider": "dreamed_env",
                "supports_branching": False,
            },
            "dreamed": dreamed_summary,
        }
    )


class DreamedEpisodeRecorder:
    """Stateful recorder attached to a `DreamedCS2Env` episode for viewer replay export."""

    def __init__(
        self,
        *,
        session_id: str | None = None,
        match_id: str | None = None,
        round_idx: int = 0,
        step_hz: int = 8,
        backend: str = "mock",
        action_mode: str = "discrete",
        observation_mode: str = "rgb+telemetry",
    ) -> None:
        self.session_id = session_id
        self.match_id = match_id
        self.round_idx = int(round_idx)
        self.step_hz = max(1, int(step_hz))
        self.backend = str(backend)
        self.action_mode = str(action_mode)
        self.observation_mode = str(observation_mode)

        self.map_name: str = "de_dust2"
        self.ego_slot: int = 0
        self.ego_team: str = "CT"
        self.seed: int | None = None
        self.steps: list[RecordedStep] = []
        self.episode_summary: dict[str, Any] | None = None

    @property
    def num_frames(self) -> int:
        return len(self.steps)

    @property
    def num_steps(self) -> int:
        return max(0, len(self.steps) - 1)

    def record_reset(
        self,
        info: Mapping[str, Any],
        *,
        step_hz: int | None = None,
        backend: str | None = None,
        action_mode: str | None = None,
        observation_mode: str | None = None,
    ) -> None:
        """Clear previous trajectory and record the initial frame from `env.reset()`."""
        if step_hz is not None:
            self.step_hz = max(1, int(step_hz))
        if backend is not None:
            self.backend = str(backend)
        if action_mode is not None:
            self.action_mode = str(action_mode)
        if observation_mode is not None:
            self.observation_mode = str(observation_mode)

        self.map_name = str(info.get("map_name", self.map_name))
        self.ego_slot = int(info.get("ego_slot", self.ego_slot))
        self.ego_team = str(info.get("ego_team", self.ego_team)).strip().upper()
        self.seed = int(info["seed"]) if info.get("seed") is not None else None
        self.episode_summary = None

        tel = _copy_telemetry(info.get("telemetry", {}))
        self.steps = [
            RecordedStep(
                step=int(info.get("step", 0)),
                telemetry=tel,
                action=None,
                reward=0.0,
                reward_terms=zero_reward_terms(),
                terminated=False,
                truncated=False,
                termination_reason=None,
                truncation_reason=None,
                latent_rms=float(info.get("latent_rms", 0.0)),
                is_finite=bool(info.get("is_finite", True)),
            )
        ]

    def record_step(
        self,
        action: Mapping[str, Any] | None,
        reward: float,
        terminated: bool,
        truncated: bool,
        info: Mapping[str, Any],
    ) -> None:
        """Append one transition recorded from `env.step(action)`."""
        if "map_name" in info:
            self.map_name = str(info["map_name"])
        if "ego_slot" in info:
            self.ego_slot = int(info["ego_slot"])
        if "ego_team" in info:
            self.ego_team = str(info["ego_team"]).strip().upper()

        raw_terms = info.get("reward_terms")
        terms = zero_reward_terms()
        if isinstance(raw_terms, Mapping):
            for k in REWARD_TERM_NAMES:
                if k in raw_terms:
                    terms[k] = float(raw_terms[k])

        if isinstance(info.get("episode"), Mapping):
            self.episode_summary = sanitize_json(dict(info["episode"]))

        self.steps.append(
            RecordedStep(
                step=int(info.get("step", len(self.steps))),
                telemetry=_copy_telemetry(info.get("telemetry", {})),
                action=_copy_action(action),
                reward=float(reward),
                reward_terms=terms,
                terminated=bool(terminated),
                truncated=bool(truncated),
                termination_reason=(
                    str(info["termination_reason"])
                    if info.get("termination_reason") is not None
                    else None
                ),
                truncation_reason=(
                    str(info["truncation_reason"])
                    if info.get("truncation_reason") is not None
                    else None
                ),
                latent_rms=float(info.get("latent_rms", 0.0)),
                is_finite=bool(info.get("is_finite", True)),
            )
        )

    def export_round_payload(
        self,
        *,
        match_id: str | None = None,
        round_idx: int | None = None,
    ) -> dict[str, Any]:
        """Build the Stage 1.5 viewer-compatible round payload for the recorded episode."""
        return build_dreamed_replay_payload(
            self.steps,
            map_name=self.map_name,
            ego_slot=self.ego_slot,
            ego_team=self.ego_team,
            step_hz=self.step_hz,
            match_id=match_id or self.match_id,
            round_idx=self.round_idx if round_idx is None else int(round_idx),
            seed=self.seed,
            session_id=self.session_id,
            backend=self.backend,
            action_mode=self.action_mode,
            observation_mode=self.observation_mode,
            episode_summary=self.episode_summary,
        )

    def write_json(self, path: str | Path, *, indent: int | None = None) -> Path:
        """Write the exported viewer replay payload to `path` as strict JSON."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.export_round_payload()
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, allow_nan=False, indent=indent)
        return out_path


def record_and_export_episode(
    env: DreamedCS2Env,
    bot: BotPolicy,
    *,
    seed: int | None = None,
    options: Mapping[str, Any] | None = None,
    session_id: str | None = None,
    match_id: str | None = None,
    round_idx: int = 0,
) -> dict[str, Any]:
    """Run one complete episode of `bot` in `env` and return a Stage 1.5 viewer replay payload."""
    recorder = DreamedEpisodeRecorder(
        session_id=session_id,
        match_id=match_id,
        round_idx=round_idx,
        step_hz=env.config.scenario.step_hz,
        backend=env.config.engine.backend,
        action_mode=env.config.action.mode,
        observation_mode=env.config.observation.mode,
    )
    obs, info = env.reset(seed=seed, options=options)
    recorder.record_reset(info)
    bot.reset(obs, info)

    terminated = False
    truncated = False
    while not (terminated or truncated):
        action = bot.act(obs, info)
        obs, reward, terminated, truncated, info = env.step(action)
        recorder.record_step(action, reward, terminated, truncated, info)

    return recorder.export_round_payload()


__all__ = [
    "RecordedStep",
    "DreamedEpisodeRecorder",
    "build_dreamed_replay_payload",
    "record_and_export_episode",
    "sanitize_json",
]
