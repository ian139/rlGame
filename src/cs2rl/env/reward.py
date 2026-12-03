"""Telemetry-based reward computation and Stage 1 critic potential shaping for `cs2rl.env`."""

from __future__ import annotations

import math
import pickle
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cs2rl.data.parquet_trajectory import (
    GLOBAL_FEATURE_DIM,
    MAP_NAMES,
    PARQUET_GLOBAL_FEATURE_NAMES,
    PARQUET_PLAYER_FEATURE_NAMES,
    PLAYER_FEATURE_DIM,
    NormStats,
)
from cs2rl.env.config import RewardConfig
from cs2rl.env.engine import default_team_mask_is_ct
from cs2rl.models.critic import SetIQLCritic, SetIQLCriticConfig

REWARD_TERM_NAMES: tuple[str, ...] = (
    "damage_dealt",
    "damage_taken",
    "kill",
    "death",
    "bomb_event",
    "survival_step",
    "critic_potential",
)

CriticValueFn = SetIQLCritic | Callable[[Mapping[str, Any]], float]

_P_NAME_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(PARQUET_PLAYER_FEATURE_NAMES)}
_G_NAME_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(PARQUET_GLOBAL_FEATURE_NAMES)}


def zero_reward_terms() -> dict[str, float]:
    """Return an all-zero breakdown dict across canonical reward term keys."""
    return {name: 0.0 for name in REWARD_TERM_NAMES}


def _effective_hp(alive: np.ndarray, hp: np.ndarray) -> np.ndarray:
    clean_hp = np.nan_to_num(np.asarray(hp, dtype=np.float32), nan=0.0, posinf=100.0, neginf=0.0)
    return np.where(alive, np.clip(clean_hp, 0.0, 100.0), 0.0).astype(np.float32)


def _load_set_iql_critic_checkpoint(
    checkpoint_path: str | Path,
    *,
    device: torch.device | str = "cpu",
    allow_unsafe_pickle: bool = False,
) -> SetIQLCritic:
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Stage 1 critic checkpoint not found: {ckpt_path}")

    try:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as exc:
        if not allow_unsafe_pickle:
            raise pickle.UnpicklingError(
                f"{exc} -- critic checkpoint {ckpt_path} requires allow_unsafe_pickle=True"
            ) from exc
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    cfg_kwargs: dict[str, Any] = {}
    if isinstance(payload, Mapping) and isinstance(payload.get("config"), Mapping):
        raw_cfg = payload["config"]
        model_sec = raw_cfg.get("model", raw_cfg) if isinstance(raw_cfg.get("model"), Mapping) else raw_cfg
        valid_fields = set(SetIQLCriticConfig.__dataclass_fields__.keys())
        cfg_kwargs = {k: v for k, v in model_sec.items() if k in valid_fields}

    critic = SetIQLCritic(SetIQLCriticConfig(**cfg_kwargs))

    raw_sd: Mapping[str, Any] | None = None
    if isinstance(payload, Mapping):
        for key in ("critic", "model", "model_state_dict", "state_dict"):
            cand = payload.get(key)
            if isinstance(cand, Mapping):
                raw_sd = cand
                break
        if raw_sd is None and payload and all(torch.is_tensor(v) for v in payload.values()):
            raw_sd = payload
    if raw_sd is None:
        raise ValueError(f"Could not extract state_dict from critic checkpoint {ckpt_path}")

    cleaned = {
        (k[len("module.") :] if k.startswith("module.") else k): v
        for k, v in raw_sd.items()
    }
    critic.load_state_dict(cleaned, strict=False)
    critic.to(torch.device(device))
    critic.eval()
    critic.requires_grad_(False)
    return critic


def build_stage1_critic_inputs(
    telemetry: Mapping[str, Any],
    *,
    ego_slot: int,
    ego_team: str,
    map_name: str,
    step: int,
    step_hz: int,
    player_dim: int = PLAYER_FEATURE_DIM,
    global_dim: int = GLOBAL_FEATURE_DIM,
    norm_stats: NormStats | None = None,
    prev_positions: np.ndarray | None = None,
    time_since_plant_sec: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Construct Stage 1 `(own_team, own_mask, opp_team, opp_mask, global_state, ego_own_idx)`.

    Populates features in Stage 1's raw game units (Hammer world coordinates, `0..100` HP,
    `0..5` alive counts, `0..500` team HP totals, raw seconds) and applies train-fitted
    `NormStats` (`normalize_player` / `normalize_global`) when provided.
    """
    alive = np.asarray(telemetry["alive"], dtype=bool).reshape(-1)
    num_players = int(alive.shape[0])
    positions = np.nan_to_num(
        np.asarray(telemetry["player_positions"], dtype=np.float32).reshape(num_players, 3),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    eff_hp = _effective_hp(alive, np.asarray(telemetry["player_hp"], dtype=np.float32).reshape(num_players))
    bomb_planted = bool(telemetry["bomb_planted"])
    bomb_coords = np.nan_to_num(
        np.asarray(telemetry["bomb_coords"], dtype=np.float32).reshape(3),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    if "player_velocities" in telemetry and telemetry["player_velocities"] is not None:
        velocities = np.nan_to_num(
            np.asarray(telemetry["player_velocities"], dtype=np.float32).reshape(num_players, 3),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
    elif prev_positions is not None and prev_positions.shape == positions.shape:
        velocities = np.nan_to_num(
            (positions - prev_positions) * float(max(1, step_hz)),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).astype(np.float32)
    else:
        velocities = np.zeros_like(positions)

    pitch_arr = (
        np.nan_to_num(np.asarray(telemetry["pitch"], dtype=np.float32).reshape(num_players), nan=0.0)
        if "pitch" in telemetry and telemetry["pitch"] is not None
        else np.zeros(num_players, dtype=np.float32)
    )

    if "is_ct" in telemetry and telemetry["is_ct"] is not None:
        is_ct = np.asarray(telemetry["is_ct"], dtype=bool).reshape(num_players)
    else:
        is_ct = default_team_mask_is_ct(ego_slot, ego_team, num_players=num_players)

    if "yaw" in telemetry and telemetry["yaw"] is not None:
        yaw_arr = np.nan_to_num(np.asarray(telemetry["yaw"], dtype=np.float32).reshape(num_players), nan=0.0)
    else:
        yaw_arr = np.where(is_ct, 0.0, 180.0).astype(np.float32)

    ego_is_ct = bool(is_ct[ego_slot])
    own_indices = np.flatnonzero(is_ct == ego_is_ct)[:5]
    opp_indices = np.flatnonzero(is_ct != ego_is_ct)[:5]

    def _set_p(arr: np.ndarray, row: int, name: str, val: float) -> None:
        idx = _P_NAME_TO_IDX.get(name)
        if idx is not None and idx < player_dim:
            arr[row, idx] = np.float32(val)

    def _build_team_raw(slot_indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        feats = np.zeros((5, player_dim), dtype=np.float32)
        mask = np.zeros(5, dtype=bool)
        for out_i, p_idx in enumerate(slot_indices):
            p_int = int(p_idx)
            is_alive = bool(alive[p_int])
            mask[out_i] = is_alive
            if not is_alive:
                continue
            p_rad = math.radians(float(pitch_arr[p_int]))
            y_rad = math.radians(float(yaw_arr[p_int]))
            vx, vy, vz = (float(velocities[p_int, 0]), float(velocities[p_int, 1]), float(velocities[p_int, 2]))
            spd = math.sqrt(vx * vx + vy * vy + vz * vz)

            _set_p(feats, out_i, "sin_pitch", math.sin(p_rad))
            _set_p(feats, out_i, "cos_pitch", math.cos(p_rad))
            _set_p(feats, out_i, "sin_yaw", math.sin(y_rad))
            _set_p(feats, out_i, "cos_yaw", math.cos(y_rad))
            _set_p(feats, out_i, "pos_x", float(positions[p_int, 0]))
            _set_p(feats, out_i, "pos_y", float(positions[p_int, 1]))
            _set_p(feats, out_i, "pos_z", float(positions[p_int, 2]))
            _set_p(feats, out_i, "vel_x", vx)
            _set_p(feats, out_i, "vel_y", vy)
            _set_p(feats, out_i, "vel_z", vz)
            _set_p(feats, out_i, "speed", spd)
            _set_p(feats, out_i, "grounded", 1.0)
            _set_p(feats, out_i, "player_alive", 1.0)
            _set_p(feats, out_i, "health", float(eff_hp[p_int]))
        return feats, mask

    own_raw, own_mask = _build_team_raw(own_indices)
    opp_raw, opp_mask = _build_team_raw(opp_indices)

    ego_matches = np.flatnonzero(own_indices == ego_slot)
    ego_own_idx = int(ego_matches[0]) if ego_matches.size > 0 else 0

    def _set_g(arr: np.ndarray, name: str, val: float) -> None:
        idx = _G_NAME_TO_IDX.get(name)
        if idx is not None and idx < global_dim:
            arr[idx] = np.float32(val)

    global_raw = np.zeros((global_dim,), dtype=np.float32)
    own_alive_cnt = float(np.sum(own_mask))
    opp_alive_cnt = float(np.sum(opp_mask))
    own_hp_tot = float(np.sum(eff_hp[own_indices])) if own_indices.size > 0 else 0.0
    opp_hp_tot = float(np.sum(eff_hp[opp_indices])) if opp_indices.size > 0 else 0.0

    _set_g(global_raw, "own_is_ct", 1.0 if ego_is_ct else 0.0)
    _set_g(global_raw, "bomb_planted", 1.0 if bomb_planted else 0.0)
    if bomb_planted:
        _set_g(global_raw, "time_since_plant_sec", max(0.0, float(time_since_plant_sec)))
        _set_g(global_raw, "bomb_pos_x", float(bomb_coords[0]))
        _set_g(global_raw, "bomb_pos_y", float(bomb_coords[1]))
        _set_g(global_raw, "bomb_pos_z", float(bomb_coords[2]))
    _set_g(global_raw, "round_time_elapsed_sec", float(step) / float(max(1, step_hz)))
    _set_g(global_raw, "own_alive_count", own_alive_cnt)
    _set_g(global_raw, "opp_alive_count", opp_alive_cnt)
    _set_g(global_raw, "alive_diff", own_alive_cnt - opp_alive_cnt)
    _set_g(global_raw, "own_hp_total", own_hp_tot)
    _set_g(global_raw, "opp_hp_total", opp_hp_tot)
    _set_g(global_raw, "hp_diff", own_hp_tot - opp_hp_tot)

    if map_name in MAP_NAMES:
        _set_g(global_raw, f"map_{map_name}", 1.0)

    if norm_stats is not None and player_dim == PLAYER_FEATURE_DIM and global_dim == GLOBAL_FEATURE_DIM:
        own_out = np.asarray(norm_stats.normalize_player(own_raw, mask=own_mask), dtype=np.float32)
        opp_out = np.asarray(norm_stats.normalize_player(opp_raw, mask=opp_mask), dtype=np.float32)
        global_out = np.asarray(norm_stats.normalize_global(global_raw), dtype=np.float32)
    else:
        own_out = np.where(own_mask[:, None], own_raw, np.float32(0.0)).astype(np.float32)
        opp_out = np.where(opp_mask[:, None], opp_raw, np.float32(0.0)).astype(np.float32)
        global_out = global_raw

    return own_out, own_mask, opp_out, opp_mask, global_out, ego_own_idx


class RewardComputer:
    """Computes dense & sparse telemetry rewards plus optional Stage 1 critic potential shaping."""

    def __init__(
        self,
        config: RewardConfig | None = None,
        *,
        ego_slot: int = 0,
        ego_team: str = "CT",
        step_hz: int = 8,
        critic: CriticValueFn | str | Path | None = None,
        norm_stats: NormStats | str | Path | None = None,
        device: torch.device | str = "cpu",
        allow_unsafe_pickle: bool = False,
    ) -> None:
        self.config = config or RewardConfig()
        self.ego_slot = int(ego_slot)
        self.ego_team = str(ego_team).strip().upper()
        self.step_hz = max(1, int(step_hz))

        ckpt_source: Path | None = None
        if isinstance(critic, (str, Path)):
            ckpt_source = Path(critic)
            self.critic: CriticValueFn | None = _load_set_iql_critic_checkpoint(
                ckpt_source,
                device=device,
                allow_unsafe_pickle=allow_unsafe_pickle,
            )
        elif critic is None and self.config.critic_checkpoint is not None:
            ckpt_source = Path(self.config.critic_checkpoint)
            self.critic = _load_set_iql_critic_checkpoint(
                ckpt_source,
                device=device,
                allow_unsafe_pickle=allow_unsafe_pickle,
            )
        else:
            self.critic = critic

        if isinstance(norm_stats, NormStats):
            self.norm_stats: NormStats | None = norm_stats
        elif isinstance(norm_stats, (str, Path)):
            self.norm_stats = NormStats.load_json(norm_stats)
        elif self.config.critic_norm_stats is not None:
            self.norm_stats = NormStats.load_json(self.config.critic_norm_stats)
        elif ckpt_source is not None and (ckpt_source.parent / "norm_stats.json").exists():
            self.norm_stats = NormStats.load_json(ckpt_source.parent / "norm_stats.json")
        else:
            self.norm_stats = None

        self._map_name: str = "de_dust2"
        self._prev_alive: np.ndarray | None = None
        self._prev_eff_hp: np.ndarray | None = None
        self._prev_positions: np.ndarray | None = None
        self._prev_bomb_planted: bool = False
        self._bomb_plant_step: int | None = None
        self._is_ct: np.ndarray = default_team_mask_is_ct(self.ego_slot, self.ego_team)
        self._prev_v_ego: float = 0.0

    def _compute_v_ego(
        self,
        telemetry: Mapping[str, Any],
        *,
        step: int,
        prev_positions: np.ndarray | None,
        time_since_plant_sec: float,
    ) -> float:
        if self.critic is None or self.config.critic_shaping_weight == 0.0:
            return 0.0
        if isinstance(self.critic, SetIQLCritic):
            ref_param = next(self.critic.parameters(), None)
            device = ref_param.device if ref_param is not None else torch.device("cpu")
            own_np, own_mask, opp_np, opp_mask, global_np, ego_own_idx = build_stage1_critic_inputs(
                telemetry,
                ego_slot=self.ego_slot,
                ego_team=self.ego_team,
                map_name=self._map_name,
                step=step,
                step_hz=self.step_hz,
                player_dim=self.critic.config.player_dim,
                global_dim=self.critic.config.global_dim,
                norm_stats=self.norm_stats,
                prev_positions=prev_positions,
                time_since_plant_sec=time_since_plant_sec,
            )
            with torch.no_grad():
                v_ego = self.critic.ego_value(
                    torch.from_numpy(own_np).unsqueeze(0).to(device=device),
                    torch.from_numpy(own_mask).unsqueeze(0).to(device=device),
                    torch.from_numpy(opp_np).unsqueeze(0).to(device=device),
                    torch.from_numpy(opp_mask).unsqueeze(0).to(device=device),
                    torch.from_numpy(global_np).unsqueeze(0).to(device=device),
                    torch.tensor([ego_own_idx], device=device, dtype=torch.long),
                )
            val = float(v_ego.reshape(-1)[0].item())
            return val if np.isfinite(val) else 0.0

        val = float(self.critic(telemetry))
        return val if np.isfinite(val) else 0.0

    def reset(
        self,
        initial_telemetry: Mapping[str, Any],
        *,
        map_name: str = "de_dust2",
        ego_slot: int | None = None,
        ego_team: str | None = None,
    ) -> None:
        """Initialize previous-frame state from `initial_telemetry` at episode start."""
        if ego_slot is not None:
            self.ego_slot = int(ego_slot)
        if ego_team is not None:
            self.ego_team = str(ego_team).strip().upper()

        self._map_name = str(map_name)
        alive = np.asarray(initial_telemetry["alive"], dtype=bool).reshape(-1).copy()
        hp = np.asarray(initial_telemetry["player_hp"], dtype=np.float32).reshape(alive.shape)
        pos = np.nan_to_num(
            np.asarray(initial_telemetry["player_positions"], dtype=np.float32).reshape(alive.shape[0], 3),
            nan=0.0,
        )
        self._prev_alive = alive
        self._prev_eff_hp = _effective_hp(alive, hp)
        self._prev_positions = pos.copy()
        self._prev_bomb_planted = bool(initial_telemetry["bomb_planted"])
        self._bomb_plant_step = 0 if self._prev_bomb_planted else None

        if "is_ct" in initial_telemetry and initial_telemetry["is_ct"] is not None:
            self._is_ct = np.asarray(initial_telemetry["is_ct"], dtype=bool).reshape(alive.shape).copy()
            self.ego_team = "CT" if bool(self._is_ct[self.ego_slot]) else "T"
        else:
            self._is_ct = default_team_mask_is_ct(
                self.ego_slot,
                self.ego_team,
                num_players=alive.shape[0],
            )

        self._prev_v_ego = self._compute_v_ego(
            initial_telemetry,
            step=0,
            prev_positions=None,
            time_since_plant_sec=0.0,
        )

    def compute(
        self,
        telemetry: Mapping[str, Any],
        *,
        step: int = 1,
    ) -> tuple[float, dict[str, float]]:
        """Compute `(scalar_reward, reward_terms)` and advance internal telemetry state."""
        if self._prev_alive is None or self._prev_eff_hp is None:
            raise RuntimeError("RewardComputer.reset() must be called before compute().")

        curr_alive = np.asarray(telemetry["alive"], dtype=bool).reshape(self._prev_alive.shape).copy()
        curr_hp_raw = np.asarray(telemetry["player_hp"], dtype=np.float32).reshape(self._prev_alive.shape)
        curr_eff_hp = _effective_hp(curr_alive, curr_hp_raw)
        curr_pos = np.nan_to_num(
            np.asarray(telemetry["player_positions"], dtype=np.float32).reshape(curr_alive.shape[0], 3),
            nan=0.0,
        )
        curr_bomb = bool(telemetry["bomb_planted"])
        bomb_exploded = bool(telemetry.get("bomb_exploded", False))

        ego_is_ct = bool(self._is_ct[self.ego_slot])
        enemy_mask = self._is_ct != ego_is_ct

        enemy_hp_deltas = np.maximum(0.0, self._prev_eff_hp[enemy_mask] - curr_eff_hp[enemy_mask])
        delta_enemy_hp = float(np.sum(enemy_hp_deltas))
        delta_ego_hp = float(max(0.0, self._prev_eff_hp[self.ego_slot] - curr_eff_hp[self.ego_slot]))

        kills = int(np.sum(self._prev_alive[enemy_mask] & (~curr_alive[enemy_mask])))
        ego_died = bool(self._prev_alive[self.ego_slot] and (not curr_alive[self.ego_slot]))

        bomb_event_term = 0.0
        if (not self._prev_bomb_planted) and curr_bomb:
            # Bomb planted: positive for T, negative for CT.
            bomb_event_term = -self.config.bomb_plant_reward if ego_is_ct else self.config.bomb_plant_reward
            self._bomb_plant_step = step
        elif self._prev_bomb_planted and bomb_exploded:
            # Bomb detonated: positive for T, negative for CT (not a defuse).
            bomb_event_term = -self.config.bomb_plant_reward if ego_is_ct else self.config.bomb_plant_reward
            self._bomb_plant_step = None
        elif self._prev_bomb_planted and (not curr_bomb):
            # Bomb defused: positive for CT, negative for T.
            bomb_event_term = self.config.bomb_plant_reward if ego_is_ct else -self.config.bomb_plant_reward
            self._bomb_plant_step = None

        time_since_plant = (
            max(0.0, float(step - self._bomb_plant_step) / float(self.step_hz))
            if (curr_bomb and self._bomb_plant_step is not None)
            else 0.0
        )

        survival_term = self.config.survival_step_reward if bool(curr_alive[self.ego_slot]) else 0.0

        critic_term = 0.0
        if self.critic is not None and self.config.critic_shaping_weight != 0.0:
            curr_v = self._compute_v_ego(
                telemetry,
                step=step,
                prev_positions=self._prev_positions,
                time_since_plant_sec=time_since_plant,
            )
            critic_term = self.config.critic_shaping_weight * (
                self.config.critic_gamma * curr_v - self._prev_v_ego
            )
            self._prev_v_ego = curr_v

        terms: dict[str, float] = {
            "damage_dealt": float(self.config.damage_dealt_weight * delta_enemy_hp),
            "damage_taken": float(self.config.damage_taken_weight * delta_ego_hp),
            "kill": float(self.config.kill_reward * float(kills)),
            "death": float(self.config.death_penalty if ego_died else 0.0),
            "bomb_event": float(bomb_event_term),
            "survival_step": float(survival_term),
            "critic_potential": float(critic_term),
        }
        total = float(sum(terms.values()))

        self._prev_alive = curr_alive
        self._prev_eff_hp = curr_eff_hp
        self._prev_positions = curr_pos
        self._prev_bomb_planted = curr_bomb
        return total, terms


__all__ = [
    "REWARD_TERM_NAMES",
    "CriticValueFn",
    "RewardComputer",
    "build_stage1_critic_inputs",
    "zero_reward_terms",
]
