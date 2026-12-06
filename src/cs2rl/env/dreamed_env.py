"""Gym-style `DreamedCS2Env`, `BotPolicy` baselines, and `evaluate_bot` harness."""

from __future__ import annotations

import copy
import dataclasses
import importlib
import importlib.util
import inspect
import math
import pickle
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from cs2rl.data.parquet_trajectory import NormStats
from cs2rl.data.world_dataset import load_world_latent_shard
from cs2rl.env.config import DEFAULT_SANDBOX_MAPS, MAX_EPISODE_STEPS_LIMIT, DreamedEnvConfig
from cs2rl.env.engine import (
    EngineStepResult,
    FactDiTWorldEngine,
    MockWorldEngine,
    WorldEngine,
    default_team_mask_is_ct,
    resolve_context_view_order_and_slots,
)
from cs2rl.env.reward import (
    REWARD_TERM_NAMES,
    CriticValueFn,
    RewardComputer,
    zero_reward_terms,
)
from cs2rl.env.spaces import (
    Space,
    build_action_space,
    build_observation_space,
    continuous_to_discrete_action,
    discrete_to_continuous_action,
    make_noop_action,
    normalize_to_continuous_action,
)
from cs2rl.models.action_space import NUM_WEAPON_CLASSES, ActionSpace
from cs2rl.models.policy import (
    VisualActionPolicy,
    VisualActionPolicyConfig,
    build_policy_from_config,
)


@dataclass(frozen=True)
class _ShardEntry:
    shard_path: Path
    index_in_shard: int | None = None
    map_name: str | None = None


@runtime_checkable
class BotPolicy(Protocol):
    """Minimal two-method interface for plug-and-play CS2 RL bots."""

    def reset(self, obs: Any, info: dict[str, Any]) -> None: ...

    def act(self, obs: Any, info: dict[str, Any]) -> dict[str, Any]: ...


class NoopBot:
    """Deterministic baseline bot that holds neutral aim and presses no buttons."""

    def __init__(
        self,
        *,
        action_mode: str = "discrete",
        action_space: ActionSpace | None = None,
    ) -> None:
        self.action_mode = str(action_mode).strip().lower()
        self.action_space = action_space or ActionSpace()

    def reset(self, obs: Any, info: dict[str, Any]) -> None:
        return None

    def act(self, obs: Any, info: dict[str, Any]) -> dict[str, Any]:
        return make_noop_action(self.action_mode, self.action_space)


class RandomBot:
    """Seeded random baseline bot for smoke tests and ablation checks."""

    def __init__(
        self,
        *,
        action_mode: str = "discrete",
        seed: int = 0,
        button_prob: float = 0.1,
        weapon_switch_prob: float = 0.02,
        aim_std_deg: float = 6.0,
        action_space: ActionSpace | None = None,
    ) -> None:
        self.action_mode = str(action_mode).strip().lower()
        self.base_seed = int(seed)
        self.button_prob = float(np.clip(button_prob, 0.0, 1.0))
        self.weapon_switch_prob = float(np.clip(weapon_switch_prob, 0.0, 1.0))
        self.aim_std_deg = float(max(0.0, aim_std_deg))
        self.action_space = action_space or ActionSpace()
        self._reset_counter = 0
        self._rng = np.random.default_rng(self.base_seed)

    def reset(self, obs: Any, info: dict[str, Any]) -> None:
        if isinstance(info, Mapping) and info.get("seed") is not None:
            ep_token = int(info["seed"])
        else:
            ep_token = self._reset_counter
        self._reset_counter += 1
        seq = np.random.SeedSequence([self.base_seed & 0xFFFFFFFF, ep_token & 0xFFFFFFFF])
        self._rng = np.random.default_rng(seq)

    def act(self, obs: Any, info: dict[str, Any]) -> dict[str, Any]:
        cfg = self.action_space.config
        buttons = (self._rng.random(cfg.num_buttons) < self.button_prob).astype(np.float32)
        if float(self._rng.random()) < self.weapon_switch_prob:
            weapon_class = int(self._rng.integers(1, cfg.num_weapon_classes))
        else:
            weapon_class = 0

        dp = float(np.clip(self._rng.normal(0.0, self.aim_std_deg), -cfg.max_pitch_deg, cfg.max_pitch_deg))
        dy = float(np.clip(self._rng.normal(0.0, self.aim_std_deg * 2.0), -cfg.max_yaw_deg, cfg.max_yaw_deg))
        cont = {
            "delta_pitch": dp,
            "delta_yaw": dy,
            "buttons": buttons,
            "weapon_class": weapon_class,
        }
        if self.action_mode == "continuous":
            return cont
        return continuous_to_discrete_action(cont, self.action_space)


class ReplayBot:
    """Bot that replays recorded actions from `actions` or `info['replay_action']`.

    Raises `ValueError` if invoked with no recorded action source at all, rather than
    silently substituting `NoopBot` for an entire episode. Once a valid recorded sequence
    finishes mid-episode, pads trailing steps with neutral no-op actions.
    """

    def __init__(
        self,
        actions: Sequence[Mapping[str, Any]] | None = None,
        *,
        action_mode: str = "discrete",
        action_space: ActionSpace | None = None,
    ) -> None:
        self._initial_actions = list(actions) if actions is not None else []
        self.actions: list[Mapping[str, Any]] = list(self._initial_actions)
        self.action_mode = str(action_mode).strip().lower()
        self.action_space = action_space or ActionSpace()
        self._cursor = 0
        self._has_source = len(self.actions) > 0

    def reset(self, obs: Any, info: dict[str, Any]) -> None:
        self._cursor = 0
        if isinstance(info, Mapping) and "replay_actions" in info and info["replay_actions"] is not None:
            seq = list(info["replay_actions"])
            self.actions = seq
            self._has_source = len(seq) > 0
        elif isinstance(info, Mapping) and isinstance(info.get("replay_action"), Mapping):
            self.actions = []
            self._has_source = True
        else:
            self.actions = list(self._initial_actions)
            self._has_source = len(self.actions) > 0

    def act(self, obs: Any, info: dict[str, Any]) -> dict[str, Any]:
        raw: Mapping[str, Any] | None = None
        if isinstance(info, Mapping) and isinstance(info.get("replay_action"), Mapping):
            raw = info["replay_action"]
            self._has_source = True
            self._cursor += 1
        elif self._cursor < len(self.actions):
            raw = self.actions[self._cursor]
            self._cursor += 1

        if raw is None:
            if not self._has_source:
                raise ValueError(
                    "ReplayBot has no recorded replay actions; configure scenario.shards_dir "
                    "with frames beyond context_frames, pass options['replay_view_actions'], "
                    "or initialize ReplayBot(actions=[...])."
                )
            return make_noop_action(self.action_mode, self.action_space)

        has_disc = "pitch_bin" in raw or "yaw_bin" in raw
        if self.action_mode == "discrete":
            if has_disc:
                return continuous_to_discrete_action(
                    discrete_to_continuous_action(raw, self.action_space),
                    self.action_space,
                )
            return continuous_to_discrete_action(raw, self.action_space)
        if has_disc:
            return discrete_to_continuous_action(raw, self.action_space)
        return normalize_to_continuous_action(raw, mode="continuous", action_space=self.action_space)


def _load_stage2_policy_checkpoint(
    checkpoint_path: str | Path,
    *,
    config: VisualActionPolicyConfig | Mapping[str, Any] | str | Path | None = None,
    device: torch.device | str = "cpu",
    allow_unsafe_pickle: bool = False,
) -> VisualActionPolicy:
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Stage 2 policy checkpoint not found: {ckpt_path}")

    try:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as exc:
        if not allow_unsafe_pickle:
            raise pickle.UnpicklingError(
                f"{exc} -- checkpoint {ckpt_path} requires allow_unsafe_pickle=True"
            ) from exc
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    if isinstance(config, VisualActionPolicyConfig):
        policy = VisualActionPolicy(config)
    elif config is not None:
        cfg_arg: dict[str, Any] | str | Path = dict(config) if isinstance(config, Mapping) else config
        policy, _ = build_policy_from_config(cfg_arg)
    elif isinstance(payload, Mapping) and isinstance(payload.get("config"), Mapping):
        policy, _ = build_policy_from_config(dict(payload["config"]))
    else:
        policy = VisualActionPolicy(VisualActionPolicyConfig(pretrained=False))

    raw_sd: Mapping[str, Any] | None = None
    if isinstance(payload, Mapping):
        for key in ("model", "model_state_dict", "state_dict"):
            cand = payload.get(key)
            if isinstance(cand, Mapping):
                raw_sd = cand
                break
        if raw_sd is None and payload and all(torch.is_tensor(v) for v in payload.values()):
            raw_sd = payload

    if raw_sd is None:
        raise ValueError(f"Could not extract state_dict from Stage 2 checkpoint {ckpt_path}")

    cleaned = {
        (k[len("module.") :] if k.startswith("module.") else k): v
        for k, v in raw_sd.items()
    }
    policy.load_state_dict(cleaned, strict=False)
    policy.to(torch.device(device))
    policy.eval()
    policy.requires_grad_(False)
    return policy


class Stage2PolicyBot:
    """Closed-loop `BotPolicy` wrapper around a frozen Stage 2 `VisualActionPolicy`."""

    def __init__(
        self,
        policy: VisualActionPolicy | str | Path,
        *,
        config: VisualActionPolicyConfig | Mapping[str, Any] | str | Path | None = None,
        action_mode: str = "discrete",
        device: torch.device | str | None = None,
        context_len: int = 16,
        button_threshold: float = 0.5,
        zero_prev_action: bool = False,
        allow_unsafe_pickle: bool = False,
    ) -> None:
        if int(context_len) < 1:
            raise ValueError(f"context_len must be >= 1, got {context_len}")
        self.action_mode = str(action_mode).strip().lower()
        self.context_len = int(context_len)
        self.button_threshold = float(button_threshold)
        self.zero_prev_action = bool(zero_prev_action)

        if isinstance(policy, VisualActionPolicy):
            if device is not None:
                self.device = torch.device(device)
                policy = policy.to(self.device)
            else:
                ref_p = next(policy.parameters(), None)
                self.device = ref_p.device if ref_p is not None else torch.device("cpu")
            self.policy = policy
            self.policy.eval()
            self.policy.requires_grad_(False)
        else:
            self.device = torch.device(device or "cpu")
            self.policy = _load_stage2_policy_checkpoint(
                policy,
                config=config,
                device=self.device,
                allow_unsafe_pickle=allow_unsafe_pickle,
            )

        self.action_space = ActionSpace(self.policy.cfg.action_space)
        self._rgb_frames: list[torch.Tensor] = []
        self._prev_actions: list[dict[str, Any] | None] = []
        self._last_emitted_action: dict[str, Any] | None = None

    def reset(self, obs: Any, info: dict[str, Any]) -> None:
        self._rgb_frames.clear()
        self._prev_actions.clear()
        self._last_emitted_action = None

    def _extract_rgb_tensor(self, obs: Any, info: Mapping[str, Any]) -> torch.Tensor:
        rgb_arr: np.ndarray | None = None
        if isinstance(obs, Mapping) and "rgb" in obs and obs["rgb"] is not None:
            rgb_arr = np.asarray(obs["rgb"])
        elif isinstance(obs, np.ndarray) and obs.ndim == 3 and obs.shape[-1] == 3:
            rgb_arr = obs
        elif "rgb" in info and info["rgb"] is not None:
            rgb_arr = np.asarray(info["rgb"])

        if rgb_arr is None:
            raise ValueError(
                "Stage2PolicyBot requires RGB observations (observation.mode='rgb' or 'rgb+telemetry')."
            )
        if rgb_arr.ndim != 3 or rgb_arr.shape[-1] != 3:
            raise ValueError(f"Expected HWC RGB array (H, W, 3), got {rgb_arr.shape}")

        t = torch.from_numpy(np.ascontiguousarray(rgb_arr)).permute(2, 0, 1)
        if not t.is_floating_point():
            x = t.to(device=self.device, dtype=torch.float32) / 255.0
        else:
            x = t.to(device=self.device, dtype=torch.float32)
        x = x.unsqueeze(0)

        target_h = int(self.policy.cfg.img_height or x.shape[-2])
        target_w = int(self.policy.cfg.img_width or x.shape[-1])
        if x.shape[-2:] != (target_h, target_w):
            x = F.interpolate(
                x,
                size=(target_h, target_w),
                mode="bilinear",
                align_corners=False,
            ).clamp(0.0, 1.0)
        return x

    def _build_prev_action_batch(self, seq_len: int) -> dict[str, torch.Tensor] | None:
        if self.zero_prev_action:
            return None
        n_btn = self.action_space.config.num_buttons
        valid = torch.zeros((1, seq_len), device=self.device, dtype=torch.bool)
        p_bin = torch.zeros((1, seq_len), device=self.device, dtype=torch.long)
        y_bin = torch.zeros((1, seq_len), device=self.device, dtype=torch.long)
        dp = torch.zeros((1, seq_len), device=self.device, dtype=torch.float32)
        dy = torch.zeros((1, seq_len), device=self.device, dtype=torch.float32)
        btns = torch.zeros((1, seq_len, n_btn), device=self.device, dtype=torch.float32)
        w_cls = torch.zeros((1, seq_len), device=self.device, dtype=torch.long)

        for idx, prev in enumerate(self._prev_actions[-seq_len:]):
            if prev is None:
                continue
            valid[0, idx] = True
            pb = int(prev["pitch_bin"])
            yb = int(prev["yaw_bin"])
            p_bin[0, idx] = pb
            y_bin[0, idx] = yb
            dp[0, idx] = float(
                prev.get(
                    "delta_pitch",
                    float(self.action_space.dequantize_pitch(np.asarray(pb, dtype=np.int64)).item()),
                )
            )
            dy[0, idx] = float(
                prev.get(
                    "delta_yaw",
                    float(self.action_space.dequantize_yaw(np.asarray(yb, dtype=np.int64)).item()),
                )
            )
            btns[0, idx] = torch.as_tensor(prev["buttons"], device=self.device, dtype=torch.float32)
            w_cls[0, idx] = int(prev["weapon_class"])

        return {
            "valid": valid,
            "pitch_bin": p_bin,
            "yaw_bin": y_bin,
            "delta_pitch": dp,
            "delta_yaw": dy,
            "buttons": btns,
            "weapon_class": w_cls,
        }

    @torch.no_grad()
    def act(self, obs: Any, info: dict[str, Any]) -> dict[str, Any]:
        frame_chw = self._extract_rgb_tensor(obs, info)
        prev_entry = None if not self._rgb_frames else self._last_emitted_action

        self._rgb_frames.append(frame_chw)
        self._prev_actions.append(prev_entry)
        if len(self._rgb_frames) > self.context_len:
            self._rgb_frames = self._rgb_frames[-self.context_len :]
            self._prev_actions = self._prev_actions[-self.context_len :]

        rgb_seq = torch.stack(self._rgb_frames, dim=1).squeeze(2)  # (1, T, 3, H, W)
        prev_act_batch = self._build_prev_action_batch(rgb_seq.shape[1])
        outputs = self.policy(rgb_seq, prev_action=prev_act_batch, return_aux=False)

        pitch_bin = int(outputs["pitch_logits"][0, -1].argmax().item())
        yaw_bin = int(outputs["yaw_logits"][0, -1].argmax().item())
        btn_probs = torch.sigmoid(outputs["button_logits"][0, -1]).detach().float().cpu().numpy()
        buttons = (btn_probs >= self.button_threshold).astype(np.float32)
        weapon_class = int(outputs["weapon_logits"][0, -1].argmax().item())

        dp_val = float(self.action_space.dequantize_pitch(np.asarray(pitch_bin, dtype=np.int64)).item())
        dy_val = float(self.action_space.dequantize_yaw(np.asarray(yaw_bin, dtype=np.int64)).item())

        self._last_emitted_action = {
            "pitch_bin": pitch_bin,
            "yaw_bin": yaw_bin,
            "delta_pitch": dp_val,
            "delta_yaw": dy_val,
            "buttons": buttons,
            "weapon_class": weapon_class,
        }

        disc_action: dict[str, Any] = {
            "pitch_bin": pitch_bin,
            "yaw_bin": yaw_bin,
            "buttons": buttons,
            "weapon_class": weapon_class,
        }
        if self.action_mode == "discrete":
            return disc_action
        return {
            "delta_pitch": dp_val,
            "delta_yaw": dy_val,
            "buttons": buttons,
            "weapon_class": weapon_class,
        }


def _infer_map_from_path(path: Path, root: Path, known_maps: Sequence[str]) -> str | None:
    rel_parts = path.relative_to(root).parts
    candidates = [*DEFAULT_SANDBOX_MAPS, *known_maps]
    unique_maps = list(dict.fromkeys(candidates))
    for part in rel_parts:
        clean = part.removeprefix("map=").removesuffix(".pt")
        if clean in unique_maps:
            return clean
        for m in unique_maps:
            if clean == m or clean.startswith(f"{m}_") or clean.endswith(f"_{m}"):
                return m
    return None


class DreamedCS2Env:
    """Gymnasium-style CS2 RL sandbox backed by `FactDiTWorldEngine` or `MockWorldEngine`."""

    def __init__(
        self,
        config: DreamedEnvConfig | Mapping[str, Any] | str | Path | None = None,
        *,
        engine: WorldEngine | None = None,
        critic: CriticValueFn | str | Path | None = None,
        critic_norm_stats: NormStats | str | Path | None = None,
        opponent_policy: BotPolicy | VisualActionPolicy | None = None,
        allow_unsafe_pickle: bool = False,
    ) -> None:
        self._allow_unsafe_pickle = bool(allow_unsafe_pickle)
        if config is None:
            self.config = DreamedEnvConfig()
        elif isinstance(config, DreamedEnvConfig):
            self.config = config
        elif isinstance(config, (str, Path)):
            self.config = DreamedEnvConfig.from_yaml(config)
        elif isinstance(config, Mapping):
            self.config = DreamedEnvConfig.from_dict(config)
        else:
            raise TypeError(f"Unsupported config type: {type(config).__name__}")

        self.action_space_spec = ActionSpace()
        self.observation_space: Space = build_observation_space(
            self.config.observation,
            num_players=10,
            max_steps=self.config.scenario.max_episode_steps,
            maps=self.config.scenario.maps,
        )
        self.action_space = build_action_space(self.config.action, self.action_space_spec)

        if engine is not None:
            self.engine: WorldEngine = engine
        elif self.config.engine.backend == "mock":
            self.engine = MockWorldEngine(self.config)
        elif self.config.engine.backend == "factdit":
            self.engine = FactDiTWorldEngine(
                self.config,
                allow_unsafe_pickle=self._allow_unsafe_pickle,
            )
        else:
            raise ValueError(f"Unsupported engine backend: {self.config.engine.backend!r}")

        self.reward_computer = RewardComputer(
            self.config.reward,
            ego_slot=self.config.scenario.ego_slot,
            ego_team=self.config.scenario.ego_team,
            step_hz=self.config.scenario.step_hz,
            critic=critic,
            norm_stats=critic_norm_stats,
            device=self.config.engine.device if self.config.engine.backend == "factdit" else "cpu",
            allow_unsafe_pickle=self._allow_unsafe_pickle,
        )

        self._opponent_bots = self._init_opponent_controllers(opponent_policy)
        self._shard_entries = self._discover_shards(
            self.config.scenario.shards_dir,
            known_maps=self.config.scenario.maps,
        )

        self._rng = np.random.default_rng(0)
        self._has_reset = False
        self._closed = False
        self._step_count = 0
        self._current_seed: int | None = None
        self._current_map: str = self.config.scenario.maps[0]
        self._active_ego_slot: int = self.config.scenario.ego_slot
        self._active_ego_team: str = self.config.scenario.ego_team
        self._last_step_result: EngineStepResult | None = None
        self._last_finite_step_result: EngineStepResult | None = None
        self._replay_view_actions: dict[str, np.ndarray] | None = None
        self._ego_replay_actions: list[dict[str, Any]] = []

        # Per-episode accumulators reported in `info["episode"]`.
        self._ep_return = 0.0
        self._ep_kills = 0
        self._ep_deaths = 0
        self._ep_damage_dealt = 0.0
        self._ep_damage_taken = 0.0
        self._ep_bomb_events = 0
        self._ep_reward_terms: dict[str, float] = zero_reward_terms()

    @property
    def available_shard_maps(self) -> tuple[str, ...]:
        """Known map names present in `shards_dir` (intersected with `scenario.maps` order)."""
        present = {e.map_name for e in self._shard_entries if e.map_name is not None}
        if not present:
            return ()
        return tuple(m for m in self.config.scenario.maps if m in present)

    def set_max_episode_steps(self, steps: int) -> int:
        """Update `max_episode_steps` dynamically for horizon curriculum (`1..160` @ 8 Hz)."""
        new_steps = int(steps)
        if not (1 <= new_steps <= MAX_EPISODE_STEPS_LIMIT):
            raise ValueError(
                f"max_episode_steps must be in [1, {MAX_EPISODE_STEPS_LIMIT}], got {steps}"
            )
        self.config = dataclasses.replace(
            self.config,
            scenario=dataclasses.replace(self.config.scenario, max_episode_steps=new_steps),
        )
        self.observation_space = build_observation_space(
            self.config.observation,
            num_players=10,
            max_steps=MAX_EPISODE_STEPS_LIMIT,
            maps=self.config.scenario.maps,
        )
        return new_steps

    def _init_opponent_controllers(
        self,
        opponent_policy: BotPolicy | VisualActionPolicy | None,
    ) -> list[BotPolicy]:
        num_non_ego = max(0, self.config.scenario.num_views - 1)
        if num_non_ego == 0:
            return []

        mode = self.config.action.opponent_controller
        if mode == "policy":
            shared_policy: VisualActionPolicy | None = None
            if isinstance(opponent_policy, VisualActionPolicy):
                shared_policy = opponent_policy
            elif opponent_policy is None and self.config.action.opponent_checkpoint is not None:
                eff_dev = self.config.engine.device if self.config.engine.backend == "factdit" else "cpu"
                shared_policy = _load_stage2_policy_checkpoint(
                    self.config.action.opponent_checkpoint,
                    config=self.config.action.opponent_config,
                    device=eff_dev,
                    allow_unsafe_pickle=self._allow_unsafe_pickle,
                )
            elif opponent_policy is None:
                raise ValueError(
                    "action.opponent_controller='policy' with scenario.num_views > 1 requires "
                    "passing opponent_policy=... or setting action.opponent_checkpoint. "
                    "Use opponent_controller='noop', 'random', or 'replay' when no opponent "
                    "policy checkpoint is available."
                )

            bots: list[BotPolicy] = []
            for idx in range(num_non_ego):
                if shared_policy is not None:
                    bots.append(Stage2PolicyBot(shared_policy, action_mode="continuous"))
                elif isinstance(opponent_policy, Stage2PolicyBot):
                    bots.append(
                        Stage2PolicyBot(
                            opponent_policy.policy,
                            action_mode="continuous",
                            context_len=opponent_policy.context_len,
                            button_threshold=opponent_policy.button_threshold,
                            zero_prev_action=opponent_policy.zero_prev_action,
                        )
                    )
                else:
                    assert opponent_policy is not None and not isinstance(opponent_policy, VisualActionPolicy)
                    bots.append(copy.deepcopy(opponent_policy) if idx > 0 else opponent_policy)
            return bots

        if mode == "random":
            return [RandomBot(action_mode="continuous", seed=1000 + idx) for idx in range(num_non_ego)]
        if mode in ("noop", "replay"):
            return [
                NoopBot(action_mode="continuous", action_space=self.action_space_spec)
                for _ in range(num_non_ego)
            ]
        raise ValueError(f"Unsupported opponent_controller: {mode!r}")

    @staticmethod
    def _discover_shards(
        shards_dir: str | None,
        *,
        known_maps: Sequence[str],
    ) -> list[_ShardEntry]:
        if shards_dir is None:
            return []
        root = Path(shards_dir)
        if not root.exists():
            return []

        manifest_frames: list[tuple[Path, pd.DataFrame]] = []
        root_manifest = root / "manifest.parquet"
        if root_manifest.exists():
            manifest_frames.append((root, pd.read_parquet(root_manifest)))
        else:
            for match_manifest in sorted(root.glob("match=*/manifest.parquet")):
                manifest_frames.append((match_manifest.parent, pd.read_parquet(match_manifest)))

        entries: list[_ShardEntry] = []
        if manifest_frames:
            for base_dir, df in manifest_frames:
                if df.empty:
                    continue
                sf_col = "shard_file" if "shard_file" in df.columns else ("shard_dir" if "shard_dir" in df.columns else None)
                if sf_col is None:
                    continue
                for row in df.to_dict("records"):
                    shard_path = base_dir / str(row[sf_col])
                    if not shard_path.exists():
                        continue
                    idx_in_shard = (
                        int(row["index_in_shard"])
                        if "index_in_shard" in row and pd.notna(row["index_in_shard"])
                        else None
                    )
                    map_val = (
                        str(row["map"]).strip()
                        if "map" in row and pd.notna(row["map"]) and str(row["map"]).strip()
                        else _infer_map_from_path(shard_path, root, known_maps)
                    )
                    entries.append(
                        _ShardEntry(
                            shard_path=shard_path,
                            index_in_shard=idx_in_shard,
                            map_name=map_val if map_val else None,
                        )
                    )
            if entries:
                return entries

        for pt_path in sorted(root.rglob("*.pt")):
            entries.append(
                _ShardEntry(
                    shard_path=pt_path,
                    index_in_shard=None,
                    map_name=_infer_map_from_path(pt_path, root, known_maps),
                )
            )
        return entries

    def _sample_shard_context(
        self,
        *,
        requested_map: str | None,
    ) -> tuple[dict[str, Any] | None, dict[str, np.ndarray] | None, str | None]:
        if not self._shard_entries:
            return None, None, None

        has_any_map_meta = any(e.map_name is not None for e in self._shard_entries)
        if requested_map is not None:
            if has_any_map_meta:
                candidates = [e for e in self._shard_entries if e.map_name == requested_map]
                if not candidates:
                    avail = sorted({e.map_name for e in self._shard_entries if e.map_name is not None})
                    raise ValueError(
                        f"No shards found for requested map {requested_map!r} in "
                        f"{self.config.scenario.shards_dir!r} (available shard maps: {avail})"
                    )
            else:
                candidates = list(self._shard_entries)
        else:
            allowed_maps = set(self.config.scenario.maps)
            candidates = [
                e for e in self._shard_entries if e.map_name is None or e.map_name in allowed_maps
            ]
            if not candidates:
                avail = sorted({e.map_name for e in self._shard_entries if e.map_name is not None})
                raise ValueError(
                    f"No shards in {self.config.scenario.shards_dir!r} match configured "
                    f"scenario.maps={list(self.config.scenario.maps)} (available shard maps: {avail})"
                )

        chosen = candidates[int(self._rng.integers(0, len(candidates)))]
        shard = load_world_latent_shard(
            chosen.shard_path,
            map_location="cpu",
            allow_unsafe_pickle=self._allow_unsafe_pickle,
            validate_schema=False,
        )

        lat = shard["latents"]
        if lat.ndim == 6:
            b_idx = (
                int(chosen.index_in_shard)
                if chosen.index_in_shard is not None and 0 <= chosen.index_in_shard < lat.shape[0]
                else int(self._rng.integers(0, lat.shape[0]))
            )
            item = {
                k: (v[b_idx] if v.ndim >= 2 and v.shape[0] == lat.shape[0] else v)
                for k, v in shard.items()
            }
        else:
            item = shard

        total_t = int(item["latents"].shape[1])
        t_ctx = min(self.config.scenario.context_frames, total_t)
        ctx: dict[str, Any] = {}
        for k, v in item.items():
            if k in ("alive", "player_positions", "player_hp", "bomb_planted", "bomb_coords", "ticks"):
                ctx[k] = v[:t_ctx]
            elif k in ("pov_ids", "player_ids", "is_ct"):
                ctx[k] = v
            elif v.ndim >= 2 and v.shape[1] == total_t:
                ctx[k] = v[:, :t_ctx]
            else:
                ctx[k] = v

        replay_tail: dict[str, np.ndarray] | None = None
        wpn_key = "weapon_class" if "weapon_class" in item else ("weapon_select" if "weapon_select" in item else None)
        if total_t > t_ctx and wpn_key is not None and all(k in item for k in ("delta_pitch", "delta_yaw", "buttons")):
            src_view_order, _ = resolve_context_view_order_and_slots(
                ctx,
                target_num_views=self.config.scenario.num_views,
                configured_ego_slot=self.config.scenario.ego_slot,
                num_players=10,
            )
            dp_tail = item["delta_pitch"][:, t_ctx:].detach().float().cpu().numpy()
            dy_tail = item["delta_yaw"][:, t_ctx:].detach().float().cpu().numpy()
            btn_tail = item["buttons"][:, t_ctx:].detach().float().cpu().numpy()
            wpn_tail = item[wpn_key][:, t_ctx:].detach().long().cpu().numpy()

            # Stage 3 shards already store encoded class IDs `0..43` under `weapon_select`.
            # Only encode if raw CS2 weapon IDs (`>= 44` or `< 0`) are present.
            if bool(np.any((wpn_tail < 0) | (wpn_tail >= NUM_WEAPON_CLASSES))):
                wpn_cls_tail = ActionSpace.encode_weapon_select(wpn_tail)
            else:
                wpn_cls_tail = np.clip(wpn_tail, 0, NUM_WEAPON_CLASSES - 1)

            order_arr = np.clip(np.asarray(src_view_order, dtype=np.int64), 0, dp_tail.shape[0] - 1)
            replay_tail = {
                "delta_pitch": dp_tail[order_arr],
                "delta_yaw": dy_tail[order_arr],
                "buttons": btn_tail[order_arr],
                "weapon_class": wpn_cls_tail[order_arr],
            }

        return ctx, replay_tail, chosen.map_name

    @staticmethod
    def _extract_ego_replay_sequence(
        replay_view_actions: Mapping[str, Any] | None,
    ) -> list[dict[str, Any]]:
        if replay_view_actions is None:
            return []
        if "delta_pitch" not in replay_view_actions or "delta_yaw" not in replay_view_actions:
            return []
        dp = np.asarray(replay_view_actions["delta_pitch"], dtype=np.float32)
        dy = np.asarray(replay_view_actions["delta_yaw"], dtype=np.float32)
        btns = np.asarray(replay_view_actions["buttons"], dtype=np.float32)
        has_cls = "weapon_class" in replay_view_actions and replay_view_actions["weapon_class"] is not None
        wpn = (
            np.asarray(replay_view_actions["weapon_class"], dtype=np.int64)
            if has_cls
            else np.asarray(replay_view_actions.get("weapon_select", np.zeros_like(dp, dtype=np.int64)), dtype=np.int64)
        )

        if dp.ndim == 1:
            dp = dp[None, :]
            dy = dy[None, :]
            btns = btns[None, :, :]
            wpn = wpn[None, :]

        if dp.shape[0] == 0 or dp.shape[1] == 0:
            return []

        seq: list[dict[str, Any]] = []
        for t_i in range(int(dp.shape[1])):
            entry: dict[str, Any] = {
                "delta_pitch": float(dp[0, t_i]),
                "delta_yaw": float(dy[0, t_i]),
                "buttons": (btns[0, t_i] >= 0.5).astype(np.float32),
            }
            if has_cls:
                entry["weapon_class"] = int(np.clip(wpn[0, t_i], 0, NUM_WEAPON_CLASSES - 1))
            else:
                entry["weapon_select"] = int(wpn[0, t_i])
            seq.append(entry)
        return seq

    def _sanitize_step_result(self, step_res: EngineStepResult) -> EngineStepResult:
        """Replace non-finite latents/RGB/telemetry with the last valid finite state (or zeros)."""
        if step_res.is_finite:
            return step_res

        if self._last_finite_step_result is not None:
            prev = self._last_finite_step_result
            return EngineStepResult(
                latent=prev.latent.copy(),
                all_latents=prev.all_latents.copy(),
                rgb=prev.rgb.copy() if prev.rgb is not None else None,
                all_rgb=prev.all_rgb.copy() if prev.all_rgb is not None else None,
                telemetry={
                    k: (v.copy() if isinstance(v, np.ndarray) else v)
                    for k, v in prev.telemetry.items()
                },
                latent_rms=step_res.latent_rms,
                is_finite=False,
                extra=dict(step_res.extra),
            )

        obs_cfg = self.config.observation
        v = self.config.scenario.num_views
        zero_all_lat = np.zeros(
            (v, obs_cfg.latent_channels, obs_cfg.latent_height, obs_cfg.latent_width),
            dtype=np.float32,
        )
        zero_all_rgb = (
            np.zeros((v, obs_cfg.image_height, obs_cfg.image_width, 3), dtype=np.uint8)
            if self.config.engine.decode_rgb
            else None
        )
        alive = np.asarray(step_res.telemetry.get("alive", np.ones(10, dtype=bool)), dtype=bool).copy()
        pos = np.nan_to_num(
            np.asarray(step_res.telemetry.get("player_positions", np.zeros((10, 3))), dtype=np.float32),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        hp = np.clip(
            np.nan_to_num(
                np.asarray(step_res.telemetry.get("player_hp", np.zeros(10)), dtype=np.float32),
                nan=0.0,
                posinf=100.0,
                neginf=0.0,
            ),
            0.0,
            100.0,
        )
        bc = np.nan_to_num(
            np.asarray(step_res.telemetry.get("bomb_coords", np.zeros(3)), dtype=np.float32),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        return EngineStepResult(
            latent=zero_all_lat[0].copy(),
            all_latents=zero_all_lat,
            rgb=zero_all_rgb[0].copy() if zero_all_rgb is not None else None,
            all_rgb=zero_all_rgb,
            telemetry={
                "alive": alive,
                "player_positions": pos,
                "player_hp": hp,
                "bomb_planted": bool(step_res.telemetry.get("bomb_planted", False)),
                "bomb_coords": bc,
                "is_ct": default_team_mask_is_ct(self._active_ego_slot, self._active_ego_team),
            },
            latent_rms=step_res.latent_rms,
            is_finite=False,
            extra=dict(step_res.extra),
        )

    def _format_observation(self, step_res: EngineStepResult) -> Any:
        safe_res = self._sanitize_step_result(step_res)
        mode = self.config.observation.mode
        if mode == "rgb":
            if safe_res.rgb is None:
                raise RuntimeError("Engine did not produce RGB frame in observation.mode='rgb'")
            return safe_res.rgb.copy()
        if mode == "latent":
            return safe_res.latent.copy()
        if mode == "rgb+telemetry":
            if safe_res.rgb is None:
                raise RuntimeError(
                    "Engine did not produce RGB frame in observation.mode='rgb+telemetry'"
                )
            tel = safe_res.telemetry
            return {
                "rgb": safe_res.rgb.copy(),
                "latent": safe_res.latent.copy(),
                "alive": np.asarray(tel["alive"], dtype=bool).copy(),
                "player_positions": np.asarray(tel["player_positions"], dtype=np.float32).copy(),
                "player_hp": np.asarray(tel["player_hp"], dtype=np.float32).copy(),
                "bomb_planted": bool(tel["bomb_planted"]),
                "bomb_coords": np.asarray(tel["bomb_coords"], dtype=np.float32).copy(),
                "step": int(np.clip(self._step_count, 0, MAX_EPISODE_STEPS_LIMIT)),
                "ego_slot": int(self._active_ego_slot),
                "map_name": str(self._current_map),
            }
        raise ValueError(f"Unsupported observation mode: {mode!r}")

    def _build_non_ego_actions(self, step_idx: int) -> list[dict[str, Any]]:
        num_non_ego = self.config.scenario.num_views - 1
        if num_non_ego <= 0:
            return []

        opp_mode = self.config.action.opponent_controller
        actions: list[dict[str, Any]] = []
        for idx in range(num_non_ego):
            view_i = idx + 1
            if opp_mode == "replay":
                if self._replay_view_actions is None:
                    raise ValueError(
                        "action.opponent_controller='replay' requires shard-backed replay actions "
                        "or options['replay_view_actions']."
                    )
                dp_arr = np.asarray(self._replay_view_actions["delta_pitch"])
                if view_i < dp_arr.shape[0] and step_idx < dp_arr.shape[1]:
                    raw_act: dict[str, Any] = {
                        "delta_pitch": float(self._replay_view_actions["delta_pitch"][view_i, step_idx]),
                        "delta_yaw": float(self._replay_view_actions["delta_yaw"][view_i, step_idx]),
                        "buttons": self._replay_view_actions["buttons"][view_i, step_idx],
                    }
                    if "weapon_class" in self._replay_view_actions:
                        raw_act["weapon_class"] = int(
                            self._replay_view_actions["weapon_class"][view_i, step_idx]
                        )
                    elif "weapon_select" in self._replay_view_actions:
                        raw_act["weapon_select"] = int(
                            self._replay_view_actions["weapon_select"][view_i, step_idx]
                        )
                    actions.append(
                        normalize_to_continuous_action(
                            raw_act,
                            mode="continuous",
                            action_space=self.action_space_spec,
                        )
                    )
                else:
                    actions.append(
                        make_noop_action("continuous", self.action_space_spec)
                    )
                continue

            bot = self._opponent_bots[idx]
            source_res = self._last_finite_step_result or self._last_step_result
            view_rgb = (
                source_res.all_rgb[view_i]
                if (
                    source_res is not None
                    and source_res.all_rgb is not None
                    and view_i < source_res.all_rgb.shape[0]
                )
                else None
            )
            bot_obs = {"rgb": view_rgb} if view_rgb is not None else {}
            bot_info = {"step": step_idx, "view_idx": view_i, "map_name": self._current_map}
            raw_bot_act = bot.act(bot_obs, bot_info)
            act_mode = "discrete" if "pitch_bin" in raw_bot_act else "continuous"
            actions.append(
                normalize_to_continuous_action(
                    raw_bot_act,
                    mode=act_mode,
                    action_space=self.action_space_spec,
                )
            )
        return actions

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        if self._closed:
            raise RuntimeError("Cannot call reset() on a closed DreamedCS2Env.")

        if seed is not None:
            self._rng = np.random.default_rng(int(seed))
            self._current_seed = int(seed)
        else:
            self._current_seed = int(self._rng.integers(0, 2**31 - 1))

        opts = dict(options) if options is not None else {}
        requested_map_raw = opts.get("map_name") if opts.get("map_name") is not None else opts.get("map")
        requested_map: str | None = None
        if requested_map_raw is not None:
            requested_map = str(requested_map_raw)
            if requested_map not in self.config.scenario.maps:
                raise ValueError(
                    f"Requested map={requested_map!r} is not in configured scenario.maps="
                    f"{list(self.config.scenario.maps)}"
                )
            self._current_map = requested_map
        else:
            map_idx = int(self._rng.integers(0, len(self.config.scenario.maps)))
            self._current_map = self.config.scenario.maps[map_idx]

        context = opts.get("context")
        self._replay_view_actions = None
        if context is None and self._shard_entries:
            context, self._replay_view_actions, shard_map = self._sample_shard_context(
                requested_map=requested_map,
            )
            if requested_map is None and shard_map is not None:
                self._current_map = shard_map
        elif isinstance(opts.get("replay_view_actions"), Mapping):
            self._replay_view_actions = dict(opts["replay_view_actions"])

        if (
            self.config.scenario.num_views > 1
            and self.config.action.opponent_controller == "replay"
            and self._replay_view_actions is None
        ):
            raise ValueError(
                "action.opponent_controller='replay' with scenario.num_views > 1 requires "
                "shard-backed replay actions (with frames > context_frames) or "
                "options['replay_view_actions']."
            )

        if isinstance(opts.get("replay_actions"), Sequence):
            self._ego_replay_actions = [dict(a) for a in opts["replay_actions"]]
        else:
            self._ego_replay_actions = self._extract_ego_replay_sequence(self._replay_view_actions)

        step_res = self.engine.reset(seed=self._current_seed, context=context)
        self._step_count = 0
        self._has_reset = True

        self._active_ego_slot = int(step_res.extra.get("ego_slot", self.config.scenario.ego_slot))
        if "is_ct" in step_res.telemetry and step_res.telemetry["is_ct"] is not None:
            is_ct_arr = np.asarray(step_res.telemetry["is_ct"], dtype=bool)
            self._active_ego_team = (
                "CT" if bool(is_ct_arr[self._active_ego_slot]) else "T"
            )
        else:
            self._active_ego_team = self.config.scenario.ego_team

        self._last_step_result = None
        self._last_finite_step_result = None
        safe_init_res = self._sanitize_step_result(step_res)
        self._last_step_result = step_res
        self._last_finite_step_result = safe_init_res

        self.reward_computer.reset(
            safe_init_res.telemetry,
            map_name=self._current_map,
            ego_slot=self._active_ego_slot,
            ego_team=self._active_ego_team,
        )

        for idx, bot in enumerate(self._opponent_bots):
            view_i = idx + 1
            view_rgb = (
                safe_init_res.all_rgb[view_i]
                if safe_init_res.all_rgb is not None and view_i < safe_init_res.all_rgb.shape[0]
                else None
            )
            bot.reset(
                {"rgb": view_rgb} if view_rgb is not None else {},
                {
                    "seed": self._current_seed + view_i,
                    "step": 0,
                    "view_idx": view_i,
                    "map_name": self._current_map,
                },
            )

        self._ep_return = 0.0
        self._ep_kills = 0
        self._ep_deaths = 0
        self._ep_damage_dealt = 0.0
        self._ep_damage_taken = 0.0
        self._ep_bomb_events = 0
        self._ep_reward_terms = zero_reward_terms()

        obs = self._format_observation(step_res)
        next_replay = self._ego_replay_actions[0] if self._ego_replay_actions else None
        info: dict[str, Any] = {
            "seed": self._current_seed,
            "step": 0,
            "ego_slot": self._active_ego_slot,
            "ego_team": self._active_ego_team,
            "map_name": self._current_map,
            "opponent_controller": self.config.action.opponent_controller
            if self.config.scenario.num_views > 1
            else "none",
            "telemetry": safe_init_res.telemetry,
            "latent_rms": step_res.latent_rms,
            "is_finite": step_res.is_finite,
            "reward_terms": zero_reward_terms(),
            "replay_actions": list(self._ego_replay_actions),
            "replay_action": next_replay,
            "termination_reason": None,
            "truncation_reason": None,
            "engine_extra": step_res.extra,
        }
        return obs, info

    def step(self, action: Mapping[str, Any]) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        if self._closed:
            raise RuntimeError("Cannot call step() on a closed DreamedCS2Env.")
        if not self._has_reset or self._last_finite_step_result is None:
            raise RuntimeError("DreamedCS2Env.reset() must be called before step().")

        ego_cont = normalize_to_continuous_action(
            action,
            mode=self.config.action.mode,
            action_space=self.action_space_spec,
        )
        non_ego_cont = self._build_non_ego_actions(self._step_count)
        view_actions = [ego_cont, *non_ego_cont]

        prev_tel = self._last_finite_step_result.telemetry
        prev_alive = np.asarray(prev_tel["alive"], dtype=bool)
        prev_hp = np.where(
            prev_alive,
            np.clip(np.nan_to_num(np.asarray(prev_tel["player_hp"], dtype=np.float32), nan=0.0), 0.0, 100.0),
            0.0,
        )
        prev_bomb = bool(prev_tel["bomb_planted"])

        step_res = self.engine.step(view_actions)
        self._step_count += 1
        self._last_step_result = step_res

        ego_slot = self._active_ego_slot
        terminated = False
        truncated = False
        objective_completed = False
        # A T-side ego whose plant is still standing when the horizon expires has done its job.
        ego_t_bomb_planted = False
        termination_reason: str | None = None
        truncation_reason: str | None = None

        if not step_res.is_finite:
            truncated = True
            truncation_reason = "non_finite_latent"
            reward = 0.0
            reward_terms = zero_reward_terms()
            safe_res = self._sanitize_step_result(step_res)
        else:
            safe_res = step_res
            self._last_finite_step_result = step_res
            reward, reward_terms = self.reward_computer.compute(
                step_res.telemetry,
                step=self._step_count,
            )
            if step_res.latent_rms > self.config.engine.max_latent_norm:
                truncated = True
                truncation_reason = "latent_drift"

            is_ct = (
                np.asarray(step_res.telemetry["is_ct"], dtype=bool)
                if "is_ct" in step_res.telemetry and step_res.telemetry["is_ct"] is not None
                else default_team_mask_is_ct(ego_slot, self._active_ego_team)
            )
            ego_is_ct = bool(is_ct[ego_slot])
            enemy_mask = is_ct != ego_is_ct

            curr_alive = np.asarray(step_res.telemetry["alive"], dtype=bool)
            curr_hp = np.where(
                curr_alive,
                np.clip(np.asarray(step_res.telemetry["player_hp"], dtype=np.float32), 0.0, 100.0),
                0.0,
            )
            curr_bomb = bool(step_res.telemetry["bomb_planted"])
            bomb_exploded = bool(step_res.telemetry.get("bomb_exploded", False))
            ego_t_bomb_planted = curr_bomb and not ego_is_ct

            # Track raw gameplay counts independently of reward weights.
            step_kills = int(np.sum(prev_alive[enemy_mask] & (~curr_alive[enemy_mask])))
            step_deaths = int(bool(prev_alive[ego_slot] and (not curr_alive[ego_slot])))
            step_dmg_dealt = float(np.sum(np.maximum(0.0, prev_hp[enemy_mask] - curr_hp[enemy_mask])))
            step_dmg_taken = float(max(0.0, prev_hp[ego_slot] - curr_hp[ego_slot]))
            step_bomb_ev = int((prev_bomb != curr_bomb) or bomb_exploded)

            self._ep_kills += step_kills
            self._ep_deaths += step_deaths
            self._ep_damage_dealt += step_dmg_dealt
            self._ep_damage_taken += step_dmg_taken
            self._ep_bomb_events += step_bomb_ev

            if not bool(curr_alive[ego_slot]):
                terminated = True
                termination_reason = "ego_death"
                objective_completed = False
            elif prev_bomb and bomb_exploded:
                terminated = True
                termination_reason = "objective_resolved"
                objective_completed = not ego_is_ct
            elif prev_bomb and (not curr_bomb):
                # Bomb defused: CT completed the objective; T lost the objective.
                terminated = True
                termination_reason = "objective_resolved"
                objective_completed = ego_is_ct
            elif (not bool(np.any(curr_alive[enemy_mask]))) and not (ego_is_ct and curr_bomb):
                terminated = True
                termination_reason = "enemies_eliminated"
                objective_completed = True
            elif bool(step_res.telemetry.get("round_over", False)):
                terminated = True
                termination_reason = "objective_resolved"
                winner = str(step_res.telemetry.get("winner", "")).strip().upper()
                if winner in ("CT", "T"):
                    objective_completed = winner == ("CT" if ego_is_ct else "T")
                elif reward_terms["bomb_event"] != 0.0:
                    objective_completed = reward_terms["bomb_event"] > 0.0
                else:
                    objective_completed = False

        if not truncated and self._step_count >= self.config.scenario.max_episode_steps:
            truncated = True
            truncation_reason = "max_episode_steps"
            if not terminated:
                objective_completed = ego_t_bomb_planted

        self._ep_return += float(reward)
        for k in REWARD_TERM_NAMES:
            self._ep_reward_terms[k] += float(reward_terms[k])

        obs = self._format_observation(step_res)
        next_replay = (
            self._ego_replay_actions[self._step_count]
            if self._step_count < len(self._ego_replay_actions)
            else None
        )
        info: dict[str, Any] = {
            "seed": self._current_seed,
            "step": self._step_count,
            "ego_slot": ego_slot,
            "ego_team": self._active_ego_team,
            "map_name": self._current_map,
            "opponent_controller": self.config.action.opponent_controller
            if self.config.scenario.num_views > 1
            else "none",
            "telemetry": safe_res.telemetry,
            "latent_rms": step_res.latent_rms,
            "is_finite": step_res.is_finite,
            "reward_terms": reward_terms,
            "replay_action": next_replay,
            "termination_reason": termination_reason,
            "truncation_reason": truncation_reason,
            "engine_extra": step_res.extra,
        }
        if terminated or truncated:
            info["episode"] = {
                "return": float(self._ep_return),
                "length": int(self._step_count),
                "survival_seconds": float(self._step_count) / float(self.config.scenario.step_hz),
                "kills": int(self._ep_kills),
                "deaths": int(self._ep_deaths),
                "damage_dealt": float(self._ep_damage_dealt),
                "damage_taken": float(self._ep_damage_taken),
                "damage_delta": float(self._ep_damage_dealt - self._ep_damage_taken),
                "bomb_events": int(self._ep_bomb_events),
                "objective_completed": bool(objective_completed),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "termination_reason": termination_reason,
                "truncation_reason": truncation_reason,
                "reward_terms": dict(self._ep_reward_terms),
            }

        return obs, float(reward), bool(terminated), bool(truncated), info

    def close(self) -> None:
        if not self._closed:
            self.engine.close()
            self._closed = True

    def __enter__(self) -> DreamedCS2Env:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


def evaluate_bot(
    env: DreamedCS2Env,
    bot: BotPolicy,
    *,
    num_episodes: int = 8,
    seed: int = 0,
    maps: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run closed-loop episodes of `bot` inside `env` and return aggregated benchmark metrics."""
    if int(num_episodes) < 1:
        raise ValueError(f"num_episodes must be >= 1, got {num_episodes}")

    if maps is not None:
        map_pool = tuple(maps)
    elif env.available_shard_maps:
        map_pool = env.available_shard_maps
    else:
        map_pool = env.config.scenario.maps

    if not map_pool:
        raise ValueError("Map pool for evaluate_bot must be non-empty")

    episodes: list[dict[str, Any]] = []
    for ep_idx in range(int(num_episodes)):
        ep_seed = int(seed) + ep_idx
        target_map = str(map_pool[ep_idx % len(map_pool)])

        obs, info = env.reset(seed=ep_seed, options={"map": target_map})
        actual_map = str(info["map_name"])
        bot.reset(obs, info)

        terminated = False
        truncated = False
        latent_rms_trace: list[float] = []
        if math.isfinite(float(info["latent_rms"])):
            latent_rms_trace.append(float(info["latent_rms"]))

        while not (terminated or truncated):
            action = bot.act(obs, info)
            obs, _, terminated, truncated, info = env.step(action)
            if math.isfinite(float(info["latent_rms"])):
                latent_rms_trace.append(float(info["latent_rms"]))

        ep_summary = dict(info["episode"])
        trunc_reason = ep_summary["truncation_reason"]
        drift_truncated = trunc_reason in ("latent_drift", "non_finite_latent")
        objective_completed = bool(ep_summary.get("objective_completed", False))
        mean_rms = float(np.mean(latent_rms_trace)) if latent_rms_trace else float("inf")
        max_rms = float(np.max(latent_rms_trace)) if latent_rms_trace else float("inf")

        episodes.append(
            {
                "episode_idx": ep_idx,
                "seed": ep_seed,
                "map_name": actual_map,
                "return": ep_summary["return"],
                "length": ep_summary["length"],
                "survival_seconds": ep_summary["survival_seconds"],
                "kills": ep_summary["kills"],
                "deaths": ep_summary["deaths"],
                "damage_dealt": ep_summary["damage_dealt"],
                "damage_taken": ep_summary["damage_taken"],
                "damage_delta": ep_summary["damage_delta"],
                "bomb_events": ep_summary["bomb_events"],
                "objective_completed": objective_completed,
                "terminated": ep_summary["terminated"],
                "truncated": ep_summary["truncated"],
                "termination_reason": ep_summary["termination_reason"],
                "truncation_reason": trunc_reason,
                "drift_truncated": bool(drift_truncated),
                "mean_latent_rms": mean_rms,
                "max_latent_rms": max_rms,
                "reward_terms": ep_summary["reward_terms"],
            }
        )

    returns = np.array([ep["return"] for ep in episodes], dtype=np.float64)
    lengths = np.array([ep["length"] for ep in episodes], dtype=np.float64)
    surv_secs = np.array([ep["survival_seconds"] for ep in episodes], dtype=np.float64)
    dmg_deltas = np.array([ep["damage_delta"] for ep in episodes], dtype=np.float64)
    drift_flags = np.array([ep["drift_truncated"] for ep in episodes], dtype=np.float64)
    obj_flags = np.array([ep["objective_completed"] for ep in episodes], dtype=np.float64)

    total_kills = int(sum(ep["kills"] for ep in episodes))
    total_deaths = int(sum(ep["deaths"] for ep in episodes))
    kd_ratio = float(total_kills) / float(max(1, total_deaths))

    finite_means = [ep["mean_latent_rms"] for ep in episodes if math.isfinite(ep["mean_latent_rms"])]
    finite_maxes = [ep["max_latent_rms"] for ep in episodes if math.isfinite(ep["max_latent_rms"])]

    reward_terms_mean = {
        k: float(np.mean([ep["reward_terms"][k] for ep in episodes])) for k in REWARD_TERM_NAMES
    }

    per_map: dict[str, dict[str, Any]] = {}
    for m in dict.fromkeys(ep["map_name"] for ep in episodes):
        sub = [ep for ep in episodes if ep["map_name"] == m]
        m_kills = int(sum(ep["kills"] for ep in sub))
        m_deaths = int(sum(ep["deaths"] for ep in sub))
        per_map[m] = {
            "episodes": len(sub),
            "mean_return": float(np.mean([ep["return"] for ep in sub])),
            "mean_length": float(np.mean([ep["length"] for ep in sub])),
            "kills": m_kills,
            "deaths": m_deaths,
            "kd_ratio": float(m_kills) / float(max(1, m_deaths)),
            "objective_completion_rate": float(np.mean([ep["objective_completed"] for ep in sub])),
            "drift_truncation_rate": float(np.mean([ep["drift_truncated"] for ep in sub])),
        }

    drift_rate = float(np.mean(drift_flags))
    return {
        "num_episodes": len(episodes),
        "seed": int(seed),
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "min_return": float(np.min(returns)),
        "max_return": float(np.max(returns)),
        "mean_length": float(np.mean(lengths)),
        "mean_survival_seconds": float(np.mean(surv_secs)),
        "total_kills": total_kills,
        "total_deaths": total_deaths,
        "kd_ratio": kd_ratio,
        "mean_damage_delta": float(np.mean(dmg_deltas)),
        "objective_completion_rate": float(np.mean(obj_flags)),
        "drift_truncation_rate": drift_rate,
        "drift_free_survival_rate": float(1.0 - drift_rate),
        "mean_latent_rms": float(np.mean(finite_means)) if finite_means else float("inf"),
        "max_latent_rms": float(np.max(finite_maxes)) if finite_maxes else float("inf"),
        "reward_terms_mean": reward_terms_mean,
        "per_map": per_map,
        "episodes": episodes,
    }


def load_bot_from_spec(
    spec: str,
    config: DreamedEnvConfig | None = None,
    *,
    seed: int = 0,
    device: str | None = None,
    allow_unsafe_pickle: bool = False,
) -> BotPolicy:
    """Instantiate a built-in (`noop`, `random`, `replay`, `stage2:<ckpt>`) or `module:factory` bot."""
    cfg = config or DreamedEnvConfig()
    clean_spec = str(spec).strip()
    if not clean_spec:
        raise ValueError("Bot spec must not be empty")

    lower = clean_spec.lower()
    if lower == "noop":
        return NoopBot(action_mode=cfg.action.mode)
    if lower == "random":
        return RandomBot(action_mode=cfg.action.mode, seed=seed)
    if lower == "replay":
        return ReplayBot(action_mode=cfg.action.mode)
    if lower.startswith("stage2:"):
        ckpt_path = clean_spec.split(":", 1)[1].strip()
        if not ckpt_path:
            raise ValueError("Expected checkpoint path after 'stage2:', e.g. 'stage2:path/to/ckpt.pt'")
        eff_dev = device if device is not None else cfg.engine.device
        return Stage2PolicyBot(
            ckpt_path,
            action_mode=cfg.action.mode,
            device=eff_dev,
            allow_unsafe_pickle=allow_unsafe_pickle,
        )

    if ":" not in clean_spec:
        raise ValueError(
            f"Invalid bot spec {clean_spec!r}; expected 'noop', 'random', 'replay', "
            "'stage2:<checkpoint>', or '<module_or_file.py>:<factory>'."
        )

    mod_target, attr_name = clean_spec.rsplit(":", 1)
    mod_target = mod_target.strip()
    attr_name = attr_name.strip()
    if not mod_target or not attr_name:
        raise ValueError(f"Malformed bot spec {clean_spec!r}")

    if mod_target.endswith(".py") or "/" in mod_target or "\\" in mod_target:
        file_path = Path(mod_target).resolve()
        if not file_path.exists():
            raise FileNotFoundError(f"Bot module file not found: {file_path}")
        mod_spec = importlib.util.spec_from_file_location(file_path.stem, file_path)
        if mod_spec is None or mod_spec.loader is None:
            raise ImportError(f"Could not load Python module spec from {file_path}")
        module = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(mod_target)

    if not hasattr(module, attr_name):
        raise AttributeError(f"Module {mod_target!r} has no attribute {attr_name!r}")
    factory = getattr(module, attr_name)

    if callable(factory):
        sig = inspect.signature(factory)
        kwargs: dict[str, Any] = {}
        if "config" in sig.parameters:
            kwargs["config"] = cfg
        if "seed" in sig.parameters:
            kwargs["seed"] = seed
        bot = factory(**kwargs)
    else:
        bot = factory

    if not isinstance(bot, BotPolicy):
        raise TypeError(
            f"Loaded object from {clean_spec!r} ({type(bot).__name__}) does not implement "
            "BotPolicy ('reset(obs, info)' and 'act(obs, info)')."
        )
    return bot


__all__ = [
    "BotPolicy",
    "NoopBot",
    "RandomBot",
    "ReplayBot",
    "Stage2PolicyBot",
    "DreamedCS2Env",
    "evaluate_bot",
    "load_bot_from_spec",
]
