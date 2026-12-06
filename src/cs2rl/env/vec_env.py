"""Batched `VectorizedDreamedCS2Env` for high-throughput Stage 4 RL rollouts."""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cs2rl.data.parquet_trajectory import NormStats
from cs2rl.data.world_dataset import load_world_latent_shard
from cs2rl.env.config import (
    MAX_EPISODE_STEPS_LIMIT,
    ActionConfig,
    DreamedEnvConfig,
    ObservationConfig,
)
from cs2rl.env.dreamed_env import (
    BotPolicy,
    DreamedCS2Env,
    NoopBot,
    RandomBot,
    Stage2PolicyBot,
    _load_stage2_policy_checkpoint,
    _ShardEntry,
)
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
    Box,
    Dict,
    MultiBinary,
    Space,
    build_action_space,
    build_observation_space,
    make_noop_action,
    normalize_to_continuous_action,
)
from cs2rl.models.action_space import NUM_WEAPON_CLASSES, ActionSpace
from cs2rl.models.policy import VisualActionPolicy


class _BatchedStringSpace(Space):
    """Sequence-of-strings descriptor for `map_name` in batched `rgb+telemetry` observations."""

    def __init__(self, num_envs: int, choices: tuple[str, ...] = ("de_dust2",)) -> None:
        self.num_envs = int(num_envs)
        self.choices = choices if choices else ("de_dust2",)
        self.shape = (self.num_envs,)
        self.dtype = None

    def sample(self, rng: np.random.Generator | None = None) -> list[str]:
        gen = rng if rng is not None else np.random.default_rng()
        idxs = gen.integers(0, len(self.choices), size=self.num_envs)
        return [self.choices[int(i)] for i in idxs]

    def contains(self, x: Any) -> bool:
        if isinstance(x, (str, bytes)) or not isinstance(x, (Sequence, np.ndarray)):
            return False
        if len(x) != self.num_envs:
            return False
        return all(isinstance(item, str) and len(item) > 0 for item in x)


def build_batched_observation_space(
    obs_cfg: ObservationConfig,
    *,
    num_envs: int,
    num_players: int = 10,
    max_steps: int = 160,
    maps: tuple[str, ...] = ("de_dust2",),
) -> Space:
    """Build the batched `(B, ...)` observation space for `VectorizedDreamedCS2Env`."""
    b = int(num_envs)
    rgb_space = Box(
        low=0,
        high=255,
        shape=(b, obs_cfg.image_height, obs_cfg.image_width, 3),
        dtype=np.uint8,
    )
    latent_space = Box(
        low=-np.inf,
        high=np.inf,
        shape=(b, obs_cfg.latent_channels, obs_cfg.latent_height, obs_cfg.latent_width),
        dtype=np.float32,
    )
    if obs_cfg.mode == "rgb":
        return rgb_space
    if obs_cfg.mode == "latent":
        return latent_space
    if obs_cfg.mode == "rgb+telemetry":
        return Dict(
            {
                "rgb": rgb_space,
                "latent": latent_space,
                "alive": MultiBinary((b, num_players), dtype=bool),
                "player_positions": Box(
                    low=-np.inf,
                    high=np.inf,
                    shape=(b, num_players, 3),
                    dtype=np.float32,
                ),
                "player_hp": Box(
                    low=0.0,
                    high=100.0,
                    shape=(b, num_players),
                    dtype=np.float32,
                ),
                "bomb_planted": MultiBinary(b, dtype=bool),
                "bomb_coords": Box(
                    low=-np.inf,
                    high=np.inf,
                    shape=(b, 3),
                    dtype=np.float32,
                ),
                "step": Box(
                    low=0,
                    high=max_steps,
                    shape=(b,),
                    dtype=np.int64,
                ),
                "ego_slot": Box(
                    low=0,
                    high=num_players - 1,
                    shape=(b,),
                    dtype=np.int64,
                ),
                "map_name": _BatchedStringSpace(b, maps),
            }
        )
    raise ValueError(f"Unsupported observation mode: {obs_cfg.mode!r}")


def build_batched_action_space(
    action_cfg: ActionConfig,
    *,
    num_envs: int,
    action_space: ActionSpace | None = None,
) -> Dict:
    """Build the batched `(B, ...)` `Dict` action space for `VectorizedDreamedCS2Env`."""
    b = int(num_envs)
    spec = action_space or ActionSpace()
    cfg = spec.config
    if action_cfg.mode == "discrete":
        return Dict(
            {
                "pitch_bin": Box(low=0, high=cfg.pitch_bins - 1, shape=(b,), dtype=np.int64),
                "yaw_bin": Box(low=0, high=cfg.yaw_bins - 1, shape=(b,), dtype=np.int64),
                "buttons": MultiBinary((b, cfg.num_buttons), dtype=np.float32),
                "weapon_class": Box(
                    low=0,
                    high=cfg.num_weapon_classes - 1,
                    shape=(b,),
                    dtype=np.int64,
                ),
            }
        )
    if action_cfg.mode == "continuous":
        return Dict(
            {
                "delta_pitch": Box(
                    low=-cfg.max_pitch_deg,
                    high=cfg.max_pitch_deg,
                    shape=(b,),
                    dtype=np.float32,
                ),
                "delta_yaw": Box(
                    low=-cfg.max_yaw_deg,
                    high=cfg.max_yaw_deg,
                    shape=(b,),
                    dtype=np.float32,
                ),
                "buttons": MultiBinary((b, cfg.num_buttons), dtype=np.float32),
                "weapon_class": Box(
                    low=0,
                    high=cfg.num_weapon_classes - 1,
                    shape=(b,),
                    dtype=np.int64,
                ),
            }
        )
    raise ValueError(f"Unsupported action mode: {action_cfg.mode!r}")


def _stack_observations(obs_list: Sequence[Any], mode: str) -> Any:
    if mode in ("rgb", "latent"):
        return np.stack(obs_list, axis=0)
    if mode == "rgb+telemetry":
        return {
            "rgb": np.stack([o["rgb"] for o in obs_list], axis=0),
            "latent": np.stack([o["latent"] for o in obs_list], axis=0),
            "alive": np.stack([o["alive"] for o in obs_list], axis=0).astype(bool),
            "player_positions": np.stack([o["player_positions"] for o in obs_list], axis=0).astype(
                np.float32
            ),
            "player_hp": np.stack([o["player_hp"] for o in obs_list], axis=0).astype(np.float32),
            "bomb_planted": np.array([bool(o["bomb_planted"]) for o in obs_list], dtype=bool),
            "bomb_coords": np.stack([o["bomb_coords"] for o in obs_list], axis=0).astype(np.float32),
            "step": np.array([int(o["step"]) for o in obs_list], dtype=np.int64),
            "ego_slot": np.array([int(o["ego_slot"]) for o in obs_list], dtype=np.int64),
            "map_name": [str(o["map_name"]) for o in obs_list],
        }
    raise ValueError(f"Unsupported observation mode: {mode!r}")


def _to_cpu_numpy(val: Any) -> np.ndarray:
    if torch.is_tensor(val):
        return val.detach().cpu().numpy()
    return np.asarray(val)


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
        else np.asarray(
            replay_view_actions.get("weapon_select", np.zeros_like(dp, dtype=np.int64)),
            dtype=np.int64,
        )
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


class VectorizedDreamedCS2Env:
    """Batched CS2 RL sandbox stepping `B >= 1` dreamed episodes in lockstep.

    Supports:
    - Batched `reset(seeds=..., options=...) -> (obs_batch, infos)`
    - Batched `step(actions) -> (obs_batch, rewards, terminateds, truncateds, infos)`
    - Automatic per-slot episode reset (`auto_reset=True`) stashing `final_observation` and
      `final_info` (plus `episode` summary) in `infos[b]`
    - Horizon curriculum via `set_max_episode_steps(steps)` (e.g. `40 -> 80 -> 160` @ 8 Hz)
    """

    def __init__(
        self,
        config: DreamedEnvConfig | Mapping[str, Any] | str | Path | None = None,
        *,
        num_envs: int = 1,
        auto_reset: bool = True,
        engine: WorldEngine | None = None,
        critic: CriticValueFn | str | Path | None = None,
        critic_norm_stats: NormStats | str | Path | None = None,
        opponent_policy: BotPolicy | VisualActionPolicy | None = None,
        use_bf16: bool | None = None,
        compile_model: bool | None = None,
        use_kv_cache: bool | None = None,
        allow_unsafe_pickle: bool = False,
    ) -> None:
        if int(num_envs) < 1:
            raise ValueError(f"num_envs must be >= 1, got {num_envs}")
        self.num_envs = int(num_envs)
        self.auto_reset = bool(auto_reset)
        self._allow_unsafe_pickle = bool(allow_unsafe_pickle)

        if config is None:
            base_cfg = DreamedEnvConfig()
        elif isinstance(config, DreamedEnvConfig):
            base_cfg = config
        elif isinstance(config, (str, Path)):
            base_cfg = DreamedEnvConfig.from_yaml(config)
        elif isinstance(config, Mapping):
            base_cfg = DreamedEnvConfig.from_dict(config)
        else:
            raise TypeError(f"Unsupported config type: {type(config).__name__}")

        eng_overrides: dict[str, Any] = {}
        if use_bf16 is not None:
            eng_overrides["use_bf16"] = bool(use_bf16)
        if compile_model is not None:
            eng_overrides["compile_model"] = bool(compile_model)
        if use_kv_cache is not None:
            eng_overrides["use_kv_cache"] = bool(use_kv_cache)
        if eng_overrides:
            base_cfg = dataclasses.replace(
                base_cfg,
                engine=dataclasses.replace(base_cfg.engine, **eng_overrides),
            )
        self.config = base_cfg
        self.max_episode_steps = int(self.config.scenario.max_episode_steps)

        self.action_space_spec = ActionSpace()
        self.single_observation_space: Space = build_observation_space(
            self.config.observation,
            num_players=10,
            max_steps=MAX_EPISODE_STEPS_LIMIT,
            maps=self.config.scenario.maps,
        )
        self.single_action_space: Dict = build_action_space(
            self.config.action,
            self.action_space_spec,
        )
        self.observation_space: Space = build_batched_observation_space(
            self.config.observation,
            num_envs=self.num_envs,
            num_players=10,
            max_steps=MAX_EPISODE_STEPS_LIMIT,
            maps=self.config.scenario.maps,
        )
        self.action_space: Dict = build_batched_action_space(
            self.config.action,
            num_envs=self.num_envs,
            action_space=self.action_space_spec,
        )

        if engine is not None:
            if self.num_envs > 1:
                missing = [
                    name
                    for name in ("reset_batch", "step_batch", "reset_slots")
                    if not callable(getattr(engine, name, None))
                ]
                if missing:
                    raise TypeError(
                        f"Provided engine must implement {', '.join(missing)} when num_envs > 1."
                    )
            else:
                has_single = callable(getattr(engine, "reset", None)) and callable(
                    getattr(engine, "step", None)
                )
                has_batched = (
                    callable(getattr(engine, "reset_batch", None))
                    and callable(getattr(engine, "step_batch", None))
                    and (not self.auto_reset or callable(getattr(engine, "reset_slots", None)))
                )
                if not (has_single or has_batched):
                    raise TypeError(
                        "Provided engine must implement WorldEngine (reset/step) or batched "
                        "(reset_batch/step_batch/reset_slots) methods."
                    )
            self.engine: Any = engine
        elif self.config.engine.backend == "mock":
            self.engine = MockWorldEngine(self.config)
        elif self.config.engine.backend == "factdit":
            self.engine = FactDiTWorldEngine(
                self.config,
                use_bf16=self.config.engine.use_bf16,
                compile_model=self.config.engine.compile_model,
                use_kv_cache=self.config.engine.use_kv_cache,
                allow_unsafe_pickle=self._allow_unsafe_pickle,
            )
        else:
            raise ValueError(f"Unsupported engine backend: {self.config.engine.backend!r}")

        rc_device = self.config.engine.device if self.config.engine.backend == "factdit" else "cpu"
        first_rc = RewardComputer(
            self.config.reward,
            ego_slot=self.config.scenario.ego_slot,
            ego_team=self.config.scenario.ego_team,
            step_hz=self.config.scenario.step_hz,
            critic=critic,
            norm_stats=critic_norm_stats,
            device=rc_device,
            allow_unsafe_pickle=self._allow_unsafe_pickle,
        )
        self.reward_computers: list[RewardComputer] = [first_rc]
        for _ in range(1, self.num_envs):
            self.reward_computers.append(
                RewardComputer(
                    self.config.reward,
                    ego_slot=self.config.scenario.ego_slot,
                    ego_team=self.config.scenario.ego_team,
                    step_hz=self.config.scenario.step_hz,
                    critic=first_rc.critic,
                    norm_stats=first_rc.norm_stats,
                    device=rc_device,
                    allow_unsafe_pickle=self._allow_unsafe_pickle,
                )
            )

        self._opponent_bots: list[list[BotPolicy]] = self._init_all_opponent_controllers(
            opponent_policy
        )
        self._shard_entries: list[_ShardEntry] = DreamedCS2Env._discover_shards(
            self.config.scenario.shards_dir,
            known_maps=self.config.scenario.maps,
        )

        self._slot_rngs: list[np.random.Generator] = [
            np.random.default_rng(b) for b in range(self.num_envs)
        ]
        self._has_reset = False
        self._closed = False

        self._step_counts = np.zeros(self.num_envs, dtype=np.int64)
        self._current_seeds: list[int] = [0] * self.num_envs
        self._current_maps: list[str] = [self.config.scenario.maps[0]] * self.num_envs
        self._active_ego_slots: list[int] = [self.config.scenario.ego_slot] * self.num_envs
        self._active_ego_teams: list[str] = [self.config.scenario.ego_team] * self.num_envs
        self._last_step_results: list[EngineStepResult | None] = [None] * self.num_envs
        self._last_finite_step_results: list[EngineStepResult | None] = [None] * self.num_envs
        self._replay_view_actions: list[dict[str, np.ndarray] | None] = [None] * self.num_envs
        self._sticky_replay_view_actions: list[dict[str, np.ndarray] | None] = [
            None
        ] * self.num_envs
        self._ego_replay_actions: list[list[dict[str, Any]]] = [[] for _ in range(self.num_envs)]
        self._sticky_ego_replay_actions: list[list[dict[str, Any]] | None] = [
            None
        ] * self.num_envs

        self._ep_returns = np.zeros(self.num_envs, dtype=np.float64)
        self._ep_kills = np.zeros(self.num_envs, dtype=np.int64)
        self._ep_deaths = np.zeros(self.num_envs, dtype=np.int64)
        self._ep_damage_dealt = np.zeros(self.num_envs, dtype=np.float64)
        self._ep_damage_taken = np.zeros(self.num_envs, dtype=np.float64)
        self._ep_bomb_events = np.zeros(self.num_envs, dtype=np.int64)
        self._ep_reward_terms: list[dict[str, float]] = [
            zero_reward_terms() for _ in range(self.num_envs)
        ]

    @property
    def available_shard_maps(self) -> tuple[str, ...]:
        """Known map names present in `shards_dir` (intersected with `scenario.maps` order)."""
        present = {e.map_name for e in self._shard_entries if e.map_name is not None}
        if not present:
            return ()
        return tuple(m for m in self.config.scenario.maps if m in present)

    def set_max_episode_steps(self, steps: int) -> int:
        """Update `max_episode_steps` dynamically for Stage 4 horizon curriculum (`1..160` @ 8 Hz)."""
        new_steps = int(steps)
        if not (1 <= new_steps <= MAX_EPISODE_STEPS_LIMIT):
            raise ValueError(
                f"max_episode_steps must be in [1, {MAX_EPISODE_STEPS_LIMIT}], got {steps}"
            )
        self.max_episode_steps = new_steps
        self.config = dataclasses.replace(
            self.config,
            scenario=dataclasses.replace(self.config.scenario, max_episode_steps=new_steps),
        )
        if hasattr(self.engine, "config") and isinstance(self.engine.config, DreamedEnvConfig):
            self.engine.config = self.config

        self.single_observation_space = build_observation_space(
            self.config.observation,
            num_players=10,
            max_steps=MAX_EPISODE_STEPS_LIMIT,
            maps=self.config.scenario.maps,
        )
        self.observation_space = build_batched_observation_space(
            self.config.observation,
            num_envs=self.num_envs,
            num_players=10,
            max_steps=MAX_EPISODE_STEPS_LIMIT,
            maps=self.config.scenario.maps,
        )
        return self.max_episode_steps

    def _init_all_opponent_controllers(
        self,
        opponent_policy: BotPolicy | VisualActionPolicy | None,
    ) -> list[list[BotPolicy]]:
        num_non_ego = max(0, self.config.scenario.num_views - 1)
        if num_non_ego == 0:
            return [[] for _ in range(self.num_envs)]

        mode = self.config.action.opponent_controller
        if mode == "policy":
            shared_policy: VisualActionPolicy | None = None
            if isinstance(opponent_policy, VisualActionPolicy):
                shared_policy = opponent_policy
            elif opponent_policy is None and self.config.action.opponent_checkpoint is not None:
                eff_dev = (
                    self.config.engine.device if self.config.engine.backend == "factdit" else "cpu"
                )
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

            all_bots: list[list[BotPolicy]] = []
            for b in range(self.num_envs):
                slot_bots: list[BotPolicy] = []
                for idx in range(num_non_ego):
                    if shared_policy is not None:
                        slot_bots.append(Stage2PolicyBot(shared_policy, action_mode="continuous"))
                    elif isinstance(opponent_policy, Stage2PolicyBot):
                        slot_bots.append(
                            Stage2PolicyBot(
                                opponent_policy.policy,
                                action_mode="continuous",
                                context_len=opponent_policy.context_len,
                                button_threshold=opponent_policy.button_threshold,
                                zero_prev_action=opponent_policy.zero_prev_action,
                            )
                        )
                    else:
                        assert opponent_policy is not None and not isinstance(
                            opponent_policy, VisualActionPolicy
                        )
                        is_first = b == 0 and idx == 0
                        slot_bots.append(
                            opponent_policy if is_first else copy.deepcopy(opponent_policy)
                        )
                all_bots.append(slot_bots)
            return all_bots

        if mode == "random":
            return [
                [RandomBot(action_mode="continuous", seed=1000 + idx) for idx in range(num_non_ego)]
                for _ in range(self.num_envs)
            ]
        if mode in ("noop", "replay"):
            return [
                [
                    NoopBot(action_mode="continuous", action_space=self.action_space_spec)
                    for _ in range(num_non_ego)
                ]
                for _ in range(self.num_envs)
            ]
        raise ValueError(f"Unsupported opponent_controller: {mode!r}")

    def _sample_shard_context_for_slot(
        self,
        slot_rng: np.random.Generator,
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
                    avail = sorted(
                        {e.map_name for e in self._shard_entries if e.map_name is not None}
                    )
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

        chosen = candidates[int(slot_rng.integers(0, len(candidates)))]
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
                else int(slot_rng.integers(0, lat.shape[0]))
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
        wpn_key = (
            "weapon_class"
            if "weapon_class" in item
            else ("weapon_select" if "weapon_select" in item else None)
        )
        if (
            total_t > t_ctx
            and wpn_key is not None
            and all(k in item for k in ("delta_pitch", "delta_yaw", "buttons"))
        ):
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

    def _sanitize_slot_step_result(self, b: int, step_res: EngineStepResult) -> EngineStepResult:
        if step_res.is_finite:
            return step_res

        prev = self._last_finite_step_results[b]
        if prev is not None:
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
                "is_ct": default_team_mask_is_ct(
                    self._active_ego_slots[b],
                    self._active_ego_teams[b],
                ),
            },
            latent_rms=step_res.latent_rms,
            is_finite=False,
            extra=dict(step_res.extra),
        )

    def _format_single_observation(self, b: int, step_res: EngineStepResult) -> Any:
        safe_res = self._sanitize_slot_step_result(b, step_res)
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
            clamped_step = int(np.clip(self._step_counts[b], 0, MAX_EPISODE_STEPS_LIMIT))
            return {
                "rgb": safe_res.rgb.copy(),
                "latent": safe_res.latent.copy(),
                "alive": np.asarray(tel["alive"], dtype=bool).copy(),
                "player_positions": np.asarray(tel["player_positions"], dtype=np.float32).copy(),
                "player_hp": np.asarray(tel["player_hp"], dtype=np.float32).copy(),
                "bomb_planted": bool(tel["bomb_planted"]),
                "bomb_coords": np.asarray(tel["bomb_coords"], dtype=np.float32).copy(),
                "step": clamped_step,
                "ego_slot": int(self._active_ego_slots[b]),
                "map_name": str(self._current_maps[b]),
            }
        raise ValueError(f"Unsupported observation mode: {mode!r}")

    def _build_slot_non_ego_actions(self, b: int, step_idx: int) -> list[dict[str, Any]]:
        num_non_ego = self.config.scenario.num_views - 1
        if num_non_ego <= 0:
            return []

        opp_mode = self.config.action.opponent_controller
        replay_va = self._replay_view_actions[b]
        actions: list[dict[str, Any]] = []
        for idx in range(num_non_ego):
            view_i = idx + 1
            if opp_mode == "replay":
                if replay_va is None:
                    raise ValueError(
                        "action.opponent_controller='replay' requires shard-backed replay actions "
                        "or options['replay_view_actions']."
                    )
                dp_arr = np.asarray(replay_va["delta_pitch"])
                if view_i < dp_arr.shape[0] and step_idx < dp_arr.shape[1]:
                    raw_act: dict[str, Any] = {
                        "delta_pitch": float(replay_va["delta_pitch"][view_i, step_idx]),
                        "delta_yaw": float(replay_va["delta_yaw"][view_i, step_idx]),
                        "buttons": replay_va["buttons"][view_i, step_idx],
                    }
                    if "weapon_class" in replay_va:
                        raw_act["weapon_class"] = int(replay_va["weapon_class"][view_i, step_idx])
                    elif "weapon_select" in replay_va:
                        raw_act["weapon_select"] = int(replay_va["weapon_select"][view_i, step_idx])
                    actions.append(
                        normalize_to_continuous_action(
                            raw_act,
                            mode="continuous",
                            action_space=self.action_space_spec,
                        )
                    )
                else:
                    actions.append(make_noop_action("continuous", self.action_space_spec))
                continue

            bot = self._opponent_bots[b][idx]
            source_res = self._last_finite_step_results[b] or self._last_step_results[b]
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
            bot_info = {"step": step_idx, "view_idx": view_i, "map_name": self._current_maps[b]}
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

    def _unpack_ego_actions(
        self,
        actions: Sequence[Mapping[str, Any]] | Mapping[str, Any],
    ) -> list[dict[str, Any]]:
        b_expected = self.num_envs
        mode = self.config.action.mode

        if isinstance(actions, Mapping):
            # Support both batched (B, ...) dict of arrays/tensors and B=1 scalar action dict.
            if b_expected == 1:
                probe_key = (
                    "pitch_bin"
                    if "pitch_bin" in actions
                    else ("delta_pitch" if "delta_pitch" in actions else "buttons")
                )
                if probe_key in actions:
                    probe_arr = _to_cpu_numpy(actions[probe_key])
                    is_single_scalar = (
                        probe_key in ("pitch_bin", "delta_pitch") and probe_arr.ndim == 0
                    ) or (probe_key == "buttons" and probe_arr.ndim == 1)
                    if is_single_scalar:
                        return [
                            normalize_to_continuous_action(
                                actions,
                                mode=mode,
                                action_space=self.action_space_spec,
                            )
                        ]

            np_dict = {k: _to_cpu_numpy(v) for k, v in actions.items() if v is not None}
            for k, arr in np_dict.items():
                if arr.shape[0] != b_expected:
                    raise ValueError(
                        f"Expected leading batch dimension {b_expected} for action[{k!r}], got {arr.shape}"
                    )
            unpacked: list[dict[str, Any]] = []
            for b in range(b_expected):
                slot_raw = {k: arr[b] for k, arr in np_dict.items()}
                unpacked.append(
                    normalize_to_continuous_action(
                        slot_raw,
                        mode=mode,
                        action_space=self.action_space_spec,
                    )
                )
            return unpacked

        if isinstance(actions, Sequence) and not isinstance(actions, (str, bytes)):
            if len(actions) != b_expected:
                raise ValueError(f"Expected {b_expected} actions, got {len(actions)}")
            return [
                normalize_to_continuous_action(
                    act_b,
                    mode=mode,
                    action_space=self.action_space_spec,
                )
                for act_b in actions
            ]

        raise TypeError(
            f"Expected batched Mapping or Sequence of {b_expected} action dicts, got {type(actions).__name__}"
        )

    def _prepare_slot_reset_metadata(
        self,
        b: int,
        *,
        seed: int | None,
        opts: Mapping[str, Any] | None,
        preserve_replay_on_auto_reset: bool = False,
    ) -> tuple[int, Mapping[str, Any] | None]:
        if seed is not None:
            self._slot_rngs[b] = np.random.default_rng(int(seed))
            eff_seed = int(seed)
        else:
            eff_seed = int(self._slot_rngs[b].integers(0, 2**31 - 1))
        self._current_seeds[b] = eff_seed

        opt_dict = dict(opts) if opts is not None else {}
        req_map_raw = (
            opt_dict.get("map_name") if opt_dict.get("map_name") is not None else opt_dict.get("map")
        )
        requested_map: str | None = None
        if req_map_raw is not None:
            requested_map = str(req_map_raw)
            if requested_map not in self.config.scenario.maps:
                raise ValueError(
                    f"Requested map={requested_map!r} is not in configured scenario.maps="
                    f"{list(self.config.scenario.maps)}"
                )
            self._current_maps[b] = requested_map
        else:
            map_idx = int(self._slot_rngs[b].integers(0, len(self.config.scenario.maps)))
            self._current_maps[b] = self.config.scenario.maps[map_idx]

        if not preserve_replay_on_auto_reset:
            if isinstance(opt_dict.get("replay_view_actions"), Mapping):
                self._sticky_replay_view_actions[b] = {
                    k: np.asarray(v).copy() for k, v in opt_dict["replay_view_actions"].items()
                }
            else:
                self._sticky_replay_view_actions[b] = None

            if isinstance(opt_dict.get("replay_actions"), Sequence):
                self._sticky_ego_replay_actions[b] = [dict(a) for a in opt_dict["replay_actions"]]
            else:
                self._sticky_ego_replay_actions[b] = None

        context = opt_dict.get("context")
        prev_replay_va = self._replay_view_actions[b]
        self._replay_view_actions[b] = None
        if context is None and self._shard_entries:
            context, self._replay_view_actions[b], shard_map = self._sample_shard_context_for_slot(
                self._slot_rngs[b],
                requested_map=requested_map,
            )
            if requested_map is None and shard_map is not None:
                self._current_maps[b] = shard_map
        elif isinstance(opt_dict.get("replay_view_actions"), Mapping):
            self._replay_view_actions[b] = {
                k: np.asarray(v).copy() for k, v in opt_dict["replay_view_actions"].items()
            }

        if preserve_replay_on_auto_reset and self._replay_view_actions[b] is None:
            fallback_va = self._sticky_replay_view_actions[b] or prev_replay_va
            if fallback_va is not None:
                self._replay_view_actions[b] = {
                    k: np.asarray(v).copy() for k, v in fallback_va.items()
                }
            elif (
                self.config.scenario.num_views > 1
                and self.config.action.opponent_controller == "replay"
            ):
                v_cnt = self.config.scenario.num_views
                n_btn = self.action_space_spec.config.num_buttons
                self._replay_view_actions[b] = {
                    "delta_pitch": np.zeros((v_cnt, 0), dtype=np.float32),
                    "delta_yaw": np.zeros((v_cnt, 0), dtype=np.float32),
                    "buttons": np.zeros((v_cnt, 0, n_btn), dtype=np.float32),
                    "weapon_class": np.zeros((v_cnt, 0), dtype=np.int64),
                }

        if (
            self.config.scenario.num_views > 1
            and self.config.action.opponent_controller == "replay"
            and self._replay_view_actions[b] is None
        ):
            raise ValueError(
                "action.opponent_controller='replay' with scenario.num_views > 1 requires "
                "shard-backed replay actions (with frames > context_frames) or "
                "options['replay_view_actions']."
            )

        if isinstance(opt_dict.get("replay_actions"), Sequence):
            self._ego_replay_actions[b] = [dict(a) for a in opt_dict["replay_actions"]]
        elif preserve_replay_on_auto_reset and self._sticky_ego_replay_actions[b] is not None:
            self._ego_replay_actions[b] = [dict(a) for a in self._sticky_ego_replay_actions[b]]
        else:
            self._ego_replay_actions[b] = _extract_ego_replay_sequence(self._replay_view_actions[b])

        return eff_seed, context

    def _post_engine_reset_slot(
        self,
        b: int,
        step_res: EngineStepResult,
    ) -> tuple[Any, dict[str, Any]]:
        self._step_counts[b] = 0
        ego_slot = int(step_res.extra.get("ego_slot", self.config.scenario.ego_slot))
        self._active_ego_slots[b] = ego_slot

        if "is_ct" in step_res.telemetry and step_res.telemetry["is_ct"] is not None:
            is_ct_arr = np.asarray(step_res.telemetry["is_ct"], dtype=bool)
            self._active_ego_teams[b] = "CT" if bool(is_ct_arr[ego_slot]) else "T"
        else:
            self._active_ego_teams[b] = self.config.scenario.ego_team

        # Clear prior episode state before sanitizing so non-finite reset contexts zero-fill cleanly.
        self._last_step_results[b] = None
        self._last_finite_step_results[b] = None

        safe_init_res = self._sanitize_slot_step_result(b, step_res)
        self._last_step_results[b] = step_res
        self._last_finite_step_results[b] = safe_init_res

        self.reward_computers[b].reset(
            safe_init_res.telemetry,
            map_name=self._current_maps[b],
            ego_slot=self._active_ego_slots[b],
            ego_team=self._active_ego_teams[b],
        )

        for idx, bot in enumerate(self._opponent_bots[b]):
            view_i = idx + 1
            view_rgb = (
                safe_init_res.all_rgb[view_i]
                if safe_init_res.all_rgb is not None and view_i < safe_init_res.all_rgb.shape[0]
                else None
            )
            bot.reset(
                {"rgb": view_rgb} if view_rgb is not None else {},
                {
                    "seed": self._current_seeds[b] + view_i,
                    "step": 0,
                    "view_idx": view_i,
                    "map_name": self._current_maps[b],
                },
            )

        self._ep_returns[b] = 0.0
        self._ep_kills[b] = 0
        self._ep_deaths[b] = 0
        self._ep_damage_dealt[b] = 0.0
        self._ep_damage_taken[b] = 0.0
        self._ep_bomb_events[b] = 0
        self._ep_reward_terms[b] = zero_reward_terms()

        obs = self._format_single_observation(b, step_res)
        ego_rep = self._ego_replay_actions[b]
        next_replay = ego_rep[0] if ego_rep else None
        info: dict[str, Any] = {
            "seed": self._current_seeds[b],
            "step": 0,
            "ego_slot": self._active_ego_slots[b],
            "ego_team": self._active_ego_teams[b],
            "map_name": self._current_maps[b],
            "opponent_controller": self.config.action.opponent_controller
            if self.config.scenario.num_views > 1
            else "none",
            "telemetry": safe_init_res.telemetry,
            "latent_rms": step_res.latent_rms,
            "is_finite": step_res.is_finite,
            "reward_terms": zero_reward_terms(),
            "replay_actions": list(ego_rep),
            "replay_action": next_replay,
            "termination_reason": None,
            "truncation_reason": None,
            "engine_extra": step_res.extra,
        }
        return obs, info

    def _normalize_options_list(
        self,
        options: Sequence[Mapping[str, Any] | None] | Mapping[str, Any] | None,
        count: int,
    ) -> list[Mapping[str, Any] | None]:
        if options is None:
            return [None] * count
        if isinstance(options, Mapping):
            return [options] * count
        if isinstance(options, Sequence) and not isinstance(options, (str, bytes)):
            if len(options) != count:
                raise ValueError(f"Expected {count} options dicts, got {len(options)}")
            return list(options)
        raise TypeError(f"Unsupported options type: {type(options).__name__}")

    def reset_slots(
        self,
        slot_indices: Sequence[int],
        *,
        seeds: Sequence[int | None] | None = None,
        options: Sequence[Mapping[str, Any] | None] | Mapping[str, Any] | None = None,
    ) -> tuple[list[Any], list[dict[str, Any]]]:
        """Reset only `slot_indices` in-place and return `(slot_obs_list, slot_infos_list)`."""
        if self._closed:
            raise RuntimeError("Cannot call reset_slots() on a closed VectorizedDreamedCS2Env.")
        if not self._has_reset:
            raise RuntimeError("VectorizedDreamedCS2Env.reset() must be called before reset_slots().")

        indices = [int(i) for i in slot_indices]
        k = len(indices)
        if k == 0:
            return [], []

        seed_list = [None] * k if seeds is None else [None if s is None else int(s) for s in seeds]
        if len(seed_list) != k:
            raise ValueError(f"Expected {k} seeds for slot_indices, got {len(seed_list)}")
        opt_list = self._normalize_options_list(options, k)
        preserve_replay = options is None

        eff_seeds: list[int | None] = []
        contexts: list[Mapping[str, Any] | None] = []
        for idx, b in enumerate(indices):
            if not (0 <= b < self.num_envs):
                raise IndexError(f"Slot index {b} out of range for num_envs={self.num_envs}")
            eff_s, ctx = self._prepare_slot_reset_metadata(
                b,
                seed=seed_list[idx],
                opts=opt_list[idx],
                preserve_replay_on_auto_reset=preserve_replay,
            )
            eff_seeds.append(eff_s)
            contexts.append(ctx)

        if callable(getattr(self.engine, "reset_slots", None)):
            step_results = self.engine.reset_slots(indices, seeds=eff_seeds, contexts=contexts)
        else:
            # Validated in __init__: single-env WorldEngine fallback when num_envs == 1.
            assert self.num_envs == 1 and indices == [0]
            step_results = [self.engine.reset(seed=eff_seeds[0], context=contexts[0])]

        obs_out: list[Any] = []
        infos_out: list[dict[str, Any]] = []
        for idx, b in enumerate(indices):
            o_b, i_b = self._post_engine_reset_slot(b, step_results[idx])
            obs_out.append(o_b)
            infos_out.append(i_b)
        return obs_out, infos_out

    def reset(
        self,
        *,
        seeds: Sequence[int | None] | int | None = None,
        seed: Sequence[int | None] | int | None = None,
        options: Sequence[Mapping[str, Any] | None] | Mapping[str, Any] | None = None,
    ) -> tuple[Any, list[dict[str, Any]]]:
        """Reset all `num_envs` parallel episodes -> `(obs_batch, infos)`."""
        if self._closed:
            raise RuntimeError("Cannot call reset() on a closed VectorizedDreamedCS2Env.")
        if seeds is not None and seed is not None:
            raise ValueError("Pass at most one of 'seeds' or 'seed' to VectorizedDreamedCS2Env.reset().")
        raw_seeds = seeds if seeds is not None else seed

        if raw_seeds is None:
            seed_list: list[int | None] = [None] * self.num_envs
        elif isinstance(raw_seeds, (int, np.integer)):
            base = int(raw_seeds)
            seed_list = [base + b for b in range(self.num_envs)]
        elif isinstance(raw_seeds, Sequence) and not isinstance(raw_seeds, (str, bytes)):
            if len(raw_seeds) != self.num_envs:
                raise ValueError(f"Expected {self.num_envs} seeds, got {len(raw_seeds)}")
            seed_list = [None if s is None else int(s) for s in raw_seeds]
        else:
            raise TypeError(f"Unsupported seeds type: {type(raw_seeds).__name__}")

        opt_list = self._normalize_options_list(options, self.num_envs)

        eff_seeds: list[int | None] = []
        contexts: list[Mapping[str, Any] | None] = []
        for b in range(self.num_envs):
            eff_s, ctx = self._prepare_slot_reset_metadata(b, seed=seed_list[b], opts=opt_list[b])
            eff_seeds.append(eff_s)
            contexts.append(ctx)

        if hasattr(self.engine, "reset_batch"):
            step_results = self.engine.reset_batch(
                num_envs=self.num_envs,
                seeds=eff_seeds,
                contexts=contexts,
            )
        else:
            assert self.num_envs == 1
            step_results = [self.engine.reset(seed=eff_seeds[0], context=contexts[0])]

        self._has_reset = True
        obs_list: list[Any] = []
        infos: list[dict[str, Any]] = []
        for b in range(self.num_envs):
            o_b, i_b = self._post_engine_reset_slot(b, step_results[b])
            obs_list.append(o_b)
            infos.append(i_b)

        return _stack_observations(obs_list, self.config.observation.mode), infos

    def step(
        self,
        actions: Sequence[Mapping[str, Any]] | Mapping[str, Any],
    ) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        """Step all `num_envs` episodes -> `(obs_batch, rewards, terminateds, truncateds, infos)`."""
        if self._closed:
            raise RuntimeError("Cannot call step() on a closed VectorizedDreamedCS2Env.")
        if not self._has_reset or any(r is None for r in self._last_finite_step_results):
            raise RuntimeError("VectorizedDreamedCS2Env.reset() must be called before step().")

        ego_cont_list = self._unpack_ego_actions(actions)
        batch_view_actions: list[list[dict[str, Any]]] = []
        prev_states: list[tuple[np.ndarray, np.ndarray, bool]] = []

        for b in range(self.num_envs):
            non_ego_cont = self._build_slot_non_ego_actions(b, int(self._step_counts[b]))
            batch_view_actions.append([ego_cont_list[b], *non_ego_cont])

            prev_res = self._last_finite_step_results[b]
            assert prev_res is not None
            prev_tel = prev_res.telemetry
            prev_alive = np.asarray(prev_tel["alive"], dtype=bool)
            prev_hp = np.where(
                prev_alive,
                np.clip(
                    np.nan_to_num(np.asarray(prev_tel["player_hp"], dtype=np.float32), nan=0.0),
                    0.0,
                    100.0,
                ),
                0.0,
            )
            prev_bomb = bool(prev_tel["bomb_planted"])
            prev_states.append((prev_alive, prev_hp, prev_bomb))

        if hasattr(self.engine, "step_batch"):
            step_results = self.engine.step_batch(batch_view_actions)
        else:
            assert self.num_envs == 1
            step_results = [self.engine.step(batch_view_actions[0])]

        rewards = np.zeros(self.num_envs, dtype=np.float32)
        terminateds = np.zeros(self.num_envs, dtype=bool)
        truncateds = np.zeros(self.num_envs, dtype=bool)
        obs_list: list[Any] = []
        infos: list[dict[str, Any]] = []
        done_slots: list[int] = []

        for b in range(self.num_envs):
            step_res = step_results[b]
            self._step_counts[b] += 1
            step_cnt = int(self._step_counts[b])
            self._last_step_results[b] = step_res

            prev_alive, prev_hp, prev_bomb = prev_states[b]
            ego_slot = self._active_ego_slots[b]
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
                safe_res = self._sanitize_slot_step_result(b, step_res)
            else:
                safe_res = step_res
                self._last_finite_step_results[b] = step_res
                reward, reward_terms = self.reward_computers[b].compute(
                    step_res.telemetry,
                    step=step_cnt,
                )
                if step_res.latent_rms > self.config.engine.max_latent_norm:
                    truncated = True
                    truncation_reason = "latent_drift"

                is_ct = (
                    np.asarray(step_res.telemetry["is_ct"], dtype=bool)
                    if "is_ct" in step_res.telemetry and step_res.telemetry["is_ct"] is not None
                    else default_team_mask_is_ct(ego_slot, self._active_ego_teams[b])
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

                step_kills = int(np.sum(prev_alive[enemy_mask] & (~curr_alive[enemy_mask])))
                step_deaths = int(bool(prev_alive[ego_slot] and (not curr_alive[ego_slot])))
                step_dmg_dealt = float(
                    np.sum(np.maximum(0.0, prev_hp[enemy_mask] - curr_hp[enemy_mask]))
                )
                step_dmg_taken = float(max(0.0, prev_hp[ego_slot] - curr_hp[ego_slot]))
                step_bomb_ev = int((prev_bomb != curr_bomb) or bomb_exploded)

                self._ep_kills[b] += step_kills
                self._ep_deaths[b] += step_deaths
                self._ep_damage_dealt[b] += step_dmg_dealt
                self._ep_damage_taken[b] += step_dmg_taken
                self._ep_bomb_events[b] += step_bomb_ev

                if not bool(curr_alive[ego_slot]):
                    terminated = True
                    termination_reason = "ego_death"
                    objective_completed = False
                elif prev_bomb and bomb_exploded:
                    terminated = True
                    termination_reason = "objective_resolved"
                    objective_completed = not ego_is_ct
                elif prev_bomb and (not curr_bomb):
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

            if not truncated and step_cnt >= self.max_episode_steps:
                truncated = True
                truncation_reason = "max_episode_steps"
                if not terminated:
                    objective_completed = ego_t_bomb_planted

            self._ep_returns[b] += float(reward)
            for k in REWARD_TERM_NAMES:
                self._ep_reward_terms[b][k] += float(reward_terms[k])

            obs_b = self._format_single_observation(b, step_res)
            ego_rep = self._ego_replay_actions[b]
            next_replay = ego_rep[step_cnt] if step_cnt < len(ego_rep) else None
            info_b: dict[str, Any] = {
                "seed": self._current_seeds[b],
                "step": step_cnt,
                "ego_slot": ego_slot,
                "ego_team": self._active_ego_teams[b],
                "map_name": self._current_maps[b],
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
                info_b["episode"] = {
                    "return": float(self._ep_returns[b]),
                    "length": step_cnt,
                    "survival_seconds": float(step_cnt) / float(self.config.scenario.step_hz),
                    "kills": int(self._ep_kills[b]),
                    "deaths": int(self._ep_deaths[b]),
                    "damage_dealt": float(self._ep_damage_dealt[b]),
                    "damage_taken": float(self._ep_damage_taken[b]),
                    "damage_delta": float(self._ep_damage_dealt[b] - self._ep_damage_taken[b]),
                    "bomb_events": int(self._ep_bomb_events[b]),
                    "objective_completed": bool(objective_completed),
                    "terminated": bool(terminated),
                    "truncated": bool(truncated),
                    "termination_reason": termination_reason,
                    "truncation_reason": truncation_reason,
                    "reward_terms": dict(self._ep_reward_terms[b]),
                }
                done_slots.append(b)

            rewards[b] = np.float32(reward)
            terminateds[b] = terminated
            truncateds[b] = truncated
            obs_list.append(obs_b)
            infos.append(info_b)

        if self.auto_reset and done_slots:
            new_obs_subset, reset_infos_subset = self.reset_slots(done_slots)
            for idx, b in enumerate(done_slots):
                terminal_obs = obs_list[b]
                terminal_info = dict(infos[b])
                obs_list[b] = new_obs_subset[idx]
                infos[b]["final_observation"] = terminal_obs
                infos[b]["final_info"] = terminal_info
                infos[b]["reset_info"] = reset_infos_subset[idx]

        return (
            _stack_observations(obs_list, self.config.observation.mode),
            rewards,
            terminateds,
            truncateds,
            infos,
        )

    def close(self) -> None:
        if not self._closed:
            self.engine.close()
            self._closed = True

    def __enter__(self) -> VectorizedDreamedCS2Env:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


__all__ = [
    "VectorizedDreamedCS2Env",
    "build_batched_observation_space",
    "build_batched_action_space",
]
