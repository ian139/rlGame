"""Typed configuration dataclasses and YAML serialization for `cs2rl.env`."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

DEFAULT_SANDBOX_MAPS: tuple[str, ...] = (
    "de_dust2",
    "de_mirage",
    "de_inferno",
    "de_nuke",
    "de_ancient",
    "de_anubis",
    "de_overpass",
    "de_vertigo",
)

VALID_TEAMS: frozenset[str] = frozenset({"CT", "T"})
VALID_ENGINE_BACKENDS: frozenset[str] = frozenset({"mock", "factdit"})
VALID_VAE_BACKENDS: frozenset[str] = frozenset({"mock", "diffusers"})
VALID_OBSERVATION_MODES: frozenset[str] = frozenset({"rgb", "latent", "rgb+telemetry"})
VALID_ACTION_MODES: frozenset[str] = frozenset({"discrete", "continuous"})
VALID_OPPONENT_CONTROLLERS: frozenset[str] = frozenset({"noop", "random", "replay", "policy"})

MAX_EPISODE_STEPS_LIMIT: int = 160


def _reject_unknown_keys(section_name: str, data: Mapping[str, Any], allowed: set[str]) -> None:
    unknown = sorted(set(data.keys()) - allowed)
    if unknown:
        raise ValueError(f"Unknown keys in {section_name}: {unknown}")


def _clean_optional_str(val: str | None) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    return s if s else None


@dataclass(frozen=True)
class ScenarioConfig:
    """Scenario sampling and episode horizon parameters."""

    maps: tuple[str, ...] = DEFAULT_SANDBOX_MAPS
    ego_slot: int = 0
    ego_team: str = "CT"
    num_views: int = 1
    context_frames: int = 8
    max_episode_steps: int = 160
    step_hz: int = 8
    shards_dir: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.maps, str):
            maps_tuple = (self.maps,)
        else:
            maps_tuple = tuple(str(m) for m in self.maps)
        if not maps_tuple or any(not m.strip() for m in maps_tuple):
            raise ValueError("scenario.maps must contain at least one non-empty map name")
        object.__setattr__(self, "maps", maps_tuple)

        object.__setattr__(self, "ego_slot", int(self.ego_slot))
        if not (0 <= self.ego_slot < 10):
            raise ValueError(f"scenario.ego_slot must be in [0, 9], got {self.ego_slot}")

        team = str(self.ego_team).strip().upper()
        if team not in VALID_TEAMS:
            raise ValueError(f"scenario.ego_team must be one of {sorted(VALID_TEAMS)}, got {self.ego_team!r}")
        object.__setattr__(self, "ego_team", team)

        object.__setattr__(self, "num_views", int(self.num_views))
        if not (1 <= self.num_views <= 10):
            raise ValueError(f"scenario.num_views must be in [1, 10], got {self.num_views}")

        object.__setattr__(self, "context_frames", int(self.context_frames))
        if self.context_frames < 1:
            raise ValueError(f"scenario.context_frames must be >= 1, got {self.context_frames}")

        object.__setattr__(self, "max_episode_steps", int(self.max_episode_steps))
        if not (1 <= self.max_episode_steps <= MAX_EPISODE_STEPS_LIMIT):
            raise ValueError(
                f"scenario.max_episode_steps must be in [1, {MAX_EPISODE_STEPS_LIMIT}], "
                f"got {self.max_episode_steps}"
            )

        object.__setattr__(self, "step_hz", int(self.step_hz))
        if self.step_hz < 1:
            raise ValueError(f"scenario.step_hz must be >= 1, got {self.step_hz}")

        object.__setattr__(self, "shards_dir", _clean_optional_str(self.shards_dir))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ScenarioConfig:
        allowed = {f.name for f in fields(cls)}
        _reject_unknown_keys("scenario", data, allowed)
        return cls(**dict(data))

    def to_dict(self) -> dict[str, Any]:
        return {
            "maps": list(self.maps),
            "ego_slot": self.ego_slot,
            "ego_team": self.ego_team,
            "num_views": self.num_views,
            "context_frames": self.context_frames,
            "max_episode_steps": self.max_episode_steps,
            "step_hz": self.step_hz,
            "shards_dir": self.shards_dir,
        }


@dataclass(frozen=True)
class EngineConfig:
    """World model stepping, Diffusion Forcing stabilization, and VAE settings."""

    backend: str = "factdit"
    world_checkpoint: str | None = None
    world_config: str | None = "configs/world_model.yaml"
    vae_backend: str = "diffusers"
    vae_model_id: str = "madebyollin/sdxl-vae-fp16-fix"
    device: str = "cuda"
    num_denoise_steps: int = 8
    causal_window: int = 32
    anchor_frames: int = 2
    rollout_context_noise: float = 0.05
    decode_rgb: bool = True
    max_latent_norm: float = 50.0
    use_kv_cache: bool = True
    use_bf16: bool = False
    compile_model: bool = False

    def __post_init__(self) -> None:
        backend = str(self.backend).strip().lower()
        if backend not in VALID_ENGINE_BACKENDS:
            raise ValueError(
                f"engine.backend must be one of {sorted(VALID_ENGINE_BACKENDS)}, got {self.backend!r}"
            )
        object.__setattr__(self, "backend", backend)

        vae_backend = str(self.vae_backend).strip().lower()
        if vae_backend not in VALID_VAE_BACKENDS:
            raise ValueError(
                f"engine.vae_backend must be one of {sorted(VALID_VAE_BACKENDS)}, got {self.vae_backend!r}"
            )
        object.__setattr__(self, "vae_backend", vae_backend)

        if not str(self.device).strip():
            raise ValueError("engine.device must be a non-empty string")
        object.__setattr__(self, "device", str(self.device).strip())

        if not str(self.vae_model_id).strip():
            raise ValueError("engine.vae_model_id must be a non-empty string")
        object.__setattr__(self, "vae_model_id", str(self.vae_model_id).strip())

        object.__setattr__(self, "world_checkpoint", _clean_optional_str(self.world_checkpoint))
        object.__setattr__(self, "world_config", _clean_optional_str(self.world_config))

        object.__setattr__(self, "num_denoise_steps", int(self.num_denoise_steps))
        if self.num_denoise_steps < 1:
            raise ValueError(f"engine.num_denoise_steps must be >= 1, got {self.num_denoise_steps}")

        object.__setattr__(self, "causal_window", int(self.causal_window))
        if self.causal_window < 2:
            raise ValueError(f"engine.causal_window must be >= 2, got {self.causal_window}")

        object.__setattr__(self, "anchor_frames", int(self.anchor_frames))
        if self.anchor_frames < 0 or self.anchor_frames >= self.causal_window:
            raise ValueError(
                f"engine.anchor_frames must be in [0, causal_window - 1] "
                f"([0, {self.causal_window - 1}]), got {self.anchor_frames}"
            )

        object.__setattr__(self, "rollout_context_noise", float(self.rollout_context_noise))
        if not (0.0 <= self.rollout_context_noise <= 1.0):
            raise ValueError(
                f"engine.rollout_context_noise must be in [0.0, 1.0], got {self.rollout_context_noise}"
            )

        object.__setattr__(self, "decode_rgb", bool(self.decode_rgb))
        object.__setattr__(self, "max_latent_norm", float(self.max_latent_norm))
        if self.max_latent_norm <= 0.0:
            raise ValueError(f"engine.max_latent_norm must be > 0, got {self.max_latent_norm}")
        object.__setattr__(self, "use_kv_cache", bool(self.use_kv_cache))
        object.__setattr__(self, "use_bf16", bool(self.use_bf16))
        object.__setattr__(self, "compile_model", bool(self.compile_model))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EngineConfig:
        allowed = {f.name for f in fields(cls)}
        _reject_unknown_keys("engine", data, allowed)
        return cls(**dict(data))

    def to_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


@dataclass(frozen=True)
class ObservationConfig:
    """Observation representation and spatial dimensions."""

    mode: str = "rgb+telemetry"
    image_height: int = 144
    image_width: int = 256

    def __post_init__(self) -> None:
        mode = str(self.mode).strip().lower()
        if mode not in VALID_OBSERVATION_MODES:
            raise ValueError(
                f"observation.mode must be one of {sorted(VALID_OBSERVATION_MODES)}, got {self.mode!r}"
            )
        object.__setattr__(self, "mode", mode)

        object.__setattr__(self, "image_height", int(self.image_height))
        object.__setattr__(self, "image_width", int(self.image_width))
        if self.image_height <= 0 or self.image_width <= 0:
            raise ValueError(
                f"observation dimensions must be positive, got {(self.image_height, self.image_width)}"
            )
        if self.image_height % 8 != 0 or self.image_width % 8 != 0:
            raise ValueError(
                f"observation dimensions {(self.image_height, self.image_width)} must be divisible by 8"
            )

    @property
    def latent_channels(self) -> int:
        return 4

    @property
    def latent_height(self) -> int:
        return self.image_height // 8

    @property
    def latent_width(self) -> int:
        return self.image_width // 8

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ObservationConfig:
        allowed = {f.name for f in fields(cls)}
        _reject_unknown_keys("observation", data, allowed)
        return cls(**dict(data))

    def to_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


@dataclass(frozen=True)
class ActionConfig:
    """Ego action format and non-ego controller mode."""

    mode: str = "discrete"
    opponent_controller: str = "policy"
    opponent_checkpoint: str | None = None
    opponent_config: str | None = None

    def __post_init__(self) -> None:
        mode = str(self.mode).strip().lower()
        if mode not in VALID_ACTION_MODES:
            raise ValueError(f"action.mode must be one of {sorted(VALID_ACTION_MODES)}, got {self.mode!r}")
        object.__setattr__(self, "mode", mode)

        opp = str(self.opponent_controller).strip().lower()
        if opp not in VALID_OPPONENT_CONTROLLERS:
            raise ValueError(
                f"action.opponent_controller must be one of {sorted(VALID_OPPONENT_CONTROLLERS)}, "
                f"got {self.opponent_controller!r}"
            )
        object.__setattr__(self, "opponent_controller", opp)
        object.__setattr__(self, "opponent_checkpoint", _clean_optional_str(self.opponent_checkpoint))
        object.__setattr__(self, "opponent_config", _clean_optional_str(self.opponent_config))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ActionConfig:
        allowed = {f.name for f in fields(cls)}
        _reject_unknown_keys("action", data, allowed)
        return cls(**dict(data))

    def to_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


@dataclass(frozen=True)
class RewardConfig:
    """Weights for telemetry-based dense/sparse rewards and Stage 1 critic shaping."""

    damage_dealt_weight: float = 0.01
    damage_taken_weight: float = -0.01
    kill_reward: float = 1.0
    death_penalty: float = -1.0
    bomb_plant_reward: float = 0.5
    survival_step_reward: float = 0.002
    critic_shaping_weight: float = 0.0
    critic_gamma: float = 0.994
    critic_checkpoint: str | None = None
    critic_norm_stats: str | None = None

    def __post_init__(self) -> None:
        float_fields = (
            "damage_dealt_weight",
            "damage_taken_weight",
            "kill_reward",
            "death_penalty",
            "bomb_plant_reward",
            "survival_step_reward",
            "critic_shaping_weight",
            "critic_gamma",
        )
        for name in float_fields:
            object.__setattr__(self, name, float(getattr(self, name)))
        if not (0.0 <= self.critic_gamma <= 1.0):
            raise ValueError(f"reward.critic_gamma must be in [0.0, 1.0], got {self.critic_gamma}")
        object.__setattr__(self, "critic_checkpoint", _clean_optional_str(self.critic_checkpoint))
        object.__setattr__(self, "critic_norm_stats", _clean_optional_str(self.critic_norm_stats))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RewardConfig:
        allowed = {f.name for f in fields(cls)}
        _reject_unknown_keys("reward", data, allowed)
        return cls(**dict(data))

    def to_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


@dataclass(frozen=True)
class DreamedEnvConfig:
    """Top-level configuration for `DreamedCS2Env`."""

    scenario: ScenarioConfig = field(default_factory=ScenarioConfig)
    engine: EngineConfig = field(default_factory=EngineConfig)
    observation: ObservationConfig = field(default_factory=ObservationConfig)
    action: ActionConfig = field(default_factory=ActionConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)

    def __post_init__(self) -> None:
        if isinstance(self.scenario, Mapping):
            object.__setattr__(self, "scenario", ScenarioConfig.from_dict(self.scenario))
        if isinstance(self.engine, Mapping):
            object.__setattr__(self, "engine", EngineConfig.from_dict(self.engine))
        if isinstance(self.observation, Mapping):
            object.__setattr__(self, "observation", ObservationConfig.from_dict(self.observation))
        if isinstance(self.action, Mapping):
            object.__setattr__(self, "action", ActionConfig.from_dict(self.action))
        if isinstance(self.reward, Mapping):
            object.__setattr__(self, "reward", RewardConfig.from_dict(self.reward))

        if self.observation.mode in ("rgb", "rgb+telemetry") and not self.engine.decode_rgb:
            raise ValueError(
                f"observation.mode={self.observation.mode!r} requires engine.decode_rgb=True"
            )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DreamedEnvConfig:
        if not isinstance(data, Mapping):
            raise TypeError(f"Expected mapping for DreamedEnvConfig, got {type(data).__name__}")
        allowed = {"scenario", "engine", "observation", "action", "reward"}
        _reject_unknown_keys("DreamedEnvConfig", data, allowed)

        def _sub(key: str, sub_cls: Any) -> Any:
            raw = data.get(key)
            if raw is None:
                return sub_cls()
            if isinstance(raw, sub_cls):
                return raw
            if isinstance(raw, Mapping):
                return sub_cls.from_dict(raw)
            raise TypeError(f"Section {key!r} must be a mapping, got {type(raw).__name__}")

        return cls(
            scenario=_sub("scenario", ScenarioConfig),
            engine=_sub("engine", EngineConfig),
            observation=_sub("observation", ObservationConfig),
            action=_sub("action", ActionConfig),
            reward=_sub("reward", RewardConfig),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario.to_dict(),
            "engine": self.engine.to_dict(),
            "observation": self.observation.to_dict(),
            "action": self.action.to_dict(),
            "reward": self.reward.to_dict(),
        }

    @classmethod
    def from_yaml(cls, path: str | Path) -> DreamedEnvConfig:
        cfg_path = Path(path)
        with open(cfg_path, encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh)
        if loaded is None:
            return cls()
        if not isinstance(loaded, Mapping):
            raise ValueError(f"Expected YAML mapping in {cfg_path}, got {type(loaded).__name__}")
        return cls.from_dict(loaded)

    def to_yaml(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            yaml.safe_dump(self.to_dict(), fh, sort_keys=False)
        return out_path


__all__ = [
    "DEFAULT_SANDBOX_MAPS",
    "MAX_EPISODE_STEPS_LIMIT",
    "ScenarioConfig",
    "EngineConfig",
    "ObservationConfig",
    "ActionConfig",
    "RewardConfig",
    "DreamedEnvConfig",
]
