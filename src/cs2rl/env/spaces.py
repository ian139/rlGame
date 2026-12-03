"""Lightweight Gym-compatible space descriptors and discrete/continuous action conversion."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np

from cs2rl.data.schema import NUM_BUTTONS
from cs2rl.env.config import ActionConfig, ObservationConfig
from cs2rl.models.action_space import NUM_WEAPON_CLASSES, ActionSpace


class Space:
    """Minimal Gymnasium-style space base class without external dependencies."""

    shape: tuple[int, ...] | None = None
    dtype: np.dtype[Any] | None = None

    def sample(self, rng: np.random.Generator | None = None) -> Any:
        raise NotImplementedError

    def contains(self, x: Any) -> bool:
        raise NotImplementedError


class Box(Space):
    """Continuous or integer bounded tensor space with elementwise `[low, high]` bounds."""

    def __init__(
        self,
        low: float | int | np.ndarray,
        high: float | int | np.ndarray,
        shape: tuple[int, ...] | None = None,
        dtype: Any = np.float32,
    ) -> None:
        resolved_dtype = np.dtype(dtype)
        low_arr = np.asarray(low, dtype=resolved_dtype)
        high_arr = np.asarray(high, dtype=resolved_dtype)

        if shape is None:
            shape = tuple(np.broadcast_shapes(low_arr.shape, high_arr.shape))
        else:
            shape = tuple(int(d) for d in shape)

        self.shape = shape
        self.dtype = resolved_dtype
        self.low = np.broadcast_to(low_arr, shape).astype(resolved_dtype, copy=True)
        self.high = np.broadcast_to(high_arr, shape).astype(resolved_dtype, copy=True)
        if np.any(self.low > self.high):
            raise ValueError("Box low bounds must be <= high bounds everywhere")

    def sample(self, rng: np.random.Generator | None = None) -> np.ndarray | float | int:
        gen = rng if rng is not None else np.random.default_rng()
        assert self.shape is not None and self.dtype is not None

        if np.issubdtype(self.dtype, np.integer):
            info = np.iinfo(self.dtype)
            lo = np.clip(self.low.astype(np.int64), info.min, info.max)
            hi = np.clip(self.high.astype(np.int64), info.min, info.max)
            sampled = gen.integers(lo, hi + 1, size=self.shape, dtype=np.int64).astype(self.dtype)
            return sampled

        out = np.empty(self.shape, dtype=np.float64)
        finite_both = np.isfinite(self.low) & np.isfinite(self.high)
        only_low = np.isfinite(self.low) & ~np.isfinite(self.high)
        only_high = ~np.isfinite(self.low) & np.isfinite(self.high)
        unbounded = ~np.isfinite(self.low) & ~np.isfinite(self.high)

        if np.any(finite_both):
            out[finite_both] = gen.uniform(self.low[finite_both], self.high[finite_both])
        if np.any(only_low):
            out[only_low] = self.low[only_low] + gen.exponential(1.0, size=int(np.sum(only_low)))
        if np.any(only_high):
            out[only_high] = self.high[only_high] - gen.exponential(1.0, size=int(np.sum(only_high)))
        if np.any(unbounded):
            out[unbounded] = gen.normal(0.0, 1.0, size=int(np.sum(unbounded)))

        cast = out.astype(self.dtype)
        if self.shape == ():
            return float(cast.item())
        return cast

    def contains(self, x: Any) -> bool:
        assert self.shape is not None and self.dtype is not None
        if isinstance(x, (str, bytes, Mapping)):
            return False
        try:
            arr = np.asarray(x)
        except Exception:
            return False
        if arr.dtype == np.dtype(bool):
            return False
        if arr.shape != self.shape:
            return False
        if np.issubdtype(self.dtype, np.integer) and not np.issubdtype(arr.dtype, np.integer):
            return False
        if self.dtype == np.dtype(np.uint8) and arr.dtype != np.dtype(np.uint8):
            return False
        arr_f = arr.astype(np.float64, copy=False)
        if not np.all(np.isfinite(arr_f)):
            return False
        return bool(np.all(arr_f >= self.low) and np.all(arr_f <= self.high))

    def __repr__(self) -> str:
        return f"Box(shape={self.shape}, dtype={self.dtype})"


class Discrete(Space):
    """Scalar integer space `{start, start + 1, ..., start + n - 1}`."""

    def __init__(self, n: int, *, start: int = 0) -> None:
        if int(n) < 1:
            raise ValueError(f"Discrete n must be >= 1, got {n}")
        self.n = int(n)
        self.start = int(start)
        self.shape = ()
        self.dtype = np.dtype(np.int64)

    def sample(self, rng: np.random.Generator | None = None) -> int:
        gen = rng if rng is not None else np.random.default_rng()
        return int(gen.integers(self.start, self.start + self.n))

    def contains(self, x: Any) -> bool:
        if isinstance(x, bool) or isinstance(x, np.bool_):
            if self.start == 0 and self.n == 2:
                return True
            return False
        if isinstance(x, (int, np.integer)):
            val = int(x)
            return self.start <= val < self.start + self.n
        if isinstance(x, np.ndarray) and x.shape == () and np.issubdtype(x.dtype, np.integer):
            val = int(x.item())
            return self.start <= val < self.start + self.n
        return False

    def __repr__(self) -> str:
        return f"Discrete(n={self.n}, start={self.start})"


class MultiBinary(Space):
    """Binary `{0, 1}` vector/tensor space."""

    def __init__(self, n: int | tuple[int, ...], *, dtype: Any = np.float32) -> None:
        if isinstance(n, int):
            if n < 1:
                raise ValueError(f"MultiBinary n must be >= 1, got {n}")
            shape = (int(n),)
        else:
            shape = tuple(int(d) for d in n)
            if not shape or any(d < 1 for d in shape):
                raise ValueError(f"MultiBinary shape dimensions must be >= 1, got {n}")
        self.n = n
        self.shape = shape
        self.dtype = np.dtype(dtype)

    def sample(self, rng: np.random.Generator | None = None) -> np.ndarray:
        gen = rng if rng is not None else np.random.default_rng()
        assert self.shape is not None and self.dtype is not None
        return gen.integers(0, 2, size=self.shape, dtype=np.int8).astype(self.dtype)

    def contains(self, x: Any) -> bool:
        assert self.shape is not None
        if isinstance(x, (str, bytes, Mapping)):
            return False
        try:
            arr = np.asarray(x)
        except Exception:
            return False
        if arr.shape != self.shape:
            return False
        if arr.dtype == np.dtype(bool):
            return True
        if not (np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating)):
            return False
        if not np.all(np.isfinite(arr)):
            return False
        return bool(np.all((arr == 0) | (arr == 1)))

    def __repr__(self) -> str:
        return f"MultiBinary(shape={self.shape}, dtype={self.dtype})"


class _AnyStringSpace(Space):
    """Internal non-empty string descriptor for metadata fields in `rgb+telemetry` observations."""

    def __init__(self, choices: tuple[str, ...] = ("de_dust2",)) -> None:
        self.choices = choices if choices else ("de_dust2",)
        self.shape = None
        self.dtype = None

    def sample(self, rng: np.random.Generator | None = None) -> str:
        gen = rng if rng is not None else np.random.default_rng()
        idx = int(gen.integers(0, len(self.choices)))
        return self.choices[idx]

    def contains(self, x: Any) -> bool:
        return isinstance(x, str) and len(x) > 0


class Dict(Space):
    """Dictionary composite space mapping string keys to child `Space` instances."""

    def __init__(self, spaces: Mapping[str, Space] | None = None, **kwargs: Space) -> None:
        merged: dict[str, Space] = {}
        if spaces is not None:
            merged.update(spaces)
        merged.update(kwargs)
        for k, v in merged.items():
            if not isinstance(v, Space):
                raise TypeError(f"Expected Space for key {k!r}, got {type(v).__name__}")
        self.spaces = merged
        self.shape = None
        self.dtype = None

    def sample(self, rng: np.random.Generator | None = None) -> dict[str, Any]:
        gen = rng if rng is not None else np.random.default_rng()
        return {k: sp.sample(gen) for k, sp in self.spaces.items()}

    def contains(self, x: Any) -> bool:
        if not isinstance(x, Mapping):
            return False
        for k, sp in self.spaces.items():
            if k not in x or not sp.contains(x[k]):
                return False
        return True

    def __getitem__(self, key: str) -> Space:
        return self.spaces[key]

    def __contains__(self, key: object) -> bool:
        return key in self.spaces

    def __iter__(self) -> Iterator[str]:
        return iter(self.spaces)

    def __len__(self) -> int:
        return len(self.spaces)

    def keys(self) -> Any:
        return self.spaces.keys()

    def values(self) -> Any:
        return self.spaces.values()

    def items(self) -> Any:
        return self.spaces.items()

    def __repr__(self) -> str:
        inner = ", ".join(f"{k}: {v!r}" for k, v in self.spaces.items())
        return f"Dict({{{inner}}})"


def build_observation_space(
    obs_cfg: ObservationConfig,
    *,
    num_players: int = 10,
    max_steps: int = 160,
    maps: tuple[str, ...] = ("de_dust2",),
) -> Space:
    """Build the Gym-compatible observation space for `obs_cfg.mode`."""
    rgb_space = Box(
        low=0,
        high=255,
        shape=(obs_cfg.image_height, obs_cfg.image_width, 3),
        dtype=np.uint8,
    )
    latent_space = Box(
        low=-np.inf,
        high=np.inf,
        shape=(obs_cfg.latent_channels, obs_cfg.latent_height, obs_cfg.latent_width),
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
                "alive": MultiBinary(num_players, dtype=bool),
                "player_positions": Box(
                    low=-np.inf,
                    high=np.inf,
                    shape=(num_players, 3),
                    dtype=np.float32,
                ),
                "player_hp": Box(
                    low=0.0,
                    high=100.0,
                    shape=(num_players,),
                    dtype=np.float32,
                ),
                "bomb_planted": Discrete(2),
                "bomb_coords": Box(
                    low=-np.inf,
                    high=np.inf,
                    shape=(3,),
                    dtype=np.float32,
                ),
                "step": Discrete(max_steps + 1),
                "ego_slot": Discrete(num_players),
                "map_name": _AnyStringSpace(maps),
            }
        )
    raise ValueError(f"Unsupported observation mode: {obs_cfg.mode!r}")


def build_action_space(
    action_cfg: ActionConfig,
    action_space: ActionSpace | None = None,
) -> Dict:
    """Build the Gym-compatible `Dict` action space for `action_cfg.mode`."""
    spec = action_space or ActionSpace()
    cfg = spec.config
    if action_cfg.mode == "discrete":
        return Dict(
            {
                "pitch_bin": Discrete(cfg.pitch_bins),
                "yaw_bin": Discrete(cfg.yaw_bins),
                "buttons": MultiBinary(cfg.num_buttons, dtype=np.float32),
                "weapon_class": Discrete(cfg.num_weapon_classes),
            }
        )
    if action_cfg.mode == "continuous":
        return Dict(
            {
                "delta_pitch": Box(
                    low=-cfg.max_pitch_deg,
                    high=cfg.max_pitch_deg,
                    shape=(),
                    dtype=np.float32,
                ),
                "delta_yaw": Box(
                    low=-cfg.max_yaw_deg,
                    high=cfg.max_yaw_deg,
                    shape=(),
                    dtype=np.float32,
                ),
                "buttons": MultiBinary(cfg.num_buttons, dtype=np.float32),
                "weapon_class": Discrete(cfg.num_weapon_classes),
            }
        )
    raise ValueError(f"Unsupported action mode: {action_cfg.mode!r}")


def _extract_buttons(action: Mapping[str, Any], num_buttons: int = NUM_BUTTONS) -> np.ndarray:
    raw = action.get("buttons")
    if raw is None:
        return np.zeros((num_buttons,), dtype=np.float32)
    arr = np.asarray(raw, dtype=np.float32)
    if arr.shape != (num_buttons,):
        raise ValueError(f"Expected buttons shape ({num_buttons},), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Action buttons contain non-finite values")
    return (arr >= 0.5).astype(np.float32)


def _extract_weapon_class(action: Mapping[str, Any], num_classes: int = NUM_WEAPON_CLASSES) -> int:
    if "weapon_class" in action and action["weapon_class"] is not None:
        val = int(np.asarray(action["weapon_class"]).item())
        return int(np.clip(val, 0, num_classes - 1))
    if "weapon_select" in action and action["weapon_select"] is not None:
        raw_wid = np.asarray(action["weapon_select"], dtype=np.int64)
        cls_val = int(ActionSpace.encode_weapon_select(raw_wid).item())
        return int(np.clip(cls_val, 0, num_classes - 1))
    return 0


def discrete_to_continuous_action(
    action: Mapping[str, Any],
    action_space: ActionSpace | None = None,
) -> dict[str, Any]:
    """Convert Stage 2 discrete `(pitch_bin, yaw_bin, buttons, weapon_class)` to Stage 3 continuous."""
    spec = action_space or ActionSpace()
    neutral_p = spec.config.pitch_bins // 2
    neutral_y = spec.config.yaw_bins // 2

    p_bin = int(np.asarray(action.get("pitch_bin", neutral_p)).item())
    y_bin = int(np.asarray(action.get("yaw_bin", neutral_y)).item())
    dp = float(spec.dequantize_pitch(np.asarray(p_bin, dtype=np.int64)).item())
    dy = float(spec.dequantize_yaw(np.asarray(y_bin, dtype=np.int64)).item())
    buttons = _extract_buttons(action, spec.config.num_buttons)
    weapon_class = _extract_weapon_class(action, spec.config.num_weapon_classes)

    return {
        "delta_pitch": dp,
        "delta_yaw": dy,
        "buttons": buttons,
        "weapon_class": weapon_class,
    }


def continuous_to_discrete_action(
    action: Mapping[str, Any],
    action_space: ActionSpace | None = None,
) -> dict[str, Any]:
    """Convert Stage 3 continuous `(delta_pitch, delta_yaw, buttons, weapon_class)` to Stage 2 discrete."""
    spec = action_space or ActionSpace()
    dp_raw = float(np.asarray(action.get("delta_pitch", 0.0), dtype=np.float32).item())
    dy_raw = float(np.asarray(action.get("delta_yaw", 0.0), dtype=np.float32).item())
    if not (np.isfinite(dp_raw) and np.isfinite(dy_raw)):
        raise ValueError(f"Non-finite continuous aim deltas: {(dp_raw, dy_raw)}")

    p_bin = int(spec.quantize_pitch(np.asarray(dp_raw, dtype=np.float32)).item())
    y_bin = int(spec.quantize_yaw(np.asarray(dy_raw, dtype=np.float32)).item())
    buttons = _extract_buttons(action, spec.config.num_buttons)
    weapon_class = _extract_weapon_class(action, spec.config.num_weapon_classes)

    return {
        "pitch_bin": p_bin,
        "yaw_bin": y_bin,
        "buttons": buttons,
        "weapon_class": weapon_class,
    }


def normalize_to_continuous_action(
    action: Mapping[str, Any],
    *,
    mode: str = "discrete",
    action_space: ActionSpace | None = None,
) -> dict[str, Any]:
    """Normalize an input action dict in `mode` (`'discrete'` or `'continuous'`) to Stage 3 continuous."""
    if not isinstance(action, Mapping):
        raise TypeError(f"Action must be a mapping, got {type(action).__name__}")
    spec = action_space or ActionSpace()

    if mode == "discrete":
        if "pitch_bin" not in action and "delta_pitch" in action:
            raise ValueError("Expected discrete action ('pitch_bin'/'yaw_bin'), got continuous 'delta_pitch'")
        return discrete_to_continuous_action(action, spec)

    if mode == "continuous":
        if "delta_pitch" not in action and "pitch_bin" in action:
            raise ValueError("Expected continuous action ('delta_pitch'/'delta_yaw'), got discrete 'pitch_bin'")
        dp_raw = float(np.asarray(action.get("delta_pitch", 0.0), dtype=np.float32).item())
        dy_raw = float(np.asarray(action.get("delta_yaw", 0.0), dtype=np.float32).item())
        if not (np.isfinite(dp_raw) and np.isfinite(dy_raw)):
            raise ValueError(f"Non-finite continuous aim deltas: {(dp_raw, dy_raw)}")
        dp = float(np.clip(dp_raw, -spec.config.max_pitch_deg, spec.config.max_pitch_deg))
        dy = float(np.clip(dy_raw, -spec.config.max_yaw_deg, spec.config.max_yaw_deg))
        buttons = _extract_buttons(action, spec.config.num_buttons)
        weapon_class = _extract_weapon_class(action, spec.config.num_weapon_classes)
        return {
            "delta_pitch": dp,
            "delta_yaw": dy,
            "buttons": buttons,
            "weapon_class": weapon_class,
        }

    raise ValueError(f"Unsupported action mode: {mode!r}")


def make_noop_action(
    mode: str = "discrete",
    action_space: ActionSpace | None = None,
) -> dict[str, Any]:
    """Build a canonical neutral no-op action for `mode`."""
    spec = action_space or ActionSpace()
    buttons = np.zeros((spec.config.num_buttons,), dtype=np.float32)
    if mode == "discrete":
        return {
            "pitch_bin": spec.config.pitch_bins // 2,
            "yaw_bin": spec.config.yaw_bins // 2,
            "buttons": buttons,
            "weapon_class": 0,
        }
    if mode == "continuous":
        return {
            "delta_pitch": 0.0,
            "delta_yaw": 0.0,
            "buttons": buttons,
            "weapon_class": 0,
        }
    raise ValueError(f"Unsupported action mode: {mode!r}")


__all__ = [
    "Space",
    "Box",
    "Discrete",
    "MultiBinary",
    "Dict",
    "build_observation_space",
    "build_action_space",
    "discrete_to_continuous_action",
    "continuous_to_discrete_action",
    "normalize_to_continuous_action",
    "make_noop_action",
]
