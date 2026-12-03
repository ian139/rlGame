"""Stage 4c Fixed Versioned Scenario Suite and Dual-Score Anti-Exploit Leaderboard."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np

from cs2rl.env.config import DEFAULT_SANDBOX_MAPS, MAX_EPISODE_STEPS_LIMIT, DreamedEnvConfig
from cs2rl.env.dreamed_env import BotPolicy, DreamedCS2Env
from cs2rl.env.engine import default_team_mask_is_ct
from cs2rl.env.reward import REWARD_TERM_NAMES

SUITE_VERSION_V1: str = "v1"
SUPPORTED_SUITE_VERSIONS: frozenset[str] = frozenset({SUITE_VERSION_V1})
TACTICAL_SLICES: tuple[str, ...] = ("duel", "clutch", "retake", "eco")
SUITE_PRESETS: tuple[str, ...] = ("quick", "full")
STANDARD_SUITE_HORIZONS: tuple[int, ...] = (40, 80, 160)
DEFAULT_SUITE_BASE_SEED: int = 20260401

_BASELINE_PREDICTOR_NAMES: frozenset[str] = frozenset(
    {"persistence", "zero", "random", "prior"}
)


def _sanitize_json_value(obj: Any) -> Any:
    """Recursively convert NumPy scalars/arrays and sanitize NaN/Inf floats to `None`."""
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return _sanitize_json_value(obj.tolist())
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_value(v) for v in obj]
    return obj


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
            encoding="utf-8",
        ) as fh:
            tmp_path = fh.name
            fh.write(content)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path is not None and os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def _finite_or_none(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def compute_scenario_seed(
    *,
    version: str,
    map_name: str,
    slice_name: str,
    replica_idx: int = 0,
    base_seed: int = DEFAULT_SUITE_BASE_SEED,
) -> int:
    """Derive a cross-platform deterministic 31-bit seed for a scenario cell."""
    payload = f"{version}:{map_name}:{slice_name}:{int(replica_idx)}:{int(base_seed)}".encode()
    digest = hashlib.sha256(payload).digest()
    seed = int.from_bytes(digest[:4], byteorder="big", signed=False) & 0x7FFFFFFF
    return seed if seed > 0 else 1


@dataclass(frozen=True)
class ScenarioSpec:
    """Single deterministic scenario specification inside a `ScenarioSuite`."""

    scenario_id: str
    version: str
    map_name: str
    slice_name: str
    seed: int
    horizon: int = 80
    step_hz: int = 8
    ego_slot: int = 0
    ego_team: str = "CT"
    context_overrides: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if not str(self.scenario_id).strip():
            raise ValueError("ScenarioSpec.scenario_id must be non-empty")
        object.__setattr__(self, "scenario_id", str(self.scenario_id).strip())

        ver = str(self.version).strip()
        if ver not in SUPPORTED_SUITE_VERSIONS:
            raise ValueError(
                f"Unsupported suite version {self.version!r}; expected one of {sorted(SUPPORTED_SUITE_VERSIONS)}"
            )
        object.__setattr__(self, "version", ver)

        if not str(self.map_name).strip():
            raise ValueError("ScenarioSpec.map_name must be non-empty")
        object.__setattr__(self, "map_name", str(self.map_name).strip())

        sl = str(self.slice_name).strip().lower()
        if sl not in TACTICAL_SLICES:
            raise ValueError(
                f"ScenarioSpec.slice_name must be one of {list(TACTICAL_SLICES)}, got {self.slice_name!r}"
            )
        object.__setattr__(self, "slice_name", sl)

        object.__setattr__(self, "seed", int(self.seed))
        if self.seed < 0:
            raise ValueError(f"ScenarioSpec.seed must be >= 0, got {self.seed}")

        object.__setattr__(self, "horizon", int(self.horizon))
        if not (1 <= self.horizon <= MAX_EPISODE_STEPS_LIMIT):
            raise ValueError(
                f"ScenarioSpec.horizon must be in [1, {MAX_EPISODE_STEPS_LIMIT}], got {self.horizon}"
            )

        object.__setattr__(self, "step_hz", int(self.step_hz))
        if self.step_hz < 1:
            raise ValueError(f"ScenarioSpec.step_hz must be >= 1, got {self.step_hz}")

        object.__setattr__(self, "ego_slot", int(self.ego_slot))
        if not (0 <= self.ego_slot < 10):
            raise ValueError(f"ScenarioSpec.ego_slot must be in [0, 9], got {self.ego_slot}")

        team = str(self.ego_team).strip().upper()
        if team not in ("CT", "T"):
            raise ValueError(f"ScenarioSpec.ego_team must be 'CT' or 'T', got {self.ego_team!r}")
        object.__setattr__(self, "ego_team", team)

        if self.context_overrides is not None:
            object.__setattr__(self, "context_overrides", dict(self.context_overrides))

    @property
    def duration_seconds(self) -> float:
        return float(self.horizon) / float(self.step_hz)

    def build_initial_context(self) -> dict[str, Any]:
        """Build deterministic tactical-slice initial telemetry when running without shard files."""
        rng = np.random.default_rng(self.seed)
        is_ct = default_team_mask_is_ct(self.ego_slot, self.ego_team, num_players=10)
        ego_is_ct = bool(is_ct[self.ego_slot])
        ally_slots = [s for s in range(10) if bool(is_ct[s]) == ego_is_ct and s != self.ego_slot]
        enemy_slots = [s for s in range(10) if bool(is_ct[s]) != ego_is_ct]

        alive = np.ones(10, dtype=bool)
        hp = np.full(10, 100.0, dtype=np.float32)
        positions = np.zeros((10, 3), dtype=np.float32)
        bomb_planted = False
        bomb_coords = np.array([280.0, 0.0, 0.0], dtype=np.float32)

        def _team_x(slot_is_ct: bool, dist: float, jitter_scale: float = 8.0) -> float:
            jx = float(rng.uniform(-jitter_scale, jitter_scale))
            return (-dist + jx) if slot_is_ct else (dist + jx)

        if self.slice_name == "duel":
            # Full 5v5 active rifle duel with primary opponent aligned across ego's lane.
            lane_offsets = [-180.0, -90.0, 90.0, 180.0]
            ego_y = float(rng.uniform(-6.0, 6.0))
            positions[self.ego_slot] = [_team_x(ego_is_ct, 220.0), ego_y, 0.0]
            for idx, s in enumerate(ally_slots):
                positions[s] = [
                    _team_x(ego_is_ct, 250.0),
                    lane_offsets[idx] + float(rng.uniform(-10.0, 10.0)),
                    0.0,
                ]
            positions[enemy_slots[0]] = [
                _team_x(not ego_is_ct, 220.0),
                ego_y + float(rng.uniform(-6.0, 6.0)),
                0.0,
            ]
            for idx, s in enumerate(enemy_slots[1:]):
                positions[s] = [
                    _team_x(not ego_is_ct, 250.0),
                    lane_offsets[idx] + float(rng.uniform(-10.0, 10.0)),
                    0.0,
                ]
            bomb_planted = False

        elif self.slice_name == "clutch":
            # Late-round 1v2 clutch: ego is sole survivor against 2 chipped enemies.
            alive[:] = False
            alive[self.ego_slot] = True
            alive[enemy_slots[0]] = True
            alive[enemy_slots[1]] = True

            hp[:] = 0.0
            hp[self.ego_slot] = float(np.round(rng.uniform(72.0, 90.0), 1))
            hp[enemy_slots[0]] = float(np.round(rng.uniform(55.0, 80.0), 1))
            hp[enemy_slots[1]] = float(np.round(rng.uniform(70.0, 95.0), 1))

            ego_y = float(rng.uniform(-15.0, 15.0))
            positions[self.ego_slot] = [_team_x(ego_is_ct, 200.0), ego_y, 0.0]
            positions[enemy_slots[0]] = [
                _team_x(not ego_is_ct, 200.0),
                ego_y + float(rng.uniform(-8.0, 8.0)),
                0.0,
            ]
            positions[enemy_slots[1]] = [
                _team_x(not ego_is_ct, 240.0),
                ego_y + 95.0 + float(rng.uniform(-10.0, 10.0)),
                0.0,
            ]
            # T defends planted bomb in 1v2; CT plays pre-plant 1v2 elimination clutch.
            bomb_planted = not ego_is_ct
            bomb_coords = np.array([180.0, ego_y, 0.0], dtype=np.float32)

        elif self.slice_name == "retake":
            # Post-plant 3v2 retake with C4 active on site.
            alive[:] = False
            alive[self.ego_slot] = True
            alive[ally_slots[0]] = True
            alive[ally_slots[1]] = True
            alive[enemy_slots[0]] = True
            alive[enemy_slots[1]] = True

            hp[:] = 0.0
            for s in (self.ego_slot, ally_slots[0], ally_slots[1]):
                hp[s] = float(np.round(rng.uniform(75.0, 100.0), 1))
            for s in (enemy_slots[0], enemy_slots[1]):
                hp[s] = float(np.round(rng.uniform(65.0, 95.0), 1))

            bomb_planted = True
            bomb_coords = np.array([160.0, 0.0, 0.0], dtype=np.float32)
            positions[self.ego_slot] = [_team_x(ego_is_ct, 140.0), 0.0, 0.0]
            positions[ally_slots[0]] = [_team_x(ego_is_ct, 165.0), -80.0, 0.0]
            positions[ally_slots[1]] = [_team_x(ego_is_ct, 165.0), 80.0, 0.0]
            positions[enemy_slots[0]] = [_team_x(not ego_is_ct, 190.0), -25.0, 0.0]
            positions[enemy_slots[1]] = [_team_x(not ego_is_ct, 220.0), 65.0, 0.0]

        elif self.slice_name == "eco":
            # Economy disadvantage: lower effective HP on ego team at close-quarters angles.
            alive[:] = True
            hp[self.ego_slot] = float(np.round(rng.uniform(65.0, 75.0), 1))
            for s in ally_slots:
                hp[s] = float(np.round(rng.uniform(60.0, 75.0), 1))
            for s in enemy_slots:
                hp[s] = 100.0

            lanes = [-150.0, -75.0, 0.0, 75.0, 150.0]
            ego_team_all = [self.ego_slot, *ally_slots]
            for idx, s in enumerate(ego_team_all):
                positions[s] = [
                    _team_x(ego_is_ct, 155.0),
                    lanes[idx] + float(rng.uniform(-8.0, 8.0)),
                    0.0,
                ]
            for idx, s in enumerate(enemy_slots):
                positions[s] = [
                    _team_x(not ego_is_ct, 155.0),
                    lanes[idx] + float(rng.uniform(-8.0, 8.0)),
                    0.0,
                ]
            bomb_planted = False

        ctx: dict[str, Any] = {
            "is_ct": is_ct,
            "alive": alive,
            "player_positions": positions,
            "player_hp": hp,
            "bomb_planted": bomb_planted,
            "bomb_coords": bomb_coords,
        }
        if self.context_overrides:
            ctx.update(dict(self.context_overrides))
        return ctx

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "version": self.version,
            "map_name": self.map_name,
            "slice_name": self.slice_name,
            "seed": self.seed,
            "horizon": self.horizon,
            "step_hz": self.step_hz,
            "duration_seconds": self.duration_seconds,
            "ego_slot": self.ego_slot,
            "ego_team": self.ego_team,
        }


def _default_horizon_for_preset(preset: str) -> int:
    return 40 if preset == "quick" else 160


def _generate_suite_scenarios(
    *,
    version: str,
    preset: str,
    horizon: int,
    step_hz: int,
    base_seed: int,
    maps: tuple[str, ...],
    slices: tuple[str, ...],
    episodes_per_cell: int = 1,
    ego_slot: int = 0,
    context_overrides: Mapping[str, Any] | None = None,
) -> tuple[ScenarioSpec, ...]:
    if episodes_per_cell < 1:
        raise ValueError(f"episodes_per_cell must be >= 1, got {episodes_per_cell}")

    scenarios: list[ScenarioSpec] = []
    if preset == "quick":
        # Stratified cycle covering every map and every tactical slice with minimal episodes.
        count = max(len(maps), len(slices)) * int(episodes_per_cell)
        for idx in range(count):
            m_idx = idx % len(maps)
            s_idx = idx % len(slices)
            rep_idx = idx // max(len(maps), len(slices))
            map_name = maps[m_idx]
            slice_name = slices[s_idx]
            ego_team = "CT" if (idx % 2 == 0) else "T"
            seed = compute_scenario_seed(
                version=version,
                map_name=map_name,
                slice_name=slice_name,
                replica_idx=rep_idx,
                base_seed=base_seed,
            )
            scenarios.append(
                ScenarioSpec(
                    scenario_id=f"{version}_{map_name}_{slice_name}_{rep_idx:02d}",
                    version=version,
                    map_name=map_name,
                    slice_name=slice_name,
                    seed=seed,
                    horizon=horizon,
                    step_hz=step_hz,
                    ego_slot=ego_slot,
                    ego_team=ego_team,
                    context_overrides=context_overrides,
                )
            )
        return tuple(scenarios)

    if preset == "full":
        for m_idx, map_name in enumerate(maps):
            for s_idx, slice_name in enumerate(slices):
                for rep_idx in range(int(episodes_per_cell)):
                    ego_team = "CT" if ((m_idx + s_idx + rep_idx) % 2 == 0) else "T"
                    seed = compute_scenario_seed(
                        version=version,
                        map_name=map_name,
                        slice_name=slice_name,
                        replica_idx=rep_idx,
                        base_seed=base_seed,
                    )
                    scenarios.append(
                        ScenarioSpec(
                            scenario_id=f"{version}_{map_name}_{slice_name}_{rep_idx:02d}",
                            version=version,
                            map_name=map_name,
                            slice_name=slice_name,
                            seed=seed,
                            horizon=horizon,
                            step_hz=step_hz,
                            ego_slot=ego_slot,
                            ego_team=ego_team,
                            context_overrides=context_overrides,
                        )
                    )
        return tuple(scenarios)

    raise ValueError(f"Unsupported suite preset {preset!r}; expected one of {list(SUITE_PRESETS)}")


@dataclass(frozen=True)
class ScenarioSuite:
    """Fixed, deterministic, versioned benchmark scenario suite (`v1`) across maps and slices."""

    version: str = SUITE_VERSION_V1
    preset: str = "full"
    horizon: int | None = None
    step_hz: int = 8
    base_seed: int = DEFAULT_SUITE_BASE_SEED
    maps: tuple[str, ...] = DEFAULT_SANDBOX_MAPS
    slices: tuple[str, ...] = TACTICAL_SLICES
    episodes_per_cell: int = 1
    ego_slot: int = 0
    context_overrides: Mapping[str, Any] | None = None
    scenarios: tuple[ScenarioSpec, ...] = ()

    def __post_init__(self) -> None:
        ver = str(self.version).strip()
        if ver not in SUPPORTED_SUITE_VERSIONS:
            raise ValueError(
                f"Unsupported suite version {self.version!r}; expected one of {sorted(SUPPORTED_SUITE_VERSIONS)}"
            )
        object.__setattr__(self, "version", ver)

        preset_clean = str(self.preset).strip().lower()
        if preset_clean not in (*SUITE_PRESETS, "custom"):
            raise ValueError(
                f"ScenarioSuite.preset must be one of {[*SUITE_PRESETS, 'custom']}, got {self.preset!r}"
            )
        object.__setattr__(self, "preset", preset_clean)

        eff_horizon = (
            _default_horizon_for_preset(preset_clean if preset_clean != "custom" else "full")
            if self.horizon is None
            else int(self.horizon)
        )
        if not (1 <= eff_horizon <= MAX_EPISODE_STEPS_LIMIT):
            raise ValueError(
                f"ScenarioSuite.horizon must be in [1, {MAX_EPISODE_STEPS_LIMIT}], got {eff_horizon}"
            )
        object.__setattr__(self, "horizon", eff_horizon)

        object.__setattr__(self, "step_hz", int(self.step_hz))
        if self.step_hz < 1:
            raise ValueError(f"ScenarioSuite.step_hz must be >= 1, got {self.step_hz}")

        object.__setattr__(self, "base_seed", int(self.base_seed))
        object.__setattr__(self, "episodes_per_cell", int(self.episodes_per_cell))
        if self.episodes_per_cell < 1:
            raise ValueError(f"ScenarioSuite.episodes_per_cell must be >= 1, got {self.episodes_per_cell}")

        object.__setattr__(self, "ego_slot", int(self.ego_slot))
        if not (0 <= self.ego_slot < 10):
            raise ValueError(f"ScenarioSuite.ego_slot must be in [0, 9], got {self.ego_slot}")

        maps_tuple = (self.maps,) if isinstance(self.maps, str) else tuple(str(m).strip() for m in self.maps)
        if not maps_tuple or any(not m for m in maps_tuple):
            raise ValueError("ScenarioSuite.maps must contain at least one non-empty map name")
        object.__setattr__(self, "maps", maps_tuple)

        slices_tuple = (
            (self.slices,)
            if isinstance(self.slices, str)
            else tuple(str(s).strip().lower() for s in self.slices)
        )
        if not slices_tuple or any(s not in TACTICAL_SLICES for s in slices_tuple):
            raise ValueError(
                f"ScenarioSuite.slices must be non-empty subset of {list(TACTICAL_SLICES)}, got {slices_tuple}"
            )
        object.__setattr__(self, "slices", slices_tuple)

        if self.scenarios:
            scen_tuple = tuple(self.scenarios)
        else:
            if preset_clean == "custom":
                raise ValueError("ScenarioSuite(preset='custom') requires explicit `scenarios`")
            scen_tuple = _generate_suite_scenarios(
                version=ver,
                preset=preset_clean,
                horizon=eff_horizon,
                step_hz=self.step_hz,
                base_seed=self.base_seed,
                maps=maps_tuple,
                slices=slices_tuple,
                episodes_per_cell=self.episodes_per_cell,
                ego_slot=self.ego_slot,
                context_overrides=self.context_overrides,
            )
        object.__setattr__(self, "scenarios", scen_tuple)

    @classmethod
    def v1(
        cls,
        *,
        preset: str = "full",
        horizon: int | None = None,
        step_hz: int = 8,
        base_seed: int = DEFAULT_SUITE_BASE_SEED,
        maps: Sequence[str] = DEFAULT_SANDBOX_MAPS,
        slices: Sequence[str] = TACTICAL_SLICES,
        episodes_per_cell: int = 1,
        ego_slot: int = 0,
        context_overrides: Mapping[str, Any] | None = None,
    ) -> ScenarioSuite:
        """Construct the canonical `v1` held-out scenario suite."""
        return cls(
            version=SUITE_VERSION_V1,
            preset=preset,
            horizon=horizon,
            step_hz=step_hz,
            base_seed=base_seed,
            maps=tuple(maps),
            slices=tuple(slices),
            episodes_per_cell=episodes_per_cell,
            ego_slot=ego_slot,
            context_overrides=context_overrides,
        )

    @classmethod
    def from_preset(
        cls,
        preset: str = "full",
        *,
        version: str = SUITE_VERSION_V1,
        horizon: int | None = None,
        step_hz: int = 8,
        base_seed: int = DEFAULT_SUITE_BASE_SEED,
        maps: Sequence[str] = DEFAULT_SANDBOX_MAPS,
        slices: Sequence[str] = TACTICAL_SLICES,
        episodes_per_cell: int = 1,
        ego_slot: int = 0,
        context_overrides: Mapping[str, Any] | None = None,
    ) -> ScenarioSuite:
        return cls(
            version=version,
            preset=preset,
            horizon=horizon,
            step_hz=step_hz,
            base_seed=base_seed,
            maps=tuple(maps),
            slices=tuple(slices),
            episodes_per_cell=episodes_per_cell,
            ego_slot=ego_slot,
            context_overrides=context_overrides,
        )

    def __len__(self) -> int:
        return len(self.scenarios)

    def __iter__(self) -> Iterator[ScenarioSpec]:
        return iter(self.scenarios)

    def __getitem__(self, index: int) -> ScenarioSpec:
        return self.scenarios[index]

    @property
    def horizon_steps(self) -> int:
        assert self.horizon is not None
        return int(self.horizon)

    @property
    def duration_seconds(self) -> float:
        return float(self.horizon_steps) / float(self.step_hz)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "preset": self.preset,
            "horizon": self.horizon_steps,
            "step_hz": self.step_hz,
            "duration_seconds": self.duration_seconds,
            "base_seed": self.base_seed,
            "num_scenarios": len(self.scenarios),
            "maps": list(self.maps),
            "slices": list(self.slices),
            "scenarios": [s.to_dict() for s in self.scenarios],
        }


@dataclass(frozen=True)
class EligibilityGates:
    """Anti-exploit eligibility thresholds for the Stage 4c dual-score leaderboard."""

    min_offline_aim_on_bbox: float = 0.05
    min_offline_window_fire_recall: float = 0.05
    max_drift_truncation_rate: float = 0.10
    require_offline_anchor: bool = True

    def __post_init__(self) -> None:
        for attr in (
            "min_offline_aim_on_bbox",
            "min_offline_window_fire_recall",
            "max_drift_truncation_rate",
        ):
            val = float(getattr(self, attr))
            if not math.isfinite(val) or not (0.0 <= val <= 1.0):
                raise ValueError(f"EligibilityGates.{attr} must be in [0.0, 1.0], got {val}")
            object.__setattr__(self, attr, val)
        object.__setattr__(self, "require_offline_anchor", bool(self.require_offline_anchor))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EligibilityGates:
        allowed = {f.name for f in fields(cls)}
        unknown = sorted(set(data.keys()) - allowed)
        if unknown:
            raise ValueError(f"Unknown keys in EligibilityGates: {unknown}")
        return cls(**dict(data))

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_offline_aim_on_bbox": self.min_offline_aim_on_bbox,
            "min_offline_window_fire_recall": self.min_offline_window_fire_recall,
            "max_drift_truncation_rate": self.max_drift_truncation_rate,
            "require_offline_anchor": self.require_offline_anchor,
        }


@dataclass(frozen=True)
class OfflineAnchorSummary:
    """Parsed Stage 1/2 held-out replay evaluation metrics anchoring real-frame grounding."""

    available: bool
    predictor_name: str | None = None
    source_path: str | None = None
    split: str | None = None
    n_rounds: int | None = None
    aim_on_bbox_rate: float | None = None
    window_fire_recall: float | None = None
    target_dir_acc: float | None = None
    time_to_first_shot_sec: float | None = None
    objective_f1: float | None = None
    wasd_f1: float | None = None
    critic_auc_le_0_5: float | None = None
    mean_ego_advantage: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "predictor_name": self.predictor_name,
            "source_path": self.source_path,
            "split": self.split,
            "n_rounds": self.n_rounds,
            "aim_on_bbox_rate": _finite_or_none(self.aim_on_bbox_rate),
            "window_fire_recall": _finite_or_none(self.window_fire_recall),
            "target_dir_acc": _finite_or_none(self.target_dir_acc),
            "time_to_first_shot_sec": _finite_or_none(self.time_to_first_shot_sec),
            "objective_f1": _finite_or_none(self.objective_f1),
            "wasd_f1": _finite_or_none(self.wasd_f1),
            "critic_auc_le_0_5": _finite_or_none(self.critic_auc_le_0_5),
            "mean_ego_advantage": _finite_or_none(self.mean_ego_advantage),
        }


def _select_predictor_key(
    candidates: Sequence[str],
    requested: str | None,
) -> str | None:
    if not candidates:
        return None
    if requested is not None:
        if requested not in candidates:
            raise ValueError(
                f"Requested offline predictor {requested!r} not found in report predictors {list(candidates)}"
            )
        return requested
    if "stage2_policy" in candidates:
        return "stage2_policy"
    for name in candidates:
        if name not in _BASELINE_PREDICTOR_NAMES and not name.endswith("_zero_prev_action"):
            return name
    return candidates[0]


def load_offline_anchor(
    source: str | Path | Mapping[str, Any] | OfflineAnchorSummary | None,
    *,
    predictor_name: str | None = None,
) -> OfflineAnchorSummary:
    """Load or parse an offline Stage 1/2 evaluation report JSON or mock anchor dictionary."""
    if source is None:
        return OfflineAnchorSummary(available=False)
    if isinstance(source, OfflineAnchorSummary):
        return source

    source_path_str: str | None = None
    raw: Mapping[str, Any]
    if isinstance(source, (str, Path)):
        raw_str = str(source).strip()
        if "#" in raw_str and not Path(raw_str).exists():
            path_part, frag = raw_str.rsplit("#", 1)
            path = Path(path_part.strip())
            if predictor_name is None and frag.strip():
                predictor_name = frag.strip()
        else:
            path = Path(raw_str)
        if not path.exists():
            raise FileNotFoundError(f"Offline evaluation report JSON not found: {path}")
        source_path_str = str(path)
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(loaded, Mapping):
            raise ValueError(f"Expected JSON object in {path}, got {type(loaded).__name__}")
        raw = loaded
    elif isinstance(source, Mapping):
        raw = source
        if raw.get("source_path") is not None:
            source_path_str = str(raw["source_path"])
    else:
        raise TypeError(
            f"Unsupported offline_eval type {type(source).__name__}; expected path, dict, or None"
        )

    if "available" in raw and not bool(raw["available"]):
        return OfflineAnchorSummary(available=False, source_path=source_path_str)

    summary_map = raw.get("summary") if isinstance(raw.get("summary"), Mapping) else {}
    predictors_map = (
        raw.get("predictors")
        if isinstance(raw.get("predictors"), Mapping)
        else (
            raw.get("action_benchmarks")
            if isinstance(raw.get("action_benchmarks"), Mapping)
            else {}
        )
    )

    cand_keys = list(dict.fromkeys([*summary_map.keys(), *predictors_map.keys()]))
    chosen_pred = _select_predictor_key(cand_keys, predictor_name)

    pred_summary: Mapping[str, Any] = {}
    if chosen_pred is not None and isinstance(summary_map.get(chosen_pred), Mapping):
        pred_summary = summary_map[chosen_pred]

    slices_map: Mapping[str, Any] = {}
    if chosen_pred is not None and isinstance(predictors_map.get(chosen_pred), Mapping):
        pred_entry = predictors_map[chosen_pred]
        if isinstance(pred_entry.get("slices"), Mapping):
            slices_map = pred_entry["slices"]
    elif isinstance(raw.get("slices"), Mapping):
        slices_map = raw["slices"]
        if chosen_pred is None and raw.get("predictor") is not None:
            chosen_pred = str(raw["predictor"])

    if chosen_pred is None and raw.get("predictor_name") is not None:
        chosen_pred = str(raw["predictor_name"])

    s1 = (
        slices_map.get("active_duel")
        if isinstance(slices_map.get("active_duel"), Mapping)
        else (
            slices_map.get("slice_1_active_duel")
            if isinstance(slices_map.get("slice_1_active_duel"), Mapping)
            else {}
        )
    )
    s2 = (
        slices_map.get("damage_kill_initiation")
        if isinstance(slices_map.get("damage_kill_initiation"), Mapping)
        else (
            slices_map.get("slice_2_damage_kill_init")
            if isinstance(slices_map.get("slice_2_damage_kill_init"), Mapping)
            else {}
        )
    )
    s3 = (
        slices_map.get("objective")
        if isinstance(slices_map.get("objective"), Mapping)
        else (
            slices_map.get("slice_3_objective")
            if isinstance(slices_map.get("slice_3_objective"), Mapping)
            else {}
        )
    )
    s4 = (
        slices_map.get("navigation")
        if isinstance(slices_map.get("navigation"), Mapping)
        else (
            slices_map.get("slice_4_navigation")
            if isinstance(slices_map.get("slice_4_navigation"), Mapping)
            else {}
        )
    )

    def _first_float(*vals: Any) -> float | None:
        for v in vals:
            parsed = _finite_or_none(v)
            if parsed is not None:
                return parsed
        return None

    aim_on_bbox = _first_float(
        raw.get("aim_on_bbox_rate"),
        raw.get("offline_aim_on_bbox"),
        raw.get("aim_on_bbox"),
        pred_summary.get("aim_on_bbox_rate"),
        s2.get("aim_on_bbox_rate"),
    )
    win_fire_recall = _first_float(
        raw.get("window_fire_recall"),
        raw.get("offline_window_fire_recall"),
        pred_summary.get("window_fire_recall"),
        s2.get("window_fire_recall"),
    )
    target_dir_acc = _first_float(
        raw.get("target_dir_acc"),
        pred_summary.get("target_dir_acc"),
        s1.get("target_dir_acc"),
    )
    ttfs = _first_float(
        raw.get("time_to_first_shot_sec"),
        pred_summary.get("time_to_first_shot_sec"),
        s1.get("time_to_first_shot_sec"),
    )
    obj_f1 = _first_float(raw.get("objective_f1"), s3.get("objective_f1"))
    wasd_f1 = _first_float(raw.get("wasd_f1"), s4.get("wasd_f1"))

    critic_sec = raw.get("critic") if isinstance(raw.get("critic"), Mapping) else {}
    adv_sec = (
        critic_sec.get("advantage_separation")
        if isinstance(critic_sec.get("advantage_separation"), Mapping)
        else {}
    )
    critic_auc = _first_float(
        raw.get("critic_auc_le_0_5"),
        raw.get("val_auc_le_0_5"),
        critic_sec.get("val_auc_le_0_5"),
    )
    mean_ego_adv = _first_float(
        raw.get("mean_ego_advantage"),
        raw.get("advantage_mean_diff"),
        adv_sec.get("mean_diff"),
        adv_sec.get("mean_hit_kill"),
    )

    split_val = str(raw["split"]) if raw.get("split") is not None else None
    n_rounds_val: int | None = None
    if raw.get("n_rounds") is not None:
        try:
            n_rounds_val = int(raw["n_rounds"])
        except (TypeError, ValueError):
            n_rounds_val = None

    return OfflineAnchorSummary(
        available=True,
        predictor_name=chosen_pred,
        source_path=source_path_str,
        split=split_val,
        n_rounds=n_rounds_val,
        aim_on_bbox_rate=aim_on_bbox,
        window_fire_recall=win_fire_recall,
        target_dir_acc=target_dir_acc,
        time_to_first_shot_sec=ttfs,
        objective_f1=obj_f1,
        wasd_f1=wasd_f1,
        critic_auc_le_0_5=critic_auc,
        mean_ego_advantage=mean_ego_adv,
    )


@dataclass(frozen=True)
class DreamedScoreSummary:
    """Closed-loop `DreamedCS2Env` performance aggregated over a `ScenarioSuite`."""

    suite_version: str
    suite_preset: str
    horizon: int
    step_hz: int
    num_episodes: int
    mean_return: float
    std_return: float
    min_return: float
    max_return: float
    total_kills: int
    total_deaths: int
    kd_ratio: float
    mean_damage_dealt: float
    mean_damage_taken: float
    mean_damage_delta: float
    objective_completion_rate: float
    mean_survival_steps: float
    mean_survival_seconds: float
    truncation_rate: float
    drift_truncation_rate: float
    drift_free_survival_rate: float
    mean_latent_rms: float | None
    max_latent_rms: float | None
    reward_terms_mean: dict[str, float] = field(default_factory=dict)
    per_slice: dict[str, dict[str, Any]] = field(default_factory=dict)
    per_map: dict[str, dict[str, Any]] = field(default_factory=dict)
    episodes: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self, *, include_episodes: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "suite_version": self.suite_version,
            "suite_preset": self.suite_preset,
            "horizon": self.horizon,
            "step_hz": self.step_hz,
            "num_episodes": self.num_episodes,
            "mean_return": self.mean_return,
            "std_return": self.std_return,
            "min_return": self.min_return,
            "max_return": self.max_return,
            "total_kills": self.total_kills,
            "total_deaths": self.total_deaths,
            "kd_ratio": self.kd_ratio,
            "mean_damage_dealt": self.mean_damage_dealt,
            "mean_damage_taken": self.mean_damage_taken,
            "mean_damage_delta": self.mean_damage_delta,
            "objective_completion_rate": self.objective_completion_rate,
            "mean_survival_steps": self.mean_survival_steps,
            "mean_length": self.mean_survival_steps,
            "mean_survival_seconds": self.mean_survival_seconds,
            "truncation_rate": self.truncation_rate,
            "drift_truncation_rate": self.drift_truncation_rate,
            "drift_free_survival_rate": self.drift_free_survival_rate,
            "mean_latent_rms": _finite_or_none(self.mean_latent_rms),
            "max_latent_rms": _finite_or_none(self.max_latent_rms),
            "reward_terms_mean": dict(self.reward_terms_mean),
            "per_slice": dict(self.per_slice),
            "per_map": dict(self.per_map),
        }
        if include_episodes:
            payload["episodes"] = list(self.episodes)
        return _sanitize_json_value(payload)


@dataclass(frozen=True)
class LeaderboardEntry:
    """Dual-score leaderboard record pairing closed-loop dreamed score and offline anchor."""

    bot_name: str
    bot_spec: str
    bot_class: str
    opponent_controller: str
    dreamed: DreamedScoreSummary
    offline: OfflineAnchorSummary
    gates: EligibilityGates
    eligible: bool
    drift_flagged: bool
    offline_flagged: bool
    status: str
    ineligibility_reasons: tuple[str, ...] = ()
    gate_checks: dict[str, bool] = field(default_factory=dict)
    rank: int | None = None

    def to_dict(self, *, include_episodes: bool = True) -> dict[str, Any]:
        return _sanitize_json_value(
            {
                "rank": self.rank,
                "bot_name": self.bot_name,
                "bot_spec": self.bot_spec,
                "bot_class": self.bot_class,
                "opponent_controller": self.opponent_controller,
                "eligible": self.eligible,
                "drift_flagged": self.drift_flagged,
                "offline_flagged": self.offline_flagged,
                "status": self.status,
                "ineligibility_reasons": list(self.ineligibility_reasons),
                "gate_checks": dict(self.gate_checks),
                "gates": self.gates.to_dict(),
                "dreamed": self.dreamed.to_dict(include_episodes=include_episodes),
                "offline": self.offline.to_dict(),
            }
        )


def evaluate_eligibility(
    dreamed: DreamedScoreSummary,
    offline: OfflineAnchorSummary,
    gates: EligibilityGates,
) -> tuple[bool, bool, bool, str, tuple[str, ...], dict[str, bool]]:
    """Evaluate drift and offline ground-truth anchor gates for a candidate bot."""
    reasons: list[str] = []

    drift_ok = bool(dreamed.drift_truncation_rate <= gates.max_drift_truncation_rate + 1e-12)
    if not drift_ok:
        reasons.append(
            f"drift_truncation_rate ({dreamed.drift_truncation_rate:.4f}) > "
            f"max_drift_truncation_rate ({gates.max_drift_truncation_rate:.4f})"
        )

    anchor_present_ok = True
    bbox_ok = True
    fire_recall_ok = True

    if not offline.available:
        if gates.require_offline_anchor:
            anchor_present_ok = False
            bbox_ok = False
            fire_recall_ok = False
            reasons.append("missing_offline_anchor")
    else:
        if offline.aim_on_bbox_rate is None:
            if gates.min_offline_aim_on_bbox > 0.0 or gates.require_offline_anchor:
                bbox_ok = False
                reasons.append("offline_aim_on_bbox_missing")
        elif offline.aim_on_bbox_rate + 1e-12 < gates.min_offline_aim_on_bbox:
            bbox_ok = False
            reasons.append(
                f"offline_aim_on_bbox ({offline.aim_on_bbox_rate:.4f}) < "
                f"min_offline_aim_on_bbox ({gates.min_offline_aim_on_bbox:.4f})"
            )

        if offline.window_fire_recall is None:
            if gates.min_offline_window_fire_recall > 0.0 or gates.require_offline_anchor:
                fire_recall_ok = False
                reasons.append("offline_window_fire_recall_missing")
        elif offline.window_fire_recall + 1e-12 < gates.min_offline_window_fire_recall:
            fire_recall_ok = False
            reasons.append(
                f"offline_window_fire_recall ({offline.window_fire_recall:.4f}) < "
                f"min_offline_window_fire_recall ({gates.min_offline_window_fire_recall:.4f})"
            )

    drift_flagged = not drift_ok
    offline_flagged = not (anchor_present_ok and bbox_ok and fire_recall_ok)
    eligible = not drift_flagged and not offline_flagged

    if eligible:
        status = "ELIGIBLE"
    elif drift_flagged and offline_flagged:
        status = "INELIGIBLE_DRIFT_AND_OFFLINE"
    elif drift_flagged:
        status = "INELIGIBLE_DRIFT_EXPLOIT"
    else:
        status = "INELIGIBLE_OFFLINE_ANCHOR"

    gate_checks = {
        "max_drift_truncation_rate": drift_ok,
        "offline_anchor_present": anchor_present_ok,
        "min_offline_aim_on_bbox": bbox_ok,
        "min_offline_window_fire_recall": fire_recall_ok,
    }
    return eligible, drift_flagged, offline_flagged, status, tuple(reasons), gate_checks


def _aggregate_episode_subset(episodes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    kills = int(sum(int(ep["kills"]) for ep in episodes))
    deaths = int(sum(int(ep["deaths"]) for ep in episodes))
    return {
        "episodes": len(episodes),
        "mean_return": float(np.mean([float(ep["return"]) for ep in episodes])),
        "mean_survival_steps": float(np.mean([float(ep["survival_steps"]) for ep in episodes])),
        "kills": kills,
        "deaths": deaths,
        "kd_ratio": float(kills) / float(max(1, deaths)),
        "mean_damage_delta": float(np.mean([float(ep["damage_delta"]) for ep in episodes])),
        "objective_completion_rate": float(
            np.mean([bool(ep["objective_completed"]) for ep in episodes])
        ),
        "truncation_rate": float(np.mean([bool(ep["truncated"]) for ep in episodes])),
        "drift_truncation_rate": float(np.mean([bool(ep["drift_truncated"]) for ep in episodes])),
    }


def _resolve_gates(
    gates: EligibilityGates | None,
    *,
    min_offline_aim_on_bbox: float | None,
    min_offline_window_fire_recall: float | None,
    max_drift_truncation_rate: float | None,
    require_offline_anchor: bool | None,
) -> EligibilityGates:
    base = gates if gates is not None else EligibilityGates()
    return EligibilityGates(
        min_offline_aim_on_bbox=(
            base.min_offline_aim_on_bbox
            if min_offline_aim_on_bbox is None
            else float(min_offline_aim_on_bbox)
        ),
        min_offline_window_fire_recall=(
            base.min_offline_window_fire_recall
            if min_offline_window_fire_recall is None
            else float(min_offline_window_fire_recall)
        ),
        max_drift_truncation_rate=(
            base.max_drift_truncation_rate
            if max_drift_truncation_rate is None
            else float(max_drift_truncation_rate)
        ),
        require_offline_anchor=(
            base.require_offline_anchor
            if require_offline_anchor is None
            else bool(require_offline_anchor)
        ),
    )


def _run_suite_on_env(
    env: DreamedCS2Env,
    bot: BotPolicy,
    suite: ScenarioSuite,
) -> DreamedScoreSummary:
    orig_config = env.config
    has_engine_ego_slot = hasattr(env.engine, "ego_slot")
    has_engine_ego_team = hasattr(env.engine, "ego_team")
    orig_engine_slot = getattr(env.engine, "ego_slot", None)
    orig_engine_team = getattr(env.engine, "ego_team", None)
    has_shards = bool(env._shard_entries)
    merged_maps = tuple(dict.fromkeys([*orig_config.scenario.maps, *suite.maps]))

    episodes: list[dict[str, Any]] = []
    try:
        for ep_idx, spec in enumerate(suite.scenarios):
            step_scenario_cfg = dataclasses.replace(
                orig_config.scenario,
                maps=merged_maps,
                ego_slot=spec.ego_slot,
                ego_team=spec.ego_team,
                max_episode_steps=spec.horizon,
                step_hz=spec.step_hz,
            )
            env.config = dataclasses.replace(orig_config, scenario=step_scenario_cfg)
            if has_engine_ego_slot:
                env.engine.ego_slot = spec.ego_slot  # type: ignore[attr-defined]
            if has_engine_ego_team:
                env.engine.ego_team = spec.ego_team  # type: ignore[attr-defined]

            reset_opts: dict[str, Any] = {"map": spec.map_name}
            if not has_shards:
                reset_opts["context"] = spec.build_initial_context()
            elif spec.context_overrides:
                # Preserve shard sampling unless explicit context overrides were supplied.
                reset_opts["context"] = spec.build_initial_context()

            obs, info = env.reset(seed=spec.seed, options=reset_opts)
            bot_info = {
                **info,
                "scenario_id": spec.scenario_id,
                "slice_name": spec.slice_name,
                "suite_version": spec.version,
                "horizon": spec.horizon,
            }
            bot.reset(obs, bot_info)

            terminated = False
            truncated = False
            latent_rms_trace: list[float] = []
            if math.isfinite(float(info["latent_rms"])):
                latent_rms_trace.append(float(info["latent_rms"]))

            while not (terminated or truncated):
                action = bot.act(obs, bot_info)
                obs, _, terminated, truncated, info = env.step(action)
                bot_info = {
                    **info,
                    "scenario_id": spec.scenario_id,
                    "slice_name": spec.slice_name,
                    "suite_version": spec.version,
                    "horizon": spec.horizon,
                }
                if math.isfinite(float(info["latent_rms"])):
                    latent_rms_trace.append(float(info["latent_rms"]))

            ep_summary = dict(info["episode"])
            trunc_reason = ep_summary["truncation_reason"]
            drift_truncated = trunc_reason in ("latent_drift", "non_finite_latent")
            mean_rms = float(np.mean(latent_rms_trace)) if latent_rms_trace else None
            max_rms = float(np.max(latent_rms_trace)) if latent_rms_trace else None

            episodes.append(
                {
                    "episode_idx": ep_idx,
                    "scenario_id": spec.scenario_id,
                    "slice_name": spec.slice_name,
                    "map_name": str(info["map_name"]),
                    "seed": int(spec.seed),
                    "horizon": int(spec.horizon),
                    "ego_slot": int(info["ego_slot"]),
                    "ego_team": str(info["ego_team"]),
                    "return": float(ep_summary["return"]),
                    "survival_steps": int(ep_summary["length"]),
                    "survival_seconds": float(ep_summary["survival_seconds"]),
                    "kills": int(ep_summary["kills"]),
                    "deaths": int(ep_summary["deaths"]),
                    "damage_dealt": float(ep_summary["damage_dealt"]),
                    "damage_taken": float(ep_summary["damage_taken"]),
                    "damage_delta": float(ep_summary["damage_delta"]),
                    "bomb_events": int(ep_summary["bomb_events"]),
                    "objective_completed": bool(ep_summary.get("objective_completed", False)),
                    "terminated": bool(ep_summary["terminated"]),
                    "truncated": bool(ep_summary["truncated"]),
                    "termination_reason": ep_summary["termination_reason"],
                    "truncation_reason": trunc_reason,
                    "drift_truncated": bool(drift_truncated),
                    "mean_latent_rms": mean_rms,
                    "max_latent_rms": max_rms,
                    "reward_terms": dict(ep_summary["reward_terms"]),
                }
            )
    finally:
        env.config = orig_config
        if has_engine_ego_slot:
            env.engine.ego_slot = orig_engine_slot  # type: ignore[attr-defined]
        if has_engine_ego_team:
            env.engine.ego_team = orig_engine_team  # type: ignore[attr-defined]

    returns = np.array([ep["return"] for ep in episodes], dtype=np.float64)
    surv_steps = np.array([ep["survival_steps"] for ep in episodes], dtype=np.float64)
    surv_secs = np.array([ep["survival_seconds"] for ep in episodes], dtype=np.float64)
    dmg_dealt = np.array([ep["damage_dealt"] for ep in episodes], dtype=np.float64)
    dmg_taken = np.array([ep["damage_taken"] for ep in episodes], dtype=np.float64)
    dmg_delta = np.array([ep["damage_delta"] for ep in episodes], dtype=np.float64)
    obj_flags = np.array([ep["objective_completed"] for ep in episodes], dtype=np.float64)
    trunc_flags = np.array([ep["truncated"] for ep in episodes], dtype=np.float64)
    drift_flags = np.array([ep["drift_truncated"] for ep in episodes], dtype=np.float64)

    total_kills = int(sum(ep["kills"] for ep in episodes))
    total_deaths = int(sum(ep["deaths"] for ep in episodes))
    kd_ratio = float(total_kills) / float(max(1, total_deaths))

    finite_means = [
        float(ep["mean_latent_rms"])
        for ep in episodes
        if ep["mean_latent_rms"] is not None and math.isfinite(float(ep["mean_latent_rms"]))
    ]
    finite_maxes = [
        float(ep["max_latent_rms"])
        for ep in episodes
        if ep["max_latent_rms"] is not None and math.isfinite(float(ep["max_latent_rms"]))
    ]

    reward_terms_mean = {
        k: float(np.mean([ep["reward_terms"][k] for ep in episodes])) for k in REWARD_TERM_NAMES
    }

    per_slice: dict[str, dict[str, Any]] = {}
    for sl in dict.fromkeys(ep["slice_name"] for ep in episodes):
        per_slice[sl] = _aggregate_episode_subset([ep for ep in episodes if ep["slice_name"] == sl])

    per_map: dict[str, dict[str, Any]] = {}
    for mp in dict.fromkeys(ep["map_name"] for ep in episodes):
        per_map[mp] = _aggregate_episode_subset([ep for ep in episodes if ep["map_name"] == mp])

    drift_rate = float(np.mean(drift_flags))
    return DreamedScoreSummary(
        suite_version=suite.version,
        suite_preset=suite.preset,
        horizon=suite.horizon_steps,
        step_hz=suite.step_hz,
        num_episodes=len(episodes),
        mean_return=float(np.mean(returns)),
        std_return=float(np.std(returns)),
        min_return=float(np.min(returns)),
        max_return=float(np.max(returns)),
        total_kills=total_kills,
        total_deaths=total_deaths,
        kd_ratio=kd_ratio,
        mean_damage_dealt=float(np.mean(dmg_dealt)),
        mean_damage_taken=float(np.mean(dmg_taken)),
        mean_damage_delta=float(np.mean(dmg_delta)),
        objective_completion_rate=float(np.mean(obj_flags)),
        mean_survival_steps=float(np.mean(surv_steps)),
        mean_survival_seconds=float(np.mean(surv_secs)),
        truncation_rate=float(np.mean(trunc_flags)),
        drift_truncation_rate=drift_rate,
        drift_free_survival_rate=float(1.0 - drift_rate),
        mean_latent_rms=float(np.mean(finite_means)) if finite_means else None,
        max_latent_rms=float(np.max(finite_maxes)) if finite_maxes else None,
        reward_terms_mean=reward_terms_mean,
        per_slice=per_slice,
        per_map=per_map,
        episodes=episodes,
    )


def run_dual_score_benchmark(
    env: DreamedCS2Env | DreamedEnvConfig,
    bot: BotPolicy,
    *,
    bot_name: str | None = None,
    bot_spec: str | None = None,
    suite: ScenarioSuite | None = None,
    offline_eval: str | Path | Mapping[str, Any] | OfflineAnchorSummary | None = None,
    offline_predictor_name: str | None = None,
    gates: EligibilityGates | None = None,
    min_offline_aim_on_bbox: float | None = None,
    min_offline_window_fire_recall: float | None = None,
    max_drift_truncation_rate: float | None = None,
    require_offline_anchor: bool | None = None,
    allow_unsafe_pickle: bool = False,
) -> LeaderboardEntry:
    """Evaluate `bot` on `ScenarioSuite` inside `DreamedCS2Env` and apply anti-exploit gates."""
    eff_suite = suite if suite is not None else ScenarioSuite.v1(preset="full")
    eff_gates = _resolve_gates(
        gates,
        min_offline_aim_on_bbox=min_offline_aim_on_bbox,
        min_offline_window_fire_recall=min_offline_window_fire_recall,
        max_drift_truncation_rate=max_drift_truncation_rate,
        require_offline_anchor=require_offline_anchor,
    )
    offline_summary = load_offline_anchor(offline_eval, predictor_name=offline_predictor_name)

    resolved_name = (
        str(bot_name).strip()
        if bot_name is not None and str(bot_name).strip()
        else type(bot).__name__
    )
    resolved_spec = (
        str(bot_spec).strip()
        if bot_spec is not None and str(bot_spec).strip()
        else resolved_name
    )

    if isinstance(env, DreamedEnvConfig):
        with DreamedCS2Env(env, allow_unsafe_pickle=allow_unsafe_pickle) as owned_env:
            opp_ctrl = (
                owned_env.config.action.opponent_controller
                if owned_env.config.scenario.num_views > 1
                else "none"
            )
            dreamed_summary = _run_suite_on_env(owned_env, bot, eff_suite)
    elif isinstance(env, DreamedCS2Env):
        opp_ctrl = (
            env.config.action.opponent_controller
            if env.config.scenario.num_views > 1
            else "none"
        )
        dreamed_summary = _run_suite_on_env(env, bot, eff_suite)
    else:
        raise TypeError(
            f"Expected DreamedCS2Env or DreamedEnvConfig for `env`, got {type(env).__name__}"
        )

    eligible, drift_flagged, offline_flagged, status, reasons, gate_checks = evaluate_eligibility(
        dreamed_summary,
        offline_summary,
        eff_gates,
    )
    return LeaderboardEntry(
        bot_name=resolved_name,
        bot_spec=resolved_spec,
        bot_class=type(bot).__name__,
        opponent_controller=opp_ctrl,
        dreamed=dreamed_summary,
        offline=offline_summary,
        gates=eff_gates,
        eligible=eligible,
        drift_flagged=drift_flagged,
        offline_flagged=offline_flagged,
        status=status,
        ineligibility_reasons=reasons,
        gate_checks=gate_checks,
        rank=None,
    )


def rank_leaderboard(entries: Sequence[LeaderboardEntry]) -> list[LeaderboardEntry]:
    """Rank eligible bots ahead of ineligible/drift-exploiting entries deterministically."""
    eligible_entries = sorted(
        (e for e in entries if e.eligible),
        key=lambda e: (
            -e.dreamed.mean_return,
            -e.dreamed.objective_completion_rate,
            -e.dreamed.kd_ratio,
            -e.dreamed.mean_damage_delta,
            e.bot_name,
        ),
    )
    ineligible_entries = sorted(
        (e for e in entries if not e.eligible),
        key=lambda e: (
            e.drift_flagged,  # Non-drift offline failures before drift exploiters
            -e.dreamed.mean_return,
            -e.dreamed.objective_completion_rate,
            e.bot_name,
        ),
    )

    ranked: list[LeaderboardEntry] = []
    for idx, entry in enumerate(eligible_entries, start=1):
        ranked.append(dataclasses.replace(entry, rank=idx))
    for entry in ineligible_entries:
        ranked.append(dataclasses.replace(entry, rank=None))
    return ranked


def _fmt_opt_metric(val: float | None, digits: int = 3) -> str:
    if val is None or not math.isfinite(val):
        return "N/A"
    return f"{val:.{digits}f}"


def _format_status_badge(entry: LeaderboardEntry) -> str:
    if entry.eligible:
        return "ELIGIBLE"
    if entry.drift_flagged and entry.offline_flagged:
        return "INELIGIBLE (DRIFT + OFFLINE)"
    if entry.drift_flagged:
        return "INELIGIBLE (DRIFT EXPLOIT)"
    return "INELIGIBLE (OFFLINE ANCHOR)"


def render_leaderboard_markdown(
    entries: Sequence[LeaderboardEntry],
    *,
    suite: ScenarioSuite | None = None,
    gates: EligibilityGates | None = None,
    title: str = "CS2 Dreamed RL Dual-Score Leaderboard",
) -> str:
    """Render ranked dual-score leaderboard entries into a clean Markdown report."""
    ranked = rank_leaderboard(entries)
    eff_gates = gates or (ranked[0].gates if ranked else EligibilityGates())

    lines: list[str] = [f"# {title}", ""]
    if suite is not None:
        lines.append(
            f"- Suite: `{suite.version}` (`{suite.preset}`) | Scenarios: `{len(suite)}` "
            f"| Horizon: `{suite.horizon_steps}` steps (`{suite.duration_seconds:.1f}s` @ `{suite.step_hz}` Hz)"
        )
    elif ranked:
        d0 = ranked[0].dreamed
        lines.append(
            f"- Suite: `{d0.suite_version}` (`{d0.suite_preset}`) | Scenarios: `{d0.num_episodes}` "
            f"| Horizon: `{d0.horizon}` steps (`{d0.horizon / max(1, d0.step_hz):.1f}s` @ `{d0.step_hz}` Hz)"
        )

    lines.append(
        f"- Eligibility Gates: `min_offline_aim_on_bbox >= {eff_gates.min_offline_aim_on_bbox:.3f}`, "
        f"`min_offline_window_fire_recall >= {eff_gates.min_offline_window_fire_recall:.3f}`, "
        f"`max_drift_truncation_rate <= {eff_gates.max_drift_truncation_rate * 100.0:.1f}%`, "
        f"`require_offline_anchor={eff_gates.require_offline_anchor}`"
    )
    lines.extend(
        [
            "",
            "## Overall Dual-Score Standings",
            "",
            "| Rank | Bot | Status | Dreamed Return | K/D | Dmg Delta | Obj % | Survival (steps) | Drift Trunc % | Offline BBox | Offline Fire Recall | Gate Notes |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )

    for entry in ranked:
        rank_str = f"#{entry.rank}" if entry.rank is not None else "-"
        status_str = _format_status_badge(entry)
        d = entry.dreamed
        off = entry.offline
        notes = "PASS" if entry.eligible else "; ".join(entry.ineligibility_reasons)
        lines.append(
            f"| {rank_str} "
            f"| `{entry.bot_name}` "
            f"| {status_str} "
            f"| {d.mean_return:.4f} "
            f"| {d.kd_ratio:.2f} "
            f"| {d.mean_damage_delta:.1f} "
            f"| {d.objective_completion_rate * 100.0:.1f}% "
            f"| {d.mean_survival_steps:.1f} "
            f"| {d.drift_truncation_rate * 100.0:.1f}% "
            f"| {_fmt_opt_metric(off.aim_on_bbox_rate, 3)} "
            f"| {_fmt_opt_metric(off.window_fire_recall, 3)} "
            f"| {notes} |"
        )

    if ranked and any(e.dreamed.per_slice for e in ranked):
        lines.extend(
            [
                "",
                "## Tactical Slice Breakdown (Mean Return)",
                "",
                "| Bot | Status | Duel | Clutch | Retake | Eco |",
                "|---|---|---:|---:|---:|---:|",
            ]
        )
        for entry in ranked:
            ps = entry.dreamed.per_slice

            def _slice_ret(name: str, ps_map: Mapping[str, Any] = ps) -> str:
                if name not in ps_map:
                    return "N/A"
                return f"{float(ps_map[name]['mean_return']):.4f}"

            lines.append(
                f"| `{entry.bot_name}` "
                f"| {_format_status_badge(entry)} "
                f"| {_slice_ret('duel')} "
                f"| {_slice_ret('clutch')} "
                f"| {_slice_ret('retake')} "
                f"| {_slice_ret('eco')} |"
            )

    lines.append("")
    return "\n".join(lines)


def build_leaderboard_report(
    entries: Sequence[LeaderboardEntry],
    *,
    suite: ScenarioSuite | None = None,
    gates: EligibilityGates | None = None,
    config: DreamedEnvConfig | None = None,
    include_episodes: bool = True,
) -> dict[str, Any]:
    """Assemble strict RFC 8259 JSON-serializable leaderboard report payload."""
    ranked = rank_leaderboard(entries)
    eff_gates = gates or (ranked[0].gates if ranked else EligibilityGates())

    payload: dict[str, Any] = {
        "suite": suite.to_dict() if suite is not None else None,
        "gates": eff_gates.to_dict(),
        "config": config.to_dict() if config is not None else None,
        "num_bots": len(ranked),
        "num_eligible": sum(1 for e in ranked if e.eligible),
        "num_ineligible": sum(1 for e in ranked if not e.eligible),
        "num_drift_flagged": sum(1 for e in ranked if e.drift_flagged),
        "entries": [e.to_dict(include_episodes=include_episodes) for e in ranked],
    }
    return _sanitize_json_value(payload)


def write_leaderboard_reports(
    entries: Sequence[LeaderboardEntry],
    out_dir: str | Path,
    *,
    suite: ScenarioSuite | None = None,
    gates: EligibilityGates | None = None,
    config: DreamedEnvConfig | None = None,
    include_episodes: bool = True,
    prefix: str = "leaderboard",
) -> tuple[Path, Path]:
    """Atomically write `<prefix>.json` and `<prefix>.md` to `out_dir`."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    report = build_leaderboard_report(
        entries,
        suite=suite,
        gates=gates,
        config=config,
        include_episodes=include_episodes,
    )
    md_text = render_leaderboard_markdown(entries, suite=suite, gates=gates)

    json_path = target_dir / f"{prefix}.json"
    md_path = target_dir / f"{prefix}.md"
    _atomic_write_text(json_path, json.dumps(report, indent=2, allow_nan=False) + "\n")
    _atomic_write_text(md_path, md_text)
    return json_path, md_path


__all__ = [
    "SUITE_VERSION_V1",
    "SUPPORTED_SUITE_VERSIONS",
    "TACTICAL_SLICES",
    "SUITE_PRESETS",
    "STANDARD_SUITE_HORIZONS",
    "DEFAULT_SUITE_BASE_SEED",
    "compute_scenario_seed",
    "ScenarioSpec",
    "ScenarioSuite",
    "EligibilityGates",
    "OfflineAnchorSummary",
    "DreamedScoreSummary",
    "LeaderboardEntry",
    "load_offline_anchor",
    "evaluate_eligibility",
    "run_dual_score_benchmark",
    "rank_leaderboard",
    "render_leaderboard_markdown",
    "build_leaderboard_report",
    "write_leaderboard_reports",
]
