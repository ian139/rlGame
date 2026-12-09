"""Rotating short-combat scenario bank (duels & retakes) and fixed-seed eval slice for de_dust2."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class SpawnPoint:
    """Single player spawn specification for `CS2RLBridge` scenario teleports."""

    team: str  # "CT" or "T"
    pos: tuple[float, float, float]
    yaw: float
    pitch: float = 0.0
    weapon: str | None = None
    health: int = 100
    has_bomb: bool = False

    def to_payload(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "team": self.team,
            "pos": [float(self.pos[0]), float(self.pos[1]), float(self.pos[2])],
            "pitch": float(self.pitch),
            "yaw": float(self.yaw),
            "health": int(self.health),
        }
        if self.weapon:
            d["weapon"] = self.weapon
        if self.has_bomb:
            d["has_bomb"] = True
        return d


@dataclass(frozen=True)
class CombatScenario:
    """Short combat encounter (duel, skirmish, or retake) for high-density online RL."""

    name: str
    kind: str  # "duel", "skirmish", "retake"
    map_name: str
    ego_team: str  # "CT" or "T"
    spawns: tuple[SpawnPoint, ...]
    max_steps: int = 320  # 20s at 16 Hz game-time
    round_time_min: float = 1.5  # Long enough that CT cannot win by hiding out the timer
    freezetime: int = 0
    round_restart_delay: float = 0.25
    bot_difficulty: int = 1
    slay_unused_bots: bool = True

    def to_reset_kwargs(
        self,
        *,
        host_timescale: float = 1.0,
        bot_difficulty: int | None = None,
    ) -> dict[str, Any]:
        return {
            "map_name": self.map_name,
            "ego_team": self.ego_team,
            "bot_difficulty": self.bot_difficulty if bot_difficulty is None else int(bot_difficulty),
            "freezetime": int(self.freezetime),
            "round_time_min": float(self.round_time_min),
            "round_restart_delay": float(self.round_restart_delay),
            "host_timescale": float(host_timescale),
            "slay_unused_bots": bool(self.slay_unused_bots),
            "scenario_name": self.name,
            "scenario_spawns": [s.to_payload() for s in self.spawns],
        }


# Verified walkable de_dust2 combat duel & retake scenarios (first spawn of ego_team = ego agent).
DUST2_COMBAT_SCENARIOS: tuple[CombatScenario, ...] = (
    CombatScenario(
        name="dust2_a_long_duel_ct",
        kind="duel",
        map_name="de_dust2",
        ego_team="CT",
        max_steps=288,
        spawns=(
            SpawnPoint("CT", (1420.0, 1280.0, -4.0), yaw=-105.0, weapon="weapon_m4a1"),
            SpawnPoint("T", (1120.0, 560.0, 14.0), yaw=68.0, weapon="weapon_ak47"),
        ),
    ),
    CombatScenario(
        name="dust2_a_short_duel_ct",
        kind="duel",
        map_name="de_dust2",
        ego_team="CT",
        max_steps=288,
        spawns=(
            SpawnPoint("CT", (460.0, 2100.0, 102.0), yaw=-110.0, weapon="weapon_m4a1"),
            SpawnPoint("T", (325.0, 1630.0, 22.0), yaw=75.0, weapon="weapon_ak47"),
        ),
    ),
    CombatScenario(
        name="dust2_mid_doors_duel_ct",
        kind="duel",
        map_name="de_dust2",
        ego_team="CT",
        max_steps=288,
        spawns=(
            SpawnPoint("CT", (-430.0, 1980.0, -118.0), yaw=-91.0, weapon="weapon_m4a1"),
            SpawnPoint("T", (-450.0, 950.0, -28.0), yaw=89.0, weapon="weapon_ak47"),
        ),
    ),
    CombatScenario(
        name="dust2_b_tunnels_duel_ct",
        kind="duel",
        map_name="de_dust2",
        ego_team="CT",
        max_steps=288,
        spawns=(
            SpawnPoint("CT", (-1634.0, 2600.0, 12.0), yaw=-105.0, weapon="weapon_m4a1"),
            SpawnPoint("T", (-1896.0, 1375.0, 44.0), yaw=78.0, weapon="weapon_ak47"),
        ),
    ),
    CombatScenario(
        name="dust2_a_retake_3v3_ct",
        kind="retake",
        map_name="de_dust2",
        ego_team="CT",
        max_steps=384,
        spawns=(
            SpawnPoint("CT", (600.0, 2120.0, -86.0), yaw=35.0, weapon="weapon_m4a1"),
            SpawnPoint("CT", (460.0, 2100.0, 102.0), yaw=30.0, weapon="weapon_m4a1"),
            SpawnPoint("CT", (1393.0, 1515.0, 2.0), yaw=105.0, weapon="weapon_m4a1"),
            SpawnPoint("T", (1120.0, 2600.0, 102.0), yaw=-135.0, weapon="weapon_ak47", has_bomb=True),
            SpawnPoint("T", (1180.0, 2900.0, 134.0), yaw=-110.0, weapon="weapon_ak47"),
            SpawnPoint("T", (1323.0, 2152.0, 8.0), yaw=-100.0, weapon="weapon_ak47"),
        ),
    ),
    CombatScenario(
        name="dust2_b_retake_3v3_ct",
        kind="retake",
        map_name="de_dust2",
        ego_team="CT",
        max_steps=384,
        spawns=(
            SpawnPoint("CT", (-950.0, 2380.0, -38.0), yaw=165.0, weapon="weapon_m4a1"),
            SpawnPoint("CT", (-1260.0, 2280.0, 14.0), yaw=150.0, weapon="weapon_m4a1"),
            SpawnPoint("CT", (-1896.0, 1375.0, 44.0), yaw=75.0, weapon="weapon_m4a1"),
            SpawnPoint("T", (-1634.0, 2600.0, 12.0), yaw=-20.0, weapon="weapon_ak47", has_bomb=True),
            SpawnPoint("T", (-1958.0, 2913.0, 40.0), yaw=-35.0, weapon="weapon_ak47"),
            SpawnPoint("T", (-1559.0, 2054.0, 6.0), yaw=25.0, weapon="weapon_ak47"),
        ),
    ),
    CombatScenario(
        name="dust2_a_long_skirmish_2v2_t",
        kind="skirmish",
        map_name="de_dust2",
        ego_team="T",
        max_steps=320,
        spawns=(
            SpawnPoint("T", (1120.0, 560.0, 14.0), yaw=70.0, weapon="weapon_ak47"),
            SpawnPoint("T", (1460.0, 540.0, -80.0), yaw=92.0, weapon="weapon_ak47"),
            SpawnPoint("CT", (1420.0, 1280.0, -4.0), yaw=-105.0, weapon="weapon_m4a1"),
            SpawnPoint("CT", (1323.0, 2152.0, 8.0), yaw=-85.0, weapon="weapon_m4a1"),
        ),
    ),
    CombatScenario(
        name="dust2_mid_cat_skirmish_2v2_t",
        kind="skirmish",
        map_name="de_dust2",
        ego_team="T",
        max_steps=320,
        spawns=(
            SpawnPoint("T", (-360.0, 1320.0, -116.0), yaw=60.0, weapon="weapon_ak47"),
            SpawnPoint("T", (-450.0, 950.0, -28.0), yaw=89.0, weapon="weapon_ak47"),
            SpawnPoint("CT", (-180.0, 1460.0, 8.0), yaw=-140.0, weapon="weapon_m4a1"),
            SpawnPoint("CT", (-430.0, 1980.0, -118.0), yaw=-88.0, weapon="weapon_m4a1"),
        ),
    ),
)

# Ultra-dense direct-sightline 1v1 combat duels (verified walkable de_dust2 coordinates, 50/50 CT & T).
DUST2_DENSE_DUELS: tuple[CombatScenario, ...] = (
    CombatScenario(
        name="dust2_close_a_long_duel_t",
        kind="duel",
        map_name="de_dust2",
        ego_team="T",
        max_steps=160,
        spawns=(
            SpawnPoint("T", (1120.0, 560.0, 14.0), yaw=68.0, weapon="weapon_ak47"),
            SpawnPoint("CT", (1420.0, 1280.0, -4.0), yaw=-105.0, weapon="weapon_m4a1"),
        ),
    ),
    CombatScenario(
        name="dust2_close_a_short_duel_t",
        kind="duel",
        map_name="de_dust2",
        ego_team="T",
        max_steps=160,
        spawns=(
            SpawnPoint("T", (325.0, 1630.0, 22.0), yaw=75.0, weapon="weapon_ak47"),
            SpawnPoint("CT", (460.0, 2100.0, 102.0), yaw=-110.0, weapon="weapon_m4a1"),
        ),
    ),
    CombatScenario(
        name="dust2_close_mid_xbox_duel_ct",
        kind="duel",
        map_name="de_dust2",
        ego_team="CT",
        max_steps=160,
        spawns=(
            SpawnPoint("CT", (-430.0, 1980.0, -118.0), yaw=-84.0, weapon="weapon_m4a1"),
            SpawnPoint("T", (-360.0, 1320.0, -116.0), yaw=96.0, weapon="weapon_ak47"),
        ),
    ),
    CombatScenario(
        name="dust2_close_b_site_duel_t",
        kind="duel",
        map_name="de_dust2",
        ego_team="T",
        max_steps=160,
        spawns=(
            SpawnPoint("T", (-1559.0, 2054.0, 6.0), yaw=98.0, weapon="weapon_ak47"),
            SpawnPoint("CT", (-1634.0, 2600.0, 12.0), yaw=-82.0, weapon="weapon_m4a1"),
        ),
    ),
)

DUST2_LONG_SCENARIOS: tuple[CombatScenario, ...] = (
    CombatScenario(
        name="dust2_long_a_retake_from_spawn_ct",
        kind="retake",
        map_name="de_dust2",
        ego_team="CT",
        max_steps=900,
        round_time_min=1.25,
        spawns=(
            SpawnPoint("CT", (600.0, 2120.0, -86.0), yaw=35.0, weapon="weapon_m4a1"),
            SpawnPoint("CT", (-430.0, 1980.0, -118.0), yaw=15.0, weapon="weapon_m4a1"),
            SpawnPoint("CT", (1393.0, 1515.0, 2.0), yaw=105.0, weapon="weapon_m4a1"),
            SpawnPoint("T", (1120.0, 2600.0, 102.0), yaw=-135.0, weapon="weapon_ak47", has_bomb=True),
            SpawnPoint("T", (1180.0, 2900.0, 134.0), yaw=-110.0, weapon="weapon_ak47"),
            SpawnPoint("T", (460.0, 2100.0, 102.0), yaw=-20.0, weapon="weapon_ak47"),
        ),
    ),
    CombatScenario(
        name="dust2_long_b_retake_from_spawn_ct",
        kind="retake",
        map_name="de_dust2",
        ego_team="CT",
        max_steps=900,
        round_time_min=1.25,
        spawns=(
            SpawnPoint("CT", (-430.0, 1980.0, -118.0), yaw=165.0, weapon="weapon_m4a1"),
            SpawnPoint("CT", (-950.0, 2380.0, -38.0), yaw=165.0, weapon="weapon_m4a1"),
            SpawnPoint("CT", (-1896.0, 1375.0, 44.0), yaw=75.0, weapon="weapon_m4a1"),
            SpawnPoint("T", (-1634.0, 2600.0, 12.0), yaw=-20.0, weapon="weapon_ak47", has_bomb=True),
            SpawnPoint("T", (-1958.0, 2913.0, 40.0), yaw=-35.0, weapon="weapon_ak47"),
            SpawnPoint("T", (-1559.0, 2054.0, 6.0), yaw=25.0, weapon="weapon_ak47"),
        ),
    ),
    CombatScenario(
        name="dust2_long_mid_control_t",
        kind="skirmish",
        map_name="de_dust2",
        ego_team="T",
        max_steps=900,
        round_time_min=1.25,
        spawns=(
            SpawnPoint("T", (-450.0, 950.0, -28.0), yaw=89.0, weapon="weapon_ak47"),
            SpawnPoint("T", (-360.0, 1320.0, -116.0), yaw=65.0, weapon="weapon_ak47"),
            SpawnPoint("T", (325.0, 1630.0, 22.0), yaw=75.0, weapon="weapon_ak47"),
            SpawnPoint("CT", (-430.0, 1980.0, -118.0), yaw=-88.0, weapon="weapon_m4a1"),
            SpawnPoint("CT", (-950.0, 2380.0, -38.0), yaw=-30.0, weapon="weapon_m4a1"),
            SpawnPoint("CT", (460.0, 2100.0, 102.0), yaw=-110.0, weapon="weapon_m4a1"),
        ),
    ),
    CombatScenario(
        name="dust2_long_mid_control_ct",
        kind="skirmish",
        map_name="de_dust2",
        ego_team="CT",
        max_steps=900,
        round_time_min=1.25,
        spawns=(
            SpawnPoint("CT", (-430.0, 1980.0, -118.0), yaw=-88.0, weapon="weapon_m4a1"),
            SpawnPoint("CT", (-950.0, 2380.0, -38.0), yaw=-30.0, weapon="weapon_m4a1"),
            SpawnPoint("CT", (460.0, 2100.0, 102.0), yaw=-110.0, weapon="weapon_m4a1"),
            SpawnPoint("T", (-450.0, 950.0, -28.0), yaw=89.0, weapon="weapon_ak47"),
            SpawnPoint("T", (-360.0, 1320.0, -116.0), yaw=65.0, weapon="weapon_ak47"),
            SpawnPoint("T", (325.0, 1630.0, 22.0), yaw=75.0, weapon="weapon_ak47"),
        ),
    ),
    CombatScenario(
        name="dust2_long_a_site_hold_ct",
        kind="retake",
        map_name="de_dust2",
        ego_team="CT",
        max_steps=900,
        round_time_min=1.25,
        spawns=(
            SpawnPoint("CT", (1120.0, 2600.0, 102.0), yaw=-135.0, weapon="weapon_m4a1"),
            SpawnPoint("CT", (1180.0, 2900.0, 134.0), yaw=-110.0, weapon="weapon_m4a1"),
            SpawnPoint("CT", (460.0, 2100.0, 102.0), yaw=-110.0, weapon="weapon_m4a1"),
            SpawnPoint("T", (1120.0, 560.0, 14.0), yaw=70.0, weapon="weapon_ak47", has_bomb=True),
            SpawnPoint("T", (1460.0, 540.0, -80.0), yaw=92.0, weapon="weapon_ak47"),
            SpawnPoint("T", (-450.0, 950.0, -28.0), yaw=75.0, weapon="weapon_ak47"),
        ),
    ),
    CombatScenario(
        name="dust2_long_b_site_hold_ct",
        kind="retake",
        map_name="de_dust2",
        ego_team="CT",
        max_steps=900,
        round_time_min=1.25,
        spawns=(
            SpawnPoint("CT", (-1634.0, 2600.0, 12.0), yaw=-105.0, weapon="weapon_m4a1"),
            SpawnPoint("CT", (-1958.0, 2913.0, 40.0), yaw=-45.0, weapon="weapon_m4a1"),
            SpawnPoint("CT", (-950.0, 2380.0, -38.0), yaw=165.0, weapon="weapon_m4a1"),
            SpawnPoint("T", (-1896.0, 1375.0, 44.0), yaw=78.0, weapon="weapon_ak47", has_bomb=True),
            SpawnPoint("T", (-450.0, 950.0, -28.0), yaw=110.0, weapon="weapon_ak47"),
            SpawnPoint("T", (-360.0, 1320.0, -116.0), yaw=120.0, weapon="weapon_ak47"),
        ),
    ),
)

# Eval Set v2 replacements for the four dead/one-sided v1 scenarios (verified walkable on Dust2 mesh).
# Old v1 numbers and v2 numbers must never be compared directly.
DUST2_EVAL_V2_REPLACEMENTS: tuple[CombatScenario, ...] = (
    CombatScenario(
        name="dust2_a_long_duel_ct_v2",
        kind="duel",
        map_name="de_dust2",
        ego_team="CT",
        max_steps=288,
        spawns=(
            SpawnPoint("CT", (1393.0, 1515.0, 2.0), yaw=-106.0, weapon="weapon_m4a1"),
            SpawnPoint("T", (1220.0, 920.0, 2.0), yaw=74.0, weapon="weapon_ak47"),
        ),
    ),
    CombatScenario(
        name="dust2_b_tunnels_duel_ct_v2",
        kind="duel",
        map_name="de_dust2",
        ego_team="CT",
        max_steps=288,
        spawns=(
            SpawnPoint("CT", (-1634.0, 2400.0, 12.0), yaw=-110.0, weapon="weapon_m4a1"),
            SpawnPoint("T", (-1820.0, 1880.0, 6.0), yaw=70.0, weapon="weapon_ak47"),
        ),
    ),
    CombatScenario(
        name="dust2_mid_xbox_duel_ct_v2",
        kind="duel",
        map_name="de_dust2",
        ego_team="CT",
        max_steps=288,
        spawns=(
            SpawnPoint("CT", (-430.0, 1980.0, -118.0), yaw=-84.0, weapon="weapon_m4a1"),
            SpawnPoint("T", (-360.0, 1320.0, -116.0), yaw=96.0, weapon="weapon_ak47"),
        ),
    ),
    CombatScenario(
        name="dust2_b_retake_3v3_ct_v2",
        kind="retake",
        map_name="de_dust2",
        ego_team="CT",
        max_steps=384,
        spawns=(
            SpawnPoint("CT", (-1260.0, 2280.0, 14.0), yaw=150.0, weapon="weapon_m4a1"),
            SpawnPoint("CT", (-950.0, 2380.0, -38.0), yaw=165.0, weapon="weapon_m4a1"),
            SpawnPoint("CT", (-1896.0, 1375.0, 44.0), yaw=75.0, weapon="weapon_m4a1"),
            SpawnPoint("T", (-1634.0, 2600.0, 12.0), yaw=-30.0, weapon="weapon_ak47", has_bomb=True),
            SpawnPoint("T", (-1958.0, 2913.0, 40.0), yaw=-35.0, weapon="weapon_ak47"),
            SpawnPoint("T", (-1720.0, 1980.0, 6.0), yaw=40.0, weapon="weapon_ak47"),
        ),
    ),
    CombatScenario(
        name="dust2_b_retake_3v3_ct_v2_1",
        kind="retake",
        map_name="de_dust2",
        ego_team="CT",
        max_steps=384,
        spawns=(
            SpawnPoint("CT", (-1720.0, 1980.0, 6.0), yaw=82.0, weapon="weapon_m4a1"),
            SpawnPoint("CT", (-1260.0, 2280.0, 14.0), yaw=150.0, weapon="weapon_m4a1"),
            SpawnPoint("CT", (-950.0, 2380.0, -38.0), yaw=165.0, weapon="weapon_m4a1"),
            SpawnPoint("T", (-1634.0, 2600.0, 12.0), yaw=-98.0, weapon="weapon_ak47", has_bomb=True),
            SpawnPoint("T", (-1958.0, 2913.0, 40.0), yaw=-60.0, weapon="weapon_ak47"),
            SpawnPoint("T", (-1460.0, 2760.0, 12.0), yaw=-125.0, weapon="weapon_ak47"),
        ),
    ),
)

DUST2_TRAIN_SCENARIOS: tuple[CombatScenario, ...] = (
    DUST2_COMBAT_SCENARIOS + DUST2_DENSE_DUELS + DUST2_LONG_SCENARIOS
)

SCENARIO_BY_NAME: dict[str, CombatScenario] = {
    s.name: s for s in (*DUST2_TRAIN_SCENARIOS, *DUST2_EVAL_V2_REPLACEMENTS)
}

# Fixed-seed fast evaluation slice (v1) covering duels, skirmishes, and retakes on both CT and T.
FAST_EVAL_SCENARIO_NAMES: tuple[str, ...] = (
    "dust2_a_long_duel_ct",
    "dust2_a_short_duel_ct",
    "dust2_mid_doors_duel_ct",
    "dust2_b_tunnels_duel_ct",
    "dust2_a_retake_3v3_ct",
    "dust2_b_retake_3v3_ct",
    "dust2_a_long_skirmish_2v2_t",
    "dust2_mid_cat_skirmish_2v2_t",
)

# Eval Set v2: keeps the 4 balanced v1 scenarios and replaces the 4 dead/one-sided scenarios.
EVAL_SET_V2_SCENARIO_NAMES: tuple[str, ...] = (
    "dust2_a_long_duel_ct_v2",
    "dust2_a_short_duel_ct",
    "dust2_mid_xbox_duel_ct_v2",
    "dust2_b_tunnels_duel_ct_v2",
    "dust2_a_retake_3v3_ct",
    "dust2_b_retake_3v3_ct_v2",
    "dust2_a_long_skirmish_2v2_t",
    "dust2_mid_cat_skirmish_2v2_t",
)

# Eval Set v2.1: replaces dead dust2_b_retake_3v3_ct_v2 (0-2.3 dmg even for teacher) with v2.1.
EVAL_SET_V2_1_SCENARIO_NAMES: tuple[str, ...] = (
    "dust2_a_long_duel_ct_v2",
    "dust2_a_short_duel_ct",
    "dust2_mid_xbox_duel_ct_v2",
    "dust2_b_tunnels_duel_ct_v2",
    "dust2_a_retake_3v3_ct",
    "dust2_b_retake_3v3_ct_v2_1",
    "dust2_a_long_skirmish_2v2_t",
    "dust2_mid_cat_skirmish_2v2_t",
)

# Fixed-seed full-round (30-60s, max_steps=900) evaluation slice covering retakes, mid control, and site holds.
LONG_EVAL_SCENARIO_NAMES: tuple[str, ...] = tuple(s.name for s in DUST2_LONG_SCENARIOS)


class ScenarioBank:
    """Rotating or seeded sampler over a bank of combat scenarios."""

    def __init__(
        self,
        scenarios: tuple[CombatScenario, ...] | list[CombatScenario] = DUST2_COMBAT_SCENARIOS,
        *,
        mode: str = "round_robin",
        seed: int = 42,
    ) -> None:
        if not scenarios:
            raise ValueError("ScenarioBank requires at least one scenario")
        self.scenarios: tuple[CombatScenario, ...] = tuple(scenarios)
        self.mode = str(mode).strip().lower()
        self._rng = np.random.default_rng(int(seed))
        self._cursor = 0

    def next(self) -> CombatScenario:
        if self.mode == "random":
            idx = int(self._rng.integers(0, len(self.scenarios)))
            return self.scenarios[idx]
        sc = self.scenarios[self._cursor % len(self.scenarios)]
        self._cursor += 1
        return sc

    def __len__(self) -> int:
        return len(self.scenarios)


def resolve_scenarios(names: list[str] | tuple[str, ...] | None = None) -> tuple[CombatScenario, ...]:
    """Resolve scenario names (or return full default bank when None)."""
    if not names:
        return DUST2_COMBAT_SCENARIOS
    out = []
    for n in names:
        if n not in SCENARIO_BY_NAME:
            valid = ", ".join(sorted(SCENARIO_BY_NAME))
            raise KeyError(f"Unknown scenario {n!r}; available: {valid}")
        out.append(SCENARIO_BY_NAME[n])
    return tuple(out)
