"""Multi-player Dust II tactical scenario suite for StrikeBench v1.

Includes 2v2 and 3v3 executes, retakes, and full bomb rounds. All spawn points are
navmesh-verified standing positions on de_dust2, and every scenario runs with bomb rules
enabled (`("sim", "bomb"): 1.0`, `("sim", "obs_bomb"): 1.0`).
"""

from __future__ import annotations

from cs2rl.live.scenarios import CombatScenario, SpawnPoint
from cs2rl.sim.scenarios import AK, CT_SPAWNS, M4, T_SPAWNS


def _t(pos: tuple[float, float, float], yaw: float) -> SpawnPoint:
    return SpawnPoint("T", pos, yaw=yaw, weapon=AK)


def _ct(pos: tuple[float, float, float], yaw: float) -> SpawnPoint:
    return SpawnPoint("CT", pos, yaw=yaw, weapon=M4)


STRIKEBENCH_SCENARIOS: tuple[CombatScenario, ...] = (
    # 2v2 A Execute: Ts attack A from Long Doors + Catwalk; CTs defend A Site + CT Spawn.
    CombatScenario(
        name="sb_2v2_a_execute",
        kind="skirmish",
        map_name="de_dust2",
        ego_team="T",
        spawns=(
            _t((1136.0, 560.0, 6.7), 80.0),      # Long Doors (bomb carrier)
            _t((-176.0, 1456.0, 0.0), 30.0),     # Catwalk
            _ct((1104.0, 2480.0, 95.5), -110.0), # A Site
            _ct((368.0, 2096.0, -125.2), 15.0),  # CT Spawn
        ),
        max_steps=960,  # 60s
    ),
    # 2v2 B Execute: Ts attack B from Upper + Lower Tunnels; CTs defend B Site + B Window.
    CombatScenario(
        name="sb_2v2_b_execute",
        kind="skirmish",
        map_name="de_dust2",
        ego_team="T",
        spawns=(
            _t((-1808.0, 1360.0, 40.1), 85.0),   # Upper Tunnels (bomb carrier)
            _t((-944.0, 1360.0, -110.7), 120.0), # Lower Tunnels
            _ct((-1552.0, 2672.0, 5.8), -100.0), # B Site
            _ct((-1264.0, 2288.0, 6.4), -130.0), # B Window
        ),
        max_steps=960,  # 60s
    ),
    # 2v2 Full Bomb Round from map spawns.
    CombatScenario(
        name="sb_2v2_full_bomb",
        kind="skirmish",
        map_name="de_dust2",
        ego_team="T",
        spawns=(
            _t(T_SPAWNS[1], 90.0),
            _t(T_SPAWNS[2], 90.0),
            _ct(CT_SPAWNS[0], -90.0),
            _ct(CT_SPAWNS[2], -90.0),
        ),
        max_steps=1280,  # 80s
    ),
    # 3v3 A Retake: Ts hold A Site with bomb; CTs retake from CT Spawn, A Short, and A Long.
    CombatScenario(
        name="sb_3v3_a_retake",
        kind="retake",
        map_name="de_dust2",
        ego_team="CT",
        spawns=(
            _ct((368.0, 2096.0, -125.2), 25.0),  # CT Spawn
            _ct((464.0, 2096.0, 96.0), 30.0),    # A Short
            _ct((1392.0, 1520.0, -6.8), 100.0),  # A Long
            _t((1104.0, 2480.0, 95.5), -135.0),  # A Site (bomb carrier)
            _t((1168.0, 2896.0, 127.9), -110.0), # A Plat
            _t((1328.0, 2160.0, 0.5), -100.0),   # A Ramp
        ),
        max_steps=720,  # 45s
    ),
    # 3v3 B Retake: Ts hold B Site with bomb; CTs retake from B Doors, B Window, and Upper Tunnels.
    CombatScenario(
        name="sb_3v3_b_retake",
        kind="retake",
        map_name="de_dust2",
        ego_team="CT",
        spawns=(
            _ct((-1040.0, 2384.0, -11.5), 160.0), # B Doors
            _ct((-1264.0, 2288.0, 6.4), 145.0),   # B Window
            _ct((-1808.0, 1360.0, 40.1), 80.0),   # Upper Tunnels
            _t((-1552.0, 2672.0, 5.8), -30.0),    # B Site (bomb carrier)
            _t((-1968.0, 2928.0, 31.3), -35.0),   # B Back
            _t((-1712.0, 1968.0, -4.5), 40.0),    # B Tunnels Exit
        ),
        max_steps=720,  # 45s
    ),
    # 3v3 Full Bomb Round from map spawns.
    CombatScenario(
        name="sb_3v3_full_bomb",
        kind="skirmish",
        map_name="de_dust2",
        ego_team="T",
        spawns=(
            _t(T_SPAWNS[0], 90.0),
            _t(T_SPAWNS[2], 90.0),
            _t(T_SPAWNS[3], 90.0),
            _ct(CT_SPAWNS[0], -90.0),
            _ct(CT_SPAWNS[1], -90.0),
            _ct(CT_SPAWNS[3], -90.0),
        ),
        max_steps=1440,  # 90s
    ),
)

SCENARIO_BY_NAME: dict[str, CombatScenario] = {sc.name: sc for sc in STRIKEBENCH_SCENARIOS}
SCENARIO_NAMES: tuple[str, ...] = tuple(sc.name for sc in STRIKEBENCH_SCENARIOS)


def resolve_strikebench_scenarios(names: list[str] | tuple[str, ...] | None = None) -> tuple[CombatScenario, ...]:
    if not names:
        return STRIKEBENCH_SCENARIOS
    out: list[CombatScenario] = []
    for n in names:
        if n not in SCENARIO_BY_NAME:
            raise ValueError(f"Unknown StrikeBench scenario {n!r}. Valid: {', '.join(SCENARIO_NAMES)}")
        out.append(SCENARIO_BY_NAME[n])
    return tuple(out)


def with_ego_team(sc: CombatScenario, ego_team: str) -> CombatScenario:
    """Return a copy of `sc` with `ego_team` set to `'T'` or `'CT'` (for side-swap evaluation)."""
    if ego_team not in ("T", "CT"):
        raise ValueError(f"ego_team must be 'T' or 'CT', got {ego_team!r}")
    return CombatScenario(
        name=sc.name,
        kind=sc.kind,
        map_name=sc.map_name,
        ego_team=ego_team,
        spawns=sc.spawns,
        max_steps=sc.max_steps,
    )
