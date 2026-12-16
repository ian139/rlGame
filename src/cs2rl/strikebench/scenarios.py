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
    # 1v1 A Long Duel (cover start): T behind Long Doors vs CT at A Long / Car.
    CombatScenario(
        name="sb_1v1_a_long",
        kind="duel",
        map_name="de_dust2",
        ego_team="T",
        spawns=(
            _t((624.0, -208.0, -1.9), 55.0),      # Outside Long (behind Long Doors cover)
            _ct((1392.0, 1520.0, -6.8), -100.0),  # A Long
        ),
        max_steps=640,  # 40s
    ),
    # 1v1 Mid Duel: T at Catwalk / Mid vs CT at Mid Doors.
    CombatScenario(
        name="sb_1v1_mid",
        kind="duel",
        map_name="de_dust2",
        ego_team="T",
        spawns=(
            _t((-176.0, 1456.0, 0.0), 145.0),     # Catwalk / Top Mid
            _ct((-512.0, 2112.0, -124.0), -60.0), # Mid Doors
        ),
        max_steps=480,  # 30s
    ),
    # 1v1 B Site Duel: T at Upper Tunnels vs CT at B Site.
    CombatScenario(
        name="sb_1v1_b_site",
        kind="duel",
        map_name="de_dust2",
        ego_team="T",
        spawns=(
            _t((-1808.0, 1360.0, 40.1), 85.0),    # Upper Tunnels
            _ct((-1552.0, 2672.0, 5.8), -100.0),  # B Site
        ),
        max_steps=480,  # 30s
    ),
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
    # 3v3 A Retake (cover start): Ts hold A Site with bomb; CTs retake from CT Spawn, Catwalk, and Long Doors.
    CombatScenario(
        name="sb_3v3_a_retake",
        kind="retake",
        map_name="de_dust2",
        ego_team="CT",
        spawns=(
            _ct((368.0, 2096.0, -125.2), 25.0),  # CT Spawn
            _ct((-176.0, 1456.0, 0.0), 30.0),    # Catwalk
            _ct((1136.0, 560.0, 6.7), 80.0),     # Long Doors
            _t((1104.0, 2480.0, 95.5), -135.0),  # A Site (bomb carrier)
            _t((1168.0, 2896.0, 127.9), -110.0), # A Plat
            _t((1008.0, 2608.0, 96.0), -120.0),  # A Site Default Cover
        ),
        max_steps=720,  # 45s
    ),
    # 3v3 B Retake (cover start): Ts hold B Site with bomb; CTs retake from Mid Doors, CT Spawn, and Upper Tunnels.
    CombatScenario(
        name="sb_3v3_b_retake",
        kind="retake",
        map_name="de_dust2",
        ego_team="CT",
        spawns=(
            _ct((-432.0, 1968.0, -126.0), 155.0), # Mid Doors
            _ct((368.0, 2096.0, -125.2), 165.0),  # CT Spawn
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
    # 5v5 Full Competitive Bomb Round from map spawns.
    CombatScenario(
        name="sb_5v5_full_bomb",
        kind="competitive",
        map_name="de_dust2",
        ego_team="T",
        spawns=(
            _t(T_SPAWNS[0], 90.0),
            _t(T_SPAWNS[1], 90.0),
            _t((-760.0, -754.0, 121.0), 90.0),
            _t(T_SPAWNS[2], 90.0),
            _t(T_SPAWNS[3], 90.0),
            _ct(CT_SPAWNS[0], -90.0),
            _ct(CT_SPAWNS[1], -90.0),
            _ct(CT_SPAWNS[2], -90.0),
            _ct(CT_SPAWNS[3], -90.0),
            _ct((368.0, 2096.0, -125.2), -90.0),
        ),
        max_steps=1600,  # 100s
    ),
    # 5v5 A Split Execute (cover start): Ts stage Outside Long + Catwalk + T Spawn; CTs defend A/Mid/B.
    CombatScenario(
        name="sb_5v5_a_execute",
        kind="competitive",
        map_name="de_dust2",
        ego_team="T",
        spawns=(
            _t((624.0, -208.0, -1.9), 55.0),      # Outside Long (IGL / bomb carrier)
            _t((560.0, -120.0, -1.9), 60.0),      # Outside Long support
            _t((-176.0, 1456.0, 0.0), 30.0),      # Catwalk entry
            _t((-240.0, 1360.0, 0.0), 35.0),      # Catwalk support
            _t(T_SPAWNS[2], 90.0),                # T Spawn lurk
            _ct((1104.0, 2480.0, 95.5), -110.0),  # A Site anchor
            _ct((1168.0, 2896.0, 127.9), -115.0), # A Plat
            _ct((368.0, 2096.0, -125.2), 15.0),   # CT Spawn rotator
            _ct((-432.0, 1968.0, -126.0), -80.0), # Mid Doors
            _ct((-1552.0, 2672.0, 5.8), -90.0),   # B Site anchor
        ),
        max_steps=1280,  # 80s
    ),
    # 5v5 B Split Execute (cover start): Ts stage Upper/Lower Tunnels + Mid; CTs defend B/Mid/A.
    CombatScenario(
        name="sb_5v5_b_execute",
        kind="competitive",
        map_name="de_dust2",
        ego_team="T",
        spawns=(
            _t((-1808.0, 1360.0, 40.1), 85.0),    # Upper Tunnels (bomb carrier)
            _t((-1880.0, 1280.0, 40.1), 85.0),    # Upper Tunnels entry
            _t((-944.0, 1360.0, -110.7), 120.0),  # Lower Tunnels
            _t((-176.0, 1456.0, 0.0), 140.0),     # Mid / Catwalk split
            _t(T_SPAWNS[0], 90.0),                # T Spawn flank watch
            _ct((-1552.0, 2672.0, 5.8), -100.0),  # B Site anchor
            _ct((-1968.0, 2928.0, 31.3), -40.0),  # B Back
            _ct((-1264.0, 2288.0, 6.4), -130.0),  # B Window
            _ct((-432.0, 1968.0, -126.0), -85.0), # Mid Doors rotator
            _ct((368.0, 2096.0, -125.2), 160.0),  # CT Spawn rotator
        ),
        max_steps=1280,  # 80s
    ),
    # 5v5 A Retake (cover start): Ts hold A Site with bomb; 5 CTs retake from CT, Mid, Catwalk, Long Doors.
    CombatScenario(
        name="sb_5v5_a_retake",
        kind="retake",
        map_name="de_dust2",
        ego_team="CT",
        spawns=(
            _ct((368.0, 2096.0, -125.2), 25.0),   # CT Spawn 1
            _ct((258.0, 2480.0, -117.0), 15.0),   # CT Spawn 2
            _ct((-432.0, 1968.0, -126.0), 20.0),  # Mid Doors
            _ct((-176.0, 1456.0, 0.0), 30.0),     # Catwalk
            _ct((624.0, -208.0, -1.9), 55.0),     # Outside Long flank
            _t((1104.0, 2480.0, 95.5), -135.0),   # A Site (bomb carrier)
            _t((1168.0, 2896.0, 127.9), -110.0),  # A Plat
            _t((1008.0, 2608.0, 96.0), -120.0),   # A Default Cover
            _t((1392.0, 1520.0, -6.8), -100.0),   # A Long watch
            _t((1240.0, 2560.0, 96.0), -140.0),   # A Site Goose
        ),
        max_steps=960,  # 60s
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
