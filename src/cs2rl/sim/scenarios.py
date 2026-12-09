"""Full-round scenarios for the fast simulator (30-60 s, elimination only: no bomb yet).

These use the live `CombatScenario`/`SpawnPoint` types so they can be sent to the live
bridge unchanged, but they live here because they have only been run in the simulator.
Spawn coordinates are live-verified standing spots: map spawn positions seen in fleet
snapshots and the positions used by the live scenario bank.
"""

from __future__ import annotations

from cs2rl.live.scenarios import CombatScenario, SpawnPoint

AK, M4 = "weapon_ak47", "weapon_m4a1"
# Map spawn positions observed in live snapshots (feet origins).
T_SPAWNS = ((-1181.0, -754.0, 124.0), (-980.0, -754.0, 124.0), (-533.0, -754.0, 118.0), (-332.0, -754.0, 83.0))
CT_SPAWNS = ((258.0, 2480.0, -117.0), (154.0, 2308.0, -115.0), (421.0, 2288.0, -115.0), (455.0, 2099.0, -122.0))


def _t(pos: tuple[float, float, float], yaw: float) -> SpawnPoint:
    return SpawnPoint("T", pos, yaw=yaw, weapon=AK)


def _ct(pos: tuple[float, float, float], yaw: float) -> SpawnPoint:
    return SpawnPoint("CT", pos, yaw=yaw, weapon=M4)


FULL_ROUND_SCENARIOS: tuple[CombatScenario, ...] = (
    # Both sides start at their map spawns and have to find each other.
    CombatScenario("sim_full_1v1_spawns_t", "duel", "de_dust2", "T", (_t(T_SPAWNS[2], 90.0), _ct(CT_SPAWNS[2], -90.0)), max_steps=960),
    CombatScenario("sim_full_1v1_spawns_ct", "duel", "de_dust2", "CT", (_ct(CT_SPAWNS[1], -90.0), _t(T_SPAWNS[1], 90.0)), max_steps=960),
    CombatScenario(
        "sim_full_2v2_spawns_t", "skirmish", "de_dust2", "T",
        (_t(T_SPAWNS[2], 90.0), _t(T_SPAWNS[3], 90.0), _ct(CT_SPAWNS[0], -90.0), _ct(CT_SPAWNS[3], -90.0)), max_steps=960,
    ),
    # Mid control: T side comes up from T spawn, CT side holds mid doors and catwalk.
    CombatScenario(
        "sim_mid_control_2v2_t", "skirmish", "de_dust2", "T",
        (_t(T_SPAWNS[2], 90.0), _t(T_SPAWNS[3], 90.0), _ct((-430.0, 1980.0, -118.0), -88.0), _ct((-180.0, 1460.0, 8.0), -140.0)), max_steps=720,
    ),
    # Site holds: the ego defends a site against attackers arriving from their usual lanes.
    CombatScenario(
        "sim_a_site_hold_2v2_ct", "skirmish", "de_dust2", "CT",
        (_ct((1120.0, 2600.0, 102.0), -135.0), _ct((1323.0, 2152.0, 8.0), -100.0), _t((1120.0, 560.0, 14.0), 70.0), _t((1460.0, 540.0, -80.0), 92.0)), max_steps=720,
    ),
    CombatScenario(
        "sim_b_site_hold_2v2_ct", "skirmish", "de_dust2", "CT",
        (_ct((-1634.0, 2600.0, 12.0), -20.0), _ct((-1958.0, 2913.0, 40.0), -35.0), _t((-1896.0, 1375.0, 44.0), 78.0), _t(T_SPAWNS[0], 90.0)), max_steps=720,
    ),
    # Retakes from spawn: defenders already on site, the ego arrives from CT spawn.
    CombatScenario(
        "sim_a_retake_from_spawn_2v2_ct", "skirmish", "de_dust2", "CT",
        (_ct(CT_SPAWNS[2], 90.0), _ct(CT_SPAWNS[3], 90.0), _t((1120.0, 2600.0, 102.0), -135.0), _t((1180.0, 2900.0, 134.0), -110.0)), max_steps=720,
    ),
    CombatScenario(
        "sim_b_retake_from_spawn_2v2_ct", "skirmish", "de_dust2", "CT",
        (_ct(CT_SPAWNS[0], 180.0), _ct(CT_SPAWNS[1], 180.0), _t((-1634.0, 2600.0, 12.0), -20.0), _t((-1958.0, 2913.0, 40.0), -35.0)), max_steps=720,
    ),
)  # fmt: skip
