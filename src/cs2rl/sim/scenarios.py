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
    # (An A retake from CT spawn was dropped: the scripted bots never reach each other there,
    # so every round ran to the time limit.)
    CombatScenario(
        "sim_b_retake_from_spawn_2v2_ct", "skirmish", "de_dust2", "CT",
        (_ct(CT_SPAWNS[0], 180.0), _ct(CT_SPAWNS[1], 180.0), _t((-1634.0, 2600.0, 12.0), -20.0), _t((-1958.0, 2913.0, 40.0), -35.0)), max_steps=720,
    ),
)  # fmt: skip


# The live eval set v2 (`EVAL_SET_V2_SCENARIO_NAMES` on main), copied here because this
# branch's `cs2rl.live.scenarios` predates it. Same names and spawns. The two retakes are
# played as elimination only: the simulator has no bomb.
def _duel(name: str, ct: tuple[float, float, float], ct_yaw: float, t: tuple[float, float, float], t_yaw: float) -> CombatScenario:
    return CombatScenario(name, "duel", "de_dust2", "CT", (_ct(ct, ct_yaw), _t(t, t_yaw)), max_steps=288)


EVAL_V2_SCENARIOS: tuple[CombatScenario, ...] = (
    _duel("dust2_a_long_duel_ct_v2", (1393.0, 1515.0, 2.0), -106.0, (1220.0, 920.0, 2.0), 74.0),
    _duel("dust2_a_short_duel_ct", (460.0, 2100.0, 102.0), -110.0, (325.0, 1630.0, 22.0), 75.0),
    _duel("dust2_mid_xbox_duel_ct_v2", (-430.0, 1980.0, -118.0), -84.0, (-360.0, 1320.0, -116.0), 96.0),
    _duel("dust2_b_tunnels_duel_ct_v2", (-1634.0, 2400.0, 12.0), -110.0, (-1820.0, 1880.0, 6.0), 70.0),
    CombatScenario(
        "dust2_a_retake_3v3_ct", "retake", "de_dust2", "CT",
        (_ct((600.0, 2120.0, -86.0), 35.0), _ct((460.0, 2100.0, 102.0), 30.0), _ct((1393.0, 1515.0, 2.0), 105.0),
         _t((1120.0, 2600.0, 102.0), -135.0), _t((1180.0, 2900.0, 134.0), -110.0), _t((1323.0, 2152.0, 8.0), -100.0)),
        max_steps=384,
    ),
    CombatScenario(
        "dust2_b_retake_3v3_ct_v2", "retake", "de_dust2", "CT",
        (_ct((-1260.0, 2280.0, 14.0), 150.0), _ct((-950.0, 2380.0, -38.0), 165.0), _ct((-1896.0, 1375.0, 44.0), 75.0),
         _t((-1634.0, 2600.0, 12.0), -30.0), _t((-1958.0, 2913.0, 40.0), -35.0), _t((-1720.0, 1980.0, 6.0), 40.0)),
        max_steps=384,
    ),
    CombatScenario(
        "dust2_a_long_skirmish_2v2_t", "skirmish", "de_dust2", "T",
        (_t((1120.0, 560.0, 14.0), 70.0), _t((1460.0, 540.0, -80.0), 92.0), _ct((1420.0, 1280.0, -4.0), -105.0), _ct((1323.0, 2152.0, 8.0), -85.0)),
        max_steps=320,
    ),
    CombatScenario(
        "dust2_mid_cat_skirmish_2v2_t", "skirmish", "de_dust2", "T",
        (_t((-360.0, 1320.0, -116.0), 60.0), _t((-450.0, 950.0, -28.0), 89.0), _ct((-180.0, 1460.0, 8.0), -140.0), _ct((-430.0, 1980.0, -118.0), -88.0)),
        max_steps=320,
    ),
)  # fmt: skip


def _search(name: str, ego: tuple[float, float, float], enemy: tuple[float, float, float]) -> CombatScenario:
    """A 1v1 where the ego (T) must go and find an enemy (CT) that starts out of its sight."""
    import math

    yaw = math.degrees(math.atan2(enemy[1] - ego[1], enemy[0] - ego[0]))
    return CombatScenario(name, "duel", "de_dust2", "T", (_t(ego, yaw), _ct(enemy, yaw + 180.0)), max_steps=960)


# Search scenarios: the enemy holds where it spawns and the ego has to find it. The two sets
# share no position with each other or with the movement check
# (`scripts/eval_human_prior_movement.py`): training uses SEARCH_TRAIN, SEARCH_HELDOUT is
# only ever evaluated.
SEARCH_TRAIN_SCENARIOS: tuple[CombatScenario, ...] = (
    _search("search_t_spawn_to_a_site", (-1181.0, -754.0, 124.0), (1120.0, 2600.0, 102.0)),
    _search("search_t_spawn_to_b_back", (-332.0, -754.0, 83.0), (-1958.0, 2913.0, 40.0)),
    _search("search_ct_spawn_to_long", (258.0, 2480.0, -117.0), (1460.0, 540.0, -80.0)),
    _search("search_ct_spawn_to_cat", (455.0, 2099.0, -122.0), (-180.0, 1460.0, 8.0)),
    _search("search_a_ramp_to_b_window", (1323.0, 2152.0, 8.0), (-1260.0, 2280.0, 14.0)),
    _search("search_b_doors_to_a_long", (-950.0, 2380.0, -38.0), (1393.0, 1515.0, 2.0)),
    _search("search_ct_mid_to_b_tunnels", (600.0, 2120.0, -86.0), (-1820.0, 1880.0, 6.0)),
    _search("search_long_doors_to_b_site", (1120.0, 560.0, 14.0), (-1634.0, 2400.0, 12.0)),
)
SEARCH_HELDOUT_SCENARIOS: tuple[CombatScenario, ...] = (
    _search("heldout_upper_b_to_a_plat", (-1720.0, 1980.0, 6.0), (1180.0, 2900.0, 134.0)),
    _search("heldout_long_corner_to_upper_b", (1420.0, 1280.0, -4.0), (-1720.0, 1980.0, 6.0)),
    _search("heldout_short_to_long_pit", (460.0, 2100.0, 102.0), (1220.0, 920.0, 2.0)),
    _search("heldout_short_stairs_to_a_plat", (325.0, 1630.0, 22.0), (1180.0, 2900.0, 134.0)),
    _search("heldout_long_pit_to_upper_b", (1220.0, 920.0, 2.0), (-1720.0, 1980.0, 6.0)),
    _search("heldout_a_plat_to_short_stairs", (1180.0, 2900.0, 134.0), (325.0, 1630.0, 22.0)),
)
