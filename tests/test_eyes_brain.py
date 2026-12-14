"""Live glue (eyes + brain, stage 5): a live snapshot plus detections gives the brain the sim's own
schema-7 observation. Built on the Sim thread's round-trip test (`tests/test_sim_interface.py`)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cs2rl_sim_core", reason="build rust/cs2sim_core with `maturin develop --release`")

import cs2rl_sim_core as core  # noqa: E402

from cs2rl.live.protocol import LivePlayerState, LiveServerSnapshot  # noqa: E402
from cs2rl.live.scenarios import resolve_scenarios  # noqa: E402
from cs2rl.sim.assets import resolve_collision_path  # noqa: E402
from cs2rl.sim.env import GF, PF  # noqa: E402

pytestmark = pytest.mark.skipif(not resolve_collision_path().is_file(), reason="Dust2 collision mesh is not on this machine")
if not hasattr(core.SimCore, "observe_detections"):
    pytest.skip("this cs2rl_sim_core build has no observe_detections (schema 7)", allow_module_level=True)

_SPEC = importlib.util.spec_from_file_location("sim_interface", Path(__file__).with_name("test_sim_interface.py"))
assert _SPEC is not None and _SPEC.loader is not None
sim_interface = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(sim_interface)


def _snapshot_from_sim(env, b: int, spotted: np.ndarray) -> LiveServerSnapshot:
    """The live snapshot the plugin would send for sim env `b` (live slot = sim slot)."""
    players = []
    for i in range(env.max_players):
        r = env.players[b, i]
        if r[PF["active"]] <= 0:
            continue
        players.append(
            LivePlayerState(
                slot=i,
                team_num=int(r[PF["team"]]),
                player_alive=bool(r[PF["alive"]] > 0),
                health=float(r[PF["health"]]),
                armor_value=float(r[PF["armor"]]),
                has_helmet=bool(r[PF["helmet"]] > 0),
                pos_x=float(r[PF["pos"]]),
                pos_y=float(r[PF["pos"] + 1]),
                pos_z=float(r[PF["pos"] + 2]),
                vel_x=float(r[PF["vel"]]),
                vel_y=float(r[PF["vel"] + 1]),
                vel_z=float(r[PF["vel"] + 2]),
                pitch=float(r[PF["pitch"]]),
                yaw=float(r[PF["yaw"]]),
                grounded=bool(r[PF["grounded"]] > 0),
                duck_amount=float(r[PF["duck"]]),
                active_weapon_id=int(r[PF["weapon"]]),
                ammo_clip=float(r[PF["clip"]]),
                ammo_reserve=float(r[PF["reserve"]]),
                is_reloading=bool(r[PF["reloading"]] > 0),
                spotted_by_slots=tuple(j for j in range(env.max_players) if (int(spotted[b, i]) >> j) & 1),
                has_bomb=bool(int(env.globals[b, GF["bomb_carrier"]]) == i),
                plant_progress=float(r[PF["bomb_progress"]]) / env.core.get_param("sim", "plant_time")
                if (int(r[PF["team"]]) == 2) else 0.0,
                defuse_progress=float(r[PF["bomb_progress"]]) / env.core.get_param("sim", "defuse_time")
                if (int(r[PF["team"]]) == 3) else 0.0,
            )
        )
    g = env.globals[b]
    state = int(g[GF["bomb_state"]]) if "bomb_state" in GF else 0
    return LiveServerSnapshot(
        map_name="de_dust2", players=tuple(players), bomb_state=state,
        bomb_carrier_slot=int(g[GF["bomb_carrier"]]) if "bomb_carrier" in GF else -1,
        bomb_pos=tuple(float(x) for x in g[GF["bomb_pos"] : GF["bomb_pos"] + 3]) if "bomb_pos" in GF else (0.0, 0.0, 0.0),
        bomb_site={1: "A", 2: "B"}.get(int(g[GF["bomb_site"]]), "") if "bomb_site" in GF else "",
        time_since_plant_sec=float(g[GF["bomb_time"]]) if "bomb_time" in GF else 0.0,
    )  # fmt: skip


def _glue_vs_sim() -> tuple[np.ndarray, np.ndarray]:
    from cs2rl.live.eyes_brain import PerceivedObsBridge

    sim = sim_interface._env(True)
    sim.core.set_param("sim", "radar_dropout", 0.0)
    sim.reset(3)
    _, meta, dets, spotted, _ = sim_interface.live_inputs(sim)
    snaps = [_snapshot_from_sim(sim, b, spotted) for b in range(sim.num_envs)]
    # The brain's sim parameters, as `_env` sets them (nav and aim hints matter for the observation).
    params = {("sim", "obs_nav_hint"): 2.0, ("sim", "obs_aim_hint"): 2.0}
    bridge = PerceivedObsBridge(sim.num_envs, sim.max_players, params=params)
    obs = bridge.observe_perceived(
        snaps,
        ego_slots=[0] * sim.num_envs,
        steps=meta[:, 0].astype(int).tolist(),
        max_steps=meta[:, 1].astype(int).tolist(),
        new_episode=[True] * sim.num_envs,
        detections=dets,
        participants=[[p.slot for p in s.players] for s in snaps],
        scenarios=[sim.scenarios[int(sim.globals[b, GF["scenario"]])] for b in range(sim.num_envs)],
    )
    assert (sim_interface._blocks(sim)[:, :, 3] > 0).any(), "some enemies were in view"
    return obs, sim.obs_all[:, 0]


def test_glue_reproduces_the_sims_own_observation_from_a_live_snapshot() -> None:
    obs, ref = _glue_vs_sim()
    assert obs.shape == ref.shape
    assert np.allclose(obs, ref, atol=2e-3), np.abs(obs - ref).max()


DUEL = resolve_scenarios(["dust2_a_long_duel_ct"])[0]  # its CT ego at live slot 0, T at slot 5


def test_unspotted_enemies_carry_no_position_and_radar_off_hides_spotted_ones() -> None:
    from cs2rl.live.eyes_brain import PerceivedObsBridge

    ego = LivePlayerState(slot=0, team_num=3, player_alive=True, pos_x=1420.0, pos_y=1280.0, pos_z=-4.0, yaw=75.0)
    foe = LivePlayerState(slot=5, team_num=2, player_alive=True, pos_x=1120.0, pos_y=560.0, pos_z=14.0, spotted_by_slots=(0,))
    snap = LiveServerSnapshot(map_name="de_dust2", players=(ego, foe))
    nodet = np.full((1, core.MAX_DETS, 5), np.nan, np.float32)
    outs = {}
    for radar in (True, False):
        bridge = PerceivedObsBridge(1, 2, radar=radar)
        bridge.observe_perceived([snap], [0], [0], [288], [True], nodet, participants=[[0, 5]], scenarios=[DUEL])
        outs[radar] = bridge._players[0, 1].copy()
    assert outs[True][PF["pos"]] == pytest.approx(1120.0)  # the radar shows it
    assert outs[False][PF["pos"] : PF["pos"] + 3].tolist() == [0.0, 0.0, 0.0]  # hidden: no position
    assert outs[False][PF["alive"]] == 1.0 and outs[False][PF["team"]] == 2.0


def test_bomb_row_codes_state_site_and_carrier() -> None:
    from cs2rl.live.eyes_brain import PerceivedObsBridge

    snap = LiveServerSnapshot(bomb_state=3, bomb_pos=(10.0, 20.0, 30.0), bomb_site="B", time_since_plant_sec=7.5, bomb_carrier_slot=-1)
    row = PerceivedObsBridge._bomb_row(snap, {0: 0, 4: 1})
    assert row.tolist() == [3.0, -1.0, 10.0, 20.0, 30.0, 2.0, 7.5, 0.0]
    carried = LiveServerSnapshot(bomb_state=1, bomb_carrier_slot=4, bomb_pos=(1.0, 2.0, 3.0))
    assert PerceivedObsBridge._bomb_row(carried, {0: 0, 4: 1})[:2].tolist() == [1.0, 1.0]


def test_episode_spawn_rows_order_ego_mates_foes_and_find_the_carrier() -> None:
    from cs2rl.live.eyes_brain import episode_spawn_rows
    from cs2rl.live.scenarios import CombatScenario, SpawnPoint

    sc = CombatScenario(
        "t", "skirmish", "de_dust2", "T",
        (SpawnPoint("CT", (1, 0, 0), 0.0, weapon="weapon_m4a1"), SpawnPoint("T", (2, 0, 0), 0.0, weapon="weapon_ak47"),
         SpawnPoint("T", (3, 0, 0), 0.0, weapon="weapon_ak47", has_bomb=True)),
        max_steps=500,
    )  # fmt: skip
    team, max_st, rows, carrier = episode_spawn_rows(sc)
    assert (team, max_st, carrier) == (2, 500, 1)
    assert rows[:, 1].tolist() == [2.0, 3.0, 1.0] and rows[:, 0].tolist() == [2.0, 2.0, 3.0]


def test_a_detection_on_a_teammate_is_dropped_even_with_a_distance_error() -> None:
    from cs2rl.live.eyes_brain import PerceivedObsBridge

    ego = LivePlayerState(slot=0, team_num=3, player_alive=True, pos_x=1420.0, pos_y=1280.0, pos_z=-4.0, yaw=75.0)
    yaw = np.radians(75.0)
    mate = LivePlayerState(slot=1, team_num=3, player_alive=True, pos_x=1420.0 + 300.0 * np.cos(yaw),
                           pos_y=1280.0 + 300.0 * np.sin(yaw), pos_z=-4.0)  # fmt: skip
    foe = LivePlayerState(slot=5, team_num=2, player_alive=True, pos_x=1120.0, pos_y=560.0, pos_z=14.0)
    snap = LiveServerSnapshot(map_name="de_dust2", players=(ego, mate, foe))
    nodet = np.full((1, core.MAX_DETS, 5), np.nan, np.float32)
    on_mate = nodet.copy()
    # the mate's chest, straight ahead and 3.4 deg down, ranged 25% long (beyond the 2D 40 u check)
    on_mate[0, 0] = (0.0, float(np.degrees(np.arctan2(18.0, 300.0))), 375.0, 46.0, 0.9)

    def obs(dets, deg):
        bridge = PerceivedObsBridge(1, 3, radar=False, perc_mate_deg=deg)
        return bridge.observe_perceived([snap], [0], [0], [288], [True], dets, participants=[[0, 1, 5]], scenarios=[DUEL])

    assert np.array_equal(obs(on_mate, 1.5), obs(nodet, 1.5))  # suppressed
    assert not np.array_equal(obs(on_mate, 0.0), obs(nodet, 0.0))  # off: it becomes a perceived enemy


def test_obs_bomb_adds_the_bomb_block_and_sees_a_planted_bomb() -> None:
    from cs2rl.live.eyes_brain import PerceivedObsBridge

    ego = LivePlayerState(slot=0, team_num=3, player_alive=True, pos_x=1420.0, pos_y=1280.0, pos_z=-4.0, yaw=75.0)
    foe = LivePlayerState(slot=5, team_num=2, player_alive=True, pos_x=1120.0, pos_y=560.0, pos_z=14.0)
    nodet = np.full((1, core.MAX_DETS, 5), np.nan, np.float32)
    plain, bomb = PerceivedObsBridge(1, 2), PerceivedObsBridge(1, 2, obs_bomb=True)
    assert bomb.obs_dim == plain.obs_dim + 14
    obs = {}
    for state in (0, 3):
        snap = LiveServerSnapshot(map_name="de_dust2", players=(ego, foe), bomb_state=state, bomb_site="A",
                                  bomb_pos=(1200.0, 2400.0, 90.0), time_since_plant_sec=5.0 if state == 3 else 0.0)  # fmt: skip
        b = PerceivedObsBridge(1, 2, obs_bomb=True)
        obs[state] = b.observe_perceived([snap], [0], [0], [288], [True], nodet, participants=[[0, 5]], scenarios=[DUEL])
    assert obs[0].shape == (1, bomb.obs_dim)
    assert not np.array_equal(obs[0], obs[3])  # the planted bomb shows up in the observation


def test_glue_reproduces_the_sims_bomb_observation_while_planting_and_after() -> None:
    """Glue side of the Sim thread's bomb round trip: a T carrier plants on A; the live snapshot (with the
    plugin's 0-1 plant progress and bomb fields) through PerceivedObsBridge(obs_bomb=True) equals the sim's
    own observation mid-plant and after the plant."""
    from cs2rl.live.eyes_brain import PerceivedObsBridge
    from cs2rl.live.scenarios import CombatScenario, SpawnPoint
    from cs2rl.sim.env import FastSimConfig, FastSimVecEnv

    sc = CombatScenario(
        name="bomb_rt", kind="duel", map_name="de_dust2", ego_team="T", max_steps=2000,
        spawns=(SpawnPoint("T", (1112.0, 2480.0, 97.0), yaw=0.0, weapon="weapon_ak47", has_bomb=True), SpawnPoint("CT", (-1536.0, 2680.0, 1.0), yaw=0.0, weapon="weapon_m4a1")),
    )  # fmt: skip
    params = {("sim", "obs_live_compat"): 1.0, ("sim", "obs_nav_hint"): 2.0, ("sim", "obs_aim_hint"): 2.0, ("sim", "perceive"): 1.0, ("sim", "radar_dropout"): 0.0,
              ("sim", "bomb"): 1.0, ("sim", "obs_bomb"): 1.0, ("sim", "terminate_on_ego_death"): 0.0}  # fmt: skip
    sim = FastSimVecEnv(FastSimConfig(num_envs=1, scenarios=(sc,), obs_mode="legal", seed=0, auto_reset=False, params=params))
    sim.set_controlled_slots([0, 1])
    sim.reset(0)
    brain = {k: v for k, v in params.items() if k[1] not in ("perceive", "obs_live_compat", "obs_bomb")}
    bridge = PerceivedObsBridge(1, sim.max_players, params=brain, obs_bomb=True, radar=True)
    z = np.zeros((1, 2), np.float32)
    buttons = np.zeros((1, 2, 12), np.float32)
    buttons[0, 0, 11] = 1.0  # the carrier holds use
    checked = []
    for t in range(70):
        sim.step({"delta_pitch": z, "delta_yaw": z, "buttons": buttons})
        if t in (20, 65):
            _, meta, dets, spotted, _ = sim_interface.live_inputs(sim)
            snap = _snapshot_from_sim(sim, 0, spotted)
            first = not checked
            obs = bridge.observe_perceived(
                [snap], [0], [int(meta[0, 0])], [int(meta[0, 1])], [first], dets,
                participants=[[p.slot for p in snap.players]], scenarios=[sc],
            )  # fmt: skip
            assert np.allclose(obs[0], sim.obs_all[0, 0], atol=2e-3), (t, np.abs(obs[0] - sim.obs_all[0, 0]).max())
            checked.append(snap.bomb_state)
    assert checked == [1, 3], "compared mid-plant (carried, progress > 0) and after the plant"
