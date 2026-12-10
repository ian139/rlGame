"""Scripted sim teacher, version 2: how the view moves, when it fires, and that it still walks and wins."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("cs2rl_sim_core", reason="build rust/cs2sim_core with `maturin develop --release`")

from cs2rl.models.action_space import ActionSpace  # noqa: E402
from cs2rl.sim.assets import BLOCK_VISION, resolve_collision_path  # noqa: E402
from cs2rl.sim.env import GF, PF, FastSimConfig, FastSimVecEnv  # noqa: E402
from cs2rl.sim.scenarios import FULL_ROUND_SCENARIOS  # noqa: E402
from cs2rl.sim.scripted_teacher import ScriptedTeacherConfig, enemies_in_view, scripted_action  # noqa: E402

pytestmark = pytest.mark.skipif(
    not resolve_collision_path().is_file(), reason="Dust2 collision mesh is not on this machine"
)

V2 = ScriptedTeacherConfig(aim_height=61.0, version=2)
INNER = ScriptedTeacherConfig(version=2, fov_half_yaw=V2.fov_half_yaw - 3.0, fov_half_pitch=V2.fov_half_pitch - 3.0)


def _speed(me: np.ndarray) -> np.ndarray:
    return np.hypot(me[:, PF["vel"]], me[:, PF["vel"] + 1])


def test_version2_turns_are_action_bins_and_fire_waits_for_a_still_aimed_view() -> None:
    n = 32
    names = ("dust2_a_long_skirmish_2v2_t", "dust2_mid_xbox_duel_ct_v2", "dust2_b_retake_3v3_ct_v2")
    env = FastSimVecEnv(FastSimConfig(num_envs=n, scenario_names=names, obs_mode="legal", seed=5, retakes_as_elimination=True))
    env.reset(5)
    space = ActionSpace()
    fired = flicks = strafed = 0
    for _ in range(300):
        me = env.players[:, 0].copy()
        act = scripted_action(env, V2)
        # Every turn is exactly an action-space bin, so the label and the executed turn are the same.
        np.testing.assert_array_equal(space.dequantize_yaw(space.quantize_yaw(act["delta_yaw"])), act["delta_yaw"])
        np.testing.assert_array_equal(space.dequantize_pitch(space.quantize_pitch(act["delta_pitch"])), act["delta_pitch"])
        fire = act["buttons"][:, 7] > 0
        seen = enemies_in_view(env.players, me[:, PF["los_mask"]]).any(axis=1)
        assert not (fire & ~seen).any(), "fired with no enemy in view"
        assert (_speed(me)[fire] <= V2.fire_max_speed).all(), "fired while moving"
        assert (np.hypot(act["delta_yaw"], act["delta_pitch"])[fire] <= V2.fire_max_turn_deg + 1e-3).all(), "fired on a flick"
        # Well inside the view (the rule tests the aim point, this the chest, so leave a margin).
        inner = enemies_in_view(env.players, me[:, PF["los_mask"]], INNER).any(axis=1)
        assert not (inner & act["buttons"][:, :4].any(axis=1)).any(), "walked with an enemy in view"
        fired += int(fire.sum())
        flicks += int((np.abs(act["delta_yaw"]) > 20.0).sum())
        strafed += int(act["buttons"][:, 2:4].any(axis=1).sum())
        env.step(act)
    assert fired > 200 and flicks > 20 and strafed > 20, (fired, flicks, strafed)


def test_version2_keeps_its_view_still_on_a_long_walk_and_still_gets_there() -> None:
    """Version 1 turns on about 87% of walking steps; a person on under half, mostly by under a degree."""
    n = 16
    scenario = next(s for s in FULL_ROUND_SCENARIOS if s.name == "sim_full_1v1_spawns_t")
    params = {("bot", "reaction_time"): 1e9, ("bot", "move_mode"): 0}  # the enemy waits at its spawn
    turns = {}
    for version in (1, 2):
        env = FastSimVecEnv(FastSimConfig(num_envs=n, scenarios=(scenario,), obs_mode="legal", seed=7, auto_reset=False, params=params))
        env.reset(7)
        cfg = ScriptedTeacherConfig(aim_height=61.0, version=version)
        start = env.players[:, 0, PF["pos"] : PF["pos"] + 2].copy()
        yaw, speed = [], []
        for _ in range(240):
            me = env.players[:, 0].copy()
            act = scripted_action(env, cfg)
            walking = (me[:, PF["los_mask"]] == 0) & (me[:, PF["alive"]] > 0) & (env.globals[:, GF["round_over"]] == 0)
            yaw.append(np.abs(act["delta_yaw"][walking]))
            speed.append(_speed(me)[walking])
            env.step(act)
        yaw, speed = np.concatenate(yaw), np.concatenate(speed)
        assert len(yaw) > 2000
        moved = np.linalg.norm(env.players[:, 0, PF["pos"] : PF["pos"] + 2] - start, axis=1)
        assert np.median(speed) > 180.0 and moved.min() > 1500.0, (version, np.median(speed), moved.min())
        turns[version] = yaw
    small = {v: float((t <= 1.5).mean()) for v, t in turns.items()}
    assert small[2] >= 0.65 and np.percentile(turns[2], 90) <= 5.0, (small, np.percentile(turns[2], 90))
    assert small[2] > small[1] + 0.15, small


def test_route_look_point_is_in_sight_and_aim_points_are_visible_body_points() -> None:
    n = 16
    env = FastSimVecEnv(FastSimConfig(num_envs=n, scenario_names=("dust2_mid_cat_skirmish_2v2_t",), obs_mode="legal", seed=1, retakes_as_elimination=True))
    env.reset(1)
    walk, look, old = (np.zeros((n, 3), np.float32) for _ in range(3))
    aim = np.zeros((n, env.max_players, 3), np.float32)
    checked_look = checked_aim = 0
    for _ in range(60):
        env.core.ego_routes(walk, look)
        env.core.ego_waypoints(old)
        env.core.ego_aim_points(aim)
        # The walk point is the version 1 waypoint, or a nearer path node where the path bends.
        ego = env.players[:, 0, PF["pos"] : PF["pos"] + 3]
        assert (np.linalg.norm(walk - ego, axis=1) <= np.linalg.norm(old - ego, axis=1) + 0.5).all()
        me = env.players[:, 0]
        alive = me[:, PF["alive"]] > 0
        eye = me[:, PF["pos"] : PF["pos"] + 3] + [0.0, 0.0, 64.0]
        blocked = np.zeros(n, np.uint8)
        # The look point is further along the path than the walk point unless sight ends there,
        # and when it is, nothing stands between the standing eye and it.
        further = alive & (np.abs(look - walk).max(axis=1) > 1.0)
        env.core.occluded(eye.astype(np.float32), (look + [0.0, 0.0, 64.0]).astype(np.float32), BLOCK_VISION, blocked)
        assert not blocked[further].any()
        checked_look += int(further.sum())
        # An aim point exists exactly for the enemies in the ego's line of sight, and is on the body.
        los = me[:, PF["los_mask"]].astype(np.int64)
        for j in range(1, env.max_players):
            has = np.isfinite(aim[:, j]).all(axis=1)
            np.testing.assert_array_equal(has[alive], (((los >> j) & 1) > 0)[alive])
            off = aim[has, j] - env.players[has, j, PF["pos"] : PF["pos"] + 3]
            assert (np.hypot(off[:, 0], off[:, 1]) <= 12.5).all() and ((off[:, 2] > 10.0) & (off[:, 2] < 65.0)).all()
            checked_aim += int(has.sum())
        env.step(scripted_action(env, V2))
    assert checked_look > 100 and checked_aim > 100, (checked_look, checked_aim)


def test_version2_ignores_an_enemy_outside_its_field_of_view() -> None:
    """An enemy with a clear line to it but behind the ego is not a target: no stop, no flick, no shot."""
    from cs2rl.live.scenarios import CombatScenario, SpawnPoint
    ego, foe = (1420.0, 1280.0, -4.0), (1120.0, 560.0, 14.0)  # A long, open ground
    toward = float(np.degrees(np.arctan2(foe[1] - ego[1], foe[0] - ego[0])))
    params = {("bot", "reaction_time"): 1e9, ("bot", "move_mode"): 0}
    seen = {}
    for name, yaw in (("facing", toward + 20.0), ("behind", toward + 150.0)):
        sc = CombatScenario(name, "duel", "de_dust2", "CT", (SpawnPoint("CT", ego, yaw=yaw, weapon="weapon_m4a1"), SpawnPoint("T", foe, yaw=0.0, weapon="weapon_ak47")), max_steps=64)  # fmt: skip
        env = FastSimVecEnv(FastSimConfig(num_envs=2, scenarios=(sc,), obs_mode="legal", seed=1, params=params))
        env.reset(1)
        assert (env.players[:, 0, PF["los_mask"]] != 0).all(), "the probe needs a clear line between the two"
        seen[name] = enemies_in_view(env.players, env.players[:, 0, PF["los_mask"]]).any(axis=1).copy()
        act = scripted_action(env, V2)
        v1 = scripted_action(env, ScriptedTeacherConfig(aim_height=61.0))
        if name == "facing":
            assert (np.abs(act["delta_yaw"] + 20.0 * 0.85) < 1.5).all() and not act["buttons"][:, :4].any()
        else:
            assert act["buttons"][:, :4].any(axis=1).all() and not act["buttons"][:, 7].any()
            assert (np.abs(v1["delta_yaw"]) == 12.0).all()  # version 1 turns to it
    assert seen["facing"].all() and not seen["behind"].any()


def test_hybrid_switch_gives_fights_to_the_learned_teacher_for_a_second_after() -> None:
    from cs2rl.sim.scripted_teacher import HybridSwitch

    sw = HybridSwitch(2, hold_steps=16)
    no, new = np.zeros(2, bool), np.zeros(2, bool)
    assert not sw.update(no, np.ones(2, bool)).any()
    assert sw.update(np.array([True, False]), new).tolist() == [True, False]
    for _ in range(16):
        assert sw.update(no, new).tolist() == [True, False]
    assert not sw.update(no, new).any()
    assert sw.update(np.array([True]), np.array([False]), np.array([1])).tolist() == [True]
    assert sw.update(no, np.array([False, True])).tolist() == [False, False]  # a new episode forgets the fight


def test_scripted_opponent_walks_to_an_idle_ego_and_kills_it() -> None:
    """Version 2 driving the enemy slot: it has to find an ego that stands still out of sight."""
    from cs2rl.sim.scripted_teacher import ScriptedOpponentEnv

    n = 16
    env = ScriptedOpponentEnv(FastSimConfig(num_envs=n, scenario_names=("dust2_mid_doors_duel_ct",), obs_mode="legal", seed=3, auto_reset=False))
    env.reset(3)
    assert (env.players[:, 0, PF["los_mask"]] == 0).all(), "this duel starts out of sight"
    start = env.players[:, 1, PF["pos"] : PF["pos"] + 2].copy()
    idle = {"delta_pitch": np.zeros(n, np.float32), "delta_yaw": np.zeros(n, np.float32), "buttons": np.zeros((n, 12), np.float32)}
    for _ in range(400):
        env.step(idle)
    assert (np.linalg.norm(env.players[:, 1, PF["pos"] : PF["pos"] + 2] - start, axis=1) > 100.0).all()
    assert (env.players[:, 0, PF["alive"]] == 0).mean() >= 0.9
    assert (env.players[:, 1, PF["alive"]] > 0).all()


def test_opponent_pool_drives_enemies_and_teammates_by_kind() -> None:
    """Each env's enemy team is driven by its drawn kind; a league member sees each enemy's own observation."""
    from cs2rl.sim.opponents import KINDS, OpponentPoolEnv

    n = 24
    cfg = FastSimConfig(num_envs=n, scenario_names=("dust2_a_long_skirmish_2v2_t",), obs_mode="legal", seed=4, auto_reset=False)
    env = OpponentPoolEnv(cfg, {"fitted": 1, "scripted_v2": 1, "scripted_v1": 1, "league": 1}, seed=4)
    calls = []

    def member(obs: np.ndarray):  # stands still and holds fire
        calls.append(obs.shape)
        assert ((obs[:, 0] == 1.0) | (obs.sum(axis=1) == 0)).all()  # a living player's own observation, or a dead one's zeros
        return np.zeros(len(obs), np.float32), np.zeros(len(obs), np.float32), np.zeros((len(obs), 12), np.float32)

    env.set_league([member])
    env.reset(4)
    assert set(env.kind.tolist()) == {KINDS.index(k) for k in ("fitted", "scripted_v2", "scripted_v1", "league")}, "24 envs should draw all four kinds"
    kind = env.kind.copy()
    team = env.players[:, :, PF["team"]]
    enemy = team != team[:, :1]
    start = env.players[:, :, PF["pos"] : PF["pos"] + 2].copy()
    idle = {"delta_pitch": np.zeros(n, np.float32), "delta_yaw": np.zeros(n, np.float32), "buttons": np.zeros((n, 12), np.float32)}
    fired = np.zeros((n, env.max_players), dtype=bool)
    for _ in range(30):
        env.step(idle)
        # Slot 0 is the ego; the fitted bot's slots are the only others left uncontrolled.
        want = np.ones_like(enemy)
        want[enemy & (kind[:, None] == KINDS.index("fitted"))] = False
        np.testing.assert_array_equal(env.controlled.astype(bool), want)
        fired |= env.players[:, :, PF["shots_fired"]] > 0
    moved = np.linalg.norm(env.players[:, :, PF["pos"] : PF["pos"] + 2] - start, axis=2)
    league = enemy & (kind[:, None] == KINDS.index("league"))
    assert calls and all(shape[1] == env.obs_dim for shape in calls)
    assert (moved[league] < 1.0).all() and not fired[league].any(), "league enemies do what the member says: nothing"
    scripted = enemy & np.isin(kind, [KINDS.index("scripted_v2"), KINDS.index("scripted_v1")])[:, None]
    assert scripted.any() and league.any()
    # A scripted player walks until it has an enemy in view, then stands and shoots.
    acted = (moved > 50.0) | fired | (env.players[:, :, PF["alive"]] == 0)  # the dead stopped early
    assert acted[scripted].mean() > 0.9, "scripted enemies walk or shoot"
    assert acted[:, 1].mean() > 0.9, "the scripted teammate walks or shoots"


def test_version3_walks_to_a_legal_goal_and_the_nav_hint_points_along_it() -> None:
    """Version 3 never uses an unseen enemy's position: moving the enemy changes nothing until it is seen or heard."""
    names = ("dust2_mid_doors_duel_ct",)  # the two start out of each other's sight
    params = {("bot", "reaction_time"): 1e9, ("bot", "move_mode"): 0, ("sim", "obs_live_compat"): 1, ("sim", "obs_nav_hint"): 1, ("sim", "hear_step_radius"): 0.0}
    v3 = ScriptedTeacherConfig(aim_height=61.0, version=3)
    acts = {}
    for label, shift in (("there", 0.0), ("moved", 150.0)):
        env = FastSimVecEnv(FastSimConfig(num_envs=2, scenario_names=names, obs_mode="legal", seed=2, auto_reset=False, params=params))
        obs, _ = env.reset(2)
        assert (env.players[:, 0, PF["los_mask"]] == 0).all()
        env.set_controlled_slots([0, 1])
        seq, hints, kinds = [], [], np.zeros(2, np.uint8)
        for _ in range(20):
            if (env.players[:, 0, PF["los_mask"]] != 0).any():
                break  # compared only while the enemy is out of sight
            a = scripted_action(env, v3)
            env.core.ego_goal_kinds(kinds)
            assert (kinds == 2).all(), "nothing seen or heard yet: the goal is the enemy's spawn point"
            seq.append(np.concatenate([a["delta_yaw"], a["delta_pitch"], a["buttons"].ravel()]))
            hints.append(obs[:, [18, 20, 21]].copy())
            # The enemy (slot 1) side-steps out of sight in one run and stands still in the other.
            both = {k: np.zeros((2, 2) + v.shape[1:], np.float32) for k, v in a.items()}
            for k in a:
                both[k][:, 0] = a[k]
            both["buttons"][:, 1, 2] = shift > 0
            obs, *_ = env.step(both)
        acts[label] = np.stack(seq)
        hint = np.stack(hints)
        # The hint is a unit bearing to the walk point; walking forward means it points ahead.
        norm = np.hypot(hint[..., 0], hint[..., 1])
        assert len(hint) >= 6 and np.allclose(norm[2:], 1.0, atol=1e-4) and (hint[3:, :, 1] > 0.7).all()
    steps = min(len(acts["there"]), len(acts["moved"]))
    assert steps >= 6
    np.testing.assert_array_equal(acts["there"][:steps], acts["moved"][:steps])
    assert acts["there"].any()


def test_aim_hint_reports_the_enemy_in_the_egos_own_view_with_a_fine_error() -> None:
    """Schema 5: block feature 3 is "in my own view", feature 13 the yaw error and own feature 19 the pitch error, both compressed."""
    from cs2rl.live.scenarios import CombatScenario, SpawnPoint

    ego, foe = (1420.0, 1280.0, -4.0), (1120.0, 560.0, 14.0)  # A long, open ground
    toward = float(np.degrees(np.arctan2(foe[1] - ego[1], foe[0] - ego[0])))
    params = {("bot", "reaction_time"): 1e9, ("bot", "move_mode"): 0, ("sim", "obs_live_compat"): 1}
    fine = lambda deg: np.sign(deg) * np.minimum(1.0, np.sqrt(np.abs(deg) / 16.0))  # noqa: E731
    for off, in_view in ((4.0, True), (-1.0, True), (40.0, True), (70.0, False), (150.0, False)):
        sc = CombatScenario("probe", "duel", "de_dust2", "CT", (SpawnPoint("CT", ego, yaw=toward + off, weapon="weapon_m4a1"), SpawnPoint("T", foe, yaw=0.0, weapon="weapon_ak47")), max_steps=64)  # fmt: skip
        obs = {}
        for hint in (0, 1):
            env = FastSimVecEnv(FastSimConfig(num_envs=1, scenarios=(sc,), obs_mode="legal", seed=1, params={**params, ("sim", "obs_aim_hint"): hint}))
            obs[hint], _ = env.reset(1)
            assert env.players[0, 0, PF["los_mask"]] != 0
        block = obs[1][0, 24:44]
        assert block[1] == 1.0 and block[3] == float(in_view)
        # The enemy is to the right of the view when the view is turned left of it: error = -off.
        want = fine(-off) if in_view else 0.0
        assert abs(block[13] - want) < 0.02, (off, block[13], want)
        assert (obs[1][0, 19] != 0.0) == in_view and abs(obs[1][0, 19]) < 0.5  # the head is a little below eye level here
        # Without the hint the same slots are the old ones: team-spotted flag, zero health, constant 1.
        assert obs[0][0, 24 + 13] == 0.0 and obs[0][0, 19] == 1.0
        np.testing.assert_array_equal(np.delete(obs[0][0], [19, 24 + 3, 24 + 13]), np.delete(obs[1][0], [19, 24 + 3, 24 + 13]))


def test_option_defaults_are_scripted_v4_and_options_commit() -> None:
    """With every option at its default the executor is scripted v4; a choice holds until its minimum length or an event."""
    from cs2rl.sim.options import OptionController, in_view_count
    from cs2rl.sim.scripted_teacher import MOVE_LEFT, MOVE_SCRIPT, MOVE_STOP

    n = 16
    names = ("dust2_a_long_skirmish_2v2_t", "dust2_mid_doors_duel_ct")
    env = FastSimVecEnv(FastSimConfig(num_envs=n, scenario_names=names, obs_mode="legal", seed=3, params={("sim", "obs_live_compat"): 1}))
    env.reset(3)
    v4 = ScriptedTeacherConfig(aim_height=61.0, version=4)
    ctrl = OptionController(n, env.max_players, min_steps=6)
    gaps, last = [], np.zeros(n, dtype=np.int64)
    for step in range(60):
        due = ctrl.decision_points(env, 0, in_view_count(env, 0, v4))
        for b in np.flatnonzero(due):
            gaps.append(step - last[b])
            last[b] = step
        ctrl.choose(0, np.flatnonzero(due), np.zeros(int(due.sum()), np.int64), np.zeros(int(due.sum()), np.int64), np.zeros(int(due.sum()), np.int64))
        plain, opt = scripted_action(env, v4), scripted_action(env, v4, ctrl.options(0))
        for k in ("delta_yaw", "delta_pitch", "buttons"):
            np.testing.assert_array_equal(plain[k], opt[k])
        ctrl.advance(0)
        env.step({k: plain[k] for k in ("delta_yaw", "delta_pitch", "buttons")})
    gaps = np.array(gaps[n:])  # after each env's first decision
    assert (gaps <= 6).all() and (gaps == 6).any() and (gaps < 6).any(), np.bincount(gaps)
    # Options change what the script does: stop holds still, a side-step presses that key, hold-fire never fires.
    act = scripted_action(env, v4, {"move": np.full(n, MOVE_STOP), "hold_fire": np.ones(n, bool), "target_rank": np.zeros(n, np.int64)})
    assert not act["buttons"][:, :4].any() and not act["buttons"][:, 7].any()
    act = scripted_action(env, v4, {"move": np.full(n, MOVE_LEFT)})
    alive = env.players[:, 0, PF["alive"]] > 0
    assert act["buttons"][alive, 2].all() and not act["buttons"][alive][:, [0, 1, 3]].any()
    assert MOVE_SCRIPT == 0


def test_route_cache_is_exact() -> None:
    """The A* path cache changes nothing: two short rollouts, cache off and on, match bit for bit."""
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("parity", Path(__file__).parents[1] / "scripts" / "check_route_cache_parity.py")
    parity = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parity)
    import sys

    argv, sys.argv = sys.argv, ["parity", "--envs", "64", "--steps", "120", "--seed", "3"]
    try:
        parity.main()  # raises SystemExit("MISMATCH ...") on any difference
    finally:
        sys.argv = argv
