"""Fast simulator env: determinism, live-interface parity, rewards, round rules, observations."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("cs2rl_sim_core", reason="build rust/cs2sim_core with `maturin develop --release`")

from cs2rl.live.protocol import (  # noqa: E402
    compute_live_step_reward,
    encode_live_critic_state,
    project_visible_enemies,
)
from cs2rl.live.scenarios import SCENARIO_BY_NAME  # noqa: E402
from cs2rl.sim.assets import resolve_collision_path  # noqa: E402
from cs2rl.sim.env import (  # noqa: E402
    GF,
    PF,
    WEAPON_ITEM_IDS,
    FastSimConfig,
    FastSimVecEnv,
    default_sim_scenarios,
)

pytestmark = pytest.mark.skipif(
    not resolve_collision_path().is_file(), reason="Dust2 collision mesh is not on this machine"
)

DUEL = "dust2_close_a_long_duel_t"  # the duelists start in direct sight
SKIRMISH = "dust2_a_long_skirmish_2v2_t"


def _actions(rng: np.random.Generator, b: int, p: int) -> dict[str, np.ndarray]:
    buttons = np.zeros((b, p, 12), dtype=np.float32)
    buttons[..., 0] = rng.random((b, p)) < 0.6
    buttons[..., 2] = rng.random((b, p)) < 0.2
    buttons[..., 3] = rng.random((b, p)) < 0.2
    buttons[..., 4] = rng.random((b, p)) < 0.05
    buttons[..., 5] = rng.random((b, p)) < 0.05
    buttons[..., 7] = rng.random((b, p)) < 0.4
    return {
        "pitch_bin": rng.integers(29, 36, size=(b, p)),
        "yaw_bin": rng.integers(26, 39, size=(b, p)),
        "buttons": buttons,
    }


def _rollout(env: FastSimVecEnv, steps: int, seed: int, act_seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(act_seed)
    env.reset(seed)
    frames = [env.players.copy()]
    for _ in range(steps):
        # Draw for a fixed batch of 64 so smaller envs see the same per-env actions.
        full = _actions(rng, 64, env.max_players)
        act = {k: v[: env.num_envs] for k, v in full.items()}
        env.step(act)
        frames += [env.players.copy(), env.reward_all.copy(), env.events.copy(), env.obs_all.copy()]
    return frames


def test_same_seed_and_actions_give_identical_trajectories() -> None:
    a = FastSimVecEnv(FastSimConfig(num_envs=64))
    b = FastSimVecEnv(FastSimConfig(num_envs=64))
    fa, fb = _rollout(a, 120, seed=7), _rollout(b, 120, seed=7)
    assert all(np.array_equal(x, y) for x, y in zip(fa, fb, strict=True))
    # The rollout did something: players moved, shots hit, episodes ended.
    assert np.abs(fa[-4][:, 0, PF["pos"]] - fa[0][:, 0, PF["pos"]]).max() > 10.0
    assert sum(float(np.abs(f).sum()) for f in fa[3::4]) > 0.0  # events
    fc = _rollout(a, 120, seed=8)
    assert not all(np.array_equal(x, y) for x, y in zip(fa, fc, strict=True))


def test_trajectory_of_an_env_does_not_depend_on_batch_size() -> None:
    big = _rollout(FastSimVecEnv(FastSimConfig(num_envs=64)), 80, seed=3)
    small = _rollout(FastSimVecEnv(FastSimConfig(num_envs=5)), 80, seed=3)
    assert all(np.array_equal(x[:5], y) for x, y in zip(big, small, strict=True))


def test_reset_places_players_on_the_scenario_spawns() -> None:
    env = FastSimVecEnv(FastSimConfig(num_envs=48))
    env.reset(1)
    seen = set()
    for b in range(env.num_envs):
        sc = env.scenarios[int(env.globals[b, GF["scenario"]])]
        seen.add(sc.name)
        assert int(env.globals[b, GF["num_players"]]) == len(sc.spawns)
        assert int(env.globals[b, GF["max_steps"]]) == sc.max_steps
        for i, sp in enumerate(sc.spawns):
            row = env.players[b, i]
            assert row[PF["pos"]] == pytest.approx(sp.pos[0], abs=1e-3)
            assert row[PF["pos"] + 1] == pytest.approx(sp.pos[1], abs=1e-3)
            # Spawns sit a few units above the floor; the player is settled onto it.
            assert -24.0 <= row[PF["pos"] + 2] - sp.pos[2] <= 0.5
            assert row[PF["grounded"]] == 1.0
            assert row[PF["yaw"]] == pytest.approx(sp.yaw)
            assert int(row[PF["team"]]) == (3 if sp.team == "CT" else 2)
            assert int(row[PF["weapon"]]) == WEAPON_ITEM_IDS[sp.weapon]
            assert row[PF["health"]] == 100.0 and row[PF["alive"]] == 1.0
        assert int(env.players[b, 0, PF["team"]]) == (3 if sc.ego_team == "CT" else 2)
    assert len(seen) >= 6, f"reset only drew scenarios {sorted(seen)}"


def test_sim_covers_every_live_duel_and_skirmish_and_rejects_retakes() -> None:
    # The default set is the ten short scenarios, fixed by name, whatever the live bank holds.
    default = default_sim_scenarios()
    assert len(default) == 10 and all(s.kind in ("duel", "skirmish") and s.max_steps <= 320 for s in default)
    assert max(len(s.spawns) for s in default) == 4
    # Every duel and skirmish in the live bank, long rounds included, loads and resets in the sim.
    live = tuple(s for s in SCENARIO_BY_NAME.values() if s.kind in ("duel", "skirmish"))
    assert {s.name for s in default} <= {s.name for s in live} and len(live) >= 10
    env = FastSimVecEnv(FastSimConfig(num_envs=4 * len(live), scenarios=live))
    env.reset(0)
    assert {env.scenarios[int(i)].name for i in env.globals[:, GF["scenario"]]} == {s.name for s in live}
    assert (env.players[:, 0, PF["alive"]] == 1).all() and (env.players[:, 0, PF["grounded"]] == 1).all()
    with pytest.raises(ValueError, match="retake"):
        FastSimVecEnv(FastSimConfig(num_envs=2, scenario_names=("dust2_a_retake_3v3_ct",)))


def test_rewards_match_the_live_reward_function_for_every_slot() -> None:
    """The core's reward equals `compute_live_step_reward` on the same events, per slot as ego."""
    cfg = FastSimConfig(num_envs=48, scenario_names=(SKIRMISH, DUEL), auto_reset=False, terminate_on_ego_death=False)
    env = FastSimVecEnv(cfg)
    env.set_controlled_slots(range(env.max_players))  # everyone acts randomly: friendly fire happens
    env.reset(11)
    rng = np.random.default_rng(5)
    kinds = {"player_hurt": 0, "player_death": 0, "round_end": 0}
    friendly_hurts = 0
    checked = 0
    live = np.ones(env.num_envs, dtype=bool)
    for _ in range(320):
        act = _actions(rng, env.num_envs, env.max_players)
        act["buttons"][..., 7] = 1.0
        act["yaw_bin"] = rng.integers(30, 35, size=(env.num_envs, env.max_players))
        env.step(act)
        for b in np.flatnonzero(live):
            events = env.events_as_dicts(b)
            for ev in events:
                kinds[ev["event"]] += 1
                if ev["event"] == "player_hurt" and ev["victim_team"] == ev["attacker_team"]:
                    friendly_hurts += 1
            for k in range(int(env.globals[b, GF["num_players"]])):
                expect, _ = compute_live_step_reward(
                    events,
                    ego_slot=k,
                    ego_is_ct=int(env.players[b, k, PF["team"]]) == 3,
                    rewards_cfg=cfg.rewards,
                    ego_team_damage=cfg.ego_team_damage,
                    ego_teamkill=cfg.ego_teamkill,
                )
                assert env.reward_all[b, k] == pytest.approx(expect, abs=1e-5)
                checked += 1
            if env.terminated[b] or env.truncated[b]:
                live[b] = False
    assert checked > 1000
    assert all(v > 0 for v in kinds.values()), kinds
    assert friendly_hurts > 0
    assert float(env.globals[:, GF["events_dropped"]].sum()) == 0.0


def test_round_ends_on_elimination_and_truncates_at_max_steps() -> None:
    # Passive bots (never react): a still ego is never killed, so the episode truncates.
    passive = {("bot", "reaction_time"): 1e9}
    env = FastSimVecEnv(FastSimConfig(num_envs=4, scenario_names=(DUEL,), auto_reset=False, params=passive))
    env.reset(0)
    idle = {"delta_pitch": np.zeros(4, np.float32), "delta_yaw": np.zeros(4, np.float32), "buttons": np.zeros((4, 12))}
    max_steps = SCENARIO_BY_NAME[DUEL].max_steps
    for step in range(1, max_steps + 1):
        _, reward, term, trunc, _ = env.step(idle)
        assert not term.any()
        assert trunc.all() == (step == max_steps)
        assert (reward == 0.0).all()

    # Default bots against a still ego: the ego dies, the round ends with the bot's team winning.
    env = FastSimVecEnv(FastSimConfig(num_envs=16, scenario_names=(DUEL,), auto_reset=False))
    env.reset(0)
    idle = {"delta_pitch": np.zeros(16, np.float32), "delta_yaw": np.zeros(16, np.float32), "buttons": np.zeros((16, 12))}
    done_at = np.full(16, -1)
    total = np.zeros(16)
    for step in range(max_steps):
        _, reward, term, trunc, _ = env.step(idle)
        new = (term == 1) & (done_at < 0)
        total[done_at < 0] += reward[done_at < 0]
        done_at[new] = step
        if (done_at >= 0).all():
            break
    # The bot sprays with stock-bot accuracy (about 15% of shots), so a few egos outlive the
    # 10 s limit; live stock bots killed a standing ego in 96% of duels.
    died = done_at >= 0
    assert died.sum() >= 12, f"bots killed a stationary ego in only {int(died.sum())} of 16 duels"
    assert (env.players[died, 0, PF["alive"]] == 0).all()
    assert (env.globals[died, GF["round_over"]] == 1).all()
    assert (env.globals[died, GF["winner"]] == 3).all()  # ego is T in this duel
    # Death (-1) + round loss (-1.5) + damage taken (-0.0025 per HP, at least 100 HP).
    assert (total[died] <= -2.5 - 0.25 + 1e-4).all()


def test_killing_the_enemy_wins_the_round() -> None:
    """A teacher-like ego that aims with privileged state beats a passive bot."""
    passive = {("bot", "reaction_time"): 1e9}
    env = FastSimVecEnv(FastSimConfig(num_envs=16, scenario_names=(DUEL,), auto_reset=False, params=passive))
    env.reset(0)
    won = np.zeros(16, dtype=bool)
    for _ in range(160):
        me, foe = env.players[:, 0], env.players[:, 1]
        to = foe[:, PF["pos"] : PF["pos"] + 3] + [0, 0, 46.0] - (me[:, PF["pos"] : PF["pos"] + 3] + [0, 0, 64.0])
        want_yaw = np.degrees(np.arctan2(to[:, 1], to[:, 0]))
        want_pitch = -np.degrees(np.arctan2(to[:, 2], np.hypot(to[:, 0], to[:, 1])))
        dyaw = (want_yaw - me[:, PF["yaw"]] + 180.0) % 360.0 - 180.0
        dpitch = want_pitch - me[:, PF["pitch"]] - me[:, PF["punch_pitch"]]
        buttons = np.zeros((16, 12), dtype=np.float32)
        buttons[:, 7] = np.abs(dyaw) < 1.0
        _, reward, term, _, _ = env.step(
            {"delta_pitch": dpitch.astype(np.float32), "delta_yaw": dyaw.astype(np.float32), "buttons": buttons}
        )
        won |= (term == 1) & (env.globals[:, GF["winner"]] == 2)
        if won.all():
            break
    assert won.all()
    assert (env.players[:, 1, PF["alive"]] == 0).all() and (env.players[:, 0, PF["kills"]] == 1).all()


def test_snapshot_feeds_the_live_state_functions() -> None:
    env = FastSimVecEnv(FastSimConfig(num_envs=8, scenario_names=(DUEL,), auto_reset=False))
    env.reset(0)
    snap = env.to_live_snapshot(0)
    sc = SCENARIO_BY_NAME[DUEL]
    assert snap.scenario_name == DUEL and snap.map_name == "de_dust2" and snap.round_phase == "live"
    assert [p.team_num for p in snap.players] == [2, 3]
    assert snap.players[0].pos_x == pytest.approx(sc.spawns[0].pos[0])
    # This duel starts in direct sight: the sim's spotted mask makes the live projector see the enemy.
    assert snap.players[1].spotted_by_slots == (0,)
    vis = project_visible_enemies(snap, ego_player=snap.players[0], aim_height="head")
    assert vis.enemy_los and vis.visible_enemy_count == 1
    assert abs(vis.target_delta_yaw) < 25.0 and 600.0 < vis.nearest_visible_dist < 900.0
    critic = encode_live_critic_state(snap, ego_player=snap.players[0])
    assert critic.own_team.shape == (5, 42) and critic.opp_team.shape == (5, 42)
    assert critic.own_mask.sum() == 1 and critic.opp_mask.sum() == 1 and critic.ego_alive


def test_bins_and_degree_actions_are_the_same_action() -> None:
    a = FastSimVecEnv(FastSimConfig(num_envs=4, scenario_names=(DUEL,)))
    b = FastSimVecEnv(FastSimConfig(num_envs=4, scenario_names=(DUEL,)))
    a.reset(0)
    b.reset(0)
    pitch_bin, yaw_bin = np.array([30, 32, 34, 40]), np.array([10, 32, 45, 60])
    buttons = np.zeros((4, 12), dtype=np.float32)
    a.step({"pitch_bin": pitch_bin, "yaw_bin": yaw_bin, "buttons": buttons})
    b.step(
        {
            "delta_pitch": a.action_space.dequantize_pitch(pitch_bin),
            "delta_yaw": a.action_space.dequantize_yaw(yaw_bin),
            "buttons": buttons,
        }
    )
    assert np.array_equal(a.players, b.players)
    # Positive yaw turns left (yaw increases), positive pitch looks down, in 0.022 degree counts.
    yaw0 = SCENARIO_BY_NAME[DUEL].spawns[0].yaw
    turned = a.players[:, 0, PF["yaw"]] - yaw0
    expect = np.round(a.action_space.dequantize_yaw(yaw_bin) / 0.022) * 0.022
    assert np.allclose((turned + 180) % 360 - 180, expect, atol=1e-3)
    assert a.players[3, 0, PF["pitch"]] > 0 > a.players[0, 0, PF["pitch"]]


def test_legal_observation_hides_unspotted_enemies_and_their_health() -> None:
    scen = ("dust2_b_tunnels_duel_ct",)  # the duelists start out of sight of each other
    priv = FastSimVecEnv(FastSimConfig(num_envs=4, scenario_names=scen, obs_mode="privileged"))
    legal = FastSimVecEnv(FastSimConfig(num_envs=4, scenario_names=scen, obs_mode="legal"))
    op, _ = priv.reset(0)
    ol, _ = legal.reset(0)
    assert (priv.players[:, 0, PF["los_mask"]] == 0).all(), "scenario no longer starts occluded"
    other = slice(24, 40)  # the single other player block: OBS_SELF = 24, OBS_OTHER = 16
    assert np.array_equal(op[:, :24], ol[:, :24])  # own state is identical in both modes
    # Privileged: true relative position and health although not visible.
    assert (op[:, other][:, 3] == 0).all() and (np.abs(op[:, other][:, 4:7]).sum(axis=1) > 0).all()
    assert (op[:, other][:, 13] == 1.0).all()
    # Legal: enemy flagged present, alive and never seen; no position, no health.
    assert (ol[:, other][:, :3] == 1.0).all() and (ol[:, other][:, 15] == 1.0).all()
    assert (ol[:, other][:, 3:15] == 0).all()

    # In a direct-sight duel the legal mode shows the spotted enemy's position but never its health.
    legal = FastSimVecEnv(FastSimConfig(num_envs=4, scenario_names=(DUEL,), obs_mode="legal"))
    ol, _ = legal.reset(0)
    assert (ol[:, other][:, 3] == 1.0).all() and (np.abs(ol[:, other][:, 4:7]).sum(axis=1) > 0).all()
    assert (ol[:, other][:, 13] == 0).all()
    with pytest.raises(ValueError, match="obs_mode"):
        FastSimVecEnv(FastSimConfig(num_envs=1, obs_mode="full"))


def test_legal_observation_remembers_where_an_enemy_was_last_heard() -> None:
    """A hidden enemy that fires is placed by the quantised sound cue and the memory ages."""
    scen = ("dust2_b_tunnels_duel_ct",)  # start out of sight, about 1,250 u apart (inside gunfire range)
    passive = {("bot", "reaction_time"): 1e9, ("bot", "move_mode"): 0, ("sim", "spawn_deploy"): 0}
    env = FastSimVecEnv(FastSimConfig(num_envs=4, scenario_names=scen, obs_mode="legal", auto_reset=False, params=passive))
    env.set_controlled_slots([0, 1])
    obs, _ = env.reset(0)
    heard = slice(24 + 16, 24 + 20)  # heard_fwd, heard_left, heard_age, never_heard of the one other player
    assert (obs[:, heard] == [0, 0, 0, 1]).all()
    act = {"delta_pitch": np.zeros((4, 2), np.float32), "delta_yaw": np.zeros((4, 2), np.float32), "buttons": np.zeros((4, 2, 12))}
    act["buttons"][:, 1, 7] = 1.0  # the enemy fires one burst
    obs, *_ = env.step(act)
    assert (env.players[:, 0, PF["los_mask"]] == 0).all() and (env.players[:, 1, PF["shots_fired"]] > 0).all()
    assert (obs[:, heard][:, 3] == 0).all() and (obs[:, heard][:, 2] == 0).all()
    placed = obs[:, heard][:, :2] * 2048.0
    me, foe = env.players[:, 0], env.players[:, 1]
    true_dist = np.hypot(*(foe[:, PF["pos"] : PF["pos"] + 2] - me[:, PF["pos"] : PF["pos"] + 2]).T)
    # The cue is quantised (45 degree sectors, 1,000 u gunfire bands): right band, not the exact spot.
    assert (np.abs(np.hypot(placed[:, 0], placed[:, 1]) - true_dist) <= 500.0).all()
    assert not np.allclose(np.hypot(placed[:, 0], placed[:, 1]), true_dist, atol=1.0)
    act["buttons"][:] = 0
    for _ in range(32):
        obs, *_ = env.step(act)
    assert np.allclose(obs[:, heard][:, 2], 2.0 / 10.0, atol=0.01)  # two seconds since it was heard
