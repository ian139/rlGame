"""Bomb rules in the simulator core (`rust/cs2sim_core/src/bomb.rs`, `("sim", "bomb")`)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("cs2rl_sim_core", reason="build rust/cs2sim_core with `maturin develop --release`")

from cs2rl.live.scenarios import CombatScenario, SpawnPoint  # noqa: E402
from cs2rl.sim.assets import resolve_collision_path  # noqa: E402
from cs2rl.sim.env import GF, PF, FastSimConfig, FastSimVecEnv  # noqa: E402

pytestmark = pytest.mark.skipif(not resolve_collision_path().is_file(), reason="Dust2 collision mesh is not on this machine")

A_SITE = (1112.0, 2480.0, 97.0)
B_SITE = (-1536.0, 2680.0, 1.0)
MID = (-360.0, 1320.0, -116.0)
USE, FORWARD = 11, 0
# 216 ticks of `use`; keys take effect 2 ticks into a step (fitted key delay), so the first
# step pins for 2 of its 4 ticks and the plant lands on step 55. Same for the defuse (640 ticks).
STEPS_TO_PLANT = 55
STEPS_TO_DEFUSE = 161
STEPS_PER_SECOND = 16


def make_env(t_pos, ct_pos, ego="T", max_steps=2000, bomb=True, obs_bomb=False, carrier=True) -> FastSimVecEnv:
    sc = CombatScenario(
        name="bomb_test", kind="duel", map_name="de_dust2", ego_team=ego, max_steps=max_steps,
        spawns=(SpawnPoint("T", t_pos, yaw=0.0, weapon="weapon_ak47", has_bomb=carrier), SpawnPoint("CT", ct_pos, yaw=0.0, weapon="weapon_m4a1")),
    )  # fmt: skip
    params = {("sim", "bomb"): float(bomb), ("sim", "terminate_on_ego_death"): 0.0, ("sim", "obs_bomb"): float(obs_bomb)}
    env = FastSimVecEnv(FastSimConfig(num_envs=1, scenarios=(sc,), obs_mode="legal", seed=0, auto_reset=False, params=params))
    env.set_controlled_slots([0, 1])
    env.reset(0)
    return env


def step(env: FastSimVecEnv, held: dict[int, tuple[int, ...]] | None = None):
    """One step with both slots controlled; `held` maps slot -> buttons held."""
    buttons = np.zeros((1, 2, 12), dtype=np.float32)
    for slot, keys in (held or {}).items():
        buttons[0, slot, list(keys)] = 1.0
    z = np.zeros((1, 2), dtype=np.float32)
    _, _, term, trunc, _ = env.step({"delta_pitch": z, "delta_yaw": z, "buttons": buttons})
    events = [int(row[0]) for row in env.events[0, : env.n_events[0]]]
    return bool(term[0]), bool(trunc[0]), events


def bomb_state(env) -> int:
    return int(env.globals[0, GF["bomb_state"]])


def test_carrier_plants_inside_a_site_after_the_plant_time_and_cannot_move_meanwhile() -> None:
    env = make_env(A_SITE, B_SITE)
    assert bomb_state(env) == 1 and int(env.globals[0, GF["bomb_carrier"]]) == 0
    start = env.players[0, 0, PF["pos"] : PF["pos"] + 2].copy()
    for _ in range(STEPS_TO_PLANT - 1):
        term, _, events = step(env, {0: (USE, FORWARD)})
        assert 4 not in events and not term
    assert bomb_state(env) == 1
    assert np.allclose(env.players[0, 0, PF["pos"] : PF["pos"] + 2], start, atol=1.0), "a planter does not move"
    _, _, events = step(env, {0: (USE, FORWARD)})
    assert 4 in events
    assert bomb_state(env) == 3 and int(env.globals[0, GF["bomb_site"]]) == 1


def test_no_plant_outside_a_site_and_releasing_use_restarts_the_plant() -> None:
    env = make_env(MID, B_SITE)
    for _ in range(STEPS_TO_PLANT + 10):
        step(env, {0: (USE,)})
    assert bomb_state(env) == 1
    env = make_env(A_SITE, B_SITE)
    for _ in range(STEPS_TO_PLANT - 10):
        step(env, {0: (USE,)})
    step(env)
    for _ in range(STEPS_TO_PLANT - 10):
        step(env, {0: (USE,)})
    assert bomb_state(env) == 1


def test_planted_bomb_explodes_after_the_timer_and_the_round_time_no_longer_applies() -> None:
    env = make_env(A_SITE, B_SITE, max_steps=100)
    for _ in range(STEPS_TO_PLANT):
        step(env, {0: (USE,)})
    assert bomb_state(env) == 3
    for k in range(40 * STEPS_PER_SECOND - 1):
        term, trunc, _ = step(env)
        assert not term and not trunc, f"round ended {k} steps after the plant"
    term, trunc, events = step(env)
    assert term and not trunc and 6 in events and 3 in events
    assert bomb_state(env) == 5 and int(env.globals[0, GF["winner"]]) == 2


def test_ct_wins_when_the_round_time_runs_out_with_no_plant() -> None:
    env = make_env(MID, B_SITE, max_steps=20)
    for _ in range(19):
        term, trunc, _ = step(env)
        assert not term and not trunc
    term, trunc, events = step(env)
    assert term and not trunc and 3 in events and int(env.globals[0, GF["winner"]]) == 3


NEXT_TO_A = (A_SITE[0] + 40.0, A_SITE[1], A_SITE[2])


def ct_kills_t(env: FastSimVecEnv) -> bool:
    """The CT (slot 0, 40 u from the T along +x) turns back to the T and fires until it dies."""
    z = np.zeros((1, 2), dtype=np.float32)
    yaw = z.copy()
    yaw[0, 0] = 180.0
    buttons = np.zeros((1, 2, 12), dtype=np.float32)
    env.step({"delta_pitch": z, "delta_yaw": yaw, "buttons": buttons})
    buttons[0, 0, 7] = 1.0
    term = False
    for _ in range(64):
        _, _, t, _, _ = env.step({"delta_pitch": z, "delta_yaw": z, "buttons": buttons})
        term = bool(t[0])
        if env.players[0, 1, PF["alive"]] == 0:
            break
    assert env.players[0, 1, PF["alive"]] == 0, "the CT should kill the T at 40 u"
    return term


def test_defuse_takes_ten_seconds_without_a_kit_and_wins_for_ct() -> None:
    env = make_env(A_SITE, NEXT_TO_A, ego="CT")  # slot 0 = CT beside the T carrier in slot 1
    for _ in range(STEPS_TO_PLANT):
        step(env, {1: (USE,)})
    assert bomb_state(env) == 3
    for _ in range(STEPS_TO_DEFUSE - 1):
        term, _, _ = step(env, {0: (USE,)})
        assert not term
    term, _, events = step(env, {0: (USE,)})
    assert term and 5 in events and int(env.globals[0, GF["winner"]]) == 3 and bomb_state(env) == 4


def test_killing_every_t_after_the_plant_does_not_end_the_round() -> None:
    env = make_env(A_SITE, NEXT_TO_A, ego="CT")
    for _ in range(STEPS_TO_PLANT):
        step(env, {1: (USE,)})
    assert bomb_state(env) == 3
    assert not ct_kills_t(env) and bomb_state(env) == 3


def test_carrier_death_drops_the_bomb_and_ends_the_round_before_a_plant() -> None:
    env = make_env(A_SITE, NEXT_TO_A, ego="CT")
    assert ct_kills_t(env), "every T dead before the plant: CT wins"
    assert bomb_state(env) == 2 and int(env.globals[0, GF["winner"]]) == 3


def test_a_t_walking_over_a_dropped_bomb_picks_it_up() -> None:
    sc = CombatScenario(
        name="bomb_pickup", kind="skirmish", map_name="de_dust2", ego_team="CT", max_steps=2000,
        spawns=(SpawnPoint("CT", NEXT_TO_A, yaw=180.0, weapon="weapon_m4a1"), SpawnPoint("T", A_SITE, yaw=0.0, weapon="weapon_ak47", has_bomb=True),
                SpawnPoint("T", (A_SITE[0] - 30.0, A_SITE[1] - 30.0, A_SITE[2]), yaw=0.0, weapon="weapon_ak47")),
    )  # fmt: skip
    env = FastSimVecEnv(FastSimConfig(num_envs=1, scenarios=(sc,), obs_mode="legal", seed=0, auto_reset=False,
                                      params={("sim", "bomb"): 1.0, ("sim", "terminate_on_ego_death"): 0.0}))  # fmt: skip
    env.set_controlled_slots([0, 1, 2])
    env.reset(0)
    assert int(env.globals[0, GF["bomb_carrier"]]) == 1
    z = np.zeros((1, 3), dtype=np.float32)
    buttons = np.zeros((1, 3, 12), dtype=np.float32)
    buttons[0, 0, 7] = 1.0
    for _ in range(64):
        env.step({"delta_pitch": z, "delta_yaw": z, "buttons": buttons})
        if env.players[0, 1, PF["alive"]] == 0:
            break
    assert env.players[0, 1, PF["alive"]] == 0
    # The second T stands 42 u from where the carrier fell: inside the pickup range.
    assert int(env.globals[0, GF["bomb_carrier"]]) == 2 and bomb_state(env) == 1


def test_bomb_rules_off_keep_elimination_only() -> None:
    env = make_env(A_SITE, B_SITE, bomb=False)
    assert bomb_state(env) == 0
    for _ in range(STEPS_TO_PLANT + 5):
        step(env, {0: (USE,)})
    assert bomb_state(env) == 0


def objective(env: FastSimVecEnv, slot: int = 0) -> np.ndarray:
    import cs2rl_sim_core as core

    return env.obs_all[0, slot, -core.OBS_BOMB :]


def test_objective_block_for_the_carrier_and_the_round_timer() -> None:
    import cs2rl_sim_core as core

    env = make_env(A_SITE, B_SITE, max_steps=1840, obs_bomb=True)
    plain = make_env(A_SITE, B_SITE, max_steps=1840)
    assert env.obs_all.shape[-1] == plain.obs_all.shape[-1] + core.OBS_BOMB
    b = objective(env)
    assert b[0] == 1.0 and b[2] == 0.0, "the carrier knows it carries the bomb; nothing planted"
    assert b[6] == pytest.approx(115.0 / 115.0), "1:55 left at the start, whole seconds"
    assert b[8] == 1.0 and b[13] == pytest.approx(0.0, abs=1e-3), "the carrier's own position"
    for _ in range(20):
        step(env, {0: (USE,)})
    b = objective(env)
    assert 0.3 < b[7] < 0.45, "plant progress shows while planting"
    assert b[6] == pytest.approx(np.floor((1840 - 20) / 16) / 115.0)


def test_ct_sees_the_planted_site_at_once_but_the_bomb_position_only_once_seen() -> None:
    env = make_env(A_SITE, NEXT_TO_A, ego="CT", obs_bomb=True)
    b = objective(env)
    assert b[0] == 0.0 and b[8] == 0.0, "a CT does not know where the carried bomb is"
    for _ in range(STEPS_TO_PLANT):
        step(env, {1: (USE,)})
    b = objective(env)
    assert b[2] == 1.0 and b[3] == 1.0 and b[4] == 0.0 and b[6] == 0.0, "planted at A: on every HUD; round time gone"
    assert b[8] == 0.0, "the bomb is behind the CT: position not known yet"
    t = objective(env, slot=1)
    assert t[8] == 1.0, "the Ts always know where it is"
    z = np.zeros((1, 2), dtype=np.float32)
    yaw = z.copy()
    yaw[0, 0] = 180.0
    pitch = z.copy()
    pitch[0, 0] = 30.0  # look down at the bomb at the CT's feet
    env.step({"delta_pitch": pitch, "delta_yaw": yaw, "buttons": np.zeros((1, 2, 12), np.float32)})
    step(env)
    b = objective(env)
    assert b[8] == 1.0 and b[13] < 60.0 / 4096.0, "seen once: known from then on"
    for _ in range(16):
        step(env)
    assert objective(env)[5] == pytest.approx(np.floor(objective(env)[5] * 40.0) / 40.0), "whole seconds since the plant"


def test_option_policy_reads_the_objective_block_and_round_trips(tmp_path) -> None:
    import cs2rl_sim_core as core
    import torch

    from cs2rl.sim.human_prior_policy import OBS_BOMB
    from cs2rl.sim.options import EXTRA, OptionPolicy, load_option_policy, save_option_policy

    assert OBS_BOMB == core.OBS_BOMB
    env = make_env(A_SITE, B_SITE, obs_bomb=True)
    obs = torch.tensor(env.obs_all[:, 0])
    extra = torch.zeros((1, EXTRA))
    policy = OptionPolicy(objective=OBS_BOMB)
    policy.dists(obs, extra)
    with pytest.raises(ValueError):
        OptionPolicy().dists(obs, extra)  # a schema-5 policy refuses the schema-6 observation
    save_option_policy(tmp_path / "p.pt", policy, executor_version=5)
    again = load_option_policy(tmp_path / "p.pt")
    assert again.net.objective == OBS_BOMB
    assert torch.allclose(again.dists(obs, extra)[3], policy.eval().dists(obs, extra)[3])


def test_short_duels_keep_elimination_rules_with_bomb_rules_on() -> None:
    env = make_env(MID, B_SITE, max_steps=20, carrier=False)  # under 40 s and no marked carrier: no bomb
    assert bomb_state(env) == 0
    for _ in range(19):
        step(env)
    term, trunc, _ = step(env)
    assert trunc and not term, "no bomb: running out the clock is a timeout, not a CT win"


def test_scripted_executors_plant_and_agree_on_bomb_rounds() -> None:
    from cs2rl.sim.scenarios import FULL_ROUND_SCENARIOS
    from cs2rl.sim.scripted_teacher import (
        ScriptedTeacherConfig,
        scripted_action_for_slot,
        scripted_actions_rust,
    )

    scenarios = tuple(s for s in FULL_ROUND_SCENARIOS if len(s.spawns) == 2)
    params = {("sim", "obs_live_compat"): 1.0, ("sim", "obs_nav_hint"): 2.0, ("sim", "obs_aim_hint"): 2.0, ("sim", "bomb"): 1.0,
              ("sim", "terminate_on_ego_death"): 0.0}  # fmt: skip
    n = 64
    env = FastSimVecEnv(FastSimConfig(num_envs=n, scenarios=scenarios, seed=3, obs_mode="legal", auto_reset=False, params=params))
    env.set_controlled_slots([0, 1])
    env.reset(3)
    cfg = ScriptedTeacherConfig(aim_height=61.0, version=5)
    version = np.full((n, 2), 5, np.uint8)
    live = np.ones(n, dtype=bool)
    planted = used = 0
    for t in range(1000):
        dp, dy = np.zeros((n, 2), np.float32), np.zeros((n, 2), np.float32)
        bt = np.zeros((n, 2, 12), np.uint8)
        scripted_actions_rust(env, version, dp, dy, bt)
        used += int(bt[live, :, 11].sum())
        if t % 20 == 0:
            for s in (0, 1):
                ref = scripted_action_for_slot(env, s, cfg)["buttons"] > 0.5
                assert np.array_equal(ref[live], bt[live, s] > 0), f"step {t} slot {s}"
        _, _, term, trunc, _ = env.step({"delta_pitch": dp, "delta_yaw": dy, "buttons": bt.astype(np.float32)})
        done = live & (term | trunc).astype(bool)
        planted += int((env.globals[done, GF["bomb_state"]] >= 3).sum())
        live &= ~done
        if not live.any():
            break
    assert not live.any(), "every round ends (by elimination, the bomb or the clock)"
    assert used > 0 and planted >= n // 4, f"scripted Ts plant in a good share of 1v1 rounds ({planted} of {n})"


def test_plant_rewards_follow_the_live_coefficients() -> None:
    env = make_env(A_SITE, B_SITE)
    for _ in range(STEPS_TO_PLANT - 1):
        step(env, {0: (USE,)})
    step(env, {0: (USE,)})
    assert env.reward_all[0, 0] == pytest.approx(0.75), "the planter: ego_plant"
    assert env.reward_all[0, 1] == pytest.approx(-0.25), "the CT: opp_plant"

