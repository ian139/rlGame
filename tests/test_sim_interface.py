"""The interface between the sim agent and the live perception model (docs/sim_live_interface.md)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("cs2rl_sim_core", reason="build rust/cs2sim_core with `maturin develop --release`")

from cs2rl.sim.assets import resolve_collision_path  # noqa: E402
from cs2rl.sim.env import GF, PF, FastSimConfig, FastSimVecEnv  # noqa: E402

pytestmark = pytest.mark.skipif(not resolve_collision_path().is_file(), reason="Dust2 collision mesh is not on this machine")


def test_visible_points_batch_matches_the_executors_aim_points() -> None:
    """`SimCore.visible_points` (the perception labels' aim point) is the rule the executor aims by."""
    from cs2rl.sim.scenarios import EVAL_V2_SCENARIOS

    params = {("sim", "obs_live_compat"): 1.0, ("sim", "spawn_jitter_pos"): 200.0}
    env = FastSimVecEnv(FastSimConfig(num_envs=256, scenarios=EVAL_V2_SCENARIOS, obs_mode="legal", seed=5, retakes_as_elimination=True, params=params))
    env.reset(5)
    core = env.core
    stand, duck_eye = core.get_param("move", "stand_eye"), core.get_param("move", "duck_eye")
    aim = np.zeros((env.num_envs, env.max_players, 3), np.float32)
    core.ego_aim_points(aim, 0, 0)
    ego = env.players[:, 0]
    eye = ego[:, PF["pos"] : PF["pos"] + 3] + np.stack([0 * ego[:, 0], 0 * ego[:, 0], stand + (duck_eye - stand) * ego[:, PF["duck"]]], 1)
    checked = 0
    for j in range(1, env.max_players):
        q = env.players[:, j]
        enemy = (q[:, PF["active"]] > 0) & (q[:, PF["alive"]] > 0) & (q[:, PF["team"]] != ego[:, PF["team"]])
        out = np.zeros((env.num_envs, 3), np.float32)
        core.visible_points(np.ascontiguousarray(eye, np.float32), np.ascontiguousarray(q[:, PF["pos"] : PF["pos"] + 3]), np.ascontiguousarray(q[:, PF["duck"]]), out)
        ref = aim[:, j]
        assert np.array_equal(np.isnan(out[enemy, 0]), np.isnan(ref[enemy, 0]))
        both = enemy & ~np.isnan(ref[:, 0])
        assert np.allclose(out[both], ref[both], atol=1e-3)
        checked += int(both.sum())
    assert checked > 20


# ----------------------------------------------------------------------------- schema 7

def _env(perceive: bool, seed: int = 3, **perc) -> FastSimVecEnv:
    from cs2rl.sim.scenarios import EVAL_V2_SCENARIOS

    duels = tuple(s for s in EVAL_V2_SCENARIOS if s.kind == "duel")
    params = {("sim", "obs_live_compat"): 1.0, ("sim", "obs_nav_hint"): 2.0, ("sim", "obs_aim_hint"): 2.0, ("sim", "spawn_jitter_pos"): 150.0,
              ("sim", "spawn_jitter_yaw"): 60.0, ("sim", "perceive"): float(perceive), ("sim", "radar_dropout"): 1.0}  # fmt: skip
    params.update({("sim", f"perc_{k}"): float(v) for k, v in perc.items()})
    env = FastSimVecEnv(FastSimConfig(num_envs=512, scenarios=duels, obs_mode="legal", seed=seed, params=params))
    env.reset(seed)
    return env


def _blocks(env: FastSimVecEnv) -> np.ndarray:
    import cs2rl_sim_core as core

    n = env.max_players - 1
    return env.obs_all[:, 0, core.OBS_SELF : core.OBS_SELF + n * core.OBS_OTHER].reshape(env.num_envs, n, core.OBS_OTHER)


def test_perfect_eyes_see_what_the_aim_hint_sees_and_drop_what_live_cannot_supply() -> None:
    import cs2rl_sim_core as core

    ref, per = _env(False), _env(True)
    assert np.array_equal(ref.players, per.players), "same seed, same world"
    rb, pb = _blocks(ref), _blocks(per)
    seen = rb[:, :, 3] > 0  # in own view (aim hint)
    assert seen.any() and (~seen).any()
    assert np.array_equal(pb[:, :, 3] > 0, seen), "perfect eyes perceive exactly the enemies in own view"
    assert np.allclose(pb[seen][:, 13], rb[seen][:, 13], atol=1e-4), "same aim-point yaw hint"
    # Position: the feet estimate is the aim point minus chest height (exact for a chest aim point).
    assert np.median(np.abs(pb[seen][:, 4:7] - rb[seen][:, 4:7]) * np.array([2048, 2048, 512])) < 20.0
    assert np.all(pb[:, :, 11:13] == 0.0) and np.all(pb[:, :, 16:19] == 0.0), "no enemy facing, no sound memory"
    n = per.max_players - 1
    sound = per.obs_all[:, 0, core.OBS_SELF + n * core.OBS_OTHER :][:, : core.OBS_SOUND]
    assert np.all(sound == 0.0)
    view = np.zeros((per.num_envs, per.max_players), np.int64)
    per.core.in_view_counts(per.players, view)
    assert np.array_equal(view[:, 0], seen.sum(axis=1)), "decision-point input is the perceived count"


def test_missed_detections_blind_the_executor_and_delay_shifts_by_one_step() -> None:
    from cs2rl.sim.scripted_teacher import scripted_actions_rust

    blind = _env(True, miss=1.0)
    assert np.all(_blocks(blind)[:, :, 3] == 0.0)
    version = np.zeros((blind.num_envs, blind.max_players), np.uint8)
    version[:, 0] = 5
    dp, dy = np.zeros(version.shape, np.float32), np.zeros(version.shape, np.float32)
    bt = np.zeros((*version.shape, 12), np.uint8)
    scripted_actions_rust(blind, version, dp, dy, bt)
    assert bt[:, 0, 7].sum() == 0, "an executor that perceives nobody never fires"
    late = _env(True, delay=1)
    assert np.all(_blocks(late)[:, :, 3] == 0.0), "with a one-step delay nothing is perceived at the first step"
    z = np.zeros(late.num_envs, np.float32)
    late.step({"delta_pitch": z, "delta_yaw": z, "buttons": np.zeros((late.num_envs, 12), np.float32)})
    assert (_blocks(late)[:, :, 3] > 0).any(), "the first step's detections arrive one step later"


def test_false_positives_are_assigned_to_an_enemy_slot() -> None:
    env = _env(True, miss=1.0, fp_rate=1.0)
    b = _blocks(env)
    assert np.all((b[:, :, 3] > 0).sum(axis=1) == 1), "one phantom detection per env, taken by a free enemy slot"


def test_schema_7_fingerprint_refuses_schema_5() -> None:
    from cs2rl.sim.fingerprint import compute_fingerprint, fingerprint_mismatch

    a = compute_fingerprint(6, nav_hint=2, aim_hint=2)
    b = compute_fingerprint(6, nav_hint=2, aim_hint=2, perceive=True)
    assert b["schema"] == 7 and fingerprint_mismatch(a, b) is not None


def live_inputs(env: FastSimVecEnv) -> tuple[np.ndarray, ...]:
    """What the live glue passes `observe_detections`, built from a sim state with perfect eyes:
    the game vector (players rows), meta, the ego's detections (aim-point offsets from the
    crosshair, distance, height, confidence), the radar's spotted masks, the bomb state."""
    import cs2rl_sim_core as core

    b, p = env.num_envs, env.max_players
    stand, duck_eye = env.core.get_param("move", "stand_eye"), env.core.get_param("move", "duck_eye")
    ego = env.players[:, 0]
    eye = (ego[:, PF["pos"] : PF["pos"] + 3] + np.stack([0 * ego[:, 0], 0 * ego[:, 0], stand + (duck_eye - stand) * ego[:, PF["duck"]]], 1)).astype(np.float32)
    dets = np.full((b, core.MAX_DETS, 5), np.nan, np.float32)
    count = np.zeros(b, np.int64)
    for j in range(1, p):
        q = env.players[:, j]
        enemy = (q[:, PF["active"]] > 0) & (q[:, PF["alive"]] > 0) & (q[:, PF["team"]] != ego[:, PF["team"]])
        aim = np.zeros((b, 3), np.float32)
        env.core.visible_points(eye, np.ascontiguousarray(q[:, PF["pos"] : PF["pos"] + 3]), np.ascontiguousarray(q[:, PF["duck"]]), aim)
        to = aim - eye
        yaw = (np.degrees(np.arctan2(to[:, 1], to[:, 0])) - ego[:, PF["yaw"]] + 180.0) % 360.0 - 180.0
        pitch = -np.degrees(np.arctan2(to[:, 2], np.hypot(to[:, 0], to[:, 1]))) - ego[:, PF["pitch"]]
        dist = np.linalg.norm(to, axis=1)
        ok = enemy & np.isfinite(aim[:, 0]) & (np.abs(yaw) <= 53.13) & (np.abs(pitch) <= 36.87) & (dist <= 5000.0) & (count < core.MAX_DETS)
        for i in np.flatnonzero(ok):
            dets[i, count[i]] = (yaw[i], pitch[i], dist[i], to[i, 2], 1.0)
            count[i] += 1
    masks = np.zeros((b, p, 2), np.int32)
    env.core.visibility_masks(masks)
    # The radar: spotted-by bits of the ego's team only (as the glue builds it).
    team = env.players[:, :, PF["team"]]
    mates = sum(((team[:, i] == ego[:, PF["team"]]) & (env.players[:, i, PF["active"]] > 0)).astype(np.int64) << i for i in range(p))
    spotted = (masks[:, :, 1].astype(np.int64) & mates[:, None]).astype(np.uint32)
    meta = np.stack([env.globals[:, 1], env.globals[:, 6], (env.globals[:, 1] == 0).astype(np.float32)], 1).astype(np.float32)
    # The bomb row as the glue builds it from the plugin: state, carrier slot, position, site,
    # seconds since the plant, whether this player's radar shows it (never for CTs in schema 7).
    g = env.globals
    bomb = np.stack([g[:, GF["bomb_state"]], g[:, GF["bomb_carrier"]], g[:, GF["bomb_pos"]], g[:, GF["bomb_pos"] + 1], g[:, GF["bomb_pos"] + 2],
                     g[:, GF["bomb_site"]], g[:, GF["bomb_time"]], 0 * g[:, 0]], 1).astype(np.float32)  # fmt: skip
    return env.players.copy(), meta, dets, spotted, bomb


def episode_spawns(env: FastSimVecEnv, b: int) -> tuple[int, int, np.ndarray]:
    """(ego team, step limit, spawn rows [n, 8]) of env `b`'s scenario, as `set_episode_scenario` takes them."""
    from cs2rl.sim.env import GF, TEAM_NUM, WEAPON_ITEM_IDS

    sc = env.scenarios[int(env.globals[b, GF["scenario"]])]
    rows = [(TEAM_NUM[sp.team], *sp.pos, sp.yaw, sp.pitch, WEAPON_ITEM_IDS[sp.weapon], sp.health) for sp in env._slot_order(sc)]
    return TEAM_NUM[sc.ego_team], sc.max_steps, np.array(rows, np.float32)


def test_observe_detections_reproduces_the_sims_own_schema_7_observation() -> None:
    """The live entry point, fed what the glue will feed it, gives the ego the observation the
    brain trained on (perfect eyes, radar on, first step of the round). The live core knows
    only a placeholder scenario until `set_episode_scenario` gives each env its episode's
    spawns (which the nav hint's fallback goals use). Template for the glue's own test:
    replace the detections with the perception model's."""
    from cs2rl.sim.scenarios import EVAL_V2_SCENARIOS

    sim = _env(True)
    sim.core.set_param("sim", "radar_dropout", 0.0)
    sim.reset(3)
    placeholder = tuple(s for s in EVAL_V2_SCENARIOS if s.kind == "duel")[:1]
    params = {("sim", "obs_live_compat"): 1.0, ("sim", "obs_nav_hint"): 2.0, ("sim", "obs_aim_hint"): 2.0, ("sim", "perceive"): 1.0}
    live = FastSimVecEnv(FastSimConfig(num_envs=sim.num_envs, scenarios=placeholder, obs_mode="legal", seed=0, params=params))
    for b in range(sim.num_envs):
        live.core.set_episode_scenario(b, *episode_spawns(sim, b))
    obs = np.zeros_like(live.obs_all)
    live.core.observe_detections(*live_inputs(sim), obs)
    assert np.allclose(obs[:, 0], sim.obs_all[:, 0], atol=2e-3), np.abs(obs[:, 0] - sim.obs_all[:, 0]).max()
    assert (_blocks(sim)[:, :, 3] > 0).any(), "some enemies were in view"


def _static_env(**perc) -> FastSimVecEnv:
    """Ego and a frozen, non-shooting bot facing each other across A long, so the bot stays in view."""
    from cs2rl.live.scenarios import CombatScenario, SpawnPoint

    sc = CombatScenario(
        name="perc_static", kind="duel", map_name="de_dust2", ego_team="CT", max_steps=4000,
        spawns=(SpawnPoint("CT", (1420.0, 1280.0, -4.0), yaw=-105.0, weapon="weapon_m4a1"), SpawnPoint("T", (1300.0, 860.0, 6.0), yaw=75.0, weapon="weapon_ak47")),
    )  # fmt: skip
    params = {("sim", "obs_live_compat"): 1.0, ("sim", "obs_nav_hint"): 2.0, ("sim", "obs_aim_hint"): 2.0, ("sim", "perceive"): 1.0,
              ("sim", "radar_dropout"): 1.0, ("bot", "move_mode"): 0.0, ("bot", "reaction_time"): 1e9}  # fmt: skip
    params.update({("sim", f"perc_{k}"): float(v) for k, v in perc.items()})
    env = FastSimVecEnv(FastSimConfig(num_envs=512, scenarios=(sc,), obs_mode="legal", seed=4, auto_reset=False, params=params))
    env.reset(4)
    return env


def _seen_series(env: FastSimVecEnv, steps: int = 64) -> np.ndarray:
    z = np.zeros(env.num_envs, np.float32)
    out = []
    for _ in range(steps):
        out.append((_blocks(env)[:, :, 3] > 0).sum(axis=1))
        env.step({"delta_pitch": z, "delta_yaw": z, "buttons": np.zeros((env.num_envs, 12), np.float32)})
    return np.stack(out, 1)  # [B, T] detections per step


def test_misses_follow_the_two_state_chain() -> None:
    truth = _seen_series(_static_env())
    assert truth.min() == 1, "the frozen bot stays in view"
    seen = _seen_series(_static_env(miss=0.18, miss_run=0.83)) > 0
    prev, nxt = seen[:, :-1], seen[:, 1:]
    p_mm = float((~nxt & ~prev).sum() / (~prev).sum())
    p_dm = float((~nxt & prev).sum() / prev.sum())
    assert abs(p_mm - 0.83) < 0.02 and abs(p_dm - 0.18) < 0.02, (p_mm, p_dm)
    assert abs(float((~seen).mean()) - 0.18 / (0.18 + 0.17)) < 0.03, "long-run miss rate of the chain"


def test_false_positives_persist_for_the_set_number_of_steps() -> None:
    fp = _seen_series(_static_env(miss=1.0, fp_rate=0.3, fp_keep=0.5)) > 0
    runs = []
    for row in fp:
        n = 0
        for v in row:
            if v:
                n += 1
            elif n:
                runs.append(n)
                n = 0
    # A step with a phantom continues the run if it persists (0.5) or a new one starts (0.3):
    # mean run length 1 / (1 - (0.5 + 0.5 * 0.3)).
    assert abs(np.mean(runs) - 1.0 / (1.0 - 0.65)) < 0.2, np.mean(runs)


def test_plausibility_check_drops_detections_behind_walls_and_keeps_real_ones() -> None:
    blips = _seen_series(_static_env(miss=1.0, fp_rate=1.0), steps=32).sum()
    kept = _seen_series(_static_env(miss=1.0, fp_rate=1.0, los_frac=0.6), steps=32).sum()
    assert kept < 0.8 * blips, (kept, blips)
    real = _seen_series(_static_env(los_frac=0.6, dist_sd=0.12), steps=32)
    assert real.min() == 1, "a real enemy in clear sight is never dropped"


def test_tracked_hold_keeps_a_missed_enemy_as_the_executors_target() -> None:
    """With `perc_track_hold`, an enemy detected a moment ago still counts for the re-decision
    trigger (and the executor's targets) on a step its detection is missed."""
    blink = _static_env(miss=0.18, miss_run=0.83)
    held = _static_env(miss=0.18, miss_run=0.83, track_hold=0.4)
    z = np.zeros(blink.num_envs, np.float32)
    zero_b = np.zeros((blink.num_envs, 12), np.float32)
    counts = {"blink": [], "held": []}
    for _ in range(48):
        for name, env in (("blink", blink), ("held", held)):
            c = np.zeros((env.num_envs, env.max_players), np.int64)
            env.core.in_view_counts(env.players, c)
            counts[name].append(c[:, 0])
            env.step({"delta_pitch": z, "delta_yaw": z, "buttons": zero_b})
    b, h = np.stack(counts["blink"]), np.stack(counts["held"])
    assert (h >= b).all() and h.mean() > b.mean() + 0.2, (b.mean(), h.mean())


def test_ego_only_errors_leave_the_other_players_perfect() -> None:
    env = _env(True, miss=1.0, ego_only=1)
    assert np.all(_blocks(env)[:, :, 3] == 0.0), "the ego (slot 0) misses everything"
    view = np.zeros((env.num_envs, env.max_players), np.int64)
    env.core.in_view_counts(env.players, view)
    ref = _env(True)
    ref_view = np.zeros_like(view)
    ref.core.in_view_counts(ref.players, ref_view)
    assert view[:, 0].sum() == 0 and np.array_equal(view[:, 1:], ref_view[:, 1:]), "the others perceive perfectly"


def test_observe_detections_reproduces_the_bomb_observation_while_planting_and_after() -> None:
    """Bomb variant of the round trip: a T carrier plants on A (bomb rules + schema 7 + the
    objective block); mid-plant and after the plant, the live entry point fed the glue's inputs
    (players rows incl. own plant progress, the bomb row, the episode's scenario) gives the ego
    the sim's own observation."""
    from cs2rl.live.scenarios import CombatScenario, SpawnPoint
    from cs2rl.sim.scenarios import EVAL_V2_SCENARIOS

    sc = CombatScenario(
        name="bomb_rt", kind="duel", map_name="de_dust2", ego_team="T", max_steps=2000,
        spawns=(SpawnPoint("T", (1112.0, 2480.0, 97.0), yaw=0.0, weapon="weapon_ak47", has_bomb=True), SpawnPoint("CT", (-1536.0, 2680.0, 1.0), yaw=0.0, weapon="weapon_m4a1")),
    )  # fmt: skip
    params = {("sim", "obs_live_compat"): 1.0, ("sim", "obs_nav_hint"): 2.0, ("sim", "obs_aim_hint"): 2.0, ("sim", "perceive"): 1.0, ("sim", "radar_dropout"): 0.0,
              ("sim", "bomb"): 1.0, ("sim", "obs_bomb"): 1.0, ("sim", "terminate_on_ego_death"): 0.0}  # fmt: skip
    sim = FastSimVecEnv(FastSimConfig(num_envs=1, scenarios=(sc,), obs_mode="legal", seed=0, auto_reset=False, params=params))
    sim.set_controlled_slots([0, 1])
    sim.reset(0)
    placeholder = tuple(s for s in EVAL_V2_SCENARIOS if s.kind == "duel")[:1]
    live = FastSimVecEnv(FastSimConfig(num_envs=1, scenarios=placeholder, obs_mode="legal", seed=0, params=params))
    live.core.set_episode_scenario(0, *episode_spawns(sim, 0), carrier=0)
    z = np.zeros((1, 2), np.float32)
    buttons = np.zeros((1, 2, 12), np.float32)
    buttons[0, 0, 11] = 1.0  # the carrier holds use
    checked = []
    for t in range(70):
        sim.step({"delta_pitch": z, "delta_yaw": z, "buttons": buttons})
        if t in (20, 65):
            obs = np.zeros_like(live.obs_all)
            live.core.observe_detections(*live_inputs(sim), obs)
            assert np.allclose(obs[:, 0], sim.obs_all[:, 0], atol=2e-3), (t, np.abs(obs[:, 0] - sim.obs_all[:, 0]).max())
            checked.append(int(sim.globals[0, GF["bomb_state"]]))
    assert checked == [1, 3], "compared mid-plant (carried, progress > 0) and after the plant"
