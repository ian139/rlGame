"""Validation harness: identity control, non-vacuous failure modes, bound evaluation."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("cs2rl_sim_core", reason="build rust/cs2sim_core with `maturin develop --release`")

from cs2rl.live.scenarios import SCENARIO_BY_NAME  # noqa: E402
from cs2rl.sim.assets import resolve_collision_path  # noqa: E402
from cs2rl.sim.env import FastSimConfig, FastSimVecEnv  # noqa: E402
from cs2rl.sim.validate import (  # noqa: E402
    BOUNDS,
    MovementWindows,
    check_bounds,
    damage_errors,
    los_positive_agreement,
    movement_errors,
    replay_windows,
)

pytestmark = pytest.mark.skipif(
    not resolve_collision_path().is_file(), reason="Dust2 collision mesh is not on this machine"
)


def _windows(env: FastSimVecEnv, n: int = 64, h: int = 64) -> MovementWindows:
    """Windows whose 'recorded' trajectory is the sim's own replay of random inputs."""
    rng = np.random.default_rng(0)
    spawn = np.array(SCENARIO_BY_NAME["dust2_close_a_long_duel_t"].spawns[0].pos, dtype=np.float32)
    buttons = np.zeros((n, h, 12), dtype=np.uint8)
    buttons[:, :, 0] = 1
    buttons[:, :, 3] = rng.random((n, 1)) < 0.5
    buttons[:, 20:24, 4] = rng.random((n, 1)) < 0.5
    w = MovementWindows(
        pos0=np.tile(spawn - [0, 0, 5], (n, 1)).astype(np.float32),
        vel0=np.zeros((n, 3), np.float32),
        duck0=np.zeros(n, np.float32),
        grounded0=np.ones(n, np.uint8),
        jump_held0=np.zeros(n, np.uint8),
        max_speed=np.full(n, 215.0, np.float32),
        yaw=np.repeat(rng.uniform(40, 100, (n, 1)), h, axis=1).astype(np.float32),
        buttons=buttons,
        true_pos=np.zeros((n, h, 3), np.float32),
        true_vel=np.zeros((n, h, 3), np.float32),
        stratum=np.full(n, 4, np.uint8),
    )
    pos, vel = replay_windows(env, w)
    return MovementWindows(**{**w.__dict__, "true_pos": pos, "true_vel": vel})


def test_sim_replayed_against_itself_has_zero_error_and_a_changed_constant_does_not() -> None:
    env = FastSimVecEnv(FastSimConfig(num_envs=1))
    w = _windows(env)
    assert np.linalg.norm(w.true_pos[:, -1] - w.pos0, axis=1).min() > 100.0  # the players really ran
    same = movement_errors(env, w)
    assert same["windows"] == 64
    assert all(same["horizons"][h]["pos_err_p90"] == 0.0 for h in (4, 16, 64))
    assert same["horizons"][64]["baseline_pos_err_median"] > 50.0
    env.core.set_param("move", "friction", 4.0)
    changed = movement_errors(env, w)
    assert changed["horizons"][64]["pos_err_median"] > 1.0


def test_checks_raise_on_empty_samples() -> None:
    env = FastSimVecEnv(FastSimConfig(num_envs=1))
    empty = {
        k: np.zeros(0, dtype=t)
        for k, t in dict(split="<U7", attacker_weapon_id=int, same_tick_hits=int, killed=bool, distance_units=float, penetrated_known=bool).items()
    }
    with pytest.raises(ValueError, match="no damage rows"):
        damage_errors(env, empty, "heldout")
    with pytest.raises(ValueError, match="no strict line-of-sight"):
        los_positive_agreement(env, empty, "heldout")


def test_bounds_are_evaluated_in_the_right_direction() -> None:
    mv = {h: {"pos_err_median": 1.0, "pos_err_p90": 2.0, "speed_err_median": 1.0, "speed_err_p90": 2.0} for h in (4, 16, 64)}
    good = {"within_1_rate_vs_event": 1.0, "exact_rate_vs_event": 1.0, "armor_exact_rate": 1.0}
    fire = [{"weapon_id": 7, "sim_interval_ticks_bounds": [6.3, 6.5], "true_interval_ticks": 6.4, "sim_refill_after_empty_ticks_bounds": [72, 80], "true_refill_after_reload_start_ticks": 70, "cycle_ticks": 6.4}]
    report = {"movement": {"horizons": mv}, "damage": {"clean": good}, "los": {"clear_rate_any_path": 1.0}, "fire": fire}
    rows = check_bounds(report)
    assert len(rows) == 12 and all(r["met"] for r in rows)
    assert {r["check"].split("[")[0] for r in rows} == set(BOUNDS)
    mv[16]["pos_err_median"] = BOUNDS["move_pos_err_median_16t"][0] + 0.01
    report["damage"]["clean"] = {**good, "exact_rate_vs_event": BOUNDS["damage_exact_rate"][0] - 0.01}
    fire[0]["true_interval_ticks"] = 7.0
    failed = {r["check"] for r in check_bounds(report) if not r["met"]}
    assert failed == {"move_pos_err_median_16t", "damage_exact_rate", "fire_interval_rel_err[w7]"}
