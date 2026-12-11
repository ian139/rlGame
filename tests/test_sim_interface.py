"""The interface between the sim agent and the live perception model (docs/sim_live_interface.md)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("cs2rl_sim_core", reason="build rust/cs2sim_core with `maturin develop --release`")

from cs2rl.sim.assets import resolve_collision_path  # noqa: E402
from cs2rl.sim.env import PF, FastSimConfig, FastSimVecEnv  # noqa: E402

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
