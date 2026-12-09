"""Live-snapshot observation bridge: it must reproduce the simulator's own observation."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("cs2rl_sim_core", reason="build rust/cs2sim_core with `maturin develop --release`")

from cs2rl.sim.assets import resolve_collision_path  # noqa: E402
from cs2rl.sim.bridge import LiveObsBridge  # noqa: E402
from cs2rl.sim.env import GF, FastSimConfig, FastSimVecEnv  # noqa: E402

pytestmark = pytest.mark.skipif(
    not resolve_collision_path().is_file(), reason="Dust2 collision mesh is not on this machine"
)


def rollout_feature_gaps(scenario_names: tuple[str, ...], obs_mode: str, steps: int, n: int = 8, seed: int = 3):
    """Per-feature |sim obs - bridge obs| over a rollout where every state goes through a live snapshot."""
    cfg = FastSimConfig(
        num_envs=n, scenario_names=scenario_names, obs_mode=obs_mode, auto_reset=False,
        terminate_on_ego_death=False, seed=seed, params={("sim", "obs_live_compat"): 1},
    )  # fmt: skip
    env = FastSimVecEnv(cfg)
    env.set_controlled_slots(range(env.max_players))
    bridge = LiveObsBridge(n, env.max_players, obs_mode=obs_mode)
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed)
    gaps = []
    live = np.ones(n, dtype=bool)
    for step in range(steps + 1):
        snaps = [env.to_live_snapshot(b) for b in range(n)]
        got = bridge.observe(snaps, [0] * n, [step] * n, env.globals[:, GF["max_steps"]].astype(int), [step == 0] * n, [range(env.max_players)] * n)
        gaps.append(np.abs(got - obs)[live])
        buttons = (rng.random((n, env.max_players, 12)) < 0.3).astype(np.float32)
        buttons[..., [8, 10, 11]] = 0
        obs, _, term, trunc, _ = env.step(
            {"pitch_bin": rng.integers(30, 35, (n, env.max_players)), "yaw_bin": rng.integers(27, 38, (n, env.max_players)), "buttons": buttons}
        )
        # An env whose ego is dead reports zeros from both paths; stop comparing finished rounds.
        live &= ~(env.globals[:, GF["round_over"]] == 1)
        if not live.any():
            break
    return np.concatenate(gaps), env


@pytest.mark.parametrize("obs_mode", ["legal", "privileged"])
def test_bridge_reproduces_the_sim_observation_from_snapshots(obs_mode: str) -> None:
    gaps, env = rollout_feature_gaps(("dust2_a_long_skirmish_2v2_t", "dust2_mid_cat_skirmish_2v2_t"), obs_mode, steps=120)
    assert len(gaps) > 300 and gaps.shape[1] == env.obs_dim
    worst = gaps.max(axis=0)
    # The only inputs a snapshot lacks are held keys (the walk key gates footstep sound cues).
    sound = slice(env.obs_dim - 48, env.obs_dim)
    core = np.delete(worst, np.r_[sound])
    assert core.max() < 1e-4, f"features {np.flatnonzero(worst > 1e-4).tolist()} differ, worst {worst.max()}"
    assert (gaps[:, sound] > 0).mean() < 0.01


def test_bridge_orders_slots_ego_then_teammates_then_enemies_and_checks_inputs() -> None:
    env = FastSimVecEnv(FastSimConfig(num_envs=1, scenario_names=("dust2_a_long_skirmish_2v2_t",), auto_reset=False))
    env.reset(0)
    snap = env.to_live_snapshot(0)
    bridge = LiveObsBridge(1, 4)
    assert bridge._assign_slots(snap, 0) == [0, 1, 2, 3]
    assert bridge._assign_slots(snap, 1) == [1, 0, 2, 3]
    assert bridge._assign_slots(snap, 3) == [3, 2, 0, 1]
    with pytest.raises(ValueError, match="before an episode"):
        LiveObsBridge(1, 4).observe([snap], [0], [5], [320], [False])
    with pytest.raises(ValueError, match="exceed"):
        LiveObsBridge(1, 2).observe([snap], [0], [0], [320], [True], [range(4)])
    with pytest.raises(ValueError, match="participants"):
        LiveObsBridge(1, 4).observe([snap], [0], [0], [320], [True])
    # Only the named participants take slots: a 1v1 inside a server that holds four players.
    duel = LiveObsBridge(1, 2)
    duel.observe([snap], [0], [0], [320], [True], [[0, 3]])
    assert duel._slots[0] == [0, 3]


def test_envs_stepped_at_different_times_keep_separate_memory() -> None:
    """`observe_subset` on interleaved envs equals each env observed alone, step for step."""
    cfg = FastSimConfig(
        num_envs=2, scenario_names=("dust2_b_tunnels_duel_ct",), obs_mode="legal", auto_reset=False, seed=4,
        params={("sim", "obs_live_compat"): 1},
    )  # fmt: skip
    env = FastSimVecEnv(cfg)
    env.set_controlled_slots([0, 1])
    env.reset(4)
    rng = np.random.default_rng(0)
    together = LiveObsBridge(2, 2)
    alone = [LiveObsBridge(1, 2), LiveObsBridge(1, 2)]
    steps = [0, 0]
    compared = 0
    for t in range(60):
        b = t % 3 % 2  # env 0 is stepped twice as often as env 1
        snap = env.to_live_snapshot(b)
        new = steps[b] == 0
        got = together.observe_subset([b], [snap], [0], [steps[b]], [288], [new], [range(2)])[0]
        want = alone[b].observe([snap], [0], [steps[b]], [288], [new], [range(2)])[0]
        assert np.array_equal(got, want), f"env {b} step {steps[b]}"
        steps[b] += 1
        compared += 1
        buttons = (rng.random((2, 2, 12)) < 0.4).astype(np.float32)
        buttons[..., [8, 10, 11]] = 0
        env.step({"pitch_bin": rng.integers(30, 35, (2, 2)), "yaw_bin": rng.integers(27, 38, (2, 2)), "buttons": buttons})
    assert compared == 60 and steps == [40, 20]
    # The memory features were exercised: the hidden enemy fired and was heard at some point.
    assert together._obs[:, 0, 24 + 19].min() == 0.0
