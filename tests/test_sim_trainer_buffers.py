"""The trainers must copy observations: the env's observation array is overwritten in place by step."""

from __future__ import annotations

import numpy as np
import pytest
import torch

pytest.importorskip("cs2rl_sim_core", reason="build rust/cs2sim_core with `maturin develop --release`")

from cs2rl.sim.assets import resolve_collision_path  # noqa: E402
from cs2rl.sim.env import FastSimConfig, FastSimVecEnv  # noqa: E402

pytestmark = pytest.mark.skipif(not resolve_collision_path().is_file(), reason="Dust2 collision mesh is not on this machine")


def test_step_overwrites_the_observation_array_and_from_numpy_on_cpu_would_alias_it() -> None:
    env = FastSimVecEnv(FastSimConfig(num_envs=4, scenario_names=("dust2_a_long_skirmish_2v2_t",), obs_mode="legal", seed=1))
    obs, _ = env.reset(1)
    aliased, copied = torch.from_numpy(obs).to("cpu"), torch.tensor(obs, device="cpu")
    before = copied.clone()
    z = np.zeros(4, np.float32)
    buttons = np.zeros((4, 12), np.float32)
    buttons[:, 0] = 1.0
    for _ in range(3):
        nxt, *_ = env.step({"delta_yaw": z + 5.0, "delta_pitch": z, "buttons": buttons})
    assert np.shares_memory(nxt, obs), "the env returns the same array each step (the reason for the copy)"
    assert not torch.equal(aliased, before), "a tensor made with from_numpy(...).to('cpu') changes with the env"
    assert torch.equal(copied, before), "torch.tensor(...) keeps the observation the action was chosen on"


def test_trainers_store_a_copy_of_the_observation() -> None:
    from pathlib import Path

    root = Path(__file__).parents[1] / "scripts"
    for name in ("train_sim_options.py", "train_sim_teacher.py"):
        text = (root / name).read_text()
        assert "obs = torch.tensor(obs_np, device=device)" in text, name
        assert "obs = torch.from_numpy(obs_np).to(device)" not in text, name


def test_checkpoints_are_written_atomically(tmp_path) -> None:
    """A save writes a temporary file and renames it, so a job killed mid-save leaves the old checkpoint readable."""
    from cs2rl.sim.options import atomic_save

    path = tmp_path / "state.pt"
    atomic_save({"a": torch.zeros(3)}, path)
    assert torch.load(path)["a"].shape == (3,)
    assert not (tmp_path / "state.pt.tmp").exists()
    for name in ("train_sim_options.py", "train_sim_teacher.py"):
        from pathlib import Path

        text = (Path(__file__).parents[1] / "scripts" / name).read_text()
        assert "atomic_save(" in text and 'torch.save(\n            {\n                "policy": policy.state_dict(), "opt"' not in text, name
