"""Observation fingerprint: stable for one install, sensitive to anything that changes the observation."""

from __future__ import annotations

import numpy as np
import pytest
import torch

pytest.importorskip("cs2rl_sim_core", reason="build rust/cs2sim_core with `maturin develop --release`")

from cs2rl.sim.assets import load_collision_mesh, resolve_collision_path  # noqa: E402
from cs2rl.sim.fingerprint import TOLERANCE, compute_fingerprint, describe, fingerprint_mismatch  # noqa: E402
from cs2rl.sim.live_teacher import SimTeacherPolicy  # noqa: E402

pytestmark = pytest.mark.skipif(
    not resolve_collision_path().is_file(), reason="Dust2 collision mesh is not on this machine"
)


def _checkpoint(path, fp, obs_dim):
    net = torch.nn.Sequential()
    state = {
        "trunk.0.weight": torch.zeros(8, obs_dim), "trunk.0.bias": torch.zeros(8),
        "trunk.2.weight": torch.zeros(8, 8), "trunk.2.bias": torch.zeros(8),
        "trunk.4.weight": torch.zeros(8, 8), "trunk.4.bias": torch.zeros(8),
        "pitch.weight": torch.zeros(65, 8), "pitch.bias": torch.zeros(65),
        "yaw.weight": torch.zeros(65, 8), "yaw.bias": torch.zeros(65),
        "buttons.weight": torch.zeros(9, 8), "buttons.bias": torch.zeros(9),
    }  # fmt: skip
    del net
    ckpt = {"policy": state, "obs_dim": obs_dim, "update": 0}
    if fp is not None:
        ckpt["obs_fingerprint"] = fp
    torch.save(ckpt, path)
    return path


def test_fingerprint_is_stable_and_exercises_the_observation() -> None:
    a = compute_fingerprint(6)
    b = compute_fingerprint(6)
    assert fingerprint_mismatch(a, b) is None and describe(a) == describe(b)
    probe = a["probe"]
    assert probe.shape == (10, 6, a["layout"]["obs_dim"]) and a["layout"]["obs_dim"] == 24 + 5 * 20 + 48
    other = probe[:, 0, 24 : 24 + 5 * 20].reshape(10, 5, 20)
    # The probe reaches the rule-dependent features: an enemy seen and one not, last-seen memory
    # ageing, a heard enemy, a sound cue, a death.
    assert other[:, :, 3].max() == 1.0 and other[:, 2:, 3].min() == 0.0
    assert other[:, :, 14].max() > 0.0 and (other[:, :, 19] == 0.0).any() and probe[:, 0, -48:].max() == 1.0
    assert (other[:, :, 2] == 0.0).any()


def test_fingerprint_changes_with_rules_layout_mode_and_mesh() -> None:
    base = compute_fingerprint(6)
    assert fingerprint_mismatch(base, compute_fingerprint(4)).startswith("layout")  # obs_dim differs
    assert "obs_mode" in fingerprint_mismatch(base, compute_fingerprint(6, "privileged"))
    assert "live_compat" in fingerprint_mismatch(base, compute_fingerprint(6, "legal", False))
    # A different map changes what is seen: with every wall removed from sight (vision bit
    # cleared on all triangles) the probe's visibility features change, though the triangle count does not.
    mesh = load_collision_mesh()
    open_map = type(mesh)(triangles=mesh.triangles, flags=(mesh.flags & 3).astype(np.uint8), source="no vision blockers")
    other = compute_fingerprint(6, mesh=open_map)
    assert other["mesh_triangles"] == base["mesh_triangles"]
    assert "observation probe differs" in fingerprint_mismatch(base, other)
    changed = dict(base, probe=base["probe"] + np.where(np.arange(base["probe"].shape[-1]) == 27, 5 * TOLERANCE, 0.0))
    msg = fingerprint_mismatch(base, changed)
    assert msg is not None and "feature indices [27]" in msg
    assert fingerprint_mismatch(base, dict(base, probe=base["probe"] + TOLERANCE / 4)) is None  # float noise passes
    assert fingerprint_mismatch(base, dict(base, schema=base["schema"] + 1)).startswith("schema")


def test_live_policy_refuses_a_checkpoint_from_a_different_observation(tmp_path) -> None:
    fp = compute_fingerprint(2)
    obs_dim = fp["layout"]["obs_dim"]
    good = SimTeacherPolicy(_checkpoint(tmp_path / "good.pt", fp, obs_dim), num_envs=1)
    assert good.fingerprint == describe(fp)
    skewed = dict(fp, probe=fp["probe"] * 1.05)
    with pytest.raises(ValueError, match="different observation"):
        SimTeacherPolicy(_checkpoint(tmp_path / "skewed.pt", skewed, obs_dim), num_envs=1)
    with pytest.raises(ValueError, match="no observation fingerprint"):
        SimTeacherPolicy(_checkpoint(tmp_path / "bare.pt", None, obs_dim), num_envs=1)
    assert SimTeacherPolicy(tmp_path / "bare.pt", num_envs=1, allow_unverified=True).fingerprint is None


def test_nav_hint_schema_does_not_load_against_the_plain_one() -> None:
    """Schema 4 puts a walking hint where schema 3 has inaccuracy and punch: the two must never mix."""
    from cs2rl.sim.fingerprint import compute_fingerprint, describe, fingerprint_mismatch

    plain, hint = compute_fingerprint(4), compute_fingerprint(4, nav_hint=2)
    assert plain["schema"] == 3 and hint["schema"] == 4
    assert "schema" in fingerprint_mismatch(plain, hint) and "schema" in fingerprint_mismatch(hint, plain)
    assert fingerprint_mismatch(hint, compute_fingerprint(4, nav_hint=2)) is None
    assert describe(plain) != describe(hint)
    # The hint really is in the probe: own features 18, 20, 21 are zero without it.
    assert np.abs(plain["probe"][..., [18, 20, 21]]).max() == 0.0
    assert np.abs(hint["probe"][..., [18, 20, 21]]).max() > 0.5
