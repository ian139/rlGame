"""Offline DAgger retraining helpers."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "dagger_offline_train.py"
_SPEC = importlib.util.spec_from_file_location("dagger_offline_train", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mod)


def test_fire_on_target_relabel_keeps_fire_only_on_small_turns() -> None:
    buttons = np.zeros((4, 12), dtype=np.float32)
    buttons[:, 7] = [1.0, 1.0, 1.0, 0.0]
    buttons[:, 0] = 1.0  # forward: must be untouched
    ch = {
        "target_delta_pitch": np.array([0.2, 1.0, 0.0, 0.0], dtype=np.float32),
        "target_delta_yaw": np.array([0.5, 0.9, 4.0, 0.1], dtype=np.float32),
        "target_buttons": buttons,
    }
    out = mod.relabel_fire_on_target(ch, 1.3)
    # turns: 0.54 (keep), 1.35 (drop), 4.0 (drop), 0.1 with no fire label (stays 0)
    np.testing.assert_array_equal(out["target_buttons"][:, 7], [1.0, 0.0, 0.0, 0.0])
    np.testing.assert_array_equal(out["target_buttons"][:, 0], 1.0)
    np.testing.assert_array_equal(ch["target_buttons"][:, 7], [1.0, 1.0, 1.0, 0.0])  # input not mutated


def test_chunk_update_index_from_name() -> None:
    assert mod.chunk_update(Path("chunk_u0073_004211_vis.npz")) == 73
    assert mod.chunk_update(Path("other.npz")) == -1
