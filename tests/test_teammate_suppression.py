"""Offline teammate-suppression check (`scripts/eval_teammate_suppression.py`) on a synthetic dump."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

core = pytest.importorskip("cs2rl_sim_core", reason="build rust/cs2sim_core with `maturin develop --release`")
if not hasattr(core, "on_teammate_batch"):
    pytest.skip("this cs2rl_sim_core build has no on_teammate_batch", allow_module_level=True)

_SPEC = importlib.util.spec_from_file_location("ets", Path(__file__).parents[1] / "scripts" / "eval_teammate_suppression.py")
ets = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ets)


def test_teammate_false_alarm_is_dropped_and_the_enemy_kept(tmp_path, monkeypatch) -> None:
    f, p = 2, 10
    feet = np.full((f, p, 3), np.nan, np.float32)
    team, alive, is_self = np.zeros((f, p), np.uint8), np.zeros((f, p), bool), np.zeros((f, p), bool)
    for k in range(f):
        feet[k, 0] = (0, 0, 0)  # self, eye at 64 looking along +x
        feet[k, 1] = (500, 0, 0)  # teammate straight ahead
        feet[k, 5] = (800, 300, 0)  # enemy
        team[k, :5], team[k, 5:] = 3, 2
        alive[k, [0, 1, 5]] = True
        is_self[k, 0] = True
    det = np.full((f, 5, 4), np.nan, np.float32)
    det[0, 0] = (0.9, 0.0, np.degrees(np.arctan2(18, 500)), 600.0)  # frame 0: on the mate, 20% long
    eyaw = np.degrees(np.arctan2(300, 800))
    det[1, 0] = (0.9, eyaw, 2.0, 850.0)  # frame 1: on the enemy (+ left yaw, mate is at yaw 0)
    enemy_pos = np.zeros((f, p), bool)
    enemy_pos[1, 5] = True
    mate_in_view = np.zeros((f, p), bool)
    mate_in_view[:, 1] = True
    aim_yaw, aim_pitch = np.zeros((f, p), np.float32), np.zeros((f, p), np.float32)
    aim_yaw[1, 5], aim_pitch[1, 5] = eyaw, 2.0
    np.savez(tmp_path / "d.npz", det=det, eye=np.tile(np.array([0, 0, 64], np.float32), (f, 1)),
             view=np.zeros((f, 2), np.float32), feet=feet, duck=np.zeros((f, p), np.float16), team=team, alive=alive,
             is_self=is_self, enemy_pos=enemy_pos, mate_in_view=mate_in_view, aim_yaw=aim_yaw, aim_pitch=aim_pitch,
             aim_dist=np.zeros((f, p), np.float32))  # fmt: skip
    out = tmp_path / "r.json"
    monkeypatch.setattr("sys.argv", ["x", "--dump", str(tmp_path / "d.npz"), "--degs", "1.5", "--thresholds", "0.3", "--out", str(out)])
    assert ets.main() == 0
    (row,) = json.loads(out.read_text())["rows"]
    assert row["fa_teammate_only"] == [1.0, 0.0]
    assert row["hit_enemy_frames"] == [1.0, 1.0] and row["enemy_dets"] == 1 and row["enemy_dets_dropped"] == 0.0
