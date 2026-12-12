"""eval_perception_live: heatmap neighbourhood test and frame-level rates."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

_SPEC = importlib.util.spec_from_file_location("epl", Path(__file__).resolve().parents[1] / "scripts" / "eval_perception_live.py")
epl = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(epl)


def test_on_heatmap_one_cell_neighbourhood() -> None:
    heat = np.zeros((18, 32), np.float32)
    heat[9, 16] = 1.0
    u = np.array([16.5, 17.5, 18.5, 16.5]) / 32  # same cell, right neighbour, two cells right, ...
    v = np.array([9.5, 9.5, 9.5, 11.5]) / 18     # ..., two cells down
    assert epl.on_heatmap(u, v, heat).tolist() == [True, True, False, False]


def test_frame_rates() -> None:
    det = lambda s, u=0.5, v=0.5: {"score": np.array(s, np.float32), "u": np.full(len(s), u), "v": np.full(len(s), v)}
    dets = [det([0.9]), det([]), det([0.25]), det([0.45, 0.3])]
    enemy = np.array([True, True, False, False])
    team = np.array([False, False, True, False])
    heat = np.zeros((4, 18, 32), np.float32)
    heat[0, 9, 16] = 1.0
    r = epl.frame_rates(dets, enemy, team, heat)
    assert r["0.2"]["hit_rate"] == 0.5 and r["0.2"]["false_alarm_rate"] == 1.0
    assert r["0.2"]["false_alarm_rate_teammate_only"] == 1.0 and r["0.2"]["detections_per_neg_frame"] == 1.5
    assert r["0.3"]["false_alarm_rate"] == 0.5 and r["0.3"]["false_alarm_rate_teammate_only"] == 0.0
    assert r["0.2"]["on_heatmap_share"] == 1.0
