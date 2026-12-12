"""Miss-run and false-positive persistence statistics of the perception evaluation."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "train_perception", Path(__file__).resolve().parents[1] / "scripts" / "train_perception.py"
)
tp = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(tp)


def test_runs() -> None:
    assert tp._runs([True, True, False, True, False, False, False]) == ([2, 1], [1, 3])
    assert tp._runs([]) == ([], [])


def test_temporal_stats_miss_runs_and_fp_chains() -> None:
    # One track: detected, miss, miss, miss, detected (t 0-4), then a gap, then a lone miss at t 9.
    tracks = {(0, 3): [(0, True), (1, False), (2, False), (3, False), (4, True), (9, False)]}
    # False positives: a 3-frame chain at about the same place (t 2-4), a one-frame blip at t 4 far away,
    # and a lone one at t 7 (gap at 5-6 ends the chain).
    fps = {0: {2: [(10.0, 0.0)], 3: [(10.5, 0.2)], 4: [(10.8, 0.1), (-30.0, 5.0)], 7: [(10.9, 0.0)]}}
    r = tp.temporal_stats(tracks, fps)
    assert r["miss_runs"]["n"] == 2 and r["miss_runs"]["hist"]["3-4"] == 1 and r["miss_runs"]["hist"]["1"] == 1
    assert r["detection_runs"]["n"] == 2
    # Transitions inside the contiguous segment: D->M, M->M, M->M, M->D.
    assert r["p_miss_given_prev_miss"] == pytest.approx(2 / 3)
    assert r["p_miss_given_prev_detected"] == pytest.approx(1.0)
    assert sorted(r["fp_chain_lengths"]["hist"].items()) == sorted({"1": 2, "2": 0, "3-4": 1, "5-8": 0, "9-16": 0, "17+": 0}.items())
