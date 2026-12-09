"""Unit tests for interleaved A/B evaluation pairing, drop-cut filtering, and SE math."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from typing import Any

import pytest

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "eval_ab.py"
_SPEC = importlib.util.spec_from_file_location("eval_ab", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
eval_ab = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(eval_ab)


def test_build_interleaved_schedule_alternates_order_and_matches_seeds() -> None:
    sched = eval_ab.build_interleaved_schedule(total_repeats=10, block_repeats=4, base_seed=100)
    assert len(sched) == 3
    assert [b["repeats"] for b in sched] == [4, 4, 2]
    assert [b["order"] for b in sched] == [("A", "B"), ("B", "A"), ("A", "B")]
    assert len({b["seed"] for b in sched}) == 3


def test_paired_ab_cancels_block_drift_and_discards_drop_cuts() -> None:
    # Construct 4 blocks with a massive +40 session drift across blocks, while A is consistently
    # +10 damage better than B on every matched (block, scenario, slot) pair.
    eps_a: list[dict[str, Any]] = []
    eps_b: list[dict[str, Any]] = []
    for blk in range(4):
        drift = blk * 40.0
        for sc in ("sc_1", "sc_2"):
            for rep in range(2):
                base = 20.0 + drift + (5.0 if sc == "sc_2" else 0.0) + rep
                eps_a.append(
                    {
                        "block_idx": blk,
                        "scenario": sc,
                        "kind": "duel",
                        "damage": base + 10.0,
                        "kills": 1,
                        "deaths": 0,
                        "round_won": True,
                        "teamkills": 0,
                        "team_damage": 0.0,
                        "steps": 100,
                    }
                )
                eps_b.append(
                    {
                        "block_idx": blk,
                        "scenario": sc,
                        "kind": "duel",
                        "damage": base,
                        "kills": 0,
                        "deaths": 1,
                        "round_won": False,
                        "teamkills": 0,
                        "team_damage": 0.0,
                        "steps": 100,
                    }
                )

    # Inject one drop-cut episode into A that must be discarded.
    eps_a.append(
        {
            "block_idx": 99,
            "scenario": "sc_1",
            "kind": "duel",
            "damage": 999.0,
            "kills": 5,
            "deaths": 0,
            "round_won": True,
            "dropped": True,
        }
    )

    res = eval_ab.compute_paired_ab(eps_a, eps_b)
    assert res["discarded_a"] == 1
    assert res["discarded_b"] == 0
    assert res["a"]["overall"]["n"] == 16
    assert res["b"]["overall"]["n"] == 16

    # Unpaired SE is huge due to the +40/block drift, while paired diff is exact +10.0 with SE == 0.0.
    assert res["a"]["overall"]["damage_se"] > 10.0
    po = res["paired_overall"]
    assert po["damage"]["n_pairs"] == 16
    assert po["damage"]["diff"] == pytest.approx(10.0, abs=1e-9)
    assert po["damage"]["se"] == pytest.approx(0.0, abs=1e-9)
    assert po["kills"]["diff"] == pytest.approx(1.0, abs=1e-9)
    assert po["win_welch"]["diff"] == pytest.approx(1.0, abs=1e-9)
    assert set(res["paired_per_scenario"].keys()) == {"sc_1", "sc_2"}


def test_paired_se_exact_formula() -> None:
    # Paired differences: [2, 4, 6, 8] -> mean=5.0, sample std=sqrt(20/3), SE=sqrt(5/3)
    diffs = [2.0, 4.0, 6.0, 8.0]
    eps_a = [{"block_idx": i, "scenario": "s", "damage": 50.0 + d} for i, d in enumerate(diffs)]
    eps_b = [{"block_idx": i, "scenario": "s", "damage": 50.0} for i in range(len(diffs))]
    res = eval_ab.compute_paired_ab(eps_a, eps_b)
    expected_se = math.sqrt(5.0 / 3.0)
    assert res["paired_overall"]["damage"]["diff"] == pytest.approx(5.0, abs=1e-9)
    assert res["paired_overall"]["damage"]["se"] == pytest.approx(expected_se, abs=1e-9)
    assert res["paired_overall"]["damage"]["z"] == pytest.approx(5.0 / expected_se, abs=1e-9)
    assert res["paired_overall"]["damage"]["verdict"] == "better"
