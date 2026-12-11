"""Unit tests for interleaved A/B evaluation pairing, drop-cut filtering, win math, and SE."""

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


def _real_ep(
    *,
    block_idx: int,
    scenario: str,
    damage: float,
    kills: int,
    deaths: int,
    won: bool | None,
    win_score: float | None,
    kind: str = "duel",
    teamkills: int = 0,
    team_damage: float = 0.0,
    steps: int = 100,
    dropped: bool = False,
) -> dict[str, Any]:
    """Construct an episode dict matching `OnlinePPOTrainer.evaluate_fast_slice` (`ppo.py:2698`)."""
    ep: dict[str, Any] = {
        "block_idx": block_idx,
        "scenario": scenario,
        "kind": kind,
        "ego_team": "CT",
        "steps": steps,
        "reward": 0.0,
        "damage": damage,
        "damage_taken": 100.0 if deaths > 0 else 0.0,
        "kills": kills,
        "team_damage": team_damage,
        "teamkills": teamkills,
        "deaths": deaths,
        "won": won,
        "win_score": win_score,
    }
    if dropped:
        ep["dropped"] = True
    return ep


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
                    _real_ep(
                        block_idx=blk,
                        scenario=sc,
                        damage=base + 10.0,
                        kills=1,
                        deaths=0,
                        won=True,
                        win_score=1.0,
                    )
                )
                eps_b.append(
                    _real_ep(
                        block_idx=blk,
                        scenario=sc,
                        damage=base,
                        kills=0,
                        deaths=1,
                        won=None,
                        win_score=0.0,
                    )
                )

    # Inject one drop-cut episode into A that must be discarded.
    eps_a.append(
        _real_ep(
            block_idx=99,
            scenario="sc_1",
            damage=999.0,
            kills=5,
            deaths=0,
            won=True,
            win_score=1.0,
            dropped=True,
        )
    )

    res = eval_ab.compute_paired_ab(eps_a, eps_b)
    assert res["discarded_a"] == 1
    assert res["discarded_b"] == 0
    assert res["a"]["overall"]["n"] == 16
    assert res["b"]["overall"]["n"] == 16
    assert res["a"]["overall"]["win_n"] == 16
    assert res["b"]["overall"]["win_n"] == 16

    # Unpaired SE is huge due to the +40/block drift, while paired diff is exact +10.0 with SE == 0.0.
    assert res["a"]["overall"]["damage_se"] > 10.0
    po = res["paired_overall"]
    assert po["damage"]["n_pairs"] == 16
    assert po["damage"]["diff"] == pytest.approx(10.0, abs=1e-9)
    assert po["damage"]["se"] == pytest.approx(0.0, abs=1e-9)
    assert po["kills"]["diff"] == pytest.approx(1.0, abs=1e-9)
    assert po["win_paired"]["diff"] == pytest.approx(1.0, abs=1e-9)
    assert po["win_paired"]["n_pairs"] == 16
    assert po["win_welch"]["diff"] == pytest.approx(1.0, abs=1e-9)
    assert set(res["paired_per_scenario"].keys()) == {"sc_1", "sc_2"}
    # Per-scenario entries carry multiple-testing metadata instead of an unadjusted verdict.
    for sc_pair in res["paired_per_scenario"].values():
        assert "verdict" not in sc_pair["damage"]
        assert sc_pair["damage"]["n_cells_tested"] == 2
        assert "nominal_flag" in sc_pair["damage"]


def test_win_counts_early_deaths_and_timeouts_as_not_won() -> None:
    # 4 episodes: 1 won, 1 explicit loss, 1 early ego death (won=None, win_score=0.0),
    # 1 timeout (won=None, win_score=None). Denominator must be all 4 episodes -> win = 0.25.
    eps = [
        _real_ep(block_idx=0, scenario="s", damage=100.0, kills=1, deaths=0, won=True, win_score=1.0),
        _real_ep(block_idx=0, scenario="s", damage=20.0, kills=0, deaths=1, won=False, win_score=0.0),
        _real_ep(block_idx=0, scenario="s", damage=10.0, kills=0, deaths=1, won=None, win_score=0.0),
        _real_ep(block_idx=0, scenario="s", damage=0.0, kills=0, deaths=0, won=None, win_score=None),
    ]
    summary = eval_ab.summarize_episodes(eps)
    ov = summary["overall"]
    assert ov["n"] == 4
    assert ov["win_n"] == 4
    assert ov["win_decided_n"] == 3
    assert ov["win"] == pytest.approx(0.25, abs=1e-9)


def test_paired_se_exact_formula() -> None:
    # Paired differences: [2, 4, 6, 8] -> mean=5.0, sample std=sqrt(20/3), SE=sqrt(5/3)
    diffs = [2.0, 4.0, 6.0, 8.0]
    eps_a = [
        _real_ep(block_idx=i, scenario="s", damage=50.0 + d, kills=0, deaths=0, won=None, win_score=None)
        for i, d in enumerate(diffs)
    ]
    eps_b = [
        _real_ep(block_idx=i, scenario="s", damage=50.0, kills=0, deaths=0, won=None, win_score=None)
        for i in range(len(diffs))
    ]
    res = eval_ab.compute_paired_ab(eps_a, eps_b)
    expected_se = math.sqrt(5.0 / 3.0)
    assert res["paired_overall"]["damage"]["diff"] == pytest.approx(5.0, abs=1e-9)
    assert res["paired_overall"]["damage"]["se"] == pytest.approx(expected_se, abs=1e-9)
    assert res["paired_overall"]["damage"]["z"] == pytest.approx(5.0 / expected_se, abs=1e-9)
    assert res["paired_overall"]["damage"]["verdict"] == "better"


def test_teacher_arms_use_shared_presets_and_training_matches() -> None:
    """eval_ab teacher arms and DAgger training build the same teacher from TEACHER_PRESETS."""
    from cs2rl.live.dagger import TEACHER_PRESETS, LiveDAggerConfig, teacher_config_overrides

    class _Vec:
        envs = [object(), object()]

    arms = {
        "v1": "teacher",
        "v2": "teacher:v2",
        "v2-fire73": "teacher:v2:fire73",
        "v2-fire73-ontarget": "teacher:v2:fire73:ontarget",
    }
    assert set(arms) == set(TEACHER_PRESETS)
    for preset in arms:
        runner = eval_ab.TeacherEvalRunner(_Vec(), preset=preset)
        # Training from a yaml with its own teacher_* tuning must end up with the same teacher.
        yaml_section = {"lr": 1e-4, "teacher_aim_kp": 0.9, "teacher_burst_on_steps": 5}
        train_cfg = LiveDAggerConfig(**teacher_config_overrides(yaml_section, preset))
        teacher_fields = [f for f in LiveDAggerConfig.__dataclass_fields__ if f.startswith("teacher_")]
        for f in teacher_fields:
            assert getattr(runner.cfg, f) == getattr(train_cfg, f), (preset, f)
        assert train_cfg.lr == 1e-4
    assert eval_ab.TeacherEvalRunner(_Vec(), preset="v2-fire73").cfg.teacher_v2_fire_max_speed == 73.0
    assert eval_ab.TeacherEvalRunner(_Vec(), preset="v2").cfg.teacher_v2_fire_max_speed == 30.0
    ontarget = eval_ab.TeacherEvalRunner(_Vec(), preset="v2-fire73-ontarget").cfg
    assert ontarget.teacher_v2_fire_max_turn_deg == 1.5 and ontarget.teacher_v2_fire_max_speed == 73.0
    assert eval_ab.TeacherEvalRunner(_Vec(), preset="v1").cfg.teacher_v2_turn_rules is False
    with pytest.raises(ValueError):
        teacher_config_overrides({}, "v3")
