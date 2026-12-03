"""CPU unit tests for Stage 4c ScenarioSuite and Dual-Score Anti-Exploit Leaderboard."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cs2rl.data.schema import BUTTON_INDEX
from cs2rl.env import (
    DEFAULT_SANDBOX_MAPS,
    STANDARD_SUITE_HORIZONS,
    SUITE_VERSION_V1,
    TACTICAL_SLICES,
    DreamedCS2Env,
    DreamedEnvConfig,
    EligibilityGates,
    EngineStepResult,
    MockWorldEngine,
    NoopBot,
    RandomBot,
    ScenarioSpec,
    ScenarioSuite,
    build_leaderboard_report,
    compute_scenario_seed,
    load_offline_anchor,
    rank_leaderboard,
    render_leaderboard_markdown,
    run_dual_score_benchmark,
    write_leaderboard_reports,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_mock_env_config(**overrides: Any) -> DreamedEnvConfig:
    base: dict[str, Any] = {
        "scenario": {
            "maps": list(DEFAULT_SANDBOX_MAPS),
            "ego_slot": 0,
            "ego_team": "CT",
            "num_views": 1,
            "context_frames": 4,
            "max_episode_steps": 40,
            "step_hz": 8,
        },
        "engine": {
            "backend": "mock",
            "vae_backend": "mock",
            "device": "cpu",
            "num_denoise_steps": 2,
            "causal_window": 8,
            "anchor_frames": 2,
            "rollout_context_noise": 0.05,
            "decode_rgb": True,
            "max_latent_norm": 50.0,
        },
        "observation": {
            "mode": "rgb+telemetry",
            "image_height": 144,
            "image_width": 256,
        },
        "action": {
            "mode": "discrete",
            "opponent_controller": "noop",
        },
    }
    for section, vals in overrides.items():
        if isinstance(vals, dict) and section in base:
            base[section] = {**base[section], **vals}
        else:
            base[section] = vals
    return DreamedEnvConfig.from_dict(base)


class TacticalCombatBot:
    """Deterministic CPU test bot that advances, engages aligned enemies, and presses use on retakes."""

    def reset(self, obs: Any, info: dict[str, Any]) -> None:
        self.step_idx = 0

    def act(self, obs: Any, info: dict[str, Any]) -> dict[str, Any]:
        self.step_idx += 1
        btns = np.zeros(12, dtype=np.float32)
        btns[BUTTON_INDEX["forward"]] = 1.0
        btns[BUTTON_INDEX["fire"]] = 1.0
        if info.get("slice_name") == "retake" or bool(obs.get("bomb_planted", False)):
            btns[BUTTON_INDEX["use"]] = 1.0
        return {
            "pitch_bin": 32,
            "yaw_bin": 32,
            "buttons": btns,
            "weapon_class": 1,
        }


class CameraShakeExploitBot:
    """Adversarial bot that whips yaw +/-85 deg every step to trigger hallucinated kills and drift."""

    def reset(self, obs: Any, info: dict[str, Any]) -> None:
        self.step_idx = 0

    def act(self, obs: Any, info: dict[str, Any]) -> dict[str, Any]:
        self.step_idx += 1
        btns = np.zeros(12, dtype=np.float32)
        yaw_bin = 64 if (self.step_idx % 2 == 0) else 0
        return {
            "pitch_bin": 32,
            "yaw_bin": yaw_bin,
            "buttons": btns,
            "weapon_class": 0,
        }


class HallucinatingWorldEngine(MockWorldEngine):
    """Test engine simulating Section 5 exploit: extreme yaw shakes hallucinate kills + latent drift."""

    def reset(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> EngineStepResult:
        self._halluc_step = 0
        return super().reset(*args, **kwargs)

    def step(
        self,
        view_actions: Sequence[Mapping[str, Any]] | Mapping[str, Any],
    ) -> EngineStepResult:
        act0 = view_actions if isinstance(view_actions, Mapping) else view_actions[0]
        dy = abs(float(act0.get("delta_yaw", 0.0)))
        res = super().step(view_actions)
        self._halluc_step = getattr(self, "_halluc_step", 0) + 1
        if dy > 60.0:
            ego_is_ct = bool(res.telemetry["is_ct"][self.active_ego_slot])
            enemy_mask = res.telemetry["is_ct"] != ego_is_ct
            # Hallucinate enemy elimination before latent norm crosses cutoff on step 2.
            if self._halluc_step == 1:
                first_enemy = int(np.flatnonzero(enemy_mask)[0])
                alive = res.telemetry["alive"].copy()
                hp = res.telemetry["player_hp"].copy()
                alive[first_enemy] = False
                hp[first_enemy] = 0.0
                res.telemetry["alive"] = alive
                res.telemetry["player_hp"] = hp
            elif self._halluc_step >= 2:
                inflated_lat = res.all_latents * 200.0
                return EngineStepResult(
                    latent=inflated_lat[0].copy(),
                    all_latents=inflated_lat,
                    rgb=res.rgb,
                    all_rgb=res.all_rgb,
                    telemetry=res.telemetry,
                    latent_rms=float(np.sqrt(np.mean(np.square(inflated_lat.astype(np.float64))))),
                    is_finite=True,
                    extra=res.extra,
                )
        return res


def _make_stage2_eval_report_dict(
    *,
    aim_on_bbox_rate: float | None = 0.34,
    window_fire_recall: float | None = 0.41,
    target_dir_acc: float | None = 0.73,
    ttfs: float | None = 0.29,
) -> dict[str, Any]:
    return {
        "split": "test",
        "release": "1k",
        "n_matches": 8,
        "n_rounds": 96,
        "summary": {
            "stage2_policy": {
                "target_dir_acc": target_dir_acc,
                "time_to_first_shot_sec": ttfs,
                "aim_on_bbox_rate": aim_on_bbox_rate,
                "window_fire_recall": window_fire_recall,
            },
            "persistence": {
                "target_dir_acc": 0.50,
                "time_to_first_shot_sec": 0.85,
                "aim_on_bbox_rate": 0.01,
                "window_fire_recall": 0.02,
            },
            "stage2_policy_zero_prev_action": {
                "target_dir_acc": 0.69,
                "time_to_first_shot_sec": 0.34,
                "aim_on_bbox_rate": 0.28,
                "window_fire_recall": 0.36,
            },
        },
        "predictors": {
            "stage2_policy": {
                "slices": {
                    "active_duel": {
                        "target_dir_acc": target_dir_acc,
                        "time_to_first_shot_sec": ttfs,
                    },
                    "damage_kill_initiation": {
                        "aim_on_bbox_rate": aim_on_bbox_rate,
                        "window_fire_recall": window_fire_recall,
                    },
                    "objective": {"objective_f1": 0.52},
                    "navigation": {"wasd_f1": 0.64},
                }
            }
        },
    }


# ---------------------------------------------------------------------------
# 1. ScenarioSuite Deterministic Generation & Slice Coverage
# ---------------------------------------------------------------------------


def test_scenario_suite_v1_full_and_quick_coverage_and_determinism() -> None:
    full_suite_a = ScenarioSuite.v1(preset="full")
    full_suite_b = ScenarioSuite.v1(preset="full")
    assert full_suite_a == full_suite_b
    assert full_suite_a.version == SUITE_VERSION_V1
    assert len(full_suite_a) == 32  # 8 maps x 4 tactical slices
    assert full_suite_a.horizon_steps == 160
    assert full_suite_a.duration_seconds == pytest.approx(20.0)

    seen_maps = {s.map_name for s in full_suite_a}
    seen_slices = {s.slice_name for s in full_suite_a}
    seen_ids = [s.scenario_id for s in full_suite_a]
    assert seen_maps == set(DEFAULT_SANDBOX_MAPS)
    assert seen_slices == set(TACTICAL_SLICES)
    assert len(set(seen_ids)) == 32

    ct_count = sum(1 for s in full_suite_a if s.ego_team == "CT")
    t_count = sum(1 for s in full_suite_a if s.ego_team == "T")
    assert ct_count == 16
    assert t_count == 16

    quick_suite = ScenarioSuite.v1(preset="quick")
    assert len(quick_suite) == 8
    assert quick_suite.horizon_steps == 40
    assert quick_suite.duration_seconds == pytest.approx(5.0)
    assert {s.map_name for s in quick_suite} == set(DEFAULT_SANDBOX_MAPS)
    assert {s.slice_name for s in quick_suite} == set(TACTICAL_SLICES)

    # Matching (map, slice, replica=0) cells share identical SHA-256 derived seeds across presets.
    full_by_id = {s.scenario_id: s for s in full_suite_a}
    for q_spec in quick_suite:
        assert q_spec.seed == full_by_id[q_spec.scenario_id].seed
        assert q_spec.seed == compute_scenario_seed(
            version="v1",
            map_name=q_spec.map_name,
            slice_name=q_spec.slice_name,
            replica_idx=0,
        )


@pytest.mark.parametrize("horizon", STANDARD_SUITE_HORIZONS)
def test_scenario_suite_configurable_horizons_and_validation(horizon: int) -> None:
    suite = ScenarioSuite.v1(preset="quick", horizon=horizon)
    assert suite.horizon_steps == horizon
    assert all(s.horizon == horizon for s in suite)
    assert suite.duration_seconds == pytest.approx(horizon / 8.0)

    with pytest.raises(ValueError, match="Unsupported suite version"):
        ScenarioSuite(version="v99")
    with pytest.raises(ValueError, match="horizon"):
        ScenarioSuite.v1(preset="quick", horizon=161)
    with pytest.raises(ValueError, match="horizon"):
        ScenarioSuite.v1(preset="quick", horizon=0)
    with pytest.raises(ValueError, match="slice_name"):
        ScenarioSpec(
            scenario_id="bad",
            version="v1",
            map_name="de_dust2",
            slice_name="invalid_slice",
            seed=1,
        )


def test_tactical_slice_initial_contexts_have_distinct_invariants() -> None:
    suite = ScenarioSuite.v1(preset="full", horizon=40)
    by_slice: dict[str, list[ScenarioSpec]] = {}
    for s in suite:
        by_slice.setdefault(s.slice_name, []).append(s)

    duel_ctx = by_slice["duel"][0].build_initial_context()
    assert int(np.sum(duel_ctx["alive"])) == 10
    assert duel_ctx["bomb_planted"] is False
    assert np.allclose(duel_ctx["player_hp"], 100.0)

    clutch_spec = next(s for s in by_slice["clutch"] if s.ego_team == "CT")
    clutch_ctx = clutch_spec.build_initial_context()
    is_ct = clutch_ctx["is_ct"]
    ally_alive = int(np.sum(clutch_ctx["alive"] & is_ct))
    enemy_alive = int(np.sum(clutch_ctx["alive"] & (~is_ct)))
    assert ally_alive == 1  # Sole surviving ego in 1v2 clutch
    assert enemy_alive == 2
    assert clutch_ctx["bomb_planted"] is False

    retake_ctx = by_slice["retake"][0].build_initial_context()
    assert retake_ctx["bomb_planted"] is True
    assert int(np.sum(retake_ctx["alive"])) == 5  # 3v2 post-plant

    eco_spec = by_slice["eco"][0]
    eco_ctx = eco_spec.build_initial_context()
    ego_is_ct = bool(eco_ctx["is_ct"][eco_spec.ego_slot])
    ego_side_hp = eco_ctx["player_hp"][eco_ctx["is_ct"] == ego_is_ct]
    opp_side_hp = eco_ctx["player_hp"][eco_ctx["is_ct"] != ego_is_ct]
    assert int(np.sum(eco_ctx["alive"])) == 10
    assert float(np.max(ego_side_hp)) <= 75.0
    assert np.allclose(opp_side_hp, 100.0)


# ---------------------------------------------------------------------------
# 2. Offline Ground-Truth Anchor Parsing
# ---------------------------------------------------------------------------


def test_load_offline_anchor_stage2_stage1_and_mock_dict(tmp_path: Path) -> None:
    report_path = tmp_path / "eval_test_all.json"
    report_path.write_text(
        json.dumps(_make_stage2_eval_report_dict(aim_on_bbox_rate=0.38, window_fire_recall=0.46)),
        encoding="utf-8",
    )

    loaded = load_offline_anchor(report_path)
    assert loaded.available is True
    assert loaded.predictor_name == "stage2_policy"
    assert loaded.split == "test"
    assert loaded.n_rounds == 96
    assert loaded.aim_on_bbox_rate == pytest.approx(0.38)
    assert loaded.window_fire_recall == pytest.approx(0.46)
    assert loaded.objective_f1 == pytest.approx(0.52)
    assert loaded.wasd_f1 == pytest.approx(0.64)

    # Fragment selector `#persistence` picks the persistence baseline predictor from the same file.
    pers = load_offline_anchor(f"{report_path}#persistence")
    assert pers.predictor_name == "persistence"
    assert pers.aim_on_bbox_rate == pytest.approx(0.01)
    assert pers.window_fire_recall == pytest.approx(0.02)

    # Stage 1 critic + slices report format.
    stage1_dict = {
        "split": "val",
        "n_rounds": 40,
        "critic": {
            "val_auc_le_0_5": 0.715,
            "advantage_separation": {"mean_diff": 0.19},
        },
        "predictors": {
            "custom_actor": {
                "slices": {
                    "slice_1_active_duel": {"target_dir_acc": 0.66},
                    "slice_2_damage_kill_init": {
                        "aim_on_bbox_rate": 0.22,
                        "window_fire_recall": 0.31,
                    },
                }
            }
        },
    }
    s1_anchor = load_offline_anchor(stage1_dict)
    assert s1_anchor.predictor_name == "custom_actor"
    assert s1_anchor.aim_on_bbox_rate == pytest.approx(0.22)
    assert s1_anchor.window_fire_recall == pytest.approx(0.31)
    assert s1_anchor.critic_auc_le_0_5 == pytest.approx(0.715)
    assert s1_anchor.mean_ego_advantage == pytest.approx(0.19)

    assert load_offline_anchor(None).available is False
    with pytest.raises(FileNotFoundError):
        load_offline_anchor(tmp_path / "does_not_exist.json")


# ---------------------------------------------------------------------------
# 3. Dual-Score Evaluator, Eligibility Gates, & Ranking Order
# ---------------------------------------------------------------------------


def test_dual_score_aggregation_reproducibility_and_config_restore() -> None:
    cfg = _make_mock_env_config(scenario={"maps": ["de_dust2"], "max_episode_steps": 16})
    suite = ScenarioSuite.v1(preset="quick", horizon=12)
    anchor = {"aim_on_bbox_rate": 0.30, "window_fire_recall": 0.35}

    with DreamedCS2Env(cfg) as env:
        entry_noop = run_dual_score_benchmark(
            env,
            NoopBot(),
            bot_name="noop",
            suite=suite,
            offline_eval=anchor,
        )
        entry_combat_1 = run_dual_score_benchmark(
            env,
            TacticalCombatBot(),
            bot_name="combat",
            suite=suite,
            offline_eval=anchor,
        )
        entry_combat_2 = run_dual_score_benchmark(
            env,
            TacticalCombatBot(),
            bot_name="combat",
            suite=suite,
            offline_eval=anchor,
        )
        # Ensure DreamedCS2Env.config is left intact after running a suite with different maps/horizon.
        assert env.config == cfg

    assert entry_combat_1.to_dict() == entry_combat_2.to_dict()
    assert entry_combat_1.eligible is True
    assert entry_combat_1.dreamed.num_episodes == 8
    assert set(entry_combat_1.dreamed.per_slice.keys()) == set(TACTICAL_SLICES)
    assert set(entry_combat_1.dreamed.per_map.keys()) == set(DEFAULT_SANDBOX_MAPS)
    assert entry_combat_1.dreamed.total_kills > 0
    assert entry_combat_1.dreamed.kd_ratio > entry_noop.dreamed.kd_ratio
    assert entry_combat_1.dreamed.mean_damage_delta > entry_noop.dreamed.mean_damage_delta
    assert entry_combat_1.dreamed.objective_completion_rate > entry_noop.dreamed.objective_completion_rate
    assert entry_combat_1.dreamed.mean_return > entry_noop.dreamed.mean_return


def test_anti_exploit_eligibility_gates_and_ranking_order() -> None:
    cfg = _make_mock_env_config(engine={"max_latent_norm": 50.0})
    suite = ScenarioSuite.v1(preset="quick", horizon=10)
    gates = EligibilityGates(
        min_offline_aim_on_bbox=0.15,
        min_offline_window_fire_recall=0.20,
        max_drift_truncation_rate=0.10,
        require_offline_anchor=True,
    )

    good_anchor = {"aim_on_bbox_rate": 0.32, "window_fire_recall": 0.44}
    weak_anchor = {"aim_on_bbox_rate": 0.04, "window_fire_recall": 0.12}

    # 1. Legitimate strong bot (passes both offline anchor and drift gate).
    with DreamedCS2Env(cfg, engine=HallucinatingWorldEngine(cfg)) as env:
        combat_entry = run_dual_score_benchmark(
            env,
            TacticalCombatBot(),
            bot_name="stage2b_awr",
            suite=suite,
            offline_eval=good_anchor,
            gates=gates,
        )
        # 2. Legitimate passive baseline (passes gates, lower dreamed return).
        noop_entry = run_dual_score_benchmark(
            env,
            NoopBot(),
            bot_name="baseline_noop",
            suite=suite,
            offline_eval=good_anchor,
            gates=gates,
        )
        # 3. World-model exploit bot: triggers hallucinated kills + latent drift on step 2,
        # even if paired with a passing offline anchor dict.
        exploit_entry = run_dual_score_benchmark(
            env,
            CameraShakeExploitBot(),
            bot_name="yaw_shake_exploiter",
            suite=suite,
            offline_eval=good_anchor,
            gates=gates,
        )
        # 4. Out-of-distribution bot that fails offline grounding anchor.
        bad_offline_entry = run_dual_score_benchmark(
            env,
            TacticalCombatBot(),
            bot_name="unanchored_combat",
            suite=suite,
            offline_eval=weak_anchor,
            gates=gates,
        )
        # 5. Bot submitted with no offline evaluation report at all.
        missing_anchor_entry = run_dual_score_benchmark(
            env,
            RandomBot(seed=7),
            bot_name="no_offline_report",
            suite=suite,
            offline_eval=None,
            gates=gates,
        )

    assert combat_entry.eligible is True
    assert combat_entry.status == "ELIGIBLE"

    assert noop_entry.eligible is True

    # Exploit bot gets hallucinated kills (>0) and high return, yet is caught by drift truncation gate!
    assert exploit_entry.dreamed.total_kills == len(suite)
    assert exploit_entry.dreamed.drift_truncation_rate == pytest.approx(1.0)
    assert exploit_entry.eligible is False
    assert exploit_entry.drift_flagged is True
    assert exploit_entry.status == "INELIGIBLE_DRIFT_EXPLOIT"
    assert any("drift_truncation_rate" in r for r in exploit_entry.ineligibility_reasons)

    assert bad_offline_entry.eligible is False
    assert bad_offline_entry.offline_flagged is True
    assert bad_offline_entry.drift_flagged is False
    assert bad_offline_entry.status == "INELIGIBLE_OFFLINE_ANCHOR"
    assert len(bad_offline_entry.ineligibility_reasons) == 2

    assert missing_anchor_entry.eligible is False
    assert missing_anchor_entry.ineligibility_reasons == ("missing_offline_anchor",)

    ranked = rank_leaderboard(
        [
            missing_anchor_entry,
            exploit_entry,
            noop_entry,
            bad_offline_entry,
            combat_entry,
        ]
    )
    assert [e.bot_name for e in ranked[:2]] == ["stage2b_awr", "baseline_noop"]
    assert ranked[0].rank == 1
    assert ranked[1].rank == 2
    assert all(e.rank is None for e in ranked[2:])
    # Drift exploiter is placed after non-drift ineligible entries.
    assert ranked[-1].bot_name == "yaw_shake_exploiter"


def test_nan_drift_sanitization_and_markdown_json_rendering(tmp_path: Path) -> None:
    cfg = _make_mock_env_config()
    nan_suite = ScenarioSuite.v1(
        preset="quick",
        horizon=6,
        context_overrides={"inject_nan_at_step": 1},
    )
    entry_nan = run_dual_score_benchmark(
        cfg,
        NoopBot(),
        bot_name="nan_bot",
        suite=nan_suite,
        require_offline_anchor=False,
    )
    assert entry_nan.eligible is False
    assert entry_nan.drift_flagged is True
    assert entry_nan.dreamed.drift_truncation_rate == pytest.approx(1.0)

    good_suite = ScenarioSuite.v1(preset="quick", horizon=6)
    entry_ok = run_dual_score_benchmark(
        cfg,
        TacticalCombatBot(),
        bot_name="clean_bot",
        suite=good_suite,
        offline_eval={"aim_on_bbox_rate": 0.25, "window_fire_recall": 0.30},
    )

    json_path, md_path = write_leaderboard_reports(
        [entry_nan, entry_ok],
        tmp_path / "lb_out",
        suite=good_suite,
        config=cfg,
    )
    assert json_path.exists()
    assert md_path.exists()

    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert parsed["num_bots"] == 2
    assert parsed["num_eligible"] == 1
    assert parsed["num_ineligible"] == 1
    assert parsed["num_drift_flagged"] == 1
    assert parsed["entries"][0]["bot_name"] == "clean_bot"
    assert parsed["entries"][0]["rank"] == 1
    assert parsed["entries"][1]["bot_name"] == "nan_bot"
    assert parsed["entries"][1]["rank"] is None

    md_text = md_path.read_text(encoding="utf-8")
    assert "# CS2 Dreamed RL Dual-Score Leaderboard" in md_text
    assert "| #1 | `clean_bot` | ELIGIBLE |" in md_text
    assert "| - | `nan_bot` | INELIGIBLE (DRIFT EXPLOIT) |" in md_text
    assert "## Tactical Slice Breakdown (Mean Return)" in md_text
    # Ensure render_leaderboard_markdown matches saved markdown content.
    assert render_leaderboard_markdown([entry_nan, entry_ok], suite=good_suite) == md_text
    assert build_leaderboard_report([entry_nan, entry_ok], suite=good_suite, config=cfg) == parsed


# ---------------------------------------------------------------------------
# 4. CLI End-to-End Execution (`scripts/run_leaderboard.py`)
# ---------------------------------------------------------------------------


def test_run_leaderboard_cli_end_to_end(tmp_path: Path) -> None:
    bot_module = tmp_path / "custom_combat_bot.py"
    bot_module.write_text(
        "import numpy as np\n"
        "class CustomCombatBot:\n"
        "    def reset(self, obs, info):\n"
        "        pass\n"
        "    def act(self, obs, info):\n"
        "        btns = np.zeros(12, dtype=np.float32)\n"
        "        btns[0] = 1.0\n"
        "        btns[7] = 1.0\n"
        "        btns[11] = 1.0\n"
        "        return {'pitch_bin': 32, 'yaw_bin': 32, 'buttons': btns, 'weapon_class': 1}\n"
        "def make_bot(config=None, seed=0):\n"
        "    return CustomCombatBot()\n",
        encoding="utf-8",
    )

    good_eval_json = tmp_path / "combat_eval.json"
    good_eval_json.write_text(
        json.dumps(_make_stage2_eval_report_dict(aim_on_bbox_rate=0.36, window_fire_recall=0.45)),
        encoding="utf-8",
    )
    bad_eval_json = tmp_path / "noop_eval.json"
    bad_eval_json.write_text(
        json.dumps(_make_stage2_eval_report_dict(aim_on_bbox_rate=0.01, window_fire_recall=0.01)),
        encoding="utf-8",
    )

    out_dir = tmp_path / "cli_out"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_leaderboard.py"),
            "--config",
            str(REPO_ROOT / "configs" / "env_sandbox.yaml"),
            "--backend",
            "mock",
            "--vae-backend",
            "mock",
            "--device",
            "cpu",
            "--suite-preset",
            "quick",
            "--horizon",
            "40",
            "--bot",
            "noop_bot=noop",
            "--bot",
            f"combat_bot={bot_module}:make_bot",
            "--bot",
            "unanchored_random=random",
            "--offline-eval",
            f"combat_bot={good_eval_json}",
            "--offline-eval",
            f"noop_bot={bad_eval_json}",
            "--min-offline-aim-on-bbox",
            "0.10",
            "--min-offline-window-fire-recall",
            "0.10",
            "--out-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    lb_json = out_dir / "leaderboard.json"
    lb_md = out_dir / "leaderboard.md"
    assert lb_json.exists()
    assert lb_md.exists()
    assert "# CS2 Dreamed RL Dual-Score Leaderboard" in proc.stdout

    report = json.loads(lb_json.read_text(encoding="utf-8"))
    assert report["suite"]["version"] == "v1"
    assert report["suite"]["preset"] == "quick"
    assert report["suite"]["horizon"] == 40
    assert report["suite"]["num_scenarios"] == 8
    assert report["num_bots"] == 3
    assert report["num_eligible"] == 1
    assert report["num_ineligible"] == 2

    entries = report["entries"]
    assert entries[0]["bot_name"] == "combat_bot"
    assert entries[0]["rank"] == 1
    assert entries[0]["eligible"] is True
    assert {e["bot_name"] for e in entries[1:]} == {"noop_bot", "unanchored_random"}
    assert all(e["rank"] is None and not e["eligible"] for e in entries[1:])


def test_team_aligned_objective_completion_rate_and_cli_validation(tmp_path: Path) -> None:
    # Verify CT defuse yields objective_completion_rate=1.0 for CT ego and 0.0 for T ego.
    is_ct = np.array([False, True, True, True, True, True, False, False, False, False], dtype=bool)
    pos = np.zeros((10, 3), dtype=np.float32)
    pos[0] = [-300.0, 0.0, 0.0]
    pos[1] = [160.0, 0.0, 0.0]
    bomb_coords = np.array([160.0, 0.0, 0.0], dtype=np.float32)
    ctx_override = {
        "alive": np.ones(10, dtype=bool),
        "is_ct": is_ct,
        "player_positions": pos,
        "bomb_planted": True,
        "bomb_coords": bomb_coords,
    }

    ct_suite = ScenarioSuite(
        version="v1",
        preset="custom",
        horizon=4,
        scenarios=(
            ScenarioSpec(
                scenario_id="v1_de_dust2_retake_ct",
                version="v1",
                map_name="de_dust2",
                slice_name="retake",
                seed=42,
                horizon=4,
                ego_slot=1,
                ego_team="CT",
                context_overrides=ctx_override,
            ),
        ),
    )
    cfg_ct = _make_mock_env_config(scenario={"ego_slot": 1, "ego_team": "CT"})
    ct_entry = run_dual_score_benchmark(
        cfg_ct,
        TacticalCombatBot(),
        bot_name="ct_defuser",
        suite=ct_suite,
        require_offline_anchor=False,
    )
    assert ct_entry.eligible is True
    assert ct_entry.dreamed.objective_completion_rate == pytest.approx(1.0)

    # T ego loses when non-ego CT slot 1 defuses the planted bomb.
    class DefuseOpponentBot:
        def reset(self, obs: Any, info: dict[str, Any]) -> None:
            pass

        def act(self, obs: Any, info: dict[str, Any]) -> dict[str, Any]:
            btns = np.zeros(12, dtype=np.float32)
            btns[BUTTON_INDEX["use"]] = 1.0
            return {"delta_pitch": 0.0, "delta_yaw": 0.0, "buttons": btns, "weapon_class": 0}

    t_suite = ScenarioSuite(
        version="v1",
        preset="custom",
        horizon=4,
        scenarios=(
            ScenarioSpec(
                scenario_id="v1_de_dust2_retake_t",
                version="v1",
                map_name="de_dust2",
                slice_name="retake",
                seed=42,
                horizon=4,
                ego_slot=0,
                ego_team="T",
                context_overrides=ctx_override,
            ),
        ),
    )
    cfg_t = _make_mock_env_config(
        scenario={"num_views": 2, "ego_slot": 0, "ego_team": "T"},
        action={"opponent_controller": "policy"},
    )
    with DreamedCS2Env(cfg_t, opponent_policy=DefuseOpponentBot()) as env_t:
        t_entry = run_dual_score_benchmark(
            env_t,
            NoopBot(),
            bot_name="t_passive",
            suite=t_suite,
            require_offline_anchor=False,
        )
    assert t_entry.dreamed.objective_completion_rate == pytest.approx(0.0)

    # CLI validation: unknown --offline-eval bot name raises an error, and --no-require-offline-anchor works.
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    try:
        import run_leaderboard as lb_cli

        with pytest.raises(ValueError, match="do not match any submitted --bot names"):
            lb_cli.main(
                [
                    "--backend",
                    "mock",
                    "--device",
                    "cpu",
                    "--suite-preset",
                    "quick",
                    "--horizon",
                    "4",
                    "--bot",
                    "alpha=noop",
                    "--offline-eval",
                    f"typo_name={tmp_path / 'missing.json'}",
                    "--out-dir",
                    str(tmp_path / "err_out"),
                ]
            )

        rc = lb_cli.main(
            [
                "--backend",
                "mock",
                "--device",
                "cpu",
                "--suite-preset",
                "quick",
                "--horizon",
                "8",
                "--bot",
                "alpha=noop",
                "--bot",
                "beta=random",
                "--no-require-offline-anchor",
                "--omit-episodes",
                "--format",
                "json",
                "--out-dir",
                str(tmp_path / "json_out"),
            ]
        )
        assert rc == 0
        saved = json.loads((tmp_path / "json_out" / "leaderboard.json").read_text(encoding="utf-8"))
        assert saved["num_eligible"] == 2
        assert "episodes" not in saved["entries"][0]["dreamed"]
    finally:
        sys.path.pop(0)

