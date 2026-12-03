"""CPU unit tests for Stage 4a Dreamed RL Sandbox (`cs2rl.env`)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from cs2rl.data.parquet_trajectory import (
    GLOBAL_FEATURE_DIM,
    GLOBAL_UNSCALED_MASK,
    PARQUET_GLOBAL_FEATURE_NAMES,
    PARQUET_PLAYER_FEATURE_NAMES,
    PLAYER_FEATURE_DIM,
    PLAYER_UNSCALED_MASK,
    NormStats,
)
from cs2rl.data.schema import BUTTON_INDEX
from cs2rl.data.world_dataset import MockImageVAE, save_world_latent_shard
from cs2rl.env import (
    REWARD_TERM_NAMES,
    ActionConfig,
    BotPolicy,
    Box,
    Dict,
    Discrete,
    DreamedCS2Env,
    DreamedEnvConfig,
    EngineConfig,
    FactDiTWorldEngine,
    MockWorldEngine,
    MultiBinary,
    NoopBot,
    ObservationConfig,
    RandomBot,
    ReplayBot,
    RewardComputer,
    RewardConfig,
    ScenarioConfig,
    Stage2PolicyBot,
    WorldEngine,
    build_stage1_critic_inputs,
    continuous_to_discrete_action,
    discrete_to_continuous_action,
    evaluate_bot,
    load_bot_from_spec,
    normalize_to_continuous_action,
)
from cs2rl.env.engine import build_cs2_projection, build_cs2_view_matrix
from cs2rl.models.action_space import ActionSpace
from cs2rl.models.critic import SetIQLCritic, SetIQLCriticConfig
from cs2rl.models.policy import VisualActionPolicy, VisualActionPolicyConfig
from cs2rl.models.world_model import FactDiTConfig, FactDiTWorldModel

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_tiny_factdit(*, alive_bias: float = 3.0, seed: int = 0) -> FactDiTWorldModel:
    torch.manual_seed(seed)
    cfg = FactDiTConfig(
        latent_channels=4,
        latent_height=18,
        latent_width=32,
        patch_size=2,
        hidden_dim=32,
        depth=2,
        num_heads=4,
        mlp_ratio=2.0,
        telemetry_enabled=True,
        telemetry_hidden_dim=32,
    )
    model = FactDiTWorldModel(cfg)
    with torch.no_grad():
        last_linear = model.telemetry_head.net[-1]
        assert isinstance(last_linear, torch.nn.Linear)
        last_linear.weight.zero_()
        last_linear.bias.zero_()
        # Keep all 10 players alive (~100 HP) and bomb unplanted by default for multi-step rollouts.
        last_linear.bias[:10] = alive_bias
        last_linear.bias[40:50] = 0.8
        last_linear.bias[50] = -3.0
    model.eval()
    return model


def _make_mock_env_config(**overrides: Any) -> DreamedEnvConfig:
    base: dict[str, Any] = {
        "scenario": {
            "maps": ["de_dust2", "de_mirage"],
            "ego_slot": 0,
            "ego_team": "CT",
            "num_views": 1,
            "context_frames": 4,
            "max_episode_steps": 16,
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


# ---------------------------------------------------------------------------
# 1. Config Loading, Saving, and Validation
# ---------------------------------------------------------------------------


def test_default_sandbox_yaml_and_roundtrip(tmp_path: Path) -> None:
    cfg = DreamedEnvConfig.from_yaml(REPO_ROOT / "configs" / "env_sandbox.yaml")
    assert cfg.scenario.max_episode_steps == 160
    assert cfg.scenario.context_frames == 8
    assert cfg.scenario.step_hz == 8
    assert len(cfg.scenario.maps) == 8
    assert cfg.engine.backend == "factdit"
    assert cfg.engine.anchor_frames == 2
    assert cfg.engine.rollout_context_noise == pytest.approx(0.05)
    assert cfg.engine.causal_window == 32
    assert cfg.observation.mode == "rgb+telemetry"
    assert cfg.action.mode == "discrete"

    saved_path = cfg.to_yaml(tmp_path / "roundtrip.yaml")
    reloaded = DreamedEnvConfig.from_yaml(saved_path)
    assert reloaded == cfg


def test_config_validation_rejects_invalid_values() -> None:
    with pytest.raises(ValueError, match="max_episode_steps"):
        ScenarioConfig(max_episode_steps=161)
    with pytest.raises(ValueError, match="max_episode_steps"):
        ScenarioConfig(max_episode_steps=0)
    with pytest.raises(ValueError, match="anchor_frames"):
        EngineConfig(causal_window=8, anchor_frames=8)
    with pytest.raises(ValueError, match="anchor_frames"):
        EngineConfig(anchor_frames=-1)
    with pytest.raises(ValueError, match="rollout_context_noise"):
        EngineConfig(rollout_context_noise=1.5)
    with pytest.raises(ValueError, match="decode_rgb"):
        DreamedEnvConfig(
            engine=EngineConfig(backend="mock", decode_rgb=False),
            observation=ObservationConfig(mode="rgb"),
        )
    with pytest.raises(ValueError, match="Unknown keys"):
        DreamedEnvConfig.from_dict({"scenario": {"nonexistent_key": 123}})


# ---------------------------------------------------------------------------
# 2. Spaces & Discrete <-> Continuous Action Conversion
# ---------------------------------------------------------------------------


def test_spaces_sample_and_contains() -> None:
    rng = np.random.default_rng(123)
    box_u8 = Box(0, 255, shape=(144, 256, 3), dtype=np.uint8)
    s_u8 = box_u8.sample(rng)
    assert box_u8.contains(s_u8)
    assert not box_u8.contains(s_u8.astype(np.float32))

    box_f = Box(-30.0, 30.0, shape=(), dtype=np.float32)
    val_f = box_f.sample(rng)
    assert box_f.contains(val_f)
    assert not box_f.contains(45.0)
    assert not box_f.contains(float("nan"))

    disc = Discrete(65)
    assert disc.contains(disc.sample(rng))
    assert not disc.contains(65)
    assert not disc.contains(-1)
    assert not disc.contains(True)

    mb = MultiBinary(12)
    s_mb = mb.sample(rng)
    assert mb.contains(s_mb)
    assert not mb.contains(np.full(12, 2, dtype=np.float32))

    d_space = Dict(a=disc, b=mb)
    sample_d = d_space.sample(rng)
    assert d_space.contains(sample_d)
    assert not d_space.contains({"a": 0})


def test_action_conversion_roundtrip_and_weapons() -> None:
    spec = ActionSpace()
    neutral_disc = {
        "pitch_bin": 32,
        "yaw_bin": 32,
        "buttons": np.array([1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0], dtype=np.float32),
        "weapon_select": 7,  # AK-47 raw ID -> class 1
    }
    cont = discrete_to_continuous_action(neutral_disc, spec)
    assert cont["delta_pitch"] == pytest.approx(0.0)
    assert cont["delta_yaw"] == pytest.approx(0.0)
    assert cont["weapon_class"] == 1
    assert np.array_equal(cont["buttons"], neutral_disc["buttons"])

    back_disc = continuous_to_discrete_action(cont, spec)
    assert back_disc["pitch_bin"] == 32
    assert back_disc["yaw_bin"] == 32
    assert back_disc["weapon_class"] == 1

    # Custom knife skin IDs (500..530) map cleanly via ActionSpace.encode_weapon_select.
    knife_cont = discrete_to_continuous_action({"weapon_select": 515}, spec)
    assert knife_cont["weapon_class"] > 0

    with pytest.raises(ValueError, match="Expected discrete action"):
        normalize_to_continuous_action({"delta_pitch": 5.0}, mode="discrete", action_space=spec)
    with pytest.raises(ValueError, match="Expected continuous action"):
        normalize_to_continuous_action({"pitch_bin": 10}, mode="continuous", action_space=spec)


def test_all_observation_modes_match_observation_space() -> None:
    for mode in ("rgb", "latent", "rgb+telemetry"):
        decode_rgb = mode != "latent"
        cfg = _make_mock_env_config(
            engine={"decode_rgb": decode_rgb},
            observation={"mode": mode},
        )
        with DreamedCS2Env(cfg) as env:
            obs, _ = env.reset(seed=11)
            assert env.observation_space.contains(obs)
            obs2, _, _, _, _ = env.step(NoopBot(action_mode="discrete").act(obs, {}))
            assert env.observation_space.contains(obs2)


# ---------------------------------------------------------------------------
# 3. MockWorldEngine Kinematics & Combat
# ---------------------------------------------------------------------------


def test_mock_world_engine_movement_and_combat() -> None:
    cfg = _make_mock_env_config()
    engine = MockWorldEngine(cfg)
    assert isinstance(engine, WorldEngine)

    # Place ego CT at (-100, 0, 0) facing +X (yaw=0) and one enemy T directly ahead at (100, 0, 0) with 50 HP.
    alive = np.zeros(10, dtype=bool)
    alive[0] = True
    alive[5] = True
    positions = np.zeros((10, 3), dtype=np.float32)
    positions[0] = [-100.0, 0.0, 0.0]
    positions[5] = [100.0, 0.0, 0.0]
    hp = np.zeros(10, dtype=np.float32)
    hp[0] = 100.0
    hp[5] = 50.0

    res0 = engine.reset(seed=0, context={"alive": alive, "player_positions": positions, "player_hp": hp})
    assert res0.telemetry["player_hp"][5] == pytest.approx(50.0)

    btns = np.zeros(12, dtype=np.float32)
    btns[BUTTON_INDEX["forward"]] = 1.0
    btns[BUTTON_INDEX["fire"]] = 1.0
    act = {"delta_pitch": 0.0, "delta_yaw": 0.0, "buttons": btns, "weapon_class": 1}

    res1 = engine.step(act)
    assert res1.telemetry["player_positions"][0, 0] > -100.0
    assert res1.telemetry["player_hp"][5] == pytest.approx(16.0)
    assert bool(res1.telemetry["alive"][5]) is True

    res2 = engine.step(act)
    assert res2.telemetry["player_hp"][5] == pytest.approx(0.0)
    assert bool(res2.telemetry["alive"][5]) is False


# ---------------------------------------------------------------------------
# 4. FactDiTWorldEngine: Tiny FactDiT + MockImageVAE, Anchor Pinning, Noise
# ---------------------------------------------------------------------------


def test_factdit_engine_anchor_pinning_and_telemetry() -> None:
    model = _make_tiny_factdit(seed=7)
    vae = MockImageVAE(seed=3)
    cfg = DreamedEnvConfig(
        scenario=ScenarioConfig(
            maps=("de_dust2",),
            num_views=2,
            context_frames=4,
            max_episode_steps=12,
        ),
        engine=EngineConfig(
            backend="factdit",
            vae_backend="mock",
            device="cpu",
            num_denoise_steps=2,
            causal_window=6,
            anchor_frames=2,
            rollout_context_noise=0.05,
            decode_rgb=True,
        ),
        observation=ObservationConfig(mode="rgb+telemetry"),
        action=ActionConfig(mode="continuous", opponent_controller="random"),
    )
    engine = FactDiTWorldEngine(cfg, model=model, vae=vae)
    assert isinstance(engine, WorldEngine)

    res0 = engine.reset(seed=42)
    assert res0.latent.shape == (4, 18, 32)
    assert res0.all_latents.shape == (2, 4, 18, 32)
    assert res0.rgb is not None and res0.rgb.shape == (144, 256, 3) and res0.rgb.dtype == np.uint8
    assert res0.telemetry["alive"].shape == (10,)
    assert res0.is_finite

    # Step past causal_window=6 (initial context=4, so step 3 reaches 7 total frames > 6).
    btns = np.zeros(12, dtype=np.float32)
    btns[BUTTON_INDEX["forward"]] = 1.0
    step_act = {"delta_pitch": 1.5, "delta_yaw": -3.0, "buttons": btns, "weapon_class": 1}

    last_res = res0
    for step_i in range(1, 6):
        last_res = engine.step([step_act, step_act])
        win_idx = last_res.extra["window_indices"]
        assert len(win_idx) <= 6
        if 4 + step_i > 6:
            assert len(win_idx) == 6
            # Anchor frames 0 and 1 remain pinned at the front of the causal window!
            assert win_idx[:2] == [0, 1]
            assert win_idx[-1] == 4 + step_i - 1
            assert last_res.extra["anchor_frames_used"] == 2

    assert last_res.is_finite
    assert last_res.rgb is not None and last_res.rgb.shape == (144, 256, 3)

    # Also verify full closed-loop DreamedCS2Env execution with FactDiTWorldEngine.
    with DreamedCS2Env(cfg, engine=engine) as env:
        obs, info = env.reset(seed=99)
        assert env.observation_space.contains(obs)
        bot = RandomBot(action_mode="continuous", seed=5)
        bot.reset(obs, info)
        for _ in range(4):
            obs, reward, terminated, truncated, info = env.step(bot.act(obs, info))
            assert env.observation_space.contains(obs)
            assert np.isfinite(reward)
            if terminated or truncated:
                break


def test_factdit_engine_rollout_context_noise_stabilization() -> None:
    model = _make_tiny_factdit(seed=19)
    # Give patch_embed/final_layer non-zero weights so history latent changes propagate visibly.
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim >= 2:
                torch.nn.init.normal_(p, mean=0.0, std=0.05)
        last_linear = model.telemetry_head.net[-1]
        assert isinstance(last_linear, torch.nn.Linear)
        last_linear.bias[:10] = 3.0

    vae = MockImageVAE(seed=1)

    def _run_two_steps(ctx_noise: float) -> tuple[np.ndarray, np.ndarray]:
        cfg = DreamedEnvConfig(
            scenario=ScenarioConfig(context_frames=3, max_episode_steps=8),
            engine=EngineConfig(
                backend="factdit",
                vae_backend="mock",
                device="cpu",
                num_denoise_steps=2,
                causal_window=6,
                anchor_frames=1,
                rollout_context_noise=ctx_noise,
                decode_rgb=False,
            ),
            observation=ObservationConfig(mode="latent"),
            action=ActionConfig(mode="continuous"),
        )
        eng = FactDiTWorldEngine(cfg, model=model, vae=vae)
        eng.reset(seed=123)
        act = {"delta_pitch": 0.0, "delta_yaw": 2.0, "buttons": np.zeros(12, dtype=np.float32), "weapon_class": 0}
        s1 = eng.step(act).latent
        s2 = eng.step(act).latent
        return s1, s2

    s1_zero, s2_zero = _run_two_steps(0.0)
    s1_noisy, s2_noisy = _run_two_steps(0.10)

    # On step 1, all history frames are clean GT context frames (`idx < 3`), so step 1 is identical.
    np.testing.assert_allclose(s1_zero, s1_noisy, atol=1e-6)
    # On step 2, generated frame `idx == 3` enters history and receives `rollout_context_noise=0.10`.
    assert not np.allclose(s2_zero, s2_noisy, atol=1e-6)


# ---------------------------------------------------------------------------
# 5. RewardComputer Terms & Stage 1 SetIQLCritic Shaping
# ---------------------------------------------------------------------------


def test_reward_computer_all_terms_and_critic_potential() -> None:
    rcfg = RewardConfig(
        damage_dealt_weight=0.01,
        damage_taken_weight=-0.01,
        kill_reward=1.0,
        death_penalty=-1.0,
        bomb_plant_reward=0.5,
        survival_step_reward=0.002,
        critic_shaping_weight=2.0,
        critic_gamma=0.9,
    )
    values = [0.2, 0.5]
    cursor = {"i": 0}

    def _mock_critic(_tel: Any) -> float:
        v = values[min(cursor["i"], len(values) - 1)]
        cursor["i"] += 1
        return v

    rc = RewardComputer(rcfg, ego_slot=0, ego_team="CT", critic=_mock_critic)
    init_tel = {
        "alive": np.ones(10, dtype=bool),
        "player_positions": np.zeros((10, 3), dtype=np.float32),
        "player_hp": np.full(10, 100.0, dtype=np.float32),
        "bomb_planted": False,
        "bomb_coords": np.zeros(3, dtype=np.float32),
    }
    rc.reset(init_tel, map_name="de_dust2")

    # Step 1: Enemy 5 dies (100 -> 0 HP), Ego 0 takes 25 dmg (100 -> 75 HP), Enemy T plants bomb.
    next_alive = np.ones(10, dtype=bool)
    next_alive[5] = False
    next_hp = np.full(10, 100.0, dtype=np.float32)
    next_hp[0] = 75.0
    next_hp[5] = 0.0
    step1_tel = {
        **init_tel,
        "alive": next_alive,
        "player_hp": next_hp,
        "bomb_planted": True,
    }
    total, terms = rc.compute(step1_tel, step=1)
    assert set(terms.keys()) == set(REWARD_TERM_NAMES)
    assert terms["damage_dealt"] == pytest.approx(1.0)
    assert terms["damage_taken"] == pytest.approx(-0.25)
    assert terms["kill"] == pytest.approx(1.0)
    assert terms["death"] == pytest.approx(0.0)
    assert terms["bomb_event"] == pytest.approx(-0.5)  # CT penalized when T plants
    assert terms["survival_step"] == pytest.approx(0.002)
    assert terms["critic_potential"] == pytest.approx(2.0 * (0.9 * 0.5 - 0.2))
    assert total == pytest.approx(sum(terms.values()))

    # Step 2: Ego dies -> death penalty, survival_step == 0.0.
    dead_alive = next_alive.copy()
    dead_alive[0] = False
    step2_tel = {**step1_tel, "alive": dead_alive}
    _, terms2 = rc.compute(step2_tel, step=2)
    assert terms2["death"] == pytest.approx(-1.0)
    assert terms2["survival_step"] == pytest.approx(0.0)


def test_reward_computer_with_real_set_iql_critic() -> None:
    torch.manual_seed(0)
    critic = SetIQLCritic(SetIQLCriticConfig(hidden_dim=32, num_heads=4, num_set_layers=1))
    critic.eval()

    rcfg = RewardConfig(critic_shaping_weight=1.0, critic_gamma=0.994)
    rc = RewardComputer(rcfg, ego_slot=6, ego_team="T", critic=critic)
    tel0 = {
        "alive": np.ones(10, dtype=bool),
        "player_positions": np.zeros((10, 3), dtype=np.float32),
        "player_hp": np.full(10, 100.0, dtype=np.float32),
        "bomb_planted": False,
        "bomb_coords": np.array([200.0, 100.0, 0.0], dtype=np.float32),
    }
    rc.reset(tel0, map_name="de_mirage")

    tel1 = {**tel0, "bomb_planted": True}
    total, terms = rc.compute(tel1, step=1)
    assert terms["bomb_event"] == pytest.approx(0.5)  # T rewarded for planting
    assert np.isfinite(terms["critic_potential"])
    assert np.isfinite(total)


# ---------------------------------------------------------------------------
# 6. Termination, Horizon (up to 160), and Drift Truncation Guardrails
# ---------------------------------------------------------------------------


def test_horizon_160_steps_and_drift_guardrails() -> None:
    # 1. Full 160-step (20 s @ 8 Hz) horizon rollout truncates cleanly at step 160.
    cfg_160 = _make_mock_env_config(scenario={"max_episode_steps": 160})
    with DreamedCS2Env(cfg_160) as env:
        obs, info = env.reset(seed=0)
        noop = NoopBot(action_mode="discrete")
        steps = 0
        terminated = False
        truncated = False
        while not (terminated or truncated):
            obs, _, terminated, truncated, info = env.step(noop.act(obs, info))
            steps += 1
        assert steps == 160
        assert not terminated
        assert truncated
        assert info["truncation_reason"] == "max_episode_steps"
        assert info["episode"]["survival_seconds"] == pytest.approx(20.0)

    # 2. Latent norm drift guardrail (`latent_rms > max_latent_norm`).
    cfg_drift = _make_mock_env_config(
        scenario={"max_episode_steps": 50},
        engine={"max_latent_norm": 2.0},
    )
    with DreamedCS2Env(cfg_drift) as env:
        obs, info = env.reset(seed=0, options={"context": {"drift_growth": 3.0}})
        noop = NoopBot(action_mode="discrete")
        for _ in range(10):
            obs, _, terminated, truncated, info = env.step(noop.act(obs, info))
            if truncated:
                break
        assert truncated
        assert not terminated
        assert info["truncation_reason"] == "latent_drift"

    # 3. Non-finite latent guardrail (`inject_nan_at_step`).
    with DreamedCS2Env(cfg_drift) as env:
        obs, info = env.reset(seed=0, options={"context": {"inject_nan_at_step": 2}})
        noop = NoopBot(action_mode="discrete")
        _, r1, term1, trunc1, _ = env.step(noop.act(obs, info))
        assert not term1 and not trunc1 and np.isfinite(r1)
        _, r2, term2, trunc2, info2 = env.step(noop.act(obs, info))
        assert not term2
        assert trunc2
        assert r2 == 0.0
        assert info2["truncation_reason"] == "non_finite_latent"


def test_ego_death_termination() -> None:
    cfg = _make_mock_env_config(
        scenario={"num_views": 2, "ego_slot": 0, "ego_team": "CT"},
        action={"opponent_controller": "replay"},
    )
    alive = np.zeros(10, dtype=bool)
    alive[0] = True
    alive[5] = True
    # View 0 = slot 0 (CT), View 1 = slot 1 -> make slot 1 an enemy T facing slot 0 at close range!
    is_ct = np.array([True, False, True, True, True, False, False, False, False, False], dtype=bool)
    alive[1] = True
    pos = np.zeros((10, 3), dtype=np.float32)
    pos[0] = [-100.0, 0.0, 0.0]
    pos[1] = [100.0, 0.0, 0.0]  # T facing yaw=180 (-X) directly at slot 0!
    hp = np.full(10, 100.0, dtype=np.float32)
    hp[0] = 20.0

    fire_btns = np.zeros((2, 4, 12), dtype=np.float32)
    fire_btns[1, :, BUTTON_INDEX["fire"]] = 1.0
    replay_acts = {
        "delta_pitch": np.zeros((2, 4), dtype=np.float32),
        "delta_yaw": np.zeros((2, 4), dtype=np.float32),
        "buttons": fire_btns,
        "weapon_select": np.zeros((2, 4), dtype=np.int64),
    }

    with DreamedCS2Env(cfg) as env:
        obs, info = env.reset(
            seed=1,
            options={
                "context": {"alive": alive, "is_ct": is_ct, "player_positions": pos, "player_hp": hp},
                "replay_view_actions": replay_acts,
            },
        )
        _, reward, terminated, truncated, info = env.step(NoopBot().act(obs, info))
        assert terminated
        assert not truncated
        assert info["termination_reason"] == "ego_death"
        assert info["reward_terms"]["death"] == pytest.approx(-1.0)
        assert reward < 0.0


# ---------------------------------------------------------------------------
# 7. Seed Determinism, Stage2PolicyBot, Shard Sampling, & Benchmark CLI
# ---------------------------------------------------------------------------


def test_seed_determinism_and_evaluate_bot() -> None:
    cfg = _make_mock_env_config(scenario={"max_episode_steps": 12})
    with DreamedCS2Env(cfg) as env1, DreamedCS2Env(cfg) as env2:
        bot1 = RandomBot(action_mode="discrete", seed=77)
        bot2 = RandomBot(action_mode="discrete", seed=77)
        rep1 = evaluate_bot(env1, bot1, num_episodes=4, seed=500)
        rep2 = evaluate_bot(env2, bot2, num_episodes=4, seed=500)
        assert rep1["mean_return"] == pytest.approx(rep2["mean_return"])
        assert rep1["episodes"] == rep2["episodes"]

        rep_diff = evaluate_bot(env2, bot2, num_episodes=4, seed=999)
        assert rep_diff["episodes"] != rep1["episodes"]


def test_stage2_policy_bot_and_checkpoint_loading(tmp_path: Path) -> None:
    torch.manual_seed(0)
    p_cfg = VisualActionPolicyConfig(
        backbone="vit_s",
        pretrained=False,
        d_model=32,
        n_layers=1,
        n_heads=4,
        use_aux_heads=False,
    )
    policy = VisualActionPolicy(p_cfg)
    ckpt_path = tmp_path / "tiny_stage2.pt"
    torch.save(
        {
            "model_state_dict": policy.state_dict(),
            "config": {
                "model": {
                    "backbone": "vit_s",
                    "pretrained": False,
                    "d_model": 32,
                    "n_layers": 1,
                    "n_heads": 4,
                    "use_aux_heads": False,
                }
            },
        },
        ckpt_path,
    )

    cfg = _make_mock_env_config(scenario={"max_episode_steps": 4})
    bot = load_bot_from_spec(f"stage2:{ckpt_path}", cfg, device="cpu")
    assert isinstance(bot, Stage2PolicyBot)
    assert isinstance(bot, BotPolicy)

    with DreamedCS2Env(cfg) as env:
        summary = evaluate_bot(env, bot, num_episodes=2, seed=10)
        assert summary["num_episodes"] == 2
        assert summary["drift_free_survival_rate"] == pytest.approx(1.0)

    # Verify ReplayBot as well.
    recorded = [{"pitch_bin": 30, "yaw_bin": 34, "buttons": np.zeros(12), "weapon_class": 1}]
    r_bot = ReplayBot(recorded, action_mode="discrete")
    r_bot.reset({}, {})
    a0 = r_bot.act({}, {})
    a1 = r_bot.act({}, {})
    assert a0["pitch_bin"] == 30 and a0["weapon_class"] == 1
    assert a1["pitch_bin"] == 32 and a1["weapon_class"] == 0


def test_shard_sampling_and_benchmark_cli_with_custom_bot(tmp_path: Path) -> None:
    # 1. Save a valid Stage 3 `.pt` latent shard and verify `DreamedCS2Env` samples context from `shards_dir`.
    shards_dir = tmp_path / "shards"
    t_len = 6
    vm = torch.from_numpy(build_cs2_view_matrix([-200.0, 0.0, 64.0], 0.0, 0.0)).view(1, 1, 4, 4).expand(1, t_len, 4, 4).clone()
    proj = torch.from_numpy(build_cs2_projection()).view(1, 1, 4, 4).expand(1, t_len, 4, 4).clone()
    shard_payload = {
        "latents": torch.zeros((1, t_len, 4, 18, 32), dtype=torch.float16),
        "delta_pitch": torch.zeros((1, t_len), dtype=torch.float32),
        "delta_yaw": torch.zeros((1, t_len), dtype=torch.float32),
        "buttons": torch.zeros((1, t_len, 12), dtype=torch.uint8),
        "weapon_select": torch.zeros((1, t_len), dtype=torch.int64),
        "is_scoped": torch.zeros((1, t_len), dtype=torch.bool),
        "fx": torch.full((1, t_len), 0.75, dtype=torch.float32),
        "view_matrix": vm,
        "projection": proj,
        "valid_frames": torch.ones((1, t_len), dtype=torch.bool),
        "camera_valid": torch.ones((1, t_len), dtype=torch.bool),
        "alive": torch.ones((t_len, 10), dtype=torch.bool),
        "player_positions": torch.zeros((t_len, 10, 3), dtype=torch.float32),
        "player_hp": torch.full((t_len, 10), 100.0, dtype=torch.float32),
        "bomb_planted": torch.zeros((t_len,), dtype=torch.bool),
        "bomb_coords": torch.zeros((t_len, 3), dtype=torch.float32),
    }
    save_world_latent_shard(shard_payload, shards_dir / "shard_000.pt")

    # 2. Write a custom user bot Python module (`custom_bot.py:make_bot`).
    bot_file = tmp_path / "custom_bot.py"
    bot_file.write_text(
        "import numpy as np\n"
        "class StrafeFireBot:\n"
        "    def reset(self, obs, info):\n"
        "        self.t = 0\n"
        "    def act(self, obs, info):\n"
        "        self.t += 1\n"
        "        btns = np.zeros(12, dtype=np.float32)\n"
        "        btns[3 if self.t % 2 == 0 else 2] = 1.0\n"
        "        btns[7] = 1.0\n"
        "        return {'pitch_bin': 32, 'yaw_bin': 32, 'buttons': btns, 'weapon_class': 1}\n"
        "def make_bot(config=None):\n"
        "    return StrafeFireBot()\n",
        encoding="utf-8",
    )

    out_json = tmp_path / "report.json"
    out_md = tmp_path / "report.md"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_env_benchmark.py"),
            "--config",
            str(REPO_ROOT / "configs" / "env_sandbox.yaml"),
            "--backend",
            "mock",
            "--vae-backend",
            "mock",
            "--device",
            "cpu",
            "--shards-dir",
            str(shards_dir),
            "--allow-unsafe-pickle",
            "--max-episode-steps",
            "6",
            "--episodes",
            "2",
            "--bot",
            "noop",
            "--bot",
            f"{bot_file}:make_bot",
            "--output-json",
            str(out_json),
            "--output-markdown",
            str(out_md),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "StrafeFireBot" not in proc.stdout or "make_bot" in proc.stdout
    assert out_json.exists() and out_md.exists()

    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(report["results"]) == 2
    assert report["results"][0]["bot_spec"] == "noop"
    assert report["results"][1]["bot_class"] == "StrafeFireBot"
    assert "| Bot | Episodes |" in out_md.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 8. Audit Regression Tests (P1 #1..#6 and P2 #7..#10)
# ---------------------------------------------------------------------------


def _make_shard_payload(
    *,
    num_views: int = 1,
    t_len: int = 6,
    latent_fill: float = 0.0,
    weapon_cls_val: int = 0,
    pov_ids: list[int] | None = None,
    is_ct_views: list[bool] | None = None,
) -> dict[str, torch.Tensor]:
    vm = (
        torch.from_numpy(build_cs2_view_matrix([-200.0, 0.0, 64.0], 0.0, 0.0))
        .view(1, 1, 4, 4)
        .expand(num_views, t_len, 4, 4)
        .clone()
    )
    proj = (
        torch.from_numpy(build_cs2_projection())
        .view(1, 1, 4, 4)
        .expand(num_views, t_len, 4, 4)
        .clone()
    )
    lat = torch.full((num_views, t_len, 4, 18, 32), latent_fill, dtype=torch.float16)
    for v_i in range(num_views):
        lat[v_i] = float(latent_fill + v_i * 0.25)

    payload: dict[str, torch.Tensor] = {
        "latents": lat,
        "delta_pitch": torch.zeros((num_views, t_len), dtype=torch.float32),
        "delta_yaw": torch.full((num_views, t_len), 5.0, dtype=torch.float32),
        "buttons": torch.zeros((num_views, t_len, 12), dtype=torch.uint8),
        "weapon_select": torch.full((num_views, t_len), weapon_cls_val, dtype=torch.int64),
        "is_scoped": torch.zeros((num_views, t_len), dtype=torch.bool),
        "fx": torch.full((num_views, t_len), 0.75, dtype=torch.float32),
        "view_matrix": vm,
        "projection": proj,
        "valid_frames": torch.ones((num_views, t_len), dtype=torch.bool),
        "camera_valid": torch.ones((num_views, t_len), dtype=torch.bool),
        "alive": torch.ones((t_len, 10), dtype=torch.bool),
        "player_positions": torch.zeros((t_len, 10, 3), dtype=torch.float32),
        "player_hp": torch.full((t_len, 10), 100.0, dtype=torch.float32),
        "bomb_planted": torch.zeros((t_len,), dtype=torch.bool),
        "bomb_coords": torch.zeros((t_len, 3), dtype=torch.float32),
    }
    if pov_ids is not None:
        payload["pov_ids"] = torch.tensor(pov_ids, dtype=torch.int64)
    if is_ct_views is not None:
        payload["is_ct"] = torch.tensor(is_ct_views, dtype=torch.bool)
    return payload


def test_p1_1_shard_ego_view_reorder_and_per_view_is_ct_alignment() -> None:
    model = _make_tiny_factdit(seed=3)
    vae = MockImageVAE(seed=2)

    # Part A: 4-view shard with pov_ids=[2, 5, 7, 9] and configured ego_slot=7 -> view 2 moved to view 0.
    ctx_4v = _make_shard_payload(
        num_views=4,
        t_len=4,
        latent_fill=0.1,
        pov_ids=[2, 5, 7, 9],
        is_ct_views=[True, False, False, False],
    )
    cfg_2v = DreamedEnvConfig(
        scenario=ScenarioConfig(ego_slot=7, ego_team="T", num_views=2, context_frames=4, max_episode_steps=8),
        engine=EngineConfig(backend="factdit", vae_backend="mock", device="cpu", num_denoise_steps=1),
        action=ActionConfig(mode="discrete", opponent_controller="noop"),
    )
    engine = FactDiTWorldEngine(cfg_2v, model=model, vae=vae)
    with DreamedCS2Env(cfg_2v, engine=engine) as env:
        obs, info = env.reset(seed=0, options={"context": ctx_4v})
        expected_lat = ctx_4v["latents"][2, -1].float().numpy()
        np.testing.assert_allclose(obs["latent"], expected_lat, atol=1e-5)
        assert info["ego_slot"] == 7
        assert obs["ego_slot"] == 7
        assert info["ego_team"] == "T"
        assert info["telemetry"]["is_ct"].shape == (10,)
        assert bool(info["telemetry"]["is_ct"][7]) is False
        assert info["engine_extra"]["view_player_slots"] == [7, 2]

    # Part B: 1-view shard with pov_ids=[6] and per-view `is_ct` shape (1,) on 10-player telemetry.
    ctx_1v = _make_shard_payload(
        num_views=1,
        t_len=4,
        pov_ids=[6],
        is_ct_views=[False],
    )
    # Kill slot 0 while keeping slot 6 alive: since view 0 is slot 6, episode must NOT report ego_death!
    ctx_1v["alive"][:, 0] = False
    ctx_1v["player_hp"][:, 0] = 0.0
    cfg_1v = _make_mock_env_config(scenario={"ego_slot": 0, "ego_team": "CT", "num_views": 1})
    with DreamedCS2Env(cfg_1v) as env_1v:
        obs1, info1 = env_1v.reset(seed=0, options={"context": ctx_1v})
        assert info1["ego_slot"] == 6
        assert obs1["ego_slot"] == 6
        assert info1["ego_team"] == "T"
        assert info1["telemetry"]["is_ct"].shape == (10,)
        _, _, terminated, _, step_info = env_1v.step(NoopBot().act(obs1, info1))
        assert not terminated
        assert step_info["termination_reason"] != "ego_death"


def test_p1_2_nan_cutoff_sanitizes_terminal_observation() -> None:
    for mode in ("rgb", "latent", "rgb+telemetry"):
        decode_rgb = mode != "latent"
        cfg = _make_mock_env_config(
            engine={"decode_rgb": decode_rgb},
            observation={"mode": mode},
        )
        with DreamedCS2Env(cfg) as env:
            obs, info = env.reset(seed=5, options={"context": {"inject_nan_at_step": 2}})
            assert env.observation_space.contains(obs)
            noop = NoopBot(action_mode="discrete")
            obs1, _, term1, trunc1, _ = env.step(noop.act(obs, info))
            assert not term1 and not trunc1
            assert env.observation_space.contains(obs1)

            obs2, r2, term2, trunc2, info2 = env.step(noop.act(obs1, info))
            assert trunc2 and not term2
            assert r2 == 0.0
            assert info2["is_finite"] is False
            assert info2["truncation_reason"] == "non_finite_latent"
            assert env.observation_space.contains(obs2)


def test_p1_3_stage1_critic_raw_units_and_norm_stats_json(tmp_path: Path) -> None:
    tel = {
        "alive": np.array([True, True, True, True, False, True, True, False, False, False], dtype=bool),
        "player_positions": np.zeros((10, 3), dtype=np.float32),
        "player_hp": np.array([85, 100, 100, 100, 0, 90, 60, 0, 0, 0], dtype=np.float32),
        "bomb_planted": True,
        "bomb_coords": np.array([420.0, -180.0, 16.0], dtype=np.float32),
    }
    tel["player_positions"][0] = [-350.0, 120.0, 8.0]

    own_raw, own_mask, _, _, global_raw, ego_idx = build_stage1_critic_inputs(
        tel,
        ego_slot=0,
        ego_team="CT",
        map_name="de_mirage",
        step=16,
        step_hz=8,
        norm_stats=None,
        time_since_plant_sec=3.5,
    )
    p_pos_x = PARQUET_PLAYER_FEATURE_NAMES.index("pos_x")
    p_hp = PARQUET_PLAYER_FEATURE_NAMES.index("health")
    g_own_alive = PARQUET_GLOBAL_FEATURE_NAMES.index("own_alive_count")
    g_own_hp = PARQUET_GLOBAL_FEATURE_NAMES.index("own_hp_total")
    g_bomb_x = PARQUET_GLOBAL_FEATURE_NAMES.index("bomb_pos_x")
    g_map_mirage = PARQUET_GLOBAL_FEATURE_NAMES.index("map_de_mirage")

    assert ego_idx == 0
    assert own_raw[0, p_pos_x] == pytest.approx(-350.0)
    assert own_raw[0, p_hp] == pytest.approx(85.0)
    assert global_raw[g_own_alive] == pytest.approx(4.0)
    assert global_raw[g_own_hp] == pytest.approx(385.0)
    assert global_raw[g_bomb_x] == pytest.approx(420.0)
    assert global_raw[g_map_mirage] == pytest.approx(1.0)

    p_mean = np.where(PLAYER_UNSCALED_MASK, 0.0, 50.0).astype(np.float32)
    p_std = np.where(PLAYER_UNSCALED_MASK, 1.0, 100.0).astype(np.float32)
    g_mean = np.where(GLOBAL_UNSCALED_MASK, 0.0, 20.0).astype(np.float32)
    g_std = np.where(GLOBAL_UNSCALED_MASK, 1.0, 50.0).astype(np.float32)
    ns = NormStats(player_mean=p_mean, player_std=p_std, global_mean=g_mean, global_std=g_std)
    ns_path = ns.save_json(tmp_path / "norm_stats.json")

    own_norm, _, _, _, global_norm, _ = build_stage1_critic_inputs(
        tel,
        ego_slot=0,
        ego_team="CT",
        map_name="de_mirage",
        step=16,
        step_hz=8,
        norm_stats=ns,
        time_since_plant_sec=3.5,
    )
    assert own_norm[0, p_pos_x] == pytest.approx((-350.0 - 50.0) / 100.0)
    assert own_norm[0, p_hp] == pytest.approx((85.0 - 50.0) / 100.0)
    assert global_norm[g_own_hp] == pytest.approx((385.0 - 20.0) / 50.0)
    assert global_norm[g_map_mirage] == pytest.approx(1.0)
    assert np.all(own_norm[~own_mask] == 0.0)

    torch.manual_seed(11)
    critic = SetIQLCritic(
        SetIQLCriticConfig(
            player_dim=PLAYER_FEATURE_DIM,
            global_dim=GLOBAL_FEATURE_DIM,
            hidden_dim=32,
            num_heads=4,
            num_set_layers=1,
        )
    )
    rcfg = RewardConfig(critic_shaping_weight=1.0, critic_norm_stats=str(ns_path))
    rc = RewardComputer(rcfg, ego_slot=0, ego_team="CT", critic=critic)
    assert rc.norm_stats is not None
    rc.reset(tel, map_name="de_mirage")
    tel_next = {**tel, "player_hp": np.array([85, 100, 100, 100, 0, 20, 0, 0, 0, 0], dtype=np.float32)}
    _, terms = rc.compute(tel_next, step=1)
    assert np.isfinite(terms["critic_potential"]) and terms["critic_potential"] != 0.0


def test_p1_4_per_map_shard_filtering_and_manifest_map_reporting(tmp_path: Path) -> None:
    shards_dir = tmp_path / "mapped_shards"
    save_world_latent_shard(
        _make_shard_payload(t_len=6, latent_fill=0.25),
        shards_dir / "match=m1" / "shard_000.pt",
    )
    save_world_latent_shard(
        _make_shard_payload(t_len=6, latent_fill=0.75),
        shards_dir / "match=m2" / "shard_000.pt",
    )
    manifest = pd.DataFrame(
        [
            {"shard_file": "match=m1/shard_000.pt", "index_in_shard": 0, "map": "de_dust2"},
            {"shard_file": "match=m2/shard_000.pt", "index_in_shard": 0, "map": "de_inferno"},
        ]
    )
    manifest.to_parquet(shards_dir / "manifest.parquet", index=False)

    model = _make_tiny_factdit(seed=5)
    vae = MockImageVAE(seed=1)
    cfg = DreamedEnvConfig(
        scenario=ScenarioConfig(
            maps=("de_dust2", "de_inferno", "de_nuke"),
            context_frames=4,
            max_episode_steps=4,
            shards_dir=str(shards_dir),
        ),
        engine=EngineConfig(backend="factdit", vae_backend="mock", device="cpu", num_denoise_steps=1),
        action=ActionConfig(mode="discrete", opponent_controller="noop"),
    )
    engine = FactDiTWorldEngine(cfg, model=model, vae=vae)
    with DreamedCS2Env(cfg, engine=engine, allow_unsafe_pickle=True) as env:
        assert env.available_shard_maps == ("de_dust2", "de_inferno")

        obs_inf, info_inf = env.reset(seed=0, options={"map": "de_inferno"})
        assert info_inf["map_name"] == "de_inferno"
        assert obs_inf["map_name"] == "de_inferno"
        np.testing.assert_allclose(obs_inf["latent"], 0.75, atol=1e-3)

        # Requesting a map with zero shards raises ValueError instead of sampling the wrong map.
        with pytest.raises(ValueError, match="No shards found for requested map 'de_nuke'"):
            env.reset(seed=0, options={"map": "de_nuke"})

        # Unfiltered reset reports the sampled shard's true map (never 'de_nuke').
        for s in range(6):
            _, info_unfiltered = env.reset(seed=s)
            assert info_unfiltered["map_name"] in ("de_dust2", "de_inferno")

        # evaluate_bot defaults to available_shard_maps and reports accurate per_map keys.
        summary = evaluate_bot(env, NoopBot(), num_episodes=4, seed=10)
        assert set(summary["per_map"].keys()) == {"de_dust2", "de_inferno"}


def test_p1_5_policy_opponent_validation_and_shard_replay_baseline(tmp_path: Path) -> None:
    # Part A: multi-view opponent_controller='policy' without checkpoint/policy must raise ValueError.
    cfg_missing_opp = _make_mock_env_config(
        scenario={"num_views": 2},
        action={"opponent_controller": "policy"},
    )
    with pytest.raises(ValueError, match="opponent_controller='policy'"):
        DreamedCS2Env(cfg_missing_opp)

    # Providing opponent_checkpoint succeeds and runs distinct Stage2PolicyBot opponents.
    torch.manual_seed(0)
    p_cfg = VisualActionPolicyConfig(
        backbone="vit_s",
        pretrained=False,
        d_model=32,
        n_layers=1,
        n_heads=4,
        use_aux_heads=False,
    )
    policy = VisualActionPolicy(p_cfg)
    ckpt_path = tmp_path / "opp_stage2.pt"
    torch.save(
        {
            "model_state_dict": policy.state_dict(),
            "config": {
                "model": {
                    "backbone": "vit_s",
                    "pretrained": False,
                    "d_model": 32,
                    "n_layers": 1,
                    "n_heads": 4,
                    "use_aux_heads": False,
                }
            },
        },
        ckpt_path,
    )
    cfg_with_opp = _make_mock_env_config(
        scenario={"num_views": 2, "max_episode_steps": 3},
        action={"opponent_controller": "policy", "opponent_checkpoint": str(ckpt_path)},
    )
    with DreamedCS2Env(cfg_with_opp) as env_opp:
        obs, info = env_opp.reset(seed=0)
        assert info["opponent_controller"] == "policy"
        env_opp.step(NoopBot().act(obs, info))

    # Part B: ReplayBot without recorded actions raises ValueError; with shard tail it replays actions.
    cfg_no_shards = _make_mock_env_config(scenario={"max_episode_steps": 3})
    with DreamedCS2Env(cfg_no_shards) as env_ns:
        with pytest.raises(ValueError, match="ReplayBot has no recorded replay actions"):
            evaluate_bot(env_ns, ReplayBot(action_mode="discrete"), num_episodes=1, seed=0)

    shards_dir = tmp_path / "replay_shards"
    shard_payload = _make_shard_payload(num_views=1, t_len=12, weapon_cls_val=3)
    shard_payload["buttons"][0, 8:, BUTTON_INDEX["forward"]] = 1
    save_world_latent_shard(shard_payload, shards_dir / "shard_000.pt")

    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_env_benchmark.py"),
            "--backend",
            "mock",
            "--vae-backend",
            "mock",
            "--device",
            "cpu",
            "--shards-dir",
            str(shards_dir),
            "--allow-unsafe-pickle",
            "--max-episode-steps",
            "3",
            "--episodes",
            "1",
            "--bot",
            "replay",
            "--format",
            "json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    cli_report = json.loads(proc.stdout)
    assert cli_report["results"][0]["bot_class"] == "ReplayBot"
    assert cli_report["results"][0]["summary"]["num_episodes"] == 1


def test_p1_6_objective_completion_rate_team_alignment() -> None:
    # Place CT slot 1 right on the planted bomb at (350, 0, 0) pressing `use` to defuse on step 1.
    is_ct = np.array([False, True, True, True, True, True, False, False, False, False], dtype=bool)
    alive = np.ones(10, dtype=bool)
    pos = np.zeros((10, 3), dtype=np.float32)
    pos[0] = [-300.0, 0.0, 0.0]  # T ego at slot 0
    pos[1] = [350.0, 0.0, 0.0]   # CT defuser at slot 1 on bomb
    bomb_coords = np.array([350.0, 0.0, 0.0], dtype=np.float32)

    use_btns = np.zeros((2, 4, 12), dtype=np.float32)
    use_btns[1, :, BUTTON_INDEX["use"]] = 1.0
    replay_acts = {
        "delta_pitch": np.zeros((2, 4), dtype=np.float32),
        "delta_yaw": np.zeros((2, 4), dtype=np.float32),
        "buttons": use_btns,
        "weapon_class": np.zeros((2, 4), dtype=np.int64),
    }

    # 1. T-side ego loses to CT defuse -> objective_completed MUST be False!
    cfg_t = _make_mock_env_config(
        scenario={"num_views": 2, "ego_slot": 0, "ego_team": "T"},
        action={"opponent_controller": "replay"},
    )
    with DreamedCS2Env(cfg_t) as env_t:
        obs, info = env_t.reset(
            seed=0,
            options={
                "context": {
                    "alive": alive,
                    "is_ct": is_ct,
                    "player_positions": pos,
                    "bomb_planted": True,
                    "bomb_coords": bomb_coords,
                },
                "replay_view_actions": replay_acts,
            },
        )
        _, _, terminated, _, step_info = env_t.step(NoopBot().act(obs, info))
        assert terminated
        assert step_info["termination_reason"] == "objective_resolved"
        assert step_info["reward_terms"]["bomb_event"] == pytest.approx(-0.5)
        assert step_info["episode"]["objective_completed"] is False

    # 2. CT-side ego defuses the planted bomb -> objective_completed MUST be True!
    cfg_ct = _make_mock_env_config(scenario={"num_views": 1, "ego_slot": 1, "ego_team": "CT"})
    with DreamedCS2Env(cfg_ct) as env_ct:
        obs_ct, _ = env_ct.reset(
            seed=0,
            options={
                "context": {
                    "alive": alive,
                    "is_ct": is_ct,
                    "player_positions": pos,
                    "bomb_planted": True,
                    "bomb_coords": bomb_coords,
                }
            },
        )
        defuse_act = {"pitch_bin": 32, "yaw_bin": 32, "buttons": np.zeros(12, dtype=np.float32), "weapon_class": 0}
        defuse_act["buttons"][BUTTON_INDEX["use"]] = 1.0
        _, _, term_ct, _, info_ct = env_ct.step(defuse_act)
        assert term_ct
        assert info_ct["reward_terms"]["bomb_event"] == pytest.approx(0.5)
        assert info_ct["episode"]["objective_completed"] is True


def test_p2_7_shard_replay_weapon_class_not_double_encoded(tmp_path: Path) -> None:
    # Class 1 in Stage 3 shards is AK-47 (`CANONICAL_WEAPON_IDS[1] == 7`).
    # Re-encoding `1` through `encode_weapon_select` would mistakenly treat `1` as Deagle (class 5)!
    shards_dir = tmp_path / "wpn_shards"
    shard = _make_shard_payload(num_views=2, t_len=6, weapon_cls_val=1)
    save_world_latent_shard(shard, shards_dir / "shard_000.pt")

    cfg = _make_mock_env_config(
        scenario={"num_views": 2, "context_frames": 4, "max_episode_steps": 2, "shards_dir": str(shards_dir)},
        action={"mode": "discrete", "opponent_controller": "replay"},
    )
    with DreamedCS2Env(cfg, allow_unsafe_pickle=True) as env:
        obs, info = env.reset(seed=0)
        assert info["replay_action"]["weapon_class"] == 1
        bot = ReplayBot(action_mode="discrete")
        bot.reset(obs, info)
        act = bot.act(obs, info)
        assert act["weapon_class"] == 1

        opp_acts = env._build_non_ego_actions(0)
        assert opp_acts[0]["weapon_class"] == 1


def test_p2_8_stage2_policy_bot_populates_continuous_prev_action_deltas() -> None:
    torch.manual_seed(0)
    p_cfg = VisualActionPolicyConfig(
        backbone="vit_s",
        pretrained=False,
        d_model=32,
        n_layers=1,
        n_heads=4,
        use_aux_heads=False,
    )
    policy = VisualActionPolicy(p_cfg)
    with torch.no_grad():
        policy.pitch_head.weight.zero_()
        policy.pitch_head.bias.fill_(-10.0)
        policy.pitch_head.bias[50] = 10.0
        policy.yaw_head.weight.zero_()
        policy.yaw_head.bias.fill_(-10.0)
        policy.yaw_head.bias[10] = 10.0

    captured_prev: list[dict[str, torch.Tensor] | None] = []
    orig_forward = policy.forward

    def _spy_forward(rgb: torch.Tensor, prev_action: dict[str, torch.Tensor] | None = None, **kw: Any) -> Any:
        if prev_action is not None:
            captured_prev.append({k: v.clone() for k, v in prev_action.items()})
        else:
            captured_prev.append(None)
        return orig_forward(rgb, prev_action=prev_action, **kw)

    policy.forward = _spy_forward  # type: ignore[method-assign]

    bot = Stage2PolicyBot(policy, action_mode="discrete")
    rgb = np.zeros((144, 256, 3), dtype=np.uint8)
    bot.reset(rgb, {})
    a0 = bot.act(rgb, {})
    assert a0["pitch_bin"] == 50 and a0["yaw_bin"] == 10

    _ = bot.act(rgb, {})
    prev_step2 = captured_prev[-1]
    assert prev_step2 is not None
    assert bool(prev_step2["valid"][0, 1].item()) is True
    assert int(prev_step2["pitch_bin"][0, 1].item()) == 50
    assert int(prev_step2["yaw_bin"][0, 1].item()) == 10

    spec = ActionSpace()
    expected_dp = float(spec.dequantize_pitch(np.array(50)).item())
    expected_dy = float(spec.dequantize_yaw(np.array(10)).item())
    assert float(prev_step2["delta_pitch"][0, 1].item()) == pytest.approx(expected_dp, abs=1e-5)
    assert float(prev_step2["delta_yaw"][0, 1].item()) == pytest.approx(expected_dy, abs=1e-5)
    assert abs(expected_dp) > 1.0 and abs(expected_dy) > 1.0


def test_p2_9_factdit_engine_bf16_model_numpy_conversion() -> None:
    model = _make_tiny_factdit(seed=21).to(dtype=torch.bfloat16)
    vae = MockImageVAE(seed=4).to(dtype=torch.bfloat16)
    cfg = DreamedEnvConfig(
        scenario=ScenarioConfig(context_frames=3, max_episode_steps=4),
        engine=EngineConfig(
            backend="factdit",
            vae_backend="mock",
            device="cpu",
            num_denoise_steps=2,
            causal_window=6,
            decode_rgb=True,
        ),
        observation=ObservationConfig(mode="rgb+telemetry"),
        action=ActionConfig(mode="discrete", opponent_controller="noop"),
    )
    engine = FactDiTWorldEngine(cfg, model=model, vae=vae)
    with DreamedCS2Env(cfg, engine=engine) as env:
        obs, info = env.reset(seed=0)
        assert env.observation_space.contains(obs)
        obs2, reward, _, _, info2 = env.step(NoopBot().act(obs, info))
        assert env.observation_space.contains(obs2)
        assert np.isfinite(reward)
        assert info2["telemetry"]["player_positions"].dtype == np.float32
        assert info2["telemetry"]["player_hp"].dtype == np.float32


def test_p2_10_non_ego_view_latent_drift_triggers_truncation() -> None:
    cfg = _make_mock_env_config(
        scenario={"num_views": 2, "max_episode_steps": 20},
        engine={"max_latent_norm": 2.0},
        action={"opponent_controller": "noop"},
    )
    with DreamedCS2Env(cfg) as env:
        # Only non-ego view 1 diverges (`drift_view=1`), while ego view 0 stays bounded (< 1.0).
        obs, info = env.reset(seed=0, options={"context": {"drift_growth": 5.0, "drift_view": 1}})
        noop = NoopBot(action_mode="discrete")
        obs, _, terminated, truncated, step_info = env.step(noop.act(obs, info))
        assert truncated
        assert not terminated
        assert step_info["truncation_reason"] == "latent_drift"
        per_view_rms = step_info["engine_extra"]["per_view_latent_rms"]
        assert per_view_rms[0] < 2.0
        assert per_view_rms[1] > 2.0

