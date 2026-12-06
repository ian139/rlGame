"""Stage 4c tests & CPU microbenchmark for batched KV-cached `FactDiTWorldEngine` and `VectorizedDreamedCS2Env`."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn

from cs2rl.data.schema import BUTTON_INDEX
from cs2rl.data.world_dataset import MockImageVAE
from cs2rl.env import (
    ActionConfig,
    CachedFactDiTWrapper,
    DreamedCS2Env,
    DreamedEnvConfig,
    EngineConfig,
    FactDiTWorldEngine,
    NoopBot,
    ObservationConfig,
    RandomBot,
    ScenarioConfig,
    VectorizedDreamedCS2Env,
)
from cs2rl.models.world_model import FactDiTConfig, FactDiTWorldModel


def _make_active_tiny_factdit(
    *,
    seed: int = 0,
    hidden_dim: int = 32,
    depth: int = 2,
    num_heads: int = 4,
    prediction_type: str = "v_prediction",
    context_noise_level: float = 0.0,
) -> FactDiTWorldModel:
    """Create a tiny `FactDiTWorldModel` with non-zero AdaLN gates so every block actively transforms tokens."""
    torch.manual_seed(seed)
    cfg = FactDiTConfig(
        latent_channels=4,
        latent_height=18,
        latent_width=32,
        patch_size=2,
        hidden_dim=hidden_dim,
        depth=depth,
        num_heads=num_heads,
        mlp_ratio=2.0,
        prediction_type=prediction_type,
        context_noise_level=context_noise_level,
        telemetry_enabled=True,
        telemetry_hidden_dim=hidden_dim,
    )
    model = FactDiTWorldModel(cfg)
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim >= 2:
                nn.init.normal_(p, mean=0.0, std=0.04)
            else:
                nn.init.normal_(p, mean=0.0, std=0.01)
        last_linear = model.telemetry_head.net[-1]
        assert isinstance(last_linear, nn.Linear)
        last_linear.bias[:10] = 3.0
        last_linear.bias[40:50] = 0.85
        last_linear.bias[50] = -3.0
    model.eval()
    model.requires_grad_(False)
    return model


class _SpyForbiddenVAE(nn.Module):
    """Spy VAE that fails immediately if `decode` is ever invoked."""

    def __init__(self) -> None:
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1), requires_grad=False)
        self.scaling_factor = 0.13025
        self.decode_calls = 0

    def decode(self, z: torch.Tensor) -> Any:  # pragma: no cover
        self.decode_calls += 1
        raise AssertionError("VAE.decode() must never be called when decode_rgb=False")


# ---------------------------------------------------------------------------
# 1. KV-Cache Numerical Equivalence & Verification That Past K/V Are Not Recomputed
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_views", [1, 2])
def test_cached_wrapper_numerical_equivalence_and_single_frame_qkv(num_views: int) -> None:
    model = _make_active_tiny_factdit(seed=17)
    wrapper = CachedFactDiTWrapper(model, compile_model=False)

    bsz, t_total = 2, 6
    gen = torch.Generator().manual_seed(99)
    latents = torch.randn((bsz, num_views, t_total, 4, 18, 32), generator=gen)
    taus = torch.rand((bsz, num_views, t_total), generator=gen) * 0.5
    valid_frames = torch.ones((bsz, num_views, t_total), dtype=torch.bool)
    # Mask a left-padded prefix on batch slot 0 to verify heterogeneous window masking as well.
    valid_frames[0, :, :2] = False

    cond = {
        "delta_pitch": torch.randn((bsz, num_views, t_total), generator=gen) * 5.0,
        "delta_yaw": torch.randn((bsz, num_views, t_total), generator=gen) * 15.0,
        "buttons": (torch.rand((bsz, num_views, t_total, 12), generator=gen) > 0.7).float(),
        "weapon_class": torch.randint(0, 10, (bsz, num_views, t_total), generator=gen),
        "is_scoped": torch.zeros((bsz, num_views, t_total), dtype=torch.bool),
        "fx": torch.full((bsz, num_views, t_total), 0.75),
        "plucker": torch.randn((bsz, num_views, t_total, 6, 18, 32), generator=gen) * 0.2,
        "valid_frames": valid_frames,
        "camera_valid": valid_frames.clone(),
    }

    with torch.no_grad():
        full_out = model(latents, taus, cond, return_aux=True)

        cond_ctx = {k: v[:, :, :-1] for k, v in cond.items()}
        cond_last = {k: v[:, :, -1:] for k, v in cond.items()}
        kv_cache, _ = wrapper.prefill_kv_cache(
            latents[:, :, :-1],
            taus[:, :, :-1],
            cond_ctx,
            return_aux=False,
        )
        assert kv_cache.num_frames == t_total - 1

        observed_temporal_seq_lens: list[int] = []
        hook = model.blocks[0].temporal_attn.qkv.register_forward_hook(
            lambda _mod, inp, _out: observed_temporal_seq_lens.append(int(inp[0].shape[1]))
        )
        try:
            cached_out, updated_cache = wrapper.step_with_kv_cache(
                latents[:, :, -1:],
                taus[:, :, -1:],
                cond_last,
                kv_cache,
                return_aux=True,
                append_to_cache=True,
            )
        finally:
            hook.remove()

    # Confirm temporal QKV projection only saw T_q=1 frame (not t_total=6 frames).
    assert observed_temporal_seq_lens == [1]
    assert updated_cache is not None and updated_cache.num_frames == t_total

    torch.testing.assert_close(cached_out.pred[:, :, 0], full_out.pred[:, :, -1], atol=1e-5, rtol=1e-5)
    for key, cached_t in cached_out.telemetry_pred.items():
        torch.testing.assert_close(cached_t[:, 0], full_out.telemetry_pred[key][:, -1], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    ("rollout_context_noise", "prediction_type"),
    [(0.0, "v_prediction"), (0.05, "v_prediction"), (0.05, "epsilon")],
)
def test_factdit_engine_kv_cached_vs_uncached_multi_step_rollout(
    rollout_context_noise: float,
    prediction_type: str,
) -> None:
    model = _make_active_tiny_factdit(seed=23, prediction_type=prediction_type)
    cfg = DreamedEnvConfig(
        scenario=ScenarioConfig(
            maps=("de_dust2",),
            num_views=2,
            context_frames=3,
            max_episode_steps=10,
        ),
        engine=EngineConfig(
            backend="factdit",
            vae_backend="mock",
            device="cpu",
            num_denoise_steps=4,
            causal_window=5,
            anchor_frames=2,
            rollout_context_noise=rollout_context_noise,
            decode_rgb=False,
        ),
        observation=ObservationConfig(mode="latent"),
        action=ActionConfig(mode="continuous", opponent_controller="noop"),
    )

    eng_cached = FactDiTWorldEngine(cfg, model=model, use_kv_cache=True)
    eng_uncached = FactDiTWorldEngine(cfg, model=model, use_kv_cache=False)

    r_cached = eng_cached.reset_batch(num_envs=2, seeds=[10, 20])
    r_uncached = eng_uncached.reset_batch(num_envs=2, seeds=[10, 20])
    for b in range(2):
        np.testing.assert_allclose(r_cached[b].all_latents, r_uncached[b].all_latents, atol=1e-5, rtol=1e-5)

    # Step 5 times so total_frames goes 4 -> 5 -> 6 -> 7 -> 8 (crossing causal_window=5 with anchor pinning).
    btns = np.zeros(12, dtype=np.float32)
    btns[BUTTON_INDEX["forward"]] = 1.0
    act_a = {"delta_pitch": 1.5, "delta_yaw": -4.0, "buttons": btns, "weapon_class": 1}
    act_b = {"delta_pitch": -1.0, "delta_yaw": 3.0, "buttons": np.zeros(12, dtype=np.float32), "weapon_class": 2}

    for _ in range(5):
        s_cached = eng_cached.step_batch([[act_a, act_b], [act_b, act_a]])
        s_uncached = eng_uncached.step_batch([[act_a, act_b], [act_b, act_a]])
        for b in range(2):
            np.testing.assert_allclose(
                s_cached[b].all_latents,
                s_uncached[b].all_latents,
                atol=1e-4,
                rtol=1e-4,
            )
            np.testing.assert_allclose(
                s_cached[b].telemetry["player_positions"],
                s_uncached[b].telemetry["player_positions"],
                atol=1e-3,
                rtol=1e-4,
            )
            np.testing.assert_allclose(
                s_cached[b].telemetry["player_hp"],
                s_uncached[b].telemetry["player_hp"],
                atol=1e-3,
                rtol=1e-4,
            )


# ---------------------------------------------------------------------------
# 2. Batched vs Single-Env Consistency (Mock & FactDiT Backends)
# ---------------------------------------------------------------------------


def test_vec_env_matches_independent_single_envs_mock_and_factdit() -> None:
    # Part A: MockWorldEngine with B=4 across rgb+telemetry and batched tensor actions.
    mock_cfg = DreamedEnvConfig(
        scenario=ScenarioConfig(
            maps=("de_dust2", "de_mirage", "de_inferno"),
            num_views=2,
            context_frames=4,
            max_episode_steps=12,
        ),
        engine=EngineConfig(backend="mock", vae_backend="mock", device="cpu", decode_rgb=True),
        observation=ObservationConfig(mode="rgb+telemetry"),
        action=ActionConfig(mode="discrete", opponent_controller="random"),
    )
    seeds = [101, 202, 303, 404]
    single_envs = [DreamedCS2Env(mock_cfg) for _ in seeds]
    bots = [RandomBot(action_mode="discrete", seed=50 + i) for i in range(len(seeds))]

    try:
        with VectorizedDreamedCS2Env(mock_cfg, num_envs=4, auto_reset=False) as vec_env:
            obs_batch, vec_infos = vec_env.reset(seeds=seeds)
            assert vec_env.observation_space.contains(obs_batch)

            single_obs_init = []
            for i, s in enumerate(seeds):
                o_i, inf_i = single_envs[i].reset(seed=s)
                bots[i].reset(o_i, inf_i)
                single_obs_init.append(o_i)
                assert vec_infos[i]["map_name"] == inf_i["map_name"]
                np.testing.assert_array_equal(obs_batch["rgb"][i], o_i["rgb"])
                np.testing.assert_allclose(obs_batch["latent"][i], o_i["latent"], atol=1e-6)

            for _ in range(6):
                per_slot_acts = [bots[i].act(single_obs_init[i], {}) for i in range(4)]
                batched_tensor_acts = {
                    "pitch_bin": torch.tensor([a["pitch_bin"] for a in per_slot_acts], dtype=torch.long),
                    "yaw_bin": torch.tensor([a["yaw_bin"] for a in per_slot_acts], dtype=torch.long),
                    "buttons": torch.tensor(
                        np.stack([a["buttons"] for a in per_slot_acts], axis=0),
                        dtype=torch.float32,
                    ),
                    "weapon_class": torch.tensor(
                        [a["weapon_class"] for a in per_slot_acts],
                        dtype=torch.long,
                    ),
                }
                obs_batch, rewards, terms, truncs, v_infos = vec_env.step(batched_tensor_acts)
                assert vec_env.observation_space.contains(obs_batch)

                for i in range(4):
                    o_i, r_i, term_i, trunc_i, inf_i = single_envs[i].step(per_slot_acts[i])
                    single_obs_init[i] = o_i
                    np.testing.assert_array_equal(obs_batch["rgb"][i], o_i["rgb"])
                    np.testing.assert_allclose(obs_batch["latent"][i], o_i["latent"], atol=1e-6)
                    assert float(rewards[i]) == pytest.approx(r_i, abs=1e-6)
                    assert bool(terms[i]) is term_i
                    assert bool(truncs[i]) is trunc_i
                    assert v_infos[i]["step"] == inf_i["step"]
    finally:
        for e in single_envs:
            e.close()

    # Part B: FactDiTWorldEngine with B=3 vs 3 standalone FactDiT DreamedCS2Envs.
    model = _make_active_tiny_factdit(seed=31)
    vae = MockImageVAE(seed=5)
    f_cfg = DreamedEnvConfig(
        scenario=ScenarioConfig(
            maps=("de_dust2", "de_nuke"),
            num_views=1,
            context_frames=3,
            max_episode_steps=8,
        ),
        engine=EngineConfig(
            backend="factdit",
            vae_backend="mock",
            device="cpu",
            num_denoise_steps=3,
            causal_window=6,
            anchor_frames=1,
            rollout_context_noise=0.05,
            decode_rgb=True,
        ),
        observation=ObservationConfig(mode="rgb+telemetry"),
        action=ActionConfig(mode="continuous", opponent_controller="noop"),
    )
    f_seeds = [11, 22, 33]
    f_vec_eng = FactDiTWorldEngine(f_cfg, model=model, vae=vae, use_kv_cache=True)
    f_single_envs = [
        DreamedCS2Env(f_cfg, engine=FactDiTWorldEngine(f_cfg, model=model, vae=vae, use_kv_cache=True))
        for _ in f_seeds
    ]
    f_bots = [RandomBot(action_mode="continuous", seed=70 + i) for i in range(3)]

    try:
        with VectorizedDreamedCS2Env(f_cfg, num_envs=3, auto_reset=False, engine=f_vec_eng) as f_vec:
            v_obs, _ = f_vec.reset(seeds=f_seeds)
            s_obs = []
            for i, s in enumerate(f_seeds):
                o_i, inf_i = f_single_envs[i].reset(seed=s)
                f_bots[i].reset(o_i, inf_i)
                s_obs.append(o_i)
                np.testing.assert_allclose(v_obs["latent"][i], o_i["latent"], atol=1e-5, rtol=1e-5)

            for _ in range(4):
                acts = [f_bots[i].act(s_obs[i], {}) for i in range(3)]
                v_obs, v_rew, v_term, v_trunc, _ = f_vec.step(acts)
                for i in range(3):
                    o_i, r_i, term_i, trunc_i, _ = f_single_envs[i].step(acts[i])
                    s_obs[i] = o_i
                    np.testing.assert_allclose(v_obs["latent"][i], o_i["latent"], atol=1e-4, rtol=1e-4)
                    assert float(v_rew[i]) == pytest.approx(r_i, abs=1e-4)
                    assert bool(v_term[i]) is term_i
                    assert bool(v_trunc[i]) is trunc_i
    finally:
        for e in f_single_envs:
            e.close()


# ---------------------------------------------------------------------------
# 3. Automatic Per-Slot Reset (`auto_reset=True`) & Heterogeneous Window Stepping
# ---------------------------------------------------------------------------


def test_auto_reset_stashes_final_observation_and_isolates_other_slots() -> None:
    # Slot 1 injects NaN at step 2 -> truncates & auto-resets at step 2 while slots 0 and 2 continue.
    cfg = DreamedEnvConfig(
        scenario=ScenarioConfig(maps=("de_dust2",), num_views=1, context_frames=3, max_episode_steps=10),
        engine=EngineConfig(backend="mock", vae_backend="mock", device="cpu", decode_rgb=True),
        observation=ObservationConfig(mode="rgb+telemetry"),
        action=ActionConfig(mode="discrete", opponent_controller="noop"),
    )

    ref_env0 = DreamedCS2Env(cfg)
    ref_obs0, _ = ref_env0.reset(seed=10)
    noop_act = NoopBot(action_mode="discrete").act(ref_obs0, {})

    try:
        with VectorizedDreamedCS2Env(cfg, num_envs=3, auto_reset=True) as vec_env:
            per_slot_opts = [
                None,
                {"context": {"inject_nan_at_step": 2}},
                None,
            ]
            obs_batch, _ = vec_env.reset(seeds=[10, 20, 30], options=per_slot_opts)
            acts = [noop_act, noop_act, noop_act]

            # Step 1: all 3 slots at step 1, none done.
            obs1, _, terms1, truncs1, infos1 = vec_env.step(acts)
            ref_obs0, _, _, _, _ = ref_env0.step(noop_act)
            assert not np.any(terms1) and not np.any(truncs1)
            assert list(obs1["step"]) == [1, 1, 1]
            assert "final_observation" not in infos1[1]
            np.testing.assert_allclose(obs1["latent"][0], ref_obs0["latent"], atol=1e-6)

            # Step 2: slot 1 truncates and auto-resets; slots 0 and 2 advance to step 2.
            obs2, rewards2, terms2, truncs2, infos2 = vec_env.step(acts)
            ref_obs0, ref_r0, _, _, _ = ref_env0.step(noop_act)

            assert list(truncs2) == [False, True, False]
            assert list(terms2) == [False, False, False]
            assert float(rewards2[1]) == 0.0
            assert infos2[1]["truncation_reason"] == "non_finite_latent"
            assert infos2[1]["episode"]["length"] == 2
            assert "final_observation" in infos2[1]
            assert vec_env.single_observation_space.contains(infos2[1]["final_observation"])
            assert infos2[1]["final_observation"]["step"] == 2

            # Returned obs_batch for slot 1 is ALREADY the fresh reset observation (step == 0)!
            assert list(obs2["step"]) == [2, 0, 2]
            assert vec_env.observation_space.contains(obs2)
            np.testing.assert_allclose(obs2["latent"][0], ref_obs0["latent"], atol=1e-6)
            assert float(rewards2[0]) == pytest.approx(ref_r0, abs=1e-6)

            # Step 3: slot 1 steps to 1 while slots 0 and 2 step to 3 seamlessly.
            obs3, _, _, _, _ = vec_env.step(acts)
            ref_obs0, _, _, _, _ = ref_env0.step(noop_act)
            assert list(obs3["step"]) == [3, 1, 3]
            np.testing.assert_allclose(obs3["latent"][0], ref_obs0["latent"], atol=1e-6)
    finally:
        ref_env0.close()


def test_factdit_heterogeneous_slot_reset_matches_single_env() -> None:
    """Verify KV-cached `FactDiTWorldEngine` handles heterogeneous `win_len` after partial `reset_slots`."""
    model = _make_active_tiny_factdit(seed=41)
    cfg = DreamedEnvConfig(
        scenario=ScenarioConfig(maps=("de_dust2",), num_views=1, context_frames=3, max_episode_steps=12),
        engine=EngineConfig(
            backend="factdit",
            vae_backend="mock",
            device="cpu",
            num_denoise_steps=3,
            causal_window=8,
            anchor_frames=1,
            rollout_context_noise=0.05,
            decode_rgb=False,
        ),
        observation=ObservationConfig(mode="latent"),
        action=ActionConfig(mode="discrete", opponent_controller="noop"),
    )
    vec_eng = FactDiTWorldEngine(cfg, model=model, use_kv_cache=True)
    ref_eng0 = FactDiTWorldEngine(cfg, model=model, use_kv_cache=True)
    ref_eng1_restarted = FactDiTWorldEngine(cfg, model=model, use_kv_cache=True)

    with (
        VectorizedDreamedCS2Env(cfg, num_envs=2, auto_reset=False, engine=vec_eng) as vec_env,
        DreamedCS2Env(cfg, engine=ref_eng0) as single0,
        DreamedCS2Env(cfg, engine=ref_eng1_restarted) as single1_new,
    ):
        vec_env.reset(seeds=[500, 600])
        single0.reset(seed=500)
        noop = NoopBot(action_mode="discrete").act(None, {})

        # Advance both slots by 3 steps (total_frames = 6).
        for _ in range(3):
            vec_env.step([noop, noop])
            single0.step(noop)

        # Reset ONLY slot 1 (total_frames = 3 on slot 1, while slot 0 remains at total_frames = 6).
        vec_env.reset_slots([1], seeds=[777])
        single1_new.reset(seed=777)

        for _ in range(2):
            v_obs, _, _, _, _ = vec_env.step([noop, noop])
            o0, _, _, _, _ = single0.step(noop)
            o1, _, _, _, _ = single1_new.step(noop)
            np.testing.assert_allclose(v_obs[0], o0, atol=1e-4, rtol=1e-4)
            np.testing.assert_allclose(v_obs[1], o1, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# 4. Latent-Only Mode (`decode_rgb=False`), Horizon Curriculum, bf16 & compile
# ---------------------------------------------------------------------------


def test_decode_rgb_false_completely_skips_vae() -> None:
    model = _make_active_tiny_factdit(seed=5)
    spy_vae = _SpyForbiddenVAE()
    cfg = DreamedEnvConfig(
        scenario=ScenarioConfig(maps=("de_dust2",), num_views=2, context_frames=3, max_episode_steps=3),
        engine=EngineConfig(
            backend="factdit",
            vae_backend="diffusers",  # Would fail to download if not skipped!
            device="cpu",
            num_denoise_steps=2,
            causal_window=6,
            decode_rgb=False,
        ),
        observation=ObservationConfig(mode="latent"),
        action=ActionConfig(mode="discrete", opponent_controller="noop"),
    )
    eng = FactDiTWorldEngine(cfg, model=model, vae=spy_vae)
    assert eng.vae is None
    assert spy_vae.decode_calls == 0

    with VectorizedDreamedCS2Env(cfg, num_envs=4, auto_reset=True, engine=eng) as vec_env:
        obs_batch, infos = vec_env.reset(seeds=10)
        assert obs_batch.shape == (4, 4, 18, 32)
        assert obs_batch.dtype == np.float32
        assert vec_env.observation_space.contains(obs_batch)
        assert all(inf["engine_extra"]["step"] == 0 for inf in infos)

        sampled_acts = vec_env.action_space.sample(np.random.default_rng(0))
        assert vec_env.action_space.contains(sampled_acts)
        for _ in range(4):
            obs_batch, rewards, _, _, _ = vec_env.step(sampled_acts)
            assert obs_batch.shape == (4, 4, 18, 32)
            assert np.all(np.isfinite(rewards))

    assert spy_vae.decode_calls == 0


def test_set_max_episode_steps_horizon_curriculum() -> None:
    cfg = DreamedEnvConfig(
        scenario=ScenarioConfig(maps=("de_dust2",), max_episode_steps=4),
        engine=EngineConfig(backend="mock", vae_backend="mock", device="cpu", decode_rgb=False),
        observation=ObservationConfig(mode="latent"),
        action=ActionConfig(mode="discrete", opponent_controller="noop"),
    )
    with VectorizedDreamedCS2Env(cfg, num_envs=2, auto_reset=True) as vec_env:
        vec_env.reset(seeds=[1, 2])
        acts = vec_env.action_space.sample(np.random.default_rng(3))

        for step_i in range(1, 5):
            _, _, _, truncs, infos = vec_env.step(acts)
            if step_i < 4:
                assert not np.any(truncs)
            else:
                assert np.all(truncs)
                assert all(inf["truncation_reason"] == "max_episode_steps" for inf in infos)

        # Ramp curriculum 40 -> 80 -> 160, then test truncation at 6 steps.
        assert vec_env.set_max_episode_steps(40) == 40
        assert vec_env.config.scenario.max_episode_steps == 40
        assert vec_env.set_max_episode_steps(80) == 80
        assert vec_env.set_max_episode_steps(160) == 160
        assert vec_env.set_max_episode_steps(6) == 6

        for step_i in range(1, 7):
            _, _, _, truncs, _ = vec_env.step(acts)
            if step_i < 6:
                assert not np.any(truncs)
            else:
                assert np.all(truncs)

        with pytest.raises(ValueError, match="max_episode_steps"):
            vec_env.set_max_episode_steps(0)
        with pytest.raises(ValueError, match="max_episode_steps"):
            vec_env.set_max_episode_steps(161)


def test_cpu_bf16_autocast_and_torch_compile() -> None:
    model = _make_active_tiny_factdit(seed=13)
    cfg = DreamedEnvConfig(
        scenario=ScenarioConfig(maps=("de_dust2",), num_views=1, context_frames=3, max_episode_steps=6),
        engine=EngineConfig(
            backend="factdit",
            vae_backend="mock",
            device="cpu",
            num_denoise_steps=2,
            causal_window=6,
            decode_rgb=False,
            use_bf16=True,
            compile_model=False,
        ),
        observation=ObservationConfig(mode="latent"),
        action=ActionConfig(mode="discrete", opponent_controller="noop"),
    )
    eng_bf16 = FactDiTWorldEngine(cfg, model=model)
    with VectorizedDreamedCS2Env(cfg, num_envs=2, engine=eng_bf16) as vec_bf16:
        obs, _ = vec_bf16.reset(seeds=[7, 8])
        assert obs.dtype == np.float32 and np.all(np.isfinite(obs))
        acts = vec_bf16.action_space.sample(np.random.default_rng(1))
        obs2, rew2, _, _, _ = vec_bf16.step(acts)
        assert obs2.dtype == np.float32 and np.all(np.isfinite(obs2))
        assert np.all(np.isfinite(rew2))

    # Verify compile_model=True matches eager KV-cached rollout across dynamic window lengths.
    eng_eager = FactDiTWorldEngine(cfg, model=model, use_bf16=False, compile_model=False)
    eng_compiled = FactDiTWorldEngine(cfg, model=model, use_bf16=False, compile_model=True)
    eng_eager.reset_batch(num_envs=2, seeds=[50, 51])
    eng_compiled.reset_batch(num_envs=2, seeds=[50, 51])
    step_act = {"delta_pitch": 1.0, "delta_yaw": -2.0, "buttons": np.zeros(12, dtype=np.float32), "weapon_class": 0}
    for _ in range(2):
        r_e = eng_eager.step_batch([step_act, step_act])
        r_c = eng_compiled.step_batch([step_act, step_act])
        for b in range(2):
            np.testing.assert_allclose(r_c[b].latent, r_e[b].latent, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# 5. Quick CPU Throughput Microbenchmark Printout
# ---------------------------------------------------------------------------


def test_cpu_kv_cache_microbenchmark(capsys: pytest.CaptureFixture[str]) -> None:
    model = _make_active_tiny_factdit(seed=3, hidden_dim=32, depth=2, num_heads=4)
    num_envs = 4
    num_steps = 6
    cfg = DreamedEnvConfig(
        scenario=ScenarioConfig(
            maps=("de_dust2",),
            num_views=1,
            context_frames=8,
            max_episode_steps=32,
        ),
        engine=EngineConfig(
            backend="factdit",
            vae_backend="mock",
            device="cpu",
            num_denoise_steps=4,
            causal_window=16,
            anchor_frames=2,
            rollout_context_noise=0.05,
            decode_rgb=False,
        ),
        observation=ObservationConfig(mode="latent"),
        action=ActionConfig(mode="discrete", opponent_controller="noop"),
    )

    def _time_rollout(*, use_kv_cache: bool) -> float:
        eng = FactDiTWorldEngine(cfg, model=model, use_kv_cache=use_kv_cache)
        with VectorizedDreamedCS2Env(cfg, num_envs=num_envs, engine=eng) as vec_env:
            vec_env.reset(seeds=100)
            acts = vec_env.action_space.sample(np.random.default_rng(42))
            vec_env.step(acts)  # Warmup step
            t0 = time.perf_counter()
            for _ in range(num_steps):
                obs, rew, _, _, _ = vec_env.step(acts)
                assert obs.shape == (num_envs, 4, 18, 32)
                assert np.all(np.isfinite(rew))
            return time.perf_counter() - t0

    dt_uncached = _time_rollout(use_kv_cache=False)
    dt_cached = _time_rollout(use_kv_cache=True)
    total_env_steps = num_envs * num_steps
    sps_uncached = total_env_steps / max(dt_uncached, 1e-9)
    sps_cached = total_env_steps / max(dt_cached, 1e-9)
    speedup = dt_uncached / max(dt_cached, 1e-9)

    with capsys.disabled():
        print(
            f"\n[Stage 4c CPU Microbenchmark | B={num_envs}, ctx=8, denoise=4, decode_rgb=False] "
            f"uncached={sps_uncached:.1f} env-steps/s ({1000.0 * dt_uncached / total_env_steps:.2f} ms/env-step) | "
            f"kv_cached={sps_cached:.1f} env-steps/s ({1000.0 * dt_cached / total_env_steps:.2f} ms/env-step) | "
            f"speedup={speedup:.2f}x"
        )

    assert dt_cached > 0.0 and dt_uncached > 0.0
    assert speedup > 1.1


# ---------------------------------------------------------------------------
# 6. Audit Regression Tests (P1 & P2 Edge Cases)
# ---------------------------------------------------------------------------


def test_p1_auto_reset_preserves_replay_opponent_actions() -> None:
    cfg = DreamedEnvConfig(
        scenario=ScenarioConfig(maps=("de_dust2",), num_views=2, context_frames=3, max_episode_steps=2),
        engine=EngineConfig(backend="mock", vae_backend="mock", device="cpu", decode_rgb=True),
        observation=ObservationConfig(mode="rgb+telemetry"),
        action=ActionConfig(mode="discrete", opponent_controller="replay"),
    )

    btns = np.zeros((2, 4, 12), dtype=np.float32)
    btns[1, :, BUTTON_INDEX["forward"]] = 1.0
    replay_acts = {
        "delta_pitch": np.zeros((2, 4), dtype=np.float32),
        "delta_yaw": np.full((2, 4), 5.0, dtype=np.float32),
        "buttons": btns,
        "weapon_class": np.ones((2, 4), dtype=np.int64),
    }

    with VectorizedDreamedCS2Env(cfg, num_envs=2, auto_reset=True) as vec_env:
        # Calling reset() without replay options still validates upfront.
        with pytest.raises(ValueError, match="opponent_controller='replay'"):
            vec_env.reset(seeds=[1, 2])

        obs0, _ = vec_env.reset(seeds=[1, 2], options={"replay_view_actions": replay_acts})
        assert vec_env.observation_space.contains(obs0)
        acts = vec_env.action_space.sample(np.random.default_rng(7))

        # Step 1: in-flight.
        _, _, terms1, truncs1, _ = vec_env.step(acts)
        assert not np.any(terms1) and not np.any(truncs1)

        # Step 2: hits max_episode_steps=2 and triggers auto_reset with replay opponent active!
        obs2, rew2, terms2, truncs2, infos2 = vec_env.step(acts)
        assert np.all(truncs2) and not np.any(terms2)
        assert np.all(np.isfinite(rew2))
        for b in range(2):
            assert "final_observation" in infos2[b]
            assert vec_env.single_observation_space.contains(infos2[b]["final_observation"])
            assert infos2[b]["episode"]["length"] == 2
        assert list(obs2["step"]) == [0, 0]

        # Step into the auto-reset second episode: opponent replay continues cleanly from step 0.
        obs3, rew3, _, _, _ = vec_env.step(acts)
        assert list(obs3["step"]) == [1, 1]
        assert np.all(np.isfinite(rew3))


def test_p1_non_finite_reset_does_not_leak_previous_episode() -> None:
    cfg = DreamedEnvConfig(
        scenario=ScenarioConfig(maps=("de_dust2",), num_views=1, context_frames=2, max_episode_steps=8),
        engine=EngineConfig(backend="mock", vae_backend="mock", device="cpu", decode_rgb=True),
        observation=ObservationConfig(mode="rgb+telemetry"),
        action=ActionConfig(mode="discrete", opponent_controller="noop"),
    )

    with VectorizedDreamedCS2Env(cfg, num_envs=2, auto_reset=False) as vec_env:
        ep1_pos = np.full((10, 3), 777.0, dtype=np.float32)
        ep1_hp = np.full(10, 42.0, dtype=np.float32)
        obs_ep1, _ = vec_env.reset(
            seeds=[10, 20],
            options={"context": {"player_positions": ep1_pos, "player_hp": ep1_hp}},
        )
        np.testing.assert_allclose(obs_ep1["player_positions"][0], 777.0)
        np.testing.assert_allclose(obs_ep1["player_hp"][0], 42.0)

        # Reset slot 0 with a non-finite initial frame (`inject_nan_at_step=0`) and distinct telemetry.
        nan_pos = np.full((10, 3), np.nan, dtype=np.float32)
        nan_hp = np.full(10, np.nan, dtype=np.float32)
        slot0_obs_list, slot0_infos = vec_env.reset_slots(
            [0],
            seeds=[99],
            options=[
                {
                    "context": {
                        "inject_nan_at_step": 0,
                        "player_positions": nan_pos,
                        "player_hp": nan_hp,
                    }
                }
            ],
        )
        obs_reset0 = slot0_obs_list[0]
        assert slot0_infos[0]["is_finite"] is False
        assert vec_env.single_observation_space.contains(obs_reset0)
        # Must zero-fill cleanly rather than leaking episode 1's 777.0 positions / 42.0 HP / non-zero latent!
        np.testing.assert_allclose(obs_reset0["latent"], 0.0)
        assert np.all(obs_reset0["rgb"] == 0)
        np.testing.assert_allclose(obs_reset0["player_positions"], 0.0)
        np.testing.assert_allclose(obs_reset0["player_hp"], 0.0)


@pytest.mark.parametrize(("ego_team", "expected"), [("T", True), ("CT", False)])
def test_timeout_with_standing_plant_counts_as_t_objective(ego_team: str, expected: bool) -> None:
    # Bomb planted far from everyone, nobody acts: the episode runs to the horizon without terminating.
    is_ct = np.array([True] * 5 + [False] * 5, dtype=bool)
    pos = np.zeros((10, 3), dtype=np.float32)
    pos[:5, 0] = -2000.0
    pos[5:, 0] = 2000.0
    ego_slot = 0 if ego_team == "CT" else 5
    context = {
        "alive": np.ones(10, dtype=bool),
        "is_ct": is_ct,
        "player_positions": pos,
        "bomb_planted": True,
        "bomb_coords": np.array([0.0, 3000.0, 0.0], dtype=np.float32),
    }
    cfg = DreamedEnvConfig(
        scenario=ScenarioConfig(
            maps=("de_dust2",),
            num_views=1,
            max_episode_steps=2,
            ego_slot=ego_slot,
            ego_team=ego_team,
        ),
        engine=EngineConfig(backend="mock", vae_backend="mock", device="cpu", decode_rgb=False),
        observation=ObservationConfig(mode="latent"),
        action=ActionConfig(mode="discrete", opponent_controller="noop"),
    )

    def run_to_horizon(reset, step) -> dict[str, Any]:
        obs, info = reset()
        for _ in range(2):
            _, _, terminated, truncated, info = step(NoopBot().act(obs, info))
            assert not terminated
        assert truncated and info["truncation_reason"] == "max_episode_steps"
        return info["episode"]

    with DreamedCS2Env(cfg) as env:
        ep = run_to_horizon(lambda: env.reset(seed=0, options={"context": context}), env.step)
    assert ep["objective_completed"] is expected

    def vec_reset(vec_env: VectorizedDreamedCS2Env) -> tuple[None, dict[str, Any]]:
        _, infos = vec_env.reset(seeds=[0], options={"context": context})
        return None, infos[0]

    def vec_step(vec_env: VectorizedDreamedCS2Env, act: dict[str, Any]) -> tuple[Any, ...]:
        _, rewards, terms, truncs, infos = vec_env.step([act])
        return None, rewards[0], bool(terms[0]), bool(truncs[0]), infos[0]

    with VectorizedDreamedCS2Env(cfg, num_envs=1, auto_reset=False) as vec_env:
        ep_vec = run_to_horizon(lambda: vec_reset(vec_env), lambda act: vec_step(vec_env, act))
    assert ep_vec["objective_completed"] is expected


def test_p2_shortening_horizon_mid_episode_keeps_observations_in_space() -> None:
    cfg = DreamedEnvConfig(
        scenario=ScenarioConfig(maps=("de_dust2",), num_views=1, max_episode_steps=20),
        engine=EngineConfig(backend="mock", vae_backend="mock", device="cpu", decode_rgb=True),
        observation=ObservationConfig(mode="rgb+telemetry"),
        action=ActionConfig(mode="discrete", opponent_controller="noop"),
    )
    with VectorizedDreamedCS2Env(cfg, num_envs=2, auto_reset=True) as vec_env:
        vec_env.reset(seeds=[1, 2])
        acts = vec_env.action_space.sample(np.random.default_rng(0))

        # Advance 5 steps while max_episode_steps=20.
        for _ in range(5):
            vec_env.step(acts)

        # Shorten horizon mid-episode below current step count (5 -> 3).
        vec_env.set_max_episode_steps(3)

        # Next step reaches step 6 > 3, truncates, auto-resets, and stashes final_observation.
        obs_batch, _, _, truncs, infos = vec_env.step(acts)
        assert np.all(truncs)
        assert vec_env.observation_space.contains(obs_batch)
        for b in range(2):
            assert infos[b]["truncation_reason"] == "max_episode_steps"
            assert infos[b]["final_observation"]["step"] == 6
            assert vec_env.single_observation_space.contains(infos[b]["final_observation"])


def test_p2_custom_batched_engine_validates_reset_slots_upfront() -> None:
    class _IncompleteBatchedEngine:
        def reset_batch(self, **kwargs: Any) -> list[Any]:
            return []

        def step_batch(self, batch_view_actions: Any) -> list[Any]:
            return []

        def close(self) -> None:
            return None

    cfg = DreamedEnvConfig(
        engine=EngineConfig(backend="mock", vae_backend="mock", device="cpu", decode_rgb=False),
        observation=ObservationConfig(mode="latent"),
    )
    with pytest.raises(TypeError, match="reset_slots"):
        VectorizedDreamedCS2Env(cfg, num_envs=2, auto_reset=True, engine=_IncompleteBatchedEngine())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="reset_slots"):
        VectorizedDreamedCS2Env(cfg, num_envs=1, auto_reset=True, engine=_IncompleteBatchedEngine())  # type: ignore[arg-type]
