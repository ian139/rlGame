"""Unit tests for live `-insecure` CS2 protocol, feature parity, LiveCS2Env, and online PPO."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml

from cs2rl.data.parquet_trajectory import (
    GLOBAL_FEATURE_DIM,
    PLAYER_FEATURE_DIM,
    NormStats,
    RewardConfig,
)
from cs2rl.eval.visualize import project_aim_delta
from cs2rl.live.dagger import (
    LiveDAggerConfig,
    LiveDAggerTrainer,
    compute_dagger_diagnostics,
    compute_privileged_teacher_action,
    load_policy_for_dagger,
)
from cs2rl.live.live_env import LiveCS2Env, LiveCS2EnvConfig, episode_win_score
from cs2rl.live.ppo import (
    NUM_ACTION_GROUPS,
    OnlinePPOConfig,
    OnlinePPOTrainer,
    RolloutBuffer,
    _materialize_policy_config,
    decode_eval_action,
    evaluate_factorized_action_groups,
    evaluate_factorized_actions,
    load_stage2_actor,
    sample_factorized_action,
)
from cs2rl.live.protocol import (
    LivePlayerState,
    LiveServerSnapshot,
    LiveVisibilityTargets,
    compute_live_step_reward,
    encode_live_critic_state,
    encode_live_player_features,
    project_visible_enemies,
)
from cs2rl.live.scenarios import (
    DUST2_COMBAT_SCENARIOS,
    FAST_EVAL_SCENARIO_NAMES,
    ScenarioBank,
    resolve_scenarios,
)
from cs2rl.live.vec_live_env import VectorizedLiveCS2Env, default_worker_specs
from cs2rl.live.x11_bridge import MockClientBridge, weapon_class_to_key
from cs2rl.models.action_space import ActionSpace
from cs2rl.models.critic import SetIQLCritic, SetIQLCriticConfig
from cs2rl.models.policy import (
    VisualActionPolicy,
    VisualActionPolicyConfig,
    build_policy_from_config,
)


def _make_sample_snapshot(
    *,
    tick: int = 128,
    round_idx: int = 1,
    round_phase: str = "live",
    events: list[dict[str, Any]] | None = None,
    ego_alive: bool = True,
    bomb_planted: bool = False,
) -> LiveServerSnapshot:
    players = []
    for i in range(5):
        players.append(
            LivePlayerState(
                slot=i,
                user_id=10 + i,
                name="rl_agent" if i == 0 else f"bot_ct_{i}",
                is_bot=(i != 0),
                team_num=3,
                player_alive=ego_alive if i == 0 else True,
                health=(95.0 if ego_alive else 0.0) if i == 0 else 100.0,
                armor_value=100.0,
                has_helmet=True,
                has_defuser=(i == 0),
                has_bomb=False,
                balance=4200.0,
                kills=1.0 if i == 0 else 0.0,
                pitch=5.0,
                yaw=90.0,
                pos_x=100.0 + i * 20.0,
                pos_y=-200.0,
                pos_z=64.0,
                vel_x=120.0,
                vel_y=0.0,
                vel_z=0.0,
                grounded=True,
                active_weapon_id=16,  # m4a4
                inventory_ids=(16, 61, 42, 43, 45),
                ammo_clip=30.0,
                ammo_reserve=90.0,
                ammo_reserve_present=True,
            )
        )
    for i in range(5):
        players.append(
            LivePlayerState(
                slot=5 + i,
                user_id=20 + i,
                name=f"bot_t_{i}",
                is_bot=True,
                team_num=2,
                player_alive=True,
                health=100.0,
                armor_value=100.0,
                has_helmet=True,
                has_defuser=False,
                has_bomb=(i == 0),
                balance=3500.0,
                kills=0.0,
                pitch=-2.0,
                yaw=-90.0,
                pos_x=-300.0 - i * 15.0,
                pos_y=400.0,
                pos_z=32.0,
                grounded=True,
                active_weapon_id=7,  # ak47
                inventory_ids=(7, 4, 59, 49) if i == 0 else (7, 4, 59),
                ammo_clip=30.0,
                ammo_reserve=90.0,
                ammo_reserve_present=True,
            )
        )

    return LiveServerSnapshot(
        tick=tick,
        server_time=tick / 64.0,
        map_name="de_dust2",
        round_idx=round_idx,
        round_phase=round_phase,
        round_time_elapsed_sec=12.5,
        ct_score=4,
        t_score=3,
        bomb_planted=bomb_planted,
        time_since_plant_sec=5.0 if bomb_planted else 0.0,
        bomb_pos=(10.0, 20.0, 30.0) if bomb_planted else (0.0, 0.0, 0.0),
        bomb_site="A" if bomb_planted else "",
        players=tuple(players),
        events=tuple(events or ()),
    )


class _FakeServerBridge:
    def __init__(self, steps_per_round: int = 8) -> None:
        self.steps_per_round = steps_per_round
        self.round_idx = 0
        self.step_in_round = 0
        self.tick = 64

    def reset_round(self, **kwargs: Any) -> dict[str, Any]:
        self.round_idx += 1
        self.step_in_round = 0
        self.tick += 64
        return {"ok": True}

    def get_state(self, *, drain: bool = True) -> LiveServerSnapshot:
        self.tick += 4
        events: list[dict[str, Any]] = []
        round_phase = "live"
        if self.step_in_round == 2:
            events.append(
                {
                    "event": "player_hurt",
                    "player_slot": 5,
                    "attacker_slot": 0,
                    "victim_team": 2,
                    "attacker_team": 3,
                    "dmg_health": 40,
                }
            )
        if self.step_in_round == 4:
            events.append(
                {
                    "event": "player_death",
                    "player_slot": 5,
                    "attacker_slot": 0,
                    "assister_slot": -1,
                    "victim_team": 2,
                    "attacker_team": 3,
                }
            )
        if self.step_in_round >= self.steps_per_round:
            round_phase = "over"
            events.append(
                {
                    "event": "round_end",
                    "round_idx": self.round_idx,
                    "winner": "CT",
                    "reason": "Elimination",
                }
            )
        snap = _make_sample_snapshot(
            tick=self.tick,
            round_idx=self.round_idx,
            round_phase=round_phase,
            events=events,
        )
        self.step_in_round += 1
        return snap


def test_encode_live_player_and_critic_state_shapes() -> None:
    snap = _make_sample_snapshot(bomb_planted=True)
    p0_feat = encode_live_player_features(snap.players[0])
    assert p0_feat.shape == (PLAYER_FEATURE_DIM,)
    assert np.isfinite(p0_feat).all()
    assert pytest.approx(float(p0_feat[0]), abs=1e-5) == np.sin(np.deg2rad(5.0))
    assert pytest.approx(float(p0_feat[10]), abs=1e-4) == 120.0  # speed

    norm = NormStats(
        player_mean=np.zeros(PLAYER_FEATURE_DIM, dtype=np.float32),
        player_std=np.ones(PLAYER_FEATURE_DIM, dtype=np.float32),
        global_mean=np.zeros(GLOBAL_FEATURE_DIM, dtype=np.float32),
        global_std=np.ones(GLOBAL_FEATURE_DIM, dtype=np.float32),
    )
    cs = encode_live_critic_state(snap, norm_stats=norm)
    assert cs.own_team.shape == (5, PLAYER_FEATURE_DIM)
    assert cs.opp_team.shape == (5, PLAYER_FEATURE_DIM)
    assert cs.own_mask.shape == (5,) and cs.own_mask.all()
    assert cs.opp_mask.shape == (5,) and cs.opp_mask.all()
    assert cs.global_state.shape == (GLOBAL_FEATURE_DIM,)
    assert cs.ego_own_idx == 0
    assert cs.ego_is_ct is True

    # Verify compatibility with SetIQLCritic forward pass.
    critic = SetIQLCritic(SetIQLCriticConfig())
    with torch.no_grad():
        v_ego = critic.ego_value(
            torch.from_numpy(cs.own_team).unsqueeze(0),
            torch.from_numpy(cs.own_mask).unsqueeze(0),
            torch.from_numpy(cs.opp_team).unsqueeze(0),
            torch.from_numpy(cs.opp_mask).unsqueeze(0),
            torch.from_numpy(cs.global_state).unsqueeze(0),
            torch.tensor([cs.ego_own_idx], dtype=torch.long),
        )
    assert v_ego.shape == (1,)
    assert torch.isfinite(v_ego).all()


def test_compute_live_step_reward_matches_stage1_weights() -> None:
    cfg = RewardConfig()
    events = [
        {
            "event": "player_hurt",
            "player_slot": 5,
            "attacker_slot": 0,
            "victim_team": 2,
            "attacker_team": 3,
            "dmg_health": 50,
        },
        {
            "event": "player_death",
            "player_slot": 5,
            "attacker_slot": 0,
            "assister_slot": -1,
            "victim_team": 2,
            "attacker_team": 3,
        },
        {"event": "bomb_defused", "player_slot": 0, "site": "A"},
        {"event": "round_end", "winner": "CT"},
    ]
    total, breakdown = compute_live_step_reward(events, ego_slot=0, ego_is_ct=True, rewards_cfg=cfg)
    expected = cfg.ego_damage * 50.0 + cfg.ego_kill + cfg.ego_defuse + cfg.round_win
    assert pytest.approx(total, abs=1e-6) == expected
    assert pytest.approx(breakdown["ego_damage"], abs=1e-6) == cfg.ego_damage * 50.0


def test_weapon_class_to_key_mapping() -> None:
    assert weapon_class_to_key(0) is None
    assert weapon_class_to_key(1) == "1"  # ak47
    assert weapon_class_to_key(5) == "2"  # deagle
    assert weapon_class_to_key(34) == "3"  # knife
    assert weapon_class_to_key(42) == "5"  # c4


def test_live_env_and_online_ppo_smoke(tmp_path) -> None:
    server = _FakeServerBridge(steps_per_round=6)
    bridge = MockClientBridge(height=252, width=448)
    env = LiveCS2Env(
        LiveCS2EnvConfig(step_hz=16.0, pace_realtime=False, max_episode_steps=32),
        server_client=server,  # type: ignore[arg-type]
        client_bridge=bridge,
    )

    policy = VisualActionPolicy(
        VisualActionPolicyConfig(
            backbone="dinov2_s",
            pretrained=False,
            d_model=64,
            n_layers=1,
            n_heads=4,
            use_aux_heads=False,
        )
    )
    critic = SetIQLCritic(SetIQLCriticConfig(hidden_dim=64, num_heads=4, num_set_layers=1))

    ppo_cfg = OnlinePPOConfig(
        output_dir=str(tmp_path / "ppo_smoke"),
        total_updates=1,
        rollout_steps=12,
        context_len=4,
        chunk_len=4,
        ppo_epochs=2,
        minibatch_chunks=2,
        kl_coef=0.05,
        precision="fp32",
        save_every_updates=1,
    )
    trainer = OnlinePPOTrainer(env, ppo_cfg, policy=policy, critic=critic, device="cpu")

    # Verify KL to self starts at 0.
    dummy_out = {
        "pitch_logits": torch.randn(2, 65),
        "yaw_logits": torch.randn(2, 65),
        "button_logits": torch.randn(2, 12),
        "weapon_logits": torch.randn(2, ActionSpace().config.num_weapon_classes),
    }
    act, lp = sample_factorized_action(dummy_out)
    lp2, ent, kl = evaluate_factorized_actions(dummy_out, act, ref_outputs=dummy_out)
    assert torch.allclose(lp, lp2, atol=1e-5)
    assert torch.all(ent > 0.0)
    assert torch.allclose(kl, torch.zeros_like(kl), atol=1e-5)

    history = trainer.train(num_updates=1)
    assert len(history) == 1
    rec = history[0]
    assert rec["global_env_steps"] == 12
    assert np.isfinite(rec["pg_loss"])
    assert np.isfinite(rec["vf_loss"])
    assert rec["kl_to_stage2b"] >= 0.0
    assert (tmp_path / "ppo_smoke" / "latest.pt").exists()
    assert (tmp_path / "ppo_smoke" / "metrics.jsonl").exists()
    env.close()


def test_scenario_bank_and_vectorized_batched_ppo(tmp_path) -> None:
    bank = ScenarioBank(DUST2_COMBAT_SCENARIOS, mode="round_robin", seed=7)
    seen = [bank.next().name for _ in range(len(DUST2_COMBAT_SCENARIOS))]
    assert len(set(seen)) == len(DUST2_COMBAT_SCENARIOS)
    eval_scs = resolve_scenarios(FAST_EVAL_SCENARIO_NAMES)
    assert len(eval_scs) == len(FAST_EVAL_SCENARIO_NAMES)
    kw = eval_scs[0].to_reset_kwargs(host_timescale=2.0)
    assert kw["freezetime"] == 0
    assert kw["host_timescale"] == 2.0
    assert kw["slay_unused_bots"] is True
    assert len(kw["scenario_spawns"]) >= 2

    specs = default_worker_specs(4, base_bridge_port=27099, base_display_num=10)
    assert [s.display for s in specs] == [":10", ":11", ":12", ":13"]

    envs = [
        LiveCS2Env(
            LiveCS2EnvConfig(
                step_hz=16.0,
                pace_realtime=False,
                use_combat_scenarios=True,
                max_episode_steps=16,
            ),
            server_client=_FakeServerBridge(steps_per_round=4),  # type: ignore[arg-type]
            client_bridge=MockClientBridge(height=252, width=448),
        )
        for _ in range(4)
    ]
    vec_env = VectorizedLiveCS2Env(envs, step_hz=16.0, pace_realtime=False)

    policy = VisualActionPolicy(
        VisualActionPolicyConfig(
            backbone="dinov2_s",
            pretrained=False,
            d_model=64,
            n_layers=1,
            n_heads=4,
            use_aux_heads=False,
        )
    )
    critic = SetIQLCritic(SetIQLCriticConfig(hidden_dim=64, num_heads=4, num_set_layers=1))

    # Verify default freeze_backbone is True and backbone params are frozen.
    default_cfg = OnlinePPOConfig()
    assert default_cfg.freeze_backbone is True

    ppo_cfg = OnlinePPOConfig(
        output_dir=str(tmp_path / "vec_ppo"),
        total_updates=1,
        rollout_steps=24,
        context_len=4,
        chunk_len=4,
        ppo_epochs=2,
        minibatch_chunks=4,
        freeze_backbone=True,
        eval_every_updates=0,
        precision="fp32",
        save_every_updates=1,
    )
    trainer = OnlinePPOTrainer(vec_env, ppo_cfg, policy=policy, critic=critic, device="cpu")
    assert all(not p.requires_grad for p in trainer.policy.backbone.parameters())
    assert any(p.requires_grad for p in trainer.policy.temporal_blocks.parameters())

    history = trainer.train(num_updates=1)
    assert len(history) == 1
    assert history[0]["num_workers"] == 4.0
    assert history[0]["collected_steps"] >= 24.0
    assert np.isfinite(history[0]["pg_loss"])

    ev = trainer.evaluate_fast_slice(scenarios=eval_scs[:4], repeats=1, host_timescale=1.0, seed=99)
    assert ev["num_episodes"] == 4
    assert ev["total_steps"] > 0
    assert np.isfinite(ev["damage_per_ep"])
    vec_env.close()


def test_cached_backbone_tokens_equivalence_resume_and_pruning(tmp_path) -> None:
    policy = VisualActionPolicy(
        VisualActionPolicyConfig(
            backbone="dinov2_s",
            pretrained=False,
            d_model=64,
            n_layers=1,
            n_heads=4,
            use_aux_heads=False,
            freeze_backbone=True,
        )
    )
    policy.eval()
    rgb = torch.randint(0, 256, (2, 3, 3, 252, 448), dtype=torch.uint8)
    with torch.no_grad():
        out_rgb = policy(rgb, return_aux=False)
        tokens = policy.extract_backbone_tokens(rgb.reshape(6, 3, 252, 448)).reshape(
            2, 3, -1, policy.backbone_dim
        )
        out_tok = policy.forward_from_backbone_tokens(tokens)
    for k in ("pitch_logits", "yaw_logits", "button_logits", "weapon_logits"):
        assert torch.allclose(out_rgb[k], out_tok[k], atol=1e-5)

    # Test checkpoint pruning and resume preserving update_idx + global_env_steps.
    env = LiveCS2Env(
        LiveCS2EnvConfig(step_hz=16.0, pace_realtime=False, max_episode_steps=16),
        server_client=_FakeServerBridge(steps_per_round=4),  # type: ignore[arg-type]
        client_bridge=MockClientBridge(height=252, width=448),
    )
    critic = SetIQLCritic(SetIQLCriticConfig(hidden_dim=64, num_heads=4, num_set_layers=1))
    out_dir = tmp_path / "ppo_cache_prune"
    cfg = OnlinePPOConfig(
        output_dir=str(out_dir),
        total_updates=4,
        rollout_steps=8,
        context_len=4,
        chunk_len=4,
        ppo_epochs=1,
        minibatch_chunks=2,
        freeze_backbone=True,
        cache_backbone_tokens=True,
        compile_backbone=False,
        save_every_updates=1,
        keep_last_checkpoints=2,
        keep_milestone_every=2,
        eval_every_updates=0,
        precision="fp32",
    )
    trainer = OnlinePPOTrainer(env, cfg, policy=policy, critic=critic, device="cpu")
    assert trainer.use_cached_tokens is True
    assert trainer.buffers[0].store_backbone_tokens is True
    trainer.train(num_updates=4)

    # u1 should be pruned; u2 kept (milestone % 2 == 0); u3 & u4 kept (last 2).
    assert not (out_dir / "update_0001.pt").exists()
    assert (out_dir / "update_0002.pt").exists()
    assert (out_dir / "update_0003.pt").exists()
    assert (out_dir / "update_0004.pt").exists()
    assert (out_dir / "latest.pt").exists()

    # Resume from latest.pt to update 5.
    cfg_resume = OnlinePPOConfig(
        output_dir=str(out_dir),
        resume_checkpoint=str(out_dir / "latest.pt"),
        total_updates=5,
        rollout_steps=8,
        context_len=4,
        chunk_len=4,
        ppo_epochs=1,
        minibatch_chunks=2,
        freeze_backbone=True,
        cache_backbone_tokens=True,
        compile_backbone=False,
        save_every_updates=1,
        keep_last_checkpoints=2,
        keep_milestone_every=2,
        eval_every_updates=0,
        precision="fp32",
    )
    trainer2 = OnlinePPOTrainer(env, cfg_resume, policy=policy, critic=critic, device="cpu")
    assert trainer2.update_idx == 4
    hist2 = trainer2.train()
    assert len(hist2) == 1
    assert trainer2.update_idx == 5
    env.close()


def test_v4_critic_warmup_per_group_ppo_spatial_and_sil(tmp_path) -> None:
    dummy_out = {
        "pitch_logits": torch.randn(2, 65),
        "yaw_logits": torch.randn(2, 65),
        "button_logits": torch.randn(2, 12),
        "weapon_logits": torch.randn(2, ActionSpace().config.num_weapon_classes),
    }
    act, glp = sample_factorized_action(dummy_out, return_group_log_probs=True)
    assert glp.shape == (2, NUM_ACTION_GROUPS)
    glp2, ent2, kl2 = evaluate_factorized_action_groups(dummy_out, act, ref_outputs=dummy_out)
    lp_joint, ent_j, kl_j = evaluate_factorized_actions(dummy_out, act, ref_outputs=dummy_out)
    assert torch.allclose(glp, glp2, atol=1e-5)
    assert torch.allclose(glp2.sum(dim=-1), lp_joint, atol=1e-5)
    assert torch.allclose(ent2, ent_j, atol=1e-5)
    assert torch.allclose(kl2, kl_j, atol=1e-5)

    # _FakeServerBridge emits player_hurt (dmg=40) and player_death (kill) on every round, feeding SIL!
    env = LiveCS2Env(
        LiveCS2EnvConfig(step_hz=16.0, pace_realtime=False, max_episode_steps=16),
        server_client=_FakeServerBridge(steps_per_round=4),  # type: ignore[arg-type]
        client_bridge=MockClientBridge(height=252, width=448),
    )
    policy = VisualActionPolicy(
        VisualActionPolicyConfig(
            backbone="dinov2_s",
            pretrained=False,
            d_model=64,
            n_layers=1,
            n_heads=4,
            use_aux_heads=False,
            freeze_backbone=True,
        )
    )
    critic = SetIQLCritic(SetIQLCriticConfig(hidden_dim=64, num_heads=4, num_set_layers=1))
    cfg = OnlinePPOConfig(
        output_dir=str(tmp_path / "ppo_v4"),
        total_updates=4,
        rollout_steps=12,
        context_len=4,
        chunk_len=4,
        ppo_epochs=2,
        minibatch_chunks=2,
        critic_warmup_updates=2,
        per_group_ppo_clipping=True,
        kl_coef=0.15,
        kl_decay=0.9,
        sil_coef=0.2,
        sil_max_steps=64,
        sil_batch_chunks=2,
        freeze_backbone=True,
        freeze_spatial_encoder=False,
        cache_backbone_tokens=True,
        compile_backbone=False,
        eval_every_updates=0,
        save_every_updates=2,
        precision="fp32",
    )
    trainer = OnlinePPOTrainer(env, cfg, policy=policy, critic=critic, device="cpu")
    assert trainer.cache_mode == "backbone_tokens"
    assert all(not p.requires_grad for p in trainer.policy.backbone.parameters())
    assert any(p.requires_grad for p in trainer.policy.spatial_proj.parameters())

    actor_snap_0 = {k: v.detach().clone() for k, v in trainer.policy.named_parameters()}
    spatial_before = trainer.policy.spatial_proj[0].weight.detach().clone()

    # Updates 1 & 2: critic warmup -> actor weights MUST NOT change, SIL buffer still harvests!
    hist_wu = trainer.train(num_updates=2)
    assert hist_wu[0]["critic_warmup"] == 1.0
    assert hist_wu[1]["critic_warmup"] == 1.0
    assert trainer.actor_update_idx == 0
    assert len(trainer.sil_replay) > 0
    for k, v in trainer.policy.named_parameters():
        assert torch.equal(actor_snap_0[k], v), f"Actor param {k} changed during critic warmup!"

    # Updates 3 & 4: actor unlocked -> spatial_proj updates, SIL loss active, KL coef decays.
    hist_act = trainer.train(num_updates=2)
    assert hist_act[0]["critic_warmup"] == 0.0
    assert hist_act[0]["sil_loss"] > 0.0
    assert hist_act[0]["kl_coef_cur"] == pytest.approx(0.15, abs=1e-6)
    assert hist_act[1]["kl_coef_cur"] == pytest.approx(0.15 * 0.9, abs=1e-6)
    assert trainer.actor_update_idx == 2
    assert not torch.equal(spatial_before, trainer.policy.spatial_proj[0].weight)
    env.close()


def test_spatial_aim_readout_gradients_and_coordinate_responsiveness() -> None:
    # Guarded cleanly when use_aux_heads=False even if use_spatial_aim_readout=True.
    policy_no_aux = VisualActionPolicy(
        VisualActionPolicyConfig(
            backbone="dinov2_s",
            pretrained=False,
            d_model=64,
            n_layers=1,
            n_heads=4,
            use_aux_heads=False,
            use_spatial_aim_readout=True,
        )
    )
    assert not hasattr(policy_no_aux, "spatial_aim_proj")
    rgb = torch.randint(0, 256, (1, 2, 3, 252, 448), dtype=torch.uint8)
    out_no_aux = policy_no_aux(rgb, return_aux=False)
    assert "yaw_logits" in out_no_aux

    # Full aux + spatial aim readout check.
    torch.manual_seed(7)
    policy = VisualActionPolicy(
        VisualActionPolicyConfig(
            backbone="dinov2_s",
            pretrained=False,
            d_model=64,
            n_layers=1,
            n_heads=4,
            use_aux_heads=True,
            use_spatial_aim_readout=True,
            freeze_backbone=True,
            dropout=0.0,
        )
    )
    assert policy.spatial_grid_dx.shape == (1, 576)
    assert policy.spatial_grid_dy.shape == (1, 576)
    assert torch.all(policy.spatial_grid_dx > -1.0) and torch.all(policy.spatial_grid_dx < 1.0)
    assert torch.all(policy.spatial_grid_dy > -1.0) and torch.all(policy.spatial_grid_dy < 1.0)
    sd_keys = set(policy.state_dict().keys())
    assert "spatial_grid_dx" not in sd_keys
    assert "spatial_grid_dy" not in sd_keys
    assert torch.count_nonzero(policy.spatial_aim_proj.weight) == 0
    assert torch.count_nonzero(policy.spatial_aim_proj.bias) == 0

    # Craft left vs right spatial maps and activate spatial_aim_proj dx/dy weights.
    policy.eval()
    with torch.no_grad():
        conv0 = policy.aux_heatmap_head[0]
        conv1 = policy.aux_heatmap_head[2]
        assert isinstance(conv0, torch.nn.Conv2d) and isinstance(conv1, torch.nn.Conv2d)
        conv0.weight.zero_()
        conv0.bias.zero_()
        conv0.weight[:, 0, 1, 1] = 2.0
        conv1.weight.zero_()
        conv1.bias.zero_()
        conv1.weight[0, :, 0, 0] = 0.5

        policy.spatial_aim_proj.weight.zero_()
        policy.spatial_aim_proj.weight[:, 64] = 3.0  # dx channel
        policy.spatial_aim_proj.weight[:, 65] = 1.5  # dy channel

        smap_left = torch.zeros((1, 64, 18, 32), dtype=torch.float32)
        smap_right = torch.zeros((1, 64, 18, 32), dtype=torch.float32)
        smap_left[:, 0, 9, 4] = 8.0
        smap_right[:, 0, 9, 27] = 8.0

        res_left, hm_left = policy._compute_spatial_aim_residual(smap_left)
        res_right, hm_right = policy._compute_spatial_aim_residual(smap_right)
        assert int(hm_left.reshape(-1).argmax()) % 32 == 4
        assert int(hm_right.reshape(-1).argmax()) % 32 == 27
        assert float(res_left.mean()) < 0.0
        assert float(res_right.mean()) > 0.0

        out_left = policy.forward_from_frame_features(res_left.unsqueeze(1))
        out_right = policy.forward_from_frame_features(res_right.unsqueeze(1))
        assert not torch.allclose(out_left["yaw_logits"], out_right["yaw_logits"], atol=1e-4)

    # Fresh zero-initialized policy: step 0 gives non-zero spatial_aim_proj.weight.grad from action loss,
    # and after 1 optimizer step aux_heatmap_head also receives gradients purely from action logits.
    policy_grad = VisualActionPolicy(
        VisualActionPolicyConfig(
            backbone="dinov2_s",
            pretrained=False,
            d_model=64,
            n_layers=1,
            n_heads=4,
            use_aux_heads=True,
            use_spatial_aim_readout=True,
            freeze_backbone=True,
            dropout=0.0,
        )
    )
    policy_grad.train()
    opt = torch.optim.SGD(policy_grad.parameters(), lr=0.1)
    tokens = torch.randn((2, 2, 576, policy_grad.backbone_dim))

    opt.zero_grad()
    out0 = policy_grad.forward_from_backbone_tokens(tokens, return_aux=False)
    loss0 = out0["yaw_logits"].pow(2).mean() + out0["pitch_logits"].pow(2).mean()
    loss0.backward()
    assert policy_grad.spatial_aim_proj.weight.grad is not None
    assert torch.isfinite(policy_grad.spatial_aim_proj.weight.grad).all()
    assert float(policy_grad.spatial_aim_proj.weight.grad.abs().sum()) > 0.0
    opt.step()

    opt.zero_grad()
    out1 = policy_grad.forward_from_backbone_tokens(tokens, return_aux=False)
    loss1 = out1["yaw_logits"].pow(2).mean() + out1["pitch_logits"].pow(2).mean()
    loss1.backward()
    hm_grads = [
        p.grad for p in policy_grad.aux_heatmap_head.parameters() if p.grad is not None
    ]
    assert len(hm_grads) > 0
    assert all(torch.isfinite(g).all() for g in hm_grads)
    assert sum(float(g.abs().sum()) for g in hm_grads) > 0.0


def test_stage2b_checkpoint_strict_false_and_zero_initial_perturbation() -> None:
    ckpt_path = Path("runs/stage2b_awr/best.pt")
    if not ckpt_path.exists():
        pytest.skip("runs/stage2b_awr/best.pt not present in workspace")

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_cfg = dict(payload["config"])
    raw_sd = payload["model"]
    cleaned = {(k[len("module.") :] if k.startswith("module.") else k): v for k, v in raw_sd.items()}

    policy_readout, raw_cfg_loaded = load_stage2_actor(ckpt_path, device="cpu", freeze_backbone=True)
    missing, unexpected = policy_readout.load_state_dict(cleaned, strict=False)
    assert set(missing) == {"spatial_aim_proj.weight", "spatial_aim_proj.bias"}
    assert unexpected == []

    policy_baseline, _ = build_policy_from_config(
        raw_cfg_loaded or raw_cfg,
        model_overrides={
            "pretrained": False,
            "freeze_backbone": True,
            "use_spatial_aim_readout": False,
        },
    )
    missing_base, unexpected_base = policy_baseline.load_state_dict(cleaned, strict=True)
    assert missing_base == []
    assert unexpected_base == []

    policy_readout.eval()
    policy_baseline.eval()
    torch.manual_seed(123)
    rgb = torch.randint(0, 256, (1, 2, 3, 252, 448), dtype=torch.uint8)
    prev_action = {
        "valid": torch.tensor([[False, True]]),
        "delta_pitch": torch.tensor([[0.0, 2.5]]),
        "delta_yaw": torch.tensor([[0.0, -8.0]]),
        "buttons": torch.zeros((1, 2, 12), dtype=torch.float32),
        "weapon_class": torch.tensor([[0, 1]]),
    }
    with torch.no_grad():
        out_new = policy_readout(rgb, prev_action, return_aux=True)
        out_old = policy_baseline(rgb, prev_action, return_aux=True)

    assert set(out_new.keys()) == set(out_old.keys())
    for k in out_old:
        assert torch.allclose(out_new[k], out_old[k], atol=1e-6), f"Mismatch on {k}"


def test_prev_action_regularization_controls() -> None:
    with pytest.raises(ValueError, match="prev_action_scale"):
        VisualActionPolicyConfig(prev_action_scale=-0.1)
    with pytest.raises(ValueError, match="prev_action_scale"):
        VisualActionPolicyConfig(prev_action_scale=float("nan"))

    torch.manual_seed(11)
    base_kwargs: dict[str, Any] = {
        "backbone": "dinov2_s",
        "pretrained": False,
        "d_model": 64,
        "n_layers": 1,
        "n_heads": 4,
        "use_aux_heads": False,
        "freeze_backbone": True,
        "dropout": 0.0,
    }
    policy_std = VisualActionPolicy(VisualActionPolicyConfig(**base_kwargs))
    policy_disabled = VisualActionPolicy(
        VisualActionPolicyConfig(**base_kwargs, disable_prev_action=True)
    )
    policy_zero = VisualActionPolicy(
        VisualActionPolicyConfig(**base_kwargs, prev_action_scale=0.0)
    )
    policy_scaled = VisualActionPolicy(
        VisualActionPolicyConfig(**base_kwargs, prev_action_scale=0.25)
    )
    sd = policy_std.state_dict()
    policy_disabled.load_state_dict(sd, strict=True)
    policy_zero.load_state_dict(sd, strict=True)
    policy_scaled.load_state_dict(sd, strict=True)

    for p in (policy_std, policy_disabled, policy_zero, policy_scaled):
        p.eval()

    frame_feats = torch.randn((1, 3, 64))
    strong_buttons = torch.zeros((1, 3, 12), dtype=torch.float32)
    strong_buttons[..., 0] = 1.0
    strong_prev = {
        "valid": torch.ones((1, 3), dtype=torch.bool),
        "delta_pitch": torch.full((1, 3), 12.0),
        "delta_yaw": torch.full((1, 3), -25.0),
        "buttons": strong_buttons,
        "weapon_class": torch.full((1, 3), 5, dtype=torch.long),
    }

    with torch.no_grad():
        out_none = policy_std.forward_from_frame_features(frame_feats, prev_action=None)
        out_std = policy_std.forward_from_frame_features(frame_feats, prev_action=strong_prev)
        out_dis = policy_disabled.forward_from_frame_features(frame_feats, prev_action=strong_prev)
        out_dis_none = policy_disabled.forward_from_frame_features(frame_feats, prev_action=None)
        out_zero = policy_zero.forward_from_frame_features(frame_feats, prev_action=strong_prev)
        out_zero_none = policy_zero.forward_from_frame_features(frame_feats, prev_action=None)
        out_scaled = policy_scaled.forward_from_frame_features(frame_feats, prev_action=strong_prev)

        # disable_prev_action=True matches prev_action=None.
        for k in out_none:
            assert torch.allclose(out_dis[k], out_dis_none[k], atol=1e-6)
            assert torch.allclose(out_dis[k], out_none[k], atol=1e-6)
            assert torch.allclose(out_zero[k], out_zero_none[k], atol=1e-6)

        # prev_action_scale=0.0 produces exact zero prev_tok.
        zero_tok = policy_zero._encode_prev_action(
            strong_prev, (1, 3), 1, 3, frame_feats.device
        )
        assert torch.equal(zero_tok, torch.zeros_like(zero_tok))

        # prev_action_scale=0.25 strictly reduces prev_action perturbation vs 1.0.
        shift_std = float((out_std["yaw_logits"] - out_none["yaw_logits"]).abs().max())
        shift_scaled = float((out_scaled["yaw_logits"] - out_none["yaw_logits"]).abs().max())
        assert shift_std > 1e-3
        assert shift_scaled < shift_std

    # use_prev_action_norm=True attaches LayerNorm and receives gradients.
    policy_norm = VisualActionPolicy(
        VisualActionPolicyConfig(**base_kwargs, use_prev_action_norm=True)
    )
    assert isinstance(policy_norm.prev_action_norm, torch.nn.LayerNorm)
    policy_norm.train()
    out_norm = policy_norm.forward_from_frame_features(frame_feats, prev_action=strong_prev)
    out_norm["yaw_logits"].pow(2).mean().backward()
    assert policy_norm.prev_action_norm.weight.grad is not None
    assert float(policy_norm.prev_action_norm.weight.grad.abs().sum()) > 0.0

    # prev_action_dropout=1.0 drops conditioning in train(), preserves it in eval().
    policy_drop = VisualActionPolicy(
        VisualActionPolicyConfig(**base_kwargs, prev_action_dropout=1.0)
    )
    policy_drop.load_state_dict(sd, strict=True)
    policy_drop.train()
    with torch.no_grad():
        out_drop_train = policy_drop.forward_from_frame_features(frame_feats, prev_action=strong_prev)
        out_drop_none = policy_drop.forward_from_frame_features(frame_feats, prev_action=None)
        assert torch.allclose(out_drop_train["yaw_logits"], out_drop_none["yaw_logits"], atol=1e-6)
        policy_drop.eval()
        out_drop_eval = policy_drop.forward_from_frame_features(frame_feats, prev_action=strong_prev)
        assert not torch.allclose(out_drop_eval["yaw_logits"], out_drop_none["yaw_logits"], atol=1e-4)


def test_forward_from_backbone_tokens_and_frame_features_return_aux_parity() -> None:
    torch.manual_seed(17)
    policy = VisualActionPolicy(
        VisualActionPolicyConfig(
            backbone="dinov2_s",
            pretrained=False,
            d_model=64,
            n_layers=1,
            n_heads=4,
            use_aux_heads=True,
            use_spatial_aim_readout=True,
            freeze_backbone=True,
            dropout=0.0,
        )
    )
    # Give spatial_aim_proj non-zero weights so readout path is exercised end-to-end.
    with torch.no_grad():
        torch.nn.init.normal_(policy.spatial_aim_proj.weight, std=0.05)
        torch.nn.init.normal_(policy.spatial_aim_proj.bias, std=0.01)
    policy.eval()

    rgb = torch.randint(0, 256, (2, 3, 3, 252, 448), dtype=torch.uint8)
    prev = {
        "valid": torch.tensor([[False, True, True], [False, True, False]]),
        "delta_pitch": torch.randn((2, 3)),
        "delta_yaw": torch.randn((2, 3)),
        "buttons": torch.zeros((2, 3, 12), dtype=torch.float32),
        "weapon_class": torch.ones((2, 3), dtype=torch.long),
    }

    with torch.no_grad():
        out_rgb = policy(rgb, prev, return_aux=True)
        tokens = policy.extract_backbone_tokens(rgb.reshape(6, 3, 252, 448)).reshape(
            2, 3, -1, policy.backbone_dim
        )
        out_tok = policy.forward_from_backbone_tokens(tokens, prev, return_aux=True)
        feats, smap = policy.encode_from_backbone_tokens(tokens.reshape(6, -1, policy.backbone_dim))
        out_feat = policy.forward_from_frame_features(
            feats.reshape(2, 3, 64), prev, return_aux=True, spatial_map=smap
        )
        out_feat_no_smap = policy.forward_from_frame_features(
            feats.reshape(2, 3, 64), prev, return_aux=True
        )
        # 5D multi-view (B, V, T, P, D) support.
        out_5d = policy.forward_from_backbone_tokens(tokens.unsqueeze(1), return_aux=True)

    expected_keys = {
        "pitch_logits",
        "yaw_logits",
        "button_logits",
        "weapon_logits",
        "aux_enemy_heatmap_logits",
        "aux_enemy_los_logits",
        "aux_crosshair_enemy_logits",
        "aux_vital_preds",
        "aux_weapon_logits",
    }
    assert set(out_rgb.keys()) == expected_keys
    assert set(out_tok.keys()) == expected_keys
    assert set(out_feat.keys()) == expected_keys
    for k in expected_keys:
        assert torch.allclose(out_rgb[k], out_tok[k], atol=1e-5), f"tok mismatch on {k}"
        assert torch.allclose(out_rgb[k], out_feat[k], atol=1e-5), f"feat mismatch on {k}"

    assert set(out_feat_no_smap.keys()) == expected_keys - {"aux_enemy_heatmap_logits"}
    assert out_5d["aux_enemy_heatmap_logits"].shape == (2, 1, 3, 18, 32)


def _make_vis_snapshot(
    *,
    ego_pitch: float = 0.0,
    ego_yaw: float = 0.0,
    ego_fov: int = 90,
    ego_is_scoped: bool = False,
    ego_zoom_level: float = 0.0,
    enemies: list[dict[str, Any]] | None = None,
) -> LiveServerSnapshot:
    players = [
        LivePlayerState(
            slot=0,
            name="rl_agent",
            is_bot=False,
            team_num=3,
            player_alive=True,
            health=100.0,
            pitch=ego_pitch,
            yaw=ego_yaw,
            pos_x=0.0,
            pos_y=0.0,
            pos_z=0.0,
            is_scoped=ego_is_scoped,
            zoom_level=ego_zoom_level,
            active_weapon_id=9 if ego_is_scoped else 16,
            fov=ego_fov,
        )
    ]
    for idx, spec in enumerate(enemies or ()):
        players.append(
            LivePlayerState(
                slot=5 + idx,
                name=f"bot_t_{idx}",
                is_bot=True,
                team_num=2,
                player_alive=bool(spec.get("alive", True)),
                health=100.0 if spec.get("alive", True) else 0.0,
                pos_x=float(spec["pos_x"]),
                pos_y=float(spec["pos_y"]),
                pos_z=float(spec.get("pos_z", 0.0)),
                duck_amount=float(spec.get("duck_amount", 0.0)),
                spotted=bool(spec.get("spotted", False)),
                spotted_by_slots=tuple(spec.get("spotted_by_slots", ())),
            )
        )
    return LiveServerSnapshot(
        tick=100,
        server_time=1.5,
        map_name="de_dust2",
        round_idx=1,
        round_phase="live",
        players=tuple(players),
    )


def test_live_player_state_backward_compat_and_visibility_fields() -> None:
    legacy = LivePlayerState.from_dict({"slot": 0, "team_num": 3, "player_alive": True})
    assert legacy.spotted is False
    assert legacy.spotted_by_slots == ()
    assert legacy.fov == 90

    full = LivePlayerState.from_dict(
        {
            "slot": 5,
            "team_num": 2,
            "player_alive": True,
            "spotted": True,
            "spotted_by_slots": [0, 2],
            "fov": 40,
        }
    )
    assert full.spotted is True
    assert full.spotted_by_slots == (0, 2)
    assert full.fov == 40


def test_project_visible_enemies_centered_heatmap_and_crosshair() -> None:
    snap = _make_vis_snapshot(
        enemies=[{"pos_x": 400.0, "pos_y": 0.0, "pos_z": 0.0, "spotted": True, "spotted_by_slots": (0,)}]
    )
    t = project_visible_enemies(snap, ego_slot=0)
    assert isinstance(t, LiveVisibilityTargets)
    assert t.enemy_los is True
    assert t.crosshair_on_enemy is True
    assert t.visible_enemy_count == 1
    assert t.heatmap.shape == (18, 32)
    assert t.heatmap.dtype == np.float32
    assert set(np.unique(t.heatmap).tolist()).issubset({0.0, 1.0})
    assert float(t.heatmap[8:10, 15:17].min()) == 1.0
    assert float(t.heatmap[0, 0]) == 0.0
    assert t.nearest_visible_dist == pytest.approx(math.hypot(400.0, -18.0), rel=1e-4)


def test_project_visible_enemies_direction_signs_and_visualize_parity() -> None:
    snap_left = _make_vis_snapshot(
        enemies=[{"pos_x": 400.0, "pos_y": 100.0, "pos_z": 0.0, "spotted": True, "spotted_by_slots": (0,)}]
    )
    t_left = project_visible_enemies(snap_left, ego_slot=0)
    assert t_left.enemy_los is True
    assert t_left.crosshair_on_enemy is False
    assert t_left.target_delta_yaw > 0.0
    assert t_left.target_dx_norm < 0.0
    nz_rows_l, nz_cols_l = np.nonzero(t_left.heatmap)
    assert len(nz_cols_l) > 0 and bool((nz_cols_l < 16).all())
    vis_l = project_aim_delta(t_left.target_delta_pitch, t_left.target_delta_yaw, is_scoped=False)
    assert vis_l is not None
    assert (vis_l[0] - 0.5) < 0.0 and t_left.target_dx_norm < 0.0

    snap_rb = _make_vis_snapshot(
        enemies=[{"pos_x": 400.0, "pos_y": -100.0, "pos_z": -60.0, "spotted": True, "spotted_by_slots": (0,)}]
    )
    t_rb = project_visible_enemies(snap_rb, ego_slot=0)
    assert t_rb.enemy_los is True
    assert t_rb.target_delta_yaw < 0.0
    assert t_rb.target_dx_norm > 0.0
    assert t_rb.target_delta_pitch > 0.0
    assert t_rb.target_dy_norm > 0.0
    nz_rows_rb, nz_cols_rb = np.nonzero(t_rb.heatmap)
    assert len(nz_rows_rb) > 0 and bool((nz_rows_rb >= 9).all()) and bool((nz_cols_rb >= 16).all())
    vis_rb = project_aim_delta(t_rb.target_delta_pitch, t_rb.target_delta_yaw, is_scoped=False)
    assert vis_rb is not None
    assert (vis_rb[0] - 0.5) > 0.0 and (vis_rb[1] - 0.5) > 0.0


def test_project_visible_enemies_zoomed_fov_handling() -> None:
    snap_wide = _make_vis_snapshot(
        ego_fov=90,
        enemies=[{"pos_x": 400.0, "pos_y": 250.0, "pos_z": 0.0, "spotted": True, "spotted_by_slots": (0,)}],
    )
    t_wide = project_visible_enemies(snap_wide, ego_slot=0)
    assert t_wide.enemy_los is True
    assert float(t_wide.heatmap.sum()) > 0.0

    snap_narrow = _make_vis_snapshot(
        ego_fov=40,
        enemies=[{"pos_x": 400.0, "pos_y": 250.0, "pos_z": 0.0, "spotted": True, "spotted_by_slots": (0,)}],
    )
    t_narrow = project_visible_enemies(snap_narrow, ego_slot=0)
    assert t_narrow.enemy_los is False
    assert float(t_narrow.heatmap.sum()) == 0.0

    snap_unscoped = _make_vis_snapshot(
        ego_fov=90,
        enemies=[{"pos_x": 400.0, "pos_y": 60.0, "pos_z": 0.0, "spotted": True, "spotted_by_slots": (0,)}],
    )
    snap_fov40 = _make_vis_snapshot(
        ego_fov=40,
        enemies=[{"pos_x": 400.0, "pos_y": 60.0, "pos_z": 0.0, "spotted": True, "spotted_by_slots": (0,)}],
    )
    snap_legacy_scoped = _make_vis_snapshot(
        ego_fov=90,
        ego_is_scoped=True,
        ego_zoom_level=1.0,
        enemies=[{"pos_x": 400.0, "pos_y": 60.0, "pos_z": 0.0, "spotted": True, "spotted_by_slots": (0,)}],
    )
    t_un = project_visible_enemies(snap_unscoped, ego_slot=0)
    t_f40 = project_visible_enemies(snap_fov40, ego_slot=0)
    t_leg = project_visible_enemies(snap_legacy_scoped, ego_slot=0)

    assert abs(t_f40.target_dx_norm) > abs(t_un.target_dx_norm)
    assert float(t_f40.heatmap.sum()) > float(t_un.heatmap.sum())
    assert t_f40.target_delta_yaw == pytest.approx(t_un.target_delta_yaw, abs=1e-5)
    assert t_f40.target_delta_pitch == pytest.approx(t_un.target_delta_pitch, abs=1e-5)
    assert t_leg.target_dx_norm == pytest.approx(t_f40.target_dx_norm, rel=1e-5)


def test_project_visible_enemies_excludes_occluded_and_behind_enemies() -> None:
    snap_unspotted = _make_vis_snapshot(
        enemies=[{"pos_x": 400.0, "pos_y": 0.0, "pos_z": 0.0, "spotted": False, "spotted_by_slots": ()}]
    )
    t_occ = project_visible_enemies(snap_unspotted, ego_slot=0, require_spotted=True)
    assert t_occ.enemy_los is False
    assert t_occ.crosshair_on_enemy is False
    assert t_occ.visible_enemy_count == 0
    assert float(t_occ.heatmap.sum()) == 0.0
    assert (t_occ.target_delta_pitch, t_occ.target_delta_yaw) == (0.0, 0.0)

    t_nospot = project_visible_enemies(snap_unspotted, ego_slot=0, require_spotted=False)
    assert t_nospot.enemy_los is True
    assert t_nospot.visible_enemy_count == 1

    # Spotted by teammate slot 1 only, not ego slot 0.
    snap_teammate = _make_vis_snapshot(
        enemies=[{"pos_x": 400.0, "pos_y": 0.0, "pos_z": 0.0, "spotted": True, "spotted_by_slots": (1,)}]
    )
    t_tm = project_visible_enemies(snap_teammate, ego_slot=0, require_spotted=True)
    assert t_tm.enemy_los is False
    assert t_tm.visible_enemy_count == 0

    # Behind camera even if spotted_by_slots contains ego.
    snap_behind = _make_vis_snapshot(
        enemies=[{"pos_x": -300.0, "pos_y": 0.0, "pos_z": 0.0, "spotted": True, "spotted_by_slots": (0,)}]
    )
    t_bh = project_visible_enemies(snap_behind, ego_slot=0, require_spotted=True)
    assert t_bh.enemy_los is False
    assert float(t_bh.heatmap.sum()) == 0.0

    # Mixed: occluded enemy on crosshair + visible enemy off-center -> only visible enemy is projected.
    snap_mixed = _make_vis_snapshot(
        enemies=[
            {"pos_x": 400.0, "pos_y": 0.0, "pos_z": 0.0, "spotted": False, "spotted_by_slots": ()},
            {"pos_x": 400.0, "pos_y": 100.0, "pos_z": 0.0, "spotted": True, "spotted_by_slots": (0,)},
        ]
    )
    t_mix = project_visible_enemies(snap_mixed, ego_slot=0, require_spotted=True)
    assert t_mix.visible_enemy_count == 1
    assert t_mix.crosshair_on_enemy is False
    assert t_mix.target_delta_yaw > 5.0
    assert t_mix.target_slot == 6


def test_live_env_exposes_snapshot_and_vis_targets_without_leaking_obs() -> None:
    class _VisibleFakeServer(_FakeServerBridge):
        def get_state(self, *, drain: bool = True) -> LiveServerSnapshot:
            self.tick += 4
            self.step_in_round += 1
            return _make_vis_snapshot(
                enemies=[
                    {
                        "pos_x": 400.0,
                        "pos_y": 0.0,
                        "pos_z": 0.0,
                        "spotted": True,
                        "spotted_by_slots": (0,),
                    }
                ]
            )

    env = LiveCS2Env(
        LiveCS2EnvConfig(step_hz=16.0, pace_realtime=False, max_episode_steps=16),
        server_client=_VisibleFakeServer(),  # type: ignore[arg-type]
        client_bridge=MockClientBridge(height=252, width=448),
    )
    expected_obs_keys = {"rgb", "own_team", "own_mask", "opp_team", "opp_mask", "global_state", "ego_own_idx"}

    obs0, info0 = env.reset()
    assert set(obs0.keys()) == expected_obs_keys
    assert env._last_snapshot is info0["snapshot"]
    assert env._last_vis_targets is info0["live_vis_targets"]
    assert isinstance(info0["live_vis_targets"], LiveVisibilityTargets)
    assert info0["live_vis_targets"].enemy_los is True

    act = {
        "pitch_bin": 32,
        "yaw_bin": 32,
        "buttons": np.zeros(12, dtype=np.float32),
        "weapon_class": 0,
    }
    obs1, _rew, _term, _trunc, info1 = env.step(act)
    assert set(obs1.keys()) == expected_obs_keys
    assert env._last_snapshot is info1["snapshot"]
    assert env._last_vis_targets is info1["live_vis_targets"]
    assert isinstance(info1["live_vis_targets"], LiveVisibilityTargets)
    assert info1["live_vis_targets"].enemy_los is True
    env.close()


def test_dagger_teacher_visible_only_fire_gating_and_speed_cap() -> None:
    space = ActionSpace()
    cfg = LiveDAggerConfig(
        teacher_aim_kp=0.85,
        teacher_max_pitch_deg=5.0,
        teacher_max_yaw_deg=10.0,
        teacher_fire_max_deg=2.5,
        teacher_crouch_fire=True,
    )

    # 1. Occluded enemy directly on crosshair -> no aim turn, no fire.
    snap_occ = _make_vis_snapshot(
        enemies=[{"pos_x": 400.0, "pos_y": 0.0, "pos_z": 0.0, "spotted": False, "spotted_by_slots": ()}]
    )
    vis_occ = project_visible_enemies(snap_occ, ego_slot=0)
    assert vis_occ.enemy_los is False
    act_occ = compute_privileged_teacher_action(snap_occ, vis_occ, space, cfg, ego_slot=0)
    assert act_occ["pitch_bin"] == 32
    assert act_occ["yaw_bin"] == 32
    assert act_occ["buttons"][7] == 0.0

    # 2. Visible off-center enemy -> yaw slews left (>0) capped at max_yaw_deg, fire == 0.
    snap_off = _make_vis_snapshot(
        enemies=[{"pos_x": 400.0, "pos_y": 250.0, "pos_z": 0.0, "spotted": True, "spotted_by_slots": (0,)}]
    )
    vis_off = project_visible_enemies(snap_off, ego_slot=0)
    assert vis_off.enemy_los is True
    assert vis_off.crosshair_on_enemy is False
    act_off = compute_privileged_teacher_action(snap_off, vis_off, space, cfg, ego_slot=0)
    yaw_deg = float(space.dequantize_yaw(np.array([act_off["yaw_bin"]]))[0])
    assert 0.5 < yaw_deg <= cfg.teacher_max_yaw_deg + 0.5
    assert act_off["buttons"][7] == 0.0

    # 3. Visible centered enemy -> fire == 1.0 even with ammo_clip=0.0, WASD == 0.0.
    snap_on = _make_vis_snapshot(
        enemies=[{"pos_x": 400.0, "pos_y": 0.0, "pos_z": 0.0, "spotted": True, "spotted_by_slots": (0,)}]
    )
    vis_on = project_visible_enemies(snap_on, ego_slot=0)
    assert vis_on.enemy_los is True
    assert vis_on.crosshair_on_enemy is True
    act_on = compute_privileged_teacher_action(snap_on, vis_on, space, cfg, ego_slot=0)
    assert act_on["buttons"][7] == 1.0
    assert float(act_on["buttons"][:4].sum()) == 0.0

    # 4. Reloading suppresses fire.
    ego_reloading = LivePlayerState(
        slot=snap_on.players[0].slot,
        name=snap_on.players[0].name,
        is_bot=False,
        team_num=3,
        player_alive=True,
        health=100.0,
        is_reloading=True,
        fov=90,
    )
    snap_reload = LiveServerSnapshot(
        tick=snap_on.tick,
        server_time=snap_on.server_time,
        map_name=snap_on.map_name,
        round_idx=snap_on.round_idx,
        round_phase=snap_on.round_phase,
        players=(ego_reloading, *snap_on.players[1:]),
    )
    act_reload = compute_privileged_teacher_action(snap_reload, vis_on, space, cfg, ego_slot=0)
    assert act_reload["buttons"][7] == 0.0

    # 5. Safe defaults for None / dead ego.
    act_none = compute_privileged_teacher_action(None, None, space, cfg)
    assert act_none["pitch_bin"] == 32
    assert act_none["yaw_bin"] == 32
    assert float(act_none["buttons"].sum()) == 0.0
    assert act_none["weapon_class"] == 0


def test_dagger_beta_mixing_and_pre_step_alignment(tmp_path) -> None:
    class _AlternatingVisServer(_FakeServerBridge):
        def get_state(self, *, drain: bool = True) -> LiveServerSnapshot:
            self.tick += 4
            is_over = self.step_in_round >= self.steps_per_round
            if self.step_in_round == 0:
                # Frame t=0 after reset: visible enemy to the left -> yaw > 0, enemy_los=True
                snap = _make_vis_snapshot(
                    enemies=[
                        {
                            "pos_x": 400.0,
                            "pos_y": 200.0,
                            "pos_z": 0.0,
                            "spotted": True,
                            "spotted_by_slots": (0,),
                        }
                    ]
                )
            else:
                # Subsequent steps: occluded enemy -> enemy_los=False
                snap = _make_vis_snapshot(
                    enemies=[
                        {
                            "pos_x": 400.0,
                            "pos_y": 0.0,
                            "pos_z": 0.0,
                            "spotted": False,
                            "spotted_by_slots": (),
                        }
                    ]
                )
            events = (
                ({"event": "round_end", "round_idx": self.round_idx, "winner": "CT"},)
                if is_over
                else ()
            )
            out = LiveServerSnapshot(
                tick=self.tick,
                server_time=float(self.tick) / 64.0,
                map_name="de_dust2",
                round_idx=self.round_idx,
                round_phase="over" if is_over else "live",
                players=snap.players,
                events=events,
            )
            self.step_in_round += 1
            return out

    def _make_vec_env() -> tuple[VectorizedLiveCS2Env, list[MockClientBridge]]:
        bridges = [MockClientBridge(height=252, width=448) for _ in range(2)]
        envs = [
            LiveCS2Env(
                LiveCS2EnvConfig(step_hz=16.0, pace_realtime=False, max_episode_steps=8),
                server_client=_AlternatingVisServer(steps_per_round=2),  # type: ignore[arg-type]
                client_bridge=b,
            )
            for b in bridges
        ]
        return VectorizedLiveCS2Env(envs, step_hz=16.0, pace_realtime=False), bridges

    tiny_cfg = VisualActionPolicyConfig(
        backbone="dinov2_s",
        pretrained=False,
        d_model=64,
        n_layers=1,
        n_heads=4,
        use_aux_heads=True,
        use_spatial_aim_readout=True,
        freeze_backbone=True,
    )

    # Case A: beta=1.0 executes teacher actions and preserves pre-step s_t alignment across resets.
    vec_env_t, bridges_t = _make_vec_env()
    policy_t = VisualActionPolicy(tiny_cfg)
    trainer_t = LiveDAggerTrainer(
        vec_env_t,
        LiveDAggerConfig(
            output_dir=str(tmp_path / "dagger_beta1"),
            rollout_steps=8,
            context_len=4,
            chunk_len=4,
            beta_start=1.0,
            beta_min=1.0,
            beta_decay=1.0,
            precision="fp32",
        ),
        policy=policy_t,
        device="cpu",
    )
    stats_t = trainer_t.collect_rollout()
    assert stats_t["teacher_action_frac"] == 1.0

    for w in range(2):
        buf = trainer_t.buffers[w]
        assert buf.size > 0
        for idx in range(buf.size):
            if buf.episode_start[idx]:
                # s_0 after reset had visible left enemy: enemy_los==1, heatmap non-zero in left cols.
                assert buf.aux_valid[idx]
                assert buf.aux_enemy_los[idx] == 1.0
                assert float(buf.aux_heatmap[idx].sum()) > 0.0
                _, cols = np.nonzero(buf.aux_heatmap[idx])
                assert bool((cols < 16).all())
                assert buf.target_yaw_bin[idx] > 32
            else:
                # Subsequent step had occluded enemy: enemy_los==0, heatmap all zero.
                assert buf.aux_valid[idx]
                assert buf.aux_enemy_los[idx] == 0.0
                assert float(buf.aux_heatmap[idx].sum()) == 0.0
                assert buf.target_yaw_bin[idx] == 32
        # Executed actions at t=0 steps sent positive delta_yaw to client bridge.
        hist = bridges_t[w].applied_actions
        assert any(float(h["delta_yaw"]) > 1.0 for h in hist)
    vec_env_t.close()

    # Case B: beta=0.0 executes student actions while still recording teacher targets.
    vec_env_s, _ = _make_vec_env()
    policy_s = VisualActionPolicy(tiny_cfg)
    trainer_s = LiveDAggerTrainer(
        vec_env_s,
        LiveDAggerConfig(
            output_dir=str(tmp_path / "dagger_beta0"),
            rollout_steps=6,
            context_len=4,
            chunk_len=4,
            beta_start=0.0,
            beta_min=0.0,
            beta_decay=1.0,
            precision="fp32",
        ),
        policy=policy_s,
        device="cpu",
    )
    stats_s = trainer_s.collect_rollout()
    assert stats_s["teacher_action_frac"] == 0.0
    assert any(
        bool((b.aux_enemy_los[: b.size] > 0.5).any()) for b in trainer_s.buffers if b.size > 0
    )
    vec_env_s.close()


def test_dagger_update_aux_heads_and_active_prev_action_dropout(tmp_path) -> None:
    class _VisFakeServer(_FakeServerBridge):
        def get_state(self, *, drain: bool = True) -> LiveServerSnapshot:
            self.tick += 4
            self.step_in_round += 1
            return _make_vis_snapshot(
                enemies=[
                    {
                        "pos_x": 400.0,
                        "pos_y": 100.0,
                        "pos_z": 0.0,
                        "spotted": True,
                        "spotted_by_slots": (0,),
                    }
                ]
            )

    env = LiveCS2Env(
        LiveCS2EnvConfig(step_hz=16.0, pace_realtime=False, max_episode_steps=16),
        server_client=_VisFakeServer(steps_per_round=6),  # type: ignore[arg-type]
        client_bridge=MockClientBridge(height=252, width=448),
    )
    policy = VisualActionPolicy(
        VisualActionPolicyConfig(
            backbone="dinov2_s",
            pretrained=False,
            d_model=64,
            n_layers=1,
            n_heads=4,
            use_aux_heads=True,
            use_spatial_aim_readout=True,
            freeze_backbone=True,
            prev_action_dropout=0.5,
            use_prev_action_norm=True,
            prev_action_scale=0.5,
        )
    )
    trainer = LiveDAggerTrainer(
        env,
        LiveDAggerConfig(
            output_dir=str(tmp_path / "dagger_upd"),
            total_updates=2,
            rollout_steps=8,
            context_len=4,
            chunk_len=4,
            dagger_epochs=2,
            minibatch_chunks=2,
            freeze_backbone=True,
            cache_backbone_tokens=True,
            prev_action_dropout=0.5,
            use_prev_action_norm=True,
            prev_action_scale=0.5,
            precision="fp32",
        ),
        policy=policy,
        device="cpu",
    )
    assert trainer.cache_mode == "backbone_tokens"

    bb_before = [p.detach().clone() for p in trainer.policy.backbone.parameters()]
    hm_before = [p.detach().clone() for p in trainer.policy.aux_heatmap_head.parameters()]
    los_before = [p.detach().clone() for p in trainer.policy.aux_enemy_los_head.parameters()]
    ch_before = [p.detach().clone() for p in trainer.policy.aux_crosshair_enemy_head.parameters()]
    yaw_before = [p.detach().clone() for p in trainer.policy.yaw_head.parameters()]

    trainer.collect_rollout()
    upd = trainer.dagger_update()

    # Inside/after dagger_update: trainable policy is in train() (prev_action_dropout active),
    # while frozen backbone remains in eval().
    assert trainer.policy.training is True
    assert trainer.policy.backbone.training is False
    assert np.isfinite(upd["total_loss"])
    assert np.isfinite(upd["aux_heatmap_loss"])
    assert np.isfinite(upd["aux_enemy_los_loss"])
    assert np.isfinite(upd["aux_crosshair_enemy_loss"])

    for p0, p1 in zip(bb_before, trainer.policy.backbone.parameters(), strict=True):
        assert torch.equal(p0, p1)
    assert any(
        not torch.equal(p0, p1)
        for p0, p1 in zip(hm_before, trainer.policy.aux_heatmap_head.parameters(), strict=True)
    )
    assert any(
        not torch.equal(p0, p1)
        for p0, p1 in zip(los_before, trainer.policy.aux_enemy_los_head.parameters(), strict=True)
    )
    assert any(
        not torch.equal(p0, p1)
        for p0, p1 in zip(
            ch_before, trainer.policy.aux_crosshair_enemy_head.parameters(), strict=True
        )
    )
    assert any(
        not torch.equal(p0, p1)
        for p0, p1 in zip(yaw_before, trainer.policy.yaw_head.parameters(), strict=True)
    )
    env.close()


def test_dagger_diagnostic_metrics_and_target_dir_acc() -> None:
    space = ActionSpace()
    yaw_center_bin = space.config.yaw_bins // 2
    assert yaw_center_bin == 32
    pos_yaw_bin = int(space.quantize_yaw(np.array([10.0], dtype=np.float32))[0])
    neg_yaw_bin = int(space.quantize_yaw(np.array([-10.0], dtype=np.float32))[0])

    bsz, seq = 1, 2
    pitch_logits = torch.full((bsz, seq, 65), -10.0)
    pitch_logits[..., 32] = 10.0  # E[dp] ~= 0
    yaw_logits_good = torch.full((bsz, seq, 65), -10.0)
    yaw_logits_good[0, 0, pos_yaw_bin] = 10.0  # +yaw on dx < 0 -> right direction
    yaw_logits_good[0, 1, yaw_center_bin] = 10.0  # 0 yaw on non-visible frame

    yaw_logits_bad = torch.full((bsz, seq, 65), -10.0)
    yaw_logits_bad[0, 0, neg_yaw_bin] = 10.0  # -yaw on dx < 0 -> wrong direction
    yaw_logits_bad[0, 1, yaw_center_bin] = 10.0

    btn_logits = torch.zeros((bsz, seq, 12))
    btn_logits[0, 0, 7] = 4.0  # high fire prob when visible
    btn_logits[0, 1, 7] = -4.0  # low fire prob when non-visible

    hm_logits = torch.full((bsz, seq, 18, 32), -4.0)
    hm_logits[0, 0, 9, 10] = 3.0

    valid = torch.ones((bsz, seq), dtype=torch.bool)
    aux_valid = torch.ones((bsz, seq), dtype=torch.bool)
    enemy_los = torch.tensor([[1.0, 0.0]])
    dx = torch.tensor([[-0.25, 0.0]])
    dy = torch.tensor([[0.0, 0.0]])

    diag_good = compute_dagger_diagnostics(
        {
            "pitch_logits": pitch_logits,
            "yaw_logits": yaw_logits_good,
            "button_logits": btn_logits,
            "aux_enemy_heatmap_logits": hm_logits,
        },
        space,
        valid_mask=valid,
        aux_valid_mask=aux_valid,
        enemy_los=enemy_los,
        target_dx_norm=dx,
        target_dy_norm=dy,
    )
    assert diag_good["target_dir_acc"] == pytest.approx(1.0)
    assert diag_good["fire_p_vis"] > 0.95
    assert diag_good["fire_p_novis"] < 0.05
    assert 0.45 < diag_good["p_yaw_zero"] < 0.55
    assert diag_good["abs_e_yaw"] > 4.0
    expected_hm_peak = 0.5 * (1.0 / (1.0 + math.exp(-3.0)) + 1.0 / (1.0 + math.exp(4.0)))
    assert diag_good["hm_peak"] == pytest.approx(expected_hm_peak, abs=1e-4)

    diag_bad = compute_dagger_diagnostics(
        {
            "pitch_logits": pitch_logits,
            "yaw_logits": yaw_logits_bad,
            "button_logits": btn_logits,
            "aux_enemy_heatmap_logits": hm_logits,
        },
        space,
        valid_mask=valid,
        aux_valid_mask=aux_valid,
        enemy_los=enemy_los,
        target_dx_norm=dx,
        target_dy_norm=dy,
    )
    assert diag_bad["target_dir_acc"] == pytest.approx(0.0)


def test_dagger_evaluate_fast_slice_and_checkpoint_roundtrip(tmp_path) -> None:
    eval_scs = resolve_scenarios(FAST_EVAL_SCENARIO_NAMES)[:2]
    envs = [
        LiveCS2Env(
            LiveCS2EnvConfig(
                step_hz=16.0,
                pace_realtime=False,
                use_combat_scenarios=True,
                max_episode_steps=16,
            ),
            server_client=_FakeServerBridge(steps_per_round=4),  # type: ignore[arg-type]
            client_bridge=MockClientBridge(height=252, width=448),
        )
        for _ in range(2)
    ]
    vec_env = VectorizedLiveCS2Env(envs, step_hz=16.0, pace_realtime=False)

    policy = VisualActionPolicy(
        VisualActionPolicyConfig(
            backbone="dinov2_s",
            pretrained=False,
            d_model=64,
            n_layers=1,
            n_heads=4,
            use_aux_heads=True,
            use_spatial_aim_readout=True,
            use_prev_action_norm=True,
            prev_action_scale=0.5,
            prev_action_dropout=0.35,
            freeze_backbone=True,
        )
    )
    out_dir = tmp_path / "dagger_rt"
    cfg = LiveDAggerConfig(
        policy_checkpoint=None,
        output_dir=str(out_dir),
        total_updates=4,
        rollout_steps=8,
        context_len=4,
        chunk_len=4,
        dagger_epochs=1,
        minibatch_chunks=2,
        beta_start=0.8,
        beta_min=0.1,
        beta_decay=0.5,
        use_spatial_aim_readout=True,
        use_prev_action_norm=True,
        prev_action_scale=0.5,
        prev_action_dropout=0.35,
        save_every_updates=1,
        eval_every_updates=2,
        eval_repeats=1,
        precision="fp32",
    )
    trainer = LiveDAggerTrainer(vec_env, cfg, policy=policy, device="cpu")
    history = trainer.train(num_updates=2)
    assert len(history) == 2
    assert (out_dir / "latest.pt").exists()
    assert (out_dir / "best.pt").exists()
    assert (out_dir / "update_0001.pt").exists()
    assert (out_dir / "update_0002.pt").exists()
    assert (out_dir / "metrics.jsonl").exists()

    # Unshaped fast slice evaluation restores shaping_enabled and resets _initialized.
    ev = trainer.evaluate_fast_slice(scenarios=eval_scs, repeats=1)
    assert ev["num_episodes"] == 2
    assert all(e.shaping_enabled is True for e in vec_env.envs)
    assert trainer._initialized is False

    # Phase B load_stage2_actor must load Phase A checkpoints cleanly with R1 parity.
    loaded_actor, loaded_raw_cfg = load_stage2_actor(out_dir / "best.pt", device="cpu")
    assert loaded_actor.cfg.use_spatial_aim_readout is True
    assert loaded_actor.cfg.use_prev_action_norm is True
    assert loaded_actor.cfg.prev_action_scale == pytest.approx(0.5)
    assert loaded_raw_cfg["model"]["use_prev_action_norm"] is True

    # Resume round-trip restores update_idx, global_env_steps, best_metric, and beta schedule.
    resumed_cfg = LiveDAggerConfig(
        policy_checkpoint=None,
        output_dir=str(out_dir),
        resume_checkpoint=str(out_dir / "latest.pt"),
        total_updates=4,
        rollout_steps=8,
        context_len=4,
        chunk_len=4,
        dagger_epochs=1,
        minibatch_chunks=2,
        beta_start=0.8,
        beta_min=0.1,
        beta_decay=0.5,
        use_spatial_aim_readout=True,
        use_prev_action_norm=True,
        prev_action_scale=0.5,
        prev_action_dropout=0.35,
        precision="fp32",
    )
    resumed = LiveDAggerTrainer(
        vec_env,
        resumed_cfg,
        policy=VisualActionPolicy(policy.cfg),
        device="cpu",
    )
    assert resumed.update_idx == 2
    assert resumed.global_env_steps == trainer.global_env_steps
    assert resumed.best_metric == pytest.approx(trainer.best_metric)
    assert resumed.current_beta() == pytest.approx(0.8 * (0.5**2))

    # Also verify load_policy_for_dagger handles stage2b_awr/best.pt if present locally.
    stage2b_ckpt = Path("runs/stage2b_awr/best.pt")
    if stage2b_ckpt.exists():
        s2_pol, s2_cfg = load_policy_for_dagger(stage2b_ckpt, device="cpu", cfg=cfg)
        assert s2_pol.cfg.use_prev_action_norm is True
        assert s2_pol.cfg.prev_action_scale == pytest.approx(0.5)
        assert s2_cfg["model"]["use_spatial_aim_readout"] is True

    vec_env.close()


class _VisCombatFakeServer:
    """Mock CS2 bridge with a visible enemy and combat/round-win events for R4/E2E tests."""

    def __init__(self, *, steps_per_round: int = 4, alternating_vis: bool = False) -> None:
        self.steps_per_round = steps_per_round
        self.alternating_vis = alternating_vis
        self.round_idx = 0
        self.step_in_round = 0
        self.tick = 64
        self.reset_bot_difficulties: list[Any] = []

    def reset_round(self, **kwargs: Any) -> dict[str, Any]:
        self.round_idx += 1
        self.step_in_round = 0
        self.tick += 64
        self.reset_bot_difficulties.append(kwargs.get("bot_difficulty"))
        return {"ok": True}

    def get_state(self, *, drain: bool = True) -> LiveServerSnapshot:
        self.tick += 4
        events: list[dict[str, Any]] = []
        round_phase = "live"
        if self.step_in_round == 1:
            events.append(
                {
                    "event": "player_hurt",
                    "player_slot": 5,
                    "attacker_slot": 0,
                    "victim_team": 2,
                    "attacker_team": 3,
                    "dmg_health": 45,
                }
            )
        if self.step_in_round == max(1, self.steps_per_round - 1):
            events.append(
                {
                    "event": "player_death",
                    "player_slot": 5,
                    "attacker_slot": 0,
                    "assister_slot": -1,
                    "victim_team": 2,
                    "attacker_team": 3,
                }
            )
        if self.step_in_round >= self.steps_per_round:
            round_phase = "over"
            events.append(
                {
                    "event": "round_end",
                    "round_idx": self.round_idx,
                    "winner": "CT",
                    "reason": "Elimination",
                }
            )
        enemy_visible = (self.step_in_round == 0) if self.alternating_vis else True
        snap = _make_vis_snapshot(
            enemies=[
                {
                    "pos_x": 400.0,
                    "pos_y": 140.0,
                    "pos_z": 0.0,
                    "spotted": enemy_visible,
                    "spotted_by_slots": (0,) if enemy_visible else (),
                }
            ]
        )
        snap = LiveServerSnapshot(
            tick=self.tick,
            server_time=self.tick / 64.0,
            map_name=snap.map_name,
            round_idx=self.round_idx,
            round_phase=round_phase,
            players=snap.players,
            events=tuple(events),
        )
        self.step_in_round += 1
        return snap


def test_ppo_overnight_fixes_preserved(tmp_path) -> None:
    assert NUM_ACTION_GROUPS == 6

    env = LiveCS2Env(
        LiveCS2EnvConfig(step_hz=16.0, pace_realtime=False, max_episode_steps=16),
        server_client=_FakeServerBridge(steps_per_round=4),  # type: ignore[arg-type]
        client_bridge=MockClientBridge(height=252, width=448),
    )
    policy = VisualActionPolicy(
        VisualActionPolicyConfig(
            backbone="dinov2_s",
            pretrained=False,
            d_model=64,
            n_layers=1,
            n_heads=4,
            use_aux_heads=True,
            use_spatial_aim_readout=True,
            use_prev_action_norm=True,
            prev_action_dropout=0.5,
            freeze_backbone=True,
        )
    )
    critic = SetIQLCritic(SetIQLCriticConfig(hidden_dim=64, num_heads=4, num_set_layers=1))

    # Fix 1 (eval() during ppo_update) + Fix 2 (precomputed_old_glp eliminates chunk-boundary KL).
    cfg_kl0 = OnlinePPOConfig(
        output_dir=str(tmp_path / "ppo_fixes_kl0"),
        total_updates=2,
        rollout_steps=16,
        context_len=8,
        chunk_len=4,
        ppo_epochs=1,
        minibatch_chunks=2,
        critic_warmup_updates=0,
        per_group_ppo_clipping=True,
        kl_coef=0.0,
        ent_coef=0.0,
        sil_coef=0.0,
        aux_coef=0.0,
        actor_lr=0.0,
        freeze_backbone=True,
        cache_backbone_tokens=True,
        compile_backbone=False,
        eval_every_updates=0,
        precision="fp32",
    )
    trainer = OnlinePPOTrainer(env, cfg_kl0, policy=policy, critic=critic, device="cpu")
    trainer.collect_rollout()
    stats = trainer.ppo_update()
    assert trainer.policy.training is False
    assert stats["approx_kl"] == pytest.approx(0.0, abs=1e-6)
    assert stats["clip_frac"] == pytest.approx(0.0, abs=1e-6)

    # Fix 3 (/ NUM_ACTION_GROUPS = 6 normalization): two unequal-length chunks (len 1 and len 3)
    # with raw advantages [-3.0, 1.0, 1.0, 1.0] (std = sqrt(3)) and minibatch_chunks=1 give
    # pg_loss = 0.5 * (sqrt(3) - 1/sqrt(3)) = 1/sqrt(3), NOT 6/sqrt(3).
    buf = trainer.buffers[0]
    buf.reset()
    dummy_obs = env.reset()[0]
    dummy_act = {
        "pitch_bin": 32,
        "yaw_bin": 32,
        "buttons": np.zeros((12,), dtype=np.float32),
        "weapon_class": 0,
    }
    tok_zero = np.zeros((buf.num_backbone_tokens, buf.backbone_dim), dtype=np.float16)
    for step_i in range(4):
        buf.add(
            obs=dummy_obs,
            action=dummy_act,
            prev_action=None,
            log_prob=0.0,
            value=0.0,
            reward=0.0,
            done=(step_i in (0, 3)),
            episode_start=(step_i in (0, 1)),
            group_log_prob=np.zeros((NUM_ACTION_GROUPS,), dtype=np.float32),
            backbone_tokens=tok_zero,
        )
    buf.advantages[:4] = np.array([-3.0, 1.0, 1.0, 1.0], dtype=np.float32)
    buf.returns[:4] = 0.0
    trainer.cfg = OnlinePPOConfig(
        output_dir=str(tmp_path / "ppo_fixes_kl0"),
        rollout_steps=4,
        context_len=8,
        chunk_len=4,
        ppo_epochs=1,
        minibatch_chunks=1,
        critic_warmup_updates=0,
        per_group_ppo_clipping=True,
        kl_coef=0.0,
        ent_coef=0.0,
        sil_coef=0.0,
        aux_coef=0.0,
        actor_lr=0.0,
        freeze_backbone=True,
        cache_backbone_tokens=True,
        compile_backbone=False,
        eval_every_updates=0,
        precision="fp32",
    )
    pg_stats = trainer.ppo_update()
    assert pg_stats["pg_loss"] == pytest.approx(1.0 / math.sqrt(3.0), abs=1e-4)
    env.close()

    # Fix 4 (critic_warmup_updates gates both PPO actor loss and aux heads during warmup).
    env2 = LiveCS2Env(
        LiveCS2EnvConfig(step_hz=16.0, pace_realtime=False, max_episode_steps=16),
        server_client=_VisCombatFakeServer(steps_per_round=4),  # type: ignore[arg-type]
        client_bridge=MockClientBridge(height=252, width=448),
    )
    policy2 = VisualActionPolicy(
        VisualActionPolicyConfig(
            backbone="dinov2_s",
            pretrained=False,
            d_model=64,
            n_layers=1,
            n_heads=4,
            use_aux_heads=True,
            use_spatial_aim_readout=True,
            freeze_backbone=True,
        )
    )
    critic2 = SetIQLCritic(SetIQLCriticConfig(hidden_dim=64, num_heads=4, num_set_layers=1))
    trainer2 = OnlinePPOTrainer(
        env2,
        OnlinePPOConfig(
            output_dir=str(tmp_path / "ppo_fixes_wu"),
            total_updates=2,
            rollout_steps=8,
            context_len=4,
            chunk_len=4,
            ppo_epochs=1,
            minibatch_chunks=2,
            critic_warmup_updates=1,
            aux_coef=0.5,
            actor_lr=1e-3,
            critic_lr=1e-3,
            freeze_backbone=True,
            cache_backbone_tokens=True,
            compile_backbone=False,
            eval_every_updates=0,
            precision="fp32",
        ),
        policy=policy2,
        critic=critic2,
        device="cpu",
    )
    actor_snap = {k: v.detach().clone() for k, v in trainer2.policy.named_parameters()}
    critic_snap = {k: v.detach().clone() for k, v in trainer2.critic.v_ego_net.named_parameters()}

    hist1 = trainer2.train(num_updates=1)
    assert hist1[0]["critic_warmup"] == 1.0
    assert trainer2.actor_update_idx == 0
    for k, v in trainer2.policy.named_parameters():
        assert torch.equal(actor_snap[k], v), f"Policy param {k} mutated during critic warmup!"
    assert any(
        not torch.equal(critic_snap[k], v)
        for k, v in trainer2.critic.v_ego_net.named_parameters()
    )

    hist2 = trainer2.train(num_updates=1)
    assert hist2[0]["critic_warmup"] == 0.0
    assert trainer2.actor_update_idx == 1
    assert any(
        not torch.equal(actor_snap[f"aux_heatmap_head.{k}"], v)
        for k, v in trainer2.policy.aux_heatmap_head.named_parameters()
        if f"aux_heatmap_head.{k}" in actor_snap
    )
    env2.close()


def test_ppo_aux_grounding_retention_and_prestep_alignment(tmp_path) -> None:
    # 1. Buffer growth preserves aux_* fields across _grow().
    buf = RolloutBuffer(capacity=16, cache_mode="backbone_tokens", num_backbone_tokens=8, backbone_dim=16)
    obs0 = {
        "own_team": np.zeros((5, PLAYER_FEATURE_DIM), dtype=np.float32),
        "own_mask": np.ones((5,), dtype=bool),
        "opp_team": np.zeros((5, PLAYER_FEATURE_DIM), dtype=np.float32),
        "opp_mask": np.ones((5,), dtype=bool),
        "global_state": np.zeros((GLOBAL_FEATURE_DIM,), dtype=np.float32),
        "ego_own_idx": 0,
    }
    act0 = {
        "pitch_bin": 32,
        "yaw_bin": 32,
        "buttons": np.zeros((12,), dtype=np.float32),
        "weapon_class": 0,
    }
    tok0 = np.zeros((8, 16), dtype=np.float16)
    for i in range(24):
        hm = np.zeros((18, 32), dtype=np.float32)
        hm[i % 18, i % 32] = 1.0
        vis = LiveVisibilityTargets(
            heatmap=hm,
            enemy_los=(i % 2 == 0),
            crosshair_on_enemy=(i % 3 == 0),
            target_delta_pitch=0.0,
            target_delta_yaw=0.0,
            target_dx_norm=0.0,
            target_dy_norm=0.0,
            nearest_visible_dist=300.0,
            visible_enemy_count=1 if (i % 2 == 0) else 0,
        )
        buf.add(
            obs=obs0,
            action=act0,
            prev_action=None,
            log_prob=0.0,
            value=0.0,
            reward=0.0,
            done=False,
            episode_start=(i == 0),
            backbone_tokens=tok0,
            vis_targets=vis,
        )
    assert buf.capacity >= 32
    assert buf.size == 24
    assert buf.aux_valid[:24].all()
    for i in range(24):
        assert buf.aux_heatmap[i, i % 18, i % 32] == pytest.approx(1.0)
        assert buf.aux_enemy_los[i] == pytest.approx(1.0 if i % 2 == 0 else 0.0)
        assert buf.aux_crosshair_enemy[i] == pytest.approx(1.0 if i % 3 == 0 else 0.0)

    # 2. aux_coef > 0 forces cache_mode="backbone_tokens" even with freeze_spatial_encoder=True,
    #    and pre-step s_t targets stay aligned across async resets in VectorizedLiveCS2Env.
    alt_envs = [
        LiveCS2Env(
            LiveCS2EnvConfig(step_hz=16.0, pace_realtime=False, max_episode_steps=16),
            server_client=_VisCombatFakeServer(steps_per_round=2, alternating_vis=True),  # type: ignore[arg-type]
            client_bridge=MockClientBridge(height=252, width=448),
        )
        for _ in range(2)
    ]
    vec_alt = VectorizedLiveCS2Env(alt_envs, step_hz=16.0, pace_realtime=False)
    pol_alt = VisualActionPolicy(
        VisualActionPolicyConfig(
            backbone="dinov2_s",
            pretrained=False,
            d_model=64,
            n_layers=1,
            n_heads=4,
            use_aux_heads=True,
            use_spatial_aim_readout=True,
            freeze_backbone=True,
        )
    )
    crit_alt = SetIQLCritic(SetIQLCriticConfig(hidden_dim=64, num_heads=4, num_set_layers=1))
    trainer_alt = OnlinePPOTrainer(
        vec_alt,
        OnlinePPOConfig(
            output_dir=str(tmp_path / "ppo_aux_align"),
            rollout_steps=8,
            context_len=4,
            chunk_len=4,
            freeze_backbone=True,
            freeze_spatial_encoder=True,
            cache_backbone_tokens=True,
            compile_backbone=False,
            aux_coef=0.25,
            eval_every_updates=0,
            precision="fp32",
        ),
        policy=pol_alt,
        critic=crit_alt,
        device="cpu",
    )
    assert trainer_alt.cache_mode == "backbone_tokens"
    assert trainer_alt.buffers[0].store_backbone_tokens is True
    trainer_alt.collect_rollout()
    for w_buf in trainer_alt.buffers:
        if w_buf.size == 0:
            continue
        assert w_buf.aux_valid[: w_buf.size].all()
        for idx in range(w_buf.size):
            if w_buf.episode_start[idx]:
                assert w_buf.aux_enemy_los[idx] == 1.0
                assert float(w_buf.aux_heatmap[idx, :, :16].sum()) > 0.0
            else:
                assert w_buf.aux_enemy_los[idx] == 0.0
                assert float(w_buf.aux_heatmap[idx].sum()) == 0.0
    vec_alt.close()

    # 3. Aux grounding loss updates aux heads and drives down aux_hm_loss across PPO updates.
    vis_env = LiveCS2Env(
        LiveCS2EnvConfig(step_hz=16.0, pace_realtime=False, max_episode_steps=16),
        server_client=_VisCombatFakeServer(steps_per_round=4, alternating_vis=False),  # type: ignore[arg-type]
        client_bridge=MockClientBridge(height=252, width=448),
    )
    pol_vis = VisualActionPolicy(
        VisualActionPolicyConfig(
            backbone="dinov2_s",
            pretrained=False,
            d_model=64,
            n_layers=1,
            n_heads=4,
            use_aux_heads=True,
            use_spatial_aim_readout=True,
            freeze_backbone=True,
        )
    )
    crit_vis = SetIQLCritic(SetIQLCriticConfig(hidden_dim=64, num_heads=4, num_set_layers=1))
    trainer_vis = OnlinePPOTrainer(
        vis_env,
        OnlinePPOConfig(
            output_dir=str(tmp_path / "ppo_aux_retain"),
            total_updates=3,
            rollout_steps=8,
            context_len=4,
            chunk_len=4,
            ppo_epochs=2,
            minibatch_chunks=2,
            critic_warmup_updates=0,
            aux_coef=0.5,
            kl_coef=0.05,
            actor_lr=5e-4,
            freeze_backbone=True,
            cache_backbone_tokens=True,
            compile_backbone=False,
            eval_every_updates=0,
            precision="fp32",
        ),
        policy=pol_vis,
        critic=crit_vis,
        device="cpu",
    )
    hm_before = [p.detach().clone() for p in trainer_vis.policy.aux_heatmap_head.parameters()]
    los_before = [p.detach().clone() for p in trainer_vis.policy.aux_enemy_los_head.parameters()]
    ch_before = [
        p.detach().clone() for p in trainer_vis.policy.aux_crosshair_enemy_head.parameters()
    ]
    hist = trainer_vis.train(num_updates=3)
    assert all(
        np.isfinite(r["aux_loss"])
        and r["aux_loss"] > 0.0
        and np.isfinite(r["aux_hm_loss"])
        and np.isfinite(r["aux_hm_peak"])
        for r in hist
    )
    assert hist[-1]["aux_hm_loss"] < hist[0]["aux_hm_loss"]
    assert any(
        not torch.equal(p0, p1)
        for p0, p1 in zip(hm_before, trainer_vis.policy.aux_heatmap_head.parameters(), strict=True)
    )
    assert any(
        not torch.equal(p0, p1)
        for p0, p1 in zip(
            los_before, trainer_vis.policy.aux_enemy_los_head.parameters(), strict=True
        )
    )
    assert any(
        not torch.equal(p0, p1)
        for p0, p1 in zip(
            ch_before, trainer_vis.policy.aux_crosshair_enemy_head.parameters(), strict=True
        )
    )
    vis_env.close()


def test_ppo_dagger_warmstart_kl_anchor_and_curriculum(tmp_path) -> None:
    # 1. Verify configs/online_ppo.yaml R4 settings (eval_repeats=4, aux_coef>0, curriculum).
    with open("configs/online_ppo.yaml", encoding="utf-8") as f:
        yaml_cfg = yaml.safe_load(f)
    ppo_sec = yaml_cfg["ppo"]
    assert int(ppo_sec["eval_repeats"]) >= 4
    assert float(ppo_sec["aux_coef"]) > 0.0
    assert tuple(ppo_sec["curriculum_difficulties"]) == (0, 1, 2)

    # 2. Save tiny Phase A DAgger checkpoint and separate baseline KL anchor checkpoint.
    dagger_pol = VisualActionPolicy(
        VisualActionPolicyConfig(
            backbone="dinov2_s",
            pretrained=False,
            d_model=64,
            n_layers=1,
            n_heads=4,
            use_aux_heads=True,
            use_spatial_aim_readout=True,
            use_prev_action_norm=True,
            prev_action_scale=0.5,
            prev_action_dropout=0.35,
            freeze_backbone=True,
        )
    )
    anchor_pol = VisualActionPolicy(
        VisualActionPolicyConfig(
            backbone="dinov2_s",
            pretrained=False,
            d_model=64,
            n_layers=1,
            n_heads=4,
            use_aux_heads=True,
            use_spatial_aim_readout=True,
            use_prev_action_norm=False,
            prev_action_scale=1.0,
            prev_action_dropout=0.0,
            freeze_backbone=True,
        )
    )
    with torch.no_grad():
        anchor_pol.yaw_head.bias.fill_(1.5)
    dagger_ckpt = tmp_path / "dagger_best.pt"
    anchor_ckpt = tmp_path / "anchor_best.pt"
    torch.save(
        {"model": dagger_pol.state_dict(), "config": _materialize_policy_config(dagger_pol)},
        dagger_ckpt,
    )
    torch.save(
        {"model": anchor_pol.state_dict(), "config": _materialize_policy_config(anchor_pol)},
        anchor_ckpt,
    )

    loaded_ov, loaded_ov_cfg = load_stage2_actor(
        anchor_ckpt,
        device="cpu",
        model_overrides={"prev_action_scale": 0.25},
    )
    assert loaded_ov.cfg.prev_action_scale == pytest.approx(0.25)
    assert loaded_ov_cfg["model"]["prev_action_scale"] == pytest.approx(0.25)

    # 3. Initialize OnlinePPOTrainer from Phase A DAgger ckpt + separate KL anchor ckpt,
    #    test 32-episode eval (repeats=4 x 8 FAST_EVAL_SCENARIO_NAMES), and curriculum 0 -> 1 -> 2.
    servers = [_VisCombatFakeServer(steps_per_round=1) for _ in range(2)]
    envs = [
        LiveCS2Env(
            LiveCS2EnvConfig(
                step_hz=16.0,
                pace_realtime=False,
                use_combat_scenarios=True,
                bot_difficulty=0,
                max_episode_steps=8,
            ),
            server_client=srv,  # type: ignore[arg-type]
            client_bridge=MockClientBridge(height=252, width=448),
        )
        for srv in servers
    ]
    vec_env = VectorizedLiveCS2Env(envs, step_hz=16.0, pace_realtime=False)
    critic = SetIQLCritic(SetIQLCriticConfig(hidden_dim=64, num_heads=4, num_set_layers=1))
    out_dir = tmp_path / "ppo_curr"
    trainer = OnlinePPOTrainer(
        vec_env,
        OnlinePPOConfig(
            policy_checkpoint=str(dagger_ckpt),
            kl_anchor_checkpoint=str(anchor_ckpt),
            output_dir=str(out_dir),
            total_updates=4,
            rollout_steps=8,
            context_len=4,
            chunk_len=4,
            ppo_epochs=1,
            minibatch_chunks=2,
            kl_coef=0.1,
            aux_coef=0.0,
            freeze_backbone=True,
            freeze_spatial_encoder=True,
            cache_backbone_tokens=True,
            compile_backbone=False,
            eval_every_updates=1,
            eval_repeats=1,
            save_every_updates=1,
            curriculum_enabled=True,
            curriculum_difficulties=(0, 1, 2),
            curriculum_promote_win_rate=0.65,
            curriculum_promote_kills_per_ep=0.5,
            curriculum_promote_streak=1,
            precision="fp32",
        ),
        critic=critic,
        device="cpu",
    )
    assert trainer.cache_mode == "backbone_tokens"
    assert trainer.policy.cfg.use_prev_action_norm is True
    assert trainer.ref_policy.cfg.use_prev_action_norm is False
    assert trainer.ref_policy.training is False
    assert all(not p.requires_grad for p in trainer.ref_policy.parameters())

    ev32 = trainer.evaluate_fast_slice(repeats=4)
    assert ev32["num_episodes"] == 32

    history = trainer.train(num_updates=2)
    assert len(history) == 2
    assert history[0]["kl_to_stage2b"] > 0.0
    assert history[0]["eval_bot_difficulty"] == 0
    assert history[0]["curriculum_promoted"] == 1.0
    assert history[0]["bot_difficulty"] == 1
    assert history[1]["eval_bot_difficulty"] == 1
    assert history[1]["curriculum_promoted"] == 1.0
    assert history[1]["bot_difficulty"] == 2
    assert all(e.cfg.bot_difficulty == 2 for e in trainer.vec_env.envs)
    all_reset_diffs = [d for s in servers for d in s.reset_bot_difficulties]
    assert 0 in all_reset_diffs and 1 in all_reset_diffs

    # Verify save/resume persists bot_difficulty and curriculum_qualify_streak.
    trainer._curriculum_qualify_streak = 2
    ckpt_saved = trainer.save_checkpoint("latest")
    trainer._set_bot_difficulty(0)
    trainer._curriculum_qualify_streak = 0
    trainer.load_checkpoint(ckpt_saved)
    assert trainer.current_bot_difficulty == 2
    assert trainer._curriculum_qualify_streak == 2
    assert all(e.cfg.bot_difficulty == 2 for e in trainer.vec_env.envs)
    vec_env.close()


def test_e2e_mock_fleet_dagger_to_ppo_pipeline(tmp_path) -> None:
    servers = [_VisCombatFakeServer(steps_per_round=2) for _ in range(2)]
    envs = [
        LiveCS2Env(
            LiveCS2EnvConfig(
                step_hz=16.0,
                pace_realtime=False,
                use_combat_scenarios=True,
                bot_difficulty=0,
                max_episode_steps=8,
            ),
            server_client=srv,  # type: ignore[arg-type]
            client_bridge=MockClientBridge(height=252, width=448),
        )
        for srv in servers
    ]
    vec_env = VectorizedLiveCS2Env(envs, step_hz=16.0, pace_realtime=False)

    init_pol = VisualActionPolicy(
        VisualActionPolicyConfig(
            backbone="dinov2_s",
            pretrained=False,
            d_model=64,
            n_layers=1,
            n_heads=4,
            use_aux_heads=True,
            use_spatial_aim_readout=True,
            use_prev_action_norm=True,
            prev_action_scale=0.5,
            prev_action_dropout=0.35,
            freeze_backbone=True,
        )
    )
    init_ckpt = tmp_path / "init_stage2.pt"
    torch.save(
        {"model": init_pol.state_dict(), "config": _materialize_policy_config(init_pol)},
        init_ckpt,
    )

    dagger_dir = tmp_path / "phase_a_dagger"
    dagger_trainer = LiveDAggerTrainer(
        vec_env,
        LiveDAggerConfig(
            policy_checkpoint=str(init_ckpt),
            output_dir=str(dagger_dir),
            total_updates=2,
            rollout_steps=8,
            context_len=4,
            chunk_len=4,
            dagger_epochs=1,
            minibatch_chunks=2,
            freeze_backbone=True,
            cache_backbone_tokens=True,
            compile_backbone=False,
            eval_every_updates=1,
            eval_repeats=1,
            save_every_updates=1,
            precision="fp32",
        ),
        device="cpu",
    )
    dagger_hist = dagger_trainer.train(num_updates=2)
    assert len(dagger_hist) == 2
    assert (dagger_dir / "best.pt").exists()

    ppo_dir = tmp_path / "phase_b_ppo"
    critic = SetIQLCritic(SetIQLCriticConfig(hidden_dim=64, num_heads=4, num_set_layers=1))
    ppo_trainer = OnlinePPOTrainer(
        vec_env,
        OnlinePPOConfig(
            policy_checkpoint=str(dagger_dir / "best.pt"),
            kl_anchor_checkpoint=str(dagger_dir / "best.pt"),
            output_dir=str(ppo_dir),
            total_updates=2,
            rollout_steps=8,
            context_len=4,
            chunk_len=4,
            ppo_epochs=1,
            minibatch_chunks=2,
            critic_warmup_updates=1,
            aux_coef=0.25,
            kl_coef=0.05,
            freeze_backbone=True,
            cache_backbone_tokens=True,
            compile_backbone=False,
            eval_every_updates=1,
            eval_repeats=1,
            save_every_updates=1,
            curriculum_enabled=True,
            curriculum_difficulties=(0, 1, 2),
            precision="fp32",
        ),
        critic=critic,
        device="cpu",
    )
    assert ppo_trainer.cache_mode == "backbone_tokens"
    ppo_hist = ppo_trainer.train(num_updates=2)
    assert len(ppo_hist) == 2
    assert ppo_hist[0]["critic_warmup"] == 1.0
    assert ppo_hist[1]["critic_warmup"] == 0.0
    assert ppo_hist[1]["aux_loss"] > 0.0
    assert ppo_hist[1]["kl_to_stage2b"] >= 0.0
    assert np.isfinite(ppo_hist[1]["aux_hm_peak"])
    assert (ppo_dir / "latest.pt").exists()

    reloaded, _ = load_stage2_actor(ppo_dir / "latest.pt", device="cpu")
    raw_payload = torch.load(ppo_dir / "latest.pt", map_location="cpu", weights_only=False)
    missing, unexpected = reloaded.load_state_dict(raw_payload["model"], strict=False)
    assert missing == []
    assert unexpected == []
    vec_env.close()


def test_diagnose_policy_vision_script_synthetic_and_real(tmp_path) -> None:
    spec = importlib.util.spec_from_file_location(
        "diagnose_policy_vision", Path("scripts/diagnose_policy_vision.py")
    )
    assert spec is not None and spec.loader is not None
    diag_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(diag_mod)
    diagnose_checkpoint = diag_mod.diagnose_checkpoint

    pol = VisualActionPolicy(
        VisualActionPolicyConfig(
            backbone="dinov2_s",
            pretrained=False,
            d_model=64,
            n_layers=1,
            n_heads=4,
            use_aux_heads=True,
            use_spatial_aim_readout=True,
            use_prev_action_norm=True,
            prev_action_scale=0.5,
        )
    )
    syn_ckpt = tmp_path / "syn_policy.pt"
    torch.save(
        {"model": pol.state_dict(), "config": _materialize_policy_config(pol)},
        syn_ckpt,
    )
    rep = diagnose_checkpoint(syn_ckpt, device="cpu", seq_len=2)
    assert rep["missing_keys"] == []
    assert rep["unexpected_keys"] == []
    assert math.isfinite(rep["sensitivity"]["prev_vs_vis_kl_ratio"])
    assert 0.0 <= rep["zero_prev_action"]["p_yaw_zero_mean"] <= 1.0
    assert rep["aux_heatmap"] is not None
    assert 0.0 <= rep["aux_heatmap"]["hm_peak_max"] <= 1.0

    for real_ckpt in (
        Path("runs/stage2b_awr/best.pt"),
        Path("runs/online_ppo_combat_v8/update_0090.pt"),
    ):
        if real_ckpt.exists():
            real_rep = diagnose_checkpoint(real_ckpt, device="cpu", seq_len=2)
            assert real_rep["unexpected_keys"] == []
            assert real_rep["missing_keys"] == [
                "spatial_aim_proj.weight",
                "spatial_aim_proj.bias",
            ]
            assert real_rep["sensitivity"]["prev_vs_vis_kl_ratio"] > 2.0






# --- Regression tests for the Phase B PPO review findings ---------------------------------------


def _tiny_policy(n_layers: int = 4) -> VisualActionPolicy:
    torch.manual_seed(0)
    return VisualActionPolicy(
        VisualActionPolicyConfig(
            backbone="dinov2_s",
            pretrained=False,
            d_model=64,
            n_layers=n_layers,
            n_heads=4,
            use_aux_heads=False,
            freeze_backbone=True,
        )
    ).eval()


def _parity_trainer(tmp_path, *, steps_per_round: int, max_episode_steps: int, **cfg_kw: Any):
    env = LiveCS2Env(
        LiveCS2EnvConfig(step_hz=16.0, pace_realtime=False, max_episode_steps=max_episode_steps),
        server_client=_FakeServerBridge(steps_per_round=steps_per_round),  # type: ignore[arg-type]
        client_bridge=MockClientBridge(height=252, width=448),
    )
    critic = SetIQLCritic(SetIQLCriticConfig(hidden_dim=64, num_heads=4, num_set_layers=1))
    cfg_args: dict[str, Any] = {
        "output_dir": str(tmp_path / "parity"),
        "rollout_steps": 12,
        "context_len": 8,
        "chunk_len": 4,
        "ppo_epochs": 1,
        "minibatch_chunks": 2,
        "kl_coef": 0.0,
        "ent_coef": 0.0,
        "actor_lr": 0.0,
        "compile_backbone": False,
        "eval_every_updates": 0,
        "precision": "fp32",
    }
    cfg_args.update(cfg_kw)
    cfg = OnlinePPOConfig(**cfg_args)
    return OnlinePPOTrainer(env, cfg, policy=_tiny_policy(), critic=critic, device="cpu")


def test_forward_windows_matches_hard_sliced_streaming_window() -> None:
    policy = _tiny_policy(n_layers=4)
    window, n_ctx, n_tgt = 8, 7, 6
    seq_len = n_ctx + n_tgt
    torch.manual_seed(1)
    feats = torch.randn(2, seq_len, 64)
    prev = {
        "valid": torch.ones(2, seq_len, dtype=torch.bool),
        "pitch_bin": torch.randint(0, 8, (2, seq_len)),
        "yaw_bin": torch.randint(0, 8, (2, seq_len)),
        "buttons": torch.randint(0, 2, (2, seq_len, 12)).float(),
        "weapon_class": torch.zeros(2, seq_len, dtype=torch.long),
    }
    valid = torch.ones(2, seq_len, dtype=torch.bool)
    valid[1, :5] = False  # row 1: episode started 2 frames before the first target
    prev["valid"][1, :5] = False

    with torch.no_grad():
        win_out = policy.forward_windows(
            feats, prev, visual_kind="frame_features", window=window, valid_frames=valid
        )
        assert win_out["yaw_logits"].shape[:2] == (2, n_tgt)
        for row in range(2):
            first_valid = int(valid[row].float().argmax())
            for j in range(n_tgt):
                # What the streaming actor does: keep the last `window` frames, left-aligned.
                lo = max(first_valid, j + n_ctx - window + 1)
                hi = j + n_ctx + 1
                ref = policy.forward_from_frame_features(
                    feats[row : row + 1, lo:hi],
                    prev_action={k: v[row : row + 1, lo:hi] for k, v in prev.items()},
                )
                for key in ("pitch_logits", "yaw_logits", "button_logits", "weapon_logits"):
                    assert torch.allclose(win_out[key][row, j], ref[key][0, -1], atol=1e-5), (
                        row,
                        j,
                        key,
                    )

        # The single banded-mask pass this replaces is NOT equivalent once history > window.
        banded = policy.forward_from_frame_features(feats, prev, attn_window=window)
        gap = (banded["yaw_logits"][0, n_ctx + 2 :] - win_out["yaw_logits"][0, 2:]).abs().max()
        assert float(gap) > 1e-3


def test_ppo_update_reproduces_rollout_logprobs_across_rollout_boundary(tmp_path) -> None:
    # One long episode spanning several 12-step rollouts with an 8-frame context.
    trainer = _parity_trainer(tmp_path, steps_per_round=200, max_episode_steps=200)
    trainer.collect_rollout()
    assert trainer.buffers[0].prefix_len == 0
    trainer.ppo_update()

    trainer.collect_rollout()
    buf = trainer.buffers[0]
    assert buf.prefix_len == 7
    assert not buf.episode_start[: buf.size].any()
    chunks = buf.build_context_chunks(4, 8)
    assert chunks[0] == (-7, 0, 4)  # first chunk's context is the carried prefix
    assert chunks[1] == (-3, 4, 8)
    assert chunks[2] == (1, 8, 12)

    stats = trainer.ppo_update()
    assert stats["approx_kl"] == pytest.approx(0.0, abs=1e-6)
    # Recomputed log-probs equal the ones sampled during the rollout (float16 cache precision).
    assert stats["old_lp_drift"] < 2e-2

    # Without the carried prefix the first steps are evaluated with truncated context.
    trainer.collect_rollout()
    for b in trainer.buffers:
        b._prefix = {}
        b.prefix_len = 0
    stats_no_prefix = trainer.ppo_update()
    assert stats_no_prefix["old_lp_drift"] > 5.0 * max(stats["old_lp_drift"], 1e-4)


def test_rollout_buffer_prefix_stops_at_episode_boundaries(tmp_path) -> None:
    # 5-step rounds: the carried prefix must never reach back into a finished episode.
    trainer = _parity_trainer(tmp_path, steps_per_round=4, max_episode_steps=200)
    trainer.collect_rollout()
    buf = trainer.buffers[0]
    n = buf.size
    starts = np.flatnonzero(buf.episode_start[:n])
    ended = bool(buf.done[n - 1])
    expected = 0 if ended else min(7, n - int(starts[-1]))
    buf.reset(carry_context=7)
    assert buf.prefix_len == expected
    assert buf.size == 0
    for ctx_s, tgt_s, _e in trainer.buffers[0].build_context_chunks(4, 8):
        assert ctx_s >= -buf.prefix_len and ctx_s <= tgt_s


def test_bootstrap_uses_next_step_actor_hidden(tmp_path) -> None:
    trainer = _parity_trainer(
        tmp_path, steps_per_round=200, max_episode_steps=5, use_history_critic=True
    )
    env = trainer.vec_env.envs[0]
    obs0, _ = env.reset()
    trainer._reset_stream_context(0)
    actions, _, _, hidden_t = trainer._act_batched([0], [obs0])
    obs1, *_ = env.step(actions[0])

    window_before = [f.clone() for f in trainer._feat_windows[0]]
    peek = trainer._peek_next_hidden(0, obs1, actions[0])
    assert len(trainer._feat_windows[0]) == len(window_before)  # stream state untouched
    assert trainer._last_actions[0] is None

    trainer._last_actions[0] = actions[0]
    _, _, _, hidden_next = trainer._act_batched([0], [obs1])
    np.testing.assert_allclose(
        peek.astype(np.float32), hidden_next[0].astype(np.float32), atol=1e-3
    )
    assert np.abs(peek.astype(np.float32) - hidden_t[0].astype(np.float32)).max() > 1e-3

    # Time-limit truncation and end-of-rollout bootstraps both go through `_bootstrap_value`.
    calls: list[int] = []

    def _spy(worker_idx: int, next_obs: Any, action: Any) -> float:
        calls.append(worker_idx)
        return 7.0

    trainer._bootstrap_value = _spy  # type: ignore[method-assign]
    trainer._initialized = False
    trainer.collect_rollout()
    buf = trainer.buffers[0]
    trunc_idx = np.flatnonzero(buf.truncated[: buf.size] & ~buf.terminated[: buf.size])
    assert trunc_idx.size >= 2
    assert np.all(buf.trunc_bootstrap_val[trunc_idx] == 7.0)
    assert len(calls) == trunc_idx.size + (0 if buf.done[buf.size - 1] else 1)


def test_critic_update_is_not_capped_by_value_clipping(tmp_path) -> None:
    assert not hasattr(OnlinePPOConfig(), "vf_clip_eps")
    trainer = _parity_trainer(
        tmp_path,
        steps_per_round=200,
        max_episode_steps=200,
        critic_warmup_updates=1,
        ppo_epochs=40,
        critic_lr=3.0e-3,
    )
    trainer.collect_rollout()
    buf = trainer.buffers[0]
    old_values = buf.value[: buf.size].copy()
    buf.returns[: buf.size] = old_values + 5.0
    stats = trainer.ppo_update()
    assert stats["critic_warmup"] == 1.0
    trainer._populate_buffer_values()
    moved = float(np.mean(buf.value[: buf.size] - old_values))
    assert moved > 1.0  # PPO value clipping at 0.2 would have pinned this near 0.2


@pytest.mark.parametrize("kl_mode", ["forward", "vpt"])
def test_kl_anchor_covers_masked_heads_under_combat_action_mask(kl_mode: str) -> None:
    torch.manual_seed(0)
    ref = {
        "pitch_logits": torch.randn(3, 9),
        "yaw_logits": torch.randn(3, 9),
        "button_logits": torch.randn(3, 12),
        "weapon_logits": torch.randn(3, 6),
    }
    actions = {
        "pitch_bin": torch.zeros(3, dtype=torch.long),
        "yaw_bin": torch.zeros(3, dtype=torch.long),
        "buttons": torch.zeros(3, 12),
        "weapon_class": torch.zeros(3, dtype=torch.long),
    }
    from cs2rl.live.ppo import _COMBAT_MASKED_BTN_INDICES

    for drift_key, drift_idx in (("weapon_logits", 2), ("button_logits", _COMBAT_MASKED_BTN_INDICES[0])):
        out = {k: v.clone() for k, v in ref.items()}
        out[drift_key][:, drift_idx] += 3.0
        group_lp, _, kl = evaluate_factorized_action_groups(
            out, actions, ref_outputs=ref, combat_action_mask=True, kl_mode=kl_mode
        )
        assert float(kl.min()) > 1e-3, drift_key  # drift in a masked head is penalized
        assert torch.all(group_lp[..., 5] == 0.0)  # weapon stays out of the PG ratio

    _, _, kl_same = evaluate_factorized_action_groups(
        ref, actions, ref_outputs=ref, combat_action_mask=True, kl_mode=kl_mode
    )
    assert float(kl_same.abs().max()) < 1e-6


def test_eval_decoder_thresholds_and_combat_mask() -> None:
    from cs2rl.live.ppo import _COMBAT_MASKED_BTN_INDICES, _FIRE_BTN_INDEX
    from cs2rl.models.action_space import BUTTON_NAMES

    def _logit(prob: float) -> float:
        return math.log(prob / (1.0 - prob))

    btn = torch.full((1, 12), _logit(0.40))
    btn[0, BUTTON_NAMES.index("forward")] = _logit(0.60)
    for idx in _COMBAT_MASKED_BTN_INDICES:
        btn[0, idx] = _logit(0.99)
    pitch = torch.zeros(1, 9)
    pitch[0, 3] = 1.0
    yaw = torch.zeros(1, 9)
    yaw[0, 6] = 1.0
    weapon = torch.zeros(1, 6)
    weapon[0, 4] = 5.0
    outputs = {
        "pitch_logits": pitch,
        "yaw_logits": yaw,
        "button_logits": btn,
        "weapon_logits": weapon,
    }
    acts = [decode_eval_action(outputs) for _ in range(5)]
    for act in acts:
        assert int(act["pitch_bin"]) == 3 and int(act["yaw_bin"]) == 6  # greedy aim
        assert float(act["buttons"][0, _FIRE_BTN_INDEX]) == 1.0  # 0.40 >= fire threshold 0.35
        assert float(act["buttons"][0, BUTTON_NAMES.index("forward")]) == 1.0
        assert float(act["buttons"][0, BUTTON_NAMES.index("back")]) == 0.0  # 0.40 < 0.50
        assert all(float(act["buttons"][0, i]) == 0.0 for i in _COMBAT_MASKED_BTN_INDICES)
        assert int(act["weapon_class"]) == 0
    # PPO and DAgger evals share this decoder, so their config defaults must agree with it.
    assert OnlinePPOConfig().eval_fire_threshold == 0.35
    assert OnlinePPOConfig().eval_aim_deterministic is True
    assert not hasattr(LiveDAggerConfig(), "eval_deterministic")


class _EgoDiesFakeServer(_FakeServerBridge):
    """Ego dies on its third step while the round keeps running (teammates still alive)."""

    def get_state(self, *, drain: bool = True) -> LiveServerSnapshot:
        self.tick += 4
        ego_alive = self.step_in_round < 3
        self.step_in_round += 1
        return _make_sample_snapshot(
            tick=self.tick, round_idx=self.round_idx, round_phase="live", ego_alive=ego_alive
        )


def test_win_rate_counts_ego_death_before_round_end_as_loss(tmp_path) -> None:
    assert episode_win_score(None, 1) == 0.0
    assert episode_win_score(None, 0) is None  # timeout: undecided
    assert episode_win_score(True, 1) == 1.0
    assert episode_win_score(False, 0) == 0.0

    envs = [
        LiveCS2Env(
            LiveCS2EnvConfig(
                step_hz=16.0, pace_realtime=False, use_combat_scenarios=True, max_episode_steps=16
            ),
            server_client=_EgoDiesFakeServer(),  # type: ignore[arg-type]
            client_bridge=MockClientBridge(height=252, width=448),
        )
        for _ in range(2)
    ]
    vec_env = VectorizedLiveCS2Env(envs, step_hz=16.0, pace_realtime=False)
    critic = SetIQLCritic(SetIQLCriticConfig(hidden_dim=64, num_heads=4, num_set_layers=1))
    cfg = OnlinePPOConfig(
        output_dir=str(tmp_path / "winrate"),
        rollout_steps=16,
        context_len=4,
        chunk_len=4,
        compile_backbone=False,
        eval_every_updates=0,
        precision="fp32",
    )
    trainer = OnlinePPOTrainer(vec_env, cfg, policy=_tiny_policy(1), critic=critic, device="cpu")
    scs = [sc for sc in resolve_scenarios(FAST_EVAL_SCENARIO_NAMES) if sc.kind != "duel"][:2]
    assert len(scs) == 2
    ev = trainer.evaluate_fast_slice(scenarios=scs, repeats=1, host_timescale=1.0)
    assert ev["num_episodes"] == 2
    assert all(ep["won"] is None and ep["win_score"] == 0.0 for ep in ev["episodes"])
    assert ev["win_rate"] == 0.0  # was NaN: these losses were dropped from the denominator
    assert ev["team_damage_per_ep"] == 0.0 and ev["teamkills_per_ep"] == 0.0
    assert "fire_p_teammate_only" in ev and ev["teammate_only_frames"] >= 0
    for key in ("fire_p_vis", "fire_p_novis", "hm_loc_err_patches", "damage_se"):
        assert key in ev
    for key in ("turn_toward_enemy_frac", "ang_red_vis", "ttfs_steps_median", "vis_episodes_no_shot"):
        assert key in ev
    assert isinstance(ev["ttfs_steps"], list) and isinstance(ev["vis_abs_dy"], list)
    assert len(ev["vis_abs_dy"]) + len(ev["novis_abs_dy"]) > 0
    assert ev["damage_se"] == 0.0  # both episodes deal no damage
    assert math.isnan(ev["duel_1v1_win_rate"])

    roll = trainer.collect_rollout()
    assert roll["round_win_rate"] == 0.0
    vec_env.close()


def test_live_env_refuses_to_run_without_a_connected_client() -> None:
    class _BotsOnlyServer(_FakeServerBridge):
        def get_state(self, *, drain: bool = True) -> LiveServerSnapshot:
            snap = super().get_state(drain=drain)
            bots = tuple(p for p in snap.players if p.is_bot)
            return LiveServerSnapshot(**{**snap.__dict__, "players": bots})

    env = LiveCS2Env(
        LiveCS2EnvConfig(
            step_hz=16.0, pace_realtime=False, max_episode_steps=8, reset_timeout_sec=0.2
        ),
        server_client=_BotsOnlyServer(),  # type: ignore[arg-type]
        client_bridge=MockClientBridge(height=252, width=448),
    )
    with pytest.raises(RuntimeError, match="No connected CS2 client"):
        env.reset()


def test_live_env_rejoins_dropped_client_and_ends_episode_on_mid_episode_drop(monkeypatch) -> None:
    import cs2rl.live.live_env as live_env_mod

    class _DroppableServer(_FakeServerBridge):
        human_connected = True

        def get_state(self, *, drain: bool = True) -> LiveServerSnapshot:
            snap = super().get_state(drain=drain)
            if self.human_connected:
                return snap
            bots = tuple(p for p in snap.players if p.is_bot)
            return LiveServerSnapshot(**{**snap.__dict__, "players": bots})

    server = _DroppableServer(steps_per_round=50)
    sent: list[tuple[int, str]] = []

    def _fake_vcon(port: int, command: str, **_kw: Any) -> None:
        sent.append((port, command))
        if command.startswith("jointeam"):
            server.human_connected = True

    monkeypatch.setattr(live_env_mod, "send_client_console_command", _fake_vcon)
    monkeypatch.setattr(live_env_mod.time, "sleep", lambda _s: None)

    env = LiveCS2Env(
        LiveCS2EnvConfig(
            step_hz=16.0,
            pace_realtime=False,
            max_episode_steps=32,
            ego_team="CT",
            game_server_port=27015,
            client_vcon_port=29000,
        ),
        server_client=server,  # type: ignore[arg-type]
        client_bridge=MockClientBridge(height=252, width=448),
    )
    env.reset()
    assert sent == [] and env.client_rejoins == 0

    action = {
        "pitch_bin": 0,
        "yaw_bin": 0,
        "buttons": np.zeros((12,), dtype=np.float32),
        "weapon_class": 0,
    }
    _, _, terminated, truncated, info = env.step(action)
    assert not (terminated or truncated) and info["client_dropped"] is False

    # The server drops the client mid-episode: the episode is cut (truncated, never a terminal
    # state or a death), so trainers can discard it.
    server.human_connected = False
    _, _, terminated, truncated, info = env.step(action)
    assert truncated and not terminated and info["client_dropped"] is True
    assert info["episode_deaths"] == 0
    assert episode_win_score(info["ego_won_round"], info["episode_deaths"]) is None

    # The next reset reconnects through the client's vcon port and carries on.
    env.reset()
    assert sent == [(29000, "connect 127.0.0.1:27015"), (29000, "jointeam 3")]
    assert env.client_rejoins == 1
    _, _, terminated, _, info = env.step(action)
    assert not terminated and info["client_dropped"] is False


def test_ppo_discards_episodes_cut_by_client_drop(tmp_path) -> None:
    trainer = _parity_trainer(tmp_path, steps_per_round=200, max_episode_steps=200)
    env = trainer.vec_env.envs[0]
    real_observe = env.observe_after_action
    calls = {"n": 0}

    def _observe_with_drop(*args: Any, **kwargs: Any):
        obs, rew, terminated, truncated, info = real_observe(*args, **kwargs)
        calls["n"] += 1
        if calls["n"] == 5:  # simulate the env reporting a dropped client on the 5th step
            terminated, truncated = False, True
            info = {**info, "client_dropped": True}
        return obs, rew, terminated, truncated, info

    env.observe_after_action = _observe_with_drop  # type: ignore[method-assign]
    env.client_rejoins = 3
    stats = trainer.collect_rollout()
    buf = trainer.buffers[0]
    assert stats["client_drops"] == 1.0
    assert stats["client_rejoins_w0"] == 3.0
    assert stats["episodes_completed"] == 0.0  # the cut episode is not an outcome
    assert math.isnan(stats["round_win_rate"])
    assert bool(buf.truncated[4]) and not bool(buf.terminated[4])
    # Bootstrapped from the last real state, V(s_t), rather than the post-drop frame.
    assert buf.trunc_bootstrap_val[4] == pytest.approx(float(buf.value[4]), abs=1e-4)


def test_friendly_fire_reward_terms_and_env_counters() -> None:
    cfg = RewardConfig()
    teammate_hurt = {
        "event": "player_hurt",
        "player_slot": 1,
        "attacker_slot": 0,
        "victim_team": 3,
        "attacker_team": 3,
        "dmg_health": 30,
    }
    teamkill = {
        "event": "player_death",
        "player_slot": 1,
        "attacker_slot": 0,
        "assister_slot": -1,
        "victim_team": 3,
        "attacker_team": 3,
    }
    # Default weights are zero: the Stage 1-matched reward is unchanged apart from team_death.
    total0, bd0 = compute_live_step_reward(
        [teammate_hurt, teamkill], ego_slot=0, ego_is_ct=True, rewards_cfg=cfg
    )
    assert bd0["ego_team_damage"] == 0.0 and bd0["ego_teamkill"] == 0.0
    assert bd0["ego_damage"] == 0.0 and bd0["ego_kill"] == 0.0

    total, bd = compute_live_step_reward(
        [teammate_hurt, teamkill],
        ego_slot=0,
        ego_is_ct=True,
        rewards_cfg=cfg,
        ego_team_damage=-cfg.ego_damage,
        ego_teamkill=-cfg.ego_kill,
    )
    assert bd["ego_team_damage"] == pytest.approx(-cfg.ego_damage * 30.0)
    assert bd["ego_teamkill"] == pytest.approx(-cfg.ego_kill)
    assert total == pytest.approx(total0 - cfg.ego_damage * 30.0 - cfg.ego_kill)

    # A teammate (bot) hurting another teammate, and self-damage, are not the ego's friendly fire.
    other = {**teammate_hurt, "attacker_slot": 2}
    self_hurt = {**teammate_hurt, "player_slot": 0}
    _, bd_other = compute_live_step_reward(
        [other, self_hurt], ego_slot=0, ego_is_ct=True, rewards_cfg=cfg, ego_team_damage=-1.0
    )
    assert bd_other["ego_team_damage"] == 0.0

    # Env: friendly fire is penalized like enemy damage is rewarded (shaping included), and it
    # no longer inflates episode damage/kills or earns the kill bonus.
    class _FriendlyFireServer(_FakeServerBridge):
        def get_state(self, *, drain: bool = True) -> LiveServerSnapshot:
            snap = super().get_state(drain=drain)
            events = [teammate_hurt, teamkill] if self.step_in_round == 3 else []
            return LiveServerSnapshot(**{**snap.__dict__, "events": tuple(events)})

    env = LiveCS2Env(
        LiveCS2EnvConfig(
            step_hz=16.0,
            pace_realtime=False,
            max_episode_steps=32,
            combat_damage_scale=4.0,
            combat_kill_bonus=1.5,
        ),
        server_client=_FriendlyFireServer(steps_per_round=50),  # type: ignore[arg-type]
        client_bridge=MockClientBridge(height=252, width=448),
    )
    env.reset()
    action = {
        "pitch_bin": 0,
        "yaw_bin": 0,
        "buttons": np.zeros((12,), dtype=np.float32),
        "weapon_class": 0,
    }
    rewards: list[float] = []
    info: dict[str, Any] = {}
    for _ in range(3):
        _, rew, _, _, info = env.step(action)
        rewards.append(float(rew))
    assert info["episode_team_damage"] == 30.0 and info["episode_teamkills"] == 1
    assert info["episode_damage"] == 0.0 and info["episode_kills"] == 0
    expected = (
        -(4.0 * cfg.ego_damage * 30.0)
        - (cfg.ego_kill + 1.5)
        + cfg.team_damage_taken * 30.0
        + cfg.team_death
    )
    assert min(rewards) == pytest.approx(expected, abs=1e-6)
    assert "teammate_in_view" in info and "enemy_in_view" in info


def test_project_teammates_in_view() -> None:
    from dataclasses import replace as dc_replace

    snap = _make_sample_snapshot()
    ego = snap.players[0]  # yaw 90: looking along +y
    ahead = dc_replace(snap.players[1], pos_x=ego.pos_x, pos_y=ego.pos_y + 300.0, pos_z=ego.pos_z)
    behind = dc_replace(snap.players[2], pos_x=ego.pos_x, pos_y=ego.pos_y - 300.0, pos_z=ego.pos_z)
    level_ego = dc_replace(ego, pitch=0.0)
    players = (level_ego, ahead, behind) + tuple(snap.players[5:])
    snap2 = LiveServerSnapshot(**{**snap.__dict__, "players": players})
    mates = project_visible_enemies(
        snap2, ego_player=level_ego, require_spotted=False, teammates=True
    )
    assert mates.visible_enemy_count == 1 and mates.crosshair_on_enemy
    enemies = project_visible_enemies(snap2, ego_player=level_ego, require_spotted=False)
    assert all(
        p.team_num != level_ego.team_num for p in players if p.slot == enemies.target_slot
    )


def test_non_winning_truncation_penalty_and_zeroed_team_rewards() -> None:
    # YAML-style mapping overrides become a RewardConfig.
    cfg = LiveCS2EnvConfig(
        step_hz=16.0,
        pace_realtime=False,
        max_episode_steps=3,
        stall_timeout_penalty=-1.6,
        ego_team_damage=-0.005,
        rewards={  # type: ignore[arg-type]
            "team_damage": 0.0,
            "team_damage_taken": 0.0,
            "team_kill": 0.0,
            "team_death": 0.0,
        },
    )
    assert isinstance(cfg.rewards, RewardConfig) and cfg.rewards.team_kill == 0.0
    assert cfg.rewards.ego_damage == RewardConfig().ego_damage

    def _hurt(victim: int, attacker: int, v_team: int, a_team: int, dmg: int) -> dict[str, Any]:
        return {
            "event": "player_hurt",
            "player_slot": victim,
            "attacker_slot": attacker,
            "victim_team": v_team,
            "attacker_team": a_team,
            "dmg_health": dmg,
        }

    def _death(victim: int, attacker: int, v_team: int, a_team: int) -> dict[str, Any]:
        return {
            "event": "player_death",
            "player_slot": victim,
            "attacker_slot": attacker,
            "assister_slot": -1,
            "victim_team": v_team,
            "attacker_team": a_team,
        }

    # Bot-vs-bot events on both teams contribute nothing; ego friendly fire still costs.
    bot_fight = [_hurt(6, 2, 2, 3, 40), _death(6, 2, 2, 3), _hurt(3, 7, 3, 2, 55), _death(3, 7, 3, 2)]
    total, _ = compute_live_step_reward(
        bot_fight, ego_slot=0, ego_is_ct=True, rewards_cfg=cfg.rewards
    )
    assert total == 0.0
    total_default, _ = compute_live_step_reward(bot_fight, ego_slot=0, ego_is_ct=True)
    assert total_default != 0.0
    total_ff, _ = compute_live_step_reward(
        [_hurt(1, 0, 3, 3, 20)],
        ego_slot=0,
        ego_is_ct=True,
        rewards_cfg=cfg.rewards,
        ego_team_damage=cfg.ego_team_damage,
    )
    assert total_ff == pytest.approx(-0.1)

    # Hitting the step limit without winning pays the penalty even after dealing damage
    # (the old rule only fired on zero-damage stalls).
    env = LiveCS2Env(
        cfg,
        server_client=_FakeServerBridge(steps_per_round=50),  # type: ignore[arg-type]
        client_bridge=MockClientBridge(height=252, width=448),
    )
    env.reset()
    action = {
        "pitch_bin": 0,
        "yaw_bin": 0,
        "buttons": np.zeros((12,), dtype=np.float32),
        "weapon_class": 0,
    }
    rewards: list[float] = []
    terminated = truncated = False
    info: dict[str, Any] = {}
    for _ in range(3):
        _, rew, terminated, truncated, info = env.step(action)
        rewards.append(float(rew))
    assert truncated and not terminated
    assert info["episode_damage"] == 40.0  # the fake server lands one 40-damage hit
    assert rewards[-1] == pytest.approx(-1.6, abs=1e-6)

    # Eval (shaping off) is unaffected.
    env.shaping_enabled = False
    env.reset()
    rew = 0.0
    for _ in range(3):
        _, rew, _, truncated, _ = env.step(action)
    assert truncated and float(rew) == pytest.approx(0.0, abs=1e-6)


def test_qk_rmsnorm_cast_matches_module_and_bf16_dtype() -> None:
    policy = _tiny_policy(n_layers=2)
    block = policy.temporal_blocks[0]
    with torch.no_grad():
        block.q_norm.weight.uniform_(0.5, 1.5)
        block.k_norm.weight.uniform_(0.5, 1.5)
    torch.manual_seed(3)
    q = torch.randn(2, 5, 4, block.head_dim)
    ref = block.q_norm(q)
    got = torch.nn.functional.rms_norm(
        q, (block.head_dim,), block.q_norm.weight.to(dtype=q.dtype), block.q_norm.eps
    )
    assert torch.allclose(got, ref, atol=1e-6)
    # State-dict keys are unchanged, so existing checkpoints still load.
    assert {"q_norm.weight", "k_norm.weight"} <= set(block.state_dict().keys())

    # The block forward equals the module-based computation in fp32 and stays close under bf16.
    feats = torch.randn(1, 6, 64)
    with torch.no_grad():
        out32 = policy.forward_from_frame_features(feats)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            out16 = policy.forward_from_frame_features(feats)
    assert torch.isfinite(out16["yaw_logits"]).all()
    assert (out16["yaw_logits"] - out32["yaw_logits"]).abs().max() < 0.15


def test_combat_mask_blocks_reload_and_jump_but_kl_still_covers_them() -> None:
    from cs2rl.live.ppo import _COMBAT_MASKED_BTN_INDICES
    from cs2rl.models.action_space import BUTTON_NAMES

    masked = {BUTTON_NAMES[i] for i in _COMBAT_MASKED_BTN_INDICES}
    assert masked == {"reload", "jump", "rightclick", "inspect", "use"}
    outputs = {
        "pitch_logits": torch.zeros(4, 9),
        "yaw_logits": torch.zeros(4, 9),
        "button_logits": torch.full((4, 12), 8.0),  # every button wants to be pressed
        "weapon_logits": torch.zeros(4, 6),
    }
    act, _ = sample_factorized_action(outputs, combat_action_mask=True)
    for name in masked:
        assert float(act["buttons"][:, BUTTON_NAMES.index(name)].max()) == 0.0
    ref = {k: v.clone() for k, v in outputs.items()}
    ref["button_logits"][:, BUTTON_NAMES.index("reload")] = -8.0
    _, _, kl = evaluate_factorized_action_groups(
        outputs, act, ref_outputs=ref, combat_action_mask=True, kl_mode="vpt"
    )
    assert float(kl.min()) > 1.0


def test_hl_gauss_aim_targets_normalization_and_sub_bin_symmetry() -> None:
    from cs2rl.models.action_space import (
        ActionSpace,
        hl_gauss_aim_cross_entropy,
        hl_gauss_aim_targets,
    )

    space = ActionSpace()
    centers = torch.tensor(space.yaw_centers, dtype=torch.float32)
    probs = hl_gauss_aim_targets(
        centers,
        num_bins=space.config.yaw_bins,
        max_deg=space.config.max_yaw_deg,
        mu=space.config.mu_yaw,
        sigma_bins=0.75,
    )
    assert probs.shape == (65, 65)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(65), atol=1e-6)
    assert torch.equal(probs.argmax(dim=-1), torch.arange(65))

    # Halfway in mu-law index space between bins 32 and 33 splits mass symmetrically across 32 & 33.
    u_mid = 0.5 / 32.0
    mid_deg = float(np.expm1(u_mid * np.log1p(space.config.mu_yaw)) / space.config.mu_yaw) * float(
        space.config.max_yaw_deg
    )
    p_mid = hl_gauss_aim_targets(
        torch.tensor([mid_deg]),
        num_bins=65,
        max_deg=space.config.max_yaw_deg,
        mu=space.config.mu_yaw,
        sigma_bins=0.75,
    )[0]
    assert float(p_mid[32]) == pytest.approx(float(p_mid[33]), abs=1e-5)

    logits = torch.zeros((2, 4, 65), requires_grad=True)
    ce = hl_gauss_aim_cross_entropy(
        logits,
        torch.zeros((2, 4)),
        num_bins=65,
        max_deg=space.config.max_yaw_deg,
        mu=space.config.mu_yaw,
        sigma_bins=0.75,
    )
    assert ce.shape == (2, 4)
    ce.mean().backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_stage1_local_soft_argmax_and_zero_init_crosshair_fovea() -> None:
    torch.manual_seed(11)
    base_cfg = VisualActionPolicyConfig(
        backbone="dinov2_s",
        pretrained=False,
        d_model=64,
        n_layers=1,
        n_heads=4,
        use_aux_heads=True,
        use_spatial_aim_readout=True,
        spatial_aim_local_radius=0,
        use_crosshair_fovea=False,
        freeze_backbone=True,
    )
    fovea_cfg = VisualActionPolicyConfig(
        backbone="dinov2_s",
        pretrained=False,
        d_model=64,
        n_layers=1,
        n_heads=4,
        use_aux_heads=True,
        use_spatial_aim_readout=True,
        spatial_aim_local_radius=0,
        use_crosshair_fovea=True,
        freeze_backbone=True,
    )
    p_base = VisualActionPolicy(base_cfg).eval()
    p_fovea = VisualActionPolicy(fovea_cfg).eval()
    p_fovea.load_state_dict(p_base.state_dict(), strict=False)

    tokens = torch.randn(2, 18 * 32, p_base.backbone_dim)
    with torch.no_grad():
        f_base, _ = p_base.encode_from_backbone_tokens(tokens)
        f_fovea, _ = p_fovea.encode_from_backbone_tokens(tokens)
    assert torch.allclose(f_base, f_fovea, atol=1e-6)

    # Both layers in crosshair_fovea_proj must receive gradient at step 0.
    p_fovea.train()
    f_train, _ = p_fovea.encode_from_backbone_tokens(tokens)
    f_train.pow(2).mean().backward()
    assert p_fovea.crosshair_fovea_proj is not None
    conv_grad = p_fovea.crosshair_fovea_proj[0].weight.grad
    lin_grad = p_fovea.crosshair_fovea_proj[3].weight.grad
    assert lin_grad is not None and float(lin_grad.abs().sum()) > 0.0
    # After 1 optimizer step on the zero-init linear, conv layer also gets gradient.
    with torch.no_grad():
        p_fovea.crosshair_fovea_proj[3].weight.add_(0.01 * torch.randn_like(lin_grad))
    p_fovea.zero_grad(set_to_none=True)
    f_train2, _ = p_fovea.encode_from_backbone_tokens(tokens)
    f_train2.pow(2).mean().backward()
    conv_grad = p_fovea.crosshair_fovea_proj[0].weight.grad
    assert conv_grad is not None and float(conv_grad.abs().sum()) > 0.0

    # Local 5x5 soft-argmax locks onto dominant peak instead of averaging two distant peaks.
    local_cfg = VisualActionPolicyConfig(
        backbone="dinov2_s",
        pretrained=False,
        d_model=64,
        n_layers=1,
        n_heads=4,
        use_aux_heads=True,
        use_spatial_aim_readout=True,
        spatial_aim_local_radius=2,
        freeze_backbone=True,
    )
    p_local = VisualActionPolicy(local_cfg).eval()
    # Force spatial_aim_proj to expose dx directly on channel 0.
    with torch.no_grad():
        p_base.spatial_aim_proj.weight.zero_()
        p_base.spatial_aim_proj.bias.zero_()
        p_base.spatial_aim_proj.weight[0, 64] = 1.0
        p_local.load_state_dict(p_base.state_dict(), strict=True)
        for mod in (p_base, p_local):
            for layer in mod.aux_heatmap_head:
                if hasattr(layer, "weight"):
                    layer.weight.zero_()
                if hasattr(layer, "bias") and layer.bias is not None:
                    layer.bias.zero_()
            # Make aux_heatmap_head read channel 0 of spatial_map directly.
            mod.aux_heatmap_head[0].weight[0, 0, 1, 1] = 1.0
            mod.aux_heatmap_head[2].weight[0, 0, 0, 0] = 1.0

    smap = torch.zeros(1, 64, 18, 32)
    smap[0, 0, 9, 28] = 6.0  # Dominant enemy on far right (dx > +0.7)
    smap[0, 0, 9, 3] = 5.6   # Secondary enemy on far left (dx < -0.7)
    with torch.no_grad():
        res_global, _ = p_base._compute_spatial_aim_residual(smap)
        res_local, _ = p_local._compute_spatial_aim_residual(smap)
    assert float(res_global[0, 0]) < 0.35
    assert float(res_local[0, 0]) > 0.70


def test_stage1_teacher_counter_strafe_burst_onset_and_peek_waypoints() -> None:
    from cs2rl.models.action_space import BUTTON_NAMES, ActionSpace

    space = ActionSpace()
    fwd_i = BUTTON_NAMES.index("forward")
    back_i = BUTTON_NAMES.index("back")
    right_i = BUTTON_NAMES.index("right")
    fire_i = BUTTON_NAMES.index("fire")

    cfg = LiveDAggerConfig(
        teacher_max_fire_speed=73.0,
        teacher_counter_strafe_min_dist=300.0,
        teacher_use_peek_waypoints=True,
        teacher_burst_on_steps=3,
        teacher_burst_off_steps=2,
        teacher_recoil_pitch_per_step=0.8,
    )

    # 1. Moving forward at 215 u/s toward a distant centered enemy triggers S counter-strafe & holds fire.
    ego_moving = LivePlayerState(
        slot=0,
        name="ego",
        is_bot=False,
        team_num=3,
        player_alive=True,
        health=100.0,
        pos_x=0.0,
        pos_y=0.0,
        pos_z=0.0,
        vel_x=215.0,
        vel_y=0.0,
        yaw=0.0,
        pitch=0.0,
        fov=90,
    )
    opp_long = LivePlayerState(
        slot=1,
        name="t",
        is_bot=True,
        team_num=2,
        player_alive=True,
        health=100.0,
        pos_x=750.0,
        pos_y=0.0,
        pos_z=0.0,
        spotted=True,
        spotted_by_slots=(0,),
    )
    snap_move = LiveServerSnapshot(
        tick=100, server_time=1.5, map_name="de_dust2", round_idx=1, round_phase="live",
        players=(ego_moving, opp_long),
    )
    vis_long = project_visible_enemies(snap_move, ego_slot=0)
    act_brake = compute_privileged_teacher_action(
        snap_move, vis_long, space, cfg, ego_slot=0, step_idx=4, burst_counter=0
    )
    assert act_brake["buttons"][fire_i] == 0.0
    assert act_brake["buttons"][back_i] == 1.0
    assert act_brake["next_burst_counter"] == 0

    # 2. Once speed drops <= 73 u/s, burst starts at phase=0 even though step_idx=4 (4 % 5 == 4).
    ego_stopped = LivePlayerState(
        **{**ego_moving.__dict__, "vel_x": 40.0}
    )
    snap_stop = LiveServerSnapshot(
        tick=104, server_time=1.56, map_name="de_dust2", round_idx=1, round_phase="live",
        players=(ego_stopped, opp_long),
    )
    act_shot0 = compute_privileged_teacher_action(
        snap_stop, vis_long, space, cfg, ego_slot=0, step_idx=4, burst_counter=0
    )
    assert act_shot0["buttons"][fire_i] == 1.0
    assert act_shot0["next_burst_counter"] == 1
    act_shot1 = compute_privileged_teacher_action(
        snap_stop, vis_long, space, cfg, ego_slot=0, step_idx=5, burst_counter=1
    )
    assert act_shot1["buttons"][fire_i] == 1.0
    assert float(act_shot1["delta_pitch"]) > float(act_shot0["delta_pitch"]) + 0.5

    # 3. Occluded dust2_b_tunnels_duel_ct routes East-South toward (-1559, 2054) instead of West into pillar.
    ego_bsite = LivePlayerState(
        slot=0, name="ego", is_bot=False, team_num=3, player_alive=True, health=100.0,
        pos_x=-1720.0, pos_y=2250.0, pos_z=12.0, yaw=-90.0, pitch=0.0, fov=90,
    )
    opp_btun = LivePlayerState(
        slot=1, name="t", is_bot=True, team_num=2, player_alive=True, health=100.0,
        pos_x=-1896.0, pos_y=1375.0, pos_z=44.0, spotted=False, spotted_by_slots=(),
    )
    snap_btun = LiveServerSnapshot(
        tick=200, server_time=3.0, map_name="de_dust2", round_idx=2, round_phase="live",
        players=(ego_bsite, opp_btun),
    )
    vis_btun = project_visible_enemies(snap_btun, ego_slot=0)
    assert not vis_btun.enemy_los
    act_btun = compute_privileged_teacher_action(
        snap_btun, vis_btun, space, cfg, ego_slot=0, step_idx=0, burst_counter=0
    )
    left_i = BUTTON_NAMES.index("left")
    duck_i = BUTTON_NAMES.index("duck")
    assert act_btun["buttons"][fwd_i] == 1.0
    assert act_btun["buttons"][left_i] == 1.0
    assert act_btun["buttons"][right_i] == 0.0
    assert act_btun["buttons"][fire_i] == 0.0

    # 4. Visually observable pre-aim crouch-brake holds WASD=0, DUCK=1 at 800u / 7.5 deg off,
    #    and teammate line-of-fire guard holds FIRE=0 when a teammate blocks the crosshair.
    cfg_v4 = LiveDAggerConfig(
        teacher_pre_brake_deg=12.0,
        teacher_max_fire_speed=0.0,
        teacher_crouch_fire=True,
        teacher_crouch_max_dist=2000.0,
        teacher_engage_min_dist=900.0,
        teacher_fire_max_deg=2.3,
        teacher_use_peek_waypoints=True,
    )
    ego_off = LivePlayerState(
        **{**ego_moving.__dict__, "yaw": -7.5}
    )
    snap_pre = LiveServerSnapshot(
        tick=300, server_time=4.5, map_name="de_dust2", round_idx=3, round_phase="live",
        players=(ego_off, opp_long),
    )
    vis_pre = project_visible_enemies(snap_pre, ego_slot=0)
    act_pre = compute_privileged_teacher_action(
        snap_pre, vis_pre, space, cfg_v4, ego_slot=0, step_idx=0, burst_counter=0
    )
    assert act_pre["buttons"][duck_i] == 1.0
    assert act_pre["buttons"][fwd_i] == 0.0
    assert act_pre["buttons"][back_i] == 0.0

    teammate_block = LivePlayerState(
        slot=2, name="ct_mate", is_bot=True, team_num=3, player_alive=True, health=100.0,
        pos_x=250.0, pos_y=0.0, pos_z=0.0,
    )
    snap_tm = LiveServerSnapshot(
        tick=310, server_time=4.7, map_name="de_dust2", round_idx=3, round_phase="live",
        players=(ego_moving, teammate_block, opp_long),
    )
    vis_tm = project_visible_enemies(snap_tm, ego_slot=0)
    act_tm = compute_privileged_teacher_action(
        snap_tm, vis_tm, space, cfg_v4, ego_slot=0, step_idx=0, burst_counter=0
    )
    assert act_tm["buttons"][fire_i] == 0.0
    assert act_tm["buttons"][left_i] == 1.0 or act_tm["buttons"][right_i] == 1.0

    # 5. Occluded elevation pre-aim pitches up when occluded oracle is explicitly enabled.
    cfg_v4_oracle = LiveDAggerConfig(
        teacher_pre_brake_deg=12.0,
        teacher_max_fire_speed=0.0,
        teacher_crouch_fire=True,
        teacher_crouch_max_dist=2000.0,
        teacher_engage_min_dist=900.0,
        teacher_fire_max_deg=2.3,
        teacher_use_peek_waypoints=True,
        teacher_allow_occluded_oracle=True,
    )
    ego_lowmid = LivePlayerState(
        slot=0, name="ego", is_bot=False, team_num=2, player_alive=True, health=100.0,
        pos_x=-360.0, pos_y=1320.0, pos_z=-116.0, yaw=60.0, pitch=0.0, fov=90,
    )
    opp_cat = LivePlayerState(
        slot=1, name="ct_cat", is_bot=True, team_num=3, player_alive=True, health=100.0,
        pos_x=-180.0, pos_y=1460.0, pos_z=8.0, spotted=False, spotted_by_slots=(),
    )
    snap_cat = LiveServerSnapshot(
        tick=320, server_time=5.0, map_name="de_dust2", round_idx=4, round_phase="live",
        players=(ego_lowmid, opp_cat),
    )
    vis_cat = project_visible_enemies(snap_cat, ego_slot=0)
    assert not vis_cat.enemy_los
    act_cat = compute_privileged_teacher_action(
        snap_cat, vis_cat, space, cfg_v4_oracle, ego_slot=0, step_idx=0, burst_counter=0
    )
    assert float(act_cat["delta_pitch"]) < -2.0


def test_dagger_teacher_zero_through_wall_leakage() -> None:
    """When enemy_los is False and teacher_allow_occluded_oracle is False, teacher targets must be
    100% invariant to where occluded enemies are positioned (zero through-wall supervision)."""
    space = ActionSpace()
    cfg = LiveDAggerConfig(
        teacher_use_peek_waypoints=True,
        teacher_allow_occluded_oracle=False,
    )
    ego = LivePlayerState(
        slot=0, name="ego", is_bot=False, team_num=3, player_alive=True, health=100.0,
        pos_x=-1450.0, pos_y=2200.0, pos_z=0.0, yaw=-90.0, pitch=0.0, fov=90,
    )
    opp_a = LivePlayerState(
        slot=1, name="t1", is_bot=True, team_num=2, player_alive=True, health=100.0,
        pos_x=-1800.0, pos_y=1600.0, pos_z=0.0, spotted=False, spotted_by_slots=(),
    )
    opp_b = LivePlayerState(
        slot=1, name="t1", is_bot=True, team_num=2, player_alive=True, health=100.0,
        pos_x=1400.0, pos_y=900.0, pos_z=120.0, spotted=False, spotted_by_slots=(),
    )
    snap_a = LiveServerSnapshot(
        tick=100, server_time=2.0, map_name="de_dust2", round_idx=1, round_phase="live",
        players=(ego, opp_a),
    )
    snap_b = LiveServerSnapshot(
        tick=100, server_time=2.0, map_name="de_dust2", round_idx=1, round_phase="live",
        players=(ego, opp_b),
    )
    vis_a = project_visible_enemies(snap_a, ego_slot=0)
    vis_b = project_visible_enemies(snap_b, ego_slot=0)
    assert not vis_a.enemy_los and not vis_b.enemy_los

    act_a = compute_privileged_teacher_action(snap_a, vis_a, space, cfg, ego_slot=0, step_idx=0)
    act_b = compute_privileged_teacher_action(snap_b, vis_b, space, cfg, ego_slot=0, step_idx=0)
    assert act_a["pitch_bin"] == act_b["pitch_bin"]
    assert act_a["yaw_bin"] == act_b["yaw_bin"]
    assert np.array_equal(act_a["buttons"], act_b["buttons"])
    # Still actively routes from B site toward tunnels mouth (not frozen).
    assert act_a["buttons"][:4].sum() >= 1.0


def test_dagger_window_parity_and_prefix_carryover() -> None:
    """DAggerRolloutBuffer 15-frame burn-in + prefix carry-over must match streaming sliding windows."""
    from cs2rl.live.dagger import DAggerRolloutBuffer

    torch.manual_seed(7)
    space = ActionSpace()
    pol = VisualActionPolicy(
        VisualActionPolicyConfig(
            backbone="dinov2_s",
            pretrained=False,
            d_model=32,
            n_heads=2,
            n_layers=2,
            img_height=252,
            img_width=448,
            disable_prev_action=True,
            use_aux_heads=True,
            freeze_backbone=True,
        )
    ).eval()

    ctx_len = 4
    chunk_len = 3
    buf = DAggerRolloutBuffer(
        capacity=16,
        img_height=252,
        img_width=448,
        num_buttons=space.config.num_buttons,
        cache_mode="rgb",
        grid_h=int(pol.cfg.spatial_pool_h),
        grid_w=int(pol.cfg.spatial_pool_w),
    )
    rng = np.random.default_rng(123)
    all_rgb = rng.integers(0, 255, size=(10, 252, 448, 3), dtype=np.uint8)
    neutral = {
        "pitch_bin": space.config.pitch_bins // 2,
        "yaw_bin": space.config.yaw_bins // 2,
        "delta_pitch": 0.0,
        "delta_yaw": 0.0,
        "buttons": np.zeros((space.config.num_buttons,), dtype=np.float32),
        "weapon_class": 0,
    }
    # Rollout 1: frames 0..4 (episode continues past rollout end)
    for t in range(5):
        buf.add(
            obs={"rgb": all_rgb[t]},
            teacher_action=neutral,
            prev_action=None,
            vis_targets=None,
            done=False,
            episode_start=(t == 0),
            used_teacher=True,
        )
    # Carry prefix into Rollout 2: frames 5..9
    buf.reset(carry_prefix=ctx_len - 1)
    assert buf.prefix_len == ctx_len - 1
    for t in range(5, 10):
        buf.add(
            obs={"rgb": all_rgb[t]},
            teacher_action=neutral,
            prev_action=None,
            vis_targets=None,
            done=(t == 9),
            episode_start=False,
            used_teacher=True,
        )

    chunks = buf.build_context_chunks(chunk_len=chunk_len, context_len=ctx_len)
    # First chunk of rollout 2 (target_start=0) must pull ctx_len-1 frames from carried prefix!
    assert chunks[0] == (-(ctx_len - 1), 0, 3)

    # Verify forward_windows matches frame-by-frame streaming inference on the exact 4-frame window.
    burn = ctx_len - 1
    cs, ts, e = chunks[0]
    ln = e - ts
    seq = torch.zeros((1, burn + ln, 3, 252, 448), dtype=torch.uint8)
    valid = torch.zeros((1, burn + ln), dtype=torch.bool)
    lo = burn - (ts - cs)
    hi = burn + ln
    seq[0, lo:hi] = torch.from_numpy(buf.context_slice("rgb", cs, e)).permute(0, 3, 1, 2)
    valid[0, lo:hi] = True
    with torch.no_grad():
        win_out = pol.forward_windows(
            seq, prev_action=None, visual_kind="rgb", window=ctx_len, valid_frames=valid, return_aux=True
        )
        for j in range(ln):
            global_t = 5 + ts + j
            stream_rgb = torch.from_numpy(all_rgb[global_t - ctx_len + 1 : global_t + 1]).permute(0, 3, 1, 2).unsqueeze(0)
            stream_out = pol(stream_rgb, return_aux=True)
            diff = (win_out["yaw_logits"][0, j] - stream_out["yaw_logits"][0, -1]).abs().max().item()
            assert diff < 1e-4


def test_config_guardrails_compile_off_and_anti_evasion_reward() -> None:
    """Verify compile_backbone defaults False and online_ppo.yaml rewards fighting over stalling."""
    import yaml

    assert OnlinePPOConfig().compile_backbone is False
    assert LiveDAggerConfig().compile_backbone is False

    with open("configs/online_ppo.yaml", encoding="utf-8") as f:
        ppo_yaml = yaml.safe_load(f)
    assert ppo_yaml["ppo"]["compile_backbone"] is False

    gamma = float(ppo_yaml["ppo"]["gamma"])
    max_steps = int(ppo_yaml["env"]["max_episode_steps"])
    step_pen = float(ppo_yaml["env"]["rewards"].get("step_penalty", 0.0))
    stall_pen = float(ppo_yaml["env"].get("stall_timeout_penalty", 0.0))
    round_win = float(ppo_yaml["env"]["rewards"].get("round_win", 1.5))
    round_loss = float(ppo_yaml["env"]["rewards"].get("round_loss", -1.5))
    dmg_scale = float(ppo_yaml["env"].get("combat_damage_scale", 1.0))
    kill_bonus = float(ppo_yaml["env"].get("combat_kill_bonus", 0.0))
    death_scale = float(ppo_yaml["env"].get("combat_death_scale", 1.0))

    # Discounted return of stalling 320 steps from t=0:
    stall_ret = sum((gamma**t) * step_pen for t in range(max_steps)) + (gamma ** (max_steps - 1)) * stall_pen
    # Expected discounted return of engaging at t=25 with 35% duel win rate (100 dmg + 1 kill on win,
    # 0 dmg + 1 death on loss):
    win_payoff = 0.5 * dmg_scale + 1.0 + kill_bonus + round_win
    loss_payoff = -1.25 * death_scale + round_loss
    fight_ret = sum((gamma**t) * step_pen for t in range(25)) + (gamma**25) * (
        0.35 * win_payoff + 0.65 * loss_payoff
    )
    assert fight_ret > stall_ret + 0.5, f"Fighting ({fight_ret:.2f}) must strictly beat stalling ({stall_ret:.2f})"


def test_dagger_backbone_unfreeze_top_blocks(tmp_path: Path) -> None:
    """backbone_unfreeze_blocks=2 must switch cache_mode to 'rgb' and unfreeze only top blocks + norm."""
    from types import SimpleNamespace

    class _BlockBackbone(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.patch_embed = torch.nn.Conv2d(3, 16, kernel_size=14, stride=14)
            self.blocks = torch.nn.ModuleList([torch.nn.Linear(16, 16) for _ in range(4)])
            self.norm = torch.nn.LayerNorm(16)

        def forward_features(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            t = self.patch_embed(x).flatten(2).transpose(1, 2)
            for blk in self.blocks:
                t = blk(t)
            return {"x_norm_patchtokens": self.norm(t)}

    pol = VisualActionPolicy(
        VisualActionPolicyConfig(
            backbone="dinov2_s",
            pretrained=False,
            d_model=32,
            n_heads=2,
            n_layers=1,
            disable_prev_action=True,
            freeze_backbone=True,
        )
    )
    pol.backbone = _BlockBackbone()

    env_stub = SimpleNamespace(
        cfg=LiveCS2EnvConfig(step_hz=16.0),
        set_action_space=lambda _a: None,
    )
    cfg = LiveDAggerConfig(
        policy_checkpoint=None,
        output_dir=str(tmp_path / "unfreeze_test"),
        freeze_backbone=True,
        backbone_unfreeze_blocks=2,
        cache_backbone_tokens=True,
        compile_backbone=False,
        context_len=4,
        chunk_len=4,
    )
    trainer = LiveDAggerTrainer(env_stub, cfg, policy=pol, device="cpu")  # type: ignore[arg-type]
    assert trainer.cache_mode == "rgb"
    assert all(not p.requires_grad for p in pol.backbone.blocks[0].parameters())
    assert all(not p.requires_grad for p in pol.backbone.blocks[1].parameters())
    assert all(p.requires_grad for p in pol.backbone.blocks[2].parameters())
    assert all(p.requires_grad for p in pol.backbone.blocks[3].parameters())
    assert all(p.requires_grad for p in pol.backbone.norm.parameters())


def test_dagger_ego_retake_and_tunnels_angle_slicing() -> None:
    """Ego-only retake/tunnels waypoints must slice angles from cover with no dead zones."""
    from cs2rl.live.dagger import _select_dust2_ego_peek_target

    def _ego(x: float, y: float, z: float, team_num: int = 3) -> LivePlayerState:
        return LivePlayerState(
            slot=0,
            name="ego",
            team_num=team_num,
            player_alive=True,
            pos_x=x,
            pos_y=y,
            pos_z=z,
            yaw=0.0,
            pitch=0.0,
        )

    # 1. A retake CT spawn: must advance to ramp cover (x <= 1100) pre-aiming crossover (1323, 2152),
    # NOT sprinting blindly into (1323, 2152) while looking away.
    a1 = _select_dust2_ego_peek_target(_ego(600.0, 2120.0, -86.0, team_num=3))
    assert a1 is not None
    mx, my, lx, ly = a1
    assert mx < 1100.0 and lx > 1250.0 and abs(ly - 2152.0) < 80.0

    # 2. A retake CT ramp edge: must slice A Site (ly >= 2600) from cover (mx <= 1260).
    a2 = _select_dust2_ego_peek_target(_ego(1050.0, 2140.0, -40.0, team_num=3))
    assert a2 is not None
    assert a2[0] <= 1260.0 and a2[3] >= 2600.0

    # 3. B retake CT mid: must stop outside B doors (mx >= -1200) pre-aiming through doors before entering.
    b1 = _select_dust2_ego_peek_target(_ego(-950.0, 2380.0, -38.0, team_num=3))
    assert b1 is not None
    assert b1[0] >= -1200.0 and b1[2] < -1400.0

    # 4. B retake at B doors threshold and just inside B doors: must pre-aim B site (ly >= 2500),
    # not turn away toward upper tunnels.
    b2 = _select_dust2_ego_peek_target(_ego(-1200.0, 2300.0, 10.0, team_num=3))
    assert b2 is not None
    assert b2[0] >= -1310.0 and b2[3] >= 2500.0
    b3 = _select_dust2_ego_peek_target(_ego(-1350.0, 2295.0, 12.0, team_num=3))
    assert b3 is not None
    assert b3[3] >= 2550.0

    # 5. B tunnels duel CT: no dead zone at the tunnels mouth (-1559, 2054) or upper tunnels (-1760, 1820).
    for pos in [(-1634.0, 2600.0, 12.0), (-1559.0, 2054.0, 6.0), (-1760.0, 1820.0, 20.0)]:
        bt = _select_dust2_ego_peek_target(_ego(*pos, team_num=3))
        assert bt is not None, f"Dead zone at {pos}"

    # 6. A short duel CT/T: must have active peek waypoints (no None dead zone).
    assert _select_dust2_ego_peek_target(_ego(460.0, 2100.0, 102.0, team_num=3)) is not None
    assert _select_dust2_ego_peek_target(_ego(325.0, 1630.0, 22.0, team_num=2)) is not None


def test_dagger_teacher_never_walks_straight_toward_occluded_enemy() -> None:
    """No-LOS teacher must route via legal waypoints or hold an angle; never walk straight at an occluded enemy."""
    from cs2rl.live.dagger import _select_dust2_peek_target
    from cs2rl.live.protocol import LiveVisibilityTargets

    def _p(slot: int, team: int, x: float, y: float, z: float, yaw: float = 0.0) -> LivePlayerState:
        return LivePlayerState(
            slot=slot,
            name=f"p{slot}",
            team_num=team,
            player_alive=True,
            pos_x=x,
            pos_y=y,
            pos_z=z,
            yaw=yaw,
            pitch=0.0,
        )

    # Off-corridor coordinates where no Dust2 waypoint matches: must hold position (move == ego), never (ox, oy).
    ego_unknown = _p(0, 3, 50.0, 50.0, 0.0, yaw=0.0)
    opp_occluded = _p(1, 2, 1800.0, 2500.0, 100.0, yaw=180.0)
    mx, my, lx, ly = _select_dust2_peek_target(ego_unknown, opp_occluded)
    assert (mx, my) == (ego_unknown.pos_x, ego_unknown.pos_y)
    assert (mx, my) != (opp_occluded.pos_x, opp_occluded.pos_y)

    # Known Dust2 positions with occluded enemy across the map: must never return raw (ox, oy) as move target.
    for ego_pos in [
        (600.0, 2120.0, -86.0),
        (-950.0, 2380.0, -38.0),
        (1120.0, 2600.0, 102.0),
        (-1634.0, 2600.0, 12.0),
        (-450.0, 950.0, -28.0),
    ]:
        ego_p = _p(0, 3, *ego_pos)
        mx2, my2, _, _ = _select_dust2_peek_target(ego_p, opp_occluded)
        assert math.hypot(mx2 - opp_occluded.pos_x, my2 - opp_occluded.pos_y) > 50.0

    # End-to-end compute_privileged_teacher_action check for off-corridor occluded enemy:
    # must press ZERO WASD movement buttons regardless of peek_waypoints / occluded_oracle flags.
    action_space = ActionSpace()
    vis_novis = LiveVisibilityTargets(
        enemy_los=False,
        crosshair_on_enemy=False,
        heatmap=np.zeros((18, 32), dtype=np.float32),
        nearest_visible_dist=0.0,
        target_delta_pitch=0.0,
        target_delta_yaw=0.0,
        target_dx_norm=0.0,
        target_dy_norm=0.0,
        visible_enemy_count=0,
    )
    snap = LiveServerSnapshot(
        tick=100,
        map_name="de_dust2",
        round_idx=1,
        round_phase="live",
        players=[ego_unknown, opp_occluded],
        events=[],
    )
    for use_wp in (True, False):
        for allow_oracle in (True, False):
            cfg = LiveDAggerConfig(
                teacher_use_peek_waypoints=use_wp,
                teacher_allow_occluded_oracle=allow_oracle,
            )
            act = compute_privileged_teacher_action(
                snap, vis_novis, action_space, cfg, ego_slot=0
            )
            btns = act["buttons"]
            # Indices 0..3 are W/S/A/D; none may be pressed when holding an angle with no legal route.
            assert float(np.sum(btns[:4])) == 0.0, (
                f"Teacher walked toward occluded enemy (use_wp={use_wp}, oracle={allow_oracle}): btns={btns[:4]}"
            )


def test_long_scenarios_registered_and_no_dagger_truncation() -> None:
    """Long 30-60s scenarios must have max_steps>=900, round_time_min>=1.0, and full DAgger buffer retention."""
    from cs2rl.live.dagger import DAggerRolloutBuffer
    from cs2rl.live.scenarios import LONG_EVAL_SCENARIO_NAMES, resolve_scenarios

    assert len(LONG_EVAL_SCENARIO_NAMES) >= 6
    scenarios = resolve_scenarios(LONG_EVAL_SCENARIO_NAMES)
    for sc in scenarios:
        assert sc.max_steps >= 900, f"{sc.name} max_steps={sc.max_steps} < 900"
        assert sc.round_time_min >= 1.0, f"{sc.name} round_time_min={sc.round_time_min} < 1.0"
        teams = {sp.team for sp in sc.spawns}
        assert teams == {"CT", "T"}, f"{sc.name} missing CT or T spawns"

    # Verify DAggerRolloutBuffer retains all 900 steps of a long episode without tail truncation.
    buf = DAggerRolloutBuffer(
        capacity=900,
        img_height=16,
        img_width=16,
        num_buttons=12,
        cache_mode="rgb",
    )
    dummy_obs = {"rgb": np.zeros((16, 16, 3), dtype=np.uint8)}
    dummy_act = {
        "pitch_bin": 32,
        "yaw_bin": 32,
        "buttons": np.zeros((12,), dtype=np.float32),
        "weapon_class": 0,
    }
    for i in range(900):
        buf.add(
            obs=dummy_obs,
            teacher_action=dummy_act,
            prev_action=None,
            vis_targets=None,
            done=(i == 899),
            episode_start=(i == 0),
            used_teacher=True,
        )
    assert buf.size == 900
    chunks = buf.build_context_chunks(chunk_len=16, context_len=16)
    assert sum(int(end) - int(tstart) for _ctx_start, tstart, end in chunks) == 900


def test_project_visible_enemies_geometric_los_fallback() -> None:
    """Unspotted Dust2 enemies with clear 9-pt sim-LOS are visible; occluded ones are not."""
    from cs2rl.live.protocol import _get_dust2_sim_los_checker

    if _get_dust2_sim_los_checker() is None:
        pytest.skip("Dust2 collision mesh or cs2rl_sim_core unavailable")

    # Open A Long duel: clear LOS, spotted_by_slots intentionally empty (simulating game lag).
    ego_long = LivePlayerState(
        slot=0,
        team_num=3,
        player_alive=True,
        pos_x=1420.0,
        pos_y=1280.0,
        pos_z=-4.0,
        yaw=-113.0,
        pitch=0.0,
    )
    enemy_long = LivePlayerState(
        slot=1,
        team_num=2,
        player_alive=True,
        pos_x=1120.0,
        pos_y=560.0,
        pos_z=14.0,
        yaw=68.0,
        pitch=0.0,
        spotted_by_slots=[],
    )
    snap_open = LiveServerSnapshot(
        tick=1,
        map_name="de_dust2",
        players=[ego_long, enemy_long],
    )
    vis_open = project_visible_enemies(snap_open, ego_player=ego_long, require_spotted=True)
    assert vis_open.enemy_los is True
    assert vis_open.visible_enemy_count == 1
    assert float(vis_open.heatmap.sum()) > 0.0

    # With use_sim_los=False, strict spotted_by_slots returns no visible enemy.
    vis_strict = project_visible_enemies(
        snap_open, ego_player=ego_long, require_spotted=True, use_sim_los=False
    )
    assert vis_strict.enemy_los is False

    # Occluded enemy behind solid walls (CT Mid -> Upper B Tunnels): must remain invisible.
    ego_mid = LivePlayerState(
        slot=0,
        team_num=3,
        player_alive=True,
        pos_x=-430.0,
        pos_y=1980.0,
        pos_z=-118.0,
        yaw=-157.0,
        pitch=0.0,
    )
    enemy_tunnels = LivePlayerState(
        slot=1,
        team_num=2,
        player_alive=True,
        pos_x=-1896.0,
        pos_y=1375.0,
        pos_z=44.0,
        yaw=78.0,
        pitch=0.0,
        spotted_by_slots=[],
    )
    snap_occ = LiveServerSnapshot(
        tick=2,
        map_name="de_dust2",
        players=[ego_mid, enemy_tunnels],
    )
    vis_occ = project_visible_enemies(snap_occ, ego_player=ego_mid, require_spotted=True)
    assert vis_occ.enemy_los is False
    assert vis_occ.visible_enemy_count == 0


def test_dagger_pixel_inferable_teacher_labels() -> None:
    """Teacher labels must not clock strafing on step_idx or snap to an occluded player_hurt attacker."""
    from cs2rl.live.dagger import LiveDAggerConfig, compute_privileged_teacher_action

    action_space = ActionSpace()
    cfg = LiveDAggerConfig(
        teacher_allow_occluded_oracle=False,
        teacher_use_peek_waypoints=True,
        teacher_strafe_period_steps=4,
    )
    ego = LivePlayerState(
        slot=0,
        team_num=3,
        player_alive=True,
        pos_x=0.0,
        pos_y=0.0,
        pos_z=0.0,
        yaw=0.0,
        pitch=0.0,
    )
    # 1. Visible enemy within engage_min_dist: strafe must be independent of step_idx.
    vis = LiveVisibilityTargets(
        heatmap=np.zeros((18, 32), dtype=np.float32),
        enemy_los=True,
        crosshair_on_enemy=False,
        target_delta_pitch=0.0,
        target_delta_yaw=6.0,
        target_dx_norm=0.2,
        target_dy_norm=0.0,
        nearest_visible_dist=300.0,
        visible_enemy_count=1,
    )
    snap_vis = LiveServerSnapshot(tick=1, map_name="de_dust2", players=[ego])
    a0 = compute_privileged_teacher_action(snap_vis, vis, action_space, cfg, ego_slot=0, step_idx=0)
    a1 = compute_privileged_teacher_action(snap_vis, vis, action_space, cfg, ego_slot=0, step_idx=5)
    assert np.array_equal(a0["buttons"], a1["buttons"])

    # 2. Occluded attacker who just hurt ego: must NOT trigger a one-frame turn toward attacker's true pos.
    attacker = LivePlayerState(
        slot=2,
        team_num=2,
        player_alive=True,
        pos_x=-200.0,
        pos_y=-200.0,
        pos_z=0.0,
        yaw=45.0,
        pitch=0.0,
    )
    vis_none = LiveVisibilityTargets(
        heatmap=np.zeros((18, 32), dtype=np.float32),
        enemy_los=False,
        crosshair_on_enemy=False,
        target_delta_pitch=0.0,
        target_delta_yaw=0.0,
        target_dx_norm=0.0,
        target_dy_norm=0.0,
        nearest_visible_dist=9999.0,
        visible_enemy_count=0,
    )
    snap_hurt = LiveServerSnapshot(
        tick=2,
        map_name="de_dust2",
        players=[ego, attacker],
        events=[{"event": "player_hurt", "player_slot": 0, "attacker_slot": 2, "dmg_health": 25}],
    )
    a_hurt = compute_privileged_teacher_action(
        snap_hurt, vis_none, action_space, cfg, ego_slot=0, step_idx=2
    )
    assert a_hurt["yaw_bin"] == action_space.config.yaw_bins // 2
    assert a_hurt["pitch_bin"] == action_space.config.pitch_bins // 2


def test_dagger_disk_chunk_store_persists_and_balances(tmp_path: Path) -> None:
    """DiskChunkStore persists chunks across versions and samples balanced vis/novis batches."""
    from cs2rl.live.dagger import DiskChunkStore

    dir_v1 = tmp_path / "v1_chunks"
    dir_v2 = tmp_path / "v2_chunks"
    s1 = DiskChunkStore(dir_v1)
    for i in range(6):
        s1.add({"target_pitch_bin": np.full((4,), i, dtype=np.int64)}, has_vis=(i < 3), update_idx=1)
    assert len(s1) == 6

    # Second run loads v1_chunks and adds new chunks in v2_chunks without evicting v1.
    s2 = DiskChunkStore(dir_v2, extra_load_dirs=[dir_v1])
    assert len(s2) == 6
    for i in range(4):
        s2.add({"target_pitch_bin": np.full((4,), 10 + i, dtype=np.int64)}, has_vis=(i < 2), update_idx=2)
    assert len(s2) == 10
    assert len(s2.vis_paths) == 5
    assert len(s2.novis_paths) == 5

    rng = np.random.default_rng(0)
    sampled = s2.sample(6, rng, vis_balance_prob=0.5)
    assert len(sampled) == 6


def test_dagger_fixed_set_aim_overfit_beats_marginal_entropy(tmp_path: Path) -> None:
    """On a fixed synthetic set, DAgger training must drive aim NLL well below marginal entropy."""
    from cs2rl.live.dagger import LiveDAggerConfig, LiveDAggerTrainer
    from cs2rl.live.x11_bridge import X11BridgeConfig

    torch.manual_seed(0)
    np.random.seed(0)

    # 4 distinct visual patterns -> 4 distinct (pitch_bin, yaw_bin) targets.
    # Marginal entropy = ln(4) = 1.3863 nats for pitch and 1.3863 for yaw (2.7726 total).
    patterns = [
        (24, 20, (0, 14, 0, 14)),    # top-left bright
        (24, 44, (0, 14, 14, 28)),   # top-right bright
        (40, 20, (14, 28, 0, 14)),   # bottom-left bright
        (40, 44, (14, 28, 14, 28)),  # bottom-right bright
    ]
    h, w = 28, 28
    policy_cfg = VisualActionPolicyConfig(
        backbone="dinov2_s",
        pretrained=False,
        img_height=h,
        img_width=w,
        spatial_pool_h=2,
        spatial_pool_w=2,
        d_model=64,
        n_heads=4,
        n_layers=1,
        use_spatial_aim_readout=False,
        use_aux_heads=False,
        freeze_backbone=False,
        disable_prev_action=True,
    )
    policy = VisualActionPolicy(policy_cfg)

    class _DummyBridge:
        cfg = X11BridgeConfig(target_width=w, target_height=h)

        def capture_rgb(self) -> np.ndarray:
            return np.zeros((h, w, 3), dtype=np.uint8)

        def apply_action(self, **kwargs: Any) -> None:
            pass

        def release_all_inputs(self) -> None:
            pass

        def close(self) -> None:
            pass

    class _DummyServer:
        def health(self) -> dict[str, Any]:
            return {"ok": True, "human_players": 1}

        def send_command(self, cmd: str) -> None:
            pass

    env = LiveCS2Env(
        LiveCS2EnvConfig(use_combat_scenarios=False),
        server_client=_DummyServer(),  # type: ignore[arg-type]
        client_bridge=_DummyBridge(),  # type: ignore[arg-type]
    )
    vec_env = VectorizedLiveCS2Env([env])
    trainer = LiveDAggerTrainer(
        vec_env,
        LiveDAggerConfig(
            output_dir=str(tmp_path / "overfit_test"),
            context_len=2,
            chunk_len=4,
            minibatch_chunks=4,
            dagger_epochs=15,
            lr=3e-3,
            freeze_backbone=False,
            compile_backbone=False,
            precision="fp32",
            replay_persist=False,
            replay_max_chunks=0,
            aux_heatmap_weight=0.0,
            aim_novis_weight=1.0,
            select_best_by_in_run_eval=False,
        ),
        policy=policy,
        device="cpu",
    )

    # Populate buffer with 32 frames (8 chunks of 4) cycling cleanly through the 4 visual patterns.
    vis_on = LiveVisibilityTargets(
        heatmap=np.zeros((2, 2), dtype=np.float32),
        enemy_los=True,
        crosshair_on_enemy=False,
        target_delta_pitch=0.0,
        target_delta_yaw=0.0,
        target_dx_norm=0.0,
        target_dy_norm=0.0,
        nearest_visible_dist=500.0,
        visible_enemy_count=1,
    )
    for rep in range(8):
        p_bin, y_bin, (r0, r1, c0, c1) = patterns[rep % 4]
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[r0:r1, c0:c1, :] = 255
        act = {
            "pitch_bin": p_bin,
            "yaw_bin": y_bin,
            "delta_pitch": 0.0,
            "delta_yaw": 0.0,
            "buttons": np.zeros((12,), dtype=np.float32),
            "weapon_class": 0,
        }
        for step in range(4):
            trainer.buffers[0].add(
                obs={"rgb": img},
                teacher_action=act,
                prev_action=None,
                vis_targets=vis_on,
                done=(step == 3),
                episode_start=(step == 0),
                used_teacher=True,
            )

    # Run 2 DAgger updates (30 gradient steps total) and measure post-update hard-target aim NLL.
    trainer.dagger_update()
    # Re-add the same 8 chunks for a second update pass so we evaluate converged post-update logits.
    for rep in range(8):
        p_bin, y_bin, (r0, r1, c0, c1) = patterns[rep % 4]
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[r0:r1, c0:c1, :] = 255
        act = {
            "pitch_bin": p_bin,
            "yaw_bin": y_bin,
            "delta_pitch": 0.0,
            "delta_yaw": 0.0,
            "buttons": np.zeros((12,), dtype=np.float32),
            "weapon_class": 0,
        }
        for step in range(4):
            trainer.buffers[0].add(
                obs={"rgb": img},
                teacher_action=act,
                prev_action=None,
                vis_targets=vis_on,
                done=(step == 3),
                episode_start=(step == 0),
                used_teacher=True,
            )
    trainer.dagger_update()

    # Evaluate post-update hard-target NLL and exact accuracy across all 4 patterns.
    policy.eval()
    nll_total = 0.0
    exact_hits = 0
    with torch.no_grad():
        for p_bin, y_bin, (r0, r1, c0, c1) in patterns:
            img = np.zeros((h, w, 3), dtype=np.uint8)
            img[r0:r1, c0:c1, :] = 255
            rgb_t = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).unsqueeze(0)
            rgb_seq = rgb_t.repeat(1, 2, 1, 1, 1)
            out = policy.forward_windows(rgb_seq, visual_kind="rgb", window=2)
            p_logits = out["pitch_logits"][0, -1:].float()
            y_logits = out["yaw_logits"][0, -1:].float()
            nll_p = float(
                torch.nn.functional.cross_entropy(p_logits, torch.tensor([p_bin])).item()
            )
            nll_y = float(
                torch.nn.functional.cross_entropy(y_logits, torch.tensor([y_bin])).item()
            )
            nll_total += nll_p + nll_y
            if int(p_logits.argmax(dim=-1).item()) == p_bin and int(
                y_logits.argmax(dim=-1).item()
            ) == y_bin:
                exact_hits += 1
    mean_aim_nll = nll_total / len(patterns)
    # 2 unique pitch values + 2 unique yaw values -> marginal entropy = ln(2) + ln(2) = 1.3863 nats.
    marginal_entropy_aim = 2.0 * math.log(2.0)
    assert mean_aim_nll < 0.5 * marginal_entropy_aim and exact_hits == 4, (
        f"DAgger failed fixed-set overfit: post-update aim NLL={mean_aim_nll:.3f} nats "
        f"(marginal={marginal_entropy_aim:.3f}), exact_hits={exact_hits}/4"
    )
    vec_env.close()


def test_teacher_v2_fov_gate_and_flick_turn() -> None:
    """Ported v2 turn rules enforce rendered FOV cone and error-scaled flick turns."""
    from dataclasses import replace as dc_replace

    from cs2rl.live.dagger import LiveDAggerConfig, compute_privileged_teacher_action
    from cs2rl.live.protocol import LiveVisibilityTargets
    from cs2rl.models.action_space import BUTTON_NAMES, ActionSpace

    space = ActionSpace()
    fire_idx = BUTTON_NAMES.index("fire")
    snap = _make_sample_snapshot()
    ego = dc_replace(snap.players[0], vel_x=0.0, vel_y=0.0, yaw=0.0, pitch=0.0, is_reloading=False)
    snap = LiveServerSnapshot(**{**snap.__dict__, "players": (ego,) + tuple(snap.players[1:])})

    cfg_v1 = LiveDAggerConfig(teacher_v2_turn_rules=False)
    cfg_v2 = LiveDAggerConfig(teacher_v2_turn_rules=True)

    # 1. Enemy inside FOV at 30 deg yaw / 10 deg pitch: v1 caps at 12/6 deg, v2 flicks > 20 deg and holds fire (> 8 deg).
    vis_in = LiveVisibilityTargets(
        heatmap=np.zeros((18, 32), dtype=np.float32),
        enemy_los=True,
        crosshair_on_enemy=False,
        visible_enemy_count=1,
        nearest_visible_dist=600.0,
        target_slot=5,
        target_dx_norm=0.3,
        target_dy_norm=0.1,
        target_delta_yaw=30.0,
        target_delta_pitch=10.0,
    )
    act_v1 = compute_privileged_teacher_action(snap, vis_in, space, cfg_v1, ego_slot=ego.slot)
    act_v2 = compute_privileged_teacher_action(snap, vis_in, space, cfg_v2, ego_slot=ego.slot)
    assert act_v1["delta_yaw"] == pytest.approx(12.0, abs=1e-5)
    assert act_v2["delta_yaw"] > 20.0
    assert act_v2["delta_yaw"] in set(float(c) for c in space.yaw_centers)
    assert act_v2["delta_pitch"] in set(float(c) for c in space.pitch_centers)
    assert act_v2["buttons"][fire_idx] == 0.0

    # 2. Enemy outside FOV cone (yaw 70 > 53.13 deg): v2 treats as unseen (no aim toward enemy, no fire).
    vis_out_yaw = dc_replace(vis_in, target_delta_yaw=70.0, target_delta_pitch=0.0)
    act_out = compute_privileged_teacher_action(snap, vis_out_yaw, space, cfg_v2, ego_slot=ego.slot)
    assert act_out["delta_yaw"] == 0.0
    assert act_out["delta_pitch"] == 0.0
    assert act_out["buttons"][fire_idx] == 0.0

    # 3. Enemy outside vertical FOV (pitch 45 > 36.87 deg): also treated as unseen.
    vis_out_pitch = dc_replace(vis_in, target_delta_yaw=0.0, target_delta_pitch=45.0)
    act_out_p = compute_privileged_teacher_action(
        snap, vis_out_pitch, space, cfg_v2, ego_slot=ego.slot
    )
    assert act_out_p["delta_pitch"] == 0.0
    assert act_out_p["buttons"][fire_idx] == 0.0


def test_teacher_v2_fire_holds_while_moving_or_turning() -> None:
    """v2 teacher holds fire while moving > 30 u/s (brakes instead) or turning > 8 deg."""
    from dataclasses import replace as dc_replace

    from cs2rl.live.dagger import LiveDAggerConfig, compute_privileged_teacher_action
    from cs2rl.live.protocol import LiveVisibilityTargets
    from cs2rl.models.action_space import BUTTON_NAMES, ActionSpace

    space = ActionSpace()
    fire_idx = BUTTON_NAMES.index("fire")
    back_idx = BUTTON_NAMES.index("back")
    cfg_v2 = LiveDAggerConfig(teacher_v2_turn_rules=True)

    base_snap = _make_sample_snapshot()
    vis_on = LiveVisibilityTargets(
        heatmap=np.zeros((18, 32), dtype=np.float32),
        enemy_los=True,
        crosshair_on_enemy=True,
        visible_enemy_count=1,
        nearest_visible_dist=600.0,
        target_slot=5,
        target_dx_norm=0.0,
        target_dy_norm=0.0,
        target_delta_yaw=0.5,
        target_delta_pitch=0.2,
    )

    # Stationary and on target (no teammate blocking) -> fires.
    ego_still = dc_replace(
        base_snap.players[0], yaw=0.0, pitch=0.0, vel_x=0.0, vel_y=0.0, is_reloading=False
    )
    opp = dc_replace(base_snap.players[5], team_num=2, player_alive=True)
    snap_still = LiveServerSnapshot(**{**base_snap.__dict__, "players": (ego_still, opp)})
    act_still = compute_privileged_teacher_action(
        snap_still, vis_on, space, cfg_v2, ego_slot=ego_still.slot
    )
    assert act_still["buttons"][fire_idx] == 1.0

    # Moving forward at 120 u/s (> 30 u/s) -> holds fire and counter-strafes (back).
    ego_moving = dc_replace(ego_still, vel_x=120.0, vel_y=0.0)
    snap_moving = LiveServerSnapshot(**{**base_snap.__dict__, "players": (ego_moving, opp)})
    act_moving = compute_privileged_teacher_action(
        snap_moving, vis_on, space, cfg_v2, ego_slot=ego_moving.slot
    )
    assert act_moving["buttons"][fire_idx] == 0.0
    assert act_moving["buttons"][back_idx] == 1.0

    # Stationary but large turn (10 deg > 8 deg) -> flicks and holds fire.
    vis_turn = dc_replace(vis_on, target_delta_yaw=10.0, target_delta_pitch=0.0)
    act_turn = compute_privileged_teacher_action(
        snap_still, vis_turn, space, cfg_v2, ego_slot=ego_still.slot
    )
    assert act_turn["buttons"][fire_idx] == 0.0
    assert act_turn["delta_yaw"] > 5.0


def test_teacher_v2_walking_deadband_pitch_cap_and_nav_corner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """v2 walking respects 4 deg deadband, +-15 deg pitch cap, and Navigator.route() corners."""
    from dataclasses import replace as dc_replace

    from cs2rl.live import dagger as dagger_mod
    from cs2rl.live.dagger import LiveDAggerConfig, compute_privileged_teacher_action
    from cs2rl.live.protocol import LiveVisibilityTargets
    from cs2rl.models.action_space import BUTTON_NAMES, ActionSpace

    space = ActionSpace()
    fwd_idx = BUTTON_NAMES.index("forward")
    fire_idx = BUTTON_NAMES.index("fire")

    base_snap = _make_sample_snapshot()
    ego = dc_replace(
        base_snap.players[0],
        pos_x=0.0,
        pos_y=0.0,
        pos_z=0.0,
        yaw=0.0,
        pitch=0.0,
        vel_x=150.0,
        vel_y=0.0,
        duck_amount=0.0,
        team_num=3,
    )
    opp = dc_replace(
        base_snap.players[5],
        pos_x=0.0,
        pos_y=500.0,
        pos_z=0.0,
        team_num=2,
        player_alive=True,
    )
    snap = LiveServerSnapshot(**{**base_snap.__dict__, "players": (ego, opp)})
    vis_none = LiveVisibilityTargets(
        heatmap=np.zeros((18, 32), dtype=np.float32),
        enemy_los=False,
        crosshair_on_enemy=False,
        visible_enemy_count=0,
        nearest_visible_dist=0.0,
        target_slot=-1,
        target_dx_norm=0.0,
        target_dy_norm=0.0,
        target_delta_yaw=0.0,
        target_delta_pitch=0.0,
    )
    cfg_v2 = LiveDAggerConfig(
        teacher_v2_turn_rules=True,
        teacher_allow_occluded_oracle=True,
        teacher_use_peek_waypoints=True,
    )

    class _FakeNav:
        def __init__(self, route_result: Any) -> None:
            self._res = route_result

        def route(self, start: Any, goal: Any, lookahead: int = 3, look_nodes: int = 48) -> Any:
            return self._res

    # 1. Look point within 4 deg deadband (~2.3 deg yaw) and level -> zero yaw/pitch turn, walks forward.
    monkeypatch.setattr(
        dagger_mod,
        "_DUST2_NAV_CACHE",
        _FakeNav(((200.0, 0.0, 0.0), (500.0, 20.0, 0.0))),
    )
    act_db = compute_privileged_teacher_action(snap, vis_none, space, cfg_v2, ego_slot=ego.slot)
    assert act_db["delta_yaw"] == 0.0
    assert act_db["delta_pitch"] == 0.0
    assert act_db["buttons"][fwd_idx] == 1.0
    assert act_db["buttons"][fire_idx] == 0.0

    # 2. Steep downward look point (dz=-400 at flat=200 -> raw +63 deg): pitch clamped to +15 deg.
    monkeypatch.setattr(
        dagger_mod,
        "_DUST2_NAV_CACHE",
        _FakeNav(((200.0, 0.0, 0.0), (200.0, 0.0, -400.0))),
    )
    act_pitch = compute_privileged_teacher_action(snap, vis_none, space, cfg_v2, ego_slot=ego.slot)
    assert 0.0 < act_pitch["delta_pitch"] <= 15.0

    # 3. Off-graph / no route -> holds position and angle (never walks or turns toward occluded enemy).
    monkeypatch.setattr(dagger_mod, "_DUST2_NAV_CACHE", _FakeNav(None))
    act_hold = compute_privileged_teacher_action(snap, vis_none, space, cfg_v2, ego_slot=ego.slot)
    assert act_hold["delta_yaw"] == 0.0
    assert act_hold["delta_pitch"] == 0.0
    assert float(act_hold["buttons"].sum()) == 0.0





def test_decode_eval_action_expected_aim_picks_bin_nearest_expected_angle() -> None:
    centers = torch.tensor([-10.0, -1.0, 0.0, 1.0, 10.0])
    # Bimodal aim: argmax picks +10, but the expected angle is near +1.
    logits = torch.log(torch.tensor([[0.0001, 0.30, 0.10, 0.20, 0.3999]]))
    outputs = {
        "pitch_logits": logits.clone(),
        "yaw_logits": logits.clone(),
        "button_logits": torch.zeros(1, 12),
        "weapon_logits": torch.zeros(1, 6),
    }
    greedy = decode_eval_action(outputs)
    assert int(greedy["yaw_bin"]) == 4
    ev = decode_eval_action(
        outputs, aim_mode="expected", pitch_centers=centers, yaw_centers=centers
    )
    expected_angle = float(torch.softmax(logits, -1) @ centers)
    nearest = int((centers - expected_angle).abs().argmin())
    assert int(ev["yaw_bin"]) == nearest == 3 and int(ev["pitch_bin"]) == nearest
    # Buttons and fire are unchanged by the aim mode.
    assert torch.equal(ev["buttons"], greedy["buttons"])
    with pytest.raises(ValueError):
        decode_eval_action(outputs, aim_mode="expected")
    with pytest.raises(ValueError):
        decode_eval_action(
            outputs, aim_mode="mean", pitch_centers=centers, yaw_centers=centers
        )


def test_dagger_update_on_fixed_chunks_trains_without_persisting(tmp_path: Path) -> None:
    """`dagger_update(chunks=..., persist=False)` trains on the given list only and writes no replay."""
    from cs2rl.live.dagger import LiveDAggerConfig, LiveDAggerTrainer
    from cs2rl.live.x11_bridge import X11BridgeConfig

    torch.manual_seed(0)
    h, w = 28, 28
    policy = VisualActionPolicy(
        VisualActionPolicyConfig(
            backbone="dinov2_s",
            pretrained=False,
            img_height=h,
            img_width=w,
            spatial_pool_h=2,
            spatial_pool_w=2,
            d_model=64,
            n_heads=4,
            n_layers=1,
            use_spatial_aim_readout=False,
            use_aux_heads=False,
            freeze_backbone=False,
            disable_prev_action=True,
        )
    )

    class _DummyBridge:
        cfg = X11BridgeConfig(target_width=w, target_height=h)

        def capture_rgb(self) -> np.ndarray:
            return np.zeros((h, w, 3), dtype=np.uint8)

        def apply_action(self, **kwargs: Any) -> None:
            pass

        def release_all_inputs(self) -> None:
            pass

        def close(self) -> None:
            pass

    class _DummyServer:
        def health(self) -> dict[str, Any]:
            return {"ok": True, "human_players": 1}

        def send_command(self, cmd: str) -> None:
            pass

    env = LiveCS2Env(
        LiveCS2EnvConfig(use_combat_scenarios=False),
        server_client=_DummyServer(),  # type: ignore[arg-type]
        client_bridge=_DummyBridge(),  # type: ignore[arg-type]
    )
    store_dir = tmp_path / "store"
    trainer = LiveDAggerTrainer(
        VectorizedLiveCS2Env([env]),
        LiveDAggerConfig(
            output_dir=str(tmp_path / "run"),
            context_len=2,
            chunk_len=4,
            minibatch_chunks=4,
            dagger_epochs=10,
            lr=3e-3,
            freeze_backbone=False,
            compile_backbone=False,
            precision="fp32",
            replay_persist=True,
            replay_persist_dir=str(store_dir),
            aux_heatmap_weight=0.0,
            aim_novis_weight=1.0,
            select_best_by_in_run_eval=False,
        ),
        policy=policy,
        device="cpu",
    )
    vis_on = LiveVisibilityTargets(
        heatmap=np.zeros((2, 2), dtype=np.float32),
        enemy_los=True,
        crosshair_on_enemy=False,
        target_delta_pitch=0.0,
        target_delta_yaw=0.0,
        target_dx_norm=0.0,
        target_dy_norm=0.0,
        nearest_visible_dist=500.0,
        visible_enemy_count=1,
    )
    buf = trainer.buffers[0]
    for rep in range(4):
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[(rep % 2) * 14 : (rep % 2) * 14 + 14, :, :] = 255
        act = {
            "pitch_bin": 24 + 16 * (rep % 2),
            "yaw_bin": 32,
            "delta_pitch": 0.0,
            "delta_yaw": 0.0,
            "buttons": np.zeros((12,), dtype=np.float32),
            "weapon_class": 0,
        }
        for step in range(4):
            buf.add(
                obs={"rgb": img},
                teacher_action=act,
                prev_action=None,
                vis_targets=vis_on,
                done=(step == 3),
                episode_start=(step == 0),
                used_teacher=True,
            )
    chunks = [
        trainer._extract_chunk_dict(buf, c, s, e) for c, s, e in buf.build_context_chunks(4, 2)
    ]
    assert len(chunks) == 4
    # The fixed list is the whole training set: emptying the buffer must not matter.
    buf.reset()
    before = trainer.update_idx
    stats = trainer.dagger_update(chunks=chunks[:2], persist=False)
    assert trainer.update_idx == before + 1
    assert np.isfinite(stats["total_loss"]) and stats["total_loss"] > 0.0
    assert not list(store_dir.glob("chunk_*.npz"))
    # The default path still persists what it trained on.
    trainer.dagger_update(chunks=chunks[2:])
    assert len(list(store_dir.glob("chunk_*.npz"))) == 2


def test_eval_aim_behaviour_turn_toward_ang_red_and_ttfs(tmp_path: Path, monkeypatch: Any) -> None:
    """Enemy 10 deg off to one side, the policy turns 5 deg toward it and shoots on its 3rd step."""
    import cs2rl.live.live_env as live_env_mod

    def _fake_vis(*_a: Any, **_k: Any) -> LiveVisibilityTargets:
        return LiveVisibilityTargets(
            heatmap=np.zeros((18, 32), dtype=np.float32),
            enemy_los=True,
            crosshair_on_enemy=False,
            target_delta_pitch=0.0,
            target_delta_yaw=10.0,
            target_dx_norm=0.0,
            target_dy_norm=0.0,
            nearest_visible_dist=500.0,
            visible_enemy_count=1,
        )

    monkeypatch.setattr(live_env_mod, "project_visible_enemies", _fake_vis)
    trainer = _parity_trainer(tmp_path, steps_per_round=200, max_episode_steps=6)
    yaw_c = np.asarray(trainer.action_space.yaw_centers)
    pitch_c = np.asarray(trainer.action_space.pitch_centers)
    toward_bin = int(np.argmin(np.abs(yaw_c - 5.0)))
    zero_pitch = int(np.argmin(np.abs(pitch_c)))
    real_act = trainer._act_batched
    calls = {"n": 0}

    def _act(*a: Any, **k: Any) -> Any:
        actions, glp, cached, hidden = real_act(*a, **k)
        for act in actions:
            act["yaw_bin"] = toward_bin
            act["pitch_bin"] = zero_pitch
            act["buttons"] = np.zeros((12,), dtype=np.float32)
            if calls["n"] >= 2:
                act["buttons"][7] = 1.0
        calls["n"] += 1
        return actions, glp, cached, hidden

    trainer._act_batched = _act  # type: ignore[method-assign]
    scs = resolve_scenarios(FAST_EVAL_SCENARIO_NAMES)[:1]
    ev = trainer.evaluate_fast_slice(scenarios=scs, repeats=1, host_timescale=1.0)
    assert ev["turn_toward_enemy_frac"] == 1.0
    expected_red = 1.0 - abs(10.0 - float(yaw_c[toward_bin])) / 10.0
    assert ev["ang_red_vis"] == pytest.approx(expected_red, abs=1e-6)
    assert ev["ttfs_steps"] == [2]
    # Fire sent on every step from the third (the scenario's own step limit sets the length).
    n = int(ev["total_steps"])
    assert n > 2 and ev["fire_rate_vis"] == pytest.approx((n - 2) / n)
    assert ev["vis_episodes_no_shot"] == 0


def test_jpeg_round_trip_none_is_identity_and_quality_changes_frames() -> None:
    from cs2rl.live.ppo import jpeg_round_trip

    rng = np.random.default_rng(0)
    frame = rng.integers(0, 256, size=(252, 448, 3), dtype=np.uint8)
    assert jpeg_round_trip(frame, None) is frame  # untouched: same object, no copy, no codec
    out = jpeg_round_trip(frame, 50)
    assert out.shape == frame.shape and out.dtype == np.uint8
    assert not np.array_equal(out, frame)
    smooth = np.tile(np.linspace(0, 255, 448, dtype=np.uint8)[None, :, None], (252, 1, 3))
    assert np.abs(jpeg_round_trip(smooth, 50).astype(int) - smooth.astype(int)).mean() < 3.0
    assert OnlinePPOConfig().eval_jpeg_quality is None


def test_dagger_obs_jpeg_quality_applies_to_student_input_and_stored_frames(tmp_path, monkeypatch) -> None:
    import cs2rl.live.dagger as dagger_mod

    seen: list[int | None] = []

    def _marker(rgb: np.ndarray, quality: int | None) -> np.ndarray:
        seen.append(quality)
        return np.full_like(rgb, 3)

    monkeypatch.setattr(dagger_mod, "jpeg_round_trip", _marker)
    env = LiveCS2Env(
        LiveCS2EnvConfig(step_hz=16.0, pace_realtime=False, max_episode_steps=16),
        server_client=_FakeServerBridge(steps_per_round=6),  # type: ignore[arg-type]
        client_bridge=MockClientBridge(height=252, width=448),
    )
    policy = VisualActionPolicy(
        VisualActionPolicyConfig(backbone="dinov2_s", pretrained=False, d_model=64, n_layers=1, n_heads=4,
                                 freeze_backbone=True)
    )
    trainer = LiveDAggerTrainer(
        env,
        LiveDAggerConfig(output_dir=str(tmp_path / "jpeg"), total_updates=1, rollout_steps=8, context_len=4,
                         chunk_len=4, freeze_backbone=True, cache_backbone_tokens=False, precision="fp32",
                         obs_jpeg_quality=50),
        policy=policy,
        device="cpu",
    )
    trainer.collect_rollout()
    buf = trainer.buffers[0]
    assert buf.size == 8
    assert seen and set(seen) == {50}
    assert (buf.rgb[: buf.size] == 3).all()


def test_disk_chunk_store_skips_and_counts_unreadable_chunks(tmp_path, caplog) -> None:
    from cs2rl.live.dagger import DiskChunkStore

    store = DiskChunkStore(tmp_path / "store")
    for i in range(3):
        store.add({"x": np.full((4, 4), i, dtype=np.float32)}, has_vis=True, update_idx=0)
    bad = store.vis_paths[1]
    raw = bad.read_bytes()
    bad.write_bytes(raw[: len(raw) // 2])  # truncated write
    store2 = DiskChunkStore(tmp_path / "store")
    with caplog.at_level("WARNING"):
        out = store2.sample(3, np.random.default_rng(0), vis_balance_prob=1.0)
    assert len(out) == 2
    assert store2.unreadable == [bad]
    assert bad not in store2.vis_paths and len(store2) == 2
    assert "unreadable chunk" in caplog.text
    assert len(store2.sample(3, np.random.default_rng(1), vis_balance_prob=1.0)) == 2


def test_default_worker_specs_skips_listed_workers(monkeypatch) -> None:
    from cs2rl.live.vec_live_env import default_worker_specs

    monkeypatch.setenv("CS2RL_SKIP_WORKERS", "1")
    specs = default_worker_specs(3)
    assert [s.worker_id for s in specs] == [0, 2, 3]
    assert [s.server_url for s in specs] == [f"http://127.0.0.1:{27099 + i}" for i in (0, 2, 3)]
    assert [s.display for s in specs] == [":10", ":12", ":13"]
    monkeypatch.delenv("CS2RL_SKIP_WORKERS")
    assert [s.worker_id for s in default_worker_specs(3)] == [0, 1, 2]


def test_dagger_chunks_carry_per_player_ground_truth(tmp_path) -> None:
    from cs2rl.live.protocol import GT_MAX_OTHERS, GT_PLAYER_FIELDS

    env = LiveCS2Env(
        LiveCS2EnvConfig(step_hz=16.0, pace_realtime=False, max_episode_steps=16),
        server_client=_FakeServerBridge(steps_per_round=6),  # type: ignore[arg-type]
        client_bridge=MockClientBridge(height=252, width=448),
    )
    policy = VisualActionPolicy(
        VisualActionPolicyConfig(backbone="dinov2_s", pretrained=False, d_model=64, n_layers=1, n_heads=4,
                                 freeze_backbone=True)
    )
    trainer = LiveDAggerTrainer(
        env,
        LiveDAggerConfig(output_dir=str(tmp_path / "gt"), total_updates=1, rollout_steps=8, context_len=4,
                         chunk_len=4, freeze_backbone=True, cache_backbone_tokens=False, precision="fp32"),
        policy=policy,
        device="cpu",
    )
    trainer.collect_rollout()
    buf = trainer.buffers[0]
    assert buf.gt_players.shape[1:] == (GT_MAX_OTHERS, len(GT_PLAYER_FIELDS))
    valid = buf.gt_players[: buf.size, :, GT_PLAYER_FIELDS.index("valid")]
    assert (valid.sum(axis=1) > 0).all()  # every step has the other players' rows
    ch = trainer._extract_chunk_dict(buf, 0, 0, 4)
    assert ch["gt_players"].shape == (4, GT_MAX_OTHERS, len(GT_PLAYER_FIELDS)) and ch["gt_ego"].shape == (4, 3)


def test_live_env_game_log_records_whole_episodes_with_snapshots_and_video(tmp_path) -> None:
    import av

    from cs2rl.live.game_log import read_episode

    class _VisibleFakeServer(_FakeServerBridge):
        def get_state(self, *, drain: bool = True) -> LiveServerSnapshot:
            self.tick += 4
            self.step_in_round += 1
            return _make_vis_snapshot(enemies=[{"pos_x": 400.0, "pos_y": 0.0, "pos_z": 0.0, "spotted": True, "spotted_by_slots": (0,)}])

    env = LiveCS2Env(
        LiveCS2EnvConfig(step_hz=16.0, pace_realtime=False, max_episode_steps=5, game_log_dir=str(tmp_path / "log")),
        server_client=_VisibleFakeServer(),  # type: ignore[arg-type]
        client_bridge=MockClientBridge(height=252, width=448),
    )
    _, info0 = env.reset()
    act = {"delta_pitch": 1.5, "delta_yaw": -2.0, "buttons": np.zeros(12, dtype=np.float32), "weapon_class": 0}
    steps = 0
    done = False
    while not done:
        _, _, term, trunc, info = env.step(act)
        steps += 1
        done = term or trunc
    env.close()
    (path,) = sorted((tmp_path / "log").glob("*/ep_*.jsonl.gz"))
    header, recs, footer = read_episode(path)
    assert header["ego_slot"] == info0["ego_slot"] and header["max_steps"] == 5 and header["participants"]
    assert [r["step"] for r in recs] == list(range(steps + 1)) and recs[0]["new_episode"] and not recs[1]["new_episode"]
    assert recs[0]["snapshot"] == info0["snapshot"] and recs[-1]["snapshot"] == info["snapshot"]  # full round trip
    ego0 = next(p for p in recs[0]["snapshot"].players if p.slot == header["ego_slot"])
    assert recs[1]["render_angles"] == pytest.approx([ego0.pitch + 1.5, ego0.yaw - 2.0])
    assert recs[1]["cmd"]["delta_yaw"] == -2.0 and footer["steps"] == steps + 1
    assert footer["summary"]["episode_step"] == steps
    with av.open(str(path.with_name(header["video"]))) as c:
        assert sum(1 for _ in c.decode(video=0)) == steps + 1
    assert [r["frame"] for r in recs] == list(range(steps + 1))
