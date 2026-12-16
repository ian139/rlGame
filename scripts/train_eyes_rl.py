"""Two-stage Eyes + Brain Visual RL trainer on Apple Silicon M5 Ultra (Metal + MPS).

Stage 1 (Online DAgger):
  Rolls out `EyesBrainPolicy` (frozen `gate_mix_s0` DINOv2-S Eyes + 256-d GRU Brain)
  across 16 parallel 3D Metal Dust II cover duels and distills `scripted_action_arrays`
  online with decaying beta-mixing to eliminate visual domain shift & covariate shift.

Stage 2 (Online PPO):
  Starts from the Stage 1 DAgger checkpoint and optimizes true round wins + damage
  differential directly via GAE-PPO with a light decaying KL anchor to Stage 1,
  pushing purely pixel-driven performance past the scripted teacher.
"""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from cs2rl.data.schema import NUM_BUTTONS
from cs2rl.live.scenarios import CombatScenario
from cs2rl.sim.env import GF, PF, TEAM_NAME, FastSimConfig, FastSimVecEnv
from cs2rl.sim.scripted_teacher import ScriptedTeacherConfig, scripted_action
from cs2rl.strikebench.agents import create_agent
from cs2rl.strikebench.eyes_policy import (
    ACTIVE_BUTTON_INDICES,
    DET_FEAT_DIM,
    MAX_PITCH_STEP_DEG,
    MAX_YAW_STEP_DEG,
    NUM_ACTIVE_BUTTONS,
    PREV_ACT_DIM,
    EyesBrainPolicy,
    EyesRLAgent,
    FrozenEyesEncoder,
    decode_policy_to_env_action,
)
from cs2rl.strikebench.metal_renderer import MetalPOVRenderer, MetalRendererConfig
from cs2rl.strikebench.perception_probe import DEFAULT_GATE_MIX_CKPT
from cs2rl.strikebench.runner import run_round
from cs2rl.strikebench.scenarios import resolve_strikebench_scenarios


def build_balanced_1v1_scenarios() -> tuple[CombatScenario, ...]:
    """Return all 3 cover-verified 1v1 Dust II scenarios with both T and CT as ego."""
    base = resolve_strikebench_scenarios(["sb_1v1_a_long", "sb_1v1_mid", "sb_1v1_b_site"])
    out: list[CombatScenario] = []
    for sc in base:
        out.append(sc)
        out.append(
            CombatScenario(
                name=f"{sc.name}_ct",
                kind=sc.kind,
                map_name=sc.map_name,
                ego_team="CT",
                spawns=sc.spawns,
                max_steps=sc.max_steps,
            )
        )
    return tuple(out)


def _teacher_actions_ego(
    env: FastSimVecEnv,
    cfg: ScriptedTeacherConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute vectorized `(d_yaw (B,), d_pitch (B,), buttons (B, 12))` from scripted teacher for slot 0."""
    act = scripted_action(env, cfg=cfg)
    return (
        np.asarray(act["delta_yaw"], dtype=np.float32),
        np.asarray(act["delta_pitch"], dtype=np.float32),
        np.asarray(act["buttons"], dtype=np.float32),
    )


def _extract_active_btns(btns_12: np.ndarray) -> np.ndarray:
    return np.stack([btns_12[:, idx] for idx in ACTIVE_BUTTON_INDICES], axis=-1).astype(np.float32)


def _save_ckpt(path: Path, brain: EyesBrainPolicy, eyes_ckpt: str, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "brain": {k: v.detach().cpu() for k, v in brain.state_dict().items()},
            "eyes_ckpt": eyes_ckpt,
            "hidden_dim": brain.hidden_dim,
            "meta": meta,
        },
        path,
    )


def eval_checkpoint_1v1(
    ckpt_path: Path,
    *,
    opponent: str = "scripted_default",
    seeds: tuple[int, ...] = (0, 1, 2),
    renderer: MetalPOVRenderer | None = None,
) -> tuple[float, float]:
    """Evaluate `EyesRLAgent` in real StrikeBench 2 1v1 cover duels (`win_rate`, `mean_dmg_diff`)."""
    ag = EyesRLAgent(ckpt_path)
    opp = create_agent(opponent)
    scenarios = resolve_strikebench_scenarios(["sb_1v1_a_long", "sb_1v1_mid", "sb_1v1_b_site"])
    wins = 0
    total = 0
    dmgs: list[float] = []
    for sc in scenarios:
        for seed in seeds:
            for side in ("T", "CT"):
                t_ag, ct_ag = (ag, opp) if side == "T" else (opp, ag)
                res = run_round(
                    sc,
                    t_agent=t_ag,
                    ct_agent=ct_ag,
                    candidate_team=side,
                    seed=seed,
                    render_3d=True,
                    metal_renderer=renderer,
                    record_pov_jpegs=False,
                )
                wins += int(res.candidate_won)
                total += 1
                dmgs.append(res.candidate_damage_diff)
    return wins / max(total, 1), float(np.mean(dmgs)) if dmgs else 0.0


def run_stage1_dagger(
    eyes: FrozenEyesEncoder,
    brain: EyesBrainPolicy,
    env: FastSimVecEnv,
    renderer: MetalPOVRenderer,
    *,
    device: torch.device,
    out_dir: Path,
    iters: int = 24,
    rollout_len: int = 128,
    lr: float = 1e-3,
    seed: int = 0,
) -> Path:
    """Stage 1: Online DAgger distilling `scripted_action_arrays` onto frozen `gate_mix_s0` Eyes."""
    n_envs = env.num_envs
    rng = np.random.default_rng(seed)
    teacher_cfg = ScriptedTeacherConfig()
    opp_cfg = ScriptedTeacherConfig()
    opt = torch.optim.AdamW(brain.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(iters, 1), eta_min=1e-4)

    # Ring buffer of sequence chunks `(B_chunk, seq_len, ...)` stored on CPU
    seq_len = 32
    max_chunks = 1200  # up to 38,400 frames in replay buffer
    buf_det: list[torch.Tensor] = []
    buf_sp: list[torch.Tensor] = []
    buf_pa: list[torch.Tensor] = []
    buf_aim: list[torch.Tensor] = []
    buf_btn: list[torch.Tensor] = []

    env.reset(seed=seed)
    hidden = brain.init_hidden(n_envs, device)
    prev_act = torch.zeros(n_envs, PREV_ACT_DIM, device=device)
    ego_slots = [0] * n_envs
    d_pitch_all = np.zeros((n_envs, env.max_players), dtype=np.float32)
    d_yaw_all = np.zeros((n_envs, env.max_players), dtype=np.float32)
    btns_all = np.zeros((n_envs, env.max_players, NUM_BUTTONS), dtype=np.float32)

    best_wr = -1.0
    best_path = out_dir / "dagger_best.pt"
    t0 = time.perf_counter()
    total_frames = 0

    print(f"=== Stage 1: Online DAgger ({iters} iters x {rollout_len} steps x {n_envs} envs) ===", flush=True)
    for it in range(iters):
        beta = max(0.0, 1.0 - it / max(iters * 0.55, 1.0))
        brain.eval()

        ep_det = torch.empty((n_envs, rollout_len, DET_FEAT_DIM), dtype=torch.float32)
        ep_sp = torch.empty((n_envs, rollout_len, 384, 3, 4), dtype=torch.float32)
        ep_pa = torch.empty((n_envs, rollout_len, PREV_ACT_DIM), dtype=torch.float32)
        ep_aim = torch.empty((n_envs, rollout_len, 2), dtype=torch.float32)
        ep_btn = torch.empty((n_envs, rollout_len, NUM_ACTIVE_BUTTONS), dtype=torch.float32)

        for t in range(rollout_len):
            rgb = renderer.render_batch_ego_povs(env, ego_slots, buttons_batch=btns_all, copy=False)
            x = torch.from_numpy(rgb.copy()).permute(0, 3, 1, 2).to(device)
            with torch.no_grad():
                det, sp = eyes.extract(x)
                aim_s, btn_s, _, _, next_h = brain.sample_action(det, sp, prev_act, hidden, deterministic=True)

            # Teacher label for ego slot 0
            t_dy, t_dp, t_btns_12 = _teacher_actions_ego(env, teacher_cfg)
            t_aim_norm = np.stack(
                [
                    np.clip(t_dy / MAX_YAW_STEP_DEG, -1.0, 1.0),
                    np.clip(t_dp / MAX_PITCH_STEP_DEG, -1.0, 1.0),
                ],
                axis=-1,
            ).astype(np.float32)
            t_btn_act = _extract_active_btns(t_btns_12)

            ep_det[:, t] = det.cpu()
            ep_sp[:, t] = sp.cpu()
            ep_pa[:, t] = prev_act.cpu()
            ep_aim[:, t] = torch.from_numpy(t_aim_norm)
            ep_btn[:, t] = torch.from_numpy(t_btn_act)

            # Execute beta-mixed action (teacher with prob beta, student with prob 1 - beta)
            use_teacher = rng.random(n_envs) < beta
            s_aim_np = aim_s.cpu().numpy()
            s_btn_np = btn_s.cpu().numpy()
            d_pitch_all.fill(0.0)
            d_yaw_all.fill(0.0)
            btns_all.fill(0.0)

            exec_aim = np.where(use_teacher[:, None], t_aim_norm, s_aim_np)
            exec_btn = np.where(use_teacher[:, None], t_btn_act, s_btn_np)
            for b in range(n_envs):
                dp_e, dy_e, bt_e = decode_policy_to_env_action(exec_aim[b], exec_btn[b])
                d_pitch_all[b, 0] = dp_e
                d_yaw_all[b, 0] = dy_e
                btns_all[b, 0] = bt_e

            env.step({"delta_pitch": d_pitch_all[:, 0], "delta_yaw": d_yaw_all[:, 0], "buttons": btns_all[:, 0]})
            done_mask = np.logical_or(env.terminated, env.truncated)
            hidden = next_h
            prev_act = torch.from_numpy(np.concatenate([exec_aim, exec_btn], axis=-1)).to(device)
            if np.any(done_mask):
                d_t = torch.from_numpy((~done_mask).astype(np.float32)).to(device)
                hidden = hidden * d_t.view(1, n_envs, 1)
                prev_act = prev_act * d_t.view(n_envs, 1)

        total_frames += n_envs * rollout_len

        # Split rollout into seq_len=32 chunks and append to ring buffer
        for s0 in range(0, rollout_len, seq_len):
            s1 = s0 + seq_len
            buf_det.append(ep_det[:, s0:s1])
            buf_sp.append(ep_sp[:, s0:s1])
            buf_pa.append(ep_pa[:, s0:s1])
            buf_aim.append(ep_aim[:, s0:s1])
            buf_btn.append(ep_btn[:, s0:s1])
        while len(buf_det) * n_envs > max_chunks:
            buf_det.pop(0)
            buf_sp.pop(0)
            buf_pa.pop(0)
            buf_aim.pop(0)
            buf_btn.pop(0)

        # Train Brain on MPS from cached frozen-eyes features
        brain.train()
        all_det = torch.cat(buf_det, dim=0)
        all_sp = torch.cat(buf_sp, dim=0)
        all_pa = torch.cat(buf_pa, dim=0)
        all_aim = torch.cat(buf_aim, dim=0)
        all_btn = torch.cat(buf_btn, dim=0)
        n_seq = all_det.shape[0]
        batch_seq = min(64, n_seq)
        pos_w = torch.tensor([3.0, 1.0, 1.2, 1.2, 1.2, 1.5, 1.5], device=device)

        loss_aim_acc = 0.0
        loss_btn_acc = 0.0
        n_upd = 0
        for _ in range(4):
            perm = torch.randperm(n_seq)
            for i0 in range(0, n_seq, batch_seq):
                idx = perm[i0 : i0 + batch_seq]
                b_det = all_det[idx].to(device)
                b_sp = all_sp[idx].to(device)
                b_pa = all_pa[idx].to(device)
                b_aim = all_aim[idx].to(device)
                b_btn = all_btn[idx].to(device)

                out = brain(b_det, b_sp, b_pa)
                # Upweight aim accuracy when an enemy is detected on screen
                vis_w = 1.0 + 3.0 * (b_det[:, :, 0] > 0.25).float()
                aim_l = (F.smooth_l1_loss(out["aim_mean"], b_aim, reduction="none").mean(dim=-1) * vis_w).mean()
                btn_l = F.binary_cross_entropy_with_logits(out["btn_logits"], b_btn, pos_weight=pos_w)
                loss = 4.0 * aim_l + btn_l

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(brain.parameters(), 1.0)
                opt.step()
                loss_aim_acc += float(aim_l.item())
                loss_btn_acc += float(btn_l.item())
                n_upd += 1
        sched.step()

        if (it + 1) % 4 == 0 or it == iters - 1:
            fps = total_frames / max(time.perf_counter() - t0, 1e-3)
            tmp_ckpt = out_dir / "dagger_latest.pt"
            _save_ckpt(tmp_ckpt, brain, eyes.ckpt_path, {"stage": "dagger", "iter": it + 1, "frames": total_frames})
            wr, dmg = eval_checkpoint_1v1(tmp_ckpt, opponent="scripted_default", seeds=(0, 1, 2), renderer=renderer)
            print(
                f"  [DAgger {it+1:2d}/{iters}] frames={total_frames:6d} ({fps:5.0f} fps) beta={beta:.2f} "
                f"aim_l={loss_aim_acc/max(n_upd,1):.4f} btn_l={loss_btn_acc/max(n_upd,1):.4f} "
                f"eval_vs_scripted: win={wr*100:5.1f}% dmg={dmg:+5.1f}",
                flush=True,
            )
            if wr > best_wr:
                best_wr = wr
                _save_ckpt(best_path, brain, eyes.ckpt_path, {"stage": "dagger", "iter": it + 1, "win_rate": wr, "dmg": dmg})

    print(f"Stage 1 DAgger complete! Best win rate vs scripted_default: {best_wr*100:.1f}% -> {best_path}", flush=True)
    return best_path


def run_stage2_ppo(
    eyes: FrozenEyesEncoder,
    brain: EyesBrainPolicy,
    env: FastSimVecEnv,
    renderer: MetalPOVRenderer,
    *,
    device: torch.device,
    out_dir: Path,
    updates: int = 36,
    rollout_len: int = 128,
    lr: float = 6e-5,
    critic_warmup: int = 4,
    seed: int = 100,
) -> Path:
    """Stage 2: Online GAE-PPO with tight exploration, critic warmup, and KL anchor to Stage 1."""
    n_envs = env.num_envs
    rng = np.random.default_rng(seed)
    opp_cfg = ScriptedTeacherConfig()
    # Tighten initial Gaussian exploration std (~1.0 deg yaw, ~0.4 deg pitch) so warm-started aim stays sharp
    with torch.no_grad():
        brain.aim_log_std.copy_(torch.tensor([-3.2, -3.5], device=device))

    ref_brain = copy.deepcopy(brain).to(device).eval()
    for p in ref_brain.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(
        [
            {"params": [p for n, p in brain.named_parameters() if "value_head" not in n], "lr": lr},
            {"params": list(brain.value_head.parameters()), "lr": 5e-4},
        ],
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(updates, 1), eta_min=1e-5)

    env.reset(seed=seed)
    hidden = brain.init_hidden(n_envs, device)
    prev_act = torch.zeros(n_envs, PREV_ACT_DIM, device=device)
    ego_slots = [0] * n_envs
    d_pitch_all = np.zeros((n_envs, env.max_players), dtype=np.float32)
    d_yaw_all = np.zeros((n_envs, env.max_players), dtype=np.float32)
    btns_all = np.zeros((n_envs, env.max_players, NUM_BUTTONS), dtype=np.float32)

    best_wr = -1.0
    best_dmg = -1e9
    best_path = out_dir / "ppo_best.pt"
    t0 = time.perf_counter()
    total_steps = 0
    gamma, lam = 0.99, 0.95
    clip_eps = 0.15

    print(f"\n=== Stage 2: Online PPO ({updates} updates x {rollout_len} steps x {n_envs} envs, critic_warmup={critic_warmup}) ===", flush=True)
    for upd in range(updates):
        kl_coef = max(0.03, 0.15 * (1.0 - upd / max(updates, 1)))
        brain.eval()

        b_det = torch.empty((n_envs, rollout_len, DET_FEAT_DIM), dtype=torch.float32)
        b_sp = torch.empty((n_envs, rollout_len, 384, 3, 4), dtype=torch.float32)
        b_pa = torch.empty((n_envs, rollout_len, PREV_ACT_DIM), dtype=torch.float32)
        b_aim = torch.empty((n_envs, rollout_len, 2), dtype=torch.float32)
        b_btn = torch.empty((n_envs, rollout_len, NUM_ACTIVE_BUTTONS), dtype=torch.float32)
        b_logp = torch.empty((n_envs, rollout_len), dtype=torch.float32)
        b_val = torch.empty((n_envs, rollout_len), dtype=torch.float32)
        b_rew = torch.empty((n_envs, rollout_len), dtype=torch.float32)
        b_done = torch.empty((n_envs, rollout_len), dtype=torch.float32)
        init_h = hidden.detach().cpu().clone()

        ep_wins = 0
        ep_cnt = 0

        for t in range(rollout_len):
            rgb = renderer.render_batch_ego_povs(env, ego_slots, buttons_batch=btns_all, copy=False)
            x = torch.from_numpy(rgb.copy()).permute(0, 3, 1, 2).to(device)
            with torch.no_grad():
                det, sp = eyes.extract(x)
                aim_s, btn_s, lp, val, next_h = brain.sample_action(det, sp, prev_act, hidden, deterministic=False)

            b_det[:, t] = det.cpu()
            b_sp[:, t] = sp.cpu()
            b_pa[:, t] = prev_act.cpu()
            b_aim[:, t] = aim_s.cpu()
            b_btn[:, t] = btn_s.cpu()
            b_logp[:, t] = lp.cpu()
            b_val[:, t] = val.cpu()

            s_aim_np = aim_s.cpu().numpy()
            s_btn_np = btn_s.cpu().numpy()
            d_pitch_all.fill(0.0)
            d_yaw_all.fill(0.0)
            btns_all.fill(0.0)
            for b in range(n_envs):
                dp_e, dy_e, bt_e = decode_policy_to_env_action(s_aim_np[b], s_btn_np[b])
                d_pitch_all[b, 0] = dp_e
                d_yaw_all[b, 0] = dy_e
                btns_all[b, 0] = bt_e

            ego_team_before = [TEAM_NAME.get(int(env.players[b, 0, PF["team"]]), "T") for b in range(n_envs)]
            env.step({"delta_pitch": d_pitch_all[:, 0], "delta_yaw": d_yaw_all[:, 0], "buttons": btns_all[:, 0]})
            done_mask = np.logical_or(env.terminated, env.truncated)

            # Compute dense + terminal rewards from exact simulator events (safe under auto_reset=True)
            rew_np = np.zeros(n_envs, dtype=np.float32)
            for b in range(n_envs):
                et = ego_team_before[b]
                won_by_ev = False
                lost_by_ev = False
                for ev in env.events_as_dicts(b):
                    kind = ev["event"]
                    if kind == "player_hurt":
                        dmg = float(ev.get("dmg_health", 0.0))
                        at = TEAM_NAME.get(int(ev.get("attacker_team", 0)), "")
                        vt = TEAM_NAME.get(int(ev.get("victim_team", 0)), "")
                        if at == et and vt != et:
                            rew_np[b] += 0.02 * dmg
                        elif vt == et and at != et:
                            rew_np[b] -= 0.015 * dmg
                    elif kind == "player_death":
                        vt = TEAM_NAME.get(int(ev.get("victim_team", 0)), "")
                        if vt and vt != et:
                            won_by_ev = True
                        elif vt == et:
                            lost_by_ev = True
                    elif kind == "bomb_exploded":
                        won_by_ev = won_by_ev or (et == "T")
                        lost_by_ev = lost_by_ev or (et == "CT")
                    elif kind == "bomb_defused":
                        won_by_ev = won_by_ev or (et == "CT")
                        lost_by_ev = lost_by_ev or (et == "T")
                if done_mask[b]:
                    ep_cnt += 1
                    if won_by_ev and not lost_by_ev:
                        rew_np[b] += 2.5
                        ep_wins += 1
                    elif lost_by_ev:
                        rew_np[b] -= 1.5
                    elif et == "CT":
                        # Time expired favors CT
                        rew_np[b] += 1.0
                        ep_wins += 1
                    else:
                        rew_np[b] -= 1.0

            b_rew[:, t] = torch.from_numpy(rew_np)
            b_done[:, t] = torch.from_numpy(done_mask.astype(np.float32))
            hidden = next_h
            prev_act = torch.cat([aim_s, btn_s], dim=-1)
            if np.any(done_mask):
                d_t = torch.from_numpy((~done_mask).astype(np.float32)).to(device)
                hidden = hidden * d_t.view(1, n_envs, 1)
                prev_act = prev_act * d_t.view(n_envs, 1)

        total_steps += n_envs * rollout_len

        # Bootstrap last value for GAE
        with torch.no_grad():
            rgb = renderer.render_batch_ego_povs(env, ego_slots, buttons_batch=btns_all, copy=False)
            x = torch.from_numpy(rgb.copy()).permute(0, 3, 1, 2).to(device)
            det_last, sp_last = eyes.extract(x)
            last_val = brain(det_last, sp_last, prev_act, hidden)["value"].cpu()

        adv = torch.zeros((n_envs, rollout_len), dtype=torch.float32)
        last_gae = torch.zeros(n_envs, dtype=torch.float32)
        for t in reversed(range(rollout_len)):
            nxt_v = last_val if t == rollout_len - 1 else b_val[:, t + 1]
            not_done = 1.0 - b_done[:, t]
            delta = b_rew[:, t] + gamma * nxt_v * not_done - b_val[:, t]
            last_gae = delta + gamma * lam * not_done * last_gae
            adv[:, t] = last_gae
        ret = adv + b_val
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)

        # PPO update on MPS (fast because frozen-eyes features are cached!)
        brain.train()
        d_det = b_det.to(device)
        d_sp = b_sp.to(device)
        d_pa = b_pa.to(device)
        d_aim = b_aim.to(device)
        d_btn = b_btn.to(device)
        d_old_lp = b_logp.to(device)
        d_adv = adv.to(device)
        d_ret = ret.to(device)
        d_h0 = init_h.to(device)

        with torch.no_grad():
            ref_out = ref_brain(d_det, d_sp, d_pa, d_h0)

        for _ in range(4):
            new_lp, ent, new_val = brain.evaluate_actions(d_det, d_sp, d_pa, d_h0, d_aim, d_btn)
            ratio = torch.exp((new_lp - d_old_lp).clamp(-4.0, 4.0))
            surr1 = ratio * d_adv
            surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * d_adv
            pg_loss = -torch.min(surr1, surr2).mean()
            v_loss = 0.5 * F.smooth_l1_loss(new_val, d_ret)
            ent_bonus = ent.mean()

            # Light KL anchor to DAgger reference so navigation stays crisp
            cur_out = brain(d_det, d_sp, d_pa, d_h0)
            kl_aim = F.mse_loss(cur_out["aim_mean"], ref_out["aim_mean"])
            kl_btn = F.mse_loss(torch.sigmoid(cur_out["btn_logits"]), torch.sigmoid(ref_out["btn_logits"]))
            if upd < critic_warmup:
                loss = 0.5 * v_loss
            else:
                loss = pg_loss + 0.5 * v_loss - 0.001 * ent_bonus + kl_coef * (kl_aim + kl_btn)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(brain.parameters(), 0.5)
            opt.step()
        sched.step()

        if (upd + 1) % 6 == 0 or upd == updates - 1:
            fps = total_steps / max(time.perf_counter() - t0, 1e-3)
            tmp_ckpt = out_dir / "ppo_latest.pt"
            _save_ckpt(tmp_ckpt, brain, eyes.ckpt_path, {"stage": "ppo", "upd": upd + 1, "steps": total_steps})
            wr, dmg = eval_checkpoint_1v1(tmp_ckpt, opponent="scripted_default", seeds=(0, 1, 2), renderer=renderer)
            tr_wr = ep_wins / max(ep_cnt, 1) * 100.0
            print(
                f"  [PPO {upd+1:2d}/{updates}] steps={total_steps:6d} ({fps:5.0f} fps) "
                f"rollout_win={tr_wr:4.1f}% eval_vs_scripted: win={wr*100:5.1f}% dmg={dmg:+5.1f}",
                flush=True,
            )
            if (wr, dmg) > (best_wr, best_dmg):
                best_wr, best_dmg = wr, dmg
                _save_ckpt(best_path, brain, eyes.ckpt_path, {"stage": "ppo", "upd": upd + 1, "win_rate": wr, "dmg": dmg})

    print(f"Stage 2 PPO complete! Best win rate vs scripted_default: {best_wr*100:.1f}% -> {best_path}", flush=True)
    return best_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Two-stage Eyes+Brain Visual RL trainer on M5 Ultra")
    ap.add_argument("--num-envs", type=int, default=16)
    ap.add_argument("--dagger-iters", type=int, default=24)
    ap.add_argument("--ppo-updates", type=int, default=48)
    ap.add_argument("--out-dir", type=str, default="outputs/eyes_rl")
    ap.add_argument("--eyes-ckpt", type=str, default=DEFAULT_GATE_MIX_CKPT)
    ap.add_argument("--skip-dagger", action="store_true")
    ap.add_argument("--skip-ppo", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device} | num_envs={args.num_envs} | eyes={args.eyes_ckpt}", flush=True)

    eyes = FrozenEyesEncoder(args.eyes_ckpt).to(device).eval()
    brain = EyesBrainPolicy(hidden_dim=256).to(device)

    scenarios = build_balanced_1v1_scenarios()
    env = FastSimVecEnv(
        FastSimConfig(
            num_envs=args.num_envs,
            scenarios=scenarios,
            seed=0,
            obs_mode="legal",
            terminate_on_ego_death=False,
            auto_reset=True,
            params={("sim", "bomb"): 1.0, ("sim", "obs_bomb"): 1.0, ("sim", "route_cache"): 1.0},
        )
    )
    env.set_controlled_slots([0])
    renderer = MetalPOVRenderer(
        MetalRendererConfig(width=eyes.img_width, height=eyes.img_height, max_views=max(16, args.num_envs), shadows=True)
    )

    try:
        dagger_ckpt = out_dir / "dagger_best.pt"
        if not args.skip_dagger:
            dagger_ckpt = run_stage1_dagger(
                eyes, brain, env, renderer, device=device, out_dir=out_dir, iters=args.dagger_iters
            )
        if not args.skip_ppo:
            init_ckpt = out_dir / "dagger_latest.pt" if (out_dir / "dagger_latest.pt").is_file() else dagger_ckpt
            if init_ckpt.is_file():
                ck = torch.load(init_ckpt, map_location="cpu", weights_only=False)
                brain.load_state_dict(ck["brain"], strict=True)
                print(f"Loaded Stage 1 checkpoint {init_ckpt} for Stage 2 PPO.", flush=True)
            run_stage2_ppo(
                eyes, brain, env, renderer, device=device, out_dir=out_dir, updates=args.ppo_updates
            )
    finally:
        renderer.close()


if __name__ == "__main__":
    main()
