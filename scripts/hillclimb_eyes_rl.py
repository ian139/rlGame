"""Autonomous Multi-Stage Eyes-RL V2 Hillclimber on Apple Silicon M5 Ultra.

Stages:
  Stage A (AK/M4 Spray & Counter-Strafe Mastery):
    Dedicated high-tempo Dust II AK-47 / M4A4 combat drills so the policy masters
    sub-degree pixel flicks, counter-strafing, and live recoil pull-down.
  Stage B (Scaled 1v1 Cover Duels Online DAgger):
    Mixed curriculum (75% official 1v1 cover duels + 25% AK/M4 spray drills) over
    160k-200k online 3D Metal frames with Legal Self-HUD + 4x6 spatial context.
  Stage C (Active-Opponent Online PPO):
    Trains against active scripted/aggressive opponents with zero CT time-camping
    reward, critic warmup, tight Gaussian exploration, and KL anchor to Stage B.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from cs2rl.data.schema import NUM_BUTTONS
from cs2rl.live.scenarios import CombatScenario, SpawnPoint
from cs2rl.sim.env import PF, TEAM_NAME, FastSimConfig, FastSimVecEnv
from cs2rl.sim.nav import get_navigator
from cs2rl.sim.scripted_teacher import ScriptedTeacherConfig, scripted_action, scripted_action_arrays
from cs2rl.strikebench.agents import create_agent
from cs2rl.strikebench.elo import compute_bradley_terry_elo
from cs2rl.strikebench.eyes_policy import (
    ACTIVE_BUTTON_INDICES,
    DET_FEAT_DIM,
    MAX_PITCH_STEP_DEG,
    MAX_YAW_STEP_DEG,
    NUM_ACTIVE_BUTTONS,
    PREV_ACT_DIM,
    SELF_HUD_DIM,
    SPATIAL_H,
    SPATIAL_W,
    EyesBrainPolicy,
    EyesRLAgent,
    FrozenEyesEncoder,
    decode_policy_to_env_action,
    extract_legal_self_hud_batch,
)
from cs2rl.strikebench.metal_renderer import MetalPOVRenderer, MetalRendererConfig, get_metal_renderer
from cs2rl.strikebench.perception_probe import DEFAULT_GATE_MIX_CKPT
from cs2rl.strikebench.runner import run_round
from cs2rl.strikebench.scenarios import resolve_strikebench_scenarios
from cs2rl.strikebench.video import render_replay_videos


def build_ak_m4_spray_scenarios() -> tuple[CombatScenario, ...]:
    """Build 8 high-tempo AK-47 / M4A4 spray & counter-strafe drill scenarios on Dust II."""
    base_duels = [
        # 1. A Long mid-range AK vs M4 duel (~18m, immediate engagement)
        (
            "drill_a_long_spray",
            SpawnPoint(team="T", pos=(1280.0, 920.0, 0.0), yaw=90.0, pitch=0.0, weapon="weapon_ak47"),
            SpawnPoint(team="CT", pos=(1360.0, 1700.0, 0.0), yaw=-95.0, pitch=0.0, weapon="weapon_m4a1"),
        ),
        # 2. Catwalk / A Short close-range spray duel (~11m)
        (
            "drill_cat_close_spray",
            SpawnPoint(team="T", pos=(336.0, 1648.0, 24.0), yaw=75.0, pitch=0.0, weapon="weapon_ak47"),
            SpawnPoint(team="CT", pos=(464.0, 2096.0, 96.0), yaw=-105.0, pitch=0.0, weapon="weapon_m4a1_silencer"),
        ),
        # 3. Mid long-range burst/spray duel (~22m)
        (
            "drill_mid_burst",
            SpawnPoint(team="T", pos=(-368.0, 1280.0, -124.0), yaw=92.0, pitch=0.0, weapon="weapon_ak47"),
            SpawnPoint(team="CT", pos=(-410.0, 2120.0, -124.0), yaw=-88.0, pitch=0.0, weapon="weapon_m4a1"),
        ),
        # 4. B Site close-mid strafe & spray duel (~13m)
        (
            "drill_b_site_spray",
            SpawnPoint(team="T", pos=(-1820.0, 1820.0, 0.0), yaw=78.0, pitch=0.0, weapon="weapon_ak47"),
            SpawnPoint(team="CT", pos=(-1620.0, 2360.0, 0.0), yaw=-108.0, pitch=0.0, weapon="weapon_m4a1"),
        ),
    ]
    out: list[CombatScenario] = []
    for name, sp_t, sp_ct in base_duels:
        out.append(
            CombatScenario(
                name=f"{name}_t",
                kind="1v1",
                map_name="de_dust2",
                ego_team="T",
                spawns=(sp_t, sp_ct),
                max_steps=192,  # 12s crisp gunfight drills
            )
        )
        out.append(
            CombatScenario(
                name=f"{name}_ct",
                kind="1v1",
                map_name="de_dust2",
                ego_team="CT",
                spawns=(sp_t, sp_ct),
                max_steps=192,
            )
        )
    return tuple(out)


def build_cover_1v1_scenarios() -> tuple[CombatScenario, ...]:
    """Official cover-verified 1v1 Dust II scenarios with both T and CT as ego."""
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


def _extract_active_btns(btns_12: np.ndarray) -> np.ndarray:
    return np.stack([btns_12[:, idx] for idx in ACTIVE_BUTTON_INDICES], axis=-1).astype(np.float32)


def _save_ckpt(path: Path, brain: EyesBrainPolicy, eyes_ckpt: str, meta: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "brain": {k: v.detach().cpu() for k, v in brain.state_dict().items()},
            "eyes_ckpt": eyes_ckpt,
            "hidden_dim": brain.hidden_dim,
            "use_hud": brain.use_hud,
            "spatial_hw": brain.spatial_hw,
            "meta": meta,
        },
        path,
    )


def fast_eval_1v1(
    ckpt_path: Path,
    eyes: FrozenEyesEncoder,
    renderer: MetalPOVRenderer,
    *,
    opponents: tuple[str, ...] = ("scripted_default", "aggressive"),
    seeds: tuple[int, ...] = (0, 1),
) -> dict[str, tuple[float, float]]:
    """Fast in-memory eval reusing `eyes` + `renderer` (~4s per 12-round opponent)."""
    ag = EyesRLAgent(ckpt_path, eyes_encoder=eyes)
    scenarios = resolve_strikebench_scenarios(["sb_1v1_a_long", "sb_1v1_mid", "sb_1v1_b_site"])
    results: dict[str, tuple[float, float]] = {}
    for opp_name in opponents:
        opp = create_agent(opp_name)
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
        results[opp_name] = (wins / max(total, 1), float(np.mean(dmgs)) if dmgs else 0.0)
    return results


def _opponent_active_actions(
    env: FastSimVecEnv,
    cfg: ScriptedTeacherConfig,
    nav: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute active navmesh-routed scripted actions for opponent slot 1."""
    b = env.num_envs
    swapped = env.players.copy()
    swapped[:, 0], swapped[:, 1] = env.players[:, 1].copy(), env.players[:, 0].copy()
    los_raw = swapped[:, 0, PF["los_mask"]].astype(np.int64)
    bit0 = (los_raw >> 0) & 1
    bit1 = (los_raw >> 1) & 1
    los_swapped = (los_raw & ~3) | (bit1 << 0) | (bit0 << 1)

    wp = np.zeros((b, 3), dtype=np.float32)
    look = np.zeros((b, 3), dtype=np.float32)
    aim = np.zeros((b, env.max_players, 3), dtype=np.float32)
    for i in range(b):
        src = (
            float(swapped[i, 0, PF["pos"]]),
            float(swapped[i, 0, PF["pos"] + 1]),
            float(swapped[i, 0, PF["pos"] + 2]),
        )
        dst = (
            float(swapped[i, 1, PF["pos"]]),
            float(swapped[i, 1, PF["pos"] + 1]),
            float(swapped[i, 1, PF["pos"] + 2]),
        )
        route = nav.route(src, dst)
        if route and len(route) >= 2:
            wp[i] = route[1]
            look[i] = route[min(2, len(route) - 1)]
        else:
            wp[i] = dst
            look[i] = dst
        aim[i, 1] = np.array([dst[0], dst[1], dst[2] + 50.0], dtype=np.float32)

    act = scripted_action_arrays(swapped, los_swapped, wp, cfg=cfg, look=look, aim=aim)
    return (
        np.asarray(act["delta_pitch"], dtype=np.float32),
        np.asarray(act["delta_yaw"], dtype=np.float32),
        np.asarray(act["buttons"], dtype=np.float32),
    )


def _write_log_records(log_path: Path | None, log_records: list[dict[str, Any]]) -> None:
    if log_path is None:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = log_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(log_records, indent=2), encoding="utf-8")
    tmp_path.replace(log_path)


def run_dagger_stage(
    stage_name: str,
    eyes: FrozenEyesEncoder,
    brain: EyesBrainPolicy,
    scenarios: tuple[CombatScenario, ...],
    renderer: MetalPOVRenderer,
    *,
    device: torch.device,
    out_dir: Path,
    num_envs: int = 16,
    iters: int = 40,
    rollout_len: int = 128,
    lr: float = 8e-4,
    beta_start: float = 1.0,
    beta_decay_frac: float = 0.5,
    eval_every: int = 10,
    seed: int = 0,
    log_records: list[dict[str, Any]],
    log_path: Path | None = None,
) -> Path:
    """Run Online DAgger on `scenarios` with Legal Self-HUD + 4x6 spatial context."""
    env = FastSimVecEnv(
        FastSimConfig(
            num_envs=num_envs,
            scenarios=scenarios,
            seed=seed,
            obs_mode="legal",
            terminate_on_ego_death=False,
            auto_reset=True,
            params={("sim", "bomb"): 1.0, ("sim", "obs_bomb"): 1.0, ("sim", "route_cache"): 1.0},
        )
    )
    env.set_controlled_slots([0])
    env.reset(seed=seed)

    rng = np.random.default_rng(seed)
    teacher_cfg = ScriptedTeacherConfig(version=5, counter_strafe=True)
    opt = torch.optim.AdamW(brain.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(iters, 1), eta_min=lr * 0.1)

    seq_len = 32
    max_chunks = 2000  # up to 64,000 frames in replay buffer
    buf_det: list[torch.Tensor] = []
    buf_sp: list[torch.Tensor] = []
    buf_hud: list[torch.Tensor] = []
    buf_pa: list[torch.Tensor] = []
    buf_aim: list[torch.Tensor] = []
    buf_btn: list[torch.Tensor] = []

    hidden = brain.init_hidden(num_envs, device)
    prev_act = torch.zeros(num_envs, PREV_ACT_DIM, device=device)
    ego_slots = [0] * num_envs
    d_pitch_all = np.zeros((num_envs, env.max_players), dtype=np.float32)
    d_yaw_all = np.zeros((num_envs, env.max_players), dtype=np.float32)
    btns_all = np.zeros((num_envs, env.max_players, NUM_BUTTONS), dtype=np.float32)

    best_score = (-1.0, -1e9)
    best_path = out_dir / f"{stage_name}_best.pt"
    latest_path = out_dir / f"{stage_name}_latest.pt"
    t0 = time.perf_counter()
    total_frames = 0

    print(
        f"\n=== {stage_name}: Online DAgger ({iters} iters x {rollout_len} steps x {num_envs} envs = {iters*rollout_len*num_envs:,} frames) ===",
        flush=True,
    )
    for it in range(iters):
        beta = max(0.0, beta_start * (1.0 - it / max(iters * beta_decay_frac, 1.0)))
        brain.eval()

        ep_det = torch.empty((num_envs, rollout_len, DET_FEAT_DIM), dtype=torch.float32)
        ep_sp = torch.empty((num_envs, rollout_len, 384, SPATIAL_H, SPATIAL_W), dtype=torch.float32)
        ep_hud = torch.empty((num_envs, rollout_len, SELF_HUD_DIM), dtype=torch.float32)
        ep_pa = torch.empty((num_envs, rollout_len, PREV_ACT_DIM), dtype=torch.float32)
        ep_aim = torch.empty((num_envs, rollout_len, 2), dtype=torch.float32)
        ep_btn = torch.empty((num_envs, rollout_len, NUM_ACTIVE_BUTTONS), dtype=torch.float32)

        for t in range(rollout_len):
            rgb = renderer.render_batch_ego_povs(env, ego_slots, buttons_batch=btns_all, copy=False)
            hud_np = extract_legal_self_hud_batch(env, slot=0)
            x = torch.from_numpy(rgb.copy()).permute(0, 3, 1, 2).to(device)
            hud_t = torch.from_numpy(hud_np).to(device)

            with torch.no_grad():
                det, sp = eyes.extract(x, spatial_hw=(SPATIAL_H, SPATIAL_W))
                aim_s, btn_s, _, _, next_h = brain.sample_action(
                    det, sp, prev_act, hidden, self_hud=hud_t, deterministic=True
                )

            act_t = scripted_action(env, cfg=teacher_cfg)
            t_dy = np.asarray(act_t["delta_yaw"], dtype=np.float32)
            t_dp = np.asarray(act_t["delta_pitch"], dtype=np.float32)
            t_btns_12 = np.asarray(act_t["buttons"], dtype=np.float32)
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
            ep_hud[:, t] = torch.from_numpy(hud_np)
            ep_pa[:, t] = prev_act.cpu()
            ep_aim[:, t] = torch.from_numpy(t_aim_norm)
            ep_btn[:, t] = torch.from_numpy(t_btn_act)

            use_teacher = rng.random(num_envs) < beta
            s_aim_np = aim_s.cpu().numpy()
            s_btn_np = btn_s.cpu().numpy()
            exec_aim = np.where(use_teacher[:, None], t_aim_norm, s_aim_np)
            exec_btn = np.where(use_teacher[:, None], t_btn_act, s_btn_np)

            d_pitch_all.fill(0.0)
            d_yaw_all.fill(0.0)
            btns_all.fill(0.0)
            for b in range(num_envs):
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
                hidden = hidden * d_t.view(1, num_envs, 1)
                prev_act = prev_act * d_t.view(num_envs, 1)

        total_frames += num_envs * rollout_len

        for s0 in range(0, rollout_len, seq_len):
            s1 = s0 + seq_len
            buf_det.append(ep_det[:, s0:s1])
            buf_sp.append(ep_sp[:, s0:s1])
            buf_hud.append(ep_hud[:, s0:s1])
            buf_pa.append(ep_pa[:, s0:s1])
            buf_aim.append(ep_aim[:, s0:s1])
            buf_btn.append(ep_btn[:, s0:s1])
        while len(buf_det) * num_envs > max_chunks:
            buf_det.pop(0)
            buf_sp.pop(0)
            buf_hud.pop(0)
            buf_pa.pop(0)
            buf_aim.pop(0)
            buf_btn.pop(0)

        brain.train()
        all_det = torch.cat(buf_det, dim=0)
        all_sp = torch.cat(buf_sp, dim=0)
        all_hud = torch.cat(buf_hud, dim=0)
        all_pa = torch.cat(buf_pa, dim=0)
        all_aim = torch.cat(buf_aim, dim=0)
        all_btn = torch.cat(buf_btn, dim=0)
        n_seq = all_det.shape[0]
        batch_seq = min(64, n_seq)
        pos_w = torch.tensor([3.5, 1.0, 1.3, 1.3, 1.3, 1.5, 1.5], device=device)

        loss_aim_acc = 0.0
        loss_btn_acc = 0.0
        n_upd = 0
        for _ in range(4):
            perm = torch.randperm(n_seq)
            for i0 in range(0, n_seq, batch_seq):
                idx = perm[i0 : i0 + batch_seq]
                b_det = all_det[idx].to(device)
                b_sp = all_sp[idx].to(device)
                b_hud = all_hud[idx].to(device)
                b_pa = all_pa[idx].to(device)
                b_aim = all_aim[idx].to(device)
                b_btn = all_btn[idx].to(device)

                out = brain(b_det, b_sp, b_pa, self_hud=b_hud)
                # Upweight aim & spray precision whenever enemy is detected OR firing
                combat_w = 1.0 + 4.0 * ((b_det[:, :, 0] > 0.20) | (b_btn[:, :, 0] > 0.5)).float()
                aim_l = (F.smooth_l1_loss(out["aim_mean"], b_aim, reduction="none").mean(dim=-1) * combat_w).mean()
                btn_l = F.binary_cross_entropy_with_logits(out["btn_logits"], b_btn, pos_weight=pos_w)
                loss = 5.0 * aim_l + btn_l

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(brain.parameters(), 1.0)
                opt.step()
                loss_aim_acc += float(aim_l.item())
                loss_btn_acc += float(btn_l.item())
                n_upd += 1
        sched.step()

        if (it + 1) % eval_every == 0 or it == iters - 1:
            fps = total_frames / max(time.perf_counter() - t0, 1e-3)
            _save_ckpt(latest_path, brain, eyes.ckpt_path, {"stage": stage_name, "iter": it + 1, "frames": total_frames})
            ev = fast_eval_1v1(latest_path, eyes, renderer, opponents=("scripted_default", "aggressive"), seeds=(0, 1))
            s_wr, s_dmg = ev["scripted_default"]
            a_wr, a_dmg = ev["aggressive"]
            mean_wr = 0.5 * (s_wr + a_wr)
            mean_dmg = 0.5 * (s_dmg + a_dmg)
            print(
                f"  [{stage_name} {it+1:3d}/{iters}] frames={total_frames:7d} ({fps:4.0f} fps) β={beta:.2f} "
                f"aim={loss_aim_acc/max(n_upd,1):.4f} btn={loss_btn_acc/max(n_upd,1):.4f} | "
                f"vs_scripted={s_wr*100:4.1f}% ({s_dmg:+5.1f}) vs_aggr={a_wr*100:4.1f}% ({a_dmg:+5.1f})",
                flush=True,
            )
            log_records.append({
                "stage": stage_name,
                "iter": it + 1,
                "total_iters": iters,
                "frames": total_frames,
                "fps": round(fps, 1),
                "beta": round(beta, 3),
                "aim_loss": round(loss_aim_acc / max(n_upd, 1), 5),
                "btn_loss": round(loss_btn_acc / max(n_upd, 1), 5),
                "vs_scripted_win": round(s_wr, 4),
                "vs_scripted_dmg": round(s_dmg, 1),
                "vs_aggressive_win": round(a_wr, 4),
                "vs_aggressive_dmg": round(a_dmg, 1),
                "elapsed_sec": round(time.perf_counter() - t0, 1),
                "timestamp": round(time.time(), 2),
            })
            _write_log_records(log_path, log_records)
            if (mean_wr, mean_dmg) > best_score:
                best_score = (mean_wr, mean_dmg)
                _save_ckpt(
                    best_path,
                    brain,
                    eyes.ckpt_path,
                    {"stage": stage_name, "iter": it + 1, "mean_wr": mean_wr, "mean_dmg": mean_dmg},
                )
    return best_path if best_path.is_file() else latest_path


def run_active_ppo_stage(
    stage_name: str,
    eyes: FrozenEyesEncoder,
    brain: EyesBrainPolicy,
    scenarios: tuple[CombatScenario, ...],
    renderer: MetalPOVRenderer,
    *,
    device: torch.device,
    out_dir: Path,
    num_envs: int = 16,
    updates: int = 40,
    rollout_len: int = 128,
    lr: float = 5e-5,
    critic_warmup: int = 4,
    seed: int = 200,
    log_records: list[dict[str, Any]],
    log_path: Path | None = None,
) -> Path:
    """Stage C: Active-opponent Online PPO (zero CT time-camping reward!)."""
    env = FastSimVecEnv(
        FastSimConfig(
            num_envs=num_envs,
            scenarios=scenarios,
            seed=seed,
            obs_mode="legal",
            terminate_on_ego_death=False,
            auto_reset=True,
            params={("sim", "bomb"): 1.0, ("sim", "obs_bomb"): 1.0, ("sim", "route_cache"): 1.0},
        )
    )
    # Control BOTH slots: slot 0 = our pixel RL agent, slot 1 = active scripted/aggressive opponent!
    env.set_controlled_slots([0, 1])
    env.reset(seed=seed)

    opp_cfg = ScriptedTeacherConfig(version=5, counter_strafe=True)
    nav = get_navigator()
    with torch.no_grad():
        brain.aim_log_std.copy_(torch.tensor([-3.3, -3.6], device=device))

    ref_brain = copy.deepcopy(brain).to(device).eval()
    for p in ref_brain.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(
        [
            {"params": [p for n, p in brain.named_parameters() if "value_head" not in n], "lr": lr},
            {"params": list(brain.value_head.parameters()), "lr": 4e-4},
        ],
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(updates, 1), eta_min=1e-5)

    hidden = brain.init_hidden(num_envs, device)
    prev_act = torch.zeros(num_envs, PREV_ACT_DIM, device=device)
    ego_slots = [0] * num_envs
    d_pitch_all = np.zeros((num_envs, env.max_players), dtype=np.float32)
    d_yaw_all = np.zeros((num_envs, env.max_players), dtype=np.float32)
    btns_all = np.zeros((num_envs, env.max_players, NUM_BUTTONS), dtype=np.float32)

    best_score = (-1.0, -1e9)
    best_path = out_dir / f"{stage_name}_best.pt"
    latest_path = out_dir / f"{stage_name}_latest.pt"
    t0 = time.perf_counter()
    total_steps = 0
    gamma, lam, clip_eps = 0.99, 0.95, 0.15

    print(
        f"\n=== {stage_name}: Active-Opponent Online PPO ({updates} updates x {rollout_len} x {num_envs} envs) ===",
        flush=True,
    )
    for upd in range(updates):
        kl_coef = max(0.04, 0.18 * (1.0 - upd / max(updates, 1)))
        brain.eval()

        b_det = torch.empty((num_envs, rollout_len, DET_FEAT_DIM), dtype=torch.float32)
        b_sp = torch.empty((num_envs, rollout_len, 384, SPATIAL_H, SPATIAL_W), dtype=torch.float32)
        b_hud = torch.empty((num_envs, rollout_len, SELF_HUD_DIM), dtype=torch.float32)
        b_pa = torch.empty((num_envs, rollout_len, PREV_ACT_DIM), dtype=torch.float32)
        b_aim = torch.empty((num_envs, rollout_len, 2), dtype=torch.float32)
        b_btn = torch.empty((num_envs, rollout_len, NUM_ACTIVE_BUTTONS), dtype=torch.float32)
        b_logp = torch.empty((num_envs, rollout_len), dtype=torch.float32)
        b_val = torch.empty((num_envs, rollout_len), dtype=torch.float32)
        b_rew = torch.empty((num_envs, rollout_len), dtype=torch.float32)
        b_done = torch.empty((num_envs, rollout_len), dtype=torch.float32)
        init_h = hidden.detach().cpu().clone()

        ep_kills = 0
        ep_deaths = 0

        for t in range(rollout_len):
            rgb = renderer.render_batch_ego_povs(env, ego_slots, buttons_batch=btns_all, copy=False)
            hud_np = extract_legal_self_hud_batch(env, slot=0)
            x = torch.from_numpy(rgb.copy()).permute(0, 3, 1, 2).to(device)
            hud_t = torch.from_numpy(hud_np).to(device)

            with torch.no_grad():
                det, sp = eyes.extract(x, spatial_hw=(SPATIAL_H, SPATIAL_W))
                aim_s, btn_s, lp, val, next_h = brain.sample_action(
                    det, sp, prev_act, hidden, self_hud=hud_t, deterministic=False
                )

            b_det[:, t] = det.cpu()
            b_sp[:, t] = sp.cpu()
            b_hud[:, t] = torch.from_numpy(hud_np)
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
            for b in range(num_envs):
                dp_e, dy_e, bt_e = decode_policy_to_env_action(s_aim_np[b], s_btn_np[b])
                d_pitch_all[b, 0] = dp_e
                d_yaw_all[b, 0] = dy_e
                btns_all[b, 0] = bt_e

            # Active navmesh-routed opponent in slot 1!
            o_dp, o_dy, o_btns = _opponent_active_actions(env, opp_cfg, nav)
            d_pitch_all[:, 1] = o_dp
            d_yaw_all[:, 1] = o_dy
            btns_all[:, 1] = o_btns

            ego_team_before = [TEAM_NAME.get(int(env.players[b, 0, PF["team"]]), "T") for b in range(num_envs)]
            env.step({"delta_pitch": d_pitch_all, "delta_yaw": d_yaw_all, "buttons": btns_all})
            done_mask = np.logical_or(env.terminated, env.truncated)

            # Pure combat + objective reward: ZERO reward for time-expiry camping!
            rew_np = np.full(num_envs, -0.002, dtype=np.float32)
            for b in range(num_envs):
                et = ego_team_before[b]
                won_ev = False
                lost_ev = False
                for ev in env.events_as_dicts(b):
                    kind = ev["event"]
                    if kind == "player_hurt":
                        dmg = float(ev.get("dmg_health", 0.0))
                        at = TEAM_NAME.get(int(ev.get("attacker_team", 0)), "")
                        vt = TEAM_NAME.get(int(ev.get("victim_team", 0)), "")
                        if at == et and vt != et:
                            rew_np[b] += 0.025 * dmg
                        elif vt == et and at != et:
                            rew_np[b] -= 0.015 * dmg
                    elif kind == "player_death":
                        vt = TEAM_NAME.get(int(ev.get("victim_team", 0)), "")
                        if vt and vt != et:
                            won_ev = True
                        elif vt == et:
                            lost_ev = True
                    elif kind == "bomb_exploded":
                        won_ev = won_ev or (et == "T")
                        lost_ev = lost_ev or (et == "CT")
                    elif kind == "bomb_defused":
                        won_ev = won_ev or (et == "CT")
                        lost_ev = lost_ev or (et == "T")
                if done_mask[b]:
                    if won_ev and not lost_ev:
                        rew_np[b] += 3.0
                        ep_kills += 1
                    elif lost_ev:
                        rew_np[b] -= 2.0
                        ep_deaths += 1

            b_rew[:, t] = torch.from_numpy(rew_np)
            b_done[:, t] = torch.from_numpy(done_mask.astype(np.float32))
            hidden = next_h
            prev_act = torch.cat([aim_s, btn_s], dim=-1)
            if np.any(done_mask):
                d_t = torch.from_numpy((~done_mask).astype(np.float32)).to(device)
                hidden = hidden * d_t.view(1, num_envs, 1)
                prev_act = prev_act * d_t.view(num_envs, 1)

        total_steps += num_envs * rollout_len

        with torch.no_grad():
            rgb = renderer.render_batch_ego_povs(env, ego_slots, buttons_batch=btns_all, copy=False)
            hud_last = torch.from_numpy(extract_legal_self_hud_batch(env, slot=0)).to(device)
            x = torch.from_numpy(rgb.copy()).permute(0, 3, 1, 2).to(device)
            det_last, sp_last = eyes.extract(x, spatial_hw=(SPATIAL_H, SPATIAL_W))
            last_val = brain(det_last, sp_last, prev_act, hidden, self_hud=hud_last)["value"].cpu()

        adv = torch.zeros((num_envs, rollout_len), dtype=torch.float32)
        last_gae = torch.zeros(num_envs, dtype=torch.float32)
        for t in reversed(range(rollout_len)):
            nxt_v = last_val if t == rollout_len - 1 else b_val[:, t + 1]
            not_done = 1.0 - b_done[:, t]
            delta = b_rew[:, t] + gamma * nxt_v * not_done - b_val[:, t]
            last_gae = delta + gamma * lam * not_done * last_gae
            adv[:, t] = last_gae
        ret = adv + b_val
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)

        brain.train()
        d_det, d_sp, d_hud = b_det.to(device), b_sp.to(device), b_hud.to(device)
        d_pa, d_aim, d_btn = b_pa.to(device), b_aim.to(device), b_btn.to(device)
        d_old_lp, d_adv, d_ret, d_h0 = b_logp.to(device), adv.to(device), ret.to(device), init_h.to(device)

        with torch.no_grad():
            ref_out = ref_brain(d_det, d_sp, d_pa, d_h0, self_hud=d_hud)

        for _ in range(4):
            new_lp, ent, new_val = brain.evaluate_actions(d_det, d_sp, d_pa, d_h0, d_aim, d_btn, self_hud=d_hud)
            ratio = torch.exp((new_lp - d_old_lp).clamp(-4.0, 4.0))
            pg_loss = -torch.min(ratio * d_adv, ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * d_adv).mean()
            v_loss = 0.5 * F.smooth_l1_loss(new_val, d_ret)
            cur_out = brain(d_det, d_sp, d_pa, d_h0, self_hud=d_hud)
            kl_aim = F.mse_loss(cur_out["aim_mean"], ref_out["aim_mean"])
            kl_btn = F.mse_loss(torch.sigmoid(cur_out["btn_logits"]), torch.sigmoid(ref_out["btn_logits"]))
            if upd < critic_warmup:
                loss = 0.5 * v_loss
            else:
                loss = pg_loss + 0.5 * v_loss - 0.001 * ent.mean() + kl_coef * (kl_aim + kl_btn)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(brain.parameters(), 0.5)
            opt.step()
        sched.step()

        if (upd + 1) % 8 == 0 or upd == updates - 1:
            fps = total_steps / max(time.perf_counter() - t0, 1e-3)
            _save_ckpt(latest_path, brain, eyes.ckpt_path, {"stage": stage_name, "upd": upd + 1, "steps": total_steps})
            ev = fast_eval_1v1(latest_path, eyes, renderer, opponents=("scripted_default", "aggressive"), seeds=(0, 1))
            s_wr, s_dmg = ev["scripted_default"]
            a_wr, a_dmg = ev["aggressive"]
            mean_wr = 0.5 * (s_wr + a_wr)
            mean_dmg = 0.5 * (s_dmg + a_dmg)
            kd_wr = ep_kills / max(ep_kills + ep_deaths, 1) * 100.0
            print(
                f"  [{stage_name} {upd+1:2d}/{updates}] steps={total_steps:6d} ({fps:4.0f} fps) "
                f"combat_win={kd_wr:4.1f}% ({ep_kills}K/{ep_deaths}D) | "
                f"vs_scripted={s_wr*100:4.1f}% ({s_dmg:+5.1f}) vs_aggr={a_wr*100:4.1f}% ({a_dmg:+5.1f})",
                flush=True,
            )
            log_records.append({
                "stage": stage_name,
                "upd": upd + 1,
                "total_updates": updates,
                "steps": total_steps,
                "fps": round(fps, 1),
                "combat_win_pct": round(kd_wr, 1),
                "vs_scripted_win": round(s_wr, 4),
                "vs_scripted_dmg": round(s_dmg, 1),
                "vs_aggressive_win": round(a_wr, 4),
                "vs_aggressive_dmg": round(a_dmg, 1),
                "elapsed_sec": round(time.perf_counter() - t0, 1),
                "timestamp": round(time.time(), 2),
            })
            _write_log_records(log_path, log_records)
            if (mean_wr, mean_dmg) > best_score:
                best_score = (mean_wr, mean_dmg)
                _save_ckpt(
                    best_path,
                    brain,
                    eyes.ckpt_path,
                    {"stage": stage_name, "upd": upd + 1, "mean_wr": mean_wr, "mean_dmg": mean_dmg},
                )
    return best_path if best_path.is_file() else latest_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Eyes-RL V2 Multi-Stage Hillclimber on M5 Ultra")
    ap.add_argument("--num-envs", type=int, default=16)
    ap.add_argument("--spray-iters", type=int, default=36)
    ap.add_argument("--cover-iters", type=int, default=80)
    ap.add_argument("--ppo-updates", type=int, default=40)
    ap.add_argument("--out-dir", type=str, default="outputs/eyes_rl_v2")
    ap.add_argument("--init-ckpt", type=str, default="")
    ap.add_argument("--skip-spray", action="store_true")
    ap.add_argument("--skip-cover", action="store_true")
    ap.add_argument("--skip-ppo", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "hillclimb_log.json"
    log_records: list[dict[str, Any]] = json.loads(log_path.read_text()) if log_path.is_file() else []

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    eyes = FrozenEyesEncoder(DEFAULT_GATE_MIX_CKPT).to(device).eval()
    brain = EyesBrainPolicy(hidden_dim=256, use_hud=True, spatial_hw=(SPATIAL_H, SPATIAL_W)).to(device)
    if args.init_ckpt and Path(args.init_ckpt).is_file():
        ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        brain.load_state_dict(ck["brain"], strict=True)
        print(f"Warm-started from {args.init_ckpt}", flush=True)

    renderer = MetalPOVRenderer(
        MetalRendererConfig(width=eyes.img_width, height=eyes.img_height, max_views=max(16, args.num_envs), shadows=True)
    )
    spray_sc = build_ak_m4_spray_scenarios()
    cover_sc = build_cover_1v1_scenarios()
    mixed_sc = cover_sc + cover_sc + cover_sc + spray_sc  # ~70% official 1v1 cover + 30% AK/M4 spray drills

    try:
        cur_ckpt: Path | None = Path(args.init_ckpt) if args.init_ckpt else None
        if not args.skip_spray:
            cur_ckpt = run_dagger_stage(
                "stageA_ak_m4_spray",
                eyes,
                brain,
                spray_sc,
                renderer,
                device=device,
                out_dir=out_dir,
                num_envs=args.num_envs,
                iters=args.spray_iters,
                lr=1e-3,
                beta_start=1.0,
                beta_decay_frac=0.55,
                eval_every=12,
                seed=10,
                log_records=log_records,
                log_path=log_path,
            )
            _write_log_records(log_path, log_records)
            ck = torch.load(cur_ckpt, map_location="cpu", weights_only=False)
            brain.load_state_dict(ck["brain"], strict=True)

        if not args.skip_cover:
            cur_ckpt = run_dagger_stage(
                "stageB_cover_dagger",
                eyes,
                brain,
                mixed_sc,
                renderer,
                device=device,
                out_dir=out_dir,
                num_envs=args.num_envs,
                iters=args.cover_iters,
                lr=6e-4,
                beta_start=0.65,
                beta_decay_frac=0.45,
                eval_every=16,
                seed=42,
                log_records=log_records,
                log_path=log_path,
            )
            _write_log_records(log_path, log_records)
            ck = torch.load(cur_ckpt, map_location="cpu", weights_only=False)
            brain.load_state_dict(ck["brain"], strict=True)

        if not args.skip_ppo:
            cur_ckpt = run_active_ppo_stage(
                "stageC_active_ppo",
                eyes,
                brain,
                cover_sc,
                renderer,
                device=device,
                out_dir=out_dir,
                num_envs=args.num_envs,
                updates=args.ppo_updates,
                lr=5e-5,
                critic_warmup=4,
                seed=200,
                log_records=log_records,
                log_path=log_path,
            )
            _write_log_records(log_path, log_records)

        print(f"\nHillclimb pipeline finished! Best checkpoint: {cur_ckpt}", flush=True)
    finally:
        renderer.close()


if __name__ == "__main__":
    main()
