#!/usr/bin/env python3
"""PPO on cs2.c for VisualActionPolicy (cs2.c pixel-RL track, stage 4: plumbing and throughput).

Actor: a VisualActionPolicy checkpoint (v2 by default), DINOv2 backbone frozen; every frame is encoded
once and a 16-frame ring of frame features per env feeds the temporal head, exactly as at deploy.
Critic: an MLP on cs2.c's 32-dim privileged observation (asymmetric actor-critic).
Frames pass the visual randomiser (off by default) and the deploy JPEG q50 round trip before the actor.

The stage gate holds: no long training before the transfer gate (stage 3) passes; this script is for
short plumbing runs on the synthetic arena (`--updates` small) and for measuring frames/s.

Usage (GPU node):
  PYTHONPATH=src python scripts/train_cs2c_ppo.py --lib $WS/cs2.c/out/bin/libcs2.so \
      --map $WS/cs2c_rl/arena/synthetic_arena.cs2map --ckpt $WS/cs2c_rl/ckpt/v2_best.pt \
      --envs 128 --rollout 32 --updates 5 --out $WS/cs2c_rl/ppo_smoke
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from cs2rl.cs2c.actions import ActionMapper
from cs2rl.cs2c.anchor import HEADS, AnchorSet, anchor_losses, backbone_hash
from cs2rl.cs2c.env import (
    HELDOUT_SCENARIO_NAMES,
    PRIV_OBS_DIM,
    CS2CEnvConfig,
    CS2CVecEnv,
    mixed_scenario_table,
)
from cs2rl.cs2c.gates import gates, metrics, run_policy
from cs2rl.cs2c.visual import VisualRandomConfig, VisualRandomizer, jpeg_round_trip
from cs2rl.live.ppo import (
    evaluate_factorized_action_groups,
    load_stage2_actor,
    sample_factorized_action,
)

CTX = 16


class PrivCritic(nn.Module):
    def __init__(self, dim: int = PRIV_OBS_DIM, hidden: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def last_step(outputs: dict) -> dict:
    return {k: v[:, -1] for k, v in outputs.items() if torch.is_tensor(v) and v.ndim >= 2}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lib", required=True)
    ap.add_argument("--map", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--envs", type=int, default=128)
    ap.add_argument("--rollout", type=int, default=32, help="steps per env per update")
    ap.add_argument("--updates", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--minibatch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--critic-lr", type=float, default=3e-4)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--ent-coef", type=float, default=0.001)
    ap.add_argument("--jpeg-quality", type=int, default=None, help="JPEG round trip before the policy: only for bases trained on compressed video (not v2)")
    ap.add_argument("--anchor-cache", default=None, help="real-frame anchor cache (scripts/cs2c_anchor_cache.py, train split)")
    ap.add_argument("--anchor-kl", type=float, default=0.0, help="weight of KL(pi_v2 || pi) on real windows")
    ap.add_argument("--anchor-nofire", type=float, default=0.0, help="weight of BCE(fire, 0) on real no-enemy windows")
    ap.add_argument("--anchor-batch", type=int, default=256)
    ap.add_argument("--save-every", type=int, default=0, help="also save update_NNNN.pt every N updates (for the real-frame gates)")
    ap.add_argument("--backend", default="native")
    ap.add_argument("--mode", type=int, default=0, help="cs2.c mode; 5 = our eval scenarios (patch 0003)")
    ap.add_argument("--scenario-set", default="v2.1")
    ap.add_argument("--scenario-names", nargs="+", default=None, help="mode-5 bank scenarios to train on (overrides --scenario-set)")
    ap.add_argument("--scenario-npz", default=None,
                    help="extra mode-5 spawn table from real frames (scripts/cs2c_scenarios_from_shards.py), mixed with the bank")
    ap.add_argument("--bank-frac", type=float, default=0.3, help="share of resets drawn from the bank when --scenario-npz is given")
    ap.add_argument("--eval-scenario-names", nargs="+", default=None,
                    help="scenarios of the in-run mode-5 eval (default: the held-out set, HELDOUT_SCENARIO_NAMES)")
    ap.add_argument("--draw-players", action="store_true", help="needs a real model pack (not the stub)")
    ap.add_argument("--randomize", action="store_true", help="visual randomisation (colour, blur, noise, recompression)")
    ap.add_argument("--gate-cache", default=None, help="held-out real-frame cache: in-run gates vs v2 (docs/cs2c_pixel_rl.md)")
    ap.add_argument("--gate-every", type=int, default=0, help="updates between in-run gates (0 = off)")
    ap.add_argument("--kl-decay", type=float, default=0.8, help="anchor KL weight x this after each passed gate")
    ap.add_argument("--kl-floor", type=float, default=0.1)
    ap.add_argument("--max-fails", type=int, default=2, help="stop after this many consecutive failed gates")
    ap.add_argument("--max-hours", type=float, default=0.0, help="stop cleanly (saving latest.pt) after this long (0 = no limit)")
    ap.add_argument("--eval-every-gates", type=int, default=0, help="mode-5 episode eval every N gates (0 = off)")
    ap.add_argument("--eval-offsets", default=None, help="tools/cs2c/state_offsets JSON for the mode-5 eval")
    ap.add_argument("--eval-envs", type=int, default=128)
    ap.add_argument("--eval-waves", type=int, default=2)
    ap.add_argument("--anchor-fire-kl", type=float, default=0.0,
                    help="weight of the fire head's KL to v2 on enemy-visible real windows (constant, not decayed)")
    ap.add_argument("--nofire-v2-max", type=float, default=1.0,
                    help="no-fire loss only on no-enemy windows where v2's fire probability is below this (1 = all)")
    ap.add_argument("--pg-coef", type=float, default=1.0, help="weight of the PPO policy loss (0 = anchor losses only; diagnosis)")
    ap.add_argument("--init-state", default=None, help="start the policy from this train_cs2c_ppo.py checkpoint (ignored on resume)")
    ap.add_argument("--init-critic", default=None, help="start the critic from this checkpoint's 'critic' (e.g. the source run's latest.pt)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    dev = torch.device("cuda")
    n, t_len = args.envs, args.rollout

    env = CS2CVecEnv(
        CS2CEnvConfig(lib_path=args.lib, map_path=args.map, num_envs=n, backend=args.backend, mode=0 if args.mode == 5 else args.mode,
                      draw_players=args.draw_players, draw_viewmodel=args.draw_players, seed=args.seed),
        device=dev,
    )  # fmt: skip
    if args.mode == 5:
        from cs2rl.live.scenarios import (
            EVAL_SET_V2_1_SCENARIO_NAMES,
            EVAL_SET_V2_SCENARIO_NAMES,
            resolve_scenarios,
        )

        names = args.scenario_names or (EVAL_SET_V2_1_SCENARIO_NAMES if args.scenario_set == "v2.1" else EVAL_SET_V2_SCENARIO_NAMES)
        if set(names) & set(HELDOUT_SCENARIO_NAMES):
            raise ValueError(f"held-out scenarios are never trained on: {sorted(set(names) & set(HELDOUT_SCENARIO_NAMES))}")
        spawns, meta = mixed_scenario_table(list(resolve_scenarios(list(names))), args.scenario_npz, args.bank_frac)
        print(json.dumps({"train_scenarios": {"bank": list(names), "npz": args.scenario_npz, "rows": int(len(meta))}}), flush=True)
        env.set_scenario_table(spawns, meta, seed=args.seed)  # calibrated live-easy bots
    policy, _ = load_stage2_actor(args.ckpt, device=dev, freeze_backbone=True)
    critic = PrivCritic().to(dev)
    anchor = None
    if args.anchor_cache:
        anchor = AnchorSet(torch.load(args.anchor_cache, map_location="cpu", weights_only=False), dev,
                           expect_backbone=backbone_hash(policy))  # fmt: skip
        if anchor.meta["jpeg_quality"] != args.jpeg_quality:
            raise ValueError("anchor cache and policy input must use the same JPEG setting (one frame path)")
    agen = torch.Generator(device=dev).manual_seed(args.seed)
    gate_set = None
    v2_gate = None
    if args.gate_cache and args.gate_every:
        gate_set = AnchorSet(torch.load(args.gate_cache, map_location="cpu", weights_only=False), dev,
                             expect_backbone=backbone_hash(policy))  # fmt: skip
        from cs2rl.models.action_space import ActionSpace

        _space = ActionSpace(policy.cfg.action_space)
        g_yc = torch.as_tensor(np.asarray(_space.yaw_centers), dtype=torch.float32, device=dev)
        g_pc = torch.as_tensor(np.asarray(_space.pitch_centers), dtype=torch.float32, device=dev)
        v2_gate = metrics({k: gate_set.t[f"v2_{k}"].float() for k in HEADS}, gate_set, g_yc, g_pc)
    eval_off = json.loads(Path(args.eval_offsets).read_text()) if args.eval_offsets else None

    def mode5_eval(seed0: int) -> dict:
        from cs2rl.cs2c.episodes import run_episodes
        from cs2rl.live.scenarios import resolve_scenarios

        scen = list(resolve_scenarios(list(args.eval_scenario_names or HELDOUT_SCENARIO_NAMES)))
        eenv = CS2CVecEnv(CS2CEnvConfig(lib_path=args.lib, map_path=args.map, num_envs=args.eval_envs, backend=args.backend,
                                        draw_players=args.draw_players, draw_viewmodel=args.draw_players), device=dev)  # fmt: skip
        try:
            eenv.set_scenarios(scen, seed=5000)
            return run_episodes(policy, eenv, eval_off, waves=args.eval_waves, cap=max(sc.max_steps for sc in scen) + 8,
                                seed0=seed0, jpeg_quality=args.jpeg_quality)  # fmt: skip
        finally:
            eenv.close()
    mapper = ActionMapper(device=dev)
    vis_cfg = (
        VisualRandomConfig(brightness=0.2, contrast=0.2, saturation=0.2, blur_sigma_max=1.0, noise_std_max=4.0, extra_jpeg_quality=(40, 90))
        if args.randomize else VisualRandomConfig()
    )  # fmt: skip
    vis = VisualRandomizer(n, vis_cfg, device=dev, seed=args.seed)
    opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    copt = torch.optim.AdamW(critic.parameters(), lr=args.critic_lr)
    d = policy.cfg.d_model

    # Run state (resumed from latest.pt when present: preemption / time-limit restarts continue the run).
    st = {"update": 0, "anchor_kl": args.anchor_kl, "prev_anchor_kl": args.anchor_kl, "fails": 0, "gates": 0,
          "v2_eval": None, "hours": 0.0}  # fmt: skip
    latest = out / "latest.pt"
    if latest.exists():
        ck = torch.load(latest, map_location="cpu", weights_only=False)
        policy.load_state_dict(ck["policy"])
        critic.load_state_dict(ck["critic"])
        opt.load_state_dict(ck["opt"])
        copt.load_state_dict(ck["copt"])
        st.update(ck["state"])
        print(json.dumps({"resumed": str(latest), **st}), flush=True)
    else:
        if args.init_state:
            policy.load_state_dict(torch.load(args.init_state, map_location="cpu", weights_only=False)["policy"])
        if args.init_critic:
            critic.load_state_dict(torch.load(args.init_critic, map_location="cpu", weights_only=False)["critic"])
        if args.init_state or args.init_critic:
            print(json.dumps({"init_state": args.init_state, "init_critic": args.init_critic}), flush=True)
    log_f = open(out / "updates.jsonl", "a")
    gate_f = open(out / "gates.jsonl", "a")
    t_start = time.time()
    base_hours = st["hours"]

    def save_latest() -> None:
        st["hours"] = base_hours + (time.time() - t_start) / 3600.0
        torch.save({"policy": policy.state_dict(), "critic": critic.state_dict(), "opt": opt.state_dict(),
                    "copt": copt.state_dict(), "state": dict(st), "args": vars(args)}, latest)  # fmt: skip

    if eval_off is not None and args.eval_every_gates and st["v2_eval"] is None:
        st["v2_eval"] = mode5_eval(seed0=777)  # the starting policy (v2, or --init-state) on the same episodes
        gate_f.write(json.dumps({"update": 0, "mode5_eval": st["v2_eval"]}) + "\n")
        gate_f.flush()
        print(json.dumps({"v2_mode5_eval": st["v2_eval"]}), flush=True)

    obs = env.reset(seed=args.seed + st["update"])
    ring = torch.zeros((n, CTX, d), device=dev)
    valid = torch.zeros((n, CTX), dtype=torch.bool, device=dev)
    ep_ret = torch.zeros(n, device=dev)
    finished: list[float] = []

    def encode(rgb: torch.Tensor) -> torch.Tensor:
        x = jpeg_round_trip(vis(rgb), args.jpeg_quality)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            feat, _ = policy.encode_frames(x.permute(0, 3, 1, 2))
        return feat.float()

    stop_reason = "updates"
    for u in range(st["update"] + 1, args.updates + 1):
        policy.eval()
        buf_win = torch.zeros((t_len, n, CTX, d), dtype=torch.float32, device=dev)
        buf_valid = torch.zeros((t_len, n, CTX), dtype=torch.bool, device=dev)
        buf_priv = torch.zeros((t_len, n, PRIV_OBS_DIM), device=dev)
        buf_act = {"pitch_bin": [], "yaw_bin": [], "buttons": [], "weapon_class": []}
        buf_lp = torch.zeros((t_len, n), device=dev)
        buf_val = torch.zeros((t_len, n), device=dev)
        buf_rew = torch.zeros((t_len, n), device=dev)
        buf_done = torch.zeros((t_len, n), device=dev)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for t in range(t_len):
            feat = encode(obs["rgb"])
            ring = torch.roll(ring, -1, dims=1)
            valid = torch.roll(valid, -1, dims=1)
            ring[:, -1], valid[:, -1] = feat, True
            # The temporal head runs in fp32 in rollout and update alike, so the PPO ratio starts at 1.
            with torch.no_grad():
                outs = last_step(policy.forward_from_frame_features(ring, valid_frames=valid))
                action, glp = sample_factorized_action(outs, combat_action_mask=True, return_group_log_probs=True)
                value = critic(obs["priv"]).float()
            buf_win[t], buf_valid[t], buf_priv[t] = ring, valid, obs["priv"]
            for k in buf_act:
                buf_act[k].append(action[k])
            buf_lp[t], buf_val[t] = glp.float().sum(-1), value
            obs = env.step(mapper(action["pitch_bin"], action["yaw_bin"], action["buttons"]))
            done = obs["done"].bool()
            buf_rew[t], buf_done[t] = obs["reward"], done.float()
            ep_ret += obs["reward"]
            if done.any():
                finished.extend(ep_ret[done].tolist())
                ep_ret[done] = 0.0
                ring[done], valid[done] = 0.0, False
                vis.resample(done)
        with torch.no_grad():
            next_val = critic(obs["priv"])
        torch.cuda.synchronize()
        t_roll = time.perf_counter() - t0

        adv = torch.zeros_like(buf_rew)
        gae = torch.zeros(n, device=dev)
        for t in reversed(range(t_len)):
            nv = next_val if t == t_len - 1 else buf_val[t + 1]
            nonterm = 1.0 - buf_done[t]
            delta = buf_rew[t] + args.gamma * nv * nonterm - buf_val[t]
            gae = delta + args.gamma * args.lam * nonterm * gae
            adv[t] = gae
        ret = adv + buf_val
        flat = lambda x: x.reshape(t_len * n, *x.shape[2:])  # noqa: E731
        win, vmask, priv = flat(buf_win), flat(buf_valid), flat(buf_priv)
        acts = {k: flat(torch.stack(v)) for k, v in buf_act.items()}
        old_lp, f_adv, f_ret = flat(buf_lp), flat(adv), flat(ret)
        f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)

        # Keep eval mode (no dropout) so the update's log-probs match the rollout's; gradients still flow.
        t1 = time.perf_counter()
        stats = {"pg": 0.0, "vf": 0.0, "ent": 0.0, "kl": 0.0, "clipfrac": 0.0, "anchor_kl": 0.0, "anchor_nofire": 0.0, "anchor_fire_no_enemy": 0.0,
                 "anchor_fire_kl_vis": 0.0}
        first_ratio_dev = None  # max |ratio - 1| on the first minibatch, before any step: should be ~0
        n_mb = 0
        for _ in range(args.epochs):
            perm = torch.randperm(t_len * n, device=dev)
            for s in range(0, t_len * n, args.minibatch):
                idx = perm[s : s + args.minibatch]
                outs = last_step(policy.forward_from_frame_features(win[idx], valid_frames=vmask[idx]))
                glp, ent, _ = evaluate_factorized_action_groups(outs, {k: v[idx] for k, v in acts.items()}, combat_action_mask=True)
                lp = glp.sum(-1)
                ratio = torch.exp(lp - old_lp[idx])
                if first_ratio_dev is None:
                    first_ratio_dev = float((ratio.detach() - 1).abs().max())
                pg = -torch.min(ratio * f_adv[idx], ratio.clamp(1 - args.clip, 1 + args.clip) * f_adv[idx]).mean()
                loss = args.pg_coef * (pg - args.ent_coef * ent.mean())
                if anchor is not None:
                    ab = anchor.sample(args.anchor_batch, agen)
                    aouts = last_step(policy.forward_from_frame_features(ab["win"], valid_frames=ab["valid"]))
                    akl, anf, afk = anchor_losses(aouts, ab, nofire_v2_max=args.nofire_v2_max)
                    loss = loss + st["anchor_kl"] * akl + args.anchor_nofire * anf + args.anchor_fire_kl * afk
                    with torch.no_grad():
                        stats["anchor_kl"] += float(akl)
                        stats["anchor_nofire"] += float(anf)
                        stats["anchor_fire_kl_vis"] += float(afk)
                        ne = ~ab["enemy"]
                        if bool(ne.any()):
                            stats["anchor_fire_no_enemy"] += float((torch.sigmoid(aouts["button_logits"][ne, 7]) >= 0.35).float().mean())
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                opt.step()
                vf = (critic(priv[idx]) - f_ret[idx]).pow(2).mean()
                copt.zero_grad(set_to_none=True)
                vf.backward()
                copt.step()
                with torch.no_grad():
                    stats["pg"] += float(pg)
                    stats["vf"] += float(vf)
                    stats["ent"] += float(ent.mean())
                    stats["kl"] += float((old_lp[idx] - lp).mean())
                    stats["clipfrac"] += float(((ratio - 1).abs() > args.clip).float().mean())
                n_mb += 1
        torch.cuda.synchronize()
        t_upd = time.perf_counter() - t1
        frames = n * t_len
        rec = {
            "update": u,
            "frames": frames,
            "rollout_fps": round(frames / t_roll, 1),
            "end_to_end_fps": round(frames / (t_roll + t_upd), 1),
            "rollout_s": round(t_roll, 2),
            "update_s": round(t_upd, 2),
            "reward_per_step": float(buf_rew.mean()),
            "episodes_done": int(buf_done.sum()),
            "mean_finished_return": (sum(finished[-200:]) / len(finished[-200:])) if finished else None,
            "gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "first_ratio_dev": first_ratio_dev,
            **{k: round(v / max(1, n_mb), 5) for k, v in stats.items()},
        }
        rec["anchor_kl_weight"] = st["anchor_kl"]
        st["update"] = u
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
        print(json.dumps(rec), flush=True)
        if args.save_every and u % args.save_every == 0:
            torch.save({"policy": policy.state_dict(), "critic": critic.state_dict(), "args": vars(args), "update": u},
                       out / f"update_{u:04d}.pt")  # fmt: skip
        if gate_set is not None and u % args.gate_every == 0:
            m = metrics(run_policy(policy, gate_set), gate_set, g_yc, g_pc)
            g = gates(m, v2_gate)
            ok = all(g.values())
            st["gates"] += 1
            grec = {"update": u, "frames": u * n * t_len, "metrics": m, "v2": v2_gate, "gates": g, "pass": ok,
                    "anchor_kl_weight": st["anchor_kl"]}  # fmt: skip
            torch.save({"policy": policy.state_dict(), "args": vars(args), "update": u, "gate": grec}, out / f"update_{u:05d}.pt")
            if ok:
                st["fails"] = 0
                st["prev_anchor_kl"] = st["anchor_kl"]
                st["anchor_kl"] = max(args.kl_floor, st["anchor_kl"] * args.kl_decay)
            else:
                st["fails"] += 1
                st["anchor_kl"] = st["prev_anchor_kl"]  # undo the last decrease
            if eval_off is not None and args.eval_every_gates and st["gates"] % args.eval_every_gates == 0:
                grec["mode5_eval"] = mode5_eval(seed0=777)
            grec["next_anchor_kl_weight"] = st["anchor_kl"]
            gate_f.write(json.dumps(grec) + "\n")
            gate_f.flush()
            print(json.dumps({"gate": grec}), flush=True)
            save_latest()
            if st["fails"] >= args.max_fails:
                stop_reason = f"{st['fails']} consecutive failed gates"
                break
        if args.max_hours and (time.time() - t_start) / 3600.0 >= args.max_hours:
            stop_reason = "max_hours"
            break
    save_latest()
    print(json.dumps({"stopped": stop_reason, **st}), flush=True)
    log_f.close()
    gate_f.close()
    env.close()


if __name__ == "__main__":
    main()
