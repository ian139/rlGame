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

import torch
import torch.nn as nn

from cs2rl.cs2c.actions import ActionMapper
from cs2rl.cs2c.anchor import AnchorSet, anchor_losses, backbone_hash
from cs2rl.cs2c.env import PRIV_OBS_DIM, CS2CEnvConfig, CS2CVecEnv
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
    ap.add_argument("--draw-players", action="store_true", help="needs a real model pack (not the stub)")
    ap.add_argument("--randomize", action="store_true", help="visual randomisation (colour, blur, noise, recompression)")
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

        names = EVAL_SET_V2_1_SCENARIO_NAMES if args.scenario_set == "v2.1" else EVAL_SET_V2_SCENARIO_NAMES
        env.set_scenarios(list(resolve_scenarios(list(names))), seed=args.seed)  # calibrated live-easy bots
    policy, _ = load_stage2_actor(args.ckpt, device=dev, freeze_backbone=True)
    critic = PrivCritic().to(dev)
    anchor = None
    if args.anchor_cache:
        anchor = AnchorSet(torch.load(args.anchor_cache, map_location="cpu", weights_only=False), dev,
                           expect_backbone=backbone_hash(policy))  # fmt: skip
        if anchor.meta["jpeg_quality"] != args.jpeg_quality:
            raise ValueError("anchor cache and policy input must use the same JPEG setting (one frame path)")
    agen = torch.Generator(device=dev).manual_seed(args.seed)
    mapper = ActionMapper(device=dev)
    vis_cfg = (
        VisualRandomConfig(brightness=0.2, contrast=0.2, saturation=0.2, blur_sigma_max=1.0, noise_std_max=4.0, extra_jpeg_quality=(40, 90))
        if args.randomize else VisualRandomConfig()
    )  # fmt: skip
    vis = VisualRandomizer(n, vis_cfg, device=dev, seed=args.seed)
    opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    copt = torch.optim.AdamW(critic.parameters(), lr=args.critic_lr)
    d = policy.cfg.d_model

    obs = env.reset(seed=args.seed)
    ring = torch.zeros((n, CTX, d), device=dev)
    valid = torch.zeros((n, CTX), dtype=torch.bool, device=dev)
    ep_ret = torch.zeros(n, device=dev)
    finished: list[float] = []
    log: list[dict] = []

    def encode(rgb: torch.Tensor) -> torch.Tensor:
        x = jpeg_round_trip(vis(rgb), args.jpeg_quality)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            feat, _ = policy.encode_frames(x.permute(0, 3, 1, 2))
        return feat.float()

    for u in range(1, args.updates + 1):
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
        stats = {"pg": 0.0, "vf": 0.0, "ent": 0.0, "kl": 0.0, "clipfrac": 0.0, "anchor_kl": 0.0, "anchor_nofire": 0.0, "anchor_fire_no_enemy": 0.0}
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
                loss = pg - args.ent_coef * ent.mean()
                if anchor is not None:
                    ab = anchor.sample(args.anchor_batch, agen)
                    aouts = last_step(policy.forward_from_frame_features(ab["win"], valid_frames=ab["valid"]))
                    akl, anf = anchor_losses(aouts, ab)
                    loss = loss + args.anchor_kl * akl + args.anchor_nofire * anf
                    with torch.no_grad():
                        stats["anchor_kl"] += float(akl)
                        stats["anchor_nofire"] += float(anf)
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
        log.append(rec)
        print(json.dumps(rec), flush=True)
        if args.save_every and u % args.save_every == 0:
            torch.save({"policy": policy.state_dict(), "critic": critic.state_dict(), "args": vars(args), "update": u},
                       out / f"update_{u:04d}.pt")  # fmt: skip
    (out / "ppo_log.json").write_text(json.dumps({"args": vars(args), "updates": log}, indent=1))
    torch.save({"policy": policy.state_dict(), "critic": critic.state_dict(), "args": vars(args)}, out / "latest.pt")
    env.close()


if __name__ == "__main__":
    main()
