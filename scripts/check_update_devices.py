#!/usr/bin/env python3
"""Does one PPO update of the option policy come out the same on CPU and on MPS (or CUDA)?

Collects one rollout batch with a saved option policy (on CPU, fixed seeds), then applies the
same update as `train_sim_options.py` (same advantages, same minibatch order, fresh Adam) to
identical copies of the policy on each device. Reports per device: the loss of the first
minibatch, gradient norms per parameter group before clipping, the mean KL to the pre-update
policy on decision steps (what the trainer logs as `kl`), entropy, and how far the updated
policies' logits are apart. Float-level differences are expected; a systematic one is a bug.

    python scripts/check_update_devices.py --ckpt runs/sim_options_o2_s0/latest.pt --devices cpu mps
"""

from __future__ import annotations

import argparse
import copy
import json

import numpy as np
import torch
import torch.nn as nn

from cs2rl.sim.env import PF, FastSimConfig
from cs2rl.sim.opponents import OpponentPoolEnv
from cs2rl.sim.options import load_option_policy
from cs2rl.sim.scenarios import EVAL_V2_SCENARIOS, FULL_ROUND_SCENARIOS
from cs2rl.sim.scripted_teacher import ScriptedTeacherConfig, scripted_action


def collect(policy, n: int, t: int, seed: int) -> dict[str, torch.Tensor]:
    """One rollout of `t` steps x `n` envs on CPU, with the trainer's buffers, advantages and returns."""
    from cs2rl.sim.options import in_view_count

    params = {("sim", "obs_live_compat"): 1.0, ("sim", "obs_nav_hint"): 2.0, ("sim", "obs_aim_hint"): 2.0,
              ("sim", "spawn_jitter_pos"): 32.0, ("sim", "spawn_jitter_yaw"): 20.0, ("sim", "timeout_penalty"): -1.5}  # fmt: skip
    cfg = FastSimConfig(num_envs=n, scenarios=(*FULL_ROUND_SCENARIOS, *EVAL_V2_SCENARIOS), seed=seed, obs_mode="legal", params=params, retakes_as_elimination=True)
    env = OpponentPoolEnv(cfg, {"scripted_v4": 0.5, "scripted_v4_hold": 0.5}, teammates="scripted_v4", seed=seed)
    executor = ScriptedTeacherConfig(aim_height=61.0, version=getattr(policy, "executor_version", 4))
    torch.manual_seed(seed)
    obs_np, _ = env.reset(seed)
    # Warm up so the batch is mid-round, not just spawns.
    for _ in range(24):
        a = scripted_action(env, executor)
        obs_np, *_ = env.step({k: a[k] for k in ("delta_pitch", "delta_yaw", "buttons")})
    ctrl = env.ctrl
    keys = ("obs", "extra", "m", "e", "tg", "logp", "val", "due", "rew", "term", "trunc")
    buf: dict[str, list] = {k: [] for k in keys}
    for _ in range(t):
        alive = env.players[:, 0, PF["alive"]] > 0
        due = ctrl.decision_points(env, 0, in_view_count(env, 0, executor)) & alive
        extra = ctrl.extras(0, due)
        obs, ex = torch.tensor(obs_np), torch.from_numpy(extra)  # a copy: env.step overwrites obs_np in place
        with torch.no_grad():
            m, e, tg, logp, val = policy.act(obs, ex)
        idx = np.flatnonzero(due)
        if len(idx):
            ctrl.choose(0, idx, m.numpy()[idx], e.numpy()[idx], tg.numpy()[idx])
        action = scripted_action(env, executor, ctrl.options(0))
        ctrl.advance(0)
        obs_np, reward, term, trunc, _ = env.step({k: action[k] for k in ("delta_pitch", "delta_yaw", "buttons")})
        for k, v in (("obs", obs), ("extra", ex), ("m", m), ("e", e), ("tg", tg), ("logp", logp), ("val", val)):
            buf[k].append(v)
        buf["due"].append(torch.from_numpy(due.astype(np.float32)))
        buf["rew"].append(torch.from_numpy(reward.astype(np.float32)))
        buf["term"].append(torch.from_numpy(term.astype(np.float32)))
        buf["trunc"].append(torch.from_numpy(trunc.astype(np.float32)))
    out = {k: torch.stack(v) for k, v in buf.items()}
    with torch.no_grad():
        due = ctrl.decision_points(env, 0, in_view_count(env, 0, executor)) & (env.players[:, 0, PF["alive"]] > 0)
        _, _, _, last_val = policy.dists(torch.from_numpy(obs_np), torch.from_numpy(ctrl.extras(0, due)))
    gamma, lam = 0.995, 0.95
    adv = torch.zeros((t, n))
    gae = torch.zeros(n)
    for i in reversed(range(t)):
        next_val = last_val if i == t - 1 else out["val"][i + 1]
        boot = torch.where(out["trunc"][i] > 0, out["val"][i], next_val) * (1.0 - out["term"][i])
        delta = out["rew"][i] + gamma * boot - out["val"][i]
        gae = delta + gamma * lam * (1.0 - out["term"][i]) * (1.0 - out["trunc"][i]) * gae
        adv[i] = gae
    flat = {k: v.reshape(t * n, *v.shape[2:]) for k, v in out.items()}
    flat["ret"] = (adv + out["val"]).reshape(-1)
    a = adv.reshape(-1)
    d = flat["due"] > 0
    flat["adv"] = (a - a[d].mean()) / (a[d].std() + 1e-8)
    return flat


def update(policy0, flat: dict[str, torch.Tensor], device: str, perms: list[torch.Tensor], lr: float = 2e-4) -> dict:
    """The trainer's PPO update on `device`; returns diagnostics and the updated policy (on CPU)."""
    policy = copy.deepcopy(policy0).to(device).train()
    opt = torch.optim.Adam(policy.parameters(), lr=lr, eps=1e-5)
    f = {k: v.to(device) for k, v in flat.items()}
    first: dict = {}
    for i, mb_cpu in enumerate(perms):
        mb = mb_cpu.to(device)
        logp, ent, val = policy.evaluate(f["obs"][mb], f["extra"][mb], f["m"][mb], f["e"][mb], f["tg"][mb])
        dm = f["due"][mb]
        nd = dm.sum().clamp_min(1.0)
        ratio = (logp - f["logp"][mb]).exp()
        pg = -(torch.min(ratio * f["adv"][mb], ratio.clamp(0.8, 1.2) * f["adv"][mb]) * dm).sum() / nd
        vloss = 0.5 * (val - f["ret"][mb]).pow(2).mean()
        loss = pg + 0.5 * vloss - 0.01 * (ent * dm).sum() / nd
        opt.zero_grad()
        loss.backward()
        if i == 0:
            groups: dict[str, float] = {}
            for name, p in policy.named_parameters():
                if p.grad is not None:
                    g = name.split(".")[0] if not name.startswith("net.") else "net." + name.split(".")[1]
                    groups[g] = groups.get(g, 0.0) + float(p.grad.detach().cpu().double().pow(2).sum())
            first = {"loss": float(loss.detach().cpu()), "pg": float(pg.detach().cpu()), "vloss": float(vloss.detach().cpu()),
                     "grad_norm_by_group": {k: v**0.5 for k, v in groups.items()}}  # fmt: skip
        nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
        opt.step()
    policy.eval()
    with torch.no_grad():
        logp, ent, _ = policy.evaluate(f["obs"], f["extra"], f["m"], f["e"], f["tg"])
        dm = f["due"]
        kl = float(((f["logp"] - logp) * dm).sum() / dm.sum())
        entropy = float((ent * dm).sum() / dm.sum())
    return {"first_minibatch": first, "kl_after_update": kl, "entropy_after_update": entropy, "policy": policy.to("cpu")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--devices", nargs="+", default=["cpu", "mps"])
    ap.add_argument("--envs", type=int, default=2048)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--minibatches", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    policy = load_option_policy(args.ckpt, "cpu")
    flat = collect(policy, args.envs, args.steps, args.seed)
    g = torch.Generator().manual_seed(args.seed)
    perms = [mb for _ in range(args.epochs) for mb in torch.randperm(len(flat["due"]), generator=g).chunk(args.minibatches)]
    print(f"batch {len(flat['due']):,} steps, {int(flat['due'].sum()):,} decision points")
    res = {dev: update(policy, flat, dev, perms) for dev in args.devices}
    with torch.no_grad():
        x = {k: flat[k][: 8192] for k in ("obs", "extra")}
        logits = {dev: [d.logits for d in r["policy"].dists(x["obs"], x["extra"])[:3]] for dev, r in res.items()}
    report = {}
    for dev, r in res.items():
        fm = r["first_minibatch"]
        print(f"{dev:>5}: first minibatch loss {fm['loss']:.6f} (pg {fm['pg']:.6f}, value {fm['vloss']:.6f}); KL after the update {r['kl_after_update']:.5f}; "
              f"entropy {r['entropy_after_update']:.4f}")  # fmt: skip
        print("       grad norms: " + ", ".join(f"{k} {v:.5f}" for k, v in fm["grad_norm_by_group"].items()))
        report[dev] = {k: v for k, v in r.items() if k != "policy"}
    devs = list(res)
    for i in range(1, len(devs)):
        diff = max(float((a - b).abs().max()) for a, b in zip(logits[devs[0]], logits[devs[i]]))
        print(f"max |logit difference| after the update, {devs[0]} vs {devs[i]}: {diff:.6f}")
        report[f"logit_diff_{devs[0]}_{devs[i]}"] = diff
    if args.json:
        open(args.json, "w").write(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
