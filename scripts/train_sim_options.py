#!/usr/bin/env python3
"""Train an option policy: it chooses what to do, scripted teacher version 4 executes it.

See `cs2rl.sim.options` for the options, the commitment rule and the executor. PPO runs on
every step for the value but the policy loss only counts decision points (the steps where
the controller asked for a new option), so one decision is credited with the reward of the
steps it controlled.

Round end: a team wins by eliminating the other. A round that hits its step limit is a loss
for the ego (reward -1.5, the same as a lost round): without the bomb there is nothing to
defend, and a team that hides must not come out ahead. Evaluations count a timeout as a win
for neither side. With gamma 0.995 that charge is nearly invisible early in a long round
(-1.5 at step 960 is worth about -0.01 at spawn), so `--time-charge X` also charges the ego
X / (the scenario's step limit) on every step: a round that runs out costs X more, paid as
the clock runs rather than at the end.

Opponents per episode (`--opponents`): scripted v4, a v4 that walks for a random 0-6 s and
then holds its angle (`scripted_v4_hold`), older scripts, the fitted bot, and the league:
frozen snapshots of this policy plus fixed checkpoints given with `--fixed-league`.

Resumable across job limits with `--resume`, like `train_sim_teacher.py`.

    python scripts/train_sim_options.py --out runs/sim_options_o1_s0 --resume --minutes 108 --seed 0 \\
        --fixed-league runs/sim_agent_a4_s0/latest.pt
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from cs2rl.sim.env import GF, PF, FastSimConfig
from cs2rl.sim.fingerprint import compute_fingerprint
from cs2rl.sim.human_prior_policy import OBS_BOMB
from cs2rl.sim.opponents import KINDS, OpponentPoolEnv
from cs2rl.sim.options import (
    EXTRA,
    OptionMember,
    OptionPolicy,
    atomic_save,
    in_view_count,
    in_view_counts,
    load_option_policy,
    save_option_policy,
)
from cs2rl.sim.scenarios import EVAL_V2_SCENARIOS, FULL_ROUND_SCENARIOS, SEARCH_TRAIN_SCENARIOS
from cs2rl.sim.scripted_teacher import ScriptedTeacherConfig, scripted_action, scripted_action_rust

_spec = importlib.util.spec_from_file_location("train_sim_teacher", Path(__file__).with_name("train_sim_teacher.py"))
_trainer = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_trainer)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=100.0, help="this job's time budget")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--num-envs", type=int, default=4096)
    ap.add_argument("--rollout", type=int, default=64)
    ap.add_argument("--max-env-steps", type=float, default=300e6)
    ap.add_argument("--min-steps", type=int, default=6, help="an option holds at least this many steps unless an event ends it")
    ap.add_argument("--opponents", default="scripted_v4:0.25,scripted_v4_hold:0.2,scripted_v2:0.05,fitted:0.05,league:0.45")
    ap.add_argument("--executor-version", type=int, default=4, choices=[4, 5], help="scripted version that executes the options (5 = with counter-strafing); stored in the checkpoints")
    ap.add_argument("--route-cache", action="store_true", help="reuse each player's A* path while its end nodes are unchanged (exact, about 2x faster steps; needs a crate built with it)")
    ap.add_argument("--hold-start-share", type=float, default=0.0, help="share of holding opponents that hold from the first step")
    ap.add_argument("--search-weight", type=int, default=0, help="add SEARCH_TRAIN_SCENARIOS (enemy holds from the start) once each, with every other scenario repeated this many times; 0 = off")
    ap.add_argument("--fixed-league", action="append", default=[], help="checkpoints always in the league (option or low-level policies)")
    ap.add_argument("--league-every", type=int, default=25)
    ap.add_argument("--league-size", type=int, default=8)
    ap.add_argument("--timeout-reward", type=float, default=-1.5)
    ap.add_argument("--bomb", action="store_true",
                    help="bomb rules (plant, defuse, CT wins on time with no plant) in retakes and rounds of 40 s or more, and observation schema 6; the league holds schema-6 policies only")
    ap.add_argument("--perceive", action="store_true",
                    help="observation schema 7 (eyes + brain): enemies only through perceived detections with the --perc-* errors and the radar (dropped out per episode); needs --rust-executor")
    ap.add_argument("--radar-dropout", type=float, default=0.5, help="share of episodes with the radar's team spotting off (--perceive)")
    ap.add_argument("--perc-sound", action="store_true", help="keep sound in schema 7 (the sound ablation only; live has none)")
    ap.add_argument("--perc", default="", help="perception errors as name=value,... over miss, miss_per_km, yaw_sd, pitch_sd, dist_sd, fp_rate, delay (--perceive)")
    ap.add_argument("--init", default=None, help="start from this option policy's weights (same objective block; fresh optimizer and league; ignored when resuming)")
    ap.add_argument("--sim-param", action="append", default=[], metavar="GROUP.NAME=VALUE",
                    help="extra core parameter, e.g. combat.recoil_scale=1.0 to match runs made before a fitted value changed")
    ap.add_argument("--time-charge", type=float, default=0.0, help="total charged per full round, spread evenly over its steps (0 = off)")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--minibatches", type=int, default=8)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rust-executor", action="store_true",
                    help="scripted players and option execution in the Rust core (same actions; league members asked once per step)")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--league-device", default=None,
                    help="device for league members (default --device); their batches are small, so cpu avoids the per-call cost of mps")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    league_device = torch.device(args.league_device or args.device)
    # Skip torch.distributions argument checks: each one syncs the GPU, and they never change a value.
    torch.distributions.Distribution.set_default_validate_args(False)
    params = {
        ("sim", "obs_live_compat"): 1.0, ("sim", "obs_nav_hint"): 2.0, ("sim", "obs_aim_hint"): 2.0,
        ("sim", "spawn_jitter_pos"): 32.0, ("sim", "spawn_jitter_yaw"): 20.0, ("sim", "timeout_penalty"): args.timeout_reward,
    }  # fmt: skip
    if args.route_cache:
        params[("sim", "route_cache")] = 1.0
    for item in args.sim_param:
        key, value = item.split("=")
        group, name = key.split(".")
        params[(group, name)] = float(value)
    if args.bomb:
        params[("sim", "bomb")] = 1.0
        params[("sim", "obs_bomb")] = 1.0
    if args.perceive:
        if not args.rust_executor:
            raise SystemExit("--perceive needs --rust-executor (the Python executor reads true positions)")
        params[("sim", "perceive")] = 1.0
        params[("sim", "radar_dropout")] = args.radar_dropout
        params[("sim", "perc_sound")] = float(args.perc_sound)
        if args.fixed_league:
            raise SystemExit("--perceive: fixed league checkpoints read another observation schema; train against the run's own snapshots")
        for item in filter(None, args.perc.split(",")):
            name, value = item.split("=")
            params[("sim", f"perc_{name}")] = float(value)
    base = (*FULL_ROUND_SCENARIOS, *EVAL_V2_SCENARIOS)
    search = SEARCH_TRAIN_SCENARIOS if args.search_weight else ()
    scenarios = (*base, *search)
    cfg = FastSimConfig(num_envs=args.num_envs, scenarios=scenarios, seed=args.seed, obs_mode="legal", params=params, retakes_as_elimination=True)
    shares = {k: float(v) for k, v in (item.split(":") for item in args.opponents.split(","))}
    env = OpponentPoolEnv(
        cfg, shares, teammates="scripted_v4", seed=args.seed, option_min_steps=args.min_steps,
        hold_start_share=args.hold_start_share, search_scenarios=tuple(s.name for s in search), rust_executor=args.rust_executor,
    )  # fmt: skip
    if search:
        # Scenario weights by repetition: the base set `search_weight` times, each search scenario once.
        env.core.set_allowed_scenarios(list(range(len(base))) * args.search_weight + list(range(len(base), len(scenarios))))
    fingerprint = compute_fingerprint(env.max_players, "legal", True, nav_hint=2, aim_hint=2, bomb_obs=args.bomb, perceive=args.perceive)
    executor = ScriptedTeacherConfig(aim_height=61.0, version=args.executor_version)
    step_charge = np.array([args.time_charge / max(s.max_steps, 1) for s in scenarios], dtype=np.float32)

    def ego_view() -> np.ndarray:
        return in_view_counts(env)[:, 0] if args.rust_executor else in_view_count(env, 0, executor)

    def ego_action() -> dict[str, np.ndarray]:
        return (scripted_action_rust if args.rust_executor else scripted_action)(env, executor, ctrl.options(0))

    policy = OptionPolicy(objective=OBS_BOMB if args.bomb else 0).to(device)
    if args.init and not (args.resume and (out / "state.pt").exists()):
        init = load_option_policy(args.init, device)
        if init.net.objective != policy.net.objective:
            raise SystemExit(f"--init {args.init}: objective block {init.net.objective}, this run {policy.net.objective}")
        policy.load_state_dict(init.state_dict())
        print(f"initialised from {args.init}", flush=True)
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)

    def load_fixed(path: str):
        try:
            member = load_option_policy(path, league_device)
        except ValueError:
            if args.bomb:
                raise SystemExit(f"{path}: a low-level policy cannot read the schema-6 observation; --bomb takes option policies trained with --bomb")
            return _trainer.greedy_actor(_trainer.load_teacher(path, league_device), league_device)
        if member.net.objective != policy.net.objective:
            raise SystemExit(f"{path}: observation schema does not match this run (objective block {member.net.objective} vs {policy.net.objective})")
        return OptionMember(member, league_device)

    fixed = [load_fixed(p) for p in args.fixed_league]
    snaps: list[dict] = []

    def frozen(state: dict) -> OptionPolicy:
        net = copy.deepcopy(policy).to(league_device).eval()
        net.load_state_dict(state)
        for prm in net.parameters():
            prm.requires_grad_(False)
        return net

    def refresh_league() -> None:
        env.set_league(fixed + [OptionMember(frozen(s), league_device, executor_version=args.executor_version) for s in snaps])

    update = env_steps = 0
    minutes_before = 0.0
    state_path = out / "state.pt"
    if args.resume and state_path.is_file():
        st = torch.load(state_path, map_location=device, weights_only=False)
        policy.load_state_dict(st["policy"])
        opt.load_state_dict(st["opt"])
        update, env_steps, minutes_before, snaps = st["update"], st["env_steps"], st["minutes"], st["league"]
        log = (out / "metrics.jsonl").open("a")
        print(f"resumed at update {update}, {env_steps:,} env steps, {len(snaps)} league snapshots", flush=True)
    else:
        (out / "config.json").write_text(json.dumps({**vars(args), "obs_dim": env.obs_dim, "scenarios": [s.name for s in scenarios]}, indent=1))
        log = (out / "metrics.jsonl").open("w")
    if fixed or snaps:
        refresh_league()

    def save_state() -> None:
        atomic_save({"policy": policy.state_dict(), "opt": opt.state_dict(), "update": update, "env_steps": env_steps, "league": snaps,
                     "minutes": minutes_before + (time.time() - start) / 60}, state_path)  # fmt: skip
        save_option_policy(
            out / "latest.pt", policy, obs_dim=env.obs_dim, obs_fingerprint=fingerprint, update=update, env_steps=env_steps, executor_version=args.executor_version
        )

    b, t = args.num_envs, args.rollout
    buf = {
        "obs": torch.zeros((t, b, env.obs_dim), device=device), "extra": torch.zeros((t, b, EXTRA), device=device),
        "m": torch.zeros((t, b), dtype=torch.long, device=device), "e": torch.zeros((t, b), dtype=torch.long, device=device),
        "tg": torch.zeros((t, b), dtype=torch.long, device=device), "logp": torch.zeros((t, b), device=device),
        "val": torch.zeros((t, b), device=device), "due": torch.zeros((t, b), device=device), "rew": torch.zeros((t, b), device=device),
        "term": torch.zeros((t, b), device=device), "trunc": torch.zeros((t, b), device=device),
    }  # fmt: skip
    obs_np, _ = env.reset(args.seed + update)
    stats = _trainer.EpisodeStats(b)
    start = time.time()
    ctrl = env.ctrl
    while time.time() - start < args.minutes * 60 and env_steps < args.max_env_steps:
        update += 1
        stats.reset()
        by_kind = np.zeros((len(KINDS), 3))
        decisions = option_steps = 0
        for i in range(t):
            alive = env.players[:, 0, PF["alive"]] > 0
            due = ctrl.decision_points(env, 0, ego_view()) & alive
            extra = ctrl.extras(0, due)
            # A copy: on CPU `from_numpy(...).to("cpu")` would share memory with the env's observation
            # buffer, which `env.step` overwrites in place before this step is stored.
            obs = torch.tensor(obs_np, device=device)
            ex = torch.from_numpy(extra).to(device)
            with torch.no_grad():
                m, e, tg, logp, val = policy.act(obs, ex)
            idx = np.flatnonzero(due)
            if len(idx):
                ctrl.choose(0, idx, m.cpu().numpy()[idx], e.cpu().numpy()[idx], tg.cpu().numpy()[idx])
            decisions += len(idx)
            option_steps += int(alive.sum())
            action = ego_action()
            ctrl.advance(0)
            ego_team = env.globals[:, GF["ego_team"]].copy()
            kind = env.kind.copy()
            charge = step_charge[env.globals[:, GF["scenario"]].astype(np.int64)]
            obs_np, reward, term, trunc, _ = env.step({k: action[k] for k in ("delta_pitch", "delta_yaw", "buttons")})
            stats.update(env, ego_team, reward, term, trunc)
            for bb in np.flatnonzero(term | trunc):
                winner = 0
                for row in env.events[bb, : env.n_events[bb]]:
                    if int(row[0]) == 3:
                        winner = int(row[7])
                by_kind[kind[bb], 2 if trunc[bb] else 0 if winner == int(ego_team[bb]) else 1] += 1
            for k, v in (("obs", obs), ("extra", ex), ("m", m), ("e", e), ("tg", tg), ("logp", logp), ("val", val)):
                buf[k][i] = v
            buf["due"][i] = torch.from_numpy(due.astype(np.float32)).to(device)
            buf["rew"][i] = torch.from_numpy(reward.astype(np.float32) - charge).to(device)
            buf["term"][i] = torch.from_numpy(term.astype(np.float32)).to(device)
            buf["trunc"][i] = torch.from_numpy(trunc.astype(np.float32)).to(device)
        env_steps += t * b
        with torch.no_grad():
            alive = env.players[:, 0, PF["alive"]] > 0
            due_next = ctrl.decision_points(env, 0, ego_view()) & alive
            _, _, _, last_val = policy.dists(torch.from_numpy(obs_np).to(device), torch.from_numpy(ctrl.extras(0, due_next)).to(device))
            adv = torch.zeros((t, b), device=device)
            gae = torch.zeros(b, device=device)
            for i in reversed(range(t)):
                next_val = last_val if i == t - 1 else buf["val"][i + 1]
                boot = torch.where(buf["trunc"][i] > 0, buf["val"][i], next_val) * (1.0 - buf["term"][i])
                delta = buf["rew"][i] + args.gamma * boot - buf["val"][i]
                cont = (1.0 - buf["term"][i]) * (1.0 - buf["trunc"][i])
                gae = delta + args.gamma * args.lam * cont * gae
                adv[i] = gae
            ret = adv + buf["val"]
        flat = {k: v.reshape(t * b, *v.shape[2:]) for k, v in buf.items()}
        f_adv, f_ret = adv.reshape(-1), ret.reshape(-1)
        dmask = flat["due"]
        f_adv = (f_adv - f_adv[dmask > 0].mean()) / (f_adv[dmask > 0].std() + 1e-8)
        kls, ents = [], []
        for _ in range(args.epochs):
            for mb in torch.randperm(t * b, device=device).chunk(args.minibatches):
                logp, ent, val = policy.evaluate(flat["obs"][mb], flat["extra"][mb], flat["m"][mb], flat["e"][mb], flat["tg"][mb])
                d = dmask[mb]
                nd = d.sum().clamp_min(1.0)
                ratio = (logp - flat["logp"][mb]).exp()
                pg = -(torch.min(ratio * f_adv[mb], ratio.clamp(1 - args.clip, 1 + args.clip) * f_adv[mb]) * d).sum() / nd
                vloss = 0.5 * (val - f_ret[mb]).pow(2).mean()
                loss = pg + 0.5 * vloss - args.ent_coef * (ent * d).sum() / nd
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                opt.step()
                kls.append(float(((flat["logp"][mb] - logp.detach()) * d).sum() / nd))
                ents.append(float((ent.detach() * d).sum() / nd))
        if update % args.league_every == 0:
            snaps.append(copy.deepcopy(policy.state_dict()))
            snaps = snaps[-args.league_size :]
            refresh_league()
        chosen = flat["due"] > 0
        row = {
            "update": update, "env_steps": env_steps, "minutes": minutes_before + (time.time() - start) / 60,
            "kl": float(np.mean(kls)), "entropy": float(np.mean(ents)), "value_loss": float(vloss), "league": len(fixed) + len(snaps),
            "mean_option_steps": option_steps / max(decisions, 1),
            "move_share": torch.bincount(flat["m"][chosen], minlength=5).float().div(chosen.sum().clamp_min(1)).tolist(),
            "hold_fire_share": float(flat["e"][chosen].float().mean()) if chosen.any() else 0.0,
            "second_target_share": float(flat["tg"][chosen].float().mean()) if chosen.any() else 0.0,
            "win_by_kind": {KINDS[k]: [int(x) for x in by_kind[k]] for k in range(len(KINDS)) if by_kind[k].sum()},
            **stats.summary(),
        }  # fmt: skip
        log.write(json.dumps(row) + "\n")
        log.flush()
        if update % 5 == 1:
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if k not in ("win_by_kind",)}, flush=True)
            save_state()
    save_state()
    log.close()
    done = env_steps >= args.max_env_steps
    print(f"{'FINISHED' if done else 'stopped at this job time budget'}: update {update}, {env_steps:,} env steps" + ("" if done else "; run again with --resume"), flush=True)


if __name__ == "__main__":
    main()
