#!/usr/bin/env python3
"""Movement check for human-prior policies: can a recipe go and find an enemy?

The combat eval (`eval_human_prior_recipes.py`) can be won standing still, because the bot
walks into view. Here the bot holds its spawn (it still turns and shoots) and the scenarios
are the ones where the ego cannot see it from its own spawn, so a policy that does not
move cannot win. One episode per env, no auto-reset.

Per policy: wins, losses, timeouts; the share of episodes in which the ego ever gets a clear
line to the enemy; how much of the starting straight-line distance it closes (median, and
the share of episodes closing at least half); the share of steps with a move key and the
median speed. References: `idle`, `scripted_v2` (walks the path) and `scripted_v2_still`
(the same teacher with its move keys removed: aims and fires, never walks).

Usage: python scripts/eval_human_prior_movement.py --policy base=runs/human_prior_recipes/base/policy.pt \
           --out runs/human_prior_recipes --name movement
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cs2rl.models.action_space import ActionSpace
from cs2rl.sim import human_prior_eval as ev
from cs2rl.sim.human_prior_policy import TRAINABLE_BUTTONS


def search_scenarios() -> tuple:
    """Short duels whose players cannot see each other at spawn, plus the spawn-to-spawn 1v1s."""
    from cs2rl.sim.env import PF, FastSimConfig, FastSimVecEnv, default_sim_scenarios
    from cs2rl.sim.scenarios import FULL_ROUND_SCENARIOS

    cand = tuple(s for s in default_sim_scenarios() if s.kind == "duel") + tuple(s for s in FULL_ROUND_SCENARIOS if len(s.spawns) == 2)
    out = []
    for sc in cand:
        env = FastSimVecEnv(FastSimConfig(num_envs=1, scenarios=(sc,), obs_mode="legal", seed=0))
        env.reset(0)
        if env.players[0, 0, PF["los_mask"]] == 0:
            out.append(sc)
    return tuple(out)


def run(actor: ev.Actor, env, seed: int) -> dict:
    from cs2rl.sim.env import GF, PF

    obs, _ = env.reset(seed)
    n = env.num_envs
    done = np.ones(n, dtype=bool)
    live = np.ones(n, dtype=bool)
    pos = lambda j: env.players[:, j, PF["pos"] : PF["pos"] + 3]  # noqa: E731
    start = np.linalg.norm(pos(1) - pos(0), axis=1)
    nearest = start.copy()
    saw = np.zeros(n, dtype=bool)
    result = np.zeros(n, dtype=np.int64)  # 0 running, 1 win, 2 loss, 3 timeout
    move_steps = steps = 0
    speeds: list[np.ndarray] = []
    for _ in range(int(max(s.max_steps for s in env.scenarios)) + 2):
        if not live.any():
            break
        ego_team = env.globals[:, GF["ego_team"]].copy()
        d_pitch, d_yaw, btn = actor(obs, done)
        saw |= live & (env.players[:, 0, PF["los_mask"]] != 0)
        nearest = np.where(live, np.minimum(nearest, np.linalg.norm(pos(1) - pos(0), axis=1)), nearest)
        move_steps += int(btn[live][:, :4].any(axis=1).sum())
        steps += int(live.sum())
        speeds.append(np.hypot(env.players[live, 0, PF["vel"]], env.players[live, 0, PF["vel"] + 1]))
        buttons = np.zeros((n, 12), dtype=np.float32)
        buttons[:, TRAINABLE_BUTTONS] = btn
        obs, _, term, trunc, _ = env.step({"delta_pitch": d_pitch, "delta_yaw": d_yaw, "buttons": buttons})
        done = np.zeros(n, dtype=bool)
        for i in np.flatnonzero(live & (term | trunc).astype(bool)):
            winner = 0
            for row in env.events[i, : env.n_events[i]]:
                if int(row[0]) == 3:  # round_end
                    winner = int(row[7])
            result[i] = 3 if trunc[i] else 1 if winner == int(ego_team[i]) else 2
            live[i] = False
    if live.any():
        raise RuntimeError("some episodes did not finish")
    closed = (start - nearest) / start
    return {
        "episodes": n,
        "win_rate": float((result == 1).mean()), "loss_rate": float((result == 2).mean()), "timeout_rate": float((result == 3).mean()),
        "saw_enemy_rate": float(saw.mean()),
        "distance_closed_median": float(np.median(closed)), "closed_half_rate": float((closed >= 0.5).mean()),
        "move_key_rate": move_steps / max(steps, 1), "speed_median": float(np.median(np.concatenate(speeds))),
    }  # fmt: skip


def table(res: dict) -> str:
    rows = ["| run | episodes | win | loss | timeout | ever saw the enemy | distance closed (median) | closed half or more | move key | median speed u/s |", "|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in res["closed_loop"].items():
        se = 100 * np.sqrt(max(r["win_rate"] * (1 - r["win_rate"]), 1e-12) / r["episodes"])
        rows.append(
            f"| {name} | {r['episodes']} | {100 * r['win_rate']:.1f}% ± {se:.1f} | {100 * r['loss_rate']:.1f}% | {100 * r['timeout_rate']:.1f}% | "
            f"{100 * r['saw_enemy_rate']:.1f}% | {100 * r['distance_closed_median']:.0f}% | {100 * r['closed_half_rate']:.1f}% | "
            f"{100 * r['move_key_rate']:.1f}% | {r['speed_median']:.0f} |"
        )
    return "\n".join(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", action="append", default=[], metavar="NAME=CHECKPOINT")
    ap.add_argument("--agent", action="append", default=[], metavar="NAME=CHECKPOINT", help="a sim agent (option policy or low-level policy from train_sim_teacher.py), schema 5 observation")
    ap.add_argument("--set", choices=("check", "heldout"), default="check", help="check = the movement check's scenarios; heldout = SEARCH_HELDOUT_SCENARIOS")
    ap.add_argument("--decoder", action="append", default=[], choices=("greedy", "mean", "sampled"), help="default: mean and sampled")
    ap.add_argument(
        "--extra", action="append", default=[], choices=("keys", "start", "keys+start"),
        help="more mean-decoder rows: 'keys' draws the direction keys from their probabilities, 'start' forces forward for the first --start-steps steps of each episode",
    )
    ap.add_argument("--start-steps", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="movement")
    ap.add_argument("--num-envs", type=int, default=512)
    ap.add_argument("--skip-references", action="store_true")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()

    from cs2rl.sim.env import FastSimConfig, FastSimVecEnv
    from cs2rl.sim.scripted_teacher import ScriptedTeacherConfig, scripted_labels

    device = torch.device(args.device)
    if args.set == "heldout":
        from cs2rl.sim.scenarios import SEARCH_HELDOUT_SCENARIOS

        scenarios = SEARCH_HELDOUT_SCENARIOS
    else:
        scenarios = search_scenarios()
    if not scenarios:
        raise SystemExit("no scenario hides the enemy at spawn")
    params = {("sim", "obs_live_compat"): 1, ("bot", "move_mode"): 0}
    if args.agent:  # sim agents read the schema-5 observation
        params.update({("sim", "obs_nav_hint"): 2, ("sim", "obs_aim_hint"): 2})
    env = FastSimVecEnv(FastSimConfig(num_envs=args.num_envs, scenarios=scenarios, seed=args.seed, obs_mode="legal", auto_reset=False, params=params))
    space, n = ActionSpace(), args.num_envs
    res: dict = {"scenarios": [s.name for s in scenarios], "bot": "fitted bot holding its spawn (move_mode 0)", "num_envs": n, "seed": args.seed, "closed_loop": {}}

    def go(name: str, actor: ev.Actor) -> None:
        res["closed_loop"][name] = r = run(actor, env, args.seed)
        print(name, json.dumps(r), flush=True)

    if not args.skip_references:
        go("idle", lambda obs, done: (np.zeros(n, np.float32), np.zeros(n, np.float32), np.zeros((n, len(TRAINABLE_BUTTONS)), dtype=bool)))
        def teacher(still: bool, version: int = 2):
            cfg = ScriptedTeacherConfig(aim_height=61.0, version=version)

            def act(obs: np.ndarray, done: np.ndarray):
                lab = scripted_labels(env, space, cfg)
                btn = lab["buttons"][:, TRAINABLE_BUTTONS] > 0.5
                if still:
                    btn[:, :4] = False
                return lab["delta_pitch"], lab["delta_yaw"], btn

            return act

        go("scripted_v3", teacher(False, 3))
        go("scripted_v2", teacher(False))
        go("scripted_v2_still", teacher(True))
    for name, path in (p.split("=", 1) for p in args.policy):
        policy, history = ev.load_policy(path, device)
        for dec in args.decoder or ("mean", "sampled"):
            kw = {"aim_temperature": 0.5} if dec == "sampled" else {}
            go(f"{name}/{dec}", ev.policy_actor(policy, history, dec, device, n, env.obs_dim, args.seed, **kw))
        for extra in args.extra:
            kw = {"sample_keys": "keys" in extra, "force_forward_steps": args.start_steps if "start" in extra else 0}
            go(f"{name}/mean {extra}", ev.policy_actor(policy, history, "mean", device, n, env.obs_dim, args.seed, **kw))
    for name, path in (p.split("=", 1) for p in args.agent):
        from cs2rl.sim.options import EgoOptionDriver, is_option_checkpoint, load_option_policy

        for greedy in (True, False):
            if is_option_checkpoint(path):
                drive = EgoOptionDriver(env, load_option_policy(path, device), device, greedy=greedy)
            elif greedy:
                import importlib.util as _u

                spec = _u.spec_from_file_location("train_sim_teacher", Path(__file__).with_name("train_sim_teacher.py"))
                tr = _u.module_from_spec(spec)
                spec.loader.exec_module(tr)
                net = tr.load_teacher(path, device)

                def drive(obs, net=net, tr=tr):
                    with torch.no_grad():
                        p_, y_, b_, _, _ = net.act(torch.from_numpy(obs).to(device), greedy=True)
                    return tr.to_env_action(p_, y_, b_)
            else:
                continue

            def agent(obs: np.ndarray, done: np.ndarray, drive=drive):
                a = drive(obs)
                return space.dequantize_pitch(a["pitch_bin"]), space.dequantize_yaw(a["yaw_bin"]), a["buttons"][:, TRAINABLE_BUTTONS] > 0.5

            go(f"{name}/{'greedy' if greedy else 'sampled'}", agent)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.name}.json").write_text(json.dumps(res, indent=1))
    text = table(res)
    (out / f"{args.name}.md").write_text(text + "\n")
    print("scenarios:", ", ".join(res["scenarios"]))
    print(text, flush=True)


if __name__ == "__main__":
    main()
