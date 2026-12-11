#!/usr/bin/env python3
"""Why does an option policy stall in the movement check? Options, option age and critic value after contact.

Plays the movement check (`eval_human_prior_movement.py --set check`: the fitted bot holds its
spawn, the ego cannot see it from its own) with each option checkpoint, greedy, and records per
step for the ego: whether the enemy is in its own view, whether it has ever had a clear line to
the enemy ("contact"), the distance to the enemy, the option in force (move, engage), its age,
and the critic's value. Per checkpoint it prints, split by how the episode ended:
- the share of steps after first contact spent under each move option, and with fire held;
- the mean option age and how often a new option repeats the one it replaces;
- the critic value at first contact, 32 steps later and on the last step;
- the share of after-contact steps with the enemy in view, and the distance closed after contact.

    python scripts/diagnose_stall.py runs/sim_options_o3_s0/latest.pt runs/sim_options_o3_s2/latest.pt
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

from cs2rl.sim.env import GF, PF, FastSimConfig, FastSimVecEnv
from cs2rl.sim.options import OptionController, in_view_count, load_option_policy
from cs2rl.sim.scripted_teacher import (
    MOVE_BACK,
    MOVE_LEFT,
    MOVE_RIGHT,
    MOVE_SCRIPT,
    MOVE_STOP,
    ScriptedTeacherConfig,
    scripted_action,
)

_spec = importlib.util.spec_from_file_location("movement", Path(__file__).with_name("eval_human_prior_movement.py"))
mv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mv)

MOVES = {MOVE_SCRIPT: "script", MOVE_STOP: "stop", MOVE_LEFT: "left", MOVE_RIGHT: "right", MOVE_BACK: "back"}


@torch.no_grad()
def play(ckpt: str, n: int, seed: int) -> dict:
    scenarios = mv.search_scenarios()
    params = {("sim", "obs_live_compat"): 1, ("bot", "move_mode"): 0, ("sim", "obs_nav_hint"): 2, ("sim", "obs_aim_hint"): 2}
    env = FastSimVecEnv(FastSimConfig(num_envs=n, scenarios=scenarios, seed=seed, obs_mode="legal", auto_reset=False, params=params))
    policy = load_option_policy(ckpt, "cpu")
    cfg = ScriptedTeacherConfig(aim_height=61.0, version=getattr(policy, "executor_version", 4))
    ctrl = OptionController(n, env.max_players)
    obs, _ = env.reset(seed)
    pos = lambda j: env.players[:, j, PF["pos"] : PF["pos"] + 3]  # noqa: E731
    start = np.linalg.norm(pos(1) - pos(0), axis=1)
    live = np.ones(n, dtype=bool)
    contact = np.full(n, -1)  # step of first clear line, -1 before
    dist_at_contact = np.full(n, np.nan)
    result = np.zeros(n, dtype=np.int64)
    rows: list[dict] = []  # one per (env, step) after contact
    pre: list[dict] = []  # one per (env, step) before contact
    values: dict[int, list[float]] = {b: [] for b in range(n)}
    repeats = decisions = 0
    t = 0
    while live.any():
        ego_team = env.globals[:, GF["ego_team"]].copy()
        view = in_view_count(env, 0, cfg)
        due = ctrl.decision_points(env, 0, view) & (env.players[:, 0, PF["alive"]] > 0) & live
        m, e, tg, _, val = policy.act(torch.tensor(obs), torch.from_numpy(ctrl.extras(0, due)), greedy=True)
        idx = np.flatnonzero(due)
        if len(idx):
            old = ctrl.move[idx, 0].copy(), ctrl.engage[idx, 0].copy()
            mm, ee = m.numpy()[idx], e.numpy()[idx]
            started = env.globals[idx, GF["step"]] > 0
            repeats += int(((mm == old[0]) & (ee == old[1]) & started).sum())
            decisions += int(started.sum())
            ctrl.choose(0, idx, mm, ee, tg.numpy()[idx])
        d = np.linalg.norm(pos(1) - pos(0), axis=1)
        new_contact = live & (contact < 0) & (env.players[:, 0, PF["los_mask"]] != 0)
        contact[new_contact] = t
        dist_at_contact[new_contact] = d[new_contact]
        v = val.numpy()
        for b in np.flatnonzero(live & (contact < 0)):
            pre.append({"env": int(b), "move": int(ctrl.move[b, 0]), "hold": int(ctrl.engage[b, 0]), "dist": float(d[b]), "value": float(val[b]),
                        "speed": float(np.hypot(*env.players[b, 0, PF["vel"] : PF["vel"] + 2]))})  # fmt: skip
        for b in np.flatnonzero(live & (contact >= 0)):
            values[b].append(float(v[b]))
            rows.append({"env": int(b), "move": int(ctrl.move[b, 0]), "hold": int(ctrl.engage[b, 0]), "age": int(ctrl.age[b, 0]), "view": int(view[b] > 0), "dist": float(d[b])})
        action = scripted_action(env, cfg, ctrl.options(0))
        ctrl.advance(0)
        obs, _, term, trunc, _ = env.step({k: action[k] for k in ("delta_pitch", "delta_yaw", "buttons")})
        for i in np.flatnonzero(live & (term | trunc).astype(bool)):
            winner = 0
            for row in env.events[i, : env.n_events[i]]:
                if int(row[0]) == 3:
                    winner = int(row[7])
            result[i] = 3 if trunc[i] else 1 if winner == int(ego_team[i]) else 2
            live[i] = False
        t += 1
    sc = [scenarios[int(s)].name for s in env.globals[:, GF["scenario"]]]
    return {"ckpt": ckpt, "result": result, "contact": contact, "dist_at_contact": dist_at_contact, "rows": rows, "pre": pre, "values": values, "start": start,
            "repeat_share": repeats / max(decisions, 1), "scenario": sc}  # fmt: skip


def report(r: dict) -> dict:
    out: dict = {"ckpt": r["ckpt"], "repeat_share": round(r["repeat_share"], 3), "by_outcome": {}}
    res, rows = r["result"], r["rows"]
    for code, name in ((1, "win"), (2, "loss"), (3, "timeout")):
        envs = set(np.flatnonzero((res == code) & (r["contact"] >= 0)).tolist())
        sub = [x for x in rows if x["env"] in envs]
        if not sub:
            continue
        moves = np.array([x["move"] for x in sub])
        vals = [r["values"][b] for b in envs]
        end_dist = {b: [x["dist"] for x in sub if x["env"] == b] for b in envs}
        closed = [1 - min(ds) / r["dist_at_contact"][b] for b, ds in end_dist.items() if ds]
        out["by_outcome"][name] = {
            "episodes_with_contact": len(envs),
            "of_episodes": int((res == code).sum()),
            "steps_after_contact_mean": round(len(sub) / len(envs), 1),
            "move_share": {MOVES[k]: round(float((moves == k).mean()), 3) for k in MOVES},
            "hold_fire_share": round(float(np.mean([x["hold"] for x in sub])), 3),
            "enemy_in_view_share": round(float(np.mean([x["view"] for x in sub])), 3),
            "mean_option_age": round(float(np.mean([x["age"] for x in sub])), 2),
            "dist_at_contact_median": round(float(np.nanmedian([r["dist_at_contact"][b] for b in envs])), 0),
            "closed_after_contact_median": round(float(np.median(closed)), 3),
            "value_at_contact": round(float(np.mean([v[0] for v in vals])), 3),
            "value_32_after": round(float(np.mean([v[min(32, len(v) - 1)] for v in vals])), 3),
            "value_last": round(float(np.mean([v[-1] for v in vals])), 3),
        }
    no_contact = r["contact"] < 0
    envs = set(np.flatnonzero(no_contact).tolist())
    sub = [x for x in r["pre"] if x["env"] in envs]
    nc: dict = {"n": len(envs), "timeouts": int((no_contact & (res == 3)).sum())}
    if sub:
        moves = np.array([x["move"] for x in sub])
        closest = {b: min(x["dist"] for x in sub if x["env"] == b) for b in envs}
        nc.update({
            "move_share": {MOVES[k]: round(float((moves == k).mean()), 3) for k in MOVES},
            "hold_fire_share": round(float(np.mean([x["hold"] for x in sub])), 3),
            "speed_median": round(float(np.median([x["speed"] for x in sub])), 0),
            "closed_median": round(float(np.median([1 - closest[b] / r["start"][b] for b in envs])), 3),
            "value_mean": round(float(np.mean([x["value"] for x in sub])), 3),
        })  # fmt: skip
    out["no_contact_episodes"] = nc
    scen: dict[str, list[int]] = {}
    for s, x in zip(r["scenario"], res):
        scen.setdefault(s, []).append(int(x))
    out["timeout_share_by_scenario"] = {s: round(float(np.mean(np.array(v) == 3)), 2) for s, v in sorted(scen.items())}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--envs", type=int, default=384)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    reps = []
    for c in args.ckpts:
        rep = report(play(c, args.envs, args.seed))
        reps.append(rep)
        print(json.dumps(rep, indent=1), flush=True)
    if args.json:
        Path(args.json).write_text(json.dumps(reps, indent=1))


if __name__ == "__main__":
    main()
