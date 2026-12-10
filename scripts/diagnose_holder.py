#!/usr/bin/env python3
"""How rounds against the holding script are decided, in both seats.

For each (ego, opponent) pair it plays the eval set v2 and the full rounds with jittered spawns
and records, per round:
- how it ended: the ego's side won by elimination, lost by elimination, or timed out;
- the first contact between the ego and any enemy: who had the other in its own view first
  (or both on the same step), who fired first, the distance, and the ego's speed at the step
  an enemy first had it in view.

Run it with the agent and with scripted v4 against `scripted_v4_hold` in the ego seat, and with
the holder in the ego seat against them, to see whether the holder wins duels (peeker's
disadvantage) or rounds just time out.

    python scripts/diagnose_holder.py --pair runs/<run>/latest.pt:scripted_v4_hold --pair scripted_v4_hold:runs/<run>/latest.pt
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

from cs2rl.sim.env import GF, PF, FastSimConfig
from cs2rl.sim.opponents import OpponentPoolEnv
from cs2rl.sim.options import OptionMember, is_option_checkpoint, load_option_policy
from cs2rl.sim.scenarios import EVAL_V2_SCENARIOS, FULL_ROUND_SCENARIOS
from cs2rl.sim.scripted_teacher import enemies_in_view

_spec = importlib.util.spec_from_file_location("eval_sim_agent", Path(__file__).with_name("eval_sim_agent.py"))
es = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(es)


class SliceCounter:
    """Scripted counter to a holder, as the ego: scripted v4, but with no enemy in view it walks in a
    stop-and-go rhythm (`on` steps of the script's own movement, `off` steps standing), so it is
    slow enough to shoot accurately when a held angle opens. `after` steps into the round it starts
    slicing (before that it walks normally). The 6/6 rhythm fits the option set's 6-step
    commitment; 2/2 does not.
    """

    def __init__(self, env, on: int, off: int, after: int = 0) -> None:
        from cs2rl.models.action_space import ActionSpace
        from cs2rl.sim.scripted_teacher import ScriptedTeacherConfig

        self.env, self.on, self.off, self.after = env, on, off, after
        self.cfg = ScriptedTeacherConfig(aim_height=61.0, version=4)
        self.space = ActionSpace()

    def __call__(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        from cs2rl.sim.scripted_teacher import MOVE_SCRIPT, MOVE_STOP, scripted_action

        env = self.env
        step = env.globals[:, GF["step"]].astype(np.int64)
        view = enemies_in_view(env.players, env.players[:, 0, PF["los_mask"]]).any(axis=1)
        phase = (step - self.after) % (self.on + self.off)
        move = np.where((step >= self.after) & ~view & (phase >= self.on), MOVE_STOP, MOVE_SCRIPT)
        act = scripted_action(env, self.cfg, {"move": move})
        return {"pitch_bin": self.space.quantize_pitch(act["delta_pitch"]), "yaw_bin": self.space.quantize_yaw(act["delta_yaw"]), "buttons": act["buttons"]}


class CounterStrikeV4:
    """Scripted v4 with counter-strafing in fights (`ScriptedTeacherConfig.counter_strafe`), as the ego."""

    def __init__(self, env) -> None:
        import dataclasses

        from cs2rl.models.action_space import ActionSpace
        from cs2rl.sim.scripted_teacher import ScriptedTeacherConfig

        self.env, self.space = env, ActionSpace()
        self.cfg = dataclasses.replace(ScriptedTeacherConfig(aim_height=61.0, version=4), counter_strafe=True)

    def __call__(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        from cs2rl.sim.scripted_teacher import scripted_action

        act = scripted_action(self.env, self.cfg)
        return {"pitch_bin": self.space.quantize_pitch(act["delta_pitch"]), "yaw_bin": self.space.quantize_yaw(act["delta_yaw"]), "buttons": act["buttons"]}


COUNTERS = {"counter_slice2": (2, 2, 0), "counter_slice6": (6, 6, 0), "counter_slice2_late": (2, 2, 48), "counter_slice6_late": (6, 6, 48)}


def in_view_of(env, viewer: int, target: int) -> np.ndarray:
    """`[B]`: is `target` in the own view of the player in slot `viewer` (clear line, inside the field of view)."""
    p = env.max_players
    order = [viewer] + [j for j in range(p) if j != viewer]
    old = env.players[:, viewer, PF["los_mask"]].astype(np.int64)
    los = np.zeros(env.num_envs, dtype=np.int64)
    for k, j in enumerate(order):
        los |= ((old >> j) & 1) << k
    return enemies_in_view(env.players[:, order], los)[:, order.index(target)]


def play(ego: str, opponent: str, n: int, steps: int, seed: int, route_cache: bool) -> dict:
    scenarios = (*EVAL_V2_SCENARIOS, *FULL_ROUND_SCENARIOS)
    params = {("sim", "obs_live_compat"): 1, ("sim", "obs_nav_hint"): 2, ("sim", "obs_aim_hint"): 2,
              ("sim", "spawn_jitter_pos"): 32.0, ("sim", "spawn_jitter_yaw"): 20.0}  # fmt: skip
    if route_cache:
        params[("sim", "route_cache")] = 1.0
    cfg = FastSimConfig(num_envs=n, scenarios=scenarios, obs_mode="legal", seed=seed, retakes_as_elimination=True, params=params)
    if opponent in (*es.SCRIPTED, "fitted", "scripted_v4_hold"):
        env = OpponentPoolEnv(cfg, {opponent: 1.0}, seed=seed, teammates="scripted_v4")
    else:
        env = OpponentPoolEnv(cfg, {"league": 1.0}, seed=seed, teammates="scripted_v4")
        member = OptionMember(load_option_policy(opponent), torch.device("cpu"), greedy=True) if is_option_checkpoint(opponent) else es._trainer.greedy_actor(es._trainer.load_teacher(opponent, "cpu"), "cpu")
        env.set_league([member])
    if ego == "scripted_v4_cs":
        act = CounterStrikeV4(env)
    elif ego in COUNTERS:
        act = SliceCounter(env, *COUNTERS[ego])
    else:
        act = es.ego_actor(ego, env, torch.device("cpu"))
    obs, _ = env.reset(seed)
    p = env.max_players
    rec: list[dict] = []
    cur = [dict(first=None) for _ in range(n)]
    for _ in range(steps):
        team = env.players[:, :, PF["team"]]
        alive = env.players[:, :, PF["alive"]] > 0
        enemy = (team != team[:, :1]) & alive
        ego_sees = np.zeros(n, dtype=bool)
        seen_by_enemy = np.zeros(n, dtype=bool)
        for j in range(1, p):
            ego_sees |= enemy[:, j] & in_view_of(env, 0, j)
            seen_by_enemy |= enemy[:, j] & in_view_of(env, j, 0)
        speed = np.hypot(env.players[:, 0, PF["vel"]], env.players[:, 0, PF["vel"] + 1])
        dist = np.where(enemy, np.linalg.norm(env.players[:, :, PF["pos"] : PF["pos"] + 3] - env.players[:, :1, PF["pos"] : PF["pos"] + 3], axis=2), np.inf).min(axis=1)
        step = env.globals[:, GF["step"]]
        for b in np.flatnonzero((ego_sees | seen_by_enemy) & alive[:, 0]):
            c = cur[b]
            if c["first"] is None:
                c.update(first="both" if ego_sees[b] and seen_by_enemy[b] else "ego" if ego_sees[b] else "enemy",
                         dist=float(dist[b]), ego_speed=float(speed[b]), step=int(step[b]), fire_first=None)  # fmt: skip
        sc = env.globals[:, GF["scenario"]].astype(int)
        ego_team = env.globals[:, GF["ego_team"]].copy()
        obs, _, term, trunc, _ = env.step(act(obs))
        shots = env.players[:, :, PF["shots_fired"]] > 0
        for b in range(n):
            c = cur[b]
            if c["first"] is not None and c["fire_first"] is None:
                e_shot = bool(shots[b, 0])
                o_shot = bool((shots[b] & enemy[b]).any())
                if e_shot or o_shot:
                    c["fire_first"] = "both" if e_shot and o_shot else "ego" if e_shot else "enemy"
        for b in np.flatnonzero(term | trunc):
            winner = 0
            for row in env.events[b, : env.n_events[b]]:
                if int(row[0]) == 3:
                    winner = int(row[7])
            outcome = "timeout" if trunc[b] else "win" if winner == int(ego_team[b]) else "loss"
            rec.append({"scenario": scenarios[sc[b]].name, "outcome": outcome, **cur[b]})
            cur[b] = dict(first=None)
    return {"ego": ego, "opponent": opponent, "rounds": rec}


def summary(r: dict) -> str:
    rounds = r["rounds"]
    n = len(rounds)
    out = [f"ego {r['ego'].split('/')[-2] if '/' in r['ego'] else r['ego']} vs {r['opponent'].split('/')[-2] if '/' in r['opponent'] else r['opponent']}: {n} rounds"]
    for o in ("win", "loss", "timeout"):
        out.append(f"{o} {100 * sum(x['outcome'] == o for x in rounds) / n:.1f}%")
    contact = [x for x in rounds if x["first"] is not None]
    out.append(f"| contact in {100 * len(contact) / n:.0f}% of rounds")
    for who in ("ego", "enemy", "both"):
        sub = [x for x in contact if x["first"] == who]
        if sub:
            wins = 100 * sum(x["outcome"] == "win" for x in sub) / len(sub)
            out.append(f"| first in view: {who} {100 * len(sub) / len(contact):.0f}% (ego wins {wins:.0f}%)")
    for who in ("ego", "enemy", "both"):
        sub = [x for x in contact if x.get("fire_first") == who]
        if sub:
            wins = 100 * sum(x["outcome"] == "win" for x in sub) / len(sub)
            out.append(f"| fired first: {who} {100 * len(sub) / len(contact):.0f}% (ego wins {wins:.0f}%)")
    if contact:
        out.append(f"| first-contact distance p50 {np.median([x['dist'] for x in contact]):.0f} u; ego moving (>30 u/s) when first seen {100 * np.mean([x['ego_speed'] > 30 for x in contact]):.0f}%")
    return " ".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", action="append", required=True, metavar="EGO:OPPONENT")
    ap.add_argument("--envs", type=int, default=384)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=10_000)
    ap.add_argument("--route-cache", action="store_true")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    results = []
    for pair in args.pair:
        ego, opponent = pair.split(":", 1)
        r = play(ego, opponent, args.envs, args.steps, args.seed, args.route_cache)
        results.append(r)
        print(summary(r), flush=True)
    if args.json:
        Path(args.json).write_text(json.dumps(results))


if __name__ == "__main__":
    main()
