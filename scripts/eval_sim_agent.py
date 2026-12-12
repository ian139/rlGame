#!/usr/bin/env python3
"""Head-to-head evaluation of a sim agent against policy-driven opponents.

The ego seat is played by `--ego` (a checkpoint from `train_sim_teacher.py`, decoded
greedily, or `scripted_v3` / `scripted_v2` / `scripted_v1`); every enemy is driven by `--opponent`
(`scripted_v2`, `scripted_v1`, `fitted`, or a checkpoint) and the ego's teammates by scripted
v2. Scenarios: eval set v2 and the full rounds. The scenarios are not mirror images, so the
number to compare an agent with is the same seat played by scripted v2, not 50%.

Besides wins per scenario it reports how the ego plays, so a win rate can be read against
how it was earned: share of steps with a move key, median speed, yaw turn sizes with and
without an enemy in view, the share of no-enemy steps that are near-maximum turns
(spinning), and the share of steps with fire held.

    python scripts/eval_sim_agent.py --ego runs/sim_agent_a1_s0/latest.pt --ego scripted_v2 --opponent scripted_v2
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

from cs2rl.models.action_space import ActionSpace
from cs2rl.sim.env import GF, PF, FastSimConfig
from cs2rl.sim.opponents import OpponentPoolEnv
from cs2rl.sim.scenarios import EVAL_V2_SCENARIOS, FULL_ROUND_SCENARIOS
from cs2rl.sim.scripted_teacher import ScriptedTeacherConfig, enemies_in_view, scripted_labels

_spec = importlib.util.spec_from_file_location("train_sim_teacher", Path(__file__).with_name("train_sim_teacher.py"))
_trainer = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_trainer)

SCRIPTED = {
    "scripted_v5": ScriptedTeacherConfig(aim_height=61.0, version=5),
    "scripted_v4": ScriptedTeacherConfig(aim_height=61.0, version=4),
    "scripted_v3": ScriptedTeacherConfig(aim_height=61.0, version=3),
    "scripted_v2": ScriptedTeacherConfig(aim_height=61.0, version=2),
    "scripted_v1": ScriptedTeacherConfig(aim_height=61.0),
}


OPTION_GREEDY = True  # option policies: greedy choices (set False by --option-sampled)
ROUTE_CACHE = False  # set by --route-cache
BOMB = False  # set by --bomb
PERCEIVE: dict = {}  # set by --perceive / --perc


def ego_actor(spec: str, env, device: torch.device):
    """`obs -> action dict` for the ego seat."""
    from cs2rl.sim.opponents import HOLD_AFTER_MAX
    from cs2rl.sim.options import EgoOptionDriver, is_option_checkpoint, load_option_policy

    space = ActionSpace()
    rust = bool(PERCEIVE)  # schema 7: everyone acts on what they perceive, which only the Rust executor does
    if spec == "scripted_v4_hold":
        return EgoOptionDriver(env, None, device, hold_after_max=HOLD_AFTER_MAX, rust_executor=rust)
    if spec not in SCRIPTED and is_option_checkpoint(spec):
        return EgoOptionDriver(env, load_option_policy(spec, device), device, greedy=OPTION_GREEDY, rust_executor=rust)
    if spec in SCRIPTED and rust:
        from cs2rl.sim.scripted_teacher import scripted_action_rust

        def scripted(obs: np.ndarray, cfg=SCRIPTED[spec]):
            a = scripted_action_rust(env, cfg)
            return {"pitch_bin": space.quantize_pitch(a["delta_pitch"]), "yaw_bin": space.quantize_yaw(a["delta_yaw"]), "buttons": a["buttons"]}

        return scripted
    if spec in SCRIPTED:
        return lambda obs: {k: v for k, v in scripted_labels(env, space, SCRIPTED[spec]).items() if k in ("pitch_bin", "yaw_bin", "buttons")}
    policy = _trainer.load_teacher(spec, device)

    @torch.no_grad()
    def act(obs: np.ndarray):
        pitch, yaw, btn, _, _ = policy.act(torch.from_numpy(obs).to(device), greedy=True)
        return _trainer.to_env_action(pitch, yaw, btn)

    return act


def run(ego: str, opponent: str, scenarios, n: int, steps: int, seed: int, device: torch.device, nav_hint: int = 0, teammates: str = "scripted_v2",
        aim_hint: int = 0, jitter: tuple[float, float] = (0.0, 0.0)) -> dict:  # fmt: skip
    params = {("sim", "obs_live_compat"): 1, ("sim", "obs_nav_hint"): nav_hint, ("sim", "obs_aim_hint"): aim_hint}
    params.update({("sim", "spawn_jitter_pos"): jitter[0], ("sim", "spawn_jitter_yaw"): jitter[1]})
    if ROUTE_CACHE:
        params[("sim", "route_cache")] = 1.0
    if BOMB:
        params.update({("sim", "bomb"): 1.0, ("sim", "obs_bomb"): 1.0})
    params.update(PERCEIVE)
    cfg = FastSimConfig(num_envs=n, scenarios=scenarios, obs_mode="legal", seed=seed, retakes_as_elimination=True, params=params)
    if opponent in (*SCRIPTED, "fitted", "scripted_v4_hold"):
        env = OpponentPoolEnv(cfg, {opponent: 1.0}, seed=seed, teammates=teammates, rust_executor=bool(PERCEIVE))
    else:
        from cs2rl.sim.options import OptionMember, is_option_checkpoint, load_option_policy

        env = OpponentPoolEnv(cfg, {"league": 1.0}, seed=seed, teammates=teammates, rust_executor=bool(PERCEIVE))
        if is_option_checkpoint(opponent):
            env.set_league([OptionMember(load_option_policy(opponent, device), device, greedy=OPTION_GREEDY)])
        else:
            env.set_league([_trainer.greedy_actor(_trainer.load_teacher(opponent, device), device)])
    space = ActionSpace()
    act = ego_actor(ego, env, device)
    obs, _ = env.reset(seed)
    tally = np.zeros((len(scenarios), 3), dtype=np.int64)  # win, loss, timeout
    length = np.zeros(len(scenarios))
    age = np.zeros(n, dtype=np.int64)
    rec: dict[str, list[np.ndarray]] = {k: [] for k in ("yaw_view", "yaw_noview", "move", "speed", "fire", "goal")}
    goal = np.zeros(n, dtype=np.uint8)
    for _ in range(steps):
        sc = env.globals[:, GF["scenario"]].astype(int).copy()
        ego_team = env.globals[:, GF["ego_team"]].copy()
        me = env.players[:, 0]
        alive = me[:, PF["alive"]] > 0
        seen = enemies_in_view(env.players, me[:, PF["los_mask"]]).any(axis=1)
        a = act(obs)
        dy = np.abs(space.dequantize_yaw(a["yaw_bin"]))
        rec["yaw_view"].append(dy[alive & seen])
        rec["yaw_noview"].append(dy[alive & ~seen])
        rec["move"].append(a["buttons"][alive, :4].any(axis=1))
        rec["fire"].append(a["buttons"][alive, 7] > 0.5)
        env.core.ego_goal_kinds(goal)
        rec["goal"].append(goal[alive & ~seen].copy())
        rec["speed"].append(np.hypot(me[alive, PF["vel"]], me[alive, PF["vel"] + 1]))
        obs, _, term, trunc, _ = env.step(a)
        age += 1
        for b in np.flatnonzero(term | trunc):
            winner = 0
            for row in env.events[b, : env.n_events[b]]:
                if int(row[0]) == 3:  # round_end
                    winner = int(row[7])
            tally[sc[b], 2 if trunc[b] else 0 if winner == int(ego_team[b]) else 1] += 1
            length[sc[b]] += age[b]
            age[b] = 0
    r = {k: np.concatenate(v) for k, v in rec.items()}
    total = tally.sum(axis=0)
    out = {
        "ego": ego, "opponent": opponent, "episodes": int(total.sum()),
        "win_rate": float(total[0] / total.sum()), "loss_rate": float(total[1] / total.sum()), "timeout_rate": float(total[2] / total.sum()),
        # Scenarios finish at different speeds; the unweighted mean over scenarios is the fair summary.
        "win_rate_scenario_mean": float(np.mean(tally[:, 0] / np.maximum(tally.sum(axis=1), 1))),
        # The enemy team's wins (the ego's losses); a timeout is a win for neither side.
        "loss_rate_scenario_mean": float(np.mean(tally[:, 1] / np.maximum(tally.sum(axis=1), 1))),
        "per_scenario": {
            s.name: {"episodes": int(t.sum()), "win": float(t[0] / max(t.sum(), 1)), "timeout": float(t[2] / max(t.sum(), 1)), "mean_steps": float(ln / max(t.sum(), 1))}
            for s, t, ln in zip(scenarios, tally, length)
        },
        "move_key_share": float(r["move"].mean()), "speed_median": float(np.median(r["speed"])), "fire_key_share": float(r["fire"].mean()),
        "yaw_in_view_p50_p90_p99": [float(np.percentile(r["yaw_view"], q)) for q in (50, 90, 99)],
        "yaw_no_view_p50_p90_p99": [float(np.percentile(r["yaw_noview"], q)) for q in (50, 90, 99)],
        "spin_share_no_view": float((r["yaw_noview"] > 40.0).mean()),
        # Where the ego's legal goal comes from on steps with no enemy in view: remembered sighting or sound, scenario enemy spawn, fixed map point.
        "legal_goal_source_no_view": {k: float((r["goal"] == i).mean()) for i, k in ((1, "memory"), (2, "enemy_spawn"), (3, "map_point"))},
    }  # fmt: skip
    if getattr(act, "policy", None) is not None:
        out["mean_option_steps"] = act.mean_option_steps()
    if min(t.sum() for t in tally) == 0:
        raise RuntimeError("a scenario finished no episode; raise --steps")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ego", action="append", required=True, help="checkpoint, scripted_v2 or scripted_v1 (repeatable)")
    ap.add_argument("--opponent", action="append", default=[], help="scripted_v2 (default), scripted_v1, fitted or a checkpoint (repeatable)")
    ap.add_argument("--nav-hint", type=int, default=0, help="observation schema 4 (for agents trained with it); 2 when a checkpoint is the opponent")
    ap.add_argument("--aim-hint", type=int, default=0, help="observation schema 5 (for agents trained with it)")
    ap.add_argument("--jitter-pos", type=float, default=32.0, help="random spawn offset, units (+-); 0 with --jitter-yaw 0 = the scenarios exactly as written")
    ap.add_argument("--jitter-yaw", type=float, default=20.0, help="random spawn yaw offset, degrees (+-)")
    ap.add_argument("--teammates", default="scripted_v2")
    ap.add_argument("--route-cache", action="store_true", help="exact A* path cache (faster; needs a crate built with it)")
    ap.add_argument("--sim-param", action="append", default=[], metavar="GROUP.NAME=VALUE", help="extra core parameter, e.g. combat.recoil_scale=1.0")
    ap.add_argument("--perceive", action="store_true", help="observation schema 7 (eyes + brain); every player perceives with the --perc errors; scripted players need the Rust executor")
    ap.add_argument("--radar-dropout", type=float, default=0.0, help="share of episodes with the radar off (--perceive)")
    ap.add_argument("--perc", default="", help="perception errors as name=value,... (see train_sim_options.py)")
    ap.add_argument("--bomb", action="store_true", help="bomb rules and observation schema 6 (for agents trained with --bomb)")
    ap.add_argument("--option-sampled", action="store_true", help="option policies sample their choices instead of taking the most likely one")
    ap.add_argument("--envs", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=10_000)
    ap.add_argument("--json", default=None)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    global OPTION_GREEDY, ROUTE_CACHE, BOMB
    OPTION_GREEDY = not args.option_sampled
    ROUTE_CACHE = args.route_cache
    BOMB = args.bomb
    for item in args.sim_param:
        key, value = item.split("=")
        group, name = key.split(".")
        PERCEIVE[(group, name)] = float(value)
    if args.perceive:
        PERCEIVE.update({("sim", "perceive"): 1.0, ("sim", "radar_dropout"): args.radar_dropout})
        for item in filter(None, args.perc.split(",")):
            name, value = item.split("=")
            PERCEIVE[("sim", f"perc_{name}")] = float(value)
    scenarios = (*EVAL_V2_SCENARIOS, *FULL_ROUND_SCENARIOS)
    device = torch.device(args.device)
    rows = []
    for opp in args.opponent or ["scripted_v2"]:
        for ego in args.ego:
            r = run(ego, opp, scenarios, args.envs, args.steps, args.seed, device, args.nav_hint, args.teammates, args.aim_hint, (args.jitter_pos, args.jitter_yaw))
            rows.append(r)
            y, z = r["yaw_in_view_p50_p90_p99"], r["yaw_no_view_p50_p90_p99"]
            print(
                f"\nego {ego} vs {opp}: win {100 * r['win_rate_scenario_mean']:.1f}% (mean over scenarios; {100 * r['win_rate']:.1f}% of {r['episodes']:,} episodes), "
                f"timeouts {100 * r['timeout_rate']:.1f}%\n  move key {r['move_key_share']:.2f}, median speed {r['speed_median']:.0f} u/s, fire key {r['fire_key_share']:.2f}; "
                f"yaw in view {y[0]:.2f}/{y[1]:.2f}/{y[2]:.1f}, no enemy in view {z[0]:.2f}/{z[1]:.2f}/{z[2]:.1f}, near-maximum turns with no enemy in view {100 * r['spin_share_no_view']:.1f}%"
            )
            if "mean_option_steps" in r:
                print(f"  mean option length {r['mean_option_steps']:.1f} steps")
            g = r["legal_goal_source_no_view"]
            print(f"  legal goal source with no enemy in view: memory {g['memory']:.2f}, enemy spawn {g['enemy_spawn']:.2f}, map point {g['map_point']:.2f}")
            print("  " + "  ".join(f"{k.replace('dust2_', '').replace('sim_', '')} {100 * v['win']:.0f}" for k, v in r["per_scenario"].items()), flush=True)
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
