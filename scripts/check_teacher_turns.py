#!/usr/bin/env python3
"""How a sim teacher moves its view, next to the human reference.

Plays the eight live eval scenarios (eval set v2) in the simulator, with the scripted sim
teacher or a learned checkpoint decoded greedily, and reports:

- the size of the yaw and pitch turn per 16 Hz step, split by whether an enemy is in the
  ego's view (clear line of sight and inside the field of view), as percentiles and as the share of steps with no turn at all;
- the time from an enemy coming into sight to the first shot;
- the win rate, so a change in view movement can be read against what it costs.

The human columns come from `data/human_prior/human_turn_size_16hz.json` (per-step view
change of the human players in the training matches, same split). This is a report, not a
gate: nothing here passes or fails.

    python scripts/check_teacher_turns.py --scripted 2
    python scripts/check_teacher_turns.py --ckpt runs/<run>/latest.pt --json runs/<run>/turns.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

from cs2rl.models.action_space import ActionSpace
from cs2rl.sim.env import GF, PF, FastSimConfig, FastSimVecEnv
from cs2rl.sim.scenarios import EVAL_V2_SCENARIOS, FULL_ROUND_SCENARIOS
from cs2rl.sim.scripted_teacher import (
    HybridSwitch,
    ScriptedTeacherConfig,
    enemies_in_view,
    hybrid_labels,
    scripted_labels,
)

_spec = importlib.util.spec_from_file_location("train_sim_teacher", Path(__file__).with_name("train_sim_teacher.py"))
_trainer = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_trainer)

HUMAN = Path("data/human_prior/human_turn_size_16hz.json")
QS = (50, 75, 90, 95, 99)


def run(policy, cfg: ScriptedTeacherConfig, scenarios, n: int, steps: int, seed: int, hybrid: bool = False) -> dict:
    env = FastSimVecEnv(
        FastSimConfig(
            num_envs=n, scenarios=scenarios, obs_mode="legal", seed=seed, retakes_as_elimination=True,
            params={("sim", "obs_live_compat"): 1},
        )  # fmt: skip
    )
    space = ActionSpace()
    obs, _ = env.reset(seed)
    switch = HybridSwitch(n) if hybrid else None
    learned_steps = all_steps = 0
    pad = 0 if policy is None else policy.trunk[0].in_features - env.obs_dim
    stats = _trainer.EpisodeStats(n)
    turns = {(seen, axis): [] for seen in (True, False) for axis in ("yaw", "pitch")}
    since_seen = np.full(n, -1)  # steps since an enemy came into sight this episode; -1 = not yet, -2 = shot taken
    react: list[int] = []
    for _ in range(steps):
        if policy is None:
            lab = scripted_labels(env, space, cfg)
            pitch, yaw = lab["pitch_bin"], lab["yaw_bin"]
            action = {"pitch_bin": pitch, "yaw_bin": yaw, "buttons": lab["buttons"]}
        else:
            with torch.no_grad():
                o = obs
                if pad:  # a 6-player teacher on fewer players: absent blocks go before the sound features
                    o = np.concatenate([obs[:, :-48], np.zeros((n, pad), np.float32), obs[:, -48:]], axis=1)
                tp, ty, btn, _, _ = policy.act(torch.from_numpy(o), greedy=True)
            action = _trainer.to_env_action(tp, ty, btn)
            if switch is not None:
                action = hybrid_labels(env, space, action, switch)
                learned_steps += int(action.pop("learned").sum())
                all_steps += n
            pitch, yaw = action["pitch_bin"], action["yaw_bin"]
        players = env.players
        me = players[:, 0]
        alive = me[:, PF["alive"]] > 0
        seen = enemies_in_view(players, me[:, PF["los_mask"]]).any(axis=1)  # clear line and inside the field of view
        dy, dp = np.abs(space.dequantize_yaw(yaw)), np.abs(space.dequantize_pitch(pitch))
        for flag in (True, False):
            m = alive & (seen == flag)
            turns[(flag, "yaw")].append(dy[m])
            turns[(flag, "pitch")].append(dp[m])
        since_seen[(since_seen == -1) & seen & alive] = 0
        fired = (action["buttons"][:, 7] > 0.5) & (since_seen >= 0)
        react.extend(since_seen[fired].tolist())
        since_seen[fired] = -2
        since_seen[since_seen >= 0] += 1
        ego_team = env.globals[:, GF["ego_team"]].copy()
        obs, reward, term, trunc, _ = env.step(action)
        stats.update(env, ego_team, reward, term, trunc)
        since_seen[(term | trunc).astype(bool)] = -1
    out: dict = {"win": stats.summary()}
    if hybrid:
        out["learned_step_share"] = learned_steps / max(all_steps, 1)
    for (flag, axis), chunks in turns.items():
        x = np.concatenate(chunks)
        if len(x) == 0:  # e.g. a duel whose players see each other from the first step
            x = np.array([np.nan])
        key = f"{'enemy' if flag else 'no_enemy'}_in_line_of_sight"
        out.setdefault(key, {"n": int(np.isfinite(x).sum())})[f"abs_{axis}"] = {
            "no_turn_share": float((x == 0).mean()),
            **{f"p{q}": float(np.percentile(x, q)) for q in QS},
        }
    r = np.asarray(react) / 16.0
    out["first_shot_after_sight_s"] = {"n": int(len(r)), **{f"p{q}": float(np.percentile(r, q)) for q in (25, 50, 75)}}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--scripted", type=int, default=None, metavar="VERSION", help="the scripted sim teacher, version 1 or 2")
    ap.add_argument("--full-rounds", action="store_true", help="full-round scenarios (long walks) instead of eval set v2")
    ap.add_argument("--hybrid", action="store_true", help="the hybrid labeller: --ckpt in fights, scripted version 2 otherwise")
    ap.add_argument("--envs", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    if (args.scripted is None) == (args.ckpt is None):
        raise SystemExit("give exactly one of --ckpt and --scripted")
    policy = None
    if args.ckpt:
        ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        policy = _trainer.TeacherPolicy(ckpt["obs_dim"])
        policy.load_state_dict({k: v for k, v in ckpt["policy"].items() if not k.startswith("critic_net")}, strict=False)
        policy.eval()
    scenarios = FULL_ROUND_SCENARIOS if args.full_rounds else EVAL_V2_SCENARIOS
    out = run(policy, ScriptedTeacherConfig(aim_height=61.0, version=args.scripted or 1), scenarios, args.envs, args.steps, seed=10_000, hybrid=args.hybrid)
    human = json.loads(HUMAN.read_text()) if HUMAN.is_file() else None
    w = out["win"]
    if args.hybrid:
        print(f"learned teacher acts on {out['learned_step_share']:.2f} of steps")
    print(f"win rate {w['win_rate']:.3f} (+-{w['win_rate_se']:.3f}), timeouts {w['timeout_rate']:.3f}, {w['episodes']:,} episodes")
    for key in ("enemy_in_line_of_sight", "no_enemy_in_line_of_sight"):
        print(f"\n{key}: {out[key]['n']:,} steps")
        for axis in ("abs_yaw", "abs_pitch"):
            t = out[key][axis]
            line = f"  {axis:<9} no turn {t['no_turn_share']:.2f}  " + "  ".join(f"p{q} {t[f'p{q}']:6.2f}" for q in QS)
            print(line)
            if human:
                h = human[key][axis]["quantiles_deg"]
                print(f"  {'human':<9}               " + "  ".join(f"p{q} {h[f'p{q}']:6.2f}" for q in QS))
    f = out["first_shot_after_sight_s"]
    print(f"\nenemy in sight to first shot: p25 {f['p25']:.2f} s, p50 {f['p50']:.2f} s, p75 {f['p75']:.2f} s ({f['n']:,} first shots)")
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
