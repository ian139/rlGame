"""Compare human-prior recipes in closed loop: one table, the same evaluation for every row.

Closed loop: each policy as the ego of the simulator's eight short duels against the fitted
bot (legal observation, `obs_live_compat`), the first `--episodes-per-env` episodes of every
env, with three decoders:
  greedy   most likely turn bins, buttons at p > 0.5
  mean     expected turn in degrees (mean of the bin distribution), buttons at p > 0.5
  sampled  turn bins sampled at temperature 0.25, every button sampled from its probability
`--sweep NAME` adds the mean decoder with the fire threshold at 0.2, 0.3 and 0.4. References:
an idle ego and the simulator's scripted teacher (aim height 61). In closed loop "visible"
is the ego's own line of sight to a living enemy in any direction.

Offline (held-out matches, clean steps whose observation shows a visible enemy): how often
the decoded turn reduces the angle to the nearest visible enemy when the ego has an enemy in
its own view cone, and the fire rate within 2 and beyond 10 degrees.

Writes `--out`/`--name`.json and `--name`.md (the table).

Usage: python scripts/eval_human_prior_recipes.py --policy base=runs/human_prior_recipes/base/policy.pt \
           --policy h4=runs/human_prior_recipes/h4/policy.pt --sweep base --out runs/human_prior_recipes
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cs2rl.models.action_space import ActionSpace
from cs2rl.sim import human_prior_eval as ev
from cs2rl.sim.human_prior import split_match_ids
from cs2rl.sim.human_prior_policy import TRAINABLE_BUTTONS

SAMPLE_TEMPERATURE = 0.25
DECODERS: dict[str, dict] = {
    "greedy": {"mode": "greedy"},
    "mean": {"mode": "mean"},
    "sampled": {"mode": "sampled", "aim_temperature": SAMPLE_TEMPERATURE},
}
SWEEP = (0.2, 0.3, 0.4)


def heldout_visible(data: str, max_matches: int = 0) -> dict[str, np.ndarray]:
    """Clean held-out steps whose observation shows a visible enemy."""
    ids = split_match_ids(data, "heldout")
    if max_matches:
        ids = ids[:max_matches]
    cols: dict[str, list[np.ndarray]] = {}
    for match_id in ids:
        with np.load(Path(data) / "shards" / f"match={match_id}.npz") as z:
            sel = (z["mask"] == 0) & z["enemy_visible"]
            for k in ("obs", "d_pitch", "d_yaw", "buttons", "enemy_in_cone"):
                cols.setdefault(k, []).append(z[k][sel])
    return {k: np.concatenate(v) for k, v in cols.items()}


def offline_row(d: dict[str, np.ndarray], d_pitch: np.ndarray, d_yaw: np.ndarray, fire: np.ndarray) -> dict:
    err_yaw, err_pitch, seen = ev.nearest_enemy_error(d["obs"])
    own = seen & d["enemy_in_cone"]
    angle = np.hypot(err_yaw, err_pitch)
    aim = ev.aim_stats(err_yaw[own], err_pitch[own], d_yaw[own], d_pitch[own])
    return {
        "n_own_view_over_1deg": aim["n"], "reduces_angle_rate_own_view": aim["reduces_angle_rate"], "median_reduction_deg_own_view": aim["median_reduction_deg"],
        "fire_within_2deg": float(fire[seen & (angle <= 2.0)].mean()), "fire_beyond_10deg": float(fire[seen & (angle > 10.0)].mean()),
        "abs_yaw_turn_deg": ev.quantiles(np.abs(d_yaw[seen]), (50, 90, 99)),
    }  # fmt: skip


@torch.no_grad()
def offline(policies: dict[str, tuple[torch.nn.Module, bool]], data: str, device: torch.device, max_matches: int) -> dict:
    d = heldout_visible(data, max_matches)
    fire_true = d["buttons"][:, TRAINABLE_BUTTONS[ev.FIRE]]
    rows = {"human": offline_row(d, d["d_pitch"].astype(np.float64), d["d_yaw"].astype(np.float64), fire_true)}
    space = ActionSpace()
    gen = torch.Generator().manual_seed(0)
    x = torch.from_numpy(d["obs"]).to(device).float().clamp(-ev.OBS_CLAMP, ev.OBS_CLAMP)
    for name, (policy, history) in policies.items():
        if history:
            continue  # the recipes are single-observation policies
        out = ev.decode(*policy(x), space, gen, SAMPLE_TEMPERATURE)
        for dec, cfg in DECODERS.items():
            mode = cfg["mode"]
            fire = out["button_prob"][:, ev.FIRE] if mode == "sampled" else out["buttons"][:, ev.FIRE]
            rows[f"{name}/{dec}"] = offline_row(d, out[f"{mode}_pitch"].cpu().numpy().astype(np.float64), out[f"{mode}_yaw"].cpu().numpy().astype(np.float64),
                                                fire.cpu().numpy().astype(np.float64))  # fmt: skip
    return {"visible_steps": int(len(fire_true)), "rows": rows}


def table(res: dict) -> str:
    def pct(x: float | None, digits: int = 1) -> str:
        return "-" if x is None else f"{100 * x:.{digits}f}%"

    lines = [
        "| run | episodes | win | loss | timeout | fire > 10 deg off | fire <= 2 deg | median aim err deg | steps <= 2 deg | move key | sighting -> first shot p50 s (shot within 3 s) | abs yaw p50/p90/p99 | offline: turn reduces angle, own view | offline: fire <= 2 / > 10 deg |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, r in res["closed_loop"].items():
        shot = r["seconds_from_sighting_to_first_shot"]["first_sighting_of_episode"]
        q = shot["seconds_to_first_fire"]
        yaw = r["abs_yaw_turn_deg_enemy_visible"]
        off = res.get("offline", {}).get("rows", {}).get(name)
        err = r["median_aim_error_to_visible_enemy_deg"]
        lines.append(
            f"| {name} | {r['episodes']} | {pct(r['win_rate'])} ± {100 * r['win_rate_se']:.1f} | {pct(r['loss_rate'])} ± {100 * r['loss_rate_se']:.1f} | "
            f"{pct(r['timeout_rate'])} ± {100 * r['timeout_rate_se']:.1f} | {pct(r['fire']['off_target_gt_10deg'])} | {pct(r['fire']['on_target_le_2deg'])} | "
            f"{'-' if err is None else f'{err:.2f}'} | {pct(r['share_visible_steps_within_2deg'])} | {pct(r['share_steps_holding_a_movement_key'])} | "
            f"{'-' if q is None else f'{q["p50"]:.2f}'} ({pct(shot['fired_within_horizon_rate'], 0)}) | "
            f"{'-' if yaw is None else f'{yaw["p50"]:.2f} / {yaw["p90"]:.2f} / {yaw["p99"]:.2f}'} | "
            f"{'-' if off is None else pct(off['reduces_angle_rate_own_view'])} | "
            f"{'-' if off is None else pct(off['fire_within_2deg']) + ' / ' + pct(off['fire_beyond_10deg'])} |"
        )
    if "offline" in res:
        h = res["offline"]["rows"]["human"]
        y = h["abs_yaw_turn_deg"]
        lines.append(
            f"| human labels (held-out, offline only) | - | - | - | - | {pct(h['fire_beyond_10deg'])} | {pct(h['fire_within_2deg'])} | - | - | - | - | "
            f"{y['p50']:.2f} / {y['p90']:.2f} / {y['p99']:.2f} | {pct(h['reduces_angle_rate_own_view'])} | {pct(h['fire_within_2deg'])} / {pct(h['fire_beyond_10deg'])} |"
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/human_prior")
    ap.add_argument("--policy", action="append", default=[], metavar="NAME=CHECKPOINT")
    ap.add_argument("--sweep", action="append", default=[], metavar="NAME", help="also run the mean decoder at fire thresholds 0.2, 0.3, 0.4")
    ap.add_argument("--decoder", action="append", default=[], choices=tuple(DECODERS), help="closed-loop decoders to run (default: all three)")
    ap.add_argument(
        "--extra", action="append", default=[], choices=("keys", "start", "keys+start"),
        help="more mean-decoder rows: 'keys' draws the direction keys from their probabilities, 'start' forces forward for the first --start-steps steps of each episode",
    )
    ap.add_argument("--start-steps", type=int, default=8)
    ap.add_argument("--opponent", choices=("fitted_bot", "scripted_v2"), default="fitted_bot")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="recipes_eval", help="file stem of the JSON and the table")
    ap.add_argument("--num-envs", type=int, default=512)
    ap.add_argument("--episodes-per-env", type=int, default=4)
    ap.add_argument("--max-matches", type=int, default=0, help="held-out matches to read, 0 = all")
    ap.add_argument("--skip-offline", action="store_true")
    ap.add_argument("--skip-references", action="store_true")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()

    from cs2rl.sim.env import FITTED_PARAMS, FastSimConfig, FastSimVecEnv, default_sim_scenarios
    from cs2rl.sim.scripted_teacher import ScriptedTeacherConfig, scripted_labels

    device = torch.device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    policies = {name: ev.load_policy(path, device) for name, path in (p.split("=", 1) for p in args.policy)}
    unknown = [n for n in args.sweep if n not in policies]
    if unknown:
        raise SystemExit(f"--sweep names without a --policy: {unknown}")
    duels = tuple(s for s in default_sim_scenarios() if s.kind == "duel")
    cfg = FastSimConfig(num_envs=args.num_envs, scenarios=duels, seed=args.seed, obs_mode="legal", params={("sim", "obs_live_compat"): 1})
    if args.opponent == "scripted_v2":  # the enemy is the scripted sim teacher, version 2, instead of the fitted bot
        from cs2rl.sim.scripted_teacher import ScriptedOpponentEnv

        env = ScriptedOpponentEnv(cfg)
    else:
        env = FastSimVecEnv(cfg)
    space = ActionSpace()
    res: dict = {
        "scenarios": [s.name for s in duels], "opponent": args.opponent, "bot_params": {f"{g}.{k}": v for (g, k), v in FITTED_PARAMS.items() if g == "bot"},
        "num_envs": args.num_envs, "episodes_per_env": args.episodes_per_env, "seed": args.seed, "sample_temperature": SAMPLE_TEMPERATURE,
        "closed_loop": {},
    }  # fmt: skip

    def run(name: str, actor: ev.Actor) -> None:
        env.reset(args.seed)
        r = ev.run_closed_loop(actor, env, args.episodes_per_env, own_los=True)
        res["closed_loop"][name] = r
        print(name, json.dumps({k: v for k, v in r.items() if not isinstance(v, dict)}), flush=True)

    if not args.skip_references:
        n = args.num_envs
        run("idle", lambda obs, done: (np.zeros(n, np.float32), np.zeros(n, np.float32), np.zeros((n, len(TRAINABLE_BUTTONS)), dtype=bool)))
        teacher_cfg = ScriptedTeacherConfig(aim_height=61.0)

        def teacher(obs: np.ndarray, done: np.ndarray):
            lab = scripted_labels(env, space, teacher_cfg)
            return lab["delta_pitch"], lab["delta_yaw"], lab["buttons"][:, TRAINABLE_BUTTONS] > 0.5

        run("scripted_teacher", teacher)
    for name, (policy, history) in policies.items():
        for dec, cfg in DECODERS.items():
            if args.decoder and dec not in args.decoder:
                continue
            run(f"{name}/{dec}", ev.policy_actor(policy, history, device=device, num_envs=args.num_envs, obs_dim=env.obs_dim, seed=args.seed, **cfg))
        for extra in args.extra:
            kw = {"sample_keys": "keys" in extra, "force_forward_steps": args.start_steps if "start" in extra else 0}
            run(f"{name}/mean {extra}", ev.policy_actor(policy, history, "mean", device, args.num_envs, env.obs_dim, args.seed, **kw))
        if name in args.sweep:
            for thr in SWEEP:
                run(f"{name}/mean fire>{thr}", ev.policy_actor(policy, history, "mean", device, args.num_envs, env.obs_dim, args.seed, fire_threshold=thr))
    if not args.skip_offline and policies:
        res["offline"] = offline(policies, args.data, device, args.max_matches)
    (out / f"{args.name}.json").write_text(json.dumps(res, indent=1))
    text = table(res)
    (out / f"{args.name}.md").write_text(text + "\n")
    print(text, flush=True)


if __name__ == "__main__":
    main()
