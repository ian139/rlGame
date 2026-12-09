"""Judge human-prior policies on the combat yardstick, on held-out matches and in closed loop.

Offline (held-out matches, clean samples): for each policy (greedy, mean-decoded and sampled
actions), the human labels, "no turn / no fire" and "repeat the previous action" (reference
only), on the steps whose observation shows a visible enemy:
  a. aim: how often and by how much the turn reduces the angle to the nearest visible enemy
     (also on the subset where the ego has an enemy in its own view cone: "visible" in the
     simulator's rule includes enemies only a teammate sees);
  b. fire rate on target (<= 2 deg), off target (> 10 deg) and with no enemy visible;
  c. humans only: time from an enemy appearing (after >= 1 s hidden) to the first fire;
  d. per-step |yaw turn| quantiles with an enemy visible;
  e. the old metrics (bin accuracy, MAE, button F1).
Closed loop: each policy as the ego of the simulator's 8 duels against the current bot
(`FITTED_PARAMS`), legal observation with `obs_live_compat`.

Usage: python scripts/eval_human_prior.py --policy v0=runs/human_prior_bc_v0/policy.pt \
           --policy v1=runs/human_prior_bc_v1/policy.pt --out runs/human_prior_bc_v1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cs2rl.models.action_space import ActionSpace
from cs2rl.sim import human_prior_eval as ev
from cs2rl.sim.human_prior import load_history_samples, split_match_ids
from cs2rl.sim.human_prior_policy import TRAINABLE_BUTTON_NAMES, TRAINABLE_BUTTONS

ZERO_BIN = 32
MODES = ("greedy", "mean", "sampled")


@torch.no_grad()
def predict(policy, history: bool, obs: torch.Tensor, hist: torch.Tensor, targets: np.ndarray, space: ActionSpace, batch: int = 16384) -> dict[str, np.ndarray]:
    gen = torch.Generator().manual_seed(0)
    out: dict[str, list[np.ndarray]] = {}
    for lo in range(0, len(targets), batch):
        idx = torch.from_numpy(targets[lo : lo + batch]).to(obs.device)
        logits = policy(*ev.gather_history(obs, hist, idx)) if history else policy(obs[idx].float().clamp(-ev.OBS_CLAMP, ev.OBS_CLAMP))
        for k, v in ev.decode(*logits, space, gen).items():
            out.setdefault(k, []).append(v.cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def f1(pred: np.ndarray, true: np.ndarray) -> float:
    return 2 * float((pred & true).sum()) / max(float(pred.sum() + true.sum()), 1.0)


def old_metrics(true: dict[str, np.ndarray], sel: np.ndarray, pitch_bin, yaw_bin, pitch_deg, yaw_deg, buttons) -> dict:
    tp, ty = true["pitch_bin"][sel].astype(np.int64), true["yaw_bin"][sel].astype(np.int64)
    return {
        "n": int(sel.sum()),
        "yaw_top1": float((yaw_bin[sel] == ty).mean()),
        "yaw_within1": float((np.abs(yaw_bin[sel] - ty) <= 1).mean()),
        "pitch_top1": float((pitch_bin[sel] == tp).mean()),
        "yaw_mae_deg": float(np.abs(yaw_deg[sel] - true["d_yaw"][sel]).mean()),
        "pitch_mae_deg": float(np.abs(pitch_deg[sel] - true["d_pitch"][sel]).mean()),
        "button_f1": {name: f1(buttons[sel, i], true["buttons"][sel, i]) for i, name in enumerate(TRAINABLE_BUTTON_NAMES)},
    }


def offline(policies: dict[str, tuple[torch.nn.Module, bool]], data: str, device: torch.device, max_matches: int = 0) -> dict:
    ids = split_match_ids(data, "heldout")
    if max_matches:
        ids = ids[:max_matches]
    d = load_history_samples(data, ids)
    targets = np.flatnonzero(d["mask"] == 0)
    obs_t = d["obs"][targets]
    err_yaw, err_pitch, seen = ev.nearest_enemy_error(obs_t)
    if not np.array_equal(seen, d["enemy_visible"][targets]):
        raise RuntimeError("the observation's visible-enemy blocks disagree with the stored enemy_visible flag")
    angle = np.hypot(err_yaw, err_pitch)
    true = {k: d[k][targets] for k in ("pitch_bin", "yaw_bin", "d_pitch", "d_yaw")}
    true["buttons"] = d["buttons"][targets][:, TRAINABLE_BUTTONS]
    n = len(targets)
    prev = d["hist"][targets, 0]  # the same ego one step earlier, flagged or not
    has_prev = prev >= 0
    pc = np.maximum(prev, 0)
    zero = np.zeros(n)

    own = seen & d["enemy_in_cone"][targets]  # the ego itself has an enemy inside its view cone

    # Onsets: the human starts something the previous step did not show. A predictor that only
    # continues what the ego was already doing scores zero here.
    prev_fire = d["buttons"][pc][:, TRAINABLE_BUTTONS[ev.FIRE]] & has_prev
    fire_onset = seen & true["buttons"][:, ev.FIRE] & ~prev_fire & has_prev
    prev_turn = np.where(has_prev, np.abs(d["d_yaw"][pc]), np.inf)
    turn_onset = seen & (np.abs(true["d_yaw"]) > 1.0) & (prev_turn < 0.2)

    def row(d_pitch, d_yaw, fire) -> dict:
        return {
            "onset": {
                "fire_rate_at_human_fire_onset": float(fire[fire_onset].mean()), "n_fire_onset": int(fire_onset.sum()),
                "turn_over_half_deg_rate_at_human_turn_onset": float((np.abs(d_yaw[turn_onset]) > 0.5).mean()),
                "same_direction_rate_at_human_turn_onset": float((np.sign(d_yaw[turn_onset]) == np.sign(true["d_yaw"][turn_onset])).mean()),
                "n_turn_onset": int(turn_onset.sum()),
            },
            "aim": ev.aim_stats(err_yaw[seen], err_pitch[seen], d_yaw[seen], d_pitch[seen]),
            "aim_enemy_in_own_view": ev.aim_stats(err_yaw[own], err_pitch[own], d_yaw[own], d_pitch[own]),
            "aim_enemy_in_own_view_over_5deg": ev.aim_stats(err_yaw[own], err_pitch[own], d_yaw[own], d_pitch[own], min_angle=5.0),
            "fire": ev.fire_stats(angle, seen, fire),
            "abs_yaw_turn_deg_enemy_visible": ev.quantiles(np.abs(d_yaw[seen]), (50, 90, 99)),
        }

    everyone = np.ones(n, dtype=bool)
    rows: dict[str, dict] = {}
    old: dict[str, dict] = {}
    rows["human"] = row(true["d_pitch"].astype(np.float64), true["d_yaw"].astype(np.float64), true["buttons"][:, ev.FIRE])
    rows["no_turn_no_fire"] = row(zero, zero, np.zeros(n, dtype=bool))
    no_buttons = np.zeros((n, len(TRAINABLE_BUTTONS)), dtype=bool)
    prev_act = {
        "pitch_bin": np.where(has_prev, d["pitch_bin"][pc], ZERO_BIN).astype(np.int64), "yaw_bin": np.where(has_prev, d["yaw_bin"][pc], ZERO_BIN).astype(np.int64),
        "d_pitch": np.where(has_prev, d["d_pitch"][pc], 0.0).astype(np.float64), "d_yaw": np.where(has_prev, d["d_yaw"][pc], 0.0).astype(np.float64),
        "buttons": d["buttons"][pc][:, TRAINABLE_BUTTONS] & has_prev[:, None],
    }  # fmt: skip
    rows["repeat_previous"] = row(prev_act["d_pitch"], prev_act["d_yaw"], prev_act["buttons"][:, ev.FIRE])
    for name, sel in (("all", everyone), ("enemy_visible", seen)):
        old[name] = {
            "no_turn_no_fire": old_metrics(true, sel, np.full(n, ZERO_BIN), np.full(n, ZERO_BIN), zero, zero, no_buttons),
            "repeat_previous": old_metrics(true, sel, prev_act["pitch_bin"], prev_act["yaw_bin"], prev_act["d_pitch"], prev_act["d_yaw"], prev_act["buttons"]),
        }

    obs_dev, hist_dev = torch.from_numpy(d["obs"]).to(device), torch.from_numpy(d["hist"]).to(device)
    space = ActionSpace()
    for pname, (policy, history) in policies.items():
        p = predict(policy, history, obs_dev, hist_dev, targets, space)
        for mode in MODES:
            fire = p["button_prob"][:, ev.FIRE] if mode == "sampled" else p["buttons"][:, ev.FIRE]
            rows[f"{pname}_{mode}"] = row(p[f"{mode}_pitch"].astype(np.float64), p[f"{mode}_yaw"].astype(np.float64), fire)
        for name, sel in (("all", everyone), ("enemy_visible", seen)):
            old[name][pname] = old_metrics(true, sel, p["pitch_bin"], p["yaw_bin"], p["greedy_pitch"], p["greedy_yaw"], p["buttons"])
            old[name][pname]["yaw_mae_deg_mean_decoded"] = float(np.abs(p["mean_yaw"][sel] - true["d_yaw"][sel]).mean())

    # c. humans: every stored step of an ego is one sequence; encounters start on clean steps.
    arange = np.arange(len(d["mask"]))
    if np.any((d["hist"][:, 0] >= 0) & (d["hist"][:, 0] != arange - 1)):
        raise RuntimeError("an ego's steps are not stored consecutively")
    cont = d["hist"][:, 0] >= 0
    clean = d["mask"] == 0
    encounter = {
        "first_fire_key": ev.time_to_first_fire(d["enemy_visible"], d["buttons"][:, TRAINABLE_BUTTONS[ev.FIRE]], cont, clean),
        "first_shot": ev.time_to_first_fire(d["enemy_visible"], d["fired_next"], cont, clean),
    }
    return {
        "heldout_matches": len(ids), "clean_samples": n, "enemy_visible_samples": int(seen.sum()), "enemy_in_own_view_samples": int(own.sum()),
        "share_with_previous_step": float(has_prev.mean()),
        "yardstick": rows, "human_seconds_from_sighting": encounter, "old_metrics": old,
    }  # fmt: skip


def closed_loop(policies: dict[str, tuple[torch.nn.Module, bool]], device: torch.device, num_envs: int, episodes_per_env: int, seed: int,
                old_bot_for: str | None) -> dict:  # fmt: skip
    from cs2rl.sim.env import FITTED_PARAMS, FastSimConfig, FastSimVecEnv, default_sim_scenarios

    duels = tuple(s.name for s in default_sim_scenarios() if s.kind == "duel")

    def make(params: dict | None = None, use_fitted: bool = True) -> FastSimVecEnv:
        return FastSimVecEnv(FastSimConfig(num_envs=num_envs, scenario_names=duels, seed=seed, obs_mode="legal", use_fitted=use_fitted,
                                           params={("sim", "obs_live_compat"): 1, **(params or {})}))  # fmt: skip

    env = make()
    out: dict = {"scenarios": list(duels), "bot_params": {f"{g}.{k}": v for (g, k), v in FITTED_PARAMS.items() if g == "bot"}, "runs": {}}

    def idle(obs: np.ndarray, done: np.ndarray):
        return np.zeros(len(obs), np.float32), np.zeros(len(obs), np.float32), np.zeros((len(obs), len(TRAINABLE_BUTTONS)), dtype=bool)

    out["runs"]["no_turn_no_fire"] = ev.run_closed_loop(idle, env, episodes_per_env)
    for pname, (policy, history) in policies.items():
        for mode in MODES:
            out["runs"][f"{pname}_{mode}"] = ev.run_closed_loop(ev.policy_actor(policy, history, mode, device, num_envs, env.obs_dim, seed), env, episodes_per_env)
            print(pname, mode, json.dumps({k: v for k, v in out["runs"][f"{pname}_{mode}"].items() if not isinstance(v, dict)}), flush=True)
    if old_bot_for:
        # The bot before commit 523e44a: the other fitted constants, aim noise 0.8, and the
        # core's own burst, lead and recoil settings.
        old = {k: v for k, v in FITTED_PARAMS.items() if k[0] != "bot"} | {("bot", "aim_z"): 36.0, ("bot", "aim_noise"): 0.8}
        policy, history = policies[old_bot_for]
        env_old = make(old, use_fitted=False)
        out["old_bot_contrast"] = {
            f"{old_bot_for}_{mode}": ev.run_closed_loop(ev.policy_actor(policy, history, mode, device, num_envs, env_old.obs_dim, seed), env_old, episodes_per_env)
            for mode in ("sampled", "greedy")
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/human_prior")
    ap.add_argument("--policy", action="append", required=True, metavar="NAME=CHECKPOINT")
    ap.add_argument("--out", required=True, help="directory for yardstick.json and closed_loop.json")
    ap.add_argument("--max-matches", type=int, default=0, help="held-out matches to read, 0 = all")
    ap.add_argument("--num-envs", type=int, default=512)
    ap.add_argument("--episodes-per-env", type=int, default=4)
    ap.add_argument("--old-bot-contrast", default=None, metavar="NAME", help="also run this policy against the bot before commit 523e44a")
    ap.add_argument("--skip-offline", action="store_true")
    ap.add_argument("--skip-closed-loop", action="store_true")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()
    device = torch.device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    policies = {name: ev.load_policy(path, device) for name, path in (p.split("=", 1) for p in args.policy)}
    if not args.skip_offline:
        res = offline(policies, args.data, device, args.max_matches)
        (out / "yardstick.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1), flush=True)
    if not args.skip_closed_loop:
        res = closed_loop(policies, device, args.num_envs, args.episodes_per_env, args.seed, args.old_bot_contrast)
        (out / "closed_loop.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()
