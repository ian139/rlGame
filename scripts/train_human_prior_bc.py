"""Behaviour-clone human play on the simulator's observation (the human prior for the sim teacher).

Trains `HumanPriorPolicy` (set encoder over the other players) on the clean train samples of
`scripts/build_human_prior_dataset.py`, reports held-out metrics next to two baselines, and
runs the policy in the simulator's short duels as a plumbing check.

Loss: cross-entropy on the pitch and yaw bins plus binary cross-entropy on the 9 trainable
buttons, each sample weighted `--combat-weight` when it is a combat step (the observation
shows a visible enemy, or the ego fired a gun in the last second) and 1 otherwise.

Outputs under `--out`: policy.pt (state dict + config), metrics.json, closed_loop.json, log.jsonl.

Usage: python scripts/train_human_prior_bc.py --data data/human_prior --out runs/human_prior_bc_v0
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from cs2rl.models.action_space import ActionSpace
from cs2rl.sim.human_prior_policy import (
    OBS_OTHER,
    OBS_SELF,
    TRAINABLE_BUTTON_NAMES,
    TRAINABLE_BUTTONS,
    HumanPriorPolicy,
)

OBS_CLAMP = 5.0
ZERO_BIN = 32
FORWARD = TRAINABLE_BUTTON_NAMES.index("forward")
FIRE = TRAINABLE_BUTTON_NAMES.index("fire")


def load_split(data: Path, split: str, max_matches: int = 0) -> dict[str, np.ndarray]:
    """Clean samples of a split, plus `prev_*`: the same player's label one step earlier
    (zero action when the previous step was not stored), taken before the clean filter."""
    manifest = json.loads((data / "manifest.json").read_text())
    shards = [s for s in manifest["shards"] if s["split"] == split]
    if max_matches:
        shards = shards[:max_matches]
    cols: dict[str, list[np.ndarray]] = {}
    for sh in shards:
        with np.load(data / "shards" / Path(sh["path"]).name) as z:
            n = len(z["mask"])
            buttons = z["buttons"][:, TRAINABLE_BUTTONS]
            prev = np.arange(n) - 1
            cont = np.zeros(n, dtype=bool)
            cont[1:] = (z["player_id"][1:] == z["player_id"][:-1]) & (z["round"][1:] == z["round"][:-1]) & (z["tick"][1:] == z["tick"][:-1] + 4)
            part = {
                "obs": z["obs"],
                "pitch_bin": z["pitch_bin"], "yaw_bin": z["yaw_bin"], "d_pitch": z["d_pitch"], "d_yaw": z["d_yaw"],
                "buttons": buttons,
                "combat": z["enemy_visible"] | z["fired_recent"],
                "enemy_visible": z["enemy_visible"],
                "prev_pitch_bin": np.where(cont, z["pitch_bin"][prev], ZERO_BIN).astype(np.uint8),
                "prev_yaw_bin": np.where(cont, z["yaw_bin"][prev], ZERO_BIN).astype(np.uint8),
                "prev_d_pitch": np.where(cont, z["d_pitch"][prev], 0.0).astype(np.float32),
                "prev_d_yaw": np.where(cont, z["d_yaw"][prev], 0.0).astype(np.float32),
                "prev_buttons": buttons[prev] & cont[:, None],
                "has_prev": cont,
            }  # fmt: skip
            clean = z["mask"] == 0
        for k, v in part.items():
            cols.setdefault(k, []).append(v[clean])
    if not cols:
        raise FileNotFoundError(f"no {split} shards listed in {data / 'manifest.json'}")
    return {k: np.concatenate(v) for k, v in cols.items()}


def f1(pred: np.ndarray, true: np.ndarray) -> float:
    tp = float((pred & true).sum())
    return 2 * tp / max(float(pred.sum() + true.sum()), 1.0)


def action_metrics(d: dict[str, np.ndarray], sel: np.ndarray, pitch_bin, yaw_bin, pitch_deg, yaw_deg, buttons, pitch_mean=None, yaw_mean=None) -> dict:
    """Metrics of one predictor on the samples `sel`. `*_bin` are predicted bins, `*_deg` their
    decoded degrees, `*_mean` the expectation-decoded degrees (None for baselines), `buttons` bool [N, 9]."""
    tp, ty = d["pitch_bin"][sel].astype(np.int64), d["yaw_bin"][sel].astype(np.int64)
    pb, yb = pitch_bin[sel].astype(np.int64), yaw_bin[sel].astype(np.int64)
    out = {
        "n": int(sel.sum()),
        "yaw_top1": float((yb == ty).mean()),
        "yaw_within1": float((np.abs(yb - ty) <= 1).mean()),
        "pitch_top1": float((pb == tp).mean()),
        "pitch_within1": float((np.abs(pb - tp) <= 1).mean()),
        "yaw_mae_deg": float(np.abs(yaw_deg[sel] - d["d_yaw"][sel]).mean()),
        "pitch_mae_deg": float(np.abs(pitch_deg[sel] - d["d_pitch"][sel]).mean()),
        "button_f1": {name: f1(buttons[sel, i], d["buttons"][sel, i]) for i, name in enumerate(TRAINABLE_BUTTON_NAMES)},
    }
    if yaw_mean is not None:
        out["yaw_mae_deg_mean_decoded"] = float(np.abs(yaw_mean[sel] - d["d_yaw"][sel]).mean())
        out["pitch_mae_deg_mean_decoded"] = float(np.abs(pitch_mean[sel] - d["d_pitch"][sel]).mean())
    return out


@torch.no_grad()
def predict(policy: HumanPriorPolicy, obs: np.ndarray, device: torch.device, space: ActionSpace, batch: int = 65536) -> dict[str, np.ndarray]:
    policy.eval()
    pc = torch.from_numpy(space.pitch_centers).to(device)
    yc = torch.from_numpy(space.yaw_centers).to(device)
    out: dict[str, list[np.ndarray]] = {k: [] for k in ("pitch_bin", "yaw_bin", "pitch_mean", "yaw_mean", "buttons")}
    for lo in range(0, len(obs), batch):
        x = torch.from_numpy(obs[lo : lo + batch]).to(device).float().clamp(-OBS_CLAMP, OBS_CLAMP)
        pitch, yaw, btn = policy(x)
        out["pitch_bin"].append(pitch.argmax(-1).cpu().numpy())
        out["yaw_bin"].append(yaw.argmax(-1).cpu().numpy())
        out["pitch_mean"].append((pitch.softmax(-1) * pc).sum(-1).cpu().numpy())
        out["yaw_mean"].append((yaw.softmax(-1) * yc).sum(-1).cpu().numpy())
        out["buttons"].append((btn > 0).cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def evaluate(policy: HumanPriorPolicy, d: dict[str, np.ndarray], device: torch.device, space: ActionSpace) -> dict:
    p = predict(policy, d["obs"], device, space)
    n = len(d["combat"])
    everyone = np.ones(n, dtype=bool)
    hold_w = np.zeros((n, len(TRAINABLE_BUTTONS)), dtype=bool)
    hold_w[:, FORWARD] = True
    zero_bin, zero_deg = np.full(n, ZERO_BIN), np.zeros(n, dtype=np.float32)
    res: dict = {}
    for name, sel in (("all", everyone), ("combat", d["combat"]), ("enemy_visible", d["enemy_visible"])):
        res[name] = {
            "policy": action_metrics(d, sel, p["pitch_bin"], p["yaw_bin"], space.dequantize_pitch(p["pitch_bin"]), space.dequantize_yaw(p["yaw_bin"]),
                                     p["buttons"], p["pitch_mean"], p["yaw_mean"]),
            "hold_w": action_metrics(d, sel, zero_bin, zero_bin, zero_deg, zero_deg, hold_w),
            "repeat_previous": action_metrics(d, sel, d["prev_pitch_bin"], d["prev_yaw_bin"], d["prev_d_pitch"], d["prev_d_yaw"], d["prev_buttons"]),
        }  # fmt: skip
    res["combat_share"] = float(d["combat"].mean())
    res["share_with_previous_step"] = float(d["has_prev"].mean())
    return res


def aim_error_deg(obs: np.ndarray) -> np.ndarray:
    """Per row: angle in degrees from the view direction to the nearest visible living enemy
    (its feet + 46 u), inf when none is visible. Works for any number of other players."""
    n = (obs.shape[1] - OBS_SELF - 48) // OBS_OTHER
    b = obs[:, OBS_SELF : OBS_SELF + n * OBS_OTHER].astype(np.float32).reshape(-1, n, OBS_OTHER)
    vis = (b[:, :, 0] > 0.5) & (b[:, :, 1] > 0.5) & (b[:, :, 2] > 0.5) & (b[:, :, 3] > 0.5)
    err = np.hypot(np.degrees(np.arctan2(b[:, :, 8], b[:, :, 9])), b[:, :, 10] * 90.0)
    return np.where(vis, err, np.inf).min(axis=1)


def quantile_dict(x: np.ndarray) -> dict[str, float] | None:
    if len(x) == 0:
        return None
    qs = (5, 25, 50, 75, 90, 95, 99)
    return {f"p{q}": float(v) for q, v in zip(qs, np.percentile(x, qs))}


def closed_loop(policy: HumanPriorPolicy, device: torch.device, episodes: int, greedy: bool, num_envs: int = 1024, seed: int = 7) -> dict:
    """Run the policy as the ego of the simulator's short duels (legal observation, live-compat)."""
    from cs2rl.sim.env import GF, FastSimConfig, FastSimVecEnv, default_sim_scenarios

    scenarios = tuple(s for s in default_sim_scenarios() if s.kind == "duel")
    env = FastSimVecEnv(FastSimConfig(num_envs=num_envs, scenarios=scenarios, seed=seed, obs_mode="legal", params={("sim", "obs_live_compat"): 1}))
    space = ActionSpace()
    policy.eval()
    obs, _ = env.reset(seed)
    wins = losses = timeouts = 0
    speed, moving, steps = 0.0, 0.0, 0
    aim: list[np.ndarray] = []
    turns: dict[str, list[np.ndarray]] = {"visible_yaw": [], "visible_pitch": [], "hidden_yaw": [], "hidden_pitch": []}
    fire_steps = 0.0
    while wins + losses + timeouts < episodes:
        ego_team = env.globals[:, GF["ego_team"]].copy()
        with torch.no_grad():
            pitch, yaw, btn = policy.act(torch.from_numpy(obs).to(device).clamp(-OBS_CLAMP, OBS_CLAMP), greedy=greedy)
        pitch, yaw, btn = pitch.cpu().numpy(), yaw.cpu().numpy(), btn.cpu().numpy()
        err = aim_error_deg(obs)
        seen = np.isfinite(err)
        aim.append(err[seen])
        dy, dp = np.abs(space.dequantize_yaw(yaw)), np.abs(space.dequantize_pitch(pitch))
        for key, sel in (("visible", seen), ("hidden", ~seen)):
            turns[f"{key}_yaw"].append(dy[sel])
            turns[f"{key}_pitch"].append(dp[sel])
        speed += float(np.hypot(obs[:, 8], obs[:, 9]).sum() * 250.0)
        moving += float(btn[:, :4].any(axis=1).sum())
        fire_steps += float(btn[:, FIRE].sum())
        steps += len(obs)
        buttons = np.zeros((len(obs), 12), dtype=np.float32)
        buttons[:, TRAINABLE_BUTTONS] = btn
        obs, _, term, trunc, _ = env.step({"pitch_bin": pitch, "yaw_bin": yaw, "buttons": buttons})
        for b in np.flatnonzero(term | trunc):
            winner = 0
            for row in env.events[b, : env.n_events[b]]:
                if int(row[0]) == 3:  # round_end
                    winner = int(row[7])
            if trunc[b]:
                timeouts += 1
            elif winner == int(ego_team[b]):
                wins += 1
            else:
                losses += 1
    n = wins + losses + timeouts
    aim_all = np.concatenate(aim)
    return {
        "scenarios": [s.name for s in scenarios],
        "actions": "greedy" if greedy else "sampled",
        "episodes": n, "win_rate": wins / n, "loss_rate": losses / n, "timeout_rate": timeouts / n,
        "mean_speed_units_per_s": speed / steps,
        "share_steps_holding_a_movement_key": moving / steps,
        "share_steps_firing": fire_steps / steps,
        "share_steps_enemy_visible": float(len(aim_all) / steps),
        "median_aim_error_to_visible_enemy_deg": float(np.median(aim_all)) if len(aim_all) else None,
        "turn_size_deg": {k: quantile_dict(np.concatenate(v)) for k, v in turns.items()},
    }  # fmt: skip


def human_reference(d: dict[str, np.ndarray], data: Path) -> dict:
    """The same closed-loop quantities measured on the held-out human samples."""
    obs = d["obs"]
    err = aim_error_deg(obs)
    ref = json.loads((data / "human_turn_size_16hz.json").read_text())
    return {
        "mean_speed_units_per_s": float(np.hypot(obs[:, 8].astype(np.float32), obs[:, 9].astype(np.float32)).mean() * 250.0),
        "share_steps_holding_a_movement_key": float(d["buttons"][:, :4].any(axis=1).mean()),
        "share_steps_firing": float(d["buttons"][:, FIRE].mean()),
        "share_steps_enemy_visible": float(np.isfinite(err).mean()),
        "median_aim_error_to_visible_enemy_deg": float(np.median(err[np.isfinite(err)])),
        "turn_size_deg_train_reference": {
            "enemy_in_line_of_sight_yaw": ref["enemy_in_line_of_sight"]["abs_yaw"]["quantiles_deg"],
            "enemy_in_line_of_sight_pitch": ref["enemy_in_line_of_sight"]["abs_pitch"]["quantiles_deg"],
            "no_enemy_in_line_of_sight_yaw": ref["no_enemy_in_line_of_sight"]["abs_yaw"]["quantiles_deg"],
            "no_enemy_in_line_of_sight_pitch": ref["no_enemy_in_line_of_sight"]["abs_pitch"]["quantiles_deg"],
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/human_prior")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--combat-weight", type=float, default=4.0)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--embed", type=int, default=192)
    ap.add_argument("--dropout", type=float, default=0.1, help="trunk dropout while training")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--max-matches", type=int, default=0, help="per split, 0 = all (for quick runs)")
    ap.add_argument("--closed-loop-episodes", type=int, default=2000)
    ap.add_argument("--eval-only", action="store_true", help="load --out/policy.pt instead of training")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    space = ActionSpace()
    policy = HumanPriorPolicy(hidden=args.hidden, embed=args.embed, dropout=args.dropout).to(device)
    held = load_split(data, "heldout", args.max_matches)
    print(f"held-out clean samples: {len(held['combat']):,}", flush=True)

    if args.eval_only:
        policy.load_state_dict(torch.load(out / "policy.pt", map_location=device)["state_dict"])
    else:
        train = load_split(data, "train", args.max_matches)
        n = len(train["combat"])
        weight = np.where(train["combat"], args.combat_weight, 1.0).astype(np.float32)
        print(f"train clean samples: {n:,}, combat share {train['combat'].mean():.4f}", flush=True)
        t_obs = torch.from_numpy(train["obs"]).to(device)  # float16 on the device
        t_pitch = torch.from_numpy(train["pitch_bin"].astype(np.int64)).to(device)
        t_yaw = torch.from_numpy(train["yaw_bin"].astype(np.int64)).to(device)
        t_btn = torch.from_numpy(train["buttons"].astype(np.float32)).to(device)
        t_w = torch.from_numpy(weight).to(device)
        # A fixed held-out subset for the loss curve and checkpoint choice.
        vi = rng.choice(len(held["combat"]), size=min(300_000, len(held["combat"])), replace=False)
        v_obs = torch.from_numpy(held["obs"][vi]).to(device)
        v_pitch = torch.from_numpy(held["pitch_bin"][vi].astype(np.int64)).to(device)
        v_yaw = torch.from_numpy(held["yaw_bin"][vi].astype(np.int64)).to(device)
        v_btn = torch.from_numpy(held["buttons"][vi].astype(np.float32)).to(device)
        v_w = torch.from_numpy(np.where(held["combat"][vi], args.combat_weight, 1.0).astype(np.float32)).to(device)

        def loss_of(x, pitch, yaw, btn, w) -> tuple[torch.Tensor, dict[str, float]]:
            lp, ly, lb = policy(x.float().clamp(-OBS_CLAMP, OBS_CLAMP))
            ce_p = F.cross_entropy(lp, pitch, reduction="none")
            ce_y = F.cross_entropy(ly, yaw, reduction="none")
            bce = F.binary_cross_entropy_with_logits(lb, btn, reduction="none").sum(-1)
            total = ((ce_p + ce_y + bce) * w).sum() / w.sum()
            return total, {"pitch_ce": ce_p.mean().item(), "yaw_ce": ce_y.mean().item(), "button_bce": bce.mean().item()}

        opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.03, final_div_factor=100)
        config = {**vars(args), "obs_clamp": OBS_CLAMP, "train_samples": n, "combat_share_train": float(train["combat"].mean()),
                  "params": sum(p.numel() for p in policy.parameters())}  # fmt: skip
        (out / "config.json").write_text(json.dumps(config, indent=1))
        best, t0 = math.inf, time.time()
        log = (out / "log.jsonl").open("w")
        run_loss = 0.0
        for step in range(1, args.steps + 1):
            policy.train()
            idx = torch.randint(0, n, (args.batch,), device=device)
            loss, _ = loss_of(t_obs[idx], t_pitch[idx], t_yaw[idx], t_btn[idx], t_w[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % 50 == 0:
                run_loss += loss.item()
            if step % args.eval_every == 0 or step == args.steps:
                policy.eval()
                with torch.no_grad():
                    parts = [loss_of(v_obs[lo : lo + 65536], v_pitch[lo : lo + 65536], v_yaw[lo : lo + 65536], v_btn[lo : lo + 65536], v_w[lo : lo + 65536])
                             for lo in range(0, len(vi), 65536)]  # fmt: skip
                    sizes = [float(v_w[lo : lo + 65536].sum()) for lo in range(0, len(vi), 65536)]
                    val = sum(float(p[0]) * s for p, s in zip(parts, sizes)) / sum(sizes)
                row = {"step": step, "minutes": (time.time() - t0) / 60, "train_loss": run_loss / (args.eval_every / 50), "heldout_loss": val, **parts[0][1]}
                run_loss = 0.0
                if val < best:
                    best = val
                    torch.save({"state_dict": policy.state_dict(), "config": config, "step": step, "heldout_loss": val}, out / "policy.pt")
                    row["saved"] = True
                log.write(json.dumps(row) + "\n")
                log.flush()
                print(json.dumps(row), flush=True)
        log.close()
        del t_obs, v_obs, train
        policy.load_state_dict(torch.load(out / "policy.pt", map_location=device)["state_dict"])

    metrics = evaluate(policy, held, device, space)
    metrics["combat_weight"] = args.combat_weight
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print(json.dumps(metrics, indent=1), flush=True)
    if args.closed_loop_episodes > 0:
        loop = {
            "human_heldout_reference": human_reference(held, data),
            "sampled": closed_loop(policy, device, args.closed_loop_episodes, greedy=False),
            "greedy": closed_loop(policy, device, args.closed_loop_episodes, greedy=True),
        }
        (out / "closed_loop.json").write_text(json.dumps(loop, indent=1))
        print(json.dumps(loop, indent=1), flush=True)


if __name__ == "__main__":
    main()
