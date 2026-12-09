"""Train one behaviour-cloning recipe on the human-prior samples, each one change from a base.

Base: `HumanPriorPolicy` on the current observation only (no history, no past actions),
cross-entropy on the pitch and yaw bins plus binary cross-entropy on the 9 buttons, combat
steps (a visible enemy in the observation, or the ego fired in the last second) weighted
`--combat-weight`. Fit on the train matches except the last `--val-matches`; the checkpoint
is the one with the lowest loss on those held-back TRAIN matches, measured with the recipe's
own targets and weights. The held-out split is never read here.

Recipes (flags; none = base), see `cs2rl.sim.human_prior_recipes`:
  --horizon K          aim target = mean per-step view change over the next K steps (sum / K,
                       same bins), so executing the prediction each step applies one step's
                       share. --horizon-fire any: fire target = fire at any of those K steps.
  --outcome only|weight  train only on, or weight by --outcome-weight, steps that lead to gun
                       damage on an enemy within --outcome-window (1.5 s) in a fight the ego
                       does not lose.
  --onset-weight W     combat steps whose label starts a turn or starts firing weigh W.
  --move-onset-weight W  steps whose label presses or releases a direction key weigh W.
  --mask-self I,J,..   own features hidden from the policy in training and at play.

Outputs under `--out`: policy.pt (state dict + config), config.json, log.jsonl.

Usage: python scripts/train_human_prior_recipe.py --out runs/human_prior_recipes/h4 --horizon 4 --horizon-fire any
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
from cs2rl.sim import human_prior_recipes as recipes
from cs2rl.sim.human_prior import split_match_ids
from cs2rl.sim.human_prior_policy import TRAINABLE_BUTTON_NAMES, TRAINABLE_BUTTONS, HumanPriorPolicy

OBS_CLAMP = 5.0
FIRE = TRAINABLE_BUTTON_NAMES.index("fire")


def recipe_samples(data: Path, labels: str, match_ids: list[str], args: argparse.Namespace, space: ActionSpace) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Targets of the given matches under the recipe in `args`: obs, pitch/yaw bins, the 9
    buttons and the weight of every target row, plus counts."""
    cols: dict[str, list[np.ndarray]] = {k: [] for k in ("obs", "pitch_bin", "yaw_bin", "buttons", "weight")}
    count = {k: 0 for k in ("stored", "clean", "combat", "horizon_valid", "outcome_kept", "turn_onset", "fire_onset", "onset_weighted", "move_onset", "targets")}
    for match_id in match_ids:
        with np.load(data / "shards" / f"match={match_id}.npz") as z:
            d = {k: z[k] for k in ("obs", "pitch_bin", "yaw_bin", "d_pitch", "d_yaw", "buttons", "mask", "round", "player_id", "tick", "enemy_visible", "fired_recent")}
        key = (d["round"], d["player_id"], d["tick"])
        clean = d["mask"] == 0
        combat = d["enemy_visible"] | d["fired_recent"]
        buttons = d["buttons"][:, TRAINABLE_BUTTONS].copy()
        pitch_bin, yaw_bin = d["pitch_bin"], d["yaw_bin"]
        target = clean.copy()
        weight = np.where(combat, args.combat_weight, 1.0).astype(np.float32)
        count["stored"] += len(clean)
        count["clean"] += int(clean.sum())
        count["combat"] += int((clean & combat).sum())
        if args.horizon > 1:
            yaw, pitch, fire_any, valid = recipes.horizon_targets(*key, d["d_yaw"], d["d_pitch"], buttons[:, FIRE], clean, args.horizon)
            yaw_bin, pitch_bin = space.quantize_yaw(yaw).astype(np.uint8), space.quantize_pitch(pitch).astype(np.uint8)
            if args.horizon_fire == "any":
                buttons[:, FIRE] = fire_any
            target &= valid
            count["horizon_valid"] += int(valid.sum())
        if args.outcome != "none":
            keep = recipes.outcome_keep(recipes.load_outcome_index(data, labels, match_id), soon_ticks=round(args.outcome_window * 64))
            count["outcome_kept"] += int((keep & target).sum())
            if args.outcome == "only":
                target &= keep
            else:
                weight = np.where(keep, args.outcome_weight, weight).astype(np.float32)
        if args.onset_weight > 0:
            turn_onset, fire_onset = recipes.onset_flags(*key, d["d_yaw"], d["d_pitch"], d["buttons"][:, TRAINABLE_BUTTONS[FIRE]])
            onset = (turn_onset | fire_onset) & combat
            count["turn_onset"] += int((turn_onset & combat & target).sum())
            count["fire_onset"] += int((fire_onset & combat & target).sum())
            count["onset_weighted"] += int((onset & target).sum())
            weight = np.where(onset, args.onset_weight, weight).astype(np.float32)
        if args.move_onset_weight > 0:
            # Steps whose label presses or releases a direction key (it differs from the step before).
            prev = recipes.step_index(*key, (-1,))[:, 0]
            keys = d["buttons"][:, TRAINABLE_BUTTONS][:, :4]
            change = (prev >= 0) & (keys != keys[np.maximum(prev, 0)]).any(axis=1)
            count["move_onset"] += int((change & target).sum())
            weight = np.where(change, np.maximum(weight, args.move_onset_weight), weight).astype(np.float32)
        count["targets"] += int(target.sum())
        for k, v in (("obs", d["obs"]), ("pitch_bin", pitch_bin), ("yaw_bin", yaw_bin), ("buttons", buttons), ("weight", weight)):
            cols[k].append(v[target])
    return {k: np.concatenate(v) for k, v in cols.items()}, count


def to_device(d: dict[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "obs": torch.from_numpy(d["obs"]).to(device),  # float16
        "pitch": torch.from_numpy(d["pitch_bin"].astype(np.int64)).to(device),
        "yaw": torch.from_numpy(d["yaw_bin"].astype(np.int64)).to(device),
        "buttons": torch.from_numpy(d["buttons"].astype(np.float32)).to(device),
        "weight": torch.from_numpy(d["weight"]).to(device),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/human_prior")
    ap.add_argument("--out", required=True)
    ap.add_argument("--horizon", type=int, default=1)
    ap.add_argument("--horizon-fire", choices=("step", "any"), default="step")
    ap.add_argument("--outcome", choices=("none", "only", "weight"), default="none")
    ap.add_argument("--outcome-weight", type=float, default=40.0)
    ap.add_argument("--outcome-window", type=float, default=1.5, help="seconds within which the step must lead to gun damage on an enemy")
    ap.add_argument("--onset-weight", type=float, default=0.0, help="0 = off")
    ap.add_argument("--move-onset-weight", type=float, default=0.0, help="weight of steps whose label presses or releases a direction key; 0 = off")
    ap.add_argument("--mask-self", default="", help="comma-separated own-feature indices the policy does not read, e.g. 8,9,10,14,15 (velocity, on ground, duck)")
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--combat-weight", type=float, default=4.0)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--embed", type=int, default=192)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--val-matches", type=int, default=3, help="train matches held back for checkpoint choice")
    ap.add_argument("--val-samples", type=int, default=300_000)
    ap.add_argument("--max-matches", type=int, default=0, help="train matches to fit on, 0 = all (for quick runs)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    labels = json.loads((data / "manifest.json").read_text())["labels"]
    ids = split_match_ids(data, "train")
    fit_ids, val_ids = ids[: -args.val_matches], ids[-args.val_matches :]
    if args.max_matches:
        fit_ids = fit_ids[: args.max_matches]
    if not fit_ids or not val_ids:
        raise SystemExit("need at least one match to fit on and one to validate on")
    space = ActionSpace()

    val_np, val_count = recipe_samples(data, labels, val_ids, args, space)
    pick = rng.permutation(len(val_np["weight"]))[: args.val_samples]
    val = to_device({k: v[pick] for k, v in val_np.items()}, device)
    fit_np, fit_count = recipe_samples(data, labels, fit_ids, args, space)
    n, n_val = len(fit_np["weight"]), len(pick)
    if n == 0 or n_val == 0:
        raise SystemExit("the recipe leaves no targets")
    weight_mass = {"total": float(fit_np["weight"].sum()), "max": float(fit_np["weight"].max())}
    fit = to_device(fit_np, device)
    del fit_np, val_np
    print(f"fit on {len(fit_ids)} matches: {json.dumps(fit_count)}; validate on {val_ids}: {n_val:,} of {val_count['targets']:,} targets", flush=True)

    args.mask_self = [int(v) for v in args.mask_self.split(",") if v]
    policy = HumanPriorPolicy(hidden=args.hidden, embed=args.embed, dropout=args.dropout, mask_self=tuple(args.mask_self)).to(device)
    config = {**vars(args), "obs_clamp": OBS_CLAMP, "fit_matches": fit_ids, "val_matches_ids": val_ids, "fit_counts": fit_count, "val_counts": val_count,
              "fit_weight": weight_mass, "params": sum(p.numel() for p in policy.parameters())}  # fmt: skip
    (out / "config.json").write_text(json.dumps(config, indent=1))

    def loss_of(d: dict[str, torch.Tensor], idx: torch.Tensor | slice) -> tuple[torch.Tensor, float, dict[str, float]]:
        lp, ly, lb = policy(d["obs"][idx].float().clamp(-OBS_CLAMP, OBS_CLAMP))
        ce_p = F.cross_entropy(lp, d["pitch"][idx], reduction="none")
        ce_y = F.cross_entropy(ly, d["yaw"][idx], reduction="none")
        bce = F.binary_cross_entropy_with_logits(lb, d["buttons"][idx], reduction="none").sum(-1)
        w = d["weight"][idx]
        parts = {"pitch_ce": ce_p.mean().item(), "yaw_ce": ce_y.mean().item(), "button_bce": bce.mean().item()}
        return ((ce_p + ce_y + bce) * w).sum() / w.sum(), float(w.sum()), parts

    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.03, final_div_factor=100)
    best, t0, run_loss = math.inf, time.time(), 0.0
    log = (out / "log.jsonl").open("w")
    for step in range(1, args.steps + 1):
        policy.train()
        loss, _, _ = loss_of(fit, torch.randint(0, n, (args.batch,), device=device))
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
                parts = [loss_of(val, slice(lo, lo + 65536)) for lo in range(0, n_val, 65536)]
            val_loss = sum(float(p[0]) * p[1] for p in parts) / sum(p[1] for p in parts)
            row = {"step": step, "minutes": (time.time() - t0) / 60, "train_loss": run_loss / (args.eval_every / 50), "val_loss": val_loss, **parts[0][2]}
            run_loss = 0.0
            if val_loss < best:
                best = val_loss
                torch.save({"state_dict": policy.state_dict(), "config": config, "step": step, "val_loss": val_loss}, out / "policy.pt")
                row["saved"] = True
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(json.dumps(row), flush=True)
    log.close()


if __name__ == "__main__":
    main()
