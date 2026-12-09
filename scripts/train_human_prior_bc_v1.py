"""Behaviour-clone human play with a history of past observations (human prior v1).

Same loss and heads as `scripts/train_human_prior_bc.py`, but the input is the current
observation plus the same ego's observations 1, 2, 3, 4, 8, 16, 32 and 48 steps earlier in
the round (`HumanPriorHistoryPolicy`). No past action is an input. Targets are the clean
samples (mask == 0); flagged samples (flash, smoke, plant/defuse, after round end, teleport)
are never targets but do appear as history context, because in the simulator the history is
always the unbroken stream of past observations.

The checkpoint is chosen on `--val-matches` matches taken from the end of the TRAIN split
and not trained on; the held-out split is not read here. Evaluate with
`scripts/eval_human_prior.py`.

Outputs under `--out`: policy.pt (state dict + config), config.json, log.jsonl.

Usage: python scripts/train_human_prior_bc_v1.py --out runs/human_prior_bc_v1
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

from cs2rl.sim import human_prior_recipes as recipes
from cs2rl.sim.human_prior import load_history_samples, split_match_ids
from cs2rl.sim.human_prior_eval import gather_history
from cs2rl.sim.human_prior_policy import HISTORY_OFFSETS, TRAINABLE_BUTTONS, HumanPriorHistoryPolicy


def outcome_mask(data: str, match_ids: list[str], window: float) -> np.ndarray:
    """`recipes.outcome_keep` for every stored sample of the matches, in `load_history_samples` order."""
    labels = json.loads((Path(data) / "manifest.json").read_text())["labels"]
    return np.concatenate([recipes.outcome_keep(recipes.load_outcome_index(data, labels, m), soon_ticks=round(window * 64)) for m in match_ids])


def to_device(
    d: dict[str, np.ndarray], combat_weight: float, device: torch.device, keep: np.ndarray | None = None, outcome_weight: float = 0.0
) -> dict[str, torch.Tensor]:
    weight = np.where(d["enemy_visible"] | d["fired_recent"], combat_weight, 1.0).astype(np.float32)
    if keep is not None:  # steps that lead to damage in a fight the ego does not lose
        if len(keep) != len(weight):
            raise ValueError(f"outcome index covers {len(keep)} samples, the shards {len(weight)}")
        weight = np.where(keep, outcome_weight, weight).astype(np.float32)
    return {
        "obs": torch.from_numpy(d["obs"]).to(device),  # float16, every sample
        "hist": torch.from_numpy(d["hist"]).to(device),
        "pitch": torch.from_numpy(d["pitch_bin"].astype(np.int64)).to(device),
        "yaw": torch.from_numpy(d["yaw_bin"].astype(np.int64)).to(device),
        "buttons": torch.from_numpy(d["buttons"][:, TRAINABLE_BUTTONS].astype(np.float32)).to(device),
        "weight": torch.from_numpy(weight).to(device),
        "targets": torch.from_numpy(np.flatnonzero(d["mask"] == 0)).to(device),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/human_prior")
    ap.add_argument("--out", required=True)
    ap.add_argument("--outcome", choices=("none", "weight"), default="none", help="weight steps that lead to gun damage in a fight the ego does not lose")
    ap.add_argument("--outcome-weight", type=float, default=40.0)
    ap.add_argument("--outcome-window", type=float, default=1.5, help="seconds")
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--combat-weight", type=float, default=4.0)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--embed", type=int, default=192)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--no-relative", action="store_true", help="ablation: no view/position change features, raw past observations only")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--val-matches", type=int, default=3, help="train matches held back for checkpoint choice")
    ap.add_argument("--val-samples", type=int, default=300_000)
    ap.add_argument("--max-matches", type=int, default=0, help="train matches to fit on, 0 = all (for quick runs)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ids = split_match_ids(args.data, "train")
    fit_ids, val_ids = ids[: -args.val_matches], ids[-args.val_matches :]
    if args.max_matches:
        fit_ids = fit_ids[: args.max_matches]
    if not fit_ids or not val_ids:
        raise SystemExit("need at least one match to fit on and one to validate on")

    val_np = load_history_samples(args.data, val_ids)
    keep = (lambda ids: outcome_mask(args.data, ids, args.outcome_window)) if args.outcome == "weight" else (lambda ids: None)
    val = to_device(val_np, args.combat_weight, device, keep(val_ids), args.outcome_weight)
    val["targets"] = val["targets"][torch.from_numpy(rng.permutation(len(val["targets"]))[: args.val_samples]).to(device)]
    fit_np = load_history_samples(args.data, fit_ids)
    fit = to_device(fit_np, args.combat_weight, device, keep(fit_ids), args.outcome_weight)
    n = len(fit["targets"])
    present_share = float((fit_np["hist"][fit_np["mask"] == 0] >= 0).mean())
    print(f"fit on {len(fit_ids)} matches: {len(fit_np['mask']):,} samples, {n:,} targets; history slots present {present_share:.4f}; "
          f"validate on {val_ids}: {len(val['targets']):,} targets", flush=True)  # fmt: skip
    del fit_np, val_np

    policy = HumanPriorHistoryPolicy(args.hidden, args.embed, args.dim, args.layers, args.heads, args.dropout, relative=not args.no_relative).to(device)
    config = {**vars(args), "history_offsets": list(HISTORY_OFFSETS), "fit_matches": fit_ids, "val_matches_ids": val_ids, "fit_targets": n,
              "history_slots_present": present_share, "params": sum(p.numel() for p in policy.parameters())}  # fmt: skip
    (out / "config.json").write_text(json.dumps(config, indent=1))

    def loss_of(d: dict[str, torch.Tensor], idx: torch.Tensor) -> tuple[torch.Tensor, float, dict[str, float]]:
        lp, ly, lb = policy(*gather_history(d["obs"], d["hist"], idx))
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
        idx = fit["targets"][torch.randint(0, n, (args.batch,), device=device)]
        loss, _, _ = loss_of(fit, idx)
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
                parts = [loss_of(val, val["targets"][lo : lo + 16384]) for lo in range(0, len(val["targets"]), 16384)]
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
