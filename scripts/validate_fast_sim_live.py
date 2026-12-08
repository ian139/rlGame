"""Validate the fast simulator against live-fleet traces from `scripts/record_sim_trace.py`.

Usage: python scripts/validate_fast_sim_live.py --train 'data/live_traces/dry2/*m4a1*.json.gz' \
           --heldout 'data/live_traces/dry2/*ak47*.json.gz' 'data/live_traces/trace/move_000[0-3]*.json.gz'
Exit code 1 when any bound is not met.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys

from cs2rl.sim.validate_live import run_live_validation


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--heldout", nargs="+", required=True)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    train = sorted(f for g in args.train for f in glob.glob(g))
    held = sorted(f for g in args.heldout for f in glob.glob(g))
    if not train or not held or set(train) & set(held):
        raise SystemExit(f"need disjoint non-empty train ({len(train)}) and held-out ({len(held)}) file sets")
    r = run_live_validation(train, held)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(r, f, indent=1, default=float)
    t = r["timing"]
    print(f"episodes: {r['train_files']} train, {r['heldout_files']} held-out; {t['steps']} steps")
    print(f"server ticks per step: {t['histogram']} (exactly 4 in {t['ticks_per_step_is_4_rate']:.1%})")
    print(f"fitted delays (train): keys {r['fit']['key_delay_ticks']} ticks, mouse {r['fit']['mouse_delay_ticks']} ticks")
    print("\nMovement through the bridge, position error in units (median / p90 / max)")
    for name in ("unfitted_heldout_movement", "train_movement", "heldout_movement"):
        m = r[name]
        cells = "  ".join(f"{h:>2} steps: {v['pos_err_median']:.2f} / {v['pos_err_p90']:.2f} / {v['pos_err_max']:.2f}" for h, v in m["horizons"].items())
        print(f"  {name:<26} n={m['windows']:<4} {cells}")
    v = r["view"][r["view_best_lag"]]
    print(f"\nView angles ({r['view_best_lag']}, n={v['n']}): yaw p95 {v['yaw_err_p95']:.5f} deg, pitch p95 {v['pitch_err_p95']:.5f} deg")
    s = r["spotted"]
    print(f"Spotted mask (ego as viewer, n={s['pairs']}): agreement {s['agreement']:.3f}; sim only {s['sim_only']}, live only {s['live_only']}")
    print(f"Spawn: live armor {r['spawn']['ego_armor_values']}, helmet {r['spawn']['ego_helmet_values']}")
    print("\nBounds")
    failed = 0
    for b in r["bounds"]:
        failed += not b["met"]
        op = "<=" if b["kind"] == "max" else ">="
        print(f"  {'MET ' if b['met'] else 'FAIL'} {b['check']:<28} {b['value']:>9.4f} {op} {b['bound']:<6} ({b['why']})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
