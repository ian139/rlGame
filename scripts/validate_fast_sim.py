"""Validate the fast simulator against recorded traces and print the divergence table.

Fits the free movement constants on the train matches, then reports train (fitted) and
held-out errors separately and checks the held-out numbers against the stated bounds.
Exit code 1 when any bound is not met.

Usage: python scripts/validate_fast_sim.py [--traces data/sim_traces] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import sys

from cs2rl.sim.validate import HORIZONS, run_validation


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", default="data/sim_traces")
    ap.add_argument("--json", default=None)
    ap.add_argument("--no-fit", action="store_true")
    args = ap.parse_args()
    r = run_validation(args.traces, fit=not args.no_fit)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(r, f, indent=1, default=float)

    print(f"mesh: {r['mesh']}")
    if "fit" in r:
        h = r["fit"]["history"]
        print(f"fit (train): loss {h[0]['loss']:.3f} -> {h[-1]['loss']:.3f}; values {r['fit']['fitted']}")
    print("\nMovement replay error (units; speed in u/s). baseline = keep the start velocity")
    print(f"{'split':<18}{'ticks':>6}{'pos med':>9}{'pos p90':>9}{'spd med':>9}{'spd p90':>9}{'base med':>10}{'n':>8}")
    rows = [("unfitted heldout", r["unfitted"]["heldout"]), ("train (fitted)", r["train"]["movement"]), ("heldout", r["heldout"]["movement"])]
    for name, mv in rows:
        for h in HORIZONS:
            x = mv["horizons"][h]
            print(f"{name:<18}{h:>6}{x['pos_err_median']:>9.2f}{x['pos_err_p90']:>9.2f}{x['speed_err_median']:>9.2f}{x['speed_err_p90']:>9.2f}{x['baseline_pos_err_median']:>10.2f}{mv['windows']:>8}")
    print("\nHeld-out position error at 64 ticks by stratum (median / p90, n)")
    for name, st in r["heldout"]["movement"]["horizons"][64]["by_stratum"].items():
        print(f"  {name:<6}{st['pos_err_median']:>7.2f} /{st['pos_err_p90']:>7.2f}  n={st['n']}")
    for split in ("train", "heldout"):
        d = r[split]["damage"]
        print(f"\nDamage per hit, {split} ({d['n_all']} single non-lethal rifle hits)")
        for k in ("clean", "partial_cover", "blocked_wallbang", "generic_hitgroup", "friendly_fire_clean"):
            x = d[k]
            if x["n"]:
                print(f"  {k:<20} n={x['n']:<5} exact {x['exact_rate_vs_event']:.3f}  within1 {x['within_1_rate_vs_event']:.3f}  armor exact {x['armor_exact_rate']:.3f}  mean |err| {x['mean_abs_err']:.2f}")
        print("  clean hits by distance: " + ", ".join(f"{k}: exact {v['exact_rate_vs_event']:.3f} (n={v['n']})" for k, v in d["by_distance"].items() if v["n"]))
        los = r[split]["los"]
        print(f"  line of sight on unpenetrated kills: clear {los['clear_rate_any_path']:.4f} (centre point only {los['clear_rate_centre_point']:.4f}), n={los['n']}")
        for f in r[split]["fire"]:
            print(f"  weapon {f['weapon_id']}: shot interval true {f['true_interval_ticks']:.3f} ticks, sim in {f['sim_interval_ticks_bounds'][0]:.3f}..{f['sim_interval_ticks_bounds'][1]:.3f}; refill after empty sim {f['sim_refill_after_empty_ticks_bounds']} ticks")
    print("\nBounds on held-out data")
    failed = 0
    for b in r["bounds_heldout"]:
        failed += not b["met"]
        op = "<=" if b["kind"] == "max" else ">="
        print(f"  {'MET ' if b['met'] else 'FAIL'} {b['check']:<32} {b['value']:>9.4f} {op} {b['bound']:<7} ({b['why']})")
    print("\nNot validated without a live trace:")
    for p in r["pending_live_checks"]:
        print(f"  - {p}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
