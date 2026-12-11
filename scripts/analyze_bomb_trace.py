#!/usr/bin/env python3
"""Plant timing from the live `bomb` recordings (`record_sim_trace.py --blocks bomb`).

Per episode: the server tick the C4 was selected (the step with weapon class 42), the first
tick the ego held it (`active_weapon_id` 49), the first tick of each run of held fire with
the C4 out, and the `bomb_planted` tick. Reports the draw time (selection to C4 in hand), the
plant time (start of the last fire run before the plant to `bomb_planted`, in ticks), whether
releasing fire or pressing forward restarted or cancelled the plant, and whether a plant
happened outside a site. Compare with the sim (`SimParams::plant_time` 216 ticks; releasing
`use` restarts; a planting player does not move).

    python scripts/analyze_bomb_trace.py data/live_traces/bomb
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

C4_ID = 49


def episode(path: Path) -> dict:
    d = json.load(gzip.open(path))
    slot = d["meta"]["ego_slot"]
    sel_tick = held_tick = planted_tick = None
    runs: list[int] = []  # first tick of each run of fire held with the C4 out
    firing = False
    moved = 0.0
    start = None
    for st in d["steps"]:
        snap = st["snapshot"]
        me = next((p for p in snap["players"] if p["slot"] == slot), None)
        if me is None:
            continue
        if start is None:
            start = (me["pos_x"], me["pos_y"])
        if "c4" in st["keys"] and sel_tick is None:
            sel_tick = snap["tick"]
        if held_tick is None and me["active_weapon_id"] == C4_ID:
            held_tick = snap["tick"]
        fire = "fire" in st["keys"] and me["active_weapon_id"] == C4_ID
        if fire and not firing:
            runs.append(snap["tick"])
        firing = fire
        if planted_tick is None:
            moved = max(moved, ((me["pos_x"] - start[0]) ** 2 + (me["pos_y"] - start[1]) ** 2) ** 0.5)
        for e in snap["events"]:
            if e.get("event") == "bomb_planted" and planted_tick is None:
                planted_tick = int(e["tick"])
    last_run = max((t for t in runs if planted_tick is None or t <= planted_tick), default=None)
    return {
        "label": d["meta"]["label"],
        "draw_ticks": None if sel_tick is None or held_tick is None else held_tick - sel_tick,
        "fire_runs": len(runs),
        "planted": planted_tick is not None,
        "plant_ticks_from_last_run": None if planted_tick is None or last_run is None else planted_tick - last_run,
        "plant_ticks_from_first_run": None if planted_tick is None or not runs else planted_tick - runs[0],
        "moved_before_plant_u": round(moved, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", type=Path)
    args = ap.parse_args()
    rows = [episode(p) for p in sorted(args.dir.glob("bomb_*.json.gz"))]
    if not rows:
        raise SystemExit(f"no bomb_*.json.gz in {args.dir}")
    for r in rows:
        print(json.dumps(r))
    full = [r["plant_ticks_from_last_run"] for r in rows if r["label"].startswith("plant_full") and r["planted"]]
    print(f"full plants: {len(full)} planted, plant ticks {sorted(full)} (sim: 216 from when the key lands, i.e. about 214 by this measure)")


if __name__ == "__main__":
    main()
