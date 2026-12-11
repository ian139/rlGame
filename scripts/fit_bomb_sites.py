#!/usr/bin/env python3
"""Fit Dust2's plant zones from the human matches: one box per bomb site.

Every `bomb_planted` event names its site (`BombsiteA` / `BombsiteB`) and its planter; the
planter's feet position at that tick is a point inside the game's plant zone. The box per site
is the points' extent plus `--margin` units each way horizontally (and from 32 u below to 64 u
above vertically). It under-covers the real trigger zone where humans never plant, which only
removes plant spots no human used.

    python scripts/fit_bomb_sites.py [--labels <labels/map=de_dust2>] [--margin 32]
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

DEFAULT_LABELS = Path("/Users/ian/Projects/rlGame/.cache/cs2/labels/map=de_dust2")


def plants(labels: Path) -> list[dict]:
    rows = []
    for m in sorted(glob.glob(str(labels / "match=*"))):
        e = pq.read_table(f"{m}/events.parquet", columns=["tick", "event", "player_id", "site"]).to_pandas()
        e = e[e.event == "bomb_planted"]
        if e.empty:
            continue
        s = pq.read_table(f"{m}/states.parquet", columns=["tick", "player_id", "pos_x", "pos_y", "pos_z"]).to_pandas().set_index(["tick", "player_id"])
        for r in e.itertuples():
            key = (int(r.tick), int(r.player_id))
            if key in s.index:
                st = s.loc[key]
                rows.append({"match": m.split("=")[-1], "site": str(r.site), "pos": [float(st.pos_x), float(st.pos_y), float(st.pos_z)]})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    ap.add_argument("--margin", type=float, default=32.0)
    args = ap.parse_args()
    rows = plants(args.labels)
    out = {}
    for site in sorted({r["site"] for r in rows}):
        a = np.array([r["pos"] for r in rows if r["site"] == site])
        lo, hi = a.min(axis=0), a.max(axis=0)
        out[site] = {
            "plants": len(a),
            "min": [round(float(lo[0] - args.margin)), round(float(lo[1] - args.margin)), round(float(lo[2] - 32.0))],
            "max": [round(float(hi[0] + args.margin)), round(float(hi[1] + args.margin)), round(float(hi[2] + 64.0))],
        }
    print(json.dumps({"matches_with_plants": len({r["match"] for r in rows}), "sites": out}, indent=1))


if __name__ == "__main__":
    main()
