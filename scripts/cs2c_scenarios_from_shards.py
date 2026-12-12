#!/usr/bin/env python3
"""Build a cs2.c mode-5 spawn table from real labelled frames (packed shards with perception_raw.npz).

Each scenario is one real frame: slot 0 is the POV player at its feet position, view yaw and pitch;
the other alive players follow at their real positions, facing their nearest opponent (the dataset
stores no yaw for them). The synthetic frames then start from real engagement geometry, so the
distance spread and map locations match the real data.

  python scripts/cs2c_scenarios_from_shards.py --shards-dir data10k/shards/arm_b_1k_dust2 \
      --out data10k/cs2c_scenarios_dust2.npz --num 8000

Output npz: spawns float32 [S, 10, 6] (team 0 T / 1 CT, x, y, z, yaw, pitch), meta int32 [S, 2]
(players, round ticks), enemy_visible bool [S], source (sample_key, frame) for provenance.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

MAX_P = 10
BANDS = (0.0, 500.0, 1000.0, 2000.0, float("inf"))  # stratification bands for the nearest visible enemy (u)
TEAM_T, TEAM_CT = 2, 3


def view_angles(view: np.ndarray) -> tuple[float, float]:
    """Yaw (deg, atan2 of forward) and pitch (deg, positive = looking down) from a row-major view matrix."""
    fwd = -view[2, :3]
    fwd = fwd / max(1e-9, float(np.linalg.norm(fwd)))
    return math.degrees(math.atan2(fwd[1], fwd[0])), -math.degrees(math.asin(float(np.clip(fwd[2], -1.0, 1.0))))


def scenario_row(feet: np.ndarray, team: np.ndarray, alive: np.ndarray, is_self: np.ndarray, view: np.ndarray) -> tuple[np.ndarray, int] | None:
    """One frame -> (spawn rows [MAX_P, 6], players) or None if the POV player is not usable."""
    me = np.flatnonzero(is_self & alive)
    if len(me) != 1 or team[me[0]] not in (TEAM_T, TEAM_CT):
        return None
    others = [int(s) for s in np.flatnonzero(alive & ~is_self) if team[s] in (TEAM_T, TEAM_CT)]
    order = [int(me[0])] + others
    rows = np.zeros((MAX_P, 6), np.float32)
    yaw0, pitch0 = view_angles(view)
    for k, s in enumerate(order):
        rows[k, 0] = 0.0 if team[s] == TEAM_T else 1.0
        rows[k, 1:4] = feet[s]
        if k == 0:
            rows[k, 4], rows[k, 5] = yaw0, pitch0
            continue
        opp = [o for o in order if team[o] != team[s]]
        if opp:
            d = feet[opp] - feet[s]
            j = int(np.argmin(np.hypot(d[:, 0], d[:, 1])))
            rows[k, 4] = math.degrees(math.atan2(d[j, 1], d[j, 0]))
    if not any(team[o] != team[order[0]] for o in order[1:]):
        return None  # no opponent alive: elimination round would end at once
    return rows, len(order)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--num", type=int, default=8000)
    ap.add_argument("--per-shard", type=int, default=4, help="frames sampled per shard (spread over windows)")
    ap.add_argument("--enemy-frac", type=float, default=0.8, help="share of scenarios taken from frames with a visible enemy")
    ap.add_argument("--round-ticks", type=int, default=640)
    ap.add_argument("--stratify", action="store_true", help="equal quotas per band of the nearest visible enemy's distance (BANDS)")
    ap.add_argument("--far-per-shard", type=int, default=0,
                    help="with --stratify: also take up to this many frames per shard from the last band (rare), on top of --per-shard")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    root = Path(args.shards_dir)
    man = pd.read_parquet(root / "manifest.parquet")
    shards = man.drop_duplicates("shard_dir")["shard_dir"].tolist()
    rng = np.random.default_rng(args.seed)
    rng.shuffle(shards)
    n_enemy = int(round(args.num * args.enemy_frac))
    # kind: -1 = no visible enemy; 0 = any visible enemy, or with --stratify the band (0..3) of the nearest one
    n_kinds = len(BANDS) - 1 if args.stratify else 1
    want = {-1: args.num - n_enemy, **{k: n_enemy // n_kinds for k in range(n_kinds)}}
    got: dict[int, list] = {k: [] for k in want}
    for sh in shards:
        if all(len(got[k]) >= want[k] for k in got):
            break
        sdir = root / sh
        if not (sdir / "perception_raw.npz").is_file():
            continue
        with np.load(sdir / "perception_raw.npz") as raw, np.load(sdir / "perception.npz") as per:
            ok = raw["cam_ok"]
            vis = per["in_view"] & per["is_enemy"] & per["aim_clear"]
            vis_enemy = vis.any(-1)
            near = np.where(vis, per["aim_dist"], np.inf).min(-1)
            keys = man.loc[man["shard_dir"] == sh].sort_values("index_in_shard")["sample_key"].tolist()
            cand = np.argwhere(ok)
            if len(cand) == 0:
                continue
            taken = 0
            picks = cand[rng.choice(len(cand), size=min(len(cand), args.per_shard * 4), replace=False)]
            if args.stratify and args.far_per_shard:
                far = np.argwhere(ok & vis_enemy & (near >= BANDS[-2]))
                far = far[rng.choice(len(far), size=min(len(far), args.far_per_shard), replace=False)] if len(far) else far
                picks = np.concatenate([far.reshape(-1, 2), picks])
            n_far = len(picks) - min(len(cand), args.per_shard * 4)
            for j, (w, t) in enumerate(picks):
                kind = -1 if not vis_enemy[w, t] else (int(np.searchsorted(BANDS, near[w, t], side="right") - 1) if args.stratify else 0)
                if len(got[kind]) >= want[kind]:
                    continue
                r = scenario_row(raw["feet"][w, t], raw["team"][w, t], raw["alive"][w, t], raw["is_self"][w, t], raw["view"][w, t])
                if r is None:
                    continue
                got[kind].append((r[0], r[1], kind >= 0, keys[w] if w < len(keys) else f"{sh}#{w}", int(t)))
                if j >= n_far:  # the far extras do not count against --per-shard
                    taken += 1
                if taken >= args.per_shard:
                    break
    items = [x for k in sorted(got, reverse=True) for x in got[k]]
    if not items:
        raise SystemExit("no usable frames")
    spawns = np.stack([x[0] for x in items])
    meta = np.array([[x[1], args.round_ticks] for x in items], np.int32)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, spawns=spawns, meta=meta, enemy_visible=np.array([x[2] for x in items]),
                        source_key=np.array([x[3] for x in items]), source_frame=np.array([x[4] for x in items], np.int32))
    summary = {"scenarios": len(items), "enemy_visible": sum(len(got[k]) for k in got if k >= 0), "no_enemy": len(got[-1]),
               "per_kind": {str(k): len(v) for k, v in got.items()},
               "players_hist": np.bincount(meta[:, 0], minlength=MAX_P + 1).tolist(), "round_ticks": args.round_ticks,
               "shards_dir": str(root)}
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
