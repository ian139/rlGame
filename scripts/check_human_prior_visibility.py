"""Compare the simulator's line-of-sight rule with the dataset's per-frame visibility annotations.

For every sampled annotation frame (a POV player at a tick) and every enemy candidate in it,
the ten players' states at that tick go through `SimCore.observe_external` and three sim
flags are read for the pair: line of sight with no view cone, the same inside the POV's
60 degree cone, and the legal observation's flag (any teammate spots the enemy). They are
compared with the annotation's `line_of_sight` and `visible` (= line of sight and no smoke),
split by `smoke_possible`. The annotations come from awpy's older decimated mesh
(map_version 2000930) and its own target points, so they are a second opinion, not truth.

The script also scores the builder's smoke-sphere rule against `smoke_possible` for several
radii, which is how `human_prior.SMOKE_RADIUS` was chosen.

Usage: python scripts/check_human_prior_visibility.py --cache /path/to/.cache/cs2 --out data/human_prior/visibility_check.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np


def pair_table(ann: np.ndarray, sim: np.ndarray) -> dict[str, float]:
    """2x2 counts and agreement of two boolean arrays (annotation vs simulator)."""
    n = len(ann)
    return {
        "n": int(n),
        "both_yes": int((ann & sim).sum()),
        "both_no": int((~ann & ~sim).sum()),
        "annotation_yes_sim_no": int((ann & ~sim).sum()),
        "annotation_no_sim_yes": int((~ann & sim).sum()),
        "agreement": float((ann == sim).mean()) if n else float("nan"),
    }


def quantiles(x: np.ndarray) -> dict[str, float] | None:
    if len(x) == 0:
        return None
    return {f"p{q}": float(v) for q, v in zip((10, 25, 50, 75, 90), np.percentile(x, (10, 25, 50, 75, 90)))}


def match_pairs(cache: Path, match_id: str, conv, stride: int, radii: list[float]) -> dict[str, np.ndarray]:
    """One row per (sampled frame, enemy candidate) of a match with both players alive."""
    import cs2rl_sim_core as core
    import duckdb

    from cs2rl.sim import human_prior as hp
    from cs2rl.sim.env import PF
    from cs2rl.sim.traces import MatchTrace

    labels = cache / "labels" / "map=de_dust2" / f"match={match_id}"
    vis = cache / "annotations" / "map=de_dust2" / f"match={match_id}" / "visibility.parquet"
    df = duckdb.sql(
        f"""with f as (select round_idx, pov_idx, tick, unnest(players) p from '{vis}' where camera_known and frame_idx % {stride} = 0)
        select f.round_idx, c.player_id as pov_id, f.tick, p.player_id as cand_id, p.line_of_sight as los,
               p.smoke_possible as smoke, p.visible as visible
        from f join (select round_idx, pov_idx, player_id from '{cache / "metadata" / "clips.parquet"}' where match_id = '{match_id}') c
          on c.round_idx = f.round_idx and c.pov_idx = f.pov_idx
        where p.relation = 'enemy'"""
    ).df()
    mt = MatchTrace(labels)
    tracks = mt.tracks
    pids = sorted(tracks)
    frames = df[["round_idx", "tick"]].drop_duplicates().to_numpy()
    f_round, f_tick = frames[:, 0], frames[:, 1]
    nf = len(frames)
    # Per frame and player: the state row, then the ten slots (Ts then CTs by id, as the builder).
    feat = np.zeros((nf, len(pids), core.PLAYER_FEATS), dtype=np.float32)
    key = np.full((nf, len(pids)), 10**6, dtype=np.int64)
    for c, pid in enumerate(pids):
        tr = tracks[pid]
        i = tr.index_of(f_tick)
        ic = np.maximum(i, 0)
        ok = (i >= 0) & (tr.round_idx[ic] == f_round) & np.isin(tr.team[ic], (2, 3))
        alive = ok & tr.alive[ic] & np.isfinite(tr.pos[ic]).all(axis=1)
        key[:, c] = np.where(ok, tr.team[ic].astype(np.int64) * 1000 + pid, 10**6)
        f = feat[:, c]
        f[:, PF["active"]] = ok
        f[:, PF["team"]] = np.where(ok, tr.team[ic], 0)
        f[:, PF["alive"]] = alive
        f[:, PF["health"]] = np.where(alive, tr.health[ic], 0)
        f[:, PF["pos"] : PF["pos"] + 3] = np.where(alive[:, None], tr.pos[ic], 0)
        f[:, PF["pitch"]] = np.where(alive, tr.pitch[ic], 0)
        f[:, PF["yaw"]] = np.where(alive, tr.yaw[ic], 0)
        f[:, PF["duck"]] = np.where(alive, tr.duck_amount[ic], 0)
        f[:, PF["weapon"]] = hp.KNIFE_ID
    order = np.argsort(key, axis=1, kind="stable")[:, : hp.MAX_PLAYERS]
    slots = np.zeros((nf, hp.MAX_PLAYERS, core.PLAYER_FEATS), dtype=np.float32)
    slots[:, : order.shape[1]] = np.take_along_axis(feat, order[:, :, None], axis=1)
    slot_of = np.full((nf, max(pids) + 1), -1, dtype=np.int64)
    np.put_along_axis(slot_of, np.asarray(pids)[order], np.broadcast_to(np.arange(order.shape[1]), order.shape), axis=1)

    los = np.zeros((nf, hp.MAX_PLAYERS), dtype=np.int64)
    spotted = np.zeros((nf, hp.MAX_PLAYERS), dtype=np.int64)
    b = conv.num_envs
    for lo in range(0, nf, b):
        n = min(b, nf - lo)
        conv.players[:] = 0
        conv.players[:n] = slots[lo : lo + n]
        _, lm, sm = conv.observe(0, True)
        los[lo : lo + n], spotted[lo : lo + n] = lm[:n], sm[:n]

    frame_of = {(int(r), int(t)): i for i, (r, t) in enumerate(frames)}
    fi = np.array([frame_of[(int(r), int(t))] for r, t in zip(df["round_idx"], df["tick"])], dtype=np.int64)
    pov = slot_of[fi, np.minimum(df["pov_id"].to_numpy(), slot_of.shape[1] - 1)]
    cand = slot_of[fi, np.minimum(df["cand_id"].to_numpy(), slot_of.shape[1] - 1)]
    ok = (pov >= 0) & (cand >= 0)
    pv, cd = np.maximum(pov, 0), np.maximum(cand, 0)
    ok &= (slots[fi, pv, PF["alive"]] > 0) & (slots[fi, cd, PF["alive"]] > 0) & (slots[fi, pv, PF["team"]] != slots[fi, cd, PF["team"]])
    fi, pv, cd = fi[ok], pv[ok], cd[ok]
    team = slots[fi][:, :, PF["team"]]
    mates = ((team == team[np.arange(len(fi)), pv][:, None]) << np.arange(hp.MAX_PLAYERS)).sum(axis=1)

    eye = slots[fi, pv, PF["pos"] : PF["pos"] + 3].copy()
    eye[:, 2] += hp.EYE_STAND + (hp.EYE_DUCK - hp.EYE_STAND) * slots[fi, pv, PF["duck"]]
    feet = slots[fi, cd, PF["pos"] : PF["pos"] + 3]
    duck = slots[fi, cd, PF["duck"]]
    clear = np.zeros(len(fi), dtype=np.int64)
    blocked = np.zeros(len(fi), dtype=np.uint8)
    for stand, ducked in ((61.0, 44.0), (46.0, 34.0), (16.0, 16.0)):  # the core's head, chest and knee points
        pt = feet.copy()
        pt[:, 2] += stand + (ducked - stand) * duck
        conv.core.occluded(np.ascontiguousarray(eye), np.ascontiguousarray(pt), core.BLOCK_VISION, blocked)
        clear += blocked == 0
    chest = feet.copy()
    chest[:, 2] += hp.CHEST_STAND + (hp.CHEST_DUCK - hp.CHEST_STAND) * duck
    smokes = hp.load_smokes(labels)
    out = {
        "ann_los": df["los"].to_numpy()[ok],
        "ann_smoke": df["smoke"].to_numpy()[ok],
        "ann_visible": df["visible"].to_numpy()[ok],
        "sim_los": (los[fi, pv] >> cd) & 1 > 0,
        "sim_cone": (spotted[fi, cd] >> pv) & 1 > 0,
        "sim_team": (spotted[fi, cd] & mates) > 0,
        "centre_points_clear": clear,
        "distance": np.linalg.norm(chest - eye, axis=1),
        "pairs_dropped": np.array([int((~ok).sum())]),
    }
    for r in radii:
        out[f"smoke_r{int(r)}"] = hp.smoke_between(eye, chest, f_tick[fi], smokes, radius=r)
    return out


def summarise(p: dict[str, np.ndarray], radii: list[float]) -> dict:
    res: dict = {"pairs": int(len(p["ann_los"])), "pairs_dropped_dead_or_missing": int(p["pairs_dropped"].sum())}
    for name, sel in (("smoke_possible_false", ~p["ann_smoke"]), ("smoke_possible_true", p["ann_smoke"]), ("all", np.ones(len(p["ann_smoke"]), bool))):
        res[name] = {
            "line_of_sight__annotation_vs_sim_no_cone": pair_table(p["ann_los"][sel], p["sim_los"][sel]),
            "line_of_sight__annotation_vs_sim_60deg_cone": pair_table(p["ann_los"][sel], p["sim_cone"][sel]),
            "visible__annotation_vs_sim_60deg_cone": pair_table(p["ann_visible"][sel], p["sim_cone"][sel]),
            "visible__annotation_vs_sim_team_spotting": pair_table(p["ann_visible"][sel], p["sim_team"][sel]),
        }
    clean = ~p["ann_smoke"]
    sim_only = clean & ~p["ann_los"] & p["sim_los"]
    ann_only = clean & p["ann_los"] & ~p["sim_los"]
    agree_yes = clean & p["ann_los"] & p["sim_los"]
    cc = p["centre_points_clear"]
    res["no_smoke_disagreements"] = {
        "sim_yes_annotation_no": {
            "n": int(sim_only.sum()),
            "distance_units": quantiles(p["distance"][sim_only]),
            "edge_points_only (0 of 3 centre points clear)": int((sim_only & (cc == 0)).sum()),
            "partial (1-2 of 3 centre points clear)": int((sim_only & (cc > 0) & (cc < 3)).sum()),
            "full (3 of 3 centre points clear)": int((sim_only & (cc == 3)).sum()),
        },
        "annotation_yes_sim_no": {"n": int(ann_only.sum()), "distance_units": quantiles(p["distance"][ann_only])},
        "both_yes_for_reference": {
            "n": int(agree_yes.sum()),
            "distance_units": quantiles(p["distance"][agree_yes]),
            "edge_points_only (0 of 3 centre points clear)": int((agree_yes & (cc == 0)).sum()),
            "partial (1-2 of 3 centre points clear)": int((agree_yes & (cc > 0) & (cc < 3)).sum()),
            "full (3 of 3 centre points clear)": int((agree_yes & (cc == 3)).sum()),
        },
    }
    res["smoke_rule_vs_annotation_smoke_possible"] = {f"radius_{int(r)}": pair_table(p["ann_smoke"], p[f"smoke_r{int(r)}"]) for r in radii}
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True, help="dataset cache holding labels/, annotations/ and metadata/")
    ap.add_argument("--out", default="data/human_prior/visibility_check.json")
    ap.add_argument("--frame-stride", type=int, default=8, help="use every n-th annotated frame")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--radii", type=float, nargs="+", default=[120.0, 144.0, 160.0, 180.0, 200.0, 230.0])
    args = ap.parse_args()
    os.environ["RAYON_NUM_THREADS"] = str(args.threads)
    from cs2rl.sim import human_prior as hp

    cache = Path(args.cache)
    matches = sorted(p.name.removeprefix("match=") for p in (cache / "annotations" / "map=de_dust2").glob("match=*") if (p / "visibility.parquet").is_file())
    conv = hp.HumanObsConverter(4096)
    parts = []
    for m in matches:
        parts.append(match_pairs(cache, m, conv, args.frame_stride, args.radii))
        print(m, len(parts[-1]["ann_los"]), flush=True)
    pairs = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    res = {"matches": matches, "frame_stride": args.frame_stride, **summarise(pairs, args.radii)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
