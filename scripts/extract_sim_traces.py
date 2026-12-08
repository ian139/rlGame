#!/usr/bin/env python
"""Extract simulator validation/fitting traces from the offline human demo labels.

Writes under --out (default data/sim_traces/, gitignored):
  movement_train.npz, movement_heldout.npz   fixed-length movement segments (see MovementSegments)
  damage.npz                                 one row per player_hurt (see build_damage_table)
  fire.npz                                   one row per weapon_fire (see build_fire_table)
  los_pairs.npz                              positive line-of-sight pairs (see build_los_pairs)
  manifest.json                              counts, split, filters and drop counts, timing checks,
                                             warnings and the LOS label noise floor

Every table has `match_id` and `split` columns; the split is by match (cs2rl.sim.traces.match_split).
Fit and tune on split == "train" only. The timing checks (--verify) run on train matches.

  .venv/bin/python scripts/extract_sim_traces.py --labels <labels/map=de_dust2> --workers 8
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from cs2rl.data.schema import BUTTON_NAMES  # noqa: E402
from cs2rl.sim import traces  # noqa: E402

DEFAULT_LABELS = Path("/Users/ian/Projects/rlGame/.cache/cs2/labels/map=de_dust2")
DEFAULT_COLLISION = REPO_ROOT / "data" / "cs2_extract" / "de_dust2_collision_v2.npz"
BLOCKS_BULLETS = 2  # flag bit of a collision triangle that stops bullets. EXTRACT
MAX_WORKERS = 8


def process_match(job: tuple[str, int, int, int, bool]) -> dict:
    match_dir, window, stride, max_segments, verify = job
    match = traces.MatchTrace(match_dir)
    segments, seg_stats = traces.cut_movement_segments(match, window=window, stride=stride)
    strata_all = np.bincount(segments.stratum, minlength=len(traces.STRATA)).tolist()
    sampled = traces.sample_stratified(segments, max_segments, seed_key=match.match_id)
    seg_stats["windows_dropped_by_cap"] = len(segments) - len(sampled)
    damage, damage_stats = traces.build_damage_table(match)
    fire, fire_stats = traces.build_fire_table(match)
    los, los_stats = traces.build_los_pairs(damage)
    return {
        "match_id": match.match_id,
        "split": traces.match_split(match.match_id),
        "rows": match.num_rows,
        "segments": sampled,
        "strata_before_cap": strata_all,
        "damage": damage,
        "fire": fire,
        "los": los,
        "stats": {"movement": seg_stats, "damage": damage_stats, "fire": fire_stats, "los": los_stats},
        "alignment": traces.verify_alignment(match) if verify else None,
    }


def _weapon_counts(weapon_ids: np.ndarray) -> dict[str, int]:
    return {str(k): int(v) for k, v in sorted(Counter(weapon_ids.tolist()).items())}


def _sum_stats(parts: list[dict[str, int]]) -> dict[str, int]:
    total: Counter = Counter()
    for p in parts:
        total.update(p)
    return dict(total)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", type=Path, default=DEFAULT_LABELS, help="labels/map=<map> directory")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "sim_traces")
    ap.add_argument("--window", type=int, default=traces.SEGMENT_TICKS, help="segment length in ticks")
    ap.add_argument("--stride", type=int, default=traces.SEGMENT_STRIDE)
    ap.add_argument("--max-segments-per-match", type=int, default=400)
    ap.add_argument("--max-matches", type=int, default=0, help="0 = all")
    ap.add_argument("--workers", type=int, default=MAX_WORKERS)
    ap.add_argument("--verify", type=int, default=3, help="run the timing checks on the first N train matches")
    ap.add_argument("--collision", type=Path, default=DEFAULT_COLLISION, help="collision npz (triangles, flags) for the LOS noise floor")
    ap.add_argument("--los-check-pairs", type=int, default=1000, help="train LOS pairs tested per class against --collision; 0 = skip")
    args = ap.parse_args()

    t0 = time.time()
    match_dirs = traces.list_matches(args.labels)
    if args.max_matches:
        match_dirs = match_dirs[: args.max_matches]
    train_dirs = [d for d in match_dirs if traces.match_split(d.name.removeprefix("match=")) == "train"]
    verify_dirs = set(train_dirs[: args.verify])
    jobs = [(str(d), args.window, args.stride, args.max_segments_per_match, d in verify_dirs) for d in match_dirs]
    workers = max(1, min(args.workers, MAX_WORKERS, len(jobs)))
    if workers == 1:
        results = [process_match(j) for j in jobs]
    else:
        with Pool(workers) as pool:
            results = pool.map(process_match, jobs, chunksize=1)

    args.out.mkdir(parents=True, exist_ok=True)
    names = {
        "button_names": np.array(BUTTON_NAMES),
        "hitgroup_names": np.array(traces.HITGROUP_NAMES),
        "strata_names": np.array(traces.STRATA),
    }
    manifest: dict = {
        "dataset_path": str(args.labels),
        "matches": {s: [r["match_id"] for r in results if r["split"] == s] for s in ("train", "heldout")},
        "split_rule": f"sha1(match_id)[:8] % 100 < {traces.TRAIN_PERCENT} -> train",
        "tick_rate": traces.TICK_RATE,
        "window_ticks": args.window,
        "stride_ticks": args.stride,
        "max_segments_per_match": args.max_segments_per_match,
        "filters": {
            "movement": [
                "player alive on every tick",
                "buttons recorded on every tick",
                "tick at or after the round's round_freeze_end (rounds without one are dropped)",
                f"not planting or defusing: back from bomb_planted / bomb_defused to the player's begin event, "
                f"else {traces.PLANT_TICKS} / {traces.DEFUSE_TICKS} ticks; forward from begin events to the end event or that cap",
                f"per-tick step < {traces.TELEPORT_UNITS} units horizontally and < {traces.TELEPORT_Z_UNITS} vertically "
                "(stair steps and air-duck shifts are kept); the arrival tick of a teleport is dropped",
                "scope changes do not break a window (is_scoped and zoom_level are per tick)",
                "one round, consecutive ticks",
                "active weapon constant over the window (window dropped otherwise)",
                "flash state ignored; hurt windows kept and flagged (hurt_ticks, not_hurt)",
                f"not_hurt also requires no damage in the {traces.HURT_LOOKBACK_TICKS} ticks before the window",
                "capped per match, budget split evenly over strata jump/air/duck/walk/run/idle",
            ],
            "damage": ["player_hurt with an attacker other than the victim", "state rows exist for both at the tick"],
            "fire": ["weapon_fire whose player has a state row at tick and tick-1"],
            "los_pairs": [
                "event weapon and attacker active weapon are both guns (no knife, grenade, zeus, c4)",
                "penetrated count not > 0 (known only for killing hits; see penetrated_known)",
                "label: any segment from the eye at tick-1/tick to a body point at tick-1/tick is clear",
            ],
        },
        "warnings": [
            f"{r['match_id']}: has bomb_planted/bomb_defused but no {kind} events; only completed "
            f"{what} are masked, aborted ones can leave pinned ticks in movement segments"
            for r in results
            for key, kind, what in (
                ("plants_without_begin_event", "bomb_beginplant", "plants"),
                ("defuses_without_begin_event", "bomb_begindefuse", "defuses"),
            )
            if r["stats"]["movement"][key]
        ],
        "dropped": {k: _sum_stats([r["stats"][k] for r in results]) for k in ("movement", "damage", "fire", "los")},
        "per_match": {
            r["match_id"]: {
                "split": r["split"],
                "rows": r["rows"],
                "segments": len(r["segments"]),
                "strata_before_cap": dict(zip(traces.STRATA, r["strata_before_cap"])),
                "damage_rows": len(r["damage"]["tick"]),
                "fire_rows": len(r["fire"]["tick"]),
                "los_rows": len(r["los"]["tick"]),
            }
            for r in results
        },
        "alignment_checks": [r["alignment"] for r in results if r["alignment"] is not None],
        "counts": {},
    }

    for split in ("train", "heldout"):
        parts = [r["segments"] for r in results if r["split"] == split and len(r["segments"])]
        if not parts:
            manifest["counts"][f"movement_{split}"] = {"segments": 0}
            continue
        seg = traces.concat_segments(parts)
        np.savez_compressed(args.out / f"movement_{split}.npz", split=np.array(split), **seg.arrays(), **names)
        manifest["counts"][f"movement_{split}"] = {
            "segments": len(seg),
            "matches": len(parts),
            "not_hurt": int(seg.not_hurt.sum()),
            "per_stratum": dict(zip(traces.STRATA, np.bincount(seg.stratum, minlength=len(traces.STRATA)).tolist())),
            "per_weapon": _weapon_counts(seg.weapon_id),
        }

    for name, weapon_col in (("damage", "attacker_weapon_id"), ("fire", "weapon_id"), ("los", "attacker_weapon_id")):
        for r in results:
            r[name]["split"] = np.full(len(r[name]["tick"]), r["split"])
        table = traces.concat_tables([r[name] for r in results])
        file_name = "los_pairs" if name == "los" else name
        np.savez_compressed(args.out / f"{file_name}.npz", **table, **names, body_point_names=np.array(traces.BODY_POINT_NAMES))
        if name == "los":
            if args.los_check_pairs and args.collision.is_file():
                mesh = np.load(args.collision)
                bullet_tris = mesh["triangles"][(mesh["flags"] & BLOCKS_BULLETS) != 0]
                train = table["split"] == "train"
                manifest["los_blocked_by_collision_mesh"] = {
                    "collision": str(args.collision),
                    "triangles": int(len(bullet_tris)),
                    "split": "train",
                    "rates": traces.los_blocked_rates({k: v[train] for k, v in table.items()}, bullet_tris, args.los_check_pairs),
                }
            else:
                manifest["los_blocked_by_collision_mesh"] = f"not computed (--los-check-pairs {args.los_check_pairs}, {args.collision} present: {args.collision.is_file()})"
        manifest["counts"][file_name] = {
            "rows": len(table["tick"]),
            "per_split": {s: int((table["split"] == s).sum()) for s in ("train", "heldout")},
            f"per_{weapon_col}": _weapon_counts(table[weapon_col]),
        }

    manifest["wall_seconds"] = round(time.time() - t0, 1)
    manifest["workers"] = workers
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({"out": str(args.out), "wall_seconds": manifest["wall_seconds"], "counts": {k: v.get("rows", v.get("segments")) for k, v in manifest["counts"].items()}, "train_matches": len(manifest["matches"]["train"]), "heldout_matches": len(manifest["matches"]["heldout"])}))


if __name__ == "__main__":
    main()
