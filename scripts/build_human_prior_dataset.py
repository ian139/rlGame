"""Build the human-prior dataset: dataset matches -> simulator observation + action labels.

Writes, under `--out` (default data/human_prior):
  shards/match=<id>.npz        samples of one match (format: cs2rl.sim.human_prior docstring)
  manifest.json                counts per split and per mask, the timing test, the movement-key
                               alignment, the weapon coverage and the wall time
  human_turn_size_16hz.json    human per-step turn sizes, train matches, clean samples

Usage: python scripts/build_human_prior_dataset.py --labels /path/to/labels/map=de_dust2 --workers 8
"""

from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

_MESH = None


def _init(collision: str | None) -> None:
    global _MESH
    from cs2rl.sim.assets import load_collision_mesh

    _MESH = load_collision_mesh(collision)


def _build(job: tuple[str, str]) -> dict:
    from cs2rl.sim import human_prior as hp
    from cs2rl.sim.traces import match_split

    match_dir, out_dir = job
    t0 = time.time()
    samples, stats = hp.build_match_samples(match_dir, mesh=_MESH)
    weapon_ticks = samples.pop("weapon_ticks")
    match_id = Path(match_dir).name.removeprefix("match=")
    split = match_split(match_id)
    path = Path(out_dir) / "shards" / f"match={match_id}.npz"
    np.savez(path, match_id=np.array(match_id), split=np.array(split), **samples)
    return dict(match_id=match_id, split=split, path=str(path), stats=stats, weapon_ticks=weapon_ticks,
                seconds=time.time() - t0, bytes=path.stat().st_size)  # fmt: skip


def write_turn_reference(out: Path, shards: list[dict]) -> Path:
    from cs2rl.sim import human_prior as hp

    cols: dict[str, list[np.ndarray]] = {k: [] for k in ("d_pitch", "d_yaw", "pitch", "los")}
    for sh in shards:
        if sh["split"] != "train":
            continue
        with np.load(sh["path"]) as z:
            clean = z["mask"] == 0
            cols["d_pitch"].append(z["d_pitch"][clean])
            cols["d_yaw"].append(z["d_yaw"][clean])
            cols["pitch"].append(z["obs"][clean, 13].astype(np.float32) * 90.0)
            cols["los"].append(z["enemy_los"][clean])
    c = {k: np.concatenate(v) for k, v in cols.items()}
    ref = {
        "description": "Human per-16 Hz-step view change (degrees over 4 ticks at 64 Hz), train matches, samples with mask == 0. "
        "'enemy_in_line_of_sight' uses the simulator's line of sight from the ego to any living enemy with no view cone.",
        "step_hz": 16,
        "train_matches": sorted(sh["match_id"] for sh in shards if sh["split"] == "train"),
        "enemy_in_line_of_sight": hp.turn_size_reference(c["d_pitch"][c["los"]], c["d_yaw"][c["los"]], c["pitch"][c["los"]]),
        "no_enemy_in_line_of_sight": hp.turn_size_reference(c["d_pitch"][~c["los"]], c["d_yaw"][~c["los"]], c["pitch"][~c["los"]]),
    }
    path = out / "human_turn_size_16hz.json"
    path.write_text(json.dumps(ref, indent=1))
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", required=True, help="labels/map=<map> directory holding match=<id> directories")
    ap.add_argument("--out", default="data/human_prior")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-matches", type=int, default=0, help="0 = all")
    ap.add_argument("--collision", default=None)
    args = ap.parse_args()

    os.environ["RAYON_NUM_THREADS"] = "1"  # one core per worker process
    from cs2rl.sim import human_prior as hp
    from cs2rl.sim.traces import list_matches

    out = Path(args.out)
    (out / "shards").mkdir(parents=True, exist_ok=True)
    matches = list_matches(args.labels)
    if args.max_matches:
        matches = matches[: args.max_matches]
    t0 = time.time()
    with get_context("spawn").Pool(min(args.workers, len(matches)), initializer=_init, initargs=(args.collision,)) as pool:
        shards = []
        for res in pool.imap_unordered(_build, [(str(m), str(out)) for m in matches]):
            shards.append(res)
            print(f"{len(shards)}/{len(matches)} {res['match_id']} {res['split']} samples={res['stats']['samples']} {res['seconds']:.0f}s", flush=True)
    shards.sort(key=lambda s: s["match_id"])
    wall = time.time() - t0

    weapon_ticks: dict[int, int] = {}
    for sh in shards:
        for w, n in sh.pop("weapon_ticks").items():
            weapon_ticks[int(w)] = weapon_ticks.get(int(w), 0) + int(n)
    known = hp.HumanObsConverter(1, collision_path=args.collision).weapon_ids
    mapped = {w: int(hp.sim_weapon_id(np.array([w]))[0]) for w in weapon_ticks}
    exact = sum(n for w, n in weapon_ticks.items() if mapped[w] in known)
    total = hp.merge_stats([sh["stats"] for sh in shards])
    manifest = {
        "labels": str(args.labels),
        "matches": len(shards),
        "wall_seconds": wall,
        "workers": args.workers,
        "bytes": sum(sh["bytes"] for sh in shards),
        "obs_dim": hp.OBS_DIM,
        "mask_bits": hp.MASK_BITS,
        "total": total,
        "splits": {
            split: {"matches": sum(sh["split"] == split for sh in shards), **hp.merge_stats([sh["stats"] for sh in shards if sh["split"] == split])}
            for split in ("train", "heldout")
        },
        "timing_test": {
            "steps": total["timing_steps"],
            "max_abs_err_yaw_deg": total["timing_max_abs_err_yaw"],
            "max_abs_err_pitch_deg": total["timing_max_abs_err_pitch"],
            "mean_abs_err_yaw_deg_window_one_tick_early": total["timing_sum_abs_err_yaw_shifted"] / max(total["timing_steps"], 1),
        },
        "movement_key_alignment_r2": hp.alignment_r2(total),
        "weapons": {
            "alive_ticks_by_item_id": dict(sorted(weapon_ticks.items(), key=lambda kv: -kv[1])),
            "share_of_alive_ticks_with_exact_max_speed": exact / max(sum(weapon_ticks.values()), 1),
            "item_ids_falling_back_to_first_rifle": sorted(w for w in weapon_ticks if mapped[w] not in known),
            "knife_and_empty_hand_ids_mapped_to_knife": sorted(w for w in weapon_ticks if mapped[w] != w),
        },
        "shards": shards,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    ref = write_turn_reference(out, shards)
    print(json.dumps({k: manifest[k] for k in ("matches", "wall_seconds", "bytes", "timing_test", "movement_key_alignment_r2")}, indent=1))
    print("turn reference:", ref.resolve())


if __name__ == "__main__":
    main()
