"""CLI to mine balanced combat, objective, enemy-LOS, and navigation windows from HF Parquet."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from cs2rl.data import CounterStrikeHub, ScenarioMiner


def main() -> None:
    parser = argparse.ArgumentParser(description="Mine scenario windows from CounterStrike-Dataset.")
    parser.add_argument("--release", default="1k", choices=("recon", "1k"))
    parser.add_argument("--split", default="train", choices=("train", "val", "test"))
    parser.add_argument("--map", dest="map_name", default=None, help="Optional map filter, e.g. de_dust2")
    parser.add_argument("--max-matches", type=int, default=None, help="Limit number of matches processed")
    parser.add_argument("--window-frames", type=int, default=32, help="Window length in 32 FPS source frames")
    parser.add_argument("--nav-stride", type=int, default=128, help="Stride in 32 FPS frames for navigation windows")
    parser.add_argument("--cache-dir", default=".cache/cs2")
    parser.add_argument("--out", required=True, help="Output Parquet path for mined window index")
    args = parser.parse_args()

    hub = CounterStrikeHub(release=args.release, cache_dir=args.cache_dir)
    match_ids = hub.split_match_ids(split=args.split, map_name=args.map_name)
    if args.max_matches is not None:
        match_ids = match_ids[: args.max_matches]

    miner = ScenarioMiner(hub)
    frames: list[pd.DataFrame] = []

    for mid in tqdm(match_ids, desc=f"Mining {args.release}/{args.split}"):
        ev = miner.mine_match_events(mid, window_frames=args.window_frames, pre_frames=args.window_frames // 2)
        if not ev.empty:
            frames.append(ev)
        los = miner.mine_enemy_los_windows(mid, window_frames=args.window_frames, stride_frames=args.window_frames)
        if not los.empty:
            frames.append(los)

    nav = miner.mine_navigation_windows(match_ids, window_frames=args.window_frames, stride_frames=args.nav_stride)
    if not nav.empty:
        frames.append(nav)

    if not frames:
        raise RuntimeError("No windows mined for the selected filters.")

    combined = pd.concat(frames, ignore_index=True)
    out_path = miner.save_index(combined, Path(args.out))
    counts = combined["scenario"].value_counts().to_dict()
    print(f"Saved {len(combined)} windows across {len(match_ids)} matches to {out_path}")
    print(f"Scenario breakdown: {counts}")


if __name__ == "__main__":
    main()
