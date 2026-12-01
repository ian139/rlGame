"""CLI to pack mined windows into compact H.264 + NPZ Colab-ready shards."""

from __future__ import annotations

import argparse

import pandas as pd

from cs2rl.data import CounterStrikeHub, CounterStrikeReader
from cs2rl.data.pack import pack_windows_to_shards


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack CounterStrike windows into compact H.264 + NPZ shards.")
    parser.add_argument("--windows", required=True, help="Parquet file produced by scripts/mine_scenarios.py")
    parser.add_argument("--out-dir", required=True, help="Output directory for compact video/label shards")
    parser.add_argument("--release", default="1k", choices=("recon", "1k"))
    parser.add_argument("--width", type=int, default=448, help="448x252 (DINOv2 patch14) or 512x288 (patch16/ResNet)")
    parser.add_argument("--height", type=int, default=252)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--crf", type=int, default=24)
    parser.add_argument("--multi-pov", action="store_true")
    parser.add_argument("--max-views", type=int, default=10)
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument("--samples-per-shard", type=int, default=128)
    parser.add_argument("--cache-dir", default=".cache/cs2")
    parser.add_argument(
        "--modalities",
        nargs="+",
        default=["rgb", "actions", "enemy_mask", "cameras", "visibility"],
    )
    args = parser.parse_args()

    df = pd.read_parquet(args.windows)
    sort_cols = [c for c in ("match_id", "round_idx", "sample_key", "start_frame") if c in df.columns]
    if sort_cols:
        df = df.sort_values(sort_cols).reset_index(drop=True)
    if args.max_windows is not None:
        df = df.iloc[: args.max_windows].reset_index(drop=True)

    hub = CounterStrikeHub(release=args.release, cache_dir=args.cache_dir)
    reader = CounterStrikeReader(hub, width=args.width, height=args.height, target_fps=args.fps)
    manifest = pack_windows_to_shards(
        reader,
        df,
        args.out_dir,
        modalities=tuple(args.modalities),
        multi_pov=args.multi_pov,
        max_views=args.max_views,
        samples_per_shard=args.samples_per_shard,
        crf=args.crf,
    )
    print(f"Packed {len(df)} windows -> {manifest}")


if __name__ == "__main__":
    main()
