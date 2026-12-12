#!/usr/bin/env python3
"""Merge packed-shard sets that live in subdirectories of one root into a single manifest.

  python scripts/merge_shard_sets.py ROOT            # ROOT/<set>/manifest.parquet -> ROOT/manifest.parquet

Each row's shard_dir becomes "<set>/<shard_dir>", which PackedShardDataset resolves under ROOT.
Fails on duplicate sample keys (render sets must use distinct seeds).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def merge(root: Path) -> pd.DataFrame:
    parts = []
    for m in sorted(root.glob("*/manifest.parquet")):
        df = pd.read_parquet(m)
        df["shard_dir"] = m.parent.name + "/" + df["shard_dir"].astype(str)
        parts.append(df)
    if not parts:
        raise SystemExit(f"no */manifest.parquet under {root}")
    man = pd.concat(parts, ignore_index=True)
    dup = man["sample_key"].duplicated()
    if dup.any():
        raise SystemExit(f"{int(dup.sum())} duplicate sample keys, e.g. {man.loc[dup, 'sample_key'].iloc[0]}")
    return man


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    root = Path(ap.parse_args().root)
    man = merge(root)
    man.to_parquet(root / "manifest.parquet", index=False)
    summary = {"sets": sorted(man["shard_dir"].str.split("/").str[0].unique().tolist()), "windows": len(man),
               "frames": int(man["num_steps"].sum()), "enemy_window_share": float((man["scenario"] == "enemy_los").mean())}
    (root / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
