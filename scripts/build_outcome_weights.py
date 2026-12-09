"""Precompute exact per-frame outcome weights from CounterStrike-Dataset events.parquet.

Weight = `positive_weight` (default 40.0) on frames where the POV player deals gun damage
or scores a gun kill within `damage_horizon_sec` (default 1.5 s = 96 ticks @ 64 Hz)
AND does not die within `no_death_horizon_sec` (default 3.0 s = 192 ticks @ 64 Hz);
otherwise 1.0.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from cs2rl.data.hub import CounterStrikeHub

# Non-gun weapon IDs in CS2 (knife, grenades, C4, zeus/world).
NON_GUN_WEAPON_IDS: frozenset[int] = frozenset({0, 31, 42, 43, 44, 45, 46, 47, 48, 49, 59})


def build_outcome_weights(
    shards_dir: str | Path,
    out_parquet: str | Path,
    *,
    release: str = "1k",
    cache_dir: str | Path = ".cache/cs2",
    positive_weight: float = 40.0,
    damage_horizon_ticks: int = 96,
    no_death_horizon_ticks: int = 192,
) -> Path:
    root = Path(shards_dir).resolve()
    manifest = pd.read_parquet(root / "manifest.parquet")
    if manifest.empty:
        raise ValueError(f"Empty manifest at {root / 'manifest.parquet'}")

    token = os.environ.get("HF_TOKEN") or None
    hub = CounterStrikeHub(release=release, cache_dir=cache_dir, token=token)

    # Load per-match gun damage/kill ticks (by attacker_id) and death ticks (by victim player_id).
    match_ids = sorted(manifest["match_id"].astype(str).unique().tolist())
    dmg_ticks: dict[tuple[str, int, int], np.ndarray] = {}
    death_ticks: dict[tuple[str, int, int], np.ndarray] = {}

    for mid in match_ids:
        ep = hub.download_table(mid, "events")
        edf = pq.read_table(
            ep,
            columns=["tick", "round_idx", "event", "player_id", "attacker_id", "dmg_health", "weapon_id"],
        ).to_pandas()
        if edf.empty:
            continue

        # Gun damage or kill dealt by attacker (exclude self-damage and non-gun weapons)
        ev_hurt = edf[
            edf["event"].isin(["player_hurt", "player_death"])
            & edf["attacker_id"].notna()
            & (edf["attacker_id"] != edf["player_id"])
            & (~edf["weapon_id"].fillna(0).astype(int).isin(NON_GUN_WEAPON_IDS))
            & (edf["dmg_health"].fillna(1).astype(float) > 0)
        ]
        for (ridx, aid), grp in ev_hurt.groupby(["round_idx", "attacker_id"]):
            dmg_ticks[(mid, int(ridx), int(aid))] = np.sort(grp["tick"].to_numpy(dtype=np.int64))

        ev_death = edf[(edf["event"] == "player_death") & edf["player_id"].notna()]
        for (ridx, vid), grp in ev_death.groupby(["round_idx", "player_id"]):
            death_ticks[(mid, int(ridx), int(vid))] = np.sort(grp["tick"].to_numpy(dtype=np.int64))

    rows_mid: list[str] = []
    rows_ridx: list[int] = []
    rows_pid: list[int] = []
    rows_tick: list[int] = []
    rows_w: list[float] = []
    seen: set[tuple[str, int, int, int]] = set()
    n_pos = 0
    n_tot = 0

    for shard_name, grp in manifest.groupby("shard_dir", sort=False):
        npz_path = root / str(shard_name) / "labels.npz"
        with np.load(npz_path) as npz:
            ticks_arr = npz["ticks"]
            pids_arr = npz["player_ids"]
            vf_arr = npz["valid_frames"]

        for _, row in grp.iterrows():
            li = int(row["index_in_shard"])
            mid = str(row["match_id"])
            ridx = int(row["round_idx"])
            pid = int(pids_arr[li, 0]) if pids_arr.ndim >= 2 else int(pids_arr[li])
            tks = ticks_arr[li]
            vf = vf_arr[li, 0] if vf_arr.ndim >= 3 else vf_arr[li]
            d_arr = dmg_ticks.get((mid, ridx, pid))
            x_arr = death_ticks.get((mid, ridx, pid))

            for ti in range(len(tks)):
                tk = int(tks[ti])
                key = (mid, ridx, pid, tk)
                if key in seen:
                    continue
                seen.add(key)
                has_dmg = False
                if d_arr is not None and len(d_arr) > 0:
                    pos = int(np.searchsorted(d_arr, tk, side="left"))
                    if pos < len(d_arr) and d_arr[pos] <= tk + damage_horizon_ticks:
                        has_dmg = True
                dies_soon = False
                if has_dmg and x_arr is not None and len(x_arr) > 0:
                    pos = int(np.searchsorted(x_arr, tk, side="left"))
                    if pos < len(x_arr) and x_arr[pos] <= tk + no_death_horizon_ticks:
                        dies_soon = True
                w = float(positive_weight) if (has_dmg and not dies_soon) else 1.0
                if bool(vf[ti]):
                    n_tot += 1
                    if w > 1.0:
                        n_pos += 1
                rows_mid.append(mid)
                rows_ridx.append(ridx)
                rows_pid.append(pid)
                rows_tick.append(tk)
                rows_w.append(w)

    out_path = Path(out_parquet).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tbl = pa.table(
        {
            "match_id": pa.array(rows_mid, type=pa.string()),
            "round_idx": pa.array(rows_ridx, type=pa.int32()),
            "player_id": pa.array(rows_pid, type=pa.int16()),
            "tick": pa.array(rows_tick, type=pa.int64()),
            "weight": pa.array(rows_w, type=pa.float32()),
        }
    )
    pq.write_table(tbl, out_path)
    pct = 100.0 * n_pos / max(n_tot, 1)
    print(f"Wrote {len(rows_w)} rows to {out_path} ({n_pos}/{n_tot} valid frames = {pct:.2f}% at weight {positive_weight})")
    return out_path


def main() -> None:
    p = argparse.ArgumentParser(description="Precompute exact outcome weights for packed shards.")
    p.add_argument("--shards-dir", required=True)
    p.add_argument("--out-parquet", required=True)
    p.add_argument("--release", default="1k")
    p.add_argument("--cache-dir", default=".cache/cs2")
    p.add_argument("--positive-weight", type=float, default=40.0)
    p.add_argument("--damage-horizon-ticks", type=int, default=96)
    p.add_argument("--no-death-horizon-ticks", type=int, default=192)
    args = p.parse_args()
    build_outcome_weights(
        args.shards_dir,
        args.out_parquet,
        release=args.release,
        cache_dir=args.cache_dir,
        positive_weight=args.positive_weight,
        damage_horizon_ticks=args.damage_horizon_ticks,
        no_death_horizon_ticks=args.no_death_horizon_ticks,
    )


if __name__ == "__main__":
    main()
