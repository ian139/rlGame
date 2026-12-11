#!/usr/bin/env python3
"""Stage A of the perception labels: per-player geometry for every packed window step.

For each shard in a packed shards dir (or one `part_*`), reads the windows' sample keys and step
ticks from `manifest.parquet` / `labels.npz`, joins the match's `states` (all players) and POV
`cameras`, and writes `perception_raw.npz` next to `labels.npz`, aligned as
`(window, step, slot)` with slot = player_id 0..9 (the same slots as the packed visibility labels):

  cam_ok (n,T)            camera row found for the step's tick
  view, proj (n,T,4,4)    POV camera, row-major, column vectors
  eye (n,T,3)             camera position
  feet (n,T,10,3), duck (n,T,10), alive (n,T,10), team (n,T,10), present (n,T,10), is_self (n,T,10)
  pt_yaw, pt_pitch, pt_dist (n,T,10,3), pt_in_frustum (n,T,10,3)   per body point (head, chest, knees)

Stage B (`scripts/perception_aim_points.py`, run in the sim-extension env) adds the aim point
chosen by the sim's own `visible_points` rule.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from cs2rl.data import CounterStrikeHub
from cs2rl.data.perception_labels import body_points, camera_position, project_offsets

N_SLOTS = 10
STATE_COLS = ["tick", "player_id", "pos_x", "pos_y", "pos_z", "duck_amount", "player_alive", "team_num"]


class MatchTables:
    """Dense per-tick state lookup and per-sample POV cameras for one match."""

    def __init__(self, hub: CounterStrikeHub, match_id: str):
        st = pd.read_parquet(hub.download_table(match_id, "states"), columns=STATE_COLS)
        st = st[st.player_id.notna() & st.tick.notna()]
        st = st[st.player_id < N_SLOTS]
        # Missing values: a player without a position is not present; missing flags read as false.
        has_pos = st[["pos_x", "pos_y", "pos_z"]].notna().all(axis=1).to_numpy()
        st = st.assign(
            duck_amount=st.duck_amount.astype("float32").fillna(0.0),
            player_alive=st.player_alive.astype("boolean").fillna(False),
            team_num=st.team_num.astype("Float32").fillna(0),
        )
        self.ticks = np.unique(st.tick.to_numpy())
        ti = np.searchsorted(self.ticks, st.tick.to_numpy(np.int64))
        pid = st.player_id.to_numpy().astype(np.int64)
        n = len(self.ticks)
        self.present = np.zeros((n, N_SLOTS), bool)
        self.feet = np.zeros((n, N_SLOTS, 3), np.float32)
        self.duck = np.zeros((n, N_SLOTS), np.float32)
        self.alive = np.zeros((n, N_SLOTS), bool)
        self.team = np.zeros((n, N_SLOTS), np.uint8)
        self.present[ti, pid] = has_pos
        self.feet[ti, pid] = st[["pos_x", "pos_y", "pos_z"]].to_numpy(np.float32, na_value=0.0)
        self.duck[ti, pid] = st.duck_amount.to_numpy(np.float32)
        self.alive[ti, pid] = st.player_alive.to_numpy(dtype=bool) & has_pos
        self.team[ti, pid] = st.team_num.to_numpy(dtype=np.float32).astype(np.uint8)

        cam = pd.read_parquet(
            hub.download_table(match_id, "cameras"),
            columns=["sample_key", "tick", "camera_kind", "view_matrix", "projection"],
        )
        cam = cam[cam.camera_kind == "pov"]
        self.cams: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for key, g in cam.groupby("sample_key"):
            g = g.sort_values("tick").drop_duplicates("tick")
            v = np.stack(g.view_matrix.to_numpy()).astype(np.float64).reshape(-1, 4, 4)
            p = np.stack(g.projection.to_numpy()).astype(np.float64).reshape(-1, 4, 4)
            self.cams[str(key)] = (g.tick.to_numpy(), v, p)

    def state_index(self, ticks: np.ndarray, max_gap: int = 2) -> tuple[np.ndarray, np.ndarray]:
        i = np.clip(np.searchsorted(self.ticks, ticks), 0, len(self.ticks) - 1)
        j = np.clip(i - 1, 0, len(self.ticks) - 1)
        best = np.where(np.abs(self.ticks[j] - ticks) < np.abs(self.ticks[i] - ticks), j, i)
        return best, np.abs(self.ticks[best] - ticks) <= max_gap

    def camera(self, sample_key: str, ticks: np.ndarray, max_gap: int = 1):
        if sample_key not in self.cams:
            return None
        ct, v, p = self.cams[sample_key]
        i = np.clip(np.searchsorted(ct, ticks), 0, len(ct) - 1)
        j = np.clip(i - 1, 0, len(ct) - 1)
        best = np.where(np.abs(ct[j] - ticks) < np.abs(ct[i] - ticks), j, i)
        return v[best], p[best], np.abs(ct[best] - ticks) <= max_gap


def build_shard(sdir: Path, rows: pd.DataFrame, tables: dict[str, MatchTables]) -> dict[str, float]:
    with np.load(sdir / "labels.npz") as z:
        ticks_all = z["ticks"]  # (n, T)
        player_ids = z["player_ids"][:, 0].astype(np.int64)
    n, t_len = ticks_all.shape
    out = {
        "cam_ok": np.zeros((n, t_len), bool),
        "view": np.zeros((n, t_len, 4, 4), np.float32),
        "proj": np.zeros((n, t_len, 4, 4), np.float32),
        "eye": np.zeros((n, t_len, 3), np.float32),
        "feet": np.zeros((n, t_len, N_SLOTS, 3), np.float32),
        "duck": np.zeros((n, t_len, N_SLOTS), np.float16),
        "alive": np.zeros((n, t_len, N_SLOTS), bool),
        "team": np.zeros((n, t_len, N_SLOTS), np.uint8),
        "present": np.zeros((n, t_len, N_SLOTS), bool),
        "is_self": np.zeros((n, t_len, N_SLOTS), bool),
        "pt_yaw": np.full((n, t_len, N_SLOTS, 3), np.nan, np.float32),
        "pt_pitch": np.full((n, t_len, N_SLOTS, 3), np.nan, np.float32),
        "pt_dist": np.full((n, t_len, N_SLOTS, 3), np.nan, np.float32),
        "pt_in_frustum": np.zeros((n, t_len, N_SLOTS, 3), bool),
    }
    for _, r in rows.iterrows():
        w = int(r.index_in_shard)
        mt = tables[str(r.match_id)]
        ticks = ticks_all[w].astype(np.int64)
        cam = mt.camera(str(r.sample_key), ticks)
        if cam is None:
            continue
        view, proj, cam_ok = cam
        si, st_ok = mt.state_index(ticks)
        ok = cam_ok & st_ok & (ticks > 0)
        out["cam_ok"][w] = ok
        out["view"][w] = view
        out["proj"][w] = proj
        out["eye"][w] = camera_position(view)
        out["feet"][w] = mt.feet[si]
        out["duck"][w] = mt.duck[si]
        out["alive"][w] = mt.alive[si] & ok[:, None]
        out["team"][w] = mt.team[si]
        out["present"][w] = mt.present[si] & ok[:, None]
        out["is_self"][w, :, player_ids[w]] = True
        pts = body_points(mt.feet[si].astype(np.float64), mt.duck[si].astype(np.float64))  # (T, 10, 3, 3)
        flat = pts.reshape(t_len, N_SLOTS * 3, 3)
        o = project_offsets(view, proj, flat)
        for k in ("yaw", "pitch"):
            out[f"pt_{k}"][w] = o[f"{k}_deg"].reshape(t_len, N_SLOTS, 3)
        out["pt_dist"][w] = o["dist"].reshape(t_len, N_SLOTS, 3)
        out["pt_in_frustum"][w] = o["in_frustum"].reshape(t_len, N_SLOTS, 3) & ok[:, None, None]
    tmp = sdir / "perception_raw.tmp.npz"
    np.savez_compressed(tmp, **out)
    tmp.replace(sdir / "perception_raw.npz")
    return {"windows": float(n), "steps_ok": float(out["cam_ok"].sum()), "steps": float(n * t_len)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--shards-dir", required=True, help="packed shards dir or one part_* dir (has manifest.parquet)")
    ap.add_argument("--release", required=True, choices=("1k", "10k"))
    ap.add_argument("--cache-dir", required=True)
    args = ap.parse_args()

    root = Path(args.shards_dir)
    man = pd.read_parquet(root / "manifest.parquet")
    hub = CounterStrikeHub(release=args.release, cache_dir=args.cache_dir)
    t0 = time.time()
    totals = {"windows": 0.0, "steps_ok": 0.0, "steps": 0.0}
    # A shard can hold windows of several matches: build each shard once, with every match it needs.
    tables: dict[str, MatchTables] = {}
    for shard, srows in man.groupby("shard_dir", sort=True):
        for mid in srows.match_id.astype(str).unique():
            if mid not in tables:
                if len(tables) >= 3:
                    tables.pop(next(iter(tables)))
                tables[mid] = MatchTables(hub, mid)
                print(f"[perception_raw] loaded match {mid}, {time.time() - t0:.0f}s", flush=True)
        stats = build_shard(root / str(shard), srows, tables)
        for k, v in stats.items():
            totals[k] += v
    cov = totals["steps_ok"] / max(1.0, totals["steps"])
    print(json.dumps({"shards_dir": str(root), **totals, "camera_and_state_coverage": cov}), flush=True)
    if cov < 0.9:
        raise SystemExit(f"only {cov:.1%} of steps have both a camera and states; check tick alignment")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
