"""Remote and local DuckDB scenario mining over CounterStrike-Dataset Parquet tables."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd
from huggingface_hub import HfFileSystem

from cs2rl.data.hub import CounterStrikeHub


class ScenarioMiner:
    """Mine combat, objective, and navigation training windows without downloading video shards."""

    def __init__(self, hub: CounterStrikeHub):
        self.hub = hub

    def _connect(self) -> duckdb.DuckDBPyConnection:
        con = duckdb.connect()
        con.register_filesystem(HfFileSystem(token=self.hub.token, block_size=128 * 1024))
        return con

    def _table_path(self, match_id: str, table: str, prefer_local: bool = True) -> str:
        rel = self.hub.label_relpath(match_id, table)
        local = self.hub.cache_dir / rel
        if prefer_local and local.exists():
            return str(local)
        return self.hub.hf_uri(rel)

    def mine_match_events(
        self,
        match_id: str,
        *,
        window_frames: int = 32,
        pre_frames: int = 16,
        event_types: tuple[str, ...] = ("player_hurt", "player_death", "bomb_planted", "bomb_defused"),
        role: str = "attacker",
        prefer_local: bool = True,
    ) -> pd.DataFrame:
        """Query `events.parquet` for a match and return 32 FPS clip windows centered on target events.

        Args:
            match_id: Match ID in `hub.release`.
            window_frames: Number of 32 FPS frames in each returned window.
            pre_frames: Number of 32 FPS frames before the event tick.
            event_types: Event names to match from `events.parquet`.
            role: `'attacker'` (joins `attacker_id` for hurt/death, `player_id` for bomb events)
                or `'player'` (always joins `player_id`).
        """
        clips = self.hub.clips
        match_povs = clips[clips["match_id"] == match_id][
            [
                "sample_key",
                "match_id",
                "map",
                "split",
                "round_idx",
                "pov_idx",
                "player_id",
                "team_side",
                "frame0_tick",
                "frame_tick_stride",
                "num_frames",
            ]
        ].copy()
        if match_povs.empty:
            return pd.DataFrame()

        events_path = self._table_path(match_id, "events", prefer_local=prefer_local)
        actor_expr = (
            "CASE WHEN e.event IN ('player_hurt', 'player_death') THEN e.attacker_id ELSE e.player_id END"
            if role == "attacker"
            else "e.player_id"
        )
        placeholders = ", ".join(["?"] * len(event_types))

        sql = f"""
            WITH target_events AS (
                SELECT
                    e.tick,
                    e.round_idx,
                    e.event,
                    {actor_expr} AS actor_id,
                    e.dmg_health,
                    e.headshot,
                    e.weapon_id
                FROM read_parquet(?) e
                WHERE e.event IN ({placeholders})
                  AND ({actor_expr}) IS NOT NULL
            ),
            aligned AS (
                SELECT
                    p.sample_key,
                    p.match_id,
                    p.map,
                    p.split,
                    p.round_idx,
                    p.pov_idx,
                    p.player_id,
                    p.team_side,
                    e.event AS scenario,
                    e.tick AS event_tick,
                    e.dmg_health,
                    e.headshot,
                    e.weapon_id,
                    p.frame0_tick,
                    p.frame_tick_stride,
                    p.num_frames,
                    CAST((e.tick - p.frame0_tick) // p.frame_tick_stride AS BIGINT) AS event_frame
                FROM target_events e
                JOIN match_povs p
                  ON p.round_idx = e.round_idx AND p.player_id = e.actor_id
                WHERE e.tick >= p.frame0_tick
            ),
            windows AS (
                SELECT
                    *,
                    GREATEST(0, LEAST(num_frames - ?, event_frame - ?)) AS start_frame
                FROM aligned
                WHERE num_frames >= ?
                  AND event_frame >= 0
                  AND event_frame < num_frames
            )
            SELECT
                sample_key,
                match_id,
                map,
                split,
                round_idx,
                pov_idx,
                player_id,
                team_side,
                scenario,
                event_tick,
                event_frame,
                start_frame,
                ? AS num_frames,
                frame0_tick + start_frame * frame_tick_stride AS start_tick,
                dmg_health,
                headshot,
                weapon_id
            FROM windows
            ORDER BY event_tick, sample_key
        """

        params = [events_path, *event_types, window_frames, pre_frames, window_frames, window_frames]
        with self._connect() as con:
            con.register("match_povs", match_povs)
            df = con.execute(sql, params).df()
        return df

    def mine_enemy_los_windows(
        self,
        match_id: str,
        *,
        window_frames: int = 32,
        stride_frames: int = 16,
        require_no_smoke: bool = True,
        prefer_local: bool = True,
    ) -> pd.DataFrame:
        """Query `visibility.parquet` for frames where at least one enemy has direct line of sight."""
        clips = self.hub.clips
        match_povs = clips[clips["match_id"] == match_id][
            [
                "sample_key",
                "match_id",
                "map",
                "split",
                "round_idx",
                "pov_idx",
                "player_id",
                "team_side",
                "frame0_tick",
                "frame_tick_stride",
                "num_frames",
            ]
        ].copy()
        if match_povs.empty:
            return pd.DataFrame()

        vis_path = self._table_path(match_id, "visibility", prefer_local=prefer_local)
        smoke_clause = "AND NOT pl.smoke_possible" if require_no_smoke else ""
        sql = f"""
            WITH los_frames AS (
                SELECT
                    v.round_idx,
                    v.pov_idx,
                    v.frame_idx,
                    v.tick,
                    COUNT(*) AS visible_enemies
                FROM read_parquet(?) v,
                     UNNEST(v.players) AS t(pl)
                WHERE pl.relation = 'enemy'
                  AND pl.line_of_sight = true
                  {smoke_clause}
                GROUP BY v.round_idx, v.pov_idx, v.frame_idx, v.tick
            ),
            bucketed AS (
                SELECT
                    p.sample_key,
                    p.match_id,
                    p.map,
                    p.split,
                    p.round_idx,
                    p.pov_idx,
                    p.player_id,
                    p.team_side,
                    'enemy_los' AS scenario,
                    CAST(l.frame_idx // ? AS BIGINT) AS bucket,
                    MIN(l.frame_idx) AS event_frame,
                    MIN(l.tick) AS event_tick,
                    MAX(l.visible_enemies) AS max_visible_enemies,
                    p.frame0_tick,
                    p.frame_tick_stride,
                    p.num_frames
                FROM los_frames l
                JOIN match_povs p
                  ON p.round_idx = l.round_idx AND p.pov_idx = l.pov_idx
                WHERE p.num_frames >= ?
                GROUP BY
                    p.sample_key, p.match_id, p.map, p.split, p.round_idx,
                    p.pov_idx, p.player_id, p.team_side, bucket,
                    p.frame0_tick, p.frame_tick_stride, p.num_frames
            )
            SELECT
                sample_key,
                match_id,
                map,
                split,
                round_idx,
                pov_idx,
                player_id,
                team_side,
                scenario,
                event_tick,
                event_frame,
                GREATEST(0, LEAST(num_frames - ?, event_frame - (? // 2))) AS start_frame,
                ? AS num_frames,
                frame0_tick + GREATEST(0, LEAST(num_frames - ?, event_frame - (? // 2))) * frame_tick_stride AS start_tick,
                max_visible_enemies
            FROM bucketed
            ORDER BY event_tick, sample_key
        """
        params = [
            vis_path,
            stride_frames,
            window_frames,
            window_frames,
            window_frames,
            window_frames,
            window_frames,
            window_frames,
        ]
        with self._connect() as con:
            con.register("match_povs", match_povs)
            df = con.execute(sql, params).df()
        return df

    def mine_navigation_windows(
        self,
        match_ids: list[str],
        *,
        window_frames: int = 32,
        stride_frames: int = 64,
    ) -> pd.DataFrame:
        """Build uniformly strided navigation windows purely from `metadata/clips.parquet`."""
        clips = self.hub.clips
        sub = clips[clips["match_id"].isin(match_ids)]
        rows = []
        for row in sub.itertuples(index=False):
            if row.num_frames < window_frames:
                continue
            for start in range(0, int(row.num_frames) - window_frames + 1, stride_frames):
                rows.append(
                    {
                        "sample_key": row.sample_key,
                        "match_id": row.match_id,
                        "map": row.map,
                        "split": row.split,
                        "round_idx": int(row.round_idx),
                        "pov_idx": int(row.pov_idx),
                        "player_id": int(row.player_id),
                        "team_side": str(row.team_side),
                        "scenario": "navigation",
                        "event_tick": int(row.frame0_tick + start * row.frame_tick_stride),
                        "event_frame": start,
                        "start_frame": start,
                        "num_frames": window_frames,
                        "start_tick": int(row.frame0_tick + start * row.frame_tick_stride),
                    }
                )
        return pd.DataFrame(rows)

    def save_index(self, df: pd.DataFrame, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out, index=False)
        return out
