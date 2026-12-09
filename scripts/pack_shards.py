"""CLI to pack mined or HF-queried CS2 windows into compact H.264 + NPZ Colab-ready shards."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from cs2rl.data import CounterStrikeHub, CounterStrikeReader
from cs2rl.data.pack import (
    DEFAULT_SCENARIO_WEIGHTS,
    SCENARIO_CATEGORY_ORDER,
    pack_windows_to_shards,
    scenario_to_category,
)
from cs2rl.data.query import ScenarioMiner

_KNOWN_EVENT_TYPES: frozenset[str] = frozenset(
    {"player_hurt", "player_death", "bomb_planted", "bomb_defused", "bomb_exploded"}
)


def _atomic_write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return path


def _atomic_copy(src: Path, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp.{os.getpid()}")
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return dst


def parse_list_arg(values: Sequence[str] | None) -> list[str] | None:
    """Split space- and/or comma-separated CLI tokens while preserving order and deduplicating."""
    if not values:
        return None
    out: list[str] = []
    seen: set[str] = set()
    for raw in values:
        for part in str(raw).split(","):
            tok = part.strip()
            if tok and tok not in seen:
                seen.add(tok)
                out.append(tok)
    return out or None


def _parse_scenario_spec(scenario: str) -> tuple[tuple[str, ...], bool, bool]:
    """Resolve `--scenario` string into `(event_types, include_los, include_nav)`."""
    tokens = parse_list_arg([scenario]) or ["balanced"]
    if len(tokens) == 1:
        tok = tokens[0].lower()
        if tok in {"balanced", "all"}:
            return ("player_hurt", "player_death", "bomb_planted", "bomb_defused"), True, True
        if tok in {"combat", "combat_los"}:
            return ("player_hurt", "player_death"), True, False
        if tok in {"objective", "obj"}:
            return ("bomb_planted", "bomb_defused"), False, False
        if tok in {"navigation", "nav"}:
            return (), False, True

    events: list[str] = []
    include_los = False
    include_nav = False
    for raw in tokens:
        tok = raw.lower()
        if tok in _KNOWN_EVENT_TYPES:
            if tok not in events:
                events.append(tok)
        elif tok in {"enemy_los", "los"}:
            include_los = True
        elif tok in {"navigation", "nav"}:
            include_nav = True
        elif tok in {"combat", "combat_los"}:
            for ev in ("player_hurt", "player_death"):
                if ev not in events:
                    events.append(ev)
            include_los = True
        elif tok in {"objective", "obj"}:
            for ev in ("bomb_planted", "bomb_defused"):
                if ev not in events:
                    events.append(ev)
        else:
            raise ValueError(f"Unsupported --scenario token: {raw!r}")
    return tuple(events), include_los, include_nav


def _stratify_round_robin(
    df: pd.DataFrame,
    limit: int,
    *,
    group_cols: tuple[str, ...],
    seed: int = 0,
) -> pd.DataFrame:
    if limit <= 0 or df.empty:
        return df.iloc[:0].reset_index(drop=True)
    if len(df) <= limit:
        return df.reset_index(drop=True)

    sort_cols = [c for c in ("match_id", "round_idx", "start_tick", "sample_key", "start_frame") if c in df.columns]
    ordered = df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True) if sort_cols else df.reset_index(drop=True)
    active_groups = [c for c in group_cols if c in ordered.columns]
    if active_groups:
        buckets = [grp.index.tolist() for _, grp in ordered.groupby(active_groups, sort=True)]
    else:
        buckets = [ordered.index.tolist()]

    if len(buckets) > 1:
        rng = np.random.default_rng(seed)
        buckets = [buckets[int(i)] for i in rng.permutation(len(buckets))]

    selected: list[int] = []
    offset = 0
    while len(selected) < limit:
        progressed = False
        for bucket in buckets:
            if offset < len(bucket):
                selected.append(bucket[offset])
                progressed = True
                if len(selected) >= limit:
                    break
        if not progressed:
            break
        offset += 1

    return ordered.iloc[selected].reset_index(drop=True)


def select_balanced_windows(
    df: pd.DataFrame,
    max_windows: int,
    *,
    weights: tuple[float, float, float] = DEFAULT_SCENARIO_WEIGHTS,
    seed: int = 0,
) -> pd.DataFrame:
    """Cap `df` to `max_windows` using 40/15/45 category quotas and round-robin round coverage."""
    limit = int(max_windows)
    if limit <= 0 or df.empty:
        return df.iloc[:0].reset_index(drop=True)
    if len(df) <= limit:
        return df.reset_index(drop=True)

    if "scenario" in df.columns:
        cats = pd.Series([scenario_to_category(v) for v in df["scenario"].tolist()], index=df.index)
    else:
        cats = pd.Series(["navigation"] * len(df), index=df.index)

    cat_dfs = {cat: df[cats == cat].copy() for cat in SCENARIO_CATEGORY_ORDER}
    avail = {cat: len(cat_dfs[cat]) for cat in SCENARIO_CATEGORY_ORDER}
    req_weights = dict(zip(SCENARIO_CATEGORY_ORDER, weights))

    remaining = min(limit, len(df))
    quotas = {cat: 0 for cat in SCENARIO_CATEGORY_ORDER}
    active = [cat for cat in SCENARIO_CATEGORY_ORDER if avail[cat] > 0]

    while remaining > 0 and active:
        w_sum = sum(req_weights[cat] for cat in active)
        eff = (
            {cat: req_weights[cat] / w_sum for cat in active}
            if w_sum > 0.0
            else {cat: 1.0 / len(active) for cat in active}
        )
        raw = {cat: remaining * eff[cat] for cat in active}
        step_q = {cat: math.floor(raw[cat]) for cat in active}
        rem = remaining - sum(step_q.values())
        if rem > 0:
            order = sorted(
                active,
                key=lambda c: (raw[c] - step_q[c], -SCENARIO_CATEGORY_ORDER.index(c)),
                reverse=True,
            )
            for c in order[:rem]:
                step_q[c] += 1

        capped_any = False
        for c in list(active):
            room = avail[c] - quotas[c]
            if step_q[c] >= room:
                quotas[c] += room
                remaining -= room
                active.remove(c)
                capped_any = True
            else:
                quotas[c] += step_q[c]
                remaining -= step_q[c]
        if not capped_any:
            break

    chosen_parts = [
        _stratify_round_robin(
            cat_dfs[cat],
            quotas[cat],
            group_cols=("match_id", "round_idx"),
            seed=seed + idx,
        )
        for idx, cat in enumerate(SCENARIO_CATEGORY_ORDER)
        if quotas[cat] > 0
    ]
    if not chosen_parts:
        return df.iloc[:0].reset_index(drop=True)
    return pd.concat(chosen_parts, ignore_index=True)


def mine_windows_for_pack(
    hub: CounterStrikeHub,
    *,
    split: str = "train",
    maps: Sequence[str] | None = None,
    match_ids: Sequence[str] | None = None,
    max_matches: int | None = None,
    scenario: str = "balanced",
    window_frames: int = 32,
    nav_stride: int = 128,
    los_stride: int | None = None,
) -> pd.DataFrame:
    """Mine windows directly via `ScenarioMiner` without requiring an intermediate `--windows` Parquet."""
    selected_matches: list[str] = []
    seen_matches: set[str] = set()
    if maps:
        for m in maps:
            for mid in hub.split_match_ids(split=split, map_name=m):
                if mid not in seen_matches:
                    seen_matches.add(mid)
                    selected_matches.append(mid)
    else:
        for mid in hub.split_match_ids(split=split):
            if mid not in seen_matches:
                seen_matches.add(mid)
                selected_matches.append(mid)

    if match_ids is not None:
        wanted = set(match_ids)
        selected_matches = [mid for mid in selected_matches if mid in wanted]
    if max_matches is not None:
        selected_matches = selected_matches[: max(0, int(max_matches))]

    if not selected_matches:
        raise RuntimeError(
            f"No matches found for release={hub.release!r}, split={split!r}, maps={list(maps) if maps else None}"
        )

    miner = ScenarioMiner(hub)
    event_types, include_los, include_nav = _parse_scenario_spec(scenario)
    eff_los_stride = int(los_stride) if los_stride is not None else int(window_frames)

    frames: list[pd.DataFrame] = []
    if event_types:
        for mid in selected_matches:
            if getattr(hub, "use_range_fetch", False):
                hub.download_table(mid, "events")
            ev_df = miner.mine_match_events(
                mid,
                window_frames=window_frames,
                pre_frames=window_frames // 2,
                event_types=event_types,
                prefer_local=True,
            )
            if not ev_df.empty:
                frames.append(ev_df)

    if include_los:
        for mid in selected_matches:
            if getattr(hub, "use_range_fetch", False):
                hub.download_table(mid, "visibility")
            los_df = miner.mine_enemy_los_windows(
                mid,
                window_frames=window_frames,
                stride_frames=eff_los_stride,
                prefer_local=True,
            )
            if not los_df.empty:
                frames.append(los_df)

    if include_nav:
        nav_df = miner.mine_navigation_windows(
            selected_matches,
            window_frames=window_frames,
            stride_frames=nav_stride,
        )
        if not nav_df.empty:
            frames.append(nav_df)

    if not frames:
        raise RuntimeError(
            f"Mined 0 windows for release={hub.release!r}, split={split!r}, scenario={scenario!r}"
        )
    return pd.concat(frames, ignore_index=True)


def _filter_windows_df(
    df: pd.DataFrame,
    *,
    split: str | None,
    maps: Sequence[str] | None,
    match_ids: Sequence[str] | None,
    max_matches: int | None,
    scenario: str | None,
) -> pd.DataFrame:
    out = df
    if split is not None and "split" in out.columns:
        out = out[out["split"] == split]
    if maps is not None:
        map_col = "map_name" if "map_name" in out.columns else ("map" if "map" in out.columns else None)
        if map_col is not None:
            out = out[out[map_col].isin(set(maps))]
    if match_ids is not None and "match_id" in out.columns:
        out = out[out["match_id"].isin(set(match_ids))]
    if max_matches is not None and "match_id" in out.columns:
        keep_ids = list(dict.fromkeys(out["match_id"].astype(str).tolist()))[: max(0, int(max_matches))]
        out = out[out["match_id"].astype(str).isin(set(keep_ids))]
    if scenario is not None and scenario.lower() not in {"balanced", "all"} and "scenario" in out.columns:
        event_types, include_los, include_nav = _parse_scenario_spec(scenario)
        allowed_scenarios = set(event_types)
        if include_los:
            allowed_scenarios.add("enemy_los")
        if include_nav:
            allowed_scenarios.add("navigation")

        allowed_categories: set[str] = set()
        for raw in parse_list_arg([scenario]) or []:
            tok = raw.lower()
            if tok in {"combat", "combat_los"}:
                allowed_categories.add("combat_los")
                allowed_scenarios.update({"combat", "combat_los", "los"})
            elif tok in {"objective", "obj"}:
                allowed_categories.add("objective")
                allowed_scenarios.update({"objective", "obj"})
            elif tok in {"navigation", "nav"}:
                allowed_categories.add("navigation")
                allowed_scenarios.update({"navigation", "nav"})
            elif tok == "los":
                allowed_scenarios.add("los")

        def _matches_scenario(val: object) -> bool:
            if val is None:
                return False
            try:
                if pd.isna(val):
                    return False
            except (TypeError, ValueError):
                pass
            norm = str(val).strip().lower()
            if norm in allowed_scenarios:
                return True
            if allowed_categories and scenario_to_category(norm) in allowed_categories:
                return True
            return False

        mask = pd.Series(
            [_matches_scenario(v) for v in out["scenario"].tolist()],
            index=out.index,
            dtype=bool,
        )
        out = out[mask]
    return out.reset_index(drop=True)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Pack CounterStrike windows into compact H.264 + NPZ shards.")
    parser.add_argument(
        "--windows",
        default=None,
        help="Optional Parquet file produced by scripts/mine_scenarios.py (if omitted, mines directly via HF).",
    )
    parser.add_argument("--out-dir", required=True, help="Output directory for compact video/label shards")
    parser.add_argument("--mirror-dir", default=None, help="Optional atomic mirror directory (e.g. Google Drive)")
    parser.add_argument("--release", default="1k", choices=("recon", "1k", "10k", "25k"))
    parser.add_argument("--split", default=None, choices=("train", "val", "test"))
    parser.add_argument("--maps", nargs="+", default=None, help="Space- or comma-separated map names")
    parser.add_argument("--match-ids", nargs="+", default=None, help="Space- or comma-separated match IDs")
    parser.add_argument("--max-matches", type=int, default=None)
    parser.add_argument(
        "--scenario",
        default=None,
        help="Scenario filter or mining mode (default 'balanced' when --windows is omitted).",
    )
    parser.add_argument("--window-frames", type=int, default=32, help="Window length in 32 FPS source frames")
    parser.add_argument("--nav-stride", type=int, default=128, help="Navigation stride in 32 FPS source frames")
    parser.add_argument("--los-stride", type=int, default=None, help="Enemy LOS stride in 32 FPS source frames")
    parser.add_argument("--width", type=int, default=448, help="448x252 (DINOv2 patch14) or 512x288 (patch16/ResNet)")
    parser.add_argument("--height", type=int, default=252)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--crf", type=int, default=24)
    parser.add_argument("--preset", default="fast", help="libx264 encoding preset (default: fast)")
    parser.add_argument(
        "--fetch-mode",
        default="auto",
        choices=("auto", "range", "shard"),
        help="Clip fetch strategy: 'auto' uses HTTP range via members.parquet for 10k/25k and whole shards for 1k/recon",
    )
    parser.add_argument("--multi-pov", action="store_true")
    parser.add_argument("--max-views", type=int, default=10)
    parser.add_argument("--max-windows", type=int, default=None)
    parser.add_argument(
        "--samples-per-shard",
        "--shard-size",
        dest="samples_per_shard",
        type=int,
        default=128,
        help="Number of windows per compact shard",
    )
    parser.add_argument(
        "--include-vitals",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pack label-only auxiliary vitals and active_weapon_class from .states.npy (default: True)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cache-dir", default=".cache/cs2")
    parser.add_argument(
        "--modalities",
        nargs="+",
        default=["rgb", "actions", "enemy_mask", "cameras", "visibility"],
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    parsed_maps = parse_list_arg(args.maps)
    parsed_match_ids = parse_list_arg(args.match_ids)
    hf_token = os.environ.get("HF_TOKEN") or None

    hub = CounterStrikeHub(
        release=args.release,
        cache_dir=args.cache_dir,
        token=hf_token,
        fetch_mode=args.fetch_mode,
    )

    if args.windows is not None:
        df = pd.read_parquet(args.windows)
        df = _filter_windows_df(
            df,
            split=args.split,
            maps=parsed_maps,
            match_ids=parsed_match_ids,
            max_matches=args.max_matches,
            scenario=args.scenario,
        )
        eff_scenario = args.scenario if args.scenario is not None else "all"
    else:
        eff_split = args.split if args.split is not None else "train"
        eff_scenario = args.scenario if args.scenario is not None else "balanced"
        df = mine_windows_for_pack(
            hub,
            split=eff_split,
            maps=parsed_maps,
            match_ids=parsed_match_ids,
            max_matches=args.max_matches,
            scenario=eff_scenario,
            window_frames=args.window_frames,
            nav_stride=args.nav_stride,
            los_stride=args.los_stride,
        )

    if args.max_windows is not None and len(df) > args.max_windows:
        if eff_scenario.lower() == "balanced":
            df = select_balanced_windows(
                df,
                args.max_windows,
                weights=DEFAULT_SCENARIO_WEIGHTS,
                seed=args.seed,
            )
        else:
            df = _stratify_round_robin(
                df,
                args.max_windows,
                group_cols=("match_id", "round_idx", "scenario"),
                seed=args.seed,
            )

    # Sort after capping so sequential `.tar` reading keeps hub cache hot without biasing window selection.
    sort_cols = [c for c in ("match_id", "round_idx", "sample_key", "start_frame") if c in df.columns]
    if sort_cols and not df.empty:
        df = df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    reader = CounterStrikeReader(hub, width=args.width, height=args.height, target_fps=args.fps)
    default_split = args.split if args.split is not None else ("train" if args.windows is None else "unknown")
    manifest_path = pack_windows_to_shards(
        reader,
        df,
        args.out_dir,
        modalities=tuple(args.modalities),
        multi_pov=args.multi_pov,
        max_views=args.max_views,
        samples_per_shard=args.samples_per_shard,
        crf=args.crf,
        preset=args.preset,
        include_vitals=args.include_vitals,
        default_split=default_split,
        mirror_dir=args.mirror_dir,
    )

    out_dir = Path(args.out_dir).resolve()
    manifest_df = pd.read_parquet(manifest_path)
    summary = {
        "release": args.release,
        "split": args.split if args.split is not None else ("train" if args.windows is None else "mixed"),
        "maps": parsed_maps
        if parsed_maps is not None
        else (
            sorted(manifest_df["map_name"].dropna().astype(str).unique().tolist())
            if not manifest_df.empty and "map_name" in manifest_df.columns
            else []
        ),
        "scenario": eff_scenario,
        "num_windows": int(len(manifest_df)),
        "num_shards": int(manifest_df["shard_dir"].nunique()) if not manifest_df.empty else 0,
        "height": int(args.height),
        "width": int(args.width),
        "fps": int(args.fps),
        "include_vitals": bool(args.include_vitals),
        "multi_pov": bool(args.multi_pov),
        "hf_token_set": bool(hf_token),
        "scenario_counts": (
            {str(k): int(v) for k, v in manifest_df["scenario"].value_counts().items()}
            if not manifest_df.empty and "scenario" in manifest_df.columns
            else {}
        ),
        "category_counts": (
            {
                cat: int(sum(1 for s in manifest_df["scenario"].tolist() if scenario_to_category(s) == cat))
                for cat in SCENARIO_CATEGORY_ORDER
            }
            if not manifest_df.empty and "scenario" in manifest_df.columns
            else {cat: 0 for cat in SCENARIO_CATEGORY_ORDER}
        ),
    }
    summary_path = _atomic_write_text(out_dir / "manifest.json", json.dumps(summary, indent=2) + "\n")
    if args.mirror_dir is not None:
        mirror_root = Path(args.mirror_dir).resolve()
        if mirror_root != out_dir:
            _atomic_copy(summary_path, mirror_root / "manifest.json")

    print(
        f"Packed {len(manifest_df)} windows ({summary['num_shards']} shards, "
        f"include_vitals={args.include_vitals}, hf_token_set={bool(hf_token)}) -> {manifest_path}"
    )


if __name__ == "__main__":
    main()
