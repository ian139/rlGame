"""Offline human-demo traces for validating and fitting the fast simulator.

Input is the CounterStrike-Dataset label triple per match,
`labels/map=<map>/match=<id>/{states,actions,events}.parquet`, sampled at 64 Hz with one row per
(tick, player_id).

Conventions (all checked against the data, see `scripts/extract_sim_traces.py --verify`):
- Positions are Source units at the player's feet, z up. Yaw is degrees counter-clockwise from +X,
  positive pitch looks down.
- `pos_z` does not change when ducking ON THE GROUND. In the air the feet origin moves when
  `duck_amount` changes (the hull shrinks towards its centre), so a crouch-jump shows single-tick
  |dz| of 10..18 u with a matching `vel_z` spike. Stair steps (up to the 18 u step height) are also
  taken in one tick. Both are real movement the simulator has to reproduce and are kept in segments.
- `vel[t] == (pos[t] - pos[t-1]) * 64`: velocity is a finite difference, in units per second.
- `delta_yaw[t] == yaw[t] - yaw[t-1]` (wrapped), so row t holds the inputs that produced state t.
- A `player_hurt` or `weapon_fire` at tick t is already applied in the state row of tick t, so the
  state BEFORE the event is the row at tick t-1.
- `player_hurt.weapon_id` is the event's coarse weapon class: M4A1-S (60) is reported as 16 and
  USP-S (61) as 32. `attacker_weapon_id` (the attacker's active weapon in the state) is exact for
  bullets but is whatever the thrower switched to for grenades.
- `headshot` and `penetrated` are null on `player_hurt`; they exist on `player_death`, so they are
  known only for the killing hit and stored as -1 otherwise.
- `player_hurt.dmg_health` is NOT always the health the victim loses: on non-lethal single-hit
  ticks `health[t-1] - health[t] - dmg_health` is 0 in about 71% of hits and +1 in about 29%
  (cause unknown, it looks like a fractional damage truncated in the event). `dmg_armor` matches
  the armor state exactly. The health the env observes is the state, so fit damage to
  `victim_health_before - victim_health_after` on rows with `same_tick_hits == 1`.
- `bomb_beginplant` / `bomb_begindefuse` are missing from most matches (34 of 40 on de_dust2);
  `bomb_planted` / `bomb_defused` are always present and carry the planter / defuser.
- Fit constants on the train split only (`match_split`, or the `split` column of the tables), so a
  held-out score stays independent.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, fields
from functools import cached_property
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from cs2rl.data.schema import BUTTON_INDEX, BUTTON_NAMES, DEMO_TICK_RATE

TICK_RATE: int = DEMO_TICK_RATE
SEGMENT_TICKS: int = 128
SEGMENT_STRIDE: int = 64
# A per-tick step is a teleport (respawn, round reset) when it moves this far horizontally or
# vertically, in units. Measured on mid-round alive ticks of 8 train matches (7.3M steps): the
# largest real horizontal step is under 7 u (running is ~4 u/tick) and the largest real vertical
# step is 18.1 u (step height 18 u, air-duck origin shift), then nothing until 48 u. GUESS
TELEPORT_UNITS: float = 10.0  # horizontal
TELEPORT_Z_UNITS: float = 32.0  # vertical
# A segment is `not_hurt` when the player took no damage inside it nor in this many ticks before
# it. Tagging slows the victim for roughly half a second; one second is a safe margin. GUESS
HURT_LOOKBACK_TICKS: int = 64
# Planting pins the player for 3.2 s and a defuse for up to 10 s (no kit). SDK
# Measured: planters stand still for 199..200 ticks before bomb_planted, defusers for exactly 320
# (kit) or 640 ticks before bomb_defused.
PLANT_TICKS: int = 210
DEFUSE_TICKS: int = 640
# Eye height above the feet: 64 u standing, 46 u fully ducked. SDK
EYE_STAND: float = 64.0
EYE_DUCK: float = 46.0
# Body points used as line-of-sight targets: height above the feet of the hitbox capsule centres,
# standing and fully ducked, units. The horizontal offsets of the pose (head up to 9 u forward when
# ducked) are not applied. EXTRACT (data/cs2_extract/hitboxes.json, stand / crouch poses)
BODY_POINT_NAMES: tuple[str, ...] = ("head", "chest", "stomach", "legs")
BODY_STAND: tuple[float, ...] = (64.7, 52.3, 38.5, 13.7)
BODY_DUCK: tuple[float, ...] = (47.7, 39.2, 27.5, 11.7)
CHEST_STAND: float = BODY_STAND[1]
CHEST_DUCK: float = BODY_DUCK[1]
VIEW_DELTA_TICKS: int = 8
TRAIN_PERCENT: int = 70

# Source engine hitgroup numbering; the code stored in the tables is the index here.
HITGROUP_NAMES: tuple[str, ...] = (
    "generic",
    "head",
    "chest",
    "stomach",
    "left_arm",
    "right_arm",
    "left_leg",
    "right_leg",
    "neck",
    "unused",
    "gear",
)
HITGROUP_CODE: dict[str, int] = {name: i for i, name in enumerate(HITGROUP_NAMES)}
# Body point (index into BODY_POINT_NAMES) aimed at for each hitgroup code; arms, generic and gear
# use the chest point, the neck uses the head point.
HITGROUP_BODY_POINT: tuple[int, ...] = (1, 0, 1, 2, 1, 1, 3, 3, 0, 1, 1)

# Item definition indices that are not bullet weapons.
GRENADE_IDS: frozenset[int] = frozenset({43, 44, 45, 46, 47, 48})
NON_WEAPON_IDS: frozenset[int] = frozenset({0, 31, 49})  # none, zeus, c4


def is_knife(weapon_id: np.ndarray | int) -> np.ndarray:
    """Knives are item ids 42 and 59 plus every skinned knife (500 and up)."""
    w = np.asarray(weapon_id)
    return (w == 42) | (w == 59) | (w >= 500)


def is_bullet_weapon(weapon_id: np.ndarray | int) -> np.ndarray:
    """True for guns: not a knife, grenade, zeus, c4, empty hands or a null id (-1, e.g. fire damage)."""
    w = np.asarray(weapon_id)
    return (w > 0) & ~is_knife(w) & ~np.isin(w, sorted(GRENADE_IDS | NON_WEAPON_IDS))


# Segment strata used for the capped sample, in priority order: a segment gets the first that fits.
STRATA: tuple[str, ...] = ("jump", "air", "duck", "walk", "run", "idle")

_STATE_COLUMNS = (
    "tick", "player_id", "round_idx", "pitch", "yaw", "pos_x", "pos_y", "pos_z",
    "vel_x", "vel_y", "vel_z", "grounded", "duck_amount", "active_weapon_id", "is_reloading",
    "ammo_clip", "player_alive", "health", "armor_value", "has_helmet", "flash_duration",
    "is_scoped", "zoom_level", "team_num",
)  # fmt: skip
_ACTION_COLUMNS = ("tick", "player_id", "delta_pitch", "delta_yaw", *BUTTON_NAMES)
_EVENT_COLUMNS = (
    "tick", "round_idx", "event", "player_id", "attacker_id", "weapon_id", "headshot",
    "penetrated", "dmg_health", "dmg_armor", "hitgroup", "distance_units",
)  # fmt: skip


@dataclass
class PlayerTrack:
    """One player's rows of one match, sorted by tick. N rows, 64 Hz."""

    match_id: str
    player_id: int
    tick: np.ndarray  # [N] int64
    round_idx: np.ndarray  # [N] int32
    pos: np.ndarray  # [N,3] float32, units, feet position
    vel: np.ndarray  # [N,3] float32, units/s, (pos[t]-pos[t-1])*64
    yaw: np.ndarray  # [N] float32 degrees
    pitch: np.ndarray  # [N] float32 degrees, positive looks down
    delta_yaw: np.ndarray  # [N] float32 degrees, yaw[t]-yaw[t-1]
    delta_pitch: np.ndarray  # [N] float32 degrees
    buttons: np.ndarray  # [N,12] bool, BUTTON_NAMES order; False where not recorded
    buttons_valid: np.ndarray  # [N] bool, False where the demo has no input for the row
    grounded: np.ndarray  # [N] bool
    duck_amount: np.ndarray  # [N] float32, 0 standing .. 1 fully ducked
    weapon_id: np.ndarray  # [N] uint16 active item definition index, 0 = none
    alive: np.ndarray  # [N] bool
    health: np.ndarray  # [N] int16
    armor: np.ndarray  # [N] int16
    has_helmet: np.ndarray  # [N] bool
    team: np.ndarray  # [N] uint8, 2 = T, 3 = CT
    ammo_clip: np.ndarray  # [N] int16, -1 where null
    is_reloading: np.ndarray  # [N] bool
    flash_duration: np.ndarray  # [N] float32 seconds
    is_scoped: np.ndarray  # [N] bool, scoped in (AWP/SSG/autos move slower while scoped)
    zoom_level: np.ndarray  # [N] uint8, 0 unscoped, 1 or 2 scope stage

    def index_of(self, ticks: np.ndarray) -> np.ndarray:
        """Row index of each tick, or -1 when this player has no row at that tick."""
        ticks = np.asarray(ticks, dtype=np.int64)
        idx = np.searchsorted(self.tick, ticks)
        idx_c = np.minimum(idx, len(self.tick) - 1)
        return np.where(self.tick[idx_c] == ticks, idx_c, -1)


def _np(column, dtype, null) -> np.ndarray:
    """Arrow column -> numpy of `dtype`, nulls replaced by `null`."""
    if pa.types.is_integer(column.type):
        column = column.cast(pa.int64())  # unsigned columns cannot hold a -1 fill
    return column.fill_null(null).to_numpy(zero_copy_only=False).astype(dtype, copy=False)


class MatchTrace:
    """Lazy handle on one match directory.

    Construction only reads parquet footers. It raises ValueError when the states or actions file
    has no rows or the two disagree in length, and FileNotFoundError when a file is missing.
    `tracks` and `events` are read on first access and cached; `tracks` costs about 100 MB for a
    1.4M-row match, so drop the handle when done.
    """

    def __init__(self, match_dir: str | Path):
        self.match_dir = Path(match_dir)
        self.match_id = self.match_dir.name.removeprefix("match=")
        rows = {}
        for name in ("states", "actions", "events"):
            path = self.match_dir / f"{name}.parquet"
            if not path.is_file():
                raise FileNotFoundError(path)
            rows[name] = pq.ParquetFile(path).metadata.num_rows
        if rows["states"] == 0 or rows["actions"] == 0:
            raise ValueError(f"{self.match_dir}: no rows (states={rows['states']}, actions={rows['actions']})")
        if rows["states"] != rows["actions"]:
            raise ValueError(f"{self.match_dir}: states has {rows['states']} rows, actions {rows['actions']}")
        self.num_rows: int = rows["states"]
        self.num_events: int = rows["events"]

    @cached_property
    def tracks(self) -> dict[int, PlayerTrack]:
        """Per-player arrays keyed by player_id, built from the needed columns only."""
        s = pq.read_table(self.match_dir / "states.parquet", columns=list(_STATE_COLUMNS))
        a = pq.read_table(self.match_dir / "actions.parquet", columns=list(_ACTION_COLUMNS))
        tick = _np(s["tick"], np.int64, -1)
        pid = _np(s["player_id"], np.int64, -1)
        if not (np.array_equal(tick, _np(a["tick"], np.int64, -1)) and np.array_equal(pid, _np(a["player_id"], np.int64, -1))):
            raise ValueError(f"{self.match_dir}: states and actions rows are not key-aligned")
        order = np.lexsort((tick, pid))
        pid_sorted = pid[order]
        if np.any((np.diff(pid_sorted) == 0) & (np.diff(tick[order]) == 0)):
            raise ValueError(f"{self.match_dir}: duplicate (tick, player_id) rows")

        def col(table, name, dtype, null=0):
            return _np(table[name], dtype, null)[order]

        cols = dict(
            tick=tick[order],
            round_idx=col(s, "round_idx", np.int32, -1),
            pos=np.stack([col(s, f"pos_{k}", np.float32, np.nan) for k in "xyz"], axis=1),
            vel=np.stack([col(s, f"vel_{k}", np.float32, np.nan) for k in "xyz"], axis=1),
            yaw=col(s, "yaw", np.float32, np.nan),
            pitch=col(s, "pitch", np.float32, np.nan),
            delta_yaw=col(a, "delta_yaw", np.float32, np.nan),
            delta_pitch=col(a, "delta_pitch", np.float32, np.nan),
            buttons=np.stack([col(a, b, bool, False) for b in BUTTON_NAMES], axis=1),
            buttons_valid=a["forward"].is_valid().to_numpy(zero_copy_only=False)[order],
            grounded=col(s, "grounded", bool, False),
            duck_amount=col(s, "duck_amount", np.float32, 0.0),
            weapon_id=col(s, "active_weapon_id", np.uint16, 0),
            alive=col(s, "player_alive", bool, False),
            health=col(s, "health", np.int16, 0),
            armor=col(s, "armor_value", np.int16, 0),
            has_helmet=col(s, "has_helmet", bool, False),
            team=col(s, "team_num", np.uint8, 0),
            ammo_clip=col(s, "ammo_clip", np.int16, -1),
            is_reloading=col(s, "is_reloading", bool, False),
            flash_duration=col(s, "flash_duration", np.float32, 0.0),
            is_scoped=col(s, "is_scoped", bool, False),
            zoom_level=col(s, "zoom_level", np.uint8, 0),
        )
        del s, a
        bounds = np.flatnonzero(np.diff(pid_sorted)) + 1
        starts = np.concatenate([[0], bounds])
        ends = np.concatenate([bounds, [len(pid_sorted)]])
        return {
            int(pid_sorted[lo]): PlayerTrack(
                match_id=self.match_id,
                player_id=int(pid_sorted[lo]),
                **{k: v[lo:hi] for k, v in cols.items()},
            )
            for lo, hi in zip(starts, ends)
        }

    @cached_property
    def events(self) -> dict[str, np.ndarray]:
        """All events as numpy columns, in file order. Null ints are -1, null floats NaN."""
        e = pq.read_table(self.match_dir / "events.parquet", columns=list(_EVENT_COLUMNS))
        out = {
            "event": np.array(e["event"].fill_null("").to_pylist(), dtype=object),
            "hitgroup": np.array(e["hitgroup"].fill_null("").to_pylist(), dtype=object),
            "distance_units": _np(e["distance_units"], np.float64, np.nan),
            "headshot": _np(e["headshot"].cast("int8"), np.int8, -1),
        }
        for name in ("tick", "round_idx", "player_id", "attacker_id", "weapon_id", "penetrated", "dmg_health", "dmg_armor"):
            out[name] = _np(e[name].cast("int64"), np.int64, -1)
        return out

    def events_of(self, kind: str) -> dict[str, np.ndarray]:
        """The rows of one event kind, e.g. `player_hurt`, as numpy columns."""
        keep = self.events["event"] == kind
        return {k: v[keep] for k, v in self.events.items()}


def list_matches(labels_dir: str | Path) -> list[Path]:
    """Sorted `match=<id>` directories under a `labels/map=<map>` directory. Raises if there are none."""
    dirs = sorted(p for p in Path(labels_dir).glob("match=*") if p.is_dir())
    if not dirs:
        raise FileNotFoundError(f"no match=* directories under {labels_dir}")
    return dirs


def match_split(match_id: str) -> str:
    """'train' or 'heldout', decided by a hash of the match id alone (about 70/30)."""
    bucket = int(hashlib.sha1(match_id.encode()).hexdigest()[:8], 16) % 100
    return "train" if bucket < TRAIN_PERCENT else "heldout"


# --------------------------------------------------------------------------------------------
# Movement segments
# --------------------------------------------------------------------------------------------


@dataclass
class MovementSegments:
    """S fixed-length windows of T ticks, each one alive player inside one round."""

    tick: np.ndarray  # [S,T] int64
    pos: np.ndarray  # [S,T,3] float32 units
    vel: np.ndarray  # [S,T,3] float32 units/s
    yaw: np.ndarray  # [S,T] float32 degrees
    pitch: np.ndarray  # [S,T] float32 degrees
    buttons: np.ndarray  # [S,T,12] bool, BUTTON_NAMES order; row t produced state t
    grounded: np.ndarray  # [S,T] bool
    duck_amount: np.ndarray  # [S,T] float32
    hurt_ticks: np.ndarray  # [S,T] bool, the player took damage on that tick
    is_scoped: np.ndarray  # [S,T] bool; scoped max speed differs (AWP 100 vs 200 u/s), so key on it
    zoom_level: np.ndarray  # [S,T] uint8, 0 unscoped, 1 or 2 scope stage
    weapon_id: np.ndarray  # [S] uint16, constant over the window
    match_id: np.ndarray  # [S] str
    round_idx: np.ndarray  # [S] int32
    player_id: np.ndarray  # [S] int32
    not_hurt: np.ndarray  # [S] bool, no damage in the window nor HURT_LOOKBACK_TICKS before it
    frac_grounded: np.ndarray  # [S] float32
    any_jump: np.ndarray  # [S] bool, jump button held on any tick
    any_duck: np.ndarray  # [S] bool, duck button held or duck_amount > 0 on any tick
    any_walk: np.ndarray  # [S] bool, walk button held on any tick
    frac_scoped: np.ndarray  # [S] float32, share of ticks scoped; 0 or 1 means one speed regime
    mean_speed: np.ndarray  # [S] float32, mean horizontal speed, units/s
    stratum: np.ndarray  # [S] uint8 index into STRATA

    def __len__(self) -> int:
        return len(self.weapon_id)

    def take(self, idx: np.ndarray) -> MovementSegments:
        return MovementSegments(**{f.name: getattr(self, f.name)[idx] for f in fields(self)})

    def arrays(self) -> dict[str, np.ndarray]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


def concat_segments(parts: list[MovementSegments]) -> MovementSegments:
    """Concatenate along the segment axis. All parts must share the window length."""
    if not parts:
        raise ValueError("concat_segments needs at least one part")
    return MovementSegments(**{f.name: np.concatenate([getattr(p, f.name) for p in parts]) for f in fields(MovementSegments)})


def _freeze_end_by_round(match: MatchTrace) -> dict[int, int]:
    ev = match.events_of("round_freeze_end")
    out: dict[int, int] = {}
    for r, t in zip(ev["round_idx"], ev["tick"]):
        out[int(r)] = max(int(t), out.get(int(r), -1))  # a restarted round keeps its last freeze end
    return out


def _pinned_mask(match: MatchTrace, track: PlayerTrack) -> np.ndarray:
    """Ticks on which the player is planting or (possibly) defusing and cannot move.

    `bomb_planted` / `bomb_defused` name the planter / defuser, so the mask runs backwards from
    them: to this player's latest begin event inside the cap when the match has one, else the full
    cap (PLANT_TICKS / DEFUSE_TICKS; a kit defuse is over-masked by 5 s). Begin events, which most
    matches lack, also mask forwards to the next end event or the cap; that is the only way an
    aborted plant or defuse is caught.
    """
    pinned = np.zeros(len(track.tick), dtype=bool)
    ev = match.events
    mine = ev["player_id"] == track.player_id
    for begin, end, cap in (("bomb_beginplant", "bomb_planted", PLANT_TICKS), ("bomb_begindefuse", "bomb_defused", DEFUSE_TICKS)):
        begins = np.sort(ev["tick"][mine & (ev["event"] == begin)])
        ends = np.sort(ev["tick"][ev["event"] == end])
        for t0 in begins:
            later = ends[ends >= t0]
            t1 = min(int(t0) + cap, int(later[0])) if len(later) else int(t0) + cap
            pinned[(track.tick >= t0) & (track.tick <= t1)] = True
        for t1 in ev["tick"][mine & (ev["event"] == end)]:
            before = begins[(begins <= t1) & (begins >= t1 - cap)]
            t0 = int(before[-1]) if len(before) else int(t1) - cap
            pinned[(track.tick >= t0) & (track.tick <= t1)] = True
    return pinned


def teleport_arrival(pos: np.ndarray) -> np.ndarray:
    """[N] bool: row i was reached from row i-1 by a teleport rather than by movement.

    True when the step is not below TELEPORT_UNITS horizontally or TELEPORT_Z_UNITS vertically
    (a NaN position counts as a teleport). Vertical steps of 10..18 u are stair steps and air-duck
    origin shifts and are not teleports. `pos` is [N,3] units; row 0 is False.
    """
    step = np.diff(pos, axis=0)
    arrived = np.zeros(len(pos), dtype=bool)
    arrived[1:] = ~((np.hypot(step[:, 0], step[:, 1]) < TELEPORT_UNITS) & (np.abs(step[:, 2]) < TELEPORT_Z_UNITS))
    return arrived


def cut_movement_segments(
    match: MatchTrace,
    window: int = SEGMENT_TICKS,
    stride: int = SEGMENT_STRIDE,
) -> tuple[MovementSegments, dict[str, int]]:
    """Cut every valid movement window of a match.

    A tick is usable when the player is alive, has recorded buttons, is past the round's freeze
    time and is not planting or defusing (see `_pinned_mask`). Usable ticks form runs that also
    break at a round change, a tick gap or a teleport (`teleport_arrival`; stair steps and air-duck
    shifts of up to 18 u vertically stay inside a run). Windows start at the run start and every
    `stride` ticks after it; a window whose active weapon changes is dropped. Scope changes do not
    break a window: `is_scoped` is per tick. Flash state is ignored (it does not affect movement)
    and hurt windows are kept and flagged.

    Returns the segments and a drop-count dict: `ticks_*` count rows removed by each tick filter
    (first failing filter in the order listed), `windows_*` count windows.
    `plants_without_begin_event` / `defuses_without_begin_event` are 1 when the match has
    bomb_planted / bomb_defused events but not a single begin event, i.e. the pinned mask could
    only work backwards from completed plants / defuses and aborted attempts are not masked.
    """
    freeze_end = _freeze_end_by_round(match)
    hurt = match.events_of("player_hurt")
    stats = dict.fromkeys(
        ("ticks_total", "ticks_dead", "ticks_no_buttons", "ticks_freeze_or_unknown_round", "ticks_plant_defuse",
         "ticks_teleport", "ticks_usable", "ticks_in_short_runs", "windows_candidate",
         "windows_weapon_change", "windows_kept", "plants_without_begin_event", "defuses_without_begin_event"),
        0,
    )  # fmt: skip
    kinds = match.events["event"]
    stats["plants_without_begin_event"] = int((kinds == "bomb_planted").any() and not (kinds == "bomb_beginplant").any())
    stats["defuses_without_begin_event"] = int((kinds == "bomb_defused").any() and not (kinds == "bomb_begindefuse").any())
    out: dict[str, list] = {f.name: [] for f in fields(MovementSegments)}
    offsets = np.arange(window)

    for track in match.tracks.values():
        n = len(track.tick)
        stats["ticks_total"] += n
        fe = np.array([freeze_end.get(int(r), np.iinfo(np.int64).max) for r in np.unique(track.round_idx)])
        past_freeze = track.tick >= fe[np.searchsorted(np.unique(track.round_idx), track.round_idx)]
        usable = np.ones(n, dtype=bool)
        for name, bad in (
            ("ticks_dead", ~track.alive),
            ("ticks_no_buttons", ~track.buttons_valid),
            ("ticks_freeze_or_unknown_round", ~past_freeze),
            ("ticks_plant_defuse", _pinned_mask(match, track)),
        ):
            stats[name] += int((usable & bad).sum())
            usable &= ~bad
        usable &= np.isfinite(track.pos).all(axis=1) & np.isfinite(track.vel).all(axis=1)
        # A tick reached by a teleport carries the jump in its finite-difference velocity: drop it.
        arrived = teleport_arrival(track.pos)
        stats["ticks_teleport"] += int((usable & arrived).sum())
        usable &= ~arrived
        stats["ticks_usable"] += int(usable.sum())

        # joined[i]: tick i continues the run of tick i-1.
        joined = np.zeros(n, dtype=bool)
        joined[1:] = usable[1:] & usable[:-1] & (np.diff(track.tick) == 1) & (np.diff(track.round_idx) == 0)
        run_starts = np.flatnonzero(usable & ~joined)
        run_ends = np.append(run_starts[1:], n)  # exclusive, before trimming unusable tails
        usable_cum = np.concatenate([[0], np.cumsum(usable)])

        hurt_mask = np.zeros(n, dtype=bool)
        hi = track.index_of(hurt["tick"][hurt["player_id"] == track.player_id])
        hurt_mask[hi[hi >= 0]] = True
        hurt_cum = np.concatenate([[0], np.cumsum(hurt_mask)])

        starts = []
        for lo, hi_ in zip(run_starts, run_ends):
            length = int(usable_cum[hi_] - usable_cum[lo])  # usable ticks are contiguous from lo
            if length < window:
                stats["ticks_in_short_runs"] += length
                continue
            starts.append(np.arange(lo, lo + length - window + 1, stride))
        if not starts:
            continue
        starts = np.concatenate(starts)
        stats["windows_candidate"] += len(starts)
        idx = starts[:, None] + offsets[None, :]
        weapon = track.weapon_id[idx]
        keep = (weapon == weapon[:, :1]).all(axis=1)
        stats["windows_weapon_change"] += int((~keep).sum())
        starts, idx = starts[keep], idx[keep]
        if len(starts) == 0:
            continue

        buttons = track.buttons[idx]
        grounded = track.grounded[idx]
        duck = track.duck_amount[idx]
        vel = track.vel[idx]
        frac_grounded = grounded.mean(axis=1).astype(np.float32)
        any_jump = buttons[:, :, BUTTON_INDEX["jump"]].any(axis=1)
        any_duck = buttons[:, :, BUTTON_INDEX["duck"]].any(axis=1) | (duck > 0).any(axis=1)
        any_walk = buttons[:, :, BUTTON_INDEX["walk"]].any(axis=1)
        scoped = track.is_scoped[idx]
        mean_speed = np.hypot(vel[:, :, 0], vel[:, :, 1]).mean(axis=1).astype(np.float32)
        stratum = np.select(
            [any_jump, frac_grounded < 0.9, any_duck, any_walk, mean_speed > 30.0],
            [0, 1, 2, 3, 4],
            default=5,
        ).astype(np.uint8)
        look = np.maximum(starts - HURT_LOOKBACK_TICKS, 0)

        s = len(starts)
        out["tick"].append(track.tick[idx])
        out["pos"].append(track.pos[idx])
        out["vel"].append(vel)
        out["yaw"].append(track.yaw[idx])
        out["pitch"].append(track.pitch[idx])
        out["buttons"].append(buttons)
        out["grounded"].append(grounded)
        out["duck_amount"].append(duck)
        out["hurt_ticks"].append(hurt_mask[idx])
        out["is_scoped"].append(scoped)
        out["zoom_level"].append(track.zoom_level[idx])
        out["weapon_id"].append(weapon[keep][:, 0])
        out["match_id"].append(np.full(s, match.match_id))
        out["round_idx"].append(track.round_idx[starts])
        out["player_id"].append(np.full(s, track.player_id, dtype=np.int32))
        out["not_hurt"].append(hurt_cum[starts + window] - hurt_cum[look] == 0)
        out["frac_grounded"].append(frac_grounded)
        out["any_jump"].append(any_jump)
        out["any_duck"].append(any_duck)
        out["any_walk"].append(any_walk)
        out["frac_scoped"].append(scoped.mean(axis=1).astype(np.float32))
        out["mean_speed"].append(mean_speed)
        out["stratum"].append(stratum)

    if out["tick"]:
        seg = MovementSegments(**{k: np.concatenate(v) for k, v in out.items()})
    else:
        seg = _empty_segments(window)
    stats["windows_kept"] = len(seg)
    return seg, stats


def _empty_segments(window: int) -> MovementSegments:
    z = lambda *shape, dtype: np.zeros((0, *shape), dtype=dtype)  # noqa: E731
    return MovementSegments(
        tick=z(window, dtype=np.int64), pos=z(window, 3, dtype=np.float32), vel=z(window, 3, dtype=np.float32),
        yaw=z(window, dtype=np.float32), pitch=z(window, dtype=np.float32),
        buttons=z(window, len(BUTTON_NAMES), dtype=bool), grounded=z(window, dtype=bool),
        duck_amount=z(window, dtype=np.float32), hurt_ticks=z(window, dtype=bool), is_scoped=z(window, dtype=bool),
        zoom_level=z(window, dtype=np.uint8), frac_scoped=z(dtype=np.float32), weapon_id=z(dtype=np.uint16),
        match_id=z(dtype="U1"), round_idx=z(dtype=np.int32), player_id=z(dtype=np.int32), not_hurt=z(dtype=bool),
        frac_grounded=z(dtype=np.float32), any_jump=z(dtype=bool), any_duck=z(dtype=bool), any_walk=z(dtype=bool),
        mean_speed=z(dtype=np.float32), stratum=z(dtype=np.uint8),
    )  # fmt: skip


def sample_stratified(segments: MovementSegments, max_segments: int, seed_key: str) -> MovementSegments:
    """Keep at most `max_segments`, spreading the budget evenly over the strata that have segments.

    Rare strata (jump, air, duck, walk) are kept whole until they exceed an equal share; the unused
    share goes to the larger strata. The choice depends only on `seed_key` and the segment order.
    """
    n = len(segments)
    if n <= max_segments:
        return segments
    rng = np.random.default_rng(int(hashlib.sha1(seed_key.encode()).hexdigest()[:16], 16))
    members = [rng.permutation(np.flatnonzero(segments.stratum == k)) for k in range(len(STRATA))]
    quota = [0] * len(STRATA)
    budget = max_segments
    while budget > 0:
        open_ = [k for k in range(len(STRATA)) if quota[k] < len(members[k])]
        share = max(budget // len(open_), 1)
        for k in open_:
            give = min(share, len(members[k]) - quota[k], budget)
            quota[k] += give
            budget -= give
    idx = np.sort(np.concatenate([m[:q] for m, q in zip(members, quota)]))
    return segments.take(idx)


# --------------------------------------------------------------------------------------------
# Damage, fire and line-of-sight tables
# --------------------------------------------------------------------------------------------


def _rows(track_of: dict[int, PlayerTrack], player_ids: np.ndarray, ticks: np.ndarray) -> list[tuple[PlayerTrack, int] | None]:
    """(track, row index) per (player, tick), or None when there is no such row."""
    out = []
    for p, t in zip(player_ids, ticks):
        track = track_of.get(int(p))
        i = int(track.index_of(np.array([t]))[0]) if track is not None else -1
        out.append((track, i) if i >= 0 else None)
    return out


def build_damage_table(match: MatchTrace) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """One row per `player_hurt` that has an attacker other than the victim and state rows for both.

    Columns (H rows):
      tick, round_idx, victim_id, attacker_id
      weapon_id            event weapon class (16 also covers M4A1-S, 32 also covers USP-S)
                           -1 when the event has none (molotov/incendiary fire, hitgroup generic)
      attacker_weapon_id   attacker's active weapon at the tick (exact for bullets)
      hitgroup             index into HITGROUP_NAMES
      dmg_health, dmg_armor  from the event. dmg_armor matches the armor state; dmg_health is one
                           less than the health actually lost in about 29% of hits (module docstring)
      distance_units       from the event; distance_recomputed is |attacker pos - victim pos| at the tick
      victim_health_before, victim_armor_before, victim_has_helmet_before
                           state at tick-1, less the event damage of earlier hits on the same victim
                           in the same tick (so health can be 1 too high when same_tick_hit_index > 0)
      victim_health_after, victim_armor_after
                           state at the tick, i.e. after ALL hits on that victim in that tick. The
                           applied health loss of a hit is victim_health_before - victim_health_after
                           when same_tick_hits == 1; fit damage models to that, not to dmg_health
      same_tick_hit_index  0 for the first hit on that victim in that tick
      same_tick_hits       number of player_hurt events on that victim in that tick (any attacker,
                           including self and world damage that has no row here)
      attacker_pos[3], victim_pos[3]   feet positions at the tick, units
      attacker_pos_prev[3], victim_pos_prev[3], attacker_duck_amount_prev, victim_duck_amount_prev
                           the same at tick-1 (the shot is resolved on lag-compensated positions
                           that are not in the data; tick-1 and tick bracket the attacker's side)
      attacker_speed       horizontal speed at the tick, units/s
      attacker_grounded, attacker_duck_amount, victim_duck_amount
      headshot, penetrated  from the `player_death` at the same tick and pair; -1 when not a kill
      killed               the hit has a matching `player_death`
    """
    hurt = match.events_of("player_hurt")
    death = match.events_of("player_death")
    death_key = {(int(t), int(v), int(a)): i for i, (t, v, a) in enumerate(zip(death["tick"], death["player_id"], death["attacker_id"]))}
    tracks = match.tracks
    stats = {"hurt_events": len(hurt["tick"]), "dropped_no_attacker_or_self": 0, "dropped_no_state_row": 0}
    names = (
        "tick", "round_idx", "victim_id", "attacker_id", "weapon_id", "attacker_weapon_id", "hitgroup",
        "dmg_health", "dmg_armor", "distance_units", "distance_recomputed", "victim_health_before",
        "victim_armor_before", "victim_has_helmet_before", "same_tick_hit_index", "attacker_pos", "victim_pos",
        "attacker_speed", "attacker_grounded", "attacker_duck_amount", "victim_duck_amount", "headshot",
        "penetrated", "killed", "victim_health_after", "victim_armor_after", "same_tick_hits",
        "attacker_pos_prev", "victim_pos_prev", "attacker_duck_amount_prev", "victim_duck_amount_prev",
        "attacker_team", "victim_team",
    )  # fmt: skip
    hits_in_tick: dict[tuple[int, int], int] = {}
    for t, v in zip(hurt["tick"], hurt["player_id"]):
        hits_in_tick[(int(t), int(v))] = hits_in_tick.get((int(t), int(v)), 0) + 1
    rows: dict[str, list] = {k: [] for k in names}
    victims = _rows(tracks, hurt["player_id"], hurt["tick"])
    attackers = _rows(tracks, hurt["attacker_id"], hurt["tick"])
    earlier: dict[tuple[int, int], list[int]] = {}  # (tick, victim) -> [hits, health taken, armor taken]

    for i in range(len(hurt["tick"])):
        t, v, a = int(hurt["tick"][i]), int(hurt["player_id"][i]), int(hurt["attacker_id"][i])
        prior = earlier.setdefault((t, v), [0, 0, 0])
        hit_index, health_taken, armor_taken = prior
        prior[0] += 1
        prior[1] += int(hurt["dmg_health"][i])
        prior[2] += int(hurt["dmg_armor"][i])
        if a < 0 or a == v:
            stats["dropped_no_attacker_or_self"] += 1
            continue
        if victims[i] is None or attackers[i] is None or victims[i][1] == 0 or attackers[i][1] == 0:
            stats["dropped_no_state_row"] += 1
            continue
        (vt, vi), (at, ai) = victims[i], attackers[i]
        d = death_key.get((t, v, a))
        rows["tick"].append(t)
        rows["round_idx"].append(int(hurt["round_idx"][i]))
        rows["victim_id"].append(v)
        rows["attacker_id"].append(a)
        rows["weapon_id"].append(int(hurt["weapon_id"][i]))
        rows["attacker_weapon_id"].append(int(at.weapon_id[ai]))
        rows["hitgroup"].append(HITGROUP_CODE.get(str(hurt["hitgroup"][i]), 0))
        rows["dmg_health"].append(int(hurt["dmg_health"][i]))
        rows["dmg_armor"].append(int(hurt["dmg_armor"][i]))
        rows["distance_units"].append(float(hurt["distance_units"][i]))
        rows["distance_recomputed"].append(float(np.linalg.norm(at.pos[ai].astype(np.float64) - vt.pos[vi])))
        rows["victim_health_before"].append(int(vt.health[vi - 1]) - health_taken)
        rows["victim_armor_before"].append(int(vt.armor[vi - 1]) - armor_taken)
        rows["victim_has_helmet_before"].append(bool(vt.has_helmet[vi - 1]))
        rows["attacker_team"].append(int(at.team[ai]))
        rows["victim_team"].append(int(vt.team[vi]))
        rows["same_tick_hit_index"].append(hit_index)
        rows["attacker_pos"].append(at.pos[ai])
        rows["victim_pos"].append(vt.pos[vi])
        rows["attacker_speed"].append(float(np.hypot(at.vel[ai, 0], at.vel[ai, 1])))
        rows["attacker_grounded"].append(bool(at.grounded[ai]))
        rows["attacker_duck_amount"].append(float(at.duck_amount[ai]))
        rows["victim_duck_amount"].append(float(vt.duck_amount[vi]))
        rows["headshot"].append(int(death["headshot"][d]) if d is not None else -1)
        rows["penetrated"].append(int(death["penetrated"][d]) if d is not None else -1)
        rows["killed"].append(d is not None)
        rows["victim_health_after"].append(int(vt.health[vi]))
        rows["victim_armor_after"].append(int(vt.armor[vi]))
        rows["same_tick_hits"].append(hits_in_tick[(t, v)])
        rows["attacker_pos_prev"].append(at.pos[ai - 1])
        rows["victim_pos_prev"].append(vt.pos[vi - 1])
        rows["attacker_duck_amount_prev"].append(float(at.duck_amount[ai - 1]))
        rows["victim_duck_amount_prev"].append(float(vt.duck_amount[vi - 1]))

    dtypes = dict(
        tick=np.int64, round_idx=np.int32, victim_id=np.int32, attacker_id=np.int32, weapon_id=np.int32,
        attacker_weapon_id=np.int32, hitgroup=np.uint8, dmg_health=np.int32, dmg_armor=np.int32,
        distance_units=np.float32, distance_recomputed=np.float32, victim_health_before=np.int32,
        victim_armor_before=np.int32, victim_has_helmet_before=bool, same_tick_hit_index=np.int32,
        attacker_speed=np.float32, attacker_grounded=bool, attacker_duck_amount=np.float32,
        victim_duck_amount=np.float32, headshot=np.int8, penetrated=np.int8, killed=bool,
        victim_health_after=np.int32, victim_armor_after=np.int32, same_tick_hits=np.int32,
        attacker_duck_amount_prev=np.float32, victim_duck_amount_prev=np.float32,
        attacker_team=np.uint8, victim_team=np.uint8,
    )  # fmt: skip
    table = {k: np.asarray(rows[k], dtype=dtypes[k]) for k in dtypes}
    for k in ("attacker_pos", "victim_pos", "attacker_pos_prev", "victim_pos_prev"):
        table[k] = np.asarray(rows[k], dtype=np.float32).reshape(-1, 3)
    table["match_id"] = np.full(len(table["tick"]), match.match_id)
    stats["rows"] = len(table["tick"])
    return table, stats


def build_fire_table(match: MatchTrace) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """One row per `weapon_fire` (guns, knives and grenade throws) whose player has a state row.

    Columns (F rows):
      tick, round_idx, player_id, weapon_id (event; equals the active weapon)
      ammo_before, ammo_after      ammo_clip at tick-1 and at tick; -1 where null
      ticks_since_prev_shot        to the previous weapon_fire by the same player with the same
                                   weapon in the same round; -1 for the first
      speed                        horizontal speed at the tick, units/s
      grounded, duck_amount, fire_held (fire button on the row)
      pitch, yaw                   view angles at the tick, degrees
      view_delta_pitch[8], view_delta_yaw[8]
                                   recorded per-tick view deltas for ticks tick+1 .. tick+8; NaN
                                   past the end of the track, a death or a round change
    The view deltas are the sum of recoil/aim-punch and the player's own mouse motion; the demo
    does not separate them, so recoil fits must model or average out the mouse.
    """
    fire = match.events_of("weapon_fire")
    tracks = match.tracks
    stats = {"fire_events": len(fire["tick"]), "dropped_no_state_row": 0}
    f = len(fire["tick"])
    keep = np.zeros(f, dtype=bool)
    table = dict(
        ammo_before=np.full(f, -1, np.int16), ammo_after=np.full(f, -1, np.int16),
        ticks_since_prev_shot=np.full(f, -1, np.int32), speed=np.zeros(f, np.float32),
        grounded=np.zeros(f, bool), duck_amount=np.zeros(f, np.float32), fire_held=np.zeros(f, bool),
        pitch=np.zeros(f, np.float32), yaw=np.zeros(f, np.float32),
        view_delta_pitch=np.full((f, VIEW_DELTA_TICKS), np.nan, np.float32),
        view_delta_yaw=np.full((f, VIEW_DELTA_TICKS), np.nan, np.float32),
    )  # fmt: skip
    after = np.arange(1, VIEW_DELTA_TICKS + 1)
    for pid in np.unique(fire["player_id"]):
        track = tracks.get(int(pid))
        mine = np.flatnonzero(fire["player_id"] == pid)
        if track is None:
            continue
        i = track.index_of(fire["tick"][mine])
        ok = i > 0
        mine, i = mine[ok], i[ok]
        keep[mine] = True
        table["ammo_before"][mine] = track.ammo_clip[i - 1]
        table["ammo_after"][mine] = track.ammo_clip[i]
        table["speed"][mine] = np.hypot(track.vel[i, 0], track.vel[i, 1])
        table["grounded"][mine] = track.grounded[i]
        table["duck_amount"][mine] = track.duck_amount[i]
        table["fire_held"][mine] = track.buttons[i, BUTTON_INDEX["fire"]]
        table["pitch"][mine] = track.pitch[i]
        table["yaw"][mine] = track.yaw[i]
        j = i[:, None] + after[None, :]
        jc = np.minimum(j, len(track.tick) - 1)
        valid = (j < len(track.tick)) & (track.tick[jc] == track.tick[i][:, None] + after) & track.alive[jc]
        valid &= track.round_idx[jc] == track.round_idx[i][:, None]
        table["view_delta_pitch"][mine] = np.where(valid, track.delta_pitch[jc], np.nan)
        table["view_delta_yaw"][mine] = np.where(valid, track.delta_yaw[jc], np.nan)
        # previous shot: same player, weapon and round; events of one player are in tick order.
        order = mine[np.argsort(fire["tick"][mine], kind="stable")]
        last: dict[tuple[int, int], int] = {}
        for e in order:
            key = (int(fire["weapon_id"][e]), int(fire["round_idx"][e]))
            if key in last:
                table["ticks_since_prev_shot"][e] = int(fire["tick"][e]) - last[key]
            last[key] = int(fire["tick"][e])
    stats["dropped_no_state_row"] = int((~keep).sum())
    table = {k: v[keep] for k, v in table.items()}
    table["tick"] = fire["tick"][keep]
    table["round_idx"] = fire["round_idx"][keep].astype(np.int32)
    table["player_id"] = fire["player_id"][keep].astype(np.int32)
    table["weapon_id"] = fire["weapon_id"][keep].astype(np.uint16)
    table["match_id"] = np.full(int(keep.sum()), match.match_id)
    stats["rows"] = int(keep.sum())
    return table, stats


def eye_height(duck_amount: np.ndarray) -> np.ndarray:
    """Eye height above the feet in units, linear in duck_amount."""
    return EYE_STAND + (EYE_DUCK - EYE_STAND) * np.asarray(duck_amount, dtype=np.float32)


def chest_height(duck_amount: np.ndarray) -> np.ndarray:
    """Chest hitbox centre height above the feet in units, linear in duck_amount."""
    return CHEST_STAND + (CHEST_DUCK - CHEST_STAND) * np.asarray(duck_amount, dtype=np.float32)


def body_points(pos: np.ndarray, duck_amount: np.ndarray) -> np.ndarray:
    """[L,P,3] world positions of the BODY_POINT_NAMES points of players with feet at `pos` [L,3].

    Heights are linear in duck_amount between BODY_STAND and BODY_DUCK; units.
    """
    stand = np.asarray(BODY_STAND, dtype=np.float32)
    duck = np.asarray(BODY_DUCK, dtype=np.float32)
    height = stand + (duck - stand) * np.asarray(duck_amount, dtype=np.float32)[:, None]
    points = np.repeat(np.asarray(pos, dtype=np.float32)[:, None, :], len(stand), axis=1)
    points[:, :, 2] += height
    return points


def build_los_pairs(damage: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Positive line-of-sight samples from a damage table.

    Kept: hits by a bullet weapon (event weapon class) that are not known to have penetrated.
    Only killing hits carry a penetration count, so `penetrated_known` is True for those (and the
    count is 0) and False for the rest, which include wallbangs. Hits through smoke are fine: smoke
    is not geometry.

    Label: the pair is visible when ANY of the 2 x 2 x P segments from {attacker_eye_prev,
    attacker_eye} to {victim_points_prev[p], victim_points[p]} is unobstructed. One fixed point is
    not enough: a head-only peek hides the chest, and the server resolves the shot on
    lag-compensated positions that are not in the data. Use rows with `penetrated_known` as strict
    positives; the rest are soft. Even then a correct raycast misses a few percent, see
    `los_blocked_rates` and the manifest for the measured floor.

    Columns (L rows):
      attacker_eye[3], attacker_eye_prev[3]        eye position at the tick and at tick-1, units
      victim_points[P,3], victim_points_prev[P,3]  BODY_POINT_NAMES points at the tick and tick-1
      victim_target[3]     the body point of the event hitgroup at the tick (HITGROUP_BODY_POINT)
      victim_chest[3]      the chest point at the tick (= victim_points[:, 1])
      body_point           index into BODY_POINT_NAMES of victim_target
      penetrated_known, weapon_id, attacker_weapon_id, hitgroup, tick, match_id
    """
    bullet = is_bullet_weapon(damage["weapon_id"]) & is_bullet_weapon(damage["attacker_weapon_id"])
    wallbang = damage["penetrated"] > 0
    keep = bullet & ~wallbang
    eye = damage["attacker_pos"][keep].copy()
    eye[:, 2] += eye_height(damage["attacker_duck_amount"][keep])
    eye_prev = damage["attacker_pos_prev"][keep].copy()
    eye_prev[:, 2] += eye_height(damage["attacker_duck_amount_prev"][keep])
    points = body_points(damage["victim_pos"][keep], damage["victim_duck_amount"][keep])
    points_prev = body_points(damage["victim_pos_prev"][keep], damage["victim_duck_amount_prev"][keep])
    body_point = np.asarray(HITGROUP_BODY_POINT, dtype=np.uint8)[damage["hitgroup"][keep]]
    pairs = {
        "attacker_eye": eye,
        "attacker_eye_prev": eye_prev,
        "victim_points": points,
        "victim_points_prev": points_prev,
        "victim_target": points[np.arange(len(points)), body_point],
        "victim_chest": points[:, BODY_POINT_NAMES.index("chest")],
        "body_point": body_point,
        "penetrated_known": damage["penetrated"][keep] == 0,
        "weapon_id": damage["weapon_id"][keep],
        "attacker_weapon_id": damage["attacker_weapon_id"][keep],
        "hitgroup": damage["hitgroup"][keep],
        "tick": damage["tick"][keep],
        "match_id": damage["match_id"][keep],
    }
    stats = {
        "damage_rows": len(keep),
        "dropped_not_bullet": int((~bullet).sum()),
        "dropped_penetrated": int((bullet & wallbang).sum()),
        "rows": int(keep.sum()),
        "rows_penetration_known": int(pairs["penetrated_known"].sum()),
    }
    return pairs, stats


def segment_blocked(triangles: np.ndarray, a: np.ndarray, b: np.ndarray, trim: float = 0.02) -> bool:
    """True when the segment a -> b crosses any triangle. Brute force, for validation only.

    `triangles` is [M,3,3] float64 units, `a` and `b` are [3]. Hits within `trim` of either end
    (as a fraction of the segment) are ignored so a point resting on a surface is not blocked.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    near = np.flatnonzero((triangles.max(axis=1) >= np.minimum(a, b)).all(axis=1) & (triangles.min(axis=1) <= np.maximum(a, b)).all(axis=1))
    if len(near) == 0:
        return False
    v0 = triangles[near, 0]
    e1 = triangles[near, 1] - v0
    e2 = triangles[near, 2] - v0
    d = b - a
    p = np.cross(d, e2)
    det = (e1 * p).sum(axis=1)
    ok = np.abs(det) > 1e-9
    inv = 1.0 / np.where(ok, det, 1.0)
    s = a - v0
    u = (s * p).sum(axis=1) * inv
    q = np.cross(s, e1)
    v = (q @ d) * inv
    t = (e2 * q).sum(axis=1) * inv
    return bool((ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > trim) & (t < 1 - trim)).any())


def los_blocked_rates(pairs: dict[str, np.ndarray], triangles: np.ndarray, max_pairs: int = 1000, seed: int = 0) -> dict[str, dict[str, float]]:
    """Share of LOS pairs that a bullet-blocking triangle soup blocks: the label noise floor.

    `triangles` is [M,3,3] units, already restricted to the triangles that stop bullets. Up to
    `max_pairs` random rows are tested per class (`penetrated_known` and `penetration_unknown`).
    Returned per class: `n`, and the blocked share for three definitions of the target:
    `chest` (eye -> victim_chest), `target` (eye -> victim_target, the hitgroup's body point) and
    `any` (the label of `build_los_pairs`: blocked only if all 2 x 2 x P segments are blocked).
    """
    triangles = np.asarray(triangles, dtype=np.float64)
    lo, hi = triangles.min(axis=1), triangles.max(axis=1)
    rng = np.random.default_rng(seed)
    out: dict[str, dict[str, float]] = {}
    for name, mask in (("penetrated_known", pairs["penetrated_known"]), ("penetration_unknown", ~pairs["penetrated_known"])):
        idx = rng.permutation(np.flatnonzero(mask))[:max_pairs]
        blocked = {"chest": 0, "target": 0, "any": 0}
        for i in idx:
            eye = pairs["attacker_eye"][i]
            ends = np.concatenate([pairs["victim_points"][i], pairs["victim_points_prev"][i]])
            # only the triangles whose box touches the box around all of this pair's segments
            box = np.concatenate([ends, [eye, pairs["attacker_eye_prev"][i]]]).astype(np.float64)
            near = triangles[(hi >= box.min(axis=0)).all(axis=1) & (lo <= box.max(axis=0)).all(axis=1)]
            blocked["chest"] += segment_blocked(near, eye, pairs["victim_chest"][i])
            blocked["target"] += segment_blocked(near, eye, pairs["victim_target"][i])
            blocked["any"] += all(segment_blocked(near, e, p) for e in (eye, pairs["attacker_eye_prev"][i]) for p in ends)
        out[name] = {"n": len(idx), **{k: (v / len(idx) if len(idx) else float("nan")) for k, v in blocked.items()}}
    return out


def concat_tables(tables: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Row-concatenate tables that share the same columns."""
    if not tables:
        raise ValueError("concat_tables needs at least one table")
    return {k: np.concatenate([t[k] for t in tables]) for k in tables[0]}


# --------------------------------------------------------------------------------------------
# Timing verification
# --------------------------------------------------------------------------------------------


def verify_alignment(match: MatchTrace) -> dict[str, object]:
    """Re-check the dataset's timing conventions on one match. Pure measurement, no filtering.

    Returns error statistics for the two identities and lag histograms for the button alignment:
    - `forward_lag`: from the first row a movement key is down after 16 still, keyless, grounded
      ticks, to the first row with nonzero horizontal velocity. Lag 0 means the button row is the
      row whose state already moved.
    - `jump_lag`: from the first row with jump down while grounded on the previous row, to the
      first row that is airborne with vel_z > 100 u/s (within 8 ticks).
    """
    max_dyaw = 0.0
    max_vel = 0.0
    rows = 0
    gaps = 0
    fwd: dict[int, int] = {}
    jmp: dict[int, int] = {}
    move_keys = [BUTTON_INDEX[b] for b in ("forward", "back", "left", "right")]
    for track in match.tracks.values():
        gaps += int((np.diff(track.tick) != 1).sum())
        ok = track.alive[1:] & track.alive[:-1] & (np.diff(track.round_idx) == 0)
        ok &= ~teleport_arrival(track.pos)[1:]
        rows += int(ok.sum())
        dyaw = (np.diff(track.yaw.astype(np.float64)) + 180.0) % 360.0 - 180.0
        err = np.abs((dyaw - track.delta_yaw[1:] + 180.0) % 360.0 - 180.0)[ok]
        fd = np.abs(np.diff(track.pos.astype(np.float32), axis=0) * np.float32(TICK_RATE) - track.vel[1:])[ok]
        if ok.any():
            max_dyaw = max(max_dyaw, float(np.nanmax(err)))
            max_vel = max(max_vel, float(np.nanmax(fd)))

        speed = np.hypot(track.vel[:, 0], track.vel[:, 1])
        moving_key = track.buttons[:, move_keys].any(axis=1)
        calm = (speed == 0) & ~moving_key & track.grounded & track.alive & track.buttons_valid
        calm_run = np.concatenate([[0], np.cumsum(calm)])
        n = len(track.tick)
        for i in np.flatnonzero(moving_key[16:] & ~moving_key[15:-1]) + 16:
            if calm_run[i] - calm_run[i - 16] != 16 or i + 8 >= n:
                continue
            moved = np.flatnonzero(speed[i : i + 8] > 0)
            lag = int(moved[0]) if len(moved) and moving_key[i : i + int(moved[0]) + 1].all() else None
            if lag is not None:
                fwd[lag] = fwd.get(lag, 0) + 1
        jump = track.buttons[:, BUTTON_INDEX["jump"]]
        for i in np.flatnonzero(jump[1:] & ~jump[:-1] & track.grounded[:-1] & track.alive[1:]) + 1:
            if i + 8 >= n:
                continue
            up = np.flatnonzero(~track.grounded[i : i + 8] & (track.vel[i : i + 8, 2] > 100.0))
            if len(up):
                jmp[int(up[0])] = jmp.get(int(up[0]), 0) + 1
    return {
        "match_id": match.match_id,
        "rows": match.num_rows,
        "players": len(match.tracks),
        "tick_gaps": gaps,
        "checked_steps": rows,
        "max_abs_delta_yaw_error_deg": max_dyaw,
        "max_abs_vel_minus_finite_difference": max_vel,
        "forward_lag_hist": dict(sorted(fwd.items())),
        "jump_lag_hist": dict(sorted(jmp.items())),
    }
