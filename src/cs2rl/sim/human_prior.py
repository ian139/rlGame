"""Human demos as the fast simulator's legal observation plus its action labels, at 16 Hz.

Input is the CounterStrike dataset label triple per match (see `cs2rl.sim.traces`): 64 Hz
states and inputs of all ten players. `build_match_samples` replays every round through
`SimCore.observe_external` (10 slots, legal mode, `obs_live_compat` on), so line of sight,
team spotting, the last-seen and last-heard memories and the sound cues are the simulator's
own, computed on its own Dust2 geometry. Every living player is an ego.

Conventions
- A round is one episode. It starts at its `round_freeze_end` tick (step 0, memory cleared)
  and has a step every 4 ticks, so the freeze time is never emitted. Slots are the players
  on a team at that tick: Ts by ascending player id, then CTs.
- The core lists "other players" in slot order. Each ego's blocks are permuted to the order
  the simulator's teachers see: teammates first, then enemies, each ascending, padding last
  (`ego_ordered`). This equals calling the core once per ego with that ego in slot 0.
- Observation of tick t, label = the inputs that follow it: dataset row i holds the inputs
  that produced state i, so the label uses rows t+1..t+4. `d_yaw`/`d_pitch` are the sums of
  those rows' recorded deltas (yaw wrapped to [-180, 180)), `buttons` their OR. The builder
  also checks the sums against `state[t+4] - state[t]` (`timing_*` in the stats).
- Shots heard at step t are the `weapon_fire` events of guns in ticks t-3..t; a player
  holding the walk key at tick t makes no footsteps (`PF_WALK_HELD`).
- Weapons: skinned knives (item id >= 500) and empty hands map to the knife; every other
  dataset item id has its own max speed and clip size in the core (`register_obs_weapons`).
  The unscoped max speed is used even while scoped.
- The episode-progress feature (index 22) is step / 1840 (the 1:55 round clock), capped at 1.

Shard format: one `shards/match=<id>.npz` per match (uncompressed), N samples each:
  obs            float16 [N, 252]  24 self, 9 x 20 others (mates, enemies, padding), 48 sound
  d_pitch, d_yaw float32 [N]       degrees over the next 4 ticks (positive pitch looks down)
  pitch_bin, yaw_bin uint8 [N]     `ActionSpace` mu-law bins of the two deltas (65 each)
  buttons        bool [N, 12]      `BUTTON_NAMES` order, OR over the next 4 ticks
  mask           uint16 [N]        OR of the `MASK_BITS` flags; 0 = clean. Train on mask == 0
  round, tick, player_id, slot, weapon_id (raw dataset item id), n_players
  enemy_visible  bool [N]          the observation shows a visible enemy (team spotting, 60 degree cone)
  enemy_in_cone  bool [N]          the ego itself has an enemy in sight inside its cone
  enemy_los      bool [N]          the ego has line of sight to an enemy, any direction
  fired_next     bool [N]          the ego fires a gun in ticks t+1..t+4
  fired_recent   bool [N]          the ego fired a gun in ticks t-63..t
  match_id, split                  0-d strings, the same for the whole shard (`match_split`)
Dead egos and steps that cannot be labelled (death, round change or missing inputs within
the next 4 ticks) are not stored. `manifest.json` next to the shards holds the counts.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cs2rl_sim_core as _core
import numpy as np
import pyarrow.parquet as pq

from cs2rl.data.schema import BUTTON_INDEX, BUTTON_NAMES
from cs2rl.models.action_space import ActionSpace
from cs2rl.sim import traces
from cs2rl.sim.assets import CollisionMesh, load_collision_mesh
from cs2rl.sim.env import OBS_MODES, PF, WEAPON_ITEM_IDS
from cs2rl.sim.human_prior_policy import HISTORY_OFFSETS

MAX_PLAYERS: int = 10
STEP_TICKS: int = 4
ROUND_STEPS: int = 1840  # 1:55 at 16 Hz
OBS_SELF: int = _core.OBS_SELF
OBS_OTHER: int = _core.OBS_OTHER
OBS_SOUND: int = _core.OBS_SOUND
OBS_DIM: int = OBS_SELF + (MAX_PLAYERS - 1) * OBS_OTHER + OBS_SOUND
PROGRESS_FEATURE: int = 22
KNIFE_ID: int = 42
RECENT_FIRE_TICKS: int = 64

MASK_BITS: dict[str, int] = {
    "flashed": 1,  # flash_duration > 0 at the observation tick
    "smoke": 2,  # an enemy the observation shows as visible is seen only through smoke
    "teleport": 4,  # a teleport within ticks t-3..t+4 (velocity or label is not movement)
    "plant_defuse": 8,  # the ego is planting or defusing within ticks t..t+4
    "after_round_end": 16,  # past the round_end event (or the round has none)
}

# Smoke cloud as a sphere, checked against the annotations' `smoke_possible` flag (see
# scripts/check_human_prior_visibility.py). GUESS
SMOKE_RADIUS: float = 160.0
SMOKE_Z_OFFSET: float = 50.0
SMOKE_TICKS: int = 1412  # median detonate -> expired in the 40 Dust2 matches
EYE_STAND, EYE_DUCK = 64.0, 46.0
CHEST_STAND, CHEST_DUCK = 46.0, 34.0  # the core's chest body point


def sim_weapon_id(weapon_id: np.ndarray) -> np.ndarray:
    """Dataset item id -> the id given to the core: knives and empty hands become the knife."""
    w = np.asarray(weapon_id).astype(np.int64)
    return np.where(traces.is_knife(w) | (w == 0), KNIFE_ID, w)


def wrap_deg(x: np.ndarray) -> np.ndarray:
    return (np.asarray(x, dtype=np.float64) + 180.0) % 360.0 - 180.0


class HumanObsConverter:
    """`num_envs` independent episodes of up to 10 players observed through the core.

    Fill `players` (`[B, 10, PLAYER_FEATS]`, `cs2rl.sim.env.PF` columns plus
    `cs2rl_sim_core.PF_WALK_HELD`; pack the active slots first) and call `observe`.
    """

    def __init__(self, num_envs: int, *, mesh: CollisionMesh | None = None, collision_path: str | None = None, max_players: int = MAX_PLAYERS) -> None:
        mesh = mesh or load_collision_mesh(collision_path)
        self.num_envs, self.max_players = int(num_envs), int(max_players)
        spawns = np.zeros((1, self.max_players, 8), dtype=np.float32)
        spawns[0, 0] = (2, 0, 0, 0, 0, 0, WEAPON_ITEM_IDS["weapon_ak47"], 100)
        spawns[0, 1] = (3, 64, 0, 0, 0, 0, WEAPON_ITEM_IDS["weapon_m4a1"], 100)
        meta = np.array([[2, 1, 2]], dtype=np.int32)
        self.core = _core.SimCore(mesh.triangles, mesh.flags, meta, spawns, self.num_envs, self.max_players, 0)
        self.core.set_param("sim", "obs_mode", float(OBS_MODES.index("legal")))
        self.core.set_param("sim", "obs_live_compat", 1.0)
        self.weapon_ids: frozenset[int] = frozenset(int(w) for w in self.core.register_obs_weapons())
        self.obs_dim = int(self.core.obs_dim)
        self.players = np.zeros((self.num_envs, self.max_players, _core.PLAYER_FEATS), dtype=np.float32)
        self._meta = np.zeros((self.num_envs, 3), dtype=np.float32)
        self._obs = np.zeros((self.num_envs, self.max_players, self.obs_dim), dtype=np.float32)
        self._vis = np.zeros((self.num_envs, self.max_players, 2), dtype=np.int32)

    def observe(self, steps: np.ndarray | int, new_episode: np.ndarray | bool, max_steps: int = ROUND_STEPS) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Observe `self.players`. Returns views, valid until the next call:
        obs `[B, P, obs_dim]` (per slot, others in slot order), the line-of-sight masks
        `[B, P]` (bit j: slot has line of sight to enemy slot j, no cone) and the spotted-by
        masks `[B, P]` (bit i: enemy slot i has this slot in sight inside its 60 degree cone).
        `new_episode` clears that env's last-seen and last-heard memory first.
        """
        self._meta[:, 0] = steps
        self._meta[:, 1] = max_steps
        self._meta[:, 2] = new_episode
        self.core.observe_external(self.players, self._meta, self._obs)
        self.core.visibility_masks(self._vis)
        np.minimum(self._obs[:, :, PROGRESS_FEATURE], 1.0, out=self._obs[:, :, PROGRESS_FEATURE])
        return self._obs, self._vis[:, :, 0], self._vis[:, :, 1]


def ego_other_order(team: np.ndarray, active: np.ndarray) -> np.ndarray:
    """`[..., P, P-1]` int: for each ego slot, the other slots as the ego's observation lists
    them: active teammates ascending, active enemies ascending, then inactive slots.
    `team` and `active` are `[..., P]`.
    """
    team, active = np.asarray(team), np.asarray(active).astype(bool)
    p = team.shape[-1]
    j = np.arange(p)
    mate = (team[..., :, None] == team[..., None, :]) & active[..., None, :]
    key = np.where(mate, 0, np.where(active[..., None, :], 1, 2)) * p + j
    key = np.where(j[:, None] == j[None, :], 3 * p, key)  # the ego itself sorts last and is cut
    return np.argsort(key, axis=-1, kind="stable")[..., : p - 1]


def ego_ordered(obs_all: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Permute each slot's other-player blocks from slot order to `order` (`ego_other_order`).

    `obs_all` is `[..., P, obs_dim]` as the core writes it; returns a new array.
    """
    p = obs_all.shape[-2]
    out = obs_all.copy()
    blocks = obs_all[..., OBS_SELF : OBS_SELF + (p - 1) * OBS_OTHER].reshape(*obs_all.shape[:-1], p - 1, OBS_OTHER)
    k = np.arange(p)[:, None]
    src = order - (order > k)  # slot j sits in block j, or j-1 after the ego's own slot
    src = np.broadcast_to(src, (*obs_all.shape[:-1], p - 1))
    out[..., OBS_SELF : OBS_SELF + (p - 1) * OBS_OTHER] = np.take_along_axis(blocks, src[..., None], axis=-2).reshape(*obs_all.shape[:-1], -1)
    return out


def segment_point_distance(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Distance from point `c` [3] to each segment a -> b (`[..., 3]` each, broadcast)."""
    ab = b - a
    t = ((c - a) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-9)
    closest = a + np.clip(t, 0.0, 1.0)[..., None] * ab
    return np.linalg.norm(closest - c, axis=-1)


def load_smokes(match_dir: str | Path) -> list[tuple[int, int, np.ndarray]]:
    """(first tick, last tick, centre [3]) of every smoke cloud of a match.

    A cloud lasts from `smokegrenade_detonate` to the next `smokegrenade_expired` of the same
    entity within 1.5 x SMOKE_TICKS, else SMOKE_TICKS. Returns [] when the events table lacks
    the position columns.
    """
    path = Path(match_dir) / "events.parquet"
    need = ["tick", "event", "entity_id", "event_x", "event_y", "event_z"]
    if not set(need) <= set(pq.read_schema(path).names):
        return []
    e = pq.read_table(path, columns=need).to_pandas()
    det = e[e["event"] == "smokegrenade_detonate"].dropna(subset=["event_x", "event_y", "event_z"])
    exp = e[e["event"] == "smokegrenade_expired"]
    out = []
    for row in det.itertuples(index=False):
        later = exp[(exp["entity_id"] == row.entity_id) & (exp["tick"] > row.tick) & (exp["tick"] <= row.tick + int(1.5 * SMOKE_TICKS))]
        t1 = int(later["tick"].min()) if len(later) else int(row.tick) + SMOKE_TICKS
        centre = np.array([row.event_x, row.event_y, row.event_z + SMOKE_Z_OFFSET], dtype=np.float32)
        out.append((int(row.tick), t1, centre))
    return out


def smoke_between(eye: np.ndarray, target: np.ndarray, ticks: np.ndarray, smokes: list[tuple[int, int, np.ndarray]], radius: float = SMOKE_RADIUS) -> np.ndarray:
    """Bool, broadcast shape of `eye[..., 0]` and `target[..., 0]`: a live smoke cloud lies
    within `radius` of the segment eye -> target. `ticks` broadcasts against the leading axes.
    """
    shape = np.broadcast_shapes(eye.shape[:-1], target.shape[:-1])
    ticks = np.broadcast_to(ticks, shape)
    out = np.zeros(shape, dtype=bool)
    lo, hi = int(ticks.min(initial=0)), int(ticks.max(initial=0))
    for t0, t1, c in smokes:
        if t1 < lo or t0 > hi:
            continue
        out |= (ticks >= t0) & (ticks <= t1) & (segment_point_distance(eye, target, c) < radius)
    return out


@dataclass
class _Round:
    round_idx: int
    ticks: np.ndarray  # [S] observation ticks
    pids: list[int]  # slot -> player id
    team: np.ndarray  # [P] 0 for unused slots
    rows: np.ndarray  # [S, P] row in the player's track, -1 = no row in this round


def _empty_samples() -> dict[str, np.ndarray]:
    z = lambda dtype, *shape: np.zeros((0, *shape), dtype=dtype)  # noqa: E731
    return dict(
        obs=z(np.float16, OBS_DIM), d_pitch=z(np.float32), d_yaw=z(np.float32), pitch_bin=z(np.uint8), yaw_bin=z(np.uint8),
        buttons=z(bool, len(BUTTON_NAMES)), mask=z(np.uint16), round=z(np.int16), tick=z(np.int32), player_id=z(np.int16),
        slot=z(np.uint8), weapon_id=z(np.uint16), n_players=z(np.uint8), enemy_visible=z(bool), enemy_in_cone=z(bool),
        enemy_los=z(bool), fired_next=z(bool), fired_recent=z(bool),
    )  # fmt: skip


STAT_KEYS: tuple[str, ...] = (
    "rounds", "rounds_no_freeze_end", "rounds_bad_roster", "steps", "freeze_ego_steps_skipped", "ego_steps", "dropped_dead",
    "dropped_no_label", "samples", "clean", *(f"mask_{k}" for k in MASK_BITS), *(f"first_{k}" for k in MASK_BITS),
    "unmapped_weapon_samples", "timing_steps", "align_steps",
)  # fmt: skip
SUM_KEYS: tuple[str, ...] = (
    "timing_sum_abs_err_yaw_shifted", "align_next_wd", "align_next_ww", "align_same_wd", "align_same_ww", "align_dd",
)  # fmt: skip
MAX_KEYS: tuple[str, ...] = ("timing_max_abs_err_yaw", "timing_max_abs_err_pitch")


def build_match_samples(
    match_dir: str | Path,
    *,
    mesh: CollisionMesh | None = None,
    action_space: ActionSpace | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """All samples of one match (module docstring) and its statistics.

    Statistics: counts in STAT_KEYS (`mask_*` count every sample with the flag, `first_*` the
    first flag in MASK_BITS order, `clean` has none); the timing test (`timing_max_abs_err_*`:
    max |label - wrapped state difference| in degrees over `timing_steps` stored samples,
    `timing_sum_abs_err_yaw_shifted`: the same error summed for the window one tick early);
    and the movement-key alignment sums over `align_steps` grounded samples whose keys differ
    between the two windows: w = summed wish direction of rows t+1..t+4 (`next`) or t..t+3
    (`same`), d = pos[t+4] - pos[t] - vel[t] * 4/64. R^2 of d ~ a*w is wd^2 / (ww * dd).
    `weapon_ticks` (item id -> alive ticks) is returned under that key as a dict.
    """
    action_space = action_space or ActionSpace()
    mt = traces.MatchTrace(match_dir)
    tracks = mt.tracks
    stats: dict[str, float] = {k: 0 for k in STAT_KEYS} | {k: 0.0 for k in SUM_KEYS} | {k: 0.0 for k in MAX_KEYS}
    tmin = min(int(tr.tick[0]) for tr in tracks.values())
    span = max(int(tr.tick[-1]) for tr in tracks.values()) - tmin + 1

    row_of: dict[int, np.ndarray] = {}
    fire_cum: dict[int, np.ndarray] = {}
    pinned: dict[int, np.ndarray] = {}
    arrived: dict[int, np.ndarray] = {}
    fire = mt.events_of("weapon_fire")
    gun = traces.is_bullet_weapon(fire["weapon_id"])
    weapon_ticks: dict[int, int] = {}
    for pid, tr in tracks.items():
        if np.any(np.diff(tr.tick) <= 0):
            raise ValueError(f"{match_dir}: player {pid} ticks are not strictly increasing")
        r = np.full(span, -1, dtype=np.int64)
        r[tr.tick - tmin] = np.arange(len(tr.tick))
        row_of[pid] = r
        cnt = np.zeros(span, dtype=np.int64)
        t = fire["tick"][gun & (fire["player_id"] == pid)] - tmin
        np.add.at(cnt, t[(t >= 0) & (t < span)], 1)
        fire_cum[pid] = np.concatenate([[0], np.cumsum(cnt)])  # shots in ticks <= t: [t - tmin + 1]
        pinned[pid] = traces._pinned_mask(mt, tr)
        arrived[pid] = traces.teleport_arrival(tr.pos)
        ids, n = np.unique(tr.weapon_id[tr.alive], return_counts=True)
        for w, c in zip(ids, n):
            weapon_ticks[int(w)] = weapon_ticks.get(int(w), 0) + int(c)

    def rows_at(pid: int, ticks: np.ndarray) -> np.ndarray:
        i = np.asarray(ticks) - tmin
        ok = (i >= 0) & (i < span)
        return np.where(ok, row_of[pid][np.clip(i, 0, span - 1)], -1)

    def shots_upto(pid: int, ticks: np.ndarray) -> np.ndarray:
        return fire_cum[pid][np.clip(np.asarray(ticks) - tmin + 1, 0, span)]

    freeze_end = traces._freeze_end_by_round(mt)
    round_end: dict[int, int] = {}
    for r, t in zip(*(mt.events_of("round_end")[k] for k in ("round_idx", "tick"))):
        round_end[int(r)] = max(int(t), round_end.get(int(r), -1))
    last_tick: dict[int, int] = {}
    all_rounds: set[int] = set()
    for tr in tracks.values():
        rs, first = np.unique(tr.round_idx, return_index=True)
        ends = np.append(first[1:], len(tr.tick)) - 1
        for r, e in zip(rs, ends):
            all_rounds.add(int(r))
            last_tick[int(r)] = max(last_tick.get(int(r), -1), int(tr.tick[e]))
        # steps of living players inside the freeze time, which are never emitted
        fe = np.array([freeze_end.get(int(r), np.iinfo(np.int64).max) for r in rs])
        in_freeze = tr.alive & (tr.tick < fe[np.searchsorted(rs, tr.round_idx)]) & np.isin(tr.round_idx, list(freeze_end))
        stats["freeze_ego_steps_skipped"] += int(in_freeze.sum()) // STEP_TICKS
    stats["rounds_no_freeze_end"] = len([r for r in all_rounds if r >= 0 and r not in freeze_end])

    rounds: list[_Round] = []
    for r in sorted(freeze_end):
        t0 = freeze_end[r]
        ticks = np.arange(t0, last_tick.get(r, t0 - 1) - STEP_TICKS + 1, STEP_TICKS, dtype=np.int64)
        roster = []
        for pid, tr in tracks.items():
            i = int(rows_at(pid, np.array([t0]))[0])
            if i >= 0 and tr.round_idx[i] == r and tr.team[i] in (2, 3):
                roster.append((int(tr.team[i]), pid))
        roster.sort()
        teams = {t for t, _ in roster}
        if len(ticks) == 0 or len(roster) > MAX_PLAYERS or teams != {2, 3}:
            stats["rounds_bad_roster"] += 1
            continue
        pids = [pid for _, pid in roster]
        team = np.zeros(MAX_PLAYERS, dtype=np.int64)
        team[: len(pids)] = [t for t, _ in roster]
        rows = np.full((len(ticks), MAX_PLAYERS), -1, dtype=np.int64)
        for k, pid in enumerate(pids):
            i = rows_at(pid, ticks)
            rows[:, k] = np.where((i >= 0) & (tracks[pid].round_idx[np.maximum(i, 0)] == r), i, -1)
        rounds.append(_Round(r, ticks, pids, team, rows))
    stats["rounds"] = len(rounds)
    if not rounds:
        return _empty_samples() | {"weapon_ticks": weapon_ticks}, stats  # type: ignore[dict-item]

    nr, smax = len(rounds), max(len(rd.ticks) for rd in rounds)
    conv = HumanObsConverter(nr, mesh=mesh)
    feat = np.zeros((smax, nr, MAX_PLAYERS, _core.PLAYER_FEATS), dtype=np.float32)
    alive_all = np.zeros((smax, nr, MAX_PLAYERS), dtype=bool)
    for b, rd in enumerate(rounds):
        s = len(rd.ticks)
        stats["steps"] += s
        for k, pid in enumerate(rd.pids):
            tr = tracks[pid]
            i = rd.rows[:, k]
            ok = i >= 0
            ic = np.maximum(i, 0)
            f = feat[:s, b, k]
            f[:, PF["active"]] = 1.0
            f[:, PF["team"]] = rd.team[k]
            alive = ok & tr.alive[ic] & np.isfinite(tr.pos[ic]).all(axis=1) & np.isfinite(tr.vel[ic]).all(axis=1)
            alive &= np.isfinite(tr.yaw[ic]) & np.isfinite(tr.pitch[ic])
            alive_all[:s, b, k] = alive
            f[:, PF["alive"]] = alive
            for name, col in (("health", tr.health), ("armor", tr.armor), ("helmet", tr.has_helmet), ("pitch", tr.pitch),
                              ("yaw", tr.yaw), ("grounded", tr.grounded), ("duck", tr.duck_amount), ("reloading", tr.is_reloading)):  # fmt: skip
                f[:, PF[name]] = np.where(alive, col[ic], 0)
            f[:, PF["pos"] : PF["pos"] + 3] = np.where(alive[:, None], tr.pos[ic], 0)
            f[:, PF["vel"] : PF["vel"] + 3] = np.where(alive[:, None], tr.vel[ic], 0)
            f[:, PF["weapon"]] = sim_weapon_id(tr.weapon_id[ic])
            f[:, PF["clip"]] = np.maximum(tr.ammo_clip[ic], 0)
            f[:, PF["shots_fired"]] = np.where(alive, shots_upto(pid, rd.ticks) - shots_upto(pid, rd.ticks - STEP_TICKS), 0)
            f[:, _core.PF_WALK_HELD] = np.where(alive, tr.buttons[ic, BUTTON_INDEX["walk"]], 0)

    team = np.stack([rd.team for rd in rounds])  # [R, P]
    active = team > 0
    order = ego_other_order(team, active)  # [R, P, P-1]
    obs = np.zeros((smax, nr, MAX_PLAYERS, OBS_DIM), dtype=np.float16)
    los = np.zeros((smax, nr, MAX_PLAYERS), dtype=np.int32)
    spotted = np.zeros((smax, nr, MAX_PLAYERS), dtype=np.int32)
    for s in range(smax):
        conv.players[:] = feat[s]
        o, lm, sm = conv.observe(s, s == 0)
        obs[s] = ego_ordered(o, order)
        los[s], spotted[s] = lm, sm
    known_ids = np.array(sorted(conv.weapon_ids))
    del conv

    smokes = load_smokes(match_dir)
    out: dict[str, list[np.ndarray]] = {k: [] for k in _empty_samples()}
    bits = np.arange(MAX_PLAYERS)
    move = [BUTTON_INDEX[b] for b in ("forward", "back", "left", "right")]
    offs = np.arange(1, STEP_TICKS + 1)
    for b, rd in enumerate(rounds):
        s = len(rd.ticks)
        n = len(rd.pids)
        spot = (spotted[:s, b, :, None] >> bits) & 1 > 0  # [S, j, m]: slot m spots slot j
        # Smoke: an enemy j shown as visible to a team whose every spotter looks through smoke.
        duck = feat[:s, b, :, PF["duck"]]
        eye = feat[:s, b, :, PF["pos"] : PF["pos"] + 3].copy()
        eye[..., 2] += EYE_STAND + (EYE_DUCK - EYE_STAND) * duck
        chest = feat[:s, b, :, PF["pos"] : PF["pos"] + 3].copy()
        chest[..., 2] += CHEST_STAND + (CHEST_DUCK - CHEST_STAND) * duck
        in_smoke = smoke_between(eye[:, None, :, :], chest[:, :, None, :], rd.ticks[:, None, None], smokes)  # [S, j, m]
        false_vis = np.zeros((s, MAX_PLAYERS, 2), dtype=bool)  # [S, j, team index of the spotting team]
        for ti, tnum in enumerate((2, 3)):
            mates = rd.team == tnum
            false_vis[:, :, ti] = (spot & mates).any(axis=2) & ~(spot & ~in_smoke & mates).any(axis=2)
        end = round_end.get(rd.round_idx)
        for k, pid in enumerate(rd.pids):
            tr = tracks[pid]
            i = rd.rows[:, k]
            alive = alive_all[:s, b, k]
            stats["ego_steps"] += int((i >= 0).sum())
            stats["dropped_dead"] += int(((i >= 0) & ~alive).sum())
            ic = np.maximum(i, 0)
            j = np.minimum(ic[:, None] + offs, len(tr.tick) - 1)  # [S, 4] rows t+1..t+4
            ok = alive & (ic + STEP_TICKS < len(tr.tick))
            ok &= (tr.tick[j] == rd.ticks[:, None] + offs).all(axis=1) & (tr.round_idx[j] == rd.round_idx).all(axis=1)
            ok &= tr.alive[j].all(axis=1) & tr.buttons_valid[j].all(axis=1)
            ok &= np.isfinite(tr.delta_yaw[j]).all(axis=1) & np.isfinite(tr.delta_pitch[j]).all(axis=1) & np.isfinite(tr.yaw[j[:, -1]])
            stats["dropped_no_label"] += int((alive & ~ok).sum())
            sel = np.flatnonzero(ok)
            if len(sel) == 0:
                continue
            i, j = ic[sel], j[sel]
            ticks = rd.ticks[sel]
            d_yaw = wrap_deg(tr.delta_yaw[j].astype(np.float64).sum(axis=1))
            d_pitch = tr.delta_pitch[j].astype(np.float64).sum(axis=1)
            # Timing test: the label against the state change over the same four ticks.
            err_yaw = np.abs(wrap_deg(d_yaw - (tr.yaw[j[:, -1]].astype(np.float64) - tr.yaw[i])))
            err_pitch = np.abs(d_pitch - (tr.pitch[j[:, -1]].astype(np.float64) - tr.pitch[i]))
            shifted = wrap_deg(tr.delta_yaw[j - 1].astype(np.float64).sum(axis=1))
            stats["timing_steps"] += len(sel)
            stats["timing_max_abs_err_yaw"] = max(stats["timing_max_abs_err_yaw"], float(err_yaw.max()))
            stats["timing_max_abs_err_pitch"] = max(stats["timing_max_abs_err_pitch"], float(err_pitch.max()))
            stats["timing_sum_abs_err_yaw_shifted"] += float(np.abs(wrap_deg(shifted - (tr.yaw[j[:, -1]].astype(np.float64) - tr.yaw[i]))).sum())

            # Movement keys: which window explains the displacement beyond coasting.
            def wish(rows: np.ndarray) -> np.ndarray:
                btn = tr.buttons[rows][..., move].astype(np.float64)  # [n, 4, (f, b, l, r)]
                yaw = np.radians(tr.yaw[rows].astype(np.float64))
                fwd, left = btn[..., 0] - btn[..., 1], btn[..., 2] - btn[..., 3]
                return np.stack([fwd * np.cos(yaw) - left * np.sin(yaw), fwd * np.sin(yaw) + left * np.cos(yaw)], axis=-1).sum(axis=1)

            w_next, w_same = wish(j), wish(j - 1)
            d = (tr.pos[j[:, -1], :2].astype(np.float64) - tr.pos[i, :2]) - tr.vel[i, :2].astype(np.float64) * (STEP_TICKS / traces.TICK_RATE)
            differ = (tr.buttons[j][..., move] != tr.buttons[j - 1][..., move]).any(axis=(1, 2)) & tr.grounded[i] & tr.grounded[j[:, -1]]
            differ &= ~arrived[pid][j].any(axis=1)
            stats["align_steps"] += int(differ.sum())
            stats["align_next_wd"] += float((w_next[differ] * d[differ]).sum())
            stats["align_next_ww"] += float((w_next[differ] ** 2).sum())
            stats["align_same_wd"] += float((w_same[differ] * d[differ]).sum())
            stats["align_same_ww"] += float((w_same[differ] ** 2).sum())
            stats["align_dd"] += float((d[differ] ** 2).sum())

            window = np.minimum(np.maximum(i[:, None] + np.arange(-3, STEP_TICKS + 1), 0), len(tr.tick) - 1)
            mask = np.zeros(len(sel), dtype=np.uint16)
            mask |= np.where(tr.flash_duration[i] > 0, MASK_BITS["flashed"], 0).astype(np.uint16)
            enemy = active[b] & (rd.team != rd.team[k])
            mask |= np.where((false_vis[sel][:, :, rd.team[k] - 2] & enemy).any(axis=1), MASK_BITS["smoke"], 0).astype(np.uint16)
            mask |= np.where(arrived[pid][window].any(axis=1), MASK_BITS["teleport"], 0).astype(np.uint16)
            mask |= np.where(pinned[pid][window[:, 3:]].any(axis=1), MASK_BITS["plant_defuse"], 0).astype(np.uint16)
            mask |= np.where(ticks > end if end is not None else True, MASK_BITS["after_round_end"], 0).astype(np.uint16)
            first = np.zeros(len(sel), dtype=bool)
            for name, bit in MASK_BITS.items():
                flagged = mask & bit > 0
                stats[f"mask_{name}"] += int(flagged.sum())
                stats[f"first_{name}"] += int((flagged & ~first).sum())
                first |= flagged
            stats["clean"] += int((mask == 0).sum())
            stats["unmapped_weapon_samples"] += int((~np.isin(sim_weapon_id(tr.weapon_id[i]), known_ids)).sum())

            mates = active[b] & (rd.team == rd.team[k])
            team_bits = int((1 << bits[mates]).sum())
            out["obs"].append(obs[sel, b, k])
            out["d_pitch"].append(d_pitch.astype(np.float32))
            out["d_yaw"].append(d_yaw.astype(np.float32))
            out["pitch_bin"].append(action_space.quantize_pitch(d_pitch).astype(np.uint8))
            out["yaw_bin"].append(action_space.quantize_yaw(d_yaw).astype(np.uint8))
            out["buttons"].append(tr.buttons[j].any(axis=1))
            out["mask"].append(mask)
            out["round"].append(np.full(len(sel), rd.round_idx, dtype=np.int16))
            out["tick"].append(ticks.astype(np.int32))
            out["player_id"].append(np.full(len(sel), pid, dtype=np.int16))
            out["slot"].append(np.full(len(sel), k, dtype=np.uint8))
            out["weapon_id"].append(tr.weapon_id[i].astype(np.uint16))
            out["n_players"].append(np.full(len(sel), n, dtype=np.uint8))
            out["enemy_visible"].append(((spotted[:s, b][sel] & team_bits > 0) & enemy & alive_all[:s, b][sel]).any(axis=1))
            out["enemy_in_cone"].append(((spotted[:s, b][sel] >> k) & 1 > 0).any(axis=1))
            out["enemy_los"].append(los[:s, b, k][sel] != 0)
            out["fired_next"].append(shots_upto(pid, ticks + STEP_TICKS) > shots_upto(pid, ticks))
            out["fired_recent"].append(shots_upto(pid, ticks) > shots_upto(pid, ticks - RECENT_FIRE_TICKS))

    samples = {k: (np.concatenate(v) if v else _empty_samples()[k]) for k, v in out.items()}
    stats["samples"] = len(samples["mask"])
    samples["weapon_ticks"] = weapon_ticks  # type: ignore[assignment]
    return samples, stats


def merge_stats(parts: list[dict[str, float]]) -> dict[str, float]:
    """Sum the count and sum statistics of several matches and take the max of the max ones."""
    out: dict[str, float] = {}
    for k in (*STAT_KEYS, *SUM_KEYS):
        out[k] = sum(p[k] for p in parts)
    for k in MAX_KEYS:
        out[k] = max((p[k] for p in parts), default=0.0)
    return out


def alignment_r2(stats: dict[str, float]) -> dict[str, float]:
    """R^2 of displacement-beyond-coasting ~ a * wish direction for the two key windows."""
    dd = max(stats["align_dd"], 1e-12)
    return {
        "rows_t+1..t+4": stats["align_next_wd"] ** 2 / (max(stats["align_next_ww"], 1e-12) * dd),
        "rows_t..t+3": stats["align_same_wd"] ** 2 / (max(stats["align_same_ww"], 1e-12) * dd),
        "steps": stats["align_steps"],
    }


def turn_size_reference(d_pitch: np.ndarray, d_yaw: np.ndarray, pitch: np.ndarray, bins: int = 40) -> dict[str, object]:
    """Distribution of the per-step turn in degrees: |yaw delta|, |pitch delta| and the angle
    between the view directions before and after (`pitch` is the pitch before the step).

    Per quantity: quantiles 5/25/50/75/90/95/99, the mean, and a histogram with `bins`
    log-spaced bins from 0.01 to 180 degrees (`below_first_edge` counts smaller values).
    """
    d_pitch, d_yaw, pitch = (np.asarray(x, dtype=np.float64) for x in (d_pitch, d_yaw, pitch))
    p0, p1 = np.radians(pitch), np.radians(pitch + d_pitch)
    cos = np.cos(p0) * np.cos(p1) * np.cos(np.radians(d_yaw)) + np.sin(p0) * np.sin(p1)
    series = {"abs_yaw": np.abs(d_yaw), "abs_pitch": np.abs(d_pitch), "angle": np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))}
    edges = np.logspace(-2, np.log10(180.0), bins + 1)
    qs = (5, 25, 50, 75, 90, 95, 99)
    out: dict[str, object] = {"n": int(len(d_yaw)), "histogram_edges_deg": [float(e) for e in edges]}
    for name, x in series.items():
        if len(x) == 0:
            out[name] = None
            continue
        out[name] = {
            "quantiles_deg": {f"p{q}": float(v) for q, v in zip(qs, np.percentile(x, qs))},
            "mean_deg": float(x.mean()),
            "histogram_counts": [int(c) for c in np.histogram(x, bins=edges)[0]],
            "below_first_edge": int((x < edges[0]).sum()),
        }
    return out


# ------------------------------------------------------------------ history of past observations

def history_index(round_idx: np.ndarray, player_id: np.ndarray, tick: np.ndarray, offsets: tuple[int, ...] = HISTORY_OFFSETS) -> np.ndarray:
    """`[N, len(offsets)]` int64: for each sample, the position of the sample of the same
    player in the same round `offset` steps (`offset * STEP_TICKS` ticks) earlier, -1 when
    that step is not stored (before the round start, the player dead, or a dropped step).
    The arrays are those of one match; no sample order is assumed.
    """
    r, p, t = (np.asarray(x).astype(np.int64) for x in (round_idx, player_id, tick))
    n = len(t)
    out = np.full((n, len(offsets)), -1, dtype=np.int64)
    if n == 0:
        return out
    if t.min() < 0 or t.max() >= 1 << 32 or p.min() < 0 or p.max() >= 1 << 16 or abs(r).max() >= 1 << 14:
        raise ValueError("round, player id or tick outside the range the history key can hold")
    key = ((r + (1 << 14)) << 48) | (p << 32) | t
    order = np.argsort(key, kind="stable")
    sorted_key = key[order]
    if np.any(sorted_key[1:] == sorted_key[:-1]):
        raise ValueError("two samples share a round, player and tick")
    for c, off in enumerate(offsets):
        back = int(off) * STEP_TICKS
        pos = np.minimum(np.searchsorted(sorted_key, key - back), n - 1)
        hit = (t >= back) & (sorted_key[pos] == key - back)
        out[hit, c] = order[pos[hit]]
    return out


def split_match_ids(data: str | Path, split: str) -> list[str]:
    """Match ids of a split ("train" or "heldout") in manifest order."""
    manifest = json.loads((Path(data) / "manifest.json").read_text())
    return [s["match_id"] for s in manifest["shards"] if s["split"] == split]


HISTORY_COLUMNS: tuple[str, ...] = (
    "obs", "pitch_bin", "yaw_bin", "d_pitch", "d_yaw", "buttons", "mask", "enemy_visible", "enemy_in_cone", "fired_recent", "fired_next",
    "round", "player_id", "tick",
)  # fmt: skip


def load_history_samples(data: str | Path, match_ids: list[str], offsets: tuple[int, ...] = HISTORY_OFFSETS) -> dict[str, np.ndarray]:
    """Every stored sample of the given matches (flagged ones too: they are history context,
    never targets) with `hist` `[N, len(offsets)]` int32: positions in the returned arrays of
    the same ego's earlier steps (`history_index`), -1 = absent. `match` is the index into
    `match_ids`. The observations are not duplicated: a history is gathered with `obs[hist]`.
    """
    cols: dict[str, list[np.ndarray]] = {k: [] for k in (*HISTORY_COLUMNS, "match", "hist")}
    base = 0
    for m, match_id in enumerate(match_ids):
        with np.load(Path(data) / "shards" / f"match={match_id}.npz") as z:
            part = {k: z[k] for k in HISTORY_COLUMNS}
        n = len(part["mask"])
        hist = history_index(part["round"], part["player_id"], part["tick"], offsets)
        cols["hist"].append(np.where(hist >= 0, hist + base, -1).astype(np.int32))
        cols["match"].append(np.full(n, m, dtype=np.int16))
        for k, v in part.items():
            cols[k].append(v)
        base += n
    if base == 0:
        raise FileNotFoundError(f"no samples for {match_ids} under {data}")
    return {k: np.concatenate(v) for k, v in cols.items()}
