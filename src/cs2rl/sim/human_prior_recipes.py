"""Label recipes for behaviour cloning on the human-prior samples (`cs2rl.sim.human_prior`).

Each recipe changes the targets or the sample weights of the plain single-step clone; none
changes the inputs. All index logic works on the stored samples of ONE match and never
crosses a round or an ego: a step is "the next step" only when the same player has a stored
sample 4 ticks later in the same round (a dead ego and a step without a label are not stored).

- `horizon_targets`: the view change and the fire key over the next k steps.
- `onset_flags`: steps where the label starts a turn or starts firing after a hold.
- `outcome_index`: per sample, ticks until the ego next damages an enemy with a gun, next
  kills an enemy with a gun, and dies; `outcome_keep` turns those into "this step leads to
  damage and the ego does not lose the fight".
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from cs2rl.sim import traces
from cs2rl.sim.human_prior import history_index

NEVER: int = 1 << 30  # "no such event later in the round", in ticks


def step_index(round_idx: np.ndarray, player_id: np.ndarray, tick: np.ndarray, offsets: tuple[int, ...]) -> np.ndarray:
    """`[N, len(offsets)]` int64: position of the same player's sample `offset` steps LATER in
    the same round (negative = earlier), -1 when that step is not stored."""
    return history_index(round_idx, player_id, tick, tuple(-int(o) for o in offsets))


def horizon_targets(
    round_idx: np.ndarray, player_id: np.ndarray, tick: np.ndarray, d_yaw: np.ndarray, d_pitch: np.ndarray, fire: np.ndarray,
    usable: np.ndarray, k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
    """Targets over the next `k` steps (the step itself and the k-1 after it).

    Returns (mean yaw change per step, mean pitch change per step, fire at any of the k
    steps, valid). The means are the summed change divided by k, in degrees, so a policy
    that predicts them and applies its prediction every step executes one step's share of
    the predicted k-step turn. `valid` needs all k steps stored for the same ego in the same
    round and `usable` (for example mask == 0) on each; other rows return zeros and False.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    n = len(tick)
    nxt = step_index(round_idx, player_id, tick, tuple(range(1, k))) if k > 1 else np.zeros((n, 0), dtype=np.int64)
    rows = np.concatenate([np.arange(n)[:, None], nxt], axis=1)  # [N, k]
    usable = np.asarray(usable).astype(bool)
    valid = (rows >= 0).all(axis=1)
    rc = np.maximum(rows, 0)
    valid &= usable[rc].all(axis=1)
    yaw = np.asarray(d_yaw, dtype=np.float64)[rc].sum(axis=1) / k
    pitch = np.asarray(d_pitch, dtype=np.float64)[rc].sum(axis=1) / k
    any_fire = np.asarray(fire).astype(bool)[rc].any(axis=1)
    return np.where(valid, yaw, 0.0), np.where(valid, pitch, 0.0), any_fire & valid, valid


def onset_flags(
    round_idx: np.ndarray, player_id: np.ndarray, tick: np.ndarray, d_yaw: np.ndarray, d_pitch: np.ndarray, fire: np.ndarray,
    hold_steps: int = 3, still_deg: float = 0.3, turn_deg: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """(turn onset, fire onset) per sample.

    Turn onset: this step's label turns the view by more than `turn_deg` (angle of the yaw and
    pitch change together) and each of the `hold_steps` steps before it turned by less than
    `still_deg`. Fire onset: fire is pressed in this step's label and released in each of the
    `hold_steps` labels before it. The earlier steps must all be stored (same ego, same
    round), so the first `hold_steps` steps of a round are never onsets.
    """
    prev = step_index(round_idx, player_id, tick, tuple(-o for o in range(1, hold_steps + 1)))
    has = (prev >= 0).all(axis=1)
    pc = np.maximum(prev, 0)
    turn = np.hypot(np.asarray(d_yaw, dtype=np.float64), np.asarray(d_pitch, dtype=np.float64))
    fire = np.asarray(fire).astype(bool)
    turn_onset = has & (turn > turn_deg) & (turn[pc] < still_deg).all(axis=1)
    fire_onset = has & fire & ~fire[pc].any(axis=1)
    return turn_onset, fire_onset


def ticks_to_next_event(
    round_idx: np.ndarray, player_id: np.ndarray, tick: np.ndarray, ev_round: np.ndarray, ev_player: np.ndarray, ev_tick: np.ndarray
) -> np.ndarray:
    """Per sample: ticks from its tick to the next event of the same player in the same round
    strictly after it; NEVER when there is none."""
    r, p, t = (np.asarray(x).astype(np.int64) for x in (round_idx, player_id, tick))
    er, ep, et = (np.asarray(x).astype(np.int64) for x in (ev_round, ev_player, ev_tick))
    out = np.full(len(t), NEVER, dtype=np.int64)
    if len(et) == 0 or len(t) == 0:
        return out

    def key(rr: np.ndarray, pp: np.ndarray, tt: np.ndarray) -> np.ndarray:
        return (((rr + (1 << 14)) << 16 | (pp & 0xFFFF)) << 32) | tt

    ek = np.sort(key(er, ep, et))
    sk = key(r, p, t)
    pos = np.searchsorted(ek, sk, side="right")
    hit = pos < len(ek)
    nxt = ek[np.minimum(pos, len(ek) - 1)]
    hit &= (nxt >> 32) == (sk >> 32)
    out[hit] = (nxt[hit] & 0xFFFFFFFF) - t[hit]
    return out


def outcome_times(
    round_idx: np.ndarray, player_id: np.ndarray, tick: np.ndarray, hurt: dict[str, np.ndarray], death: dict[str, np.ndarray],
    team_of: dict[tuple[int, int], int],
) -> dict[str, np.ndarray]:  # fmt: skip
    """Ticks from each sample to the ego's next gun damage on an enemy (`to_damage`), next gun
    kill of an enemy (`to_kill`) and own death by any cause (`to_death`), within the round.

    `hurt` and `death` are event columns (`round_idx`, `tick`, `player_id` = victim,
    `attacker_id`, `weapon_id`, and `dmg_health` for hurt); `team_of[(round, player)]` is the
    team number. Damage and kills count only against the other team, with a bullet weapon
    (no grenades, fire or knife) and with the attacker known.
    """

    def by_gun_on_enemy(e: dict[str, np.ndarray]) -> np.ndarray:
        ok = (e["attacker_id"] >= 0) & (e["attacker_id"] != e["player_id"]) & traces.is_bullet_weapon(e["weapon_id"])
        ta = np.array([team_of.get((int(r), int(a)), 0) for r, a in zip(e["round_idx"], e["attacker_id"])], dtype=np.int64)
        tv = np.array([team_of.get((int(r), int(v)), 0) for r, v in zip(e["round_idx"], e["player_id"])], dtype=np.int64)
        return ok & (ta > 0) & (tv > 0) & (ta != tv)

    h = by_gun_on_enemy(hurt) & (hurt["dmg_health"] > 0)
    k = by_gun_on_enemy(death)
    return {
        "to_damage": ticks_to_next_event(round_idx, player_id, tick, hurt["round_idx"][h], hurt["attacker_id"][h], hurt["tick"][h]),
        "to_kill": ticks_to_next_event(round_idx, player_id, tick, death["round_idx"][k], death["attacker_id"][k], death["tick"][k]),
        "to_death": ticks_to_next_event(round_idx, player_id, tick, death["round_idx"], death["player_id"], death["tick"]),
    }


def outcome_keep(times: dict[str, np.ndarray], soon_ticks: int = 96, fight_ticks: int = 192) -> np.ndarray:
    """Steps that lead to damage and belong to a fight the ego does not lose.

    Kept: the ego damages or kills an enemy with a gun within `soon_ticks` (1.5 s), and it
    does not die within `fight_ticks` (3 s) unless it gets a kill first.
    """
    success = np.minimum(times["to_damage"], times["to_kill"]) <= soon_ticks
    lost = (times["to_death"] <= fight_ticks) & (times["to_death"] < times["to_kill"])
    return success & ~lost


def round_teams(match_dir: str | Path) -> dict[tuple[int, int], int]:
    """(round, player id) -> team number (2 or 3), the team the player has most often in the round."""
    s = pq.read_table(Path(match_dir) / "states.parquet", columns=["round_idx", "player_id", "team_num"])
    r = traces._np(s["round_idx"].cast("int64"), np.int64, -1)
    p = traces._np(s["player_id"].cast("int64"), np.int64, -1)
    t = traces._np(s["team_num"].cast("int64"), np.int64, 0)
    ok = (r >= 0) & (p >= 0) & ((t == 2) | (t == 3))
    trip, count = np.unique(np.stack([r[ok], p[ok], t[ok]], axis=1), axis=0, return_counts=True)
    out: dict[tuple[int, int], int] = {}
    best: dict[tuple[int, int], int] = {}
    for (rr, pp, tt), c in zip(trip, count):
        if c > best.get((int(rr), int(pp)), 0):
            best[(int(rr), int(pp))] = int(c)
            out[(int(rr), int(pp))] = int(tt)
    return out


def outcome_index(match_dir: str | Path, round_idx: np.ndarray, player_id: np.ndarray, tick: np.ndarray) -> dict[str, np.ndarray]:
    """`outcome_times` of a match's samples, read from the match's events and states."""
    mt = traces.MatchTrace(match_dir)
    return outcome_times(round_idx, player_id, tick, mt.events_of("player_hurt"), mt.events_of("player_death"), round_teams(match_dir))


def load_outcome_index(data: str | Path, labels: str | Path, match_id: str) -> dict[str, np.ndarray]:
    """The outcome index of one shard, in the shard's sample order, cached next to the shards
    under `outcome_index/match=<id>.npz` with its (round, tick, player_id) key columns."""
    data = Path(data)
    path = data / "outcome_index" / f"match={match_id}.npz"
    with np.load(data / "shards" / f"match={match_id}.npz") as z:
        key = {"round": z["round"], "tick": z["tick"], "player_id": z["player_id"]}
    if path.is_file():
        with np.load(path) as z:
            cached = {k: z[k] for k in z.files}
        if all(np.array_equal(cached[k], v) for k, v in key.items()):
            return {k: cached[k] for k in ("to_damage", "to_kill", "to_death")}
    times = outcome_index(Path(labels) / f"match={match_id}", key["round"], key["player_id"], key["tick"])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **key, **{k: v.astype(np.int32) for k, v in times.items()})
    return times

