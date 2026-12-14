"""Live glue for eyes + brain (stage 5): build the sim's schema-7 observation from a live
snapshot (the game vector) plus the perception model's detections.

The Rust core's `observe_detections` does the projection, association, perceived-this-step flags,
aim hint and memory, by the same code the sim trains through (`docs/sim_live_interface.md`). This
module only turns a `LiveServerSnapshot` into its input arrays:

- `players`: ego and teammates from the game (radar/HUD); enemies keep only team and alive, plus
  their position when the radar shows them (`spotted`), never otherwise.
- the ego's view angles are the angles the frame was rendered with (`render_angles`), since the
  detections are offsets from that view; by default the snapshot's own angles.
- `spotted` `[B, P]` uint32: per sim slot, the sim slots that spot it (from `spotted_by_slots`),
  all zero when the radar is off.
- `bomb` `[B, 8]`: state, carrier sim slot, position, site (1 A, 2 B), seconds since the plant,
  CT knows the bomb position (0 until a bomb detector exists: a CT sees it only by sight).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import cs2rl_sim_core as _core
import numpy as np

from cs2rl.live.protocol import LiveServerSnapshot
from cs2rl.live.scenarios import CombatScenario
from cs2rl.sim.bridge import LiveObsBridge
from cs2rl.sim.env import PF, TEAM_NUM, WEAPON_ITEM_IDS

# Enemy row features the glue may fill without perception: who is in the slot and whether it lives.
_ENEMY_KEEP = ("active", "team", "alive")


class PerceivedObsBridge(LiveObsBridge):
    """`LiveObsBridge` in the sim's perceive mode (schema 7).

    `params` are the brain's own sim parameters (`(section, key) -> value`, as in its training
    config: e.g. the nav and aim hints), so the observation is built exactly as in training.
    `perc_los_frac` drops a detection whose line from the eye is blocked before that fraction of its
    estimated distance (Sim thread, 2026-12-12: phantom detections otherwise enter enemy memory and the
    brain chases them; 0.6 leaves room for distance error and drops no real enemy).
    `perc_track_hold` (seconds) keeps an enemy in the executor's targets and the option re-decision
    trigger after its last detection, so runs of perception misses do not drop the target on every
    blink (Sim thread, 2026-12-12). It acts through the core's perceived picture (`scripted_actions`,
    `in_view_counts`); an executor built outside the core needs the same hold.
    `perc_mate_deg` drops a detection that sits on a teammate's body (within that angle, at least
    the body's half-width, and at a distance within `perc_mate_dist_tol` of the teammate's): live
    perception false alarms on teammates run ~14x the dataset rate (Data thread, 2026-12-12), and
    teammate positions are legal radar / HUD information. Same code as the sim (`on_teammate` in the
    core's shared pipeline).
    `obs_bomb` adds the 14-feature bomb block (bomb-rules brains such as bp1, `objective` 14; Sim thread,
    2026-12-14); in elimination-only scenarios pass bomb state 0 and the block carries only the round clock.
    """

    def __init__(
        self,
        num_envs: int,
        max_players: int,
        *,
        params: Mapping[tuple[str, str], float] | None = None,
        radar: bool = True,
        conf_min: float = 0.5,
        perc_los_frac: float = 0.6,
        perc_track_hold: float = 0.4,
        perc_mate_deg: float = 1.5,
        perc_mate_dist_tol: float = 0.5,
        obs_bomb: bool = False,
        **kw,
    ) -> None:
        super().__init__(num_envs, max_players, **kw)
        for (section, key), value in (params or {}).items():
            self.core.set_param(section, key, float(value))
        self.core.set_param("sim", "obs_live_compat", 1.0)
        self.core.set_param("sim", "perceive", 1.0)
        self.core.set_param("sim", "perc_los_frac", float(perc_los_frac))
        self.core.set_param("sim", "perc_track_hold", float(perc_track_hold))
        self.core.set_param("sim", "perc_mate_deg", float(perc_mate_deg))
        self.core.set_param("sim", "perc_mate_dist_tol", float(perc_mate_dist_tol))
        self.core.set_param("sim", "obs_bomb", 1.0 if obs_bomb else 0.0)
        self.obs_dim = int(self.core.obs_dim)
        self._obs = np.zeros((self.num_envs, self.max_players, self.obs_dim), dtype=np.float32)
        self.radar = bool(radar)
        self.conf_min = float(conf_min)
        # Plugin plant / defuse progress is a 0-1 fraction; the core reads seconds (PF["bomb_progress"]).
        self._plant_s = float(self.core.get_param("sim", "plant_time"))
        self._defuse_s = float(self.core.get_param("sim", "defuse_time"))
        self._defuse_kit_s = float(self.core.get_param("sim", "defuse_time_kit"))

    def observe_perceived(
        self,
        snapshots: Sequence[LiveServerSnapshot],
        ego_slots: Sequence[int],
        steps: Sequence[int],
        max_steps: Sequence[int],
        new_episode: Sequence[bool],
        detections: np.ndarray,
        *,
        participants: Sequence[Sequence[int] | None] | None = None,
        scenarios: Sequence[CombatScenario | None] | None = None,
        render_angles: np.ndarray | None = None,
    ) -> np.ndarray:
        """Ego observations `[num_envs, obs_dim]`.

        `detections` is float32 `[num_envs, MAX_DETS, 5]`: yaw offset (deg, + left), pitch offset
        (deg, + down) of each detection's aim point from the crosshair, distance (u), height (u),
        confidence; NaN rows are empty. `render_angles` `[num_envs, 2]` (pitch, yaw) replaces the
        ego's view angles when given. On an episode's first snapshot `participants[b]` and
        `scenarios[b]` (the live scenario being played) are required: the core's nav hint falls back
        to the scenario's spawns.
        """
        b_n = self.num_envs
        dets = np.ascontiguousarray(detections, dtype=np.float32)
        if dets.shape != (b_n, _core.MAX_DETS, 5):
            raise ValueError(f"detections must be [{b_n}, {_core.MAX_DETS}, 5], got {dets.shape}")
        if not (len(snapshots) == len(ego_slots) == len(steps) == len(max_steps) == len(new_episode) == b_n):
            raise ValueError("one snapshot, ego slot, step, step limit and episode flag per env is required")
        self._players[:] = 0.0
        spotted = np.zeros((b_n, self.max_players), dtype=np.uint32)
        bomb = np.zeros((b_n, 8), dtype=np.float32)
        keep = [PF[k] for k in _ENEMY_KEEP]
        for b, snap in enumerate(snapshots):
            if new_episode[b]:
                part = None if participants is None else participants[b]
                if part is None:
                    raise ValueError(f"env {b}: participants (the scenario's live slots) are required on an episode's first snapshot")
                sc = None if scenarios is None else scenarios[b]
                if sc is None:
                    raise ValueError(f"env {b}: the episode's scenario is required on its first snapshot")
                self._slots[b] = self._assign_slots(snap, int(ego_slots[b]), part)
                self._clip[b] = {}
                team, max_st, rows, carrier = episode_spawn_rows(sc)
                self.core.set_episode_scenario(b, team, max_st, rows, carrier=carrier)
            if not self._slots[b]:
                raise ValueError(f"env {b}: observe called before an episode's first snapshot")
            self._fill_row(b, snap, self._players)
            slots = self._slots[b]
            sim_of = {live: i for i, live in enumerate(slots)}
            by_slot = {p.slot: p for p in snap.players}
            for i, live in enumerate(slots):
                p = by_slot.get(live)
                if p is not None:
                    self._players[b, i, PF["bomb_progress"]] = self._progress_seconds(p)
            ego_team = self._players[b, 0, PF["team"]]
            for i, live in enumerate(slots):
                row = self._players[b, i]
                if i == 0 or row[PF["team"]] == ego_team:
                    continue
                p = by_slot.get(live)
                mask = 0
                if self.radar and p is not None:
                    for s in p.spotted_by_slots:
                        j = sim_of.get(int(s))
                        if j is not None and self._players[b, j, PF["team"]] == ego_team:
                            mask |= 1 << j
                spotted[b, i] = mask
                if mask == 0:
                    saved = row[keep].copy()
                    row[:] = 0.0
                    row[keep] = saved
            if render_angles is not None:
                self._players[b, 0, PF["pitch"]] = float(render_angles[b, 0])
                self._players[b, 0, PF["yaw"]] = float(render_angles[b, 1])
            bomb[b] = self._bomb_row(snap, sim_of)
            self._meta[b] = (int(steps[b]), int(max_steps[b]), float(bool(new_episode[b])))
        self.core.observe_detections(self._players, self._meta, dets, spotted, bomb, self._obs, conf_min=self.conf_min)
        return self._obs[:, 0].copy()

    def _progress_seconds(self, p) -> float:
        """Seconds of the plant or defuse this player has in progress (0 when none)."""
        if p.plant_progress > 0.0:
            return float(p.plant_progress) * self._plant_s
        if p.defuse_progress > 0.0:
            return float(p.defuse_progress) * (self._defuse_kit_s if p.has_defuser else self._defuse_s)
        return 0.0

    @staticmethod
    def _bomb_row(snap: LiveServerSnapshot, sim_of: dict[int, int]) -> np.ndarray:
        row = np.zeros(8, dtype=np.float32)
        state = int(snap.bomb_state)
        row[0] = state
        row[1] = sim_of.get(int(snap.bomb_carrier_slot), -1)
        row[2:5] = snap.bomb_pos
        site = str(snap.bomb_site).upper()
        row[5] = 1.0 if site.startswith("A") else (2.0 if site.startswith("B") else 0.0)
        row[6] = float(snap.time_since_plant_sec) if state == 3 else 0.0
        row[7] = 0.0  # CT knows the bomb position only by sight: no bomb detector yet
        return row


def episode_spawn_rows(sc: CombatScenario) -> tuple[int, int, np.ndarray, int]:
    """`(ego team, step limit, spawn rows [n, 8], bomb carrier slot)` for `set_episode_scenario`.

    Rows follow the bridge's slot order (ego = its team's first spawn, then its teammates, then the
    enemies, each in listed order), in the core's layout: team, x, y, z, yaw, pitch, weapon item
    id, health. The carrier is the slot of the spawn with the bomb, else -1.
    """
    ego_idx = next(i for i, sp in enumerate(sc.spawns) if sp.team == sc.ego_team)
    mates = [sp for i, sp in enumerate(sc.spawns) if i != ego_idx and sp.team == sc.ego_team]
    foes = [sp for sp in sc.spawns if sp.team != sc.ego_team]
    order = [sc.spawns[ego_idx], *mates, *foes]
    rows = np.array(
        [
            (TEAM_NUM[sp.team], *sp.pos, sp.yaw, sp.pitch, WEAPON_ITEM_IDS[sp.weapon or "weapon_ak47"], sp.health)
            for sp in order
        ],
        dtype=np.float32,
    )
    carrier = next((i for i, sp in enumerate(order) if sp.has_bomb), -1)
    return TEAM_NUM[sc.ego_team], int(sc.max_steps), rows, carrier
