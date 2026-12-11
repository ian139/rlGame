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
from cs2rl.sim.bridge import LiveObsBridge
from cs2rl.sim.env import PF

# Enemy row features the glue may fill without perception: who is in the slot and whether it lives.
_ENEMY_KEEP = ("active", "team", "alive")


class PerceivedObsBridge(LiveObsBridge):
    """`LiveObsBridge` in the sim's perceive mode (schema 7).

    `params` are the brain's own sim parameters (`(section, key) -> value`, as in its training
    config: e.g. the nav and aim hints), so the observation is built exactly as in training.
    """

    def __init__(
        self,
        num_envs: int,
        max_players: int,
        *,
        params: Mapping[tuple[str, str], float] | None = None,
        radar: bool = True,
        conf_min: float = 0.5,
        **kw,
    ) -> None:
        super().__init__(num_envs, max_players, **kw)
        for (section, key), value in (params or {}).items():
            self.core.set_param(section, key, float(value))
        self.core.set_param("sim", "obs_live_compat", 1.0)
        self.core.set_param("sim", "perceive", 1.0)
        self.obs_dim = int(self.core.obs_dim)
        self._obs = np.zeros((self.num_envs, self.max_players, self.obs_dim), dtype=np.float32)
        self.radar = bool(radar)
        self.conf_min = float(conf_min)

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
        render_angles: np.ndarray | None = None,
    ) -> np.ndarray:
        """Ego observations `[num_envs, obs_dim]`.

        `detections` is float32 `[num_envs, MAX_DETS, 5]`: yaw offset (deg, + left), pitch offset
        (deg, + down) of each detection's aim point from the crosshair, distance (u), height (u),
        confidence; NaN rows are empty. `render_angles` `[num_envs, 2]` (pitch, yaw) replaces the
        ego's view angles when given.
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
                self._slots[b] = self._assign_slots(snap, int(ego_slots[b]), part)
                self._clip[b] = {}
            if not self._slots[b]:
                raise ValueError(f"env {b}: observe called before an episode's first snapshot")
            self._fill_row(b, snap, self._players)
            slots = self._slots[b]
            sim_of = {live: i for i, live in enumerate(slots)}
            by_slot = {p.slot: p for p in snap.players}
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
