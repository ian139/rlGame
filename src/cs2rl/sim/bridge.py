"""Build the simulator's observation from live game snapshots, so a sim-trained teacher can
label live states.

`LiveObsBridge` keeps one slot per live env. Each step it takes that env's
`LiveServerSnapshot` and returns the ego's observation in exactly the layout the simulator
produces, computed by the simulator's own code on its own map geometry: line of sight,
spotting, the team's last-seen memory and sound cues all follow the sim's rules, not the
game's `spotted_by_slots`.

A live snapshot cannot supply the ego's inaccuracy, aim punch or tagging slowdown, so the
bridge always runs with `obs_live_compat` on, which blanks those features. A teacher used
through the bridge must have been trained with `("sim", "obs_live_compat"): 1`.

Slot order matches the simulator's: ego first, then teammates, then enemies, each group in
ascending live slot (the live plugin assigns scenario spawns in that order too).
"""

from __future__ import annotations

from collections.abc import Sequence

import cs2rl_sim_core as _core
import numpy as np

from cs2rl.live.protocol import LiveServerSnapshot
from cs2rl.sim.assets import CollisionMesh, load_collision_mesh
from cs2rl.sim.env import OBS_MODES, PF, WEAPON_ITEM_IDS


class LiveObsBridge:
    def __init__(
        self,
        num_envs: int,
        max_players: int,
        *,
        obs_mode: str = "legal",
        collision_path: str | None = None,
        mesh: CollisionMesh | None = None,
    ) -> None:
        if obs_mode not in OBS_MODES:
            raise ValueError(f"obs_mode must be one of {OBS_MODES}, got {obs_mode!r}")
        mesh = mesh or load_collision_mesh(collision_path)
        self.num_envs, self.max_players = int(num_envs), int(max_players)
        # One placeholder scenario registers the rifles; real state comes from the snapshots.
        spawns = np.zeros((1, self.max_players, 8), dtype=np.float32)
        spawns[0, 0] = (2, 0, 0, 0, 0, 0, WEAPON_ITEM_IDS["weapon_ak47"], 100)
        spawns[0, 1] = (3, 64, 0, 0, 0, 0, WEAPON_ITEM_IDS["weapon_m4a1"], 100)
        meta = np.array([[2, 1, 2]], dtype=np.int32)
        self.core = _core.SimCore(mesh.triangles, mesh.flags, meta, spawns, self.num_envs, self.max_players, 0)
        self.core.set_param("sim", "obs_mode", float(OBS_MODES.index(obs_mode)))
        self.core.set_param("sim", "obs_live_compat", 1.0)
        self.obs_dim = int(self.core.obs_dim)
        self._players = np.zeros((self.num_envs, self.max_players, _core.PLAYER_FEATS), dtype=np.float32)
        self._meta = np.zeros((self.num_envs, 3), dtype=np.float32)
        self._obs = np.zeros((self.num_envs, self.max_players, self.obs_dim), dtype=np.float32)
        self._slots: list[list[int]] = [[] for _ in range(self.num_envs)]
        self._clip: list[dict[int, float]] = [{} for _ in range(self.num_envs)]

    def _assign_slots(self, snap: LiveServerSnapshot, ego_slot: int, participants: Sequence[int] | None = None) -> list[int]:
        """Live slots of the episode's participants in sim order; called on the first snapshot.

        `participants` limits the episode to those live slots. Pass it whenever the server
        holds living players who are not part of the scenario (the fleet leaves surplus bots
        alive at their map spawns); the default is every living player.
        """
        live = [p for p in snap.players if p.player_alive and p.team_num in (2, 3)]
        if participants is not None:
            live = [p for p in live if p.slot in set(participants) | {ego_slot}]
        ego = next((p for p in live if p.slot == ego_slot), None)
        if ego is None:
            raise ValueError(f"ego slot {ego_slot} is not alive in the episode's first snapshot")
        mates = sorted(p.slot for p in live if p.team_num == ego.team_num and p.slot != ego_slot)
        foes = sorted(p.slot for p in live if p.team_num != ego.team_num)
        order = [ego_slot, *mates, *foes]
        if len(order) > self.max_players:
            raise ValueError(f"{len(order)} live players exceed the bridge's max_players={self.max_players}")
        return order

    def observe(
        self,
        snapshots: Sequence[LiveServerSnapshot],
        ego_slots: Sequence[int],
        steps: Sequence[int],
        max_steps: Sequence[int],
        new_episode: Sequence[bool],
        participants: Sequence[Sequence[int] | None] | None = None,
    ) -> np.ndarray:
        """Ego observations `[num_envs, obs_dim]` for one snapshot per env.

        `steps[b]` is the episode step of the snapshot (0 for the reset snapshot) and
        `new_episode[b]` must be True on each episode's first snapshot, where
        `participants[b]` (the live slots that belong to the scenario) is required.
        """
        if not (len(snapshots) == len(ego_slots) == len(steps) == len(max_steps) == len(new_episode) == self.num_envs):
            raise ValueError("one snapshot, ego slot, step, step limit and episode flag per env is required")
        self._players[:] = 0.0
        for b, snap in enumerate(snapshots):
            if new_episode[b]:
                part = None if participants is None else participants[b]
                if part is None:
                    # The fleet's reset snapshot still holds the surplus bots, so guessing the
                    # participants from who is alive silently builds the wrong observation.
                    raise ValueError(f"env {b}: participants (the scenario's live slots) are required on an episode's first snapshot")
                self._slots[b] = self._assign_slots(snap, int(ego_slots[b]), part)
                self._clip[b] = {}
            if not self._slots[b]:
                raise ValueError(f"env {b}: observe called before an episode's first snapshot")
            by_slot = {p.slot: p for p in snap.players}
            for i, slot in enumerate(self._slots[b]):
                p = by_slot.get(slot)
                row = self._players[b, i]
                row[PF["active"]] = 1.0
                if p is None:
                    continue  # left the server: stays in its slot, dead
                prev_clip = self._clip[b].get(slot, p.ammo_clip)
                self._clip[b][slot] = p.ammo_clip
                row[PF["team"]] = p.team_num
                row[PF["alive"]] = float(p.player_alive)
                row[PF["health"]] = p.health
                row[PF["armor"]] = p.armor_value
                row[PF["helmet"]] = float(p.has_helmet)
                row[PF["pos"] : PF["pos"] + 3] = (p.pos_x, p.pos_y, p.pos_z)
                row[PF["vel"] : PF["vel"] + 3] = (p.vel_x, p.vel_y, p.vel_z)
                row[PF["pitch"]] = p.pitch
                row[PF["yaw"]] = p.yaw
                row[PF["grounded"]] = float(p.grounded)
                row[PF["duck"]] = p.duck_amount
                row[PF["weapon"]] = p.active_weapon_id
                row[PF["clip"]] = p.ammo_clip
                row[PF["reserve"]] = p.ammo_reserve
                row[PF["reloading"]] = float(p.is_reloading)
                row[PF["shots_fired"]] = max(0.0, prev_clip - p.ammo_clip)
            self._meta[b] = (int(steps[b]), int(max_steps[b]), float(bool(new_episode[b])))
        self.core.observe_external(self._players, self._meta, self._obs)
        return self._obs[:, 0].copy()

    def observe_subset(
        self,
        env_indices: Sequence[int],
        snapshots: Sequence[LiveServerSnapshot],
        ego_slots: Sequence[int],
        steps: Sequence[int],
        max_steps: Sequence[int],
        new_episode: Sequence[bool],
        participants: Sequence[Sequence[int] | None] | None = None,
    ) -> np.ndarray:
        """`observe` for only some env slots (live envs step at different times).

        Returns `[len(env_indices), obs_dim]`. Slots not listed keep their episode memory: the
        core is re-run on their previous state with the same step and no reset.
        """
        if len(set(env_indices)) != len(env_indices):
            raise ValueError("env_indices must be distinct")
        keep_players = self._players.copy()
        keep_meta = self._meta.copy()
        keep_meta[:, 2] = 0.0  # never clear memory for a slot that is not being stepped
        for k, b in enumerate(env_indices):
            snap = snapshots[k]
            if new_episode[k]:
                part = None if participants is None else participants[k]
                if part is None:
                    raise ValueError(f"env {b}: participants (the scenario's live slots) are required on an episode's first snapshot")
                self._slots[b] = self._assign_slots(snap, int(ego_slots[k]), part)
                self._clip[b] = {}
            if not self._slots[b]:
                raise ValueError(f"env {b}: observe called before an episode's first snapshot")
            keep_players[b] = 0.0
            self._fill_row(b, snap, keep_players)
            keep_meta[b] = (int(steps[k]), int(max_steps[k]), float(bool(new_episode[k])))
        self._players[:] = keep_players
        self._meta[:] = keep_meta
        self.core.observe_external(self._players, self._meta, self._obs)
        return self._obs[list(env_indices), 0].copy()

    def _fill_row(self, b: int, snap: LiveServerSnapshot, players: np.ndarray) -> None:
        by_slot = {p.slot: p for p in snap.players}
        for i, slot in enumerate(self._slots[b]):
            p = by_slot.get(slot)
            row = players[b, i]
            row[PF["active"]] = 1.0
            if p is None:
                continue
            prev_clip = self._clip[b].get(slot, p.ammo_clip)
            self._clip[b][slot] = p.ammo_clip
            row[PF["team"]] = p.team_num
            row[PF["alive"]] = float(p.player_alive)
            row[PF["health"]] = p.health
            row[PF["armor"]] = p.armor_value
            row[PF["helmet"]] = float(p.has_helmet)
            row[PF["pos"] : PF["pos"] + 3] = (p.pos_x, p.pos_y, p.pos_z)
            row[PF["vel"] : PF["vel"] + 3] = (p.vel_x, p.vel_y, p.vel_z)
            row[PF["pitch"]] = p.pitch
            row[PF["yaw"]] = p.yaw
            row[PF["grounded"]] = float(p.grounded)
            row[PF["duck"]] = p.duck_amount
            row[PF["weapon"]] = p.active_weapon_id
            row[PF["clip"]] = p.ammo_clip
            row[PF["reserve"]] = p.ammo_reserve
            row[PF["reloading"]] = float(p.is_reloading)
            row[PF["shots_fired"]] = max(0.0, prev_clip - p.ammo_clip)
