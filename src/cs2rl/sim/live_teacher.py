"""A sim-trained teacher acting on live game snapshots (for live evaluation and labelling).

`SimTeacherPolicy` wraps a checkpoint from `scripts/train_sim_teacher.py` and the
`LiveObsBridge`. Per live env it takes the current `LiveServerSnapshot` and returns the
action dict the live env executes (`pitch_bin`, `yaw_bin`, 12 `buttons`, `weapon_class`),
decoded greedily.

    policy = SimTeacherPolicy("runs/.../latest.pt", num_envs=len(vec_env.envs))
    policy.start_episode(w, scenario)            # after each env reset
    action = policy.act(w, snapshot, ego_slot)   # every step, before apply_action_only

The scenario's players are found on the episode's first snapshot as the living players
standing on the scenario's spawn points: the fleet's reset snapshot still holds the surplus
bots, which must not take observation slots.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from cs2rl.live.protocol import LiveServerSnapshot
from cs2rl.sim.bridge import LiveObsBridge
from cs2rl.sim.fingerprint import compute_fingerprint, describe, fingerprint_mismatch

TRAINABLE_BUTTONS = (0, 1, 2, 3, 4, 5, 6, 7, 9)  # as scripts/train_sim_teacher.py
SPAWN_MATCH_RADIUS = 48.0


class _TeacherNet(nn.Module):
    """Actor part of `train_sim_teacher.TeacherPolicy` (same parameter names)."""

    def __init__(self, obs_dim: int, hidden: int) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh()
        )
        self.pitch = nn.Linear(hidden, 65)
        self.yaw = nn.Linear(hidden, 65)
        self.buttons = nn.Linear(hidden, len(TRAINABLE_BUTTONS))


def scenario_participants(snapshot: LiveServerSnapshot, scenario: Any, ego_slot: int) -> list[int]:
    """Live slots of the players standing on the scenario's spawn points (plus the ego)."""
    spawns = np.array([sp.pos[:2] for sp in scenario.spawns], dtype=np.float64)
    out = [int(ego_slot)]
    for p in snapshot.players:
        if p.slot == ego_slot or not p.player_alive or p.team_num not in (2, 3):
            continue
        if np.min(np.hypot(spawns[:, 0] - p.pos_x, spawns[:, 1] - p.pos_y)) <= SPAWN_MATCH_RADIUS:
            out.append(int(p.slot))
    return out


class SimTeacherPolicy:
    def __init__(
        self,
        checkpoint: str | Path,
        num_envs: int,
        *,
        max_players: int | None = None,
        obs_mode: str = "legal",
        allow_unverified: bool = False,
    ) -> None:
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        obs_dim = int(ckpt["obs_dim"])
        # Observation = 24 own + 20 per other player + 48 sound features.
        inferred = (obs_dim - 24 - 48) // 20 + 1
        self.max_players = int(max_players or inferred)
        self.bridge = LiveObsBridge(num_envs, self.max_players, obs_mode=obs_mode)
        if self.bridge.obs_dim != obs_dim:
            raise ValueError(f"checkpoint expects obs_dim {obs_dim}; a {self.max_players}-player bridge gives {self.bridge.obs_dim}")
        state = {k: v for k, v in ckpt["policy"].items() if k.split(".")[0] in ("trunk", "pitch", "yaw", "buttons")}
        self.net = _TeacherNet(obs_dim, state["trunk.0.weight"].shape[0])
        self.net.load_state_dict(state)
        self.net.eval()
        # The observation this install builds must be the one the teacher was trained on.
        saved = ckpt.get("obs_fingerprint")
        if saved is None:
            if not allow_unverified:
                raise ValueError(
                    f"{checkpoint} carries no observation fingerprint; stamp it on the install it was trained with "
                    "(python -m cs2rl.sim.fingerprint --stamp <ckpt>) or pass allow_unverified=True"
                )
            self.fingerprint = None
        else:
            current = compute_fingerprint(self.max_players, obs_mode, True, mesh=None)
            problem = fingerprint_mismatch(saved, current)
            if problem is not None:
                raise ValueError(
                    f"{checkpoint} was trained with a different observation than this install builds ({problem}). "
                    "Use the simulator code, Rust build and collision mesh it was trained with."
                )
            self.fingerprint = describe(current)
        self.num_envs = int(num_envs)
        self._scenario: list[Any] = [None] * self.num_envs
        self._step = [0] * self.num_envs
        self._new = [True] * self.num_envs

    def start_episode(self, env_idx: int, scenario: Any) -> None:
        """Call after env `env_idx` was reset onto `scenario` (a `CombatScenario`)."""
        if len(scenario.spawns) > self.max_players:
            raise ValueError(f"{scenario.name} has {len(scenario.spawns)} players; this teacher handles {self.max_players}")
        self._scenario[env_idx] = scenario
        self._step[env_idx] = 0
        self._new[env_idx] = True

    def act(self, env_idx: int, snapshot: LiveServerSnapshot, ego_slot: int) -> dict[str, Any]:
        """Greedy action for one env's snapshot, in the live env's action format."""
        return self.act_batch({env_idx: (snapshot, ego_slot)})[env_idx]

    def act_batch(self, requests: dict[int, tuple[LiveServerSnapshot, int]]) -> dict[int, dict[str, Any]]:
        """Greedy actions for several envs at once: `{env_idx: (snapshot, ego_slot)}`."""
        for w in requests:
            if self._scenario[w] is None:
                raise ValueError(f"env {w}: start_episode was not called")
        active = sorted(requests)
        new = [self._new[w] for w in active]
        parts = [
            scenario_participants(requests[w][0], self._scenario[w], int(requests[w][1])) if self._new[w] else None
            for w in active
        ]
        obs = self.bridge.observe_subset(
            active,
            [requests[w][0] for w in active],
            [int(requests[w][1]) for w in active],
            [self._step[w] for w in active],
            [int(self._scenario[w].max_steps) for w in active],
            new,
            parts,
        )
        with torch.no_grad():
            h = self.net.trunk(torch.from_numpy(obs))
            pitch = self.net.pitch(h).argmax(-1).numpy()
            yaw = self.net.yaw(h).argmax(-1).numpy()
            btn = (self.net.buttons(h) > 0).numpy()
        out: dict[int, dict[str, Any]] = {}
        for k, w in enumerate(active):
            buttons = np.zeros(12, dtype=np.float32)
            buttons[list(TRAINABLE_BUTTONS)] = btn[k]
            out[w] = {"pitch_bin": int(pitch[k]), "yaw_bin": int(yaw[k]), "buttons": buttons, "weapon_class": 0}
            self._step[w] += 1
            self._new[w] = False
        return out


class ScriptedSimTeacherPolicy:
    """The scripted sim teacher (`cs2rl.sim.scripted_teacher`) acting on live snapshots.

    Same interface as `SimTeacherPolicy`. It is the control for a live trial: no learned
    policy, only the bridge's state conversion, the simulator's line-of-sight rule, the walk
    graph and the action encoding. Walks toward the nearest living enemy along the walk graph
    when none is in its own line of sight (privileged, like the live scripted teacher), else
    stops, turns toward the head and fires when on target.

    `version=1` is the control pinned for the first live trial. `version=2` is the teacher
    with human-shaped view movement (see `cs2rl.sim.scripted_teacher`).
    """

    def __init__(self, num_envs: int, *, max_players: int = 6, aim_height: float = 61.0, version: int = 1) -> None:
        from cs2rl.models.action_space import ActionSpace
        from cs2rl.sim.nav import get_navigator
        from cs2rl.sim.scripted_teacher import ScriptedTeacherConfig

        self.max_players = int(max_players)
        self.num_envs = int(num_envs)
        self.bridge = LiveObsBridge(num_envs, self.max_players, obs_mode="legal")
        self.nav = get_navigator()
        self.space = ActionSpace()
        self.cfg = ScriptedTeacherConfig(aim_height=aim_height, version=version)
        self._scenario: list[Any] = [None] * self.num_envs
        self._step = [0] * self.num_envs
        self._new = [True] * self.num_envs
        self._masks = np.zeros((self.num_envs, self.max_players, 2), dtype=np.int32)

    start_episode = SimTeacherPolicy.start_episode
    act = SimTeacherPolicy.act

    def act_batch(self, requests: dict[int, tuple[LiveServerSnapshot, int]]) -> dict[int, dict[str, Any]]:
        from cs2rl.sim.env import PF
        from cs2rl.sim.scripted_teacher import scripted_action_arrays

        for w in requests:
            if self._scenario[w] is None:
                raise ValueError(f"env {w}: start_episode was not called")
        active = sorted(requests)
        parts = [
            scenario_participants(requests[w][0], self._scenario[w], int(requests[w][1])) if self._new[w] else None
            for w in active
        ]
        self.bridge.observe_subset(
            active,
            [requests[w][0] for w in active],
            [int(requests[w][1]) for w in active],
            [self._step[w] for w in active],
            [int(self._scenario[w].max_steps) for w in active],
            [self._new[w] for w in active],
            parts,
        )
        self.bridge.core.visibility_masks(self._masks)
        players = self.bridge._players[active]
        los = self._masks[active, 0, 0].astype(np.int64)
        waypoint = players[:, 0, PF["pos"] : PF["pos"] + 3].copy()
        v2 = self.cfg.version >= 2
        look = aim = None
        if v2:
            look = waypoint.copy()
            every = np.zeros((self.num_envs, self.max_players, 3), dtype=np.float32)
            self.bridge.core.ego_aim_points(every, self.cfg.aim_first)
            aim = every[active]
        for k in range(len(active)):
            me = players[k, 0]
            foes = (players[k, :, PF["alive"]] > 0) & (players[k, :, PF["active"]] > 0) & (players[k, :, PF["team"]] != me[PF["team"]])
            if not foes.any():
                continue
            pos = players[k, :, PF["pos"] : PF["pos"] + 3]
            j = int(np.where(foes, np.linalg.norm(pos - pos[0], axis=1), np.inf).argmin())
            goal = tuple(float(v) for v in pos[j])
            if v2:
                route = self.nav.route(tuple(float(v) for v in pos[0]), goal, 3)
                waypoint[k], look[k] = route if route is not None else (goal, goal)
                continue
            w = self.nav.waypoint(tuple(float(v) for v in pos[0]), goal, 3)
            waypoint[k] = w if w is not None else goal  # off the graph: straight at the enemy
        act = scripted_action_arrays(players, los, waypoint, self.cfg, look, aim)
        out: dict[int, dict[str, Any]] = {}
        for k, w in enumerate(active):
            out[w] = {
                "pitch_bin": int(self.space.quantize_pitch(act["delta_pitch"][k : k + 1])[0]),
                "yaw_bin": int(self.space.quantize_yaw(act["delta_yaw"][k : k + 1])[0]),
                "buttons": act["buttons"][k].astype(np.float32),
                "weapon_class": 0,
            }
            self._step[w] += 1
            self._new[w] = False
        return out


class HybridSimTeacherPolicy:
    """The hybrid labeller on live snapshots: the learned teacher in fights, scripted version 2 otherwise.

    Same interface as `SimTeacherPolicy`. The switch is `cs2rl.sim.scripted_teacher.HybridSwitch`:
    learned while an enemy is in the ego's field of view and for a second after, scripted
    (walking the path with a human-shaped view) the rest of the time.
    """

    def __init__(self, checkpoint: str | Path, num_envs: int, *, hold_steps: int = 16, allow_unverified: bool = False) -> None:
        from cs2rl.sim.scripted_teacher import HybridSwitch

        self.learned = SimTeacherPolicy(checkpoint, num_envs, allow_unverified=allow_unverified)
        self.scripted = ScriptedSimTeacherPolicy(num_envs, max_players=self.learned.max_players, version=2)
        self.switch = HybridSwitch(num_envs, hold_steps)
        self.fingerprint = self.learned.fingerprint
        self.max_players = self.learned.max_players
        self.num_envs = int(num_envs)

    def start_episode(self, env_idx: int, scenario: Any) -> None:
        self.learned.start_episode(env_idx, scenario)
        self.scripted.start_episode(env_idx, scenario)

    act = SimTeacherPolicy.act

    def act_batch(self, requests: dict[int, tuple[LiveServerSnapshot, int]]) -> dict[int, dict[str, Any]]:
        from cs2rl.sim.scripted_teacher import enemies_in_view

        active = sorted(requests)
        new = np.array([self.scripted._new[w] for w in active])
        learned = self.learned.act_batch(requests)
        scripted = self.scripted.act_batch(requests)
        # The scripted policy's bridge now holds these envs' players and line-of-sight masks.
        in_view = enemies_in_view(self.scripted.bridge._players[active], self.scripted._masks[active, 0, 0], self.scripted.cfg).any(axis=1)
        use = self.switch.update(in_view, new, np.array(active))
        return {w: (learned[w] if use[k] else scripted[w]) for k, w in enumerate(active)}
