"""Opponents and teammates driven by policies instead of the fitted bot.

`OpponentPoolEnv` is a `FastSimVecEnv` in which every player other than the ego can be
driven from outside the Rust bot code. Per env and per episode the enemy team is one of:

- `fitted`: the simulator's scripted bot, fitted to stock CS2 bots (weak: it lands 11-20%
  of its shots);
- `scripted_v4` / `scripted_v3` / `scripted_v2` / `scripted_v1`: the scripted sim teacher (`cs2rl.sim.scripted_teacher`);
- `league`: a frozen earlier checkpoint of the learner, acting greedily on each enemy's own
  legal observation (self-play).

The ego's teammates are driven by `teammates` (scripted v2 by default), the same for every
enemy kind, so two egos compared in the same seat have the same team around them.
`step` takes the ego's action only and returns the ego's observation, as the plain env does.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from cs2rl.sim.env import GF, PF, FastSimConfig, FastSimVecEnv
from cs2rl.sim.scripted_teacher import ScriptedTeacherConfig, scripted_action_for_slot

KINDS = ("fitted", "scripted_v2", "scripted_v1", "league", "scripted_v3", "scripted_v4")
# (pitch degrees [N], yaw degrees [N], buttons [N, 12]) for observations [N, D]
LeagueActor = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]


class OpponentPoolEnv(FastSimVecEnv):
    def __init__(self, cfg: FastSimConfig, shares: Mapping[str, float], *, teammates: str = "scripted_v2", seed: int = 0) -> None:
        super().__init__(cfg)
        if teammates not in ("fitted", "scripted_v2", "scripted_v1", "scripted_v3", "scripted_v4"):
            raise ValueError(f"teammates: {teammates}")
        self.teammates = teammates
        self._rng = np.random.default_rng(seed)
        self._cfgs = {
            "scripted_v2": ScriptedTeacherConfig(aim_height=61.0, version=2),
            "scripted_v1": ScriptedTeacherConfig(aim_height=61.0),
            "scripted_v3": ScriptedTeacherConfig(aim_height=61.0, version=3),
            "scripted_v4": ScriptedTeacherConfig(aim_height=61.0, version=4),
        }
        self.league: list[LeagueActor] = []
        self.kind = np.zeros(self.num_envs, dtype=np.int64)
        self.member = np.zeros(self.num_envs, dtype=np.int64)
        self.set_shares(shares)

    def set_shares(self, shares: Mapping[str, float]) -> None:
        """Probability of each enemy kind for episodes that start from now on."""
        unknown = set(shares) - set(KINDS)
        if unknown or sum(shares.values()) <= 0:
            raise ValueError(f"opponent shares must use {KINDS} and sum to more than 0: {dict(shares)}")
        p = np.array([float(shares.get(k, 0.0)) for k in KINDS])
        self.shares = dict(zip(KINDS, (p / p.sum()).tolist()))

    def set_league(self, actors: list[LeagueActor]) -> None:
        self.league = list(actors)

    def _draw(self, idx: np.ndarray) -> None:
        """New enemy kind for the envs in `idx` (their episode is starting)."""
        p = np.array([self.shares[k] for k in KINDS])
        if not self.league:  # no checkpoint yet: its share goes to scripted v2
            p[KINDS.index("scripted_v2")] += p[KINDS.index("league")]
            p[KINDS.index("league")] = 0.0
        self.kind[idx] = self._rng.choice(len(KINDS), size=len(idx), p=p / p.sum())
        if self.league:
            self.member[idx] = self._rng.integers(0, len(self.league), size=len(idx))

    def reset(self, seed: int | None = None):
        self._draw(np.arange(self.num_envs))
        return super().reset(seed)

    def step(self, action: Mapping[str, Any]):
        if np.asarray(action["buttons"]).ndim != 2:
            raise ValueError("OpponentPoolEnv takes the ego's action only")
        players = self.players
        team = players[:, :, PF["team"]]
        active = players[:, :, PF["active"]] > 0
        mate = active & (team == team[:, :1])
        mate[:, 0] = False
        enemy = active & ~mate
        enemy[:, 0] = False
        # Who drives each slot this step: an index into KINDS, or -1 for the fitted bot / the ego.
        driver = np.full((self.num_envs, self.max_players), -1, dtype=np.int64)
        driver[enemy] = np.broadcast_to(self.kind[:, None], enemy.shape)[enemy]
        if self.teammates != "fitted":
            driver[mate] = KINDS.index(self.teammates)
        driver[driver == KINDS.index("fitted")] = -1
        self.controlled[:] = driver >= 0
        self.controlled[:, 0] = 1
        for j in range(1, self.max_players):
            for name, cfg in self._cfgs.items():
                m = driver[:, j] == KINDS.index(name)
                if m.any():
                    act = scripted_action_for_slot(self, j, cfg)
                    self._d_pitch[m, j] = act["delta_pitch"][m]
                    self._d_yaw[m, j] = act["delta_yaw"][m]
                    self._buttons[m, j] = act["buttons"][m] >= 0.5
        lg = driver == KINDS.index("league")
        if lg.any():
            for k, actor in enumerate(self.league):
                b, j = np.nonzero(lg & (self.member[:, None] == k))
                if len(b):
                    dp, dy, btn = actor(self.obs_all[b, j])
                    self._d_pitch[b, j], self._d_yaw[b, j], self._buttons[b, j] = dp, dy, btn >= 0.5
        out = super().step(action)
        done = np.flatnonzero(self.terminated | self.truncated)
        if len(done) and self.cfg.auto_reset:
            self._draw(done)
        return out

    def enemy_kind_names(self) -> np.ndarray:
        return np.array(KINDS)[self.kind]


__all__ = ["GF", "KINDS", "OpponentPoolEnv"]
