"""Opponents and teammates driven by policies instead of the fitted bot.

`OpponentPoolEnv` is a `FastSimVecEnv` in which every player other than the ego can be
driven from outside the Rust bot code. Per env and per episode the enemy team is one of:

- `fitted`: the simulator's scripted bot, fitted to stock CS2 bots (weak: it lands 11-20%
  of its shots);
- `scripted_v4` / `scripted_v3` / `scripted_v2` / `scripted_v1`: the scripted sim teacher (`cs2rl.sim.scripted_teacher`);
- `scripted_v4_hold`: scripted v4 that walks toward its goal for a while (a random 0 to
  `HOLD_AFTER_MAX` steps, drawn per episode) and then stands and holds the angle, so walking
  into a held angle is something a learner meets;
- `league`: a frozen earlier checkpoint of the learner, acting on each enemy's own legal
  observation (self-play). A member is either a low-level actor (`LeagueActor`) or an
  `OptionMember` from `cs2rl.sim.options`, whose choices scripted v4 executes.

With `rust_executor` every scripted player is computed in one call to the Rust core
(`scripted_actions_rust`; the same actions as the Python script) and each option-policy
league member is asked once per step for all its players (`_ask_league`).

The ego's teammates are driven by `teammates` (scripted v2 by default), the same for every
enemy kind, so two egos compared in the same seat have the same team around them.
`step` takes the ego's action only and returns the ego's observation, as the plain env does.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from cs2rl.sim.env import GF, PF, FastSimConfig, FastSimVecEnv
from cs2rl.sim.options import OptionController, OptionMember, in_view_count, in_view_counts
from cs2rl.sim.scripted_teacher import (
    MOVE_STOP,
    ScriptedTeacherConfig,
    scripted_action_for_slot,
    scripted_actions_rust,
)

HOLD_AFTER_MAX = 96  # steps (6 s)
KINDS = ("fitted", "scripted_v2", "scripted_v1", "league", "scripted_v3", "scripted_v4", "scripted_v4_hold", "scripted_v5")
# (pitch degrees [N], yaw degrees [N], buttons [N, 12]) for observations [N, D]
LeagueActor = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]


class OpponentPoolEnv(FastSimVecEnv):
    def __init__(self, cfg: FastSimConfig, shares: Mapping[str, float], *, teammates: str = "scripted_v2", seed: int = 0,
                 option_min_steps: int = 6, hold_start_share: float = 0.0, search_scenarios: tuple[str, ...] = (),
                 rust_executor: bool = False) -> None:  # fmt: skip
        super().__init__(cfg)
        if teammates not in ("fitted", "scripted_v2", "scripted_v1", "scripted_v3", "scripted_v4"):
            raise ValueError(f"teammates: {teammates}")
        self.teammates = teammates
        self.rust_executor = bool(rust_executor)
        self._rng = np.random.default_rng(seed)
        self._cfgs = {
            "scripted_v2": ScriptedTeacherConfig(aim_height=61.0, version=2),
            "scripted_v1": ScriptedTeacherConfig(aim_height=61.0),
            "scripted_v3": ScriptedTeacherConfig(aim_height=61.0, version=3),
            "scripted_v4": ScriptedTeacherConfig(aim_height=61.0, version=4),
            "scripted_v5": ScriptedTeacherConfig(aim_height=61.0, version=5),
        }
        self.league: list[LeagueActor | OptionMember] = []
        self.kind = np.zeros(self.num_envs, dtype=np.int64)
        self.member = np.zeros(self.num_envs, dtype=np.int64)
        self.hold_after = np.zeros(self.num_envs, dtype=np.int64)
        self.ctrl = OptionController(self.num_envs, self.max_players, min_steps=option_min_steps)
        # Holders that hold from the first step; and scenarios whose enemy always holds from the first step.
        self.hold_start_share = float(hold_start_share)
        names = [s.name for s in self.scenarios]
        self.search_ids = np.array([names.index(n) for n in search_scenarios], dtype=np.int64)
        self.set_shares(shares)

    def set_shares(self, shares: Mapping[str, float]) -> None:
        """Probability of each enemy kind for episodes that start from now on."""
        unknown = set(shares) - set(KINDS)
        if unknown or sum(shares.values()) <= 0:
            raise ValueError(f"opponent shares must use {KINDS} and sum to more than 0: {dict(shares)}")
        p = np.array([float(shares.get(k, 0.0)) for k in KINDS])
        self.shares = dict(zip(KINDS, (p / p.sum()).tolist()))

    def set_league(self, actors: list[LeagueActor | OptionMember]) -> None:
        self.league = list(actors)

    def _draw(self, idx: np.ndarray) -> None:
        """New enemy kind for the envs in `idx` (their episode is starting)."""
        p = np.array([self.shares[k] for k in KINDS])
        if not self.league:  # no checkpoint yet: its share goes to scripted v4
            p[KINDS.index("scripted_v4")] += p[KINDS.index("league")]
            p[KINDS.index("league")] = 0.0
        self.kind[idx] = self._rng.choice(len(KINDS), size=len(idx), p=p / p.sum())
        self.hold_after[idx] = np.where(
            self._rng.random(len(idx)) < self.hold_start_share, 0, self._rng.integers(0, HOLD_AFTER_MAX + 1, size=len(idx))
        )
        if len(self.search_ids):
            search = np.isin(self.globals[idx, GF["scenario"]].astype(np.int64), self.search_ids)
            self.kind[idx[search]] = KINDS.index("scripted_v4_hold")
            self.hold_after[idx[search]] = 0
        if self.league:
            self.member[idx] = self._rng.integers(0, len(self.league), size=len(idx))

    def reset(self, seed: int | None = None):
        out = super().reset(seed)
        self._draw(np.arange(self.num_envs))  # after the reset, so each env's scenario is known
        return out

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
        v4, hold, lg_kind = KINDS.index("scripted_v4"), KINDS.index("scripted_v4_hold"), KINDS.index("league")
        option_member = np.array([isinstance(m, OptionMember) for m in self.league], dtype=bool)
        # The scripted version that executes each league member's options (4 for low-level members, unused).
        member_version = np.array([getattr(m, "executor_version", 4) for m in self.league] or [4], dtype=np.uint8)
        step_now = self.globals[:, GF["step"]]
        counts = in_view_counts(self) if self.rust_executor and option_member.any() else None
        # Option-policy league members choose where their player is at a decision point.
        asks, executed_slots = [], []
        for j in range(1, self.max_players):
            drv = driver[:, j]
            # Players whose choices scripted v4 executes: plain v4, the holder, and option-policy league members.
            by_option = (drv == lg_kind) & (option_member[self.member] if len(option_member) else False)
            executed = (drv == v4) | (drv == hold) | by_option
            if not executed.any():
                continue
            executed_slots.append((j, by_option, executed))
            if by_option.any():
                view = counts[:, j] if counts is not None else in_view_count(self, j, self._cfgs["scripted_v4"])
                due = self.ctrl.decision_points(self, j, view)
                for k in np.flatnonzero(option_member):
                    idx = np.flatnonzero(by_option & (self.member == k) & due)
                    if len(idx):
                        asks.append((k, j, idx, self.ctrl.extras(j, due, idx)))
        self._ask_league(asks)
        if self.rust_executor:
            version = np.zeros((self.num_envs, self.max_players), dtype=np.uint8)
            opts = {"move": np.zeros(version.shape, dtype=np.int64), "hold_fire": np.zeros(version.shape, dtype=bool),
                    "target_rank": np.zeros(version.shape, dtype=np.int64)}  # fmt: skip
        for j, by_option, executed in executed_slots:
            self.ctrl.reset_slot(j, np.flatnonzero(~by_option))
            options = self.ctrl.options(j)
            options["move"][(driver[:, j] == hold) & (step_now >= self.hold_after)] = MOVE_STOP
            ver = np.full(self.num_envs, 4, dtype=np.uint8)
            ver[by_option] = member_version[self.member[by_option]]
            if self.rust_executor:
                version[executed, j] = ver[executed]
                for key in opts:
                    opts[key][:, j] = options[key]
            else:
                for v in np.unique(ver[executed]):
                    m = executed & (ver == v)
                    act = scripted_action_for_slot(self, j, ScriptedTeacherConfig(aim_height=61.0, version=int(v)), options)
                    self._d_pitch[m, j] = act["delta_pitch"][m]
                    self._d_yaw[m, j] = act["delta_yaw"][m]
                    self._buttons[m, j] = act["buttons"][m] >= 0.5
            self.ctrl.advance(j)
        executed_any = np.zeros(driver.shape, dtype=bool)
        for j, _, executed in executed_slots:
            executed_any[:, j] = executed
        for name, cfg in self._cfgs.items():
            m = (driver == KINDS.index(name)) & ~executed_any
            m[:, 0] = False
            if self.rust_executor:
                version[m] = cfg.version
                continue
            for j in np.flatnonzero(m.any(axis=0)):
                act = scripted_action_for_slot(self, j, cfg)
                self._d_pitch[m[:, j], j] = act["delta_pitch"][m[:, j]]
                self._d_yaw[m[:, j], j] = act["delta_yaw"][m[:, j]]
                self._buttons[m[:, j], j] = act["buttons"][m[:, j]] >= 0.5
        if self.rust_executor:
            scripted_actions_rust(self, version, self._d_pitch, self._d_yaw, self._buttons, opts)
        lg = driver == lg_kind
        if lg.any():
            for k, actor in enumerate(self.league):
                if isinstance(actor, OptionMember):
                    continue
                b, j = np.nonzero(lg & (self.member[:, None] == k))
                if len(b):
                    dp, dy, btn = actor(self.obs_all[b, j])
                    self._d_pitch[b, j], self._d_yaw[b, j], self._buttons[b, j] = dp, dy, btn >= 0.5
        out = super().step(action)
        done = np.flatnonzero(self.terminated | self.truncated)
        if len(done) and self.cfg.auto_reset:
            self._draw(done)
        return out

    def _ask_league(self, asks: list[tuple[int, int, np.ndarray, np.ndarray]]) -> None:
        """New options from league members, for each (member, slot, envs, policy extras).

        The Python path asks once per (slot, member) in that order. The Rust path asks each
        member once for all its slots: the same choices for a greedy member, the same
        distribution but a different order of random draws for a sampling one.
        """
        if not self.rust_executor:
            for k, j, idx, extra in asks:
                self.ctrl.choose(j, idx, *self.league[k].choose(self.obs_all[idx, j], extra))
            return
        for k in sorted({a[0] for a in asks}):
            mine = [a for a in asks if a[0] == k]
            obs = np.concatenate([self.obs_all[idx, j] for _, j, idx, _ in mine])
            m, e, t = self.league[k].choose(obs, np.concatenate([extra for *_, extra in mine]))
            at = 0
            for _, j, idx, _ in mine:
                n = len(idx)
                self.ctrl.choose(j, idx, m[at : at + n], e[at : at + n], t[at : at + n])
                at += n

    def enemy_kind_names(self) -> np.ndarray:
        return np.array(KINDS)[self.kind]


__all__ = ["GF", "KINDS", "OpponentPoolEnv"]
