"""Split control: a learned policy chooses what to do, the scripted teacher executes it.

Each player driven this way has an *option*, three choices that stay in force for a while:

- `move`: the script's own movement (follow the path to the legal goal, stop to fight), stand
  still, side-step left or right, or back off along the path (`MOVE_*` in
  `cs2rl.sim.scripted_teacher`);
- `engage`: fire by the script's rule, or hold fire;
- `target`: the nearest enemy in the player's own view, or the second nearest when there is
  one. An enemy that is not in view can never be chosen.

The script (version 4) turns the option into keys and view turns every step: it aims, applies
its fire rule and gates, and walks. So exploration cannot break the aim, and one choice changes
behaviour for many steps. With every choice at its default the player is scripted version 4.

An option is a commitment: `OptionController` asks for a new choice only at a *decision
point* (the episode's first step, `min_steps` steps after the last choice, the number of
enemies in the player's view changing, or the player losing health). Between decision points
the last choice stays.

The option policy reads the ordinary observation plus `EXTRA` features describing the option
in force. The observation already carries what positional play needs: own health, who is
alive (the kill feed), the age of each remembered enemy position and the round time.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from cs2rl.sim.env import GF, PF
from cs2rl.sim.human_prior_policy import HumanPriorPolicy
from cs2rl.sim.scripted_teacher import ScriptedTeacherConfig, enemies_in_view

N_MOVE, N_ENGAGE, N_TARGET = 5, 2, 2
EXTRA = N_MOVE + N_ENGAGE + N_TARGET + 2  # the option in force (one-hot), its age / 16, and "this is a decision point"


def in_view_count(env, slot: int, cfg: ScriptedTeacherConfig | None = None) -> np.ndarray:
    """Enemies in the own view of the player in `slot`, per env."""
    p = env.max_players
    order = [slot] + [j for j in range(p) if j != slot]
    old = env.players[:, slot, PF["los_mask"]].astype(np.int64)
    los = np.zeros(env.num_envs, dtype=np.int64)
    for k, j in enumerate(order):
        los |= ((old >> j) & 1) << k
    return enemies_in_view(env.players[:, order], los, cfg).sum(axis=1)


def in_view_counts(env) -> np.ndarray:
    """`in_view_count` for every slot at once, `[B, P]` int64, from the Rust core (same field of view)."""
    out = np.zeros((env.num_envs, env.max_players), dtype=np.int64)
    env.core.in_view_counts(env.players, out)
    return out


class OptionController:
    """The option in force for every (env, slot), and when a new one is due."""

    def __init__(self, num_envs: int, max_players: int, min_steps: int = 6) -> None:
        shape = (num_envs, max_players)
        self.min_steps = int(min_steps)
        self.move = np.zeros(shape, dtype=np.int64)
        self.engage = np.zeros(shape, dtype=np.int64)
        self.target = np.zeros(shape, dtype=np.int64)
        self.age = np.zeros(shape, dtype=np.int64)
        self._view = np.zeros(shape, dtype=np.int64)
        self._health = np.zeros(shape, dtype=np.float32)

    def decision_points(self, env, slot: int, view: np.ndarray) -> np.ndarray:
        """True where the player in `slot` must choose again this step."""
        health = env.players[:, slot, PF["health"]]
        new_episode = env.globals[:, GF["step"]] == 0
        due = new_episode | (self.age[:, slot] >= self.min_steps) | (view != self._view[:, slot]) | (health < self._health[:, slot])
        self._view[:, slot] = view
        self._health[:, slot] = health
        return due

    def extras(self, slot: int, due: np.ndarray, idx: np.ndarray | slice = slice(None)) -> np.ndarray:
        """`[N, EXTRA]` policy input describing the option in force for the envs `idx`."""
        m, e, t = self.move[idx, slot], self.engage[idx, slot], self.target[idx, slot]
        out = np.zeros((len(m), EXTRA), dtype=np.float32)
        rows = np.arange(len(m))
        out[rows, m] = 1.0
        out[rows, N_MOVE + e] = 1.0
        out[rows, N_MOVE + N_ENGAGE + t] = 1.0
        out[:, -2] = np.minimum(self.age[idx, slot], 16) / 16.0
        out[:, -1] = due[idx]
        return out

    def choose(self, slot: int, idx: np.ndarray, move: np.ndarray, engage: np.ndarray, target: np.ndarray) -> None:
        """Put a new option in force for the envs `idx` (which must be at a decision point)."""
        self.move[idx, slot], self.engage[idx, slot], self.target[idx, slot] = move, engage, target
        self.age[idx, slot] = 0

    def options(self, slot: int) -> dict[str, np.ndarray]:
        """The options in force, in the form `scripted_action(..., options=...)` takes."""
        return {"move": self.move[:, slot].copy(), "hold_fire": self.engage[:, slot] == 1, "target_rank": self.target[:, slot].copy()}

    def advance(self, slot: int) -> None:
        self.age[:, slot] += 1

    def reset_slot(self, slot: int, idx: np.ndarray) -> None:
        """Back to the script's defaults (for envs whose slot is not option-driven this episode)."""
        self.move[idx, slot] = self.engage[idx, slot] = self.target[idx, slot] = 0


class OptionPolicy(nn.Module):
    """Set encoder over the observation, plus the option in force, to three choices and a value."""

    def __init__(self, hidden: int = 512, embed: int = 192, default_logit: float = 3.0, objective: int = 0) -> None:
        super().__init__()
        self.net = HumanPriorPolicy(hidden=hidden, embed=embed, objective=objective)
        self.body = nn.Sequential(nn.Linear(hidden + EXTRA, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU())
        self.move = nn.Linear(256, N_MOVE)
        self.engage = nn.Linear(256, N_ENGAGE)
        self.target = nn.Linear(256, N_TARGET)
        self.value = nn.Linear(256, 1)
        # Start as scripted version 4: every head strongly prefers its default (index 0).
        for head in (self.move, self.engage, self.target):
            nn.init.normal_(head.weight, std=0.01)
            nn.init.zeros_(head.bias)
            with torch.no_grad():
                head.bias[0] = default_logit

    def dists(self, obs: torch.Tensor, extra: torch.Tensor):
        h = self.body(torch.cat([self.net.features(obs), extra], dim=-1))
        cat = torch.distributions.Categorical
        return cat(logits=self.move(h)), cat(logits=self.engage(h)), cat(logits=self.target(h)), self.value(h).squeeze(-1)

    def act(self, obs: torch.Tensor, extra: torch.Tensor, greedy: bool = False):
        dm, de, dt, value = self.dists(obs, extra)
        if greedy:
            m, e, t = dm.logits.argmax(-1), de.logits.argmax(-1), dt.logits.argmax(-1)
        else:
            m, e, t = dm.sample(), de.sample(), dt.sample()
        return m, e, t, dm.log_prob(m) + de.log_prob(e) + dt.log_prob(t), value

    def evaluate(self, obs: torch.Tensor, extra: torch.Tensor, m: torch.Tensor, e: torch.Tensor, t: torch.Tensor):
        dm, de, dt, value = self.dists(obs, extra)
        return dm.log_prob(m) + de.log_prob(e) + dt.log_prob(t), dm.entropy() + de.entropy() + dt.entropy(), value


class OptionMember:
    """A frozen option policy as an opponent or teammate in `OpponentPoolEnv` (it samples its choices)."""

    def __init__(self, policy: OptionPolicy, device: torch.device, greedy: bool = False, executor_version: int | None = None) -> None:
        self.policy, self.device, self.greedy = policy.eval(), device, greedy
        self.executor_version = int(executor_version or getattr(policy, "executor_version", 4))

    @torch.no_grad()
    def choose(self, obs: np.ndarray, extra: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        m, e, t, _, _ = self.policy.act(
            torch.from_numpy(np.ascontiguousarray(obs)).to(self.device), torch.from_numpy(extra).to(self.device), greedy=self.greedy
        )
        return m.cpu().numpy(), e.cpu().numpy(), t.cpu().numpy()


def atomic_save(obj, path) -> None:
    """`torch.save` to a temporary file, then rename: a job killed mid-save leaves the old file intact."""
    import os
    from pathlib import Path

    tmp = Path(path).with_name(Path(path).name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_option_policy(path, policy: OptionPolicy, **meta) -> None:
    atomic_save({"kind": "options", "policy": policy.state_dict(), "objective": policy.net.objective, **meta}, path)


def load_option_policy(path, device: torch.device | str = "cpu") -> OptionPolicy:
    """The policy, with `executor_version` (the scripted version that executes its options; 4 for checkpoints that predate the field)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if ckpt.get("kind") != "options":
        raise ValueError(f"{path} is not an option-policy checkpoint")
    policy = OptionPolicy(objective=int(ckpt.get("objective", 0)))
    policy.load_state_dict(ckpt["policy"])
    policy.executor_version = int(ckpt.get("executor_version", 4))
    return policy.to(device).eval()


def is_option_checkpoint(path) -> bool:
    return torch.load(path, map_location="cpu", weights_only=False).get("kind") == "options"


class EgoOptionDriver:
    """Plays the ego (slot 0) of an `OpponentPoolEnv` with an option policy and scripted v4.

    `policy=None` with `hold_after_max` set plays the holding script instead: scripted v4 that
    stands still from a random step (0 to `hold_after_max`, drawn per episode) on.
    """

    def __init__(self, env, policy: OptionPolicy | None, device: torch.device, *, greedy: bool = True, hold_after_max: int | None = None,
                 rust_executor: bool = False) -> None:  # fmt: skip
        from cs2rl.sim.scripted_teacher import ScriptedTeacherConfig

        self.env, self.policy, self.device, self.greedy = env, policy, device, greedy
        # The Rust executor (needed for schema 7, where players act on what they perceive).
        self.rust_executor = bool(rust_executor)
        self.cfg = ScriptedTeacherConfig(aim_height=61.0, version=getattr(policy, "executor_version", 4) if policy is not None else 4)
        min_steps = env.ctrl.min_steps if hasattr(env, "ctrl") else 6
        self.ctrl = OptionController(env.num_envs, env.max_players, min_steps=min_steps)
        self.hold_after_max = hold_after_max
        self.hold_after = np.zeros(env.num_envs, dtype=np.int64)
        self._rng = np.random.default_rng(0)
        self.option_steps = self.decisions = 0

    @torch.no_grad()
    def __call__(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        from cs2rl.models.action_space import ActionSpace
        from cs2rl.sim.scripted_teacher import MOVE_STOP, scripted_action

        env = self.env
        step = env.globals[:, GF["step"]]
        if self.policy is not None:
            view = in_view_counts(env)[:, 0] if self.rust_executor else in_view_count(env, 0, self.cfg)
            due = self.ctrl.decision_points(env, 0, view) & (env.players[:, 0, PF["alive"]] > 0)
            idx = np.flatnonzero(due)
            if len(idx):
                m, e, t, _, _ = self.policy.act(
                    torch.from_numpy(obs[idx]).to(self.device), torch.from_numpy(self.ctrl.extras(0, due, idx)).to(self.device), greedy=self.greedy
                )
                self.ctrl.choose(0, idx, m.cpu().numpy(), e.cpu().numpy(), t.cpu().numpy())
                self.decisions += len(idx)
            self.option_steps += int((env.players[:, 0, PF["alive"]] > 0).sum())
        options = self.ctrl.options(0)
        if self.hold_after_max is not None:
            new = step == 0
            self.hold_after[new] = self._rng.integers(0, self.hold_after_max + 1, size=int(new.sum()))
            options["move"][step >= self.hold_after] = MOVE_STOP
        self.ctrl.advance(0)
        if self.rust_executor:
            from cs2rl.sim.scripted_teacher import scripted_action_rust

            act = scripted_action_rust(env, self.cfg, options)
        else:
            act = scripted_action(env, self.cfg, options)
        space = ActionSpace()
        return {"pitch_bin": space.quantize_pitch(act["delta_pitch"]), "yaw_bin": space.quantize_yaw(act["delta_yaw"]), "buttons": act["buttons"]}

    def mean_option_steps(self) -> float:
        return self.option_steps / max(self.decisions, 1)
