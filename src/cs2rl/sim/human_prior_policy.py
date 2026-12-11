"""Set-style policy on the simulator's observation, for behaviour cloning of human play.

The observation is 24 self features, then one 20-feature block per other player (feature 0
= present, feature 1 = enemy), then 48 sound features. The other-player blocks go through
one shared network and are pooled with a masked mean and max over the present players, so
the same weights run on any number of other players (1 in a duel, 9 in a full match) and
absent padding blocks cannot change the output. The heads are `TeacherPolicy`'s: 65 pitch
bins, 65 yaw bins, the 9 trainable buttons, and a value head for later RL fine-tuning.

`HumanPriorPolicy` (v0) sees one observation. `HumanPriorHistoryPolicy` (v1) sees the current
observation and the same ego's observations HISTORY_OFFSETS steps earlier; `ObsHistory` keeps
that history for a batch of running environments. Neither takes past actions.
"""

from __future__ import annotations

import torch
import torch.nn as nn

OBS_SELF, OBS_OTHER, OBS_SOUND = 24, 20, 48
OBS_BOMB = 14  # objective block of observation schema 6 (rust/cs2sim_core/src/env.rs `OBS_BOMB`)
TRAINABLE_BUTTONS: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 9)  # forward back left right jump duck walk fire reload
TRAINABLE_BUTTON_NAMES: tuple[str, ...] = ("forward", "back", "left", "right", "jump", "duck", "walk", "fire", "reload")
# Past steps the history policy sees next to the current one, in 16 Hz steps: a dense recent
# part and a strided older part reaching 3 s.
HISTORY_OFFSETS: tuple[int, ...] = (1, 2, 3, 4, 8, 16, 32, 48)
N_REL: int = 9  # features of a past step relative to the current one (`_relative_features`)


def _mlp(inp: int, hidden: int, out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inp, hidden), nn.GELU(), nn.Linear(hidden, out), nn.GELU())


def _pool_others(other_enc: nn.Module, me: torch.Tensor, others: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Masked mean and max of the encoded other-player blocks `[B, n, 20]` (present = feature 0)."""
    n = others.shape[1]
    present = others[:, :, :1] > 0.5  # [B, n, 1]
    h = other_enc(torch.cat([others, me[:, None, :].expand(-1, n, -1)], dim=-1))
    count = present.sum(dim=1)
    mean = (h * present).sum(dim=1) / count.clamp(min=1)
    peak = h.masked_fill(~present, float("-inf")).amax(dim=1)
    return mean, torch.where(count > 0, peak, torch.zeros_like(peak))


class HumanPriorPolicy(nn.Module):
    def __init__(self, hidden: int = 512, embed: int = 192, dropout: float = 0.0, mask_self: tuple[int, ...] = (), objective: int = 0) -> None:
        super().__init__()
        # Width of the objective block after the sound block (schema 6: OBS_BOMB), 0 = none.
        self.objective = int(objective)
        # Own features the policy must not read, zeroed in training and at play (for example the
        # ego's velocity, which gives away the keys it held the step before).
        keep = torch.ones(OBS_SELF)
        keep[list(mask_self)] = 0.0
        self.register_buffer("keep_self", keep, persistent=False)
        self.self_enc = _mlp(OBS_SELF, embed, embed)
        # Each other player is encoded together with the ego's own features, so the shared
        # network can relate the two (an enemy's bearing against the ego's weapon and speed).
        self.other_enc = _mlp(OBS_OTHER + OBS_SELF, embed, embed)
        self.trunk = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(3 * embed + OBS_SOUND + self.objective, hidden), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.GELU(),
        )  # fmt: skip
        self.pitch = nn.Linear(hidden, 65)
        self.yaw = nn.Linear(hidden, 65)
        self.buttons = nn.Linear(hidden, len(TRAINABLE_BUTTONS))
        self.value = nn.Linear(hidden, 1)

    def features(self, obs: torch.Tensor) -> torch.Tensor:
        """Trunk output `[B, hidden]` for `obs` `[B, 24 + n * 20 + 48 (+ objective)]`, any n >= 1."""
        n, rem = divmod(obs.shape[-1] - OBS_SELF - OBS_SOUND, OBS_OTHER)
        if rem != self.objective or n < 1:
            raise ValueError(f"observation width {obs.shape[-1]} is not 24 + n*20 + 48 + {self.objective} with n >= 1")
        me = obs[:, :OBS_SELF] * self.keep_self
        others = obs[:, OBS_SELF : OBS_SELF + n * OBS_OTHER].reshape(-1, n, OBS_OTHER)
        rest = obs[:, OBS_SELF + n * OBS_OTHER :]  # sound, then the objective block
        mean, peak = _pool_others(self.other_enc, me, others)
        return self.trunk(torch.cat([self.self_enc(me), mean, peak, rest], dim=-1))

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(pitch logits `[B, 65]`, yaw logits `[B, 65]`, button logits `[B, 9]`)."""
        h = self.features(obs)
        return self.pitch(h), self.yaw(h), self.buttons(h)

    def dists(self, obs: torch.Tensor, cstate: torch.Tensor | None = None):
        """Same return as `TeacherPolicy.dists`; `cstate` is accepted and ignored."""
        h = self.features(obs)
        return (
            torch.distributions.Categorical(logits=self.pitch(h)),
            torch.distributions.Categorical(logits=self.yaw(h)),
            torch.distributions.Bernoulli(logits=self.buttons(h)),
            self.value(h).squeeze(-1),
        )

    def act(self, obs: torch.Tensor, greedy: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(pitch bin, yaw bin, buttons `[B, 9]` in TRAINABLE_BUTTONS order), sampled or greedy."""
        pitch, yaw, btn = self.forward(obs)
        if greedy:
            return pitch.argmax(-1), yaw.argmax(-1), (btn > 0).float()
        return (
            torch.distributions.Categorical(logits=pitch).sample(),
            torch.distributions.Categorical(logits=yaw).sample(),
            torch.distributions.Bernoulli(logits=btn).sample(),
        )


def _squash_deg(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(x.abs()) / 5.2  # log1p(180) = 5.2


def _relative_features(me: torch.Tensor) -> torch.Tensor:
    """`[B, T, N_REL]` from the self features `[B, T, 24]` of the time slots (slot 0 = now):
    how far the view and the position moved from each slot to now. These are differences of
    observed states (view angles and position), not actions; zero for slot 0.
    """
    sin, cos, pitch = me[..., 11], me[..., 12], me[..., 13]
    sin_d = sin[:, :1] * cos - cos[:, :1] * sin  # sin(yaw_now - yaw_then)
    cos_d = cos[:, :1] * cos + sin[:, :1] * sin
    yaw_d = torch.rad2deg(torch.atan2(sin_d, cos_d))
    pitch_d = (pitch[:, :1] - pitch) * 90.0
    dx, dy = (me[:, :1, 5] - me[..., 5]) * 4096.0, (me[:, :1, 6] - me[..., 6]) * 4096.0
    fwd = (dx * cos[:, :1] + dy * sin[:, :1]) / 250.0  # in the current view frame
    left = (-dx * sin[:, :1] + dy * cos[:, :1]) / 250.0
    up = (me[:, :1, 7] - me[..., 7]) * 512.0 / 64.0
    return torch.stack(
        [sin_d, cos_d - 1.0, _squash_deg(yaw_d), (yaw_d / 4.0).clamp(-1, 1), _squash_deg(pitch_d), (pitch_d / 4.0).clamp(-1, 1),
         fwd.clamp(-4, 4), left.clamp(-4, 4), up.clamp(-4, 4)],
        dim=-1,
    )  # fmt: skip


class _Block(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * dim, dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, absent: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.drop(self.attn(h, h, h, key_padding_mask=absent, need_weights=False)[0])
        return x + self.drop(self.ff(self.norm2(x)))


class HumanPriorHistoryPolicy(nn.Module):
    """The set encoder of `HumanPriorPolicy` applied to each time slot with shared weights,
    a learned embedding per time offset, and a small transformer over the slots.

    Input: `obs` `[B, T, 24 + n * 20 + 48]` with slot 0 the current observation and slot k
    the observation `offsets[k - 1]` steps earlier, and `present` `[B, T]` bool. Absent slots
    (before the episode start) are zeroed and masked out of the attention, so their content
    cannot change the output; the output is read from slot 0, which must be present.
    """

    def __init__(self, hidden: int = 512, embed: int = 192, dim: int = 256, layers: int = 2, heads: int = 4, dropout: float = 0.0,
                 offsets: tuple[int, ...] = HISTORY_OFFSETS, relative: bool = True) -> None:  # fmt: skip
        super().__init__()
        self.offsets = tuple(int(o) for o in offsets)
        self.relative = relative  # False zeroes `_relative_features` (ablation)
        self.self_enc = _mlp(OBS_SELF, embed, embed)
        self.other_enc = _mlp(OBS_OTHER + OBS_SELF, embed, embed)
        self.step = nn.Sequential(nn.Linear(3 * embed + OBS_SOUND + N_REL, dim), nn.GELU(), nn.Linear(dim, dim))
        self.time_embed = nn.Parameter(torch.zeros(len(self.offsets) + 1, dim))
        nn.init.normal_(self.time_embed, std=0.02)
        self.blocks = nn.ModuleList(_Block(dim, heads, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)
        self.trunk = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(dim, hidden), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.GELU(),
        )  # fmt: skip
        self.pitch = nn.Linear(hidden, 65)
        self.yaw = nn.Linear(hidden, 65)
        self.buttons = nn.Linear(hidden, len(TRAINABLE_BUTTONS))
        self.value = nn.Linear(hidden, 1)

    def features(self, obs: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        b, t, width = obs.shape
        n, rem = divmod(width - OBS_SELF - OBS_SOUND, OBS_OTHER)
        if rem or n < 1:
            raise ValueError(f"observation width {width} is not 24 + n*20 + 48 with n >= 1")
        if t != len(self.offsets) + 1:
            raise ValueError(f"expected {len(self.offsets) + 1} time slots, got {t}")
        present = present.bool()
        obs = torch.where(present[:, :, None], obs, torch.zeros_like(obs))
        rel = torch.where(present[:, :, None], _relative_features(obs[:, :, :OBS_SELF]), torch.zeros(1, device=obs.device))
        if not self.relative:
            rel = torch.zeros_like(rel)
        flat = obs.reshape(b * t, width)
        me = flat[:, :OBS_SELF]
        mean, peak = _pool_others(self.other_enc, me, flat[:, OBS_SELF : OBS_SELF + n * OBS_OTHER].reshape(-1, n, OBS_OTHER))
        tok = torch.cat([self.self_enc(me), mean, peak, flat[:, OBS_SELF + n * OBS_OTHER :], rel.reshape(b * t, N_REL)], dim=-1)
        x = self.step(tok).reshape(b, t, -1) + self.time_embed
        absent = ~present
        for block in self.blocks:
            x = block(x, absent)
        return self.trunk(self.norm(x[:, 0]))

    def forward(self, obs: torch.Tensor, present: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(pitch logits `[B, 65]`, yaw logits `[B, 65]`, button logits `[B, 9]`)."""
        h = self.features(obs, present)
        return self.pitch(h), self.yaw(h), self.buttons(h)

    def dists(self, obs: torch.Tensor, present: torch.Tensor):
        h = self.features(obs, present)
        return (
            torch.distributions.Categorical(logits=self.pitch(h)),
            torch.distributions.Categorical(logits=self.yaw(h)),
            torch.distributions.Bernoulli(logits=self.buttons(h)),
            self.value(h).squeeze(-1),
        )


class ObsHistory:
    """Rolling per-environment observation history for `HumanPriorHistoryPolicy` in closed loop.

    `push(obs, done)` takes the observation each env shows now and whether the step that
    produced it ended an episode (`terminated | truncated`; the env auto-resets, so that
    observation is the first of a new episode). It returns `(history [B, T, D], present
    [B, T])` with slot 0 = `obs`; slots reaching before the episode start are absent and zero.
    """

    def __init__(self, num_envs: int, obs_dim: int, offsets: tuple[int, ...] = HISTORY_OFFSETS, device: torch.device | str = "cpu") -> None:
        self.offsets = torch.tensor((0, *offsets), dtype=torch.long, device=device)
        self.length = int(max(offsets)) + 1
        self.buf = torch.zeros(num_envs, self.length, obs_dim, device=device)
        self.count = torch.zeros(num_envs, dtype=torch.long, device=device)  # observations since the episode start
        self.ptr = 0

    def push(self, obs: torch.Tensor, done: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if done is not None:
            self.count[done.to(self.count.device).bool()] = 0
        self.ptr = (self.ptr + 1) % self.length
        self.buf[:, self.ptr] = obs
        self.count += 1
        present = self.offsets[None, :] < self.count[:, None]
        hist = self.buf[:, (self.ptr - self.offsets) % self.length]
        return torch.where(present[:, :, None], hist, torch.zeros_like(hist)), present
