"""Set-style policy on the simulator's observation, for behaviour cloning of human play.

The observation is 24 self features, then one 20-feature block per other player (feature 0
= present, feature 1 = enemy), then 48 sound features. The other-player blocks go through
one shared network and are pooled with a masked mean and max over the present players, so
the same weights run on any number of other players (1 in a duel, 9 in a full match) and
absent padding blocks cannot change the output. The heads are `TeacherPolicy`'s: 65 pitch
bins, 65 yaw bins, the 9 trainable buttons, and a value head for later RL fine-tuning.
"""

from __future__ import annotations

import torch
import torch.nn as nn

OBS_SELF, OBS_OTHER, OBS_SOUND = 24, 20, 48
TRAINABLE_BUTTONS: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 9)  # forward back left right jump duck walk fire reload
TRAINABLE_BUTTON_NAMES: tuple[str, ...] = ("forward", "back", "left", "right", "jump", "duck", "walk", "fire", "reload")


def _mlp(inp: int, hidden: int, out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inp, hidden), nn.GELU(), nn.Linear(hidden, out), nn.GELU())


class HumanPriorPolicy(nn.Module):
    def __init__(self, hidden: int = 512, embed: int = 192, dropout: float = 0.0) -> None:
        super().__init__()
        self.self_enc = _mlp(OBS_SELF, embed, embed)
        # Each other player is encoded together with the ego's own features, so the shared
        # network can relate the two (an enemy's bearing against the ego's weapon and speed).
        self.other_enc = _mlp(OBS_OTHER + OBS_SELF, embed, embed)
        self.trunk = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(3 * embed + OBS_SOUND, hidden), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.GELU(),
        )  # fmt: skip
        self.pitch = nn.Linear(hidden, 65)
        self.yaw = nn.Linear(hidden, 65)
        self.buttons = nn.Linear(hidden, len(TRAINABLE_BUTTONS))
        self.value = nn.Linear(hidden, 1)

    def features(self, obs: torch.Tensor) -> torch.Tensor:
        """Trunk output `[B, hidden]` for `obs` `[B, 24 + n * 20 + 48]`, any n >= 1."""
        n, rem = divmod(obs.shape[-1] - OBS_SELF - OBS_SOUND, OBS_OTHER)
        if rem or n < 1:
            raise ValueError(f"observation width {obs.shape[-1]} is not 24 + n*20 + 48 with n >= 1")
        me = obs[:, :OBS_SELF]
        others = obs[:, OBS_SELF : OBS_SELF + n * OBS_OTHER].reshape(-1, n, OBS_OTHER)
        sound = obs[:, OBS_SELF + n * OBS_OTHER :]
        present = others[:, :, :1] > 0.5  # [B, n, 1]
        h = self.other_enc(torch.cat([others, me[:, None, :].expand(-1, n, -1)], dim=-1))
        count = present.sum(dim=1)
        mean = (h * present).sum(dim=1) / count.clamp(min=1)
        peak = h.masked_fill(~present, float("-inf")).amax(dim=1)
        peak = torch.where(count > 0, peak, torch.zeros_like(peak))
        return self.trunk(torch.cat([self.self_enc(me), mean, peak, sound], dim=-1))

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
