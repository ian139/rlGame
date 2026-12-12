"""Map VisualActionPolicy actions to cs2.c's continuous action rows.

cs2.c's `cs2_wm_step_continuous_into` takes float32 `[N, 6]` per step:
`(move_fwd [-1, 1], move_right [-1, 1], delta_yaw deg, delta_pitch deg, buttons bitmask, weapon_req)`.

Our policy emits per step a pitch bin, a yaw bin, 12 buttons
(`forward back left right jump duck walk fire rightclick reload inspect use`) and a weapon class.

Mapping and known mismatches (see `docs/cs2c_pixel_rl.md`):
- movement keys become `move_fwd = forward - back`, `move_right = right - left`;
- `inspect` has no cs2.c button and is dropped;
- view deltas: our pitch positive = down matches cs2.c; our yaw positive = left is the opposite of
  cs2.c's `delta_yaw` (positive turns right), so yaw is negated (measured 2026-12-12 by
  `scripts/cs2c_smoke.py`: +10 deg commanded turned the player -10 deg);
- weapon switches are a no-op (`weapon_req` 0): cs2.c's `weapon_req` is weapon id + 1 and *gives*
  that weapon instead of selecting an owned slot, the continuous API clamps it to 0..7 (ids 0..6,
  knife .. AWP), and the controlled player's team is not in the observation vectors, so our slot
  keys (rifle / pistol / knife) have no faithful mapping. The scenarios start with a rifle in hand.
"""

from __future__ import annotations

import torch

from cs2rl.data.schema import BUTTON_NAMES
from cs2rl.models.action_space import ActionSpace

BTN_ATTACK = 1 << 0
BTN_JUMP = 1 << 1
BTN_DUCK = 1 << 2
BTN_WALK = 1 << 3
BTN_RELOAD = 1 << 4
BTN_USE = 1 << 5
BTN_ATTACK2 = 1 << 6

_BUTTON_BITS = {
    "jump": BTN_JUMP,
    "duck": BTN_DUCK,
    "walk": BTN_WALK,
    "fire": BTN_ATTACK,
    "rightclick": BTN_ATTACK2,
    "reload": BTN_RELOAD,
    "use": BTN_USE,
}

class ActionMapper:
    """Batched `policy action -> [N, 6]` on any device."""

    def __init__(self, space: ActionSpace | None = None, device: torch.device | str = "cpu") -> None:
        self.space = space or ActionSpace()
        dev = torch.device(device)
        self.pitch_centers = torch.as_tensor(self.space.pitch_centers, dtype=torch.float32, device=dev)
        self.yaw_centers = torch.as_tensor(self.space.yaw_centers, dtype=torch.float32, device=dev)
        bits = torch.zeros(len(BUTTON_NAMES), dtype=torch.float32)
        for i, name in enumerate(BUTTON_NAMES):
            bits[i] = float(_BUTTON_BITS.get(name, 0))
        self.button_bits = bits.to(dev)
        idx = {name: i for i, name in enumerate(BUTTON_NAMES)}
        self.i_fwd, self.i_back, self.i_left, self.i_right = idx["forward"], idx["back"], idx["left"], idx["right"]

    def __call__(
        self,
        pitch_bin: torch.Tensor,
        yaw_bin: torch.Tensor,
        buttons: torch.Tensor,
    ) -> torch.Tensor:
        b = (buttons > 0.5).float()
        out = torch.empty((b.shape[0], 6), dtype=torch.float32, device=b.device)
        out[:, 0] = b[:, self.i_fwd] - b[:, self.i_back]
        out[:, 1] = b[:, self.i_right] - b[:, self.i_left]
        out[:, 2] = -self.yaw_centers[yaw_bin.long()]  # cs2.c delta_yaw: positive = right
        out[:, 3] = self.pitch_centers[pitch_bin.long()]
        out[:, 4] = (b * self.button_bits).sum(dim=1)
        out[:, 5] = 0.0  # weapon switch: no faithful mapping (module docstring)
        return out
