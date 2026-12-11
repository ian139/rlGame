"""`scripts/eval_live_chunks.py` must read each label at its own frame (label t <-> frame ctx_len + t)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cs2rl.models.action_space import ActionSpaceConfig

_SPEC = importlib.util.spec_from_file_location(
    "eval_live_chunks", Path(__file__).resolve().parents[1] / "scripts" / "eval_live_chunks.py"
)
elc = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(elc)


class _FirePolicy:
    """Fires (logit +10) exactly on frames whose constant pixel value is odd; ignores context."""

    def __init__(self) -> None:
        self.cfg = SimpleNamespace(action_space=ActionSpaceConfig())

    def __call__(self, x: torch.Tensor, prev_action, *, valid_frames, return_aux: bool):
        b, t = x.shape[:2]
        val = x[:, :, 0, 0, 0].long()
        buttons = torch.full((b, t, 12), -10.0)
        buttons[..., elc.FIRE_IDX] = torch.where(val % 2 == 1, 10.0, -10.0)
        n_yaw = self.cfg.action_space.yaw_bins
        return {
            "yaw_logits": torch.zeros((b, t, n_yaw)),
            "button_logits": buttons,
            "aux_enemy_los_logits": torch.where(val % 2 == 1, 10.0, -10.0).float().unsqueeze(-1),
        }


def _chunk(ctx: int, labels: list[int], start: int) -> tuple[np.ndarray, int, np.ndarray]:
    vals = [start + 2 * k for k in range(ctx)] + labels  # even context frames never fire
    rgb = np.stack([np.full((4, 6, 3), v, dtype=np.uint8) for v in vals])
    fire = np.array([v % 2 == 1 for v in labels])
    return rgb, ctx, fire


@pytest.mark.parametrize("mode", ["full", "single"])
def test_labels_read_at_their_own_frames(mode: str) -> None:
    # Context frames are even (never fire); labelled frames alternate, so any offset breaks F1.
    chunks = [_chunk(3, [11, 12, 13], 20), _chunk(0, [15, 16], 0), _chunk(3, [21, 22, 23, 24], 40)]
    items: list[tuple[np.ndarray, int]] = []
    for rgb, ctx, fire in chunks:
        if mode == "full":
            items.append((rgb, ctx))
        else:
            items.extend((rgb[ctx + t : ctx + t + 1], 0) for t in range(len(fire)))
    t_fire = np.concatenate([f for _, _, f in chunks])
    t_yaw = np.zeros(len(t_fire))
    r = elc.score(_FirePolicy(), items, t_yaw, t_fire, 0.5, torch.device("cpu"), t_los=t_fire.astype(np.float32))
    assert r["n"] == 9
    assert r["fire_f1"] == pytest.approx(1.0)
    assert r["p_enemy_los"] == pytest.approx(t_fire.mean(), abs=1e-4)
    # Split by the teacher's view label: the policy fires exactly when the label says an enemy is visible.
    assert r["by_view"]["enemy_visible"]["fire_rate"] == pytest.approx(1.0)
    assert r["by_view"]["no_enemy"]["fire_rate"] == pytest.approx(0.0)
    assert r["by_view"]["enemy_visible"]["n"] + r["by_view"]["no_enemy"]["n"] == 9
