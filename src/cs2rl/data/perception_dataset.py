"""Packed shards + perception targets (`perception.npz`, see `scripts/perception_aim_points.py`)."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

import numpy as np
import torch

from cs2rl.data.pack import PackedShardDataset

_KEYS = ("in_view", "is_enemy", "is_teammate", "aim_yaw", "aim_pitch", "aim_dist", "aim_height", "aim_kind", "cam_ok", "p00", "p11")
LABEL_RULES = ("sim", "agree")
EDGE_SLIVER_MIN_DIST = 1500.0


def label_targets(
    rule: str,
    enemy: np.ndarray,
    sim_in: np.ndarray,
    ds_vis: np.ndarray,
    smoke: np.ndarray,
    aim_kind: np.ndarray,
    aim_dist: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-slot `(pos, ignore)` masks for a label rule (see `PerceptionShardDataset`)."""
    sim_in = sim_in & enemy
    if rule == "agree":
        return sim_in & ds_vis & ~smoke, enemy & ((sim_in ^ ds_vis) | (sim_in & smoke))
    if rule != "sim":
        raise ValueError(f"label_rule must be one of {LABEL_RULES}, got {rule!r}")
    sliver = (aim_kind == 3) & (aim_dist >= EDGE_SLIVER_MIN_DIST)
    pos = sim_in & ~smoke & ~sliver
    return pos, (sim_in & ~pos) | (enemy & ds_vis & ~sim_in)


class PerceptionShardDataset(PackedShardDataset):
    """`PackedShardDataset` sample plus per-frame, per-slot perception targets for the same crop.

    Adds `perception`: `pos (T,10)`, `ignore (T,10)` (no loss either way), `teammate_in_view (T,10)`,
    `yaw, pitch, dist, height (T,10)`, `p00, p11 (T,)`, `frame_ok (T,)` (camera, valid frame and
    annotation present). `label_rule`:
      "sim"   (default) positive = the sim rule puts the aim point in view (the brain's and the live
              ground truth's definition), not possibly smoked, and not an edge sliver beyond 1,500 u;
              ignored = other sim-visible enemies, and enemies only the dataset's flags call visible.
      "agree" (v0) positive only where the sim rule and the dataset's flags agree; disagreements ignored.
    """

    def __init__(
        self, *args: Any, perception_cache: int = 8, enemy_crop_prob: float = 0.0, label_rule: str = "sim", **kwargs: Any
    ) -> None:
        if label_rule not in LABEL_RULES:
            raise ValueError(f"label_rule must be one of {LABEL_RULES}, got {label_rule!r}")
        self.label_rule = label_rule
        super().__init__(*args, **kwargs)
        self._pcache: OrderedDict[str, dict[str, np.ndarray]] = OrderedDict()
        self._pcache_n = int(perception_cache)
        self.enemy_crop_prob = float(enemy_crop_prob)

    def _adjust_crop_t0(self, row: Any, local_i: int, t0: int, max_off: int) -> int:
        """With `enemy_crop_prob`, place the crop over a frame with an enemy in view, if the window has one."""
        if self.enemy_crop_prob <= 0.0 or float(torch.rand(1)) >= self.enemy_crop_prob:
            return t0
        p = self._perception(str(row["shard_dir"]))
        steps = np.nonzero((p["in_view"][local_i] & p["is_enemy"][local_i]).any(axis=-1))[0]
        if len(steps) == 0:
            return t0
        s = int(steps[int(torch.randint(len(steps), (1,)))])
        return s - int(torch.randint(int(self.crop_steps), (1,)))

    def _perception(self, shard: str) -> dict[str, np.ndarray]:
        if shard in self._pcache:
            self._pcache.move_to_end(shard)
            return self._pcache[shard]
        with np.load(self.shard_root / shard / "perception.npz") as z:
            d = {k: z[k] for k in _KEYS}
        self._pcache[shard] = d
        while len(self._pcache) > self._pcache_n:
            self._pcache.popitem(last=False)
        return d

    def __getitem__(self, idx: int) -> dict[str, Any]:
        out = super().__getitem__(idx)
        row = self.manifest.iloc[idx]
        w = int(row["index_in_shard"])
        t_len = int(out["ticks"].shape[0])
        sl = slice(int(out["crop_t0"]), int(out["crop_t0"]) + t_len)
        p = self._perception(str(row["shard_dir"]))
        vis = out["visibility"]
        ds_vis = (vis["enemy_visible"][0] & vis["box_valid"][0]).numpy()
        smoke = vis["smoke_possible"][0].numpy()
        annotated = vis["annotated"][0].numpy()
        pos, ignore = label_targets(
            self.label_rule,
            p["is_enemy"][w, sl],
            p["in_view"][w, sl],
            ds_vis,
            smoke,
            p["aim_kind"][w, sl],
            p["aim_dist"][w, sl],
        )
        frame_ok = p["cam_ok"][w, sl] & out["valid_frames"][0].numpy() & annotated
        out["perception"] = {
            "pos": torch.from_numpy(pos & frame_ok[:, None]),
            "ignore": torch.from_numpy(ignore & frame_ok[:, None]),
            "teammate_in_view": torch.from_numpy(p["in_view"][w, sl] & p["is_teammate"][w, sl]),
            "yaw": torch.from_numpy(np.nan_to_num(p["aim_yaw"][w, sl]).astype(np.float32)),
            "pitch": torch.from_numpy(np.nan_to_num(p["aim_pitch"][w, sl]).astype(np.float32)),
            "dist": torch.from_numpy(p["aim_dist"][w, sl].astype(np.float32)),
            "height": torch.from_numpy(p["aim_height"][w, sl].astype(np.float32)),
            "p00": torch.from_numpy(p["p00"][w, sl].astype(np.float32)),
            "p11": torch.from_numpy(p["p11"][w, sl].astype(np.float32)),
            "frame_ok": torch.from_numpy(frame_ok),
        }
        return out
