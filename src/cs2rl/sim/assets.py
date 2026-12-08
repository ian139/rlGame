"""Collision geometry loading for the fast simulator.

The simulator consumes a flagged triangle soup: float32 `[N,3,3]` world-unit triangles and
a uint8 `[N]` bitmask (bit0 blocks player movement, bit1 blocks bullets, bit2 blocks
vision). The Dust2 file is produced from the map's physics mesh and lives outside git
(`data/cs2_extract/de_dust2_collision_v2.npz`, with a JSON sidecar naming surfaces).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

BLOCK_PLAYER = 1
BLOCK_BULLET = 2
BLOCK_VISION = 4

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_COLLISION_PATH = _REPO_ROOT / "data" / "cs2_extract" / "de_dust2_collision_v2.npz"
# Surfaces a player can see through although they stop bullets and movement.
SEE_THROUGH_SURFACES = ("glass", "chainlink")


@dataclass(frozen=True)
class CollisionMesh:
    triangles: np.ndarray  # float32 [N,3,3]
    flags: np.ndarray  # uint8 [N]
    source: str


def resolve_collision_path(path: str | os.PathLike[str] | None = None) -> Path:
    """Explicit path, else `$CS2RL_SIM_COLLISION`, else the default extract location."""
    if path is not None:
        return Path(path)
    env = os.environ.get("CS2RL_SIM_COLLISION")
    return Path(env) if env else DEFAULT_COLLISION_PATH


def load_collision_mesh(
    path: str | os.PathLike[str] | None = None, *, see_through: bool = True
) -> CollisionMesh:
    """Load the flagged collision mesh; `see_through` clears the vision bit on glass and chainlink."""
    p = resolve_collision_path(path)
    if not p.is_file():
        raise FileNotFoundError(
            f"collision mesh not found at {p}; set CS2RL_SIM_COLLISION or pass a path "
            "(npz with 'triangles' [N,3,3] float32 and 'flags' [N] uint8)"
        )
    with np.load(p) as z:
        triangles = np.ascontiguousarray(z["triangles"], dtype=np.float32)
        flags = np.ascontiguousarray(z["flags"], dtype=np.uint8).copy()
        tri_surface = z["tri_surface"] if "tri_surface" in z.files else None
    if triangles.ndim != 3 or triangles.shape[1:] != (3, 3) or len(flags) != len(triangles):
        raise ValueError(f"{p}: expected triangles [N,3,3] and flags [N], got {triangles.shape} / {flags.shape}")
    if len(triangles) == 0:
        raise ValueError(f"{p}: collision mesh is empty")
    sidecar = p.with_suffix(".json")
    if see_through and tri_surface is not None and sidecar.is_file():
        names = json.loads(sidecar.read_text())["surface_properties"]
        ids = [i for i, n in enumerate(names) if n.lower() in SEE_THROUGH_SURFACES]
        flags[np.isin(tri_surface, ids)] &= np.uint8(~BLOCK_VISION & 0xFF)
    return CollisionMesh(triangles=triangles, flags=flags, source=str(p))
