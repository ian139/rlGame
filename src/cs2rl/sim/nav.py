"""Walking-path queries on the simulator's Dust2 collision mesh.

`get_navigator()` builds the walk graph once per process (about 0.3 s) and caches it. The
graph covers everything reachable on foot (steps, ramps, drops up to 72 u; no jumps) from
the scenario and map spawn points. Coordinates are live CS2 world units: pass
`(pos_x, pos_y, pos_z)` feet origins straight from a `LivePlayerState`.

    from cs2rl.sim.nav import get_navigator
    nav = get_navigator()
    target = nav.waypoint((ego.pos_x, ego.pos_y, ego.pos_z), (enemy.pos_x, enemy.pos_y, enemy.pos_z))
    # walk toward `target`; None means no walking path (or a position off the graph)
"""

from __future__ import annotations

import json
from functools import lru_cache

import cs2rl_sim_core as _core
import numpy as np

from cs2rl.live.scenarios import DUST2_TRAIN_SCENARIOS
from cs2rl.sim.assets import load_collision_mesh, resolve_collision_path

Point = tuple[float, float, float]
# One T and one CT map spawn, so the graph spans the map even without the entity file.
MAP_SPAWN_SEEDS: tuple[Point, ...] = ((-822.4, -795.6, 150.7), (382.1, 2102.4, -109.0))


class Navigator:
    """Shortest walking paths on a map's collision mesh."""

    def __init__(self, collision_path: str | None = None) -> None:
        mesh = load_collision_mesh(collision_path)
        seeds = [sp.pos for sc in DUST2_TRAIN_SCENARIOS for sp in sc.spawns] + list(MAP_SPAWN_SEEDS)
        entities = resolve_collision_path(collision_path).with_name("de_dust2_entities.json")
        if entities.is_file():
            spawns = json.loads(entities.read_text()).get("spawns", {})
            seeds += [tuple(s["origin"]) for team in ("T", "CT") for s in spawns.get(team, [])]
        self._nav = _core.NavMesh(mesh.triangles, mesh.flags, np.asarray(seeds, dtype=np.float32))
        self.mesh_source = mesh.source

    @property
    def num_nodes(self) -> int:
        return int(self._nav.num_nodes)

    @property
    def num_edges(self) -> int:
        """Directed edges left after pruning."""
        return int(self._nav.num_edges)

    def pruned_edges(self) -> np.ndarray:
        """Edges removed because a player could not walk them, `[m, 6]` (from xyz, to xyz).

        The graph is built from hull traces and then every edge is walked with the
        simulator's movement code (stand on the from node, hold forward toward the to node);
        edges that do not arrive are dropped. On Dust2 that is about 1% of edges, almost all
        ledges higher than a step.
        """
        return np.asarray(self._nav.pruned_edges(), dtype=np.float32).reshape(-1, 6)

    def nodes(self) -> np.ndarray:
        """All graph node positions, `[n,3]`."""
        return np.asarray(self._nav.nodes(), dtype=np.float32).reshape(-1, 3)

    def nearest(self, pos: Point) -> Point | None:
        """Graph node nearest to a feet position (within about 48 u), or None if off the graph."""
        out = self._nav.nearest([float(pos[0]), float(pos[1]), float(pos[2])])
        return None if out is None else (float(out[0]), float(out[1]), float(out[2]))

    def waypoint(self, start: Point, goal: Point, lookahead: int = 3) -> Point | None:
        """Point to walk toward from `start` to reach `goal` on foot.

        It is the node `lookahead` edges (32 u cells) along the shortest path, or `goal` once
        both are in the same cell. None when either position is off the graph or no walking
        path exists (for example a spot that needs a jump).
        """
        out = self._nav.waypoint(
            [float(start[0]), float(start[1]), float(start[2])],
            [float(goal[0]), float(goal[1]), float(goal[2])],
            int(lookahead),
        )
        return None if out is None else (float(out[0]), float(out[1]), float(out[2]))


    def route(self, start: Point, goal: Point, lookahead: int = 3, look_nodes: int = 48) -> tuple[Point, Point] | None:
        """`(walk point, look point)` for walking from `start` to `goal`.

        The walk point is the path node `lookahead` cells on, or a nearer one where the path
        bends before that, so walking straight at it never cuts a corner. The look point is
        where to rest the view meanwhile: the farthest path node (up to `look_nodes` cells
        ahead) in unbroken sight from standing eye height, i.e. the next corner. It is always
        a node of the path, never `goal` itself. Both are feet positions. None when there is
        no path.
        """
        out = self._nav.route(
            [float(v) for v in start], [float(v) for v in goal], int(lookahead), int(look_nodes)
        )
        if out is None:
            return None
        return tuple(float(v) for v in out[0]), tuple(float(v) for v in out[1])


@lru_cache(maxsize=2)
def get_navigator(collision_path: str | None = None) -> Navigator:
    """Process-wide cached `Navigator` for the Dust2 collision mesh."""
    return Navigator(collision_path)
