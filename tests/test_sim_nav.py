"""Python path finder on the Dust2 collision mesh, checked against live-recorded positions."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("cs2rl_sim_core", reason="build rust/cs2sim_core with `maturin develop --release`")

from cs2rl.live.scenarios import DUST2_TRAIN_SCENARIOS  # noqa: E402
from cs2rl.sim.assets import load_collision_mesh, resolve_collision_path  # noqa: E402
from cs2rl.sim.nav import get_navigator  # noqa: E402

pytestmark = pytest.mark.skipif(
    not resolve_collision_path().is_file(), reason="Dust2 collision mesh is not on this machine"
)

# Feet origins of grounded players (ego and stock bots) taken from live fleet snapshots
# recorded on worker 9, 2026-12-08/09: spawn areas, CT spawn, A long, pit, long doors.
LIVE_POSITIONS = [
    (-1181.0, -754.0, 120.2), (258.2, 2480.6, -121.1), (1647.2, 310.1, 58.0), (1316.4, 1631.1, 1.0),
    (-332.0, -754.0, 78.9), (995.7, 657.8, 8.6), (1639.4, 958.3, 0.7), (-756.6, -832.9, 117.0),
    (454.8, 2099.0, -126.2), (1362.1, 1237.2, -8.8), (1292.1, 427.4, -119.8), (1302.6, 841.9, -0.8),
    (1768.9, 635.7, 56.0), (1593.9, 1192.8, 1.4), (1292.1, 633.8, -43.0), (153.6, 2308.4, -119.0),
    (-980.0, -754.0, 120.2), (-533.0, -754.0, 113.8), (1354.5, 1035.4, -8.3), (421.5, 2288.1, -119.0),
    (1424.2, 1411.6, -9.2), (1768.5, 830.1, -2.4), (1135.5, 546.3, 6.7), (1739.4, 454.2, 55.6),
]  # fmt: skip
T_SPAWN, CT_SPAWN = (-822.4, -795.6, 150.7), (382.1, 2102.4, -109.0)
A_SITE, B_SITE = (1112.0, 2480.0, 97.0), (-1536.0, 2680.0, 1.0)


def _walk(nav, start, goal, max_hops=400):
    """Follow one-edge waypoints; returns (points, arrived)."""
    pts = [start]
    for _ in range(max_hops):
        w = nav.waypoint(pts[-1], goal, 1)
        if w is None:
            return pts, False
        pts.append(w)
        if np.hypot(w[0] - goal[0], w[1] - goal[1]) < 40.0:
            return pts, True
    return pts, False


def test_live_positions_snap_onto_the_graph_at_the_right_height() -> None:
    nav = get_navigator()
    assert nav.num_nodes > 5000
    assert len(LIVE_POSITIONS) >= 20
    for pos in LIVE_POSITIONS:
        node = nav.nearest(pos)
        assert node is not None, f"live position {pos} is off the walk graph"
        # Same 32 u cell neighbourhood, and the sim's floor is where the live player stood.
        assert np.hypot(node[0] - pos[0], node[1] - pos[1]) <= 34.0, (pos, node)
        assert abs(node[2] - pos[2]) <= 12.0, (pos, node)


def test_scenario_spawns_are_on_the_graph() -> None:
    nav = get_navigator()
    spawns = {sp.pos for sc in DUST2_TRAIN_SCENARIOS for sp in sc.spawns}
    assert len(spawns) >= 20
    for pos in spawns:
        node = nav.nearest(pos)
        assert node is not None and np.hypot(node[0] - pos[0], node[1] - pos[1]) <= 34.0, pos
        # Spawns sit a few units above the floor; a node up to 34 u away on stairs can be higher.
        assert -24.0 <= node[2] - pos[2] <= 12.0, (pos, node)


def test_paths_cross_the_map_and_never_cut_through_walls() -> None:
    nav = get_navigator()
    mesh = load_collision_mesh()
    import cs2rl_sim_core as core

    probe = core.SimCore(
        mesh.triangles, mesh.flags, np.array([[2, 10, 2]], np.int32),
        np.array([[[2, *T_SPAWN, 0, 0, 7, 100], [3, *CT_SPAWN, 0, 0, 16, 100]]], np.float32), 1, 2, 0,
    )  # fmt: skip
    hops = 0
    for start, goal in ((T_SPAWN, A_SITE), (T_SPAWN, B_SITE), (CT_SPAWN, A_SITE), (CT_SPAWN, B_SITE), (B_SITE, A_SITE)):
        pts, arrived = _walk(nav, start, goal)
        assert arrived, f"no walking path {start} -> {goal}"
        # The straight line between T spawn and the sites is blocked; the path is far longer.
        straight = np.hypot(goal[0] - start[0], goal[1] - start[1])
        length = sum(np.linalg.norm(np.subtract(a, b)) for a, b in zip(pts[1:-1], pts[2:], strict=False))
        assert length > straight
        # Consecutive graph nodes are mutually reachable at knee-to-head height: no player-blocking
        # geometry lies on the segment between them (checked 40 u above the feet).
        a = (np.array(pts[1:-1]) + [0, 0, 40.0]).astype(np.float32)
        b = (np.array(pts[2:]) + [0, 0, 40.0]).astype(np.float32)
        blocked = np.zeros(len(a), np.uint8)
        probe.occluded(np.ascontiguousarray(a), np.ascontiguousarray(b), core.BLOCK_PLAYER, blocked)
        assert blocked.mean() <= 0.02, f"{int(blocked.sum())} of {len(a)} path edges cross geometry"
        hops += len(a)
    assert hops > 300


def test_waypoint_rejects_positions_off_the_map() -> None:
    nav = get_navigator()
    assert nav.nearest((9000.0, 9000.0, 0.0)) is None
    assert nav.waypoint(T_SPAWN, (9000.0, 9000.0, 0.0)) is None
    assert nav.waypoint(T_SPAWN, T_SPAWN) is not None
    assert get_navigator() is nav  # cached per process


def test_edges_a_player_cannot_walk_are_pruned() -> None:
    """The flood fill lets ledges above step height through as ramps; walking each edge removes them."""
    nav = get_navigator()
    pruned = np.asarray(nav.pruned_edges(), dtype=np.float32)
    assert 300 < len(pruned) < 0.03 * (nav.num_edges + len(pruned)), len(pruned)
    rise = pruned[:, 5] - pruned[:, 2]
    assert (rise > 18.0).mean() > 0.9
    # The ledge of the raised platform on A site, where the scripted teacher used to get stuck.
    spot = np.hypot(pruned[:, 0] - 1232.0, pruned[:, 1] - 2384.0) < 1.0
    assert spot.any() and (rise[spot] > 18.0).all()
    # A route never asks for more than the walk point `waypoint` gives, and looks at a path node.
    walk, look = nav.route(T_SPAWN, A_SITE)
    old = nav.waypoint(T_SPAWN, A_SITE)
    assert np.hypot(walk[0] - T_SPAWN[0], walk[1] - T_SPAWN[1]) <= np.hypot(old[0] - T_SPAWN[0], old[1] - T_SPAWN[1]) + 0.5
    assert nav.nearest(look) == look
