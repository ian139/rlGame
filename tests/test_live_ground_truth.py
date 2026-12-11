"""Per-player ground truth logged with live DAgger chunks (perception training and accuracy)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from cs2rl.live.protocol import (
    GT_EGO_FIELDS,
    GT_MAX_OTHERS,
    GT_PLAYER_FIELDS,
    LivePlayerState,
    LiveServerSnapshot,
    player_ground_truth,
)

F = {name: i for i, name in enumerate(GT_PLAYER_FIELDS)}


def _p(slot: int, team: int, x: float, y: float, z: float = 0.0, **kw) -> LivePlayerState:
    return LivePlayerState(slot=slot, team_num=team, player_alive=True, pos_x=x, pos_y=y, pos_z=z, **kw)


def test_offsets_distance_and_fov_without_a_collision_mesh() -> None:
    ego = _p(0, 3, 0.0, 0.0, yaw=0.0, pitch=0.0)
    snap = LiveServerSnapshot(
        map_name="de_test",
        players=(
            ego,
            _p(4, 2, 1000.0, 0.0),  # enemy straight ahead
            _p(2, 3, 0.0, 1000.0),  # teammate to the left
            _p(7, 2, -500.0, 0.0, player_alive=False) if False else _p(7, 2, -500.0, 0.0),  # enemy behind
            _p(9, 1, 50.0, 0.0),  # spectator team: ignored
        ),
    )
    rows, ego_gt = player_ground_truth(snap, 0)
    assert rows.shape == (GT_MAX_OTHERS, len(GT_PLAYER_FIELDS)) and ego_gt.shape == (len(GT_EGO_FIELDS),)
    assert rows[:, F["valid"]].tolist() == [1, 1, 1] + [0] * (GT_MAX_OTHERS - 3)
    assert rows[:3, F["slot"]].tolist() == [2, 4, 7]  # ascending slot
    mate, ahead, behind = rows[0], rows[1], rows[2]
    # Enemy ahead: head at z 61 vs eye at 64, 1000 u away -> slightly below the crosshair.
    assert ahead[F["is_enemy"]] == 1 and ahead[F["in_fov"]] == 1
    assert ahead[F["yaw_off_deg"]] == pytest.approx(0.0, abs=1e-4)
    assert ahead[F["pitch_off_deg"]] == pytest.approx(math.degrees(math.atan2(3.0, 1000.0)), abs=1e-4)
    assert ahead[F["distance"]] == pytest.approx(math.hypot(1000.0, 3.0), rel=1e-5)
    assert ahead[F["height_rel_eye"]] == pytest.approx(-3.0, abs=1e-4)
    assert ahead[F["clear"]] == -1 and ahead[F["aim_point"]] == -1  # no mesh off Dust II
    assert mate[F["is_enemy"]] == 0 and mate[F["yaw_off_deg"]] == pytest.approx(90.0, abs=1e-4)
    assert mate[F["in_fov"]] == 0  # 90 deg > the 53.13 deg half-width
    assert abs(behind[F["yaw_off_deg"]]) == pytest.approx(180.0, abs=1e-4) and behind[F["in_fov"]] == 0
    assert ego_gt.tolist() == [0.0, 0.0, 90.0]


def test_field_of_view_follows_zoom_and_crouch_lowers_the_aim_point() -> None:
    target = _p(5, 2, 1000.0 * math.cos(math.radians(30)), 1000.0 * math.sin(math.radians(30)))
    unscoped = LiveServerSnapshot(map_name="de_test", players=(_p(0, 3, 0, 0), target))
    scoped = LiveServerSnapshot(
        map_name="de_test",
        players=(_p(0, 3, 0, 0, is_scoped=True, zoom_level=1.0, active_weapon_id=9), target),
    )
    assert player_ground_truth(unscoped, 0)[0][0, F["in_fov"]] == 1
    rows, ego_gt = player_ground_truth(scoped, 0)
    assert rows[0, F["in_fov"]] == 0  # 40 deg (4:3) zoom: ~25 deg half-width at 16:9
    assert ego_gt.tolist() == [1.0, 1.0, 40.0]
    crouched = LiveServerSnapshot(map_name="de_test", players=(_p(0, 3, 0, 0), _p(5, 2, 1000.0, 0.0, duck_amount=1.0)))
    assert player_ground_truth(crouched, 0)[0][0, F["height_rel_eye"]] == pytest.approx(61 - 17 - 64, abs=1e-4)


def test_missing_ego_gives_empty_rows() -> None:
    rows, ego_gt = player_ground_truth(LiveServerSnapshot(players=(_p(3, 2, 0, 0),)), 0)
    assert not rows.any() and not ego_gt.any()


def test_dust2_line_of_sight_picks_the_first_clear_aim_point() -> None:
    pytest.importorskip("cs2rl_sim_core")
    from cs2rl.live.protocol import _get_dust2_sim_los_checker

    if _get_dust2_sim_los_checker() is None:
        pytest.skip("Dust II collision mesh not available")
    ego = _p(0, 3, 1420.0, 1280.0, -4.0)  # A long duel CT spawn
    snap = LiveServerSnapshot(
        map_name="de_dust2",
        players=(ego, _p(4, 2, 1520.0, 1280.0, -4.0), _p(6, 2, 1420.0, 1280.0, -1500.0)),
    )
    rows, _ = player_ground_truth(snap, 0)
    near, buried = rows[0], rows[1]
    assert near[F["clear"]] == 1 and near[F["aim_point"]] == 0  # head in clear sight
    assert buried[F["clear"]] == 0 and buried[F["aim_point"]] == -1  # under the map: no clear point
    assert np.isfinite(rows).all()
