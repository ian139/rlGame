"""Unit tests for cs2rl.sim.traces on small synthetic parquet fixtures (no real dataset needed)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cs2rl.data.schema import BUTTON_INDEX, BUTTON_NAMES
from cs2rl.sim import traces

EVENT_DEFAULTS = dict(
    round_idx=0, player_id=None, attacker_id=None, weapon_id=None, headshot=None, penetrated=None,
    dmg_health=None, dmg_armor=None, hitgroup=None, distance_units=None,
)  # fmt: skip
EVENT_DTYPES = dict(
    tick="int64", round_idx="int32", event="string", player_id="UInt16", attacker_id="UInt16", weapon_id="UInt16",
    headshot="boolean", penetrated="Int32", dmg_health="Int32", dmg_armor="Int32", hitgroup="string",
    distance_units="float64",
)  # fmt: skip


def player_frame(player_id: int, n: int, x0: float = 0.0, speed: float = 2.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """States and actions for one player walking along +X at `speed` units per tick, ticks 0..n-1."""
    tick = np.arange(n, dtype=np.int64)
    pos_x = (x0 + speed * tick).astype(np.float32)
    states = pd.DataFrame(
        dict(
            tick=tick,
            player_id=np.uint16(player_id),
            round_idx=np.int32(0),
            pitch=np.float32(0),
            yaw=np.float32(0),
            pos_x=pos_x,
            pos_y=np.float32(0),
            pos_z=np.float32(0),
            vel_x=np.float32(speed * 64),
            vel_y=np.float32(0),
            vel_z=np.float32(0),
            grounded=True,
            duck_amount=np.float32(0),
            active_weapon_id=np.uint16(7),
            is_reloading=False,
            ammo_clip=np.uint16(30),
            player_alive=True,
            health=np.uint16(100),
            armor_value=np.uint16(100),
            has_helmet=True,
            flash_duration=np.float32(0),
            is_scoped=False,
            zoom_level=np.uint8(0),
            team_num=np.uint8(2 + player_id % 2),
        )
    )
    actions = pd.DataFrame(dict(tick=tick, player_id=np.uint16(player_id), delta_pitch=np.float32(0), delta_yaw=np.float32(0)))
    for b in BUTTON_NAMES:
        actions[b] = b == "forward"
    return states, actions


def write_match(root: Path, match_id: str, frames: list[tuple[pd.DataFrame, pd.DataFrame]], events: list[dict]) -> Path:
    d = root / f"match={match_id}"
    d.mkdir(parents=True)
    pd.concat([f[0] for f in frames], ignore_index=True).to_parquet(d / "states.parquet")
    pd.concat([f[1] for f in frames], ignore_index=True).to_parquet(d / "actions.parquet")
    ev = pd.DataFrame([{**EVENT_DEFAULTS, **e} for e in events], columns=list(EVENT_DTYPES)).astype(EVENT_DTYPES)
    ev.to_parquet(d / "events.parquet")
    return d


def test_loader_raises_on_empty_or_missing(tmp_path):
    states, actions = player_frame(0, 4)
    empty = write_match(tmp_path, "empty", [(states.iloc[:0], actions.iloc[:0])], [])
    with pytest.raises(ValueError, match="no rows"):
        traces.MatchTrace(empty)
    with pytest.raises(FileNotFoundError):
        traces.MatchTrace(tmp_path / "match=absent")
    with pytest.raises(FileNotFoundError):
        traces.list_matches(tmp_path / "nothing_here")
    mismatched = write_match(tmp_path, "mismatch", [(states, actions.iloc[:2])], [])
    with pytest.raises(ValueError, match="rows"):
        traces.MatchTrace(mismatched)


def test_loader_sorts_rows_and_keeps_null_buttons(tmp_path):
    s0, a0 = player_frame(0, 6)
    s1, a1 = player_frame(1, 6, x0=100.0)
    for b in BUTTON_NAMES:
        a1[b] = pd.array([pd.NA] * 6, dtype="boolean")
    # Interleave by tick, the opposite of the per-player order the loader builds.
    states = pd.concat([s0, s1]).sort_values(["tick", "player_id"], ascending=[False, True])
    actions = pd.concat([a0, a1]).sort_values(["tick", "player_id"], ascending=[False, True])
    match = traces.MatchTrace(write_match(tmp_path, "m", [(states, actions)], []))
    assert match.match_id == "m" and match.num_rows == 12
    assert sorted(match.tracks) == [0, 1]
    assert np.array_equal(match.tracks[1].tick, np.arange(6))
    assert np.allclose(match.tracks[1].pos[:, 0], 100.0 + 2.0 * np.arange(6))
    assert match.tracks[0].buttons_valid.all() and match.tracks[0].buttons[:, BUTTON_INDEX["forward"]].all()
    assert not match.tracks[1].buttons_valid.any() and not match.tracks[1].buttons.any()
    assert np.array_equal(match.tracks[0].index_of(np.array([3, 99])), [3, -1])


def test_segments_respect_freeze_teleport_death_round_and_weapon(tmp_path):
    n = 1000
    states, actions = player_frame(0, n)
    # teleport between ticks 299 and 300
    states.loc[states.tick >= 300, "pos_x"] += 500.0
    states.loc[states.tick == 300, "vel_x"] = 500.0 * 64
    # dead on ticks 500..559
    states.loc[states.tick.between(500, 559), "player_alive"] = False
    # round 1 starts at tick 700, its freeze time ends at tick 720
    states.loc[states.tick >= 700, "round_idx"] = 1
    # weapon switch at tick 900
    states.loc[states.tick >= 900, "active_weapon_id"] = 4
    actions.loc[actions.tick.between(110, 112), "jump"] = True
    events = [
        dict(tick=10, event="round_freeze_end", round_idx=0),
        dict(tick=720, event="round_freeze_end", round_idx=1),
        dict(tick=400, event="player_hurt", player_id=0, attacker_id=1, weapon_id=7, dmg_health=10, dmg_armor=0, hitgroup="chest"),
    ]
    match = traces.MatchTrace(write_match(tmp_path, "seg", [(states, actions)], events))
    seg, stats = traces.cut_movement_segments(match, window=64, stride=32)

    assert len(seg) >= 8 and stats["windows_kept"] == len(seg)
    assert seg.pos.shape == (len(seg), 64, 3) and seg.buttons.shape == (len(seg), 64, 12)
    first, last = seg.tick[:, 0], seg.tick[:, -1]
    assert (np.diff(seg.tick, axis=1) == 1).all()
    # every clean region produced at least one window, so the exclusions below are not vacuous
    for lo, hi in ((10, 299), (301, 499), (560, 699), (720, 899)):
        assert ((first >= lo) & (last <= hi)).any(), (lo, hi)
    assert first.min() == 10  # nothing inside the freeze time of round 0
    assert not ((first <= 300) & (last >= 300)).any()  # the teleport arrival tick is in no window
    assert np.linalg.norm(np.diff(seg.pos, axis=1), axis=2).max() < traces.TELEPORT_UNITS
    assert np.abs(seg.vel).max() < 1000.0
    assert not ((first <= 559) & (last >= 500)).any()  # no dead ticks
    assert not ((first < 700) & (last >= 700)).any()  # no round crossing
    assert not ((first >= 700) & (first < 720)).any()  # nothing inside the freeze time of round 1
    assert set(seg.round_idx[first >= 700].tolist()) == {1} and set(seg.round_idx[first < 700].tolist()) == {0}
    # the window that straddles the weapon switch is dropped, the ones on either side are kept
    assert stats["windows_weapon_change"] >= 1
    assert not ((first < 900) & (last >= 900)).any()
    assert set(seg.weapon_id[first >= 900].tolist()) == {4} and set(seg.weapon_id[last < 900].tolist()) == {7}
    assert stats["ticks_dead"] == 60 and stats["ticks_freeze_or_unknown_round"] == 30 and stats["ticks_teleport"] == 1
    # hurt windows are kept and flagged; the lookback also flags the window that starts just after
    hit = (first <= 400) & (last >= 400)
    assert hit.any() and seg.hurt_ticks[hit].sum() == hit.sum() and not seg.not_hurt[hit].any()
    assert seg.hurt_ticks.sum() == hit.sum()
    after = (first > 400) & (first <= 400 + traces.HURT_LOOKBACK_TICKS)
    assert after.any() and not seg.not_hurt[after].any()
    assert seg.not_hurt[last < 400].all() and (last < 400).any()
    # labels
    jumped = (first <= 110) & (last >= 110)
    assert jumped.any() and seg.any_jump[jumped].all() and not seg.any_jump[~jumped & ((first > 112) | (last < 110))].any()
    assert (seg.stratum[jumped] == traces.STRATA.index("jump")).all()
    assert (seg.stratum[~seg.any_jump] == traces.STRATA.index("run")).all()
    assert np.allclose(seg.mean_speed, 128.0) and np.allclose(seg.frac_grounded, 1.0)


def test_round_without_freeze_end_is_dropped(tmp_path):
    states, actions = player_frame(0, 300)
    match = traces.MatchTrace(write_match(tmp_path, "nofreeze", [(states, actions)], []))
    seg, stats = traces.cut_movement_segments(match, window=64, stride=32)
    assert len(seg) == 0 and stats["ticks_freeze_or_unknown_round"] == 300
    assert seg.pos.shape == (0, 64, 3)


def test_split_is_deterministic_and_disjoint_by_match():
    ids = [f"{i:010x}" for i in range(400)]
    first = {m: traces.match_split(m) for m in ids}
    assert first == {m: traces.match_split(m) for m in ids}
    train = {m for m, s in first.items() if s == "train"}
    heldout = {m for m, s in first.items() if s == "heldout"}
    assert train and heldout and not (train & heldout) and len(train) + len(heldout) == len(ids)
    assert 0.6 < len(train) / len(ids) < 0.8


def test_stratified_sample_is_deterministic_and_keeps_rare_strata(tmp_path):
    states, actions = player_frame(0, 4000)
    actions.loc[actions.tick.between(1000, 1002), "jump"] = True
    actions.loc[actions.tick.between(2000, 2100), "walk"] = True
    events = [dict(tick=0, event="round_freeze_end", round_idx=0)]
    match = traces.MatchTrace(write_match(tmp_path, "strat", [(states, actions)], events))
    seg, _ = traces.cut_movement_segments(match, window=64, stride=32)
    counts = np.bincount(seg.stratum, minlength=len(traces.STRATA))
    jump, walk, run = (traces.STRATA.index(k) for k in ("jump", "walk", "run"))
    assert counts[jump] == 2 and counts[walk] >= 3 and counts[run] > 60
    a = traces.sample_stratified(seg, 20, seed_key="strat")
    b = traces.sample_stratified(seg, 20, seed_key="strat")
    assert len(a) == 20 and np.array_equal(a.tick, b.tick)
    kept = np.bincount(a.stratum, minlength=len(traces.STRATA))
    assert kept[jump] == counts[jump] and kept[walk] == counts[walk]  # rare strata kept whole
    assert kept[run] == 20 - counts[jump] - counts[walk]
    assert not np.array_equal(a.tick, traces.sample_stratified(seg, 20, seed_key="other").tick)
    assert traces.sample_stratified(seg, 10_000, seed_key="strat") is seg


def _combat_match(tmp_path) -> traces.MatchTrace:
    victim, v_act = player_frame(0, 200)
    attacker, a_act = player_frame(1, 200, x0=300.0, speed=0.0)
    attacker["pos_y"] = np.float32(400.0)
    attacker["active_weapon_id"] = np.uint16(60)  # M4A1-S, reported as 16 by the hurt event
    attacker["duck_amount"] = np.float32(1.0)
    # tick 50: one armored chest hit 100/100 -> 73/96
    victim.loc[victim.tick >= 50, ["health", "armor_value"]] = [73, 96]
    # tick 80: two hits in the same tick, 73/96 -> 46/92 -> 19/88
    victim.loc[victim.tick >= 80, ["health", "armor_value"]] = [19, 88]
    # tick 120: lethal headshot through a wall, then dead
    victim.loc[victim.tick >= 120, ["health", "armor_value", "player_alive"]] = [0, 0, False]
    # the attacker fires at 50, 56 and 80; the clip drops on the fire tick
    attacker["ammo_clip"] = (20 - (attacker.tick >= 50) - (attacker.tick >= 56) - (attacker.tick >= 80)).astype(np.uint16)
    a_act["delta_pitch"] = (-0.01 * a_act.tick).astype(np.float32)
    hurt = dict(event="player_hurt", player_id=0, attacker_id=1, weapon_id=16)
    events = [
        dict(tick=0, event="round_freeze_end"),
        dict(tick=50, event="weapon_fire", player_id=1, weapon_id=60),
        dict(tick=50, **hurt, dmg_health=27, dmg_armor=4, hitgroup="chest", distance_units=1.0),
        dict(tick=56, event="weapon_fire", player_id=1, weapon_id=60),
        dict(tick=80, event="weapon_fire", player_id=1, weapon_id=60),
        dict(tick=80, **hurt, dmg_health=27, dmg_armor=4, hitgroup="stomach", distance_units=1.0),
        dict(tick=80, **hurt, dmg_health=27, dmg_armor=4, hitgroup="left_arm", distance_units=1.0),
        dict(tick=90, event="player_hurt", player_id=0, attacker_id=1, weapon_id=44, dmg_health=1, dmg_armor=0, hitgroup="generic"),
        dict(tick=100, event="player_hurt", player_id=0, attacker_id=0, weapon_id=44, dmg_health=1, dmg_armor=0, hitgroup="generic"),
        dict(tick=110, event="player_hurt", player_id=0, weapon_id=0, dmg_health=1, dmg_armor=0, hitgroup="generic"),
        dict(tick=120, **hurt, dmg_health=130, dmg_armor=0, hitgroup="head", distance_units=1.0),
        dict(tick=120, event="player_death", player_id=0, attacker_id=1, weapon_id=60, headshot=True, penetrated=1),
    ]
    return traces.MatchTrace(write_match(tmp_path, "combat", [(victim, v_act), (attacker, a_act)], events))


def test_damage_join_uses_pre_hit_state(tmp_path):
    match = _combat_match(tmp_path)
    dmg, stats = traces.build_damage_table(match)
    assert stats == {"hurt_events": 7, "dropped_no_attacker_or_self": 2, "dropped_no_state_row": 0, "rows": 5}
    assert dmg["tick"].tolist() == [50, 80, 80, 90, 120]
    # armor and health are those of tick-1, not the post-hit values on the event tick
    assert dmg["victim_armor_before"].tolist() == [100, 96, 92, 88, 88]
    assert dmg["victim_health_before"].tolist() == [100, 73, 46, 19, 19]
    assert dmg["same_tick_hit_index"].tolist() == [0, 0, 1, 0, 0]
    assert dmg["victim_has_helmet_before"].all()
    assert dmg["weapon_id"].tolist() == [16, 16, 16, 44, 16] and (dmg["attacker_weapon_id"] == 60).all()
    assert [traces.HITGROUP_NAMES[h] for h in dmg["hitgroup"]] == ["chest", "stomach", "left_arm", "generic", "head"]
    assert dmg["killed"].tolist() == [False, False, False, False, True]
    assert dmg["headshot"].tolist() == [-1, -1, -1, -1, 1] and dmg["penetrated"].tolist() == [-1, -1, -1, -1, 1]
    # victim at (2*tick, 0, 0), attacker at (300, 400, 0)
    assert np.allclose(dmg["distance_recomputed"][0], np.hypot(300.0 - 100.0, 400.0))
    assert np.allclose(dmg["victim_pos"][0], [100.0, 0.0, 0.0]) and np.allclose(dmg["attacker_pos"][0], [300.0, 400.0, 0.0])
    assert np.allclose(dmg["attacker_speed"], 0.0) and dmg["attacker_grounded"].all()
    assert set(dmg["match_id"].tolist()) == {"combat"}

    los, los_stats = traces.build_los_pairs(dmg)
    # the grenade hit and the wallbang kill are excluded
    assert los_stats["dropped_not_bullet"] == 1 and los_stats["dropped_penetrated"] == 1 and los_stats["rows"] == 3
    assert los["tick"].tolist() == [50, 80, 80] and not los["penetrated_known"].any()
    assert np.allclose(los["attacker_eye"][0], [300.0, 400.0, traces.EYE_DUCK])
    assert np.allclose(los["victim_chest"][0], [100.0, 0.0, traces.CHEST_STAND])


def test_fire_table(tmp_path):
    match = _combat_match(tmp_path)
    fire, stats = traces.build_fire_table(match)
    assert stats == {"fire_events": 3, "dropped_no_state_row": 0, "rows": 3}
    assert fire["tick"].tolist() == [50, 56, 80] and (fire["weapon_id"] == 60).all() and (fire["player_id"] == 1).all()
    assert fire["ammo_before"].tolist() == [20, 19, 18] and fire["ammo_after"].tolist() == [19, 18, 17]
    assert fire["ticks_since_prev_shot"].tolist() == [-1, 6, 24]
    assert fire["view_delta_pitch"].shape == (3, traces.VIEW_DELTA_TICKS)
    assert np.allclose(fire["view_delta_pitch"][0], -0.01 * np.arange(51, 59))
    assert np.allclose(fire["view_delta_yaw"], 0.0) and np.allclose(fire["duck_amount"], 1.0)


def test_verify_alignment_reports_lag_zero_on_consistent_data(tmp_path):
    n = 200
    states, actions = player_frame(0, n, speed=0.0)
    # still and keyless until tick 100, then forward is held and the same row already moves
    go = states.tick >= 100
    states.loc[go, "pos_x"] = (2.0 * (states.tick[go] - 99)).astype(np.float32)
    states["vel_x"] = np.concatenate([[0.0], np.diff(states.pos_x.to_numpy()) * 64]).astype(np.float32)
    actions["forward"] = go.to_numpy()
    # jump pressed on tick 150 and airborne on the same row
    actions.loc[actions.tick == 150, "jump"] = True
    air = states.tick.between(150, 160)
    states.loc[air, "grounded"] = False
    # rises 4 units per tick while airborne and then stays on a ledge
    states["pos_z"] = (4.0 * np.clip(states.tick.to_numpy() - 149, 0, 11)).astype(np.float32)
    states["vel_z"] = np.concatenate([[0.0], np.diff(states.pos_z.to_numpy()) * 64]).astype(np.float32)
    states["yaw"] = (0.5 * states.tick).astype(np.float32)
    actions["delta_yaw"] = np.float32(0.5)
    match = traces.MatchTrace(write_match(tmp_path, "align", [(states, actions)], []))
    report = traces.verify_alignment(match)
    assert report["tick_gaps"] == 0 and report["checked_steps"] == n - 1
    assert report["forward_lag_hist"] == {0: 1} and report["jump_lag_hist"] == {0: 1}
    assert report["max_abs_delta_yaw_error_deg"] < 1e-4
    assert report["max_abs_vel_minus_finite_difference"] < 1e-3


def _windows_touching(seg, player_id: int, lo: int, hi: int) -> np.ndarray:
    """[S] bool: segments of `player_id` that contain any tick in lo..hi."""
    return (seg.player_id == player_id) & (seg.tick[:, 0] <= hi) & (seg.tick[:, -1] >= lo)


def test_plant_and_defuse_are_masked_from_the_end_events_alone(tmp_path):
    # Most matches have bomb_planted / bomb_defused but no begin events at all.
    n = 1600
    planter = player_frame(0, n)
    bystander = player_frame(1, n, x0=5000.0)
    events = [
        dict(tick=0, event="round_freeze_end"),
        dict(tick=400, event="bomb_planted", player_id=0),
        dict(tick=1300, event="bomb_defused", player_id=0),
    ]
    match = traces.MatchTrace(write_match(tmp_path, "plant", [planter, bystander], events))
    seg, stats = traces.cut_movement_segments(match, window=64, stride=32)
    plant = (400 - traces.PLANT_TICKS, 400)
    defuse = (1300 - traces.DEFUSE_TICKS, 1300)
    assert stats["ticks_plant_defuse"] == traces.PLANT_TICKS + 1 + traces.DEFUSE_TICKS + 1
    assert stats["plants_without_begin_event"] == 1 and stats["defuses_without_begin_event"] == 1
    assert not _windows_touching(seg, 0, *plant).any() and not _windows_touching(seg, 0, *defuse).any()
    # the planter's ticks outside the two spans are kept, and so is the other player throughout
    for lo, hi in ((0, plant[0] - 1), (401, defuse[0] - 1), (1301, n - 1)):
        assert ((seg.player_id == 0) & (seg.tick[:, 0] >= lo) & (seg.tick[:, -1] <= hi)).any(), (lo, hi)
    assert _windows_touching(seg, 1, *plant).any() and _windows_touching(seg, 1, *defuse).any()


def test_begin_events_bound_the_mask_and_catch_aborted_plants(tmp_path):
    events = [
        dict(tick=0, event="round_freeze_end"),
        dict(tick=300, event="bomb_beginplant", player_id=0),  # aborted: no bomb_planted follows in time
        dict(tick=700, event="bomb_beginplant", player_id=0),
        dict(tick=800, event="bomb_planted", player_id=0),
        dict(tick=1000, event="bomb_begindefuse", player_id=0),
        dict(tick=1100, event="bomb_defused", player_id=0),
    ]
    match = traces.MatchTrace(write_match(tmp_path, "begin", [player_frame(0, 1400)], events))
    seg, stats = traces.cut_movement_segments(match, window=64, stride=32)
    # 300..510 (cap), 700..800 and 1000..1100, not the full caps before the end events
    assert stats["ticks_plant_defuse"] == (traces.PLANT_TICKS + 1) + 101 + 101
    assert stats["plants_without_begin_event"] == 0 and stats["defuses_without_begin_event"] == 0
    for lo, hi in ((300, 300 + traces.PLANT_TICKS), (700, 800), (1000, 1100)):
        assert not _windows_touching(seg, 0, lo, hi).any()
    assert ((seg.tick[:, 0] >= 801) & (seg.tick[:, -1] <= 999)).any()  # between plant and defuse


def test_vertical_steps_and_air_duck_shifts_stay_inside_a_window(tmp_path):
    n = 900
    states, actions = player_frame(0, n)
    z = np.zeros(n, dtype=np.float32)
    z[100:] += 12.0  # a 12 u stair step taken in one tick, on the ground
    # a jump: airborne on ticks 200..229, ducking in the air at tick 210 moves the feet up 15 u
    z[210:] += 15.0
    states.loc[states.tick.between(200, 229), "grounded"] = False
    states.loc[states.tick.between(210, 229), "duck_amount"] = np.float32(1.0)
    z[500:] += 100.0  # vertical teleport
    states["pos_z"] = z
    states["vel_z"] = np.concatenate([[0.0], np.diff(z) * 64]).astype(np.float32)
    states.loc[states.tick >= 700, "pos_x"] += 500.0  # horizontal teleport
    events = [dict(tick=0, event="round_freeze_end")]
    match = traces.MatchTrace(write_match(tmp_path, "steps", [(states, actions)], events))
    seg, stats = traces.cut_movement_segments(match, window=64, stride=32)
    first, last = seg.tick[:, 0], seg.tick[:, -1]
    dz = np.abs(np.diff(seg.pos[:, :, 2], axis=1))

    assert stats["ticks_teleport"] == 2
    assert not ((first <= 500) & (last >= 500)).any() and not ((first <= 700) & (last >= 700)).any()
    # the step and the air-duck shift are inside windows, not at a window start, with their vel_z spike
    step = (first < 100) & (last >= 100)
    air_duck = (first < 210) & (last >= 210)
    assert step.any() and air_duck.any()
    assert np.isclose(dz[step].max(), 12.0) and np.isclose(dz[air_duck].max(), 15.0)
    assert np.isclose(seg.vel[air_duck][:, :, 2].max(), 15.0 * 64)
    assert dz.max() < traces.TELEPORT_Z_UNITS
    assert np.hypot(*np.moveaxis(np.diff(seg.pos[:, :, :2], axis=1), 2, 0)).max() < traces.TELEPORT_UNITS
    # the timing check uses the same rule: only the two teleports are excluded
    assert traces.verify_alignment(match)["checked_steps"] == n - 1 - 2


def test_segments_carry_scope_state(tmp_path):
    states, actions = player_frame(0, 600)
    states["active_weapon_id"] = np.uint16(9)  # AWP: 200 u/s unscoped, 100 u/s scoped
    states.loc[states.tick.between(100, 299), ["is_scoped", "zoom_level"]] = [True, 1]
    states.loc[states.tick.between(200, 299), "zoom_level"] = 2
    events = [dict(tick=0, event="round_freeze_end")]
    match = traces.MatchTrace(write_match(tmp_path, "scope", [(states, actions)], events))
    seg, _ = traces.cut_movement_segments(match, window=64, stride=32)
    assert seg.is_scoped.shape == seg.tick.shape and seg.zoom_level.dtype == np.uint8
    assert np.array_equal(seg.is_scoped, (seg.tick >= 100) & (seg.tick <= 299))
    assert np.array_equal(seg.zoom_level, (seg.tick >= 100).astype(int) + (seg.tick >= 200) - 2 * (seg.tick >= 300))
    assert np.allclose(seg.frac_scoped, seg.is_scoped.mean(axis=1))
    # windows of both regimes and windows that straddle a scope change are all present
    assert (seg.frac_scoped == 0).any() and (seg.frac_scoped == 1).any()
    assert ((seg.frac_scoped > 0) & (seg.frac_scoped < 1)).any()
    assert len(traces.sample_stratified(seg, 4, seed_key="scope").is_scoped) == 4


def test_damage_table_reports_the_state_health_loss_not_the_event_value(tmp_path):
    victim, v_act = player_frame(0, 100)
    attacker, a_act = player_frame(1, 100, x0=300.0, speed=0.0)
    # tick 50: the event says 27 but the state drops by 28 (seen in 29% of real hits); armor is exact
    victim.loc[victim.tick >= 50, ["health", "armor_value"]] = [72, 96]
    # tick 70: two hits of 20 in one tick, the state drops by 41
    victim.loc[victim.tick >= 70, ["health", "armor_value"]] = [31, 90]
    hurt = dict(event="player_hurt", player_id=0, attacker_id=1, weapon_id=7, hitgroup="chest", distance_units=1.0)
    events = [
        dict(tick=50, **hurt, dmg_health=27, dmg_armor=4),
        dict(tick=70, **hurt, dmg_health=20, dmg_armor=3),
        dict(tick=70, **hurt, dmg_health=20, dmg_armor=3),
    ]
    match = traces.MatchTrace(write_match(tmp_path, "offbyone", [(victim, v_act), (attacker, a_act)], events))
    dmg, _ = traces.build_damage_table(match)
    assert dmg["dmg_health"].tolist() == [27, 20, 20]
    assert dmg["victim_health_before"].tolist() == [100, 72, 52]
    assert dmg["victim_health_after"].tolist() == [72, 31, 31] and dmg["victim_armor_after"].tolist() == [96, 90, 90]
    assert dmg["same_tick_hits"].tolist() == [1, 2, 2] and dmg["same_tick_hit_index"].tolist() == [0, 0, 1]
    single = dmg["same_tick_hits"] == 1
    assert (dmg["victim_health_before"] - dmg["victim_health_after"])[single].tolist() == [28]
    assert (dmg["victim_armor_before"] - dmg["victim_armor_after"])[single].tolist() == [4]

    # the older fixture: after-state and hit counts, including hurts that have no row (self, world)
    dmg, _ = traces.build_damage_table(_combat_match(tmp_path / "c"))
    assert dmg["victim_health_after"].tolist() == [73, 19, 19, 19, 0]
    assert dmg["same_tick_hits"].tolist() == [1, 2, 2, 1, 1]
    assert np.allclose(dmg["victim_pos_prev"][0], [98.0, 0.0, 0.0]) and np.allclose(dmg["attacker_pos_prev"][0], [300.0, 400.0, 0.0])


def _wall(x: float, top: float) -> np.ndarray:
    """Two triangles filling the plane y = 200 for x in +-2000 and z from -100 to `top`."""
    a, b, c, d = (-2000.0, 200.0, -100.0), (2000.0, 200.0, -100.0), (2000.0, 200.0, top), (-2000.0, 200.0, top)
    return np.array([[a, b, c], [a, c, d]])


def test_los_pairs_aim_by_hitgroup_and_any_point_label(tmp_path):
    dmg, _ = traces.build_damage_table(_combat_match(tmp_path))
    los, _ = traces.build_los_pairs(dmg)
    points = len(traces.BODY_POINT_NAMES)
    assert los["victim_points"].shape == (3, points, 3) and los["victim_points_prev"].shape == (3, points, 3)
    # hitgroups chest, stomach, left_arm -> chest, stomach, chest points; victim stands at (2*tick, 0, 0)
    assert [traces.BODY_POINT_NAMES[i] for i in los["body_point"]] == ["chest", "stomach", "chest"]
    stomach = traces.BODY_STAND[traces.BODY_POINT_NAMES.index("stomach")]
    assert np.allclose(los["victim_target"], [[100.0, 0.0, traces.CHEST_STAND], [160.0, 0.0, stomach], [160.0, 0.0, traces.CHEST_STAND]])
    assert np.allclose(los["victim_points"][0, :, 2], traces.BODY_STAND) and np.allclose(los["victim_points"][0, :, 0], 100.0)
    assert np.allclose(los["victim_points_prev"][0, :, 0], 98.0)
    assert np.allclose(los["attacker_eye_prev"], los["attacker_eye"]) and np.allclose(los["attacker_eye"][:, 2], traces.EYE_DUCK)
    head = traces.HITGROUP_CODE["head"]
    assert traces.BODY_POINT_NAMES[traces.HITGROUP_BODY_POINT[head]] == "head" and len(traces.HITGROUP_BODY_POINT) == len(traces.HITGROUP_NAMES)

    # Eye at z 46, wall halfway. A wall up to z 52 hides chest, stomach and legs but not the head
    # (the sight line to the head crosses the wall at z ~55); a wall up to z 200 hides everything.
    eye, pts = los["attacker_eye"][0], los["victim_points"][0]
    low, high = _wall(0.0, 52.0), _wall(0.0, 200.0)
    assert [traces.segment_blocked(low, eye, p) for p in pts] == [False, True, True, True]
    assert all(traces.segment_blocked(high, eye, p) for p in pts)
    assert not traces.segment_blocked(high, eye, eye + [50.0, -50.0, 0.0])  # stops short of the wall
    rates = traces.los_blocked_rates(los, low)
    assert rates["penetration_unknown"] == {"n": 3, "chest": 1.0, "target": 1.0, "any": 0.0}
    assert rates["penetrated_known"]["n"] == 0
    assert traces.los_blocked_rates(los, high)["penetration_unknown"]["any"] == 1.0
