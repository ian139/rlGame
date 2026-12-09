"""Human-prior converter, dataset builder and set policy, on synthetic fixtures (no real dataset)."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

pytest.importorskip("cs2rl_sim_core", reason="build rust/cs2sim_core with `maturin develop --release`")

import cs2rl_sim_core as core  # noqa: E402

from cs2rl.data.schema import BUTTON_INDEX, BUTTON_NAMES  # noqa: E402
from cs2rl.live.scenarios import DUST2_DENSE_DUELS  # noqa: E402
from cs2rl.sim import human_prior as hp  # noqa: E402
from cs2rl.sim import human_prior_eval as ev  # noqa: E402
from cs2rl.sim.assets import load_collision_mesh, resolve_collision_path  # noqa: E402
from cs2rl.sim.env import PF  # noqa: E402
from cs2rl.sim.human_prior_policy import (  # noqa: E402
    HISTORY_OFFSETS,
    OBS_OTHER,
    OBS_SELF,
    OBS_SOUND,
    HumanPriorHistoryPolicy,
    HumanPriorPolicy,
    ObsHistory,
)
from cs2rl.sim.scenarios import CT_SPAWNS, T_SPAWNS  # noqa: E402

needs_mesh = pytest.mark.skipif(not resolve_collision_path().is_file(), reason="Dust2 collision mesh is not on this machine")

# Five T and five CT standing spots; the first two pairs have a clear sightline to each other.
T_POS = [next(s.pos for s in d.spawns if s.team == "T") for d in DUST2_DENSE_DUELS] + [T_SPAWNS[0]]
CT_POS = [next(s.pos for s in d.spawns if s.team == "CT") for d in DUST2_DENSE_DUELS] + [CT_SPAWNS[0]]


@pytest.fixture(scope="module")
def mesh():
    return load_collision_mesh()


def facing(a, b) -> float:
    return float(np.degrees(np.arctan2(b[1] - a[1], b[0] - a[0])))


def scene(rng: np.random.Generator, steps: int, n_t: int = 5, n_ct: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """`[steps, P, PLAYER_FEATS]` player rows (Ts then CTs) and the team per slot.

    Duel pairs look at each other, then turn away and back, one player dies midway, some
    run, some shoot and some hold the walk key, so spotting, both memories and the sound
    cues are all exercised.
    """
    pos = np.array(T_POS[:n_t] + CT_POS[:n_ct], dtype=np.float32)
    team = np.array([2] * n_t + [3] * n_ct)
    foe = [n_t + min(i, n_ct - 1) for i in range(n_t)] + [min(i, n_t - 1) for i in range(n_ct)]
    rows = np.zeros((steps, len(team), core.PLAYER_FEATS), dtype=np.float32)
    for s in range(steps):
        for i in range(len(team)):
            r = rows[s, i]
            r[PF["active"]], r[PF["team"]], r[PF["alive"]], r[PF["health"]] = 1, team[i], 1, 100 - i
            r[PF["pos"] : PF["pos"] + 3] = pos[i] + (s * 2.0 if i % 3 == 0 else 0.0) * np.array([1, 0, 0], dtype=np.float32)
            away = 150.0 if (s // 3 + i) % 2 else 0.0  # look at the foe on some steps, away on others
            r[PF["yaw"]] = facing(pos[i], pos[foe[i]]) + away + rng.uniform(-5, 5)
            r[PF["pitch"]] = rng.uniform(-10, 10)
            r[PF["grounded"]] = 1
            r[PF["vel"] : PF["vel"] + 2] = (240.0, 0.0) if i % 2 == 0 else (0.0, 0.0)
            r[PF["weapon"]] = (7, 9, 42, 16, 4)[i % 5]
            r[PF["clip"]] = 10 + i
            r[PF["shots_fired"]] = float((s + i) % 4 == 0)
            r[core.PF_WALK_HELD] = float(i % 4 == 0 and s % 2 == 0)
    rows[steps // 2 :, 1, PF["alive"]] = 0  # a T dies
    return rows, team


def run(conv: hp.HumanObsConverter, rows: np.ndarray) -> list[np.ndarray]:
    out = []
    for s in range(len(rows)):
        conv.players[:] = 0
        conv.players[0, : rows.shape[1]] = rows[s]
        obs, _, _ = conv.observe(s, s == 0)
        out.append(obs[0].copy())
    return out


@needs_mesh
@pytest.mark.parametrize(("n_t", "n_ct", "scramble"), [(5, 5, False), (4, 5, False), (5, 5, True)])
def test_permuted_observation_equals_direct_per_ego_call(mesh, n_t, n_ct, scramble):
    rng = np.random.default_rng(0)
    rows, team = scene(rng, steps=8, n_t=n_t, n_ct=n_ct)
    if scramble:  # teams interleaved in the slots, so every ego needs a real permutation
        perm = rng.permutation(len(team))
        rows, team = rows[:, perm], team[perm]
    n = len(team)
    team_p = np.zeros(hp.MAX_PLAYERS, dtype=np.int64)
    team_p[:n] = team
    order = hp.ego_other_order(team_p, team_p > 0)
    batch = [hp.ego_ordered(o, order) for o in run(hp.HumanObsConverter(1, mesh=mesh), rows)]

    seen = dict(visible=0, remembered=0, heard=0, steps=0, shots=0, changed=0)
    for k in range(n):
        mates = [j for j in range(n) if j != k and team[j] == team[k]]
        foes = [j for j in range(n) if team[j] != team[k]]
        assert list(order[k, : n - 1]) == mates + foes
        direct = run(hp.HumanObsConverter(1, mesh=mesh), rows[:, [k, *mates, *foes]])
        for s in range(len(rows)):
            np.testing.assert_allclose(batch[s][k], direct[s][0], atol=1e-6, err_msg=f"ego {k} step {s}")
            if rows[s, k, PF["alive"]] == 0:
                assert not batch[s][k].any()
                continue
            blocks = batch[s][k][OBS_SELF : OBS_SELF + 9 * OBS_OTHER].reshape(9, OBS_OTHER)
            assert list(blocks[:, 0]) == [1.0] * (n - 1) + [0.0] * (10 - n)
            assert list(blocks[: n - 1, 1]) == [0.0] * len(mates) + [1.0] * len(foes)
            enemy = blocks[len(mates) : n - 1]
            seen["visible"] += int(enemy[:, 3].sum())
            seen["remembered"] += int(((enemy[:, 3] == 0) & (enemy[:, 14] > 0)).sum())
            seen["heard"] += int(((enemy[:, 19] == 0) & (enemy[:, 2] == 1)).sum())
            sound = batch[s][k][-OBS_SOUND:]
            seen["steps"] += int(sound[:24].sum())
            seen["shots"] += int(sound[24:].sum())
    if scramble:
        raw = run(hp.HumanObsConverter(1, mesh=mesh), rows)
        seen["changed"] = sum(not np.array_equal(raw[s], batch[s]) for s in range(len(rows)))
        assert seen["changed"] > 0
    # the comparison covered spotting, the last-seen memory, the last-heard memory and both cues
    assert min(seen[k] for k in ("visible", "remembered", "heard", "steps", "shots")) > 0, seen


@needs_mesh
def test_weapon_speed_and_walk_key(mesh):
    conv = hp.HumanObsConverter(1, mesh=mesh)
    assert {1, 9, 40, 42, 43, 49, 64} <= conv.weapon_ids
    a, b = np.array(T_POS[3], dtype=np.float32), np.array(CT_POS[3], dtype=np.float32)

    def observe(weapon: int, walk: float) -> np.ndarray:
        conv.players[:] = 0
        for i, (team, pos) in enumerate(((2, a), (3, b))):
            r = conv.players[0, i]
            r[PF["active"]], r[PF["team"]], r[PF["alive"]], r[PF["health"]], r[PF["grounded"]] = 1, team, 1, 100, 1
            r[PF["pos"] : PF["pos"] + 3] = pos
            r[PF["weapon"]] = weapon
            r[PF["clip"]] = 5
        conv.players[0, 1, PF["vel"]] = 200.0
        conv.players[0, 1, core.PF_WALK_HELD] = walk
        return conv.observe(0, True)[0][0, 0].copy()

    awp, knife = observe(9, 0.0), observe(42, 0.0)
    assert awp[23] == pytest.approx(200.0 / 250.0) and knife[23] == pytest.approx(1.0)
    assert awp[16] == pytest.approx(1.0)  # 5 of the AWP's 5 rounds; the rifle fallback would give 5/30
    # 200 u/s is a run with the AWP (0.52 * 200 + 1) and with the knife; the walk key silences it
    assert awp[-OBS_SOUND:][:24].sum() == 1 and knife[-OBS_SOUND:][:24].sum() == 1
    assert observe(9, 1.0)[-OBS_SOUND:][:24].sum() == 0
    assert list(hp.sim_weapon_id(np.array([515, 59, 0, 9, 500]))) == [42, 42, 42, 9, 42]


# ------------------------------------------------------------------ builder on a parquet fixture

FREEZE_END, ROUND_END, N_TICKS = 8, 88, 120
DEATH = dict(player=1, tick=50)
FLASH = dict(player=2, first=20, last=30)
TELEPORT = dict(player=4, tick=41)
JUMP = dict(player=0, tick=27)
FIRE = dict(player=0, tick=34)
SMOKE = dict(first=40, last=60)
LOOK_AWAY = dict(players=(0, 5, 6), tick=98)


def write_match(root: Path) -> tuple[Path, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(1)
    pos = T_POS + CT_POS
    foe = [5, 6, 7, 8, 9, 0, 1, 2, 3, 4]
    states, actions = [], []
    tick = np.arange(N_TICKS, dtype=np.int64)
    for pid in range(10):
        d_yaw = rng.uniform(-1.5, 1.5, N_TICKS).astype(np.float32)
        d_pitch = rng.uniform(-0.3, 0.3, N_TICKS).astype(np.float32)
        if pid in LOOK_AWAY["players"]:
            d_yaw[LOOK_AWAY["tick"]] += 150.0  # the pairs that see each other turn away late in the round
        yaw = np.float32(facing(pos[pid], pos[foe[pid]]))
        yaws, pitches = np.zeros(N_TICKS, np.float32), np.zeros(N_TICKS, np.float32)
        pitch = np.float32(0)
        for t in range(N_TICKS):  # the state is the running sum of the recorded deltas, in float32 like the demo
            yaw = np.float32(hp.wrap_deg(np.float32(yaw + d_yaw[t])))
            pitch = np.float32(pitch + d_pitch[t])
            yaws[t], pitches[t] = yaw, pitch
        xyz = np.repeat(np.array(pos[pid], dtype=np.float32)[None], N_TICKS, axis=0)
        if pid == TELEPORT["player"]:
            xyz[TELEPORT["tick"] :, 0] += 40.0
        alive = np.ones(N_TICKS, dtype=bool)
        if pid == DEATH["player"]:
            alive[DEATH["tick"] :] = False
        flash = np.zeros(N_TICKS, dtype=np.float32)
        if pid == FLASH["player"]:
            flash[FLASH["first"] : FLASH["last"] + 1] = 1.5
        vel = np.zeros((N_TICKS, 3), dtype=np.float32)
        vel[1:] = np.diff(xyz, axis=0) * 64
        states.append(pd.DataFrame(dict(
            tick=tick, player_id=np.uint16(pid), round_idx=np.int32(0), pitch=pitches, yaw=yaws,
            pos_x=xyz[:, 0], pos_y=xyz[:, 1], pos_z=xyz[:, 2], vel_x=vel[:, 0], vel_y=vel[:, 1], vel_z=vel[:, 2],
            grounded=True, duck_amount=np.float32(0), active_weapon_id=np.uint16((7, 515, 9, 60, 4)[pid % 5]),
            is_reloading=False, ammo_clip=np.uint16(5), player_alive=alive, health=np.uint16(100),
            armor_value=np.uint16(100), has_helmet=True, flash_duration=flash, is_scoped=False,
            zoom_level=np.uint8(0), team_num=np.uint8(2 if pid < 5 else 3),
        )))  # fmt: skip
        act = pd.DataFrame(dict(tick=tick, player_id=np.uint16(pid), delta_pitch=d_pitch, delta_yaw=d_yaw))
        for b in BUTTON_NAMES:
            act[b] = False
        if pid == JUMP["player"]:
            act.loc[JUMP["tick"], "jump"] = True
        actions.append(act)
    s, a = pd.concat(states, ignore_index=True), pd.concat(actions, ignore_index=True)
    eye0 = np.array(pos[0]) + (0, 0, 64)
    mid = (eye0 + np.array(pos[5]) + (0, 0, 46)) / 2  # between the first duel pair, who see each other
    events = pd.DataFrame([
        dict(tick=FREEZE_END, event="round_freeze_end"),
        dict(tick=ROUND_END, event="round_end"),
        dict(tick=FIRE["tick"], event="weapon_fire", player_id=FIRE["player"], weapon_id=7),
        dict(tick=FIRE["tick"] + 1, event="weapon_fire", player_id=1, weapon_id=515),  # a knife swing is not a shot
        dict(tick=SMOKE["first"], event="smokegrenade_detonate", entity_id=77, event_x=mid[0], event_y=mid[1], event_z=mid[2] - hp.SMOKE_Z_OFFSET),
        dict(tick=SMOKE["last"], event="smokegrenade_expired", entity_id=77),
    ])  # fmt: skip
    events["round_idx"] = np.int32(0)
    for col, dtype in dict(player_id="UInt16", attacker_id="UInt16", weapon_id="UInt16", headshot="boolean", penetrated="Int32",
                           dmg_health="Int32", dmg_armor="Int32", hitgroup="string", distance_units="float64", entity_id="Int32",
                           event_x="float32", event_y="float32", event_z="float32").items():  # fmt: skip
        events[col] = (events[col] if col in events else pd.Series([None] * len(events))).astype(dtype)
    events["tick"] = events["tick"].astype("int64")
    events["event"] = events["event"].astype("string")
    d = root / "match=fixture"
    d.mkdir()
    s.to_parquet(d / "states.parquet")
    a.to_parquet(d / "actions.parquet")
    events.to_parquet(d / "events.parquet")
    return d, s, a


@pytest.fixture(scope="module")
def built(tmp_path_factory, mesh):
    d, s, a = write_match(tmp_path_factory.mktemp("human_prior"))
    samples, stats = hp.build_match_samples(d, mesh=mesh)
    samples.pop("weapon_ticks")
    return samples, stats, s.set_index(["player_id", "tick"]), a.set_index(["player_id", "tick"])


@needs_mesh
def test_builder_labels_follow_the_observation(built):
    samples, stats, s, a = built
    n = len(samples["tick"])
    assert n > 150 and stats["samples"] == n and stats["rounds"] == 1
    assert samples["tick"].min() == FREEZE_END and set((samples["tick"] - FREEZE_END) % 4) == {0}
    for i in range(n):
        pid, t = int(samples["player_id"][i]), int(samples["tick"][i])
        want_yaw = hp.wrap_deg(float(s.loc[(pid, t + 4), "yaw"]) - float(s.loc[(pid, t), "yaw"]))
        assert samples["d_yaw"][i] == pytest.approx(want_yaw, abs=1e-3)
        assert samples["d_pitch"][i] == pytest.approx(float(s.loc[(pid, t + 4), "pitch"]) - float(s.loc[(pid, t), "pitch"]), abs=1e-3)
        assert samples["d_yaw"][i] == pytest.approx(float(sum(a.loc[(pid, t + k), "delta_yaw"] for k in (1, 2, 3, 4))), abs=1e-4)
    space = hp.ActionSpace()
    assert np.array_equal(samples["yaw_bin"], space.quantize_yaw(samples["d_yaw"]))
    assert np.array_equal(samples["pitch_bin"], space.quantize_pitch(samples["d_pitch"]))
    assert len(np.unique(samples["yaw_bin"])) > 5
    # the builder's own timing test: zero for the right window, clearly not for the window one tick early
    assert stats["timing_steps"] == n and stats["timing_max_abs_err_yaw"] < 1e-3 and stats["timing_max_abs_err_pitch"] < 1e-3
    assert stats["timing_sum_abs_err_yaw_shifted"] / n > 0.3

    # a one-tick key press belongs to the step whose next four ticks contain it
    jump = samples["buttons"][:, BUTTON_INDEX["jump"]]
    assert jump.sum() == 1
    (i,) = np.flatnonzero(jump)
    assert samples["player_id"][i] == JUMP["player"] and samples["tick"][i] < JUMP["tick"] <= samples["tick"][i] + 4
    fired = np.flatnonzero(samples["fired_next"])
    assert len(fired) == 1 and samples["player_id"][fired[0]] == FIRE["player"]
    assert samples["tick"][fired[0]] < FIRE["tick"] <= samples["tick"][fired[0]] + 4
    recent = samples["fired_recent"] & (samples["player_id"] == FIRE["player"])
    assert set(samples["tick"][recent]) == {t for t in samples["tick"] if FIRE["tick"] <= t < FIRE["tick"] + hp.RECENT_FIRE_TICKS}
    assert not samples["fired_recent"][samples["player_id"] != FIRE["player"]].any()


@needs_mesh
def test_builder_drops_and_flags(built):
    samples, stats, _, _ = built
    tick, pid, mask = samples["tick"], samples["player_id"], samples["mask"]
    steps = len(range(FREEZE_END, N_TICKS - 4, 4))
    # the dead player's last sample still has four living ticks after it
    dead = tick[pid == DEATH["player"]]
    assert dead.max() == max(t for t in range(FREEZE_END, N_TICKS, 4) if t + 4 < DEATH["tick"])
    assert stats["dropped_dead"] == sum(t >= DEATH["tick"] for t in range(FREEZE_END, N_TICKS - 4, 4))
    assert stats["dropped_no_label"] == 1
    assert stats["samples"] == 10 * steps - stats["dropped_dead"] - stats["dropped_no_label"]

    def flagged(name: str) -> set[tuple[int, int]]:
        sel = mask & hp.MASK_BITS[name] > 0
        return set(zip(pid[sel].tolist(), tick[sel].tolist()))

    ticks = sorted(set(tick.tolist()))
    assert flagged("flashed") == {(FLASH["player"], t) for t in ticks if FLASH["first"] <= t <= FLASH["last"]}
    assert flagged("teleport") == {(TELEPORT["player"], t) for t in ticks if t - 3 <= TELEPORT["tick"] <= t + 4}
    assert flagged("after_round_end") == {(p, t) for p, t in zip(pid.tolist(), tick.tolist()) if t > ROUND_END}
    assert not flagged("plant_defuse")
    # the smoke sits on the first duel pair's sightline: both see each other, flagged only while it lasts
    smoke = flagged("smoke")
    pair_visible = {(p, t) for p, t, v in zip(pid.tolist(), tick.tolist(), samples["enemy_visible"].tolist()) if v}
    assert smoke and smoke <= pair_visible
    assert {t for _, t in smoke} <= set(range(SMOKE["first"], SMOKE["last"] + 1))
    assert {p for p, _ in smoke} >= {0, 5}
    assert {(p, t) for p, t in pair_visible if p in (0, 5) and SMOKE["first"] <= t <= SMOKE["last"]} <= smoke
    assert stats["clean"] == int((mask == 0).sum()) and 0 < stats["clean"] < len(mask)
    for name in hp.MASK_BITS:
        assert stats[f"mask_{name}"] == len(flagged(name))


@needs_mesh
def test_builder_observation_layout(built):
    samples, _, s, _ = built
    obs = samples["obs"].astype(np.float32)
    assert obs.shape[1] == hp.OBS_DIM == 252
    blocks = obs[:, OBS_SELF : OBS_SELF + 9 * OBS_OTHER].reshape(-1, 9, OBS_OTHER)
    assert (blocks[:, :, 0] == 1).all()  # ten players, nine others present
    assert (blocks[:, :4, 1] == 0).all() and (blocks[:, 4:, 1] == 1).all()  # four mates, then five enemies
    assert np.array_equal(obs[:, 4], (samples["player_id"] >= 5).astype(np.float32))  # own team flag
    # own weapon max speed: AK 215, skinned knife 250, AWP 200, M4A1-S 225, Glock 240
    speed = {7: 215.0, 515: 250.0, 9: 200.0, 60: 225.0, 4: 240.0}
    for w, v in speed.items():
        sel = samples["weapon_id"] == w
        assert sel.any() and np.allclose(obs[sel, 23], v / 250.0, atol=1e-3)
    i = 0
    pid, t = int(samples["player_id"][i]), int(samples["tick"][i])
    yaw = np.radians(float(s.loc[(pid, t), "yaw"]))
    assert obs[i, 11] == pytest.approx(np.sin(yaw), abs=2e-3) and obs[i, 12] == pytest.approx(np.cos(yaw), abs=2e-3)
    assert obs[i, 13] == pytest.approx(float(s.loc[(pid, t), "pitch"]) / 90.0, abs=2e-3)
    assert obs[:, hp.PROGRESS_FEATURE].max() <= 1.0 and obs[samples["tick"] == FREEZE_END, hp.PROGRESS_FEATURE].max() == 0.0
    assert samples["enemy_visible"].any() and samples["enemy_los"].any() and not samples["enemy_visible"].all()
    assert not samples["enemy_visible"][samples["tick"] > LOOK_AWAY["tick"]].any()
    assert samples["enemy_los"][samples["tick"] > LOOK_AWAY["tick"]].any()  # line of sight has no cone
    # a living visible enemy block agrees with the per-sample flag
    assert np.array_equal((blocks[:, 4:, 3] * blocks[:, 4:, 2]).any(axis=1), samples["enemy_visible"])
    assert (samples["enemy_in_cone"] <= samples["enemy_los"]).all() and (samples["enemy_in_cone"] <= samples["enemy_visible"]).all()


# ------------------------------------------------------------------ pure helpers and the policy


def test_smoke_between_and_segment_distance():
    a, b = np.array([[0.0, 0.0, 0.0]]), np.array([[1000.0, 0.0, 0.0]])
    assert hp.segment_point_distance(a, b, np.array([500.0, 30.0, 40.0]))[0] == pytest.approx(50.0)
    assert hp.segment_point_distance(a, b, np.array([-30.0, 40.0, 0.0]))[0] == pytest.approx(50.0)  # clamped to the end
    smokes = [(100, 200, np.array([500.0, 100.0, 0.0], dtype=np.float32))]
    ticks = np.array([99, 100, 200, 201])
    got = hp.smoke_between(np.repeat(a, 4, 0), np.repeat(b, 4, 0), ticks, smokes, radius=120.0)
    assert list(got) == [False, True, True, False]
    assert not hp.smoke_between(np.repeat(a, 4, 0), np.repeat(b, 4, 0), ticks, smokes, radius=90.0).any()


def test_turn_size_reference():
    ref = hp.turn_size_reference(np.array([0.0, 3.0, 0.0, 0.0]), np.array([0.0, 0.0, 4.0, 90.0]), np.array([0.0, 10.0, 0.0, 60.0]))
    assert ref["n"] == 4
    assert ref["abs_yaw"]["quantiles_deg"]["p50"] == pytest.approx(2.0)
    assert ref["angle"]["mean_deg"] == pytest.approx((0.0 + 3.0 + 4.0 + np.degrees(np.arccos(0.75))) / 4)  # yaw 90 at pitch 60 is a smaller angle
    counts = ref["abs_yaw"]["histogram_counts"]
    assert len(counts) == 40 and sum(counts) + ref["abs_yaw"]["below_first_edge"] == 4 and ref["abs_yaw"]["below_first_edge"] == 2


def other_blocks(rng: np.random.Generator, batch: int, n: int) -> torch.Tensor:
    b = torch.from_numpy(rng.normal(size=(batch, n, OBS_OTHER)).astype(np.float32))
    b[:, :, 0] = 1.0
    return b


def test_policy_ignores_absent_slots_and_slot_order():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    policy = HumanPriorPolicy(hidden=64, embed=32).eval()
    me = torch.from_numpy(rng.normal(size=(6, OBS_SELF)).astype(np.float32))
    sound = torch.from_numpy(rng.normal(size=(6, OBS_SOUND)).astype(np.float32))
    for n in range(1, 10):
        others = other_blocks(rng, 6, n)
        base = policy(torch.cat([me, others.flatten(1), sound], dim=1))
        assert [t.shape for t in base] == [(6, 65), (6, 65), (6, 9)]
        # absent padding slots, whatever they hold besides present = 0, change nothing
        pad = torch.from_numpy(rng.normal(size=(6, 9 - n, OBS_OTHER)).astype(np.float32))
        pad[:, :, 0] = 0.0
        for extra in (torch.zeros_like(pad), pad):
            padded = policy(torch.cat([me, others.flatten(1), extra.flatten(1), sound], dim=1))
            for x, y in zip(base, padded):
                assert torch.allclose(x, y, atol=1e-5)
        # the pool is a set function of the present players
        shuffled = policy(torch.cat([me, others[:, torch.randperm(n)].flatten(1), sound], dim=1))
        for x, y in zip(base, shuffled):
            assert torch.allclose(x, y, atol=1e-5)
        # but a present player does matter
        changed = others.clone()
        changed[:, 0, 4:] += 1.0
        assert not torch.allclose(base[1], policy(torch.cat([me, changed.flatten(1), sound], dim=1))[1], atol=1e-4)
    # no other player present at all still gives finite output
    empty = torch.zeros(6, OBS_OTHER)
    assert all(torch.isfinite(t).all() for t in policy(torch.cat([me, empty, sound], dim=1)))
    with pytest.raises(ValueError):
        policy(torch.zeros(2, OBS_SELF + OBS_SOUND + 7))
    pitch, yaw, btn = policy.act(torch.cat([me, other_blocks(rng, 6, 3).flatten(1), sound], dim=1))
    assert pitch.shape == yaw.shape == (6,) and btn.shape == (6, 9) and set(btn.unique().tolist()) <= {0.0, 1.0}


# ------------------------------------------------------------------ history of past observations


def ego_steps() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(round, player, tick) of a small match: two rounds, three egos, one ego dying early,
    one dropped step, rounds starting at different ticks; in shuffled order."""
    rows = []
    for rnd, t0 in ((0, 8), (1, 4000)):
        for pid in (3, 4, 11):
            for s in range(60):
                if (pid == 4 and s >= 20) or (pid == 11 and rnd == 1 and s == 30):
                    continue  # dead from step 20 on; one step that could not be labelled
                rows.append((rnd, pid, t0 + 4 * s))
    r, p, t = np.array(rows).T
    perm = np.random.default_rng(0).permutation(len(t))
    return r[perm], p[perm], t[perm]


def test_history_index_respects_round_and_ego_boundaries():
    r, p, t = ego_steps()
    hist = hp.history_index(r, p, t)
    assert hist.shape == (len(t), len(HISTORY_OFFSETS)) and HISTORY_OFFSETS == (1, 2, 3, 4, 8, 16, 32, 48)
    where = {key: i for i, key in enumerate(zip(r.tolist(), p.tolist(), t.tolist()))}
    for i in range(len(t)):
        for c, off in enumerate(HISTORY_OFFSETS):
            want = where.get((int(r[i]), int(p[i]), int(t[i]) - 4 * off), -1)
            assert hist[i, c] == want
    found = hist >= 0
    assert (r[hist[found]] == np.broadcast_to(r[:, None], hist.shape)[found]).all()
    assert (p[hist[found]] == np.broadcast_to(p[:, None], hist.shape)[found]).all()
    # the first step of every round has no history at all; a late step of a living ego has all of it
    first = (t == 8) | (t == 4000)
    assert first.sum() == 6 and not found[first].any()
    assert found[(p == 3) & (t == 8 + 4 * 59)].all()
    # the step after the dropped one misses exactly its 1-step-back slot
    after_gap = (r == 1) & (p == 11) & (t == 4000 + 4 * 31)
    assert list(found[after_gap][0]) == [False, True, True, True, True, True, False, False]
    with pytest.raises(ValueError):
        hp.history_index(np.array([0, 0]), np.array([1, 1]), np.array([8, 8]))


def write_shard(root: Path, match_id: str, seed: int) -> int:
    r, p, t = ego_steps()
    n = len(t)
    rng = np.random.default_rng(seed)
    obs = rng.normal(size=(n, hp.OBS_DIM)).astype(np.float16)
    flags = dict(enemy_visible=rng.random(n) < 0.3, enemy_in_cone=np.zeros(n, bool), fired_recent=np.zeros(n, bool), fired_next=np.zeros(n, bool))
    (root / "shards").mkdir(exist_ok=True)
    np.savez(
        root / "shards" / f"match={match_id}.npz", obs=obs, pitch_bin=rng.integers(0, 65, n).astype(np.uint8), yaw_bin=rng.integers(0, 65, n).astype(np.uint8),
        d_pitch=rng.normal(size=n).astype(np.float32), d_yaw=rng.normal(size=n).astype(np.float32), buttons=rng.random((n, 12)) < 0.5,
        mask=(rng.random(n) < 0.2).astype(np.uint16), round=r.astype(np.int16), tick=t.astype(np.int32), player_id=p.astype(np.int16), **flags,
    )  # fmt: skip
    return n


def test_history_samples_stay_inside_their_match_and_carry_no_actions(tmp_path):
    n = write_shard(tmp_path, "aa", 1)
    write_shard(tmp_path, "bb", 2)
    d = hp.load_history_samples(tmp_path, ["aa", "bb"])
    assert len(d["mask"]) == 2 * n and d["hist"].shape == (2 * n, len(HISTORY_OFFSETS))
    found = d["hist"] >= 0
    own = np.broadcast_to(np.arange(2 * n)[:, None], d["hist"].shape)
    for col in ("match", "round", "player_id"):
        assert (d[col][d["hist"][found]] == d[col][own[found]]).all()
    off = np.broadcast_to(np.array(HISTORY_OFFSETS)[None, :], d["hist"].shape)
    assert (d["tick"][own[found]] - d["tick"][d["hist"][found]] == 4 * off[found]).all()
    assert (d["hist"][n:][found[n:]] >= n).all() and 0.5 < found.mean() < 1.0
    # flagged samples are kept as context
    assert (d["mask"][d["hist"][found]] != 0).any()

    obs, hist = torch.from_numpy(d["obs"]), torch.from_numpy(d["hist"])
    idx = torch.arange(2 * n)
    x, present = ev.gather_history(obs, hist, idx)
    assert x.shape == (2 * n, 9, hp.OBS_DIM) and present.shape == (2 * n, 9) and present[:, 0].all()
    assert torch.equal(present[:, 1:], hist >= 0)
    assert torch.equal(x[:, 0], obs.float().clamp(-ev.OBS_CLAMP, ev.OBS_CLAMP))
    i, c = np.argwhere(found)[5]
    assert torch.equal(x[i, c + 1], obs[d["hist"][i, c]].float().clamp(-ev.OBS_CLAMP, ev.OBS_CLAMP))
    assert not x[~present].any()  # absent slots are zero, not the clamped index 0
    # The model input is a function of observations alone: the gather takes no label column,
    # the policy takes (obs, present), and rewriting every action label changes nothing.
    assert list(inspect.signature(ev.gather_history).parameters) == ["obs", "hist", "idx"]
    assert list(inspect.signature(HumanPriorHistoryPolicy.forward).parameters) == ["self", "obs", "present"]
    assert list(inspect.signature(HumanPriorHistoryPolicy.features).parameters) == ["self", "obs", "present"]
    assert x.shape[-1] == OBS_SELF + 9 * OBS_OTHER + OBS_SOUND  # no room for an action next to the observation
    with np.load(tmp_path / "shards" / "match=aa.npz") as z:
        cols = {k: z[k] for k in z.files}
    for k in ("pitch_bin", "yaw_bin", "d_pitch", "d_yaw", "buttons", "fired_next", "fired_recent"):
        cols[k] = np.zeros_like(cols[k])
    np.savez(tmp_path / "shards" / "match=aa.npz", **cols)
    d2 = hp.load_history_samples(tmp_path, ["aa", "bb"])
    x2, present2 = ev.gather_history(torch.from_numpy(d2["obs"]), torch.from_numpy(d2["hist"]), idx)
    assert torch.equal(x, x2) and torch.equal(present, present2)


@pytest.mark.parametrize("n_others", [1, 3, 9])
def test_history_policy_ignores_absent_slot_content(n_others):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    policy = HumanPriorHistoryPolicy(hidden=64, embed=32, dim=32, layers=2, heads=2).eval()
    b, t = 12, len(HISTORY_OFFSETS) + 1
    width = OBS_SELF + n_others * OBS_OTHER + OBS_SOUND
    obs = torch.from_numpy(rng.normal(size=(b, t, width)).astype(np.float32))
    obs[:, :, OBS_SELF : OBS_SELF + n_others * OBS_OTHER : OBS_OTHER] = 1.0  # every other player present
    present = torch.from_numpy(rng.random((b, t)) < 0.5)
    present[:, 0] = True
    present[0, 1:] = False  # the first step of an episode
    present[1] = True  # a full history
    base = policy(obs, present)
    assert [x.shape for x in base] == [(b, 65), (b, 65), (b, 9)] and all(torch.isfinite(x).all() for x in base)
    for filler in (torch.zeros_like(obs), torch.from_numpy(rng.normal(size=obs.shape).astype(np.float32)) * 50.0, torch.full_like(obs, float("nan"))):
        other = torch.where(present[:, :, None], obs, filler)
        for x, y in zip(base, policy(other, present)):
            assert torch.allclose(x, y, atol=1e-5)
    # absent and present are told apart: the same content marked absent gives another output
    all_present = policy(obs, torch.ones_like(present))
    changed = (~present).any(dim=1)
    assert ((all_present[1] - base[1]).abs().amax(dim=1) > 1e-4)[changed].all()
    assert torch.allclose(all_present[1][~changed], base[1][~changed], atol=1e-5)
    # a present past slot does matter, including through the view angles alone
    for cols in (slice(None), slice(11, 13)):
        moved = obs.clone()
        moved[1, 3, cols] += 0.5
        assert not torch.allclose(policy(moved, present)[1][1], base[1][1], atol=1e-4)
    # which offset a past observation sits at matters (the time embedding)
    swapped = obs.clone()
    swapped[1, [1, 8]] = obs[1, [8, 1]]
    assert not torch.allclose(policy(swapped, present)[1][1], base[1][1], atol=1e-4)
    with pytest.raises(ValueError):
        policy(obs[:, :5], present[:, :5])
    assert 1_000_000 < sum(p.numel() for p in HumanPriorHistoryPolicy().parameters()) < 3_000_000


def test_obs_history_resets_on_episode_end():
    b, dim, steps = 3, 4, 130
    rng = np.random.default_rng(0)
    done = rng.random((steps, b)) < 0.03
    done[0] = True
    done[60:, 2] = False  # one env runs long enough to fill every slot
    hist = ObsHistory(b, dim)
    age = np.zeros(b, dtype=np.int64)
    log: list[np.ndarray] = []
    full = 0
    for s in range(steps):
        obs = rng.normal(size=(b, dim)).astype(np.float32)
        log.append(obs)
        got, present = hist.push(torch.from_numpy(obs), torch.from_numpy(done[s]))
        age = np.where(done[s], 0, age + 1)  # steps since the episode's first observation
        assert got.shape == (b, 9, dim) and present.shape == (b, 9)
        for i in range(b):
            for k, off in enumerate((0, *HISTORY_OFFSETS)):
                if off <= age[i]:
                    assert present[i, k] and np.array_equal(got[i, k].numpy(), log[s - off][i])
                else:
                    assert not present[i, k] and not got[i, k].any()
            full += int(present[i].all())
    assert done[1:].any() and full > 0
    # an env that just reset shows only its current observation, whatever it held before
    got, present = hist.push(torch.ones(b, dim), torch.tensor([False, True, False]))
    assert present[1].tolist() == [True] + [False] * 8 and not got[1, 1:].any() and present[2].all()


def duel_obs(bearing_deg: float, pitch_off_deg: float, visible: bool = True, n: int = 1) -> np.ndarray:
    obs = np.zeros((1, OBS_SELF + n * OBS_OTHER + OBS_SOUND), dtype=np.float32)
    blk = obs[0, OBS_SELF : OBS_SELF + OBS_OTHER]
    blk[:4] = (1, 1, 1, float(visible))
    blk[8], blk[9], blk[10] = np.sin(np.radians(bearing_deg)), np.cos(np.radians(bearing_deg)), pitch_off_deg / 90.0
    return obs


def test_yardstick_angles_and_fire():
    obs = np.concatenate([duel_obs(12.0, -3.0), duel_obs(-40.0, 0.0, visible=False), duel_obs(1.5, 0.0), duel_obs(-170.0, 5.0)])
    # a second, nearer enemy in a 4-player observation, and a teammate that must be ignored
    four = duel_obs(12.0, -3.0, n=3)
    four[0, OBS_SELF + OBS_OTHER : OBS_SELF + 2 * OBS_OTHER] = duel_obs(-4.0, 1.0)[0, OBS_SELF : OBS_SELF + OBS_OTHER]
    mate = duel_obs(0.5, 0.0)[0, OBS_SELF : OBS_SELF + OBS_OTHER].copy()
    mate[1] = 0.0
    four[0, OBS_SELF + 2 * OBS_OTHER : OBS_SELF + 3 * OBS_OTHER] = mate
    ey4, ep4, seen4 = ev.nearest_enemy_error(four)
    assert seen4[0] and ey4[0] == pytest.approx(-4.0, abs=1e-3) and ep4[0] == pytest.approx(1.0, abs=1e-3)

    ey, ep, seen = ev.nearest_enemy_error(obs)
    assert seen.tolist() == [True, False, True, True]
    assert ey[0] == pytest.approx(12.0, abs=1e-3) and ep[0] == pytest.approx(-3.0, abs=1e-3) and ey[1] == 0.0
    toward = ev.aim_stats(ey[seen], ep[seen], np.array([6.0, 1.5, -20.0]), np.array([-1.5, 0.0, 0.0]))
    assert toward["n"] == 3 and toward["reduces_angle_rate"] == 1.0  # -20 from -170 crosses the wrap toward +170... and still closes
    assert toward["median_reduction_fraction"] == pytest.approx(0.5, abs=0.02)
    away = ev.aim_stats(ey[seen], ep[seen], np.array([-6.0, -1.5, 20.0]), np.array([1.5, 0.0, 0.0]))
    assert away["reduces_angle_rate"] == 0.0 and away["median_reduction_deg"] < 0
    still = ev.aim_stats(ey[seen], ep[seen], np.zeros(3), np.zeros(3))
    assert still["reduces_angle_rate"] == 0.0 and still["no_turn_rate"] == 1.0 and still["median_reduction_deg"] == 0.0
    assert ev.aim_stats(np.array([0.5]), np.array([0.0]), np.array([0.5]), np.array([0.0])) == {"n": 0}

    angle = np.hypot(ey, ep)
    fire = ev.fire_stats(angle, seen, np.array([True, True, True, False]))
    assert fire["on_target_le_2deg"] == 1.0 and fire["n_on_target_le_2deg"] == 1
    assert fire["off_target_gt_10deg"] == 0.5 and fire["no_enemy_visible"] == 1.0 and fire["n_no_enemy_visible"] == 1


def test_time_to_first_fire_encounters():
    g = 16
    # episode A: 16 hidden steps, the enemy appears, fire 5 steps later; a second sighting after
    # only 3 hidden steps is no encounter. Episode B: visible from its first step (an encounter
    # only as a first sighting), fire on that very step. Episode C: 20 hidden, visible, no fire.
    vis_a = [0] * g + [1] * 8 + [0] * 3 + [1] * 4
    fire_a = [0] * (g + 5) + [1] + [0] * (len(vis_a) - g - 6)
    vis_b, fire_b = [1, 1, 0, 0], [1, 0, 0, 0]
    vis_c, fire_c = [0] * 20 + [1] * 60, [0] * 80
    vis = np.array(vis_a + vis_b + vis_c, dtype=bool)
    fire = np.array(fire_a + fire_b + fire_c, dtype=bool)
    cont = np.ones(len(vis), dtype=bool)
    cont[[0, len(vis_a), len(vis_a) + len(vis_b)]] = False
    strict = ev.time_to_first_fire(vis, fire, cont)
    assert strict["encounters"] == 2 and strict["fired_within_horizon_rate"] == 0.5
    assert strict["seconds_to_first_fire"] == {"p25": 5 / 16, "p50": 5 / 16, "p75": 5 / 16}
    first = ev.time_to_first_fire(vis, fire, cont, first_sighting=True)
    assert first["encounters"] == 3 and first["fired_within_horizon_rate"] == pytest.approx(2 / 3)
    assert first["seconds_to_first_fire"]["p25"] == pytest.approx(1.25 / 16)
    # a fire in the next episode does not count, and `valid` removes starts
    late = fire.copy()
    late[len(vis_a)] = False
    late[len(vis_a) + len(vis_b)] = True
    assert ev.time_to_first_fire(vis, late, cont, first_sighting=True)["fired_within_horizon_rate"] == pytest.approx(1 / 3)
    valid = np.ones(len(vis), dtype=bool)
    valid[g] = False
    assert ev.time_to_first_fire(vis, fire, cont, valid)["encounters"] == 1
    # 15 hidden steps are not enough
    short = ev.time_to_first_fire(np.array([0] * 15 + [1] * 4, dtype=bool), np.zeros(19, dtype=bool), np.array([False] + [True] * 18))
    assert short["encounters"] == 0 and short["seconds_to_first_fire"] is None


@needs_mesh
def test_closed_loop_counts_the_first_episodes_of_every_env(mesh):
    from cs2rl.sim.env import FastSimConfig, FastSimVecEnv, default_sim_scenarios

    duels = tuple(s.name for s in default_sim_scenarios() if s.kind == "duel")
    env = FastSimVecEnv(FastSimConfig(num_envs=16, scenario_names=duels, seed=3, obs_mode="legal", params={("sim", "obs_live_compat"): 1}), mesh=mesh)
    policy = HumanPriorHistoryPolicy(hidden=64, embed=32, dim=32, layers=1, heads=2).eval()
    dones: list[np.ndarray] = []
    inner = ev.policy_actor(policy, True, "sampled", torch.device("cpu"), env.num_envs, env.obs_dim, seed=0)

    def actor(obs, done):
        dones.append(done.copy())
        return inner(obs, done)

    res = ev.run_closed_loop(actor, env, episodes_per_env=2)
    assert res["episodes"] == 32 and res["win_rate"] + res["loss_rate"] + res["timeout_rate"] == pytest.approx(1.0)
    assert dones[0].all() and np.sum(dones[1:]) >= 32 - 16  # every env starts fresh; resets reach the actor
    assert res["steps"] == pytest.approx(res["mean_episode_steps"] * 32) and 0 < res["share_steps_enemy_visible"] <= 1
    assert res["abs_yaw_turn_deg_no_enemy_visible"] is not None or res["abs_yaw_turn_deg_enemy_visible"] is not None


# ------------------------------------------------------------------ recipes: horizon, onsets, outcomes


def ordered_steps() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`ego_steps` sorted by (round, player, tick), so expectations can be written by position."""
    r, p, t = ego_steps()
    order = np.lexsort((t, p, r))
    return r[order], p[order], t[order]


def test_horizon_targets_stop_at_round_death_and_gap_boundaries():
    from cs2rl.sim import human_prior_recipes as rec

    r, p, t = ordered_steps()
    n = len(t)
    rng = np.random.default_rng(1)
    d_yaw, d_pitch = rng.normal(0, 3, n).astype(np.float32), rng.normal(0, 1, n).astype(np.float32)
    fire = rng.random(n) < 0.2
    usable = np.ones(n, dtype=bool)
    flagged = int(np.flatnonzero((r == 0) & (p == 3) & (t == 8 + 4 * 40))[0])
    usable[flagged] = False
    where = {key: i for i, key in enumerate(zip(r.tolist(), p.tolist(), t.tolist()))}
    perm = rng.permutation(n)  # the sample order must not matter
    for k in (1, 4, 8):
        yaw, pitch, any_fire, valid = (np.empty_like(x) for x in rec.horizon_targets(r, p, t, d_yaw, d_pitch, fire, usable, k))
        out = rec.horizon_targets(r[perm], p[perm], t[perm], d_yaw[perm], d_pitch[perm], fire[perm], usable[perm], k)
        for dst, src in zip((yaw, pitch, any_fire, valid), out):
            dst[perm] = src
        for i in range(n):
            rows = [where.get((int(r[i]), int(p[i]), int(t[i]) + 4 * j), -1) for j in range(k)]
            want = all(j >= 0 and usable[j] for j in rows)
            assert valid[i] == want
            if want:
                assert yaw[i] == pytest.approx(d_yaw[rows].astype(np.float64).sum() / k) and pitch[i] == pytest.approx(d_pitch[rows].astype(np.float64).sum() / k)
                assert any_fire[i] == fire[rows].any()
            else:
                assert yaw[i] == 0.0 and pitch[i] == 0.0 and not any_fire[i]
        # the last k-1 steps of a round, the steps before a death and before a dropped or flagged step have no target
        last = (p == 3) & (r == 0) & (t > 8 + 4 * (59 - (k - 1)))
        assert last.sum() == k - 1 and not valid[last].any()
        dying = (p == 4) & (t - np.where(r == 0, 8, 4000) > 4 * (19 - (k - 1)))
        assert dying.sum() == 2 * (k - 1) and not valid[dying].any()
        before_gap = (r == 1) & (p == 11) & (t < 4000 + 4 * 30) & (t > 4000 + 4 * (30 - k))
        assert before_gap.sum() == k - 1 and not valid[before_gap].any()
        assert not valid[max(flagged - k + 1, 0) : flagged + 1].any() and valid[flagged + 1]
        assert valid.sum() > 0
    with pytest.raises(ValueError):
        rec.horizon_targets(r, p, t, d_yaw, d_pitch, fire, usable, 0)


def test_onset_flags_need_a_hold_inside_the_same_round_and_ego():
    from cs2rl.sim import human_prior_recipes as rec

    r, p, t = ordered_steps()
    n = len(t)
    d_yaw, d_pitch, fire = np.zeros(n, np.float32), np.zeros(n, np.float32), np.zeros(n, dtype=bool)

    def at(rnd: int, pid: int, step: int) -> int:
        return int(np.flatnonzero((r == rnd) & (p == pid) & (t == (8 if rnd == 0 else 4000) + 4 * step))[0])

    d_yaw[at(0, 3, 10)] = 5.0  # a flick after a long hold: onset; its second step is not
    d_yaw[at(0, 3, 11)] = 4.0
    d_yaw[at(0, 3, 15)] = -2.0  # three still steps (12, 13, 14) since the flick: onset
    d_yaw[at(0, 3, 18)] = 3.0  # only two still steps since step 15: no onset
    d_yaw[at(0, 3, 25)] = 0.25  # tracking noise below the still threshold
    d_pitch[at(0, 3, 28)], d_yaw[at(0, 3, 28)] = 0.9, 0.9  # 1.27 degrees in total: onset (steps 25-27 are still)
    d_yaw[at(0, 3, 35)] = 0.4  # neither still nor a turn
    d_yaw[at(0, 3, 37)] = 6.0  # two steps after a non-still step: no onset
    d_yaw[at(1, 3, 1)] = 8.0  # second step of a round: the hold cannot be shown
    d_yaw[at(1, 4, 3)] = 9.0  # exactly three stored still steps before it: onset
    d_yaw[at(1, 11, 32)] = 7.0  # step 30 of this ego was dropped, so the hold is not shown
    d_yaw[at(1, 11, 40)] = -7.0
    fire[[at(0, 11, 5), at(0, 11, 6), at(0, 11, 7)]] = True  # a burst: onset at its first step
    fire[at(0, 11, 9)] = True  # one released step since the burst: no onset
    fire[at(0, 11, 13)] = True  # three released steps: onset
    fire[at(1, 11, 2)] = True  # too early in the round
    fire[at(1, 11, 33)] = True  # the dropped step breaks the hold
    perm = np.random.default_rng(2).permutation(n)
    turn_on, fire_on = (np.empty(n, dtype=bool) for _ in range(2))
    out = rec.onset_flags(r[perm], p[perm], t[perm], d_yaw[perm], d_pitch[perm], fire[perm])
    turn_on[perm], fire_on[perm] = out
    assert sorted(np.flatnonzero(turn_on)) == sorted([at(0, 3, 10), at(0, 3, 15), at(0, 3, 28), at(1, 4, 3), at(1, 11, 40)])
    assert sorted(np.flatnonzero(fire_on)) == sorted([at(0, 11, 5), at(0, 11, 13)])
    # a longer hold requirement removes the onset that had exactly three still steps
    assert not rec.onset_flags(r, p, t, d_yaw, d_pitch, fire, hold_steps=4)[0][at(0, 3, 15)]


def test_outcome_times_and_keep_rule():
    from cs2rl.sim import human_prior_recipes as rec

    # players 1, 2 on team 2 and 5, 6 on team 3; in round 1 player 2 has moved to team 3
    team_of = {(0, 1): 2, (0, 2): 2, (0, 5): 3, (0, 6): 3, (1, 1): 2, (1, 2): 3, (1, 5): 3}
    ak, he = 7, 44
    hurt = {
        "round_idx": np.array([0, 0, 0, 0, 0, 1, 0]), "tick": np.array([200, 300, 320, 400, 500, 250, 900]),
        "attacker_id": np.array([1, 1, 2, 1, -1, 1, 5]), "player_id": np.array([5, 5, 1, 6, 1, 2, 1]),
        "weapon_id": np.array([ak, he, ak, ak, -1, ak, ak]), "dmg_health": np.array([30, 40, 20, 0, 10, 25, 100]),
    }  # fmt: skip
    # 200: 1 hits enemy 5 with a rifle. 300: a grenade (not counted). 320: teammate 2 hits 1 (not counted).
    # 400: zero damage (not counted). 500: world damage. Round 1, 250: 1 hits 2, now an enemy. 900: 5 hits 1.
    death = {
        "round_idx": np.array([0, 0, 0, 1]), "tick": np.array([600, 900, 950, 300]),
        "attacker_id": np.array([1, 5, -1, 1]), "player_id": np.array([6, 1, 2, 1]), "weapon_id": np.array([ak, ak, -1, ak]),
    }  # fmt: skip
    # round 0: 1 kills 6 at 600, 5 kills 1 at 900, 2 dies to the world at 950. Round 1: 1 "kills" itself at 300.
    rows = [(0, 1, 100), (0, 1, 200), (0, 1, 201), (0, 1, 596), (0, 1, 600), (0, 1, 800), (0, 2, 100), (0, 5, 880), (0, 6, 100), (1, 1, 100), (1, 2, 100), (1, 1, 300)]
    r, p, t = (np.array(x) for x in zip(*rows))
    times = rec.outcome_times(r, p, t, hurt, death, team_of)
    nv = rec.NEVER
    assert times["to_damage"].tolist() == [100, nv, nv, nv, nv, nv, nv, 20, nv, 150, nv, nv]
    assert times["to_kill"].tolist() == [500, 400, 399, 4, nv, nv, nv, 20, nv, nv, nv, nv]
    assert times["to_death"].tolist() == [800, 700, 699, 304, 300, 100, 850, nv, 500, 200, nv, nv]
    keep = rec.outcome_keep(times, soon_ticks=96, fight_ticks=192)
    # (0,1,100): damage in 100 ticks, too late. (0,1,596): kill in 4 ticks and alive long after: kept.
    # (0,5,880): kills in 20 ticks: kept. (1,1,100): damage in 150 ticks: not soon enough.
    assert keep.tolist() == [False, False, False, True, False, False, False, True, False, False, False, False]
    assert rec.outcome_keep(times, soon_ticks=150, fight_ticks=192).tolist()[9] is True  # damage, and the death at 200 ticks is outside the fight window
    lost = rec.outcome_keep(times, soon_ticks=150, fight_ticks=250).tolist()
    assert lost[9] is False and lost[0] is True  # dies within the window without a kill; (0,1,100) kills before it dies
    # the next event is searched strictly after the tick, inside the round, for that player only
    one = rec.ticks_to_next_event(np.array([0, 0, 1, 0]), np.array([1, 1, 1, 2]), np.array([10, 20, 10, 10]), np.array([0, 0]), np.array([1, 1]), np.array([20, 10]))
    assert one.tolist() == [10, nv, nv, nv]
    assert rec.ticks_to_next_event(r, p, t, np.array([]), np.array([]), np.array([])).tolist() == [nv] * len(t)


def test_outcome_index_reads_a_match_and_caches_by_sample_key(tmp_path, monkeypatch):
    from cs2rl.sim import human_prior_recipes as rec

    labels, data = tmp_path / "labels", tmp_path / "data"
    match = labels / "match=m1"
    match.mkdir(parents=True)
    ticks = np.arange(0, 400, 4)
    states = pd.DataFrame({"tick": np.tile(ticks, 2), "player_id": np.repeat([1, 5], len(ticks)), "round_idx": 0, "team_num": np.repeat([2, 3], len(ticks)).astype(np.uint8)})
    states.to_parquet(match / "states.parquet")
    states[["tick", "player_id"]].to_parquet(match / "actions.parquet")
    events = pd.DataFrame({
        "tick": [120, 200], "round_idx": [0, 0], "event": ["player_hurt", "player_death"], "player_id": [5, 5], "attacker_id": [1, 1], "weapon_id": [7, 7],
        "dmg_health": [40, 60], "dmg_armor": [0, 0], "hitgroup": ["chest", "head"], "distance_units": [500.0, 500.0], "headshot": [False, True], "penetrated": [0, 0],
    })  # fmt: skip
    events.to_parquet(match / "events.parquet")
    assert rec.round_teams(match) == {(0, 1): 2, (0, 5): 3}
    (data / "shards").mkdir(parents=True)
    key = {"round": np.zeros(4, np.int16), "tick": np.array([100, 120, 100, 196], np.int32), "player_id": np.array([1, 1, 5, 5], np.int16)}
    np.savez(data / "shards" / "match=m1.npz", **key)
    first = rec.load_outcome_index(data, labels, "m1")
    assert first["to_damage"].tolist() == [20, rec.NEVER, rec.NEVER, rec.NEVER] and first["to_kill"].tolist() == [100, 80, rec.NEVER, rec.NEVER]
    assert first["to_death"].tolist() == [rec.NEVER, rec.NEVER, 100, 4]
    monkeypatch.setattr(rec, "outcome_index", lambda *a, **k: pytest.fail("the cached index was not used"))
    again = rec.load_outcome_index(data, labels, "m1")
    assert all(np.array_equal(first[k], again[k]) for k in first)
    # a shard with other samples must not be served the stale cache
    np.savez(data / "shards" / "match=m1.npz", **{**key, "tick": key["tick"] + 4})
    with pytest.raises(pytest.fail.Exception):
        rec.load_outcome_index(data, labels, "m1")


@needs_mesh
def test_own_line_of_sight_angles_match_the_observation(mesh):
    from cs2rl.sim.env import FastSimConfig, FastSimVecEnv, default_sim_scenarios

    duels = tuple(s.name for s in default_sim_scenarios() if s.kind == "duel")
    env = FastSimVecEnv(FastSimConfig(num_envs=64, scenario_names=duels, seed=5, obs_mode="legal", params={("sim", "obs_live_compat"): 1}), mesh=mesh)
    obs, _ = env.reset()
    rng = np.random.default_rng(0)
    both = only_los = 0
    for _ in range(40):
        ey, ep, seen = ev.nearest_enemy_error(obs)
        ly, lp, los = ev.ego_los_error(env.players)
        assert not (seen & ~los).any()  # what the observation shows as visible is in the ego's line of sight
        m = seen & los
        both += int(m.sum())
        only_los += int((los & ~seen).sum())
        assert np.abs(ev.wrap_deg(ey[m] - ly[m])).max(initial=0) < 0.5 and np.abs(ep[m] - lp[m]).max(initial=0) < 0.5
        buttons = np.zeros((64, 12), dtype=np.float32)
        obs, *_ = env.step({"delta_pitch": rng.normal(0, 1, 64).astype(np.float32), "delta_yaw": rng.normal(0, 25, 64).astype(np.float32), "buttons": buttons})
    assert both > 200 and only_los > 0  # turned away, the enemy stays in line of sight but leaves the observation
    res = ev.run_closed_loop(lambda o, d: (np.zeros(64, np.float32), np.zeros(64, np.float32), np.zeros((64, 9), dtype=bool)), env, 1, own_los=True)
    assert res["episodes"] == 64 and res["win_rate"] == 0.0 and 0 < res["share_steps_enemy_visible"] <= 1


def test_low_temperature_and_fire_threshold_decoding():
    space = ev.ActionSpace()
    yaw = torch.zeros(4000, 65)
    yaw[:, 32], yaw[:, 40] = 2.0, 1.0
    pitch = torch.zeros(4000, 65)
    btn = torch.full((4000, 9), -3.0)
    btn[:, ev.FIRE] = -1.0  # p = 0.27
    hot = ev.decode(pitch, yaw, btn, space, torch.Generator().manual_seed(0))
    cold = ev.decode(pitch, yaw, btn, space, torch.Generator().manual_seed(0), aim_temperature=0.25)
    assert (hot["sampled_yaw"] == 0).float().mean() < 0.2 and (cold["sampled_yaw"] == 0).float().mean() > 0.9
    assert torch.equal(hot["mean_yaw"], cold["mean_yaw"]) and torch.equal(hot["yaw_bin"], cold["yaw_bin"])  # only the sampled turn changes

    class Fixed(torch.nn.Module):
        def forward(self, x):
            return pitch[: len(x)], yaw[: len(x)], btn[: len(x)]

    obs = np.zeros((8, 92), dtype=np.float32)
    done = np.ones(8, dtype=bool)
    fire = lambda **kw: ev.policy_actor(Fixed(), False, device=torch.device("cpu"), num_envs=8, obs_dim=92, **kw)(obs, done)[2][:, ev.FIRE]  # noqa: E731
    assert not fire(mode="mean").any() and not fire(mode="greedy", fire_threshold=0.3).any()
    assert fire(mode="mean", fire_threshold=0.2).all() and fire(mode="greedy", fire_threshold=0.2).all()
