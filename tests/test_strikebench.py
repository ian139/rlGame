"""Unit and integration tests for StrikeBench v1."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cs2rl.data.schema import BUTTON_INDEX, NUM_BUTTONS
from cs2rl.live.scenarios import CombatScenario, SpawnPoint
from cs2rl.sim.assets import resolve_collision_path
from cs2rl.sim.env import BOMB_STATES, GF, PF, FastSimConfig, FastSimVecEnv
from cs2rl.sim.nav import get_navigator
from cs2rl.strikebench import (
    BASELINE_AGENTS,
    CALLOUT_BY_NAME,
    DUST2_CALLOUTS,
    SCENARIO_BY_NAME,
    TacticalActionExecutor,
    TacticalOrder,
    TacticalTriggerTracker,
    TriggerConfig,
    callout_anchor,
    create_agent,
    parse_tactical_order,
    position_to_callout,
    resolve_callout,
    run_benchmark,
    run_round,
    serialize_legal_briefing,
    verify_callouts_on_navmesh,
)

HAS_COLLISION = resolve_collision_path().is_file()
requires_mesh = pytest.mark.skipif(not HAS_COLLISION, reason="Dust II collision mesh not present")


# ---------------------------------------------------------------------------
# 1. Callout map & navmesh reachability
# ---------------------------------------------------------------------------


def test_callout_resolution_and_aliases() -> None:
    assert len(DUST2_CALLOUTS) >= 20
    assert resolve_callout("A Site").name == "a_site"
    assert resolve_callout("cat").name == "catwalk"
    assert resolve_callout("short").name == "a_short"
    assert resolve_callout("tuns").name == "upper_tunnels"
    assert resolve_callout("goose").name == "a_plat"
    assert resolve_callout("b-doors").name == "b_doors"

    # Stacked vertical areas: A Short (z=96) vs CT Spawn (z=-125)
    assert position_to_callout((464.0, 2096.0, 96.0)) == "a_short"
    assert position_to_callout((368.0, 2096.0, -125.0)) == "ct_spawn"

    for zone in DUST2_CALLOUTS:
        assert position_to_callout(zone.anchor) == zone.name


@requires_mesh
def test_all_callouts_reachable_on_navmesh() -> None:
    nav = get_navigator()
    reachability = verify_callouts_on_navmesh(nav)
    unreachable = [name for name, ok in reachability.items() if not ok]
    assert not unreachable, f"Unreachable Dust II callouts: {unreachable}"


# ---------------------------------------------------------------------------
# 2. Tactical order parsing & schema
# ---------------------------------------------------------------------------


def test_parse_tactical_order_variants() -> None:
    o1 = parse_tactical_order(
        '```json\n{"verb": "hold_angle", "callout": "A Short", "watch_callout": "cat", "say": "Holding short"}\n```'
    )
    assert o1.verb == "hold_angle"
    assert o1.callout == "a_short"
    assert o1.watch_callout == "catwalk"
    assert o1.say == "Holding short"

    o2 = parse_tactical_order({"verb": "plant_bomb", "callout": "b_site", "engage_mode": "hold_fire"})
    assert o2.verb == "plant_bomb"
    assert o2.site == "B"
    assert o2.callout == "b_site"
    assert o2.engage_mode == "hold_fire"

    # Long radio message is truncated cleanly
    o3 = parse_tactical_order({"verb": "move_to", "callout": "pit", "pace": "walk", "say": "x" * 200})
    assert o3.pace == "walk"
    assert o3.say is not None and len(o3.say) == 120

    # Malformed text falls back gracefully without crashing
    o4 = parse_tactical_order("not json at all", fallback_callout="a_long")
    assert o4.verb == "hold_angle"
    assert o4.callout == "a_long"


# ---------------------------------------------------------------------------
# 3. Fog-of-war legality
# ---------------------------------------------------------------------------


@requires_mesh
def test_fog_of_war_legality() -> None:
    sc = SCENARIO_BY_NAME["sb_2v2_full_bomb"]

    # Rejects privileged env
    priv_env = FastSimVecEnv(
        FastSimConfig(num_envs=1, scenarios=(sc,), obs_mode="privileged", params={("sim", "bomb"): 1.0, ("sim", "obs_bomb"): 1.0})
    )
    priv_env.reset(seed=0)
    with pytest.raises(ValueError, match="legal"):
        serialize_legal_briefing(priv_env, 0, 0)

    # Legal env: T and CT start in spawns with no LOS
    env = FastSimVecEnv(
        FastSimConfig(
            num_envs=1,
            scenarios=(sc,),
            obs_mode="legal",
            params={("sim", "bomb"): 1.0, ("sim", "obs_bomb"): 1.0},
        )
    )
    env.reset(seed=0)

    # Slot 0 is T (carrier), slot 2 is CT
    t_brief = serialize_legal_briefing(env, 0, 0)
    ct_brief = serialize_legal_briefing(env, 0, 2)

    assert t_brief.self_state.team == "T"
    assert ct_brief.self_state.team == "CT"
    assert t_brief.enemies_alive == 2
    assert ct_brief.enemies_alive == 2
    assert t_brief.enemies_spotted == ()
    assert ct_brief.enemies_spotted == ()
    assert t_brief.enemies_last_seen == ()
    assert ct_brief.enemies_last_seen == ()

    # T carrier knows they have the bomb; CT does NOT know bomb location
    assert t_brief.bomb.status == "carried_by_me"
    assert ct_brief.bomb.status == "unknown"
    assert ct_brief.bomb.callout is None

    # Enemy health must never appear in serialized dict
    t_dict = t_brief.to_dict()
    assert "health" not in json.dumps(t_dict["enemies"]).lower()
    assert "hp" not in json.dumps(t_dict["enemies"]).lower()


# ---------------------------------------------------------------------------
# 4. Tactical verb execution (walk, hold_angle, hold_fire, push_and_clear)
# ---------------------------------------------------------------------------


@requires_mesh
def test_tactical_verbs_execution() -> None:
    # Duel setup with clear LOS on A Long so we can test hold_fire vs shoot
    duel = CombatScenario(
        name="test_duel",
        kind="duel",
        map_name="de_dust2",
        ego_team="T",
        spawns=(
            SpawnPoint("T", (1392.0, 1520.0, -6.8), yaw=90.0, weapon="weapon_ak47"),
            SpawnPoint("CT", (1328.0, 2160.0, 0.5), yaw=-90.0, weapon="weapon_m4a1"),
        ),
        max_steps=160,
    )
    env = FastSimVecEnv(
        FastSimConfig(
            num_envs=1,
            scenarios=(duel,),
            obs_mode="legal",
            terminate_on_ego_death=False,
            auto_reset=False,
            params={("sim", "bomb"): 1.0, ("sim", "obs_bomb"): 1.0},
        )
    )
    env.set_controlled_slots([0, 1])
    env.reset(seed=0)
    executor = TacticalActionExecutor(env)

    # hold_fire must suppress FIRE button
    order_hf = TacticalOrder(verb="hold_angle", callout="a_long", watch_callout="a_ramp", engage_mode="hold_fire")
    for _ in range(10):
        dp, dy, btns = executor.compute_slot_action(0, 0, order_hf)
        assert btns[BUTTON_INDEX["fire"]] == 0.0
        env.step({
            "delta_pitch": np.array([[dp, 0.0]], dtype=np.float32),
            "delta_yaw": np.array([[dy, 0.0]], dtype=np.float32),
            "buttons": np.stack([btns, np.zeros(NUM_BUTTONS, dtype=np.float32)])[None, :, :],
        })

    # move_to with pace="walk" on a non-LOS scenario sets WALK bit and moves toward target
    sc = SCENARIO_BY_NAME["sb_2v2_full_bomb"]
    env2 = FastSimVecEnv(
        FastSimConfig(
            num_envs=1,
            scenarios=(sc,),
            obs_mode="legal",
            terminate_on_ego_death=False,
            auto_reset=False,
            params={("sim", "bomb"): 1.0, ("sim", "obs_bomb"): 1.0},
        )
    )
    env2.set_controlled_slots([0, 1, 2, 3])
    env2.reset(seed=0)
    exec2 = TacticalActionExecutor(env2)

    start_pos = env2.players[0, 0, PF["pos"] : PF["pos"] + 3].copy()
    target_anchor = np.array(callout_anchor("top_mid"), dtype=np.float32)
    walk_order = TacticalOrder(verb="move_to", callout="top_mid", pace="walk")
    walk_pressed = False
    for _ in range(24):
        dp, dy, btns = exec2.compute_slot_action(0, 0, walk_order)
        if btns[BUTTON_INDEX["walk"]] > 0.5:
            walk_pressed = True
        full_dp = np.zeros((1, env2.max_players), dtype=np.float32)
        full_dy = np.zeros((1, env2.max_players), dtype=np.float32)
        full_btn = np.zeros((1, env2.max_players, NUM_BUTTONS), dtype=np.float32)
        full_dp[0, 0], full_dy[0, 0], full_btn[0, 0] = dp, dy, btns
        env2.step({"delta_pitch": full_dp, "delta_yaw": full_dy, "buttons": full_btn})

    end_pos = env2.players[0, 0, PF["pos"] : PF["pos"] + 3]
    assert walk_pressed, "Expected WALK button to be held for move_to(..., pace='walk')"
    assert np.linalg.norm(end_pos[:2] - target_anchor[:2]) < np.linalg.norm(start_pos[:2] - target_anchor[:2])


# ---------------------------------------------------------------------------
# 5. Bomb round flow (plant + defuse)
# ---------------------------------------------------------------------------


@requires_mesh
def test_bomb_plant_and_defuse_flow() -> None:
    # T starts right on A Site; CT starts in CT Spawn (no LOS at start).
    # First T plants bomb; then T stops/holds fire while CT walks to A Site and defuses!
    sc = CombatScenario(
        name="test_bomb_flow",
        kind="retake",
        map_name="de_dust2",
        ego_team="T",
        spawns=(
            SpawnPoint("T", CALLOUT_BY_NAME["a_site"].anchor, yaw=-90.0, weapon="weapon_ak47"),
            SpawnPoint("CT", CALLOUT_BY_NAME["a_short"].anchor, yaw=0.0, weapon="weapon_m4a1"),
        ),
        max_steps=960,
    )
    env = FastSimVecEnv(
        FastSimConfig(
            num_envs=1,
            scenarios=(sc,),
            obs_mode="legal",
            terminate_on_ego_death=False,
            auto_reset=False,
            params={("sim", "bomb"): 1.0, ("sim", "obs_bomb"): 1.0},
        )
    )
    env.core.set_scenario_bomb([0], [1 << 1])  # slot 0 carries bomb, slot 1 has defuse kit
    env.set_controlled_slots([0, 1])
    env.reset(seed=0)
    executor = TacticalActionExecutor(env)

    planted = False
    defused = False
    for _ in range(400):
        if bool(env.terminated[0]) or bool(env.truncated[0]):
            break
        bomb_state = BOMB_STATES[int(env.globals[0, GF["bomb_state"]])]
        if bomb_state == "planted":
            planted = True

        # T plants, then retreats to A Plat with hold_fire so CT can defuse
        t_order = (
            TacticalOrder(verb="plant_bomb", site="A", callout="a_site", engage_mode="hold_fire")
            if not planted
            else TacticalOrder(verb="move_to", callout="a_plat", engage_mode="hold_fire")
        )
        # CT waits at A Short until bomb is planted, then defuses
        ct_order = (
            TacticalOrder(verb="hold_angle", callout="a_short", engage_mode="hold_fire")
            if not planted
            else TacticalOrder(verb="defuse_bomb", engage_mode="hold_fire")
        )

        dp0, dy0, b0 = executor.compute_slot_action(0, 0, t_order)
        dp1, dy1, b1 = executor.compute_slot_action(0, 1, ct_order)
        env.step({
            "delta_pitch": np.array([[dp0, dp1]], dtype=np.float32),
            "delta_yaw": np.array([[dy0, dy1]], dtype=np.float32),
            "buttons": np.stack([b0, b1])[None, :, :],
        })
        for ev in env.events_as_dicts(0):
            if ev["event"] == "bomb_defused":
                defused = True

    assert planted, "Expected T carrier to plant bomb on A Site"
    assert defused, "Expected CT to defuse planted bomb on A Site"


# ---------------------------------------------------------------------------
# 6. Event-driven triggers & end-to-end match + replay export
# ---------------------------------------------------------------------------


def test_trigger_tracker_round_start_and_radio() -> None:
    tracker = TacticalTriggerTracker(2, TriggerConfig(decision_interval_steps=48, min_retrigger_steps=4))
    # Build a synthetic minimal briefing
    from cs2rl.strikebench.observer import BombBriefing, LegalBriefing, SelfBriefing

    def _mk(step: int, hp: int = 100, bomb_status: str = "unknown") -> LegalBriefing:
        return LegalBriefing(
            scenario_name="test",
            step=step,
            elapsed_sec=step / 16.0,
            round_time_left_sec=60.0,
            self_state=SelfBriefing(0, "T1", "T", True, hp, 0, False, "t_spawn", (0.0, 0.0, 0.0), 0.0, 100, False, False, False, 0.0),
            teammates=(),
            enemies_alive=1,
            enemies_spotted=(),
            enemies_last_seen=(),
            enemies_last_heard=(),
            sound_cues=(),
            bomb=BombBriefing(status=bomb_status),
        )

    order = TacticalOrder(verb="hold_angle", callout="t_spawn")
    assert "round_start" in tracker.check(0, _mk(0), None, 0, None)
    assert tracker.check(0, _mk(1), order, 0, None) == ()
    # Incoming radio from teammate (slot 1) after cooldown wakes slot 0
    assert "team_radio" in tracker.check(0, _mk(6), order, 1, 1)
    # Damage taken after cooldown wakes slot 0
    assert "damage_taken" in tracker.check(0, _mk(12, hp=75), order, 1, 1)
    # Bomb planted wakes immediately regardless of cooldown
    assert "bomb_planted" in tracker.check(0, _mk(13, hp=75, bomb_status="planted"), order, 1, 1)


@requires_mesh
def test_end_to_end_benchmark_and_replay(tmp_path: Path) -> None:
    # Verify all 4 baseline agents can be instantiated
    for name in BASELINE_AGENTS:
        ag = create_agent(name)
        assert ag.name == name

    summary = run_benchmark(
        candidate="scripted_default",
        opponent="aggressive",
        scenario_names=["sb_2v2_a_execute", "sb_3v3_a_retake"],
        seeds=[0],
        swap_sides=True,
        replay_dir=tmp_path,
    )
    assert summary.num_rounds == 4
    assert 0.0 <= summary.win_rate <= 1.0
    assert summary.total_decisions > 0
    assert summary.t_win_rate is not None
    assert summary.ct_win_rate is not None

    # Verify exported JSON replays match viewer + strikebench schema
    replay_files = list(tmp_path.glob("*.json"))
    assert len(replay_files) == 4
    payload = json.loads(replay_files[0].read_text())
    assert "replay" in payload and "strikebench" in payload
    assert payload["replay"]["map_name"] == "de_dust2"
    assert len(payload["replay"]["frames"]) > 1
    assert len(payload["strikebench"]["decisions"]) > 0
    assert "=== StrikeBench v2 Evaluation Summary" in summary.format_table()
    assert summary.candidate_pillars.get("overall_score", 0) > 0
    assert summary.opponent_pillars.get("overall_score", 0) > 0


@requires_mesh
def test_cautious_vs_mock_round() -> None:
    res = run_round(
        SCENARIO_BY_NAME["sb_2v2_b_execute"],
        t_agent=create_agent("cautious"),
        ct_agent=create_agent("mock"),
        candidate_team="T",
        seed=1,
    )
    assert res.steps > 0
    assert res.winner in ("T", "CT")
    assert res.candidate_decisions > 0


@requires_mesh
def test_strikebench_ui_server_endpoints(tmp_path: Path) -> None:
    import threading
    import time
    import urllib.request

    from cs2rl.strikebench.server import make_strikebench_server

    server = make_strikebench_server("127.0.0.1", 0, replay_dir=tmp_path)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # 1. HTML UI renders
        html = urllib.request.urlopen(f"{base}/", timeout=5).read().decode("utf-8")
        assert "StrikeBench 2" in html
        assert "Manrope" in html

        # 2. Metadata endpoint returns callouts, scenarios, and Dust II nav points
        meta = json.loads(urllib.request.urlopen(f"{base}/api/meta", timeout=10).read().decode("utf-8"))
        assert len(meta["callouts"]) == 24
        assert len(meta["scenarios"]) == 13
        assert len(meta["nav_points"]) > 100

        # 2b. Leaderboard endpoint returns valid JSON
        lb = json.loads(urllib.request.urlopen(f"{base}/api/leaderboard", timeout=5).read().decode("utf-8"))
        assert "models" in lb

        # 3. Trigger a single-round job via POST /api/run and fetch the resulting replay
        req = urllib.request.Request(
            f"{base}/api/run",
            data=json.dumps({
                "mode": "single",
                "candidate": "scripted_default",
                "opponent": "mock",
                "scenarios": ["sb_2v2_a_execute"],
                "seeds": [0],
                "swap_sides": False,
                "render_3d": False,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        job_id = json.loads(urllib.request.urlopen(req, timeout=5).read().decode("utf-8"))["job_id"]
        job = {}
        for _ in range(60):
            job = json.loads(urllib.request.urlopen(f"{base}/api/jobs/{job_id}", timeout=5).read().decode("utf-8"))
            if job.get("status") in ("done", "error"):
                break
            time.sleep(0.2)
        assert job.get("status") == "done", f"UI job failed: {job}"
        rid = job["latest_replay_id"]
        replay = json.loads(urllib.request.urlopen(f"{base}/api/replays/{rid}", timeout=5).read().decode("utf-8"))
        assert len(replay["replay"]["frames"]) > 1
        assert len(replay["strikebench"]["decisions"]) > 0
    finally:
        server.shutdown()
        server.server_close()


@requires_mesh
def test_all_scenarios_start_behind_cover() -> None:
    """Every StrikeBench 2 scenario must start with zero spawn line-of-sight."""
    from cs2rl.sim.env import PF, FastSimConfig, FastSimVecEnv
    from cs2rl.strikebench.scenarios import STRIKEBENCH_SCENARIOS

    for sc in STRIKEBENCH_SCENARIOS:
        env = FastSimVecEnv(
            FastSimConfig(
                num_envs=1,
                scenarios=(sc,),
                seed=0,
                obs_mode="legal",
                params={("sim", "bomb"): 1.0, ("sim", "obs_bomb"): 1.0},
            )
        )
        env.reset(seed=0)
        for slot in range(len(sc.spawns)):
            assert int(env.players[0, slot, PF["los_mask"]]) == 0, f"{sc.name} slot {slot} has spawn LOS"


def test_bradley_terry_elo_ordering_and_anchor() -> None:
    from cs2rl.strikebench.elo import compute_bradley_terry_elo

    rounds = (
        [{"t_model": "strong", "ct_model": "scripted_default", "winner": "T"}] * 8
        + [{"t_model": "scripted_default", "ct_model": "strong", "winner": "CT"}] * 8
        + [{"t_model": "scripted_default", "ct_model": "weak", "winner": "T"}] * 7
        + [{"t_model": "weak", "ct_model": "scripted_default", "winner": "T"}] * 1
        + [{"t_model": "strong", "ct_model": "weak", "winner": "T"}] * 6
    )
    ratings = compute_bradley_terry_elo(rounds, anchor="scripted_default", anchor_elo=1000.0, n_boot=100)
    assert ratings["scripted_default"].elo == 1000.0
    assert ratings["strong"].elo > ratings["scripted_default"].elo > ratings["weak"].elo
    assert ratings["strong"].ci_low <= ratings["strong"].elo <= ratings["strong"].ci_high


def test_team_igl_parsing_and_cooldown() -> None:
    from cs2rl.strikebench.observer import BombBriefing, LegalBriefing, SelfBriefing
    from cs2rl.strikebench.team_igl import TeamIGLCoordinator, parse_team_igl_response

    def _b(slot: int, co: str) -> LegalBriefing:
        return LegalBriefing(
            scenario_name="sb_5v5_a_execute",
            step=0,
            elapsed_sec=0.0,
            round_time_left_sec=60.0,
            self_state=SelfBriefing(
                slot=slot,
                name=f"T{slot+1}",
                team="T",
                alive=True,
                hp=100,
                armor=100,
                helmet=True,
                callout=co,
                pos=(0.0, 0.0, 0.0),
                yaw_deg=0.0,
                ammo_clip_pct=100,
                reloading=False,
                carries_bomb=(slot == 0),
                has_defuser=False,
                plant_defuse_progress=0.0,
            ),
            teammates=(),
            enemies_alive=5,
            enemies_spotted=(),
            enemies_last_seen=(),
            enemies_last_heard=(),
            sound_cues=(),
            bomb=BombBriefing(status="carried_by_me", callout="t_spawn"),
        )

    briefings = {0: _b(0, "a_long"), 1: _b(1, "catwalk")}
    raw = json.dumps({
        "team_plan": "Split A Long and Catwalk, T1 plant A Site",
        "orders": {
            "T1": {"verb": "plant_bomb", "callout": "a_site", "pace": "run", "engage": "shoot"},
            "T2": {"verb": "push_and_clear", "callout": "a_short", "pace": "run", "engage": "shoot"},
        },
    })
    orders, plan = parse_team_igl_response(raw, briefings_by_slot=briefings, player_names=["T1", "T2"])
    assert orders[0].verb == "plant_bomb"
    assert orders[1].verb == "push_and_clear"
    assert "A Site" in plan

    coord = TeamIGLCoordinator(min_interval_steps=40, urgent_debounce_steps=16)
    assert coord.should_call("T", 0, ("round_start",))
    coord._last_call_step["T"] = 0
    assert not coord.should_call("T", 10, ("periodic",))
    assert not coord.should_call("T", 10, ("enemy_spotted",))
    assert coord.should_call("T", 18, ("enemy_spotted",))
    assert coord.should_call("T", 45, ("periodic",))


def test_perception_probe_projection_and_scoring() -> None:
    from cs2rl.strikebench.perception_probe import (
        parse_probe_prediction,
        project_world_to_screen,
        score_probe_predictions,
    )

    # Target straight ahead (+X when yaw=0, pitch=0) projects to screen center (0.5, 0.5)
    proj = project_world_to_screen((0.0, 0.0, 64.0), 0.0, 0.0, (500.0, 0.0, 64.0))
    assert proj is not None
    u, v, depth = proj
    assert abs(u - 0.5) < 1e-4 and abs(v - 0.5) < 1e-4 and abs(depth - 500.0) < 1e-3

    # Target behind camera returns None
    assert project_world_to_screen((0.0, 0.0, 64.0), 0.0, 0.0, (-200.0, 0.0, 64.0)) is None

    pred = parse_probe_prediction('{"enemy_visible": true, "enemy_count": 1, "primary_enemy_xy": [0.51, 0.49], "callout": "a_long"}')
    assert pred["enemy_visible"] is True
    assert pred["callout"] == "a_long"

    samples = [
        {"enemy_visible": True, "primary_enemy_xy": [0.50, 0.50], "self_callout": "a_long", "primary_enemy_callout": "a_site"},
        {"enemy_visible": False, "primary_enemy_xy": None, "self_callout": "b_tunnels", "primary_enemy_callout": None},
    ]
    preds = [
        pred,
        {"enemy_visible": False, "enemy_count": 0, "primary_enemy_xy": None, "callout": "b_tunnels"},
    ]
    m = score_probe_predictions(samples, preds)
    assert m["visibility_f1"] == 100.0
    assert m["callout_accuracy"] == 100.0
    assert m["overall_score"] > 95.0


def test_utility_smoke_los_and_flash_blinding() -> None:
    from cs2rl.strikebench.utility import SmokeCloud, UtilityManager, segment_intersects_sphere

    # Segment from (0,0,56) to (500,0,56) passes straight through smoke at (250,0,56)
    assert segment_intersects_sphere((0.0, 0.0, 56.0), (500.0, 0.0, 56.0), (250.0, 0.0, 56.0), 144.0)
    # Segment far away from smoke is clear
    assert not segment_intersects_sphere((0.0, 0.0, 56.0), (500.0, 0.0, 56.0), (250.0, 400.0, 56.0), 144.0)

    mgr = UtilityManager(n_players=2, smokes_per_player=1, flashes_per_player=1)
    mgr.active_smokes.append(
        SmokeCloud(x=250.0, y=0.0, z=56.0, radius=144.0, start_step=0, expires_step=100, team="T", thrower_slot=0, callout="mid_doors")
    )
    mgr.prune_expired(50)
    assert len(mgr.active_smokes) == 1
    mgr.prune_expired(100)
    assert len(mgr.active_smokes) == 0


def test_server_read_only_and_security_hardening(tmp_path: Path) -> None:
    import http.client
    import threading
    from cs2rl.strikebench.server import make_strikebench_server

    server = make_strikebench_server("127.0.0.1", 0, replay_dir=tmp_path, read_only=True)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/api/meta")
        resp = conn.getresponse()
        body = json.loads(resp.read().decode("utf-8"))
        assert resp.status == 200
        assert body["read_only"] is True
        assert resp.getheader("X-Content-Type-Options") == "nosniff"
        assert resp.getheader("X-Frame-Options") == "SAMEORIGIN"

        # POST /api/run must be rejected in read-only mode
        conn.request("POST", "/api/run", body=b"{}", headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 403

        # /downloads/* must be disabled when allow_downloads=False
        conn.request("GET", "/downloads/strikebench_highlights.zip")
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 404

        # Path traversal attempts must return 404
        conn.request("GET", "/api/replays/..%2F..%2Fetc%2Fpasswd")
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 404

        # Invalid Range header on an existing video returns 416
        vdir = tmp_path / "sample_video"
        vdir.mkdir()
        (vdir / "p0.mp4").write_bytes(b"0123456789")
        conn.request("GET", "/api/replays/sample/video/p0.mp4", headers={"Range": "bytes=notanumber"})
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 416
        conn.close()
    finally:
        server.shutdown()
        server.server_close()




