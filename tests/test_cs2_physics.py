"""Unit tests for Counter-Strike 2 ground/jump physics, AWMH collision, and dream branching."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from cs2rl.data.schema import BUTTON_INDEX, BUTTON_NAMES, DEMO_TICK_RATE, NUM_BUTTONS
from cs2rl.data.world_dataset import MockImageVAE
from cs2rl.env import (
    ActionConfig,
    CS2PhysicsEngineWrapper,
    CS2PhysicsStepper,
    DreamedCS2Env,
    DreamedEnvConfig,
    EngineConfig,
    FactDiTWorldEngine,
    MapCollisionWorld,
    ObservationConfig,
    RandomBot,
    ScenarioConfig,
    cs2_max_speed,
)
from cs2rl.eval.map_assets import MapAssetStore, write_awmh_mesh
from cs2rl.eval.sandbox import BranchRequest, SandboxDataStore
from cs2rl.eval.sandbox_rollout import DreamedRolloutProvider
from cs2rl.models.world_model import FactDiTConfig, FactDiTWorldModel


def _build_test_arena_assets(root: Path, map_name: str = "de_dust2") -> MapAssetStore:
    """Create an `awpy-data` release directory with a multi-feature CS2 collision mesh.

    Geometry features (Source units):
    - Lower floor slab: `x in [-1200, 1200], y in [-1200, 1200], z = 0.0`
    - Raised platform (ledge drop > 18u): `x in [-300, 0], y in [-300, 300], z = 80.0`
    - Gentle ramp (`z: 0 -> 40` over `x: 100 -> 260`, `y in [-200, 200]`)
    - 12-unit stair step (`z = 12` on `x in [300, 420], y in [-200, 200]`, walkable without jump)
    - 56-unit Xbox crate (`z = 56` on `x in [500, 620], y in [-120, 120]`, requires crouch-jump)
    - Vertical blocking wall at `x = 800, y in [-400, 400], z in [0, 180]` (normal `-x`)
    - Low tunnel ceiling (`z = 60` downward normal on `x in [-900, -700], y in [-200, 200]`)
    """
    verts: list[tuple[float, float, float]] = []
    tris: list[tuple[int, int, int]] = []

    def add_quad_up(
        x0: float, y0: float, z0: float, x1: float, y1: float, z1: float, z2: float, z3: float
    ) -> None:
        base = len(verts)
        verts.extend([(x0, y0, z0), (x1, y0, z1), (x1, y1, z2), (x0, y1, z3)])
        # Counter-clockwise in XY -> +Z normal
        tris.append((base, base + 1, base + 2))
        tris.append((base, base + 2, base + 3))

    def add_quad_down(x0: float, y0: float, x1: float, y1: float, z: float) -> None:
        base = len(verts)
        verts.extend([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)])
        # Clockwise in XY -> -Z normal (ceiling)
        tris.append((base, base + 2, base + 1))
        tris.append((base, base + 3, base + 2))

    def add_wall_yz(x: float, y0: float, y1: float, z0: float, z1: float) -> None:
        base = len(verts)
        verts.extend([(x, y0, z0), (x, y1, z0), (x, y1, z1), (x, y0, z1)])
        # Normal (-1, 0, 0)
        tris.append((base, base + 2, base + 1))
        tris.append((base, base + 3, base + 2))

    # Base floor z = 0
    add_quad_up(-1200.0, -1200.0, 0.0, 1200.0, 1200.0, 0.0, 0.0, 0.0)
    # Ledge at z = 80 in its own lane (y in [-800, -500]) so +X drop lands on flat z = 0 floor
    add_quad_up(-300.0, -800.0, 80.0, 0.0, -500.0, 80.0, 80.0, 80.0)
    # Ramp z: 0 -> 40 along +x (y in [-150, 150]) with top plateau out to x = 440
    add_quad_up(100.0, -150.0, 0.0, 260.0, 150.0, 40.0, 40.0, 0.0)
    add_quad_up(260.0, -150.0, 40.0, 440.0, 150.0, 40.0, 40.0, 40.0)
    # 12u curb step at y in [350, 550], x in [100, 450]
    add_quad_up(100.0, 350.0, 12.0, 450.0, 550.0, 12.0, 12.0, 12.0)
    # 56u Xbox crate with front wall at x = 500 (y in [-450, -250])
    add_quad_up(500.0, -450.0, 56.0, 750.0, -250.0, 56.0, 56.0, 56.0)
    add_wall_yz(500.0, -450.0, -250.0, 0.0, 56.0)
    # Tall solid wall at x = 800
    add_wall_yz(800.0, -400.0, 400.0, 0.0, 180.0)
    # Low ceiling at z = 60 over x in [-900, -600]
    add_quad_down(-900.0, -200.0, -600.0, 200.0, 60.0)

    write_awmh_mesh(
        root / "geometry" / f"{map_name}.mesh",
        np.asarray(verts, dtype=np.float32),
        np.asarray(tris, dtype=np.uint32),
    )
    return MapAssetStore(root)


def _btns(*names: str) -> np.ndarray:
    arr = np.zeros(NUM_BUTTONS, dtype=np.float32)
    for n in names:
        arr[BUTTON_INDEX[n]] = 1.0
    return arr


def test_cs2_weapon_speeds_and_stance_caps() -> None:
    assert cs2_max_speed(weapon_id=42) == pytest.approx(250.0)  # Knife
    assert cs2_max_speed(weapon_id=49) == pytest.approx(250.0)  # C4
    assert cs2_max_speed(weapon_id=7) == pytest.approx(215.0)   # AK-47
    assert cs2_max_speed(weapon_id=16) == pytest.approx(225.0)  # M4A4
    assert cs2_max_speed(weapon_id=9, scoped=False) == pytest.approx(200.0)  # AWP unscoped
    assert cs2_max_speed(weapon_id=9, scoped=True) == pytest.approx(100.0)   # AWP scoped
    assert cs2_max_speed(weapon_id=42, duck_pressed=True) == pytest.approx(85.0)
    assert cs2_max_speed(weapon_id=7, walk=True) == pytest.approx(115.0)


def test_jump_arc_no_double_jump_and_ledge_gravity(tmp_path: Path) -> None:
    from cs2rl.eval.map_assets import read_awmh_mesh

    _build_test_arena_assets(tmp_path / "maps")
    mesh = read_awmh_mesh(tmp_path / "maps" / "geometry" / "de_dust2.mesh")
    assert len(mesh.triangles) > 0
    col = MapCollisionWorld(mesh)

    stepper = CS2PhysicsStepper(num_players=10, step_hz=8, collider=col)
    pos = np.zeros((10, 3), dtype=np.float32)
    pos[0] = (-500.0, 0.0, 0.0)
    pos[1] = (-50.0, -650.0, 80.0)  # On 80u ledge facing +X toward the drop at x=0
    alive = np.ones(10, dtype=bool)
    stepper.reset(positions=pos, alive=alive, yaw=np.zeros(10, dtype=np.float32))

    # Player 0 holds jump continuously across 10 steps (1.25s): must execute ONE ~57u CS2 jump
    # and land back on z=0, NEVER flying upward or double-jumping in mid-air!
    zs_p0: list[float] = []
    for _ in range(10):
        stepper.step_player_substeps(0, delta_pitch=0.0, delta_yaw=0.0, buttons=_btns("jump"))
        zs_p0.append(float(stepper.positions[0, 2]))

    peak_z = max(zs_p0)
    assert 50.0 <= peak_z <= 62.0, f"Expected CS2 ~57u jump peak, got {peak_z} ({zs_p0})"
    assert zs_p0[-1] == pytest.approx(0.0, abs=0.2)
    assert bool(stepper.grounded[0]) is True

    # Player 1 walks forward (+X) off the z=80 ledge past x=0 and must fall under gravity to z=0!
    zs_p1: list[float] = []
    for _ in range(10):
        stepper.step_player_substeps(1, delta_pitch=0.0, delta_yaw=0.0, buttons=_btns("forward"))
        zs_p1.append(float(stepper.positions[1, 2]))

    assert float(stepper.positions[1, 0]) > 40.0
    assert any(5.0 < z < 75.0 for z in zs_p1), f"Expected smooth gravity fall arc, got {zs_p1}"
    assert zs_p1[-1] == pytest.approx(0.0, abs=0.2)
    assert bool(stepper.grounded[1]) is True


def test_ramp_climb_stair_step_wall_slide_and_crouch_jump(tmp_path: Path) -> None:
    assets = _build_test_arena_assets(tmp_path / "maps")
    from cs2rl.env.physics import GLOBAL_COLLIDER_CACHE

    col = GLOBAL_COLLIDER_CACHE.get(assets, "de_dust2")
    assert col is not None

    stepper = CS2PhysicsStepper(num_players=10, step_hz=8, collider=col)
    pos = np.zeros((10, 3), dtype=np.float32)
    pos[0] = (80.0, 0.0, 0.0)      # Facing ramp x: 100 -> 260 (z: 0 -> 40, plateau to 440)
    pos[1] = (80.0, 450.0, 0.0)    # Facing 12u stair step at x=100..450
    pos[2] = (770.0, 0.0, 0.0)     # Facing tall wall at x=800 at 45 deg yaw -> should slide in +Y!
    pos[3] = (465.0, -350.0, 0.0)  # Facing 56u Xbox crate at x=500 -> crouch-jump onto z=56!
    pos[4] = (-920.0, 0.0, 0.0)    # Crouching into 60u low tunnel at x in [-900, -600]
    yaw = np.zeros(10, dtype=np.float32)
    yaw[2] = 45.0
    stepper.reset(positions=pos, alive=np.ones(10, dtype=bool), yaw=yaw, weapon_ids=np.full(10, 42))

    for k in range(10):
        # Player 0 walks smoothly up the ramp to z=40 while remaining grounded the whole time.
        stepper.step_player_substeps(0, delta_pitch=0.0, delta_yaw=0.0, buttons=_btns("forward"))
        assert bool(stepper.grounded[0]) is True

        # Player 1 steps up the 12u curb without needing to press jump.
        stepper.step_player_substeps(1, delta_pitch=0.0, delta_yaw=0.0, buttons=_btns("forward"))
        assert bool(stepper.grounded[1]) is True

        # Player 2 hits the x=800 wall (radius=16 -> x <= 784.5) and slides along +Y.
        stepper.step_player_substeps(2, delta_pitch=0.0, delta_yaw=0.0, buttons=_btns("forward"))
        assert float(stepper.positions[2, 0]) <= 785.0

        # Player 3 runs forward + jumps on step 0, then holds forward + duck in mid-air -> lands on z=56!
        btns3 = _btns("forward", "jump") if k == 0 else _btns("forward", "duck")
        stepper.step_player_substeps(3, delta_pitch=0.0, delta_yaw=0.0, buttons=btns3)

        # Player 4 ducks into the z=60 low tunnel, then releases duck inside the tunnel -> stays crouched!
        btns4 = _btns("forward", "duck") if k < 6 else _btns()
        stepper.step_player_substeps(4, delta_pitch=0.0, delta_yaw=0.0, buttons=btns4)

    assert float(stepper.positions[0, 2]) == pytest.approx(40.0, abs=0.5)
    assert float(stepper.positions[1, 2]) == pytest.approx(12.0, abs=0.2)
    assert float(stepper.positions[2, 1]) > 80.0
    assert float(stepper.positions[3, 0]) > 505.0
    assert float(stepper.positions[3, 2]) == pytest.approx(56.0, abs=0.5)
    assert bool(stepper.grounded[3]) is True
    assert -895.0 < float(stepper.positions[4, 0]) < -605.0
    assert float(stepper.duck_amount[4]) > 0.0  # Blocked from standing up under 60u ceiling!


def test_physics_engine_wrapper_blocks_flying_factdit_hallucinations(tmp_path: Path) -> None:
    assets = _build_test_arena_assets(tmp_path / "maps")
    torch.manual_seed(0)
    model = FactDiTWorldModel(
        FactDiTConfig(hidden_dim=32, depth=1, num_heads=2, telemetry_hidden_dim=32)
    )
    # Force the neural telemetry head to hallucinate all 10 players flying at z = +650 in the sky!
    with torch.no_grad():
        last_linear = model.telemetry_head.net[-1]
        assert isinstance(last_linear, torch.nn.Linear)
        last_linear.weight.zero_()
        last_linear.bias.zero_()
        last_linear.bias[:10] = 4.0  # all alive
        for p in range(10):
            last_linear.bias[10 + 3 * p + 2] = 0.65  # +650 Source units Z!
        last_linear.bias[40:50] = 1.0
        last_linear.bias[50] = -4.0
    model.eval()

    cfg = DreamedEnvConfig(
        scenario=ScenarioConfig(maps=("de_dust2",), num_views=2, context_frames=2, max_episode_steps=8),
        engine=EngineConfig(
            backend="factdit",
            vae_backend="mock",
            device="cpu",
            num_denoise_steps=1,
            decode_rgb=True,
        ),
        observation=ObservationConfig(mode="rgb+telemetry"),
        action=ActionConfig(mode="discrete", opponent_controller="noop"),
    )
    raw_engine = FactDiTWorldEngine(cfg, model=model, vae=MockImageVAE(latent_channels=4))
    wrapped = CS2PhysicsEngineWrapper(raw_engine, map_assets=assets, default_map_name="de_dust2")

    init_pos = np.zeros((10, 3), dtype=np.float32)
    for p in range(10):
        init_pos[p] = (-600.0 + 40.0 * p, -400.0, 0.0)
    init_ctx = {
        "map_name": "de_dust2",
        "alive": np.ones(10, dtype=bool),
        "player_positions": init_pos,
        "player_hp": np.full(10, 100.0, dtype=np.float32),
        "bomb_planted": np.array([False]),
        "bomb_coords": np.array([-500.0, -400.0, 200.0], dtype=np.float32),
    }

    with DreamedCS2Env(cfg, engine=wrapped) as env:
        obs, info = env.reset(seed=3, options={"context": init_ctx})
        assert np.allclose(obs["player_positions"][:, 2], 0.0, atol=0.2)
        assert obs["bomb_coords"][2] == pytest.approx(0.0, abs=0.2)

        bot = RandomBot(action_mode="discrete", seed=12)
        bot.reset(obs, info)
        for _ in range(6):
            obs, _, terminated, truncated, info = env.step(bot.act(obs, info))
            # Neither ego nor the 9 non-ego players may fly up toward +650 (max jump peak is ~60u).
            assert np.all(obs["player_positions"][:, 2] >= -0.5)
            assert np.all(obs["player_positions"][:, 2] <= 65.0)
            if terminated or truncated:
                break


def _write_realistic_kinematic_match(cache_dir: Path, map_name: str = "de_dust2") -> None:
    """Write a kinematically consistent 10-player CS2 round (`dx/dt == vel_xy`) with jumps and ramps."""
    meta_dir = cache_dir / "metadata"
    rel_dir = cache_dir / "releases" / "1k"
    lbl_dir = cache_dir / "labels" / f"map={map_name}" / "match=m_real_01"
    for d in (meta_dir, rel_dir, lbl_dir):
        d.mkdir(parents=True, exist_ok=True)

    pq.write_table(
        pa.Table.from_pandas(
            pd.DataFrame([{"match_id": "m_real_01", "map": map_name}]), preserve_index=False
        ),
        meta_dir / "matches.parquet",
    )
    pq.write_table(
        pa.Table.from_pandas(
            pd.DataFrame([{"match_id": "m_real_01", "split": "val"}]), preserve_index=False
        ),
        rel_dir / "matches.parquet",
    )

    freeze_tick = 1000
    end_tick = 1128  # 33 steps at 16 Hz (2.0 seconds)
    ticks = list(range(freeze_tick, end_tick + 1, 2))
    state_rows: list[dict[str, Any]] = []
    action_rows: list[dict[str, Any]] = []

    for tk in ticks:
        t_sec = (tk - freeze_tick) / float(DEMO_TICK_RATE)
        for pid in range(10):
            is_ct = pid < 5
            # Player 2 runs at 240 u/s in +Y; Player 3 counter-strafes (runs for 0.75s then stops!).
            if pid == 2:
                vx, vy = 0.0, 240.0
                px, py = -500.0, -400.0 + 240.0 * t_sec
            elif pid == 3:
                t_move = min(t_sec, 0.75)
                vx = 215.0 if t_sec < 0.75 else 0.0
                vy = 0.0
                px, py = -800.0 + 215.0 * t_move, -500.0
            else:
                vx, vy = 0.0, 0.0
                px, py = -600.0 + 50.0 * pid, 600.0 if is_ct else -600.0

            state_rows.append(
                {
                    "tick": tk,
                    "player_id": pid,
                    "round_idx": 0,
                    "pitch": 0.0,
                    "yaw": 90.0 if pid == 2 else 0.0,
                    "pos_x": float(px),
                    "pos_y": float(py),
                    "pos_z": 0.0,
                    "vel_x": float(vx),
                    "vel_y": float(vy),
                    "vel_z": 0.0,
                    "grounded": True,
                    "duck_amount": 0.0,
                    "active_weapon_id": 4 if pid == 2 else 7,
                    "inventory_ids": [16, 4, 42],
                    "is_scoped": False,
                    "zoom_level": 0,
                    "is_reloading": False,
                    "ammo_clip": 20,
                    "ammo_reserve": 60,
                    "player_alive": True,
                    "health": 100,
                    "armor_value": 100,
                    "has_helmet": True,
                    "has_defuser": is_ct,
                    "has_bomb": pid == 6,
                    "balance": 4000,
                    "flash_duration": 0.0,
                    "took_fire_damage": False,
                    "team_num": 3 if is_ct else 2,
                    "t_score": 1,
                    "ct_score": 1,
                    "kills": 0,
                }
            )
            act: dict[str, Any] = {
                "tick": tk,
                "player_id": pid,
                "round_idx": 0,
                "delta_pitch": 0.0,
                "delta_yaw": 0.0,
                "weapon_select": 0,
            }
            for b in BUTTON_NAMES:
                act[b] = False
            action_rows.append(act)

    events = [
        {
            "tick": freeze_tick,
            "event": "round_freeze_end",
            "round_idx": 0,
            "winner": "CT",
            "reason": "ct_killed",
            "user_id": -1,
            "attacker_id": -1,
        },
        {
            "tick": end_tick,
            "event": "round_end",
            "round_idx": 0,
            "winner": "CT",
            "reason": "ct_killed",
            "user_id": -1,
            "attacker_id": -1,
        },
    ]
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(state_rows), preserve_index=False), lbl_dir / "states.parquet")
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(action_rows), preserve_index=False), lbl_dir / "actions.parquet")
    pq.write_table(pa.Table.from_pandas(pd.DataFrame(events), preserve_index=False), lbl_dir / "events.parquet")


def test_dreamed_rollout_keeps_non_ego_realistic_and_grounded(tmp_path: Path) -> None:
    assets = _build_test_arena_assets(tmp_path / "maps")
    cache_dir = tmp_path / "cs2"
    _write_realistic_kinematic_match(cache_dir)
    store = SandboxDataStore(cache_dir=cache_dir, release="1k", tick_stride=4)
    ctx = store.load_round_context("m_real_01", 0)

    # Branch at step 0 with player 0 controlled by random (jumping/moving), others follow recorded CS2 motion.
    prov = DreamedRolloutProvider(backend="mock", map_assets=assets)
    res = prov.branch(
        ctx,
        BranchRequest(
            match_id="m_real_01",
            round_idx=0,
            step=0,
            player_id=0,
            controller="random",
            horizon_steps=16,
            extra={"seed": 42},
        ),
    )
    assert res["status"] == "ready", res["message"]
    frames = res["frames"]
    assert len(frames) == 17

    # All 10 players stay grounded or within legal CS2 jump height [0, 62] on every single frame.
    for fr in frames:
        for p in fr["players"]:
            assert -0.2 <= p["z"] <= 62.0, (fr["k"], p)

    # Non-controlled Player 2 ran 2.0s at 240 u/s (+480 in Y) and stayed on z=0.
    p2_end = next(p for p in frames[-1]["players"] if p["player_id"] == 2)
    assert p2_end["y"] == pytest.approx(-400.0 + 240.0 * 2.0, abs=2.0)
    assert p2_end["z"] == pytest.approx(0.0, abs=0.2)

    # Non-controlled Player 3 ran for 0.75s (+161.25 in X) and counter-strafed cleanly to a stop!
    p3_mid = next(p for p in frames[8]["players"] if p["player_id"] == 3)
    p3_end = next(p for p in frames[-1]["players"] if p["player_id"] == 3)
    assert p3_mid["x"] == pytest.approx(-800.0 + 215.0 * 0.75, abs=2.0)
    assert p3_end["x"] == pytest.approx(-800.0 + 215.0 * 0.75, abs=2.0)
    assert p3_end["z"] == pytest.approx(0.0, abs=0.2)


def test_swept_floor_landing_never_tunnels_thin_upper_slab(tmp_path: Path) -> None:
    """Fast falls from tall ledges (e.g. Dust2 Suicide 170u drop) must catch thin upper floor slabs."""
    verts = np.array(
        [
            [-200.0, -200.0, -32.0],
            [200.0, -200.0, -32.0],
            [200.0, 200.0, -32.0],
            [-200.0, 200.0, -32.0],
            [-200.0, -200.0, 1.0],
            [200.0, -200.0, 1.0],
            [200.0, 200.0, 1.0],
            [-200.0, 200.0, 1.0],
        ],
        dtype=np.float32,
    )
    tris = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], dtype=np.uint32)
    mesh_path = tmp_path / "geometry" / "de_dust2.mesh"
    write_awmh_mesh(mesh_path, verts, tris)
    from cs2rl.eval.map_assets import read_awmh_mesh

    col = MapCollisionWorld(read_awmh_mesh(mesh_path))
    stepper = CS2PhysicsStepper(num_players=10, step_hz=8, collider=col)
    pos = np.zeros((10, 3), dtype=np.float32)
    pos[0] = (0.0, 0.0, 175.0)
    grounded = np.ones(10, dtype=bool)
    grounded[0] = False
    stepper.reset(positions=pos, alive=np.ones(10, dtype=bool), grounded=grounded)

    for _ in range(10):
        stepper.step_player_substeps(0, delta_pitch=0.0, delta_yaw=0.0, buttons=_btns())

    assert bool(stepper.grounded[0]) is True
    assert float(stepper.positions[0, 2]) == pytest.approx(1.0, abs=0.2)


def test_plant_site_handles_pyarrow_na_coords() -> None:
    df = pd.DataFrame(
        [{"event": "bomb_planted", "event_x": pd.NA, "event_y": pd.NA, "event_z": pd.NA}]
    )

    class _DummyRound:
        events_df = df

    site = DreamedRolloutProvider._plant_site(
        _DummyRound(), {"planted": False, "x": None, "y": None, "z": None}
    )
    assert site.shape == (3,)
    assert np.all(np.isfinite(site))


def test_weapon_class_to_weapon_id_canonical_roundtrip() -> None:
    from cs2rl.env.physics import weapon_class_to_weapon_id
    from cs2rl.models.action_space import ActionSpace

    for wid in (0, 7, 16, 60, 9, 1, 4, 61, 42, 49):
        cls_id = int(ActionSpace.encode_weapon_select(np.asarray([wid]))[0])
        assert weapon_class_to_weapon_id(cls_id) == wid


def test_stage2_dream_bot_never_cancels_opposing_keys_and_uses_expected_aim(
    tmp_path: Path,
) -> None:
    from test_sandbox_stage15 import _write_synthetic_cached_match

    from cs2rl.eval.sandbox_rollout import _Stage2DreamBot
    from cs2rl.models.policy import VisualActionPolicy, VisualActionPolicyConfig

    torch.manual_seed(0)
    policy = VisualActionPolicy(
        VisualActionPolicyConfig(
            backbone="dinov2_s",
            pretrained=False,
            img_height=56,
            img_width=112,
            spatial_pool_h=4,
            spatial_pool_w=8,
            d_model=32,
            n_layers=1,
            n_heads=4,
            mlp_ratio=2.0,
            dropout=0.0,
            use_aux_heads=False,
        )
    ).eval()

    # Reproduce the exact OR-aggregated jiggle-peek pathology:
    # simultaneous high left+right (~0.83) + high duck (~0.95) + modal yaw bin 32 (0 deg) with left skew.
    with torch.no_grad():
        for head in (policy.button_head, policy.yaw_head, policy.pitch_head):
            last = head[-1] if isinstance(head, torch.nn.Sequential) else head
            assert isinstance(last, torch.nn.Linear)
            last.weight.zero_()
            last.bias.zero_()
        btn_last = (
            policy.button_head[-1]
            if isinstance(policy.button_head, torch.nn.Sequential)
            else policy.button_head
        )
        yaw_last = (
            policy.yaw_head[-1]
            if isinstance(policy.yaw_head, torch.nn.Sequential)
            else policy.yaw_head
        )
        assert isinstance(btn_last, torch.nn.Linear)
        assert isinstance(yaw_last, torch.nn.Linear)
        btn_last.bias.fill_(-3.0)
        btn_last.bias[BUTTON_INDEX["left"]] = 1.6    # sigmoid ~ 0.832
        btn_last.bias[BUTTON_INDEX["right"]] = 1.65  # sigmoid ~ 0.839 (within 0.10 -> strafe burst!)
        btn_last.bias[BUTTON_INDEX["duck"]] = 2.9    # sigmoid ~ 0.948
        # Bin 32 (0.0 deg) is the argmax mode, while bin 24 (-2.8 deg) carries skew mass.
        yaw_last.bias.fill_(-8.0)
        yaw_last.bias[32] = 3.0
        yaw_last.bias[24] = 2.6

    bot = _Stage2DreamBot(policy, seed=1)
    bot.reset({"rgb": np.zeros((56, 112, 3), dtype=np.uint8)}, {})
    dummy_rgb = np.zeros((56, 112, 3), dtype=np.uint8)
    seen_left = False
    seen_right = False
    for _ in range(8):
        act = bot.act({"rgb": dummy_rgb}, {})
        b = act["buttons"]
        # Opposing directional keys must never fire together!
        assert not (b[BUTTON_INDEX["left"]] > 0.5 and b[BUTTON_INDEX["right"]] > 0.5)
        assert not (b[BUTTON_INDEX["forward"]] > 0.5 and b[BUTTON_INDEX["back"]] > 0.5)
        assert (b[BUTTON_INDEX["left"]] > 0.5) or (b[BUTTON_INDEX["right"]] > 0.5)
        seen_left = seen_left or bool(b[BUTTON_INDEX["left"]] > 0.5)
        seen_right = seen_right or bool(b[BUTTON_INDEX["right"]] > 0.5)
        assert act["delta_yaw"] < -0.2  # Expected value reflects skew even though bin 32 is modal!
    assert seen_left and seen_right

    # Verify full DreamedRolloutProvider moves the controlled player rather than freezing at 0.0!
    _write_synthetic_cached_match(tmp_path / "cs2")
    store = SandboxDataStore(cache_dir=tmp_path / "cs2", release="1k", tick_stride=4)
    ctx = store.load_round_context("m_synth_01", 0)
    prov = DreamedRolloutProvider(backend="mock", policy=policy)
    res = prov.branch(
        ctx,
        BranchRequest(
            match_id="m_synth_01",
            round_idx=0,
            step=2,
            player_id=1,
            controller="stage2_bot",
            horizon_steps=12,
        ),
    )
    assert res["status"] == "ready", res["message"]
    p_frames = [next(p for p in fr["players"] if p["player_id"] == 1) for fr in res["frames"]]
    step_dists = [
        float(np.hypot(b["x"] - a["x"], b["y"] - a["y"]))
        for a, b in zip(p_frames, p_frames[1:], strict=False)
    ]
    assert sum(step_dists) > 100.0
    assert p_frames[-1]["yaw"] != p_frames[0]["yaw"]


def test_dead_player_branch_returns_unavailable(tmp_path: Path) -> None:
    from test_sandbox_stage15 import _write_synthetic_cached_match

    _write_synthetic_cached_match(tmp_path / "cs2")
    store = SandboxDataStore(cache_dir=tmp_path / "cs2", release="1k", tick_stride=4)
    ctx = store.load_round_context("m_synth_01", 0)
    prov = DreamedRolloutProvider(backend="mock")

    # Player 5 dies at tick 1032 (step 8); branching at step 10 must reject cleanly.
    dead_res = prov.branch(
        ctx,
        BranchRequest(
            match_id="m_synth_01",
            round_idx=0,
            step=10,
            player_id=5,
            controller="random",
            horizon_steps=8,
        ),
    )
    assert dead_res["status"] == "unavailable"
    assert "dead" in dead_res["message"].lower()

    # Before death (step 2), player 5 branches normally.
    alive_res = prov.branch(
        ctx,
        BranchRequest(
            match_id="m_synth_01",
            round_idx=0,
            step=2,
            player_id=5,
            controller="random",
            horizon_steps=8,
        ),
    )
    assert alive_res["status"] == "ready", alive_res["message"]


def test_wall_corner_steering_turns_blocked_bot_into_open_corridor(tmp_path: Path) -> None:
    from cs2rl.eval.sandbox_rollout import _steer_around_wall_if_blocked

    assets = _build_test_arena_assets(tmp_path / "maps")
    from cs2rl.env.physics import GLOBAL_COLLIDER_CACHE

    col = GLOBAL_COLLIDER_CACHE.get(assets, "de_dust2")
    assert col is not None

    stepper = CS2PhysicsStepper(num_players=10, step_hz=8, collider=col)
    pos = np.zeros((10, 3), dtype=np.float32)
    pos[0] = (778.0, 0.0, 0.0)  # Facing +X (yaw = 0) directly into solid wall at x = 800
    stepper.reset(
        positions=pos,
        alive=np.ones(10, dtype=bool),
        yaw=np.zeros(10, dtype=np.float32),
        weapon_ids=np.full(10, 7, dtype=np.int64),
    )

    turn_sign = 1.0
    fwd_btns = _btns("forward")
    path_xy: list[tuple[float, float]] = [(float(pos[0, 0]), float(pos[0, 1]))]
    for _ in range(8):
        pre_xy = stepper.positions[0, :2].copy()
        pre_gr = bool(stepper.grounded[0])
        stepper.step_player_substeps(0, delta_pitch=0.0, delta_yaw=0.0, buttons=fwd_btns)
        turn_sign = _steer_around_wall_if_blocked(
            stepper,
            col,
            0,
            pre_xy=pre_xy,
            pre_grounded=pre_gr,
            buttons=fwd_btns,
            weapon_class=0,
            delta_yaw=0.0,
            turn_sign=turn_sign,
        )
        path_xy.append((float(stepper.positions[0, 0]), float(stepper.positions[0, 1])))

    tot_dist = sum(
        float(np.hypot(b[0] - a[0], b[1] - a[1]))
        for a, b in zip(path_xy, path_xy[1:], strict=False)
    )
    assert tot_dist > 140.0
    assert abs(float(stepper.positions[0, 1])) > 100.0
    assert abs(float(stepper.yaw[0])) >= 40.0


def test_3d_line_of_sight_blocks_walls_and_resolves_headshot_and_awp_kills(
    tmp_path: Path,
) -> None:
    assets = _build_test_arena_assets(tmp_path / "maps")
    from cs2rl.env.physics import GLOBAL_COLLIDER_CACHE

    col = GLOBAL_COLLIDER_CACHE.get(assets, "de_dust2")
    assert col is not None

    # Open lane has clear LOS; solid wall at x=800 (z in [0, 180], y in [-400, 400]) blocks LOS!
    assert col.has_line_of_sight((-200.0, -900.0, 64.0), (200.0, -900.0, 64.0)) is True
    assert col.has_line_of_sight((700.0, 0.0, 64.0), (900.0, 0.0, 64.0)) is False
    # 56u Xbox crate at x=500 (y in [-450, -250]): blocks torso (z=38) while exposing head (z=62)!
    assert col.has_line_of_sight((420.0, -350.0, 64.0), (540.0, -350.0, 38.0)) is False
    assert col.has_line_of_sight((420.0, -350.0, 64.0), (540.0, -350.0, 62.0)) is True

    stepper = CS2PhysicsStepper(num_players=10, step_hz=8, collider=col)
    pos = np.zeros((10, 3), dtype=np.float32)
    pos[0] = (0.0, -900.0, 0.0)      # CT with scoped AWP (wid=9)
    pos[5] = (300.0, -900.0, 0.0)    # T target 1 in open view
    pos[6] = (450.0, -900.0, 0.0)    # T target 2 behind target 1
    pos[1] = (700.0, 0.0, 0.0)       # CT with AK-47 (wid=7) facing x=800 wall
    pos[7] = (900.0, 0.0, 0.0)       # T behind solid x=800 wall -> must NOT take damage!
    pos[2] = (0.0, -1050.0, 0.0)     # CT with AK-47 (wid=7) aiming at T target 8 head
    pos[8] = (250.0, -1050.0, 0.0)   # T target 8 in open view
    yaw = np.zeros(10, dtype=np.float32)
    pitch = np.zeros(10, dtype=np.float32)
    # Eye is z=64, standing head center is z=61 -> slight downward pitch ~0.68 deg hits head!
    pitch[0] = 3.0   # Aims slightly down into torso of pos[5]
    pitch[2] = 0.65  # Aims straight at head of pos[8]
    scoped = np.zeros(10, dtype=bool)
    scoped[0] = True
    wids = np.array([9, 7, 7, 7, 7, 7, 7, 7, 7, 7], dtype=np.int64)
    is_ct = np.array([True] * 5 + [False] * 5, dtype=bool)
    hp = np.full(10, 100.0, dtype=np.float32)
    stepper.reset(positions=pos, alive=np.ones(10, dtype=bool), pitch=pitch, yaw=yaw, scoped=scoped, weapon_ids=wids)

    # 1. Scoped AWP body shot kills T #5 in one shot (115 dmg) and enters 1.25s bolt cooldown.
    hits0 = stepper.resolve_weapon_shot(0, is_ct, hp, fire_pressed=True)
    assert len(hits0) == 1
    assert hits0[0].victim_id == 5 and hits0[0].killed is True and hits0[0].weapon_name == "AWP"
    assert bool(stepper.alive[5]) is False and hp[5] == 0.0
    # Next 8 Hz step (0.125s later), AWP is still cycling bolt -> cannot kill T #6 yet!
    hits0_cd = stepper.resolve_weapon_shot(0, is_ct, hp, fire_pressed=True)
    assert hits0_cd == []
    assert bool(stepper.alive[6]) is True

    # 2. AK-47 blocked by solid x=800 wall deals zero hits/damage to T #7!
    hits1 = stepper.resolve_weapon_shot(1, is_ct, hp, fire_pressed=True)
    assert hits1 == []
    assert hp[7] == 100.0 and bool(stepper.alive[7]) is True

    # 3. AK-47 headshot kills T #8 in a single shot!
    hits2 = stepper.resolve_weapon_shot(2, is_ct, hp, fire_pressed=True)
    assert any(h.victim_id == 8 and h.headshot and h.killed for h in hits2)
    assert bool(stepper.alive[8]) is False and hp[8] == 0.0


def test_dream_rollout_counterfactual_combat_and_butterfly_effect(tmp_path: Path) -> None:
    from test_sandbox_stage15 import _write_synthetic_cached_match

    from cs2rl.models.policy import VisualActionPolicy, VisualActionPolicyConfig

    _write_synthetic_cached_match(tmp_path / "cs2")
    store = SandboxDataStore(cache_dir=tmp_path / "cs2", release="1k", tick_stride=4)
    ctx = store.load_round_context("m_synth_01", 0)

    # Case A: Branching on uninvolved player #1 preserves #0 killing #5 at tick 1032,
    # while uninvolved players keep exact 100 HP (zero neural HP bleed).
    res_a = DreamedRolloutProvider(backend="mock").branch(
        ctx,
        BranchRequest(
            match_id="m_synth_01",
            round_idx=0,
            step=2,
            player_id=1,
            controller="noop",
            horizon_steps=8,
        ),
    )
    assert res_a["status"] == "ready", res_a["message"]
    kills_a = [e for e in res_a["events"] if e["type"] == "kill"]
    assert any(
        e.get("attacker_id") == 0 and e.get("player_id") == 5 and e.get("weapon_name") == "M4A4"
        for e in kills_a
    )
    p1_end = next(p for p in res_a["frames"][-1]["players"] if p["player_id"] == 1)
    p5_end = next(p for p in res_a["frames"][-1]["players"] if p["player_id"] == 5)
    assert p1_end["hp"] == 100 and p1_end["alive"] is True
    assert p5_end["hp"] == 0 and p5_end["alive"] is False

    # Case B (Butterfly effect): Controlled T player #6 stands right in front of CT #0 and
    # eliminates #0 on step k=1 BEFORE tick 1032 -> dead #0 can no longer kill #5 at tick 1032!
    torch.manual_seed(0)
    policy = VisualActionPolicy(
        VisualActionPolicyConfig(
            backbone="dinov2_s",
            pretrained=False,
            img_height=56,
            img_width=112,
            spatial_pool_h=4,
            spatial_pool_w=8,
            d_model=32,
            n_layers=1,
            n_heads=4,
            mlp_ratio=2.0,
            dropout=0.0,
            use_aux_heads=False,
        )
    ).eval()

    # Aim T #6 at CT #0 in the round data so #6 sees #0 in front FOV on step k=1 and fires AK-47!
    ctx2 = store.load_round_context("m_synth_01", 0)
    er2 = ctx2.raw_round
    # Put T #6 (t slot 1) facing +Y toward CT #0 at (-400, 200) from (-400, 0) with AK-47 (wid=7)
    from cs2rl.data.parquet_trajectory import _P_IDX

    s_t6 = int(er2.player_slot[0, 6])
    er2.t_features_norm[:, s_t6, _P_IDX["pos_x"]] = -396.0
    er2.t_features_norm[:, s_t6, _P_IDX["pos_y"]] = 50.0
    er2.yaw[:, 6] = 90.0
    er2.pitch[:, 6] = 0.65
    er2.active_weapon_id[:, 6] = 9  # Scoped AWP one-shot kill on CT #0!
    er2.t_features_norm[:, s_t6, _P_IDX["is_scoped"]] = 1.0

    res_b = DreamedRolloutProvider(backend="mock", policy=policy).branch(
        ctx2,
        BranchRequest(
            match_id="m_synth_01",
            round_idx=0,
            step=1,
            player_id=6,
            controller="stage2_bot",
            horizon_steps=8,
        ),
    )
    assert res_b["status"] == "ready", res_b["message"]
    kills_b = [e for e in res_b["events"] if e["type"] == "kill"]
    # Controlled player #6 killed CT #0!
    assert any(e.get("attacker_id") == 6 and e.get("player_id") == 0 for e in kills_b)
    # Because CT #0 died before tick 1032, T #5 SURVIVES the round!
    p5_b = next(p for p in res_b["frames"][-1]["players"] if p["player_id"] == 5)
    assert p5_b["alive"] is True and p5_b["hp"] == 100



