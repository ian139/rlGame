"""The Rust executor (`SimCore.scripted_actions`) gives exactly the Python scripted teacher's actions."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

pytest.importorskip("cs2rl_sim_core", reason="build rust/cs2sim_core with `maturin develop --release`")
torch = pytest.importorskip("torch")

from cs2rl.models.action_space import ActionSpace  # noqa: E402
from cs2rl.sim.assets import resolve_collision_path  # noqa: E402
from cs2rl.sim.env import GF, PF, FastSimConfig  # noqa: E402
from cs2rl.sim.opponents import KINDS, OpponentPoolEnv  # noqa: E402
from cs2rl.sim.options import OptionMember, OptionPolicy, in_view_count, in_view_counts  # noqa: E402
from cs2rl.sim.scenarios import EVAL_V2_SCENARIOS, FULL_ROUND_SCENARIOS, SEARCH_TRAIN_SCENARIOS  # noqa: E402
from cs2rl.sim.scripted_teacher import (  # noqa: E402
    BACK,
    FIRE,
    FORWARD,
    LEFT,
    MOVE_LEFT,
    MOVE_SCRIPT,
    RIGHT,
    ScriptedTeacherConfig,
    scripted_action,
    scripted_action_for_slot,
    scripted_action_rust,
    scripted_actions_rust,
)

pytestmark = pytest.mark.skipif(not resolve_collision_path().is_file(), reason="Dust2 collision mesh is not on this machine")

SCENARIOS = (*FULL_ROUND_SCENARIOS, *EVAL_V2_SCENARIOS, *SEARCH_TRAIN_SCENARIOS)  # the training set
PARAMS = {
    ("sim", "obs_live_compat"): 1.0, ("sim", "obs_nav_hint"): 2.0, ("sim", "obs_aim_hint"): 2.0,
    ("sim", "spawn_jitter_pos"): 32.0, ("sim", "spawn_jitter_yaw"): 20.0, ("sim", "timeout_penalty"): -1.5,
}  # fmt: skip
ALL_KINDS = {"scripted_v4": 0.2, "scripted_v4_hold": 0.2, "scripted_v3": 0.1, "scripted_v2": 0.1, "scripted_v1": 0.1, "fitted": 0.1, "league": 0.2, "scripted_v5": 0.1}
CFG = {v: ScriptedTeacherConfig(aim_height=61.0, version=v) for v in (1, 2, 3, 4, 5)}


def _env(n: int, seed: int, rust: bool, route_cache: bool) -> OpponentPoolEnv:
    params = {**PARAMS, ("sim", "route_cache"): float(route_cache)}
    cfg = FastSimConfig(num_envs=n, scenarios=SCENARIOS, seed=seed, obs_mode="legal", params=params, retakes_as_elimination=True)
    return OpponentPoolEnv(cfg, ALL_KINDS, teammates="scripted_v4", seed=seed, hold_start_share=0.5,
                           search_scenarios=tuple(s.name for s in SEARCH_TRAIN_SCENARIOS), rust_executor=rust)  # fmt: skip


def _league(env: OpponentPoolEnv) -> list:
    """Two greedy option members that pick non-default options often, and a low-level actor."""
    torch.manual_seed(0)
    members = [OptionMember(OptionPolicy(hidden=64, embed=32, default_logit=0.0), torch.device("cpu"), greedy=True) for _ in range(2)]

    def low_level(obs: np.ndarray):
        s = obs[:, :8].sum(axis=1)  # deterministic in the observation
        return np.sin(s) * 3.0, np.cos(s) * 10.0, np.tile((np.arange(12) == FORWARD).astype(np.float32), (len(obs), 1))

    return [members[0], low_level, members[1]]


def _random_options(rng: np.random.Generator, shape: tuple[int, ...]) -> dict[str, np.ndarray]:
    return {
        "move": rng.integers(0, 5, size=shape),
        "hold_fire": rng.random(shape) < 0.3,
        "target_rank": rng.integers(0, 2, size=shape),
    }


def _python_actions(env, version: np.ndarray, opts: dict[str, np.ndarray]):
    """The reference: `scripted_action_for_slot` per slot and version, rows picked by `version`."""
    b, p = version.shape
    d_pitch, d_yaw = np.zeros((b, p), np.float32), np.zeros((b, p), np.float32)
    buttons, has_target = np.zeros((b, p, 12), np.uint8), np.zeros((b, p), bool)
    for j in range(p):
        for v in np.unique(version[:, j]):
            if v == 0:
                continue
            rows = version[:, j] == v
            act = scripted_action_for_slot(env, j, CFG[int(v)], {k: a[:, j] for k, a in opts.items()} if v >= 2 else None)
            d_pitch[rows, j], d_yaw[rows, j] = act["delta_pitch"][rows], act["delta_yaw"][rows]
            buttons[rows, j] = act["buttons"][rows] >= 0.5
            has_target[rows, j] = act["has_target"][rows]
    return d_pitch, d_yaw, buttons, has_target


def _look_far(env) -> np.ndarray:
    """`[B, P, 2]` (non-legal, legal): is the route's look point over 48 u away (the script's `far`)."""
    b, p = env.num_envs, env.max_players
    out = np.zeros((b, p, 2), bool)
    walk, look = np.zeros((b, 3), np.float32), np.zeros((b, 3), np.float32)
    for j in range(p):
        for legal in (0, 1):
            env.core.ego_routes(walk, look, slot=j, legal=bool(legal))
            v = look - env.players[:, j, PF["pos"] : PF["pos"] + 3]
            out[:, j, legal] = np.hypot(v[:, 0], v[:, 1]) > 48.0
    return out


def test_rust_actions_equal_the_python_script_for_every_version_and_option() -> None:
    n, steps = 1024, 150
    env = _env(n, seed=11, rust=True, route_cache=True)  # the Python reference reads the same cache
    env.set_league(_league(env))
    env.reset(11)
    rng = np.random.default_rng(0)
    space = ActionSpace()
    b, p = env.num_envs, env.max_players
    cov: Counter[str] = Counter()
    for _ in range(steps):
        active = env.players[:, :, PF["active"]] > 0
        version = np.where(active, rng.integers(1, 6, size=(b, p)), 0).astype(np.uint8)
        opts = _random_options(rng, (b, p))
        d_pitch, d_yaw = np.full((b, p), 7.0, np.float32), np.full((b, p), 7.0, np.float32)
        buttons = np.full((b, p, 12), 9, np.uint8)
        scripted_actions_rust(env, version, d_pitch, d_yaw, buttons, opts)
        ref_pitch, ref_yaw, ref_buttons, has_target = _python_actions(env, version, opts)
        on = version > 0
        np.testing.assert_array_equal(d_pitch[on], ref_pitch[on])
        np.testing.assert_array_equal(d_yaw[on], ref_yaw[on])
        np.testing.assert_array_equal(buttons[on], ref_buttons[on])
        assert (d_pitch[~on] == 7.0).all() and (buttons[~on] == 9).all(), "wrote a player it was not asked for"
        np.testing.assert_array_equal(space.quantize_yaw(d_yaw[on]), space.quantize_yaw(ref_yaw[on]))
        np.testing.assert_array_equal(space.quantize_pitch(d_pitch[on]), space.quantize_pitch(ref_pitch[on]))
        # Enemies in each player's own view, every slot.
        counts = in_view_counts(env)
        for j in range(p):
            np.testing.assert_array_equal(counts[:, j], in_view_count(env, j, CFG[4]))
        # The ego through the single-player wrapper, as the trainer calls it.
        ego_opts = {k: a[:, 0] for k, a in opts.items()}
        mine, ref = scripted_action_rust(env, CFG[4], ego_opts), scripted_action(env, CFG[4], ego_opts)
        for key in ("delta_pitch", "delta_yaw", "buttons"):
            np.testing.assert_array_equal(mine[key], ref[key])

        # Which branches of the script this step exercised (checked below).
        me = env.players
        alive = on & (me[:, :, PF["alive"]] > 0)
        speed = np.hypot(me[:, :, PF["vel"]], me[:, :, PF["vel"] + 1])
        v2 = alive & (version >= 2)
        cov["compared"] += int(on.sum())
        cov["dead"] += int((on & ~alive).sum())
        for v in (1, 2, 3, 4, 5):
            cov[f"v{v}"] += int((alive & (version == v)).sum())
            cov[f"fire_v{v}"] += int((alive & (version == v) & (buttons[:, :, FIRE] > 0)).sum())
        cov["has_target"] += int((alive & has_target).sum())
        cov["no_target"] += int((alive & ~has_target).sum())
        cov["fire_v4_between_30_and_73"] += int((alive & (version == 4) & (buttons[:, :, FIRE] > 0) & (speed > 30.0)).sum())
        cov["target_reloading"] += int((alive & has_target & (me[:, :, PF["reloading"]] > 0)).sum())
        walking = v2 & ~has_target & (opts["move"] == MOVE_SCRIPT)
        for name, key in (("forward", FORWARD), ("back", BACK), ("left", LEFT), ("right", RIGHT)):
            cov[f"walk_{name}"] += int((walking & (buttons[:, :, key] > 0)).sum())
        cov["walk_held_up"] += int((walking & buttons[:, :, :4].any(axis=2) & (speed < 100.0)).sum())
        # Version 5 braking: in a fight, faster than the gate, movement left to the script.
        braking = alive & (version == 5) & has_target & (opts["move"] == MOVE_SCRIPT) & (speed > 73.0)
        cov["v5_brake"] += int((braking & buttons[:, :, :4].any(axis=2)).sum())
        cov["v5_fight_sidestep_kept"] += int((alive & (version == 5) & has_target & (opts["move"] == MOVE_LEFT) & (buttons[:, :, LEFT] > 0)).sum())
        cov["v1_forward"] += int((alive & (version == 1) & (buttons[:, :, FORWARD] > 0)).sum())
        for m in (1, 2, 3, 4):
            cov[f"move{m}_target"] += int((v2 & has_target & (opts["move"] == m)).sum())
            cov[f"move{m}_walk"] += int((v2 & ~has_target & (opts["move"] == m)).sum())
        far = _look_far(env)
        legal = version >= 3
        look_far = np.where(legal, far[:, :, 1], far[:, :, 0])
        cov["look_near"] += int((v2 & ~has_target & ~look_far).sum())
        cov["look_far"] += int((v2 & ~has_target & look_far).sum())
        # Options that changed the action: compare with the script's own choices.
        plain = {"move": np.zeros((b, p), np.int64), "hold_fire": np.zeros((b, p), bool), "target_rank": np.zeros((b, p), np.int64)}
        dp0, dy0, bt0 = np.zeros((b, p), np.float32), np.zeros((b, p), np.float32), np.zeros((b, p, 12), np.uint8)
        scripted_actions_rust(env, version, dp0, dy0, bt0, plain)
        cov["hold_fire_blocked_a_shot"] += int((v2 & opts["hold_fire"] & (bt0[:, :, FIRE] > 0)).sum())
        cov["second_target_aimed"] += int((v2 & (opts["target_rank"] == 1) & ((dy0 != d_yaw) | (dp0 != d_pitch))).sum())
        cov["second_target_absent"] += int((v2 & has_target & (opts["target_rank"] == 1) & (dy0 == d_yaw) & (dp0 == d_pitch)).sum())

        ego = scripted_action_rust(env, CFG[4], ego_opts)
        env.step(ego)
    assert cov["compared"] > 400_000, cov
    for key in ("v1", "v2", "v3", "v4", "v5"):
        assert cov[key] > 50_000, (key, cov)
    rare = [k for k in cov if k not in ("compared",) and cov[k] < 20]
    assert not rare, f"branches exercised fewer than 20 times: {rare}\n{cov}"


def test_opponent_pool_rust_path_gives_the_same_trajectories() -> None:
    """The whole env, Python path (no route cache) against Rust path (route cache): every buffer equal, every step."""
    n, steps = 256, 300
    envs = [_env(n, seed=3, rust=rust, route_cache=rust) for rust in (False, True)]
    for env in envs:
        env.set_league(_league(env))
        env.reset(3)
    rng = np.random.default_rng(1)
    seen: Counter[str] = Counter()
    for _ in range(steps):
        opts = _random_options(rng, (n,))
        acts = [scripted_action(env, CFG[4], opts) for env in envs]
        for key in acts[0]:
            np.testing.assert_array_equal(acts[0][key], acts[1][key])
        kinds = envs[0].kind.copy()
        for env, act in zip(envs, acts):
            env.step({k: act[k] for k in ("delta_pitch", "delta_yaw", "buttons")})
        a, b = envs
        for name in ("players", "globals", "obs_all", "reward_all", "terminated", "truncated", "_d_pitch", "_d_yaw", "_buttons", "controlled"):
            np.testing.assert_array_equal(getattr(a, name), getattr(b, name), err_msg=name)
        for name in ("move", "engage", "target", "age"):
            np.testing.assert_array_equal(getattr(a.ctrl, name), getattr(b.ctrl, name), err_msg=name)
        np.testing.assert_array_equal(a.kind, b.kind)
        np.testing.assert_array_equal(a.member, b.member)
        active = a.players[:, 1:, PF["active"]].any(axis=1)
        for k, name in enumerate(KINDS):
            seen[name] += int(((kinds == k) & active).sum())
        seen["option_moves"] += int((a.ctrl.move[:, 1:] != 0).sum())
        seen["episodes"] += int((a.terminated | a.truncated).sum())
        seen["searching"] += int(np.isin(a.globals[:, GF["scenario"]], a.search_ids).sum())
    assert all(seen[k] > 200 for k in KINDS), seen
    assert seen["option_moves"] > 1000 and seen["episodes"] > 100 and seen["searching"] > 100, seen
