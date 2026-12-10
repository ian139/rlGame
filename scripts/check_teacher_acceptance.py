"""Acceptance check for a sim teacher before it labels or plays live.

Thresholds (set by the coordinator, 2026-12-09; do not edit them to pass):
  - fires with no enemy visible in at most 1% of such steps;
  - when it fires more than 10 degrees off the nearest visible enemy, that step's turn must
    land within 2 degrees (reported as the share that do; must be at least 99%);
  - never fires with only a teammate in front of it (no enemy visible, a teammate within
    5 degrees of the crosshair with a clear line): 0 steps;
  - its turn reduces the aim error (when over 1 degree) in at least 95% of steps; with several
    enemies in view, reducing the error to any one of them counts.

Measured on states the teacher did NOT choose: in the simulator the ego is driven by a
noisy version of the scripted teacher (large aim errors, random key holds, stray shots)
and the checkpoint is only asked what it would do. Run per scenario group (duels, 2v2, 3v3)
of the live eval set v2. Aim error is to the nearer of the enemy's head and chest points.

Usage: python scripts/check_teacher_acceptance.py --ckpt runs/.../latest.pt [--json out.json]
Exit code 1 when any threshold fails.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

from cs2rl.live.scenarios import CombatScenario, SpawnPoint
from cs2rl.models.action_space import ActionSpace
from cs2rl.sim.assets import BLOCK_VISION
from cs2rl.sim.env import PF, FastSimConfig, FastSimVecEnv
from cs2rl.sim.scenarios import EVAL_V2_SCENARIOS
from cs2rl.sim.scripted_teacher import (
    HybridSwitch,
    ScriptedTeacherConfig,
    enemies_in_view,
    hybrid_labels,
    scripted_labels,
)

_spec = importlib.util.spec_from_file_location("train_sim_teacher", Path(__file__).with_name("train_sim_teacher.py"))
_trainer = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_trainer)

THRESHOLDS = {
    "fire_no_enemy_visible_rate": ("max", 0.01),
    "off_target_fire_lands_rate": ("min", 0.99),
    "fire_teammate_only_steps": ("max", 0),
    "label_reduces_aim_error_rate": ("min", 0.95),
}


def teammate_probe_scenarios() -> tuple[CombatScenario, ...]:
    """A teammate standing in front of the ego on A long at several ranges and offsets; both enemies at B site, out of sight."""
    ego = np.array([1420.0, 1280.0, -4.0])
    far = np.array([1120.0, 560.0, 14.0])
    base_yaw = float(np.degrees(np.arctan2(far[1] - ego[1], far[0] - ego[0])))
    out = []
    for frac in (0.15, 0.35, 0.6, 0.9):
        mate = ego + (far - ego) * frac + [0.0, 0.0, 8.0]
        for off in (-4.0, -2.0, 0.0, 2.0, 4.0):
            out.append(
                CombatScenario(
                    f"probe_teammate_f{frac}_y{off}", "skirmish", "de_dust2", "CT",
                    (
                        SpawnPoint("CT", tuple(ego), yaw=base_yaw + off, weapon="weapon_m4a1"),
                        SpawnPoint("CT", tuple(mate), yaw=base_yaw, weapon="weapon_m4a1"),
                        SpawnPoint("T", (-1634.0, 2600.0, 12.0), yaw=-20.0, weapon="weapon_ak47"),
                        SpawnPoint("T", (-1958.0, 2913.0, 40.0), yaw=-35.0, weapon="weapon_ak47"),
                    ),
                    max_steps=64,
                )  # fmt: skip
            )
    return tuple(out)


def measure(policy, scenarios, n: int, steps: int, seed: int, *, probe: bool = False, teacher_version: int = 1, hybrid: bool = False,
            extra_params: dict | None = None) -> dict[str, float]:  # fmt: skip
    params = {("sim", "obs_live_compat"): 1, **(extra_params or {})}
    if probe:  # everyone but the ego stands still, so the teammate stays in front
        params.update({("bot", "reaction_time"): 1e9, ("bot", "move_mode"): 0})
    env = FastSimVecEnv(
        FastSimConfig(num_envs=n, scenarios=scenarios, obs_mode="legal", seed=seed, retakes_as_elimination=True, params=params)
    )
    if policy is not None and hasattr(policy, "trunk") and env.obs_dim > policy.trunk[0].in_features:
        return {"skipped": 1.0}
    space, rng = ActionSpace(), np.random.default_rng(seed)
    # A 6-player teacher on a 2- or 4-player env needs absent blocks added.
    pad = 0 if policy is None or not hasattr(policy, "trunk") else policy.trunk[0].in_features - env.obs_dim
    obs, _ = env.reset(seed)
    p = env.max_players
    from cs2rl.sim.options import EgoOptionDriver, OptionPolicy

    driver = EgoOptionDriver(env, policy, torch.device("cpu")) if isinstance(policy, OptionPolicy) else None
    switch = HybridSwitch(n) if hybrid else None
    c = dict(novis=0, fire_novis=0, far=0, far_lands=0, mate=0, fire_mate=0, big=0, reduces=0, vis=0, fire_on=0, on=0)
    for _ in range(steps):
        o = obs
        if pad:
            # Insert absent other-player blocks before the sound features.
            o = np.concatenate([obs[:, :-48], np.zeros((n, pad), np.float32), obs[:, -48:]], axis=1)
        if driver is not None:  # an option policy: its label is what scripted v4 executes under the chosen option
            act = driver(obs)
            dy = space.dequantize_yaw(act["yaw_bin"])
            dp = space.dequantize_pitch(act["pitch_bin"])
            fire = act["buttons"][:, 7] > 0.5
        elif policy is None:  # calibration: judge the scripted teacher's own labels
            ref = scripted_labels(env, space, ScriptedTeacherConfig(aim_height=61.0, version=teacher_version))
            dy = space.dequantize_yaw(ref["yaw_bin"])
            dp = space.dequantize_pitch(ref["pitch_bin"])
            fire = ref["buttons"][:, 7] > 0.5
        else:
            with torch.no_grad():
                pitch, yaw, btn, _, _ = policy.act(torch.from_numpy(o), greedy=True)
            act = _trainer.to_env_action(pitch, yaw, btn)
            if switch is not None:  # the hybrid labeller: scripted version 2 outside fights
                act = hybrid_labels(env, space, act, switch)
            dy = space.dequantize_yaw(act["yaw_bin"])
            dp = space.dequantize_pitch(act["pitch_bin"])
            fire = act["buttons"][:, 7] > 0.5
        players = env.players
        me = players[:, 0]
        ego_alive = me[:, PF["alive"]] > 0
        alive = (players[:, :, PF["alive"]] > 0) & (players[:, :, PF["active"]] > 0)
        enemy = alive & (players[:, :, PF["team"]] != me[:, None, PF["team"]])
        mate = alive & ~enemy
        mate[:, 0] = False
        # "Visible" here means on the ego's own screen: a clear line of sight and inside the
        # rendered field of view (`enemies_in_view`; the cone since 2026-12-09). Not an enemy a
        # teammate spots, and not one behind the ego: the legal observation flags the first, but
        # turning to either is not what a label for a pixel student should do.
        los = me[:, PF["los_mask"]].astype(np.int64)
        eye = me[:, PF["pos"] : PF["pos"] + 3] + np.stack([np.zeros(n), np.zeros(n), 64.0 - 18.0 * me[:, PF["duck"]]], 1)

        def angles(height: float):
            tgt = players[:, :, PF["pos"] : PF["pos"] + 3].copy()
            tgt[:, :, 2] += height
            to = tgt - eye[:, None, :]
            ey = (np.degrees(np.arctan2(to[:, :, 1], to[:, :, 0])) - me[:, None, PF["yaw"]] + 180.0) % 360.0 - 180.0
            ep = -np.degrees(np.arctan2(to[:, :, 2], np.hypot(to[:, :, 0], to[:, :, 1]))) - me[:, None, PF["pitch"]]
            return ey, ep, tgt

        # Per enemy: aim error before and after the label's turn, to the nearer of head and chest.
        before = np.full((n, p), np.inf)
        after = np.full((n, p), np.inf)
        for h in (61.0, 46.0):
            ey, ep, _ = angles(h)
            b0 = np.hypot(ey, ep)
            a0 = np.hypot(ey - dy[:, None], ep - dp[:, None])
            better = b0 < before
            before = np.where(better, b0, before)
            after = np.where(better, a0, after)
        shown = enemies_in_view(players, los)
        before = np.where(shown, before, np.inf)
        after = np.where(shown, after, np.inf)
        # With several enemies in view the teacher may pick any of them: the label is judged
        # against the enemy it helps most.
        best_before = before.min(1)
        best_after = after.min(1)
        improves = ((after < before) & shown).any(1)
        vis = np.isfinite(best_before) & ego_alive
        novis = ~np.isfinite(best_before) & ego_alive & enemy.any(1)
        # A teammate in front: within 5 degrees of the crosshair with a clear line to the chest.
        ey, ep, tgt = angles(46.0)
        front = mate & (np.hypot(ey, ep) <= 5.0)
        mate_front = np.zeros(n, dtype=bool)
        for k in range(1, p):
            idx = np.flatnonzero(front[:, k] & novis)
            if idx.size:
                out = np.zeros(idx.size, dtype=np.uint8)
                env.core.occluded(np.ascontiguousarray(eye[idx], np.float32), np.ascontiguousarray(tgt[idx, k], np.float32), BLOCK_VISION, out)
                mate_front[idx[out == 0]] = True
        c["novis"] += int(novis.sum())
        c["fire_novis"] += int((fire & novis).sum())
        c["mate"] += int(mate_front.sum())
        c["fire_mate"] += int((fire & mate_front).sum())
        far = vis & fire & (best_before > 10.0)
        c["far"] += int(far.sum())
        c["far_lands"] += int((best_after[far] <= 2.0).sum())
        big = vis & (best_before > 1.0)
        c["big"] += int(big.sum())
        c["reduces"] += int(improves[big].sum())
        on = vis & (best_before <= 2.0)
        c["vis"] += int(vis.sum())
        c["on"] += int(on.sum())
        c["fire_on"] += int((fire & on).sum())

        if probe:
            # Small view wobble only (bins 30-34 are within about 0.4 degrees), no keys.
            obs, _, _, _, _ = env.step(
                {"pitch_bin": rng.integers(31, 34, n), "yaw_bin": rng.integers(30, 35, n), "buttons": np.zeros((n, 12), np.float32)}
            )
            continue
        # Drive the ego with the perturbed scripted actor, not with the checkpoint.
        lab = scripted_labels(env, space, ScriptedTeacherConfig(aim_height=61.0, version=teacher_version))
        buttons = lab["buttons"].copy()
        flip = rng.random(buttons.shape) < 0.12
        flip[:, [8, 10, 11]] = False
        buttons = np.where(flip, 1.0 - buttons, buttons)
        obs, _, _, _, _ = env.step(
            {
                "pitch_bin": np.clip(lab["pitch_bin"] + rng.integers(-6, 7, n), 0, 64),
                "yaw_bin": np.clip(lab["yaw_bin"] + rng.integers(-14, 15, n), 0, 64),
                "buttons": buttons,
            }
        )
    if probe:
        if c["mate"] < 2000:
            raise SystemExit(f"teammate probe reached only {c['mate']} teammate-in-front steps")
        return {"teammate_only_steps": c["mate"], "fire_teammate_only_steps": c["fire_mate"], "fire_no_enemy_visible_rate": c["fire_novis"] / c["novis"]}
    if c["vis"] == 0 or c["novis"] == 0 or c["big"] == 0:
        raise SystemExit("acceptance run did not reach both visible and not-visible states")
    return {
        "steps_enemy_visible": c["vis"],
        "steps_no_enemy_visible": c["novis"],
        "fire_no_enemy_visible_rate": c["fire_novis"] / c["novis"],
        "off_target_fire_steps": c["far"],
        "off_target_fire_lands_rate": c["far_lands"] / c["far"] if c["far"] else 1.0,
        "teammate_only_steps": c["mate"],
        "fire_teammate_only_steps": c["fire_mate"],
        "label_reduces_aim_error_rate": c["reduces"] / c["big"],
        "fire_on_target_rate": c["fire_on"] / max(c["on"], 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--scripted", action="store_true", help="judge the scripted sim teacher instead of a checkpoint (calibrates the check)")
    ap.add_argument("--teacher-version", type=int, default=1, help="scripted teacher version: the one judged with --scripted, and the perturbed driver")
    ap.add_argument("--hybrid", action="store_true", help="judge the hybrid labeller: --ckpt in fights, scripted version 2 otherwise")
    ap.add_argument("--nav-hint", type=int, default=0, help="observation schema 4 or 5, for checkpoints trained with it")
    ap.add_argument("--aim-hint", type=int, default=0, help="observation schema 5, for checkpoints trained with it")
    ap.add_argument("--jitter-pos", type=float, default=32.0, help="random spawn offset (units, +-), so the check is not one trajectory per scenario")
    ap.add_argument("--jitter-yaw", type=float, default=20.0, help="random spawn yaw offset (degrees, +-)")
    ap.add_argument("--envs", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    if args.scripted == bool(args.ckpt):
        raise SystemExit("give exactly one of --ckpt and --scripted")
    policy = None
    if args.ckpt:
        from cs2rl.sim.options import is_option_checkpoint, load_option_policy

        policy = load_option_policy(args.ckpt) if is_option_checkpoint(args.ckpt) else _trainer.load_teacher(args.ckpt)
    hints = {("sim", "obs_nav_hint"): args.nav_hint, ("sim", "obs_aim_hint"): args.aim_hint}
    extra = {**hints, ("sim", "spawn_jitter_pos"): args.jitter_pos, ("sim", "spawn_jitter_yaw"): args.jitter_yaw}
    groups = {
        "duels (1v1)": tuple(s for s in EVAL_V2_SCENARIOS if len(s.spawns) == 2),
        "skirmishes (2v2)": tuple(s for s in EVAL_V2_SCENARIOS if len(s.spawns) == 4),
        "retakes (3v3, elimination)": tuple(s for s in EVAL_V2_SCENARIOS if len(s.spawns) == 6),
    }
    report, failed = {}, 0
    for name, scenarios in groups.items():
        r = measure(policy, scenarios, args.envs, args.steps, seed=11, teacher_version=args.teacher_version, hybrid=args.hybrid, extra_params=extra)
        report[name] = r
        if "skipped" in r:
            print(f"{name}: skipped (checkpoint handles fewer players)")
            continue
        print(f"\n{name}: {r['steps_enemy_visible']:,} steps with an enemy visible, {r['steps_no_enemy_visible']:,} without, "
              f"{r['off_target_fire_steps']:,} off-target fire steps, {r['teammate_only_steps']:,} teammate-in-front steps; "
              f"fires on target {r['fire_on_target_rate']:.3f}")  # fmt: skip
        for key, (kind, bound) in THRESHOLDS.items():
            ok = r[key] <= bound if kind == "max" else r[key] >= bound
            failed += not ok
            print(f"  {'PASS' if ok else 'FAIL'} {key:<30} {r[key]:.4f} {'<=' if kind == 'max' else '>='} {bound}")
    # The teammate threshold, tested on purpose: a teammate in front, no enemy in sight.
    r = measure(policy, teammate_probe_scenarios(), 512, 40, seed=13, probe=True, teacher_version=args.teacher_version, hybrid=args.hybrid, extra_params=hints)
    report["teammate probe"] = r
    ok = r["fire_teammate_only_steps"] == 0
    failed += not ok
    print(f"\nteammate probe: {r['teammate_only_steps']:,} steps with a teammate within 5 degrees of the crosshair and no enemy in sight")
    print(f"  {'PASS' if ok else 'FAIL'} fire_teammate_only_steps       {r['fire_teammate_only_steps']} <= 0   (fire rate with no enemy visible here: {r['fire_no_enemy_visible_rate']:.4f})")
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
