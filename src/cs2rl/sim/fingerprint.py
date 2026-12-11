"""Observation fingerprint: proof that two installs of the simulator build the same observation.

A sim-trained teacher only works if the code that builds its observation at labelling time
(Rust core, collision mesh, visibility/memory/sound rules, observation layout) is the one it
was trained with. Version skew gives different inputs with no error. The fingerprint is the
observation the current install produces for a fixed probe sequence on Dust2, plus the
layout constants. `scripts/train_sim_teacher.py` stores it in every checkpoint and
`SimTeacherPolicy` recomputes and compares it at load, raising on a mismatch and naming the
features that differ.

The probe is compared with a tolerance instead of hashed, so harmless last-bit float
differences between machines do not trip it.

    python -m cs2rl.sim.fingerprint --show --max-players 6
    python -m cs2rl.sim.fingerprint --stamp runs/.../latest.pt    # add it to an older checkpoint
"""

from __future__ import annotations

import argparse
from typing import Any

import cs2rl_sim_core as _core
import numpy as np

from cs2rl.sim.assets import CollisionMesh, load_collision_mesh
from cs2rl.sim.env import OBS_MODES, PF

# Bump when the observation's meaning changes in a way the probe below cannot see.
# Schema 3: own features 18, 20, 21 are inaccuracy, punch pitch and punch yaw (zero in
# live-compatible mode). Schema 4 (`nav_hint` on, live-compatible mode only): the same three
# slots carry the walking hint toward the player's legal goal: sin and cos of the walk
# point's bearing from the view, and the look point's bearing from the view / 180. A schema-3
# checkpoint must never be run on a schema-4 observation or the other way round.
# Schema 5 (`aim_hint` on, with or without the nav hint): for each enemy, block feature 3
# means "in this player's own view" (not "spotted by the team") and block feature 13 (enemy
# health, zero in legal mode) carries the yaw error to the visible body point; own feature 19
# (constant 1 in live-compatible mode) carries the pitch error to the nearest enemy in view.
# Errors are sign(e) * min(1, sqrt(|e| / 16 degrees)).
OBS_SCHEMA = 3
OBS_SCHEMA_NAV_HINT = 4
OBS_SCHEMA_AIM_HINT = 5
# Schema 6 (`bomb_obs` on, needs the aim hint): schema 5 plus the objective block after the
# sound block (`OBS_BOMB` features, see rust/cs2sim_core/src/env.rs).
OBS_SCHEMA_BOMB = 6
# Schema 7 (`perceive` on, needs the aim hint; eyes + brain, docs/sim_live_interface.md):
# enemies known only through perceived detections and (flagged) radar spotting, no sound, no
# enemy facing, no CT bomb position, the round timer in whole seconds.
OBS_SCHEMA_PERCEIVE = 7
TOLERANCE = 2e-3
PROBE_STEPS = 10

# Probe cast: the A retake's six spawn points (three CT, three T), CT first.
_CT = ((600.0, 2120.0, -95.0, 35.0), (460.0, 2100.0, 96.0, 30.0), (1393.0, 1515.0, -4.0, 105.0))
_T = ((1120.0, 2600.0, 96.0, -135.0), (1180.0, 2900.0, 128.0, -110.0), (1323.0, 2152.0, 0.0, -100.0))


def _probe_players(max_players: int, step: int) -> np.ndarray:
    """Player rows for probe step `step`: ego CT, then teammates, then enemies."""
    n_ct = (max_players + 1) // 2
    cast = [(3, *c) for c in _CT[:n_ct]] + [(2, *t) for t in _T[: max_players - n_ct]]
    rows = np.zeros((max_players, _core.PLAYER_FEATS), dtype=np.float32)
    for i, (team, x, y, z, yaw) in enumerate(cast):
        r = rows[i]
        # Everyone drifts and turns a little each step so memory, bearings and sound all change.
        r[PF["active"]] = 1.0
        r[PF["team"]] = team
        r[PF["alive"]] = 0.0 if (i == max_players - 1 and step >= 7) else 1.0
        r[PF["health"]] = 100.0 - 7.0 * step * (i % 2)
        r[PF["pos"] : PF["pos"] + 3] = (x + 9.0 * step * (1 if i % 2 else -1), y + 6.0 * step, z)
        r[PF["vel"] : PF["vel"] + 3] = (230.0 if i % 2 else 40.0, 96.0, 0.0)
        r[PF["pitch"]] = -3.0 + step
        r[PF["yaw"]] = yaw + 11.0 * step * (1 if i % 3 else -1)
        r[PF["grounded"]] = 1.0
        r[PF["duck"]] = 0.5 if (i == 1 and step >= 4) else 0.0
        r[PF["weapon"]] = 16 if team == 3 else 7
        r[PF["clip"]] = 30 - step
        r[PF["reserve"]] = 90
        r[PF["shots_fired"]] = 2.0 if (team == 2 and step in (3, 4)) else 0.0
    return rows


def compute_fingerprint(
    max_players: int, obs_mode: str = "legal", live_compat: bool = True, *, mesh: CollisionMesh | None = None, nav_hint: int = 0, aim_hint: int = 0,
    bomb_obs: bool = False,
    perceive: bool = False,
) -> dict[str, Any]:
    """The current install's fingerprint for this observation configuration."""
    if obs_mode not in OBS_MODES:
        raise ValueError(f"obs_mode must be one of {OBS_MODES}")
    mesh = mesh or load_collision_mesh()
    spawns = np.zeros((1, max_players, 8), dtype=np.float32)
    spawns[0, 0] = (2, 0, 0, 0, 0, 0, 7, 100)
    spawns[0, 1] = (3, 64, 0, 0, 0, 0, 16, 100)
    if nav_hint:  # the hint walks to the scenario's enemy spawn points, so give the probe real ones
        spawns[0, 0, 1:4] = _T[0][:3]
        spawns[0, 1, 1:4] = _CT[0][:3]
    core = _core.SimCore(mesh.triangles, mesh.flags, np.array([[2, 1, 2]], dtype=np.int32), spawns, 1, max_players, 0)
    core.set_param("sim", "obs_mode", float(OBS_MODES.index(obs_mode)))
    core.set_param("sim", "obs_live_compat", float(live_compat))
    if nav_hint and not live_compat:
        raise ValueError("the nav hint uses slots that only live-compatible mode leaves free")
    core.set_param("sim", "obs_nav_hint", float(nav_hint))
    if aim_hint and not live_compat:
        raise ValueError("the aim hint uses slots that only live-compatible mode leaves free")
    core.set_param("sim", "obs_aim_hint", float(aim_hint))
    if bomb_obs and not aim_hint:
        raise ValueError("schema 6 builds on schema 5: the bomb block needs the aim hint")
    core.set_param("sim", "obs_bomb", float(bomb_obs))
    if perceive and not aim_hint:
        raise ValueError("schema 7 builds on schema 5: perception needs the aim hint")
    core.set_param("sim", "perceive", float(perceive))
    core.set_param("sim", "radar_dropout", 0.0)
    obs = np.zeros((1, max_players, int(core.obs_dim)), dtype=np.float32)
    probe = []
    for step in range(PROBE_STEPS):
        players = _probe_players(max_players, step)[None]
        core.observe_external(players, np.array([[step, 320, float(step == 0)]], dtype=np.float32), obs)
        probe.append(obs[0].copy())  # every slot's observation, not just the ego's
    probe_arr = np.stack(probe)
    if not np.isfinite(probe_arr).all() or float(np.abs(probe_arr).sum()) == 0.0:
        raise RuntimeError("observation probe is empty or not finite")
    return {
        "schema": OBS_SCHEMA_PERCEIVE if perceive else OBS_SCHEMA_BOMB if bomb_obs else OBS_SCHEMA_AIM_HINT if aim_hint else OBS_SCHEMA_NAV_HINT if nav_hint else OBS_SCHEMA,
        "nav_hint": int(nav_hint),
        "aim_hint": int(aim_hint),
        "layout": {
            "obs_self": int(_core.OBS_SELF), "obs_other": int(_core.OBS_OTHER), "obs_sound": int(_core.OBS_SOUND),
            "player_feats": int(_core.PLAYER_FEATS), "obs_dim": int(core.obs_dim),
            **({"obs_bomb": int(_core.OBS_BOMB)} if bomb_obs else {}),
            **({"perceive": 1, "bomb_block": int(bomb_obs)} if perceive else {}),
        },  # fmt: skip
        "max_players": int(max_players),
        "obs_mode": obs_mode,
        "live_compat": bool(live_compat),
        "mesh_triangles": int(core.num_triangles),
        "probe": probe_arr,
    }


def fingerprint_mismatch(saved: dict[str, Any], current: dict[str, Any]) -> str | None:
    """None when the two fingerprints agree, else a description of what differs."""
    for key in ("schema", "nav_hint", "aim_hint", "layout", "max_players", "obs_mode", "live_compat", "mesh_triangles"):
        default = 0 if key in ("nav_hint", "aim_hint") else None
        if saved.get(key, default) != current.get(key, default):
            return f"{key}: checkpoint has {saved.get(key)!r}, this install has {current.get(key)!r}"
    a, b = np.asarray(saved["probe"]), np.asarray(current["probe"])
    if a.shape != b.shape:
        return f"probe shape: checkpoint {a.shape}, this install {b.shape}"
    diff = np.abs(a - b)
    if float(diff.max()) > TOLERANCE:
        feats = np.flatnonzero(diff.max(axis=(0, 1)) > TOLERANCE)
        return (
            f"observation probe differs on {len(feats)} of {a.shape[-1]} features "
            f"(max |difference| {float(diff.max()):.4f}; feature indices {feats[:12].tolist()})"
        )
    return None


def describe(fp: dict[str, Any]) -> str:
    """Short printable id: layout plus a checksum of the probe rounded to the tolerance."""
    import hashlib

    digest = hashlib.sha256(np.round(np.asarray(fp["probe"]) / (5 * TOLERANCE)).astype(np.int32).tobytes()).hexdigest()[:12]
    return f"obs-schema{fp['schema']}-p{fp['max_players']}-{fp['obs_mode']}-compat{int(fp['live_compat'])}-dim{fp['layout']['obs_dim']}-tris{fp['mesh_triangles']}-{digest}"


def main() -> None:
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--max-players", type=int, default=6)
    ap.add_argument("--obs-mode", default="legal")
    ap.add_argument("--stamp", type=str, default=None, help="checkpoint to add this install's fingerprint to")
    ap.add_argument("--check", type=str, default=None, help="checkpoint whose fingerprint to compare with this install")
    args = ap.parse_args()
    if args.stamp or args.check:
        path = args.stamp or args.check
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        players = (int(ckpt["obs_dim"]) - int(_core.OBS_SELF) - int(_core.OBS_SOUND)) // int(_core.OBS_OTHER) + 1
        current = compute_fingerprint(players, args.obs_mode, True)
        if args.stamp:
            ckpt["obs_fingerprint"] = current
            torch.save(ckpt, path)
            print(f"stamped {path}: {describe(current)}")
        else:
            if "obs_fingerprint" not in ckpt:
                raise SystemExit(f"{path} has no fingerprint")
            problem = fingerprint_mismatch(ckpt["obs_fingerprint"], current)
            print(f"{path}: {'MATCH ' + describe(current) if problem is None else 'MISMATCH: ' + problem}")
            raise SystemExit(0 if problem is None else 1)
    else:
        print(describe(compute_fingerprint(args.max_players, args.obs_mode, True)))


if __name__ == "__main__":
    main()
