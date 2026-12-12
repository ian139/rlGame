#!/usr/bin/env python3
"""cs2.c movement fidelity: replay live CS2 movement windows in cs2.c and compare positions.

Same windows, horizons and delay handling as the fast sim's live check (fast-sim worktree,
`src/cs2rl/sim/validate_live.py`: `_replay_live`, `live_movement_errors`, `fit_delays`), so the numbers sit
next to `live_validation_report.json`:

- episodes recorded through the live bridge (16 Hz steps of 4 ticks): windows of 16 steps starting at step
  8, stride 8, kept only where the server advanced exactly 4 ticks on every step;
- start state from the snapshot at the window start (pos, vel, duck amount, grounded, jump held, yaw);
- per 64 Hz tick: keys of step j (keys of step j-1 for the first `key_delay` ticks) and yaw of the
  snapshot after step j (the snapshot before it for the first `mouse_delay` ticks);
- position error after 1, 4 and 16 steps; the delays are fitted on the train episodes (mean error at
  4 steps) and reported on held-out episodes. Split as in the fast-sim report: train dry2 M4A4 (7 files),
  held-out dry2 AK-47 + trace/move_0000..0003 (7 files).

cs2.c side: mode 3 (free roam, one player), the controlled player's `CS2PlayerState` overwritten with the
window's start state, then stepped one tick per call through `cs2_wm_step_continuous_into` (the RL entry
point) with move_fwd = forward - back, move_right = right - left, jump/duck/walk buttons, and delta_yaw set
each tick to reach the recorded yaw (cs2.c: positive delta_yaw turns right).

Usage (GPU node): python movement_replay.py --lib .../libcs2.so --map .../de_dust2.cs2map \
    --offsets data/state_offsets.json --data data --out out/movement.json
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cs2c_raw import BTN_DUCK, BTN_JUMP, BTN_WALK, FL_DUCKING, FL_ONGROUND, FLI_JUMP_HELD, RawCS2C  # noqa: E402

BUTTONS = ("forward", "back", "left", "right", "jump", "duck", "walk", "fire", "rightclick", "reload", "inspect", "use")
B = {k: i for i, k in enumerate(BUTTONS)}
TPS = 4
HORIZON_STEPS = (1, 4, 16)
HORIZON, STRIDE, FIRST = 16, 8, 8
LIVE_WEAPON_TO_CS2C = {7: 4, 16: 5}  # live item def -> cs2.c id: AK-47, M4A4


def load_episode(path: Path) -> dict:
    """Same fields as validate_live.load_episode (ego only)."""
    with gzip.open(path, "rt") as f:
        d = json.load(f)
    meta, steps = d["meta"], d["steps"]
    slot = int(meta["ego_slot"])
    snaps = [meta["reset_snapshot"], *(s["snapshot"] for s in steps)]
    ego = [next(p for p in sn["players"] if p["slot"] == slot) for sn in snaps]
    keys = np.zeros((len(steps), 12), dtype=np.uint8)
    for i, s in enumerate(steps):
        for k in s["keys"]:
            keys[i, B[k]] = 1
    return {
        "path": str(path), "label": str(meta["label"]), "weapon_id": int(ego[0]["active_weapon_id"]), "keys": keys,
        "tick": np.array([sn["tick"] for sn in snaps], dtype=np.int64),
        "pos": np.array([[p["pos_x"], p["pos_y"], p["pos_z"]] for p in ego], dtype=np.float32),
        "vel": np.array([[p["vel_x"], p["vel_y"], p["vel_z"]] for p in ego], dtype=np.float32),
        "yaw": np.array([p["yaw"] for p in ego], dtype=np.float64),
        "pitch": np.array([p["pitch"] for p in ego], dtype=np.float64),
        "grounded": np.array([p["grounded"] for p in ego], dtype=bool),
        "duck": np.array([p["duck_amount"] for p in ego], dtype=np.float32),
    }


def build_windows(eps: list[dict], key_delay: int, mouse_delay: int) -> dict:
    """Windows exactly as validate_live._replay_live builds them."""
    rows: dict[str, list] = {k: [] for k in ("pos0", "vel0", "duck0", "g0", "j0", "d0", "yaw0", "pitch0", "wpn", "yaw", "btn", "true", "true_vel", "label")}
    for e in eps:
        n = len(e["keys"])
        ok = np.diff(e["tick"]) == TPS
        for s0 in range(FIRST, n - HORIZON, STRIDE):
            if not ok[s0 : s0 + HORIZON].all():
                continue
            yaw = np.zeros(HORIZON * TPS)
            btn = np.zeros((HORIZON * TPS, 12), dtype=np.uint8)
            for k in range(HORIZON):
                j = s0 + k
                for t in range(TPS):
                    btn[k * TPS + t] = e["keys"][j] if t >= key_delay else e["keys"][j - 1]
                    yaw[k * TPS + t] = e["yaw"][j + 1] if t >= mouse_delay else e["yaw"][j]
            rows["pos0"].append(e["pos"][s0])
            rows["vel0"].append(e["vel"][s0])
            rows["duck0"].append(e["duck"][s0])
            rows["g0"].append(bool(e["grounded"][s0]))
            rows["j0"].append(bool(e["keys"][s0 - 1, B["jump"]]))
            rows["d0"].append(bool(e["keys"][s0 - 1, B["duck"]]))
            rows["yaw0"].append(e["yaw"][s0])
            rows["pitch0"].append(e["pitch"][s0])
            rows["wpn"].append(LIVE_WEAPON_TO_CS2C[e["weapon_id"]])
            rows["yaw"].append(yaw)
            rows["btn"].append(btn)
            rows["true"].append(e["pos"][s0 + 1 : s0 + 1 + HORIZON])
            rows["true_vel"].append(e["vel"][s0 + 1 : s0 + 1 + HORIZON])
            rows["label"].append(e["label"])
    if not rows["label"]:
        raise ValueError("no replayable live windows")
    return {k: (v if k == "label" else np.array(v)) for k, v in rows.items()}


def replay_cs2c(env: RawCS2C, w: dict) -> tuple[np.ndarray, np.ndarray]:
    """cs2.c (pos, vel) after each 4-tick step, [W, 16, 3]."""
    n = env.n
    assert len(w["label"]) == n
    dev = "cuda"
    zf = torch.zeros(n, device=dev)
    env.set("p.pos", torch.as_tensor(w["pos0"]), count=3)
    env.set("p.vel", torch.as_tensor(w["vel0"]), count=3)
    env.set("p.yaw", torch.as_tensor(w["yaw0"]))
    env.set("p.pitch", torch.as_tensor(w["pitch0"]))
    duck = torch.as_tensor(w["duck0"])
    env.set("p.duck_amount", duck)
    flags = FL_ONGROUND * torch.as_tensor(w["g0"]).int() + FL_DUCKING * (duck > 0.5).int() + FLI_JUMP_HELD * torch.as_tensor(w["j0"]).int()
    env.set("p.flags", flags, kind="u16")
    env.set("p.desires_duck", torch.as_tensor(w["d0"]).int(), kind="u8")
    env.set("p.ducked", (duck >= 0.75).int(), kind="u8")
    env.set("p.ducking", ((duck > 0) & (duck < 1)).int(), kind="u8")
    env.set("p.weapon_id", torch.as_tensor(w["wpn"]).int(), kind="u8")
    for name in ("p.stamina", "p.maxspeed_override", "p.last_land_vz", "p.aim_punch_pitch", "p.aim_punch_yaw",
                 "p.aim_punch_vel_pitch", "p.aim_punch_vel_yaw", "p.inaccuracy", "p.eye_z_offset", "p.reload_timer", "p.fire_cooldown"):
        env.set(name, zf)
    env.set("p.vel_modifier", zf + 1.0)
    env.set("p.flinch_stack", zf + 1.0)
    env.set("p.surface_friction", zf + 1.0)
    env.set("p.duck_speed", zf + 8.0)
    env.set("p.last_land_tick", zf - 10000, kind="i32")
    env.set("p.sim_tick", zf, kind="i32")
    env.set("p.alive", zf + 1, kind="u8")
    env.set("e.tick", zf, kind="i32")
    env.set("e.done", zf, kind="u8")
    btn = torch.as_tensor(w["btn"], device=dev).float()  # [W, T, 12]
    tgt_yaw = torch.as_tensor(w["yaw"], device=dev, dtype=torch.float64)  # [W, T]
    fwd = btn[:, :, B["forward"]] - btn[:, :, B["back"]]
    right = btn[:, :, B["right"]] - btn[:, :, B["left"]]
    bits = btn[:, :, B["jump"]] * BTN_JUMP + btn[:, :, B["duck"]] * BTN_DUCK + btn[:, :, B["walk"]] * BTN_WALK
    pos = np.zeros((n, HORIZON, 3), dtype=np.float32)
    vel = np.zeros((n, HORIZON, 3), dtype=np.float32)
    act = torch.zeros((n, 6), device=dev)
    for t in range(HORIZON * TPS):
        cur = env.get("p.yaw")[:, 0].double()
        act[:, 0], act[:, 1] = fwd[:, t], right[:, t]
        act[:, 2] = (((cur - tgt_yaw[:, t]) + 180.0) % 360.0 - 180.0).float()  # yaw' = yaw - delta
        act[:, 3] = 0.0
        act[:, 4] = bits[:, t]
        env.step(act, ticks=1)
        if t % TPS == TPS - 1:
            k = t // TPS
            pos[:, k] = env.get("p.pos", count=3).cpu().numpy()
            vel[:, k] = env.get("p.vel", count=3).cpu().numpy()
    done = env.get("e.done", kind="u8")[:, 0]
    alive = env.get("p.alive", kind="u8")[:, 0]
    if int(done.sum()) or int((alive == 0).sum()):
        print(f"warning: {int(done.sum())} envs done, {int((alive == 0).sum())} dead during replay", flush=True)
    yaw_err = (((env.get("p.yaw")[:, 0].double() - tgt_yaw[:, -1]) + 180.0) % 360.0 - 180.0).abs().max().item()
    print(f"  max final yaw error vs recorded: {yaw_err:.5f} deg", flush=True)
    return pos, vel


def errors(sim: np.ndarray, sim_vel: np.ndarray, w: dict) -> dict:
    """validate_live.live_movement_errors, plus horizontal-only position and speed errors."""
    true, tv, labels = w["true"], w["true_vel"], w["label"]
    moved = np.linalg.norm(true[:, -1] - true[:, 0], axis=1)
    out: dict = {"windows": len(labels), "windows_that_moved_over_50u": int((moved > 50).sum()), "horizons": {}}
    for h in HORIZON_STEPS:
        err = np.linalg.norm(sim[:, h - 1] - true[:, h - 1], axis=1)
        herr = np.linalg.norm(sim[:, h - 1, :2] - true[:, h - 1, :2], axis=1)
        serr = np.abs(np.linalg.norm(sim_vel[:, h - 1, :2], axis=1) - np.linalg.norm(tv[:, h - 1, :2], axis=1))
        out["horizons"][h] = {
            "pos_err_median": float(np.median(err)), "pos_err_p90": float(np.percentile(err, 90)), "pos_err_max": float(err.max()),
            "hpos_err_median": float(np.median(herr)), "hpos_err_p90": float(np.percentile(herr, 90)),
            "speed_err_median": float(np.median(serr)), "speed_err_p90": float(np.percentile(serr, 90)),
        }
    kinds = sorted({lab.split("_weapon")[0] for lab in labels})
    e16 = np.linalg.norm(sim[:, -1] - true[:, -1], axis=1)
    out["by_pattern_16s"] = {}
    for k in kinds:
        m = np.array([lab.startswith(k) for lab in labels])
        live_vmax = np.linalg.norm(tv[m, :, :2], axis=2).max(axis=1)
        sim_vmax = np.linalg.norm(sim_vel[m, :, :2], axis=2).max(axis=1)
        out["by_pattern_16s"][k] = {"n": int(m.sum()), "median": float(np.median(e16[m])), "p90": float(np.percentile(e16[m], 90)),
                                    "live_max_hspeed_median": float(np.median(live_vmax)), "cs2c_max_hspeed_median": float(np.median(sim_vmax))}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lib", required=True)
    ap.add_argument("--map", required=True)
    ap.add_argument("--offsets", required=True)
    ap.add_argument("--data", required=True, help="dir holding dry2/ and trace/ live episodes")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    data = Path(args.data)
    train = [load_episode(p) for p in sorted(data.glob("dry2/*m4a1*.json.gz"))]
    held = [load_episode(p) for p in sorted([*data.glob("dry2/*ak47*.json.gz"), *data.glob("trace/move_000[0-3]*.json.gz")])]
    print(f"episodes: train {len(train)}, held-out {len(held)}", flush=True)
    if len(train) != 7 or len(held) != 7:
        raise SystemExit("expected the fast-sim report's 7 + 7 files")

    combos = [(dk, dm) for dk in range(TPS) for dm in range(TPS)]
    sets = [(name, dk, dm, build_windows(eps, dk, dm)) for name, eps in (("train", train), ("heldout", held)) for dk, dm in combos]
    total = sum(len(w["label"]) for *_, w in sets)
    print(f"windows: train {len(sets[0][3]['label'])}, held-out {len(sets[len(combos)][3]['label'])}; {total} envs", flush=True)
    cat = {k: (sum((w[k] for *_, w in sets), []) if k == "label" else np.concatenate([w[k] for *_, w in sets])) for k in sets[0][3]}
    env = RawCS2C(args.lib, args.map, args.offsets, n=total, mode=3, seed=1)
    pos, vel = replay_cs2c(env, cat)
    env.close()
    if not np.isfinite(pos).all():
        raise SystemExit("cs2.c positions are not finite")

    res: dict = {}
    i = 0
    for name, dk, dm, w in sets:
        m = len(w["label"])
        res[(name, dk, dm)] = errors(pos[i : i + m], vel[i : i + m], w)
        i += m
    grid = {f"key{dk}_mouse{dm}": float(np.linalg.norm(pos_s[:, 3] - w["true"][:, 3], axis=1).mean())
            for (name, dk, dm, w), pos_s in zip(sets, np.split(pos, np.cumsum([len(w["label"]) for *_, w in sets])[:-1]), strict=True)
            if name == "train"}
    best = min(grid, key=grid.get)
    bk, bm = int(best[3]), int(best[-1])
    report = {
        "train_files": len(train), "heldout_files": len(held),
        "fit": {"key_delay_ticks": bk, "mouse_delay_ticks": bm, "loss": grid[best], "grid_mean_pos_err_4s": grid},
        "unfitted_heldout_movement": res[("heldout", 0, 0)],
        "train_movement": res[("train", bk, bm)],
        "heldout_movement": res[("heldout", bk, bm)],
        "heldout_movement_at_rust_delays_k2_m0": res[("heldout", 2, 0)],
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1))
    print(f"fitted delays (train): keys {bk} ticks, mouse {bm} ticks (grid {json.dumps({k: round(v, 2) for k, v in grid.items()})})")
    for name in ("unfitted_heldout_movement", "train_movement", "heldout_movement", "heldout_movement_at_rust_delays_k2_m0"):
        r = report[name]
        cells = "  ".join(f"{h:>2} st: {v['pos_err_median']:.2f}/{v['pos_err_p90']:.2f}/{v['pos_err_max']:.2f}" for h, v in r["horizons"].items())
        print(f"  {name:<40} n={r['windows']:<4} {cells}")
        for k, v in r["by_pattern_16s"].items():
            print(f"      {k:<16} n={v['n']:<3} 16st med {v['median']:.2f} p90 {v['p90']:.2f}  max hspeed live {v['live_max_hspeed_median']:.1f} cs2c {v['cs2c_max_hspeed_median']:.1f}")


if __name__ == "__main__":
    main()
