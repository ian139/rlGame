#!/usr/bin/env python3
"""cs2.c recoil fidelity: full-auto sprays from rest in cs2.c against the live recoil check.

Live reference: `runs/session_dec11/recoil2.json` (`scripts/recoil_check.py`): ego standing at (1420, 1280)
on de_dust2, yaw 75, pitch 20 (looking at the floor), one magazine per spray; per shot the bullet impact
direction from the eye relative to the eye angles before the first shot (pitch positive down). Modes used:
- `none` (hold fire, no mouse): AK-47 2 sprays, M4A4 3 sprays of 30 shots; the main comparison;
- `teacher` (bursts with pull-down): bullet offset relative to the eye at each shot, which depends on how
  the aim punch decays between bursts. Secondary: the eye angles move during these runs.
`ramp` runs are not used: the eye reaches the 89 deg pitch clamp, so impact angles there are degenerate.

cs2.c side: mode 3 (free roam), the controlled player placed at the same spot, pose and weapon, settled,
then fire held (per 64 Hz tick, through `cs2_wm_step_continuous_into`) for 30 shots, then released for 3 s.
Per shot: the bullet direction from the tracer (eye -> first hit, includes spread), and the spread-free
direction eye + aim_punch x 1.75 (the punch read after the firing tick equals the punch the bullet used:
the shot's own kick only changes punch velocity). Many envs with different RNG streams give the mean
pattern. The camera kick (aim_punch x 2.0 x 0.45) is reported but the live log cannot check it: its eye
angles exclude the punch.

Reference model: the extracted Valve recoil model (`data/cs2_extract/recoil_patterns.json`, 128 Hz punch
integration, as in `scripts/fit_recoil_scale.py`) at bullet scale 1.75, to separate cs2.c's own punch
integration from the table and the scale.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cs2c_raw import BTN_ATTACK, FL_ONGROUND, WPN_AK47, WPN_M4A4, RawCS2C  # noqa: E402

EGO_POS = (1420.0, 1280.0, -4.0)
EGO_YAW, EGO_PITCH = 75.0, 20.0
BULLET_SCALE = 1.75
VIEW_SCALE = 2.0 * 0.45
WEAPONS = {"ak47": (WPN_AK47, "weapon_ak47"), "m4a4": (WPN_M4A4, "weapon_m4a1")}
SETTLE_TICKS = 48
POST_TICKS = 192
SHOTS = 30


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def valve_punch(weapon: dict, shot_times: np.ndarray, t_end: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extracted Valve aim punch (pitch, yaw) at 128 Hz (fit_recoil_scale.punch_at_shots extended past the
    burst). Returns (punch at each shot before its kick [S,2], times [T], punch [T,2])."""
    kicks = weapon["table_mode0"]
    dt = 1.0 / 128.0
    a, v = np.zeros(2), np.zeros(2)
    at_shot, ts, trace = [], [], []
    t, k = 0.0, 0
    while t <= t_end:
        while k < len(shot_times) and t >= shot_times[k] - 1e-9:
            at_shot.append(a.copy())
            ang, mag = kicks[k]
            v = v - np.array([math.cos(math.radians(ang)) * mag, math.sin(math.radians(ang)) * mag])
            k += 1
        v_prev = v.copy()
        v = v * math.exp(-4.5 * dt)
        if np.linalg.norm(v) < 1.0 / 32.0:
            v[:] = 0.0
        a = a * math.exp(-8.0 / 128.0)
        na = float(np.linalg.norm(a))
        a = a * (1.0 - (18.0 / 128.0) / na) if na > 18.0 / 128.0 else np.zeros(2)
        a = a + (v_prev + v) / 256.0
        t += dt
        ts.append(t)
        trace.append(a.copy())
    return np.array(at_shot), np.array(ts), np.array(trace)


def live_shots(rec: dict, weapon: str, mode: str) -> list[list[dict]]:
    return [r["shots"] for r in rec["runs"] if r["weapon"] == weapon and r["mode"] == mode and len(r["shots"]) >= 20]


def fire_mask_from_live(shots: list[dict], ticks: int, gap: int = 8) -> np.ndarray:
    """Hold fire from each live burst's first shot tick through its last shot tick."""
    rel = np.array([s["tick"] for s in shots]) - shots[0]["tick"]
    mask = np.zeros(ticks, dtype=bool)
    start = rel[0]
    for i in range(1, len(rel) + 1):
        if i == len(rel) or rel[i] - rel[i - 1] > gap:
            mask[start : rel[i - 1] + 1] = True
            if i < len(rel):
                start = rel[i]
    return mask


def run_cs2c(args, groups: list[dict]) -> list[dict]:
    """groups: {weapon_id, mask [T] bool, reps}. Returns per group per-tick traces [reps, T, ...]."""
    reps = [g["reps"] for g in groups]
    n = sum(reps)
    T = max(len(g["mask"]) for g in groups)
    env = RawCS2C(args.lib, args.map, args.offsets, n=n, mode=3, seed=7)
    wid = torch.cat([torch.full((r,), g["weapon_id"]) for g, r in zip(groups, reps, strict=True)])
    zf = torch.zeros(n)
    env.set("p.pos", torch.tensor(EGO_POS).repeat(n, 1), count=3)
    env.set("p.vel", torch.zeros(n, 3), count=3)
    env.set("p.yaw", zf + EGO_YAW)
    env.set("p.pitch", zf + EGO_PITCH)
    env.set("p.flags", zf, kind="u16")
    env.set("p.weapon_id", wid, kind="u8")
    env.set("p.clip", zf + SHOTS, kind="i16")
    env.set("p.reserve", zf, kind="i16")  # no reserve: an empty magazine cannot start a reload
    for name in ("p.duck_amount", "p.stamina", "p.aim_punch_pitch", "p.aim_punch_yaw", "p.aim_punch_vel_pitch", "p.aim_punch_vel_yaw",
                 "p.inaccuracy", "p.fire_cooldown", "p.reload_timer", "p.maxspeed_override", "p.eye_z_offset"):
        env.set(name, zf)
    env.set("p.shots_fired", zf, kind="u8")
    env.set("p.scoped", zf, kind="u8")
    env.set("p.burst_mode", zf, kind="u8")
    env.set("p.vel_modifier", zf + 1)
    env.set("p.surface_friction", zf + 1)
    env.set("p.alive", zf + 1, kind="u8")
    env.set("p.hp", zf + 100, kind="i16")
    env.set("e.tick", zf, kind="i32")
    env.set("e.done", zf, kind="u8")
    act = torch.zeros((n, 6), device="cuda")
    for _ in range(SETTLE_TICKS):
        env.step(act)
    settle = {"pos": env.get("p.pos", count=3).cpu().numpy(), "flags": env.get("p.flags", kind="u16")[:, 0].cpu().numpy(),
              "pitch": env.get("p.pitch")[:, 0].cpu().numpy(), "yaw": env.get("p.yaw")[:, 0].cpu().numpy()}
    masks = np.zeros((n, T), dtype=bool)
    i = 0
    for g, r in zip(groups, reps, strict=True):
        masks[i : i + r, : len(g["mask"])] = g["mask"]
        i += r
    masks_t = torch.as_tensor(masks, device="cuda")
    keys = ("punch", "punch_vel", "clip", "tr_s", "tr_e", "ttl", "yaw", "pitch", "ridx_lo", "shots_fired")
    rec = {k: [] for k in keys}
    for t in range(T):
        act[:, 4] = masks_t[:, t].float() * BTN_ATTACK
        env.step(act)
        rec["punch"].append(env.get("p.aim_punch_pitch", count=2).cpu().numpy())
        rec["punch_vel"].append(env.get("p.aim_punch_vel_pitch", count=2).cpu().numpy())
        rec["clip"].append(env.get("p.clip", kind="i16")[:, 0].cpu().numpy())
        rec["tr_s"].append(env.get("e.tracer_start", count=3).cpu().numpy())
        rec["tr_e"].append(env.get("e.tracer_end", count=3).cpu().numpy())
        rec["ttl"].append(env.get("e.tracer_ttl", kind="u8")[:, 0].cpu().numpy())
        rec["yaw"].append(env.get("p.yaw")[:, 0].cpu().numpy())
        rec["pitch"].append(env.get("p.pitch")[:, 0].cpu().numpy())
        rec["shots_fired"].append(env.get("p.shots_fired", kind="u8")[:, 0].cpu().numpy())
        rec["ridx_lo"].append((env.get("p.flags", kind="u16")[:, 0].int() & 0xFC00).cpu().numpy() >> 10)
    env.close()
    arr = {k: np.stack(v, axis=1) for k, v in rec.items()}  # [n, T, ...]
    out = []
    i = 0
    for g, r in zip(groups, reps, strict=True):
        d = {k: v[i : i + r] for k, v in arr.items()}
        d["settle"] = {k: v[i : i + r] for k, v in settle.items()}
        out.append(d)
        i += r
    return out


def cs2c_shots(d: dict) -> dict:
    """Per env per shot: tracer offsets and spread-free offsets relative to the pre-spray eye angles."""
    clip = d["clip"]
    prev = np.concatenate([np.full((clip.shape[0], 1), SHOTS), clip[:, :-1]], axis=1)
    fired = prev - clip  # shots in this tick
    if (fired > 1).any() or (fired < 0).any():
        raise ValueError("unexpected clip change (reload or multi-shot tick)")
    p0, y0 = d["settle"]["pitch"][:, None], d["settle"]["yaw"][:, None]
    tr, free, cam, ticks = [], [], [], []
    for e in range(clip.shape[0]):
        ts = np.flatnonzero(fired[e])
        ticks.append(ts)
        s, en = d["tr_s"][e, ts], d["tr_e"][e, ts]
        v = en - s
        tp = -np.degrees(np.arctan2(v[:, 2], np.hypot(v[:, 0], v[:, 1])))
        ty = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
        tr.append(np.stack([tp - p0[e], wrap180(ty - y0[e])], axis=1))
        pp, py = d["punch"][e, ts, 0], d["punch"][e, ts, 1]
        bp = d["pitch"][e, ts] + BULLET_SCALE * pp
        by = d["yaw"][e, ts] + BULLET_SCALE * py
        free.append(np.stack([bp - p0[e], wrap180(by - y0[e])], axis=1))
        cam.append(np.stack([d["pitch"][e, ts] + VIEW_SCALE * pp - p0[e], wrap180(d["yaw"][e, ts] + VIEW_SCALE * py - y0[e])], axis=1))
    k = min(len(t) for t in ticks)
    return {"tracer": np.stack([x[:k] for x in tr]), "free": np.stack([x[:k] for x in free]), "camera": np.stack([x[:k] for x in cam]),
            "ticks": np.stack([t[:k] for t in ticks]), "n_shots_min": k, "n_shots_max": max(len(t) for t in ticks)}


def pattern_err(a: np.ndarray, b: np.ndarray, rel_first: bool) -> dict:
    """a, b [S,2] (pitch, yaw) offsets; per-shot angular distance and its mean/RMS over the first 10/20/30."""
    if rel_first:
        a, b = a - a[:1], b - b[:1]
    e = np.hypot(a[:, 0] - b[:, 0], a[:, 1] - b[:, 1])
    out = {"per_shot": np.round(e, 3).tolist()}
    for n in (10, 20, 30):
        if len(e) >= n:
            out[f"mean_1_{n}"] = float(e[:n].mean())
            out[f"rms_1_{n}"] = float(np.sqrt((e[:n] ** 2).mean()))
            out[f"max_1_{n}"] = float(e[:n].max())
    return out


def decay_stats(t: np.ndarray, mag: np.ndarray) -> dict:
    """Seconds after the last shot until the bullet-scale punch magnitude drops under 1, 0.5, 0.1 deg and 0."""
    out = {"at_release_deg": float(mag[0])}
    for thr in (1.0, 0.5, 0.1):
        idx = np.flatnonzero(mag < thr)
        out[f"t_below_{thr}_s"] = float(t[idx[0]]) if idx.size else None
    idx = np.flatnonzero(mag == 0)
    out["t_zero_s"] = float(t[idx[0]]) if idx.size else None
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lib", required=True)
    ap.add_argument("--map", required=True)
    ap.add_argument("--offsets", required=True)
    ap.add_argument("--recoil", required=True, help="recoil2.json")
    ap.add_argument("--patterns", required=True, help="recoil_patterns.json")
    ap.add_argument("--reps", type=int, default=128)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rec = json.loads(Path(args.recoil).read_text())
    table = json.loads(Path(args.patterns).read_text())["weapons"]
    spray_ticks = 200 + POST_TICKS
    groups = []
    for name, (wid, _) in WEAPONS.items():
        m = np.zeros(spray_ticks, dtype=bool)
        m[:200] = True  # 30 shots take 186-187 ticks (AK) / 167 (M4A4); the empty magazine stops firing
        groups.append({"name": f"{name}/none", "weapon": name, "weapon_id": wid, "mask": m, "reps": args.reps})
        for j, shots in enumerate(live_shots(rec, name, "teacher")):
            mt = fire_mask_from_live(shots, spray_ticks)
            groups.append({"name": f"{name}/teacher/{j}", "weapon": name, "weapon_id": wid, "mask": mt, "reps": args.reps // 4, "live": shots})
    res = run_cs2c(args, groups)
    report: dict = {"reps_per_spray_group": args.reps, "bullet_scale": BULLET_SCALE, "view_scale": VIEW_SCALE, "weapons": {}}
    for g, d in zip(groups, res, strict=True):
        st = d["settle"]
        print(f"{g['name']}: settled z {np.median(st['pos'][:, 2]):.2f} (range {np.ptp(st['pos'][:, 2]):.3f}), "
              f"on ground {np.mean(st['flags'] & FL_ONGROUND > 0):.2f}", flush=True)
        sh = cs2c_shots(d)
        w = g["weapon"]
        if g["name"].endswith("/none"):
            live = live_shots(rec, w, "none")
            S = min(SHOTS, sh["n_shots_min"], *(len(s) for s in live))
            lv = np.array([[(s["impact_dp"], s["impact_dy"]) for s in sp[:S]] for sp in live])  # [R,S,2]
            leye = np.array([[(s["eye_dp"], s["eye_dy"]) for s in sp[:S]] for sp in live])
            lmean = lv.mean(0)
            tr_mean, free_mean = sh["tracer"][:, :S].mean(0), sh["free"][:, :S].mean(0)
            ct = sh["ticks"][0, :S] - sh["ticks"][0, 0]
            shot_t = np.arange(S) * table[WEAPONS[w][1]]["cycle_time"]
            vp_shot, vts, vtrace = valve_punch(table[WEAPONS[w][1]], shot_t, shot_t[-1] + POST_TICKS / 64.0)
            valve = BULLET_SCALE * vp_shot
            # Live repeatability: each live spray against the mean of the others.
            loo = [pattern_err(lv[r], np.delete(lv, r, 0).mean(0), False) for r in range(len(lv))]
            loo_rel = [pattern_err(lv[r], np.delete(lv, r, 0).mean(0), True) for r in range(len(lv))]
            # Decay after the burst: cs2.c punch magnitude (bullet scale) per tick after the last shot.
            last = int(sh["ticks"][:, S - 1].max())
            mag = BULLET_SCALE * np.hypot(d["punch"][:, last:, 0], d["punch"][:, last:, 1]).mean(0)
            t_c = np.arange(mag.size) / 64.0
            i_last = np.searchsorted(vts, shot_t[-1])
            vmag = BULLET_SCALE * np.hypot(vtrace[i_last:, 0], vtrace[i_last:, 1])
            t_v = vts[i_last:] - vts[i_last]
            ridx = (d["shots_fired"][:, last:].astype(float) * 64 + d["ridx_lo"][:, last:]) / 512.0
            entry = {
                "live_sprays": len(live), "shots_compared": S, "cs2c_envs": int(sh["tracer"].shape[0]),
                "cs2c_shots_per_env": [sh["n_shots_min"], sh["n_shots_max"]],
                "live_eye_moved_max_deg": float(np.abs(leye).max()),
                "cs2c_shot_ticks_first10": ct[:10].tolist(),
                "live_shot_ticks_first10": [int(x["tick"] - live[0][0]["tick"]) for x in live[0][:10]],
                "live_mean_offsets": np.round(lmean, 3).tolist(),
                "cs2c_tracer_mean_offsets": np.round(tr_mean, 3).tolist(),
                "cs2c_spreadfree_offsets": np.round(free_mean, 3).tolist(),
                "valve_model_x1.75_offsets": np.round(valve, 3).tolist(),
                "err_cs2c_tracer_vs_live": pattern_err(tr_mean, lmean, False),
                "err_cs2c_tracer_vs_live_rel_first": pattern_err(tr_mean, lmean, True),
                "err_cs2c_spreadfree_vs_live": pattern_err(free_mean, lmean, False),
                "err_cs2c_spreadfree_vs_live_rel_first": pattern_err(free_mean, lmean, True),
                "err_valve_model_vs_live_rel_first": pattern_err(valve, lmean, True),
                "err_cs2c_spreadfree_vs_valve_model": pattern_err(free_mean, valve, False),
                "err_cs2c_tracer_mean_vs_spreadfree": pattern_err(tr_mean, free_mean, False),
                "cs2c_tracer_spread_rms_deg_per_shot": np.round(np.sqrt(((sh["tracer"][:, :S] - tr_mean) ** 2).sum(-1).mean(0)), 3).tolist(),
                "live_leave_one_out": {"mean_1_30": float(np.mean([x["mean_1_30"] for x in loo])) if S >= 30 else None,
                                       "mean_1_10": float(np.mean([x["mean_1_10"] for x in loo])),
                                       "mean_1_30_rel_first": float(np.mean([x["mean_1_30"] for x in loo_rel])) if S >= 30 else None},
                "camera_kick_max_pitch_up_deg": float(-sh["camera"][:, :S, 0].mean(0).min()),
                "bullet_offset_max_pitch_up_deg": float(-free_mean[:, 0].min()),
                "decay_cs2c": decay_stats(t_c, mag),
                "decay_valve_model": decay_stats(t_v, vmag),
                "cs2c_recoil_index_after_release": {f"{s}s": float(ridx[:, min(int(s * 64), ridx.shape[1] - 1)].mean()) for s in (0.0, 0.25, 0.5, 1.0, 2.0)},
            }
            # Scale that best maps cs2.c's spread-free punch onto live (relative to the first shot).
            pun = (free_mean - free_mean[:1]) / BULLET_SCALE
            y = lmean - lmean[:1]
            entry["live_fit_scale_on_cs2c_punch"] = float((pun * y).sum() / (pun * pun).sum())
            report["weapons"].setdefault(w, {})["none"] = entry
            e1, e2 = entry["err_cs2c_tracer_vs_live_rel_first"], entry["err_cs2c_tracer_vs_live"]
            print(f"  {w} none: live {len(live)} sprays x {S}; cs2c {entry['cs2c_envs']} envs; tracer vs live (rel first) mean 1-10/20/30 "
                  f"{e1['mean_1_10']:.2f}/{e1['mean_1_20']:.2f}/{e1.get('mean_1_30', float('nan')):.2f} deg; absolute {e2['mean_1_10']:.2f}/"
                  f"{e2['mean_1_20']:.2f}/{e2.get('mean_1_30', float('nan')):.2f}; live leave-one-out {entry['live_leave_one_out']}", flush=True)
            print(f"  valve model vs live (rel first) {entry['err_valve_model_vs_live_rel_first'].get('mean_1_30')}, cs2c vs valve model "
                  f"{entry['err_cs2c_spreadfree_vs_valve_model'].get('mean_1_30')}; fit scale on cs2c punch {entry['live_fit_scale_on_cs2c_punch']:.3f}", flush=True)
            print(f"  decay cs2c {entry['decay_cs2c']} valve {entry['decay_valve_model']}", flush=True)
        else:
            shots = g["live"]
            S = min(len(shots), sh["n_shots_min"])
            lrel = np.array([(s["impact_dp"] - s["eye_dp"], s["impact_dy"] - s["eye_dy"]) for s in shots[:S]])
            # cs2.c bullet offset relative to its own eye at each shot (no mouse input here: eye fixed).
            free_mean = sh["free"][:, :S].mean(0)
            tr_mean = sh["tracer"][:, :S].mean(0)
            lt = np.array([s["tick"] for s in shots[:S]]) - shots[0]["tick"]
            entry = {
                "shots": S, "cs2c_envs": int(sh["free"].shape[0]),
                "live_shot_ticks": lt.tolist(), "cs2c_shot_ticks": (sh["ticks"][0, :S] - sh["ticks"][0, 0]).tolist(),
                "live_bullet_minus_eye": np.round(lrel, 3).tolist(),
                "cs2c_bullet_minus_eye_tracer": np.round(tr_mean, 3).tolist(),
                "err_tracer_vs_live_rel_first": pattern_err(tr_mean, lrel, True),
                "err_tracer_vs_live": pattern_err(tr_mean, lrel, False),
            }
            report["weapons"].setdefault(w, {}).setdefault("teacher", []).append(entry)
            print(f"  {g['name']}: {S} shots, tracer vs live (rel first) mean {entry['err_tracer_vs_live_rel_first'].get('mean_1_10'):.2f} (1-10) "
                  f"{entry['err_tracer_vs_live_rel_first'].get('mean_1_20', float('nan')):.2f} (1-20); ticks live {lt[:8].tolist()} cs2c "
                  f"{entry['cs2c_shot_ticks'][:8]}", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
