#!/usr/bin/env python3
"""Fit the aim-punch -> bullet scale from a live recoil check (`scripts/recoil_check.py` JSON).

Simulates the aim punch at every shot of a full-auto spray from the extracted recoil model
(`data/cs2_extract/recoil_patterns.json`: per-shot kicks into punch velocity, 4.5/s velocity decay,
128 Hz angle substeps), at scale 1.0, and regresses the measured bullet offsets (impact direction
minus eye angles, both relative to the spray's first shot) on it: bullet = eye + scale * punch.

Usage: fit_recoil_scale.py runs/session_dec11/recoil2.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

WEAPON_KEYS = {"ak47": "weapon_ak47", "m4a4": "weapon_m4a1"}


def punch_at_shots(weapon: dict, n: int) -> np.ndarray:
    """Aim punch (pitch, yaw) in degrees at each shot's fire time, before that shot's kick."""
    ct, kicks = weapon["cycle_time"], weapon["table_mode0"]
    dt = 1.0 / 128.0
    a, v = np.zeros(2), np.zeros(2)
    out: list[np.ndarray] = []
    t, k = 0.0, 0
    while k < n:
        if t >= k * ct - 1e-9:
            out.append(a.copy())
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
    return np.array(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("recoil_json")
    ap.add_argument("--patterns", default="data/cs2_extract/recoil_patterns.json")
    args = ap.parse_args()
    table = json.loads(Path(args.patterns).read_text())["weapons"]
    rec = json.loads(Path(args.recoil_json).read_text())
    for name, key in WEAPON_KEYS.items():
        runs = [r for r in rec["runs"] if r["weapon"] == name and r["mode"] == "none" and len(r["shots"]) >= 20]
        if not runs:
            print(f"{name}: no full no-compensation sprays")
            continue
        xs, ys = [], []
        for r in runs:
            s = r["shots"][:30]
            p = punch_at_shots(table[key], len(s))
            obs = np.array([(x["impact_dp"] - s[0]["impact_dp"], x["impact_dy"] - s[0]["impact_dy"]) for x in s])
            eye = np.array([(x["eye_dp"] - s[0]["eye_dp"], x["eye_dy"] - s[0]["eye_dy"]) for x in s])
            xs.append(p - p[0])
            ys.append(obs - eye)
        x, y = np.concatenate(xs), np.concatenate(ys)
        scale = float(np.sum(x * y) / np.sum(x * x))
        res = y - scale * x
        r2 = 1.0 - float(np.sum(res**2) / np.sum((y - y.mean(0)) ** 2))
        sp = float(np.sum(x[:, 0] * y[:, 0]) / np.sum(x[:, 0] ** 2))
        sy = float(np.sum(x[:, 1] * y[:, 1]) / np.sum(x[:, 1] ** 2))
        print(f"{name}: {len(runs)} sprays, {len(x)} shots: bullet scale {scale:.2f} (pitch {sp:.2f}, yaw {sy:.2f}), "
              f"R^2 {r2:.3f}, residual rms {math.sqrt(float((res**2).mean())):.2f} deg")


if __name__ == "__main__":
    main()
