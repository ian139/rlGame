"""High-fidelity 1080p 64 FPS H.264 MP4 video renderer for StrikeBench 2 replays.

Replays any saved StrikeBench JSON trajectory through `libcs2.dylib` (Apple Silicon Metal 4)
at 1920x1080 with smooth Catmull-Rom spatial/angle interpolation (16 Hz -> 64 FPS), continuous
smoothed ground velocity (eliminating idle/run pose flicker), real Valve viewmodel recoil
kick (`fire_cooldown` + `aim_punch_pitch`), smooth muzzle flash decay, and reload progress.
"""

from __future__ import annotations

import json
import math
import struct
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import av
import numpy as np

from cs2rl.strikebench.metal_renderer import (
    MAX_CS2_PLAYERS,
    PLAYER_STATE_BYTES,
    MetalPOVRenderer,
    MetalRendererConfig,
    _CS2_ANIM_STRIDE,
    _CS2_FL_DUCKING,
    _CS2_FL_ONGROUND,
    _OFF_ENV_BOMB_PLANTED,
    _OFF_ENV_BOMB_POS,
    _OFF_ENV_BOMB_SITE,
    _OFF_ENV_BOMB_TIMER,
    _OFF_ENV_CONTROLLED_IDX,
    _OFF_ENV_NUM_PLAYERS,
    _OFF_ENV_PLAYERS,
    _OFF_ENV_TICK,
    _OFF_P_ALIVE,
    _OFF_P_ANIM_PHASE,
    _OFF_P_ARMOR,
    _OFF_P_CLIP,
    _OFF_P_DUCK_AMOUNT,
    _OFF_P_FLAGS,
    _OFF_P_HP,
    _OFF_P_MUZZLE_TTL,
    _OFF_P_POS,
    _OFF_P_RELOAD_TIMER,
    _OFF_P_RESERVE,
    _OFF_P_SCOPED,
    _OFF_P_TEAM,
    _OFF_P_VEL,
    _OFF_P_WEAPON_ID,
    _OFF_P_YAW,
    get_metal_renderer,
    map_weapon_id,
)

# Additional contiguous CS2PlayerState float offsets verified against types.h
_OFF_P_AIM_PUNCH_PITCH = 32
_OFF_P_AIM_PUNCH_YAW = 36
_OFF_P_FIRE_COOLDOWN = 56


def _wrap_deg(d: float) -> float:
    return ((d + 180.0) % 360.0) - 180.0


def _catmull_rom(p0: float, p1: float, p2: float, p3: float, t: float) -> float:
    """Centripetal-like smooth cubic Catmull-Rom interpolation between p1 (t=0) and p2 (t=1)."""
    t2 = t * t
    t3 = t2 * t
    return 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
    )


def _catmull_rom_angle(a0: float, a1: float, a2: float, a3: float, t: float) -> float:
    """Unwrapped Catmull-Rom interpolation for yaw angles in degrees."""
    u1 = a1
    u0 = u1 + _wrap_deg(a0 - u1)
    u2 = u1 + _wrap_deg(a2 - u1)
    u3 = u2 + _wrap_deg(a3 - u2)
    return _catmull_rom(u0, u1, u2, u3, t)


def _pack_smooth_frame(
    tpl: bytearray,
    f0: dict[str, Any],
    f1: dict[str, Any],
    f2: dict[str, Any],
    f3: dict[str, Any],
    alpha: float,
    *,
    tick_override: int,
    smooth_vel: np.ndarray,
    anim_phases: np.ndarray,
    death_timers: np.ndarray,
    fire_cd: np.ndarray,
    muzzle_ttl: np.ndarray,
    recoil_pitch: np.ndarray,
    reload_rem: np.ndarray,
) -> None:
    """Pack a smoothly interpolated CS2EnvState into `tpl` with zero pose/viewmodel flicker."""
    tpl[:] = b"\x00" * len(tpl)
    p0s = f0.get("players") or []
    p1s = f1.get("players") or []
    p2s = f2.get("players") or p1s
    p3s = f3.get("players") or p2s
    n = min(len(p1s), MAX_CS2_PLAYERS)
    struct.pack_into("<iii", tpl, _OFF_ENV_NUM_PLAYERS, n, 0, int(tick_override))

    bomb = f1.get("bomb") or {}
    if bomb.get("planted"):
        tpl[_OFF_ENV_BOMB_PLANTED] = 1
        tpl[_OFF_ENV_BOMB_SITE] = 0 if bomb.get("site") == "A" else 1
        struct.pack_into("<f", tpl, _OFF_ENV_BOMB_TIMER, float(bomb.get("time_remaining_sec") or 0.0))
        if bomb.get("x") is not None:
            struct.pack_into(
                "<fff", tpl, _OFF_ENV_BOMB_POS, float(bomb["x"]), float(bomb["y"]), float(bomb["z"])
            )

    for slot in range(n):
        q1 = p1s[slot]
        q0 = p0s[slot] if slot < len(p0s) else q1
        q2 = p2s[slot] if slot < len(p2s) else q1
        q3 = p3s[slot] if slot < len(p3s) else q2
        base = _OFF_ENV_PLAYERS + slot * PLAYER_STATE_BYTES

        team_str = str(q1.get("team", "T"))
        team_code = 1 if team_str == "CT" else 0
        alive = 1 if q1.get("alive", False) else 0

        if alive and q2.get("alive", False):
            # Smooth Catmull-Rom position & angle interpolation across 16 Hz -> 64 FPS
            px = _catmull_rom(float(q0["x"]), float(q1["x"]), float(q2["x"]), float(q3["x"]), alpha)
            py = _catmull_rom(float(q0["y"]), float(q1["y"]), float(q2["y"]), float(q3["y"]), alpha)
            pz = _catmull_rom(float(q0["z"]), float(q1["z"]), float(q2["z"]), float(q3["z"]), alpha)
            yaw = _catmull_rom_angle(float(q0["yaw"]), float(q1["yaw"]), float(q2["yaw"]), float(q3["yaw"]), alpha)
            pitch = _catmull_rom(float(q0["pitch"]), float(q1["pitch"]), float(q2["pitch"]), float(q3["pitch"]), alpha)
            duck = float(q1.get("duck", 0.0)) + (float(q2.get("duck", 0.0)) - float(q1.get("duck", 0.0))) * alpha
            vx, vy, vz = float(smooth_vel[slot, 0]), float(smooth_vel[slot, 1]), float(smooth_vel[slot, 2])
        else:
            px, py, pz = float(q1["x"]), float(q1["y"]), float(q1["z"])
            yaw, pitch = float(q1["yaw"]), float(q1["pitch"])
            duck = float(q1.get("duck", 0.0))
            vx = vy = vz = 0.0

        hp = max(0, int(q1.get("hp", 0))) if alive else 0
        armor = max(0, int(q1.get("armor", 0))) if alive else 0
        wid = map_weapon_id(int(q1.get("weapon_id", 0)), team_str)
        clip = max(0, int(q1.get("ammo_clip", 0))) if alive else 0
        reserve = max(0, int(q1.get("ammo_reserve", 0))) if alive else 0
        scoped = 1 if q1.get("scoped", False) else 0

        flags = _CS2_FL_ONGROUND | (_CS2_FL_DUCKING if duck > 0.5 else 0)
        struct.pack_into("<fff", tpl, base + _OFF_P_POS, px, py, pz)
        struct.pack_into("<fff", tpl, base + _OFF_P_VEL, vx, vy, vz)
        struct.pack_into("<ff", tpl, base + _OFF_P_YAW, yaw, pitch)
        struct.pack_into("<ff", tpl, base + _OFF_P_AIM_PUNCH_PITCH, float(recoil_pitch[slot]), 0.0)
        struct.pack_into("<f", tpl, base + _OFF_P_DUCK_AMOUNT, max(0.0, min(1.0, duck)))
        struct.pack_into("<f", tpl, base + _OFF_P_FIRE_COOLDOWN, float(fire_cd[slot]))
        struct.pack_into("<f", tpl, base + _OFF_P_RELOAD_TIMER, float(reload_rem[slot]))
        struct.pack_into("<hh", tpl, base + _OFF_P_HP, hp, armor)
        tpl[base + _OFF_P_TEAM] = team_code
        tpl[base + _OFF_P_ALIVE] = alive
        tpl[base + _OFF_P_WEAPON_ID] = wid
        struct.pack_into("<hh", tpl, base + _OFF_P_CLIP, clip, reserve)
        tpl[base + _OFF_P_SCOPED] = scoped
        struct.pack_into("<H", tpl, base + _OFF_P_FLAGS, flags)
        tpl[base + _OFF_P_MUZZLE_TTL] = int(max(0, min(3, round(float(muzzle_ttl[slot]))))) if alive else 0
        struct.pack_into(
            "<fff",
            tpl,
            base + _OFF_P_ANIM_PHASE,
            float(anim_phases[slot]),
            float(death_timers[slot]),
            0.0,
        )


def render_replay_videos(
    replay_json_path: str | Path,
    *,
    slots: Sequence[int] | None = None,
    width: int = 1920,
    height: int = 1080,
    interp_factor: int = 4,
    crf: int = 21,
    renderer: MetalPOVRenderer | None = None,
) -> dict[int, Path]:
    """Render smooth 1080p 64 FPS H.264 MP4 POV videos for a saved StrikeBench replay JSON."""
    rp = Path(replay_json_path)
    payload = json.loads(rp.read_text())
    frames: list[dict[str, Any]] = payload.get("replay", {}).get("frames") or []
    roster: list[dict[str, Any]] = payload.get("replay", {}).get("roster") or []
    if not frames or not roster:
        return {}

    n_players = len(roster)
    target_slots = list(slots) if slots is not None else [int(r["player_id"]) for r in roster]
    target_slots = [s for s in target_slots if 0 <= s < n_players]
    if not target_slots:
        return {}

    interp = max(1, int(interp_factor))
    base_hz = int(payload.get("replay", {}).get("hz", 16))
    out_fps = base_hz * interp

    rend = renderer or get_metal_renderer(
        MetalRendererConfig(
            width=int(width),
            height=int(height),
            max_views=max(2, min(len(target_slots), 6)),
            shadows=True,
        )
    )
    max_batch = rend.cfg.max_views

    vid_dir = rp.parent / f"{rp.stem}_video"
    vid_dir.mkdir(parents=True, exist_ok=True)

    containers: dict[int, Any] = {}
    streams: dict[int, Any] = {}
    out_paths: dict[int, Path] = {}
    for slot in target_slots:
        out_p = vid_dir / f"p{slot}.mp4"
        out_paths[slot] = out_p
        container = av.open(str(out_p), mode="w", options={"movflags": "faststart"})
        stream = container.add_stream("libx264", rate=out_fps)
        stream.width = int(width)
        stream.height = int(height)
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": str(int(crf)), "preset": "veryfast"}
        containers[slot] = container
        streams[slot] = stream

    # Continuous per-slot animation state (zero frame-to-frame flicker)
    smooth_vel = np.zeros((n_players, 3), dtype=np.float32)
    anim_phases = np.zeros(n_players, dtype=np.float32)
    death_timers = np.zeros(n_players, dtype=np.float32)
    fire_cd = np.zeros(n_players, dtype=np.float32)
    muzzle_ttl = np.zeros(n_players, dtype=np.float32)
    recoil_pitch = np.zeros(n_players, dtype=np.float32)
    reload_rem = np.zeros(n_players, dtype=np.float32)
    prev_clip = np.full(n_players, -1, dtype=np.int32)
    was_alive = np.ones(n_players, dtype=bool)
    was_reloading = np.zeros(n_players, dtype=bool)

    sb_stride = rend.state_bytes
    tpl = bytearray(sb_stride)
    dt = 1.0 / float(out_fps)
    vel_alpha = 1.0 - math.exp(-dt / 0.08)  # 80ms smooth velocity filter

    try:
        total_steps = len(frames)
        for i in range(total_steps):
            f0 = frames[max(0, i - 1)]
            f1 = frames[i]
            f2 = frames[min(i + 1, total_steps - 1)]
            f3 = frames[min(i + 2, total_steps - 1)]
            p1s = f1.get("players") or []
            p2s = f2.get("players") or p1s

            # Detect actual shots on this 16 Hz step (clip drop or shot flag)
            shot_fired_step = np.zeros(n_players, dtype=bool)
            for s in range(min(len(p1s), n_players)):
                clip_now = int(p1s[s].get("ammo_clip", 0))
                if p1s[s].get("alive", False):
                    if (prev_clip[s] >= 0 and clip_now < prev_clip[s]) or (
                        bool(p1s[s].get("shot", False)) and fire_cd[s] <= 0.01
                    ):
                        shot_fired_step[s] = True
                prev_clip[s] = clip_now

            sub_count = interp if i < total_steps - 1 else 1
            for sub in range(sub_count):
                alpha = sub / float(interp)
                for s in range(min(len(p1s), n_players)):
                    alive = bool(p1s[s].get("alive", False))
                    if alive:
                        # Continuous smooth velocity across ALL subframes (never zeroed at alpha=0)
                        if p2s[s].get("alive", False) and i < total_steps - 1:
                            tvx = (float(p2s[s]["x"]) - float(p1s[s]["x"])) * float(base_hz)
                            tvy = (float(p2s[s]["y"]) - float(p1s[s]["y"])) * float(base_hz)
                            tvz = (float(p2s[s]["z"]) - float(p1s[s]["z"])) * float(base_hz)
                        else:
                            tvx = tvy = tvz = 0.0
                        smooth_vel[s, 0] += (tvx - smooth_vel[s, 0]) * vel_alpha
                        smooth_vel[s, 1] += (tvy - smooth_vel[s, 1]) * vel_alpha
                        smooth_vel[s, 2] += (tvz - smooth_vel[s, 2]) * vel_alpha

                        speed = math.hypot(float(smooth_vel[s, 0]), float(smooth_vel[s, 1]))
                        if speed > 18.0:
                            anim_phases[s] = (anim_phases[s] + (speed * dt) / _CS2_ANIM_STRIDE) % 1.0
                        death_timers[s] = 0.0

                        # Smooth shot impulse on sub == 0, then continuous decay across 64 FPS subframes
                        if sub == 0 and shot_fired_step[s]:
                            fire_cd[s] = 0.10
                            muzzle_ttl[s] = 3.0
                            recoil_pitch[s] = max(-2.2, recoil_pitch[s] - 0.85)
                        else:
                            fire_cd[s] = max(0.0, fire_cd[s] - dt)
                            muzzle_ttl[s] = max(0.0, muzzle_ttl[s] - dt * 36.0)
                            recoil_pitch[s] *= math.exp(-dt * 12.0)

                        # Smooth reload countdown for Valve 8-frame reload clip
                        reloading = bool(p1s[s].get("reloading", False))
                        if reloading and not was_reloading[s]:
                            reload_rem[s] = 2.4
                        elif reloading:
                            reload_rem[s] = max(0.05, reload_rem[s] - dt)
                        else:
                            reload_rem[s] = 0.0
                        was_reloading[s] = reloading
                    else:
                        smooth_vel[s] = 0.0
                        fire_cd[s] = 0.0
                        muzzle_ttl[s] = 0.0
                        recoil_pitch[s] = 0.0
                        reload_rem[s] = 0.0
                        was_reloading[s] = False
                        if was_alive[s]:
                            death_timers[s] = 5.0
                        elif death_timers[s] > 0.0:
                            death_timers[s] = max(0.0, death_timers[s] - dt)
                    was_alive[s] = alive

                _pack_smooth_frame(
                    tpl,
                    f0,
                    f1,
                    f2,
                    f3,
                    alpha,
                    tick_override=int(f1.get("tick", 0)) + sub,
                    smooth_vel=smooth_vel,
                    anim_phases=anim_phases,
                    death_timers=death_timers,
                    fire_cd=fire_cd,
                    muzzle_ttl=muzzle_ttl,
                    recoil_pitch=recoil_pitch,
                    reload_rem=reload_rem,
                )

                with rend._lock:
                    mv = rend._env_mv
                    for start in range(0, len(target_slots), max_batch):
                        batch = target_slots[start : start + max_batch]
                        for view_idx, slot in enumerate(batch):
                            off = view_idx * sb_stride
                            mv[off : off + sb_stride] = tpl
                            struct.pack_into("<i", mv, off + _OFF_ENV_CONTROLLED_IDX, slot)
                        rc = rend.lib.cs2_wm_render_into(rend.handle, rend._rgb_ptr, None, 0)
                        if rc != 0:
                            raise RuntimeError(f"cs2_wm_render_into failed: {rend._err()}")
                        for view_idx, slot in enumerate(batch):
                            rgb = rend._rgb_view[view_idx]
                            vf = av.VideoFrame.from_ndarray(rgb, format="rgb24")
                            for pkt in streams[slot].encode(vf):
                                containers[slot].mux(pkt)

        for slot in target_slots:
            for pkt in streams[slot].encode():
                containers[slot].mux(pkt)
    finally:
        for c in containers.values():
            c.close()

    sb = payload.setdefault("strikebench", {})
    sb["video"] = {
        "available": True,
        "width": int(width),
        "height": int(height),
        "fps": int(out_fps),
        "slots": target_slots,
    }
    rp.write_text(json.dumps(payload, indent=2))
    return out_paths
