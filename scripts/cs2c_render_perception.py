#!/usr/bin/env python3
"""Render cs2.c de_dust2 frames with exact per-player perception labels, in the packed-shard format.

For the cs2.c transfer gate (stage 3): synthetic frames written exactly like the real packed shards
(`rgb.mp4` H.264 CRF 24 / GOP 128 at 16 Hz, `labels.npz`, `manifest.parquet`) plus the same
`perception.npz` the real labelling pipeline writes, so `PerceptionShardDataset`, the sampler, the
re-compression augmentation and the evaluation all work unchanged.

Labels come from cs2.c's own state and renderer: the camera is rebuilt as `setup_camera` builds it
(eye = feet + 64 - 18 * duck + eye_z_offset, view angles + aim punch * 0.9, `basis_from_angles`,
horizontal FOV from the render config), body points are the sim's (head +61-17*duck, chest
+46-12*duck, knees +16), and a point counts as visible when cs2.c's depth buffer at its pixel is
not nearer than the point itself (renderer-consistent occlusion). The aim point is the first visible
body point. Frames with an active smoke cloud mark every player smoke-possible (cs2.c smoke does not
write depth), which the label rule ignores.

The controlled player is driven by a scripted controller (turn toward the nearest enemy with noise,
or look around; random movement), so enemies are often in view.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cs2rl.data.pack import _encode_h264_mp4
from cs2rl.data.perception_labels import body_points

# Offsets from cs2.c types.h (f871e70 + patches), printed by a compiled offsetof() probe.
PL = {"pos": 0, "yaw": 24, "pitch": 28, "punch_pitch": 32, "punch_yaw": 36, "duck": 48, "team": 80, "alive": 81,
      "weapon": 83, "scoped": 89, "eye_z": 176, "size": 184}
ENV = {"num_players": 1840, "controlled": 1844, "tick": 1848, "smokes": 2792}
ENV_SIZES = (4220, 4236)  # upstream f871e70 (+0001/0002), +0003 scenario mode
SMOKE_SIZE, SMOKE_ACTIVE, N_SMOKES = 28, 24, 4
MAX_P = 10
EYE_STAND, EYE_DUCK, VIEW_PUNCH = 64.0, 46.0, 0.9
FOV_16_9 = 106.260205
DIST_EDGES = (0.0, 500.0, 1000.0, 2000.0, 1e9)
DIST_BANDS = ("0-500", "500-1000", "1000-2000", "2000+")


class _CudaPtr:
    def __init__(self, ptr: int, nbytes: int) -> None:
        self.__cuda_array_interface__ = {"shape": (nbytes,), "typestr": "|u1", "data": (ptr, False), "version": 3}


def _bind(lib: ctypes.CDLL) -> None:
    vp, ci, cu32, cu64, cs = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_char_p
    lib.cs2_wm_create.restype = vp
    lib.cs2_wm_create.argtypes = [cs, ci, ci, ci, ci, ci, cu32]
    lib.cs2_wm_destroy.argtypes = [vp]
    lib.cs2_wm_reset.argtypes = [vp, cu32, cu64]
    lib.cs2_wm_load_config_yaml.argtypes = [vp, cs]
    lib.cs2_wm_set_render_flags.argtypes = [vp, ci, ci, ci]
    lib.cs2_wm_render_into.argtypes = [vp, vp, vp, cu64]
    lib.cs2_wm_step_continuous_into.argtypes = [vp, vp, ci, ci, vp, vp, vp, vp, vp, vp, cu64]
    lib.cs2_wm_last_error.restype = cs
    lib.cs2_wm_env_state_bytes.restype = ci
    lib.cs2_wm_env_states_ptr.restype = vp
    lib.cs2_wm_env_states_ptr.argtypes = [vp]
    if hasattr(lib, "cs2_wm_alloc_shared"):  # macOS Metal port: shared (unified-memory) buffers, CPU pointers
        lib.cs2_wm_alloc_shared.restype = vp
        lib.cs2_wm_alloc_shared.argtypes = [vp, ctypes.c_size_t]
    if hasattr(lib, "cs2_wm_set_scenarios"):  # p0003+: mode 5
        lib.cs2_wm_set_scenarios.argtypes = [vp, vp, vp, ci, ci, cu32, cu64]
        lib.cs2_wm_set_bot_skill.argtypes = [vp, ci, ci, ctypes.c_float, ctypes.c_float, ci]


class Cs2cRenderer:
    def __init__(self, lib_path: str, map_path: str, n: int, w: int, h: int, mode: int, seed: int, backend: str, fov: float):
        self.lib = ctypes.CDLL(lib_path)
        _bind(self.lib)
        self.state_bytes = int(self.lib.cs2_wm_env_state_bytes())
        if self.state_bytes not in ENV_SIZES:  # p0003 appends 16 bytes of bot skill; every field read here is unchanged
            raise RuntimeError(f"cs2.c env state is {self.state_bytes} bytes, offsets assume one of {ENV_SIZES}")
        self.n, self.w, self.h, self.fov = n, w, h, fov
        self.handle = self.lib.cs2_wm_create(map_path.encode(), n, w, h, 0, mode, seed)
        if not self.handle:
            raise RuntimeError(f"cs2_wm_create failed: {self.lib.cs2_wm_last_error()}")
        yaml = (f"render:\n  backend: {backend}\n  width: {w}\n  height: {h}\n  fov_deg: {fov}\n  output_depth: true\n"
                "  draw_viewmodel: true\n  draw_players: true\n  shadows: false\n  aa_samples: 1\n")
        fd, yp = tempfile.mkstemp(suffix=".yaml")
        with os.fdopen(fd, "w") as f:
            f.write(yaml)
        rc = self.lib.cs2_wm_load_config_yaml(self.handle, yp.encode())
        Path(yp).unlink(missing_ok=True)
        if rc != 0:
            raise RuntimeError(f"load_config_yaml: {self.lib.cs2_wm_last_error()}")
        self.lib.cs2_wm_set_render_flags(self.handle, 1, 1, 0)
        self.metal = hasattr(self.lib, "cs2_wm_alloc_shared")
        if self.metal:  # every pointer is a CPU address; outputs live in shared Metal buffers (zero copy)
            self.rgb = self._shared((n, h, w, 3), np.uint8)
            self.depth = self._shared((n, h, w), np.uint16)
            self.legal = self._shared((n, 16), np.float32)
            self.priv = self._shared((n, 32), np.float32)
            self.reward = self._shared((n,), np.float32)
            self.done = self._shared((n,), np.uint8)
            self.actions = self._shared((n, 6), np.float32)
            addr = self.lib.cs2_wm_env_states_ptr(self.handle)
            self.state_view = np.ctypeslib.as_array((ctypes.c_uint8 * (n * self.state_bytes)).from_address(addr))
            return
        dev = torch.device("cuda")
        self.rgb = torch.zeros((n, h, w, 3), dtype=torch.uint8, device=dev)
        self.depth = torch.zeros((n, h, w), dtype=torch.int16, device=dev)
        self.legal = torch.zeros((n, 16), dtype=torch.float32, device=dev)
        self.priv = torch.zeros((n, 32), dtype=torch.float32, device=dev)
        self.reward = torch.zeros(n, dtype=torch.float32, device=dev)
        self.done = torch.zeros(n, dtype=torch.uint8, device=dev)
        self.state_view = torch.as_tensor(_CudaPtr(self.lib.cs2_wm_env_states_ptr(self.handle), n * self.state_bytes), device=dev)

    def _shared(self, shape: tuple[int, ...], dtype) -> np.ndarray:
        nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
        ptr = self.lib.cs2_wm_alloc_shared(self.handle, nbytes)
        if not ptr:
            raise RuntimeError(f"cs2_wm_alloc_shared: {self.lib.cs2_wm_last_error()}")
        return np.ctypeslib.as_array((ctypes.c_uint8 * nbytes).from_address(ptr)).view(dtype).reshape(shape)

    @staticmethod
    def _ptr(x) -> int:
        return x.ctypes.data if isinstance(x, np.ndarray) else x.data_ptr()

    def _stream(self) -> int:
        return 0 if self.metal else int(torch.cuda.current_stream().cuda_stream)

    def set_scenarios(self, spawns: np.ndarray, meta: np.ndarray, seed: int, bot_skill: tuple[int, int, float, float, int]) -> None:
        """Mode 5: spawn table [S, P, 6] (team, x, y, z, yaw, pitch; slot 0 = agent), meta [S, 2] (players, round ticks)."""
        if not hasattr(self.lib, "cs2_wm_set_scenarios"):
            raise RuntimeError("this libcs2.so has no scenario mode (needs patch 0003)")
        if self.lib.cs2_wm_set_bot_skill(self.handle, int(bot_skill[0]), int(bot_skill[1]), float(bot_skill[2]), float(bot_skill[3]), int(bot_skill[4])) != 0:
            raise RuntimeError(f"set_bot_skill: {self.lib.cs2_wm_last_error()}")
        sp = np.ascontiguousarray(spawns, np.float32)
        me = np.ascontiguousarray(meta, np.int32)
        if self.lib.cs2_wm_set_scenarios(self.handle, sp.ctypes.data, me.ctypes.data, len(sp), sp.shape[1], seed, self._stream()) != 0:
            raise RuntimeError(f"set_scenarios: {self.lib.cs2_wm_last_error()}")
        self.lib.cs2_wm_render_into(self.handle, self._ptr(self.rgb), self._ptr(self.depth), self._stream())

    def reset(self, seed: int) -> None:
        if self.lib.cs2_wm_reset(self.handle, seed, self._stream()) != 0:
            raise RuntimeError(f"reset: {self.lib.cs2_wm_last_error()}")
        self.lib.cs2_wm_render_into(self.handle, self._ptr(self.rgb), self._ptr(self.depth), self._stream())

    def step(self, actions: np.ndarray, ticks: int) -> None:
        if self.metal:
            self.actions[:] = actions
            a = self.actions
        else:
            a = torch.from_numpy(actions.astype(np.float32)).cuda().contiguous()
        bufs = (self.rgb, self.depth, self.legal, self.priv, self.reward, self.done)
        rc = self.lib.cs2_wm_step_continuous_into(self.handle, self._ptr(a), ticks, 1, *(self._ptr(b) for b in bufs), self._stream())
        if rc != 0:
            raise RuntimeError(f"step: {self.lib.cs2_wm_last_error()}")

    def fetch(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.metal:  # each call already committed and waited
            return self.rgb.copy(), self.depth.view(np.float16).astype(np.float32), self.state_view.reshape(self.n, self.state_bytes).copy()
        torch.cuda.synchronize()
        rgb = self.rgb.cpu().numpy()
        depth = self.depth.view(torch.float16).float().cpu().numpy()
        raw = self.state_view.cpu().numpy().reshape(self.n, self.state_bytes)
        return rgb, depth, raw


def parse_states(raw: np.ndarray) -> dict[str, np.ndarray]:
    n = raw.shape[0]
    pl = raw[:, : MAX_P * PL["size"]].reshape(n, MAX_P, PL["size"])

    def f32(off: int, k: int = 1) -> np.ndarray:
        return pl[:, :, off : off + 4 * k].copy().view(np.float32).reshape(n, MAX_P, k) if k > 1 else pl[:, :, off : off + 4].copy().view(np.float32)[..., 0]

    smokes = raw[:, ENV["smokes"] : ENV["smokes"] + N_SMOKES * SMOKE_SIZE].reshape(n, N_SMOKES, SMOKE_SIZE)
    return {
        "pos": f32(PL["pos"], 3),
        "yaw": f32(PL["yaw"]),
        "pitch": f32(PL["pitch"]),
        "punch_pitch": f32(PL["punch_pitch"]),
        "punch_yaw": f32(PL["punch_yaw"]),
        "duck": f32(PL["duck"]),
        "eye_z": f32(PL["eye_z"]),
        "team": pl[:, :, PL["team"]].astype(np.int16),
        "alive": pl[:, :, PL["alive"]] > 0,
        "scoped": pl[:, :, PL["scoped"]] > 0,
        "num_players": raw[:, ENV["num_players"] : ENV["num_players"] + 4].copy().view(np.int32)[:, 0],
        "controlled": raw[:, ENV["controlled"] : ENV["controlled"] + 4].copy().view(np.int32)[:, 0],
        "tick": raw[:, ENV["tick"] : ENV["tick"] + 4].copy().view(np.int32)[:, 0],
        "smoke_active": (smokes[:, :, SMOKE_ACTIVE] > 0).any(axis=1),
    }


def camera_basis(st: dict[str, np.ndarray], w: int, h: int, fov: float) -> dict[str, np.ndarray]:
    """Per-env eye, right/up/forward basis and projection scales, as cs2.c's `setup_camera` builds them."""
    n = st["pos"].shape[0]
    c = st["controlled"].clip(0, MAX_P - 1)
    ar = np.arange(n)
    duck = np.clip(st["duck"][ar, c], 0.0, 1.0).astype(np.float64)
    eye = st["pos"][ar, c].astype(np.float64)
    eye[:, 2] += EYE_STAND + (EYE_DUCK - EYE_STAND) * duck + st["eye_z"][ar, c]
    yaw = np.radians(st["yaw"][ar, c] + st["punch_yaw"][ar, c] * VIEW_PUNCH).astype(np.float64)
    pit = np.radians(st["pitch"][ar, c] + st["punch_pitch"][ar, c] * VIEW_PUNCH).astype(np.float64)
    fwd = np.stack([np.cos(pit) * np.cos(yaw), np.cos(pit) * np.sin(yaw), -np.sin(pit)], -1)
    right = np.stack([np.sin(yaw), -np.cos(yaw), np.zeros_like(yaw)], -1)
    up = np.cross(right, fwd)
    p00 = 1.0 / math.tan(math.radians(fov) / 2.0)
    return {"eye": eye, "fwd": fwd, "right": right, "up": up, "p00": p00, "p11": p00 * w / h, "controlled": c}


def label_batch(st: dict[str, np.ndarray], depth: np.ndarray, w: int, h: int, fov: float, tol_abs: float, tol_rel: float) -> dict[str, np.ndarray]:
    """Per-env, per-slot labels for one step. `depth (n, h, w)` is cs2.c's camera-axis depth (inches)."""
    n = st["pos"].shape[0]
    cam = camera_basis(st, w, h, fov)
    pts = body_points(st["pos"].astype(np.float64), np.clip(st["duck"], 0, 1).astype(np.float64))  # (n, 10, 3, 3)
    d = pts - cam["eye"][:, None, None, :]
    x = np.einsum("npkc,nc->npk", d, cam["right"])
    y = np.einsum("npkc,nc->npk", d, cam["up"])
    z = np.einsum("npkc,nc->npk", d, cam["fwd"])
    front = z > 1e-3
    zs = np.where(front, z, 1.0)
    ndc_x, ndc_y = x / zs * cam["p00"], y / zs * cam["p11"]
    frust = front & (np.abs(ndc_x) <= 1.0) & (np.abs(ndc_y) <= 1.0)
    yaw = np.where(front, -np.degrees(np.arctan(x / zs)), np.nan)
    pitch = np.where(front, -np.degrees(np.arctan(y / zs)), np.nan)
    px = np.clip(((ndc_x + 1.0) * 0.5 * w).astype(np.int64), 0, w - 1)
    py = np.clip(((1.0 - ndc_y) * 0.5 * h).astype(np.int64), 0, h - 1)
    d_buf = depth[np.arange(n)[:, None, None], py, px]
    visible = frust & (d_buf >= z - (tol_abs + tol_rel * z))
    slot = np.arange(MAX_P)[None, :]
    exists = (slot < st["num_players"][:, None]) & st["alive"] & (slot != cam["controlled"][:, None])
    visible &= exists[:, :, None]
    kind = np.where(visible.any(-1), visible.argmax(-1), -1).astype(np.int8)
    pick = np.where(kind >= 0, kind, 0)
    gn, gs = np.arange(n)[:, None], np.broadcast_to(slot, (n, MAX_P))
    team_c = st["team"][np.arange(n), cam["controlled"]][:, None]
    near = frust & (np.abs(d_buf / np.maximum(z, 1.0) - 1.0) < 0.3)
    return {
        "aim_clear": kind >= 0,
        "aim_kind": kind,
        "aim_yaw": yaw[gn, gs, pick].astype(np.float32),
        "aim_pitch": pitch[gn, gs, pick].astype(np.float32),
        "aim_dist": np.linalg.norm(d, axis=-1)[gn, gs, pick].astype(np.float32),
        "aim_height": (pts[gn, gs, pick, 2] - cam["eye"][:, None, 2]).astype(np.float32),
        "in_view": (kind >= 0) & frust[gn, gs, pick],
        "is_enemy": exists & (st["team"] != team_c),
        "is_teammate": exists & (st["team"] == team_c),
        "p00": np.full(n, cam["p00"], np.float32),
        "p11": np.full(n, cam["p11"], np.float32),
        "ego_alive": st["alive"][np.arange(n), cam["controlled"]],
        "depth_ratio": (d_buf / np.maximum(z, 1.0))[near],
    }


class Controller:
    """Scripted ego: alternate between tracking the nearest enemy (noisy, rate-limited) and looking around.
    While tracking, about half the time it also walks at the enemy, so close-range (< 500 u) views occur."""

    def __init__(self, n: int, rng: np.random.Generator, track_prob: float = 0.6, approach_prob: float = 0.5) -> None:
        self.rng, self.n, self.track_prob, self.approach_prob = rng, n, track_prob, approach_prob
        self.mode = rng.random(n) < track_prob
        self.approach = rng.random(n) < approach_prob
        self.timer = rng.integers(8, 48, n)
        self.yaw_vel = np.zeros(n)
        self.move = rng.integers(-1, 2, (n, 2)).astype(np.float32)

    def act(self, st: dict[str, np.ndarray]) -> np.ndarray:
        a = np.zeros((self.n, 6), np.float32)
        self.timer -= 1
        flip = self.timer <= 0
        self.mode[flip] = self.rng.random(flip.sum()) < self.track_prob
        self.approach[flip] = self.rng.random(flip.sum()) < self.approach_prob
        self.timer[flip] = self.rng.integers(8, 48, flip.sum())
        newmove = self.rng.random(self.n) < 0.06
        self.move[newmove] = self.rng.integers(-1, 2, (newmove.sum(), 2))
        for i in range(self.n):
            c = int(st["controlled"][i])
            want_yaw, want_pitch = 0.0, 0.0
            others = (np.arange(MAX_P) < st["num_players"][i]) & st["alive"][i] & (st["team"][i] != st["team"][i, c])
            if self.mode[i] and others.any():
                d = st["pos"][i, others] - st["pos"][i, c]
                j = int(np.argmin(np.hypot(d[:, 0], d[:, 1])))
                bearing = math.degrees(math.atan2(d[j, 1], d[j, 0]))
                dy = (bearing - st["yaw"][i, c] + 180.0) % 360.0 - 180.0
                horiz = max(1.0, math.hypot(d[j, 0], d[j, 1]))
                want_pitch = -math.degrees(math.atan2(d[j, 2], horiz)) - st["pitch"][i, c]
                want_yaw = float(np.clip(dy * self.rng.uniform(0.15, 0.6), -18, 18)) + self.rng.normal(0, 1.5)
                want_pitch = float(np.clip(want_pitch * 0.3, -6, 6)) + self.rng.normal(0, 0.5)
            else:
                self.yaw_vel[i] = 0.85 * self.yaw_vel[i] + self.rng.normal(0, 2.5)
                want_yaw = float(np.clip(self.yaw_vel[i], -15, 15))
                want_pitch = float(np.clip(-st["pitch"][i, c] * 0.1 + self.rng.normal(0, 0.6), -4, 4))
            a[i, 0], a[i, 1] = self.move[i]
            if self.mode[i] and self.approach[i] and others.any():
                a[i, 0] = 1.0  # walk at the tracked enemy (strafe stays random)
            a[i, 2] = -want_yaw  # cs2.c delta_yaw positive turns right; ours positive = left
            a[i, 3] = want_pitch
            btn = 0
            if self.rng.random() < 0.03:
                btn |= 1 << 2  # duck
            if self.mode[i] and abs(want_yaw) < 2.0 and self.rng.random() < 0.15:
                btn |= 1 << 0  # attack
            a[i, 4] = float(btn)
        return a


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lib", required=True)
    ap.add_argument("--map", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--rounds", type=int, default=1, help="consecutive windows rendered per env (envs auto-reset when a round ends)")
    ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--ticks", type=int, default=4)
    ap.add_argument("--mode", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--backend", default="cuda_fast")
    ap.add_argument("--width", type=int, default=448)
    ap.add_argument("--height", type=int, default=252)
    ap.add_argument("--fov", type=float, default=FOV_16_9)
    ap.add_argument("--shard-windows", type=int, default=16)
    ap.add_argument("--encode-threads", type=int, default=8)
    ap.add_argument("--warmup-steps", type=int, default=160, help="steps before the first window (16/s): teams need ~10 s to leave spawn")
    ap.add_argument("--depth-tol-abs", type=float, default=12.0)
    ap.add_argument("--depth-tol-rel", type=float, default=0.02)
    ap.add_argument("--debug-png", default=None, help="write an overlay of labels on a few frames")
    ap.add_argument("--scenarios", default=None, help="mode-5 spawn table npz (scripts/cs2c_scenarios_from_shards.py); needs a p0003 lib")
    ap.add_argument("--bot-skill", default="64,112,0.15,2.5,0", help="mode 5: react_min,react_max,aim_gain,jitter_scale,grenades")
    ap.add_argument("--round-ticks", type=int, default=None, help="mode 5: override every scenario's round length (64 ticks/s)")
    ap.add_argument("--track-prob", type=float, default=0.6, help="scripted ego: share of time spent turning to the nearest enemy")
    ap.add_argument("--approach-prob", type=float, default=0.5, help="scripted ego: share of tracking spells spent walking at the enemy")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    r = Cs2cRenderer(args.lib, args.map, args.num_envs, args.width, args.height, args.mode, args.seed, args.backend, args.fov)
    r.reset(args.seed)
    if args.scenarios:
        with np.load(args.scenarios) as z:
            spawns, meta = z["spawns"], z["meta"].copy()
        if args.round_ticks:
            meta[:, 1] = args.round_ticks
        bs = args.bot_skill.split(",")
        r.set_scenarios(spawns, meta, args.seed, (int(bs[0]), int(bs[1]), float(bs[2]), float(bs[3]), int(bs[4])))
        print(f"[cs2c_render] mode 5: {len(spawns)} scenarios from {args.scenarios}, bot skill {args.bot_skill}", flush=True)
    ctl = Controller(args.num_envs, rng, args.track_prob, args.approach_prob)
    for _ in range(args.warmup_steps):
        _, _, raw = r.fetch()
        r.step(ctl.act(parse_states(raw)), args.ticks)

    rows: list[dict] = []
    ratios: list[np.ndarray] = []
    shard_i = 0
    t0 = time.time()
    frames_done = 0
    dist_counts = np.zeros(len(DIST_BANDS), np.int64)
    enemy_frames = 0
    n, T, W, H = args.num_envs, args.steps, args.width, args.height
    for rnd in range(args.rounds):
        rgb_all = np.zeros((n, T, H, W, 3), np.uint8)
        lab = {k: np.zeros((n, T, MAX_P), dt) for k, dt in (("aim_clear", bool), ("aim_kind", np.int8), ("aim_yaw", np.float32),
               ("aim_pitch", np.float32), ("aim_dist", np.float32), ("aim_height", np.float32), ("in_view", bool),
               ("is_enemy", bool), ("is_teammate", bool))}
        p00 = np.zeros((n, T), np.float32)
        p11 = np.zeros((n, T), np.float32)
        ok = np.zeros((n, T), bool)
        smoke = np.zeros((n, T), bool)
        ticks = np.zeros((n, T), np.int64)
        for t in range(T):
            rgb, depth, raw = r.fetch()
            st = parse_states(raw)
            rgb_all[:, t] = rgb
            lf = label_batch(st, depth, W, H, args.fov, args.depth_tol_abs, args.depth_tol_rel)
            for k in lab:
                lab[k][:, t] = lf[k]
            p00[:, t], p11[:, t] = lf["p00"], lf["p11"]
            if rnd == 0:
                ratios.append(lf["depth_ratio"])
            ok[:, t] = lf["ego_alive"] & ~st["scoped"][np.arange(n), st["controlled"].clip(0, MAX_P - 1)]
            smoke[:, t] = st["smoke_active"]
            ticks[:, t] = st["tick"] + 1
            r.step(ctl.act(st), args.ticks)
            frames_done += n
        if rnd == 0:
            rr = np.concatenate(ratios) if ratios else np.zeros(0)
            if len(rr):
                print(f"[cs2c_render] depth/point-distance near matches: n={len(rr)} p10/p50/p90 {np.quantile(rr, [0.1, 0.5, 0.9]).round(4).tolist()}", flush=True)
            if args.debug_png:
                _debug_png(args.debug_png, rgb_all, lab, ok)
        # Shards of `shard_windows` windows each; H.264 encodes run on threads (libav releases the GIL).
        pool = ThreadPoolExecutor(max_workers=args.encode_threads)
        futures = []
        for s0 in range(0, n, args.shard_windows):
            idx = list(range(s0, min(n, s0 + args.shard_windows)))
            name = f"shard_{shard_i:05d}"
            sdir = out / name
            sdir.mkdir(parents=True, exist_ok=True)
            k = len(idx)
            frames = rgb_all[idx].reshape(k * T, H, W, 3).transpose(0, 3, 1, 2)
            futures.append(pool.submit(_encode_h264_mp4, np.ascontiguousarray(frames), sdir / "rgb.mp4", fps=16, crf=24, preset="fast", gop_size=T))
            inv = lab["in_view"][idx]
            ens = lab["is_enemy"][idx]
            sm = np.repeat(smoke[idx][..., None], MAX_P, axis=-1)
            vis = inv & ens & ~sm
            np.savez_compressed(
                sdir / "labels.npz",
                valid_frames=ok[idx][:, None, :],
                ticks=ticks[idx],
                pov_ids=np.zeros((k, 1), np.int16),
                player_ids=np.zeros((k, 1), np.int16),
                visibility__boxes=np.zeros((k, 1, T, MAX_P, 4), np.float16),
                visibility__box_valid=inv[:, None],
                visibility__visible=inv[:, None],
                visibility__line_of_sight=lab["aim_clear"][idx][:, None],
                visibility__smoke_possible=sm[:, None],
                visibility__is_enemy=ens[:, None],
                visibility__enemy_visible=vis[:, None],
                visibility__annotated=np.ones((k, 1, T), bool),
            )
            np.savez_compressed(
                sdir / "perception.npz",
                **{kk: lab[kk][idx] for kk in lab},
                cam_ok=ok[idx],
                p00=p00[idx],
                p11=p11[idx],
            )
            for j, i in enumerate(idx):
                any_enemy = bool(vis[j].any())
                rows.append({
                    "shard_dir": name, "index_in_shard": j, "num_views": 1, "num_steps": T, "height": H, "width": W, "fps": 16,
                    "has_rgb": True, "match_id": f"cs2c_s{args.seed}", "round_idx": rnd, "sample_key": f"cs2c_s{args.seed}_e{i}_r{rnd}",
                    "scenario": "enemy_los" if any_enemy else "navigation", "split": "train", "map_name": "de_dust2",
                    "start_frame": 0, "start_tick": int(ticks[i, 0]),
                })
            shard_i += 1
        vis_all = lab["in_view"] & lab["is_enemy"] & ~smoke[..., None] & ok[..., None]
        dist_counts += np.histogram(lab["aim_dist"][vis_all], bins=DIST_EDGES)[0]
        enemy_frames += int(vis_all.any(-1).sum())
        round_enemy_share = float(vis_all.any(-1).mean())
        for f in futures:
            f.result()
        pool.shutdown()
        print(f"[cs2c_render] round {rnd + 1}/{args.rounds}: {frames_done} frames, {frames_done / (time.time() - t0):.0f} fps incl. labels+encode, frames with an enemy {round_enemy_share:.3f}", flush=True)

    man = pd.DataFrame(rows)
    print(f"[cs2c_render] visible-enemy distance bands {DIST_BANDS}: {dist_counts.tolist()}; frames with an enemy {enemy_frames / max(1, frames_done):.3f}", flush=True)
    man.to_parquet(out / "manifest.parquet", index=False)
    summary = {
        "windows": len(man), "frames": int(len(man) * T), "shards": shard_i, "enemy_window_share": float((man.scenario == "enemy_los").mean()),
        "enemy_frame_share": enemy_frames / max(1, frames_done), "visible_enemy_dist_bands": dict(zip(map(str, DIST_BANDS), dist_counts.tolist())),
        "seconds": time.time() - t0, "args": vars(args),
    }
    (out / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ("windows", "frames", "shards", "enemy_window_share", "seconds")}), flush=True)
    return 0


def _debug_png(path: str, rgb_all: np.ndarray, lab: dict, ok: np.ndarray) -> None:
    from PIL import Image, ImageDraw

    tiles = []
    hits = np.argwhere((lab["in_view"] & lab["is_enemy"]).any(axis=-1) & ok)
    picks = hits[:: max(1, len(hits) // 6)][:6] if len(hits) else np.zeros((0, 2), int)
    for i, t in picks:
        im = Image.fromarray(rgb_all[i, t])
        dr = ImageDraw.Draw(im)
        w, h = im.size
        p00 = 1.0 / math.tan(math.radians(FOV_16_9) / 2.0)
        p11 = p00 * w / h
        for s in range(MAX_P):
            if not lab["is_enemy"][i, t, s] and not lab["is_teammate"][i, t, s]:
                continue
            y, p = lab["aim_yaw"][i, t, s], lab["aim_pitch"][i, t, s]
            if not np.isfinite(y):
                continue
            u = (0.5 - math.tan(math.radians(y)) * p00 / 2) * w
            v = (0.5 + math.tan(math.radians(p)) * p11 / 2) * h
            col = ((255, 0, 0) if lab["is_enemy"][i, t, s] else (0, 120, 255)) if lab["in_view"][i, t, s] else (255, 255, 0)
            dr.ellipse([u - 3, v - 3, u + 3, v + 3], outline=col, width=2)
        tiles.append(np.asarray(im))
    if tiles:
        while len(tiles) % 2:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.concatenate([np.concatenate(tiles[k : k + 2], axis=1) for k in range(0, len(tiles), 2)], axis=0)
        Image.fromarray(grid).save(path)


if __name__ == "__main__":
    raise SystemExit(main())
