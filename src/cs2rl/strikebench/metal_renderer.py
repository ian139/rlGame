"""Real 3D Metal POV renderer for StrikeBench v2 backed by `libcs2.dylib`.

Bridges multi-player `FastSimVecEnv` battle state directly into `cs2.c-metal`'s
unified-memory `CS2EnvState` array (`cs2_wm_env_states_ptr`) and renders batched
first-person Dust II frames (4.54M triangles, Valve GI lightmaps, PBR, shadows,
CT SAS / T Phoenix models, weapons, and viewmodels) via `cs2_wm_render_into` in
sub-millisecond GPU time.
"""

from __future__ import annotations

import base64
import ctypes
import io
import math
import os
import struct
import sys
import tempfile
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from cs2rl.cs2c.env import FOV_16_9
from cs2rl.data.schema import BUTTON_INDEX
from cs2rl.sim.env import BOMB_STATES, GF, PF, TEAM_NAME, FastSimVecEnv

DEFAULT_METAL_LIB = os.environ.get(
    "CS2_METAL_LIB",
    "/Users/ian/Projects/cs2.c-metal/out/bin/libcs2.dylib",
)
DEFAULT_METAL_MAP = os.environ.get(
    "CS2_METAL_MAP",
    "/Users/ian/cs2_files/cs2c_assets/cache/de_dust2.cs2map",
)

# Exact byte offsets of CS2EnvState / CS2PlayerState (verified against cs2.c-metal types.h, API v4).
EXPECTED_ENV_STATE_BYTES = 4220
PLAYER_STATE_BYTES = 184
MAX_CS2_PLAYERS = 10

_OFF_ENV_PLAYERS = 0
_OFF_ENV_NUM_PLAYERS = 1840
_OFF_ENV_CONTROLLED_IDX = 1844
_OFF_ENV_TICK = 1848
_OFF_ENV_BOMB_PLANTED = 1860
_OFF_ENV_BOMB_SITE = 1861
_OFF_ENV_BOMB_TIMER = 2444
_OFF_ENV_BOMB_POS = 2448
_OFF_ENV_TRACER_START = 2476
_OFF_ENV_TRACER_END = 2488
_OFF_ENV_TRACER_TTL = 2500

_OFF_P_POS = 0
_OFF_P_VEL = 12
_OFF_P_YAW = 24
_OFF_P_PITCH = 28
_OFF_P_DUCK_AMOUNT = 48
_OFF_P_RELOAD_TIMER = 60
_OFF_P_HP = 76
_OFF_P_ARMOR = 78
_OFF_P_TEAM = 80
_OFF_P_ALIVE = 81
_OFF_P_WEAPON_ID = 83
_OFF_P_CLIP = 84
_OFF_P_RESERVE = 86
_OFF_P_SCOPED = 89
_OFF_P_FLAGS = 90
_OFF_P_MUZZLE_TTL = 100
_OFF_P_HIT_MARKER_TTL = 101
_OFF_P_ANIM_PHASE = 112
_OFF_P_DEATH_TIMER = 116
_OFF_P_DRAW_TIMER = 120
_OFF_P_EYE_Z_OFFSET = 176
_OFF_P_BACK_WEAPON_ID = 180

_CS2_FL_ONGROUND = 1 << 0
_CS2_FL_DUCKING = 1 << 1
_CS2_ANIM_STRIDE = 183.33  # units of ground travel per run cycle

# Map Source 2 weapon definition IDs (used in FastSimVecEnv) -> cs2.c CS2WeaponId.
_S2_TO_CS2_WEAPON: dict[int, int] = {
    1: 3,    # Desert Eagle -> CS2_WPN_DEAGLE
    2: 19,   # Dual Berettas -> CS2_WPN_ELITE
    3: 13,   # Five-SeveN -> CS2_WPN_FIVESEVEN
    4: 1,    # Glock-18 -> CS2_WPN_GLOCK
    7: 4,    # AK-47 -> CS2_WPN_AK47
    8: 34,   # AUG -> CS2_WPN_AUG
    9: 6,    # AWP -> CS2_WPN_AWP
    10: 10,  # FAMAS -> CS2_WPN_FAMAS
    13: 9,   # Galil AR -> CS2_WPN_GALIL
    16: 5,   # M4A4 -> CS2_WPN_M4A4
    17: 12,  # MAC-10 -> CS2_WPN_MAC10
    19: 25,  # P90 -> CS2_WPN_P90
    24: 24,  # UMP-45 -> CS2_WPN_UMP45
    26: 26,  # PP-Bizon -> CS2_WPN_BIZON
    30: 15,  # Tec-9 -> CS2_WPN_TEC9
    32: 18,  # P2000 -> CS2_WPN_P2000
    33: 22,  # MP7 -> CS2_WPN_MP7
    34: 11,  # MP9 -> CS2_WPN_MP9
    36: 14,  # P250 -> CS2_WPN_P250
    39: 33,  # SG 553 -> CS2_WPN_SG553
    40: 16,  # SSG 08 -> CS2_WPN_SSG08
    42: 0,   # Knife (CT) -> CS2_WPN_KNIFE
    49: 7,   # C4 -> CS2_WPN_C4
    59: 0,   # Knife (T) -> CS2_WPN_KNIFE
    60: 8,   # M4A1-S -> CS2_WPN_M4A1S
    61: 2,   # USP-S -> CS2_WPN_USPS
}

_IDX_FIRE = BUTTON_INDEX["fire"]
_IDX_RIGHTCLICK = BUTTON_INDEX["rightclick"]


def is_metal_available(
    lib_path: str | None = None,
    map_path: str | None = None,
) -> bool:
    """Return True if macOS Metal `libcs2.dylib` and baked `de_dust2.cs2map` are present."""
    if sys.platform != "darwin":
        return False
    lp = Path(lib_path or DEFAULT_METAL_LIB)
    mp = Path(map_path or DEFAULT_METAL_MAP)
    return lp.is_file() and mp.is_file()


def map_weapon_id(s2_weapon_id: int, team: str) -> int:
    """Convert a Source 2 weapon ID from FastSim into a cs2.c `CS2WeaponId`."""
    if s2_weapon_id in _S2_TO_CS2_WEAPON:
        return _S2_TO_CS2_WEAPON[s2_weapon_id]
    return 4 if team == "T" else 5  # default to AK-47 / M4A4


def encode_rgb_jpeg(rgb_hwc: np.ndarray, *, quality: int = 72) -> bytes:
    """Encode an HxWx3 uint8 RGB numpy array to JPEG bytes."""
    img = Image.fromarray(np.asarray(rgb_hwc, dtype=np.uint8), mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(quality), optimize=False)
    return buf.getvalue()


def encode_rgb_base64_jpeg(rgb_hwc: np.ndarray, *, quality: int = 72) -> str:
    """Encode an HxWx3 uint8 RGB numpy array to a base64 JPEG string."""
    return base64.b64encode(encode_rgb_jpeg(rgb_hwc, quality=quality)).decode("ascii")


@dataclass(frozen=True)
class MetalRendererConfig:
    lib_path: str = DEFAULT_METAL_LIB
    map_path: str = DEFAULT_METAL_MAP
    width: int = 448
    height: int = 252
    max_views: int = 10
    shadows: bool = True
    fov_deg: float = FOV_16_9
    draw_players: bool = True
    draw_viewmodel: bool = True


def _bind_metal_lib(lib: ctypes.CDLL) -> None:
    vp, ci, cu32, cu64, cs = (
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_char_p,
    )
    lib.cs2_wm_create.restype = vp
    lib.cs2_wm_create.argtypes = [cs, ci, ci, ci, ci, ci, cu32]
    lib.cs2_wm_destroy.argtypes = [vp]
    lib.cs2_wm_load_config_yaml.argtypes = [vp, cs]
    lib.cs2_wm_set_render_flags.argtypes = [vp, ci, ci, ci]
    lib.cs2_wm_render_into.argtypes = [vp, vp, vp, cu64]
    lib.cs2_wm_last_error.restype = cs
    lib.cs2_wm_env_state_bytes.restype = ci
    lib.cs2_wm_env_states_ptr.restype = vp
    lib.cs2_wm_env_states_ptr.argtypes = [vp]
    lib.cs2_wm_alloc_shared.restype = vp
    lib.cs2_wm_alloc_shared.argtypes = [vp, ctypes.c_size_t]
    lib.cs2_wm_free_shared.argtypes = [vp, vp]


class MetalPOVRenderer:
    """Batched zero-copy Metal first-person POV renderer for multi-player Dust II battles."""

    def __init__(self, cfg: MetalRendererConfig | None = None) -> None:
        self.cfg = cfg or MetalRendererConfig()
        self._lock = threading.Lock()
        self.lib = ctypes.CDLL(self.cfg.lib_path)
        _bind_metal_lib(self.lib)

        state_bytes = int(self.lib.cs2_wm_env_state_bytes())
        if state_bytes < EXPECTED_ENV_STATE_BYTES:
            raise RuntimeError(
                f"CS2EnvState size too small: libcs2 reports {state_bytes}B, "
                f"expected >= {EXPECTED_ENV_STATE_BYTES}B"
            )
        self.state_bytes = state_bytes

        self.handle = self.lib.cs2_wm_create(
            self.cfg.map_path.encode(),
            int(self.cfg.max_views),
            int(self.cfg.width),
            int(self.cfg.height),
            int(self.cfg.shadows),
            2,  # comp 5v5 mode (only used for initial reset)
            0,
        )
        if not self.handle:
            raise RuntimeError(f"cs2_wm_create failed: {self._err()}")

        b = lambda v: "true" if v else "false"  # noqa: E731
        yaml_text = (
            "render:\n"
            "  backend: native\n"
            f"  width: {self.cfg.width}\n"
            f"  height: {self.cfg.height}\n"
            f"  fov_deg: {self.cfg.fov_deg}\n"
            "  output_depth: false\n"
            f"  draw_viewmodel: {b(self.cfg.draw_viewmodel)}\n"
            f"  draw_players: {b(self.cfg.draw_players)}\n"
            f"  shadows: {b(self.cfg.shadows)}\n"
            "  aa_samples: 1\n"
        )
        fd, ypath = tempfile.mkstemp(suffix=".yaml", prefix="strikebench_metal_")
        with os.fdopen(fd, "w") as f:
            f.write(yaml_text)
        try:
            rc = self.lib.cs2_wm_load_config_yaml(self.handle, ypath.encode())
            if rc != 0:
                raise RuntimeError(f"cs2_wm_load_config_yaml failed: {self._err()}")
        finally:
            Path(ypath).unlink(missing_ok=True)

        self.lib.cs2_wm_set_render_flags(
            self.handle,
            int(self.cfg.draw_viewmodel),
            int(self.cfg.draw_players),
            int(self.cfg.shadows),
        )

        self._rgb_nbytes = int(self.cfg.max_views) * int(self.cfg.height) * int(self.cfg.width) * 3
        self._rgb_ptr = self.lib.cs2_wm_alloc_shared(self.handle, self._rgb_nbytes)
        if not self._rgb_ptr:
            self.close()
            raise RuntimeError(f"cs2_wm_alloc_shared({self._rgb_nbytes}) failed: {self._err()}")

        # Zero-copy numpy view over the shared Metal RGB output buffer.
        rgb_buf = (ctypes.c_uint8 * self._rgb_nbytes).from_address(self._rgb_ptr)
        self._rgb_view = np.ctypeslib.as_array(rgb_buf).reshape(
            (self.cfg.max_views, self.cfg.height, self.cfg.width, 3)
        )

        # Direct read/write view over the unified-memory CS2EnvState[max_views] buffer.
        env_ptr = self.lib.cs2_wm_env_states_ptr(self.handle)
        self._env_nbytes = int(self.cfg.max_views) * self.state_bytes
        env_buf = (ctypes.c_uint8 * self._env_nbytes).from_address(env_ptr)
        self._env_mv = memoryview(env_buf).cast("B")

        # Reusable single-env template buffer (zeroed between syncs).
        self._tpl = bytearray(self.state_bytes)

    def _err(self) -> str:
        e = self.lib.cs2_wm_last_error()
        return e.decode(errors="replace") if e else "unknown error"

    def _pack_fastsim_env(
        self,
        env: FastSimVecEnv,
        b: int,
        *,
        anim_phases: np.ndarray | None = None,
        death_timers: np.ndarray | None = None,
        buttons_all: np.ndarray | None = None,
    ) -> None:
        """Serialize FastSimVecEnv[b] into `self._tpl` (one CS2EnvState)."""
        tpl = self._tpl
        tpl[:] = b"\x00" * self.state_bytes

        g = env.globals[b]
        n = min(int(g[GF["num_players"]]), MAX_CS2_PLAYERS)
        tick = int(g[GF["tick"]])

        struct.pack_into("<iii", tpl, _OFF_ENV_NUM_PLAYERS, n, 0, tick)

        bomb_code = int(g[GF["bomb_state"]])
        bomb_state_name = BOMB_STATES.get(bomb_code, "absent")
        bomb_planted = 1 if bomb_state_name == "planted" else 0
        bomb_site_code = int(g[GF["bomb_site"]])
        bomb_site = 0 if bomb_site_code == 1 else (1 if bomb_site_code == 2 else 0)
        tpl[_OFF_ENV_BOMB_PLANTED] = bomb_planted
        tpl[_OFF_ENV_BOMB_SITE] = bomb_site
        if bomb_planted:
            struct.pack_into("<f", tpl, _OFF_ENV_BOMB_TIMER, max(0.0, 40.0 - float(g[GF["bomb_time"]])))
            struct.pack_into(
                "<fff",
                tpl,
                _OFF_ENV_BOMB_POS,
                float(g[GF["bomb_pos"]]),
                float(g[GF["bomb_pos"] + 1]),
                float(g[GF["bomb_pos"] + 2]),
            )

        for slot in range(n):
            r = env.players[b, slot]
            base = _OFF_ENV_PLAYERS + slot * PLAYER_STATE_BYTES
            team_str = TEAM_NAME.get(int(r[PF["team"]]), "T")
            team_code = 1 if team_str == "CT" else 0
            alive = 1 if float(r[PF["alive"]]) > 0.5 else 0
            px, py, pz = float(r[PF["pos"]]), float(r[PF["pos"] + 1]), float(r[PF["pos"] + 2])
            vx, vy, vz = float(r[PF["vel"]]), float(r[PF["vel"] + 1]), float(r[PF["vel"] + 2])
            yaw = float(r[PF["yaw"]])
            pitch = float(r[PF["pitch"]])
            duck = max(0.0, min(1.0, float(r[PF["duck"]])))
            hp = max(0, int(round(float(r[PF["health"]])))) if alive else 0
            armor = max(0, int(round(float(r[PF["armor"]])))) if alive else 0
            wid = map_weapon_id(int(r[PF["weapon"]]), team_str)
            clip = max(0, int(round(float(r[PF["clip"]])))) if alive else 0
            reserve = max(0, int(round(float(r[PF["reserve"]])))) if alive else 0
            reloading = float(r[PF["reloading"]]) > 0.5

            firing = False
            scoped = 0
            if buttons_all is not None and slot < len(buttons_all):
                firing = bool(float(buttons_all[slot, _IDX_FIRE]) >= 0.5)
                scoped = 1 if float(buttons_all[slot, _IDX_RIGHTCLICK]) >= 0.5 else 0

            flags = _CS2_FL_ONGROUND
            if duck > 0.5:
                flags |= _CS2_FL_DUCKING

            anim_phase = float(anim_phases[slot]) if anim_phases is not None and slot < len(anim_phases) else 0.0
            death_timer = float(death_timers[slot]) if death_timers is not None and slot < len(death_timers) else 0.0

            struct.pack_into("<fff", tpl, base + _OFF_P_POS, px, py, pz)
            struct.pack_into("<fff", tpl, base + _OFF_P_VEL, vx, vy, vz)
            struct.pack_into("<ff", tpl, base + _OFF_P_YAW, yaw, pitch)
            struct.pack_into("<f", tpl, base + _OFF_P_DUCK_AMOUNT, duck)
            struct.pack_into("<f", tpl, base + _OFF_P_RELOAD_TIMER, 1.0 if reloading else 0.0)
            struct.pack_into("<hh", tpl, base + _OFF_P_HP, hp, armor)
            tpl[base + _OFF_P_TEAM] = team_code
            tpl[base + _OFF_P_ALIVE] = alive
            tpl[base + _OFF_P_WEAPON_ID] = wid
            struct.pack_into("<hh", tpl, base + _OFF_P_CLIP, clip, reserve)
            tpl[base + _OFF_P_SCOPED] = scoped
            struct.pack_into("<H", tpl, base + _OFF_P_FLAGS, flags)
            tpl[base + _OFF_P_MUZZLE_TTL] = 2 if (alive and firing) else 0
            struct.pack_into("<fff", tpl, base + _OFF_P_ANIM_PHASE, anim_phase, death_timer, 0.0)

    def render_fastsim_povs(
        self,
        env: FastSimVecEnv,
        b: int,
        slots: Sequence[int],
        *,
        anim_phases: np.ndarray | None = None,
        death_timers: np.ndarray | None = None,
        buttons_all: np.ndarray | None = None,
        copy: bool = True,
    ) -> dict[int, np.ndarray]:
        """Render real 3D Metal first-person POVs for the given player `slots`.

        Returns `{slot: rgb_hwc_uint8}` with shape `(H, W, 3)`.
        """
        slot_list = [int(s) for s in slots]
        if not slot_list:
            return {}
        if len(slot_list) > self.cfg.max_views:
            raise ValueError(
                f"Requested {len(slot_list)} views, exceeds renderer max_views={self.cfg.max_views}"
            )

        with self._lock:
            self._pack_fastsim_env(
                env,
                b,
                anim_phases=anim_phases,
                death_timers=death_timers,
                buttons_all=buttons_all,
            )
            tpl = self._tpl
            mv = self._env_mv
            for view_idx, slot in enumerate(slot_list):
                off = view_idx * self.state_bytes
                mv[off : off + self.state_bytes] = tpl
                struct.pack_into("<i", mv, off + _OFF_ENV_CONTROLLED_IDX, slot)

            rc = self.lib.cs2_wm_render_into(self.handle, self._rgb_ptr, None, 0)
            if rc != 0:
                raise RuntimeError(f"cs2_wm_render_into failed: {self._err()}")

            out: dict[int, np.ndarray] = {}
            for view_idx, slot in enumerate(slot_list):
                frame = self._rgb_view[view_idx]
                out[slot] = frame.copy() if copy else frame
            return out

    def render_batch_ego_povs(
        self,
        env: FastSimVecEnv,
        ego_slots: Sequence[int],
        *,
        buttons_batch: np.ndarray | None = None,
        copy: bool = True,
    ) -> np.ndarray:
        """Render 1 ego POV per parallel environment in a single Metal GPU batch.

        Returns `(num_envs, H, W, 3)` uint8 RGB array.
        """
        n_envs = len(ego_slots)
        if n_envs > self.cfg.max_views:
            raise ValueError(
                f"Requested {n_envs} batch views, exceeds renderer max_views={self.cfg.max_views}"
            )
        with self._lock:
            mv = self._env_mv
            tpl = self._tpl
            for b_idx, slot in enumerate(ego_slots):
                btns_b = buttons_batch[b_idx] if buttons_batch is not None else None
                self._pack_fastsim_env(env, b_idx, buttons_all=btns_b)
                off = b_idx * self.state_bytes
                mv[off : off + self.state_bytes] = tpl
                struct.pack_into("<i", mv, off + _OFF_ENV_CONTROLLED_IDX, int(slot))

            rc = self.lib.cs2_wm_render_into(self.handle, self._rgb_ptr, None, 0)
            if rc != 0:
                raise RuntimeError(f"cs2_wm_render_into failed: {self._err()}")
            arr = self._rgb_view[:n_envs]
            return arr.copy() if copy else arr

    def close(self) -> None:
        with self._lock:
            if getattr(self, "handle", None):
                self.__dict__.pop("_rgb_view", None)
                self.__dict__.pop("_env_mv", None)
                if getattr(self, "_rgb_ptr", None):
                    self.lib.cs2_wm_free_shared(self.handle, self._rgb_ptr)
                    self._rgb_ptr = None
                self.lib.cs2_wm_destroy(self.handle)
                self.handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class AnimationTracker:
    """Tracks per-slot run-cycle `anim_phase` and post-death `death_timer` for smooth 3D character poses."""

    def __init__(self, n_players: int, dt: float = 1.0 / 16.0) -> None:
        self.n = n_players
        self.dt = dt
        self.anim_phase = np.zeros(n_players, dtype=np.float32)
        self.death_timer = np.zeros(n_players, dtype=np.float32)
        self._was_alive = np.ones(n_players, dtype=bool)

    def update(self, env: FastSimVecEnv, b: int = 0) -> None:
        for slot in range(self.n):
            r = env.players[b, slot]
            alive = bool(r[PF["alive"]] > 0.5)
            if alive:
                speed = math.hypot(float(r[PF["vel"]]), float(r[PF["vel"] + 1]))
                if speed > 15.0:
                    self.anim_phase[slot] = (self.anim_phase[slot] + (speed * self.dt) / _CS2_ANIM_STRIDE) % 1.0
                self.death_timer[slot] = 0.0
            else:
                if self._was_alive[slot]:
                    self.death_timer[slot] = 5.0
                elif self.death_timer[slot] > 0.0:
                    self.death_timer[slot] = max(0.0, self.death_timer[slot] - self.dt)
            self._was_alive[slot] = alive


# Process-wide renderer cache so multi-round benchmarks and the Web UI load Dust II only once.
_RENDERER_CACHE: dict[tuple[Any, ...], MetalPOVRenderer] = {}
_CACHE_LOCK = threading.Lock()


def get_metal_renderer(cfg: MetalRendererConfig | None = None) -> MetalPOVRenderer:
    """Return a cached `MetalPOVRenderer` for `cfg` (loading the 3.1GB Dust II assets only once)."""
    c = cfg or MetalRendererConfig()
    key = (c.lib_path, c.map_path, c.width, c.height, c.max_views, c.shadows, c.draw_players, c.draw_viewmodel)
    with _CACHE_LOCK:
        inst = _RENDERER_CACHE.get(key)
        if inst is None or inst.handle is None:
            inst = MetalPOVRenderer(c)
            _RENDERER_CACHE[key] = inst
        return inst
