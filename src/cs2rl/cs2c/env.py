"""Batched cs2.c environment for VisualActionPolicy (cs2.c pixel-RL track, stage 4).

Thin ctypes wrapper over cs2.c's zero-copy C API (`out/bin/libcs2.so`, `src/engine/cs2.h`). Buffers
are torch CUDA tensors handed to the library as device pointers on torch's current stream, so frames
never leave the GPU.

On macOS (`libcs2.dylib` from cs2.c-metal's `Makefile.metal lib`, API version 4) the library has no
device pointers: the sim runs on the CPU and the Metal renderer writes into unified-memory buffers from
`cs2_wm_alloc_shared`. Those are wrapped zero-copy as CPU tensors; with `device="mps"` each step's
outputs are copied to MPS (one copy, the frame batch dominates), with `device="cpu"` the shared views
themselves are returned. Every call there is synchronous, so outputs are valid on return.

Each `step` applies one policy decision for `ticks_per_step` 64 Hz ticks (4 -> our 16 Hz), then
renders RGB `[N, H, W, 3]` uint8 and returns the legal/privileged observation vectors, the built-in
reward and done flags (envs auto-reset). Render settings follow our live capture: 448 x 252,
horizontal FOV 106.26 deg at 16:9 (CS2's 90 deg 4:3 Hor+), no HUD (cs2.c draws none).

Note: `cs2_wm_load_config_yaml` replaces the whole render config, width and height included, so the
yaml this class writes always carries the same size it passed to `cs2_wm_create`.
"""

from __future__ import annotations

import ctypes
import math
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from cs2rl.live.scenarios import CombatScenario

LEGAL_OBS_DIM = 16
PRIV_OBS_DIM = 32
FOV_16_9 = 106.260205  # CS2_DEFAULT_FOV_16_9: 90 deg at 4:3, Hor+ to 16:9
# Mode-5 bot skill calibrated to our live easy (difficulty 0) bots on eval set v2.1 (2026-12-12, v2 on its
# deploy frame path: no JPEG; de_dust2, 384 episodes per setting): react 12-24 ticks, aim gain 0.35, aim noise
# x1, no grenades. v2 then dies 0.53 / kills 0.26 / deals 37 damage per episode in cs2.c vs 0.60 / 0.24 / 37
# live; wins 47% vs 19% (bot teammates in the multi-player scenarios).
LIVE_EASY_BOT_SKILL = (12, 24, 0.35, 1.0, False)
# Bank scenarios never trained on in cs2.c: the generalisation test of cs2.c-trained policies and the
# best-checkpoint criterion (coordinator, 2026-12-12; docs/cs2c_pixel_rl.md).
HELDOUT_SCENARIO_NAMES = (
    "dust2_a_long_duel_ct",
    "dust2_b_retake_3v3_ct",
    "dust2_b_tunnels_duel_ct",
    "dust2_mid_doors_duel_ct",
    "dust2_close_a_long_duel_t",
    "dust2_close_a_short_duel_t",
    "dust2_close_b_site_duel_t",
    "dust2_close_mid_xbox_duel_ct",
)


@dataclass(frozen=True)
class CS2CEnvConfig:
    lib_path: str
    map_path: str
    num_envs: int = 64
    width: int = 448
    height: int = 252
    mode: int = 0  # cs2.c match mode (types.h: 0 duel 1v1, 1 skirmish 2v2, 2 comp 5v5, 3 free roam, 4 full-map 1v1)
    ticks_per_step: int = 4
    seed: int = 0
    backend: str = "native"  # native | cuda_fast | optix
    fov_deg: float = FOV_16_9
    draw_players: bool = True
    draw_viewmodel: bool = True
    shadows: bool = False


def _bind(lib: ctypes.CDLL) -> None:
    vp, ci, cu32, cu64, cs = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_char_p
    lib.cs2_wm_create.restype = vp
    lib.cs2_wm_create.argtypes = [cs, ci, ci, ci, ci, ci, cu32]
    lib.cs2_wm_destroy.argtypes = [vp]
    lib.cs2_wm_reset.argtypes = [vp, cu32, cu64]
    lib.cs2_wm_load_config_yaml.argtypes = [vp, cs]
    lib.cs2_wm_set_render_flags.argtypes = [vp, ci, ci, ci]
    lib.cs2_wm_get_obs_into.argtypes = [vp, vp, vp, cu64]
    lib.cs2_wm_render_into.argtypes = [vp, vp, vp, cu64]
    lib.cs2_wm_step_continuous_into.argtypes = [vp, vp, ci, ci, vp, vp, vp, vp, vp, vp, cu64]
    lib.cs2_wm_last_error.restype = cs
    lib.cs2_wm_legal_obs_dim.restype = ci
    lib.cs2_wm_priv_obs_dim.restype = ci
    lib.cs2_wm_api_version.restype = ci
    lib.cs2_wm_env_state_bytes.restype = ci
    if hasattr(lib, "cs2_wm_set_scenarios"):  # rlGame patch 0003
        lib.cs2_wm_set_scenarios.argtypes = [vp, vp, vp, ci, ci, cu32, cu64]
        lib.cs2_wm_set_bot_skill.argtypes = [vp, ci, ci, ctypes.c_float, ctypes.c_float, ci]
    lib.cs2_wm_env_states_ptr.restype = vp
    lib.cs2_wm_env_states_ptr.argtypes = [vp]
    if hasattr(lib, "cs2_wm_alloc_shared"):  # macOS Metal build (unified memory)
        lib.cs2_wm_alloc_shared.restype = vp
        lib.cs2_wm_alloc_shared.argtypes = [vp, ctypes.c_size_t]
        lib.cs2_wm_free_shared.argtypes = [vp, vp]


def _cudart() -> ctypes.CDLL:
    """The CUDA runtime torch already loaded (for copying cs2.c's device-side env states)."""
    lib = ctypes.CDLL("libcudart.so.12")
    lib.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    lib.cudaMemcpy.restype = ctypes.c_int
    return lib


def scenario_table(scenarios: list[CombatScenario], ticks_per_step: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """cs2.c mode-5 spawn table from our live scenarios (patch 0003).

    Returns `spawns` float32 `[S, P, 6]` = team (0 T, 1 CT), x, y, z, yaw, pitch, with slot 0 the agent
    (its team's first spawn), then its teammates, then the enemies, each in listed order; and `meta`
    int32 `[S, 2]` = players, round length in 64 Hz ticks (`max_steps * ticks_per_step`).
    """
    p = max(len(sc.spawns) for sc in scenarios)
    spawns = np.zeros((len(scenarios), p, 6), dtype=np.float32)
    meta = np.zeros((len(scenarios), 2), dtype=np.int32)
    for i, sc in enumerate(scenarios):
        ego = next(k for k, sp in enumerate(sc.spawns) if sp.team == sc.ego_team)
        order = [sc.spawns[ego]] + [sp for k, sp in enumerate(sc.spawns) if k != ego and sp.team == sc.ego_team]
        order += [sp for sp in sc.spawns if sp.team != sc.ego_team]
        for k, sp in enumerate(order):
            spawns[i, k] = (1.0 if sp.team == "CT" else 0.0, *sp.pos, sp.yaw, sp.pitch)
        meta[i] = (len(order), int(sc.max_steps) * int(ticks_per_step))
    return spawns, meta


def mixed_scenario_table(bank: list[CombatScenario], npz: str | None, bank_frac: float) -> tuple[np.ndarray, np.ndarray]:
    """Mode-5 spawn table: the bank scenarios, plus the real-frame table of `npz` with the bank rows
    repeated so that about `bank_frac` of the resets (uniform over rows) draw a bank scenario."""
    spawns, meta = scenario_table(bank)
    if not npz:
        return spawns, meta
    d = np.load(npz)
    s2, m2 = d["spawns"].astype(np.float32), d["meta"].astype(np.int32)
    p = max(spawns.shape[1], s2.shape[1])
    pad = lambda a: np.pad(a, ((0, 0), (0, p - a.shape[1]), (0, 0)))  # noqa: E731
    k = max(1, round(bank_frac * len(m2) / ((1.0 - bank_frac) * len(meta))))
    return np.concatenate([np.tile(pad(spawns), (k, 1, 1)), pad(s2)]), np.concatenate([np.tile(meta, (k, 1)), m2])


def render_yaml(cfg: CS2CEnvConfig) -> str:
    """The config yaml applied after create (render section; same size as the create call)."""
    b = lambda v: "true" if v else "false"  # noqa: E731
    return (
        "render:\n"
        f"  backend: {cfg.backend}\n"
        f"  width: {cfg.width}\n"
        f"  height: {cfg.height}\n"
        f"  fov_deg: {cfg.fov_deg}\n"
        "  output_depth: false\n"
        f"  draw_viewmodel: {b(cfg.draw_viewmodel)}\n"
        f"  draw_players: {b(cfg.draw_players)}\n"
        f"  shadows: {b(cfg.shadows)}\n"
        "  aa_samples: 1\n"
    )


class CS2CVecEnv:
    def __init__(self, cfg: CS2CEnvConfig, device: torch.device | str = "cuda") -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.n = int(cfg.num_envs)
        self.lib = ctypes.CDLL(cfg.lib_path)
        _bind(self.lib)
        if self.lib.cs2_wm_legal_obs_dim() != LEGAL_OBS_DIM or self.lib.cs2_wm_priv_obs_dim() != PRIV_OBS_DIM:
            raise RuntimeError("cs2.c observation sizes changed; update LEGAL_OBS_DIM / PRIV_OBS_DIM")
        self.handle = self.lib.cs2_wm_create(
            cfg.map_path.encode(), self.n, cfg.width, cfg.height, int(cfg.shadows), int(cfg.mode), int(cfg.seed)
        )
        if not self.handle:
            raise RuntimeError(f"cs2_wm_create failed: {self._err()}")
        fd, ypath = tempfile.mkstemp(suffix=".yaml", prefix="cs2c_render_")
        with os.fdopen(fd, "w") as f:
            f.write(render_yaml(cfg))
        try:
            self._check(self.lib.cs2_wm_load_config_yaml(self.handle, ypath.encode()), "load_config_yaml")
        finally:
            Path(ypath).unlink(missing_ok=True)
        self.lib.cs2_wm_set_render_flags(self.handle, int(cfg.draw_viewmodel), int(cfg.draw_players), int(cfg.shadows))
        # Unified memory (macOS Metal build): library buffers are CPU tensors, outputs go to self.device per step.
        self.shared = sys.platform == "darwin" and hasattr(self.lib, "cs2_wm_alloc_shared")
        if self.shared:
            if self.device.type not in ("cpu", "mps"):
                raise ValueError(f"the Metal libcs2 runs with device cpu or mps, not {self.device}")
            self._shared_ptrs: list[int] = []
            alloc = self._alloc_shared
            self.actions = alloc((self.n, 6), torch.float32)
        else:
            dev = self.device
            alloc = lambda shape, dtype: torch.zeros(shape, dtype=dtype, device=dev)  # noqa: E731
        self.rgb = alloc((self.n, cfg.height, cfg.width, 3), torch.uint8)
        self.legal = alloc((self.n, LEGAL_OBS_DIM), torch.float32)
        self.priv = alloc((self.n, PRIV_OBS_DIM), torch.float32)
        self.reward = alloc((self.n,), torch.float32)
        self.done = alloc((self.n,), torch.uint8)

    def _alloc_shared(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        """Zero-filled `cs2_wm_alloc_shared` buffer as a zero-copy CPU tensor (lives until `close`)."""
        nbytes = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
        ptr = self.lib.cs2_wm_alloc_shared(self.handle, nbytes)
        if not ptr:
            raise RuntimeError(f"cs2_wm_alloc_shared({nbytes}) failed: {self._err()}")
        self._shared_ptrs.append(ptr)
        return torch.frombuffer((ctypes.c_uint8 * nbytes).from_address(ptr), dtype=dtype).view(shape)

    def _out(self, **bufs: torch.Tensor) -> dict[str, torch.Tensor]:
        """Step outputs on self.device (shared views on cpu; one copy each to mps)."""
        if not self.shared or self.device.type == "cpu":
            return bufs
        return {k: v.to(self.device) for k, v in bufs.items()}

    def _err(self) -> str:
        e = self.lib.cs2_wm_last_error()
        return e.decode(errors="replace") if e else "unknown error"

    def _check(self, rc: int, what: str) -> None:
        if rc != 0:
            raise RuntimeError(f"cs2_wm_{what} returned {rc}: {self._err()}")

    def _stream(self) -> int:
        if self.shared:
            return 0  # ignored by the Metal build: every call commits and waits
        return int(torch.cuda.current_stream(self.device).cuda_stream)

    def reset(self, seed: int | None = None) -> dict[str, torch.Tensor]:
        s = self._stream()
        self._check(self.lib.cs2_wm_reset(self.handle, int(self.cfg.seed if seed is None else seed), s), "reset")
        self._check(self.lib.cs2_wm_get_obs_into(self.handle, self.legal.data_ptr(), self.priv.data_ptr(), s), "get_obs_into")
        self._check(self.lib.cs2_wm_render_into(self.handle, self.rgb.data_ptr(), None, s), "render_into")
        return self._out(rgb=self.rgb, legal=self.legal, priv=self.priv)

    def step(self, actions: torch.Tensor, *, auto_reset: bool = True) -> dict[str, torch.Tensor]:
        """Apply float32 `[N, 6]` actions on the device; the returned tensors are reused each step.

        With `auto_reset=False` finished envs stay done (reward 0) until `reset`, so their final
        state can be read with `read_states` (evaluation in waves).
        """
        if actions.shape != (self.n, 6):
            raise ValueError(f"actions must be [{self.n}, 6], got {tuple(actions.shape)}")
        if self.shared:
            a = self.actions
            a.copy_(actions)  # the CPU sim reads them from unified memory
        else:
            a = actions.to(self.device, torch.float32).contiguous()
        rc = self.lib.cs2_wm_step_continuous_into(
            self.handle, a.data_ptr(), int(self.cfg.ticks_per_step), int(auto_reset),
            self.rgb.data_ptr(), None, self.legal.data_ptr(), self.priv.data_ptr(),
            self.reward.data_ptr(), self.done.data_ptr(), self._stream(),
        )  # fmt: skip
        self._check(rc, "step_continuous_into")
        return self._out(rgb=self.rgb, legal=self.legal, priv=self.priv, reward=self.reward, done=self.done)

    def set_scenarios(
        self,
        scenarios: list[CombatScenario],
        seed: int = 0,
        bot_skill: tuple[int, int, float, float, bool] = LIVE_EASY_BOT_SKILL,
    ) -> None:
        """Switch every env to cs2.c mode 5 with these scenarios and bot skill (patch 0003) and reset them."""
        self.set_scenario_table(*scenario_table(scenarios, self.cfg.ticks_per_step), seed=seed, bot_skill=bot_skill)

    def set_scenario_table(
        self,
        spawns: np.ndarray,
        meta: np.ndarray,
        seed: int = 0,
        bot_skill: tuple[int, int, float, float, bool] = LIVE_EASY_BOT_SKILL,
    ) -> None:
        """`set_scenarios` from a raw spawn table (`scenario_table`'s layout; each reset draws a row uniformly)."""
        if not hasattr(self.lib, "cs2_wm_set_scenarios"):
            raise RuntimeError("this libcs2 build has no cs2_wm_set_scenarios (needs patches/cs2c/0003)")
        self.set_bot_skill(*bot_skill)
        spawns = np.ascontiguousarray(spawns, dtype=np.float32)
        meta = np.ascontiguousarray(meta, dtype=np.int32)
        rc = self.lib.cs2_wm_set_scenarios(self.handle, spawns.ctypes.data, meta.ctypes.data, spawns.shape[0],
                                           spawns.shape[1], int(seed), self._stream())  # fmt: skip
        self._check(rc, "set_scenarios")

    def set_bot_skill(self, react_min: int, react_max: int, aim_gain: float, jitter_scale: float, grenades: bool) -> None:
        """Mode-5 bot skill (patch 0003), from the next reset: reaction ticks in [react_min, react_max],
        aim gain per tick (upstream 0.35), aim-noise scale (upstream 1), grenades on/off."""
        rc = self.lib.cs2_wm_set_bot_skill(self.handle, int(react_min), int(react_max), float(aim_gain),
                                           float(jitter_scale), int(bool(grenades)))  # fmt: skip
        self._check(rc, "set_bot_skill")

    def read_states(self) -> bytes:
        """Raw `CS2EnvState` array (`num_envs * cs2_wm_env_state_bytes()` bytes), copied to the host."""
        n_bytes = self.n * int(self.lib.cs2_wm_env_state_bytes())
        ptr = self.lib.cs2_wm_env_states_ptr(self.handle)
        if self.shared:  # env states live in CPU-visible unified memory
            return ctypes.string_at(ptr, n_bytes)
        torch.cuda.synchronize(self.device)
        buf = ctypes.create_string_buffer(n_bytes)
        rc = _cudart().cudaMemcpy(buf, ctypes.c_void_p(ptr), ctypes.c_size_t(n_bytes), 2)  # device -> host
        if rc != 0:
            raise RuntimeError(f"cudaMemcpy of env states failed ({rc})")
        return buf.raw

    def close(self) -> None:
        if self.handle:
            if getattr(self, "shared", False):
                # drop the zero-copy views before their memory goes
                for k in ("actions", "rgb", "legal", "priv", "reward", "done"):
                    self.__dict__.pop(k, None)
                for ptr in self._shared_ptrs:
                    self.lib.cs2_wm_free_shared(self.handle, ptr)
                self._shared_ptrs.clear()
            self.lib.cs2_wm_destroy(self.handle)
            self.handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
