"""Raw cs2.c env access for the fidelity checks (movement replay, recoil spray).

`RawCS2C` creates a cs2.c world model over `libcs2.so`, steps it through `cs2_wm_step_continuous_into`
(the same entry point `CS2CVecEnv` uses for RL, without rendering or observations), and exposes the
device-resident `CS2EnvState` array as a zero-copy torch uint8 view `[N, sizeof(CS2EnvState)]`, so the
controlled player's state can be read and overwritten between ticks.

The byte layout comes from `state_offsets.json`, produced by `state_offsets.c` compiled against the same
cs2.c headers; the constructor checks its struct size against `cs2_wm_env_state_bytes()`.
"""

from __future__ import annotations

import ctypes
import json
from pathlib import Path

import torch

# CS2PlayerState.flags bits (engine/types.h, game/math.cuh)
FL_ONGROUND = 1 << 0
FL_DUCKING = 1 << 1
FLI_JUMP_HELD = 1 << 8
# CS2Action.buttons bits
BTN_ATTACK, BTN_JUMP, BTN_DUCK, BTN_WALK = 1 << 0, 1 << 1, 1 << 2, 1 << 3
# cs2.c weapon ids
WPN_AK47, WPN_M4A4 = 4, 5

_DT = {"f32": (torch.float32, 4), "i32": (torch.int32, 4), "i16": (torch.int16, 2), "u16": (torch.int16, 2), "u8": (torch.uint8, 1)}


class _CAI:
    def __init__(self, ptr: int, nbytes: int) -> None:
        self.__cuda_array_interface__ = {"shape": (nbytes,), "typestr": "|u1", "data": (ptr, False), "version": 3}


class RawCS2C:
    def __init__(self, lib_path: str, map_path: str, offsets_path: str, n: int, mode: int = 3, seed: int = 0) -> None:
        self.n = n
        self.lib = lib = ctypes.CDLL(lib_path)
        vp, ci, cu32, cu64, cs = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_char_p
        lib.cs2_wm_create.restype = vp
        lib.cs2_wm_create.argtypes = [cs, ci, ci, ci, ci, ci, cu32]
        lib.cs2_wm_destroy.argtypes = [vp]
        lib.cs2_wm_step_continuous_into.argtypes = [vp, vp, ci, ci, vp, vp, vp, vp, vp, vp, cu64]
        lib.cs2_wm_env_states_ptr.restype = vp
        lib.cs2_wm_env_states_ptr.argtypes = [vp]
        lib.cs2_wm_env_state_bytes.restype = ci
        lib.cs2_wm_last_error.restype = cs
        self.off = json.loads(Path(offsets_path).read_text())
        nbytes = lib.cs2_wm_env_state_bytes()
        if nbytes != self.off["sizeof_env"]:
            raise RuntimeError(f"CS2EnvState size {nbytes} != offsets file {self.off['sizeof_env']}: rebuild state_offsets")
        torch.cuda.init()
        self.handle = lib.cs2_wm_create(map_path.encode(), n, 64, 64, 0, mode, seed)
        if not self.handle:
            raise RuntimeError(f"cs2_wm_create failed: {lib.cs2_wm_last_error()}")
        ptr = lib.cs2_wm_env_states_ptr(self.handle)
        self.state = torch.as_tensor(_CAI(ptr, n * nbytes), device="cuda").view(n, nbytes)
        torch.cuda.synchronize()

    def _span(self, name: str, kind: str, count: int, player: int) -> tuple[int, int, torch.dtype]:
        dt, sz = _DT[kind]
        if name.startswith("p."):
            o = self.off["e.players"] + player * self.off["sizeof_player"] + self.off[name]
        else:
            o = self.off[name]
        return o, o + sz * count, dt

    def get(self, name: str, kind: str = "f32", count: int = 1, player: int = 0) -> torch.Tensor:
        a, b, dt = self._span(name, kind, count, player)
        return self.state[:, a:b].contiguous().view(dt)  # [N, count]

    def set(self, name: str, values: torch.Tensor, kind: str = "f32", count: int = 1, player: int = 0) -> None:
        a, b, dt = self._span(name, kind, count, player)
        v = values.to(device="cuda", dtype=dt).reshape(self.n, count).contiguous()
        self.state[:, a:b] = v.view(torch.uint8)

    def step(self, actions: torch.Tensor, ticks: int = 1) -> None:
        a = actions.to("cuda", torch.float32).contiguous()
        assert a.shape == (self.n, 6)
        rc = self.lib.cs2_wm_step_continuous_into(self.handle, a.data_ptr(), ticks, 0, None, None, None, None, None, None,
                                                  int(torch.cuda.current_stream().cuda_stream))
        if rc != 0:
            raise RuntimeError(f"step returned {rc}: {self.lib.cs2_wm_last_error()}")

    def close(self) -> None:
        if self.handle:
            torch.cuda.synchronize()
            self.lib.cs2_wm_destroy(self.handle)
            self.handle = None
