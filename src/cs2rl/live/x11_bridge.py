"""Headless Linux X11 MIT-SHM screen capture and XTest/uinput action bridge for CS2."""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import socket
import struct
import time
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from PIL import Image

from cs2rl.data.schema import BUTTON_NAMES, NUM_BUTTONS
from cs2rl.models.action_space import CANONICAL_WEAPON_IDS

# Default CS2 key bindings for the 12 canonical buttons (matching BUTTON_NAMES order).
BUTTON_TO_X11_KEYSYM: dict[str, str] = {
    "forward": "w",
    "back": "s",
    "left": "a",
    "right": "d",
    "jump": "space",
    "duck": "Control_L",
    "walk": "Shift_L",
    "reload": "r",
    "inspect": "f",
    "use": "e",
}
BUTTON_TO_X11_MOUSE: dict[str, int] = {
    "fire": 1,  # Left mouse button
    "rightclick": 3,  # Right mouse button
}

# Weapon ID -> CS2 slot keystroke (with utility direct binds in autoexec.cfg).
_PRIMARY_IDS = frozenset(
    {7, 16, 60, 9, 10, 13, 8, 39, 17, 34, 33, 23, 24, 19, 26, 40, 25, 27, 29, 35, 28, 14}
)
_PISTOL_IDS = frozenset({1, 4, 61, 32, 36, 30, 3, 2, 63, 64})
_KNIFE_IDS = frozenset({31, 42, 59})


def weapon_class_to_key(weapon_class: int) -> str | None:
    """Map an `ActionSpace` weapon class index to a CS2 key symbol (None for no-op)."""
    cls_idx = int(weapon_class)
    if cls_idx <= 0 or cls_idx >= len(CANONICAL_WEAPON_IDS):
        return None
    wid = CANONICAL_WEAPON_IDS[cls_idx]
    if wid in _PRIMARY_IDS:
        return "1"
    if wid in _PISTOL_IDS:
        return "2"
    if wid in _KNIFE_IDS or (500 <= wid <= 530):
        return "3"
    if wid == 49:  # c4
        return "5"
    if wid == 43:  # flashbang
        return "6"
    if wid == 44:  # hegrenade
        return "7"
    if wid == 45:  # smokegrenade
        return "8"
    if wid in (46, 48):  # molotov / incgrenade
        return "9"
    if wid == 47:  # decoy
        return "0"
    return None


@dataclass(frozen=True)
class X11BridgeConfig:
    """Configuration for headless X11 MIT-SHM capture and XTest/uinput injection."""

    display: str = ":0"
    xauthority: str | None = None
    window_title_substr: str = "Counter-Strike 2"
    target_width: int = 448
    target_height: int = 252
    capture_width: int | None = None
    capture_height: int | None = None
    sensitivity: float = 1.0
    m_yaw: float = 0.022
    m_pitch: float = 0.022
    use_uinput_mouse: bool = False
    focus_window_on_reset: bool = True
    # Downscale filter when the client renders larger than the target: "bilinear" or "box" (area).
    capture_resample: str = "bilinear"


class ClientBridge(Protocol):
    """Abstract client capture + input injection interface (implemented by X11 and Mock bridges)."""

    def capture_rgb(self) -> np.ndarray: ...

    def apply_action(
        self,
        *,
        delta_pitch: float,
        delta_yaw: float,
        buttons: np.ndarray,
        weapon_class: int = 0,
    ) -> None: ...

    def release_all_inputs(self) -> None: ...

    def close(self) -> None: ...


def send_client_console_command(
    vcon_port: int, command: str, *, timeout: float = 1.5, linger_sec: float = 1.0
) -> None:
    """Send one console command to a CS2 client started with `-vconport <vcon_port>`.

    The client streams console output at us; closing with that unread resets the connection
    and the command is lost, so keep reading for `linger_sec` before closing.
    """
    payload = command.encode("utf-8") + b"\x00"
    packet = struct.pack(">4sIHH", b"CMND", 0x00D40000, 12 + len(payload), 0) + payload
    with socket.create_connection(("127.0.0.1", int(vcon_port)), timeout=timeout) as sock:
        sock.sendall(packet)
        sock.settimeout(0.2)
        deadline = time.monotonic() + linger_sec
        while time.monotonic() < deadline:
            try:
                if not sock.recv(65536):
                    break
            except TimeoutError:
                continue


class MockClientBridge:
    """Deterministic in-memory mock bridge for unit tests on macOS or headless CI."""

    def __init__(self, height: int = 252, width: int = 448) -> None:
        self.height = int(height)
        self.width = int(width)
        self.step_count = 0
        self.applied_actions: list[dict[str, Any]] = []
        self.released = False

    def capture_rgb(self) -> np.ndarray:
        self.step_count += 1
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        frame[:, :, 0] = (self.step_count * 7) % 255
        frame[:, :, 1] = 64
        frame[:, :, 2] = 128
        return frame

    def apply_action(
        self,
        *,
        delta_pitch: float,
        delta_yaw: float,
        buttons: np.ndarray,
        weapon_class: int = 0,
    ) -> None:
        self.applied_actions.append(
            {
                "delta_pitch": float(delta_pitch),
                "delta_yaw": float(delta_yaw),
                "buttons": np.asarray(buttons, dtype=np.float32).copy(),
                "weapon_class": int(weapon_class),
            }
        )

    def release_all_inputs(self) -> None:
        self.released = True

    def close(self) -> None:
        self.release_all_inputs()


# --- Low-level ctypes structs for X11 MIT-SHM + XTest ---


class _XShmSegmentInfo(ctypes.Structure):
    _fields_ = [
        ("shmseg", ctypes.c_ulong),
        ("shmid", ctypes.c_int),
        ("shmaddr", ctypes.c_void_p),
        ("readOnly", ctypes.c_int),
    ]


class _XImage(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_int),
        ("height", ctypes.c_int),
        ("xoffset", ctypes.c_int),
        ("format", ctypes.c_int),
        ("data", ctypes.c_void_p),
        ("byte_order", ctypes.c_int),
        ("bitmap_unit", ctypes.c_int),
        ("bitmap_bit_order", ctypes.c_int),
        ("bitmap_pad", ctypes.c_int),
        ("depth", ctypes.c_int),
        ("bytes_per_line", ctypes.c_int),
        ("bits_per_pixel", ctypes.c_int),
        ("red_mask", ctypes.c_ulong),
        ("green_mask", ctypes.c_ulong),
        ("blue_mask", ctypes.c_ulong),
    ]


class _XWindowAttributes(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_int),
        ("y", ctypes.c_int),
        ("width", ctypes.c_int),
        ("height", ctypes.c_int),
        ("border_width", ctypes.c_int),
        ("depth", ctypes.c_int),
        ("visual", ctypes.c_void_p),
        ("root", ctypes.c_ulong),
        ("c_class", ctypes.c_int),
        ("bit_gravity", ctypes.c_int),
        ("win_gravity", ctypes.c_int),
        ("backing_store", ctypes.c_int),
        ("backing_planes", ctypes.c_ulong),
        ("backing_pixel", ctypes.c_ulong),
        ("save_under", ctypes.c_int),
        ("colormap", ctypes.c_ulong),
        ("map_installed", ctypes.c_int),
        ("map_state", ctypes.c_int),
        ("all_event_masks", ctypes.c_long),
        ("your_event_mask", ctypes.c_long),
        ("do_not_propagate_mask", ctypes.c_long),
        ("override_redirect", ctypes.c_int),
        ("screen", ctypes.c_void_p),
    ]


class _UInputRelativeMouse:
    """Optional Linux `/dev/uinput` virtual mouse for kernel-level EV_REL injection."""

    UI_SET_EVBIT = 0x40045564
    UI_SET_KEYBIT = 0x40045565
    UI_SET_RELBIT = 0x40045566
    UI_DEV_CREATE = 0x5501
    UI_DEV_DESTROY = 0x5502
    EV_SYN = 0x00
    EV_KEY = 0x01
    EV_REL = 0x02
    SYN_REPORT = 0x00
    REL_X = 0x00
    REL_Y = 0x01
    BTN_LEFT = 0x110
    BTN_RIGHT = 0x111
    BUS_USB = 0x03

    def __init__(self) -> None:
        import fcntl

        self._fcntl = fcntl
        self._fd = os.open("/dev/uinput", os.O_WRONLY | os.O_NONBLOCK)
        fcntl.ioctl(self._fd, self.UI_SET_EVBIT, self.EV_REL)
        fcntl.ioctl(self._fd, self.UI_SET_RELBIT, self.REL_X)
        fcntl.ioctl(self._fd, self.UI_SET_RELBIT, self.REL_Y)
        fcntl.ioctl(self._fd, self.UI_SET_EVBIT, self.EV_KEY)
        fcntl.ioctl(self._fd, self.UI_SET_KEYBIT, self.BTN_LEFT)
        fcntl.ioctl(self._fd, self.UI_SET_KEYBIT, self.BTN_RIGHT)

        # struct uinput_user_dev (80s + 4H + 4i + 4*64*i = 1116 bytes on x86_64)
        name = b"cs2rl-virtual-mouse".ljust(80, b"\x00")
        header = struct.pack("80sHHHH", name, self.BUS_USB, 0x1234, 0x5678, 1)
        body = b"\x00" * (4 + 4 * 64 * 4)
        os.write(self._fd, header + body)
        fcntl.ioctl(self._fd, self.UI_DEV_CREATE)
        time.sleep(0.05)

    def _emit(self, ev_type: int, code: int, value: int) -> None:
        now = time.time()
        sec = int(now)
        usec = int((now - sec) * 1_000_000)
        os.write(self._fd, struct.pack("llHHi", sec, usec, ev_type, code, int(value)))

    def move_rel(self, dx: int, dy: int) -> None:
        if dx != 0:
            self._emit(self.EV_REL, self.REL_X, dx)
        if dy != 0:
            self._emit(self.EV_REL, self.REL_Y, dy)
        if dx != 0 or dy != 0:
            self._emit(self.EV_SYN, self.SYN_REPORT, 0)

    def set_button(self, btn_code: int, pressed: bool) -> None:
        self._emit(self.EV_KEY, btn_code, 1 if pressed else 0)
        self._emit(self.EV_SYN, self.SYN_REPORT, 0)

    def close(self) -> None:
        if self._fd >= 0:
            try:
                self._fcntl.ioctl(self._fd, self.UI_DEV_DESTROY)
            except OSError:
                pass
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = -1


class X11ClientBridge:
    """Fast Linux X11 MIT-SHM frame grabber (16+ Hz) + XTest/uinput input injector."""

    ZPIXMAP = 2
    IPC_PRIVATE = 0
    IPC_CREAT = 0o1000
    IPC_RMID = 0

    def __init__(self, config: X11BridgeConfig | None = None) -> None:
        self.cfg = config or X11BridgeConfig()
        if self.cfg.xauthority:
            os.environ["XAUTHORITY"] = self.cfg.xauthority
        os.environ["DISPLAY"] = self.cfg.display

        self._libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno=True)
        self._x11 = ctypes.CDLL(ctypes.util.find_library("X11") or "libX11.so.6")
        self._xext = ctypes.CDLL(ctypes.util.find_library("Xext") or "libXext.so.6")
        self._xtst = ctypes.CDLL(ctypes.util.find_library("Xtst") or "libXtst.so.6")
        self._configure_ctypes()

        self._dpy = self._x11.XOpenDisplay(self.cfg.display.encode("utf-8"))
        if not self._dpy:
            raise RuntimeError(f"Failed to open X11 display {self.cfg.display!r}")

        self._screen = self._x11.XDefaultScreen(self._dpy)
        self._root = self._x11.XDefaultRootWindow(self._dpy)
        self._target_win: int = self._root

        self._shminfo = _XShmSegmentInfo()
        self._ximg_ptr: ctypes.POINTER(_XImage) | None = None
        self._shm_attached = False
        self._cap_w = 0
        self._cap_h = 0
        self._shm_buf: np.ndarray | None = None

        self._held_keys: set[int] = set()
        self._held_mouse: set[int] = set()
        self._rem_dx = 0.0
        self._rem_dy = 0.0
        self._uinput: _UInputRelativeMouse | None = None
        if self.cfg.use_uinput_mouse:
            self._uinput = _UInputRelativeMouse()

        self._keycodes: dict[str, int] = {}
        for name, sym in BUTTON_TO_X11_KEYSYM.items():
            kc = self._keysym_to_keycode(sym)
            if kc > 0:
                self._keycodes[name] = kc

        self._weapon_keycodes: dict[str, int] = {}
        for key in ("1", "2", "3", "4", "5", "6", "7", "8", "9", "0"):
            kc = self._keysym_to_keycode(key)
            if kc > 0:
                self._weapon_keycodes[key] = kc

        self.refresh_window()

    def _configure_ctypes(self) -> None:
        self._libc.shmget.argtypes = [ctypes.c_int, ctypes.c_size_t, ctypes.c_int]
        self._libc.shmget.restype = ctypes.c_int
        self._libc.shmat.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
        self._libc.shmat.restype = ctypes.c_void_p
        self._libc.shmdt.argtypes = [ctypes.c_void_p]
        self._libc.shmdt.restype = ctypes.c_int
        self._libc.shmctl.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        self._libc.shmctl.restype = ctypes.c_int

        self._x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
        self._x11.XOpenDisplay.restype = ctypes.c_void_p
        self._x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
        self._x11.XDefaultScreen.argtypes = [ctypes.c_void_p]
        self._x11.XDefaultScreen.restype = ctypes.c_int
        self._x11.XDefaultRootWindow.argtypes = [ctypes.c_void_p]
        self._x11.XDefaultRootWindow.restype = ctypes.c_ulong
        self._x11.XDefaultVisual.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self._x11.XDefaultVisual.restype = ctypes.c_void_p
        self._x11.XDefaultDepth.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self._x11.XDefaultDepth.restype = ctypes.c_int
        self._x11.XGetWindowAttributes.argtypes = [
            ctypes.c_void_p,
            ctypes.c_ulong,
            ctypes.POINTER(_XWindowAttributes),
        ]
        self._x11.XGetWindowAttributes.restype = ctypes.c_int
        self._x11.XQueryTree.argtypes = [
            ctypes.c_void_p,
            ctypes.c_ulong,
            ctypes.POINTER(ctypes.c_ulong),
            ctypes.POINTER(ctypes.c_ulong),
            ctypes.POINTER(ctypes.POINTER(ctypes.c_ulong)),
            ctypes.POINTER(ctypes.c_uint),
        ]
        self._x11.XQueryTree.restype = ctypes.c_int
        self._x11.XFetchName.argtypes = [
            ctypes.c_void_p,
            ctypes.c_ulong,
            ctypes.POINTER(ctypes.c_char_p),
        ]
        self._x11.XFetchName.restype = ctypes.c_int
        self._x11.XFree.argtypes = [ctypes.c_void_p]
        self._x11.XStringToKeysym.argtypes = [ctypes.c_char_p]
        self._x11.XStringToKeysym.restype = ctypes.c_ulong
        self._x11.XKeysymToKeycode.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        self._x11.XKeysymToKeycode.restype = ctypes.c_uint
        self._x11.XSetInputFocus.argtypes = [
            ctypes.c_void_p,
            ctypes.c_ulong,
            ctypes.c_int,
            ctypes.c_ulong,
        ]
        self._x11.XRaiseWindow.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        self._x11.XFlush.argtypes = [ctypes.c_void_p]
        self._x11.XSync.argtypes = [ctypes.c_void_p, ctypes.c_int]

        self._xext.XShmCreateImage.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.POINTER(_XShmSegmentInfo),
            ctypes.c_uint,
            ctypes.c_uint,
        ]
        self._xext.XShmCreateImage.restype = ctypes.POINTER(_XImage)
        self._xext.XShmAttach.argtypes = [ctypes.c_void_p, ctypes.POINTER(_XShmSegmentInfo)]
        self._xext.XShmAttach.restype = ctypes.c_int
        self._xext.XShmDetach.argtypes = [ctypes.c_void_p, ctypes.POINTER(_XShmSegmentInfo)]
        self._xext.XShmDetach.restype = ctypes.c_int
        self._xext.XShmGetImage.argtypes = [
            ctypes.c_void_p,
            ctypes.c_ulong,
            ctypes.POINTER(_XImage),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_ulong,
        ]
        self._xext.XShmGetImage.restype = ctypes.c_int

        self._xtst.XTestFakeKeyEvent.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_int,
            ctypes.c_ulong,
        ]
        self._xtst.XTestFakeButtonEvent.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_int,
            ctypes.c_ulong,
        ]
        self._xtst.XTestFakeRelativeMotionEvent.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_ulong,
        ]

    def _keysym_to_keycode(self, sym: str) -> int:
        ks = self._x11.XStringToKeysym(sym.encode("utf-8"))
        if ks == 0:
            return 0
        return int(self._x11.XKeysymToKeycode(self._dpy, ks))

    def _find_window_recursive(self, win: int, substr_lower: str) -> int | None:
        name_ptr = ctypes.c_char_p()
        if self._x11.XFetchName(self._dpy, win, ctypes.byref(name_ptr)) and name_ptr.value:
            title = name_ptr.value.decode("utf-8", errors="ignore")
            self._x11.XFree(name_ptr)
            if substr_lower in title.lower():
                attrs = _XWindowAttributes()
                if (
                    self._x11.XGetWindowAttributes(self._dpy, win, ctypes.byref(attrs))
                    and attrs.map_state == 2
                    and attrs.width >= 100
                    and attrs.height >= 100
                ):
                    return win

        root_ret = ctypes.c_ulong()
        parent_ret = ctypes.c_ulong()
        children_ptr = ctypes.POINTER(ctypes.c_ulong)()
        n_children = ctypes.c_uint()
        if not self._x11.XQueryTree(
            self._dpy,
            win,
            ctypes.byref(root_ret),
            ctypes.byref(parent_ret),
            ctypes.byref(children_ptr),
            ctypes.byref(n_children),
        ):
            return None

        found: int | None = None
        try:
            for i in range(n_children.value):
                found = self._find_window_recursive(int(children_ptr[i]), substr_lower)
                if found is not None:
                    break
        finally:
            if children_ptr:
                self._x11.XFree(children_ptr)
        return found

    def refresh_window(self) -> int:
        """Locate the CS2 X11 window (falling back to root window) and allocate MIT-SHM."""
        win = self._find_window_recursive(self._root, self.cfg.window_title_substr.lower())
        self._target_win = win if win is not None else self._root

        attrs = _XWindowAttributes()
        if not self._x11.XGetWindowAttributes(self._dpy, self._target_win, ctypes.byref(attrs)):
            raise RuntimeError("XGetWindowAttributes failed")

        cap_w = int(self.cfg.capture_width or attrs.width)
        cap_h = int(self.cfg.capture_height or attrs.height)
        cap_w = min(cap_w, max(1, attrs.width))
        cap_h = min(cap_h, max(1, attrs.height))

        if cap_w != self._cap_w or cap_h != self._cap_h or not self._shm_attached:
            self._allocate_shm(cap_w, cap_h)

        if self.cfg.focus_window_on_reset and self._target_win != self._root:
            self._x11.XRaiseWindow(self._dpy, self._target_win)
            self._x11.XSetInputFocus(self._dpy, self._target_win, 1, 0)
            self._x11.XFlush(self._dpy)

        return self._target_win

    def _free_shm(self) -> None:
        if self._shm_attached and self._dpy:
            self._xext.XShmDetach(self._dpy, ctypes.byref(self._shminfo))
            self._shm_attached = False
        if self._shminfo.shmaddr:
            self._libc.shmdt(self._shminfo.shmaddr)
            self._shminfo.shmaddr = None
        if self._ximg_ptr:
            self._x11.XFree(self._ximg_ptr)
            self._ximg_ptr = None
        self._shm_buf = None

    def _allocate_shm(self, width: int, height: int) -> None:
        self._free_shm()
        visual = self._x11.XDefaultVisual(self._dpy, self._screen)
        depth = self._x11.XDefaultDepth(self._dpy, self._screen)

        self._shminfo = _XShmSegmentInfo()
        ximg = self._xext.XShmCreateImage(
            self._dpy,
            visual,
            depth,
            self.ZPIXMAP,
            None,
            ctypes.byref(self._shminfo),
            width,
            height,
        )
        if not ximg:
            raise RuntimeError("XShmCreateImage failed")

        size = int(ximg.contents.bytes_per_line) * int(ximg.contents.height)
        shmid = self._libc.shmget(self.IPC_PRIVATE, size, self.IPC_CREAT | 0o600)
        if shmid < 0:
            raise RuntimeError(f"shmget failed (errno={ctypes.get_errno()})")

        addr = self._libc.shmat(shmid, None, 0)
        if not addr or addr == ctypes.c_void_p(-1).value:
            self._libc.shmctl(shmid, self.IPC_RMID, None)
            raise RuntimeError("shmat failed")

        self._shminfo.shmid = shmid
        self._shminfo.shmaddr = addr
        self._shminfo.readOnly = 0
        ximg.contents.data = addr

        if not self._xext.XShmAttach(self._dpy, ctypes.byref(self._shminfo)):
            self._libc.shmdt(addr)
            self._libc.shmctl(shmid, self.IPC_RMID, None)
            raise RuntimeError("XShmAttach failed")

        # Mark SHM segment for auto-cleanup once detached.
        self._libc.shmctl(shmid, self.IPC_RMID, None)
        self._x11.XSync(self._dpy, 0)

        self._ximg_ptr = ximg
        self._shm_attached = True
        self._cap_w = width
        self._cap_h = height
        bpp = int(ximg.contents.bits_per_pixel) // 8
        stride = int(ximg.contents.bytes_per_line)
        buf_type = ctypes.c_uint8 * size
        raw_arr = np.ctypeslib.as_array(buf_type.from_address(addr))
        self._shm_buf = raw_arr.reshape(height, stride)[:, : width * bpp].reshape(height, width, bpp)

    def capture_rgb(self) -> np.ndarray:
        """Capture current CS2 frame via MIT-SHM and return `(target_h, target_w, 3)` uint8 RGB."""
        if not self._shm_attached or self._ximg_ptr is None or self._shm_buf is None:
            self.refresh_window()
        assert self._ximg_ptr is not None and self._shm_buf is not None

        ok = self._xext.XShmGetImage(
            self._dpy, self._target_win, self._ximg_ptr, 0, 0, 0xFFFFFFFF
        )
        if not ok:
            self.refresh_window()
            ok = self._xext.XShmGetImage(
                self._dpy, self._target_win, self._ximg_ptr, 0, 0, 0xFFFFFFFF
            )
            if not ok:
                raise RuntimeError("XShmGetImage failed")

        # X11 24/32-bit ZPixmap is BGRX in little-endian memory -> slice RGB.
        rgb = np.ascontiguousarray(self._shm_buf[:, :, 2::-1])
        if (rgb.shape[0], rgb.shape[1]) != (self.cfg.target_height, self.cfg.target_width):
            pil = Image.fromarray(rgb, mode="RGB").resize(
                (self.cfg.target_width, self.cfg.target_height),
                resample=(
                    Image.Resampling.BOX
                    if self.cfg.capture_resample == "box"
                    else Image.Resampling.BILINEAR
                ),
            )
            rgb = np.asarray(pil, dtype=np.uint8)
        return rgb

    def apply_action(
        self,
        *,
        delta_pitch: float,
        delta_yaw: float,
        buttons: np.ndarray,
        weapon_class: int = 0,
    ) -> None:
        """Inject relative mouse deltas, 12 canonical buttons, and optional weapon switch."""
        btn_arr = np.asarray(buttons, dtype=np.float32).reshape(NUM_BUTTONS)

        # Convert degrees -> raw mouse counts using Source engine scaling (accumulating sub-pixel remainder).
        # Source engine: +dx turns right (negative yaw delta), +dy looks down (positive pitch delta).
        yaw_scale = max(1e-6, self.cfg.sensitivity * self.cfg.m_yaw)
        pitch_scale = max(1e-6, self.cfg.sensitivity * self.cfg.m_pitch)
        dx_f = (-float(delta_yaw) / yaw_scale) + self._rem_dx
        dy_f = (float(delta_pitch) / pitch_scale) + self._rem_dy
        dx = int(round(dx_f))
        dy = int(round(dy_f))
        self._rem_dx = dx_f - dx
        self._rem_dy = dy_f - dy

        if dx != 0 or dy != 0:
            if self._uinput is not None:
                self._uinput.move_rel(dx, dy)
            else:
                self._xtst.XTestFakeRelativeMotionEvent(self._dpy, dx, dy, 0)

        for idx, bname in enumerate(BUTTON_NAMES):
            pressed = bool(btn_arr[idx] >= 0.5)
            if bname in BUTTON_TO_X11_MOUSE:
                m_btn = BUTTON_TO_X11_MOUSE[bname]
                currently_held = m_btn in self._held_mouse
                if pressed and not currently_held:
                    self._set_mouse_button(m_btn, True)
                    self._held_mouse.add(m_btn)
                elif not pressed and currently_held:
                    self._set_mouse_button(m_btn, False)
                    self._held_mouse.discard(m_btn)
            elif bname in self._keycodes:
                kc = self._keycodes[bname]
                currently_held = kc in self._held_keys
                if pressed and not currently_held:
                    self._xtst.XTestFakeKeyEvent(self._dpy, kc, 1, 0)
                    self._held_keys.add(kc)
                elif not pressed and currently_held:
                    self._xtst.XTestFakeKeyEvent(self._dpy, kc, 0, 0)
                    self._held_keys.discard(kc)

        w_key = weapon_class_to_key(weapon_class)
        if w_key is not None and w_key in self._weapon_keycodes:
            wkc = self._weapon_keycodes[w_key]
            self._xtst.XTestFakeKeyEvent(self._dpy, wkc, 1, 0)
            self._xtst.XTestFakeKeyEvent(self._dpy, wkc, 0, 0)

        self._x11.XFlush(self._dpy)

    def _set_mouse_button(self, x11_btn: int, pressed: bool) -> None:
        if self._uinput is not None:
            code = (
                _UInputRelativeMouse.BTN_LEFT
                if x11_btn == 1
                else _UInputRelativeMouse.BTN_RIGHT
            )
            self._uinput.set_button(code, pressed)
        else:
            self._xtst.XTestFakeButtonEvent(self._dpy, x11_btn, 1 if pressed else 0, 0)

    def release_all_inputs(self) -> None:
        """Release every currently held keyboard key and mouse button."""
        for kc in list(self._held_keys):
            self._xtst.XTestFakeKeyEvent(self._dpy, kc, 0, 0)
        self._held_keys.clear()
        for m_btn in list(self._held_mouse):
            self._set_mouse_button(m_btn, False)
        self._held_mouse.clear()
        self._rem_dx = 0.0
        self._rem_dy = 0.0
        if self._dpy:
            self._x11.XFlush(self._dpy)

    def close(self) -> None:
        try:
            self.release_all_inputs()
        except Exception:
            pass
        self._free_shm()
        if self._uinput is not None:
            self._uinput.close()
            self._uinput = None
        if self._dpy:
            self._x11.XCloseDisplay(self._dpy)
            self._dpy = None
