#!/usr/bin/env python3
"""Record a side-by-side CS2 AI highlight reel MP4 (Live POV | AI Vision POV).

Runs a pure-student (`beta=0`) evaluation across Dust2 combat scenarios on a single
live CS2 worker, captures 448x252 RGB frames alongside `return_aux=True` policy outputs
(`enemy_heatmap`, `enemy_los`, `crosshair_enemy`, `fire_p`, `E[yaw]`, `E[pitch]`,
WASD/crouch/fire actions), renders a 1600x540 esports HUD composite, and writes a
universally playable H.264 `yuv420p` (`+faststart`) MP4 plus a companion JSON summary.
"""

from __future__ import annotations

import argparse
import bisect
import copy
import json
import logging
import math
import shutil
import subprocess
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from cs2rl.live.live_env import LiveCS2Env, LiveCS2EnvConfig
from cs2rl.live.protocol import LivePlayerState, select_ego_player
from cs2rl.live.scenarios import resolve_scenarios
from cs2rl.live.x11_bridge import X11BridgeConfig, X11ClientBridge
from cs2rl.models.action_space import BUTTON_NAMES, ActionSpace
from cs2rl.models.policy import VisualActionPolicy, build_policy_from_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("record_eval_reel")

# Default 6 Dust2 combat scenarios (4 duels + 2 retakes)
DEFAULT_REEL_SCENARIOS: tuple[str, ...] = (
    "dust2_a_long_duel_ct",
    "dust2_a_short_duel_ct",
    "dust2_mid_doors_duel_ct",
    "dust2_b_tunnels_duel_ct",
    "dust2_a_retake_3v3_ct",
    "dust2_b_retake_3v3_ct",
)

# Button indices from canonical BUTTON_NAMES
_BTN_FWD = BUTTON_NAMES.index("forward")
_BTN_BACK = BUTTON_NAMES.index("back")
_BTN_LEFT = BUTTON_NAMES.index("left")
_BTN_RIGHT = BUTTON_NAMES.index("right")
_BTN_DUCK = BUTTON_NAMES.index("duck")
_BTN_FIRE = BUTTON_NAMES.index("fire")
_BTN_RIGHTCLICK = BUTTON_NAMES.index("rightclick")
_BTN_INSPECT = BUTTON_NAMES.index("inspect")
_BTN_USE = BUTTON_NAMES.index("use")

# Weapon ID -> short esports HUD label
_WEAPON_LABELS: dict[int, str] = {
    1: "DEAGLE",
    2: "DUALIES",
    3: "FIVE-SEVEN",
    4: "GLOCK-18",
    7: "AK-47",
    8: "AUG",
    9: "AWP",
    10: "FAMAS",
    13: "GALIL AR",
    14: "M249",
    16: "M4A4",
    17: "MAC-10",
    19: "P90",
    23: "MP5-SD",
    24: "UMP-45",
    25: "XM1014",
    26: "PP-BIZON",
    27: "MAG-7",
    28: "NEGEV",
    29: "SAWED-OFF",
    30: "TEC-9",
    31: "ZEUS",
    32: "P2000",
    33: "MP7",
    34: "MP9",
    35: "NOVA",
    36: "P250",
    39: "SG 553",
    40: "SSG 08",
    42: "KNIFE",
    43: "FLASH",
    44: "HE NADE",
    45: "SMOKE",
    46: "MOLOTOV",
    47: "DECOY",
    48: "INCENDIARY",
    49: "C4",
    59: "KNIFE",
    60: "M4A1-S",
    61: "USP-S",
    63: "CZ75-A",
    64: "R8",
}

# Canvas geometry (1600x540, two 784x441 16:9 panels)
CANVAS_W = 1600
CANVAS_H = 540
PANEL_W = 784
PANEL_H = 441
L_X0, L_Y0, L_X1, L_Y1 = 8, 44, 792, 485
R_X0, R_Y0, R_X1, R_Y1 = 808, 44, 1592, 485
L_CX, L_CY = 400, 264
R_CX, R_CY = 1200, 264

# Design palette (RGB)
C_BG = (12, 17, 24)
C_PLATE2 = (24, 33, 46)
C_BORDER = (36, 48, 65)
C_KEY_EDGE = (78, 98, 124)
C_TEXT = (232, 239, 247)
C_MUTED = (147, 164, 186)
C_DIM = (99, 118, 141)
C_TEAL = (52, 211, 153)
C_GREEN = (74, 222, 128)
C_AMBER = (245, 158, 11)
C_RED = (248, 113, 113)
C_RED_HI = (239, 68, 68)
C_KILL = (220, 38, 38)
C_CYAN = (34, 211, 238)
C_MAGENTA = (232, 121, 249)
C_BLACK = (0, 0, 0)
C_WHITE = (255, 255, 255)

# Enemy heatmap: single cool ramp cyan -> magenta, nearest-neighbour cells (18x32 grid)
_HEAT_LO = np.array(C_CYAN, dtype=np.float32) / 255.0
_HEAT_HI = np.array(C_MAGENTA, dtype=np.float32) / 255.0
_HM_ROW_IDX = (np.arange(PANEL_H) * 18) // PANEL_H
_HM_COL_IDX = (np.arange(PANEL_W) * 32) // PANEL_W
_LEGEND_W = 80

# Native CS2 HUD blocks in panel-local coords, washed 70% toward black on the AI panel
_NATIVE_HUD_RECTS: tuple[tuple[int, int, int, int], ...] = (
    (0, 0, 130, 140),  # minimap + callout
    (330, 0, 505, 34),  # team scoreboard
    (695, 20, 784, 175),  # killfeed / inventory column
    (0, 310, 255, 398),  # chat log
    (0, 398, 470, 441),  # health / armor strip
    (630, 340, 784, 441),  # ammo + weapon icons
)

# AI panel fire meter (12 px inset from the panel edge, 28 px bar)
_FIRE_PLATE = (1536, 100, 1580, 388)
_FIRE_BAR = (1544, 124, 1572, 360)

_FOOTER_XS = (8, 404, 800, 1196)
_FOOTER_LABELS = ("DMG / DUEL", "KILLS", "WIN RATE", "MODEL")


def _rgba(rgb: tuple[int, int, int], alpha: float) -> tuple[int, int, int, int]:
    return (rgb[0], rgb[1], rgb[2], int(round(max(0.0, min(1.0, alpha)) * 255)))


def _heat_rgb(p: float) -> tuple[int, int, int]:
    c = _HEAT_LO + (_HEAT_HI - _HEAT_LO) * max(0.0, min(1.0, float(p)))
    return tuple(int(round(v * 255.0)) for v in c)  # type: ignore[return-value]


def _resolve_font_paths() -> tuple[str, str]:
    """Resolve crisp bold sans and bold mono TTF font paths, failing loudly if missing."""
    sans_candidates = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    )
    mono_candidates = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
    )
    sans_path = next((p for p in sans_candidates if Path(p).exists()), None)
    mono_path = next((p for p in mono_candidates if Path(p).exists()), None)
    if sans_path is None or mono_path is None:
        raise FileNotFoundError(
            f"Could not find required bold TTF fonts (sans={sans_path}, mono={mono_path}). "
            "Install fonts-dejavu-core or provide DejaVuSans-Bold.ttf & DejaVuSansMono-Bold.ttf."
        )
    return sans_path, mono_path


def _middle_truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    if max_chars <= 3:
        return text[:max_chars]
    left = (max_chars - 1) // 2
    right = max_chars - 1 - left
    return f"{text[:left]}…{text[-right:]}"


def _short_scenario_label(name: str) -> str:
    s = name.strip()
    if s.startswith("dust2_"):
        s = s[len("dust2_") :]
    for suffix in ("_duel_ct", "_duel_t", "_ct", "_t"):
        if s.endswith(suffix):
            s = s[: -len(suffix)]
            break
    return s.upper()


def _weapon_label(weapon_id: int) -> str:
    if 500 <= weapon_id <= 530:
        return "KNIFE"
    return _WEAPON_LABELS.get(weapon_id, "RIFLE" if weapon_id > 0 else "NONE")


def _checkpoint_display_name(ckpt_path: Path) -> str:
    parts = ckpt_path.parts
    if len(parts) >= 2:
        return f"{parts[-2]}/{ckpt_path.stem}"
    return ckpt_path.stem


def load_policy_for_reel(
    checkpoint_path: str | Path,
    *,
    device: torch.device | str = "cuda",
) -> tuple[VisualActionPolicy, dict[str, Any]]:
    """Load any DAgger or PPO VisualActionPolicy checkpoint with full config fidelity."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, Mapping):
        raise ValueError(f"Unexpected checkpoint payload type: {type(payload)}")

    raw_sd = None
    for key in ("model", "model_state_dict", "policy_state_dict", "state_dict"):
        if isinstance(payload.get(key), Mapping):
            raw_sd = payload[key]
            break
    if raw_sd is None:
        raise ValueError(f"Could not extract state_dict from checkpoint: {ckpt_path}")

    cleaned = {
        (k[len("module.") :] if k.startswith("module.") else k): v for k, v in raw_sd.items()
    }

    raw_cfg = dict(payload.get("config") or {})
    cfg_copy = copy.deepcopy(raw_cfg) if raw_cfg else {"model": {}}
    model_sec = dict(cfg_copy.get("model") or {})

    # Defensive inference for legacy checkpoints missing explicit flags in config["model"]
    if "use_spatial_aim_readout" not in model_sec:
        model_sec["use_spatial_aim_readout"] = any(
            k.startswith("spatial_aim_proj.") for k in cleaned
        )
    if "use_aux_heads" not in model_sec:
        model_sec["use_aux_heads"] = any(k.startswith("aux_heatmap_head.") for k in cleaned)
    if "use_prev_action_norm" not in model_sec:
        model_sec["use_prev_action_norm"] = any(k.startswith("prev_action_norm.") for k in cleaned)
    cfg_copy["model"] = model_sec

    policy, _ = build_policy_from_config(
        cfg_copy,
        model_overrides={"pretrained": False, "freeze_backbone": True},
    )
    missing, unexpected = policy.load_state_dict(cleaned, strict=False)
    if missing or unexpected:
        logger.warning(
            "Checkpoint load non-strict keys: missing=%d unexpected=%d",
            len(missing),
            len(unexpected),
        )

    dev = torch.device(device)
    policy.to(dev)
    policy.eval()

    # Determine context_len from dagger_config or ppo_config
    context_len = 16
    for cfg_key in ("dagger_config", "ppo_config"):
        sub = payload.get(cfg_key)
        if isinstance(sub, Mapping) and sub.get("context_len") is not None:
            context_len = int(sub["context_len"])
            break

    meta = {
        "checkpoint_path": str(ckpt_path),
        "checkpoint_label": _checkpoint_display_name(ckpt_path),
        "update": payload.get("update"),
        "global_env_steps": payload.get("global_env_steps"),
        "context_len": context_len,
        "use_aux_heads": bool(policy.cfg.use_aux_heads),
        "use_spatial_aim_readout": bool(policy.cfg.use_spatial_aim_readout),
        "disable_prev_action": bool(policy.cfg.disable_prev_action),
        "prev_action_scale": float(policy.cfg.prev_action_scale),
    }
    return policy, meta


@dataclass
class DamagePopup:
    text: str
    age_s: float
    duration_s: float
    y_offset: float
    kind: str  # "dealt" or "taken"


@dataclass
class BannerEvent:
    kind: str  # "kill" or "death"
    age_s: float
    detail: str


@dataclass
class CapturedFrame:
    """Lightweight per-tick capture buffered during live rollout for offline HUD rendering."""

    rgb_raw: np.ndarray
    duel_idx: int
    duel_total: int
    scenario_name: str
    ep_time_s: float
    ep_max_s: float
    weapon_id: int
    heatmap: np.ndarray | None
    hm_peak: float
    hm_peak_yx: tuple[int, int] | None
    e_yaw: float
    e_pitch: float
    fire_p: float
    enemy_los_p: float
    on_target: bool  # game truth: crosshair inside a visible enemy's box
    buttons: np.ndarray
    running_dmg_per_ep: float
    running_kills_total: int
    running_kills_per_ep: float
    running_win_rate: float | None
    duel_start: bool = False
    dmg_dealt_event: float = 0.0
    dmg_taken_event: float = 0.0
    kill_event: bool = False
    death_event: bool = False
    wall_ts: float = 0.0


class BackgroundFrameGrabber:
    """Dedicated high-FPS X11 frame grabber thread for opt-in HQ 60 fps recording.

    Uses its own capture callback (independent X11 `Display*` / MIT-SHM handle on live CS2)
    so it never contends with the main policy thread's `apply_action()` or `capture_rgb()`.
    """

    def __init__(
        self,
        *,
        grab_hz: float,
        capture_fn: Callable[[], np.ndarray],
        close_fn: Callable[[], None] | None = None,
    ) -> None:
        self.grab_hz = max(1.0, float(grab_hz))
        self._capture_fn = capture_fn
        self._close_fn = close_fn
        self._stop_ev = threading.Event()
        self._active_ev = threading.Event()
        self._lock = threading.Lock()
        self._frames: list[tuple[float, np.ndarray]] = []
        self._thread = threading.Thread(target=self._run, name="hq-frame-grabber", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def begin_duel(self) -> None:
        with self._lock:
            self._frames = []
        self._active_ev.set()

    def end_duel(self) -> list[tuple[float, np.ndarray]]:
        self._active_ev.clear()
        with self._lock:
            out = list(self._frames)
            self._frames = []
        return out

    def close(self) -> None:
        self._active_ev.clear()
        self._stop_ev.set()
        if self._thread.is_alive():
            self._thread.join(timeout=3.0)
        if self._close_fn is not None:
            try:
                self._close_fn()
            except Exception:
                pass

    def _run(self) -> None:
        dt = 1.0 / self.grab_hz
        while not self._stop_ev.is_set():
            if not self._active_ev.is_set():
                self._active_ev.wait(timeout=0.05)
                continue
            next_t = time.monotonic()
            while self._active_ev.is_set() and not self._stop_ev.is_set():
                now = time.monotonic()
                try:
                    rgb = self._capture_fn()
                    with self._lock:
                        if self._active_ev.is_set():
                            self._frames.append((now, rgb.copy()))
                except Exception as exc:
                    logger.debug("HQ grabber capture error (retrying): %s", exc)
                next_t = max(next_t + dt, time.monotonic())
                rem = next_t - time.monotonic()
                if rem > 0.0005:
                    time.sleep(rem)


def build_hq_render_frames(
    duel_ticks: list[CapturedFrame],
    duel_video: list[tuple[float, np.ndarray]],
    *,
    video_fps: int,
    host_timescale: float,
    playback_speed: float = 1.0,
) -> list[CapturedFrame]:
    """Synchronize high-FPS gameplay frames with 16 Hz policy ticks onto a uniform HQ timeline.

    Continuous AI Brain overlays (`heatmap`, `e_yaw`, `e_pitch`, `fire_p`, `enemy_los_p`,
    `hm_peak`) are linearly interpolated between bracketing policy ticks, while discrete
    HUD states (`buttons`, `weapon_id`, `on_target`) use zero-order hold
    and combat events fire exactly once.
    """
    if not duel_ticks:
        return []
    if len(duel_ticks) == 1 or not duel_video:
        return list(duel_ticks)

    tick_ts = [f.wall_ts for f in duel_ticks]
    vid_ts = [t for t, _ in duel_video]
    t0_wall = tick_ts[0]
    t1_wall = max(tick_ts[-1], vid_ts[-1])
    total_wall_s = max(1e-3, t1_wall - t0_wall)
    total_game_s = total_wall_s * max(0.05, float(host_timescale))
    total_out_s = total_game_s / max(0.05, float(playback_speed))
    n_out = max(1, int(round(total_out_s * float(video_fps))))

    fired_ticks: set[int] = set()
    out_frames: list[CapturedFrame] = []

    for k in range(n_out):
        out_t = k / float(video_fps)
        game_t = out_t * float(playback_speed)
        wall_t = t0_wall + game_t / max(0.05, float(host_timescale))

        # Nearest high-FPS video frame
        vi = bisect.bisect_left(vid_ts, wall_t)
        if vi <= 0:
            rgb_raw = duel_video[0][1]
        elif vi >= len(vid_ts):
            rgb_raw = duel_video[-1][1]
        else:
            rgb_raw = (
                duel_video[vi - 1][1]
                if (wall_t - vid_ts[vi - 1]) <= (vid_ts[vi] - wall_t)
                else duel_video[vi][1]
            )

        # Bracketing 16 Hz policy ticks
        ti = bisect.bisect_right(tick_ts, wall_t) - 1
        ti = max(0, min(len(duel_ticks) - 1, ti))
        ti_next = min(len(duel_ticks) - 1, ti + 1)
        fa = duel_ticks[ti]
        fb = duel_ticks[ti_next]

        if ti_next > ti and tick_ts[ti_next] > tick_ts[ti]:
            alpha = max(0.0, min(1.0, (wall_t - tick_ts[ti]) / (tick_ts[ti_next] - tick_ts[ti])))
        else:
            alpha = 0.0

        # Smoothly interpolate continuous AI Brain signals
        e_yaw = (1.0 - alpha) * fa.e_yaw + alpha * fb.e_yaw
        e_pitch = (1.0 - alpha) * fa.e_pitch + alpha * fb.e_pitch
        fire_p = (1.0 - alpha) * fa.fire_p + alpha * fb.fire_p
        enemy_los_p = (1.0 - alpha) * fa.enemy_los_p + alpha * fb.enemy_los_p
        hm_peak = (1.0 - alpha) * fa.hm_peak + alpha * fb.hm_peak
        if fa.heatmap is not None and fb.heatmap is not None:
            hm_interp: np.ndarray | None = ((1.0 - alpha) * fa.heatmap + alpha * fb.heatmap).astype(
                np.float32
            )
        else:
            hm_interp = fa.heatmap

        # Fire any combat events from newly crossed ticks exactly once
        dmg_dealt_ev = 0.0
        dmg_taken_ev = 0.0
        kill_ev = False
        death_ev = False
        for idx_ev in range(ti + 1):
            if idx_ev in fired_ticks:
                continue
            fired_ticks.add(idx_ev)
            te = duel_ticks[idx_ev]
            dmg_dealt_ev += te.dmg_dealt_event
            dmg_taken_ev += te.dmg_taken_event
            kill_ev = kill_ev or te.kill_event
            death_ev = death_ev or te.death_event

        out_frames.append(
            CapturedFrame(
                rgb_raw=rgb_raw,
                duel_idx=fa.duel_idx,
                duel_total=fa.duel_total,
                scenario_name=fa.scenario_name,
                ep_time_s=game_t,
                ep_max_s=fa.ep_max_s,
                weapon_id=fa.weapon_id,
                heatmap=hm_interp,
                hm_peak=hm_peak,
                hm_peak_yx=fa.hm_peak_yx,
                e_yaw=e_yaw,
                e_pitch=e_pitch,
                fire_p=fire_p,
                enemy_los_p=enemy_los_p,
                on_target=fa.on_target,
                buttons=fa.buttons,
                running_dmg_per_ep=fa.running_dmg_per_ep,
                running_kills_total=fa.running_kills_total,
                running_kills_per_ep=fa.running_kills_per_ep,
                running_win_rate=fa.running_win_rate,
                duel_start=(k == 0),
                dmg_dealt_event=dmg_dealt_ev,
                dmg_taken_event=dmg_taken_ev,
                kill_event=kill_ev,
                death_event=death_ev,
                wall_ts=wall_t,
            )
        )

    return out_frames


class HighlightReelRenderer:
    """Renders the 1600x540 side-by-side CS2 AI highlight HUD (Live POV | AI Vision)."""

    def __init__(
        self,
        *,
        checkpoint_label: str,
        mode_label: str,
        fps: float = 16.0,
        fire_threshold: float = 0.5,
    ) -> None:
        self.fps = float(fps)
        self.dt = 1.0 / max(1e-3, self.fps)
        self.fire_threshold = float(fire_threshold)
        self.checkpoint_label = checkpoint_label
        self.mode_label = mode_label

        sans_path, mono_path = _resolve_font_paths()
        self.f_sans_13 = ImageFont.truetype(sans_path, 13)
        self.f_sans_14 = ImageFont.truetype(sans_path, 14)
        self.f_sans_15 = ImageFont.truetype(sans_path, 15)
        self.f_sans_18 = ImageFont.truetype(sans_path, 18)
        self.f_sans_22 = ImageFont.truetype(sans_path, 22)
        self.f_mono_13 = ImageFont.truetype(mono_path, 13)
        self.f_mono_14 = ImageFont.truetype(mono_path, 14)
        self.f_mono_16 = ImageFont.truetype(mono_path, 16)
        self.f_mono_18 = ImageFont.truetype(mono_path, 18)
        self.f_mono_24 = ImageFont.truetype(mono_path, 24)

        # Animation state (reset per duel)
        self.aim_ema_yaw = 0.0
        self.aim_ema_pitch = 0.0
        self.clock_s = 0.0
        self.first_hit_s: float | None = None
        self.damage_border_age: float | None = None
        self.popups: list[DamagePopup] = []
        self.banner: BannerEvent | None = None

        self._hud_wash = self._build_hud_wash()
        self._static_chrome = self._build_static_chrome()

    def reset_duel_fx(self) -> None:
        self.aim_ema_yaw = 0.0
        self.aim_ema_pitch = 0.0
        self.clock_s = 0.0
        self.first_hit_s = None
        self.damage_border_age = None
        self.popups.clear()
        self.banner = None

    def trigger_damage_dealt(self, dmg: float) -> None:
        if dmg <= 0.0:
            return
        if self.first_hit_s is None:
            self.first_hit_s = self.clock_s
        active_dealt = [p for p in self.popups if p.kind == "dealt"]
        self.popups.append(
            DamagePopup(
                text=f"+{int(round(dmg))} DMG",
                age_s=0.0,
                duration_s=0.9,
                y_offset=-32.0 * len(active_dealt),
                kind="dealt",
            )
        )

    def trigger_damage_taken(self, dmg: float) -> None:
        if dmg <= 0.0:
            return
        self.damage_border_age = 0.0
        self.popups.append(
            DamagePopup(
                text=f"-{int(round(dmg))} HP",
                age_s=0.0,
                duration_s=0.6,
                y_offset=0.0,
                kind="taken",
            )
        )

    def trigger_kill(self, weapon_id: int) -> None:
        ttk = None if self.first_hit_s is None else self.clock_s - self.first_hit_s
        self.first_hit_s = None
        detail = _weapon_label(weapon_id)
        if ttk is not None:
            detail += f" · TTK {ttk:.2f}s"
        self.banner = BannerEvent(kind="kill", age_s=0.0, detail=detail)

    def trigger_death(self) -> None:
        self.banner = BannerEvent(kind="death", age_s=0.0, detail="")

    def _build_hud_wash(self) -> np.ndarray:
        """Soft (H, W, 1) multiplier that washes out native CS2 HUD blocks on the AI panel."""
        m = Image.new("L", (PANEL_W, PANEL_H), 0)
        md = ImageDraw.Draw(m)
        for rect in _NATIVE_HUD_RECTS:
            md.rounded_rectangle(rect, radius=10, fill=255)
        m = m.filter(ImageFilter.GaussianBlur(radius=5.0))
        cover = np.asarray(m, dtype=np.float32)[..., None] / 255.0
        return 1.0 - 0.70 * cover

    def _build_static_chrome(self) -> Image.Image:
        """Pre-render static header, footer, panel borders, tags, and fixed labels."""
        img = Image.new("RGBA", (CANVAS_W, CANVAS_H), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)

        # Header & footer bands
        d.rectangle((0, 0, CANVAS_W, 40), fill=_rgba(C_BG, 1.0))
        d.rectangle((0, 490, CANVAS_W, CANVAS_H), fill=_rgba(C_BG, 1.0))
        d.line((0, 490, CANVAS_W, 490), fill=_rgba(C_BORDER, 1.0), width=1)

        d.rectangle((L_X0 - 1, L_Y0 - 1, L_X1, L_Y1), outline=_rgba(C_BORDER, 1.0), width=1)
        d.rectangle((R_X0 - 1, R_Y0 - 1, R_X1, R_Y1), outline=_rgba(C_BORDER, 1.0), width=1)

        # Header: brand left, round-clock label right
        d.ellipse((15, 14, 27, 26), fill=_rgba(C_TEAL, 1.0))
        d.text((35, 20), "CS2RL", font=self.f_sans_18, fill=_rgba(C_TEXT, 1.0), anchor="lm")
        d.text((1500, 20), "ROUND", font=self.f_sans_13, fill=_rgba(C_MUTED, 1.0), anchor="rm")

        # Panel tags: solid tabs flush with each panel's top-left corner
        self._draw_panel_tab(d, L_X0, L_Y0, "LIVE POV", C_RED)
        self._draw_panel_tab(d, R_X0, R_Y0, "AI VISION", C_MAGENTA)

        # AI panel: heatmap peak plate with legend (cyan -> magenta)
        d.rounded_rectangle((1414, 54, 1580, 92), radius=6, fill=_rgba(C_BG, 0.80))
        d.text((1424, 66), "ENEMY MAP", font=self.f_sans_13, fill=_rgba(C_MUTED, 1.0), anchor="lm")
        lx0, ly0 = 1424, 80
        for i in range(_LEGEND_W):
            d.line(
                (lx0 + i, ly0, lx0 + i, ly0 + 5),
                fill=_rgba(_heat_rgb(i / (_LEGEND_W - 1)), 1.0),
                width=1,
            )
        tick_x = lx0 + int(round(0.5 * (_LEGEND_W - 1)))
        d.line((tick_x, ly0 - 2, tick_x, ly0 + 7), fill=_rgba(C_TEXT, 1.0), width=1)

        # AI panel: fire meter plate, empty track, labelled threshold
        d.rounded_rectangle(_FIRE_PLATE, radius=6, fill=_rgba(C_BG, 0.80))
        d.rounded_rectangle(_FIRE_BAR, radius=3, fill=_rgba(C_WHITE, 0.14))
        thr_y = self._fire_y(self.fire_threshold)
        d.line((_FIRE_BAR[0] - 4, thr_y, _FIRE_BAR[2] + 4, thr_y), fill=_rgba(C_TEXT, 1.0), width=2)
        thr_txt = f"{self.fire_threshold:.2f}"
        tw = d.textlength(thr_txt, font=self.f_mono_13)
        tx1 = _FIRE_PLATE[0] - 4
        d.rounded_rectangle(
            (tx1 - tw - 10, thr_y - 10, tx1, thr_y + 10), radius=4, fill=_rgba(C_BG, 0.80)
        )
        d.text((tx1 - 5, thr_y), thr_txt, font=self.f_mono_13, fill=_rgba(C_TEXT, 1.0), anchor="rm")

        # AI panel: keycap cluster backing
        d.rounded_rectangle((816, 399, 994, 479), radius=6, fill=_rgba(C_BG, 0.80))

        # Footer: four even cells, model cell is secondary text
        for idx, lbl in enumerate(_FOOTER_LABELS):
            cx = _FOOTER_XS[idx]
            if idx > 0:
                d.line((cx, 498, cx, 532), fill=_rgba(C_BORDER, 1.0), width=1)
            d.text((cx + 14, 496), lbl, font=self.f_sans_13, fill=_rgba(C_MUTED, 1.0), anchor="lt")
        mx = _FOOTER_XS[3] + 14
        ckpt = _middle_truncate(self.checkpoint_label, 28)
        d.text((mx, 523), ckpt, font=self.f_mono_14, fill=_rgba(C_MUTED, 1.0), anchor="lm")
        cw = d.textlength(ckpt + "  ", font=self.f_mono_14)
        d.text(
            (mx + cw, 523),
            self.mode_label,
            font=self.f_mono_14,
            fill=_rgba(C_DIM, 1.0),
            anchor="lm",
        )
        return img

    def _draw_panel_tab(
        self, d: ImageDraw.ImageDraw, x0: int, y0: int, label: str, dot_col: tuple[int, int, int]
    ) -> None:
        tw = d.textlength(label, font=self.f_sans_14)
        x1 = int(round(x0 + 30 + tw + 12))
        d.rounded_rectangle(
            (x0, y0, x1, y0 + 28),
            radius=8,
            fill=_rgba(C_BG, 1.0),
            corners=(False, False, True, False),
        )
        d.ellipse((x0 + 12, y0 + 10, x0 + 20, y0 + 18), fill=_rgba(dot_col, 1.0))
        d.text((x0 + 28, y0 + 14), label, font=self.f_sans_14, fill=_rgba(C_TEXT, 1.0), anchor="lm")

    @staticmethod
    def _fire_y(p: float) -> int:
        y0, y1 = _FIRE_BAR[1], _FIRE_BAR[3]
        return int(round(y1 - (y1 - y0) * max(0.0, min(1.0, p))))

    def _render_right_panel_bg(self, rgb_up: np.ndarray, heatmap: np.ndarray | None) -> np.ndarray:
        """Darken/desaturate the AI panel, wash native HUD, and alpha-blend the cell heatmap."""
        rgb_f = rgb_up.astype(np.float32) / 255.0
        gray = (0.299 * rgb_f[..., 0] + 0.587 * rgb_f[..., 1] + 0.114 * rgb_f[..., 2])[..., None]
        out = 0.65 * (0.4 * rgb_f + 0.6 * gray) * self._hud_wash

        if heatmap is not None:
            h = heatmap[_HM_ROW_IDX][:, _HM_COL_IDX].astype(np.float32)
            a = (np.clip((h - 0.15) / 0.85, 0.0, 1.0) * 0.6)[..., None]
            col = _HEAT_LO + (_HEAT_HI - _HEAT_LO) * h[..., None]
            out = out * (1.0 - a) + col * a

        return np.clip(out * 255.0, 0.0, 255.0).astype(np.uint8)

    def _draw_heat_contour(self, d: ImageDraw.ImageDraw, heatmap: np.ndarray) -> None:
        """Outline the p>=0.5 cell region along cell edges."""
        hot = heatmap >= 0.5
        n_r, n_c = hot.shape
        xe = [R_X0 + int(round(c * PANEL_W / n_c)) for c in range(n_c + 1)]
        ye = [R_Y0 + int(round(r * PANEL_H / n_r)) for r in range(n_r + 1)]
        col = _rgba(C_MAGENTA, 1.0)
        for r in range(n_r):
            for c in range(n_c):
                if not hot[r, c]:
                    continue
                if c == 0 or not hot[r, c - 1]:
                    d.line((xe[c], ye[r], xe[c], ye[r + 1]), fill=col, width=2)
                if c == n_c - 1 or not hot[r, c + 1]:
                    d.line((xe[c + 1], ye[r], xe[c + 1], ye[r + 1]), fill=col, width=2)
                if r == 0 or not hot[r - 1, c]:
                    d.line((xe[c], ye[r], xe[c + 1], ye[r]), fill=col, width=2)
                if r == n_r - 1 or not hot[r + 1, c]:
                    d.line((xe[c], ye[r + 1], xe[c + 1], ye[r + 1]), fill=col, width=2)

    def _advance_fx(self) -> None:
        self.clock_s += self.dt
        if self.damage_border_age is not None:
            self.damage_border_age += self.dt
            if self.damage_border_age >= 0.30:
                self.damage_border_age = None

        for p in self.popups:
            p.age_s += self.dt
        self.popups = [p for p in self.popups if p.age_s < p.duration_s]

        if self.banner is not None:
            self.banner.age_s += self.dt
            if self.banner.age_s >= 1.60:
                self.banner = None

    def render_frame(
        self,
        *,
        rgb_raw: np.ndarray,
        duel_idx: int,
        duel_total: int,
        scenario_name: str,
        ep_time_s: float,
        ep_max_s: float,
        heatmap: np.ndarray | None,
        hm_peak: float,
        hm_peak_yx: tuple[int, int] | None,
        e_yaw: float,
        e_pitch: float,
        fire_p: float,
        enemy_los_p: float,
        on_target: bool,
        buttons: np.ndarray,
        running_dmg_per_ep: float,
        running_kills_total: int,
        running_kills_per_ep: float,
        running_win_rate: float | None,
    ) -> np.ndarray:
        """Render a single 1600x540 RGB uint8 frame."""
        pil_up = Image.fromarray(rgb_raw, mode="RGB").resize(
            (PANEL_W, PANEL_H), resample=Image.Resampling.BICUBIC
        )
        rgb_up = np.asarray(pil_up, dtype=np.uint8)
        right_bg = self._render_right_panel_bg(rgb_up, heatmap)

        canvas = np.empty((CANVAS_H, CANVAS_W, 3), dtype=np.uint8)
        canvas[:] = C_BG
        canvas[L_Y0:L_Y1, L_X0:L_X1] = rgb_up
        canvas[R_Y0:R_Y1, R_X0:R_X1] = right_bg

        base_img = Image.fromarray(canvas, mode="RGB").convert("RGBA")
        base_img.alpha_composite(self._static_chrome)

        ov = Image.new("RGBA", (CANVAS_W, CANVAS_H), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)

        is_firing = bool(buttons[_BTN_FIRE] >= 0.5)
        enemy_los = enemy_los_p >= 0.5

        self._draw_header(d, duel_idx, duel_total, scenario_name, ep_time_s, ep_max_s)
        self._draw_left_fx(d)
        if heatmap is not None:
            self._draw_heat_contour(d, heatmap)
        self._draw_heat_readout(d, hm_peak, hm_peak_yx)
        self._draw_aim(d, e_yaw, e_pitch, is_firing, on_target)
        self._draw_fire_meter(d, fire_p, is_firing)
        self._draw_status_pill(d, (1356, 445, 1464, 475), "ENEMY LOS", enemy_los, C_AMBER)
        self._draw_status_pill(d, (1472, 445, 1580, 475), "ON TARGET", on_target, C_GREEN)
        self._draw_keycaps(d, buttons, is_firing)
        self._draw_footer(
            d, running_dmg_per_ep, running_kills_total, running_kills_per_ep, running_win_rate
        )

        self._advance_fx()
        base_img.alpha_composite(ov)
        return np.asarray(base_img.convert("RGB"), dtype=np.uint8)

    def _draw_header(
        self,
        d: ImageDraw.ImageDraw,
        duel_idx: int,
        duel_total: int,
        scenario_name: str,
        ep_time_s: float,
        ep_max_s: float,
    ) -> None:
        parts = (
            (f"DUEL {duel_idx}/{duel_total}", C_TEXT),
            (" · ", C_DIM),
            (_short_scenario_label(scenario_name), C_CYAN),
        )
        widths = [d.textlength(t, font=self.f_mono_18) for t, _ in parts]
        x = 800.0 - 0.5 * sum(widths)
        for (txt, col), w in zip(parts, widths, strict=True):
            d.text((x, 20), txt, font=self.f_mono_18, fill=_rgba(col, 1.0), anchor="lm")
            x += w

        mins = int(ep_time_s // 60)
        secs = ep_time_s - mins * 60.0
        d.text(
            (1584, 20),
            f"{mins:02d}:{secs:04.1f}",
            font=self.f_mono_18,
            fill=_rgba(C_TEXT, 1.0),
            anchor="rm",
        )

        # Round-time progress: thin track across the header base, teal fill
        frac = max(0.0, min(1.0, ep_time_s / max(1e-3, ep_max_s)))
        d.rectangle((0, 37, CANVAS_W, 39), fill=_rgba(C_BORDER, 1.0))
        prog_x = int(round(CANVAS_W * frac))
        if prog_x > 0:
            d.rectangle((0, 37, prog_x, 39), fill=_rgba(C_TEAL, 1.0))

    def _draw_left_fx(self, d: ImageDraw.ImageDraw) -> None:
        # Damage taken: solid red edge fading over 300 ms
        if self.damage_border_age is not None:
            b_alpha = 0.70 * max(0.0, 1.0 - self.damage_border_age / 0.30)
            if b_alpha > 0.01:
                d.rectangle(
                    (L_X0, L_Y0, L_X1 - 1, L_Y1 - 1), outline=_rgba(C_RED_HI, b_alpha), width=4
                )

        for p in self.popups:
            u = min(1.0, p.age_s / max(1e-3, p.duration_s))
            if p.kind == "dealt":
                alpha = 1.0 if u <= 0.6 else max(0.0, (1.0 - u) / 0.4)
                rise = 28.0 * (1.0 - (1.0 - u) ** 2)
                self._draw_popup(
                    d,
                    (L_CX + 36, L_CY - 28 + p.y_offset - rise),
                    p.text,
                    C_AMBER,
                    self.f_mono_18,
                    alpha,
                )
            else:
                # Sits just above the native CS2 health readout, fades over its 600 ms life
                self._draw_popup(
                    d, (L_X0 + 250, L_Y1 - 74 - 16.0 * u), p.text, C_RED, self.f_mono_16, 1.0 - u
                )

        if self.banner is None:
            return
        t_b = self.banner.age_s
        if t_b < 0.10:
            ba = t_b / 0.10
        elif t_b < 1.10:
            ba = 1.0
        else:
            ba = max(0.0, 1.0 - (t_b - 1.10) / 0.50)
        y0, y1 = L_Y0 + 72, L_Y0 + 116
        cy = 0.5 * (y0 + y1)
        if self.banner.kind == "kill":
            d.rectangle((L_X0, y0, L_X1 - 1, y1), fill=_rgba(C_KILL, 0.94 * ba))
            title, title_col, detail_col = "KILL", C_WHITE, C_WHITE
        else:
            d.rectangle((L_X0, y0, L_X1 - 1, y1), fill=_rgba(C_PLATE2, 0.94 * ba))
            d.rectangle((L_X0, y0, L_X1 - 1, y0 + 2), fill=_rgba(C_RED_HI, ba))
            title, title_col, detail_col = "ELIMINATED", C_TEXT, C_MUTED
        detail = self.banner.detail
        w_title = d.textlength(title, font=self.f_sans_22)
        w_detail = d.textlength(detail, font=self.f_sans_15) if detail else 0.0
        gap = 16.0 if detail else 0.0
        x = L_CX - 0.5 * (w_title + gap + w_detail)
        d.text((x, cy), title, font=self.f_sans_22, fill=_rgba(title_col, ba), anchor="lm")
        if detail:
            d.text(
                (x + w_title + gap, cy + 1),
                detail,
                font=self.f_sans_15,
                fill=_rgba(detail_col, 0.85 * ba),
                anchor="lm",
            )

    def _draw_popup(
        self,
        d: ImageDraw.ImageDraw,
        xy: tuple[float, float],
        text: str,
        col: tuple[int, int, int],
        font: ImageFont.FreeTypeFont,
        alpha: float,
    ) -> None:
        if alpha <= 0.01:
            return
        x, y = xy
        tw = d.textlength(text, font=font)
        d.rounded_rectangle(
            (x, y, x + tw + 16, y + font.size + 12), radius=4, fill=_rgba(C_BLACK, 0.60 * alpha)
        )
        d.text(
            (x + 8, y + 6 + 0.5 * font.size), text, font=font, fill=_rgba(col, alpha), anchor="lm"
        )

    def _draw_heat_readout(
        self, d: ImageDraw.ImageDraw, hm_peak: float, hm_peak_yx: tuple[int, int] | None
    ) -> None:
        d.text(
            (1572, 66),
            f"{hm_peak:.2f}",
            font=self.f_mono_18,
            fill=_rgba(_heat_rgb(hm_peak), 1.0),
            anchor="rm",
        )
        if hm_peak < 0.50 or hm_peak_yx is None:
            return
        row, col = hm_peak_yx
        px = R_X0 + (col + 0.5) * (PANEL_W / 32.0)
        py = R_Y0 + (row + 0.5) * (PANEL_H / 18.0)
        bx0, by0, bx1, by1 = px - 16, py - 16, px + 16, py + 16
        arm = 9
        for (xa, ya), (dx, dy) in (
            ((bx0, by0), (1, 1)),
            ((bx1, by0), (-1, 1)),
            ((bx0, by1), (1, -1)),
            ((bx1, by1), (-1, -1)),
        ):
            for width, fill in ((4, _rgba(C_BLACK, 0.8)), (2, _rgba(C_WHITE, 1.0))):
                d.line((xa, ya, xa + dx * arm, ya), fill=fill, width=width)
                d.line((xa, ya, xa, ya + dy * arm), fill=fill, width=width)

    def _draw_aim(
        self, d: ImageDraw.ImageDraw, e_yaw: float, e_pitch: float, is_firing: bool, on_target: bool
    ) -> None:
        self.aim_ema_yaw = 0.5 * self.aim_ema_yaw + 0.5 * float(e_yaw)
        self.aim_ema_pitch = 0.5 * self.aim_ema_pitch + 0.5 * float(e_pitch)
        mag_deg = math.hypot(self.aim_ema_yaw, self.aim_ema_pitch)

        # Aim vector at 12 px/deg, clamped to 150 px, never shorter than 12 px
        vx = -self.aim_ema_yaw * 12.0
        vy = self.aim_ema_pitch * 12.0
        if mag_deg < 0.5:
            d.ellipse(
                (R_CX - 15, R_CY - 15, R_CX + 15, R_CY + 15), outline=_rgba(C_BLACK, 0.8), width=4
            )
            d.ellipse(
                (R_CX - 14, R_CY - 14, R_CX + 14, R_CY + 14), outline=_rgba(C_GREEN, 1.0), width=2
            )
        else:
            vlen = math.hypot(vx, vy)
            clamped = vlen > 150.0
            target_len = min(150.0, max(12.0 + 8.0, vlen))
            ux, uy = vx / vlen, vy / vlen
            sx, sy = R_CX + ux * 8.0, R_CY + uy * 8.0
            ex, ey = R_CX + ux * target_len, R_CY + uy * target_len
            sh_ex, sh_ey = ex - ux * 9.0, ey - uy * 9.0
            nx, ny = -uy, ux
            head = [
                (ex, ey),
                (ex - ux * 12.0 + nx * 6.0, ey - uy * 12.0 + ny * 6.0),
                (ex - ux * 12.0 - nx * 6.0, ey - uy * 12.0 - ny * 6.0),
            ]
            d.line((sx, sy, sh_ex, sh_ey), fill=_rgba(C_BLACK, 0.9), width=5)
            d.polygon(head, fill=_rgba(C_BLACK, 0.9), outline=_rgba(C_BLACK, 0.9), width=2)
            d.line((sx, sy, sh_ex, sh_ey), fill=_rgba(C_WHITE, 1.0), width=3)
            d.polygon(head, fill=_rgba(C_WHITE, 1.0))
            if clamped:
                c_tip = (ex - ux * 14.0, ey - uy * 14.0)
                c1 = (c_tip[0] - ux * 8.0 + nx * 6.0, c_tip[1] - uy * 8.0 + ny * 6.0)
                c2 = (c_tip[0] - ux * 8.0 - nx * 6.0, c_tip[1] - uy * 8.0 - ny * 6.0)
                d.line([c1, c_tip, c2], fill=_rgba(C_WHITE, 1.0), width=2)

        xhair_col = C_RED_HI if is_firing else (C_GREEN if on_target else C_WHITE)
        ticks = (
            (R_CX - 14, R_CY, R_CX - 5, R_CY),
            (R_CX + 5, R_CY, R_CX + 14, R_CY),
            (R_CX, R_CY - 14, R_CX, R_CY - 5),
            (R_CX, R_CY + 5, R_CX, R_CY + 14),
        )
        for t in ticks:
            d.line(t, fill=_rgba(C_BLACK, 0.9), width=4)
        for t in ticks:
            d.line(t, fill=_rgba(xhair_col, 1.0), width=2)
        d.rectangle((R_CX - 1, R_CY - 1, R_CX + 1, R_CY + 1), fill=_rgba(xhair_col, 1.0))

        # Yaw/pitch readout beside the crosshair, on the side away from the arrow
        lines = (f"YAW {e_yaw:+5.1f}°", f"PIT {e_pitch:+5.1f}°")
        tw = max(d.textlength(s, font=self.f_mono_13) for s in lines)
        pw, ph = tw + 16, 40
        px0 = R_CX + 22 if vx <= 0 else R_CX - 22 - pw
        py0 = R_CY + 22 if vy <= 0 else R_CY - 22 - ph
        d.rounded_rectangle((px0, py0, px0 + pw, py0 + ph), radius=4, fill=_rgba(C_BLACK, 0.60))
        for i, s in enumerate(lines):
            d.text(
                (px0 + 8, py0 + 11 + 18 * i),
                s,
                font=self.f_mono_13,
                fill=_rgba(C_TEXT, 1.0),
                anchor="lm",
            )

    def _draw_fire_meter(self, d: ImageDraw.ImageDraw, fire_p: float, is_firing: bool) -> None:
        fp = max(0.0, min(1.0, float(fire_p)))
        bx0, by0, bx1, by1 = _FIRE_BAR
        cx = 0.5 * (bx0 + bx1)
        d.text(
            (cx, _FIRE_PLATE[1] + 13),
            "FIRE",
            font=self.f_sans_13,
            fill=_rgba(C_RED_HI if is_firing else C_MUTED, 1.0),
            anchor="mm",
        )
        top = self._fire_y(fp)
        if top < by1:
            fill = _rgba(C_RED_HI, 1.0) if is_firing else _rgba(C_AMBER, 0.90)
            d.rounded_rectangle((bx0, top, bx1, by1), radius=3, fill=fill)
        if is_firing:
            d.rounded_rectangle(_FIRE_BAR, radius=3, outline=_rgba(C_RED_HI, 1.0), width=2)
        thr_y = self._fire_y(self.fire_threshold)
        d.line((bx0 - 4, thr_y, bx1 + 4, thr_y), fill=_rgba(C_TEXT, 1.0), width=2)
        d.text(
            (cx, _FIRE_PLATE[3] - 13),
            f"{fp:.2f}",
            font=self.f_mono_14,
            fill=_rgba(C_TEXT, 1.0),
            anchor="mm",
        )

    def _draw_keycaps(self, d: ImageDraw.ImageDraw, buttons: np.ndarray, is_firing: bool) -> None:
        keys = (
            ("W", (858, 405, 890, 437), bool(buttons[_BTN_FWD] >= 0.5), C_WHITE),
            ("A", (822, 441, 854, 473), bool(buttons[_BTN_LEFT] >= 0.5), C_WHITE),
            ("S", (858, 441, 890, 473), bool(buttons[_BTN_BACK] >= 0.5), C_WHITE),
            ("D", (894, 441, 926, 473), bool(buttons[_BTN_RIGHT] >= 0.5), C_WHITE),
            ("LMB", (934, 405, 988, 437), is_firing, C_RED_HI),
            ("CTRL", (934, 441, 988, 473), bool(buttons[_BTN_DUCK] >= 0.5), C_WHITE),
        )
        for lbl, rect, lit, lit_col in keys:
            if lit:
                d.rounded_rectangle(rect, radius=5, fill=_rgba(lit_col, 1.0))
                txt_col = _rgba(C_WHITE if lit_col == C_RED_HI else C_BG, 1.0)
            else:
                d.rounded_rectangle(
                    rect,
                    radius=5,
                    fill=_rgba(C_PLATE2, 0.90),
                    outline=_rgba(C_KEY_EDGE, 1.0),
                    width=1,
                )
                txt_col = _rgba(C_MUTED, 1.0)
            cx_k = 0.5 * (rect[0] + rect[2])
            cy_k = 0.5 * (rect[1] + rect[3])
            d.text((cx_k, cy_k), lbl, font=self.f_mono_14, fill=txt_col, anchor="mm")

    def _draw_footer(
        self,
        d: ImageDraw.ImageDraw,
        dmg_per_ep: float,
        kills_total: int,
        kills_per_ep: float,
        win_rate: float | None,
    ) -> None:
        vy = 523
        x = _FOOTER_XS[0] + 14
        d.text(
            (x, vy), f"{dmg_per_ep:.1f}", font=self.f_mono_24, fill=_rgba(C_TEXT, 1.0), anchor="lm"
        )

        x = _FOOTER_XS[1] + 14
        k_str = str(kills_total)
        d.text((x, vy), k_str, font=self.f_mono_24, fill=_rgba(C_TEXT, 1.0), anchor="lm")
        k_w = d.textlength(k_str, font=self.f_mono_24)
        d.text(
            (x + k_w + 12, vy + 1),
            f"{kills_per_ep:.2f} per duel",
            font=self.f_mono_14,
            fill=_rgba(C_MUTED, 1.0),
            anchor="lm",
        )

        if win_rate is None:
            wr_col, wr_str = C_DIM, "--"
        else:
            wr_pct = win_rate * 100.0
            wr_col, wr_str = (C_TEAL if wr_pct >= 50.0 else C_TEXT), f"{wr_pct:.0f}%"
        d.text(
            (_FOOTER_XS[2] + 14, vy),
            wr_str,
            font=self.f_mono_24,
            fill=_rgba(wr_col, 1.0),
            anchor="lm",
        )

    def _draw_status_pill(
        self,
        d: ImageDraw.ImageDraw,
        rect: tuple[int, int, int, int],
        label: str,
        active: bool,
        active_col: tuple[int, int, int],
    ) -> None:
        x0, y0, x1, y1 = rect
        cy = 0.5 * (y0 + y1)
        dot_x = x0 + 12
        if active:
            d.rounded_rectangle(rect, radius=15, fill=_rgba(active_col, 1.0))
            d.ellipse((dot_x - 3, cy - 3, dot_x + 3, cy + 3), fill=_rgba(C_BG, 1.0))
            d.text((dot_x + 9, cy), label, font=self.f_sans_13, fill=_rgba(C_BG, 1.0), anchor="lm")
        else:
            d.rounded_rectangle(
                rect, radius=15, fill=_rgba(C_BG, 0.80), outline=_rgba(C_TEXT, 0.40), width=1
            )
            d.ellipse((dot_x - 3, cy - 3, dot_x + 3, cy + 3), outline=_rgba(C_TEXT, 0.40), width=1)
            d.text(
                (dot_x + 9, cy), label, font=self.f_sans_13, fill=_rgba(C_TEXT, 0.55), anchor="lm"
            )


class MP4Writer:
    """Universal H.264 yuv420p +faststart writer using PyAV (with ffmpeg subprocess fallback)."""

    def __init__(self, out_path: Path, *, width: int, height: int, fps: int) -> None:
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.frame_count = 0
        self._av_container: Any = None
        self._av_stream: Any = None
        self._ffmpeg_proc: subprocess.Popen[bytes] | None = None

        try:
            import av  # type: ignore[import-untyped]

            self._av = av
            self._av_container = av.open(
                str(self.out_path),
                mode="w",
                options={"movflags": "+faststart"},
            )
            stream = self._av_container.add_stream("libx264", rate=self.fps)
            stream.width = self.width
            stream.height = self.height
            stream.pix_fmt = "yuv420p"
            stream.time_base = Fraction(1, self.fps)
            stream.options = {"crf": "18", "preset": "medium"}
            self._av_stream = stream
            logger.info(
                "Encoding MP4 via PyAV libx264 (%d fps, yuv420p, +faststart) -> %s",
                self.fps,
                self.out_path,
            )
        except Exception as exc:
            ffmpeg_bin = shutil.which("ffmpeg")
            if ffmpeg_bin is None:
                raise RuntimeError(
                    f"Neither PyAV ({exc}) nor `ffmpeg` CLI is available for MP4 encoding."
                ) from exc
            cmd = [
                ffmpeg_bin,
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{self.width}x{self.height}",
                "-r",
                str(self.fps),
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(self.out_path),
            ]
            self._ffmpeg_proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            logger.info("Encoding MP4 via ffmpeg CLI -> %s", self.out_path)

    def write(self, rgb_frame: np.ndarray) -> None:
        if self._av_container is not None:
            vframe = self._av.VideoFrame.from_ndarray(rgb_frame, format="rgb24")
            vframe.pts = self.frame_count
            for packet in self._av_stream.encode(vframe):
                self._av_container.mux(packet)
        elif self._ffmpeg_proc is not None and self._ffmpeg_proc.stdin is not None:
            self._ffmpeg_proc.stdin.write(rgb_frame.tobytes())
        self.frame_count += 1

    def close(self) -> None:
        if self._av_container is not None:
            for packet in self._av_stream.encode():
                self._av_container.mux(packet)
            self._av_container.close()
            self._av_container = None
        if self._ffmpeg_proc is not None:
            if self._ffmpeg_proc.stdin is not None:
                self._ffmpeg_proc.stdin.close()
            rc = self._ffmpeg_proc.wait(timeout=60)
            if rc != 0:
                raise RuntimeError(f"ffmpeg exited with code {rc}")
            self._ffmpeg_proc = None


def _build_prev_action_single(
    prev_list: list[dict[str, Any] | None],
    action_space: ActionSpace,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    t_len = len(prev_list)
    n_btn = int(action_space.config.num_buttons)
    valid = np.zeros((1, t_len), dtype=bool)
    p_bin = np.zeros((1, t_len), dtype=np.int64)
    y_bin = np.zeros((1, t_len), dtype=np.int64)
    dp = np.zeros((1, t_len), dtype=np.float32)
    dy = np.zeros((1, t_len), dtype=np.float32)
    btns = np.zeros((1, t_len, n_btn), dtype=np.float32)
    w_cls = np.zeros((1, t_len), dtype=np.int64)

    for t, act in enumerate(prev_list):
        if act is None:
            continue
        valid[0, t] = True
        pb = int(act["pitch_bin"])
        yb = int(act["yaw_bin"])
        p_bin[0, t] = pb
        y_bin[0, t] = yb
        dp[0, t] = float(action_space.pitch_centers[pb])
        dy[0, t] = float(action_space.yaw_centers[yb])
        btns[0, t] = act["buttons"]
        w_cls[0, t] = int(act["weapon_class"])

    return {
        "valid": torch.from_numpy(valid).to(device),
        "pitch_bin": torch.from_numpy(p_bin).to(device),
        "yaw_bin": torch.from_numpy(y_bin).to(device),
        "delta_pitch": torch.from_numpy(dp).to(device),
        "delta_yaw": torch.from_numpy(dy).to(device),
        "buttons": torch.from_numpy(btns).to(device),
        "weapon_class": torch.from_numpy(w_cls).to(device),
    }


def decode_eval_action(
    last_out: Mapping[str, torch.Tensor],
    *,
    deterministic: bool = False,
    deterministic_aim: bool = False,
    aim_temperature: float = 0.25,
    fire_threshold: float = 0.35,
    button_threshold: float = 0.50,
    stochastic_buttons: bool = False,
    temperature: float = 1.0,
    mask_combat_only: bool = True,
) -> dict[str, Any]:
    """Hybrid combat-eval decoder: low-T/greedy aim, calibrated fire threshold, combat masking."""
    pitch_logits = last_out["pitch_logits"][0].float()
    yaw_logits = last_out["yaw_logits"][0].float()
    btn_logits = last_out["button_logits"][0].float()
    weapon_logits = last_out["weapon_logits"][0].float()

    # 1. Pitch & yaw: greedy argmax or low-temperature categorical sampling
    if deterministic or deterministic_aim or aim_temperature <= 0.0:
        pitch_bin = int(torch.argmax(pitch_logits).item())
        yaw_bin = int(torch.argmax(yaw_logits).item())
    else:
        t_aim = max(1e-3, float(aim_temperature))
        pitch_bin = int(
            torch.distributions.Categorical(logits=pitch_logits / t_aim).sample().item()
        )
        yaw_bin = int(torch.distributions.Categorical(logits=yaw_logits / t_aim).sample().item())

    # 2. Buttons: deterministic thresholded WASD/crouch + calibrated fire threshold by default
    btn_probs = torch.sigmoid(btn_logits)
    if stochastic_buttons and not deterministic:
        t_btn = max(1e-3, float(temperature))
        buttons_t = torch.bernoulli(torch.sigmoid(btn_logits / t_btn))
    else:
        buttons_t = (btn_probs >= float(button_threshold)).to(dtype=torch.float32)
        buttons_t[_BTN_FIRE] = (
            1.0 if float(btn_probs[_BTN_FIRE].item()) >= float(fire_threshold) else 0.0
        )
    buttons_np = buttons_t.cpu().numpy().astype(np.float32)

    # 3. Weapon & non-combat masking (prevent mid-fight weapon swaps or silencer detachment)
    if mask_combat_only:
        weapon_class = 0
        buttons_np[_BTN_RIGHTCLICK] = 0.0
        buttons_np[_BTN_INSPECT] = 0.0
        buttons_np[_BTN_USE] = 0.0
    elif deterministic or not stochastic_buttons:
        weapon_class = int(torch.argmax(weapon_logits).item())
    else:
        t_w = max(1e-3, float(temperature))
        weapon_class = int(
            torch.distributions.Categorical(logits=weapon_logits / t_w).sample().item()
        )

    return {
        "pitch_bin": pitch_bin,
        "yaw_bin": yaw_bin,
        "buttons": buttons_np,
        "weapon_class": weapon_class,
    }


def _episode_win_score(won: bool | None, deaths: int) -> float | None:
    """Win score for one episode, or None when the outcome is genuinely undecided.

    `terminate_on_ego_death` ends 2v2/3v3 episodes before round_end with `won=None`; dropping
    those would remove early ego deaths from the denominator and inflate the win rate.
    """
    if won is not None:
        return 1.0 if won else 0.0
    return 0.0 if deaths > 0 else None


def _is_duel_1v1(scenario_name: str) -> bool:
    return "_duel_" in scenario_name


def _on_target(info: Mapping[str, Any]) -> bool:
    vis = info.get("live_vis_targets")
    return bool(vis.crosshair_on_enemy) if vis is not None else False


def _require_human_ego(info: Mapping[str, Any], *, display: str, server_url: str) -> None:
    """Refuse to record unless the controlled ego is the real CS2 client on `display`.

    `select_ego_player` falls back to any bot when no human is connected, which yields
    plausible damage/kill stats while the X11 capture shows the main menu or a black screen.
    """
    snap = info.get("snapshot")
    if snap is None:
        raise RuntimeError(f"No server snapshot from {server_url}; cannot verify the ego client.")
    ego_slot = info.get("ego_slot")
    ego = select_ego_player(
        snap,
        ego_slot=int(ego_slot) if ego_slot is not None and int(ego_slot) >= 0 else None,
    )
    if ego is None or ego.is_bot:
        humans = sum(1 for p in snap.players if not p.is_bot)
        raise RuntimeError(
            f"Ego on {server_url} is not a human client (humans={humans}, "
            f"ego={'none' if ego is None else ego.name + ' [bot]'}). The CS2 client on "
            f"{display} is not in the match (main menu or dead); refusing to record."
        )


def _extract_ego_weapon(info: Mapping[str, Any]) -> int:
    snap = info.get("snapshot")
    ego: LivePlayerState | None = None
    if snap is not None:
        ego_slot = info.get("ego_slot")
        ego = select_ego_player(
            snap,
            ego_slot=int(ego_slot) if ego_slot is not None and int(ego_slot) >= 0 else None,
        )
    return int(ego.active_weapon_id) if ego is not None else 0


def record_eval_reel(args: argparse.Namespace) -> Path:
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    policy, ckpt_meta = load_policy_for_reel(args.checkpoint, device=device)
    action_space = ActionSpace(policy.cfg.action_space)
    context_len = int(args.context_len or ckpt_meta["context_len"])

    pitch_centers_t = torch.as_tensor(
        action_space.pitch_centers, dtype=torch.float32, device=device
    )
    yaw_centers_t = torch.as_tensor(action_space.yaw_centers, dtype=torch.float32, device=device)

    scenario_names = tuple(args.scenarios) if args.scenarios else DEFAULT_REEL_SCENARIOS
    scenarios = resolve_scenarios(scenario_names)
    queue = [sc for _ in range(max(1, int(args.repeats))) for sc in scenarios]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts_str = time.strftime("%Y%m%d_%H%M%S")
    ckpt_slug = ckpt_meta["checkpoint_label"].replace("/", "_").replace(" ", "_")
    out_mp4 = Path(args.output) if args.output else out_dir / f"{ckpt_slug}_{ts_str}.mp4"
    out_json = out_mp4.with_suffix(".json")

    hq_video_fps: int | None = args.video_fps
    if args.hq and hq_video_fps is None:
        hq_video_fps = 60
    hq_enabled = hq_video_fps is not None
    host_timescale = (
        float(args.host_timescale) if args.host_timescale is not None else (0.5 if args.hq else 1.0)
    )
    hq_grab_hz = (
        float(args.hq_grab_hz)
        if args.hq_grab_hz is not None
        else (float(hq_video_fps) * host_timescale if hq_video_fps is not None else 0.0)
    )

    env_cfg = LiveCS2EnvConfig(
        server_url=args.server_url,
        step_hz=float(args.fps),
        host_timescale=host_timescale,
        bot_difficulty=int(args.bot_difficulty),
        use_combat_scenarios=True,
        scenario_names=scenario_names,
        pace_realtime=True,
    )
    bridge_cfg = X11BridgeConfig(display=args.display, xauthority=args.xauthority)
    bridge = X11ClientBridge(bridge_cfg)
    env = LiveCS2Env(env_cfg, client_bridge=bridge, action_space=action_space)
    env.shaping_enabled = False

    grabber: BackgroundFrameGrabber | None = None
    if hq_enabled:
        hq_bridge = X11ClientBridge(bridge_cfg)
        grabber = BackgroundFrameGrabber(
            grab_hz=hq_grab_hz,
            capture_fn=hq_bridge.capture_rgb,
            close_fn=hq_bridge.close,
        )
        grabber.start()
        logger.info(
            "HQ mode enabled: host_timescale=%.2f, grab_hz=%.1f wall Hz -> %d fps 1x real-time",
            host_timescale,
            hq_grab_hz,
            hq_video_fps,
        )

    if hq_enabled and hq_video_fps is not None:
        mode_label = f"HQ {hq_video_fps}FPS"
    elif args.deterministic:
        mode_label = "STUDENT · DET"
    elif args.stochastic_buttons:
        mode_label = "STUDENT · STOCH"
    else:
        mode_label = "STUDENT · HYBRID"

    torch.manual_seed(int(args.seed))
    if device.type == "cuda":
        torch.cuda.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))

    ac_dtype = torch.bfloat16 if device.type == "cuda" else None
    ep_results: list[dict[str, Any]] = []
    captured_frames: list[CapturedFrame] = []
    hq_duel_records: list[
        tuple[list[CapturedFrame], list[tuple[float, np.ndarray]], CapturedFrame | None]
    ] = []
    running_damage_sum = 0.0
    running_kills_sum = 0
    running_wins: list[float] = []
    duel_wins: list[float] = []
    gameplay_wall_s = 0.0
    gameplay_steps = 0
    t_start = time.monotonic()

    # Phase 1: Live CS2 capture (no inline PIL/x264 overhead so CS2 runs at full target Hz).
    try:
        for duel_idx, sc in enumerate(queue, start=1):
            logger.info(
                "Capturing duel %d/%d: %s (max_steps=%d)",
                duel_idx,
                len(queue),
                sc.name,
                sc.max_steps,
            )
            obs, info = env.reset(
                options={
                    "scenario": sc,
                    "host_timescale": host_timescale,
                    "bot_difficulty": int(args.bot_difficulty),
                }
            )
            _require_human_ego(info, display=args.display, server_url=args.server_url)

            feat_window: list[torch.Tensor] = []
            prev_act_window: list[dict[str, Any] | None] = []
            last_action: dict[str, Any] | None = None
            prev_ep_dmg = 0.0
            prev_ep_dmg_taken = 0.0
            prev_ep_kills = 0
            saw_death = False

            ep_steps = 0
            ep_t0 = time.monotonic()
            duel_first_frame = True
            duel_ticks: list[CapturedFrame] = []
            last_cap: CapturedFrame | None = None
            if grabber is not None:
                grabber.begin_duel()

            while True:
                tick_wall_ts = time.monotonic()
                rgb_raw = obs["rgb"].copy()
                rgb_t = torch.from_numpy(rgb_raw).to(device=device).permute(2, 0, 1).unsqueeze(0)

                with (
                    torch.inference_mode(),
                    torch.autocast(
                        device_type=device.type,
                        dtype=ac_dtype,
                        enabled=ac_dtype is not None,
                    ),
                ):
                    frame_feat, spatial_map, hm_logits = policy._encode_frames_with_hm(rgb_t)
                    if hm_logits is None and policy.cfg.use_aux_heads:
                        hm_logits = policy.aux_heatmap_head(spatial_map).squeeze(1)

                    feat_window.append(frame_feat[0])
                    prev_act_window.append(last_action)
                    if len(feat_window) > context_len:
                        feat_window.pop(0)
                        prev_act_window.pop(0)

                    seq_feats = torch.stack(feat_window, dim=0).unsqueeze(0)
                    valid_frames = torch.ones(
                        (1, len(feat_window)), device=device, dtype=torch.bool
                    )
                    prev_batch = _build_prev_action_single(prev_act_window, action_space, device)
                    out = policy.forward_from_frame_features(
                        seq_feats,
                        prev_action=prev_batch,
                        valid_frames=valid_frames,
                        return_aux=policy.cfg.use_aux_heads,
                    )

                last_out = {k: v[:, -1] for k, v in out.items()}
                action = decode_eval_action(
                    last_out,
                    deterministic=bool(args.deterministic),
                    deterministic_aim=bool(args.deterministic_aim),
                    aim_temperature=float(args.aim_temperature),
                    fire_threshold=float(args.fire_threshold),
                    button_threshold=float(args.button_threshold),
                    stochastic_buttons=bool(args.stochastic_buttons),
                    temperature=float(args.temperature),
                    mask_combat_only=bool(args.mask_combat_only),
                )
                buttons_np = action["buttons"]

                # Policy telemetry
                yaw_probs = F.softmax(last_out["yaw_logits"][0].float(), dim=-1)
                pitch_probs = F.softmax(last_out["pitch_logits"][0].float(), dim=-1)
                e_yaw = float((yaw_probs * yaw_centers_t).sum().item())
                e_pitch = float((pitch_probs * pitch_centers_t).sum().item())
                fire_p = float(
                    torch.sigmoid(last_out["button_logits"][0, _BTN_FIRE].float()).item()
                )

                enemy_los_p = (
                    float(torch.sigmoid(last_out["aux_enemy_los_logits"][0].float()).item())
                    if "aux_enemy_los_logits" in last_out
                    else 0.0
                )

                hm_np: np.ndarray | None = None
                hm_peak = 0.0
                hm_peak_yx: tuple[int, int] | None = None
                if hm_logits is not None:
                    hm_sig = torch.sigmoid(hm_logits[0].float())
                    hm_np = hm_sig.cpu().numpy()
                    hm_peak = float(hm_np.max())
                    flat_idx = int(np.argmax(hm_np))
                    hm_peak_yx = (flat_idx // hm_np.shape[1], flat_idx % hm_np.shape[1])

                # Step environment
                frame_on_target = _on_target(info)
                next_obs, _rew, terminated, truncated, step_info = env.step(action)
                ep_steps += 1
                last_action = action

                # Detect combat events for HUD popups
                cur_ep_dmg = float(step_info.get("episode_damage", prev_ep_dmg))
                cur_ep_dmg_taken = float(step_info.get("episode_damage_taken", prev_ep_dmg_taken))
                cur_ep_kills = int(step_info.get("episode_kills", prev_ep_kills))
                dmg_dealt_ev = cur_ep_dmg - prev_ep_dmg if cur_ep_dmg > prev_ep_dmg + 0.5 else 0.0
                dmg_taken_ev = (
                    cur_ep_dmg_taken - prev_ep_dmg_taken
                    if cur_ep_dmg_taken > prev_ep_dmg_taken + 0.5
                    else 0.0
                )
                kill_ev = cur_ep_kills > prev_ep_kills
                death_ev = False
                if not bool(step_info.get("ego_alive", True)) and not saw_death:
                    saw_death = True
                    death_ev = True

                prev_ep_dmg = cur_ep_dmg
                prev_ep_dmg_taken = cur_ep_dmg_taken
                prev_ep_kills = cur_ep_kills
                weapon_id = _extract_ego_weapon(step_info)

                # Running metrics for footer (including in-progress duel)
                n_eps_display = len(ep_results) + 1
                cur_dmg_per_ep = (running_damage_sum + cur_ep_dmg) / n_eps_display
                cur_kills_total = running_kills_sum + cur_ep_kills
                cur_kills_per_ep = cur_kills_total / n_eps_display
                cur_win_rate = (
                    float(sum(running_wins) / len(running_wins)) if running_wins else None
                )
                ep_game_time_s = (time.monotonic() - ep_t0) * host_timescale

                cap = CapturedFrame(
                    rgb_raw=rgb_raw,
                    duel_idx=duel_idx,
                    duel_total=len(queue),
                    scenario_name=sc.name,
                    ep_time_s=ep_game_time_s,
                    ep_max_s=sc.max_steps / float(args.fps),
                    weapon_id=weapon_id,
                    heatmap=hm_np,
                    hm_peak=hm_peak,
                    hm_peak_yx=hm_peak_yx,
                    e_yaw=e_yaw,
                    e_pitch=e_pitch,
                    fire_p=fire_p,
                    enemy_los_p=enemy_los_p,
                    on_target=frame_on_target,
                    buttons=buttons_np.copy(),
                    running_dmg_per_ep=cur_dmg_per_ep,
                    running_kills_total=cur_kills_total,
                    running_kills_per_ep=cur_kills_per_ep,
                    running_win_rate=cur_win_rate,
                    duel_start=duel_first_frame,
                    dmg_dealt_event=dmg_dealt_ev,
                    dmg_taken_event=dmg_taken_ev,
                    kill_event=kill_ev,
                    death_event=death_ev,
                    wall_ts=tick_wall_ts,
                )
                duel_first_frame = False
                duel_ticks.append(cap)
                last_cap = cap

                if terminated or truncated:
                    duel_video = grabber.end_duel() if grabber is not None else []
                    duel_wall_s = max(1e-3, time.monotonic() - ep_t0)
                    gameplay_wall_s += duel_wall_s
                    gameplay_steps += ep_steps
                    won = step_info.get("ego_won_round")
                    ep_deaths = int(step_info.get("episode_deaths", 0))
                    running_damage_sum += cur_ep_dmg
                    running_kills_sum += cur_ep_kills
                    win_score = _episode_win_score(won, ep_deaths)
                    if win_score is not None:
                        running_wins.append(win_score)
                        if _is_duel_1v1(sc.name):
                            duel_wins.append(win_score)
                    ep_results.append(
                        {
                            "duel_idx": duel_idx,
                            "scenario": sc.name,
                            "steps": ep_steps,
                            "wall_s": round(duel_wall_s, 2),
                            "hq_frames_grabbed": len(duel_video),
                            "damage": cur_ep_dmg,
                            "damage_taken": cur_ep_dmg_taken,
                            "kills": cur_ep_kills,
                            "deaths": ep_deaths,
                            "won": won,
                        }
                    )
                    logger.info(
                        "  Duel %d done (%s): steps=%d (%.1fs, %.1f Hz%s) dmg=%.1f kills=%d won=%s",
                        duel_idx,
                        sc.name,
                        ep_steps,
                        duel_wall_s,
                        ep_steps / duel_wall_s,
                        f", hq_grab={len(duel_video)}" if hq_enabled else "",
                        cur_ep_dmg,
                        cur_ep_kills,
                        won,
                    )

                    # Brief 0.6s post-duel hold marker (rendered offline at output_fps)
                    final_cap: CapturedFrame | None = None
                    if last_cap is not None:
                        final_cap = CapturedFrame(
                            rgb_raw=next_obs["rgb"].copy(),
                            duel_idx=last_cap.duel_idx,
                            duel_total=last_cap.duel_total,
                            scenario_name=last_cap.scenario_name,
                            ep_time_s=last_cap.ep_time_s,
                            ep_max_s=last_cap.ep_max_s,
                            weapon_id=last_cap.weapon_id,
                            heatmap=last_cap.heatmap,
                            hm_peak=last_cap.hm_peak,
                            hm_peak_yx=last_cap.hm_peak_yx,
                            e_yaw=last_cap.e_yaw,
                            e_pitch=last_cap.e_pitch,
                            fire_p=last_cap.fire_p,
                            enemy_los_p=last_cap.enemy_los_p,
                            on_target=_on_target(step_info),
                            buttons=last_cap.buttons,
                            running_dmg_per_ep=running_damage_sum / len(ep_results),
                            running_kills_total=running_kills_sum,
                            running_kills_per_ep=running_kills_sum / len(ep_results),
                            running_win_rate=(
                                float(sum(running_wins) / len(running_wins))
                                if running_wins
                                else None
                            ),
                            wall_ts=time.monotonic(),
                        )

                    if hq_enabled:
                        hq_duel_records.append((duel_ticks, duel_video, final_cap))
                    else:
                        captured_frames.extend(duel_ticks)
                        if final_cap is not None:
                            captured_frames.append(final_cap)
                    break

                obs = next_obs
                info = step_info
    finally:
        if grabber is not None:
            grabber.close()
        env.close()

    # Phase 2: Compute output FPS & assemble final render timeline (standard 16 fps or HQ 60 fps).
    effective_capture_fps = (
        gameplay_steps / max(1e-3, gameplay_wall_s) if gameplay_steps > 0 else float(args.fps)
    )
    if hq_enabled and hq_video_fps is not None:
        output_fps = int(hq_video_fps)
        captured_frames = []
        for duel_ticks, duel_video, final_cap in hq_duel_records:
            synced = build_hq_render_frames(
                duel_ticks,
                duel_video,
                video_fps=output_fps,
                host_timescale=host_timescale,
                playback_speed=float(args.playback_speed),
            )
            captured_frames.extend(synced)
            if final_cap is not None:
                captured_frames.append(final_cap)
        logger.info(
            "Rendering %d HQ frames offline at %d fps (policy=%.2f Hz, host_timescale=%.2f, "
            "grab_hz=%.1f, playback_speed=%.2fx)",
            len(captured_frames),
            output_fps,
            effective_capture_fps,
            host_timescale,
            hq_grab_hz,
            float(args.playback_speed),
        )
    else:
        realtime_game_fps = effective_capture_fps / max(0.1, host_timescale)
        output_fps = max(1, min(60, int(round(realtime_game_fps * float(args.playback_speed)))))
        logger.info(
            "Rendering %d captured frames offline: capture=%.2f Hz, host_timescale=%.2f, "
            "playback_speed=%.2fx -> output_fps=%d",
            len(captured_frames),
            effective_capture_fps,
            host_timescale,
            float(args.playback_speed),
            output_fps,
        )

    renderer = HighlightReelRenderer(
        checkpoint_label=ckpt_meta["checkpoint_label"],
        mode_label=mode_label,
        fps=float(output_fps),
        fire_threshold=float(args.fire_threshold),
    )
    writer = MP4Writer(out_mp4, width=CANVAS_W, height=CANVAS_H, fps=output_fps)
    hold_extra = max(0, int(round(0.6 * output_fps)) - 1)
    try:
        for idx_f, cap in enumerate(captured_frames):
            if cap.duel_start:
                renderer.reset_duel_fx()
            if cap.dmg_dealt_event > 0.0:
                renderer.trigger_damage_dealt(cap.dmg_dealt_event)
            if cap.dmg_taken_event > 0.0:
                renderer.trigger_damage_taken(cap.dmg_taken_event)
            if cap.kill_event:
                renderer.trigger_kill(cap.weapon_id)
            if cap.death_event:
                renderer.trigger_death()

            is_duel_end_hold = (
                idx_f + 1 == len(captured_frames) or captured_frames[idx_f + 1].duel_start
            )
            reps = (1 + hold_extra) if is_duel_end_hold else 1
            for _ in range(reps):
                frame_out = renderer.render_frame(
                    rgb_raw=cap.rgb_raw,
                    duel_idx=cap.duel_idx,
                    duel_total=cap.duel_total,
                    scenario_name=cap.scenario_name,
                    ep_time_s=cap.ep_time_s,
                    ep_max_s=cap.ep_max_s,
                    heatmap=cap.heatmap,
                    hm_peak=cap.hm_peak,
                    hm_peak_yx=cap.hm_peak_yx,
                    e_yaw=cap.e_yaw,
                    e_pitch=cap.e_pitch,
                    fire_p=cap.fire_p,
                    enemy_los_p=cap.enemy_los_p,
                    on_target=cap.on_target,
                    buttons=cap.buttons,
                    running_dmg_per_ep=cap.running_dmg_per_ep,
                    running_kills_total=cap.running_kills_total,
                    running_kills_per_ep=cap.running_kills_per_ep,
                    running_win_rate=cap.running_win_rate,
                )
                writer.write(frame_out)
    finally:
        writer.close()

    n_eps = max(1, len(ep_results))
    eval_dmg_per_ep = running_damage_sum / n_eps
    eval_kills_per_ep = running_kills_sum / n_eps
    eval_deaths_per_ep = sum(e["deaths"] for e in ep_results) / n_eps
    eval_win_rate = float(sum(running_wins) / len(running_wins)) if running_wins else 0.0
    duel_1v1_win_rate = float(sum(duel_wins) / len(duel_wins)) if duel_wins else None
    duration_s = writer.frame_count / float(output_fps)
    size_mb = out_mp4.stat().st_size / (1024.0 * 1024.0) if out_mp4.exists() else 0.0

    summary = {
        "file": out_mp4.name,
        "checkpoint": ckpt_meta["checkpoint_label"],
        "checkpoint_path": ckpt_meta["checkpoint_path"],
        "update": ckpt_meta["update"],
        "global_env_steps": ckpt_meta["global_env_steps"],
        "eval_dmg_per_ep": round(eval_dmg_per_ep, 2),
        "eval_kills_per_ep": round(eval_kills_per_ep, 3),
        "eval_deaths_per_ep": round(eval_deaths_per_ep, 3),
        "eval_win_rate": round(eval_win_rate, 4),
        "eval_win_rate_episodes": len(running_wins),
        "duel_1v1_win_rate": (
            round(duel_1v1_win_rate, 4) if duel_1v1_win_rate is not None else None
        ),
        "episodes": len(ep_results),
        "total_kills": running_kills_sum,
        "total_damage": round(running_damage_sum, 1),
        "frames": writer.frame_count,
        "fps": float(output_fps),
        "hq_mode": bool(hq_enabled),
        "hq_grab_hz": round(hq_grab_hz, 2) if hq_enabled else None,
        "effective_capture_fps": round(effective_capture_fps, 2),
        "host_timescale": host_timescale,
        "playback_speed": float(args.playback_speed),
        "duration_s": round(duration_s, 2),
        "size_mb": round(size_mb, 2),
        "record_elapsed_s": round(time.monotonic() - t_start, 2),
        "timestamp": time.time(),
        "deterministic": bool(args.deterministic),
        "deterministic_aim": bool(args.deterministic_aim or args.deterministic),
        "aim_temperature": float(args.aim_temperature),
        "fire_threshold": float(args.fire_threshold),
        "button_threshold": float(args.button_threshold),
        "stochastic_buttons": bool(args.stochastic_buttons),
        "mask_combat_only": bool(args.mask_combat_only),
        "temperature": float(args.temperature),
        "scenarios": list(scenario_names),
        "episode_results": ep_results,
    }
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        "Saved highlight reel %s (%.1fs, %.2f MB) | dmg/ep=%.1f kills/ep=%.2f win=%.0f%%",
        out_mp4,
        duration_s,
        size_mb,
        eval_dmg_per_ep,
        eval_kills_per_ep,
        eval_win_rate * 100.0,
    )
    return out_mp4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Record side-by-side CS2 AI eval highlight reel (Live POV | AI Vision POV)."
    )
    parser.add_argument("--checkpoint", required=True, help="Path to DAgger or PPO .pt checkpoint.")
    parser.add_argument(
        "--server-url",
        default="http://127.0.0.1:27108",
        help="CS2RLBridge HTTP URL (default: eval worker w9 at 27108).",
    )
    parser.add_argument("--display", default=":19", help="X11 display (default: :19 for w9).")
    parser.add_argument("--xauthority", default=None, help="Optional XAUTHORITY path.")
    parser.add_argument("--output-dir", default="runs/replays", help="Directory for MP4 + JSON.")
    parser.add_argument("--output", default=None, help="Explicit output .mp4 path.")
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=None,
        help="Scenario names (default: 6 Dust2 CT combat scenarios).",
    )
    parser.add_argument("--repeats", type=int, default=2, help="Repeats per scenario (default: 2).")
    parser.add_argument(
        "--fps", type=float, default=16.0, help="Target live policy Hz (default: 16)."
    )
    parser.add_argument(
        "--hq",
        action="store_true",
        help="Opt-in showcase 60 fps mode (host_timescale=0.5 + 30 Hz background X11 grabber -> 60 fps MP4).",
    )
    parser.add_argument(
        "--video-fps",
        type=int,
        default=None,
        help="Explicit HQ output video FPS (e.g. 60). Enables background high-FPS grabber.",
    )
    parser.add_argument(
        "--hq-grab-hz",
        type=float,
        default=None,
        help="Wall-clock Hz for HQ background X11 grabber (default: video_fps * host_timescale).",
    )
    parser.add_argument(
        "--host-timescale",
        type=float,
        default=None,
        help="CS2 host_timescale (default: 0.5 with --hq, else 1.0).",
    )
    parser.add_argument(
        "--playback-speed",
        type=float,
        default=1.0,
        help="Output MP4 playback speed relative to real-time CS2 (default: 1.0; e.g. 0.75 for slow-mo).",
    )
    parser.add_argument("--bot-difficulty", type=int, default=1, help="CS2 bot difficulty.")
    parser.add_argument(
        "--deterministic", action="store_true", help="Greedy argmax across all heads."
    )
    parser.add_argument(
        "--deterministic-aim",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use greedy argmax for pitch/yaw bins (overrides --aim-temperature).",
    )
    parser.add_argument(
        "--aim-temperature",
        type=float,
        default=0.25,
        help="Sampling temperature for quantized pitch/yaw bins (default: 0.25; <=0 uses argmax).",
    )
    parser.add_argument(
        "--fire-threshold",
        type=float,
        default=0.35,
        help="Calibrated probability threshold for firing in hybrid mode (default: 0.35).",
    )
    parser.add_argument(
        "--button-threshold",
        type=float,
        default=0.50,
        help="Probability threshold for WASD/crouch/other buttons in hybrid mode (default: 0.50).",
    )
    parser.add_argument(
        "--stochastic-buttons",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Sample Bernoulli buttons stochastically instead of thresholded hybrid decoding.",
    )
    parser.add_argument(
        "--mask-combat-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Hard-mask weapon_class=0 and inspect/use/rightclick=0 for rifle duels (default: true).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Sampling temperature when --stochastic-buttons is enabled (default: 1.0).",
    )
    parser.add_argument("--context-len", type=int, default=None, help="Override temporal window.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--device", default=None, help="Torch device (default: cuda if available).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    record_eval_reel(args)


if __name__ == "__main__":
    main()
