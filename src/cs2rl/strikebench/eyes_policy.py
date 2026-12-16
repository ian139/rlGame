"""Eyes + Brain V2 Visual RL Policy for StrikeBench 2 (Apple Silicon MPS).

Frozen (or top-block fine-tuned) `gate_mix_s0` DINOv2-S enemy detector ("Eyes") extracts:
1. Top-3 NMS enemy detections `[score, u - 0.5, v - 0.5, log_dist, height]` (15-d)
2. 4x6 adaptive-pooled spatial patch context from DINOv2-S tokens (384x4x6)

Combined with 100% legal Self-HUD telemetry (ego-frame velocity for counter-strafing,
live AK/M4 recoil `punch_pitch`/`punch_yaw`, `shots_fired`, `inaccuracy`, weapon ID,
clip, reload, crouch, HP, team side) and a direct residual Aim+Spray skip branch into
the action heads, enabling sub-degree pixel flicks, counter-strafing, and AK/M4 spray control.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from cs2rl.data.schema import BUTTON_INDEX, NUM_BUTTONS
from cs2rl.models.perception import PerceptionConfig, PerceptionNet
from cs2rl.sim.env import PF, FastSimVecEnv
from cs2rl.strikebench.agents import AgentResponse, TacticalAgent, TokenUsage
from cs2rl.strikebench.observer import LegalBriefing
from cs2rl.strikebench.orders import TacticalOrder
from cs2rl.strikebench.perception_probe import DEFAULT_GATE_MIX_CKPT

ACTIVE_BUTTON_NAMES: tuple[str, ...] = (
    "fire",
    "forward",
    "back",
    "left",
    "right",
    "duck",
    "use",
)
ACTIVE_BUTTON_INDICES: tuple[int, ...] = tuple(BUTTON_INDEX[b] for b in ACTIVE_BUTTON_NAMES)
NUM_ACTIVE_BUTTONS: int = len(ACTIVE_BUTTON_NAMES)

MAX_YAW_STEP_DEG: float = 25.0
MAX_PITCH_STEP_DEG: float = 12.0
TOP_K_DET: int = 3
DET_FEAT_DIM: int = TOP_K_DET * 5  # 15
SELF_HUD_DIM: int = 28
PREV_ACT_DIM: int = 2 + NUM_ACTIVE_BUTTONS  # 9
SPATIAL_H: int = 3
SPATIAL_W: int = 8

_TAN_HALF_FOV_H: float = math.tan(math.radians(106.260205) * 0.5)
_TAN_HALF_FOV_V: float = _TAN_HALF_FOV_H / (16.0 / 9.0)
_A_SITE_XYZ = (1104.0, 2480.0, 96.0)
_B_SITE_XYZ = (-1616.0, 2560.0, 0.0)
_A_LONG_XYZ = (1280.0, 1280.0, 0.0)
_MID_XYZ = (-400.0, 1650.0, -124.0)
_B_TUN_XYZ = (-1820.0, 1750.0, 0.0)
_A_SITE_XY = (1104.0, 2480.0)
_B_SITE_XY = (-1616.0, 2560.0)


def _legal_static_compass(
    px: float,
    py: float,
    pz: float,
    yaw_deg: float,
    speed: float,
    is_t: bool,
    bomb_planted: bool,
    bomb_xyz: tuple[float, float, float],
) -> tuple[float, float, float, float]:
    """Compute 100% legal static-map Dust II waypoint compass `(wp_fwd, wp_left, look_yaw_norm, stuck)`.

    Uses ONLY own position, static Dust II geometry, and public bomb HUD (zero enemy state).
    """
    from cs2rl.sim.nav import get_navigator

    nav = get_navigator()
    if bomb_planted:
        goal = bomb_xyz
    elif is_t:
        if px < -900.0:
            goal = _B_SITE_XYZ
        else:
            goal = _A_SITE_XYZ
    else:
        # CT legal patrol of active Dust II lane chokepoints (never enemy coords)
        if px > 400.0:
            goal = _A_LONG_XYZ
        elif px < -900.0:
            goal = _B_TUN_XYZ
        else:
            goal = _MID_XYZ

    route = nav.route((px, py, pz), goal, lookahead=3, look_nodes=48)
    if route is None:
        s_near = nav.nearest((px, py, pz))
        g_near = nav.nearest(goal)
        if s_near is not None and g_near is not None:
            route = nav.route(s_near, g_near, lookahead=3, look_nodes=48)
    if route is not None:
        wp, lk = route[0], route[1]
    else:
        wp = goal
        lk = goal

    wx, wy = float(wp[0]) - px, float(wp[1]) - py
    lx, ly = float(lk[0]) - px, float(lk[1]) - py
    wp_ang = math.degrees(math.atan2(wy, wx))
    lk_ang = math.degrees(math.atan2(ly, lx))
    wp_rel = math.radians(((wp_ang - yaw_deg + 180.0) % 360.0) - 180.0)
    lk_err = (((lk_ang - yaw_deg + 180.0) % 360.0) - 180.0) / 90.0
    stuck = 1.0 if speed < 35.0 else 0.0
    return (
        float(math.cos(wp_rel)),
        float(math.sin(wp_rel)),
        float(max(-2.0, min(2.0, lk_err))),
        stuck,
    )


def extract_legal_self_hud_batch(env: FastSimVecEnv, slot: int = 0) -> np.ndarray:
    """Extract `(num_envs, 28)` 100% legal self-HUD + minimap + static-map compass (no enemy state)."""
    from cs2rl.sim.env import GF

    p = env.players[:, slot]  # (B, F)
    g = env.globals  # (B, G)
    yaw_deg = p[:, PF["yaw"]]
    yaw_rad = np.radians(yaw_deg)
    vx = p[:, PF["vel"]]
    vy = p[:, PF["vel"] + 1]
    cy, sy = np.cos(yaw_rad), np.sin(yaw_rad)
    fwd_v = (vx * cy + vy * sy) / 250.0
    left_v = (-vx * sy + vy * cy) / 250.0
    spd_raw = np.hypot(vx, vy)
    spd = spd_raw / 250.0

    punch_p = np.clip(p[:, PF["punch_pitch"]] / 6.0, -2.0, 2.0)
    punch_y = np.clip(p[:, PF["punch_yaw"]] / 6.0, -2.0, 2.0)
    shots = np.clip(p[:, PF["shots_fired"]] / 15.0, 0.0, 2.0)
    inacc = np.clip(p[:, PF["inaccuracy"]] * 20.0, 0.0, 3.0)

    wpn = p[:, PF["weapon"]].astype(np.int64)
    is_ak = (wpn == 7).astype(np.float32)
    is_m4 = np.isin(wpn, [16, 60]).astype(np.float32)

    clip = np.clip(p[:, PF["clip"]] / 30.0, 0.0, 1.0)
    reloading = (p[:, PF["reloading"]] > 0.5).astype(np.float32)
    duck = np.clip(p[:, PF["duck"]], 0.0, 1.0)
    hp = np.clip(p[:, PF["health"]] / 100.0, 0.0, 1.0)
    is_t = (p[:, PF["team"]].astype(np.int64) == 2).astype(np.float32)

    px = p[:, PF["pos"]]
    py = p[:, PF["pos"] + 1]
    pz = p[:, PF["pos"] + 2]
    pitch_n = np.clip(p[:, PF["pitch"]] / 90.0, -1.0, 1.0)
    bomb_planted = (g[:, GF["bomb_state"]].astype(np.int64) == 3).astype(np.float32)
    has_bomb = (g[:, GF["bomb_carrier"]].astype(np.int64) == slot).astype(np.float32)
    dist_a = np.hypot(px - _A_SITE_XY[0], py - _A_SITE_XY[1]) / 3000.0
    dist_b = np.hypot(px - _B_SITE_XY[0], py - _B_SITE_XY[1]) / 3000.0

    b_n = env.num_envs
    wp_f = np.zeros(b_n, dtype=np.float32)
    wp_l = np.zeros(b_n, dtype=np.float32)
    lk_e = np.zeros(b_n, dtype=np.float32)
    stk = np.zeros(b_n, dtype=np.float32)
    for i in range(b_n):
        bxyz = (float(g[i, GF["bomb_pos"]]), float(g[i, GF["bomb_pos"] + 1]), float(g[i, GF["bomb_pos"] + 2]))
        wp_f[i], wp_l[i], lk_e[i], stk[i] = _legal_static_compass(
            float(px[i]), float(py[i]), float(pz[i]), float(yaw_deg[i]),
            float(spd_raw[i]), bool(is_t[i] > 0.5), bool(bomb_planted[i] > 0.5), bxyz,
        )

    return np.stack(
        [
            fwd_v, left_v, spd, punch_p, punch_y, shots, inacc, is_ak, is_m4,
            clip, reloading, duck, hp, is_t,
            px / 2500.0, py / 2500.0, pz / 300.0, cy, sy, pitch_n,
            bomb_planted, has_bomb, dist_a, dist_b,
            wp_f, wp_l, lk_e, stk,
        ],
        axis=-1,
    ).astype(np.float32)


def extract_legal_self_hud_single(env: FastSimVecEnv, b: int, slot: int) -> np.ndarray:
    """Extract `(28,)` 100% legal self-HUD + minimap + static-map compass for `(env[b], slot)`."""
    from cs2rl.sim.env import GF

    r = env.players[b, slot]
    g = env.globals[b]
    yaw_deg = float(r[PF["yaw"]])
    yaw_rad = math.radians(yaw_deg)
    vx, vy = float(r[PF["vel"]]), float(r[PF["vel"] + 1])
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    fwd_v = (vx * cy + vy * sy) / 250.0
    left_v = (-vx * sy + vy * cy) / 250.0
    spd_raw = math.hypot(vx, vy)
    spd = spd_raw / 250.0
    wpn = int(r[PF["weapon"]])
    px, py, pz = float(r[PF["pos"]]), float(r[PF["pos"] + 1]), float(r[PF["pos"] + 2])
    is_t = int(r[PF["team"]]) == 2
    bp = int(g[GF["bomb_state"]]) == 3
    bxyz = (float(g[GF["bomb_pos"]]), float(g[GF["bomb_pos"] + 1]), float(g[GF["bomb_pos"] + 2]))
    wp_f, wp_l, lk_e, stk = _legal_static_compass(px, py, pz, yaw_deg, spd_raw, is_t, bp, bxyz)
    return np.array(
        [
            fwd_v,
            left_v,
            spd,
            max(-2.0, min(2.0, float(r[PF["punch_pitch"]]) / 6.0)),
            max(-2.0, min(2.0, float(r[PF["punch_yaw"]]) / 6.0)),
            max(0.0, min(2.0, float(r[PF["shots_fired"]]) / 15.0)),
            max(0.0, min(3.0, float(r[PF["inaccuracy"]]) * 20.0)),
            1.0 if wpn == 7 else 0.0,
            1.0 if wpn in (16, 60) else 0.0,
            max(0.0, min(1.0, float(r[PF["clip"]]) / 30.0)),
            1.0 if float(r[PF["reloading"]]) > 0.5 else 0.0,
            max(0.0, min(1.0, float(r[PF["duck"]]))),
            max(0.0, min(1.0, float(r[PF["health"]]) / 100.0)),
            1.0 if is_t else 0.0,
            px / 2500.0,
            py / 2500.0,
            pz / 300.0,
            cy,
            sy,
            max(-1.0, min(1.0, float(r[PF["pitch"]]) / 90.0)),
            1.0 if bp else 0.0,
            1.0 if int(g[GF["bomb_carrier"]]) == slot else 0.0,
            math.hypot(px - _A_SITE_XY[0], py - _A_SITE_XY[1]) / 3000.0,
            math.hypot(px - _B_SITE_XY[0], py - _B_SITE_XY[1]) / 3000.0,
            wp_f,
            wp_l,
            lk_e,
            stk,
        ],
        dtype=np.float32,
    )


class FrozenEyesEncoder(nn.Module):
    """Frozen `gate_mix_s0` DINOv2-S feature & enemy-detection extractor."""

    def __init__(self, ckpt_path: str = DEFAULT_GATE_MIX_CKPT) -> None:
        super().__init__()
        self.ckpt_path = str(ckpt_path)
        ck = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
        cfg_d = ck.get("config") or {}
        cfg = PerceptionConfig(
            **{k: v for k, v in cfg_d.items() if k in PerceptionConfig.__dataclass_fields__}
        )
        self.net = PerceptionNet(cfg)
        self.net.load_state_dict(ck["model"], strict=True)
        self.net.eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.img_height = cfg.img_height
        self.img_width = cfg.img_width
        self.grid = self.net.grid
        self.out_grid = self.net.out_grid

    @torch.no_grad()
    def extract(
        self,
        rgb_nchw: torch.Tensor,
        *,
        spatial_hw: tuple[int, int] = (SPATIAL_H, SPATIAL_W),
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract `(det_feats (N, 15), spatial_grid (N, 384, sh, sw))` from `(N, 3, H, W)` uint8/float."""
        net = self.net
        x = rgb_nchw.float() / 255.0 if not rgb_nchw.is_floating_point() else rgb_nchw.float()
        x = (x - net.rgb_mean) / net.rgb_std
        feats = net.backbone.forward_features(x)[:, net.num_prefix_tokens :, :]
        n, _, dim = feats.shape
        fmap = feats.transpose(1, 2).reshape(n, dim, self.grid[0], self.grid[1])
        spatial_grid = F.adaptive_avg_pool2d(fmap, spatial_hw)

        h = net.decoder(fmap)
        score = torch.sigmoid(net.head_score(h)[:, 0])  # (N, gh, gw)
        offset = torch.sigmoid(net.head_offset(h))  # (N, 2, gh, gw)
        log_dist = net.head_dist(h)[:, 0]  # (N, gh, gw)
        height = net.head_height(h)[:, 0]  # (N, gh, gw)

        # 3x3 max-pool NMS so top-K detections represent distinct peaks
        pooled = F.max_pool2d(score.unsqueeze(1), kernel_size=3, stride=1, padding=1).squeeze(1)
        nms_score = score * (score == pooled).float()
        gh, gw = self.out_grid
        flat_sc = nms_score.reshape(n, -1)
        top_sc, top_idx = torch.topk(flat_sc, k=TOP_K_DET, dim=1)
        iy = top_idx // gw
        ix = top_idx % gw

        b_idx = torch.arange(n, device=x.device).unsqueeze(1).expand(-1, TOP_K_DET)
        off_x = offset[b_idx, 0, iy, ix]
        off_y = offset[b_idx, 1, iy, ix]
        u = (ix.float() + off_x) / float(gw)
        v = (iy.float() + off_y) / float(gh)
        # Convert pixel (u, v) to exact CS2 angular offsets in degrees (yaw left+, pitch down+)
        det_yaw_deg = -torch.rad2deg(torch.atan((2.0 * u - 1.0) * _TAN_HALF_FOV_H)) / 30.0
        det_pitch_deg = torch.rad2deg(torch.atan((2.0 * v - 1.0) * _TAN_HALF_FOV_V)) / 15.0
        ld = log_dist[b_idx, iy, ix].clamp(-3.0, 3.0)
        ht = height[b_idx, iy, ix].clamp(-3.0, 3.0)

        gate = (top_sc > 0.12).float()
        det = torch.stack([top_sc, det_yaw_deg * gate, det_pitch_deg * gate, ld * gate, ht * gate], dim=-1)
        return det.reshape(n, DET_FEAT_DIM), spatial_grid


class EyesBrainPolicy(nn.Module):
    """V2 GRU actor-critic with legal Self-HUD + direct Aim/Spray skip connection."""

    def __init__(
        self,
        hidden_dim: int = 256,
        *,
        use_hud: bool = True,
        spatial_hw: tuple[int, int] = (SPATIAL_H, SPATIAL_W),
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.use_hud = bool(use_hud)
        self.spatial_hw = (int(spatial_hw[0]), int(spatial_hw[1]))
        sh, sw = self.spatial_hw
        self.hud_dim = SELF_HUD_DIM if self.use_hud else 0

        self.spatial_proj = nn.Sequential(
            nn.Conv2d(384, 32, kernel_size=1),
            nn.GELU(),
        )
        in_dim = DET_FEAT_DIM + 32 * sh * sw + self.hud_dim + PREV_ACT_DIM
        self.in_mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
        )
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)

        # Direct Aim + Spray + Counter-Strafe skip branch from detections + self HUD
        skip_in = DET_FEAT_DIM + self.hud_dim + PREV_ACT_DIM
        self.aim_skip = nn.Sequential(
            nn.LayerNorm(skip_in),
            nn.Linear(skip_in, 128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.GELU(),
        )
        head_in = hidden_dim + 128
        self.aim_mean = nn.Linear(head_in, 2)
        self.aim_log_std = nn.Parameter(torch.tensor([-2.8, -3.2], dtype=torch.float32))
        self.btn_logits = nn.Linear(head_in, NUM_ACTIVE_BUTTONS)
        self.value_head = nn.Linear(head_in, 1)

        nn.init.orthogonal_(self.aim_mean.weight, gain=0.1)
        nn.init.zeros_(self.aim_mean.bias)
        nn.init.orthogonal_(self.value_head.weight, gain=0.1)
        nn.init.zeros_(self.value_head.bias)

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(1, batch_size, self.hidden_dim, device=device)

    def forward(
        self,
        det_feats: torch.Tensor,
        spatial_grid: torch.Tensor,
        prev_act: torch.Tensor,
        hidden: torch.Tensor | None = None,
        self_hud: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        single = det_feats.ndim == 2
        if single:
            det_feats = det_feats.unsqueeze(1)
            spatial_grid = spatial_grid.unsqueeze(1)
            prev_act = prev_act.unsqueeze(1)
            if self_hud is not None:
                self_hud = self_hud.unsqueeze(1)
        b, t = det_feats.shape[:2]
        sh, sw = self.spatial_hw
        sp = self.spatial_proj(spatial_grid.reshape(b * t, 384, sh, sw)).reshape(b, t, -1)

        if self.use_hud:
            if self_hud is None:
                self_hud = torch.zeros(b, t, SELF_HUD_DIM, device=det_feats.device, dtype=det_feats.dtype)
            x = torch.cat([det_feats, sp, self_hud, prev_act], dim=-1)
            skip_x = torch.cat([det_feats, self_hud, prev_act], dim=-1)
        else:
            x = torch.cat([det_feats, sp, prev_act], dim=-1)
            skip_x = torch.cat([det_feats, prev_act], dim=-1)

        x = self.in_mlp(x)
        if hidden is None:
            hidden = self.init_hidden(b, x.device)
        gru_out, next_h = self.gru(x, hidden)
        skip_out = self.aim_skip(skip_x)
        fused = torch.cat([gru_out, skip_out], dim=-1)

        aim_mean = torch.tanh(self.aim_mean(fused))
        aim_std = torch.exp(self.aim_log_std.clamp(-3.5, 0.2)).view(1, 1, 2).expand_as(aim_mean)
        btn_logits = self.btn_logits(fused)
        value = self.value_head(fused).squeeze(-1)

        if single:
            aim_mean = aim_mean.squeeze(1)
            aim_std = aim_std.squeeze(1)
            btn_logits = btn_logits.squeeze(1)
            value = value.squeeze(1)
        return {
            "aim_mean": aim_mean,
            "aim_std": aim_std,
            "btn_logits": btn_logits,
            "value": value,
            "hidden": next_h,
        }

    def sample_action(
        self,
        det_feats: torch.Tensor,
        spatial_grid: torch.Tensor,
        prev_act: torch.Tensor,
        hidden: torch.Tensor,
        *,
        self_hud: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.forward(det_feats, spatial_grid, prev_act, hidden, self_hud=self_hud)
        aim_dist = torch.distributions.Normal(out["aim_mean"], out["aim_std"])
        btn_dist = torch.distributions.Bernoulli(logits=out["btn_logits"])
        if deterministic:
            aim_norm = out["aim_mean"]
            btns = (torch.sigmoid(out["btn_logits"]) >= 0.5).float()
        else:
            aim_norm = aim_dist.sample().clamp(-1.0, 1.0)
            btns = btn_dist.sample()
        log_prob = aim_dist.log_prob(aim_norm).sum(dim=-1) + btn_dist.log_prob(btns).sum(dim=-1)
        return aim_norm, btns, log_prob, out["value"], out["hidden"]

    def evaluate_actions(
        self,
        det_feats: torch.Tensor,
        spatial_grid: torch.Tensor,
        prev_act: torch.Tensor,
        hidden: torch.Tensor,
        aim_norm: torch.Tensor,
        btns: torch.Tensor,
        *,
        self_hud: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.forward(det_feats, spatial_grid, prev_act, hidden, self_hud=self_hud)
        aim_dist = torch.distributions.Normal(out["aim_mean"], out["aim_std"])
        btn_dist = torch.distributions.Bernoulli(logits=out["btn_logits"])
        log_prob = aim_dist.log_prob(aim_norm).sum(dim=-1) + btn_dist.log_prob(btns).sum(dim=-1)
        entropy = aim_dist.entropy().sum(dim=-1) + btn_dist.entropy().sum(dim=-1)
        return log_prob, entropy, out["value"]


def decode_policy_to_env_action(
    aim_norm: np.ndarray,
    btns_active: np.ndarray,
) -> tuple[float, float, np.ndarray]:
    """Convert `(aim_norm[2], btns_active[7])` into `(d_pitch, d_yaw, buttons[12])`."""
    d_yaw = float(np.clip(aim_norm[0], -1.0, 1.0) * MAX_YAW_STEP_DEG)
    d_pitch = float(np.clip(aim_norm[1], -1.0, 1.0) * MAX_PITCH_STEP_DEG)
    btns = np.zeros(NUM_BUTTONS, dtype=np.float32)
    for k, idx in enumerate(ACTIVE_BUTTON_INDICES):
        btns[idx] = 1.0 if float(btns_active[k]) >= 0.5 else 0.0
    return d_pitch, d_yaw, btns


class EyesRLAgent(TacticalAgent):
    """StrikeBench 2 direct-pixel agent powered by frozen `gate_mix_s0` Eyes + V2 GRU Brain."""

    is_direct_pixel_agent: bool = True
    wants_self_hud: bool = True

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        eyes_ckpt: str = DEFAULT_GATE_MIX_CKPT,
        eyes_encoder: FrozenEyesEncoder | None = None,
        name: str | None = None,
        device: str | None = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"Eyes-RL checkpoint not found: {self.checkpoint_path}")
        self.name = name or f"eyes_rl:{self.checkpoint_path.stem}"
        self.device = torch.device(
            device or ("mps" if torch.backends.mps.is_available() else "cpu")
        )
        ck = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        self.eyes = (
            eyes_encoder
            if eyes_encoder is not None
            else FrozenEyesEncoder(ck.get("eyes_ckpt") or eyes_ckpt).to(self.device).eval()
        )
        use_hud = bool(ck.get("use_hud", True))
        spatial_hw = tuple(ck.get("spatial_hw", (SPATIAL_H, SPATIAL_W)))
        self.brain = EyesBrainPolicy(
            hidden_dim=int(ck.get("hidden_dim", 256)),
            use_hud=use_hud,
            spatial_hw=spatial_hw,
        ).to(self.device).eval()
        self.brain.load_state_dict(ck["brain"], strict=True)
        self._hidden: dict[int, torch.Tensor] = {}
        self._prev_act: dict[int, torch.Tensor] = {}

    def reset_round(self) -> None:
        self._hidden.clear()
        self._prev_act.clear()

    def decide(
        self,
        briefing: LegalBriefing,
        trigger_reasons: tuple[str, ...],
        *,
        pov_rgb: Any | None = None,
    ) -> AgentResponse:
        return AgentResponse(
            order=TacticalOrder(verb="hold_angle", callout=briefing.self_state.callout),
            usage=TokenUsage(),
            latency_ms=0.0,
            raw_text="direct-pixel Eyes-RL V2 policy",
        )

    @torch.no_grad()
    def act_from_pixels(
        self,
        slot: int,
        rgb_hwc: np.ndarray,
        *,
        self_hud: np.ndarray | None = None,
    ) -> tuple[float, float, np.ndarray]:
        if rgb_hwc.shape[0] != self.eyes.img_height or rgb_hwc.shape[1] != self.eyes.img_width:
            im = Image.fromarray(rgb_hwc, mode="RGB").resize(
                (self.eyes.img_width, self.eyes.img_height), Image.BILINEAR
            )
            rgb_hwc = np.asarray(im, dtype=np.uint8)
        x = torch.from_numpy(rgb_hwc).permute(2, 0, 1).unsqueeze(0).to(self.device)
        det, sp = self.eyes.extract(x, spatial_hw=self.brain.spatial_hw)
        h = self._hidden.get(slot)
        if h is None:
            h = self.brain.init_hidden(1, self.device)
        pa = self._prev_act.get(slot)
        if pa is None:
            pa = torch.zeros(1, PREV_ACT_DIM, device=self.device)
        hud_t = (
            torch.from_numpy(self_hud).unsqueeze(0).to(self.device)
            if self_hud is not None
            else None
        )
        aim_norm, btns, _, _, next_h = self.brain.sample_action(
            det, sp, pa, h, self_hud=hud_t, deterministic=True
        )
        self._hidden[slot] = next_h
        self._prev_act[slot] = torch.cat([aim_norm, btns], dim=-1)
        return decode_policy_to_env_action(aim_norm[0].cpu().numpy(), btns[0].cpu().numpy())
