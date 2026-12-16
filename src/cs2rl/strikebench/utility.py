"""Deterministic 3D Smoke Grenade and Flashbang simulation for StrikeBench 2.

Provides real tactical utility mechanics on top of FastSimVecEnv:
- SmokeCloud: 144-unit radius 3D sphere lasting 18.0s (288 steps at 16 Hz) that blocks
  line-of-sight rays between players (`los_mask` masking before observer & executor).
- FlashEvent: blinds any alive player within 1200 units (~30m) facing the flashbang
  (2.5s full flash within 75 deg, 1.0s half flash within 120 deg), suppressing fire
  and inducing aim disorientation.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from cs2rl.sim.env import PF, FastSimVecEnv
from cs2rl.strikebench.callouts import try_resolve_callout

SMOKE_RADIUS_UNITS: float = 144.0
SMOKE_DURATION_STEPS: int = 288  # 18.0s at 16 Hz
FLASH_RANGE_UNITS: float = 1200.0
FLASH_FULL_STEPS: int = 40  # 2.5s
FLASH_HALF_STEPS: int = 16  # 1.0s
THROW_MAX_RANGE_UNITS: float = 1800.0


@dataclass
class SmokeCloud:
    x: float
    y: float
    z: float
    radius: float
    start_step: int
    expires_step: int
    team: str
    thrower_slot: int
    callout: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class UtilityEvent:
    kind: str  # "smoke" | "flash"
    step: int
    time_sec: float
    team: str
    thrower_slot: int
    thrower_name: str
    callout: str
    pos: tuple[float, float, float]
    affected_slots: list[int]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["pos"] = [round(v, 1) for v in self.pos]
        return d


def segment_intersects_sphere(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    center: tuple[float, float, float],
    radius: float,
) -> bool:
    """Return True if the 3D segment p0->p1 intersects the sphere (center, radius)."""
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    dz = p1[2] - p0[2]
    seg_len_sq = dx * dx + dy * dy + dz * dz
    if seg_len_sq < 1e-6:
        cx, cy, cz = p0[0] - center[0], p0[1] - center[1], p0[2] - center[2]
        return (cx * cx + cy * cy + cz * cz) <= radius * radius

    t = ((center[0] - p0[0]) * dx + (center[1] - p0[1]) * dy + (center[2] - p0[2]) * dz) / seg_len_sq
    t = max(0.0, min(1.0, t))
    qx = p0[0] + t * dx - center[0]
    qy = p0[1] + t * dy - center[1]
    qz = p0[2] + t * dz - center[2]
    return (qx * qx + qy * qy + qz * qz) <= radius * radius


class UtilityManager:
    """Tracks per-player smoke/flash inventory, active smoke clouds, and flash blindness."""

    def __init__(self, n_players: int, *, smokes_per_player: int = 1, flashes_per_player: int = 1) -> None:
        self.n_players = int(n_players)
        self.smokes_left: list[int] = [int(smokes_per_player)] * self.n_players
        self.flashes_left: list[int] = [int(flashes_per_player)] * self.n_players
        self.blind_until_step: list[int] = [-1] * self.n_players
        self.active_smokes: list[SmokeCloud] = []
        self.events: list[UtilityEvent] = []

    def is_blinded(self, slot: int, step: int) -> bool:
        return 0 <= slot < self.n_players and step < self.blind_until_step[slot]

    def prune_expired(self, step: int) -> None:
        if self.active_smokes:
            self.active_smokes = [s for s in self.active_smokes if step < s.expires_step]

    def apply_smoke_los_mask(self, env: FastSimVecEnv, b: int, step: int) -> None:
        """Mask `PF['los_mask']` for any pair of players whose LOS ray passes through an active smoke."""
        self.prune_expired(step)
        if not self.active_smokes:
            return
        n = self.n_players
        eyes: list[tuple[float, float, float]] = []
        for s in range(n):
            p = env.players[b, s]
            eyes.append((float(p[PF["pos"]]), float(p[PF["pos"] + 1]), float(p[PF["pos"] + 2]) + 56.0))
        for i in range(n):
            if env.players[b, i, PF["alive"]] <= 0.5:
                continue
            mask = int(env.players[b, i, PF["los_mask"]])
            if mask == 0:
                continue
            new_mask = mask
            for j in range(n):
                if not ((mask >> j) & 1):
                    continue
                for cloud in self.active_smokes:
                    if segment_intersects_sphere(eyes[i], eyes[j], (cloud.x, cloud.y, cloud.z), cloud.radius):
                        new_mask &= ~(1 << j)
                        break
            if new_mask != mask:
                env.players[b, i, PF["los_mask"]] = float(new_mask)

    def try_throw(
        self,
        env: FastSimVecEnv,
        b: int,
        *,
        slot: int,
        team: str,
        player_name: str,
        kind: str,
        target_callout: str | None,
        step: int,
        elapsed_sec: float,
    ) -> UtilityEvent | None:
        """Attempt to deploy a smoke or flashbang at `target_callout`."""
        if kind == "smoke":
            if self.smokes_left[slot] <= 0:
                return None
        elif kind == "flash":
            if self.flashes_left[slot] <= 0:
                return None
        else:
            return None

        p = env.players[b, slot]
        if p[PF["alive"]] <= 0.5:
            return None
        src = (float(p[PF["pos"]]), float(p[PF["pos"] + 1]), float(p[PF["pos"] + 2]) + 56.0)

        zone = try_resolve_callout(target_callout) if target_callout else None
        if zone is not None:
            dst = (float(zone.anchor[0]), float(zone.anchor[1]), float(zone.anchor[2]) + 48.0)
            co_name = zone.name
        else:
            yaw = math.radians(float(p[PF["yaw"]]))
            dst = (src[0] + math.cos(yaw) * 420.0, src[1] + math.sin(yaw) * 420.0, src[2])
            co_name = "forward"

        dist = math.sqrt((dst[0] - src[0]) ** 2 + (dst[1] - src[1]) ** 2 + (dst[2] - src[2]) ** 2)
        if dist > THROW_MAX_RANGE_UNITS:
            # Clamp throw along vector toward target so long throws still land usefully
            scale = THROW_MAX_RANGE_UNITS / max(dist, 1.0)
            dst = (
                src[0] + (dst[0] - src[0]) * scale,
                src[1] + (dst[1] - src[1]) * scale,
                src[2] + (dst[2] - src[2]) * scale,
            )

        affected: list[int] = []
        if kind == "smoke":
            self.smokes_left[slot] -= 1
            self.active_smokes.append(
                SmokeCloud(
                    x=dst[0],
                    y=dst[1],
                    z=dst[2],
                    radius=SMOKE_RADIUS_UNITS,
                    start_step=step,
                    expires_step=step + SMOKE_DURATION_STEPS,
                    team=team,
                    thrower_slot=slot,
                    callout=co_name,
                )
            )
        else:
            self.flashes_left[slot] -= 1
            # Blind alive players within FLASH_RANGE_UNITS looking toward the detonation point
            for other in range(self.n_players):
                op = env.players[b, other]
                if op[PF["alive"]] <= 0.5:
                    continue
                ox, oy, oz = float(op[PF["pos"]]), float(op[PF["pos"] + 1]), float(op[PF["pos"] + 2]) + 56.0
                dx, dy, dz = dst[0] - ox, dst[1] - oy, dst[2] - oz
                d = math.sqrt(dx * dx + dy * dy + dz * dz)
                if d > FLASH_RANGE_UNITS:
                    continue
                # Smoke blocks flashbang LOS
                if any(segment_intersects_sphere((ox, oy, oz), dst, (c.x, c.y, c.z), c.radius) for c in self.active_smokes):
                    continue
                yaw_rad = math.radians(float(op[PF["yaw"]]))
                fx, fy = math.cos(yaw_rad), math.sin(yaw_rad)
                h = max(math.hypot(dx, dy), 1e-4)
                cos_ang = max(-1.0, min(1.0, (fx * dx + fy * dy) / h))
                ang_deg = math.degrees(math.acos(cos_ang))
                if ang_deg <= 75.0:
                    self.blind_until_step[other] = max(self.blind_until_step[other], step + FLASH_FULL_STEPS)
                    affected.append(other)
                elif ang_deg <= 120.0:
                    self.blind_until_step[other] = max(self.blind_until_step[other], step + FLASH_HALF_STEPS)
                    affected.append(other)

        ev = UtilityEvent(
            kind=kind,
            step=step,
            time_sec=round(elapsed_sec, 2),
            team=team,
            thrower_slot=slot,
            thrower_name=player_name,
            callout=co_name,
            pos=dst,
            affected_slots=affected,
        )
        self.events.append(ev)
        return ev
