"""Fog-of-war-safe legal observation serializer for StrikeBench.

This module decodes ONLY the per-slot `"legal"` observation vector produced by the Rust
simulator (`env.obs_all[b, slot]` with `obs_mode="legal"` and `obs_bomb=1.0`), plus public
round metadata and the player's own team radio channel. It never reads privileged buffers
(`env.players` enemy rows or unspotted bomb coordinates), making information leakage
structurally impossible.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import cs2rl_sim_core as _core
import numpy as np

from cs2rl.sim.env import GF, FastSimVecEnv
from cs2rl.strikebench.callouts import Point, position_to_callout
from cs2rl.strikebench.orders import RadioMessage, TacticalOrder

OBS_SELF: int = int(_core.OBS_SELF)  # 24
OBS_OTHER: int = int(_core.OBS_OTHER)  # 20
OBS_SOUND: int = int(_core.OBS_SOUND)  # 48 (8 sectors x 3 ranges x 2 kinds)
OBS_BOMB: int = int(_core.OBS_BOMB)  # 14

SOUND_SECTORS = 8
SOUND_RANGES = 3
SECTOR_LABELS: tuple[str, ...] = (
    "back-right",
    "right-rear",
    "right-front",
    "front-right",
    "front-left",
    "left-front",
    "left-rear",
    "back-left",
)
RANGE_LABELS: tuple[str, ...] = ("close", "medium", "far")
UNITS_PER_METER = 39.37
STEP_DT_SEC = 1.0 / 16.0
BOMB_TIMER_SEC = 40.0


@dataclass(frozen=True)
class SelfBriefing:
    slot: int
    name: str
    team: str
    alive: bool
    hp: int
    armor: int
    helmet: bool
    callout: str
    pos: Point
    yaw_deg: float
    ammo_clip_pct: int
    reloading: bool
    carries_bomb: bool
    has_defuser: bool
    plant_defuse_progress: float


@dataclass(frozen=True)
class TeammateBriefing:
    slot: int
    name: str
    alive: bool
    hp: int | None
    callout: str | None
    distance_m: float | None


@dataclass(frozen=True)
class EnemyContactBriefing:
    enemy_id: str
    status: str  # "spotted" | "last_seen"
    callout: str
    distance_m: float
    age_sec: float
    bearing_deg: float | None = None


@dataclass(frozen=True)
class SoundCueBriefing:
    kind: str  # "footsteps" | "gunfire"
    direction: str
    range_band: str


@dataclass(frozen=True)
class BombBriefing:
    status: str  # "carried_by_me" | "carried_by_team" | "dropped" | "planted" | "unknown"
    site: str | None = None  # "A" | "B" | None
    callout: str | None = None
    distance_m: float | None = None
    time_since_plant_sec: float | None = None
    time_remaining_sec: float | None = None


@dataclass(frozen=True)
class LegalBriefing:
    """Fog-of-war-safe tactical state for a single controlled player."""

    scenario_name: str
    step: int
    elapsed_sec: float
    round_time_left_sec: float
    self_state: SelfBriefing
    teammates: tuple[TeammateBriefing, ...]
    enemies_alive: int
    enemies_spotted: tuple[EnemyContactBriefing, ...]
    enemies_last_seen: tuple[EnemyContactBriefing, ...]
    enemies_last_heard: tuple[dict[str, Any], ...]
    sound_cues: tuple[SoundCueBriefing, ...]
    bomb: BombBriefing
    team_radio: tuple[RadioMessage, ...] = ()
    current_order: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario_name,
            "step": self.step,
            "elapsed_sec": round(self.elapsed_sec, 1),
            "round_time_left_sec": round(self.round_time_left_sec, 1),
            "self": {
                "slot": self.self_state.slot,
                "name": self.self_state.name,
                "team": self.self_state.team,
                "alive": self.self_state.alive,
                "hp": self.self_state.hp,
                "armor": self.self_state.armor,
                "helmet": self.self_state.helmet,
                "callout": self.self_state.callout,
                "yaw_deg": round(self.self_state.yaw_deg, 1),
                "ammo_clip_pct": self.self_state.ammo_clip_pct,
                "reloading": self.self_state.reloading,
                "carries_bomb": self.self_state.carries_bomb,
                "has_defuser": self.self_state.has_defuser,
                "plant_defuse_progress": round(self.self_state.plant_defuse_progress, 2),
            },
            "teammates": [
                {
                    "slot": t.slot,
                    "name": t.name,
                    "alive": t.alive,
                    "hp": t.hp,
                    "callout": t.callout,
                    "distance_m": round(t.distance_m, 1) if t.distance_m is not None else None,
                }
                for t in self.teammates
            ],
            "enemies": {
                "alive_count": self.enemies_alive,
                "spotted": [
                    {
                        "id": e.enemy_id,
                        "callout": e.callout,
                        "distance_m": round(e.distance_m, 1),
                        "bearing_deg": round(e.bearing_deg, 0) if e.bearing_deg is not None else None,
                    }
                    for e in self.enemies_spotted
                ],
                "last_seen": [
                    {
                        "id": e.enemy_id,
                        "callout": e.callout,
                        "age_sec": round(e.age_sec, 1),
                        "distance_m": round(e.distance_m, 1),
                    }
                    for e in self.enemies_last_seen
                ],
                "last_heard": list(self.enemies_last_heard),
            },
            "sound_cues": [
                {"kind": s.kind, "direction": s.direction, "range": s.range_band}
                for s in self.sound_cues
            ],
            "bomb": {
                "status": self.bomb.status,
                "site": self.bomb.site,
                "callout": self.bomb.callout,
                "distance_m": round(self.bomb.distance_m, 1) if self.bomb.distance_m is not None else None,
                "time_since_plant_sec": self.bomb.time_since_plant_sec,
                "time_remaining_sec": self.bomb.time_remaining_sec,
            },
            "team_radio": [
                {
                    "time_sec": round(m.time_sec, 1),
                    "from": m.sender_name,
                    "at": m.sender_callout,
                    "msg": m.message,
                }
                for m in self.team_radio
            ],
            "current_order": self.current_order,
        }

    def to_prompt_text(self, trigger_reasons: Sequence[str] = ()) -> str:
        """Render a compact, high-signal tactical briefing for an LLM."""
        s = self.self_state
        lines: list[str] = []
        trig = f" | Trigger: {', '.join(trigger_reasons)}" if trigger_reasons else ""
        lines.append(
            f"Map: de_dust2 ({self.scenario_name}) | Team: {s.team} | "
            f"Time: {self.elapsed_sec:.1f}s (left: {self.round_time_left_sec:.0f}s){trig}"
        )
        gear = []
        if s.carries_bomb:
            gear.append("C4_CARRIER")
        if s.has_defuser:
            gear.append("DEFUSE_KIT")
        if s.reloading:
            gear.append("RELOADING")
        if s.plant_defuse_progress > 0.01:
            gear.append(f"ACTION_PROGRESS={int(s.plant_defuse_progress * 100)}%")
        gear_str = f" [{', '.join(gear)}]" if gear else ""
        lines.append(
            f"You ({s.name}): {s.callout} | HP {s.hp}, Armor {s.armor}"
            f"{'+Helm' if s.helmet else ''} | Ammo {s.ammo_clip_pct}%{gear_str}"
        )
        if self.current_order:
            lines.append(f"Current order: {self.current_order}")

        # Teammates
        if self.teammates:
            tm_parts = []
            for t in self.teammates:
                if t.alive:
                    tm_parts.append(f"{t.name}@{t.callout} ({t.hp}hp, {t.distance_m:.0f}m)")
                else:
                    tm_parts.append(f"{t.name}(DEAD)")
            lines.append("Teammates: " + ", ".join(tm_parts))
        else:
            lines.append("Teammates: none")

        # Bomb
        b = self.bomb
        if b.status == "planted":
            rem = f", ~{b.time_remaining_sec:.0f}s left" if b.time_remaining_sec is not None else ""
            loc = f" at {b.callout} ({b.distance_m:.0f}m)" if b.callout and b.distance_m is not None else ""
            lines.append(f"Bomb: PLANTED at Site {b.site or '?'}{loc}{rem}")
        elif b.status == "dropped":
            loc = f" at {b.callout} ({b.distance_m:.0f}m)" if b.callout and b.distance_m is not None else ""
            lines.append(f"Bomb: DROPPED{loc}")
        elif b.status == "carried_by_me":
            lines.append("Bomb: CARRIED BY YOU")
        elif b.status == "carried_by_team":
            loc = f" at {b.callout}" if b.callout else ""
            lines.append(f"Bomb: carried by teammate{loc}")
        else:
            lines.append("Bomb: unplanted (location unknown)")

        # Enemies (fog-of-war safe)
        lines.append(f"Enemies alive: {self.enemies_alive}")
        if self.enemies_spotted:
            sp = [f"{e.enemy_id}@{e.callout} ({e.distance_m:.0f}m)" for e in self.enemies_spotted]
            lines.append("  Spotted now: " + ", ".join(sp))
        if self.enemies_last_seen:
            ls = [f"{e.enemy_id}@{e.callout} ({e.age_sec:.1f}s ago)" for e in self.enemies_last_seen]
            lines.append("  Last seen: " + ", ".join(ls))
        if self.enemies_last_heard:
            lh = [f"{e['id']}@{e['callout']} ({e['age_sec']:.1f}s ago)" for e in self.enemies_last_heard]
            lines.append("  Last heard: " + ", ".join(lh))
        if not self.enemies_spotted and not self.enemies_last_seen and not self.enemies_last_heard:
            lines.append("  No enemy intel yet.")

        # Sound cues
        if self.sound_cues:
            sc = [f"{c.kind} {c.direction} ({c.range_band})" for c in self.sound_cues]
            lines.append("Audio right now: " + ", ".join(sc))

        # Team radio
        if self.team_radio:
            lines.append("Team radio:")
            for m in self.team_radio[-5:]:
                lines.append(f"  [{m.time_sec:.1f}s] {m.sender_name} ({m.sender_callout}): {m.message}")

        return "\n".join(lines)


def _view_to_world(
    me_pos: Point,
    sy: float,
    cy: float,
    fwd: float,
    left: float,
    dz: float,
    *,
    eye_z_offset: float = 0.0,
) -> Point:
    dx = fwd * cy - left * sy
    dy = fwd * sy + left * cy
    return (me_pos[0] + dx, me_pos[1] + dy, me_pos[2] + eye_z_offset + dz)


def decode_legal_observation(
    obs_vec: np.ndarray,
    *,
    slot: int,
    max_players: int,
    step: int,
    max_steps: int,
    scenario_name: str,
    player_names: Sequence[str] | None = None,
    team_radio: Sequence[RadioMessage] = (),
    current_order: TacticalOrder | None = None,
) -> LegalBriefing:
    """Decode a single player's `"legal"` observation vector into a `LegalBriefing`.

    Uses ONLY `obs_vec` (plus public metadata and team radio) so it can never leak
    unspotted enemy positions, enemy health, or unspotted bomb coordinates.
    """
    o = np.asarray(obs_vec, dtype=np.float32).reshape(-1)
    expected_min = OBS_SELF + (max_players - 1) * OBS_OTHER + OBS_SOUND
    if o.size < expected_min:
        raise ValueError(f"Legal obs vector too short: got {o.size}, expected >= {expected_min}")

    alive = bool(o[0] > 0.5)
    hp = int(round(float(o[1]) * 100.0)) if alive else 0
    armor = int(round(float(o[2]) * 100.0)) if alive else 0
    helmet = bool(o[3] > 0.5) if alive else False
    team = "CT" if o[4] > 0.5 else "T"
    me_pos: Point = (float(o[5]) * 4096.0, float(o[6]) * 4096.0, float(o[7]) * 512.0)
    sy, cy = float(o[11]), float(o[12])
    yaw_deg = math.degrees(math.atan2(sy, cy))
    duck = float(o[15])
    eye_offset = 64.0 - 18.0 * duck
    ammo_pct = int(round(float(o[16]) * 100.0))
    reloading = bool(o[17] > 0.5)

    my_callout = position_to_callout(me_pos)
    my_name = player_names[slot] if player_names and slot < len(player_names) else f"{team}{slot}"

    # Bomb block (if `obs_bomb` is enabled)
    bomb_base = expected_min
    has_bomb_block = o.size >= bomb_base + OBS_BOMB
    carries_bomb = False
    has_defuser = False
    bomb_progress = 0.0
    elapsed_sec = float(step) * STEP_DT_SEC
    round_time_left_sec = max(0.0, float(max_steps - step) * STEP_DT_SEC)
    bomb_briefing = BombBriefing(status="unknown")

    if has_bomb_block:
        b = o[bomb_base : bomb_base + OBS_BOMB]
        carries_bomb = bool(b[0] > 0.5)
        has_defuser = bool(b[1] > 0.5)
        bomb_planted = bool(b[2] > 0.5)
        site_a = bool(b[3] > 0.5)
        site_b = bool(b[4] > 0.5)
        time_since_plant = float(b[5]) * BOMB_TIMER_SEC if bomb_planted else None
        if not bomb_planted and b[6] > 0.0:
            round_time_left_sec = float(b[6]) * 115.0
        bomb_progress = float(b[7])
        bomb_known = bool(b[8] > 0.5)
        bomb_dropped = bool(b[9] > 0.5)
        bomb_callout: str | None = None
        bomb_dist_m: float | None = None
        if bomb_known:
            b_pos = _view_to_world(
                me_pos, sy, cy, float(b[10]) * 2048.0, float(b[11]) * 2048.0, float(b[12]) * 512.0
            )
            bomb_callout = position_to_callout(b_pos)
            bomb_dist_m = float(b[13]) * 4096.0 / UNITS_PER_METER

        if bomb_planted:
            site = "A" if site_a else ("B" if site_b else None)
            rem = max(0.0, BOMB_TIMER_SEC - (time_since_plant or 0.0))
            bomb_briefing = BombBriefing(
                status="planted",
                site=site,
                callout=bomb_callout or (f"{site.lower()}_site" if site else None),
                distance_m=bomb_dist_m,
                time_since_plant_sec=round(time_since_plant or 0.0, 1),
                time_remaining_sec=round(rem, 1),
            )
        elif carries_bomb:
            bomb_briefing = BombBriefing(status="carried_by_me", callout=my_callout, distance_m=0.0)
        elif bomb_dropped and bomb_known:
            bomb_briefing = BombBriefing(
                status="dropped",
                callout=bomb_callout,
                distance_m=bomb_dist_m,
            )
        elif team == "T" and bomb_known:
            bomb_briefing = BombBriefing(
                status="carried_by_team",
                callout=bomb_callout,
                distance_m=bomb_dist_m,
            )
        else:
            bomb_briefing = BombBriefing(status="unknown")

    # Decode other players (all `j != slot` in slot order)
    other_slots = [j for j in range(max_players) if j != slot]
    teammates: list[TeammateBriefing] = []
    enemies_spotted: list[EnemyContactBriefing] = []
    enemies_last_seen: list[EnemyContactBriefing] = []
    enemies_last_heard: list[dict[str, Any]] = []
    enemies_alive = 0
    enemy_counter = 0

    for idx, other_slot in enumerate(other_slots):
        r = o[OBS_SELF + idx * OBS_OTHER : OBS_SELF + (idx + 1) * OBS_OTHER]
        if r[0] < 0.5:
            continue  # inactive slot
        is_enemy = bool(r[1] > 0.5)
        other_alive = bool(r[2] > 0.5)

        if not is_enemy:
            tm_name = (
                player_names[other_slot]
                if player_names and other_slot < len(player_names)
                else f"{team}{other_slot}"
            )
            if other_alive:
                tm_pos = _view_to_world(
                    me_pos,
                    sy,
                    cy,
                    float(r[4]) * 2048.0,
                    float(r[5]) * 2048.0,
                    float(r[6]) * 512.0,
                    eye_z_offset=eye_offset - 46.0,
                )
                teammates.append(
                    TeammateBriefing(
                        slot=other_slot,
                        name=tm_name,
                        alive=True,
                        hp=int(round(float(r[13]) * 100.0)),
                        callout=position_to_callout(tm_pos),
                        distance_m=float(r[7]) * 4096.0 / UNITS_PER_METER,
                    )
                )
            else:
                teammates.append(
                    TeammateBriefing(
                        slot=other_slot,
                        name=tm_name,
                        alive=False,
                        hp=0,
                        callout=None,
                        distance_m=None,
                    )
                )
        else:
            enemy_counter += 1
            eid = f"E{enemy_counter}"
            if not other_alive:
                continue
            enemies_alive += 1
            never_seen = bool(r[15] > 0.5)
            spotted_now = bool(r[3] > 0.5)
            if not never_seen:
                e_pos = _view_to_world(
                    me_pos,
                    sy,
                    cy,
                    float(r[4]) * 2048.0,
                    float(r[5]) * 2048.0,
                    float(r[6]) * 512.0,
                    eye_z_offset=eye_offset - 46.0,
                )
                e_callout = position_to_callout(e_pos)
                e_dist_m = float(r[7]) * 4096.0 / UNITS_PER_METER
                age_sec = float(r[14]) * 10.0
                bearing_deg = math.degrees(math.atan2(float(r[8]), float(r[9])))
                contact = EnemyContactBriefing(
                    enemy_id=eid,
                    status="spotted" if spotted_now else "last_seen",
                    callout=e_callout,
                    distance_m=e_dist_m,
                    age_sec=0.0 if spotted_now else age_sec,
                    bearing_deg=bearing_deg if spotted_now else None,
                )
                if spotted_now:
                    enemies_spotted.append(contact)
                else:
                    enemies_last_seen.append(contact)

            # Last-heard memory (always legal)
            never_heard = bool(r[19] > 0.5)
            if not never_heard and not spotted_now:
                h_pos = _view_to_world(
                    me_pos, sy, cy, float(r[16]) * 2048.0, float(r[17]) * 2048.0, 0.0
                )
                h_age = float(r[18]) * 10.0
                enemies_last_heard.append(
                    {
                        "id": eid,
                        "callout": position_to_callout(h_pos),
                        "age_sec": round(h_age, 1),
                    }
                )

    # Decode instant sound cues (8 sectors x 3 range bands x 2 kinds)
    sound_base = OBS_SELF + (max_players - 1) * OBS_OTHER
    sound_cues: list[SoundCueBriefing] = []
    for kind_idx, kind_name in enumerate(("footsteps", "gunfire")):
        offset = sound_base + kind_idx * SOUND_SECTORS * SOUND_RANGES
        for sector in range(SOUND_SECTORS):
            for band in range(SOUND_RANGES):
                if o[offset + sector * SOUND_RANGES + band] > 0.5:
                    sound_cues.append(
                        SoundCueBriefing(
                            kind=kind_name,
                            direction=SECTOR_LABELS[sector],
                            range_band=RANGE_LABELS[band],
                        )
                    )

    self_state = SelfBriefing(
        slot=slot,
        name=my_name,
        team=team,
        alive=alive,
        hp=hp,
        armor=armor,
        helmet=helmet,
        callout=my_callout,
        pos=me_pos,
        yaw_deg=yaw_deg,
        ammo_clip_pct=ammo_pct,
        reloading=reloading,
        carries_bomb=carries_bomb,
        has_defuser=has_defuser,
        plant_defuse_progress=bomb_progress,
    )

    return LegalBriefing(
        scenario_name=scenario_name,
        step=step,
        elapsed_sec=elapsed_sec,
        round_time_left_sec=round_time_left_sec,
        self_state=self_state,
        teammates=tuple(teammates),
        enemies_alive=enemies_alive,
        enemies_spotted=tuple(enemies_spotted),
        enemies_last_seen=tuple(enemies_last_seen),
        enemies_last_heard=tuple(enemies_last_heard),
        sound_cues=tuple(sound_cues),
        bomb=bomb_briefing,
        team_radio=tuple(team_radio),
        current_order=current_order.short_label() if current_order is not None else None,
    )


def serialize_legal_briefing(
    env: FastSimVecEnv,
    b: int,
    slot: int,
    *,
    player_names: Sequence[str] | None = None,
    team_radio: Sequence[RadioMessage] = (),
    current_order: TacticalOrder | None = None,
) -> LegalBriefing:
    """Serialize env `b`, player `slot`'s strictly fog-of-war-legal observation.

    Raises `ValueError` if `env` is not running in `obs_mode="legal"`.
    """
    if env.cfg.obs_mode != "legal":
        raise ValueError(
            f"StrikeBench requires env.cfg.obs_mode == 'legal', got {env.cfg.obs_mode!r}"
        )
    g = env.globals[b]
    scenario = env.scenarios[int(g[GF["scenario"]])]
    return decode_legal_observation(
        env.obs_all[b, slot],
        slot=slot,
        max_players=env.max_players,
        step=int(g[GF["step"]]),
        max_steps=int(g[GF["max_steps"]]),
        scenario_name=scenario.name,
        player_names=player_names,
        team_radio=team_radio,
        current_order=current_order,
    )
