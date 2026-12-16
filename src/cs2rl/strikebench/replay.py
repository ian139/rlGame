"""JSON replay recorder and viewer-compatible exporter for StrikeBench episodes.

Exports a JSON payload containing:
- `replay`: Stage 1.5 viewer-compatible frame-by-frame trajectory (roster, frames, events, bomb)
- `strikebench`: Tactical Brain decisions (triggers, orders, latency, token usage), team radio
  messages, and round summary metrics.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from cs2rl.data.schema import BUTTON_INDEX, DEMO_TICK_RATE, NUM_BUTTONS
from cs2rl.eval.sandbox import CS2_BOMB_TIMER_SEC, weapon_name
from cs2rl.sim.env import BOMB_STATES, GF, PF, TEAM_NAME, FastSimVecEnv
from cs2rl.strikebench.callouts import position_to_callout
from cs2rl.strikebench.orders import RadioMessage, TacticalOrder

_IDX_FIRE = BUTTON_INDEX["fire"]
_IDX_DUCK = BUTTON_INDEX["duck"]
_IDX_RIGHTCLICK = BUTTON_INDEX["rightclick"]
_IDX_RELOAD = BUTTON_INDEX["reload"]


def _buttons_bitmask(btn: np.ndarray) -> int:
    mask = 0
    for i in range(min(NUM_BUTTONS, btn.size)):
        if float(btn[i]) >= 0.5:
            mask |= 1 << i
    return mask


@dataclass
class StrikeBenchReplayRecorder:
    """Records 16 Hz frames, sim events, tactical decisions, and team radio for one round."""

    scenario_name: str
    t_agent_name: str
    ct_agent_name: str
    seed: int
    player_names: list[str]
    hz: int = 16
    pov_dir: Path | None = None
    pov_stride: int = 2
    pov_width: int = 448
    pov_height: int = 252
    frames: list[dict[str, Any]] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    decisions: list[dict[str, Any]] = field(default_factory=list)
    radio_log: list[dict[str, Any]] = field(default_factory=list)
    _pov_steps: list[int] = field(default_factory=list)
    _xs: list[float] = field(default_factory=list)
    _ys: list[float] = field(default_factory=list)
    _roster: list[dict[str, Any]] = field(default_factory=list)

    def record_pov_frames(
        self,
        step: int,
        povs: dict[int, np.ndarray],
        *,
        quality: int = 72,
    ) -> None:
        """Save real 3D Metal POV JPEG frames for `step` into `self.pov_dir`."""
        if self.pov_dir is None or not povs:
            return
        from cs2rl.strikebench.metal_renderer import encode_rgb_jpeg

        self.pov_dir.mkdir(parents=True, exist_ok=True)
        for slot, rgb in povs.items():
            out = self.pov_dir / f"s{int(step):04d}_p{int(slot)}.jpg"
            out.write_bytes(encode_rgb_jpeg(rgb, quality=quality))
        if not self._pov_steps or self._pov_steps[-1] != int(step):
            self._pov_steps.append(int(step))

    def record_decision(
        self,
        *,
        step: int,
        slot: int,
        team: str,
        agent_name: str,
        triggers: tuple[str, ...],
        order: TacticalOrder,
        latency_ms: float,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> None:
        self.decisions.append(
            {
                "step": int(step),
                "time_sec": round(step / float(self.hz), 2),
                "slot": int(slot),
                "player": self.player_names[slot] if slot < len(self.player_names) else f"{team}{slot}",
                "team": team,
                "agent": agent_name,
                "triggers": list(triggers),
                "order": order.to_dict(),
                "latency_ms": round(float(latency_ms), 2),
                "prompt_tokens": int(prompt_tokens),
                "completion_tokens": int(completion_tokens),
            }
        )

    def record_radio(self, msg: RadioMessage) -> None:
        self.radio_log.append(
            {
                "step": msg.step,
                "time_sec": round(msg.time_sec, 2),
                "sender_slot": msg.sender_slot,
                "sender": msg.sender_name,
                "team": msg.team,
                "callout": msg.sender_callout,
                "message": msg.message,
            }
        )

    def record_frame(
        self,
        env: FastSimVecEnv,
        b: int,
        buttons_all: np.ndarray | None = None,
    ) -> None:
        g = env.globals[b]
        n = int(g[GF["num_players"]])
        step = int(g[GF["step"]])
        tick = int(g[GF["tick"]])
        time_sec = round(float(g[GF["time"]]), 3)

        if not self._roster:
            ct_i = t_i = 0
            for slot in range(n):
                team = TEAM_NAME.get(int(env.players[b, slot, PF["team"]]), "T")
                tslot = ct_i if team == "CT" else t_i
                if team == "CT":
                    ct_i += 1
                else:
                    t_i += 1
                self._roster.append(
                    {
                        "player_id": slot,
                        "name": self.player_names[slot] if slot < len(self.player_names) else f"{team}{slot}",
                        "team": team,
                        "slot": tslot,
                    }
                )

        bomb_code = int(g[GF["bomb_state"]])
        bomb_state_name = BOMB_STATES.get(bomb_code, "absent")
        bomb_carrier = int(g[GF["bomb_carrier"]])
        bomb_planted = bomb_state_name == "planted"
        bomb_site_code = int(g[GF["bomb_site"]])
        bomb_site = "A" if bomb_site_code == 1 else ("B" if bomb_site_code == 2 else None)
        bomb_time = float(g[GF["bomb_time"]]) if bomb_planted else 0.0
        bomb_rem = round(max(0.0, CS2_BOMB_TIMER_SEC - bomb_time), 2) if bomb_planted else None

        bx = round(float(g[GF["bomb_pos"]]), 1)
        by = round(float(g[GF["bomb_pos"] + 1]), 1)
        bz = round(float(g[GF["bomb_pos"] + 2]), 1)

        ct_alive = 0
        t_alive = 0
        players_frame: list[dict[str, Any]] = []
        for slot in range(n):
            r = env.players[b, slot]
            team = TEAM_NAME.get(int(r[PF["team"]]), "T")
            alive = bool(r[PF["alive"]] > 0.5)
            if alive:
                if team == "CT":
                    ct_alive += 1
                else:
                    t_alive += 1
            px, py, pz = float(r[PF["pos"]]), float(r[PF["pos"] + 1]), float(r[PF["pos"] + 2])
            if alive:
                self._xs.append(px)
                self._ys.append(py)
            wid = int(r[PF["weapon"]])
            btn_mask = _buttons_bitmask(buttons_all[slot]) if buttons_all is not None else 0
            players_frame.append(
                {
                    "id": slot,
                    "name": self.player_names[slot] if slot < len(self.player_names) else f"{team}{slot}",
                    "team": team,
                    "slot": slot,
                    "alive": alive,
                    "x": round(px, 1),
                    "y": round(py, 1),
                    "z": round(pz, 1),
                    "callout": position_to_callout((px, py, pz)) if alive else None,
                    "yaw": round(float(r[PF["yaw"]]), 1),
                    "pitch": round(float(r[PF["pitch"]]), 1),
                    "hp": int(round(float(r[PF["health"]]))) if alive else 0,
                    "armor": int(round(float(r[PF["armor"]]))) if alive else 0,
                    "helmet": bool(r[PF["helmet"]] > 0.5),
                    "defuser": bool(team == "CT" and alive),
                    "has_bomb": bool(bomb_state_name == "carried" and bomb_carrier == slot),
                    "weapon_id": wid,
                    "weapon": weapon_name(wid),
                    "ammo_clip": int(round(float(r[PF["clip"]]))) if alive else 0,
                    "ammo_reserve": int(round(float(r[PF["reserve"]]))) if alive else 0,
                    "scoped": bool(btn_mask & (1 << _IDX_RIGHTCLICK)),
                    "duck": round(float(r[PF["duck"]]), 2),
                    "zoom": 1 if bool(btn_mask & (1 << _IDX_RIGHTCLICK)) else 0,
                    "reloading": bool(r[PF["reloading"]] > 0.5),
                    "balance": 0,
                    "kills": int(round(float(r[PF["kills"]]))),
                    "flash": 0.0,
                    "buttons": btn_mask,
                    "shot": bool(btn_mask & (1 << _IDX_FIRE)),
                }
            )

        self.frames.append(
            {
                "step": step,
                "tick": tick,
                "time_sec": time_sec,
                "ct_alive": ct_alive,
                "t_alive": t_alive,
                "ct_score": 0,
                "t_score": 0,
                "bomb": {
                    "state": bomb_state_name,
                    "planted": bomb_planted,
                    "time_since_plant_sec": round(bomb_time, 2),
                    "time_remaining_sec": bomb_rem,
                    "site": bomb_site,
                    "x": bx if bomb_state_name in ("dropped", "planted") else None,
                    "y": by if bomb_state_name in ("dropped", "planted") else None,
                    "z": bz if bomb_state_name in ("dropped", "planted") else None,
                    "carrier_id": bomb_carrier if bomb_state_name == "carried" else None,
                },
                "players": players_frame,
                "los_links": [],
            }
        )

        # Record step events
        for ev in env.events_as_dicts(b):
            self.events.append(
                {
                    **ev,
                    "step": step,
                    "time_sec": round(time_sec, 2),
                }
            )

    def to_payload(self, summary: dict[str, Any] | None = None) -> dict[str, Any]:
        if self._xs and self._ys:
            min_x, max_x = min(self._xs), max(self._xs)
            min_y, max_y = min(self._ys), max(self._ys)
            span = max(max_x - min_x, max_y - min_y, 800.0)
            pad = span * 0.10
            cx, cy = 0.5 * (min_x + max_x), 0.5 * (min_y + max_y)
            half = 0.5 * span + pad
            bounds = {
                "min_x": round(cx - half, 1),
                "max_x": round(cx + half, 1),
                "min_y": round(cy - half, 1),
                "max_y": round(cy + half, 1),
            }
        else:
            bounds = {"min_x": -2200.0, "max_x": 1800.0, "min_y": -1000.0, "max_y": 3200.0}

        return {
            "replay": {
                "schema_version": 1,
                "map_name": "de_dust2",
                "scenario_name": self.scenario_name,
                "hz": self.hz,
                "tick_rate": DEMO_TICK_RATE,
                "bounds": bounds,
                "roster": self._roster,
                "frames": self.frames,
                "events": self.events,
            },
            "strikebench": {
                "version": "2.0",
                "scenario": self.scenario_name,
                "seed": self.seed,
                "t_agent": self.t_agent_name,
                "ct_agent": self.ct_agent_name,
                "decisions": self.decisions,
                "radio_log": self.radio_log,
                "pov": {
                    "available": bool(self._pov_steps),
                    "stride": int(self.pov_stride),
                    "width": int(self.pov_width),
                    "height": int(self.pov_height),
                    "steps": list(self._pov_steps),
                },
                "summary": summary or {},
            },
        }

    def save(self, path: str | Path, summary: dict[str, Any] | None = None) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_payload(summary), indent=2))
        return p
