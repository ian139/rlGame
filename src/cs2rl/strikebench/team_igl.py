"""StrikeBench 2: 5v5 Team-IGL Coordinated Calling.

Batches all alive teammates on an LLM/VLM team into a single coordinated
In-Game Leader (IGL) call per team wakeup:
- 1 structured multimodal JSON call per team event instead of 5 separate calls
  (~4-5x lower API cost and latency in 5v5 matches).
- Produces role-aware coordinated orders (IGL, Entry, Support, AWPer, Lurker)
  plus a shared `team_plan` radio callout.
- Respects strict fog-of-war: only states and enemy sightings legally visible
  to alive teammates are included.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from cs2rl.strikebench.agents import TacticalAgent, TokenUsage
from cs2rl.strikebench.callouts import CALLOUT_NAMES
from cs2rl.strikebench.observer import LegalBriefing
from cs2rl.strikebench.orders import (
    VALID_ENGAGE_MODES,
    VALID_PACES,
    VALID_VERBS,
    TacticalOrder,
    parse_tactical_order,
)

ROLES_5V5: tuple[str, ...] = ("IGL", "Entry", "Support", "AWPer", "Lurker")

_URGENT_TRIGGERS = frozenset({
    "round_start",
    "enemy_spotted",
    "bomb_planted",
    "teammate_died",
    "took_damage",
})

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def build_team_igl_system_prompt() -> str:
    verbs = ", ".join(VALID_VERBS)
    callouts = ", ".join(CALLOUT_NAMES)
    paces = ", ".join(VALID_PACES)
    engages = ", ".join(VALID_ENGAGE_MODES)
    return (
        "You are the In-Game Leader (IGL) commanding a 5-player Counter-Strike 2 team on Dust II.\n"
        "You receive fog-of-war-safe status for every alive teammate plus a 3D first-person POV frame "
        "from the key player who triggered this call.\n"
        "Coordinate all alive teammates in ONE JSON object so they execute splits, trades, crossfires, "
        "and bomb plants/defuses together.\n\n"
        f"Valid verbs: {verbs}\n"
        "Utility: each player starts with 1 smoke (throw_smoke blocks enemy LOS at target callout for 18s) "
        "and 1 flashbang (throw_flash blinds enemies facing target callout for 2.5s before pushing).\n"
        f"Valid Dust II callouts: {callouts}\n"
        f"Valid pace: {paces}\n"
        f"Valid engage: {engages}\n\n"
        "Respond with ONLY valid JSON matching:\n"
        "{\n"
        '  "team_plan": "<concise tactical radio call with Dust II callouts, max 120 chars>",\n'
        '  "orders": {\n'
        '    "<player_name>": {"verb": "push_and_clear", "callout": "a_site", "watch_callout": "a_ramp", '
        '"pace": "run", "engage": "shoot"}\n'
        "  }\n"
        "}\n"
        "Include an order for EVERY alive teammate listed. Keep team_plan concrete with callouts."
    )


def format_team_igl_prompt(
    *,
    team: str,
    briefings_by_slot: Mapping[int, LegalBriefing],
    player_names: list[str],
    trigger_slot: int,
    trigger_reasons: tuple[str, ...],
) -> str:
    """Build a compact fog-of-war-safe 5-player team briefing for the IGL."""
    ordered_slots = sorted(briefings_by_slot.keys())
    if not ordered_slots:
        return ""
    ref = briefings_by_slot[ordered_slots[0]]
    team_slots_sorted = ordered_slots
    lines = [
        f"SIDE: {team} | TIME: {ref.elapsed_sec:.1f}s (left {ref.round_time_left_sec:.1f}s) | "
        f"BOMB: {ref.bomb.status} at {ref.bomb.callout or 'unknown'} (site={ref.bomb.site or 'none'})",
        f"TRIGGER: {player_names[trigger_slot]} ({', '.join(trigger_reasons)})",
        "ALIVE TEAMMATES:",
    ]

    spotted_summary: list[str] = []
    for idx, slot in enumerate(team_slots_sorted):
        b = briefings_by_slot[slot]
        s = b.self_state
        role = ROLES_5V5[idx % len(ROLES_5V5)]
        cur = b.current_order or "none"
        bomb_tag = " [BOMB]" if s.carries_bomb else ""
        lines.append(
            f"- {player_names[slot]} ({role}){bomb_tag}: at {s.callout}, hp={s.hp}, "
            f"ammo={s.ammo_clip_pct}%, order={cur}"
        )
        for en in b.enemies_spotted:
            spotted_summary.append(
                f"{player_names[slot]} sees {en.enemy_id} at {en.callout} ({en.distance_m:.0f}m)"
            )

    if spotted_summary:
        lines.append("VISIBLE ENEMIES (LEGAL LOS):")
        for s_line in spotted_summary[:6]:
            lines.append(f"- {s_line}")
    else:
        lines.append("VISIBLE ENEMIES (LEGAL LOS): none currently in sight")

    if ref.team_radio:
        lines.append("RECENT TEAM RADIO:")
        for r in ref.team_radio[-3:]:
            lines.append(f"- {r.sender_name}: {r.message}")

    lines.append(
        f"[Attached: live 3D POV of {player_names[trigger_slot]}] "
        "Issue coordinated JSON orders for every alive teammate."
    )
    return "\n".join(lines)


def parse_team_igl_response(
    raw_text: str,
    *,
    briefings_by_slot: Mapping[int, LegalBriefing],
    player_names: list[str],
) -> tuple[dict[int, TacticalOrder], str]:
    """Parse Team-IGL JSON into `{slot: TacticalOrder}` and `team_plan` string."""
    data: dict[str, Any] = {}
    txt = (raw_text or "").strip()
    if txt:
        try:
            parsed = json.loads(txt)
            if isinstance(parsed, dict):
                data = parsed
        except ValueError:
            m = _JSON_BLOCK_RE.search(txt)
            if m:
                try:
                    parsed = json.loads(m.group(0))
                    if isinstance(parsed, dict):
                        data = parsed
                except ValueError:
                    data = {}

    team_plan = str(data.get("team_plan") or data.get("say") or "").strip()[:140]
    raw_orders = data.get("orders")
    if not isinstance(raw_orders, dict):
        raw_orders = data

    # Case-insensitive lookup by player name (e.g. "T1", "t1")
    norm_orders: dict[str, Any] = {str(k).strip().upper(): v for k, v in raw_orders.items() if isinstance(v, dict)}

    out: dict[int, TacticalOrder] = {}
    for slot, briefing in briefings_by_slot.items():
        pname = player_names[slot].upper()
        entry = norm_orders.get(pname)
        if entry is not None:
            order = parse_tactical_order(entry, fallback_callout=briefing.self_state.callout)
        else:
            order = TacticalOrder(verb="hold_angle", callout=briefing.self_state.callout)
        out[slot] = order
    return out, team_plan


@dataclass
class TeamIGLDecision:
    orders: dict[int, TacticalOrder]
    team_plan: str
    trigger_slot: int
    usage: TokenUsage
    latency_ms: float
    raw_text: str


class TeamIGLCoordinator:
    """Manages team-level IGL cooldowns and batched multimodal JSON calls for 5v5 teams."""

    def __init__(
        self,
        *,
        min_interval_steps: int = 160,
        urgent_debounce_steps: int = 80,
        max_calls_per_round: int = 8,
    ) -> None:
        self.min_interval_steps = int(min_interval_steps)
        self.urgent_debounce_steps = int(urgent_debounce_steps)
        self.max_calls_per_round = int(max_calls_per_round)
        self._last_call_step: dict[str, int] = {"T": -10_000, "CT": -10_000}
        self._call_count: dict[str, int] = {"T": 0, "CT": 0}
        self._system_prompt = build_team_igl_system_prompt()

    def should_call(self, team: str, step: int, reasons: tuple[str, ...]) -> bool:
        if self._call_count.get(team, 0) >= self.max_calls_per_round:
            return False
        since = step - self._last_call_step.get(team, -10_000)
        if "round_start" in reasons:
            return True
        if any(r in _URGENT_TRIGGERS for r in reasons):
            return since >= self.urgent_debounce_steps
        return since >= self.min_interval_steps

    def decide_team(
        self,
        agent: TacticalAgent,
        *,
        team: str,
        step: int,
        briefings_by_slot: Mapping[int, LegalBriefing],
        player_names: list[str],
        trigger_slot: int,
        trigger_reasons: tuple[str, ...],
        trigger_pov_rgb: Any | None = None,
    ) -> TeamIGLDecision:
        self._last_call_step[team] = int(step)
        self._call_count[team] = self._call_count.get(team, 0) + 1
        prompt = format_team_igl_prompt(
            team=team,
            briefings_by_slot=briefings_by_slot,
            player_names=player_names,
            trigger_slot=trigger_slot,
            trigger_reasons=trigger_reasons,
        )
        imgs = [trigger_pov_rgb] if trigger_pov_rgb is not None else None
        raw_text, usage, latency_ms = agent.complete_json(  # type: ignore[attr-defined]
            self._system_prompt, prompt, images_rgb=imgs
        )
        orders, team_plan = parse_team_igl_response(
            raw_text, briefings_by_slot=briefings_by_slot, player_names=player_names
        )
        return TeamIGLDecision(
            orders=orders,
            team_plan=team_plan,
            trigger_slot=trigger_slot,
            usage=usage,
            latency_ms=latency_ms,
            raw_text=raw_text,
        )
