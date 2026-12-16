"""Structured tactical orders and team radio messages for StrikeBench."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from cs2rl.strikebench.callouts import CALLOUT_NAMES, try_resolve_callout

OrderVerb = Literal[
    "move_to",
    "hold_angle",
    "push_and_clear",
    "fall_back",
    "plant_bomb",
    "defuse_bomb",
    "throw_smoke",
    "throw_flash",
]
PaceMode = Literal["run", "walk"]
EngageMode = Literal["shoot", "hold_fire"]

VALID_VERBS: tuple[str, ...] = (
    "move_to",
    "hold_angle",
    "push_and_clear",
    "fall_back",
    "plant_bomb",
    "defuse_bomb",
    "throw_smoke",
    "throw_flash",
)
VALID_PACES: tuple[str, ...] = ("run", "walk")
VALID_ENGAGE_MODES: tuple[str, ...] = ("shoot", "hold_fire")
MAX_RADIO_CHARS: int = 120


@dataclass(frozen=True)
class TacticalOrder:
    """High-level tactical command executed by the 16 Hz Aim & Movement Controller."""

    verb: OrderVerb
    callout: str | None = None
    watch_callout: str | None = None
    pace: PaceMode = "run"
    site: Literal["A", "B"] | None = None
    engage_mode: EngageMode = "shoot"
    say: str | None = None
    reasoning: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "verb": self.verb,
            "engage_mode": self.engage_mode,
        }
        if self.callout is not None:
            out["callout"] = self.callout
        if self.watch_callout is not None:
            out["watch_callout"] = self.watch_callout
        if self.verb in ("move_to", "push_and_clear", "fall_back"):
            out["pace"] = self.pace
        if self.site is not None:
            out["site"] = self.site
        if self.say:
            out["say"] = self.say
        if self.reasoning:
            out["reasoning"] = self.reasoning
        return out

    def short_label(self) -> str:
        if self.verb == "plant_bomb":
            base = f"plant_bomb({self.site or 'A'})"
        elif self.verb == "defuse_bomb":
            base = "defuse_bomb()"
        elif self.verb == "hold_angle":
            w = f", watch={self.watch_callout}" if self.watch_callout else ""
            base = f"hold_angle({self.callout}{w})"
        elif self.verb == "move_to":
            base = f"move_to({self.callout}, pace={self.pace})"
        else:
            base = f"{self.verb}({self.callout})"
        if self.engage_mode == "hold_fire":
            base += " [hold_fire]"
        return base


@dataclass(frozen=True)
class RadioMessage:
    """Short team-only radio callout visible to teammates at their next decision point."""

    step: int
    time_sec: float
    sender_slot: int
    sender_name: str
    team: str
    message: str
    sender_callout: str


# JSON Schema suitable for OpenAI / Gemini / Anthropic structured outputs.
ORDER_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["verb"],
    "properties": {
        "verb": {
            "type": "string",
            "enum": list(VALID_VERBS),
            "description": "Tactical action to execute.",
        },
        "callout": {
            "type": ["string", "null"],
            "enum": [*CALLOUT_NAMES, None],
            "description": "Target Dust II callout for move_to, hold_angle, push_and_clear, or fall_back.",
        },
        "watch_callout": {
            "type": ["string", "null"],
            "enum": [*CALLOUT_NAMES, None],
            "description": "Optional Dust II callout to aim toward while executing hold_angle.",
        },
        "pace": {
            "type": "string",
            "enum": list(VALID_PACES),
            "description": "Movement pace: 'run' (fast, audible footsteps) or 'walk' (silent).",
        },
        "site": {
            "type": ["string", "null"],
            "enum": ["A", "B", None],
            "description": "Bomb site ('A' or 'B') for plant_bomb.",
        },
        "engage_mode": {
            "type": "string",
            "enum": list(VALID_ENGAGE_MODES),
            "description": "'shoot' (engage visible enemies) or 'hold_fire' (trigger discipline / stick defuse).",
        },
        "say": {
            "type": ["string", "null"],
            "description": f"Optional short team-only radio message (max {MAX_RADIO_CHARS} chars).",
        },
        "reasoning": {
            "type": ["string", "null"],
            "description": "Optional brief tactical rationale (private, not sent to teammates).",
        },
    },
}


def sanitize_radio_message(msg: str | None) -> str | None:
    if not msg or not isinstance(msg, str):
        return None
    cleaned = re.sub(r"\s+", " ", msg).strip()
    if not cleaned:
        return None
    return cleaned[:MAX_RADIO_CHARS]


def parse_tactical_order(
    raw: Mapping[str, Any] | str,
    *,
    fallback_callout: str = "mid_doors",
) -> TacticalOrder:
    """Parse and normalize a `TacticalOrder` from a dict or JSON string.

    Gracefully resolves callout aliases and falls back to `fallback_callout` if a required
    callout is missing or invalid so malformed LLM outputs never crash an evaluation.
    """
    if isinstance(raw, str):
        text = raw.strip()
        # Strip markdown code fences if present.
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text)
            text = re.sub(r"\s*```$", "", text)
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            # Try to extract the first JSON object in the response.
            match = re.search(r"\{.*\}", text, flags=re.DOTALL)
            if not match:
                return TacticalOrder(verb="hold_angle", callout=fallback_callout)
            try:
                data = json.loads(match.group(0))
            except json.JSONDecodeError:
                return TacticalOrder(verb="hold_angle", callout=fallback_callout)
    else:
        data = dict(raw)

    if not isinstance(data, Mapping):
        return TacticalOrder(verb="hold_angle", callout=fallback_callout)

    verb_raw = str(data.get("verb", "hold_angle")).strip().lower()
    if verb_raw not in VALID_VERBS:
        verb_raw = "hold_angle"
    verb: OrderVerb = verb_raw  # type: ignore[assignment]

    pace_raw = str(data.get("pace", "run") or "run").strip().lower()
    pace: PaceMode = "walk" if pace_raw == "walk" else "run"

    engage_raw = str(data.get("engage_mode", "shoot") or "shoot").strip().lower()
    engage_mode: EngageMode = "hold_fire" if engage_raw == "hold_fire" else "shoot"

    callout_zone = try_resolve_callout(data.get("callout"))
    callout = callout_zone.name if callout_zone is not None else None

    watch_zone = try_resolve_callout(data.get("watch_callout"))
    watch_callout = watch_zone.name if watch_zone is not None else None

    site_raw = data.get("site")
    site: Literal["A", "B"] | None = None
    if isinstance(site_raw, str) and site_raw.strip():
        s = site_raw.strip().upper()
        if s.startswith("A"):
            site = "A"
        elif s.startswith("B"):
            site = "B"

    if verb == "plant_bomb":
        if site is None:
            if callout == "b_site":
                site = "B"
            else:
                site = "A"
        callout = "a_site" if site == "A" else "b_site"
    elif verb == "defuse_bomb":
        callout = None
        watch_callout = None
    else:
        if callout is None:
            callout = fallback_callout

    say = sanitize_radio_message(data.get("say"))
    reasoning = sanitize_radio_message(data.get("reasoning"))

    return TacticalOrder(
        verb=verb,
        callout=callout,
        watch_callout=watch_callout,
        pace=pace,
        site=site,
        engage_mode=engage_mode,
        say=say,
        reasoning=reasoning,
    )
