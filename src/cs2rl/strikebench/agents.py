"""Pluggable Tactical Brain agents: LLM API backends + local deterministic baselines."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cs2rl.strikebench.callouts import callout_reference_text
from cs2rl.strikebench.observer import LegalBriefing
from cs2rl.strikebench.orders import (
    ORDER_JSON_SCHEMA,
    TacticalOrder,
    parse_tactical_order,
)


@dataclass(frozen=True)
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            estimated_cost_usd=self.estimated_cost_usd + other.estimated_cost_usd,
        )


@dataclass(frozen=True)
class AgentResponse:
    order: TacticalOrder
    usage: TokenUsage = field(default_factory=TokenUsage)
    latency_ms: float = 0.0
    raw_text: str | None = None


def build_system_prompt() -> str:
    """System prompt shared across LLM Tactical Brain backends."""
    return (
        "You are the Tactical Brain for a Counter-Strike 2 player on de_dust2.\n"
        "A 16 Hz Aim & Movement Controller executes your orders (aiming, recoil, counter-strafing, "
        "pathfinding, and planting/defusing). You make high-level tactical decisions and coordinate "
        "with teammates via short team radio messages.\n\n"
        "Available verbs:\n"
        "- move_to(callout, pace='run'|'walk'): Rotate or reposition to a callout ('walk' silences footsteps).\n"
        "- hold_angle(callout, watch_callout): Move to callout, stop, and aim toward watch_callout.\n"
        "- push_and_clear(callout): Aggressively push into a zone and clear angles.\n"
        "- fall_back(callout): Disengage and retreat toward a safer callout.\n"
        "- plant_bomb(site='A'|'B'): Go to site A or B and plant the C4 (or recover dropped C4).\n"
        "- defuse_bomb(): Move to the planted bomb and defuse it.\n\n"
        "Optional fields:\n"
        "- engage_mode: 'shoot' (default) or 'hold_fire' (trigger discipline / stick defuse).\n"
        "- say: Short team-only radio message (<= 120 chars) visible to teammates at their next wakeup.\n"
        "- reasoning: Brief private rationale.\n\n"
        + callout_reference_text()
        + "\n\nRespond ONLY with a single JSON object matching the tactical order schema."
    )


class TacticalAgent(ABC):
    """Interface for any Tactical Brain (LLM, VLM, Visual RL, or deterministic baseline)."""

    name: str
    is_direct_pixel_agent: bool = False
    wants_pov_vision: bool = False

    def reset_round(self) -> None:
        """Optional hook called at the start of each round."""

    @abstractmethod
    def decide(
        self,
        briefing: LegalBriefing,
        trigger_reasons: tuple[str, ...],
        *,
        pov_rgb: Any | None = None,
    ) -> AgentResponse:
        """Produce a structured `TacticalOrder` from a strictly legal briefing (+ optional 3D POV RGB)."""


# ---------------------------------------------------------------------------
# Deterministic local baselines (no API keys required)
# ---------------------------------------------------------------------------


class MockAgent(TacticalAgent):
    """Minimal deterministic baseline for fast smoke tests and sanity checks."""

    def __init__(self, name: str = "mock") -> None:
        self.name = name

    def decide(
        self,
        briefing: LegalBriefing,
        trigger_reasons: tuple[str, ...],
        *,
        pov_rgb: Any | None = None,
    ) -> AgentResponse:
        t0 = time.perf_counter()
        s = briefing.self_state
        b = briefing.bomb
        if s.team == "T":
            if b.status == "planted":
                site_co = "a_site" if b.site == "A" else "b_site"
                watch = "a_ramp" if b.site == "A" else "b_doors"
                order = TacticalOrder(verb="hold_angle", callout=site_co, watch_callout=watch)
            elif s.carries_bomb:
                order = TacticalOrder(verb="plant_bomb", site="A", callout="a_site")
            else:
                order = TacticalOrder(verb="push_and_clear", callout="a_site")
        else:
            if b.status == "planted":
                order = TacticalOrder(verb="defuse_bomb")
            else:
                order = TacticalOrder(
                    verb="hold_angle",
                    callout="a_site" if s.slot % 2 == 0 else "b_site",
                    watch_callout="a_long" if s.slot % 2 == 0 else "b_tunnels_exit",
                )
        dt = (time.perf_counter() - t0) * 1000.0
        return AgentResponse(order=order, latency_ms=dt)


class ScriptedDefaultAgent(TacticalAgent):
    """Balanced CS2 fundamentals baseline with team radio coordination."""

    def __init__(self, name: str = "scripted_default") -> None:
        self.name = name
        self._t_site: str = "A"

    def reset_round(self) -> None:
        self._t_site = "A"

    def decide(
        self,
        briefing: LegalBriefing,
        trigger_reasons: tuple[str, ...],
        *,
        pov_rgb: Any | None = None,
    ) -> AgentResponse:
        t0 = time.perf_counter()
        s = briefing.self_state
        b = briefing.bomb
        say: str | None = None

        # Call out newly spotted enemy over team radio.
        if "enemy_spotted" in trigger_reasons and briefing.enemies_spotted:
            e0 = briefing.enemies_spotted[0]
            say = f"Spotted enemy at {e0.callout} ({e0.distance_m:.0f}m)"

        if s.team == "T":
            # Pick site near B if spawning/starting on B side.
            if "round_start" in trigger_reasons:
                if s.callout in ("b_site", "b_back", "upper_tunnels", "b_tunnels_exit", "outside_tunnels"):
                    self._t_site = "B"
                else:
                    self._t_site = "A"

            if b.status == "planted":
                site = b.site or self._t_site
                if site == "A":
                    post = "a_plat" if s.slot % 2 == 0 else "a_short"
                    watch = "a_ramp" if post == "a_plat" else "a_site"
                else:
                    post = "b_back" if s.slot % 2 == 0 else "b_window"
                    watch = "b_doors" if post == "b_back" else "b_site"
                if "bomb_planted" in trigger_reasons and say is None:
                    say = f"Bomb down on {site}, holding {post}"
                order = TacticalOrder(verb="hold_angle", callout=post, watch_callout=watch, say=say)
            elif b.status == "dropped" and b.callout:
                order = TacticalOrder(
                    verb="plant_bomb",
                    site=self._t_site,  # type: ignore[arg-type]
                    callout=b.callout,
                    say=say or f"Recovering bomb at {b.callout}",
                )
            elif s.carries_bomb:
                target_site = self._t_site
                if "round_start" in trigger_reasons and say is None:
                    say = f"Executing {target_site} site with bomb"
                order = TacticalOrder(
                    verb="plant_bomb",
                    site=target_site,  # type: ignore[arg-type]
                    callout="a_site" if target_site == "A" else "b_site",
                    say=say,
                )
            else:
                # Entry / support toward target site or nearest spotted enemy.
                if briefing.enemies_spotted:
                    target = briefing.enemies_spotted[0].callout
                    order = TacticalOrder(verb="push_and_clear", callout=target, say=say)
                else:
                    target = "a_site" if self._t_site == "A" else "b_site"
                    order = TacticalOrder(verb="push_and_clear", callout=target, say=say)
        else:
            # CT side
            if b.status == "planted":
                if briefing.enemies_spotted and s.callout not in ("a_site", "b_site"):
                    order = TacticalOrder(
                        verb="push_and_clear",
                        callout=briefing.enemies_spotted[0].callout,
                        say=say,
                    )
                else:
                    # Stick defuse if no enemies alive or very low bomb timer.
                    stick = briefing.enemies_alive == 0 or (
                        b.time_remaining_sec is not None and b.time_remaining_sec <= 11.0
                    )
                    order = TacticalOrder(
                        verb="defuse_bomb",
                        engage_mode="hold_fire" if stick else "shoot",
                        say=say or (f"Retaking site {b.site or '?'} to defuse" if "bomb_planted" in trigger_reasons else None),
                    )
            elif b.status == "dropped" and b.callout:
                order = TacticalOrder(
                    verb="hold_angle",
                    callout=b.callout,
                    watch_callout="mid_doors",
                    say=say or f"Bomb dropped at {b.callout}, guarding",
                )
            elif briefing.enemies_spotted:
                e0 = briefing.enemies_spotted[0]
                order = TacticalOrder(verb="push_and_clear", callout=e0.callout, say=say)
            elif briefing.enemies_last_seen and briefing.enemies_last_seen[0].age_sec < 5.0:
                order = TacticalOrder(
                    verb="hold_angle",
                    callout=s.callout,
                    watch_callout=briefing.enemies_last_seen[0].callout,
                    say=say,
                )
            else:
                # Split site defense across CT slots.
                assignments = (
                    ("a_site", "a_long"),
                    ("b_site", "b_tunnels_exit"),
                    ("a_short", "catwalk"),
                )
                pos_co, watch_co = assignments[s.slot % len(assignments)]
                order = TacticalOrder(verb="hold_angle", callout=pos_co, watch_callout=watch_co, say=say)

        dt = (time.perf_counter() - t0) * 1000.0
        return AgentResponse(order=order, latency_ms=dt)


class AggressiveAgent(TacticalAgent):
    """High-tempo entry/push baseline that hunts contacts and rushes objectives."""

    def __init__(self, name: str = "aggressive") -> None:
        self.name = name

    def decide(
        self,
        briefing: LegalBriefing,
        trigger_reasons: tuple[str, ...],
        *,
        pov_rgb: Any | None = None,
    ) -> AgentResponse:
        t0 = time.perf_counter()
        s = briefing.self_state
        b = briefing.bomb
        say = f"Pushing {briefing.enemies_spotted[0].callout}" if briefing.enemies_spotted else None

        if s.team == "T":
            if b.status == "planted":
                if briefing.enemies_spotted:
                    order = TacticalOrder(verb="push_and_clear", callout=briefing.enemies_spotted[0].callout, say=say)
                else:
                    target = "ct_spawn" if b.site == "A" else "b_doors"
                    order = TacticalOrder(verb="push_and_clear", callout=target)
            elif s.carries_bomb:
                site = "B" if s.callout in ("upper_tunnels", "b_tunnels_exit", "b_site", "b_back") else "A"
                order = TacticalOrder(verb="plant_bomb", site=site, callout=f"{site.lower()}_site", say=say)
            elif briefing.enemies_spotted:
                order = TacticalOrder(verb="push_and_clear", callout=briefing.enemies_spotted[0].callout, say=say)
            elif briefing.enemies_last_seen:
                order = TacticalOrder(verb="push_and_clear", callout=briefing.enemies_last_seen[0].callout)
            else:
                lanes = ("a_long", "a_short", "b_tunnels_exit")
                order = TacticalOrder(verb="push_and_clear", callout=lanes[s.slot % len(lanes)])
        else:
            if b.status == "planted":
                if briefing.enemies_alive == 0:
                    order = TacticalOrder(verb="defuse_bomb", engage_mode="hold_fire")
                else:
                    order = TacticalOrder(verb="defuse_bomb")
            elif briefing.enemies_spotted:
                order = TacticalOrder(verb="push_and_clear", callout=briefing.enemies_spotted[0].callout, say=say)
            elif briefing.enemies_last_seen:
                order = TacticalOrder(verb="push_and_clear", callout=briefing.enemies_last_seen[0].callout)
            else:
                lanes = ("a_long", "mid_doors", "upper_tunnels")
                order = TacticalOrder(verb="push_and_clear", callout=lanes[s.slot % len(lanes)])

        dt = (time.perf_counter() - t0) * 1000.0
        return AgentResponse(order=order, latency_ms=dt)


class CautiousAgent(TacticalAgent):
    """Slow-paced, silent-walk baseline that holds angles and falls back when damaged."""

    def __init__(self, name: str = "cautious") -> None:
        self.name = name

    def decide(
        self,
        briefing: LegalBriefing,
        trigger_reasons: tuple[str, ...],
        *,
        pov_rgb: Any | None = None,
    ) -> AgentResponse:
        t0 = time.perf_counter()
        s = briefing.self_state
        b = briefing.bomb

        # Fall back when low HP and under fire.
        if s.hp < 45 and "damage_taken" in trigger_reasons and b.status != "planted":
            safe = "t_spawn" if s.team == "T" else "ct_spawn"
            order = TacticalOrder(
                verb="fall_back",
                callout=safe,
                pace="run",
                say=f"Low HP ({s.hp}), falling back to {safe}",
            )
        elif s.team == "T":
            if b.status == "planted":
                post = "a_plat" if b.site == "A" else "b_back"
                watch = "a_site" if b.site == "A" else "b_site"
                order = TacticalOrder(verb="hold_angle", callout=post, watch_callout=watch, pace="walk")
            elif s.carries_bomb:
                site = "B" if s.callout in ("upper_tunnels", "b_tunnels_exit", "b_site", "b_back") else "A"
                order = TacticalOrder(verb="plant_bomb", site=site, callout=f"{site.lower()}_site", pace="walk")
            else:
                order = TacticalOrder(
                    verb="move_to",
                    callout="catwalk" if s.slot % 2 == 0 else "upper_tunnels",
                    pace="walk",
                )
        else:
            if b.status == "planted":
                order = TacticalOrder(
                    verb="defuse_bomb",
                    pace="walk" if (b.time_remaining_sec or 40.0) > 16.0 else "run",
                    engage_mode="hold_fire" if briefing.enemies_alive == 0 else "shoot",
                )
            else:
                anchors = (("a_plat", "a_ramp"), ("b_back", "b_tunnels_exit"), ("ct_mid", "mid_doors"))
                pos_co, watch_co = anchors[s.slot % len(anchors)]
                order = TacticalOrder(verb="hold_angle", callout=pos_co, watch_callout=watch_co, pace="walk")

        dt = (time.perf_counter() - t0) * 1000.0
        return AgentResponse(order=order, latency_ms=dt)


# ---------------------------------------------------------------------------
# Pluggable LLM API backends (OpenAI-compatible, Anthropic, Gemini)
# ---------------------------------------------------------------------------

# Official API USD per 1M tokens (input, output) for cost accounting.
# Note: output rate applies to both visible response tokens and thinking/reasoning tokens.
_MODEL_PRICING_PER_M: dict[str, tuple[float, float]] = {
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "claude-3-5-sonnet": (3.00, 15.00),
    "claude-3-5-haiku": (0.80, 4.00),
    "claude-sonnet-4": (3.00, 15.00),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-4-hydrogen": (1.50, 7.50),
    "gemini-4-neon": (3.00, 15.00),
    "gemini-4-carbon": (4.00, 20.00),
    "muse-spark-1.1": (1.25, 4.25),
    "inkling-2-mini": (0.15, 0.50),
}


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    m = model.lower()
    for prefix, (in_rate, out_rate) in _MODEL_PRICING_PER_M.items():
        if prefix in m:
            return (prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000.0
    return 0.0


def _http_post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout_sec: float = 30.0,
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        return json.loads(resp.read().decode("utf-8"))


class OpenAICompatibleAgent(TacticalAgent):
    """OpenAI / OpenRouter / vLLM / Ollama chat completions agent with structured JSON output."""

    wants_pov_vision: bool = True

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.2,
        timeout_sec: float = 45.0,
        use_json_schema: bool = True,
        max_tokens: int | None = None,
    ) -> None:
        self.model = model
        self.name = f"openai:{model}"
        self.api_key = (api_key or os.environ.get("OPENAI_API_KEY", "")).strip()
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.temperature = float(temperature)
        self.timeout_sec = float(timeout_sec)
        self.use_json_schema = bool(use_json_schema)
        self.max_tokens = max_tokens
        self._system_prompt = build_system_prompt()

    def decide(
        self,
        briefing: LegalBriefing,
        trigger_reasons: tuple[str, ...],
        *,
        pov_rgb: Any | None = None,
    ) -> AgentResponse:
        t0 = time.perf_counter()
        user_msg = briefing.to_prompt_text(trigger_reasons)
        user_content: Any = user_msg
        if pov_rgb is not None:
            from cs2rl.strikebench.metal_renderer import encode_rgb_base64_jpeg

            b64 = encode_rgb_base64_jpeg(pov_rgb, quality=72)
            user_content = [
                {"type": "text", "text": user_msg + "\n[Attached: live first-person 3D POV camera view]"},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "low"}},
            ]
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": self._system_prompt},
                {"role": "user", "content": user_content},
            ],
        }
        if self.max_tokens is not None:
            payload["max_tokens"] = int(self.max_tokens)
        if self.use_json_schema:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "tactical_order",
                    "strict": False,
                    "schema": ORDER_JSON_SCHEMA,
                },
            }
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        try:
            body = _http_post_json(
                f"{self.base_url}/chat/completions", payload, headers, self.timeout_sec
            )
            content = body["choices"][0]["message"].get("content") or ""
            u = body.get("usage", {})
            p_tok = int(u.get("prompt_tokens", 0))
            c_tok = int(u.get("completion_tokens", 0))
            usage = TokenUsage(
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                total_tokens=int(u.get("total_tokens", p_tok + c_tok)),
                estimated_cost_usd=estimate_cost_usd(self.model, p_tok, c_tok),
            )
            order = parse_tactical_order(content, fallback_callout=briefing.self_state.callout)
        except (urllib.error.URLError, KeyError, ValueError, TimeoutError) as exc:
            content = f"ERROR: {exc}"
            usage = TokenUsage()
            order = TacticalOrder(verb="hold_angle", callout=briefing.self_state.callout)

        dt = (time.perf_counter() - t0) * 1000.0
        return AgentResponse(order=order, usage=usage, latency_ms=dt, raw_text=content)

    def complete_json(
        self,
        system_prompt: str,
        user_text: str,
        *,
        images_rgb: Sequence[Any] | None = None,
    ) -> tuple[str, TokenUsage, float]:
        """Generic multimodal JSON completion for Team-IGL and 3D Perception Probe."""
        t0 = time.perf_counter()
        user_content: Any = user_text
        if images_rgb:
            from cs2rl.strikebench.metal_renderer import encode_rgb_base64_jpeg

            parts: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
            for img in images_rgb:
                if img is None:
                    continue
                b64 = encode_rgb_base64_jpeg(img, quality=78)
                parts.append(
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "high"}}
                )
            user_content = parts
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        }
        if self.max_tokens is not None:
            payload["max_tokens"] = int(self.max_tokens)
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        try:
            body = _http_post_json(
                f"{self.base_url}/chat/completions", payload, headers, self.timeout_sec
            )
            content = body["choices"][0]["message"].get("content") or ""
            u = body.get("usage", {})
            p_tok = int(u.get("prompt_tokens", 0))
            c_tok = int(u.get("completion_tokens", 0))
            usage = TokenUsage(
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                total_tokens=int(u.get("total_tokens", p_tok + c_tok)),
                estimated_cost_usd=estimate_cost_usd(self.model, p_tok, c_tok),
            )
        except (urllib.error.URLError, KeyError, ValueError, TimeoutError) as exc:
            content = f"ERROR: {exc}"
            usage = TokenUsage()
        return content, usage, (time.perf_counter() - t0) * 1000.0


class AnthropicAgent(TacticalAgent):
    """Anthropic Messages API agent using forced tool-call structured output."""

    wants_pov_vision: bool = True

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str = "https://api.anthropic.com",
        temperature: float = 0.2,
        timeout_sec: float = 30.0,
    ) -> None:
        self.model = model
        self.name = f"anthropic:{model}"
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self.base_url = base_url.rstrip("/")
        self.temperature = float(temperature)
        self.timeout_sec = float(timeout_sec)
        self._system_prompt = build_system_prompt()

    def decide(
        self,
        briefing: LegalBriefing,
        trigger_reasons: tuple[str, ...],
        *,
        pov_rgb: Any | None = None,
    ) -> AgentResponse:
        t0 = time.perf_counter()
        user_msg = briefing.to_prompt_text(trigger_reasons)
        user_content: Any = user_msg
        if pov_rgb is not None:
            from cs2rl.strikebench.metal_renderer import encode_rgb_base64_jpeg

            b64 = encode_rgb_base64_jpeg(pov_rgb, quality=72)
            user_content = [
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/jpeg", "data": b64},
                },
                {"type": "text", "text": user_msg + "\n[Attached: live first-person 3D POV camera view]"},
            ]
        payload = {
            "model": self.model,
            "max_tokens": 256,
            "temperature": self.temperature,
            "system": self._system_prompt,
            "messages": [{"role": "user", "content": user_content}],
            "tools": [
                {
                    "name": "issue_tactical_order",
                    "description": "Issue a structured CS2 tactical order.",
                    "input_schema": ORDER_JSON_SCHEMA,
                }
            ],
            "tool_choice": {"type": "tool", "name": "issue_tactical_order"},
        }
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
        }
        try:
            body = _http_post_json(f"{self.base_url}/v1/messages", payload, headers, self.timeout_sec)
            tool_input: dict[str, Any] = {}
            raw_text = ""
            for block in body.get("content", []):
                if block.get("type") == "tool_use":
                    tool_input = block.get("input", {})
                    raw_text = json.dumps(tool_input)
                    break
                if block.get("type") == "text":
                    raw_text = block.get("text", "")
            u = body.get("usage", {})
            p_tok = int(u.get("input_tokens", 0))
            c_tok = int(u.get("output_tokens", 0))
            usage = TokenUsage(
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                total_tokens=p_tok + c_tok,
                estimated_cost_usd=estimate_cost_usd(self.model, p_tok, c_tok),
            )
            order = parse_tactical_order(
                tool_input or raw_text, fallback_callout=briefing.self_state.callout
            )
        except (urllib.error.URLError, KeyError, ValueError, TimeoutError) as exc:
            raw_text = f"ERROR: {exc}"
            usage = TokenUsage()
            order = TacticalOrder(verb="hold_angle", callout=briefing.self_state.callout)

        dt = (time.perf_counter() - t0) * 1000.0
        return AgentResponse(order=order, usage=usage, latency_ms=dt, raw_text=raw_text)


class GeminiAgent(TacticalAgent):
    """Google Gemini API agent using native JSON responseMimeType."""

    wants_pov_vision: bool = True

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        temperature: float = 0.2,
        timeout_sec: float = 45.0,
        thinking_level: str | None = None,
    ) -> None:
        if "@" in model and thinking_level is None:
            model, thinking_level = model.rsplit("@", 1)
        self.model = model.strip()
        self.thinking_level = thinking_level.strip().upper() if thinking_level else None
        suffix = f"@{self.thinking_level.lower()}" if self.thinking_level else ""
        self.name = f"gemini:{self.model}{suffix}"
        self.api_key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
        self.temperature = float(temperature)
        self.timeout_sec = float(timeout_sec)
        self._system_prompt = build_system_prompt()

    def decide(
        self,
        briefing: LegalBriefing,
        trigger_reasons: tuple[str, ...],
        *,
        pov_rgb: Any | None = None,
    ) -> AgentResponse:
        t0 = time.perf_counter()
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.api_key}"
        )
        parts: list[dict[str, Any]] = [{"text": briefing.to_prompt_text(trigger_reasons)}]
        if pov_rgb is not None:
            from cs2rl.strikebench.metal_renderer import encode_rgb_base64_jpeg

            b64 = encode_rgb_base64_jpeg(pov_rgb, quality=72)
            parts.append({"inlineData": {"mimeType": "image/jpeg", "data": b64}})
            parts.append({"text": "[Attached: live first-person 3D POV camera view]"})
        gen_cfg: dict[str, Any] = {
            "temperature": self.temperature,
            "responseMimeType": "application/json",
        }
        if self.thinking_level:
            gen_cfg["thinkingConfig"] = {"thinkingLevel": self.thinking_level}
        payload = {
            "systemInstruction": {"parts": [{"text": self._system_prompt}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": gen_cfg,
        }
        try:
            body = _http_post_json(url, payload, {}, self.timeout_sec)
            content = body["candidates"][0]["content"]["parts"][0]["text"]
            u = body.get("usageMetadata", {})
            p_tok = int(u.get("promptTokenCount", 0))
            cand_tok = int(u.get("candidatesTokenCount", 0))
            thought_tok = int(u.get("thoughtsTokenCount", 0))
            tot_tok = int(u.get("totalTokenCount", p_tok + cand_tok + thought_tok))
            # Google bills thinking/reasoning tokens at the output token rate.
            c_tok = max(cand_tok + thought_tok, max(0, tot_tok - p_tok))
            usage = TokenUsage(
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                total_tokens=tot_tok,
                estimated_cost_usd=estimate_cost_usd(self.model, p_tok, c_tok),
            )
            order = parse_tactical_order(content, fallback_callout=briefing.self_state.callout)
        except (urllib.error.URLError, KeyError, ValueError, TimeoutError) as exc:
            content = f"ERROR: {exc}"
            usage = TokenUsage()
            order = TacticalOrder(verb="hold_angle", callout=briefing.self_state.callout)

        dt = (time.perf_counter() - t0) * 1000.0
        return AgentResponse(order=order, usage=usage, latency_ms=dt, raw_text=content)

    def complete_json(
        self,
        system_prompt: str,
        user_text: str,
        *,
        images_rgb: Sequence[Any] | None = None,
    ) -> tuple[str, TokenUsage, float]:
        """Generic multimodal JSON completion for Team-IGL and 3D Perception Probe."""
        t0 = time.perf_counter()
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.api_key}"
        )
        parts: list[dict[str, Any]] = [{"text": user_text}]
        if images_rgb:
            from cs2rl.strikebench.metal_renderer import encode_rgb_base64_jpeg

            for img in images_rgb:
                if img is None:
                    continue
                b64 = encode_rgb_base64_jpeg(img, quality=78)
                parts.append({"inlineData": {"mimeType": "image/jpeg", "data": b64}})
        gen_cfg: dict[str, Any] = {
            "temperature": self.temperature,
            "responseMimeType": "application/json",
        }
        if self.thinking_level:
            gen_cfg["thinkingConfig"] = {"thinkingLevel": self.thinking_level}
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": gen_cfg,
        }
        try:
            body = _http_post_json(url, payload, {}, self.timeout_sec)
            content = body["candidates"][0]["content"]["parts"][0]["text"]
            u = body.get("usageMetadata", {})
            p_tok = int(u.get("promptTokenCount", 0))
            cand_tok = int(u.get("candidatesTokenCount", 0))
            thought_tok = int(u.get("thoughtsTokenCount", 0))
            tot_tok = int(u.get("totalTokenCount", p_tok + cand_tok + thought_tok))
            # Google bills thinking/reasoning tokens at the output token rate.
            c_tok = max(cand_tok + thought_tok, max(0, tot_tok - p_tok))
            usage = TokenUsage(
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                total_tokens=tot_tok,
                estimated_cost_usd=estimate_cost_usd(self.model, p_tok, c_tok),
            )
        except (urllib.error.URLError, KeyError, ValueError, TimeoutError) as exc:
            content = f"ERROR: {exc}"
            usage = TokenUsage()
        return content, usage, (time.perf_counter() - t0) * 1000.0


BASELINE_AGENTS: tuple[str, ...] = ("mock", "scripted_default", "aggressive", "cautious")


def create_agent(spec: str, **kwargs: Any) -> TacticalAgent:
    """Create a `TacticalAgent` from a string spec.

    Supported specs:
    - Local baselines: `"mock"`, `"scripted_default"`, `"aggressive"`, `"cautious"`
    - CounterStrike-10K Visual RL: `"rl_cs10k"`, `"rl_visual:<checkpoint.pt>"`
    - LLM / VLM backends: `"openai:<model>"`, `"anthropic:<model>"`, `"gemini:<model>"`
    """
    s = spec.strip()
    low = s.lower()
    if low == "mock":
        return MockAgent()
    if low == "scripted_default":
        return ScriptedDefaultAgent()
    if low == "aggressive":
        return AggressiveAgent()
    if low == "cautious":
        return CautiousAgent()
    if low == "rl_cs10k":
        from cs2rl.strikebench.visual_agent import VisualPolicyAgent

        return VisualPolicyAgent(name="rl_cs10k", **kwargs)
    if ":" in s:
        provider, model = s.split(":", 1)
        p = provider.strip().lower()
        m = model.strip()
        if p == "openai":
            return OpenAICompatibleAgent(m, **kwargs)
        if p == "muse":
            ag = OpenAICompatibleAgent(
                m,
                api_key=kwargs.pop("api_key", None) or os.environ.get("MUSE_API_KEY") or os.environ.get("MODEL_API_KEY", ""),
                base_url=kwargs.pop("base_url", None) or os.environ.get("MUSE_BASE_URL", "https://api.meta.ai/v1"),
                use_json_schema=False,
                max_tokens=kwargs.pop("max_tokens", 4096),
                **kwargs,
            )
            ag.name = f"muse:{m}"
            return ag
        if p == "anthropic":
            return AnthropicAgent(m, **kwargs)
        if p == "gemini":
            return GeminiAgent(m, **kwargs)
        if p in ("rl_visual", "visual", "rl"):
            from cs2rl.strikebench.visual_agent import VisualPolicyAgent

            return VisualPolicyAgent(checkpoint_path=m, **kwargs)
        if p == "eyes_rl":
            from cs2rl.strikebench.eyes_policy import EyesRLAgent

            return EyesRLAgent(checkpoint_path=m, name=f"eyes_rl:{Path(m).stem}", **kwargs)
        if p == "eyes_combat":
            from scripts.train_eyes_combat_ppo import EyesCombatAgent

            ckpt = Path(m)
            if not ckpt.is_file() and m == "v6_best":
                ckpt = Path("outputs/eyes_rl_v5/combat_best.pt")
            return EyesCombatAgent(checkpoint_path=ckpt, name=f"eyes_combat:{m}", **kwargs)
    raise ValueError(
        f"Unknown agent spec {spec!r}. Expected one of {BASELINE_AGENTS}, "
        "'rl_cs10k', 'rl_visual:<ckpt.pt>', 'openai:<model>', 'anthropic:<model>', or 'gemini:<model>'."
    )
