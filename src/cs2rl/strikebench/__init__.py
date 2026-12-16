"""StrikeBench v2: Real 3D Metal RL & VLM Battle Arena on Dust II."""

from cs2rl.strikebench.agents import (
    BASELINE_AGENTS,
    AgentResponse,
    AggressiveAgent,
    AnthropicAgent,
    CautiousAgent,
    GeminiAgent,
    MockAgent,
    OpenAICompatibleAgent,
    ScriptedDefaultAgent,
    TacticalAgent,
    TokenUsage,
    create_agent,
)
from cs2rl.strikebench.metal_renderer import (
    AnimationTracker,
    MetalPOVRenderer,
    MetalRendererConfig,
    encode_rgb_base64_jpeg,
    encode_rgb_jpeg,
    get_metal_renderer,
    is_metal_available,
)
from cs2rl.strikebench.scoring import (
    PillarScores,
    PillarScoreTracker,
    aggregate_pillar_scores,
)
from cs2rl.strikebench.visual_agent import (
    VisualPolicyAgent,
    find_default_cs10k_checkpoint,
)
from cs2rl.strikebench.callouts import (
    CALLOUT_BY_NAME,
    CALLOUT_NAMES,
    DUST2_CALLOUTS,
    CalloutZone,
    callout_anchor,
    position_to_callout,
    resolve_callout,
    verify_callouts_on_navmesh,
)
from cs2rl.strikebench.controller import (
    TacticalActionExecutor,
    TacticalTriggerTracker,
    TeamRadioBus,
    TriggerConfig,
)
from cs2rl.strikebench.observer import (
    LegalBriefing,
    decode_legal_observation,
    serialize_legal_briefing,
)
from cs2rl.strikebench.orders import (
    ORDER_JSON_SCHEMA,
    RadioMessage,
    TacticalOrder,
    parse_tactical_order,
)
from cs2rl.strikebench.replay import StrikeBenchReplayRecorder
from cs2rl.strikebench.runner import (
    BenchmarkSummary,
    RoundResult,
    run_benchmark,
    run_round,
    save_benchmark_report,
)
from cs2rl.strikebench.scenarios import (
    SCENARIO_BY_NAME,
    SCENARIO_NAMES,
    STRIKEBENCH_SCENARIOS,
    resolve_strikebench_scenarios,
)

__all__ = [
    "AgentResponse",
    "AggressiveAgent",
    "AnthropicAgent",
    "BASELINE_AGENTS",
    "BenchmarkSummary",
    "CALLOUT_BY_NAME",
    "CALLOUT_NAMES",
    "CalloutZone",
    "CautiousAgent",
    "DUST2_CALLOUTS",
    "GeminiAgent",
    "LegalBriefing",
    "MockAgent",
    "ORDER_JSON_SCHEMA",
    "OpenAICompatibleAgent",
    "RadioMessage",
    "RoundResult",
    "SCENARIO_BY_NAME",
    "SCENARIO_NAMES",
    "STRIKEBENCH_SCENARIOS",
    "ScriptedDefaultAgent",
    "StrikeBenchReplayRecorder",
    "TacticalActionExecutor",
    "TacticalAgent",
    "TacticalOrder",
    "TacticalTriggerTracker",
    "TeamRadioBus",
    "TokenUsage",
    "TriggerConfig",
    "callout_anchor",
    "create_agent",
    "decode_legal_observation",
    "parse_tactical_order",
    "position_to_callout",
    "resolve_callout",
    "resolve_strikebench_scenarios",
    "run_benchmark",
    "run_round",
    "save_benchmark_report",
    "serialize_legal_briefing",
    "verify_callouts_on_navmesh",
]
