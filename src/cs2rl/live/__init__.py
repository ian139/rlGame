"""Live `-insecure` CS2 online RL environment, parallel fleet bridge, scenarios, and PPO trainer."""

from __future__ import annotations

from cs2rl.live.dagger import (
    DAggerRolloutBuffer,
    LiveDAggerConfig,
    LiveDAggerTrainer,
    compute_privileged_teacher_action,
    load_policy_for_dagger,
)
from cs2rl.live.live_env import LiveCS2Env, LiveCS2EnvConfig
from cs2rl.live.ppo import (
    OnlinePPOConfig,
    OnlinePPOTrainer,
    RolloutBuffer,
    evaluate_factorized_actions,
    load_stage1_critic_and_norm,
    load_stage2_actor,
    sample_factorized_action,
)
from cs2rl.live.protocol import (
    CS2ServerBridgeClient,
    EncodedCriticState,
    LivePlayerState,
    LiveServerSnapshot,
    LiveVisibilityTargets,
    compute_live_step_reward,
    encode_live_critic_state,
    encode_live_player_features,
    project_visible_enemies,
    select_ego_player,
)
from cs2rl.live.scenarios import (
    DUST2_COMBAT_SCENARIOS,
    FAST_EVAL_SCENARIO_NAMES,
    SCENARIO_BY_NAME,
    CombatScenario,
    ScenarioBank,
    SpawnPoint,
    resolve_scenarios,
)
from cs2rl.live.vec_live_env import (
    LiveWorkerSpec,
    VectorizedLiveCS2Env,
    default_worker_specs,
)
from cs2rl.live.x11_bridge import (
    BUTTON_TO_X11_KEYSYM,
    BUTTON_TO_X11_MOUSE,
    ClientBridge,
    MockClientBridge,
    X11BridgeConfig,
    X11ClientBridge,
    weapon_class_to_key,
)

__all__ = [
    "BUTTON_TO_X11_KEYSYM",
    "BUTTON_TO_X11_MOUSE",
    "CS2ServerBridgeClient",
    "ClientBridge",
    "CombatScenario",
    "DAggerRolloutBuffer",
    "DUST2_COMBAT_SCENARIOS",
    "EncodedCriticState",
    "FAST_EVAL_SCENARIO_NAMES",
    "LiveCS2Env",
    "LiveCS2EnvConfig",
    "LiveDAggerConfig",
    "LiveDAggerTrainer",
    "LivePlayerState",
    "LiveServerSnapshot",
    "LiveVisibilityTargets",
    "LiveWorkerSpec",
    "MockClientBridge",
    "OnlinePPOConfig",
    "OnlinePPOTrainer",
    "RolloutBuffer",
    "SCENARIO_BY_NAME",
    "ScenarioBank",
    "SpawnPoint",
    "VectorizedLiveCS2Env",
    "X11BridgeConfig",
    "X11ClientBridge",
    "compute_live_step_reward",
    "compute_privileged_teacher_action",
    "default_worker_specs",
    "encode_live_critic_state",
    "encode_live_player_features",
    "evaluate_factorized_actions",
    "load_policy_for_dagger",
    "load_stage1_critic_and_norm",
    "load_stage2_actor",
    "project_visible_enemies",
    "resolve_scenarios",
    "sample_factorized_action",
    "select_ego_player",
    "weapon_class_to_key",
]
