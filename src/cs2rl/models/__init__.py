"""Models and action representations shared across action and world modeling tracks."""

from cs2rl.models.action_space import ActionSpace, ActionSpaceConfig
from cs2rl.models.critic import (
    SetIQLCritic,
    SetIQLCriticConfig,
    expectile_loss,
    iql_losses,
)
from cs2rl.models.policy import (
    VisualActionPolicy,
    VisualActionPolicyConfig,
    build_policy_from_config,
    compute_policy_losses,
    shift_prev_action,
)

__all__ = [
    "ActionSpace",
    "ActionSpaceConfig",
    "SetIQLCritic",
    "SetIQLCriticConfig",
    "VisualActionPolicy",
    "VisualActionPolicyConfig",
    "build_policy_from_config",
    "compute_policy_losses",
    "expectile_loss",
    "iql_losses",
    "shift_prev_action",
]
