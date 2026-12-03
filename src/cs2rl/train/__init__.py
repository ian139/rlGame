"""Training utilities, device/MPS memory guardrails, checkpointing, and resumable runners."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cs2rl.train.checkpoint import CheckpointManager, PreemptionHandler, ResumeState
from cs2rl.train.device import (
    clear_device_cache,
    configure_mps_watermarks,
    device_memory_mb,
    pick_device,
    sdpa_dropout,
)

if TYPE_CHECKING:
    from cs2rl.train.train_critic import (
        CriticDataConfig,
        CriticMpsConfig,
        CriticTrainConfig,
        IQLHyperConfig,
        LoadedCriticCheckpoint,
        NormalizationConfig,
        PreparedCriticData,
        TrainLoopConfig,
        load_critic_checkpoint,
        load_critic_train_config,
        load_split_eval_rounds,
        prepare_critic_data,
        train_critic,
        train_critic_from_datasets,
    )
    from cs2rl.train.train_policy import (
        ADVANTAGE_PARQUET_SCHEMA,
        VALID_POLICY_VARIANTS,
        AdvantageSidecar,
        JoinedAdvantages,
        compute_awr_weights,
        evaluate_policy_validation,
        join_batch_advantages,
        load_advantage_sidecar,
        load_policy_checkpoint,
        policy_collate_fn,
        precompute_advantages,
        resolve_policy_config,
        train_policy,
        train_policy_from_datasets,
    )

_LAZY_TRAIN_CRITIC_EXPORTS: frozenset[str] = frozenset(
    {
        "CriticDataConfig",
        "CriticMpsConfig",
        "CriticTrainConfig",
        "IQLHyperConfig",
        "LoadedCriticCheckpoint",
        "NormalizationConfig",
        "PreparedCriticData",
        "TrainLoopConfig",
        "load_critic_checkpoint",
        "load_critic_train_config",
        "load_split_eval_rounds",
        "prepare_critic_data",
        "train_critic",
        "train_critic_from_datasets",
    }
)

_LAZY_TRAIN_POLICY_EXPORTS: frozenset[str] = frozenset(
    {
        "ADVANTAGE_PARQUET_SCHEMA",
        "AdvantageSidecar",
        "JoinedAdvantages",
        "VALID_POLICY_VARIANTS",
        "compute_awr_weights",
        "evaluate_policy_validation",
        "join_batch_advantages",
        "load_advantage_sidecar",
        "load_policy_checkpoint",
        "policy_collate_fn",
        "precompute_advantages",
        "resolve_policy_config",
        "train_policy",
        "train_policy_from_datasets",
    }
)


def __getattr__(name: str) -> Any:
    if name in _LAZY_TRAIN_CRITIC_EXPORTS:
        import importlib

        _tc = importlib.import_module("cs2rl.train.train_critic")
        for export_name in _LAZY_TRAIN_CRITIC_EXPORTS:
            globals()[export_name] = getattr(_tc, export_name)
        return globals()[name]
    if name in _LAZY_TRAIN_POLICY_EXPORTS:
        import importlib

        _tp = importlib.import_module("cs2rl.train.train_policy")
        for export_name in _LAZY_TRAIN_POLICY_EXPORTS:
            globals()[export_name] = getattr(_tp, export_name)
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)


__all__ = [
    "ADVANTAGE_PARQUET_SCHEMA",
    "AdvantageSidecar",
    "CheckpointManager",
    "CriticDataConfig",
    "CriticMpsConfig",
    "CriticTrainConfig",
    "IQLHyperConfig",
    "JoinedAdvantages",
    "LoadedCriticCheckpoint",
    "NormalizationConfig",
    "PreemptionHandler",
    "PreparedCriticData",
    "ResumeState",
    "TrainLoopConfig",
    "VALID_POLICY_VARIANTS",
    "clear_device_cache",
    "compute_awr_weights",
    "configure_mps_watermarks",
    "device_memory_mb",
    "evaluate_policy_validation",
    "join_batch_advantages",
    "load_advantage_sidecar",
    "load_critic_checkpoint",
    "load_critic_train_config",
    "load_policy_checkpoint",
    "load_split_eval_rounds",
    "pick_device",
    "policy_collate_fn",
    "precompute_advantages",
    "prepare_critic_data",
    "resolve_policy_config",
    "sdpa_dropout",
    "train_critic",
    "train_critic_from_datasets",
    "train_policy",
    "train_policy_from_datasets",
]
