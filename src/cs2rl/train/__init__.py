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


def __getattr__(name: str) -> Any:
    if name in _LAZY_TRAIN_CRITIC_EXPORTS:
        import importlib

        _tc = importlib.import_module("cs2rl.train.train_critic")
        for export_name in _LAZY_TRAIN_CRITIC_EXPORTS:
            globals()[export_name] = getattr(_tc, export_name)
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)


__all__ = [
    "CheckpointManager",
    "CriticDataConfig",
    "CriticMpsConfig",
    "CriticTrainConfig",
    "IQLHyperConfig",
    "LoadedCriticCheckpoint",
    "NormalizationConfig",
    "PreemptionHandler",
    "PreparedCriticData",
    "ResumeState",
    "TrainLoopConfig",
    "clear_device_cache",
    "configure_mps_watermarks",
    "device_memory_mb",
    "load_critic_checkpoint",
    "load_critic_train_config",
    "load_split_eval_rounds",
    "pick_device",
    "prepare_critic_data",
    "sdpa_dropout",
    "train_critic",
    "train_critic_from_datasets",
]
