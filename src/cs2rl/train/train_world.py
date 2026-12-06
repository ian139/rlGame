"""Training pipeline for Stage 3 Factorized Multi-View World Model (`FactDiT-57M`)."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import os
import random
import signal
import time
from collections import OrderedDict, deque
from collections.abc import Iterator, Sequence
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Sampler

from cs2rl.data.world_dataset import (
    CoVisibleWeightedSampler,
    LatentShardDataset,
    ShardGroupedSampler,
    world_collate_fn,
)
from cs2rl.models.world_model import FactDiTConfig, FactDiTWorldModel
from cs2rl.train.checkpoint import CheckpointManager, PreemptionHandler, ResumeState
from cs2rl.train.device import clear_device_cache, configure_mps_watermarks, device_memory_mb

VALID_STAGES: tuple[str, ...] = (
    "smoke_recon",
    "stage3a",
    "stage3b_synced",
    "stage3b_unmatched",
)


class _LossForwardWrapper(torch.nn.Module):
    """Wrap `FactDiTWorldModel.compute_loss` as `forward` so DDP syncs gradients."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, batch: dict[str, Any]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return self.model.compute_loss(batch)


class _DistributedBatchSamplerWrapper(Sampler[list[int]]):
    """Shard a batch sampler evenly across DDP ranks so all ranks execute equal steps."""

    def __init__(self, base_sampler: Sampler[list[int]], *, rank: int, world_size: int) -> None:
        self.base_sampler = base_sampler
        self.rank = int(rank)
        self.world_size = int(world_size)

    def set_epoch(self, epoch: int) -> None:
        if hasattr(self.base_sampler, "set_epoch"):
            self.base_sampler.set_epoch(epoch)

    def __len__(self) -> int:
        return len(self.base_sampler) // self.world_size

    def __iter__(self) -> Iterator[list[int]]:
        batches = list(self.base_sampler)
        usable = (len(batches) // self.world_size) * self.world_size
        for batch in batches[self.rank : usable : self.world_size]:
            yield batch


def resolve_device(device_str: str = "cpu", *, allow_mps: bool = False) -> torch.device:
    """Resolve training device while enforcing local Apple MPS isolation."""
    dev = torch.device(device_str)
    if dev.type == "mps":
        if not allow_mps:
            raise ValueError(
                "Apple MPS GPU is prohibited by default for Stage 3 training; "
                "use 'cpu' or 'cuda', or pass --allow-mps explicitly."
            )
        configure_mps_watermarks(high=0.25, low=0.15)
    elif dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested, but torch.cuda.is_available() is False.")
    return dev


def resolve_precision(
    precision: str | None, device: torch.device
) -> tuple[str, torch.dtype | None, bool]:
    """Return `(effective_precision, amp_dtype, use_grad_scaler)` for `device`."""
    prec = str(precision or "bf16").strip().lower()
    if prec not in ("fp32", "bf16", "fp16"):
        raise ValueError(f"Unsupported precision {precision!r}; expected 'fp32', 'bf16', or 'fp16'.")
    if device.type != "cuda":
        return ("fp32", None, False)
    if prec == "bf16":
        if torch.cuda.is_bf16_supported():
            return ("bf16", torch.bfloat16, False)
        return ("fp16", torch.float16, True)
    if prec == "fp16":
        return ("fp16", torch.float16, True)
    return ("fp32", None, False)


def resolve_mirror_dir(mirror_dir: str | Path | None, cfg: dict[str, Any]) -> Path | None:
    """Resolve optional checkpoint mirror directory (`'auto'` uses Colab Drive only if mounted)."""
    if mirror_dir is None:
        return None
    raw = str(mirror_dir).strip()
    if not raw:
        return None
    if raw.lower() == "auto":
        drive_mount = Path("/content/drive/MyDrive")
        if not drive_mount.is_dir():
            return None
        training = cfg.get("training", {}) if isinstance(cfg.get("training"), dict) else {}
        root = training.get("drive_mirror_root")
        return Path(str(root)) if root else None
    return Path(raw)


def resolve_stage_config(
    cfg: dict[str, Any],
    *,
    stage: str | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    """Merge Stage 3 training defaults, per-stage YAML settings, and explicit overrides."""
    training = cfg.get("training", {}) if isinstance(cfg.get("training"), dict) else {}
    data_cfg = cfg.get("data", {}) if isinstance(cfg.get("data"), dict) else {}

    eff_stage = str(stage if stage is not None else training.get("stage", "smoke_recon"))
    if eff_stage not in VALID_STAGES:
        raise ValueError(f"Unsupported stage {eff_stage!r}; expected one of {VALID_STAGES}.")

    stages = training.get("stages", {}) if isinstance(training.get("stages"), dict) else {}
    stage_cfg = stages.get(eff_stage, {}) if isinstance(stages.get(eff_stage), dict) else {}

    def pick(key: str, default: Any = None) -> Any:
        if overrides.get(key) is not None:
            return overrides[key]
        if key in stage_cfg and stage_cfg[key] is not None:
            return stage_cfg[key]
        if key in training and training[key] is not None:
            return training[key]
        if key in data_cfg and data_cfg[key] is not None:
            return data_cfg[key]
        return default

    explicit_epochs = overrides.get("epochs")
    if explicit_epochs is None and "epochs" in stage_cfg and stage_cfg["epochs"] is not None:
        explicit_epochs = int(stage_cfg["epochs"])
    elif explicit_epochs is not None:
        explicit_epochs = int(explicit_epochs)

    max_steps_val = pick("max_steps", None)
    max_steps = int(max_steps_val) if max_steps_val is not None else None
    if max_steps is not None and max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {max_steps}")

    fallback_epochs = int(training.get("epochs", 1))
    if explicit_epochs is not None and explicit_epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {explicit_epochs}")

    recon_aux_raw = overrides.get("recon_aux_enabled")
    if recon_aux_raw is None and "recon_aux_enabled" in stage_cfg:
        recon_aux_raw = stage_cfg["recon_aux_enabled"]

    warmup_val = pick("warmup_steps", None)
    save_every_steps_val = pick("save_every_steps", None)
    val_every_steps_val = pick("val_every_steps", None)
    val_max_batches_val = pick("val_max_batches", None)

    return {
        "stage": eff_stage,
        "num_views": int(pick("num_views", 1)),
        "expand_views": bool(pick("expand_views", False)),
        "unmatched_round": bool(pick("unmatched_round", eff_stage == "stage3b_unmatched")),
        "covisible_oversample_ratio": float(pick("covisible_oversample_ratio", 0.5)),
        "view_selection": pick("view_selection", None),
        "batch_size": int(pick("batch_size", 4)),
        "num_workers": int(pick("num_workers", 2)),
        "lr": float(pick("lr", 1.0e-4)),
        "weight_decay": float(pick("weight_decay", 0.01)),
        "grad_clip": float(pick("grad_clip", 1.0)),
        "warmup_steps": int(warmup_val) if warmup_val is not None else None,
        "min_lr_ratio": float(pick("min_lr_ratio", 0.1)),
        "precision": str(pick("precision", "bf16")),
        "explicit_epochs": explicit_epochs,
        "fallback_epochs": fallback_epochs,
        "max_steps": max_steps,
        "save_every_seconds": float(pick("save_every_seconds", 900.0)),
        "save_every_steps": int(save_every_steps_val) if save_every_steps_val is not None else None,
        "val_every_steps": int(val_every_steps_val) if val_every_steps_val is not None else None,
        "val_max_batches": int(val_max_batches_val) if val_max_batches_val is not None else None,
        "keep_last_checkpoints": int(pick("keep_last_checkpoints", 3)),
        "shard_cache_size": int(pick("shard_cache_size", 4)),
        "plucker_origin_scale": float(pick("plucker_origin_scale", 1000.0)),
        "recon_aux_enabled": bool(recon_aux_raw) if recon_aux_raw is not None else None,
        "seed": int(pick("seed", 0)),
    }


def _extract_round_keys(manifest: pd.DataFrame) -> list[tuple[str, int]]:
    keys: list[tuple[str, int]] = []
    for idx in range(len(manifest)):
        row = manifest.iloc[idx]
        match_id = str(row.get("match_id", ""))
        raw_round = row.get("round_idx", idx)
        round_idx = int(raw_round) if pd.notna(raw_round) else idx
        keys.append((match_id, round_idx))
    return keys


def _worker_init_ignore_signals(worker_id: int) -> None:
    """Ignore SIGTERM/SIGINT in DataLoader workers so process-group signals are handled cleanly."""
    _ = worker_id
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _shutdown_dataloader_iter(loader_iter: Iterator[Any] | None) -> None:
    """Explicitly shut down DataLoader workers without PyTorch's 5s-10s SIGTERM stall."""
    if loader_iter is None:
        return
    workers = list(getattr(loader_iter, "_workers", []) or [])
    if workers:
        pin_thread = getattr(loader_iter, "_pin_memory_thread", None)
        if pin_thread is not None:
            pin_done = getattr(loader_iter, "_pin_memory_thread_done_event", None)
            if pin_done is not None:
                with contextlib.suppress(Exception):
                    pin_done.set()
            result_q = getattr(loader_iter, "_worker_result_queue", None)
            if result_q is not None:
                with contextlib.suppress(Exception):
                    if hasattr(result_q, "put_nowait"):
                        result_q.put_nowait((None, None))
                    else:
                        result_q.put((None, None))
            with contextlib.suppress(Exception):
                pin_thread.join(timeout=0.5)

        done_event = getattr(loader_iter, "_workers_done_event", None)
        if done_event is not None:
            with contextlib.suppress(Exception):
                done_event.set()
        for q in getattr(loader_iter, "_index_queues", []) or []:
            with contextlib.suppress(Exception):
                if hasattr(q, "put_nowait"):
                    q.put_nowait(None)
                else:
                    q.put(None)

        deadline = time.monotonic() + 0.5
        for w in workers:
            with contextlib.suppress(Exception):
                if w.is_alive():
                    remaining = max(0.0, deadline - time.monotonic())
                    w.join(timeout=remaining)

        lingering: list[Any] = []
        for w in workers:
            with contextlib.suppress(Exception):
                if w.is_alive():
                    lingering.append(w)

        if lingering:
            # Unregister PyTorch's SIGCHLD worker PID tracking before SIGKILL so
            # SIGCHLD does not raise RuntimeError inside w.join() and leave
            # w._popen.returncode=None (which stalls _shutdown_workers() for 5.0s).
            with contextlib.suppress(Exception):
                torch.utils.data._utils.signal_handling._remove_worker_pids(id(loader_iter))
            if hasattr(loader_iter, "_worker_pids_set"):
                with contextlib.suppress(Exception):
                    loader_iter._worker_pids_set = False

            for w in lingering:
                with contextlib.suppress(Exception):
                    if w.is_alive() and w.pid:
                        os.kill(w.pid, signal.SIGKILL)

            reap_deadline = time.monotonic() + 1.0
            for w in workers:
                with contextlib.suppress(Exception):
                    while w.is_alive() and time.monotonic() < reap_deadline:
                        time.sleep(0.005)
                    w.join(timeout=0.0 if w.is_alive() else 1.0)
                    w.is_alive()

    shutdown = getattr(loader_iter, "_shutdown_workers", None)
    if callable(shutdown):
        with contextlib.suppress(Exception):
            shutdown()


class RoundMixingBatchSampler(Sampler[list[int]]):
    """Batch sampler ensuring distinct `(match_id, round_idx)` entries per batch.

    Wrapping `CoVisibleWeightedSampler` or `ShardGroupedSampler` identically for both
    `stage3b_synced` and `stage3b_unmatched` guarantees identical view-trace selection
    while ensuring `permute_unmatched_round_batch` always receives `B >= 2` items from
    distinct rounds.
    """

    def __init__(
        self,
        base_sampler: Sampler[int],
        manifest: pd.DataFrame,
        batch_size: int,
        *,
        drop_last: bool = False,
        min_batch_size: int = 1,
        require_distinct_rounds: bool = False,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if min_batch_size < 1:
            raise ValueError(f"min_batch_size must be >= 1, got {min_batch_size}")

        self.base_sampler = base_sampler
        self.batch_size = int(batch_size)
        self.drop_last = bool(drop_last)
        self.require_distinct_rounds = bool(require_distinct_rounds)
        self.min_batch_size = (
            max(2, int(min_batch_size)) if self.require_distinct_rounds else int(min_batch_size)
        )
        self.round_keys = _extract_round_keys(manifest)
        self.distinct_rounds = set(self.round_keys)
        self._round_to_indices: OrderedDict[tuple[str, int], list[int]] = OrderedDict()
        for idx, rk in enumerate(self.round_keys):
            self._round_to_indices.setdefault(rk, []).append(idx)

        n = len(self.base_sampler)
        if self.require_distinct_rounds:
            if self.batch_size < 2:
                raise ValueError(
                    f"unmatched_round=True requires batch_size >= 2, got {self.batch_size}"
                )
            if len(self.distinct_rounds) < self.min_batch_size:
                raise ValueError(
                    f"unmatched_round=True requires >= {self.min_batch_size} distinct "
                    f"(match_id, round_idx) rounds, found {len(self.distinct_rounds)}"
                )
            if self.drop_last and len(self.distinct_rounds) < self.batch_size:
                raise ValueError(
                    f"unmatched_round=True with drop_last=True requires >= {self.batch_size} "
                    f"distinct rounds, found {len(self.distinct_rounds)}"
                )
            if n < self.min_batch_size:
                raise ValueError(
                    f"unmatched_round=True requires >= {self.min_batch_size} samples, got {n}"
                )

        self._epoch = 0
        self._cached_epoch: int | None = None
        self._cached_batches: list[list[int]] = []

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)
        self._cached_epoch = None
        if hasattr(self.base_sampler, "set_epoch"):
            self.base_sampler.set_epoch(self._epoch)

    def _build_epoch_batches(self, epoch: int) -> list[list[int]]:
        if hasattr(self.base_sampler, "set_epoch"):
            self.base_sampler.set_epoch(int(epoch))

        buckets: OrderedDict[tuple[str, int], deque[int]] = OrderedDict()
        first_seen: dict[tuple[str, int], int] = {}
        seen_counter = 0

        for raw_idx in self.base_sampler:
            idx = int(raw_idx)
            rk = self.round_keys[idx]
            if rk not in buckets:
                buckets[rk] = deque()
                first_seen[rk] = seen_counter
                seen_counter += 1
            buckets[rk].append(idx)

        eff_min = self.batch_size if self.drop_last else self.min_batch_size
        batches: list[list[int]] = []

        if self.require_distinct_rounds:
            while len(buckets) >= eff_min:
                k = min(self.batch_size, len(buckets))
                chosen_keys = sorted(
                    buckets.keys(),
                    key=lambda rk: (-len(buckets[rk]), first_seen[rk]),
                )[:k]
                batch: list[int] = []
                for rk in chosen_keys:
                    batch.append(buckets[rk].popleft())
                    if not buckets[rk]:
                        del buckets[rk]
                batches.append(batch)

            if not batches:
                # Deterministic fallback across distinct dataset rounds if replacement sampling
                # collapsed all draws onto a single round despite >= eff_min distinct rounds.
                round_list = list(self._round_to_indices.keys())
                k = min(self.batch_size, len(round_list))
                if k >= eff_min:
                    offset = int(epoch) % len(round_list)
                    rotated = round_list[offset:] + round_list[:offset]
                    batches.append([self._round_to_indices[rk][0] for rk in rotated[:k]])
        else:
            total_remaining = sum(len(q) for q in buckets.values())
            while total_remaining >= eff_min and buckets:
                target_size = min(self.batch_size, total_remaining)
                batch = []
                if len(buckets) >= target_size:
                    chosen_keys = sorted(
                        buckets.keys(),
                        key=lambda rk: (-len(buckets[rk]), first_seen[rk]),
                    )[:target_size]
                    for rk in chosen_keys:
                        batch.append(buckets[rk].popleft())
                        total_remaining -= 1
                        if not buckets[rk]:
                            del buckets[rk]
                else:
                    while len(batch) < target_size and buckets:
                        ordered_keys = sorted(
                            buckets.keys(),
                            key=lambda rk: (-len(buckets[rk]), first_seen[rk]),
                        )
                        for rk in ordered_keys:
                            if len(batch) >= target_size:
                                break
                            batch.append(buckets[rk].popleft())
                            total_remaining -= 1
                            if not buckets[rk]:
                                del buckets[rk]
                if len(batch) < eff_min:
                    break
                batches.append(batch)

        return batches

    def _get_epoch_batches(self) -> list[list[int]]:
        if self._cached_epoch != self._epoch:
            self._cached_batches = self._build_epoch_batches(self._epoch)
            self._cached_epoch = self._epoch
        return self._cached_batches

    def __len__(self) -> int:
        return len(self._get_epoch_batches())

    def __iter__(self) -> Iterator[list[int]]:
        return iter(self._get_epoch_batches())


class _ResumeSkipBatchSampler(Sampler[list[int]]):
    """Skip the first `skip_batches` batches of an epoch batch sampler on resume."""

    def __init__(self, batch_sampler: Sampler[list[int]], skip_batches: int) -> None:
        self.batch_sampler = batch_sampler
        self.skip_batches = max(0, int(skip_batches))

    def __len__(self) -> int:
        return max(0, len(self.batch_sampler) - self.skip_batches)

    def __iter__(self) -> Iterator[list[int]]:
        it = iter(self.batch_sampler)
        for _ in range(self.skip_batches):
            try:
                next(it)
            except StopIteration:
                return
        yield from it


def build_train_dataloader(
    data_dir: str | Path,
    *,
    num_views: int,
    expand_views: bool = False,
    unmatched_round: bool = False,
    view_selection: str | None = None,
    covisible_oversample_ratio: float = 0.5,
    batch_size: int = 4,
    num_workers: int = 0,
    pin_memory: bool = False,
    plucker_origin_scale: float = 1000.0,
    allow_unsafe_pickle: bool = False,
    mmap: bool = False,
    shard_cache_size: int = 4,
    seed: int = 0,
) -> tuple[LatentShardDataset, DataLoader, Sampler[list[int]]]:
    """Build training dataset, round-mixing batch sampler, and `DataLoader`."""
    dataset = LatentShardDataset(
        data_dir,
        num_views=num_views,
        expand_views=expand_views,
        unmatched_round=False,
        view_selection=view_selection,
        recompute_plucker=True,
        recompute_plucker_on_slice=True,
        plucker_origin_scale=plucker_origin_scale,
        buttons_as_float=True,
        allow_unsafe_pickle=allow_unsafe_pickle,
        mmap=mmap,
        cache_shards=shard_cache_size,
        seed=seed,
    )
    if len(dataset) == 0:
        raise ValueError(f"Training dataset at {data_dir!r} is empty.")

    distinct_rounds = set(_extract_round_keys(dataset.manifest))
    multi_view_mixing = (
        num_views > 1 and not expand_views and len(distinct_rounds) >= 2 and batch_size >= 2
    )
    use_covisible = (
        (covisible_oversample_ratio > 0.0 and not expand_views)
        or unmatched_round
        or multi_view_mixing
    )
    if use_covisible:
        base_sampler: Sampler[int] = CoVisibleWeightedSampler(
            dataset.manifest["is_covisible"].to_numpy(),
            target_covisible_ratio=max(0.0, float(covisible_oversample_ratio)),
            replacement=(covisible_oversample_ratio > 0.0),
            seed=seed,
        )
    else:
        base_sampler = ShardGroupedSampler(
            dataset.manifest,
            shuffle=True,
            seed=seed,
            ring_shards=max(1, int(shard_cache_size)),
        )

    if unmatched_round or multi_view_mixing:
        batch_sampler: Sampler[list[int]] = RoundMixingBatchSampler(
            base_sampler,
            dataset.manifest,
            batch_size=batch_size,
            drop_last=False,
            min_batch_size=2,
            require_distinct_rounds=True,
        )
    else:
        batch_sampler = _SimpleBatchSampler(base_sampler, batch_size=batch_size, drop_last=False)

    collate = partial(
        world_collate_fn,
        unmatched_round=unmatched_round,
        plucker_origin_scale=plucker_origin_scale,
    )
    eff_num_workers = max(0, int(num_workers))
    loader = DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        num_workers=eff_num_workers,
        pin_memory=pin_memory,
        collate_fn=collate,
        worker_init_fn=_worker_init_ignore_signals if eff_num_workers > 0 else None,
        generator=torch.Generator(device="cpu").manual_seed(int(seed)),
    )
    return dataset, loader, batch_sampler


class _SimpleBatchSampler(Sampler[list[int]]):
    """Simple deterministic batch sampler for `V=1` or single-round tiny datasets."""

    def __init__(
        self,
        base_sampler: Sampler[int],
        batch_size: int,
        *,
        drop_last: bool = False,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        self.base_sampler = base_sampler
        self.batch_size = int(batch_size)
        self.drop_last = bool(drop_last)

    def set_epoch(self, epoch: int) -> None:
        if hasattr(self.base_sampler, "set_epoch"):
            self.base_sampler.set_epoch(int(epoch))

    def __len__(self) -> int:
        n = len(self.base_sampler)
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[list[int]]:
        batch: list[int] = []
        for idx in self.base_sampler:
            batch.append(int(idx))
            if len(batch) == self.batch_size:
                yield batch
                batch = []
        if batch and not self.drop_last:
            yield batch


def build_val_dataloader(
    val_data_dir: str | Path,
    *,
    num_views: int,
    expand_views: bool = False,
    view_selection: str | None = None,
    batch_size: int = 4,
    num_workers: int = 0,
    pin_memory: bool = False,
    plucker_origin_scale: float = 1000.0,
    allow_unsafe_pickle: bool = False,
    mmap: bool = False,
    shard_cache_size: int = 4,
    seed: int = 0,
) -> tuple[LatentShardDataset, DataLoader]:
    """Build deterministic synchronized validation `DataLoader` (`unmatched_round=False`)."""
    dataset = LatentShardDataset(
        val_data_dir,
        num_views=num_views,
        expand_views=expand_views,
        unmatched_round=False,
        view_selection=view_selection,
        recompute_plucker=True,
        recompute_plucker_on_slice=True,
        plucker_origin_scale=plucker_origin_scale,
        buttons_as_float=True,
        allow_unsafe_pickle=allow_unsafe_pickle,
        mmap=mmap,
        cache_shards=shard_cache_size,
        seed=seed,
    )
    if len(dataset) == 0:
        raise ValueError(f"Validation dataset at {val_data_dir!r} is empty.")

    collate = partial(
        world_collate_fn,
        unmatched_round=False,
        plucker_origin_scale=plucker_origin_scale,
    )
    eff_num_workers = max(0, int(num_workers))
    loader = DataLoader(
        dataset,
        batch_size=max(1, int(batch_size)),
        shuffle=False,
        drop_last=False,
        num_workers=eff_num_workers,
        pin_memory=pin_memory,
        collate_fn=collate,
        worker_init_fn=_worker_init_ignore_signals if eff_num_workers > 0 else None,
        generator=torch.Generator(device="cpu").manual_seed(int(seed)),
    )
    return dataset, loader


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    total_steps: int,
    warmup_steps: int | None = None,
    min_lr_ratio: float = 0.1,
) -> LambdaLR:
    """Create linear-warmup + cosine-decay `LambdaLR` schedule."""
    total = max(1, int(total_steps))
    if warmup_steps is None:
        eff_warmup = min(500, max(1, total // 20)) if total >= 10 else 0
    else:
        eff_warmup = min(max(0, int(warmup_steps)), max(0, total - 1))
    min_ratio = float(max(0.0, min(1.0, min_lr_ratio)))

    def lr_lambda(step: int) -> float:
        if eff_warmup > 0 and step < eff_warmup:
            return float(step + 1) / float(eff_warmup)
        denom = max(1, total - eff_warmup)
        progress = min(1.0, max(0.0, float(step - eff_warmup) / float(denom)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


def _move_batch_to_device(
    batch: dict[str, Any], device: torch.device, *, non_blocking: bool
) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            moved[k] = v.to(device=device, non_blocking=non_blocking)
        else:
            moved[k] = v
    return moved


def _compute_grad_norm(parameters: Sequence[torch.nn.Parameter]) -> float:
    sq_sum = 0.0
    for p in parameters:
        if p.grad is not None:
            param_norm = float(p.grad.detach().float().norm(2).item())
            sq_sum += param_norm * param_norm
    return math.sqrt(sq_sum)


@torch.no_grad()
def evaluate_validation(
    model: FactDiTWorldModel,
    val_loader: DataLoader,
    device: torch.device,
    *,
    amp_dtype: torch.dtype | None = None,
    max_batches: int | None = None,
    eval_seed: int = 0,
) -> dict[str, float]:
    """Evaluate `FactDiTWorldModel` deterministically on synchronized validation batches."""
    was_training = model.training
    model.eval()
    totals = {
        "val_loss": 0.0,
        "val_diffusion_loss": 0.0,
        "val_telemetry_loss": 0.0,
        "val_depth_loss": 0.0,
        "val_mask_loss": 0.0,
    }
    count = 0
    xy_err_sum = 0.0
    xy_count = 0
    gt_xy_chunks: list[np.ndarray] = []
    non_blocking = device.type == "cuda"
    use_amp = amp_dtype is not None and device.type == "cuda"
    fork_devices = [device] if device.type == "cuda" else []

    val_iter: Iterator[Any] | None = None
    try:
        with torch.random.fork_rng(devices=fork_devices, enabled=True):
            torch.manual_seed(int(eval_seed))
            if device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(eval_seed))
            val_iter = iter(val_loader)
            for batch_idx, raw_batch in enumerate(val_iter):
                if max_batches is not None and batch_idx >= max_batches:
                    break
                batch = _move_batch_to_device(raw_batch, device, non_blocking=non_blocking)
                ctx = (
                    torch.amp.autocast("cuda", dtype=amp_dtype)
                    if use_amp
                    else contextlib.nullcontext()
                )
                eval_tel: dict[str, torch.Tensor] = {}
                with ctx:
                    total_loss, loss_dict = model.compute_loss(
                        batch, eval_telemetry_out=eval_tel
                    )
                if not torch.isfinite(total_loss):
                    raise FloatingPointError(f"Non-finite validation loss at batch {batch_idx}.")
                totals["val_loss"] += float(loss_dict["total_loss"].item())
                totals["val_diffusion_loss"] += float(loss_dict["diffusion_loss"].item())
                totals["val_telemetry_loss"] += float(loss_dict["telemetry_loss"].item())
                totals["val_depth_loss"] += float(loss_dict["depth_loss"].item())
                totals["val_mask_loss"] += float(loss_dict["mask_loss"].item())
                if "pos_mask" in eval_tel:
                    pm = eval_tel["pos_mask"]
                    pred_w = eval_tel["pred_pos_world"]
                    gt_w = eval_tel["gt_pos_world"]
                    n_valid = int(pm.sum().item())
                    if n_valid > 0:
                        pred_xy = pred_w[..., :2][pm]
                        if not bool(torch.isfinite(pred_xy).all().item()):
                            raise FloatingPointError(
                                f"Non-finite decoded player XY predictions at val batch {batch_idx}."
                            )
                        gt_xy = gt_w[..., :2][pm]
                        xy_err_sum += float(
                            torch.linalg.vector_norm(pred_xy - gt_xy, dim=-1).sum().item()
                        )
                        xy_count += n_valid
                        gt_xy_chunks.append(gt_xy.detach().cpu().numpy().astype(np.float64))
                count += 1
    finally:
        _shutdown_dataloader_iter(val_iter)
        val_iter = None
        model.train(was_training)

    if count == 0:
        raise ValueError("Validation loader yielded zero batches.")
    out = {k: v / float(count) for k, v in totals.items()}
    if xy_count > 0:
        all_gt_xy = np.concatenate(gt_xy_chunks, axis=0)
        mean_xy = all_gt_xy.mean(axis=0, keepdims=True)
        baseline_xy = float(np.linalg.norm(all_gt_xy - mean_xy, axis=-1).mean())
        out["val_player_xy_err"] = xy_err_sum / float(xy_count)
        out["val_player_xy_baseline"] = baseline_xy
    return out


def _append_metrics_jsonl(
    run_dir: Path, global_step: int, epoch: int, metrics: dict[str, float]
) -> None:
    record = {"step": int(global_step), "global_step": int(global_step), "epoch": int(epoch), **metrics}
    metrics_path = run_dir / "metrics.jsonl"
    with open(metrics_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
        fh.flush()


def _drop_trailing_streamed_metric_step(run_dir: Path, step: int) -> None:
    """Remove an un-checkpointed trailing `metrics.jsonl` line for `step` before `ckpt_mgr.save`."""
    metrics_path = run_dir / "metrics.jsonl"
    if not metrics_path.exists():
        return
    lines = metrics_path.read_text(encoding="utf-8").splitlines(keepends=True)
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        return
    try:
        rec = json.loads(lines[-1])
    except json.JSONDecodeError:
        return
    if int(rec.get("step", -1)) == int(step):
        lines.pop()
        tmp = metrics_path.with_suffix(f".jsonl.tmp.{os.getpid()}")
        tmp.write_text("".join(lines), encoding="utf-8")
        os.replace(tmp, metrics_path)


def _seed_all(seed: int, device: torch.device) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train(
    cfg: dict[str, Any],
    *,
    data_dir: str | Path,
    run_dir: str | Path,
    val_data_dir: str | Path | None = None,
    mirror_dir: str | Path | None = None,
    stage: str | None = None,
    resume: str | Path | None = None,
    device: str = "cpu",
    allow_mps: bool = False,
    precision: str | None = None,
    num_views: int | None = None,
    expand_views: bool | None = None,
    unmatched_round: bool | None = None,
    view_selection: str | None = None,
    covisible_oversample_ratio: float | None = None,
    recon_aux_enabled: bool | None = None,
    batch_size: int | None = None,
    num_workers: int | None = None,
    epochs: int | None = None,
    max_steps: int | None = None,
    lr: float | None = None,
    weight_decay: float | None = None,
    grad_clip: float | None = None,
    warmup_steps: int | None = None,
    min_lr_ratio: float | None = None,
    save_every_seconds: float | None = None,
    save_every_steps: int | None = None,
    val_every_steps: int | None = None,
    val_max_batches: int | None = None,
    keep_last_checkpoints: int | None = None,
    log_every_steps: int = 10,
    seed: int | None = None,
    allow_unsafe_pickle: bool = False,
    mmap: bool = False,
    shard_cache_size: int | None = None,
    model_overrides: dict[str, Any] | None = None,
    compile_model: bool = False,
) -> dict[str, Any]:
    """Train `FactDiTWorldModel` with `CheckpointManager`, `PreemptionHandler`, and AMP."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = world_size > 1
    is_main = rank == 0

    runtime = resolve_stage_config(
        cfg,
        stage=stage,
        num_views=num_views,
        expand_views=expand_views,
        unmatched_round=unmatched_round,
        view_selection=view_selection,
        covisible_oversample_ratio=covisible_oversample_ratio,
        recon_aux_enabled=recon_aux_enabled,
        batch_size=batch_size,
        num_workers=num_workers,
        epochs=epochs,
        max_steps=max_steps,
        lr=lr,
        weight_decay=weight_decay,
        grad_clip=grad_clip,
        warmup_steps=warmup_steps,
        min_lr_ratio=min_lr_ratio,
        precision=precision,
        save_every_seconds=save_every_seconds,
        save_every_steps=save_every_steps,
        val_every_steps=val_every_steps,
        val_max_batches=val_max_batches,
        keep_last_checkpoints=keep_last_checkpoints,
        shard_cache_size=shard_cache_size,
        seed=seed,
    )

    if is_ddp:
        torch.cuda.set_device(local_rank)
        dev = torch.device(f"cuda:{local_rank}")
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl")
    else:
        dev = resolve_device(device, allow_mps=allow_mps)
    eff_precision, amp_dtype, use_scaler = resolve_precision(runtime["precision"], dev)
    _seed_all(runtime["seed"] + rank, dev)

    eff_cfg = json.loads(json.dumps(cfg))
    if model_overrides:
        eff_cfg.setdefault("model", {})
        eff_cfg["model"].update(model_overrides)
    model_cfg = FactDiTConfig.from_dict(eff_cfg, stage=runtime["stage"])
    if runtime["recon_aux_enabled"] is not None:
        model_cfg = dataclasses.replace(model_cfg, recon_aux_enabled=bool(runtime["recon_aux_enabled"]))

    run_path = Path(run_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    eff_mirror_dir = resolve_mirror_dir(mirror_dir, cfg)

    pin_memory = dev.type == "cuda"
    train_ds, train_loader, batch_sampler = build_train_dataloader(
        data_dir,
        num_views=runtime["num_views"],
        expand_views=runtime["expand_views"],
        unmatched_round=runtime["unmatched_round"],
        view_selection=runtime["view_selection"],
        covisible_oversample_ratio=runtime["covisible_oversample_ratio"],
        batch_size=runtime["batch_size"],
        num_workers=runtime["num_workers"],
        pin_memory=pin_memory,
        plucker_origin_scale=runtime["plucker_origin_scale"],
        allow_unsafe_pickle=allow_unsafe_pickle,
        mmap=mmap,
        shard_cache_size=runtime["shard_cache_size"],
        seed=runtime["seed"],
    )
    if is_ddp:
        batch_sampler = _DistributedBatchSamplerWrapper(
            batch_sampler, rank=rank, world_size=world_size
        )
        eff_nw = max(0, int(runtime["num_workers"]))
        train_loader = DataLoader(
            train_ds,
            batch_sampler=batch_sampler,
            num_workers=eff_nw,
            pin_memory=pin_memory,
            collate_fn=train_loader.collate_fn,
            worker_init_fn=_worker_init_ignore_signals if eff_nw > 0 else None,
        )

    val_loader: DataLoader | None = None
    if val_data_dir is not None:
        _, val_loader = build_val_dataloader(
            val_data_dir,
            num_views=runtime["num_views"],
            expand_views=runtime["expand_views"],
            view_selection=runtime["view_selection"],
            batch_size=runtime["batch_size"],
            num_workers=runtime["num_workers"],
            pin_memory=pin_memory,
            plucker_origin_scale=runtime["plucker_origin_scale"],
            allow_unsafe_pickle=allow_unsafe_pickle,
            mmap=mmap,
            shard_cache_size=runtime["shard_cache_size"],
            seed=runtime["seed"],
        )

    def _compute_epoch_steps(num_ep: int) -> int:
        epoch_lengths: list[int] = []
        for ep in range(num_ep):
            if hasattr(batch_sampler, "set_epoch"):
                batch_sampler.set_epoch(ep)
            ep_len = int(len(batch_sampler))
            if ep_len < 1:
                raise ValueError(f"Training batch_sampler yielded 0 batches at epoch {ep}.")
            epoch_lengths.append(ep_len)
        if hasattr(batch_sampler, "set_epoch"):
            batch_sampler.set_epoch(0)
        total_ep_steps = sum(epoch_lengths)
        if total_ep_steps <= 0:
            raise ValueError("Training batch_sampler yielded 0 total steps across epochs.")
        return total_ep_steps

    if runtime["explicit_epochs"] is not None:
        num_epochs = runtime["explicit_epochs"]
        epoch_steps = _compute_epoch_steps(num_epochs)
        total_steps = (
            min(runtime["max_steps"], epoch_steps)
            if runtime["max_steps"] is not None
            else epoch_steps
        )
    elif runtime["max_steps"] is not None:
        batches_per_epoch = int(len(batch_sampler))
        if batches_per_epoch < 1:
            raise ValueError("Training batch_sampler yielded 0 batches per epoch.")
        total_steps = runtime["max_steps"]
        num_epochs = max(1, math.ceil(total_steps / batches_per_epoch))
    else:
        num_epochs = max(1, runtime["fallback_epochs"])
        total_steps = _compute_epoch_steps(num_epochs)

    raw_model = FactDiTWorldModel(model_cfg).to(dev)
    model = raw_model
    train_module: torch.nn.Module = _LossForwardWrapper(
        torch.compile(raw_model) if (compile_model and dev.type == "cuda") else raw_model
    )
    if is_ddp:
        train_module = DDP(train_module, device_ids=[local_rank], output_device=local_rank)
    optimizer = AdamW(
        raw_model.parameters(),
        lr=runtime["lr"],
        weight_decay=runtime["weight_decay"],
    )
    scheduler = build_lr_scheduler(
        optimizer,
        total_steps=total_steps,
        warmup_steps=runtime["warmup_steps"],
        min_lr_ratio=runtime["min_lr_ratio"],
    )
    scaler = torch.amp.GradScaler("cuda", enabled=True) if use_scaler else None

    best_metric_name = "val_loss" if val_loader is not None else "train_loss"
    run_meta = {
        "stage": runtime["stage"],
        "device": str(dev),
        "precision": eff_precision,
        "num_views": runtime["num_views"],
        "expand_views": runtime["expand_views"],
        "unmatched_round": runtime["unmatched_round"],
        "seed": runtime["seed"],
        "total_steps": total_steps,
        "model": dataclasses.asdict(model_cfg),
    }

    global_step = 0
    start_epoch = 0
    resume_skip = 0
    resumed_from: str | None = None
    preempted = False
    preempt_signal: int | None = None
    steps_this_run = 0
    last_metrics: dict[str, float] = {}
    last_logged_step = -1
    uncheckpointed_streamed_step: int | None = None
    last_ckpt_saved_step: int | None = None
    has_unsaved_val_metrics = False

    def _save_with_dedup(
        *,
        save_step: int,
        save_epoch: int,
        save_cursor: int,
        metrics_to_save: dict[str, float] | None,
        block_mirror: bool,
    ) -> None:
        nonlocal last_logged_step, uncheckpointed_streamed_step, last_ckpt_saved_step, has_unsaved_val_metrics
        effective_metrics = metrics_to_save
        if (
            effective_metrics
            and last_ckpt_saved_step == save_step
            and uncheckpointed_streamed_step != save_step
            and not has_unsaved_val_metrics
        ):
            effective_metrics = None
        if effective_metrics and uncheckpointed_streamed_step == save_step:
            _drop_trailing_streamed_metric_step(run_path, save_step)
        if not is_main:
            return
        uncheckpointed_streamed_step = None
        ckpt_mgr.save(
            model=raw_model,
            optimizer=optimizer,
            global_step=save_step,
            epoch=save_epoch,
            shard_cursor=save_cursor,
            scheduler=scheduler,
            scaler=scaler,
            metrics=effective_metrics,
            config=run_meta,
            block_mirror=block_mirror,
        )
        last_ckpt_saved_step = save_step
        if effective_metrics:
            last_logged_step = save_step
            has_unsaved_val_metrics = False

    with (
        PreemptionHandler() as preempt,
        CheckpointManager(
            run_path,
            mirror_dir=eff_mirror_dir,
            async_mirror=True,
            keep_last=runtime["keep_last_checkpoints"],
            best_metric_name=best_metric_name,
            best_mode="min",
            save_every_seconds=runtime["save_every_seconds"],
        ) as ckpt_mgr,
    ):
        if resume is not None:
            resume_str = str(resume).strip()
            if resume_str.lower() == "auto":
                r_state: ResumeState = ckpt_mgr.resume(
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    path=None,
                    map_location="cpu",
                    restore_rng=True,
                )
            else:
                explicit_path = Path(resume_str)
                if not explicit_path.exists():
                    raise FileNotFoundError(
                        f"Requested resume checkpoint does not exist: {explicit_path}"
                    )
                r_state = ckpt_mgr.resume(
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    path=explicit_path,
                    map_location="cpu",
                    restore_rng=True,
                )
            if r_state.checkpoint_path is not None:
                resumed_from = str(r_state.checkpoint_path)
                global_step = r_state.global_step
                start_epoch = r_state.epoch
                resume_skip = r_state.shard_cursor
                last_metrics = dict(r_state.metrics or {})
                last_logged_step = global_step
                last_ckpt_saved_step = global_step

        if global_step >= total_steps:
            return {
                "stage": runtime["stage"],
                "global_step": global_step,
                "epoch": start_epoch,
                "steps_this_run": 0,
                "already_complete": True,
                "final_metrics": last_metrics,
                "best_metric": ckpt_mgr.best_metric,
                "preempted": False,
                "signal": None,
                "resumed_from": resumed_from,
                "run_dir": str(run_path.resolve()),
                "mirror_dir": str(eff_mirror_dir.resolve()) if eff_mirror_dir is not None else None,
                "device": str(dev),
                "precision": eff_precision,
            }

        use_amp = amp_dtype is not None and dev.type == "cuda"
        non_blocking = dev.type == "cuda"
        params = list(model.parameters())
        last_epoch_completed = start_epoch
        last_cursor_completed = resume_skip
        eff_num_workers = max(0, int(runtime["num_workers"]))
        stop_by_steps_only = runtime["explicit_epochs"] is None and runtime["max_steps"] is not None

        model.train()
        epoch = start_epoch
        while True:
            if stop_by_steps_only:
                if global_step >= total_steps:
                    break
            elif epoch >= num_epochs or (
                runtime["max_steps"] is not None and global_step >= total_steps
            ):
                break

            train_ds.set_epoch(epoch)
            if hasattr(batch_sampler, "set_epoch"):
                batch_sampler.set_epoch(epoch)
            epoch_num_batches = len(batch_sampler)
            epoch_gen = torch.Generator(device="cpu").manual_seed(int(runtime["seed"]) + epoch)

            start_batch_idx = resume_skip if epoch == start_epoch else 0
            if start_batch_idx > 0:
                epoch_sampler: Sampler[list[int]] = _ResumeSkipBatchSampler(
                    batch_sampler, skip_batches=start_batch_idx
                )
                epoch_loader = DataLoader(
                    train_ds,
                    batch_sampler=epoch_sampler,
                    num_workers=eff_num_workers,
                    pin_memory=pin_memory,
                    collate_fn=train_loader.collate_fn,
                    worker_init_fn=_worker_init_ignore_signals if eff_num_workers > 0 else None,
                    generator=epoch_gen,
                )
            else:
                train_loader.generator = epoch_gen
                epoch_loader = train_loader

            resume_skip = 0
            batch_offset = 0
            epoch_iter: Iterator[Any] | None = None

            try:
                epoch_iter = iter(epoch_loader)
                while True:
                    try:
                        raw_batch = next(epoch_iter)
                    except StopIteration:
                        break
                    except RuntimeError:
                        if preempt.should_stop:
                            preempted = True
                            preempt_signal = preempt.signal_received
                            batch_idx = start_batch_idx + batch_offset
                            _save_with_dedup(
                                save_step=global_step,
                                save_epoch=epoch,
                                save_cursor=batch_idx,
                                metrics_to_save=last_metrics or None,
                                block_mirror=True,
                            )
                            break
                        raise

                    batch_idx = start_batch_idx + batch_offset
                    if preempt.should_stop:
                        preempted = True
                        preempt_signal = preempt.signal_received
                        _save_with_dedup(
                            save_step=global_step,
                            save_epoch=epoch,
                            save_cursor=batch_idx,
                            metrics_to_save=last_metrics or None,
                            block_mirror=True,
                        )
                        break

                    batch = _move_batch_to_device(raw_batch, dev, non_blocking=non_blocking)
                    optimizer.zero_grad(set_to_none=True)

                    ctx = (
                        torch.amp.autocast("cuda", dtype=amp_dtype)
                        if use_amp
                        else contextlib.nullcontext()
                    )
                    with ctx:
                        total_loss, loss_dict = train_module(batch)

                    if not torch.isfinite(total_loss):
                        raise FloatingPointError(
                            f"Non-finite training loss at global_step={global_step}: {total_loss.item()}"
                        )

                    if scaler is not None:
                        scaler.scale(total_loss).backward()
                        scaler.unscale_(optimizer)
                        if runtime["grad_clip"] > 0.0:
                            grad_norm = float(
                                torch.nn.utils.clip_grad_norm_(params, runtime["grad_clip"]).item()
                            )
                        else:
                            grad_norm = _compute_grad_norm(params)
                        prev_scale = scaler.get_scale()
                        scaler.step(optimizer)
                        scaler.update()
                        if scaler.get_scale() >= prev_scale:
                            scheduler.step()
                    else:
                        total_loss.backward()
                        if runtime["grad_clip"] > 0.0:
                            grad_norm = float(
                                torch.nn.utils.clip_grad_norm_(params, runtime["grad_clip"]).item()
                            )
                        else:
                            grad_norm = _compute_grad_norm(params)
                        optimizer.step()
                        scheduler.step()

                    global_step += 1
                    steps_this_run += 1
                    batch_offset += 1

                    mem = device_memory_mb(dev)
                    step_metrics: dict[str, float] = {
                        "train_loss": float(loss_dict["total_loss"].item()),
                        "diffusion_loss": float(loss_dict["diffusion_loss"].item()),
                        "telemetry_loss": float(loss_dict["telemetry_loss"].item()),
                        "depth_loss": float(loss_dict["depth_loss"].item()),
                        "mask_loss": float(loss_dict["mask_loss"].item()),
                        "grad_norm": grad_norm,
                        "lr": float(optimizer.param_groups[0]["lr"]),
                        "mem_allocated_mb": float(mem["allocated_mb"]),
                    }
                    last_metrics = step_metrics

                    if (batch_idx + 1) >= epoch_num_batches:
                        next_epoch = epoch + 1
                        next_cursor = 0
                    else:
                        next_epoch = epoch
                        next_cursor = batch_idx + 1
                    last_epoch_completed = next_epoch
                    last_cursor_completed = next_cursor

                    if preempt.should_stop:
                        preempted = True
                        preempt_signal = preempt.signal_received
                        _save_with_dedup(
                            save_step=global_step,
                            save_epoch=next_epoch,
                            save_cursor=next_cursor,
                            metrics_to_save=step_metrics,
                            block_mirror=True,
                        )
                        break

                    val_every = runtime["val_every_steps"]
                    save_every = runtime["save_every_steps"]
                    ran_val = bool(
                        val_loader is not None and val_every and global_step % val_every == 0
                    )
                    should_save = (
                        ran_val
                        or ckpt_mgr.should_time_save()
                        or bool(save_every and global_step % save_every == 0)
                    )

                    if ran_val and val_loader is not None and is_main:
                        val_metrics = evaluate_validation(
                            raw_model,
                            val_loader,
                            dev,
                            amp_dtype=amp_dtype,
                            max_batches=runtime["val_max_batches"],
                        )
                        step_metrics = {**step_metrics, **val_metrics}
                        last_metrics = step_metrics
                        has_unsaved_val_metrics = True
                    if ran_val and is_ddp:
                        dist.barrier()

                    if should_save and global_step < total_steps:
                        _save_with_dedup(
                            save_step=global_step,
                            save_epoch=next_epoch,
                            save_cursor=next_cursor,
                            metrics_to_save=step_metrics,
                            block_mirror=False,
                        )
                    elif (
                        is_main
                        and global_step < total_steps
                        and log_every_steps > 0
                        and (global_step % log_every_steps == 0)
                        and last_logged_step != global_step
                    ):
                        _append_metrics_jsonl(run_path, global_step, epoch, step_metrics)
                        last_logged_step = global_step
                        uncheckpointed_streamed_step = global_step

                    if runtime["max_steps"] is not None and global_step >= total_steps:
                        break
            except RuntimeError:
                if preempt.should_stop:
                    preempted = True
                    preempt_signal = preempt.signal_received
                    batch_idx = start_batch_idx + batch_offset
                    _save_with_dedup(
                        save_step=global_step,
                        save_epoch=epoch,
                        save_cursor=batch_idx,
                        metrics_to_save=last_metrics or None,
                        block_mirror=True,
                    )
                else:
                    raise
            finally:
                _shutdown_dataloader_iter(epoch_iter)
                epoch_iter = None

            if preempted or (runtime["max_steps"] is not None and global_step >= total_steps):
                break
            epoch += 1

        if not preempted and steps_this_run > 0:
            if val_loader is not None and "val_loss" not in last_metrics and is_main:
                val_metrics = evaluate_validation(
                    raw_model,
                    val_loader,
                    dev,
                    amp_dtype=amp_dtype,
                    max_batches=runtime["val_max_batches"],
                )
                last_metrics = {**last_metrics, **val_metrics}
                has_unsaved_val_metrics = True
            if is_ddp:
                dist.barrier()
            _save_with_dedup(
                save_step=global_step,
                save_epoch=last_epoch_completed,
                save_cursor=last_cursor_completed,
                metrics_to_save=last_metrics,
                block_mirror=True,
            )

        best_metric = ckpt_mgr.best_metric

    if is_ddp and dist.is_initialized():
        dist.destroy_process_group()
    clear_device_cache(dev)
    return {
        "stage": runtime["stage"],
        "global_step": global_step,
        "epoch": last_epoch_completed,
        "steps_this_run": steps_this_run,
        "already_complete": False,
        "final_metrics": last_metrics,
        "best_metric": best_metric,
        "preempted": preempted,
        "signal": preempt_signal,
        "resumed_from": resumed_from,
        "run_dir": str(run_path.resolve()),
        "mirror_dir": str(eff_mirror_dir.resolve()) if eff_mirror_dir is not None else None,
        "device": str(dev),
        "precision": eff_precision,
    }
