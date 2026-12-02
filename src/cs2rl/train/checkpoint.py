"""Atomic checkpointing, asynchronous Colab Drive mirroring, and SIGTERM preemption resume."""

from __future__ import annotations

import json
import os
import random
import shutil
import signal
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    if hasattr(torch, "mps") and torch.backends.mps.is_available():
        try:
            state["torch_mps"] = torch.mps.get_rng_state()
        except Exception:
            pass
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"].cpu().to(torch.uint8))
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu().to(torch.uint8) for s in state["torch_cuda"]])
    if "torch_mps" in state and hasattr(torch, "mps") and torch.backends.mps.is_available():
        try:
            torch.mps.set_rng_state(state["torch_mps"].cpu().to(torch.uint8))
        except Exception:
            pass


def _atomic_torch_save(payload: dict[str, Any], target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + f".tmp.{os.getpid()}")
    torch.save(payload, tmp)
    os.replace(tmp, target)


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + f".tmp.{os.getpid()}")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


@dataclass
class ResumeState:
    global_step: int = 0
    epoch: int = 0
    shard_cursor: int = 0
    best_metric: float | None = None
    metrics: dict[str, float] | None = None
    checkpoint_path: Path | None = None


class PreemptionHandler:
    """Catch SIGTERM/SIGINT on Colab or cloud VMs so the training loop saves before exiting."""

    def __init__(self) -> None:
        self.should_stop: bool = False
        self.signal_received: int | None = None
        self._prev_handlers: dict[int, Any] = {}

    def _handle(self, signum: int, _frame: Any) -> None:
        self.should_stop = True
        self.signal_received = signum

    def __enter__(self) -> PreemptionHandler:
        for sig in (signal.SIGTERM, signal.SIGINT):
            self._prev_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, self._handle)
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        for sig, prev in self._prev_handlers.items():
            signal.signal(sig, prev)


class CheckpointManager:
    """Manages atomic rolling checkpoints, best tracking, and async Google Drive mirroring."""

    def __init__(
        self,
        run_dir: str | Path,
        *,
        mirror_dir: str | Path | None = None,
        async_mirror: bool = True,
        keep_last: int = 3,
        best_metric_name: str | None = None,
        best_mode: str = "min",
        save_every_seconds: float = 900.0,
    ):
        if best_mode not in ("min", "max"):
            raise ValueError(f"best_mode must be 'min' or 'max', got {best_mode!r}")
        self.run_dir = Path(run_dir).resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.mirror_dir = Path(mirror_dir).resolve() if mirror_dir is not None else None
        if self.mirror_dir is not None:
            self.mirror_dir.mkdir(parents=True, exist_ok=True)
        self.async_mirror = bool(async_mirror)
        self.keep_last = max(1, int(keep_last))
        self.best_metric_name = best_metric_name
        self.best_mode = best_mode
        self.save_every_seconds = float(save_every_seconds)
        self.best_metric: float | None = None
        self._last_save_time = time.monotonic()

        self._executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="ckpt-mirror")
            if (self.mirror_dir is not None and self.async_mirror)
            else None
        )
        self._pending_mirror: Future[None] | None = None

    def wait_for_mirror(self) -> None:
        """Block until any in-flight background mirror copy completes."""
        if self._pending_mirror is not None:
            self._pending_mirror.result()
            self._pending_mirror = None

    def close(self) -> None:
        self.wait_for_mirror()
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None

    def __enter__(self) -> CheckpointManager:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

    def should_time_save(self) -> bool:
        return (time.monotonic() - self._last_save_time) >= self.save_every_seconds

    def _is_better(self, value: float) -> bool:
        if self.best_metric is None:
            return True
        return value < self.best_metric if self.best_mode == "min" else value > self.best_metric

    @staticmethod
    def _mirror_job(copies: list[tuple[Path, Path]], metrics_line: str | None, mirror_dir: Path) -> None:
        for src, dst in copies:
            if src.exists():
                _atomic_copy(src, dst)
        if metrics_line is not None:
            with open(mirror_dir / "metrics.jsonl", "a") as fh:
                fh.write(metrics_line)

    def save(
        self,
        *,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        global_step: int,
        epoch: int = 0,
        shard_cursor: int = 0,
        scheduler: Any | None = None,
        scaler: Any | None = None,
        metrics: dict[str, float] | None = None,
        config: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
        block_mirror: bool = False,
    ) -> Path:
        # Ensure previous async copy finishes before overwriting `latest.pt` / `best.pt`.
        self.wait_for_mirror()

        metrics = dict(metrics or {})
        is_best = False
        if self.best_metric_name and self.best_metric_name in metrics:
            val = float(metrics[self.best_metric_name])
            if self._is_better(val):
                self.best_metric = val
                is_best = True

        payload = {
            "global_step": int(global_step),
            "epoch": int(epoch),
            "shard_cursor": int(shard_cursor),
            "best_metric": self.best_metric,
            "metrics": metrics,
            "config": config or {},
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "scaler": scaler.state_dict() if scaler is not None else None,
            "rng_state": capture_rng_state(),
        }
        if extra:
            for k, v in extra.items():
                if k not in payload:
                    payload[k] = v

        step_path = self.run_dir / f"step_{global_step:08d}.pt"
        latest_path = self.run_dir / "latest.pt"
        _atomic_torch_save(payload, step_path)
        _atomic_copy(step_path, latest_path)

        mirror_copies: list[tuple[Path, Path]] = []
        if is_best:
            best_path = self.run_dir / "best.pt"
            _atomic_copy(step_path, best_path)
            if self.mirror_dir is not None:
                mirror_copies.append((best_path, self.mirror_dir / "best.pt"))

        if self.mirror_dir is not None:
            mirror_copies.append((latest_path, self.mirror_dir / "latest.pt"))

        log_line: str | None = None
        if metrics:
            log_line = json.dumps({"step": global_step, "epoch": epoch, **metrics}) + "\n"
            with open(self.run_dir / "metrics.jsonl", "a") as fh:
                fh.write(log_line)

        if self.mirror_dir is not None:
            if self._executor is not None and not block_mirror:
                self._pending_mirror = self._executor.submit(
                    self._mirror_job, mirror_copies, log_line, self.mirror_dir
                )
            else:
                self._mirror_job(mirror_copies, log_line, self.mirror_dir)

        self._prune_old_steps()
        self._last_save_time = time.monotonic()
        return step_path

    def _prune_old_steps(self) -> None:
        step_files = sorted(self.run_dir.glob("step_*.pt"))
        for old in step_files[: max(0, len(step_files) - self.keep_last)]:
            old.unlink(missing_ok=True)

    def find_latest(self) -> Path | None:
        self.wait_for_mirror()
        for base in (self.run_dir, self.mirror_dir):
            if base is None:
                continue
            latest = base / "latest.pt"
            if latest.exists():
                return latest
            steps = sorted(base.glob("step_*.pt"))
            if steps:
                return steps[-1]
        return None

    def resume(
        self,
        *,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Any | None = None,
        scaler: Any | None = None,
        path: str | Path | None = None,
        map_location: str | torch.device = "cpu",
        restore_rng: bool = True,
    ) -> ResumeState:
        ckpt_path = Path(path) if path is not None else self.find_latest()
        if ckpt_path is None or not ckpt_path.exists():
            return ResumeState()

        payload = torch.load(ckpt_path, map_location=map_location, weights_only=False)
        model.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        if scheduler is not None and payload.get("scheduler") is not None:
            scheduler.load_state_dict(payload["scheduler"])
        if scaler is not None and payload.get("scaler") is not None:
            scaler.load_state_dict(payload["scaler"])
        if restore_rng and payload.get("rng_state") is not None:
            restore_rng_state(payload["rng_state"])

        self.best_metric = payload.get("best_metric")
        return ResumeState(
            global_step=int(payload.get("global_step", 0)),
            epoch=int(payload.get("epoch", 0)),
            shard_cursor=int(payload.get("shard_cursor", 0)),
            best_metric=self.best_metric,
            metrics=payload.get("metrics"),
            checkpoint_path=ckpt_path,
        )
