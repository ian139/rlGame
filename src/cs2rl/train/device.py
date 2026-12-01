"""Device selection, Apple Silicon MPS watermark guardrails, and Metal/CUDA memory tracking."""

from __future__ import annotations

import gc
import os

import torch


def configure_mps_watermarks(high: float = 0.25, low: float = 0.15) -> tuple[str, str]:
    """Ensure both MPS watermark env vars are set consistently before initializing Metal.

    PyTorch 2.15.0 raises `RuntimeError: invalid low watermark ratio` if
    `PYTORCH_MPS_HIGH_WATERMARK_RATIO` is set below the default low watermark without also
    setting `PYTORCH_MPS_LOW_WATERMARK_RATIO <= high`.
    Call this before the first MPS tensor allocation, or pass both env vars in the shell.
    """
    if not (0.0 < low <= high <= 1.0):
        raise ValueError(f"Expected 0 < low <= high <= 1, got low={low}, high={high}")
    os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", f"{high:.2f}")
    os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", f"{low:.2f}")
    env_high = float(os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"])
    env_low = float(os.environ["PYTORCH_MPS_LOW_WATERMARK_RATIO"])
    if env_low > env_high:
        os.environ["PYTORCH_MPS_LOW_WATERMARK_RATIO"] = f"{min(low, env_high * 0.6):.2f}"
    return os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"], os.environ["PYTORCH_MPS_LOW_WATERMARK_RATIO"]


def pick_device(prefer: str | None = None) -> torch.device:
    if prefer is not None:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        configure_mps_watermarks()
        return torch.device("mps")
    return torch.device("cpu")


def device_memory_mb(device: torch.device | str) -> dict[str, float]:
    """Return accurate allocated and driver-wired GPU memory in MiB.

    On Apple Silicon MPS, `ps` RSS does not capture wired Metal allocations;
    `torch.mps.driver_allocated_memory()` is the ground-truth budget metric.
    """
    dev = torch.device(device)
    if dev.type == "mps" and torch.backends.mps.is_available():
        alloc = float(torch.mps.current_allocated_memory()) / (1024**2)
        driver = float(torch.mps.driver_allocated_memory()) / (1024**2)
        return {"allocated_mb": alloc, "driver_mb": driver}
    if dev.type == "cuda" and torch.cuda.is_available():
        alloc = float(torch.cuda.memory_allocated(dev)) / (1024**2)
        driver = float(torch.cuda.memory_reserved(dev)) / (1024**2)
        return {"allocated_mb": alloc, "driver_mb": driver}
    return {"allocated_mb": 0.0, "driver_mb": 0.0}


def clear_device_cache(device: torch.device | str) -> None:
    gc.collect()
    dev = torch.device(device)
    if dev.type == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def sdpa_dropout(device: torch.device | str, p: float) -> float:
    """Return 0.0 on MPS (PyTorch 2.15 MPS SDPA raises NotImplementedError for dropout > 0)."""
    return 0.0 if torch.device(device).type == "mps" else float(p)
