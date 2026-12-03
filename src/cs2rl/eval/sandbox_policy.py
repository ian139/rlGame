"""Stage 2b visual-policy overlay for the sandbox: bot vs human per-step mouse deltas and button probs.

Frames come only from the local cache (`shards/**/*.tar` + `.tar.idx.json`, `metadata/clips.parquet`);
nothing here touches the network. Inference runs on one background worker thread, so `compute()`
always returns immediately with a `ready`, `pending`, `unavailable`, or `error` result.

Scoring encodes each POV frame once (fp16 autocast on MPS/CUDA, batched), then runs the causal temporal
stage over the same windows as `Stage2PolicyActionPredictor` in one batch. The next POV decodes on a
helper thread while the current one is scored.
"""

from __future__ import annotations

import contextlib
import gzip
import hashlib
import json
import logging
import os
import queue
import threading
import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import torch

from cs2rl.data.parquet_trajectory import EvalRoundData
from cs2rl.data.schema import BUTTON_NAMES, DEMO_TICK_RATE
from cs2rl.eval.offline_action import _extract_gt_player_actions_k10, build_round_observations
from cs2rl.eval.policy_eval import (
    _PREV_ACTION_SCALAR_FLOAT_KEYS,
    _PREV_ACTION_SCALAR_INT_KEYS,
    load_round_rgb_from_clips,
)
from cs2rl.models.action_space import ActionSpace
from cs2rl.models.policy import VisualActionPolicy
from cs2rl.train.device import configure_mps_watermarks, pick_device
from cs2rl.train.train_policy import load_policy_checkpoint

if TYPE_CHECKING:
    from cs2rl.eval.sandbox import SandboxRoundContext

logger = logging.getLogger(__name__)

# Verified on match 2b2b1b87de round 3 (corr 0.97/0.97, median ratio 1.0 vs consecutive replay angles).
DELTA_CONVENTION: str = (
    "degrees per step, change from replay frame k to k+1: "
    "yaw = wrap180(yaw[k+1] - yaw[k]), + = turn left (counter-clockwise seen from above); "
    "pitch = pitch[k+1] - pitch[k], + = look down"
)

_RESULT_SCHEMA_VERSION = 1
_TERMINAL = frozenset({"ready", "unavailable", "error"})


class LocalClipIndex:
    """Read-only index of locally cached POV clips; never downloads anything."""

    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir).resolve()
        # sample_key -> (tar_path, tar_index)
        self._members: dict[str, tuple[Path, dict[str, list[int]]]] = {}
        shards_root = self.cache_dir / "shards"
        if shards_root.exists():
            for idx_path in sorted(shards_root.rglob("*.tar.idx.json")):
                if idx_path.name.endswith(".masks.tar.idx.json"):
                    continue
                tar_path = idx_path.with_name(idx_path.name[: -len(".idx.json")])
                if not tar_path.exists():
                    continue
                try:
                    tar_index = json.loads(idx_path.read_text())
                except (OSError, ValueError) as exc:
                    logger.warning("Skipping unreadable shard index %s: %s", idx_path, exc)
                    continue
                for name in tar_index:
                    if name.endswith(".rgb.mp4"):
                        self._members[name[: -len(".rgb.mp4")]] = (tar_path, tar_index)

        self.clips_path = self.cache_dir / "metadata" / "clips.parquet"
        self.has_clips_table = self.clips_path.exists()
        self.clips = pd.DataFrame(
            columns=[
                "match_id",
                "round_idx",
                "player_id",
                "sample_key",
                "fps",
                "frame0_tick",
                "frame_tick_stride",
                "num_frames",
            ]
        )
        if self.has_clips_table and self._members:
            self.clips = pd.read_parquet(
                self.clips_path,
                columns=list(self.clips.columns),
                filters=[("sample_key", "in", sorted(self._members))],
            ).reset_index(drop=True)
        self._rounds: dict[tuple[str, int], pd.DataFrame] = {
            (str(mid), int(ridx)): grp.reset_index(drop=True)
            for (mid, ridx), grp in self.clips.groupby(["match_id", "round_idx"], sort=False)
        }

    @property
    def num_clips(self) -> int:
        return len(self.clips)

    def round_clips(self, match_id: str, round_idx: int) -> pd.DataFrame:
        return self._rounds.get((str(match_id), int(round_idx)), self.clips.iloc[0:0])

    def unavailable_reason(self, match_id: str, round_idx: int) -> str | None:
        if not self.has_clips_table:
            return f"No clip metadata cached locally ({self.clips_path} missing)"
        if len(self.round_clips(match_id, round_idx)) == 0:
            return "No POV video cached locally for this round"
        return None

    def locate(
        self, match_id: str, sample_key: str
    ) -> tuple[Path, Mapping[str, Sequence[int]]] | None:
        return self._members.get(sample_key)


@dataclass
class _Job:
    key: tuple[str, int, int]
    round_ctx: SandboxRoundContext | None  # released once the job is terminal
    total: int
    status: str = "queued"  # queued | running | ready | unavailable | error
    done: int = 0
    message: str = "Queued"
    result: dict[str, Any] | None = None
    started: float | None = None


def _round_list(arr: np.ndarray, mask: np.ndarray) -> list[float | None]:
    vals = np.round(np.asarray(arr, dtype=np.float64), 2).tolist()
    return [v if (m and np.isfinite(v)) else None for v, m in zip(vals, mask.tolist(), strict=True)]


class Stage2PolicyOverlayProvider:
    """Scores every locally cached POV of a round with the Stage 2b `VisualActionPolicy`.

    Results are cached in memory and as gzip JSON under `result_dir`, keyed by match, round,
    tick stride, and checkpoint identity. The policy is touched only by the worker thread.
    """

    provider_id: str = "stage2_policy"
    label: str = "Stage 2b policy"
    kind: str = "policy"
    enabled_by_default: bool = True

    def __init__(
        self,
        policy: VisualActionPolicy,
        frames: LocalClipIndex,
        *,
        device: torch.device | str = "cpu",
        checkpoint_meta: dict[str, Any] | None = None,
        checkpoint_identity: str = "in-memory",
        result_dir: str | Path | None = None,
        chunk_size: int = 16,
        context_len: int = 32,
        job_timeout_sec: float = 600.0,
        max_memory_results: int = 8,
        frame_batch: int = 64,
    ) -> None:
        self.device = torch.device(device)
        self._policy = policy.to(device=self.device, dtype=torch.float32).eval()
        self.frames = frames
        self.frame_batch = max(1, int(frame_batch))
        self.precision = "fp16" if self.device.type in ("mps", "cuda") else "fp32"
        space = ActionSpace(policy.cfg.action_space)
        self._pitch_centers = torch.as_tensor(
            space.pitch_centers, dtype=torch.float32, device=self.device
        )
        self._yaw_centers = torch.as_tensor(
            space.yaw_centers, dtype=torch.float32, device=self.device
        )
        self.checkpoint_meta = dict(checkpoint_meta or {})
        self.checkpoint_identity = str(checkpoint_identity)
        self.result_dir = Path(result_dir) if result_dir is not None else None
        self.chunk_size = int(chunk_size)
        self.context_len = int(context_len)
        self.job_timeout_sec = float(job_timeout_sec)
        self.max_memory_results = max(1, int(max_memory_results))
        self.img_height = int(policy.cfg.img_height)
        self.img_width = int(policy.cfg.img_width)

        self._lock = threading.Lock()
        # Serializes device use with other policy consumers (e.g. the Stage 3c rollout provider).
        self.gpu_lock = threading.Lock()
        self._jobs: dict[tuple[str, int, int], _Job] = {}
        self._results: OrderedDict[tuple[str, int, int], dict[str, Any]] = OrderedDict()
        self._queue: queue.Queue[_Job | None] = queue.Queue()
        self._worker: threading.Thread | None = None

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        *,
        cache_dir: str | Path,
        result_dir: str | Path | None = "runs/sandbox/stage2_policy",
        device: str | None = None,
        mps_high: float = 0.25,
        mps_low: float = 0.15,
        chunk_size: int = 16,
        context_len: int = 32,
    ) -> Stage2PolicyOverlayProvider:
        configure_mps_watermarks(mps_high, mps_low)
        ckpt_path = Path(path).resolve()
        dev = pick_device(device)
        policy, meta = load_policy_checkpoint(ckpt_path, device=dev)
        stat = ckpt_path.stat()
        identity = hashlib.sha1(
            f"{ckpt_path}|{stat.st_size}|{stat.st_mtime_ns}".encode()
        ).hexdigest()[:12]
        return cls(
            policy,
            LocalClipIndex(cache_dir),
            device=dev,
            checkpoint_meta={
                "path": str(ckpt_path),
                "global_step": int(meta.get("global_step", 0)),
                "backbone": str(policy.cfg.backbone),
            },
            checkpoint_identity=identity,
            result_dir=result_dir,
            chunk_size=chunk_size,
            context_len=context_len,
        )

    @property
    def policy(self) -> VisualActionPolicy:
        """The loaded policy; hold `gpu_lock` while running it outside the overlay worker."""
        return self._policy

    def capabilities(self) -> dict[str, Any]:
        return {
            "provider_id": self.provider_id,
            "label": self.label,
            "kind": self.kind,
            "enabled_by_default": self.enabled_by_default,
            "surfaces": ["policy_aim_delta", "policy_button_probs"],
            "device": str(self.device),
            "checkpoint": self.checkpoint_meta,
            "button_names": list(BUTTON_NAMES),
            "delta_convention": DELTA_CONVENTION,
            "local_pov_clips": self.frames.num_clips,
        }

    # ------------------------------------------------------------------ request side

    def compute(self, round_ctx: SandboxRoundContext) -> dict[str, Any]:
        er = round_ctx.raw_round
        reason = self.frames.unavailable_reason(round_ctx.match_id, int(er.round_idx))
        if reason is None and len(er.ticks) == 0:
            reason = "Round has no replay steps"
        if reason is not None:
            return {"provider_id": self.provider_id, "status": "unavailable", "message": reason}

        key = (str(round_ctx.match_id), int(er.round_idx), int(round_ctx.tick_stride))
        with self._lock:
            cached = self._results.get(key)
            if cached is not None:
                self._results.move_to_end(key)
                return cached
            job = self._jobs.get(key)
            if job is not None:
                self._expire_if_overdue(job)
                return self._job_status(job)

        disk = self._load_disk_result(key)
        if disk is not None:
            with self._lock:
                self._remember(key, disk)
            return disk

        rows = self.frames.round_clips(round_ctx.match_id, int(er.round_idx))
        total = len({int(p) for p in rows["player_id"] if 0 <= int(p) < 10})
        with self._lock:
            job = self._jobs.get(key)
            if job is None:
                job = _Job(key=key, round_ctx=round_ctx, total=total)
                self._jobs[key] = job
                self._ensure_worker()
                self._queue.put(job)
            return self._job_status(job)

    def _job_status(self, job: _Job) -> dict[str, Any]:
        if job.status in _TERMINAL:
            assert job.result is not None
            return job.result
        return {
            "provider_id": self.provider_id,
            "status": "pending",
            "progress": {"done": int(job.done), "total": int(job.total)},
            "message": job.message,
        }

    def _expire_if_overdue(self, job: _Job) -> None:
        """Caller holds `_lock`. A running job past its wall-clock limit is reported as an error."""
        if job.status == "running" and job.started is not None:
            if time.monotonic() - job.started > self.job_timeout_sec:
                self._finish_locked(
                    job, self._error(f"Timed out after {self.job_timeout_sec:.0f} s")
                )

    def _remember(self, key: tuple[str, int, int], result: dict[str, Any]) -> None:
        self._results[key] = result
        self._results.move_to_end(key)
        while len(self._results) > self.max_memory_results:
            self._results.popitem(last=False)

    def _error(self, message: str) -> dict[str, Any]:
        return {"provider_id": self.provider_id, "status": "error", "message": message}

    # ------------------------------------------------------------------ disk cache

    def _disk_path(self, key: tuple[str, int, int]) -> Path | None:
        if self.result_dir is None:
            return None
        match_id, round_idx, stride = key
        name = f"{match_id}_r{round_idx:03d}_s{stride}_{self.checkpoint_identity}_v{_RESULT_SCHEMA_VERSION}.json.gz"
        return self.result_dir / name

    def _load_disk_result(self, key: tuple[str, int, int]) -> dict[str, Any] | None:
        path = self._disk_path(key)
        if path is None or not path.exists():
            return None
        try:
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError) as exc:
            logger.warning("Ignoring unreadable policy overlay cache %s: %s", path, exc)
            return None
        if not isinstance(data, dict) or data.get("status") != "ready":
            return None
        return data

    def _save_disk_result(self, key: tuple[str, int, int], result: dict[str, Any]) -> None:
        path = self._disk_path(key)
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + f".tmp{os.getpid()}")
            with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=6) as fh:
                json.dump(result, fh, separators=(",", ":"))
            os.replace(tmp, path)
        except OSError as exc:
            logger.warning("Could not write policy overlay cache %s: %s", path, exc)

    # ------------------------------------------------------------------ worker side

    def _ensure_worker(self) -> None:
        """Caller holds `_lock`."""
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(
                target=self._worker_loop, name="stage2-policy-overlay", daemon=True
            )
            self._worker.start()

    def close(self, timeout: float | None = None) -> None:
        """Stop the worker after the jobs already queued."""
        with self._lock:
            worker = self._worker
        if worker is not None and worker.is_alive():
            self._queue.put(None)
            worker.join(timeout=timeout)

    def _worker_loop(self) -> None:
        while True:
            job = self._queue.get()
            if job is None:
                return
            with self._lock:
                if job.status != "queued":
                    continue
                job.status = "running"
                job.started = time.monotonic()
                job.message = "Starting"
            try:
                result = self._run_job(job)
            except Exception as exc:
                logger.exception("Stage 2 policy overlay job %s failed", job.key)
                result = self._error(f"{type(exc).__name__}: {exc}")
            with self._lock:
                applied = self._finish_locked(job, result)
            if applied and result.get("status") == "ready":
                self._save_disk_result(job.key, result)

    def _finish_locked(self, job: _Job, result: dict[str, Any]) -> bool:
        """Caller holds `_lock`. Move `job` to its terminal state once; False if it already was."""
        if job.status in _TERMINAL:
            return False
        job.status = str(result["status"])
        job.result = result
        job.round_ctx = None
        if job.status == "ready":
            self._remember(job.key, result)
            # Ready results live in the LRU/disk caches; drop the job.
            self._jobs.pop(job.key, None)
        return True

    def _progress(self, job: _Job, *, done: int, message: str) -> None:
        """Publish progress; abort the job once it has been expired or exceeds its time limit."""
        with self._lock:
            if job.status != "running":
                raise TimeoutError("Job was expired while running")
            job.done = done
            job.message = message
        if time.monotonic() - float(job.started or 0.0) > self.job_timeout_sec:
            raise TimeoutError(f"Timed out after {self.job_timeout_sec:.0f} s")

    def _autocast(self) -> contextlib.AbstractContextManager[Any]:
        if self.precision == "fp16":
            return torch.autocast(device_type=self.device.type, dtype=torch.float16)
        return contextlib.nullcontext()

    def _encode_frames(self, rgb: np.ndarray) -> torch.Tensor:
        """`(T, 3, H, W)` uint8 -> `(T, d_model)` float32 per-frame features on `self.device`.

        Runs the backbone in batches of `frame_batch` frames. An out-of-memory error halves the batch
        (kept for later POVs and jobs) and retries the same frames; at batch 1 it propagates.
        """
        n = int(rgb.shape[0])
        feats = torch.empty((n, self._policy.cfg.d_model), dtype=torch.float32, device=self.device)
        start = 0
        while start < n:
            stop = min(n, start + self.frame_batch)
            try:
                with self._autocast():
                    out, _ = self._policy.encode_frames(
                        torch.from_numpy(rgb[start:stop]).to(self.device)
                    )
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower() or self.frame_batch <= 1:
                    raise
                self.frame_batch = max(1, self.frame_batch // 2)
                if self.device.type == "mps":
                    torch.mps.empty_cache()
                elif self.device.type == "cuda":
                    torch.cuda.empty_cache()
                logger.warning(
                    "Stage 2 policy overlay ran out of memory; frame batch -> %d", self.frame_batch
                )
                continue
            feats[start:stop] = out.float()
            start = stop
        return feats

    @torch.inference_mode()
    def _score_pov(
        self, rgb: np.ndarray, prev: Mapping[str, np.ndarray], valid: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Score one POV: `rgb (T, 3, H, W)` uint8, per-step `prev` action arrays, `valid (T,)`.

        Returns expected `delta_yaw (T,)`, `delta_pitch (T,)` and `button_probs (T, B)`. Windows match
        `Stage2PolicyActionPredictor`: window `w` emits steps `[w*s, min(T, (w+1)*s))` (`s` =
        min(chunk_size, context_len)) and sees up to `context_len` steps ending there. Short windows are
        right-padded; causal attention keeps the padding invisible to the emitted steps.
        """
        n = int(rgb.shape[0])
        step = min(self.chunk_size, self.context_len)
        emit_start = np.arange(0, n, step)
        ends = np.minimum(emit_start + step, n)
        starts = np.maximum(0, ends - self.context_len)
        pos = starts[:, None] + np.arange(int((ends - starts).max()))[None, :]
        in_win = pos < ends[:, None]
        emit = in_win & (pos >= emit_start[:, None])
        pos = np.minimum(pos, n - 1)

        def window(arr: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
            return torch.from_numpy(np.ascontiguousarray(np.asarray(arr)[pos])).to(
                device=self.device, dtype=dtype
            )

        prev_w: dict[str, torch.Tensor] = {}
        for key in (*_PREV_ACTION_SCALAR_FLOAT_KEYS, "buttons"):
            if prev.get(key) is not None:
                prev_w[key] = window(prev[key], torch.float32)
        for key in _PREV_ACTION_SCALAR_INT_KEYS:
            if prev.get(key) is not None:
                prev_w[key] = window(prev[key], torch.long)
        if prev.get("valid") is not None:
            prev_w["valid"] = window(prev["valid"], torch.bool)

        feats = self._encode_frames(rgb)
        out = self._policy.forward_from_frame_features(
            feats[torch.from_numpy(pos).to(self.device)],
            prev_w,
            valid_frames=torch.from_numpy(np.asarray(valid, dtype=bool)[pos] & in_win).to(
                self.device
            ),
        )
        sel = torch.from_numpy(emit).to(self.device)
        yaw = torch.softmax(out["yaw_logits"][sel], dim=-1) @ self._yaw_centers
        pitch = torch.softmax(out["pitch_logits"][sel], dim=-1) @ self._pitch_centers
        probs = torch.sigmoid(out["button_logits"][sel])
        return yaw.cpu().numpy(), pitch.cpu().numpy(), probs.cpu().numpy()

    def _decode_pov(
        self, clips: pd.DataFrame, er: EvalRoundData, target_fps: int, pid: int
    ) -> tuple[np.ndarray, np.ndarray, float]:
        t0 = time.monotonic()
        rgb, rgb_valid = load_round_rgb_from_clips(
            clips,
            er,
            self.frames.locate,
            width=self.img_width,
            height=self.img_height,
            target_fps=target_fps,
            player_ids=[pid],
        )
        return rgb[0], rgb_valid[0], time.monotonic() - t0

    def _run_job(self, job: _Job) -> dict[str, Any]:
        t0 = time.monotonic()
        ctx = job.round_ctx
        assert ctx is not None, "queued jobs always carry their round context"
        er: EvalRoundData = ctx.raw_round
        clips = self.frames.round_clips(ctx.match_id, int(er.round_idx))
        pids = sorted({int(p) for p in clips["player_id"] if 0 <= int(p) < 10})
        target_fps = int(round(DEMO_TICK_RATE / max(1, int(ctx.tick_stride))))

        obs = build_round_observations(er)
        gt = _extract_gt_player_actions_k10(er)
        valid_vt = np.asarray(obs["valid_frames"], dtype=bool)
        prev_all = obs["prev_action"]

        players: dict[str, Any] = {}
        frames_scored = 0
        decode_sec = 0.0
        infer_sec = 0.0
        # One decode runs ahead on a helper thread while the current POV is on the device.
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="stage2-pov-decode") as pool:
            ahead = pool.submit(self._decode_pov, clips, er, target_fps, pids[0]) if pids else None
            for i, pid in enumerate(pids):
                self._progress(job, done=i, message=f"Decoding POV {pid} ({i + 1}/{len(pids)})")
                assert ahead is not None
                rgb, rgb_valid, dt = ahead.result()
                decode_sec += dt
                ahead = (
                    pool.submit(self._decode_pov, clips, er, target_fps, pids[i + 1])
                    if i + 1 < len(pids)
                    else None
                )
                if not rgb_valid.any():
                    continue
                self._progress(
                    job, done=i, message=f"Scoring POV {pid} ({i + 1}/{len(pids)}) on {self.device}"
                )
                mask = valid_vt[pid] & rgb_valid
                t_inf = time.monotonic()
                with self.gpu_lock:
                    yaw, pitch, probs = self._score_pov(
                        rgb, {k: v[pid] for k, v in prev_all.items()}, mask
                    )
                infer_sec += time.monotonic() - t_inf
                del rgb
                frames_scored += int(mask.sum())
                players[str(pid)] = {
                    "yaw": _round_list(yaw, mask),
                    "pitch": _round_list(pitch, mask),
                    "human_yaw": _round_list(gt["delta_yaw"][:, pid], mask),
                    "human_pitch": _round_list(gt["delta_pitch"][:, pid], mask),
                    "buttons": {
                        name: _round_list(probs[:, b], mask) for b, name in enumerate(BUTTON_NAMES)
                    },
                }
                self._progress(job, done=i + 1, message=f"Scored POV {pid} ({i + 1}/{len(pids)})")

        if not players:
            return {
                "provider_id": self.provider_id,
                "status": "unavailable",
                "message": "Locally cached POV clips do not overlap this round's replay steps",
            }
        seconds = round(time.monotonic() - t0, 2)
        logger.info(
            "Stage 2 policy scored %s r%d: %d POVs, %d frames in %.1f s (%.0f frames/s; decode %.1f s overlapped, "
            "infer %.1f s; %s %s, frame batch %d)",
            ctx.match_id,
            int(er.round_idx),
            len(players),
            frames_scored,
            seconds,
            frames_scored / max(seconds, 1e-6),
            decode_sec,
            infer_sec,
            self.device,
            self.precision,
            self.frame_batch,
        )
        return {
            "provider_id": self.provider_id,
            "status": "ready",
            "button_names": list(BUTTON_NAMES),
            "delta_convention": DELTA_CONVENTION,
            "summary": {
                "device": str(self.device),
                "checkpoint": str(self.checkpoint_meta.get("path", self.checkpoint_identity)),
                "global_step": int(self.checkpoint_meta.get("global_step", 0)),
                "povs": len(players),
                "frames_scored": frames_scored,
                "seconds": seconds,
                "decode_seconds": round(decode_sec, 2),
                "infer_seconds": round(infer_sec, 2),
                "precision": self.precision,
                "frame_batch": self.frame_batch,
                "split": str(ctx.split),
            },
            "players": players,
        }


__all__ = ["DELTA_CONVENTION", "LocalClipIndex", "Stage2PolicyOverlayProvider"]
