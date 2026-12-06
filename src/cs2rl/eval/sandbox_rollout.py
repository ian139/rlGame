"""Stage 3c "Take Over / Branch Here" rollout provider for the sandbox.

`DreamedRolloutProvider` branches a cached replay round at any 16 Hz replay step: one chosen
player is driven by a controller (`stage2_bot` / `random` / `noop`) while the other nine follow
realistic Counter-Strike human movements constrained by 64 Hz Source 2 kinematics and map collision
(`CS2PhysicsStepper` + `MapCollisionWorld`). A world engine dreams the continuation at 8 Hz:

- `mock`: `MockWorldEngine` (deterministic CPU kinematics & combat, synthetic latents/RGB), seeded
  from the replay frame at the branch step (positions, hp, alive, teams, yaw/pitch, bomb).
- `factdit`: `FactDiTWorldEngine` with a loaded `FactDiTWorldModel`; its latent context comes only
  from locally packed Stage 3 latent shards (`scripts/pack_latents.py` output). Rounds without a
  covering shard window return `status: "unavailable"`.

All ten players strictly obey Counter-Strike ground, jump, crouch, weapon-speed, gravity, and map
floor/wall/ceiling rules (`cs2rl.env.physics`), preventing mid-air flying or unconstrained
world-model position drift while feeding grounded eye poses back into the engine's camera rays.

Nothing here touches the network. One rollout runs at a time (a concurrent request returns
`unavailable` immediately), every rollout has a wall-clock deadline, and GPU work is serialized
with the Stage 2 overlay worker through its shared `gpu_lock`.

Failure semantics: a non-finite engine step or the deadline stops the rollout and returns
`status: "error"` together with the finite frames produced so far (`n_steps == len(frames)`).
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import torch

from cs2rl.data.parquet_trajectory import _P_IDX
from cs2rl.data.schema import BUTTON_INDEX, DEMO_TICK_RATE, NUM_BUTTONS, pack_buttons
from cs2rl.env.config import DreamedEnvConfig, EngineConfig, ObservationConfig, ScenarioConfig
from cs2rl.env.dreamed_env import NoopBot, RandomBot, Stage2PolicyBot
from cs2rl.env.engine import EngineStepResult, FactDiTWorldEngine, MockWorldEngine
from cs2rl.env.physics import (
    GLOBAL_COLLIDER_CACHE,
    CS2PhysicsStepper,
    sync_engine_slot_kinematics,
)
from cs2rl.env.reward import RewardComputer, zero_reward_terms
from cs2rl.eval.map_assets import MapAssetStore
from cs2rl.eval.offline_action import _extract_gt_player_actions_k10

if TYPE_CHECKING:
    from collections.abc import Iterator

    from torch import nn

    from cs2rl.eval.sandbox import BranchRequest, SandboxRoundContext
    from cs2rl.models.policy import VisualActionPolicy
    from cs2rl.models.world_model import FactDiTWorldModel

logger = logging.getLogger(__name__)

STEP_HZ: int = 8
HORIZON_MIN: int = 8
HORIZON_MAX: int = 160
HORIZON_DEFAULT: int = 80
CONTROLLERS: tuple[str, ...] = ("stage2_bot", "random", "noop")
_FAR_SITE = np.array([1.0e6, 1.0e6, 0.0], dtype=np.float32)


class _RolloutAbort(Exception):
    """Internal: stop the rollout and return `status` with the frames produced so far."""

    def __init__(self, status: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


@dataclass(frozen=True)
class _LatentWindow:
    shard_path: Path
    index_in_shard: int | None


class LocalLatentContextIndex:
    """Finds packed Stage 3 latent windows (`pack_latents.py` manifests) for a replay round."""

    def __init__(self, root: str | Path | None, *, allow_unsafe_pickle: bool = False) -> None:
        self.root = Path(root).resolve() if root is not None else None
        self.allow_unsafe_pickle = bool(allow_unsafe_pickle)
        self._rows: pd.DataFrame | None = None
        self._lock = threading.Lock()

    def _manifest(self) -> pd.DataFrame:
        with self._lock:
            if self._rows is not None:
                return self._rows
            frames: list[pd.DataFrame] = []
            if self.root is not None and self.root.is_dir():
                for mpath in sorted(self.root.rglob("manifest.parquet")):
                    df = pd.read_parquet(mpath)
                    needed = {"match_id", "round_idx", "shard_file"}
                    if df.empty or not needed.issubset(df.columns):
                        continue
                    df = df.copy()
                    df["_shard_path"] = [str(mpath.parent / str(s)) for s in df["shard_file"]]
                    frames.append(df)
            self._rows = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
            return self._rows

    def find_context(
        self,
        match_id: str,
        round_idx: int,
        branch_tick: int,
        *,
        context_frames: int,
        tick_tolerance: int,
    ) -> tuple[dict[str, Any] | None, str]:
        """Return `(engine_context, reason)`; context is None when no local window covers the tick."""
        if self.root is None:
            return None, (
                "No local latent shards configured for the FactDiT engine; pack them with "
                "scripts/pack_latents.py and launch with --world-latents-dir."
            )
        rows = self._manifest()
        if rows.empty:
            return None, f"No latent shard manifests (manifest.parquet) found under {self.root}."
        sel = rows[
            (rows["match_id"].astype(str) == str(match_id))
            & (rows["round_idx"].astype(int) == int(round_idx))
        ]
        if sel.empty:
            return (
                None,
                f"No packed latent windows for match {match_id} round {round_idx} under {self.root}.",
            )
        if "start_tick" in sel.columns:
            sel = sel[sel["start_tick"].astype(int) <= int(branch_tick)].sort_values(
                "start_tick", ascending=False
            )
        for row in sel.to_dict("records"):
            win = _LatentWindow(
                shard_path=Path(row["_shard_path"]),
                index_in_shard=int(row["index_in_shard"])
                if pd.notna(row.get("index_in_shard"))
                else None,
            )
            if not win.shard_path.exists():
                continue
            ctx = _slice_window_context(
                win,
                branch_tick,
                context_frames=context_frames,
                tick_tolerance=tick_tolerance,
                allow_unsafe_pickle=self.allow_unsafe_pickle,
            )
            if ctx is not None:
                return ctx, ""
        return None, (
            f"No packed latent window of match {match_id} round {round_idx} covers replay tick "
            f"{branch_tick} (within {tick_tolerance} ticks) under {self.root}."
        )


def _slice_window_context(
    win: _LatentWindow,
    branch_tick: int,
    *,
    context_frames: int,
    tick_tolerance: int,
    allow_unsafe_pickle: bool,
) -> dict[str, Any] | None:
    from cs2rl.data.world_dataset import load_world_latent_shard

    shard = load_world_latent_shard(
        win.shard_path,
        map_location="cpu",
        allow_unsafe_pickle=allow_unsafe_pickle,
        validate_schema=False,
    )
    lat = shard["latents"]
    if lat.ndim == 6:
        n_items = int(lat.shape[0])
        b_idx = (
            win.index_in_shard
            if win.index_in_shard is not None and 0 <= win.index_in_shard < n_items
            else 0
        )
        item = {
            k: (v[b_idx] if v.ndim >= 1 and v.shape[0] == n_items else v) for k, v in shard.items()
        }
    else:
        item = dict(shard)
    if "ticks" not in item:
        return None
    ticks = item["ticks"].detach().cpu().numpy().astype(np.int64).reshape(-1)
    at_or_before = np.nonzero(ticks <= int(branch_tick))[0]
    if at_or_before.size == 0:
        return None
    j = int(at_or_before[-1])
    if int(branch_tick) - int(ticks[j]) > int(tick_tolerance):
        return None
    total_t = int(item["latents"].shape[1])
    t0 = max(0, j + 1 - int(context_frames))
    ctx: dict[str, Any] = {}
    for k, v in item.items():
        if k in ("alive", "player_positions", "player_hp", "bomb_planted", "bomb_coords", "ticks"):
            ctx[k] = v[t0 : j + 1]
        elif k in ("pov_ids", "player_ids", "is_ct"):
            ctx[k] = v
        elif v.ndim >= 2 and v.shape[1] == total_t:
            ctx[k] = v[:, t0 : j + 1]
        else:
            ctx[k] = v
    return ctx


def _human_actions_8hz(
    gt_16: Mapping[str, np.ndarray], start_step: int, n_engine_steps: int, stride: int
) -> dict[str, np.ndarray]:
    """Recorded `(n_engine_steps, 10, ...)` actions aggregated from 16 Hz replay steps; noop past the end."""
    k_len = int(gt_16["delta_pitch"].shape[0])
    dp = np.zeros((n_engine_steps, 10), dtype=np.float32)
    dy = np.zeros((n_engine_steps, 10), dtype=np.float32)
    btn = np.zeros((n_engine_steps, 10, NUM_BUTTONS), dtype=np.float32)
    wc = np.zeros((n_engine_steps, 10), dtype=np.int64)
    for k in range(n_engine_steps):
        lo = start_step + k * stride
        hi = min(lo + stride, k_len)
        if lo >= k_len:
            break
        dp[k] = gt_16["delta_pitch"][lo:hi].sum(axis=0)
        dy[k] = gt_16["delta_yaw"][lo:hi].sum(axis=0)
        btn[k] = (gt_16["buttons"][lo:hi] > 0.5).any(axis=0).astype(np.float32)
        wc[k] = gt_16["weapon_class"][lo]
    return {"delta_pitch": dp, "delta_yaw": dy, "buttons": btn, "weapon_class": wc}


def _extract_round_kinematics_k10(er: Any, sample_hz: float) -> dict[str, np.ndarray]:
    """Extract per-step `(K, 10, ...)` physical CS2 states and action-mutation flags from `er`."""
    k_len = int(len(er.ticks))
    pos = np.zeros((k_len, 10, 3), dtype=np.float32)
    vel = np.zeros((k_len, 10, 3), dtype=np.float32)
    alive = np.zeros((k_len, 10), dtype=bool)
    grounded = np.ones((k_len, 10), dtype=bool)
    duck = np.zeros((k_len, 10), dtype=np.float32)
    scoped = np.zeros((k_len, 10), dtype=bool)
    weapon_id = np.asarray(er.active_weapon_id, dtype=np.int64).reshape(k_len, 10).copy()

    i_px, i_py, i_pz = _P_IDX["pos_x"], _P_IDX["pos_y"], _P_IDX["pos_z"]
    i_vx, i_vy, i_vz = _P_IDX["vel_x"], _P_IDX["vel_y"], _P_IDX["vel_z"]
    i_gr = _P_IDX["grounded"]
    i_dk = _P_IDX["duck_amount"]
    i_sc = _P_IDX["is_scoped"]

    ct_f = er.ct_features_norm
    t_f = er.t_features_norm
    for k in range(k_len):
        for feats, mask_row, alive_row, pids_row in (
            (ct_f[k], er.ct_mask[k], er.ct_alive[k], er.ct_player_ids[k]),
            (t_f[k], er.t_mask[k], er.t_alive[k], er.t_player_ids[k]),
        ):
            for s in range(5):
                if not bool(mask_row[s]):
                    continue
                pid = int(pids_row[s])
                if not (0 <= pid < 10):
                    continue
                alive[k, pid] = bool(alive_row[s])
                pos[k, pid, 0] = float(feats[s, i_px])
                pos[k, pid, 1] = float(feats[s, i_py])
                pos[k, pid, 2] = float(feats[s, i_pz])
                vel[k, pid, 0] = float(feats[s, i_vx])
                vel[k, pid, 1] = float(feats[s, i_vy])
                vel[k, pid, 2] = float(feats[s, i_vz])
                grounded[k, pid] = bool(feats[s, i_gr] > 0.5)
                duck[k, pid] = float(np.clip(feats[s, i_dk], 0.0, 1.0))
                scoped[k, pid] = bool(feats[s, i_sc] > 0.5)

    # Detect whether a caller mutated `er.*_actions["buttons"]` in memory (e.g. unit test overrides).
    buttons_mutated = np.zeros(10, dtype=bool)
    if k_len > 0:
        for act_dict, pids_arr, mask_arr in (
            (er.ct_actions, er.ct_player_ids, er.ct_mask),
            (er.t_actions, er.t_player_ids, er.t_mask),
        ):
            if "buttons" in act_dict and "buttons_mask" in act_dict:
                repacked = pack_buttons(act_dict["buttons"])
                stored = np.asarray(act_dict["buttons_mask"], dtype=np.uint16)
                diff_slots = np.any(repacked != stored, axis=0)
                for s in range(min(5, len(diff_slots))):
                    if bool(diff_slots[s]) and bool(mask_arr[0, s]):
                        pid = int(pids_arr[0, s])
                        if 0 <= pid < 10:
                            buttons_mutated[pid] = True

    # Real Source 2 demos satisfy dx/dt ~= vel_xy; synthetic test fixtures with dummy vel_x do not.
    kinematic_real = np.zeros(10, dtype=bool)
    if k_len >= 2:
        disp_v = (pos[1:, :, :2] - pos[:-1, :, :2]) * float(sample_hz)
        avg_v = 0.5 * (vel[1:, :, :2] + vel[:-1, :, :2])
        err_v = np.linalg.norm(disp_v - avg_v, axis=-1)
        both_alive = alive[1:] & alive[:-1]
        for pid in range(10):
            valid_e = err_v[both_alive[:, pid], pid]
            if valid_e.size > 0 and float(np.median(valid_e)) < 35.0:
                kinematic_real[pid] = True

    return {
        "pos": pos,
        "vel": vel,
        "alive": alive,
        "grounded": grounded,
        "duck": duck,
        "scoped": scoped,
        "weapon_id": weapon_id,
        "buttons_mutated": buttons_mutated,
        "kinematic_real": kinematic_real,
    }


def _wrap_mps_decode_telemetry(model: Any) -> None:
    """Move small telemetry tensors to CPU before `decode_telemetry` on MPS to avoid float64 cast errors."""
    if getattr(model, "_mps_safe_decode_wrapped", False):
        return
    orig_decode = model.decode_telemetry

    def _safe_decode(
        telemetry_pred: dict[str, torch.Tensor],
        *,
        anchor_view_matrix: torch.Tensor | None = None,
        anchor_valid: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        cpu_pred = {
            k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in telemetry_pred.items()
        }
        cpu_avm = (
            anchor_view_matrix.detach().cpu()
            if torch.is_tensor(anchor_view_matrix)
            else anchor_view_matrix
        )
        cpu_av = anchor_valid.detach().cpu() if torch.is_tensor(anchor_valid) else anchor_valid
        return orig_decode(cpu_pred, anchor_view_matrix=cpu_avm, anchor_valid=cpu_av)

    model.decode_telemetry = _safe_decode
    model._mps_safe_decode_wrapped = True


def _round_opt(val: Any, digits: int) -> float | None:
    f = float(val)
    return round(f, digits) if math.isfinite(f) else None


class DreamedRolloutProvider:
    """`RolloutProvider` that dreams a branched continuation with CS2 ground/jump physics (Stage 3c)."""

    provider_id: str = "dreamed_rollout"
    label: str = "Dreamed rollout (Stage 3c)"
    supports_branching: bool = True

    def __init__(
        self,
        *,
        backend: str = "mock",
        policy: VisualActionPolicy | None = None,
        gpu_lock: threading.Lock | None = None,
        world_model: FactDiTWorldModel | None = None,
        vae: nn.Module | None = None,
        world_device: str | torch.device = "cpu",
        latents_dir: str | Path | None = None,
        context_frames: int = 8,
        timeout_sec: float = 120.0,
        world_identity: str = "",
        allow_unsafe_pickle: bool = False,
        map_assets: MapAssetStore | None = None,
    ) -> None:
        backend = str(backend).strip().lower()
        if backend not in ("mock", "factdit"):
            raise ValueError(f"backend must be 'mock' or 'factdit', got {backend!r}")
        if backend == "factdit" and world_model is None:
            raise ValueError("backend='factdit' requires a loaded FactDiTWorldModel")
        self.backend = backend
        self.policy = policy
        self.gpu_lock = gpu_lock if gpu_lock is not None else threading.Lock()
        self.world_model = world_model
        self.vae = vae
        self.world_device = torch.device(world_device)
        if self.world_model is not None and self.world_device.type == "mps":
            _wrap_mps_decode_telemetry(self.world_model)
        self.latents = LocalLatentContextIndex(latents_dir, allow_unsafe_pickle=allow_unsafe_pickle)
        self.context_frames = max(1, int(context_frames))
        self.timeout_sec = float(timeout_sec)
        self.world_identity = str(world_identity)
        self.map_assets = map_assets
        self._busy = threading.Lock()

    @classmethod
    def from_world_checkpoint(
        cls,
        checkpoint_path: str | Path,
        *,
        world_config: str | Path | None = None,
        vae_backend: str = "diffusers",
        vae_model_id: str = "madebyollin/sdxl-vae-fp16-fix",
        device: str | None = None,
        allow_unsafe_pickle: bool = False,
        **kwargs: Any,
    ) -> DreamedRolloutProvider:
        """Load a FactDiT checkpoint (and a locally cached VAE, never downloading) for `factdit`.

        `allow_unsafe_pickle` opts in to `weights_only=False` loads of the trusted checkpoint and
        the protocol-4 latent shards that `pack_latents.py` writes.
        """
        from cs2rl.data.world_dataset import MockImageVAE
        from cs2rl.eval.offline_world import load_world_model_checkpoint
        from cs2rl.train.device import pick_device

        dev = pick_device(device)
        model, _, _ = load_world_model_checkpoint(
            checkpoint_path,
            config=world_config,
            device=dev,
            allow_mps=dev.type == "mps",
            allow_unsafe_pickle=allow_unsafe_pickle,
        )
        model.eval().requires_grad_(False)
        if vae_backend == "mock":
            vae: nn.Module = MockImageVAE(latent_channels=model.config.latent_channels).to(dev)
        else:
            from diffusers import AutoencoderKL

            vae = AutoencoderKL.from_pretrained(
                vae_model_id,
                torch_dtype=torch.float16 if dev.type == "cuda" else torch.float32,
                local_files_only=True,
            ).to(dev)
        vae.eval().requires_grad_(False)
        return cls(
            backend="factdit",
            world_model=model,
            vae=vae,
            world_device=dev,
            world_identity=str(checkpoint_path),
            allow_unsafe_pickle=allow_unsafe_pickle,
            **kwargs,
        )

    # ------------------------------------------------------------------ capabilities

    def available_controllers(self) -> list[str]:
        return [c for c in CONTROLLERS if c != "stage2_bot" or self.policy is not None]

    def capabilities(self) -> dict[str, Any]:
        controllers = self.available_controllers()
        return {
            "provider_id": self.provider_id,
            "label": self.label,
            "supports_branching": self.supports_branching,
            "backend": self.backend,
            "controllers": controllers,
            "default_controller": controllers[0],
            "horizon": {"min": HORIZON_MIN, "max": HORIZON_MAX, "default": HORIZON_DEFAULT},
            "step_hz": STEP_HZ,
        }

    # ------------------------------------------------------------------ branch

    def branch(self, round_ctx: SandboxRoundContext, request: BranchRequest) -> dict[str, Any]:
        from cs2rl.eval.sandbox import build_replay_payload

        replay = build_replay_payload(round_ctx)
        n_replay = int(replay["n_steps"])
        controller = str(request.controller).strip().lower()
        if controller not in CONTROLLERS:
            raise ValueError(
                f"Unknown controller {request.controller!r}; expected one of {list(CONTROLLERS)}"
            )
        step = int(request.step)
        if not (0 <= step < n_replay):
            raise ValueError(f"step {step} out of range [0, {n_replay})")
        if request.player_id is None:
            raise ValueError("player_id is required for a branch rollout")
        player_id = int(request.player_id)
        roster = {int(r["player_id"]): r for r in replay["roster"]}
        if player_id not in roster:
            raise ValueError(f"player_id {player_id} is not in the round roster {sorted(roster)}")
        horizon = int(min(HORIZON_MAX, max(HORIZON_MIN, int(request.horizon_steps))))
        seed = int((request.extra or {}).get("seed", 0) or 0)

        base = {
            "provider_id": self.provider_id,
            "backend": self.backend,
            "controller": controller,
            "match_id": round_ctx.match_id,
            "round_idx": int(round_ctx.raw_round.round_idx),
            "player_id": player_id,
            "start_step": step,
            "step_hz": STEP_HZ,
        }
        if controller == "stage2_bot" and self.policy is None:
            return {
                **base,
                "status": "unavailable",
                "message": "stage2_bot needs a loaded Stage 2b policy checkpoint.",
            }
        if not self._busy.acquire(blocking=False):
            return {
                **base,
                "status": "unavailable",
                "message": "Another rollout is running; try again when it finishes.",
            }
        try:
            return self._run(round_ctx, replay, base, controller, step, player_id, horizon, seed)
        finally:
            self._busy.release()

    @contextmanager
    def _gpu(self, deadline: float, what: str) -> Iterator[None]:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not self.gpu_lock.acquire(timeout=remaining):
            raise _RolloutAbort(
                "error",
                f"Rollout deadline ({self.timeout_sec:.0f} s) hit waiting for the GPU ({what}).",
            )
        try:
            yield
        finally:
            self.gpu_lock.release()

    def _run(
        self,
        round_ctx: SandboxRoundContext,
        replay: dict[str, Any],
        base: dict[str, Any],
        controller: str,
        step: int,
        player_id: int,
        horizon: int,
        seed: int,
    ) -> dict[str, Any]:
        t_start = time.monotonic()
        deadline = t_start + self.timeout_sec
        er = round_ctx.raw_round
        sample_hz = float(replay["sample_hz"]) or float(
            DEMO_TICK_RATE // max(1, round_ctx.tick_stride)
        )
        stride = max(1, int(round(sample_hz / STEP_HZ)))
        frame0 = replay["frames"][step]
        players0 = sorted(
            frame0["players"], key=lambda p: (0 if p["team"] == "CT" else 1, p["slot"])
        )
        team_of = {int(r["player_id"]): r["team"] for r in replay["roster"]}
        is_ct = np.array([team_of.get(p, "T") == "CT" for p in range(10)], dtype=bool)
        ego_team = team_of[player_id]

        alive0 = np.zeros(10, dtype=bool)
        pos0 = np.zeros((10, 3), dtype=np.float32)
        hp0 = np.zeros(10, dtype=np.float32)
        yaw0 = np.zeros(10, dtype=np.float32)
        pitch0 = np.zeros(10, dtype=np.float32)
        for p in players0:
            pid = int(p["id"])
            alive0[pid] = bool(p["alive"])
            pos0[pid] = (p["x"], p["y"], p["z"])
            hp0[pid] = float(p["hp"])
            yaw0[pid] = float(p["yaw"])
            pitch0[pid] = float(p["pitch"])
        bomb0 = frame0["bomb"]
        planted0 = bool(bomb0["planted"])
        carrier_id = bomb0.get("carrier_id")
        site = self._plant_site(er, bomb0)

        gt_16 = _extract_gt_player_actions_k10(er)
        k_len = int(gt_16["delta_pitch"].shape[0])
        human = _human_actions_8hz(gt_16, step, horizon, stride)
        kin = _extract_round_kinematics_k10(er, sample_hz)

        collider = GLOBAL_COLLIDER_CACHE.get(self.map_assets, round_ctx.map_name)
        stepper = CS2PhysicsStepper(num_players=10, step_hz=STEP_HZ, collider=collider)
        vel0 = np.zeros((10, 3), dtype=np.float32)
        wids0 = np.zeros(10, dtype=np.int64)
        for pid in range(10):
            if bool(kin["kinematic_real"][pid]) and not bool(kin["buttons_mutated"][pid]):
                vel0[pid] = kin["vel"][step, pid]
            if (collider is not None or bool(kin["kinematic_real"][pid])) and not bool(
                kin["buttons_mutated"][pid]
            ):
                wids0[pid] = int(kin["weapon_id"][step, pid])

        stepper.reset(
            positions=pos0,
            alive=alive0,
            pitch=pitch0,
            yaw=yaw0,
            velocities=vel0,
            grounded=kin["grounded"][step],
            duck_amount=kin["duck"][step],
            scoped=kin["scoped"][step],
            weapon_ids=wids0,
            collider=collider,
            snap_grounded_to_floor=False,
        )

        try:
            engine, reset_res, observation = self._make_engine(
                controller=controller,
                player_id=player_id,
                ego_team=ego_team,
                seed=seed,
                telemetry0={
                    "alive": alive0,
                    "player_positions": pos0,
                    "player_hp": hp0,
                    "pitch": pitch0,
                    "yaw": yaw0,
                    "is_ct": is_ct,
                    "bomb_planted": np.array([planted0]),
                    "bomb_coords": site,
                },
                match_id=round_ctx.match_id,
                round_idx=int(er.round_idx),
                branch_tick=int(frame0["tick"]),
                deadline=deadline,
            )
        except _RolloutAbort as exc:
            return {**base, "status": exc.status, "message": exc.message}
        except Exception as exc:
            logger.exception("Dreamed rollout engine setup failed")
            return {
                **base,
                "status": "error",
                "message": f"Engine setup failed: {type(exc).__name__}: {exc}",
            }

        view_slots = [int(s) for s in reset_res.extra.get("view_player_slots", list(range(10)))]
        if view_slots[0] != player_id:
            engine.close()
            return {
                **base,
                "status": "unavailable",
                "message": f"The local latent context has no POV for player {player_id}; cannot drive it.",
            }

        sync_engine_slot_kinematics(
            engine,
            0,
            stepper,
            alive=alive0,
            hp=hp0,
            bomb_planted=planted0,
            bomb_coords=site,
        )

        bot = self._make_bot(controller, seed)
        obs0 = {"rgb": reset_res.rgb}
        bot.reset(obs0, {"seed": seed})

        rewarder = RewardComputer(ego_slot=player_id, ego_team=ego_team, step_hz=STEP_HZ)
        tel0 = {
            "alive": alive0,
            "player_positions": pos0,
            "player_hp": hp0,
            "bomb_planted": planted0,
            "bomb_coords": site,
            "is_ct": is_ct,
        }
        rewarder.reset(tel0, map_name=round_ctx.map_name, ego_slot=player_id, ego_team=ego_team)

        rms0 = float(reset_res.latent_rms)
        frames: list[dict[str, Any]] = [
            {
                "k": 0,
                "replay_step": step,
                "t_sec": 0.0,
                "players": [
                    {
                        "player_id": int(p["id"]),
                        "team": p["team"],
                        "x": p["x"],
                        "y": p["y"],
                        "z": p["z"],
                        "yaw": p["yaw"],
                        "pitch": p["pitch"],
                        "hp": int(p["hp"]),
                        "alive": bool(p["alive"]),
                        "controlled": int(p["id"]) == player_id,
                    }
                    for p in players0
                ],
                "bomb": {"planted": planted0, "x": bomb0["x"], "y": bomb0["y"], "z": bomb0["z"]},
                "reward": 0.0,
                "reward_terms": zero_reward_terms(),
                "latent_rms": _round_opt(rms0, 4),
                "drift": 1.0,
                "is_finite": bool(reset_res.is_finite),
            }
        ]
        events: list[dict[str, Any]] = []
        prev_alive = alive0.copy()
        prev_hp = hp0.copy()
        prev_planted = planted0
        planted_coords: np.ndarray | None = (
            stepper.snap_point_to_floor(site) if planted0 else None
        )
        noop_btns = np.zeros(NUM_BUTTONS, dtype=np.float32)
        n_sub_16 = max(1, stepper.substeps_per_step // stride)
        last_rgb = reset_res.rgb
        status, message = "ready", ""
        total_reward = 0.0
        max_drift = 1.0

        try:
            for k in range(1, horizon + 1):
                if time.monotonic() > deadline:
                    raise _RolloutAbort(
                        "error",
                        f"Rollout deadline ({self.timeout_sec:.0f} s) reached at step {k - 1}.",
                    )
                ego_act = self._bot_act(bot, controller, last_rgb, deadline)
                view_actions: list[dict[str, Any]] = []
                for slot in view_slots:
                    if slot == player_id:
                        view_actions.append(ego_act)
                    else:
                        view_actions.append(
                            {
                                "delta_pitch": float(human["delta_pitch"][k - 1, slot]),
                                "delta_yaw": float(human["delta_yaw"][k - 1, slot]),
                                "buttons": human["buttons"][k - 1, slot],
                                "weapon_class": int(human["weapon_class"][k - 1, slot]),
                            }
                        )

                res = self._engine_step(engine, view_actions, deadline)
                if not res.is_finite:
                    raise _RolloutAbort(
                        "error", f"World engine produced non-finite latents at step {k}; stopped."
                    )
                last_rgb = res.rgb
                tel = res.telemetry

                # Enforce CS2 combat invariants: dead stay dead, HP is non-increasing.
                raw_alive = np.asarray(tel["alive"], dtype=bool).reshape(10) & prev_alive
                raw_hp = np.minimum(
                    np.asarray(tel["player_hp"], dtype=np.float32).reshape(10),
                    prev_hp,
                )
                alive, hp = stepper.sync_alive_and_combat(raw_alive, raw_hp, monotonic_combat=True)

                # 1. Controlled player moves strictly under CS2 ground/jump/map-collision physics.
                stepper.step_player_substeps(
                    player_id,
                    delta_pitch=float(ego_act["delta_pitch"]),
                    delta_yaw=float(ego_act["delta_yaw"]),
                    buttons=np.asarray(ego_act["buttons"], dtype=np.float32),
                    weapon_class=int(ego_act["weapon_class"]),
                )

                # 2. Other 9 players follow realistic CS2 human movement constrained by CS2 physics.
                for sub_i in range(stride):
                    s_idx = step + (k - 1) * stride + sub_i
                    for slot in range(10):
                        if slot == player_id:
                            continue
                        if s_idx < k_len:
                            dp_s = float(gt_16["delta_pitch"][s_idx, slot])
                            dy_s = float(gt_16["delta_yaw"][s_idx, slot])
                            btn_s = gt_16["buttons"][s_idx, slot].copy()
                            wc_s = int(gt_16["weapon_class"][s_idx, slot])
                            use_guided = (
                                not bool(kin["buttons_mutated"][slot])
                                and bool(kin["kinematic_real"][slot])
                                and (s_idx + 1 < k_len)
                                and bool(kin["alive"][s_idx, slot])
                                and bool(kin["alive"][s_idx + 1, slot])
                            )
                            guided_xy: np.ndarray | None = None
                            wid_override: int | None = None
                            if use_guided:
                                guided_xy = (
                                    kin["pos"][s_idx + 1, slot, :2] - stepper.positions[slot, :2]
                                ) * sample_hz
                                wid_override = int(kin["weapon_id"][s_idx + 1, slot])
                                # Preserve sub-16Hz scrollwheel jumps and crouch-jumps from the demo.
                                if (
                                    not bool(kin["grounded"][s_idx + 1, slot])
                                    and float(kin["vel"][s_idx + 1, slot, 2]) > 140.0
                                    and bool(stepper.grounded[slot])
                                ):
                                    btn_s[BUTTON_INDEX["jump"]] = 1.0
                                if float(kin["duck"][s_idx + 1, slot]) >= 0.4:
                                    btn_s[BUTTON_INDEX["duck"]] = 1.0
                            stepper.step_player_substeps(
                                slot,
                                delta_pitch=dp_s,
                                delta_yaw=dy_s,
                                buttons=btn_s,
                                weapon_class=wc_s,
                                weapon_id_override=wid_override,
                                num_substeps=n_sub_16,
                                guided_wish_xy=guided_xy,
                            )
                        else:
                            stepper.step_player_substeps(
                                slot,
                                delta_pitch=0.0,
                                delta_yaw=0.0,
                                buttons=noop_btns,
                                num_substeps=n_sub_16,
                            )

                pos = stepper.positions.copy()
                angles_pitch = stepper.pitch.copy()
                angles_yaw = stepper.yaw.copy()

                planted = bool(tel["bomb_planted"])
                raw_bomb_xyz = np.asarray(tel["bomb_coords"], dtype=np.float32).reshape(3)
                if planted:
                    if planted_coords is None:
                        cand_site = raw_bomb_xyz if np.linalg.norm(raw_bomb_xyz[:2]) < 5.0e5 else site
                        planted_coords = stepper.snap_point_to_floor(cand_site)
                    bomb_xyz = planted_coords.copy()
                else:
                    planted_coords = None
                    bomb_xyz = stepper.snap_point_to_floor(raw_bomb_xyz)

                # Feed grounded CS2 positions & eye heights back into the engine for step k + 1.
                sync_engine_slot_kinematics(
                    engine,
                    0,
                    stepper,
                    alive=alive,
                    hp=hp,
                    bomb_planted=planted,
                    bomb_coords=bomb_xyz,
                )

                grounded_tel = {
                    **tel,
                    "alive": alive,
                    "player_hp": hp,
                    "player_positions": pos,
                    "bomb_planted": planted,
                    "bomb_coords": bomb_xyz,
                    "is_ct": is_ct,
                }
                reward, terms = rewarder.compute(grounded_tel, step=k)
                total_reward += reward
                drift = float(res.latent_rms) / rms0 if rms0 > 0 else 1.0
                max_drift = max(max_drift, drift)

                for pid in np.nonzero(prev_alive & ~alive)[0].tolist():
                    events.append({"k": k, "type": "kill", "player_id": int(pid)})
                if planted and not prev_planted:
                    events.append(
                        {
                            "k": k,
                            "type": "plant",
                            "player_id": self._nearest(pos, alive, ~is_ct, bomb_xyz),
                        }
                    )
                elif prev_planted and not planted:
                    events.append(
                        {
                            "k": k,
                            "type": "defuse",
                            "player_id": self._nearest(pos, alive, is_ct, bomb_xyz),
                        }
                    )
                prev_alive = alive.copy()
                prev_hp = hp.copy()
                prev_planted = planted

                if planted:
                    bomb = {
                        "planted": True,
                        "x": _round_opt(bomb_xyz[0], 1),
                        "y": _round_opt(bomb_xyz[1], 1),
                        "z": _round_opt(bomb_xyz[2], 1),
                    }
                elif carrier_id is not None and alive[int(carrier_id)]:
                    cp = pos[int(carrier_id)]
                    bomb = {
                        "planted": False,
                        "x": _round_opt(cp[0], 1),
                        "y": _round_opt(cp[1], 1),
                        "z": _round_opt(cp[2], 1),
                    }
                else:
                    dp_xyz = (
                        stepper.snap_point_to_floor(
                            np.array([bomb0["x"], bomb0["y"], bomb0["z"] or 0.0], dtype=np.float32)
                        )
                        if bomb0["x"] is not None and bomb0["y"] is not None
                        else None
                    )
                    bomb = {
                        "planted": False,
                        "x": _round_opt(dp_xyz[0], 1) if dp_xyz is not None else bomb0["x"],
                        "y": _round_opt(dp_xyz[1], 1) if dp_xyz is not None else bomb0["y"],
                        "z": _round_opt(dp_xyz[2], 1) if dp_xyz is not None else bomb0["z"],
                    }

                frames.append(
                    {
                        "k": k,
                        "replay_step": step + k * stride,
                        "t_sec": round(k / STEP_HZ, 3),
                        "players": [
                            {
                                "player_id": int(p["id"]),
                                "team": p["team"],
                                "x": _round_opt(pos[int(p["id"]), 0], 1),
                                "y": _round_opt(pos[int(p["id"]), 1], 1),
                                "z": _round_opt(pos[int(p["id"]), 2], 1),
                                "yaw": _round_opt(angles_yaw[int(p["id"])], 1),
                                "pitch": _round_opt(angles_pitch[int(p["id"])], 1),
                                "hp": int(round(float(hp[int(p["id"])])))
                                if alive[int(p["id"])]
                                else 0,
                                "alive": bool(alive[int(p["id"])]),
                                "controlled": int(p["id"]) == player_id,
                            }
                            for p in players0
                        ],
                        "bomb": bomb,
                        "reward": round(float(reward), 4),
                        "reward_terms": {name: round(float(v), 4) for name, v in terms.items()},
                        "latent_rms": _round_opt(res.latent_rms, 4),
                        "drift": _round_opt(drift, 4),
                        "is_finite": True,
                    }
                )
        except _RolloutAbort as exc:
            status, message = exc.status, exc.message
        except Exception as exc:
            logger.exception("Dreamed rollout failed")
            status, message = "error", f"Rollout failed: {type(exc).__name__}: {exc}"
        finally:
            engine.close()

        seconds = round(time.monotonic() - t_start, 3)
        last_players = frames[-1]["players"]
        final_alive = {
            "CT": sum(1 for p in last_players if p["alive"] and p["team"] == "CT"),
            "T": sum(1 for p in last_players if p["alive"] and p["team"] == "T"),
        }
        if status == "ready":
            message = (
                f"Dreamed {len(frames) - 1} steps ({(len(frames) - 1) / STEP_HZ:.1f} s) with the {self.backend} engine; "
                f"player {player_id} driven by {controller}, others follow grounded CS2 human trajectories."
            )
        return {
            **base,
            "status": status,
            "replay_step_stride": stride,
            "n_steps": len(frames),
            "frames": frames,
            "events": events,
            "summary": {
                "backend": self.backend,
                "controller": controller,
                "seconds": seconds,
                "total_reward": round(total_reward, 4),
                "final_alive": final_alive,
                "max_drift": round(max_drift, 4),
                "observation": observation,
            },
            "message": message,
        }

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _plant_site(er: Any, bomb0: Mapping[str, Any]) -> np.ndarray:
        """Bomb coords for the engine: planted position, else this round's actual plant spot (if any)."""
        if bomb0["planted"] and bomb0["x"] is not None:
            return np.array([bomb0["x"], bomb0["y"], bomb0["z"] or 0.0], dtype=np.float32)
        ev = getattr(er, "events_df", None)
        if ev is not None and not ev.empty and "event" in ev.columns:
            plants = ev[ev["event"] == "bomb_planted"]
            if not plants.empty and {"event_x", "event_y"}.issubset(plants.columns):
                row = plants.iloc[0]
                if pd.notna(row["event_x"]) and pd.notna(row["event_y"]):
                    bx, by = float(row["event_x"]), float(row["event_y"])
                    bz = (
                        float(row["event_z"])
                        if "event_z" in plants.columns and pd.notna(row["event_z"])
                        else 0.0
                    )
                    if math.isfinite(bx) and math.isfinite(by):
                        return np.array([bx, by, bz], dtype=np.float32)
        return _FAR_SITE.copy()

    @staticmethod
    def _nearest(
        pos: np.ndarray, alive: np.ndarray, team_mask: np.ndarray, target: np.ndarray
    ) -> int | None:
        cand = np.nonzero(alive & team_mask)[0]
        if cand.size == 0:
            return None
        d = np.linalg.norm(pos[cand, :2] - target[None, :2], axis=1)
        return int(cand[int(np.argmin(d))])

    def _make_bot(self, controller: str, seed: int) -> Any:
        if controller == "noop":
            return NoopBot(action_mode="continuous")
        if controller == "random":
            return RandomBot(action_mode="continuous", seed=seed)
        assert self.policy is not None
        return Stage2PolicyBot(self.policy, action_mode="continuous")

    def _bot_act(
        self, bot: Any, controller: str, rgb: np.ndarray | None, deadline: float
    ) -> dict[str, Any]:
        obs = {"rgb": rgb}
        if controller != "stage2_bot":
            act = bot.act(obs, {})
        else:
            if rgb is None:
                raise _RolloutAbort(
                    "error", "The world engine produced no RGB frame for the Stage 2 policy."
                )
            with self._gpu(deadline, "Stage 2 policy"):
                act = bot.act(obs, {})
            # The Stage 2b policy is trained on 16 Hz replay steps; one 8 Hz engine step spans two.
            act = {
                **act,
                "delta_pitch": 2.0 * float(act["delta_pitch"]),
                "delta_yaw": 2.0 * float(act["delta_yaw"]),
            }
        return act

    def _engine_step(
        self, engine: Any, view_actions: list[dict[str, Any]], deadline: float
    ) -> EngineStepResult:
        if self.backend == "mock":
            return engine.step(view_actions)
        with self._gpu(deadline, "world model"):
            return engine.step(view_actions)

    def _make_engine(
        self,
        *,
        controller: str,
        player_id: int,
        ego_team: str,
        seed: int,
        telemetry0: dict[str, Any],
        match_id: str,
        round_idx: int,
        branch_tick: int,
        deadline: float,
    ) -> tuple[MockWorldEngine | FactDiTWorldEngine, EngineStepResult, str]:
        needs_rgb = controller == "stage2_bot"
        obs_cfg = ObservationConfig(mode="rgb+telemetry" if needs_rgb else "latent")
        if self.backend == "mock":
            cfg = DreamedEnvConfig(
                scenario=ScenarioConfig(
                    ego_slot=player_id, ego_team=ego_team, num_views=10, step_hz=STEP_HZ
                ),
                engine=EngineConfig(backend="mock", device="cpu", decode_rgb=needs_rgb),
                observation=obs_cfg,
            )
            engine = MockWorldEngine(cfg)
            res = engine.reset(seed=seed, context=telemetry0)
            observation = "mock_synthetic_rgb" if needs_rgb else "none"
            return engine, res, observation

        ctx, reason = self.latents.find_context(
            match_id,
            round_idx,
            branch_tick,
            context_frames=self.context_frames,
            tick_tolerance=2 * 64 // STEP_HZ,
        )
        if ctx is None:
            raise _RolloutAbort("unavailable", reason)
        ctx["is_ct"] = telemetry0["is_ct"]
        n_views = int(ctx["latents"].shape[0])
        cfg = DreamedEnvConfig(
            scenario=ScenarioConfig(
                ego_slot=player_id,
                ego_team=ego_team,
                num_views=max(1, min(10, n_views)),
                step_hz=STEP_HZ,
                context_frames=self.context_frames,
            ),
            engine=EngineConfig(
                backend="factdit",
                device=str(self.world_device),
                vae_backend="mock",
                decode_rgb=needs_rgb,
            ),
            observation=obs_cfg,
        )
        with self._gpu(deadline, "world model reset"):
            engine = FactDiTWorldEngine(cfg, model=self.world_model, vae=self.vae)
            res = engine.reset(seed=seed, context=ctx)
        return engine, res, "engine_rgb" if needs_rgb else "none"


__all__ = ["CONTROLLERS", "DreamedRolloutProvider", "LocalLatentContextIndex"]
