"""Parallel vectorized live CS2 environment manager with non-blocking auto-resets."""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Any

from cs2rl.data.parquet_trajectory import NormStats
from cs2rl.live.live_env import LiveCS2Env, LiveCS2EnvConfig
from cs2rl.live.x11_bridge import X11BridgeConfig, X11ClientBridge
from cs2rl.models.action_space import ActionSpace

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LiveWorkerSpec:
    """Endpoint and X11 display specification for one headless CS2 worker."""

    worker_id: int
    server_url: str
    display: str
    xauthority: str | None = None
    window_title_substr: str = "Counter-Strike 2"
    game_server_port: int | None = None
    client_vcon_port: int | None = None


def default_worker_specs(
    num_workers: int,
    *,
    base_bridge_port: int = 27099,
    base_display_num: int = 10,
    xauthority: str | None = None,
    base_game_server_port: int = 27015,
    base_client_vcon_port: int = 29000,
) -> list[LiveWorkerSpec]:
    """Build standard headless `Xvfb :10..` + bridge `:27099..` worker specs.

    Game-server and client-vcon ports follow `scripts/launch_live_fleet.sh` defaults.
    """
    # CS2RL_SKIP_WORKERS="1,5": leave those worker indices out (a client that will not join) and
    # take the next healthy ones instead, so num_workers still counts live workers.
    skip = {int(x) for x in os.environ.get("CS2RL_SKIP_WORKERS", "").split(",") if x.strip()}
    indices = [i for i in range(int(num_workers) + len(skip)) if i not in skip][: int(num_workers)]
    return [
        LiveWorkerSpec(
            worker_id=i,
            server_url=f"http://127.0.0.1:{base_bridge_port + i}",
            display=f":{base_display_num + i}",
            xauthority=xauthority,
            game_server_port=base_game_server_port + i,
            client_vcon_port=base_client_vcon_port + i,
        )
        for i in indices
    ]


class VectorizedLiveCS2Env:
    """Runs N live CS2 environments concurrently with shared wall-clock pacing and async resets."""

    def __init__(
        self,
        envs: Sequence[LiveCS2Env],
        *,
        step_hz: float = 16.0,
        host_timescale: float = 1.0,
        pace_realtime: bool = True,
    ) -> None:
        if not envs:
            raise ValueError("VectorizedLiveCS2Env requires at least one LiveCS2Env")
        self.envs: list[LiveCS2Env] = list(envs)
        self.num_envs = len(self.envs)
        self.step_hz = float(step_hz)
        self.host_timescale = float(host_timescale)
        self.pace_realtime = bool(pace_realtime)

        wall_hz = max(1e-3, self.step_hz * max(0.25, self.host_timescale))
        self._step_dt = 1.0 / wall_hz
        self._next_deadline: float | None = None

        self._step_pool = ThreadPoolExecutor(
            max_workers=self.num_envs, thread_name_prefix="cs2-step"
        )
        self._reset_pool = ThreadPoolExecutor(
            max_workers=self.num_envs, thread_name_prefix="cs2-reset"
        )
        self._pending_resets: dict[int, Future[tuple[dict[str, Any], dict[str, Any]]]] = {}
        self._obs: list[dict[str, Any] | None] = [None] * self.num_envs
        self._episode_start: list[bool] = [True] * self.num_envs

    @classmethod
    def from_worker_specs(
        cls,
        specs: Sequence[LiveWorkerSpec],
        *,
        env_cfg_template: LiveCS2EnvConfig,
        bridge_cfg_template: X11BridgeConfig,
        norm_stats: NormStats | None = None,
        action_space: ActionSpace | None = None,
    ) -> VectorizedLiveCS2Env:
        envs: list[LiveCS2Env] = []
        for idx, sp in enumerate(specs):
            w_env_cfg = replace(
                env_cfg_template,
                server_url=sp.server_url,
                game_server_port=sp.game_server_port,
                client_vcon_port=sp.client_vcon_port,
                pace_realtime=False,  # Vectorized wrapper handles synchronized pacing.
                scenario_seed=env_cfg_template.scenario_seed + idx * 97,
            )
            w_bridge_cfg = replace(
                bridge_cfg_template,
                display=sp.display,
                xauthority=sp.xauthority,
                window_title_substr=sp.window_title_substr,
            )
            bridge = X11ClientBridge(w_bridge_cfg)
            env = LiveCS2Env(
                w_env_cfg,
                client_bridge=bridge,
                norm_stats=norm_stats,
                action_space=action_space,
            )
            # Stagger round-robin scenario cursor across workers for instant scenario diversity.
            if env.scenario_bank is not None and len(env.scenario_bank) > 0:
                env.scenario_bank._cursor = idx % len(env.scenario_bank)
            envs.append(env)

        return cls(
            envs,
            step_hz=env_cfg_template.step_hz,
            host_timescale=env_cfg_template.host_timescale,
            pace_realtime=env_cfg_template.pace_realtime,
        )

    def set_norm_stats(self, norm_stats: NormStats | None) -> None:
        for env in self.envs:
            env.norm_stats = norm_stats

    def set_action_space(self, action_space: ActionSpace) -> None:
        for env in self.envs:
            env.action_space = action_space

    def reset_all(
        self, options_per_env: Sequence[Mapping[str, Any] | None] | None = None
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Reset every worker in parallel and wait for all workers to become live."""
        self._drain_pending_resets(wait=True)
        opts = (
            list(options_per_env)
            if options_per_env is not None
            else [None for _ in range(self.num_envs)]
        )
        futs = [
            self._reset_pool.submit(self.envs[i].reset, options=opts[i])
            for i in range(self.num_envs)
        ]
        obs_list: list[dict[str, Any]] = []
        info_list: list[dict[str, Any]] = []
        for i, fut in enumerate(futs):
            obs, info = fut.result()
            self._obs[i] = obs
            self._episode_start[i] = True
            obs_list.append(obs)
            info_list.append(info)
        self._next_deadline = time.perf_counter() + self._step_dt
        return obs_list, info_list

    def _drain_pending_resets(self, *, wait: bool = False) -> None:
        for idx in list(self._pending_resets.keys()):
            fut = self._pending_resets[idx]
            if wait or fut.done():
                del self._pending_resets[idx]
                obs, _ = fut.result()
                self._obs[idx] = obs
                self._episode_start[idx] = True

    def ready_indices(self) -> list[int]:
        """Return indices of workers currently live (not mid-reset); blocks only if all are resetting."""
        self._drain_pending_resets(wait=False)
        ready = [i for i in range(self.num_envs) if i not in self._pending_resets and self._obs[i] is not None]
        while not ready and self._pending_resets:
            time.sleep(0.01)
            self._drain_pending_resets(wait=False)
            ready = [
                i
                for i in range(self.num_envs)
                if i not in self._pending_resets and self._obs[i] is not None
            ]
        return ready

    def current_obs(self, idx: int) -> dict[str, Any]:
        obs = self._obs[idx]
        if obs is None:
            raise RuntimeError(f"Worker {idx} has no active observation")
        return obs

    def is_episode_start(self, idx: int) -> bool:
        return self._episode_start[idx]

    def step_active(
        self,
        active_indices: Sequence[int],
        actions: Sequence[Mapping[str, Any]],
    ) -> list[tuple[int, dict[str, Any], float, bool, bool, dict[str, Any]]]:
        """Apply actions across `active_indices` in parallel, pace once, then capture concurrently."""
        t0 = time.perf_counter()
        if len(active_indices) != len(actions):
            raise ValueError("active_indices and actions must have equal length")

        # 1. Inject actions concurrently across all active X11 displays.
        apply_futs = [
            self._step_pool.submit(self.envs[idx].apply_action_only, act)
            for idx, act in zip(active_indices, actions, strict=True)
        ]
        for f in apply_futs:
            f.result()

        # 2. Single synchronized wall-clock pace across all workers.
        if self.pace_realtime and self._next_deadline is not None:
            rem = self._next_deadline - time.perf_counter()
            if rem > 0.0005:
                time.sleep(rem)
            self._next_deadline = max(self._next_deadline + self._step_dt, time.perf_counter())

        # 3. Capture MIT-SHM RGB + server state concurrently across all active workers.
        obs_futs = [
            (idx, self._step_pool.submit(self.envs[idx].observe_after_action, t0))
            for idx in active_indices
        ]
        results: list[tuple[int, dict[str, Any], float, bool, bool, dict[str, Any]]] = []
        for idx, fut in obs_futs:
            next_obs, reward, terminated, truncated, info = fut.result()
            done = bool(terminated or truncated)
            results.append((idx, next_obs, reward, terminated, truncated, info))
            if done:
                # Immediately kick off non-blocking background reset so other workers keep stepping!
                self._obs[idx] = None
                self._episode_start[idx] = True
                self._pending_resets[idx] = self._reset_pool.submit(self.envs[idx].reset)
            else:
                self._obs[idx] = next_obs
                self._episode_start[idx] = False

        return results

    def close(self) -> None:
        self._drain_pending_resets(wait=False)
        for env in self.envs:
            try:
                env.close()
            except Exception:
                pass
        self._step_pool.shutdown(wait=False)
        self._reset_pool.shutdown(wait=False)
