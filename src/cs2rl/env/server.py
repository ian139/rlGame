"""Stage 4d Hosted Evaluation Worker HTTP/JSON API for `DreamedCS2Env`.

Uses Python's standard library `ThreadingHTTPServer` (matching `cs2rl.eval.sandbox`)
with no additional runtime dependencies. Enforces `max_concurrent_sessions`,
per-session `max_episode_steps`, and idle session eviction.

Endpoints:
- `GET /health`
- `POST /v1/sessions`
- `POST /v1/sessions/{id}/step`
- `GET /v1/sessions/{id}/replay`
- `DELETE /v1/sessions/{id}`
"""

from __future__ import annotations

import base64
import dataclasses
import gzip
import json
import logging
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import unquote, urlparse

import numpy as np

from cs2rl.env.config import (
    MAX_EPISODE_STEPS_LIMIT,
    VALID_ACTION_MODES,
    VALID_OBSERVATION_MODES,
    VALID_TEAMS,
    DreamedEnvConfig,
    EngineConfig,
)
from cs2rl.env.dreamed_env import DreamedCS2Env
from cs2rl.env.replay_export import DreamedEpisodeRecorder, sanitize_json

logger = logging.getLogger(__name__)

_DEFAULT_MAX_POST_BYTES: int = 256 * 1024


class SessionNotFoundError(KeyError):
    """Raised when a requested session ID does not exist or was evicted."""


class SessionCapacityError(RuntimeError):
    """Raised when creating a session would exceed `max_concurrent_sessions`."""


class SessionEndedError(RuntimeError):
    """Raised when attempting to step an episode that has already terminated or truncated."""


class SessionValidationError(ValueError):
    """Raised when a client request contains invalid session or action parameters."""


def _default_worker_env_config() -> DreamedEnvConfig:
    return DreamedEnvConfig(
        engine=EngineConfig(backend="mock", vae_backend="mock", device="cpu"),
    )


@dataclass(frozen=True)
class EnvWorkerConfig:
    """Server-wide configuration and resource limits for `EnvSessionManager`."""

    base_env_config: DreamedEnvConfig = field(default_factory=_default_worker_env_config)
    max_concurrent_sessions: int = 4
    session_ttl_sec: float = 300.0
    max_episode_steps: int = MAX_EPISODE_STEPS_LIMIT
    max_post_bytes: int = _DEFAULT_MAX_POST_BYTES
    allow_unsafe_pickle: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "max_concurrent_sessions", int(self.max_concurrent_sessions))
        if self.max_concurrent_sessions < 1:
            raise ValueError(
                f"max_concurrent_sessions must be >= 1, got {self.max_concurrent_sessions}"
            )
        object.__setattr__(self, "session_ttl_sec", float(self.session_ttl_sec))
        if self.session_ttl_sec <= 0.0:
            raise ValueError(f"session_ttl_sec must be > 0, got {self.session_ttl_sec}")

        object.__setattr__(self, "max_episode_steps", int(self.max_episode_steps))
        if not (1 <= self.max_episode_steps <= MAX_EPISODE_STEPS_LIMIT):
            raise ValueError(
                f"max_episode_steps must be in [1, {MAX_EPISODE_STEPS_LIMIT}], "
                f"got {self.max_episode_steps}"
            )

        object.__setattr__(self, "max_post_bytes", int(self.max_post_bytes))
        if self.max_post_bytes < 1024:
            raise ValueError(f"max_post_bytes must be >= 1024, got {self.max_post_bytes}")


def _encode_rgb_b64(rgb: np.ndarray) -> str:
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    return base64.b64encode(arr.tobytes()).decode("ascii")


def serialize_observation(
    obs: Any,
    *,
    obs_mode: str,
    include_rgb: bool = False,
    include_latent: bool = False,
) -> dict[str, Any]:
    """Convert a `DreamedCS2Env` observation into a compact, strict JSON-serializable dict."""
    mode = str(obs_mode).strip().lower()
    if mode == "rgb":
        arr = np.asarray(obs, dtype=np.uint8)
        return {
            "mode": "rgb",
            "rgb_b64": _encode_rgb_b64(arr),
            "rgb_shape": [int(d) for d in arr.shape],
            "rgb_dtype": "uint8",
        }
    if mode == "latent":
        arr = np.asarray(obs, dtype=np.float32)
        return {
            "mode": "latent",
            "latent": sanitize_json(arr),
            "latent_shape": [int(d) for d in arr.shape],
            "latent_dtype": "float32",
        }
    if mode == "rgb+telemetry":
        if not isinstance(obs, Mapping):
            raise TypeError(f"Expected dict observation for 'rgb+telemetry', got {type(obs).__name__}")
        out: dict[str, Any] = {
            "mode": "rgb+telemetry",
            "alive": sanitize_json(obs["alive"]),
            "player_positions": sanitize_json(obs["player_positions"]),
            "player_hp": sanitize_json(obs["player_hp"]),
            "bomb_planted": bool(obs["bomb_planted"]),
            "bomb_coords": sanitize_json(obs["bomb_coords"]),
            "step": int(obs["step"]),
            "ego_slot": int(obs["ego_slot"]),
            "map_name": str(obs["map_name"]),
        }
        if "rgb" in obs and obs["rgb"] is not None:
            rgb_arr = np.asarray(obs["rgb"], dtype=np.uint8)
            out["rgb_shape"] = [int(d) for d in rgb_arr.shape]
            if include_rgb:
                out["rgb_b64"] = _encode_rgb_b64(rgb_arr)
                out["rgb_dtype"] = "uint8"
        if "latent" in obs and obs["latent"] is not None:
            lat_arr = np.asarray(obs["latent"], dtype=np.float32)
            out["latent_shape"] = [int(d) for d in lat_arr.shape]
            if include_latent:
                out["latent"] = sanitize_json(lat_arr)
                out["latent_dtype"] = "float32"
        return out
    raise ValueError(f"Unsupported observation mode: {obs_mode!r}")


def serialize_info(info: Mapping[str, Any]) -> dict[str, Any]:
    """Convert `DreamedCS2Env` info dict into strict JSON, dropping non-essential bulk keys."""
    skip_keys = {"replay_actions", "replay_action"}
    filtered = {k: v for k, v in info.items() if k not in skip_keys}
    return sanitize_json(filtered)


@dataclass
class _ManagedSession:
    session_id: str
    env: DreamedCS2Env
    recorder: DreamedEpisodeRecorder
    created_mono: float
    last_active_mono: float
    ttl_sec: float
    include_rgb: bool
    include_latent: bool
    done: bool = False
    closed: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)


class EnvSessionManager:
    """Thread-safe lifecycle manager for active `DreamedCS2Env` HTTP worker sessions."""

    def __init__(
        self,
        config: EnvWorkerConfig | None = None,
        *,
        env_factory: Callable[[DreamedEnvConfig], DreamedCS2Env] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config or EnvWorkerConfig()
        self._env_factory = env_factory or (
            lambda cfg: DreamedCS2Env(
                cfg,
                allow_unsafe_pickle=self.config.allow_unsafe_pickle,
            )
        )
        self._clock = clock
        self._lock = threading.Lock()
        self._sessions: dict[str, _ManagedSession] = {}

    def _evict_expired_locked(self, now: float) -> list[_ManagedSession]:
        expired: list[_ManagedSession] = []
        for sid, sess in list(self._sessions.items()):
            if (now - sess.last_active_mono) >= sess.ttl_sec:
                expired.append(self._sessions.pop(sid))
        return expired

    @staticmethod
    def _close_sessions(sessions: list[_ManagedSession]) -> None:
        for sess in sessions:
            with sess.lock:
                if not sess.closed:
                    try:
                        sess.env.close()
                    except Exception:  # pragma: no cover - defensive cleanup
                        logger.exception("Error closing session %s", sess.session_id)
                    sess.closed = True

    def evict_idle_sessions(self) -> int:
        """Evict all sessions whose idle time exceeds their TTL; returns evicted count."""
        now = float(self._clock())
        with self._lock:
            expired = self._evict_expired_locked(now)
        self._close_sessions(expired)
        return len(expired)

    def health(self) -> dict[str, Any]:
        """Return worker backend, active session count, capacity, and device."""
        self.evict_idle_sessions()
        with self._lock:
            active_count = len(self._sessions)
        eng = self.config.base_env_config.engine
        effective_device = eng.device if eng.backend == "factdit" else "cpu"
        return {
            "status": "ok",
            "backend": eng.backend,
            "device": effective_device,
            "active_sessions": active_count,
            "max_concurrent_sessions": self.config.max_concurrent_sessions,
            "session_ttl_sec": self.config.session_ttl_sec,
            "max_episode_steps": self.config.max_episode_steps,
        }

    def _build_session_env_config(
        self,
        params: Mapping[str, Any],
    ) -> tuple[DreamedEnvConfig, str | None, float]:
        base = self.config.base_env_config
        scenario = base.scenario
        engine = base.engine
        observation = base.observation
        action = base.action
        reward = base.reward

        # Map selection
        raw_map = params.get("map_name") if params.get("map_name") is not None else params.get("map")
        requested_map: str | None = None
        if raw_map is not None:
            requested_map = str(raw_map).strip()
            if not requested_map:
                raise SessionValidationError("map must be a non-empty string")
            if requested_map not in scenario.maps:
                scenario = dataclasses.replace(scenario, maps=(*scenario.maps, requested_map))

        # Horizon / max_episode_steps
        raw_steps = (
            params.get("max_episode_steps")
            if params.get("max_episode_steps") is not None
            else params.get("horizon")
        )
        eff_max_steps = min(scenario.max_episode_steps, self.config.max_episode_steps)
        if raw_steps is not None:
            try:
                req_steps = int(raw_steps)
            except (TypeError, ValueError) as exc:
                raise SessionValidationError(f"Invalid max_episode_steps: {raw_steps!r}") from exc
            if req_steps < 1 or req_steps > self.config.max_episode_steps:
                raise SessionValidationError(
                    f"max_episode_steps must be in [1, {self.config.max_episode_steps}], got {req_steps}"
                )
            eff_max_steps = req_steps
        scenario = dataclasses.replace(scenario, max_episode_steps=eff_max_steps)

        if params.get("ego_slot") is not None:
            try:
                ego_slot = int(params["ego_slot"])
            except (TypeError, ValueError) as exc:
                raise SessionValidationError(f"Invalid ego_slot: {params['ego_slot']!r}") from exc
            if not (0 <= ego_slot < 10):
                raise SessionValidationError(f"ego_slot must be in [0, 9], got {ego_slot}")
            scenario = dataclasses.replace(scenario, ego_slot=ego_slot)

        if params.get("ego_team") is not None:
            team = str(params["ego_team"]).strip().upper()
            if team not in VALID_TEAMS:
                raise SessionValidationError(
                    f"ego_team must be one of {sorted(VALID_TEAMS)}, got {params['ego_team']!r}"
                )
            scenario = dataclasses.replace(scenario, ego_team=team)

        if params.get("observation_mode") is not None:
            obs_mode = str(params["observation_mode"]).strip().lower()
            if obs_mode not in VALID_OBSERVATION_MODES:
                raise SessionValidationError(
                    f"observation_mode must be one of {sorted(VALID_OBSERVATION_MODES)}, "
                    f"got {params['observation_mode']!r}"
                )
            observation = dataclasses.replace(observation, mode=obs_mode)
            if obs_mode == "latent":
                engine = dataclasses.replace(engine, decode_rgb=False)
            elif not engine.decode_rgb:
                engine = dataclasses.replace(engine, decode_rgb=True)

        if params.get("action_mode") is not None:
            act_mode = str(params["action_mode"]).strip().lower()
            if act_mode not in VALID_ACTION_MODES:
                raise SessionValidationError(
                    f"action_mode must be one of {sorted(VALID_ACTION_MODES)}, "
                    f"got {params['action_mode']!r}"
                )
            action = dataclasses.replace(action, mode=act_mode)

        raw_ttl = (
            params.get("ttl_sec")
            if params.get("ttl_sec") is not None
            else params.get("idle_ttl_sec")
        )
        eff_ttl = self.config.session_ttl_sec
        if raw_ttl is not None:
            try:
                req_ttl = float(raw_ttl)
            except (TypeError, ValueError) as exc:
                raise SessionValidationError(f"Invalid ttl_sec: {raw_ttl!r}") from exc
            if req_ttl <= 0.0 or req_ttl > self.config.session_ttl_sec:
                raise SessionValidationError(
                    f"ttl_sec must be in (0, {self.config.session_ttl_sec}], got {req_ttl}"
                )
            eff_ttl = req_ttl

        try:
            env_cfg = DreamedEnvConfig(
                scenario=scenario,
                engine=engine,
                observation=observation,
                action=action,
                reward=reward,
            )
        except ValueError as exc:
            raise SessionValidationError(str(exc)) from exc

        return env_cfg, requested_map, eff_ttl

    def create_session(self, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Create and reset a new seeded `DreamedCS2Env` session."""
        req = dict(params or {})
        env_cfg, requested_map, eff_ttl = self._build_session_env_config(req)

        seed_val: int | None = None
        if req.get("seed") is not None:
            try:
                seed_val = int(req["seed"])
            except (TypeError, ValueError) as exc:
                raise SessionValidationError(f"Invalid seed: {req['seed']!r}") from exc

        include_rgb = bool(req.get("include_rgb", env_cfg.observation.mode == "rgb"))
        include_latent = bool(req.get("include_latent", env_cfg.observation.mode == "latent"))

        reset_options: dict[str, Any] = {}
        if requested_map is not None:
            reset_options["map_name"] = requested_map
        if isinstance(req.get("context"), Mapping):
            reset_options["context"] = dict(req["context"])

        # Evict expired sessions and check capacity before instantiating a new env.
        now = float(self._clock())
        with self._lock:
            expired = self._evict_expired_locked(now)
            if len(self._sessions) >= self.config.max_concurrent_sessions:
                has_capacity = False
            else:
                has_capacity = True
        self._close_sessions(expired)

        if not has_capacity:
            raise SessionCapacityError(
                f"Maximum concurrent sessions ({self.config.max_concurrent_sessions}) reached"
            )

        env = self._env_factory(env_cfg)
        try:
            obs, info = env.reset(seed=seed_val, options=reset_options or None)
        except Exception:
            env.close()
            raise

        session_id = uuid.uuid4().hex
        recorder = DreamedEpisodeRecorder(
            session_id=session_id,
            step_hz=env_cfg.scenario.step_hz,
            backend=env_cfg.engine.backend,
            action_mode=env_cfg.action.mode,
            observation_mode=env_cfg.observation.mode,
        )
        recorder.record_reset(info)

        now_after = float(self._clock())
        managed = _ManagedSession(
            session_id=session_id,
            env=env,
            recorder=recorder,
            created_mono=now_after,
            last_active_mono=now_after,
            ttl_sec=eff_ttl,
            include_rgb=include_rgb,
            include_latent=include_latent,
        )

        # Re-check capacity atomically under lock to prevent concurrent races.
        with self._lock:
            expired2 = self._evict_expired_locked(now_after)
            if len(self._sessions) >= self.config.max_concurrent_sessions:
                inserted = False
            else:
                self._sessions[session_id] = managed
                inserted = True
        self._close_sessions(expired2)

        if not inserted:
            env.close()
            raise SessionCapacityError(
                f"Maximum concurrent sessions ({self.config.max_concurrent_sessions}) reached"
            )

        eff_device = env_cfg.engine.device if env_cfg.engine.backend == "factdit" else "cpu"
        return {
            "session_id": session_id,
            "step": 0,
            "done": False,
            "config": {
                "map": str(info["map_name"]),
                "seed": int(info["seed"]),
                "max_episode_steps": env_cfg.scenario.max_episode_steps,
                "step_hz": env_cfg.scenario.step_hz,
                "observation_mode": env_cfg.observation.mode,
                "action_mode": env_cfg.action.mode,
                "backend": env_cfg.engine.backend,
                "device": eff_device,
                "ego_slot": int(info["ego_slot"]),
                "ego_team": str(info["ego_team"]),
                "ttl_sec": eff_ttl,
            },
            "observation": serialize_observation(
                obs,
                obs_mode=env_cfg.observation.mode,
                include_rgb=include_rgb,
                include_latent=include_latent,
            ),
            "info": serialize_info(info),
        }

    def _get_active_session(self, session_id: str) -> _ManagedSession:
        now = float(self._clock())
        with self._lock:
            expired = self._evict_expired_locked(now)
            sess = self._sessions.get(session_id)
        self._close_sessions(expired)
        if sess is None:
            raise SessionNotFoundError(f"Unknown or expired session: {session_id!r}")
        return sess

    def step_session(self, session_id: str, action: Mapping[str, Any]) -> dict[str, Any]:
        """Execute one action step on an active session."""
        if not isinstance(action, Mapping):
            raise SessionValidationError("Action payload must be a JSON object")

        sess = self._get_active_session(session_id)
        with sess.lock:
            if sess.closed:
                raise SessionNotFoundError(f"Session {session_id!r} is closed")
            if sess.done:
                raise SessionEndedError(
                    f"Session {session_id!r} episode has already ended; delete or create a new session"
                )
            try:
                obs, reward, terminated, truncated, info = sess.env.step(action)
            except (ValueError, KeyError, TypeError) as exc:
                raise SessionValidationError(f"Invalid action: {exc}") from exc

            sess.recorder.record_step(action, reward, terminated, truncated, info)
            sess.done = bool(terminated or truncated)
            sess.last_active_mono = float(self._clock())

            obs_mode = sess.env.config.observation.mode
            return {
                "session_id": session_id,
                "step": int(info["step"]),
                "observation": serialize_observation(
                    obs,
                    obs_mode=obs_mode,
                    include_rgb=sess.include_rgb,
                    include_latent=sess.include_latent,
                ),
                "reward": float(reward),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "done": bool(sess.done),
                "info": serialize_info(info),
            }

    def export_replay(self, session_id: str) -> dict[str, Any]:
        """Export the session's recorded episode in Stage 1.5 viewer-compatible JSON format."""
        sess = self._get_active_session(session_id)
        with sess.lock:
            if sess.closed:
                raise SessionNotFoundError(f"Session {session_id!r} is closed")
            sess.last_active_mono = float(self._clock())
            return sess.recorder.export_round_payload()

    def delete_session(self, session_id: str) -> dict[str, Any]:
        """Close and free an active session."""
        now = float(self._clock())
        with self._lock:
            expired = self._evict_expired_locked(now)
            sess = self._sessions.pop(session_id, None)
        self._close_sessions(expired)
        if sess is None:
            raise SessionNotFoundError(f"Unknown or expired session: {session_id!r}")
        self._close_sessions([sess])
        return {"session_id": session_id, "closed": True}

    def close_all(self) -> int:
        """Close and remove all active sessions (used on server shutdown)."""
        with self._lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()
        self._close_sessions(sessions)
        return len(sessions)


class EnvWorkerHTTPServer(ThreadingHTTPServer):
    """Threaded HTTP/JSON worker server carrying an `EnvSessionManager`."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        manager: EnvSessionManager,
    ) -> None:
        self.manager = manager
        super().__init__(server_address, _EnvWorkerRequestHandler)

    def server_close(self) -> None:
        try:
            self.manager.close_all()
        finally:
            super().server_close()


class _EnvWorkerRequestHandler(BaseHTTPRequestHandler):
    server: EnvWorkerHTTPServer
    timeout = 30

    def log_message(self, format: str, *args: Any) -> None:
        logger.debug("EnvWorker HTTP %s - " + format, self.address_string(), *args)

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        raw = json.dumps(
            sanitize_json(payload),
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
        accept_enc = self.headers.get("Accept-Encoding", "")
        use_gzip = "gzip" in accept_enc and len(raw) >= 1024
        body = gzip.compress(raw, compresslevel=4) if use_gzip else raw
        self.send_response(int(status))
        self.send_header("Content-Type", "application/json; charset=utf-8")
        if use_gzip:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise SessionValidationError(f"Invalid Content-Length: {raw_len!r}") from exc
        if length < 0:
            raise SessionValidationError(f"Negative Content-Length: {length}")
        max_bytes = self.server.manager.config.max_post_bytes
        if length > max_bytes:
            raise SessionValidationError(f"Request body exceeds {max_bytes} bytes")
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SessionValidationError(f"Malformed JSON body: {exc}") from exc
        if not isinstance(parsed, dict):
            raise SessionValidationError("JSON body must be an object")
        return parsed

    def _handle_exception(self, exc: Exception, method: str) -> None:
        if isinstance(exc, SessionNotFoundError):
            self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
        elif isinstance(exc, SessionCapacityError):
            self._send_json(HTTPStatus.TOO_MANY_REQUESTS, {"error": str(exc)})
        elif isinstance(exc, SessionEndedError):
            self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
        elif isinstance(exc, SessionValidationError):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        else:  # pragma: no cover - defensive HTTP error boundary
            logger.exception("Unhandled error serving %s %s", method, self.path)
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        parts = [unquote(p) for p in path.split("/") if p]
        mgr = self.server.manager

        try:
            if path == "/health":
                self._send_json(HTTPStatus.OK, mgr.health())
                return

            if (
                len(parts) == 4
                and parts[0] == "v1"
                and parts[1] == "sessions"
                and parts[3] == "replay"
            ):
                payload = mgr.export_replay(parts[2])
                self._send_json(HTTPStatus.OK, payload)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {path}"})
        except Exception as exc:
            self._handle_exception(exc, "GET")

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        parts = [unquote(p) for p in path.split("/") if p]
        mgr = self.server.manager

        try:
            if path == "/v1/sessions":
                body = self._read_json_body()
                res = mgr.create_session(body)
                self._send_json(HTTPStatus.CREATED, res)
                return

            if (
                len(parts) == 4
                and parts[0] == "v1"
                and parts[1] == "sessions"
                and parts[3] == "step"
            ):
                body = self._read_json_body()
                action = body["action"] if "action" in body else body
                res = mgr.step_session(parts[2], action)
                self._send_json(HTTPStatus.OK, res)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {path}"})
        except Exception as exc:
            self._handle_exception(exc, "POST")

    def do_DELETE(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        parts = [unquote(p) for p in path.split("/") if p]
        mgr = self.server.manager

        try:
            if len(parts) == 3 and parts[0] == "v1" and parts[1] == "sessions":
                res = mgr.delete_session(parts[2])
                self._send_json(HTTPStatus.OK, res)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {path}"})
        except Exception as exc:
            self._handle_exception(exc, "DELETE")


def create_env_server(
    manager: EnvSessionManager,
    *,
    host: str = "127.0.0.1",
    port: int = 8780,
) -> EnvWorkerHTTPServer:
    """Create an `EnvWorkerHTTPServer` bound to `(host, port)` (use `port=0` for ephemeral port)."""
    return EnvWorkerHTTPServer((host, int(port)), manager)


__all__ = [
    "EnvWorkerConfig",
    "EnvSessionManager",
    "EnvWorkerHTTPServer",
    "SessionCapacityError",
    "SessionEndedError",
    "SessionNotFoundError",
    "SessionValidationError",
    "create_env_server",
    "serialize_info",
    "serialize_observation",
]
