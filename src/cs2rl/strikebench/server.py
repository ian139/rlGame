"""Local HTTP server for the StrikeBench v1 Web UI and Replay Inspector."""

from __future__ import annotations

import gzip
import json
import threading
import time
import uuid
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from cs2rl.sim.assets import BLOCK_VISION, load_collision_mesh
from cs2rl.sim.nav import get_navigator
from cs2rl.strikebench.agents import BASELINE_AGENTS
from cs2rl.strikebench.callouts import DUST2_CALLOUTS
from cs2rl.strikebench.runner import run_benchmark
from cs2rl.strikebench.scenarios import STRIKEBENCH_SCENARIOS, resolve_strikebench_scenarios
from cs2rl.strikebench.ui import render_strikebench_ui_html


@dataclass
class StrikeBenchUIState:
    """Thread-safe in-memory + disk-backed state for the StrikeBench web UI."""

    replay_dir: Path
    collision_path: str | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    summaries: list[dict[str, Any]] = field(default_factory=list)
    jobs: dict[str, dict[str, Any]] = field(default_factory=dict)
    _nav_points_cache: list[list[float]] | None = None
    _mesh_gz_cache: bytes | None = None

    def mesh_gzip_bytes(self) -> bytes:
        if self._mesh_gz_cache is None:
            mesh = load_collision_mesh(self.collision_path)
            vis = mesh.triangles[(mesh.flags & BLOCK_VISION) != 0]
            raw = vis.astype("<f4", copy=False).tobytes()
            self._mesh_gz_cache = gzip.compress(raw, compresslevel=6)
        return self._mesh_gz_cache

    def nav_points(self) -> list[list[float]]:
        if self._nav_points_cache is None:
            try:
                nav = get_navigator(self.collision_path)
                nodes = nav.nodes()
                # Downsample slightly for fast 60fps canvas rendering while preserving Dust II silhouette.
                step = max(1, len(nodes) // 2400)
                self._nav_points_cache = [
                    [round(float(p[0]), 1), round(float(p[1]), 1)] for p in nodes[::step]
                ]
            except Exception:
                self._nav_points_cache = []
        return self._nav_points_cache

    def list_replays(self) -> list[dict[str, Any]]:
        self.replay_dir.mkdir(parents=True, exist_ok=True)
        out: list[dict[str, Any]] = []
        for p in sorted(self.replay_dir.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
            out.append({"id": p.name, "label": p.stem})
        return out

    def load_replay(self, replay_id: str) -> dict[str, Any] | None:
        safe_name = Path(replay_id).name
        p = self.replay_dir / safe_name
        if not p.is_file():
            return None
        return json.loads(p.read_text())

    def start_job(self, params: dict[str, Any]) -> str:
        job_id = uuid.uuid4().hex[:10]
        with self.lock:
            self.jobs[job_id] = {
                "status": "running",
                "rounds_completed": 0,
                "_planned": self._planned_rounds(params),
                "_started": time.time(),
            }

        def _worker() -> None:
            try:
                self.replay_dir.mkdir(parents=True, exist_ok=True)
                summary = run_benchmark(
                    candidate=str(params.get("candidate", "scripted_default")),
                    opponent=str(params.get("opponent", "aggressive")),
                    scenario_names=params.get("scenarios") or None,
                    seeds=[int(s) for s in (params.get("seeds") or [0])],
                    swap_sides=bool(params.get("swap_sides", True)),
                    replay_dir=self.replay_dir,
                    collision_path=self.collision_path,
                )
                d = summary.to_dict()
                latest_id = None
                for r in d["rounds"]:
                    if r.get("replay_path"):
                        rid = Path(r["replay_path"]).name
                        r["replay_id"] = rid
                        latest_id = rid
                with self.lock:
                    self.summaries.insert(0, d)
                    self.jobs[job_id] = {
                        "status": "done",
                        "rounds_completed": len(d["rounds"]),
                        "rounds_total": len(d["rounds"]),
                        "latest_replay_id": latest_id,
                    }
            except Exception as exc:
                with self.lock:
                    self.jobs[job_id] = {"status": "error", "error": str(exc)}

        threading.Thread(target=_worker, daemon=True).start()
        return job_id

    def _planned_rounds(self, params: dict[str, Any]) -> list[tuple[str, str]]:
        """(scenario name, replay file name) per round, in `run_benchmark` order; empty if params are invalid."""
        try:
            scenarios = resolve_strikebench_scenarios(params.get("scenarios") or None)
            seeds = [int(s) for s in (params.get("seeds") or [0])]
        except (ValueError, TypeError):
            return []  # the worker reports the real error
        swap = bool(params.get("swap_sides", True))
        return [
            (sc.name, f"{sc.name}_seed{seed}_{team}.json")
            for sc in scenarios
            for seed in seeds
            for team in (("T", "CT") if swap else (sc.ego_team,))
        ]

    def job_status(self, job_id: str) -> dict[str, Any] | None:
        """Public job view. A running job reports live progress from the replays it has written so far."""
        with self.lock:
            job = self.jobs.get(job_id)
        if job is None:
            return None
        out = {k: v for k, v in job.items() if not k.startswith("_")}
        planned = job.get("_planned") or []
        if job["status"] == "running" and planned:
            done = 0
            for _, fname in planned:
                p = self.replay_dir / fname
                if not (p.is_file() and p.stat().st_mtime >= job["_started"]):
                    break
                done += 1
            out["rounds_completed"] = done
            out["rounds_total"] = len(planned)
            out["current"] = planned[min(done, len(planned) - 1)][0]
        return out


def make_strikebench_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    replay_dir: str | Path = "outputs/strikebench_replays",
    collision_path: str | None = None,
) -> ThreadingHTTPServer:
    """Create a `ThreadingHTTPServer` serving the StrikeBench v1 Web UI and JSON API."""
    state = StrikeBenchUIState(replay_dir=Path(replay_dir), collision_path=collision_path)
    html_bytes = render_strikebench_ui_html().encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return

            if path == "/api/meta":
                self._send_json(
                    {
                        "agents": list(BASELINE_AGENTS),
                        "scenarios": [
                            {"name": sc.name, "kind": sc.kind, "players": len(sc.spawns)}
                            for sc in STRIKEBENCH_SCENARIOS
                        ],
                        "callouts": [
                            {
                                "name": c.name,
                                "display_name": c.display_name,
                                "anchor": list(c.anchor),
                                "is_bomb_site": c.is_bomb_site,
                            }
                            for c in DUST2_CALLOUTS
                        ],
                        "nav_points": state.nav_points(),
                    }
                )
                return

            if path == "/api/mesh":
                try:
                    gz = state.mesh_gzip_bytes()
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Encoding", "gzip")
                self.send_header("Cache-Control", "public, max-age=3600")
                self.send_header("Content-Length", str(len(gz)))
                self.end_headers()
                self.wfile.write(gz)
                return

            if path == "/api/replays":
                self._send_json({"replays": state.list_replays()})
                return

            if path.startswith("/api/replays/"):
                rid = unquote(path[len("/api/replays/") :])
                data = state.load_replay(rid)
                if data is None:
                    self._send_json({"error": "Replay not found"}, HTTPStatus.NOT_FOUND)
                else:
                    self._send_json(data)
                return

            if path == "/api/benchmarks":
                with state.lock:
                    self._send_json({"summaries": list(state.summaries)})
                return

            if path.startswith("/api/jobs/"):
                jid = unquote(path[len("/api/jobs/") :])
                job = state.job_status(jid)
                if job is None:
                    self._send_json({"error": "Job not found"}, HTTPStatus.NOT_FOUND)
                else:
                    self._send_json(job)
                return

            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path == "/api/run":
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    params = json.loads(raw.decode("utf-8"))
                except json.JSONDecodeError:
                    self._send_json({"error": "Invalid JSON"}, HTTPStatus.BAD_REQUEST)
                    return
                job_id = state.start_job(params)
                self._send_json({"job_id": job_id}, HTTPStatus.ACCEPTED)
                return
            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    return ThreadingHTTPServer((host, port), Handler)


def serve_strikebench_ui(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    replay_dir: str | Path = "outputs/strikebench_replays",
    collision_path: str | None = None,
) -> None:
    server = make_strikebench_server(
        host=host, port=port, replay_dir=replay_dir, collision_path=collision_path
    )
    print(f"StrikeBench UI listening on http://{host}:{port} (replays: {replay_dir})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
