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
from urllib.parse import parse_qs, unquote, urlparse

from cs2rl.sim.assets import BLOCK_VISION, load_collision_mesh
from cs2rl.sim.nav import get_navigator
from cs2rl.strikebench.agents import BASELINE_AGENTS
from cs2rl.strikebench.callouts import DUST2_CALLOUTS
from cs2rl.strikebench.metal_renderer import is_metal_available
from cs2rl.strikebench.runner import run_benchmark
from cs2rl.strikebench.scenarios import STRIKEBENCH_SCENARIOS, resolve_strikebench_scenarios
from cs2rl.strikebench.ui import render_strikebench_ui_html
from cs2rl.strikebench.visual_agent import find_default_cs10k_checkpoint


def _has_cs10k_ckpt() -> bool:
    try:
        find_default_cs10k_checkpoint()
        return True
    except FileNotFoundError:
        return False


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

    def _suite_dirs(self) -> dict[str, Path]:
        """Discover available benchmark suite output directories (`1v1`, `5v5`, or current `replay_dir`)."""
        dirs: dict[str, Path] = {}
        parent = self.replay_dir.parent
        cands = [
            ("5v5", parent / "strikebench_5v5"),
            ("perception", parent / "strikebench_perception"),
            ("1v1", parent / "strikebench_v2"),
        ]
        for sid, p in cands:
            if (p / "leaderboard.json").is_file():
                dirs[sid] = p
        if not dirs and (self.replay_dir / "leaderboard.json").is_file():
            dirs["default"] = self.replay_dir
        return dirs

    def _effective_replay_dirs(self) -> list[Path]:
        out: list[Path] = []
        for p in [self.replay_dir, *self._suite_dirs().values()]:
            sub = p / "replays"
            r = sub if sub.is_dir() else p
            if r not in out:
                out.append(r)
        return out

    def load_leaderboard(self, suite: str | None = None) -> dict[str, Any] | None:
        suites = self._suite_dirs()
        if suite and suite in suites:
            return json.loads((suites[suite] / "leaderboard.json").read_text())
        for cand in (self.replay_dir / "leaderboard.json", self.replay_dir.parent / "leaderboard.json"):
            if cand.is_file():
                return json.loads(cand.read_text())
        if suites:
            first = next(iter(suites.values()))
            return json.loads((first / "leaderboard.json").read_text())
        return None

    def list_replays(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for rdir in self._effective_replay_dirs():
            if not rdir.is_dir():
                continue
            for p in sorted(rdir.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
                if p.name in ("leaderboard.json", "report.json") or p.name in seen:
                    continue
                seen.add(p.name)
                has_vid = (rdir / f"{p.stem}_video").is_dir()
                out.append({"id": p.name, "label": p.stem, "has_video": has_vid})
        return out

    def load_replay(self, replay_id: str) -> dict[str, Any] | None:
        safe_name = Path(replay_id).name
        if not safe_name or not safe_name.endswith(".json"):
            return None
        for rdir in self._effective_replay_dirs():
            root = rdir.resolve()
            p = (root / safe_name).resolve()
            if p.parent == root and p.is_file():
                return json.loads(p.read_text())
        return None

    def video_path(self, replay_id: str, slot: int) -> Path | None:
        if slot < 0 or slot > 32:
            return None
        safe_stem = Path(replay_id).stem
        if not safe_stem:
            return None
        for rdir in self._effective_replay_dirs():
            root = rdir.resolve()
            vdir = (root / f"{safe_stem}_video").resolve()
            p = (vdir / f"p{int(slot)}.mp4").resolve()
            if vdir.parent == root and p.parent == vdir and p.is_file():
                return p
        return None

    def load_pov_jpeg(self, replay_id: str, step: int, slot: int) -> bytes | None:
        """Load a recorded 3D Metal POV JPEG for `(replay_id, step, slot)` (snapping to nearest earlier step)."""
        if step < 0 or step > 200_000 or slot < 0 or slot > 32:
            return None
        safe_stem = Path(replay_id).stem
        if not safe_stem:
            return None
        for rdir in self._effective_replay_dirs():
            root = rdir.resolve()
            pov_dir = (root / f"{safe_stem}_pov").resolve()
            if pov_dir.parent != root or not pov_dir.is_dir():
                continue
            exact = (pov_dir / f"s{int(step):04d}_p{int(slot)}.jpg").resolve()
            if exact.parent == pov_dir and exact.is_file():
                return exact.read_bytes()
            for back in range(1, 17):
                s = int(step) - back
                if s < 0:
                    break
                cand = (pov_dir / f"s{s:04d}_p{int(slot)}.jpg").resolve()
                if cand.parent == pov_dir and cand.is_file():
                    return cand.read_bytes()
        return None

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
                render_3d = bool(params.get("render_3d", is_metal_available()))
                summary = run_benchmark(
                    candidate=str(params.get("candidate", "scripted_default")),
                    opponent=str(params.get("opponent", "aggressive")),
                    scenario_names=params.get("scenarios") or None,
                    seeds=[int(s) for s in (params.get("seeds") or [0])],
                    swap_sides=bool(params.get("swap_sides", True)),
                    replay_dir=self.replay_dir,
                    collision_path=self.collision_path,
                    render_3d=render_3d,
                    pov_stride=int(params.get("pov_stride", 2)),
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


MAX_POST_BODY_BYTES = 64 * 1024


def _parse_byte_range(range_hdr: str | None, file_size: int) -> tuple[int, int, int] | None:
    """Parse an HTTP Range header into `(start, end, status)` or None on invalid/unsatisfiable range."""
    if not range_hdr:
        return (0, file_size - 1, HTTPStatus.OK)
    if not range_hdr.startswith("bytes="):
        return None
    rng = range_hdr[6:].split(",")[0].strip()
    lo_s, sep, hi_s = rng.partition("-")
    if not sep:
        return None
    try:
        if lo_s == "":
            # Suffix range: bytes=-N
            suffix = int(hi_s)
            if suffix <= 0:
                return None
            start = max(0, file_size - suffix)
            end = file_size - 1
        else:
            start = int(lo_s)
            end = int(hi_s) if hi_s else file_size - 1
    except ValueError:
        return None
    if start < 0 or end < start or start >= file_size:
        return None
    end = min(end, file_size - 1)
    return (start, end, HTTPStatus.PARTIAL_CONTENT)


def make_strikebench_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    replay_dir: str | Path = "outputs/strikebench_replays",
    collision_path: str | None = None,
    read_only: bool = False,
    allow_downloads: bool = False,
) -> ThreadingHTTPServer:
    """Create a `ThreadingHTTPServer` serving the StrikeBench v1 Web UI and JSON API."""
    state = StrikeBenchUIState(replay_dir=Path(replay_dir), collision_path=collision_path)
    html_bytes = render_strikebench_ui_html().encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        timeout = 15

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_security_headers(self) -> None:
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "SAMEORIGIN")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Permissions-Policy", "camera=(), microphone=(), geolocation=()")

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            self._send_bytes(
                json.dumps(payload, separators=(",", ":")).encode("utf-8"),
                "application/json; charset=utf-8",
                status,
            )

        def _send_bytes(self, raw: bytes, content_type: str, status: int = HTTPStatus.OK) -> None:
            # Replay JSON is several MB of repetitive frames; gzip cuts it roughly tenfold.
            gz = len(raw) > 1024 and "gzip" in self.headers.get("Accept-Encoding", "")
            if gz:
                raw = gzip.compress(raw, compresslevel=5)
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self._send_security_headers()
            if gz:
                self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _stream_file(
            self,
            fpath: Path,
            content_type: str,
            *,
            disposition: str | None = None,
        ) -> None:
            file_size = fpath.stat().st_size
            if file_size == 0:
                self._send_bytes(b"", content_type, HTTPStatus.OK)
                return
            parsed = _parse_byte_range(self.headers.get("Range"), file_size)
            if parsed is None:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self._send_security_headers()
                self.send_header("Content-Range", f"bytes */{file_size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            start, end, status = parsed
            rem = end - start + 1
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self._send_security_headers()
            if disposition:
                self.send_header("Content-Disposition", disposition)
            self.send_header("Accept-Ranges", "bytes")
            if status == HTTPStatus.PARTIAL_CONTENT:
                self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
            self.send_header("Content-Length", str(rem))
            self.send_header("Cache-Control", "public, max-age=3600")
            self.end_headers()
            with fpath.open("rb") as fh:
                fh.seek(start)
                while rem > 0:
                    chunk = fh.read(min(1024 * 1024, rem))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    rem -= len(chunk)

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self._send_bytes(html_bytes, "text/html; charset=utf-8")
                return

            # Static files: the nav logo and the paper draft built by scripts/build_strikebench_paper.py.
            static = {
                "/logo.png": (Path(__file__).parent / "assets" / "logo_64.png", "image/png"),
                "/favicon.ico": (Path(__file__).parent / "assets" / "logo_64.png", "image/png"),
                "/paper.pdf": (
                    Path(__file__).resolve().parents[3] / "docs" / "strikebench_paper" / "paper.pdf",
                    "application/pdf",
                ),
            }
            if path in static:
                fpath, ctype = static[path]
                if not fpath.is_file():
                    self._send_json({"error": f"{path} not built"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_bytes(fpath.read_bytes(), ctype)
                return

            if allow_downloads and path.startswith("/downloads/"):
                fname = Path(unquote(path[len("/downloads/") :])).name
                dl_root = (Path(__file__).resolve().parents[3] / "outputs" / "downloads").resolve()
                fpath = (dl_root / fname).resolve()
                if not fname or fpath.parent != dl_root or not fpath.is_file():
                    self._send_json({"error": "Download not found"}, HTTPStatus.NOT_FOUND)
                    return
                ctype = (
                    "application/zip"
                    if fname.endswith(".zip")
                    else "video/mp4"
                    if fname.endswith(".mp4")
                    else "audio/mpeg"
                    if fname.endswith(".mp3")
                    else "application/octet-stream"
                )
                self._stream_file(fpath, ctype, disposition=f'attachment; filename="{fname}"')
                return

            if path == "/api/meta":
                metal_ok = is_metal_available()
                has_cs10k = _has_cs10k_ckpt()
                agents_list = list(BASELINE_AGENTS)
                if metal_ok and has_cs10k:
                    agents_list.append("rl_cs10k")
                self._send_json(
                    {
                        "agents": agents_list,
                        "metal_available": metal_ok,
                        "has_cs10k_ckpt": has_cs10k,
                        "read_only": read_only,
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
                except Exception:
                    self._send_json({"error": "Mesh unavailable"}, HTTPStatus.INTERNAL_SERVER_ERROR)
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/octet-stream")
                self._send_security_headers()
                self.send_header("Content-Encoding", "gzip")
                self.send_header("Cache-Control", "public, max-age=3600")
                self.send_header("Content-Length", str(len(gz)))
                self.end_headers()
                self.wfile.write(gz)
                return

            if path == "/api/suites":
                sdirs = state._suite_dirs()
                labels = {
                    "5v5": "5v5 Arena (Elo)",
                    "perception": "3D Perception Probe",
                    "1v1": "1v1 Cover Duels",
                    "default": "Benchmark Suite",
                }
                out_s = []
                for sid, p in sdirs.items():
                    d = json.loads((p / "leaderboard.json").read_text())
                    out_s.append({
                        "id": sid,
                        "label": labels.get(sid, sid),
                        "total_rounds": d.get("total_rounds", 0),
                        "num_models": len(d.get("models") or []),
                    })
                self._send_json({"suites": out_s})
                return

            if path == "/api/leaderboard":
                qs = parse_qs(urlparse(self.path).query)
                suite = (qs.get("suite") or [None])[0]
                lb = state.load_leaderboard(suite=suite)
                if lb is None:
                    self._send_json({"models": [], "showcase_replays": [], "rounds": [], "total_rounds": 0})
                else:
                    self._send_json(lb)
                return

            if path == "/api/replays":
                self._send_json({"replays": state.list_replays()})
                return

            if path.startswith("/api/replays/"):
                rest = path[len("/api/replays/") :]
                parts = rest.split("/")
                # /api/replays/<replay_id>/video/<slot>.mp4 (with HTTP Range support for browser <video>)
                if len(parts) == 3 and parts[1] == "video":
                    rid = unquote(parts[0])
                    slot_tok = parts[2].removesuffix(".mp4").lstrip("p")
                    try:
                        slot_i = int(slot_tok)
                    except ValueError:
                        self._send_json({"error": "Invalid video slot"}, HTTPStatus.BAD_REQUEST)
                        return
                    vpath = state.video_path(rid, slot_i)
                    if vpath is None:
                        self._send_json({"error": "Video not found"}, HTTPStatus.NOT_FOUND)
                        return
                    self._stream_file(vpath, "video/mp4")
                    return

                # /api/replays/<replay_id>/pov/<step>/<slot>
                if len(parts) == 4 and parts[1] == "pov":
                    rid = unquote(parts[0])
                    try:
                        step_i = int(parts[2])
                        slot_i = int(parts[3])
                    except ValueError:
                        self._send_json({"error": "Invalid step/slot"}, HTTPStatus.BAD_REQUEST)
                        return
                    jpg = state.load_pov_jpeg(rid, step_i, slot_i)
                    if jpg is None:
                        self._send_json({"error": "POV frame not found"}, HTTPStatus.NOT_FOUND)
                        return
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "image/jpeg")
                    self._send_security_headers()
                    self.send_header("Cache-Control", "public, max-age=3600")
                    self.send_header("Content-Length", str(len(jpg)))
                    self.end_headers()
                    self.wfile.write(jpg)
                    return

                rid = unquote(rest)
                data = state.load_replay(rid)
                if data is None:
                    self._send_json({"error": "Replay not found"}, HTTPStatus.NOT_FOUND)
                else:
                    self._send_json(data)
                return

            if path == "/api/benchmarks":
                if read_only:
                    self._send_json({"summaries": []})
                    return
                with state.lock:
                    self._send_json({"summaries": list(state.summaries)})
                return

            if path.startswith("/api/jobs/"):
                if read_only:
                    self._send_json({"error": "Read-only server"}, HTTPStatus.FORBIDDEN)
                    return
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
                if read_only:
                    self._send_json({"error": "Read-only server"}, HTTPStatus.FORBIDDEN)
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self._send_json({"error": "Invalid Content-Length"}, HTTPStatus.BAD_REQUEST)
                    return
                if length < 0:
                    self._send_json({"error": "Invalid Content-Length"}, HTTPStatus.BAD_REQUEST)
                    return
                if length > MAX_POST_BODY_BYTES:
                    self._send_json({"error": "Payload too large"}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
                    return
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    params = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    self._send_json({"error": "Invalid JSON"}, HTTPStatus.BAD_REQUEST)
                    return
                if not isinstance(params, dict):
                    self._send_json({"error": "JSON object required"}, HTTPStatus.BAD_REQUEST)
                    return
                seeds = params.get("seeds") or [0]
                if not isinstance(seeds, list) or len(seeds) > 8:
                    self._send_json({"error": "At most 8 seeds allowed"}, HTTPStatus.BAD_REQUEST)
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
    read_only: bool = False,
    allow_downloads: bool = False,
) -> None:
    server = make_strikebench_server(
        host=host,
        port=port,
        replay_dir=replay_dir,
        collision_path=collision_path,
        read_only=read_only,
        allow_downloads=allow_downloads,
    )
    mode = "read-only" if read_only else "read-write"
    print(f"StrikeBench UI listening on http://{host}:{port} ({mode}, replays: {replay_dir})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
