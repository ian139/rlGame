#!/usr/bin/env python3
"""Read-only live training dashboard for CS2 online PPO runs on a remote Vast.ai host.

Runs locally (zero overhead on the remote GPU box), polls `metrics.jsonl`, `train.log`,
and GPU/RAM/CPU telemetry over a persistent SSH ControlMaster socket, and serves a
responsive, intuitive dark-mode dashboard accessible over localhost and Tailscale.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

DEFAULT_SSH_HOST = "root@201.165.125.8"
DEFAULT_SSH_PORT = 21049
DEFAULT_SSH_KEY = str(Path.home() / ".ssh" / "id_ed25519_vast")
DEFAULT_REMOTE_RUNS_DIR = "/root/rlGame/runs"
DEFAULT_RUN_NAME = ""
DEFAULT_REPLAYS_DIR = str(Path(__file__).resolve().parents[1] / "runs" / "replays")
# Written by scripts/provision_vast_fleet.sh (and editable by hand): {"ssh_host", "ssh_port", "run"?}.
# Re-read before every poll, so a new rented box needs no dashboard restart.
DEFAULT_BOX_FILE = str(Path.home() / ".config" / "cs2rl" / "current_box.json")
# Rented boxes come and go and IPs get reused: never touch the user's known_hosts.
SSH_HOSTKEY_OPTS = ["-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null", "-o", "LogLevel=ERROR"]

REMOTE_PROBE_TEMPLATE = r"""
RUNS_DIR=__RUNS_DIR__
SEL_RUN=__SEL_RUN__

python3 - "$RUNS_DIR" "$SEL_RUN" << 'PY'
import gzip, json, os, subprocess, sys, time
from pathlib import Path

runs_dir = Path(sys.argv[1])
sel_run = sys.argv[2]

def run_cmd(cmd, timeout=3):
    try:
        out = subprocess.check_output(cmd, shell=True, stderr=subprocess.DEVNULL, timeout=timeout)
        return out.decode("utf-8", errors="replace").strip()
    except Exception:
        return ""

def scan_trainer_pids():
    # Map run dir name -> pid for trainer processes found via /proc, for trainers that write no train.pid.
    found = {}
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            args = (proc / "cmdline").read_bytes().decode("utf-8", errors="replace").split("\0")
        except Exception:
            continue
        if not any(a.endswith(".py") and Path(a).name.startswith("train_") for a in args):
            continue
        for i, a in enumerate(args):
            val = None
            if a in ("--output-dir", "--run-dir") and i + 1 < len(args):
                val = args[i + 1]
            elif a.startswith("--output-dir=") or a.startswith("--run-dir="):
                val = a.split("=", 1)[1]
            if val:
                found.setdefault(Path(val.rstrip("/")).name, int(proc.name))
    return found

def pid_from_file(run_dir):
    pfile = run_dir / "train.pid"
    if not pfile.exists():
        return None
    try:
        pid = int(pfile.read_text().strip())
        os.kill(pid, 0)
        return pid
    except Exception:
        return None

trainer_pids = scan_trainer_pids()

def live_pid(run_dir):
    pid = pid_from_file(run_dir)
    return pid if pid is not None else trainer_pids.get(run_dir.name)

runs = []
if runs_dir.exists():
    for p in runs_dir.iterdir():
        if p.is_dir() and (p / "metrics.jsonl").exists():
            mpath = p / "metrics.jsonl"
            try:
                st = mpath.stat()
            except OSError:
                continue
            is_live = live_pid(p) is not None
            runs.append({
                "name": p.name,
                "mtime": st.st_mtime,
                "size_bytes": st.st_size,
                "is_live": is_live,
            })
runs.sort(key=lambda r: (not r["is_live"], -r["mtime"]))

active_run = sel_run if any(r["name"] == sel_run for r in runs) else (runs[0]["name"] if runs else sel_run)
run_path = runs_dir / active_run

records = []
mfile = run_path / "metrics.jsonl"
if mfile.exists():
    with mfile.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line, parse_constant=lambda _c: None))
            except Exception:
                pass

log_tail = ""
lfile = run_path / "train.log"
if lfile.exists():
    try:
        data = lfile.read_bytes()
        if len(data) > 65536:
            data = data[-65536:]
        lines = data.decode("utf-8", errors="replace").splitlines()
        log_tail = "\n".join(lines[-120:])
    except Exception:
        pass

pid_val = live_pid(run_path)
pid_alive = pid_val is not None

checkpoints = []
if run_path.exists():
    ck_stats = []
    for ck in run_path.glob("*.pt"):
        try:
            ck_stats.append((ck.name, ck.stat()))
        except OSError:
            continue  # pruned between glob and stat
    for name, st in sorted(ck_stats, key=lambda x: x[1].st_mtime, reverse=True)[:8]:
        checkpoints.append({"name": name, "mtime": st.st_mtime, "mb": round(st.st_size / (1024 * 1024), 1)})

gpu_raw = run_cmd(
    "nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit "
    "--format=csv,noheader,nounits"
)
gpu = None
if gpu_raw:
    parts = [x.strip() for x in gpu_raw.splitlines()[0].split(",")]
    if len(parts) >= 7:
        def fnum(s):
            try:
                return float(s)
            except Exception:
                return None
        gpu = {
            "name": parts[0],
            "util_pct": fnum(parts[1]),
            "mem_used_mb": fnum(parts[2]),
            "mem_total_mb": fnum(parts[3]),
            "temp_c": fnum(parts[4]),
            "power_w": fnum(parts[5]),
            "power_limit_w": fnum(parts[6]),
        }

mem_raw = run_cmd("free -m | awk '/^Mem:/ {print $2, $3, $7}'")
ram = None
if mem_raw:
    mp = mem_raw.split()
    if len(mp) >= 3:
        ram = {
            "total_mb": int(mp[0]),
            "used_mb": int(mp[1]),
            "avail_mb": int(mp[2]),
        }

load_raw = run_cmd("cat /proc/loadavg")
nproc_raw = run_cmd("nproc")
disk_raw = run_cmd("df -BG / | awk 'NR==2 {print $2, $3, $4, $5}'")
cs2_servers_raw = run_cmd("pgrep -f 'cs2 -dedicated' | wc -l")
cs2_clients_raw = run_cmd("pgrep -f 'linuxsteamrt64/cs2.*-insecure' | grep -v '' | wc -l")
target_updates = None
cfg_file = run_path / "config.json"
if cfg_file.exists():
    try:
        cfg_data = json.loads(cfg_file.read_text())
        for key in ("total_updates", "updates"):
            if key in cfg_data and isinstance(cfg_data[key], (int, float)):
                target_updates = int(cfg_data[key])
                break
        if target_updates is None and isinstance(cfg_data.get("ppo"), dict):
            tu = cfg_data["ppo"].get("total_updates")
            if isinstance(tu, (int, float)):
                target_updates = int(tu)
    except Exception:
        pass

disk = None
if disk_raw:
    dp = disk_raw.split()
    if len(dp) >= 4:
        disk = {"total": dp[0], "used": dp[1], "avail": dp[2], "use_pct": dp[3]}

payload = {
    "server_time": time.time(),
    "active_run": active_run,
    "runs": runs,
    "target_updates": target_updates,
    "pid": pid_val,
    "pid_alive": pid_alive,
    "checkpoints": checkpoints,
    "system": {
        "gpu": gpu,
        "ram": ram,
        "loadavg": load_raw.split()[:3] if load_raw else [],
        "vcpus": int(nproc_raw) if nproc_raw.isdigit() else None,
        "disk": disk,
        "cs2_servers": int(cs2_servers_raw) if cs2_servers_raw.isdigit() else 0,
        "cs2_procs": int(cs2_clients_raw) if cs2_clients_raw.isdigit() else 0,
    },
    "records": records,
    "log_tail": log_tail,
}
def finite(obj):
    # Browsers reject NaN/Infinity in JSON, so map non-finite floats to null.
    if isinstance(obj, float):
        return obj if obj == obj and obj not in (float("inf"), float("-inf")) else None
    if isinstance(obj, dict):
        return {k: finite(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [finite(v) for v in obj]
    return obj

sys.stdout.buffer.write(gzip.compress(json.dumps(finite(payload), separators=(",", ":")).encode("utf-8"), compresslevel=5))
PY
"""


class RemotePoller:
    """Background SSH poller with caching and ControlMaster multiplexing."""

    def __init__(
        self,
        *,
        ssh_host: str,
        ssh_port: int,
        ssh_key: str,
        remote_runs_dir: str,
        default_run: str,
        poll_interval: float,
        box_file: str | None = None,
    ) -> None:
        self.ssh_host = ssh_host
        self.ssh_port = ssh_port
        self.box_file = Path(box_file) if box_file else None
        self._box_mtime: float | None = None
        self.ssh_key = ssh_key
        self.remote_runs_dir = remote_runs_dir
        self.poll_interval = max(2.0, poll_interval)
        self.control_path = f"/tmp/cs2rl_dash_{os.getpid()}.sock"

        self._lock = threading.Lock()
        self._selected_run = default_run
        # run name -> {"data": probe payload, "fetched_at": unix time of that poll}
        self._cache: dict[str, dict[str, Any]] = {}
        # requested run name ("" = default) -> run the probe actually resolved it to
        self._resolved: dict[str, str] = {}
        self._last_error: str | None = None
        self._last_latency_ms: float = 0.0
        self._stop = threading.Event()
        self._wakeup = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def refresh_target(self) -> bool:
        """Re-read the box file; switch host, port and run when it changed. Returns True on a switch."""
        if self.box_file is None:
            return False
        try:
            mtime = self.box_file.stat().st_mtime
        except OSError:
            return False
        if mtime == self._box_mtime:
            return False
        self._box_mtime = mtime
        try:
            box = json.loads(self.box_file.read_text(encoding="utf-8"))
            host, port = str(box["ssh_host"]), int(box["ssh_port"])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            with self._lock:
                self._last_error = f"unreadable box file {self.box_file}: {exc}"
            return False
        run = box.get("run")
        changed = (host, port) != (self.ssh_host, self.ssh_port)
        if changed:
            self._close_master()
            with self._lock:
                self.ssh_host, self.ssh_port = host, port
                self._cache.clear()
                self._resolved.clear()
                self._last_error = None
        if isinstance(run, str) and run:
            with self._lock:
                if run != self._selected_run:
                    self._selected_run = run
                    changed = True
        return changed

    def _close_master(self) -> None:
        subprocess.run(
            ["ssh", "-O", "exit", "-o", f"ControlPath={self.control_path}", "-p", str(self.ssh_port), self.ssh_host],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )

    def stop(self) -> None:
        self._stop.set()
        self._wakeup.set()
        subprocess.run(
            [
                "ssh",
                "-O",
                "exit",
                "-o",
                f"ControlPath={self.control_path}",
                "-p",
                str(self.ssh_port),
                self.ssh_host,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )

    def get_snapshot(self, requested_run: str | None = None, force: bool = False) -> dict[str, Any]:
        with self._lock:
            if requested_run:
                self._selected_run = requested_run
            # No run requested: follow the run the background poller is tracking.
            target_run = requested_run or self._selected_run
            cached = self._cache.get(self._resolved.get(target_run, target_run))

        if force or cached is None:
            self._poll_once(target_run)

        with self._lock:
            entry = self._cache.get(self._resolved.get(target_run, target_run))
            data = entry["data"] if entry else None
            return {
                "ok": data is not None and self._last_error is None,
                "stale": self._last_error is not None and data is not None,
                "error": self._last_error,
                "fetched_at": entry["fetched_at"] if entry else 0.0,
                "poll_latency_ms": round(self._last_latency_ms, 1),
                "ssh_target": f"{self.ssh_host}:{self.ssh_port}",
                "data": data,
            }

    def _poll_once(self, run_name: str) -> None:
        if self.refresh_target():
            with self._lock:
                run_name = run_name or self._selected_run
        remote_script = (
            REMOTE_PROBE_TEMPLATE.replace("__RUNS_DIR__", shlex.quote(self.remote_runs_dir))
            .replace("__SEL_RUN__", shlex.quote(run_name))
        )
        cmd = [
            "ssh",
            "-o",
            "BatchMode=yes",
            *SSH_HOSTKEY_OPTS,
            "-o",
            "ConnectTimeout=8",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ControlMaster=auto",
            "-o",
            f"ControlPath={self.control_path}",
            "-o",
            "ControlPersist=120",
            "-i",
            self.ssh_key,
            "-p",
            str(self.ssh_port),
            self.ssh_host,
            "bash -s",
        ]
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                input=remote_script.encode("utf-8"),
                capture_output=True,
                timeout=15,
                check=False,
            )
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            if proc.returncode != 0:
                err_msg = proc.stderr.decode("utf-8", errors="replace").strip() or f"ssh exit {proc.returncode}"
                with self._lock:
                    self._last_error = err_msg
                    self._last_latency_ms = elapsed_ms
                return
            raw = gzip.decompress(proc.stdout)
            parsed = json.loads(raw.decode("utf-8"))
            active = parsed.get("active_run") or run_name
            with self._lock:
                self._cache[active] = {"data": parsed, "fetched_at": time.time()}
                self._resolved[run_name] = active
                if not self._selected_run:
                    self._selected_run = active
                self._last_error = None
                self._last_latency_ms = elapsed_ms
        except Exception as exc:
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            with self._lock:
                self._last_error = str(exc)
                self._last_latency_ms = elapsed_ms

    def _loop(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                run_name = self._selected_run
            self._poll_once(run_name)
            self._wakeup.wait(timeout=self.poll_interval)
            self._wakeup.clear()


# ---------------------------------------------------------------------------
# Local Eyes-RL V2 Hillclimb Telemetry Adapter (Apple Silicon M5 Ultra)
# ---------------------------------------------------------------------------

DEFAULT_LOCAL_OUTPUTS_DIR = str(Path(__file__).resolve().parents[1] / "outputs")
DEFAULT_LEADERBOARD_PATH = str(Path(__file__).resolve().parents[1] / "outputs" / "strikebench_v2" / "leaderboard.json")

_STAGE_META: dict[str, dict[str, Any]] = {
    "stageA_ak_m4_spray": {"order": 0, "short": "Stage A", "label": "Stage A · AK/M4 Spray", "kind": "DAgger", "default_total": 36, "default_frames": 36 * 128 * 16},
    "stageB_cover_dagger": {"order": 1, "short": "Stage B", "label": "Stage B · 1v1 Cover DAgger", "kind": "DAgger", "default_total": 80, "default_frames": 80 * 128 * 16},
    "stageC_active_ppo": {"order": 2, "short": "Stage C", "label": "Stage C · Active-Opp PPO", "kind": "PPO", "default_total": 40, "default_frames": 40 * 128 * 16},
}

_RE_STAGE_DAGGER_HDR = re.compile(
    r"===\s*(\w+):\s*Online DAgger\s*\((\d+)\s*iters\s*x\s*(\d+)\s*steps\s*x\s*(\d+)\s*envs\s*=\s*([\d,]+)\s*frames\)\s*==="
)
_RE_STAGE_PPO_HDR = re.compile(
    r"===\s*(\w+):\s*Active-Opponent Online PPO\s*\((\d+)\s*updates\s*x\s*(\d+)\s*x\s*(\d+)\s*envs\)\s*==="
)
_RE_DAGGER_EVAL = re.compile(
    r"\[(\w+)\s+(\d+)/(\d+)\]\s+frames=\s*(\d+)\s+\(\s*([\d.]+)\s*fps\)\s*"
    r"(?:β|beta)=\s*([\d.]+)\s+aim=\s*([\d.]+)\s+btn=\s*([\d.]+)\s*\|\s*"
    r"vs_scripted=\s*([\d.]+)%\s*\(([+-]?[\d.]+)\)\s*vs_aggr=\s*([\d.]+)%\s*\(([+-]?[\d.]+)\)"
)
_RE_PPO_EVAL = re.compile(
    r"\[(\w+)\s+(\d+)/(\d+)\]\s+steps=\s*(\d+)\s+\(\s*([\d.]+)\s*fps\)\s*"
    r"combat_win=\s*([\d.]+)%\s*\((\d+)K/(\d+)D\)\s*\|\s*"
    r"vs_scripted=\s*([\d.]+)%\s*\(([+-]?[\d.]+)\)\s*vs_aggr=\s*([\d.]+)%\s*\(([+-]?[\d.]+)\)"
)


def parse_hillclimb_stdout(text: str) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Parse live stdout from `scripts/hillclimb_eyes_rl.py` into eval records and stage plans."""
    records: list[dict[str, Any]] = []
    stage_plans: dict[str, dict[str, Any]] = {}
    for line in text.splitlines():
        m_dh = _RE_STAGE_DAGGER_HDR.search(line)
        if m_dh:
            st = m_dh.group(1)
            iters, rlen, nenvs = int(m_dh.group(2)), int(m_dh.group(3)), int(m_dh.group(4))
            tframes = int(m_dh.group(5).replace(",", ""))
            stage_plans[st] = {"kind": "DAgger", "total_iters": iters, "rollout_len": rlen, "num_envs": nenvs, "target_frames": tframes}
            continue
        m_ph = _RE_STAGE_PPO_HDR.search(line)
        if m_ph:
            st = m_ph.group(1)
            upds, rlen, nenvs = int(m_ph.group(2)), int(m_ph.group(3)), int(m_ph.group(4))
            stage_plans[st] = {"kind": "PPO", "total_iters": upds, "rollout_len": rlen, "num_envs": nenvs, "target_frames": upds * rlen * nenvs}
            continue
        m_d = _RE_DAGGER_EVAL.search(line)
        if m_d:
            st = m_d.group(1)
            records.append(
                {
                    "stage": st,
                    "iter": int(m_d.group(2)),
                    "total_iters": int(m_d.group(3)),
                    "frames": int(m_d.group(4)),
                    "fps": float(m_d.group(5)),
                    "beta": float(m_d.group(6)),
                    "aim_loss": float(m_d.group(7)),
                    "btn_loss": float(m_d.group(8)),
                    "vs_scripted_win": round(float(m_d.group(9)) / 100.0, 4),
                    "vs_scripted_dmg": float(m_d.group(10)),
                    "vs_aggressive_win": round(float(m_d.group(11)) / 100.0, 4),
                    "vs_aggressive_dmg": float(m_d.group(12)),
                }
            )
            continue
        m_p = _RE_PPO_EVAL.search(line)
        if m_p:
            st = m_p.group(1)
            records.append(
                {
                    "stage": st,
                    "upd": int(m_p.group(2)),
                    "total_updates": int(m_p.group(3)),
                    "steps": int(m_p.group(4)),
                    "fps": float(m_p.group(5)),
                    "combat_win_pct": float(m_p.group(6)),
                    "ep_kills": int(m_p.group(7)),
                    "ep_deaths": int(m_p.group(8)),
                    "vs_scripted_win": round(float(m_p.group(9)) / 100.0, 4),
                    "vs_scripted_dmg": float(m_p.group(10)),
                    "vs_aggressive_win": round(float(m_p.group(11)) / 100.0, 4),
                    "vs_aggressive_dmg": float(m_p.group(12)),
                }
            )
    return records, stage_plans


def load_arena_leaderboard(leaderboard_path: Path | None) -> dict[str, Any]:
    """Load StrikeBench V2 1v1 Arena Elo anchors and leaderboard entries."""
    out: dict[str, Any] = {
        "scripted_elo": 1000.0,
        "aggressive_elo": 1030.7,
        "eyes_v1_elo": 575.7,
        "models": [],
        "generated_at": None,
    }
    if leaderboard_path is None or not leaderboard_path.is_file():
        return out
    try:
        raw = json.loads(leaderboard_path.read_text(encoding="utf-8"))
        out["generated_at"] = raw.get("generated_at")
        models: list[dict[str, Any]] = []
        for m in raw.get("models", []):
            name = str(m.get("model") or "")
            elo = m.get("elo")
            if name == "scripted_default" and isinstance(elo, (int, float)):
                out["scripted_elo"] = float(elo)
            elif name == "aggressive" and isinstance(elo, (int, float)):
                out["aggressive_elo"] = float(elo)
            elif name.startswith("eyes_rl:") and isinstance(elo, (int, float)):
                out["eyes_v1_elo"] = float(elo)
            models.append(
                {
                    "rank": m.get("rank"),
                    "model": name,
                    "kind": m.get("kind"),
                    "elo": round(float(elo), 1) if isinstance(elo, (int, float)) else None,
                    "win_rate": m.get("win_rate"),
                    "mean_damage_diff": m.get("mean_damage_diff"),
                    "rounds": m.get("rounds"),
                }
            )
        out["models"] = models
    except Exception:
        pass
    return out


def estimate_arena_elo(
    vs_scripted_win: float | None,
    vs_aggressive_win: float | None,
    *,
    scripted_elo: float = 1000.0,
    aggressive_elo: float = 1030.7,
) -> float | None:
    """Estimate 1v1 Arena Elo from win rates against anchored Arena opponents."""
    ests: list[float] = []
    for wr, opp_elo in ((vs_scripted_win, scripted_elo), (vs_aggressive_win, aggressive_elo)):
        if wr is None or not math.isfinite(wr):
            continue
        # Laplace-smoothed clamp to [0.02, 0.98] for stable finite Elo even at 0% or 100%.
        p = min(0.98, max(0.02, float(wr)))
        ests.append(opp_elo + 400.0 * math.log10(p / (1.0 - p)))
    if not ests:
        return None
    return round(sum(ests) / len(ests), 1)


def _sysctl_str(key: str) -> str:
    try:
        out = subprocess.check_output(["sysctl", "-n", key], stderr=subprocess.DEVNULL, timeout=2)
        return out.decode("utf-8", errors="replace").strip()
    except Exception:
        return ""


_CACHED_CPU_BRAND: str | None = None


def probe_local_macos_system() -> dict[str, Any]:
    """Collect local Apple Silicon / macOS memory, CPU load, and disk metrics."""
    global _CACHED_CPU_BRAND
    if _CACHED_CPU_BRAND is None:
        brand = _sysctl_str("machdep.cpu.brand_string") or "Apple Silicon"
        _CACHED_CPU_BRAND = brand

    total_mb = 0.0
    used_mb = 0.0
    avail_mb = 0.0
    try:
        mem_bytes = int(_sysctl_str("hw.memsize") or "0")
        total_mb = mem_bytes / (1024.0 * 1024.0)
        vm = subprocess.check_output(["vm_stat"], stderr=subprocess.DEVNULL, timeout=2).decode("utf-8", errors="replace")
        page_sz = 16384
        m_ps = re.search(r"page size of (\d+) bytes", vm)
        if m_ps:
            page_sz = int(m_ps.group(1))
        pages: dict[str, int] = {}
        for line in vm.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                v_clean = v.strip().rstrip(".")
                if v_clean.isdigit():
                    pages[k.strip()] = int(v_clean)
        active = pages.get("Pages active", 0)
        wired = pages.get("Pages wired down", 0)
        compressed = pages.get("Pages occupied by compressor", 0)
        used_mb = (active + wired + compressed) * page_sz / (1024.0 * 1024.0)
        avail_mb = max(0.0, total_mb - used_mb)
    except Exception:
        pass

    try:
        la = os.getloadavg()
        loadavg = [f"{x:.2f}" for x in la]
    except Exception:
        loadavg = []

    disk = None
    try:
        du = shutil.disk_usage("/")
        disk = {
            "total": f"{du.total // (1024**3)}G",
            "used": f"{du.used // (1024**3)}G",
            "avail": f"{du.free // (1024**3)}G",
            "use_pct": f"{int(round(100.0 * du.used / max(du.total, 1)))}%",
        }
    except Exception:
        pass

    return {
        "gpu": {
            "name": f"{_CACHED_CPU_BRAND} (MPS)",
            "unified": True,
            "util_pct": None,
            "mem_used_mb": round(used_mb, 1),
            "mem_total_mb": round(total_mb, 1),
            "temp_c": None,
            "power_w": None,
            "power_limit_w": None,
        },
        "ram": {
            "total_mb": int(round(total_mb)),
            "used_mb": int(round(used_mb)),
            "avail_mb": int(round(avail_mb)),
        }
        if total_mb > 0
        else None,
        "loadavg": loadavg,
        "vcpus": os.cpu_count(),
        "disk": disk,
        "cs2_servers": 0,
        "cs2_procs": 0,
    }


def scan_local_hillclimb_pids() -> dict[str, dict[str, Any]]:
    """Find live `hillclimb_eyes_rl.py` processes and map output dir name -> {pid, args}."""
    found: dict[str, dict[str, Any]] = {}
    try:
        out = subprocess.check_output(["ps", "-eo", "pid=,command="], stderr=subprocess.DEVNULL, timeout=3)
        for line in out.decode("utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line or ("hillclimb_eyes_rl.py" not in line and "train_eyes_rl" not in line):
                continue
            parts = line.split(None, 1)
            if len(parts) < 2 or not parts[0].isdigit():
                continue
            pid = int(parts[0])
            cmdline = parts[1]
            tokens = shlex.split(cmdline) if cmdline else []
            out_dir = "outputs/eyes_rl_v2"
            num_envs = 16
            spray_iters = 36
            cover_iters = 80
            ppo_updates = 40
            for i, tok in enumerate(tokens):
                nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
                if tok == "--out-dir" and nxt:
                    out_dir = nxt
                elif tok.startswith("--out-dir="):
                    out_dir = tok.split("=", 1)[1]
                elif tok == "--num-envs" and nxt.isdigit():
                    num_envs = int(nxt)
                elif tok == "--spray-iters" and nxt.isdigit():
                    spray_iters = int(nxt)
                elif tok == "--cover-iters" and nxt.isdigit():
                    cover_iters = int(nxt)
                elif tok == "--ppo-updates" and nxt.isdigit():
                    ppo_updates = int(nxt)
            run_name = Path(out_dir.rstrip("/")).name
            found[run_name] = {
                "pid": pid,
                "num_envs": num_envs,
                "spray_iters": spray_iters,
                "cover_iters": cover_iters,
                "ppo_updates": ppo_updates,
            }
    except Exception:
        pass
    return found


class LocalEyesRLPoller:
    """Polls local `outputs/eyes_rl*/hillclimb_log.json`, live stdout logs, and 1v1 Arena Elo."""

    def __init__(
        self,
        *,
        outputs_dir: str,
        default_run: str = "eyes_rl_v2",
        live_log: str | None = None,
        leaderboard_path: str | None = DEFAULT_LEADERBOARD_PATH,
        poll_interval: float = 3.0,
    ) -> None:
        self.outputs_dir = Path(outputs_dir)
        self.live_log = Path(live_log) if live_log else None
        self.leaderboard_path = Path(leaderboard_path) if leaderboard_path else None
        self.poll_interval = max(1.5, poll_interval)
        self.ssh_host = "local"
        self.ssh_port = 0

        self._lock = threading.Lock()
        self._selected_run = default_run
        self._cache: dict[str, dict[str, Any]] = {}
        self._resolved: dict[str, str] = {}
        self._last_error: str | None = None
        self._last_latency_ms: float = 0.0
        self._stop = threading.Event()
        self._wakeup = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def refresh_target(self) -> bool:
        return False

    def stop(self) -> None:
        self._stop.set()
        self._wakeup.set()

    def get_snapshot(self, requested_run: str | None = None, force: bool = False) -> dict[str, Any]:
        with self._lock:
            if requested_run:
                self._selected_run = requested_run
            target_run = requested_run or self._selected_run
            cached = self._cache.get(self._resolved.get(target_run, target_run))

        if force or cached is None:
            self._poll_once(target_run)

        with self._lock:
            entry = self._cache.get(self._resolved.get(target_run, target_run))
            data = entry["data"] if entry else None
            return {
                "ok": data is not None and self._last_error is None,
                "stale": self._last_error is not None and data is not None,
                "error": self._last_error,
                "fetched_at": entry["fetched_at"] if entry else 0.0,
                "poll_latency_ms": round(self._last_latency_ms, 1),
                "ssh_target": "local M5 Ultra",
                "data": data,
            }

    def _discover_runs(self, live_pids: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
        runs: list[dict[str, Any]] = []
        if not self.outputs_dir.exists():
            return runs
        for p in self.outputs_dir.iterdir():
            if not p.is_dir():
                continue
            is_eyes = p.name.startswith("eyes_rl") or (p / "hillclimb_log.json").is_file()
            if not is_eyes:
                continue
            mtimes: list[float] = []
            size_bytes = 0
            hlog = p / "hillclimb_log.json"
            if hlog.is_file():
                try:
                    st = hlog.stat()
                    mtimes.append(st.st_mtime)
                    size_bytes += st.st_size
                except OSError:
                    pass
            for ck in p.glob("*.pt"):
                try:
                    st = ck.stat()
                    mtimes.append(st.st_mtime)
                    size_bytes += st.st_size
                except OSError:
                    pass
            if p.name in live_pids and self.live_log and self.live_log.is_file():
                try:
                    mtimes.append(self.live_log.stat().st_mtime)
                except OSError:
                    pass
            runs.append(
                {
                    "name": p.name,
                    "mtime": max(mtimes) if mtimes else 0.0,
                    "size_bytes": size_bytes,
                    "is_live": p.name in live_pids,
                }
            )
        runs.sort(key=lambda r: (not r["is_live"], -r["mtime"], r["name"]))
        return runs

    def _poll_once(self, run_name: str) -> None:
        t0 = time.monotonic()
        try:
            live_pids = scan_local_hillclimb_pids()
            runs = self._discover_runs(live_pids)
            active_run = run_name if any(r["name"] == run_name for r in runs) else (runs[0]["name"] if runs else (run_name or "eyes_rl_v2"))
            run_path = self.outputs_dir / active_run
            live_info = live_pids.get(active_run)
            pid_val = live_info["pid"] if live_info else None
            pid_alive = pid_val is not None

            # 1. Read hillclimb_log.json
            json_recs: list[dict[str, Any]] = []
            hlog = run_path / "hillclimb_log.json"
            if hlog.is_file():
                try:
                    loaded = json.loads(hlog.read_text(encoding="utf-8"))
                    if isinstance(loaded, list):
                        json_recs = [r for r in loaded if isinstance(r, dict)]
                except Exception:
                    pass

            # 2. Read live stdout log (task-996.log for the live/v2 run, plus any local train.log)
            log_tail = ""
            stdout_recs: list[dict[str, Any]] = []
            stage_plans: dict[str, dict[str, Any]] = {}
            log_candidates: list[Path] = []
            if (run_path / "train.log").is_file():
                log_candidates.append(run_path / "train.log")
            if self.live_log and self.live_log.is_file():
                # Attach configured live log to the live run or eyes_rl_v2
                if pid_alive or active_run == "eyes_rl_v2":
                    log_candidates.append(self.live_log)

            for lf in log_candidates:
                try:
                    raw_bytes = lf.read_bytes()
                    full_text = raw_bytes.decode("utf-8", errors="replace")
                    parsed_recs, parsed_plans = parse_hillclimb_stdout(full_text)
                    stdout_recs.extend(parsed_recs)
                    stage_plans.update(parsed_plans)
                    lines = full_text.splitlines()
                    log_tail = "\n".join(lines[-120:])
                except Exception:
                    pass

            # 3. Merge JSON + stdout records deduplicated by (stage, step_idx)
            merged_map: dict[tuple[str, int], dict[str, Any]] = {}
            order_keys: list[tuple[str, int]] = []

            def _rec_key(r: dict[str, Any]) -> tuple[str, int]:
                st = str(r.get("stage") or "unknown")
                idx = int(r.get("iter") if r.get("iter") is not None else (r.get("upd") or 0))
                return (st, idx)

            for src in (json_recs, stdout_recs):
                for r in src:
                    k = _rec_key(r)
                    if k not in merged_map:
                        merged_map[k] = dict(r)
                        order_keys.append(k)
                    else:
                        for mk, mv in r.items():
                            if mv is not None and merged_map[k].get(mk) is None:
                                merged_map[k][mk] = mv

            def _stage_sort_key(k: tuple[str, int]) -> tuple[int, str, int]:
                st, idx = k
                meta = _STAGE_META.get(st, {"order": 99})
                return (int(meta["order"]), st, idx)

            ordered_keys = sorted(order_keys, key=_stage_sort_key)

            # 4. Load 1v1 Arena Elo leaderboard anchors
            arena = load_arena_leaderboard(self.leaderboard_path)
            scripted_elo = float(arena["scripted_elo"])
            aggressive_elo = float(arena["aggressive_elo"])

            # 5. Normalize records with cumulative frames, FPS, and Arena Elo
            records: list[dict[str, Any]] = []
            stage_max_frames: dict[str, int] = {}
            stage_base_frames: dict[str, int] = {}
            running_base = 0
            last_stage: str | None = None

            for seq_i, k in enumerate(ordered_keys, start=1):
                raw = merged_map[k]
                st = str(raw.get("stage") or "unknown")
                if last_stage is not None and st != last_stage:
                    running_base += stage_max_frames.get(last_stage, 0)
                if st not in stage_base_frames:
                    stage_base_frames[st] = running_base
                last_stage = st

                st_frames = int(raw.get("frames") if raw.get("frames") is not None else (raw.get("steps") or 0))
                stage_max_frames[st] = max(stage_max_frames.get(st, 0), st_frames)
                cum_frames = stage_base_frames[st] + st_frames

                st_iter = int(raw.get("iter") if raw.get("iter") is not None else (raw.get("upd") or seq_i))
                plan = stage_plans.get(st, {})
                meta = _STAGE_META.get(st, {"short": st, "label": st, "kind": "DAgger", "default_total": 40, "default_frames": 40 * 128 * 16})
                st_total = int(
                    raw.get("total_iters")
                    or raw.get("total_updates")
                    or plan.get("total_iters")
                    or (live_info.get("spray_iters") if live_info and st.startswith("stageA") else None)
                    or (live_info.get("cover_iters") if live_info and st.startswith("stageB") else None)
                    or (live_info.get("ppo_updates") if live_info and st.startswith("stageC") else None)
                    or meta["default_total"]
                )

                fps = raw.get("fps")
                if fps is None and raw.get("elapsed_sec"):
                    el = float(raw["elapsed_sec"])
                    if el > 0 and st_frames > 0:
                        fps = round(st_frames / el, 1)

                s_wr = raw.get("vs_scripted_win")
                s_dmg = raw.get("vs_scripted_dmg")
                a_wr = raw.get("vs_aggressive_win")
                a_dmg = raw.get("vs_aggressive_dmg")
                mean_wr = round(0.5 * (s_wr + a_wr), 4) if (s_wr is not None and a_wr is not None) else (s_wr if s_wr is not None else a_wr)
                mean_dmg = round(0.5 * (s_dmg + a_dmg), 1) if (s_dmg is not None and a_dmg is not None) else (s_dmg if s_dmg is not None else a_dmg)

                explicit_elo = raw.get("arena_elo") if raw.get("arena_elo") is not None else raw.get("elo")
                est_elo = (
                    round(float(explicit_elo), 1)
                    if isinstance(explicit_elo, (int, float))
                    else estimate_arena_elo(s_wr, a_wr, scripted_elo=scripted_elo, aggressive_elo=aggressive_elo)
                )

                rec: dict[str, Any] = {
                    "update": seq_i,
                    "stage": st,
                    "stage_short": meta["short"],
                    "stage_label": meta["label"],
                    "stage_kind": plan.get("kind") or meta["kind"],
                    "stage_iter": st_iter,
                    "stage_total": st_total,
                    "stage_pct": round(100.0 * st_iter / max(st_total, 1), 1),
                    "stage_frames": st_frames,
                    "global_env_steps": cum_frames,
                    "fps": fps,
                    "aggregate_step_hz": fps,
                    "num_workers": plan.get("num_envs") or (live_info["num_envs"] if live_info else 16),
                    "beta": raw.get("beta"),
                    "aim_loss": raw.get("aim_loss"),
                    "btn_loss": raw.get("btn_loss"),
                    "combat_win_pct": raw.get("combat_win_pct"),
                    "vs_scripted_win": s_wr,
                    "vs_scripted_dmg": s_dmg,
                    "vs_aggressive_win": a_wr,
                    "vs_aggressive_dmg": a_dmg,
                    "mean_eval_win": mean_wr,
                    "mean_eval_dmg": mean_dmg,
                    "eval_win_rate": mean_wr,
                    "eval_damage_per_ep": mean_dmg,
                    "est_arena_elo": est_elo,
                    "elapsed_sec": raw.get("elapsed_sec"),
                    "timestamp": raw.get("timestamp"),
                }
                records.append(rec)

            # 6. Build Stage A / B / C summary cards
            num_envs_cfg = live_info["num_envs"] if live_info else 16
            stages_summary: list[dict[str, Any]] = []
            total_target_frames = 0
            total_done_frames = 0
            stage_ids = list(_STAGE_META.keys())
            for st_id in stage_ids:
                meta = _STAGE_META[st_id]
                plan = stage_plans.get(st_id, {})
                st_recs = [r for r in records if r["stage"] == st_id]
                if st_id.startswith("stageA") and live_info:
                    tot_it = plan.get("total_iters") or live_info["spray_iters"]
                elif st_id.startswith("stageB") and live_info:
                    tot_it = plan.get("total_iters") or live_info["cover_iters"]
                elif st_id.startswith("stageC") and live_info:
                    tot_it = plan.get("total_iters") or live_info["ppo_updates"]
                else:
                    tot_it = plan.get("total_iters") or meta["default_total"]
                target_fr = plan.get("target_frames") or (tot_it * 128 * num_envs_cfg)
                total_target_frames += target_fr

                last_r = st_recs[-1] if st_recs else None
                cur_it = last_r["stage_iter"] if last_r else 0
                cur_fr = last_r["stage_frames"] if last_r else 0
                total_done_frames += cur_fr

                if cur_it >= tot_it and tot_it > 0:
                    status = "done"
                elif st_id in stage_plans or cur_it > 0:
                    status = "running" if pid_alive else "paused"
                else:
                    status = "pending"

                best_wr = max((r["mean_eval_win"] for r in st_recs if r.get("mean_eval_win") is not None), default=None)
                best_dmg = max((r["mean_eval_dmg"] for r in st_recs if r.get("mean_eval_dmg") is not None), default=None)
                stages_summary.append(
                    {
                        "id": st_id,
                        "short": meta["short"],
                        "label": meta["label"],
                        "kind": meta["kind"],
                        "status": status,
                        "iter": cur_it,
                        "total": tot_it,
                        "frames": cur_fr,
                        "target_frames": target_fr,
                        "fps": last_r["fps"] if last_r else None,
                        "best_wr": best_wr,
                        "best_dmg": best_dmg,
                    }
                )

            # 7. Checkpoints
            checkpoints = []
            if run_path.exists():
                ck_stats = []
                for ck in run_path.glob("*.pt"):
                    try:
                        ck_stats.append((ck.name, ck.stat()))
                    except OSError:
                        continue
                for name, st in sorted(ck_stats, key=lambda x: x[1].st_mtime, reverse=True)[:12]:
                    checkpoints.append({"name": name, "mtime": st.st_mtime, "mb": round(st.st_size / (1024 * 1024), 1)})

            payload: dict[str, Any] = {
                "server_time": time.time(),
                "run_kind": "eyes_rl",
                "active_run": active_run,
                "runs": runs,
                "target_updates": len(records) or 1,
                "total_target_frames": total_target_frames,
                "total_done_frames": total_done_frames,
                "pid": pid_val,
                "pid_alive": pid_alive,
                "stages": stages_summary,
                "arena": arena,
                "checkpoints": checkpoints,
                "system": probe_local_macos_system(),
                "records": records,
                "log_tail": log_tail,
            }
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            with self._lock:
                self._cache[active_run] = {"data": payload, "fetched_at": time.time()}
                self._resolved[run_name] = active_run
                if not self._selected_run:
                    self._selected_run = active_run
                self._last_error = None
                self._last_latency_ms = elapsed_ms
        except Exception as exc:
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            with self._lock:
                self._last_error = str(exc)
                self._last_latency_ms = elapsed_ms

    def _loop(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                run_name = self._selected_run
            self._poll_once(run_name)
            self._wakeup.wait(timeout=self.poll_interval)
            self._wakeup.clear()


DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover" />
<meta name="color-scheme" content="dark light" />
<title>CS2 AI Training Monitor</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E%3Crect width='16' height='16' rx='3' fill='%23111'/%3E%3Ccircle cx='8' cy='8' r='3.2' fill='%2322b07d'/%3E%3C/svg%3E" />
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link rel="preload" as="style" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" />
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" media="print" onload="this.media='all'" />
<noscript><link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" /></noscript>
<script>
  try { const t = localStorage.getItem("cs2rl-theme"); if (t === "light" || t === "dark") document.documentElement.dataset.theme = t; } catch (e) {}
</script>
<style>
  :root {
    --bg: #0f0f0f;
    --bg-2: #131313;
    --card: #161616;
    --card-2: #1c1c1b;
    --inset: #0b0b0b;
    --border: #2a2a29;
    --border-hi: #3a3a38;
    --grid: rgba(236,236,234,0.07);
    --text: #ececea;
    --text-2: #c9c9c5;
    --muted: #8d8d88;
    --dim: #62625e;
    --accent: #ef6c2f;
    --blue: #3b8cf6;
    --teal: #22b07d;
    --amber: #e0a030;
    --purple: #9d72f2;
    --red: #e5534b;
    --cyan: #19a9c6;
    --ok-bg: rgba(34,176,125,0.12);
    --warn-bg: rgba(224,160,48,0.13);
    --bad-bg: rgba(229,83,75,0.13);
    --info-bg: rgba(59,140,246,0.13);
    --shadow: 0 18px 40px -18px rgba(0,0,0,0.7);
    --radius: 6px;
    --mono: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, Roboto, Helvetica, Arial, sans-serif;
    --gutter: 24px;
  }
  :root[data-theme="light"] {
    --bg: #fafaf8;
    --bg-2: #f3f3f0;
    --card: #ffffff;
    --card-2: #f5f5f2;
    --inset: #f1f1ee;
    --border: #e4e4e1;
    --border-hi: #cfcfca;
    --grid: rgba(17,17,17,0.07);
    --text: #111111;
    --text-2: #33332f;
    --muted: #74746f;
    --dim: #a3a39e;
    --ok-bg: rgba(34,176,125,0.1);
    --warn-bg: rgba(224,160,48,0.12);
    --bad-bg: rgba(229,83,75,0.1);
    --info-bg: rgba(59,140,246,0.1);
    --shadow: 0 18px 40px -22px rgba(0,0,0,0.25);
  }
  * { box-sizing: border-box; }
  html { -webkit-text-size-adjust: 100%; }
  html, body {
    margin: 0;
    padding: 0;
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    font-size: 13.5px;
    -webkit-font-smoothing: antialiased;
    font-feature-settings: "cv11", "ss01";
  }
  body { min-height: 100vh; }
  a { color: inherit; }
  .num, .mono { font-family: var(--mono); font-variant-numeric: tabular-nums; }

  /* ── Top bar ───────────────────────────────────────── */
  .topbar {
    position: sticky;
    top: 0;
    z-index: 50;
    background: color-mix(in srgb, var(--bg) 86%, transparent);
    backdrop-filter: saturate(140%) blur(10px);
    -webkit-backdrop-filter: saturate(140%) blur(10px);
    border-bottom: 1px solid var(--border);
  }
  .topbar-in {
    max-width: 1440px;
    margin: 0 auto;
    height: 48px;
    padding: 0 var(--gutter);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
  }
  .brand { display: flex; align-items: center; gap: 10px; min-width: 0; }
  .brand-mark {
    font-family: var(--mono);
    font-size: 13px;
    font-weight: 600;
    letter-spacing: -0.01em;
    white-space: nowrap;
  }
  .brand-mark span { color: var(--dim); font-weight: 400; }
  .nav { display: flex; align-self: stretch; gap: 2px; margin-left: 18px; }
  .nav a {
    display: flex;
    align-items: center;
    padding: 0 9px;
    text-decoration: none;
    color: var(--muted);
    border-bottom: 2px solid transparent;
    margin-bottom: -1px;
    transition: color .15s, border-color .15s;
  }
  .nav a:hover { color: var(--text); border-bottom-color: var(--text); }
  .top-right { display: flex; align-items: center; gap: 18px; min-width: 0; }
  .top-stat { display: flex; flex-direction: column; align-items: flex-end; line-height: 1.15; min-width: 0; }
  .top-stat-k { font-size: 9.5px; letter-spacing: .08em; text-transform: uppercase; color: var(--dim); }
  .top-stat-v { font-family: var(--mono); font-size: 12.5px; color: var(--text); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 100%; }
  .icon-btn {
    width: 28px; height: 28px;
    display: inline-flex; align-items: center; justify-content: center;
    border-radius: var(--radius);
    border: 1px solid transparent;
    background: transparent;
    color: var(--muted);
    font-size: 15px;
    cursor: pointer;
  }
  .icon-btn:hover { color: var(--text); border-color: var(--border); }

  .dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--dim);
    flex-shrink: 0;
    position: relative;
  }
  .dot.live { background: var(--teal); }
  .dot.live::after {
    content: "";
    position: absolute; inset: -4px;
    border-radius: 50%;
    border: 1px solid var(--teal);
    opacity: 0;
    animation: ping 2.4s cubic-bezier(0,0,.2,1) infinite;
  }
  .dot.stale { background: var(--amber); }
  .dot.err { background: var(--red); }
  @keyframes ping { 0% { transform: scale(.6); opacity: .7; } 100% { transform: scale(1.6); opacity: 0; } }
  @media (prefers-reduced-motion: reduce) { .dot.live::after { animation: none; } }

  .wrap {
    max-width: 1440px;
    margin: 0 auto;
    padding: 22px var(--gutter) 56px;
  }

  /* ── Controls toolbar ──────────────────────────────── */
  .controls {
    display: flex;
    flex-wrap: wrap;
    gap: 8px 18px;
    align-items: center;
    margin-bottom: 14px;
  }
  .ctrl-group { display: inline-flex; align-items: center; gap: 8px; min-width: 0; }
  .ctrl-label { font-size: 12.5px; color: var(--muted); white-space: nowrap; }
  .ctrl-group.run { flex: 1 1 280px; }
  .ctrl-group.run .select-wrap { flex: 1 1 auto; max-width: 420px; }
  .select-wrap { position: relative; display: inline-flex; min-width: 0; }
  .select-wrap::after {
    content: "";
    position: absolute;
    right: 10px; top: 50%;
    width: 5px; height: 5px;
    border-right: 1.5px solid var(--muted);
    border-bottom: 1.5px solid var(--muted);
    transform: translateY(-70%) rotate(45deg);
    pointer-events: none;
  }
  select {
    appearance: none;
    -webkit-appearance: none;
    width: 100%;
    height: 28px;
    padding: 0 28px 0 10px;
    background: var(--card);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    font-family: var(--mono);
    font-size: 12px;
    cursor: pointer;
    text-overflow: ellipsis;
  }
  select:hover { border-color: var(--border-hi); }
  select:focus-visible, button:focus-visible, a:focus-visible, summary:focus-visible { outline: 2px solid var(--blue); outline-offset: 2px; }
  select option { background: var(--card); color: var(--text); }
  button { font-family: var(--sans); }
  button.btn, .rp-btn {
    height: 28px;
    padding: 0 12px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 6px;
    background: var(--text);
    color: var(--bg);
    border: 1px solid var(--text);
    border-radius: var(--radius);
    font-size: 12.5px;
    font-weight: 500;
    text-decoration: none;
    cursor: pointer;
    white-space: nowrap;
    transition: opacity .15s;
  }
  button.btn:hover, .rp-btn:hover { opacity: .86; }
  .rp-btn.ghost { background: transparent; color: var(--text); border-color: var(--border); }
  .rp-btn.ghost:hover { border-color: var(--border-hi); opacity: 1; }
  .rp-btn[aria-busy="true"], button.btn[aria-busy="true"] { opacity: .5; pointer-events: none; }

  /* ── Banner + run hero ─────────────────────────────── */
  .banner {
    display: none;
    padding: 10px 14px;
    border-radius: var(--radius);
    background: var(--bad-bg);
    border: 1px solid color-mix(in srgb, var(--red) 40%, transparent);
    color: var(--red);
    font-size: 12.5px;
    margin-bottom: 12px;
    font-family: var(--mono);
  }
  .panel {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
  }
  .hero { margin-bottom: 26px; overflow: hidden; }
  .hero-top {
    display: grid;
    grid-template-columns: minmax(0, 1fr) auto;
    gap: 12px 28px;
    align-items: center;
    padding: 16px 18px 14px;
  }
  .summary-bar {
    font-size: 14.5px;
    line-height: 1.55;
    color: var(--text-2);
    letter-spacing: -0.005em;
    max-width: 92ch;
  }
  .summary-bar strong { color: var(--text); font-weight: 600; }
  .hero-step { text-align: right; }
  .hero-step-k { font-size: 11px; color: var(--muted); }
  .hero-step-v { font-family: var(--mono); font-size: 22px; font-weight: 600; letter-spacing: -0.02em; line-height: 1.2; white-space: nowrap; }
  .progress { height: 2px; background: var(--grid); position: relative; }
  .progress-fill { position: absolute; inset: 0 auto 0 0; width: 0; background: var(--accent); transition: width .6s ease; }

  /* KPI strip (one panel, hairline-divided cells) */
  .kpis {
    display: grid;
    grid-template-columns: repeat(6, minmax(0, 1fr));
    border-top: 1px solid var(--border);
  }
  .kpi {
    padding: 14px 18px 16px;
    display: flex;
    flex-direction: column;
    gap: 6px;
    min-width: 0;
    border-left: 1px solid var(--border);
  }
  .kpi:first-child { border-left: 0; }
  @media (max-width: 1180px) {
    .kpis { grid-template-columns: repeat(3, minmax(0, 1fr)); }
    .kpi:nth-child(3n+1) { border-left: 0; }
    .kpi:nth-child(n+4) { border-top: 1px solid var(--border); }
  }
  @media (max-width: 640px) {
    .kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .kpi { border-left: 1px solid var(--border); border-top: 0; }
    .kpi:nth-child(odd) { border-left: 0; }
    .kpi:nth-child(n+3) { border-top: 1px solid var(--border); }
  }
  .kpi-top { display: flex; justify-content: space-between; align-items: center; gap: 6px; min-width: 0; }
  .kpi-label {
    font-size: 12px;
    color: var(--muted);
    display: inline-flex;
    align-items: center;
    gap: 5px;
    white-space: nowrap;
    min-width: 0;
  }
  .kpi-val {
    font-family: var(--mono);
    font-size: 21px;
    font-weight: 500;
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.03em;
    line-height: 1.2;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .kpi-sub {
    font-size: 11.5px;
    color: var(--muted);
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    line-height: 1.45;
  }
  .pill {
    font-family: var(--mono);
    font-size: 10.5px;
    font-weight: 500;
    padding: 1px 7px;
    border-radius: 999px;
    border: 1px solid var(--border);
    color: var(--muted);
    white-space: nowrap;
    line-height: 1.6;
  }
  .pill.ok { color: var(--teal); border-color: transparent; background: var(--ok-bg); }
  .pill.warn { color: var(--amber); border-color: transparent; background: var(--warn-bg); }
  .pill.bad { color: var(--red); border-color: transparent; background: var(--bad-bg); }
  .pill.info { color: var(--blue); border-color: transparent; background: var(--info-bg); }

  .help {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 14px;
    height: 14px;
    border-radius: 50%;
    border: 1px solid var(--border-hi);
    color: var(--dim);
    font-size: 9px;
    font-weight: 600;
    font-family: var(--sans);
    cursor: help;
    flex-shrink: 0;
    transition: color .15s, border-color .15s;
  }
  .help:hover { color: var(--text); border-color: var(--text); }

  /* ── Sections ──────────────────────────────────────── */
  .sec-head {
    margin: 34px 0 12px;
    display: flex;
    flex-wrap: wrap;
    align-items: flex-end;
    justify-content: space-between;
    gap: 10px 16px;
    scroll-margin-top: 64px;
  }
  .sec-kicker {
    font-family: var(--mono);
    font-size: 11px;
    color: var(--dim);
    letter-spacing: .02em;
    margin-bottom: 4px;
  }
  .sec-title {
    font-size: 17px;
    font-weight: 600;
    letter-spacing: -0.015em;
    color: var(--text);
  }
  .sec-desc {
    font-size: 12.5px;
    color: var(--muted);
    margin-top: 3px;
    max-width: 80ch;
    line-height: 1.5;
  }
  .sec-meta { font-family: var(--mono); font-size: 11.5px; color: var(--muted); }
  .grid-2, .grid-3 { display: grid; gap: 10px; }
  .grid-2 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .grid-3 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
  @media (max-width: 1080px) { .grid-3 { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  @media (max-width: 760px) { .grid-2, .grid-3 { grid-template-columns: 1fr; } }

  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 12px 14px 8px;
    position: relative;
    min-width: 0;
    transition: border-color .2s;
  }
  .card:hover { border-color: var(--border-hi); }
  .card-head {
    display: flex;
    flex-wrap: wrap;
    align-items: flex-start;
    justify-content: space-between;
    gap: 6px 14px;
    margin-bottom: 6px;
  }
  .card-title-wrap { display: flex; flex-direction: column; gap: 3px; min-width: 0; }
  .card-title {
    font-size: 13.5px;
    font-weight: 600;
    letter-spacing: -0.005em;
    display: inline-flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
  }
  .card-hint { font-size: 11.5px; color: var(--muted); line-height: 1.4; }
  .dir-tag {
    font-family: var(--mono);
    font-size: 10px;
    font-weight: 500;
    padding: 0 5px;
    border-radius: 4px;
    border: 1px solid var(--border);
    color: var(--muted);
    line-height: 1.6;
  }
  .dir-tag.up { color: var(--teal); }
  .dir-tag.down { color: var(--blue); }

  .legend {
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    gap: 1px;
    font-size: 11.5px;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }
  .leg-item { display: inline-flex; align-items: center; gap: 6px; white-space: nowrap; line-height: 1.5; }
  .leg-item strong { font-family: var(--mono); font-weight: 500; color: var(--text); min-width: 46px; text-align: right; }
  .swatch { width: 7px; height: 7px; border-radius: 50%; display: inline-block; flex-shrink: 0; }
  .swatch.dash { width: 10px; height: 0; border-radius: 0; border-top: 2px dashed; background: none !important; }
  .chart-box { position: relative; width: 100%; height: 220px; }
  @media (max-width: 760px) {
    .chart-box { height: 196px; }
    .legend { flex-direction: row; flex-wrap: wrap; align-items: center; gap: 2px 12px; }
  }
  .chart-box svg { width: 100%; height: 100%; display: block; overflow: visible; }
  .chart-empty { display: flex; align-items: center; justify-content: center; height: 100%; color: var(--dim); font-size: 12px; font-family: var(--mono); }
  .ch-grid { stroke: var(--grid); stroke-width: 1; shape-rendering: crispEdges; }
  .ch-base { stroke: var(--border-hi); stroke-width: 1; shape-rendering: crispEdges; }
  .ch-text { fill: var(--dim); font-family: var(--mono); font-size: 10.5px; }
  .ch-end { font-family: var(--mono); font-size: 10.5px; font-weight: 500; }
  .ch-pt { stroke: var(--card); }
  .ch-hover { stroke: var(--text); stroke-opacity: .28; stroke-width: 1; shape-rendering: crispEdges; }
  .ch-hdot { stroke: var(--card); stroke-width: 2; }

  .rp-mark { cursor: pointer; outline: none; }
  .rp-mark-line { stroke: var(--accent); stroke-width: 1; stroke-dasharray: 2 3; opacity: .55; pointer-events: none; }
  .rp-mark-halo { fill: var(--accent); opacity: .16; transition: opacity .15s; }
  .rp-mark-dot { fill: var(--accent); stroke: var(--card); stroke-width: 2; }
  .rp-mark-play { fill: #fff; pointer-events: none; }
  .rp-mark:hover .rp-mark-halo, .rp-mark:focus-visible .rp-mark-halo { opacity: .35; }
  .rp-mark:focus-visible .rp-mark-dot { stroke: var(--text); }
  .replay-chip {
    display: inline-flex; align-items: center; justify-content: center;
    width: 14px; height: 14px; border-radius: 50%;
    background: var(--accent); color: #fff; font-size: 7px; padding-left: 1px;
  }
  .leg-replay { color: var(--accent); }
  .health { margin: -12px 0 26px; }
  .health-head { display: flex; justify-content: space-between; align-items: center; gap: 10px; padding: 10px 18px; border-bottom: 1px solid var(--border); font-size: 12px; color: var(--muted); }
  .health-head > span:first-child { display: inline-flex; align-items: center; gap: 6px; }
  .health-meta { font-family: var(--mono); font-size: 11px; color: var(--dim); }
  .health-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); }
  .hc { display: flex; gap: 10px; align-items: flex-start; padding: 11px 18px 13px; border-left: 1px solid var(--border); min-width: 0; }
  .hc:first-child { border-left: 0; }
  .hc-dot { width: 8px; height: 8px; border-radius: 50%; margin-top: 5px; flex: none; background: var(--dim); }
  .hc.ok .hc-dot { background: var(--teal); }
  .hc.warn .hc-dot { background: var(--amber); }
  .hc.bad .hc-dot { background: var(--red); }
  .hc-body { min-width: 0; }
  .hc-label { font-size: 12px; color: var(--muted); display: flex; align-items: center; gap: 5px; }
  .hc-val { font-family: var(--mono); font-size: 13px; color: var(--text); margin-top: 2px; }
  .hc.warn .hc-val { color: var(--amber); }
  .hc.bad .hc-val { color: var(--red); }
  .hc-note { font-size: 11px; color: var(--dim); margin-top: 2px; line-height: 1.4; }
  @media (max-width: 640px) {
    .health { margin-top: -16px; }
    .hc { border-left: 0; border-top: 1px solid var(--border); padding: 10px 14px 12px; }
    .hc:first-child { border-top: 0; }
    .health-head { padding: 10px 14px; }
  }
  .ch-ref { stroke: var(--muted); stroke-width: 1; stroke-dasharray: 5 4; opacity: .7; }
  .ch-ref-label { fill: var(--muted); font-family: var(--mono); font-size: 10px; }
  .tooltip {
    position: fixed;
    pointer-events: none;
    z-index: 999;
    background: color-mix(in srgb, var(--card) 94%, transparent);
    backdrop-filter: blur(8px);
    -webkit-backdrop-filter: blur(8px);
    border: 1px solid var(--border-hi);
    border-radius: var(--radius);
    padding: 8px 10px;
    font-size: 12px;
    color: var(--text);
    box-shadow: var(--shadow);
    display: none;
    max-width: 290px;
  }
  .tt-head { color: var(--muted); font-family: var(--mono); font-size: 10.5px; margin-bottom: 5px; padding-bottom: 5px; border-bottom: 1px solid var(--border); }
  .tt-row { display: flex; justify-content: space-between; gap: 16px; line-height: 1.6; font-family: var(--mono); font-size: 11.5px; }
  .tt-key { display: inline-flex; align-items: center; gap: 6px; color: var(--muted); font-family: var(--sans); }
  .tt-text { line-height: 1.5; color: var(--text-2); }

  /* ── Table ─────────────────────────────────────────── */
  .table-card { padding: 0; overflow: hidden; }
  .table-wrap { overflow-x: auto; -webkit-overflow-scrolling: touch; }
  table {
    width: 100%;
    border-collapse: collapse;
    font-family: var(--mono);
    font-size: 11.5px;
    font-variant-numeric: tabular-nums;
  }
  th, td {
    padding: 8px 12px;
    text-align: right;
    border-bottom: 1px solid var(--border);
    white-space: nowrap;
  }
  tbody tr:last-child td { border-bottom: 0; }
  th {
    background: var(--card);
    color: var(--muted);
    font-family: var(--sans);
    font-size: 11px;
    font-weight: 500;
    position: sticky;
    top: 0;
  }
  td { color: var(--text-2); }
  th:first-child, td:first-child { text-align: left; position: sticky; left: 0; background: var(--card); z-index: 1; }
  td:first-child { color: var(--text); }
  tbody tr:hover td { background: var(--card-2); }
  tr.eval-row td:first-child { box-shadow: inset 2px 0 0 var(--purple); }
  tr.eval-row td:nth-last-child(-n+3) { color: var(--purple); }

  .tabs { display: inline-flex; border: 1px solid var(--border); border-radius: var(--radius); overflow: hidden; background: var(--card); }
  .tab {
    cursor: pointer;
    font-size: 12px;
    height: 26px;
    padding: 0 11px;
    border: 0;
    border-left: 1px solid var(--border);
    color: var(--muted);
    background: transparent;
    font-family: var(--sans);
  }
  .tab:first-child { border-left: 0; }
  .tab:hover { color: var(--text); }
  .tab.active { color: var(--text); background: var(--card-2); box-shadow: inset 0 -1.5px 0 var(--text); }

  /* ── Drawers ───────────────────────────────────────── */
  .drawers { margin-top: 34px; display: flex; flex-direction: column; gap: 10px; scroll-margin-top: 64px; }
  details.drawer {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    overflow: hidden;
  }
  details.drawer summary {
    cursor: pointer;
    padding: 12px 16px;
    font-size: 13px;
    font-weight: 500;
    color: var(--text);
    list-style: none;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }
  details.drawer summary::-webkit-details-marker { display: none; }
  details.drawer summary > span:first-child { display: inline-flex; align-items: center; gap: 10px; }
  details.drawer summary > span:first-child::before {
    content: "";
    width: 6px; height: 6px;
    border-right: 1.5px solid var(--muted);
    border-bottom: 1.5px solid var(--muted);
    transform: rotate(-45deg);
    transition: transform .2s;
  }
  details.drawer[open] summary > span:first-child::before { transform: rotate(45deg); }
  details.drawer summary:hover { background: var(--card-2); }
  .drawer-meta { font-family: var(--mono); font-size: 11.5px; color: var(--muted); text-align: right; }
  .drawer-body { padding: 4px 16px 16px; border-top: 1px solid var(--border); }
  .ckpt-row { font-family: var(--mono); font-size: 11.5px; color: var(--muted); margin: 12px 0; line-height: 1.6; overflow-wrap: anywhere; }
  pre.logbox {
    margin: 12px 0 0;
    background: var(--inset);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 12px 14px;
    font-family: var(--mono);
    font-size: 11.5px;
    line-height: 1.55;
    color: var(--text-2);
    max-height: 360px;
    overflow: auto;
    white-space: pre-wrap;
    word-break: break-word;
  }
  .raw-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(230px, 1fr));
    border-top: 1px solid var(--border);
    border-left: 1px solid var(--border);
    font-family: var(--mono);
    font-size: 11.5px;
  }
  .raw-cell {
    padding: 7px 10px;
    display: flex;
    justify-content: space-between;
    gap: 10px;
    border-right: 1px solid var(--border);
    border-bottom: 1px solid var(--border);
    min-width: 0;
  }
  .raw-cell span:first-child { color: var(--muted); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .raw-cell span:last-child { color: var(--text); flex: none; }

  /* ── Video Replays ─────────────────────────────────── */
  .rp-actions { display: inline-flex; align-items: center; gap: 8px; }
  .rp-card { padding: 0; overflow: hidden; }
  .rp-layout { display: grid; grid-template-columns: minmax(0, 1fr) 340px; align-items: stretch; }
  .rp-layout[hidden], .rp-empty[hidden] { display: none; }
  .rp-main { min-width: 0; padding: 14px; border-right: 1px solid var(--border); }
  .rp-video-wrap {
    position: relative;
    aspect-ratio: 80 / 27;
    background: #000;
    border-radius: 4px;
    overflow: hidden;
    box-shadow: 0 0 0 1px var(--border);
  }
  .rp-video-wrap video { width: 100%; height: 100%; display: block; object-fit: contain; background: #000; }
  .rp-bar { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; margin-top: 12px; }
  .rp-name { font: 500 12.5px var(--mono); color: var(--text); min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; flex: 1 1 160px; }
  .rp-tools { display: inline-flex; align-items: center; gap: 8px; }
  .rp-rate { font-family: var(--mono); font-size: 11.5px; }

  .rp-stats {
    display: grid;
    grid-template-columns: minmax(0, 1.8fr) repeat(6, minmax(0, 1fr));
    margin-top: 12px;
    border: 1px solid var(--border);
    border-radius: var(--radius);
    overflow: hidden;
  }
  .rp-stat {
    display: flex;
    flex-direction: column;
    gap: 3px;
    padding: 8px 10px;
    border-left: 1px solid var(--border);
    font-size: 11px;
    color: var(--muted);
    min-width: 0;
  }
  .rp-stat:first-child { border-left: 0; }
  .rp-stat b { font: 500 13px var(--mono); color: var(--text); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .rp-stat.dmg b { color: var(--amber); }
  .rp-stat.kills b { color: var(--red); }
  .rp-stat.win b { color: var(--teal); }
  .rp-stat.ckpt b { color: var(--purple); }

  .rp-side { display: flex; flex-direction: column; min-width: 0; }
  .rp-side-head { padding: 12px 14px 10px; font-size: 12px; color: var(--muted); border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; }
  .rp-list { display: flex; flex-direction: column; max-height: 470px; overflow-y: auto; }
  .rp-item {
    display: block; width: 100%; text-align: left;
    padding: 10px 14px;
    background: transparent;
    border: 0;
    border-bottom: 1px solid var(--border);
    color: var(--text);
    cursor: pointer;
    position: relative;
  }
  .rp-item:hover { background: var(--card-2); }
  .rp-item[aria-selected="true"] { background: var(--card-2); box-shadow: inset 2px 0 0 var(--accent); }
  .rp-item-top { display: flex; justify-content: space-between; gap: 8px; font: 500 12px var(--mono); color: var(--text); }
  .rp-item-top span:first-child { min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .rp-item-top span:last-child { color: var(--dim); font-weight: 400; flex: none; }
  .rp-item-sub { margin-top: 4px; font: 400 11px var(--mono); color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

  .rp-empty { margin: 14px; padding: 40px 16px; text-align: center; border: 1px dashed var(--border-hi); border-radius: var(--radius); }
  .rp-empty-title { font-size: 14px; font-weight: 600; color: var(--text); }
  .rp-empty-sub { margin-top: 6px; font-size: 12.5px; color: var(--muted); line-height: 1.55; }
  .rp-empty code { font-family: var(--mono); font-size: 11.5px; color: var(--text-2); background: var(--inset); padding: 1px 5px; border-radius: 4px; overflow-wrap: anywhere; }
  .rp-empty.err .rp-empty-title { color: var(--red); }

  .foot { margin-top: 40px; padding-top: 16px; border-top: 1px solid var(--border); display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px; font-family: var(--mono); font-size: 11px; color: var(--dim); }

  @media (max-width: 1080px) {
    .rp-layout { grid-template-columns: 1fr; }
    .rp-main { border-right: 0; border-bottom: 1px solid var(--border); }
    .rp-list { max-height: 280px; }
    .rp-stats { grid-template-columns: repeat(4, minmax(0, 1fr)); }
    .rp-stat:first-child { grid-column: span 1; }
    .rp-stat:nth-child(5) { border-left: 0; }
    .rp-stat:nth-child(n+5) { border-top: 1px solid var(--border); }
  }
  @media (max-width: 900px) { .nav { display: none; } }
  @media (max-width: 640px) {
    :root { --gutter: 14px; }
    .wrap { padding-top: 14px; }
    .top-stat.hide-sm { display: none; }
    .controls { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
    .ctrl-group { flex-direction: column; align-items: stretch; gap: 4px; }
    .ctrl-group.run { grid-column: 1 / -1; }
    .ctrl-group.run .select-wrap { max-width: none; }
    .ctrl-label { font-size: 11px; }
    select { height: 34px; font-size: 12.5px; }
    button.btn { height: 34px; align-self: end; }
    .hero-top { grid-template-columns: 1fr; padding: 14px; }
    .hero-step { text-align: left; }
    .summary-bar { font-size: 13.5px; }
    .kpi { padding: 12px 14px 14px; }
    .kpi-top { flex-direction: column; align-items: flex-start; gap: 6px; }
    .kpi-label { font-size: 11.5px; }
    .kpi-val { font-size: 18px; }
    .sec-head { margin-top: 28px; }
    .sec-title { font-size: 16px; }
    .card { padding: 12px 12px 6px; }
    .card.rp-card, .card.table-card { padding: 0; }
    .rp-main { padding: 0 0 12px; }
    .rp-video-wrap { border-radius: 0; box-shadow: none; }
    .rp-bar, .rp-stats { margin-left: 12px; margin-right: 12px; }
    .rp-tools { width: 100%; flex-wrap: wrap; }
    .rp-tools .tabs { display: flex; flex: 1 1 100%; }
    .rp-tools .rp-rate { flex: 1 1 0; padding: 0 4px; }
    .rp-tools .rp-btn { flex: 1 1 100%; }
    .rp-stats { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .rp-stat { border-left: 0; border-top: 1px solid var(--border); }
    .rp-stat:first-child { grid-column: 1 / -1; border-top: 0; }
    .rp-stat:nth-child(odd):not(:first-child) { border-left: 1px solid var(--border); }
  }
  @media (pointer: coarse) {
    .rp-btn, .tab { min-height: 36px; }
    .rp-item { padding: 13px 14px; }
    .help { width: 18px; height: 18px; font-size: 10px; }
  }
</style>
</head>
<body>
<header class="topbar">
  <div class="topbar-in">
    <div class="brand">
      <div id="statusDot" class="dot"></div>
      <div class="brand-mark">cs2rl<span>/</span>live</div>
      <nav class="nav" aria-label="Sections">
        <a href="#overview">overview</a>
        <a href="#gameplay">gameplay</a>
        <a href="#speed">speed</a>
        <a href="#health">health</a>
        <a href="#cycles">cycles</a>
        <a href="#replays">replays</a>
        <a href="#logs">logs</a>
      </nav>
    </div>
    <div class="top-right">
      <div class="top-stat" title="Connection to the Vast.ai GPU server">
        <span class="top-stat-k">GPU server</span>
        <span id="subInfo" class="top-stat-v">connecting…</span>
      </div>
      <button id="themeBtn" class="icon-btn" type="button" title="Toggle light / dark" aria-label="Toggle theme">◐</button>
    </div>
  </div>
</header>

<main class="wrap" id="overview">
  <div class="controls">
    <div class="ctrl-group run" title="Choose which training session or benchmark run to inspect">
      <label class="ctrl-label" for="runSelect">Training Run</label>
      <span class="select-wrap"><select id="runSelect"></select></span>
    </div>
    <div class="ctrl-group" title="Choose what appears along the bottom horizontal axis of every chart">
      <label class="ctrl-label" for="xAxisSelect">Chart Timeline</label>
      <span class="select-wrap"><select id="xAxisSelect">
        <option value="update">Training Cycles</option>
        <option value="steps">Game Frames Seen</option>
        <option value="elapsed">Minutes Elapsed</option>
      </select></span>
    </div>
    <div class="ctrl-group" title="Averages nearby rounds together so noisy jagged lines become clear trends">
      <label class="ctrl-label" for="smoothSelect">Line Smoothing</label>
      <span class="select-wrap"><select id="smoothSelect">
        <option value="1">Off (Raw)</option>
        <option value="4">Light</option>
        <option value="8" selected>Medium</option>
        <option value="16">Heavy</option>
      </select></span>
    </div>
    <div class="ctrl-group" title="How often this page fetches fresh training data from the server">
      <label class="ctrl-label" for="pollSelect">Auto-Refresh</label>
      <span class="select-wrap"><select id="pollSelect">
        <option value="3000">Every 3s</option>
        <option value="5000" selected>Every 5s</option>
        <option value="10000">Every 10s</option>
        <option value="0">Paused</option>
      </select></span>
    </div>
    <button id="refreshBtn" class="btn" type="button" title="Fetch the latest numbers right now">Refresh</button>
  </div>

  <div id="errBanner" class="banner"></div>

  <section class="panel hero">
    <div class="hero-top">
      <div id="summaryBar" class="summary-bar">Loading live summary…</div>
      <div class="hero-step">
        <div class="hero-step-k">training cycle</div>
        <div class="hero-step-v" id="heroStep">--</div>
      </div>
    </div>
    <div class="progress" title="Progress toward the target number of training cycles"><div class="progress-fill" id="heroProgress"></div></div>
    <div class="kpis">
      <div class="kpi">
        <div class="kpi-top">
          <span class="kpi-label">Training Progress <span class="help" tabindex="0" role="button" aria-label="More info" data-tip="Each training cycle collects ~1,024 live game frames across all parallel CS2 games, then updates the AI's brain.">?</span></span>
          <span id="pidPill" class="pill">--</span>
        </div>
        <div id="kpiProgress" class="kpi-val">--</div>
        <div id="kpiProgressSub" class="kpi-sub">--</div>
      </div>
      <div class="kpi">
        <div class="kpi-top">
          <span class="kpi-label">Training Speed <span class="help" tabindex="0" role="button" aria-label="More info" data-tip="How many live game decisions per second the AI is collecting across all parallel CS2 games combined. Higher means faster training.">?</span></span>
          <span id="workersPill" class="pill">--</span>
        </div>
        <div id="kpiHz" class="kpi-val">--</div>
        <div id="kpiHzSub" class="kpi-sub">--</div>
      </div>
      <div class="kpi">
        <div class="kpi-top">
          <span class="kpi-label">Best Test Score <span class="help" tabindex="0" role="button" aria-label="More info" data-tip="Every 10 training cycles, the AI plays a fixed set of test combat rounds. This shows its highest average damage per round so far.">?</span></span>
          <span id="evalCountPill" class="pill info">--</span>
        </div>
        <div id="kpiBestEval" class="kpi-val">--</div>
        <div id="kpiBestEvalSub" class="kpi-sub">--</div>
      </div>
      <div class="kpi">
        <div class="kpi-top">
          <span class="kpi-label">Recent Gameplay <span class="help" tabindex="0" role="button" aria-label="More info" data-tip="Rolling average of how well the AI is playing right now during live training rounds (damage, win rate, and kills).">?</span></span>
          <span id="winPill" class="pill">--</span>
        </div>
        <div id="kpiTrain" class="kpi-val">--</div>
        <div id="kpiTrainSub" class="kpi-sub">--</div>
      </div>
      <div class="kpi">
        <div class="kpi-top">
          <span class="kpi-label">Graphics Card <span class="help" tabindex="0" role="button" aria-label="More info" data-tip="NVIDIA RTX 5090 memory used (by CS2 games + AI model), compute utilization, temperature, and power draw.">?</span></span>
          <span id="gpuTempPill" class="pill">--</span>
        </div>
        <div id="kpiGpu" class="kpi-val">--</div>
        <div id="kpiGpuSub" class="kpi-sub">--</div>
      </div>
      <div class="kpi">
        <div class="kpi-top">
          <span class="kpi-label">Server Memory <span class="help" tabindex="0" role="button" aria-label="More info" data-tip="Total system RAM used on the Vast.ai machine. Each running CS2 game uses several GB of RAM, so keeping a few GB free prevents crashes.">?</span></span>
          <span id="ramPill" class="pill">--</span>
        </div>
        <div id="kpiRam" class="kpi-val">--</div>
        <div id="kpiRamSub" class="kpi-sub">--</div>
      </div>
    </div>
  </section>

  <section class="panel health" id="healthStrip" hidden>
    <div class="health-head">
      <span>Learning health checks <span class="help" tabindex="0" role="button" aria-label="More info" data-tip="Thresholds from the training-run audit (stage2b, online PPO v4–v8, live DAgger v1–v2). Green = healthy signature, amber = watch, red = matches a past collapse. Rates use the mean of the last 5 cycles.">?</span></span>
      <span class="health-meta" id="healthMeta"></span>
    </div>
    <div class="health-grid" id="healthGrid"></div>
  </section>

  <div class="sec-head" id="gameplay">
    <div>
      <div class="sec-kicker">01 / gameplay</div>
      <div class="sec-title">How Well Is the Bot Playing?</div>
      <div class="sec-desc">Gameplay performance in live CS2 combat rounds. Solid lines show smoothed training trends; dots show fixed test rounds. <span class="replay-chip">▶</span> markers are recorded replays: click one to watch it.</div>
    </div>
    <span class="sec-meta" id="combatRange"></span>
  </div>
  <div class="grid-2">
    <div class="card">
      <div class="card-head">
        <div class="card-title-wrap">
          <div class="card-title">Overall Score per Round <span class="dir-tag up">higher ↑</span> <span class="help" tabindex="0" role="button" aria-label="More info" data-tip="Combined score earned per round from dealing damage, getting kills, winning rounds, and surviving. Negative values happen when the bot dies without dealing damage.">?</span></div>
          <div class="card-hint">Combines damage, kills, survival, and round wins</div>
        </div>
        <div class="legend" id="leg-reward"></div>
      </div>
      <div class="chart-box" id="chart-reward"></div>
    </div>
    <div class="card">
      <div class="card-head">
        <div class="card-title-wrap">
          <div class="card-title">Damage Dealt per Round <span class="dir-tag up">higher ↑</span> <span class="help" tabindex="0" role="button" aria-label="More info" data-tip="Average HP damage the AI deals to enemy players each round (100 HP = one full enemy kill).">?</span></div>
          <div class="card-hint">Average enemy HP damage per round (100 = 1 full kill)</div>
        </div>
        <div class="legend" id="leg-damage"></div>
      </div>
      <div class="chart-box" id="chart-damage"></div>
    </div>
    <div class="card">
      <div class="card-head">
        <div class="card-title-wrap">
          <div class="card-title">Kills vs. Deaths per Round <span class="help" tabindex="0" role="button" aria-label="More info" data-tip="Green/cyan lines are average kills per round (higher is better). Red/pink lines are how often the bot dies per round (lower is better).">?</span></div>
          <div class="card-hint">Kills higher ↑ · Deaths lower ↓</div>
        </div>
        <div class="legend" id="leg-kd"></div>
      </div>
      <div class="chart-box" id="chart-kd"></div>
    </div>
    <div class="card">
      <div class="card-head">
        <div class="card-title-wrap">
          <div class="card-title">Round Win Rate &amp; Survival Time <span class="dir-tag up">higher ↑</span> <span class="help" tabindex="0" role="button" aria-label="More info" data-tip="Percentage of rounds won by the AI's team, plus how many seconds the AI survives before the round ends.">?</span></div>
          <div class="card-hint">Win % (solid) and average survival seconds (dashed)</div>
        </div>
        <div class="legend" id="leg-winlen"></div>
      </div>
      <div class="chart-box" id="chart-winlen"></div>
    </div>
  </div>

  <div class="sec-head" id="speed">
    <div>
      <div class="sec-kicker">02 / throughput</div>
      <div class="sec-title">How Fast Is Training Running?</div>
      <div class="sec-desc">Speed and bottleneck breakdown so you can see where time is spent between playing CS2 and updating the AI.</div>
    </div>
  </div>
  <div class="grid-3">
    <div class="card">
      <div class="card-head">
        <div class="card-title-wrap">
          <div class="card-title">Game Speed (Actions / Sec) <span class="dir-tag up">higher ↑</span> <span class="help" tabindex="0" role="button" aria-label="More info" data-tip="Total decisions collected per second across all parallel CS2 games. Per-game speed is ~16/sec at normal 1x game speed.">?</span></div>
          <div class="card-hint">Total speed across all parallel CS2 games</div>
        </div>
        <div class="legend" id="leg-hz"></div>
      </div>
      <div class="chart-box" id="chart-hz"></div>
    </div>
    <div class="card">
      <div class="card-head">
        <div class="card-title-wrap">
          <div class="card-title">Playing Time vs. Learning Time <span class="dir-tag down">lower ↓</span> <span class="help" tabindex="0" role="button" aria-label="More info" data-tip="Each training cycle has two phases: Playing (collecting ~1,024 live CS2 frames) and Learning (updating the neural network on the GPU).">?</span></div>
          <div class="card-hint">Seconds per training cycle (lower = faster cycles)</div>
        </div>
        <div class="legend" id="leg-cycle"></div>
      </div>
      <div class="chart-box" id="chart-cycle"></div>
    </div>
    <div class="card">
      <div class="card-head">
        <div class="card-title-wrap">
          <div class="card-title" id="latTitle">Delay per Game Tick (ms) <span class="dir-tag down">lower ↓</span> <span class="help" tabindex="0" role="button" aria-label="More info" data-tip="Milliseconds spent on each 16 Hz frame: AI Thinking (GPU model inference), Game Server (reading state), and Screen Capture (grabbing pixels).">?</span></div>
          <div class="card-hint" id="latHint">AI thinking vs. game server vs. screen capture</div>
        </div>
        <div class="legend" id="leg-lat"></div>
      </div>
      <div class="chart-box" id="chart-lat"></div>
    </div>
  </div>

  <div class="sec-head" id="health">
    <div>
      <div class="sec-kicker" id="sec3Kicker">03 / learning health</div>
      <div class="sec-title" id="sec3Title">AI Learning Health (Advanced)</div>
      <div class="sec-desc" id="sec3Desc">Internal training diagnostics. Healthy runs keep prediction error dropping and behavior steady.</div>
    </div>
  </div>
  <div class="grid-3">
    <div class="card">
      <div class="card-head">
        <div class="card-title-wrap">
          <div class="card-title" id="lossTitle">Prediction Error (Critic Loss) <span class="dir-tag down">lower ↓</span> <span class="help" tabindex="0" role="button" aria-label="More info" data-tip="Measures how accurately the Critic network predicts future round outcomes. Dropping smoothly means the AI understands what good play looks like.">?</span></div>
          <div class="card-hint" id="lossHint">Lower means the AI predicts round outcomes better</div>
        </div>
        <div class="legend" id="leg-loss"></div>
      </div>
      <div class="chart-box" id="chart-loss"></div>
    </div>
    <div class="card">
      <div class="card-head">
        <div class="card-title-wrap">
          <div class="card-title" id="klTitle">Behavior Drift &amp; Randomness <span class="help" tabindex="0" role="button" aria-label="More info" data-tip="Baseline Drift (KL to Stage 2b) measures how far the AI has moved from its pro-demo starting behavior. Randomness (Entropy) shows whether it is still exploring actions rather than getting stuck.">?</span></div>
          <div class="card-hint" id="klHint">Distance from pro-demo baseline + action variety</div>
        </div>
        <div class="legend" id="leg-kl"></div>
      </div>
      <div class="chart-box" id="chart-kl"></div>
    </div>
    <div class="card">
      <div class="card-head">
        <div class="card-title-wrap">
          <div class="card-title" id="clipTitle">Update Aggressiveness <span class="help" tabindex="0" role="button" aria-label="More info" data-tip="Clipped % shows how often PPO's safety brake triggered (10%–35% is normal; >50% means step size is too large). Signal Spread is how much reward varied across actions.">?</span></div>
          <div class="card-hint" id="clipHint">PPO safety-brake rate (10%–35% is healthy)</div>
        </div>
        <div class="legend" id="leg-clip"></div>
      </div>
      <div class="chart-box" id="chart-clip"></div>
    </div>
  </div>

  <div class="sec-head" id="cycles">
    <div>
      <div class="sec-kicker">04 / history</div>
      <div class="sec-title">Recent Training Cycles</div>
      <div class="sec-desc">Row-by-row history of the newest cycles. Rows marked in purple include a fixed test evaluation.</div>
    </div>
    <div class="tabs" role="group" aria-label="Table rows">
      <button class="tab active" id="tabRecent" type="button">Last 20 Cycles</button>
      <button class="tab" id="tabEvalOnly" type="button">Test Rounds Only</button>
    </div>
  </div>
  <div class="card table-card">
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Cycle</th>
            <th>Frames</th>
            <th>Speed (Hz)</th>
            <th id="thCol4">AI Think</th>
            <th>Learn Time</th>
            <th>Score</th>
            <th>Damage</th>
            <th>Kills</th>
            <th>Win %</th>
            <th id="thCol10">Pred Err</th>
            <th id="thCol11">Drift</th>
            <th>Test Dmg</th>
            <th>Test Score</th>
            <th>Test Win</th>
          </tr>
        </thead>
        <tbody id="recentBody"></tbody>
      </table>
    </div>
  </div>

  <div class="sec-head" id="replays">
    <div>
      <div class="sec-kicker">05 / replays</div>
      <div class="sec-title">Video Replays</div>
      <div class="sec-desc">Recorded eval duels: live game on the left, what the AI sees and decides on the right.</div>
    </div>
    <div class="rp-actions">
      <span class="pill" id="rpCount">--</span>
      <button class="rp-btn ghost" id="rpRefresh" type="button">Refresh</button>
    </div>
  </div>

  <div class="card rp-card" id="rpCard">
    <div class="rp-empty" id="rpEmpty" hidden>
      <div class="rp-empty-title">No replays yet</div>
      <div class="rp-empty-sub">Record one with <code>python scripts/record_eval_reel.py</code>. Files appear here from <code>runs/replays/</code>.</div>
    </div>

    <div class="rp-layout" id="rpLayout" hidden>
      <div class="rp-main">
        <div class="rp-video-wrap" id="rpVideoWrap">
          <video id="rpVideo" controls playsinline preload="metadata"></video>
        </div>
        <div class="rp-bar">
          <div class="rp-name" id="rpName"></div>
          <div class="rp-tools">
            <div class="tabs" role="group" aria-label="Playback speed">
              <button class="tab rp-rate" type="button" data-rate="0.25">0.25×</button>
              <button class="tab rp-rate" type="button" data-rate="0.5">0.5×</button>
              <button class="tab rp-rate active" type="button" data-rate="1">1×</button>
              <button class="tab rp-rate" type="button" data-rate="1.5">1.5×</button>
              <button class="tab rp-rate" type="button" data-rate="2">2×</button>
            </div>
            <a class="rp-btn ghost" id="rpDownload" download>Download</a>
          </div>
        </div>
        <div class="rp-stats" id="rpStats"></div>
      </div>
      <div class="rp-side">
        <div class="rp-side-head"><span>Recorded reels</span><span>newest first</span></div>
        <div class="rp-list" id="rpList" role="listbox" aria-label="Replays"></div>
      </div>
    </div>
  </div>

  <div class="drawers" id="logs">
    <details class="drawer">
      <summary>
        <span>Saved Model Checkpoints &amp; All Raw Metrics</span>
        <span class="drawer-meta" id="ckptSummary">Click to expand</span>
      </summary>
      <div class="drawer-body">
        <div id="ckptRow" class="ckpt-row"></div>
        <div id="rawGrid" class="raw-grid"></div>
      </div>
    </details>

    <details class="drawer">
      <summary>
        <span>Live Server Console Log (train.log)</span>
        <span class="drawer-meta" id="logMeta">Click to expand</span>
      </summary>
      <div class="drawer-body">
        <pre id="logBox" class="logbox">Waiting for logs...</pre>
      </div>
    </details>
  </div>

  <footer class="foot">
    <span>cs2rl live monitor · read-only view of the remote runs directory</span>
    <span id="footClock"></span>
  </footer>
</main>

<div id="tooltip" class="tooltip"></div>

<script>
const state = {
  run: null,
  xAxis: "update",
  emaSpan: 8,
  pollMs: 5000,
  tableMode: "recent",
  timer: null,
  payload: null,
  lastRenderKey: null,
  replays: [],
  lastWidth: window.innerWidth,
};

const fmt = {
  int: (v) => v == null || !isFinite(v) ? "--" : Math.round(v).toLocaleString(),
  f1: (v) => v == null || !isFinite(v) ? "--" : Number(v).toFixed(1),
  f2: (v) => v == null || !isFinite(v) ? "--" : Number(v).toFixed(2),
  f3: (v) => v == null || !isFinite(v) ? "--" : Number(v).toFixed(3),
  f4: (v) => v == null || !isFinite(v) ? "--" : Number(v).toFixed(4),
  pct: (v) => v == null || !isFinite(v) ? "--" : (Number(v) * 100).toFixed(0) + "%",
};

// Series palette: tuned to read on both the dark and light surfaces.
const C = {
  blue: "#3b8cf6",
  orange: "#ef6c2f",
  green: "#22b07d",
  purple: "#9d72f2",
  red: "#e5534b",
  cyan: "#19a9c6",
  pink: "#e0609f",
  lime: "#86b83a",
  amber: "#e0a030",
};

// Theme toggle (per-viewer convenience only)
document.getElementById("themeBtn").addEventListener("click", () => {
  const root = document.documentElement;
  const next = root.dataset.theme === "light" ? "dark" : "light";
  root.dataset.theme = next;
  try { localStorage.setItem("cs2rl-theme", next); } catch (e) {}
});

// Hover / tap tooltips for (?) info badges
const tipEl = document.getElementById("tooltip");
let helpPinned = null;
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function showHelp(help) {
  const text = help.getAttribute("data-tip");
  if (!text) return;
  tipEl.innerHTML = `<div class="tt-text">${text}</div>`;
  tipEl.style.display = "block";
  const r = help.getBoundingClientRect();
  const tw = tipEl.offsetWidth;
  const th = tipEl.offsetHeight;
  const tx = Math.min(window.innerWidth - tw - 10, Math.max(10, r.left - 20));
  const below = r.bottom + 8;
  const ty = below + th > window.innerHeight - 10 ? Math.max(10, r.top - th - 8) : below;
  tipEl.style.left = tx + "px";
  tipEl.style.top = ty + "px";
}
document.addEventListener("focusin", (ev) => {
  const help = ev.target.closest && ev.target.closest(".help");
  if (help) showHelp(help);
});
document.addEventListener("focusout", (ev) => {
  if (ev.target.closest && ev.target.closest(".help") && !helpPinned) tipEl.style.display = "none";
});
document.addEventListener("keydown", (ev) => {
  if (ev.key === "Escape") { helpPinned = null; tipEl.style.display = "none"; }
});
document.addEventListener("mouseover", (ev) => {
  const help = ev.target.closest(".help");
  if (help) showHelp(help);
});
document.addEventListener("mouseout", (ev) => {
  if (ev.target.closest(".help") && !helpPinned) tipEl.style.display = "none";
});
document.addEventListener("click", (ev) => {
  const help = ev.target.closest(".help");
  if (help) {
    ev.preventDefault();
    if (helpPinned === help) { helpPinned = null; tipEl.style.display = "none"; return; }
    helpPinned = help;
    showHelp(help);
  } else if (helpPinned) {
    helpPinned = null;
    tipEl.style.display = "none";
  }
});
window.addEventListener("scroll", () => {
  if (helpPinned) { helpPinned = null; tipEl.style.display = "none"; }
}, { passive: true });

function computeEMA(values, span) {
  if (span <= 1) return values.slice();
  const alpha = 2 / (span + 1);
  let ema = null;
  return values.map((v) => {
    if (v == null || !isFinite(v)) return ema;
    ema = ema === null ? v : alpha * v + (1 - alpha) * ema;
    return ema;
  });
}

function getX(rec, idx, t0) {
  if (state.xAxis === "steps") return rec.global_env_steps ?? idx;
  if (state.xAxis === "elapsed") {
    return rec.timestamp != null && t0 != null ? (rec.timestamp - t0) / 60 : idx;
  }
  return rec.update ?? idx + 1;
}

function fmtX(x) {
  if (state.xAxis === "steps") return x >= 1000 ? (x / 1000).toFixed(1) + "k" : String(Math.round(x));
  if (state.xAxis === "elapsed") return x.toFixed(0) + "m";
  return "#" + Math.round(x);
}

function niceStep(range, target) {
  const raw = range / Math.max(1, target);
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const n = raw / mag;
  const step = n < 1.5 ? 1 : n < 3 ? 2 : n < 7 ? 5 : 10;
  return step * mag;
}

function fmtTick(v, step) {
  const a = Math.abs(v);
  if (a >= 10000) return (v / 1000).toFixed(a >= 100000 ? 0 : 1) + "k";
  const dec = Math.max(0, Math.min(4, -Math.floor(Math.log10(step) + 1e-9)));
  return v.toFixed(dec);
}

let chartUid = 0;

function renderChart(containerId, legendId, records, seriesDefs, opts = {}) {
  const el = document.getElementById(containerId);
  const legEl = document.getElementById(legendId);
  if (!el) return;

  const rect = el.getBoundingClientRect();
  const W = Math.max(260, Math.floor(rect.width || 460));
  const H = Math.max(170, Math.floor(rect.height || 220));
  const pad = { l: 40, r: 50, t: 12, b: 24 };
  const plotW = W - pad.l - pad.r;
  const plotH = H - pad.t - pad.b;

  if (!records || records.length === 0) {
    el.innerHTML = `<div class="chart-empty">No data recorded in this run yet</div>`;
    if (legEl) legEl.innerHTML = "";
    return;
  }

  const t0 = records[0].timestamp ?? null;
  const xs = records.map((r, i) => getX(r, i, t0));
  let xMin = Math.min(...xs);
  let xMax = Math.max(...xs);
  if (xMax === xMin) xMax = xMin + 1;

  const built = seriesDefs.map((s) => {
    const raw = records.map((r, i) => s.get(r, i));
    const vals = s.ema ? computeEMA(raw, state.emaSpan) : raw;
    let last = null;
    let lastI = -1;
    for (let i = vals.length - 1; i >= 0; i--) {
      if (vals[i] != null && isFinite(vals[i])) { last = vals[i]; lastI = i; break; }
    }
    return { ...s, vals, last, lastI };
  });

  // The primary series gets a soft area fill and an end-of-line value label.
  const primary = built.find((s) => !s.hideLegend && !s.dots && !s.dash && s.lastI >= 0);

  // Replays recorded from this run, placed at the training cycle they were recorded from.
  const marks = [];
  for (const r of state.replays) {
    if (r.update == null || r.run !== state.run) continue;
    const i = records.findIndex((rec) => rec.update === r.update);
    if (i >= 0) marks.push({ r, i });
  }

  if (legEl) {
    legEl.innerHTML = built.filter((s) => !s.hideLegend).map((s) => {
      const f = s.fmt || fmt.f2;
      const sw = s.dash
        ? `<span class="swatch dash" style="border-color:${s.color}"></span>`
        : `<span class="swatch" style="background:${s.color}"></span>`;
      return `<span class="leg-item">${sw}${s.label}<strong>${f(s.last)}</strong></span>`;
    }).join("") + (marks.length ? `<span class="leg-item leg-replay"><span class="replay-chip">▶</span>Replay<strong>${marks.length}</strong></span>` : "");
  }

  let yVals = [];
  for (const s of built) {
    if (s.ignoreRange) continue;
    for (const v of s.vals) {
      if (v != null && isFinite(v)) yVals.push(v);
    }
  }
  if (opts.refLine && isFinite(opts.refLine.y)) yVals.push(opts.refLine.y);
  if (yVals.length === 0) yVals = [0, 1];
  let yMin = opts.yMin != null ? opts.yMin : Math.min(...yVals);
  let yMax = opts.yMax != null ? opts.yMax : Math.max(...yVals);
  if (yMax === yMin) { yMax += 1; yMin = Math.min(0, yMin - 0.5); }
  const yPad = (yMax - yMin) * 0.08;
  if (opts.yMin == null) yMin -= yPad;
  if (opts.yMax == null) yMax += yPad;
  if (opts.clampZeroMin && yMin < 0) yMin = 0;

  const sx = (x) => pad.l + ((x - xMin) / (xMax - xMin)) * plotW;
  const sy = (y) => pad.t + plotH - ((y - yMin) / (yMax - yMin)) * plotH;

  // Horizontal gridlines on "nice" values only; no vertical rules.
  let gridHtml = "";
  const yStep = niceStep(yMax - yMin, plotH < 170 ? 3 : 4);
  for (let yv = Math.ceil(yMin / yStep) * yStep; yv <= yMax + yStep * 1e-6; yv += yStep) {
    const yp = Math.round(sy(yv)) + 0.5;
    if (yp < pad.t - 1 || yp > pad.t + plotH + 1) continue;
    gridHtml += `<line class="ch-grid" x1="${pad.l}" y1="${yp}" x2="${W - pad.r + 8}" y2="${yp}"/>`;
    gridHtml += `<text class="ch-text" x="${pad.l - 8}" y="${(yp + 3.5).toFixed(1)}" text-anchor="end">${fmtTick(yv, yStep)}</text>`;
  }
  const baseY = pad.t + plotH + 0.5;
  gridHtml += `<line class="ch-base" x1="${pad.l}" y1="${baseY}" x2="${W - pad.r + 8}" y2="${baseY}"/>`;
  if (opts.refLine && isFinite(opts.refLine.y)) {
    const ry = sy(opts.refLine.y).toFixed(1);
    gridHtml += `<line class="ch-ref" x1="${pad.l}" y1="${ry}" x2="${W - pad.r}" y2="${ry}"/>`;
    gridHtml += `<text class="ch-ref-label" x="${pad.l + 6}" y="${(Number(ry) - 5).toFixed(1)}">${esc(opts.refLine.label)}</text>`;
  }

  // X ticks: evenly spaced, nice values within the data range.
  const xTickN = plotW < 300 ? 3 : 5;
  const xStep = state.xAxis === "update" || state.xAxis === "steps"
    ? Math.max(1, niceStep(xMax - xMin, xTickN))
    : niceStep(xMax - xMin, xTickN);
  for (let xv = Math.ceil(xMin / xStep) * xStep; xv <= xMax + xStep * 1e-6; xv += xStep) {
    const xp = sx(xv);
    gridHtml += `<line class="ch-base" x1="${xp.toFixed(1)}" y1="${baseY}" x2="${xp.toFixed(1)}" y2="${baseY + 4}"/>`;
    gridHtml += `<text class="ch-text" x="${xp.toFixed(1)}" y="${H - 4}" text-anchor="middle">${fmtX(xv)}</text>`;
  }

  const uid = "c" + (++chartUid);
  let defsHtml = "";
  let pathsHtml = "";
  let endHtml = "";
  for (const s of built) {
    const pts = [];
    for (let i = 0; i < s.vals.length; i++) {
      const v = s.vals[i];
      if (v != null && isFinite(v)) pts.push([sx(xs[i]), sy(v), i, v]);
    }
    if (pts.length >= 2 && s === primary) {
      const gid = uid + "g";
      defsHtml += `<linearGradient id="${gid}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="${s.color}" stop-opacity="0.18"/><stop offset="1" stop-color="${s.color}" stop-opacity="0"/></linearGradient>`;
      const area = `M${pts[0][0].toFixed(1)},${(pad.t + plotH).toFixed(1)} ` +
        pts.map((p) => `L${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ") +
        ` L${pts[pts.length - 1][0].toFixed(1)},${(pad.t + plotH).toFixed(1)} Z`;
      pathsHtml = `<path d="${area}" fill="url(#${gid})" stroke="none"/>` + pathsHtml;
    }
    if (pts.length >= 2) {
      const d = pts.map((p, k) => `${k === 0 ? "M" : "L"}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ");
      const w = s.width ? Math.max(1, s.width * 0.78) : 1.6;
      pathsHtml += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${w.toFixed(2)}" stroke-opacity="${s.opacity ?? 1}" ${s.dash ? `stroke-dasharray="${s.dash}"` : ""} stroke-linejoin="round" stroke-linecap="round"/>`;
    }
    if (s.dots) {
      for (const p of pts) {
        pathsHtml += `<circle class="ch-pt" cx="${p[0].toFixed(1)}" cy="${p[1].toFixed(1)}" r="${(s.dotR || 3.2) - 0.2}" fill="${s.color}" stroke-width="1.5"/>`;
      }
    } else if (!s.hideLegend && pts.length) {
      const p = pts[pts.length - 1];
      endHtml += `<circle class="ch-pt" cx="${p[0].toFixed(1)}" cy="${p[1].toFixed(1)}" r="3.2" fill="${s.color}" stroke-width="1.5"/>`;
      if (s === primary) {
        const f = s.fmt || fmt.f2;
        endHtml += `<text class="ch-end" x="${(p[0] + 8).toFixed(1)}" y="${(p[1] + 3.5).toFixed(1)}" fill="${s.color}">${f(p[3])}</text>`;
      }
    }
  }

  el.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" role="img" aria-label="${(legEl?.closest(".card")?.querySelector(".card-title")?.firstChild?.textContent || "chart").trim()}">
      <defs>${defsHtml}</defs>
      ${gridHtml}
      ${pathsHtml}
      ${endHtml}
      <line class="ch-hover" x1="0" y1="${pad.t}" x2="0" y2="${pad.t + plotH}" style="display:none"/>
      <g class="ch-hdots"></g>
      <rect class="hit" x="${pad.l}" y="${pad.t}" width="${plotW}" height="${plotH}" fill="transparent" style="cursor:crosshair;touch-action:pan-y"/>
      ${marks.map(({ r, i }) => {
        const px = sx(xs[i]);
        const pv = primary ? primary.vals[i] : null;
        const py = pv != null && isFinite(pv) ? sy(pv) : pad.t + 10;
        return `<g class="rp-mark" data-file="${esc(r.file)}" data-i="${i}" tabindex="0" role="button" aria-label="Play replay from cycle ${r.update}">
          <line class="rp-mark-line" x1="${px.toFixed(1)}" y1="${pad.t}" x2="${px.toFixed(1)}" y2="${(pad.t + plotH).toFixed(1)}"/>
          <circle class="rp-mark-halo" cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="13"/>
          <circle class="rp-mark-dot" cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="8"/>
          <path class="rp-mark-play" d="M${(px - 2.4).toFixed(1)},${(py - 3.8).toFixed(1)} L${(px + 4).toFixed(1)},${py.toFixed(1)} L${(px - 2.4).toFixed(1)},${(py + 3.8).toFixed(1)} Z"/>
        </g>`;
      }).join("")}
    </svg>
  `;
  el.querySelectorAll(".rp-mark").forEach((g) => {
    const r = state.replays.find((x) => x.file === g.dataset.file);
    if (!r) return;
    const open = (ev) => { ev.preventDefault(); ev.stopPropagation(); tipEl.style.display = "none"; openReplay(r.file); };
    g.addEventListener("click", open);
    g.addEventListener("keydown", (ev) => { if (ev.key === "Enter" || ev.key === " ") open(ev); });
    g.addEventListener("pointerenter", (ev) => {
      tipEl.innerHTML = `<div class="tt-head">▶ replay · cycle #${r.update}</div>` +
        `<div class="tt-row"><span class="tt-key">Damage / ep</span><span>${fmt.f1(r.eval_dmg_per_ep)}</span></div>` +
        `<div class="tt-row"><span class="tt-key">Kills / ep</span><span>${fmt.f2(r.eval_kills_per_ep)}</span></div>` +
        `<div class="tt-row"><span class="tt-key">Win rate</span><span>${fmt.pct(r.eval_win_rate)}</span></div>` +
        `<div class="tt-row"><span class="tt-key">Length</span><span>${rpDur(r.duration_s)}</span></div>` +
        `<div class="tt-text" style="margin-top:6px;color:var(--accent)">Click to watch</div>`;
      tipEl.style.display = "block";
      const b = g.getBoundingClientRect();
      const tw = tipEl.offsetWidth, th = tipEl.offsetHeight;
      tipEl.style.left = Math.max(8, Math.min(window.innerWidth - tw - 8, b.left + b.width / 2 - tw / 2)) + "px";
      tipEl.style.top = Math.max(8, b.top - th - 10) + "px";
    });
    g.addEventListener("pointerleave", () => { tipEl.style.display = "none"; });
  });

  const svg = el.querySelector("svg");
  const hit = svg.querySelector(".hit");
  const hline = svg.querySelector(".ch-hover");
  const hdots = svg.querySelector(".ch-hdots");

  const onMove = (ev) => {
    const b = svg.getBoundingClientRect();
    const mx = ((ev.clientX - b.left) / b.width) * W;
    let bestI = 0;
    let bestDist = Infinity;
    for (let i = 0; i < xs.length; i++) {
      const d = Math.abs(sx(xs[i]) - mx);
      if (d < bestDist) { bestDist = d; bestI = i; }
    }
    const px = sx(xs[bestI]);
    hline.setAttribute("x1", px.toFixed(1));
    hline.setAttribute("x2", px.toFixed(1));
    hline.style.display = "block";

    const rec = records[bestI];
    let rows = "";
    let dots = "";
    for (const s of built) {
      if (s.hideTooltip) continue;
      const v = s.vals[bestI];
      if (v == null || !isFinite(v)) continue;
      const f = s.fmt || fmt.f2;
      if (!s.hideLegend) {
        dots += `<circle class="ch-hdot" cx="${px.toFixed(1)}" cy="${sy(v).toFixed(1)}" r="3.6" fill="${s.color}"/>`;
      }
      rows += `<div class="tt-row"><span class="tt-key"><span class="swatch" style="background:${s.color};opacity:${s.hideLegend ? 0.45 : 1}"></span>${s.label}</span><span>${f(v)}</span></div>`;
    }
    hdots.innerHTML = dots;
    const stepStr = rec.global_env_steps != null ? ` · ${fmt.int(rec.global_env_steps)} frames` : "";
    tipEl.innerHTML = `<div class="tt-head">cycle #${rec.update ?? bestI + 1}${stepStr}</div>${rows}`;
    tipEl.style.display = "block";
    const tw = tipEl.offsetWidth;
    const th = tipEl.offsetHeight;
    let tx = ev.clientX + 16;
    if (tx + tw > window.innerWidth - 8) tx = ev.clientX - tw - 16;
    tx = Math.max(8, tx);
    const ty = Math.max(8, Math.min(window.innerHeight - th - 8, ev.clientY - th - 14));
    tipEl.style.left = tx + "px";
    tipEl.style.top = ty + "px";
  };
  let touchTimer = null;
  const onLeave = (ev) => {
    if (ev && ev.pointerType === "touch" && ev.type === "pointerleave") {
      clearTimeout(touchTimer);
      touchTimer = setTimeout(onLeave, 2600);
      return;
    }
    hline.style.display = "none";
    hdots.innerHTML = "";
    tipEl.style.display = "none";
  };
  hit.addEventListener("pointermove", onMove);
  hit.addEventListener("pointerdown", onMove);
  hit.addEventListener("pointerleave", onLeave);
  hit.addEventListener("pointercancel", onLeave);
}

function renderAll(snap, forceRender = false) {
  const dot = document.getElementById("statusDot");
  const sub = document.getElementById("subInfo");
  const banner = document.getElementById("errBanner");

  if (snap.error) {
    banner.style.display = "block";
    banner.textContent = "Connection hiccup (retrying automatically): " + snap.error;
  } else {
    banner.style.display = "none";
  }

  const d = snap.data;
  if (!d) {
    dot.className = "dot err";
    sub.textContent = "connecting…";
    return;
  }

  const ageSec = snap.fetched_at ? Math.max(0, Math.round(Date.now() / 1000 - snap.fetched_at)) : 0;
  dot.className = snap.stale ? "dot stale" : "dot live";
  const hwName = d.system?.gpu?.name || "RTX 5090";
  sub.textContent = `${hwName} · ${ageSec}s ago · ${snap.poll_latency_ms} ms`;
  sub.title = `${hwName} · synced ${ageSec}s ago (${snap.poll_latency_ms} ms poll)`;
  document.getElementById("footClock").textContent = "last sync " + new Date((snap.fetched_at || Date.now() / 1000) * 1000).toLocaleTimeString();

  const renderKey = `${snap.fetched_at || 0}|${d.active_run || ""}|${(d.records || []).length}|${state.xAxis}|${state.emaSpan}|${state.tableMode}`;
  if (!forceRender && state.lastRenderKey === renderKey) {
    return;
  }
  state.lastRenderKey = renderKey;
  state.lastWidth = window.innerWidth;

  // Populate run selector with live indicator
  const runSel = document.getElementById("runSelect");
  const incomingKey = (d.runs || []).map((r) => `${r.name}:${r.is_live}`).join("|");
  if (runSel.dataset.key !== incomingKey && (d.runs || []).length) {
    runSel.dataset.key = incomingKey;
    runSel.innerHTML = d.runs.map((r) => {
      const tag = r.is_live ? "● LIVE — " : "";
      return `<option value="${esc(r.name)}">${tag}${esc(r.name)}</option>`;
    }).join("");
  }
  if (d.active_run) {
    runSel.value = d.active_run;
    state.run = d.active_run;
  }

  if (d.run_kind === "eyes_rl") {
    renderEyesRL(d, snap);
    return;
  }

  const recs = d.records || [];
  const last = recs[recs.length - 1] || {};
  const first = recs[0] || {};
  const target = d.target_updates || Math.max(500, last.update || 500);

  // Compute key numbers
  const hz = last.aggregate_step_hz ?? last.mean_step_hz;
  const effCycle = (last.rollout_sec || 0) + (last.update_sec || 0);
  const netHz = effCycle > 0 && last.collected_steps ? last.collected_steps / effCycle : hz;
  const evals = recs.filter((r) => r.eval_damage_per_ep != null || r.eval_mean_reward != null);
  let bestEval = null;
  for (const e of evals) {
    if (!bestEval || (e.eval_damage_per_ep ?? -1) > (bestEval.eval_damage_per_ep ?? -1)) bestEval = e;
  }
  const rewEma = computeEMA(recs.map((r) => r.mean_ep_reward), state.emaSpan);
  const dmgEma = computeEMA(recs.map((r) => r.mean_ep_damage), state.emaSpan);
  const winEma = computeEMA(recs.map((r) => r.round_win_rate), state.emaSpan);
  const killEma = computeEMA(recs.map((r) => r.mean_ep_kills), state.emaSpan);

  // Plain-English Summary Strip
  const anyLiveRun = (d.runs || []).find((r) => r.is_live);
  let statusSentence = d.pid_alive
    ? `<strong>Actively training</strong> on <strong>${esc(d.active_run)}</strong>`
    : (anyLiveRun
        ? `Viewing paused run <strong>${esc(d.active_run)}</strong> (another run, <strong>${esc(anyLiveRun.name)}</strong>, is currently live in the dropdown)`
        : `<strong>${esc(d.active_run)}</strong> is currently paused or finished (latest saved cycle: #${last.update ?? 0})`);
  const speedSentence = hz != null ? ` · Speed: <strong>${fmt.f1(hz)} actions/sec</strong>${last.num_workers ? ` across ${Math.round(last.num_workers)} ${Math.round(last.num_workers) === 1 ? "game" : "games"}` : ""}` : "";
  const evalSentence = bestEval
    ? ` · Best test: <strong>${fmt.f1(bestEval.eval_damage_per_ep)} avg dmg</strong> &amp; <strong>${fmt.pct(bestEval.eval_win_rate)} win rate</strong> (cycle #${bestEval.update})`
    : "";
  document.getElementById("summaryBar").innerHTML = `<span>${statusSentence}${speedSentence}${evalSentence}.</span>`;

  // KPI 1: Progress
  const pidPill = document.getElementById("pidPill");
  pidPill.textContent = d.pid_alive ? "● Training" : "Paused";
  pidPill.title = d.pid ? `Server process ID: ${d.pid}` : "No active training process for this run";
  pidPill.className = "pill " + (d.pid_alive ? "ok" : "warn");
  const pctDone = target > 0 && last.update ? Math.min(100, Math.round((last.update / target) * 100)) : 0;
  document.getElementById("kpiProgress").textContent = `${last.update ?? 0} / ${target}`;
  document.getElementById("heroStep").textContent = `#${last.update ?? 0}`;
  document.getElementById("heroProgress").style.width = pctDone + "%";
  const elapsedH = (last.timestamp && first.timestamp && last.timestamp > first.timestamp)
    ? ((last.timestamp - first.timestamp) / 3600).toFixed(1) + " hrs"
    : "";
  document.getElementById("kpiProgressSub").textContent = `${fmt.int(last.global_env_steps)} frames (${pctDone}%)${elapsedH ? " · " + elapsedH : ""}`;

  // KPI 2: Training Speed
  const isDagger = recs.some((r) => r.beta != null || r.hm_peak != null || r.fire_p_vis != null);
  const teacherRecs = isDagger ? recs.filter((r) => r.update != null && r.update <= 5 && r.mean_ep_damage != null) : [];
  const teacherDmg = teacherRecs.length ? teacherRecs.reduce((a, r) => a + r.mean_ep_damage, 0) / teacherRecs.length : null;
  renderHealth(recs, evals, teacherDmg);
  document.getElementById("kpiHz").textContent = hz != null ? `${fmt.f1(hz)} /s` : "--";
  const wPill = document.getElementById("workersPill");
  wPill.textContent = last.num_workers ? `${Math.round(last.num_workers)} Games` : (isDagger ? "DAgger" : "--");
  wPill.className = "pill ok";
  const kStepsHr = netHz != null ? `${((netHz * 3600) / 1000).toFixed(0)}k frames/hr` : "";
  document.getElementById("kpiHzSub").textContent = last.mean_batch_infer_ms != null
    ? `AI think ${fmt.f1(last.mean_batch_infer_ms)}ms · learn ${fmt.f1(last.update_sec)}s · ${kStepsHr}`
    : `rollout ${fmt.f1(last.rollout_sec)}s · learn ${fmt.f1(last.update_sec)}s · ${kStepsHr}`;

  // KPI 3: Best Test Score
  document.getElementById("evalCountPill").textContent = `${evals.length} tests`;
  if (bestEval) {
    document.getElementById("kpiBestEval").textContent = `${fmt.f1(bestEval.eval_damage_per_ep)} dmg`;
    document.getElementById("kpiBestEvalSub").textContent = `Cycle #${bestEval.update} · ${fmt.pct(bestEval.eval_win_rate)} win · ${fmt.f2(bestEval.eval_kills_per_ep)} kills`;
  } else {
    document.getElementById("kpiBestEval").textContent = "--";
    document.getElementById("kpiBestEvalSub").textContent = "Runs automatically every 10 cycles";
  }

  // KPI 4: Recent Gameplay
  document.getElementById("kpiTrain").textContent = `${fmt.f1(dmgEma[dmgEma.length - 1])} dmg`;
  const wRate = winEma[winEma.length - 1];
  const winPill = document.getElementById("winPill");
  winPill.textContent = `${fmt.pct(wRate)} win`;
  winPill.className = "pill " + (wRate != null && wRate >= 0.4 ? "ok" : "info");
  document.getElementById("kpiTrainSub").textContent = `Score ${fmt.f2(rewEma[rewEma.length - 1])} · ${fmt.f2(killEma[killEma.length - 1])} kills/rd`;

  // KPI 5: GPU
  const gpu = d.system?.gpu;
  if (gpu) {
    document.getElementById("kpiGpu").textContent = `${(gpu.mem_used_mb / 1024).toFixed(1)} / ${(gpu.mem_total_mb / 1024).toFixed(1)} GB`;
    const tp = document.getElementById("gpuTempPill");
    tp.textContent = `${Math.round(gpu.temp_c)}°C`;
    tp.className = "pill " + (gpu.temp_c > 80 ? "warn" : "ok");
    document.getElementById("kpiGpuSub").textContent = `RTX 5090 · ${Math.round(gpu.util_pct)}% busy · ${Math.round(gpu.power_w)}W`;
  }

  // KPI 6: Server Memory
  const ram = d.system?.ram;
  if (ram) {
    const usedG = (ram.used_mb / 1024).toFixed(1);
    const totG = (ram.total_mb / 1024).toFixed(1);
    const availG = (ram.avail_mb / 1024).toFixed(1);
    document.getElementById("kpiRam").textContent = `${usedG} / ${totG} GB`;
    const rp = document.getElementById("ramPill");
    const lowRam = ram.avail_mb < 2500;
    rp.textContent = lowRam ? "Low RAM" : `${availG} GB free`;
    rp.className = "pill " + (lowRam ? "warn" : "ok");
    const load1 = d.system.loadavg?.[0] ?? "--";
    const diskAvail = d.system.disk?.avail ?? "--";
    document.getElementById("kpiRamSub").textContent = `CPU load ${load1}/${d.system.vcpus ?? "?"} · ${diskAvail} disk free`;
  }

  document.getElementById("combatRange").textContent = recs.length ? `Cycles #${recs[0].update} to #${last.update}` : "";

  // Charts — Section 1: Gameplay
  renderChart("chart-reward", "leg-reward", recs, [
    { label: "Raw Cycle", color: C.blue, opacity: 0.22, width: 1, get: (r) => r.mean_ep_reward, hideLegend: true, fmt: fmt.f2 },
    { label: "Training Trend", color: C.blue, width: 2.3, ema: true, get: (r) => r.mean_ep_reward, fmt: fmt.f2 },
    { label: "Test Rounds", color: C.green, width: 2, dots: true, get: (r) => r.eval_mean_reward, fmt: fmt.f2 },
  ]);

  renderChart("chart-damage", "leg-damage", recs, [
    { label: "Raw Cycle", color: C.orange, opacity: 0.22, width: 1, get: (r) => r.mean_ep_damage, hideLegend: true, fmt: fmt.f1 },
    { label: "Training Trend", color: C.orange, width: 2.3, ema: true, get: (r) => r.mean_ep_damage, fmt: fmt.f1 },
    { label: "Test Rounds", color: C.purple, width: 2, dots: true, get: (r) => r.eval_damage_per_ep, fmt: fmt.f1 },
  ], { clampZeroMin: true, refLine: teacherDmg != null ? { y: teacherDmg, label: `teacher baseline (cycles 1–5) ${fmt.f1(teacherDmg)}` } : null });

  renderChart("chart-kd", "leg-kd", recs, [
    { label: "Train Kills", color: C.green, width: 2.2, ema: true, get: (r) => r.mean_ep_kills, fmt: fmt.f2 },
    { label: "Test Kills", color: C.cyan, width: 2, dots: true, get: (r) => r.eval_kills_per_ep, fmt: fmt.f2 },
    { label: "Train Deaths", color: C.red, width: 1.8, ema: true, get: (r) => r.mean_ep_deaths, fmt: fmt.f2 },
    { label: "Test Deaths", color: C.pink, width: 1.6, dash: "4,3", dots: true, dotR: 2.5, get: (r) => r.eval_deaths_per_ep, fmt: fmt.f2 },
  ], { clampZeroMin: true });

  renderChart("chart-winlen", "leg-winlen", recs, [
    { label: "Train Win %", color: C.blue, width: 2.2, ema: true, get: (r) => r.round_win_rate != null ? r.round_win_rate * 100 : null, fmt: (v) => fmt.f1(v) + "%" },
    { label: "Test Win %", color: C.green, width: 2, dots: true, get: (r) => r.eval_win_rate != null ? r.eval_win_rate * 100 : null, fmt: (v) => fmt.f1(v) + "%" },
    { label: "Survival (s)", color: C.amber, width: 1.6, dash: "4,3", ema: true, get: (r) => r.mean_ep_steps != null ? r.mean_ep_steps / 16 : null, fmt: (v) => fmt.f1(v) + "s" },
  ], { clampZeroMin: true });

  // Charts — Section 2: Speed & Bottlenecks
  renderChart("chart-hz", "leg-hz", recs, [
    { label: "Total Speed", color: C.green, width: 2.3, get: (r) => r.aggregate_step_hz ?? r.mean_step_hz, fmt: (v) => fmt.f1(v) + " /s" },
    { label: "Per Game", color: C.blue, width: 1.8, get: (r) => r.mean_per_worker_hz, fmt: (v) => fmt.f1(v) + " /s" },
  ], { clampZeroMin: true });

  renderChart("chart-cycle", "leg-cycle", recs, [
    { label: "Playing CS2", color: C.blue, width: 2.2, get: (r) => r.rollout_sec, fmt: (v) => fmt.f1(v) + "s" },
    { label: "GPU Learning", color: C.red, width: 2.2, get: (r) => r.update_sec, fmt: (v) => fmt.f2(v) + "s" },
  ], { clampZeroMin: true });

  if (isDagger) {
    document.getElementById("latTitle").innerHTML = `Teacher Handoff &amp; Visibility (%) <span class="help" tabindex="0" role="button" aria-label="More info" data-tip="Teacher % (beta) decays as the AI takes over control. Enemy Visible % is how often an enemy is in sight; Crosshair On % is how often the crosshair is directly on target.">?</span>`;
    document.getElementById("latHint").textContent = "Teacher control decay vs. enemy sightlines";
    renderChart("chart-lat", "leg-lat", recs, [
      { label: "Teacher %", color: C.purple, width: 2.2, get: (r) => r.beta != null ? r.beta * 100 : null, fmt: (v) => fmt.f1(v) + "%" },
      { label: "Enemy Visible", color: C.amber, width: 1.9, ema: true, get: (r) => r.vis_enemy_frac != null ? r.vis_enemy_frac * 100 : null, fmt: (v) => fmt.f1(v) + "%" },
      { label: "Crosshair On", color: C.green, width: 1.9, ema: true, get: (r) => r.crosshair_on_frac != null ? r.crosshair_on_frac * 100 : null, fmt: (v) => fmt.f1(v) + "%" },
    ], { clampZeroMin: true });

    // Charts — Section 3: DAgger Vision & Imitation Health
    document.getElementById("sec3Kicker").textContent = "03 / dagger vision & imitation";
    document.getElementById("sec3Desc").textContent = "Live DAgger vision grounding and imitation diagnostics. Healthy runs keep enemy detection sharp and firing selective.";
    document.getElementById("lossTitle").innerHTML = `Vision &amp; Selective Firing (%) <span class="dir-tag up">higher ↑</span> <span class="help" tabindex="0" role="button" aria-label="More info" data-tip="Enemy Heatmap (hm_peak) shows how strongly the AI spots enemies. Fire (Visible) should stay much higher than Fire (Empty) to confirm zero blind-firing.">?</span>`;
    document.getElementById("lossHint").textContent = "Enemy detection peak vs. visible & empty-frame fire rate";
    renderChart("chart-loss", "leg-loss", recs, [
      { label: "Enemy Heatmap", color: C.green, width: 2.3, ema: true, get: (r) => r.hm_peak != null ? r.hm_peak * 100 : null, fmt: (v) => fmt.f1(v) + "%" },
      { label: "Fire (Visible)", color: C.amber, width: 2.1, ema: true, get: (r) => r.fire_p_vis != null ? r.fire_p_vis * 100 : null, fmt: (v) => fmt.f1(v) + "%" },
      { label: "Fire (Empty)", color: C.red, width: 1.8, dash: "4,3", ema: true, get: (r) => r.fire_p_novis != null ? r.fire_p_novis * 100 : null, fmt: (v) => fmt.f1(v) + "%" },
    ], { clampZeroMin: true });

    document.getElementById("klTitle").innerHTML = `Aim Accuracy &amp; Turning <span class="dir-tag up">higher ↑</span> <span class="help" tabindex="0" role="button" aria-label="More info" data-tip="Aim Dir Acc % is how often the AI turns toward the visible enemy (target_dir_acc). Avg Turn is mean yaw turn magnitude in degrees (x10 on axis). Still Aim % is how often yaw is zero.">?</span>`;
    document.getElementById("klHint").textContent = "Target direction accuracy, still-aim %, and turn size";
    renderChart("chart-kl", "leg-kl", recs, [
      { label: "Aim Dir Acc", color: C.green, width: 2.3, ema: true, get: (r) => r.target_dir_acc != null ? r.target_dir_acc * 100 : null, fmt: (v) => fmt.f1(v) + "%" },
      { label: "Still Aim %", color: C.purple, width: 1.8, dash: "4,3", ema: true, get: (r) => r.p_yaw_zero != null ? r.p_yaw_zero * 100 : null, fmt: (v) => fmt.f1(v) + "%" },
      { label: "Avg Turn x10°", color: C.blue, width: 1.9, ema: true, get: (r) => r.abs_e_yaw != null ? r.abs_e_yaw * 10 : null, fmt: (v) => v != null ? fmt.f2(v / 10) + "°" : "--" },
    ], { clampZeroMin: true });

    document.getElementById("clipTitle").innerHTML = `Imitation &amp; Aux Losses <span class="dir-tag down">lower ↓</span> <span class="help" tabindex="0" role="button" aria-label="More info" data-tip="Action Loss tracks how closely the AI matches the teacher. Yaw Loss tracks horizontal aim error. Aux Loss x10 combines enemy heatmap, line-of-sight, and crosshair losses.">?</span>`;
    document.getElementById("clipHint").textContent = "Lower means closer teacher imitation & sharper vision heads";
    renderChart("chart-clip", "leg-clip", recs, [
      { label: "Action Loss", color: C.blue, width: 2.2, ema: true, get: (r) => r.action_loss, fmt: fmt.f2 },
      { label: "Yaw Loss", color: C.amber, width: 1.8, ema: true, get: (r) => r.yaw_loss, fmt: fmt.f2 },
      { label: "Aux x10", color: C.cyan, width: 1.8, ema: true, get: (r) => (r.aux_heatmap_loss != null || r.aux_enemy_los_loss != null) ? ((r.aux_heatmap_loss || 0) + (r.aux_enemy_los_loss || 0) + (r.aux_crosshair_enemy_loss || 0)) * 10 : null, fmt: (v) => v != null ? fmt.f3(v / 10) : "--" },
    ], { clampZeroMin: true });
  } else {
    document.getElementById("latTitle").innerHTML = `Delay per Game Tick (ms) <span class="dir-tag down">lower ↓</span> <span class="help" tabindex="0" role="button" aria-label="More info" data-tip="Milliseconds spent on each 16 Hz frame: AI Thinking (GPU model inference), Game Server (reading state), and Screen Capture (grabbing pixels).">?</span>`;
    document.getElementById("latHint").textContent = "AI thinking vs. game server vs. screen capture";
    renderChart("chart-lat", "leg-lat", recs, [
      { label: "AI Thinking", color: C.purple, width: 2.3, get: (r) => r.mean_batch_infer_ms, fmt: (v) => fmt.f1(v) + " ms" },
      { label: "Game Server", color: C.amber, width: 1.8, get: (r) => r.mean_server_ms, fmt: (v) => fmt.f1(v) + " ms" },
      { label: "Screen Grab", color: C.green, width: 1.8, get: (r) => r.mean_capture_ms, fmt: (v) => fmt.f1(v) + " ms" },
    ], { clampZeroMin: true });

    // Charts — Section 3: PPO Learning Health
    document.getElementById("sec3Kicker").textContent = "03 / ppo learning health";
    document.getElementById("sec3Desc").textContent = "Internal PPO training diagnostics. Healthy runs keep prediction error dropping and behavior drift steady.";
    document.getElementById("lossTitle").innerHTML = `Prediction Error (Critic Loss) <span class="dir-tag down">lower ↓</span> <span class="help" tabindex="0" role="button" aria-label="More info" data-tip="Measures how accurately the Critic network predicts future round outcomes. Dropping smoothly means the AI understands what good play looks like.">?</span>`;
    document.getElementById("lossHint").textContent = "Lower means the AI predicts round outcomes better";
    renderChart("chart-loss", "leg-loss", recs, [
      { label: "Critic Error", color: C.red, width: 2.3, ema: true, get: (r) => r.vf_loss, fmt: fmt.f4 },
      { label: "Policy Loss", color: C.blue, width: 1.8, ema: true, get: (r) => r.pg_loss, fmt: fmt.f4 },
    ]);

    document.getElementById("klTitle").innerHTML = `Behavior Drift &amp; Randomness <span class="help" tabindex="0" role="button" aria-label="More info" data-tip="Baseline Drift (KL to Stage 2b) measures how far the AI has moved from its pro-demo starting behavior. Randomness (Entropy) shows whether it is still exploring actions rather than getting stuck.">?</span>`;
    document.getElementById("klHint").textContent = "Distance from pro-demo baseline + action variety";
    renderChart("chart-kl", "leg-kl", recs, [
      { label: "Baseline Drift", color: C.blue, width: 2.2, get: (r) => r.kl_to_stage2b, fmt: fmt.f3 },
      { label: "Step Shift", color: C.amber, width: 1.8, get: (r) => r.approx_kl, fmt: fmt.f3 },
      { label: "Variety / 10", color: C.lime, width: 1.8, get: (r) => r.entropy != null ? r.entropy / 10 : null, fmt: fmt.f3 },
    ], { clampZeroMin: true });

    document.getElementById("clipTitle").innerHTML = `Update Aggressiveness <span class="help" tabindex="0" role="button" aria-label="More info" data-tip="Clipped % shows how often PPO's safety brake triggered (10%–35% is normal; >50% means step size is too large). Signal Spread is how much reward varied across actions.">?</span>`;
    document.getElementById("clipHint").textContent = "PPO safety-brake rate (10%–35% is healthy)";
    renderChart("chart-clip", "leg-clip", recs, [
      { label: "Clipped %", color: C.purple, width: 2.2, ema: true, get: (r) => r.clip_frac != null ? r.clip_frac * 100 : null, fmt: (v) => fmt.f1(v) + "%" },
      { label: "Signal Spread x100", color: C.cyan, width: 1.8, ema: true, get: (r) => r.adv_std != null ? r.adv_std * 100 : null, fmt: (v) => v != null ? fmt.f3(v / 100) : "--" },
    ], { clampZeroMin: true });
  }

  // Recent table
  document.getElementById("thCol4").textContent = isDagger ? "Teacher %" : "AI Think";
  document.getElementById("thCol10").textContent = isDagger ? "HM Peak" : "Pred Err";
  document.getElementById("thCol11").textContent = isDagger ? "Fire V/N" : "Drift";
  const rows = (state.tableMode === "eval" ? evals : recs).slice(-20).reverse();
  document.getElementById("recentBody").innerHTML = rows.map((r) => {
    const isEval = r.eval_damage_per_ep != null || r.eval_mean_reward != null;
    const col4 = isDagger ? fmt.pct(r.beta) : `${fmt.f1(r.mean_batch_infer_ms)}ms`;
    const col10 = isDagger ? fmt.f2(r.hm_peak) : fmt.f4(r.vf_loss);
    const col11 = isDagger ? `${fmt.pct(r.fire_p_vis)} / ${fmt.pct(r.fire_p_novis)}` : fmt.f3(r.kl_to_stage2b);
    return `<tr class="${isEval ? "eval-row" : ""}">
      <td>#${r.update ?? "--"}</td>
      <td>${fmt.int(r.global_env_steps)}</td>
      <td>${fmt.f1(r.aggregate_step_hz ?? r.mean_step_hz)}</td>
      <td>${col4}</td>
      <td>${fmt.f2(r.update_sec)}s</td>
      <td>${fmt.f2(r.mean_ep_reward)}</td>
      <td>${fmt.f1(r.mean_ep_damage)}</td>
      <td>${fmt.f2(r.mean_ep_kills)}</td>
      <td>${fmt.pct(r.round_win_rate)}</td>
      <td>${col10}</td>
      <td>${col11}</td>
      <td>${r.eval_damage_per_ep != null ? fmt.f1(r.eval_damage_per_ep) : ""}</td>
      <td>${r.eval_mean_reward != null ? fmt.f2(r.eval_mean_reward) : ""}</td>
      <td>${r.eval_win_rate != null ? fmt.pct(r.eval_win_rate) : ""}</td>
    </tr>`;
  }).join("");

  // Raw fields + checkpoints drawer
  const ckpts = (d.checkpoints || []).map((c) => `${c.name} (${c.mb} MB)`).join(" · ");
  document.getElementById("ckptSummary").textContent = `${(d.checkpoints || []).length} saved models · ${Object.keys(last).length} raw metrics`;
  document.getElementById("ckptRow").textContent = ckpts ? "Saved checkpoints: " + ckpts : "No checkpoints saved yet";
  const keys = Object.keys(last).filter((k) => k !== "timestamp").sort();
  document.getElementById("rawGrid").innerHTML = keys.map((k) => {
    const val = last[k];
    const s = typeof val === "number" ? (Math.abs(val) >= 100 ? fmt.f1(val) : fmt.f4(val)) : String(val);
    return `<div class="raw-cell"><span>${esc(k)}</span><span>${esc(s)}</span></div>`;
  }).join("");

  // Log tail drawer
  const logBox = document.getElementById("logBox");
  const atBottom = logBox.scrollHeight - logBox.scrollTop - logBox.clientHeight < 40;
  logBox.textContent = d.log_tail || "(train.log empty or missing)";
  if (atBottom) logBox.scrollTop = logBox.scrollHeight;
  document.getElementById("logMeta").textContent = d.log_tail ? `${d.log_tail.split("\n").length} recent lines` : "empty";
}

function setCardHeader(chartId, titleHtml, hintText) {
  const card = document.getElementById(chartId)?.closest(".card");
  if (!card) return;
  const t = card.querySelector(".card-title");
  const h = card.querySelector(".card-hint");
  if (t) t.innerHTML = titleHtml;
  if (h) h.textContent = hintText;
}

function setKpiLabel(valId, labelText) {
  const kpi = document.getElementById(valId)?.closest(".kpi");
  const lbl = kpi?.querySelector(".kpi-label");
  if (lbl) lbl.textContent = labelText;
}

function renderEyesRL(d, snap) {
  const recs = d.records || [];
  const last = recs[recs.length - 1] || {};
  const stages = d.stages || [];
  const arena = d.arena || {};
  const scriptedElo = arena.scripted_elo ?? 1000;
  const eyesV1Elo = arena.eyes_v1_elo ?? 575.7;

  const totalTarget = d.total_target_frames || 319488;
  const totalDone = d.total_done_frames || last.global_env_steps || 0;
  const pctDone = totalTarget > 0 ? Math.min(100, Math.round((totalDone / totalTarget) * 100)) : 0;

  const activeStage = stages.find((s) => s.status === "running")
    || stages.slice().reverse().find((s) => s.iter > 0)
    || stages[0];

  const bestScripted = recs.reduce((b, r) => (r.vs_scripted_win != null && (!b || r.vs_scripted_win > b.vs_scripted_win || (r.vs_scripted_win === b.vs_scripted_win && (r.vs_scripted_dmg ?? -1e9) > (b.vs_scripted_dmg ?? -1e9)))) ? r : b, null);
  const bestAggr = recs.reduce((b, r) => (r.vs_aggressive_win != null && (!b || r.vs_aggressive_win > b.vs_aggressive_win || (r.vs_aggressive_win === b.vs_aggressive_win && (r.vs_aggressive_dmg ?? -1e9) > (b.vs_aggressive_dmg ?? -1e9)))) ? r : b, null);
  const bestEloRec = recs.reduce((b, r) => (r.est_arena_elo != null && (!b || r.est_arena_elo > b.est_arena_elo)) ? r : b, null);

  // Top bar & Footer
  const topK = document.querySelector(".top-stat-k");
  if (topK) topK.textContent = "M5 Ultra · Metal";
  const footSpan = document.querySelector(".foot span:first-child");
  if (footSpan) footSpan.textContent = "eyes-rl v2 live monitor · Apple Silicon M5 Ultra · hillclimb_log.json + live stdout";

  // Hero summary
  const stageDesc = activeStage ? `<strong>${esc(activeStage.label)}</strong> (${activeStage.iter}/${activeStage.total})` : esc(d.active_run);
  const statusSentence = d.pid_alive
    ? `<strong>Actively training</strong> <strong>${esc(d.active_run)}</strong> · ${stageDesc}`
    : `<strong>${esc(d.active_run)}</strong> (${d.pid_alive ? "live" : "paused/completed"}) · ${stageDesc}`;
  const fpsSentence = last.fps != null ? ` · <strong>${fmt.f1(last.fps)} fps</strong> (${fmt.int(totalDone)} frames)` : "";
  const evalSentence = last.vs_scripted_win != null
    ? ` · Latest 1v1: vs_scripted <strong>${(last.vs_scripted_win * 100).toFixed(1)}% (${last.vs_scripted_dmg >= 0 ? "+" : ""}${fmt.f1(last.vs_scripted_dmg)})</strong>, vs_aggr <strong>${(last.vs_aggressive_win * 100).toFixed(1)}% (${last.vs_aggressive_dmg >= 0 ? "+" : ""}${fmt.f1(last.vs_aggressive_dmg)})</strong>`
    : "";
  document.getElementById("summaryBar").innerHTML = `<span>${statusSentence}${fpsSentence}${evalSentence}.</span>`;

  document.querySelector(".hero-step-k").textContent = activeStage ? activeStage.short.toLowerCase() : "eval";
  document.getElementById("heroStep").textContent = activeStage ? `${activeStage.iter}/${activeStage.total}` : `#${recs.length}`;
  document.getElementById("heroProgress").style.width = pctDone + "%";

  // KPI 1: Pipeline Progress
  setKpiLabel("kpiProgress", "Hillclimb Progress");
  const pidPill = document.getElementById("pidPill");
  pidPill.textContent = d.pid_alive ? "● Training" : "Idle";
  pidPill.title = d.pid ? `PID ${d.pid}` : "No active hillclimb process";
  pidPill.className = "pill " + (d.pid_alive ? "ok" : "warn");
  document.getElementById("kpiProgress").textContent = `${(totalDone / 1000).toFixed(1)}k / ${(totalTarget / 1000).toFixed(0)}k`;
  document.getElementById("kpiProgressSub").textContent = `${pctDone}% of Stage A+B+C · ${recs.length} evals logged`;

  // KPI 2: Throughput (FPS)
  setKpiLabel("kpiHz", "Metal 3D Throughput");
  document.getElementById("kpiHz").textContent = last.fps != null ? `${fmt.f1(last.fps)} fps` : "--";
  const wPill = document.getElementById("workersPill");
  wPill.textContent = `${last.num_workers || 16} Envs`;
  wPill.className = "pill ok";
  const kHr = last.fps != null ? `${((last.fps * 3600) / 1000).toFixed(0)}k frames/hr` : "--";
  document.getElementById("kpiHzSub").textContent = `Aim ${fmt.f4(last.aim_loss)} · Btn ${fmt.f4(last.btn_loss)} · ${kHr}`;

  // KPI 3: vs Scripted
  setKpiLabel("kpiBestEval", "vs Scripted (1v1)");
  const sPill = document.getElementById("evalCountPill");
  sPill.textContent = last.vs_scripted_dmg != null ? `${last.vs_scripted_dmg >= 0 ? "+" : ""}${fmt.f1(last.vs_scripted_dmg)} dmg` : "--";
  sPill.className = "pill " + ((last.vs_scripted_win ?? 0) >= 0.4 ? "ok" : "info");
  document.getElementById("kpiBestEval").textContent = last.vs_scripted_win != null ? `${(last.vs_scripted_win * 100).toFixed(1)}%` : "--";
  document.getElementById("kpiBestEvalSub").textContent = bestScripted
    ? `Best: ${(bestScripted.vs_scripted_win * 100).toFixed(1)}% (${bestScripted.vs_scripted_dmg >= 0 ? "+" : ""}${fmt.f1(bestScripted.vs_scripted_dmg)} dmg)`
    : "Waiting for first eval";

  // KPI 4: vs Aggressive
  setKpiLabel("kpiTrain", "vs Aggressive (1v1)");
  const aPill = document.getElementById("winPill");
  aPill.textContent = last.vs_aggressive_dmg != null ? `${last.vs_aggressive_dmg >= 0 ? "+" : ""}${fmt.f1(last.vs_aggressive_dmg)} dmg` : "--";
  aPill.className = "pill " + ((last.vs_aggressive_win ?? 0) >= 0.4 ? "ok" : "info");
  document.getElementById("kpiTrain").textContent = last.vs_aggressive_win != null ? `${(last.vs_aggressive_win * 100).toFixed(1)}%` : "--";
  document.getElementById("kpiTrainSub").textContent = bestAggr
    ? `Best: ${(bestAggr.vs_aggressive_win * 100).toFixed(1)}% (${bestAggr.vs_aggressive_dmg >= 0 ? "+" : ""}${fmt.f1(bestAggr.vs_aggressive_dmg)} dmg)`
    : "Waiting for first eval";

  // KPI 5: 1v1 Arena Elo
  setKpiLabel("kpiGpu", "1v1 Arena Elo");
  const eloPill = document.getElementById("gpuTempPill");
  const curElo = last.est_arena_elo;
  const deltaV1 = curElo != null ? curElo - eyesV1Elo : null;
  eloPill.textContent = deltaV1 != null ? `${deltaV1 >= 0 ? "+" : ""}${fmt.f0 ? Math.round(deltaV1) : Math.round(deltaV1)} vs v1` : `v1: ${Math.round(eyesV1Elo)}`;
  eloPill.className = "pill " + (deltaV1 != null && deltaV1 >= 0 ? "ok" : "info");
  document.getElementById("kpiGpu").textContent = curElo != null ? `${Math.round(curElo)} Elo` : `${Math.round(eyesV1Elo)} (v1)`;
  document.getElementById("kpiGpuSub").textContent = `Best est: ${bestEloRec ? Math.round(bestEloRec.est_arena_elo) : "--"} · Scripted: ${Math.round(scriptedElo)}`;

  // KPI 6: Unified Memory (M5 Ultra)
  setKpiLabel("kpiRam", "Unified Memory");
  const ram = d.system?.ram;
  if (ram) {
    const usedG = (ram.used_mb / 1024).toFixed(1);
    const totG = (ram.total_mb / 1024).toFixed(0);
    const availG = (ram.avail_mb / 1024).toFixed(1);
    document.getElementById("kpiRam").textContent = `${usedG} / ${totG} GB`;
    const rp = document.getElementById("ramPill");
    rp.textContent = `${availG} GB free`;
    rp.className = "pill " + (ram.avail_mb < 4096 ? "warn" : "ok");
    const load1 = d.system.loadavg?.[0] ?? "--";
    const diskAvail = d.system.disk?.avail ?? "--";
    document.getElementById("kpiRamSub").textContent = `Load ${load1}/${d.system.vcpus ?? "?"} · ${diskAvail} disk free`;
  }

  // Stage A / B / C Progress Strip (reuses #healthStrip)
  const strip = document.getElementById("healthStrip");
  strip.hidden = !stages.length;
  if (stages.length) {
    const headSpan = strip.querySelector(".health-head > span:first-child");
    if (headSpan) headSpan.textContent = "Eyes-RL V2 Multi-Stage Pipeline (Stage A → Stage B → Stage C)";
    document.getElementById("healthMeta").textContent = `${fmt.int(totalDone)} / ${fmt.int(totalTarget)} frames (${pctDone}%)`;
    document.getElementById("healthGrid").innerHTML = stages.map((st) => {
      const cls = st.status === "done" ? "ok" : (st.status === "running" ? "warn" : "");
      const pct = st.total > 0 ? Math.round((st.iter / st.total) * 100) : 0;
      const badge = st.status === "done" ? "DONE" : (st.status === "running" ? "RUNNING" : (st.status === "paused" ? "PAUSED" : "PENDING"));
      const fpsStr = st.fps != null ? ` · ${fmt.f1(st.fps)} fps` : "";
      const bestStr = st.best_wr != null ? `Best 1v1: ${(st.best_wr * 100).toFixed(1)}% (${st.best_dmg >= 0 ? "+" : ""}${fmt.f1(st.best_dmg)} dmg)` : `Target: ${fmt.int(st.target_frames)} frames`;
      return `<div class="hc ${cls}"><span class="hc-dot"></span><div class="hc-body">
        <div class="hc-label">${esc(st.label)} <span class="pill ${cls || "info"}">${badge}</span></div>
        <div class="hc-val">${st.iter}/${st.total} (${pct}%) · ${fmt.int(st.frames)} fr${fpsStr}</div>
        <div class="hc-note">${bestStr}</div>
      </div></div>`;
    }).join("");
  }

  // Section 1: 1v1 Eval & Arena Elo
  document.querySelector("#gameplay .sec-kicker").textContent = "01 / 1v1 combat eval & elo";
  document.querySelector("#gameplay .sec-title").textContent = "Eyes-RL V2 1v1 Eval & Arena Elo";
  document.querySelector("#gameplay .sec-desc").textContent = "Live 1v1 cover-duel evaluations against Scripted Default and Aggressive opponents on 3D Metal Dust II, plus 1v1 Arena Elo trajectory.";
  document.getElementById("combatRange").textContent = recs.length ? `${recs.length} evals · ${fmt.int(totalDone)} frames` : "Waiting for first eval";

  setCardHeader("chart-reward", `1v1 Win Rate vs Opponents (%) <span class="dir-tag up">higher ↑</span>`, "vs_scripted (blue), vs_aggressive (orange), and combined mean (green)");
  renderChart("chart-reward", "leg-reward", recs, [
    { label: "vs Scripted", color: C.blue, width: 2.3, dots: true, get: (r) => r.vs_scripted_win != null ? r.vs_scripted_win * 100 : null, fmt: (v) => fmt.f1(v) + "%" },
    { label: "vs Aggressive", color: C.orange, width: 2.3, dots: true, get: (r) => r.vs_aggressive_win != null ? r.vs_aggressive_win * 100 : null, fmt: (v) => fmt.f1(v) + "%" },
    { label: "Mean 1v1", color: C.green, width: 1.8, dash: "4,3", get: (r) => r.mean_eval_win != null ? r.mean_eval_win * 100 : null, fmt: (v) => fmt.f1(v) + "%" },
  ], { clampZeroMin: true, refLine: { y: 50, label: "50% parity" } });

  setCardHeader("chart-damage", `1v1 Damage Diff vs Opponents (HP) <span class="dir-tag up">higher ↑</span>`, "Net HP damage diff per round (positive = out-damaging opponent)");
  renderChart("chart-damage", "leg-damage", recs, [
    { label: "vs Scripted", color: C.blue, width: 2.3, dots: true, get: (r) => r.vs_scripted_dmg, fmt: (v) => (v >= 0 ? "+" : "") + fmt.f1(v) },
    { label: "vs Aggressive", color: C.orange, width: 2.3, dots: true, get: (r) => r.vs_aggressive_dmg, fmt: (v) => (v >= 0 ? "+" : "") + fmt.f1(v) },
    { label: "Mean Diff", color: C.green, width: 1.8, dash: "4,3", get: (r) => r.mean_eval_dmg, fmt: (v) => (v >= 0 ? "+" : "") + fmt.f1(v) },
  ], { refLine: { y: 0, label: "0 HP even" } });

  setCardHeader("chart-kd", `1v1 Arena Elo History <span class="dir-tag up">higher ↑</span>`, `Estimated Elo anchored to scripted_default (${Math.round(scriptedElo)}) & aggressive (${Math.round(arena.aggressive_elo ?? 1031)})`);
  const maxElo = bestEloRec ? bestEloRec.est_arena_elo : 0;
  const eloRef = maxElo >= 750
    ? { y: scriptedElo, label: `scripted_default (${Math.round(scriptedElo)})` }
    : { y: eyesV1Elo, label: `eyes_rl v1 (${Math.round(eyesV1Elo)})` };
  renderChart("chart-kd", "leg-kd", recs, [
    { label: "Est. Arena Elo", color: C.purple, width: 2.4, dots: true, get: (r) => r.est_arena_elo, fmt: (v) => fmt.int(v) },
  ], { refLine: eloRef });

  setCardHeader("chart-winlen", `Teacher Handoff (β) & Stage C Combat Win %`, "DAgger teacher β decay (purple) and Stage C live PPO combat win % (green)");
  renderChart("chart-winlen", "leg-winlen", recs, [
    { label: "Teacher β %", color: C.purple, width: 2.2, dots: true, get: (r) => r.beta != null ? r.beta * 100 : null, fmt: (v) => fmt.f1(v) + "%" },
    { label: "PPO Combat %", color: C.green, width: 2.2, dots: true, get: (r) => r.combat_win_pct, fmt: (v) => fmt.f1(v) + "%" },
  ], { clampZeroMin: true });

  // Section 2: Throughput & Frames
  document.querySelector("#speed .sec-title").textContent = "Metal 3D Speed & Stage Progress";
  document.querySelector("#speed .sec-desc").textContent = "Apple Silicon M5 Ultra end-to-end 3D Metal rendering + FrozenEyes + Brain throughput.";

  setCardHeader("chart-hz", `Training Throughput (FPS) <span class="dir-tag up">higher ↑</span>`, "End-to-end 3D Metal frames per second across 16 parallel envs");
  renderChart("chart-hz", "leg-hz", recs, [
    { label: "FPS", color: C.green, width: 2.3, dots: true, get: (r) => r.fps, fmt: (v) => fmt.f1(v) + " fps" },
  ], { clampZeroMin: true });

  setCardHeader("chart-cycle", `Cumulative 3D Metal Frames (k) <span class="dir-tag up">higher ↑</span>`, "Total online 3D frames seen across Stage A, B, and C");
  renderChart("chart-cycle", "leg-cycle", recs, [
    { label: "Total Frames", color: C.blue, width: 2.3, dots: true, get: (r) => r.global_env_steps != null ? r.global_env_steps / 1000 : null, fmt: (v) => fmt.f1(v) + "k" },
    { label: "Stage Frames", color: C.cyan, width: 1.8, dash: "4,3", get: (r) => r.stage_frames != null ? r.stage_frames / 1000 : null, fmt: (v) => fmt.f1(v) + "k" },
  ], { clampZeroMin: true });

  setCardHeader("chart-lat", `Stage Progress (%)`, "Current stage completion percentage per eval");
  renderChart("chart-lat", "leg-lat", recs, [
    { label: "Stage %", color: C.cyan, width: 2.2, dots: true, get: (r) => r.stage_pct, fmt: (v) => fmt.f1(v) + "%" },
  ], { clampZeroMin: true, yMax: 105 });

  // Section 3: Training Losses (Aim SmoothL1 & Button BCE)
  document.getElementById("sec3Kicker").textContent = "03 / imitation & policy losses";
  document.getElementById("sec3Title").textContent = "Aim SmoothL1 & Button BCE Losses";
  document.getElementById("sec3Desc").textContent = "DAgger supervised losses on pixel flicks (Aim SmoothL1, 5× combat-weighted) and fire/strafe/crouch buttons (Button BCE).";

  document.getElementById("lossTitle").innerHTML = `Aim SmoothL1 Loss <span class="dir-tag down">lower ↓</span>`;
  document.getElementById("lossHint").textContent = "Combat-weighted yaw/pitch flick & spray pull-down SmoothL1 loss";
  renderChart("chart-loss", "leg-loss", recs, [
    { label: "Aim SmoothL1", color: C.cyan, width: 2.4, dots: true, get: (r) => r.aim_loss, fmt: fmt.f4 },
  ], { clampZeroMin: true });

  document.getElementById("klTitle").innerHTML = `Button BCE Loss <span class="dir-tag down">lower ↓</span>`;
  document.getElementById("klHint").textContent = "Binary cross-entropy on fire, WASD counter-strafe, crouch, reload";
  renderChart("chart-kl", "leg-kl", recs, [
    { label: "Button BCE", color: C.amber, width: 2.4, dots: true, get: (r) => r.btn_loss, fmt: fmt.f4 },
  ], { clampZeroMin: true });

  document.getElementById("clipTitle").innerHTML = `Combined 1v1 Win vs Elo <span class="dir-tag up">higher ↑</span>`;
  document.getElementById("clipHint").textContent = "Average 1v1 win % against Scripted + Aggressive";
  renderChart("chart-clip", "leg-clip", recs, [
    { label: "Mean 1v1 Win", color: C.green, width: 2.3, dots: true, get: (r) => r.mean_eval_win != null ? r.mean_eval_win * 100 : null, fmt: (v) => fmt.f1(v) + "%" },
  ], { clampZeroMin: true });

  // Section 4: Eval History Table
  const theadRow = document.querySelector("#cycles + .card thead tr");
  if (theadRow) {
    theadRow.innerHTML = `<th>Eval</th><th>Stage</th><th>Iter</th><th>Frames</th><th>FPS</th><th>β</th><th>Aim Loss</th><th>Btn Loss</th><th>vs Scripted</th><th>Scripted Dmg</th><th>vs Aggr</th><th>Aggr Dmg</th><th>Combat %</th><th>Est Elo</th>`;
  }
  const rows = recs.slice(-30).reverse();
  document.getElementById("recentBody").innerHTML = rows.map((r) => `
    <tr class="eval-row">
      <td>#${r.update ?? "--"}</td>
      <td>${esc(r.stage_short || r.stage || "--")}</td>
      <td>${r.stage_iter ?? "--"}/${r.stage_total ?? "--"}</td>
      <td>${fmt.int(r.global_env_steps)}</td>
      <td>${r.fps != null ? fmt.f1(r.fps) : "--"}</td>
      <td>${r.beta != null ? fmt.f2(r.beta) : "--"}</td>
      <td>${r.aim_loss != null ? fmt.f4(r.aim_loss) : "--"}</td>
      <td>${r.btn_loss != null ? fmt.f4(r.btn_loss) : "--"}</td>
      <td>${r.vs_scripted_win != null ? (r.vs_scripted_win * 100).toFixed(1) + "%" : "--"}</td>
      <td>${r.vs_scripted_dmg != null ? (r.vs_scripted_dmg >= 0 ? "+" : "") + fmt.f1(r.vs_scripted_dmg) : "--"}</td>
      <td>${r.vs_aggressive_win != null ? (r.vs_aggressive_win * 100).toFixed(1) + "%" : "--"}</td>
      <td>${r.vs_aggressive_dmg != null ? (r.vs_aggressive_dmg >= 0 ? "+" : "") + fmt.f1(r.vs_aggressive_dmg) : "--"}</td>
      <td>${r.combat_win_pct != null ? fmt.f1(r.combat_win_pct) + "%" : "--"}</td>
      <td>${r.est_arena_elo != null ? fmt.int(r.est_arena_elo) : "--"}</td>
    </tr>`).join("");

  // Checkpoints + Arena Leaderboard Drawer
  const ckpts = (d.checkpoints || []).map((c) => `${c.name} (${c.mb} MB)`).join(" · ");
  const arenaModels = arena.models || [];
  document.getElementById("ckptSummary").textContent = `${(d.checkpoints || []).length} checkpoints · ${arenaModels.length} Arena models`;
  document.getElementById("ckptRow").textContent = ckpts ? "Saved checkpoints: " + ckpts : "No checkpoints saved yet";
  const rawCells = [];
  for (const m of arenaModels) {
    const wr = m.win_rate != null ? `${(m.win_rate * 100).toFixed(1)}%` : "--";
    const dmg = m.mean_damage_diff != null ? `${m.mean_damage_diff >= 0 ? "+" : ""}${fmt.f1(m.mean_damage_diff)}` : "--";
    rawCells.push(`<div class="raw-cell"><span>#${m.rank ?? "-"} ${esc(m.model)}</span><span>${m.elo != null ? Math.round(m.elo) : "--"} Elo · ${wr} (${dmg})</span></div>`);
  }
  for (const k of Object.keys(last).filter((k) => k !== "timestamp").sort()) {
    const val = last[k];
    const s = typeof val === "number" ? (Math.abs(val) >= 100 ? fmt.f1(val) : fmt.f4(val)) : String(val);
    rawCells.push(`<div class="raw-cell"><span>${esc(k)}</span><span>${esc(s)}</span></div>`);
  }
  document.getElementById("rawGrid").innerHTML = rawCells.join("");

  // Log tail drawer
  const logBox = document.getElementById("logBox");
  const atBottom = logBox.scrollHeight - logBox.scrollTop - logBox.clientHeight < 40;
  logBox.textContent = d.log_tail || "(live training log empty or missing)";
  if (atBottom) logBox.scrollTop = logBox.scrollHeight;
  document.getElementById("logMeta").textContent = d.log_tail ? `${d.log_tail.split("\n").length} recent lines` : "empty";
}

let fetchSeq = 0;
function renderHealth(recs, evals, teacherDmg) {
  const tail = recs.slice(-5);
  const avg = (k) => {
    const v = tail.map((r) => r[k]).filter((x) => x != null && isFinite(x));
    return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null;
  };
  const checks = [];
  const fv = avg("fire_p_vis"), fn = avg("fire_p_novis");
  if (fv != null && fn != null) {
    const ratio = fv / Math.max(fn, 1e-3);
    checks.push({
      label: "Selective fire", st: fv >= 0.30 && fn <= 0.01 ? "ok" : (fv < 0.10 || ratio < 3 ? "bad" : "warn"),
      val: `${fmt.pct(fv)} visible vs ${(fn * 100).toFixed(1)}% empty · ${ratio.toFixed(0)}×`,
      note: "Healthy: ≥30% when visible, ≤1% on empty frames (>30×)",
    });
  }
  const lastEval = evals.length ? evals[evals.length - 1] : null;
  if (teacherDmg != null && lastEval && lastEval.eval_damage_per_ep != null) {
    const best = evals.reduce((b, e) => (e.eval_damage_per_ep ?? -1) > (b.eval_damage_per_ep ?? -1) ? e : b, lastEval);
    checks.push({
      label: "Student vs teacher", st: lastEval.eval_damage_per_ep >= teacherDmg ? "ok" : "warn",
      val: `eval ${fmt.f1(lastEval.eval_damage_per_ep)} vs teacher ${fmt.f1(teacherDmg)} dmg`,
      note: `Latest test #${lastEval.update} · best ${fmt.f1(best.eval_damage_per_ep)} at #${best.update}`,
    });
  }
  const vis = avg("vis_enemy_frac");
  if (vis != null) {
    checks.push({
      label: "Enemy in sight", st: vis < 0.15 ? "warn" : "ok",
      val: `${(vis * 100).toFixed(1)}% of frames`,
      note: "Below 15% suggests workers stuck on walls (mid doors, B tunnels)",
    });
  }
  const ent = avg("entropy");
  if (ent != null) {
    checks.push({
      label: "Policy entropy", st: ent > 2.5 ? "bad" : (ent > 2.2 ? "warn" : "ok"),
      val: fmt.f2(ent), note: "Masked combat PPO should stay < 2.2; 2.5–3.7 matched v4–v8 collapse",
    });
  }
  const kl = avg("kl_ref") ?? avg("kl_to_stage2b");
  if (kl != null) {
    checks.push({ label: "Prior drift (KL)", st: kl > 0.25 ? "warn" : "ok", val: fmt.f3(kl), note: "Flag above 0.25, especially early" });
  }
  const vf = avg("vf_loss");
  if (vf != null) {
    checks.push({ label: "Critic loss", st: vf > 0.05 ? "warn" : "ok", val: fmt.f4(vf), note: "Flag above 0.05 once actor updates unfreeze" });
  }
  const strip = document.getElementById("healthStrip");
  strip.hidden = !checks.length;
  if (!checks.length) return;
  const counts = { ok: 0, warn: 0, bad: 0 };
  checks.forEach((c) => counts[c.st]++);
  document.getElementById("healthMeta").textContent =
    `${counts.ok} ok · ${counts.warn} watch · ${counts.bad} alert · last 5 cycles`;
  document.getElementById("healthGrid").innerHTML = checks.map((c) =>
    `<div class="hc ${c.st}"><span class="hc-dot"></span><div class="hc-body">
      <div class="hc-label">${c.label}</div>
      <div class="hc-val">${c.val}</div>
      <div class="hc-note">${c.note}</div>
    </div></div>`).join("");
}

async function fetchState(force = false) {
  const seq = ++fetchSeq;
  const q = new URLSearchParams();
  if (state.run) q.set("run", state.run);
  if (force) q.set("force", "1");
  try {
    const res = await fetch("/api/state?" + q.toString(), { cache: "no-store" });
    const snap = await res.json();
    if (seq !== fetchSeq) return;
    state.payload = snap;
    renderAll(snap);
  } catch (err) {
    if (seq !== fetchSeq) return;
    document.getElementById("statusDot").className = "dot err";
    document.getElementById("errBanner").style.display = "block";
    document.getElementById("errBanner").textContent = "Dashboard API unreachable: " + err;
  }
}

function resetTimer() {
  if (state.timer) clearInterval(state.timer);
  state.timer = null;
  if (state.pollMs > 0) {
    state.timer = setInterval(() => fetchState(false), state.pollMs);
  }
}

document.getElementById("runSelect").addEventListener("change", (e) => {
  state.run = e.target.value;
  fetchState(true);
});
document.getElementById("xAxisSelect").addEventListener("change", (e) => {
  state.xAxis = e.target.value;
  if (state.payload) renderAll(state.payload);
});
document.getElementById("smoothSelect").addEventListener("change", (e) => {
  state.emaSpan = Number(e.target.value);
  if (state.payload) renderAll(state.payload);
});
document.getElementById("pollSelect").addEventListener("change", (e) => {
  state.pollMs = Number(e.target.value);
  resetTimer();
});
document.getElementById("refreshBtn").addEventListener("click", () => fetchState(true));
document.getElementById("tabRecent").addEventListener("click", () => {
  state.tableMode = "recent";
  document.getElementById("tabRecent").classList.add("active");
  document.getElementById("tabEvalOnly").classList.remove("active");
  if (state.payload) renderAll(state.payload);
});
document.getElementById("tabEvalOnly").addEventListener("click", () => {
  state.tableMode = "eval";
  document.getElementById("tabEvalOnly").classList.add("active");
  document.getElementById("tabRecent").classList.remove("active");
  if (state.payload) renderAll(state.payload);
});
let resizeTimer = null;
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => {
    if (state.payload && window.innerWidth !== state.lastWidth) {
      renderAll(state.payload, true);
    }
  }, 150);
});

fetchState(false).then(() => {
  const age = state.payload && state.payload.fetched_at ? (Date.now() / 1000 - state.payload.fetched_at) : Infinity;
  if (!state.payload || !state.payload.data || age > 3) {
    fetchState(true);
  }
});
resetTimer();

// Video Replays (Section 5)
const rp = { items: [], sel: null, rate: 1 };
const rpEl = (id) => document.getElementById(id);
const rpNum = (v, d) => (typeof v === "number" && isFinite(v)) ? v.toFixed(d) : "--";
const rpPct = (v) => (typeof v === "number" && isFinite(v)) ? (v * 100).toFixed(0) + "%" : "--";
function rpDur(s) {
  if (typeof s !== "number" || !isFinite(s)) return "--";
  return Math.floor(s / 60) + ":" + String(Math.round(s % 60)).padStart(2, "0");
}
function rpWhen(t) {
  if (t == null) return "";
  const d = new Date(typeof t === "number" ? t * 1000 : t);
  return isNaN(d) ? String(t) : d.toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
}
function rpNode(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
}

function rpRenderList() {
  const list = rpEl("rpList");
  list.replaceChildren();
  for (const it of rp.items) {
    const b = rpNode("button", "rp-item");
    b.type = "button";
    b.setAttribute("role", "option");
    b.setAttribute("aria-selected", String(it.file === rp.sel));
    const top = rpNode("div", "rp-item-top");
    top.append(rpNode("span", "", it.checkpoint || it.file), rpNode("span", "", rpWhen(it.timestamp)));
    const fpsTag = (typeof it.fps === "number" && it.fps >= 30) ? " · " + Math.round(it.fps) + "fps" : "";
    const sub = rpNode("div", "rp-item-sub",
      rpNum(it.eval_dmg_per_ep, 1) + " dmg · " + rpNum(it.eval_kills_per_ep, 2) + " k · " +
      rpPct(it.eval_win_rate) + " win · " + rpDur(it.duration_s) + fpsTag);
    b.append(top, sub);
    b.addEventListener("click", () => rpSelect(it.file, true));
    list.append(b);
  }
}

function rpSelect(file, autoplay) {
  const it = rp.items.find((r) => r.file === file);
  if (!it) return;
  rp.sel = file;
  const url = "/replays/" + encodeURIComponent(file);
  const v = rpEl("rpVideo");
  if (v.dataset.file !== file) {
    v.dataset.file = file;
    v.src = url;
    v.defaultPlaybackRate = rp.rate;
    v.playbackRate = rp.rate;
    if (autoplay) v.play().catch(() => {});
  }
  rpEl("rpName").textContent = file;
  const dl = rpEl("rpDownload");
  dl.href = url;
  dl.setAttribute("download", file);

  const stats = [
    ["ckpt", "Checkpoint", it.checkpoint || "--"],
    ["dmg", "Dmg / ep", rpNum(it.eval_dmg_per_ep, 1)],
    ["kills", "Kills / ep", rpNum(it.eval_kills_per_ep, 2)],
    ["win", "Win rate", rpPct(it.eval_win_rate)],
    ["", "Episodes", it.episodes != null ? String(it.episodes) : "--"],
    ["", "FPS", it.fps != null ? Math.round(it.fps) + (it.hq_mode ? " HQ" : "") : "--"],
    ["", "Length", rpDur(it.duration_s)],
    ["", "Size", rpNum(it.size_mb, 1) + " MB"],
  ];
  const box = rpEl("rpStats");
  box.replaceChildren();
  for (const [cls, label, val] of stats) {
    const p = rpNode("span", "rp-stat " + cls, label + " ");
    p.title = label + ": " + val;
    p.append(rpNode("b", "", val));
    box.append(p);
  }
  const activeIdx = rp.items.indexOf(it);
  Array.from(rpEl("rpList").children).forEach((b, idx) => {
    b.setAttribute("aria-selected", String(idx === activeIdx));
  });
}

function rpShow(mode, title, sub) {
  rpEl("rpLayout").hidden = mode !== "list";
  const e = rpEl("rpEmpty");
  e.hidden = mode === "list";
  e.classList.toggle("err", mode === "err");
  if (mode === "err") {
    e.querySelector(".rp-empty-title").textContent = title;
    e.querySelector(".rp-empty-sub").textContent = sub;
  } else if (mode === "empty") {
    e.querySelector(".rp-empty-title").textContent = "No replays yet";
    e.querySelector(".rp-empty-sub").innerHTML = 'Record one with <code>python scripts/record_eval_reel.py</code>. Files appear here from <code>runs/replays/</code>.';
  }
}

function openReplay(file) {
  rpSelect(file, false);
  const v = rpEl("rpVideo");
  v.currentTime = 0;
  v.play().catch(() => {});
  document.getElementById("replays").scrollIntoView({ behavior: "smooth", block: "start" });
}

async function rpFetch() {
  const btn = rpEl("rpRefresh");
  btn.setAttribute("aria-busy", "true");
  try {
    const res = await fetch("/api/replays", { cache: "no-store" });
    if (!res.ok) throw new Error("HTTP " + res.status);
    const data = await res.json();
    rp.items = Array.isArray(data) ? data : (data.replays || []);
    const sig = rp.items.map((r) => `${r.file}:${r.run}:${r.update}`).join("|");
    if (sig !== state.replaySig) {
      state.replaySig = sig;
      state.replays = rp.items;
      if (state.payload) renderAll(state.payload, true);
    }
    rpEl("rpCount").textContent = rp.items.length + (rp.items.length === 1 ? " replay" : " replays");
    if (!rp.items.length) { rpShow("empty"); return; }
    rpShow("list");
    if (!rp.items.some((r) => r.file === rp.sel)) rp.sel = rp.items[0].file;
    rpRenderList();
    rpSelect(rp.sel, false);
  } catch (err) {
    if (!rp.items.length) rpShow("err", "Could not load replays", String(err.message || err));
  } finally {
    btn.removeAttribute("aria-busy");
  }
}

document.querySelectorAll(".rp-rate").forEach((b) => b.addEventListener("click", () => {
  rp.rate = parseFloat(b.dataset.rate);
  const v = rpEl("rpVideo");
  v.defaultPlaybackRate = rp.rate;
  v.playbackRate = rp.rate;
  document.querySelectorAll(".rp-rate").forEach((x) => x.classList.toggle("active", x === b));
}));
rpEl("rpRefresh").addEventListener("click", rpFetch);
rpFetch();
setInterval(() => { if (rpEl("rpVideo").paused) rpFetch(); }, 60000);
</script>
</body>
</html>
"""


def list_replays(replays_dir: Path) -> list[dict[str, Any]]:
    """Scan local replays directory for .mp4 files and merge companion .json metadata."""
    items: list[dict[str, Any]] = []
    if not replays_dir.exists() or not replays_dir.is_dir():
        return items

    for mp4 in replays_dir.glob("*.mp4"):
        if not mp4.is_file():
            continue
        try:
            st = mp4.stat()
        except OSError:
            continue
        meta: dict[str, Any] = {}
        sidecar = mp4.with_suffix(".json")
        if sidecar.is_file():
            try:
                loaded = json.loads(sidecar.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    meta = loaded
            except Exception:
                pass
        checkpoint = str(meta.get("checkpoint") or "")
        replay_run = checkpoint.split("/", 1)[0] if "/" in checkpoint else None
        replay_update = meta.get("update")
        if not isinstance(replay_update, int):
            m = re.search(r"update_(\d+)", checkpoint)
            replay_update = int(m.group(1)) if m else None
        items.append(
            {
                "file": mp4.name,
                "checkpoint": meta.get("checkpoint") or mp4.stem,
                "eval_dmg_per_ep": meta.get("eval_dmg_per_ep"),
                "eval_kills_per_ep": meta.get("eval_kills_per_ep"),
                "eval_win_rate": meta.get("eval_win_rate"),
                "episodes": meta.get("episodes"),
                "fps": meta.get("fps"),
                "hq_mode": bool(meta.get("hq_mode", False)),
                "duration_s": meta.get("duration_s"),
                "size_mb": round(st.st_size / (1024.0 * 1024.0), 2),
                "timestamp": meta.get("timestamp", st.st_mtime),
                "run": replay_run,
                "update": replay_update,
            }
        )

    items.sort(key=lambda r: float(r["timestamp"]) if isinstance(r["timestamp"], (int, float)) else 0.0, reverse=True)
    return items


def _parse_byte_range(range_header: str, file_size: int) -> tuple[int, int] | None:
    """Parse a single HTTP `Range: bytes=start-end` header; return (start, end) inclusive or None."""
    if not range_header.startswith("bytes="):
        return None
    spec = range_header[len("bytes=") :].split(",", 1)[0].strip()
    if "-" not in spec:
        return None
    start_s, end_s = spec.split("-", 1)
    start_s, end_s = start_s.strip(), end_s.strip()
    try:
        if start_s == "":
            suffix = int(end_s)
            if suffix <= 0:
                return None
            start = max(0, file_size - suffix)
            end = file_size - 1
        else:
            start = int(start_s)
            end = int(end_s) if end_s else file_size - 1
    except ValueError:
        return None
    if start < 0 or start >= file_size:
        return None
    end = min(end, file_size - 1)
    if end < start:
        return None
    return start, end


def make_handler(poller: RemotePoller, replays_dir: Path) -> type[BaseHTTPRequestHandler]:
    html_bytes = DASHBOARD_HTML.encode("utf-8")
    html_gzip = gzip.compress(html_bytes, compresslevel=6)
    replays_root = replays_dir.resolve()

    class DashboardHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _accepts_gzip(self) -> bool:
            enc = self.headers.get("Accept-Encoding", "")
            for part in enc.split(","):
                pieces = [p.strip().lower() for p in part.split(";")]
                if not pieces or pieces[0] != "gzip":
                    continue
                q = 1.0
                for param in pieces[1:]:
                    if param.startswith("q="):
                        try:
                            q = float(param[2:])
                        except ValueError:
                            q = 0.0
                return q > 0.0
            return False

        def _send_bytes(
            self,
            body: bytes,
            content_type: str,
            *,
            cache_control: str | None = "no-store",
            precompressed_gzip: bytes | None = None,
        ) -> None:
            use_gzip = self._accepts_gzip()
            payload = (
                (precompressed_gzip if precompressed_gzip is not None else gzip.compress(body, compresslevel=5))
                if use_gzip
                else body
            )
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            if cache_control:
                self.send_header("Cache-Control", cache_control)
            self.send_header("Vary", "Accept-Encoding")
            if use_gzip:
                self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            if self.command == "HEAD":
                return
            try:
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError):
                return

        def _serve_replay(self, raw_name: str, *, head_only: bool = False) -> None:
            name = unquote(raw_name)
            if not name or "/" in name or "\\" in name or name in (".", "..") or not name.endswith(".mp4"):
                self.send_error(HTTPStatus.NOT_FOUND, "Not Found")
                return
            try:
                target = (replays_root / name).resolve()
            except (OSError, ValueError):
                self.send_error(HTTPStatus.NOT_FOUND, "Not Found")
                return
            if target.parent != replays_root or not target.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "Not Found")
                return

            file_size = target.stat().st_size
            range_hdr = self.headers.get("Range")
            if range_hdr:
                parsed_range = _parse_byte_range(range_hdr, file_size)
                if parsed_range is None:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{file_size}")
                    self.send_header("Accept-Ranges", "bytes")
                    self.end_headers()
                    return
                start, end = parsed_range
                length = end - start + 1
                self.send_response(HTTPStatus.PARTIAL_CONTENT)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
                self.send_header("Content-Length", str(length))
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
            else:
                start = 0
                length = file_size
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(length))
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()

            if head_only:
                return

            try:
                with target.open("rb") as f:
                    f.seek(start)
                    remaining = length
                    while remaining > 0:
                        chunk = f.read(min(65536, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                return

        def do_HEAD(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path.startswith("/replays/"):
                self._serve_replay(parsed.path[len("/replays/") :], head_only=True)
                return
            self.do_GET()

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                self._send_bytes(html_bytes, "text/html; charset=utf-8", precompressed_gzip=html_gzip)
                return

            if parsed.path == "/api/state":
                qs = parse_qs(parsed.query)
                req_run = qs.get("run", [None])[0]
                force = qs.get("force", ["0"])[0] == "1"
                snap = poller.get_snapshot(requested_run=req_run, force=force)
                body = json.dumps(snap, separators=(",", ":")).encode("utf-8")
                self._send_bytes(body, "application/json; charset=utf-8")
                return

            if parsed.path == "/api/replays":
                replays = list_replays(replays_root)
                body = json.dumps({"replays": replays}, separators=(",", ":")).encode("utf-8")
                self._send_bytes(body, "application/json; charset=utf-8")
                return

            if parsed.path.startswith("/replays/"):
                self._serve_replay(parsed.path[len("/replays/") :], head_only=False)
                return

            if parsed.path == "/health":
                body = b'{"ok":true}'
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(body)
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

    return DashboardHandler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live read-only CS2 PPO / Eyes-RL training dashboard.")
    parser.add_argument("--host", default="0.0.0.0", help="Bind address (default: 0.0.0.0 for Tailscale access).")
    parser.add_argument("--port", type=int, default=8910, help="HTTP port (default: 8910).")
    parser.add_argument(
        "--mode",
        choices=("remote", "local"),
        default="remote",
        help="Telemetry source: 'remote' (Vast.ai SSH) or 'local' (M5 Ultra outputs/eyes_rl*).",
    )
    parser.add_argument(
        "--local-outputs",
        default=DEFAULT_LOCAL_OUTPUTS_DIR,
        help="Local outputs directory containing eyes_rl* runs (used with --mode local).",
    )
    parser.add_argument(
        "--live-log",
        default="",
        help="Optional live stdout training log path to parse alongside hillclimb_log.json (used with --mode local).",
    )
    parser.add_argument(
        "--leaderboard",
        default=DEFAULT_LEADERBOARD_PATH,
        help="Path to StrikeBench V2 leaderboard.json for 1v1 Arena Elo anchors.",
    )
    parser.add_argument("--ssh-host", default=DEFAULT_SSH_HOST, help="Remote SSH user@host.")
    parser.add_argument("--ssh-port", type=int, default=DEFAULT_SSH_PORT, help="Remote SSH port.")
    parser.add_argument("--ssh-key", default=DEFAULT_SSH_KEY, help="Path to SSH private key.")
    parser.add_argument("--remote-runs-dir", default=DEFAULT_REMOTE_RUNS_DIR, help="Remote runs directory.")
    parser.add_argument("--run", default=DEFAULT_RUN_NAME, help="Default run folder name.")
    parser.add_argument("--replays-dir", default=DEFAULT_REPLAYS_DIR, help="Local directory containing .mp4 replays.")
    parser.add_argument("--poll-interval", type=float, default=5.0, help="Background poll interval in seconds.")
    parser.add_argument(
        "--box-file",
        default=DEFAULT_BOX_FILE,
        help="JSON {ssh_host, ssh_port, run?} re-read before every poll; overrides --ssh-host/--ssh-port "
        "when present ('' to disable). Written by scripts/provision_vast_fleet.sh.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "local":
        poller: Any = LocalEyesRLPoller(
            outputs_dir=args.local_outputs,
            default_run=args.run or "eyes_rl_v2",
            live_log=args.live_log or None,
            leaderboard_path=args.leaderboard or None,
            poll_interval=args.poll_interval,
        )
        poller.start()
        replays_dir = Path(args.replays_dir)
        server = ThreadingHTTPServer((args.host, args.port), make_handler(poller, replays_dir))
        print(
            f"Eyes-RL V2 Live Dashboard listening on http://{args.host}:{args.port} "
            f"(local outputs={args.local_outputs}, live_log={args.live_log or 'none'})",
            flush=True,
        )
    else:
        poller = RemotePoller(
            ssh_host=args.ssh_host,
            ssh_port=args.ssh_port,
            ssh_key=args.ssh_key,
            remote_runs_dir=args.remote_runs_dir,
            default_run=args.run,
            poll_interval=args.poll_interval,
            box_file=args.box_file or None,
        )
        poller.refresh_target()
        poller.start()
        replays_dir = Path(args.replays_dir)
        server = ThreadingHTTPServer((args.host, args.port), make_handler(poller, replays_dir))
        print(
            f"CS2 Live Dashboard listening on http://{args.host}:{args.port} "
            f"(polling {poller.ssh_host}:{poller.ssh_port}; box file {args.box_file or 'off'})",
            flush=True,
        )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        poller.stop()


if __name__ == "__main__":
    main()
