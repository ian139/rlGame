"""The live dashboard follows the current box from a file, without a restart."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "live_dashboard.py"
_SPEC = importlib.util.spec_from_file_location("live_dashboard", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
dash = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(dash)


def _poller(box_file: Path) -> object:
    p = dash.RemotePoller(
        ssh_host="root@old",
        ssh_port=1,
        ssh_key="/dev/null",
        remote_runs_dir="/root/rlGame/runs",
        default_run="",
        poll_interval=5.0,
        box_file=str(box_file),
    )
    p._close_master = lambda: None  # no real ssh in tests
    return p


def test_box_file_switches_host_port_and_run(tmp_path: Path) -> None:
    box = tmp_path / "current_box.json"
    p = _poller(box)
    assert p.refresh_target() is False  # no file yet: keep CLI target
    assert (p.ssh_host, p.ssh_port) == ("root@old", 1)

    box.write_text(json.dumps({"ssh_host": "root@1.2.3.4", "ssh_port": 2222}))
    p._cache["x"] = {"data": {}, "fetched_at": 0.0}
    assert p.refresh_target() is True
    assert (p.ssh_host, p.ssh_port) == ("root@1.2.3.4", 2222)
    assert p._cache == {}  # data from the old box is dropped
    assert p.refresh_target() is False  # unchanged file is not re-applied

    box.write_text(json.dumps({"ssh_host": "root@1.2.3.4", "ssh_port": 2222, "run": "live_dagger_fl1"}))
    os.utime(box, (box.stat().st_atime, box.stat().st_mtime + 5))
    assert p.refresh_target() is True
    assert p._selected_run == "live_dagger_fl1"


def test_unreadable_box_file_keeps_target_and_reports(tmp_path: Path) -> None:
    box = tmp_path / "current_box.json"
    box.write_text("{not json")
    p = _poller(box)
    assert p.refresh_target() is False
    assert (p.ssh_host, p.ssh_port) == ("root@old", 1)
    assert "unreadable box file" in (p._last_error or "")
