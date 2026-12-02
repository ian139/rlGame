"""Map radar/mesh assets and their HTTP routes in the sandbox viewer."""

from __future__ import annotations

import gzip
import json
import struct
import threading
import urllib.error
import urllib.request
import zlib
from pathlib import Path

import numpy as np
import pytest

from cs2rl.eval._sandbox_ui import render_sandbox_html
from cs2rl.eval.map_assets import (
    MapAssetStore,
    read_awmh_header,
    read_awmh_mesh,
    resolve_map_assets_dir,
    write_awmh_mesh,
)
from cs2rl.eval.sandbox import SandboxProviderRegistry, SandboxService, create_sandbox_server


def _png(width: int, height: int) -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    raw = b"".join(b"\x00" + b"\x00" * (4 * width) for _ in range(height))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


_VERTS = np.array([[0, 0, 0], [100, 0, 0], [0, 100, 0], [0, 0, 50]], dtype=np.float32)
_TRIS = np.array([[0, 1, 2], [0, 1, 3]], dtype=np.uint32)


def _make_release(root: Path) -> Path:
    (root / "radars").mkdir(parents=True)
    (root / "radars" / "de_test.png").write_bytes(_png(8, 8))
    (root / "radars" / "de_test_lower.png").write_bytes(_png(8, 8))
    (root / "map_data.json").write_text(
        json.dumps(
            {
                "de_test": {
                    "pos_x": -400.0,
                    "pos_y": 600.0,
                    "scale": 5.0,
                    "verticalsections": {
                        "default": {"AltitudeMax": "10000", "AltitudeMin": "-100"},
                        "lower": {"AltitudeMax": "-100", "AltitudeMin": "-10000"},
                    },
                }
            }
        )
    )
    write_awmh_mesh(root / "geometry" / "de_test.mesh", _VERTS, _TRIS)
    return root


def test_awmh_round_trip_and_validation(tmp_path: Path) -> None:
    path = write_awmh_mesh(tmp_path / "m.mesh", _VERTS, _TRIS)
    mesh = read_awmh_mesh(path)
    np.testing.assert_array_equal(mesh.vertices, _VERTS)
    np.testing.assert_array_equal(mesh.triangles, _TRIS)
    raw = path.read_bytes()
    assert read_awmh_header(raw) == (4, 2)

    with pytest.raises(ValueError, match="magic"):
        read_awmh_header(b"NOPE" + raw[4:])
    with pytest.raises(ValueError, match="size mismatch"):
        read_awmh_header(raw[:-4])
    bad = write_awmh_mesh(tmp_path / "bad.mesh", _VERTS, np.array([[0, 1, 9]], dtype=np.uint32))
    with pytest.raises(ValueError, match="out of range"):
        read_awmh_mesh(bad)


def test_describe_gives_calibration_levels_and_mesh_bounds(tmp_path: Path) -> None:
    store = MapAssetStore(_make_release(tmp_path / "rel"))
    assert store.available
    assert store.list_maps() == ["de_test"]

    info = store.describe("de_test")
    radar = info["radar"]
    # World bounds follow px = (x - pos_x) / scale, py = (pos_y - y) / scale over an 8x8 image.
    assert radar["bounds"] == {"min_x": -400.0, "max_x": -360.0, "min_y": 560.0, "max_y": 600.0}
    assert [lv["name"] for lv in radar["levels"]] == ["default", "lower"]
    assert radar["levels"][1]["z_max"] == -100.0
    assert radar["levels"][1]["url"] == "/api/maps/de_test/radar/lower"
    assert info["mesh"]["n_triangles"] == 2
    assert info["mesh"]["bounds"] == {"min": [0.0, 0.0, 0.0], "max": [100.0, 100.0, 50.0]}

    assert store.describe("de_other") == {"map": "de_other", "radar": None, "mesh": None}
    with pytest.raises(KeyError):
        store.describe("../etc")
    with pytest.raises(KeyError):
        store.radar_png("de_test", "../../x")
    with pytest.raises(KeyError):
        store.mesh_bytes("de_other")


def test_missing_assets_are_reported_not_fatal(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("CS2RL_MAP_ASSETS", str(_make_release(tmp_path / "env_rel")))
    assert resolve_map_assets_dir() == tmp_path / "env_rel"
    with pytest.raises(FileNotFoundError):
        resolve_map_assets_dir(tmp_path / "does_not_exist")

    empty = MapAssetStore(None)
    assert not empty.available
    assert empty.list_maps() == []
    assert empty.describe("de_test") == {"map": "de_test", "radar": None, "mesh": None}


class _EmptyStore:
    release = "1k"
    cache_dir = Path(".")
    tick_stride = 4

    def list_matches(self, **_: object) -> list[dict[str, object]]:
        return []


def test_map_routes_over_http(tmp_path: Path) -> None:
    assets = MapAssetStore(_make_release(tmp_path / "rel"))
    service = SandboxService(_EmptyStore(), SandboxProviderRegistry(), map_assets=assets)  # type: ignore[arg-type]
    server = create_sandbox_server(service, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        caps = json.loads(urllib.request.urlopen(f"{base}/api/capabilities").read())
        assert caps["map_assets"]["available"] is True
        assert caps["map_assets"]["maps"] == ["de_test"]

        info = json.loads(urllib.request.urlopen(f"{base}/api/maps/de_test").read())
        assert info["radar"]["scale"] == 5.0

        resp = urllib.request.urlopen(f"{base}{info['radar']['levels'][1]['url']}")
        assert resp.headers["Content-Type"] == "image/png"
        assert resp.read() == (tmp_path / "rel" / "radars" / "de_test_lower.png").read_bytes()

        req = urllib.request.Request(f"{base}/api/maps/de_test/mesh", headers={"Accept-Encoding": "gzip"})
        resp = urllib.request.urlopen(req)
        assert resp.headers["Content-Encoding"] == "gzip"
        assert read_awmh_header(gzip.decompress(resp.read())) == (4, 2)

        for bad in ("/api/maps/de_missing/mesh", "/api/maps/..%2F..%2Fetc/mesh"):
            with pytest.raises(urllib.error.HTTPError) as exc:
                urllib.request.urlopen(f"{base}{bad}")
            assert exc.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_page_embeds_3d_view_script() -> None:
    html = render_sandbox_html()
    assert "__MAP3D_SCRIPT__" not in html
    assert 'id="map3dCanvas"' in html
    assert 'getContext("webgl2"' in html


def test_names_with_trailing_newline_are_rejected(tmp_path: Path) -> None:
    store = MapAssetStore(_make_release(tmp_path / "rel"))
    with pytest.raises(KeyError):
        store.describe("de_test\n")


def test_utility_intervals_pair_expiry_by_entity_and_fall_back() -> None:
    import pandas as pd

    from cs2rl.eval.sandbox import _extract_dropped_bomb_coords, _extract_utility

    ticks = np.arange(1000, 3000, 4, dtype=np.int64)
    events = pd.DataFrame(
        [
            # Smoke 7 expires at tick 1400; smoke 8 has no expiry and uses the 18 s fallback.
            {"tick": 1100, "event": "smokegrenade_detonate", "event_x": 10.0, "event_y": 20.0,
             "event_z": 30.0, "entity_id": 7},
            {"tick": 1400, "event": "smokegrenade_expired", "event_x": 10.0, "event_y": 20.0,
             "event_z": 30.0, "entity_id": 7},
            {"tick": 1200, "event": "smokegrenade_detonate", "event_x": 1.0, "event_y": 2.0,
             "event_z": 3.0, "entity_id": 8},
            {"tick": 1300, "event": "hegrenade_detonate", "event_x": 5.0, "event_y": 6.0,
             "event_z": 7.0, "entity_id": 9},
            # Outside the round's tick range: ignored.
            {"tick": 5000, "event": "flashbang_detonate", "event_x": 0.0, "event_y": 0.0,
             "event_z": 0.0, "entity_id": 10},
            {"tick": 1500, "event": "bomb_dropped", "player_x": 100.0, "player_y": 200.0,
             "player_z": -50.0, "entity_id": None},
        ]
    )
    util = sorted(_extract_utility(events, ticks=ticks), key=lambda u: u["start_step"])
    assert [u["kind"] for u in util] == ["smoke", "smoke", "he"]
    paired, fallback, he = util
    assert (paired["start_step"], paired["end_step"]) == (25, 100)
    assert (paired["x"], paired["y"], paired["z"]) == (10.0, 20.0, 30.0)
    assert fallback["end_step"] == 338  # 18 s fallback: tick 1200 + 1152 = 2352
    assert he["end_step"] - he["start_step"] == 8  # 0.5 s at 64 ticks/s, stride 4

    _, _, bz, valid = _extract_dropped_bomb_coords(events, ticks=ticks)
    assert not valid[124] and valid[125]
    assert bz[125] == -50.0


def test_corrupt_mesh_is_a_server_error_and_gzip_is_cached(tmp_path: Path) -> None:
    from cs2rl.eval.map_assets import MapAssetError

    root = _make_release(tmp_path / "rel")
    store = MapAssetStore(root)
    first = store.mesh_gzip("de_test")
    assert store.mesh_gzip("de_test") is first  # served from cache
    assert gzip.decompress(first) == (root / "geometry" / "de_test.mesh").read_bytes()

    (root / "geometry" / "de_bad.mesh").write_bytes(b"AWMH" + b"\x00" * 7)
    with pytest.raises(MapAssetError):
        store.mesh_bytes("de_bad")

    service = SandboxService(_EmptyStore(), SandboxProviderRegistry(), map_assets=store)  # type: ignore[arg-type]
    server = create_sandbox_server(service, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}/api/maps/de_bad/mesh")
        assert exc.value.code == 500
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
