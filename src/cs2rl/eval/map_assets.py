"""Map radar images and collision geometry for the sandbox viewer.

Reads an `awpy-data` release directory (the layout written by `uvx awpy get`):

    <root>/map_data.json          radar calibration per map (`pos_x`, `pos_y`, `scale`)
    <root>/radars/<map>.png       top-down radar image; `<map>_<level>.png` for extra levels
    <root>/geometry/<map>.mesh    collision triangles in the binary `AWMH` format

World coordinates are Source units, the same frame as the dataset's player positions. A world
point maps to radar pixels as `px = (x - pos_x) / scale`, `py = (pos_y - y) / scale`.

The assets are derived from the game's own files, so they stay outside the repository.
"""

from __future__ import annotations

import gzip
import json
import os
import re
import struct
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

AWMH_MAGIC = b"AWMH"
AWMH_HEADER_BYTES = 16
MAP_ASSETS_ENV = "CS2RL_MAP_ASSETS"
DEFAULT_MAP_ASSET_DIRS = (".cache/cs2_maps",)
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_SAFE_NAME = re.compile(r"[a-z0-9_]+")


class MapAssetError(RuntimeError):
    """A map asset file on disk is corrupt or unreadable."""


@dataclass(frozen=True)
class MapMesh:
    """Triangle soup for one map: `vertices` (N, 3) float32, `triangles` (M, 3) uint32."""

    vertices: np.ndarray
    triangles: np.ndarray


def read_awmh_header(raw: bytes) -> tuple[int, int]:
    """Return `(n_vertices, n_triangles)` from an `AWMH` buffer, validating its size."""
    if len(raw) < AWMH_HEADER_BYTES or raw[:4] != AWMH_MAGIC:
        raise ValueError("Not an AWMH mesh (bad magic)")
    version, n_vertices, n_triangles = struct.unpack_from("<III", raw, 4)
    if version != 1:
        raise ValueError(f"Unsupported AWMH version {version}")
    expected = AWMH_HEADER_BYTES + 12 * n_vertices + 12 * n_triangles
    if len(raw) != expected:
        raise ValueError(f"AWMH size mismatch: got {len(raw)} bytes, header implies {expected}")
    return int(n_vertices), int(n_triangles)


def read_awmh_mesh(path: str | Path) -> MapMesh:
    """Parse an `AWMH` mesh file into vertex and triangle arrays."""
    raw = Path(path).read_bytes()
    n_vertices, n_triangles = read_awmh_header(raw)
    vertices = np.frombuffer(raw, dtype="<f4", count=n_vertices * 3, offset=AWMH_HEADER_BYTES)
    triangles = np.frombuffer(
        raw,
        dtype="<u4",
        count=n_triangles * 3,
        offset=AWMH_HEADER_BYTES + 12 * n_vertices,
    )
    if n_triangles and int(triangles.max()) >= n_vertices:
        raise ValueError("AWMH triangle index out of range")
    return MapMesh(vertices=vertices.reshape(-1, 3), triangles=triangles.reshape(-1, 3))


def write_awmh_mesh(path: str | Path, vertices: np.ndarray, triangles: np.ndarray) -> Path:
    """Write vertex and triangle arrays as an `AWMH` mesh file."""
    verts = np.ascontiguousarray(vertices, dtype="<f4").reshape(-1, 3)
    tris = np.ascontiguousarray(triangles, dtype="<u4").reshape(-1, 3)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    header = AWMH_MAGIC + struct.pack("<III", 1, len(verts), len(tris))
    out.write_bytes(header + verts.tobytes() + tris.tobytes())
    return out


def _png_size(raw: bytes) -> tuple[int, int]:
    if len(raw) < 24 or raw[:8] != _PNG_SIGNATURE:
        raise ValueError("Not a PNG image")
    width, height = struct.unpack_from(">II", raw, 16)
    return int(width), int(height)


def _is_release_dir(path: Path) -> bool:
    return (path / "map_data.json").is_file() or (path / "geometry").is_dir()


def resolve_map_assets_dir(explicit: str | Path | None = None) -> Path | None:
    """Find a map asset directory.

    Order: the explicit path, `$CS2RL_MAP_ASSETS`, `.cache/cs2_maps`, then the newest release
    under `~/.awpy`. An explicit path that does not exist is an error, not a silent fallback.
    """
    if explicit is not None:
        path = Path(explicit).expanduser()
        if not _is_release_dir(path):
            raise FileNotFoundError(f"No map assets (map_data.json or geometry/) in {path}")
        return path

    candidates: list[Path] = []
    env_val = os.environ.get(MAP_ASSETS_ENV)
    if env_val:
        candidates.append(Path(env_val).expanduser())
    candidates.extend(Path(d) for d in DEFAULT_MAP_ASSET_DIRS)
    awpy_home = Path.home() / ".awpy"
    if awpy_home.is_dir():
        releases = [p for p in awpy_home.iterdir() if p.is_dir() and _is_release_dir(p)]
        # Release directories are named by numeric client version; newest first.
        candidates.extend(
            sorted(
                releases,
                key=lambda p: (p.name.isdigit(), int(p.name) if p.name.isdigit() else 0, p.name),
                reverse=True,
            )
        )
    for cand in candidates:
        if _is_release_dir(cand):
            return cand
    return None


class MapAssetStore:
    """Serves radar images, calibration and collision meshes for the sandbox viewer."""

    def __init__(self, root: str | Path | None) -> None:
        self.root = Path(root).expanduser() if root is not None else None
        self._lock = threading.Lock()
        self._map_data: dict[str, Any] | None = None
        self._mesh_info: dict[str, dict[str, Any]] = {}
        self._mesh_gzip: dict[str, tuple[float, bytes]] = {}

    @classmethod
    def discover(cls, explicit: str | Path | None = None) -> MapAssetStore:
        return cls(resolve_map_assets_dir(explicit))

    @property
    def available(self) -> bool:
        return self.root is not None

    def _check_name(self, name: str) -> str:
        if not _SAFE_NAME.fullmatch(name):
            raise KeyError(f"Invalid map or level name: {name!r}")
        return name

    def _load_map_data(self) -> dict[str, Any]:
        with self._lock:
            if self._map_data is None:
                data: dict[str, Any] = {}
                if self.root is not None:
                    path = self.root / "map_data.json"
                    if path.is_file():
                        loaded = json.loads(path.read_text(encoding="utf-8"))
                        if isinstance(loaded, dict):
                            data = loaded
                self._map_data = data
            return self._map_data

    def _radar_path(self, map_name: str, level: str) -> Path | None:
        if self.root is None:
            return None
        stem = map_name if level == "default" else f"{map_name}_{level}"
        path = self.root / "radars" / f"{stem}.png"
        return path if path.is_file() else None

    def _mesh_path(self, map_name: str) -> Path | None:
        if self.root is None:
            return None
        path = self.root / "geometry" / f"{map_name}.mesh"
        return path if path.is_file() else None

    def list_maps(self) -> list[str]:
        """Maps that have a radar image or a mesh."""
        if self.root is None:
            return []
        names: set[str] = set()
        for name in self._load_map_data():
            if self._radar_path(name, "default") is not None:
                names.add(name)
        geo_dir = self.root / "geometry"
        if geo_dir.is_dir():
            names.update(p.stem for p in geo_dir.glob("*.mesh"))
        return sorted(names)

    def _describe_radar(self, map_name: str) -> dict[str, Any] | None:
        cal = self._load_map_data().get(map_name)
        default_path = self._radar_path(map_name, "default")
        if not isinstance(cal, dict) or default_path is None:
            return None
        try:
            pos_x, pos_y, scale = float(cal["pos_x"]), float(cal["pos_y"]), float(cal["scale"])
        except (KeyError, TypeError, ValueError):
            return None
        if scale <= 0:
            return None
        try:
            width, height = _png_size(default_path.read_bytes()[:24])
        except ValueError as exc:
            raise MapAssetError(f"{default_path}: {exc}") from exc

        levels: list[dict[str, Any]] = []
        sections = cal.get("verticalsections")
        if isinstance(sections, dict):
            for level, span in sections.items():
                if not isinstance(span, dict) or not _SAFE_NAME.fullmatch(str(level)):
                    continue
                if self._radar_path(map_name, str(level)) is None:
                    continue
                try:
                    z_min, z_max = float(span["AltitudeMin"]), float(span["AltitudeMax"])
                except (KeyError, TypeError, ValueError):
                    continue
                levels.append({"name": str(level), "z_min": z_min, "z_max": z_max})
        if not any(lv["name"] == "default" for lv in levels):
            levels.insert(0, {"name": "default", "z_min": None, "z_max": None})
        for lv in levels:
            lv["url"] = f"/api/maps/{map_name}/radar/{lv['name']}"

        return {
            "pos_x": pos_x,
            "pos_y": pos_y,
            "scale": scale,
            "width": width,
            "height": height,
            "bounds": {
                "min_x": pos_x,
                "max_x": pos_x + width * scale,
                "min_y": pos_y - height * scale,
                "max_y": pos_y,
            },
            "levels": levels,
        }

    def _describe_mesh(self, map_name: str) -> dict[str, Any] | None:
        path = self._mesh_path(map_name)
        if path is None:
            return None
        with self._lock:
            cached = self._mesh_info.get(map_name)
        if cached is not None:
            return cached
        try:
            mesh = read_awmh_mesh(path)
        except ValueError as exc:
            raise MapAssetError(f"{path}: {exc}") from exc
        if len(mesh.vertices):
            lo = mesh.vertices.min(axis=0)
            hi = mesh.vertices.max(axis=0)
        else:
            lo = hi = np.zeros(3, dtype=np.float32)
        info = {
            "url": f"/api/maps/{map_name}/mesh",
            "format": "awmh1",
            "n_vertices": int(len(mesh.vertices)),
            "n_triangles": int(len(mesh.triangles)),
            "bounds": {
                "min": [round(float(v), 1) for v in lo],
                "max": [round(float(v), 1) for v in hi],
            },
        }
        with self._lock:
            self._mesh_info[map_name] = info
        return info

    def describe(self, map_name: str) -> dict[str, Any]:
        """Radar calibration and mesh summary for one map; either part is `None` if missing."""
        name = self._check_name(map_name)
        return {
            "map": name,
            "radar": self._describe_radar(name),
            "mesh": self._describe_mesh(name),
        }

    def radar_png(self, map_name: str, level: str = "default") -> bytes:
        path = self._radar_path(self._check_name(map_name), self._check_name(level))
        if path is None:
            raise KeyError(f"No radar image for map {map_name!r} level {level!r}")
        return path.read_bytes()

    def mesh_bytes(self, map_name: str) -> bytes:
        path = self._mesh_path(self._check_name(map_name))
        if path is None:
            raise KeyError(f"No mesh for map {map_name!r}")
        raw = path.read_bytes()
        try:
            read_awmh_header(raw)
        except ValueError as exc:
            raise MapAssetError(f"{path}: {exc}") from exc
        return raw

    def mesh_gzip(self, map_name: str) -> bytes:
        """Gzipped mesh bytes, cached per map until the file's mtime changes."""
        name = self._check_name(map_name)
        path = self._mesh_path(name)
        if path is None:
            raise KeyError(f"No mesh for map {map_name!r}")
        mtime = path.stat().st_mtime
        with self._lock:
            cached = self._mesh_gzip.get(name)
        if cached is not None and cached[0] == mtime:
            return cached[1]
        blob = gzip.compress(self.mesh_bytes(name), compresslevel=4)
        with self._lock:
            self._mesh_gzip[name] = (mtime, blob)
        return blob


__all__ = [
    "AWMH_MAGIC",
    "MAP_ASSETS_ENV",
    "MapAssetError",
    "MapAssetStore",
    "MapMesh",
    "read_awmh_header",
    "read_awmh_mesh",
    "resolve_map_assets_dir",
    "write_awmh_mesh",
]
