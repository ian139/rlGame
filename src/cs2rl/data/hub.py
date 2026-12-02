"""Cross-platform Hugging Face reader and bounded-LRU shard cache for CounterStrike-Dataset."""

from __future__ import annotations

import json
import os
import tarfile
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

DEFAULT_REPO_ID = "ArnieRamesh/CounterStrike-Dataset"


class BoundedShardCache:
    """Manages local downloaded WebDataset shards with an LRU byte cap."""

    def __init__(self, cache_dir: Path, max_bytes: int):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_bytes = int(max_bytes)

    def touch(self, path: Path) -> None:
        if path.exists():
            os.utime(path, None)

    def evict_if_needed(self, keep: set[Path] | None = None) -> list[Path]:
        """Evict least-recently-used `.tar` shards when total cached size exceeds `max_bytes`."""
        keep_resolved = {p.resolve() for p in (keep or set())}
        entries: list[tuple[float, int, Path]] = []
        total = 0
        for p in self.cache_dir.rglob("*.tar"):
            if not p.is_file() or p.is_symlink():
                continue
            st = p.stat()
            total += st.st_size
            entries.append((st.st_atime, st.st_size, p))

        if total <= self.max_bytes:
            return []

        entries.sort(key=lambda item: item[0])
        removed: list[Path] = []
        for _, size, path in entries:
            if total <= self.max_bytes:
                break
            if path.resolve() in keep_resolved:
                continue
            index_sidecar = path.with_suffix(path.suffix + ".idx.json")
            try:
                path.unlink(missing_ok=True)
                index_sidecar.unlink(missing_ok=True)
                total -= size
                removed.append(path)
            except OSError:
                continue
        return removed


class CounterStrikeHub:
    """Cross-platform metadata, Parquet label, and WebDataset shard access for CounterStrike-Dataset."""

    def __init__(
        self,
        repo_id: str = DEFAULT_REPO_ID,
        release: str = "1k",
        cache_dir: str | Path = ".cache/cs2",
        max_shard_cache_gb: float = 24.0,
        token: str | None = None,
        revision: str | None = None,
    ):
        if release not in ("recon", "1k", "10k", "25k"):
            raise ValueError(f"Unsupported release: {release!r}")
        self.repo_id = repo_id
        self.release = release
        self.cache_dir = Path(cache_dir).resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.token = token or os.environ.get("HF_TOKEN")
        self.revision = revision
        self.shard_cache = BoundedShardCache(
            self.cache_dir / "shards",
            max_bytes=int(max_shard_cache_gb * (1024**3)),
        )

        self._matches: pd.DataFrame | None = None
        self._rounds: pd.DataFrame | None = None
        self._clips: pd.DataFrame | None = None
        self._shards: pd.DataFrame | None = None
        self._release_matches: pd.DataFrame | None = None
        self._tar_index_mem: dict[str, dict[str, tuple[int, int]]] = {}
        self._sample_to_shard: dict[str, tuple[pd.Series, Path]] = {}

    def download(
        self,
        filename: str,
        *,
        local_dir: Path | None = None,
        revision: str | None = None,
    ) -> Path:
        """Download one file from the HF dataset repo into the local cache."""
        target_dir = local_dir or self.cache_dir
        eff_rev = revision if revision is not None else self.revision
        path = Path(
            hf_hub_download(
                repo_id=self.repo_id,
                filename=filename,
                repo_type="dataset",
                local_dir=str(target_dir),
                token=self.token,
                revision=eff_rev,
            )
        )
        if filename.endswith(".tar"):
            self.shard_cache.touch(path)
            self.shard_cache.evict_if_needed(keep={path})
        return path

    def hf_uri(self, filename: str) -> str:
        """Return `hf://datasets/<repo_id>/<filename>` URI for remote DuckDB queries."""
        return f"hf://datasets/{self.repo_id}/{filename}"

    @property
    def release_matches(self) -> pd.DataFrame:
        if self._release_matches is None:
            p = self.download(f"releases/{self.release}/matches.parquet")
            self._release_matches = pq.read_table(p).to_pandas()
        return self._release_matches

    @property
    def matches(self) -> pd.DataFrame:
        if self._matches is None:
            p = self.download("metadata/matches.parquet")
            df = pq.read_table(p).to_pandas()
            rel = self.release_matches[["match_id", "split"]]
            self._matches = df.merge(rel, on="match_id", how="inner")
        return self._matches

    @property
    def rounds(self) -> pd.DataFrame:
        if self._rounds is None:
            p = self.download("metadata/rounds.parquet")
            df = pq.read_table(p).to_pandas()
            valid_ids = set(self.release_matches["match_id"])
            self._rounds = df[df["match_id"].isin(valid_ids)].reset_index(drop=True)
        return self._rounds

    @property
    def clips(self) -> pd.DataFrame:
        if self._clips is None:
            p = self.download("metadata/clips.parquet")
            df = pq.read_table(p).to_pandas()
            rel = self.release_matches[["match_id", "split"]]
            self._clips = df.merge(rel, on="match_id", how="inner")
        return self._clips

    @property
    def shards(self) -> pd.DataFrame:
        if self._shards is None:
            p = self.download("indexes/shards.parquet")
            df = pq.read_table(p).to_pandas()
            rel = self.release_matches[["match_id", "split"]]
            self._shards = df.merge(rel, on="match_id", how="inner")
        return self._shards

    def split_match_ids(self, split: str | None = None, map_name: str | None = None) -> list[str]:
        """Return match IDs belonging to a release split (and optional map)."""
        df = self.matches
        if split is not None:
            if split not in ("train", "val", "test"):
                raise ValueError(f"split must be train, val, or test; got {split!r}")
            df = df[df["split"] == split]
        if map_name is not None:
            df = df[df["map"] == map_name]
        return df["match_id"].tolist()

    def match_map(self, match_id: str) -> str:
        rows = self.matches[self.matches["match_id"] == match_id]
        if rows.empty:
            raise KeyError(f"Unknown match_id in release {self.release!r}: {match_id}")
        return str(rows.iloc[0]["map"])

    def label_relpath(self, match_id: str, table: str) -> str:
        """Return HF relative path for a match's Parquet label/annotation table."""
        map_name = self.match_map(match_id)
        if table == "visibility":
            return f"annotations/map={map_name}/match={match_id}/visibility.parquet"
        if table in ("actions", "states", "events", "cameras", "poses"):
            return f"labels/map={map_name}/match={match_id}/{table}.parquet"
        raise ValueError(f"Unknown table: {table!r}")

    def download_table(
        self,
        match_id: str,
        table: str,
        revision: str | None = None,
    ) -> Path:
        return self.download(self.label_relpath(match_id, table), revision=revision)

    def tar_member_index(self, tar_path: Path) -> dict[str, tuple[int, int]]:
        """Return `{member_name: (offset_data, size)}` for O(1) reads, cached on disk."""
        key = str(tar_path.resolve())
        if key in self._tar_index_mem:
            return self._tar_index_mem[key]

        sidecar = tar_path.with_suffix(tar_path.suffix + ".idx.json")
        if sidecar.exists():
            raw = json.loads(sidecar.read_text())
            index = {k: (int(v[0]), int(v[1])) for k, v in raw.items()}
            self._tar_index_mem[key] = index
            return index

        index = {}
        with tarfile.open(tar_path, "r:") as archive:
            for member in archive:
                if member.isfile():
                    index[member.name] = (int(member.offset_data), int(member.size))

        tmp = sidecar.with_suffix(".tmp")
        tmp.write_text(json.dumps(index))
        os.replace(tmp, sidecar)
        self._tar_index_mem[key] = index
        return index

    def find_shard_for_sample(self, match_id: str, sample_key: str) -> tuple[pd.Series, Path, dict[str, tuple[int, int]]]:
        """Locate and download the base WebDataset `.tar` shard containing `sample_key`.

        Checks in-memory index and already-cached local shards first to avoid unnecessary downloads.
        """
        if sample_key in self._sample_to_shard:
            shard_row, tar_path = self._sample_to_shard[sample_key]
            if tar_path.exists():
                return shard_row, tar_path, self.tar_member_index(tar_path)
            del self._sample_to_shard[sample_key]

        match_shards = self.shards[self.shards["match_id"] == match_id].sort_values("file")
        if match_shards.empty:
            raise KeyError(f"No shards indexed for match {match_id}")
        target_member = f"{sample_key}.metadata.json"

        # First scan any shards already present locally on disk.
        uncached: list[pd.Series] = []
        for _, shard_row in match_shards.iterrows():
            rel = str(shard_row["file"])
            local_path = self.cache_dir / rel
            if local_path.exists():
                idx = self.tar_member_index(local_path)
                for member in idx:
                    if member.endswith(".metadata.json"):
                        self._sample_to_shard[member[: -len(".metadata.json")]] = (shard_row, local_path)
                if target_member in idx:
                    self.shard_cache.touch(local_path)
                    return shard_row, local_path, idx
            else:
                uncached.append(shard_row)

        # Download remaining shards only if not found locally.
        for shard_row in uncached:
            tar_path = self.download(str(shard_row["file"]))
            idx = self.tar_member_index(tar_path)
            for member in idx:
                if member.endswith(".metadata.json"):
                    self._sample_to_shard[member[: -len(".metadata.json")]] = (shard_row, tar_path)
            if target_member in idx:
                return shard_row, tar_path, idx

        raise KeyError(f"Sample {sample_key} not found in shards for match {match_id}")

    @staticmethod
    def read_tar_bytes(tar_path: Path, offset: int, size: int) -> bytes:
        with open(tar_path, "rb") as fh:
            fh.seek(offset)
            return fh.read(size)
