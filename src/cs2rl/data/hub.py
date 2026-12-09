"""Cross-platform Hugging Face reader and bounded-LRU shard cache for CounterStrike-Dataset."""

from __future__ import annotations

import json
import os
import random
import tarfile
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, hf_hub_url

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
        fetch_mode: str = "auto",
        member_cache_mb: float = 128.0,
    ):
        if release not in ("recon", "1k", "10k", "25k"):
            raise ValueError(f"Unsupported release: {release!r}")
        if fetch_mode not in ("auto", "range", "shard"):
            raise ValueError(f"Unsupported fetch_mode: {fetch_mode!r}")
        self.repo_id = repo_id
        self.release = release
        self.fetch_mode = fetch_mode
        self.cache_dir = Path(cache_dir).resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        raw_tok = token if token is not None else os.environ.get("HF_TOKEN")
        self.token = raw_tok.strip() if isinstance(raw_tok, str) and raw_tok.strip() else None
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
        self._match_members_cache: OrderedDict[str, dict[tuple[str, str], tuple[str, int, int]]] = OrderedDict()
        self._member_bytes_cache: OrderedDict[tuple[str, str, str], bytes] = OrderedDict()
        self._member_cache_bytes: int = 0
        self._member_cache_max_bytes: int = max(0, int(member_cache_mb * (1024**2)))

    @property
    def use_range_fetch(self) -> bool:
        """Whether clip members should be fetched individually via HTTP range (`members.parquet`)."""
        if self.fetch_mode == "range":
            return True
        if self.fetch_mode == "shard":
            return False
        return self.release in ("10k", "25k")

    def download(
        self,
        filename: str,
        *,
        local_dir: Path | None = None,
        revision: str | None = None,
        max_retries: int = 8,
    ) -> Path:
        """Download one file from the HF dataset repo into the local cache with 429/5xx/EIO retry."""
        target_dir = local_dir or self.cache_dir
        eff_rev = revision if revision is not None else self.revision
        last_err: Exception | None = None
        path: Path | None = None
        for attempt in range(max_retries):
            try:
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
                break
            except Exception as exc:
                last_err = exc
                msg = str(exc)
                status = getattr(getattr(exc, "response", None), "status_code", None)
                is_retryable = (
                    status in (429, 500, 502, 503, 504)
                    or "429" in msg
                    or "Too Many Requests" in msg
                    or isinstance(exc, (OSError, TimeoutError))
                )
                if not is_retryable or attempt + 1 >= max_retries:
                    raise
                retry_after = None
                resp = getattr(exc, "response", None)
                if resp is not None and hasattr(resp, "headers"):
                    ra = resp.headers.get("Retry-After")
                    if ra is not None:
                        try:
                            retry_after = float(ra)
                        except ValueError:
                            retry_after = None
                wait = (
                    max(retry_after, 1.0)
                    if retry_after is not None
                    else min(120.0, 2.0 * (2**attempt))
                )
                time.sleep(wait + random.uniform(0.5, 3.0))
        if path is None:
            assert last_err is not None
            raise last_err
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

    def members_relpath(self, match_id: str) -> str:
        """Return HF relative path for a match's per-member byte-offset index."""
        map_name = self.match_map(match_id)
        return f"indexes/members/map={map_name}/match={match_id}/members.parquet"

    def match_members(self, match_id: str) -> dict[tuple[str, str], tuple[str, int, int]]:
        """Return `{(sample_key, member_name): (shard_path, byte_offset, byte_length)}` for a match."""
        cached = self._match_members_cache.get(match_id)
        if cached is not None:
            self._match_members_cache.move_to_end(match_id)
            return cached

        p = self.download(self.members_relpath(match_id))
        table = pq.read_table(
            p,
            columns=["sample_key", "member", "shard_path", "byte_offset", "byte_length"],
        )
        index: dict[tuple[str, str], tuple[str, int, int]] = {}
        sk_col = table["sample_key"].to_pylist()
        mem_col = table["member"].to_pylist()
        sp_col = table["shard_path"].to_pylist()
        off_col = table["byte_offset"].to_pylist()
        len_col = table["byte_length"].to_pylist()
        for sk, mem, sp, off, ln in zip(sk_col, mem_col, sp_col, off_col, len_col):
            if sk is None or mem is None:
                continue
            index[(str(sk), str(mem))] = (str(sp), int(off), int(ln))

        self._match_members_cache[match_id] = index
        while len(self._match_members_cache) > 8:
            self._match_members_cache.popitem(last=False)
        return index

    def has_member(self, match_id: str, sample_key: str, member_name: str) -> bool:
        """Check whether `(sample_key, member_name)` exists in the match's `members.parquet` index."""
        return (sample_key, member_name) in self.match_members(match_id)

    def _put_member_cache(self, key: tuple[str, str, str], data: bytes) -> None:
        if self._member_cache_max_bytes <= 0 or len(data) > self._member_cache_max_bytes:
            return
        old = self._member_bytes_cache.pop(key, None)
        if old is not None:
            self._member_cache_bytes -= len(old)
        while self._member_bytes_cache and self._member_cache_bytes + len(data) > self._member_cache_max_bytes:
            _, evicted = self._member_bytes_cache.popitem(last=False)
            self._member_cache_bytes -= len(evicted)
        self._member_bytes_cache[key] = data
        self._member_cache_bytes += len(data)

    def _http_fetch_range(
        self,
        shard_path: str,
        offset: int,
        length: int,
        *,
        max_retries: int = 10,
        timeout: float = 60.0,
    ) -> bytes:
        url = hf_hub_url(
            repo_id=self.repo_id,
            filename=shard_path,
            repo_type="dataset",
            revision=self.revision,
        )
        headers = {"Range": f"bytes={offset}-{offset + length - 1}"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"

        last_err: Exception | None = None
        for attempt in range(max_retries):
            req = urllib.request.Request(url, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    data = resp.read()
                if len(data) != length:
                    raise OSError(
                        f"Short HTTP range read for {shard_path} [{offset}+{length}]: got {len(data)} bytes"
                    )
                return data
            except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
                last_err = exc
                if isinstance(exc, urllib.error.HTTPError) and exc.code in (400, 401, 403, 404, 416):
                    raise
                if attempt + 1 < max_retries:
                    retry_after: float | None = None
                    if isinstance(exc, urllib.error.HTTPError) and exc.headers is not None:
                        ra = exc.headers.get("Retry-After")
                        if ra is not None:
                            try:
                                retry_after = float(ra)
                            except ValueError:
                                retry_after = None
                    if retry_after is not None:
                        wait = max(retry_after, 1.0)
                    elif isinstance(exc, urllib.error.HTTPError) and exc.code == 429:
                        wait = min(180.0, 5.0 * (2**attempt))
                    else:
                        wait = min(90.0, 1.0 * (2**attempt))
                    time.sleep(wait + random.uniform(0.5, 3.0))
        assert last_err is not None
        raise last_err

    def fetch_member_bytes(self, match_id: str, sample_key: str, member_name: str) -> bytes:
        """Fetch raw bytes for one clip member using `members.parquet` (local tar or HTTP range)."""
        cache_key = (match_id, sample_key, member_name)
        cached = self._member_bytes_cache.get(cache_key)
        if cached is not None:
            self._member_bytes_cache.move_to_end(cache_key)
            return cached

        members = self.match_members(match_id)
        entry = members.get((sample_key, member_name))
        if entry is None:
            raise KeyError(
                f"Member {(sample_key, member_name)!r} not found in members.parquet for match {match_id}"
            )
        shard_path, offset, length = entry

        # Fast path: if the full `.tar` shard is already cached locally, read from disk.
        local_tar = self.cache_dir / shard_path
        if local_tar.is_file():
            data = self.read_tar_bytes(local_tar, offset, length)
        else:
            data = self._http_fetch_range(shard_path, offset, length)

        self._put_member_cache(cache_key, data)
        return data
