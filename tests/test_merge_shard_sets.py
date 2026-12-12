"""merge_shard_sets: nested shard paths and duplicate-key guard."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

_SPEC = importlib.util.spec_from_file_location("merge_shard_sets", Path(__file__).resolve().parents[1] / "scripts" / "merge_shard_sets.py")
ms = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ms)


def _set(root: Path, name: str, keys: list[str]) -> None:
    (root / name).mkdir(parents=True)
    pd.DataFrame({"shard_dir": ["shard_00000"] * len(keys), "sample_key": keys, "num_steps": 128,
                  "scenario": "enemy_los"}).to_parquet(root / name / "manifest.parquet", index=False)


def test_merge_prefixes_shard_dirs(tmp_path: Path) -> None:
    _set(tmp_path, "m1_s1", ["a", "b"])
    _set(tmp_path, "m2_s5", ["c"])
    man = ms.merge(tmp_path)
    assert man["shard_dir"].tolist() == ["m1_s1/shard_00000", "m1_s1/shard_00000", "m2_s5/shard_00000"]


def test_merge_rejects_duplicate_keys(tmp_path: Path) -> None:
    _set(tmp_path, "a", ["k"])
    _set(tmp_path, "b", ["k"])
    with pytest.raises(SystemExit):
        ms.merge(tmp_path)
